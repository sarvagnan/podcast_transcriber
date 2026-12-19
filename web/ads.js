// Client-side External Ad Detection (Stage A proposal + Stage B prompt builder & boundary snapper).
// Mirrors pipeline/ads.py in pure JS so the existing WebLLM worker can verify candidates
// in the same single model load used for Speaker ID and Chapter Titling.

import { wordsText } from "./transcript.js";
import { fmtTime } from "./rss.js";

const ABBREVS = new Set([
    "mr.", "mrs.", "ms.", "dr.", "prof.", "st.", "jr.", "sr.", "inc.", "ltd.",
    "co.", "corp.", "vs.", "u.s.", "u.k.", "u.s.a.", "a.m.", "p.m.", "e.g.",
    "i.e.", "etc.", "no.", "fig.", "vol.", "est.", "approx.", "jan.", "feb.",
    "mar.", "apr.", "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
]);

const NON_SPONSOR_DOMAINS = new Set([
    "youtube.com", "youtu.be", "twitter.com", "x.com", "instagram.com",
    "facebook.com", "tiktok.com", "threads.net", "mastodon.social", "bsky.app",
    "reddit.com", "linkedin.com", "apple.com", "podcasts.apple.com", "spotify.com",
    "overcast.fm", "pocketcasts.com", "patreon.com", "substack.com", "github.com",
    "wikipedia.org", "en.wikipedia.org", "imdb.com", "letterboxd.com",
    "acast.com", "megaphone.fm", "simplecast.com", "transistor.fm", "omny.fm",
    "art19.com", "libsyn.com", "buzzsprout.com", "spreaker.com", "podbean.com",
    "anchor.fm", "fireside.fm", "bit.ly", "linktr.ee", "tinyurl.com",
    "podcastchoices.com", "discord.gg", "discord.com",
]);

const STRONG_AD_PATTERNS = [
    ["sponsor_offer", /patrocinad[oa] por|código de descuento|código promocional|sponsorisé par|sponsorisée par|code promo|gesponsert von|rabattcode|sponsorizzato da|codice sconto|gesponsord door|kod rabatowy|χορηγός της εκπομπής|برعاية|كود الخصم|本期由.{1,24}赞助|折扣码|この番組は.{1,24}の提供|割引コード|할인 코드|được tài trợ bởi/iu, 2.4],
    ["brought_to_you", /\b(?:brought to you by|sponsored by|support for [^.!?]{1,50} comes from|is a sponsor of|our sponsor(?:s)? (?:today|for this))\b/i, 2.2],
    ["thanks_sponsor", /\bthanks?(?: again| so much)? to .{1,60} for sponsoring\b/i, 2.5],
    ["promo_code", /\b(?:promo code|use code|discount code|offer code|redeem code|coupon code|enter code)\b/i, 2.4],
    ["percent_off", /\b(?:\d{1,2}\s?(?:%|percent)\s+off|\$\d+\s+off)\b/i, 2.0],
    ["gambling_disc", /\b(?:1-?800-?gambler|gambling problem|gamblinghelpline|ccpg\.org|md gambling help|21\+|must be 21)\b/i, 2.6],
    ["terms_apply", /\b(?:terms apply|restrictions apply|new customers only|first purchase|eligibility restrictions)\b/i, 2.0],
    ["free_trial_cta", /\b(?:free trial|start your free|try it free|money[- ]back guarantee|risk[- ]free)\b/i, 1.6],
    ["download_app", /\bdownload the .{1,40} app\b/i, 2.0],
    ["presented_by", /\bpresented by\b/i, 1.6],
    ["podcast_xpromo", /\b(?:wherever you get your podcasts|listen wherever you|new episodes every|available now on apple podcasts)\b/i, 1.8],
];

const MEDIUM_AD_PATTERNS = [
    ["cta_url", /\b(?:go to|head (?:over )?to|visit|sign up at|check out)\s+[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|net|org|tv|fm|how)\b/i, 1.5],
    ["slash_url", /\b[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|org|how)\/[a-z0-9-]{2,}\b/i, 1.5],
    ["dot_com_slash", /\bdot\s+(?:com|co|io|ai|me)\s+slash\b/i, 1.8],
    ["ad_break", /\b(?:take a quick break|quick break|be right back|word from our sponsor|hear from our sponsor|message from)\b/i, 1.2],
    ["sign_up_cta", /\b(?:sign up today|get started today|learn more at|link in the show notes|link in the description)\b/i, 1.0],
];

function normHost(urlOrDomain) {
    let s = String(urlOrDomain || "").trim().toLowerCase();
    if (!s) return "";
    if (s.includes("://")) {
        try { s = new URL(s).hostname.toLowerCase(); } catch { s = s.split("://")[1].split("/")[0]; }
    } else {
        s = s.split("/")[0];
    }
    return s.startsWith("www.") ? s.slice(4) : s;
}

function hostRoot(h) {
    const parts = h.split(".");
    return parts.length >= 2 ? parts.slice(-2).join(".") : h;
}

function escapeRegExp(str) {
    return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function isSentenceEnd(tok) {
    const raw = String(tok || "").trim();
    if (!raw) return false;
    const stripped = raw.replace(/["'”’)\]]+$/, "");
    if (!stripped) return false;
    const last = stripped[stripped.length - 1];
    if ("?!。！？؟".includes(last)) return true;
    if (last !== ".") return false;
    const low = stripped.toLowerCase();
    if (ABBREVS.has(low)) return false;
    if (low.length === 2 && /[a-z]/.test(low[0])) return false;
    if (low.endsWith("..")) return false;
    return true;
}

export function segmentSentences(turns, speakerMap = null, { pauseSplitSec = 1.8, maxWords = 40 } = {}) {
    const sentences = [];
    for (let tIdx = 0; tIdx < turns.length; tIdx++) {
        const turn = turns[tIdx];
        const spk = Number(turn.speaker);
        const spkName = speakerMap?.get(spk)?.name || turn.speaker_name || `Speaker ${spk}`;
        const words = Array.isArray(turn.words) ? turn.words : [];
        if (words.length) {
            let buf = [];
            const flush = () => {
                if (!buf.length) return;
                sentences.push({
                    id: sentences.length,
                    turnIdx: tIdx,
                    speaker: spk,
                    speakerName: spkName,
                    start: Number(buf[0].start),
                    end: Number(buf[buf.length - 1].end),
                    text: wordsText(buf),
                });
                buf = [];
            };
            for (const w of words) {
                const txt = String(w.text || "").trim();
                if (!txt) continue;
                if (buf.length && Number(w.start) - Number(buf[buf.length - 1].end) >= pauseSplitSec) {
                    flush();
                }
                buf.push(w);
                if (isSentenceEnd(txt) || buf.length >= maxWords) flush();
            }
            flush();
        } else {
            const text = String(turn.text || "").trim();
            if (!text) continue;
            const t0 = Number(turn.start || 0);
            const t1 = Number(turn.end || t0);
            const parts = text.split(/(?<=[.!?])\s+/).map((s) => s.trim()).filter(Boolean);
            const totalChars = Math.max(1, parts.reduce((a, p) => a + p.length, 0));
            let cur = t0;
            for (const p of parts) {
                const dur = (t1 - t0) * (p.length / totalChars);
                sentences.push({
                    id: sentences.length,
                    turnIdx: tIdx,
                    speaker: spk,
                    speakerName: spkName,
                    start: cur,
                    end: cur + dur,
                    text: p,
                });
                cur += dur;
            }
        }
    }
    for (let i = 0; i < sentences.length; i++) {
        sentences[i].pauseBefore = i > 0 ? sentences[i].start - sentences[i - 1].end : sentences[i].start;
        sentences[i].pauseAfter = i + 1 < sentences.length ? sentences[i + 1].start - sentences[i].end : 0;
    }
    return sentences;
}

export function extractShowNotesSponsors(context) {
    if (!context) return [];
    const show = context.show || {};
    const ep = context.episode || {};
    const showTitle = String(show.title || "").trim().toLowerCase();
    const ownHosts = new Set([normHost(show.link), normHost(ep.link)].filter(Boolean));
    const ownRoots = new Set([...ownHosts].map(hostRoot));
    const sn = String(ep.show_notes || ep.description || ep.summary || "");
    if (!sn.trim()) return [];

    const sponsors = [];
    const seen = new Set();
    const addSponsor = (name, domain = "") => {
        let clean = String(name || "").replace(/^[\-*•\s]+/, "").replace(/^[\s:.,;()[\]"']+|[\s:.,;()[\]"']+$/g, "");
        clean = clean.replace(/\s+/g, " ");
        const host = normHost(domain);
        const root = host ? hostRoot(host) : "";
        if (host && (ownHosts.has(host) || ownRoots.has(root) || NON_SPONSOR_DOMAINS.has(host) || NON_SPONSOR_DOMAINS.has(root))) {
            return;
        }
        if (!clean && host) clean = host.split(".")[0].replace(/^./, (c) => c.toUpperCase());
        if (!clean || clean.length < 2 || clean.length > 50) return;
        const low = clean.toLowerCase();
        if (["links", "show notes", "chapters", "sponsors", "sponsor", "listener support", "members", "membership"].includes(low)) return;
        if (showTitle && (low === showTitle || (low.length >= 4 && showTitle.includes(low)))) return;
        if (/(?:podcast network|feedback|patreon|membership)/i.test(low)) return;
        const key = host || low;
        if (seen.has(key)) return;
        seen.add(key);
        sponsors.push({ name: clean, domain: host });
    };

    const startRe = /(?:this episode(?: of .{1,60})? is |today'?s (?:episode|show) is |show is )?(?:sponsored by|brought to you by|sponsors\s*:)/gi;
    let m;
    while ((m = startRe.exec(sn)) !== null) {
        let chunk = sn.slice(m.index, m.index + 1600);
        const stopM = /\n\s*(?:---+|\*\*\*+|(?:links(?:\s+and\s+show\s+notes)?|show\s+notes|chapters|follow\s+us[^\n]*|subscribe|credits|hosts|hosted\s+on|join\s+the\s+discord|intro\/outro|learn\s+more\s+about\s+your\s+ad)\b)/i.exec(chunk);
        if (stopM && stopM.index > 15) chunk = chunk.slice(0, stopM.index);

        for (const bm of chunk.matchAll(/(?:^|\n|\s)[\-*•]\s*([A-Z0-9][A-Za-z0-9 &'.+\-]{1,40}?)\s*\((https?:\/\/[^\s)]+)\)/g)) {
            addSponsor(bm[1], bm[2]);
        }
        for (const cm of chunk.matchAll(/(?:^|\n|\s)([A-Z0-9][A-Za-z0-9 &'.+\-]{1,35}?)\s*[:\-–]\s*(https?:\/\/[^\s)]+)/g)) {
            if (!/\b(?:sponsored by|brought to you by|sponsors)\b/i.test(cm[1])) addSponsor(cm[1], cm[2]);
        }
        for (const im of chunk.matchAll(/(?:brought to you by|sponsored by)\s+([A-Z][A-Za-z0-9 &'.+\-]{1,38}?)(?=[.,;\n)]|\s+(?:and\s+listener|use\s+code|get\s+|save\s+|visit\s+|go\s+to\s+|create\s+))/g)) {
            for (const part of im[1].split(/\s+and\s+/)) addSponsor(part, "");
        }
        for (const um of chunk.matchAll(/https?:\/\/([^\s)"'>]+)/g)) {
            const host = normHost("https://" + um[1]);
            if (host && !seen.has(host)) addSponsor(host.split(".")[0], host);
        }
    }
    return sponsors;
}

function computeOrphanSpeakers(sentences, duration) {
    const spkDur = new Map();
    const spkBlocks = new Map();
    for (const s of sentences) {
        const spk = s.speaker;
        if (Number.isNaN(spk) || spk < 0) continue;
        spkDur.set(spk, (spkDur.get(spk) || 0) + Math.max(0, s.end - s.start));
        let blocks = spkBlocks.get(spk);
        if (!blocks) { blocks = []; spkBlocks.set(spk, blocks); }
        if (blocks.length && s.start - blocks[blocks.length - 1][1] <= 6.0) {
            blocks[blocks.length - 1][1] = Math.max(blocks[blocks.length - 1][1], s.end);
        } else {
            blocks.push([s.start, s.end]);
        }
    }
    const orphans = new Map();
    if (duration <= 0) return orphans;
    for (const [spk, blocks] of spkBlocks.entries()) {
        const tot = spkDur.get(spk) || 0;
        if (tot / duration < 0.12 && tot <= 240.0 && blocks.length <= 5) {
            const valid = blocks.filter(([a, b]) => (b - a) >= 8.0 && (b - a) <= 165.0);
            if (valid.length) orphans.set(spk, valid);
        }
    }
    return orphans;
}

function computeAudioLoudnessOutliers(pcm16k, sampleRate = 16000) {
    if (!pcm16k || pcm16k.length < sampleRate * 30) return [];
    const nSec = Math.floor(pcm16k.length / sampleRate);
    const db = new Float32Array(nSec);
    const active = [];
    for (let s = 0; s < nSec; s++) {
        let sumSq = 0;
        const off = s * sampleRate;
        for (let i = 0; i < sampleRate; i += 4) {
            const v = pcm16k[off + i];
            sumSq += v * v;
        }
        const rms = Math.sqrt(sumSq / (sampleRate / 4) + 1e-10);
        const val = 20 * Math.log10(rms);
        db[s] = val;
        if (val > -45) active.push(val);
    }
    if (active.length < 20) return [];
    active.sort((a, b) => a - b);
    const baseline = active[Math.floor(active.length / 2)];
    const spans = [];
    let i = 0;
    while (i < nSec) {
        let sm = 0, cnt = 0;
        for (let k = Math.max(0, i - 2); k <= Math.min(nSec - 1, i + 2); k++) { sm += db[k]; cnt++; }
        if (sm / cnt >= baseline + 3.5) {
            let j = i + 1;
            while (j < nSec) {
                let sm2 = 0, cnt2 = 0;
                for (let k = Math.max(0, j - 2); k <= Math.min(nSec - 1, j + 2); k++) { sm2 += db[k]; cnt2++; }
                if (sm2 / cnt2 < baseline + 3.5) break;
                j++;
            }
            if ((j - i) >= 12 && (j - i) <= 130) spans.push([i, j]);
            i = j;
        } else {
            i++;
        }
    }
    return spans;
}

// The audio and feed do not change between transcript snapshots. In particular,
// avoid rescanning the entire waveform every time a new excerpt arrives.
export function createAdScanner(context, duration, pcm16k) {
    const sponsors = extractShowNotesSponsors(context);
    let loudSpans;
    function scan(turns, speakerMap, through = Infinity) {
        const sentences = segmentSentences(turns, speakerMap);
        loudSpans ??= computeAudioLoudnessOutliers(pcm16k);
        const windows = proposeAdCandidates(sentences, duration, sponsors, { context, loudSpans })
            .filter(w => w.end <= through);
        return { sentences, sponsors, prompts: buildAdVerifyPrompts(sentences, windows, context, sponsors) };
    }
    return {
        // Leave out the open turn and allow two minutes for nearby hits to join.
        partial: (turns, seconds) => scan(turns.slice(0, -1), null, seconds - 120).prompts,
        final: scan,
    };
}

export function proposeAdCandidates(sentences, duration, sponsors, { context = null, pcm16k = null, loudSpans } = {}) {
    if (!sentences.length) return [];
    const show = context?.show || {};
    const ep = context?.episode || {};
    const ownHosts = new Set([normHost(show.link), normHost(ep.link)].filter(Boolean));
    const ownRoots = new Set([...ownHosts].map(hostRoot));

    const orphans = computeOrphanSpeakers(sentences, duration);
    loudSpans ??= computeAudioLoudnessOutliers(pcm16k);

    const sponsorPats = [];
    for (const sp of sponsors) {
        const parts = [];
        if (sp.name.length >= 3) {
            parts.push(escapeRegExp(sp.name));
            if (!sp.name.includes(" ") && sp.name.length >= 5) {
                parts.push(escapeRegExp(sp.name.slice(0, -1)) + "[a-z]{0,3}");
            }
        }
        if (sp.domain) {
            parts.push(escapeRegExp(sp.domain));
            const stem = sp.domain.split(".")[0];
            if (stem.length >= 4 && stem.toLowerCase() !== sp.name.toLowerCase()) parts.push(escapeRegExp(stem));
        }
        if (parts.length) sponsorPats.push([sp.name, new RegExp(`\\b(?:${parts.join("|")})\\b`, "i")]);
    }

    const scores = new Float32Array(sentences.length);
    const reasonsArr = sentences.map(() => []);

    for (let i = 0; i < sentences.length; i++) {
        const s = sentences[i];
        let sc = 0;
        const reasons = reasonsArr[i];
        for (const [name, re] of sponsorPats) {
            if (re.test(s.text)) { sc += 2.5; reasons.push(`sponsor:${name}`); break; }
        }
        for (const [tag, re, w] of STRONG_AD_PATTERNS) {
            if (re.test(s.text)) { sc += w; reasons.push(tag); }
        }
        for (const [tag, re, w] of MEDIUM_AD_PATTERNS) {
            const m = re.exec(s.text);
            if (m) {
                if ((tag === "cta_url" || tag === "slash_url") && ownRoots.size) {
                    const dm = /([a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|net|org|tv|fm|how))/i.exec(m[0]);
                    if (dm) {
                        const h = normHost(dm[1]);
                        if (ownHosts.has(h) || ownRoots.has(hostRoot(h))) continue;
                    }
                }
                sc += w;
                reasons.push(tag);
            }
        }
        const ob = orphans.get(s.speaker);
        if (ob) {
            for (const [b0, b1] of ob) {
                if (s.end >= b0 && s.start <= b1) { sc += 2.2; reasons.push(`orphan_spk:${s.speaker}`); break; }
            }
        }
        for (const [l0, l1] of loudSpans) {
            if (s.end >= l0 && s.start <= l1) {
                sc += (s.start < 90 || s.start > Math.max(0, duration - 90)) ? 1.6 : 0.8;
                reasons.push("loudness_jump");
                break;
            }
        }
        scores[i] = sc;
    }

    const medIdxs = [];
    for (let i = 0; i < sentences.length; i++) if (scores[i] >= 0.9) medIdxs.push(i);
    const seedSet = new Set();
    for (let a = 0; a < medIdxs.length; a++) {
        const i = medIdxs[a];
        if (scores[i] >= 1.5) { seedSet.add(i); continue; }
        if (a + 1 < medIdxs.length && sentences[medIdxs[a + 1]].start - sentences[i].end <= 45.0) {
            seedSet.add(i);
            seedSet.add(medIdxs[a + 1]);
        }
    }
    const seeds = [...seedSet].sort((a, b) => a - b);
    if (!seeds.length) return [];

    const clusters = [];
    let cStart = seeds[0], cEnd = seeds[0], cReasons = new Set(reasonsArr[seeds[0]]);
    for (let k = 1; k < seeds.length; k++) {
        const idx = seeds[k];
        if (sentences[idx].start - sentences[cEnd].end <= 75.0) {
            cEnd = idx;
            reasonsArr[idx].forEach((r) => cReasons.add(r));
        } else {
            clusters.push([cStart, cEnd, [...cReasons]]);
            cStart = idx; cEnd = idx; cReasons = new Set(reasonsArr[idx]);
        }
    }
    clusters.push([cStart, cEnd, [...cReasons]]);

    const windows = [];
    for (const [cs, ce, signals] of clusters) {
        const hitT0 = sentences[cs].start;
        const hitT1 = sentences[ce].end;
        const padT0 = Math.max(0, hitT0 - 22.0);
        const padT1 = Math.min(duration, hitT1 + 25.0);
        let ws = cs;
        while (ws > 0 && (sentences[ws - 1].end >= padT0 || (cs - ws) < 3)) {
            ws--;
            if (hitT0 - sentences[ws].start > 45.0 && (cs - ws) >= 3) break;
        }
        let we = ce;
        while (we + 1 < sentences.length && (sentences[we + 1].start <= padT1 || (we - ce) < 3)) {
            we++;
            if (sentences[we].end - hitT1 > 50.0 && (we - ce) >= 3) break;
        }
        const winDur = sentences[we].end - sentences[ws].start;
        if (winDur <= 280.0 && (we - ws) <= 115) {
            windows.push({ startId: ws, endId: we, start: sentences[ws].start, end: sentences[we].end, signals });
        } else {
            let curS = ws;
            while (curS <= we) {
                const tLim = sentences[curS].start + 210.0;
                let curE = curS;
                while (curE < we && sentences[curE + 1].start <= tLim && (curE - curS) < 95) curE++;
                windows.push({ startId: curS, endId: curE, start: sentences[curS].start, end: sentences[curE].end, signals });
                if (curE >= we) break;
                const nextT = sentences[curE].end - 40.0;
                let nxt = curE;
                while (nxt > curS + 1 && sentences[nxt - 1].start >= nextT) nxt--;
                curS = Math.max(curS + 1, nxt);
            }
        }
    }
    return windows;
}

export function buildAdVerifyPrompts(sentences, windows, context, sponsors) {
    const showTitle = String(context?.show?.title || "").trim();
    const epTitle = String(context?.episode?.title || "").trim();
    const spLine = sponsors.length
        ? `Known external sponsors from show notes: ${sponsors.slice(0, 12).map((s) => (s.domain ? `${s.name} (${s.domain})` : s.name)).join(", ")}`
        : "";

    return windows.map((w) => {
        const lines = [];
        if (showTitle) lines.push(`Podcast: ${showTitle}`);
        if (epTitle) lines.push(`Episode: ${epTitle}`);
        if (spLine) lines.push(spLine);
        lines.push("");
        lines.push(`Transcript excerpt (${fmtTime(w.start)} - ${fmtTime(w.end)}):`);
        const base = w.startId;
        for (let i = base; i <= w.endId; i++) {
            const s = sentences[i];
            const gap = s.pauseBefore >= 1.8 ? ` [pause ${s.pauseBefore.toFixed(1)}s]` : "";
            lines.push(`[${i - base}] (${fmtTime(s.start)}, ${s.speakerName})${gap}: ${s.text}`);
        }
        return { prompt: lines.join("\n"), startId: w.startId, endId: w.endId };
    });
}

function matchSponsorText(textLow, name, domain = "") {
    const spLow = String(name || "").toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
    const tokens = spLow.split(/\s+/).filter((t) => t.length >= 4);
    if (domain) {
        const stem = domain.split(".")[0].toLowerCase();
        if (stem.length >= 4 && !tokens.includes(stem)) tokens.push(stem);
    }
    return tokens.some(tok => textLow.includes(tok));
}

function snapSponsorBounds(sId, eId, sponsor, sentences, sponsors) {
    const openerRe = /\b(?:brought to you by|sponsored by|support for [^.!?]{1,50} comes from|is a sponsor of|our (?:next |first |second |final )?sponsor)\b/i;
    const closerRe = /\b(?:thanks?(?: again| so much)? to .{1,60} for sponsoring|promo code|use (?:the )?code|discount code|(?:go to|head (?:over )?to|visit)\s+[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|net|org|how)|[a-z0-9][a-z0-9-]*\.(?:com|co|io|ai|me|how)\/[a-z0-9-]+)\b/i;
    const spanLow = sentences.slice(sId, eId + 1).map((s) => s.text.toLowerCase()).join(" ");
    // A model range can fall one or two sentences into the next read.
    // Prefer the returned brand to a different sponsor mentioned in that range.
    const credit = sponsors.find(sp => matchSponsorText(sponsor.toLowerCase(), sp.name, sp.domain)) ||
        sponsors.find(sp => matchSponsorText(spanLow, sp.name, sp.domain));
    const canon = credit?.name || sponsor;
    const domain = credit?.domain || "";
    const tStart = sentences[sId].start;
    for (let i = sId; i >= 0; i--) {
        if (tStart - sentences[i].start > 180.0) break;
        const txt = sentences[i].text;
        if (!openerRe.test(txt)) continue;
        if (matchSponsorText(txt.toLowerCase(), canon, domain)) {
            sId = i;
            break;
        }
        // Look behind a misaligned start, but never skip another full read.
        if (i < sId && tStart - sentences[i].start > 10) break;
    }

    for (let i = sId + 1; i <= eId; i++) {
        const txt = sentences[i].text;
        if (openerRe.test(txt) && !matchSponsorText(txt.toLowerCase(), canon, domain)) {
            eId = i - 1;
            break;
        }
    }

    const tEnd = sentences[eId].end;
    const maxFwd = (sentences[eId].end - sentences[sId].start) < 35.0 ? 170.0 : 35.0;
    let lastCta = eId;
    for (let i = eId + 1; i < sentences.length; i++) {
        if (sentences[i].start - tEnd > maxFwd) break;
        const txt = sentences[i].text;
        const low = txt.toLowerCase();
        if (openerRe.test(txt) && !matchSponsorText(low, canon, domain)) break;
        if (closerRe.test(txt) && (matchSponsorText(low, canon, domain) || sentences[i].start - sentences[lastCta].end <= 20.0)) {
            lastCta = i;
        }
    }
    return [sId, lastCta, canon];
}

export function mergeVerifiedAds(rawAds, sentences, sponsors = []) {
    const valid = [];
    const n = sentences.length;
    for (const item of rawAds || []) {
        let sId = Number(item?.start_id);
        let eId = Number(item?.end_id);
        if (!Number.isFinite(sId) || !Number.isFinite(eId)) continue;
        sId = Math.max(0, Math.min(n - 1, Math.round(sId)));
        eId = Math.max(sId, Math.min(n - 1, Math.round(eId)));
        const adType = item.ad_type === "dai_ad" ? "dai_ad" : "sponsor_read";
        let sponsor = String(item.sponsor || "Unknown Sponsor").trim() || "Unknown Sponsor";
        if (sponsor.length > 48) sponsor = sponsor.split("(")[0].split(" - ")[0].trim().slice(0, 48) || "Unknown Sponsor";
        if (adType === "sponsor_read") {
            [sId, eId, sponsor] = snapSponsorBounds(sId, eId, sponsor, sentences, sponsors);
        }
        // A product discussion can trigger a model guess. For uncredited
        // host reads and descriptive guesses in place of a brand, require
        // evidence of a pitch before hiding editorial content.
        const listed = sponsors.some(sp => matchSponsorText(sponsor.toLowerCase(), sp.name, sp.domain));
        if (sponsors.length && !listed && (adType === "sponsor_read" || sponsor.split(/\s+/).length > 4)) {
            const text = sentences.slice(sId, eId + 1).map(s => s.text).join(" ");
            if (!STRONG_AD_PATTERNS.some(([, re]) => re.test(text)) &&
                !MEDIUM_AD_PATTERNS.some(([tag, re]) => tag !== "ad_break" && re.test(text))) continue;
        }
        const t0 = sentences[sId].start;
        const t1 = sentences[eId].end;
        const dur = t1 - t0;
        if (dur < (adType === "sponsor_read" ? 15.0 : 10.0)) continue;
        valid.push({
            start: Math.round(t0 * 100) / 100,
            end: Math.round(t1 * 100) / 100,
            duration: Math.round(dur * 100) / 100,
            ad_type: adType,
            sponsor,
            reason: String(item.reason || "").trim(),
        });
    }
    if (!valid.length) return [];
    valid.sort((a, b) => a.start - b.start || b.duration - a.duration);
    const merged = [valid[0]];
    for (let i = 1; i < valid.length; i++) {
        const cur = valid[i];
        const prev = merged[merged.length - 1];
        const overlap = Math.min(prev.end, cur.end) - Math.max(prev.start, cur.start);
        const pSp = prev.sponsor.toLowerCase();
        const cSp = cur.sponsor.toLowerCase();
        const same = pSp === cSp || (pSp.length >= 4 && (pSp.includes(cSp) || cSp.includes(pSp)));
        if (overlap > 0 || (same && cur.start - prev.end <= 15.0)) {
            if (!same && overlap <= 2.5 && cur.end > prev.end + 10.0) {
                cur.start = prev.end;
                cur.duration = Math.round((cur.end - cur.start) * 100) / 100;
                if (cur.duration >= 10.0) merged.push(cur);
                continue;
            }
            prev.start = Math.min(prev.start, cur.start);
            prev.end = Math.max(prev.end, cur.end);
            prev.duration = Math.round((prev.end - prev.start) * 100) / 100;
        } else {
            merged.push(cur);
        }
    }
    return merged.map((a, idx) => ({ id: idx, ...a }));
}

const CHAPTER_AD_BRACKET = /^(?:[\[(]\s*(?:ads?|sponsors?|sponsored|advertisements?)\s*[\])]\s*(?:[-–—:|]\s*)?(.*)|(.*?)\s*[\[(]\s*(?:ads?|sponsors?|sponsored|advertisements?)\s*[\])])$/i;
const CHAPTER_AD_PREFIX = /^(?:sponsored\s+by\s+|(?:ads?|sponsors?|sponsored|advertisements?)(?:\s+(?:break|read|spot|segment|message))?(?:\s*#?\d+)?(?:\s*[:|]\s*|\s+[-–—]\s*|\s*[–—]\s*))(.*)$/i;
const CHAPTER_AD_EXACT = /^(?:ads?|sponsors?|advertisements?|(?:ad|sponsor)\s+(?:break|read|spot|segment|message))(?:\s*#?\d+)?$/i;

export function publishedChapterAdSponsor(title) {
    const raw = String(title || "").trim();
    if (!raw) return null;
    const bracket = CHAPTER_AD_BRACKET.exec(raw);
    const prefix = !bracket && CHAPTER_AD_PREFIX.exec(raw);
    if (!bracket && !prefix && !CHAPTER_AD_EXACT.test(raw)) return null;
    let sponsor = String((bracket ? (bracket[1] ?? bracket[2]) : prefix ? prefix[1] : "") || "").trim();
    if (sponsor.length > 48 || sponsor.includes("(")) {
        const cleaned = sponsor.split("(")[0].split(" - ")[0].trim();
        if (cleaned) sponsor = cleaned;
    }
    return sponsor.slice(0, 48);
}

export function adsFromPublishedChapters(chapters, duration = 0) {
    const ads = [];
    const list = Array.isArray(chapters) ? chapters : [];
    for (let i = 0; i < list.length; i++) {
        const ch = list[i];
        const sponsor = publishedChapterAdSponsor(ch?.title);
        if (sponsor === null) continue;
        const start = Number(ch.startTime);
        const end = Number(ch.endTime ?? list[i + 1]?.startTime ?? duration);
        if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) continue;
        ads.push({
            id: ads.length,
            start: Math.round(start * 100) / 100,
            end: Math.round(end * 100) / 100,
            duration: Math.round((end - start) * 100) / 100,
            ad_type: "sponsor_read",
            sponsor,
            reason: `Published chapter: ${String(ch.title || "").trim()}`,
        });
    }
    return ads;
}

export function tagTurnsAndChaptersWithAds(turns, chapters, ads, duration = 0) {
    for (const t of turns || []) {
        delete t.is_ad;
        delete t.ad;
        delete t.ad_spans;
        const t0 = Number(t.start || 0);
        const t1 = Number(t.end || t0);
        const tdur = Math.max(0.01, t1 - t0);
        const spans = [];
        let cov = 0;
        for (const ad of ads || []) {
            const ov0 = Math.max(t0, ad.start);
            const ov1 = Math.min(t1, ad.end);
            if (ov1 - ov0 >= 1.0 || (ad.ad_type === "manual" && ov1 > ov0)) {
                cov += ov1 - ov0;
                spans.push({ id: ad.id, start: Math.round(ov0 * 100) / 100, end: Math.round(ov1 * 100) / 100, ad_type: ad.ad_type, sponsor: ad.sponsor });
            }
        }
        if (spans.length) {
            t.ad_spans = spans;
            if (cov / tdur >= 0.75) {
                t.is_ad = true;
                t.ad = spans[0];
            }
        }
    }
    for (let i = 0; i < (chapters || []).length; i++) {
        const ch = chapters[i];
        delete ch.is_ad;
        delete ch.ad_sponsor;
        delete ch.ad_type;
        const c0 = Number(ch.startTime || 0);
        const fallbackEnd = i + 1 < chapters.length ? chapters[i + 1].startTime : (duration > c0 ? duration : c0 + 60);
        const c1 = Number(ch.endTime || fallbackEnd);
        const cdur = Math.max(0.01, c1 - c0);
        let best = null, bestOv = 0;
        for (const ad of ads || []) {
            const ov = Math.min(c1, ad.end) - Math.max(c0, ad.start);
            if (ov > bestOv) { bestOv = ov; best = ad; }
        }
        if (best && bestOv / cdur >= 0.65) {
            ch.is_ad = true;
            ch.ad_sponsor = best.sponsor;
            ch.ad_type = best.ad_type;
        }
    }
}
