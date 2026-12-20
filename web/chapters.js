// Client-side Adaptive-Lambda BGE-small Penalized DP Chapterization.
// Mirrors pipeline/chapterize.py's adaptive_dp_segment() in pure JS + Float32Array.

import { wordsText } from "./transcript.js";
import { fmtTime } from "./rss.js";

// Match a list of topics, not time references scattered through a paragraph.
const stamp = String.raw`(?:\d{1,2}:[0-5]\d|\d{1,3}):[0-5]\d(?:\.\d{1,3})?`;
const timeFirst = new RegExp(String.raw`^[(\[]?(${stamp})(?!:\d)(?:[)\]]|\s+|[-–—:|])\s*(?:[-–—:|]\s*)?(.+)$`);
const titleFirst = new RegExp(String.raw`^(.+?)\s+(?:[-–—|]\s+|(?=[(\[]))[(\[]?(${stamp})[)\]]?$`);

export function chaptersFromNotes(notes, duration = Infinity) {
    const chapters = [];
    for (const raw of (notes || "").split(/\r?\n/)) {
        // RSS link labels are kept with their destinations in the notes view.
        const line = raw.replace(/\(https?:\/\/\S+\)/gi, "").trim()
            .replace(/^(?:[-*•▪]|\d+[.)])\s+/, "");
        const leading = timeFirst.exec(line);
        const trailing = !leading && titleFirst.exec(line);
        if (!leading && !trailing) continue;
        const time = leading ? leading[1] : trailing[2];
        const title = (leading ? leading[2] : trailing[1]).trim();
        const startTime = time.split(":").reduce((n, part) => n * 60 + Number(part), 0);
        if (!title || !/[\p{L}\p{N}]/u.test(title) || startTime >= duration) continue;
        if (chapters.length && startTime <= chapters.at(-1).startTime) continue;
        chapters.push({ startTime, title });
    }
    if (chapters.length < 2) return [];
    for (let i = 0; i < chapters.length; i++) {
        const end = chapters[i + 1]?.startTime ?? duration;
        if (Number.isFinite(end)) chapters[i].endTime = end;
    }
    return chapters;
}

function splitSentences(text) {
    return (text || "")
        .trim()
        .split(/(?<=[。！？؟])\s*|(?<=[.!?])\s+(?=[A-Z0-9"'“‘(\[])/)
        .map((s) => s.trim())
        .filter(Boolean);
}

/**
 * Flatten diarized turns into ~45-word / ~18s timestamped beats for semantic segmentation.
 */
export function buildBeats(turns, speakerMap = null, targetWords = 45) {
    const beats = [];
    for (let tidx = 0; tidx < turns.length; tidx++) {
        const turn = turns[tidx];
        const speaker = speakerMap?.get(Number(turn.speaker))?.name || `Speaker ${turn.speaker}`;
        const text = (turn.text || "").trim();
        if (!text) continue;
        const dur = Number(turn.end) - Number(turn.start);
        const count = turn.words?.length || text.split(/\s+/).length;

        if (dur <= 25.0 && count <= targetWords + 15) {
            beats.push({
                id: beats.length,
                turn: tidx,
                speaker,
                start: Number(turn.start),
                end: Number(turn.end),
                text,
            });
            continue;
        }

        const sentences = splitSentences(text);
        if (sentences.length <= 1) {
            beats.push({
                id: beats.length,
                turn: tidx,
                speaker,
                start: Number(turn.start),
                end: Number(turn.end),
                text,
            });
            continue;
        }

        // Locate sentences in the source string. A sentence can contain many
        // timestamped tokens even when it has no spaces at all.
        const words = turn.words || [];
        const aligned = words.length && words.every(w => Number.isFinite(w.start)) && wordsText(words) === text;
        let cursor = 0, index = 0, end = 0;
        const spans = sentences.map(sentence => {
            const at = text.indexOf(sentence, cursor);
            cursor = at + sentence.length;
            if (!aligned) return { at, start: Number(turn.start) + dur * at / text.length };
            while (end <= at && index < words.length) {
                const w = words[index];
                end += (index ? (w.before ?? " ").length : 0) + w.text.length;
                index++;
            }
            return { at, start: words[index - 1].start, word: index - 1 };
        });

        let first = 0, size = 0;
        for (let i = 0; i < spans.length; i++) {
            const sw = aligned ? (spans[i + 1]?.word ?? words.length) - spans[i].word : sentences[i].split(/\s+/).length;
            if (i > first && (size + sw > targetWords || spans[i].start - spans[first].start >= 18)) {
                beats.push({
                    id: beats.length, turn: tidx, speaker, start: spans[first].start, end: spans[i].start,
                    text: text.slice(spans[first].at, spans[i].at).trimEnd(),
                });
                first = i;
                size = 0;
            }
            size += sw;
        }
        beats.push({
            id: beats.length, turn: tidx, speaker, start: spans[first].start, end: Number(turn.end),
            text: text.slice(spans[first].at),
        });
    }
    return beats;
}

/**
 * Exact O(N^2) variance-prior penalized DP with monotonic density-bounded binary search.
 */
export function adaptiveDpSegment(
    flatEmbs,
    dim,
    beats,
    totalDuration,
    {
        lamScale = 5.0,
        minLen = 3,
        minPerChapterMin = 10.0,
        maxPerChapterMin = 3.0,
    } = {},
) {
    const n = beats.length;
    if (n < 2 * minLen) return { cuts: [], chosenLam: 0, varEp: 0 };

    // Mean embedding and episode variance: var_ep = 1 - ||mean(e)||^2
    const mean = new Float32Array(dim);
    for (let i = 0; i < n; i++) {
        const off = i * dim;
        for (let d = 0; d < dim; d++) mean[d] += flatEmbs[off + d];
    }
    let meanNormSq = 0;
    for (let d = 0; d < dim; d++) {
        mean[d] /= n;
        meanNormSq += mean[d] * mean[d];
    }
    const varEp = Math.max(0.05, 1.0 - meanNormSq);
    const lam0 = lamScale * varEp;

    // Prefix sums: cs[(i)*dim + d] = sum_{j < i} e_j[d]
    const cs = new Float32Array((n + 1) * dim);
    for (let i = 0; i < n; i++) {
        const prev = i * dim;
        const cur = (i + 1) * dim;
        for (let d = 0; d < dim; d++) cs[cur + d] = cs[prev + d] + flatEmbs[prev + d];
    }

    // Pairwise segment gain G[a * (n+1) + b] = ||cs[b] - cs[a]||^2 / (b - a)
    const stride = n + 1;
    const G = new Float32Array(stride * stride).fill(-Infinity);
    // Reject overlong spans only when a real interior boundary can divide
    // them. Sparse transcripts and long silences may leave no such boundary.
    const times = [0, ...beats.slice(1).map(beat => beat.start), totalDuration];
    const valid = times.map(t => t >= 30 && totalDuration - t >= 25);
    for (let a = 0; a < n; a++) {
        if (a && !valid[a]) continue;
        let split = a + minLen;
        while (split < n && !valid[split]) split++;
        const aOff = a * dim;
        for (let b = a + minLen; b <= n; b++) {
            if (split <= b - minLen && times[b] - times[a] > minPerChapterMin * 60) break;
            const bOff = b * dim;
            let sq = 0;
            for (let d = 0; d < dim; d++) {
                const diff = cs[bOff + d] - cs[aOff + d];
                sq += diff * diff;
            }
            G[a * stride + b] = sq / (b - a);
        }
    }

    // Small acoustic pause & music/theme transition bonus
    const bonus = new Float32Array(n + 1);
    for (let i = 1; i < n; i++) {
        const gap = beats[i].start - beats[i - 1].end;
        if (gap >= 1.5) bonus[i] += 0.15 * Math.min(gap, 5.0);
        const s0 = beats[i - 1].speaker.toLowerCase();
        const s1 = beats[i].speaker.toLowerCase();
        const m0 = s0.includes("music") || s0.includes("theme");
        const m1 = s1.includes("music") || s1.includes("theme");
        if (m0 !== m1) bonus[i] += 0.4;
    }

    const dp = new Float32Array(n + 1);
    const parent = new Int32Array(n + 1);

    function solve(lam) {
        dp.fill(-Infinity);
        parent.fill(0);
        dp[0] = 0;
        for (let b = minLen; b <= n; b++) {
            let best = G[b]; // G[0 * stride + b]
            let bestA = 0;
            const aHi = b - minLen;
            for (let a = minLen; a <= aHi; a++) {
                const sc = dp[a] + G[a * stride + b] + bonus[a] - lam;
                if (sc > best) {
                    best = sc;
                    bestA = a;
                }
            }
            dp[b] = best;
            parent[b] = bestA;
        }
        const cuts = [];
        let cur = parent[n];
        while (cur > 0) {
            cuts.push(cur);
            cur = parent[cur];
        }
        cuts.reverse();
        return cuts;
    }

    let cuts = solve(lam0);
    const durMin = totalDuration / 60.0;
    if (durMin < 8.0) return { cuts, chosenLam: lam0, varEp };

    const loCh = Math.max(2, Math.round(durMin / minPerChapterMin));
    const hiCh = Math.max(loCh + 2, Math.round(durMin / maxPerChapterMin));
    const n0 = cuts.length + 1;
    // Preserve natural topic changes near the middle of the density range.
    // At the edges, the first acceptable bisection can jump from 4 to 10
    // chapters with a tiny change in variance. Keep the closest solution.
    const target = Math.round((loCh + hiCh) / 2);
    if (n0 > loCh && n0 < hiCh) return { cuts, chosenLam: lam0, varEp };
    let lo = n0 < target ? 0 : lam0;
    let hi = n0 < target ? lam0 : Math.max(2.5, 2 * lam0);
    let chosenLam = lam0;
    let distance = Math.abs(n0 - target);
    for (let iter = 0; iter < 12 && distance; iter++) {
        const mid = 0.5 * (lo + hi);
        const midCuts = solve(mid);
        const nc = midCuts.length + 1;
        const delta = Math.abs(nc - target);
        if (delta < distance || (delta === distance && midCuts.length > cuts.length)) {
            distance = delta;
            chosenLam = mid;
            cuts = midCuts;
        }
        if (nc < target) hi = mid;
        else lo = mid;
    }
    return { cuts, chosenLam, varEp };
}

function spanExcerpt(spanBeats, headWords = 95, midWords = 55) {
    const words = spanBeats.map((b) => b.text).join(" ").trim().split(/\s+/).filter(Boolean);
    if (words.length <= headWords + midWords) return words.join(" ");
    const mid = Math.floor(words.length / 2);
    return `${words.slice(0, headWords).join(" ")} ... ${words.slice(mid, mid + midWords).join(" ")}`;
}

export function buildChapterTitlePrompts(chapters, totalDuration, context = null) {
    const spellingHints = [];
    const showTitle = context?.show?.title;
    if (showTitle) spellingHints.push(`Show: ${showTitle}`);
    const notes = context?.episode?.show_notes || "";
    if (notes) {
        const cleanLines = notes
            .split(/\r?\n/)
            .map((l) => l.replace(/\(https?:\/\/[^)]+\)/g, "").replace(/https?:\/\/\S+/g, "").replace(/^[\s•\-*–—\u200e]+/, "").trim())
            .filter((l) => l.length >= 4 && l.length <= 90 && !/^(this episode|links and show|get |submit )/i.test(l));
        if (cleanLines.length) {
            spellingHints.push(`Topics/Names mentioned in show notes: ${cleanLines.slice(0, 20).join("; ").slice(0, 600)}`);
        }
    }
    const hintBlock = spellingHints.length ? `\n\n## Optional Spelling Reference (ONLY use names that appear in the excerpt above)\n${spellingHints.join("\n")}` : "";

    return chapters.map((ch, idx) => (
        `## Transcript Excerpt — Chapter ${idx + 1} of ${chapters.length} (${fmtTime(ch.startTime)} - ${fmtTime(ch.endTime)} of ${fmtTime(totalDuration)})\n` +
        `${ch.excerpt}${hintBlock}`
    ));
}

const batchSize = 32;
function beatTexts(beats) {
    return beats.map(b => `${b.speaker}: ${b.text}`);
}

// Start only complete batches. Rebatching can change padding and quantized
// embeddings, so keep batch boundaries identical to a single full run.
export function startChapterEmbeddings(turns, onLog, speakerMap) {
    function completeBatches(partial) {
        const texts = beatTexts(buildBeats(partial.slice(0, -1), speakerMap));
        texts.length -= texts.length % batchSize;
        return texts;
    }
    const texts = completeBatches(turns);
    if (!texts.length) return null;
    const worker = new Worker(new URL("./embed_worker.js", import.meta.url), { type: "module" });
    let failed = false;
    const cancel = () => { failed = true; worker.terminate(); };
    worker.onerror = cancel;
    worker.onmessage = ({ data }) => {
        if (data.type === "error") cancel();
        if (data.type === "log") onLog?.(data.msg);
    };
    worker.postMessage({ texts, batchSize, early: true });
    onLog?.(`Starting chapter embeddings for ${texts.length} beats during transcription.`);
    let sent = texts.length;
    function update(partial) {
        if (failed) return;
        const next = completeBatches(partial);
        if (next.length <= sent) return;
        // Earlier turns may have changed. The worker validates the entire
        // submitted prefix against the final transcript before accepting it.
        worker.postMessage({ append: next.slice(sent) });
        sent = next.length;
        onLog?.(`Queued chapter embeddings through beat ${sent}.`);
    }
    return { update, cancel, take: () => failed ? null : worker };
}

export function embedBeatsInBrowser({
    turns,
    speakerMap = null,
    modelId = "Xenova/bge-small-en-v1.5",
    early,
    onProgress,
    onLog,
}) {
    const beats = buildBeats(turns, speakerMap, 45);
    if (!beats.length) {
        early?.cancel();
        return Promise.resolve({
            beats,
            embeddings: new Float32Array(0),
            dim: 384,
            embedLoadMs: 0,
            embedRunMs: 0,
            reusedBeats: 0,
        });
    }

    const texts = beatTexts(beats);
    const started = early?.take();

    return new Promise((resolve, reject) => {
        const worker = started || new Worker(new URL("./embed_worker.js", import.meta.url), { type: "module" });
        const cleanup = () => {
            try { worker.terminate(); } catch {}
        };
        worker.onmessage = (ev) => {
            const msg = ev.data;
            if (msg.type === "progress") onProgress?.(msg.msg, msg.frac);
            else if (msg.type === "log") onLog?.(msg.msg);
            else if (msg.type === "done") {
                cleanup();
                resolve({
                    beats,
                    embeddings: msg.embeddings,
                    dim: msg.dim,
                    embedLoadMs: msg.loadMs,
                    embedRunMs: msg.runMs,
                    reusedBeats: msg.reusedBeats || 0,
                });
            } else if (msg.type === "error") {
                cleanup();
                reject(new Error(msg.error));
            }
        };
        worker.onerror = (err) => {
            cleanup();
            reject(new Error(err.message || "Embed worker error"));
        };
        worker.postMessage({ texts, modelId, batchSize });
    }).catch(error => {
        if (!started) throw error;
        onLog?.("Retrying chapter embeddings with the complete transcript.");
        return embedBeatsInBrowser({ turns, speakerMap, modelId, onProgress, onLog });
    });
}

export function segmentChaptersFromBeats({
    beats,
    embeddings,
    dim,
    totalDuration,
    embedLoadMs = 0,
    embedRunMs = 0,
    reusedBeats = 0,
}) {
    if (beats.length < 6) {
        return {
            chapters: [
                {
                    id: 0,
                    startTime: 0,
                    endTime: Math.round(totalDuration * 100) / 100,
                    timestamp: "0:00:00",
                    title: "Full Episode",
                    summary: "",
                    excerpt: spanExcerpt(beats),
                },
            ],
            chosenLam: 0,
            varEp: 0,
            beatCount: beats.length,
            embedLoadMs,
            embedRunMs,
            reusedBeats,
            dpMs: 0,
        };
    }

    const tDp0 = performance.now();
    const { cuts, chosenLam, varEp } = adaptiveDpSegment(
        embeddings,
        dim,
        beats,
        totalDuration,
    );
    const dpMs = performance.now() - tDp0;
    const starts = [0, ...cuts];
    const chapters = starts.map((a, idx) => {
        const b = idx + 1 < starts.length ? starts[idx + 1] : beats.length;
        const startTime = a > 0 ? Math.round(beats[a].start * 100) / 100 : 0;
        const endTime = b < beats.length
            ? Math.round(beats[b].start * 100) / 100
            : Math.round(totalDuration * 100) / 100;
        return {
            id: idx,
            startTime,
            endTime,
            timestamp: fmtTime(startTime),
            title: `Chapter ${idx + 1}`,
            summary: "",
            excerpt: spanExcerpt(beats.slice(a, b)),
        };
    });
    return {
        chapters,
        chosenLam: Math.round(chosenLam * 1000) / 1000,
        varEp: Math.round(varEp * 10000) / 10000,
        beatCount: beats.length,
        embedLoadMs,
        embedRunMs,
        reusedBeats,
        dpMs,
    };
}

export async function segmentChaptersInBrowser({
    turns,
    totalDuration,
    speakerMap = null,
    modelId = "Xenova/bge-small-en-v1.5",
    early,
    onProgress,
    onLog,
}) {
    const beats = buildBeats(turns, speakerMap, 45);
    if (beats.length < 6) {
        early?.cancel();
        return segmentChaptersFromBeats({ beats, embeddings: new Float32Array(0), dim: 384, totalDuration });
    }
    const embedded = await embedBeatsInBrowser({ turns, speakerMap, modelId, early, onProgress, onLog });
    return segmentChaptersFromBeats({ ...embedded, totalDuration });
}
