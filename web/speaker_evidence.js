// The native pipeline reads the same vocabulary in pipeline/speaker_evidence.py.
import cues from "./speaker_cues.json" with { type: "json" };

const creditRoles = new Map(["host", "guest"].flatMap(role => cues[role].map(label => [label, role])));
const particle = /^(?:de|del|da|das|do|dos|du|di|van|von|der|den|la|le|al|el|ten|ter)$/iu;
const compactName = /^[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]{2,12}$/u;

// Read only the names following a role label. Stop at job titles and affiliations.
export function creditLine(line, add) {
    const match = line.match(/^(?:[-•–]\s*)?([^:：]{1,40})\s*[:：]\s*(.*)$/u);
    const role = match && creditRoles.get(match[1].trim().toLowerCase());
    if (!role) return;
    const [list, guests] = match[2].split(/\s+with\s+/i);
    function names(value, kind) {
        for (const part of value.split(/\s*[,;&、，]\s*|\s+(?:and|und|et|en|e|y|i|και|và)\s+/iu)) {
            const name = part.replace(/^and\s+/i, "").split(/\s+[-–—(]/)[0].trim().replace(/\.$/, "");
            if (!name) continue;
            if (compactName.test(name)) {
                add(name, kind, true);
                continue;
            }
            const words = name.split(/\s+/);
            if (words.length < 2 || words.length > 5 || !words.every((w,i) =>
                /^[\p{Lu}\p{Lt}\p{Lo}][\p{L}\p{M}.'’\-]*$/u.test(w) || (i && particle.test(w)))) break;
            add(name, kind);
        }
    }
    names(list, role);
    if (guests) names(guests, "guest");
    return role;
}

const variants = labels => labels.flatMap(s => [s, s[0].toUpperCase() + s.slice(1), s.toLowerCase()]).join("|");
const namePart = String.raw`[\p{Lu}\p{Lt}][\p{L}\p{M}’\-']+`;
const fullName = "(" + namePart + "(?: (?:[\\p{Lu}]\\.|de|van|von|da|di|del))?(?: " + namePart + "){1,2})(?![\\p{L}\\p{M}])";
const start = "(?<![\\p{L}\\p{N}_])";
export const fullIntro = new RegExp(start + "(?:" + variants(cues.self.filter(s => !["this is","this has been"].includes(s))) +
    ") (?:your host[, ]+)?(?:Dr\\. |Prof\\. |Brigadier )?" + fullName, "u");
export const signOff = new RegExp(start + fullName + ",? (?:" + variants(cues.signoff) + ")(?!\\p{L})", "u");
const selfCue = new RegExp(start + "(?:" + cues.self.join("|") + ")(?![\\p{Script=Latin}\\p{Script=Greek}])", "iu");
const address = new RegExp(start + "(?:" + cues.address.join("|") + ")(?!\\p{L})", "iu");
const direct = /(?:^|[.!?]\s+)[\p{Lu}][\p{L}’'-]+, (?:you|what|how|why|can|do|tell)\b|, [\p{Lu}][\p{L}’'-]+\?$/u;
const suffix = /[\p{Script=Han}\p{Script=Hangul}]{2,12}(?:です|でした|입니다)/u;
const greeting = /(?:^|[.!?]\s+)(?:Hello|Hey|Hi|Thanks),? [\p{Lu}][\p{L}’'-]+/u;
const vocativeStopBefore = /\b(?:and|or|of|by|about|with|from|like|for|to|as|than|in|on|at|called|named|say|says|said|saying|ask|asked|asking|told|tells|went|go|goes)$/i;
const vocativeAllowedPhrase = /\b(?:for you|to you|with you|about you|thank you|thanks to you)$/i;
const vocativeSecondPerson = /\b(?:to your point|your point|as you (?:said|were saying|mentioned)|like you (?:said|were saying)|you were saying|for you|to you|with you|agree with you|thank you|hear you|commend you|apologize)$/i;
const vocativeLeadIn = /^(?:(?:and|but|so|well|now|hey|oh|ok|okay|all right|alright|uh|um|yeah|yes|no|wait|look|listen|actually|honestly)[,\s]+)*$/i;
const vocativeFollow = /^,\s+(?:you|you['’]re|you['’]ve|you['’]ll|you['’]d|what|how|why|can|could|do|did|don['’]t|tell|are|have|would|where|when|right)\b/i;

function escapeRe(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function normKey(s) {
    return String(s || "").normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase()
        .replace(/['’.]/g, "").replace(/\s+/g, " ").trim();
}

export function uniqueCreditedFirsts(candidates = []) {
    const counts = new Map(), entries = [];
    for (const p of candidates || []) {
        const name = String(p?.name || "").trim();
        const rawFirst = name.split(/\s+/)[0] || "";
        const k = normKey(rawFirst);
        if (k.length < 3 || !/^[\p{Lu}\p{Lt}][\p{L}’'-]{2,}$/u.test(rawFirst)) continue;
        counts.set(k, (counts.get(k) || 0) + 1);
        entries.push({ first: rawFirst, key: k, name });
    }
    return entries.filter(e => counts.get(e.key) === 1);
}

export function findVocativeHit(text, rawFirst) {
    const re = new RegExp(`(?<![\\p{L}\\p{N}_])${escapeRe(rawFirst)}(?![\\p{L}\\p{N}_’'])`, "gu");
    for (const m of text.matchAll(re)) {
        const idx = m.index, end = idx + m[0].length;
        const before = text.slice(0, idx), after = text.slice(end);
        // Pattern 1: sentence-final or clause-final vocative ", Name[.!?]"
        if (/,\s+$/.test(before) && /^[.!?](?:\s|$|["'”’)\]])/.test(after)) {
            const preComma = before.replace(/,\s+$/, "").trim();
            const lastWord = (preComma.match(/[\p{L}\p{N}’'-]+$/u) || [""])[0];
            const isCapName = /^[\p{Lu}\p{Lt}]/u.test(lastWord) && !/^(?:I|OK|FYI|OMG)$/i.test(lastWord);
            if (!lastWord || isCapName) continue;
            if (vocativeStopBefore.test(preComma) && !vocativeAllowedPhrase.test(preComma)) continue;
            return { index: idx, end };
        }
        // Pattern 2: parenthetical second-person vocative "to your point, Name," / "like you were saying, Name,"
        if (/,\s+$/.test(before) && /^,(?:\s|$)/.test(after)) {
            const preComma = before.replace(/,\s+$/, "").trim();
            if (vocativeSecondPerson.test(preComma)) return { index: idx, end };
        }
        // Pattern 3: sentence-initial vocative "Name, you/what/how/..."
        if (vocativeFollow.test(after)) {
            const sentenceStart = Math.max(before.lastIndexOf("."), before.lastIndexOf("!"), before.lastIndexOf("?"));
            const lead = before.slice(sentenceStart + 1).trim();
            if (vocativeLeadIn.test(lead)) return { index: idx, end };
        }
    }
    return null;
}

export function vocativeVotes(turns, candidates = []) {
    const firsts = uniqueCreditedFirsts(candidates);
    const votes = new Map(); // fullName -> Map(speakerId -> { weight, index })
    const addressedBy = new Map(); // fullName -> Map(speakerId -> count)
    if (!firsts.length) return { votes, addressedBy, hits: [] };
    const hits = [];
    for (let i = 0; i < turns.length; i++) {
        const sp = Number(turns[i].speaker);
        if (sp < 0) continue;
        const text = turns[i].text || "";
        const prev = i > 0 ? Number(turns[i - 1].speaker) : -1;
        const next = i + 1 < turns.length ? Number(turns[i + 1].speaker) : -1;
        for (const { first, name } of firsts) {
            if (!text.includes(first)) continue;
            const hit = findVocativeHit(text, first);
            if (!hit) continue;
            if (!addressedBy.has(name)) addressedBy.set(name, new Map());
            const by = addressedBy.get(name);
            by.set(sp, (by.get(sp) || 0) + 1);

            let target = -1, weight = 0;
            if (prev >= 0 && prev === next && prev !== sp) {
                target = prev;
                weight = 2;
            } else {
                const nearEnd = text.length - hit.end <= 140;
                const nearStart = hit.index <= 140;
                if (nearEnd && !nearStart && next >= 0 && next !== sp) {
                    target = next;
                    weight = 1;
                } else if (nearStart && !nearEnd && prev >= 0 && prev !== sp) {
                    target = prev;
                    weight = 1;
                } else if (nearEnd && next >= 0 && next !== sp && (prev < 0 || prev === sp)) {
                    target = next;
                    weight = 1;
                } else if (nearStart && prev >= 0 && prev !== sp && (next < 0 || next === sp)) {
                    target = prev;
                    weight = 1;
                }
            }
            hits.push({ i, at: hit.index, sp, name, target, weight });
            if (target >= 0 && weight > 0) {
                if (!votes.has(name)) votes.set(name, new Map());
                const table = votes.get(name);
                const cur = table.get(target) || { weight: 0, index: i };
                cur.weight += weight;
                table.set(target, cur);
            }
        }
    }
    return { votes, addressedBy, hits };
}

// Keep one self-introduction and one exchange per voice, even near the end
// of an episode. Offsets refer to the original text and original turn IDs.
export function speakerEvidence(turns, candidates = []) {
    const introductions = new Map(), exchanges = new Map();
    turns.forEach(({speaker, text}, i) => {
        if (speaker < 0) return;
        const self = text.match(fullIntro) || text.match(signOff) || text.match(suffix);
        const cue = self || text.match(selfCue);
        const score = self ? 3 : cue && /^this is$/i.test(cue[0]) ? 1 : 2;
        if (cue && (introductions.get(speaker)?.score ?? 0) < score)
            introductions.set(speaker, { i, at: cue.index, score });
        const reply = turns[i+1]?.speaker;
        if (reply == null || reply < 0 || reply === speaker) return;
        const hit = text.match(direct) || text.match(address) || text.match(greeting);
        if (!hit) return;
        const rank = direct.test(hit[0]) || /joined by|joining us|take it away|over to you/i.test(hit[0]) ? 2 : 1;
        if ((exchanges.get(reply)?.score ?? 0) < rank) exchanges.set(reply, { i, at: hit.index, score: rank });
    });
    const picks = new Map();
    for (const {i,at} of exchanges.values()) {
        picks.set(i, at);
        if (!picks.has(i+1)) picks.set(i+1, 0);
    }
    // Pull in the clearest vocative address per credited host/guest so compact prompts
    // see conversational name evidence even when speakers never say "I'm ...".
    const byName = new Map();
    for (const h of vocativeVotes(turns, candidates).hits) {
        const score = h.weight || 0.5;
        if ((byName.get(h.name)?.score ?? 0) < score) byName.set(h.name, { ...h, score });
    }
    for (const h of byName.values()) {
        if (!picks.has(h.i)) picks.set(h.i, h.at);
        if (h.i + 1 < turns.length && Number(turns[h.i + 1].speaker) === h.target && !picks.has(h.i + 1)) {
            picks.set(h.i + 1, 0);
        } else if (h.i > 0 && Number(turns[h.i - 1].speaker) === h.target && !picks.has(h.i - 1)) {
            picks.set(h.i - 1, 0);
        }
    }
    for (const {i,at} of introductions.values()) picks.set(i, at);
    return picks;
}

// For scripts without capitalization, require an exact credited name.
export function introducesCreditedName(text, name) {
    if (!text.includes(name)) return false;
    if (/^\p{Script=Arabic}+(?: \p{Script=Arabic}+)+$/u.test(name)) {
        return new RegExp("(?:^|[،,.!?\\s])(?:اسمي|معكم) " + name + "(?=$|[،,.!?؟])", "u").test(text);
    }
    // A guest announcement ending in "NAMEです" is not a self-introduction.
    if (!compactName.test(name)) return false;
    return new RegExp("(?:^|[，。！？、,.!?\\s])(?:我是" + name +
        "|(?:私は|저는\\s*)?" + name + "(?:です|でした|입니다))(?=$|[，。！？、,.!?\\s])", "u").test(text);
}
