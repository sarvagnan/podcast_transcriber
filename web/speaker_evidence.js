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

// Keep one self-introduction and one exchange per voice, even near the end
// of an episode. Offsets refer to the original text and original turn IDs.
export function speakerEvidence(turns) {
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
