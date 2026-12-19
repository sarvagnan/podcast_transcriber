// A missing separator means one space, including for episodes saved before
// separators were recorded. An empty separator means adjacent timed tokens.
export function wordsText(words) {
    return words.map((w, i) => (i ? w.before ?? " " : "") + w.text).join("");
}

// The aligner omits tokens with no acoustic labels (including punctuation).
// Keep those characters with a neighbouring anchor, without changing any times.
// Match in order, never guessing positions when the two representations disagree.
export function restoreText(words, text) {
    if (!words?.length || !text || wordsText(words) === text) return words;
    const result = [];
    let cursor = 0;
    for (const word of words) {
        const token = word.text.trim();
        const at = text.indexOf(token, cursor);
        if (!token || at < 0) return words;
        const gap = text.slice(cursor, at);
        let prefix = gap;
        const next = { ...word };
        if (result.length) {
            // A comma belongs to the preceding word, an opening quote to the next.
            const [, tail, space, head] = gap.match(/^([^\s\p{Ps}\p{Pi}]*)(\s*)([\s\S]*)$/u);
            result.at(-1).text += tail;
            if (space === " ") delete next.before;
            else next.before = space;
            prefix = head;
        }
        next.text = prefix + token;
        result.push(next);
        cursor = at + token.length;
    }
    result.at(-1).text += text.slice(cursor);
    return result;
}
