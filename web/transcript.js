// Transcript spacing and punctuation alignment (podcast_core/src/transcript.rs).

import { callJson } from "./core_wasm.js";

// Mirror words_text for plain tokens with numeric timing/speaker metadata.
// Leave other shapes and invalid Unicode to the WASM JSON decoder.
function joinedText(words) {
    if (!Array.isArray(words) || words.toJSON || !String.prototype.isWellFormed) return null;
    let result = "";
    for (let i = 0; i < words.length; i++) {
        const word = words[i];
        if (!word || Object.getPrototypeOf(word) !== Object.prototype || word.toJSON) return null;
        let text, before;
        for (const key in word) {
            if (key === "text") text = word.text;
            else if (key === "before") before = word.before;
            else if (key === "start" && typeof word.start === "number") continue;
            else if (key === "end" && typeof word.end === "number") continue;
            else if (key === "speaker" && typeof word.speaker === "number") continue;
            else if (key === "speakerProb" && typeof word.speakerProb === "number") continue;
            else return null;
        }
        if (typeof text !== "string" || !text.isWellFormed()) return null;
        if (before != null && (typeof before !== "string" || !before.isWellFormed())) return null;
        if (i) result += before ?? " ";
        result += text;
    }
    return result;
}

export function wordsText(words) {
    if (!words?.length) return "";
    return joinedText(words) ?? callJson("pc_words_text_json", { words })?.text ?? "";
}

export function restoreText(words, text) {
    if (!words?.length || !text || joinedText(words) === text) return words;
    const res = callJson("pc_restore_text_json", { words, text });
    return res?.changed ? res.words : words;
}
