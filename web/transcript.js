// Shared Rust/WASM transcript spacing and punctuation alignment
// (source: podcast_core/src/transcript.rs).

import { callJson } from "./core_wasm.js";

export function wordsText(words) {
    if (!words?.length) return "";
    return callJson("pc_words_text_json", { words })?.text ?? "";
}

export function restoreText(words, text) {
    if (!words?.length || !text) return words;
    const res = callJson("pc_restore_text_json", { words, text });
    return res?.changed ? res.words : words;
}
