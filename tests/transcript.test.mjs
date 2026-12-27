import test from "node:test";
import assert from "node:assert/strict";
import { callJson } from "../web/core_wasm.js";
import { restoreText, wordsText } from "../web/transcript.js";

function checkParity(words, text) {
    const joined = callJson("pc_words_text_json", { words })?.text ?? "";
    assert.equal(wordsText(words), joined);
    const expected = callJson("pc_restore_text_json", { words, text });
    const actual = restoreText(words, text);
    if (expected?.changed) assert.deepEqual(actual, expected.words);
    else assert.strictEqual(actual, words);
}

test("join verbatim separators and preserve identity on exact matches", () => {
    const words = [
        { text: "你好", before: "ignored", start: 0, end: 1, speaker: 2, speakerProb: 0.8 },
        { text: "！", before: "" },
        { text: "e\u0301", before: "\t  " },
        { text: "🌍", before: null },
        { text: "", before: "\n" },
        { text: "مرحبا" },
    ];
    const text = "你好！\t  e\u0301 🌍\n مرحبا";
    checkParity(words, text);
    assert.equal(wordsText(words), text);
    assert.strictEqual(restoreText(words, text), words);
    checkParity([{ text: "" }], "");
    checkParity([], "extra");
});

test("restore mismatches with Rust punctuation, whitespace and Unicode alignment", () => {
    const words = [{ text: "猫", start: 0 }, { text: "🙂", before: "", start: 1 }];
    for (const text of ["「猫」\u00a0  (🙂)！", "猫 🙂", "猫🐾🙂", "猫", "猫🙂\ud800", 42]) {
        checkParity(words, text);
    }
    checkParity([{ text: "é" }], "e\u0301");
    checkParity([{ text: "A", extra: { label: "B" } }], "A!");
});

test("malformed tokens and unusual JSON shapes follow the WASM decoder", () => {
    for (const word of [
        null, "bad", {}, { text: 1 }, { text: "A", before: false },
        { text: "\ud800" }, { text: "A", before: "\udfff" },
        { text: "A", start: "\udfff" }, { text: "A", extra: { value: "\ud800" } },
        { text: "A", toJSON: () => ({ text: "B" }) },
        Object.create({ text: "A" }), Object.defineProperty({}, "text", { value: "A" }),
    ]) {
        checkParity([word, { text: "B" }], "A B!");
    }
    checkParity([{ text: "\ud83c" }, { before: "", text: "\udf0d" }], "🌍");
    checkParity({ 0: { text: "A" }, length: 1 }, "A");
    checkParity([{ text: "A!", toJSON: () => ({ text: "A" }) }], "A!");
    const invalid = [{ text: "A", start: 1n }];
    assert.throws(() => wordsText(invalid), TypeError);
    assert.throws(() => restoreText(invalid, "A"), TypeError);
});
