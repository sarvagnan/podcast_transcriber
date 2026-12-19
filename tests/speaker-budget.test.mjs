import test from "node:test";
import assert from "node:assert/strict";
import { compactSpeakerPrompt, fittingPrompts, SPEAKER_OUTPUT_TOKENS } from "../web/speaker_prompts.js";
import { speakerEvidence } from "../web/speaker_evidence.js";
import { buildSpeakerPrompt } from "../web/rss.js";

test("full and compact prompts retain late exchanges and sign-offs with original turn numbers", () => {
    const turns = Array.from({ length: 53 }, (_, i) => ({
        speaker: i % 2, start: i, end: i + 1, text: "Discussion. ".repeat(50),
    }));
    turns[50].text += "Joining us from London is Henry Grant. What's up, Henry?";
    turns[51].text = "Glad to be here.";
    turns[52].text += "Carla Müller ist mein Name.";
    for (const prompt of [
        buildSpeakerPrompt("", turns, speakerEvidence(turns)),
        compactSpeakerPrompt({}, [], turns), compactSpeakerPrompt({}, [], turns, true),
    ]) {
        assert.match(prompt, /\[50\] Speaker 0: .*Henry Grant/);
        assert.match(prompt, /\[51\] Speaker 1: Glad to be here/);
        assert.match(prompt, /\[52\] Speaker 0: .*Carla Müller ist mein Name/);
    }
});

test("compact speaker prompts retain credits and evidence from late speakers", () => {
    const turns = Array.from({ length: 40 }, (_, i) => ({
        start: i * 10, end: i * 10 + 9, speaker: Math.floor(i / 5),
        text: "Discussion. ".repeat(50) + "I'm Person " + Math.floor(i / 5),
    }));
    const context = { episode: { show_notes: "A long note. ".repeat(1000) } };
    for (const short of [false, true]) {
        const prompt = compactSpeakerPrompt(context, [{ name: "Florence Ion", role: "host" }], turns, short);
        assert.match(prompt, /Florence Ion \(host\)/);
        for (let id = 0; id < 8; id++) {
            assert.ok(prompt.includes(`Speaker ${id}: 45s`));
            assert.ok(prompt.includes(`I'm Person ${id}`));
        }
        assert.ok(prompt.length < 8000);
    }
});

test("the model counts tokens for the system and user prompts with reply and template room reserved", async () => {
    const budget = 4096 - SPEAKER_OUTPUT_TOKENS - 128;
    const engine = { async tokenize(text) { return new Int32Array(text.length * 2); } };
    const exact = "a".repeat(budget / 2 - "system\n".length);
    assert.deepEqual(await fittingPrompts(engine, "system", [exact + "a", exact, "small"]), [exact, "small"]);
    assert.deepEqual(await fittingPrompts(engine, "system", [exact + "a"]), []);
});

test("older runtimes without a tokenizer use a conservative UTF-8 byte bound", async () => {
    assert.deepEqual(await fittingPrompts({}, "system", ["語".repeat(1500), "short"]), ["short"]);
});

test("compact prompts prefer a full self-introduction over an earlier generic cue", () => {
    const turns = [{ speaker: 0, start: 0, end: 60, text: "This is Weekly. ".repeat(30) + "I'm Alex Lee." }];
    for (const short of [true, false]) {
        assert.match(compactSpeakerPrompt({}, [], turns, short), /I'm Alex Lee/);
    }
});

test("compact prompts include credited vocatives and published chapters mentioning credited names", () => {
    const turns = Array.from({ length: 45 }, (_, i) => ({
        speaker: i % 3, start: i * 10, end: (i + 1) * 10, text: "Topic talk. ".repeat(30),
    }));
    turns[0].text = "I'm stressed. Let me tell you why.";
    turns[39].text = "It really broke everything.";
    turns[40].text = "I agree with you, Casey. That was rough.";
    turns[41].text = "Right, totally.";
    const candidates = [
        { name: "Marco Example", role: "host" },
        { name: "Casey Sample", role: "host" },
        { name: "John Demo", role: "host" },
    ];
    const chapters = [
        { startTime: 0, title: "Casey's stressed" },
        { startTime: 200, title: "General news" },
    ];
    for (const short of [false, true]) {
        const prompt = compactSpeakerPrompt({}, candidates, turns, short, undefined, chapters);
        assert.match(prompt, /Published chapters: 0:00:00 Casey's stressed/);
        assert.match(prompt, /\[40\] Speaker 1: .*I agree with you, Casey/);
    }
});
