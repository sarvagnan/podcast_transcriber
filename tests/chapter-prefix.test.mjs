import test from "node:test";
import assert from "node:assert/strict";
import { combineTranscript, prefixTranscript, speakerStalls, speechPrefix, UNKNOWN } from "../web/combine.js";
import { buildBeats, startChapterEmbeddings } from "../web/chapters.js";

const speakerMap = new Map([[UNKNOWN, { name: "Unknown speaker" }]]);
function recording(seconds) {
    const probs = new Float32Array(seconds * 800);
    const segments = [];
    for (let s = 0; s < seconds; s += 30) {
        const words = [];
        for (let j = 0; j < 60; j++) {
            const i = s * 2 + j;
            const start = i * 50 + 29;
            const speaker = Math.floor(i / 16) % 3;
            // Low-confidence carry, a weak flicker, and sentences spanning chunks.
            for (let f = start; f < start + 20; f++) {
                if (i % 23 === 0) continue;
                if (i % 19 === 0) probs[f * 8 + (speaker + 1) % 3] = 0.6;
                else probs[f * 8 + speaker] = 0.95;
            }
            words.push({ start: start / 100, end: (start + 20) / 100,
                text: String(i) + (i % 13 === 0 ? "。”" : ""), before: i % 7 ? " " : "" });
        }
        segments.push({ end: s + 30, words });
    }
    return { segments, scores: { probs, frames: seconds * 100, unresolved: [] } };
}

function full(segments, scores) {
    return combineTranscript(segments.flatMap(s => s.words), scores).turns;
}

for (const first of ["transcript", "speakers"]) {
    test("speculative batches and opening turns match every full join with " + first + " first", t => {
        const { segments, scores } = recording(1800);
        const join = prefixTranscript();
        const sent = [];
        const original = globalThis.Worker;
        t.after(() => {
            if (original) globalThis.Worker = original;
            else delete globalThis.Worker;
        });
        globalThis.Worker = class {
            postMessage({ texts, append, batchSize }) {
                if (texts) assert.equal(batchSize, 32);
                assert.equal((texts ?? append).length % 32, 0);
                sent.push(...(texts ?? append));
            }
        };
        let early, prompt, ready, callbacks = 0;
        const prefix = speechPrefix((items, seconds, separated) => {
            const { turns, unchanged } = join(items, separated);
            const expected = full(items, separated);
            assert.deepEqual(turns, expected);
            if (callbacks++) assert.ok(unchanged > 0);
            if (!prompt && turns.length > 20) prompt = turns.slice(0, -1);
            if (early) early.update(turns, unchanged);
            else early = startChapterEmbeddings(turns, null, speakerMap);
            if (early) ready ??= seconds;
            const beats = buildBeats(expected.slice(0, -1), speakerMap);
            assert.deepEqual(sent, beats.slice(0, beats.length - beats.length % 32)
                .map(b => b.speaker + ": " + b.text));
        });
        if (first === "speakers") prefix.speakers(scores);
        else prefix.transcript(segments);
        for (let i = 1; i <= segments.length; i++) {
            if (first === "speakers") prefix.transcript(segments.slice(0, i));
            else prefix.speakers({ ...scores, frames: i * 3000, probs: scores.probs.subarray(0, i * 24000) });
        }
        assert.equal(ready, 480);
        assert.equal(callbacks, 15);
        assert.deepEqual(prompt, full(segments.slice(0, 16), scores).slice(0, -1));
        assert.ok(sent.length >= 192);
    });
}

test("prefix replay revisits clipped words, open sentences, and replacement inputs", () => {
    const { segments, scores } = recording(120);
    const join = prefixTranscript();
    segments[0].words.push({ start: 30, end: 30, text: "End?" });
    scores.probs[3000 * 8 + 2] = 0.99;
    const first = { ...scores, frames: 3000, probs: scores.probs.subarray(0, 24000) };
    assert.deepEqual(join(segments.slice(0, 1), first).turns, full(segments.slice(0, 1), first));
    assert.deepEqual(join(segments, scores).turns, full(segments, scores));
    segments[0] = { ...segments[0], words: segments[0].words.slice(5) };
    assert.deepEqual(join(segments, scores), { turns: full(segments, scores), unchanged: 0 });
    const replacement = { ...scores, probs: scores.probs.slice() };
    replacement.probs.fill(0, 0, 12000);
    assert.ok(speakerStalls(segments[0].words, replacement).length);
    assert.deepEqual(join(segments, replacement), { turns: full(segments, replacement), unchanged: 0 });
});

test("no premature commitment without sentence boundaries or enough beats", () => {
    const { segments, scores } = recording(60);
    for (const s of segments) for (const w of s.words) w.text = "word";
    const join = prefixTranscript();
    assert.deepEqual(join([], scores), { turns: [], unchanged: 0 });
    for (let i = 1; i <= segments.length; i++) {
        const items = segments.slice(0, i);
        const result = join(items, scores);
        assert.deepEqual(result, { turns: full(items, scores), unchanged: 0 });
        assert.equal(startChapterEmbeddings(result.turns), null);
    }
});

test("a four-hour prefix replays bounded word and score windows on ordinary speech", () => {
    const { segments, scores } = recording(14400);
    const join = prefixTranscript();
    let frames = 0, words = 0, result, last;
    const subarray = scores.probs.subarray.bind(scores.probs);
    scores.probs.subarray = (a, b) => {
        frames += (b - a) / 8;
        return subarray(a, b);
    };
    const prefix = speechPrefix(items => {
        last = items;
        result = join(items, scores);
        for (const turn of result.turns.slice(result.unchanged)) words += turn.words.length;
    });
    prefix.speakers(scores);
    for (let i = 1; i <= segments.length; i++) prefix.transcript(segments.slice(0, i));
    assert.ok(frames > 0 && frames < 2 * scores.frames);
    assert.ok(words < 2 * segments.length * 60);
    assert.ok(last.length >= segments.length - 2);
    assert.deepEqual(result.turns, full(last, scores));
});
