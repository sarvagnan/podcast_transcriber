import assert from "node:assert/strict";
import test from "node:test";
import { embeddingWindow } from "../web/diar_features.js";

test("speaker windows retain right context and reuse one bounded buffer", async () => {
    for (const count of [1, 340, 341, 379, 380, 999, 1000, 1001, 1020, 2000, 85013]) {
        const seen = [];
        const read = embeddingWindow(count, 2, 1000, 380, async (first, out) => {
            seen.push(first);
            for (let i = 0; i < out.length; i++) out[i] = first * 2 + i;
        });
        let backing;
        for (let start = 0; start < count; start += 340) {
            const end = Math.min(count, start + 380);
            const part = await read(start, end);
            backing ??= part.buffer;
            assert.equal(part.buffer, backing);
            assert.ok(backing.byteLength <= 1380 * 2 * 4);
            assert.equal(part.length, (end - start) * 2);
            for (let i = 0; i < part.length; i++) assert.equal(part[i], start * 2 + i);
        }
        assert.deepEqual(seen, Array.from({ length: Math.ceil(count / 1000) }, (_, i) => i * 1000));
    }
});

test("devices with memory hints start streaming at the 15-minute overlap threshold", async t => {
    const { Diarizer } = await import("../web/diarize.js");
    const original = Object.getOwnPropertyDescriptor(navigator, "deviceMemory");
    Object.defineProperty(navigator, "deviceMemory", { configurable: true, value: 8 });
    t.after(() => {
        if (original) Object.defineProperty(navigator, "deviceMemory", original);
        else delete navigator.deviceMemory;
    });

    const model = new Diarizer();
    model.melFilters = new Float32Array(128 * 257);
    model.silenceEmbeds = new Float32Array(512);
    const audio = new Float32Array(900 * 16000);
    // Stop after two calls. Eager preparation reads a second block before any step.
    async function firstCalls(samples, gpuReady) {
        const calls = [];
        const stop = new DOMException("Cancelled", "AbortError");
        model.embedSess = { run() {
            calls.push("embed");
            if (calls.length === 2) throw stop;
            return { embeds: { data: new Float32Array(1000 * 512) } };
        } };
        model.stepSess = { run() { calls.push("step"); throw stop; } };
        await assert.rejects(model.diarize(samples, { gpuReady }), error => error === stop);
        return calls;
    }
    assert.deepEqual(await firstCalls(audio.subarray(0, -1)), ["embed", "embed"]);
    assert.deepEqual(await firstCalls(audio), ["embed", "step"]);
    assert.deepEqual(await firstCalls(audio, Promise.resolve()), ["embed", "embed"]);
});

test("streaming without device hints and transcript-first preparation give identical speaker inputs", async () => {
    const { Diarizer } = await import("../web/diarize.js");
    // The third step crosses the 1000-embedding seam. End on a partial frame.
    const audio = new Float32Array((1380 * 8 + 1) * 160 + 7);
    const model = new Diarizer();
    model.backend = "webgpu";
    model.melFilters = new Float32Array(128 * 257);
    model.silenceEmbeds = new Float32Array(512);
    const events = [], inputs = [];
    model.embedSess = { run({ features }) {
        const frames = features.dims[1];
        events.push(frames);
        return { embeds: { data: new Float32Array(Math.ceil(frames / 8) * 512).fill(frames) } };
    } };
    model.stepSess = { run({ embeds }) {
        events.push("step");
        inputs.push(embeds.data.slice());
        return { logits: { data: new Float32Array(embeds.dims[1] * 64) } };
    } };
    await model.diarize(audio);
    assert.deepEqual(events, [8000, "step", "step", 3041, "step", "step", "step"]);
    const streamed = inputs.splice(0);
    events.length = 0;
    await model.diarize(audio, { gpuReady: { then(resolve) { events.push("release"); resolve(); } } });
    assert.deepEqual(events, [8000, 3041, "release", "step", "step", "step", "step", "step"]);
    assert.deepEqual(inputs, streamed);
});

test("shared scores publish immutable frames without the model's lookahead", async t => {
    const { Diarizer } = await import("../web/diarize.js");
    const { readFile } = await import("node:fs/promises");
    const model = new Diarizer();
    const bytes = await readFile(new URL("../web/assets/mel_filters.bin", import.meta.url));
    model.melFilters = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    model.silenceEmbeds = new Float32Array(512);
    const frames = 2 * 340 * 8 + 13;
    model.embedSess = { run: () => ({ embeds: { data: new Float32Array(Math.ceil(frames / 8) * 512) } }) };
    let step = 0;
    model.stepSess = { run: ({ embeds }) => ({
        logits: { data: new Float32Array(embeds.dims[1] * 8 * 8).fill(++step) },
    }) };
    const isolated = globalThis.crossOriginIsolated;
    t.after(() => {
        if (isolated === undefined) delete globalThis.crossOriginIsolated;
        else globalThis.crossOriginIsolated = isolated;
    });
    const audio = new Float32Array(frames * 160);
    const previews = [];
    globalThis.crossOriginIsolated = true;
    const final = await model.diarize(audio, {
        streamScores: true,
        onProgress(_, __, scores) {
            if (scores) previews.push({ ...scores, snapshot: scores.probs.slice() });
        },
    });
    assert.deepEqual(previews.map(p => p.frames), [2720, 5440]);
    assert.ok(final.probs.buffer instanceof SharedArrayBuffer);
    assert.ok(final.scoreStream);
    for (const { frames, probs, snapshot, scoreStream } of previews) {
        assert.equal(scoreStream, final.scoreStream);
        assert.equal(probs.buffer, final.probs.buffer);
        assert.equal(probs.length, frames * 8);
        assert.deepEqual(probs, snapshot);
    }
    const retry = await model.diarize(audio, { streamScores: true });
    assert.notEqual(retry.scoreStream, final.scoreStream);
    globalThis.crossOriginIsolated = false;
    step = 0;
    const fallback = await model.diarize(audio, {
        streamScores: true,
        onProgress(_, __, scores) { assert.equal(scores, undefined); },
    });
    assert.ok(fallback.probs.buffer instanceof ArrayBuffer);
    assert.deepEqual(fallback.probs, final.probs);
});
