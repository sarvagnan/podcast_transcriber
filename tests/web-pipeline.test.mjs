import test from "node:test";
import assert from "node:assert/strict";
import { runLlmTasksInBrowser } from "../web/speaker_id.js";

test("the language model starts before chapter boundaries finish and streams titles", async (t) => {
    const sent = [], titles = [];
    let worker;
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        constructor() { worker = this; }
        postMessage(data) { sent.push(structuredClone(data)); }
        reply(data) { this.onmessage({ data }); }
        terminate() { this.closed = true; }
    };
    const pending = Promise.withResolvers();
    const result = runLlmTasksInBrowser({
        turns: [], doSpeakerId: false, chapterPrompts: pending.promise,
        onChapterTitle: (i, title) => titles.push([i, title]),
    });
    assert.equal(sent.length, 1);
    assert.ok(sent[0].modelId);
    pending.resolve(["excerpt"]);
    await pending.promise;
    assert.deepEqual(sent[1].chapterPrompts, ["excerpt"]);
    worker.reply({ type: "chapter_title", index: 0, title: { title: "News" } });
    assert.deepEqual(titles, [[0, { title: "News" }]]);
    worker.reply({ type: "done", result: { chapterTitles: [{ title: "News" }] } });
    assert.equal((await result).chapterTitles.length, 1);
    assert.ok(worker.closed);
});

test("windowed speaker features match a single pass, including the last partial hop", async () => {
    const { logMel } = await import("../web/asr/features.js");
    const { logMelWindow } = await import("../web/diar_features.js");
    const { readFile } = await import("node:fs/promises");
    const bytes = await readFile(new URL("../web/assets/mel_filters.bin", import.meta.url));
    const filters = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    const audio = Float32Array.from({ length: 160 * 161 + 103 }, (_, i) => Math.sin(i * 0.034));
    const all = logMel(audio, filters, { normalize: false });
    for (let start = 0; start < all.frames; start += 80) {
        const end = Math.min(start + 80, all.frames);
        assert.deepEqual(logMelWindow(audio, filters, start, end), all.data.subarray(start * 128, end * 128));
    }
});

test("failed chapter segmentation releases the waiting language model", async (t) => {
    let closed = false;
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        postMessage() {}
        terminate() { closed = true; }
    };
    await assert.rejects(runLlmTasksInBrowser({
        turns: [], doSpeakerId: false, chapterPrompts: Promise.reject(new Error("segmentation failed")),
    }), /segmentation failed/);
    assert.ok(closed);
});

test("mono and stereo decode at the target rate without a second render", async (t) => {
    const { decodeTo16kMono } = await import("../web/audio.js");
    t.after(() => { delete globalThis.OfflineAudioContext; });
    globalThis.OfflineAudioContext = class {
        constructor(channels, length, rate) {
            assert.deepEqual([channels, length, rate], [1, 1, 16000]);
        }
        async decodeAudioData(channels) {
            return { numberOfChannels: channels.length, getChannelData: i => channels[i] };
        }
    };
    const left = Float32Array.of(0.5, -1), right = Float32Array.of(0, 1);
    const mono = await decodeTo16kMono([left]);
    assert.equal(mono.pcm, left);
    assert.equal(mono.duration, 2 / 16000);
    const stereo = await decodeTo16kMono([left, right]);
    assert.deepEqual(stereo.pcm, Float32Array.of(0.25, 0));
});

test("speaker separation starts alongside transcription and the join waits for both", async t => {
    const { runSpeechTasks } = await import("../web/speech.js");
    const speech = Promise.withResolvers();
    let worker, started = false, finished = false, closed = false;
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        constructor() { worker = this; }
        postMessage() { started = true; }
        terminate() { closed = true; }
    };
    const job = runSpeechTasks(new Float32Array(), {}, () => {
        assert.ok(started);
        return speech.promise;
    });
    job.then(() => { finished = true; });
    speech.resolve(["hello"]);
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(finished, false);
    worker.onmessage({ data: { result: { diarRes: "speakers" } } });
    assert.deepEqual(await job, { words: ["hello"], diarRes: "speakers" });
    assert.ok(closed);
});

test("transcription failure stops the speaker worker", async t => {
    const { runSpeechTasks } = await import("../web/speech.js");
    let stopped = false;
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        postMessage() {}
        terminate() { stopped = true; }
    };
    await assert.rejects(runSpeechTasks(new Float32Array(), {}, async () => {
        throw new Error("transcription failed");
    }), /transcription failed/);
    assert.ok(stopped);
});
