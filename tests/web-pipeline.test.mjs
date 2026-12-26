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

test("transcript first prepares speakers immediately and releases the GPU after the last word", async t => {
    const { runSpeechTasks } = await import("../web/speech.js");
    const transcript = Promise.withResolvers();
    const events = [];
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        postMessage(message) {
            if (message.transcriptReady) {
                events.push("release");
                this.onmessage({ data: { result: { diarRes: "labels" } } });
            } else {
                assert.equal(message.deferGpu, true);
                events.push("prepare");
            }
        }
        terminate() { events.push("stop"); }
    };
    const job = runSpeechTasks(new Float32Array(), { backend: "webgpu", deferGpu: true }, async () => {
        events.push("transcribe");
        const words = await transcript.promise;
        events.push("complete");
        return words;
    }, assert.fail, assert.fail);
    assert.deepEqual(events, ["prepare", "transcribe"]);
    transcript.resolve(["hello"]);
    assert.deepEqual(await job, { words: ["hello"], diarRes: "labels" });
    assert.deepEqual(events, ["prepare", "transcribe", "complete", "release", "stop"]);
});

test("a failed speaker worker can fall back after transcript-first processing", async t => {
    const { runSpeechTasks } = await import("../web/speech.js");
    const transcript = Promise.withResolvers();
    const stopped = Promise.withResolvers();
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        postMessage(message) {
            assert.ok(!message.transcriptReady);
            this.onerror({ message: "unavailable" });
        }
        terminate() { stopped.resolve(); }
    };
    const job = runSpeechTasks([], { backend: "webgpu", deferGpu: true }, () => transcript.promise,
        assert.fail, err => assert.equal(err.message, "unavailable"),
        async (_, options) => {
            assert.equal(options.gpuReady, undefined);
            return { diarRes: "fallback" };
        });
    await stopped.promise;
    transcript.resolve([]);
    assert.deepEqual(await job, { words: [], diarRes: "fallback" });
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

test("saved episode IDs use the feed and stable GUID, falling back to the enclosure", async () => {
    const { episodeId } = await import("../web/library.js");
    const a = { guid: "123", audio: "https://example.com/1" };
    const b = { ...a, audio: "https://example.com/2" };
    const id = await episodeId("feed?token=secret", a);
    assert.match(id, /^[a-f0-9]{64}$/);
    assert.equal(id, await episodeId("feed?token=secret", b));
    assert.notEqual(id, await episodeId("other", a));
    assert.notEqual(await episodeId("feed", { audio: a.audio }), await episodeId("feed", { audio: b.audio }));
});

test("early naming rejects new speakers, late introductions and changed excerpts", async () => {
    const { compactSpeakerPrompt, sameSpeakerEvidence } = await import("../web/speaker_prompts.js");
    const turns = Array.from({ length: 20 }, (_, i) => ({
        speaker: i % 2, start: i, end: i + 1, text: "More news."
    }));
    const prompt = extra => compactSpeakerPrompt({}, [], [...turns, ...extra]);
    const initial = prompt([]);
    assert.ok(sameSpeakerEvidence(initial, prompt([turns[0]])));
    assert.ok(!sameSpeakerEvidence(initial, prompt([{ ...turns[0], speaker: 3 }])));
    assert.ok(!sameSpeakerEvidence(initial, prompt([{ ...turns[0], text: "I'm Sam Jones." }])));
    assert.ok(!sameSpeakerEvidence(initial, initial.replace("More", "Less")));
    assert.ok(!sameSpeakerEvidence(initial, undefined));
});

test("late speaker evidence, ads and chapters reach the same early model worker", async t => {
    const messages = [];
    const final = Promise.withResolvers(), chapters = Promise.withResolvers();
    let worker;
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        constructor() { assert.ok(!worker); worker = this; }
        postMessage(message) { messages.push(message); }
        terminate() { this.closed = true; }
    };
    const turn = { speaker: 1, text: "Hi.", start: 0, end: 1 };
    const job = runLlmTasksInBrowser({
        turns: [turn], context: {}, finalInputs: final.promise, chapterPrompts: chapters.promise,
    });
    assert.equal(messages[0].early, true);
    assert.deepEqual(messages[0].speakerIds, [1]);
    final.resolve({ turns: [turn, { ...turn, speaker: 2 }], adPrompts: ["ad"], recovery: { status: "recovered" } });
    chapters.resolve(["title"]);
    await Promise.all([final.promise, chapters.promise]);
    assert.deepEqual(messages[1].final.speakerIds, [1, 2]);
    assert.deepEqual(messages[1].final.adPrompts, ["ad"]);
    assert.equal(messages[1].final.recovery.status, "recovered");
    assert.deepEqual(messages[2].chapterPrompts, ["title"]);
    worker.onmessage({ data: { type: "done", result: { speakers: [] } } });
    await job;
    assert.ok(worker.closed);
});

test("cancelling the transcript stops early speaker identification", async t => {
    let closed = false;
    const controller = new AbortController();
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        postMessage() {}
        terminate() { closed = true; }
    };
    const job = runLlmTasksInBrowser({
        turns: [], context: {}, finalInputs: new Promise(() => {}), signal: controller.signal,
    });
    controller.abort();
    await assert.rejects(job, { name: "AbortError" });
    assert.ok(closed);
});

test("late worker messages cannot publish names after cancellation or replace finalized labels", async t => {
    let worker;
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        constructor() { worker = this; }
        postMessage() {}
        terminate() {}
        reply(type, result) { this.onmessage({ data: { type, result } }); }
    };
    const names = [];
    const opts = {
        context: {}, turns: [{ speaker: 0, start: 0, end: 1, text: "I'm Alex Lee." }],
        onSpeakers: result => names.push(result.speakers[0].name),
    };
    const controller = new AbortController();
    const cancelled = runLlmTasksInBrowser({ ...opts, signal: controller.signal });
    controller.abort();
    await assert.rejects(cancelled, { name: "AbortError" });
    const result = { speakers: [{ id: 0, name: "Alex Lee", role: "host", evidence: 0 }] };
    worker.reply("speakers", result);
    assert.deepEqual(names, []);

    const job = runLlmTasksInBrowser(opts);
    worker.reply("speakers", result);
    assert.deepEqual(names, ["Alex Lee"]);
    worker.reply("error", undefined);
    await assert.rejects(job);
    worker.reply("speakers", { speakers: [] });
    assert.deepEqual(names, ["Alex Lee"]);
});

test("model storage still exports the same language list as the feed", async () => {
    const { LANGUAGES } = await import("../web/asr/languages.js");
    const store = await import("../web/asr/modelstore.js");
    assert.equal(store.LANGUAGES, LANGUAGES);
});

test("feed startup stays within budget and workers avoid top-level-await core_wasm.js", async () => {
    const { readFileSync } = await import("node:fs");
    const { fileURLToPath } = await import("node:url");
    const importRe = /(?:^|\n)\s*(?:import|export)\s+(?:[^'"]*?\s+from\s+)?["'](\.[^"']+)["']/g;
    function collectImports(entryUrl, seen = new Set()) {
        const href = entryUrl.href;
        if (seen.has(href)) return seen;
        seen.add(href);
        const src = readFileSync(fileURLToPath(entryUrl), "utf8");
        for (const m of src.matchAll(importRe)) {
            collectImports(new URL(m[1], entryUrl), seen);
        }
        return seen;
    }
    const entry = new URL("../web/app.js", import.meta.url);
    const html = readFileSync(new URL("./index.html", entry), "utf8");
    const modules = collectImports(entry);
    for (const [, href] of html.matchAll(/<link rel="modulepreload"[^>]*href="([^"]+)"/g)) {
        collectImports(new URL(href, entry), modules);
    }
    const startup = [...modules];
    assert.ok(!startup.some(url => url.endsWith("/core_wasm.js")), "feed setup must work without the processing core");
    assert.ok(!startup.some(url => url.endsWith("/asr/modelstore.js")), "language selection must not load model storage");
    for (const module of ["player.js", "details.js", "exports.js"]) {
        assert.ok(!startup.some(url => url.endsWith("/" + module)), `cold feed must not fetch ${module}`);
    }
    const inline = [...html.matchAll(/<script[^>]*>([\s\S]*?)<\/script>/g)]
        .reduce((sum, match) => sum + Buffer.byteLength(match[1]), 0);
    const bytes = startup.reduce((sum, url) => sum + readFileSync(new URL(url)).length, inline);
    assert.ok(bytes < 149_240, `startup JS (${bytes} bytes) must stay below 10% of the original 1,492,398 bytes`);

    for (const workerFile of ["../web/llm_worker.js", "../web/diar_worker.js", "../web/embed_worker.js"]) {
        const graph = [...collectImports(new URL(workerFile, import.meta.url))];
        assert.equal(
            graph.some(u => u.endsWith("/core_wasm.js")),
            false,
            `${workerFile} must not statically import core_wasm.js (top-level await drops initial Worker postMessage)`,
        );
    }
});


test("a failed fused speaker step retries on the original graph", async t => {
    const { runSpeechTasks } = await import("../web/speech.js");
    const options = { backend: "webgpu", optimizeStep: "fused" };
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        postMessage(request) {
            assert.equal(request.optimizeStep, "fused");
            this.onmessage({ data: { error: "unsupported rotation" } });
        }
        terminate() {}
    };
    const result = await runSpeechTasks([], options, async () => [], assert.fail,
        error => assert.match(error.message, /unsupported rotation/),
        async (_, retry) => {
            assert.deepEqual(retry, { backend: "webgpu", optimizeStep: false });
            return { diarRes: "original" };
        });
    assert.equal(options.optimizeStep, "fused");
    assert.equal(result.diarRes, "original");
});

test("work on long episodes follows the shorter of speech and completed speaker frames", async () => {
    const { speechPrefix } = await import("../web/combine.js");
    for (const first of ["transcript", "speakers"]) {
        const calls = [];
        const prefix = speechPrefix((segments, end, scores) => {
            assert.ok(segments.every(s => s.end <= scores.frames * 0.01));
            calls.push([segments.length, end]);
        });
        const transcript = Array.from({ length: 32 }, (_, i) => ({ end: 30 * (i + 1) }));
        const speakers = { frames: 50500 };
        const methods = { transcript, speakers };
        prefix[first](methods[first]);
        assert.deepEqual(calls, []);
        const other = first === "transcript" ? "speakers" : "transcript";
        prefix[other](methods[other]);
        assert.deepEqual(calls, [[16, 480]]);
        prefix.speakers({ frames: 56000 });
        prefix.speakers({ frames: 57000 });
        prefix.speakers({ frames: 110000 });
        prefix.speakers(undefined); // Worker failure disables any stale scores.
        prefix.transcript([...transcript, { end: 1080 }]);
        assert.deepEqual(calls, [[16, 480], [19, 570], [32, 960]]);
    }
});

test("speaker previews do not resolve the final result or continue on page fallback", async t => {
    const { runSpeechTasks } = await import("../web/speech.js");
    const scores = { frames: 2, probs: new Float32Array(16) };
    let preview;
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        postMessage(options) {
            assert.equal(options.streamScores, true);
            this.onmessage({ data: { label: "partial", progress: 0.6, scores } });
            this.onmessage({ data: { error: "failed step" } });
        }
        terminate() {}
    };
    const result = await runSpeechTasks([], { streamScores: true }, async () => [],
        (label, fraction, partial) => { preview = [label, fraction, partial]; },
        () => {}, async (_, options) => {
            assert.ok(!options.streamScores);
            return { diarRes: "fresh" };
        });
    assert.deepEqual(preview, ["partial", 0.6, scores]);
    assert.equal(result.diarRes, "fresh");
});
