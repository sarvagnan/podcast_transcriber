import test from "node:test";
import assert from "node:assert/strict";
import { setImmediate } from "node:timers/promises";
import { scheduleGeneration, verifyAdWindow } from "../web/generation.js";
import { runLlmTasksInBrowser } from "../web/speaker_id.js";

test("generated titles take priority at the first free slot, with each ad checked once", async () => {
    const chapters = Promise.withResolvers(), firstAd = Promise.withResolvers(), events = [];
    const job = scheduleGeneration(chapters.promise, 3, async i => {
        events.push(i);
        if (i === 0) await firstAd.promise;
    }, async titles => events.push(...titles));
    await setImmediate();
    assert.deepEqual(events, [0]);
    chapters.resolve(["title"]);
    await setImmediate();
    assert.deepEqual(events, [0]);
    firstAd.resolve();
    assert.equal((await job).earlyAds, 1);
    assert.deepEqual(events, [0, "title", 1, 2]);
});

test("ready chapters keep their order and disabled stages do not block work", async () => {
    for (const n of [0, 2]) {
        const events = [];
        const result = await scheduleGeneration(Promise.resolve(["chapter"]), n,
            async i => events.push(i), async prompts => events.push(...prompts));
        assert.equal(result.earlyAds, 0);
        assert.deepEqual(events, n ? ["chapter", 0, 1] : ["chapter"]);
    }
});

test("resolved speaker names are available before titles and reused in the final result", async t => {
    let worker, early;
    const old = globalThis.Worker;
    t.after(() => { if (old) globalThis.Worker = old; else delete globalThis.Worker; });
    globalThis.Worker = class {
        constructor() { worker = this; }
        postMessage() {}
        terminate() { this.done = true; }
    };
    const turns = [{ text: "Welcome", speaker: 0, start: 0, end: 5 }];
    const job = runLlmTasksInBrowser({
        turns, context: { show: {}, episode: {} }, onSpeakers: result => { early = result.speakers; },
    });
    const speakers = [{ id: 0, name: "Speaker 0", role: "unknown", evidence: -1 }];
    worker.onmessage({ data: { type: "speakers", result: { speakers } } });
    assert.equal(early[0].name, "Speaker 0");
    assert.ok(!worker.done);
    worker.onmessage({ data: { type: "done", result: { speakers, chapterTitles: [] } } });
    assert.equal((await job).speakers, early);
    assert.ok(worker.done);
});

function mockEngine(parts) {
    return {
        stopped: 0,
        async interruptGenerate() { this.stopped++; },
        chat: { completions: { async *create(request) {
            assert.ok(request.stream && request.stream_options.include_usage);
            for (const content of parts) yield { choices: [{ delta: { content } }] };
            yield { choices: [], usage: { completion_tokens: 13 } };
        } } },
    };
}

test("ad verification stops only after a complete negative verdict and collects final usage", async () => {
    for (const label of ["house_promo", "intro_billboard", "editorial_content", "non_ad_clip"]) {
        const prefix = label === "editorial_content" ? ["<think>\n", "\n</think>\n\n"] : [];
        const engine = mockEngine([...prefix, '\n{ "ver', 'dict" : "', label, '"', ',', ' "explanation":']);
        const result = await verifyAdWindow(engine, {});
        assert.equal(engine.stopped, 1);
        assert.equal(result.negative, true);
        assert.equal(result.verdict, label);
        assert.equal(result.usage.completion_tokens, 13);
    }
});

test("ad verification keeps external ads, partial verdicts and invalid output for the parser", async () => {
    for (const text of [
        '{"verdict":"external_ad","explanation":"house_promo","ads":[]}',
        '{"verdict":"non_ad_clip', '{"verdict":"non_ad_clip_other",',
        'bad output', '{"explanation":"editorial_content","verdict":"external_ad"}',
    ]) {
        const engine = mockEngine([...text]);
        const result = await verifyAdWindow(engine, {});
        assert.equal(engine.stopped, 0);
        assert.equal(result.negative, false);
        assert.equal(result.content, text);
    }
});
