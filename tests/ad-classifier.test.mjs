import test from "node:test";
import assert from "node:assert/strict";

import { core, readAssetBytes } from "../web/core_wasm.js";
import { classifyAdsFromBeats, maskDaiTurnsForSpeakerId } from "../web/ad_classifier.js";

test("shared WASM still instantiates with the original empty import object", async () => {
    const bytes = await readAssetBytes(new URL("../web/podcast_core.wasm", import.meta.url));
    const { module, instance } = await WebAssembly.instantiate(bytes, {});
    assert.deepEqual(WebAssembly.Module.imports(module), []);
    assert.equal(typeof instance.exports.pc_classify_ads_json, "function");
    assert.equal(typeof instance.exports.pc_ad_stream_begin, "function");
});

test("WASM multimodal ad classifier scores synthetic beats with valid probabilities", async () => {
    const dim = 384;
    const beats = [
        { start: 0, end: 18, speakerId: 2, text: "Listen to Other Show wherever you get your podcasts. New episodes every Tuesday on Apple Podcasts." },
        { start: 18, end: 36, speakerId: 2, text: "Brought to you by Acme Corp. Use promo code SAVE20 for 20 percent off at acme.com/podcast." },
        { start: 40, end: 180, speakerId: 0, text: "Welcome back to Tech Weekly. Today we are discussing software architecture and benchmarks." },
        { start: 181, end: 360, speakerId: 1, text: "Right, and the main improvement we saw was sharing one Rust implementation across browser and native." },
    ];
    const embeddings = new Float32Array(beats.length * dim);
    for (let i = 0; i < beats.length; i++) {
        embeddings[i * dim + (i < 2 ? 0 : 1)] = 1.0;
    }
    const pcm16k = new Float32Array(16000 * 60);
    for (let i = 0; i < pcm16k.length; i++) {
        pcm16k[i] = 0.05 * Math.sin((2 * Math.PI * 440 * i) / 16000);
    }

    const res = await classifyAdsFromBeats({
        beats,
        embeddings,
        dim,
        pcm16k,
        duration: 360,
        showTitle: "Tech Weekly",
        sponsors: [{ name: "Acme Corp" }],
    });

    assert.equal(res.daiProbs.length, beats.length);
    assert.equal(res.allProbs.length, beats.length);
    for (let i = 0; i < beats.length; i++) {
        assert.ok(Number.isFinite(res.daiProbs[i]) && res.daiProbs[i] >= 0 && res.daiProbs[i] <= 1);
        assert.ok(Number.isFinite(res.allProbs[i]) && res.allProbs[i] >= 0 && res.allProbs[i] <= 1);
    }
    // Ad beats with cross-promo + promo code cues should score higher than editorial beats
    assert.ok(res.allProbs[1] > res.allProbs[2], `expected ad beat (${res.allProbs[1]}) > editorial (${res.allProbs[2]})`);
});

test("windowed PCM preserves full-buffer probabilities and episode normalization", async () => {
    // Include short, overlapping, silent and clipped beats and a crossing at a read boundary.
    const beats = [
        { start: -1, end: 0.05 },
        { start: 0.05, end: 0.0999375 },
        { start: 0.123, end: 8.531 },
        { start: 8, end: 12.3 },
        { start: 12.5, end: 15.8 },
        { start: 15.8, end: 20 },
        { start: 21, end: 22 },
    ].map((beat, i) => ({ ...beat, speakerId: i % 2, text: "This is some example text." }));
    const embeddings = new Float32Array(beats.length * 384).fill(0.05);
    const pcm16k = new Float32Array(new SharedArrayBuffer(16 * 16000 * 4 + 16), 16);
    for (let i = 0; i < 12 * 16000; i++) {
        pcm16k[i] = ((i % 137) - 66) / (i < 8 * 16000 ? 127 : 773);
    }
    pcm16k[5000] = NaN;
    pcm16k[12345] = Infinity;
    pcm16k[1968 + 63999] = -0.5;
    pcm16k[1968 + 64000] = 0.5;
    const req = { beats, embeddings, duration: 22 };
    const res = await classifyAdsFromBeats({ ...req, pcm16k });
    // Both heads' exact f32 bits from the original full-episode WASM classifier.
    assert.deepEqual([...new Uint32Array(res.daiProbs.buffer)], [
        939563320, 935043063, 952039207, 1009290771, 1055043390, 992923600, 952326752,
    ]);
    assert.deepEqual([...new Uint32Array(res.allProbs.buffer)], [
        906751739, 906318026, 915778702, 916262455, 937360178, 871304475, 869629173,
    ]);
    assert.deepEqual(await classifyAdsFromBeats({ ...req, pcm16k: Array.from(pcm16k) }), res);

    const missing = await classifyAdsFromBeats(req);
    assert.notDeepEqual(missing.daiProbs, res.daiProbs);
    for (const pcm16k of [new Float32Array(0), new Float32Array(799).fill(1)]) {
        assert.deepEqual(await classifyAdsFromBeats({ ...req, pcm16k }), missing);
    }
});

test("even one long beat keeps WASM memory growth below the size of its PCM", async () => {
    const duration = 180;
    const pcm16k = new Float32Array(duration * 16000).fill(0.125);
    const embeddings = new Float32Array(384).fill(0.05);
    const beats = [{ start: 0, end: duration }];
    const before = core.memory.buffer.byteLength;
    for (let i = 0; i < 2; i++) {
        const res = await classifyAdsFromBeats({ beats, embeddings, duration, pcm16k });
        assert.equal(res.allProbs.length, 1);
    }
    // Linear memory cannot shrink, so the final size also captures peak growth.
    assert.ok(core.memory.buffer.byteLength - before < 2 * 1024 * 1024);
});

test("PCM reads reject invalid lengths, recover after errors and preserve unsigned offsets", async () => {
    const embeddings = new Float32Array(384).fill(0.05);
    const classify = (pcm16k, start = 0) => classifyAdsFromBeats({
        beats: [{ start, end: start + 5 }], embeddings, pcm16k,
    });
    for (const length of [-1, 1.5, NaN, Infinity, 2 ** 32]) {
        await assert.rejects(classify({ length }), RangeError);
    }
    const interrupted = { length: 80000, get 64000() { throw new Error("read failed"); } };
    await assert.rejects(classify(interrupted), /read failed/);

    // A sparse source exercises the final wasm32 sample without a 16 GiB fixture.
    let reads = 0;
    const sparse = { length: 0xffffffff, get 4294967294() { reads++; return 1; } };
    const res = await classify(sparse, 268435);
    assert.equal(res.allProbs.length, 1);
    assert.ok(reads > 0);
});

test("WASM classifier handles empty inputs cleanly", async () => {
    const res = await classifyAdsFromBeats({ beats: [], embeddings: new Float32Array(0) });
    assert.equal(res.daiProbs.length, 0);
    assert.equal(res.allProbs.length, 0);
    assert.deepEqual(res.daiSpans, []);
    assert.deepEqual(res.ads, []);
});

test("maskDaiTurnsForSpeakerId removes DAI block turns and majority-DAI orphan voices", async () => {
    const turns = [
        { speaker: 3, start: 0, end: 25, text: "I'm Alex, host of Other Show." },
        { speaker: 3, start: 26, end: 32, text: "Listen wherever you get your podcasts." },
        { speaker: 0, start: 40, end: 600, text: "Welcome to our show, I'm Jane." },
        { speaker: 1, start: 601, end: 1200, text: "And I'm Sam." },
    ];
    const masked = await maskDaiTurnsForSpeakerId(turns, [{ start: 0, end: 26 }], 1200);
    assert.equal(masked.maskedTurnCount, 2);
    assert.deepEqual(masked.maskedSpeakers, [3]);
    assert.deepEqual(masked.turns, [turns[2], turns[3]]);
});

test("maskDaiTurnsForSpeakerId respects the 60% safety guard", async () => {
    const turns = [
        { speaker: 0, start: 0, end: 500, text: "Long host monologue." },
        { speaker: 1, start: 500, end: 600, text: "Short reply." },
    ];
    const masked = await maskDaiTurnsForSpeakerId(turns, [{ start: 0, end: 500 }], 600);
    assert.equal(masked.maskedTurnCount, 0);
    assert.deepEqual(masked.maskedSpeakers, []);
    assert.equal(masked.turns.length, 2);
});
