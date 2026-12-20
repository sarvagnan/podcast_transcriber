import test from "node:test";
import assert from "node:assert/strict";

import { classifyAdsFromBeats, maskDaiTurnsForSpeakerId } from "../web/ad_classifier.js";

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
