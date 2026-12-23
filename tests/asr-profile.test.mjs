import test from "node:test";
import assert from "node:assert/strict";
import { profileAsr, profileSpeechOverlap } from "../web/asr/profile.js";

test("ASR totals retain sub-millisecond precision and count wall time outside chunk processing", () => {
    const segments = [
        { start: 0, end: 31, text: "private", timing: { features: 1.5, encoder: 2, decoder: 8, align: 2, tokens: 3 } },
        { start: 31, end: 42, words: [], timing: { features: 0.25, encoder: 1, decoder: 2, tokens: 1 } },
    ];
    const result = profileAsr(segments, 20);
    assert.deepEqual(result, {
        featuresMs: 1.75, encoderMs: 3, decoderMs: 10, alignmentMs: 2, tokens: 4,
        prefetchedChunks: 0, prefetchedMs: 0, otherMs: 3.25, tokensPerSecond: 400,
        chunks: [
            { start: 0, end: 31, featuresMs: 1.5, encoderMs: 2, decoderMs: 8, alignmentMs: 2, tokens: 3 },
            { start: 31, end: 42, featuresMs: 0.25, encoderMs: 1, decoderMs: 2, alignmentMs: 0, tokens: 1 },
        ],
    });
});

test("prefetched features overlap recognition and do not reduce unmeasured wall time", () => {
    const result = profileAsr([
        { start: 0, end: 30, timing: { features: 2, encoder: 4, decoder: 3, tokens: 2 } },
        { start: 30, end: 40, timing: { features: 0, encoder: 2, decoder: 1, prefetchedMs: 3, tokens: 1 } },
    ], 13);
    assert.equal(result.featuresMs, 2);
    assert.equal(result.prefetchedChunks, 1);
    assert.equal(result.prefetchedMs, 3);
    assert.equal(result.chunks[1].prefetchedMs, 3);
    assert.equal(result.otherMs, 1);
});

test("an empty run has no decoder throughput", () => {
    const result = profileAsr([], 0.5);
    assert.equal(result.tokensPerSecond, null);
    assert.equal(result.otherMs, 0.5);
    assert.deepEqual(result.chunks, []);
});

test("speaker overlap counts only the intersecting parts of encoder runs", () => {
    const segments = [100, 120, 140].map(encoderStart => ({
        timing: { features: 0, encoder: 10, decoder: 10, tokens: 1, encoderStart },
    }));
    const asr = { device: "webgpu", runStartMs: 30, runMs: 60, profile: profileAsr(segments, 60, 100) };
    const diarize = { backend: "webgpu", runStartMs: 20, profile: { preparationMs: 12, gpuWaitMs: 3, stepMs: 38 } };
    // Relative to ASR the speaker steps span [5, 43]. Decoder gaps are excluded.
    assert.deepEqual(profileSpeechOverlap(asr, diarize), {
        encoderOverlapMs: 18, speakerTailMs: 0, transcriptTailMs: 17,
    });
    diarize.profile.gpuWaitMs = 58;
    assert.deepEqual(profileSpeechOverlap(asr, diarize), {
        encoderOverlapMs: 0, speakerTailMs: 38, transcriptTailMs: 0,
    });
    assert.equal(profileSpeechOverlap(asr, { ...diarize, backend: "wasm" }), null);
    assert.equal(profileSpeechOverlap({ ...asr, device: "wasm" }, diarize), null);
});

test("interleaved speaker embedding time is excluded from GPU overlap", () => {
    const asr = { device: "webgpu", runStartMs: 10, runMs: 35,
        profile: { chunks: [{ encoderStartMs: 10, encoderMs: 20 }] } };
    const diarize = { backend: "webgpu", runStartMs: 15,
        profile: { stepIntervals: [[0, 9], [20, 28]], preparationMs: 11, gpuWaitMs: 0, stepMs: 17 } };
    assert.deepEqual(profileSpeechOverlap(asr, diarize), {
        encoderOverlapMs: 9, speakerTailMs: 0, transcriptTailMs: 2,
    });
});
