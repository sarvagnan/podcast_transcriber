import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { adaptiveDpSegment } from "../web/chapters.js";
import { core } from "../web/core_wasm.js";

// Exact outputs from the dense solver at f202337, including f32 tie breaking.
function flat(starts, duration, options) {
    const beats = starts.map((start, i) => ({ start, end: starts[i + 1] ?? duration }));
    return adaptiveDpSegment(new Float32Array(beats.length).fill(1), 1, beats, duration, options);
}

test("short episodes keep the original minimum length and earliest tied predecessor", () => {
    assert.deepEqual(flat([0, 30, 60, 90, 120], 150), { cuts: [], chosenLam: 0, varEp: 0 });
    const starts = Array.from({ length: 10 }, (_, i) => i * 30);
    assert.deepEqual(flat(starts, 300, { minLen: 2, lamScale: 0 }).cuts, []);
    assert.deepEqual(flat(starts, 300, { minLen: 2, minPerChapterMin: 2 }), {
        cuts: [2, 6], chosenLam: 0.25, varEp: 0.05,
    });
});

test("the first overlong endpoint stops a row even if invalid and followed by earlier beats", () => {
    const starts = [0, 1, 30, 32, 220, 40, 42, 44, 46, 48, 50, 52];
    assert.deepEqual(flat(starts, 230, { minLen: 2, minPerChapterMin: 1 }).cuts, [2, 9]);
});

test("lambda search preserves gap and music bonuses, skipped beats and nonfinite components", () => {
    const beats = Array.from({ length: 117 }, (_, i) => ({
        start: 13 * i,
        end: 13 * (i + 1) - (i % 13 === 2 ? 2.5 : 0.2),
        speaker: i % 17 === 0 ? "Theme Music" : "Host",
    }));
    let seed = 123;
    const data = Float32Array.from({ length: beats.length * 7 }, () => {
        seed = seed * 16807 % 2147483647;
        return (seed / 2147483647 - 0.5) * Math.sqrt(12 / 7);
    });
    data[4] = NaN;
    data[111] = Infinity;
    data[142] = -Infinity;
    assert.deepEqual(adaptiveDpSegment(data, 7, beats, beats.length * 13, { minLen: 4, lamScale: 0.2 }), {
        cuts: [24, 28, 37, 44, 81, 112], chosenLam: 1.7804466897869347, varEp: 0.9871470365909516,
    });
});

test("8,000 beats at 384 dimensions stay below one tenth of the dense WASM footprint", () => {
    const n = 8000;
    const dim = 384;
    const beats = Array.from({ length: n }, (_, i) => ({
        start: 8 * i, end: 8 * (i + 1) - 0.2, speaker: "Speaker " + (i % 3),
    }));
    const data = new Float32Array(n * dim);
    for (let i = 0; i < n; i++) data[i * dim] = 1;
    assert.deepEqual(adaptiveDpSegment(data, dim, beats, n * 8), {
        cuts: Array.from({ length: 106 }, (_, i) => 50 + i * 75), chosenLam: 0.25, varEp: 0.05,
    });
    // WASM linear memory cannot shrink. The dense build reached 270 MiB.
    assert.ok(core.memory.buffer.byteLength < 27 * 1024 * 1024);
});

test("repeated timestamps keep late cuts beyond the gain cache across lambda passes", () => {
    const beats = Array.from({ length: 3100 }, () => ({ start: 30, end: 30, speaker: "Host" }));
    const data = new Float32Array(beats.length).fill(1).fill(-1, 2898);
    assert.deepEqual(adaptiveDpSegment(data, 1, beats, 600, { lamScale: 5000 }), {
        cuts: [2898], chosenLam: 609.1529435883203, varEp: 0.2436611774353281,
    });
});

test("a 4 MiB WASM limit forces cache fallback without changing tied cuts", () => {
    // A fresh instance is necessary because WebAssembly memory never shrinks.
    const fixture = new URL("./fixtures/chapter-dp-limited.mjs", import.meta.url);
    execFileSync(process.execPath, ["--wasm-max-mem-pages=64", fileURLToPath(fixture)]);
});
