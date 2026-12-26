import assert from "node:assert/strict";
import { adaptiveDpSegment } from "../../web/chapters.js";
import { core } from "../../web/core_wasm.js";

const beats = Array.from({ length: 1400 }, () => ({ start: 30, end: 30 }));
const data = new Float32Array(beats.length).fill(1);
const solve = duration => adaptiveDpSegment(data, 1, beats, duration);

// Nearly a million legal segments. A single pass needs no gain cache.
const before = core.memory.buffer.byteLength;
assert.deepEqual(solve(470), { cuts: [], chosenLam: 0.25, varEp: 0.05 });
assert.ok(core.memory.buffer.byteLength - before < 1024 * 1024);

// At 630 s a split is required. Every legal cut leaves exactly 600 s
// and ties for best score. The dense solver picks the earliest index.
for (let i = 0; i < 2; i++) {
    assert.deepEqual(solve(630), { cuts: [3], chosenLam: 0.25, varEp: 0.05 });
    assert.ok(core.memory.buffer.byteLength <= 4 * 1024 * 1024);
}

// With wider embeddings the solver bounds uncached scores on later passes.
// These results are from the dense solver on #7. At the initial penalty
// there is no cut. A later pass must still find the uncached topic change.
const dim = 16;
const vectors = new Float32Array(beats.length * dim);
for (let i = 0; i < beats.length; i++) {
    beats[i].start = beats[i].end = 30 + i / 1000;
    vectors[i * dim] = i < 1218 ? 1 : -1;
}
assert.deepEqual(adaptiveDpSegment(vectors, dim, beats, 600, { lamScale: 2500 }), {
    cuts: [1218], chosenLam: 565.499982357025, varEp: 0.45239998588562,
});

// Tiny perturbations break the tie at beat 3. Keep f32 accumulation order.
let seed = 123;
for (let i = 0; i < vectors.length; i++) {
    seed = seed * 16807 % 2147483647;
    const noise = (seed / 2147483647 - 0.5) * Math.sqrt(12 / dim) * 0.0001;
    vectors[i] = (i % dim === 0 ? 1 : 0) + noise;
}
assert.deepEqual(adaptiveDpSegment(vectors, dim, beats, 630), {
    cuts: [5], chosenLam: 0.25, varEp: 0.05,
});
assert.ok(core.memory.buffer.byteLength <= 4 * 1024 * 1024);
