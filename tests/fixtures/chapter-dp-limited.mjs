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
