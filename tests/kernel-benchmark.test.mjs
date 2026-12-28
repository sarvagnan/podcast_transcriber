import assert from "node:assert/strict";
import test from "node:test";
import { outputsMatch } from "../web/asr/kernel_benchmark.js";

for (const [type, Bits, one, infinity, sign] of [
    ["f16", Uint16Array, 0x3c00, 0x7c00, 0x8000],
    ["f32", Uint32Array, 0x3f800000, 0x7f800000, 0x80000000],
]) {
    test(`${type} probes require identical finite output bits and a nonzero result`, () => {
        const match = (...bits) => outputsMatch(new Bits(bits).buffer, type);
        assert.ok(match(one, sign, one, sign));
        assert.ok(!match(one, one + 1));
        assert.ok(!match(one, 0, one, sign));
        assert.ok(!match(0, sign, 0, sign));
        for (const invalid of [infinity, infinity + sign, infinity + 1])
            assert.ok(!match(one, invalid, one, invalid));
    });
}
