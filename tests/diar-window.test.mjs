import assert from "node:assert/strict";
import test from "node:test";
import { embeddingWindow } from "../web/diar_features.js";

test("speaker windows retain right context and reuse one bounded buffer", async () => {
    for (const count of [1, 340, 341, 379, 380, 999, 1000, 1001, 1020, 2000, 85013]) {
        const seen = [];
        const read = embeddingWindow(count, 2, 1000, 380, async (first, out) => {
            seen.push(first);
            for (let i = 0; i < out.length; i++) out[i] = first * 2 + i;
        });
        let backing;
        for (let start = 0; start < count; start += 340) {
            const end = Math.min(count, start + 380);
            const part = await read(start, end);
            backing ??= part.buffer;
            assert.equal(part.buffer, backing);
            assert.ok(backing.byteLength <= 1380 * 2 * 4);
            assert.equal(part.length, (end - start) * 2);
            for (let i = 0; i < part.length; i++) assert.equal(part[i], start * 2 + i);
        }
        assert.deepEqual(seen, Array.from({ length: Math.ceil(count / 1000) }, (_, i) => i * 1000));
    }
});
