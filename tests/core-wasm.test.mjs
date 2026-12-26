import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import { gzipSync } from "node:zlib";

test("shared browser core loads without imports and fits the transfer budget", async () => {
    const bytes = await readFile(new URL("../web/podcast_core.wasm", import.meta.url));
    const module = await WebAssembly.compile(bytes);
    assert.deepEqual(WebAssembly.Module.imports(module), []);

    // Limit cold transfers to about four seconds of payload at 1 Mbit/s.
    const compressed = gzipSync(bytes, { level: 6 }).byteLength;
    assert.ok(compressed <= 480 * 1024, `podcast_core.wasm grew to ${compressed} gzip bytes`);
});
