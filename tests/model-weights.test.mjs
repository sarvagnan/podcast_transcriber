import test from "node:test";
import assert from "node:assert/strict";
import { releaseModelFile } from "../web/asr/modelstore.js";

test("private weight storage is released at most once", () => {
    const bytes = new Uint8Array(1024);
    const supported = !!bytes.buffer.transfer;
    assert.equal(releaseModelFile(bytes), supported ? 1024 : 0);
    assert.equal(bytes.byteLength, supported ? 0 : 1024);
    assert.equal(releaseModelFile(bytes), 0);
});

test("model cleanup leaves partial views and non-transferable buffers intact", () => {
    const bytes = Uint8Array.of(1,2,3);
    assert.equal(releaseModelFile(bytes.subarray(0, 2)), 0);
    bytes.buffer.transfer = () => { throw Error("cannot transfer"); };
    assert.equal(releaseModelFile(bytes), 0);
    assert.deepEqual([...bytes], [1,2,3]);
});
