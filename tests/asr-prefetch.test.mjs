import test from "node:test";
import assert from "node:assert/strict";
import { prefetchFeatures } from "../web/asr/prefetch.js";

function mockWorker(t) {
    const original = globalThis.Worker;
    t.after(() => {
        if (original) globalThis.Worker = original;
        else delete globalThis.Worker;
    });
    let worker;
    globalThis.Worker = class {
        messages = [];
        constructor() { worker = this; }
        postMessage(data, transfer) { this.messages.push(structuredClone(data, { transfer })); }
        terminate() { this.closed = true; }
    };
    const mel = Float32Array.of(0.5);
    const queue = prefetchFeatures(mel);
    assert.deepEqual(worker.messages, [{ mel }]);
    return { worker, queue };
}

test("feature lookahead transfers only the next slice and consumes its result once", t => {
    const { worker, queue } = mockWorker(t);
    const pcm = Float32Array.of(1, 2, 3, 4, 5, 6);
    const a = pcm.subarray(0, 2), b = pcm.subarray(2, 4), c = pcm.subarray(4);
    assert.equal(queue.advance(a, b), undefined);
    assert.equal(worker.messages[1].audio.buffer.byteLength, 8);
    assert.deepEqual(worker.messages[1].audio, Float32Array.of(3, 4));
    const data = { data: Float32Array.of(12), frames: 1, ms: 4 };
    worker.onmessage({ data });
    assert.equal(queue.advance(b, c), data);
    assert.deepEqual(worker.messages[2].audio, Float32Array.of(5, 6));
    worker.onmessage({ data: { ...data, ms: 7 } });
    assert.equal(queue.advance(c).ms, 7);
    assert.equal(worker.messages.length, 3);
    assert.equal(queue.advance(c), undefined);
    assert.equal(pcm.byteLength, 24);
    queue.stop();
    assert.ok(worker.closed);
});

test("a prediction for skipped audio is never used", t => {
    const { worker, queue } = mockWorker(t);
    queue.advance(Float32Array.of(1), Float32Array.of(2));
    worker.onmessage({ data: { ms: 5 } });
    assert.equal(queue.advance(Float32Array.of(3)), undefined);
    queue.stop();
});

test("a late worker can catch up without building a queue or using stale features", t => {
    const { worker, queue } = mockWorker(t);
    const [a, b, c, d] = [1, 2, 3, 4].map(x => Float32Array.of(x));
    queue.advance(a, b);
    assert.equal(queue.advance(b, c), undefined);
    assert.equal(worker.messages.length, 2);
    worker.onmessage({ data: { ms: 10 } });
    assert.equal(queue.advance(c, d), undefined);
    assert.deepEqual(worker.messages[2].audio, d);
    worker.onmessage({ data: { ms: 2 } });
    assert.equal(queue.advance(d).ms, 2);
    queue.stop();
});

for (const failure of ["onerror", "onmessageerror", "postMessage"]) {
    test(`feature fallback does not wait or retry after ${failure}`, t => {
        const { worker, queue } = mockWorker(t);
        const audio = Float32Array.of(2);
        if (failure === "postMessage") worker.postMessage = () => { throw Error("transfer failed"); };
        queue.advance(Float32Array.of(1), audio);
        if (failure.startsWith("on")) worker[failure]();
        assert.equal(queue.advance(audio, audio), undefined);
        assert.ok(worker.closed);
        queue.stop();
    });
}
