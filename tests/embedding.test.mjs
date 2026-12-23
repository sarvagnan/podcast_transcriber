import test from "node:test";
import assert from "node:assert/strict";
import { embedBeats } from "../web/chapters.js";

const desktop = { hardwareConcurrency: 8, deviceMemory: 8, userAgentData: { mobile: false } };
const texts = Array.from({ length: 221 }, (_, i) => String(i));

function mockWorkers(t, fail = -1) {
    const workers = [];
    const original = { Worker: globalThis.Worker, crossOriginIsolated: globalThis.crossOriginIsolated };
    t.after(() => {
        for (const [key, value] of Object.entries(original)) {
            if (value === undefined) delete globalThis[key];
            else globalThis[key] = value;
        }
    });
    globalThis.crossOriginIsolated = true;
    globalThis.Worker = class {
        constructor() {
            this.id = workers.length;
            workers.push(this);
        }
        postMessage(data) {
            this.data = data;
            setImmediate(() => {
                if (this.stopped) return;
                if (fail === this.id) return this.onerror({ message: "no memory" });
                this.onmessage({ data: { type: "ready" } });
                setImmediate(() => {
                    if (!this.stopped) this.onmessage({ data: {
                        type: "done", dim: 1, embeddings: Float32Array.from(data.texts),
                    } });
                });
            });
        }
        terminate() { this.stopped = true; }
    };
    return workers;
}

test("parallel chapter work waits for the model cache and preserves batch boundaries and order", async t => {
    const workers = mockWorkers(t);
    const task = embedBeats(texts, "model", null, null, desktop);
    assert.equal(workers.length, 1);
    const result = await task;
    assert.equal(result.workers, 3);
    assert.deepEqual(result.embeddings, Float32Array.from(texts));
    assert.deepEqual(workers.map(w => w.data.texts.length), [96, 64, 61]);
    assert.ok(workers.every(w => w.data.threads === 2 && w.stopped));
});

test("capable desktops missing both hints preserve embedding order across workers", async t => {
    mockWorkers(t);
    const browser = { gpu: {}, hardwareConcurrency: 8, maxTouchPoints: 0, platform: "MacIntel" };
    const result = await embedBeats(texts, "model", null, null, browser);
    assert.equal(result.workers, 3);
    assert.deepEqual(result.embeddings, Float32Array.from(texts));
    for (const other of [{ maxTouchPoints: 1 }, { deviceMemory: 4 }, { hardwareConcurrency: 4 }]) {
        const single = await embedBeats(texts, "model", null, null, { ...browser, ...other });
        assert.equal(single.workers, 1);
    }
});

test("mobile, insufficient desktop signals, short episodes and non-isolated pages stay on one worker", async t => {
    const workers = mockWorkers(t);
    await embedBeats(texts, "model", null, null, { ...desktop, userAgentData: { mobile: true } });
    await embedBeats(texts, "model", null, null, { ...desktop, deviceMemory: undefined });
    await embedBeats(texts.slice(0, 65), "model", null, null, desktop);
    globalThis.crossOriginIsolated = false;
    await embedBeats(texts, "model", null, null, desktop);
    assert.equal(workers.length, 4);
    assert.ok(workers.every(w => !w.data.threads && w.stopped));
});

test("secondary worker failure releases the pool before retrying all beats once", async t => {
    const workers = mockWorkers(t, 1);
    const result = await embedBeats(texts, "model", null, null, desktop);
    assert.equal(result.workers, 1);
    assert.deepEqual(result.embeddings, Float32Array.from(texts));
    assert.equal(workers.length, 4);
    assert.equal(workers.at(-1).data.threads, undefined);
    assert.ok(workers.every(w => w.stopped));
});

test("model load errors propagate without duplicate downloads", async t => {
    const workers = mockWorkers(t, 0);
    await assert.rejects(embedBeats(texts, "model", null, null, desktop), /no memory/);
    assert.equal(workers.length, 1);
    assert.ok(workers[0].stopped);
});
