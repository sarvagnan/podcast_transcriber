import test from "node:test";
import assert from "node:assert/strict";
import { setImmediate } from "node:timers/promises";
import { prepareSelectedModel } from "../web/startup.js";
import { fetchCached } from "../web/asr/modelstore.js";

test("selection starts loading immediately and transfers ownership once, in either completion order", async () => {
    for (const modelFirst of [false, true]) {
        const pending = Promise.withResolvers(), controller = new AbortController();
        let loads = 0, disposals = 0;
        const loaded = { transcriber: { dispose() { disposals++; } } };
        const selection = prepareSelectedModel(() => {
            loads++;
            return pending.promise;
        }, controller.signal);
        assert.equal(loads, 1);
        if (modelFirst) {
            pending.resolve(loaded);
            await setImmediate();
        }
        selection.downloaded();
        const handle = selection.take();
        if (!modelFirst) pending.resolve(loaded);
        assert.equal(await handle, loaded);
        assert.throws(() => selection.take(), /already claimed/);
        assert.ok(selection.timings.downloadMs >= 0);
        assert.ok(selection.timings.modelReadyMs >= 0);
        controller.abort();
        await setImmediate();
        assert.equal(disposals, 0);
        assert.equal(loads, 1);
    }
});

test("cancelled or failed audio requests release prepared and late models exactly once", async () => {
    for (const modelFirst of [true, false]) {
        const pending = Promise.withResolvers(), controller = new AbortController();
        let disposals = 0;
        const selection = prepareSelectedModel(() => pending.promise, controller.signal);
        if (!modelFirst) controller.abort();
        pending.resolve({ transcriber: { dispose() { disposals++; } } });
        await setImmediate();
        controller.abort();
        await setImmediate();
        assert.equal(disposals, 1);
        assert.throws(() => selection.take(), { name: "AbortError" });
    }
});

test("a model failure before audio completes is observed and reported on handoff", async () => {
    const c = new AbortController();
    const selection = prepareSelectedModel(async () => { throw Error("model unavailable"); }, c.signal);
    await setImmediate();
    selection.downloaded();
    await assert.rejects(selection.take(), /model unavailable/);
});

test("cancelling selection interrupts an in-flight model transfer", async t => {
    const c = new AbortController();
    const started = Promise.withResolvers();
    t.mock.method(globalThis, "fetch", async (url, { signal }) => {
        assert.equal(signal, c.signal);
        started.resolve();
        return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason)));
    });
    const old = globalThis.location;
    globalThis.location = new URL("https://example.org/");
    t.after(() => { if (old) globalThis.location = old; else delete globalThis.location; });
    const loading = fetchCached("https://example.org/test.bin", "test", undefined, c.signal);
    await started.promise;
    c.abort();
    await assert.rejects(loading, { name: "AbortError" });
});

test("an already cancelled selection starts no model work", () => {
    const c = new AbortController();
    c.abort();
    let started = false;
    assert.throws(() => prepareSelectedModel(async () => { started = true; }, c.signal), { name: "AbortError" });
    assert.equal(started, false);
});
