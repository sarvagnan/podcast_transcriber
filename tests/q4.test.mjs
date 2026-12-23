import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { attention } from "../web/asr/attention.js";
import { prepareQ4, q4Plan, tiledShader } from "../web/asr/q4.js";
import { ortShader, portableShader, unrolledShader } from "../web/asr/q4_reference.js";
import { fasterKernel, selectQ4 } from "../web/asr/q4_benchmark.js";

class Device {
    adapterInfo = { vendor: "apple", architecture: "metal-3" };
    features = new Set(["shader-f16", "subgroups"]);
    scopes = [];
    shaders = [];
    pushErrorScope(type) { this.scopes.push(type); }
    async popErrorScope() {
        assert.equal(this.scopes.pop(), "validation");
        return this.error;
    }
    createShaderModule(descriptor) {
        this.shaders.push(descriptor);
        return descriptor;
    }
    async createComputePipelineAsync({ compute }) {
        assert.equal(compute.module, this.shaders.at(-1));
        assert.equal(compute.entryPoint, "main");
    }
}

const winner = { key: q4Plan(new Device()).key, kernel: "tiled-q4" };

test("only a verified choice for this device can override ORT", async () => {
    assert.equal(await prepareQ4(new Device()), null);
    assert.equal(await prepareQ4(new Device(), { ...winner, kernel: "ort" }), null);
    assert.equal(await prepareQ4(undefined, winner), null);
    for (const change of [
        d => { d.adapterInfo.vendor = "other"; },
        d => { d.adapterInfo.architecture = "unknown"; },
        d => d.features.delete("subgroups"),
        d => d.features.delete("shader-f16"),
        d => Object.preventExtensions(d),
        d => { d.createShaderModule = () => assert.fail(); },
    ]) {
        const device = new Device();
        change(device);
        assert.equal(await prepareQ4(device, winner), null);
        assert.equal(device.shaders.length, 0);
    }
});

test("validation and compilation failures leave the original device intact", async () => {
    for (const fail of [
        d => { d.error = new Error("invalid shader"); },
        d => { d.createComputePipelineAsync = async () => { throw Error("unsupported"); }; },
    ]) {
        const device = new Device();
        fail(device);
        assert.equal(await prepareQ4(device, winner), null);
        assert.deepEqual(device.scopes, []);
        assert.equal(device.createShaderModule, Device.prototype.createShaderModule);
    }
});

test("changed ORT shaders pass through and the override stays local to one call", async () => {
    const device = new Device();
    const other = new Device();
    const original = device.createShaderModule;
    const first = await prepareQ4(device, winner);
    assert.equal(device.createShaderModule, original);
    const descriptor = { label: "MatMulNBitsWideTile", code: " ".repeat(6450) };
    const result = await first(async () => {
        await Promise.resolve();
        assert.notEqual(device.createShaderModule, original);
        assert.equal(other.createShaderModule, original);
        return device.createShaderModule(descriptor);
    }, () => assert.fail("changed shader was replaced"));
    assert.equal(result, descriptor);
    assert.equal(device.createShaderModule, original);
    assert.equal(Object.hasOwn(device, "createShaderModule"), false);
});

test("a failed encoder run restores the device and propagates the original error once", async () => {
    const device = new Device();
    const first = await prepareQ4(device, winner);
    let attempts = 0;
    await assert.rejects(first(async () => {
        attempts++;
        throw new Error("encoder failed");
    }, assert.fail), /encoder failed/);
    assert.equal(attempts, 1);
    assert.equal(device.createShaderModule, Device.prototype.createShaderModule);
});

test("a non-Apple GPU can use its measured winner for the exact tested shader", async () => {
    const device = new Device();
    device.adapterInfo = { vendor: "intel", architecture: "test" };
    const first = await prepareQ4(device, { kernel: "tiled-q4", key: q4Plan(device).key });
    let used = 0;
    const descriptor = { label: "MatMulNBitsWideTile", code: ortShader };
    await first(() => {
        const other = { ...descriptor, label: "another kernel" };
        assert.equal(device.createShaderModule(other), other);
        assert.equal(device.createShaderModule(descriptor).code, tiledShader);
    }, () => used++);
    assert.equal(used, 1);
    assert.equal(device.createShaderModule(descriptor), descriptor);
});

const fast = [[10, 7], [8, 7], [9, 8], [9, 11]];
test("the alternative must beat stock by over 5% in at least three rounds", () => {
    assert.equal(fasterKernel(fast, "tiled-q4"), "tiled-q4");
    assert.equal(fasterKernel([[10, 7], [8, 7], [9, 9], [9, 11]], "tiled-q4"), "ort");
    assert.equal(fasterKernel(Array(4).fill([100, 95]), "unrolled-q4"), "ort");
    assert.equal(fasterKernel(Array(4).fill([0, 0]), "unrolled-q4"), "ort");
});

function harness(t) {
    const workers = [], storage = new Map();
    class Worker {
        constructor() { workers.push(this); }
        postMessage(key) { this.key = key; }
        terminate() { this.closed = true; }
        finish(status = "measured", pairs = fast) { this.onmessage({ data: { status, pairs } }); }
    }
    const localStorage = {
        getItem: key => storage.get(key),
        setItem: (key, value) => storage.set(key, value),
    };
    for (const [name, value] of Object.entries({ Worker, localStorage })) {
        const original = Object.getOwnPropertyDescriptor(globalThis, name);
        Object.defineProperty(globalThis, name, { configurable: true, value });
        t.after(() => {
            if (original) Object.defineProperty(globalThis, name, original);
            else delete globalThis[name];
        });
    }
    const adapter = { info: { vendor: "test", architecture: "a" }, features: new Device().features };
    return { workers, storage, adapter };
}

test("repeat visits reuse the result for the same GPU, including a stock win", async t => {
    const { workers, adapter } = harness(t);
    for (const [architecture, kernel] of [["a", "tiled-q4"], ["b", "ort"]]) {
        adapter.info.architecture = architecture;
        const pending = selectQ4(adapter);
        const worker = workers.at(-1);
        assert.equal(worker.key, q4Plan(adapter).key);
        worker.finish("measured", kernel === "ort" ? Array(4).fill([5, 8]) : fast);
        const measured = await pending;
        assert.equal(measured.kernel, kernel);
        assert.ok(worker.closed);
        assert.deepEqual(await selectQ4(adapter), { key: worker.key, kernel, status: "cached" });
    }
    assert.equal(workers.length, 2);
    adapter.features.delete("shader-f16");
    assert.equal((await selectQ4(adapter)).status, "unsupported");
    assert.equal(workers.length, 2);
});

test("a missed deadline terminates the worker and ignores late messages", async t => {
    const { workers, storage, adapter } = harness(t);
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const pending = selectQ4(adapter);
    t.mock.timers.tick(1000);
    const decision = await pending;
    assert.equal(decision.kernel, "ort");
    assert.equal(decision.status, "timeout");
    assert.ok(workers[0].closed);
    workers[0].finish();
    assert.equal(storage.size, 0);
});

test("mismatched output and worker failure both keep stock and allow a retry", async t => {
    const { workers, storage, adapter } = harness(t);
    const mismatch = selectQ4(adapter);
    workers[0].finish("mismatch");
    assert.equal((await mismatch).kernel, "ort");
    const failed = selectQ4(adapter);
    workers[1].onerror();
    assert.equal((await failed).kernel, "ort");
    assert.ok(workers.every(w => w.closed));
    assert.equal(storage.size, 0);
});

test("blocked local storage does not prevent tuning for the current page", async t => {
    const { workers, adapter } = harness(t);
    Object.defineProperty(globalThis, "localStorage", { get() { throw Error("blocked"); } });
    const pending = selectQ4(adapter);
    workers[0].finish();
    assert.equal((await pending).kernel, "tiled-q4");
});

test("portable Q4 requires a timed win and only replaces the exact non-subgroup shader", async t => {
    const { adapter, workers } = harness(t);
    adapter.features.delete("subgroups");
    assert.equal((await selectQ4(adapter)).status, "unsupported");
    assert.equal(workers.length, 0);
    adapter.features.add("timestamp-query");
    const pending = selectQ4(adapter);
    workers[0].finish();
    const choice = await pending;
    assert.equal(choice.kernel, "unrolled-q4");
    const device = new Device();
    device.adapterInfo = adapter.info;
    device.features.delete("subgroups"); // Inference itself needs no timestamps.
    const run = await prepareQ4(device, choice);
    const used = [];
    await run(() => {
        for (const code of [ortShader, portableShader + " "]) {
            const other = { label: "MatMulNBitsWideTile", code };
            assert.equal(device.createShaderModule(other), other);
        }
        const descriptor = { label: "MatMulNBitsWideTile", code: portableShader };
        assert.equal(device.createShaderModule(descriptor).code, unrolledShader);
    }, name => used.push(name));
    assert.deepEqual(used, ["unrolled-q4"]);
    assert.equal(device.createShaderModule, Device.prototype.createShaderModule);
    adapter.features.add("subgroups");
    device.features.add("subgroups");
    assert.equal(await prepareQ4(device, choice), null);
    const retry = selectQ4(adapter);
    assert.equal(workers.length, 2);
    workers[1].finish();
    assert.equal((await retry).kernel, "tiled-q4");
});

test("the portable shader unrolls only the independent rows of the captured ORT kernel", () => {
    assert.doesNotMatch(portableShader, /subgroup/);
    assert.equal((unrolledShader.match(/for \(var m_idx/g) ?? []).length, 1);
    for (let i = 0; i < 32; i++) {
        assert.ok(unrolledShader.includes(`let a = a_data_tile[b_idx][${i}u];`));
        assert.ok(unrolledShader.includes(`results[${i}u] += dot(`));
    }
});

test("both ORT 1.31.1 references match the captured WGSL byte for byte", () => {
    const digest = shader => createHash("sha256").update(shader).digest("hex");
    assert.equal(digest(ortShader), "6934639289a40ebdda5d6f33c85b4321c6376d27a8e2dd6bfb47ec35066b0d33");
    assert.equal(digest(portableShader), "97b53f53d19250ea9560bff46204c836a4eaed6c8800c609f5c657694f815453");
});

function portableHarness(t) {
    const state = harness(t);
    const { adapter } = state;
    adapter.features.delete("subgroups");
    adapter.features.add("timestamp-query");
    const device = new Device();
    device.features.delete("subgroups");
    device.adapterInfo = adapter.info;
    return { ...state, device };
}

test("attention and Q4 can win independently and the cache remembers both decisions", async t => {
    const { workers, adapter, device } = portableHarness(t);
    const pending = selectQ4(adapter);
    workers[0].onmessage({ data: { status: "measured", pairs: Array(4).fill([5, 8]), attentionPairs: fast } });
    const choice = await pending;
    assert.equal(choice.kernel, "ort");
    assert.equal(choice.attention, true);
    const cached = await selectQ4(adapter);
    assert.equal(cached.status, "cached");
    assert.equal(cached.attention, true);
    const first = await prepareQ4(device, cached);
    let calls = 0;
    await first(() => {
        for (const desc of [
            { label: "MatMul", code: attention.reference + " " },
            { label: "MatMul", code: portableShader },
            { label: "other", code: attention.reference },
            { label: "MatMulNBitsWideTile", code: portableShader },
        ]) assert.equal(device.createShaderModule(desc), desc);
        const result = device.createShaderModule({ label: "MatMul", code: attention.reference });
        assert.equal(result.code, attention.shader);
    }, assert.fail, () => calls++);
    assert.equal(calls, 1);
    assert.equal(device.createShaderModule, Device.prototype.createShaderModule);
});

test("a timeout during the attention test preserves verified Q4 without caching a partial run", async t => {
    const { workers, adapter, storage } = portableHarness(t);
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const pending = selectQ4(adapter);
    workers[0].onmessage({ data: { status: "measured", pending: true, pairs: fast } });
    t.mock.timers.tick(1000);
    const result = await pending;
    assert.equal(result.kernel, "unrolled-q4");
    assert.ok(!result.attention);
    assert.equal(storage.size, 0);
    assert.ok(workers[0].closed);
});

test("failed attention compilation leaves the Q4 optimization active", async t => {
    const { workers, adapter, device } = portableHarness(t);
    const pending = selectQ4(adapter);
    workers[0].onmessage({ data: { status: "measured", pairs: fast, attentionPairs: fast } });
    device.createComputePipelineAsync = async ({ compute }) => {
        if (compute.module.code === attention.shader) throw new Error("unsupported");
    };
    const first = await prepareQ4(device, await pending);
    const used = [];
    await first(() => {
        const desc = { label: "MatMul", code: attention.reference };
        assert.equal(device.createShaderModule(desc), desc);
        const result = device.createShaderModule({ label: "MatMulNBitsWideTile", code: portableShader });
        assert.equal(result.code, unrolledShader);
    }, name => used.push(name), assert.fail);
    assert.deepEqual(used, ["unrolled-q4"]);
});

test("the ORT attention source matches the capture and each output is updated once per K", () => {
    assert.equal(createHash("sha256").update(attention.reference).digest("hex"),
        "a812ef3e1252f275d600df9744cb4eeda75d5cfeec9dc2c00b7041f0642504d8");
    assert.equal(attention.shader.match(/for \(var k = 0; k < tileInner;/g).length, 1);
    assert.equal(attention.shader.match(/acc\[\d\]\[\d\] \+=/g).length, 16);
    for (let i = 0; i < 4; i++)
        for (let j = 0; j < 4; j++)
            assert.ok(attention.shader.includes(`acc[${i}][${j}] += a${i} * b${j};`));
});

test("a vectorized first chunk does not prevent later scalar attention from being optimized", async t => {
    const { device } = portableHarness(t);
    const { key, kernel } = q4Plan(device);
    const run = await prepareQ4(device, { key, kernel, attention: true });
    const q4 = { label: "MatMulNBitsWideTile", code: portableShader };
    const vector = { label: "MatMul", code: "different layout" };
    const scalar = { label: "MatMul", code: attention.reference };
    await run(() => {
        assert.equal(device.createShaderModule(q4).code, unrolledShader);
        assert.equal(device.createShaderModule(vector), vector);
    }, name => assert.equal(name, kernel), assert.fail);
    assert.equal(device.createShaderModule, Device.prototype.createShaderModule);
    let used = 0;
    await run(() => {
        assert.equal(device.createShaderModule(q4), q4);
        assert.equal(device.createShaderModule(scalar).code, attention.shader);
    }, assert.fail, () => used++);
    assert.equal(used, 1);
    await run(() => {
        assert.equal(device.createShaderModule, Device.prototype.createShaderModule);
    }, assert.fail, assert.fail);
});

function noHintDesktop(t) {
    const original = Object.getOwnPropertyDescriptor(globalThis, "navigator");
    Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
        gpu: {}, hardwareConcurrency: 8, maxTouchPoints: 0, platform: "MacIntel", userAgent: "test",
    } });
    t.after(() => {
        if (original) Object.defineProperty(globalThis, "navigator", original);
        else delete globalThis.navigator;
    });
}

test("slow desktop tuning publishes verified projections while attention is still pending", async t => {
    noHintDesktop(t);
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const { workers, adapter, storage } = portableHarness(t);
    const ready = [];
    const pending = selectQ4(adapter, partial => ready.push(partial));
    t.mock.timers.tick(1150);
    assert.equal(ready.length, 0);
    assert.ok(!workers[0].closed);
    workers[0].onmessage({ data: { status: "measured", pending: true, pairs: fast } });
    assert.deepEqual(ready, [{ key: q4Plan(adapter).key, kernel: "unrolled-q4" }]);
    assert.equal(storage.size, 0);
    workers[0].onmessage({ data: { status: "measured", pairs: fast, attentionPairs: fast } });
    const choice = await pending;
    assert.equal(choice.attention, true);
    assert.equal(ready[0].attention, undefined);
    assert.ok(workers[0].closed);
});

test("a stalled desktop tuning worker still stops without overriding ORT", async t => {
    noHintDesktop(t);
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const { workers, adapter, storage } = portableHarness(t);
    const pending = selectQ4(adapter, assert.fail);
    t.mock.timers.tick(4000);
    assert.equal((await pending).kernel, "ort");
    assert.ok(workers[0].closed);
    assert.equal(storage.size, 0);
});
