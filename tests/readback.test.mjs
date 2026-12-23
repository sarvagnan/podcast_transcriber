import { readAlignment } from "../web/asr/align.js";
import test from "node:test";
import assert from "node:assert/strict";
import { benchmarkReadback } from "../web/asr/readback.js";

function setup(t, delays) {
    let now = 0, value, index = 0;
    t.mock.method(performance, "now", () => now);
    for (const [key, value] of Object.entries({
        GPUBufferUsage: { MAP_READ: 1, COPY_SRC: 2, COPY_DST: 4 },
        GPUMapMode: { READ: 1 },
    })) {
        const old = Object.getOwnPropertyDescriptor(globalThis, key);
        Object.defineProperty(globalThis, key, { configurable: true, value });
        t.after(() => {
            if (old) Object.defineProperty(globalThis, key, old);
            else delete globalThis[key];
        });
    }
    const dst = {
        async mapAsync() { now += delays[index++]; },
        getMappedRange() { return Uint32Array.of(value).buffer; },
        unmap() {},
    };
    const device = {
        createBuffer({ usage }) { return usage & GPUBufferUsage.MAP_READ ? dst : {}; },
        createCommandEncoder() { return { copyBufferToBuffer() {}, finish() {} }; },
        queue: {
            writeBuffer(_, offset, data) { value = data[0]; },
            submit() {},
        },
        destroy: t.mock.fn(),
    };
    return { adapter: { requestDevice: async () => device }, device, dst };
}

test("fast reads keep eight tokens despite cold startup and a single spike", async t => {
    const { adapter, device } = setup(t, [200, 0.4, 100, 0.5]);
    const result = await benchmarkReadback(adapter);
    assert.deepEqual(result, { status: "measured", medianMs: 0.5, batch: 8 });
    assert.equal(device.destroy.mock.callCount(), 1);
});

test("repeat slow reads choose 64 even without subgroups or an adapter name", async t => {
    const { adapter, device } = setup(t, [1, 103, 2, 100]);
    assert.deepEqual(await benchmarkReadback(adapter), { status: "measured", medianMs: 100, batch: 64 });
    assert.equal(device.destroy.mock.callCount(), 1);
});

test("a failed device or invalid readback keeps the default", async t => {
    const { adapter, device, dst } = setup(t, [100, 100, 100, 100]);
    dst.getMappedRange = () => Uint32Array.of(1).buffer;
    assert.deepEqual(await benchmarkReadback(adapter), { status: "mismatch", batch: 8 });
    assert.equal(device.destroy.mock.callCount(), 1);
    adapter.requestDevice = async () => { throw Error("unavailable"); };
    assert.deepEqual(await benchmarkReadback(adapter), { status: "unavailable", batch: 8 });
});

test("a hanging map times out and releases the device", async t => {
    const { adapter, device, dst } = setup(t, []);
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const started = Promise.withResolvers();
    dst.mapAsync = () => { started.resolve(); return new Promise(() => {}); };
    const pending = benchmarkReadback(adapter);
    await started.promise;
    t.mock.timers.tick(1000);
    assert.deepEqual(await pending, { status: "timeout", batch: 8 });
    assert.equal(device.destroy.mock.callCount(), 1);
});

test("a device arriving after timeout is destroyed without running the probe", async t => {
    const { adapter, device } = setup(t, []);
    t.mock.timers.enable({ apis: ["setTimeout"] });
    const late = Promise.withResolvers();
    adapter.requestDevice = () => late.promise;
    const pending = benchmarkReadback(adapter);
    t.mock.timers.tick(1000);
    assert.deepEqual(await pending, { status: "timeout", batch: 8 });
    late.resolve(device);
    await late.promise;
    assert.equal(device.destroy.mock.callCount(), 1);
});

test("alignment maps both GPU outputs concurrently and preserves their order", async () => {
    const events = [];
    const maps = [Promise.withResolvers(), Promise.withResolvers()];
    const tensor = i => ({
        location: "gpu-buffer",
        getData() { events.push("map " + i); return maps[i].promise; },
        dispose() { events.push("dispose " + i); },
    });
    const output = readAlignment({ ctc: tensor(0), boundary: tensor(1) });
    assert.deepEqual(events, ["map 0", "map 1"]);
    maps[1].resolve(Float32Array.of(2));
    maps[0].resolve(Float32Array.of(1));
    assert.deepEqual(await output, [Float32Array.of(1), Float32Array.of(2)]);
    assert.deepEqual(events.slice(2), ["dispose 0", "dispose 1"]);
});

test("alignment never releases a pending output when its peer fails", async () => {
    const pending = Promise.withResolvers();
    let released = 0;
    const dispose = () => released++;
    const result = readAlignment({
        ctc: { getData: async () => { throw Error("lost device"); }, dispose },
        boundary: { getData: () => pending.promise, dispose },
    });
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(released, 0);
    pending.resolve(Float32Array.of(2));
    await assert.rejects(result, /lost device/);
    assert.equal(released, 2);
});

test("alignment keeps CPU arrays available after disposing the tensors", async () => {
    const cpu = value => ({ location: "cpu", data: Float32Array.of(value), dispose() { this.data = null; } });
    const ctc = cpu(1), boundary = cpu(2);
    const expected = [ctc.data, boundary.data];
    assert.deepEqual(await readAlignment({ ctc, boundary }), expected);
    assert.equal(ctc.data, null);
    assert.equal(boundary.data, null);
});
