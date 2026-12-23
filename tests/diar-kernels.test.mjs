import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { prepareSpeakerKernels, probeSpeakerKernels } from "../web/diar_kernels.js";
import { attention, projection } from "../web/diar_shaders.js";

const info = { vendor: "test", architecture: "example" };
const choice = { info, heads: true, dense: true };
class Device {
    adapterInfo = info;
    features = new Set();
    pushErrorScope() {}
    async popErrorScope() { return null; }
    createShaderModule(descriptor) { return descriptor; }
    async createComputePipelineAsync() {}
}

test("both FP32 references match the ORT 1.31.1 speaker trace", () => {
    const sha = code => createHash("sha256").update(code).digest("hex");
    assert.equal(sha(projection.reference), "77a54ae44e5b54858f22e2a4acdbc7ae6fc05b6e37b8d31153634d27c293bcbc");
    assert.equal(sha(attention.reference), "8e0cb6629c7cb1799c0ed9e75734f10bc06805bd7bbd3e4b1a03b3d6ab6435eb");
    for (const { reference, shader } of [projection, attention]) {
        const expanded = reference.replace(/for \(var i = 0; i < rowPerThread; i = i \+ 1\) (\{[^}]+\})/,
            (_, body) => [0, 1, 2, 3].map(i => body.replace(/\bi\b/g, String(i))).join("\n      "));
        assert.equal(shader, expanded);
    }
});

test("only measured winners for the same adapter can replace exact MatMul sources", async () => {
    const device = new Device(), used = [];
    const dense = { label: "MatMul", code: projection.reference };
    const heads = { label: "MatMul", code: attention.reference };
    assert.equal(await prepareSpeakerKernels(device, null, used), null);
    assert.equal(await prepareSpeakerKernels(device, { ...choice, info: { vendor: "other" } }, used), null);
    const run = await prepareSpeakerKernels(device, { ...choice, dense: false }, used);
    await run(() => {
        for (const desc of [dense, { ...heads, label: "other" }, { ...heads, code: heads.code + " " }])
            assert.equal(device.createShaderModule(desc), desc);
    });
    assert.deepEqual(used, []);
    assert.equal(Object.hasOwn(device, "createShaderModule"), false);
    await run(() => assert.equal(device.createShaderModule(heads).code, attention.shader));
    assert.deepEqual(used, ["heads"]);
    await run(() => assert.equal(device.createShaderModule(heads), heads));
    assert.equal(Object.hasOwn(device, "createShaderModule"), false);
});

test("one failed pipeline leaves the other available and a failed run restores the device", async () => {
    const device = new Device(), used = [];
    device.createComputePipelineAsync = async ({ compute }) => {
        if (compute.module.code === attention.shader) throw Error("unsupported");
    };
    const run = await prepareSpeakerKernels(device, choice, used);
    await assert.rejects(run(async () => {
        const create = code => device.createShaderModule({ label: "MatMul", code }).code;
        assert.equal(create(attention.reference), attention.reference);
        assert.equal(create(projection.reference), projection.shader);
        throw Error("session failed");
    }), /session failed/);
    assert.deepEqual(used, ["dense"]);
    assert.equal(Object.hasOwn(device, "createShaderModule"), false);
});

test("a failed benchmark releases its scratch device", async () => {
    let destroyed = false;
    const device = new Device();
    device.destroy = () => { destroyed = true; };
    device.createComputePipelineAsync = async () => { throw Error("compile error"); };
    await assert.rejects(probeSpeakerKernels({ requestDevice: async () => device }), /compile error/);
    assert.ok(destroyed);
});
