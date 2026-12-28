import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import { adaptAttentionBindings, needsNineBuffers, nineBufferModule, prefetchCachedShard } from "../web/webllm.js";

test("only use the compatibility build for Qwen3 on a nine-buffer adapter", () => {
    const model = "Qwen3-1.7B-q4f16_1-MLC";
    const adapter = n => ({ limits: { maxStorageBuffersPerShaderStage: n } });
    assert.equal(needsNineBuffers(model, adapter(9)), true);
    for (const other of [null, adapter(8), adapter(10), adapter(16)])
        assert.equal(needsNineBuffers(model, other), false);
    assert.equal(needsNineBuffers("other", adapter(9)), false);
});

test("the compatibility module changes one request and retains the runtime limit check", () => {
    const request = "const requiredMaxStorageBuffersPerShaderStage = 10;";
    const guard = "if (requiredMaxStorageBuffersPerShaderStage > limit) throw Error();";
    const upload = "yield device.sync();\n    this.tensorCacheUpdate(rec.name, gpu_arr, false);";
    const code = nineBufferModule(request + guard + upload);
    assert.equal(code, request.replace("10", "9") + guard +
        "if (!directToWebGPU || j + 1 === shardRecords.length) " + upload);
    assert.throws(() => nineBufferModule(request + guard), /Unexpected/);
    assert.throws(() => nineBufferModule(request + upload + upload), /Unexpected/);
    assert.throws(() => nineBufferModule(guard), /Unexpected/);
    assert.throws(() => nineBufferModule(request + request), /Unexpected/);
});

const loop = `// Then iteratively, load the shard from cache
for (let i = 0; i < list.length; ++i) {
    const dataUrl = new URL(list[i].dataPath, tensorCacheUrl).href;
    let buffer;
    buffer = yield artifactCache.fetchWithCache(dataUrl, "arraybuffer");
    yield upload(buffer);
}`;

function replay({ cached = true, size = 16, failure = false } = {}) {
    const events = [];
    const cache = {
        async fetchWithCache(url) {
            const id = url.at(-1);
            events.push("read" + id);
            if (failure && id === "2") throw Error("read failed");
            return id;
        },
    };
    const list = [1, 2, 3].map(n => ({ dataPath: String(n), nbytes: size }));
    const Generator = function* () {}.constructor;
    const run = new Generator("list", "artifactCache", "cacheOnly", "tensorCacheUrl", "upload",
        prefetchCachedShard(loop));
    const steps = run(list, cache, cached, "https://test.invalid/", id => events.push("upload" + id));
    return { events, async finish() {
        let step = steps.next();
        while (!step.done) step = steps.next(await step.value);
    } };
}

test("Qwen reads at most one cached shard ahead and uploads in order", async () => {
    const trial = replay();
    await trial.finish();
    assert.deepEqual(trial.events, ["read1", "read2", "upload1", "read3", "upload2", "upload3"]);
});

test("cold or oversized Qwen files retain serial loading", async () => {
    for (const options of [{ cached: false }, { size: 33 * 1024 * 1024 }]) {
        const trial = replay(options);
        await trial.finish();
        assert.deepEqual(trial.events, ["read1", "upload1", "read2", "upload2", "read3", "upload3"]);
    }
});

test("prefetch preserves failures and rejects an unfamiliar upload loop", async () => {
    const trial = replay({ failure: true });
    await assert.rejects(trial.finish(), /read failed/);
    assert.deepEqual(trial.events, ["read1", "read2", "upload1"]);
    assert.throws(() => prefetchCachedShard(loop + loop), /Unexpected/);
    assert.throws(() => prefetchCachedShard(""), /Unexpected/);
});

test("all ten-buffer Qwen shaders bind the two query boundaries as one uniform", async () => {
    const root = new URL("../web/runtime/web-llm-0.2.89/", import.meta.url);
    const runtime = await readFile(new URL("index.js", root), "utf8");
    const source = adaptAttentionBindings(nineBufferModule(runtime));
    const wasm = await readFile(new URL("Qwen3-1.7B-q4f16_1_cs1k-webgpu.wasm", root));
    const shaders = wasm.toString("latin1").split("\0").filter(s => s.split("var<storage").length > 10);
    assert.equal(shaders.length, 4);
    // Exercise the pinned runtime's shader builder with the actual WGSL,
    // recording the layouts before WebGPU compiles or submits a pipeline.
    const start = source.indexOf("createShadeInternal(finfo, code, asyncMode) {");
    const end = source.indexOf("// DeviceAPI", start);
    const build = Function("GPUShaderStage", "assert",
        "return (class {" + source.slice(start, end) + "}).prototype.createShadeInternal")({ COMPUTE: 4 }, assert);
    let entries, code;
    const context = {
        device: {
            createBindGroupLayout(layout) { entries = layout.entries; },
            createPipelineLayout() {},
            createShaderModule(shader) { code = shader.code; },
            createComputePipeline() {},
        },
        gpuBufferFromPtr: size => ({ size }),
    };
    for (const shader of shaders) {
        const writes = Array.from(shader.matchAll(/var<storage, (\w+)>/g), m => m[1] === "read_write");
        const info = { arg_types: writes.map(() => "handle"), launch_param_tags: ["paramWriteAccess:" + JSON.stringify(writes)] };
        const submit = build.call(context, info, shader, false);
        const q = Number(shader.match(/@binding\((\d+)\) var<storage, read> q_indptr_ptr/)[1]);
        assert.equal(entries[q].buffer.type, "uniform");
        assert.equal(entries.filter(e => e.buffer.type.endsWith("storage")).length, 9);
        assert.equal(code, shader.replace("var<storage, read> q_indptr_ptr : array<i32>;", "var<uniform> q_indptr_ptr : vec2<i32>;"));
        const sizes = writes.map(() => 8);
        sizes[q] = 12;
        assert.throws(() => submit(...sizes), /boundary buffer/);
        assert.throws(() => build.call(context, info, shader.replaceAll("q_indptr_ptr", "other"), false), /Unsupported nine-buffer/);
    }
});
