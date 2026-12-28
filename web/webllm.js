// Restrict the compatibility path to the tested Qwen build and adapter limit.
const QWEN = "Qwen3-1.7B-q4f16_1-MLC";
const MODULE = new URL("./runtime/web-llm-0.2.89/index.js", import.meta.url);
const INTEGRITY = "sha384-Ref84b4rj3w459Bs/OGwaU2/d/XWiolN9Bp7MM/4sEPtBCVvkEGEHGmJ5NbiNj/A";

export function needsNineBuffers(model, adapter) {
    return model === QWEN && adapter?.limits.maxStorageBuffersPerShaderStage === 9;
}

function replaceOnce(source, request, replacement) {
    const start = source.indexOf(request);
    if (start < 0 || start !== source.lastIndexOf(request))
        throw new Error("Unexpected WebLLM module");
    return source.replace(request, replacement);
}

// A single sequence uses exactly two i32 query boundaries. Bind those same
// eight bytes as a uniform vec2 instead of a tenth storage array. Keep the
// original binding number, argument order and dynamic indexing. Check the
// actual allocation on every dispatch before encoding any commands.
export function adaptAttentionBindings(source) {
    const usage = "usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,";
    const layout = "assert(paramWriteAccess.length == bufferArgIndices.length);";
    const submit = "const submitShader = (...args) => {";
    source = replaceOnce(source, usage, `usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST | (allocationBytes === 8 ? GPUBufferUsage.UNIFORM : 0),`);
    source = replaceOnce(source, layout, layout + `
        let queryBinding;
        if (bufferArgIndices.length > 9) {
            const decl = "var<storage, read> q_indptr_ptr : array<i32>;";
            const binding = code.match(/@group\\(0\\) @binding\\((\\d+)\\) var<storage, read> q_indptr_ptr : array<i32>;/);
            if (bufferArgIndices.length !== 10 || !binding ||
                layoutEntries[+binding[1]]?.buffer.type !== "read-only-storage")
                throw Error("Unsupported nine-buffer WebLLM shader: " + finfo.name);
            queryBinding = +binding[1];
            layoutEntries[queryBinding].buffer.type = "uniform";
            code = code.replace(decl, "var<uniform> q_indptr_ptr : vec2<i32>;");
        }`);
    return replaceOnce(source, submit, submit + `
        if (queryBinding !== undefined &&
            this.gpuBufferFromPtr(args[bufferArgIndices[queryBinding]]).size !== 8)
            throw Error("Unsupported WebLLM query boundary buffer");`);
}

export function nineBufferModule(source) {
    const request = "const requiredMaxStorageBuffersPerShaderStage = 10;";
    const module = replaceOnce(source, request, "const requiredMaxStorageBuffersPerShaderStage = 9;");

    // Direct uploads call queue.writeBuffer, which copies the bytes before
    // returning. The tensor cache retains the destination. Wait at each
    // shard boundary and before releasing any temporary CPU tensor.
    const region = module.match(/yield device\.sync\(\);\s+this\.tensorCacheUpdate\(rec\.name, gpu_arr, false\);/g);
    if (region?.length !== 1) throw new Error("Unexpected WebLLM tensor upload");
    return module.replace(region[0],
        "if (!directToWebGPU || j + 1 === shardRecords.length) " + region[0]);
}

// Read at most one upcoming cached shard while this shard uploads. The
// original loader has already completed its download pass at this point.
export function prefetchCachedShard(source) {
    const start = "// Then iteratively, load the shard from cache";
    const read = 'buffer = yield artifactCache.fetchWithCache(dataUrl, "arraybuffer");';
    return replaceOnce(replaceOnce(source, start, "let nextShard;"), read, `
        buffer = yield (nextShard || artifactCache.fetchWithCache(dataUrl, "arraybuffer"));
        nextShard = undefined;
        if (cacheOnly && i + 1 < list.length && list[i + 1].nbytes <= 32 * 1024 * 1024) {
            const url = new URL(list[i + 1].dataPath, tensorCacheUrl).href;
            nextShard = artifactCache.fetchWithCache(url, "arraybuffer");
            // A read may fail before its turn, or an upload may abort the loop.
            nextShard.catch(() => {});
        }`);
}

export async function loadWebLLMModule(model) {
    const adapter = model === QWEN && navigator.gpu
        ? await navigator.gpu.requestAdapter().catch(() => null) : null;
    if (!needsNineBuffers(model, adapter)) return import("./runtime/web-llm-0.2.89/index.js");

    // Pin the complete standalone bundle before adapting the request and upload loop.
    // No adapter overrides, browser preference changes or model substitutions.
    const response = await fetch(MODULE, { integrity: INTEGRITY });
    if (!response.ok) throw new Error(`WebLLM download failed (HTTP ${response.status})`);
    const code = prefetchCachedShard(adaptAttentionBindings(nineBufferModule(await response.text())));
    const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
    try {
        return await import(url);
    } finally {
        URL.revokeObjectURL(url);
    }
}
