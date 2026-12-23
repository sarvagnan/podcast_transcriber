// The default Qwen3 build runs with nine storage buffers per shader stage.
// WebLLM requests ten up front, before checking which model will run. Use
// this compatibility path only for the tested model and adapter limit.
// WebGPU still validates every pipeline against the device's actual limits.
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
    const code = prefetchCachedShard(nineBufferModule(await response.text()));
    const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
    try {
        return await import(url);
    } finally {
        URL.revokeObjectURL(url);
    }
}
