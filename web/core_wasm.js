// Shared synchronous Rust/WASM bridge for Podcast Transcriber
// (source: podcast_core/src/, compiled to web/podcast_core.wasm).

const encoder = new TextEncoder();
const decoder = new TextDecoder();

export async function readAssetBytes(url) {
    const resolved = url instanceof URL ? url : new URL(url, import.meta.url);
    if (resolved.protocol === "file:") {
        const { readFile } = await import("node:fs/promises");
        return new Uint8Array(await readFile(resolved));
    }
    const resp = await fetch(resolved);
    if (!resp.ok) throw new Error(`Failed to fetch ${resolved} (${resp.status})`);
    return new Uint8Array(await resp.arrayBuffer());
}

const wasmBytes = await readAssetBytes(new URL("./podcast_core.wasm", import.meta.url));
// The current binary has no imports. Cached preview builds that required
// this import still accept raw PCM and never call it with a non-null pointer.
const { instance } = await WebAssembly.instantiate(wasmBytes, {
    env: { pc_read_pcm() { throw new Error("Unexpected PCM callback"); } },
});
export const core = instance.exports;

function allocUtf8(text) {
    const bytes = encoder.encode(text);
    const ptr = core.pc_alloc_u8(bytes.length);
    if (bytes.length) new Uint8Array(core.memory.buffer, ptr, bytes.length).set(bytes);
    return { ptr, len: bytes.length };
}

function allocF32(arr) {
    if (!arr || !arr.length) return { ptr: 0, len: 0 };
    const f32 = arr instanceof Float32Array ? arr : Float32Array.from(arr);
    const ptr = core.pc_alloc_f32(f32.length);
    new Float32Array(core.memory.buffer, ptr, f32.length).set(f32);
    return { ptr, len: f32.length };
}

function readAndFreeJson(outPtr, outLenPtr) {
    if (!outPtr) return null;
    const outLen = new DataView(core.memory.buffer).getUint32(outLenPtr, true);
    try {
        return JSON.parse(decoder.decode(new Uint8Array(core.memory.buffer, outPtr, outLen)));
    } finally {
        core.pc_dealloc_u8(outPtr, outLen);
    }
}

export function setAdWeightsBytes(weightBytes) {
    const ptr = core.pc_alloc_u8(weightBytes.length);
    try {
        new Uint8Array(core.memory.buffer, ptr, weightBytes.length).set(weightBytes);
        const rc = core.pc_set_ad_weights_json(ptr, weightBytes.length);
        if (rc !== 0) throw new Error(`Failed to parse ad classifier weights (rc=${rc})`);
    } finally {
        core.pc_dealloc_u8(ptr, weightBytes.length);
    }
}

export function callJson(fnName, payload) {
    const req = allocUtf8(JSON.stringify(payload));
    const outLenPtr = core.pc_alloc_f32(1);
    try {
        const outPtr = core[fnName](req.ptr, req.len, outLenPtr);
        return readAndFreeJson(outPtr, outLenPtr);
    } finally {
        if (req.ptr) core.pc_dealloc_u8(req.ptr, req.len);
        core.pc_dealloc_f32(outLenPtr, 1);
    }
}

export function callJsonF32(fnName, payload, arr) {
    const req = allocUtf8(JSON.stringify(payload));
    const buf = allocF32(arr);
    const outLenPtr = core.pc_alloc_f32(1);
    try {
        const outPtr = core[fnName](req.ptr, req.len, buf.ptr, buf.len, outLenPtr);
        return readAndFreeJson(outPtr, outLenPtr);
    } finally {
        if (req.ptr) core.pc_dealloc_u8(req.ptr, req.len);
        if (buf.ptr) core.pc_dealloc_f32(buf.ptr, buf.len);
        core.pc_dealloc_f32(outLenPtr, 1);
    }
}

function streamAds(req, emb, pcm, count, outLenPtr) {
    if (!core.pc_ad_stream_begin(req.ptr, req.len, count)) return null;
    try {
        for (;;) {
            const window = core.pc_ad_stream_next() >>> 0;
            if (!window) break;
            // Reopen views after each WASM call, which may grow linear memory.
            const [start, len, dst] = new Uint32Array(core.memory.buffer, window, 3);
            if (!len || len > 64000 || start + len > count) {
                throw new RangeError("Invalid classifier PCM window");
            }
            const samples = ArrayBuffer.isView(pcm)
                ? pcm.subarray(start, start + len)
                : Array.prototype.slice.call(pcm, start, start + len);
            if (samples.length !== len) throw new RangeError("Classifier PCM length changed");
            new Float32Array(core.memory.buffer, dst, len).set(samples);
        }
        return core.pc_ad_stream_finish(emb.ptr, emb.len, outLenPtr);
    } finally {
        core.pc_ad_stream_abort();
    }
}

export function callJsonF32x2(fnName, payload, arr1, arr2) {
    const count = arr2?.length ?? 0;
    const stream = fnName === "pc_classify_ads_json" && core.pc_ad_stream_begin && count > 0;
    // WASM sample offsets are u32. A legacy contiguous f32 slice must also
    // fit within Rust's isize::MAX byte limit on wasm32.
    if (!Number.isSafeInteger(count) || count < 0 || count > (stream ? 0xffffffff : 0x1fffffff)) {
        throw new RangeError("Unsupported classifier PCM length");
    }
    const req = allocUtf8(JSON.stringify(payload));
    let b1, b2, outLenPtr;
    try {
        b1 = allocF32(arr1);
        outLenPtr = core.pc_alloc_f32(1);
        if (stream) {
            return readAndFreeJson(streamAds(req, b1, arr2, count, outLenPtr), outLenPtr);
        }
        // Older binaries and callers without PCM use the original two-slice ABI.
        b2 = allocF32(arr2);
        const outPtr = core[fnName](req.ptr, req.len, b1.ptr, b1.len, b2.ptr, b2.len, outLenPtr);
        return readAndFreeJson(outPtr, outLenPtr);
    } finally {
        if (req.ptr) core.pc_dealloc_u8(req.ptr, req.len);
        if (b1?.ptr) core.pc_dealloc_f32(b1.ptr, b1.len);
        if (b2?.ptr) core.pc_dealloc_f32(b2.ptr, b2.len);
        if (outLenPtr) core.pc_dealloc_f32(outLenPtr, 1);
    }
}
