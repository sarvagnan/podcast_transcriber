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
// Rust requests bounded windows during the synchronous classifier call. Reopen
// the destination view on each read because WASM allocations can grow memory.
let activePcm = null;
const { module, instance } = await WebAssembly.instantiate(wasmBytes, {
    env: {
        pc_read_pcm(start, ptr, len) {
            start >>>= 0;
            const samples = activePcm.subarray
                ? activePcm.subarray(start, start + len)
                : Array.prototype.slice.call(activePcm, start, start + len);
            new Float32Array(core.memory.buffer, ptr, len).set(samples);
        },
    },
});
export const core = instance.exports;
// A cached older build treats a null PCM pointer as silence. Keep its full-buffer ABI.
const canReadPcm = WebAssembly.Module.imports(module).some(i => i.name === "pc_read_pcm");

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

export function callJsonF32x2(fnName, payload, arr1, arr2) {
    const req = allocUtf8(JSON.stringify(payload));
    const b1 = allocF32(arr1);
    // Only the classifier understands a null pointer with a nonzero host length.
    const readFromHost = canReadPcm && fnName === "pc_classify_ads_json" && arr2?.length;
    const b2 = readFromHost ? { ptr: 0, len: arr2.length } : allocF32(arr2);
    const outLenPtr = core.pc_alloc_f32(1);
    const previous = activePcm;
    try {
        if (readFromHost) activePcm = arr2;
        const outPtr = core[fnName](req.ptr, req.len, b1.ptr, b1.len, b2.ptr, b2.len, outLenPtr);
        return readAndFreeJson(outPtr, outLenPtr);
    } finally {
        activePcm = previous;
        if (req.ptr) core.pc_dealloc_u8(req.ptr, req.len);
        if (b1.ptr) core.pc_dealloc_f32(b1.ptr, b1.len);
        if (b2.ptr) core.pc_dealloc_f32(b2.ptr, b2.len);
        core.pc_dealloc_f32(outLenPtr, 1);
    }
}
