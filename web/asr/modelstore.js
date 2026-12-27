// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// Model files on this device: which files a model needs here, where they are stored, and fetching them.
// No ONNX Runtime here, so the page can ask what's stored without loading it.
export const LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];
export const CACHE_NAME = "cohere-transcribe-web-v1";
/** The key the voice model is stored under on this device (a new file needs a new key). */
export const VOICE_KEY = "wespeaker-resnet34-LM";
// Model storage: the Origin Private File System first (Safari keeps large files there reliably),
// then the Cache API. A "<name>.ok" marker holding the byte length is written after the data, so
// an interrupted write is never mistaken for a complete file.
// Stored copies are keyed by the file's hash from the model's manifest.json, so a republished model is fetched again.
export const storePath = (url) => new URL(url, location.href).pathname.replace(/[^\w.-]+/g, "_");
export const storeName = (url, hash) => `${CACHE_NAME}_${hash.slice(0, 16)}_` + storePath(url);
/** Delete stored files of the model under `dirUrl` that its current manifest no longer references (old versions);
 * other models' files are left alone, so switching between models doesn't re-download them. */
export async function pruneStore(keep, dirUrl) {
    const dir = await opfsDir();
    if (!dir)
        return;
    const prefix = storePath(dirUrl);
    try {
        for await (const name of dir.keys()) {
            if (under(name, prefix) && !keep.has(name.replace(/\.ok$/, "")))
                await dir.removeEntry(name).catch(() => { });
        }
    }
    catch { /* keys() unsupported: leave it */ }
}
/** Whether a stored file (or its .ok marker) is under `prefix` (a storePath). Names are CACHE_NAME, "_", the key's first
 * 16 characters (fewer if it's shorter: the translation runtime's is), "_", then the path. */
export function under(name, prefix) {
    if (!name.startsWith(CACHE_NAME + "_"))
        return false;
    const rest = name.replace(/\.ok$/, "").slice(CACHE_NAME.length + 1);
    for (let k = 1; k <= 16 && k < rest.length; k++)
        if (rest[k] === "_" && rest.startsWith(prefix, k + 1))
            return true;
    return false;
}
/** Bytes stored on this device per item, given each item's directory (or file) URL: { q4: 300e6, "large-q4": 1.3e9 }. */
export async function storedModels(dirs) {
    const dir = await opfsDir(), out = {};
    if (!dir)
        return out;
    const prefixes = Object.entries(dirs).map(([id, url]) => [id, storePath(url)]);
    try {
        for await (const [name, handle] of dir.entries()) {
            if (!name.startsWith(CACHE_NAME) || name.endsWith(".ok"))
                continue;
            const id = prefixes.find(([, p]) => under(name, p))?.[0];
            if (id)
                out[id] = (out[id] || 0) + (await handle.getFile()).size; // only files are stored
        }
    }
    catch { /* entries() unsupported */ }
    return out;
}
/** Which of a model's files a device loads: the hand-written decoder on WebGPU (if the model has one), and the fp16
 * encoder where WebGPU has shader-f16 (~1.7x faster, same accuracy on the test clips), fp32 otherwise. encoder
 * "fp16" or "fp32" forces one (fp16 still needs shader-f16). */
export function pickFiles(manifest, webgpu, decoderDevice, encoder) {
    const device = webgpu ? "webgpu" : "wasm";
    let dec = decoderDevice || (device === "webgpu" && manifest.files["decoder.bin"] ? "custom" : device);
    if (dec === "custom" && (device !== "webgpu" || !manifest.files["decoder.bin"]))
        dec = device;
    const f16 = webgpu?.features?.has("shader-f16") && manifest.files["encoder-fp16.onnx"] && encoder !== "fp32";
    const encoderFile = f16 ? "encoder-fp16.onnx" : "encoder.onnx";
    // a model file may keep its weights in "<name>.data" (see load)
    const withData = (f) => (manifest.files[`${f}.data`] ? [f, `${f}.data`] : [f]);
    const files = [...withData(encoderFile), ...(dec === "custom" ? ["decoder.bin", "decoder.json"] : withData("decoder.onnx")), ...withData("align.onnx")];
    return { decoderDevice: dec, encoderFile, files };
}
async function modelFiles(dir, { device = "auto", decoderDevice = null, encoder = null }) {
    const webgpu = device !== "wasm" && "gpu" in navigator ? await navigator.gpu.requestAdapter().catch(() => null) : null;
    const manifest = await (await fetch(`${dir}manifest.json`, { cache: "no-store" })).json();
    return { manifest, files: pickFiles(manifest, webgpu, decoderDevice ?? null, encoder ?? null).files };
}
/** The bytes of the model under `dir` this device would load, in all. */
export async function modelSize(dir, opts = {}) {
    const { manifest, files } = await modelFiles(dir, opts);
    return files.reduce((a, f) => a + (manifest.files[f].size || 0), 0);
}
/** Downloads (without loading) the files of the model under `dir` that this device would load. */
export async function fetchModel(dir, opts = {}, onProgress) {
    const { manifest, files } = await modelFiles(dir, opts);
    const total = files.reduce((a, f) => a + (manifest.files[f].size || 0), 0);
    let before = 0;
    for (const f of files) {
        await fetchCached(`${dir}${f}`, manifest.files[f].sha256, (g) => onProgress?.(before + g, total));
        before += manifest.files[f].size || 0;
    }
}
/** The bytes of the model under `dir` that this device would load and doesn't have yet. */
export async function modelDownload(dir, opts = {}) {
    const { manifest, files } = await modelFiles(dir, opts);
    const opfs = await opfsDir();
    let cache = null;
    try {
        cache = await caches.open(CACHE_NAME);
    }
    catch { /* no Cache API */ }
    let bytes = 0;
    for (const f of files) {
        const url = `${dir}${f}`, { sha256, size = 0 } = manifest.files[f];
        let here = false;
        if (opfs) {
            try {
                const name = storeName(url, sha256);
                const ok = await (await (await opfs.getFileHandle(name + ".ok")).getFile()).text();
                here = String((await (await opfs.getFileHandle(name)).getFile()).size) === ok;
            }
            catch { /* not stored */ }
        }
        if (!here && cache)
            here = !!(await cache.match(`${url}?v=${sha256.slice(0, 16)}`).catch(() => null));
        if (!here)
            bytes += size;
    }
    return bytes;
}
/** Delete every stored file under `dirUrl` (a model's directory, or one file's URL): it downloads again when next used. */
export async function deleteStoredModel(dirUrl) {
    const dir = await opfsDir();
    if (!dir)
        return;
    const prefix = storePath(dirUrl);
    for await (const name of dir.keys())
        if (under(name, prefix))
            await dir.removeEntry(name).catch(() => { });
}
async function opfsDir() {
    try {
        return await navigator.storage.getDirectory();
    }
    catch {
        return null;
    }
}
async function opfsRead(dir, name) {
    try {
        const ok = await (await (await dir.getFileHandle(name + ".ok")).getFile()).text();
        const file = await (await dir.getFileHandle(name)).getFile();
        if (String(file.size) !== ok)
            return null;
        return new Uint8Array(await file.arrayBuffer());
    }
    catch {
        return null;
    }
}
async function opfsWrite(dir, name, buf) {
    try {
        const put = async (n, data) => {
            const w = await (await dir.getFileHandle(n, { create: true })).createWritable();
            await w.write(data);
            await w.close();
        };
        await put(name, buf);
        await put(name + ".ok", String(buf.length));
        return true;
    }
    catch {
        return false;
    }
}
// The nano encoder fits under this limit. Larger files still work without
// reserving an arbitrary amount of memory on the strength of a header.
const MAX_PREALLOCATE = 256 * 1024 * 1024;
async function readModelBytes(res, onProgress, signal) {
    const length = res.headers.get("content-length");
    const total = Number(length) || 0;
    const encoding = res.headers.get("content-encoding")?.toLowerCase();
    let buf;
    if ((!encoding || encoding === "identity") && /^\d+$/.test(length) && total > 0 && total <= MAX_PREALLOCATE) {
        try { buf = new Uint8Array(total); }
        catch { /* try collecting chunks under memory pressure */ }
    }
    const reader = res.body.getReader();
    const parts = [];
    let got = 0;
    // Read through EOF even when the buffer is full. A read error must
    // propagate before any bytes or completion marker reach storage.
    for (;;) {
        const { done, value } = await reader.read();
        signal?.throwIfAborted();
        if (done)
            break;
        if (buf && got + value.length <= total) {
            buf.set(value, got);
        } else {
            if (buf) { // underestimated length: keep only the filled prefix
                parts.push(buf.subarray(0, got));
                buf = null;
            }
            parts.push(value);
        }
        got += value.length;
        onProgress?.(got, total);
    }
    // The WebGPU decoder consumes the entire backing ArrayBuffer.
    if (buf)
        return got === total ? buf : buf.slice(0, got);
    buf = new Uint8Array(got);
    let offset = 0;
    for (const part of parts) {
        buf.set(part, offset);
        offset += part.length;
    }
    return buf;
}
/** Returns { buf, source: "opfs" | "cache" | "network" }. */
export async function fetchCached(url, hash, onProgress, signal) {
    signal?.throwIfAborted();
    const name = storeName(url, hash);
    const cacheKey = `${url}?v=${hash.slice(0, 16)}`;
    const dir = await opfsDir();
    if (dir) {
        const buf = await opfsRead(dir, name);
        if (buf) {
            onProgress?.(buf.length, buf.length);
            return { buf, source: "opfs" };
        }
    }
    let cache = null;
    try {
        cache = await caches.open(CACHE_NAME);
        const hit = await cache.match(cacheKey);
        if (hit) {
            const buf = new Uint8Array(await hit.arrayBuffer());
            onProgress?.(buf.length, buf.length);
            if (dir && (await opfsWrite(dir, name, buf)))
                await cache.delete(cacheKey); // migrate
            return { buf, source: "cache" };
        }
    }
    catch {
        cache = null; // Cache API unavailable (e.g. insecure context)
    }
    const host = new URL(url, location.href).host;
    let res;
    // a failed request says only "Failed to fetch" (Chrome) or "Load failed" (Safari): say where it went
    try {
        res = await fetch(url, { signal });
    }
    catch {
        signal?.throwIfAborted();
        throw new Error(`couldn't reach ${host}; this device may be offline`);
    }
    if (!res.ok)
        throw new Error(`${host} answered ${res.status} ${res.statusText || "(an error)"}`.trim());
    const buf = await readModelBytes(res, onProgress, signal);
    if (!(dir && (await opfsWrite(dir, name, buf)))) {
        try {
            await cache?.put(cacheKey, new Response(buf));
        }
        catch { /* quota: fine, just not cached */ }
    }
    return { buf, source: "network" };
}

// fetchCached returns a private copy of each file. After a session has
// consumed it, discard its backing store without waiting for a GC cycle.
// Never detach a view into a larger file or an externally owned buffer.
export function releaseModelFile(bytes) {
    if (!bytes?.byteLength || bytes.byteLength !== bytes.buffer.byteLength) return 0;
    const size = bytes.byteLength;
    try { bytes.buffer.transfer?.(0); }
    catch { return 0; }
    return bytes.byteLength === 0 ? size : 0;
}
