export async function readAssetBytes(url, options) {
    const resolved = url instanceof URL ? url : new URL(url, import.meta.url);
    if (resolved.protocol === "file:") {
        const { readFile } = await import("node:fs/promises");
        return new Uint8Array(await readFile(resolved));
    }
    const resp = await fetch(resolved, options);
    if (!resp.ok) throw new Error(`Failed to fetch ${resolved} (${resp.status})`);
    return new Uint8Array(await resp.arrayBuffer());
}

// A failed top-level await poisons the browser's module cache for the tab.
// The app awaits this retryable operation before importing synchronous callers.
let pending, retry = false;
async function instantiate() {
    const bytes = await readAssetBytes("./podcast_core.wasm", {
        signal: AbortSignal.timeout(45000), cache: retry ? "reload" : "default",
    });
    const { instance } = await WebAssembly.instantiate(bytes, {
        env: { pc_read_pcm() { throw new Error("Unexpected PCM callback"); } },
    });
    if (!instance.exports.pc_words_text_json) throw new Error("Incompatible podcast core.");
    return instance.exports;
}

export function loadCore() {
    return pending ??= instantiate().catch(error => {
        pending = null;
        retry = true;
        throw error;
    });
}
