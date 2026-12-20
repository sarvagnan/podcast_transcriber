// Thin ES module wrapper around the shared Rust/WASM multimodal ad classifier
// (source: ad_classifier_rs/src/lib.rs, compiled to web/ad_classifier.wasm).

const encoder = new TextEncoder();
const decoder = new TextDecoder();

let initPromise = null;
let wasmExports = null;
let weightsLoaded = false;

async function readAssetBytes(url) {
    const resolved = url instanceof URL ? url : new URL(url, import.meta.url);
    if (resolved.protocol === "file:") {
        const { readFile } = await import("node:fs/promises");
        return new Uint8Array(await readFile(resolved));
    }
    const resp = await fetch(resolved);
    if (!resp.ok) throw new Error(`Failed to fetch ${resolved} (${resp.status})`);
    return new Uint8Array(await resp.arrayBuffer());
}

function allocUtf8(exports, text) {
    const bytes = encoder.encode(text);
    const ptr = exports.ac_alloc_u8(bytes.length);
    new Uint8Array(exports.memory.buffer, ptr, bytes.length).set(bytes);
    return { ptr, len: bytes.length };
}

function allocF32(exports, arr) {
    if (!arr || !arr.length) return { ptr: 0, len: 0 };
    const f32 = arr instanceof Float32Array ? arr : Float32Array.from(arr);
    const ptr = exports.ac_alloc_f32(f32.length);
    new Float32Array(exports.memory.buffer, ptr, f32.length).set(f32);
    return { ptr, len: f32.length };
}

function readAndFreeJson(exports, outPtr, outLenPtr) {
    if (!outPtr) return null;
    const outLen = new DataView(exports.memory.buffer).getUint32(outLenPtr, true);
    try {
        const slice = new Uint8Array(exports.memory.buffer, outPtr, outLen);
        return JSON.parse(decoder.decode(slice));
    } finally {
        exports.ac_dealloc_u8(outPtr, outLen);
    }
}

export async function initAdClassifier({
    wasmUrl = new URL("./ad_classifier.wasm", import.meta.url),
    weightsUrl = new URL("./ad_classifier_weights.json", import.meta.url),
    loadWeights = true,
} = {}) {
    if (!initPromise) {
        initPromise = (async () => {
            const wasmBytes = await readAssetBytes(wasmUrl);
            const { instance } = await WebAssembly.instantiate(wasmBytes, {});
            wasmExports = instance.exports;
            return wasmExports;
        })();
    }
    const exports = await initPromise;
    if (loadWeights && !weightsLoaded && weightsUrl) {
        const weightBytes = await readAssetBytes(weightsUrl);
        const ptr = exports.ac_alloc_u8(weightBytes.length);
        try {
            new Uint8Array(exports.memory.buffer, ptr, weightBytes.length).set(weightBytes);
            const rc = exports.ac_set_weights_json(ptr, weightBytes.length);
            if (rc !== 0) throw new Error(`Failed to parse ad classifier weights (rc=${rc})`);
            weightsLoaded = true;
        } finally {
            exports.ac_dealloc_u8(ptr, weightBytes.length);
        }
    }
    return exports;
}

/**
 * Run the Rust/WASM dual-head multimodal ad classifier over shared chapter beats + BGE embeddings.
 */
export async function classifyAdsFromBeats({
    beats,
    turns,
    embeddings,
    dim = 384,
    pcm16k = null,
    duration = 0,
    showTitle = "",
    sponsors = [],
    weights = null,
    wasmUrl,
    weightsUrl,
}) {
    if (!beats?.length || !embeddings?.length) {
        return { daiProbs: new Float32Array(0), allProbs: new Float32Array(0), daiSpans: [], ads: [] };
    }
    const exports = await initAdClassifier({
        wasmUrl,
        weightsUrl,
        loadWeights: !weights,
    });

    const reqObj = {
        beats: beats.map((b) => ({
            start: Number(b.start || 0),
            end: Number(b.end || 0),
            text: String(b.text || ""),
            speaker_id: Number.isFinite(b.speakerId)
                ? Number(b.speakerId)
                : Number.isFinite(b.speaker_id)
                    ? Number(b.speaker_id)
                    : Number(turns?.[b.turn]?.speaker ?? -1),
        })),
        dim,
        duration: Number(duration || 0),
        show_title: String(showTitle || ""),
        sponsors: (sponsors || []).map((s) => ({ name: String(s?.name || "") })),
        ...(weights ? { weights } : {}),
    };

    const req = allocUtf8(exports, JSON.stringify(reqObj));
    const emb = allocF32(exports, embeddings);
    const pcm = allocF32(exports, pcm16k);
    const outLenPtr = exports.ac_alloc_f32(1);

    try {
        const outPtr = exports.ac_classify_json(
            req.ptr,
            req.len,
            emb.ptr,
            emb.len,
            pcm.ptr,
            pcm.len,
            outLenPtr,
        );
        const parsed = readAndFreeJson(exports, outPtr, outLenPtr);
        if (!parsed) {
            return { daiProbs: new Float32Array(0), allProbs: new Float32Array(0), daiSpans: [], ads: [] };
        }
        return {
            daiProbs: Float32Array.from(parsed.dai_probs || []),
            allProbs: Float32Array.from(parsed.all_probs || []),
            daiSpans: (parsed.dai_spans || []).map((s) => ({
                start: s.start,
                end: s.end,
                score: s.score,
                beatIds: s.beat_ids || [],
            })),
            ads: parsed.ads || [],
        };
    } finally {
        exports.ac_dealloc_u8(req.ptr, req.len);
        if (emb.ptr) exports.ac_dealloc_f32(emb.ptr, emb.len);
        if (pcm.ptr) exports.ac_dealloc_f32(pcm.ptr, pcm.len);
        exports.ac_dealloc_f32(outLenPtr, 1);
    }
}

/**
 * Filter turns overlapping predicted DAI blocks (and majority-DAI orphan promo voices)
 * before Speaker ID using the shared Rust/WASM implementation.
 */
export async function maskDaiTurnsForSpeakerId(turns, daiSpans, duration = 0) {
    if (!turns?.length || !daiSpans?.length) {
        return { turns, maskedTurnCount: 0, maskedSpeakers: [] };
    }
    const exports = await initAdClassifier({ loadWeights: false });
    const reqObj = {
        turns: turns.map((t) => ({
            speaker: Number.isFinite(Number(t.speaker)) ? Number(t.speaker) : -1,
            start: Number(t.start || 0),
            end: Number(t.end || t.start || 0),
        })),
        dai_spans: daiSpans.map((s) => ({ start: Number(s.start || 0), end: Number(s.end || 0) })),
        duration: Number(duration || 0),
    };

    const req = allocUtf8(exports, JSON.stringify(reqObj));
    const outLenPtr = exports.ac_alloc_f32(1);
    try {
        const outPtr = exports.ac_mask_dai_turns_json(req.ptr, req.len, outLenPtr);
        const parsed = readAndFreeJson(exports, outPtr, outLenPtr);
        if (!parsed) return { turns, maskedTurnCount: 0, maskedSpeakers: [] };
        const kept = (parsed.kept_indices || []).map((idx) => turns[idx]);
        return {
            turns: kept,
            maskedTurnCount: Number(parsed.masked_turn_count || 0),
            maskedSpeakers: parsed.masked_speakers || [],
        };
    } finally {
        exports.ac_dealloc_u8(req.ptr, req.len);
        exports.ac_dealloc_f32(outLenPtr, 1);
    }
}
