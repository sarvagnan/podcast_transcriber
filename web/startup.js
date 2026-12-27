import { desktopWithoutHints } from "./asr/desktop.js";
import { splitAudio } from "./asr/chunks.js";
import { SAMPLE_RATE } from "./asr/sample_rate.js";
import { decodeTo16kMono } from "./audio.js";

const MIB = 1024 * 1024;
const PREFIX_BYTES = 2 * MIB;

// Some desktop browsers expose neither memory nor mobile hints. Keep a
// smaller opening on those devices and never override an explicit low-memory
// or mobile report. Touch-only tablets can also advertise a desktop platform.
function previewLimit(browser) {
    if (browser?.deviceMemory >= 8 && browser.userAgentData?.mobile === false) return 20 * MIB;
    if (desktopWithoutHints(browser)) return 12 * MIB;
    return 0;
}

export function canPreview(file, browser) {
    return file.size >= 8 * MIB &&
        (/^audio\/mp(eg|3)\b/i.test(file.type) || /\.mp3$/i.test(file.name)) &&
        previewLimit(browser) > 0;
}

// Compare every completed cut, including the one whose search window
// extends beyond the last transcribed sample. MP3 padding can change a cut.
export function sameOpening({ pcm, segments }, longer) {
    const chunks = splitAudio(longer);
    if (!segments.length || chunks.length <= segments.length) return false;
    let end = 0;
    for (const [i, seg] of segments.entries()) {
        const chunk = chunks[i];
        end = chunk.start + chunk.audio.length;
        if (seg.start !== chunk.start / SAMPLE_RATE || seg.end !== end / SAMPLE_RATE) return false;
    }
    for (let i = 0; i < end; i++) {
        if (pcm[i] !== longer[i]) return false;
    }
    return true;
}

// WebKit reports a page error for reads above 100 MiB even if we catch the
// rejection. Keep each read bounded and assemble one buffer for Web Audio.
async function readInSlices(file) {
    const bytes = new Uint8Array(file.size);
    const step = 8 * MIB;
    for (let start = 0; start < file.size; start += step) {
        const end = Math.min(start + step, file.size);
        const part = await file.slice(start, end).arrayBuffer();
        if (part.byteLength !== end - start) {
            throw new DOMException("Incomplete audio read", "NotReadableError");
        }
        bytes.set(new Uint8Array(part), start);
    }
    return bytes.buffer;
}

export async function prepareAudio(file, {
    load, show, language = null, prefetch, decoderSlots, id3Bytes = 0,
    browser = globalThis.navigator, decode = decodeTo16kMono,
}) {
    async function read(blob) {
        const buffer = blob.size > 100 * MIB ? await readInSlices(blob) : await blob.arrayBuffer();
        return decode(buffer, { shared: blob === file });
    }

    if (!canPreview(file, browser)) return { dec: await read(file) };

    const prefix = bytes => read(file.slice(0, bytes)).catch(() => null);
    // Large covers can fill the entire opening. Only enlarge the slice when
    // it will reach past the tag, keeping byte zero for decoder alignment.
    const largeTag = id3Bytes >= PREFIX_BYTES && id3Bytes < 4 * MIB;
    const first = prefix(largeTag ? 4 * MIB : PREFIX_BYTES);
    // On large recordings Web Audio can allocate several GiB while Nano
    // initializes its WASM heap. Start both the model and the small preview
    // immediately, then let the full decode overlap inference, not setup.
    let early = file.size >= 64 * MIB && desktopWithoutHints(browser) ? load() : undefined;
    let complete = false;
    const full = (early ? early.then(() => read(file)) : read(file)).finally(() => { complete = true; });
    const untilFull = partial => Promise.race([partial, full.then(() => null)]);
    try {
        const partial = await untilFull(first);
        if (partial && !complete) {
            // Read from byte zero to preserve decoder delay and resampling phase.
            const extended = file.size >= 32 * MIB
                ? prefix(Math.min(previewLimit(browser), Math.floor(file.size / 6))) : null;
            early = (early ?? load()).then(loaded => preview(loaded, partial, extended));
            early.catch(() => {}); // Surface load errors when transcription takes ownership.
        }
        const dec = await full;
        return early ? { dec, early } : { dec };
    } catch (error) {
        early?.then(({ transcriber }) => transcriber.dispose()).catch(() => {});
        throw error;
    }

    async function preview(loaded, partial, extended) {
        let opening;
        let shown = 0, waitMs = 0;
        const start = performance.now();
        // Always finish an in-flight decoder group, even when the full
        // recording becomes available in the middle of it.
        async function infer(pcm) {
            const segments = await loaded.transcriber.transcribe(pcm, {
                language, mode: "verbatim", timestamps: true,
                prefetch, decoderSlots, opening: opening?.segments,
                previewDone: () => complete,
                onSegment(seg, all) {
                    if (complete) return;
                    if (seg.words?.length) show(seg);
                    shown = all.length;
                },
            });
            if (segments.length) opening = { pcm, segments, shown, start, end: performance.now(), waitMs };
        }
        try {
            if (!complete) await infer(partial.pcm);
            if (!complete && extended) {
                const next = await untilFull(extended);
                if (next && !complete && (!opening || sameOpening(opening, next.pcm))) {
                    if (opening) waitMs = performance.now() - opening.end;
                    await infer(next.pcm);
                }
            }
            return { ...loaded, opening };
        } catch {
            // Discard all tentative output if any preview group failed.
            return loaded;
        }
    }
}

// Start only from an explicit episode selection. Before take(), cancellation
// owns both the HTTP requests and any sessions that finish initializing late.
// After take(), the normal preview/full transcription path owns disposal.
export function prepareSelectedModel(load, signal) {
    signal.throwIfAborted();
    const started = performance.now();
    const timings = {};
    let claimed = false;
    const pending = load().then(model => {
        timings.modelReadyMs = performance.now() - started;
        return model;
    });
    // A model error may arrive before the episode. Surface it on take().
    pending.catch(() => {});
    signal.addEventListener("abort", () => {
        if (!claimed) pending.then(({ transcriber }) => transcriber.dispose()).catch(() => {});
    }, { once: true });
    return {
        started, timings,
        downloaded() { timings.downloadMs = performance.now() - started; },
        take() {
            signal.throwIfAborted();
            if (claimed) throw new Error("Model already claimed");
            claimed = true;
            return pending;
        },
    };
}
