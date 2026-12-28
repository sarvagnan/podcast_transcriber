// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// Cohere Transcribe 2 Nano in the browser with onnxruntime-web.
import { restoreText } from "../transcript.js";
import * as ort from "./ort.js";
import { logMel, SAMPLE_RATE } from "./features.js";
import { splitAudio, previewChunks } from "./chunks.js";
import { prefetchFeatures } from "./prefetch.js";
import { Tokenizer } from "./tokenizer.js";
import { CtcTokenizer, usesTokenTiming, alignmentTargets, ctcFrames, timeWords, readAlignment } from "./align.js";
import { defaultDecoderSlots, GpuDecoder } from "./gpu_decoder.js";
import { prepareQ4 } from "./q4.js";
import { exclusive } from "./ortlock.js";
import { CACHE_NAME, fetchCached, pickFiles, pruneStore, releaseModelFile, storeName } from "./modelstore.js";
export { splitAudio };
const DECODER_START = 13764; // "▁"
const EOS = 3;
const MAX_LENGTH = 512;
const MAX_LAYERS = 32; // only for naming the cache outputs to keep on the GPU; real sizes come from cross_k
export class Transcriber {
    /** where the encoder (and alignment) run */
    device;
    decoderDevice;
    encoderFile;
    encoderKernel = "ort";
    encoderAttention = "ort";
    encoderOverride;
    manifest;
    /** where the model files came from, e.g. "opfs" or "opfs+network" */
    source;
    /** whether the browser agreed not to evict the stored model */
    persisted;
    /** why the fp16 encoder or the hand-written decoder failed (and a fallback is used) */
    encoderError;
    decoderError;
    /** ms to fetch the model files, and to create the sessions */
    loadMs;
    initMs;
    mel;
    tokenizer;
    ctcTokenizer;
    encoder;
    decoder;
    align;
    gpuDecoder;
    /** for the benchmark: decode with ONNX Runtime's decoder even when the hand-written one is loaded */
    useOrtDecoder;
    loadOrtDecoder;
    static async load(options = {}) {
        const transcriber = new Transcriber();
        try {
            return await transcriber.initialize(options);
        } catch (error) {
            // Cancellation can arrive between creating the encoder, decoder
            // and alignment sessions. Release whichever ones already exist.
            await transcriber.dispose();
            throw error;
        }
    }
    async initialize(options = {}) {
        const {
            base = "./", model = "q4", dir = `${base}models/${model}/`, device = "auto",
            decoderDevice = null, encoder = null, parallelAlignment = false, onProgress, signal,
        } = options;
        signal?.throwIfAborted();
        const t = this;
        const webgpu = device !== "wasm" && "gpu" in navigator && (await navigator.gpu.requestAdapter().catch(() => null));
        t.device = webgpu ? "webgpu" : "wasm";
        const [mel, tok, ctcTok] = await Promise.all([
            fetch(`${base}assets/mel_filters.bin`, { signal }).then((r) => r.arrayBuffer()),
            Tokenizer.load(`${base}assets/tokenizer.json`, signal),
            CtcTokenizer.load(`${base}assets/ctc_tokenizer.json`, signal),
        ]);
        t.mel = new Float32Array(mel);
        t.tokenizer = tok;
        t.ctcTokenizer = ctcTok;
        // Firefox may wait for a permission prompt indefinitely. Persistence
        // only affects future eviction, so model loading can proceed either way.
        t.persisted = false;
        navigator.storage?.persist?.().then(granted => { t.persisted = granted; }).catch(() => {});
        // decoder: ONNX Runtime session, or the hand-written WebGPU runtime (?decoder=custom) with its own weight file
        // ("custom" is the default on WebGPU; ?decoder=webgpu picks ONNX Runtime's)
        const manifest = await (await fetch(`${dir}manifest.json`, { cache: "no-store", signal })).json();
        t.manifest = manifest;
        const pick = pickFiles(manifest, webgpu || null, decoderDevice, encoder);
        t.decoderDevice = pick.decoderDevice;
        const custom = t.decoderDevice === "custom";
        t.encoderFile = pick.encoderFile;
        const withData = (f) => (manifest.files[`${f}.data`] ? [f, `${f}.data`] : [f]);
        const fetchFile = (f, onProg) => fetchCached(`${dir}${f}`, manifest.files[f].sha256, onProg, signal);
        // sessions are created in the model queue: two WebGPU sessions being created at once fail (the voice model may be loading)
        const releaseFiles = webgpu && !webgpu.features.has("subgroups") && navigator.deviceMemory == null;
        t.releasedWeightBytes = 0;
        const release = (bufs, f) => {
            if (!releaseFiles) return;
            for (const name of withData(f)) t.releasedWeightBytes += releaseModelFile(bufs[name]);
        };
        const session = (f, bufs, o) => exclusive(() => ort.InferenceSession.create(bufs[f], bufs[`${f}.data`] ? { ...o, externalData: [{ path: `${f}.data`, data: bufs[`${f}.data`] }] } : o));
        const loadSession = async (f, o, onProg) => {
            const bufs = {};
            for (const x of withData(f))
                bufs[x] = (await fetchFile(x, onProg)).buf;
            const loaded = await session(f, bufs, o);
            release(bufs, f);
            return loaded;
        };
        const files = pick.files;
        const progress = Object.fromEntries(files.map((f) => [f, [0, 0]]));
        const report = () => {
            const sum = (i) => files.reduce((a, f) => a + progress[f][i], 0);
            onProgress?.(sum(0), sum(1));
        };
        let t0 = performance.now();
        const got = await Promise.all(files.map((f) => fetchFile(f, (g, n) => { progress[f] = [g, n]; report(); })));
        signal?.throwIfAborted();
        // no closure may reference `got` or `bufs`: t.loadOrtDecoder would keep the downloaded weights alive with them
        let bufs = {};
        for (let i = 0; i < files.length; i++)
            bufs[files[i]] = got[i].buf;
        const decJson = custom ? JSON.parse(new TextDecoder().decode(bufs["decoder.json"])) : null;
        // keep every stored file of this model (e.g. the comparison decoder the benchmark loads); drop the rest
        pruneStore(new Set(Object.entries(manifest.files).map(([f, m]) => storeName(`${dir}${f}`, m.sha256))), dir);
        try {
            (await caches.open(CACHE_NAME)).keys().then((ks) => ks.forEach((k) => !/\?v=/.test(k.url) && caches.open(CACHE_NAME).then((c) => c.delete(k))));
        }
        catch { /* no Cache API */ }
        const sources = [...new Set(got.map((x) => x.source))];
        t.source = sources.join("+");
        t.loadMs = performance.now() - t0;
        t0 = performance.now();
        const opts = (dev, outs) => ({
            executionProviders: [dev],
            logSeverityLevel: 3, // errors only: the graphs carry harmless unused-initializer warnings
            graphOptimizationLevel: "all",
            ...(dev === "webgpu" && outs.length ? { preferredOutputLocation: Object.fromEntries(outs.map((o) => [o, "gpu-buffer"])) } : {}),
        });
        // keep cross K/V on the GPU only if the decoder runs there too
        const encOuts = [...(t.decoderDevice !== "wasm" ? ["cross_k", "cross_v"] : []), "h_ts", "h_wb"];
        try {
            t.encoder = await session(t.encoderFile, bufs, opts(t.device, encOuts));
            release(bufs, t.encoderFile);
        }
        catch (e) {
            if (t.encoderFile === "encoder.onnx")
                throw e;
            // fp16 kernels missing on this browser: fall back to the fp32 encoder
            console.warn("fp16 encoder failed, using fp32:", e);
            release(bufs, t.encoderFile);
            t.encoderError = e.message;
            t.encoderFile = "encoder.onnx";
            t.encoder = await loadSession("encoder.onnx", opts(t.device, encOuts), onProgress);
        }
        signal?.throwIfAborted();
        // KV caches stay on the GPU; names cover both the traced and the fused (per-layer) decoder
        const kvOuts = ["present_k", "present_v", ...[...Array(MAX_LAYERS).keys()].flatMap((i) => [`present_k_${i}`, `present_v_${i}`])];
        if (custom) {
            try {
                t.gpuDecoder = await GpuDecoder.create(await ort.env.webgpu.device, decJson, bufs["decoder.bin"].buffer, MAX_LENGTH);
            }
            catch (e) {
                // unexpected WebGPU limits etc.: fall back to ONNX Runtime's decoder
                console.warn("custom WebGPU decoder failed, using ONNX Runtime's:", e);
                release(bufs, "decoder.bin");
                t.decoderError = e.message;
                t.decoderDevice = "webgpu";
                t.decoder = await loadSession("decoder.onnx", opts("webgpu", kvOuts));
            }
        }
        else
            t.decoder = await session("decoder.onnx", bufs, opts(t.decoderDevice, kvOuts));
        release(bufs, custom ? "decoder.bin" : "decoder.onnx");
        signal?.throwIfAborted();
        // CPU outputs are downloaded serially by ORT. Keep both on-device
        // until we can request the two reads together on slow adapters.
        if (parallelAlignment && t.device === "webgpu") {
            try {
                t.align = await session("align.onnx", bufs, opts(t.device, ["ctc", "boundary"]));
            } catch (error) {
                signal?.throwIfAborted();
                console.warn("GPU alignment outputs unavailable, using CPU outputs:", error);
            }
        }
        t.align ??= await session("align.onnx", bufs, opts(t.device, []));
        // The CPU output fallback above still needs the same alignment file.
        release(bufs, "align.onnx");
        // Take one snapshot just before compiling the first encoder
        // kernels. Late results cannot change an in-flight transcription.
        const { q4Choice } = options;
        if (q4Choice && (q4Choice.kernel !== "ort" || q4Choice.attention) &&
            t.device === "webgpu" && t.encoderFile === "encoder-fp16.onnx")
            t.encoderOverride = await prepareQ4(await ort.env.webgpu.device, q4Choice);
        bufs = null; // the weights live on the GPU (or in ONNX Runtime) now
        t.initMs = performance.now() - t0;
        // for the benchmark: ONNX Runtime's decoder alongside the hand-written one (downloaded once on demand)
        t.loadOrtDecoder = async (onProgress) => {
            if (t.decoder)
                return t.decoder;
            t.decoder = await loadSession("decoder.onnx", opts(t.device, kvOuts), onProgress);
            return t.decoder;
        };
        return t;
    }
    prompt(language, mode) {
        const tk = this.tokenizer;
        return [
            DECODER_START,
            tk.id("<|startofcontext|>"),
            tk.id("<|startoftranscript|>"),
            tk.id("<|pnc|>"),
            tk.id(`<|${mode}|>`),
            // without a language the slot is left open: the model fills it in with the language it hears, then the words
            // (it names the language right on all 28 of its own FLEURS test clips; <|unklang|> gave the same words but no
            // language)
            ...(language ? [tk.id(`<|${language}|>`)] : []),
        ];
    }
    /** The language a decode starts with when the prompt left it open, and the tokens after it. */
    heard(out) {
        const m = out.length ? /^<\|([a-z]{2,3})\|>$/.exec(this.tokenizer.vocab[out[0]] ?? "") : null;
        return m && this.tokenizer.special.has(out[0]) ? [m[1], out.slice(1)] : [null, out];
    }
    /**
     * Transcribe one ≤35 s chunk. onToken(textSoFar) is called as tokens arrive. With timestamps, the result
     * also has words: [{ text, start, end }] in seconds from the chunk's start.
     */
    transcribeChunk(audio, opts) { return exclusive(() => this.transcribeChunkNow(audio, opts)); }
    async encodeChunk(audio, timestamps, prepared, overlapDecoder = false) {
        const timing = { features: 0, encoder: 0, decoder: 0, tokens: 0 };
        let t0 = performance.now();
        const { data, frames } = prepared ?? logMel(audio, this.mel);
        if (prepared) timing.prefetchedMs = prepared.ms;
        timing.features = performance.now() - t0;
        t0 = performance.now();
        timing.encoderStart = t0;
        const feats = new ort.Tensor("float32", data, [1, frames, 128]);
        const encode = () => this.encoder.run({ features: feats }, ["cross_k", "cross_v", ...(timestamps ? ["h_ts", "h_wb"] : [])]);
        const enc = this.encoderOverride ? await this.encoderOverride(encode,
            kernel => { this.encoderKernel = kernel; },
            () => { this.encoderAttention = "unrolled"; },
        ) : await encode();
        // The slow single-slot decoder can submit to the same ordered queue
        // immediately. All other callers expect a completed encoder here.
        if (this.device === "webgpu" && !overlapDecoder)
            await (await ort.env.webgpu.device).queue.onSubmittedWorkDone();
        timing.encoder = performance.now() - t0;
        return { timing, frames, feats, enc };
    }
    async transcribeChunkNow(audio, { language = null, mode = "verbatim", onToken, timestamps = false, prepared } = {}) {
        const overlap = this.gpuDecoder?.slowReadback && !this.useOrtDecoder;
        const { timing, frames, feats, enc } = await this.encodeChunk(audio, timestamps, prepared, overlap);
        const crossK = enc.cross_k, crossV = enc.cross_v;
        const t0 = performance.now();
        const prompt = this.prompt(language, mode);
        if (this.gpuDecoder && !this.useOrtDecoder) {
            let out;
            try {
                this.gpuDecoder.setCross(crossK.gpuBuffer, crossV.gpuBuffer, crossK.dims[2]);
                const decode = () => this.gpuDecoder.decode(prompt, {
                    eos: EOS, maxLength: MAX_LENGTH, onToken: (o) => onToken?.(this.tokenizer.decode(o)),
                });
                if (overlap) {
                    // Keep the completion timestamp for profiling, without
                    // blocking decoder submission or charging the wait twice.
                    const ready = this.gpuDecoder.device.queue.onSubmittedWorkDone()
                        .then(() => performance.now() - timing.encoderStart);
                    [out, timing.encoder] = await Promise.all([decode(), ready]);
                } else out = await decode();
            }
            finally {
                crossK.dispose?.();
                crossV.dispose?.();
            }
            const decoderStart = overlap ? timing.encoderStart + timing.encoder : t0;
            return this.finish(out, timing, performance.now() - decoderStart, { frames, feats, enc, timestamps, language });
        }
        // fused decoder (build_decoder.py): per-layer caches, sequence lengths passed in
        const decoder = this.decoder; // loaded whenever the hand-written decoder isn't used
        const fused = decoder.inputNames.includes("past_k_0");
        // cache sizes from the decoder's own input shapes: past_k_<i> [1, kv heads, past, head dim] (fused) or
        // past_k [layers, kv heads, past, head dim] (traced); cross_k gives the layer count
        const meta = (n) => {
            const m = decoder.inputMetadata?.find?.((m) => m.name === n);
            // the head counts and sizes are fixed numbers; only the sequence dims are symbolic
            return m?.isTensor ? m.shape : undefined;
        };
        const LAYERS = crossK.dims[0];
        const [, KV_HEADS = 4, , HEAD_DIM = 128] = meta(fused ? "past_k_0" : "past_k") || [];
        const empty = (shape) => new ort.Tensor("float32", new Float32Array(0), shape);
        let cache = fused
            ? Object.fromEntries([...Array(LAYERS).keys()].flatMap((i) => [[`past_k_${i}`, empty([1, KV_HEADS, 0, HEAD_DIM])], [`past_v_${i}`, empty([1, KV_HEADS, 0, HEAD_DIM])]]))
            : { past_k: empty([LAYERS, KV_HEADS, 0, HEAD_DIM]), past_v: empty([LAYERS, KV_HEADS, 0, HEAD_DIM]) };
        let ids = prompt;
        let past = 0;
        const out = [];
        let nextPaint = t0 + 100;
        try {
            while (prompt.length + out.length < MAX_LENGTH) {
                const feed = {
                    input_ids: new ort.Tensor("int64", BigInt64Array.from(ids, BigInt), [1, ids.length]),
                    cross_k: crossK, cross_v: crossV, ...cache,
                };
                if (fused) {
                    feed.seqlens_k = new ort.Tensor("int32", Int32Array.of(past + ids.length - 1), [1]);
                    feed.total_seq_len = new ort.Tensor("int32", Int32Array.of(past + ids.length), []);
                }
                const r = await decoder.run(feed);
                past += ids.length;
                for (const t of Object.values(cache))
                    t.dispose?.();
                cache = Object.fromEntries(Object.keys(cache).map((k) => [k, r[k.replace("past", "present")]]));
                const logits = r.logits.data; // float32 logits on the CPU
                let best = 0;
                for (let i = 1; i < logits.length; i++)
                    if (logits[i] > logits[best])
                        best = i;
                r.logits.dispose?.();
                if (best === EOS)
                    break;
                out.push(best);
                ids = [best];
                onToken?.(this.tokenizer.decode(out));
                // WASM inference can resolve purely through microtasks. Let
                // the player paint and handle input during long CPU runs.
                if (this.decoderDevice === "wasm" && performance.now() >= nextPaint) {
                    if (globalThis.scheduler?.yield) await globalThis.scheduler.yield();
                    else await new Promise(resolve => setTimeout(resolve, 0));
                    nextPaint = performance.now() + 100;
                }
            }
        }
        finally {
            for (const t of Object.values(cache))
                t.dispose?.();
            crossK.dispose?.();
            crossV.dispose?.();
        }
        return this.finish(out, timing, performance.now() - t0, { frames, feats, enc, timestamps, language });
    }
    // Keep each encoder result on the GPU until the parallel decoder has
    // finished. Each chunk still uses its own frame count and alignment.
    async transcribeGroup(decoder, chunks, nextAudio, features, { language, mode, timestamps }) {
        const inputs = [];
        try {
            for (const [i, chunk] of chunks.entries()) {
                const prepared = features?.advance(chunk.audio, chunks[i + 1]?.audio ?? nextAudio);
                const input = await this.encodeChunk(chunk.audio, timestamps, prepared);
                inputs.push(input);
            }
            const start = performance.now();
            inputs.forEach(({ enc: { cross_k: k, cross_v: v } }, i) =>
                decoder.setCross(k.gpuBuffer, v.gpuBuffer, k.dims[2], i));
            const tokens = await decoder.decode(this.prompt(language, mode), { eos: EOS, maxLength: MAX_LENGTH });
            const share = (performance.now() - start) / chunks.length;
            const results = [];
            for (const [i, input] of inputs.entries()) {
                input.timing.decoderSlots = chunks.length;
                results.push(await this.finish(tokens[i], input.timing, share, {
                    ...input, timestamps, language, releaseAlignment: false,
                }));
            }
            return results;
        } finally {
            for (const { enc } of inputs)
                for (const tensor of Object.values(enc)) tensor.dispose?.();
        }
    }
    /** Text, timings and (optionally) word timestamps for decoded tokens. */
    async finish(all, timing, decoderMs, { frames, feats, enc, timestamps, language, releaseAlignment = true }) {
        timing.decoder = decoderMs;
        timing.tokens = all.length;
        const [heard, out] = language ? [null, all] : this.heard(all);
        language = language ?? heard;
        const text = this.tokenizer.decode(out).trim();
        const result = { text, tokens: out, timing, language: language ?? undefined };
        if (timestamps) {
            const ta = performance.now();
            try {
                const targets = alignmentTargets(text, out, language, this.tokenizer, this.ctcTokenizer);
                if (targets.labels.length) {
                    const r = await this.align.run({
                        h_ts: enc.h_ts, h_wb: enc.h_wb, features: feats,
                        labels: new ort.Tensor("int64", BigInt64Array.from(targets.labels, BigInt), [targets.labels.length]),
                    });
                    const S = ctcFrames(frames);
                    const [ctc, boundary] = await readAlignment(r);
                    const timed = timeWords(targets, ctc, S, boundary, frames);
                    result.words = restoreText(timed.words, text);
                    result.alignmentError = timed.error;
                }
                else
                    result.words = [];
            }
            finally {
                if (releaseAlignment) {
                    enc.h_ts.dispose?.();
                    enc.h_wb.dispose?.();
                }
            }
            timing.align = performance.now() - ta;
        }
        return result;
    }
    /** Transcribe audio of any length. Returns segments with start/end seconds. */
    async transcribe(audio, { language = null, mode = "verbatim", onSegment, onToken, priority, timestamps = true,
        have = [], opening = [], previewDone, prefetch = true, decoderSlots = defaultDecoderSlots(globalThis.navigator, this.gpuDecoder?.slowReadback) } = {}) {
        // The player has already checked the exact PCM and chunk boundaries
        // for this chronological prefix. Keep its timings and publish it once.
        const segments = [...opening], chunks = splitAudio(audio);
        const left = previewDone
            ? previewChunks(chunks, opening.length, decoderSlots)
            : chunks.slice(opening.length);
        // chunks split the same way as before (the same audio, decoded the same way) are done already
        for (const h of [...have].sort((a, b) => a.start - b.start)) {
            const i = left.findIndex((c) => Math.abs(c.start / SAMPLE_RATE - h.start) < 1e-3 && Math.abs(c.start / SAMPLE_RATE + c.audio.length / SAMPLE_RATE - h.end) < 1e-3);
            if (i < 0)
                continue;
            left.splice(i, 1);
            segments.push({ ...h, timing: { features: 0, encoder: 0, decoder: 0, tokens: 0 } });
        }
        const endOf = (c) => (c.start + c.audio.length) / SAMPLE_RATE;
        let waitFor = undefined;
        // Only chronological WebGPU runs have a predictable next chunk and
        // spare CPU time. Keep priority playback and WASM on the original path.
        const features = prefetch && this.device === "webgpu" && !priority && left.length > 1
            ? prefetchFeatures(this.mel) : null;
        const publish = async (chunk, r) => {
            const start = chunk.start / SAMPLE_RATE, end = endOf(chunk);
            const seg = { start, end, text: r.text, timing: r.timing, ...(r.language ? { language: r.language } : {}) };
            if (r.words)
                seg.words = r.words.map((w) => ({ ...w, start: w.start + start, end: w.end + start }));
            // Each decoded chunk has trimmed edges, so only this boundary has
            // no source separator. Use the same convention as the aligner.
            if (start && seg.words?.length && usesTokenTiming(r.text, r.language))
                seg.words[0].before = "";
            const at = segments.findIndex((x) => x.start > start);
            segments.splice(at < 0 ? segments.length : at, 0, seg);
            await waitFor; // the previous chunk's follow-up work (it ran alongside this chunk)
            waitFor = onSegment?.(seg, segments);
        };
        let first = !opening.length;
        try {
            while (left.length && !previewDone?.()) {
                // Stream the first chunk immediately. Seeking, partial-token
                // callbacks and incomplete groups retain single-chunk behavior.
                if (!first && !priority && !onToken && !this.useOrtDecoder &&
                    decoderSlots > 1 && left.length >= decoderSlots) {
                    const decoder = await this.gpuDecoder?.grouped(decoderSlots);
                    if (decoder) {
                        const group = left.splice(0, decoderSlots);
                        const results = await exclusive(() => this.transcribeGroup(decoder, group, left[0]?.audio,
                            features, { language, mode, timestamps }));
                        for (const [i, item] of group.entries()) await publish(item, results[i]);
                        continue;
                    }
                }
                first = false;
                const t = (await priority?.()) ?? 0, after = left.findIndex((c) => endOf(c) > t);
                const [chunk] = left.splice(after >= 0 ? after : left.length - 1, 1); // left stays in time order
                const start = chunk.start / SAMPLE_RATE;
                const end = start + chunk.audio.length / SAMPLE_RATE;
                const [chars, secs] = segments.reduce(([c, d], x) => [c + x.text.length, d + x.end - x.start], [0, 0]);
                const rate = secs > 5 && chars ? chars / secs : 14; // characters a second
                const r = await this.transcribeChunk(chunk.audio, {
                    prepared: features?.advance(chunk.audio, left[0]?.audio),
                    // the partial text has no timings yet: give it the span it likely covers at the pace heard so far, so
                    // it doesn't spread over the whole chunk and then shrink back as tokens arrive
                    language, mode, timestamps, onToken: onToken && ((text) => onToken(segments, { start, end: Math.min(end, start + text.length / rate), text })),
                });
                await publish(chunk, r);
            }
        }
        finally {
            features?.stop();
        }
        await waitFor;
        return segments;
    }
    async dispose() {
        await this.encoder?.release?.().catch(() => {});
        await this.decoder?.release?.().catch(() => {});
        await this.align?.release?.().catch(() => {});
        this.gpuDecoder?.dispose?.();
        this.encoder = this.decoder = this.align = this.gpuDecoder = null;
    }
}
