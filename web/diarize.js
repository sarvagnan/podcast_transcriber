// Nemotron-3-Diarization in the browser via ONNX Runtime Web (embed.onnx + step_int8.onnx).
// 1:1 port of the offline chunking + Arrival-Order Speaker Cache (AOSC) from diarize_c/diarize.c.
import { prepareSpeakerFiles } from "./diar_startup.js";
import * as ort from "./asr/ort.js";
import { SAMPLE_RATE } from "./asr/features.js";
import { embeddingWindow, HOP_SAMPLES, logMelWindow } from "./diar_features.js";
import { exclusive } from "./asr/ortlock.js";
import { fetchCached } from "./asr/modelstore.js";

const NEMOTRON_CACHE_VERSION = "nemotron-3-diar-v1";

const SUBSAMPLING = 8;
const D_MODEL = 512;
const NUM_SPEAKERS = 8;
const CHUNK_LENGTH = 340;
const CHUNK_RIGHT_CTX = 40;
const OFFLINE_FIFO_LEN = 40;
const OFFLINE_UPD_PERIOD = 300;
const SPK_CACHE_LEN = 264;
const SILENCE_PER_SPK = 1;
const PRED_THRESHOLD = 0.25;
const LATEST_BOOST = 0.05;
const MIN_POS_SCORES = 16;
const NUM_STRONG_BOOST = 24;
const NUM_WEAK_BOOST = 48;
const HOP_S = 0.01;

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

function boostSpeakerScores(scores, offset, N, k, boost) {
    const arr = new Array(N);
    for (let i = 0; i < N; i++) arr[i] = i;
    arr.sort((a, b) => {
        const d = scores[offset + b] - scores[offset + a];
        return d !== 0 ? d : a - b;
    });
    const lim = Math.min(k, N);
    for (let i = 0; i < lim; i++) scores[offset + arr[i]] += boost;
}

class SpeakerCache {
    constructor(silenceEmbeds) {
        this.silenceEmbeds = silenceEmbeds;
        this.embeds = new Float32Array(SPK_CACHE_LEN * D_MODEL);
        this.probs = new Float32Array(SPK_CACHE_LEN * NUM_SPEAKERS);
        this.fifo = new Float32Array((OFFLINE_FIFO_LEN + CHUNK_LENGTH) * D_MODEL);
        this.numCache = 0;
        this.numFifo = 0;
        this.isCompressed = false;
    }

    compress(candEmbeds, candProbs, N) {
        const numScored = N + SILENCE_PER_SPK;
        const scores = new Float32Array(NUM_SPEAKERS * numScored);
        const log05 = Math.log(0.5);
        const lc = new Float32Array(NUM_SPEAKERS);

        for (let t = 0; t < N; t++) {
            const pOff = t * NUM_SPEAKERS;
            let sumLc = 0;
            for (let sp = 0; sp < NUM_SPEAKERS; sp++) {
                const comp = Math.max(PRED_THRESHOLD, 1 - candProbs[pOff + sp]);
                lc[sp] = Math.log(comp);
                sumLc += lc[sp];
            }
            for (let sp = 0; sp < NUM_SPEAKERS; sp++) {
                const p = candProbs[pOff + sp];
                let val = -Infinity;
                if (p > 0.5) {
                    const pr = Math.max(PRED_THRESHOLD, p);
                    val = Math.log(pr) - lc[sp] + sumLc - log05;
                }
                scores[sp * numScored + t] = val;
            }
        }

        for (let sp = 0; sp < NUM_SPEAKERS; sp++) {
            const off = sp * numScored;
            let posCnt = 0;
            for (let t = 0; t < N; t++) {
                if (scores[off + t] > 0) posCnt++;
            }
            if (posCnt >= MIN_POS_SCORES) {
                for (let t = 0; t < N; t++) {
                    if (scores[off + t] <= 0) scores[off + t] = -Infinity;
                }
            }
            for (let t = SPK_CACHE_LEN; t < N; t++) scores[off + t] += LATEST_BOOST;
            boostSpeakerScores(scores, off, N, NUM_STRONG_BOOST, -2 * log05);
            boostSpeakerScores(scores, off, N, NUM_WEAK_BOOST, -log05);
            for (let q = 0; q < SILENCE_PER_SPK; q++) scores[off + N + q] = Infinity;
        }

        const total = NUM_SPEAKERS * numScored;
        const idxArr = new Int32Array(total);
        for (let i = 0; i < total; i++) idxArr[i] = i;
        idxArr.sort((a, b) => {
            const sa = scores[a], sb = scores[b];
            if (sa < sb) return 1;
            if (sa > sb) return -1;
            return a - b;
        });

        const sentinel = total;
        const chosen = new Int32Array(SPK_CACHE_LEN);
        for (let i = 0; i < SPK_CACHE_LEN; i++) {
            const idx = idxArr[i];
            chosen[i] = scores[idx] === -Infinity ? sentinel : idx;
        }
        chosen.sort((a, b) => a - b);

        for (let i = 0; i < SPK_CACHE_LEN; i++) {
            const idx = chosen[i];
            const f = idx === sentinel ? N : idx % numScored;
            if (f >= N) {
                this.embeds.set(this.silenceEmbeds, i * D_MODEL);
                this.probs.fill(0, i * NUM_SPEAKERS, (i + 1) * NUM_SPEAKERS);
            } else {
                this.embeds.set(candEmbeds.subarray(f * D_MODEL, (f + 1) * D_MODEL), i * D_MODEL);
                this.probs.set(candProbs.subarray(f * NUM_SPEAKERS, (f + 1) * NUM_SPEAKERS), i * NUM_SPEAKERS);
            }
        }
        this.numCache = SPK_CACHE_LEN;
        this.isCompressed = true;
    }

    update(stepEmbeds, stepLogits, S, numChunkFrames) {
        // Pool 10 ms probabilities to 80 ms encoder frame rate
        const probs = new Float32Array(S * NUM_SPEAKERS);
        for (let t = 0; t < S; t++) {
            for (let sp = 0; sp < NUM_SPEAKERS; sp++) {
                let sum = 0;
                for (let u = 0; u < SUBSAMPLING; u++) {
                    sum += sigmoid(stepLogits[(t * SUBSAMPLING + u) * NUM_SPEAKERS + sp]);
                }
                probs[t * NUM_SPEAKERS + sp] = sum / SUBSAMPLING;
            }
        }

        const oldCache = this.numCache;
        const oldFifo = this.numFifo;
        const chunkStart = oldCache + oldFifo;

        // Append chunk embeds to FIFO
        this.fifo.set(
            stepEmbeds.subarray(chunkStart * D_MODEL, (chunkStart + numChunkFrames) * D_MODEL),
            oldFifo * D_MODEL,
        );
        let fifoTotal = oldFifo + numChunkFrames;

        let numPopped = 0;
        if (fifoTotal > OFFLINE_FIFO_LEN) {
            numPopped = Math.max(fifoTotal - OFFLINE_FIFO_LEN, OFFLINE_UPD_PERIOD);
            if (numPopped > fifoTotal) numPopped = fifoTotal;
        }

        if (numPopped > 0) {
            const candLen = oldCache + numPopped;
            const candEmbeds = new Float32Array(candLen * D_MODEL);
            const candProbs = new Float32Array(candLen * NUM_SPEAKERS);

            if (oldCache > 0) {
                candEmbeds.set(this.embeds.subarray(0, oldCache * D_MODEL), 0);
                if (this.isCompressed) {
                    candProbs.set(this.probs.subarray(0, oldCache * NUM_SPEAKERS), 0);
                } else {
                    candProbs.set(probs.subarray(0, oldCache * NUM_SPEAKERS), 0);
                }
            }
            candEmbeds.set(this.fifo.subarray(0, numPopped * D_MODEL), oldCache * D_MODEL);
            candProbs.set(
                probs.subarray(oldCache * NUM_SPEAKERS, (oldCache + numPopped) * NUM_SPEAKERS),
                oldCache * NUM_SPEAKERS,
            );

            const rem = fifoTotal - numPopped;
            if (rem > 0) {
                this.fifo.copyWithin(0, numPopped * D_MODEL, fifoTotal * D_MODEL);
            }
            fifoTotal = rem;

            if (candLen > SPK_CACHE_LEN) {
                this.compress(candEmbeds, candProbs, candLen);
            } else {
                this.embeds.set(candEmbeds, 0);
                this.probs.set(candProbs, 0);
                this.numCache = candLen;
            }
        }
        this.numFifo = fifoTotal;
    }
}

export class Diarizer {
    static async load({
        dir = "/models/nemotron-diar/", backend = "webgpu", optimizeStep = false,
        tuneKernels = false, sharedRotations = false, onProgress,
    } = {}) {
        const d = new Diarizer();
        const t0 = performance.now();
        const adapter = backend !== "wasm" && navigator.gpu
            ? await navigator.gpu.requestAdapter().catch(() => null) : null;
        d.backend = adapter ? "webgpu" : "wasm";
        const stepFile = d.backend === "webgpu" ? "step.onnx" : "step_int8.onnx";
        onProgress?.(`Loading Nemotron-3 (${stepFile})...`, 0.02);

        // Never wait on a late benchmark. Only the independent WebGPU worker
        // opts in, keeping retries and the experimental graph on stock ORT.
        d.stepKernels = [];
        let prepareKernels, probe;
        if (tuneKernels && !optimizeStep && adapter && !adapter.features.has("subgroups") &&
            adapter.features.has("timestamp-query")) {
            const started = performance.now();
            probe = { status: "late" };
            import("./diar_kernels.js").then(async ({ probeSpeakerKernels, prepareSpeakerKernels }) => {
                const choice = await probeSpeakerKernels(adapter);
                probe = { status: "complete", ms: performance.now() - started, ...choice.results };
                if (choice.dense || choice.heads)
                    prepareKernels = device => prepareSpeakerKernels(device, choice, d.stepKernels);
            }).catch(() => { probe = { status: "unavailable" }; });
        }

        const files = ["mel_filters.bin", "silence_embeds.bin", "embed.onnx", stepFile];
        const loadedBytes = new Map();
        const totalBytes = new Map();
        const sources = new Set();
        const report = () => {
            let got = 0, tot = 0;
            for (const f of files) {
                got += loadedBytes.get(f) || 0;
                tot += totalBytes.get(f) || 0;
            }
            if (tot > 0) {
                const frac = Math.min(1, got / tot);
                onProgress?.(
                    `Loading Nemotron-3 (${stepFile}): ${(got / 1e6).toFixed(0)}/${(tot / 1e6).toFixed(0)} MB`,
                    0.02 + 0.78 * frac,
                );
            }
        };

        const fetchOne = async (f) => {
            const res = await fetchCached(`${dir}${f}`, `${NEMOTRON_CACHE_VERSION}-${f}`, (got, tot) => {
                loadedBytes.set(f, got);
                if (tot > 0) totalBytes.set(f, tot);
                report();
            });
            sources.add(res.source);
            return res.buf;
        };

        const compact = adapter && !adapter.features.has("subgroups") && navigator.deviceMemory == null;
        const timing = {};
        d.startup = timing;
        const { mel: melU8, silence: silU8, step: stepU8, session } = await prepareSpeakerFiles(
            fetchOne, files, bytes => exclusive(() => ort.InferenceSession.create(bytes, {
                executionProviders: ["wasm"], graphOptimizationLevel: "all", logSeverityLevel: 3,
            })), compact && sharedRotations && !optimizeStep, timing);
        d.embedSess = session;
        try {
            await d.initializeStep(stepU8, { compact, sharedRotations, optimizeStep, onProgress });
        } catch (error) {
            await d.dispose();
            throw error;
        }

        d.melFilters = new Float32Array(melU8.buffer, melU8.byteOffset, Math.floor(melU8.byteLength / 4));
        d.silenceEmbeds = new Float32Array(silU8.buffer, silU8.byteOffset, Math.floor(silU8.byteLength / 4));
        d.stepFile = stepFile;
        d.source = [...sources].join("+");
        d.loadMs = timing.filesMs;
        // Snapshot the decision at session start, even if a late probe later finishes.
        d.kernelProbe = probe;
        if (prepareKernels) {
            try { d.runStep = await prepareKernels(await ort.env.webgpu.device); }
            catch { /* Use the original ORT pipelines. */ }
        }
        d.initMs = performance.now() - t0 - d.loadMs;
        return d;
    }

    async initializeStep(stepU8, { compact, sharedRotations, optimizeStep, onProgress }) {
        onProgress?.(`Initializing Nemotron-3 (${this.backend})...`, 0.85);
        const stepOpts = {
            executionProviders: [this.backend],
            graphOptimizationLevel: "all",
            logSeverityLevel: 3,
        };
        const start = performance.now();
        const create = async (bytes, externalData) => {
            const before = performance.now();
            this.startup.graphMs = before - start;
            const session = await exclusive(() => ort.InferenceSession.create(
                bytes, externalData ? { ...stepOpts, externalData } : stepOpts));
            this.startup.stepMs = performance.now() - before;
            return session;
        };
        // Only the independent worker opts into shared rotations. A retry
        // on the page can still use external weights with the original graph.
        if (this.backend === "webgpu" && (optimizeStep === true || optimizeStep === "fused")) {
            const { createStepSession } = await import("./nemotron_graph.js");
            const step = await createStepSession(stepU8, create, optimizeStep === "fused");
            this.stepSess = step.session;
            this.stepGraph = step.graph;
        } else {
            this.stepGraph = "original";
            if (compact) {
                const { createExternalStepSession } = await import("./nemotron_graph.js");
                this.stepSess = await createExternalStepSession(stepU8, (bytes, externalData) => {
                    this.stepGraph = sharedRotations && externalData ? "shared-rotation" : "original";
                    return create(bytes, externalData);
                }, sharedRotations);
            } else {
                this.stepSess = await create(stepU8);
            }
        }
    }

    async diarize(audio, { threshold = 0.5, onProgress, gpuReady, streamScores } = {}) {
        const t0 = performance.now();
        // Compute features one embedding window at a time, including context at the edges.
        const validMelFrames = Math.floor(audio.length / HOP_SAMPLES);
        if (validMelFrames < 2) throw new Error("audio too short");
        const numEmbeds = Math.ceil(validMelFrames / SUBSAMPLING);
        // Keep short recordings on their existing schedule. At the 15-minute
        // speech overlap threshold, bound embedding storage on all browsers.
        // Transcript-first still prepares every block while Nano owns the GPU.
        const noHints = navigator.deviceMemory == null && navigator.userAgentData?.mobile == null;
        const stream = !gpuReady && (noHints || audio.length >= 900 * SAMPLE_RATE);
        const embedBlock = 8000 / SUBSAMPLING;
        const span = stream ? CHUNK_LENGTH + CHUNK_RIGHT_CTX : numEmbeds;
        const readEmbeds = embeddingWindow(numEmbeds, D_MODEL, embedBlock, span, async (first, target) => {
            const m0 = first * SUBSAMPLING;
            const m1 = Math.min(validMelFrames, m0 + embedBlock * SUBSAMPLING);
            if (!stream) onProgress?.(`Analyzing voices · ${Math.floor(100 * m0 / validMelFrames)}%`, 0.3 * m0 / validMelFrames);
            const mel = logMelWindow(audio, this.melFilters, m0, m1);
            const feat = new ort.Tensor("float32", mel, [1, m1 - m0, 128]);
            let out;
            try {
                out = await exclusive(() => this.embedSess.run({ features: feat }));
                const emb = out.embeds.data instanceof Float32Array ? out.embeds.data : await out.embeds.getData();
                target.set(emb);
            } finally {
                feat.dispose?.();
                out?.embeds.dispose?.();
            }
        });
        if (!stream) await readEmbeds(0, numEmbeds);
        const prepared = performance.now();
        let gpuWaitMs = 0;
        if (this.backend === "webgpu" && gpuReady) {
            onProgress?.("Voices analyzed · Waiting for transcription…", 0.3);
            await gpuReady;
            gpuWaitMs = performance.now() - prepared;
        }
        const stepIntervals = [];
        let stepMs = 0;
        // Chunked encoding with AOSC speaker cache
        const totalChunks = Math.ceil(numEmbeds / CHUNK_LENGTH);
        const shared = streamScores && globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined";
        // A worker retry can renumber speakers. Identify the pass across
        // structured clones of its shared score buffer, including the final result.
        const scoreStream = shared ? globalThis.crypto?.randomUUID?.() : undefined;
        const count = validMelFrames * NUM_SPEAKERS;
        const allProbs = shared
            ? new Float32Array(new SharedArrayBuffer(count * Float32Array.BYTES_PER_ELEMENT))
            : new Float32Array(count);
        const cache = new SpeakerCache(this.silenceEmbeds);

        for (let ci = 0; ci < totalChunks; ci++) {
            const startIdx = ci * CHUNK_LENGTH;
            const endIdx = Math.min(numEmbeds, startIdx + CHUNK_LENGTH);
            const ctxEnd = Math.min(numEmbeds, endIdx + CHUNK_RIGHT_CTX);
            const numChunkFrames = endIdx - startIdx;
            const numStepNew = ctxEnd - startIdx;

            const chunk = await readEmbeds(startIdx, ctxEnd);
            const stepStart = performance.now();
            const S = cache.numCache + cache.numFifo + numStepNew;
            const stepEmbeds = new Float32Array(S * D_MODEL);
            let off = 0;
            if (cache.numCache > 0) {
                stepEmbeds.set(cache.embeds.subarray(0, cache.numCache * D_MODEL), off);
                off += cache.numCache * D_MODEL;
            }
            if (cache.numFifo > 0) {
                stepEmbeds.set(cache.fifo.subarray(0, cache.numFifo * D_MODEL), off);
                off += cache.numFifo * D_MODEL;
            }
            stepEmbeds.set(chunk, off);

            const embTensor = new ort.Tensor("float32", stepEmbeds, [1, S, D_MODEL]);
            const run = () => this.stepSess.run({ embeds: embTensor });
            const res = await exclusive(() => this.runStep ? this.runStep(run) : run());
            const logits = res.logits.data instanceof Float32Array ? res.logits.data : await res.logits.getData();

            // Write chunk's 10ms probabilities into global timeline
            const chunkBase = (cache.numCache + cache.numFifo) * SUBSAMPLING;
            const outBase = startIdx * SUBSAMPLING;
            const copyFrames = Math.min(numChunkFrames * SUBSAMPLING, validMelFrames - outBase);
            for (let f = 0; f < copyFrames; f++) {
                const srcOff = (chunkBase + f) * NUM_SPEAKERS;
                const dstOff = (outBase + f) * NUM_SPEAKERS;
                for (let sp = 0; sp < NUM_SPEAKERS; sp++) {
                    allProbs[dstOff + sp] = sigmoid(logits[srcOff + sp]);
                }
            }

            if (ci + 1 < totalChunks) {
                cache.update(stepEmbeds, logits, S, numChunkFrames);
            }
            embTensor.dispose?.();
            res.logits.dispose?.();
            const end = performance.now();
            stepMs += end - stepStart;
            stepIntervals.push([stepStart - t0, end - t0]);
            const progress = (ci + 1) / totalChunks;
            // Only the committed frames are immutable. Never publish right
            // context or copy an increasingly long recording on each step.
            const frames = outBase + copyFrames;
            const scores = shared && ci + 1 < totalChunks
                ? { frames, probs: allProbs.subarray(0, frames * NUM_SPEAKERS), scoreStream } : undefined;
            onProgress?.(`Separating speakers · ${ci + 1}/${totalChunks}`, stream ? progress : 0.3 + 0.7 * progress, scores);
        }

        const preparationMs = performance.now() - t0 - stepMs - gpuWaitMs;
        // Extract speaker segments and talk time
        const segments = [];
        const talkTime = {};
        for (let sp = 0; sp < NUM_SPEAKERS; sp++) {
            let active = false;
            let startF = 0;
            let activeFrames = 0;
            for (let t = 0; t <= validMelFrames; t++) {
                const cur = t < validMelFrames && allProbs[t * NUM_SPEAKERS + sp] > threshold;
                if (cur) activeFrames++;
                if (cur && !active) {
                    startF = t;
                    active = true;
                } else if (!cur && active) {
                    segments.push({
                        speaker: sp,
                        start: Math.round(startF * HOP_S * 100) / 100,
                        end: Math.round(t * HOP_S * 100) / 100,
                    });
                    active = false;
                }
            }
            if (activeFrames > 0) {
                talkTime[sp] = Math.round(activeFrames * HOP_S * 100) / 100;
            }
        }
        segments.sort((a, b) => a.start - b.start || a.speaker - b.speaker);

        return {
            audioSeconds: audio.length / SAMPLE_RATE,
            wallSeconds: (performance.now() - t0) / 1000,
            profile: {
                preparationMs, gpuWaitMs, stepMs, stepIntervals, stepGraph: this.stepGraph,
                kernelProbe: this.kernelProbe, stepKernels: this.stepKernels,
            },
            frames: validMelFrames,
            probs: allProbs,
            scoreStream,
            segments,
            talkTime,
        };
    }

    async dispose() {
        await this.embedSess?.release?.().catch(() => {});
        await this.stepSess?.release?.().catch(() => {});
        this.embedSess = this.stepSess = this.runStep = null;
    }
}

export async function runDiarization(pcm, options, onProgress) {
    const start = performance.now();
    const model = await Diarizer.load({
        ...options, onProgress: (msg, frac) => onProgress(msg, 0.2 * frac),
    });
    try {
        const loaded = performance.now();
        const diarRes = await model.diarize(pcm, {
            gpuReady: options.gpuReady,
            streamScores: options.streamScores,
            onProgress: (msg, frac, scores) => onProgress(msg, 0.2 + 0.8 * frac, scores),
        });
        return {
            diarRes, backend: model.backend, stepFile: model.stepFile, startup: model.startup,
            loadMs: loaded - start, runMs: performance.now() - loaded,
            runStart: performance.timeOrigin + loaded,
        };
    } finally {
        await model.dispose();
    }
}
