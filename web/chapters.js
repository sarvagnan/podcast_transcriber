import { canOverlapSpeech } from "./asr/desktop.js";
// Client-side Adaptive-Lambda BGE-small Penalized DP Chapterization.
// Mirrors pipeline/chapterize.py's adaptive_dp_segment() in pure JS + Float32Array.

import { callJson, callJsonF32 } from "./core_wasm.js";
import { fmtTime } from "./rss.js";

export function chaptersFromNotes(notes, duration = Infinity) {
    const res = callJson("pc_chapters_from_notes_json", {
        notes: String(notes || ""),
        ...(Number.isFinite(duration) ? { duration } : {}),
    });
    return res?.chapters || [];
}

/**
 * Flatten diarized turns into ~45-word / ~18s timestamped beats for semantic segmentation.
 */
export function buildBeats(turns, speakerMap = null, targetWords = 45) {
    const payload = {
        turns: (turns || []).map((turn) => ({
            speaker: speakerMap?.get(Number(turn.speaker))?.name || `Speaker ${turn.speaker}`,
            start: Number(turn.start || 0),
            end: Number(turn.end || 0),
            text: String(turn.text || ""),
            words: (turn.words || []).map((w) => ({
                text: String(w.text ?? ""),
                ...(Number.isFinite(w.start) ? { start: w.start } : {}),
                ...(w.before !== undefined ? { before: w.before } : {}),
            })),
        })),
        target_words: targetWords,
    };
    return callJson("pc_build_beats_json", payload)?.beats || [];
}

/**
 * Exact O(N^2) variance-prior penalized DP with monotonic density-bounded binary search.
 */
export function adaptiveDpSegment(
    flatEmbs,
    dim,
    beats,
    totalDuration,
    {
        lamScale = 5.0,
        minLen = 3,
        minPerChapterMin = 10.0,
        maxPerChapterMin = 3.0,
    } = {},
) {
    const res = callJsonF32(
        "pc_adaptive_dp_segment_json",
        {
            beats: (beats || []).map((b) => ({
                start: Number(b.start || 0),
                end: Number(b.end || 0),
                speaker: String(b.speaker || ""),
            })),
            dim,
            totalDuration: Number(totalDuration || 0),
            lamScale,
            minLen,
            minPerChapterMin,
            maxPerChapterMin,
        },
        flatEmbs,
    );
    return res || { cuts: [], chosenLam: 0, varEp: 0 };
}

function spanExcerpt(spanBeats, headWords = 95, midWords = 55) {
    const words = spanBeats.map((b) => b.text).join(" ").trim().split(/\s+/).filter(Boolean);
    if (words.length <= headWords + midWords) return words.join(" ");
    const mid = Math.floor(words.length / 2);
    return `${words.slice(0, headWords).join(" ")} ... ${words.slice(mid, mid + midWords).join(" ")}`;
}

export function buildChapterTitlePrompts(chapters, totalDuration, context = null) {
    const spellingHints = [];
    const showTitle = context?.show?.title;
    if (showTitle) spellingHints.push(`Show: ${showTitle}`);
    const notes = context?.episode?.show_notes || "";
    if (notes) {
        const cleanLines = notes
            .split(/\r?\n/)
            .map((l) => l.replace(/\(https?:\/\/[^)]+\)/g, "").replace(/https?:\/\/\S+/g, "").replace(/^[\s•\-*–—\u200e]+/, "").trim())
            .filter((l) => l.length >= 4 && l.length <= 90 && !/^(this episode|links and show|get |submit )/i.test(l));
        if (cleanLines.length) {
            spellingHints.push(`Topics/Names mentioned in show notes: ${cleanLines.slice(0, 20).join("; ").slice(0, 600)}`);
        }
    }
    const hintBlock = spellingHints.length ? `\n\n## Optional Spelling Reference (ONLY use names that appear in the excerpt above)\n${spellingHints.join("\n")}` : "";

    return chapters.map((ch, idx) => (
        `## Transcript Excerpt — Chapter ${idx + 1} of ${chapters.length} (${fmtTime(ch.startTime)} - ${fmtTime(ch.endTime)} of ${fmtTime(totalDuration)})\n` +
        `${ch.excerpt}${hintBlock}`
    ));
}

const batchSize = 32;
function beatTexts(beats) {
    return beats.map(b => `${b.speaker}: ${b.text}`);
}

// Start only complete batches. Rebatching can change padding and quantized
// embeddings, so keep batch boundaries identical to a single full run.
export function startChapterEmbeddings(turns, onLog, speakerMap) {
    const beats = [];
    let sent = 0;
    function completeBatches(partial, unchanged = 0) {
        // Beat splitting is local to a turn. Keep even the unsent fraction
        // of a batch, replacing only beats from the recomputed suffix.
        while (beats.length && beats.at(-1).turn >= unchanged) beats.pop();
        for (const beat of buildBeats(partial.slice(unchanged, -1), speakerMap)) {
            beat.turn += unchanged;
            beats.push(beat);
        }
        return beatTexts(beats.slice(sent, beats.length - beats.length % batchSize));
    }
    const texts = completeBatches(turns);
    if (!texts.length) return null;
    const worker = new Worker(new URL("./embed_worker.js", import.meta.url), { type: "module" });
    let failed = false;
    const cancel = () => { failed = true; worker.terminate(); };
    worker.onerror = cancel;
    worker.onmessage = ({ data }) => {
        if (data.type === "error") cancel();
        if (data.type === "log") onLog?.(data.msg);
    };
    worker.postMessage({ texts, batchSize, early: true });
    onLog?.(`Starting chapter embeddings for ${texts.length} beats during transcription.`);
    sent = texts.length;
    function update(partial, unchanged) {
        if (failed) return;
        const append = completeBatches(partial, unchanged);
        if (!append.length) return;
        // Earlier turns may have changed. The worker validates the entire
        // submitted prefix against the final transcript before accepting it.
        worker.postMessage({ append });
        sent += append.length;
        onLog?.(`Queued chapter embeddings through beat ${sent}.`);
    }
    return { update, cancel, take: () => failed ? null : worker };
}

export async function embedBeats(texts, modelId, onProgress, onLog, browser = globalThis.navigator) {
    // Keep the exact Q8 batches. Changing their padding can change the
    // quantization scale and move chapter boundaries.
    const parallel = texts.length >= 3 * batchSize && canOverlapSpeech(browser);
    const workers = [];
    const stop = () => {
        for (const worker of workers) worker.terminate();
        workers.length = 0;
    };
    const start = performance.now();
    let loaded;
    async function run(width) {
        const batches = Math.ceil(texts.length / batchSize);
        const offset = i => Math.ceil(i * batches / width) * batchSize;
        const progress = Array(width).fill(0);
        let ready;
        const cached = new Promise(resolve => { ready = resolve; });
        const parts = await Promise.all(progress.map(async (_, i) => {
            // Only one worker may fetch an uncached model. The others
            // initialize from the browser cache during the first batch.
            if (i) await cached;
            const part = texts.slice(offset(i), offset(i + 1));
            return new Promise((resolve, reject) => {
                const worker = new Worker(new URL("./embed_worker.js", import.meta.url), { type: "module" });
                workers.push(worker);
                worker.onerror = e => reject(new Error(e.message || "Embed worker error"));
                worker.onmessage = ({ data }) => {
                    if (data.type === "ready") {
                        loaded ??= performance.now();
                        ready();
                    } else if (data.type === "progress") {
                        if (data.done) {
                            progress[i] = data.done;
                            const n = progress.reduce((a, b) => a + b, 0);
                            onProgress?.(`Embedding beats ${n}/${texts.length}...`, 0.4 + 0.55 * n / texts.length);
                        } else if (!i) onProgress?.(data.msg, data.frac);
                    } else if (data.type === "log") onLog?.(data.msg);
                    else if (data.type === "error") reject(new Error(data.error));
                    else if (data.type === "done") resolve(data);
                };
                worker.postMessage({ texts: part, modelId, batchSize: batchSize, threads: width > 1 ? 2 : undefined });
            });
        }));
        const { dim } = parts[0];
        const embeddings = width === 1 ? parts[0].embeddings : new Float32Array(texts.length * dim);
        if (width > 1) parts.forEach((p, i) => embeddings.set(p.embeddings, offset(i) * dim));
        return { embeddings, dim, workers: width, loadMs: loaded - start, runMs: performance.now() - loaded };
    }
    try {
        if (parallel) {
            try { return await run(3); }
            catch (e) {
                stop();
                if (loaded == null) throw e;
                onLog?.(`Parallel embedding failed (${e.message}). Retrying with one worker.`);
            }
        }
        return await run(1);
    } finally {
        stop();
    }
}

export function embedBeatsInBrowser({
    turns,
    speakerMap = null,
    modelId = "Xenova/bge-small-en-v1.5",
    early,
    onProgress,
    onLog,
}) {
    const beats = buildBeats(turns, speakerMap, 45);
    if (!beats.length) {
        early?.cancel();
        return Promise.resolve({
            beats,
            embeddings: new Float32Array(0),
            dim: 384,
            embedLoadMs: 0,
            embedRunMs: 0,
            reusedBeats: 0,
        });
    }

    const texts = beatTexts(beats);
    const started = early?.take();
    if (!started) {
        return embedBeats(texts, modelId, onProgress, onLog).then(msg => ({
            beats, embeddings: msg.embeddings, dim: msg.dim, embedWorkers: msg.workers,
            embedLoadMs: msg.loadMs, embedRunMs: msg.runMs, reusedBeats: 0,
        }));
    }

    return new Promise((resolve, reject) => {
        const worker = started;
        const cleanup = () => {
            try { worker.terminate(); } catch {}
        };
        worker.onmessage = (ev) => {
            const msg = ev.data;
            if (msg.type === "progress") onProgress?.(msg.msg, msg.frac);
            else if (msg.type === "log") onLog?.(msg.msg);
            else if (msg.type === "done") {
                cleanup();
                resolve({
                    beats,
                    embeddings: msg.embeddings,
                    dim: msg.dim,
                    embedLoadMs: msg.loadMs,
                    embedRunMs: msg.runMs,
                    reusedBeats: msg.reusedBeats || 0,
                });
            } else if (msg.type === "error") {
                cleanup();
                reject(new Error(msg.error));
            }
        };
        worker.onerror = (err) => {
            cleanup();
            reject(new Error(err.message || "Embed worker error"));
        };
        worker.postMessage({ texts, modelId, batchSize });
    }).catch(error => {
        onLog?.("Retrying chapter embeddings with the complete transcript.");
        return embedBeatsInBrowser({ turns, speakerMap, modelId, onProgress, onLog });
    });
}

export function segmentChaptersFromBeats({
    beats,
    embeddings,
    dim,
    totalDuration,
    embedLoadMs = 0,
    embedRunMs = 0,
    reusedBeats = 0,
    embedWorkers = 1,
}) {
    if (beats.length < 6) {
        return {
            chapters: [
                {
                    id: 0,
                    startTime: 0,
                    endTime: Math.round(totalDuration * 100) / 100,
                    timestamp: "0:00:00",
                    title: "Full Episode",
                    summary: "",
                    excerpt: spanExcerpt(beats),
                },
            ],
            chosenLam: 0,
            varEp: 0,
            beatCount: beats.length,
            embedLoadMs,
            embedRunMs,
            reusedBeats, embedWorkers,
            dpMs: 0,
        };
    }

    const tDp0 = performance.now();
    const { cuts, chosenLam, varEp } = adaptiveDpSegment(
        embeddings,
        dim,
        beats,
        totalDuration,
    );
    const dpMs = performance.now() - tDp0;
    const starts = [0, ...cuts];
    const chapters = starts.map((a, idx) => {
        const b = idx + 1 < starts.length ? starts[idx + 1] : beats.length;
        const startTime = a > 0 ? Math.round(beats[a].start * 100) / 100 : 0;
        const endTime = b < beats.length
            ? Math.round(beats[b].start * 100) / 100
            : Math.round(totalDuration * 100) / 100;
        return {
            id: idx,
            startTime,
            endTime,
            timestamp: fmtTime(startTime),
            title: `Chapter ${idx + 1}`,
            summary: "",
            excerpt: spanExcerpt(beats.slice(a, b)),
        };
    });
    return {
        chapters,
        chosenLam: Math.round(chosenLam * 1000) / 1000,
        varEp: Math.round(varEp * 10000) / 10000,
        beatCount: beats.length,
        embedLoadMs,
        embedRunMs,
        reusedBeats, embedWorkers,
        dpMs,
    };
}

export async function segmentChaptersInBrowser({
    turns,
    totalDuration,
    speakerMap = null,
    modelId = "Xenova/bge-small-en-v1.5",
    early,
    onProgress,
    onLog,
}) {
    const beats = buildBeats(turns, speakerMap, 45);
    if (beats.length < 6) {
        early?.cancel();
        return segmentChaptersFromBeats({ beats, embeddings: new Float32Array(0), dim: 384, totalDuration });
    }
    const embedded = await embedBeatsInBrowser({ turns, speakerMap, modelId, early, onProgress, onLog });
    return segmentChaptersFromBeats({ ...embedded, totalDuration });
}
