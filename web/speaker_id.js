// Browser-side Stage 1 Speaker Identification wrapper spawning a dedicated Web Worker
// so the LLM gets a clean WASM/WebGPU heap and releases 100% of memory upon terminate().

import { speakerEvidence } from "./speaker_evidence.js";
import { compactSpeakerPrompt } from "./speaker_prompts.js";
import { speakerCandidates, resolveSpeakers } from "./speaker_names.js";
import { buildSpeakerPrompt, formatContextBlock } from "./rss.js";

function speakerInputs(turns, context, doSpeakerId, modelId, chapters = []) {
    const candidates = doSpeakerId ? speakerCandidates(context) : [];
    let contextBlock = formatContextBlock(context);
    if (candidates.length) {
        contextBlock += "\n\n## RSS speaker candidates (use exact spelling)\n" + JSON.stringify(candidates);
    }
    const evidence = doSpeakerId ? speakerEvidence(turns, candidates) : null;
    const userPrompt = doSpeakerId ? buildSpeakerPrompt(contextBlock, turns, evidence) : "";
    const alternatives = doSpeakerId && modelId.startsWith("webllm:")
        ? [false, true].map(short => compactSpeakerPrompt(context, candidates, turns, short, evidence, chapters)) : [];
    const speakerIds = doSpeakerId
        ? [...new Set(turns.map((t) => Number(t.speaker)).filter(id => id >= 0))].sort((a, b) => a - b)
        : [];

    return { userPrompt, alternatives, speakerIds, candidates };
}

export function runLlmTasksInBrowser({
    turns,
    context,
    publishedChapters = [],
    doSpeakerId = true,
    chapterPrompts = [],
    finalInputs,
    signal,
    adPrompts = [],
    modelId = "webllm:Qwen3-1.7B-q4f16_1-MLC",
    dtype = "q4f16",
    onSpeakers,
    onProgress,
    onChapterProgress,
    onChapterTitle,
    onAdQueue,
    onAdProgress,
    onLog,
}) {
    signal?.throwIfAborted();
    const initial = speakerInputs(turns, context, doSpeakerId, modelId, publishedChapters);
    const { candidates } = initial;
    return new Promise((resolve, reject) => {
        const worker = new Worker(new URL("./llm_worker.js", import.meta.url), { type: "module" });
        const abort = () => { cleanup(); reject(signal.reason); };
        signal?.addEventListener("abort", abort, { once: true });
        let closed = false;
        let resolved;
        function publishSpeakers(result) {
            if (!doSpeakerId || resolved) return;
            const proposals = result.speakers;
            resolved = result.speakerError ? { speakers: proposals } : {
                speakerProposals: proposals,
                speakers: resolveSpeakers(proposals, candidates, turns, context),
            };
            onSpeakers?.({ ...result, ...resolved });
        }
        const cleanup = () => {
            closed = true;
            signal?.removeEventListener("abort", abort);
            try { worker.terminate(); } catch {}
        };
        worker.onmessage = (ev) => {
            if (closed) return;
            const msg = ev.data;
            if (msg.type === "progress") onProgress?.(msg.msg, msg.frac);
            else if (msg.type === "chapter_progress") onChapterProgress?.(msg.msg, msg.frac);
            else if (msg.type === "chapter_title") onChapterTitle?.(msg.index, msg.title);
            else if (msg.type === "ad_progress") onAdProgress?.(msg.msg, msg.frac);
            else if (msg.type === "log") onLog?.(msg.msg);
            else if (msg.type === "speakers") publishSpeakers(msg.result);
            else if (msg.type === "done") {
                cleanup();
                publishSpeakers(msg.result);
                resolve({ ...msg.result, ...resolved });
            } else if (msg.type === "error") {
                cleanup();
                reject(new Error(msg.error));
            }
        };
        worker.onerror = (err) => {
            cleanup();
            reject(new Error(err.message || "LLM worker error"));
        };
        const checkAdsEarly = !!(onAdQueue && finalInputs && modelId.startsWith("webllm:"));
        worker.postMessage({ ...initial, adPrompts, modelId, dtype, early: !!finalInputs, checkAdsEarly });
        if (checkAdsEarly) onAdQueue((earlyAds, chunkAt) => {
            if (!closed) worker.postMessage({ earlyAds, chunkAt });
        });
        if (finalInputs) {
            finalInputs.then(final => {
                turns = final.turns;
                worker.postMessage({ final: {
                    ...speakerInputs(turns, context, doSpeakerId, modelId, publishedChapters),
                    adPrompts: final.adPrompts, recovery: final.recovery,
                } });
            }).catch(err => { cleanup(); reject(err); });
        }
        Promise.resolve(chapterPrompts)
            .then(prompts => worker.postMessage({ chapterPrompts: prompts }))
            .catch(err => { cleanup(); reject(err); });
    });
}

export function identifySpeakersInBrowser(opts) {
    return runLlmTasksInBrowser({ ...opts, doSpeakerId: true, chapterPrompts: [] });
}
