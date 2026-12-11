// Browser-side Stage 1 Speaker Identification wrapper spawning a dedicated Web Worker
// so the LLM gets a clean WASM/WebGPU heap and releases 100% of memory upon terminate().

import { buildSpeakerPrompt, formatContextBlock } from "./rss.js";

export function runLlmTasksInBrowser({
    turns,
    context,
    doSpeakerId = true,
    chapterPrompts = [],
    adPrompts = [],
    modelId = "webllm:Qwen3-1.7B-q4f16_1-MLC",
    dtype = "q4f16",
    onProgress,
    onChapterProgress,
    onAdProgress,
    onLog,
}) {
    const contextBlock = formatContextBlock(context);
    const userPrompt = doSpeakerId ? buildSpeakerPrompt(contextBlock, turns) : "";
    const speakerIds = doSpeakerId
        ? [...new Set(turns.map((t) => Number(t.speaker)))].sort((a, b) => a - b)
        : [];

    return new Promise((resolve, reject) => {
        const worker = new Worker(new URL("./llm_worker.js", import.meta.url), { type: "module" });
        const cleanup = () => {
            try { worker.terminate(); } catch {}
        };
        worker.onmessage = (ev) => {
            const msg = ev.data;
            if (msg.type === "progress") onProgress?.(msg.msg, msg.frac);
            else if (msg.type === "chapter_progress") onChapterProgress?.(msg.msg, msg.frac);
            else if (msg.type === "ad_progress") onAdProgress?.(msg.msg, msg.frac);
            else if (msg.type === "log") onLog?.(msg.msg);
            else if (msg.type === "done") {
                cleanup();
                resolve(msg.result);
            } else if (msg.type === "error") {
                cleanup();
                reject(new Error(msg.error));
            }
        };
        worker.onerror = (err) => {
            cleanup();
            reject(new Error(err.message || "LLM worker error"));
        };
        worker.postMessage({ userPrompt, speakerIds, chapterPrompts, adPrompts, modelId, dtype });
    });
}

export function identifySpeakersInBrowser(opts) {
    return runLlmTasksInBrowser({ ...opts, doSpeakerId: true, chapterPrompts: [] });
}
