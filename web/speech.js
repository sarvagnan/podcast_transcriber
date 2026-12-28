import { speakerStalls, validRecovery } from "./combine.js";

async function runOnPage(...args) {
    const { runDiarization } = await import("./diarize.js");
    return runDiarization(...args);
}

// The transcript can stream to the player immediately. Only assigning speakers
// to the individual words needs the results of both jobs.
export async function runSpeechTasks(pcm, { streamScores, ...options }, transcribe, onProgress, onFallback, runAgain = runOnPage) {
    let worker;
    function stopWorker() {
        worker?.terminate();
        worker = null;
    }
    const speakers = new Promise((resolve, reject) => {
        worker = new Worker(new URL("./diar_worker.js", import.meta.url), { type: "module" });
        worker.onmessage = ({ data }) => {
            if (data.result) resolve(data.result);
            else if (data.error) reject(new Error(data.error));
            else onProgress(data.label, data.progress, data.scores);
        };
        worker.onerror = event => reject(new Error(event.message || "Speaker worker unavailable"));
        worker.onmessageerror = () => reject(new Error("Could not read speaker results"));
        worker.postMessage({ pcm, ...options, streamScores });
    }).catch(error => ({ error })).finally(stopWorker);

    try {
        const words = await transcribe(speakers);
        // The worker can load its models and compute CPU embeddings while Nano
        // runs. Only the WebGPU speaker steps need to wait for this signal.
        if (options.deferGpu) worker?.postMessage({ transcriptReady: true });
        let result = await speakers;
        if (result.error) {
            // Some browsers cannot run WebGPU in workers. Reuse the page's
            // runtime only once transcription has released its resources.
            onFallback(result.error);
            // A worker can also fail when it first executes a fused operator.
            // Retry with the original graph even if loading that operator succeeded.
            result = await runAgain(pcm, { ...options, optimizeStep: false }, onProgress);
        }
        const regions = speakerStalls(words, result.diarRes);
        if (regions.length) {
            // A new session can renumber voices. Only use a complete, healthy pass.
            onProgress("Speaker separation stalled · Retrying…", 0);
            let status = "unresolved";
            try {
                const fresh = await runAgain(pcm, { ...options, backend: "wasm" }, onProgress);
                if (validRecovery(words, result.diarRes, fresh.diarRes, regions)) {
                    result = fresh;
                    status = "recovered";
                }
            } catch (err) {
                console.warn("Speaker retry failed", err);
            }
            result.recovery = { regions, status };
        }
        if (result.diarRes?.probs) {
            result.diarRes.unresolved = result.recovery?.status === "unresolved" ? regions : [];
        }
        return { words, ...result };
    } finally {
        stopWorker();
    }
}
