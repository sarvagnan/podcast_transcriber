// A separate ONNX runtime and WebGPU device keep speaker inference independent
// of the transcription sessions and their per-runtime execution queue.
import { runDiarization } from "./diarize.js";

// Each worker handles one recording. Remember an early release even if the
// model is still loading or a download is retried.
let releaseGpu;
self.onmessage = async ({ data }) => {
    if (data.transcriptReady) {
        releaseGpu?.();
        return;
    }
    const { pcm, dir, backend, deferGpu, optimizeStep } = data;
    const gpuReady = deferGpu ? new Promise(resolve => { releaseGpu = resolve; }) : null;
    try {
        const run = tuneKernels => runDiarization(pcm, {
            dir, backend, gpuReady, optimizeStep, tuneKernels, sharedRotations: true,
            streamScores: data.streamScores,
        }, (label, progress, scores) => {
            self.postMessage({ label, progress, scores });
        });
        // A cold start fetches both sets of weights at once. Retry a dropped
        // transfer here while speech recognition is still in progress.
        const result = await run(!deferGpu && data.autoDiarKernels !== false).catch(error => {
            if (!/network error|failed to fetch|couldn.t reach/i.test(error.message)) throw error;
            return run(false);
        });
        const buffer = result.diarRes.probs.buffer;
        self.postMessage({ result }, buffer instanceof ArrayBuffer ? [buffer] : []);
    } catch (error) {
        self.postMessage({ error: error.message || String(error) });
    }
};
