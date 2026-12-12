// A separate ONNX runtime and WebGPU device keep speaker inference independent
// of the transcription sessions and their per-runtime execution queue.
import { runDiarization } from "./diarize.js";

self.onmessage = async ({ data: { pcm, dir, backend } }) => {
    try {
        const run = () => runDiarization(pcm, { dir, backend }, (label, progress) => {
            self.postMessage({ label, progress });
        });
        // A cold start fetches both sets of weights at once. Retry a dropped
        // transfer here while speech recognition is still in progress.
        const result = await run().catch(error => {
            if (!/network error|failed to fetch|couldn.t reach/i.test(error.message)) throw error;
            return run();
        });
        self.postMessage({ result }, [result.diarRes.probs.buffer]);
    } catch (error) {
        self.postMessage({ error: error.message || String(error) });
    }
};
