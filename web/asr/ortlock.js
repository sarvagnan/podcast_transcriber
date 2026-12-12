// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// Serialize ONNX calls that share one runtime and WebGPU device. The speaker
// worker has an independent runtime and queue, so it can run alongside ASR.
let tail = Promise.resolve();
export function exclusive(fn) {
    const run = tail.then(fn, fn);
    tail = run.catch(() => { });
    return run;
}
