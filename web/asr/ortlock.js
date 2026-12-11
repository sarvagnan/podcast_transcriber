// One model call at a time. The speech model and the voice model are separate ONNX Runtime sessions on the same
// WebGPU device; letting their run() calls overlap (live mode labels speakers while it transcribes) can stall
// both, so every model call goes through this queue.
let tail = Promise.resolve();
export function exclusive(fn) {
    const run = tail.then(fn, fn);
    tail = run.catch(() => { });
    return run;
}
//# sourceMappingURL=ortlock.js.map