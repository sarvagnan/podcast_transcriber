// Prepare at most one chunk ahead. Never wait for the worker on the
// transcription path. A late result or a worker failure falls back to logMel.
export function prefetchFeatures(mel) {
    let worker, pending, ready;
    function stop() {
        worker?.terminate();
        worker = pending = ready = undefined;
    }
    try {
        worker = new Worker(new URL("./features_worker.js", import.meta.url), { type: "module" });
        worker.onmessage = ({ data }) => { ready = data; };
        worker.onerror = worker.onmessageerror = stop;
        worker.postMessage({ mel });
    } catch {
        stop();
    }
    return {
        advance(audio, next) {
            if (!worker) return;
            // A slow worker startup can miss the first deadline. Keep just
            // that job in flight and discard its stale result on a later call.
            if (pending && !ready) return;
            const result = pending === audio ? ready : undefined;
            pending = next;
            ready = undefined;
            if (next) {
                try {
                    // Chunks are views into the entire recording. Only transfer
                    // a private copy of the next chunk, leaving the PCM intact.
                    const copy = next.slice();
                    worker.postMessage({ audio: copy }, [copy.buffer]);
                } catch {
                    stop();
                }
            }
            return result;
        },
        stop,
    };
}
