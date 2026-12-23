import { errorDetails } from "./error_details.js";
// Dedicated Web Worker for BGE-small beat embeddings (Xenova/bge-small-en-v1.5, ~33 MB q8 ONNX).
// Runs in a fresh worker so calling worker.terminate() releases 100% of WASM/ONNX memory.

import { loadTransformers } from "./runtimes.js";

self.onmessage = async (ev) => {
    const { early, texts: initial, modelId = "Xenova/bge-small-en-v1.5", batchSize = 32 } = ev.data;
    // Queue messages even while the model loads or a batch is in flight.
    // Each inference call runs sequentially on this worker's single extractor.
    const pending = [];
    let wake;
    if (early) self.onmessage = ({ data }) => {
        pending.push(data);
        wake?.();
    };
    try {
        const tLoad0 = performance.now();
        self.postMessage({ type: "progress", msg: `Loading ${modelId} (q8)...`, frac: 0.05 });

        const { pipeline, env } = await loadTransformers();
        if (ev.data.threads) env.backends.onnx.wasm.numThreads = ev.data.threads;

        const fileProgress = new Map();
        const progress_callback = (p) => {
            if (p?.file && typeof p.loaded === "number" && typeof p.total === "number" && p.total > 0) {
                fileProgress.set(p.file, [p.loaded, p.total]);
                let loaded = 0, total = 0;
                for (const [l, t] of fileProgress.values()) { loaded += l; total += t; }
                self.postMessage({
                    type: "progress",
                    msg: `Downloading ${modelId}: ${(loaded / 1e6).toFixed(0)}/${(total / 1e6).toFixed(0)} MB`,
                    frac: 0.05 + 0.35 * (loaded / total),
                });
            }
        };

        const extractor = await pipeline("feature-extraction", modelId, {
            dtype: "q8",
            device: "wasm",
            progress_callback,
        });
        const loadMs = performance.now() - tLoad0;
        self.postMessage({ type: "log", msg: `BGE embedder loaded (${modelId}, q8/wasm) in ${(loadMs / 1000).toFixed(1)}s` });

        self.postMessage({ type: "ready" });
        let runMs = 0;
        async function embed(texts, offset, flat) {
            const start = performance.now();
            for (let i = offset; i < texts.length; i += batchSize) {
                const batch = texts.slice(i, i + batchSize);
                const out = await extractor(batch, { pooling: "cls", normalize: true });
                const dim = out.dims.at(-1);
                flat ??= new Float32Array(texts.length * dim);
                flat.set(out.data, i * dim);
                const done = Math.min(texts.length, i + batchSize);
                self.postMessage({
                    type: "progress",
                    done,
                    msg: `Embedding beats ${done}/${texts.length}...`,
                    frac: 0.4 + 0.55 * (done / texts.length),
                });
            }
            runMs += performance.now() - start;
            return flat;
        }

        let texts = initial, reusedBeats = 0;
        const first = await embed(initial, 0);
        const dim = first.length / initial.length;
        let flat = first;
        if (early) {
            const chunks = [first];
            for (;;) {
                if (!pending.length) await new Promise(resolve => { wake = resolve; });
                const message = pending.shift();
                if (!message.append) {
                    texts = message.texts;
                    break;
                }
                initial.push(...message.append);
                chunks.push(await embed(message.append, 0));
            }
            while (reusedBeats < initial.length && texts[reusedBeats] === initial[reusedBeats]) reusedBeats++;
            reusedBeats -= reusedBeats % batchSize;
            flat = new Float32Array(texts.length * dim);
            let copied = 0;
            for (const chunk of chunks) {
                const count = Math.min(chunk.length, reusedBeats * dim - copied);
                if (!count) break;
                flat.set(chunk.subarray(0, count), copied);
                copied += count;
            }
            await embed(texts, reusedBeats, flat);
        }
        await extractor.dispose?.().catch?.(() => {});
        const resultBuf = flat || new Float32Array(0);
        self.postMessage(
            { type: "done", embeddings: resultBuf, count: texts.length, reusedBeats, dim, loadMs, runMs },
            [resultBuf.buffer],
        );
    } catch (err) {
        self.postMessage({ type: "error", error: errorDetails(err) });
    }
};
