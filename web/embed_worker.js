// Dedicated Web Worker for BGE-small beat embeddings (Xenova/bge-small-en-v1.5, ~33 MB q8 ONNX).
// Runs in a fresh worker so calling worker.terminate() releases 100% of WASM/ONNX memory.

const TRANSFORMERS_CDN = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

self.onmessage = async (ev) => {
    const { texts = [], modelId = "Xenova/bge-small-en-v1.5", batchSize = 32 } = ev.data;
    try {
        const tLoad0 = performance.now();
        self.postMessage({ type: "progress", msg: `Loading ${modelId} (q8)...`, frac: 0.05 });

        const { pipeline, env } = await import(TRANSFORMERS_CDN);
        env.allowLocalModels = false;
        env.useBrowserCache = true;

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

        const tRun0 = performance.now();
        const n = texts.length;
        let dim = 384;
        let flat = null;

        for (let i = 0; i < n; i += batchSize) {
            const batch = texts.slice(i, i + batchSize);
            const out = await extractor(batch, { pooling: "cls", normalize: true });
            const data = out.data;
            dim = out.dims[out.dims.length - 1] || 384;
            if (!flat) flat = new Float32Array(n * dim);
            flat.set(data, i * dim);
            const done = Math.min(n, i + batchSize);
            self.postMessage({
                type: "progress",
                msg: `Embedding beats ${done}/${n}...`,
                frac: 0.4 + 0.55 * (done / Math.max(1, n)),
            });
        }

        const runMs = performance.now() - tRun0;
        await extractor.dispose?.().catch?.(() => {});
        const resultBuf = flat || new Float32Array(0);
        self.postMessage(
            { type: "done", embeddings: resultBuf, count: n, dim, loadMs, runMs },
            [resultBuf.buffer],
        );
    } catch (err) {
        self.postMessage({ type: "error", error: String(err?.stack || err) });
    }
};
