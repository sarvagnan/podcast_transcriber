import { winsBenchmark } from "./kernel_benchmark.js";
import { desktopWithoutHints } from "./desktop.js";
import { q4Plan } from "./q4.js";

const CACHE = "podcast-transcriber:q4";

export function fasterKernel(pairs, candidate) {
    return winsBenchmark(pairs) ? candidate : "ort";
}

export async function selectQ4(adapter, onProjection) {
    const plan = q4Plan(adapter);
    if (!plan) return { kernel: "ort", status: "unsupported" };
    // Firefox may take more than a second to compile and time both
    // kernels. This deadline only bounds the background worker. Episode
    // selection and inference never wait for it.
    const portable = plan.kernel === "unrolled-q4" && desktopWithoutHints(globalThis.navigator);
    const timeoutMs = portable ? 4000 : 1000;
    const { key } = plan;
    const persist = !!(adapter.info.architecture || adapter.info.device || adapter.info.description);
    if (persist) {
        try {
            const saved = JSON.parse(localStorage.getItem(CACHE));
            if (saved?.key === key && ["ort", plan.kernel].includes(saved.kernel))
                return { key, kernel: saved.kernel, status: "cached", ...(plan.attention && { attention: saved.attention === true }) };
        } catch { /* Storage may be unavailable or the entry corrupt. */ }
    }

    const start = performance.now();
    return new Promise(resolve => {
        let worker, verifiedPairs, settled = false;
        const timeout = setTimeout(() => finish("timeout"), timeoutMs);
        function finish(status, pairs, attentionPairs) {
            if (settled) return;
            settled = true;
            clearTimeout(timeout);
            worker?.terminate();
            const ms = performance.now() - start;
            if (ms >= timeoutMs) status = "timeout";
            if (status !== "measured") {
                // Only use a Q4 result received before the deadline. A partial
                // run must not cache an untested attention decision.
                const kernel = verifiedPairs ? fasterKernel(verifiedPairs, plan.kernel) : "ort";
                resolve({ key, kernel, status, ms });
                return;
            }
            const kernel = fasterKernel(pairs, plan.kernel);
            const decision = { key, kernel };
            if (plan.attention)
                decision.attention = !!attentionPairs && winsBenchmark(attentionPairs);
            if (persist && (!plan.attention || attentionPairs)) {
                try { localStorage.setItem(CACHE, JSON.stringify(decision)); }
                catch { /* Use the measured result for this page only. */ }
            }
            resolve({ ...decision, status, ms, pairs, attentionPairs });
        }
        try {
            worker = new Worker(new URL("./q4_worker.js", import.meta.url), { type: "module" });
            worker.onmessage = ({ data }) => {
                if (settled) return;
                if (data.pending) {
                    if (data.status === "measured" && performance.now() - start < timeoutMs) {
                        verifiedPairs = data.pairs;
                        if (portable) onProjection?.({ key, kernel: fasterKernel(verifiedPairs, plan.kernel) });
                    }
                    return;
                }
                finish(data.status, data.pairs, data.attentionPairs);
            };
            worker.onerror = worker.onmessageerror = () => finish("unavailable");
            worker.postMessage(key);
        } catch {
            finish("unavailable");
        }
    });
}
