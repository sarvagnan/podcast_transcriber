// Optional hardware test. With web/serve.py, local Nemotron weights and a 15+ minute sample:
// node tests/diar-window-playwright.cjs <sample-slug> [http://127.0.0.1:8765/]
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PW || "playwright");

(async () => {
    const slug = process.argv[2];
    assert.match(slug, /^[\w-]+$/);
    const base = new URL(process.argv[3] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname.endsWith("/"));
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL || "chrome", args: ["--enable-gpu"] });
    try {
        const page = await browser.newPage();
        await page.route("**/*", route => route.request().url().startsWith(base.href) ? route.continue() : route.abort());
        await page.goto(base.href);
        const result = await page.evaluate(async slug => {
            const adapter = await navigator.gpu?.requestAdapter();
            if (!adapter || adapter.info.isFallbackAdapter !== false || !crossOriginIsolated)
                throw Error("Requires hardware WebGPU and cross-origin isolation");
            const { decodeTo16kMono } = await import("./audio.js");
            const audio = await fetch(`./samples/${slug}/episode.mp3`);
            if (!audio.ok) throw Error("Local sample unavailable");
            const { pcm } = await decodeTo16kMono(await audio.arrayBuffer());
            if (pcm.length < 900 * 16000) throw Error("Use a sample of at least 15 minutes");

            async function run(reference) {
                const deferGpu = !reference;
                const worker = new Worker("./diar_worker.js", { type: "module" });
                let prepared = false, previews = 0, timer;
                try {
                    const result = await new Promise((resolve, reject) => {
                        timer = setTimeout(() => reject(Error("Speaker worker timed out")), 180000);
                        worker.onerror = e => reject(Error(e.message));
                        worker.onmessageerror = () => reject(Error("Unreadable speaker result"));
                        worker.onmessage = ({ data }) => {
                            if (data.error) return reject(Error(data.error));
                            if (data.result) return resolve(data.result);
                            if (data.label.startsWith("Analyzing voices")) prepared = true;
                            if (data.scores) {
                                const { frames, probs } = data.scores;
                                const start = previews * 340 * 8 * 8;
                                previews++;
                                if (!reference || frames !== previews * 340 * 8 || probs.length !== frames * 8 ||
                                    probs.subarray(start).some((p, i) => p !== reference.probs[start + i]))
                                    reject(Error(`Wrong committed scores at step ${previews}`));
                            }
                        };
                        worker.postMessage({ pcm: pcm.subarray(0, 900 * 16000), dir: "./models/nemotron-diar/",
                            backend: "webgpu", deferGpu, streamScores: !deferGpu });
                        if (deferGpu) worker.postMessage({ transcriptReady: true });
                    });
                    if (result.backend !== "webgpu" || prepared !== deferGpu)
                        throw Error("Unexpected speaker backend or embedding schedule");
                    return { ...result.diarRes, previews };
                } finally {
                    clearTimeout(timer);
                    worker.terminate();
                }
            }
            const eager = await run();
            const streamed = await run(eager);
            if (!(streamed.probs.buffer instanceof SharedArrayBuffer) ||
                streamed.frames !== 90000 || streamed.previews !== streamed.profile.stepIntervals.length - 1)
                throw Error("Missing shared speaker previews");
            if (streamed.probs.length !== eager.probs.length || streamed.probs.some((p, i) => p !== eager.probs[i]) ||
                JSON.stringify(streamed.segments) !== JSON.stringify(eager.segments))
                throw Error("Final speaker results differ");
            return { vendor: adapter.info.vendor, architecture: adapter.info.architecture,
                previews: streamed.previews, frames: streamed.frames };
        }, slug);
        console.log("WebGPU speaker windows match transcript-first results", result);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
