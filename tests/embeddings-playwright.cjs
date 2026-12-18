// Run the real chapter worker with a deterministic, batch-sensitive extractor.
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PW || "playwright");

(async () => {
    const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname.endsWith("/"));
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage();
        await page.route("**/*", route => {
            const url = route.request().url();
            if (!url.startsWith(base.href)) return route.abort();
            if (url === base.href + "runtimes.js") return route.fulfill({
                contentType: "text/javascript",
                body: `export async function loadTransformers() {
                    return { pipeline: async () => async batch => {
                        if (batch.some(text => text.includes("fail batch"))) throw Error("Extractor failed");
                        const sum = batch.reduce((n, text) => n + text.length, 0);
                        return { dims: [batch.length, 2], data: Float32Array.from(batch.flatMap(t => [sum, t.length])) };
                    } };
                }`,
            });
            return route.continue();
        });
        await page.goto(base.href);
        const results = await page.evaluate(async () => {
            const { startChapterEmbeddings, segmentChaptersInBrowser } = await import("./chapters.js");
            const turns = Array.from({ length: 92 }, (_, i) => ({
                speaker: i % 2, text: "Topic " + i, start: i * 12, end: i * 12 + 10,
            }));
            const results = [];
            const options = { turns, totalDuration: 1104 };
            const baseline = await segmentChaptersInBrowser(options);
            for (const changed of [null, 41, 0, "cancel", "failure", "short"]) {
                const initial = structuredClone(turns.slice(0, 75));
                if (typeof changed === "number") initial[changed].text += " unfinished";
                if (changed === "failure") initial[41].text = "fail batch";
                const early = startChapterEmbeddings(initial.slice(0, 33));
                early.update(initial.slice(0, 64)); // Last turn is still open.
                if (changed !== "short") {
                    early.update(initial);
                    early.update(initial);
                }
                if (changed === "cancel") early.cancel();
                const result = await segmentChaptersInBrowser({ ...options, early });
                results.push([result.reusedBeats, result.varEp === baseline.varEp &&
                    JSON.stringify(result.chapters) === JSON.stringify(baseline.chapters)]);
            }
            return results;
        });
        assert.deepEqual(results, [[64, true], [32, true], [0, true], [0, true], [0, true], [32, true]]);
        console.log("Chapter batch reuse and invalidation passed on " + base.pathname);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
