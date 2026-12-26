// Default to a deterministic, batch-sensitive extractor. Set BGE_Q8_DIR to a
// local Xenova/bge-small-en-v1.5 snapshot to also exercise real CPU inference.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require(process.env.PW || "playwright");

(async () => {
    const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname.endsWith("/"));
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage();
        let real = false;
        await page.route("**/*", route => {
            const url = route.request().url();
            const asset = /^https:\/\/huggingface\.co\/Xenova\/bge-small-en-v1\.5\/resolve\/main\/(config\.json|tokenizer\.json|tokenizer_config\.json|onnx\/model_quantized\.onnx)$/.exec(url);
            if (real && asset) return route.fulfill({
                path: path.join(process.env.BGE_Q8_DIR, asset[1]),
                headers: { "Access-Control-Allow-Origin": base.origin },
            });
            if (!url.startsWith(base.href)) return route.abort();
            if (!real && url === base.href + "runtimes.js") return route.fulfill({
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
        if (process.env.BGE_Q8_DIR) {
            real = true;
            const counts = await page.evaluate(checkScoreCorrections);
            assert.deepEqual(counts, [64, 32, 0]);
            console.log("Q8 worker matched fresh embeddings and chapters after score corrections.");
        }
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });

async function checkScoreCorrections() {
    const { combineTranscript, prefixTranscript } = await import("./combine.js");
    const { startChapterEmbeddings, embedBeatsInBrowser, segmentChaptersFromBeats } = await import("./chapters.js");
    const segments = Array.from({ length: 71 }, (_, i) => ({
        end: i + 1,
        words: [{ start: i, end: i + 0.9, text: (i < 36 ? "Mars observations " : "Playoff scores ") + i + "." }],
    }));
    const counts = [];
    for (const change of [-1, 40, 1]) {
        const frames = segments.length * 100, probs = new Float32Array(frames * 8);
        const scores = { frames, probs, scoreStream: "same", unresolved: [] };
        for (let i = 0; i < frames; i++) probs[i * 8 + Math.floor(i / 100) % 2] = 0.95;
        const join = prefixTranscript();
        const early = startChapterEmbeddings(join(segments.slice(0, 34), scores).turns);
        const next = join(segments.slice(0, 66), scores);
        early.update(next.turns, next.unchanged);
        if (change >= 0) {
            probs.fill(0, change * 800, (change + 1) * 800);
            for (let i = change * 100; i < (change + 1) * 100; i++) probs[i * 8 + 2] = 0.95;
        }
        const last = join(segments, scores);
        const { turns } = combineTranscript(segments.flatMap(s => s.words), scores);
        if (JSON.stringify(last.turns) !== JSON.stringify(turns)) throw Error("Stale speaker assignment");
        early.update(last.turns, last.unchanged);
        const reused = await embedBeatsInBrowser({ turns, early });
        const fresh = await embedBeatsInBrowser({ turns });
        const chapters = r => segmentChaptersFromBeats({ ...r, totalDuration: segments.length }).chapters;
        const a = new Uint32Array(reused.embeddings.buffer), b = new Uint32Array(fresh.embeddings.buffer);
        if (a.length !== segments.length * 384 || a.length !== b.length || a.some((v, i) => v !== b[i]) ||
            !reused.embeddings.every(Number.isFinite) || !reused.embeddings.some(v => v !== 0) ||
            JSON.stringify(chapters(reused)) !== JSON.stringify(chapters(fresh))) throw Error("Q8 output mismatch");
        counts.push(reused.reusedBeats);
    }
    return counts;
}
