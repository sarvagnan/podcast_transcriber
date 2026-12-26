// Opt-in smoke test. Requires the local model mounts and a synthetic clip (docs/development.md).
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PW || "playwright");

(async () => {
    const base = new URL(process.argv[2]), clip = process.argv[3];
    assert.ok(["127.0.0.1", "localhost"].includes(base.hostname) && base.pathname.endsWith("/") && clip);
    const browser = await chromium.launch({
        channel: process.env.PW_CHANNEL,
        args: ["--disable-gpu", "--disable-webgpu", "--disable-background-networking", "--mute-audio",
            "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1"],
    });
    try {
        const page = await browser.newPage({ serviceWorkers: "block" });
        const errors = [], cores = [];
        page.on("pageerror", error => errors.push(error.message));
        await page.context().route("**/*", route => {
            const request = route.request(), url = new URL(request.url());
            if (url.origin !== base.origin || !["GET", "HEAD"].includes(request.method())) {
                errors.push("Unexpected request outside local read-only test");
                return route.abort();
            }
            if (url.pathname === "/api/native") return route.fulfill({ json: { enabled: false } });
            if (url.pathname === "/api/samples") return route.fulfill({ json: [] });
            if (url.pathname.endsWith("/podcast_core.wasm")) cores.push(url.href);
            return route.continue();
        });
        await page.addInitScript(() => {
            delete Navigator.prototype.gpu;
            Object.defineProperty(navigator, "hardwareConcurrency", { value: 2 });
            window.MODEL_CONFIG = { modelsBase: "/models/" };
        });
        await page.goto(base.href);
        await page.waitForFunction(() => document.getElementById("feed-form").onsubmit !== null);
        assert.equal(await page.evaluate(() => "gpu" in navigator), false);
        assert.deepEqual(cores, []);
        await page.setInputFiles("#audio-file", clip);
        await page.evaluate(() => {
            for (const id of ["enable-llm", "enable-chapters", "enable-ads"]) document.getElementById(id).checked = false;
            document.getElementById("diar-backend").value = "wasm";
            document.getElementById("speech-language").value = "en";
            document.getElementById("new-episode").open = true;
        });
        await page.click("#run-btn");
        await page.waitForFunction(() => window.__podcastBench?.done || window.__podcastBench?.error, null, { timeout: 180000 });
        const { done, stages, error, totalMs, transcriptPreview } = await page.evaluate(() => window.__podcastBench);
        assert.equal(done, true, error);
        assert.deepEqual(cores, [new URL("podcast_core.wasm", base).href]);
        assert.equal(stages.asr.device, "wasm");
        assert.equal(stages.asr.decoderDevice, "wasm");
        assert.equal(stages.diarize.backend, "wasm");
        assert.ok(stages.diarize.segments > 0);
        assert.equal(Object.keys(stages.diarize.talkTime).length, 1);
        const text = transcriptPreview.map(turn => turn.text).join(" ");
        assert.equal(text.toLowerCase().replace(/[^a-z ]/g, "").trim(),
            "the quick brown fox jumps over the lazy dog this is a test of speech recognition on a local computer");
        await page.reload();
        await page.click(".replay");
        await page.locator('[data-id="edit"]').waitFor();
        assert.match(await page.textContent(".reader"), /quick brown fox/i);
        assert.match(await page.textContent(".reader"), /speech recognition/i);
        assert.deepEqual(errors, []);
        console.log("CPU transcription, speaker separation and saved replay passed", { words: stages.asr.wordCount, totalMs });
    } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
