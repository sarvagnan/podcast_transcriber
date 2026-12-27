// From the repo root, run one engine at a time against a pre-streaming Git ref.
// node tests/ad-classifier-playwright.cjs webkit 9a9a071 [f202337]
// Set PW to the Playwright module and PW_EXECUTABLE to override its browser path.
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const { readFileSync } = require("node:fs");
const { createServer } = require("node:http");
const pw = require(process.env.PW || "playwright");
const [engine, base, interim] = process.argv.slice(2);
assert.ok(["chromium", "firefox", "webkit"].includes(engine) && base);
const mount = "/apps/podcast_transcriber/";
const types = { js: "text/javascript", wasm: "application/wasm", json: "application/json" };
const files = ["ad_classifier.js", "core_wasm.js", "podcast_core.wasm", "ad_classifier_weights.json"];
const assets = ref => Object.fromEntries(files.map(file => [file, ref
    ? execFileSync("git", ["show", "--end-of-options", ref + ":web/" + file], { maxBuffer: 4 * 1024 * 1024 })
    : readFileSync("web/" + file)]));
const builds = { base: assets(base), current: assets() };
if (interim) builds.preview = assets(interim);
const headers = Object.fromEntries(readFileSync("web/_headers", "utf8").split("\n\n")[0]
    .split("\n").slice(1).map(line => line.trim().split(": ")));

async function measure({ interrupt, duration }) {
    const { core } = await import("./core_wasm.js");
    const { initAdClassifier, classifyAdsFromBeats } = await import("./ad_classifier.js");
    await initAdClassifier();
    const n = duration / 15;
    const beats = Array.from({ length: n }, (_, i) => ({
        start: i * 15, end: i * 15 + 14.85, speakerId: i % 3,
        text: i < 2 ? "Brought to you by Acme. Use promo code SAVE20 for 20 percent off." : "Now back to our discussion.",
    }));
    const embeddings = new Float32Array(n * 384);
    for (let i = 0; i < n; i++) embeddings[i * 384 + (i < 2 ? 0 : 1)] = 1;
    const shared = crossOriginIsolated && typeof SharedArrayBuffer !== "undefined";
    const Storage = shared ? SharedArrayBuffer : ArrayBuffer;
    const pcm16k = new Float32Array(new Storage(duration * 16000 * Float32Array.BYTES_PER_ELEMENT + 16), 16);
    for (let i = 0; i < pcm16k.length; i++) pcm16k[i] = ((i % 137) - 66) / (i < 480000 ? 127 : 703);
    pcm16k[64000] = NaN;
    const input = { beats, embeddings, duration, pcm16k };
    const before = core.memory.buffer.byteLength;
    const start = performance.now();
    const result = await classifyAdsFromBeats(input);
    const ms = performance.now() - start;
    if (result.allProbs.length !== n || result.daiProbs.length !== n) throw Error("Empty result");
    // Compare the exact bits of both heads alongside the spans and ads.
    function bits(r) {
        return { ...r, allProbs: [...new Uint32Array(r.allProbs.buffer)], daiProbs: [...new Uint32Array(r.daiProbs.buffer)] };
    }
    if (interrupt) {
        const broken = { length: pcm16k.length, get 64000() { throw Error("interrupted"); } };
        try {
            await classifyAdsFromBeats({ ...input, pcm16k: broken });
            throw Error("Expected an interrupted read");
        } catch (err) {
            if (err.message !== "interrupted") throw err;
        }
        const retry = await classifyAdsFromBeats(input);
        if (JSON.stringify(bits(result)) !== JSON.stringify(bits(retry))) throw Error("Failed recovery");
    }
    return { before, after: core.memory.buffer.byteLength, ms, shared, result: bits(result) };
}

(async () => {
    // Exercise the real mount and Worker with a local ASSETS binding. Each
    // fresh browser context sees the selected loader and binary combination.
    const { default: worker } = await import("../worker/index.js");
    let js, wasm;
    const ASSETS = {
        fetch(req) {
            const file = new URL(req.url).pathname.slice(1);
            if (!file) return new Response("<!doctype html>", { headers: { ...headers, "Content-Type": "text/html" } });
            if (!files.includes(file)) return new Response(null, { status: 404 });
            return new Response(builds[file.endsWith(".wasm") ? wasm : js][file], {
                headers: { ...headers, "Content-Type": types[file.split(".").pop()] },
            });
        },
    };
    const server = createServer(async (req, res) => {
        const url = new URL(req.url, "http://127.0.0.1:" + server.address().port);
        if (!url.pathname.startsWith(mount) || !["", ...files].includes(url.pathname.slice(mount.length))) {
            res.writeHead(404).end();
            return;
        }
        const reply = await worker.fetch(new Request(url), { ASSETS });
        res.writeHead(reply.status, Object.fromEntries(reply.headers)).end(Buffer.from(await reply.arrayBuffer()));
    });
    await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
    let browser;
    try {
        browser = await pw[engine].launch({ headless: true, executablePath: process.env.PW_EXECUTABLE, timeout: 120000 });
        console.log(engine, browser.version());
        let original;
        const cases = [["base", "base"], ["current", "current"], ["base", "current"], ["current", "base"]];
        if (interim) cases.push(["preview", "current"], ["current", "preview"]);
        for ([js, wasm] of cases) {
            const page = await browser.newPage();
            try {
                await page.goto("http://127.0.0.1:" + server.address().port + mount, { timeout: 120000 });
                const interrupt = js === "current" && wasm === "current";
                const { result, ...stats } = await page.evaluate(measure, { interrupt, duration: 600 });
                if (!original) {
                    assert.ok(result.ads.length && result.daiSpans.length, "Fixture should exercise ads and DAI spans");
                    original = result;
                } else {
                    assert.deepEqual(result, original);
                }
                if (interrupt) assert.ok(stats.after < 4 * 1024 * 1024);
                console.log(js, wasm, stats, "ads", result.ads.length, "spans", result.daiSpans.length);
            } finally { await page.context().close(); }
        }
    } finally {
        await browser?.close();
        server.close();
    }
})().catch(err => { console.error(err); process.exitCode = 1; });
