// Exercise the real module graph, including an unavailable processing core.
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PW || "playwright");

(async () => {
    const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname === "/");
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage();
        page.setDefaultTimeout(6000);
        const errors = [], requests = [];
        page.on("pageerror", error => errors.push(error.message));
        const wav = Buffer.alloc(8044, 128);
        wav.write("RIFF");
        wav.write("WAVEfmt ", 8);
        wav.write("data", 36);
        for (const [i, n] of [[4, 8036], [16, 16], [24, 8000], [28, 8000], [40, 8000]]) wav.writeUInt32LE(n, i);
        for (const [i, n] of [[20, 1], [22, 1], [32, 1], [34, 8]]) wav.writeUInt16LE(n, i);

        await page.route("**/*", route => {
            const request = route.request(), url = new URL(request.url());
            if (url.origin !== base.origin) return route.abort();
            const path = url.pathname;
            if (path === "/api/samples") return route.fulfill({ json: [] });
            if (path === "/api/native") {
                if (request.method() === "POST") {
                    requests.push("native");
                    return route.fulfill({ json: { state: "cancelled" } });
                }
                return route.fulfill({ json: { enabled: true, catalog: {
                    speech: [{ id: "cohere", label: "Cohere", backend: "cohere-metal" }],
                    precision: ["q8"], diarization: ["cpu"], adapters: [],
                } } });
            }
            if (path === "/api/rss") {
                requests.push("rss");
                return route.fulfill({ contentType: "application/xml", body:
                    '<rss><channel><title>Demo</title><item><title>Today</title>' +
                    '<enclosure type="audio/wav" url="https://example.com/today.wav"/></item></channel></rss>' });
            }
            if (path === "/api/audio") {
                requests.push("audio");
                return route.fulfill({ body: wav, contentType: "audio/wav" });
            }
            if (path === "/podcast_core.wasm") {
                requests.push("wasm");
                return route.abort();
            }
            return route.continue();
        });
        await page.goto(base.href);
        await page.selectOption("#processor", "browser");
        await page.fill("#rss-url", "https://example.com/feed");
        await page.press("#rss-url", "Enter");
        await page.locator("#episode-list button:enabled").waitFor();
        assert.deepEqual(requests, ["rss"]);
        await page.click("#episode-list button");
        await page.locator("#player .notice").filter({ hasText: /reload the page/i }).waitFor();
        assert.deepEqual(requests, ["rss", "audio", "wasm"]);
        await page.click('[data-id="tools"]');
        await page.press("#rss-url", "Enter");
        await page.locator("#episode-list button:enabled").waitFor();

        // The failed browser import should not disable local recording or native processing.
        await page.selectOption("#processor", "native");
        await page.setInputFiles("#audio-file", { name: "local.wav", mimeType: "audio/wav", buffer: wav });
        assert.match(await page.textContent("#audio-label"), /local.wav/);
        await page.click("#run-btn");
        await page.getByText("Native processing cancelled.").waitFor();
        assert.deepEqual(requests, ["rss", "audio", "wasm", "rss", "native"]);
        assert.deepEqual(errors, []);
        console.log("Feed selection, failed core download and native local file startup passed");
    } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
