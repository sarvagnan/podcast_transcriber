// Exercise the real module graph, including an unavailable processing core.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require(process.env.PW || "playwright");

(async () => {
    const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname === "/");
    // WebKit needs a disposable disk-backed profile for IndexedDB audio Blobs.
    const browser = process.argv.includes("--webkit") ? await webkit.launchPersistentContext("")
        : process.argv.includes("--firefox") ? await firefox.launch({ firefoxUserPrefs: { "dom.webgpu.enabled": false } })
        : await chromium.launch({ channel: process.env.PW_CHANNEL, args: ["--disable-gpu", "--disable-webgpu"] });
    try {
        const page = await browser.newPage();
        await page.addInitScript(() => { delete Navigator.prototype.gpu; });
        page.setDefaultTimeout(15000);
        const errors = [], requests = [], playback = [];
        page.on("pageerror", error => errors.push(error.message));
        page.on("request", request => {
            const { pathname } = new URL(request.url());
            if (["/player.js", "/details.js", "/exports.js"].includes(pathname)) playback.push(pathname);
        });
        const wav = Buffer.alloc(8044, 128);
        wav.write("RIFF");
        wav.write("WAVEfmt ", 8);
        wav.write("data", 36);
        for (const [i, n] of [[4, 8036], [16, 16], [24, 8000], [28, 8000], [40, 8000]]) wav.writeUInt32LE(n, i);
        for (const [i, n] of [[20, 1], [22, 1], [32, 1], [34, 8]]) wav.writeUInt16LE(n, i);

        const entry = Promise.withResolvers();
        const stalled = Promise.withResolvers();
        let blockCore = true, tools = "normal", startup = true;
        await page.route("**/*", async route => {
            const request = route.request(), url = new URL(request.url());
            if (url.origin !== base.origin) return route.abort();
            const path = url.pathname;
            if (path === "/app.js" && startup) await entry.promise;
            if (path === "/api/samples") return route.fulfill({ json: [{ slug: "local", label: "Local", ready: true }] });
            if (path === "/api/episodes/local") return route.fulfill({ json: {
                native: true, show: "Sample", title: "Local", duration: 1, chapters: [],
                turns: [{ speaker: 0, start: 0, end: 1, text: "Local", words: [{ text: "Local", start: 0, end: 1 }] }],
            } });
            if (path === "/samples/local/episode.mp3") return route.fulfill({ body: wav, contentType: "audio/wav" });
            if (path === "/episode_tools.js" && !url.search) {
                if (tools === "old") return route.fulfill({ contentType: "text/javascript", body: "export const apiVersion = 0;" });
                if (tools === "stall") await stalled.promise;
            }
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
                if (blockCore) return route.abort();
            }
            return route.continue();
        });
        // Act before the entry script is available. Only the last explicit intent should run.
        await page.goto(base.href, { waitUntil: "commit" });
        await page.setInputFiles("#audio-file", { name: "early.wav", mimeType: "audio/wav", buffer: wav });
        await page.fill("#show-search", "Old query");
        await page.press("#show-search", "Enter");
        await page.fill("#rss-url", "https://example.com/feed");
        await page.press("#rss-url", "Enter");
        startup = false;
        entry.resolve();
        await page.locator("#episode-list button:enabled").waitFor();
        assert.match(await page.textContent("#audio-label"), /early.wav/);
        await page.selectOption("#processor", "browser");
        assert.deepEqual(requests, ["rss"]);
        assert.deepEqual(playback, [], "an empty library needs no player or export code");
        await page.click("#episode-list button");
        await page.locator("#player .notice").filter({ hasText: /reload the page/i }).waitFor();
        assert.deepEqual(playback, ["/player.js"]);
        // Audio and the shared core request start together on selection.
        // The failed core must not be requested again when processing begins.
        assert.deepEqual(requests.slice(1).sort(), ["audio", "wasm"]);
        await page.click('[data-id="tools"]');
        await page.press("#rss-url", "Enter");
        await page.locator("#episode-list button:enabled").waitFor();

        // The failed browser import should not disable local recording or native processing.
        await page.selectOption("#processor", "native");
        await page.setInputFiles("#audio-file", { name: "local.wav", mimeType: "audio/wav", buffer: wav });
        assert.match(await page.textContent("#audio-label"), /local.wav/);
        await page.click("#run-btn");
        await page.getByText("Native processing cancelled.").waitFor();
        assert.deepEqual(requests.slice(3), ["rss", "native"]);
        // Retry in the same tab after WASM initially failed. Simulate an old deployment.
        blockCore = false;
        tools = "old";
        await page.locator("#sample-controls summary").click();
        await page.click("#open-saved");
        await page.locator(".notice").filter({ hasText: /tools have changed/ }).waitFor();
        assert.ok(await page.isHidden('[data-id="edit"]'));
        assert.equal(await page.locator(".reader .voice").count(), 1);
        await page.click('[data-id="tools"]');
        await page.click("#open-saved");
        await page.locator('[data-id="edit"]').waitFor();
        assert.equal(requests.filter(r => r === "wasm").length, 2);

        // A failed player import can be retried without reloading the page.
        tools = "normal";
        playback.length = 0;
        await page.route("**/player.js", route => route.abort(), { times: 1 });
        await page.goto(new URL("?episode=local", base).href);
        await page.locator("#input-message").filter({ hasText: /reload the page/i }).waitFor();
        assert.equal(await page.isEnabled("#run-btn"), true);
        await page.evaluate(() => { document.getElementById("sample-controls").open = true; });
        await page.click("#open-saved");
        await page.locator('[data-id="edit"]').waitFor();
        assert.ok(playback.includes("/exports.js"));

        await page.evaluate(async bytes => {
            const { saveEpisode } = await import("./library.js");
            const file = new File([new Uint8Array(bytes)], "saved.wav", { type: "audio/wav" });
            for (const id of ["First", "Second"]) {
                const turns = [{ speaker: 0, start: 0, end: 1, text: id, words: [{ text: id, start: 0, end: 1 }] }];
                await saveEpisode({ id, title: id, duration: 1, processedAt: 1, size: file.size },
                    { combined: { turns }, speakerMap: new Map(), diarResult: { talkTime: { 0: 1 } }, chapters: [], ads: [] },
                    file, id === "First" ? { names: [], texts: [[0, "Corrected"]], chapters: [] } : undefined);
            }
        }, Array.from(wav));
        const replay = title => page.locator(".replay").filter({ hasText: title }).click();
        // A direct link and recent history can request playback concurrently.
        await page.goto(new URL("?episode=local", base).href);
        await page.locator('[data-id="edit"]').waitFor();
        assert.equal(await page.textContent("#player h1"), "Local");
        assert.equal(await page.locator("#player audio").count(), 1);
        assert.equal(await page.locator('[data-id="export"]').count(), 1);
        playback.length = 0;
        const player = Promise.withResolvers();
        await page.route("**/player.js", async route => {
            await player.promise;
            await route.continue();
        }, { times: 1 });
        const preparing = page.waitForRequest("**/player.js");
        await page.goto(base.href, { waitUntil: "commit" });
        await preparing;
        await page.fill("#rss-url", "https://example.com/feed");
        await page.press("#rss-url", "Enter");
        await page.locator("#episode-list button:enabled").waitFor();
        assert.equal(await page.locator(".replay").count(), 0);
        player.resolve();
        await page.locator(".replay").first().waitFor();
        assert.deepEqual(playback, ["/player.js"]);
        blockCore = true;
        await page.context().setOffline(true);
        await replay("First");
        await page.locator(".notice").filter({ hasText: /Audio only/ }).waitFor();
        await page.waitForFunction(() => document.querySelector("audio").currentTime > 0);
        assert.equal(await page.locator(".reader .voice").count(), 0, "do not show a stale original over saved edits");
        await page.context().setOffline(false);
        blockCore = false;

        // Expire a stalled import quickly, then let it resolve after switching recordings.
        await page.click('[data-id="tools"]');
        tools = "stall";
        await page.evaluate(() => {
            const delay = window.setTimeout;
            window.setTimeout = (fn, ms, ...args) => {
                if (ms === 30000) {
                    window.setTimeout = delay;
                    return delay(fn, 500, ...args);
                }
                return delay(fn, ms, ...args);
            };
        });
        await replay("First");
        await page.locator(".notice").filter({ hasText: /reload the page/ }).waitFor();
        await page.click('[data-id="tools"]');
        await replay("Second");
        await page.locator('[data-id="edit"]').waitFor();
        stalled.resolve();
        await page.evaluate(() => import("./episode_tools.js").then(() => {}));
        assert.equal(await page.textContent("#player h1"), "Second");
        assert.match(await page.textContent(".reader"), /Second/);

        // Lose the editor module. Reopening the saved recording
        // must recover the correction, without exposing the original in between.
        tools = "normal";
        await page.route("**/editor.js", route => route.abort(), { times: 1 });
        await page.reload();
        await replay("First");
        await page.locator(".notice").filter({ hasText: /Audio only/ }).waitFor();
        assert.equal(await page.locator(".reader .voice").count(), 0);
        await page.click('[data-id="tools"]');
        await replay("First");
        await page.locator('[data-id="edit"]').waitFor();
        assert.match(await page.textContent(".reader"), /Corrected/);

        // A stalled ASR dependency used to leave the studio locked forever.
        // Isolate module loading from audio codecs and large model downloads.
        const tokenizer = Promise.withResolvers();
        await page.route("**/audio.js", route => route.fulfill({
            contentType: "text/javascript",
            body: "export const decodeTo16kMono = () => ({ pcm: new Float32Array(16000), duration: 1, ms: 0 });",
        }));
        await page.route("**/diar_worker.js", route => route.fulfill({
            contentType: "text/javascript", body: "self.onmessage = () => {};",
        }));
        await page.route("**/models/**", route => route.abort());
        await page.route("**/asr/tokenizer.js", async route => {
            await tokenizer.promise;
            await route.continue();
        });
        await page.click('[data-id="tools"]');
        await page.selectOption("#processor", "browser");
        await page.setInputFiles("#audio-file", { name: "retry.wav", mimeType: "audio/wav", buffer: wav });
        await page.evaluate(() => {
            window.MODEL_CONFIG = { modelsBase: "/models/" };
            document.getElementById("new-episode").open = true;
            document.getElementById("diar-backend").value = "wasm";
            const delay = window.setTimeout;
            window.setTimeout = (fn, ms, ...args) => {
                if (ms === 30000) window.expireImport = fn;
                return delay(fn, ms, ...args);
            };
        });
        const blocked = page.waitForRequest("**/asr/tokenizer.js");
        await page.click("#run-btn");
        await blocked;
        await page.evaluate(() => window.expireImport());
        await page.locator(".notice").filter({ hasText: /reload the page/ }).waitFor();
        await page.click('[data-id="tools"]');
        assert.equal(await page.isEnabled("#run-btn"), true);
        assert.match(await page.textContent("#audio-label"), /retry.wav/);
        tokenizer.resolve();
        await page.evaluate(() => import("./asr/asr.js").then(() => {}));
        // The same file reaches model initialization on retry. Stop at its
        // first tokenizer asset, before persistent storage or model loading.
        await page.route("**/assets/tokenizer.json", route => route.abort());
        const retry = page.waitForRequest("**/assets/tokenizer.json");
        await page.click("#run-btn");
        await retry;
        await page.locator(".notice").filter({ hasText: /Processing stopped/ }).waitFor();
        await page.click('[data-id="tools"]');
        await replay("First");
        await page.locator('[data-id="edit"]').waitFor();
        assert.match(await page.textContent(".reader"), /Corrected/);

        assert.deepEqual(errors, []);
        // Simulate a mixed deployment on a fresh page. WebKit can reuse the
        // previously loaded language module on reload without a request.
        const fresh = await browser.newPage();
        await fresh.route("**/asr/languages.js", route => route.abort());
        await fresh.goto(base.href);
        await fresh.locator("#input-message").filter({ hasText: /could not start the player/i }).waitFor();
        console.log("Early actions, native file, offline replay, stale modules and stalled import recovery passed");
    } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
