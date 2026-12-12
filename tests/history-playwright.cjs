// Real IndexedDB, player and feed UI, with speech output and audio fixtures.
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PW || "playwright");

function wav() {
    const data = Buffer.alloc(44 + 20 * 8000, 128);
    data.write("RIFF");
    data.writeUInt32LE(data.length - 8, 4);
    data.write("WAVEfmt ", 8);
    data.writeUInt32LE(16, 16);
    data.writeUInt16LE(1, 20);
    data.writeUInt16LE(1, 22);
    data.writeUInt32LE(8000, 24);
    data.writeUInt32LE(8000, 28);
    data.writeUInt16LE(1, 32);
    data.writeUInt16LE(8, 34);
    data.write("data", 36);
    data.writeUInt32LE(data.length - 44, 40);
    return data;
}

(async () => {
    const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname.endsWith("/"));
    const browser = await chromium.launch();
    try {
        const page = await browser.newPage({ viewport: { width: 390, height: 760 } });
        const errors = [];
        let feeds = 0, downloads = 0;
        page.on("pageerror", error => errors.push(error.message));
        page.setDefaultTimeout(6000);
        await page.route("**/*", route => {
            const url = route.request().url();
            if (!url.startsWith(base.href)) return route.abort();
            const path = url.slice(base.href.length);
            if (path === "api/samples") return route.fulfill({ json: [] });
            if (path === "api/rss") return route.fulfill({ contentType: "application/xml", body:
                `<rss><channel><title>Testing</title><item><guid>stable</guid><title>Saved episode</title>
                <enclosure type="audio/wav" url="https://example.com/${++feeds}.wav"/>
                </item></channel></rss>` });
            if (path === "api/audio") {
                downloads++;
                return route.fulfill({ body: wav(), contentType: "audio/wav" });
            }
            if (path === "artwork.js") return route.fulfill({ contentType: "text/javascript", body:
                'export async function embeddedMetadata(){return {chapters:[{title:"Intro",startTime:0},{title:"Story",startTime:9}]}}' });
            if (path === "speech.js") return route.fulfill({ contentType: "text/javascript", body: `
                export async function runSpeechTasks() {
                    window.runs = (window.runs || 0) + 1;
                    return { words: [{ text:"Hello", start:0, end:1 }, { text:"again.", start:8, end:9 }],
                        diarRes:{ frames:2000, probs:new Float32Array(16000).fill(1), talkTime:{0:10}, segments:[] },
                        loadMs:1, runMs:1 };
                }` });
            return route.continue();
        });
        async function selectFeed() {
            await page.fill("#rss-url", "https://example.com/rss");
            await page.press("#rss-url", "Enter");
        }
        async function processEpisode() {
            await page.evaluate(() => {
                for (const id of ["enable-llm", "enable-ads"]) document.getElementById(id).checked = false;
            });
            await page.locator("#episode-list button").click();
            await page.waitForFunction(() => window.__podcastBench?.done || window.__podcastBench?.error);
            assert.equal(await page.evaluate(() => window.__podcastBench.error), undefined);
        }
        await page.goto(base.href);
        await selectFeed();
        await processEpisode();
        await page.locator('.reader span[data-at="8"]').click();
        await page.waitForFunction(() => document.querySelector("audio").currentTime >= 8);
        await page.click('[data-id="tools"]');
        await page.evaluate(() => {
            for (const [selector, value] of [[".sp-input", "Alex"], [".ch-title", "Edited"]]) {
                const input = document.querySelector(selector);
                input.value = value;
                for (const type of ["input", "change"]) input.dispatchEvent(new Event(type, { bubbles: true }));
            }
        });
        await page.reload();
        await page.getByText(/Resume 0:00:08/).waitFor();
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
        await page.click(".replay");
        await page.waitForFunction(() => document.querySelector("audio").currentTime >= 8);
        assert.equal(await page.locator(".reader .voice").first().textContent(), "Alex");
        assert.deepEqual(await page.locator(".chapter-list b").allTextContents(), ["Edited", "Story"]);
        await page.click('[data-id="tools"]');
        await selectFeed();
        await page.locator("#episode-list button", { hasText: "Play" }).click();
        await page.waitForSelector(".reader span[data-at]");
        assert.equal(await page.evaluate(() => window.runs), undefined);
        assert.equal(downloads, 1);
        await page.click('[data-id="tools"]');
        page.once("dialog", dialog => dialog.accept());
        await page.click("#recent .remove");
        await page.locator("#episode-list button", { hasText: "Transcribe" }).waitFor();
        assert.ok(await page.isHidden("#recent"));
        await page.evaluate(() => {
            const put = IDBObjectStore.prototype.put;
            IDBObjectStore.prototype.put = function(...args) {
                if (this.name === "audio") throw new DOMException("No room", "QuotaExceededError");
                return put.apply(this, args);
            };
        });
        await processEpisode();
        await page.getByText(/Could not save this episode/).waitFor();
        assert.equal(await page.locator(".reader .voice").first().textContent(), "Speaker 0");
        await page.reload();
        assert.equal(await page.evaluate(async () => (await (await import("./library.js")).recentEpisodes()).length), 0);
        await page.uncheck("#save-episode");
        await page.reload();
        assert.ok(!await page.isChecked("#save-episode"));
        await selectFeed();
        await processEpisode();
        assert.ok(await page.isHidden("#recent"));
        assert.ok(await page.isHidden(".notice"));
        assert.deepEqual(errors, []);
        console.log("History, playback, edits, RSS replay, deletion and quota handling passed on " + base.pathname);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
