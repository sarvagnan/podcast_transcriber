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
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage({ viewport: { width: 390, height: 760 } });
        const errors = [];
        let feeds = 0, downloads = 0;
        page.on("pageerror", error => errors.push(error.message));
        page.setDefaultTimeout(6000);
        await page.route("**/*", route => {
            const url = route.request().url();
            // WebKit also routes the player's local object URLs through this handler.
            if (url.startsWith("blob:" + base.origin + "/")) return route.continue();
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
            if (path === "asr/asr.js") return route.fulfill({ contentType: "text/javascript", body: `
                export class Transcriber {
                    static async load() { return new Transcriber(); }
                    async transcribe(pcm, { language }) {
                        window.requestedLanguage = language;
                        return [{ language: language ?? "en", words: [
                            { text:"Hello", start:0, end:1 }, { text:"again.", start:8, end:9 }
                        ] }];
                    }
                    dispose() {}
                }` });
            if (path === "speech.js") return route.fulfill({ contentType: "text/javascript", body: `
                export async function runSpeechTasks(pcm, options, transcribe) {
                    window.runs = (window.runs || 0) + 1;
                    // The mock can finish before the player has read the WAV metadata.
                    const audio = document.querySelector("#player audio");
                    if (!audio.readyState) await new Promise(resolve =>
                        audio.addEventListener("loadedmetadata", resolve, { once: true }));
                    if (window.simulateDecodeError) {
                        Object.defineProperty(audio, "error", { value: { code: MediaError.MEDIA_ERR_DECODE } });
                    }
                    return { words: await transcribe(Promise.resolve({})),
                        diarRes:{ frames:2000, probs:new Float32Array(16000).fill(1), talkTime:{0:10}, segments:[] },
                        loadMs:1, runMs:1 };
                }` });
            return route.continue();
        });
        async function selectFeed() {
            await page.fill("#rss-url", "https://example.com/rss");
            await page.press("#rss-url", "Enter");
        }
        async function reloadPlayer() {
            await page.reload();
            // Loading the shared WASM module can finish after the load event.
            await page.waitForFunction(() => !!document.querySelector("#save-episode").onchange);
        }
        async function processEpisode() {
            await page.evaluate(() => {
                for (const id of ["enable-llm", "enable-ads"]) document.getElementById(id).checked = false;
            });
            await page.locator("#episode-list button").click();
            await page.waitForFunction(() => window.__podcastBench?.done || window.__podcastBench?.error);
            assert.equal(await page.evaluate(() => window.__podcastBench.error), undefined);
        }
        const player = page.locator("#player");
        const back = page.locator("#return-player");
        await page.goto(base.href);
        assert.equal(await player.evaluate(p => getComputedStyle(p).display), "none");
        assert.equal(await page.inputValue("#speech-language"), "auto");
        await selectFeed();
        await processEpisode();
        assert.equal(await page.evaluate(() => window.requestedLanguage), null);
        assert.equal(await page.evaluate(() => window.__podcastBench.stages.decode.releasedPcmBytes),
            20 * 16000 * Float32Array.BYTES_PER_ELEMENT);
        assert.deepEqual(await page.evaluate(() => window.__podcastBench.stages.asr.languages), ["en"]);
        await page.locator('.reader span[data-at="8"]').click();
        await page.waitForFunction(() => document.querySelector("audio").currentTime >= 8);
        await page.click('[data-id="tools"]');
        // A retained layout must be just as inaccessible as display:none.
        const canRetain = await page.evaluate(() => CSS.supports("interactivity: inert") &&
            CSS.supports("content-visibility: hidden") && CSS.supports("transition: display 0s 1s allow-discrete"));
        if (canRetain) {
            assert.deepEqual(await player.evaluate(p => {
                const style = getComputedStyle(p);
                return [style.display, style.visibility, style.interactivity, style.contentVisibility];
            }), ["grid", "hidden", "inert", "hidden"]);
        }
        assert.ok(await player.evaluate(p => {
            p.focus();
            p.querySelector('[data-id="play"]').focus();
            return p.hidden && document.activeElement.id === "return-player" && p.querySelector("audio").paused;
        }));
        await page.keyboard.press("Tab");
        assert.ok(await page.evaluate(() => !!document.activeElement.closest("#studio")));
        await page.setViewportSize({ width: 1280, height: 800 });
        await back.click();
        assert.ok(await player.evaluate(p => !p.hidden && document.activeElement === p &&
            p.querySelector("audio").currentTime >= 8 && p.querySelector(".now")?.dataset.at === "8"));
        await page.click('[data-id="tools"]');
        // Simulate a longer visit without a wall-clock timeout.
        await player.evaluate(p => {
            for (const animation of p.getAnimations()) {
                if (animation.transitionProperty === "display") animation.finish();
            }
        });
        assert.equal(await player.evaluate(p => getComputedStyle(p).display), "none");
        await page.setViewportSize({ width: 390, height: 760 });
        await back.click();
        assert.ok(await player.isVisible());
        await page.click('[data-id="tools"]');
        await page.evaluate(() => {
            for (const [selector, value] of [[".sp-input", "Alex"], [".ch-title", "Edited"]]) {
                const input = document.querySelector(selector);
                input.value = value;
                for (const type of ["input", "change"]) input.dispatchEvent(new Event(type, { bubbles: true }));
            }
        });
        await reloadPlayer();
        await page.getByText(/Resume 0:00:08/).waitFor();
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
        await page.click(".replay");
        await page.waitForFunction(() => document.querySelector("audio").currentTime >= 8);
        // Audio resumes independently of the editing module and saved corrections.
        await page.locator('[data-id="edit"]').waitFor();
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
        await reloadPlayer();
        assert.equal(await page.evaluate(async () => (await (await import("./library.js")).recentEpisodes()).length), 0);
        await page.uncheck("#save-episode");
        await reloadPlayer();
        assert.ok(!await page.isChecked("#save-episode"));
        await page.selectOption("#speech-language", "fr");
        await selectFeed();
        // A player error must leave Web Audio previews available.
        // The feed creates the audio element only when an episode is opened.
        await page.evaluate(() => { window.simulateDecodeError = true; });
        await processEpisode();
        assert.ok(await page.locator("#player audio").evaluate(audio => audio.error?.code === MediaError.MEDIA_ERR_DECODE));
        assert.equal(await page.evaluate(() => window.__podcastBench.stages.decode.releasedPcmBytes), undefined);
        assert.equal(await page.evaluate(() => window.requestedLanguage), "fr");
        assert.ok(await page.isHidden("#recent"));
        assert.ok(await page.isHidden(".notice"));

        // Hold chapter generation open while checking the resolved speaker in both views.
        const releaseNames = Promise.withResolvers(), releaseTitle = Promise.withResolvers();
        await page.route("**/artwork.js", route => route.fulfill({ contentType: "text/javascript",
            body: 'export async function embeddedMetadata(){return {chapters:[]}}' }));
        await page.route("**/speech.js", route => route.fulfill({ contentType: "text/javascript", body: `
            export async function runSpeechTasks() {
                const words = ["I'm Alex Lee.", "News.", "News.", "More.", "Today.", "Bye."].map(
                    (text,i) => ({text,start:3*i,end:3*i+0.5}));
                return { words, diarRes:{frames:2000,probs:new Float32Array(16000).fill(1),
                    talkTime:{0:10},segments:[]},loadMs:1,runMs:1 };
            }` }));
        await page.route("**/runtimes.js", route => route.fulfill({ contentType: "text/javascript", body: `
            export async function loadTransformers() {
                return {pipeline:async()=>async batch=>({dims:[batch.length,2],data:new Float32Array(batch.length*2).fill(1)})};
            }
            export async function loadWebLLM() {
                return {CreateMLCEngine:async()=>({chat:{completions:{create:async ({messages})=>{
                    const names = messages[0].content.startsWith("Identify");
                    await fetch(names ? "./names" : "./title");
                    const result = names ? {speaker_0:{name:"Alex Lee",role:"host",evidence:0}} : {title:"Intro"};
                    return {choices:[{message:{content:JSON.stringify(result)}}]};
                }}}})};
            }` }));
        await page.route("**/names", async route => { await releaseNames.promise; await route.fulfill({body:"ok"}); });
        await page.route("**/title", async route => { await releaseTitle.promise; await route.fulfill({body:"ok"}); });
        await reloadPlayer();
        await page.check("#save-episode");
        await selectFeed();
        await page.evaluate(() => {
            // Firefox restores the previous scenario's checkbox state on reload.
            document.querySelector("#enable-llm").checked = true;
            document.querySelector("#enable-ads").checked = false;
        });
        await page.locator("#episode-list button").click();
        await page.locator(".reader .voice").first().waitFor();
        await page.fill(".find input", "News");
        await page.press(".find input", "Enter");
        await page.evaluate(() => { document.querySelector("audio").currentTime = 5; });
        const titling = page.waitForRequest("**/title");
        releaseNames.resolve();
        await titling;
        await page.locator(".reader .voice").filter({hasText:"Alex Lee"}).first().waitFor();
        assert.equal(await page.inputValue(".sp-input"), "Alex Lee");
        assert.equal(await page.textContent(".matches span"), "2/2");
        assert.equal(await page.evaluate(() => document.querySelector("audio").currentTime), 5);
        assert.ok(!await page.evaluate(() => window.__podcastBench.done));
        // A user edit after resolution must survive the worker's final message.
        await page.evaluate(() => {
            const input = document.querySelector(".sp-input");
            input.value = "Alexandra Lee";
            input.dispatchEvent(new Event("input", { bubbles: true }));
        });
        releaseTitle.resolve();
        await page.waitForFunction(() => window.__podcastBench.done);
        const [download] = await Promise.all([
            page.waitForEvent("download"),
            page.evaluate(() => document.querySelector("#export-md-btn").click()),
        ]);
        const markdown = await require("node:fs/promises").readFile(await download.path(), "utf8");
        assert.match(markdown, /Alexandra Lee:/);
        await reloadPlayer();
        await page.click(".replay");
        await page.locator(".reader .voice").first().waitFor();
        assert.equal(await page.locator(".reader .voice").first().textContent(), "Alexandra Lee");
        await page.click('[data-id="edit"]');
        await page.click(".restore");
        assert.equal(await page.locator(".reader .voice").first().textContent(), "Alex Lee");
        await page.click(".undo");
        assert.equal(await page.locator(".reader .voice").first().textContent(), "Alexandra Lee");
        assert.deepEqual(errors, []);
        console.log("History, playback, edits, RSS replay, deletion and quota handling passed on " + base.pathname);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
