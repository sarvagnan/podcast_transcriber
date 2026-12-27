// Pass two build_player output folders for the same episode, separate then --inline-audio.
const { chromium } = require(process.env.PW || "playwright");
const assert = require("node:assert/strict");
const { resolve } = require("node:path");
const { pathToFileURL } = require("node:url");

(async () => {
    const [separate, inline] = process.argv.slice(2).map(dir => resolve(dir, "index.html"));
    assert.ok(separate && inline, "Expected separate and inline export folders");
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        async function check(path, protocol, saveData, expected) {
            const page = await browser.newPage();
            await page.addInitScript(saveData => {
                Object.defineProperty(navigator, "connection", { value: saveData === null ? undefined : { saveData } });
                // Capture the hint before the browser can start fetching the source.
                const media = HTMLMediaElement.prototype;
                const src = Object.getOwnPropertyDescriptor(media, "src");
                Object.defineProperty(media, "src", { ...src, set(value) {
                    window.preloadAtSource = this.preload;
                    src.set.call(this, value);
                } });
            }, saveData);
            await page.route(/^https?:/, route => route.request().resourceType() === "document"
                ? route.fulfill({ path }) : route.abort());
            await page.goto(protocol === "file" ? pathToFileURL(path).href : protocol + "://localhost/index.html");
            assert.equal(await page.evaluate(() => window.preloadAtSource), expected);
            if (protocol === "file" || path === inline) {
                await page.waitForFunction(() => Number.isFinite(document.querySelector("audio").duration));
                const target = await page.evaluate(() => {
                    const seek = document.querySelector(".timeline input");
                    seek.value = Number(seek.max) / 2;
                    seek.dispatchEvent(new Event("input"));
                    seek.dispatchEvent(new Event("change"));
                    return Number(seek.value);
                });
                assert.ok(target > 0);
                await page.waitForFunction(t => {
                    const audio = document.querySelector("audio");
                    return !audio.seeking && Math.abs(audio.currentTime - t) < 0.1;
                }, target);
            }
            await page.close();
        }
        await check(separate, "http", true, "metadata");
        await check(separate, "https", true, "metadata");
        await check(separate, "https", false, "auto");
        await check(separate, "https", null, "auto");
        await check(separate, "file", true, "auto");
        await check(inline, "https", true, "auto");
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
