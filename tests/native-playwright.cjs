// Opt-in integration check. Processes the supplied recording and saves one local episode.
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PW || "playwright");

(async () => {
    const base = new URL(process.argv[2]);
    const file = process.argv[3];
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname === "/" && file,
        "Provide the local --native server URL and a short recording with speech.");
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage();
        const errors = [];
        page.on("pageerror", error => errors.push(error.message));
        page.setDefaultTimeout(15000);
        await page.route("**/*", route => new URL(route.request().url()).origin === base.origin
            ? route.continue() : route.abort());
        await page.goto(base.href);
        await page.selectOption("#processor", "browser");
        assert.ok(await page.isVisible("#generation-settings"));
        assert.equal(await page.inputValue("#speech-language"), "auto");
        await page.selectOption("#speech-language", "es");
        await page.selectOption("#processor", "native");
        assert.ok(await page.isHidden("#generation-settings"));
        assert.equal(await page.inputValue("#speech-language"), "es");

        await page.setInputFiles("#audio-file", {
            name: "invalid.wav", mimeType: "audio/wav", buffer: Buffer.from("invalid audio"),
        });
        await page.click("#native-models summary");
        await page.selectOption("#speech-model", "deepgram");
        assert.ok(await page.isHidden("#speech-language"));
        assert.match(await page.textContent("#provider-notice"), /recording to Deepgram/);
        await page.selectOption("#provider-ads", "openai");
        assert.match(await page.textContent("#provider-notice"), /transcript text and show notes to OpenAI/);
        await page.click("#run-btn");
        await page.getByText(/Confirm which data/).waitFor();
        await page.check("#allow-external");
        await page.selectOption("#speech-model", "cohere");
        assert.ok(await page.isVisible("#speech-language"));
        assert.equal(await page.inputValue("#speech-language"), "es");
        await page.selectOption("#speech-language", "auto");
        assert.equal(await page.isChecked("#allow-external"), false);
        await page.selectOption("#provider-ads", "");
        assert.ok(await page.isHidden("#provider-consent"));
        await page.click("#run-btn");
        await page.getByText(/Cannot decode this audio/).waitFor();
        await page.setInputFiles("#audio-file", file);
        await page.click("#run-btn");
        await page.click("#native-cancel:enabled");
        await page.getByText("Native processing cancelled.").waitFor();
        await page.click("#run-btn");
        await page.locator("#native-cancel:enabled").waitFor();
        await page.reload();
        await page.locator("#native-progress").waitFor();
        await page.locator("#native-progress").waitFor({ state: "hidden", timeout: 600000 });
        assert.ok(await page.isVisible("#player"), await page.textContent("#input-message"));
        const id = new URL(page.url()).searchParams.get("episode");
        assert.match(id, /^native-[0-9a-f]{32}$/);
        const result = await page.request.get(new URL("api/episodes/" + id, base).href);
        const { turns, chapters, models } = await result.json();
        assert.equal(models.language, "auto");
        const words = turns.reduce((n, turn) => n + turn.words.length, 0);
        assert.ok(words > 0 && chapters.length > 0);
        await page.reload();
        await page.locator(".reader span[data-at]").first().waitFor();
        assert.equal(await page.locator(".reader span[data-at]").count(), words);
        assert.deepEqual(await page.locator(".chapter-list b").allTextContents(), chapters.map(c => c.title));
        assert.deepEqual(errors, []);
        console.log("Native mode, errors, cancel, retry, reconnect and playback passed for " + id);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
