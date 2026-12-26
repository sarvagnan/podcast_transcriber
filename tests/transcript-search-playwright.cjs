// Run with node tests/transcript-search-playwright.cjs [path/to/export/index.html].
// Choose a Playwright engine with PW_BROWSER=chromium|webkit|firefox.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { pathToFileURL } = require("node:url");
const engine = require(process.env.PW || "playwright")[process.env.PW_BROWSER || "chromium"];

async function regression(page) {
    const source = name => readFileSync(join(__dirname, "../web", name), "utf8");
    await page.setContent(`<style>${source("player.css")}</style><main></main>
        <script type="module">${source("player.js")}
            window.player = createPlayer(document.querySelector("main"));
        </script>`);
    await page.evaluate(() => {
        player.transcript([
            { speaker: 0, speaker_name: "Ada King", words: [
                { start: 0, text: "İ" }, { start: 1, text: "猫", before: "" },
                { start: 2, text: "A.*A.*" }, { start: 3, text: "King" },
            ] },
            { speaker: 0, speaker_name: "Ada King", words: [
                { start: 4, text: "New   York" }, { start: 5, text: "King" },
            ] },
        ]);
    });
    const input = page.getByRole("searchbox");
    const count = () => page.locator(".matches span").textContent();
    const marked = () => page.locator(".reader .match").allTextContents();
    const selected = () => page.locator(".reader .selected").textContent();
    await input.fill("i\u0307猫");
    assert.deepEqual(await marked(), ["İ", "猫"]);
    // Watch one word and title to distinguish reuse from a cold search.
    const reads = value => input.evaluate((box, value) => {
        const counts = {};
        function watch(el, key) {
            const saved = el[key];
            counts[key] = 0;
            Object.defineProperty(el, key, { configurable: true, get() { counts[key]++; return saved; } });
            return () => { delete el[key]; };
        }
        const restoreWord = watch(document.querySelector(".reader span[data-at]"), "textContent");
        const restoreTitle = watch(document.querySelector(".reader .voice"), "title");
        box.value = value;
        box.dispatchEvent(new Event("input"));
        restoreWord();
        restoreTitle();
        return counts;
    }, value);
    assert.deepEqual(await reads("a.*"), { textContent: 0, title: 0 });
    assert.equal(await count(), "1/2");
    await input.press("Enter");
    assert.equal(await count(), "2/2");
    assert.deepEqual(await marked(), ["A.*A.*"]);
    await page.evaluate(() => player.setSpeakerNames(new Map([[0, { name: "A.* King" }]])));
    assert.equal(await count(), "3/4"); // Still the second occurrence in the same word.
    await page.evaluate(() => player.setSpeakerNames(new Map([[0, { name: "Ada King" }]])));
    assert.equal(await count(), "2/2");
    for (const close of [() => input.press("Escape"), () => input.fill("   "),
        () => page.getByRole("button", { name: "Clear search" }).click()]) {
        await close();
        assert.deepEqual(await marked(), []);
        assert.deepEqual(await reads("a.*"), { textContent: 1, title: 1 });
        assert.deepEqual(await reads("king"), { textContent: 0, title: 0 });
    }
    await input.fill("  KING   new york ");
    assert.deepEqual(await marked(), ["King", "New   York"]);
    await input.fill("absent");
    assert.equal(await count(), "No matches");
    assert.deepEqual(await marked(), []);

    await input.fill("king");
    assert.equal(await count(), "1/4");
    assert.equal(await selected(), "Ada King");
    await input.press("Enter");
    await input.press("Enter");
    assert.equal(await selected(), "Ada"); // Full title of an abbreviated speaker.
    await input.press("Enter");
    await page.evaluate(() => player.setSpeakerNames(new Map([[0, { name: "Grace Lee" }]])));
    assert.equal(await count(), "2/2");
    assert.equal(await selected(), "King");
    await input.press("Shift+Enter");
    assert.equal(await count(), "1/2");
    await input.press("Shift+Enter");
    assert.equal(await count(), "2/2");
    await input.dispatchEvent("input");
    assert.equal(await count(), "1/2");
    await input.fill("lee");
    assert.deepEqual(await marked(), ["Grace Lee", "Grace"]);

    await input.fill("new york");
    await page.evaluate(() => player.replacePassage(document.querySelector("article p"),
        [{ start: 0, text: "New" }, { start: 1, text: "York" }]));
    assert.equal(await count(), "1/2");
    assert.deepEqual(await marked(), ["New", "York", "New   York"]);
    await input.press("Escape");
    assert.deepEqual(await marked(), []);
    assert.equal(await page.locator('[data-id="follow"]').getAttribute("aria-pressed"), "true");
    await page.evaluate(() => {
        player.replacePassage(document.querySelector("article p"), [{ start: 0, text: "Boston" }]);
        player.setSpeakerNames(new Map([[0, { name: "Grace Bell" }]]));
        player.append({ words: [{ start: 6, text: "fish", before: "" }] });
    });
    await input.fill("bell");
    assert.deepEqual(await marked(), ["Grace Bell", "Grace"]);
    await input.fill("boston");
    assert.deepEqual(await marked(), ["Boston"]);
    await input.fill("kingfish");
    assert.deepEqual(await marked(), ["King", "fish"]);
    await input.fill("fish pie");
    await page.evaluate(() => player.append({ words: [{ start: 7, text: "pie" }] }));
    assert.deepEqual(await marked(), ["fish", "pie"]);
    await page.evaluate(() => player.transcript([{ words: [{ start: 0, text: "cake" }] }]));
    assert.equal(await count(), "No matches");
    await input.fill("cake");
    assert.deepEqual(await marked(), ["cake"]);
    await page.evaluate(() => player.load({
        title: "Next", src: "", turns: [{ words: [{ start: 0, text: "tart" }] }],
    }));
    assert.equal(await input.inputValue(), "");
    await input.fill("cake");
    assert.equal(await count(), "No matches");
    await input.fill("tart");
    assert.deepEqual(await marked(), ["tart"]);

    // Form restoration can change or clear the query without an input event.
    await input.evaluate(el => { el.value = ""; });
    await page.evaluate(() => player.setSpeakerNames(new Map()));
    assert.deepEqual(await marked(), []);
    assert.equal(await page.locator(".matches").isHidden(), true);
    await input.fill("tart");
    await input.evaluate(el => { el.value = ""; });
    await page.evaluate(() => player.replacePassage(document.querySelector("article p"),
        [{ start: 0, text: "pie" }]));
    assert.equal(await page.locator(".matches").isHidden(), true);
    await input.fill("pie");
    assert.deepEqual(await marked(), ["pie"]);
}

// Time the actual inline player in a local export, including synchronous layout.
async function measure(page, file) {
    await page.goto(pathToFileURL(file).href, { waitUntil: "domcontentloaded" });
    return page.evaluate(async () => {
        const reader = document.querySelector(".reader"), input = document.querySelector(".find input");
        const counter = document.querySelector(".matches span");
        await document.fonts.ready;
        void reader.scrollHeight;
        const words = reader.querySelectorAll("span[data-at]").length;
        function find(q) {
            input.value = q;
            input.dispatchEvent(new Event("input"));
            void reader.scrollHeight;
        }
        function run(queries) {
            const samples = [];
            for (let i = -1; i < 7; i++) {
                const start = performance.now();
                for (const q of queries) find(q);
                if (i >= 0) samples.push((performance.now() - start) / queries.length);
            }
            return { ms: samples.sort((a, b) => a-b)[3], last: counter.textContent };
        }
        const start = performance.now();
        find("microphone");
        return {
            words, first: performance.now() - start,
            sparse: run(["race", "browser", "microphone", "search", "macos", "software"]),
            miss: run(["titanium", "android", "monterey", "safari", "catalina", "xylophone"]),
            typing: run(["macb", "macbo", "macboo", "macbook", "macbook p", "macbook pro"]),
            dense: run(["the", "and"]),
        };
    });
}

(async () => {
    const browser = await engine.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage();
        const errors = [];
        page.on("pageerror", error => errors.push(error.message));
        await page.context().setOffline(true);
        await regression(page);
        assert.deepEqual(errors, []);
        console.log("Offline transcript search passed", browser.version());
        for (const file of process.argv.slice(2)) console.log(JSON.stringify(await measure(page, file)));
        assert.deepEqual(errors, []);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
