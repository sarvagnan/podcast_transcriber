// Run with node tests/stream-search-playwright.cjs. No server or models needed.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { chromium } = require(process.env.PW || "playwright");

(async () => {
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage();
        const errors = [];
        page.on("pageerror", error => errors.push(error.message));
        page.setDefaultTimeout(5000);
        // Use the same inline module as the offline player.
        const source = name => readFileSync(join(__dirname, "../web", name), "utf8");
        await page.setContent(`<style>${source("player.css")}</style><main></main>
            <script type="module">${source("player.js")}
                window.player = createPlayer(document.querySelector("main"));
                player.transcript([]);
            </script>`);
        const input = page.getByRole("searchbox");
        const count = () => page.locator(".matches span").textContent();
        const selected = () => page.locator(".reader .selected").textContent();
        const marked = () => page.locator(".reader .match").allTextContents();
        const append = (words, name, speaker = 0) => page.evaluate(({ words, name, speaker }) => {
            player.append({ speaker, speaker_name: name, words: words.map((w, i) =>
                ({ start: i, ...(typeof w === "string" ? { text: w } : w) })) });
        }, { words, name, speaker });

        await input.fill(" ONE   Two three ");
        assert.equal(await count(), "No matches");
        await append(["one"]);
        await append(["two"], "One Two Three", 1);
        assert.equal(await count(), "1/1");
        assert.equal(await selected(), "One Two Three");
        // Completing a phrase can insert a hit before an already selected speaker.
        await append(["three", "One", "Two", "Three"], "One Two Three", 1);
        assert.deepEqual(await marked(), ["one", "One Two Three", "two", "One", "three", "One", "Two", "Three"]);
        assert.equal(await count(), "2/4");
        assert.equal(await selected(), "One Two Three");
        await input.press("Shift+Enter");
        assert.equal(await selected(), "one");
        await page.getByRole("button", { name: "Previous match" }).click();
        assert.equal(await count(), "4/4");
        await page.getByRole("button", { name: "Next match" }).click();
        assert.equal(await count(), "1/4");
        await input.press("Enter");
        await input.press("Enter");
        assert.equal(await selected(), "One"); // Short label, searchable by full title.
        await page.evaluate(() => player.setSpeakerNames(new Map([[1, { name: "Else" }]])));
        assert.equal(await count(), "1/2");
        await input.press("Enter");
        await page.evaluate(() => player.setSpeakerNames(new Map([[1, { name: "One Two Three" }]])));
        assert.equal(await count(), "4/4");

        // Appends must leave old highlights and the current selection untouched.
        const rewrites = await page.evaluate(() => {
            const changes = new MutationObserver(() => {});
            for (const el of document.querySelectorAll(".match"))
                changes.observe(el, { attributeFilter: ["class"] });
            player.append({ words: [{ text: "one two three", start: 10 }] });
            const records = changes.takeRecords();
            changes.disconnect();
            return records.length;
        });
        assert.equal(rewrites, 0);
        assert.equal(await count(), "4/5");
        await input.press("Escape");
        assert.deepEqual(await marked(), []);
        assert.equal(await page.locator('[data-id="follow"]').getAttribute("aria-pressed"), "true");

        // No spaces between tokens. Do not reuse the end of a completed match.
        await page.evaluate(() => player.transcript([]));
        await input.fill("哈哈");
        await append(["哈哈哈"]);
        await append([{ text: "哈", before: "" }]);
        assert.equal(await count(), "1/2");
        await input.press("Enter");
        assert.equal(await count(), "2/2");
        await append([{ text: "哈", before: "" }]);
        assert.equal(await count(), "2/2");
        assert.deepEqual(await marked(), ["哈哈哈", "哈"]);
        await page.evaluate(() => player.replacePassage(document.querySelector(".reader article:last-child p"),
            [{ text: "改", before: "", start: 3 }]));
        await append([{ text: "哈", before: "" }]);
        assert.equal(await count(), "1/2");
        await append([{ text: "哈", before: "" }]);
        assert.equal(await count(), "1/3");
        await page.evaluate(() => player.transcript([{ words: [{ text: "哈", start: 0 }] }]));
        assert.equal(await count(), "No matches");
        await append([{ text: "哈", before: "" }]);
        assert.equal(await count(), "1/1");
        await input.fill("哈");
        assert.equal(await count(), "1/2");
        await append(["哈哈"]);
        assert.equal(await count(), "1/4");
        await input.press("Shift+Enter");
        await append(["哈"]);
        assert.equal(await count(), "4/5"); // Same word node as hit 3.
        await page.evaluate(() => player.setSpeakerNames(new Map([[0, { name: "Grace Hopper" }]])));
        assert.equal(await count(), "4/5");
        await input.press("Enter");
        assert.equal(await selected(), "哈");
        await page.getByRole("button", { name: "Clear search" }).click();
        await append(["哈"]);
        assert.deepEqual(await marked(), []);

        await input.fill("new episode");
        await append(["new"]);
        await page.evaluate(() => player.load({
            title: "Next", src: "", turns: [{ words: [{ text: "episode", start: 0 }] }],
        }));
        await append(["new", "episode"]);
        assert.equal(await input.inputValue(), "");
        assert.deepEqual(await marked(), []);
        await input.fill("new episode");
        assert.equal(await count(), "1/1");
        assert.deepEqual(await marked(), ["new", "episode"]);

        // Values restored without an input event must invalidate the streaming suffix.
        await input.evaluate(el => { el.value = "episode intro"; });
        await append(["intro"]);
        assert.deepEqual(await marked(), ["episode", "intro"]);
        await input.evaluate(el => { el.value = ""; });
        await append(["episode", "intro"]);
        assert.deepEqual(await marked(), []);
        assert.equal(await page.locator(".matches").isHidden(), true);

        // Switch from dense matches to a rare phrase starting mid-word, crossing
        // a paragraph break and several appends, with a rename and edit in between.
        const filler = Array(84).fill("the");
        await page.evaluate(() => player.transcript([]));
        await append([...filler, "prefixXY", { text: "lo", before: "" }]);
        await input.fill("the");
        assert.equal(await count(), "1/84");
        await input.fill("xylophone solo");
        assert.deepEqual(await marked(), []);
        await append([{ text: "phone", before: "" }]);
        await page.evaluate(() => player.setSpeakerNames(new Map([[0, { name: "Grace" }]])));
        await append([]);
        await append(["solo"]);
        assert.equal(await count(), "1/1");
        assert.deepEqual(await marked(), ["prefixXY", "lo", "phone", "solo"]);
        await page.evaluate(() => player.replacePassage(document.querySelector(".reader article:last-child p"),
            [{ text: "duet", start: 0 }]));
        assert.equal(await count(), "No matches");
        await append(["solo"]);
        assert.deepEqual(await marked(), []);
        await input.fill("the");
        assert.equal(await count(), "1/84");
        await append(filler);
        assert.equal(await count(), "1/168");
        await input.press("Shift+Enter");
        assert.equal(await count(), "168/168");
        assert.equal(await page.locator(".reader .match").count(), 168);

        // Sliding a long, repetitive prefix by one word must move the start
        // of the eventual hit. Escape discards an unfinished match entirely.
        await page.evaluate(() => player.transcript([]));
        await append(Array(2048).fill("ab"));
        const paste = "ab ".repeat(2048) + "end";
        await input.fill(paste);
        await append(["ab"]);
        await input.press("Escape");
        await append(["end"]);
        assert.deepEqual(await marked(), []);
        await input.fill(paste);
        assert.equal(await page.locator(".selected").getAttribute("data-at"), "1");
        await page.evaluate(() => player.transcript([]));
        await append(Array(2048).fill("ab"));
        for (let i = 0; i < 3; i++) await append(["ab"]);
        await append(["end"]);
        assert.equal(await count(), "1/1");
        assert.equal(await page.locator(".selected").getAttribute("data-at"), "3");
        assert.equal(await page.locator(".reader .match").count(), 2049);

        // Case expansion, a surrogate pair, and a decomposed accent. The
        // speaker between the first and last words remains selected.
        await page.evaluate(() => player.transcript([]));
        await input.fill("İ😀   E\u0301");
        await append(["skipİ"]);
        await append([{ text: "😀", before: "" }], "İ😀 E\u0301", 1);
        await append(["e\u0301"]);
        assert.equal(await count(), "2/2");
        assert.equal(await selected(), "İ😀 E\u0301");
        const editLast = text => page.evaluate(text => player.replacePassage(
            document.querySelector(".reader article:last-child p"), [{ text, start: 1 }]), text);
        await editLast("é"); // Existing search does not conflate NFC and NFD.
        assert.deepEqual(await marked(), ["İ😀 E\u0301"]);
        await editLast("e\u0301");
        assert.equal(await count(), "1/2");
        assert.equal(await selected(), "skipİ");

        // Many non-overlapping hits in one token need just one highlight.
        await page.evaluate(() => player.transcript([]));
        await input.fill("aa");
        const writes = await page.evaluate(() => {
            const changes = new MutationObserver(() => {});
            changes.observe(document.querySelector(".reader"), { subtree: true, attributeFilter: ["class"] });
            player.append({ words: [{ text: "a".repeat(129), start: 1 }] });
            const records = changes.takeRecords().filter(r => r.target.matches(".match"));
            changes.disconnect();
            return records.length;
        });
        assert.ok(writes <= 2); // One match class and one selection.
        await input.press("Shift+Enter");
        for (let i = 0; i < 7; i++) await append([{ text: "a", before: "" }]);
        assert.equal(await count(), "64/68");
        assert.equal((await marked()).length, 8);
        await input.press("Enter");
        assert.equal(await count(), "65/68");
        assert.equal(await selected(), "a".repeat(129));
        assert.deepEqual(errors, []);
        console.log("Streaming search, navigation, highlight stability and edits passed");
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
