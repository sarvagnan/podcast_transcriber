// Run against web/serve.py. All API calls and recordings are synthetic.
const assert = require("node:assert/strict");
const playwright = require(process.env.PW || "playwright");

const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
assert.ok(["127.0.0.1", "localhost"].includes(base.hostname) && base.pathname === "/");
const plain = { slug: "audio", label: "Audio only", ready: false };
const saved = { slug: "show #1 + 50%", label: "Saved show", ready: true };
const native = { slug: "native-" + "a".repeat(32), label: "New recording", ready: true };
const catalog = { speech: [{ id: "nano", label: "Local", backend: "cohere-metal" }],
    precision: ["q4"], diarization: ["cpu"], adapters: [] };

async function check(browser) {
    const page = await browser.newPage();
    const errors = [], opened = [], queries = [];
    page.on("pageerror", error => errors.push(error.message));
    page.setDefaultTimeout(15000);
    await page.addInitScript(() => { delete Navigator.prototype.gpu; });
    let listing = [plain, saved], legacy = false, enabled = false;
    let delayList, delaySummary, delayFeed, dropList = false, dropSave = false;
    await page.route("**/*", async route => {
        const req = route.request(), url = new URL(req.url());
        if (url.origin !== base.origin) return route.abort();
        if (url.pathname === "/api/rss") return delayFeed(route);
        if (url.pathname === "/api/native") {
            if (req.method() === "POST") return route.fulfill({ json: { id: native.slug, state: "complete" } });
            return route.fulfill({ json: { enabled, catalog } });
        }
        if (url.pathname === "/api/samples") {
            const slug = url.searchParams.get("summary");
            queries.push(slug);
            if (slug === null && delayList) return delayList(route);
            if ((slug === null && dropList) || (slug === native.slug && dropSave)) return route.abort();
            if (slug !== null && delaySummary) return delaySummary(route);
            const ready = listing.some(s => s.slug === slug && s.ready);
            const json = slug === null || legacy ? listing : { available: !!listing.length, ready };
            return route.fulfill({ json });
        }
        if (url.pathname.startsWith("/api/episodes/")) {
            const slug = decodeURIComponent(url.pathname.split("/").pop());
            opened.push(slug);
            return route.fulfill({ json: { title: slug, native: true, show: "Fixture", duration: 5,
                chapters: [], turns: [{ speaker: 0, start: 0, end: 1, text: "Hello", words: [] }] } });
        }
        if (url.pathname.startsWith("/samples/")) {
            if (url.pathname.endsWith("/feed.xml")) return route.fulfill({ status: 404 });
            return route.fulfill({ contentType: "audio/mpeg", body: "ID3" });
        }
        return route.continue();
    });
    const toggle = () => page.click("#sample-controls summary");
    const select = page.locator("#sample-select"), open = page.locator("#open-saved");
    const back = () => page.click('#player [data-id="tools"]');
    const visit = slug => page.goto(base.href + (slug ? "?episode=" + encodeURIComponent(slug) : ""));
    const submit = async () => {
        await page.setInputFiles("#audio-file", { name: "fixture.mp3", mimeType: "audio/mpeg", buffer: Buffer.from("ID3") });
        await page.click("#run-btn");
    };

    await visit(plain.slug);
    await page.waitForSelector("#sample-controls");
    assert.deepEqual(queries, [plain.slug]);
    assert.deepEqual(opened, []);
    assert.equal(await select.locator("option").count(), 0);
    await toggle();
    await select.waitFor();
    assert.equal(await open.isHidden(), true);
    await select.selectOption(saved.slug);
    assert.ok(await open.isVisible());
    await toggle();
    listing = [plain, { ...saved, label: "Renamed" }];
    await toggle();
    await page.waitForSelector("#sample-select option:checked", { state: "attached" });
    assert.equal(await select.inputValue(), saved.slug);
    assert.equal(await select.locator("option:checked").textContent(), "Renamed");
    await open.click();
    await back();
    assert.deepEqual(opened, [saved.slug]);

    // A pre-collapse response must never restore a removed selection.
    await toggle();
    const pending = new Promise(resolve => { delayList = resolve; });
    await toggle();
    const oldList = await pending;
    assert.ok(await select.isHidden() && await open.isHidden() && await page.isHidden("#load-sample-btn"));
    await toggle();
    delayList = null;
    dropList = true;
    await toggle();
    await page.waitForSelector("#retry-samples");
    dropList = false;
    listing = [{ label: "Missing slug" }];
    await page.click("#retry-samples");
    await page.waitForSelector("#retry-samples");
    assert.equal(await select.locator("option").count(), 0);
    listing = [];
    await page.click("#retry-samples");
    await page.getByText("No local episodes found.").waitFor();
    listing = [plain];
    await page.click("#retry-samples");
    await select.waitFor();
    await oldList.fulfill({ json: [saved] });
    await page.click("#load-sample-btn");
    await page.getByText(/audio\/episode.mp3/).first().waitFor();
    assert.equal(await select.inputValue(), plain.slug);
    assert.ok(await open.isHidden());

    listing = [plain, saved];
    for (const oldServer of [false, true]) {
        legacy = oldServer;
        queries.length = 0;
        await visit(saved.slug);
        await back();
        assert.deepEqual(queries, [saved.slug]);
        assert.equal(await select.locator("option").count(), 0);
        await toggle();
        await select.waitFor();
        assert.equal(await select.inputValue(), saved.slug);
        assert.ok(await open.isVisible());
    }
    legacy = false;
    assert.deepEqual(opened, [saved.slug, saved.slug, saved.slug]);

    // Finishing startup must not interrupt another action already in progress.
    const delayed = new Promise(resolve => { delaySummary = resolve; });
    const feed = new Promise(resolve => { delayFeed = resolve; });
    await visit(saved.slug);
    const summary = await delayed;
    await page.fill("#rss-url", "https://example.org/rss");
    await page.click("#fetch-rss-btn");
    const loading = await feed;
    await summary.fulfill({ json: { available: true, ready: true } });
    await page.waitForSelector("#sample-controls");
    assert.ok(await page.isDisabled("#run-btn"));
    assert.ok(await page.locator("#sample-controls").evaluate(el => el.inert));
    await loading.fulfill({ status: 502, json: { error: "No feed" } });
    await page.locator("#run-btn:enabled").waitFor({ state: "attached" });
    assert.equal(opened.length, 3);

    // A native save supersedes a delayed deep link and selects the new slug.
    enabled = true;
    const startup = new Promise(resolve => { delaySummary = resolve; });
    await visit(saved.slug);
    const oldSummary = await startup;
    delaySummary = null;
    listing = [plain, saved, native];
    await submit();
    await back();
    await oldSummary.fulfill({ json: { available: true, ready: true } });
    await toggle();
    await select.waitFor();
    assert.equal(await select.inputValue(), native.slug);
    assert.equal(new URL(page.url()).searchParams.get("episode"), native.slug);
    assert.deepEqual(opened.slice(3), [native.slug]);

    // Losing the post-save response must invalidate even an in-flight listing.
    await toggle();
    const stale = new Promise(resolve => { delayList = resolve; });
    await toggle();
    const preSave = await stale;
    delayList = null;
    dropSave = true;
    await submit();
    await page.getByText(/Episode saved. Reload/).waitFor();
    await select.waitFor();
    await preSave.fulfill({ json: [plain] });
    assert.equal(await select.inputValue(), native.slug);
    assert.ok(await page.isEnabled("#run-btn"));
    assert.equal(opened.length, 4);

    // Startup with no library stays quiet. A save creates the first entry.
    dropSave = false;
    queries.length = 0;
    listing = [];
    const empty = page.waitForResponse(response => response.url().includes("/api/samples?summary="));
    await visit();
    await (await empty).finished();
    await page.waitForSelector("#processor");
    assert.ok(await page.isHidden("#sample-controls"));
    assert.ok(await page.isHidden("#input-message"));
    listing = [native];
    await submit();
    await back();
    assert.deepEqual(queries, ["", native.slug]);
    assert.equal(await select.locator("option").count(), 0);
    await toggle();
    await select.waitFor();
    assert.equal(await select.inputValue(), native.slug);

    listing = Array.from({ length: 10000 }, (_, i) => ({ ...plain, slug: "show-" + i }));
    queries.length = 0;
    await visit();
    await page.waitForSelector("#sample-controls");
    assert.deepEqual(queries, [""]);
    assert.equal(await select.locator("option").count(), 0);
    await toggle();
    await select.waitFor();
    assert.equal(await select.locator("option").count(), listing.length);
    assert.deepEqual(queries, ["", null]);
    assert.deepEqual(errors, []);
}

(async () => {
    const browsers = process.argv.length > 3 ? process.argv.slice(3) : ["chromium", "firefox", "webkit"];
    for (const name of browsers) {
        const browser = await playwright[name].launch(name === "chromium" ? { args: ["--disable-gpu"] } : {});
        try {
            await check(browser);
            console.log(name, "local library checks passed");
        } finally {
            await browser.close();
        }
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
