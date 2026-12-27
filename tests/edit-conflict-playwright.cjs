// Run against a disposable local native episode. The first speaker is renamed.
const { chromium } = require(process.env.PW || "playwright");
const assert = require("node:assert/strict");

(async () => {
    const url = new URL(process.argv[2]);
    assert.ok(["localhost", "127.0.0.1"].includes(url.hostname));
    assert.match(url.searchParams.get("episode"), /^native-[0-9a-f]{32}$/);
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const errors = [];
        async function open() {
            const page = await browser.newPage();
            page.on("pageerror", e => errors.push(e.message));
            await page.route("**/*", r => new URL(r.request().url()).origin === url.origin ? r.continue() : r.abort());
            await page.goto(url.href);
            await page.click('[data-id="edit"]');
            return page;
        }
        const voice = page => page.locator(".reader .voice").first();
        async function rename(page, name) {
            await voice(page).click();
            await page.fill(".rename", name);
            await page.press(".rename", "Enter");
        }
        async function save(page, status) {
            const response = page.waitForResponse(r => r.url().endsWith("/edits"));
            await page.click(".edit-controls .save");
            assert.equal((await response).status(), status);
            if (status === 200) await page.waitForSelector('[data-id="edit"]');
            else await page.waitForSelector(".edit-error:not(:empty)");
        }
        const first = await open(), stale = await open();
        await rename(stale, "My draft");
        await rename(first, "New name");
        await first.route("**/edits", r => r.fulfill({ status: 500 }), { times: 1 });
        await save(first, 500);
        assert.match(await first.textContent(".edit-error"), /try again/i);
        assert.equal(await voice(first).textContent(), "New name");
        await save(first, 200);
        await first.click('[data-id="edit"]');
        await rename(first, "Latest name");
        await save(first, 200);
        await save(stale, 409);
        assert.match(await stale.textContent(".edit-error"), /draft.*copy.*reload/i);
        assert.equal(await voice(stale).textContent(), "My draft");
        await rename(stale, "Still editable");
        await save(stale, 409);
        assert.equal(await voice(stale).textContent(), "Still editable");
        await first.reload();
        assert.equal(await voice(first).textContent(), "Latest name");
        // Two changes in one event loop turn must use successive versions.
        await first.click('[data-id="tools"]');
        const replies = ["Quick one", "Quick two"].map(name => first.waitForResponse(r =>
            r.url().endsWith("/edits") && r.request().postDataJSON().names[0][1] === name));
        await first.locator("#speakers-list .sp-input").first().evaluate(input => {
            for (const name of ["Quick one", "Quick two"]) {
                input.value = name;
                input.dispatchEvent(new Event("input", { bubbles: true }));
                input.dispatchEvent(new Event("change", { bubbles: true }));
            }
        });
        assert.deepEqual((await Promise.all(replies)).map(r => r.status()), [200, 200]);
        await first.reload();
        assert.equal(await voice(first).textContent(), "Quick two");
        assert.deepEqual(errors, []);
        console.log("Two-client save conflict, retry and draft preservation passed", browser.version());
    } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
