// Run from the repo root with node tests/viewer-playwright.cjs.
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require(process.env.PW || "playwright");

function buildViewer(dir, count) {
    const segments = Array.from({length: count}, (_, i) => ({
        speaker: i % 2, start: 2 * i, end: 2 * i + 1.25,
    }));
    const inputs = {
        transcript: {audio_seconds: 7000, words: []},
        diarization: {segments, talk_time_seconds: {0: count * .625, 1: count * .625}},
        combined: {turns: segments.slice(0, 81).map(s => ({...s, text: "A & <B>"}))},
        corrected: {}, edits: {},
    };
    const out = path.join(dir, count + ".html");
    const args = ["pipeline/build_viewer.py", "--out", out];
    for (const [key, data] of Object.entries(inputs)) {
        const file = path.join(dir, key + ".json");
        fs.writeFileSync(file, JSON.stringify(data));
        args.push("--" + key, file);
    }
    execFileSync("python3", args);
    return pathToFileURL(out).href;
}

async function main() {
    const browser = await chromium.launch({channel: process.env.PW_CHANNEL});
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "viewer-"));
    try {
        const page = await browser.newPage();
        const errors = [];
        page.on("pageerror", e => errors.push(e.message));
        await page.context().setOffline(true);
        await page.goto(buildViewer(dir, 362));
        const rows = page.locator("tbody tr");
        const more = page.locator("#load-more");
        const diarization = page.locator('[data-tab="diarization"]');
        await diarization.click();
        assert.equal(await rows.count(), 80);
        assert.equal(await more.textContent(), "Show more (80 of 362 segments)");
        const first = await rows.first().elementHandle();
        const bar = await page.locator(".timeline-seg").first().elementHandle();
        const pane = page.locator(".scroll-pane");
        const pos = await pane.evaluate(el => {
            el.scrollTop = el.scrollHeight;
            return el.scrollTop;
        });
        assert.ok(pos > 0);
        await more.click();
        assert.equal(await rows.count(), 180);
        assert.equal(await pane.evaluate(el => el.scrollTop), pos);
        assert.ok(await first.evaluate(el => el === document.querySelector("tbody tr")));
        assert.ok(await bar.evaluate(el => el === document.querySelector(".timeline-seg")));

        await page.setViewportSize({width: 390, height: 800});
        await page.locator('[data-spk="1"]').click();
        assert.equal(await more.textContent(), "Show more (80 of 181 segments)");
        assert.equal(await pane.evaluate(el => el.scrollTop), 0);
        await more.click();
        assert.equal(await more.textContent(), "Show more (180 of 181 segments)");
        await more.click();
        assert.equal(await more.count(), 0);
        assert.equal(await rows.count(), 181);
        assert.deepEqual((await rows.last().locator("td").allTextContents()).map(s => s.trim()),
            ["181", "Speaker 1", "0:12:02 (722.00s)", "0:12:03 (723.25s)", "1.25s"]);
        assert.equal(await rows.locator(".spk-1").count(), 181);
        assert.deepEqual(await rows.locator("td:first-child").allTextContents(),
            Array.from({length: 181}, (_, i) => String(i + 1)));

        await page.locator('[data-spk="all"]').click();
        assert.equal(await rows.count(), 80);
        await more.click();
        await page.locator('[data-tab="combined"]').click();
        await more.click();
        assert.equal(await page.locator(".turn").count(), 81);
        assert.equal(await page.locator(".turn-text").last().textContent(), "A & <B>");
        await diarization.click();
        assert.equal(await rows.count(), 80);
        await page.goto(buildViewer(dir, 0));
        await diarization.click();
        assert.equal(await rows.count(), 0);
        assert.equal(await more.count(), 0);
        assert.deepEqual(errors, []);
        console.log("Viewer pagination passed");
    } finally {
        await browser.close();
        fs.rmSync(dir, {recursive: true, force: true});
    }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
