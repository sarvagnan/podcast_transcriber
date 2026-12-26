// Run against web/serve.py with Playwright and FFmpeg. No local files or edits are requested.
const assert = require("node:assert/strict");
const { execFileSync } = require("node:child_process");
const fs = require("node:fs/promises");
const { chromium } = require(process.env.PW || "playwright");

(async () => {
    const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname === "/");
    const { chapteredMP3, embeddedMetadata } = await import("../web/artwork.js");
    const mp3 = execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "anullsrc=d=8",
        "-f", "lavfi", "-i", "color=red:size=16x16:d=0.01", "-map", "0:a", "-map", "1:v",
        "-c:v", "png", "-disposition:v", "attached_pic", "-c:a", "libmp3lame", "-b:a", "48k", "-f", "mp3", "-"]);
    const chapters = [{ startTime: 0, title: "Embedded" }, { startTime: 5, title: "Closing" }];
    const file = await chapteredMP3(new Blob([mp3]), chapters, 8);
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage();
        const errors = [];
        let reconnect = false;
        page.on("pageerror", e => errors.push(e.message));
        await page.route("**/*", route => {
            const { origin, pathname } = new URL(route.request().url());
            if (origin !== base.origin || pathname.startsWith("/samples/")) {
                errors.push("Unexpected request " + pathname);
                return route.abort();
            }
            if (pathname === "/api/native") {
                const running = reconnect;
                reconnect = false;
                return route.fulfill({ json: {
                    enabled: running, job: { id: "first", title: "First", state: running ? "running" : "complete", stage: "speech" },
                    catalog: { speech: [{ id: "test", backend: "test" }], precision: [], diarization: [], adapters: [] },
                } });
            }
            if (pathname === "/api/samples") return route.fulfill({
                json: ["first", "second", "edited", "headers"].map(slug => ({ slug, label: slug, ready: true })),
            });
            if (pathname.startsWith("/api/episodes/")) {
                assert.equal(route.request().method(), "GET");
                const title = pathname.split("/").pop();
                const edits = title === "edited" ? {
                    names: [[0, "Renamed"]], texts: [[0, "Corrected"]],
                    chapters: [{ startTime: 0, title: "Saved", is_ad: false }],
                } : undefined;
                return route.fulfill({ json: { title, duration: 8, edits, native: title === "first", warnings: ["Warning"],
                    chapters: [{ startTime: 0, title: "Fallback" }],
                    turns: Array.from({ length: 40 }, (_, i) => ({
                        speaker: 0, start: i / 5, end: (i + 1) / 5,
                        words: [{ text: title + i, start: i / 5 }],
                    })) } });
            }
            return route.continue();
        });
        // Deliver the headers now and hold the body until the test releases it.
        await page.addInitScript(bytes => {
            const fetch = window.fetch;
            window.transfers = [];
            window.fetch = (url, options) => {
                if (!String(url).startsWith("/samples/")) return fetch(url, options);
                const body = new ReadableStream({ start(controller) {
                    controller.enqueue(Uint8Array.from(bytes.slice(0, 10)));
                    transfers.push({ signal: options.signal, controller, finish() {
                        controller.enqueue(Uint8Array.from(bytes.slice(10)));
                        controller.close();
                    } });
                } });
                const response = new Response(body, { headers: { "Content-Type": "audio/mpeg" } });
                if (url.includes("/headers/")) {
                    return new Promise(resolve => { transfers.at(-1).sendHeaders = () => resolve(response); });
                }
                return Promise.resolve(response);
            };
        }, Array.from(new Uint8Array(await file.arrayBuffer())));
        await page.goto(new URL("?episode=first", base).href);
        const leave = () => page.click('[data-id="tools"]');
        const open = async slug => {
            await page.selectOption("#sample-select", slug);
            await page.click("#open-saved");
        };
        // Hold the second ID3 read after the ten-byte header. The replacement's
        // parser runs normally, then we deliver the old tag (including artwork).
        const holdTag = async () => {
            await page.locator(".reader .voice").first().waitFor();
            await page.evaluate(() => {
                const read = Blob.prototype.arrayBuffer;
                let header = false;
                Blob.prototype.arrayBuffer = async function () {
                    if (!header) {
                        header = this.size === 10;
                        return read.call(this);
                    }
                    Blob.prototype.arrayBuffer = read;
                    const tag = await read.call(this);
                    await new Promise(resolve => { window.releaseTag = resolve; });
                    return tag;
                };
                transfers[0].finish();
            });
            await page.waitForFunction(() => !!window.releaseTag);
        };
        const releaseTag = () => page.evaluate(async () => {
            window.releaseTag();
            // Drain the old parser's promise chain before checking the replacement.
            await new Promise(resolve => requestAnimationFrame(resolve));
        });
        await page.getByText("first0", { exact: true }).first().waitFor();
        assert.equal(await page.textContent(".chapter-list b"), "Fallback");
        assert.ok(await page.isDisabled(".reader button[data-at]"));
        for (const name of ["play", "edit", "export"]) assert.ok(await page.isHidden('[data-id="' + name + '"]'));
        await page.click(".reader p [data-at]");
        await page.focus(".reader");
        await page.keyboard.press("Space");
        await page.keyboard.press("End");
        await page.fill(".find input", "first");
        await page.keyboard.press("Enter");
        assert.equal(await page.textContent(".reader .selected"), "first1");
        await page.keyboard.press("Shift+Enter");
        assert.equal(await page.textContent(".reader .selected"), "first0");
        await page.keyboard.press("Escape");
        assert.equal(await page.inputValue(".find input"), "");
        assert.ok(await page.isDisabled('[data-id="play"]'));
        assert.match(await page.textContent(".notice"), /Downloading audio/);
        assert.equal(await page.getAttribute("audio", "src"), null);
        const waitingForList = await page.locator("#open-saved").evaluate(el => el.hidden);
        await page.press('[data-id="tools"]', "Enter");
        const focusTarget = waitingForList ? "#sample-controls summary" : "#open-saved";
        assert.ok(await page.locator(focusTarget).evaluate(el => el === document.activeElement));
        await page.locator("#open-saved").waitFor();
        await open("second");
        await page.getByText("second0", { exact: true }).first().waitFor();
        assert.ok(await page.evaluate(() => transfers[0].signal.aborted));
        await page.evaluate(() => {
            transfers[0].finish(); // Even a late completion must not replace the new episode.
            transfers[1].controller.error(new Error("Disconnected"));
        });
        await page.locator(".notice").filter({ hasText: "failed" }).waitFor();
        assert.equal(await page.textContent("#player h1"), "second");
        assert.equal(await page.getAttribute("audio", "src"), null);
        await leave();
        assert.equal(await page.inputValue("#sample-select"), "second");
        await open("second");
        await page.fill(".find input", "second30");
        const selected = await page.waitForSelector(".reader .selected");
        await page.evaluate(() => transfers[2].finish());
        await page.waitForFunction(() => document.querySelector("audio").readyState >= 2);
        assert.ok(await selected.evaluate(el => el.isConnected && el.classList.contains("selected") &&
            el.getBoundingClientRect().top > el.closest(".reader").getBoundingClientRect().top));
        assert.equal(await page.textContent(".notice"), "Warning");
        await page.waitForFunction(() => document.querySelector(".identity img").naturalWidth === 16);
        assert.deepEqual(await page.locator(".chapter-list b").allTextContents(), chapters.map(c => c.title));
        assert.equal(await page.evaluate(() => transfers.length), 3);
        await page.context().setOffline(true);
        await page.evaluate(() => { document.querySelector("audio").muted = true; });
        await page.locator(".chapter-list button").last().click();
        await page.waitForFunction(() => document.querySelector("audio").currentTime > 5.1);
        await page.click('[data-id="play"]');
        await page.click('[data-id="export"]');
        const download = async kind => {
            const event = page.waitForEvent("download");
            await page.click('[data-file="' + kind + '"]');
            return fs.readFile(await (await event).path());
        };
        assert.match((await download("md")).toString(), /second30/);
        assert.match(JSON.parse(await download("json")).method, /embedded/);
        const exported = new Blob([await download("mp3")]);
        assert.deepEqual((await embeddedMetadata(exported)).chapters.map(c => c.title), chapters.map(c => c.title));
        assert.deepEqual(await exported.slice(-40000).arrayBuffer(), await file.slice(-40000).arrayBuffer());
        await page.context().setOffline(false);

        // A resumed native job must finish its cleanup before the next open owns the controls.
        reconnect = true;
        await page.goto(base.href);
        await holdTag();
        await leave();
        await page.locator("#native-progress").waitFor({ state: "hidden" });
        await open("edited");
        await page.waitForFunction(() => transfers.length === 2);
        await releaseTag();
        assert.ok(await page.locator("#sample-controls").evaluate(el => el.inert));
        assert.equal(await page.inputValue("#sample-select"), "edited");
        await page.evaluate(() => transfers[1].finish());
        await page.locator('[data-id="edit"]').waitFor();
        assert.equal(await page.textContent("#player h1"), "edited");

        // Another interrupted parse returns only after the replacement is playable.
        await page.goto(new URL("?episode=first", base).href);
        await holdTag();
        await leave();
        await open("second");
        await page.fill(".find input", "second30");
        await page.evaluate(() => transfers[1].finish());
        await page.waitForFunction(() => document.querySelector(".identity img").naturalWidth === 16 &&
            document.querySelector("audio").readyState >= 2);
        const session = () => page.evaluate(() => ({
            title: document.querySelector("#player h1").textContent,
            art: document.querySelector(".identity img").src,
            audio: document.querySelector("audio").src,
            hit: document.querySelector(".reader .selected")?.textContent,
            slug: document.querySelector("#sample-select").value,
            url: location.href,
        }));
        const current = await session();
        await releaseTag();
        assert.deepEqual(await session(), current);
        assert.equal(current.hit, "second30");
        assert.ok(await page.isEnabled('[data-id="play"]'));

        // A slow server can stall before sending even the MP3 headers.
        await page.goto(new URL("?episode=headers", base).href);
        await page.locator(".reader .voice").first().waitFor();
        await leave();
        await open("second");
        await page.fill(".find input", "second30");
        await page.evaluate(() => {
            transfers[0].sendHeaders();
            transfers[0].finish();
            transfers[1].finish();
        });
        await page.locator('[data-id="edit"]').waitFor();
        assert.equal(await page.textContent("#player h1"), "second");
        assert.equal(await page.textContent(".reader .selected"), "second30");

        await page.goto(new URL("?episode=edited", base).href);
        await page.waitForFunction(() => transfers.length === 1);
        assert.ok(await page.isHidden("#player"));
        await page.evaluate(() => transfers[0].finish());
        await page.locator('[data-id="edit"]').waitFor();
        assert.equal(await page.locator(".reader .voice").first().textContent(), "Renamed");
        assert.equal(await page.locator(".reader p").first().textContent(), "Corrected");
        assert.deepEqual(await page.locator(".chapter-list b").allTextContents(), ["Saved"]);
        await page.waitForFunction(() => document.querySelector(".identity img").naturalWidth === 16);
        const original = await session();
        await leave();
        await page.locator("#sample-controls summary").click();
        await open("first");
        await page.waitForFunction(() => transfers.length === 2);
        await page.evaluate(() => transfers[1].controller.error(new Error("Disconnected")));
        await page.click("#return-player");
        assert.equal(await page.locator(".reader p").first().textContent(), "Corrected");
        assert.deepEqual(await session(), { ...original, slug: "first" });
        assert.deepEqual(errors, []);
        console.log("Saved episode reading, switching, retry, offline playback, exports and edits passed.");
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
