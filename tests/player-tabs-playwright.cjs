// Run directly, without a server. Pass a word count to also report switching costs.
const { chromium } = require(process.env.PW || "playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const read = file => fs.readFileSync(__dirname + "/../web/" + file, "utf8");

(async () => {
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage({ viewport: { width: 390, height: 800 } });
        const errors = [];
        page.on("pageerror", error => errors.push(error.message));
        const css = read("player.css").replace(/\.\/assets\/fonts\/([\w-]+\.woff2)/g, (_, name) =>
            "data:font/woff2;base64," + fs.readFileSync(__dirname + "/../web/assets/fonts/" + name, "base64"));
        const html = `<!doctype html><style>${css}</style><main></main>
            <script type="module">${read("player.js")}
            window.player = createPlayer(document.querySelector("main"));</script>`;
        async function mount(target, memory) {
            await target.evaluate(value => {
                Object.defineProperty(navigator, "deviceMemory", { value });
            }, memory);
            await target.setContent(html);
            await target.waitForFunction(() => window.player);
        }
        await mount(page, 8);
        const count = Number(process.argv[2] || 2000);
        assert.ok(Number.isInteger(count) && count >= 2000 && count % 100 === 0, "Use a multiple of 100 ≥ 2000");
        const load = await page.evaluate(async count => {
            const audio = document.querySelector("audio");
            let now = 0;
            Object.defineProperty(audio, "currentTime", { get: () => now, set: time => now = time });
            audio.play = () => Promise.resolve();
            const text = "Hello and welcome to this week's show. We are hosting many guests who want to talk about the latest developments in technology today.".split(" ");
            const turns = Array.from({ length: count / 50 }, (_, i) => ({
                speaker: i % 3, speaker_name: ["Alice Doe", "John Smith", "Chris King"][i % 3],
                words: Array.from({ length: 50 }, (_, j) => {
                    const k = i * 50 + j;
                    return { start: k * .4, text: k === count / 2 ? "needle" : text[k % text.length] };
                }),
            }));
            const chapters = Array.from({ length: 50 }, (_, i) => ({
                title: "Topic " + i, startTime: i * count / 125, summary: "A summary of this part of the episode.",
            }));
            await document.fonts.ready;
            const start = performance.now();
            player.load({ turns, chapters, duration: count * .4, title: "Demo", src: "data:audio/wav;base64," });
            void document.body.offsetHeight;
            return performance.now() - start;
        }, count);
        const browse = page.locator("[data-id=browse]"), readTab = page.locator("[data-id=read]");
        const reader = page.locator(".reader"), search = page.getByRole("searchbox");
        const chapters = page.locator(".chapter-list button");
        const scroll = () => reader.evaluate(el => el.scrollTop);
        const visible = selector => reader.evaluate((pane, selector) => {
            const word = pane.querySelector(selector).getBoundingClientRect();
            const box = pane.getBoundingClientRect();
            return word.top >= box.top && word.bottom <= box.bottom;
        }, selector);
        assert.equal(await chapters.first().isVisible(), false);
        await search.fill("needle");
        const position = await scroll();
        assert.ok(position > 0 && await visible(".selected"));
        await browse.click();
        assert.equal(await browse.getAttribute("aria-pressed"), "true");
        assert.equal(await search.count(), 0);
        const retainedNow = () => page.locator(".transcript").evaluate(el => getComputedStyle(el).display !== "none");
        const retained = await retainedNow();
        assert.equal(await reader.evaluate(el => {
            el.focus();
            el.querySelector("button").focus();
            return el.closest("section").contains(document.activeElement);
        }), false);
        await readTab.click();
        assert.ok(Math.abs(await scroll() - position) < 2 && await visible(".selected"));
        await browse.click();
        await page.setViewportSize({ width: 704, height: 800 });
        assert.equal(await search.count(), 1);
        assert.ok(await chapters.first().isVisible());
        await page.setViewportSize({ width: 390, height: 800 });
        assert.equal(await search.count(), 0);
        async function checkJumpAndFollow(expire) {
            if (expire) await page.clock.fastForward(16000);
            await chapters.nth(40).press("Enter");
            assert.equal(await readTab.getAttribute("aria-pressed"), "true");
            assert.equal(await page.locator(".now").getAttribute("data-at"), String(count * .32));
            assert.ok(await visible(".now"));
            assert.equal(await page.locator("[data-id=follow]").getAttribute("aria-pressed"), "true");
            assert.equal(await page.locator(".selected").textContent(), "needle");
            await browse.click();
            assert.equal(await chapters.nth(40).getAttribute("aria-current"), "true");
            if (expire) await page.clock.fastForward(16000);
            await page.evaluate(() => {
                const audio = document.querySelector("audio");
                audio.currentTime = 4;
                audio.onseeked();
            });
            await readTab.click();
            assert.ok(await visible(".now"));
            assert.equal(await page.locator(".now").getAttribute("data-at"), "4");
        }
        await checkJumpAndFollow(false);
        assert.deepEqual(errors, []);
        if (process.argv[2]) {
            const costs = await page.evaluate(async () => {
                const root = document.querySelector("main");
                const browse = root.querySelector("[data-id=browse]"), read = root.querySelector("[data-id=read]");
                const buttons = root.querySelectorAll(".chapter-list button");
                const open = [], back = [], jump = [];
                async function time(button) {
                    await new Promise(requestAnimationFrame);
                    const start = performance.now();
                    button.click();
                    void root.offsetHeight;
                    return performance.now() - start;
                }
                for (let i = 0; i < 7; i++) {
                    open.push(await time(browse));
                    back.push(await time(read));
                    await time(browse);
                    jump.push(await time(buttons[i * 11 % buttons.length]));
                }
                const median = values => values.sort((a, b) => a - b)[3];
                return { open: median(open), back: median(back), jump: median(jump) };
            });
            console.log("Milliseconds through layout", { count, load, ...costs });
        }
        const supported = await page.evaluate(() =>
            CSS.supports("interactivity: inert") && CSS.supports("content-visibility: hidden"));
        assert.equal(retained, supported, "Keep the layout in narrow desktop windows");
        // Advance only after the benchmark so performance.now() stays real there.
        await page.clock.install();
        await search.fill("");
        await search.fill("needle");
        const beforeExpiry = await scroll();
        await browse.click();
        await page.clock.fastForward(10000);
        await readTab.click();
        await browse.click();
        await page.clock.fastForward(6000);
        assert.equal(await retainedNow(), supported, "A previous visit must not expire this one");
        await chapters.nth(40).focus();
        await page.clock.fastForward(10000);
        assert.equal(await retainedNow(), false);
        assert.equal(await search.count(), 0);
        assert.ok(await chapters.nth(40).evaluate(el => el === document.activeElement));
        await readTab.click();
        assert.equal(await search.inputValue(), "needle");
        assert.equal(await page.locator("[data-id=follow]").getAttribute("aria-pressed"), "false");
        assert.ok(Math.abs(await scroll() - beforeExpiry) < 2 && await visible(".selected"));

        await browse.click();
        assert.equal(await retainedNow(), supported, "Restore fast switching after a long visit");
        await checkJumpAndFollow(true);
        assert.deepEqual(errors, []);
        await page.context().close();
        if (supported) {
            // Use small fixtures for the memory and input-device policy, even during benchmarks.
            for (const [hasTouch, memory, keep] of [
                [true, 4, false], [true, 8, true], [true, undefined, false],
                [false, 4, false], [false, undefined, true],
            ]) {
                const device = await browser.newPage({ hasTouch, viewport: { width: 703, height: 800 } });
                await mount(device, memory);
                await device.locator("[data-id=browse]").click();
                assert.equal(await device.getByRole("searchbox").count(), 0);
                assert.equal(await device.locator(".transcript").evaluate(el => getComputedStyle(el).display !== "none"),
                    keep, `touch=${hasTouch}, deviceMemory=${memory}`);
                await device.locator("[data-id=read]").click();
                assert.equal(await device.getByRole("searchbox").count(), 1);
                await device.context().close();
            }
        }
        console.log("Mobile player tabs passed", browser.version());
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
