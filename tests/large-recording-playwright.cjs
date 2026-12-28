// Run with node tests/large-recording-playwright.cjs and Playwright WebKit installed.
// Use synthetic bytes to exercise the large File read without models or media.
const assert = require("node:assert/strict");
const path = require("node:path");
const { webkit } = require(process.env.PW || "playwright");

(async () => {
    const browser = await webkit.launch({ executablePath: process.env.PW_WEBKIT_EXECUTABLE });
    try {
        const page = await browser.newPage();
        const errors = [];
        page.on("pageerror", error => errors.push(error.message));
        page.on("console", message => {
            if (message.type() === "error") errors.push(message.text());
        });
        await page.route("http://localhost/**", route => {
            const { pathname } = new URL(route.request().url());
            if (pathname === "/") return route.fulfill({ contentType: "text/html", body: "<!doctype html>" });
            return route.fulfill({ contentType: "text/javascript", path: path.join(__dirname, "../web", pathname) });
        });
        await page.goto("http://localhost/");
        const result = await page.evaluate(async () => {
            const { prepareAudio } = await import("./startup.js");
            const source = new Uint8Array(100 * 1024 ** 2 + 1);
            source[0] = 23;
            source[source.length - 1] = 42;
            const file = new File([source], "episode.mp3", { type: "audio/mpeg" });
            const { dec } = await prepareAudio(file, {
                browser: {},
                decode(buffer) {
                    const bytes = new Uint8Array(buffer);
                    return [bytes.length, bytes[0], bytes.at(-1)];
                },
            });
            return dec;
        });
        assert.deepEqual(result, [100 * 1024 ** 2 + 1, 23, 42]);
        // A caught arrayBuffer rejection can still emit both of these events.
        assert.deepEqual(errors, []);
        console.log("Large recording read passed without WebKit page or console errors");
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
