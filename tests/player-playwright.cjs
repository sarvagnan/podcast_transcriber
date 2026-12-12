// Exercise both mounts without downloading models or contacting a publisher.
const { chromium } = require(process.env.PW || "playwright");
const assert = require("node:assert/strict");

(async () => {
    const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname.endsWith("/"));
    const browser = await chromium.launch();
    try {
        const page = await browser.newPage();
        const errors = [], requests = [];
        page.on("pageerror", error => errors.push(error.message));
        page.setDefaultTimeout(5000);
        await page.route("**/*", async route => {
            const request = route.request();
            const url = new URL(request.url());
            if (url.origin !== base.origin || !url.pathname.startsWith(base.pathname)) {
                errors.push("Unexpected request to " + url.pathname);
                return route.abort();
            }
            const path = url.pathname.slice(base.pathname.length);
            if (path === "api/samples" && base.pathname === "/") return route.fulfill({ json: [] });
            if (path === "api/rss" || path === "api/audio") {
                requests.push([request.method(), path, request.postDataJSON().url]);
                if (path === "api/audio") return route.fulfill({ status: 422, json: { error: "Test audio unavailable." } });
                return route.fulfill({
                    headers: { "X-Feed-URL": encodeURIComponent("https://show.example/podcast/feed.xml") },
                    contentType: "application/xml",
                    body: '<rss version="2.0"><channel><title>A podcast</title><item><title>First show</title>' +
                        '<enclosure type="audio/mpeg" url="episode.mp3"/></item></channel></rss>',
                });
            }
            return route.continue();
        });
        await page.goto(base.href);
        assert.equal(await page.evaluate(() => window.crossOriginIsolated), true);
        await page.fill("#rss-url", "https://show.example/rss");
        await page.press("#rss-url", "Enter");
        await page.getByRole("button", { name: /First show/ }).click();
        await page.getByText(/Test audio unavailable/).waitFor();
        assert.deepEqual(requests, [
            ["POST", "api/rss", "https://show.example/rss"],
            ["POST", "api/audio", "https://show.example/podcast/episode.mp3"],
        ]);
        assert.deepEqual(errors, []);
        console.log("Player feed and episode selection passed at " + base.pathname);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
