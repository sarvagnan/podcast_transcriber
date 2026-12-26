const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { after, before, test } = require("node:test");
const { chromium } = require(process.env.PW || "playwright");

let browser, page;
before(async () => {
    browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    page = await browser.newPage();
    const source = readFileSync(join(__dirname, "../web/rss.js"), "base64");
    await page.evaluate(async url => { window.rss = await import(url); }, "data:text/javascript;base64," + source);
});
after(async () => { await browser?.close(); });

test("episode contexts clean notes on demand and isolate people and private URLs", async () => {
    const result = await page.evaluate(() => {
        const xml = `<rss xmlns:itunes="urn:itunes" xmlns:podcast="urn:podcast"><channel>
            <title>News — Private to Subscriber</title>
            <item><title>Today</title><author>Fallback</author><itunes:author> Studio </itunes:author>
                <podcast:person role="co-host">Ada</podcast:person>
                <podcast:person role="Guest"> Lee </podcast:person>
                <podcast:person role="editor">Pat</podcast:person>
                <enclosure url="audio.mp3?token=private" type="audio/mpeg"/>
                <description><![CDATA[<p>One &amp; two</p>]]></description>
            </item></channel></rss>`;
        // HTML entity decoding creates a div. Parsing the episode list should skip it.
        const create = document.createElement;
        let divs = 0;
        document.createElement = function (tag, ...args) {
            if (tag === "div") divs++;
            return create.call(this, tag, ...args);
        };
        try {
            const [item] = rss.parsePodcastFeed(xml, "https://example.org/").episodes;
            const before = divs;
            const first = item.context();
            first.episode.people[0].name = "Changed";
            first.episode.people.pop();
            return { before, divs, audio: item.audio, context: item.context() };
        } finally { document.createElement = create; }
    });
    assert.equal(result.before, 0);
    assert.equal(result.divs, 1);
    assert.equal(result.audio, "https://example.org/audio.mp3?token=private");
    assert.equal(result.context.show.title, "News");
    assert.doesNotMatch(JSON.stringify(result.context), /token=private/);
    assert.equal(result.context.episode.author, "Studio");
    assert.deepEqual(result.context.episode.people, [{ name: "Ada", role: "host" }, { name: "Lee", role: "guest" }]);
    assert.equal(result.context.episode.show_notes, "One & two");
});

test("invalid XML, missing channels and empty feeds are rejected", async () => {
    for (const [xml, error] of [
        ["<rss><channel></rss>", /invalid XML/],
        ["<rss/>", /isn’t a podcast RSS feed/],
        ["<rss><channel/></rss>", /no episodes/],
    ]) {
        await assert.rejects(page.evaluate(text => rss.parsePodcastFeed(text), xml), error);
    }
});

test("keeping episode contexts alive releases the parsed XML document", async () => {
    const cdp = await page.context().newCDPSession(page);
    async function liveNodes() {
        await cdp.send("HeapProfiler.collectGarbage");
        return (await cdp.send("Memory.getDOMCounters")).nodes;
    }
    const before = await liveNodes();
    await page.evaluate(() => {
        const item = "<item><author>Studio</author><description>Notes</description></item>";
        window.feed = rss.parsePodcastFeed("<rss><channel>" + item.repeat(500) + "</channel></rss>");
    });
    const extra = await liveNodes() - before;
    // Allow incidental browser nodes, well below even one retained node per item.
    assert.ok(extra < 50, `retained ${extra} extra DOM nodes`);
    assert.equal(await page.evaluate(() => feed.episodes[499].context().episode.author), "Studio");
});
