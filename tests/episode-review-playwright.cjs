// Run with the loopback review server. Keep publisher requests offline.
const { chromium } = require(process.env.PW || "playwright");
const assert = require("node:assert/strict");
const url = "http://127.0.0.1:18767/";
(async () => {
  const browser = await chromium.launch({ args: ["--mute-audio"] });
  try {
    const page = await browser.newPage({ viewport: { width: 1080, height: 830 } });
    const errors = [];
    page.on("pageerror", (err) => errors.push(err.message));
    page.setDefaultTimeout(5000);
    await page.route("**/publisher/*", (route) => route.fulfill({ status: 503, body: "Unavailable" }));
    await page.goto(url);
    const count = await page.locator(".row").count();
    assert.ok(count > 0);
    console.log("Rows", count);
    const details = await page.evaluate(async () => {
      let passages = 0,
        chapters = 0;
      for (const r of rows) {
        const d = await new Response(
          new Blob([Uint8Array.from(atob(payload[r.id]), (c) => c.charCodeAt(0))])
            .stream()
            .pipeThrough(new DecompressionStream("gzip")),
        ).json();
        if (
          !d.original.lines.length ||
          !d.chapters.length ||
          d.chapters.some(([t, name]) => !Number.isFinite(t) || !name)
        )
          throw Error(r.id);
        const edition = d.recovered || d.original;
        const names = d.checkedNames || edition.names;
        const ids = [...new Set(edition.lines.map(([, id]) => id).filter(id => id >= 0))];
        const labels = ids.map(id => (names[id] || "Speaker " + id).toLowerCase().trim());
        if (new Set(labels).size !== labels.length) throw Error("Duplicate label in " + r.id);
        const missing = ids.filter(id => !names[id] || names[id] === "Speaker " + id);
        if (missing.length !== r.missing) throw Error("Incorrect missing name count in " + r.id);
        if (r.review && !edition.lines.some(line => line[0] === r.review.time))
          throw Error("Stale review link in " + r.id);
        passages += d.original.lines.length;
        chapters += d.chapters.length;
      }
      return { passages, chapters };
    });
    console.log(details);
    const shot = process.env.REVIEW_SCREENSHOTS;
    if (shot) await page.screenshot({ path: shot + "/episodes.png" });
    await page.goto(url + "#missing");
    await page.locator("#coverage").waitFor();
    const queues = await page.evaluate(() => {
      const ids = new Set(rows.filter(r => r.missing).map(r => [r.id, ...r.also].sort()[0]));
      const list = rows.filter(r => r.reviewMissing);
      return { total: ids.size, none: list.filter(r => r.missing === r.voices).length };
    });
    assert.equal(await page.locator(".row").count(), queues.total);
    await page.locator("#coverage").selectOption("unnamed");
    assert.equal(await page.locator(".row").count(), queues.none);
    assert.ok(page.url().endsWith("#unnamed"));
    await page.goto(url + "#partial");
    await page.locator('a[href="#web-16"]').waitFor();
    assert.equal(await page.locator(".row").count(), queues.total - queues.none);
    await page.locator('a[href="#web-16"]').click();
    await page.locator("#voice").waitFor();
    assert.match(await page.locator("#voice").textContent(), /Matt Kosinski.*Bruce Schneier/);
    if (await page.locator("#reviewJump").count()) {
      await page.locator("#reviewJump").click();
      assert.match(await page.locator(".line.active").textContent(), /Bruce Schneier/);
    }
    await page.locator(".back").click();
    await page.locator("#coverage").waitFor();
    assert.equal(await page.locator("#coverage").inputValue(), "partial");
    await page.locator("#reset").click();
    await page.locator("#query").fill("Hormazd Sorabjee");
    await page.locator('a[href="#web-01"]').click();
    await page.locator("#switch").waitFor();
    const labels = () => page.locator("#voice option").allTextContents();
    assert.deepEqual(await labels(), ["All speakers", "Hormazd Sorabjee · 0", "Ketan Thakkar · 1"]);
    const originalLine = await page.locator("#t0 time").textContent();
    await page.locator("#switch").click();
    assert.deepEqual(await labels(), ["All speakers", "Autocar India · 0", "Ketan Thakur · 1"]);
    await page.locator("#compare").click();
    assert.equal(await page.locator("#t0 time").textContent(), originalLine);
    assert.match(await page.locator("#t0 b").textContent(), /Hormazd Sorabjee/);
    await page.locator(".back").click();
    await page.locator("#reset").click();
    await page.locator('[data-tab="Original duplicates"]').click();
    await page.locator('a[href="#web-50"]').click();
    await page.locator("#switch").waitFor();
    assert.match(await page.locator("#conflicts").textContent(), /John Siracusa.*voices 2 and 3.*Voice 2 now/);
    assert.deepEqual((await labels()).slice(-2), ["John Siracusa · 2", "Speaker 3"]);
    await page.locator("#switch").click();
    assert.deepEqual((await labels()).slice(-2), ["John Siracusa · 2", "John Siracusa · 3"]);
    await page.locator(".back").click();
    await page.locator("#reset").click();
    await page.locator("#query").fill("Nekias Duncan");
    await page.locator('a[href="#web-07"]').click();
    await page.locator("#switch").waitFor();
    assert.deepEqual(await labels(), ["All speakers", "Nekias Duncan · 0", "Steve Jones · 1"]);
    await page.locator("#switch").click();
    assert.match((await labels())[1], /Yahoo Sports/);
    await page.locator(".back").click();
    await page.locator("#query").fill("Florence Ion");
    await page.locator('a[href="#web-41"]').click();
    await page.locator("#loadAudio").click();
    await page.getByText("Retry publisher audio").waitFor();
    await page.locator("#chapters button").last().click();
    await page.locator(".line.active").waitFor();
    await page.locator("#search").fill("the");
    assert.ok((await page.locator("mark").count()) > 0);
    await page.locator(".bar a").click();
    await page.locator("#reset").click();
    await page.locator('[data-tab="Recovered"]').click();
    assert.equal(await page.locator(".row").count(), 5);
    await page.locator('a[href="#analogue"]').click();
    await page.locator("#voice").waitFor();
    assert.deepEqual(await labels(), ["All speakers", "Casey Liss · 0", "Myke Hurley · 1"]);
    assert.match(await page.locator("#version").textContent(), /Names inferred/);
    await page.locator("#focus").click();
    await page.waitForFunction(
      () =>
        document.querySelector("audio")?.currentTime > 3128.05 &&
        !document.querySelector("audio").paused,
    );
    await page.locator("audio").evaluate((a) => a.pause());
    await page.locator("#compare").click();
    assert.match(await page.locator("#version").textContent(), /Original/);
    await page.locator("#compare").click();
    assert.match(await page.locator("#version").textContent(), /Recovered/);
    await page.locator("#voice").selectOption({ index: 1 });
    assert.ok((await page.locator(".line").count()) > 0);
    await page.setViewportSize({ width: 390, height: 820 });
    await page.evaluate(() => scrollTo(0, 0));
    assert.equal(await page.locator("#notice").textContent(), "");
    if (shot) await page.screenshot({ path: shot + "/episode-mobile.png" });
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    await page.locator(".back").click();
    await page.locator("#reset").click();
    assert.equal(await page.locator(".row").count(), count);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    console.log("Review checks passed");
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
