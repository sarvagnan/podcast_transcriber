import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { createEarlyAdChecks, verifyAdWindows } from "../web/ad_verification.js";
import {
    adsFromPublishedChapters,
    createAdScanner,
    mergeVerifiedAds,
    publishedChapterAdSponsor,
    tagTurnsAndChaptersWithAds,
} from "../web/ads.js";

const windows = ["first", "second", "last"].map((prompt, i) =>
    ({ prompt, startId: i * 10, endId: i * 10 + 9 }));
const none = { verdict: "editorial_content", ads: [] };
function ad(start_id, end_id, sponsor) {
    return { start_id, end_id, ad_type: "dai_ad", sponsor };
}

test("a truncated ad check retries only that excerpt with a larger, shorter-format reply", async () => {
    const requests = [];
    const result = await verifyAdWindows(windows, async (prompt, format) => {
        requests.push({ prompt, format });
        if (prompt !== "second") return none;
        if (requests.length === 2) return JSON.parse('{"verdict":"external_ad","explanation":"cut');
        return { verdict: "external_ad", ads: [ad(0, 1, "One"), ad(2, 4, "Two"), ad(5, 8, "Three")] };
    }, () => {});
    assert.deepEqual(requests.map(r => r.prompt), ["first", "second", "second", "last"]);
    assert.ok(requests[2].format.tokens > requests[1].format.tokens);
    assert.equal(JSON.parse(requests[2].format.schema).properties.explanation, undefined);
    assert.deepEqual(result.rawAds.map(a => [a.start_id, a.end_id]), [[10,11],[12,14],[15,18]]);
    assert.deepEqual(result.failedAdWindows, []);
});

test("an unchecked candidate is reported and the following ads survive", async () => {
    const messages = [];
    const result = await verifyAdWindows(windows, async prompt => {
        if (prompt === "first") throw new Error("Model reply reached its limit");
        if (prompt === "second") return { verdict: "external_ad", ads: [ad(0, 2, "Bad"), ad(4, 11, "Invalid")] };
        return { verdict: "external_ad", ads: [ad(0, 4, "Good")] };
    }, m => messages.push(m));
    assert.deepEqual(result.failedAdWindows, [1, 2]);
    assert.deepEqual(result.rawAds.map(a => a.sponsor), ["Good"]);
    assert.equal(messages.filter(m => m.type === "ad_progress").length, 5);
});

function sentences(lines) {
    return lines.map((text, i) => ({ text, start: i * 10, end: (i + 1) * 10 }));
}

test("adjacent sponsor reads stay separate when a prediction starts inside the following read", () => {
    const transcript = sentences([
        "Support for the show comes from Redbird.", "Try Redbird today.",
        "Support for Weekly comes from Bluebird.", "Here's the offer.", "No deposit required.",
        "Support for Weekly comes from Greenbird.", "Start today.", "Visit Greenbird.com to try it.",
    ]);
    const proposals = [ad(0, 1, "Redbird"), ad(5, 6, "Bluebird"), ad(6, 7, "Greenbird")];
    const results = mergeVerifiedAds(proposals.map(a => ({...a, ad_type: "sponsor_read"})),
        transcript, [{ name: "Greenbird" }, { name: "Bluebird" }]);
    assert.deepEqual(results.map(a => [a.sponsor, a.start, a.end]), [
        ["Redbird", 0, 20], ["Bluebird", 20, 50], ["Greenbird", 50, 80],
    ]);
});

test("a partial word match cannot turn an editorial product discussion into a credited ad", () => {
    const source = [{...ad(0, 1, "Acme"), ad_type: "sponsor_read"}];
    const credits = [{name: "Framer"}];
    assert.deepEqual(mergeVerifiedAds(source, sentences([
        "I saw frame drops on the Acme.", "It was pretty disappointing.",
    ]), credits), []);
    const actual = mergeVerifiedAds(source, sentences([
        "Sponsored by Acme.", "Use code weekly for a free trial.",
    ]), credits);
    assert.equal(actual[0].sponsor, "Acme");
});

test("the partial scan excludes open turns and requires two minutes of trailing audio", () => {
    const scanner = createAdScanner(null, 1800);
    const turns = Array.from({ length: 10 }, (_, i) => ({
        speaker: 0, start: i * 10, end: i * 10 + 8,
        text: i === 0 || i === 9 ? "Sponsored by Redbird." : "Regular news.",
    }));
    const [first] = scanner.final(turns.slice(0, -1)).prompts;
    assert.ok(first);
    assert.deepEqual(scanner.partial(turns, 150), []);
    assert.deepEqual(scanner.partial(turns, 480), [first]);
    assert.notDeepEqual(scanner.final(turns).prompts, [first]);
});

function speechClock(early) {
    let at = 0;
    return (...durations) => {
        for (const ms of durations) early.update(null, at += ms);
    };
}

test("only successful exact matches survive, including non-ads and mapped offsets", async () => {
    const early = createEarlyAdChecks();
    const calls = [];
    const tick = speechClock(early);
    const work = early.run(async prompt => {
        calls.push(prompt);
        if (prompt === "first") return none;
        if (prompt === "second") return { verdict: "external_ad", ads: [ad(1, 3, "A")] };
        throw new Error("bad reply");
    }, ({msg}) => {
        if (msg.includes("deferred")) early.finish();
        else if (msg.includes("complete")) queueMicrotask(() => tick(100, 100));
    });
    early.update([...windows], 0);
    tick(100, 100, 100, 100, 100);
    const {cache, earlyAdAttempts} = await work;
    assert.equal(earlyAdAttempts, 3);
    const final = [...windows, {...windows[1], prompt: "changed"}, {...windows[1], startId: 30, endId: 39}];
    const checked = await verifyAdWindows(final, async prompt => { calls.push(prompt); return none; }, () => {}, cache);
    assert.deepEqual(calls, ["first", "second", "last", "last", "changed", "second"]);
    assert.deepEqual(checked.rawAds.map(a => [a.start_id, a.end_id]), [[11, 13]]);
    assert.equal(checked.reusedAdWindows, 2);
    assert.deepEqual(checked.failedAdWindows, []);
});

test("new snapshots supersede the queue and final input stops it after the in-flight request", async () => {
    const early = createEarlyAdChecks();
    const calls = [];
    early.update([...windows]);
    const tick = speechClock(early);
    const work = early.run(async prompt => {
        calls.push(prompt);
        if (prompt === "first") early.update([windows[0], windows[2], windows[1]]);
        else early.finish();
        return none;
    }, () => {});
    tick(0, 100, 100, 100, 100, 100);
    await new Promise(resolve => setImmediate(resolve));
    tick(200, 200);
    const result = await work;
    assert.equal(result.maxSlowdown, 2);
    assert.deepEqual(calls, ["first", "last"]);
    assert.equal(result.cache.size, 2);
});

test("five clean chunks gate a probe and slow speech stops the queue without losing the result", async () => {
    const early = createEarlyAdChecks();
    const tick = speechClock(early), calls = [];
    const response = Promise.withResolvers();
    early.update(windows);
    tick(0, 10, 10, 10, 10, 10); // Worker is still naming speakers.
    const work = early.run(prompt => {
        calls.push(prompt);
        return response.promise;
    }, () => {});
    tick(1000, 100, 100, 900, 100);
    await Promise.resolve();
    assert.deepEqual(calls, []);
    tick(100);
    await Promise.resolve();
    assert.deepEqual(calls, ["first"]);
    tick(300, 150);
    early.update(windows);
    response.resolve(none);
    const result = await work;
    assert.equal(result.maxSlowdown, 2.25);
    assert.equal(result.yieldToSpeech, true);
    assert.equal(result.earlyAdAttempts, 1);
    const final = await verifyAdWindows(windows, async prompt => {
        calls.push(prompt);
        return none;
    }, () => {}, result.cache);
    assert.equal(final.reusedAdWindows, 1);
    assert.deepEqual(calls, ["first", "second", "last"]);
});

test("final input or the audio cutoff can close the queue during calibration", async () => {
    for (const cutoff of [false, true]) {
        const early = createEarlyAdChecks();
        const work = early.run(() => assert.fail("unexpected check"), () => {});
        early.update(windows, 0);
        if (cutoff) {
            early.update([]);
            speechClock(early)(100, 100, 100, 100, 100);
            await Promise.resolve();
        }
        early.finish();
        assert.equal((await work).earlyAdAttempts, 0);
    }
});

test("published chapter titles deterministically identify sponsor and ad chapters without editorial false positives", () => {
    const matched = [
        ["Sponsor: Zocdoc", "Zocdoc"],
        ["Sponsor: Aura Frames (code ATP)", "Aura Frames"],
        ["Sponsor 1: Base44", "Base44"],
        ["Ad: BetterHelp", "BetterHelp"],
        ["Ad — Squarespace", "Squarespace"],
        ["[Ad] Notion", "Notion"],
        ["Linear (Sponsor)", "Linear"],
        ["Sponsored by Anthropic", "Anthropic"],
        ["Sponsor Break", ""],
        ["Ad Break 2", ""],
        ["Advertisement", ""],
    ];
    for (const [title, expected] of matched) {
        assert.equal(publishedChapterAdSponsor(title), expected, title);
    }
    const editorial = [
        "Casey’s stressed",
        "ATP gift memberships",
        "Apple, apps, and agents",
        "Ad-free feed",
        "Ad-supported tier",
        "Advertising on the web",
        "Ad blockers in Safari",
        "Sponsoring open source",
        "Google Ads antitrust",
        "Ending theme",
    ];
    for (const title of editorial) {
        assert.equal(publishedChapterAdSponsor(title), null, title);
    }

    const chapters = [
        { startTime: 0, title: "Intro" },
        { startTime: 100, title: "Sponsor: Zocdoc" },
        { startTime: 220, title: "Apple, apps, and agents" },
        { startTime: 500, title: "Sponsor: Aura Frames (code ATP)" },
    ];
    const ads = adsFromPublishedChapters(chapters, 620);
    assert.deepEqual(ads.map(a => [a.start, a.end, a.sponsor]), [
        [100, 220, "Zocdoc"],
        [500, 620, "Aura Frames"],
    ]);

    const turns = [
        { speaker: 0, start: 10, end: 90, text: "Opening" },
        { speaker: 0, start: 102, end: 218, text: "Zocdoc read" },
        { speaker: 1, start: 230, end: 490, text: "Editorial about Claude" },
        { speaker: 0, start: 505, end: 615, text: "Aura Frames read" },
    ];
    tagTurnsAndChaptersWithAds(turns, chapters, ads, 620);
    assert.deepEqual(chapters.map(c => !!c.is_ad), [false, true, false, true]);
    assert.equal(chapters[1].ad_sponsor, "Zocdoc");
    assert.equal(chapters[3].ad_sponsor, "Aura Frames");
    assert.deepEqual(turns.map(t => !!t.is_ad), [false, true, false, true]);
});

test("browser external ad detection is unchecked by default while published chapter ads stay automatic", () => {
    const html = fs.readFileSync(new URL("../web/index.html", import.meta.url), "utf8");
    const app = fs.readFileSync(new URL("../web/app.js", import.meta.url), "utf8");
    const checkbox = html.match(/<input[^>]*id="enable-ads"[^>]*>/);
    assert.ok(checkbox, "expected #enable-ads checkbox in web/index.html");
    assert.doesNotMatch(checkbox[0], /\bchecked\b/);
    assert.match(app, /const chapterAds = !!state\.chapterSource;/);
});
