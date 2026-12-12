import assert from "node:assert/strict";
import test from "node:test";
import { verifyAdWindows } from "../web/ad_verification.js";
import { mergeVerifiedAds } from "../web/ads.js";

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
