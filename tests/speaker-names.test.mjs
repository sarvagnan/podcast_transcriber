import test from "node:test";
import cases from "./speaker-cases.json" with { type: "json" };
import assert from "node:assert/strict";
import { speakerCandidates, resolveSpeakerName, resolveSpeakers } from "../web/speaker_names.js";
import { identifySpeakersInBrowser } from "../web/speaker_id.js";
import { compactSpeakerPrompt } from "../web/speaker_prompts.js";

test("a saved private feed title cannot supply a subscriber or show name as a speaker", () => {
    const context = { show: { title: "Show Plus — Private to Alex Smith", author: "Show Plus" } };
    assert.deepEqual(speakerCandidates(context), []);
    assert.doesNotMatch(compactSpeakerPrompt(context, [], []), /Alex Smith/);
    const rows = [{ id: 0, name: "Alex Smith", role: "host", evidence: -1 }];
    const turns = [{ speaker: 0, text: "Hello." }, { speaker: 0, text: "Welcome back." }];
    assert.equal(resolveSpeakers(rows, [], turns, context)[0].name, "Speaker 0");
});

const material = {
    show: { title: "Material", author: "Relay", description: "Hosted by Andy Ihnatko and Florence Ion." },
    episode: { title: "597: Slot Machine Effect", author: "Andy Ihnatko and Florence Ion" },
};
const hosts = [
    { name: "Andy Ihnatko", role: "host" },
    { name: "Florence Ion", role: "host" },
];

test("Material uses the episode credits once, without treating Relay as a person", () => {
    assert.deepEqual(speakerCandidates(material), hosts);
    assert.deepEqual(speakerCandidates({ show: material.show }), hosts);
    assert.deepEqual(speakerCandidates({ show: { author: "The Ringer" } }), []);
    assert.deepEqual(speakerCandidates({ episode: { author: "Avery Lee, José Peña, and Jo O’Dell" } })
        .map(person => person.name), ["Avery Lee", "José Peña", "Jo O’Dell"]);
});

test("the chosen RSS spelling overrides an ASR surname, including a free-text Zion typo", () => {
    const host = { role: "host", id: 0 };
    assert.equal(resolveSpeakerName({ ...host, name: "Florence Lyon", rssName: "Florence Ion" }, 0, hosts), "Florence Ion");
    assert.equal(resolveSpeakerName({ ...host, name: "Florence Zion" }, 0, hosts), "Florence Ion");
    assert.equal(resolveSpeakerName({ ...host, name: "Florence Zion" }, 0, []), "Florence Zion");
    const ambiguous = [...hosts, { name: "Florence Lion", role: "host" }];
    assert.equal(resolveSpeakerName({ ...host, name: "Florence Zion" }, 0, ambiguous), "Florence Zion");
});

test("episode person credits take priority, including accents and guest roles", () => {
    const guest = { name: "José Peña", role: "guest" };
    const people = speakerCandidates({
        episode: { people: [guest], author: "Andy Ihnatko & Jose Pena" },
        show: { people: [{ name: "Jose Pena", role: "host" }] },
    });
    assert.deepEqual(people, [guest, hosts[0]]);
    assert.equal(resolveSpeakerName({ name: "Jose Pena", role: "guest" }, 1, people), "José Peña");
});

test("unlisted guests, unknown speakers, clips and music do not inherit a host name", () => {
    for (const [role, name, expected] of [
        ["guest", "Florence Zion", "Florence Zion"],
        ["unknown", "Florence Ion", "Speaker 2"],
        ["clip", "Recorded clip", "Recorded clip"],
        ["music", "Theme Song", "Theme Song"],
    ]) {
        assert.equal(resolveSpeakerName({ rssName: "Florence Ion", name, role }, 2, hosts), expected);
    }
});

test("the speaker worker gets feed choices and resolves reversed IDs before rendering", async t => {
    let request;
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        postMessage(data) {
            if (!data.userPrompt) return;
            request = data;
            queueMicrotask(() => this.onmessage({ data: { type: "done", result: { speakers: [
                { id: 0, name: "Florence Zion", role: "host", rssName: "" },
                { id: 1, name: "Andy", role: "host", rssName: "Andy Ihnatko" },
                { id: 2, name: "Jo Guest", role: "guest", rssName: "" },
            ] } } }));
        }
        terminate() {}
    };
    const turns = ["Hello, Andy", "Hi, Florence Zion", "I'm Jo"].map((text, speaker) =>
        ({ text, speaker, start: speaker, end: speaker + 1 }));
    const result = await identifySpeakersInBrowser({ context: material, turns });
    assert.deepEqual(request.candidates, hosts);
    assert.match(request.userPrompt, /Episode author: Andy Ihnatko and Florence Ion/);
    assert.deepEqual(result.speakerProposals.map(s => s.name), ["Florence Zion", "Andy", "Jo Guest"]);
    assert.deepEqual(result.speakers.map(s => s.name), ["Florence Ion", "Andy Ihnatko", "Jo Guest"]);
    assert.equal(turns[1].text, "Hi, Florence Zion");
});


for (const sample of cases) {
    test(sample.case, () => {
        const ctx = { show: sample.show, episode: { title: sample.title, show_notes: sample.notes } };
        const turns = sample.turns.map(([speaker, text]) => ({ speaker, text }));
        if (sample.late) turns.unshift(...Array(50).fill({ speaker: 0, text: "Earlier." }));
        const rows = sample.proposals.map((name, id) => ({
            id, name, evidence: id,
            role: sample.roles?.[id] ?? (sample.unknown?.includes(id) ? "unknown" : id ? "guest" : "host"),
        }));
        const result = resolveSpeakers(rows, speakerCandidates(ctx), turns, ctx);
        assert.deepEqual(result.map(r => r.name), sample.expected);
    });
}
