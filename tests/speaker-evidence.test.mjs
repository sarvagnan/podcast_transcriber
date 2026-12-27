import test from "node:test";
import assert from "node:assert/strict";
import { speakerEvidence } from "../web/speaker_evidence.js";
import { resolveSpeakers } from "../web/speaker_names.js";

test("speaker evidence keeps the first strong cue and its UTF-16 offset across resolution", () => {
    const prefix = "🎙️ Café. ".repeat(32);
    const turns = [
        { speaker: 0, text: "This is our show." },
        { speaker: 1, text: "早上好。" },
        { speaker: 0, text: prefix + "I'm José Peña." },
        { speaker: 1, text: prefix + "山田太郎です。" },
        { speaker: 0, text: "I'm Another Person." },
    ];
    const people = [{ name: "José Peña", role: "host" }, { name: "山田太郎", role: "guest" }];
    const expected = new Map([[2, prefix.length], [3, prefix.length]]);
    assert.deepEqual(speakerEvidence(turns, people), expected);

    const proposals = people.map((person, id) => ({ ...person, id }));
    const resolved = resolveSpeakers(proposals, people, turns);
    assert.deepEqual(resolved.map(row => row.name), ["José Peña", "山田太郎"]);
    assert.deepEqual(speakerEvidence(turns, people), expected);
});

test("a late sign-off survives a long transcript with no earlier matches", () => {
    const turns = Array.from({ length: 1500 }, (_, i) => ({
        speaker: i % 2,
        text: "The discussion continues without any introductions. ".repeat(4),
    }));
    const last = turns.at(-1);
    const offset = last.text.length;
    last.text += "Carla Müller ist mein Name.";
    assert.deepEqual(speakerEvidence(turns), new Map([[turns.length - 1, offset]]));
});
