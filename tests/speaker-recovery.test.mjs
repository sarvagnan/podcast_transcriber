import test from "node:test";
import assert from "node:assert/strict";
import { combineTranscript, speakerStalls, UNKNOWN } from "../web/combine.js";
import { runSpeechTasks } from "../web/speech.js";
import { resolveSpeakers } from "../web/speaker_names.js";
import { runLlmTasksInBrowser } from "../web/speaker_id.js";

const words = Array.from({ length: 13 }, (_, start) => ({ start, end: start + 1, text: "word" }));

function scores(ids) {
    const probs = new Float32Array(ids.length * 100 * 8);
    ids.forEach((id, i) => {
        if (id >= 0) for (let f = i * 100; f < (i + 1) * 100; f++) probs[f * 8 + id] = 0.95;
    });
    return { frames: ids.length * 100, probs };
}
const frozen = () => scores([1, 1, 1, ...Array(10).fill(-1)]);

test("constant silence needs transcript evidence before retrying", () => {
    const diar = frozen();
    assert.deepEqual(speakerStalls(words.slice(0, 3), diar), []);
    assert.deepEqual(speakerStalls(words, diar), [[3, 13]]);
    diar.probs[500 * 8 + 2] = 0.02;
    assert.deepEqual(speakerStalls(words, diar), []);
});

test("no guessed speaker at the start or after two seconds, even with smoothing", () => {
    const diar = scores([-1, 2, 2, 2, 2, 2, 2, -1, -1, -1, 2, 4, 2]);
    const result = combineTranscript(words, diar);
    assert.deepEqual(result.turns.flatMap(t => t.words.map(() => t.speaker)),
        [UNKNOWN, 2, 2, 2, 2, 2, 2, 2, 2, UNKNOWN, 2, 4, 2]);
    for (let i = 1100; i < 1200; i++) diar.probs[i * 8 + 2] = 0.6;
    assert.equal(combineTranscript(words, diar).smoothed, 1);
});

for (const outcome of ["healthy", "frozen", "failed", "silent", "truncated"]) {
    test("one retry after transcription with a " + outcome + " result", async t => {
        let calls = 0, transcriptions = 0;
        t.after(() => { delete globalThis.Worker; });
        globalThis.Worker = class {
            postMessage() { this.onmessage({ data: { result: { diarRes: frozen() } } }); }
            terminate() {}
        };
        const result = await runSpeechTasks([], { backend: "webgpu" }, async () => {
            transcriptions++;
            return words;
        }, () => {}, assert.fail, async (_, options) => {
            calls++;
            assert.equal(options.backend, "wasm");
            if (outcome === "failed") throw new Error("simulated failure");
            const diarRes = scores(words.map((_, i) => i % 2));
            if (outcome === "silent") diarRes.probs.fill(0.01, 300 * 8);
            if (outcome === "truncated") diarRes.frames--;
            return { diarRes: outcome === "frozen" ? frozen() : diarRes };
        });
        assert.equal(calls, 1);
        assert.equal(transcriptions, 1);
        const combined = combineTranscript(words, result.diarRes);
        assert.deepEqual(combined.turns.flatMap(t => t.words.map(w => w.start)), words.map(w => w.start));
        if (outcome === "healthy") {
            assert.equal(result.recovery.status, "recovered");
            assert.equal(combined.turns[0].speaker, 0);
            assert.equal(combined.turns.length, 13);
        } else {
            assert.equal(result.recovery.status, "unresolved");
            assert.equal(combined.turns[1].speaker, UNKNOWN);
            assert.equal(combined.turns[1].words.length, 10);
        }
    });
}

test("unassigned speech is never a candidate for a name", async t => {
    const turns = [{ speaker: UNKNOWN, text: "I'm Alex Smith.", start: 0, end: 1 },
        { speaker: 2, text: "Welcome.", start: 1, end: 2 }];
    const rows = [{ id: UNKNOWN, name: "Alex Smith", role: "host" }];
    assert.deepEqual(resolveSpeakers(rows, [], turns), []);
    t.after(() => { delete globalThis.Worker; });
    globalThis.Worker = class {
        postMessage(data) {
            if (!data.speakerIds) return;
            assert.deepEqual(data.speakerIds, [2]);
            for (const prompt of [data.userPrompt, ...data.alternatives]) {
                assert.doesNotMatch(prompt, /Speaker -1|Alex Smith/);
            }
            this.onmessage({ data: { type: "done", result: { speakers: [] } } });
        }
        terminate() {}
    };
    await runLlmTasksInBrowser({ turns, context: {} });
});
