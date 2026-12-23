import test from "node:test";
import assert from "node:assert/strict";
import { prepareSpeakerFiles } from "../web/diar_startup.js";

const files = ["mel", "silence", "embed", "step"];
for (const overlap of [true, false]) {
    test(`speaker setup ${overlap ? "overlaps" : "waits for"} the step read`, async () => {
        const step = Promise.withResolvers();
        const timing = {};
        const inputs = [];
        const pending = prepareSpeakerFiles(async name => name === "step" ? step.promise : name,
            files, async bytes => { inputs.push(bytes); return "session"; }, overlap, timing);
        await new Promise(resolve => setImmediate(resolve));
        assert.deepEqual(inputs, overlap ? ["embed"] : []);
        step.resolve("weights");
        assert.deepEqual(await pending, {
            mel: "mel", silence: "silence", step: "weights", session: "session",
        });
        assert.deepEqual(inputs, ["embed"]);
        for (const k of ["embedStartMs", "embedMs", "filesMs"]) assert.ok(timing[k] >= 0);
    });
}

test("a failed weight read releases a late embedding session before retry", async () => {
    const ready = Promise.withResolvers();
    let released = 0;
    const pending = prepareSpeakerFiles(async name => {
        if (name === "step") throw Error("download failed");
        return name;
    }, files, () => ready.promise, true, {});
    await new Promise(resolve => setImmediate(resolve));
    ready.resolve({ release: async () => { released++; } });
    await assert.rejects(pending, /download failed/);
    assert.equal(released, 1);
});
