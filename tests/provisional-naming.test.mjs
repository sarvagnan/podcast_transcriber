import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";
import { setImmediate } from "node:timers/promises";

// Exercise the worker's actual message handlers with a controllable model.
const hooks = registerHooks({
    resolve(specifier, context, next) {
        if (specifier !== "./runtimes.js") return next(specifier, context);
        const stub = `export function loadTransformers() {}
            export function loadWebLLM() { return { CreateMLCEngine: () => self.engine }; }`;
        return { shortCircuit: true, url: "data:text/javascript," + encodeURIComponent(stub) };
    },
});
globalThis.self = {};
await import("../web/llm_worker.js");
hooks.deregister();
const start = self.onmessage;
const prefix = { userPrompt: "long", alternatives: ["Speaker 0: 5s\nHi", "short"], speakerIds: [0] };
const final = { ...prefix, alternatives: ["Speaker 0: 40s\nHi", "short"], recovery: true };
const reply = (name, tokens = 225) => ({
    choices: [{ message: { content: JSON.stringify({ speaker_0: { name, role: "host", evidence: 0 } }) } }],
    usage: { prompt_tokens: 1725, completion_tokens: tokens },
});
const partial = { choices: [{ message: { content: '{"speaker_0":' } }], usage: { completion_tokens: 45 } };

function run(interruptGenerate, options = {}) {
    const calls = [], messages = [];
    self.postMessage = message => messages.push(message);
    self.engine = {
        interruptGenerate,
        tokenize: text => ({ length: text.endsWith("long") ? 4000 : 500 }),
        chat: { completions: { create(request) {
            const call = { ...Promise.withResolvers(), prompt: request.messages[1].content.split("\n\n")[0] };
            calls.push(call);
            return call.promise;
        } } },
    };
    const done = start({ data: { modelId: "webllm:Qwen3", early: true, chapterPrompts: [], ...prefix, ...options } });
    return {
        calls, messages, send: data => self.onmessage({ data }),
        async result() {
            await done;
            assert.equal(messages.at(-1).type, "done", messages.at(-1).error);
            assert.equal(messages.filter(m => m.type === "speakers").length, 1);
            return messages.at(-1).result;
        },
    };
}

test("recovery drains both the partial completion and interrupt before final naming", async () => {
    for (const interruptFirst of [true, false]) {
        const stop = Promise.withResolvers();
        let interrupts = 0;
        const job = run(() => { interrupts++; return stop.promise; });
        await setImmediate();
        job.send({ final });
        await setImmediate();
        assert.equal(interrupts, 1);
        const finish = () => job.calls[0].resolve(partial);
        (interruptFirst ? stop.resolve : finish)();
        await setImmediate();
        assert.equal(job.calls.length, 1);
        (interruptFirst ? finish : stop.resolve)();
        await setImmediate();
        assert.deepEqual(job.calls.map(c => c.prompt), [prefix.alternatives[0], final.alternatives[0]]);
        job.calls[1].resolve(reply("Final"));
        const result = await job.result();
        assert.equal(result.early, false);
        assert.equal(result.speakers[0].name, "Final");
        assert.equal(result.outputTokens, 225);
        assert.equal(result.speakerError, null);
        assert.ok(!job.messages.some(m => m.msg?.includes("Retrying")));
    }
});

test("normal matching and changed evidence keep the original reuse decision", async () => {
    for (const same of [true, false]) {
        let interrupts = 0;
        const job = run(() => interrupts++);
        await setImmediate();
        job.send({ final: { ...final, recovery: false, alternatives: same ? final.alternatives : ["New intro"] } });
        await setImmediate();
        job.calls[0].resolve(reply("Early", 180));
        await setImmediate();
        assert.equal(interrupts, 0);
        assert.equal(job.calls.length, same ? 1 : 2);
        if (!same) job.calls[1].resolve(reply("Final"));
        assert.equal((await job.result()).early, same);
    }
});

test("a completed prefix racing recovery cannot suppress a legitimate final JSON retry", async () => {
    let interrupts = 0;
    const job = run(() => interrupts++);
    await setImmediate();
    job.send({ final });
    job.calls[0].resolve(reply("Early", 180));
    await setImmediate();
    job.calls[1].resolve(partial);
    await setImmediate();
    assert.equal(job.calls[2].prompt, "short");
    job.calls[2].resolve(reply("Final"));
    const result = await job.result();
    assert.equal(interrupts, 1);
    assert.equal(result.speakers[0].name, "Final");
    assert.equal(result.speakerError, null);
});

test("missing or failing interrupt still waits for the provisional call", async () => {
    for (const stop of [undefined, () => { throw Error("unsupported"); }, async () => { throw Error("failed"); }]) {
        const job = run(stop);
        await setImmediate();
        job.send({ final });
        await setImmediate();
        assert.equal(job.calls.length, 1);
        job.calls[0].resolve(reply("Early", 180));
        await setImmediate();
        job.calls[1].resolve(reply("Final"));
        assert.equal((await job.result()).speakers[0].name, "Final");
    }
});

test("recovery during a JSON retry clears stale usage even if final naming fails", async () => {
    let interrupts = 0;
    const job = run(() => interrupts++);
    await setImmediate();
    job.calls[0].resolve(partial);
    await setImmediate();
    assert.equal(job.calls[1].prompt, "short");
    job.send({ final: { ...final, recovery: { status: "recovered" } } });
    await setImmediate();
    job.calls[1].reject(Error("JSON interrupted"));
    await setImmediate();
    assert.equal(interrupts, 1);
    assert.equal(job.calls[2].prompt, final.alternatives[0]);
    job.calls[2].reject(Error("model unavailable"));
    const result = await job.result();
    assert.equal(result.speakerError, "model unavailable");
    assert.equal(result.rawOutput, "");
    assert.equal(result.outputTokens, 0);
    assert.equal(result.speakers[0].name, "Speaker 0");
});

test("recovery before load or during early ad verification cannot interrupt other work", async () => {
    for (const beforeLoad of [true, false]) {
        let interrupts = 0;
        const job = run(() => interrupts++, { checkAdsEarly: true });
        if (!beforeLoad) {
            await setImmediate();
            job.calls[0].resolve(reply("Early"));
            await setImmediate();
            for (let i = 0; i <= 5; i++) job.send({ earlyAds: [{ prompt: "ad" }], chunkAt: i * 100 });
            await setImmediate();
            assert.equal(job.calls[1].prompt, "ad");
        }
        job.send({ final });
        await setImmediate();
        assert.equal(interrupts, 0);
        if (!beforeLoad) {
            const content = JSON.stringify({ verdict: "external_ad", ads: [
                { start_id: 0, end_id: 0, ad_type: "dai_ad", sponsor: "Example" },
            ] });
            job.calls[1].resolve([{ choices: [{ delta: { content } }] }]);
            await setImmediate();
        }
        assert.equal(job.calls.at(-1).prompt, final.alternatives[0]);
        job.calls.at(-1).resolve(reply("Final"));
        assert.equal((await job.result()).speakers[0].name, "Final");
        assert.equal(interrupts, 0);
    }
});
