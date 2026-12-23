// Exercise the worker with a deterministic external model and token budget.
const assert = require("node:assert/strict");
const { chromium } = require(process.env.PW || "playwright");

(async () => {
    const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname.endsWith("/"));
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage();
        await page.route("**/runtimes.js", route => route.fulfill({
            contentType: "text/javascript",
            body: `
                export function loadTransformers() {}
                export async function loadWebLLM() {
                    return { CreateMLCEngine: async () => ({
                        interruptGenerate() {},
                        tokenize: text => ({ length: text.includes("Representative Turns") &&
                            text.includes("large") ? 4000 : 500 }),
                        chat: { completions: { create: async ({messages}) => {
                            if (messages[0].content.includes("EXTERNAL ADVERTISEMENT")) {
                                self.postMessage({type:"log", msg:"ad call"});
                                return (async function* () {
                                    yield {choices:[{delta:{content:JSON.stringify({verdict:"editorial_content",ads:[]})}}]};
                                })();
                            }
                            const full = messages[1].content.includes("Representative Turns");
                            self.postMessage({type: "log", msg: full ? "full call" : "compact call"});
                            const speaker_0 = {name:"Alex Lee", role:"host", evidence:0};
                            const speaker_1 = {name:"Sam Doe", role:"guest", evidence:1};
                            return {choices:[{message:{content:JSON.stringify({speaker_0,speaker_1})}}]};
                        } } },
                    }) };
                }
            `,
        }));
        await page.goto(base.href);
        for (const scenario of ["full", "stable", "new voice", "new intro", "recovery"]) {
            const result = await page.evaluate(async scenario => {
                const { runLlmTasksInBrowser } = await import("./speaker_id.js");
                const final = Promise.withResolvers(), calls = [], published = [];
                let complete = false;
                const turns = Array.from({length: 24}, (_, i) => ({
                    start: i, end: i+1, text: scenario === "full" ? "News." : "large", speaker: 0,
                }));
                const extra = { ...turns[0], start: 24, end: 25 };
                if (scenario === "new voice") extra.speaker = 1;
                if (scenario === "new intro") extra.text = "I'm Alex Lee.";
                const output = await runLlmTasksInBrowser({
                    turns, context: {}, finalInputs: final.promise, signal: AbortSignal.timeout(5000),
                    onSpeakers({ speakers }) { published.push(complete ? speakers.length : "premature"); },
                    onLog(msg) {
                        if (msg.endsWith(" call")) calls.push(msg);
                        if (msg.startsWith("WebLLM Speaker ID:") || msg.includes("preloaded")) {
                            complete = true;
                            final.resolve({turns: [...turns, extra], adPrompts: [], recovery: scenario === "recovery"});
                        }
                    },
                });
                return {calls, early: output.early, published};
            }, scenario);
            const calls = scenario === "full" ? ["full call"] : scenario === "stable" ?
                ["compact call"] : ["compact call", "compact call"];
            assert.deepEqual(result, {calls, early: scenario === "stable", published: [scenario === "new voice" ? 2 : 1]}, scenario);
        }
        for (const scenario of ["stable", "changed", "recovery", "ads only", "slow speech"]) {
            const result = await page.evaluate(async scenario => {
                const { runLlmTasksInBrowser } = await import("./speaker_id.js");
                const turns = [{ start: 0, end: 2, speaker: 0, text: "large" }];
                const win = { prompt: "excerpt", startId: 0, endId: 2 };
                const final = Promise.withResolvers(), calls = [];
                const slow = scenario === "slow speech";
                const windows = slow ? [win, {...win, prompt: "another excerpt"}] : [win];
                let sendChunk;
                const output = await runLlmTasksInBrowser({
                    turns, context: {}, finalInputs: final.promise, signal: AbortSignal.timeout(5000),
                    doSpeakerId: scenario !== "ads only",
                    onAdQueue(send) { send(windows); sendChunk = send; },
                    onLog(msg) {
                        if (msg.endsWith(" call")) calls.push(msg);
                        if (msg.startsWith("Measuring speech speed")) {
                            for (let i = 0; i <= 5; i++) sendChunk(null, i * 100);
                        }
                        if (msg.startsWith("Early ad check complete")) {
                            if (slow) {
                                sendChunk(null, 700);
                                sendChunk(windows, 950);
                            } else {
                                final.resolve({ turns, recovery: scenario === "recovery",
                                    adPrompts: scenario === "changed" ? [{...win, prompt: "revised"}] : windows });
                            }
                        }
                        if (msg.startsWith("Early ad checks paused")) final.resolve({turns, adPrompts: windows});
                    },
                });
                return { calls, reused: output.reusedAdWindows, attempts: output.earlyAdAttempts,
                    deferred: output.adsDeferred, slowdown: output.adSlowdown };
            }, scenario);
            const calls = scenario === "ads only" ? ["ad call"] : ["compact call", "ad call"];
            if (scenario === "recovery") calls.push("compact call");
            const deferred = scenario === "slow speech";
            const reuse = scenario === "stable" || scenario === "ads only" || deferred;
            if (!reuse || deferred) calls.push("ad call");
            assert.deepEqual(result, {calls, reused: Number(reuse), attempts: 1,
                deferred, slowdown: deferred ? 2.25 : 0}, scenario);
        }
        console.log("WebLLM prompt selection, speaker and ad reuse and invalidation passed.");
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
