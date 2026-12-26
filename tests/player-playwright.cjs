// Exercise both mounts without downloading models or contacting a publisher.
const { chromium } = require(process.env.PW || "playwright");
const assert = require("node:assert/strict");

(async () => {
    const base = new URL(process.argv[2] || "http://127.0.0.1:8765/");
    assert.ok(["localhost", "127.0.0.1"].includes(base.hostname) && base.pathname.endsWith("/"));
    const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
    try {
        const page = await browser.newPage();
        const errors = [], requests = [];
        page.on("pageerror", error => errors.push(error.message));
        page.setDefaultTimeout(5000);
        await page.route("**/*", async route => {
            const request = route.request();
            const url = new URL(request.url());
            if (url.origin !== base.origin || !url.pathname.startsWith(base.pathname)) {
                errors.push("Unexpected request to " + url.pathname);
                return route.abort();
            }
            const path = url.pathname.slice(base.pathname.length);
            if (base.pathname !== "/" && ["api/native", "native.js", "native.css"].includes(path)) {
                errors.push("Hosted player requested " + path);
                return route.abort();
            }
            if (path === "api/samples" && base.pathname === "/") return route.fulfill({ json: [] });
            if (path === "api/rss" || path === "api/audio") {
                requests.push([request.method(), path, request.postDataJSON().url]);
                if (path === "api/audio") return route.fulfill({ status: 422, json: { error: "Test audio unavailable." } });
                return route.fulfill({
                    headers: { "X-Feed-URL": encodeURIComponent("https://show.example/podcast/feed.xml") },
                    contentType: "application/xml",
                    body: '<rss version="2.0"><channel><title>A podcast</title><item><title>First show</title>' +
                        '<enclosure type="audio/mpeg" url="episode.mp3"/></item></channel></rss>',
                });
            }
            return route.continue();
        });
        await page.goto(base.href);
        assert.equal(await page.evaluate(() => window.crossOriginIsolated), true);
        const eagerAsr = await page.evaluate(() => performance.getEntriesByType("resource")
            .map(entry => new URL(entry.name).pathname)
            .filter(path => /\/asr\/(features|profile)\.js$/.test(path)));
        assert.deepEqual(eagerAsr, [], "feed startup should skip feature extraction and profiling");
        // Exercise the speech import and WASM bytes with every external request blocked.
        const runtime = await page.evaluate(async () => {
            const { Transcriber } = await import("./asr/asr.js");
            const ort = await import("./asr/ort.js");
            const { loadTransformers, loadWebLLM } = await import("./runtimes.js");
            const { env } = await loadTransformers();
            const modelId = document.querySelector("#llm-model").value.slice("webllm:".length);
            const { appConfig } = await loadWebLLM(modelId);
            // Exercise the integrity check and adaptations against the actual
            // bundled WebLLM module without downloading Qwen or running a GPU.
            let compatible;
            const gpu = Object.getOwnPropertyDescriptor(navigator, "gpu");
            Object.defineProperty(navigator, "gpu", { configurable: true, value: {
                requestAdapter: async () => ({ limits: { maxStorageBuffersPerShaderStage: 9 } }),
            } });
            try {
                compatible = await loadWebLLM(modelId);
            } finally {
                if (gpu) Object.defineProperty(navigator, "gpu", gpu);
                else delete navigator.gpu;
            }
            const wasm = await fetch(appConfig.model_list[0].model_lib);
            // ONNX Identity, opset 13, one float input and output.
            const graph = atob("CAg6OgoQCgF4EgF5IghJZGVudGl0eRIEdGVzdFoPCgF4EgoKCAgBEgQKAggBYg8KAXkSCgoICAESBAoCCAFCAhAN");
            const session = await ort.InferenceSession.create(Uint8Array.from(graph, c => c.charCodeAt(0)),
                { executionProviders: ["wasm"] });
            const { y } = await session.run({ x: new ort.Tensor("float32", [42], [1]) });
            const output = y.data[0];
            await session.release();
            return {
                transcriber: typeof Transcriber,
                sharedRuntime: env.backends.onnx.wasm === ort.env.wasm,
                compatible: typeof compatible.CreateMLCEngine === "function" &&
                    compatible.appConfig.model_list[0].model_lib === appConfig.model_list[0].model_lib,
                webLLM: wasm.ok && WebAssembly.validate(await wasm.arrayBuffer()),
                output,
            };
        });
        assert.deepEqual(runtime, { transcriber: "function", sharedRuntime: true, webLLM: true, compatible: true, output: 42 });
        console.log("Offline runtime loading and ONNX inference passed at " + base.pathname);
        await page.fill("#rss-url", "https://show.example/rss");
        await page.press("#rss-url", "Enter");
        await page.getByRole("button", { name: /First show/ }).click();
        await page.getByText(/Test audio unavailable/).waitFor();
        assert.equal(await page.locator("#processor").count(), 0);
        assert.deepEqual(requests, [
            ["POST", "api/rss", "https://show.example/rss"],
            ["POST", "api/audio", "https://show.example/podcast/episode.mp3"],
        ]);
        assert.deepEqual(errors, []);
        console.log("Player feed and episode selection passed at " + base.pathname);
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
