import test from "node:test";
import assert from "node:assert/strict";
import worker from "../worker/index.js";

const origin = "https://sarvagnan.com";
const base = origin + "/apps/podcast_transcriber";
const env = {
    DOWNLOADS: { limit: async () => ({ success: true }) },
    ASSETS: { fetch: async request => new Response(new URL(request.url).pathname) },
};
function post(path, target, overrides = {}) {
    return new Request(base + "/api/" + path, {
        method: "POST",
        headers: { Origin: origin, "Content-Type": "application/json", Cookie: "local=1", ...overrides },
        body: JSON.stringify({ url: target }),
    });
}
function upstream(t, handler) {
    const original = globalThis.fetch;
    t.after(() => { globalThis.fetch = original; });
    globalThis.fetch = handler;
}

test("only the mounted app redirects and resolves assets from the web directory", async () => {
    const get = path => worker.fetch(new Request(path), env);
    assert.equal((await get(base)).headers.get("Location"), base + "/");
    assert.equal((await get(base + "/index.html")).headers.get("Location"), base + "/");
    assert.equal(await (await get(base + "/asr/features.js")).text(), "/asr/features.js");
    assert.equal((await get(origin + "/")).status, 404);
    assert.equal((await get(base + "-other/")).status, 404);
    assert.equal((await get(base + "/api/rss?url=ignored")).status, 405);
});

test("feed URLs survive redirects and credentials never go upstream", async t => {
    const calls = [];
    upstream(t, async (url, options) => {
        calls.push([url.href, options]);
        return calls.length === 1 ? new Response(null, { status: 302, headers: { Location: "/new/rss.xml" } })
            : new Response("<rss><channel/></rss>");
    });
    const res = await worker.fetch(post("rss", "https://pod.example/show"), env);
    assert.equal(res.status, 200);
    assert.equal(res.headers.get("Cache-Control"), "no-store");
    assert.equal(decodeURIComponent(res.headers.get("X-Feed-URL")), "https://pod.example/new/rss.xml");
    assert.equal(calls.length, 2);
    for (const [, options] of calls) {
        assert.equal(options.redirect, "manual");
        assert.deepEqual(Object.keys(options.headers).sort(), ["Accept", "User-Agent"]);
    }
});

test("invalid sources, cross-origin requests and excess downloads stop before fetching", async t => {
    let calls = 0;
    upstream(t, () => { calls++; throw new Error(); });
    for (const target of ["http://pod.example", "https://localhost", "https://127.0.0.1", "https://[::1]",
        "https://u:p@pod.example", origin, "https://foo.local", "https://pod.example:8443"]) {
        assert.equal((await worker.fetch(post("audio", target), env)).status, 400);
    }
    const url = "https://pod.example/audio";
    assert.equal((await worker.fetch(post("audio", url, { Origin: "https://other.example" }), env)).status, 403);
    const denied = { DOWNLOADS: { limit: async () => ({ success: false }) } };
    assert.equal((await worker.fetch(post("audio", url), denied)).status, 429);
    assert.equal(calls, 0);
});

test("a redirect is validated before following it", async t => {
    let calls = 0;
    upstream(t, () => {
        calls++;
        return Response.redirect("https://localhost/redirect");
    });
    assert.equal((await worker.fetch(post("rss", "https://pod.example/show"), env)).status, 400);
    assert.equal(calls, 1);
});

test("audio streams without forwarding publisher cookies or active documents", async t => {
    const request = () => worker.fetch(post("audio", "https://pod.example/audio"), env);
    const replies = [
        new Response("ID3", { headers: { "Content-Type": "audio/mpeg", "Set-Cookie": "x=y" } }),
        new Response("<html>404</html>"),
        new Response("oversize", { headers: { "Content-Length": String(513 * 1024 * 1024) } }),
    ];
    upstream(t, () => replies.shift());
    const audio = await request();
    assert.equal(audio.headers.get("Content-Type"), "audio/mpeg");
    assert.equal(audio.headers.has("Set-Cookie"), false);
    assert.equal(await audio.text(), "ID3");
    assert.equal((await request()).status, 422);
    assert.equal((await request()).status, 413);
});

test("audio with a declared length passes through untouched and keeps its length", async t => {
    const bytes = new Uint8Array([73, 68, 51]);
    const source = extra => new Response(bytes, { headers: { "Content-Type": "audio/mpeg", "Content-Length": "3", ...extra } });
    const replies = [source(), source({ "Content-Encoding": "gzip" })];
    const bodies = replies.map(reply => reply.body);
    upstream(t, () => replies.shift());
    const send = () => worker.fetch(post("audio", "https://pod.example/audio"), env);

    const direct = await send();
    assert.equal(direct.body, bodies[0]);
    assert.equal(direct.headers.get("Content-Length"), "3");
    assert.deepEqual(new Uint8Array(await direct.arrayBuffer()), bytes);

    // The declared length describes the compressed bytes, so count the decoded ones instead.
    const decoded = await send();
    assert.notEqual(decoded.body, bodies[1]);
    assert.equal(decoded.headers.has("Content-Length"), false);
});

test("RSS validates split headers and returns the stream before the tail arrives", async t => {
    const start = "<?xml version=\"1.0\"?><rs";
    const middle = "s><channel>" + " ".repeat(4096);
    let source;
    upstream(t, () => new Response(new ReadableStream({
        start(controller) {
            source = controller;
            controller.enqueue(new TextEncoder().encode(start));
            controller.enqueue(new TextEncoder().encode(middle));
        },
    })));
    const reply = await worker.fetch(post("rss", "https://pod.example/rss"), env);
    assert.equal(reply.status, 200);
    const tail = "</channel></rss>";
    source.enqueue(new TextEncoder().encode(tail));
    source.close();
    assert.equal(await reply.text(), start + middle + tail);
});

test("RSS rejects HTML and declared sizes over 64 MiB before streaming", async t => {
    const replies = [new Response("<html>oops</html>"),
        new Response("<rss/>", { headers: { "Content-Length": String(64 * 1024 ** 2 + 1) } })];
    upstream(t, () => replies.shift());
    const send = () => worker.fetch(post("rss", "https://pod.example/rss"), env);
    assert.equal((await send()).status, 422);
    assert.equal((await send()).status, 413);
});

test("feeds above 10 MiB stream up to 64 MiB and abort on overflow without a length", async t => {
    const chunk = new Uint8Array(1024 ** 2);
    chunk.set(new TextEncoder().encode("<rss>"));
    let cancelled = false;
    upstream(t, () => new Response(new ReadableStream({
        pull(controller) { controller.enqueue(chunk); },
        cancel() { cancelled = true; },
    })));
    const reply = await worker.fetch(post("rss", "https://pod.example/rss"), env);
    const reader = reply.body.getReader();
    for (let i = 0; i < 64; i++) assert.equal((await reader.read()).value.length, chunk.length);
    await assert.rejects(reader.read(), /64 MiB/);
    assert.equal(cancelled, true);
});

test("the mounted runtime serves precompressed WASM without re-encoding or masking missing files", async () => {
    const file = "/runtime/ort-1.31.1/ort-wasm-simd-threaded.asyncify.wasm.gz";
    const bytes = Uint8Array.of(31, 139, 8);
    const get = path => worker.fetch(new Request(base + path), {
        ASSETS: { fetch: async request => new URL(request.url).pathname === file
            ? new Response(bytes, { headers: { ETag: '"wasm"', "Content-Type": "application/gzip" } })
            : new Response("Missing", { status: 404 }) },
    });
    const response = await get(file);
    assert.equal(response.headers.get("Content-Encoding"), "gzip");
    assert.equal(response.headers.get("Content-Type"), "application/wasm");
    assert.equal(response.headers.get("ETag"), '"wasm"');
    assert.deepEqual(new Uint8Array(await response.arrayBuffer()), bytes);
    const missing = await get("/runtime/missing.wasm.gz");
    assert.equal(missing.status, 404);
    assert.equal(missing.headers.get("Content-Encoding"), null);
});

test("directory proxy limits queries to Apple Podcasts and handles throttling", async t => {
    const req = term => new Request(base+"/api/directory", {method:"POST",
        headers:{Origin:origin,"Content-Type":"application/json"},body:JSON.stringify({term,country:"es"})});
    let count=0;
    upstream(t,async (url,opts)=>{
        const u=new URL(url);
        assert.equal(u.hostname,"itunes.apple.com");
        assert.equal(opts.redirect, "manual"); // Workers rejects the browser's "error" mode.
        assert.equal(u.searchParams.get("term"),"Hoy en EL PAÍS");
        assert.equal(u.searchParams.get("country"),"es");
        assert.equal(opts.headers.Cookie,undefined);
        return count++ ? new Response("",{status:429}) : Response.json({results:[{collectionName:"Hoy",feedUrl:"https://example.org/feed"}]});
    });
    assert.equal((await worker.fetch(req("https://private.example/"),env)).status,400);
    const result=await worker.fetch(req("Hoy en EL PAÍS"),env);
    assert.equal((await result.json()).results[0].collectionName,"Hoy");
    assert.equal((await worker.fetch(req("Hoy en EL PAÍS"),env)).status,429);
});

test("directory redirects and upstream failures give search-specific errors", async t => {
    const failures = [
        () => Response.redirect("https://example.org/other"),
        () => Response.json({ results: null }),
        () => new Response("unavailable"),
        () => { throw new DOMException("Timed out", "TimeoutError"); },
    ];
    upstream(t, async () => failures.shift()());
    for (const status of [502, 502, 502, 504]) {
        const req = new Request(base + "/api/directory", {
            method: "POST", headers: { Origin: origin, "Content-Type": "application/json" },
            body: JSON.stringify({ term: "Planet Money", country: "us" }),
        });
        const response = await worker.fetch(req, env);
        assert.equal(response.status, status);
        assert.match((await response.json()).error, /directory|search/i);
    }
});
