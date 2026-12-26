import test from "node:test";
import assert from "node:assert/strict";
import { fetchCached, storeName } from "../web/asr/modelstore.js";

const url = "https://models.example/encoder.data", hash = "0123456789abcdef1234";
const bytes = Uint8Array.of(1, 2, 3, 4, 5);

function download(length, encoding, chunks = [bytes.subarray(0, 2), bytes.subarray(2)]) {
    const headers = new Headers();
    if (length != null) headers.set("Content-Length", length);
    if (encoding) headers.set("Content-Encoding", encoding);
    return new Response(new ReadableStream({
        start(controller) {
            for (const chunk of chunks) controller.enqueue(chunk);
            controller.close();
        },
    }), { headers });
}

function setup(t, fetch) {
    globalThis.location = new URL(url);
    t.mock.method(globalThis, "fetch", fetch);
    t.after(() => {
        delete globalThis.location;
        delete globalThis.caches;
        delete navigator.storage;
    });
}

function checkBytes(buf) {
    assert.deepEqual(buf, bytes);
    assert.equal(buf.buffer.byteLength, bytes.length);
    assert.notEqual(buf.buffer, bytes.buffer);
}

test("a known length writes into the final buffer before EOF", async t => {
    const first = bytes.slice(0, 2);
    setup(t, async () => download(5, null, [first, bytes.subarray(2)]));
    const progress = [];
    const result = await fetchCached(url, hash, (got, total) => {
        progress.push([got, total]);
        if (got === 2) first.fill(0); // the reader should already have copied this chunk
    });
    assert.deepEqual(progress, [[2, 5], [5, 5]]);
    assert.equal(result.source, "network");
    checkBytes(result.buf);
});

test("clean EOF returns exactly the received bytes even with misleading lengths", async t => {
    let response;
    setup(t, async () => response);
    for (const length of [null, "bad", 0, 1, 2, 4, 6, 25]) {
        response = download(length);
        const progress = [];
        checkBytes((await fetchCached(url, hash, (...p) => progress.push(p))).buf);
        const total = Number(length) || 0;
        assert.deepEqual(progress, [[2, total], [5, total]]);
    }
    response = download(20, null, []);
    assert.equal((await fetchCached(url, hash)).buf.buffer.byteLength, 0);
});

test("skip speculative allocations for encoded or unsafe lengths and recover from allocation failure", async t => {
    const responses = [
        download(40, "gzip"), download("1e3"), download(12.5),
        download(256 * 1024 ** 2 + 1), download(2 ** 53), download(42, "identity"),
    ];
    setup(t, async () => responses.shift());
    const allocations = [];
    const original = globalThis.Uint8Array;
    t.after(() => { globalThis.Uint8Array = original; });
    globalThis.Uint8Array = new Proxy(original, {
        construct(target, args) {
            if (typeof args[0] === "number" && args[0] > bytes.length) {
                allocations.push(args[0]);
                throw new RangeError("out of memory");
            }
            return new target(...args);
        },
    });
    while (responses.length)
        checkBytes((await fetchCached(url, hash)).buf);
    assert.deepEqual(allocations, [42]);
});

test("a dropped transfer, even after the declared size, leaves no cache entry and can retry", async t => {
    const entries = new Map();
    let response;
    setup(t, async () => response);
    globalThis.caches = { open: async () => ({
        match: key => entries.get(key),
        put: (key, value) => entries.set(key, value),
    }) };
    for (const length of [2, 5]) {
        let source;
        response = new Response(new ReadableStream({
            start(controller) {
                source = controller;
                controller.enqueue(bytes.subarray(0, 2));
            },
        }), { headers: { "Content-Length": length } });
        await assert.rejects(fetchCached(url, hash, () => source.error(new Error("dropped"))), /dropped/);
        assert.equal(entries.size, 0);
    }
    response = download(5);
    checkBytes((await fetchCached(url, hash)).buf);
    assert.deepEqual([...entries.keys()], [url + "?v=" + hash.slice(0, 16)]);
    const hit = await fetchCached(url, hash);
    assert.equal(hit.source, "cache");
    checkBytes(hit.buf);
});

test("abort before fetch or during the last progress callback never commits a model", async t => {
    const controller = new AbortController();
    let calls = 0, writes = 0, signal;
    setup(t, async (_, options) => {
        calls++;
        signal = options?.signal;
        return download(5);
    });
    globalThis.caches = { open: async () => ({ match: () => null, put: () => writes++ }) };
    await assert.rejects(fetchCached(url, hash, null, AbortSignal.abort()), { name: "AbortError" });
    await assert.rejects(fetchCached(url, hash, got => {
        if (got === 5) controller.abort();
    }, controller.signal), { name: "AbortError" });
    assert.equal(signal, controller.signal);
    assert.equal(calls, 1);
    assert.equal(writes, 0);
});

test("OPFS records the actual byte count after writing the model and serves a private copy", async t => {
    setup(t, async () => download(9));
    const files = new Map();
    navigator.storage = { getDirectory: async () => ({
        getFileHandle: async name => ({
            getFile: async () => files.get(name),
            createWritable: async () => ({
                write: data => files.set(name, new Blob([data])),
                close() {},
            }),
        }),
    }) };
    const name = storeName(url, hash);
    const { buf } = await fetchCached(url, hash);
    checkBytes(buf);
    buf.fill(0);
    assert.deepEqual([...files.keys()], [name, name + ".ok"]);
    assert.equal(await files.get(name + ".ok").text(), "5");
    const hit = await fetchCached(url, hash);
    assert.equal(hit.source, "opfs");
    checkBytes(hit.buf);
});
