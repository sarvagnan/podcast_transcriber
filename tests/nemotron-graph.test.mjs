import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { openSync, readSync, closeSync, readFileSync } from "node:fs";
import { createExternalStepSession, createStepSession, optimizeNemotron } from "../web/nemotron_graph.js";

test("unrecognized models use their original bytes exactly once", async () => {
    const bytes = Uint8Array.of(8, 8, 10, 1, 0);
    let calls = 0;
    const step = await createStepSession(bytes, async model => {
        assert.equal(model, bytes);
        calls++;
        return "stock";
    });
    assert.deepEqual(step, { session: "stock", graph: "original" });
    assert.equal(calls, 1);
    await assert.rejects(createStepSession(bytes, async () => { throw Error("init failed"); }), /init failed/);
});

test("a different graph of the same size is never patched", async () => {
    const bytes = new Uint8Array(395687970);
    bytes[0] = 8;
    assert.equal(await optimizeNemotron(bytes), null);
    assert.equal(bytes[0], 8);
});

// Optional local model test. Only the graph prefix is read, keeping the
// allocation sparse. Run with NEMOTRON_STEP pointing to the FP32 step.onnx.
for (const [graph, length, prefixLength, digest] of [
    ["optimized", 395219849, 394418, "e7cf50a6fa14397e3a9f95d6542d16acca55bfce69f2d1d64b9d6de5f22995b8"],
    ["fused", 395071493, 246062, "6537e8755f22a03d87b5933c4dc5212ca72a50811347a828f83f2ea605b22328"],
]) {
    test(`the ${graph} graph matches its validated ONNX header and restores on failure`,
        { skip: !process.env.NEMOTRON_STEP }, async t => {
            const fused = graph === "fused";
            const bytes = new Uint8Array(395687970);
            const fd = openSync(process.env.NEMOTRON_STEP, "r");
            try { assert.equal(readSync(fd, bytes, 0, 862539, 0), 862539); }
            finally { closeSync(fd); }
            const prefix = bytes.slice(0, 862539);
            bytes[862539] = 37;
            const patched = await optimizeNemotron(bytes, fused);
            assert.equal(patched.model.buffer, bytes.buffer);
            assert.equal(patched.model.length, length);
            assert.equal(patched.model[prefixLength], 37);
            const header = patched.model.subarray(0, prefixLength);
            assert.equal(createHash("sha256").update(header).digest("hex"), digest);
            // One query and one key rotation in each of 31 attention layers.
            const rotations = new TextDecoder().decode(header).match(/RotaryEmbedding/g) ?? [];
            assert.equal(rotations.length, fused ? 62 : 0);
            patched.restore();
            assert.deepEqual(bytes.subarray(0, prefix.length), prefix);

            t.mock.method(console, "warn", () => {});
            let calls = 0;
            const fallback = await createStepSession(bytes, async model => {
                if (++calls === 1) throw Error("unsupported graph");
                assert.equal(model, bytes);
                assert.deepEqual(model.subarray(0, prefix.length), prefix);
                return "stock";
            }, fused);
            assert.equal(calls, 2);
            assert.deepEqual(fallback, { session: "stock", graph: "original" });
            const fast = await createStepSession(bytes, async model => model.length, fused);
            assert.deepEqual(fast, { session: length, graph });
        });
}

test("the low-memory loader passes unfamiliar models to ORT unchanged", async () => {
    const bytes = Uint8Array.of(8, 8, 10, 1, 0);
    let calls = 0;
    const result = await createExternalStepSession(bytes, async (model, externalData) => {
        assert.equal(model, bytes);
        assert.equal(externalData, undefined);
        calls++;
        return "stock";
    }, true);
    assert.equal(result, "stock");
    assert.equal(calls, 1);
});

test("the worker shares signed sine values across 62 rotations and keeps the original graph for fallback",
    { skip: !process.env.NEMOTRON_STEP }, async t => {
        t.mock.method(console, "warn", () => {});
        const bytes = readFileSync(process.env.NEMOTRON_STEP);
        const digest = data => createHash("sha256").update(data).digest("hex");
        const original = digest(bytes);
        const calls = [];
        const result = await createExternalStepSession(bytes, (model, externalData) => {
            calls.push({ model, externalData });
            if (externalData) throw Error("unsupported rotation");
            return "stock";
        }, true);
        assert.equal(result, "stock");
        assert.equal(calls.length, 2);
        const { model, externalData } = calls[0];
        assert.equal(externalData[0].data, bytes);
        assert.equal(externalData[0].path, "step.bin");
        assert.equal(digest(model), "8006dd518ae47239dc8e1596e05b49c5313470a472e6521d2a519e809bb88def");
        const graph = new TextDecoder().decode(model);
        // One producer, then one consumer for each query and key.
        assert.equal(graph.match(/signed_sin/g).length, 63);
        assert.equal(graph.match(/swap_halves/g).length, 63);
        assert.doesNotMatch(graph, /RotaryEmbedding/);
        assert.equal(calls[1].model, bytes);
        assert.equal(calls[1].externalData, undefined);
        assert.equal(digest(bytes), original);
    });

test("external FP32 weights stay available for fallback and are released after successful initialization",
    { skip: !process.env.NEMOTRON_STEP }, async t => {
        const bytes = readFileSync(process.env.NEMOTRON_STEP);
        const digest = data => createHash("sha256").update(data).digest("hex");
        const original = digest(bytes);
        let calls = 0;
        t.mock.method(console, "warn", () => {});
        const create = async (model, externalData) => {
            calls++;
            if (!externalData) {
                assert.equal(model, bytes);
                assert.equal(digest(model), original);
                return "fallback";
            }
            assert.equal(model.length, 1548860);
            assert.equal(digest(model), "b991ec172f468793410eff91543fa89fbc3763c3b632b6734cac1fe2d917f582");
            assert.equal(externalData.length, 1);
            assert.equal(externalData[0].data, bytes);
            assert.equal(externalData[0].path, "step.bin");
            if (calls > 1) return "external";
            throw Error("external data unavailable");
        };
        assert.equal(await createExternalStepSession(bytes, create), "fallback");
        assert.equal(calls, 2);
        // A malformed initializer must never become an external data range.
        const header = Uint8Array.from(bytes.subarray(862537, 862544));
        bytes.fill(255, 862537, 862544);
        let originalCalls = 0;
        await createExternalStepSession(bytes, (model, externalData) => {
            assert.equal(model, bytes);
            assert.equal(externalData, undefined);
            originalCalls++;
        });
        assert.equal(originalCalls, 1);
        bytes.set(header, 862537);

        // Refusing a transfer must not trigger a second session.
        const transfer = bytes.buffer.transfer;
        bytes.buffer.transfer = () => { throw new TypeError("cannot detach"); };
        assert.equal(await createExternalStepSession(bytes, create), "external");
        assert.equal(calls, 3);
        delete bytes.buffer.transfer;
        assert.equal(await createExternalStepSession(bytes, create), "external");
        assert.equal(calls, 4);
        if (transfer) assert.equal(bytes.byteLength, 0);
    });
