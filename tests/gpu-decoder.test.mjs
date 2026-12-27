import test from "node:test";
import assert from "node:assert/strict";
import { defaultDecoderSlots, GpuDecoder } from "../web/asr/gpu_decoder.js";
import { profileAsr } from "../web/asr/profile.js";

test("without a slow readback only desktops with sufficient reported memory opt into pairs", () => {
    const desktop = { userAgentData: { mobile: false } };
    assert.equal(defaultDecoderSlots(), 1);
    assert.equal(defaultDecoderSlots({ deviceMemory: 16 }), 1);
    assert.equal(defaultDecoderSlots({ ...desktop, deviceMemory: 4 }), 1);
    assert.equal(defaultDecoderSlots({ ...desktop, deviceMemory: 8 }), 2);
    assert.equal(defaultDecoderSlots({ userAgentData: { mobile: true }, deviceMemory: 8 }), 1);
});

test("unreported memory requires a non-touch desktop and measured slow reads for pairing", () => {
    const d = { gpu: {}, maxTouchPoints: 0, hardwareConcurrency: 8, platform: "Win32" };
    assert.equal(defaultDecoderSlots(d, false), 1);
    assert.equal(defaultDecoderSlots(d, true), 2);
    assert.equal(defaultDecoderSlots({ ...d, maxTouchPoints: 1 }, true), 1);
    assert.equal(defaultDecoderSlots({ ...d, deviceMemory: 4 }, true), 1);
});

test("the portable decoder only pairs on slow reads and reuses its validated plan", async t => {
    const root = Object.assign(new GpuDecoder(), { fast: false });
    const pair = new GpuDecoder();
    let attempts = 0;
    t.mock.method(GpuDecoder, "tryPlan", async (...args) => {
        attempts++;
        assert.deepEqual(args.slice(-2), [2, false]);
        return pair;
    });
    assert.equal(await root.grouped(2), null);
    root.batch = 64;
    assert.equal(await root.grouped(4), null);
    assert.equal(await root.grouped(2), pair);
    assert.equal(await root.grouped(2), pair);
    assert.equal(pair.batch, 64);
    assert.equal(attempts, 1);
});

// Simulate interleaved history readbacks, keeping the real submission and EOS logic.
function simulate(rows) {
    const writes = [], pending = new Map(), reads = [];
    const g = Object.assign(new GpuDecoder(), {
        slots: rows[0].length, batch: 2, maxp: rows.length + 1, B: { prompt: {}, state: {} },
        device: { queue: { writeBuffer(b, offset, data) { writes.push([...data]); } } },
        steps(from, to, first, idx) {
            assert.ok(!pending.has(idx));
            pending.set(idx, [first, to]);
        },
        async read(idx, a, b) {
            assert.deepEqual(pending.get(idx), [a, b]);
            pending.delete(idx);
            reads.push(idx);
            return Uint32Array.from(rows.slice(a - 1, b - 1).flat());
        },
    });
    return { g, pending, reads, writes };
}

test("four independent sequences stop at their own EOS and respect the position limit", async () => {
    const { g, pending, reads, writes } = simulate([
        [3, 11, 12, 13], [44, 3, 14, 15], [45, 46, 16, 17], [47, 48, 3, 19], [49, 50, 51, 20],
    ]);
    assert.deepEqual(await g.decode([8, 9]), [[], [11], [12, 14, 16], [13, 15, 17, 19, 20]]);
    assert.deepEqual(writes, [[8, 9], Array(4).fill([0, 2, 0, 3]).flat()]);
    assert.deepEqual(reads, [0, 1, 0]);
    assert.equal(pending.size, 0);
});

test("a pair that finishes early drains the other staging buffer exactly once", async () => {
    const { g, reads, pending } = simulate([[4, 3], [3, 7], [8, 9], [9, 10], [11, 12]]);
    assert.deepEqual(await g.decode([8, 9]), [[4], []]);
    assert.deepEqual(reads, [0, 1]);
    assert.equal(pending.size, 0);
});

test("a reused pair resets EOS and keeps decoding whichever slot is still active", async () => {
    const rows = [[3, 4], [0, 5], [0, 6], [0, 7], [0, 3]];
    const { g, writes, pending } = simulate(rows);
    assert.deepEqual(await g.decode([8, 9]), [[], [4, 5, 6, 7]]);
    for (const row of rows) row.reverse();
    assert.deepEqual(await g.decode([8, 9]), [[4, 5, 6, 7], []]);
    assert.deepEqual(writes[3], [0, 2, 0, 3, 0, 2, 0, 3]);
    assert.equal(pending.size, 0);
});

test("one chunk keeps flat results and incremental token callbacks", async () => {
    const { g } = simulate([[4], [5], [6], [3]]);
    const partial = [];
    assert.deepEqual(await g.decode([8, 9], { onToken: seq => partial.push([...seq]) }), [4, 5, 6]);
    assert.deepEqual(partial, [[4, 5]]);
    await assert.rejects(g.decode(Array(17).fill(1)), /prompt/);
});

test("a grouped plan inherits the tuned batch and drains the last partial batch", async t => {
    const root = Object.assign(new GpuDecoder(), { fast: true, batch: 64 });
    const { g, pending, reads } = simulate(Array.from({ length: 75 }, (_, i) =>
        [i === 2 ? 3 : 7, i === 68 ? 3 : 9]));
    t.mock.method(GpuDecoder, "tryPlan", async () => g);
    const pair = await root.grouped(2);
    assert.equal(pair.batch, 64);
    assert.equal(await root.grouped(2), pair);
    assert.deepEqual(await pair.decode([8, 9]), [[7, 7], Array(68).fill(9)]);
    assert.deepEqual(reads, [0, 1]);
    assert.equal(pending.size, 0);
});

test("an invalid grouped pipeline frees its buffers, retains the weights and falls back", async t => {
    const scopes = [];
    const device = {
        pushErrorScope(s) { scopes.push(s); },
        async popErrorScope() { return scopes.pop() === "validation" ? new Error("unsupported shader") : null; },
    };
    let released = 0, freed = 0, attempts = 0;
    const W = { norm: { destroy() { freed++; } } };
    const g = Object.assign(new GpuDecoder(), { device, slots: 1, W, fast: false });
    t.mock.method(GpuDecoder, "plan", (d, cfg, weights, maxp, slots) => {
        attempts++;
        assert.equal(weights, W);
        assert.equal(slots, 2);
        return { releaseBuffers() { released++; } };
    });
    assert.equal(await g.grouped(2), null);
    g.fast = true;
    assert.equal(await g.grouped(3), null);
    assert.equal(await g.grouped(2), null);
    assert.equal(await g.grouped(2), null);
    assert.deepEqual(scopes, []);
    assert.equal(attempts, 1);
    assert.equal(released, 1);
    assert.equal(freed, 0);
    g.dispose();
    assert.equal(freed, 1);
});

test("grouped decoder timings sum once across both chunks", () => {
    const timing = { features: 1, encoder: 5, decoder: 4.5, decoderSlots: 2, tokens: 10 };
    const profile = profileAsr([{ timing }, { timing }], 21);
    assert.equal(profile.decoderMs, 9);
    assert.equal(profile.otherMs, 0);
    assert.deepEqual(profile.chunks.map(c => c.decoderSlots), [2, 2]);
});

function decoderFixture(t) {
    const usage = globalThis.GPUBufferUsage;
    globalThis.GPUBufferUsage = { STORAGE: 1, UNIFORM: 2, COPY_DST: 4, COPY_SRC: 8, MAP_READ: 16 };
    t.after(() => {
        if (usage === undefined) delete globalThis.GPUBufferUsage;
        else globalThis.GPUBufferUsage = usage;
    });
    const device = {
        createBuffer: ({ size }) => ({ size }),
        queue: { writeBuffer(buffer, offset, data) { buffer.data = new Uint32Array(data); } },
        createShaderModule: options => options,
        createComputePipeline: ({ compute }) => ({ ...compute, getBindGroupLayout() { return this; } }),
        createBindGroup: ({ entries }) => entries.map(entry => entry.resource.buffer),
    };
    const cfg = { hidden: 1024, heads: 8, kv_heads: 4, head_dim: 128, layers: 1,
        inter: 3072, vocab: 16384, eps: 1e-5, rope_theta: 10000 };
    const projection = (K, N) => ({ q: {}, s: {}, m: {}, K, N, block: 64 });
    const weights = {
        emb: projection(1024, 16384), lm: projection(1024, 16384),
        "l0.qkv": projection(1024, 2048), "l0.cq": projection(1024, 1024),
        "l0.o": projection(1024, 1024), "l0.co": projection(1024, 1024),
        "l0.gateup": projection(1024, 6144), "l0.down": projection(3072, 1024),
        "l0.ln1": {}, "l0.ln2": {}, "l0.ln3": {}, "l0.qn": {}, "l0.kn": {}, "l0.cqn": {}, norm: {},
    };
    return { device, cfg, weights };
}

test("only fast Apple Metal 3 pairs unroll the 32 attention dots in order", t => {
    const { device, cfg, weights } = decoderFixture(t);
    const apple = { vendor: "apple", architecture: "metal-3" };
    function shader(info, slots = 2, fast = true) {
        device.adapterInfo = info;
        return GpuDecoder.plan(device, cfg, weights, 32, slots, fast).P.attn.module.code;
    }
    const unrolled = shader(apple);
    assert.match(unrolled, /K: array<vec4f>/);
    const dots = [...unrolled.matchAll(/dot\(qs\[(\d+)u\], K\[kr \/ 4u \+ (\d+)u\]\)/g)];
    assert.deepEqual(dots.map(([, q, k]) => [+q, +k]), Array.from({ length: 32 }, (_, i) => [i, i]));

    for (const source of [shader(undefined), shader({ ...apple, vendor: "other" }),
        shader({ ...apple, architecture: "metal-2" }), shader(apple, 2, false),
        shader(apple, 1), shader(apple, 4)]) {
        assert.match(source, /K: array<f32>/);
        assert.match(source, /dot\(qs\[i\], vec4<f32>\(K\[/);
    }
});

test("subgroup projections share pipelines by input width but bind independent output strides", t => {
    const { device, cfg, weights } = decoderFixture(t);
    const fast = GpuDecoder.plan(device, cfg, weights, 32, 2, true);
    const ops = fast.ops.filter(op => op?.[0].constants.WORDS);
    assert.equal(new Set(ops.map(([pipe]) => pipe)).size, 2);
    for (const [pipe] of ops) {
        assert.match(pipe.module.code, /if \(SLOTS >= 2u && states\[slot\]\.done != 0u\) \{ continue; \}/);
    }
    assert.deepEqual(ops.map(([pipe, bindings]) => [pipe.constants.WORDS, bindings[5].data[0]]), [
        [128, 2048], [128, 1024], [128, 2048], [128, 1024],
        [128, 6144], [384, 1024], [128, 16384],
    ]);
    const pair = GpuDecoder.plan(device, cfg, weights, 32, 2, false);
    const paired = pair.ops.filter(op => op?.[0] === pair.P.gemv);
    assert.deepEqual(paired.map(([, bindings]) => bindings[5].data[3]),
        [2048, 1024, 2048, 1024, 6144, 1024, 16384]);
    assert.match(pair.P.gemv.module.code, /states\[1\]\.done/);
    const portable = GpuDecoder.plan(device, cfg, weights, 32, 1, false);
    const fallback = portable.ops.filter(op => op?.[0] === portable.P.gemv);
    assert.equal(fallback.length, ops.length);
    assert.deepEqual([...fallback[5][1][5].data], [3072, 1024, 8, 0]);
});

test("slow readbacks map both buffers immediately but consume outputs in submission order", async () => {
    const { g } = simulate(Array(128).fill([0]));
    const order = [], maps = [Promise.withResolvers(), Promise.withResolvers()];
    g.batch = 64;
    g.steps = (_from, _to, _first, idx) => order.push("submit " + idx);
    g.read = idx => {
        order.push("read " + idx);
        return maps[idx].promise;
    };
    const output = g.decode([1, 2]);
    assert.deepEqual(order, ["submit 0", "read 0", "submit 1", "read 1"]);
    maps[1].resolve(Uint32Array.of(5, 3));
    maps[0].resolve(Uint32Array.of(4));
    assert.deepEqual(await output, [4, 5]);
});

test("early EOS still waits for a speculative slow map and reports its failure", async () => {
    const { g } = simulate(Array(128).fill([0]));
    const first = Promise.withResolvers();
    g.batch = 64;
    g.read = idx => idx ? Promise.reject(new Error("lost device")) : first.promise;
    const out = g.decode([1, 2]);
    await new Promise(resolve => setImmediate(resolve));
    first.resolve(Uint32Array.of(3));
    await assert.rejects(out, /lost device/);
});

test("a throwing token callback drains a pending map before decoder reuse", async () => {
    const { g } = simulate(Array(128).fill([0]));
    const pending = Promise.withResolvers();
    let drained = false;
    g.batch = 64;
    g.read = async idx => {
        if (idx) { await pending.promise; drained = true; }
        return Uint32Array.of(4);
    };
    const out = g.decode([1, 2], { onToken() { throw Error("interrupted"); } });
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(drained, false);
    pending.resolve();
    await assert.rejects(out, /interrupted/);
    assert.equal(drained, true);
});
