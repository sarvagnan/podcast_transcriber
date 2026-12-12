// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// Hand-written WebGPU decoder for Cohere Transcribe 2 Nano: one command buffer of ~60 dispatches per token.
//
// ONNX Runtime spends most of a decoder step on per-node CPU work (shape handling, allocation, bind groups),
// not on the GPU. Here the whole step is pre-planned: weights, KV caches and bind groups are created once,
// each token is one compute pass, and the greedy argmax runs on the GPU so only 4 bytes come back. The next
// step is submitted before the previous token is read back, so the GPU never waits for JavaScript.
// Steps go to the GPU in batches: the position, the prompt and the fed-back token all live on the GPU, so a batch
// of steps is one submission and one read back of its tokens. Once the end token comes out, the steps still queued
// skip their work (see "done"), so running a few past the end costs little.
//
// Weights come from decoder.bin (scripts/export_webgpu.py): the same 4-bit values ONNX Runtime uses, stored as
// q [N, K/2] bytes (low nibble first) with per-block (32 or 64) f32 scale and min (value = q * scale + min).
// The numpy twin of this file is scripts/ref_decoder.py.
const WG = 256;
const MAXT = 2048; // max keys per attention (decoder positions, or encoder frames of a 35 s chunk)
const MAXPROMPT = 16;
/** The decode's state on the GPU: the step's position, the prompt's length, whether the end token has come out, and
 * the end token. Only the argmax (the last dispatch of a step) writes it. */
const STATE = `struct S { pos: u32, plen: u32, done: u32, eos: u32 }`;
const GEMV = /* wgsl */ `${STATE}
struct P { K: u32, N: u32, wpb: u32 } // wpb: u32 words per quantization block
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> mn: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@group(0) @binding(6) var<storage, read> st: S;
var<workgroup> part: array<f32, 256>;
// 8 rows per workgroup, 32 lanes per row; each lane walks the row's u32 words (8 weights each)
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let row = wg.x * 8u + li / 32u;
  let lane = li % 32u;
  let words = p.K / 8u;
  let nb = words / p.wpb;
  var acc = 0.0;
  if (row < p.N && st.done == 0u) {
    for (var w = lane; w < words; w += 32u) {
      let v = q[row * words + w];
      let a = x[w * 2u];
      let b = x[w * 2u + 1u];
      let lo = vec4<f32>(f32(v & 15u), f32((v >> 4u) & 15u), f32((v >> 8u) & 15u), f32((v >> 12u) & 15u));
      let hi = vec4<f32>(f32((v >> 16u) & 15u), f32((v >> 20u) & 15u), f32((v >> 24u) & 15u), f32(v >> 28u));
      let blk = row * nb + w / p.wpb;
      acc += sc[blk] * (dot(lo, a) + dot(hi, b)) + mn[blk] * (dot(a, vec4<f32>(1.0)) + dot(b, vec4<f32>(1.0)));
    }
  }
  part[li] = acc;
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (lane < s) { part[li] += part[li + s]; }
    workgroupBarrier();
  }
  if (lane == 0u && row < p.N) { y[row] = part[li]; }
}`;
const EMBED = /* wgsl */ `${STATE}
@group(0) @binding(0) var<storage, read> tok: array<u32>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> mn: array<f32>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;
@group(0) @binding(5) var<storage, read> st: S;
@group(0) @binding(6) var<storage, read> prompt: array<u32>;
override E: u32;
override BS: u32;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let e = g.x;
  if (e >= E) { return; }
  let t = select(tok[0], prompt[st.pos], st.pos < st.plen); // the prompt, then the last step's pick
  let v = q[t * (E / 8u) + e / 8u];
  let blk = t * (E / BS) + e / BS;
  x[e] = f32((v >> (4u * (e % 8u))) & 15u) * sc[blk] + mn[blk];
}`;
// x += d (if add), h = rms(x) * w, over E elements, one workgroup
const NORM = /* wgsl */ `
struct P { add: u32, eps: f32 }
@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<storage, read> d: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> h: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
override E: u32;
var<workgroup> part: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var ss = 0.0;
  for (var i = li; i < E; i += 256u) {
    var v = x[i];
    if (p.add == 1u) { v += d[i]; x[i] = v; }
    ss += v * v;
  }
  part[li] = ss;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) { part[li] += part[li + s]; }
    workgroupBarrier();
  }
  let r = 1.0 / sqrt(part[0] / f32(E) + p.eps);
  for (var i = li; i < E; i += 256u) { h[i] = x[i] * r * w[i]; }
}`;
// per-head RMSNorm, then (optionally) RoPE; q heads go to qo, k/v heads are written into the KV cache at pos.
// One workgroup per head, D = 128 threads.
const HEADS = /* wgsl */ `${STATE}
struct P { nq: u32, nk: u32, rope: u32, maxp: u32, eps: f32 }
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> qn: array<f32>;
@group(0) @binding(2) var<storage, read> kn: array<f32>;
@group(0) @binding(3) var<storage, read> cs: array<vec2<f32>>; // [pos][i] = (cos, sin)
@group(0) @binding(4) var<storage, read_write> qo: array<f32>;
@group(0) @binding(5) var<storage, read_write> kc: array<f32>;
@group(0) @binding(6) var<storage, read_write> vc: array<f32>;
@group(0) @binding(7) var<uniform> p: P;
@group(0) @binding(8) var<storage, read> st: S;
var<workgroup> y: array<f32, 128>;
var<workgroup> part: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let hd = wg.x;
  let isq = hd < p.nq;
  let v = qkv[hd * 128u + d];
  part[d] = v * v;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (d < s) { part[d] += part[d + s]; }
    workgroupBarrier();
  }
  let r = 1.0 / sqrt(part[0] / 128.0 + p.eps);
  y[d] = v * r * select(kn[d], qn[d], isq);
  workgroupBarrier();
  var o = y[d];
  if (p.rope == 1u) {
    let c = cs[st.pos * 64u + d % 64u];
    let other = y[(d + 64u) % 128u]; // rotate_half partner
    o = select(y[d] * c.x + other * c.y, y[d] * c.x - other * c.y, d < 64u);
  }
  if (isq) {
    qo[hd * 128u + d] = o;
  } else {
    let kh = hd - p.nq;
    let at = (kh * p.maxp + st.pos) * 128u + d;
    kc[at] = o;
    vc[at] = qkv[(p.nq + p.nk + kh) * 128u + d];
  }
}`;
// one query position, one workgroup per query head, D = 128 threads
const ATTN = /* wgsl */ `${STATE}
struct P { T: u32, usePos: u32, rep: u32, headStride: u32, base: u32, scale: f32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> st: S;
var<workgroup> qs: array<vec4<f32>, 32>;
var<workgroup> sc: array<f32, ${MAXT}>;
var<workgroup> part: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let h = wg.x;
  let T = select(select(p.T, st.pos + 1u, p.usePos == 1u), 0u, st.done != 0u); // nothing to do after the end
  let kb = p.base + (h / p.rep) * p.headStride;
  if (d < 32u) {
    let b = h * 128u + d * 4u;
    qs[d] = vec4<f32>(q[b], q[b + 1u], q[b + 2u], q[b + 3u]);
  }
  workgroupBarrier();
  var m = -3.0e38;
  for (var j = d; j < T; j += 128u) {
    let kr = kb + j * 128u;
    var s = 0.0;
    for (var i = 0u; i < 32u; i++) {
      s += dot(qs[i], vec4<f32>(K[kr + i * 4u], K[kr + i * 4u + 1u], K[kr + i * 4u + 2u], K[kr + i * 4u + 3u]));
    }
    s *= p.scale;
    sc[j] = s;
    m = max(m, s);
  }
  part[d] = m;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (d < s) { part[d] = max(part[d], part[d + s]); }
    workgroupBarrier();
  }
  let mx = part[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var j = d; j < T; j += 128u) {
    let e = exp(sc[j] - mx);
    sc[j] = e;
    sum += e;
  }
  part[d] = sum;
  workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) {
    if (d < s) { part[d] += part[d + s]; }
    workgroupBarrier();
  }
  let total = part[0];
  var acc = 0.0;
  for (var j = 0u; j < T; j++) { acc += sc[j] * V[kb + j * 128u + d]; }
  o[h * 128u + d] = acc / total;
}`;
const SILU = /* wgsl */ `
@group(0) @binding(0) var<storage, read> gu: array<f32>;
@group(0) @binding(1) var<storage, read_write> m: array<f32>;
override I: u32;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= I) { return; }
  let a = gu[i];
  m[i] = a / (1.0 + exp(-a)) * gu[I + i];
}`;
// greedy pick over the logits; ties go to the lowest index (as argmax does). It ends the step: the pick is fed to
// the next step and kept in hist, the end token sets done, and the position moves on.
const ARGMAX = /* wgsl */ `${STATE}
@group(0) @binding(0) var<storage, read> l: array<f32>;
@group(0) @binding(1) var<storage, read_write> tok: array<u32>;
@group(0) @binding(2) var<storage, read_write> st: S;
@group(0) @binding(3) var<storage, read_write> hist: array<u32>;
override V: u32;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var v = -3.0e38;
  var k = 0u;
  for (var i = li; i < V; i += 256u) { if (l[i] > v) { v = l[i]; k = i; } }
  bv[li] = v; bi[li] = k;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) {
      let ov = bv[li + s]; let oi = bi[li + s];
      if (ov > bv[li] || (ov == bv[li] && oi < bi[li])) { bv[li] = ov; bi[li] = oi; }
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    let t = bi[0];
    tok[0] = t;
    if (st.pos + 1u >= st.plen) { // past the prompt: a generated token
      hist[st.pos] = select(t, st.eos, st.done != 0u);
      if (t == st.eos) { st.done = 1u; }
    }
    st.pos += 1u;
  }
}`;
export class GpuDecoder {
    device;
    cfg;
    maxp;
    W;
    B;
    P;
    staging;
    /** where in ops the cross-attention dispatches go (null until setCross()) */
    crossOps;
    ops;
    bind;
    uni;
    u32f32;
    /**
     * @param device the device ONNX Runtime uses (so encoder outputs can be read directly)
     * @param meta decoder.json
     * @param bin decoder.bin
     * @param maxPositions KV cache length
     */
    static async create(device, meta, bin, maxPositions = 512) {
        const g = new GpuDecoder();
        g.device = device;
        g.cfg = meta.config;
        g.maxp = maxPositions;
        const c = g.cfg, U = GPUBufferUsage;
        const E = c.hidden, H = c.heads, KVH = c.kv_heads, D = c.head_dim;
        if (D !== 128)
            throw new Error("gpu decoder assumes head_dim 128");
        const upload = (bytes, usage = U.STORAGE) => {
            const b = device.createBuffer({ size: Math.max(16, Math.ceil(bytes.byteLength / 16) * 16), usage: usage | U.COPY_DST, mappedAtCreation: true });
            new Uint8Array(b.getMappedRange()).set(new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength));
            b.unmap();
            return b;
        };
        const tensor = (name) => {
            const t = meta.tensors[name]; // the ".q", ".s", ".m" parts and plain tensors
            return upload(new Uint8Array(bin, t.offset, t.size));
        };
        const W = {};
        for (const [name, t] of Object.entries(meta.tensors)) {
            if (t.K)
                W[name] = { q: tensor(name + ".q"), s: tensor(name + ".s"), m: tensor(name + ".m"), K: t.K, N: t.N, block: t.block };
            else if (!/\.(q|s|m)$/.test(name))
                W[name] = tensor(name);
        }
        g.W = W;
        // decoder.json says which names are quantized matrices and which plain tensors
        const wq = (n) => W[n], wb = (n) => W[n];
        const buf = (n, usage = U.STORAGE) => device.createBuffer({ size: Math.max(16, n * 4), usage: usage | U.COPY_DST | U.COPY_SRC });
        const uni = (words) => {
            const b = device.createBuffer({ size: Math.max(16, words.byteLength), usage: U.UNIFORM | U.COPY_DST });
            device.queue.writeBuffer(b, 0, words);
            return b;
        };
        const u32f32 = (...vals) => {
            const a = new ArrayBuffer(Math.ceil(vals.length / 4) * 16), dv = new DataView(a);
            vals.forEach((v, i) => (typeof v === "object" ? dv.setFloat32(i * 4, v.f, true) : dv.setUint32(i * 4, v, true)));
            return a;
        };
        // RoPE table in float64 -> f32, as interleaved (cos, sin) pairs
        const cs = new Float32Array(maxPositions * 64 * 2);
        for (let pos = 0; pos < maxPositions; pos++)
            for (let i = 0; i < 64; i++) {
                const a = pos / Math.pow(c.rope_theta, (2 * i) / D);
                cs[(pos * 64 + i) * 2] = Math.cos(a);
                cs[(pos * 64 + i) * 2 + 1] = Math.sin(a);
            }
        const B = g.B = {
            x: buf(E), h: buf(E), d: buf(E), qkv: buf((H + 2 * KVH) * D), q: buf(H * D), att: buf(H * D),
            gu: buf(2 * c.inter), m: buf(c.inter), logits: buf(c.vocab), tok: buf(4), state: buf(4), prompt: buf(MAXPROMPT), hist: buf(maxPositions),
            k: [...Array(c.layers)].map(() => buf(KVH * maxPositions * D)),
            v: [...Array(c.layers)].map(() => buf(KVH * maxPositions * D)),
            cs: upload(cs),
        };
        g.staging = [0, 1].map(() => device.createBuffer({ size: maxPositions * 4, usage: U.MAP_READ | U.COPY_DST }));
        const pipe = (code, constants = {}) => device.createComputePipeline({
            layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main", constants },
        });
        const P = g.P = {
            gemv: pipe(GEMV), embed: pipe(EMBED, { E, BS: wq("emb").block }), norm: pipe(NORM, { E }), heads: pipe(HEADS), attn: pipe(ATTN),
            silu: pipe(SILU, { I: c.inter }), argmax: pipe(ARGMAX, { V: c.vocab }),
        };
        const bind = (p, bufs) => device.createBindGroup({
            layout: p.getBindGroupLayout(0),
            entries: bufs.map((b, i) => ({ binding: i, resource: "buffer" in b ? b : { buffer: b } })),
        });
        // the step as a list of [pipeline, bindGroup, workgroups]
        const ops = [];
        const gemv = (x, w, y) => ops.push([P.gemv, bind(P.gemv, [x, w.q, w.s, w.m, y, uni(u32f32(w.K, w.N, w.block / 8)), B.state]), Math.ceil(w.N / 8)]);
        const norm = (add, w) => ops.push([P.norm, bind(P.norm, [B.x, B.d, w, B.h, uni(u32f32(add, { f: c.eps }))]), 1]);
        ops.push([P.embed, bind(P.embed, [B.tok, wq("emb").q, wq("emb").s, wq("emb").m, B.x, B.state, B.prompt]), Math.ceil(E / WG)]);
        g.crossOps = [];
        for (let i = 0; i < c.layers; i++) {
            const l = `l${i}`;
            norm(i === 0 ? 0 : 1, wb(`${l}.ln1`));
            gemv(B.h, wq(`${l}.qkv`), B.qkv);
            ops.push([P.heads, bind(P.heads, [B.qkv, wb(`${l}.qn`), wb(`${l}.kn`), B.cs, B.q, B.k[i], B.v[i],
                    uni(u32f32(H, KVH, 1, maxPositions, { f: c.eps })), B.state]), H + KVH]);
            ops.push([P.attn, bind(P.attn, [B.q, B.k[i], B.v[i], B.att, uni(u32f32(0, 1, H / KVH, maxPositions * D, 0, { f: D ** -0.5 })), B.state]), H]);
            gemv(B.att, wq(`${l}.o`), B.d);
            norm(1, wb(`${l}.ln2`));
            gemv(B.h, wq(`${l}.cq`), B.qkv);
            // q-norm only (no rope, no cache): nk = 0 so every workgroup is a q head
            ops.push([P.heads, bind(P.heads, [B.qkv, wb(`${l}.cqn`), wb(`${l}.cqn`), B.cs, B.q, B.k[i], B.v[i],
                    uni(u32f32(H, 0, 0, maxPositions, { f: c.eps })), B.state]), H]);
            g.crossOps.push(ops.length);
            ops.push(null); // cross-attention, bound per chunk in setCross()
            gemv(B.att, wq(`${l}.co`), B.d);
            norm(1, wb(`${l}.ln3`));
            gemv(B.h, wq(`${l}.gateup`), B.gu);
            ops.push([P.silu, bind(P.silu, [B.gu, B.m]), Math.ceil(c.inter / WG)]);
            gemv(B.m, wq(`${l}.down`), B.d);
        }
        norm(1, wb("norm"));
        gemv(B.h, wq("lm"), B.logits);
        ops.push([P.argmax, bind(P.argmax, [B.logits, B.tok, B.state, B.hist]), 1]);
        g.ops = ops;
        g.bind = bind;
        g.uni = uni;
        g.u32f32 = u32f32;
        return g;
    }
    /** Point cross-attention at the encoder's K/V ([L, H, S, D] f32 GPU buffers) for the next decode(). */
    setCross(crossK, crossV, S) {
        if (S > MAXT)
            throw new Error(`encoder length ${S} > ${MAXT}`);
        const c = this.cfg, D = c.head_dim, H = c.heads;
        const size = c.layers * H * S * D * 4;
        this.crossOps.forEach((at, i) => {
            this.ops[at] = [this.P.attn, this.bind(this.P.attn, [this.B.q, { buffer: crossK, size }, { buffer: crossV, size }, this.B.att,
                    this.uni(this.u32f32(S, 0, 1, S * D, i * H * S * D, { f: D ** -0.5 })), this.B.state]), H];
        });
    }
    /** Tokens per read back: a batch of steps is one submission, and its tokens come back together. */
    batch = 8;
    /** Queue steps [from, to) as one submission, then copy the tokens they make (from `first` on) to staging[idx]. */
    steps(from, to, first, idx) {
        const enc = this.device.createCommandEncoder();
        const pass = enc.beginComputePass();
        for (let p = from; p < to; p++)
            for (const [pl, bg, n] of this.ops) { // setCross() has filled the cross-attention slots
                pass.setPipeline(pl);
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(n);
            }
        pass.end();
        if (to > first)
            enc.copyBufferToBuffer(this.B.hist, first * 4, this.staging[idx], first * 4, (to - first) * 4);
        this.device.queue.submit([enc.finish()]);
    }
    /** Tokens [from, to) of staging[idx]. */
    async read(idx, from, to) {
        const s = this.staging[idx];
        await s.mapAsync(GPUMapMode.READ); // the whole 2 KB: mapped ranges must start on 8 bytes
        const t = new Uint32Array(s.getMappedRange()).slice(from, to);
        s.unmap();
        return t;
    }
    /** Greedy decode after the prompt; returns the generated token ids (without EOS). */
    async decode(prompt, { eos = 3, maxLength = this.maxp, onToken } = {}) {
        if (prompt.length > MAXPROMPT)
            throw new Error(`prompt of ${prompt.length} tokens > ${MAXPROMPT}`);
        const q = this.device.queue, end = Math.min(maxLength, this.maxp), P = prompt.length;
        q.writeBuffer(this.B.prompt, 0, Uint32Array.from(prompt));
        q.writeBuffer(this.B.state, 0, Uint32Array.of(0, P, 0, eos));
        // two batches in flight: the next one is queued while this one's tokens are read back. The first token comes
        // from the prompt's last step; steps after the end token skip their work.
        const out = [];
        const K = Math.max(1, this.batch);
        const batches = []; // [first token position, end] of each batch queued
        let next = 0, idx = 0;
        const queue = () => {
            if (next >= end)
                return;
            const from = next, to = Math.min(end, from === 0 ? P - 1 + K : from + K);
            this.steps(from, to, Math.max(from, P - 1), (idx + batches.length) % 2);
            batches.push([Math.max(from, P - 1), to]);
            next = to;
        };
        queue();
        queue();
        while (batches.length) {
            const [a, b] = batches.shift();
            const toks = await this.read(idx, a, b);
            idx = 1 - idx;
            const stop = toks.indexOf(eos);
            for (const t of stop < 0 ? toks : toks.subarray(0, stop))
                out.push(t);
            if (stop >= 0 || next >= end && !batches.length) {
                for (const [c, d] of batches)
                    await this.read(idx, c, d); // let the queued batch finish
                break;
            }
            onToken?.(out);
            queue();
        }
        return out;
    }
}
