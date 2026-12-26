// Adapted for Podcast Transcriber from rjwittams/earshot (Apache-2.0). See LICENSE.
// Hand-written WebGPU decoder for Cohere Transcribe 2 Nano: one command buffer of ~60 dispatches per token.
//
// ONNX Runtime spends most of a decoder step on per-node CPU work (shape handling, allocation, bind groups),
// not on the GPU. Here the whole step is pre-planned: weights, KV caches and bind groups are created once,
// the greedy argmax runs on the GPU so only 4 bytes per token come back. Each pass processes
// multiple steps, and the next pass is queued before reading the previous one.
// Steps go to the GPU in batches: the position, the prompt and the fed-back token all live on the GPU, so a batch
// of steps is one submission and one read back of its tokens. Once every chunk has ended, queued steps skip the
// matrix products and attention loops (see "done").
//
// Weights come from decoder.bin (scripts/export_webgpu.py): the same 4-bit values ONNX Runtime uses, stored as
// q [N, K/2] bytes (low nibble first) with per-block (32 or 64) f32 scale and min (value = q * scale + min).
// The numpy twin of this file is scripts/ref_decoder.py.
import { DEFAULT_BATCH, SLOW_BATCH } from "./readback.js";
import { desktopWithoutHints } from "./desktop.js";

const WG = 256;
const MAXT = 2048; // max keys per attention (decoder positions, or encoder frames of a 35 s chunk)
const MAXPROMPT = 16;
// A second chunk retains its encoder tensors and needs its own KV cache.
// Only expand to unreported memory on desktops with measured slow reads.
export function defaultDecoderSlots(browser, slowReadback = false) {
    if (slowReadback && desktopWithoutHints(browser)) return 2;
    return browser?.deviceMemory >= 8 && browser.userAgentData?.mobile === false ? 2 : 1;
}
/** The decode's state on the GPU: the step's position, the prompt's length, whether the end token has come out, and
 * the end token. Only the argmax (the last dispatch of a step) writes it. */
const STATE = `struct S { pos: u32, plen: u32, done: u32, eos: u32 }`;
// Keep the same 32-lane reduction for each chunk. When reads are slow,
// a second accumulator shares the unpacked weights and the barriers.
function portableGemv(pair) {
    const value = pair ? "vec2f" : "f32";
    return /* wgsl */ `${STATE}
struct P { K: u32, N: u32, wpb: u32, stride: u32 } // wpb: u32 words per quantization block
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> mn: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@group(0) @binding(6) var<storage, read> states: array<S>;
var<workgroup> part: array<${value}, 256>;
// 8 rows per workgroup, 32 lanes per row; each lane walks the row's u32 words (8 weights each)
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let row = wg.x * 8u + li / 32u;
  let lane = li % 32u;
  let words = p.K / 8u;
  let nb = words / p.wpb;
  var acc = ${value}(0.0);
  let done = ${pair ? "(states[0].done & states[1].done)" : "states[0].done"};
  if (row < p.N && done == 0u) {
    for (var w = lane; w < words; w += 32u) {
      let v = q[row * words + w];
      let a = x[w * 2u];
      let b = x[w * 2u + 1u];
      let lo = vec4<f32>(f32(v & 15u), f32((v >> 4u) & 15u), f32((v >> 8u) & 15u), f32((v >> 12u) & 15u));
      let hi = vec4<f32>(f32((v >> 16u) & 15u), f32((v >> 20u) & 15u), f32((v >> 24u) & 15u), f32(v >> 28u));
      let blk = row * nb + w / p.wpb;
      acc${pair ? ".x" : ""} += sc[blk] * (dot(lo, a) + dot(hi, b)) + mn[blk] * (dot(a, vec4<f32>(1.0)) + dot(b, vec4<f32>(1.0)));${pair ? `
      let c = x[p.K / 4u + w * 2u];
      let d = x[p.K / 4u + w * 2u + 1u];
      acc.y += sc[blk] * (dot(lo, c) + dot(hi, d)) + mn[blk] * (dot(c, vec4<f32>(1.0)) + dot(d, vec4<f32>(1.0)));` : ""}
    }
  }
  part[li] = acc;
  workgroupBarrier();
  for (var s = 16u; s > 0u; s >>= 1u) {
    if (lane < s) { part[li] += part[li + s]; }
    workgroupBarrier();
  }
  if (lane == 0u && row < p.N) {
    ${pair ? "y[row] = part[li].x; y[p.stride + row] = part[li].y;" : "y[row] = part[li];"}
  }
}`;
}

// One 32-lane subgroup per row. The whole subgroup loads the same
// 64-weight blocks for every active chunk and reuses each unpacked word.
// XOR offsets keep the portable reduction tree's summation order for lane 0.
const GEMV32 = /* wgsl */ `
${STATE}
struct P { stride: u32 } // output stride in floats
override WORDS: u32; // eight weights per word
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> mn: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@group(0) @binding(5) var<uniform> p: P;
@group(0) @binding(6) var<storage, read> states: array<S>;
@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(subgroup_invocation_id) lane: u32) {
  let row = wg.x;
  let nb = WORDS >> 3u;
  var acc: array<f32, SLOTS>;
  // Check once per row. A finished slot may still receive scratch values
  // while its partner runs, but argmax keeps its history pinned to EOS.
  var done = 1u;
  for (var slot = 0u; slot < SLOTS; slot++) { done &= states[slot].done; }
  if (done == 0u) {
    for (var w = lane; w < WORDS; w += 32u) {
      let v = q[row * WORDS + w];
      let even = vec4f(unpack4xU8(v & 0x0f0f0f0fu));
      let odd = vec4f(unpack4xU8((v >> 4u) & 0x0f0f0f0fu));
      let lo = vec4f(even.x, odd.x, even.y, odd.y);
      let hi = vec4f(even.z, odd.z, even.w, odd.w);
      let blk = row * nb + (w >> 3u);
      let scale = sc[blk];
      let bias = mn[blk];
      for (var slot = 0u; slot < SLOTS; slot++) {
        // With four slots, skipping ended chunks saves enough work to pay for this branch.
        if (SLOTS == 4u && states[slot].done != 0u) { continue; }
        let base = slot * (WORDS * 2u) + w * 2u;
        let a = x[base];
        let b = x[base + 1u];
        acc[slot] += scale * (dot(lo, a) + dot(hi, b)) + bias * (dot(a, vec4f(1.0)) + dot(b, vec4f(1.0)));
      }
    }
  }
  for (var slot = 0u; slot < SLOTS; slot++) {
    var value = acc[slot];
    value += subgroupShuffleXor(value, 16u);
    value += subgroupShuffleXor(value, 8u);
    value += subgroupShuffleXor(value, 4u);
    value += subgroupShuffleXor(value, 2u);
    value += subgroupShuffleXor(value, 1u);
    if (lane == 0u) { y[slot * p.stride + row] = value; }
  }
}`;
const EMBED = /* wgsl */ `${STATE}
@group(0) @binding(0) var<storage, read> tok: array<u32>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<f32>;
@group(0) @binding(3) var<storage, read> mn: array<f32>;
@group(0) @binding(4) var<storage, read_write> x: array<f32>;
@group(0) @binding(5) var<storage, read> states: array<S>;
@group(0) @binding(6) var<storage, read> prompt: array<u32>;
override E: u32;
override BS: u32;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let e = g.x;
  if (e >= E) { return; }
  let st = states[g.y];
  var t = tok[g.y];
  if (st.pos < st.plen) { t = prompt[st.pos]; }
  let v = q[t * (E / 8u) + e / 8u];
  let blk = t * (E / BS) + e / BS;
  x[g.y * E + e] = f32((v >> (4u * (e % 8u))) & 15u) * sc[blk] + mn[blk];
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
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  var ss = 0.0;
  for (var i = li; i < E; i += 256u) {
    var v = x[wg.y * E + i];
    if (p.add == 1u) { v += d[wg.y * E + i]; x[wg.y * E + i] = v; }
    ss += v * v;
  }
  part[li] = ss;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) { part[li] += part[li + s]; }
    workgroupBarrier();
  }
  let r = 1.0 / sqrt(part[0] / f32(E) + p.eps);
  for (var i = li; i < E; i += 256u) { h[wg.y * E + i] = x[wg.y * E + i] * r * w[i]; }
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
@group(0) @binding(8) var<storage, read> states: array<S>;
var<workgroup> y: array<f32, 128>;
var<workgroup> part: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let st = states[wg.y];
  let hd = wg.x;
  let isq = hd < p.nq;
  let v = qkv[wg.y * QKV + hd * 128u + d];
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
    qo[wg.y * HIDDEN + hd * 128u + d] = o;
  } else {
    let kh = hd - p.nq;
    let at = ((wg.y * p.nk + kh) * p.maxp + st.pos) * 128u + d;
    kc[at] = o;
    vc[at] = qkv[wg.y * QKV + (p.nq + p.nk + kh) * 128u + d];
  }
}`;
// one query position, one workgroup per query head, D = 128 threads
function attention(unroll) {
    // Both KV caches and encoder keys have 128 floats per head, so kr is
    // always vec4-aligned. Expose the loads without reordering the sum.
    const score = unroll ? Array.from({ length: 32 }, (_, i) =>
        `s += dot(qs[${i}u], K[kr / 4u + ${i}u]);`).join("\n    ") : /* wgsl */ `for (var i = 0u; i < 32u; i++) {
      s += dot(qs[i], vec4<f32>(K[kr + i * 4u], K[kr + i * 4u + 1u], K[kr + i * 4u + 2u], K[kr + i * 4u + 3u]));
    }`;
    return /* wgsl */ `${STATE}
struct P { T: u32, usePos: u32, rep: u32, headStride: u32, base: u32, scale: f32, slot: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<${unroll ? "vec4f" : "f32"}>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> states: array<S>;
var<workgroup> qs: array<vec4<f32>, 32>;
var<workgroup> sc: array<f32, ${MAXT}>;
var<workgroup> part: array<f32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) d: u32) {
  let slot = wg.y + p.slot;
  let st = states[slot];
  let h = wg.x;
  let T = select(select(p.T, st.pos + 1u, p.usePos == 1u), 0u, st.done != 0u); // nothing to do after the end
  let kb = p.base + wg.y * KV_SIZE + (h / p.rep) * p.headStride;
  if (d < 32u) {
    let b = slot * HIDDEN + h * 128u + d * 4u;
    qs[d] = vec4<f32>(q[b], q[b + 1u], q[b + 2u], q[b + 3u]);
  }
  workgroupBarrier();
  var m = -3.0e38;
  for (var j = d; j < T; j += 128u) {
    let kr = kb + j * 128u;
    var s = 0.0;
    ${score}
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
  // Expose independent value loads while summing in the original order.
  var j = 0u;
  for (; j + 8u <= T; j += 8u) {
    let at = kb + j * 128u + d;
    acc += sc[j + 0u] * V[at + 0u];
    acc += sc[j + 1u] * V[at + 128u];
    acc += sc[j + 2u] * V[at + 256u];
    acc += sc[j + 3u] * V[at + 384u];
    acc += sc[j + 4u] * V[at + 512u];
    acc += sc[j + 5u] * V[at + 640u];
    acc += sc[j + 6u] * V[at + 768u];
    acc += sc[j + 7u] * V[at + 896u];
  }
  for (; j < T; j++) { acc += sc[j] * V[kb + j * 128u + d]; }
  o[slot * HIDDEN + h * 128u + d] = acc / select(total, 1.0, T == 0u);
}`;
}
const SILU = /* wgsl */ `
@group(0) @binding(0) var<storage, read> gu: array<f32>;
@group(0) @binding(1) var<storage, read_write> m: array<f32>;
override I: u32;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x;
  if (i >= I) { return; }
  let base = g.y * I * 2u + i;
  let a = gu[base];
  m[g.y * I + i] = a / (1.0 + exp(-a)) * gu[base + I];
}`;
// greedy pick over the logits; ties go to the lowest index (as argmax does). It ends the step: the pick is fed to
// the next step and kept in hist, the end token sets done, and the position moves on.
const ARGMAX = /* wgsl */ `${STATE}
@group(0) @binding(0) var<storage, read> l: array<f32>;
@group(0) @binding(1) var<storage, read_write> tok: array<u32>;
@group(0) @binding(2) var<storage, read_write> states: array<S>;
@group(0) @binding(3) var<storage, read_write> hist: array<u32>;
override V: u32;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  var v = -3.0e38;
  var k = 0u;
  for (var i = li; i < V; i += 256u) {
    let score = l[wg.y * V + i];
    if (score > v) { v = score; k = i; }
  }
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
    tok[wg.y] = t;
    if (states[wg.y].pos + 1u >= states[wg.y].plen) { // past the prompt: a generated token
      hist[states[wg.y].pos * SLOTS + wg.y] = select(t, states[wg.y].eos, states[wg.y].done != 0u);
      if (t == states[wg.y].eos) { states[wg.y].done = 1u; }
    }
    states[wg.y].pos += 1u;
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
    buffers = [];
    crossParams = [];
    u32f32;
    /**
     * @param device the device ONNX Runtime uses (so encoder outputs can be read directly)
     * @param meta decoder.json
     * @param bin decoder.bin
     * @param maxPositions KV cache length
     */
    static async create(device, meta, bin, maxPositions = 512) {
        const U = GPUBufferUsage;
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
        const info = device.adapterInfo;
        const fast = device.features.has("subgroups") &&
            info?.subgroupMinSize === 32 && info.subgroupMaxSize === 32 &&
            Object.values(W).every(w => !w.K || (w.block === 64 && w.K % 64 === 0));
        if (fast) {
            const decoder = await GpuDecoder.tryPlan(device, meta.config, W, maxPositions, 1);
            if (decoder) return decoder;
        }
        return GpuDecoder.plan(device, meta.config, W, maxPositions, 1, false);
    }
    // A failed optional pipeline must leave the portable decoder usable.
    static async tryPlan(device, cfg, weights, maxPositions, slots, fast = true) {
        device.pushErrorScope("out-of-memory");
        device.pushErrorScope("validation");
        let plan, validation, memory;
        try {
            plan = GpuDecoder.plan(device, cfg, weights, maxPositions, slots, fast);
        } catch (error) {
            console.warn("Decoder optimization unavailable", error);
        } finally {
            validation = device.popErrorScope();
            memory = device.popErrorScope();
        }
        const errors = await Promise.all([validation, memory]);
        if (errors.some(Boolean)) {
            plan?.releaseBuffers();
            return null;
        }
        return plan ?? null;
    }
    // Independent chunks share weights, but each has its own KV cache,
    // token history and EOS flag. Cache one extra plan per session.
    async grouped(slots) {
        if (slots !== 2 && !(this.fast && slots === 4)) return null;
        if (!this.fast && !this.slowReadback) return null;
        if (this.groupSize !== slots) {
            this.group?.releaseBuffers();
            this.groupSize = slots;
            this.group = await GpuDecoder.tryPlan(this.device, this.cfg, this.W, this.maxp, slots, this.fast);
            if (this.group) this.group.batch = this.batch;
        }
        return this.group;
    }
    releaseBuffers() {
        for (const buffer of this.buffers) buffer.destroy();
        this.buffers.length = 0;
    }
    dispose() {
        this.releaseBuffers();
        this.group?.releaseBuffers();
        // Only the single-chunk decoder owns the shared model weights.
        if (this.slots === 1) {
            for (const w of Object.values(this.W)) {
                if (w.K) for (const buffer of [w.q, w.s, w.m]) buffer.destroy();
                else w.destroy();
            }
        }
    }
    static plan(device, c, W, maxPositions, slots, fast) {
        const g = new GpuDecoder();
        Object.assign(g, { device, cfg: c, W, maxp: maxPositions, slots, fast });
        const E = c.hidden, H = c.heads, KVH = c.kv_heads, D = c.head_dim, U = GPUBufferUsage;
        if (D !== 128) throw new Error("gpu decoder assumes head_dim 128");
        // decoder.json says which names are quantized matrices and which plain tensors
        const wq = (n) => W[n], wb = (n) => W[n];
        const allocate = (size, usage) => {
            const buffer = device.createBuffer({ size, usage });
            g.buffers.push(buffer);
            return buffer;
        };
        const buf = n => allocate(Math.max(16, n * 4 * slots), U.STORAGE | U.COPY_DST | U.COPY_SRC);
        const uni = (words) => {
            const b = allocate(Math.max(16, words.byteLength), U.UNIFORM | U.COPY_DST);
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
            cs: allocate(cs.byteLength, U.STORAGE | U.COPY_DST),
        };
        g.staging = [0, 1].map(() => allocate(maxPositions * slots * 4, U.MAP_READ | U.COPY_DST));
        device.queue.writeBuffer(B.cs, 0, cs);
        const layout = `
            const SLOTS = ${slots}u;
            const HIDDEN = ${E}u;
            const QKV = ${(H + 2 * KVH) * D}u;
            const KV_SIZE = ${KVH * maxPositions * D}u;
        `;
        const pipe = (source, constants = {}) => {
            const code = (source === GEMV32 ? "enable subgroups;\n" : "") + layout + source;
            return device.createComputePipeline({
                layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main", constants },
            });
        };
        // Only the paired Metal 3 plan has a measured win from unrolling.
        const info = device.adapterInfo;
        const unroll = fast && slots === 2 && info?.vendor === "apple" && info.architecture === "metal-3";
        const P = g.P = {
            gemv: fast ? null : pipe(portableGemv(slots === 2)), embed: pipe(EMBED, { E, BS: wq("emb").block }), norm: pipe(NORM, { E }), heads: pipe(HEADS),
            attn: pipe(attention(unroll)),
            silu: pipe(SILU, { I: c.inter }), argmax: pipe(ARGMAX, { V: c.vocab }),
        };
        const bind = (p, bufs) => device.createBindGroup({
            layout: p.getBindGroupLayout(0),
            entries: bufs.map((b, i) => ({ binding: i, resource: "buffer" in b ? b : { buffer: b } })),
        });
        // [pipeline, bind group, workgroups X, optional workgroups Y].
        // Y normally selects the chunk. GEMV handles all chunks internally,
        // and cross-attention binds a different encoder buffer per chunk.
        const ops = [];
        // Specialize the subgroup loop for each input width (two in Nano).
        // Output stride can differ between projections with the same width.
        const projections = new Map();
        const gemv = (x, w, y) => {
            if (fast && !projections.has(w.K))
                projections.set(w.K, pipe(GEMV32, { WORDS: w.K / 8 }));
            const pipeline = fast ? projections.get(w.K) : P.gemv;
            const stride = y.size / (4 * slots);
            const params = fast ? u32f32(stride) : u32f32(w.K, w.N, w.block / 8, slots === 2 ? stride : 0);
            const group = bind(pipeline, [x, w.q, w.s, w.m, y, uni(params), B.state]);
            ops.push([pipeline, group, fast ? w.N : Math.ceil(w.N / 8), 1]);
        };
        const norm = (add, w) => ops.push([P.norm, bind(P.norm, [B.x, B.d, w, B.h, uni(u32f32(add, { f: c.eps }))]), 1]);
        ops.push([P.embed, bind(P.embed, [B.tok, wq("emb").q, wq("emb").s, wq("emb").m, B.x, B.state, B.prompt]), Math.ceil(E / WG)]);
        g.crossOps = [];
        for (let i = 0; i < c.layers; i++) {
            const l = `l${i}`;
            norm(i === 0 ? 0 : 1, wb(`${l}.ln1`));
            gemv(B.h, wq(`${l}.qkv`), B.qkv);
            ops.push([P.heads, bind(P.heads, [B.qkv, wb(`${l}.qn`), wb(`${l}.kn`), B.cs, B.q, B.k[i], B.v[i],
                    uni(u32f32(H, KVH, 1, maxPositions, { f: c.eps })), B.state]), H + KVH]);
            ops.push([P.attn, bind(P.attn, [B.q, B.k[i], B.v[i], B.att, uni(u32f32(0, 1, H / KVH, maxPositions * D, 0, { f: D ** -0.5 }, 0)), B.state]), H]);
            gemv(B.att, wq(`${l}.o`), B.d);
            norm(1, wb(`${l}.ln2`));
            gemv(B.h, wq(`${l}.cq`), B.qkv);
            // q-norm only (no rope, no cache): nk = 0 so every workgroup is a q head
            ops.push([P.heads, bind(P.heads, [B.qkv, wb(`${l}.cqn`), wb(`${l}.cqn`), B.cs, B.q, B.k[i], B.v[i],
                    uni(u32f32(H, 0, 0, maxPositions, { f: c.eps })), B.state]), H]);
            g.crossOps.push(ops.length);
            for (let j = 0; j < slots; j++) {
                g.crossParams.push(allocate(32, U.UNIFORM | U.COPY_DST));
                ops.push(null); // cross-attention, bound per chunk in setCross()
            }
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
        g.u32f32 = u32f32;
        return g;
    }
    /** Point cross-attention at the encoder's K/V ([L, H, S, D] f32 GPU buffers) for the next decode(). */
    setCross(crossK, crossV, S, slot = 0) {
        if (S > MAXT)
            throw new Error(`encoder length ${S} > ${MAXT}`);
        const c = this.cfg, D = c.head_dim, H = c.heads;
        const size = c.layers * H * S * D * 4;
        this.crossOps.forEach((at, i) => {
            const params = this.crossParams[i * this.slots + slot];
            this.device.queue.writeBuffer(params, 0, this.u32f32(S, 0, 1, S * D, i * H * S * D, { f: D ** -0.5 }, slot));
            this.ops[at + slot] = [this.P.attn, this.bind(this.P.attn, [this.B.q, { buffer: crossK, size }, { buffer: crossV, size }, this.B.att,
                    params, this.B.state]), H, 1];
        });
    }
    /** Tokens per read back: a batch of steps is one submission, and its tokens come back together. */
    batch = DEFAULT_BATCH;
    get slowReadback() { return this.batch === SLOW_BATCH; }
    /** Queue steps [from, to) as one submission, then copy the tokens they make (from `first` on) to staging[idx]. */
    steps(from, to, first, idx) {
        const enc = this.device.createCommandEncoder();
        const pass = enc.beginComputePass();
        for (let p = from; p < to; p++)
            for (const [pl, bg, n, count] of this.ops) { // setCross() has filled the cross-attention slots
                pass.setPipeline(pl);
                pass.setBindGroup(0, bg);
                pass.dispatchWorkgroups(n, count ?? this.slots);
            }
        pass.end();
        if (to > first)
            enc.copyBufferToBuffer(this.B.hist, first * 4 * this.slots, this.staging[idx], first * 4 * this.slots, (to - first) * 4 * this.slots);
        this.device.queue.submit([enc.finish()]);
    }
    /** Tokens [from, to) of staging[idx]. */
    async read(idx, from, to) {
        const s = this.staging[idx];
        await s.mapAsync(GPUMapMode.READ); // the whole buffer: mapped ranges must start on 8 bytes
        const t = new Uint32Array(s.getMappedRange()).slice(from * this.slots, to * this.slots);
        s.unmap();
        return t;
    }
    /** One token sequence for a single chunk or one sequence per parallel slot. */
    async decode(prompt, { eos = 3, maxLength = this.maxp, onToken } = {}) {
        if (prompt.length > MAXPROMPT)
            throw new Error(`prompt of ${prompt.length} tokens > ${MAXPROMPT}`);
        const q = this.device.queue, end = Math.min(maxLength, this.maxp), P = prompt.length;
        q.writeBuffer(this.B.prompt, 0, Uint32Array.from(prompt));
        q.writeBuffer(this.B.state, 0, new Uint32Array(Array(this.slots).fill([0, P, 0, eos]).flat()));
        // two batches in flight: the next one is queued while this one's tokens are read back. The first token comes
        // from the prompt's last step; steps after the end token skip their work.
        const out = Array.from({ length: this.slots }, () => []), done = new Set();
        const K = Math.max(1, this.batch);
        const batches = []; // read each staging buffer in submission order
        let next = 0, idx = 0;
        const queue = () => {
            if (next >= end)
                return;
            const from = next, to = Math.min(end, from === 0 ? P - 1 + K : from + K);
            const first = Math.max(from, P - 1), slot = idx;
            this.steps(from, to, first, slot);
            // Each submission has its own staging buffer. On slow adapters
            // start both maps immediately, so their completion waits overlap.
            const pending = this.slowReadback ? this.read(slot, first, to) : null;
            // A speculative read can reject before the preceding one settles.
            // Observe it now and propagate the error when consuming the batch.
            pending?.catch(() => {});
            batches.push(() => pending ?? this.read(slot, first, to));
            idx = 1 - idx;
            next = to;
        };
        try {
            queue();
            queue();
            while (batches.length) {
                const readNext = batches.shift();
                const toks = await readNext();
                // History is interleaved by position so a whole token batch needs one copy.
                for (let j = 0; j < toks.length; j++) {
                    const slot = j % this.slots;
                    if (toks[j] === eos) done.add(slot);
                    else if (!done.has(slot)) out[slot].push(toks[j]);
                }
                if (done.size === this.slots || next >= end && !batches.length) break;
                onToken?.(out[0]);
                queue();
            }
        } finally {
            // Drain the single speculative batch before either buffer is reused.
            if (batches.length) await batches[0]();
        }
        return this.slots === 1 ? out[0] : out;
    }
}
