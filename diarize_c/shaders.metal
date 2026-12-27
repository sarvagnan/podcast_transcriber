#include <metal_stdlib>
using namespace metal;

constant float LN_EPS = 1e-5f;

// Finish broadcasting the first reduction before thread 0 can overwrite shared[0]
// with its contribution to the next reduction.
inline float read_before_reuse(threadgroup const float *shared) {
    float result = shared[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}

/* LayerNorm: FP32 input (S, 512) -> FP32 output (S, 512), 1 threadgroup (256 threads) per row */
kernel void layer_norm_f32(
    device const float *in    [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device const float *beta  [[buffer(2)]],
    device float *out         [[buffer(3)]],
    constant uint &D          [[buffer(4)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tg_size              [[threads_per_threadgroup]])
{
    threadgroup float shared[256];
    device const float *x = in + row * D;
    device float *y = out + row * D;

    float sum = 0.0f;
    for (uint i = tid; i < D; i += tg_size) sum += x[i];
    shared[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = read_before_reuse(shared) / float(D);

    float vsum = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float d = x[i] - mean;
        vsum += d * d;
    }
    shared[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(shared[0] / float(D) + LN_EPS);

    for (uint i = tid; i < D; i += tg_size) {
        y[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
    }
}

/* LayerNorm: FP32 input (S, D) -> FP16 output (S, D) */
kernel void layer_norm_f32_to_f16(
    device const float *in    [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device const float *beta  [[buffer(2)]],
    device half *out          [[buffer(3)]],
    constant uint &D          [[buffer(4)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tg_size              [[threads_per_threadgroup]])
{
    threadgroup float shared[256];
    device const float *x = in + row * D;
    device half *y = out + row * D;

    float sum = 0.0f;
    for (uint i = tid; i < D; i += tg_size) sum += x[i];
    shared[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = read_before_reuse(shared) / float(D);

    float vsum = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float d = x[i] - mean;
        vsum += d * d;
    }
    shared[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(shared[0] / float(D) + LN_EPS);

    for (uint i = tid; i < D; i += tg_size) {
        y[i] = half((x[i] - mean) * inv * gamma[i] + beta[i]);
    }
}

/* Fused residual add (FP16 + FP32 bias into FP32 h) + LayerNorm -> FP16 norm */
kernel void add_bias_and_ln_f16(
    device float *h           [[buffer(0)]],
    device const half *delta  [[buffer(1)]],
    device const float *bias  [[buffer(2)]],
    device const float *gamma [[buffer(3)]],
    device const float *beta  [[buffer(4)]],
    device half *norm_out     [[buffer(5)]],
    constant uint &D          [[buffer(6)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tg_size              [[threads_per_threadgroup]])
{
    threadgroup float shared[256];
    device float *hr = h + row * D;
    device const half *dr = delta + row * D;
    device half *nr = norm_out + row * D;

    float sum = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = hr[i] + float(dr[i]) + bias[i];
        hr[i] = v;
        sum += v;
    }
    shared[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float mean = read_before_reuse(shared) / float(D);

    float vsum = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float d = hr[i] - mean;
        vsum += d * d;
    }
    shared[tid] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = rsqrt(shared[0] / float(D) + LN_EPS);

    for (uint i = tid; i < D; i += tg_size) {
        nr[i] = half((hr[i] - mean) * inv * gamma[i] + beta[i]);
    }
}

/* Residual add: h[i] += half_to_float(delta[i]) + bias[i % D] */
kernel void add_bias_f16_to_f32(
    device float *h          [[buffer(0)]],
    device const half *delta [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    constant uint &D         [[buffer(3)]],
    constant uint &N         [[buffer(4)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= N) return;
    h[gid] += float(delta[gid]) + bias[gid % D];
}

/* Split fused QKV (S, 1536) -> Q_h, K_h, V_h each (8, S, 64) with split-half RoPE on Q and K.
 * Grid: (8 heads * 32 pairs = 256, S) */
kernel void qkv_rope_split_f16(
    device const half *qkv      [[buffer(0)]],
    device const float *r_cos   [[buffer(1)]],
    device const float *r_sin   [[buffer(2)]],
    device half *qh             [[buffer(3)]],
    device half *kh             [[buffer(4)]],
    device half *vh             [[buffer(5)]],
    constant uint &S            [[buffer(6)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    uint idx = gid.x; /* 0..255 */
    uint p   = gid.y; /* 0..S-1 */
    if (idx >= 256 || p >= S) return;

    uint head = idx >> 5;   /* 0..7 */
    uint j    = idx & 31;   /* 0..31 */

    float c = r_cos[p * 32 + j];
    float s = r_sin[p * 32 + j];

    uint base = p * 1536 + head * 64 + j;
    float q0 = float(qkv[base]);
    float q1 = float(qkv[base + 32]);
    float k0 = float(qkv[base + 512]);
    float k1 = float(qkv[base + 512 + 32]);
    half  v0 = qkv[base + 1024];
    half  v1 = qkv[base + 1024 + 32];

    uint dst = (head * S + p) * 64 + j;
    qh[dst]      = half(q0 * c - q1 * s);
    qh[dst + 32] = half(q1 * c + q0 * s);
    kh[dst]      = half(k0 * c - k1 * s);
    kh[dst + 32] = half(k1 * c + k0 * s);
    vh[dst]      = v0;
    vh[dst + 32] = v1;
}

/* Masked row-wise softmax on scores (8, S, S_stride) FP16 in-place (computed in FP32).
 * Threadgroup: (256, 1, 1), Grid of threadgroups: (S, 8, 1) */
kernel void attn_softmax_f16(
    device half *scores        [[buffer(0)]],
    device const uchar *mask   [[buffer(1)]],
    constant uint &S           [[buffer(2)]],
    constant uint &S_stride    [[buffer(3)]],
    uint2 tg_pos               [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint2 tg_size_2d           [[threads_per_threadgroup]])
{
    uint tg_size = tg_size_2d.x;
    threadgroup float shared[256];
    uint row  = tg_pos.x;
    uint head = tg_pos.y;
    device half *r = scores + (head * S + row) * S_stride;

    float mx = -INFINITY;
    for (uint j = tid; j < S; j += tg_size) {
        float v = (mask[j] != 0) ? float(r[j]) : -1e30f;
        mx = max(mx, v);
    }
    shared[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) shared[tid] = max(shared[tid], shared[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = read_before_reuse(shared);

    float sum = 0.0f;
    for (uint j = tid; j < S; j += tg_size) {
        float v = (mask[j] != 0) ? float(r[j]) : -1e30f;
        float e = exp(v - row_max);
        r[j] = half(e);
        sum += e;
    }
    shared[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = 1.0f / shared[0];

    for (uint j = tid; j < S; j += tg_size) {
        r[j] = half(float(r[j]) * inv);
    }
    for (uint j = S + tid; j < S_stride; j += tg_size) {
        r[j] = half(0.0f);
    }
}

/* Merge heads: (8, S, 64) FP16 -> (S, 512) FP16. Grid: (512, S) */
kernel void attn_merge_f16(
    device const half *ctx_h [[buffer(0)]],
    device half *out         [[buffer(1)]],
    constant uint &S         [[buffer(2)]],
    uint2 gid                [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint p = gid.y;
    if (d >= 512 || p >= S) return;
    uint head = d >> 6;
    uint off  = d & 63;
    out[p * 512 + d] = ctx_h[(head * S + p) * 64 + off];
}

/* Add FP32 bias + exact GELU (Abramowitz-Stegun 7.1.26) in-place on FP16 */
kernel void bias_gelu_f16(
    device half *x           [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant uint &D         [[buffer(2)]],
    constant uint &N         [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float v = float(x[gid]) + bias[gid % D];
    float z = fabs(v) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    float erf_abs = 1.0f - poly * exp(-z * z);
    float erf_v = (v < 0.0f) ? -erf_abs : erf_abs;
    x[gid] = half(0.5f * v * (1.0f + erf_v));
}

/* Add FP32 bias in-place on FP16 */
kernel void bias_f16(
    device half *x           [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant uint &B_dim     [[buffer(2)]],
    constant uint &N         [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= N) return;
    x[gid] = half(float(x[gid]) + bias[gid % B_dim]);
}

/* Add FP32 bias + ReLU in-place on FP16 */
kernel void bias_relu_f16(
    device half *x           [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    constant uint &B_dim     [[buffer(2)]],
    constant uint &N         [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= N) return;
    float v = float(x[gid]) + bias[gid % B_dim];
    x[gid] = half(v > 0.0f ? v : 0.0f);
}

/* Final logits: FP16 -> FP32 + FP32 bias */
kernel void bias_f16_to_f32(
    device const half *in    [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device float *out        [[buffer(2)]],
    constant uint &D         [[buffer(3)]],
    constant uint &N         [[buffer(4)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= N) return;
    out[gid] = float(in[gid]) + bias[gid % D];
}
