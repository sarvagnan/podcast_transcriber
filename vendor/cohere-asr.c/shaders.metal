/* This file is appended to gpu_kernels.h at build time. */
#include <metal_simdgroup_matrix>

/* Pad only the time axis. All input and output channel counts in these
 * checkpoints are multiples of 32. */
kernel void pack_rows(device half *dst [[buffer(0)]],
                      device const float *src [[buffer(1)]],
                      constant Params &s [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    if(i<uint(s.p)) dst[i]=i<uint(s.n)?half(src[i]):half(0);
}

/* 32x32 output per threadgroup. Each SIMD group owns a 16x16 sub-tile.
 * W is already in [out,in] order, so transpose while loading its fragments. */
kernel void matmul(device float *out [[buffer(0)]],
                   device const half *x [[buffer(1)]],
                   device const half *w [[buffer(2)]],
                   constant Params &s [[buffer(4)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint laneid [[thread_index_in_simdgroup]]) {
    uint m=s.n,n=s.p,k=s.q;
    uint row=group.y*32+(sg/2)*16,col=group.x*32+(sg%2)*16;
    simdgroup_float8x8 acc00=make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_float8x8 acc01=acc00,acc10=acc00,acc11=acc00;
    for(uint i=0;i<k;i+=8) {
        simdgroup_half8x8 a0,a1,b0,b1;
        simdgroup_load(a0,x+row*k+i,k);
        simdgroup_load(a1,x+(row+8)*k+i,k);
        simdgroup_load(b0,w+col*k+i,k,ulong2(0),true);
        simdgroup_load(b1,w+(col+8)*k+i,k,ulong2(0),true);
        simdgroup_multiply_accumulate(acc00,a0,b0,acc00);
        simdgroup_multiply_accumulate(acc01,a0,b1,acc01);
        simdgroup_multiply_accumulate(acc10,a1,b0,acc10);
        simdgroup_multiply_accumulate(acc11,a1,b1,acc11);
    }
    threadgroup float tail[4*256];
    if(row+16<=m) {
        simdgroup_store(acc00,out+row*n+col,n);
        simdgroup_store(acc01,out+row*n+col+8,n);
        simdgroup_store(acc10,out+(row+8)*n+col,n);
        simdgroup_store(acc11,out+(row+8)*n+col+8,n);
    } else if(row<m) {
        threadgroup float *tile=tail+sg*256;
        simdgroup_store(acc00,tile,16);
        simdgroup_store(acc01,tile+8,16);
        simdgroup_store(acc10,tile+128,16);
        simdgroup_store(acc11,tile+136,16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint i=laneid;i<(m-row)*16;i+=32)
            out[(row+i/16)*n+col+i%16]=tile[i];
    }
}

/* ---- Q8_0 (split int8[n*k] + half[n*k/32]) & Q4_0 (split uint8[n*k/2] + half[n*k/32]) ---- */

kernel void token_row_q8(device float *y [[buffer(0)]],
                         device const char *w [[buffer(1)]],
                         constant Params &s [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < 1024) {
        ulong idx = ulong(s.n) * 1024ul + ulong(i);
        device const half *sc = (device const half *)(w + ulong(s.q) * 1024ul);
        y[s.p * 1024 + i] = float(w[idx]) * float(sc[idx >> 5]);
    }
}

kernel void token_row_q4(device float *y [[buffer(0)]],
                         device const uchar *w [[buffer(1)]],
                         constant Params &s [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    if (i < 1024) {
        ulong idx = ulong(s.n) * 1024ul + ulong(i);
        device const half *sc = (device const half *)(w + ulong(s.q) * 512ul);
        uchar packed = w[idx >> 1];
        int q = int((idx & 1ul) ? (packed >> 4) : (packed & 0xFu)) - 8;
        y[s.p * 1024 + i] = float(q) * float(sc[idx >> 5]);
    }
}

kernel void matrix_vector_q8(device float *y [[buffer(0)]],
                             device const float *a [[buffer(1)]],
                             device const char *w [[buffer(2)]],
                             constant Params &s [[buffer(4)]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint block [[threadgroup_position_in_grid]]) {
    uint row = block * 8 + lane / 32;
    if ((int)row >= s.n) return;
    uint k = uint(s.p);
    uint nblk = k >> 5;
    uint l = lane & 31;
    uint sub = l >> 3;
    uint off = l & 7;
    device const half *sc = (device const half *)(w + ulong(s.n) * ulong(k));
    device const char4 *w4 = (device const char4 *)w;
    device const float4 *x4 = (device const float4 *)a;
    ulong base_blk = ulong(row) * ulong(nblk);
    float sum = 0.f;
    for (uint b = 0; b < nblk; b += 4) {
        ulong blk = base_blk + b + sub;
        float4 wv = float4(w4[(blk << 3) + off]) * float(sc[blk]);
        float4 xv = x4[((b + sub) << 3) + off];
        sum += dot(wv, xv);
    }
    sum = simd_sum(sum);
    if (l == 0) y[row] = sum;
}

kernel void matrix_vector_q4(device float *y [[buffer(0)]],
                             device const float *a [[buffer(1)]],
                             device const uchar *w [[buffer(2)]],
                             constant Params &s [[buffer(4)]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint block [[threadgroup_position_in_grid]]) {
    uint row = block * 8 + lane / 32;
    if ((int)row >= s.n) return;
    uint k = uint(s.p);
    uint nblk = k >> 5;
    uint l = lane & 31;
    uint sub = l >> 3;
    uint off = l & 7;
    device const half *sc = (device const half *)(w + ulong(s.n) * ulong(k >> 1));
    device const uchar2 *w2 = (device const uchar2 *)w;
    device const float4 *x4 = (device const float4 *)a;
    ulong base_blk = ulong(row) * ulong(nblk);
    float sum = 0.f;
    for (uint b = 0; b < nblk; b += 4) {
        ulong blk = base_blk + b + sub;
        uchar2 p = w2[(blk << 3) + off];
        float4 wv = float4(int(p.x & 0xFu) - 8, int(p.x >> 4) - 8,
                           int(p.y & 0xFu) - 8, int(p.y >> 4) - 8) * float(sc[blk]);
        float4 xv = x4[((b + sub) << 3) + off];
        sum += dot(wv, xv);
    }
    sum = simd_sum(sum);
    if (l == 0) y[row] = sum;
}

/* 64x32 output per threadgroup (4 simdgroups x 16x32). Reuses each
 * dequantized 32x32 weight tile across 64 input rows, halving Q8 weight
 * bandwidth, dequant work, and barriers during encoder inference. */
kernel void matmul_q8(device float *out [[buffer(0)]],
                      device const half *x [[buffer(1)]],
                      device const char *w [[buffer(2)]],
                      constant Params &s [[buffer(4)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint laneid [[thread_index_in_simdgroup]]) {
    uint m = s.n, n = s.p, k = s.q;
    uint row_base = group.y * 64, col_base = group.x * 32;
    uint row = row_base + sg * 16, col = col_base;
    uint tid = sg * 32 + laneid;
    uint tr = tid >> 2;
    uint tc = (tid & 3) << 3;
    uint nblk = k >> 5;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k));

    threadgroup half wtile[32 * 32];
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    simdgroup_float8x8 acc01 = acc00, acc02 = acc00, acc03 = acc00;
    simdgroup_float8x8 acc10 = acc00, acc11 = acc00, acc12 = acc00, acc13 = acc00;

    for (uint i = 0; i < k; i += 32) {
        ulong blk = ulong(col_base + tr) * ulong(nblk) + ulong(i >> 5);
        half scale = sc[blk];
        ulong qoff = (blk << 5) + ulong(tc);
        device const char4 *qp = (device const char4 *)(w + qoff);
        char4 q0 = qp[0], q1 = qp[1];
        uint dst = tr * 32 + tc;
        wtile[dst + 0] = half(q0.x) * scale;
        wtile[dst + 1] = half(q0.y) * scale;
        wtile[dst + 2] = half(q0.z) * scale;
        wtile[dst + 3] = half(q0.w) * scale;
        wtile[dst + 4] = half(q1.x) * scale;
        wtile[dst + 5] = half(q1.y) * scale;
        wtile[dst + 6] = half(q1.z) * scale;
        wtile[dst + 7] = half(q1.w) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0; u < 32; u += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, x + row * k + i + u, k);
            simdgroup_load(a1, x + (row + 8) * k + i + u, k);
            simdgroup_load(b0, wtile + 0 * 32 + u, 32, ulong2(0), true);
            simdgroup_load(b1, wtile + 8 * 32 + u, 32, ulong2(0), true);
            simdgroup_load(b2, wtile + 16 * 32 + u, 32, ulong2(0), true);
            simdgroup_load(b3, wtile + 24 * 32 + u, 32, ulong2(0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float tail[4 * 256];
    if (row + 16 <= m) {
        simdgroup_store(acc00, out + row * n + col, n);
        simdgroup_store(acc01, out + row * n + col + 8, n);
        simdgroup_store(acc02, out + row * n + col + 16, n);
        simdgroup_store(acc03, out + row * n + col + 24, n);
        simdgroup_store(acc10, out + (row + 8) * n + col, n);
        simdgroup_store(acc11, out + (row + 8) * n + col + 8, n);
        simdgroup_store(acc12, out + (row + 8) * n + col + 16, n);
        simdgroup_store(acc13, out + (row + 8) * n + col + 24, n);
    } else if (row < m) {
        threadgroup float *tile = tail + sg * 256;
        simdgroup_store(acc00, tile, 16);
        simdgroup_store(acc01, tile + 8, 16);
        simdgroup_store(acc10, tile + 128, 16);
        simdgroup_store(acc11, tile + 136, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = laneid; i < (m - row) * 16; i += 32)
            out[(row + i / 16) * n + col + i % 16] = tile[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc02, tile, 16);
        simdgroup_store(acc03, tile + 8, 16);
        simdgroup_store(acc12, tile + 128, 16);
        simdgroup_store(acc13, tile + 136, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = laneid; i < (m - row) * 16; i += 32)
            out[(row + i / 16) * n + col + 16 + i % 16] = tile[i];
    }
}

kernel void matmul_q4(device float *out [[buffer(0)]],
                      device const half *x [[buffer(1)]],
                      device const uchar *w [[buffer(2)]],
                      constant Params &s [[buffer(4)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint laneid [[thread_index_in_simdgroup]]) {
    uint m = s.n, n = s.p, k = s.q;
    uint row_base = group.y * 64, col_base = group.x * 32;
    uint row = row_base + sg * 16, col = col_base;
    uint tid = sg * 32 + laneid;
    uint tr = tid >> 2;
    uint tc = (tid & 3) << 3;
    uint nblk = k >> 5;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k >> 1));

    threadgroup half wtile[32 * 32];
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    simdgroup_float8x8 acc01 = acc00, acc02 = acc00, acc03 = acc00;
    simdgroup_float8x8 acc10 = acc00, acc11 = acc00, acc12 = acc00, acc13 = acc00;

    for (uint i = 0; i < k; i += 32) {
        ulong blk = ulong(col_base + tr) * ulong(nblk) + ulong(i >> 5);
        half scale = sc[blk];
        ulong qoff = (blk << 4) + ulong(tc >> 1);
        uchar4 p = *(device const uchar4 *)(w + qoff);
        uint dst = tr * 32 + tc;
        wtile[dst + 0] = half(int(p.x & 0xFu) - 8) * scale;
        wtile[dst + 1] = half(int(p.x >> 4) - 8) * scale;
        wtile[dst + 2] = half(int(p.y & 0xFu) - 8) * scale;
        wtile[dst + 3] = half(int(p.y >> 4) - 8) * scale;
        wtile[dst + 4] = half(int(p.z & 0xFu) - 8) * scale;
        wtile[dst + 5] = half(int(p.z >> 4) - 8) * scale;
        wtile[dst + 6] = half(int(p.w & 0xFu) - 8) * scale;
        wtile[dst + 7] = half(int(p.w >> 4) - 8) * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0; u < 32; u += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, x + row * k + i + u, k);
            simdgroup_load(a1, x + (row + 8) * k + i + u, k);
            simdgroup_load(b0, wtile + 0 * 32 + u, 32, ulong2(0), true);
            simdgroup_load(b1, wtile + 8 * 32 + u, 32, ulong2(0), true);
            simdgroup_load(b2, wtile + 16 * 32 + u, 32, ulong2(0), true);
            simdgroup_load(b3, wtile + 24 * 32 + u, 32, ulong2(0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float tail[4 * 256];
    if (row + 16 <= m) {
        simdgroup_store(acc00, out + row * n + col, n);
        simdgroup_store(acc01, out + row * n + col + 8, n);
        simdgroup_store(acc02, out + row * n + col + 16, n);
        simdgroup_store(acc03, out + row * n + col + 24, n);
        simdgroup_store(acc10, out + (row + 8) * n + col, n);
        simdgroup_store(acc11, out + (row + 8) * n + col + 8, n);
        simdgroup_store(acc12, out + (row + 8) * n + col + 16, n);
        simdgroup_store(acc13, out + (row + 8) * n + col + 24, n);
    } else if (row < m) {
        threadgroup float *tile = tail + sg * 256;
        simdgroup_store(acc00, tile, 16);
        simdgroup_store(acc01, tile + 8, 16);
        simdgroup_store(acc10, tile + 128, 16);
        simdgroup_store(acc11, tile + 136, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = laneid; i < (m - row) * 16; i += 32)
            out[(row + i / 16) * n + col + i % 16] = tile[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(acc02, tile, 16);
        simdgroup_store(acc03, tile + 8, 16);
        simdgroup_store(acc12, tile + 128, 16);
        simdgroup_store(acc13, tile + 136, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = laneid; i < (m - row) * 16; i += 32)
            out[(row + i / 16) * n + col + 16 + i % 16] = tile[i];
    }
}

/* ---- Register-tiled small-batch GEMM (2 <= m <= 16) for batched chunk decoding ---- */
/* Explicit scalar accumulators (no dynamically indexed local array) keep all state in GPU registers. */
#define STORE_BATCH_4(n, col, m) \
    do { \
        float t0 = simd_sum(s0), t1 = simd_sum(s1), t2 = simd_sum(s2), t3 = simd_sum(s3); \
        if (l == 0) { \
            y[0 * (n) + (col)] = t0; \
            if ((m) > 1) y[1 * (n) + (col)] = t1; \
            if ((m) > 2) y[2 * (n) + (col)] = t2; \
            if ((m) > 3) y[3 * (n) + (col)] = t3; \
        } \
    } while (0)

#define STORE_BATCH_8(n, col, m) \
    do { \
        STORE_BATCH_4(n, col, m); \
        float t4 = simd_sum(s4), t5 = simd_sum(s5), t6 = simd_sum(s6), t7 = simd_sum(s7); \
        if (l == 0) { \
            if ((m) > 4) y[4 * (n) + (col)] = t4; \
            if ((m) > 5) y[5 * (n) + (col)] = t5; \
            if ((m) > 6) y[6 * (n) + (col)] = t6; \
            if ((m) > 7) y[7 * (n) + (col)] = t7; \
        } \
    } while (0)

#define STORE_BATCH_16(n, col, m) \
    do { \
        STORE_BATCH_8(n, col, m); \
        float t8 = simd_sum(s8), t9 = simd_sum(s9), t10 = simd_sum(s10), t11 = simd_sum(s11); \
        float t12 = simd_sum(s12), t13 = simd_sum(s13), t14 = simd_sum(s14), t15 = simd_sum(s15); \
        if (l == 0) { \
            if ((m) > 8) y[8 * (n) + (col)] = t8; \
            if ((m) > 9) y[9 * (n) + (col)] = t9; \
            if ((m) > 10) y[10 * (n) + (col)] = t10; \
            if ((m) > 11) y[11 * (n) + (col)] = t11; \
            if ((m) > 12) y[12 * (n) + (col)] = t12; \
            if ((m) > 13) y[13 * (n) + (col)] = t13; \
            if ((m) > 14) y[14 * (n) + (col)] = t14; \
            if ((m) > 15) y[15 * (n) + (col)] = t15; \
        } \
    } while (0)

kernel void matrix_batch4(device float *y [[buffer(0)]],
                          device const float *a [[buffer(1)]],
                          device const half *w [[buffer(2)]],
                          constant Params &s [[buffer(4)]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint block [[threadgroup_position_in_grid]]) {
    uint col = block * 8 + lane / 32;
    if ((int)col >= s.n) return;
    uint n = uint(s.n), k4 = uint(s.p) >> 2, m = uint(s.q);
    uint l = lane & 31;
    device const float4 *x4 = (device const float4 *)a;
    device const half4 *w4 = (device const half4 *)w;
    ulong wrow = ulong(col) * ulong(k4);
    uint r1 = min(1u, m - 1), r2 = min(2u, m - 1), r3 = min(3u, m - 1);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint j = l; j < k4; j += 32) {
        float4 h = float4(w4[wrow + j]);
        s0 += dot(h, x4[0 * k4 + j]);
        s1 += dot(h, x4[r1 * k4 + j]);
        s2 += dot(h, x4[r2 * k4 + j]);
        s3 += dot(h, x4[r3 * k4 + j]);
    }
    STORE_BATCH_4(n, col, m);
}

kernel void matrix_batch8(device float *y [[buffer(0)]],
                          device const float *a [[buffer(1)]],
                          device const half *w [[buffer(2)]],
                          constant Params &s [[buffer(4)]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint block [[threadgroup_position_in_grid]]) {
    uint col = block * 8 + lane / 32;
    if ((int)col >= s.n) return;
    uint n = uint(s.n), k4 = uint(s.p) >> 2, m = uint(s.q);
    uint l = lane & 31;
    device const float4 *x4 = (device const float4 *)a;
    device const half4 *w4 = (device const half4 *)w;
    ulong wrow = ulong(col) * ulong(k4);
    uint r5 = min(5u, m - 1), r6 = min(6u, m - 1), r7 = min(7u, m - 1);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    for (uint j = l; j < k4; j += 32) {
        float4 h = float4(w4[wrow + j]);
        s0 += dot(h, x4[0 * k4 + j]);
        s1 += dot(h, x4[1 * k4 + j]);
        s2 += dot(h, x4[2 * k4 + j]);
        s3 += dot(h, x4[3 * k4 + j]);
        s4 += dot(h, x4[4 * k4 + j]);
        s5 += dot(h, x4[r5 * k4 + j]);
        s6 += dot(h, x4[r6 * k4 + j]);
        s7 += dot(h, x4[r7 * k4 + j]);
    }
    STORE_BATCH_8(n, col, m);
}

kernel void matrix_batch16(device float *y [[buffer(0)]],
                           device const float *a [[buffer(1)]],
                           device const half *w [[buffer(2)]],
                           constant Params &s [[buffer(4)]],
                           uint lane [[thread_index_in_threadgroup]],
                           uint block [[threadgroup_position_in_grid]]) {
    uint col = block * 8 + lane / 32;
    if ((int)col >= s.n) return;
    uint n = uint(s.n), k4 = uint(s.p) >> 2, m = uint(s.q);
    uint l = lane & 31;
    device const float4 *x4 = (device const float4 *)a;
    device const half4 *w4 = (device const half4 *)w;
    ulong wrow = ulong(col) * ulong(k4);
    uint r9 = min(9u, m - 1), r10 = min(10u, m - 1), r11 = min(11u, m - 1);
    uint r12 = min(12u, m - 1), r13 = min(13u, m - 1), r14 = min(14u, m - 1), r15 = min(15u, m - 1);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    float s8 = 0, s9 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0, s14 = 0, s15 = 0;
    for (uint j = l; j < k4; j += 32) {
        float4 h = float4(w4[wrow + j]);
        s0 += dot(h, x4[0 * k4 + j]);    s1 += dot(h, x4[1 * k4 + j]);
        s2 += dot(h, x4[2 * k4 + j]);    s3 += dot(h, x4[3 * k4 + j]);
        s4 += dot(h, x4[4 * k4 + j]);    s5 += dot(h, x4[5 * k4 + j]);
        s6 += dot(h, x4[6 * k4 + j]);    s7 += dot(h, x4[7 * k4 + j]);
        s8 += dot(h, x4[8 * k4 + j]);    s9 += dot(h, x4[r9 * k4 + j]);
        s10 += dot(h, x4[r10 * k4 + j]); s11 += dot(h, x4[r11 * k4 + j]);
        s12 += dot(h, x4[r12 * k4 + j]); s13 += dot(h, x4[r13 * k4 + j]);
        s14 += dot(h, x4[r14 * k4 + j]); s15 += dot(h, x4[r15 * k4 + j]);
    }
    STORE_BATCH_16(n, col, m);
}

kernel void matrix_batch4_q8(device float *y [[buffer(0)]],
                             device const float *a [[buffer(1)]],
                             device const char *w [[buffer(2)]],
                             constant Params &s [[buffer(4)]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint block [[threadgroup_position_in_grid]]) {
    uint col = block * 8 + lane / 32;
    if ((int)col >= s.n) return;
    uint n = uint(s.n), k = uint(s.p), k4 = k >> 2, m = uint(s.q);
    uint nblk = k >> 5;
    uint l = lane & 31, sub = l >> 3, off = l & 7;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k));
    device const char4 *w4 = (device const char4 *)w;
    device const float4 *x4 = (device const float4 *)a;
    ulong base_blk = ulong(col) * ulong(nblk);
    uint r1 = min(1u, m - 1), r2 = min(2u, m - 1), r3 = min(3u, m - 1);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint b = 0; b < nblk; b += 4) {
        ulong blk = base_blk + b + sub;
        float4 wv = float4(w4[(blk << 3) + off]) * float(sc[blk]);
        uint j = ((b + sub) << 3) + off;
        s0 += dot(wv, x4[0 * k4 + j]);
        s1 += dot(wv, x4[r1 * k4 + j]);
        s2 += dot(wv, x4[r2 * k4 + j]);
        s3 += dot(wv, x4[r3 * k4 + j]);
    }
    STORE_BATCH_4(n, col, m);
}

kernel void matrix_batch8_q8(device float *y [[buffer(0)]],
                             device const float *a [[buffer(1)]],
                             device const char *w [[buffer(2)]],
                             constant Params &s [[buffer(4)]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint block [[threadgroup_position_in_grid]]) {
    uint col = block * 8 + lane / 32;
    if ((int)col >= s.n) return;
    uint n = uint(s.n), k = uint(s.p), k4 = k >> 2, m = uint(s.q);
    uint nblk = k >> 5;
    uint l = lane & 31, sub = l >> 3, off = l & 7;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k));
    device const char4 *w4 = (device const char4 *)w;
    device const float4 *x4 = (device const float4 *)a;
    ulong base_blk = ulong(col) * ulong(nblk);
    uint r5 = min(5u, m - 1), r6 = min(6u, m - 1), r7 = min(7u, m - 1);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    for (uint b = 0; b < nblk; b += 4) {
        ulong blk = base_blk + b + sub;
        float4 wv = float4(w4[(blk << 3) + off]) * float(sc[blk]);
        uint j = ((b + sub) << 3) + off;
        s0 += dot(wv, x4[0 * k4 + j]);
        s1 += dot(wv, x4[1 * k4 + j]);
        s2 += dot(wv, x4[2 * k4 + j]);
        s3 += dot(wv, x4[3 * k4 + j]);
        s4 += dot(wv, x4[4 * k4 + j]);
        s5 += dot(wv, x4[r5 * k4 + j]);
        s6 += dot(wv, x4[r6 * k4 + j]);
        s7 += dot(wv, x4[r7 * k4 + j]);
    }
    STORE_BATCH_8(n, col, m);
}

kernel void matrix_batch16_q8(device float *y [[buffer(0)]],
                              device const float *a [[buffer(1)]],
                              device const char *w [[buffer(2)]],
                              constant Params &s [[buffer(4)]],
                              uint lane [[thread_index_in_threadgroup]],
                              uint block [[threadgroup_position_in_grid]]) {
    uint col = block * 8 + lane / 32;
    if ((int)col >= s.n) return;
    uint n = uint(s.n), k = uint(s.p), k4 = k >> 2, m = uint(s.q);
    uint nblk = k >> 5;
    uint l = lane & 31, sub = l >> 3, off = l & 7;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k));
    device const char4 *w4 = (device const char4 *)w;
    device const float4 *x4 = (device const float4 *)a;
    ulong base_blk = ulong(col) * ulong(nblk);
    uint r9 = min(9u, m - 1), r10 = min(10u, m - 1), r11 = min(11u, m - 1);
    uint r12 = min(12u, m - 1), r13 = min(13u, m - 1), r14 = min(14u, m - 1), r15 = min(15u, m - 1);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    float s8 = 0, s9 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0, s14 = 0, s15 = 0;
    for (uint b = 0; b < nblk; b += 4) {
        ulong blk = base_blk + b + sub;
        float4 wv = float4(w4[(blk << 3) + off]) * float(sc[blk]);
        uint j = ((b + sub) << 3) + off;
        s0 += dot(wv, x4[0 * k4 + j]);    s1 += dot(wv, x4[1 * k4 + j]);
        s2 += dot(wv, x4[2 * k4 + j]);    s3 += dot(wv, x4[3 * k4 + j]);
        s4 += dot(wv, x4[4 * k4 + j]);    s5 += dot(wv, x4[5 * k4 + j]);
        s6 += dot(wv, x4[6 * k4 + j]);    s7 += dot(wv, x4[7 * k4 + j]);
        s8 += dot(wv, x4[8 * k4 + j]);    s9 += dot(wv, x4[r9 * k4 + j]);
        s10 += dot(wv, x4[r10 * k4 + j]); s11 += dot(wv, x4[r11 * k4 + j]);
        s12 += dot(wv, x4[r12 * k4 + j]); s13 += dot(wv, x4[r13 * k4 + j]);
        s14 += dot(wv, x4[r14 * k4 + j]); s15 += dot(wv, x4[r15 * k4 + j]);
    }
    STORE_BATCH_16(n, col, m);
}

kernel void matrix_batch4_q4(device float *y [[buffer(0)]],
                             device const float *a [[buffer(1)]],
                             device const uchar *w [[buffer(2)]],
                             constant Params &s [[buffer(4)]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint block [[threadgroup_position_in_grid]]) {
    uint col = block * 8 + lane / 32;
    if ((int)col >= s.n) return;
    uint n = uint(s.n), k = uint(s.p), k4 = k >> 2, m = uint(s.q);
    uint nblk = k >> 5;
    uint l = lane & 31, sub = l >> 3, off = l & 7;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k >> 1));
    device const uchar2 *w2 = (device const uchar2 *)w;
    device const float4 *x4 = (device const float4 *)a;
    ulong base_blk = ulong(col) * ulong(nblk);
    uint r1 = min(1u, m - 1), r2 = min(2u, m - 1), r3 = min(3u, m - 1);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (uint b = 0; b < nblk; b += 4) {
        ulong blk = base_blk + b + sub;
        uchar2 p = w2[(blk << 3) + off];
        float4 wv = float4(int(p.x & 0xFu) - 8, int(p.x >> 4) - 8,
                           int(p.y & 0xFu) - 8, int(p.y >> 4) - 8) * float(sc[blk]);
        uint j = ((b + sub) << 3) + off;
        s0 += dot(wv, x4[0 * k4 + j]);
        s1 += dot(wv, x4[r1 * k4 + j]);
        s2 += dot(wv, x4[r2 * k4 + j]);
        s3 += dot(wv, x4[r3 * k4 + j]);
    }
    STORE_BATCH_4(n, col, m);
}

kernel void matrix_batch8_q4(device float *y [[buffer(0)]],
                             device const float *a [[buffer(1)]],
                             device const uchar *w [[buffer(2)]],
                             constant Params &s [[buffer(4)]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint block [[threadgroup_position_in_grid]]) {
    uint col = block * 8 + lane / 32;
    if ((int)col >= s.n) return;
    uint n = uint(s.n), k = uint(s.p), k4 = k >> 2, m = uint(s.q);
    uint nblk = k >> 5;
    uint l = lane & 31, sub = l >> 3, off = l & 7;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k >> 1));
    device const uchar2 *w2 = (device const uchar2 *)w;
    device const float4 *x4 = (device const float4 *)a;
    ulong base_blk = ulong(col) * ulong(nblk);
    uint r5 = min(5u, m - 1), r6 = min(6u, m - 1), r7 = min(7u, m - 1);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    for (uint b = 0; b < nblk; b += 4) {
        ulong blk = base_blk + b + sub;
        uchar2 p = w2[(blk << 3) + off];
        float4 wv = float4(int(p.x & 0xFu) - 8, int(p.x >> 4) - 8,
                           int(p.y & 0xFu) - 8, int(p.y >> 4) - 8) * float(sc[blk]);
        uint j = ((b + sub) << 3) + off;
        s0 += dot(wv, x4[0 * k4 + j]);
        s1 += dot(wv, x4[1 * k4 + j]);
        s2 += dot(wv, x4[2 * k4 + j]);
        s3 += dot(wv, x4[3 * k4 + j]);
        s4 += dot(wv, x4[4 * k4 + j]);
        s5 += dot(wv, x4[r5 * k4 + j]);
        s6 += dot(wv, x4[r6 * k4 + j]);
        s7 += dot(wv, x4[r7 * k4 + j]);
    }
    STORE_BATCH_8(n, col, m);
}

kernel void matrix_batch16_q4(device float *y [[buffer(0)]],
                              device const float *a [[buffer(1)]],
                              device const uchar *w [[buffer(2)]],
                              constant Params &s [[buffer(4)]],
                              uint lane [[thread_index_in_threadgroup]],
                              uint block [[threadgroup_position_in_grid]]) {
    uint col = block * 8 + lane / 32;
    if ((int)col >= s.n) return;
    uint n = uint(s.n), k = uint(s.p), k4 = k >> 2, m = uint(s.q);
    uint nblk = k >> 5;
    uint l = lane & 31, sub = l >> 3, off = l & 7;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k >> 1));
    device const uchar2 *w2 = (device const uchar2 *)w;
    device const float4 *x4 = (device const float4 *)a;
    ulong base_blk = ulong(col) * ulong(nblk);
    uint r9 = min(9u, m - 1), r10 = min(10u, m - 1), r11 = min(11u, m - 1);
    uint r12 = min(12u, m - 1), r13 = min(13u, m - 1), r14 = min(14u, m - 1), r15 = min(15u, m - 1);
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
    float s8 = 0, s9 = 0, s10 = 0, s11 = 0, s12 = 0, s13 = 0, s14 = 0, s15 = 0;
    for (uint b = 0; b < nblk; b += 4) {
        ulong blk = base_blk + b + sub;
        uchar2 p = w2[(blk << 3) + off];
        float4 wv = float4(int(p.x & 0xFu) - 8, int(p.x >> 4) - 8,
                           int(p.y & 0xFu) - 8, int(p.y >> 4) - 8) * float(sc[blk]);
        uint j = ((b + sub) << 3) + off;
        s0 += dot(wv, x4[0 * k4 + j]);    s1 += dot(wv, x4[1 * k4 + j]);
        s2 += dot(wv, x4[2 * k4 + j]);    s3 += dot(wv, x4[3 * k4 + j]);
        s4 += dot(wv, x4[4 * k4 + j]);    s5 += dot(wv, x4[5 * k4 + j]);
        s6 += dot(wv, x4[6 * k4 + j]);    s7 += dot(wv, x4[7 * k4 + j]);
        s8 += dot(wv, x4[8 * k4 + j]);    s9 += dot(wv, x4[r9 * k4 + j]);
        s10 += dot(wv, x4[r10 * k4 + j]); s11 += dot(wv, x4[r11 * k4 + j]);
        s12 += dot(wv, x4[r12 * k4 + j]); s13 += dot(wv, x4[r13 * k4 + j]);
        s14 += dot(wv, x4[r14 * k4 + j]); s15 += dot(wv, x4[r15 * k4 + j]);
    }
    STORE_BATCH_16(n, col, m);
}

/* ---- Batched chunk decode kernels (shared pos, per-slot KV caches) ---- */

kernel void head_norm_batch(device float *y [[buffer(0)]],
                            device const float *a [[buffer(1)]],
                            device const float *b [[buffer(2)]],
                            constant Params &s [[buffer(4)]],
                            uint i [[thread_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    int row = int(i) / 32, x = int(lane) % 32, dim = s.p, heads = s.q, pos = s.r, stride = s.op;
    if (row >= s.n) return;
    float sum = 0;
    for (int h = x; h < dim; h += 32) {
        float z = a[row * dim + h];
        sum += z * z;
    }
    sum = simd_sum(sum);
    float scale = rsqrt(sum / dim + 2.44140625e-10f);
    int halfdim = dim / 2;
    int b_idx = row / heads, h_idx = row % heads;
    ulong dest = stride ? (ulong(b_idx) * ulong(stride) + ulong(pos * heads + h_idx) * ulong(dim))
                        : (ulong(row) * ulong(dim));
    for (int h = x; h < halfdim; h += 32) {
        float theta = float(pos) * pow(10000.f, -float(h) / halfdim);
        float co = cos(theta), si = sin(theta);
        float u = a[row * dim + h] * scale * b[h];
        float v = a[row * dim + h + halfdim] * scale * b[h + halfdim];
        y[dest + h] = u * co - v * si;
        y[dest + h + halfdim] = v * co + u * si;
    }
}

kernel void cache_batch(device float *y [[buffer(0)]],
                        device const float *a [[buffer(1)]],
                        constant Params &s [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if ((int)i >= s.n) return;
    int b_idx = int(i) / s.p, j = int(i) % s.p;
    y[ulong(b_idx) * ulong(s.r) + ulong(s.q + j)] = a[i];
}

struct BatchAttendParams {
    int dim, kvheads, slot_stride, _pad;
    int keys[16];
};

kernel void attend_batch(device float *y [[buffer(0)]],
                         device const float *a [[buffer(1)]],
                         device const float *b [[buffer(2)]],
                         device const float *c [[buffer(3)]],
                         constant BatchAttendParams &s [[buffer(4)]],
                         uint lane [[thread_index_in_threadgroup]],
                         uint block [[threadgroup_position_in_grid]]) {
    threadgroup float scores[512];
    threadgroup float scratch[8], partial[8 * 160];
    int b_idx = int(block) / 8, head = int(block) % 8;
    int keys = s.keys[b_idx], dim = s.dim, kvheads = s.kvheads;
    int kv = (head * kvheads / 8) * dim;
    int stride = kvheads * dim;
    int warp = int(lane) / 32, x = int(lane) % 32;
    device const float *kb = b + ulong(b_idx) * ulong(s.slot_stride);
    device const float *vb = c + ulong(b_idx) * ulong(s.slot_stride);

    int base = int(block) * dim + x;
    float q0 = a[base], q1 = a[base + 32], q2 = a[base + 64];
    float q3 = dim >= 128 ? a[base + 96] : 0, q4 = dim == 160 ? a[base + 128] : 0;
    float mx = -3.4028234e38f;
    for (int j = warp; j < keys; j += 8) {
        int k = j * stride + kv + x;
        float dot = q0 * kb[k] + q1 * kb[k + 32] + q2 * kb[k + 64];
        if (dim >= 128) dot += q3 * kb[k + 96];
        if (dim == 160) dot += q4 * kb[k + 128];
        dot = simd_sum(dot) * rsqrt(float(dim));
        if (!x) {
            scores[j] = dot;
            mx = fmax(mx, dot);
        }
    }
    if (!x) scratch[warp] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = scratch[0];
    for (int j = 1; j < 8; j++) mx = fmax(mx, scratch[j]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (int j = int(lane); j < keys; j += 256) {
        float z = exp(scores[j] - mx);
        scores[j] = z;
        sum += z;
    }
    sum = simd_sum(sum);
    if (!x) scratch[warp] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0;
    for (int j = warp; j < keys; j += 8) {
        int k = j * stride + kv + x;
        float z = scores[j];
        v0 += z * vb[k];
        v1 += z * vb[k + 32];
        v2 += z * vb[k + 64];
        if (dim >= 128) v3 += z * vb[k + 96];
        if (dim == 160) v4 += z * vb[k + 128];
    }
    int k = warp * 160 + x;
    partial[k] = v0;
    partial[k + 32] = v1;
    partial[k + 64] = v2;
    if (dim >= 128) partial[k + 96] = v3;
    if (dim == 160) partial[k + 128] = v4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)lane < dim) {
        float v = 0;
        sum = 0;
        for (int j = 0; j < 8; j++) {
            sum += scratch[j];
            v += partial[j * 160 + lane];
        }
        y[block * dim + lane] = v / sum;
    }
}

kernel void select_token_batch(device int *y [[buffer(0)]],
                               device const float *a [[buffer(1)]],
                               uint lane [[thread_index_in_threadgroup]],
                               uint block [[threadgroup_position_in_grid]]) {
    threadgroup int best[256];
    device const float *row = a + ulong(block) * 16384ul;
    int k = int(lane);
    for (int j = int(lane) + 256; j < 16384; j += 256)
        if (row[j] > row[k]) k = j;
    best[lane] = k;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = 128; step; step /= 2) {
        if ((int)lane < step) {
            int u = best[lane], v = best[lane + step];
            if (row[v] > row[u] || (row[u] == row[v] && v < u)) best[lane] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!lane) y[block] = isfinite(row[best[0]]) ? best[0] : -1;
}
