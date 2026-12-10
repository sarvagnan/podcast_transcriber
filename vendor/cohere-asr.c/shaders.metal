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
    device const half *sc = (device const half *)(w + ulong(s.n) * ulong(k));
    ulong base_blk = ulong(row) * ulong(nblk);
    float sum = 0.f;
    for (uint b = 0; b < nblk; b++) {
        ulong blk = base_blk + b;
        float scale = float(sc[blk]);
        float wv = float(w[(blk << 5) + l]) * scale;
        sum += wv * a[(b << 5) + l];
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
    device const half *sc = (device const half *)(w + ulong(s.n) * ulong(k >> 1));
    ulong base_blk = ulong(row) * ulong(nblk);
    float sum = 0.f;
    for (uint b = 0; b < nblk; b++) {
        ulong blk = base_blk + b;
        float scale = float(sc[blk]);
        uchar packed = w[(blk << 4) + (l >> 1)];
        int q = int((l & 1) ? (packed >> 4) : (packed & 0xFu)) - 8;
        sum += (float(q) * scale) * a[(b << 5) + l];
    }
    sum = simd_sum(sum);
    if (l == 0) y[row] = sum;
}

kernel void matmul_q8(device float *out [[buffer(0)]],
                      device const half *x [[buffer(1)]],
                      device const char *w [[buffer(2)]],
                      constant Params &s [[buffer(4)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint laneid [[thread_index_in_simdgroup]]) {
    uint m = s.n, n = s.p, k = s.q;
    uint row_base = group.y * 32, col_base = group.x * 32;
    uint row = row_base + (sg / 2) * 16, col = col_base + (sg % 2) * 16;
    uint tid = sg * 32 + laneid;
    uint tr = tid >> 2;
    uint tc = (tid & 3) << 3;
    uint nblk = k >> 5;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k));

    threadgroup half wtile[32 * 32];
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    simdgroup_float8x8 acc01 = acc00, acc10 = acc00, acc11 = acc00;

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

        uint csub = (sg % 2) * 16;
        for (uint u = 0; u < 32; u += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, x + row * k + i + u, k);
            simdgroup_load(a1, x + (row + 8) * k + i + u, k);
            simdgroup_load(b0, wtile + csub * 32 + u, 32, ulong2(0), true);
            simdgroup_load(b1, wtile + (csub + 8) * 32 + u, 32, ulong2(0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float tail[4 * 256];
    if (row + 16 <= m) {
        simdgroup_store(acc00, out + row * n + col, n);
        simdgroup_store(acc01, out + row * n + col + 8, n);
        simdgroup_store(acc10, out + (row + 8) * n + col, n);
        simdgroup_store(acc11, out + (row + 8) * n + col + 8, n);
    } else if (row < m) {
        threadgroup float *tile = tail + sg * 256;
        simdgroup_store(acc00, tile, 16);
        simdgroup_store(acc01, tile + 8, 16);
        simdgroup_store(acc10, tile + 128, 16);
        simdgroup_store(acc11, tile + 136, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = laneid; i < (m - row) * 16; i += 32)
            out[(row + i / 16) * n + col + i % 16] = tile[i];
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
    uint row_base = group.y * 32, col_base = group.x * 32;
    uint row = row_base + (sg / 2) * 16, col = col_base + (sg % 2) * 16;
    uint tid = sg * 32 + laneid;
    uint tr = tid >> 2;
    uint tc = (tid & 3) << 3;
    uint nblk = k >> 5;
    device const half *sc = (device const half *)(w + ulong(n) * ulong(k >> 1));

    threadgroup half wtile[32 * 32];
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    simdgroup_float8x8 acc01 = acc00, acc10 = acc00, acc11 = acc00;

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

        uint csub = (sg % 2) * 16;
        for (uint u = 0; u < 32; u += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, x + row * k + i + u, k);
            simdgroup_load(a1, x + (row + 8) * k + i + u, k);
            simdgroup_load(b0, wtile + csub * 32 + u, 32, ulong2(0), true);
            simdgroup_load(b1, wtile + (csub + 8) * 32 + u, 32, ulong2(0), true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float tail[4 * 256];
    if (row + 16 <= m) {
        simdgroup_store(acc00, out + row * n + col, n);
        simdgroup_store(acc01, out + row * n + col + 8, n);
        simdgroup_store(acc10, out + (row + 8) * n + col, n);
        simdgroup_store(acc11, out + (row + 8) * n + col + 8, n);
    } else if (row < m) {
        threadgroup float *tile = tail + sg * 256;
        simdgroup_store(acc00, tile, 16);
        simdgroup_store(acc01, tile + 8, 16);
        simdgroup_store(acc10, tile + 128, 16);
        simdgroup_store(acc11, tile + 136, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = laneid; i < (m - row) * 16; i += 32)
            out[(row + i / 16) * n + col + i % 16] = tile[i];
    }
}
