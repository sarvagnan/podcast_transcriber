#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "cohere_asr.h"
#include "backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Embed source so the executable also works outside the build directory.
 * Compilation uses Metal.framework, no separately installed shader tools. */
static const unsigned char shaders[] = {
#include "build/shaders.h"
};
typedef struct {
    int n, p, q, r, op;
} Params;
typedef struct {
    int dim, kvheads, slot_stride, _pad;
    int keys[16];
} BatchAttendParams;
enum quant_mode { QUANT_FP16 = 0, QUANT_Q8 = 1, QUANT_Q4 = 2 };
enum pipeline {
    POINT, HEADS, RMS, ATTEND, SELECT, ROW, GEMV, PACK, GEMM, GROUP,
    ROW_Q8, ROW_Q4, GEMV_Q8, GEMV_Q4, GEMM_Q8, GEMM_Q4,
    GEMB4, GEMB8, GEMB16, GEMB4_Q8, GEMB8_Q8, GEMB16_Q8, GEMB4_Q4, GEMB8_Q4, GEMB16_Q4,
    HEADS_B, CACHE_B, ATTEND_B, SELECT_B, COUNT
};
@interface MetalState : NSObject {
  @public
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    id<MTLComputePipelineState> pipelines[COUNT];
    NSMutableArray<id<MTLBuffer>> *owned;
    id<MTLBuffer> scratch, token;
    enum quant_mode quant;
    BOOL failed;
}
@end
@implementation MetalState
@end

static MetalState *state(device *d) {
    return (__bridge MetalState *)(void *)d;
}
static id<MTLBuffer> buffer(buf b) {
    return (__bridge id<MTLBuffer>)b;
}
static enum quant_mode env_quant_mode(void) {
    const char *q = getenv("COHERE_QUANT");
    if (!q || !*q) return QUANT_FP16;
    if (!strcmp(q, "q8") || !strcmp(q, "Q8") || !strcmp(q, "q8_0") || !strcmp(q, "Q8_0"))
        return QUANT_Q8;
    if (!strcmp(q, "q4") || !strcmp(q, "Q4") || !strcmp(q, "q4_0") || !strcmp(q, "Q4_0"))
        return QUANT_Q4;
    return QUANT_FP16;
}
const char *cohere_backend(void) {
    enum quant_mode q = env_quant_mode();
    if (q == QUANT_Q8) return "Metal (Q8_0)";
    if (q == QUANT_Q4) return "Metal (Q4_0)";
    return "Metal";
}
device *dev_open(int threads) {
    (void)threads;
    @autoreleasepool {
        MetalState *s = [MetalState new];
        s->gpu = MTLCreateSystemDefaultDevice();
        s->queue = [s->gpu newCommandQueue];
        s->owned = [NSMutableArray array];
        s->quant = env_quant_mode();
        if (!s->queue) {
            fprintf(stderr, "No Metal device\n");
            return NULL;
        }
        NSError *err = nil;
        NSString *code = [[NSString alloc] initWithBytes:shaders
                                                  length:sizeof(shaders)
                                                encoding:NSUTF8StringEncoding];
        MTLCompileOptions *options = [MTLCompileOptions new];
        id<MTLLibrary> lib = [s->gpu newLibraryWithSource:code options:options error:&err];
        if (!lib) {
            fprintf(stderr, "%s\n", err.localizedDescription.UTF8String);
            return NULL;
        }
        NSArray *names = @[
            @"pointwise", @"head_norm", @"rms_norm", @"attend", @"select_token", @"token_row",
            @"matrix_vector", @"pack_rows", @"matmul", @"group_norm",
            @"token_row_q8", @"token_row_q4", @"matrix_vector_q8", @"matrix_vector_q4",
            @"matmul_q8", @"matmul_q4",
            @"matrix_batch4", @"matrix_batch8", @"matrix_batch16",
            @"matrix_batch4_q8", @"matrix_batch8_q8", @"matrix_batch16_q8",
            @"matrix_batch4_q4", @"matrix_batch8_q4", @"matrix_batch16_q4",
            @"head_norm_batch", @"cache_batch", @"attend_batch", @"select_token_batch"
        ];
        for (int i = 0; i < COUNT; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (!fn) return NULL;
            s->pipelines[i] = [s->gpu newComputePipelineStateWithFunction:fn error:&err];
            if (!s->pipelines[i] || s->pipelines[i].threadExecutionWidth != 32 ||
                s->pipelines[i].maxTotalThreadsPerThreadgroup < 256) {
                fprintf(stderr, "Metal pipeline %s unavailable: %s\n", [names[i] UTF8String],
                        err ? err.localizedDescription.UTF8String : "unsupported threadgroup");
                return NULL;
            }
        }
        s->scratch = [s->gpu newBufferWithLength:16 * 1024 * 1024
                                         options:MTLResourceStorageModePrivate];
        s->token = [s->gpu newBufferWithLength:16 * 4 options:MTLResourceStorageModeShared];
        if (!s->scratch || !s->token) return NULL;
        return (device *)(__bridge_retained void *)s;
    }
}
int dev_sync(device *d) {
    @autoreleasepool {
        MetalState *s = state(d);
        if (s->command) {
            [s->encoder endEncoding];
            [s->command commit];
            [s->command waitUntilCompleted];
            if (s->command.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "Metal: %s\n", s->command.error.localizedDescription.UTF8String);
                s->failed = YES;
            }
            s->encoder = nil;
            s->command = nil;
        }
        return !s->failed;
    }
}
void dev_weights_done(device *d) {
    (void)d;
}
void dev_close(device *d) {
    if (d) {
        dev_sync(d);
        CFBridgingRelease((void *)d);
    }
}
static buf allocate(device *d, size_t bytes) {
    MetalState *s = state(d);
    id<MTLBuffer> b = [s->gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) {
        s->failed = YES;
        return NULL;
    }
    [s->owned addObject:b];
    return (__bridge void *)b;
}
buf dev_alloc(device *d, size_t count, const float *init) {
    buf b = allocate(d, count * 4);
    if (b && init) memcpy(buffer(b).contents, init, count * 4);
    return b;
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
buf dev_weight(device *d, size_t count, const uint16_t *src, int per_token) {
    MetalState *s = state(d);
    enum quant_mode q = s->quant;
    /* Keep small layers (e.g. boundary/alignment head) in lossless FP16, and keep
     * the tied token embedding / LM head (16384 x 1024) at least Q8_0 in Q4 mode. */
    if (count <= 524288 || (count % 32) != 0) q = QUANT_FP16;
    else if (q == QUANT_Q4 && per_token && count == 16384ul * 1024ul) q = QUANT_Q8;

    if (q == QUANT_Q8) {
        size_t nblk = count / 32;
        buf b = allocate(d, count + nblk * 2);
        if (!b) return NULL;
        int8_t *qdst = (int8_t *)buffer(b).contents;
        _Float16 *sdst = (_Float16 *)((uint8_t *)buffer(b).contents + count);
        const size_t blks_per_job = 4096;
        size_t jobs = (nblk + blks_per_job - 1) / blks_per_job;
        dispatch_apply(jobs, DISPATCH_APPLY_AUTO, ^(size_t job) {
          size_t b0 = job * blks_per_job;
          size_t b1 = b0 + blks_per_job;
          if (b1 > nblk) b1 = nblk;
          for (size_t blk = b0; blk < b1; blk++) {
              const uint16_t *in = src + blk * 32;
              float v[32], amax = 0.f;
              for (int j = 0; j < 32; j++) {
                  v[j] = bf16_to_f32(in[j]);
                  float av = fabsf(v[j]);
                  if (av > amax) amax = av;
              }
              _Float16 sh = (_Float16)(amax / 127.f);
              float sc = (float)sh;
              float inv = sc > 0.f ? (1.f / sc) : 0.f;
              sdst[blk] = sh;
              int8_t *out = qdst + blk * 32;
              for (int j = 0; j < 32; j++) {
                  int qi = (int)lrintf(v[j] * inv);
                  if (qi > 127) qi = 127;
                  else if (qi < -127) qi = -127;
                  out[j] = (int8_t)qi;
              }
          }
        });
        return b;
    }

    if (q == QUANT_Q4) {
        size_t nblk = count / 32;
        size_t qbytes = count / 2;
        buf b = allocate(d, qbytes + nblk * 2);
        if (!b) return NULL;
        uint8_t *qdst = (uint8_t *)buffer(b).contents;
        _Float16 *sdst = (_Float16 *)((uint8_t *)buffer(b).contents + qbytes);
        const size_t blks_per_job = 4096;
        size_t jobs = (nblk + blks_per_job - 1) / blks_per_job;
        dispatch_apply(jobs, DISPATCH_APPLY_AUTO, ^(size_t job) {
          size_t b0 = job * blks_per_job;
          size_t b1 = b0 + blks_per_job;
          if (b1 > nblk) b1 = nblk;
          for (size_t blk = b0; blk < b1; blk++) {
              const uint16_t *in = src + blk * 32;
              float v[32], amax = 0.f;
              for (int j = 0; j < 32; j++) {
                  v[j] = bf16_to_f32(in[j]);
                  float av = fabsf(v[j]);
                  if (av > amax) amax = av;
              }
              _Float16 sh = (_Float16)(amax / 7.f);
              float sc = (float)sh;
              float inv = sc > 0.f ? (1.f / sc) : 0.f;
              sdst[blk] = sh;
              uint8_t *out = qdst + blk * 16;
              for (int j = 0; j < 16; j++) {
                  int q0 = (int)lrintf(v[2 * j] * inv);
                  int q1 = (int)lrintf(v[2 * j + 1] * inv);
                  if (q0 > 7) q0 = 7; else if (q0 < -7) q0 = -7;
                  if (q1 > 7) q1 = 7; else if (q1 < -7) q1 = -7;
                  out[j] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
              }
          }
        });
        return b;
    }

    buf b = allocate(d, count * 2);
    if (!b) return NULL;
    _Float16 *dst = buffer(b).contents;
    /* The checkpoint is mapped. Convert separate pages in parallel
     * and wait for all readers before the loader releases the mapping. */
    const size_t chunk = 131072;
    size_t jobs = (count + chunk - 1) / chunk;
    dispatch_apply(jobs, DISPATCH_APPLY_AUTO, ^(size_t job) {
      size_t end = (job + 1) * chunk;
      if (end > count) end = count;
      for (size_t i = job * chunk; i < end; i++) dst[i] = (_Float16)bf16_to_f32(src[i]);
    });
    return b;
}
void dev_write(device *d, buf y, const float *x, size_t count) {
    if (dev_sync(d)) memcpy(buffer(y).contents, x, count * 4);
}
void dev_read(device *d, float *y, buf x, size_t count) {
    if (dev_sync(d)) memcpy(y, buffer(x).contents, count * 4);
}

static void dispatch(device *d, enum pipeline op, buf y, buf a, buf b, buf c, Params params, int nx,
                     int ny) {
    MetalState *s = state(d);
    if (s->failed) return;
    if (!s->command) {
        @autoreleasepool {
            s->command = [s->queue commandBuffer];
            s->encoder = [s->command computeCommandEncoder];
        }
        if (!s->encoder) {
            s->failed = YES;
            return;
        }
    }
    id<MTLComputeCommandEncoder> enc = s->encoder;
    [enc setComputePipelineState:s->pipelines[op]];
    [enc setBuffer:buffer(y) offset:0 atIndex:0];
    [enc setBuffer:buffer(a) offset:0 atIndex:1];
    [enc setBuffer:buffer(b ? b : a) offset:0 atIndex:2];
    [enc setBuffer:buffer(c ? c : a) offset:0 atIndex:3];
    [enc setBytes:&params length:sizeof params atIndex:4];
    int tg = (op == GEMM || op == GEMM_Q8 || op == GEMM_Q4) ? 128 : 256;
    [enc dispatchThreadgroups:MTLSizeMake(nx, ny, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}
static int groups(int n) {
    return (n + 255) / 256;
}
void launch(device *d, enum operation op, buf y, buf a, buf b, buf c, int n, int p, int q, int r) {
    Params s = {n, p, q, r, op};
    enum pipeline pipeline = POINT;
    int count = groups(n);
    if (op == GROUP_NORM) {
        pipeline = GROUP;
        count = 1;
    }
    if (op == NORM) {
        pipeline = RMS;
        count = n;
    }
    if (op == HEAD_NORM) {
        pipeline = HEADS;
        count = (n + 7) / 8;
    }
    if (op == ATTENTION) {
        pipeline = ATTEND;
        count = n * 8;
    }
    dispatch(d, pipeline, y, a, b, c, s, count, 1);
}
static enum quant_mode weight_kind(buf w, size_t elems) {
    size_t len = buffer(w).length;
    if (len == elems * 2) return QUANT_FP16;
    if (len == elems + (elems / 32) * 2) return QUANT_Q8;
    if (len == (elems / 2) + (elems / 32) * 2) return QUANT_Q4;
    return QUANT_FP16;
}
void linear(device *d, buf y, buf x, buf w, int m, int n, int k) {
    enum quant_mode q = weight_kind(w, (size_t)n * (size_t)k);
    if (m == 1 && (q == QUANT_FP16 || k % 128 == 0)) {
        enum pipeline op = q == QUANT_Q8 ? GEMV_Q8 : (q == QUANT_Q4 ? GEMV_Q4 : GEMV);
        dispatch(d, op, y, x, w, NULL, (Params){n, k, 0, 0, 0}, (n + 7) / 8, 1);
    } else if (m <= 16 && (q == QUANT_FP16 ? (k % 4 == 0) : (k % 128 == 0))) {
        int tier = m <= 4 ? 0 : (m <= 8 ? 1 : 2);
        enum pipeline base = q == QUANT_Q8 ? GEMB4_Q8 : (q == QUANT_Q4 ? GEMB4_Q4 : GEMB4);
        dispatch(d, (enum pipeline)(base + tier), y, x, w, NULL, (Params){n, k, m, 0, 0},
                 (n + 7) / 8, 1);
    } else {
        MetalState *s = state(d);
        buf tmp = (__bridge void *)s->scratch;
        int tile_m = q == QUANT_FP16 ? 32 : 64;
        int pad = ((m + tile_m - 1) / tile_m) * tile_m * k;
        if (pad * 2 > (int)s->scratch.length || n % 32 || k % 8 || (q != QUANT_FP16 && k % 32)) {
            s->failed = YES;
            return;
        }
        enum pipeline op = q == QUANT_Q8 ? GEMM_Q8 : (q == QUANT_Q4 ? GEMM_Q4 : GEMM);
        dispatch(d, PACK, tmp, x, NULL, NULL, (Params){m * k, pad, 0, 0, 0}, groups(pad), 1);
        dispatch(d, op, y, tmp, w, NULL, (Params){m, n, k, 0, 0}, n / 32,
                 (m + tile_m - 1) / tile_m);
    }
}
void embedding(device *d, buf y, int row, buf w, int token) {
    size_t elems = 16384ul * 1024ul;
    enum quant_mode q = weight_kind(w, elems);
    enum pipeline op = q == QUANT_Q8 ? ROW_Q8 : (q == QUANT_Q4 ? ROW_Q4 : ROW);
    dispatch(d, op, y, w, NULL, NULL, (Params){token, row, 16384, 0, 0}, 4, 1);
}
int dev_replay(device *d, int token, int pos, int frames) {
    (void)d;
    (void)token;
    (void)pos;
    (void)frames;
    return 0;
}
int dev_commit(device *d) {
    (void)d;
    return 1;
}
int top_token(device *d, buf logits) {
    MetalState *s = state(d);
    dispatch(d, SELECT, (__bridge void *)s->token, logits, NULL, NULL, (Params){0}, 1, 1);
    return dev_sync(d) ? *(int *)s->token.contents : -1;
}
int dev_max_batch(device *d) {
    (void)d;
    return 16;
}
void head_norm_batch(device *d, buf y, buf a, buf b, int batch, int heads, int dim, int pos,
                     int slot_stride) {
    int total = batch * heads;
    dispatch(d, HEADS_B, y, a, b, NULL, (Params){total, dim, heads, pos, slot_stride},
             (total + 7) / 8, 1);
}
void cache_batch(device *d, buf y, buf a, int batch, int kv, int pos, int slot_stride) {
    int total = batch * kv;
    dispatch(d, CACHE_B, y, a, NULL, NULL, (Params){total, kv, pos * kv, slot_stride, 0},
             groups(total), 1);
}
void attend_batch(device *d, buf y, buf q, buf k, buf v, int batch, const int *keys, int dim,
                  int kvheads, int slot_stride) {
    MetalState *s = state(d);
    if (s->failed || batch < 1 || batch > 16) return;
    if (!s->command) {
        @autoreleasepool {
            s->command = [s->queue commandBuffer];
            s->encoder = [s->command computeCommandEncoder];
        }
        if (!s->encoder) {
            s->failed = YES;
            return;
        }
    }
    BatchAttendParams bp = {dim, kvheads, slot_stride, 0, {0}};
    for (int i = 0; i < batch; i++) bp.keys[i] = keys[i];
    id<MTLComputeCommandEncoder> enc = s->encoder;
    [enc setComputePipelineState:s->pipelines[ATTEND_B]];
    [enc setBuffer:buffer(y) offset:0 atIndex:0];
    [enc setBuffer:buffer(q) offset:0 atIndex:1];
    [enc setBuffer:buffer(k) offset:0 atIndex:2];
    [enc setBuffer:buffer(v) offset:0 atIndex:3];
    [enc setBytes:&bp length:sizeof bp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(batch * 8, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
int top_tokens_batch(device *d, buf logits, int *out, int batch) {
    MetalState *s = state(d);
    dispatch(d, SELECT_B, (__bridge void *)s->token, logits, NULL, NULL, (Params){0}, batch, 1);
    if (!dev_sync(d)) return 0;
    memcpy(out, s->token.contents, (size_t)batch * sizeof(int));
    return 1;
}
