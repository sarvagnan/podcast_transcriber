#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "metal.h"
#include "shaders.h" /* generated via: xxd -i shaders.metal > shaders.h */

#define D_MODEL        512
#define N_HEADS        8
#define HEAD_DIM       64
#define D_FF           2048
#define N_LAYERS       31
#define HEAD_DIM_PROJ  192
#define SUBSAMPLING    8
#define UP_OUT         (HEAD_DIM_PROJ * SUBSAMPLING) /* 1536 */
#define NUM_SPEAKERS   8
#define MAX_SEQ_LEN    684
#define MAX_SEQ_STRIDE ((MAX_SEQ_LEN + 7) & ~7)      /* 688 */
#define ROPE_THETA     10000.0

@interface DiarizeMetalCtx : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;

    /* Compute pipelines */
    id<MTLComputePipelineState> p_ln_f32;
    id<MTLComputePipelineState> p_ln_f32_to_f16;
    id<MTLComputePipelineState> p_add_bias_ln_f16;
    id<MTLComputePipelineState> p_add_bias_f16_to_f32;
    id<MTLComputePipelineState> p_qkv_rope_split;
    id<MTLComputePipelineState> p_attn_softmax;
    id<MTLComputePipelineState> p_attn_merge;
    id<MTLComputePipelineState> p_bias_gelu;
    id<MTLComputePipelineState> p_bias_f16;
    id<MTLComputePipelineState> p_bias_relu_f16;
    id<MTLComputePipelineState> p_bias_f16_to_f32;

    /* Model weights on GPU */
    id<MTLBuffer> in_ln_w, in_ln_b;
    id<MTLBuffer> l_w_qkv[N_LAYERS], l_w_o[N_LAYERS], l_w_fc1[N_LAYERS], l_w_fc2[N_LAYERS];
    id<MTLBuffer> l_ln1_w[N_LAYERS], l_ln1_b[N_LAYERS], l_o_b[N_LAYERS];
    id<MTLBuffer> l_ln2_w[N_LAYERS], l_ln2_b[N_LAYERS], l_fc1_b[N_LAYERS], l_fc2_b[N_LAYERS];
    id<MTLBuffer> out_ln_w, out_ln_b;
    id<MTLBuffer> proj_w, proj_b;
    id<MTLBuffer> up_conv_w[3], up_conv_b;
    id<MTLBuffer> cls_dense_w, cls_dense_b;
    id<MTLBuffer> cls_out_w, cls_out_b;
    id<MTLBuffer> rope_cos, rope_sin;

    /* Reusable workspace buffers */
    id<MTLBuffer> in_embeds;
    id<MTLBuffer> mask_buf;
    id<MTLBuffer> h_f32;
    id<MTLBuffer> norm_f16;
    id<MTLBuffer> tmp_f16;
    id<MTLBuffer> qkv_f16;
    id<MTLBuffer> qh_f16;
    id<MTLBuffer> kh_f16;
    id<MTLBuffer> vh_f16;
    id<MTLBuffer> ctx_h_f16;
    id<MTLBuffer> scores_f16;
    id<MTLBuffer> ffn_f16;
    id<MTLBuffer> head192_f16;
    id<MTLBuffer> up_f16;
    id<MTLBuffer> cls_h_f16;
    id<MTLBuffer> logits_f16;
    id<MTLBuffer> logits_f32;

    /* Cached MPSMatrixMultiplication kernels for cached_S */
    int cached_S;
    MPSMatrixMultiplication *mm_qkv;
    MPSMatrixMultiplication *mm_qkt;
    MPSMatrixMultiplication *mm_sv;
    MPSMatrixMultiplication *mm_o;
    MPSMatrixMultiplication *mm_fc1;
    MPSMatrixMultiplication *mm_fc2;
    MPSMatrixMultiplication *mm_proj;
    MPSMatrixMultiplication *mm_up_mid;
    MPSMatrixMultiplication *mm_up_side;
    MPSMatrixMultiplication *mm_cls_dense;
    MPSMatrixMultiplication *mm_cls_out;

    /* Weight MPSMatrix wrappers */
    MPSMatrix *mw_qkv[N_LAYERS];
    MPSMatrix *mw_o[N_LAYERS];
    MPSMatrix *mw_fc1[N_LAYERS];
    MPSMatrix *mw_fc2[N_LAYERS];
    MPSMatrix *mw_proj;
    MPSMatrix *mw_up[3];
    MPSMatrix *mw_cls_dense;
    MPSMatrix *mw_cls_out;

    id<MTLCommandBuffer> inflight;
}
@end

@implementation DiarizeMetalCtx
@end

static id<MTLBuffer> make_f32_buf(id<MTLDevice> dev, const float *src, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithBytes:src length:n * sizeof(float) options:MTLResourceStorageModeShared];
    return b;
}

static id<MTLBuffer> make_f16_buf(id<MTLDevice> dev, const float *src, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n * sizeof(__fp16) options:MTLResourceStorageModeShared];
    __fp16 *dst = (__fp16 *)[b contents];
    for (size_t i = 0; i < n; i++) dst[i] = (__fp16)src[i];
    return b;
}

static id<MTLBuffer> make_qkv_f16_buf(id<MTLDevice> dev,
                                      const float *qw, const float *kw, const float *vw) {
    size_t mat = (size_t)D_MODEL * D_MODEL;
    id<MTLBuffer> b = [dev newBufferWithLength:3 * mat * sizeof(__fp16) options:MTLResourceStorageModeShared];
    __fp16 *dst = (__fp16 *)[b contents];
    for (size_t i = 0; i < mat; i++) dst[i]           = (__fp16)qw[i];
    for (size_t i = 0; i < mat; i++) dst[mat + i]     = (__fp16)kw[i];
    for (size_t i = 0; i < mat; i++) dst[2 * mat + i] = (__fp16)vw[i];
    return b;
}

static MPSMatrix *wrap_f16(id<MTLBuffer> buf, NSUInteger offset, NSUInteger rows, NSUInteger cols, NSUInteger rowBytes) {
    MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                      columns:cols
                                                                     rowBytes:rowBytes
                                                                     dataType:MPSDataTypeFloat16];
    return [[MPSMatrix alloc] initWithBuffer:buf offset:offset descriptor:desc];
}

static MPSMatrix *wrap_f16_batched(id<MTLBuffer> buf, NSUInteger rows, NSUInteger cols,
                                   NSUInteger rowBytes, NSUInteger batches) {
    MPSMatrixDescriptor *desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                                      columns:cols
                                                                     matrices:batches
                                                                     rowBytes:rowBytes
                                                                  matrixBytes:rows * rowBytes
                                                                     dataType:MPSDataTypeFloat16];
    return [[MPSMatrix alloc] initWithBuffer:buf descriptor:desc];
}

static id<MTLComputePipelineState> make_pipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "metal: missing kernel %s\n", [name UTF8String]);
        exit(1);
    }
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) {
        fprintf(stderr, "metal: pipeline %s failed: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        exit(1);
    }
    return ps;
}

static void ensure_mps_kernels(DiarizeMetalCtx *mc, int S) {
    if (mc->cached_S == S) return;
    mc->cached_S = S;
    id<MTLDevice> d = mc->device;
    double attn_scale = 1.0 / sqrt((double)HEAD_DIM);

    mc->mm_qkv = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
        resultRows:S resultColumns:3 * D_MODEL interiorColumns:D_MODEL alpha:1.0 beta:0.0];

    mc->mm_qkt = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
        resultRows:S resultColumns:S interiorColumns:HEAD_DIM alpha:attn_scale beta:0.0];
    mc->mm_qkt.batchStart = 0;
    mc->mm_qkt.batchSize = N_HEADS;

    mc->mm_sv = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:NO
        resultRows:S resultColumns:HEAD_DIM interiorColumns:S alpha:1.0 beta:0.0];
    mc->mm_sv.batchStart = 0;
    mc->mm_sv.batchSize = N_HEADS;

    mc->mm_o = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
        resultRows:S resultColumns:D_MODEL interiorColumns:D_MODEL alpha:1.0 beta:0.0];

    mc->mm_fc1 = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
        resultRows:S resultColumns:D_FF interiorColumns:D_MODEL alpha:1.0 beta:0.0];

    mc->mm_fc2 = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
        resultRows:S resultColumns:D_MODEL interiorColumns:D_FF alpha:1.0 beta:0.0];

    mc->mm_proj = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
        resultRows:S resultColumns:HEAD_DIM_PROJ interiorColumns:D_MODEL alpha:1.0 beta:0.0];

    mc->mm_up_mid = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
        resultRows:S resultColumns:UP_OUT interiorColumns:HEAD_DIM_PROJ alpha:1.0 beta:0.0];

    if (S > 1) {
        mc->mm_up_side = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
            resultRows:(S - 1) resultColumns:UP_OUT interiorColumns:HEAD_DIM_PROJ alpha:1.0 beta:1.0];
    } else {
        mc->mm_up_side = nil;
    }

    int S_up = S * SUBSAMPLING;
    mc->mm_cls_dense = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
        resultRows:S_up resultColumns:HEAD_DIM_PROJ interiorColumns:HEAD_DIM_PROJ alpha:1.0 beta:0.0];

    mc->mm_cls_out = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES
        resultRows:S_up resultColumns:NUM_SPEAKERS interiorColumns:HEAD_DIM_PROJ alpha:1.0 beta:0.0];
}

metal_ctx_t *metal_init(const metal_weights_t *w) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "metal: MTLCreateSystemDefaultDevice returned nil\n");
            return NULL;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (!q) {
            fprintf(stderr, "metal: failed to create command queue\n");
            return NULL;
        }

        NSString *src = [[NSString alloc] initWithBytes:shaders_metal length:shaders_metal_len encoding:NSUTF8StringEncoding];
        NSError *err = nil;
        MTLCompileOptions *opts = [MTLCompileOptions new];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "metal: shader compile failed: %s\n", [[err localizedDescription] UTF8String]);
            return NULL;
        }

        DiarizeMetalCtx *mc = [DiarizeMetalCtx new];
        mc->device = dev;
        mc->queue = q;
        mc->library = lib;

        mc->p_ln_f32              = make_pipe(dev, lib, @"layer_norm_f32");
        mc->p_ln_f32_to_f16       = make_pipe(dev, lib, @"layer_norm_f32_to_f16");
        mc->p_add_bias_ln_f16     = make_pipe(dev, lib, @"add_bias_and_ln_f16");
        mc->p_add_bias_f16_to_f32 = make_pipe(dev, lib, @"add_bias_f16_to_f32");
        mc->p_qkv_rope_split      = make_pipe(dev, lib, @"qkv_rope_split_f16");
        mc->p_attn_softmax        = make_pipe(dev, lib, @"attn_softmax_f16");
        mc->p_attn_merge          = make_pipe(dev, lib, @"attn_merge_f16");
        mc->p_bias_gelu           = make_pipe(dev, lib, @"bias_gelu_f16");
        mc->p_bias_f16            = make_pipe(dev, lib, @"bias_f16");
        mc->p_bias_relu_f16       = make_pipe(dev, lib, @"bias_relu_f16");
        mc->p_bias_f16_to_f32     = make_pipe(dev, lib, @"bias_f16_to_f32");

        /* Upload weights (FP16 for matrices, FP32 for small norms & biases) */
        mc->in_ln_w = make_f32_buf(dev, w->in_ln_w, D_MODEL);
        mc->in_ln_b = make_f32_buf(dev, w->in_ln_b, D_MODEL);
        mc->out_ln_w = make_f32_buf(dev, w->out_ln_w, D_MODEL);
        mc->out_ln_b = make_f32_buf(dev, w->out_ln_b, D_MODEL);

        for (int l = 0; l < N_LAYERS; l++) {
            const metal_layer_ptrs_t *wl = &w->layers[l];
            mc->l_ln1_w[l] = make_f32_buf(dev, wl->ln1_w, D_MODEL);
            mc->l_ln1_b[l] = make_f32_buf(dev, wl->ln1_b, D_MODEL);
            mc->l_w_qkv[l] = make_qkv_f16_buf(dev, wl->q_w, wl->k_w, wl->v_w);
            mc->l_w_o[l]   = make_f16_buf(dev, wl->o_w, (size_t)D_MODEL * D_MODEL);
            mc->l_o_b[l]   = make_f32_buf(dev, wl->o_b, D_MODEL);
            mc->l_ln2_w[l] = make_f32_buf(dev, wl->ln2_w, D_MODEL);
            mc->l_ln2_b[l] = make_f32_buf(dev, wl->ln2_b, D_MODEL);
            mc->l_w_fc1[l] = make_f16_buf(dev, wl->fc1_w, (size_t)D_FF * D_MODEL);
            mc->l_fc1_b[l] = make_f32_buf(dev, wl->fc1_b, D_FF);
            mc->l_w_fc2[l] = make_f16_buf(dev, wl->fc2_w, (size_t)D_MODEL * D_FF);
            mc->l_fc2_b[l] = make_f32_buf(dev, wl->fc2_b, D_MODEL);

            mc->mw_qkv[l] = wrap_f16(mc->l_w_qkv[l], 0, 3 * D_MODEL, D_MODEL, D_MODEL * 2);
            mc->mw_o[l]   = wrap_f16(mc->l_w_o[l],   0, D_MODEL, D_MODEL, D_MODEL * 2);
            mc->mw_fc1[l] = wrap_f16(mc->l_w_fc1[l], 0, D_FF, D_MODEL, D_MODEL * 2);
            mc->mw_fc2[l] = wrap_f16(mc->l_w_fc2[l], 0, D_MODEL, D_FF, D_FF * 2);
        }

        mc->proj_w = make_f16_buf(dev, w->proj_w, (size_t)HEAD_DIM_PROJ * D_MODEL);
        mc->proj_b = make_f32_buf(dev, w->proj_b, HEAD_DIM_PROJ);
        mc->mw_proj = wrap_f16(mc->proj_w, 0, HEAD_DIM_PROJ, D_MODEL, D_MODEL * 2);

        for (int k = 0; k < 3; k++) {
            mc->up_conv_w[k] = make_f16_buf(dev, w->up_conv_w[k], (size_t)UP_OUT * HEAD_DIM_PROJ);
            mc->mw_up[k] = wrap_f16(mc->up_conv_w[k], 0, UP_OUT, HEAD_DIM_PROJ, HEAD_DIM_PROJ * 2);
        }
        mc->up_conv_b = make_f32_buf(dev, w->up_conv_b, UP_OUT);

        mc->cls_dense_w = make_f16_buf(dev, w->cls_dense_w, (size_t)HEAD_DIM_PROJ * HEAD_DIM_PROJ);
        mc->cls_dense_b = make_f32_buf(dev, w->cls_dense_b, HEAD_DIM_PROJ);
        mc->mw_cls_dense = wrap_f16(mc->cls_dense_w, 0, HEAD_DIM_PROJ, HEAD_DIM_PROJ, HEAD_DIM_PROJ * 2);

        mc->cls_out_w = make_f16_buf(dev, w->cls_out_w, (size_t)NUM_SPEAKERS * HEAD_DIM_PROJ);
        mc->cls_out_b = make_f32_buf(dev, w->cls_out_b, NUM_SPEAKERS);
        mc->mw_cls_out = wrap_f16(mc->cls_out_w, 0, NUM_SPEAKERS, HEAD_DIM_PROJ, HEAD_DIM_PROJ * 2);

        /* Precompute RoPE cos/sin on GPU */
        float cos_tbl[MAX_SEQ_LEN * (HEAD_DIM / 2)];
        float sin_tbl[MAX_SEQ_LEN * (HEAD_DIM / 2)];
        double inv_freq[HEAD_DIM / 2];
        for (int j = 0; j < HEAD_DIM / 2; j++) {
            inv_freq[j] = 1.0 / pow(ROPE_THETA, (double)(2 * j) / (double)HEAD_DIM);
        }
        for (int p = 0; p < MAX_SEQ_LEN; p++) {
            for (int j = 0; j < HEAD_DIM / 2; j++) {
                double ang = (double)p * inv_freq[j];
                cos_tbl[p * (HEAD_DIM / 2) + j] = (float)cos(ang);
                sin_tbl[p * (HEAD_DIM / 2) + j] = (float)sin(ang);
            }
        }
        mc->rope_cos = make_f32_buf(dev, cos_tbl, MAX_SEQ_LEN * (HEAD_DIM / 2));
        mc->rope_sin = make_f32_buf(dev, sin_tbl, MAX_SEQ_LEN * (HEAD_DIM / 2));

        /* Reusable workspace buffers (~18 MB total) */
        MTLResourceOptions sh = MTLResourceStorageModeShared;
        mc->in_embeds   = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * D_MODEL * 4 options:sh];
        mc->mask_buf    = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN options:sh];
        mc->h_f32       = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * D_MODEL * 4 options:sh];
        mc->norm_f16    = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * D_MODEL * 2 options:sh];
        mc->tmp_f16     = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * D_MODEL * 2 options:sh];
        mc->qkv_f16     = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * 3 * D_MODEL * 2 options:sh];
        mc->qh_f16      = [dev newBufferWithLength:(size_t)N_HEADS * MAX_SEQ_LEN * HEAD_DIM * 2 options:sh];
        mc->kh_f16      = [dev newBufferWithLength:(size_t)N_HEADS * MAX_SEQ_LEN * HEAD_DIM * 2 options:sh];
        mc->vh_f16      = [dev newBufferWithLength:(size_t)N_HEADS * MAX_SEQ_LEN * HEAD_DIM * 2 options:sh];
        mc->ctx_h_f16   = [dev newBufferWithLength:(size_t)N_HEADS * MAX_SEQ_LEN * HEAD_DIM * 2 options:sh];
        mc->scores_f16  = [dev newBufferWithLength:(size_t)N_HEADS * MAX_SEQ_LEN * MAX_SEQ_STRIDE * 2 options:sh];
        mc->ffn_f16     = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * D_FF * 2 options:sh];
        mc->head192_f16 = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * HEAD_DIM_PROJ * 2 options:sh];
        mc->up_f16      = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * UP_OUT * 2 options:sh];
        mc->cls_h_f16   = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * SUBSAMPLING * HEAD_DIM_PROJ * 2 options:sh];
        mc->logits_f16  = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * SUBSAMPLING * NUM_SPEAKERS * 2 options:sh];
        mc->logits_f32  = [dev newBufferWithLength:(size_t)MAX_SEQ_LEN * SUBSAMPLING * NUM_SPEAKERS * 4 options:sh];

        fprintf(stderr, "metal: initialized on %s\n", [[dev name] UTF8String]);
        return (__bridge_retained metal_ctx_t *)mc;
    }
}

static void dispatch_1d(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipe, uint32_t count) {
    [enc setComputePipelineState:pipe];
    NSUInteger tg = 256;
    [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

void metal_submit_chunk(metal_ctx_t *ctx, const float *inputs_embeds, const uint8_t *mask, int S) {
    @autoreleasepool {
        DiarizeMetalCtx *mc = (__bridge DiarizeMetalCtx *)ctx;
        ensure_mps_kernels(mc, S);

        memcpy([mc->in_embeds contents], inputs_embeds, (size_t)S * D_MODEL * sizeof(float));
        memcpy([mc->mask_buf contents], mask, (size_t)S);

        int S_stride = (S + 7) & ~7;
        int S_up = S * SUBSAMPLING;
        uint32_t uD = D_MODEL;
        uint32_t uS = (uint32_t)S;
        uint32_t uS_stride = (uint32_t)S_stride;

        /* Activation MPSMatrix wrappers for this S */
        MPSMatrix *m_norm    = wrap_f16(mc->norm_f16,    0, S, D_MODEL, D_MODEL * 2);
        MPSMatrix *m_tmp     = wrap_f16(mc->tmp_f16,     0, S, D_MODEL, D_MODEL * 2);
        MPSMatrix *m_qkv     = wrap_f16(mc->qkv_f16,     0, S, 3 * D_MODEL, 3 * D_MODEL * 2);
        MPSMatrix *m_qh      = wrap_f16_batched(mc->qh_f16,     S, HEAD_DIM, HEAD_DIM * 2, N_HEADS);
        MPSMatrix *m_kh      = wrap_f16_batched(mc->kh_f16,     S, HEAD_DIM, HEAD_DIM * 2, N_HEADS);
        MPSMatrix *m_vh      = wrap_f16_batched(mc->vh_f16,     S, HEAD_DIM, HEAD_DIM * 2, N_HEADS);
        MPSMatrix *m_ctx_h   = wrap_f16_batched(mc->ctx_h_f16,  S, HEAD_DIM, HEAD_DIM * 2, N_HEADS);
        MPSMatrix *m_scores  = wrap_f16_batched(mc->scores_f16, S, S, S_stride * 2, N_HEADS);
        MPSMatrix *m_ffn     = wrap_f16(mc->ffn_f16,     0, S, D_FF, D_FF * 2);
        MPSMatrix *m_head192 = wrap_f16(mc->head192_f16, 0, S, HEAD_DIM_PROJ, HEAD_DIM_PROJ * 2);
        MPSMatrix *m_up_s    = wrap_f16(mc->up_f16,      0, S, UP_OUT, UP_OUT * 2);
        MPSMatrix *m_up_flat = wrap_f16(mc->up_f16,      0, S_up, HEAD_DIM_PROJ, HEAD_DIM_PROJ * 2);
        MPSMatrix *m_cls_h   = wrap_f16(mc->cls_h_f16,   0, S_up, HEAD_DIM_PROJ, HEAD_DIM_PROJ * 2);
        MPSMatrix *m_logits  = wrap_f16(mc->logits_f16,  0, S_up, NUM_SPEAKERS, NUM_SPEAKERS * 2);

        id<MTLCommandBuffer> cmd = [mc->queue commandBuffer];

        /* 1. input_layer_norm(inputs_embeds) -> h_f32 */
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:mc->p_ln_f32];
            [enc setBuffer:mc->in_embeds offset:0 atIndex:0];
            [enc setBuffer:mc->in_ln_w   offset:0 atIndex:1];
            [enc setBuffer:mc->in_ln_b   offset:0 atIndex:2];
            [enc setBuffer:mc->h_f32     offset:0 atIndex:3];
            [enc setBytes:&uD length:sizeof(uD) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }

        /* 2. 31 Transformer layers */
        for (int l = 0; l < N_LAYERS; l++) {
            /* ln1: h_f32 -> norm_f16 */
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:mc->p_ln_f32_to_f16];
                [enc setBuffer:mc->h_f32      offset:0 atIndex:0];
                [enc setBuffer:mc->l_ln1_w[l] offset:0 atIndex:1];
                [enc setBuffer:mc->l_ln1_b[l] offset:0 atIndex:2];
                [enc setBuffer:mc->norm_f16   offset:0 atIndex:3];
                [enc setBytes:&uD length:sizeof(uD) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            /* Fused QKV GEMM */
            [mc->mm_qkv encodeToCommandBuffer:cmd leftMatrix:m_norm rightMatrix:mc->mw_qkv[l] resultMatrix:m_qkv];

            /* Split Q/K/V + split-half RoPE */
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:mc->p_qkv_rope_split];
                [enc setBuffer:mc->qkv_f16  offset:0 atIndex:0];
                [enc setBuffer:mc->rope_cos offset:0 atIndex:1];
                [enc setBuffer:mc->rope_sin offset:0 atIndex:2];
                [enc setBuffer:mc->qh_f16   offset:0 atIndex:3];
                [enc setBuffer:mc->kh_f16   offset:0 atIndex:4];
                [enc setBuffer:mc->vh_f16   offset:0 atIndex:5];
                [enc setBytes:&uS length:sizeof(uS) atIndex:6];
                [enc dispatchThreads:MTLSizeMake(256, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                [enc endEncoding];
            }

            /* Batched Q @ K^T * scale */
            [mc->mm_qkt encodeToCommandBuffer:cmd leftMatrix:m_qh rightMatrix:m_kh resultMatrix:m_scores];

            /* Masked Softmax */
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:mc->p_attn_softmax];
                [enc setBuffer:mc->scores_f16 offset:0 atIndex:0];
                [enc setBuffer:mc->mask_buf   offset:0 atIndex:1];
                [enc setBytes:&uS length:sizeof(uS) atIndex:2];
                [enc setBytes:&uS_stride length:sizeof(uS_stride) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(S, N_HEADS, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            /* Batched softmax(QK^T) @ V */
            [mc->mm_sv encodeToCommandBuffer:cmd leftMatrix:m_scores rightMatrix:m_vh resultMatrix:m_ctx_h];

            /* Merge heads -> norm_f16 */
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:mc->p_attn_merge];
                [enc setBuffer:mc->ctx_h_f16 offset:0 atIndex:0];
                [enc setBuffer:mc->norm_f16  offset:0 atIndex:1];
                [enc setBytes:&uS length:sizeof(uS) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(D_MODEL, S, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                [enc endEncoding];
            }

            /* o_proj -> tmp_f16 */
            [mc->mm_o encodeToCommandBuffer:cmd leftMatrix:m_norm rightMatrix:mc->mw_o[l] resultMatrix:m_tmp];

            /* Fused: h_f32 += tmp_f16 + o_b, then ln2(h_f32) -> norm_f16 */
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setComputePipelineState:mc->p_add_bias_ln_f16];
                [enc setBuffer:mc->h_f32      offset:0 atIndex:0];
                [enc setBuffer:mc->tmp_f16    offset:0 atIndex:1];
                [enc setBuffer:mc->l_o_b[l]   offset:0 atIndex:2];
                [enc setBuffer:mc->l_ln2_w[l] offset:0 atIndex:3];
                [enc setBuffer:mc->l_ln2_b[l] offset:0 atIndex:4];
                [enc setBuffer:mc->norm_f16   offset:0 atIndex:5];
                [enc setBytes:&uD length:sizeof(uD) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            }

            /* fc1 -> ffn_f16 */
            [mc->mm_fc1 encodeToCommandBuffer:cmd leftMatrix:m_norm rightMatrix:mc->mw_fc1[l] resultMatrix:m_ffn];

            /* fc1_b + GELU */
            {
                uint32_t uFF = D_FF, uN = (uint32_t)S * D_FF;
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:mc->ffn_f16    offset:0 atIndex:0];
                [enc setBuffer:mc->l_fc1_b[l] offset:0 atIndex:1];
                [enc setBytes:&uFF length:sizeof(uFF) atIndex:2];
                [enc setBytes:&uN  length:sizeof(uN)  atIndex:3];
                dispatch_1d(enc, mc->p_bias_gelu, uN);
                [enc endEncoding];
            }

            /* fc2 -> tmp_f16 */
            [mc->mm_fc2 encodeToCommandBuffer:cmd leftMatrix:m_ffn rightMatrix:mc->mw_fc2[l] resultMatrix:m_tmp];

            /* Residual add: h_f32 += tmp_f16 + fc2_b */
            {
                uint32_t uN = (uint32_t)S * D_MODEL;
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:mc->h_f32      offset:0 atIndex:0];
                [enc setBuffer:mc->tmp_f16    offset:0 atIndex:1];
                [enc setBuffer:mc->l_fc2_b[l] offset:0 atIndex:2];
                [enc setBytes:&uD length:sizeof(uD) atIndex:3];
                [enc setBytes:&uN length:sizeof(uN) atIndex:4];
                dispatch_1d(enc, mc->p_add_bias_f16_to_f32, uN);
                [enc endEncoding];
            }
        }

        /* 3. Final LN -> proj(512 -> 192) */
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:mc->p_ln_f32_to_f16];
            [enc setBuffer:mc->h_f32    offset:0 atIndex:0];
            [enc setBuffer:mc->out_ln_w offset:0 atIndex:1];
            [enc setBuffer:mc->out_ln_b offset:0 atIndex:2];
            [enc setBuffer:mc->norm_f16 offset:0 atIndex:3];
            [enc setBytes:&uD length:sizeof(uD) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(S, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
        }
        [mc->mm_proj encodeToCommandBuffer:cmd leftMatrix:m_norm rightMatrix:mc->mw_proj resultMatrix:m_head192];
        {
            uint32_t uB = HEAD_DIM_PROJ, uN = (uint32_t)S * HEAD_DIM_PROJ;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:mc->head192_f16 offset:0 atIndex:0];
            [enc setBuffer:mc->proj_b      offset:0 atIndex:1];
            [enc setBytes:&uB length:sizeof(uB) atIndex:2];
            [enc setBytes:&uN length:sizeof(uN) atIndex:3];
            dispatch_1d(enc, mc->p_bias_f16, uN);
            [enc endEncoding];
        }

        /* 4. Subpixel Conv1d(192 -> 1536, k=3, pad=1) */
        [mc->mm_up_mid encodeToCommandBuffer:cmd leftMatrix:m_head192 rightMatrix:mc->mw_up[1] resultMatrix:m_up_s];
        if (S > 1) {
            MPSMatrix *m_h_0  = wrap_f16(mc->head192_f16, 0,                  S - 1, HEAD_DIM_PROJ, HEAD_DIM_PROJ * 2);
            MPSMatrix *m_h_1  = wrap_f16(mc->head192_f16, HEAD_DIM_PROJ * 2,  S - 1, HEAD_DIM_PROJ, HEAD_DIM_PROJ * 2);
            MPSMatrix *m_up_0 = wrap_f16(mc->up_f16,      0,                  S - 1, UP_OUT, UP_OUT * 2);
            MPSMatrix *m_up_1 = wrap_f16(mc->up_f16,      UP_OUT * 2,         S - 1, UP_OUT, UP_OUT * 2);
            [mc->mm_up_side encodeToCommandBuffer:cmd leftMatrix:m_h_0 rightMatrix:mc->mw_up[0] resultMatrix:m_up_1];
            [mc->mm_up_side encodeToCommandBuffer:cmd leftMatrix:m_h_1 rightMatrix:mc->mw_up[2] resultMatrix:m_up_0];
        }
        {
            uint32_t uB = UP_OUT, uN = (uint32_t)S * UP_OUT;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:mc->up_f16    offset:0 atIndex:0];
            [enc setBuffer:mc->up_conv_b offset:0 atIndex:1];
            [enc setBytes:&uB length:sizeof(uB) atIndex:2];
            [enc setBytes:&uN length:sizeof(uN) atIndex:3];
            dispatch_1d(enc, mc->p_bias_relu_f16, uN);
            [enc endEncoding];
        }

        /* 5. Classifier: dense(192->192) + ReLU -> out_proj(192->8) + FP32 cast */
        [mc->mm_cls_dense encodeToCommandBuffer:cmd leftMatrix:m_up_flat rightMatrix:mc->mw_cls_dense resultMatrix:m_cls_h];
        {
            uint32_t uB = HEAD_DIM_PROJ, uN = (uint32_t)S_up * HEAD_DIM_PROJ;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:mc->cls_h_f16   offset:0 atIndex:0];
            [enc setBuffer:mc->cls_dense_b offset:0 atIndex:1];
            [enc setBytes:&uB length:sizeof(uB) atIndex:2];
            [enc setBytes:&uN length:sizeof(uN) atIndex:3];
            dispatch_1d(enc, mc->p_bias_relu_f16, uN);
            [enc endEncoding];
        }
        [mc->mm_cls_out encodeToCommandBuffer:cmd leftMatrix:m_cls_h rightMatrix:mc->mw_cls_out resultMatrix:m_logits];
        {
            uint32_t uB = NUM_SPEAKERS, uN = (uint32_t)S_up * NUM_SPEAKERS;
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:mc->logits_f16 offset:0 atIndex:0];
            [enc setBuffer:mc->cls_out_b  offset:0 atIndex:1];
            [enc setBuffer:mc->logits_f32 offset:0 atIndex:2];
            [enc setBytes:&uB length:sizeof(uB) atIndex:3];
            [enc setBytes:&uN length:sizeof(uN) atIndex:4];
            dispatch_1d(enc, mc->p_bias_f16_to_f32, uN);
            [enc endEncoding];
        }

        [cmd commit];
        mc->inflight = cmd;
    }
}

const float *metal_wait_chunk(metal_ctx_t *ctx) {
    @autoreleasepool {
        DiarizeMetalCtx *mc = (__bridge DiarizeMetalCtx *)ctx;
        if (mc->inflight) {
            [mc->inflight waitUntilCompleted];
            if (mc->inflight.status == MTLCommandBufferStatusError) {
                fprintf(stderr, "metal: command buffer error: %s\n",
                        [[mc->inflight.error localizedDescription] UTF8String]);
                exit(1);
            }
            mc->inflight = nil;
        }
        return (const float *)[mc->logits_f32 contents];
    }
}

void metal_free(metal_ctx_t *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        DiarizeMetalCtx *mc = (__bridge_transfer DiarizeMetalCtx *)ctx;
        mc->inflight = nil;
        (void)mc;
    }
}
