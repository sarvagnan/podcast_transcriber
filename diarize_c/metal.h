#ifndef DIARIZE_METAL_H
#define DIARIZE_METAL_H

#include <stdint.h>

typedef struct {
    const float *ln1_w, *ln1_b;
    const float *q_w, *k_w, *v_w;
    const float *o_w, *o_b;
    const float *ln2_w, *ln2_b;
    const float *fc1_w, *fc1_b;
    const float *fc2_w, *fc2_b;
} metal_layer_ptrs_t;

typedef struct {
    const float *in_ln_w, *in_ln_b;
    metal_layer_ptrs_t layers[31];
    const float *out_ln_w, *out_ln_b;
    const float *proj_w, *proj_b;
    const float *up_conv_w[3]; /* 3 x (1536, 192) */
    const float *up_conv_b;    /* (1536,) */
    const float *cls_dense_w, *cls_dense_b;
    const float *cls_out_w, *cls_out_b;
} metal_weights_t;

typedef struct metal_ctx metal_ctx_t;

metal_ctx_t *metal_init(const metal_weights_t *w);
void metal_submit_chunk(metal_ctx_t *mc, const float *inputs_embeds, const uint8_t *mask, int S);
const float *metal_wait_chunk(metal_ctx_t *mc);
void metal_free(metal_ctx_t *mc);

#endif /* DIARIZE_METAL_H */
