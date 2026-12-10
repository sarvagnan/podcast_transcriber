/*
 * Minimal pure-C11 inference engine for nvidia/Nemotron-3-Diarization.
 *
 * Reads model.safetensors directly via mmap (no conversion step) and streams
 * 16 kHz mono WAV audio chunk-by-chunk with O(1) memory in audio length.
 *
 * Build on macOS (uses Apple Accelerate AMX BLAS):
 *   cc -O3 -march=native -DUSE_ACCELERATE -DACCELERATE_NEW_LAPACK \
 *      diarize.c -framework Accelerate -lm -o diarize
 *
 * Portable pure-C build (no external libraries):
 *   cc -O3 -march=native diarize.c -lm -o diarize
 */

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#endif
#ifdef USE_METAL
#include "metal.h"
#endif

/* ---- Model hyperparameters (nvidia/Nemotron-3-Diarization) ---- */

#define SAMPLE_RATE        16000
#define N_FFT              512
#define N_FREQ_BINS        (N_FFT / 2 + 1)
#define WIN_LENGTH         400
#define HOP_LENGTH         160
#define NUM_MELS           128
#define PREEMPHASIS        0.97f
#define LOG_ZERO_GUARD     (1.0f / 16777216.0f) /* 2^-24 */

#define SUBSAMPLING        8
#define D_MODEL            512
#define N_HEADS            8
#define HEAD_DIM           (D_MODEL / N_HEADS)
#define D_FF               2048
#define N_LAYERS           31
#define ROPE_THETA         10000.0
#define LN_EPS             1e-5f

#define HEAD_DIM_PROJ      192
#define NUM_SPEAKERS       8

/* Offline chunking & Arrival-Order Speaker Cache (AOSC) */
#define CHUNK_LENGTH       340
#define CHUNK_RIGHT_CTX    40
#define OFFLINE_FIFO_LEN   40
#define OFFLINE_UPD_PERIOD 300
#define SPK_CACHE_LEN      264
#define SILENCE_PER_SPK    1
#define PRED_THRESHOLD     0.25f
#define LATEST_BOOST       0.05f
#define MIN_POS_SCORES     16   /* floor((264/8 - 1) * 0.5)  */
#define NUM_STRONG_BOOST   24   /* floor((264/8 - 1) * 0.75) */
#define NUM_WEAK_BOOST     48   /* floor((264/8 - 1) * 1.5)  */
#define MAX_SEQ_LEN        (SPK_CACHE_LEN + OFFLINE_FIFO_LEN + CHUNK_LENGTH + CHUNK_RIGHT_CTX)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "out of memory (%zu bytes)\n", n);
        exit(1);
    }
    return p;
}

static void *xcalloc(size_t count, size_t size) {
    void *p = calloc(count ? count : 1, size ? size : 1);
    if (!p) {
        fprintf(stderr, "out of memory (%zu x %zu bytes)\n", count, size);
        exit(1);
    }
    return p;
}

/* ---- Safetensors mmap loader ---- */

typedef struct {
    char *name;
    size_t start;
    size_t end;
} st_entry_t;

typedef struct {
    void *map;
    size_t map_size;
    const uint8_t *data;
    size_t data_size;
    st_entry_t *entries;
    size_t num_entries;
} safetensors_t;

static void skip_ws(const char **p, const char *end) {
    while (*p < end && (**p == ' ' || **p == '\t' || **p == '\n' || **p == '\r')) (*p)++;
}

static char *parse_json_string(const char **p, const char *end) {
    skip_ws(p, end);
    if (*p >= end || **p != '"') return NULL;
    (*p)++;
    const char *s = *p;
    while (*p < end && **p != '"') {
        if (**p == '\\' && *p + 1 < end) (*p)++;
        (*p)++;
    }
    if (*p >= end) return NULL;
    size_t len = (size_t)(*p - s);
    char *out = xmalloc(len + 1);
    memcpy(out, s, len);
    out[len] = '\0';
    (*p)++;
    return out;
}

static uint64_t parse_json_u64(const char **p, const char *end) {
    skip_ws(p, end);
    uint64_t v = 0;
    while (*p < end && isdigit((unsigned char)**p)) {
        v = v * 10 + (uint64_t)(**p - '0');
        (*p)++;
    }
    return v;
}

static void skip_json_value(const char **p, const char *end) {
    skip_ws(p, end);
    if (*p >= end) return;
    if (**p == '"') {
        char *s = parse_json_string(p, end);
        free(s);
    } else if (**p == '{' || **p == '[') {
        char open = **p, close = (open == '{') ? '}' : ']';
        int depth = 0;
        while (*p < end) {
            if (**p == '"') {
                char *s = parse_json_string(p, end);
                free(s);
                continue;
            }
            if (**p == open) depth++;
            else if (**p == close) {
                depth--;
                (*p)++;
                if (depth == 0) return;
                continue;
            }
            (*p)++;
        }
    } else {
        while (*p < end && **p != ',' && **p != '}' && **p != ']') (*p)++;
    }
}

static int st_entry_cmp(const void *a, const void *b) {
    return strcmp(((const st_entry_t *)a)->name, ((const st_entry_t *)b)->name);
}

static int safetensors_open(safetensors_t *st, const char *path) {
    memset(st, 0, sizeof(*st));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno));
        return -1;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 8) {
        close(fd);
        return -1;
    }
    st->map_size = (size_t)sb.st_size;
    st->map = mmap(NULL, st->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (st->map == MAP_FAILED) {
        fprintf(stderr, "mmap failed for %s: %s\n", path, strerror(errno));
        return -1;
    }

    uint64_t header_len = 0;
    memcpy(&header_len, st->map, 8);
    if (8 + header_len > st->map_size) {
        fprintf(stderr, "invalid safetensors header length\n");
        return -1;
    }
    st->data = (const uint8_t *)st->map + 8 + header_len;
    st->data_size = st->map_size - 8 - (size_t)header_len;

    const char *p = (const char *)st->map + 8;
    const char *end = p + header_len;
    size_t cap = 512;
    st->entries = xmalloc(cap * sizeof(st_entry_t));

    skip_ws(&p, end);
    if (p >= end || *p != '{') return -1;
    p++;
    while (p < end) {
        skip_ws(&p, end);
        if (p >= end || *p == '}') break;
        char *key = parse_json_string(&p, end);
        if (!key) break;
        skip_ws(&p, end);
        if (p < end && *p == ':') p++;
        skip_ws(&p, end);

        if (strcmp(key, "__metadata__") == 0) {
            free(key);
            skip_json_value(&p, end);
        } else if (p < end && *p == '{') {
            p++;
            size_t off0 = 0, off1 = 0;
            while (p < end) {
                skip_ws(&p, end);
                if (p >= end || *p == '}') {
                    if (p < end) p++;
                    break;
                }
                char *field = parse_json_string(&p, end);
                if (!field) break;
                skip_ws(&p, end);
                if (p < end && *p == ':') p++;
                if (strcmp(field, "data_offsets") == 0) {
                    skip_ws(&p, end);
                    if (p < end && *p == '[') p++;
                    off0 = (size_t)parse_json_u64(&p, end);
                    skip_ws(&p, end);
                    if (p < end && *p == ',') p++;
                    off1 = (size_t)parse_json_u64(&p, end);
                    skip_ws(&p, end);
                    if (p < end && *p == ']') p++;
                } else {
                    skip_json_value(&p, end);
                }
                free(field);
                skip_ws(&p, end);
                if (p < end && *p == ',') p++;
            }
            if (st->num_entries == cap) {
                cap *= 2;
                st->entries = realloc(st->entries, cap * sizeof(st_entry_t));
            }
            st->entries[st->num_entries++] = (st_entry_t){ key, off0, off1 };
        } else {
            free(key);
            skip_json_value(&p, end);
        }
        skip_ws(&p, end);
        if (p < end && *p == ',') p++;
    }
    qsort(st->entries, st->num_entries, sizeof(st_entry_t), st_entry_cmp);
    return 0;
}

static const float *safetensors_get_f32(const safetensors_t *st, const char *name, size_t expected_elems) {
    st_entry_t key = { (char *)name, 0, 0 };
    st_entry_t *e = bsearch(&key, st->entries, st->num_entries, sizeof(st_entry_t), st_entry_cmp);
    if (!e) {
        fprintf(stderr, "missing tensor: %s\n", name);
        exit(1);
    }
    size_t bytes = e->end - e->start;
    if (bytes != expected_elems * sizeof(float) || e->end > st->data_size) {
        fprintf(stderr, "tensor %s size mismatch: got %zu bytes, expected %zu\n",
                name, bytes, expected_elems * sizeof(float));
        exit(1);
    }
    return (const float *)(st->data + e->start);
}

static void safetensors_close(safetensors_t *st) {
    for (size_t i = 0; i < st->num_entries; i++) free(st->entries[i].name);
    free(st->entries);
    if (st->map && st->map != MAP_FAILED) munmap(st->map, st->map_size);
}

/* ---- WAV mmap reader (16 kHz mono PCM16 or F32) ---- */

typedef struct {
    void *map;
    size_t map_size;
    const uint8_t *samples;
    size_t num_samples;
    uint16_t audio_format; /* 1 = PCM16, 3 = IEEE float32 */
    uint16_t bits_per_sample;
} wav_t;

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int wav_open(wav_t *w, const char *path) {
    memset(w, 0, sizeof(*w));
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "cannot open WAV %s: %s\n", path, strerror(errno));
        return -1;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 44) {
        close(fd);
        return -1;
    }
    w->map_size = (size_t)sb.st_size;
    w->map = mmap(NULL, w->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (w->map == MAP_FAILED) return -1;

    const uint8_t *b = (const uint8_t *)w->map;
    if (memcmp(b, "RIFF", 4) != 0 || memcmp(b + 8, "WAVE", 4) != 0) {
        fprintf(stderr, "not a RIFF WAVE file: %s\n", path);
        return -1;
    }

    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    size_t pos = 12;
    while (pos + 8 <= w->map_size) {
        uint32_t csize = read_u32_le(b + pos + 4);
        const uint8_t *cdata = b + pos + 8;
        if (pos + 8 + csize > w->map_size) csize = (uint32_t)(w->map_size - pos - 8);
        if (memcmp(b + pos, "fmt ", 4) == 0 && csize >= 16) {
            w->audio_format = read_u16_le(cdata + 0);
            channels = read_u16_le(cdata + 2);
            sample_rate = read_u32_le(cdata + 4);
            w->bits_per_sample = read_u16_le(cdata + 14);
        } else if (memcmp(b + pos, "data", 4) == 0) {
            w->samples = cdata;
            size_t bps = w->bits_per_sample / 8;
            if (bps > 0) w->num_samples = csize / bps;
        }
        pos += 8 + csize + (csize & 1);
    }

    if (sample_rate != SAMPLE_RATE || channels != 1 ||
        !((w->audio_format == 1 && w->bits_per_sample == 16) ||
          (w->audio_format == 3 && w->bits_per_sample == 32)) ||
        !w->samples) {
        fprintf(stderr, "expected 16 kHz mono PCM16/F32 WAV (got fmt=%u ch=%u sr=%u bits=%u)\n",
                w->audio_format, channels, sample_rate, w->bits_per_sample);
        return -1;
    }
    return 0;
}

static inline float wav_sample(const wav_t *w, size_t i) {
    if (w->audio_format == 1) {
        int16_t s;
        memcpy(&s, w->samples + i * 2, 2);
        return (float)s * (1.0f / 32768.0f);
    }
    float f;
    memcpy(&f, w->samples + i * 4, 4);
    return f;
}

static inline float wav_preemph(const wav_t *w, int64_t i, size_t n_samples) {
    if (i < 0 || (size_t)i >= n_samples) return 0.0f;
    float cur = wav_sample(w, (size_t)i);
    if (i == 0) return cur;
    return cur - PREEMPHASIS * wav_sample(w, (size_t)(i - 1));
}

static void wav_close(wav_t *w) {
    if (w->map && w->map != MAP_FAILED) munmap(w->map, w->map_size);
}

/* ---- Mel frontend (Slaney filterbank + 512-pt radix-2 FFT) ---- */

typedef struct {
    float window[N_FFT];
    float mel_fb[NUM_MELS][N_FREQ_BINS];
    float tw_re[N_FFT / 2];
    float tw_im[N_FFT / 2];
    uint16_t bitrev[N_FFT];
} mel_ctx_t;

static double hz_to_mel_slaney(double f) {
    if (f < 1000.0) return 3.0 * f / 200.0;
    return 15.0 + log(f / 1000.0) * (27.0 / log(6.4));
}

static double mel_to_hz_slaney(double m) {
    if (m < 15.0) return 200.0 * m / 3.0;
    return 1000.0 * exp((m - 15.0) * (log(6.4) / 27.0));
}

static void mel_init(mel_ctx_t *mc) {
    memset(mc, 0, sizeof(*mc));
    int pad_left = (N_FFT - WIN_LENGTH) / 2; /* 56 */
    for (int n = 0; n < WIN_LENGTH; n++) {
        /* torch.hann_window(400, periodic=False) */
        mc->window[pad_left + n] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)n / (double)(WIN_LENGTH - 1))));
    }

    /* Slaney triangular mel filterbank matching transformers.audio_utils.mel_filter_bank */
    double mel_min = hz_to_mel_slaney(0.0);
    double mel_max = hz_to_mel_slaney((double)SAMPLE_RATE * 0.5);
    double filter_freqs[NUM_MELS + 2];
    for (int i = 0; i < NUM_MELS + 2; i++) {
        double m = mel_min + (mel_max - mel_min) * (double)i / (double)(NUM_MELS + 1);
        filter_freqs[i] = mel_to_hz_slaney(m);
    }
    double fft_freqs[N_FREQ_BINS];
    for (int b = 0; b < N_FREQ_BINS; b++) {
        fft_freqs[b] = ((double)SAMPLE_RATE * 0.5) * (double)b / (double)(N_FREQ_BINS - 1);
    }
    for (int m = 0; m < NUM_MELS; m++) {
        double f_left = filter_freqs[m];
        double f_center = filter_freqs[m + 1];
        double f_right = filter_freqs[m + 2];
        double enorm = 2.0 / (f_right - f_left);
        for (int b = 0; b < N_FREQ_BINS; b++) {
            double down = (fft_freqs[b] - f_left) / (f_center - f_left);
            double up = (f_right - fft_freqs[b]) / (f_right - f_center);
            double val = fmin(down, up);
            if (val < 0.0) val = 0.0;
            /* cast triangular filter to float32 before slaney enorm, matching transformers */
            float tf = (float)val;
            mc->mel_fb[m][b] = (float)((double)tf * enorm);
        }
    }

    /* 512-pt FFT bit reversal & twiddle factors */
    for (int i = 0; i < N_FFT; i++) {
        int r = 0, x = i;
        for (int k = 0; k < 9; k++) {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        mc->bitrev[i] = (uint16_t)r;
    }
    for (int i = 0; i < N_FFT / 2; i++) {
        double a = -2.0 * M_PI * (double)i / (double)N_FFT;
        mc->tw_re[i] = (float)cos(a);
        mc->tw_im[i] = (float)sin(a);
    }
}

static void fft_512(const mel_ctx_t *mc, const float *in, float *re, float *im) {
    for (int i = 0; i < N_FFT; i++) {
        re[mc->bitrev[i]] = in[i];
        im[mc->bitrev[i]] = 0.0f;
    }
    for (int len = 2; len <= N_FFT; len <<= 1) {
        int half = len >> 1;
        int step = N_FFT / len;
        for (int i = 0; i < N_FFT; i += len) {
            for (int j = 0; j < half; j++) {
                float wr = mc->tw_re[j * step];
                float wi = mc->tw_im[j * step];
                int u = i + j;
                int v = u + half;
                float tr = wr * re[v] - wi * im[v];
                float ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }
}

/* Compute mel frame t (0 <= t < valid_mel_frames); frames >= valid_mel_frames are zeroed. */
static void compute_mel_frame(const mel_ctx_t *mc, const wav_t *wav, size_t n_samples,
                              size_t valid_mel_frames, size_t t, float *out_mel) {
    if (t >= valid_mel_frames) {
        memset(out_mel, 0, NUM_MELS * sizeof(float));
        return;
    }
    float buf[N_FFT], re[N_FFT], im[N_FFT], power[N_FREQ_BINS];
    int64_t start = (int64_t)t * HOP_LENGTH - (N_FFT / 2);
    for (int k = 0; k < N_FFT; k++) {
        buf[k] = wav_preemph(wav, start + k, n_samples) * mc->window[k];
    }
    fft_512(mc, buf, re, im);
    for (int b = 0; b < N_FREQ_BINS; b++) {
        power[b] = re[b] * re[b] + im[b] * im[b];
    }
    for (int m = 0; m < NUM_MELS; m++) {
        const float *fb = mc->mel_fb[m];
        float sum = 0.0f;
        for (int b = 0; b < N_FREQ_BINS; b++) sum += fb[b] * power[b];
        out_mel[m] = logf(sum + LOG_ZERO_GUARD);
    }
}

/* ---- Linear algebra primitives ---- */

static void gemm_nt(int M, int N, int K, const float *A, const float *B, float *C, float beta) {
#ifdef USE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                M, N, K, 1.0f, A, K, B, K, beta, C, N);
#else
    for (int m = 0; m < M; m++) {
        const float *a = A + (size_t)m * K;
        float *c = C + (size_t)m * N;
        for (int n = 0; n < N; n++) {
            const float *b = B + (size_t)n * K;
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += a[k] * b[k];
            c[n] = (beta == 0.0f) ? s : (beta * c[n] + s);
        }
    }
#endif
}

#ifndef USE_METAL
static void gemm_nn(int M, int N, int K, const float *A, const float *B, float *C) {
#ifdef USE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                M, N, K, 1.0f, A, K, B, N, 0.0f, C, N);
#else
    for (int m = 0; m < M; m++) {
        const float *a = A + (size_t)m * K;
        float *c = C + (size_t)m * N;
        memset(c, 0, (size_t)N * sizeof(float));
        for (int k = 0; k < K; k++) {
            float av = a[k];
            const float *b = B + (size_t)k * N;
            for (int n = 0; n < N; n++) c[n] += av * b[n];
        }
    }
#endif
}
#endif /* !USE_METAL */

static void linear_forward(int S, int in_d, int out_d,
                           const float *X, const float *W, const float *bias, float *Y) {
    gemm_nt(S, out_d, in_d, X, W, Y, 0.0f);
    if (bias) {
        for (int i = 0; i < S; i++) {
            float *row = Y + (size_t)i * out_d;
            for (int j = 0; j < out_d; j++) row[j] += bias[j];
        }
    }
}

#ifndef USE_METAL
static void layer_norm(int S, int D, const float *X, const float *gamma, const float *beta, float *Y) {
    for (int i = 0; i < S; i++) {
        const float *x = X + (size_t)i * D;
        float *y = Y + (size_t)i * D;
        double mean = 0.0;
        for (int j = 0; j < D; j++) mean += (double)x[j];
        mean /= (double)D;
        double var = 0.0;
        for (int j = 0; j < D; j++) {
            double d = (double)x[j] - mean;
            var += d * d;
        }
        float inv = (float)(1.0 / sqrt(var / (double)D + (double)LN_EPS));
        float mf = (float)mean;
        for (int j = 0; j < D; j++) {
            y[j] = (x[j] - mf) * inv * gamma[j] + beta[j];
        }
    }
}

static void gelu_inplace(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865475244f;
#ifdef USE_ACCELERATE
    /* Exact GELU via Abramowitz-Stegun 7.1.26 erf (max err 1.5e-7) + vForce vvexpf */
    const float p  = 0.3275911f;
    const float a1 = 0.254829592f, a2 = -0.284496736f, a3 = 1.421413741f;
    const float a4 = -1.453152027f, a5 = 1.061405429f;
    float tmp[4096];
    for (size_t off = 0; off < n; off += 4096) {
        int cnt = (int)((n - off < 4096) ? (n - off) : 4096);
        float *xb = x + off;
        for (int i = 0; i < cnt; i++) {
            float z = fabsf(xb[i]) * inv_sqrt2;
            tmp[i] = -z * z;
        }
        vvexpf(tmp, tmp, &cnt);
        for (int i = 0; i < cnt; i++) {
            float v = xb[i];
            float z = fabsf(v) * inv_sqrt2;
            float t = 1.0f / (1.0f + p * z);
            float poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
            float erf_abs = 1.0f - poly * tmp[i];
            float erf_v = (v < 0.0f) ? -erf_abs : erf_abs;
            xb[i] = 0.5f * v * (1.0f + erf_v);
        }
    }
#else
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
#endif
}

static void relu_inplace(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (x[i] < 0.0f) x[i] = 0.0f;
    }
}
#endif /* !USE_METAL */

static inline float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* ---- Model weights & workspace ---- */

typedef struct {
    const float *ln1_w, *ln1_b;
    const float *q_w, *k_w, *v_w;
    const float *o_w, *o_b;
    const float *ln2_w, *ln2_b;
    const float *fc1_w, *fc1_b;
    const float *fc2_w, *fc2_b;
} layer_w_t;

typedef struct {
    safetensors_t st;
    const float *embed_w; /* (512, 1024) */
    const float *in_ln_w, *in_ln_b;
    layer_w_t layers[N_LAYERS];
    const float *out_ln_w, *out_ln_b;
    const float *proj_w, *proj_b;             /* (192, 512) */
    float *up_conv_w[3];                      /* 3 x (1536, 192) reordered from (1536, 192, 3) */
    const float *up_conv_b;                   /* (1536,) */
    const float *cls_dense_w, *cls_dense_b;   /* (192, 192) */
    const float *cls_out_w, *cls_out_b;       /* (8, 192) */
    const float *silence_embeds;              /* (512,) */

    /* Precomputed RoPE tables for positions 0..MAX_SEQ_LEN-1 */
    float rope_cos[MAX_SEQ_LEN][HEAD_DIM / 2];
    float rope_sin[MAX_SEQ_LEN][HEAD_DIM / 2];

    /* Reusable chunk workspace (allocated only for CPU backend) */
    float *h;        /* (MAX_SEQ_LEN, D_MODEL) */
    float *norm;     /* (MAX_SEQ_LEN, D_MODEL) */
    float *qkv;      /* 3 * (MAX_SEQ_LEN, D_MODEL) */
    float *qh, *kh, *vh; /* (N_HEADS, MAX_SEQ_LEN, HEAD_DIM) */
    float *scores;   /* (N_HEADS, MAX_SEQ_LEN, MAX_SEQ_LEN) */
    float *attn_out; /* (MAX_SEQ_LEN, D_MODEL) */
    float *ffn;      /* (MAX_SEQ_LEN, D_FF) */
    float *head192;  /* (MAX_SEQ_LEN, HEAD_DIM_PROJ) */
    float *up;       /* (MAX_SEQ_LEN * SUBSAMPLING, HEAD_DIM_PROJ) */
    float *cls_h;    /* (MAX_SEQ_LEN * SUBSAMPLING, HEAD_DIM_PROJ) */
    float *logits;   /* (MAX_SEQ_LEN * SUBSAMPLING, NUM_SPEAKERS) */
#ifdef USE_METAL
    metal_ctx_t *gpu;
    float *embed_w_copy;        /* 2 MB copy so safetensors mmap can be unmapped */
    float silence_copy[D_MODEL];
#endif
} model_t;

static int model_load(model_t *m, const char *safetensors_path) {
    memset(m, 0, sizeof(*m));
    if (safetensors_open(&m->st, safetensors_path) != 0) return -1;

    m->embed_w = safetensors_get_f32(&m->st, "model.audio_tower.embedder.projection.weight", D_MODEL * SUBSAMPLING * NUM_MELS);
    m->in_ln_w = safetensors_get_f32(&m->st, "model.audio_tower.input_layer_norm.weight", D_MODEL);
    m->in_ln_b = safetensors_get_f32(&m->st, "model.audio_tower.input_layer_norm.bias", D_MODEL);
    m->out_ln_w = safetensors_get_f32(&m->st, "model.audio_tower.layer_norm.weight", D_MODEL);
    m->out_ln_b = safetensors_get_f32(&m->st, "model.audio_tower.layer_norm.bias", D_MODEL);

    char name[128];
    for (int l = 0; l < N_LAYERS; l++) {
        layer_w_t *lw = &m->layers[l];
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.layer_norm1.weight", l);
        lw->ln1_w = safetensors_get_f32(&m->st, name, D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.layer_norm1.bias", l);
        lw->ln1_b = safetensors_get_f32(&m->st, name, D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.self_attn.q_proj.weight", l);
        lw->q_w = safetensors_get_f32(&m->st, name, D_MODEL * D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.self_attn.k_proj.weight", l);
        lw->k_w = safetensors_get_f32(&m->st, name, D_MODEL * D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.self_attn.v_proj.weight", l);
        lw->v_w = safetensors_get_f32(&m->st, name, D_MODEL * D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.self_attn.o_proj.weight", l);
        lw->o_w = safetensors_get_f32(&m->st, name, D_MODEL * D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.self_attn.o_proj.bias", l);
        lw->o_b = safetensors_get_f32(&m->st, name, D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.layer_norm2.weight", l);
        lw->ln2_w = safetensors_get_f32(&m->st, name, D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.layer_norm2.bias", l);
        lw->ln2_b = safetensors_get_f32(&m->st, name, D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.mlp.fc1.weight", l);
        lw->fc1_w = safetensors_get_f32(&m->st, name, D_FF * D_MODEL);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.mlp.fc1.bias", l);
        lw->fc1_b = safetensors_get_f32(&m->st, name, D_FF);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.mlp.fc2.weight", l);
        lw->fc2_w = safetensors_get_f32(&m->st, name, D_MODEL * D_FF);
        snprintf(name, sizeof(name), "model.audio_tower.layers.%d.mlp.fc2.bias", l);
        lw->fc2_b = safetensors_get_f32(&m->st, name, D_MODEL);
    }

    m->proj_w = safetensors_get_f32(&m->st, "model.proj.weight", HEAD_DIM_PROJ * D_MODEL);
    m->proj_b = safetensors_get_f32(&m->st, "model.proj.bias", HEAD_DIM_PROJ);

    int up_out = HEAD_DIM_PROJ * SUBSAMPLING; /* 1536 */
    const float *conv_w = safetensors_get_f32(&m->st, "model.upsampler.conv.weight", (size_t)up_out * HEAD_DIM_PROJ * 3);
    for (int k = 0; k < 3; k++) {
        m->up_conv_w[k] = xmalloc((size_t)up_out * HEAD_DIM_PROJ * sizeof(float));
        for (int o = 0; o < up_out; o++) {
            for (int i = 0; i < HEAD_DIM_PROJ; i++) {
                m->up_conv_w[k][(size_t)o * HEAD_DIM_PROJ + i] = conv_w[((size_t)o * HEAD_DIM_PROJ + i) * 3 + k];
            }
        }
    }
    m->up_conv_b = safetensors_get_f32(&m->st, "model.upsampler.conv.bias", (size_t)up_out);

    m->cls_dense_w = safetensors_get_f32(&m->st, "classifier.dense.weight", HEAD_DIM_PROJ * HEAD_DIM_PROJ);
    m->cls_dense_b = safetensors_get_f32(&m->st, "classifier.dense.bias", HEAD_DIM_PROJ);
    m->cls_out_w = safetensors_get_f32(&m->st, "classifier.out_proj.weight", NUM_SPEAKERS * HEAD_DIM_PROJ);
    m->cls_out_b = safetensors_get_f32(&m->st, "classifier.out_proj.bias", NUM_SPEAKERS);
    m->silence_embeds = safetensors_get_f32(&m->st, "silence_embeds", D_MODEL);

#ifdef USE_METAL
    metal_weights_t mw;
    mw.in_ln_w = m->in_ln_w;
    mw.in_ln_b = m->in_ln_b;
    for (int l = 0; l < N_LAYERS; l++) {
        mw.layers[l].ln1_w = m->layers[l].ln1_w;
        mw.layers[l].ln1_b = m->layers[l].ln1_b;
        mw.layers[l].q_w   = m->layers[l].q_w;
        mw.layers[l].k_w   = m->layers[l].k_w;
        mw.layers[l].v_w   = m->layers[l].v_w;
        mw.layers[l].o_w   = m->layers[l].o_w;
        mw.layers[l].o_b   = m->layers[l].o_b;
        mw.layers[l].ln2_w = m->layers[l].ln2_w;
        mw.layers[l].ln2_b = m->layers[l].ln2_b;
        mw.layers[l].fc1_w = m->layers[l].fc1_w;
        mw.layers[l].fc1_b = m->layers[l].fc1_b;
        mw.layers[l].fc2_w = m->layers[l].fc2_w;
        mw.layers[l].fc2_b = m->layers[l].fc2_b;
    }
    mw.out_ln_w = m->out_ln_w;
    mw.out_ln_b = m->out_ln_b;
    mw.proj_w   = m->proj_w;
    mw.proj_b   = m->proj_b;
    for (int k = 0; k < 3; k++) mw.up_conv_w[k] = m->up_conv_w[k];
    mw.up_conv_b   = m->up_conv_b;
    mw.cls_dense_w = m->cls_dense_w;
    mw.cls_dense_b = m->cls_dense_b;
    mw.cls_out_w   = m->cls_out_w;
    mw.cls_out_b   = m->cls_out_b;

    m->gpu = metal_init(&mw);
    if (!m->gpu) return -1;

    /* Copy the small CPU-side tensors and release the 379 MB safetensors mmap + temp conv buffers */
    size_t embed_n = (size_t)D_MODEL * SUBSAMPLING * NUM_MELS;
    m->embed_w_copy = xmalloc(embed_n * sizeof(float));
    memcpy(m->embed_w_copy, m->embed_w, embed_n * sizeof(float));
    m->embed_w = m->embed_w_copy;
    memcpy(m->silence_copy, m->silence_embeds, D_MODEL * sizeof(float));
    m->silence_embeds = m->silence_copy;
    for (int k = 0; k < 3; k++) { free(m->up_conv_w[k]); m->up_conv_w[k] = NULL; }
    safetensors_close(&m->st);
    memset(&m->st, 0, sizeof(m->st));
#else
    /* Precompute RoPE sin/cos */
    double inv_freq[HEAD_DIM / 2];
    for (int j = 0; j < HEAD_DIM / 2; j++) {
        inv_freq[j] = 1.0 / pow(ROPE_THETA, (double)(2 * j) / (double)HEAD_DIM);
    }
    for (int p = 0; p < MAX_SEQ_LEN; p++) {
        for (int j = 0; j < HEAD_DIM / 2; j++) {
            double ang = (double)p * inv_freq[j];
            m->rope_cos[p][j] = (float)cos(ang);
            m->rope_sin[p][j] = (float)sin(ang);
        }
    }

    /* Allocate reusable workspace (~30 MB total) */
    m->h        = xmalloc((size_t)MAX_SEQ_LEN * D_MODEL * sizeof(float));
    m->norm     = xmalloc((size_t)MAX_SEQ_LEN * D_MODEL * sizeof(float));
    m->qkv      = xmalloc((size_t)3 * MAX_SEQ_LEN * D_MODEL * sizeof(float));
    m->qh       = xmalloc((size_t)N_HEADS * MAX_SEQ_LEN * HEAD_DIM * sizeof(float));
    m->kh       = xmalloc((size_t)N_HEADS * MAX_SEQ_LEN * HEAD_DIM * sizeof(float));
    m->vh       = xmalloc((size_t)N_HEADS * MAX_SEQ_LEN * HEAD_DIM * sizeof(float));
    m->scores   = xmalloc((size_t)N_HEADS * MAX_SEQ_LEN * MAX_SEQ_LEN * sizeof(float));
    m->attn_out = xmalloc((size_t)MAX_SEQ_LEN * D_MODEL * sizeof(float));
    m->ffn      = xmalloc((size_t)MAX_SEQ_LEN * D_FF * sizeof(float));
    m->head192  = xmalloc((size_t)MAX_SEQ_LEN * HEAD_DIM_PROJ * sizeof(float));
    m->up       = xmalloc((size_t)MAX_SEQ_LEN * SUBSAMPLING * HEAD_DIM_PROJ * sizeof(float));
    m->cls_h    = xmalloc((size_t)MAX_SEQ_LEN * SUBSAMPLING * HEAD_DIM_PROJ * sizeof(float));
    m->logits   = xmalloc((size_t)MAX_SEQ_LEN * SUBSAMPLING * NUM_SPEAKERS * sizeof(float));
#endif
    return 0;
}

static void model_free(model_t *m) {
#ifdef USE_METAL
    metal_free(m->gpu);
    free(m->embed_w_copy);
#endif
    for (int k = 0; k < 3; k++) free(m->up_conv_w[k]);
    free(m->h);
    free(m->norm);
    free(m->qkv);
    free(m->qh);
    free(m->kh);
    free(m->vh);
    free(m->scores);
    free(m->attn_out);
    free(m->ffn);
    free(m->head192);
    free(m->up);
    free(m->cls_h);
    free(m->logits);
    safetensors_close(&m->st);
}

static double g_t_mel = 0, g_t_gemm = 0;
#ifndef USE_METAL
static double g_t_softmax = 0, g_t_gelu = 0, g_t_other = 0;
#endif

#ifndef USE_METAL
/* Forward pass for one chunk: inputs_embeds (S, 512) -> m->logits (S*8, 8) */
static void model_forward_chunk(model_t *m, const float *inputs_embeds, const uint8_t *mask, int S) {
    double t0 = now_sec(), t1;
    layer_norm(S, D_MODEL, inputs_embeds, m->in_ln_w, m->in_ln_b, m->h);
    g_t_other += now_sec() - t0;

    float *q_flat = m->qkv;
    float *k_flat = m->qkv + (size_t)S * D_MODEL;
    float *v_flat = m->qkv + (size_t)2 * S * D_MODEL;
    const float scale = 1.0f / sqrtf((float)HEAD_DIM);

    for (int l = 0; l < N_LAYERS; l++) {
        const layer_w_t *lw = &m->layers[l];

        /* Pre-LN + Self-Attention */
        t0 = now_sec();
        layer_norm(S, D_MODEL, m->h, lw->ln1_w, lw->ln1_b, m->norm);
        t1 = now_sec(); g_t_other += t1 - t0; t0 = t1;
        linear_forward(S, D_MODEL, D_MODEL, m->norm, lw->q_w, NULL, q_flat);
        linear_forward(S, D_MODEL, D_MODEL, m->norm, lw->k_w, NULL, k_flat);
        linear_forward(S, D_MODEL, D_MODEL, m->norm, lw->v_w, NULL, v_flat);
        t1 = now_sec(); g_t_gemm += t1 - t0; t0 = t1;

        /* Transpose (S, H, D) -> (H, S, D) and apply split-half RoPE to Q and K */
        for (int p = 0; p < S; p++) {
            const float *rc = m->rope_cos[p];
            const float *rs = m->rope_sin[p];
            for (int h = 0; h < N_HEADS; h++) {
                const float *qp = q_flat + (size_t)p * D_MODEL + h * HEAD_DIM;
                const float *kp = k_flat + (size_t)p * D_MODEL + h * HEAD_DIM;
                const float *vp = v_flat + (size_t)p * D_MODEL + h * HEAD_DIM;
                float *qo = m->qh + ((size_t)h * S + p) * HEAD_DIM;
                float *ko = m->kh + ((size_t)h * S + p) * HEAD_DIM;
                float *vo = m->vh + ((size_t)h * S + p) * HEAD_DIM;
                for (int j = 0; j < HEAD_DIM / 2; j++) {
                    float c = rc[j], s = rs[j];
                    float q0 = qp[j], q1 = qp[j + HEAD_DIM / 2];
                    qo[j]                = q0 * c - q1 * s;
                    qo[j + HEAD_DIM / 2] = q1 * c + q0 * s;
                    float k0 = kp[j], k1 = kp[j + HEAD_DIM / 2];
                    ko[j]                = k0 * c - k1 * s;
                    ko[j + HEAD_DIM / 2] = k1 * c + k0 * s;
                }
                memcpy(vo, vp, HEAD_DIM * sizeof(float));
            }
        }
        t1 = now_sec(); g_t_other += t1 - t0;

        /* Bidirectional multi-head attention */
        bool has_mask = false;
        if (mask) {
            for (int j = 0; j < S; j++) {
                if (!mask[j]) { has_mask = true; break; }
            }
        }
#ifdef USE_ACCELERATE
        t0 = now_sec();
        dispatch_apply((size_t)N_HEADS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t h_idx) {
            int h = (int)h_idx;
            const float *Q = m->qh + (size_t)h * S * HEAD_DIM;
            const float *K = m->kh + (size_t)h * S * HEAD_DIM;
            const float *V = m->vh + (size_t)h * S * HEAD_DIM;
            float *sc = m->scores + (size_t)h * S * S;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        S, S, HEAD_DIM, scale, Q, HEAD_DIM, K, HEAD_DIM, 0.0f, sc, S);

            for (int i = 0; i < S; i++) {
                float *row = sc + (size_t)i * S;
                if (has_mask) {
                    for (int j = 0; j < S; j++) {
                        if (!mask[j]) row[j] = -1e30f;
                    }
                }
                float mx = -INFINITY;
                vDSP_maxv(row, 1, &mx, (vDSP_Length)S);
                float neg_mx = -mx;
                vDSP_vsadd(row, 1, &neg_mx, row, 1, (vDSP_Length)S);
                int s_len = S;
                vvexpf(row, row, &s_len);
                float sum = 0.0f;
                vDSP_sve(row, 1, &sum, (vDSP_Length)S);
                float inv = 1.0f / sum;
                vDSP_vsmul(row, 1, &inv, row, 1, (vDSP_Length)S);
            }

            float *ctx = m->qh + (size_t)h * S * HEAD_DIM;
            gemm_nn(S, HEAD_DIM, S, sc, V, ctx);
        });
        g_t_softmax += now_sec() - t0;
#else
        for (int h = 0; h < N_HEADS; h++) {
            const float *Q = m->qh + (size_t)h * S * HEAD_DIM;
            const float *K = m->kh + (size_t)h * S * HEAD_DIM;
            const float *V = m->vh + (size_t)h * S * HEAD_DIM;
            float *sc = m->scores;
            t0 = now_sec();
            gemm_nt(S, S, HEAD_DIM, Q, K, sc, 0.0f);
            t1 = now_sec(); g_t_gemm += t1 - t0; t0 = t1;

            for (int i = 0; i < S; i++) {
                float *row = sc + (size_t)i * S;
                float mx = -INFINITY;
                for (int j = 0; j < S; j++) {
                    float v = (has_mask && !mask[j]) ? -1e30f : row[j] * scale;
                    row[j] = v;
                    if (v > mx) mx = v;
                }
                float sum = 0.0f;
                for (int j = 0; j < S; j++) {
                    float e = expf(row[j] - mx);
                    row[j] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                for (int j = 0; j < S; j++) row[j] *= inv;
            }
            t1 = now_sec(); g_t_softmax += t1 - t0; t0 = t1;

            float *ctx = m->qh + (size_t)h * S * HEAD_DIM;
            gemm_nn(S, HEAD_DIM, S, sc, V, ctx);
            t1 = now_sec(); g_t_gemm += t1 - t0;
        }
#endif

        /* Transpose (H, S, D) -> (S, D_MODEL) into m->norm, then o_proj + residual */
        t0 = now_sec();
        for (int p = 0; p < S; p++) {
            float *dst = m->norm + (size_t)p * D_MODEL;
            for (int h = 0; h < N_HEADS; h++) {
                memcpy(dst + h * HEAD_DIM, m->qh + ((size_t)h * S + p) * HEAD_DIM, HEAD_DIM * sizeof(float));
            }
        }
        t1 = now_sec(); g_t_other += t1 - t0; t0 = t1;
        linear_forward(S, D_MODEL, D_MODEL, m->norm, lw->o_w, lw->o_b, m->attn_out);
        t1 = now_sec(); g_t_gemm += t1 - t0; t0 = t1;
        for (size_t i = 0; i < (size_t)S * D_MODEL; i++) m->h[i] += m->attn_out[i];

        /* Pre-LN + MLP */
        layer_norm(S, D_MODEL, m->h, lw->ln2_w, lw->ln2_b, m->norm);
        t1 = now_sec(); g_t_other += t1 - t0; t0 = t1;
        linear_forward(S, D_MODEL, D_FF, m->norm, lw->fc1_w, lw->fc1_b, m->ffn);
        t1 = now_sec(); g_t_gemm += t1 - t0; t0 = t1;
        gelu_inplace(m->ffn, (size_t)S * D_FF);
        t1 = now_sec(); g_t_gelu += t1 - t0; t0 = t1;
        linear_forward(S, D_FF, D_MODEL, m->ffn, lw->fc2_w, lw->fc2_b, m->attn_out);
        t1 = now_sec(); g_t_gemm += t1 - t0; t0 = t1;
        for (size_t i = 0; i < (size_t)S * D_MODEL; i++) m->h[i] += m->attn_out[i];
        g_t_other += now_sec() - t0;
    }

    /* Final LN -> proj(512 -> 192) */
    layer_norm(S, D_MODEL, m->h, m->out_ln_w, m->out_ln_b, m->norm);
    linear_forward(S, D_MODEL, HEAD_DIM_PROJ, m->norm, m->proj_w, m->proj_b, m->head192);

    /* Subpixel upsampler: Conv1d(192 -> 1536, k=3, pad=1), zero-copy view as (S*8, 192) */
    int up_out = HEAD_DIM_PROJ * SUBSAMPLING; /* 1536 */
    gemm_nt(S, up_out, HEAD_DIM_PROJ, m->head192, m->up_conv_w[1], m->up, 0.0f);
    if (S > 1) {
        /* k=0 accesses t-1 -> writes to rows 1..S-1 */
        gemm_nt(S - 1, up_out, HEAD_DIM_PROJ, m->head192, m->up_conv_w[0], m->up + up_out, 1.0f);
        /* k=2 accesses t+1 -> writes to rows 0..S-2 */
        gemm_nt(S - 1, up_out, HEAD_DIM_PROJ, m->head192 + HEAD_DIM_PROJ, m->up_conv_w[2], m->up, 1.0f);
    }
    for (int t = 0; t < S; t++) {
        float *row = m->up + (size_t)t * up_out;
        for (int o = 0; o < up_out; o++) row[o] += m->up_conv_b[o];
    }

    /* Classifier: ReLU -> dense(192->192) -> ReLU -> out_proj(192->8) */
    int S_up = S * SUBSAMPLING;
    relu_inplace(m->up, (size_t)S_up * HEAD_DIM_PROJ);
    linear_forward(S_up, HEAD_DIM_PROJ, HEAD_DIM_PROJ, m->up, m->cls_dense_w, m->cls_dense_b, m->cls_h);
    relu_inplace(m->cls_h, (size_t)S_up * HEAD_DIM_PROJ);
    linear_forward(S_up, HEAD_DIM_PROJ, NUM_SPEAKERS, m->cls_h, m->cls_out_w, m->cls_out_b, m->logits);
}
#endif /* !USE_METAL */

/* ---- Arrival-Order Speaker Cache (AOSC) ---- */

typedef struct {
    float embeds[SPK_CACHE_LEN][D_MODEL];
    float probs[SPK_CACHE_LEN][NUM_SPEAKERS];
    float fifo[OFFLINE_FIFO_LEN + CHUNK_LENGTH][D_MODEL];
    int num_cache;
    int num_fifo;
    bool is_compressed;
} spk_cache_t;

typedef struct {
    float score;
    int idx;
} scored_idx_t;

static int cmp_score_desc(const void *a, const void *b) {
    float sa = ((const scored_idx_t *)a)->score;
    float sb = ((const scored_idx_t *)b)->score;
    if (sa < sb) return 1;
    if (sa > sb) return -1;
    return ((const scored_idx_t *)a)->idx - ((const scored_idx_t *)b)->idx;
}

static int cmp_int_asc(const void *a, const void *b) {
    return (*(const int *)a) - (*(const int *)b);
}

static void boost_speaker_scores(float *scores, int N, int k, float boost) {
    scored_idx_t *arr = xmalloc((size_t)N * sizeof(scored_idx_t));
    for (int i = 0; i < N; i++) arr[i] = (scored_idx_t){ scores[i], i };
    qsort(arr, (size_t)N, sizeof(scored_idx_t), cmp_score_desc);
    int lim = (k < N) ? k : N;
    for (int i = 0; i < lim; i++) scores[arr[i].idx] += boost;
    free(arr);
}

static void spk_cache_compress(spk_cache_t *c,
                               const float *cand_embeds, const float *cand_probs, int N,
                               const float *silence_embeds) {
    int num_scored = N + SILENCE_PER_SPK;
    float *scores = xmalloc((size_t)NUM_SPEAKERS * num_scored * sizeof(float));
    const float log05 = logf(0.5f);

    /* _get_frame_scores */
    for (int t = 0; t < N; t++) {
        const float *p = cand_probs + (size_t)t * NUM_SPEAKERS;
        float sum_lc = 0.0f;
        float lc[NUM_SPEAKERS];
        for (int sp = 0; sp < NUM_SPEAKERS; sp++) {
            float comp = 1.0f - p[sp];
            if (comp < PRED_THRESHOLD) comp = PRED_THRESHOLD;
            lc[sp] = logf(comp);
            sum_lc += lc[sp];
        }
        for (int sp = 0; sp < NUM_SPEAKERS; sp++) {
            float val = -INFINITY;
            if (p[sp] > 0.5f) {
                float pr = (p[sp] < PRED_THRESHOLD) ? PRED_THRESHOLD : p[sp];
                val = logf(pr) - lc[sp] + sum_lc - log05;
            }
            scores[(size_t)sp * num_scored + t] = val;
        }
    }

    for (int sp = 0; sp < NUM_SPEAKERS; sp++) {
        float *s = scores + (size_t)sp * num_scored;
        int pos_cnt = 0;
        for (int t = 0; t < N; t++) {
            if (s[t] > 0.0f) pos_cnt++;
        }
        if (pos_cnt >= MIN_POS_SCORES) {
            for (int t = 0; t < N; t++) {
                if (s[t] <= 0.0f) s[t] = -INFINITY;
            }
        }
        /* latest frames score boost for frames popped from FIFO */
        for (int t = SPK_CACHE_LEN; t < N; t++) s[t] += LATEST_BOOST;

        boost_speaker_scores(s, N, NUM_STRONG_BOOST, -2.0f * log05);
        boost_speaker_scores(s, N, NUM_WEAK_BOOST, -log05);

        for (int q = 0; q < SILENCE_PER_SPK; q++) s[N + q] = INFINITY;
    }

    int total = NUM_SPEAKERS * num_scored;
    scored_idx_t *flat = xmalloc((size_t)total * sizeof(scored_idx_t));
    for (int i = 0; i < total; i++) flat[i] = (scored_idx_t){ scores[i], i };
    qsort(flat, (size_t)total, sizeof(scored_idx_t), cmp_score_desc);

    int sentinel = total;
    int chosen[SPK_CACHE_LEN];
    for (int i = 0; i < SPK_CACHE_LEN; i++) {
        chosen[i] = (flat[i].score == -INFINITY) ? sentinel : flat[i].idx;
    }
    qsort(chosen, SPK_CACHE_LEN, sizeof(int), cmp_int_asc);

    for (int i = 0; i < SPK_CACHE_LEN; i++) {
        int idx = chosen[i];
        int f = (idx == sentinel) ? N : (idx % num_scored);
        if (f >= N) {
            memcpy(c->embeds[i], silence_embeds, D_MODEL * sizeof(float));
            memset(c->probs[i], 0, NUM_SPEAKERS * sizeof(float));
        } else {
            memcpy(c->embeds[i], cand_embeds + (size_t)f * D_MODEL, D_MODEL * sizeof(float));
            memcpy(c->probs[i], cand_probs + (size_t)f * NUM_SPEAKERS, NUM_SPEAKERS * sizeof(float));
        }
    }
    c->num_cache = SPK_CACHE_LEN;
    c->is_compressed = true;

    free(flat);
    free(scores);
}

static void spk_cache_update(spk_cache_t *c,
                             const float *chunk_input_embeds,
                             const float *chunk_logits,
                             const uint8_t *mask,
                             int S,
                             int num_chunk_frames,
                             const float *silence_embeds) {
    /* Pool 10 ms probabilities to 80 ms encoder frame rate */
    float *probs = xmalloc((size_t)S * NUM_SPEAKERS * sizeof(float));
    for (int t = 0; t < S; t++) {
        float *dst = probs + (size_t)t * NUM_SPEAKERS;
        if (mask && !mask[t]) {
            memset(dst, 0, NUM_SPEAKERS * sizeof(float));
            continue;
        }
        for (int sp = 0; sp < NUM_SPEAKERS; sp++) {
            float sum = 0.0f;
            for (int u = 0; u < SUBSAMPLING; u++) {
                sum += sigmoidf(chunk_logits[((size_t)t * SUBSAMPLING + u) * NUM_SPEAKERS + sp]);
            }
            dst[sp] = sum * (1.0f / (float)SUBSAMPLING);
        }
    }

    int old_cache = c->num_cache;
    int old_fifo = c->num_fifo;
    int chunk_start = old_cache + old_fifo;

    /* Append chunk embeds into FIFO */
    for (int i = 0; i < num_chunk_frames; i++) {
        memcpy(c->fifo[old_fifo + i],
               chunk_input_embeds + (size_t)(chunk_start + i) * D_MODEL,
               D_MODEL * sizeof(float));
    }
    int fifo_total = old_fifo + num_chunk_frames;

    int num_popped = 0;
    if (fifo_total > OFFLINE_FIFO_LEN) {
        num_popped = fifo_total - OFFLINE_FIFO_LEN;
        if (num_popped < OFFLINE_UPD_PERIOD) num_popped = OFFLINE_UPD_PERIOD;
        if (num_popped > fifo_total) num_popped = fifo_total;
    }

    if (num_popped > 0) {
        int cand_len = old_cache + num_popped;
        float *cand_embeds = xmalloc((size_t)cand_len * D_MODEL * sizeof(float));
        float *cand_probs  = xmalloc((size_t)cand_len * NUM_SPEAKERS * sizeof(float));

        if (old_cache > 0) {
            memcpy(cand_embeds, c->embeds, (size_t)old_cache * D_MODEL * sizeof(float));
            if (c->is_compressed) {
                memcpy(cand_probs, c->probs, (size_t)old_cache * NUM_SPEAKERS * sizeof(float));
            } else {
                memcpy(cand_probs, probs, (size_t)old_cache * NUM_SPEAKERS * sizeof(float));
            }
        }
        memcpy(cand_embeds + (size_t)old_cache * D_MODEL,
               c->fifo, (size_t)num_popped * D_MODEL * sizeof(float));
        /* fifo_probs = probs[old_cache : old_cache + old_fifo] ++ probs[chunk_start : chunk_start + num_chunk_frames]
         * Since chunk_left_context == 0, chunk_start == old_cache + old_fifo, so it's contiguous! */
        memcpy(cand_probs + (size_t)old_cache * NUM_SPEAKERS,
               probs + (size_t)old_cache * NUM_SPEAKERS,
               (size_t)num_popped * NUM_SPEAKERS * sizeof(float));

        /* Shift remaining FIFO */
        int rem = fifo_total - num_popped;
        if (rem > 0) memmove(c->fifo, c->fifo[num_popped], (size_t)rem * D_MODEL * sizeof(float));
        fifo_total = rem;

        if (cand_len > SPK_CACHE_LEN) {
            spk_cache_compress(c, cand_embeds, cand_probs, cand_len, silence_embeds);
        } else {
            memcpy(c->embeds, cand_embeds, (size_t)cand_len * D_MODEL * sizeof(float));
            memcpy(c->probs, cand_probs, (size_t)cand_len * NUM_SPEAKERS * sizeof(float));
            c->num_cache = cand_len;
        }
        free(cand_embeds);
        free(cand_probs);
    }

    c->num_fifo = fifo_total;
    free(probs);
}

/* ---- Segment extraction & JSON / raw prob output ---- */

typedef struct {
    int speaker;
    double start;
    double end;
} segment_t;

static int cmp_segment(const void *a, const void *b) {
    const segment_t *sa = (const segment_t *)a;
    const segment_t *sb = (const segment_t *)b;
    if (sa->start < sb->start) return -1;
    if (sa->start > sb->start) return 1;
    return sa->speaker - sb->speaker;
}

static size_t extract_segments(const float *probs, size_t valid_frames, float threshold, segment_t **out_segs) {
    size_t cap = 256, cnt = 0;
    segment_t *segs = xmalloc(cap * sizeof(segment_t));
    const double frame_sec = (double)HOP_LENGTH / (double)SAMPLE_RATE;

    for (int sp = 0; sp < NUM_SPEAKERS; sp++) {
        bool active = false;
        size_t start_f = 0;
        for (size_t t = 0; t <= valid_frames; t++) {
            bool cur = (t < valid_frames) && (probs[t * NUM_SPEAKERS + sp] > threshold);
            if (cur && !active) {
                start_f = t;
                active = true;
            } else if (!cur && active) {
                if (cnt == cap) {
                    cap *= 2;
                    segs = realloc(segs, cap * sizeof(segment_t));
                }
                segs[cnt++] = (segment_t){
                    sp,
                    round((double)start_f * frame_sec * 100.0) / 100.0,
                    round((double)t * frame_sec * 100.0) / 100.0
                };
                active = false;
            }
        }
    }
    qsort(segs, cnt, sizeof(segment_t), cmp_segment);
    *out_segs = segs;
    return cnt;
}

/* Write a standard NumPy .npy (float32, C-order, shape (num_frames, 8)) */
static void write_npy_f32(const char *path, const float *data, size_t rows, size_t cols) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot write %s: %s\n", path, strerror(errno));
        exit(1);
    }
    char hdr[128];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "{'descr': '<f4', 'fortran_order': False, 'shape': (%zu, %zu), }",
                        rows, cols);
    /* pad total header (10 + pad_len) to a multiple of 64 bytes */
    int pad = 64 - ((10 + hlen + 1) % 64);
    if (pad == 64) pad = 0;
    uint16_t full_hlen = (uint16_t)(hlen + pad + 1);
    const uint8_t magic[8] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0 };
    fwrite(magic, 1, 8, f);
    fwrite(&full_hlen, 2, 1, f);
    fwrite(hdr, 1, (size_t)hlen, f);
    for (int i = 0; i < pad; i++) fputc(' ', f);
    fputc('\n', f);
    fwrite(data, sizeof(float), rows * cols, f);
    fclose(f);
}

/* Compute mel features + 512-d embedder projection for chunk ci */
static int prepare_chunk_embeds(const mel_ctx_t *mc, const wav_t *wav, size_t n_samples,
                                size_t valid_mel_frames, size_t num_embeds,
                                const float *embed_w, size_t ci,
                                float *stacked_mel, float *out_embeds) {
    size_t start_idx = ci * CHUNK_LENGTH;
    size_t end_idx = start_idx + CHUNK_LENGTH;
    if (end_idx > num_embeds) end_idx = num_embeds;
    size_t ctx_end = end_idx + CHUNK_RIGHT_CTX;
    if (ctx_end > num_embeds) ctx_end = num_embeds;
    int num_step_embeds = (int)(ctx_end - start_idx);

    double tm0 = now_sec();
#ifdef USE_ACCELERATE
    dispatch_apply((size_t)num_step_embeds, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t e) {
        size_t base_mel = (start_idx + e) * SUBSAMPLING;
        float *dst = stacked_mel + e * SUBSAMPLING * NUM_MELS;
        for (int u = 0; u < SUBSAMPLING; u++) {
            compute_mel_frame(mc, wav, n_samples, valid_mel_frames, base_mel + (size_t)u,
                              dst + (size_t)u * NUM_MELS);
        }
    });
#else
    for (int e = 0; e < num_step_embeds; e++) {
        size_t base_mel = (start_idx + (size_t)e) * SUBSAMPLING;
        float *dst = stacked_mel + (size_t)e * SUBSAMPLING * NUM_MELS;
        for (int u = 0; u < SUBSAMPLING; u++) {
            compute_mel_frame(mc, wav, n_samples, valid_mel_frames, base_mel + (size_t)u,
                              dst + (size_t)u * NUM_MELS);
        }
    }
#endif
    linear_forward(num_step_embeds, SUBSAMPLING * NUM_MELS, D_MODEL,
                   stacked_mel, embed_w, NULL, out_embeds);
    g_t_mel += now_sec() - tm0;
    return num_step_embeds;
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s <model.safetensors> <audio_16k.wav> <out.json> [options]\n"
            "Options:\n"
            "  --limit-seconds SEC   Only diarize the first SEC seconds\n"
            "  --probs-npy PATH      Write (num_frames, 8) float32 probabilities as .npy\n"
            "  --dump-mel PATH       Write (num_frames, 128) float32 mel features as .npy\n"
            "  --threshold VAL       Speech probability threshold (default: 0.5)\n",
            prog);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        usage(argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const char *wav_path   = argv[2];
    const char *out_json   = argv[3];
    double limit_sec = 0.0;
    const char *probs_npy_path = NULL;
    const char *dump_mel_path  = NULL;
    float threshold = 0.5f;

    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--limit-seconds") == 0 && i + 1 < argc) {
            limit_sec = atof(argv[++i]);
        } else if (strcmp(argv[i], "--probs-npy") == 0 && i + 1 < argc) {
            probs_npy_path = argv[++i];
        } else if (strcmp(argv[i], "--dump-mel") == 0 && i + 1 < argc) {
            dump_mel_path = argv[++i];
        } else if (strcmp(argv[i], "--threshold") == 0 && i + 1 < argc) {
            threshold = (float)atof(argv[++i]);
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    double t0 = now_sec();
    wav_t wav;
    if (wav_open(&wav, wav_path) != 0) return 1;
    size_t n_samples = wav.num_samples;
    if (limit_sec > 0.0) {
        size_t lim = (size_t)(limit_sec * (double)SAMPLE_RATE);
        if (lim < n_samples) n_samples = lim;
    }
    double audio_sec = (double)n_samples / (double)SAMPLE_RATE;

    model_t model;
    if (model_load(&model, model_path) != 0) return 1;
    mel_ctx_t mc;
    mel_init(&mc);
    double t_loaded = now_sec();
    fprintf(stderr, "loaded model in %.2fs\n", t_loaded - t0);

    /* Match transformers NemotronAsrStreamingFeatureExtractor frame counts */
    size_t valid_mel_frames = n_samples / HOP_LENGTH;
    size_t total_mel_frames = valid_mel_frames + 1; /* center=True trailing frame (masked to 0) */
    size_t num_embeds = (total_mel_frames + SUBSAMPLING - 1) / SUBSAMPLING;

    if (dump_mel_path) {
        float *all_mel = xmalloc(total_mel_frames * NUM_MELS * sizeof(float));
        for (size_t t = 0; t < total_mel_frames; t++) {
            compute_mel_frame(&mc, &wav, n_samples, valid_mel_frames, t, all_mel + t * NUM_MELS);
        }
        write_npy_f32(dump_mel_path, all_mel, total_mel_frames, NUM_MELS);
        free(all_mel);
    }

    /* Output per-frame speaker probabilities (float32, ~24 MB for a 2h episode) */
    float *all_probs = xmalloc(total_mel_frames * NUM_SPEAKERS * sizeof(float));

    /* Per-chunk buffers (O(1) memory regardless of episode length) */
    const int max_step_embeds = CHUNK_LENGTH + CHUNK_RIGHT_CTX;
    float *stacked_mel    = xmalloc((size_t)max_step_embeds * SUBSAMPLING * NUM_MELS * sizeof(float));
    float *step_embeds[2] = {
        xmalloc((size_t)max_step_embeds * D_MODEL * sizeof(float)),
        xmalloc((size_t)max_step_embeds * D_MODEL * sizeof(float)),
    };
    float *chunk_in    = xmalloc((size_t)MAX_SEQ_LEN * D_MODEL * sizeof(float));
    uint8_t *step_mask = xmalloc((size_t)MAX_SEQ_LEN);

    spk_cache_t *cache = xcalloc(1, sizeof(spk_cache_t));

    double t_inf0 = now_sec();
    size_t num_chunks = (num_embeds + CHUNK_LENGTH - 1) / CHUNK_LENGTH;
    int next_step_embeds = 0;
    if (num_chunks > 0) {
        next_step_embeds = prepare_chunk_embeds(&mc, &wav, n_samples, valid_mel_frames, num_embeds,
                                                model.embed_w, 0, stacked_mel, step_embeds[0]);
    }
    for (size_t ci = 0; ci < num_chunks; ci++) {
        size_t start_idx = ci * CHUNK_LENGTH;
        size_t end_idx = start_idx + CHUNK_LENGTH;
        if (end_idx > num_embeds) end_idx = num_embeds;
        int num_chunk_frames = (int)(end_idx - start_idx);
        int num_step_embeds = next_step_embeds;
        const float *cur_embeds = step_embeds[ci & 1];

        /* Assemble [cache.embeds, cache.fifo, cur_embeds] and attention mask */
        int cached_len = cache->num_cache + cache->num_fifo;
        if (cache->num_cache > 0) {
            memcpy(chunk_in, cache->embeds, (size_t)cache->num_cache * D_MODEL * sizeof(float));
        }
        if (cache->num_fifo > 0) {
            memcpy(chunk_in + (size_t)cache->num_cache * D_MODEL,
                   cache->fifo, (size_t)cache->num_fifo * D_MODEL * sizeof(float));
        }
        memcpy(chunk_in + (size_t)cached_len * D_MODEL,
               cur_embeds, (size_t)num_step_embeds * D_MODEL * sizeof(float));

        int S = cached_len + num_step_embeds;
        memset(step_mask, 1, (size_t)cached_len);
        for (int e = 0; e < num_step_embeds; e++) {
            step_mask[cached_len + e] = ((start_idx + (size_t)e) * SUBSAMPLING < valid_mel_frames) ? 1 : 0;
        }

        const float *chunk_logits = NULL;
#ifdef USE_METAL
        /* Submit GPU chunk, then overlap CPU mel+embed for next chunk while GPU executes */
        metal_submit_chunk(model.gpu, chunk_in, step_mask, S);
        if (ci + 1 < num_chunks) {
            next_step_embeds = prepare_chunk_embeds(&mc, &wav, n_samples, valid_mel_frames, num_embeds,
                                                    model.embed_w, ci + 1, stacked_mel, step_embeds[(ci + 1) & 1]);
        }
        double tw0 = now_sec();
        chunk_logits = metal_wait_chunk(model.gpu);
        g_t_gemm += now_sec() - tw0;
#else
        model_forward_chunk(&model, chunk_in, step_mask, S);
        chunk_logits = model.logits;
        if (ci + 1 < num_chunks) {
            next_step_embeds = prepare_chunk_embeds(&mc, &wav, n_samples, valid_mel_frames, num_embeds,
                                                    model.embed_w, ci + 1, stacked_mel, step_embeds[(ci + 1) & 1]);
        }
#endif

        /* Update AOSC */
        spk_cache_update(cache, chunk_in, chunk_logits, step_mask, S, num_chunk_frames, model.silence_embeds);

        /* Save sigmoid probabilities for this chunk's frames */
        size_t out_frame_start = start_idx * SUBSAMPLING;
        size_t logit_frame_start = (size_t)cached_len * SUBSAMPLING;
        size_t n_copy_frames = (size_t)num_chunk_frames * SUBSAMPLING;
        if (out_frame_start + n_copy_frames > total_mel_frames) {
            n_copy_frames = total_mel_frames - out_frame_start;
        }
        for (size_t f = 0; f < n_copy_frames; f++) {
            const float *src = chunk_logits + (logit_frame_start + f) * NUM_SPEAKERS;
            float *dst = all_probs + (out_frame_start + f) * NUM_SPEAKERS;
            for (int sp = 0; sp < NUM_SPEAKERS; sp++) dst[sp] = sigmoidf(src[sp]);
        }
    }
    double t_inf1 = now_sec();
    double wall_inf = t_inf1 - t_inf0;

    if (probs_npy_path) {
        write_npy_f32(probs_npy_path, all_probs, total_mel_frames, NUM_SPEAKERS);
    }

    segment_t *segs = NULL;
    size_t num_segs = extract_segments(all_probs, valid_mel_frames, threshold, &segs);

    double talk[NUM_SPEAKERS] = {0};
    for (size_t i = 0; i < num_segs; i++) {
        talk[segs[i].speaker] += segs[i].end - segs[i].start;
    }

    FILE *jf = fopen(out_json, "w");
    if (!jf) {
        fprintf(stderr, "cannot write %s: %s\n", out_json, strerror(errno));
        return 1;
    }
    fprintf(jf, "{\n");
#ifdef USE_METAL
    fprintf(jf, " \"model\": \"nvidia/Nemotron-3-Diarization (pure-c-metal)\",\n");
#else
    fprintf(jf, " \"model\": \"nvidia/Nemotron-3-Diarization (pure-c)\",\n");
#endif
    fprintf(jf, " \"audio_seconds\": %.6f,\n", audio_sec);
    fprintf(jf, " \"wall_seconds\": %.6f,\n", wall_inf);
    fprintf(jf, " \"frame_seconds\": 0.01,\n");
    fprintf(jf, " \"talk_time_seconds\": {");
    bool first = true;
    for (int sp = 0; sp < NUM_SPEAKERS; sp++) {
        if (talk[sp] > 0.0) {
            fprintf(jf, "%s\n  \"%d\": %.1f", first ? "" : ",", sp, talk[sp]);
            first = false;
        }
    }
    fprintf(jf, "\n },\n \"segments\": [");
    for (size_t i = 0; i < num_segs; i++) {
        fprintf(jf, "%s\n  {\"speaker\": %d, \"start\": %.2f, \"end\": %.2f}",
                i == 0 ? "" : ",", segs[i].speaker, segs[i].start, segs[i].end);
    }
    fprintf(jf, "\n ]\n}\n");
    fclose(jf);

    fprintf(stderr, "done: %zu segments, %.1fs audio in %.2fs (%.1fx realtime), total %.2fs\n",
            num_segs, audio_sec, wall_inf, audio_sec / wall_inf, now_sec() - t0);
#ifdef USE_METAL
    fprintf(stderr, "profile: gpu_wait=%.2fs mel+embed=%.2fs\n", g_t_gemm, g_t_mel);
#else
    fprintf(stderr, "profile: gemm=%.2fs softmax=%.2fs gelu=%.2fs mel=%.2fs other=%.2fs\n",
            g_t_gemm, g_t_softmax, g_t_gelu, g_t_mel, g_t_other);
#endif
    fprintf(stderr, "speakers:");
    for (int sp = 0; sp < NUM_SPEAKERS; sp++) {
        if (talk[sp] > 0.0) fprintf(stderr, " %d=%.1fs", sp, talk[sp]);
    }
    fprintf(stderr, "\n");

    free(segs);
    free(cache);
    free(step_mask);
    free(chunk_in);
    free(step_embeds[0]);
    free(step_embeds[1]);
    free(stacked_mel);
    free(all_probs);
    model_free(&model);
    wav_close(&wav);
    return 0;
}
