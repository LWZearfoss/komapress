/*
 * Komapress Native Host Neural Engine: RTMDet-Ins-960 (Apache-2.0) + C11 Variational TV-L1.
 *
 * Pure C11 runtime supporting:
 *   1. OpenVINO Fast-120 backend (dynamically loaded `libkomapress_ov.so`/`.dylib`):
 *      Intel NPU (NPU_TURBO + cached blobs) -> Intel iGPU -> CPU.
 *   2. Portable ONNX Runtime Fast-120 backend (dynamically loaded `libkomapress_ort.so`/`.dylib`):
 *      CoreML (Apple Silicon ANE/Metal) -> CUDA -> CPU, powered by pure-C11 protobuf graph trimming.
 *   3. Built-in FIPS-180-4 SHA-256 weight integrity verification.
 *   4. Exact 16px-aligned D1-symmetric letterboxing, half-pixel bilinear logit upsampling,
 *      D1 mirror-equivariant TTA instance fusion, freestanding `kp_segment_ml_masks_u8`,
 *      and single-source `kp_hybrid_arbitrate_u8` symbolic safety gate.
 */
#define _GNU_SOURCE

#include <ctype.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "komapress.h"
#include "kp_internal.h"

#define KP_RTM_INPUT_SIZE 960
#define KP_RTM_MEAN0 103.53f
#define KP_RTM_MEAN1 116.28f
#define KP_RTM_MEAN2 123.675f
#define KP_RTM_ISTD0 (1.0f / 57.375f)
#define KP_RTM_ISTD1 (1.0f / 57.12f)
#define KP_RTM_ISTD2 (1.0f / 58.395f)

/* =========================================================================
 * Built-in FIPS-180-4 SHA-256 (Zero OpenSSL Dependency)
 * ========================================================================= */

typedef struct {
    uint32_t h[8];
    uint64_t bits;
    uint8_t buf[64];
    size_t len;
} kp_sha256_ctx_t;

static const uint32_t KP_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static inline uint32_t kp_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void kp_sha256_compress(kp_sha256_ctx_t *ctx, const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)b[i * 4 + 0] << 24) | ((uint32_t)b[i * 4 + 1] << 16)
             | ((uint32_t)b[i * 4 + 2] << 8) | (uint32_t)b[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = kp_rotr32(w[i - 15], 7u) ^ kp_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        uint32_t s1 = kp_rotr32(w[i - 2], 17u) ^ kp_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = ctx->h[0], b0 = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
    uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = kp_rotr32(e, 6u) ^ kp_rotr32(e, 11u) ^ kp_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + KP_SHA256_K[i] + w[i];
        uint32_t S0 = kp_rotr32(a, 2u) ^ kp_rotr32(a, 13u) ^ kp_rotr32(a, 22u);
        uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b0; b0 = a; a = t1 + t2;
    }
    ctx->h[0] += a; ctx->h[1] += b0; ctx->h[2] += c; ctx->h[3] += d;
    ctx->h[4] += e; ctx->h[5] += f; ctx->h[6] += g; ctx->h[7] += h;
}

static void kp_sha256_init(kp_sha256_ctx_t *ctx) {
    ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u; ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
    ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu; ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
    ctx->bits = 0u;
    ctx->len = 0u;
}

static void kp_sha256_update(kp_sha256_ctx_t *ctx, const uint8_t *data, size_t n) {
    ctx->bits += (uint64_t)n * 8ULL;
    size_t i = 0;
    if (ctx->len > 0) {
        size_t take = 64u - ctx->len;
        if (n < take) take = n;
        memcpy(ctx->buf + ctx->len, data, take);
        ctx->len += take;
        i += take;
        if (ctx->len == 64u) {
            kp_sha256_compress(ctx, ctx->buf);
            ctx->len = 0u;
        }
    }
    while (i + 64u <= n) {
        kp_sha256_compress(ctx, data + i);
        i += 64u;
    }
    if (i < n) {
        memcpy(ctx->buf, data + i, n - i);
        ctx->len = n - i;
    }
}

static void kp_sha256_final_hex(kp_sha256_ctx_t *ctx, char out_hex[65]) {
    ctx->buf[ctx->len++] = 0x80u;
    if (ctx->len > 56u) {
        memset(ctx->buf + ctx->len, 0, 64u - ctx->len);
        kp_sha256_compress(ctx, ctx->buf);
        ctx->len = 0u;
    }
    memset(ctx->buf + ctx->len, 0, 56u - ctx->len);
    for (int i = 0; i < 8; i++) {
        ctx->buf[56 + i] = (uint8_t)((ctx->bits >> (56 - i * 8)) & 0xFFu);
    }
    kp_sha256_compress(ctx, ctx->buf);
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 8; i++) {
        uint32_t v = ctx->h[i];
        for (int j = 0; j < 8; j++) {
            out_hex[i * 8 + j] = HEX[(v >> (28 - j * 4)) & 0xFu];
        }
    }
    out_hex[64] = '\0';
}

KP_API int kp_sha256_file(const char *path, char out_hex[65]) {
    if (!path || !out_hex) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    uint8_t *buf = (uint8_t *)malloc(262144u);
    if (!buf) { fclose(fp); return -1; }
    kp_sha256_ctx_t ctx;
    kp_sha256_init(&ctx);
    size_t nr;
    while ((nr = fread(buf, 1u, 262144u, fp)) > 0u) {
        kp_sha256_update(&ctx, buf, nr);
        if (nr < 262144u) break;
    }
    int err = ferror(fp);
    free(buf);
    fclose(fp);
    if (err) return -1;
    kp_sha256_final_hex(&ctx, out_hex);
    return 0;
}

KP_API void kp_rtmdet_raw_free(kp_rtmdet_raw_t *raw) {
    if (!raw) return;
    free(raw->dets);
    free(raw->labels);
    free(raw->masks);
    memset(raw, 0, sizeof(*raw));
}

/* =========================================================================
 * Exact-D1 Letterboxing, Half-Pixel Logit Upsampling & D1-TTA Fusion
 * ========================================================================= */

KP_API int kp_rtmdet_letterbox_d1_f32(
    const uint8_t *gray,
    int w,
    int h,
    int input_size,
    float *out_nchw,
    int *out_nw,
    int *out_nh,
    int *out_px,
    int *out_py
) {
    if (!gray || !out_nchw || !out_nw || !out_nh || !out_px || !out_py) return -1;
    if (!valid_dims(w, h) || input_size < 32 || (input_size % 16) != 0) return -1;

    double base_sc = kp_min_d((double)input_size / (double)w, (double)input_size / (double)h);
    int rw = kp_round_half_even_d((double)w * base_sc);
    int rh = kp_round_half_even_d((double)h * base_sc);
    int nw = kp_clamp_i((rw / 16) * 16, 16, input_size);
    int nh = kp_clamp_i((rh / 16) * 16, 16, input_size);
    int px = (input_size - nw) / 2;
    int py = (input_size - nh) / 2;

    uint8_t *resized = (uint8_t *)malloc((size_t)nw * (size_t)nh);
    if (!resized) return -1;
    if (resize_u8_separable(gray, w, w, h, resized, nw, nw, nh, 0) != 0) {
        free(resized);
        return -1;
    }

    size_t plane = (size_t)input_size * (size_t)input_size;
    float f0 = (114.0f - KP_RTM_MEAN0) * KP_RTM_ISTD0;
    float f1 = (114.0f - KP_RTM_MEAN1) * KP_RTM_ISTD1;
    float f2 = (114.0f - KP_RTM_MEAN2) * KP_RTM_ISTD2;
    float *c0 = out_nchw;
    float *c1 = out_nchw + plane;
    float *c2 = out_nchw + 2u * plane;
    for (size_t i = 0; i < plane; i++) {
        c0[i] = f0;
        c1[i] = f1;
        c2[i] = f2;
    }
    for (int y = 0; y < nh; y++) {
        const uint8_t *sr = resized + (size_t)y * (size_t)nw;
        size_t dst_off = (size_t)(py + y) * (size_t)input_size + (size_t)px;
        for (int x = 0; x < nw; x++) {
            float v = (float)sr[x];
            c0[dst_off + (size_t)x] = (v - KP_RTM_MEAN0) * KP_RTM_ISTD0;
            c1[dst_off + (size_t)x] = (v - KP_RTM_MEAN1) * KP_RTM_ISTD1;
            c2[dst_off + (size_t)x] = (v - KP_RTM_MEAN2) * KP_RTM_ISTD2;
        }
    }
    free(resized);
    *out_nw = nw; *out_nh = nh; *out_px = px; *out_py = py;
    return 0;
}

KP_API int kp_rtmdet_upsample_logits_sigmoid_f32(
    const float *logits,
    int mh_src,
    int mw_src,
    int nw,
    int nh,
    int px,
    int py,
    int stride,
    float *out_probs
) {
    if (!logits || !out_probs || mh_src <= 0 || mw_src <= 0 || nw <= 0 || nh <= 0 || stride <= 0) return -1;
    float st = (float)stride;
    int *x0a = (int *)malloc((size_t)nw * sizeof(int));
    int *x1a = (int *)malloc((size_t)nw * sizeof(int));
    float *wxa = (float *)malloc((size_t)nw * sizeof(float));
    float *tmp_row = (float *)malloc((size_t)mw_src * sizeof(float));
    if (!x0a || !x1a || !wxa || !tmp_row) {
        free(x0a); free(x1a); free(wxa); free(tmp_row);
        return -1;
    }
    for (int x = 0; x < nw; x++) {
        float fx = ((float)(px + x) + 0.5f) / st - 0.5f;
        if (fx < 0.0f) fx = 0.0f;
        if (fx > (float)(mw_src - 1)) fx = (float)(mw_src - 1);
        int ix0 = (int)floorf(fx);
        int ix1 = (ix0 + 1 < mw_src) ? (ix0 + 1) : (mw_src - 1);
        x0a[x] = ix0;
        x1a[x] = ix1;
        wxa[x] = fx - (float)ix0;
    }
    for (int y = 0; y < nh; y++) {
        float fy = ((float)(py + y) + 0.5f) / st - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        if (fy > (float)(mh_src - 1)) fy = (float)(mh_src - 1);
        int iy0 = (int)floorf(fy);
        int iy1 = (iy0 + 1 < mh_src) ? (iy0 + 1) : (mh_src - 1);
        float wy = fy - (float)iy0;
        float iwy = 1.0f - wy;
        const float *r0 = logits + (size_t)iy0 * (size_t)mw_src;
        const float *r1 = logits + (size_t)iy1 * (size_t)mw_src;
        for (int sx = 0; sx < mw_src; sx++) {
            tmp_row[sx] = iwy * r0[sx] + wy * r1[sx];
        }
        float *dst = out_probs + (size_t)y * (size_t)nw;
        for (int x = 0; x < nw; x++) {
            float wx = wxa[x];
            float u = (1.0f - wx) * tmp_row[x0a[x]] + wx * tmp_row[x1a[x]];
            if (u < -30.0f) u = -30.0f;
            if (u > 30.0f) u = 30.0f;
            dst[x] = 1.0f / (1.0f + expf(-u));
        }
    }
    free(x0a); free(x1a); free(wxa); free(tmp_row);
    return 0;
}

typedef struct {
    float x0, y0, x1, y1, score;
    float *mask; /* nw * nh probability mask (classes 0 and 1), or NULL */
} kp_inst_t;

typedef struct {
    kp_inst_t *items;
    int len;
    int cap;
} kp_inst_list_t;

static void kp_inst_list_free(kp_inst_list_t *l) {
    for (int i = 0; i < l->len; i++) free(l->items[i].mask);
    free(l->items);
    l->items = NULL; l->len = 0; l->cap = 0;
}

static void kp_inst_list_move(kp_inst_list_t *dst, kp_inst_list_t *src) {
    if (dst == src) return;
    kp_inst_list_free(dst);
    dst->items = src->items;
    dst->len = src->len;
    dst->cap = src->cap;
    src->items = NULL;
    src->len = 0;
    src->cap = 0;
}

static int kp_inst_list_push(kp_inst_list_t *l, kp_inst_t it) {
    if (l->len >= l->cap) {
        int nc = l->cap ? l->cap * 2 : 16;
        kp_inst_t *p = (kp_inst_t *)realloc(l->items, (size_t)nc * sizeof(kp_inst_t));
        if (!p) { free(it.mask); return -1; }
        l->items = p; l->cap = nc;
    }
    l->items[l->len++] = it;
    return 0;
}

static int parse_raw_instances(
    const kp_rtmdet_raw_t *raw,
    int nw, int nh, int px, int py,
    float panel_conf, float balloon_conf, float text_conf,
    kp_inst_list_t by_cls[4]
) {
    if (!raw || raw->n_dets < 0 || (raw->n_dets > 0 && (!raw->dets || !raw->labels))) return -1;
    if (raw->masks && (raw->mask_dim <= 0 || raw->mask_dim > KOMAPRESS_MAX_DIM)) return -1;
    float thrs[4] = { balloon_conf, panel_conf, text_conf, text_conf };
    size_t m_plane = (size_t)nw * (size_t)nh;
    size_t raw_plane = (raw->mask_dim > 0) ? ((size_t)raw->mask_dim * (size_t)raw->mask_dim) : 0u;
    for (int i = 0; i < raw->n_dets; i++) {
        int64_t lbl = raw->labels[i];
        if (lbl < 0 || lbl > 3) continue;
        int c = (int)lbl;
        float sc = raw->dets[i * 5 + 4];
        if (!kp_is_finite_f(sc) || !(sc >= thrs[c])) continue; /* rejects NaN and +/-Inf */
        if (sc > 1e6f) sc = 1e6f; /* prevents int64 overflow in llround(score * 1e6) */
        float rx0 = raw->dets[i * 5 + 0];
        float ry0 = raw->dets[i * 5 + 1];
        float rx1 = raw->dets[i * 5 + 2];
        float ry1 = raw->dets[i * 5 + 3];
        if (!kp_is_finite_f(rx0) || !kp_is_finite_f(ry0) || !kp_is_finite_f(rx1) || !kp_is_finite_f(ry1)) continue;
        float x0 = rx0 - (float)px;
        float y0 = ry0 - (float)py;
        float x1 = rx1 - (float)px;
        float y1 = ry1 - (float)py;
        /* Exact-D1 symmetric clamping to [0, nw] x [0, nh] */
        if (x0 < 0.0f) x0 = 0.0f;
        if (x0 > (float)nw) x0 = (float)nw;
        if (x1 < 0.0f) x1 = 0.0f;
        if (x1 > (float)nw) x1 = (float)nw;
        if (y0 < 0.0f) y0 = 0.0f;
        if (y0 > (float)nh) y0 = (float)nh;
        if (y1 < 0.0f) y1 = 0.0f;
        if (y1 > (float)nh) y1 = (float)nh;
        if (!(x1 - x0 >= 1e-3f) || !(y1 - y0 >= 1e-3f)) continue;

        float *m = NULL;
        if ((c == 0 || c == 1) && raw->masks) {
            if (raw->mask_stride <= 1) {
                if (px < 0 || py < 0 || px + nw > raw->mask_dim || py + nh > raw->mask_dim) return -1;
            }
            m = (float *)malloc(m_plane * sizeof(float));
            if (!m) return -1;
            const float *src_m = raw->masks + (size_t)i * raw_plane;
            if (raw->mask_stride <= 1) {
                for (int y = 0; y < nh; y++) {
                    memcpy(m + (size_t)y * (size_t)nw,
                           src_m + (size_t)(py + y) * (size_t)raw->mask_dim + (size_t)px,
                           (size_t)nw * sizeof(float));
                }
            } else {
                if (kp_rtmdet_upsample_logits_sigmoid_f32(
                        src_m, raw->mask_dim, raw->mask_dim, nw, nh, px, py, raw->mask_stride, m) != 0) {
                    free(m);
                    return -1;
                }
            }
        }
        kp_inst_t it = { x0, y0, x1, y1, sc, m };
        kp_inst_list_t *dst_l = (c == 0) ? &by_cls[0]
                              : (c == 1) ? &by_cls[1]
                              : (c == 2) ? &by_cls[2]
                              : &by_cls[3];
        if (kp_inst_list_push(dst_l, it) != 0) return -1;
    }
    return 0;
}

typedef struct {
    int64_t iou_q;
    int64_t sc_q;
    int64_t my0_q;
    int64_t my1_q;
    int64_t mx_q;
    int64_t mw_q;
    int i;
    int j;
} kp_pair_cand_t;

static int cmp_pair_cand(const void *pa, const void *pb) {
    const kp_pair_cand_t *a = (const kp_pair_cand_t *)pa;
    const kp_pair_cand_t *b = (const kp_pair_cand_t *)pb;
    if (a->iou_q != b->iou_q) return (a->iou_q > b->iou_q) ? -1 : 1;
    if (a->sc_q != b->sc_q) return (a->sc_q > b->sc_q) ? -1 : 1;
    if (a->my0_q != b->my0_q) return (a->my0_q < b->my0_q) ? -1 : 1;
    if (a->my1_q != b->my1_q) return (a->my1_q < b->my1_q) ? -1 : 1;
    if (a->mx_q != b->mx_q) return (a->mx_q < b->mx_q) ? -1 : 1;
    if (a->mw_q != b->mw_q) return (a->mw_q < b->mw_q) ? -1 : 1;
    if (a->i != b->i) return (a->i < b->i) ? -1 : 1;
    if (a->j != b->j) return (a->j < b->j) ? -1 : 1;
    return 0;
}

static int inst_less_d1(const kp_inst_t *a, const kp_inst_t *b, int nw, int rtl) {
    int64_t sa = (int64_t)llround((double)a->score * 1e6);
    int64_t sb = (int64_t)llround((double)b->score * 1e6);
    if (sa != sb) return sa > sb;
    int64_t ay0 = (int64_t)llround((double)a->y0 * 1e4);
    int64_t by0 = (int64_t)llround((double)b->y0 * 1e4);
    if (ay0 != by0) return ay0 < by0;
    int64_t ay1 = (int64_t)llround((double)a->y1 * 1e4);
    int64_t by1 = (int64_t)llround((double)b->y1 * 1e4);
    if (ay1 != by1) return ay1 < by1;
    double ax_min = kp_min_d((double)a->x0, (double)nw - (double)a->x1);
    double bx_min = kp_min_d((double)b->x0, (double)nw - (double)b->x1);
    int64_t am = (int64_t)llround(ax_min * 1e4), bm = (int64_t)llround(bx_min * 1e4);
    if (am != bm) return am < bm;
    int64_t acx = (int64_t)llround(((double)a->x0 + (double)a->x1) * 1e4);
    int64_t bcx = (int64_t)llround(((double)b->x0 + (double)b->x1) * 1e4);
    return rtl ? (acx > bcx) : (acx < bcx);
}

static double box_iou_f(const kp_inst_t *a, const kp_inst_t *b) {
    double ix0 = (a->x0 > b->x0) ? a->x0 : b->x0;
    double iy0 = (a->y0 > b->y0) ? a->y0 : b->y0;
    double ix1 = (a->x1 < b->x1) ? a->x1 : b->x1;
    double iy1 = (a->y1 < b->y1) ? a->y1 : b->y1;
    if (ix1 <= ix0 || iy1 <= iy0) return 0.0;
    double inter = (ix1 - ix0) * (iy1 - iy0);
    double aa = kp_max_d(1.0, (double)(a->x1 - a->x0) * (double)(a->y1 - a->y0));
    double ab = kp_max_d(1.0, (double)(b->x1 - b->x0) * (double)(b->y1 - b->y0));
    return inter / (aa + ab - inter);
}

static int fuse_d1_instances(
    const kp_inst_list_t *orig,
    const kp_inst_list_t *mir,
    int nw,
    int nh,
    int rtl,
    float min_unmatched,
    kp_inst_list_t *out
) {
    memset(out, 0, sizeof(*out));
    size_t m_plane = (size_t)nw * (size_t)nh;
    kp_inst_list_t unmir = {0};
    for (int j = 0; j < mir->len; j++) {
        const kp_inst_t *b = &mir->items[j];
        float *um = NULL;
        if (b->mask) {
            um = (float *)calloc(m_plane, sizeof(float));
            if (!um) { kp_inst_list_free(&unmir); return -1; }
            for (int y = 0; y < nh; y++) {
                const float *sr = b->mask + (size_t)y * (size_t)nw;
                float *dr = um + (size_t)y * (size_t)nw;
                for (int x = 0; x < nw; x++) dr[nw - 1 - x] = sr[x];
            }
        }
        kp_inst_t u = { (float)nw - b->x1, b->y0, (float)nw - b->x0, b->y1, b->score, um };
        if (kp_inst_list_push(&unmir, u) != 0) { kp_inst_list_free(&unmir); return -1; }
    }

    size_t max_p = (size_t)orig->len * (size_t)unmir.len;
    kp_pair_cand_t *pairs = NULL;
    uint8_t *used_o = NULL;
    uint8_t *used_m = NULL;
    if (max_p > 0u) {
        pairs = (kp_pair_cand_t *)malloc(max_p * sizeof(kp_pair_cand_t));
        if (!pairs) goto fail;
    }
    if (orig->len > 0) {
        used_o = (uint8_t *)calloc((size_t)orig->len, 1u);
        if (!used_o) goto fail;
    }
    if (unmir.len > 0) {
        used_m = (uint8_t *)calloc((size_t)unmir.len, 1u);
        if (!used_m) goto fail;
    }

    int np = 0;
    if (pairs) {
        for (int i = 0; i < orig->len; i++) {
            for (int j = 0; j < unmir.len; j++) {
                double u = box_iou_f(&orig->items[i], &unmir.items[j]);
                if (u >= 0.45) {
                    const kp_inst_t *a = &orig->items[i], *b = &unmir.items[j];
                    double my0 = 0.5 * (a->y0 + b->y0);
                    double my1 = 0.5 * (a->y1 + b->y1);
                    double mx = kp_min_d(0.5 * (a->x0 + b->x0), (double)nw - 0.5 * (a->x1 + b->x1));
                    double mw = 0.5 * ((a->x1 - a->x0) + (b->x1 - b->x0));
                    pairs[np].iou_q = (int64_t)llround(u * 1e6);
                    pairs[np].sc_q = (int64_t)llround(((double)a->score + (double)b->score) * 1e6);
                    pairs[np].my0_q = (int64_t)llround(my0 * 1e4);
                    pairs[np].my1_q = (int64_t)llround(my1 * 1e4);
                    pairs[np].mx_q = (int64_t)llround(mx * 1e4);
                    pairs[np].mw_q = (int64_t)llround(mw * 1e4);
                    pairs[np].i = i;
                    pairs[np].j = j;
                    np++;
                }
            }
        }
        if (np > 1) qsort(pairs, (size_t)np, sizeof(kp_pair_cand_t), cmp_pair_cand);
    }

    for (int k = 0; k < np; k++) {
        int i = pairs[k].i, j = pairs[k].j;
        if (used_o[i] || used_m[j]) continue;
        used_o[i] = 1u; used_m[j] = 1u;
        const kp_inst_t *a = &orig->items[i], *b = &unmir.items[j];
        float *fm = NULL;
        if (a->mask && b->mask) {
            fm = (float *)malloc(m_plane * sizeof(float));
            if (!fm) goto fail;
            for (size_t p = 0; p < m_plane; p++) fm[p] = 0.5f * (a->mask[p] + b->mask[p]);
        }
        kp_inst_t f = {
            0.5f * (a->x0 + b->x0), 0.5f * (a->y0 + b->y0),
            0.5f * (a->x1 + b->x1), 0.5f * (a->y1 + b->y1),
            0.5f * (a->score + b->score), fm
        };
        if (kp_inst_list_push(out, f) != 0) goto fail;
    }

    for (int pass = 0; pass < 2; pass++) {
        const kp_inst_list_t *src = (pass == 0) ? orig : &unmir;
        const uint8_t *used = (pass == 0) ? used_o : used_m;
        for (int i = 0; i < src->len; i++) {
            if (used && used[i]) continue;
            const kp_inst_t *a = &src->items[i];
            if (!(a->score >= min_unmatched)) continue; /* NaN-safe */
            float *cm = NULL;
            if (a->mask) {
                cm = (float *)malloc(m_plane * sizeof(float));
                if (!cm) goto fail;
                memcpy(cm, a->mask, m_plane * sizeof(float));
            }
            kp_inst_t c = { a->x0, a->y0, a->x1, a->y1, a->score, cm };
            if (kp_inst_list_push(out, c) != 0) goto fail;
        }
    }

    /* Canonically sort fused detections in exact-D1 order so unmatched orig/unmir pass order never leaks! */
    for (int i = 1; i < out->len; i++) {
        kp_inst_t key = out->items[i];
        int j = i - 1;
        while (j >= 0 && inst_less_d1(&key, &out->items[j], nw, rtl)) {
            out->items[j + 1] = out->items[j];
            j--;
        }
        out->items[j + 1] = key;
    }

    free(pairs); free(used_o); free(used_m);
    kp_inst_list_free(&unmir);
    return 0;

fail:
    free(pairs); free(used_o); free(used_m);
    kp_inst_list_free(&unmir);
    kp_inst_list_free(out);
    return -1;
}

/* =========================================================================
 * Pure-C11 Fast-120 ONNX Protobuf Graph Trimmer (64x Lower Mask Memory)
 * ========================================================================= */

typedef struct {
    uint32_t fn;
    uint32_t wt;
    uint64_t varint_val;
    size_t val_off;
    size_t val_len;
    size_t fstart;
    size_t fend;
} kp_pb_field_t;

typedef struct {
    kp_pb_field_t *items;
    size_t len;
    size_t cap;
} kp_pb_flist_t;

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
    int err;
} kp_pb_buf_t;

static void kp_pb_buf_reserve(kp_pb_buf_t *b, size_t add) {
    if (b->err) return;
    if (add > SIZE_MAX - b->len) { b->err = 1; return; }
    size_t need = b->len + add;
    if (need <= b->cap) return;
    size_t nc = b->cap ? b->cap : 256u;
    while (nc < need) {
        if (nc > SIZE_MAX / 2u) { b->err = 1; return; }
        nc *= 2u;
    }
    uint8_t *nb = (uint8_t *)realloc(b->buf, nc);
    if (!nb) { b->err = 1; return; }
    b->buf = nb;
    b->cap = nc;
}

static void kp_pb_buf_append(kp_pb_buf_t *b, const uint8_t *src, size_t n) {
    if (b->err || n == 0u) return;
    kp_pb_buf_reserve(b, n);
    if (b->err) return;
    memcpy(b->buf + b->len, src, n);
    b->len += n;
}

static void kp_pb_buf_varint(kp_pb_buf_t *b, uint64_t v) {
    uint8_t tmp[10];
    size_t k = 0u;
    while (v >= 0x80u) {
        tmp[k++] = (uint8_t)((v & 0x7Fu) | 0x80u);
        v >>= 7;
    }
    tmp[k++] = (uint8_t)(v & 0x7Fu);
    kp_pb_buf_append(b, tmp, k);
}

static void kp_pb_buf_wrap_ld(kp_pb_buf_t *b, uint32_t fn, const uint8_t *body, size_t body_len) {
    kp_pb_buf_varint(b, ((uint64_t)fn << 3) | 2u);
    kp_pb_buf_varint(b, (uint64_t)body_len);
    kp_pb_buf_append(b, body, body_len);
}

static int kp_pb_read_varint(const uint8_t *buf, size_t end, size_t *pos, uint64_t *out) {
    uint64_t val = 0u;
    unsigned shift = 0u;
    size_t p = *pos;
    while (p < end) {
        uint8_t byte = buf[p++];
        if (shift == 63u && byte > 1u) return -1;
        val |= ((uint64_t)(byte & 0x7Fu)) << shift;
        if ((byte & 0x80u) == 0u) {
            *pos = p;
            *out = val;
            return 0;
        }
        shift += 7u;
        if (shift >= 64u) return -1;
    }
    return -1;
}

static int kp_pb_parse_fields(const uint8_t *buf, size_t start, size_t end, kp_pb_flist_t *out) {
    memset(out, 0, sizeof(*out));
    size_t pos = start;
    while (pos < end) {
        size_t fstart = pos;
        uint64_t tag = 0u;
        if (kp_pb_read_varint(buf, end, &pos, &tag) != 0) goto fail;
        uint32_t fn = (uint32_t)(tag >> 3);
        uint32_t wt = (uint32_t)(tag & 7u);
        if (fn == 0u) goto fail;

        kp_pb_field_t f;
        memset(&f, 0, sizeof(f));
        f.fn = fn;
        f.wt = wt;
        f.fstart = fstart;
        if (wt == 0u) {
            if (kp_pb_read_varint(buf, end, &pos, &f.varint_val) != 0) goto fail;
            f.fend = pos;
        } else if (wt == 1u) {
            if (end - pos < 8u) goto fail;
            f.val_off = pos; f.val_len = 8u; pos += 8u; f.fend = pos;
        } else if (wt == 2u) {
            uint64_t ln = 0u;
            if (kp_pb_read_varint(buf, end, &pos, &ln) != 0) goto fail;
            if (ln > (uint64_t)(end - pos)) goto fail;
            f.val_off = pos; f.val_len = (size_t)ln; pos += (size_t)ln; f.fend = pos;
        } else if (wt == 5u) {
            if (end - pos < 4u) goto fail;
            f.val_off = pos; f.val_len = 4u; pos += 4u; f.fend = pos;
        } else {
            goto fail;
        }

        if (out->len >= out->cap) {
            size_t nc = out->cap ? out->cap * 2u : 32u;
            if (nc > SIZE_MAX / sizeof(kp_pb_field_t)) goto fail;
            kp_pb_field_t *ni = (kp_pb_field_t *)realloc(out->items, nc * sizeof(kp_pb_field_t));
            if (!ni) goto fail;
            out->items = ni;
            out->cap = nc;
        }
        out->items[out->len++] = f;
    }
    return 0;
fail:
    free(out->items);
    memset(out, 0, sizeof(*out));
    return -1;
}

static int kp_pb_slice_eq_cstr(const uint8_t *buf, size_t off, size_t len, const char *s) {
    size_t sl = strlen(s);
    return len == sl && memcmp(buf + off, s, sl) == 0;
}

static int kp_pb_slice_eq(const uint8_t *buf, size_t o1, size_t l1, size_t o2, size_t l2) {
    return l1 == l2 && (l1 == 0u || memcmp(buf + o1, buf + o2, l1) == 0);
}

typedef struct {
    int is_node;
    size_t op_off, op_len;
    size_t in_off[16], in_len[16];
    int n_in;
    size_t out_off[8], out_len[8];
    int n_out;
} kp_onnx_node_meta_t;

static int kp_pb_node_has_str(
    const uint8_t *buf, const size_t *offs, const size_t *lens, int n, size_t toff, size_t tlen
) {
    for (int i = 0; i < n; i++) {
        if (kp_pb_slice_eq(buf, offs[i], lens[i], toff, tlen)) return 1;
    }
    return 0;
}

static int kp_pb_rewrite_masks_value_info(
    const uint8_t *vi, size_t vi_len, kp_pb_buf_t *dst_graph, int *did_rewrite
) {
    *did_rewrite = 0;
    kp_pb_flist_t vf;
    if (kp_pb_parse_fields(vi, 0u, vi_len, &vf) != 0) return -1;
    int is_masks = 0;
    for (size_t i = 0; i < vf.len; i++) {
        if (vf.items[i].fn == 1u && vf.items[i].wt == 2u
            && kp_pb_slice_eq_cstr(vi, vf.items[i].val_off, vf.items[i].val_len, "masks")) {
            is_masks = 1;
            break;
        }
    }
    if (!is_masks) { free(vf.items); return 0; }

    kp_pb_buf_t out_vi = {0};
    for (size_t i = 0; i < vf.len && !out_vi.err; i++) {
        const kp_pb_field_t *f = &vf.items[i];
        if (f->fn == 2u && f->wt == 2u) {
            kp_pb_flist_t tp;
            if (kp_pb_parse_fields(vi, f->val_off, f->val_off + f->val_len, &tp) != 0) {
                free(vf.items); free(out_vi.buf); return -1;
            }
            kp_pb_buf_t tp_b = {0};
            for (size_t j = 0; j < tp.len && !tp_b.err; j++) {
                const kp_pb_field_t *tf = &tp.items[j];
                if (tf->fn == 1u && tf->wt == 2u) {
                    kp_pb_flist_t ttp;
                    if (kp_pb_parse_fields(vi, tf->val_off, tf->val_off + tf->val_len, &ttp) != 0) {
                        free(tp.items); free(tp_b.buf); free(vf.items); free(out_vi.buf); return -1;
                    }
                    kp_pb_buf_t ttp_b = {0};
                    for (size_t k = 0; k < ttp.len && !ttp_b.err; k++) {
                        const kp_pb_field_t *ttf = &ttp.items[k];
                        if (ttf->fn == 2u && ttf->wt == 2u) {
                            kp_pb_flist_t shp;
                            if (kp_pb_parse_fields(vi, ttf->val_off, ttf->val_off + ttf->val_len, &shp) != 0) {
                                free(ttp.items); free(ttp_b.buf); free(tp.items); free(tp_b.buf);
                                free(vf.items); free(out_vi.buf); return -1;
                            }
                            kp_pb_buf_t shp_b = {0};
                            for (size_t d = 0; d < shp.len && !shp_b.err; d++) {
                                const kp_pb_field_t *df = &shp.items[d];
                                int replaced_dim = 0;
                                if (df->fn == 1u && df->wt == 2u) {
                                    kp_pb_flist_t dimf;
                                    if (kp_pb_parse_fields(vi, df->val_off, df->val_off + df->val_len, &dimf) == 0) {
                                        for (size_t q = 0; q < dimf.len; q++) {
                                            if (dimf.items[q].fn == 1u && dimf.items[q].wt == 0u
                                                && dimf.items[q].varint_val == (uint64_t)KP_RTM_INPUT_SIZE) {
                                                kp_pb_buf_t db = {0};
                                                uint8_t tag8 = 0x08u;
                                                kp_pb_buf_append(&db, &tag8, 1u);
                                                kp_pb_buf_varint(&db, (uint64_t)(KP_RTM_INPUT_SIZE / 8));
                                                if (!db.err) kp_pb_buf_wrap_ld(&shp_b, 1u, db.buf, db.len);
                                                else shp_b.err = 1;
                                                free(db.buf);
                                                replaced_dim = 1;
                                                break;
                                            }
                                        }
                                        free(dimf.items);
                                    }
                                }
                                if (!replaced_dim) kp_pb_buf_append(&shp_b, vi + df->fstart, df->fend - df->fstart);
                            }
                            free(shp.items);
                            if (!shp_b.err) kp_pb_buf_wrap_ld(&ttp_b, 2u, shp_b.buf, shp_b.len);
                            else ttp_b.err = 1;
                            free(shp_b.buf);
                        } else {
                            kp_pb_buf_append(&ttp_b, vi + ttf->fstart, ttf->fend - ttf->fstart);
                        }
                    }
                    free(ttp.items);
                    if (!ttp_b.err) kp_pb_buf_wrap_ld(&tp_b, 1u, ttp_b.buf, ttp_b.len);
                    else tp_b.err = 1;
                    free(ttp_b.buf);
                } else {
                    kp_pb_buf_append(&tp_b, vi + tf->fstart, tf->fend - tf->fstart);
                }
            }
            free(tp.items);
            if (!tp_b.err) kp_pb_buf_wrap_ld(&out_vi, 2u, tp_b.buf, tp_b.len);
            else out_vi.err = 1;
            free(tp_b.buf);
        } else {
            kp_pb_buf_append(&out_vi, vi + f->fstart, f->fend - f->fstart);
        }
    }
    free(vf.items);
    if (out_vi.err) { free(out_vi.buf); return -1; }
    kp_pb_buf_wrap_ld(dst_graph, 12u, out_vi.buf, out_vi.len);
    free(out_vi.buf);
    *did_rewrite = 1;
    return dst_graph->err ? -1 : 0;
}

KP_API int kp_rtmdet_rewrite_fast120_onnx(
    const uint8_t *in_bytes,
    size_t in_len,
    uint8_t **out_bytes,
    size_t *out_len,
    int *out_patched
) {
    if (!in_bytes || !out_bytes || !out_len || !out_patched) return -1;
    *out_bytes = NULL;
    *out_len = 0u;
    *out_patched = 0;
    if (in_len < 16u) return 0;

    kp_pb_flist_t top;
    if (kp_pb_parse_fields(in_bytes, 0u, in_len, &top) != 0) return 0;

    size_t graph_idx = SIZE_MAX;
    for (size_t i = 0; i < top.len; i++) {
        if (top.items[i].fn == 7u && top.items[i].wt == 2u) {
            graph_idx = i;
            break;
        }
    }
    if (graph_idx == SIZE_MAX) { free(top.items); return 0; }

    const kp_pb_field_t *gf_top = &top.items[graph_idx];
    kp_pb_flist_t gf;
    if (kp_pb_parse_fields(in_bytes, gf_top->val_off, gf_top->val_off + gf_top->val_len, &gf) != 0) {
        free(top.items);
        return 0;
    }

    kp_onnx_node_meta_t *meta = (kp_onnx_node_meta_t *)calloc(gf.len ? gf.len : 1u, sizeof(kp_onnx_node_meta_t));
    if (!meta) { free(gf.items); free(top.items); return -1; }

    for (size_t i = 0; i < gf.len; i++) {
        if (gf.items[i].fn != 1u || gf.items[i].wt != 2u) continue;
        kp_pb_flist_t nf;
        if (kp_pb_parse_fields(in_bytes, gf.items[i].val_off, gf.items[i].val_off + gf.items[i].val_len, &nf) != 0) {
            free(meta); free(gf.items); free(top.items); return 0;
        }
        meta[i].is_node = 1;
        for (size_t k = 0; k < nf.len; k++) {
            const kp_pb_field_t *f = &nf.items[k];
            if (f->wt != 2u) continue;
            if (f->fn == 1u && meta[i].n_in < 16) {
                meta[i].in_off[meta[i].n_in] = f->val_off;
                meta[i].in_len[meta[i].n_in] = f->val_len;
                meta[i].n_in++;
            } else if (f->fn == 2u && meta[i].n_out < 8) {
                meta[i].out_off[meta[i].n_out] = f->val_off;
                meta[i].out_len[meta[i].n_out] = f->val_len;
                meta[i].n_out++;
            } else if (f->fn == 4u) {
                meta[i].op_off = f->val_off;
                meta[i].op_len = f->val_len;
            }
        }
        free(nf.items);
    }

    size_t sig_idx = SIZE_MAX, res_idx = SIZE_MAX, reshape_idx = SIZE_MAX, const_idx = SIZE_MAX;
    size_t res_out_off = 0u, res_out_len = 0u;
    size_t rsh_out_off = 0u, rsh_out_len = 0u;
    size_t cst_out_off = 0u, cst_out_len = 0u;

    for (size_t i = 0; i < gf.len; i++) {
        if (!meta[i].is_node || !kp_pb_slice_eq_cstr(in_bytes, meta[i].op_off, meta[i].op_len, "Sigmoid")) continue;
        for (int o = 0; o < meta[i].n_out; o++) {
            if (kp_pb_slice_eq_cstr(in_bytes, meta[i].out_off[o], meta[i].out_len[o], "masks") && meta[i].n_in >= 1) {
                sig_idx = i;
                res_out_off = meta[i].in_off[0];
                res_out_len = meta[i].in_len[0];
            }
        }
    }
    if (sig_idx == SIZE_MAX || res_out_len == 0u) goto no_match;

    for (size_t i = 0; i < gf.len; i++) {
        if (!meta[i].is_node || !kp_pb_slice_eq_cstr(in_bytes, meta[i].op_off, meta[i].op_len, "Resize")) continue;
        if (kp_pb_node_has_str(in_bytes, meta[i].out_off, meta[i].out_len, meta[i].n_out, res_out_off, res_out_len)
            && meta[i].n_in >= 1) {
            res_idx = i;
            rsh_out_off = meta[i].in_off[0];
            rsh_out_len = meta[i].in_len[0];
            for (int k = 1; k < meta[i].n_in; k++) {
                if (meta[i].in_len[k] > 0u
                    && !kp_pb_slice_eq(in_bytes, meta[i].in_off[k], meta[i].in_len[k], rsh_out_off, rsh_out_len)) {
                    cst_out_off = meta[i].in_off[k];
                    cst_out_len = meta[i].in_len[k];
                    break;
                }
            }
        }
    }
    if (res_idx == SIZE_MAX || rsh_out_len == 0u) goto no_match;

    for (size_t i = 0; i < gf.len; i++) {
        if (!meta[i].is_node) continue;
        if (kp_pb_slice_eq_cstr(in_bytes, meta[i].op_off, meta[i].op_len, "Reshape")
            && kp_pb_node_has_str(in_bytes, meta[i].out_off, meta[i].out_len, meta[i].n_out, rsh_out_off, rsh_out_len)) {
            reshape_idx = i;
        }
        if (cst_out_len > 0u && kp_pb_slice_eq_cstr(in_bytes, meta[i].op_off, meta[i].op_len, "Constant")
            && kp_pb_node_has_str(in_bytes, meta[i].out_off, meta[i].out_len, meta[i].n_out, cst_out_off, cst_out_len)) {
            const_idx = i;
        }
    }
    if (reshape_idx == SIZE_MAX) goto no_match;

    /* Ensure `rsh_out` has no other consumers before dropping Resize+Sigmoid tail */
    for (size_t i = 0; i < gf.len; i++) {
        if (!meta[i].is_node || i == res_idx || i == sig_idx) continue;
        if (kp_pb_node_has_str(in_bytes, meta[i].in_off, meta[i].in_len, meta[i].n_in, rsh_out_off, rsh_out_len)) {
            goto no_match;
        }
        if (cst_out_len > 0u
            && kp_pb_node_has_str(in_bytes, meta[i].in_off, meta[i].in_len, meta[i].n_in, cst_out_off, cst_out_len)) {
            const_idx = SIZE_MAX;
        }
    }

    /* Rebuild Reshape node redirecting its output to "masks" */
    kp_pb_flist_t rsh_f;
    if (kp_pb_parse_fields(in_bytes, gf.items[reshape_idx].val_off,
                           gf.items[reshape_idx].val_off + gf.items[reshape_idx].val_len, &rsh_f) != 0) {
        goto no_match;
    }
    kp_pb_buf_t new_rsh = {0};
    for (size_t k = 0; k < rsh_f.len && !new_rsh.err; k++) {
        const kp_pb_field_t *f = &rsh_f.items[k];
        if (f->fn == 2u && f->wt == 2u && kp_pb_slice_eq(in_bytes, f->val_off, f->val_len, rsh_out_off, rsh_out_len)) {
            kp_pb_buf_wrap_ld(&new_rsh, 2u, (const uint8_t *)"masks", 5u);
        } else {
            kp_pb_buf_append(&new_rsh, in_bytes + f->fstart, f->fend - f->fstart);
        }
    }
    free(rsh_f.items);
    if (new_rsh.err) { free(new_rsh.buf); free(meta); free(gf.items); free(top.items); return -1; }

    kp_pb_buf_t new_graph = {0};
    for (size_t i = 0; i < gf.len && !new_graph.err; i++) {
        if (i == sig_idx || i == res_idx || i == const_idx) continue;
        if (i == reshape_idx) {
            kp_pb_buf_wrap_ld(&new_graph, 1u, new_rsh.buf, new_rsh.len);
        } else if (gf.items[i].fn == 12u && gf.items[i].wt == 2u) {
            int did_rw = 0;
            if (kp_pb_rewrite_masks_value_info(
                    in_bytes + gf.items[i].val_off, gf.items[i].val_len, &new_graph, &did_rw) != 0) {
                free(new_rsh.buf); free(new_graph.buf); free(meta); free(gf.items); free(top.items); return -1;
            }
            if (!did_rw) {
                kp_pb_buf_append(&new_graph, in_bytes + gf.items[i].fstart, gf.items[i].fend - gf.items[i].fstart);
            }
        } else {
            kp_pb_buf_append(&new_graph, in_bytes + gf.items[i].fstart, gf.items[i].fend - gf.items[i].fstart);
        }
    }
    free(new_rsh.buf);
    if (new_graph.err) { free(new_graph.buf); free(meta); free(gf.items); free(top.items); return -1; }

    kp_pb_buf_t new_top = {0};
    for (size_t i = 0; i < top.len && !new_top.err; i++) {
        if (i == graph_idx) {
            kp_pb_buf_wrap_ld(&new_top, 7u, new_graph.buf, new_graph.len);
        } else {
            kp_pb_buf_append(&new_top, in_bytes + top.items[i].fstart, top.items[i].fend - top.items[i].fstart);
        }
    }
    free(new_graph.buf);
    free(meta);
    free(gf.items);
    free(top.items);
    if (new_top.err || !new_top.buf) { free(new_top.buf); return -1; }

    *out_bytes = new_top.buf;
    *out_len = new_top.len;
    *out_patched = 1;
    return 0;

no_match:
    free(meta);
    free(gf.items);
    free(top.items);
    return 0;
}

/* =========================================================================
 * Dynamic Backend Loading (OpenVINO Fast-120 & Portable ONNX Runtime Fast-120)
 * ========================================================================= */

typedef void *(*kp_ov_create_fn)(const char *, const char *, const char *, int, char *, size_t);
typedef void *(*kp_ort_create_mem_fn)(const uint8_t *, size_t, int, const char *, int, char *, size_t);
typedef int (*kp_ml_infer_one_fn)(void *, const float *, kp_rtmdet_raw_t *);
typedef int (*kp_ml_infer_pair_fn)(void *, const float *, const float *, kp_rtmdet_raw_t *, kp_rtmdet_raw_t *);
typedef void (*kp_ml_destroy_fn)(void *);

struct kp_rtmdet_t {
    void *dl_handle;
    void *ov_handle;
    kp_ml_infer_one_fn ov_one;
    kp_ml_infer_pair_fn ov_pair;
    kp_ml_destroy_fn ov_destroy;

    kp_rtmdet_mock_infer_fn mock_fn;
    void *mock_ctx;
    pthread_mutex_t mock_mu;
    int has_mock_mu;

    int d1_tta;
    float panel_conf;
    float balloon_conf;
    float text_conf;
    char device_name[64];
    char cache_id[96];
};

static int resolve_model_path(const char *model_path, char *out, size_t cap) {
    struct stat st;
    if (model_path && model_path[0]) {
        if (stat(model_path, &st) == 0 && S_ISREG(st.st_mode)) {
            snprintf(out, cap, "%s", model_path);
            return 0;
        }
        return -1;
    }
    const char *env_m = getenv("KOMAPRESS_HYBRID_MODEL");
    if (env_m && env_m[0] && stat(env_m, &st) == 0 && S_ISREG(st.st_mode)) {
        snprintf(out, cap, "%s", env_m);
        return 0;
    }
    const char *env_d = getenv("KOMAPRESS_MODEL_DIR");
    if (env_d && env_d[0]) {
        snprintf(out, cap, "%s/%s", env_d, KOMAPRESS_DEFAULT_MODEL_FILENAME);
        if (stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
    }
    const char *usr_share = "/usr/local/share/komapress/models/" KOMAPRESS_DEFAULT_MODEL_FILENAME;
    if (stat(usr_share, &st) == 0 && S_ISREG(st.st_mode)) {
        snprintf(out, cap, "%s", usr_share);
        return 0;
    }
    const char *home = getenv("HOME");
    if (home && home[0]) {
        snprintf(out, cap, "%s/.cache/komapress/models/%s", home, KOMAPRESS_DEFAULT_MODEL_FILENAME);
        if (stat(out, &st) == 0 && S_ISREG(st.st_mode)) return 0;
    }
    return -1;
}

#ifdef __APPLE__
#define KP_OV_SHLIB_NAME  "libkomapress_ov.dylib"
#define KP_ORT_SHLIB_NAME "libkomapress_ort.dylib"
#else
#define KP_OV_SHLIB_NAME  "libkomapress_ov.so"
#define KP_ORT_SHLIB_NAME "libkomapress_ort.so"
#endif

static void *dlopen_backend_lib(const char *env_var, const char *shlib_name) {
    /* Resolve strictly via explicit env, sibling directory of libkomapress (dladdr),
     * or trusted system library paths — never current working directory ("./")! */
    const char *env_lib = env_var ? getenv(env_var) : NULL;
    if (env_lib && env_lib[0]) {
        void *h = dlopen(env_lib, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    Dl_info dli;
    if (dladdr((void *)(uintptr_t)dlopen_backend_lib, &dli) != 0 && dli.dli_fname && dli.dli_fname[0]) {
        const char *sl = strrchr(dli.dli_fname, '/');
        if (sl) {
            char sib[1024];
            size_t dlen = (size_t)(sl - dli.dli_fname);
            if (dlen > 0 && dlen + strlen(shlib_name) + 4u < sizeof(sib)) {
                snprintf(sib, sizeof(sib), "%.*s/%s", (int)dlen, dli.dli_fname, shlib_name);
                void *h = dlopen(sib, RTLD_NOW | RTLD_LOCAL);
                if (h) return h;
            }
        }
    }
    char usr_path[256];
    snprintf(usr_path, sizeof(usr_path), "/usr/local/lib/%s", shlib_name);
    void *h = dlopen(usr_path, RTLD_NOW | RTLD_LOCAL);
    if (h) return h;
    return dlopen(shlib_name, RTLD_NOW | RTLD_LOCAL);
}

static uint8_t *read_model_file_bytes(const char *path, size_t *out_len) {
    *out_len = 0u;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0
        || (uint64_t)st.st_size > 512ULL * 1024ULL * 1024ULL) {
        fclose(fp);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)calloc(sz, 1u);
    if (!buf || fread(buf, 1u, sz, fp) != sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    *out_len = sz;
    return buf;
}

static int try_init_openvino_backend(
    kp_rtmdet_t *det, const char *resolved, const char *dev, const char *cdir, int threads
) {
    void *dl = dlopen_backend_lib("KOMAPRESS_OV_LIB", KP_OV_SHLIB_NAME);
    if (!dl) return -1;
    kp_ov_create_fn fn_create = (kp_ov_create_fn)(uintptr_t)dlsym(dl, "kp_ov_create");
    kp_ml_infer_one_fn fn_one = (kp_ml_infer_one_fn)(uintptr_t)dlsym(dl, "kp_ov_infer_one");
    kp_ml_infer_pair_fn fn_pair = (kp_ml_infer_pair_fn)(uintptr_t)dlsym(dl, "kp_ov_infer_pair");
    kp_ml_destroy_fn fn_destroy = (kp_ml_destroy_fn)(uintptr_t)dlsym(dl, "kp_ov_destroy");
    if (!fn_create || !fn_one || !fn_pair || !fn_destroy) {
        dlclose(dl);
        return -1;
    }
    void *h = fn_create(resolved, dev, cdir, (threads > 0) ? threads : 4, det->device_name, sizeof(det->device_name));
    if (!h) {
        dlclose(dl);
        return -1;
    }
    det->dl_handle = dl;
    det->ov_handle = h;
    det->ov_one = fn_one;
    det->ov_pair = fn_pair;
    det->ov_destroy = fn_destroy;
    return 0;
}

static int try_init_ort_backend(
    kp_rtmdet_t *det, const char *resolved, const char *dev, int threads
) {
    void *dl = dlopen_backend_lib("KOMAPRESS_ORT_LIB", KP_ORT_SHLIB_NAME);
    if (!dl) return -1;
    kp_ort_create_mem_fn fn_create_mem = (kp_ort_create_mem_fn)(uintptr_t)dlsym(dl, "kp_ort_create_mem");
    kp_ml_infer_one_fn fn_one = (kp_ml_infer_one_fn)(uintptr_t)dlsym(dl, "kp_ort_infer_one");
    kp_ml_infer_pair_fn fn_pair = (kp_ml_infer_pair_fn)(uintptr_t)dlsym(dl, "kp_ort_infer_pair");
    kp_ml_destroy_fn fn_destroy = (kp_ml_destroy_fn)(uintptr_t)dlsym(dl, "kp_ort_destroy");
    if (!fn_create_mem || !fn_one || !fn_pair || !fn_destroy) {
        dlclose(dl);
        return -1;
    }

    size_t raw_len = 0u;
    uint8_t *raw = read_model_file_bytes(resolved, &raw_len);
    if (!raw) {
        dlclose(dl);
        return -1;
    }
    uint8_t *patched = NULL;
    size_t patched_len = 0u;
    int is_fast120 = 0;
    (void)kp_rtmdet_rewrite_fast120_onnx(raw, raw_len, &patched, &patched_len, &is_fast120);

    const uint8_t *model_buf = (is_fast120 && patched) ? patched : raw;
    size_t model_len = (is_fast120 && patched) ? patched_len : raw_len;
    int mask_stride = (is_fast120 && patched) ? 8 : 1;

    void *h = fn_create_mem(
        model_buf, model_len, mask_stride, dev,
        (threads > 0) ? threads : 4, det->device_name, sizeof(det->device_name)
    );
    free(patched);
    free(raw);
    if (!h) {
        dlclose(dl);
        return -1;
    }
    det->dl_handle = dl;
    det->ov_handle = h;
    det->ov_one = fn_one;
    det->ov_pair = fn_pair;
    det->ov_destroy = fn_destroy;
    return 0;
}

KP_API kp_rtmdet_t *kp_rtmdet_create(
    const char *model_path,
    const char *device_pref,
    const char *ov_cache_dir,
    int threads,
    int d1_tta
) {
    char resolved[1024];
    if (resolve_model_path(model_path, resolved, sizeof(resolved)) != 0) return NULL;

    /* Compute SHA-256 of resolved weights (always verify official default weights; embed hash in cache ID) */
    char hex[65] = "";
    if (kp_sha256_file(resolved, hex) != 0) {
        fprintf(stderr, "[komapress] Failed to read/hash neural model '%s'\n", resolved);
        return NULL;
    }
    if (!model_path || strstr(resolved, KOMAPRESS_DEFAULT_MODEL_FILENAME) != NULL) {
        if (strcmp(hex, KOMAPRESS_DEFAULT_MODEL_SHA256) != 0) {
            fprintf(stderr, "[komapress] Neural model SHA-256 mismatch for '%s' (got %.16s...)\n", resolved, hex);
            return NULL;
        }
    }

    const char *dev = (device_pref && device_pref[0]) ? device_pref : getenv("KOMAPRESS_DEVICE");
    if (!dev || !dev[0]) dev = "AUTO";
    const char *cdir = (ov_cache_dir && ov_cache_dir[0]) ? ov_cache_dir : getenv("KOMAPRESS_OV_CACHE_DIR");
    char default_cdir[1024] = "";
    if (!cdir || !cdir[0]) {
        const char *home = getenv("HOME");
        if (home && home[0]) {
            int cn = snprintf(default_cdir, sizeof(default_cdir), "%s/.cache/komapress/ov_cache", home);
            if (cn > 0 && (size_t)cn < sizeof(default_cdir)) cdir = default_cdir;
        }
    }

    const char *be_env = getenv("KOMAPRESS_BACKEND");
    char be[32] = "auto";
    if (be_env && be_env[0]) {
        size_t n = strlen(be_env);
        if (n >= sizeof(be)) n = sizeof(be) - 1u;
        for (size_t i = 0; i < n; i++) be[i] = (char)tolower((unsigned char)be_env[i]);
        be[n] = '\0';
    }

    kp_rtmdet_t *det = (kp_rtmdet_t *)calloc(1u, sizeof(kp_rtmdet_t));
    if (!det) return NULL;
    det->d1_tta = d1_tta ? 1 : 0;
    det->panel_conf = 0.38f;
    det->balloon_conf = 0.35f;
    det->text_conf = 0.32f;

    int ok = -1;
    if (strcmp(be, "ort") == 0 || strcmp(be, "onnxruntime") == 0) {
        ok = try_init_ort_backend(det, resolved, dev, threads);
    } else if (strcmp(be, "openvino") == 0 || strcmp(be, "ov") == 0) {
        ok = try_init_openvino_backend(det, resolved, dev, cdir, threads);
    } else {
        ok = try_init_openvino_backend(det, resolved, dev, cdir, threads);
        if (ok != 0) ok = try_init_ort_backend(det, resolved, dev, threads);
    }
    if (ok != 0) {
        free(det);
        return NULL;
    }
    snprintf(det->cache_id, sizeof(det->cache_id), "%s:tta%d:%.16s", det->device_name, det->d1_tta, hex);
    return det;
}

KP_API kp_rtmdet_t *kp_rtmdet_create_mock(
    kp_rtmdet_mock_infer_fn infer_fn,
    void *user_ctx,
    int d1_tta
) {
    if (!infer_fn) return NULL;
    kp_rtmdet_t *det = (kp_rtmdet_t *)calloc(1u, sizeof(kp_rtmdet_t));
    if (!det) return NULL;
    det->mock_fn = infer_fn;
    det->mock_ctx = user_ctx;
    pthread_mutex_init(&det->mock_mu, NULL);
    det->has_mock_mu = 1;
    det->d1_tta = d1_tta ? 1 : 0;
    det->panel_conf = 0.38f;
    det->balloon_conf = 0.35f;
    det->text_conf = 0.32f;
    snprintf(det->device_name, sizeof(det->device_name), "Mock");
    snprintf(det->cache_id, sizeof(det->cache_id), "Mock:tta%d", det->d1_tta);
    return det;
}

KP_API const char *kp_rtmdet_device_name(const kp_rtmdet_t *det) {
    return det ? det->device_name : "None";
}

const char *kp_rtmdet_cache_id(const kp_rtmdet_t *det) {
    if (!det) return "Symbolic";
    return det->cache_id[0] ? det->cache_id : det->device_name;
}

KP_API void kp_rtmdet_destroy(kp_rtmdet_t *det) {
    if (!det) return;
    if (det->has_mock_mu) pthread_mutex_destroy(&det->mock_mu);
    if (det->ov_handle && det->ov_destroy) det->ov_destroy(det->ov_handle);
    if (det->dl_handle) dlclose(det->dl_handle);
    free(det);
}

static int quantize_masks_u8(
    const kp_inst_list_t *list, int nw, int nh,
    uint8_t **out_masks, float **out_confs, int *out_n
) {
    *out_masks = NULL;
    *out_confs = NULL;
    *out_n = 0;
    int cnt = 0;
    for (int i = 0; i < list->len; i++) if (list->items[i].mask) cnt++;
    if (cnt == 0) return 0;
    size_t plane = (size_t)nw * (size_t)nh;
    uint8_t *ms = (uint8_t *)kp_malloc_n((size_t)cnt, plane);
    float *cf = (float *)kp_malloc_n((size_t)cnt, sizeof(float));
    if (!ms || !cf) { free(ms); free(cf); return -1; }
    int k = 0;
    for (int i = 0; i < list->len; i++) {
        const kp_inst_t *it = &list->items[i];
        if (!it->mask) continue;
        cf[k] = it->score;
        uint8_t *dst = ms + (size_t)k * plane;
        for (size_t p = 0; p < plane; p++) {
            float v = it->mask[p] * 255.0f;
            int iv = kp_round_half_even_d((double)v);
            dst[p] = (uint8_t)kp_clamp_i(iv, 0, 255);
        }
        k++;
    }
    *out_masks = ms;
    *out_confs = cf;
    *out_n = cnt;
    return 0;
}

KP_API int kp_rtmdet_detect_u8(
    kp_rtmdet_t *det,
    const uint8_t *gray,
    int w,
    int h,
    int rtl,
    int target_w,
    int target_h,
    int diagonal_panels,
    int split_wide_panels,
    kp_region_list_t *out_regions,
    int *out_bg
) {
    if (!det || !gray || !out_regions || !valid_dims(w, h)) return -1;
    int bg = infer_canvas_bg_u8(gray, w, h);
    if (out_bg) *out_bg = bg;
    if (w < 64 || h < 64) {
        return kp_hybrid_arbitrate_u8(gray, w, h, NULL, bg, rtl, target_w, target_h,
                                      diagonal_panels, split_wide_panels, out_regions, out_bg);
    }

    size_t t_elems = 3u * (size_t)KP_RTM_INPUT_SIZE * (size_t)KP_RTM_INPUT_SIZE;
    float *t_orig = (float *)malloc(t_elems * sizeof(float));
    if (!t_orig) return -1;
    int nw = 0, nh = 0, px = 0, py = 0;
    if (kp_rtmdet_letterbox_d1_f32(gray, w, h, KP_RTM_INPUT_SIZE, t_orig, &nw, &nh, &px, &py) != 0) {
        free(t_orig);
        return -1;
    }

    kp_inst_list_t p_final = {0}, b_final = {0}, t_final = {0};
    kp_rtmdet_raw_t raw1 = {0}, raw2 = {0};
    kp_inst_list_t cls1[4] = {{0}}, cls2[4] = {{0}};
    int rc = 0;

    if (!det->d1_tta) {
        if (det->mock_fn) {
            pthread_mutex_lock(&det->mock_mu);
            rc = det->mock_fn(t_orig, det->mock_ctx, &raw1);
            pthread_mutex_unlock(&det->mock_mu);
        } else {
            rc = det->ov_one(det->ov_handle, t_orig, &raw1);
        }
        free(t_orig);
        if (rc != 0) {
            kp_rtmdet_raw_free(&raw1);
            if (!det->mock_fn) {
                /* Graceful symbolic fallback on transient hardware/OpenVINO runtime error */
                return kp_hybrid_arbitrate_u8(gray, w, h, NULL, bg, rtl, target_w, target_h,
                                              diagonal_panels, split_wide_panels, out_regions, out_bg);
            }
            return -1;
        }
        rc = parse_raw_instances(&raw1, nw, nh, px, py, det->panel_conf, det->balloon_conf, det->text_conf, cls1);
        kp_rtmdet_raw_free(&raw1);
        if (rc != 0) goto cleanup;
        kp_inst_list_move(&p_final, &cls1[1]);
        kp_inst_list_move(&b_final, &cls1[0]);
        kp_inst_list_move(&t_final, &cls1[2]);
        for (int i = 0; i < cls1[3].len; i++) {
            kp_inst_t it = cls1[3].items[i];
            it.mask = NULL;
            if (kp_inst_list_push(&t_final, it) != 0) { rc = -1; goto cleanup; }
        }
    } else {
        uint8_t *mir_g = (uint8_t *)malloc((size_t)w * (size_t)h);
        float *t_mir = (float *)malloc(t_elems * sizeof(float));
        if (!mir_g || !t_mir) { free(mir_g); free(t_mir); free(t_orig); return -1; }
        for (int y = 0; y < h; y++) {
            const uint8_t *sr = gray + (size_t)y * (size_t)w;
            uint8_t *dr = mir_g + (size_t)y * (size_t)w;
            for (int x = 0; x < w; x++) dr[w - 1 - x] = sr[x];
        }
        int nw2 = 0, nh2 = 0, px2 = 0, py2 = 0;
        rc = kp_rtmdet_letterbox_d1_f32(mir_g, w, h, KP_RTM_INPUT_SIZE, t_mir, &nw2, &nh2, &px2, &py2);
        free(mir_g);
        if (rc == 0) {
            if (det->mock_fn) {
                pthread_mutex_lock(&det->mock_mu);
                rc = det->mock_fn(t_orig, det->mock_ctx, &raw1);
                if (rc == 0) rc = det->mock_fn(t_mir, det->mock_ctx, &raw2);
                pthread_mutex_unlock(&det->mock_mu);
            } else {
                rc = det->ov_pair(det->ov_handle, t_orig, t_mir, &raw1, &raw2);
            }
        }
        free(t_orig); free(t_mir);
        if (rc != 0) {
            kp_rtmdet_raw_free(&raw1); kp_rtmdet_raw_free(&raw2);
            if (!det->mock_fn) {
                return kp_hybrid_arbitrate_u8(gray, w, h, NULL, bg, rtl, target_w, target_h,
                                              diagonal_panels, split_wide_panels, out_regions, out_bg);
            }
            return -1;
        }
        rc = parse_raw_instances(&raw1, nw, nh, px, py, det->panel_conf, det->balloon_conf, det->text_conf, cls1);
        if (rc == 0) rc = parse_raw_instances(&raw2, nw, nh, px, py, det->panel_conf, det->balloon_conf, det->text_conf, cls2);
        kp_rtmdet_raw_free(&raw1); kp_rtmdet_raw_free(&raw2);
        if (rc != 0) goto cleanup;

        if (fuse_d1_instances(&cls1[1], &cls2[1], nw, nh, rtl, 0.55f, &p_final) != 0) { rc = -1; goto cleanup; }
        if (fuse_d1_instances(&cls1[0], &cls2[0], nw, nh, rtl, 0.48f, &b_final) != 0) { rc = -1; goto cleanup; }
        kp_inst_list_t t2 = {0}, t3 = {0};
        if (fuse_d1_instances(&cls1[2], &cls2[2], nw, nh, rtl, 0.45f, &t2) != 0
            || fuse_d1_instances(&cls1[3], &cls2[3], nw, nh, rtl, 0.45f, &t3) != 0) {
            kp_inst_list_free(&t2); kp_inst_list_free(&t3);
            rc = -1; goto cleanup;
        }
        kp_inst_list_move(&t_final, &t2);
        for (int i = 0; i < t3.len; i++) {
            kp_inst_t it = t3.items[i]; it.mask = NULL;
            if (kp_inst_list_push(&t_final, it) != 0) { kp_inst_list_free(&t3); rc = -1; goto cleanup; }
        }
        kp_inst_list_free(&t3);
    }

    uint8_t *p_masks = NULL, *b_masks = NULL;
    float *p_confs = NULL, *b_confs = NULL;
    int n_p = 0, n_b = 0;
    if (quantize_masks_u8(&p_final, nw, nh, &p_masks, &p_confs, &n_p) != 0
        || quantize_masks_u8(&b_final, nw, nh, &b_masks, &b_confs, &n_b) != 0) {
        free(p_masks); free(p_confs); free(b_masks); free(b_confs);
        rc = -1;
        goto cleanup;
    }

    int *t_boxes = (t_final.len > 0) ? (int *)kp_malloc_n((size_t)t_final.len * 4u, sizeof(int)) : NULL;
    if (t_final.len > 0 && !t_boxes) {
        free(p_masks); free(p_confs); free(b_masks); free(b_confs);
        rc = -1;
        goto cleanup;
    }
    int n_t = 0;
    if (t_boxes) {
        double sx = (double)w / (double)nw, sy = (double)h / (double)nh;
        for (int i = 0; i < t_final.len; i++) {
            const kp_inst_t *it = &t_final.items[i];
            int tx0 = kp_clamp_i(kp_round_half_even_d((double)it->x0 * sx), 0, w - 1);
            int tx1 = kp_clamp_i(w - kp_round_half_even_d((double)w - (double)it->x1 * sx), 1, w);
            if (tx1 <= tx0) {
                if (tx0 + 1 <= w) tx1 = tx0 + 1;
                else { tx0 = w - 1; tx1 = w; }
            }
            int ty0 = kp_clamp_i(kp_round_half_even_d((double)it->y0 * sy), 0, h - 1);
            int ty1 = kp_clamp_i(h - kp_round_half_even_d((double)h - (double)it->y1 * sy), 1, h);
            if (ty1 <= ty0) {
                if (ty0 + 1 <= h) ty1 = ty0 + 1;
                else { ty0 = h - 1; ty1 = h; }
            }
            t_boxes[n_t * 4 + 0] = tx0; t_boxes[n_t * 4 + 1] = ty0;
            t_boxes[n_t * 4 + 2] = tx1; t_boxes[n_t * 4 + 3] = ty1;
            n_t++;
        }
    }

    kp_region_list_t ml_regs = {0};
    if (n_p >= 2 && p_masks && p_confs) {
        rc = kp_segment_ml_masks_u8(gray, w, h, p_masks, p_confs, n_p, b_masks, b_confs, n_b,
                                    t_boxes, n_t, nw, nh, bg, rtl, &ml_regs);
    }
    free(p_masks); free(p_confs); free(b_masks); free(b_confs); free(t_boxes);

    if (rc == 0) {
        rc = kp_hybrid_arbitrate_u8(gray, w, h, &ml_regs, bg, rtl, target_w, target_h,
                                    diagonal_panels, split_wide_panels, out_regions, out_bg);
    }
    kp_region_list_free(&ml_regs);

cleanup:
    for (int c = 0; c < 4; c++) { kp_inst_list_free(&cls1[c]); kp_inst_list_free(&cls2[c]); }
    kp_inst_list_free(&p_final); kp_inst_list_free(&b_final); kp_inst_list_free(&t_final);
    return rc;
}
