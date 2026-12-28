/*
 * Komapress Native Host Neural Engine: RTMDet-Ins-960 (Apache-2.0) + C11 Variational TV-L1.
 *
 * Pure C11 runtime supporting:
 *   1. OpenVINO Fast-120 backend (dynamically loaded `libkomapress_ov.so`):
 *      Intel NPU (NPU_TURBO + cached blobs) -> Intel iGPU -> CPU.
 *   2. Built-in FIPS-180-4 SHA-256 weight integrity verification.
 *   3. Exact 16px-aligned D1-symmetric letterboxing, half-pixel bilinear logit upsampling,
 *      D1 mirror-equivariant TTA instance fusion, freestanding `kp_segment_ml_masks_u8`,
 *      and single-source `kp_hybrid_arbitrate_u8` symbolic safety gate.
 */
#define _GNU_SOURCE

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
 * Dynamic Backend Loading (OpenVINO Fast-120 via `libkomapress_ov.so`)
 * ========================================================================= */

typedef void *(*kp_ov_create_fn)(const char *, const char *, const char *, int, char *, size_t);
typedef int (*kp_ov_infer_one_fn)(void *, const float *, kp_rtmdet_raw_t *);
typedef int (*kp_ov_infer_pair_fn)(void *, const float *, const float *, kp_rtmdet_raw_t *, kp_rtmdet_raw_t *);
typedef void (*kp_ov_destroy_fn)(void *);

struct kp_rtmdet_t {
    void *dl_handle;
    void *ov_handle;
    kp_ov_infer_one_fn ov_one;
    kp_ov_infer_pair_fn ov_pair;
    kp_ov_destroy_fn ov_destroy;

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

static void *dlopen_ov_backend(void) {
    /* Resolve strictly via explicit env, sibling directory of libkomapress.so (dladdr),
     * or trusted system library paths — never current working directory ("./")! */
    const char *env_ov = getenv("KOMAPRESS_OV_LIB");
    if (env_ov && env_ov[0]) {
        void *h = dlopen(env_ov, RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
#ifdef __APPLE__
#define KP_OV_SHLIB_NAME "libkomapress_ov.dylib"
#else
#define KP_OV_SHLIB_NAME "libkomapress_ov.so"
#endif

    Dl_info dli;
    if (dladdr((void *)(uintptr_t)dlopen_ov_backend, &dli) != 0 && dli.dli_fname && dli.dli_fname[0]) {
        const char *sl = strrchr(dli.dli_fname, '/');
        if (sl) {
            char sib[1024];
            size_t dlen = (size_t)(sl - dli.dli_fname);
            if (dlen > 0 && dlen + sizeof(KP_OV_SHLIB_NAME) + 4u < sizeof(sib)) {
                snprintf(sib, sizeof(sib), "%.*s/" KP_OV_SHLIB_NAME, (int)dlen, dli.dli_fname);
                void *h = dlopen(sib, RTLD_NOW | RTLD_LOCAL);
                if (h) return h;
            }
        }
    }
    static const char *CANDS[] = {
        "/usr/local/lib/" KP_OV_SHLIB_NAME,
        KP_OV_SHLIB_NAME,
    };
    for (size_t i = 0; i < sizeof(CANDS) / sizeof(CANDS[0]); i++) {
        void *h = dlopen(CANDS[i], RTLD_NOW | RTLD_LOCAL);
        if (h) return h;
    }
    return NULL;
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

    void *dl = dlopen_ov_backend();
    if (!dl) return NULL;
    kp_ov_create_fn fn_create = (kp_ov_create_fn)(uintptr_t)dlsym(dl, "kp_ov_create");
    kp_ov_infer_one_fn fn_one = (kp_ov_infer_one_fn)(uintptr_t)dlsym(dl, "kp_ov_infer_one");
    kp_ov_infer_pair_fn fn_pair = (kp_ov_infer_pair_fn)(uintptr_t)dlsym(dl, "kp_ov_infer_pair");
    kp_ov_destroy_fn fn_destroy = (kp_ov_destroy_fn)(uintptr_t)dlsym(dl, "kp_ov_destroy");
    if (!fn_create || !fn_one || !fn_pair || !fn_destroy) {
        dlclose(dl);
        return NULL;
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

    kp_rtmdet_t *det = (kp_rtmdet_t *)calloc(1u, sizeof(kp_rtmdet_t));
    if (!det) { dlclose(dl); return NULL; }
    det->dl_handle = dl;
    det->ov_one = fn_one;
    det->ov_pair = fn_pair;
    det->ov_destroy = fn_destroy;
    det->d1_tta = d1_tta ? 1 : 0;
    det->panel_conf = 0.38f;
    det->balloon_conf = 0.35f;
    det->text_conf = 0.32f;

    det->ov_handle = fn_create(resolved, dev, cdir, (threads > 0) ? threads : 4, det->device_name, sizeof(det->device_name));
    if (!det->ov_handle) {
        dlclose(dl);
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
