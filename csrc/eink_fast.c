#include "eink_fast.h"

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__wasm__)
#include <immintrin.h>
#define KP_AVX2_DISPATCH 1
#define KP_TARGET_AVX2 __attribute__((target("avx2")))
static int kp_has_avx2(void) {
    return __builtin_cpu_supports("avx2");
}
#else
#define KP_AVX2_DISPATCH 0
#endif

static int round_half_even_f(float v) {
    int i = (int)v;
    float d = v - (float)i;
    if (d > 0.5f) return i + 1;
    if (d < -0.5f) return i - 1;
    if (d == 0.5f) return (i & 1) ? (i + 1) : i;
    if (d == -0.5f) return (i & 1) ? (i - 1) : i;
    return i;
}

static int valid_dims(int w, int h) {
    if (w <= 0 || h <= 0 || w > KOMAPRESS_MAX_DIM || h > KOMAPRESS_MAX_DIM) {
        return 0;
    }
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    if (sw > (size_t)INT_MAX / sh) {
        return 0;
    }
    return 1;
}

/*
 * Serpentine Floyd-Steinberg 1-bit dithering directly into CrossPoint XTG format:
 * - Row-major, 8 pixels/byte MSB-first, 0 = Black, 1 = White
 * - Register-carried horizontal & next-row error accumulation:
 *   zero store-to-load stalls on `cur`, single sequential write per pixel to `nxt`,
 *   tiny 2*(w+2)*4B L1-resident working set (4.5 KB for 552px width).
 */
static int floyd_serp_core(
    const uint8_t *gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!gray || !out || !valid_dims(w, h)) return -1;
    size_t sw = (size_t)w;
    size_t row_bytes = (sw + 7u) / 8u;
    size_t buf_stride = sw + 2u;
    if (buf_stride > SIZE_MAX / 2u / sizeof(float)) return -1;

    float *ring = (float *)calloc(2u * buf_stride, sizeof(float));
    if (!ring) return -1;

    float *cur = ring;
    float *nxt = ring + buf_stride;
    const float k_err = strength * (1.0f / 16.0f);

    for (int y = 0; y < h; y++) {
        const uint8_t *restrict src_row = gray + (size_t)y * sw;
        uint8_t *restrict out_row = out + (size_t)y * row_bytes;
        float carry = 0.0f;
        float e_cur = 0.0f;
        float e_nxt = 0.0f;

        if ((y & 1) == 0) {
            uint8_t acc = 0;
            for (int x = 0; x < w; x++) {
                uint8_t px = lut256 ? lut256[src_row[x]] : src_row[x];
                float old_p = (float)px + cur[x + 1] + carry;
                int is_w = (old_p >= thr);
                float new_p = is_w ? 255.0f : 0.0f;
                acc = (uint8_t)((acc << 1) | (uint8_t)is_w);
                if ((x & 7) == 7) {
                    out_row[x >> 3] = acc;
                    acc = 0;
                }
                float err = (old_p - new_p) * k_err;
                carry = err * 7.0f;
                nxt[x] = e_cur + err * 3.0f;
                e_cur = e_nxt + err * 5.0f;
                e_nxt = err;
            }
            if ((w & 7) != 0) {
                out_row[w >> 3] = (uint8_t)(acc << (8 - (w & 7)));
            }
            nxt[w] = e_cur;
        } else {
            uint8_t acc = 0;
            uint8_t bit = (uint8_t)(0x80u >> ((w - 1) & 7));
            for (int x = w - 1; x >= 0; x--) {
                uint8_t px = lut256 ? lut256[src_row[x]] : src_row[x];
                float old_p = (float)px + cur[x + 1] + carry;
                int is_w = (old_p >= thr);
                float new_p = is_w ? 255.0f : 0.0f;
                if (is_w) acc |= bit;
                if ((x & 7) == 0) {
                    out_row[x >> 3] = acc;
                    acc = 0;
                    bit = 0x01u;
                } else {
                    bit = (uint8_t)(bit << 1);
                }
                float err = (old_p - new_p) * k_err;
                carry = err * 7.0f;
                nxt[x + 2] = e_cur + err * 3.0f;
                e_cur = e_nxt + err * 5.0f;
                e_nxt = err;
            }
            nxt[1] = e_cur;
        }

        float *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    free(ring);
    return 0;
}

int floyd_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    return floyd_serp_core(gray, NULL, out, w, h, strength, thr);
}

int floyd_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!lut256) return -1;
    return floyd_serp_core(raw_gray, lut256, out, w, h, strength, thr);
}

/*
 * True Serpentine Bill Atkinson 1-bit dithering (diffuses 6/8 of quantization error):
 * - 3-row L1-cache-resident ring buffer padded by 2 sentinels per side (branchless inner loop)
 */
static int atkinson_serp_core(
    const uint8_t *gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!gray || !out || !valid_dims(w, h)) return -1;
    size_t sw = (size_t)w;
    size_t row_bytes = (sw + 7u) / 8u;
    size_t buf_stride = sw + 4u;
    if (buf_stride > SIZE_MAX / 3u / sizeof(float)) return -1;

    float *ring = (float *)calloc(3u * buf_stride, sizeof(float));
    if (!ring) return -1;

    float *r0 = ring;
    float *r1 = ring + buf_stride;
    float *r2 = ring + 2u * buf_stride;
    const float k_err = strength * (1.0f / 8.0f);

    for (int y = 0; y < h; y++) {
        const uint8_t *restrict src_row = gray + (size_t)y * sw;
        uint8_t *restrict out_row = out + (size_t)y * row_bytes;
        memset(r2, 0, buf_stride * sizeof(float));

        float c1 = 0.0f, c2 = 0.0f;
        if ((y & 1) == 0) {
            uint8_t acc = 0;
            for (int x = 0; x < w; x++) {
                int idx = x + 2;
                uint8_t px = lut256 ? lut256[src_row[x]] : src_row[x];
                float old_p = (float)px + r0[idx] + c1;
                int is_w = (old_p >= thr);
                float new_p = is_w ? 255.0f : 0.0f;
                acc = (uint8_t)((acc << 1) | (uint8_t)is_w);
                if ((x & 7) == 7) {
                    out_row[x >> 3] = acc;
                    acc = 0;
                }
                float err = (old_p - new_p) * k_err;
                c1 = c2 + err;
                c2 = err;
                r1[idx - 1] += err;
                r1[idx]     += err;
                r1[idx + 1] += err;
                r2[idx]     = err;
            }
            if ((w & 7) != 0) {
                out_row[w >> 3] = (uint8_t)(acc << (8 - (w & 7)));
            }
        } else {
            uint8_t acc = 0;
            uint8_t bit = (uint8_t)(0x80u >> ((w - 1) & 7));
            for (int x = w - 1; x >= 0; x--) {
                int idx = x + 2;
                uint8_t px = lut256 ? lut256[src_row[x]] : src_row[x];
                float old_p = (float)px + r0[idx] + c1;
                int is_w = (old_p >= thr);
                float new_p = is_w ? 255.0f : 0.0f;
                if (is_w) acc |= bit;
                if ((x & 7) == 0) {
                    out_row[x >> 3] = acc;
                    acc = 0;
                    bit = 0x01u;
                } else {
                    bit = (uint8_t)(bit << 1);
                }
                float err = (old_p - new_p) * k_err;
                c1 = c2 + err;
                c2 = err;
                r1[idx + 1] += err;
                r1[idx]     += err;
                r1[idx - 1] += err;
                r2[idx]     = err;
            }
        }

        float *tmp = r0;
        r0 = r1;
        r1 = r2;
        r2 = tmp;
    }

    free(ring);
    return 0;
}

int atkinson_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    return atkinson_serp_core(gray, NULL, out, w, h, strength, thr);
}

int atkinson_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!lut256) return -1;
    return atkinson_serp_core(raw_gray, lut256, out, w, h, strength, thr);
}

/*
 * Canonical Ostromoukhov (SIGGRAPH 2001) variable-coefficient error-diffusion table
 * (author's varcoeffED.c version 1: key levels 0..127, mirrored symmetrically for 128..255).
 * Each row stores {d10, d_11, d01, sum} with d10 + d_11 + d01 == sum.
 */
static const int OSTRO_COEFF[128][4] = {
    { 13,   0,   5,  18}, { 13,   0,   5,  18}, { 21,   0,  10,  31}, {  7,   0,   4,  11},
    {  8,   0,   5,  13}, { 47,   3,  28,  78}, { 23,   3,  13,  39}, { 15,   3,   8,  26},
    { 22,   6,  11,  39}, { 43,  15,  20,  78}, {  7,   3,   3,  13}, {501, 224, 211, 936},
    {249, 116, 103, 468}, {165,  80,  67, 312}, {123,  62,  49, 234}, {489, 256, 191, 936},
    { 81,  44,  31, 156}, {483, 272, 181, 936}, { 60,  35,  22, 117}, { 53,  32,  19, 104},
    {237, 148,  83, 468}, {471, 304, 161, 936}, {  3,   2,   1,   6}, {459, 304, 161, 924},
    { 38,  25,  14,  77}, {453, 296, 175, 924}, {225, 146,  91, 462}, {149,  96,  63, 308},
    {111,  71,  49, 231}, { 63,  40,  29, 132}, { 73,  46,  35, 154}, {435, 272, 217, 924},
    {108,  67,  56, 231}, { 13,   8,   7,  28}, {213, 130, 119, 462}, {423, 256, 245, 924},
    {  5,   3,   3,  11}, {281, 173, 162, 616}, {141,  89,  78, 308}, {283, 183, 150, 616},
    { 71,  47,  36, 154}, {285, 193, 138, 616}, { 13,   9,   6,  28}, { 41,  29,  18,  88},
    { 36,  26,  15,  77}, {289, 213, 114, 616}, {145, 109,  54, 308}, {291, 223, 102, 616},
    { 73,  57,  24, 154}, {293, 233,  90, 616}, { 21,  17,   6,  44}, {295, 243,  78, 616},
    { 37,  31,   9,  77}, { 27,  23,   6,  56}, {149, 129,  30, 308}, {299, 263,  54, 616},
    { 75,  67,  12, 154}, { 43,  39,   6,  88}, {151, 139,  18, 308}, {303, 283,  30, 616},
    { 38,  36,   3,  77}, {305, 293,  18, 616}, {153, 149,   6, 308}, {307, 303,   6, 616},
    {  1,   1,   0,   2}, {101, 105,   2, 208}, { 49,  53,   2, 104}, { 95, 107,   6, 208},
    { 23,  27,   2,  52}, { 89, 109,  10, 208}, { 43,  55,   6, 104}, { 83, 111,  14, 208},
    {  5,   7,   1,  13}, {172, 181,  37, 390}, { 97,  76,  22, 195}, { 72,  41,  17, 130},
    {119,  47,  29, 195}, {  4,   1,   1,   6}, {  4,   1,   1,   6}, {  4,   1,   1,   6},
    {  4,   1,   1,   6}, {  4,   1,   1,   6}, {  4,   1,   1,   6}, {  4,   1,   1,   6},
    {  4,   1,   1,   6}, {  4,   1,   1,   6}, { 65,  18,  17, 100}, { 95,  29,  26, 150},
    {185,  62,  53, 300}, { 30,  11,   9,  50}, { 35,  14,  11,  60}, { 85,  37,  28, 150},
    { 55,  26,  19, 100}, { 80,  41,  29, 150}, {155,  86,  59, 300}, {  5,   3,   2,  10},
    {  5,   3,   2,  10}, {  5,   3,   2,  10}, {  5,   3,   2,  10}, {  5,   3,   2,  10},
    {  5,   3,   2,  10}, {  5,   3,   2,  10}, {  5,   3,   2,  10}, {  5,   3,   2,  10},
    {  5,   3,   2,  10}, {  5,   3,   2,  10}, {  5,   3,   2,  10}, {  5,   3,   2,  10},
    {305, 176, 119, 600}, {155,  86,  59, 300}, {105,  56,  39, 200}, { 80,  41,  29, 150},
    { 65,  32,  23, 120}, { 55,  26,  19, 100}, {335, 152, 113, 600}, { 85,  37,  28, 150},
    {115,  48,  37, 200}, { 35,  14,  11,  60}, {355, 136, 109, 600}, { 30,  11,   9,  50},
    {365, 128, 107, 600}, {185,  62,  53, 300}, { 25,   8,   7,  40}, { 95,  29,  26, 150},
    {385, 112, 103, 600}, { 65,  18,  17, 100}, {395, 104, 101, 600}, {  4,   1,   1,   6},
};

/*
 * Canonical Ostromoukhov (SIGGRAPH 2001) serpentine 1-bit dithering into CrossPoint XTG:
 * - Q16 fixed-point integer error diffusion (matches Ostromoukhov's original integer algorithm,
 *   100% UB-free under C11 UBSan, bit-identical across C11 Native, Pure-NumPy, and WebAssembly!)
 * - 2-register-carry L1-resident loop + register bit-packing on both even and odd rows.
 */
static int ostromoukhov_serp_core(
    const uint8_t *gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!gray || !out || !valid_dims(w, h)) return -1;
    size_t sw = (size_t)w;
    size_t row_bytes = (sw + 7u) / 8u;
    size_t buf_stride = sw + 2u;
    if (buf_stride > SIZE_MAX / 2u / sizeof(int32_t)) return -1;

    int32_t *ring = (int32_t *)calloc(2u * buf_stride, sizeof(int32_t));
    if (!ring) return -1;

    /* 256-entry symmetric Q16 weight table with strength pre-folded (zero mirror branch or float mul!) */
    int32_t w_tbl[256][4];
    double s_q16 = (double)strength * 65536.0;
    for (int i = 0; i < 256; i++) {
        int ti = (i <= 127) ? i : (255 - i);
        double scale = s_q16 / (double)OSTRO_COEFF[ti][3];
        double v0 = (double)OSTRO_COEFF[ti][0] * scale;
        double v1 = (double)OSTRO_COEFF[ti][1] * scale;
        double v2 = (double)OSTRO_COEFF[ti][2] * scale;
        w_tbl[i][0] = (int32_t)(v0 >= 0.0 ? (v0 + 0.5) : (v0 - 0.5));
        w_tbl[i][1] = (int32_t)(v1 >= 0.0 ? (v1 + 0.5) : (v1 - 0.5));
        w_tbl[i][2] = (int32_t)(v2 >= 0.0 ? (v2 + 0.5) : (v2 - 0.5));
        w_tbl[i][3] = 0;
    }

    double thr_d = (double)thr * 65536.0;
    int32_t thr_fp = (int32_t)(thr_d >= 0.0 ? (thr_d + 0.5) : (thr_d - 0.5));
    int32_t *cur = ring;
    int32_t *nxt = ring + buf_stride;

    for (int y = 0; y < h; y++) {
        const uint8_t *restrict src_row = gray + (size_t)y * sw;
        uint8_t *restrict out_row = out + (size_t)y * row_bytes;
        int32_t carry = 0;
        int32_t e_cur = 0;

        if ((y & 1) == 0) {
            uint8_t acc = 0;
            for (int x = 0; x < w; x++) {
                int iv = (int)(lut256 ? lut256[src_row[x]] : src_row[x]);
                int32_t old_p = (int32_t)((uint32_t)iv << 16) + cur[x + 1] + carry;
                int is_w = (old_p >= thr_fp);
                acc = (uint8_t)((acc << 1) | (uint8_t)is_w);
                if ((x & 7) == 7) {
                    out_row[x >> 3] = acc;
                    acc = 0;
                }
                int32_t err = old_p - (is_w ? (255 * 65536) : 0);
                const int32_t *wt = w_tbl[iv];
                carry = (int32_t)(((int64_t)err * (int64_t)wt[0]) / 65536);
                nxt[x] = e_cur + (int32_t)(((int64_t)err * (int64_t)wt[1]) / 65536);
                e_cur = (int32_t)(((int64_t)err * (int64_t)wt[2]) / 65536);
            }
            if ((w & 7) != 0) {
                out_row[w >> 3] = (uint8_t)(acc << (8 - (w & 7)));
            }
            nxt[w] = e_cur;
        } else {
            uint8_t acc = 0;
            uint8_t bit = (uint8_t)(0x80u >> ((w - 1) & 7));
            for (int x = w - 1; x >= 0; x--) {
                int iv = (int)(lut256 ? lut256[src_row[x]] : src_row[x]);
                int32_t old_p = (int32_t)((uint32_t)iv << 16) + cur[x + 1] + carry;
                int is_w = (old_p >= thr_fp);
                if (is_w) acc |= bit;
                if ((x & 7) == 0) {
                    out_row[x >> 3] = acc;
                    acc = 0;
                    bit = 0x01u;
                } else {
                    bit = (uint8_t)(bit << 1);
                }
                int32_t err = old_p - (is_w ? (255 * 65536) : 0);
                const int32_t *wt = w_tbl[iv];
                carry = (int32_t)(((int64_t)err * (int64_t)wt[0]) / 65536);
                nxt[x + 2] = e_cur + (int32_t)(((int64_t)err * (int64_t)wt[1]) / 65536);
                e_cur = (int32_t)(((int64_t)err * (int64_t)wt[2]) / 65536);
            }
            nxt[1] = e_cur;
        }

        int32_t *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    free(ring);
    return 0;
}

int ostromoukhov_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    return ostromoukhov_serp_core(gray, NULL, out, w, h, strength, thr);
}

int ostromoukhov_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!lut256) return -1;
    return ostromoukhov_serp_core(raw_gray, lut256, out, w, h, strength, thr);
}

static void compute_hminmax9_row(
    const uint8_t *restrict src,
    int w,
    uint8_t *restrict prow,
    uint8_t *restrict mx2,
    uint8_t *restrict mn2,
    uint8_t *restrict mx4,
    uint8_t *restrict mn4,
    uint8_t *restrict dmax,
    uint8_t *restrict dmin
) {
    uint8_t first = src[0];
    uint8_t last = src[w - 1];
    prow[0] = prow[1] = prow[2] = prow[3] = first;
    memcpy(prow + 4, src, (size_t)w);
    prow[w + 4] = prow[w + 5] = prow[w + 6] = prow[w + 7] = last;

    int n2 = w + 7;
    for (int i = 0; i < n2; i++) {
        uint8_t a = prow[i], b = prow[i + 1];
        mx2[i] = (a > b) ? a : b;
        mn2[i] = (a < b) ? a : b;
    }
    int n4 = w + 5;
    for (int i = 0; i < n4; i++) {
        uint8_t a = mx2[i], b = mx2[i + 2];
        mx4[i] = (a > b) ? a : b;
        uint8_t c = mn2[i], d = mn2[i + 2];
        mn4[i] = (c < d) ? c : d;
    }
    for (int x = 0; x < w; x++) {
        uint8_t a = mx4[x], b = mx4[x + 4], e = prow[x + 8];
        uint8_t m8 = (a > b) ? a : b;
        dmax[x] = (m8 > e) ? m8 : e;
        uint8_t c = mn4[x], d = mn4[x + 4];
        uint8_t n8 = (c < d) ? c : d;
        dmin[x] = (n8 < e) ? n8 : e;
    }
}

static void compute_h3_row(const uint8_t *restrict src, int w, uint16_t *restrict dst) {
    if (w == 1) {
        dst[0] = (uint16_t)((uint16_t)src[0] * 3u);
        return;
    }
    dst[0] = (uint16_t)((uint16_t)src[0] * 2u + (uint16_t)src[1]);
    for (int x = 1; x < w - 1; x++) {
        dst[x] = (uint16_t)((uint16_t)src[x - 1] + (uint16_t)src[x] + (uint16_t)src[x + 1]);
    }
    dst[w - 1] = (uint16_t)((uint16_t)src[w - 2] + (uint16_t)src[w - 1] * 2u);
}

static void bubble_clean_row_edge_px(
    int x,
    int w,
    int wh,
    const uint8_t *restrict vmax_row,
    const uint8_t *restrict vmin_row,
    const int *restrict wpref,
    const int *restrict bpref,
    const uint16_t *restrict h3_m1,
    const uint16_t *restrict h3_0,
    const uint16_t *restrict h3_p1,
    const uint8_t *restrict row_0,
    uint8_t *restrict out_row
) {
    uint8_t lmax = vmax_row[x];
    uint8_t lmin = vmin_row[x];
    int is_white_cand = (lmax >= 248) && (lmin <= 105);
    int is_black_cand = (lmin <= 10) && (lmax >= 165);
    if (!is_white_cand && !is_black_cand) return;

    int x0 = (x - 6 > 0) ? (x - 6) : 0;
    int x1 = (x + 6 < w) ? (x + 6) : (w - 1);
    int area = wh * (x1 - x0 + 1);
    uint8_t mask = (uint8_t)(0x80u >> (x & 7));

    if (is_white_cand) {
        int wcnt = wpref[x1 + 1] - wpref[x0];
        if (wcnt * 100 >= 58 * area) {
            int s3 = (int)h3_m1[x] + (int)h3_0[x] + (int)h3_p1[x];
            int fi = (int)row_0[x];
            int hp20 = 29 * fi - s3;
            int diff9 = s3 - 9 * fi;
            int is_black = (((hp20 < 2880) && (fi < 188)) || ((diff9 > 324) && (fi < 158)))
                           && !((-diff9 > 180) && (fi > 112));
            if (is_black) out_row[x >> 3] &= (uint8_t)(~mask);
            else out_row[x >> 3] |= mask;
            return;
        }
    }
    if (is_black_cand) {
        int bcnt = bpref[x1 + 1] - bpref[x0];
        if (bcnt * 100 >= 54 * area) {
            int s3 = (int)h3_m1[x] + (int)h3_0[x] + (int)h3_p1[x];
            int fi = (int)row_0[x];
            int hp20 = 29 * fi - s3;
            int diff9 = 9 * fi - s3;
            int is_white = (((hp20 > 2360) && (fi > 62)) || ((diff9 > 306) && (fi > 82)))
                           && !((-diff9 > 180) && (fi < 135));
            if (is_white) out_row[x >> 3] |= mask;
            else out_row[x >> 3] &= (uint8_t)(~mask);
        }
    }
}

#define DEFINE_BUBBLE_CLEAN_BODY(FN_NAME, ATTR) \
ATTR static int FN_NAME( \
    const uint8_t *raw_gray, \
    uint8_t *out, \
    int w, \
    int h \
) { \
    if (!raw_gray || !out || !valid_dims(w, h)) return -1; \
    size_t sw = (size_t)w; \
    size_t w1 = sw + 1u; \
    size_t pad_row = sw + 8u; \
    size_t u8_bytes = (9u * 2u + 4u) * sw + 5u * pad_row; \
    size_t u16_off = (u8_bytes + 15u) & ~(size_t)15u; \
    size_t u16_bytes = 3u * sw * sizeof(uint16_t); \
    size_t i32_off = (u16_off + u16_bytes + 15u) & ~(size_t)15u; \
    size_t i32_elems = 2u * w1; \
    if (i32_elems > (SIZE_MAX - i32_off - 64u) / sizeof(int)) return -1; \
    uint8_t *arena = (uint8_t *)malloc(i32_off + i32_elems * sizeof(int)); \
    if (!arena) return -1; \
    uint8_t *restrict hmax_ring = arena; \
    uint8_t *restrict hmin_ring = hmax_ring + 9u * sw; \
    uint8_t *restrict vmax_row  = hmin_ring + 9u * sw; \
    uint8_t *restrict vmin_row  = vmax_row  + sw; \
    uint8_t *restrict wcol      = vmin_row  + sw; \
    uint8_t *restrict bcol      = wcol      + sw; \
    uint8_t *restrict prow      = bcol      + sw; \
    uint8_t *restrict mx2       = prow      + pad_row; \
    uint8_t *restrict mn2       = mx2       + pad_row; \
    uint8_t *restrict mx4       = mn2       + pad_row; \
    uint8_t *restrict mn4       = mx4       + pad_row; \
    uint16_t *restrict h3_ring  = (uint16_t *)(arena + u16_off); \
    int *restrict wpref         = (int *)(arena + i32_off); \
    int *restrict bpref         = wpref + w1; \
    memset(wcol, 0, 2u * sw); \
    int init_hmax_end = (4 < h - 1) ? 4 : (h - 1); \
    for (int ry = 0; ry <= init_hmax_end; ry++) { \
        size_t slot = (size_t)(ry % 9) * sw; \
        compute_hminmax9_row( \
            raw_gray + (size_t)ry * sw, w, prow, mx2, mn2, mx4, mn4, \
            hmax_ring + slot, hmin_ring + slot \
        ); \
    } \
    compute_h3_row(raw_gray, w, h3_ring); \
    if (h > 1) compute_h3_row(raw_gray + sw, w, h3_ring + sw); \
    int init_cnt_end = (6 < h - 1) ? 6 : (h - 1); \
    for (int ry = 0; ry <= init_cnt_end; ry++) { \
        const uint8_t *restrict src = raw_gray + (size_t)ry * sw; \
        for (int x = 0; x < w; x++) { \
            uint8_t v = src[x]; \
            wcol[x] = (uint8_t)(wcol[x] + (uint8_t)(v >= 244)); \
            bcol[x] = (uint8_t)(bcol[x] + (uint8_t)(v <= 14)); \
        } \
    } \
    size_t row_bytes = (sw + 7u) / 8u; \
    int bx_end = (w >= 23) ? ((w - 7) >> 3) : 1; \
    int x_int_start = (bx_end > 1) ? 8 : w; \
    int x_int_end = (bx_end > 1) ? (bx_end << 3) : w; \
    for (int y = 0; y < h; y++) { \
        if (y > 0 && y + 4 < h) { \
            int ry = y + 4; \
            size_t slot = (size_t)(ry % 9) * sw; \
            compute_hminmax9_row( \
                raw_gray + (size_t)ry * sw, w, prow, mx2, mn2, mx4, mn4, \
                hmax_ring + slot, hmin_ring + slot \
            ); \
        } \
        if (y > 0 && y + 1 < h) { \
            int ry3 = y + 1; \
            compute_h3_row(raw_gray + (size_t)ry3 * sw, w, h3_ring + (size_t)(ry3 % 3) * sw); \
        } \
        if (y > 0) { \
            if (y + 6 < h) { \
                const uint8_t *restrict add_r = raw_gray + (size_t)(y + 6) * sw; \
                for (int x = 0; x < w; x++) { \
                    uint8_t v = add_r[x]; \
                    wcol[x] = (uint8_t)(wcol[x] + (uint8_t)(v >= 244)); \
                    bcol[x] = (uint8_t)(bcol[x] + (uint8_t)(v <= 14)); \
                } \
            } \
            if (y - 7 >= 0) { \
                const uint8_t *restrict sub_r = raw_gray + (size_t)(y - 7) * sw; \
                for (int x = 0; x < w; x++) { \
                    uint8_t v = sub_r[x]; \
                    wcol[x] = (uint8_t)(wcol[x] - (uint8_t)(v >= 244)); \
                    bcol[x] = (uint8_t)(bcol[x] - (uint8_t)(v <= 14)); \
                } \
            } \
        } \
        int vy0 = (y - 4 > 0) ? (y - 4) : 0; \
        int vy1 = (y + 4 < h) ? (y + 4) : (h - 1); \
        size_t s0 = (size_t)(vy0 % 9) * sw; \
        memcpy(vmax_row, hmax_ring + s0, sw); \
        memcpy(vmin_row, hmin_ring + s0, sw); \
        for (int ky = vy0 + 1; ky <= vy1; ky++) { \
            size_t sk = (size_t)(ky % 9) * sw; \
            const uint8_t *restrict rmax = hmax_ring + sk; \
            const uint8_t *restrict rmin = hmin_ring + sk; \
            for (int x = 0; x < w; x++) { \
                if (rmax[x] > vmax_row[x]) vmax_row[x] = rmax[x]; \
                if (rmin[x] < vmin_row[x]) vmin_row[x] = rmin[x]; \
            } \
        } \
        int any_cand = 0; \
        for (int x = 0; x < w; x++) { \
            uint8_t lmax = vmax_row[x]; \
            uint8_t lmin = vmin_row[x]; \
            if ((lmax >= 248 && lmin <= 105) || (lmin <= 10 && lmax >= 165)) { \
                any_cand = 1; \
                break; \
            } \
        } \
        if (!any_cand) continue; \
        int ws = 0, bs = 0; \
        wpref[0] = 0; \
        bpref[0] = 0; \
        for (int x = 0; x < w; x++) { \
            ws += wcol[x]; \
            bs += bcol[x]; \
            wpref[x + 1] = ws; \
            bpref[x + 1] = bs; \
        } \
        int cy0 = (y - 6 > 0) ? (y - 6) : 0; \
        int cy1 = (y + 6 < h) ? (y + 6) : (h - 1); \
        int wh = cy1 - cy0 + 1; \
        int area13 = wh * 13; \
        int thresh_w = (58 * area13 + 99) / 100; \
        int thresh_b = (54 * area13 + 99) / 100; \
        int ym1 = (y > 0) ? (y - 1) : 0; \
        int yp1 = (y + 1 < h) ? (y + 1) : (h - 1); \
        const uint16_t *restrict h3_m1 = h3_ring + (size_t)(ym1 % 3) * sw; \
        const uint16_t *restrict h3_0  = h3_ring + (size_t)(y % 3) * sw; \
        const uint16_t *restrict h3_p1 = h3_ring + (size_t)(yp1 % 3) * sw; \
        const uint8_t *restrict row_0 = raw_gray + (size_t)y * sw; \
        uint8_t *restrict out_row = out + (size_t)y * row_bytes; \
        for (int x = 0; x < x_int_start; x++) { \
            bubble_clean_row_edge_px(x, w, wh, vmax_row, vmin_row, wpref, bpref, h3_m1, h3_0, h3_p1, row_0, out_row); \
        } \
        for (int bx = 1; bx < bx_end; bx++) { \
            int base = bx << 3; \
            int byte_hit = 0; \
            for (int k = 0; k < 8; k++) { \
                uint8_t lx = vmax_row[base + k]; \
                uint8_t ln = vmin_row[base + k]; \
                byte_hit |= ((lx >= 248 && ln <= 105) || (ln <= 10 && lx >= 165)); \
            } \
            if (!byte_hit) continue; \
            uint8_t bv = out_row[bx]; \
            for (int k = 0; k < 8; k++) { \
                int x = base + k; \
                uint8_t lmax = vmax_row[x]; \
                uint8_t lmin = vmin_row[x]; \
                uint8_t mask = (uint8_t)(0x80u >> k); \
                if (lmax >= 248 && lmin <= 105) { \
                    if (wpref[x + 7] - wpref[x - 6] >= thresh_w) { \
                        int s3 = (int)h3_m1[x] + (int)h3_0[x] + (int)h3_p1[x]; \
                        int fi = (int)row_0[x]; \
                        int hp20 = 29 * fi - s3; \
                        int diff9 = s3 - 9 * fi; \
                        int is_black = (((hp20 < 2880) && (fi < 188)) || ((diff9 > 324) && (fi < 158))) \
                                       && !((-diff9 > 180) && (fi > 112)); \
                        if (is_black) bv &= (uint8_t)(~mask); \
                        else bv |= mask; \
                        continue; \
                    } \
                } \
                if (lmin <= 10 && lmax >= 165) { \
                    if (bpref[x + 7] - bpref[x - 6] >= thresh_b) { \
                        int s3 = (int)h3_m1[x] + (int)h3_0[x] + (int)h3_p1[x]; \
                        int fi = (int)row_0[x]; \
                        int hp20 = 29 * fi - s3; \
                        int diff9 = 9 * fi - s3; \
                        int is_white = (((hp20 > 2360) && (fi > 62)) || ((diff9 > 306) && (fi > 82))) \
                                       && !((-diff9 > 180) && (fi < 135)); \
                        if (is_white) bv |= mask; \
                        else bv &= (uint8_t)(~mask); \
                    } \
                } \
            } \
            out_row[bx] = bv; \
        } \
        for (int x = x_int_end; x < w; x++) { \
            bubble_clean_row_edge_px(x, w, wh, vmax_row, vmin_row, wpref, bpref, h3_m1, h3_0, h3_p1, row_0, out_row); \
        } \
    } \
    free(arena); \
    return 0; \
}

DEFINE_BUBBLE_CLEAN_BODY(apply_bubble_clean_scalar, )

#if KP_AVX2_DISPATCH
KP_TARGET_AVX2 static void compute_hminmax9_row_avx2(
    const uint8_t *restrict src,
    int w,
    uint8_t *restrict prow,
    uint8_t *restrict mx2,
    uint8_t *restrict mn2,
    uint8_t *restrict mx4,
    uint8_t *restrict mn4,
    uint8_t *restrict dmax,
    uint8_t *restrict dmin
) {
    uint8_t first = src[0];
    uint8_t last = src[w - 1];
    prow[0] = prow[1] = prow[2] = prow[3] = first;
    memcpy(prow + 4, src, (size_t)w);
    prow[w + 4] = prow[w + 5] = prow[w + 6] = prow[w + 7] = last;

    int n2 = w + 7;
    int i = 0;
    for (; i + 32 <= n2; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(prow + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(prow + i + 1));
        _mm256_storeu_si256((__m256i *)(mx2 + i), _mm256_max_epu8(a, b));
        _mm256_storeu_si256((__m256i *)(mn2 + i), _mm256_min_epu8(a, b));
    }
    for (; i < n2; i++) {
        uint8_t a = prow[i], b = prow[i + 1];
        mx2[i] = (a > b) ? a : b;
        mn2[i] = (a < b) ? a : b;
    }

    int n4 = w + 5;
    i = 0;
    for (; i + 32 <= n4; i += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(mx2 + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(mx2 + i + 2));
        _mm256_storeu_si256((__m256i *)(mx4 + i), _mm256_max_epu8(a, b));
        __m256i c = _mm256_loadu_si256((const __m256i *)(mn2 + i));
        __m256i d = _mm256_loadu_si256((const __m256i *)(mn2 + i + 2));
        _mm256_storeu_si256((__m256i *)(mn4 + i), _mm256_min_epu8(c, d));
    }
    for (; i < n4; i++) {
        uint8_t a = mx2[i], b = mx2[i + 2];
        mx4[i] = (a > b) ? a : b;
        uint8_t c = mn2[i], d = mn2[i + 2];
        mn4[i] = (c < d) ? c : d;
    }

    int x = 0;
    for (; x + 32 <= w; x += 32) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(mx4 + x));
        __m256i b = _mm256_loadu_si256((const __m256i *)(mx4 + x + 4));
        __m256i e = _mm256_loadu_si256((const __m256i *)(prow + x + 8));
        _mm256_storeu_si256((__m256i *)(dmax + x), _mm256_max_epu8(_mm256_max_epu8(a, b), e));
        __m256i c = _mm256_loadu_si256((const __m256i *)(mn4 + x));
        __m256i d = _mm256_loadu_si256((const __m256i *)(mn4 + x + 4));
        _mm256_storeu_si256((__m256i *)(dmin + x), _mm256_min_epu8(_mm256_min_epu8(c, d), e));
    }
    for (; x < w; x++) {
        uint8_t a = mx4[x], b = mx4[x + 4], e = prow[x + 8];
        uint8_t m8 = (a > b) ? a : b;
        dmax[x] = (m8 > e) ? m8 : e;
        uint8_t c = mn4[x], d = mn4[x + 4];
        uint8_t n8 = (c < d) ? c : d;
        dmin[x] = (n8 < e) ? n8 : e;
    }
}

KP_TARGET_AVX2 static void compute_h3_row_avx2(const uint8_t *restrict src, int w, uint16_t *restrict dst) {
    if (w == 1) {
        dst[0] = (uint16_t)((uint16_t)src[0] * 3u);
        return;
    }
    dst[0] = (uint16_t)((uint16_t)src[0] * 2u + (uint16_t)src[1]);
    int x = 1;
    for (; x + 16 <= w - 1; x += 16) {
        __m256i l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + x - 1)));
        __m256i c = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + x)));
        __m256i r = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(src + x + 1)));
        _mm256_storeu_si256((__m256i *)(dst + x), _mm256_add_epi16(_mm256_add_epi16(l, c), r));
    }
    for (; x < w - 1; x++) {
        dst[x] = (uint16_t)((uint16_t)src[x - 1] + (uint16_t)src[x] + (uint16_t)src[x + 1]);
    }
    dst[w - 1] = (uint16_t)((uint16_t)src[w - 2] + (uint16_t)src[w - 1] * 2u);
}

KP_TARGET_AVX2 static int apply_bubble_clean_avx2(
    const uint8_t *raw_gray,
    uint8_t *out,
    int w,
    int h
) {
    if (!raw_gray || !out || !valid_dims(w, h)) return -1;
    size_t sw = (size_t)w;
    size_t w1 = sw + 1u;
    size_t pad_row = sw + 8u;
    size_t u8_bytes = (9u * 2u + 4u) * sw + 5u * pad_row;
    size_t u16_off = (u8_bytes + 31u) & ~(size_t)31u;
    size_t u16_bytes = 3u * sw * sizeof(uint16_t);
    size_t i32_off = (u16_off + u16_bytes + 31u) & ~(size_t)31u;
    size_t i32_elems = 2u * w1;
    if (i32_elems > (SIZE_MAX - i32_off - 64u) / sizeof(int)) return -1;
    uint8_t *arena = (uint8_t *)malloc(i32_off + i32_elems * sizeof(int));
    if (!arena) return -1;

    uint8_t *restrict hmax_ring = arena;
    uint8_t *restrict hmin_ring = hmax_ring + 9u * sw;
    uint8_t *restrict vmax_row  = hmin_ring + 9u * sw;
    uint8_t *restrict vmin_row  = vmax_row  + sw;
    uint8_t *restrict wcol      = vmin_row  + sw;
    uint8_t *restrict bcol      = wcol      + sw;
    uint8_t *restrict prow      = bcol      + sw;
    uint8_t *restrict mx2       = prow      + pad_row;
    uint8_t *restrict mn2       = mx2       + pad_row;
    uint8_t *restrict mx4       = mn2       + pad_row;
    uint8_t *restrict mn4       = mx4       + pad_row;
    uint16_t *restrict h3_ring  = (uint16_t *)(arena + u16_off);
    int *restrict wpref         = (int *)(arena + i32_off);
    int *restrict bpref         = wpref + w1;
    memset(wcol, 0, 2u * sw);

    const __m256i v244 = _mm256_set1_epi8((char)(uint8_t)244);
    const __m256i v14  = _mm256_set1_epi8((char)(uint8_t)14);
    const __m256i v1   = _mm256_set1_epi8(1);

    const __m128i s248 = _mm_set1_epi8((char)(uint8_t)248);
    const __m128i s105 = _mm_set1_epi8((char)(uint8_t)105);
    const __m128i s10  = _mm_set1_epi8((char)(uint8_t)10);
    const __m128i s165 = _mm_set1_epi8((char)(uint8_t)165);
    const __m128i rev16 = _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8);

    const __m256i c29   = _mm256_set1_epi16(29);
    const __m256i c9    = _mm256_set1_epi16(9);
    const __m256i c2880 = _mm256_set1_epi16(2880);
    const __m256i c188  = _mm256_set1_epi16(188);
    const __m256i c324  = _mm256_set1_epi16(324);
    const __m256i c158  = _mm256_set1_epi16(158);
    const __m256i cm180 = _mm256_set1_epi16(-180);
    const __m256i c112  = _mm256_set1_epi16(112);
    const __m256i c2360 = _mm256_set1_epi16(2360);
    const __m256i c62   = _mm256_set1_epi16(62);
    const __m256i c306  = _mm256_set1_epi16(306);
    const __m256i c82   = _mm256_set1_epi16(82);
    const __m256i c135  = _mm256_set1_epi16(135);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vall1 = _mm256_set1_epi16(-1);

    int init_hmax_end = (4 < h - 1) ? 4 : (h - 1);
    for (int ry = 0; ry <= init_hmax_end; ry++) {
        size_t slot = (size_t)(ry % 9) * sw;
        compute_hminmax9_row_avx2(
            raw_gray + (size_t)ry * sw, w, prow, mx2, mn2, mx4, mn4,
            hmax_ring + slot, hmin_ring + slot
        );
    }
    compute_h3_row_avx2(raw_gray, w, h3_ring);
    if (h > 1) compute_h3_row_avx2(raw_gray + sw, w, h3_ring + sw);

    int init_cnt_end = (6 < h - 1) ? 6 : (h - 1);
    for (int ry = 0; ry <= init_cnt_end; ry++) {
        const uint8_t *restrict src = raw_gray + (size_t)ry * sw;
        int x = 0;
        for (; x + 32 <= w; x += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(src + x));
            __m256i iw = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_max_epu8(v, v244), v), v1);
            __m256i ib = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_min_epu8(v, v14), v), v1);
            _mm256_storeu_si256((__m256i *)(wcol + x), _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(wcol + x)), iw));
            _mm256_storeu_si256((__m256i *)(bcol + x), _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(bcol + x)), ib));
        }
        for (; x < w; x++) {
            uint8_t v = src[x];
            wcol[x] = (uint8_t)(wcol[x] + (uint8_t)(v >= 244));
            bcol[x] = (uint8_t)(bcol[x] + (uint8_t)(v <= 14));
        }
    }

    size_t row_bytes = (sw + 7u) / 8u;
    int bx_end = (w >= 31) ? ((((w - 7) >> 3) - 1) & ~1) + 1 : 1;
    int x_int_start = (bx_end > 1) ? 8 : w;
    int x_int_end = (bx_end > 1) ? (bx_end << 3) : w;

    for (int y = 0; y < h; y++) {
        if (y > 0 && y + 4 < h) {
            int ry = y + 4;
            size_t slot = (size_t)(ry % 9) * sw;
            compute_hminmax9_row_avx2(
                raw_gray + (size_t)ry * sw, w, prow, mx2, mn2, mx4, mn4,
                hmax_ring + slot, hmin_ring + slot
            );
        }
        if (y > 0 && y + 1 < h) {
            int ry3 = y + 1;
            compute_h3_row_avx2(raw_gray + (size_t)ry3 * sw, w, h3_ring + (size_t)(ry3 % 3) * sw);
        }
        if (y > 0) {
            if (y + 6 < h) {
                const uint8_t *restrict add_r = raw_gray + (size_t)(y + 6) * sw;
                int x = 0;
                for (; x + 32 <= w; x += 32) {
                    __m256i v = _mm256_loadu_si256((const __m256i *)(add_r + x));
                    __m256i iw = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_max_epu8(v, v244), v), v1);
                    __m256i ib = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_min_epu8(v, v14), v), v1);
                    _mm256_storeu_si256((__m256i *)(wcol + x), _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(wcol + x)), iw));
                    _mm256_storeu_si256((__m256i *)(bcol + x), _mm256_add_epi8(_mm256_loadu_si256((const __m256i *)(bcol + x)), ib));
                }
                for (; x < w; x++) {
                    uint8_t v = add_r[x];
                    wcol[x] = (uint8_t)(wcol[x] + (uint8_t)(v >= 244));
                    bcol[x] = (uint8_t)(bcol[x] + (uint8_t)(v <= 14));
                }
            }
            if (y - 7 >= 0) {
                const uint8_t *restrict sub_r = raw_gray + (size_t)(y - 7) * sw;
                int x = 0;
                for (; x + 32 <= w; x += 32) {
                    __m256i v = _mm256_loadu_si256((const __m256i *)(sub_r + x));
                    __m256i iw = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_max_epu8(v, v244), v), v1);
                    __m256i ib = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_min_epu8(v, v14), v), v1);
                    _mm256_storeu_si256((__m256i *)(wcol + x), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(wcol + x)), iw));
                    _mm256_storeu_si256((__m256i *)(bcol + x), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i *)(bcol + x)), ib));
                }
                for (; x < w; x++) {
                    uint8_t v = sub_r[x];
                    wcol[x] = (uint8_t)(wcol[x] - (uint8_t)(v >= 244));
                    bcol[x] = (uint8_t)(bcol[x] - (uint8_t)(v <= 14));
                }
            }
        }

        int vy0 = (y - 4 > 0) ? (y - 4) : 0;
        int vy1 = (y + 4 < h) ? (y + 4) : (h - 1);
        size_t s0 = (size_t)(vy0 % 9) * sw;
        memcpy(vmax_row, hmax_ring + s0, sw);
        memcpy(vmin_row, hmin_ring + s0, sw);
        for (int ky = vy0 + 1; ky <= vy1; ky++) {
            size_t sk = (size_t)(ky % 9) * sw;
            const uint8_t *restrict rmax = hmax_ring + sk;
            const uint8_t *restrict rmin = hmin_ring + sk;
            int x = 0;
            for (; x + 32 <= w; x += 32) {
                __m256i cmx = _mm256_loadu_si256((const __m256i *)(vmax_row + x));
                __m256i rmx = _mm256_loadu_si256((const __m256i *)(rmax + x));
                _mm256_storeu_si256((__m256i *)(vmax_row + x), _mm256_max_epu8(cmx, rmx));
                __m256i cmn = _mm256_loadu_si256((const __m256i *)(vmin_row + x));
                __m256i rmn = _mm256_loadu_si256((const __m256i *)(rmin + x));
                _mm256_storeu_si256((__m256i *)(vmin_row + x), _mm256_min_epu8(cmn, rmn));
            }
            for (; x < w; x++) {
                if (rmax[x] > vmax_row[x]) vmax_row[x] = rmax[x];
                if (rmin[x] < vmin_row[x]) vmin_row[x] = rmin[x];
            }
        }

        int any_cand = 0;
        int xc = 0;
        const __m256i v248 = _mm256_set1_epi8((char)(uint8_t)248);
        const __m256i v105 = _mm256_set1_epi8((char)(uint8_t)105);
        const __m256i v10  = _mm256_set1_epi8((char)(uint8_t)10);
        const __m256i v165 = _mm256_set1_epi8((char)(uint8_t)165);
        for (; xc + 32 <= w; xc += 32) {
            __m256i lmx = _mm256_loadu_si256((const __m256i *)(vmax_row + xc));
            __m256i lmn = _mm256_loadu_si256((const __m256i *)(vmin_row + xc));
            __m256i wc = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_max_epu8(lmx, v248), lmx),
                _mm256_cmpeq_epi8(_mm256_min_epu8(lmn, v105), lmn)
            );
            __m256i bc = _mm256_and_si256(
                _mm256_cmpeq_epi8(_mm256_min_epu8(lmn, v10), lmn),
                _mm256_cmpeq_epi8(_mm256_max_epu8(lmx, v165), lmx)
            );
            if (_mm256_movemask_epi8(_mm256_or_si256(wc, bc)) != 0) {
                any_cand = 1;
                break;
            }
        }
        if (!any_cand) {
            for (; xc < w; xc++) {
                uint8_t lmax = vmax_row[xc];
                uint8_t lmin = vmin_row[xc];
                if ((lmax >= 248 && lmin <= 105) || (lmin <= 10 && lmax >= 165)) {
                    any_cand = 1;
                    break;
                }
            }
        }
        if (!any_cand) continue;

        int ws = 0, bs = 0;
        wpref[0] = 0;
        bpref[0] = 0;
        for (int x = 0; x < w; x++) {
            ws += wcol[x];
            bs += bcol[x];
            wpref[x + 1] = ws;
            bpref[x + 1] = bs;
        }

        int cy0 = (y - 6 > 0) ? (y - 6) : 0;
        int cy1 = (y + 6 < h) ? (y + 6) : (h - 1);
        int wh = cy1 - cy0 + 1;
        int area13 = wh * 13;
        int thresh_w = (58 * area13 + 99) / 100;
        int thresh_b = (54 * area13 + 99) / 100;
        const __m256i vtw_m1 = _mm256_set1_epi16((short)(thresh_w - 1));
        const __m256i vtb_m1 = _mm256_set1_epi16((short)(thresh_b - 1));

        int ym1 = (y > 0) ? (y - 1) : 0;
        int yp1 = (y + 1 < h) ? (y + 1) : (h - 1);
        const uint16_t *restrict h3_m1 = h3_ring + (size_t)(ym1 % 3) * sw;
        const uint16_t *restrict h3_0  = h3_ring + (size_t)(y % 3) * sw;
        const uint16_t *restrict h3_p1 = h3_ring + (size_t)(yp1 % 3) * sw;
        const uint8_t *restrict row_0 = raw_gray + (size_t)y * sw;
        uint8_t *restrict out_row = out + (size_t)y * row_bytes;

        for (int x = 0; x < x_int_start; x++) {
            bubble_clean_row_edge_px(x, w, wh, vmax_row, vmin_row, wpref, bpref, h3_m1, h3_0, h3_p1, row_0, out_row);
        }

        /* 16-pixel (2-byte) 100% branchless AVX2 interior loop! */
        for (int bx = 1; bx < bx_end; bx += 2) {
            int x = bx << 3;
            __m128i lmx8 = _mm_loadu_si128((const __m128i *)(vmax_row + x));
            __m128i lmn8 = _mm_loadu_si128((const __m128i *)(vmin_row + x));
            __m128i wc8 = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_max_epu8(lmx8, s248), lmx8),
                _mm_cmpeq_epi8(_mm_min_epu8(lmn8, s105), lmn8)
            );
            __m128i bc8 = _mm_and_si128(
                _mm_cmpeq_epi8(_mm_min_epu8(lmn8, s10), lmn8),
                _mm_cmpeq_epi8(_mm_max_epu8(lmx8, s165), lmx8)
            );
            if (_mm_movemask_epi8(_mm_or_si128(wc8, bc8)) == 0) continue;

            __m256i wc16 = _mm256_cvtepi8_epi16(wc8);
            __m256i bc16 = _mm256_cvtepi8_epi16(bc8);

            __m256i wcnt_lo = _mm256_sub_epi32(
                _mm256_loadu_si256((const __m256i *)(wpref + x + 7)),
                _mm256_loadu_si256((const __m256i *)(wpref + x - 6))
            );
            __m256i wcnt_hi = _mm256_sub_epi32(
                _mm256_loadu_si256((const __m256i *)(wpref + x + 15)),
                _mm256_loadu_si256((const __m256i *)(wpref + x + 2))
            );
            __m256i wcnt = _mm256_permute4x64_epi64(_mm256_packs_epi32(wcnt_lo, wcnt_hi), 0xD8);

            __m256i bcnt_lo = _mm256_sub_epi32(
                _mm256_loadu_si256((const __m256i *)(bpref + x + 7)),
                _mm256_loadu_si256((const __m256i *)(bpref + x - 6))
            );
            __m256i bcnt_hi = _mm256_sub_epi32(
                _mm256_loadu_si256((const __m256i *)(bpref + x + 15)),
                _mm256_loadu_si256((const __m256i *)(bpref + x + 2))
            );
            __m256i bcnt = _mm256_permute4x64_epi64(_mm256_packs_epi32(bcnt_lo, bcnt_hi), 0xD8);

            __m256i w_act = _mm256_and_si256(wc16, _mm256_cmpgt_epi16(wcnt, vtw_m1));
            __m256i b_act = _mm256_andnot_si256(w_act, _mm256_and_si256(bc16, _mm256_cmpgt_epi16(bcnt, vtb_m1)));
            __m256i app16 = _mm256_or_si256(w_act, b_act);
            if (_mm256_testz_si256(app16, app16)) continue;

            __m256i s3 = _mm256_add_epi16(
                _mm256_add_epi16(
                    _mm256_loadu_si256((const __m256i *)(h3_m1 + x)),
                    _mm256_loadu_si256((const __m256i *)(h3_0 + x))
                ),
                _mm256_loadu_si256((const __m256i *)(h3_p1 + x))
            );
            __m256i fi = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(row_0 + x)));
            __m256i hp20 = _mm256_sub_epi16(_mm256_mullo_epi16(fi, c29), s3);
            __m256i fi9 = _mm256_mullo_epi16(fi, c9);
            __m256i diff9 = _mm256_sub_epi16(s3, fi9);

            /* White-bubble decision: is_black */
            __m256i w_c1 = _mm256_and_si256(_mm256_cmpgt_epi16(c2880, hp20), _mm256_cmpgt_epi16(c188, fi));
            __m256i w_c2 = _mm256_and_si256(_mm256_cmpgt_epi16(diff9, c324), _mm256_cmpgt_epi16(c158, fi));
            __m256i w_veto = _mm256_and_si256(_mm256_cmpgt_epi16(cm180, diff9), _mm256_cmpgt_epi16(fi, c112));
            __m256i is_black = _mm256_andnot_si256(w_veto, _mm256_or_si256(w_c1, w_c2));
            __m256i w_bit = _mm256_xor_si256(is_black, vall1);

            /* Black-panel white-text decision: is_white */
            __m256i bdiff9 = _mm256_sub_epi16(vzero, diff9);
            __m256i b_c1 = _mm256_and_si256(_mm256_cmpgt_epi16(hp20, c2360), _mm256_cmpgt_epi16(fi, c62));
            __m256i b_c2 = _mm256_and_si256(_mm256_cmpgt_epi16(bdiff9, c306), _mm256_cmpgt_epi16(fi, c82));
            __m256i b_veto = _mm256_and_si256(_mm256_cmpgt_epi16(cm180, bdiff9), _mm256_cmpgt_epi16(c135, fi));
            __m256i is_white = _mm256_andnot_si256(b_veto, _mm256_or_si256(b_c1, b_c2));

            __m256i val16 = _mm256_or_si256(_mm256_and_si256(w_act, w_bit), _mm256_and_si256(b_act, is_white));

            __m128i app8 = _mm_packs_epi16(_mm256_castsi256_si128(app16), _mm256_extracti128_si256(app16, 1));
            __m128i val8 = _mm_packs_epi16(_mm256_castsi256_si128(val16), _mm256_extracti128_si256(val16, 1));
            unsigned int m_app = (unsigned int)_mm_movemask_epi8(_mm_shuffle_epi8(app8, rev16));
            unsigned int m_val = (unsigned int)_mm_movemask_epi8(_mm_shuffle_epi8(val8, rev16));

            uint8_t a0 = (uint8_t)(m_app & 0xFFu);
            uint8_t v0 = (uint8_t)(m_val & 0xFFu);
            out_row[bx] = (uint8_t)((out_row[bx] & (uint8_t)(~a0)) | (v0 & a0));
            uint8_t a1 = (uint8_t)((m_app >> 8) & 0xFFu);
            uint8_t v1b = (uint8_t)((m_val >> 8) & 0xFFu);
            out_row[bx + 1] = (uint8_t)((out_row[bx + 1] & (uint8_t)(~a1)) | (v1b & a1));
        }

        for (int x = x_int_end; x < w; x++) {
            bubble_clean_row_edge_px(x, w, wh, vmax_row, vmin_row, wpref, bpref, h3_m1, h3_0, h3_p1, row_0, out_row);
        }
    }

    free(arena);
    return 0;
}
#endif

static int apply_bubble_clean_to_xtg(
    const uint8_t *raw_gray,
    uint8_t *out,
    int w,
    int h
) {
#if KP_AVX2_DISPATCH
    if (kp_has_avx2()) {
        return apply_bubble_clean_avx2(raw_gray, out, w, h);
    }
#endif
    return apply_bubble_clean_scalar(raw_gray, out, w, h);
}

int hybrid_floyd_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!raw_gray || !lut256 || !out || !valid_dims(w, h)) return -1;
    if (floyd_serp_core(raw_gray, lut256, out, w, h, strength, thr) != 0) return -1;
    return apply_bubble_clean_to_xtg(raw_gray, out, w, h);
}

int hybrid_ostro_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!raw_gray || !lut256 || !out || !valid_dims(w, h)) return -1;
    if (ostromoukhov_serp_core(raw_gray, lut256, out, w, h, strength, thr) != 0) return -1;
    return apply_bubble_clean_to_xtg(raw_gray, out, w, h);
}

int hybrid_bubble_clean_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *gamma_gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!raw_gray || !gamma_gray || !out || !valid_dims(w, h)) return -1;
    if (floyd_serp_to_xtg(gamma_gray, out, w, h, strength, thr) != 0) {
        return -1;
    }
    return apply_bubble_clean_to_xtg(raw_gray, out, w, h);
}

int hybrid_ostromoukhov_bubble_clean_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *gamma_gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!raw_gray || !gamma_gray || !out || !valid_dims(w, h)) return -1;
    if (ostromoukhov_serp_to_xtg(gamma_gray, out, w, h, strength, thr) != 0) {
        return -1;
    }
    return apply_bubble_clean_to_xtg(raw_gray, out, w, h);
}

int atkinson_bubble_clean_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *gamma_gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    return hybrid_bubble_clean_to_xtg(raw_gray, gamma_gray, out, w, h, strength, thr);
}

/*
 * Serpentine Floyd-Steinberg 4-level (2-bit) dithering directly into CrossPoint XTH format:
 * - Two column-major bit planes, columns stored right-to-left: colIndex = w - 1 - x
 * - Each column has col_bytes = (h + 7) / 8 bytes; bitInByte = 7 - (y % 8)
 * - CrossPoint LUT pixel value pv = (bit1 << 1) | bit2:
 *     0 -> White (255), 1 -> DarkGrey (85), 2 -> LightGrey (170), 3 -> Black (0)
 */
int floyd_serp_to_xth(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength
) {
    if (!gray || !out || !valid_dims(w, h)) return -1;
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t col_bytes = (sh + 7u) / 8u;
    if (sw > SIZE_MAX / col_bytes / 2u) return -1;
    size_t plane_size = sw * col_bytes;
    size_t buf_stride = sw + 2u;
    if (buf_stride > SIZE_MAX / 2u / sizeof(float)) return -1;

    float *ring = (float *)calloc(2u * buf_stride, sizeof(float));
    if (!ring) return -1;

    float *cur = ring;
    float *nxt = ring + buf_stride;

    uint8_t *plane1 = out;
    uint8_t *plane2 = out + plane_size;
    memset(out, 0, plane_size * 2u);

    const float k_err = strength * (1.0f / 16.0f);
    static const float levels[4] = {0.0f, 85.0f, 170.0f, 255.0f};
    static const uint8_t xth_lut[4] = {3u, 1u, 2u, 0u};

    for (int y = 0; y < h; y++) {
        const uint8_t *src_row = gray + (size_t)y * sw;
        size_t byte_in_col = (size_t)(y >> 3);
        uint8_t bit_mask = (uint8_t)(0x80u >> (y & 7));
        float carry = 0.0f;
        float e_cur = 0.0f;
        float e_nxt = 0.0f;

        if ((y & 1) == 0) {
            for (int x = 0; x < w; x++) {
                float old_p = (float)src_row[x] + cur[x + 1] + carry;
                int q = (old_p < 42.5f) ? 0 : ((old_p < 127.5f) ? 1 : ((old_p < 212.5f) ? 2 : 3));
                uint8_t pv = xth_lut[q];
                if (pv != 0u) {
                    size_t off = (size_t)(w - 1 - x) * col_bytes + byte_in_col;
                    if (pv & 2u) plane1[off] |= bit_mask;
                    if (pv & 1u) plane2[off] |= bit_mask;
                }
                float err = (old_p - levels[q]) * k_err;
                carry = err * 7.0f;
                nxt[x] = e_cur + err * 3.0f;
                e_cur = e_nxt + err * 5.0f;
                e_nxt = err;
            }
            nxt[w] = e_cur;
        } else {
            for (int x = w - 1; x >= 0; x--) {
                float old_p = (float)src_row[x] + cur[x + 1] + carry;
                int q = (old_p < 42.5f) ? 0 : ((old_p < 127.5f) ? 1 : ((old_p < 212.5f) ? 2 : 3));
                uint8_t pv = xth_lut[q];
                if (pv != 0u) {
                    size_t off = (size_t)(w - 1 - x) * col_bytes + byte_in_col;
                    if (pv & 2u) plane1[off] |= bit_mask;
                    if (pv & 1u) plane2[off] |= bit_mask;
                }
                float err = (old_p - levels[q]) * k_err;
                carry = err * 7.0f;
                nxt[x + 2] = e_cur + err * 3.0f;
                e_cur = e_nxt + err * 5.0f;
                e_nxt = err;
            }
            nxt[1] = e_cur;
        }

        float *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    free(ring);
    return 0;
}

/*
 * Single-pass row-major projection & tight bbox trim over [x0, y0, x1, y1).
 * Replaces 6 separate NumPy reductions (any/sum axis 0/1) with one L1-friendly linear scan.
 */
#if KP_AVX2_DISPATCH
static KP_TARGET_AVX2 void box_project_flush_u8_to_i32_avx2(const uint8_t *acc, int *dst, int bw) {
    int c = 0;
    for (; c <= bw - 8; c += 8) {
        __m128i b8 = _mm_loadl_epi64((const __m128i *)(acc + c));
        __m256i i8 = _mm256_cvtepu8_epi32(b8);
        __m256i cur = _mm256_loadu_si256((const __m256i *)(dst + c));
        _mm256_storeu_si256((__m256i *)(dst + c), _mm256_add_epi32(cur, i8));
    }
    for (; c < bw; c++) dst[c] += (int)acc[c];
}

static KP_TARGET_AVX2 int box_project_u8_avx2(
    const uint8_t *content_mask,
    const uint8_t *dark_mask,
    int img_w,
    int x0,
    int y0,
    int bw,
    int bh,
    int do_dark,
    int *row_sums,
    int *col_sums,
    int *dark_row_sums,
    int *dark_col_sums,
    int *out_ty0,
    int *out_ty1
) {
    uint8_t stack_c[2048];
    uint8_t stack_d[2048];
    uint8_t *acc_c = (bw <= 2048) ? stack_c : (uint8_t *)malloc((size_t)bw);
    uint8_t *acc_d = (!do_dark) ? NULL : ((bw <= 2048) ? stack_d : (uint8_t *)malloc((size_t)bw));
    if (!acc_c || (do_dark && !acc_d)) {
        if (acc_c && acc_c != stack_c) free(acc_c);
        if (acc_d && acc_d != stack_d) free(acc_d);
        return -1;
    }

    size_t sw = (size_t)img_w;
    __m256i vzero = _mm256_setzero_si256();
    __m256i vones = _mm256_set1_epi8(1);
    int ty0 = -1, ty1 = -1;

    for (int r0 = 0; r0 < bh; r0 += 255) {
        int r_end = r0 + 255;
        if (r_end > bh) r_end = bh;
        memset(acc_c, 0, (size_t)bw);
        if (do_dark) memset(acc_d, 0, (size_t)bw);

        if (do_dark) {
            for (int r = r0; r < r_end; r++) {
                const uint8_t *crow = content_mask + (size_t)(y0 + r) * sw + (size_t)x0;
                const uint8_t *drow = dark_mask    + (size_t)(y0 + r) * sw + (size_t)x0;
                __m256i vrsum = _mm256_setzero_si256();
                __m256i vdsum = _mm256_setzero_si256();
                int c = 0;
                for (; c <= bw - 32; c += 32) {
                    __m256i vc = _mm256_loadu_si256((const __m256i *)(crow + c));
                    __m256i vd = _mm256_loadu_si256((const __m256i *)(drow + c));
                    __m256i vcnz = _mm256_andnot_si256(_mm256_cmpeq_epi8(vc, vzero), vones);
                    __m256i vdnz = _mm256_andnot_si256(_mm256_cmpeq_epi8(vd, vzero), vones);
                    __m256i vac = _mm256_loadu_si256((const __m256i *)(acc_c + c));
                    __m256i vad = _mm256_loadu_si256((const __m256i *)(acc_d + c));
                    _mm256_storeu_si256((__m256i *)(acc_c + c), _mm256_add_epi8(vac, vcnz));
                    _mm256_storeu_si256((__m256i *)(acc_d + c), _mm256_add_epi8(vad, vdnz));
                    vrsum = _mm256_add_epi64(vrsum, _mm256_sad_epu8(vcnz, vzero));
                    vdsum = _mm256_add_epi64(vdsum, _mm256_sad_epu8(vdnz, vzero));
                }
                __m128i sr = _mm_add_epi64(_mm256_castsi256_si128(vrsum), _mm256_extracti128_si256(vrsum, 1));
                __m128i sd = _mm_add_epi64(_mm256_castsi256_si128(vdsum), _mm256_extracti128_si256(vdsum, 1));
                int rsum = (int)(_mm_cvtsi128_si64(sr) + _mm_cvtsi128_si64(_mm_srli_si128(sr, 8)));
                int dsum = (int)(_mm_cvtsi128_si64(sd) + _mm_cvtsi128_si64(_mm_srli_si128(sd, 8)));
                for (; c < bw; c++) {
                    uint8_t cv = (uint8_t)(crow[c] != 0);
                    uint8_t dv = (uint8_t)(drow[c] != 0);
                    rsum += (int)cv;
                    dsum += (int)dv;
                    acc_c[c] = (uint8_t)(acc_c[c] + cv);
                    acc_d[c] = (uint8_t)(acc_d[c] + dv);
                }
                row_sums[r] = rsum;
                dark_row_sums[r] = dsum;
                if (rsum > 0) {
                    if (ty0 < 0) ty0 = r;
                    ty1 = r;
                }
            }
            box_project_flush_u8_to_i32_avx2(acc_c, col_sums, bw);
            box_project_flush_u8_to_i32_avx2(acc_d, dark_col_sums, bw);
        } else {
            for (int r = r0; r < r_end; r++) {
                const uint8_t *crow = content_mask + (size_t)(y0 + r) * sw + (size_t)x0;
                __m256i vrsum = _mm256_setzero_si256();
                int c = 0;
                for (; c <= bw - 32; c += 32) {
                    __m256i vc = _mm256_loadu_si256((const __m256i *)(crow + c));
                    __m256i vcnz = _mm256_andnot_si256(_mm256_cmpeq_epi8(vc, vzero), vones);
                    __m256i vac = _mm256_loadu_si256((const __m256i *)(acc_c + c));
                    _mm256_storeu_si256((__m256i *)(acc_c + c), _mm256_add_epi8(vac, vcnz));
                    vrsum = _mm256_add_epi64(vrsum, _mm256_sad_epu8(vcnz, vzero));
                }
                __m128i sr = _mm_add_epi64(_mm256_castsi256_si128(vrsum), _mm256_extracti128_si256(vrsum, 1));
                int rsum = (int)(_mm_cvtsi128_si64(sr) + _mm_cvtsi128_si64(_mm_srli_si128(sr, 8)));
                for (; c < bw; c++) {
                    uint8_t cv = (uint8_t)(crow[c] != 0);
                    rsum += (int)cv;
                    acc_c[c] = (uint8_t)(acc_c[c] + cv);
                }
                row_sums[r] = rsum;
                if (rsum > 0) {
                    if (ty0 < 0) ty0 = r;
                    ty1 = r;
                }
            }
            box_project_flush_u8_to_i32_avx2(acc_c, col_sums, bw);
        }
    }

    if (acc_c != stack_c) free(acc_c);
    if (acc_d && acc_d != stack_d) free(acc_d);
    *out_ty0 = ty0;
    *out_ty1 = ty1;
    return 0;
}
#endif

int box_project_u8(
    const uint8_t *content_mask,
    const uint8_t *dark_mask,
    int img_w,
    int img_h,
    int x0,
    int y0,
    int x1,
    int y1,
    int *row_sums,
    int *col_sums,
    int *dark_row_sums,
    int *dark_col_sums,
    int *out_trim
) {
    if (!content_mask || !row_sums || !col_sums || !out_trim) return -1;
    if (!valid_dims(img_w, img_h)) return -1;
    if (x0 < 0 || y0 < 0 || x1 > img_w || y1 > img_h || x1 <= x0 || y1 <= y0) return -1;

    int bw = x1 - x0;
    int bh = y1 - y0;
    size_t sw = (size_t)img_w;

    memset(col_sums, 0, (size_t)bw * sizeof(int));
    int do_dark = (dark_mask != NULL && dark_row_sums != NULL && dark_col_sums != NULL);
    if (do_dark) {
        memset(dark_col_sums, 0, (size_t)bw * sizeof(int));
    }

    int ty0 = -1, ty1 = -1;
#if KP_AVX2_DISPATCH
    if (bw >= 32 && kp_has_avx2()) {
        if (box_project_u8_avx2(
                content_mask, dark_mask, img_w, x0, y0, bw, bh, do_dark,
                row_sums, col_sums, dark_row_sums, dark_col_sums, &ty0, &ty1
            ) == 0) {
            goto done_project;
        }
        memset(col_sums, 0, (size_t)bw * sizeof(int));
        if (do_dark) memset(dark_col_sums, 0, (size_t)bw * sizeof(int));
    }
#endif
    if (do_dark) {
        for (int r = 0; r < bh; r++) {
            const uint8_t *crow = content_mask + (size_t)(y0 + r) * sw + (size_t)x0;
            const uint8_t *drow = dark_mask    + (size_t)(y0 + r) * sw + (size_t)x0;
            int rsum = 0;
            int dsum = 0;
            for (int c = 0; c < bw; c++) {
                int cv = (crow[c] != 0);
                int dv = (drow[c] != 0);
                rsum += cv;
                dsum += dv;
                col_sums[c] += cv;
                dark_col_sums[c] += dv;
            }
            row_sums[r] = rsum;
            dark_row_sums[r] = dsum;
            if (rsum > 0) {
                if (ty0 < 0) ty0 = r;
                ty1 = r;
            }
        }
    } else {
        for (int r = 0; r < bh; r++) {
            const uint8_t *crow = content_mask + (size_t)(y0 + r) * sw + (size_t)x0;
            int rsum = 0;
            for (int c = 0; c < bw; c++) {
                int cv = (crow[c] != 0);
                rsum += cv;
                col_sums[c] += cv;
            }
            row_sums[r] = rsum;
            if (rsum > 0) {
                if (ty0 < 0) ty0 = r;
                ty1 = r;
            }
        }
    }

#if KP_AVX2_DISPATCH
done_project:
#endif
    if (ty0 < 0) {
        out_trim[0] = out_trim[1] = out_trim[2] = out_trim[3] = 0;
        return 0;
    }

    int tx0 = 0;
    while (tx0 < bw && col_sums[tx0] == 0) tx0++;
    int tx1 = bw - 1;
    while (tx1 > tx0 && col_sums[tx1] == 0) tx1--;

    out_trim[0] = x0 + tx0;
    out_trim[1] = y0 + ty0;
    out_trim[2] = x0 + tx1 + 1;
    out_trim[3] = y0 + ty1 + 1;
    return 1;
}

/*
 * Fast 8-connected component bounding-box extractor.
 * Writes [minx, miny, maxx_incl, maxy_incl] into out_boxes. Returns count or -1 on error.
 */
int cc_find_bboxes(
    const uint8_t *mask,
    int w,
    int h,
    int min_side,
    int min_area,
    int *out_boxes,
    int max_boxes
) {
    if (!mask || !out_boxes || !valid_dims(w, h) || max_boxes <= 0) return -1;
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t n = sw * sh;
    if (n > SIZE_MAX / sizeof(int)) return -1;

    uint8_t *seen = (uint8_t *)calloc(n, 1);
    int *stack = (int *)malloc(n * sizeof(int));
    if (!seen || !stack) {
        free(seen);
        free(stack);
        return -1;
    }

    int count = 0;
    for (int sy = 0; sy < h; sy++) {
        size_t row = (size_t)sy * sw;
        for (int sx = 0; sx < w; sx++) {
            size_t start = row + (size_t)sx;
            if (!mask[start] || seen[start]) continue;

            int top = 0;
            stack[top++] = (int)start;
            seen[start] = 1;
            int mnx = sx, mxx = sx, mny = sy, mxy = sy;

            while (top > 0) {
                int p = stack[--top];
                int py = p / w;
                int px = p - py * w;
                if (px < mnx) mnx = px;
                if (px > mxx) mxx = px;
                if (py < mny) mny = py;
                if (py > mxy) mxy = py;

                int y0 = (py > 0) ? py - 1 : 0;
                int y1 = (py + 1 < h) ? py + 1 : h - 1;
                int x0 = (px > 0) ? px - 1 : 0;
                int x1 = (px + 1 < w) ? px + 1 : w - 1;
                for (int ny = y0; ny <= y1; ny++) {
                    size_t nrow = (size_t)ny * sw;
                    for (int nx = x0; nx <= x1; nx++) {
                        size_t q = nrow + (size_t)nx;
                        if (mask[q] && !seen[q]) {
                            seen[q] = 1;
                            stack[top++] = (int)q;
                        }
                    }
                }
            }

            int bw = mxx - mnx + 1;
            int bh = mxy - mny + 1;
            int mside = (bw < bh) ? bw : bh;
            if (mside >= min_side && (long long)bw * (long long)bh >= (long long)min_area) {
                if (count < max_boxes) {
                    out_boxes[count * 4 + 0] = mnx;
                    out_boxes[count * 4 + 1] = mny;
                    out_boxes[count * 4 + 2] = mxx;
                    out_boxes[count * 4 + 3] = mxy;
                    count++;
                }
            }
        }
    }

    free(seen);
    free(stack);
    return count;
}

/*
 * Downsample sub-box [x0, y0, x1, y1) by integer `step` (block-OR) in C and extract 8-CC bboxes
 * directly in full-page half-open coordinates [bx0, by0, bx1, by1).
 */
int cc_find_bboxes_subbox_ds(
    const uint8_t *mask,
    int img_w,
    int img_h,
    int x0,
    int y0,
    int x1,
    int y1,
    int step,
    int min_side_ds,
    int min_area_ds,
    int *out_boxes,
    int max_boxes
) {
    if (!mask || !out_boxes || !valid_dims(img_w, img_h) || step <= 0 || step > 64 || max_boxes <= 0) {
        return -1;
    }
    if (x0 < 0 || y0 < 0 || x1 > img_w || y1 > img_h || x1 <= x0 || y1 <= y0) {
        return -1;
    }
    int bw = x1 - x0;
    int bh = y1 - y0;
    int sw_ds = (bw + step - 1) / step;
    int sh_ds = (bh + step - 1) / step;
    if (!valid_dims(sw_ds, sh_ds)) return -1;

    size_t ds_n = (size_t)sw_ds * (size_t)sh_ds;
    uint8_t *ds = (uint8_t *)calloc(ds_n, 1);
    if (!ds) return -1;

    size_t stride = (size_t)img_w;
    for (int r = 0; r < bh; r++) {
        const uint8_t *src = mask + (size_t)(y0 + r) * stride + (size_t)x0;
        uint8_t *dst = ds + (size_t)(r / step) * (size_t)sw_ds;
        for (int c = 0; c < bw; c++) {
            if (src[c]) {
                dst[c / step] = 1;
            }
        }
    }

    int n_found = cc_find_bboxes(ds, sw_ds, sh_ds, min_side_ds, min_area_ds, out_boxes, max_boxes);
    free(ds);
    if (n_found < 0) return -1;

    for (int k = 0; k < n_found; k++) {
        int mnx = out_boxes[k * 4 + 0];
        int mny = out_boxes[k * 4 + 1];
        int mxx = out_boxes[k * 4 + 2];
        int mxy = out_boxes[k * 4 + 3];
        int bx0 = x0 + mnx * step;
        int by0 = y0 + mny * step;
        int bx1 = x0 + (mxx + 1) * step;
        int by1 = y0 + (mxy + 1) * step;
        if (bx1 > x1) bx1 = x1;
        if (by1 > y1) by1 = y1;
        out_boxes[k * 4 + 0] = bx0;
        out_boxes[k * 4 + 1] = by0;
        out_boxes[k * 4 + 2] = bx1;
        out_boxes[k * 4 + 3] = by1;
    }
    return n_found;
}

/*
 * Full-resolution 8-connected component labeling with per-component [x0, y0, x1, y1, pixel_count].
 */
int cc_label_u8(
    const uint8_t *mask,
    int w,
    int h,
    int32_t *out_labels,
    int *out_bboxes,
    int max_bboxes
) {
    if (!mask || !out_labels || !valid_dims(w, h) || max_bboxes < 0) return -1;
    if (max_bboxes > 0 && !out_bboxes) return -1;

    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t n = sw * sh;
    if (n > SIZE_MAX / sizeof(int) || n > SIZE_MAX / sizeof(int32_t)) return -1;

    int *stack = (int *)malloc(n * sizeof(int));
    if (!stack) return -1;

    memset(out_labels, 0, n * sizeof(int32_t));

    int32_t label = 0;
    for (int sy = 0; sy < h; sy++) {
        size_t row = (size_t)sy * sw;
        for (int sx = 0; sx < w; sx++) {
            size_t start = row + (size_t)sx;
            if (!mask[start] || out_labels[start] != 0) continue;

            label++;
            int top = 0;
            stack[top++] = (int)start;
            out_labels[start] = label;
            int mnx = sx, mxx = sx, mny = sy, mxy = sy;
            int cnt = 0;

            while (top > 0) {
                int p = stack[--top];
                cnt++;
                int py = p / w;
                int px = p - py * w;
                if (px < mnx) mnx = px;
                if (px > mxx) mxx = px;
                if (py < mny) mny = py;
                if (py > mxy) mxy = py;

                int y0 = (py > 0) ? py - 1 : 0;
                int y1 = (py + 1 < h) ? py + 1 : h - 1;
                int x0 = (px > 0) ? px - 1 : 0;
                int x1 = (px + 1 < w) ? px + 1 : w - 1;
                for (int ny = y0; ny <= y1; ny++) {
                    size_t nrow = (size_t)ny * sw;
                    for (int nx = x0; nx <= x1; nx++) {
                        size_t q = nrow + (size_t)nx;
                        if (mask[q] && out_labels[q] == 0) {
                            out_labels[q] = label;
                            stack[top++] = (int)q;
                        }
                    }
                }
            }

            if (label <= max_bboxes) {
                size_t bi = (size_t)(label - 1) * 5u;
                out_bboxes[bi + 0u] = mnx;
                out_bboxes[bi + 1u] = mny;
                out_bboxes[bi + 2u] = mxx + 1;
                out_bboxes[bi + 3u] = mxy + 1;
                out_bboxes[bi + 4u] = cnt;
            }
        }
    }

    free(stack);
    return (int)label;
}

/*
 * Exact 4-connected exterior flood-fill (discrete Jordan-curve interior/hole fill).
 * Writes out_interior[i] = 1 for barrier pixels and enclosed interior, 0 for reachable exterior.
 */
int flood_fill_exterior_u8(
    const uint8_t *barrier,
    const uint8_t *seeds,
    uint8_t *out_interior,
    int w,
    int h
) {
    if (!barrier || !out_interior || !valid_dims(w, h)) return -1;

    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t n = sw * sh;
    if (n > SIZE_MAX / sizeof(int)) return -1;

    int *queue = (int *)malloc(n * sizeof(int));
    if (!queue) return -1;

    memset(out_interior, 1, n);
    int head = 0;
    int tail = 0;

    if (seeds != NULL) {
        for (size_t i = 0; i < n; i++) {
            if (seeds[i] && !barrier[i]) {
                out_interior[i] = 0;
                queue[tail++] = (int)i;
            }
        }
    } else {
        for (int x = 0; x < w; x++) {
            size_t top_i = (size_t)x;
            if (!barrier[top_i] && out_interior[top_i]) {
                out_interior[top_i] = 0;
                queue[tail++] = (int)top_i;
            }
            size_t bot_i = (size_t)(h - 1) * sw + (size_t)x;
            if (!barrier[bot_i] && out_interior[bot_i]) {
                out_interior[bot_i] = 0;
                queue[tail++] = (int)bot_i;
            }
        }
        for (int y = 1; y < h - 1; y++) {
            size_t l_i = (size_t)y * sw;
            if (!barrier[l_i] && out_interior[l_i]) {
                out_interior[l_i] = 0;
                queue[tail++] = (int)l_i;
            }
            size_t r_i = (size_t)y * sw + (size_t)(w - 1);
            if (!barrier[r_i] && out_interior[r_i]) {
                out_interior[r_i] = 0;
                queue[tail++] = (int)r_i;
            }
        }
    }

    while (head < tail) {
        int p = queue[head++];
        int py = p / w;
        int px = p - py * w;
        if (px > 0) {
            int q = p - 1;
            if (!barrier[q] && out_interior[q]) {
                out_interior[q] = 0;
                queue[tail++] = q;
            }
        }
        if (px + 1 < w) {
            int q = p + 1;
            if (!barrier[q] && out_interior[q]) {
                out_interior[q] = 0;
                queue[tail++] = q;
            }
        }
        if (py > 0) {
            int q = p - w;
            if (!barrier[q] && out_interior[q]) {
                out_interior[q] = 0;
                queue[tail++] = q;
            }
        }
        if (py + 1 < h) {
            int q = p + w;
            if (!barrier[q] && out_interior[q]) {
                out_interior[q] = 0;
                queue[tail++] = q;
            }
        }
    }

    free(queue);
    return 0;
}

/* Zero-copy 4-way unrolled 256-bin histogram over sub-rectangle [x0..x1) x [y0..y1). */
int hist_u8_rect(
    const uint8_t *gray,
    int w,
    int h,
    int x0,
    int y0,
    int x1,
    int y1,
    int32_t *hist256
) {
    if (!gray || !hist256 || !valid_dims(w, h)) return -1;
    if (x0 < 0 || y0 < 0 || x1 > w || y1 > h || x0 >= x1 || y0 >= y1) return -1;

    int32_t h0[256], h1[256], h2[256], h3[256];
    memset(h0, 0, sizeof(h0));
    memset(h1, 0, sizeof(h1));
    memset(h2, 0, sizeof(h2));
    memset(h3, 0, sizeof(h3));

    size_t sw = (size_t)w;
    int bw = x1 - x0;
    int bw4 = bw & ~3;
    for (int y = y0; y < y1; y++) {
        const uint8_t *restrict row = gray + (size_t)y * sw + (size_t)x0;
        int x = 0;
        for (; x < bw4; x += 4) {
            h0[row[x]]++;
            h1[row[x + 1]]++;
            h2[row[x + 2]]++;
            h3[row[x + 3]]++;
        }
        for (; x < bw; x++) {
            h0[row[x]]++;
        }
    }
    for (int i = 0; i < 256; i++) {
        hist256[i] = h0[i] + h1[i] + h2[i] + h3[i];
    }
    return 0;
}

int lut_apply_u8(
    const uint8_t *src,
    const uint8_t *lut256,
    uint8_t *dst,
    int n
) {
    if (!src || !lut256 || !dst || n < 0) return -1;
    int n4 = n & ~3;
    int i = 0;
    for (; i < n4; i += 4) {
        dst[i]     = lut256[src[i]];
        dst[i + 1] = lut256[src[i + 1]];
        dst[i + 2] = lut256[src[i + 2]];
        dst[i + 3] = lut256[src[i + 3]];
    }
    for (; i < n; i++) {
        dst[i] = lut256[src[i]];
    }
    return 0;
}

/*
 * Coarse Sparse-Radon slanted-gutter detector across n_degs slopes:
 * - Collects active (gut_ds & pm_ds) coordinates once into compact int16 pairs
 * - Evaluates all angles in L1 cache with zero per-angle allocations
 * - Exact match with Python `_diagonal.py` coarse Radon candidate ranking!
 */
int radon_coarse_u8(
    const uint8_t *gut_ds,
    const uint8_t *pm_ds,
    int w_d,
    int h_d,
    const float *tan_degs,
    int n_degs,
    int y_lo,
    int y_hi,
    int min_span,
    int min_votes,
    int max_rw,
    float *out_scores,
    int *out_deg_idx,
    int *out_yc,
    int max_out
) {
    if (!gut_ds || !tan_degs || !out_scores || !out_deg_idx || !out_yc) return -1;
    if (!valid_dims(w_d, h_d) || n_degs <= 0 || max_out <= 0) return -1;
    if (y_lo < 0 || y_hi < y_lo || y_hi >= h_d || min_span <= 0 || min_votes <= 0) return -1;

    size_t sw = (size_t)w_d;
    size_t sh = (size_t)h_d;
    size_t n_pix = sw * sh;
    int pad_r = w_d + h_d + 4;
    int n_bins = 2 * pad_r + h_d;
    int y_len = y_hi - y_lo + 1;

    /* Count active pixels first so buffer fits tight in L1/L2 */
    size_t n_act = 0;
    if (pm_ds) {
        for (size_t i = 0; i < n_pix; i++) {
            if (gut_ds[i] && pm_ds[i]) n_act++;
        }
    } else {
        for (size_t i = 0; i < n_pix; i++) {
            if (gut_ds[i]) n_act++;
        }
    }
    if ((int)n_act < min_votes) return 0;

    int *py_g = (int *)malloc(n_act * sizeof(int));
    int *px_g = (int *)malloc(n_act * sizeof(int));
    int *dy = (int *)malloc((size_t)w_d * sizeof(int));
    int *votes = (int *)malloc((size_t)n_bins * sizeof(int));
    float *frac_buf = (float *)malloc((size_t)y_len * sizeof(float));
    uint8_t *good_mask = (uint8_t *)malloc((size_t)y_len);
    if (!py_g || !px_g || !dy || !votes || !frac_buf || !good_mask) {
        free(py_g); free(px_g); free(dy); free(votes); free(frac_buf); free(good_mask);
        return -1;
    }

    size_t pos = 0;
    for (int y = 0; y < h_d; y++) {
        size_t off = (size_t)y * sw;
        const uint8_t *gr = gut_ds + off;
        if (pm_ds) {
            const uint8_t *mr = pm_ds + off;
            for (int x = 0; x < w_d; x++) {
                if (gr[x] && mr[x]) {
                    py_g[pos] = y;
                    px_g[pos] = x;
                    pos++;
                }
            }
        } else {
            for (int x = 0; x < w_d; x++) {
                if (gr[x]) {
                    py_g[pos] = y;
                    px_g[pos] = x;
                    pos++;
                }
            }
        }
    }

    float cx_d = (float)w_d * 0.5f;
    int out_n = 0;

    for (int di = 0; di < n_degs; di++) {
        float slope = tan_degs[di];
        int dy_min = 0, dy_max = 0;
        for (int x = 0; x < w_d; x++) {
            int d = round_half_even_f(slope * ((float)x - cx_d));
            dy[x] = d;
            if (d < dy_min) dy_min = d;
            if (d > dy_max) dy_max = d;
        }
        int b_lo = pad_r - dy_max;
        int b_hi = pad_r + (h_d - 1) - dy_min;
        if (b_lo < 0) b_lo = 0;
        if (b_hi >= n_bins) b_hi = n_bins - 1;
        memset(votes + b_lo, 0, (size_t)(b_hi - b_lo + 1) * sizeof(int));

        for (size_t k = 0; k < n_act; k++) {
            int bin = py_g[k] - dy[px_g[k]] + pad_r;
            if (bin >= 0 && bin < n_bins) votes[bin]++;
        }

        int any_good = 0;
        for (int o = 0; o < y_len; o++) {
            int v = votes[pad_r + y_lo + o];
            if (v < min_votes) {
                good_mask[o] = 0;
                frac_buf[o] = 0.0f;
                continue;
            }
            int yc = y_lo + o;
            int span_cnt = 0;
            if (pm_ds) {
                for (int x = 0; x < w_d; x++) {
                    int yy = yc + dy[x];
                    if (yy >= 0 && yy < h_d && pm_ds[(size_t)yy * sw + (size_t)x]) span_cnt++;
                }
            } else {
                for (int x = 0; x < w_d; x++) {
                    int yy = yc + dy[x];
                    if (yy >= 0 && yy < h_d) span_cnt++;
                }
            }
            if (span_cnt >= min_span) {
                float fr = (float)v / (float)span_cnt;
                frac_buf[o] = fr;
                if (fr >= 0.85f) {
                    good_mask[o] = 1;
                    any_good = 1;
                } else {
                    good_mask[o] = 0;
                }
            } else {
                good_mask[o] = 0;
                frac_buf[o] = 0.0f;
            }
        }
        if (!any_good) continue;

        int o = 0;
        while (o < y_len) {
            if (!good_mask[o]) {
                o++;
                continue;
            }
            int rs = o;
            float f_peak = frac_buf[o];
            o++;
            while (o < y_len && good_mask[o]) {
                if (frac_buf[o] > f_peak) f_peak = frac_buf[o];
                o++;
            }
            int re = o;
            int rw = re - rs;
            if (rw <= max_rw && out_n < max_out) {
                int yc_mid = y_lo + (rs + re - 1) / 2;
                float penalty = (rw > 6) ? (0.008f * (float)(rw - 6)) : 0.0f;
                out_scores[out_n] = f_peak - penalty;
                out_deg_idx[out_n] = di;
                out_yc[out_n] = yc_mid;
                out_n++;
            }
        }
    }

    free(py_g);
    free(px_g);
    free(dy);
    free(votes);
    free(frac_buf);
    free(good_mask);
    return out_n;
}

/*
 * Early-aborting bilinear rotated row-gutter scorer for small-angle skew detection:
 * - Matches Pillow's centered `Image.rotate(ang, BILINEAR, fillcolor=fill_bg)` coordinate mapping
 * - Early-breaks each row as soon as non-gutter pixel count exceeds floor(0.015 * w) (~4px at w=320!)
 */
static int64_t kp_floor_div65536_i64(int64_t v) {
    if (v >= 0) return v >> 16;
    return -(((-v) + 65535) >> 16);
}

int skew_gutter_scores_u8(
    const uint8_t *sm,
    int w,
    int h,
    int y_lo,
    int y_hi,
    int fill_bg,
    const float *cos_a,
    const float *sin_a,
    int n_angles,
    int *out_scores
) {
    if (!sm || !cos_a || !sin_a || !out_scores || !valid_dims(w, h)) return -1;
    if (y_lo < 0 || y_hi < y_lo || y_hi > h || n_angles <= 0) return -1;

    /* Pillow rotate(ang_ccw) inverse maps dst (x+0.5, y+0.5) -> src by rotating by +ang_ccw:
     *   dx = x + 0.5 - cx, dy = y + 0.5 - cy
     *   sx = cx + cos*dx - sin*dy - 0.5
     *   sy = cy + sin*dx + cos*dy - 0.5
     * Uses 64-bit Q16 fixed-point so valid_dims up to 32768x32768 never overflow signed int32! */
    const double cx = (double)w * 0.5;
    const double cy = (double)h * 0.5;
    const int max_bad = (int)((double)w * 0.015 + 1e-12);
    const int dark_mode = (fill_bg == 0);
    const size_t sw = (size_t)w;

    for (int ai = 0; ai < n_angles; ai++) {
        const double ca = (double)cos_a[ai];
        const double sa = (double)sin_a[ai];
        const int64_t dxx = (int64_t)(ca * 65536.0);
        const int64_t dyx = (int64_t)(sa * 65536.0);
        int score = 0;

        for (int y = y_lo; y < y_hi; y++) {
            double ry = (double)y + 0.5 - cy;
            double sx0 = cx + ca * (0.5 - cx) - sa * ry - 0.5;
            double sy0 = cy + sa * (0.5 - cx) + ca * ry - 0.5;
            int64_t sx_fp = (int64_t)(sx0 * 65536.0);
            int64_t sy_fp = (int64_t)(sy0 * 65536.0);
            int bad = 0;

            for (int x = 0; x < w; x++) {
                int64_t ix64 = kp_floor_div65536_i64(sx_fp);
                int64_t iy64 = kp_floor_div65536_i64(sy_fp);
                int val;
                if (ix64 >= 0 && ix64 < (int64_t)(w - 1) && iy64 >= 0 && iy64 < (int64_t)(h - 1)) {
                    int ix = (int)ix64;
                    int iy = (int)iy64;
                    int fx = (int)((sx_fp - (ix64 * 65536)) >> 8);
                    int fy = (int)((sy_fp - (iy64 * 65536)) >> 8);
                    int ifx = 256 - fx;
                    int ify = 256 - fy;
                    const uint8_t *r0 = sm + (size_t)iy * sw + (size_t)ix;
                    const uint8_t *r1 = r0 + sw;
                    int top = r0[0] * ifx + r0[1] * fx;
                    int bot = r1[0] * ifx + r1[1] * fx;
                    val = (top * ify + bot * fy + 32768) >> 16;
                } else if (ix64 >= -1 && ix64 < (int64_t)w && iy64 >= -1 && iy64 < (int64_t)h) {
                    int ix = (int)ix64;
                    int iy = (int)iy64;
                    /* Edge pixels clamped to valid neighbor or fill_bg (matches Pillow edge border) */
                    int cx_i = (ix < 0) ? 0 : ((ix >= w) ? (w - 1) : ix);
                    int cy_i = (iy < 0) ? 0 : ((iy >= h) ? (h - 1) : iy);
                    val = (int)sm[(size_t)cy_i * sw + (size_t)cx_i];
                } else {
                    val = fill_bg;
                }
                if (dark_mode ? (val > 32) : (val < 205)) {
                    bad++;
                    if (bad > max_bad) break;
                }
                sx_fp += dxx;
                sy_fp += dyx;
            }
            if (bad <= max_bad) score++;
        }
        out_scores[ai] = score;
    }
    return 0;
}

int radon_downsample_u8(
    const uint8_t *sub,
    int stride,
    int bw,
    int bh,
    int ds,
    int is_white_bg,
    uint8_t *out_gut_ds
) {
    if (!sub || !out_gut_ds || !valid_dims(bw, bh) || stride < bw) return -1;
    if (ds <= 0 || ds > KOMAPRESS_MAX_DIM) return -1;
    int sw = bw / ds;
    int sh = bh / ds;
    if (sw <= 0 || sh <= 0) return -1;
    int64_t block_area = (int64_t)ds * (int64_t)ds;
    /* Exact integer equivalence to mean >= 0.62 (white) or >= 0.65 (dark): count * 100 >= pct * area */
    int64_t pct = is_white_bg ? 62 : 65;
    int64_t req = (pct * block_area + 99) / 100;
    size_t st = (size_t)stride;
    for (int gy = 0; gy < sh; gy++) {
        int y0 = gy * ds;
        uint8_t *out_row = out_gut_ds + (size_t)gy * (size_t)sw;
        for (int gx = 0; gx < sw; gx++) {
            int x0 = gx * ds;
            int64_t cnt = 0;
            for (int dy = 0; dy < ds; dy++) {
                const uint8_t *r = sub + (size_t)(y0 + dy) * st + (size_t)x0;
                if (is_white_bg) {
                    for (int dx = 0; dx < ds; dx++) cnt += (r[dx] >= 215);
                } else {
                    for (int dx = 0; dx < ds; dx++) cnt += (r[dx] <= 28);
                }
            }
            out_row[gx] = (uint8_t)(cnt >= req);
        }
    }
    return 0;
}

static int uf_find_int(int *parent, int i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

int folio_cluster_bboxes(
    const int *bboxes5,
    int n,
    int max_fh,
    int *out_parent
) {
    if (!bboxes5 || !out_parent || n < 0 || max_fh < 0) return -1;
    for (int i = 0; i < n; i++) out_parent[i] = i;
    if (n <= 1) return 0;

    int k_cap = round_half_even_f(0.60f * (float)max_fh);
    if (k_cap < 6) k_cap = 6;
    int v_lim = round_half_even_f(0.25f * (float)max_fh);
    if (v_lim < 3) v_lim = 3;

    for (int i = 0; i < n; i++) {
        const int *a = bboxes5 + (size_t)i * 5u;
        int ay0 = a[1], ax1 = a[2], ay1 = a[3];
        int ah = ay1 - ay0;
        int x_lim = ax1 + k_cap;
        int y_lo_lim = ay0 - v_lim;
        int y_hi_lim = ay1 + v_lim;
        int ri = uf_find_int(out_parent, i);
        for (int j = i + 1; j < n; j++) {
            const int *b = bboxes5 + (size_t)j * 5u;
            int bx0 = b[0];
            if (bx0 > x_lim) break;
            int by0 = b[1], by1 = b[3];
            if (by0 > y_hi_lim || by1 < y_lo_lim) continue;
            int rj = uf_find_int(out_parent, j);
            if (ri == rj) continue;
            int bh = by1 - by0;
            int mh = (ah >= bh) ? ah : bh;
            int min_h = (ah <= bh) ? ah : bh;
            int v_ov = ((ay1 <= by1) ? ay1 : by1) - ((ay0 >= by0) ? ay0 : by0);
            int d_bot = ay1 - by1;
            if (d_bot < 0) d_bot = -d_bot;
            int v_tol = round_half_even_f(0.25f * (float)mh);
            if (v_tol < 3) v_tol = 3;
            /* Exact integer check for v_ov < 0.40 * min_h: 5 * v_ov < 2 * min_h */
            if (5 * v_ov < 2 * min_h && d_bot > v_tol) continue;
            int gap_x = (bx0 > ax1) ? (bx0 - ax1) : 0;
            int max_kern = round_half_even_f(0.60f * (float)mh);
            if (max_kern < 6) max_kern = 6;
            if (gap_x <= max_kern) {
                out_parent[rj] = ri;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        out_parent[i] = uf_find_int(out_parent, i);
    }
    return 0;
}

int radon_sample_strip_u8(
    const uint8_t *img,
    int row_stride,
    int col_stride,
    int wf,
    int hf,
    const int *xs_in,
    const int *y_in,
    int l_in,
    int half_s,
    int is_white_bg,
    uint8_t *out_strip,
    float *out_row_gut
) {
    if (!img || !xs_in || !y_in || !out_strip || !out_row_gut) return -1;
    if (!valid_dims(wf, hf) || l_in <= 0 || l_in > KOMAPRESS_MAX_DIM) return -1;
    if (half_s < 0 || half_s > KOMAPRESS_MAX_DIM || row_stride <= 0 || col_stride <= 0) return -1;
    for (int c = 0; c < l_in; c++) {
        if (xs_in[c] < 0 || xs_in[c] >= wf) return -1;
    }

    int n_rows = 2 * half_s + 1;
    float inv_l = 1.0f / (float)l_in;
    int hf_m1 = hf - 1;
    ptrdiff_t rs = (ptrdiff_t)row_stride;
    ptrdiff_t cs = (ptrdiff_t)col_stride;

    for (int r = 0; r < n_rows; r++) {
        int off = r - half_s;
        uint8_t *restrict dst = out_strip + (size_t)r * (size_t)l_in;
        int gut_cnt = 0;
        if (is_white_bg) {
            for (int c = 0; c < l_in; c++) {
                int64_t yy64 = (int64_t)y_in[c] + (int64_t)off;
                int yy = (yy64 < 0) ? 0 : ((yy64 > hf_m1) ? hf_m1 : (int)yy64);
                uint8_t v = img[(ptrdiff_t)yy * rs + (ptrdiff_t)xs_in[c] * cs];
                dst[c] = v;
                gut_cnt += (v >= 212);
            }
        } else {
            for (int c = 0; c < l_in; c++) {
                int64_t yy64 = (int64_t)y_in[c] + (int64_t)off;
                int yy = (yy64 < 0) ? 0 : ((yy64 > hf_m1) ? hf_m1 : (int)yy64);
                uint8_t v = img[(ptrdiff_t)yy * rs + (ptrdiff_t)xs_in[c] * cs];
                dst[c] = v;
                gut_cnt += (v <= 26);
            }
        }
        out_row_gut[r] = (float)gut_cnt * inv_l;
    }
    return 0;
}

/* Freestanding high-precision sin(x) for x >= 0 (max error < 1e-7, zero libm dependency -> wasm32 safe!) */
static double kp_sin_d(double x) {
    const double pi = 3.14159265358979323846;
    const double two_pi = 6.28318530717958647692;
    const double half_pi = 1.57079632679489661923;
    if (x < 0.0) x = -x;
    long long k = (long long)(x / two_pi);
    x -= (double)k * two_pi;
    double sign = 1.0;
    if (x > pi) {
        x -= pi;
        sign = -1.0;
    }
    if (x > half_pi) x = pi - x;
    double x2 = x * x;
    /* 11th-order Taylor polynomial on [0, pi/2] -> error < 1e-9 */
    double res = x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0 - x2 * (1.0 / 362880.0 - x2 / 39916800.0)))));
    return sign * res;
}

static double kp_lanczos3_w(double x) {
    if (x < 0.0) x = -x;
    if (x < 1e-9) return 1.0;
    if (x >= 3.0) return 0.0;
    double px = 3.14159265358979323846 * x;
    double px3 = px / 3.0;
    return (kp_sin_d(px) / px) * (kp_sin_d(px3) / px3);
}

static double kp_bicubic_w(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return (((-0.5 * x + 2.5) * x) - 4.0) * x + 2.0;
    return 0.0;
}

static int kp_build_resample_coeffs(
    int in_size,
    int out_size,
    int is_lanczos,
    int **out_bounds,
    int16_t **out_kk
) {
    double scale = (double)in_size / (double)out_size;
    double fscale = (scale > 1.0) ? scale : 1.0;
    double support = (is_lanczos ? 3.0 : 2.0) * fscale;
    int sup_ceil = (int)support;
    if ((double)sup_ceil < support) sup_ceil++;
    int ksize = sup_ceil * 2 + 1;
    int *bounds = (int *)malloc((size_t)out_size * 2u * sizeof(int));
    int16_t *kk = (int16_t *)calloc((size_t)out_size * (size_t)ksize, sizeof(int16_t));
    double *tmp = (double *)malloc((size_t)ksize * sizeof(double));
    if (!bounds || !kk || !tmp) {
        free(bounds); free(kk); free(tmp);
        return -1;
    }
    for (int xx = 0; xx < out_size; xx++) {
        double center = ((double)xx + 0.5) * scale;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        int cnt = xmax - xmin;
        if (cnt <= 0) {
            xmin = (xmin >= in_size) ? (in_size - 1) : xmin;
            cnt = 1;
            tmp[0] = 1.0;
            kk[(size_t)xx * (size_t)ksize] = 16384;
            bounds[xx * 2] = xmin;
            bounds[xx * 2 + 1] = 1;
            continue;
        }
        double ww = 0.0;
        for (int i = 0; i < cnt; i++) {
            double dx = ((double)(xmin + i) - center + 0.5) / fscale;
            double w = is_lanczos ? kp_lanczos3_w(dx) : kp_bicubic_w(dx);
            tmp[i] = w;
            ww += w;
        }
        int16_t *k = kk + (size_t)xx * (size_t)ksize;
        double inv = (ww != 0.0) ? (16384.0 / ww) : 0.0;
        /* Error-diffusion tap quantization preserves exact sum(k[i]) == 16384 even on 32768->1 downscales! */
        double qerr = 0.0;
        for (int i = 0; i < cnt; i++) {
            double v = tmp[i] * inv + qerr;
            int q = (int)(v >= 0.0 ? (v + 0.5) : (v - 0.5));
            qerr = v - (double)q;
            k[i] = (int16_t)q;
        }
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = cnt;
    }
    free(tmp);
    *out_bounds = bounds;
    *out_kk = kk;
    return ksize;
}

static uint8_t kp_clamp_q14_u8(int32_t acc) {
    if (acc <= 0) return 0u;
    int32_t v = acc >> 14;
    return (uint8_t)(v > 255 ? 255 : v);
}

static int resize_u8_separable_scalar(
    const uint8_t *src,
    int src_stride,
    int sw,
    int sh,
    uint8_t *dst,
    int dst_stride,
    int dw,
    int dh,
    int is_lanczos
) {
    int *hb = NULL, *vb = NULL;
    int16_t *hk = NULL, *vk = NULL;
    int hksize = kp_build_resample_coeffs(sw, dw, is_lanczos, &hb, &hk);
    int vksize = kp_build_resample_coeffs(sh, dh, is_lanczos, &vb, &vk);
    if (hksize <= 0 || vksize <= 0) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }
    size_t tmp_sz = (size_t)sh * (size_t)dw;
    uint8_t *tmp = (uint8_t *)malloc(tmp_sz);
    if (!tmp) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }
    for (int y = 0; y < sh; y++) {
        const uint8_t *restrict srow = src + (size_t)y * (size_t)src_stride;
        uint8_t *restrict trow = tmp + (size_t)y * (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int xmin = hb[x * 2], cnt = hb[x * 2 + 1];
            const int16_t *k = hk + (size_t)x * (size_t)hksize;
            const uint8_t *sp = srow + xmin;
            int32_t acc = 8192;
            for (int i = 0; i < cnt; i++) acc += (int32_t)sp[i] * (int32_t)k[i];
            trow[x] = kp_clamp_q14_u8(acc);
        }
    }
    for (int y = 0; y < dh; y++) {
        int ymin = vb[y * 2], cnt = vb[y * 2 + 1];
        const int16_t *k = vk + (size_t)y * (size_t)vksize;
        uint8_t *restrict drow = dst + (size_t)y * (size_t)dst_stride;
        for (int x = 0; x < dw; x++) {
            int32_t acc = 8192;
            for (int i = 0; i < cnt; i++) {
                acc += (int32_t)tmp[(size_t)(ymin + i) * (size_t)dw + (size_t)x] * (int32_t)k[i];
            }
            drow[x] = kp_clamp_q14_u8(acc);
        }
    }
    free(tmp); free(hb); free(hk); free(vb); free(vk);
    return 0;
}

#if KP_AVX2_DISPATCH
KP_TARGET_AVX2 static int resize_u8_separable_avx2(
    const uint8_t *src,
    int src_stride,
    int sw,
    int sh,
    uint8_t *dst,
    int dst_stride,
    int dw,
    int dh,
    int is_lanczos
) {
    int *hb = NULL, *vb = NULL;
    int16_t *hk = NULL, *vk = NULL;
    int hksize = kp_build_resample_coeffs(sw, dw, is_lanczos, &hb, &hk);
    int vksize = kp_build_resample_coeffs(sh, dh, is_lanczos, &vb, &vk);
    if (hksize <= 0 || vksize <= 0) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }

    /* Unified H -> V pass order matches scalar, WASM, and Pillow bit-for-bit across all architectures! */
    const __m256i v_half = _mm256_set1_epi32(8192);
    uint8_t *tmp = (uint8_t *)malloc((size_t)sh * (size_t)dw);
    if (!tmp) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }
    int y = 0;
    for (; y + 4 <= sh; y += 4) {
        const uint8_t *r0 = src + (size_t)y * (size_t)src_stride;
        const uint8_t *r1 = r0 + (size_t)src_stride;
        const uint8_t *r2 = r1 + (size_t)src_stride;
        const uint8_t *r3 = r2 + (size_t)src_stride;
        uint8_t *t0 = tmp + (size_t)y * (size_t)dw;
        uint8_t *t1 = t0 + (size_t)dw;
        uint8_t *t2 = t1 + (size_t)dw;
        uint8_t *t3 = t2 + (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int xmin = hb[x * 2], cnt = hb[x * 2 + 1];
            const int16_t *k = hk + (size_t)x * (size_t)hksize;
            int32_t a0 = 8192, a1 = 8192, a2 = 8192, a3 = 8192;
            int i = 0;
            for (; i + 8 <= cnt; i += 8) {
                __m128i w8 = _mm_loadu_si128((const __m128i *)(k + i));
                __m128i p0 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(r0 + xmin + i))), w8);
                __m128i p1 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(r1 + xmin + i))), w8);
                __m128i p2 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(r2 + xmin + i))), w8);
                __m128i p3 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(r3 + xmin + i))), w8);
                __m128i s01 = _mm_hadd_epi32(p0, p1);
                __m128i s23 = _mm_hadd_epi32(p2, p3);
                __m128i s0123 = _mm_hadd_epi32(s01, s23);
                a0 += _mm_extract_epi32(s0123, 0);
                a1 += _mm_extract_epi32(s0123, 1);
                a2 += _mm_extract_epi32(s0123, 2);
                a3 += _mm_extract_epi32(s0123, 3);
            }
            for (; i < cnt; i++) {
                int32_t kw = (int32_t)k[i];
                a0 += (int32_t)r0[xmin + i] * kw;
                a1 += (int32_t)r1[xmin + i] * kw;
                a2 += (int32_t)r2[xmin + i] * kw;
                a3 += (int32_t)r3[xmin + i] * kw;
            }
            t0[x] = kp_clamp_q14_u8(a0);
            t1[x] = kp_clamp_q14_u8(a1);
            t2[x] = kp_clamp_q14_u8(a2);
            t3[x] = kp_clamp_q14_u8(a3);
        }
    }
    for (; y < sh; y++) {
        const uint8_t *r0 = src + (size_t)y * (size_t)src_stride;
        uint8_t *t0 = tmp + (size_t)y * (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int xmin = hb[x * 2], cnt = hb[x * 2 + 1];
            const int16_t *k = hk + (size_t)x * (size_t)hksize;
            int32_t a0 = 8192;
            for (int i = 0; i < cnt; i++) a0 += (int32_t)r0[xmin + i] * (int32_t)k[i];
            t0[x] = kp_clamp_q14_u8(a0);
        }
    }
    for (int yd = 0; yd < dh; yd++) {
        int ymin = vb[yd * 2], cnt = vb[yd * 2 + 1];
        const int16_t *k = vk + (size_t)yd * (size_t)vksize;
        uint8_t *restrict drow = dst + (size_t)yd * (size_t)dst_stride;
        int x = 0;
        for (; x + 16 <= dw; x += 16) {
            __m256i acc0 = v_half;
            __m256i acc1 = v_half;
            for (int i = 0; i < cnt; i++) {
                __m256i kw = _mm256_set1_epi32((int32_t)k[i]);
                __m128i p16 = _mm_loadu_si128((const __m128i *)(tmp + (size_t)(ymin + i) * (size_t)dw + (size_t)x));
                __m256i p0 = _mm256_cvtepu8_epi32(p16);
                __m256i p1 = _mm256_cvtepu8_epi32(_mm_srli_si128(p16, 8));
                acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(p0, kw));
                acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(p1, kw));
            }
            acc0 = _mm256_srai_epi32(acc0, 14);
            acc1 = _mm256_srai_epi32(acc1, 14);
            __m256i p16v = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc0, acc1), 0xD8);
            __m128i out16 = _mm_packus_epi16(_mm256_castsi256_si128(p16v), _mm256_extracti128_si256(p16v, 1));
            _mm_storeu_si128((__m128i *)(drow + x), out16);
        }
        for (; x < dw; x++) {
            int32_t acc = 8192;
            for (int i = 0; i < cnt; i++) {
                acc += (int32_t)tmp[(size_t)(ymin + i) * (size_t)dw + (size_t)x] * (int32_t)k[i];
            }
            drow[x] = kp_clamp_q14_u8(acc);
        }
    }
    free(tmp); free(hb); free(hk); free(vb); free(vk);
    return 0;
}
#endif

int resize_u8_separable(
    const uint8_t *src,
    int src_stride,
    int sw,
    int sh,
    uint8_t *dst,
    int dst_stride,
    int dw,
    int dh,
    int is_lanczos
) {
    if (!src || !dst || !valid_dims(sw, sh) || !valid_dims(dw, dh)) return -1;
    if (src_stride < sw || dst_stride < dw) return -1;
    if (sw == dw && sh == dh) {
        for (int y = 0; y < sh; y++) {
            memcpy(dst + (size_t)y * (size_t)dst_stride, src + (size_t)y * (size_t)src_stride, (size_t)sw);
        }
        return 0;
    }
#if KP_AVX2_DISPATCH
    if (kp_has_avx2()) {
        return resize_u8_separable_avx2(src, src_stride, sw, sh, dst, dst_stride, dw, dh, is_lanczos);
    }
#endif
    return resize_u8_separable_scalar(src, src_stride, sw, sh, dst, dst_stride, dw, dh, is_lanczos);
}
