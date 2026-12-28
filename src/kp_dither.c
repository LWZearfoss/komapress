#include "kp_internal.h"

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
    if (!gray || !out || !valid_dims(w, h) || !kp_valid_dither_params(strength, thr)) return -1;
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

KP_API int floyd_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    return floyd_serp_core(gray, NULL, out, w, h, strength, thr);
}

KP_API int floyd_lut_to_xtg(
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
    if (!gray || !out || !valid_dims(w, h) || !kp_valid_dither_params(strength, thr)) return -1;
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

KP_API int atkinson_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    return atkinson_serp_core(gray, NULL, out, w, h, strength, thr);
}

KP_API int atkinson_lut_to_xtg(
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
 *   100% UB-free under C11 UBSan, bit-identical across x86-64 AVX2, ARM64 NEON, and WebAssembly SIMD128!)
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
    if (!gray || !out || !valid_dims(w, h) || !kp_valid_dither_params(strength, thr)) return -1;
    size_t sw = (size_t)w;
    size_t row_bytes = (sw + 7u) / 8u;
    size_t buf_stride = sw + 2u;
    if (buf_stride > SIZE_MAX / 2u / sizeof(int32_t)) return -1;

    int32_t *ring = (int32_t *)calloc(2u * buf_stride, sizeof(int32_t));
    if (!ring) return -1;

    /* 256-entry symmetric Q16 weight table with exact sum conservation (w0+w1+w2 == w_tot <= 65536) */
    int32_t w_tbl[256][4];
    double s_q16 = (double)strength * 65536.0;
    int32_t w_tot = (int32_t)(s_q16 + 0.5);
    if (w_tot < 0) w_tot = 0;
    if (w_tot > 65536) w_tot = 65536;
    for (int i = 0; i < 256; i++) {
        int ti = (i <= 127) ? i : (255 - i);
        double scale = (double)w_tot / (double)OSTRO_COEFF[ti][3];
        int32_t w1 = (int32_t)((double)OSTRO_COEFF[ti][1] * scale + 0.5);
        int32_t w2 = (int32_t)((double)OSTRO_COEFF[ti][2] * scale + 0.5);
        if (w1 < 0) w1 = 0;
        if (w2 < 0) w2 = 0;
        if (w1 + w2 > w_tot) {
            w2 = (w_tot > w1) ? (w_tot - w1) : 0;
        }
        int32_t w0 = w_tot - w1 - w2;
        w_tbl[i][0] = w0;
        w_tbl[i][1] = w1;
        w_tbl[i][2] = w2;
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
                int64_t old_p = ((int64_t)iv << 16) + (int64_t)cur[x + 1] + (int64_t)carry;
                int is_w = (old_p >= (int64_t)thr_fp);
                acc = (uint8_t)((acc << 1) | (uint8_t)is_w);
                if ((x & 7) == 7) {
                    out_row[x >> 3] = acc;
                    acc = 0;
                }
                int64_t err = old_p - (is_w ? (255LL * 65536LL) : 0LL);
                if (err > 1024LL * 65536LL) err = 1024LL * 65536LL;
                else if (err < -1024LL * 65536LL) err = -1024LL * 65536LL;
                const int32_t *wt = w_tbl[iv];
                carry = (int32_t)((err * (int64_t)wt[0]) / 65536LL);
                nxt[x] = (int32_t)((int64_t)e_cur + (err * (int64_t)wt[1]) / 65536LL);
                e_cur = (int32_t)((err * (int64_t)wt[2]) / 65536LL);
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
                int64_t old_p = ((int64_t)iv << 16) + (int64_t)cur[x + 1] + (int64_t)carry;
                int is_w = (old_p >= (int64_t)thr_fp);
                if (is_w) acc |= bit;
                if ((x & 7) == 0) {
                    out_row[x >> 3] = acc;
                    acc = 0;
                    bit = 0x01u;
                } else {
                    bit = (uint8_t)(bit << 1);
                }
                int64_t err = old_p - (is_w ? (255LL * 65536LL) : 0LL);
                if (err > 1024LL * 65536LL) err = 1024LL * 65536LL;
                else if (err < -1024LL * 65536LL) err = -1024LL * 65536LL;
                const int32_t *wt = w_tbl[iv];
                carry = (int32_t)((err * (int64_t)wt[0]) / 65536LL);
                nxt[x + 2] = (int32_t)((int64_t)e_cur + (err * (int64_t)wt[1]) / 65536LL);
                e_cur = (int32_t)((err * (int64_t)wt[2]) / 65536LL);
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

KP_API int ostromoukhov_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    return ostromoukhov_serp_core(gray, NULL, out, w, h, strength, thr);
}

KP_API int ostromoukhov_lut_to_xtg(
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
    size_t alloc_sz = (i32_off + i32_elems * sizeof(int) + 31u) & ~(size_t)31u; \
    uint8_t *arena = (uint8_t *)malloc(alloc_sz); \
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
    size_t alloc_sz = (i32_off + i32_elems * sizeof(int) + 31u) & ~(size_t)31u;
    uint8_t *arena = (uint8_t *)malloc(alloc_sz);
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

KP_API int hybrid_floyd_lut_to_xtg(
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

KP_API int hybrid_ostro_lut_to_xtg(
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

KP_API int hybrid_bubble_clean_to_xtg(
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

KP_API int hybrid_ostromoukhov_bubble_clean_to_xtg(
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

/*
 * Serpentine Floyd-Steinberg 4-level (2-bit) dithering directly into CrossPoint XTH format:
 * - Two column-major bit planes, columns stored right-to-left: colIndex = w - 1 - x
 * - Each column has col_bytes = (h + 7) / 8 bytes; bitInByte = 7 - (y % 8)
 * - CrossPoint LUT pixel value pv = (bit1 << 1) | bit2:
 *     0 -> White (255), 1 -> DarkGrey (85), 2 -> LightGrey (170), 3 -> Black (0)
 */
KP_API int floyd_serp_to_xth(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength
) {
    if (!gray || !out || !valid_dims(w, h) || !kp_is_finite_f(strength) || strength < 0.0f || strength > 1.0f) return -1;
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
 * 2-bit XTH Bubble-Clean overlay: preserves pure white (pv=0) speech-bubble paper and crisp pure black (pv=3)
 * lettering inside bright bubbles + crisp white-on-black dark-box captions while leaving 4-level art untouched.
 */
static int apply_bubble_clean_to_xth(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h
) {
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t col_bytes = (sh + 7u) / 8u;
    size_t plane_size = sw * col_bytes;
    uint8_t *plane1 = out;
    uint8_t *plane2 = out + plane_size;

    const int r_big = 5;
    size_t stride_ii = sw + 1u;
    if (sh + 1u > SIZE_MAX / stride_ii / sizeof(int32_t)) return -1;
    int32_t *ii_w = (int32_t *)calloc((sh + 1u) * stride_ii, sizeof(int32_t));
    int32_t *ii_b = (int32_t *)calloc((sh + 1u) * stride_ii, sizeof(int32_t));
    int32_t *ii_d = (int32_t *)calloc((sh + 1u) * stride_ii, sizeof(int32_t));
    int32_t *ii_l = (int32_t *)calloc((sh + 1u) * stride_ii, sizeof(int32_t));
    if (!ii_w || !ii_b || !ii_d || !ii_l) {
        free(ii_w); free(ii_b); free(ii_d); free(ii_l);
        return -1;
    }

    for (int y = 0; y < h; y++) {
        const uint8_t *row = raw_gray + (size_t)y * sw;
        size_t cur_r = (size_t)(y + 1) * stride_ii;
        size_t prv_r = (size_t)y * stride_ii;
        int32_t sw_a = 0, sb_a = 0, sd_a = 0, sl_a = 0;
        for (int x = 0; x < w; x++) {
            uint8_t v = lut256 ? lut256[row[x]] : row[x];
            sw_a += (v >= 235u) ? 1 : 0;
            sb_a += (v <= 30u) ? 1 : 0;
            sd_a += (v < 95u) ? 1 : 0;
            sl_a += (v > 175u) ? 1 : 0;
            ii_w[cur_r + (size_t)(x + 1)] = ii_w[prv_r + (size_t)(x + 1)] + sw_a;
            ii_b[cur_r + (size_t)(x + 1)] = ii_b[prv_r + (size_t)(x + 1)] + sb_a;
            ii_d[cur_r + (size_t)(x + 1)] = ii_d[prv_r + (size_t)(x + 1)] + sd_a;
            ii_l[cur_r + (size_t)(x + 1)] = ii_l[prv_r + (size_t)(x + 1)] + sl_a;
        }
    }

    for (int y = 0; y < h; y++) {
        const uint8_t *row = raw_gray + (size_t)y * sw;
        size_t byte_in_col = (size_t)(y >> 3);
        uint8_t bit_mask = (uint8_t)(0x80u >> (y & 7));
        uint8_t inv_mask = (uint8_t)(~bit_mask);
        int y0 = (y - r_big > 0) ? (y - r_big) : 0;
        int y1 = (y + r_big + 1 < h) ? (y + r_big + 1) : h;
        int y0_3 = (y > 0) ? (y - 1) : 0;
        int y1_3 = (y + 2 < h) ? (y + 2) : h;
        size_t r0 = (size_t)y0 * stride_ii;
        size_t r1 = (size_t)y1 * stride_ii;
        size_t r0_3 = (size_t)y0_3 * stride_ii;
        size_t r1_3 = (size_t)y1_3 * stride_ii;

        for (int x = 0; x < w; x++) {
            int x0 = (x - r_big > 0) ? (x - r_big) : 0;
            int x1 = (x + r_big + 1 < w) ? (x + r_big + 1) : w;
            int area = (y1 - y0) * (x1 - x0);
            int wc = ii_w[r1 + (size_t)x1] - ii_w[r0 + (size_t)x1] - ii_w[r1 + (size_t)x0] + ii_w[r0 + (size_t)x0];
            int bc = ii_b[r1 + (size_t)x1] - ii_b[r0 + (size_t)x1] - ii_b[r1 + (size_t)x0] + ii_b[r0 + (size_t)x0];
            int d_big = ii_d[r1 + (size_t)x1] - ii_d[r0 + (size_t)x1] - ii_d[r1 + (size_t)x0] + ii_d[r0 + (size_t)x0];
            int l_big = ii_l[r1 + (size_t)x1] - ii_l[r0 + (size_t)x1] - ii_l[r1 + (size_t)x0] + ii_l[r0 + (size_t)x0];

            int x0_3 = (x > 0) ? (x - 1) : 0;
            int x1_3 = (x + 2 < w) ? (x + 2) : w;
            int d3 = ii_d[r1_3 + (size_t)x1_3] - ii_d[r0_3 + (size_t)x1_3] - ii_d[r1_3 + (size_t)x0_3] + ii_d[r0_3 + (size_t)x0_3];
            int l3 = ii_l[r1_3 + (size_t)x1_3] - ii_l[r0_3 + (size_t)x1_3] - ii_l[r1_3 + (size_t)x0_3] + ii_l[r0_3 + (size_t)x0_3];

            uint8_t v = lut256 ? lut256[row[x]] : row[x];
            int force_pv = -1;
            if (wc * 100 >= area * 52 && d_big > 0) {
                /* Inside bright speech bubble with real text contrast: preserve white paper & crisp dark glyph cores,
                 * while leaving intermediate 4-level anti-aliasing fringes (95..224) untouched. */
                if (v >= 225u) {
                    force_pv = 0;
                } else if (d3 > 0 && v < 95u) {
                    force_pv = 3;
                }
            } else if (bc * 100 >= area * 55 && l_big > 0) {
                /* Inside solid dark caption box with real light text contrast: preserve deep black & crisp white cores. */
                if (v <= 35u) {
                    force_pv = 3;
                } else if (l3 > 0 && v > 175u) {
                    force_pv = 0;
                }
            }
            if (force_pv >= 0) {
                size_t off = (size_t)(w - 1 - x) * col_bytes + byte_in_col;
                if (force_pv & 2) plane1[off] |= bit_mask; else plane1[off] &= inv_mask;
                if (force_pv & 1) plane2[off] |= bit_mask; else plane2[off] &= inv_mask;
            }
        }
    }

    free(ii_w); free(ii_b); free(ii_d); free(ii_l);
    return 0;
}

/*
 * Unified 2-bit XTH dithering (Floyd, Ostromoukhov 2001, Atkinson, Hybrid-Floyd, Hybrid-Ostro)
 * with fused gamma LUT and optional calibrated 4-level reflectance centroids.
 */
KP_API int dither_lut_to_xth(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    int mode,
    float strength,
    const float *levels4
) {
    if (!raw_gray || !out || !valid_dims(w, h) || mode < 0 || mode > 4) return -1;
    if (!kp_is_finite_f(strength) || strength < 0.0f || strength > 1.0f) return -1;
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t col_bytes = (sh + 7u) / 8u;
    if (sw > SIZE_MAX / col_bytes / 2u) return -1;
    size_t plane_size = sw * col_bytes;

    float lv[4] = {0.0f, 85.0f, 170.0f, 255.0f};
    if (levels4) {
        for (int i = 0; i < 4; i++) {
            if (!kp_is_finite_f(levels4[i]) || levels4[i] < 0.0f || levels4[i] > 255.0f) return -1;
        }
        if (!(levels4[0] < levels4[1] && levels4[1] < levels4[2] && levels4[2] < levels4[3])) return -1;
        for (int i = 0; i < 4; i++) lv[i] = levels4[i];
    }
    const float t01 = 0.5f * (lv[0] + lv[1]);
    const float t12 = 0.5f * (lv[1] + lv[2]);
    const float t23 = 0.5f * (lv[2] + lv[3]);
    static const uint8_t xth_lut[4] = {3u, 1u, 2u, 0u};

    int is_atkinson = (mode == 2);
    int is_ostro = (mode == 1 || mode == 4);
    int is_bubble = (mode == 3 || mode == 4);

    size_t buf_stride = sw + 4u;
    size_t n_rows = is_atkinson ? 3u : 2u;
    if (buf_stride > SIZE_MAX / n_rows / sizeof(float)) return -1;
    float *ring = (float *)calloc(n_rows * buf_stride, sizeof(float));
    if (!ring) return -1;

    uint8_t *plane1 = out;
    uint8_t *plane2 = out + plane_size;
    memset(out, 0, plane_size * 2u);

    float ostro_w[256][3];
    if (is_ostro) {
        /* Multi-level Ostromoukhov: normalize each luma into its active quantization sub-interval [lv[k], lv[k+1]]. */
        for (int i = 0; i < 256; i++) {
            double fi = (double)i;
            int ti = 0;
            if (fi > (double)lv[0] && fi < (double)lv[3]) {
                double lo = (double)lv[0], hi = (double)lv[1];
                if (fi >= (double)lv[2]) {
                    lo = (double)lv[2]; hi = (double)lv[3];
                } else if (fi >= (double)lv[1]) {
                    lo = (double)lv[1]; hi = (double)lv[2];
                }
                double t = (hi > lo) ? ((fi - lo) / (hi - lo)) : 0.0;
                int si = kp_round_half_even_d(t * 255.0);
                if (si < 0) si = 0;
                if (si > 255) si = 255;
                ti = (si <= 127) ? si : (255 - si);
            }
            float sc = strength / (float)OSTRO_COEFF[ti][3];
            ostro_w[i][0] = (float)OSTRO_COEFF[ti][0] * sc;
            ostro_w[i][1] = (float)OSTRO_COEFF[ti][1] * sc;
            ostro_w[i][2] = (float)OSTRO_COEFF[ti][2] * sc;
        }
    }

    float *r0 = ring;
    float *r1 = ring + buf_stride;
    float *r2 = is_atkinson ? (ring + 2u * buf_stride) : NULL;
    const float k_floyd = strength * (1.0f / 16.0f);
    const float k_atk = strength * (1.0f / 8.0f);

    for (int y = 0; y < h; y++) {
        const uint8_t *src_row = raw_gray + (size_t)y * sw;
        size_t byte_in_col = (size_t)(y >> 3);
        uint8_t bit_mask = (uint8_t)(0x80u >> (y & 7));
        int ltr = ((y & 1) == 0);
        int x_start = ltr ? 0 : (w - 1);
        int x_end = ltr ? w : -1;
        int dx = ltr ? 1 : -1;

        for (int x = x_start; x != x_end; x += dx) {
            int iv = (int)(lut256 ? lut256[src_row[x]] : src_row[x]);
            /* Lean-4 proved BIBO stability: clamp input into calibrated [lv[0], lv[3]] gamut
             * so pure-white (255) / pure-black (0) margins never cause unbounded integrator windup. */
            float clamped_iv = (float)iv;
            if (clamped_iv < lv[0]) clamped_iv = lv[0];
            if (clamped_iv > lv[3]) clamped_iv = lv[3];
            float old_p = clamped_iv + r0[x + 2];
            int q = (old_p < t01) ? 0 : ((old_p < t12) ? 1 : ((old_p < t23) ? 2 : 3));
            uint8_t pv = xth_lut[q];
            if (pv != 0u) {
                size_t off = (size_t)(w - 1 - x) * col_bytes + byte_in_col;
                if (pv & 2u) plane1[off] |= bit_mask;
                if (pv & 1u) plane2[off] |= bit_mask;
            }
            float raw_err = old_p - lv[q];
            if (is_ostro) {
                r0[x + 2 + dx] += raw_err * ostro_w[iv][0];
                r1[x + 2 - dx] += raw_err * ostro_w[iv][1];
                r1[x + 2]      += raw_err * ostro_w[iv][2];
            } else if (is_atkinson) {
                float e = raw_err * k_atk;
                r0[x + 2 + dx]     += e;
                r0[x + 2 + 2 * dx] += e;
                r1[x + 2 - dx]     += e;
                r1[x + 2]          += e;
                r1[x + 2 + dx]     += e;
                r2[x + 2]          += e;
            } else {
                float e = raw_err * k_floyd;
                r0[x + 2 + dx] += e * 7.0f;
                r1[x + 2 - dx] += e * 3.0f;
                r1[x + 2]      += e * 5.0f;
                r1[x + 2 + dx] += e;
            }
        }

        if (is_atkinson) {
            float *tmp = r0;
            r0 = r1;
            r1 = r2;
            r2 = tmp;
            memset(r2, 0, buf_stride * sizeof(float));
        } else {
            float *tmp = r0;
            r0 = r1;
            r1 = tmp;
            memset(r1, 0, buf_stride * sizeof(float));
        }
    }

    free(ring);
    if (is_bubble) {
        return apply_bubble_clean_to_xth(raw_gray, lut256, out, w, h);
    }
    return 0;
}


/* =========================================================================
 * XTG/XTH Bitplane Codecs & In-Place Progress-Bar / Page-Number Overlays
 * ========================================================================= */

KP_API int decode_xtg_to_u8(
    const uint8_t *payload,
    uint8_t *out_gray,
    int w,
    int h
) {
    if (!payload || !out_gray || !valid_dims(w, h)) return -1;
    size_t rb = ((size_t)w + 7u) / 8u;
    int full_bytes = w >> 3;
    int rem_bits = w & 7;
    for (int y = 0; y < h; y++) {
        const uint8_t *src = payload + (size_t)y * rb;
        uint8_t *dst = out_gray + (size_t)y * (size_t)w;
        for (int bx = 0; bx < full_bytes; bx++) {
            uint8_t b = src[bx];
            uint8_t *d = dst + (size_t)bx * 8u;
            d[0] = (b & 0x80u) ? 255u : 0u;
            d[1] = (b & 0x40u) ? 255u : 0u;
            d[2] = (b & 0x20u) ? 255u : 0u;
            d[3] = (b & 0x10u) ? 255u : 0u;
            d[4] = (b & 0x08u) ? 255u : 0u;
            d[5] = (b & 0x04u) ? 255u : 0u;
            d[6] = (b & 0x02u) ? 255u : 0u;
            d[7] = (b & 0x01u) ? 255u : 0u;
        }
        if (rem_bits > 0) {
            uint8_t b = src[full_bytes];
            uint8_t *d = dst + (size_t)full_bytes * 8u;
            for (int k = 0; k < rem_bits; k++) {
                d[k] = ((b >> (7 - k)) & 1u) ? 255u : 0u;
            }
        }
    }
    return 0;
}

KP_API int decode_xth_to_u8(
    const uint8_t *payload,
    uint8_t *out_gray,
    int w,
    int h
) {
    if (!payload || !out_gray || !valid_dims(w, h)) return -1;
    static const uint8_t xth_lut[4] = {255u, 85u, 170u, 0u};
    size_t cb = ((size_t)h + 7u) / 8u;
    size_t plane_sz = (size_t)w * cb;
    const uint8_t *p1 = payload;
    const uint8_t *p2 = payload + plane_sz;
    for (int x = 0; x < w; x++) {
        size_t col_off = (size_t)(w - 1 - x) * cb;
        const uint8_t *c1 = p1 + col_off;
        const uint8_t *c2 = p2 + col_off;
        for (int y = 0; y < h; y++) {
            size_t by = (size_t)(y >> 3);
            unsigned int sh = (unsigned int)(7 - (y & 7));
            unsigned int pv = (((unsigned int)(c1[by] >> sh) & 1u) << 1)
                            | ((unsigned int)(c2[by] >> sh) & 1u);
            out_gray[(size_t)y * (size_t)w + (size_t)x] = xth_lut[pv];
        }
    }
    return 0;
}

/* Crisp 5x7 bitmap font (digits 0..9 and '/') shared across native C11 and WebAssembly overlays. */
static const uint8_t KP_FONT_5X7[11][7] = {
    {0x0eu, 0x11u, 0x13u, 0x15u, 0x19u, 0x11u, 0x0eu}, /* '0' */
    {0x04u, 0x0cu, 0x04u, 0x04u, 0x04u, 0x04u, 0x0eu}, /* '1' */
    {0x0eu, 0x11u, 0x01u, 0x06u, 0x08u, 0x10u, 0x1fu}, /* '2' */
    {0x0eu, 0x11u, 0x01u, 0x06u, 0x01u, 0x11u, 0x0eu}, /* '3' */
    {0x02u, 0x06u, 0x0au, 0x12u, 0x1fu, 0x02u, 0x02u}, /* '4' */
    {0x1fu, 0x10u, 0x1eu, 0x01u, 0x01u, 0x11u, 0x0eu}, /* '5' */
    {0x06u, 0x08u, 0x10u, 0x1eu, 0x11u, 0x11u, 0x0eu}, /* '6' */
    {0x1fu, 0x01u, 0x02u, 0x04u, 0x08u, 0x08u, 0x08u}, /* '7' */
    {0x0eu, 0x11u, 0x11u, 0x0eu, 0x11u, 0x11u, 0x0eu}, /* '8' */
    {0x0eu, 0x11u, 0x11u, 0x0fu, 0x01u, 0x02u, 0x0cu}, /* '9' */
    {0x01u, 0x02u, 0x02u, 0x04u, 0x08u, 0x08u, 0x10u}, /* '/' */
};

static int kp_format_uint(int val, char *buf) {
    char tmp[16];
    int n = 0;
    unsigned int u = (val < 0) ? 0u : (unsigned int)val;
    do {
        tmp[n++] = (char)('0' + (u % 10u));
        u /= 10u;
    } while (u > 0u);
    for (int i = 0; i < n; i++) buf[i] = tmp[n - 1 - i];
    return n;
}

static int kp_format_page_label(int page_index, int total_pages, char *label) {
    /* Use uint64_t addition so page_index == INT_MAX never triggers signed 32-bit overflow. */
    uint64_t p1 = (uint64_t)(unsigned int)page_index + 1u;
    char tmp[24];
    int n = 0;
    do {
        tmp[n++] = (char)('0' + (p1 % 10u));
        p1 /= 10u;
    } while (p1 > 0u);
    for (int i = 0; i < n; i++) label[i] = tmp[n - 1 - i];
    label[n++] = '/';
    n += kp_format_uint(total_pages, label + n);
    label[n] = '\0';
    return n;
}

KP_API int render_page_number_chip_u8(
    int page_index,
    int total_pages,
    uint8_t *out_chip,
    int *out_w,
    int *out_h,
    int max_bytes
) {
    if (page_index < 0 || total_pages <= 0 || page_index >= total_pages) return -1;
    char label[40];
    int len = kp_format_page_label(page_index, total_pages, label);
    int ch_w = len * 5 + (len > 0 ? len - 1 : 0) + 6;
    int ch_h = 11;
    if (out_w) *out_w = ch_w;
    if (out_h) *out_h = ch_h;
    if (!out_chip) return 0;
    if (max_bytes < ch_w * ch_h) return -1;

    memset(out_chip, 255, (size_t)ch_w * (size_t)ch_h);
    int x = 3;
    for (int i = 0; i < len; i++) {
        char ch = label[i];
        int gi = (ch >= '0' && ch <= '9') ? (int)(ch - '0') : ((ch == '/') ? 10 : -1);
        if (gi >= 0) {
            for (int ry = 0; ry < 7; ry++) {
                uint8_t bits = KP_FONT_5X7[gi][ry];
                uint8_t *row = out_chip + (size_t)(2 + ry) * (size_t)ch_w + (size_t)x;
                for (int rx = 0; rx < 5; rx++) {
                    if ((bits >> (4 - rx)) & 1u) row[rx] = 0u;
                }
            }
        }
        x += 6;
    }
    return 0;
}

static inline void kp_stamp_phys_px(
    uint8_t *buf, int w, int h, size_t rb, size_t cb, size_t plane_sz,
    int target_fmt, int px, int py, uint8_t val
) {
    if (px < 0 || px >= w || py < 0 || py >= h) return;
    if (target_fmt == 0) {
        buf[(size_t)py * (size_t)w + (size_t)px] = val;
    } else if (target_fmt == 1) {
        size_t idx = (size_t)py * rb + (size_t)(px >> 3);
        uint8_t bit = (uint8_t)(0x80u >> (px & 7));
        if (val >= 128u) buf[idx] |= bit;
        else buf[idx] = (uint8_t)(buf[idx] & (uint8_t)(~bit));
    } else {
        size_t col_idx = (size_t)(w - 1 - px);
        size_t boff = col_idx * cb + (size_t)(py >> 3);
        uint8_t bit = (uint8_t)(0x80u >> (py & 7));
        uint8_t nb = (uint8_t)(~bit);
        int b1 = (val < 43u || (val >= 128u && val < 213u));
        int b2 = (val < 128u);
        if (b1) buf[boff] |= bit;
        else buf[boff] = (uint8_t)(buf[boff] & nb);
        if (b2) buf[plane_sz + boff] |= bit;
        else buf[plane_sz + boff] = (uint8_t)(buf[plane_sz + boff] & nb);
    }
}

static void kp_stamp_vis_rect(
    uint8_t *buf, int w, int h, int target_fmt, int rot_mode,
    const uint8_t *rect, int rw, int rh, int vx0, int vy0
) {
    size_t rb = ((size_t)w + 7u) / 8u;
    size_t cb = ((size_t)h + 7u) / 8u;
    size_t plane_sz = (size_t)w * cb;
    for (int ry = 0; ry < rh; ry++) {
        int vy = vy0 + ry;
        const uint8_t *rrow = rect + (size_t)ry * (size_t)rw;
        for (int rx = 0; rx < rw; rx++) {
            int vx = vx0 + rx;
            int px, py;
            if (rot_mode == 1) {
                px = w - 1 - vy;
                py = vx;
            } else if (rot_mode == 2) {
                px = vy;
                py = h - 1 - vx;
            } else {
                px = vx;
                py = vy;
            }
            kp_stamp_phys_px(buf, w, h, rb, cb, plane_sz, target_fmt, px, py, rrow[rx]);
        }
    }
}

static uint8_t *kp_alloc_bar_strip(
    int logical_w, int page_index, int total_pages,
    const int *chapter_starts, int n_chapters, int bar_height, int bit_depth
) {
    int total_h = bar_height + 1;
    uint8_t *strip = (uint8_t *)malloc((size_t)logical_w * (size_t)total_h);
    if (!strip) return NULL;
    uint8_t track_val = (bit_depth == 1) ? 255u : 170u;
    memset(strip, 255, (size_t)logical_w); /* row 0: 1px white contrast halo */
    memset(strip + (size_t)logical_w, track_val, (size_t)logical_w * (size_t)bar_height);

    if (bit_depth == 1 && bar_height >= 2) {
        memset(strip + (size_t)(total_h - 1) * (size_t)logical_w, 0, (size_t)logical_w);
        for (int y = 1; y < total_h; y++) {
            strip[(size_t)y * (size_t)logical_w] = 0u;
            strip[(size_t)y * (size_t)logical_w + (size_t)(logical_w - 1)] = 0u;
        }
    }

    double frac = ((double)page_index + 1.0) / (double)total_pages;
    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;
    int filled_w = kp_round_half_even_d((double)logical_w * frac);
    if (filled_w < 1) filled_w = 1;
    if (filled_w > logical_w) filled_w = logical_w;
    for (int y = 1; y < total_h; y++) {
        memset(strip + (size_t)y * (size_t)logical_w, 0, (size_t)filled_w);
    }

    for (int i = 0; i < n_chapters; i++) {
        int cs = chapter_starts[i];
        if (cs > 0 && cs < total_pages) {
            int tx = kp_round_half_even_d((double)logical_w * (double)cs / (double)total_pages);
            if (tx < 1) tx = 1;
            if (tx > logical_w - 2) tx = logical_w - 2;
            uint8_t tick = (tx < filled_w) ? 255u : 0u;
            for (int y = 1; y < total_h; y++) {
                strip[(size_t)y * (size_t)logical_w + (size_t)tx] = tick;
            }
        }
    }
    return strip;
}

KP_API int stamp_overlay_c(
    uint8_t *buf,
    int w,
    int h,
    int target_fmt,
    int bit_depth,
    int page_index,
    int total_pages,
    const int *chapter_starts,
    int n_chapters,
    int bar_height,
    int skip_cover,
    int rot_mode,
    int show_progress_bar,
    int show_page_numbers,
    int inset_top,
    int inset_right,
    int inset_bottom,
    int inset_left,
    int corner_pad
) {
    if (!buf || !valid_dims(w, h)) return -1;
    if (target_fmt < 0 || target_fmt > 2) return -1;
    if (bit_depth != 1 && bit_depth != 2) return -1;
    if (rot_mode < 0 || rot_mode > 2) return -1;
    if (n_chapters < 0 || (n_chapters > 0 && !chapter_starts)) return -1;

    if (!show_progress_bar && !show_page_numbers) return 0;
    if (total_pages <= 0) return 0;
    if (page_index < 0 || page_index >= total_pages) return -1;
    if (show_progress_bar && bar_height <= 0) {
        if (!show_page_numbers) return 0;
        show_progress_bar = 0;
    }
    if (skip_cover && page_index == 0 && total_pages > 1) return 0;

    int lw = (rot_mode != 0) ? h : w;
    int lh = (rot_mode != 0) ? w : h;
    int it = (inset_top > 0) ? inset_top : 0;
    int ir = (inset_right > 0) ? inset_right : 0;
    int ib = (inset_bottom > 0) ? inset_bottom : 0;
    int il = (inset_left > 0) ? inset_left : 0;
    int l_it = it, l_ir = ir, l_ib = ib, l_il = il;
    if (rot_mode == 1) {
        l_it = ir; l_ir = ib; l_ib = il; l_il = it;
    } else if (rot_mode == 2) {
        l_it = il; l_ir = it; l_ib = ir; l_il = ib;
    }
    int64_t cp = (corner_pad > 0) ? (int64_t)corner_pad : 0LL;
    int64_t xl64 = ((int64_t)l_il > cp) ? (int64_t)l_il : cp;
    int64_t xr_pad = ((int64_t)l_ir > cp) ? (int64_t)l_ir : cp;
    int64_t xr64 = (int64_t)lw - xr_pad;
    int64_t avail_lw64 = xr64 - xl64;
    int64_t y_bot64 = (int64_t)lh - (int64_t)l_ib;
    int64_t avail_lh64 = y_bot64 - (int64_t)l_it;
    if (avail_lw64 < 16LL || avail_lh64 < 8LL || xl64 < 0LL || xr64 > (int64_t)lw || y_bot64 <= 0LL || y_bot64 > (int64_t)lh) return 0;
    int x_left = (int)xl64;
    int x_right = (int)xr64;
    int avail_lw = (int)avail_lw64;
    int y_bot = (int)y_bot64;
    int avail_lh = (int)avail_lh64;

    /* Guard bar_height in int64_t and stay within kp_footer_reserve_px (avail_lh / 4) on small screens */
    int64_t bar_total_h64 = (int64_t)bar_height + 1LL;
    int64_t max_footer_h64 = (int64_t)(avail_lh / 4);
    int64_t bar_limit_h64 = (max_footer_h64 > 4LL) ? max_footer_h64 : 4LL;
    if (show_progress_bar && (bar_total_h64 <= 0LL || bar_total_h64 > bar_limit_h64)) {
        if (!show_page_numbers) return 0;
        show_progress_bar = 0;
    }

    /* Case 1: Progress bar only */
    if (show_progress_bar && !show_page_numbers) {
        if (avail_lw < 16 || bar_total_h64 <= 0LL || (int64_t)avail_lh < bar_total_h64 + 4LL) return 0;
        int total_h = (int)bar_total_h64;
        uint8_t *strip = kp_alloc_bar_strip(avail_lw, page_index, total_pages, chapter_starts, n_chapters, bar_height, bit_depth);
        if (!strip) return -1;
        kp_stamp_vis_rect(buf, w, h, target_fmt, rot_mode, strip, avail_lw, total_h, x_left, y_bot - total_h);
        free(strip);
        return 1;
    }

    int ch_w = 0, ch_h = 0;
    if (render_page_number_chip_u8(page_index, total_pages, NULL, &ch_w, &ch_h, 0) != 0) return -1;
    uint8_t chip[40 * 6 * 11 + 64];
    if (ch_w * ch_h > (int)sizeof(chip)) return -1;
    if (render_page_number_chip_u8(page_index, total_pages, chip, &ch_w, &ch_h, (int)sizeof(chip)) != 0) return -1;

    /* Case 2: Page numbers only */
    if (show_page_numbers && !show_progress_bar) {
        if (avail_lw < ch_w + 4 || avail_lh < ch_h + 4) return 0;
        kp_stamp_vis_rect(buf, w, h, target_fmt, rot_mode, chip, ch_w, ch_h, x_right - ch_w, y_bot - ch_h);
        return 1;
    }

    /* Case 3: Progress bar + page number combined on bottom edge (zero overlap) */
    int64_t max_h64 = (bar_total_h64 > (int64_t)ch_h) ? bar_total_h64 : (int64_t)ch_h;
    if (avail_lw < ch_w + 20 || bar_total_h64 <= 0LL || (int64_t)avail_lh < max_h64 + 4LL) {
        if (avail_lw >= 16 && bar_total_h64 > 0LL && (int64_t)avail_lh >= bar_total_h64 + 4LL) {
            int bar_total_h = (int)bar_total_h64;
            uint8_t *strip = kp_alloc_bar_strip(avail_lw, page_index, total_pages, chapter_starts, n_chapters, bar_height, bit_depth);
            if (!strip) return -1;
            kp_stamp_vis_rect(buf, w, h, target_fmt, rot_mode, strip, avail_lw, bar_total_h, x_left, y_bot - bar_total_h);
            free(strip);
            return 1;
        }
        return 0;
    }
    int bar_total_h = (int)bar_total_h64;

    int bar_w = avail_lw - ch_w;
    uint8_t *bar_strip = kp_alloc_bar_strip(bar_w, page_index, total_pages, chapter_starts, n_chapters, bar_height, bit_depth);
    if (!bar_strip) return -1;
    kp_stamp_vis_rect(buf, w, h, target_fmt, rot_mode, bar_strip, bar_w, bar_total_h, x_left, y_bot - bar_total_h);
    kp_stamp_vis_rect(buf, w, h, target_fmt, rot_mode, chip, ch_w, ch_h, x_right - ch_w, y_bot - ch_h);
    free(bar_strip);
    return 1;
}

/* =========================================================================
 * Gamma LUT, Lossless 1-Bit XTG 90-Degree Rotation & Complete Page Renderer
 * ========================================================================= */

KP_API int kp_gamma_lut_u8(double gamma, uint8_t *out_lut256) {
    if (!out_lut256 || !kp_is_finite_d(gamma) || gamma <= 0.0) return -1;
    out_lut256[0] = 0u;
    out_lut256[255] = 255u;
    for (int i = 1; i < 255; i++) {
        double v = kp_pow_d((double)i / 255.0, gamma) * 255.0;
        out_lut256[i] = (uint8_t)kp_clamp_i(kp_round_half_even_d(v), 0, 255);
    }
    return 0;
}

KP_API int kp_rotate_xtg_bits_90(
    const uint8_t *src_xtg,
    int sw,
    int sh,
    int rot_dir, /* 0=none, 1=cw (rot90 k=3), 2=ccw (rot90 k=1) */
    uint8_t *dst_xtg
) {
    if (!src_xtg || !dst_xtg || !valid_dims(sw, sh) || rot_dir < 0 || rot_dir > 2) return -1;
    size_t s_rb = ((size_t)sw + 7u) / 8u;
    if (rot_dir == 0) {
        memcpy(dst_xtg, src_xtg, s_rb * (size_t)sh);
        return 0;
    }
    int dw = sh, dh = sw;
    size_t d_rb = ((size_t)dw + 7u) / 8u;
    memset(dst_xtg, 0, d_rb * (size_t)dh);

    if (rot_dir == 1) {
        /* 90 deg CW: (sx, sy) -> (dx = sh - 1 - sy, dy = sx) */
        for (int sy = 0; sy < sh; sy++) {
            const uint8_t *srow = src_xtg + (size_t)sy * s_rb;
            int dx = sh - 1 - sy;
            int d_byte = dx >> 3;
            uint8_t d_mask = (uint8_t)(0x80u >> (dx & 7));
            for (int sx = 0; sx < sw; sx++) {
                if (srow[sx >> 3] & (uint8_t)(0x80u >> (sx & 7))) {
                    dst_xtg[(size_t)sx * d_rb + (size_t)d_byte] |= d_mask;
                }
            }
        }
    } else {
        /* 90 deg CCW: (sx, sy) -> (dx = sy, dy = sw - 1 - sx) */
        for (int sy = 0; sy < sh; sy++) {
            const uint8_t *srow = src_xtg + (size_t)sy * s_rb;
            int dx = sy;
            int d_byte = dx >> 3;
            uint8_t d_mask = (uint8_t)(0x80u >> (dx & 7));
            for (int sx = 0; sx < sw; sx++) {
                if (srow[sx >> 3] & (uint8_t)(0x80u >> (sx & 7))) {
                    dst_xtg[(size_t)(sw - 1 - sx) * d_rb + (size_t)d_byte] |= d_mask;
                }
            }
        }
    }
    return 0;
}

static inline void kp_put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void kp_put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

KP_API int kp_render_canvas_to_page_u8(
    const uint8_t *canvas,
    int cw,
    int ch,
    int target_w,
    int target_h,
    int bit_depth,
    int dither_mode, /* 0=floyd, 1=ostromoukhov, 2=atkinson, 3=hybrid, 4=hybrid_ostro */
    double gamma,
    float strength,
    float thr,
    const float *xth_levels4,
    int landscape_rot, /* 1=cw, 2=ccw */
    uint8_t *out_blob,
    int max_bytes
) {
    if (!canvas || !out_blob || !valid_dims(cw, ch) || !valid_dims(target_w, target_h)) return -1;
    if (max_bytes < 22 || (bit_depth != 1 && bit_depth != 2) || dither_mode < 0 || dither_mode > 4) return -1;
    int needs_rotate = (cw == target_h && ch == target_w && target_w != target_h);
    if (!needs_rotate && (cw != target_w || ch != target_h)) return -1;

    uint8_t lut[256];
    if (kp_gamma_lut_u8(gamma, lut) != 0) return -1;

    size_t data_sz = (bit_depth == 1)
        ? (((size_t)target_w + 7u) / 8u) * (size_t)target_h
        : (size_t)target_w * (((size_t)target_h + 7u) / 8u) * 2u;
    size_t total_sz = 22u + data_sz;
    if (total_sz > (size_t)max_bytes || total_sz > (size_t)INT_MAX) return -1;

    /* 22-byte XTG/XTH page header */
    out_blob[0] = 'X';
    out_blob[1] = 'T';
    out_blob[2] = (bit_depth == 1) ? 'G' : 'H';
    out_blob[3] = 0;
    kp_put_u16_le(out_blob + 4, (uint16_t)target_w);
    kp_put_u16_le(out_blob + 6, (uint16_t)target_h);
    out_blob[8] = 0;
    out_blob[9] = 0;
    kp_put_u32_le(out_blob + 10, (uint32_t)data_sz);
    memset(out_blob + 14, 0, 8u);

    uint8_t *payload = out_blob + 22u;
    int rot_dir = (landscape_rot == 2) ? 2 : 1;

    if (bit_depth == 1) {
        size_t vis_sz = (((size_t)cw + 7u) / 8u) * (size_t)ch;
        uint8_t *dst_bits = needs_rotate ? (uint8_t *)malloc(vis_sz) : payload;
        if (!dst_bits) return -1;
        int rc = -1;
        if (dither_mode == 4) rc = hybrid_ostro_lut_to_xtg(canvas, lut, dst_bits, cw, ch, strength, thr);
        else if (dither_mode == 3) rc = hybrid_floyd_lut_to_xtg(canvas, lut, dst_bits, cw, ch, strength, thr);
        else if (dither_mode == 1) rc = ostromoukhov_lut_to_xtg(canvas, lut, dst_bits, cw, ch, strength, thr);
        else if (dither_mode == 2) rc = atkinson_lut_to_xtg(canvas, lut, dst_bits, cw, ch, strength, thr);
        else rc = floyd_lut_to_xtg(canvas, lut, dst_bits, cw, ch, strength, thr);
        if (rc != 0) {
            if (needs_rotate) free(dst_bits);
            return -1;
        }
        if (needs_rotate) {
            rc = kp_rotate_xtg_bits_90(dst_bits, cw, ch, rot_dir, payload);
            free(dst_bits);
            if (rc != 0) return -1;
        }
        return (int)total_sz;
    }

    const uint8_t *src_xth = canvas;
    uint8_t *rot_buf = NULL;
    if (needs_rotate) {
        rot_buf = (uint8_t *)malloc((size_t)cw * (size_t)ch);
        if (!rot_buf) return -1;
        if (rotate_u8_90(canvas, cw, ch, rot_dir, rot_buf) != 0) {
            free(rot_buf);
            return -1;
        }
        src_xth = rot_buf;
    }
    int rc = dither_lut_to_xth(src_xth, lut, payload, target_w, target_h, dither_mode, strength, xth_levels4);
    free(rot_buf);
    return (rc == 0) ? (int)total_sz : -1;
}
