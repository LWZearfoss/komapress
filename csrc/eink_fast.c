#include "eink_fast.h"

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
int floyd_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!gray || !out || !valid_dims(w, h)) return -1;
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t row_bytes = (sw + 7u) / 8u;
    size_t buf_stride = sw + 2u;
    if (buf_stride > SIZE_MAX / 2u / sizeof(float)) return -1;

    float *ring = (float *)calloc(2u * buf_stride, sizeof(float));
    if (!ring) return -1;

    float *cur = ring;
    float *nxt = ring + buf_stride;

    memset(out, 0, row_bytes * sh);
    const float k_err = strength * (1.0f / 16.0f);

    for (int y = 0; y < h; y++) {
        const uint8_t *src_row = gray + (size_t)y * sw;
        uint8_t *out_row = out + (size_t)y * row_bytes;
        float carry = 0.0f;
        float e_cur = 0.0f;
        float e_nxt = 0.0f;

        if ((y & 1) == 0) {
            uint8_t acc = 0;
            for (int x = 0; x < w; x++) {
                float old_p = (float)src_row[x] + cur[x + 1] + carry;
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
            for (int x = w - 1; x >= 0; x--) {
                float old_p = (float)src_row[x] + cur[x + 1] + carry;
                int is_w = (old_p >= thr);
                float new_p = is_w ? 255.0f : 0.0f;
                if (is_w) {
                    out_row[x >> 3] |= (uint8_t)(0x80u >> (x & 7));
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

/*
 * True Serpentine Bill Atkinson 1-bit dithering (diffuses 6/8 of quantization error):
 * - 3-row L1-cache-resident ring buffer padded by 2 sentinels per side (branchless inner loop)
 */
int atkinson_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
) {
    if (!gray || !out || !valid_dims(w, h)) return -1;
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t row_bytes = (sw + 7u) / 8u;
    size_t buf_stride = sw + 4u;
    if (buf_stride > SIZE_MAX / 3u / sizeof(float)) return -1;

    float *ring = (float *)calloc(3u * buf_stride, sizeof(float));
    if (!ring) return -1;

    float *r0 = ring;
    float *r1 = ring + buf_stride;
    float *r2 = ring + 2u * buf_stride;

    memset(out, 0, row_bytes * sh);
    const float k_err = strength * (1.0f / 8.0f);

    for (int y = 0; y < h; y++) {
        const uint8_t *src_row = gray + (size_t)y * sw;
        uint8_t *out_row = out + (size_t)y * row_bytes;
        memset(r2, 0, buf_stride * sizeof(float));

        float c1 = 0.0f, c2 = 0.0f;
        if ((y & 1) == 0) {
            uint8_t acc = 0;
            for (int x = 0; x < w; x++) {
                int idx = x + 2;
                float old_p = (float)src_row[x] + r0[idx] + c1;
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
            for (int x = w - 1; x >= 0; x--) {
                int idx = x + 2;
                float old_p = (float)src_row[x] + r0[idx] + c1;
                int is_w = (old_p >= thr);
                float new_p = is_w ? 255.0f : 0.0f;
                if (is_w) {
                    out_row[x >> 3] |= (uint8_t)(0x80u >> (x & 7));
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

/*
 * Hybrid C-accelerated 1-bit XTG renderer (L1-cache streaming implementation):
 * - Total scratch memory ~28 KB (vs 5.1 MB full-frame -> zero mmap/page-fault overhead!)
 * - 9-row rolling ring buffer for exact 9x9 separable max/min (SIMD auto-vectorized)
 * - Sliding column histogram + 1D prefix sum for exact 13x13 white (>=244) & black (<=14) counts
 * - Bit-exact with full-frame hybrid bubble-clean algorithm!
 */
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
    size_t sw = (size_t)w;
    size_t w1 = sw + 1u;
    size_t pad_row = sw + 8u;

    if (floyd_serp_to_xtg(gamma_gray, out, w, h, strength, thr) != 0) {
        return -1;
    }

    /* Single small heap allocation (~20 KB for w=552) -> stays in glibc fastbins + L1 cache! */
    size_t u8_bytes = (9u * 2u + 4u) * sw + 5u * pad_row;
    size_t i32_elems = 2u * w1;
    if (i32_elems > (SIZE_MAX - u8_bytes - 64u) / sizeof(int)) return -1;
    size_t i32_off = (u8_bytes + 15u) & ~(size_t)15u;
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

    int *restrict wpref = (int *)(arena + i32_off);
    int *restrict bpref = wpref + w1;

    memset(wcol, 0, 2u * sw);

    /* Pre-fill horizontal 9-tap max/min for rows 0..min(h-1, 4) */
    int init_hmax_end = (4 < h - 1) ? 4 : (h - 1);
    for (int ry = 0; ry <= init_hmax_end; ry++) {
        size_t slot = (size_t)(ry % 9) * sw;
        compute_hminmax9_row(
            raw_gray + (size_t)ry * sw, w, prow, mx2, mn2, mx4, mn4,
            hmax_ring + slot, hmin_ring + slot
        );
    }

    /* Pre-fill column counts for rows 0..min(h-1, 6) (max value = 13 -> uint8_t SIMD!) */
    int init_cnt_end = (6 < h - 1) ? 6 : (h - 1);
    for (int ry = 0; ry <= init_cnt_end; ry++) {
        const uint8_t *restrict src = raw_gray + (size_t)ry * sw;
        for (int x = 0; x < w; x++) {
            uint8_t v = src[x];
            wcol[x] = (uint8_t)(wcol[x] + (uint8_t)(v >= 244));
            bcol[x] = (uint8_t)(bcol[x] + (uint8_t)(v <= 14));
        }
    }

    size_t row_bytes = (sw + 7u) / 8u;

    for (int y = 0; y < h; y++) {
        /* Advance rolling 9-row horizontal max/min ring for row y + 4 */
        if (y > 0 && y + 4 < h) {
            int ry = y + 4;
            size_t slot = (size_t)(ry % 9) * sw;
            compute_hminmax9_row(
                raw_gray + (size_t)ry * sw, w, prow, mx2, mn2, mx4, mn4,
                hmax_ring + slot, hmin_ring + slot
            );
        }

        /* Advance sliding 13-row white/black column counts (16-way uint8_t SIMD!) */
        if (y > 0) {
            if (y + 6 < h) {
                const uint8_t *restrict add_r = raw_gray + (size_t)(y + 6) * sw;
                for (int x = 0; x < w; x++) {
                    uint8_t v = add_r[x];
                    wcol[x] = (uint8_t)(wcol[x] + (uint8_t)(v >= 244));
                    bcol[x] = (uint8_t)(bcol[x] + (uint8_t)(v <= 14));
                }
            }
            if (y - 7 >= 0) {
                const uint8_t *restrict sub_r = raw_gray + (size_t)(y - 7) * sw;
                for (int x = 0; x < w; x++) {
                    uint8_t v = sub_r[x];
                    wcol[x] = (uint8_t)(wcol[x] - (uint8_t)(v >= 244));
                    bcol[x] = (uint8_t)(bcol[x] - (uint8_t)(v <= 14));
                }
            }
        }

        /* Vertical 9-tap max/min into vmax_row & vmin_row (SIMD-vectorized!) */
        int vy0 = (y - 4 > 0) ? (y - 4) : 0;
        int vy1 = (y + 4 < h) ? (y + 4) : (h - 1);
        size_t s0 = (size_t)(vy0 % 9) * sw;
        memcpy(vmax_row, hmax_ring + s0, sw);
        memcpy(vmin_row, hmin_ring + s0, sw);
        for (int ky = vy0 + 1; ky <= vy1; ky++) {
            size_t sk = (size_t)(ky % 9) * sw;
            const uint8_t *restrict rmax = hmax_ring + sk;
            const uint8_t *restrict rmin = hmin_ring + sk;
            for (int x = 0; x < w; x++) {
                if (rmax[x] > vmax_row[x]) vmax_row[x] = rmax[x];
                if (rmin[x] < vmin_row[x]) vmin_row[x] = rmin[x];
            }
        }

        /* Quick row check: skip building prefix sums if no pixel in row is a bubble candidate! */
        int any_cand = 0;
        for (int x = 0; x < w; x++) {
            uint8_t lmax = vmax_row[x];
            uint8_t lmin = vmin_row[x];
            if ((lmax >= 248 && lmin <= 105) || (lmin <= 10 && lmax >= 165)) {
                any_cand = 1;
                break;
            }
        }
        if (!any_cand) continue;

        /* 1D horizontal prefix sums of wcol and bcol */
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
        int ym1 = (y > 0) ? (y - 1) : 0;
        int yp1 = (y + 1 < h) ? (y + 1) : (h - 1);
        const uint8_t *row_m1 = raw_gray + (size_t)ym1 * sw;
        const uint8_t *row_0  = raw_gray + (size_t)y * sw;
        const uint8_t *row_p1 = raw_gray + (size_t)yp1 * sw;
        uint8_t *out_row = out + (size_t)y * row_bytes;

        for (int x = 0; x < w; x++) {
            uint8_t lmax = vmax_row[x];
            uint8_t lmin = vmin_row[x];
            int is_white_cand = (lmax >= 248) && (lmin <= 105);
            int is_black_cand = (lmin <= 10) && (lmax >= 165);
            if (!is_white_cand && !is_black_cand) continue;

            int x0 = (x - 6 > 0) ? (x - 6) : 0;
            int x1 = (x + 6 < w) ? (x + 6) : (w - 1);
            int area = wh * (x1 - x0 + 1);

            if (is_white_cand) {
                int wcnt = wpref[x1 + 1] - wpref[x0];
                if (wcnt * 100 >= 58 * area) {
                    int xm1 = (x > 0) ? (x - 1) : 0;
                    int xp1 = (x + 1 < w) ? (x + 1) : (w - 1);
                    int s3 = (int)row_m1[xm1] + (int)row_m1[x] + (int)row_m1[xp1]
                           + (int)row_0[xm1]  + (int)row_0[x]  + (int)row_0[xp1]
                           + (int)row_p1[xm1] + (int)row_p1[x] + (int)row_p1[xp1];
                    int fi = (int)row_0[x];
                    /* Exact integer identity: 20*(f + 0.45*(f - s3/9)) == 29*f - s3 */
                    int hp20 = 29 * fi - s3;
                    int diff9 = s3 - 9 * fi;
                    int is_black = (((hp20 < 2880) && (fi < 188)) || ((diff9 > 324) && (fi < 158)))
                                   && !((-diff9 > 180) && (fi > 112));
                    uint8_t mask = (uint8_t)(0x80u >> (x & 7));
                    if (is_black) {
                        out_row[x >> 3] &= (uint8_t)(~mask);
                    } else {
                        out_row[x >> 3] |= mask;
                    }
                    continue;
                }
            }

            if (is_black_cand) {
                int bcnt = bpref[x1 + 1] - bpref[x0];
                if (bcnt * 100 >= 54 * area) {
                    int xm1 = (x > 0) ? (x - 1) : 0;
                    int xp1 = (x + 1 < w) ? (x + 1) : (w - 1);
                    int s3 = (int)row_m1[xm1] + (int)row_m1[x] + (int)row_m1[xp1]
                           + (int)row_0[xm1]  + (int)row_0[x]  + (int)row_0[xp1]
                           + (int)row_p1[xm1] + (int)row_p1[x] + (int)row_p1[xp1];
                    int fi = (int)row_0[x];
                    int hp20 = 29 * fi - s3;
                    int diff9 = 9 * fi - s3;
                    int is_white = (((hp20 > 2360) && (fi > 62)) || ((diff9 > 306) && (fi > 82)))
                                   && !((-diff9 > 180) && (fi < 135));
                    uint8_t mask = (uint8_t)(0x80u >> (x & 7));
                    if (is_white) {
                        out_row[x >> 3] |= mask;
                    } else {
                        out_row[x >> 3] &= (uint8_t)(~mask);
                    }
                }
            }
        }
    }

    free(arena);
    return 0;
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
