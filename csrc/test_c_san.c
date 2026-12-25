#include "eink_fast.h"

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_overflow_and_null_guards(void) {
    uint8_t dummy[16] = {0};
    int ibuf[16] = {0};
    int trim[4] = {0};

    assert(floyd_serp_to_xtg(NULL, dummy, 4, 4, 0.94f, 128.0f) == -1);
    assert(floyd_serp_to_xtg(dummy, NULL, 4, 4, 0.94f, 128.0f) == -1);
    assert(floyd_serp_to_xtg(dummy, dummy, 0, 4, 0.94f, 128.0f) == -1);
    assert(floyd_serp_to_xtg(dummy, dummy, -1, 4, 0.94f, 128.0f) == -1);
    assert(floyd_serp_to_xtg(dummy, dummy, 40000, 10, 0.94f, 128.0f) == -1);
    assert(floyd_serp_to_xtg(dummy, dummy, INT_MAX, 2, 0.94f, 128.0f) == -1);

    assert(atkinson_serp_to_xtg(NULL, dummy, 4, 4, 0.80f, 128.0f) == -1);
    assert(atkinson_serp_to_xtg(dummy, dummy, 40000, 40000, 0.80f, 128.0f) == -1);

    assert(ostromoukhov_serp_to_xtg(NULL, dummy, 4, 4, 0.94f, 128.0f) == -1);
    assert(ostromoukhov_serp_to_xtg(dummy, NULL, 4, 4, 0.94f, 128.0f) == -1);
    assert(ostromoukhov_serp_to_xtg(dummy, dummy, 0, 4, 0.94f, 128.0f) == -1);
    assert(ostromoukhov_serp_to_xtg(dummy, dummy, 40000, 10, 0.94f, 128.0f) == -1);

    assert(hybrid_bubble_clean_to_xtg(NULL, dummy, dummy, 4, 4, 0.94f, 128.0f) == -1);
    assert(hybrid_bubble_clean_to_xtg(dummy, dummy, dummy, 40000, 1, 0.94f, 128.0f) == -1);
    assert(hybrid_bubble_clean_to_xtg(dummy, dummy, dummy, INT_MAX, 1, 0.94f, 128.0f) == -1);

    assert(hybrid_ostromoukhov_bubble_clean_to_xtg(NULL, dummy, dummy, 4, 4, 0.94f, 128.0f) == -1);
    assert(hybrid_ostromoukhov_bubble_clean_to_xtg(dummy, dummy, dummy, 40000, 1, 0.94f, 128.0f) == -1);

    assert(floyd_serp_to_xth(NULL, dummy, 4, 4, 0.94f) == -1);
    assert(floyd_serp_to_xth(dummy, dummy, 0, 4, 0.94f) == -1);
    assert(floyd_serp_to_xth(dummy, dummy, 40000, 1, 0.94f) == -1);

    assert(box_project_u8(NULL, NULL, 4, 4, 0, 0, 4, 4, ibuf, ibuf, NULL, NULL, trim) == -1);
    assert(box_project_u8(dummy, NULL, 4, 4, 2, 0, 2, 4, ibuf, ibuf, NULL, NULL, trim) == -1);
    assert(box_project_u8(dummy, NULL, 4, 4, -1, 0, 4, 4, ibuf, ibuf, NULL, NULL, trim) == -1);
    assert(box_project_u8(dummy, NULL, 4, 4, 0, 0, 5, 4, ibuf, ibuf, NULL, NULL, trim) == -1);

    assert(cc_find_bboxes(NULL, 4, 4, 1, 1, ibuf, 4) == -1);
    assert(cc_find_bboxes(dummy, 40000, 40000, 1, 1, ibuf, 4) == -1);
    assert(cc_find_bboxes(dummy, 4, 4, 1, 1, ibuf, 0) == -1);

    assert(cc_find_bboxes_subbox_ds(NULL, 4, 4, 0, 0, 4, 4, 2, 1, 1, ibuf, 4) == -1);
    assert(cc_find_bboxes_subbox_ds(dummy, 4, 4, 0, 0, 4, 4, 0, 1, 1, ibuf, 4) == -1);
    assert(cc_find_bboxes_subbox_ds(dummy, 4, 4, 0, 0, 5, 4, 2, 1, 1, ibuf, 4) == -1);

    int32_t lbuf[16] = {0};
    assert(cc_label_u8(NULL, 4, 4, lbuf, ibuf, 2) == -1);
    assert(cc_label_u8(dummy, 4, 4, NULL, ibuf, 2) == -1);
    assert(cc_label_u8(dummy, 4, 4, lbuf, NULL, 2) == -1);
    assert(cc_label_u8(dummy, 4, 4, lbuf, ibuf, -1) == -1);
    assert(cc_label_u8(dummy, 40000, 4, lbuf, ibuf, 2) == -1);

    assert(flood_fill_exterior_u8(NULL, NULL, dummy, 4, 4) == -1);
    assert(flood_fill_exterior_u8(dummy, NULL, NULL, 4, 4) == -1);
    assert(flood_fill_exterior_u8(dummy, NULL, dummy, 0, 4) == -1);
    assert(flood_fill_exterior_u8(dummy, NULL, dummy, 40000, 4) == -1);

    int32_t hist[256] = {0};
    float fbuf[4] = {0};
    assert(floyd_lut_to_xtg(NULL, dummy, dummy, 4, 4, 0.94f, 128.0f) == -1);
    assert(atkinson_lut_to_xtg(dummy, NULL, dummy, 4, 4, 0.85f, 128.0f) == -1);
    assert(ostromoukhov_lut_to_xtg(dummy, dummy, NULL, 4, 4, 0.94f, 128.0f) == -1);
    assert(hybrid_floyd_lut_to_xtg(dummy, dummy, dummy, 40000, 1, 0.94f, 128.0f) == -1);
    assert(hybrid_ostro_lut_to_xtg(dummy, dummy, dummy, 0, 4, 0.94f, 128.0f) == -1);

    assert(hist_u8_rect(NULL, 4, 4, 0, 0, 4, 4, hist) == -1);
    assert(hist_u8_rect(dummy, 4, 4, 3, 0, 2, 4, hist) == -1);
    assert(hist_u8_rect(dummy, 4, 4, 0, 0, 5, 4, hist) == -1);
    assert(lut_apply_u8(NULL, dummy, dummy, 4) == -1);
    assert(lut_apply_u8(dummy, dummy, dummy, -1) == -1);

    assert(radon_downsample_u8(NULL, 4, 4, 4, 2, 1, dummy) == -1);
    assert(radon_downsample_u8(dummy, 2, 4, 4, 2, 1, dummy) == -1);
    assert(radon_downsample_u8(dummy, 4, 4, 4, 0, 1, dummy) == -1);
    assert(radon_downsample_u8(dummy, 40000, 40000, 4, 2, 1, dummy) == -1);
    assert(radon_downsample_u8(dummy, 4, 4, 4, 40000, 1, dummy) == -1);
    assert(radon_coarse_u8(NULL, NULL, 4, 4, fbuf, 1, 0, 3, 2, 2, 4, fbuf, ibuf, ibuf, 4) == -1);
    assert(radon_coarse_u8(dummy, NULL, 4, 4, fbuf, 0, 0, 3, 2, 2, 4, fbuf, ibuf, ibuf, 4) == -1);
    assert(radon_sample_strip_u8(NULL, 4, 1, 4, 4, ibuf, ibuf, 2, 1, 1, dummy, fbuf) == -1);
    assert(radon_sample_strip_u8(dummy, 4, 1, 4, 4, ibuf, ibuf, 0, 1, 1, dummy, fbuf) == -1);
    assert(radon_sample_strip_u8(dummy, 4, 1, 4, 4, ibuf, ibuf, 2, 100000, 1, dummy, fbuf) == -1);
    int bad_x_neg[2] = {-1, 0};
    int bad_x_hi[2] = {0, 4};
    assert(radon_sample_strip_u8(dummy, 4, 1, 4, 4, bad_x_neg, ibuf, 2, 1, 1, dummy, fbuf) == -1);
    assert(radon_sample_strip_u8(dummy, 4, 1, 4, 4, bad_x_hi, ibuf, 2, 1, 1, dummy, fbuf) == -1);
    assert(skew_gutter_scores_u8(NULL, 4, 4, 0, 4, 255, fbuf, fbuf, 1, ibuf) == -1);
    assert(skew_gutter_scores_u8(dummy, 4, 4, 3, 2, 255, fbuf, fbuf, 1, ibuf) == -1);
    assert(folio_cluster_bboxes(NULL, 4, 20, ibuf) == -1);
    assert(folio_cluster_bboxes(ibuf, -1, 20, ibuf) == -1);
    assert(resize_u8_separable(NULL, 4, 4, 4, dummy, 4, 4, 4, 1) == -1);
    assert(resize_u8_separable(dummy, 2, 4, 4, dummy, 4, 4, 4, 1) == -1);
    assert(resize_u8_separable(dummy, 4, 4, 4, dummy, 4, 0, 4, 1) == -1);
    assert(resize_u8_separable(dummy, 4, 40000, 4, dummy, 4, 4, 4, 1) == -1);
}

static void test_non_div8_canaries_and_xth(void) {
    const int sizes[][2] = {{1, 1}, {1, 9}, {9, 1}, {7, 5}, {8, 8}, {9, 7}, {17, 19}, {553, 33}};
    const size_t n_sizes = sizeof(sizes) / sizeof(sizes[0]);

    for (size_t s = 0; s < n_sizes; s++) {
        int w = sizes[s][0];
        int h = sizes[s][1];
        size_t n = (size_t)w * (size_t)h;
        size_t rb = ((size_t)w + 7u) / 8u;
        size_t cb = ((size_t)h + 7u) / 8u;
        size_t xtg_sz = rb * (size_t)h;
        size_t xth_sz = (size_t)w * cb * 2u;

        uint8_t *raw = (uint8_t *)malloc(n);
        uint8_t *xtg = (uint8_t *)malloc(xtg_sz + 32u);
        uint8_t *xth = (uint8_t *)malloc(xth_sz + 32u);
        assert(raw && xtg && xth);

        for (size_t i = 0; i < n; i++) raw[i] = (uint8_t)((i * 37u) & 255u);
        memset(xtg, 0xAA, xtg_sz + 32u);
        assert(floyd_serp_to_xtg(raw, xtg, w, h, 0.94f, 128.0f) == 0);
        for (size_t k = 0; k < 32u; k++) assert(xtg[xtg_sz + k] == 0xAA);

        memset(xtg, 0xBB, xtg_sz + 32u);
        assert(atkinson_serp_to_xtg(raw, xtg, w, h, 0.85f, 128.0f) == 0);
        for (size_t k = 0; k < 32u; k++) assert(xtg[xtg_sz + k] == 0xBB);

        memset(xtg, 0xCC, xtg_sz + 32u);
        assert(hybrid_bubble_clean_to_xtg(raw, raw, xtg, w, h, 0.94f, 128.0f) == 0);
        for (size_t k = 0; k < 32u; k++) assert(xtg[xtg_sz + k] == 0xCC);

        memset(xtg, 0xCE, xtg_sz + 32u);
        assert(ostromoukhov_serp_to_xtg(raw, xtg, w, h, 0.94f, 128.0f) == 0);
        for (size_t k = 0; k < 32u; k++) assert(xtg[xtg_sz + k] == 0xCE);

        memset(xtg, 0xCF, xtg_sz + 32u);
        assert(hybrid_ostromoukhov_bubble_clean_to_xtg(raw, raw, xtg, w, h, 0.94f, 128.0f) == 0);
        for (size_t k = 0; k < 32u; k++) assert(xtg[xtg_sz + k] == 0xCF);

        memset(xth, 0xDD, xth_sz + 32u);
        assert(floyd_serp_to_xth(raw, xth, w, h, 0.94f) == 0);
        for (size_t k = 0; k < 32u; k++) assert(xth[xth_sz + k] == 0xDD);

        free(raw);
        free(xtg);
        free(xth);
    }

    /* Exact XTH 4-tone check: 4x1 strip [0, 85, 170, 255] -> LUT [3, 1, 2, 0] stored RTL */
    uint8_t strip[4] = {0, 85, 170, 255};
    uint8_t out_xth[8] = {0};
    assert(floyd_serp_to_xth(strip, out_xth, 4, 1, 0.94f) == 0);
    const uint8_t expected[4] = {3, 1, 2, 0};
    for (int x = 0; x < 4; x++) {
        int col = 4 - 1 - x;
        uint8_t b1 = (out_xth[col] >> 7) & 1u;
        uint8_t b2 = (out_xth[4 + col] >> 7) & 1u;
        uint8_t pv = (uint8_t)((b1 << 1) | b2);
        assert(pv == expected[x]);
    }
}

static void test_project_and_cc(void) {
    int W = 60, H = 50;
    uint8_t *cm = (uint8_t *)calloc((size_t)W * (size_t)H, 1);
    uint8_t *dm = (uint8_t *)calloc((size_t)W * (size_t)H, 1);
    assert(cm && dm);

    /* Two disjoint rectangles: [5..18, 6..20) and [30..48, 25..42) */
    for (int y = 6; y < 20; y++) {
        for (int x = 5; x < 18; x++) {
            cm[y * W + x] = 1;
            if (y == 6 || y == 19) dm[y * W + x] = 1;
        }
    }
    for (int y = 25; y < 42; y++) {
        for (int x = 30; x < 48; x++) {
            cm[y * W + x] = 1;
        }
    }

    int rs[50], cs[60], drs[50], dcs[60], trim[4];
    int rc = box_project_u8(cm, dm, W, H, 0, 0, W, H, rs, cs, drs, dcs, trim);
    assert(rc == 1);
    assert(trim[0] == 5 && trim[1] == 6 && trim[2] == 48 && trim[3] == 42);
    assert(rs[6] == 13 && drs[6] == 13 && rs[22] == 0 && cs[5] == 14 && dcs[5] == 2);

    int boxes[16] = {0};
    int n = cc_find_bboxes_subbox_ds(cm, W, H, 0, 0, W, H, 2, 4, 20, boxes, 4);
    assert(n == 2);

    /* Test cc_label_u8 exact labels + [x0, y0, x1, y1, count] */
    int32_t *labels = (int32_t *)malloc((size_t)W * (size_t)H * sizeof(int32_t));
    int lbboxes[20] = {0};
    assert(labels != NULL);
    int nlbl = cc_label_u8(cm, W, H, labels, lbboxes, 4);
    assert(nlbl == 2);
    assert(lbboxes[0] == 5 && lbboxes[1] == 6 && lbboxes[2] == 18 && lbboxes[3] == 20 && lbboxes[4] == 13 * 14);
    assert(lbboxes[5] == 30 && lbboxes[6] == 25 && lbboxes[7] == 48 && lbboxes[8] == 42 && lbboxes[9] == 18 * 17);
    assert(labels[10 * W + 10] == 1 && labels[30 * W + 35] == 2 && labels[0] == 0);

    /* Test flood_fill_exterior_u8 on a hollow square (fills interior hole, clears exterior) + seeded full-bleed */
    uint8_t *ring = (uint8_t *)calloc((size_t)W * (size_t)H, 1);
    uint8_t *filled = (uint8_t *)malloc((size_t)W * (size_t)H + 16u);
    assert(ring && filled);
    memset(filled, 0xEE, (size_t)W * (size_t)H + 16u);
    for (int x = 10; x <= 20; x++) {
        ring[10 * W + x] = 1;
        ring[20 * W + x] = 1;
    }
    for (int y = 10; y <= 20; y++) {
        ring[y * W + 10] = 1;
        ring[y * W + 20] = 1;
    }
    assert(flood_fill_exterior_u8(ring, NULL, filled, W, H) == 0);
    assert(filled[15 * W + 15] == 1); /* enclosed hole is filled */
    assert(filled[5 * W + 5] == 0);   /* exterior is cleared */
    for (size_t k = 0; k < 16u; k++) assert(filled[(size_t)W * (size_t)H + k] == 0xEE);

    /* Seeded fill against full-bleed barrier touching right/bottom edge (x=30, y>=20 and y=20, x>=30) */
    uint8_t *fb = (uint8_t *)calloc((size_t)W * (size_t)H, 1);
    uint8_t *seeds = (uint8_t *)calloc((size_t)W * (size_t)H, 1);
    assert(fb && seeds);
    for (int y = 20; y < H; y++) fb[y * W + 30] = 1;
    for (int x = 30; x < W; x++) fb[20 * W + x] = 1;
    seeds[5 * W + 5] = 1;
    assert(flood_fill_exterior_u8(fb, seeds, filled, W, H) == 0);
    assert(filled[5 * W + 5] == 0);
    assert(filled[40 * W + 45] == 1); /* full-bleed corner stays 1 because seeds didn't cross barrier! */

    free(fb);
    free(seeds);
    free(ring);
    free(filled);
    free(labels);
    free(cm);
    free(dm);
}

static void test_v230_vision_and_resizer(void) {
    /* 1. Fused LUT dithers must match non-LUT versions bit-for-bit across odd & wide widths (including AVX2 path) */
    uint8_t lut[256];
    for (int i = 0; i < 256; i++) lut[i] = (uint8_t)((i * 217 + 19) & 255);
    const int d_sizes[][2] = {{1, 1}, {15, 7}, {33, 19}, {97, 35}};
    for (size_t s = 0; s < sizeof(d_sizes) / sizeof(d_sizes[0]); s++) {
        int w = d_sizes[s][0], h = d_sizes[s][1];
        size_t n = (size_t)w * (size_t)h;
        size_t rb = ((size_t)w + 7u) / 8u;
        size_t xtg_sz = rb * (size_t)h;
        uint8_t *raw = (uint8_t *)malloc(n);
        uint8_t *gam = (uint8_t *)malloc(n);
        uint8_t *out1 = (uint8_t *)malloc(xtg_sz + 16u);
        uint8_t *out2 = (uint8_t *)malloc(xtg_sz + 16u);
        assert(raw && gam && out1 && out2);
        for (size_t i = 0; i < n; i++) raw[i] = (uint8_t)((i * 53u + 11u) & 255u);
        assert(lut_apply_u8(raw, lut, gam, (int)n) == 0);
        for (size_t i = 0; i < n; i++) assert(gam[i] == lut[raw[i]]);

        memset(out1, 0xA1, xtg_sz + 16u);
        memset(out2, 0xA2, xtg_sz + 16u);
        assert(floyd_serp_to_xtg(gam, out1, w, h, 0.94f, 128.0f) == 0);
        assert(floyd_lut_to_xtg(raw, lut, out2, w, h, 0.94f, 128.0f) == 0);
        assert(memcmp(out1, out2, xtg_sz) == 0);
        for (size_t k = 0; k < 16u; k++) assert(out2[xtg_sz + k] == 0xA2);

        assert(atkinson_serp_to_xtg(gam, out1, w, h, 0.85f, 128.0f) == 0);
        assert(atkinson_lut_to_xtg(raw, lut, out2, w, h, 0.85f, 128.0f) == 0);
        assert(memcmp(out1, out2, xtg_sz) == 0);

        assert(ostromoukhov_serp_to_xtg(gam, out1, w, h, 0.94f, 128.0f) == 0);
        assert(ostromoukhov_lut_to_xtg(raw, lut, out2, w, h, 0.94f, 128.0f) == 0);
        assert(memcmp(out1, out2, xtg_sz) == 0);

        assert(hybrid_bubble_clean_to_xtg(raw, gam, out1, w, h, 0.94f, 128.0f) == 0);
        assert(hybrid_floyd_lut_to_xtg(raw, lut, out2, w, h, 0.94f, 128.0f) == 0);
        assert(memcmp(out1, out2, xtg_sz) == 0);

        assert(hybrid_ostromoukhov_bubble_clean_to_xtg(raw, gam, out1, w, h, 0.94f, 128.0f) == 0);
        assert(hybrid_ostro_lut_to_xtg(raw, lut, out2, w, h, 0.94f, 128.0f) == 0);
        assert(memcmp(out1, out2, xtg_sz) == 0);

        free(raw); free(gam); free(out1); free(out2);
    }

    /* 2. hist_u8_rect exact counts on sub-rect */
    uint8_t img[32 * 24];
    for (int i = 0; i < 32 * 24; i++) img[i] = (uint8_t)(i & 255);
    int32_t hist[256];
    assert(hist_u8_rect(img, 32, 24, 3, 2, 29, 20, hist) == 0);
    int32_t tot = 0;
    for (int i = 0; i < 256; i++) tot += hist[i];
    assert(tot == (29 - 3) * (20 - 2));

    /* 3. folio_cluster_bboxes exact grouping */
    int boxes[4 * 5] = {
        10, 100, 18, 120, 80,
        22, 101, 30, 121, 80,
        35, 100, 42, 119, 75,
        200, 100, 210, 120, 90,
    };
    int roots[4] = {-1, -1, -1, -1};
    assert(folio_cluster_bboxes(boxes, 4, 24, roots) == 0);
    assert(roots[0] == roots[1] && roots[1] == roots[2] && roots[3] != roots[0]);

    /* 4. radon_downsample_u8 + radon_coarse_u8 + radon_sample_strip_u8 + skew_gutter_scores_u8 */
    uint8_t page[64 * 64];
    memset(page, 255, sizeof(page));
    for (int y = 0; y < 64; y++) {
        for (int x = 0; x < 64; x++) {
            int gy = 32 + (x - 32) / 4;
            if (y < gy - 3 || y > gy + 3) page[y * 64 + x] = 40;
        }
    }
    uint8_t ds[32 * 32];
    assert(radon_downsample_u8(page, 64, 64, 64, 2, 1, ds) == 0);
    float tans[1] = {0.25f};
    float sc[16]; int di[16], yc[16];
    int n_c = radon_coarse_u8(ds, NULL, 32, 32, tans, 1, 8, 24, 16, 12, 12, sc, di, yc, 16);
    assert(n_c >= 1);

    int xs_in[40], y_in[40];
    for (int i = 0; i < 40; i++) { xs_in[i] = 12 + i; y_in[i] = 32 + (xs_in[i] - 32) / 4; }
    uint8_t strip[7 * 40];
    float row_gut[7];
    assert(radon_sample_strip_u8(page, 64, 1, 64, 64, xs_in, y_in, 40, 3, 1, strip, row_gut) == 0);
    assert(row_gut[3] > 0.9f);

    float cos_a[2] = {1.0f, 0.9998477f};
    float sin_a[2] = {0.0f, 0.0174524f};
    int sk_out[2] = {-1, -1};
    assert(skew_gutter_scores_u8(page, 64, 64, 4, 60, 255, cos_a, sin_a, 2, sk_out) == 0);
    assert(sk_out[0] >= 0 && sk_out[1] >= 0);

    /* UBSan overflow regressions: valid w=32768 skew + ds=6000 radon_downsample + 4000->1 extreme downscale */
    uint8_t *wide_row = (uint8_t *)malloc(32768u);
    assert(wide_row != NULL);
    memset(wide_row, 255, 32768u);
    assert(skew_gutter_scores_u8(wide_row, 32768, 1, 0, 1, 255, cos_a, sin_a, 2, sk_out) == 0);
    assert(sk_out[0] == 1);
    free(wide_row);

    /* Valid 6000x6000 with ds=6000 tests 65 * 36_000_000 int64_t arithmetic with zero UBSan overflow! */
    uint8_t *ds_in = (uint8_t *)malloc(6000u * 6000u);
    uint8_t ds_out[1] = {0};
    assert(ds_in != NULL);
    memset(ds_in, 255, 6000u * 6000u);
    assert(radon_downsample_u8(ds_in, 6000, 6000, 6000, 6000, 1, ds_out) == 0);
    assert(ds_out[0] == 1);
    free(ds_in);

    uint8_t *ext_src = (uint8_t *)malloc(4000u * 4u);
    uint8_t ext_dst[4] = {0};
    assert(ext_src != NULL);
    memset(ext_src, 173, 4000u * 4u);
    assert(resize_u8_separable(ext_src, 4000, 4000, 4, ext_dst, 1, 1, 4, 1) == 0);
    for (int r = 0; r < 4; r++) assert(ext_dst[r] == 173);
    /* Sharp 0/255 step triggers negative Lanczos sidelobes (must have zero UBSan shift UB) */
    for (int r = 0; r < 4; r++) {
        memset(ext_src + (size_t)r * 4000u, 0, 2000u);
        memset(ext_src + (size_t)r * 4000u + 2000u, 255, 2000u);
    }
    uint8_t step_dst[64 * 4];
    assert(resize_u8_separable(ext_src, 4000, 4000, 4, step_dst, 64, 64, 4, 1) == 0);
    assert(step_dst[0] == 0 && step_dst[63] == 255);
    free(ext_src);

    /* 5. resize_u8_separable (Lanczos-3 & Keys-Bicubic, downscale, upscale, strided canvas + canaries) */
    const int r_cases[][4] = {
        {1, 1, 1, 1}, {1, 1, 9, 7}, {7, 9, 1, 1},
        {97, 83, 41, 37}, {37, 41, 97, 83}, {120, 160, 55, 73}, {64, 48, 128, 96},
    };
    for (size_t c = 0; c < sizeof(r_cases) / sizeof(r_cases[0]); c++) {
        int sw = r_cases[c][0], sh = r_cases[c][1], dw = r_cases[c][2], dh = r_cases[c][3];
        int s_stride = sw + 7, d_stride = dw + 11;
        uint8_t *src = (uint8_t *)malloc((size_t)s_stride * (size_t)sh);
        uint8_t *dst = (uint8_t *)malloc((size_t)d_stride * (size_t)dh + 32u);
        assert(src && dst);
        /* Constant field must be preserved exactly (partition of unity!) */
        memset(src, 173, (size_t)s_stride * (size_t)sh);
        for (int is_l = 0; is_l <= 1; is_l++) {
            memset(dst, 0xDD, (size_t)d_stride * (size_t)dh + 32u);
            assert(resize_u8_separable(src, s_stride, sw, sh, dst, d_stride, dw, dh, is_l) == 0);
            for (int y = 0; y < dh; y++) {
                for (int x = 0; x < dw; x++) assert(dst[y * d_stride + x] == 173);
                for (int x = dw; x < d_stride; x++) assert(dst[y * d_stride + x] == 0xDD);
            }
            for (size_t k = 0; k < 32u; k++) assert(dst[(size_t)d_stride * (size_t)dh + k] == 0xDD);
        }
        /* Gradient field sanity */
        for (int y = 0; y < sh; y++)
            for (int x = 0; x < sw; x++)
                src[y * s_stride + x] = (uint8_t)((x * 255) / (sw > 1 ? sw - 1 : 1));
        assert(resize_u8_separable(src, s_stride, sw, sh, dst, d_stride, dw, dh, 1) == 0);
        if (dw >= 8 && sw >= 8) {
            assert(dst[0] <= 20 && dst[dw - 1] >= 235);
        }
        free(src); free(dst);
    }
}

static void test_v240_kernels_and_ccl_stress(void) {
    /* 1. 2-pass scanline cc_label_u8 inverted-U merge canonical numbering + >70k CC stress */
    {
        uint8_t u_mask[6 * 9];
        memset(u_mask, 0, sizeof(u_mask));
        /* Two top legs at (y=1,x=1) and (y=1,x=7) joined at bottom row y=4 */
        for (int y = 1; y <= 4; y++) { u_mask[y * 9 + 1] = 1; u_mask[y * 9 + 7] = 1; }
        for (int x = 1; x <= 7; x++) u_mask[4 * 9 + x] = 1;
        /* Separate component inside U at (y=2, x=4) */
        u_mask[2 * 9 + 4] = 1;
        int32_t lbls[54];
        int bb[10];
        int tot = cc_label_u8(u_mask, 9, 6, lbls, bb, 2);
        assert(tot == 2);
        assert(lbls[1 * 9 + 1] == 1 && lbls[1 * 9 + 7] == 1 && lbls[4 * 9 + 4] == 1);
        assert(lbls[2 * 9 + 4] == 2);
        assert(bb[0] == 1 && bb[1] == 1 && bb[2] == 8 && bb[3] == 5 && bb[4] == 13);
        assert(bb[5] == 4 && bb[6] == 2 && bb[7] == 5 && bb[8] == 3 && bb[9] == 1);
    }
    {
        /* 75,000 isolated 1-pixel components in 600x500 (exceeds old 65,536 cap!) */
        int w = 600, h = 500;
        uint8_t *m = (uint8_t *)calloc((size_t)w * (size_t)h, 1u);
        int32_t *lbl = (int32_t *)malloc((size_t)w * (size_t)h * sizeof(int32_t));
        int *bb = (int *)malloc(80000u * 5u * sizeof(int));
        assert(m && lbl && bb);
        for (int y = 0; y < h; y += 2)
            for (int x = 0; x < w; x += 2)
                m[(size_t)y * (size_t)w + (size_t)x] = 1u;
        int tot = cc_label_u8(m, w, h, lbl, bb, 80000);
        assert(tot == 75000);
        assert(lbl[(size_t)(h - 2) * (size_t)w + (size_t)(w - 2)] == 75000);
        free(m); free(lbl); free(bb);
    }

    /* 2. Unified 2-bit XTH dither_lut_to_xth across all 5 modes + calibrated levels4 + error guards */
    {
        int w = 67, h = 53;
        size_t cb = ((size_t)h + 7u) / 8u;
        size_t out_sz = (size_t)w * cb * 2u;
        uint8_t *g = (uint8_t *)malloc((size_t)w * (size_t)h);
        uint8_t *o0 = (uint8_t *)malloc(out_sz + 16u);
        uint8_t *o1 = (uint8_t *)malloc(out_sz + 16u);
        uint8_t lut[256];
        for (int i = 0; i < 256; i++) lut[i] = (uint8_t)i;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                g[y * w + x] = (uint8_t)((x * 255) / (w - 1));
        for (int mode = 0; mode <= 4; mode++) {
            memset(o0, 0xCC, out_sz + 16u);
            assert(dither_lut_to_xth(g, lut, o0, w, h, mode, 0.94f, NULL) == 0);
            for (size_t k = 0; k < 16u; k++) assert(o0[out_sz + k] == 0xCC);
        }
        float custom_lv[4] = {0.0f, 68.0f, 184.0f, 255.0f};
        assert(dither_lut_to_xth(g, lut, o1, w, h, 4, 0.94f, custom_lv) == 0);
        float bad_lv[4] = {0.0f, 180.0f, 100.0f, 255.0f};
        assert(dither_lut_to_xth(g, lut, o1, w, h, 4, 0.94f, bad_lv) == -1);
        assert(dither_lut_to_xth(g, lut, o1, w, h, 9, 0.94f, NULL) == -1);
        free(g); free(o0); free(o1);
    }

    /* 3. descreen_halftone_u8 on periodic Ben-Day dot grid + 4-orientation stroke protection */
    {
        int w = 96, h = 96;
        uint8_t *src = (uint8_t *)malloc((size_t)w * (size_t)h);
        uint8_t *dst = (uint8_t *)malloc((size_t)w * (size_t)h);
        assert(src && dst);
        /* Isolated 2x2 Ben-Day dots on 4x4 grid (true periodic screentone -> MUST descreen!) */
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                src[y * w + x] = ((x % 4) < 2 && (y % 4) < 2) ? 20u : 240u;
        int rc = descreen_halftone_u8(src, dst, w, h, 256);
        assert(rc == 1);
        /* Center pixel must be smoothed into midtone */
        assert(dst[48 * w + 48] > 140 && dst[48 * w + 48] < 230);
        assert(descreen_halftone_u8(src, dst, w, h, 0) == 0);
        assert(memcmp(src, dst, (size_t)w * (size_t)h) == 0);
        /* Continuous 45-deg diagonal hatching lines -> 4-orientation stroke guard MUST protect (rc == 0)! */
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                src[y * w + x] = (((x + y) % 8) < 2) ? 20u : 250u;
        assert(descreen_halftone_u8(src, dst, w, h, 256) == 0);
        free(src); free(dst);
    }

    /* 4. flat_field_spine_u8: spine shadow -> 1, clean -> 0, dramatic half-black bleed -> 0 */
    {
        int w = 160, h = 128;
        uint8_t *src = (uint8_t *)malloc((size_t)w * (size_t)h);
        uint8_t *dst = (uint8_t *)malloc((size_t)w * (size_t)h);
        assert(src && dst);
        memset(src, 252, (size_t)w * (size_t)h);
        assert(flat_field_spine_u8(src, dst, w, h) == 0);
        /* Dramatic black bleed on left 30% (val=15 < 55) must NOT trigger! */
        for (int y = 0; y < h; y++) memset(src + (size_t)y * (size_t)w, 15, 48u);
        assert(flat_field_spine_u8(src, dst, w, h) == 0);
        /* Realistic spine shadow (95..252 ramp on left 22%) MUST trigger! */
        memset(src, 252, (size_t)w * (size_t)h);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < 35; x++)
                src[y * w + x] = (uint8_t)(95 + (157 * x) / 35);
        assert(flat_field_spine_u8(src, dst, w, h) == 1);
        assert(dst[64 * w + 2] >= 220);
        free(src); free(dst);
    }

    /* 5. rotate_small_angle_u8: identity, small-angle bounds, sw=32768 int64 overflow regression */
    {
        int w = 64, h = 80;
        uint8_t *src = (uint8_t *)malloc((size_t)w * (size_t)h);
        uint8_t *dst = (uint8_t *)malloc((size_t)(w + 8) * (size_t)(h + 8));
        assert(src && dst);
        memset(src, 200, (size_t)w * (size_t)h);
        assert(rotate_small_angle_u8(src, w, h, dst, w, h, 1.0f, 0.0f, 255) == 0);
        assert(memcmp(src, dst, (size_t)w * (size_t)h) == 0);
        assert(rotate_small_angle_u8(src, w, h, dst, w + 4, h + 4, 0.99939f, 0.0349f, 255) == 0);
        assert(dst[0] == 255 && dst[((h + 4) / 2) * (w + 4) + (w + 4) / 2] == 200);
        free(src); free(dst);

        /* sw=32768 UBSan int64 Q16 regression + NaN/Inf float guards */
        uint8_t *wrow = (uint8_t *)malloc(32768u);
        uint8_t *wdst = (uint8_t *)malloc(32768u);
        assert(wrow && wdst);
        memset(wrow, 180, 32768u);
        assert(rotate_small_angle_u8(wrow, 32768, 1, wdst, 32768, 1, 1.0f, 0.0f, 255) == 0);
        assert(wdst[0] == 180 && wdst[32767] == 180);
        assert(rotate_small_angle_u8(wrow, 32768, 1, wdst, 32768, 1, NAN, 0.0f, 255) == -1);
        assert(rotate_small_angle_u8(wrow, 32768, 1, wdst, 32768, 1, 1.0f, INFINITY, 255) == -1);
        free(wrow); free(wdst);
    }

    /* 6. NaN/Inf float guards across dither + skew kernels */
    {
        uint8_t g[16];
        uint8_t lut[256];
        uint8_t out[64];
        memset(g, 128, sizeof(g));
        for (int i = 0; i < 256; i++) lut[i] = (uint8_t)i;
        assert(floyd_serp_to_xtg(g, out, 4, 4, NAN, 128.0f) == -1);
        assert(floyd_serp_to_xtg(g, out, 4, 4, 0.94f, INFINITY) == -1);
        assert(atkinson_serp_to_xtg(g, out, 4, 4, -INFINITY, 128.0f) == -1);
        assert(ostromoukhov_serp_to_xtg(g, out, 4, 4, NAN, 128.0f) == -1);
        assert(floyd_serp_to_xth(g, out, 4, 4, NAN) == -1);
        assert(dither_lut_to_xth(g, lut, out, 4, 4, 4, NAN, NULL) == -1);
        float nan_lv[4] = {0.0f, NAN, 170.0f, 255.0f};
        assert(dither_lut_to_xth(g, lut, out, 4, 4, 4, 0.94f, nan_lv) == -1);
        float bad_cos[1] = {NAN}, ok_sin[1] = {0.0f};
        int sk[1] = {0};
        assert(skew_gutter_scores_u8(g, 4, 4, 0, 4, 255, bad_cos, ok_sin, 1, sk) == -1);
    }

    /* 7. descreen_halftone_u8: 3000x3000 int64 UBSan regression + negative controls (26.5deg, stipple, mid-dark) */
    {
        int w = 3000, h = 3000;
        uint8_t *big = (uint8_t *)malloc((size_t)w * (size_t)h);
        uint8_t *bdst = (uint8_t *)malloc((size_t)w * (size_t)h);
        assert(big && bdst);
        /* Seed a small 64x64 Ben-Day patch inside a 3000x3000 page to exercise banded int64 integral sums */
        memset(big, 250, (size_t)w * (size_t)h);
        for (int y = 200; y < 328; y++)
            for (int x = 200; x < 328; x++)
                big[(size_t)y * (size_t)w + (size_t)x] = ((x % 4) < 2 && (y % 4) < 2) ? 20u : 245u;
        int rc = descreen_halftone_u8(big, bdst, w, h, 200);
        assert(rc == 1);
        assert(bdst[264u * (size_t)w + 264u] > 140 && bdst[264u * (size_t)w + 264u] < 235);
        assert(bdst[2900u * (size_t)w + 2900u] == 250);
        free(big); free(bdst);

        /* Negative controls: 26.5-deg hatching & organic random stipple must NEVER trigger */
        int nw = 128, nh = 128;
        uint8_t *neg = (uint8_t *)malloc((size_t)nw * (size_t)nh);
        uint8_t *ndst = (uint8_t *)malloc((size_t)nw * (size_t)nh);
        assert(neg && ndst);
        for (int y = 0; y < nh; y++)
            for (int x = 0; x < nw; x++)
                neg[y * nw + x] = (((x + 2 * y) % 7) == 0) ? 20u : 250u;
        assert(descreen_halftone_u8(neg, ndst, nw, nh, 200) == 0);
        assert(memcmp(neg, ndst, (size_t)nw * (size_t)nh) == 0);

        uint32_t rng = 0x12345678u;
        for (int i = 0; i < nw * nh; i++) {
            rng = rng * 1664525u + 1013904223u;
            neg[i] = ((rng >> 24) < 76u) ? 25u : 245u;
        }
        assert(descreen_halftone_u8(neg, ndst, nw, nh, 200) == 0);
        free(neg); free(ndst);
    }

    /* 8. flat_field_spine_u8: flat mid-gray digital bleed -> 0, interior art untouched when spine triggers */
    {
        int w = 160, h = 128;
        uint8_t *src = (uint8_t *)malloc((size_t)w * (size_t)h);
        uint8_t *dst = (uint8_t *)malloc((size_t)w * (size_t)h);
        assert(src && dst);
        /* Flat digital mid-gray bleed panel (val=120 on left 30%) -> abrupt step, MUST return 0! */
        memset(src, 252, (size_t)w * (size_t)h);
        for (int y = 0; y < h; y++) memset(src + (size_t)y * (size_t)w, 120, 48u);
        assert(flat_field_spine_u8(src, dst, w, h) == 0);
        /* Spine ramp on left 22% with interior midtone art at x=80 -> interior MUST stay exact 180! */
        memset(src, 252, (size_t)w * (size_t)h);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < 35; x++) src[y * w + x] = (uint8_t)(95 + (157 * x) / 35);
            for (int x = 70; x < 110; x++) src[y * w + x] = 180;
        }
        assert(flat_field_spine_u8(src, dst, w, h) == 1);
        assert(dst[64 * w + 85] == 180);
        free(src); free(dst);
    }

    /* 9. order_panel_boxes_c & pack_upright_dp_c (single-source C11/WASM layout engine) */
    {
        /* 2x2 manga grid: TR(520,20,980,480), TL(20,20,480,480), BR(520,520,980,980), BL(20,520,480,980) */
        int boxes[4 * 4] = {
            20, 20, 480, 480,
            520, 20, 980, 480,
            20, 520, 480, 980,
            520, 520, 980, 980,
        };
        int out_rtl[4] = {0}, out_ltr[4] = {0};
        assert(order_panel_boxes_c(boxes, 4, 1, 20, out_rtl) == 0);
        assert(out_rtl[0] == 1 && out_rtl[1] == 0 && out_rtl[2] == 3 && out_rtl[3] == 2);
        assert(order_panel_boxes_c(boxes, 4, 0, 20, out_ltr) == 0);
        assert(out_ltr[0] == 0 && out_ltr[1] == 1 && out_ltr[2] == 2 && out_ltr[3] == 3);
        assert(order_panel_boxes_c(NULL, 4, 1, 20, out_rtl) == -1);
        assert(order_panel_boxes_c(boxes, -1, 1, 20, out_rtl) == -1);

        /* pack_upright_dp_c: two 600x650 panels on 1400x2000 page -> 480x800 screen.
         * Without min_scales they pack into 1 vstack screen (scale ~0.606);
         * with high_min=0.75 typography pressure splits them into 2 solo screens (scale ~0.80)! */
        int pboxes[2 * 4] = {40, 40, 640, 690, 40, 720, 640, 1370};
        int sc_start[4] = {0}, sc_cnt[4] = {0}, sc_lay[4] = {0};
        float p_scales[4] = {0};
        float no_min[2] = {0.0f, 0.0f};
        float high_min[2] = {0.75f, 0.75f};
        int ng1 = pack_upright_dp_c(pboxes, 2, 1400, 2000, 1, 480, 800, 1.48f, 2.35f, 0.65f, 12, no_min, sc_start, sc_cnt, sc_lay, p_scales);
        int ng2 = pack_upright_dp_c(pboxes, 2, 1400, 2000, 1, 480, 800, 1.48f, 2.35f, 0.65f, 12, high_min, sc_start, sc_cnt, sc_lay, p_scales);
        assert(ng1 == 1);
        assert(ng2 == 2 && sc_start[0] == 0 && sc_cnt[0] == 1 && sc_start[1] == 1 && sc_cnt[1] == 1);
        assert(pack_upright_dp_c(NULL, 2, 1400, 2000, 1, 480, 800, 1.48f, 2.35f, 0.65f, 12, NULL, sc_start, sc_cnt, sc_lay, p_scales) == -1);
        assert(pack_upright_dp_c(pboxes, 2, 1400, 2000, 1, 0, 800, 1.48f, 2.35f, 0.65f, 12, NULL, sc_start, sc_cnt, sc_lay, p_scales) == -1);
        /* n == 0 MUST return 0 without writing to out_panel_scales (zero OOB risk on 0-length buffers) */
        float canary_scale = -123.0f;
        assert(pack_upright_dp_c(NULL, 0, 1400, 2000, 1, 480, 800, 1.48f, 2.35f, 0.65f, 12, NULL, sc_start, sc_cnt, sc_lay, &canary_scale) == 0);
        assert(canary_scale == -123.0f);
    }

    /* 10. v3.0.0 consolidated C11 kernels: decode_xtg/xth, chip, stamp_overlay, dilate, decolor, levels, blank, bg, strip, trim, min_scales */
    {
        /* (a) decode_xtg_to_u8, decode_xth_to_u8, render_page_number_chip_u8, stamp_overlay_c */
        int w = 163, h = 239;
        size_t rb = ((size_t)w + 7u) / 8u;
        size_t cb = ((size_t)h + 7u) / 8u;
        uint8_t *raw = (uint8_t *)malloc((size_t)w * (size_t)h);
        uint8_t *xtg = (uint8_t *)malloc(rb * (size_t)h);
        uint8_t *xth = (uint8_t *)malloc((size_t)w * cb * 2u);
        uint8_t *dec = (uint8_t *)malloc((size_t)w * (size_t)h);
        assert(raw && xtg && xth && dec);
        memset(raw, 0, (size_t)w * (size_t)h);
        assert(floyd_serp_to_xtg(raw, xtg, w, h, 0.94f, 128.0f) == 0);
        assert(decode_xtg_to_u8(xtg, dec, w, h) == 0 && dec[0] == 0 && dec[(size_t)w * (size_t)h - 1u] == 0);
        assert(floyd_serp_to_xth(raw, xth, w, h, 0.94f) == 0);
        assert(decode_xth_to_u8(xth, dec, w, h) == 0 && dec[0] == 0);

        int cw = 0, ch = 0;
        assert(render_page_number_chip_u8(41, 635, NULL, &cw, &ch, 0) == 0 && cw > 20 && ch == 11);
        uint8_t *chip = (uint8_t *)malloc((size_t)cw * (size_t)ch);
        assert(chip && render_page_number_chip_u8(41, 635, chip, &cw, &ch, cw * ch) == 0);
        assert(render_page_number_chip_u8(41, 635, chip, &cw, &ch, cw * ch - 1) == -1);
        assert(render_page_number_chip_u8(-1, 10, chip, &cw, &ch, cw * ch) == -1);

        int chaps[2] = {0, 5};
        assert(stamp_overlay_c(xtg, w, h, 1, 1, 4, 10, chaps, 2, 4, 1, 0, 1, 1, 0, 0, 0, 0, 0) == 1);
        assert(stamp_overlay_c(xth, w, h, 2, 2, 4, 10, chaps, 2, 4, 1, 1, 1, 1, 12, 8, 10, 8, 16) == 1);
        assert(stamp_overlay_c(raw, w, h, 0, 1, 0, 10, chaps, 2, 4, 1, 0, 1, 1, 0, 0, 0, 0, 0) == 0);
        assert(stamp_overlay_c(NULL, w, h, 1, 1, 1, 10, NULL, 0, 4, 1, 0, 1, 0, 0, 0, 0, 0, 0) == -1);
        free(chip); free(raw); free(xtg); free(xth); free(dec);

        /* (b) dilate_u8_c exact square expansion + canary */
        uint8_t m[20 * 20];
        uint8_t d[20 * 20 + 8];
        memset(m, 0, sizeof(m));
        memset(d, 0xEE, sizeof(d));
        m[10 * 20 + 10] = 1;
        assert(dilate_u8_c(m, d, 20, 20, 2) == 0);
        int sum_d = 0;
        for (int i = 0; i < 400; i++) sum_d += d[i];
        assert(sum_d == 25);
        for (int k = 0; k < 8; k++) assert(d[400 + k] == 0xEE);
        assert(dilate_u8_c(NULL, d, 20, 20, 1) == -1);
        assert(dilate_u8_c(m, d, 20, 20, -1) == -1);

        /* (c) decolorize_contrast_preserving_u8 on isoluminant red/green vs neutral gray */
        int dw = 64, dh = 64;
        uint8_t *rgb = (uint8_t *)malloc((size_t)dw * (size_t)dh * 3u);
        uint8_t *outg = (uint8_t *)malloc((size_t)dw * (size_t)dh);
        assert(rgb && outg);
        for (int y = 0; y < dh; y++) {
            for (int x = 0; x < dw; x++) {
                uint8_t *p = rgb + ((size_t)y * (size_t)dw + (size_t)x) * 3u;
                if (x < 32) { p[0] = 220; p[1] = 30; p[2] = 30; }
                else        { p[0] = 30;  p[1] = 127; p[2] = 30; }
            }
        }
        assert(decolorize_contrast_preserving_u8(rgb, dw, dh, 3, 0, NULL) == 1);
        assert(decolorize_contrast_preserving_u8(rgb, dw, dh, 3, 0, outg) == 1);
        assert(abs((int)outg[32 * dw + 10] - (int)outg[32 * dw + 50]) >= 80);
        memset(rgb, 140, (size_t)dw * (size_t)dh * 3u);
        assert(decolorize_contrast_preserving_u8(rgb, dw, dh, 3, 0, outg) == 0);
        assert(decolorize_contrast_preserving_u8(rgb, dw, dh, 3, 1, outg) == 0 && outg[0] == 140);
        assert(decolorize_contrast_preserving_u8(rgb, dw, dh, 2, 0, outg) == -1);
        free(rgb); free(outg);

        /* (d) normalize_levels_u8, is_blank_page_u8, infer_canvas_bg_u8, strip_scanner_edge_lines_u8, trim_margins_box_u8 */
        int tw = 200, th = 260;
        uint8_t *pg = (uint8_t *)malloc((size_t)tw * (size_t)th);
        uint8_t *pg_out = (uint8_t *)malloc((size_t)tw * (size_t)th);
        assert(pg && pg_out);
        memset(pg, 250, (size_t)tw * (size_t)th);
        assert(is_blank_page_u8(pg, tw, th) == 1);
        assert(infer_canvas_bg_u8(pg, tw, th) == 255);
        for (int y = 40; y < 220; y++) memset(pg + (size_t)y * (size_t)tw + 30u, 36, 140u);
        assert(is_blank_page_u8(pg, tw, th) == 0);
        assert(normalize_levels_u8(pg, pg_out, tw, th) == 1 && pg_out[0] == 255 && pg_out[100 * tw + 80] == 0);
        /* Add detached 1px scanner edge line on right border and verify trim_margins_box_u8 strips it */
        for (int y = 40; y < 180; y++) pg[y * tw + (tw - 1)] = 15;
        int tbox[4] = {0, 0, 0, 0};
        assert(trim_margins_box_u8(pg, tw, th, 1.5f, 2, tbox) == 1);
        assert(tbox[0] >= 26 && tbox[0] <= 30 && tbox[2] >= 170 && tbox[2] <= 174);
        assert(trim_margins_box_u8(pg, tw, th, NAN, 2, tbox) == -1);
        assert(trim_margins_box_u8(pg, tw, th, 1.5f, -1, tbox) == -1);
        free(pg); free(pg_out);

        /* (e) estimate_panel_min_scales_c */
        uint8_t *tp = (uint8_t *)malloc(200u * 200u);
        assert(tp);
        memset(tp, 250, 200u * 200u);
        int b4[4] = {10, 10, 190, 190};
        float sc_out[1] = {0.0f};
        assert(estimate_panel_min_scales_c(tp, 200, 200, b4, 1, 0.4f, 2.0f, 9.5f, sc_out) == 0);
        assert(sc_out[0] == 0.4f);
        assert(estimate_panel_min_scales_c(NULL, 200, 200, b4, 1, 0.4f, 2.0f, 9.5f, sc_out) == -1);
        free(tp);
    }
}

static void test_v300_domain_invariants(void) {
    /* D-04: Reject unstable dither strength > 1.0f and verify UB-free strength=1.0f on extreme ramp */
    uint8_t img[64 * 64];
    uint8_t out_xtg[8 * 64];
    uint8_t out_xth[64 * 8 * 2];
    for (int i = 0; i < 64 * 64; i++) img[i] = (uint8_t)((i * 7) & 255);
    assert(ostromoukhov_serp_to_xtg(img, out_xtg, 64, 64, 1.5f, 128.0f) == -1);
    assert(floyd_serp_to_xtg(img, out_xtg, 64, 64, 1.5f, 128.0f) == -1);
    assert(dither_lut_to_xth(img, NULL, out_xth, 64, 64, 1, 1.5f, NULL) == -1);
    assert(ostromoukhov_serp_to_xtg(img, out_xtg, 64, 64, 1.0f, 128.0f) == 0);
    assert(dither_lut_to_xth(img, NULL, out_xth, 64, 64, 1, 1.0f, NULL) == 0);

    /* D-07: Identical bboxes preserve deterministic input order [0, 1] */
    int eq_boxes[8] = {100, 100, 300, 300, 100, 100, 300, 300};
    int eq_ord[2] = {-1, -1};
    assert(order_panel_boxes_c(eq_boxes, 2, 1, 12, eq_ord) == 0);
    assert(eq_ord[0] == 0 && eq_ord[1] == 1);

    /* D-01 & V-03: target_zoom=1.35 does not collapse to whole AND paired panels stay <= 1.60x scale ratio */
    int pboxes[12] = {20, 20, 980, 420, 360, 450, 640, 610, 20, 640, 980, 1360};
    int st[3], cnt[3], lay[3];
    float sc[3];
    int n_scr = pack_upright_dp_c(pboxes, 3, 1000, 1400, 1, 1236, 1648, 1.35f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
    assert(n_scr >= 2);
    for (int s = 0; s < n_scr; s++) {
        if (cnt[s] >= 2) {
            float mn = sc[st[s]], mx = sc[st[s]];
            for (int m = 1; m < cnt[s]; m++) {
                if (sc[st[s] + m] < mn) mn = sc[st[s] + m];
                if (sc[st[s] + m] > mx) mx = sc[st[s] + m];
            }
            assert(mx <= mn * 1.61f);
        }
    }

    /* D-23: radon_coarse_u8 steep slope=4.0f + top-K peak retention (max_out=2) */
    uint8_t gut[64 * 64];
    memset(gut, 0, sizeof(gut));
    for (int x = 0; x < 64; x++) {
        int y = 32 + (x - 32) / 2;
        if (y >= 1 && y < 63) { gut[(y - 1) * 64 + x] = 1; gut[y * 64 + x] = 1; gut[(y + 1) * 64 + x] = 1; }
    }
    float slopes[4] = {4.0f, -4.0f, 0.0f, 0.5f};
    float out_sc[2]; int out_di[2], out_yc[2];
    int rn = radon_coarse_u8(gut, NULL, 64, 64, slopes, 4, 8, 56, 16, 12, 8, out_sc, out_di, out_yc, 2);
    assert(rn >= 1);
    int found_last = 0;
    for (int k = 0; k < rn; k++) if (out_di[k] == 3) found_last = 1;
    assert(found_last == 1);
}

static void test_round2_adversarial_c11_invariants(void) {
    /* A1: Signed 32-bit overflow guards (must NEVER OOB SEGV, heap-abort, or wrap negative) */
    {
        uint8_t buf64[64 * 64];
        uint8_t dst64[64 * 64];
        memset(buf64, 1, sizeof(buf64));
        assert(strip_scanner_edge_lines_u8(buf64, 64, 64, 0x40000000) == 0);
        assert(strip_scanner_edge_lines_u8(buf64, 64, 64, INT_MAX) == 0);
        assert(dilate_u8_c(buf64, dst64, 64, 64, INT_MAX) == 0);
        assert(dst64[0] == 1 && dst64[64 * 64 - 1] == 1);

        uint8_t ov[128 * 128];
        memset(ov, 255, sizeof(ov));
        assert(stamp_overlay_c(ov, 128, 128, 0, 1, 1, 10, NULL, 0, INT_MAX, 1, 0, 1, 0, 0, 0, 0, 0, 0) <= 0);
        assert(stamp_overlay_c(ov, 128, 128, 0, 1, 1, 10, NULL, 0, 4, 1, 0, 1, 0, 0, 0, 0, 0, 1500000000) >= 0);
        int cw = 0, ch = 0;
        assert(render_page_number_chip_u8(INT_MAX, INT_MAX, NULL, &cw, &ch, 0) == -1);

        int tbox[4] = {0, 0, 0, 0};
        memset(buf64, 255, sizeof(buf64));
        for (int y = 16; y < 48; y++) memset(buf64 + y * 64 + 16, 10, 32);
        assert(trim_margins_box_u8(buf64, 64, 64, 1.5f, INT_MAX, tbox) == 0);

        int pboxes[2 * 4] = {10, 10, 200, 200, 10, 220, 200, 410};
        int st[2], cnt[2], lay[2];
        float sc[2];
        int ng = pack_upright_dp_c(pboxes, 2, 400, 600, 1, 480, 800, 1.48f, 2.35f, 0.65f, INT_MAX / 2, NULL, st, cnt, lay, sc);
        assert(ng == 2); /* huge gap must NOT wrap negative into vstack! */

        /* O3-5: order_panel_boxes_c(tol=INT_MAX) & folio_cluster_bboxes(max_fh=INT_MAX) overflow guards */
        int pinwheel[16] = {30, 30, 420, 390, 450, 30, 670, 560, 30, 420, 260, 870, 290, 590, 670, 870};
        int ord4[4] = {0};
        assert(order_panel_boxes_c(pinwheel, 4, 1, INT_MAX, ord4) == -1);
        assert(order_panel_boxes_c(pinwheel, 4, 1, -1, ord4) == -1);
        int fb5[10] = {999999990, 100, 1000000000, 120, 80, 1000000005, 100, 1000000015, 120, 80};
        int par2[2] = {0};
        assert(folio_cluster_bboxes(fb5, 2, INT_MAX, par2) == -1);
        assert(folio_cluster_bboxes(fb5, 2, 32, par2) == 0);
    }

    /* A7: strip_scanner_edge_lines_u8 exact D4 transpose & rot90 symmetry */
    {
        int n = 200;
        uint8_t *orig = (uint8_t *)calloc((size_t)n * (size_t)n, 1u);
        uint8_t *tr = (uint8_t *)calloc((size_t)n * (size_t)n, 1u);
        assert(orig && tr);
        for (int y = 0; y < 30; y++) orig[y * n + 0] = 1;
        for (int x = 6; x < 46; x++) orig[1 * n + x] = 1;
        for (int y = 80; y < 160; y++) memset(orig + y * n + 80, 1, 80);
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
                tr[x * n + y] = orig[y * n + x];
        assert(strip_scanner_edge_lines_u8(orig, n, n, 0) == 0);
        assert(strip_scanner_edge_lines_u8(tr, n, n, 0) == 0);
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++)
                assert(orig[y * n + x] == tr[x * n + y]);
        free(orig); free(tr);
    }

    /* A8: normalize_levels_u8 leaves flat constant dark frames v in [10..38] strictly untouched */
    {
        uint8_t flat[64 * 64], dst[64 * 64];
        for (int v = 10; v <= 38; v += 7) {
            memset(flat, (uint8_t)v, sizeof(flat));
            assert(normalize_levels_u8(flat, dst, 64, 64) == 0);
        }
    }

    /* A5: trim_margins_box_u8 exact D1 horizontal mirror symmetry + 2px monotonic AA ramp peel */
    {
        uint8_t sym1[200 * 40];
        memset(sym1, 10, sizeof(sym1));
        for (int y = 0; y < 200; y++) {
            for (int x = 0; x < 4; x++) { sym1[y * 40 + x] = 255; sym1[y * 40 + (39 - x)] = 255; }
            sym1[y * 40 + 4] = 140;
            sym1[y * 40 + 35] = 140;
        }
        int tb[4] = {0};
        assert(trim_margins_box_u8(sym1, 40, 200, 1.5f, 2, tb) == 1);
        assert(tb[0] + tb[2] == 40);

        uint8_t *ramp = (uint8_t *)malloc(600u * 600u);
        assert(ramp);
        memset(ramp, 10, 600u * 600u);
        for (int y = 0; y < 600; y++) {
            memset(ramp + (size_t)y * 600u, 255, 50u);
            ramp[(size_t)y * 600u + 50u] = 190;
            ramp[(size_t)y * 600u + 51u] = 90;
        }
        for (int y = 100; y < 500; y++) memset(ramp + (size_t)y * 600u + 120u, 230, 300u);
        assert(trim_margins_box_u8(ramp, 600, 600, 1.5f, 2, tb) == 1);
        assert(tb[0] == 52);
        free(ramp);
    }
}

static void test_round4_adversarial_c11_invariants(void) {
    /* O4-5: wasm32 32-bit target_w*target_h overflow guard + extreme box coords UB guard */
    {
        int pboxes[8] = {10, 10, 200, 200, 10, 220, 200, 410};
        int st[2], cnt[2], lay[2];
        float sc[2] = {0.0f, 0.0f};
        int n65 = pack_upright_dp_c(pboxes, 2, 400, 600, 1, 65536, 65536, 1.48f, 2.35f, 0.65f, 12, NULL, st, cnt, lay, sc);
        assert(n65 >= 1 && n65 <= 2 && isfinite(sc[0]) && sc[0] > 0.0f && isfinite(sc[1]) && sc[1] > 0.0f);

        int huge_boxes[8] = {-1000000000, 0, 1000000000, 100, 0, 0, 100, 100};
        int ord[2] = {0};
        assert(order_panel_boxes_c(huge_boxes, 2, 1, 12, ord) == -1);
        assert(pack_upright_dp_c(huge_boxes, 2, 1000, 1000, 1, 480, 800, 1.48f, 2.35f, 0.65f, 12, NULL, st, cnt, lay, sc) == -1);

        int extrem_boxes[8] = {INT_MIN, 0, INT_MAX, 100, 0, 0, 100, 100};
        assert(order_panel_boxes_c(extrem_boxes, 2, 1, 12, ord) == -1);
        assert(pack_upright_dp_c(extrem_boxes, 2, 1000, 1000, 1, 480, 800, 1.48f, 2.35f, 0.65f, 12, NULL, st, cnt, lay, sc) == -1);
    }

    /* O4-4: flat_field_spine_u8 exact fliplr D1 symmetry on odd-width pedestal & double-page spread */
    {
        int w1 = 129, h1 = 128;
        uint8_t *a1 = (uint8_t *)malloc((size_t)w1 * (size_t)h1);
        uint8_t *f1 = (uint8_t *)malloc((size_t)w1 * (size_t)h1);
        uint8_t *oa1 = (uint8_t *)malloc((size_t)w1 * (size_t)h1);
        uint8_t *of1 = (uint8_t *)malloc((size_t)w1 * (size_t)h1);
        assert(a1 && f1 && oa1 && of1);
        memset(a1, 252, (size_t)w1 * (size_t)h1);
        for (int y = 0; y < h1; y++) {
            for (int x = 0; x < 24; x++) a1[y * w1 + x] = (uint8_t)(100 + (152 * x) / 24);
        }
        /* Put lifted-black ink at x=32 (w1/4, mirrors to x=96 = w1-1-w1/4) in middle rows so col_p95 stays 252 */
        for (int y = 30; y < 98; y++) a1[y * w1 + 32] = 24;
        for (int y = 0; y < h1; y++)
            for (int x = 0; x < w1; x++)
                f1[y * w1 + (w1 - 1 - x)] = a1[y * w1 + x];
        int r_a1 = flat_field_spine_u8(a1, oa1, w1, h1);
        int r_f1 = flat_field_spine_u8(f1, of1, w1, h1);
        assert(r_a1 == 1 && r_f1 == 1);
        for (int y = 0; y < h1; y++)
            for (int x = 0; x < w1; x++)
                assert(oa1[y * w1 + x] == of1[y * w1 + (w1 - 1 - x)]);
        free(a1); free(f1); free(oa1); free(of1);

        int w2 = 400, h2 = 240;
        uint8_t *a2 = (uint8_t *)malloc((size_t)w2 * (size_t)h2);
        uint8_t *f2 = (uint8_t *)malloc((size_t)w2 * (size_t)h2);
        uint8_t *oa2 = (uint8_t *)malloc((size_t)w2 * (size_t)h2);
        uint8_t *of2 = (uint8_t *)malloc((size_t)w2 * (size_t)h2);
        assert(a2 && f2 && oa2 && of2);
        memset(a2, 250, (size_t)w2 * (size_t)h2);
        for (int y = 0; y < h2; y++) {
            for (int x = 176; x < 224; x++) {
                int dist = (x < 200) ? (199 - x) : (x - 200);
                a2[y * w2 + x] = (uint8_t)(120 + (130 * dist) / 24);
            }
        }
        for (int y = 0; y < h2; y++)
            for (int x = 0; x < w2; x++)
                f2[y * w2 + (w2 - 1 - x)] = a2[y * w2 + x];
        int r_a2 = flat_field_spine_u8(a2, oa2, w2, h2);
        int r_f2 = flat_field_spine_u8(f2, of2, w2, h2);
        assert(r_a2 == 1 && r_f2 == 1);
        for (int y = 0; y < h2; y++)
            for (int x = 0; x < w2; x++)
                assert(oa2[y * w2 + x] == of2[y * w2 + (w2 - 1 - x)]);
        free(a2); free(f2); free(oa2); free(of2);
    }

    /* O4-2: is_textured_paper must NOT clip textured canvas/highlights when pure-white bubbles exist */
    {
        int w = 400, h = 400;
        uint8_t *tp = (uint8_t *)malloc((size_t)w * (size_t)h);
        uint8_t *to = (uint8_t *)malloc((size_t)w * (size_t)h);
        assert(tp && to);
        /* Case A: 0.3% dark ink (p01<=130, Stage 1 inactive) + 2% white speech bubbles + 225 highlights */
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                tp[y * w + x] = (uint8_t)(194 + ((x * 11 + y * 7) % 17));
        for (int y = 20; y < 44; y++) memset(tp + y * w + 20, 10, 20); /* 480px = 0.3% dark ink */
        for (int y = 100; y < 140; y++) memset(tp + y * w + 20, 255, 80); /* 2% pure-white bubble */
        for (int y = 200; y < 260; y++) memset(tp + y * w + 20, 225, 100); /* highlight */
        int applied_a = normalize_levels_u8(tp, to, w, h);
        assert(applied_a == 0);
        /* Case B: 4% pure-black ink (lo=0) + 3.5% white bubbles (hi=255, Stage 1 identity) + 225 highlights */
        for (int y = 20; y < 84; y++) memset(tp + y * w + 20, 0, 100);
        for (int y = 100; y < 170; y++) memset(tp + y * w + 20, 255, 80); /* 3.5% pure-white bubble */
        int applied_b = normalize_levels_u8(tp, to, w, h);
        assert(applied_b == 0 || to[230 * w + 50] < 248);
        free(tp); free(to);
    }

    /* O4-3: strip_scanner_edge_lines_u8 preserves y=2 rule behind empty y=1 AND y=1 rule across 14px gap */
    {
        int w = 400, h = 400;
        uint8_t *m = (uint8_t *)calloc((size_t)w * (size_t)h, 1u);
        assert(m);
        for (int x = 10; x < 30; x++) m[0 * w + x] = 1;    /* k=0 smudge */
        for (int x = 10; x < 200; x++) m[2 * w + x] = 1;   /* y=2 rule behind empty y=1 row */
        for (int x = 44; x < 200; x++) m[1 * w + x] = 1;   /* y=1 rule separated by 14px horizontal void */
        for (int y = 60; y < 340; y++) memset(m + y * w + 40, 1, 320);
        assert(strip_scanner_edge_lines_u8(m, w, h, 0) == 0);
        int sum_y2 = 0, sum_y1 = 0;
        for (int x = 10; x < 44; x++) sum_y2 += m[2 * w + x];
        for (int x = 44; x < 200; x++) sum_y1 += m[1 * w + x];
        assert(sum_y2 == 34);
        assert(sum_y1 == 156);
        free(m);

        /* Real-scan tilted physical-corner hairline (k=0 on right + k=1..2 touching x=0 corner) is stripped D4-symmetrically */
        uint8_t *tc = (uint8_t *)calloc((size_t)w * (size_t)h, 1u);
        assert(tc);
        for (int x = 250; x < 390; x++) tc[0 * w + x] = 1;
        for (int x = 0; x < 120; x++) tc[1 * w + x] = 1;
        for (int x = 0; x < 50; x++) tc[2 * w + x] = 1;
        for (int y = 60; y < 340; y++) memset(tc + y * w + 40, 1, 320);
        assert(strip_scanner_edge_lines_u8(tc, w, h, 0) == 0);
        int rem_tc = 0;
        for (int y = 0; y < 3; y++)
            for (int x = 0; x < w; x++) rem_tc += tc[y * w + x];
        assert(rem_tc == 0);
        free(tc);
    }
}

int main(void) {
    test_overflow_and_null_guards();
    test_non_div8_canaries_and_xth();
    test_project_and_cc();
    test_v230_vision_and_resizer();
    test_v240_kernels_and_ccl_stress();
    test_v300_domain_invariants();
    test_round2_adversarial_c11_invariants();
    test_round4_adversarial_c11_invariants();
    printf("[PASS] All C11 ASan/UBSan unit & canary tests passed!\n");
    return 0;
}
