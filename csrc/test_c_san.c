#include "eink_fast.h"

#include <assert.h>
#include <limits.h>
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

int main(void) {
    test_overflow_and_null_guards();
    test_non_div8_canaries_and_xth();
    test_project_and_cc();
    test_v230_vision_and_resizer();
    printf("[PASS] All C11 ASan/UBSan unit & canary tests passed!\n");
    return 0;
}
