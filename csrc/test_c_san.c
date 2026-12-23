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

int main(void) {
    test_overflow_and_null_guards();
    test_non_div8_canaries_and_xth();
    test_project_and_cc();
    printf("[PASS] All C11 ASan/UBSan unit & canary tests passed!\n");
    return 0;
}
