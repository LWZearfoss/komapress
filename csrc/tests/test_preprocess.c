#include "include/komapress.h"
#include "tests/kp_test_harness.h"
#include "tests/kp_test_canvas.h"

#include <math.h>

static void test_geom_runs_clusters_and_borders(void) {
    uint8_t m[16] = {0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1};
    int spans[16] = {0};
    int nr = kp_find_runs_u8(m, 16, 2, spans, 8);
    KP_CHECK_EQ(nr, 3);
    KP_CHECK_EQ(spans[0], 1); KP_CHECK_EQ(spans[1], 4);
    KP_CHECK_EQ(spans[2], 7); KP_CHECK_EQ(spans[3], 9);
    KP_CHECK_EQ(spans[4], 12); KP_CHECK_EQ(spans[5], 16);

    int nc = kp_cluster_indices_u8(m, 16, 2, spans, 8);
    KP_CHECK_EQ(nc, 2);
    KP_CHECK_EQ(spans[0], 1); KP_CHECK_EQ(spans[1], 9);
    KP_CHECK_EQ(spans[2], 12); KP_CHECK_EQ(spans[3], 16);

    /* 1px anti-aliasing gap bridged cleanly (1,1,1,0,1,0,1,1 -> 8), 2px gap not bridged */
    KP_CHECK_EQ(kp_max_bridged_run_u8(m, 16), 8);

    /* Continuous border vs alternating prose text (>=2px inter-letter gaps) */
    uint8_t solid[100];
    uint8_t prose[100];
    memset(solid, 1, 100);
    for (int i = 0; i < 100; i++) prose[i] = (uint8_t)((i % 5) < 3);
    KP_CHECK_EQ(kp_line_is_continuous_border_u8(solid, 100, 0.50), 1);
    KP_CHECK_EQ(kp_line_is_continuous_border_u8(prose, 100, 0.50), 0);

    /* D1 mirror-equivariance of kp_select_symmetric_cuts */
    int cuts[8] = {100, 120, 290, 310, 480, 500, 690, 710};
    int out_a[8] = {0}, out_b[8] = {0};
    int na = kp_select_symmetric_cuts(cuts, 4, 800, 140, out_a, 4);
    int rev[8];
    for (int i = 0; i < 4; i++) {
        rev[(3 - i) * 2] = 800 - cuts[i * 2 + 1];
        rev[(3 - i) * 2 + 1] = 800 - cuts[i * 2];
    }
    int nb = kp_select_symmetric_cuts(rev, 4, 800, 140, out_b, 4);
    KP_CHECK_EQ(na, nb);
    for (int i = 0; i < na; i++) {
        KP_CHECK_EQ(out_a[i * 2], 800 - out_b[(nb - 1 - i) * 2 + 1]);
        KP_CHECK_EQ(out_a[i * 2 + 1], 800 - out_b[(nb - 1 - i) * 2]);
    }
}

static void test_geom_poly_clip_and_scanline_partition(void) {
    /* Split a 100x100 square along diagonal x - y = 0 -> exact zero-overlap, zero-crack partition! */
    double rect[8] = {0.0, 0.0, 100.0, 0.0, 100.0, 100.0, 0.0, 100.0};
    double p1[16], p2[16];
    int n1 = kp_clip_poly_halfplane(rect, 4, 1.0, -1.0, 0.0, p1, 8);
    int n2 = kp_clip_poly_halfplane(rect, 4, -1.0, 1.0, 0.0, p2, 8);
    KP_CHECK(n1 >= 3);
    KP_CHECK(n2 >= 3);
    KP_CHECK_NEAR(kp_poly_area(p1, n1), 5000.0, 1e-6);
    KP_CHECK_NEAR(kp_poly_area(p2, n2), 5000.0, 1e-6);

    uint8_t m1[10000], m2[10000];
    KP_CHECK_EQ(kp_rasterize_poly_u8(p1, n1, 0, 0, 100, 100, m1), 0);
    KP_CHECK_EQ(kp_rasterize_poly_u8(p2, n2, 0, 0, 100, 100, m2), 0);
    int overlap = 0, covered = 0;
    for (int i = 0; i < 10000; i++) {
        int a = (m1[i] > 0), b = (m2[i] > 0);
        if (a && b) overlap++;
        if (a || b) covered++;
    }
    KP_CHECK_EQ(overlap, 0);
    KP_CHECK_EQ(covered, 10000);
}

static void test_rotate90_and_skew_estimation(void) {
    /* rotate_u8_90 4x CW == identity, CW then CCW == identity */
    uint8_t src[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    uint8_t cw[12], back[12];
    KP_CHECK_EQ(rotate_u8_90(src, 4, 3, 1, cw), 0);
    KP_CHECK_EQ(cw[0 * 3 + 2], 1); /* (0,0) -> (2,0) */
    KP_CHECK_EQ(rotate_u8_90(cw, 3, 4, 2, back), 0);
    KP_CHECK(memcmp(src, back, 12) == 0);

    /* Synthetic skewed 4-row manga page rotated by +2.0 deg -> estimate_skew_angle_u8 recovers ~-2.0 deg */
    kp_canvas_t pg = kp_canvas_new(700, 1000, 255);
    for (int r = 0; r < 4; r++) {
        kp_canvas_draw_panel(&pg, 40, 40 + r * 235, 660, 250 + r * 235, 4, 120, 15);
    }
    double rad = 2.0 * 3.14159265358979323846 / 180.0;
    kp_canvas_t skewed = kp_canvas_new(700, 1000, 255);
    KP_CHECK_EQ(rotate_small_angle_u8(pg.px, 700, 1000, skewed.px, 700, 1000, (float)cos(rad), (float)sin(rad), 255), 0);
    double ang0 = 99.0, ang_sk = 99.0;
    KP_CHECK_EQ(estimate_skew_angle_u8(pg.px, 700, 1000, &ang0), 0);
    KP_CHECK_EQ(estimate_skew_angle_u8(skewed.px, 700, 1000, &ang_sk), 0);
    KP_CHECK_NEAR(ang0, 0.0, 1e-9);
    KP_CHECK(fabs(ang_sk + 2.0) <= 0.45);
    kp_canvas_free(&pg);
    kp_canvas_free(&skewed);
}

static void test_spread_split_and_bubble_avoidance(void) {
    /* Double-page spread with a multi-line white speech bubble straddling center x=800 */
    kp_canvas_t sp = kp_canvas_new(1600, 1000, 255);
    kp_canvas_draw_panel(&sp, 40, 40, 770, 960, 4, 150, 15);
    kp_canvas_draw_panel(&sp, 830, 40, 1560, 960, 4, 150, 15);
    /* Place clear multi-line text bubble straddling x=800 (with horizontal + vertical stroke transitions) */
    kp_canvas_fill_rect(&sp, 720, 300, 880, 500, 255);
    for (int ln = 0; ln < 4; ln++) {
        int y = 330 + ln * 34;
        for (int x = 740; x < 860; x += 8) {
            kp_canvas_fill_rect(&sp, x, y, x + 5, y + 3, 15);
            kp_canvas_fill_rect(&sp, x, y + 6, x + 4, y + 9, 15);
            kp_canvas_fill_rect(&sp, x, y, x + 2, y + 14, 15);
        }
    }
    int hit_b = col_slices_bubble_u8(sp.px, 1600, 1000, 800);
    int boxes[12] = {0};
    int n = split_spread_boxes_u8(sp.px, 1600, 1000, 1, 0, boxes);
    kp_canvas_free(&sp);
    KP_CHECK_EQ(hit_b, 1);
    KP_CHECK_EQ(n, 2);
    /* RTL: right page first, seam shifted strictly outside the bubble's text block [740..860] */
    KP_CHECK(boxes[0] >= 860 || boxes[6] <= 740);

    /* 3-page foldout spread (W > 2.15 * H) -> 3 slices in RTL order */
    kp_canvas_t f3 = kp_canvas_new(2400, 1000, 255);
    kp_canvas_draw_panel(&f3, 30, 30, 780, 970, 4, 140, 15);
    kp_canvas_draw_panel(&f3, 820, 30, 1580, 970, 4, 140, 15);
    kp_canvas_draw_panel(&f3, 1620, 30, 2370, 970, 4, 140, 15);
    int n3 = split_spread_boxes_u8(f3.px, 2400, 1000, 1, 0, boxes);
    int n3_auto = split_spread_boxes_u8(f3.px, 2400, 1000, 1, 1, boxes);
    kp_canvas_free(&f3);
    KP_CHECK_EQ(n3, 3);
    KP_CHECK(boxes[0] > boxes[4] && boxes[4] > boxes[8]);
    KP_CHECK_EQ(n3_auto, 3);
}

static void test_folio_pruning_precision_and_recall(void) {
    /* 1) Bottom-margin folio under solid panel border -> erased cleanly */
    kp_canvas_t pg = kp_canvas_new(800, 1200, 255);
    kp_canvas_draw_panel(&pg, 60, 50, 740, 1060, 4, 210, 15);
    /* Draw 2-digit folio "12" at bottom center below panel border */
    kp_canvas_fill_rect(&pg, 386, 1100, 390, 1120, 15);
    kp_canvas_fill_rect(&pg, 396, 1100, 408, 1104, 15);
    kp_canvas_fill_rect(&pg, 404, 1100, 408, 1111, 15);
    kp_canvas_fill_rect(&pg, 396, 1109, 408, 1113, 15);
    kp_canvas_fill_rect(&pg, 396, 1109, 400, 1120, 15);
    kp_canvas_fill_rect(&pg, 396, 1116, 408, 1120, 15);

    uint8_t *out = (uint8_t *)malloc(800u * 1200u);
    KP_CHECK(out != NULL);
    int rc = prune_page_numbers_u8(pg.px, out, 800, 1200);
    KP_CHECK_EQ(rc, 1);
    for (int y = 1100; y < 1120; y++) {
        for (int x = 386; x < 408; x++) {
            KP_CHECK_EQ(out[y * 800 + x], 255);
        }
    }
    /* Panel border itself must be 100% intact */
    KP_CHECK(out[1058 * 800 + 400] <= 20);

    /* 2) Vertical exclamation mark '!' in side margin MUST NOT be pruned (Round 3 regression) */
    kp_canvas_t bang = kp_canvas_new(800, 1200, 255);
    kp_canvas_draw_panel(&bang, 60, 50, 730, 1140, 4, 210, 15);
    kp_canvas_fill_rect(&bang, 766, 1000, 770, 1022, 15); /* stem h=22 */
    kp_canvas_fill_rect(&bang, 766, 1030, 770, 1035, 15); /* dot h=5 -> 22 > 1.55*5 */
    KP_CHECK_EQ(prune_page_numbers_u8(bang.px, out, 800, 1200), 0);

    /* 3) Vertical side-margin 2-digit folio "10" MUST be pruned */
    kp_canvas_t vside = kp_canvas_new(800, 1200, 255);
    kp_canvas_draw_panel(&vside, 60, 50, 730, 1140, 4, 210, 15);
    kp_canvas_fill_rect(&vside, 766, 1000, 770, 1018, 15);
    kp_canvas_draw_rect_border(&vside, 763, 1026, 773, 1044, 2, 15);
    KP_CHECK_EQ(prune_page_numbers_u8(vside.px, out, 800, 1200), 1);
    KP_CHECK_EQ(out[1010 * 800 + 768], 255);
    KP_CHECK_EQ(out[1035 * 800 + 763], 255);

    /* 4) Black-margin bottom folio -> erased cleanly to dark bg */
    kp_canvas_t blk = kp_canvas_new(800, 1200, 5);
    kp_canvas_draw_panel(&blk, 60, 50, 740, 1060, 4, 60, 240);
    kp_canvas_fill_rect(&blk, 386, 1100, 390, 1120, 245);
    kp_canvas_fill_rect(&blk, 396, 1100, 408, 1120, 245);
    kp_canvas_fill_rect(&blk, 400, 1104, 404, 1116, 5);
    KP_CHECK_EQ(prune_page_numbers_u8(blk.px, out, 800, 1200), 1);
    KP_CHECK(out[1110 * 800 + 388] <= 20);

    free(out);
    kp_canvas_free(&pg);
    kp_canvas_free(&bang);
    kp_canvas_free(&vside);
    kp_canvas_free(&blk);
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_geom_runs_clusters_and_borders);
    KP_RUN_TEST(test_geom_poly_clip_and_scanline_partition);
    KP_RUN_TEST(test_rotate90_and_skew_estimation);
    KP_RUN_TEST(test_spread_split_and_bubble_avoidance);
    KP_RUN_TEST(test_folio_pruning_precision_and_recall);
    return kp_test_summary("test_preprocess");
}
