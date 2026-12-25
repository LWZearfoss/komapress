/* =========================================================================
 * Native C11 Unit & Regression Tests for L4 Unified Panel & Diagonal Engine
 * (csrc/kp_panels.c)
 * ========================================================================= */

#include "komapress.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <stdlib.h>
#include <string.h>

static void test_white_black_gray_gutters_and_d1_symmetry(void) {
    /* 1) Clean 6-panel white-gutter manga page + exact D1 horizontal mirror equivariance */
    kp_canvas_t p6 = kp_canvas_new(1050, 1500, 255);
    KP_CHECK(p6.px != NULL);
    const int gt[6][4] = {
        {50, 50, 995, 360},
        {540, 388, 995, 760},
        {50, 388, 512, 760},
        {540, 788, 995, 1110},
        {50, 788, 512, 1110},
        {50, 1138, 995, 1445},
    };
    for (int i = 0; i < 6; i++) {
        kp_canvas_draw_panel(&p6, gt[i][0], gt[i][1], gt[i][2], gt[i][3], 5, 190, 10);
    }
    int b_rtl[32 * 4], bg_rtl = 0;
    int n_rtl = kp_detect_panels_u8(p6.px, p6.w, p6.h, 1, 528, 792, b_rtl, 32, &bg_rtl);
    KP_CHECK_EQ(n_rtl, 6);
    KP_CHECK_EQ(bg_rtl, 255);
    KP_CHECK(b_rtl[1 * 4 + 0] > b_rtl[2 * 4 + 0]); /* RTL: right panel precedes left */

    kp_canvas_t p6m = kp_canvas_mirror_x(&p6);
    int b_ltr[32 * 4], bg_ltr = 0;
    int n_ltr = kp_detect_panels_u8(p6m.px, p6m.w, p6m.h, 0, 528, 792, b_ltr, 32, &bg_ltr);
    KP_CHECK_EQ(n_ltr, 6);
    KP_CHECK_EQ(bg_ltr, 255);
    for (int i = 0; i < 6; i++) {
        KP_CHECK_EQ(p6.w - b_rtl[i * 4 + 2], b_ltr[i * 4 + 0]);
        KP_CHECK_EQ(b_rtl[i * 4 + 1], b_ltr[i * 4 + 1]);
        KP_CHECK_EQ(p6.w - b_rtl[i * 4 + 0], b_ltr[i * 4 + 2]);
        KP_CHECK_EQ(b_rtl[i * 4 + 3], b_ltr[i * 4 + 3]);
    }
    kp_canvas_free(&p6);
    kp_canvas_free(&p6m);

    /* 2) Black-gutter flashback 4-panel page -> bg == 0, 4 panels */
    kp_canvas_t blk = kp_canvas_new(900, 1300, 10);
    KP_CHECK(blk.px != NULL);
    kp_canvas_draw_panel(&blk, 40, 40, 860, 400, 4, 195, 250);
    kp_canvas_draw_panel(&blk, 465, 430, 860, 860, 4, 195, 250);
    kp_canvas_draw_panel(&blk, 40, 430, 435, 860, 4, 195, 250);
    kp_canvas_draw_panel(&blk, 40, 890, 860, 1260, 4, 195, 250);
    int b_blk[32 * 4], bg_blk = 255;
    int n_blk = kp_detect_panels_u8(blk.px, blk.w, blk.h, 1, 480, 800, b_blk, 32, &bg_blk);
    kp_canvas_free(&blk);
    KP_CHECK_EQ(n_blk, 4);
    KP_CHECK_EQ(bg_blk, 0);

    /* 3) Flat-gray flashback gutter page -> 4 panels */
    kp_canvas_t gry = kp_canvas_new(900, 1300, 165);
    KP_CHECK(gry.px != NULL);
    kp_canvas_draw_panel(&gry, 45, 45, 855, 400, 5, 225, 15);
    kp_canvas_draw_panel(&gry, 470, 430, 855, 850, 5, 225, 15);
    kp_canvas_draw_panel(&gry, 45, 430, 430, 850, 5, 225, 15);
    kp_canvas_draw_panel(&gry, 45, 880, 855, 1255, 5, 225, 15);
    int b_gry[32 * 4], bg_gry = 0;
    int n_gry = kp_detect_panels_u8(gry.px, gry.w, gry.h, 1, 480, 800, b_gry, 32, &bg_gry);
    kp_canvas_free(&gry);
    KP_CHECK_EQ(n_gry, 4);
    KP_CHECK_EQ(bg_gry, 255);
}

static void test_diagonal_polygon_split_and_sfx_guard(void) {
    /* 1) Clean slanted diagonal panel split -> 2 polygon regions in RTL centroid order */
    kp_canvas_t dg = kp_canvas_new(600, 800, 255);
    KP_CHECK(dg.px != NULL);
    for (int y = 30; y < 770; y++) {
        for (int x = 30; x < 570; x++) {
            int border = (y < 36 || y >= 764 || x < 36 || x >= 564);
            double d = fabs((double)(x - 300) - (double)(y - 400) * 0.25);
            if (d < 8.0) dg.px[y * 600 + x] = 255;
            else if (d < 13.0 || border) dg.px[y * 600 + x] = 10;
            else dg.px[y * 600 + x] = 140;
        }
    }
    kp_region_list_t list;
    memset(&list, 0, sizeof(list));
    int bg = 0;
    KP_CHECK_EQ(kp_detect_panel_regions_u8(dg.px, dg.w, dg.h, 1, 480, 800, 1, 0, &list, &bg), 0);
    KP_CHECK_EQ(bg, 255);
    KP_CHECK_EQ(list.count, 2);
    KP_CHECK(list.regions[0].poly_count >= 3 && list.regions[1].poly_count >= 3);
    /* Right panel precedes left panel in RTL */
    KP_CHECK(list.regions[0].x0 + list.regions[0].x1 > list.regions[1].x0 + list.regions[1].x1);
    /* Verify portable region_list accessors match struct fields exactly */
    KP_CHECK_EQ(kp_region_list_count(&list), 2);
    int32_t meta[2 * 9];
    KP_CHECK_EQ(kp_region_list_copy_regions_i32(&list, meta), 2);
    KP_CHECK_EQ(meta[0], list.regions[0].x0);
    KP_CHECK_EQ(meta[5], list.regions[0].poly_count);
    kp_region_list_free(&list);
    kp_canvas_free(&dg);

    /* 2) Negative control: tapered diagonal sword inside a single panel must NOT falsely split */
    kp_canvas_t sw = kp_canvas_new(700, 900, 255);
    KP_CHECK(sw.px != NULL);
    kp_canvas_draw_panel(&sw, 30, 30, 670, 870, 5, 120, 10);
    for (int y = 40; y < 860; y++) {
        double cx = 120.0 + (double)(y - 40) * 0.55;
        double hw = 4.0 + (double)(y - 40) * 0.035; /* strongly tapered width! */
        for (int x = (int)(cx - hw - 4); x <= (int)(cx + hw + 4); x++) {
            if (x < 36 || x >= 664) continue;
            double d = fabs((double)x - cx);
            if (d < hw) sw.px[y * 700 + x] = 250;
            else if (d < hw + 3.0) sw.px[y * 700 + x] = 15;
        }
    }
    int box4[4] = {30, 30, 670, 870};
    double poly[8] = {30.0, 30.0, 670.0, 30.0, 670.0, 870.0, 30.0, 870.0};
    double pa[64], pb[64];
    int na = 0, nb = 0, fam = 0;
    int hit = kp_find_best_diagonal_cut_u8(sw.px, sw.w, sw.h, box4, poly, 4, 255, pa, &na, pb, &nb, 32, &fam);
    kp_canvas_free(&sw);
    KP_CHECK_EQ(hit, 0);
}

static void test_webtoon_slicer_and_peel_dust(void) {
    /* 1) Ultra-tall webtoon with clean white gutters snaps cleanly without slicing artwork */
    kp_canvas_t wt = kp_canvas_new(600, 3200, 255);
    KP_CHECK(wt.px != NULL);
    kp_canvas_draw_panel(&wt, 40, 40, 560, 700, 4, 180, 15);
    kp_canvas_draw_panel(&wt, 40, 820, 560, 1550, 4, 160, 15);
    kp_canvas_draw_panel(&wt, 40, 1680, 560, 2400, 4, 170, 15);
    kp_canvas_draw_panel(&wt, 40, 2520, 560, 3140, 4, 190, 15);
    int boxes[32 * 4];
    int n = kp_suri_vertical_strips_u8(wt.px, wt.w, wt.h, 480, 800, 255, boxes, 32);
    kp_canvas_free(&wt);
    KP_CHECK(n >= 3 && n <= 6);
    /* Every strip must be non-overlapping along y when snapping to gutters */
    for (int i = 1; i < n; i++) {
        KP_CHECK(boxes[i * 4 + 1] >= boxes[(i - 1) * 4 + 3] - 4);
    }

    /* 2) Dust sliver peeling preserves >=99.5% ink and D1 symmetry */
    int cnts[200];
    memset(cnts, 0, sizeof(cnts));
    cnts[0] = 2; /* isolated 2px dust speck on left behind 30px empty moat */
    for (int i = 32; i < 168; i++) cnts[i] = 40;
    cnts[199] = 2; /* symmetric 2px dust speck on right */
    int lo = 0, hi = 200;
    KP_CHECK_EQ(kp_peel_dust_sliver_1d(cnts, 200, 136 * 40 + 4, &lo, &hi), 0);
    KP_CHECK_EQ(lo, 32);
    KP_CHECK_EQ(hi, 168);
}

static void test_wide_panoramic_split_d1_symmetry_and_negative_controls(void) {
    /* 1) Wide panoramic panel splits safely off a 2-line bubble & obeys exact D1 mirror symmetry (M-3 & M-4) */
    kp_canvas_t wp = kp_canvas_new(1000, 1200, 255);
    kp_canvas_draw_panel(&wp, 40, 40, 960, 340, 5, 165, 12); /* wide 920x300 panoramic top panel (aspect 3.07) */
    kp_canvas_draw_panel(&wp, 40, 380, 480, 1160, 5, 175, 12);
    kp_canvas_draw_panel(&wp, 520, 380, 960, 1160, 5, 175, 12);
    /* 2-line speech bubble straddling center x=500 inside the wide panel (x=455..545, y=120..210) */
    kp_canvas_draw_panel(&wp, 455, 120, 545, 210, 2, 255, 12);
    for (int row = 0; row < 2; row++) {
        int ry = 138 + row * 28;
        for (int gx = 468; gx < 532; gx += 10) kp_canvas_fill_rect(&wp, gx, ry, gx + 5, ry + 14, 15);
    }
    kp_region_list_t r_rtl, r_ltr;
    memset(&r_rtl, 0, sizeof(r_rtl));
    memset(&r_ltr, 0, sizeof(r_ltr));
    int bgr = 255, bgl = 255;
    KP_CHECK_EQ(kp_detect_panel_regions_u8(wp.px, 1000, 1200, 1, 480, 800, 1, 1, &r_rtl, &bgr), 0);
    /* Wide panel must sub-split into 2 top panels without slicing x=455..545 */
    int top_cnt = 0;
    for (int i = 0; i < r_rtl.count; i++) {
        const kp_region_t *r = &r_rtl.regions[i];
        if (r->y1 <= 360) {
            top_cnt++;
            KP_CHECK(!(r->x0 > 458 && r->x0 < 542) && !(r->x1 > 458 && r->x1 < 542));
        }
    }
    KP_CHECK_EQ(top_cnt, 2);

    /* Exact D1 horizontal mirror symmetry when toggling rtl 1 <-> 0 (M-3 guard!) */
    kp_canvas_t wpm = kp_canvas_mirror_x(&wp);
    KP_CHECK_EQ(kp_detect_panel_regions_u8(wpm.px, 1000, 1200, 0, 480, 800, 1, 1, &r_ltr, &bgl), 0);
    KP_CHECK_EQ(r_rtl.count, r_ltr.count);
    for (int i = 0; i < r_rtl.count; i++) {
        KP_CHECK_EQ(1000 - r_rtl.regions[i].x1, r_ltr.regions[i].x0);
        KP_CHECK_EQ(r_rtl.regions[i].y0, r_ltr.regions[i].y0);
        KP_CHECK_EQ(1000 - r_rtl.regions[i].x0, r_ltr.regions[i].x1);
        KP_CHECK_EQ(r_rtl.regions[i].y1, r_ltr.regions[i].y1);
    }
    kp_region_list_free(&r_rtl); kp_region_list_free(&r_ltr);
    kp_canvas_free(&wp); kp_canvas_free(&wpm);

    /* 2) Negative control: unframed prose/afterword page must NOT be shredded into paragraph strips (M-4) */
    kp_canvas_t pr = kp_canvas_new(900, 1300, 255);
    for (int para = 0; para < 5; para++) {
        int py0 = 120 + para * 210;
        for (int line = 0; line < 5; line++) {
            int ly = py0 + line * 28;
            for (int gx = 100; gx < 800; gx += 16) kp_canvas_fill_rect(&pr, gx, ly, gx + 10, ly + 14, 25);
        }
    }
    int bp[64], bgp = 255;
    int np = kp_detect_panels_u8(pr.px, 900, 1300, 1, 480, 800, bp, 16, &bgp);
    kp_canvas_free(&pr);
    KP_CHECK_EQ(np, 1);

    /* 3) Negative control: halftone gray full-bleed cover & tall 2:1 cover must NOT false-split (M-4) */
    kp_canvas_t cov = kp_canvas_new(800, 1600, 255);
    kp_canvas_draw_halftone(&cov, 0, 0, 800, 1600, 4, 150, 215);
    kp_canvas_fill_rect(&cov, 120, 180, 680, 320, 20); /* title banner */
    kp_canvas_fill_ellipse(&cov, 400, 950, 260, 420, 90);
    int bc[64], bgc = 255;
    int nc = kp_detect_panels_u8(cov.px, 800, 1600, 1, 480, 800, bc, 16, &bgc);
    kp_canvas_free(&cov);
    KP_CHECK_EQ(nc, 1);
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_white_black_gray_gutters_and_d1_symmetry);
    KP_RUN_TEST(test_diagonal_polygon_split_and_sfx_guard);
    KP_RUN_TEST(test_webtoon_slicer_and_peel_dust);
    KP_RUN_TEST(test_wide_panoramic_split_d1_symmetry_and_negative_controls);
    return kp_test_summary("test_panels_and_diagonal");
}
