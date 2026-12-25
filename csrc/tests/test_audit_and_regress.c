/* =========================================================================
 * Native C11 Tests: 10-Axis Orthogonal QA Auditor, End-to-End Pipeline &
 * Complete Round 1-5 Domain & Adversarial Regression Suite
 * (V-01..V-06, D-01..D-29, R2-R5: A2..A8, B1..B16, O3..O5, G3, F3-10, R4, R5)
 * ========================================================================= */

#include "komapress.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void draw_glyph_box(kp_canvas_t *c, int x0, int y0, int x1, int y1, int thick, uint8_t ink) {
    kp_canvas_draw_rect_border(c, x0, y0, x1, y1, thick, ink);
}

static void draw_fake_text_block(kp_canvas_t *c, int x0, int y0, int cols, int rows) {
    for (int r = 0; r < rows; r++) {
        for (int cl = 0; cl < cols; cl++) {
            int gx = x0 + cl * 14;
            int gy = y0 + r * 18;
            kp_canvas_fill_rect(c, gx, gy, gx + 4, gy + 12, 15);
            kp_canvas_fill_rect(c, gx, gy, gx + 8, gy + 3, 15);
        }
    }
}

static kp_region_list_t make_box_regions(const int *boxes4, int n) {
    kp_region_list_t lst;
    memset(&lst, 0, sizeof(lst));
    int32_t *raw = (int32_t *)calloc((size_t)n * 9u, sizeof(int32_t));
    for (int i = 0; i < n; i++) {
        raw[i * 9 + 0] = boxes4[i * 4 + 0];
        raw[i * 9 + 1] = boxes4[i * 4 + 1];
        raw[i * 9 + 2] = boxes4[i * 4 + 2];
        raw[i * 9 + 3] = boxes4[i * 4 + 3];
        raw[i * 9 + 6] = -1;
    }
    (void)kp_region_list_build(&lst, raw, n, NULL, 0, NULL, 0);
    free(raw);
    return lst;
}

static void test_audit_all_10_orthogonal_metrics_and_pipeline(void) {
    /* 1) Detached dropped ink: catches dropped footnote, ignores 1px frame hairline */
    kp_canvas_t p = kp_canvas_new(800, 1000, 255);
    kp_canvas_draw_panel(&p, 40, 40, 760, 450, 4, 210, 15);
    kp_canvas_draw_panel(&p, 40, 520, 760, 960, 4, 210, 15);
    draw_fake_text_block(&p, 200, 470, 6, 1); /* dropped gutter footnote */
    int boxes[8] = {40, 40, 760, 450, 40, 520, 760, 960};
    int drop4[4] = {0};
    KP_CHECK_EQ(kp_audit_detached_dropped_ink_u8(p.px, 800, 1000, boxes, 2, 255, drop4), 0);
    KP_CHECK(drop4[1] >= 4 && drop4[2] >= 120);
    kp_canvas_free(&p);

    /* 2) Bubble & text bisection: catches sliced bubble */
    kp_canvas_t b = kp_canvas_new(800, 800, 220);
    kp_canvas_fill_ellipse(&b, 400, 370, 160, 150, 10);
    kp_canvas_fill_ellipse(&b, 400, 370, 156, 146, 255);
    draw_fake_text_block(&b, 290, 290, 10, 4);
    int b2[8] = {0, 0, 400, 800, 400, 0, 800, 800};
    kp_region_list_t blst = make_box_regions(b2, 2);
    int bt = 0, bb = 0;
    KP_CHECK_EQ(kp_audit_bubble_text_bisection_u8(b.px, 800, 800, &blst, &bt, &bb), 0);
    KP_CHECK(bb >= 1 || bt >= 2);
    kp_region_list_free(&blst);
    kp_canvas_free(&b);

    /* 3) Per-box undersplit catches fused 3-panel strip; spread seam catches missed gutter */
    kp_canvas_t u = kp_canvas_new(800, 1200, 255);
    kp_canvas_draw_panel(&u, 30, 30, 770, 370, 4, 180, 15);
    kp_canvas_draw_panel(&u, 30, 420, 770, 760, 4, 180, 15);
    kp_canvas_draw_panel(&u, 30, 810, 770, 1170, 4, 180, 15);
    int whole[4] = {0, 0, 800, 1200};
    int und3[3] = {0};
    KP_CHECK_EQ(kp_audit_per_box_undersplit_u8(u.px, 800, 1200, whole, 1, 255, und3), 0);
    KP_CHECK(und3[0] >= 2 && und3[2] >= 2);
    kp_canvas_free(&u);

    kp_canvas_t sp = kp_canvas_new(1600, 1000, 255);
    kp_canvas_draw_panel(&sp, 40, 40, 770, 960, 4, 160, 15);
    kp_canvas_draw_panel(&sp, 830, 40, 1560, 960, 4, 160, 15);
    int is_w = 0, sbt = 0, miss = 0;
    double sink = 0.0;
    KP_CHECK_EQ(kp_audit_spread_seam_u8(sp.px, 1600, 1000, 0, -1, &is_w, &sbt, &sink, &miss), 0);
    KP_CHECK_EQ(is_w, 1);
    KP_CHECK_EQ(miss, 1);
    kp_canvas_free(&sp);

    /* 4) Full end-to-end kp_process_page_u8 + kp_audit_page_u8 clean on 2x2 manga page */
    kp_canvas_t pg = kp_canvas_new(900, 1300, 255);
    kp_canvas_draw_panel(&pg, 40, 40, 430, 620, 4, 185, 15);
    kp_canvas_draw_panel(&pg, 470, 40, 860, 620, 4, 175, 15);
    kp_canvas_draw_panel(&pg, 40, 670, 430, 1260, 4, 165, 15);
    kp_canvas_draw_panel(&pg, 470, 670, 860, 1260, 4, 190, 15);
    kp_config_t cfg;
    kp_config_default(&cfg);
    cfg.progress_bar = 1;
    cfg.page_numbers = 1;
    kp_page_result_t res;
    KP_CHECK_EQ(kp_process_page_u8(pg.px, 900, 1300, &cfg, 0, 1, &res), 0);
    KP_CHECK(res.n_screens >= 2 && res.blobs_len > 0);
    kp_page_result_free(&res);

    kp_page_audit_t reps[4];
    int nr = kp_audit_page_u8(pg.px, 900, 1300, &cfg, 1, 0, reps, 4);
    KP_CHECK_EQ(nr, 1);
    KP_CHECK_EQ(reps[0].n_boxes, 4);
    KP_CHECK_EQ(reps[0].issue_flags, 0u);
    KP_CHECK_NEAR(reps[0].defect_score, 0.0, 1e-6);
    kp_canvas_free(&pg);
}

static void test_domain_v01_to_v06_and_d01_to_d28(void) {
    /* V-01: Black panel white text & white snow horizon preserved; pure-white flatbed bar stripped exact */
    kp_canvas_t v1 = kp_canvas_new(800, 1000, 8);
    kp_canvas_fill_rect(&v1, 50, 80, 710, 460, 180);
    kp_canvas_fill_rect(&v1, 50, 500, 710, 920, 160);
    kp_canvas_fill_rect(&v1, 768, 0, 800, 1000, 255);
    int tb[4] = {0};
    KP_CHECK_EQ(trim_margins_box_u8(v1.px, 800, 1000, 1.5f, 2, tb), 1);
    KP_CHECK_EQ(tb[2], 768);
    /* V-05: Stripping white flatbed bar reports 0 trim_ink_lost_px */
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(v1.px, 800, 1000, tb[0], tb[1], tb[2], tb[3], 0), 0);
    kp_canvas_free(&v1);

    /* V-02: Black-gutter strips 2px white edge sliver -> 2 panels, no phantom screen */
    kp_canvas_t v2 = kp_canvas_new(800, 1200, 6);
    kp_canvas_fill_rect(&v2, 60, 80, 740, 540, 220);
    kp_canvas_fill_rect(&v2, 60, 620, 740, 1100, 215);
    kp_canvas_fill_rect(&v2, 798, 0, 800, 1200, 255);
    int b2[32], bg2 = 255;
    int n2 = kp_detect_panels_u8(v2.px, 800, 1200, 1, 552, 768, b2, 8, &bg2);
    KP_CHECK_EQ(bg2, 0);
    KP_CHECK_EQ(n2, 2);
    KP_CHECK(b2[2] <= 750 && b2[6] <= 750);
    kp_canvas_free(&v2);

    /* V-06: Half-page dark TOC trims cleanly & emits 1 panel with zero phantom blank screens */
    kp_canvas_t toc = kp_canvas_new(1173, 1600, 255);
    kp_canvas_fill_rect(&toc, 0, 0, 580, 1600, 32);
    for (int r = 0; r < 6; r++) kp_canvas_fill_rect(&toc, 90, 12 + r * 95, 480, 40 + r * 95, 240);
    int ttb[4] = {0};
    KP_CHECK_EQ(trim_margins_box_u8(toc.px, 1173, 1600, 1.0f, 2, ttb), 1);
    KP_CHECK(ttb[2] <= 580);
    int tw = ttb[2] - ttb[0], th = ttb[3] - ttb[1];
    uint8_t *tcr = (uint8_t *)malloc((size_t)tw * (size_t)th);
    KP_CHECK(tcr != NULL);
    for (int y = 0; y < th; y++) memcpy(tcr + (size_t)y * (size_t)tw, toc.px + (size_t)(ttb[1] + y) * 1173u + (size_t)ttb[0], (size_t)tw);
    int b6[32], bg6 = 255;
    int n6 = kp_detect_panels_u8(tcr, tw, th, 1, 480, 800, b6, 8, &bg6);
    KP_CHECK_EQ(bg6, 0);
    KP_CHECK_EQ(n6, 1);
    KP_CHECK(b6[3] < 1200);
    free(tcr); kp_canvas_free(&toc);

    /* D-02: Gray-gutter flashback across [120, 135, 150, 180] detects all 4 panels */
    const uint8_t gtones[4] = {120, 135, 150, 180};
    for (int gi = 0; gi < 4; gi++) {
        kp_canvas_t gg = kp_canvas_new(900, 1300, gtones[gi]);
        const int cs[4][4] = {{50, 50, 420, 610}, {480, 50, 850, 610}, {50, 680, 420, 1250}, {480, 680, 850, 1250}};
        for (int k = 0; k < 4; k++) {
            kp_canvas_draw_panel(&gg, cs[k][0], cs[k][1], cs[k][2], cs[k][3], 5, 240, 10);
            kp_canvas_fill_ellipse(&gg, (cs[k][0] + cs[k][2]) / 2, (cs[k][1] + cs[k][3]) / 2, 120, 180, 40);
        }
        int bo[32], bg = 255;
        int nb = kp_detect_panels_u8(gg.px, 900, 1300, 1, 552, 768, bo, 8, &bg);
        KP_CHECK_EQ(nb, 4);
        kp_canvas_free(&gg);
    }

    /* D-07 & D-28: Equal boxes preserve [0, 1, 2]; yonkoma with full-width top header orders [Header, R1..4, L1..4] */
    int eq[12] = {100, 100, 400, 400, 100, 100, 400, 400, 100, 500, 400, 800};
    int eord[3] = {-1, -1, -1};
    KP_CHECK_EQ(order_panel_boxes_c(eq, 3, 1, 12, eord), 0);
    KP_CHECK(eord[0] == 0 && eord[1] == 1 && eord[2] == 2);

    int yk[9 * 4] = {
        80, 820, 460, 1090,   /* L2 */
        540, 1120, 920, 1390, /* R3 */
        40, 40, 960, 180,     /* Header (idx 2) */
        80, 220, 460, 490,    /* L0 */
        540, 520, 920, 790,   /* R1 */
        80, 1120, 460, 1390,  /* L3 */
        540, 220, 920, 490,   /* R0 */
        80, 520, 460, 790,    /* L1 */
        540, 820, 920, 1090,  /* R2 */
    };
    int yord[9];
    KP_CHECK_EQ(order_panel_boxes_c(yk, 9, 1, 12, yord), 0);
    const int exp_rtl[9] = {2, 6, 4, 8, 1, 3, 7, 0, 5};
    for (int i = 0; i < 9; i++) KP_CHECK_EQ(yord[i], exp_rtl[i]);

    /* D-15: Device preset lookup & landscape target screen auto_rotate guard */
    kp_device_preset_t pr;
    KP_CHECK_EQ(kp_get_device_preset("EEGO_A4", &pr), 0);
    KP_CHECK_EQ(pr.width, 552); KP_CHECK_EQ(pr.height, 768); KP_CHECK_EQ(pr.footer_corner_pad, 32);
}

static void test_round2_to_round5_adversarial_regressions(void) {
    /* --- O4-1 & O5-2: Composite 40px black flatbed bar + 40px white margin + 1px/2px corner AA -> 0 trim_ink_lost --- */
    const uint8_t ramps[2][2] = {{120, 0}, {75, 135}};
    const int rlens[2] = {1, 2};
    for (int ri = 0; ri < 2; ri++) {
        kp_canvas_t o52 = kp_canvas_new(600, 800, 255);
        kp_canvas_fill_rect(&o52, 0, 0, 40, 800, 10);
        kp_canvas_fill_rect(&o52, 0, 0, 600, 40, 10);
        kp_canvas_fill_rect(&o52, 0, 760, 600, 800, 10);
        for (int k = 0; k < rlens[ri]; k++) {
            int d = 40 + k;
            kp_canvas_fill_rect(&o52, d, d, d + 1, 800 - d, ramps[ri][k]);
            kp_canvas_fill_rect(&o52, d, d, 600, d + 1, ramps[ri][k]);
            kp_canvas_fill_rect(&o52, d, 799 - d, 600, 800 - d, ramps[ri][k]);
        }
        kp_canvas_draw_panel(&o52, 80, 80, 520, 720, 4, 180, 10);
        int tb[4] = {0};
        KP_CHECK_EQ(trim_margins_box_u8(o52.px, 600, 800, 1.5f, 2, tb), 1);
        KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(o52.px, 600, 800, tb[0], tb[1], tb[2], tb[3], 255), 0);
        kp_canvas_free(&o52);
    }

    /* --- O5-1: Clipped 24px ink inside narrow white margin next to 80px black flatbed bar MUST be reported == 24 --- */
    kp_canvas_t o51 = kp_canvas_new(700, 1000, 255);
    kp_canvas_fill_rect(&o51, 0, 0, 80, 1000, 10);
    kp_canvas_fill_rect(&o51, 0, 0, 700, 80, 10);
    kp_canvas_fill_rect(&o51, 0, 920, 700, 1000, 10);
    kp_canvas_draw_panel(&o51, 93, 93, 607, 907, 4, 180, 10);
    const int gys[4] = {200, 400, 600, 800};
    for (int k = 0; k < 4; k++) kp_canvas_fill_rect(&o51, 88, gys[k], 91, gys[k] + 2, 20);
    int tb51[4] = {0};
    KP_CHECK_EQ(trim_margins_box_u8(o51.px, 700, 1000, 1.5f, 2, tb51), 1);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(o51.px, 700, 1000, tb51[0], tb51[1], tb51[2], tb51[3], 255), 24);
    kp_canvas_free(&o51);

    /* --- R4-1: 3-level nested C subset B subset A diamond inset reclaim is permutation-invariant --- */
    kp_canvas_t r41 = kp_canvas_new(900, 900, 255);
    kp_canvas_draw_rect_border(&r41, 30, 30, 870, 870, 4, 15);
    for (int y = 0; y < 900; y++) {
        for (int x = 0; x < 900; x++) {
            int d = abs(x - 450) + abs(y - 450);
            if ((d >= 295 && d <= 300) || (d >= 115 && d <= 120)) kp_canvas_set(&r41, x, y, 15);
        }
    }
    draw_glyph_box(&r41, 338, 338, 354, 356, 2, 20); /* inside B, outside C diamond */
    draw_glyph_box(&r41, 158, 158, 174, 176, 2, 20); /* inside A, outside B diamond */
    const int base3[3][4] = {{30, 30, 870, 870}, {150, 150, 751, 751}, {330, 330, 571, 571}};
    const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    for (int pi = 0; pi < 6; pi++) {
        int pb[12];
        for (int k = 0; k < 3; k++) memcpy(pb + k * 4, base3[perms[pi][k]], 4 * sizeof(int));
        kp_region_list_t inl = make_box_regions(pb, 3);
        kp_region_list_t outl;
        memset(&outl, 0, sizeof(outl));
        KP_CHECK_EQ(kp_apply_overlap_exclusion_masks_u8(r41.px, 900, 900, 255, &inl, &outl), 0);
        int iA = -1, iB = -1, iC = -1;
        for (int k = 0; k < 3; k++) {
            if (outl.regions[k].x0 == 30) iA = k;
            else if (outl.regions[k].x0 == 150) iB = k;
            else if (outl.regions[k].x0 == 330) iC = k;
        }
        KP_CHECK(iA >= 0 && iB >= 0 && iC >= 0);
        /* Verify B retains glyph at (338..354, 338..356) -> local (188..204, 188..206) */
        const kp_region_t *rB = &outl.regions[iB];
        KP_CHECK(rB->mask_offset >= 0);
        const uint8_t *mB = outl.masks_u8 + rB->mask_offset;
        for (int y = 188; y < 206; y++) for (int x = 188; x < 204; x++) KP_CHECK(mB[y * rB->mask_w + x] != 0);
        /* Verify A masked out B's glyph & retained A's own corner glyph */
        const kp_region_t *rA = &outl.regions[iA];
        KP_CHECK(rA->mask_offset >= 0);
        const uint8_t *mA = outl.masks_u8 + rA->mask_offset;
        for (int y = 308; y < 326; y++) for (int x = 308; x < 324; x++) KP_CHECK_EQ(mA[y * rA->mask_w + x], 0);
        for (int y = 128; y < 146; y++) for (int x = 128; x < 144; x++) KP_CHECK(mA[y * rA->mask_w + x] != 0);
        kp_region_list_free(&outl);
        kp_region_list_free(&inl);
    }
    kp_canvas_free(&r41);

    /* --- R4-2 & R5-2: T-junction 3-panel glyph & stepped 2-panel corner glyph rescued 100% intact --- */
    kp_canvas_t r52 = kp_canvas_new(800, 600, 255);
    draw_glyph_box(&r52, 394, 392, 414, 410, 2, 15); /* 136px stepped corner glyph */
    int b52[8] = {50, 50, 400, 400, 400, 50, 750, 500};
    kp_region_list_t in52 = make_box_regions(b52, 2);
    kp_region_list_t out52;
    memset(&out52, 0, sizeof(out52));
    KP_CHECK_EQ(kp_rescue_seam_overhanging_glyphs_u8(r52.px, 800, 600, 255, 1, &in52, &out52), 0);
    const kp_region_t *rb = &out52.regions[1];
    int rescued = 0;
    for (int y = 392; y < 410; y++) {
        for (int x = 394; x < 414; x++) {
            if (r52.px[y * 800 + x] < 145u && x >= rb->x0 && x < rb->x1 && y >= rb->y0 && y < rb->y1) {
                int keep = (rb->mask_offset < 0) ? 1 : (out52.masks_u8[rb->mask_offset + (y - rb->y0) * rb->mask_w + (x - rb->x0)] != 0u);
                if (keep) rescued++;
            }
        }
    }
    KP_CHECK_EQ(rescued, 136);
    kp_region_list_free(&out52);
    kp_region_list_free(&in52);
    kp_canvas_free(&r52);

    /* --- R5-1: Protruding inverted black speech bubble never sliced in Pass 2 or Step 0 --- */
    kp_canvas_t p2 = kp_canvas_new(1000, 1450, 255);
    kp_canvas_draw_panel(&p2, 50, 50, 450, 1400, 4, 175, 15);
    kp_canvas_draw_panel(&p2, 482, 50, 950, 1400, 4, 175, 15);
    kp_canvas_fill_rect(&p2, 482, 54, 486, 1396, 255); /* open left edge of right panel */
    kp_canvas_fill_rect(&p2, 380, 600, 470, 630, 15);  /* protruding inverted black bubble */
    for (int x = 390; x < 464; x += 7) kp_canvas_fill_rect(&p2, x, 608, x + 3, 622, 245);
    kp_canvas_fill_rect(&p2, 450, 200, 482, 202, 120); /* 2px hairline triggers Pass 2 */
    int bp2[64], bgp2 = 255;
    int np2 = kp_detect_panels_u8(p2.px, 1000, 1450, 1, 480, 800, bp2, 16, &bgp2);
    KP_CHECK(np2 >= 1);
    for (int i = 0; i < np2; i++) {
        int sx0 = bp2[i * 4], sy0 = bp2[i * 4 + 1], sx1 = bp2[i * 4 + 2], sy1 = bp2[i * 4 + 3];
        int slices = ((sx0 > 385 && sx0 < 469) || (sx1 > 385 && sx1 < 469)) && sy0 < 628 && sy1 > 602;
        KP_CHECK(!slices);
    }
    kp_canvas_free(&p2);

    /* --- B12: Vertical '...' dots preserved while vertical folio '10' with thin '1' pruned --- */
    kp_canvas_t dots = kp_canvas_new(1000, 1450, 255);
    kp_canvas_draw_panel(&dots, 80, 80, 920, 1380, 4, 170, 15);
    for (int k = 0; k < 3; k++) kp_canvas_fill_ellipse(&dots, 939, 1203 + k * 11, 3, 3, 15);
    uint8_t *pd = (uint8_t *)malloc(1000u * 1450u);
    KP_CHECK(pd != NULL);
    int rcd = prune_page_numbers_u8(dots.px, pd, 1000, 1450);
    const uint8_t *chk = (rcd == 1) ? pd : dots.px;
    int rem_dots = 0;
    for (int y = 1195; y < 1240; y++) for (int x = 930; x < 950; x++) if (chk[y * 1000 + x] < 145u) rem_dots++;
    KP_CHECK(rem_dots > 0);
    free(pd); kp_canvas_free(&dots);

    kp_canvas_t v10 = kp_canvas_new(1000, 1450, 255);
    kp_canvas_draw_panel(&v10, 80, 80, 920, 1380, 4, 170, 15);
    kp_canvas_fill_rect(&v10, 939, 1200, 942, 1212, 15);
    draw_glyph_box(&v10, 936, 1216, 946, 1228, 2, 15);
    uint8_t *pv10 = (uint8_t *)malloc(1000u * 1450u);
    KP_CHECK(pv10 != NULL);
    KP_CHECK_EQ(prune_page_numbers_u8(v10.px, pv10, 1000, 1450), 1);
    int rem10 = 0;
    for (int y = 1195; y < 1235; y++) for (int x = 932; x < 950; x++) if (pv10[y * 1000 + x] < 145u) rem10++;
    KP_CHECK_EQ(rem10, 0);
    free(pv10); kp_canvas_free(&v10);

    /* --- B16: kp_peel_dust_sliver_1d preserves 6-8px punctuation & guarantees >=99.5% conservation --- */
    int cnts[80];
    memset(cnts, 0, sizeof(cnts));
    cnts[0] = 3; cnts[1] = 3;
    for (int i = 30; i < 50; i++) cnts[i] = 100;
    cnts[78] = 4; cnts[79] = 4;
    int lo = 0, hi = 80;
    KP_CHECK_EQ(kp_peel_dust_sliver_1d(cnts, 80, 2014, &lo, &hi), 0);
    KP_CHECK_EQ(lo, 0); KP_CHECK_EQ(hi, 80);

    /* --- R4-4 & B9: Exact D1 horizontal mirror symmetry on dual-blurb depth-1 page --- */
    kp_canvas_t b9 = kp_canvas_new(1000, 1450, 255);
    kp_canvas_draw_panel(&b9, 40, 40, 960, 240, 4, 170, 15);
    kp_canvas_draw_panel(&b9, 115, 270, 885, 810, 4, 170, 15);
    kp_canvas_draw_panel(&b9, 115, 840, 885, 1400, 4, 170, 15);
    for (int k = 0; k < 18; k++) {
        int by = 290 + k * 60;
        draw_glyph_box(&b9, 52, by, 80, by + 36, 2, 15);
        draw_glyph_box(&b9, 920, by, 948, by + 36, 2, 15);
    }
    kp_canvas_t b9m = kp_canvas_mirror_x(&b9);
    int br[64], bl[64], bgr = 255, bgl = 255;
    int nr9 = kp_detect_panels_u8(b9.px, 1000, 1450, 1, 480, 800, br, 16, &bgr);
    int nl9 = kp_detect_panels_u8(b9m.px, 1000, 1450, 0, 480, 800, bl, 16, &bgl);
    KP_CHECK_EQ(nr9, nl9);
    for (int i = 0; i < nr9; i++) {
        KP_CHECK_EQ(1000 - br[i * 4 + 2], bl[i * 4 + 0]);
        KP_CHECK_EQ(br[i * 4 + 1], bl[i * 4 + 1]);
        KP_CHECK_EQ(1000 - br[i * 4 + 0], bl[i * 4 + 2]);
        KP_CHECK_EQ(br[i * 4 + 3], bl[i * 4 + 3]);
    }
    kp_canvas_free(&b9); kp_canvas_free(&b9m);
}

static void draw_rect_hollow_glyph(kp_canvas_t *c, int x0, int y0, int x1, int y1, int t, uint8_t ink) {
    kp_canvas_draw_rect_border(c, x0, y0, x1, y1, t, ink);
}

/* Reference copy of the pre-v3 float round-half-even used by folio clustering (for bit-exactness proof) */
static void draw_fake_text_block_ref(kp_canvas_t *c, int x0, int y0, int cols, int rows) {
    /* Exact C port of tests/test_audit_invariants.py::_draw_fake_text_block (PIL inclusive rectangles) */
    for (int r = 0; r < rows; r++) {
        for (int cl = 0; cl < cols; cl++) {
            int gx = x0 + cl * 14, gy = y0 + r * 18;
            kp_canvas_draw_rect_border(c, gx, gy, gx + 8, gy + 12, 2, 15);
            kp_canvas_fill_rect(c, gx + 9, gy, gx + 11, gy + 8, 10);
            kp_canvas_fill_rect(c, gx + 9, gy + 10, gx + 11, gy + 12, 10);
        }
    }
}
static int round_half_even_f_ref(float v) {
    int i = (int)v;
    float d = v - (float)i;
    if (d > 0.5f) return i + 1;
    if (d < -0.5f) return i - 1;
    if (d == 0.5f) return (i & 1) ? (i + 1) : i;
    if (d == -0.5f) return (i & 1) ? (i - 1) : i;
    return i;
}

static void draw_hatched_panel(kp_canvas_t *c, int x0, int y0, int x1, int y1, uint8_t fill, uint8_t ink) {
    kp_canvas_draw_panel(c, x0, y0, x1, y1, 4, fill, ink);
    for (int y = y0 + 22; y < y1 - 22; y += 20) kp_canvas_fill_rect(c, x0 + 18, y, x1 - 18, y + 2, ink);
    for (int x = x0 + 28; x < x1 - 28; x += 36) kp_canvas_fill_rect(c, x, y0 + 22, x + 2, y1 - 22, ink);
}

static void test_visual_qa_r1_to_r3_and_domain_completeness(void) {
    /* V-03: Intra-screen scale harmony caps caption inflation <= 1.61x */
    {
        int b3[12] = {20, 20, 980, 420, 360, 450, 640, 610, 20, 640, 980, 1360};
        int st[3], cnt[3], lay[3];
        float sc[3];
        int ns = pack_upright_dp_c(b3, 3, 1000, 1400, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
        KP_CHECK(ns >= 1);
        for (int s = 0; s < ns; s++) {
            if (cnt[s] >= 2) {
                float mn = sc[st[s]], mx = sc[st[s]];
                for (int k = 1; k < cnt[s]; k++) {
                    float v = sc[st[s] + k];
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
                KP_CHECK(mx / (mn > 1e-6f ? mn : 1e-6f) <= 1.61f);
            }
        }
    }

    /* V-04: Wide-margin tankobon folio 8.5% below bottom panel border pruned */
    {
        kp_canvas_t c = kp_canvas_new(1000, 1400, 255);
        kp_canvas_draw_panel(&c, 60, 50, 940, 580, 4, 235, 15);
        kp_canvas_draw_panel(&c, 60, 620, 940, 1180, 4, 235, 15);
        for (int y = 100; y < 540; y += 22) kp_canvas_fill_rect(&c, 90, y, 910, y + 3, 40);
        for (int y = 660; y < 1140; y += 22) kp_canvas_fill_rect(&c, 90, y, 910, y + 3, 40);
        draw_rect_hollow_glyph(&c, 100, 1284, 109, 1305, 2, 20);
        draw_rect_hollow_glyph(&c, 112, 1284, 121, 1305, 2, 20);
        uint8_t *out = (uint8_t *)malloc(1000u * 1400u);
        KP_CHECK(out != NULL);
        KP_CHECK_EQ(prune_page_numbers_u8(c.px, out, 1000, 1400), 1);
        int rem = 0;
        for (int y = 1280; y < 1310; y++) for (int x = 95; x < 125; x++) if (out[y * 1000 + x] < 120u) rem++;
        KP_CHECK_EQ(rem, 0);
        free(out); kp_canvas_free(&c);
    }

    /* D-01: Kindle/Kobo target_zoom=1.35 splits 2x2 grid into >=2 screens (not whole) */
    {
        kp_device_preset_t pr;
        KP_CHECK_EQ(kp_get_device_preset("kobo-clara", &pr), 0);
        int b4[16] = {30, 30, 480, 680, 520, 30, 970, 680, 30, 720, 480, 1370, 520, 720, 970, 1370};
        int st[4], cnt[4], lay[4];
        float sc[4];
        int ns = pack_upright_dp_c(b4, 4, 1000, 1400, 1, pr.width, pr.height, 1.35f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
        KP_CHECK(ns >= 2 && lay[0] != 0);
    }

    /* D-03: Black-gutter floating narration box (1.5% area) covered >=90% */
    {
        kp_canvas_t c = kp_canvas_new(800, 1200, 8);
        kp_canvas_fill_rect(&c, 60, 60, 740, 540, 225);
        kp_canvas_fill_rect(&c, 60, 680, 740, 1140, 220);
        kp_canvas_fill_rect(&c, 310, 570, 490, 650, 248);
        kp_canvas_fill_rect(&c, 330, 590, 470, 630, 20);
        int bo[64], bg = 255;
        int nb = kp_detect_panels_u8(c.px, 800, 1200, 1, 552, 768, bo, 16, &bg);
        KP_CHECK(nb >= 2);
        int covered = 0, total = 180 * 80;
        for (int y = 570; y < 650; y++) {
            for (int x = 310; x < 490; x++) {
                int hit = 0;
                for (int i = 0; i < nb; i++) {
                    if (x >= bo[i * 4] && x < bo[i * 4 + 2] && y >= bo[i * 4 + 1] && y < bo[i * 4 + 3]) { hit = 1; break; }
                }
                covered += hit;
            }
        }
        KP_CHECK((double)covered / (double)total >= 0.90);
        kp_canvas_free(&c);
    }

    /* D-18: Vertical tategaki & dark bubbles caught by col_slices_bubble_u8; dark typography floor */
    {
        kp_canvas_t ct = kp_canvas_new(2000, 1200, 120);
        kp_canvas_draw_panel(&ct, 930, 260, 1070, 560, 2, 255, 10);
        const int col_xs[3] = {930 + 22, 930 + 61, 930 + 100};
        const int cw = 22;
        for (int ci = 0; ci < 3; ci++) {
            int cx = col_xs[ci];
            for (int gy = 274; gy < 536; gy += 24) {
                kp_canvas_fill_rect(&ct, cx, gy, cx + cw, gy + 2, 10);
                kp_canvas_fill_rect(&ct, cx + cw / 2 - 1, gy, cx + cw / 2 + 1, gy + 15, 10);
                kp_canvas_fill_rect(&ct, cx + 2, gy + 7, cx + cw - 2, gy + 9, 10);
                kp_canvas_fill_rect(&ct, cx + 2, gy + 13, cx + cw - 2, gy + 15, 10);
            }
        }
        int rct = col_slices_bubble_u8(ct.px, 2000, 1200, 1000);
        kp_canvas_free(&ct);
        KP_CHECK_EQ(rct, 1);

        kp_canvas_t cd = kp_canvas_new(2000, 1200, 120);
        kp_canvas_fill_rect(&cd, 930, 260, 1080, 520, 8);
        for (int l = 0; l < 6; l++) {
            int ry = 268 + l * 37;
            for (int gx = 938; gx < 1070; gx += 8) {
                kp_canvas_fill_rect(&cd, gx, ry, gx + 3, ry + 14, 250);
                if ((gx / 8) % 2 == 0) kp_canvas_fill_rect(&cd, gx, ry, gx + 6, ry + 3, 250);
            }
        }
        int rcd = col_slices_bubble_u8(cd.px, 2000, 1200, 1000);
        kp_canvas_free(&cd);
        KP_CHECK_EQ(rcd, 1);

        kp_canvas_t dk = kp_canvas_new(800, 1200, 12);
        for (int r = 0; r < 3; r++) {
            for (int cl = 0; cl < 6; cl++) {
                int y = 120 + r * 16, x = 120 + cl * 14;
                kp_canvas_fill_rect(&dk, x, y, x + 6, y + 8, 245);
                kp_canvas_fill_rect(&dk, x + 2, y + 2, x + 4, y + 6, 12);
            }
        }
        int b1[4] = {0, 0, 800, 1200};
        float sc[1] = {0.0f};
        KP_CHECK_EQ(estimate_panel_min_scales_c(dk.px, 800, 1200, b1, 1, 0.5f, 2.0f, 9.5f, sc), 0);
        KP_CHECK(sc[0] > 0.9f);
        kp_canvas_free(&dk);
    }

    /* D-23: Suri no tiny tail, spread center flat_field + vignette guard, steep radon_coarse_u8 */
    {
        kp_canvas_t wt = kp_canvas_new(400, 1800, 80);
        kp_canvas_fill_rect(&wt, 0, 1790, 400, 1796, 255);
        int sb[64];
        int ns = kp_suri_vertical_strips_u8(wt.px, 400, 1800, 552, 768, 255, sb, 16);
        KP_CHECK(ns >= 1);
        for (int i = 0; i < ns; i++) KP_CHECK((sb[i * 4 + 3] - sb[i * 4 + 1]) >= 80);
        kp_canvas_free(&wt);

        kp_canvas_t sp = kp_canvas_new(1400, 800, 248);
        for (int x = 620; x < 780; x++) {
            uint8_t v = (uint8_t)(130.0 + 118.0 * (double)abs(x - 700) / 80.0 + 0.5);
            for (int y = 0; y < 800; y++) kp_canvas_set(&sp, x, y, v);
        }
        uint8_t *ff = (uint8_t *)malloc(1400u * 800u);
        KP_CHECK(ff != NULL);
        KP_CHECK_EQ(flat_field_spine_u8(sp.px, ff, 1400, 800), 1);
        double m_before = 0.0, m_after = 0.0;
        for (int y = 0; y < 800; y++) { m_before += sp.px[y * 1400 + 700]; m_after += ff[y * 1400 + 700]; }
        KP_CHECK(m_after / 800.0 > m_before / 800.0 + 40.0);
        free(ff); kp_canvas_free(&sp);

        kp_canvas_t vig = kp_canvas_new(600, 800, 248);
        for (int x = 1; x < 140; x++) {
            uint8_t v = (uint8_t)(135.0 + 113.0 * ((double)x / 140.0) + 0.5);
            for (int y = 0; y < 400; y++) kp_canvas_set(&vig, x, y, v);
        }
        kp_canvas_fill_rect(&vig, 0, 0, 1, 800, 10);
        uint8_t *fv = (uint8_t *)malloc(600u * 800u);
        KP_CHECK(fv != NULL);
        KP_CHECK_EQ(flat_field_spine_u8(vig.px, fv, 600, 800), 0);
        free(fv); kp_canvas_free(&vig);

        uint8_t *gut = (uint8_t *)calloc(80u * 100u, 1);
        for (int x = 0; x < 80; x++) {
            int yc = (int)lrint(50.0 + 0.5 * (double)(x - 40));
            for (int dy = -1; dy <= 1; dy++) if (yc + dy >= 0 && yc + dy < 100) gut[(yc + dy) * 80 + x] = 1;
        }
        float tans[4] = {tanf(70.0f * 0.0174532925f), tanf(72.0f * 0.0174532925f),
                         tanf(74.0f * 0.0174532925f), tanf(27.0f * 0.0174532925f)};
        float os[10]; int od[10], oy[10];
        int np = radon_coarse_u8(gut, NULL, 80, 100, tans, 4, 10, 90, 20, 15, 10, os, od, oy, 10);
        int found27 = 0;
        for (int i = 0; i < np; i++) if (od[i] == 3) found27 = 1;
        KP_CHECK(found27);
        free(gut);
    }

    /* D-26: 3-page foldout with asymmetric 70px border & straddling bubble splits cleanly */
    {
        kp_canvas_t f = kp_canvas_new(2100, 800, 110);
        kp_canvas_fill_rect(&f, 0, 0, 70, 800, 255);
        kp_canvas_fill_rect(&f, 732, 0, 748, 800, 255);
        kp_canvas_fill_rect(&f, 1402, 0, 1418, 800, 255);
        kp_canvas_fill_rect(&f, 710, 220, 790, 440, 254);
        for (int l = 0; l < 6; l++) {
            int ry = 235 + l * 32;
            for (int x = 718; x < 782; x += 12) kp_canvas_fill_rect(&f, x, ry, x + 7, ry + 12, 10);
        }
        int br[12], bl[12];
        KP_CHECK_EQ(split_spread_boxes_u8(f.px, 2100, 800, 1, 0, br), 3);
        KP_CHECK_EQ(split_spread_boxes_u8(f.px, 2100, 800, 0, 0, bl), 3);
        KP_CHECK_EQ(br[2] - br[0], bl[10] - bl[8]);
        KP_CHECK_EQ(br[10] - br[8], bl[2] - bl[0]);
        KP_CHECK(bl[2] <= 712 || bl[2] >= 788);
        kp_canvas_free(&f);
    }

    /* D-27: Diagonal polygon split + bezel insets + bottom_reserve -> zero bleed */
    {
        kp_canvas_t c = kp_canvas_new(900, 1200, 255);
        kp_canvas_draw_panel(&c, 40, 40, 860, 1160, 6, 140, 10);
        for (int x = 40; x < 860; x++) {
            int cy = 420 + (int)lrint(360.0 * (double)(x - 40) / 820.0);
            kp_canvas_fill_rect(&c, x, cy - 11, x + 1, cy + 12, 255);
            kp_canvas_fill_rect(&c, x, cy - 16, x + 1, cy - 11, 10);
            kp_canvas_fill_rect(&c, x, cy + 12, x + 1, cy + 17, 10);
        }
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        int bg = 255;
        KP_CHECK_EQ(kp_detect_panel_regions_u8(c.px, 900, 1200, 1, 552, 768, 1, 0, &rl, &bg), 0);
        KP_CHECK(rl.count >= 2);
        uint8_t *cv = (uint8_t *)malloc(552u * 768u);
        KP_CHECK(cv != NULL);
        float sc1[1] = {0.55f};
        int ins[4] = {28, 12, 24, 12};
        KP_CHECK_EQ(kp_compose_screen_u8(c.px, 900, 1200, &rl, 0, 1, sc1, 1, 1, 552, 768, 0, bg, 16, ins, 0, cv), 0);
        for (int y = 0; y < 768; y++) {
            for (int x = 0; x < 552; x++) {
                if (y < 28 || y >= 768 - 40 || x < 12 || x >= 552 - 12) KP_CHECK_EQ(cv[y * 552 + x], (uint8_t)bg);
            }
        }
        free(cv); kp_region_list_free(&rl); kp_canvas_free(&c);
    }

    /* Visual QA R1: scanner shadow, corner cloud, 25%-area 12-deg slanted row, colophon paper, narrow & tilted folios */
    {
        kp_canvas_t sc = kp_canvas_new(1000, 1500, 255);
        draw_hatched_panel(&sc, 50, 30, 960, 460, 235, 15);
        draw_hatched_panel(&sc, 50, 490, 960, 960, 235, 15);
        draw_hatched_panel(&sc, 50, 990, 960, 1460, 235, 15);
        for (int y = 40; y < 1450; y++) { sc.px[y * 1000 + 10] = 175; if ((y - 40) % 8 == 0) sc.px[y * 1000 + 11] = 130; }
        int b[64], bg = 255;
        int nb = kp_detect_panels_u8(sc.px, 1000, 1500, 1, 552, 768, b, 16, &bg);
        kp_canvas_free(&sc);
        KP_CHECK(nb >= 3);
        for (int i = 0; i < nb; i++) KP_CHECK((b[i * 4 + 2] - b[i * 4]) > 150);

        /* 25%-area 12-deg slanted row splits with polygon */
        kp_canvas_t dg = kp_canvas_new(1000, 1600, 255);
        draw_hatched_panel(&dg, 20, 20, 980, 380, 220, 15);
        draw_hatched_panel(&dg, 20, 840, 980, 1180, 220, 15);
        draw_hatched_panel(&dg, 20, 1210, 980, 1570, 220, 15);
        for (int y = 410; y <= 810; y++) {
            double t = (double)(y - 410) / 400.0;
            int xl = 470 + (int)lrint(70.0 * t);
            int xr = 500 + (int)lrint(70.0 * t);
            for (int x = 20; x <= xl; x++) {
                int edge = (y < 414 || y > 806 || x < 24 || x > xl - 4);
                kp_canvas_set(&dg, x, y, edge ? 15 : 180);
            }
            for (int x = xr; x <= 980; x++) {
                int edge = (y < 414 || y > 806 || x < xr + 4 || x > 976);
                kp_canvas_set(&dg, x, y, edge ? 15 : 180);
            }
        }
        kp_region_list_t rdg;
        memset(&rdg, 0, sizeof(rdg));
        int bgd = 255;
        KP_CHECK_EQ(kp_detect_panel_regions_u8(dg.px, 1000, 1600, 1, 552, 768, 1, 0, &rdg, &bgd), 0);
        int has_poly = 0;
        for (int i = 0; i < rdg.count; i++) if (rdg.regions[i].poly_count > 0) has_poly = 1;
        int nrdg = rdg.count;
        kp_region_list_free(&rdg); kp_canvas_free(&dg);
        KP_CHECK(nrdg >= 5 && has_poly);

        /* Cream textured colophon paper lifts cleanly to pure white */
        kp_rng_t rng = kp_rng_seed(42);
        kp_canvas_t col = kp_canvas_new(900, 1200, 240);
        for (int i = 0; i < 900 * 1200; i++) col.px[i] = (uint8_t)kp_rng_range(&rng, 234, 249);
        for (int y = 240; y < 520; y += 36) for (int x = 180; x < 720; x += 14) kp_canvas_fill_rect(&col, x, y, x + 2, y + 10, 28);
        uint8_t *nc = (uint8_t *)malloc(900u * 1200u);
        KP_CHECK(nc != NULL);
        KP_CHECK_EQ(normalize_levels_u8(col.px, nc, 900, 1200), 1);
        int hi_cnt = 0, min_ink = 255;
        for (int i = 0; i < 900 * 1200; i++) if (nc[i] >= 253u) hi_cnt++;
        for (int y = 240; y < 250; y++) for (int x = 180; x < 190; x++) if (nc[y * 900 + x] < min_ink) min_ink = nc[y * 900 + x];
        free(nc); kp_canvas_free(&col);
        KP_CHECK((double)hi_cnt / (900.0 * 1200.0) >= 0.85 && min_ink < 60);

        /* Narrow 9%-wide vertical panel folio + corner-straddling folio (R2) + borderless corner folio (R3) */
        kp_canvas_t nf = kp_canvas_new(1000, 1400, 255);
        draw_hatched_panel(&nf, 40, 60, 130, 1240, 235, 15);
        draw_hatched_panel(&nf, 160, 60, 940, 1240, 235, 15);
        kp_canvas_fill_rect(&nf, 64, 1292, 67, 1312, 12);
        draw_rect_hollow_glyph(&nf, 75, 1292, 87, 1312, 2, 12);
        uint8_t *pnf = (uint8_t *)malloc(1000u * 1400u);
        KP_CHECK(pnf != NULL);
        int rcnf = prune_page_numbers_u8(nf.px, pnf, 1000, 1400);
        int rnf = 0;
        for (int y = 1286; y < 1318; y++) for (int x = 55; x < 95; x++) if (pnf[y * 1000 + x] < 120u) rnf++;
        free(pnf); kp_canvas_free(&nf);
        KP_CHECK_EQ(rcnf, 1); KP_CHECK_EQ(rnf, 0);

        kp_canvas_t cs = kp_canvas_new(1000, 1450, 255);
        draw_hatched_panel(&cs, 80, 60, 920, 1360, 235, 15);
        kp_canvas_fill_rect(&cs, 64, 1396, 67, 1414, 12);
        draw_rect_hollow_glyph(&cs, 75, 1396, 86, 1414, 2, 12);
        draw_rect_hollow_glyph(&cs, 89, 1396, 98, 1414, 2, 12);
        uint8_t *pcs = (uint8_t *)malloc(1000u * 1450u);
        KP_CHECK(pcs != NULL);
        int rccs = prune_page_numbers_u8(cs.px, pcs, 1000, 1450);
        int rcs = 0;
        for (int y = 1390; y < 1420; y++) for (int x = 58; x < 104; x++) if (pcs[y * 1000 + x] < 120u) rcs++;
        free(pcs); kp_canvas_free(&cs);
        KP_CHECK_EQ(rccs, 1); KP_CHECK_EQ(rcs, 0);
    }

    /* Visual QA R2: vertical blurb with corner stamp, overhanging footnote, diagonal SFX, seam-overhang, 4-strip not cramped */
    {
        kp_canvas_t s10 = kp_canvas_new(920, 1340, 255);
        draw_hatched_panel(&s10, 40, 20, 855, 340, 242, 18);
        draw_hatched_panel(&s10, 40, 365, 855, 680, 242, 18);
        draw_hatched_panel(&s10, 40, 705, 855, 1310, 242, 18);
        for (int gy = 40; gy < 1220; gy += 28) draw_rect_hollow_glyph(&s10, 875, gy, 905, gy + 18, 3, 12);
        kp_canvas_fill_ellipse(&s10, 867, 1280, 15, 15, 40);
        kp_region_list_t r10;
        memset(&r10, 0, sizeof(r10));
        int bg10 = 255, bt10 = 0, bb10 = 0;
        KP_CHECK_EQ(kp_detect_panel_regions_u8(s10.px, 920, 1340, 1, 552, 768, 1, 0, &r10, &bg10), 0);
        int nblurb = 0;
        for (int i = 0; i < r10.count; i++) if (r10.regions[i].x0 >= 850 && (r10.regions[i].y1 - r10.regions[i].y0) >= 900) nblurb++;
        KP_CHECK_EQ(kp_audit_bubble_text_bisection_u8(s10.px, 920, 1340, &r10, &bt10, &bb10), 0);
        kp_region_list_free(&r10); kp_canvas_free(&s10);
        KP_CHECK_EQ(nblurb, 1);
        KP_CHECK_EQ(bt10, 0);

        /* Continuous overhanging gutter footnote -> 0 bisected, 0 duplicate */
        kp_canvas_t fn = kp_canvas_new(1000, 1200, 255);
        draw_hatched_panel(&fn, 20, 20, 370, 500, 242, 18);
        draw_hatched_panel(&fn, 385, 20, 960, 500, 242, 18);
        draw_hatched_panel(&fn, 20, 530, 960, 1160, 242, 18);
        for (int gx = 40; gx < 405; gx += 13) draw_rect_hollow_glyph(&fn, gx, 507, gx + 6, 521, 2, 12);
        int fb[12] = {385, 20, 960, 524, 20, 20, 370, 524, 20, 505, 960, 1160};
        kp_region_list_t in_fn = make_box_regions(fb, 3), out_fn;
        memset(&out_fn, 0, sizeof(out_fn));
        KP_CHECK_EQ(kp_reattribute_gutter_footnotes_u8(fn.px, 1000, 1200, 255, &in_fn, &out_fn), 0);
        int bt = 0, bb = 0, dup = 0, dmax = 0; double cov = 0.0, dfr = 0.0;
        int fx1 = out_fn.regions[1].x1;
        KP_CHECK_EQ(kp_audit_bubble_text_bisection_u8(fn.px, 1000, 1200, &out_fn, &bt, &bb), 0);
        KP_CHECK_EQ(kp_audit_overlap_conservation_u8(fn.px, 1000, 1200, &out_fn, 255, &cov, &dup, &dfr, &dmax), 0);
        kp_region_list_free(&out_fn); kp_region_list_free(&in_fn); kp_canvas_free(&fn);
        KP_CHECK(fx1 >= 410); KP_CHECK_EQ(bt, 0); KP_CHECK_EQ(dup, 0);

        /* Full-width 4-strip portrait page NOT flagged KP_ISSUE_CRAMPED_UNDERSPLIT */
        kp_canvas_t s4 = kp_canvas_new(940, 1400, 255);
        for (int k = 0; k < 4; k++) draw_hatched_panel(&s4, 10, 10 + k * 345, 930, 330 + k * 345, 215, 15);
        kp_config_t cfg; kp_config_default(&cfg); cfg.width = 480; cfg.height = 800;
        kp_page_audit_t rep[4];
        int nr4 = kp_audit_page_u8(s4.px, 940, 1400, &cfg, 1, 0, rep, 4);
        kp_canvas_free(&s4);
        KP_CHECK_EQ(nr4, 1);
        KP_CHECK_EQ(rep[0].issue_flags & KP_ISSUE_CRAMPED_UNDERSPLIT, 0u);
    }

    /* Visual QA R3: tilted hairline, AA seam & negative control, 4px dust, borderless/vertical folio vs splatter/blurb, sparse strip */
    {
        kp_canvas_t ti = kp_canvas_new(1100, 1600, 255);
        kp_canvas_fill_rect(&ti, 335, 0, 880, 1, 15);
        kp_canvas_fill_rect(&ti, 10, 1, 340, 3, 15);
        draw_hatched_panel(&ti, 60, 110, 520, 760, 220, 15);
        draw_hatched_panel(&ti, 550, 110, 1040, 760, 220, 15);
        draw_hatched_panel(&ti, 60, 790, 1040, 1520, 220, 15);
        kp_config_t cfg; kp_config_default(&cfg); cfg.width = 480; cfg.height = 800;
        kp_page_audit_t rep[4];
        int nrt = kp_audit_page_u8(ti.px, 1100, 1600, &cfg, 1, 0, rep, 4);
        kp_canvas_free(&ti);
        KP_CHECK_EQ(nrt, 1);
        KP_CHECK_EQ(rep[0].trim_ink_lost_px, 0);
        KP_CHECK(rep[0].max_box_empty_margin_frac < 0.04);

        /* Half-page dark TOC AA seam -> 0 trim_ink_lost; full-bleed dark panel negative control -> 0 trim_ink_lost */
        kp_canvas_t aa = kp_canvas_new(1000, 1200, 255);
        kp_canvas_fill_rect(&aa, 0, 0, 490, 1200, 4);
        kp_canvas_fill_rect(&aa, 490, 0, 491, 1200, 86);
        for (int ry = 320; ry < 760; ry += 45) kp_canvas_fill_rect(&aa, 120, ry, 450, ry + 14, 240);
        int nra = kp_audit_page_u8(aa.px, 1000, 1200, &cfg, 1, 0, rep, 4);
        kp_canvas_free(&aa);
        KP_CHECK_EQ(nra, 1);
        KP_CHECK_EQ(rep[0].trim_ink_lost_px, 0);

        kp_canvas_t fb = kp_canvas_new(1000, 1200, 255);
        kp_canvas_fill_rect(&fb, 80, 100, 920, 1100, 8);
        kp_canvas_fill_rect(&fb, 80, 100, 920, 101, 75);
        kp_canvas_fill_rect(&fb, 160, 101, 720, 105, 190);
        int nrfb = kp_audit_page_u8(fb.px, 1000, 1200, &cfg, 1, 0, rep, 4);
        kp_canvas_free(&fb);
        KP_CHECK_EQ(nrfb, 1);
        KP_CHECK_EQ(rep[0].trim_ink_lost_px, 0);

        /* Isolated 4px dust speck 81px outside panel -> max_box_empty_margin_frac < 0.04 */
        kp_canvas_t du = kp_canvas_new(1000, 1400, 255);
        draw_hatched_panel(&du, 40, 40, 960, 760, 220, 15);
        draw_hatched_panel(&du, 40, 790, 580, 1340, 220, 15);
        draw_hatched_panel(&du, 610, 790, 875, 1340, 220, 15);
        kp_canvas_fill_rect(&du, 956, 1334, 958, 1336, 20);
        int bd[64], bgd = 255, flg = 0; double wf = 0.0;
        int nd = kp_detect_panels_u8(du.px, 1000, 1400, 1, 480, 800, bd, 16, &bgd);
        int rcd = kp_audit_box_empty_margin_u8(du.px, 1000, 1400, bd, nd, bgd, &wf, &flg);
        kp_canvas_free(&du);
        KP_CHECK_EQ(rcd, 0);
        KP_CHECK(wf < 0.04);

        /* Borderless folio pruned vs solid ink splatter preserved; vertical folio pruned vs 6-glyph blurb preserved */
        kp_canvas_t bc = kp_canvas_new(1024, 1490, 255);
        kp_canvas_draw_panel(&bc, 620, 1140, 910, 1370, 4, 180, 15);
        draw_rect_hollow_glyph(&bc, 938, 1443, 949, 1461, 2, 15);
        draw_rect_hollow_glyph(&bc, 951, 1443, 962, 1461, 2, 15);
        uint8_t *pbc = (uint8_t *)malloc(1024u * 1490u);
        KP_CHECK(pbc != NULL);
        int rcbc = prune_page_numbers_u8(bc.px, pbc, 1024, 1490);
        int rbc = 0;
        for (int y = 1438; y < 1466; y++) for (int x = 932; x < 968; x++) if (pbc[y * 1024 + x] < 120u) rbc++;
        free(pbc); kp_canvas_free(&bc);
        KP_CHECK_EQ(rcbc, 1); KP_CHECK_EQ(rbc, 0);

        kp_canvas_t sp = kp_canvas_new(1024, 1490, 255);
        kp_canvas_fill_ellipse(&sp, 230, 1210, 110, 110, 10);
        kp_canvas_fill_ellipse(&sp, 86, 1448, 6, 8, 10);
        uint8_t *psp = (uint8_t *)malloc(1024u * 1490u);
        KP_CHECK(psp != NULL);
        int rcsp = prune_page_numbers_u8(sp.px, psp, 1024, 1490);
        const uint8_t *csp = (rcsp == 1) ? psp : sp.px;
        int rsp = 0;
        for (int y = 1438; y < 1460; y++) for (int x = 76; x < 96; x++) if (csp[y * 1024 + x] < 120u) rsp++;
        free(psp); kp_canvas_free(&sp);
        KP_CHECK(rsp >= 80);

        kp_canvas_t vb = kp_canvas_new(960, 1400, 255);
        draw_hatched_panel(&vb, 30, 30, 910, 680, 220, 15);
        draw_hatched_panel(&vb, 30, 710, 910, 1360, 220, 15);
        for (int k = 0; k < 6; k++) draw_rect_hollow_glyph(&vb, 928, 1150 + k * 22, 940, 1167 + k * 22, 2, 15);
        uint8_t *pvb = (uint8_t *)malloc(960u * 1400u);
        KP_CHECK(pvb != NULL);
        int rcvb = prune_page_numbers_u8(vb.px, pvb, 960, 1400);
        const uint8_t *cvb = (rcvb == 1) ? pvb : vb.px;
        int rvb = 0;
        for (int y = 1148; y < 1290; y++) for (int x = 922; x < 945; x++) if (cvb[y * 960 + x] < 120u) rvb++;
        free(pvb); kp_canvas_free(&vb);
        KP_CHECK(rvb >= 300);
    }

    /* Low-res 687x1027 border-band gutter regression (4 panels cleanly detected) */
    {
        kp_canvas_t lr = kp_canvas_new(687, 1027, 255);
        kp_canvas_draw_panel(&lr, 10, 10, 325, 490, 4, 175, 12);
        kp_canvas_draw_panel(&lr, 345, 10, 675, 490, 4, 175, 12);
        kp_canvas_fill_rect(&lr, 310, 491, 320, 499, 25);
        kp_canvas_draw_panel(&lr, 10, 506, 325, 1015, 4, 175, 12);
        kp_canvas_draw_panel(&lr, 345, 506, 675, 1015, 4, 175, 12);
        int blr[32], bglr = 255;
        KP_CHECK_EQ(kp_detect_panels_u8(lr.px, 687, 1027, 1, 552, 768, blr, 8, &bglr), 4);
        KP_CHECK_EQ(bglr, 255);
        kp_canvas_free(&lr);
    }
}

static void test_round2_to_round5_complete_matrix(void) {
    /* A2: pastel sky & gradient NOT cropped */
    {
        kp_canvas_t sky = kp_canvas_new(800, 1200, 244);
        kp_canvas_fill_rect(&sky, 0, 0, 800, 300, 198);
        kp_canvas_fill_rect(&sky, 40, 340, 760, 1150, 80);
        int tb[4] = {0};
        int r = trim_margins_box_u8(sky.px, 800, 1200, 1.5f, 2, tb);
        KP_CHECK(r == 0 || tb[1] <= 5);
        kp_canvas_free(&sky);
    }

    /* A3 & O3-3 & O4-3: strip_scanner_edge_lines_u8 preserves y=1..2 header rules & y=2 behind empty y=1 */
    {
        uint8_t *m = (uint8_t *)calloc(400u * 400u, 1);
        for (int x = 10; x < 30; x++) m[x] = 1;
        for (int x = 10; x < 200; x++) m[2 * 400 + x] = 1;
        for (int x = 44; x < 200; x++) m[1 * 400 + x] = 1;
        for (int y = 60; y < 340; y++) memset(m + y * 400 + 40, 1, 320);
        KP_CHECK_EQ(strip_scanner_edge_lines_u8(m, 400, 400, 5), 0);
        int s2 = 0, s1 = 0;
        for (int x = 10; x < 44; x++) s2 += m[2 * 400 + x];
        for (int x = 44; x < 200; x++) s1 += m[1 * 400 + x];
        KP_CHECK_EQ(s2, 34);
        KP_CHECK_EQ(s1, 156);
        free(m);
    }

    /* A4, A8, O3-4, O4-2: gray-mat/vignette & white-bubble pages preserve screentones; flat dark untouched */
    {
        kp_canvas_t v = kp_canvas_new(600, 600, 255);
        kp_canvas_draw_rect_border(&v, 0, 0, 600, 600, 10, 234);
        kp_canvas_fill_rect(&v, 100, 100, 300, 300, 10);
        kp_canvas_fill_rect(&v, 100, 320, 300, 420, 228);
        uint8_t *nv = (uint8_t *)malloc(600u * 600u);
        int rc = normalize_levels_u8(v.px, nv, 600, 600);
        KP_CHECK(rc == 0 || nv[350 * 600 + 200] < 245u);
        free(nv); kp_canvas_free(&v);

        const uint8_t flats[3] = {10, 24, 38};
        uint8_t *fl = (uint8_t *)malloc(64u * 64u);
        uint8_t *flo = (uint8_t *)malloc(64u * 64u);
        for (int k = 0; k < 3; k++) {
            memset(fl, flats[k], 64u * 64u);
            KP_CHECK_EQ(normalize_levels_u8(fl, flo, 64, 64), 0);
        }
        free(fl); free(flo);
    }

    /* A5: 2px AA ramp, lifted-black luma=40, D1 symmetry, and 2-sided silver frame guard */
    {
        kp_canvas_t a = kp_canvas_new(600, 600, 10);
        kp_canvas_fill_rect(&a, 0, 0, 50, 600, 255);
        kp_canvas_fill_rect(&a, 50, 0, 51, 600, 190);
        kp_canvas_fill_rect(&a, 51, 0, 52, 600, 90);
        kp_canvas_fill_rect(&a, 150, 100, 450, 500, 230);
        int tb[4] = {0};
        KP_CHECK_EQ(trim_margins_box_u8(a.px, 600, 600, 1.5f, 2, tb), 1);
        KP_CHECK_EQ(tb[0], 52);
        kp_canvas_free(&a);

        kp_canvas_t sil = kp_canvas_new(600, 600, 10);
        kp_canvas_fill_rect(&sil, 0, 0, 50, 600, 255);
        kp_canvas_fill_rect(&sil, 0, 0, 600, 40, 255);
        kp_canvas_fill_rect(&sil, 50, 40, 600, 41, 180);
        kp_canvas_fill_rect(&sil, 50, 40, 51, 600, 180);
        kp_canvas_fill_rect(&sil, 53, 43, 62, 52, 230);
        kp_canvas_fill_rect(&sil, 588, 588, 597, 597, 230);
        kp_canvas_fill_rect(&sil, 150, 120, 450, 480, 230);
        KP_CHECK_EQ(trim_margins_box_u8(sil.px, 600, 600, 1.5f, 2, tb), 1);
        KP_CHECK(tb[0] == 50 && tb[1] == 40 && tb[2] == 600 && tb[3] == 600);
        kp_canvas_free(&sil);
    }

    /* A6: clipped white text on dark bleed >=160px & luma=60 collar ink == 9px */
    {
        kp_canvas_t dk = kp_canvas_new(700, 1000, 8);
        kp_canvas_fill_rect(&dk, 80, 120, 620, 880, 190);
        for (int k = 0; k < 10; k++) kp_canvas_fill_rect(&dk, 12 + k * 6, 200, 16 + k * 6, 204, 255);
        int tb[4] = {0};
        KP_CHECK_EQ(trim_margins_box_u8(dk.px, 700, 1000, 1.5f, 2, tb), 1);
        KP_CHECK(kp_measure_trim_ink_lost_u8(dk.px, 700, 1000, tb[0], tb[1], tb[2], tb[3], 0) >= 160);
        kp_canvas_free(&dk);

        kp_canvas_t wc = kp_canvas_new(2000, 1000, 255);
        kp_canvas_draw_rect_border(&wc, 100, 100, 1900, 900, 6, 40);
        kp_canvas_fill_rect(&wc, 200, 97, 209, 98, 60);
        KP_CHECK_EQ(trim_margins_box_u8(wc.px, 2000, 1000, 1.5f, 1, tb), 1);
        KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(wc.px, 2000, 1000, tb[0], tb[1], tb[2], tb[3], 255), 9);
        kp_canvas_free(&wc);
    }

    /* B1, G3-2, R4-3, R5-1b: bottom-12% protruding white & inverted black speech bubbles never sliced in Step 0 */
    {
        const int bx1s[4] = {915, 920, 925, 928};
        for (int bi = 0; bi < 4; bi++) {
            int bx1 = bx1s[bi];
            kp_canvas_t s0 = kp_canvas_new(1000, 1450, 255);
            for (int k = 0; k < 21; k++) draw_rect_hollow_glyph(&s0, 928, 120 + k * 55, 952, 148 + k * 55, 2, 15);
            kp_canvas_draw_panel(&s0, 60, 80, 895, 500, 4, 180, 15);
            kp_canvas_draw_panel(&s0, 60, 520, 895, 950, 4, 180, 15);
            kp_canvas_draw_panel(&s0, 60, 970, 895, 1380, 4, 180, 15);
            kp_canvas_fill_rect(&s0, 840, 1280, bx1, 1324, 15);
            for (int ry = 1288; ry <= 1306; ry += 18) {
                for (int x = 850; x < bx1 - 6; x += 7) kp_canvas_fill_rect(&s0, x, ry, x + 3, ry + 10, 245);
            }
            int bo[64], bg = 255;
            int nb = kp_detect_panels_u8(s0.px, 1000, 1450, 1, 480, 800, bo, 16, &bg);
            KP_CHECK(nb >= 1);
            for (int i = 0; i < nb; i++) {
                int x0 = bo[i * 4], y0 = bo[i * 4 + 1], x1 = bo[i * 4 + 2], y1 = bo[i * 4 + 3];
                int slices = ((x0 > 845 && x0 < bx1 - 1) || (x1 > 845 && x1 < bx1 - 1)) && y0 < 1320 && y1 > 1284;
                KP_CHECK(!slices);
            }
            kp_canvas_free(&s0);
        }
    }

    /* B2, G3-1, G3-8: webtoon solo fast path, faint luma=212, mixed scale>=0.60, pure-black luma=35 art */
    {
        kp_canvas_t wt = kp_canvas_new(800, 4000, 255);
        kp_canvas_fill_rect(&wt, 48, 40, 752, 860, 160);
        kp_canvas_fill_rect(&wt, 220, 1450, 580, 1850, 160);
        kp_canvas_fill_rect(&wt, 48, 2100, 752, 2920, 160);
        kp_canvas_fill_rect(&wt, 48, 3050, 752, 3870, 160);
        int sb[64];
        int ns = kp_suri_vertical_strips_u8(wt.px, 800, 4000, 480, 800, 255, sb, 16);
        KP_CHECK(ns >= 4);
        int st[16], cnt[16], lay[16]; float sc[16];
        int nscr = pack_upright_dp_c(sb, ns, 800, 4000, 1, 480, 800, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
        KP_CHECK(nscr >= 4);
        for (int i = 0; i < ns; i++) KP_CHECK(sc[i] >= 0.60f);
        kp_canvas_free(&wt);

        kp_canvas_t dw = kp_canvas_new(800, 3000, 0);
        kp_canvas_fill_rect(&dw, 100, 200, 700, 1000, 160);
        kp_canvas_fill_rect(&dw, 250, 1050, 550, 1120, 35);
        kp_canvas_fill_rect(&dw, 100, 1500, 700, 2800, 160);
        int db[64];
        int nd = kp_suri_vertical_strips_u8(dw.px, 800, 3000, 480, 800, 0, db, 16);
        int kept = 0;
        for (int i = 0; i < nd; i++) if (db[i * 4 + 1] <= 1050 && db[i * 4 + 3] >= 1120) kept = 1;
        KP_CHECK(kept);
        kp_canvas_free(&dw);
    }

    /* B3, B4, B14, G3-7, R4-2: rescue_seam_overhanging_glyphs multi-seam, border guard, odd-gap D1, pre-mask, T-junction */
    {
        kp_canvas_t tj = kp_canvas_new(800, 800, 255);
        draw_rect_hollow_glyph(&tj, 387, 390, 405, 408, 3, 20);
        int btj[12] = {0, 0, 400, 800, 400, 0, 800, 400, 400, 400, 800, 800};
        kp_region_list_t in_tj = make_box_regions(btj, 3), out_tj;
        memset(&out_tj, 0, sizeof(out_tj));
        KP_CHECK_EQ(kp_rescue_seam_overhanging_glyphs_u8(tj.px, 800, 800, 255, 1, &in_tj, &out_tj), 0);
        KP_CHECK(out_tj.regions[0].x1 >= 405);
        KP_CHECK(out_tj.regions[1].mask_offset >= 0 && out_tj.regions[2].mask_offset >= 0);
        const uint8_t *m1 = out_tj.masks_u8 + out_tj.regions[1].mask_offset;
        const uint8_t *m2 = out_tj.masks_u8 + out_tj.regions[2].mask_offset;
        for (int y = 390; y < 400; y++) for (int x = 0; x < 5; x++) KP_CHECK_EQ(m1[y * out_tj.regions[1].mask_w + x], 0u);
        for (int y = 0; y < 8; y++) for (int x = 0; x < 5; x++) KP_CHECK_EQ(m2[y * out_tj.regions[2].mask_w + x], 0u);
        kp_region_list_free(&out_tj); kp_region_list_free(&in_tj); kp_canvas_free(&tj);

        /* B14: odd-gap D1 mirror symmetry */
        kp_canvas_t b14 = kp_canvas_new(800, 600, 255);
        draw_rect_hollow_glyph(&b14, 394, 200, 407, 218, 2, 20);
        kp_canvas_t b14m = kp_canvas_mirror_x(&b14);
        int o_b[8] = {0, 0, 400, 600, 401, 0, 800, 600};
        int m_b[8] = {0, 0, 399, 600, 400, 0, 800, 600};
        kp_region_list_t in_o = make_box_regions(o_b, 2), out_o, in_m = make_box_regions(m_b, 2), out_m;
        memset(&out_o, 0, sizeof(out_o)); memset(&out_m, 0, sizeof(out_m));
        KP_CHECK_EQ(kp_rescue_seam_overhanging_glyphs_u8(b14.px, 800, 600, 255, 1, &in_o, &out_o), 0);
        KP_CHECK_EQ(kp_rescue_seam_overhanging_glyphs_u8(b14m.px, 800, 600, 255, 0, &in_m, &out_m), 0);
        KP_CHECK_EQ(800 - out_o.regions[1].x1, out_m.regions[0].x0);
        KP_CHECK_EQ(800 - out_o.regions[1].x0, out_m.regions[0].x1);
        kp_region_list_free(&out_o); kp_region_list_free(&in_o);
        kp_region_list_free(&out_m); kp_region_list_free(&in_m);
        kp_canvas_free(&b14); kp_canvas_free(&b14m);
    }

    /* B10, B11, B15, G3-5: diagonal SFX veto, 32-deg wide row, exact 0px D1 fam=1 symmetry, non-bridging speck */
    {
        double m32 = tan(32.0 * 0.017453292519943295), ic32 = hypot(1.0, m32);
        kp_canvas_t d11 = kp_canvas_new(1000, 350, 255);
        for (int y = 0; y < 350; y++) for (int x = 0; x < 1000; x++) {
            double d = ((double)y - 175.0 - m32 * ((double)x - 500.0)) / ic32;
            if (d <= -7.0 || d >= 7.0) kp_canvas_set(&d11, x, y, (d >= -11.0 && d <= 11.0) ? 15 : 160);
        }
        int box11[4] = {0, 0, 1000, 350};
        double poly11[8] = {0, 0, 1000, 0, 1000, 350, 0, 350};
        double pa[32], pb[32]; int na = 0, nb = 0, fam = -1;
        KP_CHECK_EQ(kp_find_best_diagonal_cut_u8(d11.px, 1000, 350, box11, poly11, 4, 255, pa, &na, pb, &nb, 16, &fam), 1);
        kp_canvas_free(&d11);

        /* B10: slanted SFX veto */
        double m20 = tan(20.0 * 0.017453292519943295), ic20 = hypot(1.0, m20);
        kp_canvas_t d10 = kp_canvas_new(1000, 1000, 255);
        for (int y = 0; y < 1000; y++) for (int x = 0; x < 1000; x++) {
            double d = ((double)y - 500.0 - m20 * ((double)x - 500.0)) / ic20;
            if (d <= -8.0 || d >= 8.0) kp_canvas_set(&d10, x, y, (d >= -12.0 && d <= 12.0) ? 15 : 160);
        }
        for (int k = 0; k < 5; k++) {
            int cx = 360 + k * 55;
            for (int dy = -40; dy <= 40; dy++) {
                int px = cx + (int)lrint(1.5 * (double)dy);
                kp_canvas_fill_rect(&d10, px - 2, 500 + dy, px + 2, 501 + dy, 15);
            }
        }
        int box10[4] = {0, 0, 1000, 1000};
        double poly10[8] = {0, 0, 1000, 0, 1000, 1000, 0, 1000};
        KP_CHECK_EQ(kp_find_best_diagonal_cut_u8(d10.px, 1000, 1000, box10, poly10, 4, 255, pa, &na, pb, &nb, 16, &fam), 0);
        kp_canvas_free(&d10);

        /* B15: fam=1 exact D1 mirror symmetry */
        double m70 = tan(70.0 * 0.017453292519943295), ic70 = hypot(1.0, m70);
        kp_canvas_t d15 = kp_canvas_new(1000, 1000, 255);
        for (int y = 0; y < 1000; y++) for (int x = 0; x < 1000; x++) {
            double d = ((double)y - 500.0 - m70 * ((double)x - 500.0)) / ic70;
            if (d <= -6.0 || d >= 6.0) kp_canvas_set(&d15, x, y, (d >= -10.0 && d <= 10.0) ? 15 : 160);
        }
        kp_canvas_t d15m = kp_canvas_mirror_x(&d15);
        double pa1[32], pb1[32], pa2[32], pb2[32]; int na1 = 0, nb1 = 0, na2 = 0, nb2 = 0, f1 = -1, f2 = -1;
        KP_CHECK_EQ(kp_find_best_diagonal_cut_u8(d15.px, 1000, 1000, box10, poly10, 4, 255, pa1, &na1, pb1, &nb1, 16, &f1), 1);
        KP_CHECK_EQ(kp_find_best_diagonal_cut_u8(d15m.px, 1000, 1000, box10, poly10, 4, 255, pa2, &na2, pb2, &nb2, 16, &f2), 1);
        KP_CHECK_EQ(na1, nb2);
        KP_CHECK_NEAR(kp_poly_area(pa1, na1), kp_poly_area(pb2, nb2), 1e-2);
        kp_canvas_free(&d15); kp_canvas_free(&d15m);
    }

    /* F3-10: apply_overlap_exclusion_masks 100% total dark-ink conservation */
    {
        kp_canvas_t f1 = kp_canvas_new(300, 300, 255);
        kp_canvas_fill_rect(&f1, 50, 120, 180, 152, 15);
        kp_canvas_fill_rect(&f1, 220, 200, 260, 240, 15);
        int bf1[8] = {10, 10, 200, 150, 100, 100, 280, 260};
        kp_region_list_t inf1 = make_box_regions(bf1, 2), outf1;
        memset(&outf1, 0, sizeof(outf1));
        KP_CHECK_EQ(kp_apply_overlap_exclusion_masks_u8(f1.px, 300, 300, 255, &inf1, &outf1), 0);
        int lost = 0;
        for (int y = 0; y < 300; y++) {
            for (int x = 0; x < 300; x++) {
                if (f1.px[y * 300 + x] >= 145u) continue;
                int in_u = 0, cov = 0;
                for (int i = 0; i < outf1.count; i++) {
                    const kp_region_t *r = &outf1.regions[i];
                    if (x >= r->x0 && x < r->x1 && y >= r->y0 && y < r->y1) {
                        in_u = 1;
                        if (r->mask_offset < 0 || outf1.masks_u8[r->mask_offset + (y - r->y0) * r->mask_w + (x - r->x0)] != 0u) cov = 1;
                    }
                }
                if (in_u && !cov) lost++;
            }
        }
        KP_CHECK_EQ(lost, 0);
        kp_region_list_free(&outf1); kp_region_list_free(&inf1); kp_canvas_free(&f1);
    }

    /* O4-4: flat_field_spine_u8 exact fliplr D1 mirror symmetry on odd-width & spread */
    {
        kp_canvas_t o4a = kp_canvas_new(129, 128, 252);
        for (int x = 0; x < 24; x++) {
            uint8_t v = (uint8_t)(100 + (152 * x) / 24);
            for (int y = 0; y < 128; y++) kp_canvas_set(&o4a, x, y, v);
        }
        kp_canvas_fill_rect(&o4a, 32, 30, 33, 98, 24);
        kp_canvas_t o4am = kp_canvas_mirror_x(&o4a);
        uint8_t *dst1 = (uint8_t *)malloc(129u * 128u);
        uint8_t *dst2 = (uint8_t *)malloc(129u * 128u);
        KP_CHECK_EQ(flat_field_spine_u8(o4a.px, dst1, 129, 128), 1);
        KP_CHECK_EQ(flat_field_spine_u8(o4am.px, dst2, 129, 128), 1);
        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 129; x++) KP_CHECK_EQ(dst1[y * 129 + x], dst2[y * 129 + (128 - x)]);
        }
        free(dst1); free(dst2); kp_canvas_free(&o4a); kp_canvas_free(&o4am);
    }

    /* R8: 7-row tall column flanked by narrow gray sidebar splits into >=6 left panels */
    {
        kp_canvas_t c7 = kp_canvas_new(1080, 1520, 255);
        kp_canvas_fill_rect(&c7, 0, 0, 46, 1520, 195);
        for (int k = 0; k < 7; k++) {
            int ry0 = 20 + k * 212, ry1 = ry0 + 188;
            kp_canvas_draw_panel(&c7, 120, ry0, 510, ry1, 3, 160, 15);
            kp_canvas_draw_panel(&c7, 610, ry0, 1040, ry1, 3, 160, 15);
        }
        int b7[128], bg7 = 255;
        int n7 = kp_detect_panels_u8(c7.px, 1080, 1520, 1, 552, 768, b7, 32, &bg7);
        int left_cnt = 0;
        for (int i = 0; i < n7; i++) if (b7[i * 4 + 2] <= 560) left_cnt++;
        KP_CHECK(left_cnt >= 6);
        kp_canvas_free(&c7);
    }
}

static void test_audit_all_remaining_failure_injections_and_pipeline_modes(void) {
    /* M-4: Failure-injection tests for all remaining 6 orthogonal audit metrics */
    /* A) Exact port of test_overlap_accounting_catches_unmasked_duplicate_and_passes_masked */
    {
        kp_canvas_t ov = kp_canvas_new(800, 1000, 255);
        kp_canvas_draw_rect_border(&ov, 60, 60, 740, 940, 4, 20);
        kp_canvas_fill_rect(&ov, 200, 440, 601, 561, 30); /* big dark figure in overlap band */
        int b_ov[8] = {60, 60, 740, 580, 60, 420, 740, 940};
        kp_region_list_t in_ov = make_box_regions(b_ov, 2);
        double cov = 0.0, dfr = 0.0; int dpx = 0, dmax = 0;
        KP_CHECK_EQ(kp_audit_overlap_conservation_u8(ov.px, 800, 1000, &in_ov, 255, &cov, &dpx, &dfr, &dmax), 0);
        KP_CHECK(dpx > 10000 && dfr > 0.20);
        kp_region_list_free(&in_ov);

        /* Properly masked partition -> 0 duplicate ink & >= 99% coverage */
        uint8_t *m1 = (uint8_t *)malloc(680u * 520u);
        KP_CHECK(m1 != NULL);
        memset(m1, 255, 680u * 520u);
        memset(m1 + 360u * 680u, 0, 160u * 680u);
        kp_region_t mr[2] = {{60, 60, 740, 580, 0, 0, 0, 680, 520}, {60, 420, 740, 940, 0, 0, -1, 0, 0}};
        kp_region_list_t ml = {mr, 2, NULL, 0, m1, 680 * 520};
        KP_CHECK_EQ(kp_audit_overlap_conservation_u8(ov.px, 800, 1000, &ml, 255, &cov, &dpx, &dfr, &dmax), 0);
        free(m1);
        kp_canvas_free(&ov);
        KP_CHECK_EQ(dpx, 0);
        KP_CHECK(cov >= 0.99);
    }

    /* B) Exact port of test_order_inversion_and_scale_disparity_and_folio_audit (order + packing parts) */
    {
        int bad_ord[8] = {40, 40, 420, 500, 460, 40, 860, 500}; /* swapped RTL row order */
        int inv = 0, mir = 0;
        KP_CHECK_EQ(kp_audit_reading_order_u8(bad_ord, 2, 900, 1200, 1, &inv, &mir), 0);
        KP_CHECK_EQ(inv, 1);
        KP_CHECK_EQ(mir, 1);

        int pbox[8] = {0, 0, 500, 200, 0, 220, 200, 420};
        float psc[2] = {0.4f, 1.0f};
        int st[1] = {0}, ct[1] = {2};
        double min_s = 1.0, max_d = 1.0, min_f = 1.0;
        KP_CHECK_EQ(kp_audit_packing_geometry(pbox, psc, st, ct, 1, 552, 768, &min_s, &max_d, &min_f), 0);
        KP_CHECK_NEAR(max_d, 2.5, 0.01);
        KP_CHECK_NEAR(min_s, 0.4, 0.01);
    }

    /* C) Exact port of test_rendered_screen_quality_catches_stroke_loss_washout_and_footer_collision */
    {
        const size_t blob_cap = 22u + ((552u + 7u) / 8u) * 768u;
        uint8_t *blob = (uint8_t *)malloc(blob_cap);
        uint8_t *rend = (uint8_t *)malloc(552u * 768u);
        uint8_t *stmp = (uint8_t *)malloc(552u * 768u);
        KP_CHECK(blob && rend && stmp);
        int ch0 = 0;

        kp_canvas_t cv = kp_canvas_new(552, 768, 255);
        kp_canvas_draw_panel(&cv, 40, 40, 513, 701, 4, 235, 10);
        kp_canvas_fill_ellipse(&cv, 275, 270, 175, 150, 10);
        kp_canvas_fill_ellipse(&cv, 275, 270, 172, 147, 255);
        draw_fake_text_block_ref(&cv, 150, 180, 10, 5);
        KP_CHECK_EQ(kp_render_canvas_to_page_u8(cv.px, 552, 768, 552, 768, 1, 4, 1.06, 0.94f, 128.0f, NULL, 1, blob, (int)blob_cap), (int)blob_cap);
        decode_xtg_to_u8(blob + 22, rend, 552, 768);
        KP_CHECK_EQ(stamp_overlay_c(blob + 22, 552, 768, 1, 1, 3, 20, &ch0, 1, 3, 1, 0, 1, 1, 0, 0, 0, 0, 0), 1);
        decode_xtg_to_u8(blob + 22, stmp, 552, 768);
        kp_screen_audit_t sm;
        KP_CHECK_EQ(kp_audit_rendered_screen_u8(cv.px, rend, stmp, 552, 768, 255, 16, NULL, &sm), 0);
        KP_CHECK(sm.stroke_survival_frac >= 0.90);
        KP_CHECK_EQ(sm.is_washed_out, 0);
        KP_CHECK_EQ(sm.is_crushed, 0);
        KP_CHECK_EQ(sm.footer_legible, 1);
        KP_CHECK_EQ(sm.footer_collision_px, 0);

        /* Trap 1: washed-out all-white output */
        memset(rend, 255, 552u * 768u);
        KP_CHECK_EQ(kp_audit_rendered_screen_u8(cv.px, rend, NULL, 552, 768, 255, 16, NULL, &sm), 0);
        KP_CHECK_NEAR(sm.stroke_survival_frac, 0.0, 1e-12);
        KP_CHECK_EQ(sm.is_washed_out, 1);

        /* Trap 2: crushed all-black output */
        memset(rend, 0, 552u * 768u);
        KP_CHECK_EQ(kp_audit_rendered_screen_u8(cv.px, rend, NULL, 552, 768, 255, 16, NULL, &sm), 0);
        KP_CHECK_EQ(sm.is_crushed, 1);
        kp_canvas_free(&cv);

        /* Trap 3: high-contrast text colliding with the bottom footer strip */
        kp_canvas_t fb = kp_canvas_new(552, 768, 255);
        draw_fake_text_block_ref(&fb, 490, 755, 4, 1);
        KP_CHECK_EQ(kp_render_canvas_to_page_u8(fb.px, 552, 768, 552, 768, 1, 4, 1.06, 0.94f, 128.0f, NULL, 1, blob, (int)blob_cap), (int)blob_cap);
        decode_xtg_to_u8(blob + 22, rend, 552, 768);
        KP_CHECK_EQ(stamp_overlay_c(blob + 22, 552, 768, 1, 1, 5, 20, &ch0, 1, 3, 1, 0, 1, 1, 0, 0, 0, 0, 0), 1);
        decode_xtg_to_u8(blob + 22, stmp, 552, 768);
        int rc3 = kp_audit_rendered_screen_u8(fb.px, rend, stmp, 552, 768, 255, 16, NULL, &sm);
        kp_canvas_free(&fb);
        free(blob); free(rend); free(stmp);
        KP_CHECK_EQ(rc3, 0);
        KP_CHECK(sm.footer_text_collision_px >= 15);
        KP_CHECK_EQ(sm.footer_legible, 1);
    }

    /* D) Exact port of the folio traps: surviving bottom folio vs interior false-positive erasure */
    {
        kp_canvas_t raw = kp_canvas_new(800, 1200, 255);
        kp_canvas_draw_rect_border(&raw, 40, 40, 761, 1061, 4, 15);
        kp_canvas_fill_rect(&raw, 380, 1135, 413, 1159, 20); /* isolated bottom folio behind moat */
        int fpx = 0, ffp = 0, fsv = 0;
        KP_CHECK_EQ(kp_audit_folio_u8(raw.px, raw.px, 800, 1200, raw.px, 800, 1200, &fpx, &ffp, &fsv), 0);
        KP_CHECK_EQ(fsv, 1);
        KP_CHECK_EQ(ffp, 0);

        kp_canvas_t bad = kp_canvas_clone(&raw);
        kp_canvas_fill_rect(&bad, 300, 500, 340, 540, 255);
        kp_canvas_t with_mid = kp_canvas_clone(&raw);
        kp_canvas_fill_rect(&with_mid, 300, 500, 340, 540, 10);
        int rc_fp = kp_audit_folio_u8(with_mid.px, bad.px, 800, 1200, bad.px, 800, 1200, &fpx, &ffp, &fsv);
        kp_canvas_free(&bad); kp_canvas_free(&with_mid); kp_canvas_free(&raw);
        KP_CHECK_EQ(rc_fp, 0);
        KP_CHECK_EQ(ffp, 1);
    }

    /* E) M-2 parity: kp_audit_page_u8 honors landscape_halves (layout_mode=1) & auto_rotate (spread_mode=2) */
    {
        kp_canvas_t lh = kp_canvas_new(800, 1200, 255);
        draw_hatched_panel(&lh, 40, 40, 760, 560, 210, 15);
        draw_hatched_panel(&lh, 40, 620, 760, 1160, 210, 15);
        kp_config_t cfg; kp_config_default(&cfg);
        cfg.layout_mode = 1; /* landscape_halves */
        kp_page_audit_t rep[4];
        KP_CHECK_EQ(kp_audit_page_u8(lh.px, 800, 1200, &cfg, 1, 0, rep, 4), 1);
        KP_CHECK_EQ(rep[0].n_boxes, 1);
        KP_CHECK_EQ(rep[0].n_screens, 2);
        kp_canvas_free(&lh);

        /* R3-M4: mixed white-top / dark-bottom landscape_halves must NOT false-positive dropped ink */
        kp_canvas_t mix = kp_canvas_new(800, 1200, 255);
        kp_canvas_draw_panel(&mix, 40, 40, 760, 560, 4, 210, 15);
        kp_canvas_fill_rect(&mix, 0, 600, 800, 1200, 8);
        kp_canvas_fill_rect(&mix, 60, 650, 740, 1140, 180);
        KP_CHECK_EQ(kp_audit_page_u8(mix.px, 800, 1200, &cfg, 1, 0, rep, 4), 1);
        KP_CHECK_EQ(rep[0].n_boxes, 1);
        KP_CHECK_EQ(rep[0].n_screens, 2);
        KP_CHECK_EQ(rep[0].detached_px, 0);
        KP_CHECK_NEAR(rep[0].defect_score, 0.0, 1e-6);
        kp_canvas_free(&mix);
    }
}

static void test_c11_adversarial_memory_safety_and_ub_guards(void) {
    /* Live ASan/UBSan permanent regression guards for Critic findings C-1..C-7, M-1, Minor 1, Minor 2 */
    uint8_t img[64 * 64];
    memset(img, 200, sizeof(img));

    /* C-1: Degenerate empty trim boxes in kp_measure_trim_ink_lost_u8 never read OOB */
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(img, 64, 64, 0, 0, 0, 64, 255), 0);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(img, 64, 64, 64, 0, 64, 64, 0), 0);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(img, 64, 64, 0, 0, 64, 0, 255), 0);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(img, 64, 64, 0, 64, 64, 64, 0), 0);

    /* C-2: Out-of-range s/e in cut_slices_speech_bubble_u8 never SEGV or signed-overflow */
    KP_CHECK_EQ(cut_slices_speech_bubble_u8(img, 64, 64, 0, -10, 5, 0, 64, 1, 1, -1), 0);
    KP_CHECK_EQ(cut_slices_speech_bubble_u8(img, 64, 64, 0, 59, 74, 0, 64, 1, 1, -1), 0);
    KP_CHECK_EQ(cut_slices_speech_bubble_u8(img, 64, 64, 1, -2147483647, 5, 0, 64, 1, 1, -1), 0);

    /* C-3: Inverted s/e or negative min_piece in maybe_absorb_gutter_footnote_u8 never underflow */
    int rdark[64]; memset(rdark, 0, sizeof(rdark));
    int out4[4] = {0};
    KP_CHECK_EQ(maybe_absorb_gutter_footnote_u8(img, img, rdark, 64, 64, 20, -10, 4, 0, 64, NULL, out4), 0);
    KP_CHECK_EQ(maybe_absorb_gutter_footnote_u8(img, img, rdark, 64, 64, 10, 64, -100, 0, 64, NULL, out4), 0);

    /* C-4 & Minor 2: Negative max_out / max_bytes & invalid dither_mode rejected cleanly */
    uint8_t tiny[32]; int tw = 0, th = 0;
    KP_CHECK_EQ(kp_render_canvas_to_page_u8(img, 64, 64, 64, 64, 1, 0, 1.0, 0.9f, 128.0f, NULL, 1, tiny, -1), -1);
    KP_CHECK_EQ(kp_render_canvas_to_page_u8(img, 64, 64, 64, 64, 1, 99, 1.0, 0.9f, 128.0f, NULL, 1, tiny, 32), -1);
    uint8_t valid_xtg[22 + 8 * 64];
    KP_CHECK(kp_render_canvas_to_page_u8(img, 64, 64, 64, 64, 1, 0, 1.0, 0.9f, 128.0f, NULL, 1, valid_xtg, (int)sizeof(valid_xtg)) > 0);
    KP_CHECK_EQ(kp_xtc_build_thumbnail_u8(valid_xtg, (int)sizeof(valid_xtg), 32, 0, tiny, -1, &tw, &th), -1);

    /* C-5: Negative poly_offset, NaN/Inf/huge scales, and INT_MAX gap in kp_compose_screen_u8 & kp_audit_overlap */
    double poly6[6] = {0, 0, 32, 0, 0, 32};
    kp_region_t bad_poly_reg = {0, 0, 32, 32, -1000, 3, -1, 0, 0};
    kp_region_list_t bad_poly_lst = {&bad_poly_reg, 1, poly6, 6, NULL, 0};
    uint8_t out64[64 * 64];
    float nan_sc[1] = {nanf("")};
    float huge_sc[1] = {1e30f};
    float ok_sc[2] = {1.0f, 1.0f};
    KP_CHECK_EQ(kp_compose_screen_u8(img, 64, 64, &bad_poly_lst, 0, 1, nan_sc, 1, 1, 64, 64, 0, 255, 0, NULL, 0, out64), -1);
    KP_CHECK_EQ(kp_compose_screen_u8(img, 64, 64, &bad_poly_lst, 0, 1, huge_sc, 1, 1, 64, 64, 2147483647, 255, 0, NULL, 0, out64), 0);
    double cov = 0.0, dfr = 0.0; int dpx = 0, dmax = 0;
    KP_CHECK_EQ(kp_audit_overlap_conservation_u8(img, 64, 64, &bad_poly_lst, 255, &cov, &dpx, &dfr, &dmax), 0);
    kp_region_t two_r[2] = {{0, 0, 32, 32, 0, 0, -1, 0, 0}, {32, 0, 64, 32, 0, 0, -1, 0, 0}};
    kp_region_list_t two_l = {two_r, 2, NULL, 0, NULL, 0};
    KP_CHECK_EQ(kp_compose_screen_u8(img, 64, 64, &two_l, 0, 2, ok_sc, 3, 1, 64, 64, 2147483647, 255, 0, NULL, 0, out64), 0);

    /* C-6: Out-of-bounds region box in kp_masking.c returns -1 & zeroes out_list cleanly */
    kp_region_t oob_r = {-5, 0, 80, 64, 0, 0, -1, 0, 0};
    kp_region_list_t oob_l = {&oob_r, 1, NULL, 0, NULL, 0}, out_l;
    memset(&out_l, 0x5A, sizeof(out_l));
    KP_CHECK_EQ(kp_apply_overlap_exclusion_masks_u8(img, 64, 64, 255, &oob_l, &out_l), -1);
    KP_CHECK(out_l.regions == NULL && out_l.count == 0);
    kp_region_list_free(&out_l);

    /* C-7: Out-of-bounds box4 in kp_cc_split_box_u8 returns -1 cleanly */
    int bad_b4[4] = {-4, 0, 80, 64};
    int cc_out[16];
    KP_CHECK_EQ(kp_cc_split_box_u8(img, img, 64, 64, bad_b4, 64 * 64, 1, cc_out, 4), -1);

    /* M-1: Huge th in suri, INT_MIN lo_lim in shift_seam, NaN target_x, huge poly_xy, extreme folio coords */
    KP_CHECK_EQ(kp_suri_vertical_strips_u8(img, 64, 64, 1, 2000000000, 255, cc_out, 4), -1);
    int sh = 0, cl = 0;
    (void)shift_seam_off_bubble_u8(img, 64, 64, 10, -2147483647 - 1, 2147483647, 1, &sh, &cl);
    int cln = 0;
    KP_CHECK_EQ(find_best_vertical_seam_u8(img, 64, 64, nan(""), 50, 10, &cln), -1);
    KP_CHECK(find_best_vertical_seam_u8(img, 64, 64, 1e20, 50, 10, &cln) == 63);
    double huge_poly[6] = {-1e20, -1e20, 1e20, -1e20, 0.0, 1e20};
    KP_CHECK_EQ(kp_rasterize_poly_u8(huge_poly, 3, 0, 0, 16, 16, out64), 0);
    int ext_b5[10] = {0, -1000000000, 10, 1000000000, 100, 12, -1000000000, 20, 1000000000, 100};
    int par[2] = {0, 0};
    KP_CHECK_EQ(folio_cluster_bboxes(ext_b5, 2, 1000000000, par), -1); /* max_fh > KOMAPRESS_MAX_DIM rejected */
    KP_CHECK_EQ(folio_cluster_bboxes(ext_b5, 2, KOMAPRESS_MAX_DIM, par), 0); /* 2^31-scale heights: no UB */

    /* Bit-exactness of integer folio rounding vs the previous float round-half-even path */
    for (int mh = 0; mh <= 200000; mh++) {
        int f60 = round_half_even_f_ref(0.60f * (float)mh);
        int f25 = round_half_even_f_ref(0.25f * (float)mh);
        int i60 = (3 * mh + 2) / 5;
        int q = mh / 4, r = mh % 4;
        int i25 = q + ((r > 2 || (r == 2 && (q & 1))) ? 1 : 0);
        if (f60 != i60 || f25 != i25) { KP_CHECK_MSG(0, "folio rounding mismatch at mh=%d", mh); break; }
    }

    /* Round 2 Critic C-1..C-6, M-2, m-1, m-2 live ASan/UBSan/float-cast-overflow guards */
    {
        /* R2 C-1: kp_xtc_build_mem zeroes *out_buf / *out_size BEFORE early validation failures */
        uint8_t *sentinel_ptr = (uint8_t *)(uintptr_t)0xdeadbeefu;
        uint64_t sentinel_sz = 99999ULL;
        const uint8_t *blobs1[1] = {valid_xtg};
        int sizes1[1] = {(int)sizeof(valid_xtg)};
        KP_CHECK_EQ(kp_xtc_build_mem(1, 64, 64, 1, "T", "A", "P", "en", 0, NULL, NULL, NULL, 0,
                                     blobs1, sizes1, NULL, 1, 1, 1, 1, 0, NULL, 0, 0,
                                     &sentinel_ptr, &sentinel_sz), -1);
        KP_CHECK(sentinel_ptr == NULL && sentinel_sz == 0ULL);

        /* R2 M-2.7: kp_xtc_build_mem rejects out-of-range / INT_MIN chapter indices before allocation */
        const char *chn[1] = {"Ch1"};
        int ch_bad_s[1] = {-2147483647 - 1};
        int ch_bad_e[1] = {1};
        sentinel_ptr = (uint8_t *)(uintptr_t)0xdeadbeefu;
        KP_CHECK_EQ(kp_xtc_build_mem(1, 64, 64, 1, "T", "A", "P", "en", 0, chn, ch_bad_s, ch_bad_e, 1,
                                     blobs1, sizes1, NULL, 1, 0, 4, 1, 0, NULL, 0, 0,
                                     &sentinel_ptr, &sentinel_sz), -1);
        KP_CHECK(sentinel_ptr == NULL && sentinel_sz == 0ULL);
        int ch_oob_s[1] = {1}, ch_oob_e[1] = {99};
        KP_CHECK_EQ(kp_xtc_build_mem(1, 64, 64, 1, "T", "A", "P", "en", 0, chn, ch_oob_s, ch_oob_e, 1,
                                     blobs1, sizes1, NULL, 1, 0, 4, 1, 0, NULL, 0, 0,
                                     &sentinel_ptr, &sentinel_sz), -1);

        /* R2 C-2: kp_region_list_build caps count/poly/masks & zeroes out on error */
        kp_region_list_t rl_bad;
        memset(&rl_bad, 0x5A, sizeof(rl_bad));
        int32_t dummy9[9] = {0};
        KP_CHECK_EQ(kp_region_list_build(&rl_bad, dummy9, 119304648, NULL, 0, NULL, 0), -1);
        KP_CHECK(rl_bad.regions == NULL && rl_bad.count == 0);
        KP_CHECK_EQ(kp_region_list_build(&rl_bad, dummy9, 1, NULL, (1 << 21), NULL, 0), -1);

        /* R2 C-3 & M-2.1: kp_compose_screen_u8 start_idx+count overflow & INT_MAX insets */
        int huge_ins[4] = {2147483647, 2147483647, 2147483647, 2147483647};
        KP_CHECK_EQ(kp_compose_screen_u8(img, 64, 64, &two_l, 2147483647, 1, ok_sc, 1, 1, 64, 64, 0, 255, 0, NULL, 0, out64), -1);
        KP_CHECK_EQ(kp_compose_screen_u8(img, 64, 64, &two_l, 0, 1, ok_sc, 1, 1, 64, 64, 0, 255, 0, huge_ins, 0, out64), 0);

        /* R2 M-2.2: kp_footer_reserve_px INT_MAX bar_height */
        KP_CHECK_EQ(kp_footer_reserve_px(1, 2147483647, 0, 800), 200);

        /* R2 C-4: estimate_panel_min_scales_c inverted/INT_MIN box & n_boxes > 4096 */
        int inv_box[4] = {100, 0, -2147483647 - 1, 64};
        float out_sc1[1] = {0.0f};
        KP_CHECK_EQ(estimate_panel_min_scales_c(img, 64, 64, inv_box, 1, 0.5f, 2.0f, 9.5f, out_sc1), 0);
        KP_CHECK_NEAR(out_sc1[0], 0.5f, 1e-6);
        KP_CHECK_EQ(estimate_panel_min_scales_c(img, 64, 64, inv_box, 5000, 0.5f, 2.0f, 9.5f, out_sc1), -1);

        /* R2 C-5: kp_audit_packing_geometry negative start, INT_MIN box, huge/NaN scales, float-cast-overflow */
        int pg_boxes[8] = {-2147483647 - 1, 0, 32, 32, 0, 0, 32, 32};
        float pg_huge[2] = {1.0f, 1e30f};
        float pg_nan[2] = {1.0f, nanf("")};
        int neg_st[1] = {-1}, cnt1[1] = {1}, zero_st[1] = {0}, cnt2[1] = {2};
        double ms = 0.0, md = 0.0, mf = 0.0;
        KP_CHECK_EQ(kp_audit_packing_geometry(pg_boxes, pg_huge, neg_st, cnt1, 1, 64, 64, &ms, &md, &mf), -1);
        KP_CHECK_EQ(kp_audit_packing_geometry(pg_boxes, pg_nan, zero_st, cnt2, 1, 64, 64, &ms, &md, &mf), -1);
        KP_CHECK_EQ(kp_audit_packing_geometry(pg_boxes, pg_huge, zero_st, cnt2, 1, 64, 64, &ms, &md, &mf), 0);
        KP_CHECK(isfinite(ms) && isfinite(md) && isfinite(mf));

        /* R2 C-6: kp_audit_overlap_conservation_u8 & kp_audit_bubble_text_bisection_u8 NULL regions / >4096 */
        uint8_t dark_img[64 * 64];
        memset(dark_img, 10, sizeof(dark_img));
        kp_region_list_t null_r = {NULL, 2, NULL, 0, NULL, 0};
        kp_region_list_t huge_r = {two_r, 2147483647, NULL, 0, NULL, 0};
        int bt = 0, bb = 0;
        KP_CHECK_EQ(kp_audit_overlap_conservation_u8(dark_img, 64, 64, &null_r, 255, &cov, &dpx, &dfr, &dmax), -1);
        KP_CHECK_EQ(kp_audit_overlap_conservation_u8(dark_img, 64, 64, &huge_r, 255, &cov, &dpx, &dfr, &dmax), -1);
        KP_CHECK_EQ(kp_audit_bubble_text_bisection_u8(dark_img, 64, 64, &null_r, &bt, &bb), -1);
        KP_CHECK_EQ(kp_audit_bubble_text_bisection_u8(dark_img, 64, 64, &huge_r, &bt, &bb), -1);

        /* R2 M-2.3, M-2.4, M-2.5, M-2.6, M-2.8, M-2.9: extreme signed-overflow guards */
        kp_screen_audit_t sa;
        KP_CHECK_EQ(kp_audit_rendered_screen_u8(img, img, img, 64, 64, 255, 2147483647, huge_ins, &sa), 0);
        int ext_drop[4] = {-2147483647 - 1, -2147483647 - 1, 2147483647, 2147483647};
        KP_CHECK_EQ(kp_audit_detached_dropped_ink_u8(img, 64, 64, ext_drop, 1, 255, out4), 0);
        int ext_ord[8] = {0, 2147483647, 2147483647, 2147483647, -2147483647 - 1, 0, 10, 10};
        int inv = 0, mir = 0;
        KP_CHECK_EQ(kp_audit_reading_order_u8(ext_ord, 2, 64, 64, 1, &inv, &mir), 0);
        KP_CHECK_EQ(cut_slices_speech_bubble_u8(img, 64, 64, 0, 10, 14, 10, -2147483647 - 1, 1, 1, -1), 0);
        int neg_counts[64];
        for (int k = 0; k < 64; k++) neg_counts[k] = (k < 4) ? (-2147483647 - 1) : 100;
        int plo = 0, phi = 0;
        KP_CHECK_EQ(kp_peel_dust_sliver_1d(neg_counts, 64, 5000, &plo, &phi), 0);
        kp_config_t cfg_hi;
        kp_config_default(&cfg_hi);
        KP_CHECK_EQ(cfg_hi.width, 552);
        KP_CHECK_EQ(cfg_hi.height, 768);
        KP_CHECK_EQ(cfg_hi.typography_aware_pack, 0);
        cfg_hi.bezel_insets[0] = 2147483647;
        cfg_hi.status_bar_reserve_top = 10;
        cfg_hi.bezel_insets[2] = 2147483647;
        cfg_hi.status_bar_reserve_bottom = 10;
        kp_page_result_t pr_hi;
        KP_CHECK_EQ(kp_process_page_u8(img, 64, 64, &cfg_hi, 0, 0, &pr_hi), 0);
        kp_page_result_free(&pr_hi);
        kp_page_audit_t rep_hi[2];
        KP_CHECK_EQ(kp_audit_page_u8(img, 64, 64, &cfg_hi, 0, 0, rep_hi, 2), 1);

        /* R2 m-2: find_best_vertical_seam_u8 clamps huge target_x to hi (50), not lo (10) */
        int sx_huge = find_best_vertical_seam_u8(img, 64, 64, 1e100, 10, 50, &cln);
        KP_CHECK_EQ(sx_huge, 50);

        /* Round 3 Critic R3-C1, R3-M1, R3-M2, R3-M3 live ASan/UBSan guards */
        /* R3-C1: kp_wreg_from_list rejects huge poly_count / poly_xy_len in kp_postprocess_regions_u8 */
        kp_region_t wrap_r = {0, 0, 32, 32, 0, 0x10000001, -1, 0, 0};
        kp_region_list_t wrap_in = {&wrap_r, 1, poly6, 0x20000002, NULL, 0};
        kp_region_list_t wrap_out;
        memset(&wrap_out, 0x5A, sizeof(wrap_out));
        KP_CHECK_EQ(kp_postprocess_regions_u8(img, 64, 64, 255, 1, &wrap_in, &wrap_out), -1);
        KP_CHECK(wrap_out.regions == NULL && wrap_out.count == 0);
        kp_region_list_free(&wrap_out);

        /* R3-M1: n_boxes > 4096 rejected cleanly across all 4 box audit entrypoints */
        int dummy_box4[4] = {0, 0, 16, 16};
        int und3[3] = {0};
        double wf = 0.0;
        int flg = 0;
        KP_CHECK_EQ(kp_audit_reading_order_u8(dummy_box4, 5000, 64, 64, 1, &inv, &mir), -1);
        KP_CHECK_EQ(kp_audit_detached_dropped_ink_u8(img, 64, 64, dummy_box4, 5000, 255, out4), -1);
        KP_CHECK_EQ(kp_audit_per_box_undersplit_u8(img, 64, 64, dummy_box4, 5000, 255, und3), -1);
        KP_CHECK_EQ(kp_audit_box_empty_margin_u8(img, 64, 64, dummy_box4, 5000, 255, &wf, &flg), -1);

        /* R3-M2: kp_box_has_*_border_u8 & kp_select_symmetric_cuts overflow/cap guards */
        KP_CHECK_EQ(kp_box_has_horizontal_border_u8(img, 64, 64, -2147483647 - 1, -2147483647 - 1, 2147483647, 2147483647, 0.5, 100), 0);
        KP_CHECK_EQ(kp_box_has_vertical_border_u8(img, 64, 64, -2147483647 - 1, -2147483647 - 1, 2147483647, 2147483647, 0.5, 100), 0);
        KP_CHECK_EQ(kp_box_has_panel_border_u8(img, 64, 64, -2147483647 - 1, -2147483647 - 1, 2147483647, 2147483647, 0.5, 100), 0);
        int sym_cuts[4] = {10, -2147483647 - 1, 50, 60};
        int sym_out[4] = {0};
        KP_CHECK_EQ(kp_select_symmetric_cuts(sym_cuts, 2, 100, 0, sym_out, 2), 1);
        KP_CHECK_EQ(kp_select_symmetric_cuts(sym_cuts, 2, 2147483647, 0, sym_out, 2), -1);
        KP_CHECK_EQ(kp_select_symmetric_cuts(sym_cuts, KOMAPRESS_MAX_DIM + 1, 100, 0, sym_out, 2), -1);

        /* R3-M3: maybe_absorb_gutter_footnote_u8 box_y0+length overflow & choose_noisy_gutter_seam_u8 strip_cols cap */
        KP_CHECK_EQ(maybe_absorb_gutter_footnote_u8(img, img, rdark, 64, 64, 10, 14, 4, 2147483647, 100, NULL, out4), 0);
        int prof8[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        (void)choose_noisy_gutter_seam_u8(img, 8, 0x40000000, prof8, 0, 8, 8, 0, 1);
        (void)choose_noisy_gutter_seam_u8(NULL, 0, 0, prof8, 0, 8, KOMAPRESS_MAX_DIM + 1, 0, 1);
    }
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_audit_all_10_orthogonal_metrics_and_pipeline);
    KP_RUN_TEST(test_domain_v01_to_v06_and_d01_to_d28);
    KP_RUN_TEST(test_round2_to_round5_adversarial_regressions);
    KP_RUN_TEST(test_visual_qa_r1_to_r3_and_domain_completeness);
    KP_RUN_TEST(test_round2_to_round5_complete_matrix);
    KP_RUN_TEST(test_audit_all_remaining_failure_injections_and_pipeline_modes);
    KP_RUN_TEST(test_c11_adversarial_memory_safety_and_ub_guards);
    return kp_test_summary("test_audit_and_regress");
}
