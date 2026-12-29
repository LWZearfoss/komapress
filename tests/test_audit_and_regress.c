/* =========================================================================
 * Native C11 Tests: 10-Axis Orthogonal QA Auditor, End-to-End Pipeline &
 * Complete Domain, Audit & Memory-Safety Regression Suite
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

static void draw_fake_text_block_ref(kp_canvas_t *c, int x0, int y0, int cols, int rows) {
    for (int r = 0; r < rows; r++) {
        for (int cl = 0; cl < cols; cl++) {
            int gx = x0 + cl * 14, gy = y0 + r * 18;
            kp_canvas_draw_rect_border(c, gx, gy, gx + 8, gy + 12, 2, 15);
            kp_canvas_fill_rect(c, gx + 9, gy, gx + 11, gy + 8, 10);
            kp_canvas_fill_rect(c, gx + 9, gy + 10, gx + 11, gy + 12, 10);
        }
    }
}

static void draw_hatched_panel(kp_canvas_t *c, int x0, int y0, int x1, int y1, uint8_t fill, uint8_t ink) {
    kp_canvas_draw_panel(c, x0, y0, x1, y1, 4, fill, ink);
    for (int y = y0 + 22; y < y1 - 22; y += 20) kp_canvas_fill_rect(c, x0 + 18, y, x1 - 18, y + 2, ink);
    for (int x = x0 + 28; x < x1 - 28; x += 36) kp_canvas_fill_rect(c, x, y0 + 22, x + 2, y1 - 22, ink);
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

static void test_domain_trim_order_and_packing_invariants(void) {
    /* Dark panel white flatbed bar stripped exact -> 0 trim_ink_lost_px */
    kp_canvas_t v1 = kp_canvas_new(800, 1000, 8);
    kp_canvas_fill_rect(&v1, 50, 80, 710, 460, 180);
    kp_canvas_fill_rect(&v1, 50, 500, 710, 920, 160);
    kp_canvas_fill_rect(&v1, 768, 0, 800, 1000, 255);
    int tb[4] = {0};
    KP_CHECK_EQ(trim_margins_box_u8(v1.px, 800, 1000, 1.5f, 2, tb), 1);
    KP_CHECK_EQ(tb[2], 768);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(v1.px, 800, 1000, tb[0], tb[1], tb[2], tb[3], 0), 0);
    kp_canvas_free(&v1);

    /* Black-gutter clean split strips 2px white edge sliver -> 2 panels */
    kp_canvas_t v2 = kp_canvas_new(800, 1200, 6);
    kp_canvas_fill_rect(&v2, 60, 80, 740, 540, 220);
    kp_canvas_fill_rect(&v2, 60, 620, 740, 1100, 215);
    kp_canvas_fill_rect(&v2, 798, 0, 800, 1200, 255);
    int tb2[4] = {0};
    KP_CHECK_EQ(trim_margins_box_u8(v2.px, 800, 1200, 1.5f, 2, tb2), 1);
    KP_CHECK(tb2[2] <= 750);
    kp_region_list_t rl2;
    memset(&rl2, 0, sizeof(rl2));
    KP_CHECK_EQ(kp_split_clean_gutters_u8(v2.px, 750, 1200, 0, 1, &rl2), 0);
    KP_CHECK(rl2.count >= 1);
    kp_region_list_free(&rl2);
    kp_canvas_free(&v2);

    /* Half-page dark TOC trims cleanly & infers bg=0 */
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
    KP_CHECK_EQ(infer_canvas_bg_u8(tcr, tw, th), 0);
    free(tcr); kp_canvas_free(&toc);

    /* Equal boxes preserve [0, 1, 2]; yonkoma with full-width top header orders [Header, R1..4, L1..4] */
    int eq[12] = {100, 100, 400, 400, 100, 100, 400, 400, 100, 500, 400, 800};
    int eord[3] = {-1, -1, -1};
    KP_CHECK_EQ(order_panel_boxes_c(eq, 3, 1, 12, eord), 0);
    KP_CHECK(eord[0] == 0 && eord[1] == 1 && eord[2] == 2);

    int yk[9 * 4] = {
        80, 820, 460, 1090,
        540, 1120, 920, 1390,
        40, 40, 960, 180,
        80, 220, 460, 490,
        540, 520, 920, 790,
        80, 1120, 460, 1390,
        540, 220, 920, 490,
        80, 520, 460, 790,
        540, 820, 920, 1090,
    };
    int yord[9];
    KP_CHECK_EQ(order_panel_boxes_c(yk, 9, 1, 12, yord), 0);
    const int exp_rtl[9] = {2, 6, 4, 8, 1, 3, 7, 0, 5};
    for (int i = 0; i < 9; i++) KP_CHECK_EQ(yord[i], exp_rtl[i]);

    /* Device preset lookup & exact FreeInk SDK hardware insets */
    kp_device_preset_t pr;
    KP_CHECK(kp_device_preset_count() >= 26);
    KP_CHECK_EQ(kp_get_device_preset("EEGO_A4", &pr), 0);
    KP_CHECK_EQ(pr.width, 552); KP_CHECK_EQ(pr.height, 768);
    KP_CHECK_EQ(pr.bezel_insets[0], 24); KP_CHECK_EQ(pr.bezel_insets[1], 8);
    KP_CHECK_EQ(pr.bezel_insets[2], 16); KP_CHECK_EQ(pr.bezel_insets[3], 8);
    KP_CHECK_EQ(pr.footer_corner_pad, 40);
    KP_CHECK_EQ(kp_get_device_preset("xteink-x4", &pr), 0);
    KP_CHECK_EQ(pr.bezel_insets[0], 9); KP_CHECK_EQ(pr.bezel_insets[1], 3);
    KP_CHECK_EQ(pr.bezel_insets[2], 3); KP_CHECK_EQ(pr.bezel_insets[3], 3);
    KP_CHECK_EQ(kp_get_device_preset("xteink-x4-pro", &pr), 0);
    KP_CHECK_EQ(pr.bezel_insets[0], 9); KP_CHECK_EQ(pr.bezel_insets[1], 7);
    KP_CHECK_EQ(pr.bezel_insets[2], 3); KP_CHECK_EQ(pr.bezel_insets[3], 7);
    KP_CHECK_EQ(kp_get_device_preset("xteink-x3", &pr), 0);
    KP_CHECK_EQ(pr.bezel_insets[0], 9); KP_CHECK_EQ(pr.bezel_insets[1], 3);
    KP_CHECK_EQ(kp_get_device_preset("metalio-eink4-plus", &pr), 0);
    KP_CHECK_EQ(pr.width, 684); KP_CHECK_EQ(pr.height, 1216);
    KP_CHECK_EQ(pr.bezel_insets[2], 12);
    KP_CHECK_EQ(kp_get_device_preset("lilygo-t5s3", &pr), 0);
    KP_CHECK_EQ(pr.width, 540); KP_CHECK_EQ(pr.height, 960);
    KP_CHECK_EQ(pr.bezel_insets[1], 8);
    KP_CHECK_EQ(kp_get_device_preset("onepage", &pr), 0);
    KP_CHECK_EQ(pr.bezel_insets[0], 0); KP_CHECK_EQ(pr.bezel_insets[2], 0);
    KP_CHECK_EQ(kp_get_device_preset("boox-palma", &pr), 0);
    KP_CHECK_EQ(pr.width, 824); KP_CHECK_EQ(pr.height, 1648);
    KP_CHECK_EQ(kp_get_device_preset("remarkable-paper-pro", &pr), 0);
    KP_CHECK_EQ(pr.width, 1620); KP_CHECK_EQ(pr.height, 2160);

    /* Intra-screen scale harmony caps caption inflation <= 1.61x */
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

    /* Kobo target_zoom=1.35 splits 2x2 grid into >=2 screens */
    KP_CHECK_EQ(kp_get_device_preset("kobo-clara", &pr), 0);
    int b4[16] = {30, 30, 480, 680, 520, 30, 970, 680, 30, 720, 480, 1370, 520, 720, 970, 1370};
    int st4[4], cnt4[4], lay4[4];
    float sc4[4];
    int ns4 = pack_upright_dp_c(b4, 4, 1000, 1400, 1, pr.width, pr.height, 1.35f, 2.45f, 0.61f, 12, NULL, st4, cnt4, lay4, sc4);
    KP_CHECK(ns4 >= 2 && lay4[0] != 0);
}

static void test_photometry_trim_folio_and_spread_regressions(void) {
    /* Composite 40px black flatbed bar + 40px white margin + 1px/2px corner AA -> 0 trim_ink_lost */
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

    /* Photometric rim recovery preserves 24px ink inside narrow white margin next to 80px black flatbed bar */
    kp_canvas_t o51 = kp_canvas_new(700, 1000, 255);
    kp_canvas_fill_rect(&o51, 0, 0, 80, 1000, 10);
    kp_canvas_fill_rect(&o51, 0, 0, 700, 80, 10);
    kp_canvas_fill_rect(&o51, 0, 920, 700, 1000, 10);
    kp_canvas_draw_panel(&o51, 93, 93, 607, 907, 4, 180, 10);
    const int gys[4] = {200, 400, 600, 800};
    for (int k = 0; k < 4; k++) kp_canvas_fill_rect(&o51, 88, gys[k], 91, gys[k] + 2, 20);
    int tb51[4] = {0};
    KP_CHECK_EQ(trim_margins_box_u8(o51.px, 700, 1000, 1.5f, 2, tb51), 1);
    KP_CHECK(tb51[0] <= 88);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(o51.px, 700, 1000, tb51[0], tb51[1], tb51[2], tb51[3], 255), 0);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(o51.px, 700, 1000, 93, 93, 607, 907, 255), 24);
    kp_canvas_free(&o51);

    /* Vertical '...' dots preserved while vertical folio '10' with thin '1' pruned */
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

    /* Wide-margin tankobon folio, narrow vertical panel folio, corner-straddling folio, borderless folio vs splatter/blurb */
    {
        kp_canvas_t c = kp_canvas_new(1000, 1400, 255);
        kp_canvas_draw_panel(&c, 60, 50, 940, 580, 4, 235, 15);
        kp_canvas_draw_panel(&c, 60, 620, 940, 1180, 4, 235, 15);
        for (int y = 100; y < 540; y += 22) kp_canvas_fill_rect(&c, 90, y, 910, y + 3, 40);
        for (int y = 660; y < 1140; y += 22) kp_canvas_fill_rect(&c, 90, y, 910, y + 3, 40);
        draw_glyph_box(&c, 100, 1284, 109, 1305, 2, 20);
        draw_glyph_box(&c, 112, 1284, 121, 1305, 2, 20);
        uint8_t *out = (uint8_t *)malloc(1000u * 1400u);
        KP_CHECK(out != NULL);
        KP_CHECK_EQ(prune_page_numbers_u8(c.px, out, 1000, 1400), 1);
        int rem = 0;
        for (int y = 1280; y < 1310; y++) for (int x = 95; x < 125; x++) if (out[y * 1000 + x] < 120u) rem++;
        KP_CHECK_EQ(rem, 0);
        free(out); kp_canvas_free(&c);

        kp_canvas_t nf = kp_canvas_new(1000, 1400, 255);
        draw_hatched_panel(&nf, 40, 60, 130, 1240, 235, 15);
        draw_hatched_panel(&nf, 160, 60, 940, 1240, 235, 15);
        kp_canvas_fill_rect(&nf, 64, 1292, 67, 1312, 12);
        draw_glyph_box(&nf, 75, 1292, 87, 1312, 2, 12);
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
        draw_glyph_box(&cs, 75, 1396, 86, 1414, 2, 12);
        draw_glyph_box(&cs, 89, 1396, 98, 1414, 2, 12);
        uint8_t *pcs = (uint8_t *)malloc(1000u * 1450u);
        KP_CHECK(pcs != NULL);
        int rccs = prune_page_numbers_u8(cs.px, pcs, 1000, 1450);
        int rcs = 0;
        for (int y = 1390; y < 1420; y++) for (int x = 58; x < 104; x++) if (pcs[y * 1000 + x] < 120u) rcs++;
        free(pcs); kp_canvas_free(&cs);
        KP_CHECK_EQ(rccs, 1); KP_CHECK_EQ(rcs, 0);

        kp_canvas_t bc = kp_canvas_new(1024, 1490, 255);
        kp_canvas_draw_panel(&bc, 620, 1140, 910, 1370, 4, 180, 15);
        draw_glyph_box(&bc, 938, 1443, 949, 1461, 2, 15);
        draw_glyph_box(&bc, 951, 1443, 962, 1461, 2, 15);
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
        for (int k = 0; k < 6; k++) draw_glyph_box(&vb, 928, 1150 + k * 22, 940, 1167 + k * 22, 2, 15);
        uint8_t *pvb = (uint8_t *)malloc(960u * 1400u);
        KP_CHECK(pvb != NULL);
        int rcvb = prune_page_numbers_u8(vb.px, pvb, 960, 1400);
        const uint8_t *cvb = (rcvb == 1) ? pvb : vb.px;
        int rvb = 0;
        for (int y = 1148; y < 1290; y++) for (int x = 922; x < 945; x++) if (cvb[y * 960 + x] < 120u) rvb++;
        free(pvb); kp_canvas_free(&vb);
        KP_CHECK(rvb >= 300);
    }

    /* Vertical tategaki & dark bubbles caught by col_slices_bubble_u8; dark typography floor */
    {
        kp_canvas_t ct = kp_canvas_new(2000, 1200, 120);
        kp_canvas_draw_panel(&ct, 930, 260, 1070, 560, 2, 255, 10);
        const int col_xs[3] = {952, 991, 1030};
        for (int ci = 0; ci < 3; ci++) {
            int cx = col_xs[ci];
            for (int gy = 274; gy < 536; gy += 24) {
                kp_canvas_fill_rect(&ct, cx, gy, cx + 22, gy + 2, 10);
                kp_canvas_fill_rect(&ct, cx + 10, gy, cx + 12, gy + 15, 10);
                kp_canvas_fill_rect(&ct, cx + 2, gy + 7, cx + 20, gy + 9, 10);
                kp_canvas_fill_rect(&ct, cx + 2, gy + 13, cx + 20, gy + 15, 10);
            }
        }
        KP_CHECK_EQ(col_slices_bubble_u8(ct.px, 2000, 1200, 1000), 1);
        kp_canvas_free(&ct);

        kp_canvas_t cd = kp_canvas_new(2000, 1200, 120);
        kp_canvas_fill_rect(&cd, 930, 260, 1080, 520, 8);
        for (int l = 0; l < 6; l++) {
            int ry = 268 + l * 37;
            for (int gx = 938; gx < 1070; gx += 8) {
                kp_canvas_fill_rect(&cd, gx, ry, gx + 3, ry + 14, 250);
                if ((gx / 8) % 2 == 0) kp_canvas_fill_rect(&cd, gx, ry, gx + 6, ry + 3, 250);
            }
        }
        KP_CHECK_EQ(col_slices_bubble_u8(cd.px, 2000, 1200, 1000), 1);
        kp_canvas_free(&cd);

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

    /* Spread center flat_field + vignette guard + 3-page foldout with asymmetric 70px border */
    {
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

    /* Optical normalization, trim AA guards, and 4-strip audit check */
    {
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

        /* Full-width 4-strip portrait page NOT flagged KP_ISSUE_CRAMPED_UNDERSPLIT */
        kp_canvas_t s4 = kp_canvas_new(940, 1400, 255);
        for (int k = 0; k < 4; k++) draw_hatched_panel(&s4, 10, 10 + k * 345, 930, 330 + k * 345, 215, 15);
        kp_config_t cfg; kp_config_default(&cfg); cfg.width = 480; cfg.height = 800;
        kp_page_audit_t rep[4];
        int nr4 = kp_audit_page_u8(s4.px, 940, 1400, &cfg, 1, 0, rep, 4);
        kp_canvas_free(&s4);
        KP_CHECK_EQ(nr4, 1);
        KP_CHECK_EQ(rep[0].issue_flags & KP_ISSUE_CRAMPED_UNDERSPLIT, 0u);

        /* Tilted top scanner hairline -> 0 trim_ink_lost & low empty margin */
        kp_canvas_t ti = kp_canvas_new(1100, 1600, 255);
        kp_canvas_fill_rect(&ti, 335, 0, 880, 1, 15);
        kp_canvas_fill_rect(&ti, 10, 1, 340, 3, 15);
        draw_hatched_panel(&ti, 60, 110, 520, 760, 220, 15);
        draw_hatched_panel(&ti, 550, 110, 1040, 760, 220, 15);
        draw_hatched_panel(&ti, 60, 790, 1040, 1520, 220, 15);
        int nrt = kp_audit_page_u8(ti.px, 1100, 1600, &cfg, 1, 0, rep, 4);
        kp_canvas_free(&ti);
        KP_CHECK_EQ(nrt, 1);
        KP_CHECK_EQ(rep[0].trim_ink_lost_px, 0);
        KP_CHECK(rep[0].max_box_empty_margin_frac < 0.04);

        /* Half-page dark TOC AA seam & full-bleed dark panel negative control -> 0 trim_ink_lost */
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

        /* Pastel sky NOT cropped; 2px AA ramp & 2-sided silver frame guard; clipped dark-bleed ink audit */
        kp_canvas_t sky = kp_canvas_new(800, 1200, 244);
        kp_canvas_fill_rect(&sky, 0, 0, 800, 300, 198);
        kp_canvas_fill_rect(&sky, 40, 340, 760, 1150, 80);
        int tb[4] = {0};
        int r = trim_margins_box_u8(sky.px, 800, 1200, 1.5f, 2, tb);
        KP_CHECK(r == 0 || tb[1] <= 5);
        kp_canvas_free(&sky);

        kp_canvas_t a = kp_canvas_new(600, 600, 10);
        kp_canvas_fill_rect(&a, 0, 0, 50, 600, 255);
        kp_canvas_fill_rect(&a, 50, 0, 51, 600, 190);
        kp_canvas_fill_rect(&a, 51, 0, 52, 600, 90);
        kp_canvas_fill_rect(&a, 150, 100, 450, 500, 230);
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

        kp_canvas_t dk = kp_canvas_new(700, 1000, 8);
        kp_canvas_fill_rect(&dk, 80, 120, 620, 880, 190);
        for (int k = 0; k < 10; k++) kp_canvas_fill_rect(&dk, 12 + k * 6, 200, 16 + k * 6, 204, 255);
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

    /* flat_field_spine_u8 exact fliplr D1 mirror symmetry on odd-width page */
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

    /* Cream flyleaf (g=190) with 4px dark scanner rim & odd width w=625 (25*25):
     * folio removal preserves native cream paper luminance (never bleached 255!) AND is 0-ULP D1 mirror
     * on BOTH sides of the exact 26% horizontal boundary (`cx1 == 162` and `cx1 == 163`)! */
    {
        const int FW = 625, FH = 900;
        /* Positive: standalone cream flyleaf folio inside boundary x=146..162 (cx1 == 162 == fl_edge_x) */
        kp_canvas_t fl = kp_canvas_new(FW, FH, 190);
        kp_canvas_fill_rect(&fl, 0, 0, FW, 4, 10);
        kp_canvas_fill_rect(&fl, 0, FH - 4, FW, FH, 10);
        kp_canvas_fill_rect(&fl, 0, 0, 4, FH, 10);
        kp_canvas_fill_rect(&fl, FW - 4, 0, FW, FH, 10);
        kp_canvas_fill_rect(&fl, 146, 855, 153, 875, 22);
        kp_canvas_fill_rect(&fl, 155, 855, 162, 875, 22);

        kp_canvas_t flm = kp_canvas_mirror_x(&fl);
        uint8_t *out1 = (uint8_t *)malloc((size_t)FW * (size_t)FH);
        uint8_t *out2 = (uint8_t *)malloc((size_t)FW * (size_t)FH);
        KP_CHECK(out1 != NULL && out2 != NULL);
        KP_CHECK_EQ(prune_page_numbers_u8(fl.px, out1, FW, FH), 1);
        KP_CHECK_EQ(prune_page_numbers_u8(flm.px, out2, FW, FH), 1);
        /* Folio erased with native cream luminance (~190, NEVER bleached white 255!) */
        uint8_t erased_px = out1[865 * FW + 150];
        KP_CHECK(erased_px >= 180u && erased_px <= 200u);
        for (int y = 0; y < FH; y++) {
            for (int x = 0; x < FW; x++) {
                KP_CHECK_EQ(out1[(size_t)y * (size_t)FW + (size_t)x],
                            out2[(size_t)y * (size_t)FW + (size_t)(FW - 1 - x)]);
            }
        }
        kp_canvas_free(&fl); kp_canvas_free(&flm);

        /* Boundary symmetry check: 1px outside boundary x=147..163 (mirror cx0'==462 < 625-162==463!) -> BOTH untouched! */
        kp_canvas_t fl2 = kp_canvas_new(FW, FH, 190);
        kp_canvas_fill_rect(&fl2, 0, 0, FW, 4, 10);
        kp_canvas_fill_rect(&fl2, 0, FH - 4, FW, FH, 10);
        kp_canvas_fill_rect(&fl2, 0, 0, 4, FH, 10);
        kp_canvas_fill_rect(&fl2, FW - 4, 0, FW, FH, 10);
        kp_canvas_fill_rect(&fl2, 147, 855, 154, 875, 22);
        kp_canvas_fill_rect(&fl2, 156, 855, 163, 875, 22);
        kp_canvas_t fl2m = kp_canvas_mirror_x(&fl2);
        KP_CHECK_EQ(prune_page_numbers_u8(fl2.px, out1, FW, FH), 0);
        KP_CHECK_EQ(prune_page_numbers_u8(fl2m.px, out2, FW, FH), 0);
        free(out1); free(out2); kp_canvas_free(&fl2); kp_canvas_free(&fl2m);
    }
}

static void test_audit_all_remaining_failure_injections_and_pipeline_modes(void) {
    /* A) Overlap conservation catches unmasked duplicate and passes masked partition */
    {
        kp_canvas_t ov = kp_canvas_new(800, 1000, 255);
        kp_canvas_draw_rect_border(&ov, 60, 60, 740, 940, 4, 20);
        kp_canvas_fill_rect(&ov, 200, 440, 601, 561, 30);
        int b_ov[8] = {60, 60, 740, 580, 60, 420, 740, 940};
        kp_region_list_t in_ov = make_box_regions(b_ov, 2);
        double cov = 0.0, dfr = 0.0; int dpx = 0, dmax = 0;
        KP_CHECK_EQ(kp_audit_overlap_conservation_u8(ov.px, 800, 1000, &in_ov, 255, &cov, &dpx, &dfr, &dmax), 0);
        KP_CHECK(dpx > 10000 && dfr > 0.20);
        kp_region_list_free(&in_ov);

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

    /* B) Order inversion & packing disparity audit */
    {
        int bad_ord[8] = {40, 40, 420, 500, 460, 40, 860, 500};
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

    /* C) Rendered screen quality catches stroke loss, washout, crush, and footer text collision */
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

        memset(rend, 255, 552u * 768u);
        KP_CHECK_EQ(kp_audit_rendered_screen_u8(cv.px, rend, NULL, 552, 768, 255, 16, NULL, &sm), 0);
        KP_CHECK_NEAR(sm.stroke_survival_frac, 0.0, 1e-12);
        KP_CHECK_EQ(sm.is_washed_out, 1);

        memset(rend, 0, 552u * 768u);
        KP_CHECK_EQ(kp_audit_rendered_screen_u8(cv.px, rend, NULL, 552, 768, 255, 16, NULL, &sm), 0);
        KP_CHECK_EQ(sm.is_crushed, 1);
        kp_canvas_free(&cv);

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

    /* D) Folio traps: surviving bottom folio vs interior false-positive erasure */
    {
        kp_canvas_t raw = kp_canvas_new(800, 1200, 255);
        kp_canvas_draw_rect_border(&raw, 40, 40, 761, 1061, 4, 15);
        kp_canvas_fill_rect(&raw, 380, 1135, 413, 1159, 20);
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

    /* E) kp_audit_page_u8 honors landscape_halves & mixed white-top / dark-bottom */
    {
        kp_canvas_t lh = kp_canvas_new(800, 1200, 255);
        draw_hatched_panel(&lh, 40, 40, 760, 560, 210, 15);
        draw_hatched_panel(&lh, 40, 620, 760, 1160, 210, 15);
        kp_config_t cfg; kp_config_default(&cfg);
        cfg.layout_mode = 1;
        kp_page_audit_t rep[4];
        KP_CHECK_EQ(kp_audit_page_u8(lh.px, 800, 1200, &cfg, 1, 0, rep, 4), 1);
        KP_CHECK_EQ(rep[0].n_boxes, 1);
        KP_CHECK_EQ(rep[0].n_screens, 2);
        kp_canvas_free(&lh);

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

    /* F) kp_hybrid_arbitrate_u8 keeps clean variational regions & rescues empty ML input via clean-gutter prior */
    {
        kp_canvas_t c = kp_canvas_new(600, 800, 255);
        kp_canvas_draw_panel(&c, 30, 30, 570, 380, 4, 180, 14);
        kp_canvas_draw_panel(&c, 30, 420, 570, 770, 4, 175, 14);
        int b2[8] = {30, 30, 570, 380, 30, 420, 570, 770};
        kp_region_list_t good_ml = make_box_regions(b2, 2), out_clean, out_rescue;
        memset(&out_clean, 0, sizeof(out_clean));
        memset(&out_rescue, 0, sizeof(out_rescue));
        int bg_c = 0, bg_r = 0;
        KP_CHECK_EQ(kp_hybrid_arbitrate_u8(c.px, 600, 800, &good_ml, 255, 1, 552, 768, 1, 0, &out_clean, &bg_c), 0);
        KP_CHECK_EQ(out_clean.count, 2);
        KP_CHECK_EQ(kp_hybrid_arbitrate_u8(c.px, 600, 800, NULL, 255, 1, 552, 768, 1, 0, &out_rescue, &bg_r), 0);
        KP_CHECK_EQ(out_rescue.count, 2);
        kp_region_list_free(&good_ml);
        kp_region_list_free(&out_clean);
        kp_region_list_free(&out_rescue);
        kp_canvas_free(&c);
    }

    /* G) kp_audit_mask_erased_ink_u8 catches ink erased by a region mask hole */
    {
        kp_canvas_t er = kp_canvas_new(400, 400, 255);
        kp_canvas_draw_panel(&er, 40, 40, 360, 360, 4, 235, 10);
        kp_canvas_fill_rect(&er, 160, 160, 240, 240, 15);
        uint8_t *mk = (uint8_t *)malloc(320u * 320u);
        KP_CHECK(mk != NULL);
        memset(mk, 255, 320u * 320u);
        for (int y = 120; y < 200; y++) memset(mk + (size_t)y * 320u + 120u, 0, 80u);
        kp_region_t reg = {40, 40, 360, 360, 0, 0, 0, 320, 320};
        kp_region_list_t rl = {&reg, 1, NULL, 0, mk, 320 * 320};
        int er_px = 0, er_cc = 0;
        KP_CHECK_EQ(kp_audit_mask_erased_ink_u8(er.px, 400, 400, &rl, 255, &er_px, &er_cc), 0);
        KP_CHECK(er_px >= 6000 && er_cc >= 6000);
        free(mk);
        kp_canvas_free(&er);
    }

    /* H) Sparse folio-only blank flyleaf (< 0.5% ink) is pruned & skipped post-preprocess,
     * while solid decorative blocks, wide rules, and edge-touching marks are preserved */
    {
        kp_canvas_t fl = kp_canvas_new(600, 900, 255);
        /* Draw realistic two-digit folio "10" (hollow strokes, dens ~ 0.45) */
        kp_canvas_fill_rect(&fl, 290, 830, 293, 845, 20);
        kp_canvas_fill_rect(&fl, 298, 830, 310, 845, 20);
        kp_canvas_fill_rect(&fl, 300, 832, 308, 843, 255);
        uint8_t *pruned = (uint8_t *)malloc(600u * 900u);
        KP_CHECK(pruned != NULL);
        KP_CHECK_EQ(prune_page_numbers_u8(fl.px, pruned, 600, 900), 1);
        KP_CHECK_EQ(is_blank_page_u8(pruned, 600, 900), 1);
        /* In-place dst == src must also succeed without overlapping memcpy UB */
        memcpy(pruned, fl.px, 600u * 900u);
        KP_CHECK_EQ(prune_page_numbers_u8(pruned, pruned, 600, 900), 1);
        KP_CHECK_EQ(is_blank_page_u8(pruned, 600, 900), 1);
        free(pruned);

        kp_config_t cfg_fl;
        kp_config_default(&cfg_fl);
        cfg_fl.skip_blank_pages = 1;
        cfg_fl.prune_page_numbers = 1;
        kp_page_result_t res_fl;
        KP_CHECK_EQ(kp_process_page_u8(fl.px, 600, 900, &cfg_fl, 0, 0, &res_fl), 0);
        KP_CHECK_EQ(res_fl.n_screens, 0);
        KP_CHECK_EQ(res_fl.n_blanks_pruned, 1);
        kp_page_result_free(&res_fl);
        kp_canvas_free(&fl);

        /* Negative controls: solid decorative block & wide rule & edge-touching mark NOT pruned */
        kp_canvas_t nc1 = kp_canvas_new(600, 900, 255);
        kp_canvas_fill_rect(&nc1, 290, 830, 310, 845, 20); /* 100% solid square */
        uint8_t *p_nc = (uint8_t *)malloc(600u * 900u);
        KP_CHECK(p_nc != NULL);
        KP_CHECK_EQ(prune_page_numbers_u8(nc1.px, p_nc, 600, 900), 0);
        kp_canvas_free(&nc1);

        kp_canvas_t nc2 = kp_canvas_new(600, 900, 255);
        kp_canvas_fill_rect(&nc2, 270, 835, 330, 843, 20); /* wide decorative rule (aspect 7.5) */
        kp_canvas_fill_rect(&nc2, 272, 837, 328, 841, 255);
        KP_CHECK_EQ(prune_page_numbers_u8(nc2.px, p_nc, 600, 900), 0);
        kp_canvas_free(&nc2);

        kp_canvas_t nc3 = kp_canvas_new(600, 900, 255);
        kp_canvas_fill_rect(&nc3, 295, 886, 307, 900, 20); /* touches bottom edge y1 == h */
        kp_canvas_fill_rect(&nc3, 297, 888, 305, 898, 255);
        KP_CHECK_EQ(prune_page_numbers_u8(nc3.px, p_nc, 600, 900), 0);
        kp_canvas_free(&nc3);
        free(p_nc);
    }
}

static int oob_masked_region_det_cb(
    const uint8_t *gray, int w, int h, int rtl, int target_w, int target_h,
    int diagonal_panels, int split_wide_panels, void *user_ctx,
    kp_region_list_t *out_regions, int *out_bg
) {
    (void)gray; (void)rtl; (void)target_w; (void)target_h;
    (void)diagonal_panels; (void)split_wide_panels; (void)user_ctx;
    if (out_bg) *out_bg = 255;
    int32_t mw = w + 30;
    int32_t mh = h + 20;
    uint8_t *mk = (uint8_t *)malloc((size_t)mw * (size_t)mh);
    if (!mk) return -1;
    memset(mk, 255, (size_t)mw * (size_t)mh);
    int32_t reg9[9] = { -10, -5, w + 20, h + 15, 0, 0, 0, mw, mh };
    int rc = kp_region_list_build(out_regions, reg9, 1, NULL, 0, mk, mw * mh);
    free(mk);
    return rc;
}

static void test_c11_adversarial_memory_safety_and_ub_guards(void) {
    uint8_t img[64 * 64];
    memset(img, 200, sizeof(img));

    /* Degenerate empty trim boxes in kp_measure_trim_ink_lost_u8 never read OOB */
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(img, 64, 64, 0, 0, 0, 64, 255), 0);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(img, 64, 64, 64, 0, 64, 64, 0), 0);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(img, 64, 64, 0, 0, 64, 0, 255), 0);
    KP_CHECK_EQ(kp_measure_trim_ink_lost_u8(img, 64, 64, 0, 64, 64, 64, 0), 0);

    /* Out-of-range cut coords in kp_cut_slices_bubble_u8 never SEGV or signed-overflow */
    KP_CHECK_EQ(kp_cut_slices_bubble_u8(img, 64, 64, 0, -10, 5, 0, 64), 0);
    KP_CHECK_EQ(kp_cut_slices_bubble_u8(img, 64, 64, 0, 59, 74, 0, 64), 0);
    KP_CHECK_EQ(kp_cut_slices_bubble_u8(img, 64, 64, 1, -2147483647, 5, 0, 64), 0);

    /* Negative max_out / max_bytes & invalid dither_mode rejected cleanly */
    uint8_t tiny[32]; int tw = 0, th = 0;
    KP_CHECK_EQ(kp_render_canvas_to_page_u8(img, 64, 64, 64, 64, 1, 0, 1.0, 0.9f, 128.0f, NULL, 1, tiny, -1), -1);
    KP_CHECK_EQ(kp_render_canvas_to_page_u8(img, 64, 64, 64, 64, 1, 99, 1.0, 0.9f, 128.0f, NULL, 1, tiny, 32), -1);
    uint8_t valid_xtg[22 + 8 * 64];
    KP_CHECK(kp_render_canvas_to_page_u8(img, 64, 64, 64, 64, 1, 0, 1.0, 0.9f, 128.0f, NULL, 1, valid_xtg, (int)sizeof(valid_xtg)) > 0);
    KP_CHECK_EQ(kp_xtc_build_thumbnail_u8(valid_xtg, (int)sizeof(valid_xtg), 32, 0, tiny, -1, &tw, &th), -1);

    /* Negative poly_offset, NaN/Inf/huge scales, and INT_MAX gap in kp_compose_screen_u8 & kp_audit_overlap */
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

    /* INT_MIN lo_lim in shift_seam, NaN target_x, huge poly_xy, extreme folio coords */
    int sh = 0, cl = 0, cln = 0;
    (void)shift_seam_off_bubble_u8(img, 64, 64, 10, -2147483647 - 1, 2147483647, 1, &sh, &cl);
    KP_CHECK_EQ(find_best_vertical_seam_u8(img, 64, 64, nan(""), 50, 10, &cln), -1);
    KP_CHECK(find_best_vertical_seam_u8(img, 64, 64, 1e20, 50, 10, &cln) == 63);
    KP_CHECK_EQ(find_best_vertical_seam_u8(img, 64, 64, 1e100, 10, 50, &cln), 50);
    double huge_poly[6] = {-1e20, -1e20, 1e20, -1e20, 0.0, 1e20};
    KP_CHECK_EQ(kp_rasterize_poly_u8(huge_poly, 3, 0, 0, 16, 16, out64), 0);
    int ext_b5[10] = {0, -1000000000, 10, 1000000000, 100, 12, -1000000000, 20, 1000000000, 100};
    int par[2] = {0, 0};
    KP_CHECK_EQ(folio_cluster_bboxes(ext_b5, 2, 1000000000, par), -1);
    KP_CHECK_EQ(folio_cluster_bboxes(ext_b5, 2, KOMAPRESS_MAX_DIM, par), 0);

    /* Bit-exactness of integer folio rounding vs float round-half-even */
    for (int mh = 0; mh <= 200000; mh++) {
        int f60 = round_half_even_f_ref(0.60f * (float)mh);
        int f25 = round_half_even_f_ref(0.25f * (float)mh);
        int i60 = (3 * mh + 2) / 5;
        int q = mh / 4, r = mh % 4;
        int i25 = q + ((r > 2 || (r == 2 && (q & 1))) ? 1 : 0);
        if (f60 != i60 || f25 != i25) { KP_CHECK_MSG(0, "folio rounding mismatch at mh=%d", mh); break; }
    }

    /* Live ASan/UBSan/float-cast-overflow boundary & integer-overflow guards */
    {
        uint8_t *sentinel_ptr = (uint8_t *)(uintptr_t)0xdeadbeefu;
        uint64_t sentinel_sz = 99999ULL;
        const uint8_t *blobs1[1] = {valid_xtg};
        int sizes1[1] = {(int)sizeof(valid_xtg)};
        KP_CHECK_EQ(kp_xtc_build_mem(1, 64, 64, 1, "T", "A", "P", "en", 0, NULL, NULL, NULL, 0,
                                     blobs1, sizes1, NULL, 1, 1, 1, 1, 0, NULL, 0, 0,
                                     &sentinel_ptr, &sentinel_sz), -1);
        KP_CHECK(sentinel_ptr == NULL && sentinel_sz == 0ULL);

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

        kp_region_list_t rl_bad;
        memset(&rl_bad, 0x5A, sizeof(rl_bad));
        int32_t dummy9[9] = {0};
        KP_CHECK_EQ(kp_region_list_build(&rl_bad, dummy9, 119304648, NULL, 0, NULL, 0), -1);
        KP_CHECK(rl_bad.regions == NULL && rl_bad.count == 0);
        KP_CHECK_EQ(kp_region_list_build(&rl_bad, dummy9, 1, NULL, (1 << 21), NULL, 0), -1);

        int huge_ins[4] = {2147483647, 2147483647, 2147483647, 2147483647};
        KP_CHECK_EQ(kp_compose_screen_u8(img, 64, 64, &two_l, 2147483647, 1, ok_sc, 1, 1, 64, 64, 0, 255, 0, NULL, 0, out64), -1);
        KP_CHECK_EQ(kp_compose_screen_u8(img, 64, 64, &two_l, 0, 1, ok_sc, 1, 1, 64, 64, 0, 255, 0, huge_ins, 0, out64), 0);
        KP_CHECK_EQ(kp_footer_reserve_px(1, 2147483647, 0, 800), 200);

        int inv_box[4] = {100, 0, -2147483647 - 1, 64};
        float out_sc1[1] = {0.0f};
        KP_CHECK_EQ(estimate_panel_min_scales_c(img, 64, 64, inv_box, 1, 0.5f, 2.0f, 9.5f, out_sc1), 0);
        KP_CHECK_NEAR(out_sc1[0], 0.5f, 1e-6);
        KP_CHECK_EQ(estimate_panel_min_scales_c(img, 64, 64, inv_box, 5000, 0.5f, 2.0f, 9.5f, out_sc1), -1);

        int pg_boxes[8] = {-2147483647 - 1, 0, 32, 32, 0, 0, 32, 32};
        float pg_huge[2] = {1.0f, 1e30f};
        float pg_nan[2] = {1.0f, nanf("")};
        int neg_st[1] = {-1}, cnt1[1] = {1}, zero_st[1] = {0}, cnt2[1] = {2};
        double ms = 0.0, md = 0.0, mf = 0.0;
        KP_CHECK_EQ(kp_audit_packing_geometry(pg_boxes, pg_huge, neg_st, cnt1, 1, 64, 64, &ms, &md, &mf), -1);
        KP_CHECK_EQ(kp_audit_packing_geometry(pg_boxes, pg_nan, zero_st, cnt2, 1, 64, 64, &ms, &md, &mf), -1);
        KP_CHECK_EQ(kp_audit_packing_geometry(pg_boxes, pg_huge, zero_st, cnt2, 1, 64, 64, &ms, &md, &mf), 0);
        KP_CHECK(isfinite(ms) && isfinite(md) && isfinite(mf));

        uint8_t dark_img[64 * 64];
        memset(dark_img, 10, sizeof(dark_img));
        kp_region_list_t null_r = {NULL, 2, NULL, 0, NULL, 0};
        kp_region_list_t huge_r = {two_r, 2147483647, NULL, 0, NULL, 0};
        int bt = 0, bb = 0;
        KP_CHECK_EQ(kp_audit_overlap_conservation_u8(dark_img, 64, 64, &null_r, 255, &cov, &dpx, &dfr, &dmax), -1);
        KP_CHECK_EQ(kp_audit_overlap_conservation_u8(dark_img, 64, 64, &huge_r, 255, &cov, &dpx, &dfr, &dmax), -1);
        KP_CHECK_EQ(kp_audit_bubble_text_bisection_u8(dark_img, 64, 64, &null_r, &bt, &bb), -1);
        KP_CHECK_EQ(kp_audit_bubble_text_bisection_u8(dark_img, 64, 64, &huge_r, &bt, &bb), -1);

        kp_screen_audit_t sa;
        KP_CHECK_EQ(kp_audit_rendered_screen_u8(img, img, img, 64, 64, 255, 2147483647, huge_ins, &sa), 0);
        int ext_drop[4] = {-2147483647 - 1, -2147483647 - 1, 2147483647, 2147483647};
        int out4[4] = {0};
        KP_CHECK_EQ(kp_audit_detached_dropped_ink_u8(img, 64, 64, ext_drop, 1, 255, out4), 0);
        int ext_ord[8] = {0, 2147483647, 2147483647, 2147483647, -2147483647 - 1, 0, 10, 10};
        int inv = 0, mir = 0;
        KP_CHECK_EQ(kp_audit_reading_order_u8(ext_ord, 2, 64, 64, 1, &inv, &mir), 0);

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

        int dummy_box4[4] = {0, 0, 16, 16};
        int und3[3] = {0};
        double wf = 0.0;
        int flg = 0;
        KP_CHECK_EQ(kp_audit_reading_order_u8(dummy_box4, 5000, 64, 64, 1, &inv, &mir), -1);
        KP_CHECK_EQ(kp_audit_detached_dropped_ink_u8(img, 64, 64, dummy_box4, 5000, 255, out4), -1);
        KP_CHECK_EQ(kp_audit_per_box_undersplit_u8(img, 64, 64, dummy_box4, 5000, 255, und3), -1);
        KP_CHECK_EQ(kp_audit_box_empty_margin_u8(img, 64, 64, dummy_box4, 5000, 255, &wf, &flg), -1);

        /* OOB masked region from custom detector MUST clamp safely in kp_audit_page_with_detector_u8 (no ASan OOB!) */
        kp_canvas_t oob_c = kp_canvas_new(200, 260, 255);
        kp_canvas_draw_panel(&oob_c, 20, 20, 180, 240, 4, 150, 12);
        kp_config_t cfg_oob;
        kp_config_default(&cfg_oob);
        kp_page_audit_t rep_oob[2];
        KP_CHECK_EQ(kp_audit_page_with_detector_u8(
            oob_c.px, oob_c.w, oob_c.h, &cfg_oob, 0, 0,
            oob_masked_region_det_cb, NULL, rep_oob, 2
        ), 1);
        KP_CHECK_EQ(rep_oob[0].n_boxes, 1);
        kp_canvas_free(&oob_c);
    }
}

static void test_cache_signature_folio_and_hybrid_collapse_guard(void) {
    /* 1) kp_config_cache_signature includes progress_bar_skip_cover & embed_thumbnail,
     *    handles NaN deterministically, and returns -1 on tight buffer instead of silently truncating */
    kp_config_t c1, c2;
    kp_config_default(&c1);
    c2 = c1;
    char s1[256], s2[256], s3[256];
    KP_CHECK(kp_config_cache_signature(&c1, s1, (int)sizeof(s1)) > 0);
    KP_CHECK(strncmp(s1, "kp13:", 5) == 0);
    c2.progress_bar_skip_cover = !c1.progress_bar_skip_cover;
    KP_CHECK(kp_config_cache_signature(&c2, s2, (int)sizeof(s2)) > 0);
    KP_CHECK(strcmp(s1, s2) != 0);
    c2 = c1;
    c2.embed_thumbnail = !c1.embed_thumbnail;
    KP_CHECK(kp_config_cache_signature(&c2, s3, (int)sizeof(s3)) > 0);
    KP_CHECK(strcmp(s1, s3) != 0);
    c2 = c1;
    c2.gamma = NAN;
    KP_CHECK(kp_config_cache_signature(&c2, s2, (int)sizeof(s2)) > 0);
    KP_CHECK(strstr(s2, "NaN") != NULL);
    KP_CHECK_EQ(kp_config_cache_signature(&c1, s1, 20), -1); /* buffer too small -> fails closed */

    /* 2) kp_audit_folio_u8 initializes all outputs cleanly even on tiny height (th < 12 -> bh_bot <= 0) */
    uint8_t g10[64 * 10];
    memset(g10, 255, sizeof(g10));
    int ppx = -99, fpr = -99, surv = -99;
    KP_CHECK_EQ(kp_audit_folio_u8(g10, g10, 64, 10, g10, 64, 10, &ppx, &fpr, &surv), 0);
    KP_CHECK_EQ(ppx, 0);
    KP_CHECK_EQ(fpr, 0);
    KP_CHECK_EQ(surv, 0);

    /* 2b) kp_audit_packing_geometry uses exact union area on overlapping uniform-scale composite screens
     *     (no double-counting overlap inflation: 400*540 / (552*768) = 0.5095, NOT 0.7926!) */
    {
        const int ov_boxes[8] = { 0, 0, 400, 420, 0, 120, 400, 540 };
        const float ov_sc[2] = { 1.0f, 1.0f };
        const int st[1] = { 0 }, cnt[1] = { 2 };
        double m_sc = 0.0, m_disp = 0.0, m_fill = 0.0;
        KP_CHECK_EQ(kp_audit_packing_geometry(ov_boxes, ov_sc, st, cnt, 1, 552, 768, &m_sc, &m_disp, &m_fill), 0);
        KP_CHECK_NEAR(m_fill, 216000.0 / (552.0 * 768.0), 0.002);
        KP_CHECK_NEAR(m_disp, 1.0, 1e-6);

        /* Extreme int32 overlapping boxes (INT_MIN..INT_MAX) MUST have zero int32/int64 overflow UB! */
        const int ext_ov[8] = { -2147483647 - 1, -2147483647 - 1, 2147483647, 2147483647, 0, 0, 100, 100 };
        const float ext_sc[2] = { 1e-6f, 1e-6f };
        KP_CHECK_EQ(kp_audit_packing_geometry(ext_ov, ext_sc, st, cnt, 1, 800, 1200, &m_sc, &m_disp, &m_fill), 0);
        KP_CHECK(isfinite(m_fill) && m_fill > 0.0);
    }

    /* 3) kp_hybrid_arbitrate_u8 MUST NOT collapse multi-panel neural output to whole-page (count==1)
     *    over a minor empty-margin nit (ml_sc < 20), while negative control with severe defect (bisected
     *    bubble / massive dropped ink, ml_sc >= 20) STILL falls back cleanly! */
    {
        /* Create a 2-panel page with a dark diagonal artwork bridge (so clean_gutters returns count == 1)
         * and a minor 8.2% empty top strip (36px / 440px -> ml_sc ~ 12.3 < 20.0, while whole page has
         * 36px / 900px = 4.0% < 5.5% -> sym_sc == 0.0!). */
        const int W = 600, H = 900;
        kp_canvas_t pg = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&pg, 20, 36, 580, 420, 4, 165, 16);
        kp_canvas_draw_panel(&pg, 20, 460, 580, 880, 4, 165, 16);
        /* Thick diagonal art band (width=160, height=140) crossing y=440 so clean_gutters stays 1 box */
        for (int k = 0; k < 140; k++) {
            int bx = 220 + k, by = 370 + k;
            kp_canvas_fill_rect(&pg, bx, by, bx + 40, by + 12, 18);
        }
        /* Neural boxes cover both panels cleanly; Panel 0 has 36px (8.2%) empty top margin -> minor nit */
        int32_t ml_minor[18] = {
            0, 0, W, 440, 0, 0, -1, 0, 0,
            0, 440, W, H, 0, 0, -1, 0, 0,
        };
        kp_region_list_t ml_ok = {0}, out_ok = {0};
        KP_CHECK_EQ(kp_region_list_build(&ml_ok, ml_minor, 2, NULL, 0, NULL, 0), 0);
        int bg = 255;
        KP_CHECK_EQ(kp_hybrid_arbitrate_u8(pg.px, W, H, &ml_ok, 255, 1, 552, 768, 1, 1, &out_ok, &bg), 0);
        KP_CHECK_EQ(out_ok.count, 2); /* Minor margin nit MUST NOT collapse to whole-page! */
        kp_region_list_free(&ml_ok);
        kp_region_list_free(&out_ok);

        /* Negative control: severely defective neural boxes that drop the entire bottom panel (> 100k ink!)
         * -> ml_sc >> 20, MUST collapse to lossless whole page (count == 1)! */
        int32_t ml_bad[18] = {
            0, 80, 290, 420, 0, 0, -1, 0, 0,
            290, 80, W, 420, 0, 0, -1, 0, 0,
        };
        kp_region_list_t ml_drop = {0}, out_drop = {0};
        KP_CHECK_EQ(kp_region_list_build(&ml_drop, ml_bad, 2, NULL, 0, NULL, 0), 0);
        KP_CHECK_EQ(kp_hybrid_arbitrate_u8(pg.px, W, H, &ml_drop, 255, 1, 552, 768, 1, 1, &out_drop, &bg), 0);
        KP_CHECK_EQ(out_drop.count, 1); /* Severe dropped ink MUST fall back to lossless whole-page! */
        kp_region_list_free(&ml_drop);
        kp_region_list_free(&out_drop);
        kp_canvas_free(&pg);
    }

    /* 4) progress_bar_skip_cover == 1 honors zero footer reserve on cover pages (is_cover == 1) */
    {
        kp_canvas_t cov = kp_canvas_new(600, 900, 255);
        kp_canvas_draw_panel(&cov, 20, 20, 580, 880, 4, 150, 16);
        kp_config_t c_skip, c_noskip;
        kp_config_default(&c_skip);
        c_skip.layout_mode = 2; /* whole */
        c_skip.progress_bar = 1;
        c_skip.progress_bar_height = 20;
        c_skip.progress_bar_skip_cover = 1;
        c_noskip = c_skip;
        c_noskip.progress_bar_skip_cover = 0;
        kp_page_result_t r_skip = {0}, r_noskip = {0};
        KP_CHECK_EQ(kp_process_page_u8(cov.px, cov.w, cov.h, &c_skip, 1, 0, &r_skip), 0);
        KP_CHECK_EQ(kp_process_page_u8(cov.px, cov.w, cov.h, &c_noskip, 1, 0, &r_noskip), 0);
        KP_CHECK_EQ(r_skip.n_screens, 1);
        KP_CHECK_EQ(r_noskip.n_screens, 1);
        /* Cover with skip_cover=1 uses full height, producing strictly different pixels near bottom than skip_cover=0 */
        KP_CHECK_EQ(r_skip.canvases_len, r_noskip.canvases_len);
        KP_CHECK(memcmp(r_skip.canvases_u8, r_noskip.canvases_u8, (size_t)r_skip.canvases_len) != 0);
        kp_page_result_free(&r_skip);
        kp_page_result_free(&r_noskip);
        kp_canvas_free(&cov);
    }
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_audit_all_10_orthogonal_metrics_and_pipeline);
    KP_RUN_TEST(test_domain_trim_order_and_packing_invariants);
    KP_RUN_TEST(test_photometry_trim_folio_and_spread_regressions);
    KP_RUN_TEST(test_audit_all_remaining_failure_injections_and_pipeline_modes);
    KP_RUN_TEST(test_c11_adversarial_memory_safety_and_ub_guards);
    KP_RUN_TEST(test_cache_signature_folio_and_hybrid_collapse_guard);
    return kp_test_summary("test_audit_and_regress");
}
