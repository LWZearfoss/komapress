#include "komapress.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <math.h>

static void test_geom_clusters_and_scanline_partition(void) {
    uint8_t m[16] = {0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 1, 1};
    int spans[16] = {0};
    int nc = kp_cluster_indices_u8(m, 16, 2, spans, 8);
    KP_CHECK_EQ(nc, 2);
    KP_CHECK_EQ(spans[0], 1); KP_CHECK_EQ(spans[1], 9);
    KP_CHECK_EQ(spans[2], 12); KP_CHECK_EQ(spans[3], 16);

    /* Exact zero-overlap, zero-crack scanline partition of a 100x100 square split along x = y */
    double p1[6] = {0.0, 0.0, 100.0, 0.0, 100.0, 100.0};
    double p2[6] = {0.0, 0.0, 100.0, 100.0, 0.0, 100.0};
    uint8_t m1[10000], m2[10000];
    KP_CHECK_EQ(kp_rasterize_poly_u8(p1, 3, 0, 0, 100, 100, m1), 0);
    KP_CHECK_EQ(kp_rasterize_poly_u8(p2, 3, 0, 0, 100, 100, m2), 0);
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

    /* Yellowed newsprint (paper=175, ink=30) & lifted-black dark page (paper=52, ink=215) deskew + D1 symmetry */
    kp_canvas_t yel = kp_canvas_new(700, 1000, 175);
    kp_canvas_t yel_sk = kp_canvas_new(700, 1000, 175);
    kp_canvas_t lft = kp_canvas_new(700, 1000, 52);
    kp_canvas_t lft_sk = kp_canvas_new(700, 1000, 52);
    for (int r = 0; r < 4; r++) {
        kp_canvas_draw_panel(&yel, 40, 40 + r * 235, 660, 250 + r * 235, 4, 115, 30);
        kp_canvas_draw_panel(&lft, 40, 40 + r * 235, 660, 250 + r * 235, 4, 130, 215);
    }
    KP_CHECK_EQ(rotate_small_angle_u8(yel.px, 700, 1000, yel_sk.px, 700, 1000, (float)cos(rad), (float)sin(rad), 175), 0);
    KP_CHECK_EQ(rotate_small_angle_u8(lft.px, 700, 1000, lft_sk.px, 700, 1000, (float)cos(rad), (float)sin(rad), 52), 0);
    double ang_yel = 99.0, ang_yel_m = 99.0, ang_lft = 99.0;
    KP_CHECK_EQ(estimate_skew_angle_u8(yel_sk.px, 700, 1000, &ang_yel), 0);
    KP_CHECK_EQ(estimate_skew_angle_u8(lft_sk.px, 700, 1000, &ang_lft), 0);
    KP_CHECK(fabs(ang_yel + 2.0) <= 0.45);
    KP_CHECK(fabs(ang_lft + 2.0) <= 0.45);
    kp_canvas_t yel_m = kp_canvas_mirror_x(&yel_sk);
    KP_CHECK_EQ(estimate_skew_angle_u8(yel_m.px, 700, 1000, &ang_yel_m), 0);
    KP_CHECK_NEAR(ang_yel_m, -ang_yel, 1e-9); /* Exact D1 mirror skew antisymmetry */
    /* Fractional-angle D1 mirror sweep (catches ascending-loop -0.10 deg fine tie-break bias!) */
    static const double frac_degs[4] = { 2.15, 2.65, 3.15, 3.65 };
    for (int fi = 0; fi < 4; fi++) {
        double frad = frac_degs[fi] * 3.14159265358979323846 / 180.0;
        kp_canvas_t fsk = kp_canvas_new(700, 1000, 255);
        KP_CHECK_EQ(rotate_small_angle_u8(pg.px, 700, 1000, fsk.px, 700, 1000, (float)cos(frad), (float)sin(frad), 255), 0);
        kp_canvas_t fsk_m = kp_canvas_mirror_x(&fsk);
        double fa1 = 99.0, fa2 = 99.0;
        KP_CHECK_EQ(estimate_skew_angle_u8(fsk.px, 700, 1000, &fa1), 0);
        KP_CHECK_EQ(estimate_skew_angle_u8(fsk_m.px, 700, 1000, &fa2), 0);
        KP_CHECK(fabs(fa1 + frac_degs[fi]) <= 0.45);
        KP_CHECK_NEAR(fa2, -fa1, 1e-12);
        kp_canvas_free(&fsk);
        kp_canvas_free(&fsk_m);
    }
    kp_canvas_free(&yel); kp_canvas_free(&yel_sk); kp_canvas_free(&yel_m);
    kp_canvas_free(&lft); kp_canvas_free(&lft_sk);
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

    /* 2) Vertical exclamation mark '!' in side margin MUST NOT be pruned */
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

/* Draw crisp synthetic upright Latin uppercase glyph (8x14, strong left-stem asymmetry on E/F/L/P/R/B/D)
 * into a temporary horizontal line buffer for rotated outer-margin footnote regression tests. */
static void draw_syn_glyph(uint8_t *buf, int bw, int bh, int gx, int gy, char ch) {
    (void)bh;
    int s = 2;
    /* Helper lambda via inline loops: 10x16 glyph cell */
    if (ch == 'E' || ch == 'F' || ch == 'L' || ch == 'P' || ch == 'R' || ch == 'B' || ch == 'D') {
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < s; x++)
                buf[(gy + y) * bw + (gx + x)] = 15;
    }
    if (ch == 'E' || ch == 'F' || ch == 'P' || ch == 'R' || ch == 'B' || ch == 'D') {
        for (int y = 0; y < s; y++)
            for (int x = 0; x < 9; x++)
                buf[(gy + y) * bw + (gx + x)] = 15;
    }
    if (ch == 'E' || ch == 'F' || ch == 'P' || ch == 'R' || ch == 'B') {
        for (int y = 7; y < 7 + s; y++)
            for (int x = 0; x < 8; x++)
                buf[(gy + y) * bw + (gx + x)] = 15;
    }
    if (ch == 'E' || ch == 'L' || ch == 'B' || ch == 'D') {
        for (int y = 14; y < 16; y++)
            for (int x = 0; x < 9; x++)
                buf[(gy + y) * bw + (gx + x)] = 15;
    }
    if (ch == 'P' || ch == 'R' || ch == 'B') {
        for (int y = 0; y < 9; y++)
            for (int x = 8; x < 10; x++)
                buf[(gy + y) * bw + (gx + x)] = 15;
    }
    if (ch == 'B' || ch == 'D') {
        for (int y = (ch == 'B' ? 7 : 2); y < 15; y++)
            for (int x = 8; x < 10; x++)
                buf[(gy + y) * bw + (gx + x)] = 15;
    }
    if (ch == 'R') {
        for (int k = 0; k < 7; k++) {
            buf[(gy + 9 + k) * bw + (gx + 3 + k)] = 15;
            buf[(gy + 9 + k) * bw + (gx + 4 + k)] = 15;
        }
    }
    if (ch == '.') {
        for (int y = 13; y < 16; y++)
            for (int x = 1; x < 4; x++)
                buf[(gy + y) * bw + (gx + x)] = 15;
    }
}

static void draw_rotated_margin_note(
    kp_canvas_t *pg, int dst_x, int dst_y, const char *line1, const char *line2, int make_ccw
) {
    int n1 = (int)strlen(line1);
    int n2 = line2 ? (int)strlen(line2) : 0;
    int max_n = (n1 > n2) ? n1 : n2;
    int hw = max_n * 13 + 8;
    int hh = line2 ? 42 : 20;
    uint8_t *hb = (uint8_t *)malloc((size_t)hw * (size_t)hh);
    uint8_t *rb = (uint8_t *)malloc((size_t)hw * (size_t)hh);
    KP_CHECK(hb != NULL && rb != NULL);
    memset(hb, 255, (size_t)hw * (size_t)hh);
    for (int i = 0; i < n1; i++) {
        if (line1[i] != ' ') draw_syn_glyph(hb, hw, hh, 4 + i * 13, 2, line1[i]);
    }
    if (line2) {
        for (int i = 0; i < n2; i++) {
            if (line2[i] != ' ') draw_syn_glyph(hb, hw, hh, 4 + i * 13, 24, line2[i]);
        }
    }
    /* make_ccw == 1 -> rotate 90 CCW (needs rot_dir=1 CW to restore upright)
     * make_ccw == 0 -> rotate 90 CW  (needs rot_dir=2 CCW to restore upright) */
    KP_CHECK_EQ(rotate_u8_90(hb, hw, hh, make_ccw ? 2 : 1, rb), 0);
    int rw = hh, rh = hw;
    for (int y = 0; y < rh; y++) {
        if (dst_y + y < 0 || dst_y + y >= pg->h) continue;
        for (int x = 0; x < rw; x++) {
            if (dst_x + x < 0 || dst_x + x >= pg->w) continue;
            if (rb[y * rw + x] < 250) {
                pg->px[(dst_y + y) * pg->w + (dst_x + x)] = rb[y * rw + x];
            }
        }
    }
    free(hb);
    free(rb);
}

static void test_margin_note_extraction_rotation_reflow_and_negatives(void) {
    const int W = 1200, H = 1700;
    const char *l1 = "ERFLBDP EFRBLDP ERFLBDP EFRBLDP ERFLBDP EFRBLDP";
    const char *l2 = "RLFEPBD RLFEPBD RLFEPBD RLFEPBD RLFEPBD.";

    /* 1) Left-margin 90-CCW 2-line footnote spanning middle+bottom left panels:
     *    must extract with rot_dir=1 (CW), erase cleanly without touching 2px-away panel border,
     *    preserve reading order & full-width layout, and emit a crisp reflowed horizontal note card! */
    kp_canvas_t p1 = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&p1, 510, 40, 1120, 430, 4, 210, 15);
    kp_canvas_draw_panel(&p1, 118, 90, 490, 430, 4, 210, 15);
    kp_canvas_draw_panel(&p1, 670, 460, 1120, 1020, 4, 210, 15);
    kp_canvas_draw_panel(&p1, 118, 460, 650, 700, 4, 210, 15);
    kp_canvas_draw_panel(&p1, 118, 725, 650, 1020, 4, 210, 15);
    kp_canvas_draw_panel(&p1, 670, 1050, 1120, 1620, 4, 210, 15);
    kp_canvas_draw_panel(&p1, 118, 1050, 650, 1620, 4, 210, 15);
    /* Place 42px-wide 2-line 90-CCW footnote at x=73..115 (only 3px moat from panel border x=118!) */
    draw_rotated_margin_note(&p1, 73, 520, l1, l2, 1);

    uint8_t *cleaned = (uint8_t *)malloc((size_t)W * (size_t)H);
    KP_CHECK(cleaned != NULL);
    int notes[4 * 6] = {0};
    int nn = kp_extract_margin_notes_u8(p1.px, cleaned, W, H, notes, 4);
    KP_CHECK_EQ(nn, 1);
    KP_CHECK_EQ(notes[4], 0); /* left margin */
    KP_CHECK_EQ(notes[5], 1); /* rot_dir == 1 (CW restores upright!) */
    KP_CHECK(notes[0] >= 70 && notes[2] <= 117);
    /* Erased on cleaned page, while adjacent panel border at x=118 is 100% intact! */
    int rem_ink = 0;
    for (int y = notes[1]; y < notes[3]; y++) {
        for (int x = notes[0]; x < notes[2]; x++) {
            if (cleaned[y * W + x] < 128) rem_ink++;
        }
    }
    KP_CHECK_EQ(rem_ink, 0);
    KP_CHECK(cleaned[800 * W + 119] <= 20);

    /* Reflow card composition produces crisp bordered non-blank screen respecting EEGO A4 insets */
    int ins[4] = {24, 8, 16, 8};
    uint8_t *card = (uint8_t *)malloc(552u * 768u);
    KP_CHECK(card != NULL);
    KP_CHECK_EQ(kp_compose_margin_note_screen_u8(
        p1.px, W, H, notes[0], notes[1], notes[2], notes[3], notes[5],
        552, 768, 255, 20, ins, card), 0);
    int card_ink = 0;
    for (int y = 0; y < 768; y++) {
        for (int x = 0; x < 552; x++) {
            if (card[y * 552 + x] < 180) card_ink++;
        }
    }
    KP_CHECK(card_ink > 1500 && card_ink < 120000);
    /* Bezel inset rows [0..24) must stay completely clean paper */
    for (int y = 0; y < 24; y++)
        for (int x = 0; x < 552; x++)
            KP_CHECK_EQ(card[y * 552 + x], 255);

    /* End-to-end kp_process_page_u8 must emit panel screens + extracted note card with zero error */
    kp_config_t cfg;
    kp_config_default(&cfg);
    kp_device_preset_t pr;
    KP_CHECK_EQ(kp_get_device_preset("eego-a4", &pr), 0);
    cfg.width = pr.width; cfg.height = pr.height;
    memcpy(cfg.bezel_insets, pr.bezel_insets, sizeof(cfg.bezel_insets));
    cfg.footer_corner_pad = pr.footer_corner_pad;
    kp_page_result_t pres;
    KP_CHECK_EQ(kp_process_page_u8(p1.px, W, H, &cfg, 0, 0, &pres), 0);
    KP_CHECK(pres.n_screens >= 4);
    kp_page_result_free(&pres);

    /* 2) Left-margin 90-CW single-line vertical note -> rot_dir=2 (CCW restores upright) */
    kp_canvas_t p2 = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&p2, 140, 60, 1120, 800, 4, 210, 15);
    kp_canvas_draw_panel(&p2, 140, 840, 1120, 1620, 4, 210, 15);
    draw_rotated_margin_note(&p2, 85, 220, l1, NULL, 0);
    nn = kp_extract_margin_notes_u8(p2.px, NULL, W, H, notes, 4);
    KP_CHECK_EQ(nn, 1);
    KP_CHECK_EQ(notes[4], 0);
    KP_CHECK_EQ(notes[5], 2); /* rot_dir == 2 (CCW restores upright!) */

    /* 3) Right-margin 90-CCW single-line vertical note -> side=1, rot_dir=1 (CW restores upright) */
    kp_canvas_t p3 = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&p3, 80, 60, 1060, 800, 4, 210, 15);
    kp_canvas_draw_panel(&p3, 80, 840, 1060, 1620, 4, 210, 15);
    draw_rotated_margin_note(&p3, 1090, 650, l1, NULL, 1);
    nn = kp_extract_margin_notes_u8(p3.px, NULL, W, H, notes, 4);
    KP_CHECK_EQ(nn, 1);
    KP_CHECK_EQ(notes[4], 1);
    KP_CHECK_EQ(notes[5], 1);

    /* 4) NEGATIVE: Upright vertically stacked letters ("C H A P T E R") MUST NOT be extracted */
    kp_canvas_t neg_up = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&neg_up, 150, 60, 1120, 1620, 4, 210, 15);
    for (int i = 0; i < 18; i++) {
        draw_syn_glyph(neg_up.px, W, H, 70, 140 + i * 48, "ERFLBDP"[i % 7]);
    }
    KP_CHECK_EQ(kp_extract_margin_notes_u8(neg_up.px, NULL, W, H, notes, 4), 0);

    /* 5) NEGATIVE: Protruding narration caption box border MUST NOT be extracted */
    kp_canvas_t neg_box = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&neg_box, 100, 60, 1060, 1620, 4, 210, 15);
    kp_canvas_draw_panel(&neg_box, 920, 120, 1120, 520, 4, 255, 15);
    KP_CHECK_EQ(kp_extract_margin_notes_u8(neg_box.px, NULL, W, H, notes, 4), 0);

    /* 6) NEGATIVE: Dark-background margin page MUST NOT false-trigger */
    kp_canvas_t neg_dark = kp_canvas_new(W, H, 10);
    kp_canvas_draw_panel(&neg_dark, 150, 60, 1120, 1620, 4, 60, 240);
    KP_CHECK_EQ(kp_extract_margin_notes_u8(neg_dark.px, NULL, W, H, notes, 4), 0);

    /* 7) NEGATIVE: Full-bleed screentone/halftone panel reaching x=0 without vertical moat MUST NOT false-trigger */
    kp_canvas_t neg_tone = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&neg_tone, 40, 820, 1120, 1620, 4, 210, 15);
    for (int y = 16; y < 520; y += 6) {
        for (int x = 0; x < 1120; x += 6) {
            kp_canvas_fill_rect(&neg_tone, x, y, x + 3, y + 2, 130);
        }
    }
    KP_CHECK_EQ(kp_extract_margin_notes_u8(neg_tone.px, NULL, W, H, notes, 4), 0);

    free(card);
    free(cleaned);
    kp_canvas_free(&p1);
    kp_canvas_free(&p2);
    kp_canvas_free(&p3);
    kp_canvas_free(&neg_up);
    kp_canvas_free(&neg_box);
    kp_canvas_free(&neg_dark);
    kp_canvas_free(&neg_tone);
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_geom_clusters_and_scanline_partition);
    KP_RUN_TEST(test_rotate90_and_skew_estimation);
    KP_RUN_TEST(test_spread_split_and_bubble_avoidance);
    KP_RUN_TEST(test_folio_pruning_precision_and_recall);
    KP_RUN_TEST(test_margin_note_extraction_rotation_reflow_and_negatives);
    return kp_test_summary("test_preprocess");
}
