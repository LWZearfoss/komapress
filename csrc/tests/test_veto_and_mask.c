/* =========================================================================
 * Native C11 Unit & Regression Tests for L3 Cut Vetoes & 2D Region Masking
 * (csrc/kp_veto.c, csrc/kp_masking.c)
 * ========================================================================= */

#include "komapress.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <stdlib.h>
#include <string.h>

static void draw_text_block(kp_canvas_t *c, int x0, int y0, int cols, int rows) {
    for (int r = 0; r < rows; r++) {
        for (int col = 0; col < cols; col++) {
            int gx = x0 + col * 14;
            int gy = y0 + r * 20;
            kp_canvas_draw_rect_border(c, gx, gy, gx + 9, gy + 14, 2, 15);
            kp_canvas_fill_rect(c, gx + 2, gy + 7, gx + 7, gy + 9, 15);
        }
    }
}

static void test_cut_veto_modes(void) {
    /* 1) Clean white gutter between two ruled panels -> NOT vetoed */
    kp_canvas_t clean = kp_canvas_new(600, 800, 255);
    KP_CHECK(clean.px != NULL);
    kp_canvas_draw_panel(&clean, 40, 40, 290, 760, 4, 200, 15);
    kp_canvas_draw_panel(&clean, 310, 40, 560, 760, 4, 200, 15);
    KP_CHECK_EQ(cut_slices_speech_bubble_u8(clean.px, clean.w, clean.h, 1, 291, 309, 40, 760, 0, 1, -1), 0);
    kp_canvas_free(&clean);

    /* 2) Mode 2: overhanging speech bubble across vertical gutter even when closed panel borders
     *    span 68% of the column height -> MUST be vetoed! */
    kp_canvas_t m2 = kp_canvas_new(600, 800, 255);
    KP_CHECK(m2.px != NULL);
    kp_canvas_fill_rect(&m2, 290, 240, 294, 780, 15);
    kp_canvas_fill_rect(&m2, 306, 240, 310, 780, 15);
    kp_canvas_fill_rect(&m2, 240, 40, 360, 44, 15);
    kp_canvas_fill_rect(&m2, 240, 196, 360, 200, 15);
    for (int y = 70; y < 170; y += 14) {
        kp_canvas_fill_rect(&m2, 260, y, 288, y + 6, 15);
        kp_canvas_fill_rect(&m2, 312, y, 340, y + 6, 15);
    }
    KP_CHECK_EQ(cut_slices_speech_bubble_u8(m2.px, m2.w, m2.h, 1, 294, 306, 0, 800, 0, 1, -1), 1);
    kp_canvas_free(&m2);

    /* 3) Dual-edge unbroken box-frame veto: single boxed panel with white interior + dark scene */
    kp_canvas_t box = kp_canvas_new(900, 420, 255);
    KP_CHECK(box.px != NULL);
    kp_canvas_draw_rect_border(&box, 40, 40, 860, 380, 2, 10);
    kp_canvas_fill_rect(&box, 280, 42, 858, 378, 50);
    draw_text_block(&box, 90, 130, 5, 4);
    KP_CHECK_EQ(cut_slices_speech_bubble_u8(box.px, box.w, box.h, 1, 252, 274, 40, 381, 0, 1, -1), 1);
    kp_canvas_free(&box);

    /* 4) Mode 1c: white-on-black text inside a black gutter -> MUST be vetoed! */
    kp_canvas_t dark_b = kp_canvas_new(600, 400, 15);
    KP_CHECK(dark_b.px != NULL);
    for (int r = 166; r <= 228; r += 16) {
        for (int x = 220; x < 380; x += 12) {
            kp_canvas_fill_rect(&dark_b, x, r, x + 5, r + 10, 245);
        }
    }
    KP_CHECK_EQ(cut_slices_speech_bubble_u8(dark_b.px, dark_b.w, dark_b.h, 0, 194, 206, 0, 600, 0, 1, -1), 1);
    kp_canvas_free(&dark_b);

    /* 5) Mode 2b: borderless floating text block across narrow white inter-line gap */
    kp_canvas_t fl = kp_canvas_new(600, 400, 255);
    KP_CHECK(fl.px != NULL);
    draw_text_block(&fl, 220, 150, 7, 2); /* ends at y=184 */
    draw_text_block(&fl, 220, 190, 7, 2); /* starts at y=190 -> 6px white inter-line gap [184, 190) */
    int fl_hit = cut_slices_speech_bubble_u8(fl.px, fl.w, fl.h, 0, 184, 190, 0, 600, 0, 1, -1);
    kp_canvas_free(&fl);
    KP_CHECK_EQ(fl_hit, 1);
}

static void test_noisy_seam_footnote_and_slivers(void) {
    /* 1) choose_noisy_gutter_seam_u8: Case A open-frame overhang backed by opposite solid wall */
    int len = 400, cols = 300;
    uint8_t *ds = (uint8_t *)calloc((size_t)len * (size_t)cols, 1u);
    int *prof = (int *)calloc((size_t)len, sizeof(int));
    KP_CHECK(ds != NULL && prof != NULL);
    /* Solid wall on the 'e' side (rows 210..213 across x=80..220) */
    for (int r = 210; r < 214; r++) {
        for (int c = 80; c < 220; c++) ds[r * cols + c] = 1;
    }
    /* Open-frame overhanging bubble attached strictly on 's' side (sparse stroke wall <=32%, continuous across s=190) */
    for (int r = 184; r < 208; r++) {
        ds[r * cols + 120] = 1; ds[r * cols + 121] = 1;
        ds[r * cols + 168] = 1; ds[r * cols + 169] = 1;
    }
    for (int c = 120; c < 170; c++) { ds[206 * cols + c] = 1; ds[207 * cols + c] = 1; }
    for (int r = 190; r < 210; r++) prof[r] = 4;
    int seam = choose_noisy_gutter_seam_u8(ds, len, cols, prof, 190, 210, len, 0, 1);
    free(ds);
    free(prof);
    KP_CHECK_EQ(seam, 210);

    /* D1 mirror equivariance on tied vertical seam runs */
    int vprof[100];
    for (int i = 0; i < 100; i++) vprof[i] = 10;
    for (int i = 22; i < 26; i++) vprof[i] = 0;
    for (int i = 34; i < 38; i++) vprof[i] = 0;
    int s_rtl = choose_noisy_gutter_seam_u8(NULL, 0, 0, vprof, 20, 40, 100, 1, 1);
    int vprof_m[100];
    for (int i = 0; i < 100; i++) vprof_m[i] = vprof[99 - i];
    int s_ltr = choose_noisy_gutter_seam_u8(NULL, 0, 0, vprof_m, 60, 80, 100, 1, 0);
    KP_CHECK_EQ(100 - s_rtl, s_ltr);

    /* 2) trim_box_detached_edge_slivers_u8: trims outer scanner hairline, preserves crisp panel frame */
    kp_canvas_t slv = kp_canvas_new(600, 800, 255);
    KP_CHECK(slv.px != NULL);
    for (int y = 100; y < 180; y += 6) slv.px[y * 600 + 0] = 120;
    kp_canvas_draw_panel(&slv, 62, 60, 560, 740, 4, 180, 15);
    uint8_t *cu = (uint8_t *)malloc((size_t)(600 * 800));
    KP_CHECK(cu != NULL);
    for (int i = 0; i < 600 * 800; i++) cu[i] = (slv.px[i] < 245) ? 1u : 0u;
    int in_b[4] = {0, 60, 560, 740}, out_b[4] = {0};
    KP_CHECK_EQ(trim_box_detached_edge_slivers_u8(slv.px, cu, 600, 800, in_b, out_b), 0);
    KP_CHECK(out_b[0] >= 60);
    free(cu);
    kp_canvas_free(&slv);

    /* Open-top panel with crisp continuous 2px top border at y=0..2 MUST NOT be stripped */
    kp_canvas_t ot = kp_canvas_new(300, 600, 255);
    KP_CHECK(ot.px != NULL);
    kp_canvas_fill_rect(&ot, 0, 0, 300, 2, 10);
    kp_canvas_fill_rect(&ot, 20, 80, 280, 580, 180);
    uint8_t *cu2 = (uint8_t *)malloc((size_t)(300 * 600));
    KP_CHECK(cu2 != NULL);
    for (int i = 0; i < 300 * 600; i++) cu2[i] = (ot.px[i] < 245) ? 1u : 0u;
    int in_b2[4] = {0, 0, 300, 600}, out_b2[4] = {0};
    KP_CHECK_EQ(trim_box_detached_edge_slivers_u8(ot.px, cu2, 300, 600, in_b2, out_b2), 0);
    KP_CHECK_EQ(out_b2[1], 0);
    free(cu2);
    kp_canvas_free(&ot);
}

static void test_nested_diamond_overlap_masking(void) {
    /* R4-1: 3-level nested C ⊂ B ⊂ A diamond inset reclaim is permutation-invariant */
    kp_canvas_t cv = kp_canvas_new(900, 900, 255);
    KP_CHECK(cv.px != NULL);
    kp_canvas_draw_rect_border(&cv, 30, 30, 870, 870, 4, 15); /* A */
    for (int y = 0; y < 900; y++) {
        for (int x = 0; x < 900; x++) {
            int d = abs(x - 450) + abs(y - 450);
            if ((d >= 295 && d <= 300) || (d >= 115 && d <= 120)) {
                cv.px[y * 900 + x] = 15;
            }
        }
    }
    kp_canvas_draw_rect_border(&cv, 338, 338, 354, 356, 2, 20);
    kp_canvas_draw_rect_border(&cv, 158, 158, 174, 176, 2, 20);

    const int base[3][4] = {
        {30, 30, 870, 870},    /* A */
        {150, 150, 751, 751},  /* B */
        {330, 330, 571, 571},  /* C */
    };
    const int perms[6][3] = {
        {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}
    };
    for (int p = 0; p < 6; p++) {
        kp_region_t regs[3];
        memset(regs, 0, sizeof(regs));
        for (int k = 0; k < 3; k++) {
            int id = perms[p][k];
            regs[k].x0 = base[id][0]; regs[k].y0 = base[id][1];
            regs[k].x1 = base[id][2]; regs[k].y1 = base[id][3];
            regs[k].mask_offset = -1;
        }
        kp_region_list_t in_l = { regs, 3, NULL, 0, NULL, 0 };
        kp_region_list_t out_l;
        memset(&out_l, 0, sizeof(out_l));
        KP_CHECK_EQ(kp_apply_overlap_exclusion_masks_u8(cv.px, 900, 900, 255, &in_l, &out_l), 0);
        KP_CHECK_EQ(out_l.count, 3);

        int idxA = -1, idxB = -1, idxC = -1;
        for (int k = 0; k < 3; k++) {
            if (out_l.regions[k].x0 == 30) idxA = k;
            else if (out_l.regions[k].x0 == 150) idxB = k;
            else if (out_l.regions[k].x0 == 330) idxC = k;
        }
        KP_CHECK(idxA >= 0 && idxB >= 0 && idxC >= 0);
        const kp_region_t *rA = &out_l.regions[idxA];
        const kp_region_t *rB = &out_l.regions[idxB];
        const kp_region_t *rC = &out_l.regions[idxC];
        KP_CHECK(rA->mask_offset >= 0 && rB->mask_offset >= 0 && rC->mask_offset >= 0);

        const uint8_t *mA = out_l.masks_u8 + rA->mask_offset;
        const uint8_t *mB = out_l.masks_u8 + rB->mask_offset;
        const uint8_t *mC = out_l.masks_u8 + rC->mask_offset;

        for (int y = 338; y < 356; y++) {
            for (int x = 338; x < 354; x++) {
                KP_CHECK(mB[(y - 150) * rB->mask_w + (x - 150)] != 0);
                KP_CHECK(mA[(y - 30) * rA->mask_w + (x - 30)] == 0);
                KP_CHECK(mC[(y - 330) * rC->mask_w + (x - 330)] == 0);
            }
        }
        for (int y = 158; y < 176; y++) {
            for (int x = 158; x < 174; x++) {
                KP_CHECK(mA[(y - 30) * rA->mask_w + (x - 30)] != 0);
            }
        }
        kp_region_list_free(&out_l);
    }
    kp_canvas_free(&cv);
}

static void test_tjunction_rescue_and_gutter_footnote(void) {
    /* 1) R4-2: 3-panel T-junction glyph rescued 100% intact into A, masked out of BOTH B & C */
    kp_canvas_t tj = kp_canvas_new(800, 800, 255);
    KP_CHECK(tj.px != NULL);
    kp_canvas_draw_rect_border(&tj, 387, 390, 405, 408, 3, 20);
    kp_region_t regs[3] = {
        {0, 0, 400, 800, 0, 0, -1, 0, 0},
        {400, 0, 800, 400, 0, 0, -1, 0, 0},
        {400, 400, 800, 800, 0, 0, -1, 0, 0},
    };
    kp_region_list_t in_l = { regs, 3, NULL, 0, NULL, 0 };
    kp_region_list_t out_l;
    memset(&out_l, 0, sizeof(out_l));
    KP_CHECK_EQ(kp_rescue_seam_overhanging_glyphs_u8(tj.px, 800, 800, 255, 1, &in_l, &out_l), 0);
    KP_CHECK_EQ(out_l.count, 3);
    KP_CHECK(out_l.regions[0].x1 >= 405);
    KP_CHECK(out_l.regions[1].mask_offset >= 0 && out_l.regions[2].mask_offset >= 0);

    const uint8_t *mB = out_l.masks_u8 + out_l.regions[1].mask_offset;
    const uint8_t *mC = out_l.masks_u8 + out_l.regions[2].mask_offset;
    for (int y = 390; y < 400; y++) {
        for (int x = 0; x < 5; x++) KP_CHECK_EQ(mB[y * out_l.regions[1].mask_w + x], 0);
    }
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 5; x++) KP_CHECK_EQ(mC[y * out_l.regions[2].mask_w + x], 0);
    }
    kp_region_list_free(&out_l);

    /* Full postprocess pipeline runs cleanly with zero leaks */
    memset(&out_l, 0, sizeof(out_l));
    KP_CHECK_EQ(kp_postprocess_regions_u8(tj.px, 800, 800, 255, 1, &in_l, &out_l), 0);
    KP_CHECK_EQ(out_l.count, 3);
    KP_CHECK(out_l.regions[0].x1 >= 405);
    kp_region_list_free(&out_l);
    kp_canvas_free(&tj);
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_cut_veto_modes);
    KP_RUN_TEST(test_noisy_seam_footnote_and_slivers);
    KP_RUN_TEST(test_nested_diamond_overlap_masking);
    KP_RUN_TEST(test_tjunction_rescue_and_gutter_footnote);
    return kp_test_summary("test_veto_and_mask");
}
