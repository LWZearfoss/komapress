/* =========================================================================
 * Native C11 Unit & Regression Tests for L5 Packer, Compositor & Landscape
 * (src/kp_pack.c)
 * ========================================================================= */

#include "komapress.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <stdlib.h>
#include <string.h>

static void test_insets_footer_and_dp_pack(void) {
    /* 1) Bezel inset rotation & footer reserve */
    int in4[4] = {10, 20, 30, 40}, out4[4] = {0};
    KP_CHECK_EQ(kp_rotate_insets_for_landscape(in4, 0, out4), 0);
    KP_CHECK(out4[0] == 10 && out4[1] == 20 && out4[2] == 30 && out4[3] == 40);
    KP_CHECK_EQ(kp_rotate_insets_for_landscape(in4, 1, out4), 0);
    KP_CHECK(out4[0] == 20 && out4[1] == 30 && out4[2] == 40 && out4[3] == 10);
    KP_CHECK_EQ(kp_rotate_insets_for_landscape(in4, 2, out4), 0);
    KP_CHECK(out4[0] == 40 && out4[1] == 10 && out4[2] == 20 && out4[3] == 30);

    KP_CHECK_EQ(kp_footer_reserve_px(0, 4, 0, 800), 0);
    KP_CHECK_EQ(kp_footer_reserve_px(1, 4, 0, 800), 6);
    KP_CHECK_EQ(kp_footer_reserve_px(1, 4, 1, 800), 12);
    KP_CHECK_EQ(kp_footer_reserve_px(1, 20, 1, 800), 22);
    KP_CHECK_EQ(kp_footer_reserve_px(1, 20, 1, 40), 10); /* capped at screen_h / 4 */

    /* 2) Global DP packer + typography min_scales split + 65536 overflow guard */
    const int boxes[8] = {40, 40, 640, 690, 40, 720, 640, 1370};
    int st[4], cnt[4], lay[4];
    float scs[4];
    int ns1 = pack_upright_dp_c(boxes, 2, 1400, 2000, 1, 480, 800, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, scs);
    KP_CHECK_EQ(ns1, 1);

    float min_s[2] = {0.75f, 0.75f};
    int ns2 = pack_upright_dp_c(boxes, 2, 1400, 2000, 1, 480, 800, 1.48f, 2.45f, 0.61f, 12, min_s, st, cnt, lay, scs);
    KP_CHECK_EQ(ns2, 2);

    int ns3 = pack_upright_dp_c(boxes, 2, 1400, 2000, 1, 65536, 65536, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, scs);
    KP_CHECK(ns3 >= 1 && ns3 <= 2);
    KP_CHECK(scs[0] > 0.0f && scs[0] < 1e9f);
}

static void test_compose_screen_masks_and_insets(void) {
    kp_canvas_t src = kp_canvas_new(400, 600, 200);
    KP_CHECK(src.px != NULL);
    kp_canvas_fill_rect(&src, 0, 0, 200, 300, 60);
    kp_canvas_fill_rect(&src, 200, 0, 400, 300, 120);

    /* Diagonal triangle polygon + binary pixel mask */
    double poly[6] = {0.0, 0.0, 200.0, 0.0, 0.0, 300.0};
    uint8_t *pm = (uint8_t *)malloc(200u * 300u);
    KP_CHECK(pm != NULL);
    memset(pm, 255, 200u * 300u);
    for (int y = 0; y < 50; y++) memset(pm + (size_t)y * 200u, 0, 50u); /* mask out top-left 50x50 */

    kp_region_t regs[2] = {
        {0, 0, 200, 300, 0, 3, 0, 200, 300},
        {200, 0, 400, 300, 0, 0, -1, 0, 0},
    };
    kp_region_list_t list = { regs, 2, poly, 6, pm, 200 * 300 };
    float scales[2] = {1.0f, 1.0f};
    int insets[4] = {20, 16, 24, 12};

    kp_canvas_t dst = kp_canvas_new(480, 600, 0);
    KP_CHECK(dst.px != NULL);
    KP_CHECK_EQ(
        kp_compose_screen_u8(src.px, 400, 600, &list, 0, 2, scales, 3, 1, 480, 600, 12, 255, 12, insets, 0, dst.px),
        0
    );

    /* Bezel inset zones + bottom 12px footer reserve MUST remain pure bg (255)! */
    for (int y = 0; y < 20; y++) {
        for (int x = 0; x < 480; x++) KP_CHECK_EQ(dst.px[y * 480 + x], 255);
    }
    for (int y = 600 - 24 - 12; y < 600; y++) {
        for (int x = 0; x < 480; x++) KP_CHECK_EQ(dst.px[y * 480 + x], 255);
    }
    for (int y = 0; y < 600; y++) {
        for (int x = 0; x < 12; x++) KP_CHECK_EQ(dst.px[y * 480 + x], 255);
        for (int x = 480 - 16; x < 480; x++) KP_CHECK_EQ(dst.px[y * 480 + x], 255);
    }
    /* RTL hstack places regs[1] (120) on LEFT and regs[0] (60 inside triangle) on RIGHT */
    KP_CHECK_EQ(dst.px[300 * 480 + 100], 120);
    /* Bottom-right corner of regs[0] is OUTSIDE its triangle polygon -> must be bg (255)! */
    KP_CHECK_EQ(dst.px[400 * 480 + 400], 255);

    free(pm);
    kp_canvas_free(&dst);
    kp_canvas_free(&src);
}

static void test_smart_split_landscape_halves_bubble_safe(void) {
    /* 1) Clean 2-row page splits cleanly at middle gutter with 0 overlap */
    kp_canvas_t p = kp_canvas_new(800, 1200, 255);
    KP_CHECK(p.px != NULL);
    kp_canvas_draw_panel(&p, 40, 40, 760, 580, 4, 175, 15);
    kp_canvas_draw_panel(&p, 40, 620, 760, 1160, 4, 165, 15);
    int out[8 * 4];
    int n = kp_smart_split_landscape_halves_u8(p.px, p.w, p.h, 2, out, 8);
    kp_canvas_free(&p);
    KP_CHECK_EQ(n, 2);
    KP_CHECK(out[3] <= 605 && out[5] >= 595);

    /* 2) Ultra-tall webtoon splits into 3+ trimmed slices */
    kp_canvas_t wt = kp_canvas_new(500, 1800, 255);
    KP_CHECK(wt.px != NULL);
    kp_canvas_draw_panel(&wt, 30, 30, 470, 420, 4, 170, 15);
    kp_canvas_draw_panel(&wt, 30, 470, 470, 880, 4, 170, 15);
    kp_canvas_draw_panel(&wt, 30, 930, 470, 1340, 4, 170, 15);
    kp_canvas_draw_panel(&wt, 30, 1390, 470, 1770, 4, 170, 15);
    int wt_out[24 * 4];
    int wn = kp_smart_split_landscape_halves_u8(wt.px, wt.w, wt.h, 2, wt_out, 24);
    kp_canvas_free(&wt);
    KP_CHECK(wn >= 3 && wn <= 6);
}

static int find_hstack_screen(int ns, const int *lay) {
    int idx = -1, cnt = 0;
    for (int s = 0; s < ns; s++) if (lay[s] == 3) { idx = s; cnt++; }
    return (cnt == 1) ? idx : -1;
}

static void test_dp_hstack_trigger_and_zero_zoom_orphan_collapse(void) {
    /* 1) Exact port of test_non_vacuous_hstack_trigger_and_pixel_placement (rtl & ltr):
     *    tall narrow side-by-side panels MUST produce exactly one hstack screen AND keep the
     *    dark left panel on the canvas LEFT and the light right panel on the canvas RIGHT. */
    kp_canvas_t pg = kp_canvas_new(1000, 1400, 255);
    kp_canvas_fill_rect(&pg, 200, 40, 460, 740, 60);   /* left panel: dark */
    kp_canvas_fill_rect(&pg, 540, 40, 800, 740, 190);  /* right panel: light */
    kp_canvas_fill_rect(&pg, 40, 780, 960, 1360, 130); /* bottom wide panel */
    for (int rtl = 0; rtl <= 1; rtl++) {
        const int b_rtl[12] = {540, 40, 800, 740, 200, 40, 460, 740, 40, 780, 960, 1360};
        const int b_ltr[12] = {200, 40, 460, 740, 540, 40, 800, 740, 40, 780, 960, 1360};
        const int *bx = rtl ? b_rtl : b_ltr;
        int st[3], cnt[3], lay[3];
        float scs[3];
        int ns = pack_upright_dp_c(bx, 3, 1000, 1400, rtl, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, scs);
        KP_CHECK(ns >= 1);
        int hs = find_hstack_screen(ns, lay);
        KP_CHECK(hs >= 0);
        if (hs < 0) continue;
        KP_CHECK_EQ(cnt[hs], 2);
        const int *g0 = bx + st[hs] * 4, *g1 = bx + (st[hs] + 1) * 4;
        if (rtl) KP_CHECK(g0[0] + g0[2] > g1[0] + g1[2]);
        else KP_CHECK(g0[0] + g0[2] < g1[0] + g1[2]);

        kp_region_t regs[2] = {
            {g0[0], g0[1], g0[2], g0[3], 0, 0, -1, 0, 0},
            {g1[0], g1[1], g1[2], g1[3], 0, 0, -1, 0, 0},
        };
        kp_region_list_t lst = {regs, 2, NULL, 0, NULL, 0};
        uint8_t *cv = (uint8_t *)malloc(552u * 768u);
        KP_CHECK(cv != NULL);
        KP_CHECK_EQ(kp_compose_screen_u8(pg.px, 1000, 1400, &lst, 0, 2, scs + st[hs], 3, rtl,
                                         552, 768, 12, 255, 0, NULL, 0, cv), 0);
        double lsum = 0.0, rsum = 0.0;
        for (int y = 100; y < 650; y++) {
            for (int x = 40; x < 240; x++) lsum += cv[y * 552 + x];
            for (int x = 310; x < 510; x++) rsum += cv[y * 552 + x];
        }
        free(cv);
        KP_CHECK(lsum / (550.0 * 200.0) < 90.0);
        KP_CHECK(rsum / (550.0 * 200.0) > 160.0);
    }
    kp_canvas_free(&pg);

    /* 2) Exact port of test_narrow_reaction_and_skinny_sliver_hstacks_with_wider_partner */
    {
        const int narrow[12] = {550, 40, 670, 880, 180, 40, 510, 880, 40, 920, 960, 1360};
        const int sliver[12] = {540, 40, 880, 740, 440, 40, 520, 740, 40, 780, 960, 1360};
        int st[3], cnt[3], lay[3];
        float scs[3];
        int ns_n = pack_upright_dp_c(narrow, 3, 1000, 1400, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, scs);
        int has_h = 0;
        for (int s = 0; s < ns_n; s++) if (lay[s] == 3) has_h = 1;
        KP_CHECK(has_h);
        int ns_s = pack_upright_dp_c(sliver, 3, 1000, 1400, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, scs);
        has_h = 0;
        for (int s = 0; s < ns_s; s++) if (lay[s] == 3) has_h = 1;
        KP_CHECK(has_h);
    }

    /* 3) Exact port of test_zero_zoom_and_orphan_badge_collapse: all three collapse to ONE whole screen
     *    (C API contract: n_screens == 0 means "render whole page"). */
    {
        const int strips[12] = {0, 0, 800, 360, 0, 380, 800, 760, 0, 780, 800, 1150};
        const int orphan[8] = {0, 0, 753, 978, 46, 982, 745, 1200};
        const int badge[8] = {700, 20, 860, 180, 10, 200, 890, 1290};
        int st[3], cnt[3], lay[3];
        float scs[3];
        int n1 = pack_upright_dp_c(strips, 3, 800, 1150, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, scs);
        KP_CHECK(n1 == 0 || (n1 == 1 && lay[0] == 0));
        int n2 = pack_upright_dp_c(orphan, 2, 755, 1200, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, scs);
        KP_CHECK(n2 == 0 || (n2 == 1 && lay[0] == 0));
        int n3 = pack_upright_dp_c(badge, 2, 900, 1300, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, scs);
        KP_CHECK(n3 == 0 || (n3 == 1 && lay[0] == 0));
    }
}

static void test_margin_note_tiny_viewport_dark_polarity_and_pack_invariants(void) {
    /* 1) Regression for heap OOB write in kp_compose_margin_note_screen_u8 when vis_w < 32 or avail_h < 32 */
    {
        kp_canvas_t src = kp_canvas_new(200, 200, 255);
        kp_canvas_fill_rect(&src, 20, 20, 180, 180, 20);
        uint8_t out20[20 * 20];
        memset(out20, 0xA5, sizeof(out20));
        KP_CHECK_EQ(kp_compose_margin_note_screen_u8(src.px, 200, 200, 20, 20, 180, 180, 0,
                                                     20, 20, 255, 0, NULL, out20), 0);
        int ins[4] = { 12, 12, 12, 12 }; /* vis_w = 40 - 24 = 16 < 32, avail_h = 40 - 24 = 16 < 32 */
        uint8_t out40[40 * 40];
        memset(out40, 0xA5, sizeof(out40));
        KP_CHECK_EQ(kp_compose_margin_note_screen_u8(src.px, 200, 200, 20, 20, 180, 180, 1,
                                                     40, 40, 255, 0, ins, out40), 0);
        /* All four bezel inset borders (y<12, y>=28, x<12, x>=28) must remain pure bg=255 with zero OOB spill */
        for (int y = 0; y < 40; y++) {
            for (int x = 0; x < 40; x++) {
                if (y < 12 || y >= 28 || x < 12 || x >= 28) {
                    KP_CHECK_EQ(out40[y * 40 + x], 255);
                }
            }
        }
        kp_canvas_free(&src);
    }

    /* 2) White-on-black vertical margin-note REFLOW preserves white text on dark background (bg_val=0)
     *    across both rot_dir=1 (CW) and rot_dir=2 (CCW), AND negative control (bg_val=255) preserves
     *    dark text on white background! Use a true vertical 80x500 strip so reflow (> 10x line_h) executes. */
    {
        kp_canvas_t dark_src = kp_canvas_new(80, 500, 10);
        kp_canvas_t light_src = kp_canvas_new(80, 500, 250);
        for (int w_i = 0; w_i < 12; w_i++) {
            int wy = 12 + w_i * 38;
            kp_canvas_fill_rect(&dark_src, 24, wy, 54, wy + 22, 245);
            kp_canvas_fill_rect(&light_src, 24, wy, 54, wy + 22, 15);
        }
        uint8_t *card_dk = (uint8_t *)malloc(240u * 360u);
        uint8_t *card_lt = (uint8_t *)malloc(240u * 360u);
        KP_CHECK(card_dk && card_lt);
        for (int rdir = 1; rdir <= 2; rdir++) {
            KP_CHECK_EQ(kp_compose_margin_note_screen_u8(dark_src.px, 80, 500, 0, 0, 80, 500, rdir,
                                                         240, 360, 0, 0, NULL, card_dk), 0);
            KP_CHECK_EQ(kp_compose_margin_note_screen_u8(light_src.px, 80, 500, 0, 0, 80, 500, rdir,
                                                         240, 360, 255, 0, NULL, card_lt), 0);
            int dk_bright = 0, dk_dark = 0, lt_dark = 0;
            int bx0 = 240, by0 = 360, bx1 = -1, by1 = -1;
            for (int y = 0; y < 360; y++) {
                for (int x = 0; x < 240; x++) {
                    uint8_t vd = card_dk[y * 240 + x], vl = card_lt[y * 240 + x];
                    if (vd > 180) {
                        dk_bright++;
                        if (x < bx0) bx0 = x;
                        if (x + 1 > bx1) bx1 = x + 1;
                        if (y < by0) by0 = y;
                        if (y + 1 > by1) by1 = y + 1;
                    }
                    if (vd < 30) dk_dark++;
                    if (vl < 80) lt_dark++;
                }
            }
            KP_CHECK_EQ(card_dk[0], 0);
            KP_CHECK_EQ(card_lt[0], 255);
            /* Confirm true multi-line horizontal reflow ran (wide horizontal block, not sideways vertical stripe!) */
            KP_CHECK(bx1 - bx0 > by1 - by0);
            KP_CHECK(bx1 - bx0 >= 80 && by1 - by0 >= 30);
            /* Confirm reflow interior canvas stayed dark (catches paper_fill = 255 washout!) */
            KP_CHECK(dk_dark > (240 * 360) * 8 / 10);
            KP_CHECK(dk_bright > 1500 && dk_bright < 30000);
            KP_CHECK(lt_dark > 1500 && lt_dark < 30000);
        }
        free(card_dk); free(card_lt);
        kp_canvas_free(&dark_src); kp_canvas_free(&light_src);
    }

    /* 3) Webtoon packer respects wt_max_z = max(base_scale * max_zoom, target_w / page_w) cap */
    {
        /* 220x220 centered uniform-column boxes (40% of page_w=552, H=2000 > 2.65*W):
         * target_w/bw = 552/220 = 2.51, whereas wt_max_z = max(768/2000 * 2.0, 552/552) = 1.0! */
        const int boxes[8] = { 166, 40, 386, 260, 166, 300, 386, 520 };
        int st[4], cnt[4], lay[4];
        float scs[4];
        int ns = pack_upright_dp_c(boxes, 2, 552, 2000, 1, 552, 768, 1.48f, 2.0f, 0.61f, 12, NULL, st, cnt, lay, scs);
        KP_CHECK(ns >= 1);
        for (int i = 0; i < 2; i++) {
            KP_CHECK(scs[i] <= 1.0001f);
        }
    }

    /* 4) kp_compose_screen_u8 preserves aspect ratio (uniform sc_fit) when scale exceeds tight inset viewport */
    {
        kp_canvas_t src = kp_canvas_new(200, 100, 255);
        kp_canvas_fill_rect(&src, 0, 0, 200, 100, 30); /* 2:1 dark rectangle */
        kp_region_t reg = { 0, 0, 200, 100, 0, 0, -1, 0, 0 };
        kp_region_list_t lst = { &reg, 1, NULL, 0, NULL, 0 };
        float over_sc[1] = { 2.0f }; /* asks for 400x200 inside a 100x300 visible box -> must fit 100x50, NOT 100x200! */
        uint8_t *dst = (uint8_t *)malloc(100u * 300u);
        KP_CHECK(dst != NULL);
        KP_CHECK_EQ(kp_compose_screen_u8(src.px, 200, 100, &lst, 0, 1, over_sc, 1, 1,
                                         100, 300, 4, 255, 0, NULL, 0, dst), 0);
        int dark_rows = 0;
        for (int y = 0; y < 300; y++) {
            if (dst[y * 100 + 50] < 100) dark_rows++;
        }
        KP_CHECK(dark_rows >= 48 && dark_rows <= 54); /* 2:1 aspect ratio strictly preserved (not stretched to 200)! */
        free(dst);
        kp_canvas_free(&src);
    }
}

static void test_composite_overlapping_diagonals_bubbles_and_negatives(void) {
    /* 1) Slanted diagonal pair (matching black_jack_p17 bottom-left geometry):
     *    Panel 0 = [0, 520, 520, 910], Panel 1 = [0, 825, 520, 1380] (85px vertical bbox overlap!)
     *    alongside a right-column panel [540, 520, 1000, 1380] and top row.
     *    DP MUST pick layout == 4 (composite) for the diagonal pair, achieving STRICTLY larger scale
     *    than separated vstack (768/860 = 0.893 vs 768/957 = 0.803) AND exact D1 mirror invariance! */
    {
        const int W = 1000, H = 1400;
        const int b_rtl[12] = {
            540, 520, 1000, 1380,  /* right column tall panel */
            0,   520,  520,  910,  /* upper slanted diagonal panel (overlaps lower by 85px!) */
            0,   825,  520, 1380,  /* lower slanted diagonal panel */
        };
        int b_ltr[12];
        for (int i = 0; i < 3; i++) {
            b_ltr[i * 4 + 0] = W - b_rtl[i * 4 + 2];
            b_ltr[i * 4 + 1] = b_rtl[i * 4 + 1];
            b_ltr[i * 4 + 2] = W - b_rtl[i * 4 + 0];
            b_ltr[i * 4 + 3] = b_rtl[i * 4 + 3];
        }
        int st1[3], cnt1[3], lay1[3], st2[3], cnt2[3], lay2[3];
        float sc1[3], sc2[3];
        int ns1 = pack_upright_dp_c(b_rtl, 3, W, H, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st1, cnt1, lay1, sc1);
        int ns2 = pack_upright_dp_c(b_ltr, 3, W, H, 0, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st2, cnt2, lay2, sc2);
        KP_CHECK_EQ(ns1, 2);
        KP_CHECK_EQ(ns2, 2);
        /* Screen 1 packs the two overlapping slanted diagonals as layout == 4 (composite) */
        KP_CHECK_EQ(lay1[1], 4);
        KP_CHECK_EQ(cnt1[1], 2);
        /* Exact D1 mirror equivariance: identical layout & bit-exact scale */
        KP_CHECK_EQ(lay2[1], lay1[1]);
        KP_CHECK_EQ(cnt2[1], cnt1[1]);
        KP_CHECK(sc1[1] == sc2[1] && sc1[2] == sc2[2]);
        /* Strictly larger than separated vstack (768 / (390 + 555 + 12) = 0.8025)! */
        KP_CHECK(sc1[1] > 0.88f);
        KP_CHECK(sc1[1] == sc1[2]);
    }

    /* 2) Mask-isolated composite rendering (layout_id == 4):
     *    Two slanted diagonal polygons fill [0,0,400,400] with dark ink; an unrelated 3rd panel
     *    protrudes a dark block inside a masked-out corner [300..400, 0..100] -> MUST remain pure bg (255),
     *    while both member diagonal panels render seamlessly without any white gap! */
    {
        kp_canvas_t src = kp_canvas_new(400, 400, 255);
        kp_canvas_fill_rect(&src, 0, 0, 400, 400, 60); /* member art = 60 */
        kp_canvas_fill_rect(&src, 320, 0, 400, 80, 10); /* unrelated neighbor in top-right corner */
        /* Upper panel polygon excludes top-right [300..400, 0..100], lower panel covers bottom diagonal */
        double polys[20] = {
            /* Reg 0 (6 verts): upper trapezoid minus [300..400, 0..100] corner */
            0.0, 0.0,  300.0, 0.0,  300.0, 100.0,  400.0, 100.0,  400.0, 250.0,  0.0, 170.0,
            /* Reg 1 (4 verts): lower trapezoid [0,170]-[400,250]-[400,400]-[0,400] */
            0.0, 170.0,  400.0, 250.0,  400.0, 400.0,  0.0, 400.0,
        };
        kp_region_t regs[2] = {
            {0, 0, 400, 250, 0, 6, -1, 0, 0},
            {0, 170, 400, 400, 6, 4, -1, 0, 0},
        };
        kp_region_list_t lst = { regs, 2, polys, 20, NULL, 0 };
        float scs[2] = { 1.0f, 1.0f };
        uint8_t *dst = (uint8_t *)malloc(400u * 400u);
        KP_CHECK(dst != NULL);
        KP_CHECK_EQ(kp_compose_screen_u8(src.px, 400, 400, &lst, 0, 2, scs, 4, 1,
                                         400, 400, 12, 255, 0, NULL, 0, dst), 0);
        /* Masked-out non-member corner [340, 40] MUST remain pure paper 255! */
        KP_CHECK_EQ(dst[40 * 400 + 340], 255);
        /* Both upper panel [100, 80] and lower panel [200, 320] AND diagonal seam [200, 210] stay 60! */
        KP_CHECK_EQ(dst[80 * 400 + 100], 60);
        KP_CHECK_EQ(dst[320 * 400 + 200], 60);
        KP_CHECK_EQ(dst[210 * 400 + 200], 60);
        free(dst);
        kp_canvas_free(&src);
    }

    /* 3) Overhanging speech bubble overlap: Panel 0 [40, 40, 500, 520] has a bubble extending down
     *    to y=520 overlapping Panel 1 [40, 410, 500, 860] -> composite merges cleanly at higher scale! */
    {
        const int b_bub[12] = {
            540, 40, 960, 860,
            40,  40, 500, 520,
            40, 410, 500, 860,
        };
        int st[3], cnt[3], lay[3];
        float sc[3];
        int ns = pack_upright_dp_c(b_bub, 3, 1000, 1400, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
        KP_CHECK_EQ(ns, 2);
        KP_CHECK_EQ(lay[1], 4);
        KP_CHECK_EQ(cnt[1], 2);
        KP_CHECK(sc[1] > 0.90f); /* 768 / 820 = 0.937 vs vstack 768 / 942 = 0.815! */
    }

    /* 4) NEGATIVE CONTROL A: Corner-kissing opposite-quadrant panels (low union density 51% < 72%)
     *    MUST NOT be merged into composite (4)! */
    {
        const int b_kiss[8] = {
            500, 40, 960, 460,  /* top-right 460x420 */
            40, 440, 520, 860,  /* bottom-left 480x420 (20x20 corner overlap only -> 51% density!) */
        };
        int st[2], cnt[2], lay[2];
        float sc[2];
        int ns = pack_upright_dp_c(b_kiss, 2, 1000, 1400, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
        for (int s = 0; s < ns; s++) KP_CHECK(lay[s] != 4);
    }

    /* 5) NEGATIVE CONTROL B: Compact dialogue insets overlapping giant host MUST split (NOT merge via
     *    sliver_ok into KP_LAYOUT_COMPOSITE), across BOTH EEGO A4 (260x260 & 220x220) AND Kindle Paperwhite! */
    {
        const int b_ins260[8] = { 40, 40, 960, 1360, 60, 60, 320, 320 };
        /* Host [40,40,800,1140] (main_mag = 1.27 > 1.20 so orphan-badge collapse does NOT fire)
         * + compact inset [60,60,280,280] (solo_fill < 0.25 on both EEGO A4 and Paperwhite!) */
        const int b_ins220[8] = { 40, 40, 800, 1140, 60, 60, 280, 280 };
        const int b_ins260_pw[8] = { 40, 40, 800, 1140, 60, 60, 320, 320 };
        const int b_multi[16] = {
            520,  20, 960,  480,
             40,  20, 480,  480,
             40, 500, 960, 1360,
             60, 520, 280,  740,
        };
        int st[4], cnt[4], lay[4];
        float sc[4];
        /* EEGO A4: 260x260 and 220x220 (solo_fill < 0.25!) MUST split, NOT merge into composite! */
        int ns1 = pack_upright_dp_c(b_ins260, 2, 1000, 1400, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
        KP_CHECK_EQ(ns1, 2);
        KP_CHECK(lay[0] != 4 && lay[1] != 4);
        int ns2 = pack_upright_dp_c(b_ins220, 2, 1000, 1400, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
        KP_CHECK(ns2 >= 1);
        for (int s = 0; s < ns2; s++) KP_CHECK(lay[s] != 4);
        /* Kindle Paperwhite (1236x1648, tier 1.32/2.15/0.56): 260x260 (solo_fill=0.212 < 0.25) MUST NOT composite! */
        int ns3 = pack_upright_dp_c(b_ins260_pw, 2, 1000, 1400, 1, 1236, 1648, 1.32f, 2.15f, 0.56f, 10, NULL, st, cnt, lay, sc);
        KP_CHECK(ns3 >= 1);
        for (int s = 0; s < ns3; s++) KP_CHECK(lay[s] != 4);
        /* 4-panel page with host+inset: inset MUST NEVER be swallowed into composite on EEGO A4 or Paperwhite! */
        int ns4 = pack_upright_dp_c(b_multi, 4, 1000, 1400, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
        KP_CHECK(ns4 >= 2);
        for (int s = 0; s < ns4; s++) KP_CHECK(lay[s] != 4);
        int ns5 = pack_upright_dp_c(b_multi, 4, 1000, 1400, 1, 1236, 1648, 1.32f, 2.15f, 0.56f, 10, NULL, st, cnt, lay, sc);
        KP_CHECK(ns5 >= 2);
        for (int s = 0; s < ns5; s++) KP_CHECK(lay[s] != 4);
    }
}

static void test_universal_2d_composite_and_grid_across_screen_sizes(void) {
    /* 1) Kindle Paperwhite (1236x1648, tier target_zoom=1.32, min_solo_ratio=0.56) on a tall
     *    8-panel 2-column manga page (1000x2000): packs top 2x2 and bottom 2x2 cleanly as
     *    layout == 4 (native 2D composite) in 2 half-page screens with exact D1 symmetry! */
    {
        const int W = 1000, H = 2000;
        const int b_rtl[32] = {
            510,   20, 980,  480,   20,   20, 490,  480,
            510,  500, 980,  960,   20,  500, 490,  960,
            510, 1040, 980, 1500,   20, 1040, 490, 1500,
            510, 1520, 980, 1980,   20, 1520, 490, 1980,
        };
        int b_ltr[32];
        for (int i = 0; i < 8; i++) {
            b_ltr[i * 4 + 0] = W - b_rtl[i * 4 + 2];
            b_ltr[i * 4 + 1] = b_rtl[i * 4 + 1];
            b_ltr[i * 4 + 2] = W - b_rtl[i * 4 + 0];
            b_ltr[i * 4 + 3] = b_rtl[i * 4 + 3];
        }
        int st1[8], cnt1[8], lay1[8], st2[8], cnt2[8], lay2[8];
        float sc1[8], sc2[8];
        int ns1 = pack_upright_dp_c(b_rtl, 8, W, H, 1, 1236, 1648, 1.32f, 2.15f, 0.56f, 10, NULL, st1, cnt1, lay1, sc1);
        int ns2 = pack_upright_dp_c(b_ltr, 8, W, H, 0, 1236, 1648, 1.32f, 2.15f, 0.56f, 10, NULL, st2, cnt2, lay2, sc2);
        KP_CHECK_EQ(ns1, 2);
        KP_CHECK_EQ(ns2, 2);
        KP_CHECK_EQ(lay1[0], 4);
        KP_CHECK_EQ(lay1[1], 4);
        KP_CHECK_EQ(cnt1[0], 4);
        KP_CHECK_EQ(cnt1[1], 4);
        KP_CHECK_EQ(lay2[0], lay1[0]);
        KP_CHECK_EQ(lay2[1], lay1[1]);
        KP_CHECK(sc1[0] == sc2[0] && sc1[4] == sc2[4]);
    }

    /* 2) Landscape tablet/Paperwhite (1648x1236) on a 6-panel 2-over-1 + 1-over-2 page (1000x1400):
     *    packs top 2-over-1 and bottom 1-over-2 as layout == 4 (native 2D composite) in 2 screens! */
    {
        const int b_land[24] = {
            510,  20, 980,  340,   20,  20, 490,  340,   20, 360, 980,  680,
             20, 720, 980, 1040,  510, 1060, 980, 1380,  20, 1060, 490, 1380,
        };
        int st[6], cnt[6], lay[6];
        float sc[6];
        int ns = pack_upright_dp_c(b_land, 6, 1000, 1400, 1, 1648, 1236, 1.32f, 2.15f, 0.56f, 10, NULL, st, cnt, lay, sc);
        KP_CHECK_EQ(ns, 2);
        KP_CHECK_EQ(lay[0], 4);
        KP_CHECK_EQ(lay[1], 4);
        KP_CHECK_EQ(cnt[0], 3);
        KP_CHECK_EQ(cnt[1], 3);
    }

    /* 3) 3-panel horizontal row (300x450 x 3) + wide bottom panel on BOTH EEGO A4 (552x768)
     *    and Kindle Paperwhite (1236x1648): wraps 3-across cleanly into layout == 5 (grid_top2: 2+1)
     *    with strictly larger scale than vstack/composite, exact D1 symmetry, and pixel-verified
     *    RTL/LTR placement + bezel safe-inset containment! */
    {
        const int W = 1000, H = 1400;
        const int b_rtl[16] = {
            680, 20, 980, 470,  /* P0: rightmost */
            350, 20, 650, 470,  /* P1: middle */
             20, 20, 320, 470,  /* P2: leftmost */
             20, 520, 980, 1380,/* P3: large lower panel */
        };
        int b_ltr[16];
        for (int i = 0; i < 4; i++) {
            b_ltr[i * 4 + 0] = W - b_rtl[i * 4 + 2];
            b_ltr[i * 4 + 1] = b_rtl[i * 4 + 1];
            b_ltr[i * 4 + 2] = W - b_rtl[i * 4 + 0];
            b_ltr[i * 4 + 3] = b_rtl[i * 4 + 3];
        }
        int st1[4], cnt1[4], lay1[4], st2[4], cnt2[4], lay2[4];
        float sc1[4], sc2[4];
        int ns_a4 = pack_upright_dp_c(b_rtl, 4, W, H, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st1, cnt1, lay1, sc1);
        int ns_a4_l = pack_upright_dp_c(b_ltr, 4, W, H, 0, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st2, cnt2, lay2, sc2);
        KP_CHECK_EQ(ns_a4, 2);
        KP_CHECK_EQ(ns_a4_l, 2);
        KP_CHECK_EQ(lay1[0], 5);
        KP_CHECK_EQ(cnt1[0], 3);
        KP_CHECK_EQ(lay2[0], 5);
        KP_CHECK_EQ(cnt2[0], 3);
        KP_CHECK(sc1[0] == sc2[0] && sc1[0] > 0.80f);

        int ns_pw = pack_upright_dp_c(b_rtl, 4, W, H, 1, 1236, 1648, 1.32f, 2.15f, 0.56f, 10, NULL, st1, cnt1, lay1, sc1);
        KP_CHECK_EQ(ns_pw, 2);
        KP_CHECK_EQ(lay1[0], 5);
        KP_CHECK_EQ(cnt1[0], 3);
        KP_CHECK(sc1[0] > 1.75f);

        /* Pixel-verified RTL & LTR composition of grid_top2 (2+1), grid_top2 (2x2), and grid_bot2 (1+2) */
        kp_canvas_t src = kp_canvas_new(1000, 500, 255);
        kp_canvas_fill_rect(&src, 680, 20, 980, 470, 30);  /* P0: darkest (30) */
        kp_canvas_fill_rect(&src, 350, 20, 650, 470, 110); /* P1: medium (110) */
        kp_canvas_fill_rect(&src,  20, 20, 320, 470, 190); /* P2: light (190) */
        kp_region_t regs[3] = {
            {680, 20, 980, 470, 0, 0, -1, 0, 0},
            {350, 20, 650, 470, 0, 0, -1, 0, 0},
            { 20, 20, 320, 470, 0, 0, -1, 0, 0},
        };
        kp_region_list_t lst = { regs, 3, NULL, 0, NULL, 0 };
        float scs[3] = { 0.80f, 0.80f, 0.80f };
        int ins[4] = { 24, 8, 16, 8 };
        uint8_t *dst = (uint8_t *)malloc(552u * 768u);
        KP_CHECK(dst != NULL);
        /* RTL grid_top2: top-left = P1 (110), top-right = P0 (30), bottom-center = P2 (190) */
        KP_CHECK_EQ(kp_compose_screen_u8(src.px, 1000, 500, &lst, 0, 3, scs, 5, 1,
                                         552, 768, 12, 255, 0, ins, 0, dst), 0);
        KP_CHECK(dst[160 * 552 + 150] >= 100 && dst[160 * 552 + 150] <= 120); /* P1 top-left */
        KP_CHECK(dst[160 * 552 + 400] <= 40);                                 /* P0 top-right */
        KP_CHECK(dst[550 * 552 + 276] >= 180 && dst[550 * 552 + 276] <= 200); /* P2 bottom-center */
        KP_CHECK_EQ(dst[5 * 552 + 276], 255);                                 /* top bezel inset untouched */
        KP_CHECK_EQ(dst[760 * 552 + 276], 255);                               /* bottom bezel inset untouched */

        /* LTR grid_bot2 (layout_id == 6): top-center = P0 (30), bottom-left = P1 (110), bottom-right = P2 (190) */
        KP_CHECK_EQ(kp_compose_screen_u8(src.px, 1000, 500, &lst, 0, 3, scs, 6, 0,
                                         552, 768, 12, 255, 0, ins, 0, dst), 0);
        KP_CHECK(dst[160 * 552 + 276] <= 40);                                 /* P0 top-center */
        KP_CHECK(dst[550 * 552 + 150] >= 100 && dst[550 * 552 + 150] <= 120); /* P1 bottom-left */
        KP_CHECK(dst[550 * 552 + 400] >= 180 && dst[550 * 552 + 400] <= 200); /* P2 bottom-right */
        free(dst);
        kp_canvas_free(&src);
    }

    /* 4) 4-panel horizontal strip (220x450 x 4) wraps cleanly into grid_top2 (2x2, layout == 5, cnt == 4) */
    {
        const int b_4row[20] = {
            760, 20, 980, 470,
            515, 20, 735, 470,
            270, 20, 490, 470,
             25, 20, 245, 470,
             20, 520, 980, 1380,
        };
        int st[5], cnt[5], lay[5];
        float sc[5];
        int ns = pack_upright_dp_c(b_4row, 5, 1000, 1400, 1, 552, 768, 1.48f, 2.45f, 0.61f, 12, NULL, st, cnt, lay, sc);
        KP_CHECK_EQ(ns, 2);
        KP_CHECK_EQ(lay[0], 5);
        KP_CHECK_EQ(cnt[0], 4);
    }

    /* 5) NEGATIVE CONTROL — Non-member interior intruder MUST block clean-gutter composite:
     *    P0 [1160,20,1980,820] and P1 [20,20,840,820] (820x800, not portrait-hstackable) have
     *    83.7% union density (>= 76%) and higher composite scale (0.841) than vstack (0.768),
     *    but non-member P2 [860,20,1140,1800] sits 45% inside union(P0, P1) -> slice [0..1]
     *    MUST NEVER pick layout == 4! */
    {
        const int b_intr[16] = {
            1160,   20, 1980,  820,  /* P0: 820x800 */
              20,   20,  840,  820,  /* P1: 820x800 -> union density = 83.7% */
             860,   20, 1140, 1800,  /* P2: 280x1780 -> 45% inside union(P0,P1), healthy solo fill! */
              20, 1840, 1980, 2180,  /* P3: bottom wide panel */
        };
        int st[4], cnt[4], lay[4];
        float sc[4];
        int ns = pack_upright_dp_c(b_intr, 4, 2000, 2200, 1, 1648, 1236, 1.32f, 2.15f, 0.50f, 10, NULL, st, cnt, lay, sc);
        for (int s = 0; s < ns; s++) {
            if (lay[s] == 4) KP_CHECK(!(st[s] == 0 && cnt[s] == 2));
        }
    }

    /* 6) NEGATIVE CONTROL — Incomplete L-shape (3 quadrants out of 2x2 = 71% < 76% density)
     *    MUST NOT form a clean-gutter composite (4)! */
    {
        const int b_lshape[16] = {
            520,  20, 980, 460,
             20,  20, 480, 460,
            520, 500, 980, 940,
             20, 980, 980, 1380,
        };
        int st[4], cnt[4], lay[4];
        float sc[4];
        int ns = pack_upright_dp_c(b_lshape, 4, 1000, 1400, 1, 1648, 1236, 1.32f, 2.15f, 0.50f, 10, NULL, st, cnt, lay, sc);
        for (int s = 0; s < ns; s++) {
            if (st[s] == 0 && cnt[s] == 3) KP_CHECK(lay[s] != 4);
        }
    }

    /* 7) NEGATIVE CONTROL — Vertically stacked pair [P0 above P1] + tall left column [P2]:
     *    repacked grid (5/6) MUST NOT scramble vertical stack into horizontal row, while native
     *    composite (4) preserves exact 2-stacked-right + 1-tall-left geometry! */
    {
        const int b_col[16] = {
            520,  20, 980, 420,
            520, 440, 980, 840,
             20,  20, 480, 840,
             20, 880, 980, 1380,
        };
        int st[4], cnt[4], lay[4];
        float sc[4];
        int ns = pack_upright_dp_c(b_col, 4, 1000, 1400, 1, 1648, 1236, 1.32f, 2.15f, 0.56f, 10, NULL, st, cnt, lay, sc);
        KP_CHECK_EQ(ns, 2);
        KP_CHECK_EQ(lay[0], 4);
        KP_CHECK_EQ(cnt[0], 3);
        for (int s = 0; s < ns; s++) KP_CHECK(lay[s] != 5 && lay[s] != 6);
    }
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_insets_footer_and_dp_pack);
    KP_RUN_TEST(test_compose_screen_masks_and_insets);
    KP_RUN_TEST(test_smart_split_landscape_halves_bubble_safe);
    KP_RUN_TEST(test_dp_hstack_trigger_and_zero_zoom_orphan_collapse);
    KP_RUN_TEST(test_margin_note_tiny_viewport_dark_polarity_and_pack_invariants);
    KP_RUN_TEST(test_composite_overlapping_diagonals_bubbles_and_negatives);
    KP_RUN_TEST(test_universal_2d_composite_and_grid_across_screen_sizes);
    return kp_test_summary("test_layout_and_pack");
}
