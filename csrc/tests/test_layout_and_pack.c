/* =========================================================================
 * Native C11 Unit & Regression Tests for L5 Packer, Compositor & Landscape
 * (csrc/kp_pack.c)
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

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_insets_footer_and_dp_pack);
    KP_RUN_TEST(test_compose_screen_masks_and_insets);
    KP_RUN_TEST(test_smart_split_landscape_halves_bubble_safe);
    KP_RUN_TEST(test_dp_hstack_trigger_and_zero_zoom_orphan_collapse);
    return kp_test_summary("test_layout_and_pack");
}
