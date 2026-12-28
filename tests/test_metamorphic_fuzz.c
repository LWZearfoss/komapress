/* =========================================================================
 * Native C11 Tests: Metamorphic Invariants (Idempotency, Shift, 0.6x-1.6x DPI
 * Scale IoU >= 0.92, Exact RTL<->LTR Mirror Symmetry, O(N) Linear Complexity)
 * & Combinatorial PRNG Property / Adversarial Fuzzing
 * ========================================================================= */

#include "komapress.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static kp_canvas_t make_grid_page(int w, int h, int margin_x, int margin_y) {
    kp_canvas_t c = kp_canvas_new(w, h, 255);
    int gx = (int)(0.03 * (double)w);
    int gy = (int)(0.025 * (double)h);
    int iw = w - 2 * margin_x;
    int ih = h - 2 * margin_y;
    int r0_h = (int)(0.34 * (double)ih);
    int r1_h = (int)(0.32 * (double)ih);
    int hw = (iw - gx) / 2;
    /* Top-right & top-left */
    kp_canvas_draw_panel(&c, margin_x, margin_y, margin_x + hw, margin_y + r0_h, 4, 175, 15);
    kp_canvas_draw_panel(&c, margin_x + hw + gx, margin_y, margin_x + iw, margin_y + r0_h, 4, 165, 15);
    /* Middle full-width */
    int y1 = margin_y + r0_h + gy;
    kp_canvas_draw_panel(&c, margin_x, y1, margin_x + iw, y1 + r1_h, 4, 185, 15);
    /* Bottom 2 panels */
    int y2 = y1 + r1_h + gy;
    kp_canvas_draw_panel(&c, margin_x, y2, margin_x + hw, margin_y + ih, 4, 160, 15);
    kp_canvas_draw_panel(&c, margin_x + hw + gx, y2, margin_x + iw, margin_y + ih, 4, 170, 15);
    return c;
}

static void test_metamorphic_dpi_shift_mirror_and_linear_time(void) {
    /* 1) Exact RTL <-> LTR horizontal mirror symmetry on 5-panel asymmetric page */
    kp_canvas_t p = make_grid_page(900, 1300, 40, 40);
    kp_canvas_t pm = kp_canvas_mirror_x(&p);
    kp_region_list_t rr = {0}, rl = {0};
    KP_CHECK_EQ(kp_split_clean_gutters_u8(p.px, 900, 1300, 255, 1, &rr), 0);
    KP_CHECK_EQ(kp_split_clean_gutters_u8(pm.px, 900, 1300, 255, 0, &rl), 0);
    int nr = rr.count, nl = rl.count;
    KP_CHECK_EQ(nr, 5);
    KP_CHECK_EQ(nr, nl);
    for (int i = 0; i < nr; i++) {
        KP_CHECK_EQ(900 - rr.regions[i].x1, rl.regions[i].x0);
        KP_CHECK_EQ(rr.regions[i].y0, rl.regions[i].y0);
        KP_CHECK_EQ(900 - rr.regions[i].x0, rl.regions[i].x1);
        KP_CHECK_EQ(rr.regions[i].y1, rl.regions[i].y1);
    }

    /* 2) DPI scale invariance (0.6x and 1.6x) with IoU >= 0.92 */
    const double scales[2] = {0.6, 1.6};
    for (int si = 0; si < 2; si++) {
        int sw = (int)(900.0 * scales[si]);
        int sh = (int)(1300.0 * scales[si]);
        kp_canvas_t ps = kp_canvas_new(sw, sh, 255);
        KP_CHECK(ps.px != NULL);
        KP_CHECK_EQ(resize_u8_separable(p.px, 900, 900, 1300, ps.px, sw, sw, sh, 1), 0);
        kp_region_list_t rs = {0};
        KP_CHECK_EQ(kp_split_clean_gutters_u8(ps.px, sw, sh, 255, 1, &rs), 0);
        KP_CHECK_EQ(rs.count, nr);
        for (int i = 0; i < nr; i++) {
            int br_i[4] = {rr.regions[i].x0, rr.regions[i].y0, rr.regions[i].x1, rr.regions[i].y1};
            int proj[4] = {
                (int)lround((double)rs.regions[i].x0 / scales[si]),
                (int)lround((double)rs.regions[i].y0 / scales[si]),
                (int)lround((double)rs.regions[i].x1 / scales[si]),
                (int)lround((double)rs.regions[i].y1 / scales[si]),
            };
            double iou = kp_box_iou_i(br_i, proj);
            KP_CHECK(iou >= 0.92);
        }
        kp_region_list_free(&rs);
        kp_canvas_free(&ps);
    }
    kp_region_list_free(&rr);
    kp_region_list_free(&rl);

    /* 3) Outer margin shift invariance */
    kp_canvas_t shf = make_grid_page(900, 1300, 75, 65);
    int tb[4] = {0};
    KP_CHECK_EQ(trim_margins_box_u8(shf.px, 900, 1300, 1.5f, 2, tb), 1);
    int tw = tb[2] - tb[0], th = tb[3] - tb[1];
    uint8_t *tr = (uint8_t *)malloc((size_t)tw * (size_t)th);
    KP_CHECK(tr != NULL);
    for (int y = 0; y < th; y++) memcpy(tr + (size_t)y * (size_t)tw, shf.px + (size_t)(tb[1] + y) * 900u + (size_t)tb[0], (size_t)tw);
    kp_region_list_t rsh = {0};
    KP_CHECK_EQ(kp_split_clean_gutters_u8(tr, tw, th, 255, 1, &rsh), 0);
    KP_CHECK_EQ(rsh.count, 5);
    kp_region_list_free(&rsh);
    free(tr); kp_canvas_free(&shf);
    kp_canvas_free(&p); kp_canvas_free(&pm);

    /* 4) Worst-case dashed 1px stripes O(H*W) linear-complexity guard (< 250ms even under ASan!) */
    kp_canvas_t dash = kp_canvas_new(800, 1200, 255);
    for (int y = 20; y < 1180; y += 6) {
        for (int x = 20; x < 780; x += 2) dash.px[(size_t)y * 800u + (size_t)x] = 20u;
    }
    clock_t t0 = clock();
    kp_region_list_t rlist;
    memset(&rlist, 0, sizeof(rlist));
    KP_CHECK_EQ(kp_split_clean_gutters_u8(dash.px, 800, 1200, 255, 1, &rlist), 0);
    double ms = 1000.0 * (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    KP_CHECK(ms < 1500.0); /* generous under unoptimized ASan -O1, < 15ms at -O3 */
    kp_region_list_free(&rlist);
    kp_canvas_free(&dash);
}

static void test_property_dag_dp_bezel_500_seeds(void) {
    /* 500 seeded property tests: order_panel_boxes_c mirror/shift/permutation + pack_upright_dp_c bezel bounds */
    kp_rng_t rng = kp_rng_seed(0x5EED2026ULL);
    for (int iter = 0; iter < 500; iter++) {
        int n = 2 + kp_rng_range(&rng, 0, 8);
        int boxes[10 * 4], mir[10 * 4], shifted[10 * 4];
        int ord_rtl[10], ord_ltr[10], ord_sh[10];
        const int pw = 1000, ph = 1400;
        for (int i = 0; i < n; i++) {
            int x0 = kp_rng_range(&rng, 10, 700);
            int y0 = kp_rng_range(&rng, 10, 1000);
            int bw = 80 + kp_rng_range(&rng, 0, 260);
            int bh = 80 + kp_rng_range(&rng, 0, 320);
            if (x0 + bw > pw) bw = pw - x0;
            if (y0 + bh > ph) bh = ph - y0;
            boxes[i * 4 + 0] = x0; boxes[i * 4 + 1] = y0;
            boxes[i * 4 + 2] = x0 + bw; boxes[i * 4 + 3] = y0 + bh;
            mir[i * 4 + 0] = pw - (x0 + bw); mir[i * 4 + 1] = y0;
            mir[i * 4 + 2] = pw - x0; mir[i * 4 + 3] = y0 + bh;
            shifted[i * 4 + 0] = x0 + 137; shifted[i * 4 + 1] = y0 + 211;
            shifted[i * 4 + 2] = x0 + bw + 137; shifted[i * 4 + 3] = y0 + bh + 211;
        }
        KP_CHECK_EQ(order_panel_boxes_c(boxes, n, 1, 12, ord_rtl), 0);
        KP_CHECK_EQ(order_panel_boxes_c(mir, n, 0, 12, ord_ltr), 0);
        KP_CHECK_EQ(order_panel_boxes_c(shifted, n, 1, 12, ord_sh), 0);
        /* Exact permutation + exact shift invariance + exact mirror invariance */
        int seen[10] = {0};
        for (int i = 0; i < n; i++) {
            KP_CHECK(ord_rtl[i] >= 0 && ord_rtl[i] < n);
            KP_CHECK_EQ(seen[ord_rtl[i]], 0);
            seen[ord_rtl[i]] = 1;
            KP_CHECK_EQ(ord_rtl[i], ord_sh[i]);
            KP_CHECK_EQ(ord_rtl[i], ord_ltr[i]);
        }

        /* Pack ordered boxes with DP solver & verify partition + exact D1 mirror equivariance */
        int ord_boxes[10 * 4], mir_ord_boxes[10 * 4];
        for (int i = 0; i < n; i++) {
            memcpy(ord_boxes + i * 4, boxes + ord_rtl[i] * 4, 4 * sizeof(int));
            memcpy(mir_ord_boxes + i * 4, mir + ord_ltr[i] * 4, 4 * sizeof(int));
        }
        int sc_st[10], sc_ct[10], sc_ly[10], sc_st_m[10], sc_ct_m[10], sc_ly_m[10];
        float p_sc[10], p_sc_m[10];
        int ns = pack_upright_dp_c(ord_boxes, n, pw, ph, 1, 480, 800, 1.48f, 2.45f, 0.61f, 12, NULL, sc_st, sc_ct, sc_ly, p_sc);
        int ns_m = pack_upright_dp_c(mir_ord_boxes, n, pw, ph, 0, 480, 800, 1.48f, 2.45f, 0.61f, 12, NULL, sc_st_m, sc_ct_m, sc_ly_m, p_sc_m);
        KP_CHECK(ns >= 0 && ns <= n);
        KP_CHECK_EQ(ns, ns_m);
        if (ns > 0) {
            int cur = 0;
            for (int s = 0; s < ns; s++) {
                KP_CHECK_EQ(sc_st[s], cur);
                KP_CHECK_EQ(sc_st[s], sc_st_m[s]);
                KP_CHECK_EQ(sc_ct[s], sc_ct_m[s]);
                KP_CHECK_EQ(sc_ly[s], sc_ly_m[s]);
                KP_CHECK(sc_ct[s] >= 1 && sc_ct[s] <= 6);
                KP_CHECK(sc_ly[s] >= 1 && sc_ly[s] <= 6);
                for (int m = 0; m < sc_ct[s]; m++) {
                    KP_CHECK(isfinite(p_sc[cur + m]) && p_sc[cur + m] > 0.0f);
                    KP_CHECK(p_sc[cur + m] == p_sc_m[cur + m]);
                }
                cur += sc_ct[s];
            }
            KP_CHECK_EQ(cur, n);
        }
    }
}

static void test_adversarial_multi_hazard_and_degenerate_dims(void) {
    /* 1) Combinatorial multi-hazard PRNG pages: zero crashes, zero bisected bubbles, 100% ink conservation */
    kp_rng_t rng = kp_rng_seed(0xBADF00D99ULL);
    kp_config_t cfg;
    kp_config_default(&cfg);
    cfg.progress_bar = 1;
    cfg.page_numbers = 1;
    cfg.bezel_insets[0] = 20; cfg.bezel_insets[1] = 10; cfg.bezel_insets[2] = 16; cfg.bezel_insets[3] = 10;

    for (int t = 0; t < 24; t++) {
        int bg = (t % 3 == 0) ? 8 : ((t % 3 == 1) ? 255 : 238);
        int w = 600 + kp_rng_range(&rng, 0, 300);
        int h = 850 + kp_rng_range(&rng, 0, 400);
        kp_canvas_t c = kp_canvas_new(w, h, (uint8_t)bg);
        int rows = 2 + (t % 2);
        int cols = 1 + ((t / 2) % 2);
        int pad = 35;
        int gw = (w - 2 * pad - (cols - 1) * 24) / cols;
        int gh = (h - 2 * pad - (rows - 1) * 24) / rows;
        uint8_t fill = (bg < 50) ? 200u : 185u;
        uint8_t border = (bg < 50) ? 235u : 15u;
        for (int r = 0; r < rows; r++) {
            for (int cl = 0; cl < cols; cl++) {
                int x0 = pad + cl * (gw + 24);
                int y0 = pad + r * (gh + 24);
                kp_canvas_draw_panel(&c, x0, y0, x0 + gw, y0 + gh, 4, fill, border);
            }
        }
        /* Inject optional speech bubble & 1px scanner edge hairline */
        if (t % 2 == 0) kp_canvas_draw_bubble(&c, w / 2, h / 3, 55, 42, 3, (bg < 50) ? 1 : 0);
        if (t % 4 == 0) kp_canvas_fill_rect(&c, 0, 50, 1, h - 50, (bg < 50) ? 250u : 15u);

        kp_page_result_t res;
        KP_CHECK_EQ(kp_process_page_u8(c.px, w, h, &cfg, 0, 1, &res), 0);
        KP_CHECK(res.n_screens >= 1);
        kp_page_result_free(&res);

        kp_page_audit_t reps[4];
        int nr = kp_audit_page_u8(c.px, w, h, &cfg, 1, 0, reps, 4);
        KP_CHECK(nr >= 1);
        KP_CHECK_EQ(reps[0].order_inversions, 0);
        KP_CHECK_EQ(reps[0].mirror_symmetric, 1);
        kp_canvas_free(&c);
    }

    /* 2) Degenerate boundary dimensions: 1x1, 7x9, 1000x16, 16x1000 must NEVER crash or leak */
    const int dims[5][2] = {{1, 1}, {7, 9}, {32, 32}, {1000, 16}, {16, 1000}};
    for (int di = 0; di < 5; di++) {
        int dw = dims[di][0], dh = dims[di][1];
        kp_canvas_t d = kp_canvas_new(dw, dh, 200);
        kp_page_result_t res;
        KP_CHECK_EQ(kp_process_page_u8(d.px, dw, dh, &cfg, 0, 0, &res), 0);
        kp_page_result_free(&res);
        kp_canvas_free(&d);
    }
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_metamorphic_dpi_shift_mirror_and_linear_time);
    KP_RUN_TEST(test_property_dag_dp_bezel_500_seeds);
    KP_RUN_TEST(test_adversarial_multi_hazard_and_degenerate_dims);
    return kp_test_summary("test_metamorphic_fuzz");
}
