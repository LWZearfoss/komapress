/* =========================================================================
 * Native C11 Tests: Variational Quotient-Graph Anisotropic TV-L1 Engine,
 * Exact-D1 Global Top-2 Geodesic Metric, Photometry & Regression Matrix
 * ========================================================================= */

#include "kp_internal.h"
#include "kp_seg_internal.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void fill_soft_rect_s8(uint8_t *m, int mw, int mh, int W, int H,
                              double x0, double y0, double x1, double y1,
                              double sigma_cells, uint8_t peak) {
    double sx = (double)W / (double)mw, sy = (double)H / (double)mh;
    double sig_x = sigma_cells * sx, sig_y = sigma_cells * sy;
    for (int my = 0; my < mh; my++) {
        double py = ((double)my + 0.5) * sy;
        double dy = (py < y0) ? (y0 - py) : ((py > y1) ? (py - y1) : -fmin(py - y0, y1 - py));
        for (int mx = 0; mx < mw; mx++) {
            double px = ((double)mx + 0.5) * sx;
            double dx = (px < x0) ? (x0 - px) : ((px > x1) ? (px - x1) : -fmin(px - x0, x1 - px));
            double sd = (dx > 0.0 && dy > 0.0) ? hypot(dx / sig_x, dy / sig_y) : fmax(dx / sig_x, dy / sig_y);
            int val = (int)lrint((1.0 / (1.0 + exp(sd * 2.2))) * (double)peak);
            if (val < 1) val = 0;
            if (val > 255) val = 255;
            size_t idx = (size_t)my * (size_t)mw + (size_t)mx;
            if ((uint8_t)val > m[idx]) m[idx] = (uint8_t)val;
        }
    }
}

static void fill_mask_rect(uint8_t *m, int w, int h, int x0, int y0, int x1, int y1, uint8_t val) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > w) x1 = w;
    if (y1 > h) y1 = h;
    for (int y = y0; y < y1; y++) {
        memset(m + (size_t)y * (size_t)w + (size_t)x0, val, (size_t)(x1 - x0));
    }
}

static void mirror_masks_x(const uint8_t *src, uint8_t *dst, int count, int w, int h) {
    size_t plane = (size_t)w * (size_t)h;
    for (int i = 0; i < count; i++) {
        const uint8_t *s = src + (size_t)i * plane;
        uint8_t *d = dst + (size_t)i * plane;
        for (int y = 0; y < h; y++) {
            const uint8_t *sr = s + (size_t)y * (size_t)w;
            uint8_t *dr = d + (size_t)y * (size_t)w;
            for (int x = 0; x < w; x++) dr[w - 1 - x] = sr[x];
        }
    }
}

static int region_owns_px(const kp_region_list_t *rl, int idx, int x, int y) {
    const kp_region_t *r = &rl->regions[idx];
    if (x < r->x0 || x >= r->x1 || y < r->y0 || y >= r->y1) return 0;
    if (r->mask_offset < 0) return 1;
    return rl->masks_u8[(size_t)r->mask_offset + (size_t)(y - r->y0) * (size_t)r->mask_w + (size_t)(x - r->x0)] != 0u;
}

static int count_region_rect_ink(const kp_canvas_t *c, const kp_region_list_t *rl, int idx,
                                 int x0, int y0, int x1, int y1, int is_dark) {
    int cnt = 0;
    for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
            uint8_t v = c->px[(size_t)y * (size_t)c->w + (size_t)x];
            int ink = is_dark ? (v > 65u) : (v < 155u);
            if (ink && region_owns_px(rl, idx, x, y)) cnt++;
        }
    }
    return cnt;
}

static void assert_d1_region_lists_exact(const kp_region_list_t *r_rtl, const kp_region_list_t *r_ltr,
                                         int W, int H) {
    (void)H;
    KP_CHECK_EQ(r_rtl->count, r_ltr->count);
    for (int i = 0; i < r_rtl->count; i++) {
        const kp_region_t *a = &r_rtl->regions[i];
        const kp_region_t *b = &r_ltr->regions[i];
        KP_CHECK_EQ(b->x0, W - a->x1);
        KP_CHECK_EQ(b->x1, W - a->x0);
        KP_CHECK_EQ(b->y0, a->y0);
        KP_CHECK_EQ(b->y1, a->y1);
        KP_CHECK_EQ(a->mask_offset >= 0, b->mask_offset >= 0);
        if (a->mask_offset >= 0 && b->mask_offset >= 0) {
            KP_CHECK_EQ(a->mask_w, b->mask_w);
            KP_CHECK_EQ(a->mask_h, b->mask_h);
            const uint8_t *ma = r_rtl->masks_u8 + a->mask_offset;
            const uint8_t *mb = r_ltr->masks_u8 + b->mask_offset;
            for (int y = 0; y < a->mask_h; y++) {
                for (int x = 0; x < a->mask_w; x++) {
                    KP_CHECK_EQ(ma[(size_t)y * (size_t)a->mask_w + (size_t)x],
                                mb[(size_t)y * (size_t)b->mask_w + (size_t)(b->mask_w - 1 - x)]);
                }
            }
        }
    }
}

/* T01: Bit-exact 0-ULP D1 horizontal mirror equivariance on asymmetric composite page */
static void test_t01_exact_d1_mirror_equivariance(void) {
    const int W = 420, H = 600;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    /* Asymmetric 3-panel layout: top-left, top-right, bottom-wide + protruding balloon + gutter SFX */
    kp_canvas_draw_panel(&c, 22, 20, 196, 286, 4, 185, 14);
    kp_canvas_draw_panel(&c, 218, 20, 398, 286, 4, 175, 14);
    kp_canvas_draw_panel(&c, 22, 316, 398, 578, 4, 170, 14);
    /* Protruding speech balloon owned by top-right panel extending across gutter into bottom panel */
    kp_canvas_fill_rect(&c, 268, 240, 344, 348, 12);
    kp_canvas_fill_rect(&c, 271, 243, 341, 345, 255);
    for (int gy = 256; gy < 332; gy += 14) kp_canvas_fill_rect(&c, 286, gy, 326, gy + 6, 18);
    /* Bold gutter SFX protruding from top-left panel */
    kp_canvas_fill_rect(&c, 58, 276, 142, 306, 16);

    kp_canvas_t cm = kp_canvas_mirror_x(&c);

    size_t np = (size_t)W * (size_t)H;
    uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
    uint8_t *pmM = (uint8_t *)calloc(3u * np, 1u);
    uint8_t *bm = (uint8_t *)calloc(np, 1u);
    uint8_t *bmM = (uint8_t *)calloc(np, 1u);
    KP_CHECK(pm && pmM && bm && bmM);

    /* Soft neural probability skirts extending slightly into gutters */
    fill_mask_rect(pm + 0 * np, W, H, 16, 16, 206, 294, 48);
    fill_mask_rect(pm + 0 * np, W, H, 22, 20, 196, 286, 240);
    fill_mask_rect(pm + 1 * np, W, H, 210, 16, 404, 296, 42);
    fill_mask_rect(pm + 1 * np, W, H, 218, 20, 398, 286, 242);
    fill_mask_rect(pm + 2 * np, W, H, 16, 308, 404, 584, 44);
    fill_mask_rect(pm + 2 * np, W, H, 22, 316, 398, 578, 238);
    fill_mask_rect(bm, W, H, 268, 240, 344, 348, 240);

    mirror_masks_x(pm, pmM, 3, W, H);
    mirror_masks_x(bm, bmM, 1, W, H);

    float pconf[3] = {0.93f, 0.94f, 0.92f};
    float bconf[1] = {0.91f};
    int tb[4] = {58, 276, 142, 306};
    int tbM[4] = {W - 142, 276, W - 58, 306};

    kp_region_list_t r_rtl, r_ltr;
    memset(&r_rtl, 0, sizeof(r_rtl));
    memset(&r_ltr, 0, sizeof(r_ltr));
    KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 3, bm, bconf, 1, tb, 1, W, H, 255, 1, &r_rtl), 0);
    KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pmM, pconf, 3, bmM, bconf, 1, tbM, 1, W, H, 255, 0, &r_ltr), 0);
    KP_CHECK_EQ(r_rtl.count, 3);
    KP_CHECK_EQ(r_ltr.count, 3);

    for (int i = 0; i < 3; i++) {
        const kp_region_t *a = &r_rtl.regions[i];
        const kp_region_t *b = &r_ltr.regions[i];
        KP_CHECK_EQ(b->x0, W - a->x1);
        KP_CHECK_EQ(b->x1, W - a->x0);
        KP_CHECK_EQ(b->y0, a->y0);
        KP_CHECK_EQ(b->y1, a->y1);
        KP_CHECK_EQ(a->mask_offset >= 0, b->mask_offset >= 0);
        if (a->mask_offset >= 0) {
            KP_CHECK_EQ(a->mask_w, b->mask_w);
            KP_CHECK_EQ(a->mask_h, b->mask_h);
            const uint8_t *ma = r_rtl.masks_u8 + a->mask_offset;
            const uint8_t *mb = r_ltr.masks_u8 + b->mask_offset;
            for (int y = 0; y < a->mask_h; y++) {
                for (int x = 0; x < a->mask_w; x++) {
                    KP_CHECK_EQ(ma[(size_t)y * (size_t)a->mask_w + (size_t)x],
                                mb[(size_t)y * (size_t)b->mask_w + (size_t)(b->mask_w - 1 - x)]);
                }
            }
        }
    }

    kp_region_list_free(&r_rtl);
    kp_region_list_free(&r_ltr);
    free(pm); free(pmM); free(bm); free(bmM);
    kp_canvas_free(&c); kp_canvas_free(&cm);
}

/* T02: min2 commutative/associative monoid + physically monotone geodesic metric bounds */
static void test_t02_min2_monoid_and_geo_metric_bounds(void) {
    const int32_t INF = 0x3FFFFFFF;
    /* Commutativity & associativity of top-2 merge across all label/distance tie patterns */
    const int32_t dists[5] = {0, 17, 17, 42, 100};
    const int8_t  lbls[5]  = {2,  1,  3,  1,   0};
    for (int a = 0; a < 5; a++) {
        for (int b = 0; b < 5; b++) {
            for (int c = 0; c < 5; c++) {
                int32_t d1_ab = INF, d2_ab = INF, d1_ba = INF, d2_ba = INF;
                int8_t  k1_ab = 127, k2_ab = 127, k1_ba = 127, k2_ba = 127;
                kp_seg_min2_merge_c(&d1_ab, &k1_ab, &d2_ab, &k2_ab, dists[a], lbls[a], INF);
                kp_seg_min2_merge_c(&d1_ab, &k1_ab, &d2_ab, &k2_ab, dists[b], lbls[b], INF);
                kp_seg_min2_merge_c(&d1_ab, &k1_ab, &d2_ab, &k2_ab, dists[c], lbls[c], INF);

                kp_seg_min2_merge_c(&d1_ba, &k1_ba, &d2_ba, &k2_ba, dists[c], lbls[c], INF);
                kp_seg_min2_merge_c(&d1_ba, &k1_ba, &d2_ba, &k2_ba, dists[b], lbls[b], INF);
                kp_seg_min2_merge_c(&d1_ba, &k1_ba, &d2_ba, &k2_ba, dists[a], lbls[a], INF);

                KP_CHECK_EQ(d1_ab, d1_ba);
                KP_CHECK_EQ(k1_ab, k1_ba);
                KP_CHECK_EQ(d2_ab, d2_ba);
                KP_CHECK_EQ(k2_ab, k2_ba);
                if (d2_ab < INF) {
                    KP_CHECK(k1_ab != k2_ab);
                    KP_CHECK(d1_ab < d2_ab || (d1_ab == d2_ab && k1_ab < k2_ab));
                }
            }
        }
    }

    /* Exhaustive corner bounds: 1 <= c <= 2160 < 4096 (zero Dial ring bucket aliasing!) */
    int32_t c_min = 999999, c_max = -1;
    const int32_t walls[4] = {-10, 1, 210, 9999};
    const uint8_t pvs[4] = {0, 64, 199, 255};
    const uint8_t pos[4] = {0, 128, 255, 255};
    const int32_t ridges[4] = {-5, 0, 240, 9999};
    for (int iw = 0; iw < 4; iw++) {
        for (int ip = 0; ip < 4; ip++) {
            for (int io = 0; io < 4; io++) {
                for (uint8_t iu = 0; iu <= 1; iu++) {
                    for (uint8_t iv = 0; iv <= 1; iv++) {
                        for (int ir = 0; ir < 4; ir++) {
                            int32_t c = kp_seg_geo_step_metric_c(walls[iw], pvs[ip], pos[io], iu, iv, ridges[ir]);
                            KP_CHECK(c >= 1 && c < 4096);
                            if (c < c_min) c_min = c;
                            if (c > c_max) c_max = c;
                        }
                    }
                }
            }
        }
    }
    KP_CHECK_EQ(c_min, 1);
    KP_CHECK(c_max <= 2200);

    /* Physically monotone hierarchy: open interior << drawn frame wall << gutter crossing */
    int32_t c_interior = kp_seg_geo_step_metric_c(1, 240, 0, 1, 1, 0);
    int32_t c_frame3px = 3 * kp_seg_geo_step_metric_c(350, 220, 0, 1, 1, 0);
    int32_t c_frame5px = 5 * kp_seg_geo_step_metric_c(360, 220, 0, 1, 1, 0);
    int32_t c_gutter15 = kp_seg_geo_step_metric_c(1, 0, 0, 1, 0, 0)
                       + 13 * kp_seg_geo_step_metric_c(1, 0, 0, 0, 0, 0)
                       + kp_seg_geo_step_metric_c(350, 0, 240, 0, 1, 0);
    KP_CHECK_EQ(c_interior, 1);
    KP_CHECK(c_interior * 50 < c_frame3px);
    KP_CHECK(c_frame5px < c_gutter15);
}

/* T03: Duchi Euclidean simplex projection axioms (non-negativity, sum=1, permutation equivariance, idempotency) */
static void test_t03_duchi_simplex_projection_axioms(void) {
    const float vecs[4][5] = {
        {2.5f, -1.0f, 0.3f, 2.5f, -4.0f},
        {-10.0f, -10.0f, -10.0f, -10.0f, -10.0f},
        {0.0f, 0.0f, 1.0f, 0.0f, 0.0f},
        {0.1f, 0.2f, 0.3f, 0.4f, 0.5f},
    };
    const int perm[5] = {3, 0, 4, 1, 2};
    for (int t = 0; t < 4; t++) {
        float out[5] = {0}, out2[5] = {0}, pv[5] = {0}, pout[5] = {0};
        kp_seg_project_simplex_c(vecs[t], 5, out);
        double sum = 0.0;
        for (int i = 0; i < 5; i++) {
            KP_CHECK(out[i] >= 0.0f && out[i] <= 1.00001f);
            sum += (double)out[i];
        }
        KP_CHECK_NEAR(sum, 1.0, 1e-5);

        /* Idempotency: Pi(Pi(v)) == Pi(v) */
        kp_seg_project_simplex_c(out, 5, out2);
        for (int i = 0; i < 5; i++) KP_CHECK_NEAR(out[i], out2[i], 1e-5);

        /* Permutation equivariance: Pi(P*v) == P*Pi(v) */
        for (int i = 0; i < 5; i++) pv[i] = vecs[t][perm[i]];
        kp_seg_project_simplex_c(pv, 5, pout);
        for (int i = 0; i < 5; i++) KP_CHECK_NEAR(pout[i], out[perm[i]], 1e-5);
    }
}

/* T04: PDHG Q20 dual flux antisymmetry, box constraint |q| <= w/2, and Lemma 2 contraction tau * deg <= 0.98 < 1 */
static void test_t04_pdhg_flux_antisymmetry_and_contraction(void) {
    const float qs[5] = {-0.4f, -0.1f, 0.0f, 0.25f, 0.5f};
    const float us[4] = {0.0f, 0.25f, 0.7f, 1.0f};
    const float ws[3] = {0.025f, 0.5f, 1.0f};
    for (int iq = 0; iq < 5; iq++) {
        for (int iu = 0; iu < 4; iu++) {
            for (int iv = 0; iv < 4; iv++) {
                for (int iw = 0; iw < 3; iw++) {
                    float q1 = 0.0f, q2 = 0.0f;
                    int64_t f1 = kp_seg_pdhg_dual_flux_q20_c(qs[iq], us[iu], us[iv], ws[iw], &q1);
                    int64_t f2 = kp_seg_pdhg_dual_flux_q20_c(-qs[iq], us[iv], us[iu], ws[iw], &q2);
                    KP_CHECK_EQ(f1, -f2);
                    KP_CHECK(fabsf(q1) <= 0.5f * ws[iw] + 1e-6f);
                }
            }
        }
    }
    const int64_t degs[5] = {0, 10000, 1048576, 4 * 1048576, 64 * 1048576};
    for (int i = 0; i < 5; i++) {
        float tau = kp_seg_pdhg_primal_tau_c(degs[i]);
        KP_CHECK(tau > 0.0f && isfinite(tau));
        double dw = (double)degs[i] / 1048576.0;
        if (dw >= 0.05) KP_CHECK((double)tau * dw <= 0.9801);
    }
}

/* T05: Cross-gutter blurry neural skirt anti-peeling (neighbor's 2px black frame stays 100% intact) */
static void test_t05_cross_gutter_skirt_anti_peeling(void) {
    const int W = 400, H = 500;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    /* Two framed panels separated by a 22px clean white gutter at y=240..262 */
    kp_canvas_draw_panel(&c, 30, 30, 370, 240, 2, 185, 12);
    kp_canvas_draw_panel(&c, 30, 262, 370, 470, 2, 180, 12);

    size_t np = (size_t)W * (size_t)H;
    uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
    KP_CHECK(pm != NULL);
    /* Panel 0 has blurry neural skirt (pm=28) bleeding across gutter directly onto Panel 1's top 2px border! */
    fill_mask_rect(pm + 0 * np, W, H, 24, 24, 376, 268, 28);
    fill_mask_rect(pm + 0 * np, W, H, 30, 30, 370, 240, 240);
    /* Panel 1 has slightly under-predicted neural mask starting 1px inside its 2px top border */
    fill_mask_rect(pm + 1 * np, W, H, 30, 263, 370, 470, 240);
    float pconf[2] = {0.95f, 0.95f};

    kp_region_list_t rl;
    memset(&rl, 0, sizeof(rl));
    KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
    KP_CHECK_EQ(rl.count, 2);

    /* Panel 0 (top) must NOT steal ANY pixel of Panel 1's top frame wall (y=262..264) */
    int stolen = count_region_rect_ink(&c, &rl, 0, 30, 262, 370, 264, 0);
    int kept_b = count_region_rect_ink(&c, &rl, 1, 30, 262, 370, 264, 0);
    KP_CHECK_EQ(stolen, 0);
    KP_CHECK_EQ(kept_b, 340 * 2);

    int erased_px = 0, erased_max = 0;
    KP_CHECK_EQ(kp_audit_mask_erased_ink_u8(c.px, W, H, &rl, 255, &erased_px, &erased_max), 0);
    KP_CHECK_EQ(erased_px, 0);

    kp_region_list_free(&rl);
    free(pm);
    kp_canvas_free(&c);
}

/* T06: Thick 5px hand-drawn black frame vs wide 36px gutter physical monotonicity */
static void test_t06_thick_frame_vs_wide_gutter_monotonicity(void) {
    const int W = 440, H = 560;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    /* Thick 5px hand-drawn frame on Panel 0 + wide 36px gutter + Panel 1 */
    kp_canvas_draw_panel(&c, 32, 32, 408, 256, 5, 195, 10);
    kp_canvas_draw_panel(&c, 32, 292, 408, 528, 5, 185, 10);

    size_t np = (size_t)W * (size_t)H;
    uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
    KP_CHECK(pm != NULL);
    /* Neural mask slightly inset inside the thick 5px frame (tests frame-to-interior adhesion!) */
    fill_mask_rect(pm + 0 * np, W, H, 38, 38, 402, 250, 240);
    fill_mask_rect(pm + 1 * np, W, H, 38, 298, 402, 522, 240);
    float pconf[2] = {0.93f, 0.93f};

    kp_region_list_t rl;
    memset(&rl, 0, sizeof(rl));
    KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
    KP_CHECK_EQ(rl.count, 2);

    /* Entire outer 5px frame of Panel 0 belongs to Panel 0; Panel 1's entire 5px frame belongs to Panel 1 */
    int p0_bot = count_region_rect_ink(&c, &rl, 0, 32, 251, 408, 256, 0);
    int p1_top = count_region_rect_ink(&c, &rl, 1, 32, 292, 408, 297, 0);
    KP_CHECK_EQ(p0_bot, 376 * 5);
    KP_CHECK_EQ(p1_top, 376 * 5);
    KP_CHECK_EQ(count_region_rect_ink(&c, &rl, 0, 32, 292, 408, 297, 0), 0);
    KP_CHECK_EQ(count_region_rect_ink(&c, &rl, 1, 32, 251, 408, 256, 0), 0);

    kp_region_list_free(&rl);
    free(pm);
    kp_canvas_free(&c);

    /* 06B: Internal-object oversplit inside an unbroken outer panel frame is cleanly merged back */
    {
        kp_canvas_t ov = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&ov, 32, 32, 408, 256, 4, 185, 12);
        kp_canvas_draw_panel(&ov, 32, 296, 408, 528, 4, 180, 12);
        uint8_t *pm3 = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm3 != NULL);
        /* Top panel mistakenly split into 2 overlapping horizontal boxes inside unbroken outer frame */
        fill_mask_rect(pm3 + 0 * np, W, H, 32, 32, 260, 256, 240);
        fill_mask_rect(pm3 + 1 * np, W, H, 180, 32, 408, 256, 240);
        fill_mask_rect(pm3 + 2 * np, W, H, 32, 296, 408, 528, 240);
        float cf3[3] = {0.92f, 0.91f, 0.94f};
        kp_region_list_t rl3;
        memset(&rl3, 0, sizeof(rl3));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(ov.px, W, H, pm3, cf3, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl3), 0);
        KP_CHECK_EQ(rl3.count, 2);
        kp_region_list_free(&rl3);
        free(pm3);
        kp_canvas_free(&ov);
    }
}

/* T07: T-junction waveguide immunity (touching perpendicular frame walls cannot steal across T-junction) */
static void test_t07_t_junction_waveguide_immunity(void) {
    const int W = 440, H = 560;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    /* Top-left and top-right panels touching a shared bottom-wide panel with zero gutter gap (T-junction!) */
    kp_canvas_draw_panel(&c, 28, 28, 218, 260, 4, 185, 12);
    kp_canvas_draw_panel(&c, 222, 28, 412, 260, 4, 180, 12);
    kp_canvas_draw_panel(&c, 28, 260, 412, 532, 4, 175, 12); /* bottom panel top border touches top panels! */

    size_t np = (size_t)W * (size_t)H;
    uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
    KP_CHECK(pm != NULL);
    /* Top-right panel (idx 0 in RTL) has slightly soft skirt touching the T-junction */
    fill_mask_rect(pm + 0 * np, W, H, 218, 24, 416, 264, 32);
    fill_mask_rect(pm + 0 * np, W, H, 222, 28, 412, 260, 240);
    fill_mask_rect(pm + 1 * np, W, H, 24, 24, 222, 264, 32);
    fill_mask_rect(pm + 1 * np, W, H, 28, 28, 218, 260, 240);
    fill_mask_rect(pm + 2 * np, W, H, 28, 260, 412, 532, 240);
    float pconf[3] = {0.95f, 0.95f, 0.95f};

    kp_region_list_t rl;
    memset(&rl, 0, sizeof(rl));
    KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
    KP_CHECK_EQ(rl.count, 3);

    /* Top-right panel (regions[0]) MUST NOT waveguide-climb into top-left panel's frame (x < 210) */
    int climbed_left = count_region_rect_ink(&c, &rl, 0, 28, 28, 200, 260, 0);
    /* Bottom panel (regions[2]) must keep its lower body intact without waveguide stealing from top */
    int bot_stolen = count_region_rect_ink(&c, &rl, 0, 28, 270, 412, 532, 0)
                   + count_region_rect_ink(&c, &rl, 1, 28, 270, 412, 532, 0);
    KP_CHECK_EQ(climbed_left, 0);
    KP_CHECK_EQ(bot_stolen, 0);

    double cov = 0.0, dfr = 0.0; int dpx = 0, dmax = 0;
    KP_CHECK_EQ(kp_audit_overlap_conservation_u8(c.px, W, H, &rl, 255, &cov, &dpx, &dfr, &dmax), 0);
    KP_CHECK_EQ(dpx, 0);
    KP_CHECK(cov >= 0.99);

    kp_region_list_free(&rl);
    free(pm);
    kp_canvas_free(&c);
}

/* T08: Cross-gutter katakana & protruding SFX atomic ownership (zero bisection, zero duplicate) */
static void test_t08_cross_gutter_sfx_atomic_ownership(void) {
    const int W = 420, H = 560;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&c, 30, 30, 390, 250, 4, 185, 14);
    kp_canvas_draw_panel(&c, 30, 290, 390, 530, 4, 180, 14);
    /* Bold katakana-like SFX protruding down from top panel across the gutter into bottom panel */
    kp_canvas_fill_rect(&c, 150, 224, 168, 304, 16);
    kp_canvas_fill_rect(&c, 150, 224, 210, 238, 16);
    kp_canvas_fill_rect(&c, 192, 224, 210, 304, 16);

    size_t np = (size_t)W * (size_t)H;
    uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
    KP_CHECK(pm != NULL);
    fill_mask_rect(pm + 0 * np, W, H, 30, 30, 390, 255, 240);
    fill_mask_rect(pm + 1 * np, W, H, 30, 285, 390, 530, 240);
    float pconf[2] = {0.94f, 0.94f};
    int tbox[4] = {148, 222, 212, 306};

    kp_region_list_t rl;
    memset(&rl, 0, sizeof(rl));
    KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 2, NULL, NULL, 0, tbox, 1, W, H, 255, 1, &rl), 0);
    KP_CHECK_EQ(rl.count, 2);

    /* Entire protruding SFX strokes (both legs + crossbar) must belong atomically to ONE panel,
     * while Panel 1's own horizontal border between the two legs (x=168..192, y=290..294) stays intact! */
    int sfx_p0 = count_region_rect_ink(&c, &rl, 0, 150, 224, 168, 304, 0)
               + count_region_rect_ink(&c, &rl, 0, 192, 224, 210, 304, 0)
               + count_region_rect_ink(&c, &rl, 0, 168, 224, 192, 238, 0);
    int sfx_p1 = count_region_rect_ink(&c, &rl, 1, 150, 224, 168, 304, 0)
               + count_region_rect_ink(&c, &rl, 1, 192, 224, 210, 304, 0)
               + count_region_rect_ink(&c, &rl, 1, 168, 224, 192, 238, 0);
    KP_CHECK((sfx_p0 > 2000 && sfx_p1 == 0) || (sfx_p1 > 2000 && sfx_p0 == 0));
    /* Neighbor's own 4px horizontal border between the two katakana legs is NOT hole-punched! */
    KP_CHECK_EQ(count_region_rect_ink(&c, &rl, 1, 168, 290, 192, 294, 0), 24 * 4);

    double cov = 0.0, dfr = 0.0; int dpx = 0, dmax = 0;
    KP_CHECK_EQ(kp_audit_overlap_conservation_u8(c.px, W, H, &rl, 255, &cov, &dpx, &dfr, &dmax), 0);
    KP_CHECK_EQ(dpx, 0);

    kp_region_list_free(&rl);
    free(pm);
    kp_canvas_free(&c);
}

/* T09: Open-neck protruding speech balloon atomicity (Mode 2 constrained bright-interior BFS) */
static void test_t09_open_neck_protruding_balloon_atomicity(void) {
    const int W = 440, H = 560;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&c, 28, 28, 412, 256, 4, 175, 14);
    kp_canvas_draw_panel(&c, 28, 286, 412, 532, 4, 170, 14);
    /* Open-neck white speech balloon anchored deep inside Panel 0, protruding into Panel 1 with a gap in its rim */
    kp_canvas_fill_rect(&c, 160, 160, 280, 336, 12);
    kp_canvas_fill_rect(&c, 163, 163, 277, 333, 255);
    /* Open neck at top connecting white interior straight to panel interior */
    kp_canvas_fill_rect(&c, 200, 158, 240, 166, 255);
    /* Dialogue text inside BOTH upper and lower halves of the protruding balloon */
    for (int gy = 180; gy < 316; gy += 16) kp_canvas_fill_rect(&c, 186, gy, 254, gy + 7, 18);

    size_t np = (size_t)W * (size_t)H;
    uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
    uint8_t *bm = (uint8_t *)calloc(np, 1u);
    KP_CHECK(pm && bm);
    fill_mask_rect(pm + 0 * np, W, H, 28, 28, 412, 256, 240);
    fill_mask_rect(pm + 1 * np, W, H, 28, 286, 412, 532, 240);
    fill_mask_rect(bm, W, H, 160, 160, 280, 336, 240);
    float pconf[2] = {0.95f, 0.95f};
    float bconf[1] = {0.93f};

    kp_region_list_t rl;
    memset(&rl, 0, sizeof(rl));
    KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 2, bm, bconf, 1, NULL, 0, W, H, 255, 1, &rl), 0);
    KP_CHECK_EQ(rl.count, 2);

    /* Balloon text across BOTH halves owned 100% by Panel 0 and 0% by Panel 1! */
    int txt_p0 = count_region_rect_ink(&c, &rl, 0, 180, 175, 260, 325, 0);
    int txt_p1 = count_region_rect_ink(&c, &rl, 1, 180, 175, 260, 325, 0);
    KP_CHECK(txt_p0 > 2000);
    KP_CHECK_EQ(txt_p1, 0);

    int bt = 0, bb = 0;
    KP_CHECK_EQ(kp_audit_bubble_text_bisection_u8(c.px, W, H, &rl, &bt, &bb), 0);
    KP_CHECK_EQ(bt, 0);
    KP_CHECK_EQ(bb, 0);

    kp_region_list_free(&rl);
    free(pm); free(bm);
    kp_canvas_free(&c);
}

/* T10: Dark-substrate white balloon & dark-page segmentation (bg_val == 0) */
static void test_t10_dark_substrate_white_balloon(void) {
    const int W = 420, H = 560;
    kp_canvas_t c = kp_canvas_new(W, H, 8);
    /* Two white-bordered panels on a dark flashback substrate */
    kp_canvas_draw_panel(&c, 28, 28, 392, 256, 3, 175, 242);
    kp_canvas_draw_panel(&c, 28, 294, 392, 532, 3, 165, 242);
    /* Protruding white speech balloon touching top panel's white bottom border */
    kp_canvas_fill_rect(&c, 150, 200, 270, 324, 252);
    for (int gy = 216; gy < 310; gy += 16) kp_canvas_fill_rect(&c, 174, gy, 246, gy + 7, 16);

    size_t np = (size_t)W * (size_t)H;
    uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
    uint8_t *bm = (uint8_t *)calloc(np, 1u);
    KP_CHECK(pm && bm);
    fill_mask_rect(pm + 0 * np, W, H, 28, 28, 392, 256, 240);
    fill_mask_rect(pm + 1 * np, W, H, 28, 294, 392, 532, 240);
    fill_mask_rect(bm, W, H, 150, 200, 270, 324, 240);
    float pconf[2] = {0.94f, 0.94f};
    float bconf[1] = {0.92f};

    kp_region_list_t rl;
    memset(&rl, 0, sizeof(rl));
    KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 2, bm, bconf, 1, NULL, 0, W, H, 0, 1, &rl), 0);
    KP_CHECK_EQ(rl.count, 2);

    /* Balloon stays cleanly with Panel 0 without bleeding across Panel 1's lower body */
    int p0_in_p1_lower = count_region_rect_ink(&c, &rl, 0, 28, 340, 392, 532, 1);
    KP_CHECK_EQ(p0_in_p1_lower, 0);
    KP_CHECK(rl.regions[0].y1 >= 320);

    int erased_px = 0, erased_max = 0;
    KP_CHECK_EQ(kp_audit_mask_erased_ink_u8(c.px, W, H, &rl, 0, &erased_px, &erased_max), 0);
    KP_CHECK_EQ(erased_px, 0);

    kp_region_list_free(&rl);
    free(pm); free(bm);
    kp_canvas_free(&c);
}

/* T11: Strict inset-over-host & 3-level nested insets (permutation-invariant nesting) */
static void test_t11_nested_insets_permutation_invariant(void) {
    const int W = 480, H = 480;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    /* Outer host A, middle inset B strictly inside A, inner inset C strictly inside B */
    kp_canvas_draw_panel(&c, 20, 20, 460, 460, 4, 200, 12);
    kp_canvas_fill_rect(&c, 108, 108, 372, 372, 255);
    kp_canvas_draw_panel(&c, 120, 120, 360, 360, 4, 175, 12);
    kp_canvas_fill_rect(&c, 184, 184, 296, 296, 255);
    kp_canvas_draw_panel(&c, 196, 196, 284, 284, 4, 150, 12);

    size_t np = (size_t)W * (size_t)H;
    const int boxes[3][4] = {{20, 20, 460, 460}, {120, 120, 360, 360}, {196, 196, 284, 284}};
    const int perms[6][3] = {{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
    uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
    KP_CHECK(pm != NULL);
    float pconf[3] = {0.94f, 0.94f, 0.94f};

    for (int pi = 0; pi < 6; pi++) {
        memset(pm, 0, 3u * np);
        for (int k = 0; k < 3; k++) {
            const int *b = boxes[perms[pi][k]];
            fill_mask_rect(pm + (size_t)k * np, W, H, b[0], b[1], b[2], b[3], 240);
        }
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);

        /* Identify A, B, C by bounding-box area */
        int iA = -1, iB = -1, iC = -1;
        for (int k = 0; k < 3; k++) {
            int bw = rl.regions[k].x1 - rl.regions[k].x0;
            if (bw > 400) iA = k;
            else if (bw > 180) iB = k;
            else iC = k;
        }
        KP_CHECK(iA >= 0 && iB >= 0 && iC >= 0);
        /* C owns center (240,240); B owns annulus (140,140) but NOT (240,240); A owns (40,40) but NOT (140,140) or (240,240) */
        KP_CHECK(region_owns_px(&rl, iC, 240, 240) && !region_owns_px(&rl, iB, 240, 240) && !region_owns_px(&rl, iA, 240, 240));
        KP_CHECK(region_owns_px(&rl, iB, 140, 140) && !region_owns_px(&rl, iA, 140, 140));
        KP_CHECK(region_owns_px(&rl, iA, 40, 40));

        double cov = 0.0, dfr = 0.0; int dpx = 0, dmax = 0;
        KP_CHECK_EQ(kp_audit_overlap_conservation_u8(c.px, W, H, &rl, 255, &cov, &dpx, &dfr, &dmax), 0);
        KP_CHECK_EQ(dpx, 0);
        KP_CHECK(cov >= 0.99);
        kp_region_list_free(&rl);
    }

    free(pm);
    kp_canvas_free(&c);

    /* 11B: Nested insets B (44% of A) containing C1 (13.6% of A) and C2 (13.6% of A):
     * naive sum 71.2% >= 68% would wrongly drop A as a wrapper, whereas exact pixelwise union
     * |B U C1 U C2| = 44% < 68% preserves A and all 4 panels cleanly! */
    {
        kp_canvas_t c2 = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c2, 20, 20, 460, 460, 4, 200, 12);
        kp_canvas_fill_rect(&c2, 86, 86, 394, 394, 255);
        kp_canvas_draw_panel(&c2, 94, 94, 386, 386, 4, 175, 12);
        kp_canvas_fill_rect(&c2, 106, 124, 234, 356, 255);
        kp_canvas_draw_panel(&c2, 110, 130, 230, 350, 4, 150, 12);
        kp_canvas_fill_rect(&c2, 246, 124, 374, 356, 255);
        kp_canvas_draw_panel(&c2, 250, 130, 370, 350, 4, 150, 12);
        uint8_t *pm2 = (uint8_t *)calloc(4u * np, 1u);
        KP_CHECK(pm2 != NULL);
        fill_mask_rect(pm2 + 0 * np, W, H, 20, 20, 460, 460, 240);
        fill_mask_rect(pm2 + 1 * np, W, H, 94, 94, 386, 386, 240);
        fill_mask_rect(pm2 + 2 * np, W, H, 110, 130, 230, 350, 240);
        fill_mask_rect(pm2 + 3 * np, W, H, 250, 130, 370, 350, 240);
        float cf2[4] = {0.95f, 0.94f, 0.93f, 0.93f};
        kp_region_list_t rl2;
        memset(&rl2, 0, sizeof(rl2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c2.px, W, H, pm2, cf2, 4, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl2), 0);
        KP_CHECK_EQ(rl2.count, 4);
        kp_region_list_free(&rl2);
        free(pm2);
        kp_canvas_free(&c2);
    }
}

/* T12: Wrapper suppression, clean-gutter structural prior, and enclosed speech-bubble cut guard */
static void test_t12_wrapper_suppression_clean_gutters_and_bubble_guard(void) {
    /* 12A: Full-page wrapper neural detection suppressed in favor of its 2 genuine child panels */
    {
        const int W = 400, H = 560;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 28, 28, 372, 260, 4, 180, 14);
        kp_canvas_draw_panel(&c, 28, 300, 372, 532, 4, 175, 14);
        size_t np = (size_t)W * (size_t)H;
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        /* Index 0: spurious wrapper covering BOTH panels; Indices 1 & 2: the two true panels */
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 380, 540, 240);
        fill_mask_rect(pm + 1 * np, W, H, 28, 28, 372, 260, 240);
        fill_mask_rect(pm + 2 * np, W, H, 28, 300, 372, 532, 240);
        float pconf[3] = {0.98f, 0.91f, 0.90f};
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        kp_region_list_free(&rl);
        free(pm);
        kp_canvas_free(&c);
    }

    /* 12B: kp_split_clean_gutters_u8 splits clean 2x2 light page, dark-gutter 2-panel page, and keeps unbroken framed panel as 1 */
    {
        kp_canvas_t g = kp_canvas_new(800, 1200, 255);
        kp_canvas_draw_panel(&g, 30, 30, 380, 580, 4, 180, 14);
        kp_canvas_draw_panel(&g, 420, 30, 770, 580, 4, 170, 14);
        kp_canvas_draw_panel(&g, 30, 620, 380, 1170, 4, 165, 14);
        kp_canvas_draw_panel(&g, 420, 620, 770, 1170, 4, 175, 14);
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_split_clean_gutters_u8(g.px, 800, 1200, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 4);
        KP_CHECK(rl.regions[0].x0 > rl.regions[1].x0); /* RTL */
        kp_region_list_free(&rl);
        kp_canvas_free(&g);

        kp_canvas_t d = kp_canvas_new(800, 1200, 8);
        kp_canvas_fill_rect(&d, 50, 60, 750, 540, 220);
        kp_canvas_fill_rect(&d, 50, 660, 750, 1140, 215);
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_split_clean_gutters_u8(d.px, 800, 1200, 0, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        kp_region_list_free(&rl);
        kp_canvas_free(&d);

        /* Single framed panel with internal white band must NOT be split (unbroken side walls!) */
        kp_canvas_t s = kp_canvas_new(800, 1000, 255);
        kp_canvas_draw_panel(&s, 40, 40, 760, 960, 5, 175, 12);
        kp_canvas_fill_rect(&s, 46, 460, 754, 510, 255);
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_split_clean_gutters_u8(s.px, 800, 1000, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 1);
        kp_region_list_free(&rl);
        kp_canvas_free(&s);
    }

    /* 12C: kp_cut_slices_bubble_u8 catches cut through enclosed bubble with text on both sides, rejects clean gutter & extreme coords */
    {
        kp_canvas_t b = kp_canvas_new(600, 800, 220);
        kp_canvas_fill_ellipse(&b, 300, 400, 120, 100, 12);
        kp_canvas_fill_ellipse(&b, 300, 400, 116, 96, 255);
        for (int gx = 220; gx < 380; gx += 12) {
            for (int gy = 340; gy < 460; gy += 16) kp_canvas_fill_rect(&b, gx, gy, gx + 5, gy + 10, 15);
        }
        KP_CHECK_EQ(kp_cut_slices_bubble_u8(b.px, 600, 800, 0, 398, 402, 0, 600), 1);
        KP_CHECK_EQ(kp_cut_slices_bubble_u8(b.px, 600, 800, 1, 298, 302, 0, 800), 1);
        KP_CHECK_EQ(kp_cut_slices_bubble_u8(b.px, 600, 800, 0, 50, 54, 0, 600), 0);
        /* Out-of-bounds / INT_MIN / INT_MAX safety guards */
        KP_CHECK_EQ(kp_cut_slices_bubble_u8(b.px, 600, 800, 0, -100, 5, 0, 600), 0);
        KP_CHECK_EQ(kp_cut_slices_bubble_u8(b.px, 600, 800, 1, -2147483647, 5, 0, 800), 0);
        KP_CHECK_EQ(kp_cut_slices_bubble_u8(b.px, 600, 800, 0, 10, 14, 10, -2147483647 - 1), 0);
        kp_canvas_free(&b);
    }

    /* 12D: Wide hollow speech bubble bridging an otherwise clean white band must veto clean-gutter split */
    {
        kp_canvas_t hb = kp_canvas_new(600, 800, 255);
        kp_canvas_fill_rect(&hb, 30, 30, 570, 330, 180);
        kp_canvas_fill_rect(&hb, 30, 470, 570, 770, 180);
        /* Hollow vertical speech bubble bridging y=260..540 with thin 2px side rims (< 1% of width!) */
        kp_canvas_draw_rect_border(&hb, 220, 260, 380, 540, 2, 14);
        kp_canvas_fill_rect(&hb, 222, 262, 378, 538, 255);
        for (int gx = 240; gx < 360; gx += 14) {
            kp_canvas_fill_rect(&hb, gx, 285, gx + 6, 305, 16);
            kp_canvas_fill_rect(&hb, gx, 495, gx + 6, 515, 16);
        }
        kp_region_list_t rlh;
        memset(&rlh, 0, sizeof(rlh));
        KP_CHECK_EQ(kp_split_clean_gutters_u8(hb.px, 600, 800, 255, 1, &rlh), 0);
        KP_CHECK_EQ(rlh.count, 1);
        kp_region_list_free(&rlh);
        kp_canvas_free(&hb);
    }

    /* 12E: Odd-width vertical gutter exact D1 midline parity (RTL vs LTR(mirror)) */
    {
        const int W = 400, H = 400;
        kp_canvas_t o = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&o, 20, 30, 195, 370, 4, 180, 14);
        kp_canvas_draw_panel(&o, 204, 30, 380, 370, 4, 175, 14);
        /* 1x4 ink dot right on the odd-width gutter midpoint x=199 (col 199 stays >= 99% white) */
        kp_canvas_fill_rect(&o, 199, 198, 200, 202, 16);
        kp_canvas_t om = kp_canvas_mirror_x(&o);
        kp_region_list_t r_rtl, r_ltr;
        memset(&r_rtl, 0, sizeof(r_rtl));
        memset(&r_ltr, 0, sizeof(r_ltr));
        KP_CHECK_EQ(kp_split_clean_gutters_u8(o.px, W, H, 255, 1, &r_rtl), 0);
        KP_CHECK_EQ(kp_split_clean_gutters_u8(om.px, W, H, 255, 0, &r_ltr), 0);
        KP_CHECK_EQ(r_rtl.count, 2);
        KP_CHECK_EQ(r_ltr.count, 2);
        for (int k = 0; k < 2; k++) {
            KP_CHECK_EQ(r_ltr.regions[k].x0, W - r_rtl.regions[k].x1);
            KP_CHECK_EQ(r_ltr.regions[k].x1, W - r_rtl.regions[k].x0);
        }
        kp_region_list_free(&r_rtl);
        kp_region_list_free(&r_ltr);
        kp_canvas_free(&o);
        kp_canvas_free(&om);
    }
}

/* T13: Zero ink erasure guarantee & isolated gutter dust suppression */
static void test_t13_zero_ink_erasure_and_gutter_dust_filter(void) {
    const int W = 440, H = 600;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&c, 40, 40, 400, 260, 4, 185, 14);
    kp_canvas_draw_panel(&c, 40, 340, 400, 540, 4, 180, 14);
    /* Isolated 2x2 dust speck far outside both panels in empty right margin */
    kp_canvas_fill_rect(&c, 434, 298, 436, 300, 20);

    size_t np = (size_t)W * (size_t)H;
    uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
    KP_CHECK(pm != NULL);
    fill_mask_rect(pm + 0 * np, W, H, 40, 40, 400, 260, 240);
    fill_mask_rect(pm + 1 * np, W, H, 40, 340, 400, 540, 240);
    float pconf[2] = {0.95f, 0.95f};

    kp_region_list_t rl;
    memset(&rl, 0, sizeof(rl));
    KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconf, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
    KP_CHECK_EQ(rl.count, 2);

    /* Dust speck at x=434 must NOT stretch either panel bbox past x=410 */
    KP_CHECK(rl.regions[0].x1 <= 410 && rl.regions[1].x1 <= 410);

    int erased_px = 0, erased_max = 0;
    KP_CHECK_EQ(kp_audit_mask_erased_ink_u8(c.px, W, H, &rl, 255, &erased_px, &erased_max), 0);
    KP_CHECK_EQ(erased_px, 0);

    kp_region_list_free(&rl);
    free(pm);
    kp_canvas_free(&c);

    /* 13B: Thin overhanging 8-connected diagonal speed-line (16px, fill 6% -> active pixel nodes,
     * not dust and not glyph atom) in the outer margin of a panel (dy=68..83 <= max_gap=84 on
     * 1400x1400, geo_d1 > 32,768 = KP_GEO_MAX_DIST -> geo_term=0): all 4-neighbors are white
     * pixels pulling strongly to background 0 (dr[0]=-0.35), so ONLY `forbid_bg[i] = 1u` prevents
     * silent ink erasure! Also verified for exact D1 mirror symmetry. */
    {
        const int OW = 1400, OH = 1400;
        size_t onp = (size_t)OW * (size_t)OH;
        kp_canvas_t ov = kp_canvas_new(OW, OH, 255);
        kp_canvas_draw_panel(&ov, 40, 40, 1360, 300, 5, 185, 14);
        kp_canvas_draw_panel(&ov, 40, 620, 1360, 1340, 5, 180, 14);
        for (int k = 0; k < 16; k++) {
            kp_canvas_set(&ov, 660 + k, 364 + k, 16);
        }
        uint8_t *pm2 = (uint8_t *)calloc(2u * onp, 1u);
        KP_CHECK(pm2 != NULL);
        fill_mask_rect(pm2 + 0 * onp, OW, OH, 650, 358, 690, 390, 24);
        fill_mask_rect(pm2 + 0 * onp, OW, OH, 45, 45, 1355, 295, 240);
        fill_mask_rect(pm2 + 1 * onp, OW, OH, 45, 625, 1355, 1335, 240);
        kp_region_list_t rl2, rl2_m;
        memset(&rl2, 0, sizeof(rl2));
        memset(&rl2_m, 0, sizeof(rl2_m));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(ov.px, OW, OH, pm2, pconf, 2, NULL, NULL, 0, NULL, 0, OW, OH, 255, 1, &rl2), 0);
        KP_CHECK_EQ(rl2.count, 2);
        int kept = 0;
        for (int k = 0; k < 16; k++) {
            if (region_owns_px(&rl2, 0, 660 + k, 364 + k) || region_owns_px(&rl2, 1, 660 + k, 364 + k)) kept++;
        }
        KP_CHECK_EQ(kept, 16);
        kp_canvas_t ovm = kp_canvas_mirror_x(&ov);
        uint8_t *pm2m = (uint8_t *)calloc(2u * onp, 1u);
        KP_CHECK(pm2m != NULL);
        for (int p = 0; p < 2; p++)
            for (int y = 0; y < OH; y++)
                for (int x = 0; x < OW; x++)
                    pm2m[(size_t)p * onp + (size_t)y * (size_t)OW + (size_t)(OW - 1 - x)] = pm2[(size_t)p * onp + (size_t)y * (size_t)OW + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(ovm.px, OW, OH, pm2m, pconf, 2, NULL, NULL, 0, NULL, 0, OW, OH, 255, 0, &rl2_m), 0);
        assert_d1_region_lists_exact(&rl2, &rl2_m, OW, OH);
        kp_canvas_free(&ovm);
        free(pm2m);
        kp_region_list_free(&rl2);
        kp_region_list_free(&rl2_m);
        free(pm2);
        kp_canvas_free(&ov);
    }

    /* 13C: Defective neural slivers covering only top panel leave unpredicted bottom panel observable to arbiter */
    {
        kp_canvas_t ms = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&ms, 30, 30, 410, 260, 4, 180, 14);
        kp_canvas_draw_panel(&ms, 30, 320, 410, 560, 4, 175, 14);
        uint8_t *pm2 = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm2 != NULL);
        fill_mask_rect(pm2 + 0 * np, W, H, 30, 30, 210, 260, 240);
        fill_mask_rect(pm2 + 1 * np, W, H, 230, 30, 410, 260, 240);
        kp_region_list_t r_bad, r_fix;
        memset(&r_bad, 0, sizeof(r_bad));
        memset(&r_fix, 0, sizeof(r_fix));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(ms.px, W, H, pm2, pconf, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r_bad), 0);
        for (int k = 0; k < r_bad.count; k++) KP_CHECK(r_bad.regions[k].y1 < 340);
        int obg = 0;
        KP_CHECK_EQ(kp_hybrid_arbitrate_u8(ms.px, W, H, &r_bad, 255, 1, 552, 768, 1, 0, &r_fix, &obg), 0);
        KP_CHECK_EQ(r_fix.count, 2);
        KP_CHECK(r_fix.regions[1].y1 >= 550);
        kp_region_list_free(&r_bad);
        kp_region_list_free(&r_fix);
        free(pm2);
        kp_canvas_free(&ms);
    }
}

/* T14: Affine & Lambertian photometry invariance, exact integer Otsu, ZIP64 & WASM page-growth bounds */
static void test_t14_photometry_invariance_and_bounds(void) {
    /* 14A: Positive affine luminance transform preserves Otsu separation & substrate polarity */
    const int W = 400, H = 560;
    kp_canvas_t base = kp_canvas_new(W, H, 245);
    kp_canvas_draw_panel(&base, 36, 36, 364, 260, 4, 190, 20);
    kp_canvas_draw_panel(&base, 36, 296, 364, 524, 4, 180, 20);

    kp_canvas_t aff = kp_canvas_new(W, H, 200);
    for (int i = 0; i < W * H; i++) {
        /* Compress dynamic range: v' = 35 + 0.68 * v -> paper ~202, ink ~49 */
        int v = 35 + (int)lrint(0.68 * (double)base.px[i]);
        aff.px[i] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }

    kp_photometry_t ph_base, ph_aff;
    KP_CHECK_EQ(kp_analyze_photometry_u8(base.px, W, H, &ph_base), 0);
    KP_CHECK_EQ(kp_analyze_photometry_u8(aff.px, W, H, &ph_aff), 0);
    KP_CHECK_EQ(ph_base.bg_val, 255);
    KP_CHECK_EQ(ph_aff.bg_val, 255);
    KP_CHECK(ph_aff.needs_lut == 1);

    uint8_t *canon = (uint8_t *)malloc((size_t)W * (size_t)H);
    KP_CHECK(canon != NULL);
    KP_CHECK_EQ(kp_canonicalize_photometry_u8(aff.px, W, H, &ph_aff, canon), 1);
    KP_CHECK(canon[0] >= 250u); /* Restored paper white */
    KP_CHECK(canon[37 * W + 37] <= 12u); /* Restored deep black ink */
    free(canon);

    /* 14B: Exact integer Otsu threshold matches ground-truth split on bimodal histogram */
    int32_t hist[256];
    memset(hist, 0, sizeof(hist));
    hist[30] = 4000;
    hist[220] = 16000;
    int t_otsu = kp_otsu_threshold_hist_c(hist, 20000);
    KP_CHECK(t_otsu >= 30 && t_otsu < 220);

    /* 14C: ZIP64 & WASM32 overflow-free bounds helpers */
    uint64_t doff = 0;
    KP_CHECK_EQ(kp_zip64_entry_bounds_ok(1000u, 100u, 16u, 8u, 500u, &doff), 1);
    KP_CHECK_EQ(doff, 154u);
    KP_CHECK_EQ(kp_zip64_entry_bounds_ok(1000u, UINT64_MAX - 10u, 16u, 8u, 10u, &doff), 0);
    KP_CHECK_EQ(kp_zip64_entry_bounds_ok(1000u, 500u, 16u, 8u, 600u, &doff), 0);

    uint32_t exact_pg = 0;
    KP_CHECK_EQ(kp_wasm_grow_pages_calc(32u, 65537u, &exact_pg), 16);
    KP_CHECK_EQ(exact_pg, 2u);
    KP_CHECK_EQ(kp_wasm_grow_pages_calc(65535u, 1u, &exact_pg), 0);
    KP_CHECK_EQ(kp_wasm_grow_pages_calc(16u, 0xFFFFF000u, &exact_pg), 0);

    kp_canvas_free(&base);
    kp_canvas_free(&aff);

    /* 14D: 3-tier piecewise-constant tonal page (180 / 210 / 240, linear R^2 = 0.914) on a LIGHT page
     * with dark top/bottom full-bleed strips (16/32 dark rim segments -> Stage A skips straight to
     * Stage B 6x6 grid!) must NOT trigger fake Lambertian ramp flattening! */
    {
        const int SW = 480, SH = 600;
        kp_canvas_t st = kp_canvas_new(SW, SH, 240);
        kp_canvas_fill_rect(&st, 0, 0, SW, SH / 3, 180);
        kp_canvas_fill_rect(&st, 0, SH / 3, SW, (2 * SH) / 3, 210);
        kp_canvas_fill_rect(&st, 0, (2 * SH) / 3, SW, SH, 240);
        /* Top & bottom 10px dark bars disable Stage A (only 16/32 rim segs bright < 24) while keeping
         * outer-ring median bright (56% left/right edges bright -> KP_SUBSTRATE_LIGHT) -> hits Stage B! */
        kp_canvas_fill_rect(&st, 0, 0, SW, 10, 16);
        kp_canvas_fill_rect(&st, 0, SH - 10, SW, SH, 16);
        for (int y = 20; y < SH - 20; y++) {
            uint8_t v = (uint8_t)(180 + ((y - 20) * 60) / (SH - 40));
            kp_canvas_fill_rect(&st, SW / 2 - 4, y, SW / 2 + 4, y + 1, v);
        }
        kp_photometry_t ph_st;
        KP_CHECK_EQ(kp_analyze_photometry_u8(st.px, SW, SH, &ph_st), 0);
        KP_CHECK_EQ(ph_st.bg_val, 255);
        KP_CHECK_EQ(ph_st.plane_valid, 0);
        kp_canvas_free(&st);
    }
}

/* T15: Flush-edge partial-slice NMS, [45%, 55%) inset continuity, diagonal non-merge & zero-seed fallback */
static void test_t15_flush_slice_inset_band_diag_and_soft_seed(void) {
    /* 15A: Flush-edge partial sub-slice dropped while genuine 49% inset & clean-gutter side-by-side survive */
    {
        const int W = 500, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Top panoramic full-bleed panel (y=0..280) with dark vertical tree trunk at x=360..410, unbroken bottom frame */
        kp_canvas_fill_rect(&c, 0, 0, W, 280, 170);
        kp_canvas_fill_rect(&c, 360, 0, 410, 280, 25);
        kp_canvas_fill_rect(&c, 0, 276, W, 280, 10);
        /* Bottom panel (y=310..620) */
        kp_canvas_draw_panel(&c, 20, 310, 480, 620, 4, 175, 16);

        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 0, 0, W, 280, 240);     /* Full top panel */
        fill_mask_rect(pm + 1 * np, W, H, 380, 0, W, 280, 230);   /* Spurious flush-right sub-slice (24% area) */
        fill_mask_rect(pm + 2 * np, W, H, 20, 310, 480, 620, 240);/* Bottom panel */
        float confs[3] = {0.86f, 0.58f, 0.94f};

        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        KP_CHECK(r1.regions[0].x0 <= 4 && r1.regions[0].x1 >= W - 4);

        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++) {
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        }
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 15A-gutter: Side-by-side panel inside an oversized proposal separated by a clean full-span gutter MUST survive! */
    {
        const int W = 500, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 290, 280, 4, 175, 16);
        kp_canvas_draw_panel(&c, 316, 20, 480, 280, 4, 175, 16); /* Clean 26px white gutter at x=290..316 */
        kp_canvas_draw_panel(&c, 20, 310, 480, 620, 4, 175, 16);

        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 480, 280, 240);  /* Oversized top row proposal spanning both */
        fill_mask_rect(pm + 1 * np, W, H, 316, 20, 480, 280, 235); /* Genuine right side-by-side panel behind clean gutter */
        fill_mask_rect(pm + 2 * np, W, H, 20, 310, 480, 620, 240);
        float confs[3] = {0.88f, 0.85f, 0.94f};

        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }

    /* 15A-neg: Genuine centered 49% inset (in [45%, 55%) band!) is NEVER dropped or annihilated */
    {
        const int W = 480, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 460, 540, 4, 185, 18);  /* Host: 440x520 = 228,800 */
        kp_canvas_draw_panel(&c, 86, 78, 394, 442, 4, 140, 14);  /* Inset: 308x364 = 112,112 = 49.0% of host! */

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 460, 540, 240);
        fill_mask_rect(pm + 1 * np, W, H, 86, 78, 394, 442, 235);
        float confs[2] = {0.92f, 0.88f};

        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        /* Verify inset owns its center and host owns outer corner */
        int inset_idx = (rl.regions[0].x0 > 50) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, inset_idx, 240, 260));
        KP_CHECK(region_owns_px(&rl, 1 - inset_idx, 40, 40));
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }

    /* 15B: Disjoint diagonal slash-split panels with >30% horizontal bbox overlap MUST NOT merge */
    {
        const int W = 480, H = 480;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Outer unbroken top/bottom frame lines at y=40 and y=440, diagonal white slash from (320,40) to (160,440) */
        kp_canvas_fill_rect(&c, 40, 40, 440, 440, 175);
        kp_canvas_fill_rect(&c, 40, 40, 440, 44, 15);
        kp_canvas_fill_rect(&c, 40, 436, 440, 440, 15);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        for (int y = 40; y < 440; y++) {
            int sx = 320 - ((y - 40) * 160) / 400;
            for (int x = 40; x < 440; x++) {
                if (x >= sx - 7 && x <= sx + 7) c.px[(size_t)y * (size_t)W + (size_t)x] = 255u;
                else if (x < sx - 7) pm[0 * np + (size_t)y * (size_t)W + (size_t)x] = 240u;
                else pm[1 * np + (size_t)y * (size_t)W + (size_t)x] = 240u;
            }
        }
        float confs[2] = {0.90f, 0.89f};
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }

    /* 15C: Soft-mask (pm=175 < 215) + faint neighbor skirt (sec_v=25 > 20) still gets geodesic seeds! */
    {
        const int W = 440, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 410, 260, 4, 170, 14);
        kp_canvas_draw_panel(&c, 30, 300, 410, 530, 4, 170, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 410, 260, 175);
        fill_mask_rect(pm + 1 * np, W, H, 30, 30, 410, 260, 25); /* faint global skirt over Panel 0! */
        fill_mask_rect(pm + 1 * np, W, H, 30, 300, 410, 530, 240);
        float confs[2] = {0.82f, 0.91f};
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        KP_CHECK(region_owns_px(&rl, 0, 220, 140));
        KP_CHECK(region_owns_px(&rl, 1, 220, 415));
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }
}

/* T16: Overhanging blade/long sword geodesic hierarchy, multi-glyph/sloped-diagonal SFX, & dark shaded balloon */
static void test_t16_overhang_sfx_and_dark_shaded_balloon(void) {
    /* 16A: Thin 3px overhanging 48px blade ending 12px from Panel B + 140px thin 3px connected sword */
    {
        const int W = 520, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 490, 240, 4, 185, 14);
        /* Panel B top border sits at y=300 on the left (only 12px below 48px blade tip y=288!) */
        kp_canvas_draw_panel(&c, 30, 300, 240, 690, 4, 185, 14);
        /* Panel C sits at y=440 on the right, giving room for a 140px thin connected sword y=240..380 */
        kp_canvas_draw_panel(&c, 270, 440, 490, 690, 4, 185, 14);
        kp_canvas_fill_rect(&c, 134, 236, 137, 288, 12); /* 48px thin 3px blade, 12px clear of Panel B! */
        kp_canvas_fill_rect(&c, 380, 236, 383, 380, 12); /* 140px thin 3px connected sword! */

        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 490, 240, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 300, 240, 690, 240);
        fill_mask_rect(pm + 2 * np, W, H, 270, 440, 490, 690, 240);
        float confs[3] = {0.93f, 0.92f, 0.92f};

        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int top_idx = -1;
        for (int k = 0; k < r1.count; k++) if (r1.regions[k].y0 <= 40) top_idx = k;
        KP_CHECK(top_idx >= 0);
        /* Panel A must own BOTH the 48px blade tip (12px from Panel B!) AND the 140px thin sword tip! */
        KP_CHECK(region_owns_px(&r1, top_idx, 135, 286));
        KP_CHECK(region_owns_px(&r1, top_idx, 381, 378));

        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++) {
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        }
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 16B: Multi-glyph cluster (glyph 1 free + glyph 2 touching 7px frame + parallel '-' bar),
     * external dark hair rejection (crossing glyph truly straddles BOTH panels!), AND sloped
     * diagonal borders (26.6 deg and 14 deg) frame-crossing SFX atomicity! */
    {
        const int W = 1000, H = 900;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 40, 960, 420, 7, 210, 24);
        kp_canvas_draw_panel(&c, 40, 460, 960, 860, 7, 210, 24);
        /* Glyph 1 free inside top panel, Glyph 2 fused across BOTH 7px frames (y=385..490 -> genuinely in Panel 1!) */
        kp_canvas_fill_rect(&c, 200, 355, 245, 395, 10);
        kp_canvas_fill_rect(&c, 270, 385, 325, 490, 10);
        /* Disconnected horizontal katakana '-' on the exact rows y=414..419 of the crossing border! */
        kp_canvas_fill_rect(&c, 336, 414, 362, 419, 10);
        /* Second text box: crossing glyph genuinely majority-owned by Panel 0 (y=360..485), while external
         * Panel 1 hair blob (x=590..692, y=468..540) pokes into tbox[2]'s left edge -> hair MUST stay in Panel 1! */
        kp_canvas_fill_rect(&c, 590, 468, 692, 540, 15);
        kp_canvas_fill_rect(&c, 710, 360, 760, 485, 10);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 40, 960, 420, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 460, 960, 860, 240);
        int tboxes[12] = {
            195, 350, 250, 400,
            265, 380, 368, 495,
            665, 355, 768, 500
        };
        float confs[2] = {0.93f, 0.92f};

        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tboxes, 3, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        /* Glyph 1, Glyph 2 (top inside Panel 0 & bottom inside Panel 1!), and parallel '-' share ONE owner! */
        int o_g1 = region_owns_px(&rl, 0, 220, 375) ? 0 : 1;
        int o_g2t = region_owns_px(&rl, 0, 295, 395) ? 0 : 1;
        int o_g2b = region_owns_px(&rl, 0, 295, 480) ? 0 : 1;
        int o_bar = region_owns_px(&rl, 0, 348, 416) ? 0 : 1;
        KP_CHECK_EQ(o_g1, o_g2t);
        KP_CHECK_EQ(o_g2t, o_g2b);
        KP_CHECK_EQ(o_g2b, o_bar);
        /* Crossing glyph in tbox[2] is atomic in Panel 0 (both top & bottom!), while external hair stays in Panel 1! */
        KP_CHECK(region_owns_px(&rl, 0, 735, 375));
        KP_CHECK(region_owns_px(&rl, 0, 735, 478));
        KP_CHECK(region_owns_px(&rl, 1, 676, 495));
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }

    /* 16B-diag: Continuous arbitrary-angle sloped panel borders (incl. non-coarse angles 3, 6, 9,
     * 21, 24, 30, 39, 48, 69, 81, 87 deg that previously fell in rational-table blind spots!) */
    {
        const int degs[12] = { 3, 6, 9, 21, 24, 30, 39, 48, 69, 81, 87, 138 };
        for (int si = 0; si < 12; si++) {
            const int W = 640, H = 640;
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            double rad = (double)degs[si] * 3.14159265358979323846 / 180.0;
            double nx = -sin(rad), ny = cos(rad);
            for (int y = 40; y < 600; y++) {
                for (int x = 40; x < 600; x++) {
                    double d = (double)(x - 320) * nx + (double)(y - 320) * ny;
                    if (d < -12.0) {
                        c.px[(size_t)y * (size_t)W + (size_t)x] = (d >= -17.0 || y < 44 || y >= 596 || x < 44 || x >= 596) ? 14u : 205u;
                        pm[0 * np + (size_t)y * (size_t)W + (size_t)x] = 240u;
                    } else if (d > 12.0) {
                        c.px[(size_t)y * (size_t)W + (size_t)x] = (d <= 17.0 || y < 44 || y >= 596 || x < 44 || x >= 596) ? 14u : 205u;
                        pm[1 * np + (size_t)y * (size_t)W + (size_t)x] = 240u;
                    }
                }
            }
            /* Bold solid dark SFX glyph oriented across BOTH sloped 5px diagonal frames */
            int gx0 = 298, gy0 = 275, gx1 = 342, gy1 = 365;
            if (degs[si] > 45 && degs[si] < 135) { gx0 = 275; gy0 = 298; gx1 = 365; gy1 = 342; }
            kp_canvas_fill_rect(&c, gx0, gy0, gx1, gy1, 10);
            int tb[4] = { gx0 - 10, gy0 - 10, gx1 + 10, gy1 + 10 };
            float confs[2] = { 0.93f, 0.92f };
            kp_region_list_t r1, r2;
            memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int pxA = 320 - (int)lrint(30.0 * nx), pyA = 320 - (int)lrint(30.0 * ny);
            int pxB = 320 + (int)lrint(30.0 * nx), pyB = 320 + (int)lrint(30.0 * ny);
            if (pxA < gx0 + 4) pxA = gx0 + 4;
            else if (pxA > gx1 - 5) pxA = gx1 - 5;
            if (pyA < gy0 + 4) pyA = gy0 + 4;
            else if (pyA > gy1 - 5) pyA = gy1 - 5;
            if (pxB < gx0 + 4) pxB = gx0 + 4;
            else if (pxB > gx1 - 5) pxB = gx1 - 5;
            if (pyB < gy0 + 4) pyB = gy0 + 4;
            else if (pyB > gy1 - 5) pyB = gy1 - 5;
            int ot = region_owns_px(&r1, 0, pxA, pyA) ? 0 : 1;
            int ob = region_owns_px(&r1, 0, pxB, pyB) ? 0 : 1;
            KP_CHECK_EQ(ot, ob); /* Zero bisection across any arbitrary sloped border! */

            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm_m != NULL);
            for (int k = 0; k < 2; k++)
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++)
                        pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
            int tb_m[4] = { W - tb[2], tb[1], W - tb[0], tb[3] };
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, tb_m, 1, W, H, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }
    }

    /* 16C: Dark-substrate page with shaded speech balloon (g=165 < 195) touching white panel frame */
    {
        const int W = 440, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 8);
        kp_canvas_fill_rect(&c, 30, 30, 410, 260, 220);
        kp_canvas_fill_rect(&c, 34, 34, 406, 256, 35);
        kp_canvas_fill_rect(&c, 30, 300, 410, 530, 220);
        kp_canvas_fill_rect(&c, 34, 304, 406, 526, 35);
        /* Shaded speech balloon (fill g=165, dark text g=15) bridging top panel white bottom border into gutter */
        kp_canvas_fill_rect(&c, 170, 190, 270, 325, 165);
        for (int ty = 210; ty <= 300; ty += 18) kp_canvas_fill_rect(&c, 195, ty, 245, ty + 8, 15);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *bm = (uint8_t *)calloc(np, 1u);
        KP_CHECK(pm != NULL && bm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 410, 260, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 300, 410, 530, 240);
        fill_mask_rect(bm, W, H, 170, 190, 270, 325, 245);
        float pconfs[2] = {0.92f, 0.91f}, bconfs[1] = {0.94f};

        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconfs, 2, bm, bconfs, 1, NULL, 0, W, H, 0, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        /* Balloon top & bottom halves MUST share a single owner (0 bisection!) */
        int bt = region_owns_px(&rl, 0, 220, 214) ? 0 : 1;
        int bb = region_owns_px(&rl, 0, 220, 304) ? 0 : 1;
        KP_CHECK_EQ(bt, bb);
        kp_region_list_free(&rl);
        free(pm); free(bm); kp_canvas_free(&c);
    }
}

/* T17: Clean-gutter D1 symmetry/tie-breaks/bleed/text guards, photometry rim cliff & bridged dark gutter, & extreme floats */
static void test_t17_clean_gutter_photometry_and_float_hardening(void) {
    /* 17A: Equal-score vertical gutters + text-blocked gutter non-shadowing -> exact D1 mirror! */
    {
        const int W = 600, H = 500;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 180, 480, 4, 170, 14);
        kp_canvas_draw_panel(&c, 210, 20, 390, 480, 4, 170, 14);
        kp_canvas_draw_panel(&c, 420, 20, 580, 480, 4, 170, 14);
        uint8_t *pm = (uint8_t *)calloc(np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm, W, H, 20, 20, 580, 480, 240);
        float conf1[1] = {0.90f};
        /* Text box blocks the LEFT gutter (x=180..210) while RIGHT gutter (x=390..420) is clean */
        int tbox_orig[4] = {160, 200, 230, 260};
        int tbox_mir[4] = {W - 230, 200, W - 160, 260};
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, conf1, 1, NULL, NULL, 0, tbox_orig, 1, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2); /* Must NOT be shadowed by blocked left gutter! */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm, conf1, 1, NULL, NULL, 0, tbox_mir, 1, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);

        /* Both gutters clean (equal score) -> exact D1 mirror! */
        kp_region_list_t e1, e2;
        memset(&e1, 0, sizeof(e1)); memset(&e2, 0, sizeof(e2));
        KP_CHECK_EQ(kp_split_clean_gutters_u8(c.px, W, H, 255, 1, &e1), 0);
        KP_CHECK_EQ(kp_split_clean_gutters_u8(cm.px, W, H, 255, 0, &e2), 0);
        KP_CHECK_EQ(e1.count, 3);
        assert_d1_region_lists_exact(&e1, &e2, W, H);
        kp_region_list_free(&e1); kp_region_list_free(&e2);
        free(pm); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 17B: Single-side full-bleed panel veto & 2-line unbordered narration guard & HiDPI bubble guard */
    {
        const int W = 480, H = 560;
        /* Full-bleed left (x0=0) panel with unbroken right vertical border at x=470 and white horizontal sky band y=240..300 */
        kp_canvas_t fb = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&fb, 0, 20, 470, 240, 150);
        kp_canvas_fill_rect(&fb, 0, 300, 470, 540, 150);
        kp_canvas_fill_rect(&fb, 466, 20, 472, 540, 15); /* unbroken right frame wall */
        kp_region_list_t rf;
        memset(&rf, 0, sizeof(rf));
        KP_CHECK_EQ(kp_split_clean_gutters_u8(fb.px, W, H, 255, 1, &rf), 0);
        KP_CHECK_EQ(rf.count, 1); /* Must NOT split single-side full-bleed panel across its sky! */
        kp_region_list_free(&rf);
        kp_canvas_free(&fb);

        /* 2-line unbordered narration block (each line 22px tall < min_side) MUST NOT be shattered! */
        kp_canvas_t nar = kp_canvas_new(W, H, 255);
        for (int x = 100; x < 380; x += 18) {
            kp_canvas_fill_rect(&nar, x, 210, x + 10, 232, 15);
            kp_canvas_fill_rect(&nar, x, 260, x + 10, 282, 15);
        }
        kp_region_list_t rn;
        memset(&rn, 0, sizeof(rn));
        KP_CHECK_EQ(kp_split_clean_gutters_u8(nar.px, W, H, 255, 1, &rn), 0);
        KP_CHECK_EQ(rn.count, 1);
        kp_region_list_free(&rn);
        kp_canvas_free(&nar);

        /* HiDPI tall speech bubble (> 720px tall on 1800x2400 page) still detected by kp_cut_slices_bubble_u8 */
        const int HW = 1200, HH = 1800;
        kp_canvas_t hb = kp_canvas_new(HW, HH, 255);
        kp_canvas_fill_rect(&hb, 450, 480, 750, 1320, 20);
        kp_canvas_fill_rect(&hb, 454, 484, 746, 1316, 255);
        for (int ty = 540; ty < 1260; ty += 40) kp_canvas_fill_rect(&hb, 540, ty, 660, ty + 14, 20);
        KP_CHECK_EQ(kp_cut_slices_bubble_u8(hb.px, HW, HH, 0, 890, 910, 0, HW), 1);
        kp_canvas_free(&hb);
    }

    /* 17C: Photometry exact det_rim == rim_cap cliff & bridged dark gutter + exact D1 mirror */
    {
        /* 480x640 -> rim_cap = 480/80 = 6px exact rim */
        const int PW = 480, PH = 640;
        kp_canvas_t rim = kp_canvas_new(PW, PH, 250);
        kp_canvas_fill_rect(&rim, 0, 0, PW, 6, 8);
        kp_canvas_fill_rect(&rim, 0, PH - 6, PW, PH, 8);
        kp_canvas_fill_rect(&rim, 0, 0, 6, PH, 8);
        kp_canvas_fill_rect(&rim, PW - 6, 0, PW, PH, 8);
        kp_canvas_draw_panel(&rim, 36, 36, PW - 36, PH - 36, 4, 180, 18);
        kp_photometry_t pr;
        KP_CHECK_EQ(kp_analyze_photometry_u8(rim.px, PW, PH, &pr), 0);
        KP_CHECK_EQ(pr.bg_val, 255);
        KP_CHECK_EQ(pr.rim_recovered, 1);
        KP_CHECK_EQ(pr.rim_px[0], 6);
        kp_canvas_free(&rim);

        /* Tight 14px dark outer margin (> rim_cap=6, < m_def=15) + narrow 10px bridged dark gutter -> bg_val=0! */
        kp_canvas_t tight_dk = kp_canvas_new(PW, PH, 6);
        kp_canvas_fill_rect(&tight_dk, 14, 14, PW - 14, 315, 235);
        kp_canvas_fill_rect(&tight_dk, 14, 325, PW - 14, PH - 14, 235);
        kp_canvas_fill_rect(&tight_dk, 190, 260, 286, 370, 245); /* white bubble bridging 10px black gutter */
        kp_photometry_t pt1, pt2;
        KP_CHECK_EQ(kp_analyze_photometry_u8(tight_dk.px, PW, PH, &pt1), 0);
        kp_canvas_t tight_dkm = kp_canvas_mirror_x(&tight_dk);
        KP_CHECK_EQ(kp_analyze_photometry_u8(tight_dkm.px, PW, PH, &pt2), 0);
        KP_CHECK_EQ(pt1.bg_val, 0);
        KP_CHECK_EQ(pt2.bg_val, 0);
        kp_canvas_free(&tight_dk); kp_canvas_free(&tight_dkm);

        /* 5px black outer rim (<= rim_cap=6, so rim recovery peels it!) + 10px bridged dark gutter -> genuinely
         * exercises bridged dark gutter scan (without the gutter, identical 5px rim returns bg_val=255!) */
        kp_canvas_t bg = kp_canvas_new(PW, PH, 6);
        kp_canvas_fill_rect(&bg, 5, 5, PW - 5, 315, 235);
        kp_canvas_fill_rect(&bg, 5, 325, PW - 5, PH - 5, 235);
        kp_canvas_fill_rect(&bg, 190, 260, 286, 370, 245); /* 96px (20%) white bubble bridging 10px black gutter */
        kp_photometry_t pd1, pd2;
        KP_CHECK_EQ(kp_analyze_photometry_u8(bg.px, PW, PH, &pd1), 0);
        kp_canvas_t bgm = kp_canvas_mirror_x(&bg);
        KP_CHECK_EQ(kp_analyze_photometry_u8(bgm.px, PW, PH, &pd2), 0);
        KP_CHECK_EQ(pd1.bg_val, 0);
        KP_CHECK_EQ(pd2.bg_val, 0);
        kp_canvas_free(&bg); kp_canvas_free(&bgm);

        /* Non-tautological negative controls: 5px black scanner rim + edge-to-edge 3..7px mid-page
         * horizontal OR vertical black panel divider on a bright white page MUST stay bg_val=255! */
        for (int axis_d = 0; axis_d < 2; axis_d++) {
            const int ths[2] = { 4, 7 };
            for (int ti = 0; ti < 2; ti++) {
                kp_canvas_t wh = kp_canvas_new(PW, PH, 250);
                kp_canvas_fill_rect(&wh, 0, 0, PW, 5, 6);
                kp_canvas_fill_rect(&wh, 0, PH - 5, PW, PH, 6);
                kp_canvas_fill_rect(&wh, 0, 0, 5, PH, 6);
                kp_canvas_fill_rect(&wh, PW - 5, 0, PW, PH, 6);
                if (axis_d == 0) kp_canvas_fill_rect(&wh, 0, 316, PW, 316 + ths[ti], 8);
                else kp_canvas_fill_rect(&wh, 236, 0, 236 + ths[ti], PH, 8);
                kp_photometry_t pw_r;
                KP_CHECK_EQ(kp_analyze_photometry_u8(wh.px, PW, PH, &pw_r), 0);
                KP_CHECK_EQ(pw_r.bg_val, 255);
                kp_canvas_free(&wh);
            }
        }
    }

    /* 17D: Extreme float hardening of kp_seg_project_simplex_c and kp_seg_pdhg_dual_flux_q20_c */
    {
        float v_ext[3] = { 1e38f, -1e38f, 0.0f };
        float o_ext[3] = { 0.0f, 0.0f, 0.0f };
        kp_seg_project_simplex_c(v_ext, 3, o_ext);
        KP_CHECK(o_ext[0] > 0.999f && o_ext[1] == 0.0f && o_ext[2] == 0.0f);

        float v_nan[3] = { NAN, 1.0f, 0.0f };
        kp_seg_project_simplex_c(v_nan, 3, o_ext);
        KP_CHECK(isfinite(o_ext[0]) && fabsf(o_ext[0] + o_ext[1] + o_ext[2] - 1.0f) < 1e-4f);

        float qout = 1.0f;
        KP_CHECK_EQ(kp_seg_pdhg_dual_flux_q20_c(0.1f, 1.0f, 0.0f, -2.0f, &qout), 0);
        KP_CHECK(qout == 0.0f);
        KP_CHECK_EQ(kp_seg_pdhg_dual_flux_q20_c(100.0f, 1.0f, 0.0f, 1e20f, &qout), 512LL * 1048576LL);
        KP_CHECK(qout == 512.0f);
        int64_t fnan = kp_seg_pdhg_dual_flux_q20_c(NAN, 1.0f, 0.0f, 1.0f, &qout);
        KP_CHECK(isfinite(qout) && qout >= -0.5f && qout <= 0.5f && fnan >= -524288LL && fnan <= 524288LL);
    }
}

/* T18: Small-core D1, strictly-interior insets, sub-threshold skirt anti-theft, light shaded balloons,
 * flush L+R full-bleed sky non-split, outlined cross-seam SFX + dakuten clustering, and drawn wall snapping */
static void test_t18_small_core_inset_skirt_balloon_wall_and_outlined_sfx(void) {
    /* 18A: Wide thin panel (180x28px -> 14px erosion yields 0 < 64 seeds; 3px erosion yields 174x22
     * seeds!) with a competing neighbor below its right end so stateful `gseed_cnt < 64` inside the
     * raster loop only seeds the left 64px (breaking MirrorX D1!) -> exact D1! */
    {
        const int W = 400, H = 400;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 110, 40, 290, 68, 3, 175, 14); /* 180x28 -> 0 seeds at rad=14, 174x22 at rad=3! */
        kp_canvas_draw_panel(&c, 40, 84, 360, 360, 4, 175, 14);
        /* Symmetric left & right dark stems bridging the 16px gutter between Panel 0 and Panel 1:
         * stateful `gseed_cnt < 64` seeds ONLY left x=113..177 (near left stem, 110px from right stem!),
         * causing left & right stems to flip ownership under MirrorX! */
        kp_canvas_fill_rect(&c, 125, 65, 129, 86, 14);
        kp_canvas_fill_rect(&c, 271, 65, 275, 86, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 110, 40, 290, 68, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 84, 360, 360, 240);
        float confs[2] = {0.88f, 0.94f};

        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 18B: Strictly-interior inset (40px inside host) AND centered inset (12px inside host) MUST survive! */
    {
        const int margins[2] = { 40, 12 };
        for (int mi = 0; mi < 2; mi++) {
            const int W = 520, H = 600;
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 500, 580, 4, 185, 16);
            int m = margins[mi];
            int ix0 = 20 + m, ix1 = 220 + m; /* 200x400 = 29.8% of host (strictly interior, not flush!) */
            int iy0 = 20 + m, iy1 = 580 - m;
            if (m == 12) { ix0 = 140; ix1 = 380; iy0 = 32; iy1 = 568; } /* centered 12px inside top/bottom */
            kp_canvas_draw_panel(&c, ix0, iy0, ix1, iy1, 4, 145, 14);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 500, 580, 240);
            fill_mask_rect(pm + 1 * np, W, H, ix0, iy0, ix1, iy1, 235);
            float confs[2] = {0.93f, 0.89f};
            kp_region_list_t rl;
            memset(&rl, 0, sizeof(rl));
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 2);
            kp_region_list_free(&rl);
            free(pm); kp_canvas_free(&c);
        }
    }

    /* 18C: Sub-threshold blurry skirt (pv=82) across an 18px white gutter MUST NOT steal neighbor border/hair! */
    {
        const int W = 520, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 40, 240, 520, 4, 180, 14);
        kp_canvas_draw_panel(&c, 260, 40, 500, 520, 4, 180, 14);
        /* Dark hair tuft along Panel B's outer left edge x=258..266 */
        kp_canvas_fill_rect(&c, 258, 220, 268, 290, 12);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 40, 240, 520, 240);
        fill_mask_rect(pm + 0 * np, W, H, 240, 40, 268, 520, 82); /* Blurry sub-threshold skirt across 20px gutter! */
        fill_mask_rect(pm + 1 * np, W, H, 260, 40, 500, 520, 240);
        float confs[2] = {0.92f, 0.92f};

        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int right_idx = (rl.regions[0].x0 > 200) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, right_idx, 262, 255));
        KP_CHECK(!region_owns_px(&rl, 1 - right_idx, 262, 255));
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }

    /* 18D: Light-page shaded/toned speech balloons (g=115, 118, 120, 125, 165) under BOTH lifted-ink
     * (14..255) AND vintage-paper (28..235) Stage 0 LUT profiles bridging border -> 0 bisection + D1! */
    {
        const uint8_t tones[5] = { 115u, 118u, 120u, 125u, 165u };
        const uint8_t bg_p[2] = { 255u, 235u };
        const uint8_t ink_p[2] = { 14u, 28u };
        for (int pi = 0; pi < 2; pi++) {
            for (int ti = 0; ti < 5; ti++) {
                const int W = 440, H = 560;
                size_t np = (size_t)W * (size_t)H;
                kp_canvas_t c = kp_canvas_new(W, H, bg_p[pi]);
                kp_canvas_draw_panel(&c, 30, 30, 410, 260, 4, (uint8_t)(bg_p[pi] - 35u), ink_p[pi]);
                kp_canvas_draw_panel(&c, 30, 300, 410, 530, 4, (uint8_t)(bg_p[pi] - 35u), ink_p[pi]);
                kp_canvas_fill_rect(&c, 166, 186, 274, 334, ink_p[pi]);
                kp_canvas_fill_rect(&c, 170, 190, 270, 330, tones[ti]);
                for (int ty = 210; ty <= 305; ty += 18) kp_canvas_fill_rect(&c, 195, ty, 245, ty + 8, ink_p[pi]);

                uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
                uint8_t *bm = (uint8_t *)calloc(np, 1u);
                KP_CHECK(pm != NULL && bm != NULL);
                fill_mask_rect(pm + 0 * np, W, H, 30, 30, 410, 260, 240);
                fill_mask_rect(pm + 1 * np, W, H, 30, 300, 410, 530, 240);
                fill_mask_rect(bm, W, H, 166, 186, 274, 334, 245);
                float pconfs[2] = {0.92f, 0.91f}, bconfs[1] = {0.94f};

                kp_region_list_t r1, r2;
                memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
                KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconfs, 2, bm, bconfs, 1, NULL, 0, W, H, 255, 1, &r1), 0);
                KP_CHECK_EQ(r1.count, 2);
                int bt = region_owns_px(&r1, 0, 220, 214) ? 0 : 1;
                int bb = region_owns_px(&r1, 0, 220, 309) ? 0 : 1;
                KP_CHECK_EQ(bt, bb);

                if (ti == 0 || ti == 3) {
                    kp_canvas_t cm = kp_canvas_mirror_x(&c);
                    uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
                    uint8_t *bm_m = (uint8_t *)calloc(np, 1u);
                    KP_CHECK(pm_m != NULL && bm_m != NULL);
                    for (int y = 0; y < H; y++) {
                        for (int x = 0; x < W; x++) {
                            bm_m[(size_t)y * (size_t)W + (size_t)(W - 1 - x)] = bm[(size_t)y * (size_t)W + (size_t)x];
                            for (int k = 0; k < 2; k++)
                                pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
                        }
                    }
                    KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, pconfs, 2, bm_m, bconfs, 1, NULL, 0, W, H, 255, 0, &r2), 0);
                    assert_d1_region_lists_exact(&r1, &r2, W, H);
                    kp_region_list_free(&r2);
                    free(pm_m); free(bm_m); kp_canvas_free(&cm);
                }
                kp_region_list_free(&r1);
                free(pm); free(bm); kp_canvas_free(&c);
            }
        }
    }

    /* 18E: Flush L+R full-bleed framed panel with interior white sky MUST stay count == 1! */
    {
        const int W = 480, H = 560;
        kp_canvas_t fb = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&fb, 0, 20, W, 230, 150);
        kp_canvas_fill_rect(&fb, 0, 310, W, 540, 150);
        kp_canvas_fill_rect(&fb, 0, 20, 4, 540, 14);       /* flush left frame wall at x=0..3 */
        kp_canvas_fill_rect(&fb, W - 4, 20, W, 540, 14);   /* flush right frame wall at x=W-4..W-1 */
        kp_region_list_t rf;
        memset(&rf, 0, sizeof(rf));
        KP_CHECK_EQ(kp_split_clean_gutters_u8(fb.px, W, H, 255, 1, &rf), 0);
        KP_CHECK_EQ(rf.count, 1);
        kp_region_list_free(&rf);
        kp_canvas_free(&fb);
    }

    /* 18F: White-filled black-outlined cross-seam SFX + adjacent dakuten clustered atomically (0 severing + D1!) */
    {
        const int W = 520, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 500, 280, 4, 170, 16);
        kp_canvas_draw_panel(&c, 20, 300, 500, 620, 4, 110, 16);
        /* White-filled (g=250) black-outlined (4px g=12) katakana block straddling y=240..360 (mostly in Panel 1) */
        kp_canvas_fill_rect(&c, 160, 240, 230, 360, 12);
        kp_canvas_fill_rect(&c, 164, 244, 226, 356, 250);
        /* Adjacent white-filled black-outlined dakuten sitting 10px right, straddling slightly into Panel 0! */
        kp_canvas_fill_rect(&c, 240, 232, 266, 286, 12);
        kp_canvas_fill_rect(&c, 244, 236, 262, 282, 250);
        /* Second dakuten sitting 8px further right near the seam inside Panel 0's territory (clustered via near-seam union-find!) */
        kp_canvas_fill_rect(&c, 274, 244, 300, 294, 12);
        kp_canvas_fill_rect(&c, 278, 248, 296, 290, 250);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 500, 280, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 300, 500, 620, 240);
        /* Soft neural overhang around the cross-seam glyph & left dakuten (simulating real RTMDet seam overlap) */
        fill_mask_rect(pm + 1 * np, W, H, 155, 250, 265, 300, 180);
        float confs[2] = {0.93f, 0.94f};

        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int o_main = region_owns_px(&r1, 0, 195, 330) ? 0 : 1;
        int o_top = region_owns_px(&r1, 0, 195, 255) ? 0 : 1;
        int o_dak1 = region_owns_px(&r1, 0, 253, 258) ? 0 : 1;
        int o_dak2 = region_owns_px(&r1, 0, 287, 254) ? 0 : 1;
        KP_CHECK_EQ(o_main, o_top);
        KP_CHECK_EQ(o_main, o_dak1);
        KP_CHECK_EQ(o_main, o_dak2);

        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 18G: Drawn frame-wall snapping — (1) 26px white-gutter bulge clamped to own border (0 neighbor theft),
     * (2) border-straddling 4-wall inset with adjacent dense hatching slits keeps all 4 corners intact + D1! */
    {
        /* Part 1: 26px white-gutter bulge onto neighbor's left border */
        const int W = 560, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 40, 240, 520, 4, 195, 14);
        kp_canvas_draw_panel(&c, 266, 40, 540, 520, 4, 195, 14); /* 26px spotless white gutter */
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 40, 270, 520, 230); /* Bulges 30px right across gutter onto Panel B's border! */
        fill_mask_rect(pm + 1 * np, W, H, 266, 40, 540, 520, 240);
        float confs[2] = {0.92f, 0.93f};
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int left_idx = (r1.regions[0].x0 < 100) ? 0 : 1;
        KP_CHECK(r1.regions[left_idx].x1 <= 246); /* Must NOT steal Panel B's border at x=266! */
        KP_CHECK(region_owns_px(&r1, 1 - left_idx, 268, 280));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* Part 2: Border-straddling 4-wall inset over 2 host panels with dense parallel hatching slits! */
        const int W = 600, H = 760;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 570, 410, 4, 245, 14);
        kp_canvas_draw_panel(&c, 30, 430, 570, 730, 4, 200, 14);
        /* Dense 3px-spaced vertical hatching slits right beside inset's top-right corner */
        for (int hx = 365; hx <= 460; hx += 6) kp_canvas_fill_rect(&c, hx, 200, hx + 2, 405, 18);
        /* 4-wall framed inset straddling horizontal seam y=410..430 (50% in top host + 50% in bottom host!) */
        kp_canvas_draw_panel(&c, 200, 310, 360, 510, 4, 235, 12);

        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 570, 410, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 430, 570, 730, 240);
        /* Tapered coarse neural mask for inset (weak at its top-right corner, slight right skirt into hatching!) */
        fill_mask_rect(pm + 2 * np, W, H, 200, 310, 360, 510, 240);
        fill_mask_rect(pm + 2 * np, W, H, 340, 310, 360, 350, 40);  /* weak corner! */
        fill_mask_rect(pm + 2 * np, W, H, 360, 310, 376, 510, 118); /* coarse right skirt into hatching! */
        float confs[3] = {0.93f, 0.93f, 0.91f};

        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int ins_idx = -1;
        for (int k = 0; k < r1.count; k++) {
            if (r1.regions[k].x0 >= 180 && r1.regions[k].x1 <= 380) ins_idx = k;
        }
        KP_CHECK(ins_idx >= 0);
        /* Inset MUST own its top-right border corner cleanly (x=355, y=314) AND NOT steal hatching at x=372! */
        KP_CHECK(region_owns_px(&r1, ins_idx, 355, 314));
        KP_CHECK(!region_owns_px(&r1, ins_idx, 372, 350));

        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
}

/* T19: Non-tautological wall-snapping overhang/flaring-head/interior-line/narrow-gutter/T-junction/
 * nested-inset-on-shaded-host/Stage-5-island/collinear-corner guards, Stage 3C same-row/window/45-deg/
 * dark-page guards, exact-D1 wall_abut & wall_hi boundary guards, unframed-inset & forbid_bg invariants */
static void test_t19_wall_overhang_nested_inset_stage3c_d1_and_non_erasure(void) {
    /* 19A: Exact-D1 boundary tests for BOTH `bx1i = bm.x1 - 1` (vertical gap=24 exact!) AND
     * `< wall_hi + 4` (odd-width W=521 horizontal wall with stems at wall_lo-4 and wall_hi+4)! */
    {
        /* 19A-1: Exact 24px gap right at `bm.x0 == wp + 24` vs `bx1i_m == wp_m - 25 < wp_m - 24`! */
        const int W = 560, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 40, 260, 520, 4, 185, 14);  /* right wall wp = 259 */
        kp_canvas_draw_panel(&c, 283, 40, 540, 520, 4, 185, 14); /* bm.x0 = 283 == wp + 24; mirrored bx1i = wp_m - 24! */
        /* Floating dark stroke 3px outside Panel 0 wall (closed wall -> wall_abut decides!) */
        kp_canvas_fill_rect(&c, 262, 240, 280, 244, 12);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 40, 260, 520, 240);
        fill_mask_rect(pm + 1 * np, W, H, 283, 40, 540, 520, 240);
        /* Shift Panel 1 right by 1px too (`bm.x0 = 284 == wp + 25` -> bx1_m = 276 == wp_m - 24 if buggy!) */
        for (int shift = 0; shift <= 1; shift++) {
            kp_canvas_t cs = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&cs, 20, 40, 260, 520, 4, 185, 14);
            kp_canvas_draw_panel(&cs, 283 + shift, 40, 540, 520, 4, 185, 14);
            kp_canvas_fill_rect(&cs, 262, 240, 280 + shift, 244, 12);
            memset(pm, 0, 2u * np);
            fill_mask_rect(pm + 0 * np, W, H, 20, 40, 260, 520, 240);
            fill_mask_rect(pm + 1 * np, W, H, 283 + shift, 40, 540, 520, 240);
            float confs[2] = {0.93f, 0.93f};
            kp_region_list_t r1, r2;
            memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cs.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
            kp_canvas_t cm = kp_canvas_mirror_x(&cs);
            uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm_m != NULL);
            for (int k = 0; k < 2; k++)
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++)
                        pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm_m); kp_canvas_free(&cs); kp_canvas_free(&cm);
        }
        free(pm); kp_canvas_free(&c);
    }
    {
        /* 19A-2: Odd width W=521 horizontal TOP wall (side 2) on Panel 1 [60..461) facing Panel 0 [20..501)
         * with symmetric dark ink stems at EXACT `x = wall_lo - 4` (56) and `x = wall_hi + 4` (465) where
         * `pm[0]=160` sits right on (56,274)/(465,274): Panel 1 normally wins y=274 (~600 vs Panel 0 ~1800),
         * whereas buggy `<= wall_hi + 4` adds +2200 ONLY at x=465, flipping D1! */
        const int W = 521, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 20, 40, 501, 256, 185); /* borderless-bottom Panel 0 */
        kp_canvas_draw_panel(&c, 60, 276, 461, 520, 4, 185, 14); /* side 2 top wall: wall_lo=60, wall_hi=461 */
        /* Panel 0 stems down to y=270 (4px clear of y=274 -> Panel 0 cost ~1800) */
        kp_canvas_fill_rect(&c, 55, 254, 57, 270, 12);
        kp_canvas_fill_rect(&c, 464, 254, 466, 270, 12);
        /* Panel 1 stems up to y=273 connected horizontally at y=276 to corners (60,276)&(460,276) (cost ~600) */
        kp_canvas_fill_rect(&c, 55, 276, 62, 279, 12);
        kp_canvas_fill_rect(&c, 459, 276, 466, 279, 12);
        kp_canvas_fill_rect(&c, 55, 272, 57, 278, 12);
        kp_canvas_fill_rect(&c, 464, 272, 466, 278, 12);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 40, 501, 256, 240);
        fill_mask_rect(pm + 0 * np, W, H, 54, 272, 58, 275, 160);
        fill_mask_rect(pm + 0 * np, W, H, 463, 272, 467, 275, 160);
        fill_mask_rect(pm + 1 * np, W, H, 60, 276, 461, 520, 240);
        float confs[2] = {0.93f, 0.93f};
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 19B: Protruding 45-deg sword, flaring white-filled head (12px neck -> 48px wide tall head + chin
     * 3px clear of Panel 1 with NO neural paint outside wall -> tests 2px closed-wall apron depth!),
     * AND open-column `ー` SFX bar with a 7px gap closer to Panel 1 (3px) -> tests Pass 2 `wall_closed_at`! */
    {
        const int W = 520, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 490, 250, 4, 185, 14);
        kp_canvas_draw_panel(&c, 30, 273, 490, 530, 4, 185, 14); /* 23px gutter (<=24px -> wall_abut == 1!) */
        /* 45-deg sword breaking wall (5px clear of Panel 1 at y=273) with ZERO neural paint outside wall */
        for (int t = 0; t <= 46; t++) kp_canvas_fill_rect(&c, 120 + t - 2, 222 + t - 2, 120 + t + 2, 222 + t + 2, 12);
        /* 12px neck -> flaring 48px white-faced head (y=253..270, 3px clear of Panel 1 at y=273; ZERO pm!) */
        kp_canvas_fill_rect(&c, 254, 230, 266, 256, 12);
        kp_canvas_fill_rect(&c, 257, 230, 263, 256, 250);
        kp_canvas_fill_rect(&c, 236, 253, 284, 270, 12);
        kp_canvas_fill_rect(&c, 239, 256, 281, 267, 250);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 490, 250, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 273, 490, 530, 240);
        float confs[2] = {0.93f, 0.93f};
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        KP_CHECK(region_owns_px(&rl, 0, 166, 268)); /* 45-deg sword tip stays in Panel 0 */
        KP_CHECK(region_owns_px(&rl, 0, 237, 262)); /* flaring left cheek stays in Panel 0 */
        KP_CHECK(region_owns_px(&rl, 0, 282, 262)); /* flaring right cheek stays in Panel 0 */
        KP_CHECK(region_owns_px(&rl, 0, 260, 269)); /* flaring chin stays in Panel 0 (requires <=3px closed apron!) */
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);

        /* Pass 2 open-wall preservation: Panel 0 drawn bottom wall broken by 12px stem (x=244..256)
         * with detached 80px non-compact lower bar (`pm[0]=230`, 8px below stem vs 2px above borderless Panel 1) */
        kp_canvas_t c2 = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c2, 30, 30, 490, 250, 4, 185, 14);
        kp_canvas_fill_rect(&c2, 30, 273, 490, 530, 185); /* borderless Panel 1 (no top wall apron!) */
        kp_canvas_fill_rect(&c2, 244, 220, 256, 256, 12);
        kp_canvas_fill_rect(&c2, 210, 264, 290, 271, 12);
        uint8_t *pm2 = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm2 != NULL);
        fill_mask_rect(pm2 + 0 * np, W, H, 30, 30, 490, 250, 240);
        fill_mask_rect(pm2 + 0 * np, W, H, 244, 250, 256, 272, 230);
        fill_mask_rect(pm2 + 1 * np, W, H, 30, 273, 490, 530, 240);
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c2.px, W, H, pm2, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        KP_CHECK(region_owns_px(&rl, 0, 250, 268)); /* open-column Pass-2 preserved overhang stays in Panel 0! */
        kp_region_list_free(&rl);
        free(pm2); kp_canvas_free(&c2);
    }

    /* 19C: Interior architectural line 12px inside real border WITH an 8px narrow gutter (narrower than
     * the 12px interior offset!) MUST still snap onto the real border and NEVER surrender it to neighbor! */
    {
        const int W = 540, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 40, 260, 520, 4, 250, 14);
        kp_canvas_fill_rect(&c, 244, 44, 247, 516, 18); /* interior architectural line 12px left of border */
        kp_canvas_draw_panel(&c, 268, 40, 520, 520, 4, 185, 14); /* narrow 8px gutter! */
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 40, 260, 520, 240);
        fill_mask_rect(pm + 1 * np, W, H, 268, 40, 520, 520, 240);
        fill_mask_rect(pm + 1 * np, W, H, 256, 40, 268, 520, 120); /* slight coarse neighbor skirt into 8px gutter */
        float confs[2] = {0.93f, 0.93f};
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_idx = (rl.regions[0].x0 < 100) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, left_idx, 258, 280)); /* Real right border stays owned by left panel! */
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }

    /* 19D: (1) 3-level nested 4-wall insets A < B < C on SHADED host B (g=175) across ALL 6 confidence
     * permutations with weak corner + soft half on A; (2) narrow 4..20px gutters with 14/28px bulges &
     * 3px neighbor underprediction; (3) floating 56px skirt + odd-width Stage 5 0-ink vs 1-ink island +
     * collinear corner non-bleed + T-junction external neighbor border non-steal! */
    {
        /* 19D-1: 3-level nested insets on shaded host B (g=175) across ALL 6 confidence permutations! */
        const int W = 600, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 580, 620, 4, 210, 14);   /* C */
        kp_canvas_draw_panel(&c, 100, 90, 500, 530, 4, 175, 14);  /* B shaded g=175 (~49% of C) */
        kp_canvas_draw_panel(&c, 200, 190, 400, 410, 4, 155, 14); /* A inside shaded B (~25% of B) */
        const float perms[6][3] = {
            {0.95f, 0.92f, 0.89f}, {0.95f, 0.89f, 0.92f}, {0.92f, 0.95f, 0.89f},
            {0.92f, 0.89f, 0.95f}, {0.89f, 0.95f, 0.92f}, {0.89f, 0.92f, 0.95f}
        };
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 580, 620, 240);
        fill_mask_rect(pm + 1 * np, W, H, 100, 90, 500, 530, 240);
        fill_mask_rect(pm + 2 * np, W, H, 200, 190, 400, 410, 240);
        fill_mask_rect(pm + 2 * np, W, H, 300, 190, 400, 410, 130); /* soft right half on A */
        fill_mask_rect(pm + 2 * np, W, H, 370, 190, 400, 230, 40);  /* weak top-right corner on A! */
        for (int pi = 0; pi < 6; pi++) {
            float confs[3] = { perms[pi][0], perms[pi][1], perms[pi][2] };
            kp_region_list_t rl;
            memset(&rl, 0, sizeof(rl));
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 3);
            int idx_a = -1;
            for (int k = 0; k < 3; k++) if (rl.regions[k].x0 >= 180 && rl.regions[k].x1 <= 420) idx_a = k;
            KP_CHECK(idx_a >= 0);
            KP_CHECK(region_owns_px(&rl, idx_a, 350, 300)); /* soft half of A preserved */
            KP_CHECK(region_owns_px(&rl, idx_a, 395, 194)); /* weak corner of A preserved via shaded-host 4-wall detection! */
            kp_region_list_free(&rl);
        }
        free(pm); kp_canvas_free(&c);
    }
    {
        /* 19D-2: Narrow/medium gutters (3px, 6px, 20px) with 14px & 28px bulges AND 3px underpred
         * MUST NEVER steal neighbor's drawn border! */
        const int gaps[3] = { 3, 6, 20 };
        const int bulges[3] = { 14, 14, 28 };
        const int underp[3] = { 0, 3, 0 };
        for (int gi = 0; gi < 3; gi++) {
            const int W = 540, H = 560;
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 40, 260, 520, 4, 245, 14);
            int rx0 = 260 + gaps[gi];
            kp_canvas_draw_panel(&c, rx0, 40, 520, 520, 4, 245, 14);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 40, 260 - underp[gi], 520, 200);
            fill_mask_rect(pm + 1 * np, W, H, rx0 - bulges[gi], 40, 520, 520, 240);
            float confs[2] = {0.92f, 0.93f};
            kp_region_list_t rl;
            memset(&rl, 0, sizeof(rl));
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 2);
            int left_i = (rl.regions[0].x0 < 100) ? 0 : 1;
            KP_CHECK(region_owns_px(&rl, left_i, 258, 280));
            KP_CHECK(!region_owns_px(&rl, 1 - left_i, 258, 280));
            KP_CHECK(!region_owns_px(&rl, 1 - left_i, 259, 280)); /* outer edge of Left's border NOT stolen! */
            if (underp[gi] == 0) KP_CHECK(rl.regions[1 - left_i].x0 >= rx0 - 2); /* Right box stays at rx0! */
            kp_region_list_free(&rl);
            free(pm); kp_canvas_free(&c);
        }
    }
    {
        /* 19D-3: Pass 2 > 32px skirt zeroing (56px bulge over upper neighbor at y=4..24 with pm[3]=160
         * < 240!), collinear border (EXACT same y=320!) corner non-bleed, Stage 5 odd-width 0-ink vs
         * 1-ink island, AND external T-junction neighbor border non-steal! */
        const int W = 561, H = 640; /* odd width for exact-D1! */
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 280, 50, 500, 320, 4, 175, 14); /* bottom wall y=316..319, top wall y=50 (d=-50 <= max_in=51!) */
        /* Right panel at x=504..550 sharing EXACT collinear bottom border y=316..319 (with pm[1]
         * stopping 3px shy at y=314 so collinear wall tracing past x=500 would steal (525,318)!) */
        kp_canvas_draw_panel(&c, 504, 50, 550, 320, 4, 175, 14);
        kp_canvas_draw_panel(&c, 20, 326, 540, 620, 4, 175, 14);
        kp_canvas_draw_panel(&c, 20, 50, 273, 320, 4, 175, 14);  /* 7px left gutter */
        /* Upper panel y=0..16 spanning x=120..500 so x=120..270 seeds Panel 4 while top_r's 50px
         * bulge (y=0..320, pm=240 > pm[4]=160!) tests Pass 2 clearing beyond off > 32 (off=42)! */
        kp_canvas_draw_panel(&c, 120, 0, 500, 16, 3, 175, 14);
        uint8_t *pm = (uint8_t *)calloc(5u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 280, 0, 500, 320, 240);   /* 50px top bulge over upper panel! */
        fill_mask_rect(pm + 1 * np, W, H, 504, 50, 550, 314, 240);  /* collinear right panel (3px shy at bottom!) */
        fill_mask_rect(pm + 2 * np, W, H, 20, 326, 540, 620, 240);
        fill_mask_rect(pm + 3 * np, W, H, 20, 50, 273, 320, 240);
        fill_mask_rect(pm + 4 * np, W, H, 120, 0, 500, 16, 160);    /* upper panel pm=160 < 240! */
        float confs[5] = {0.93f, 0.92f, 0.94f, 0.93f, 0.91f};
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 5, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 5);
        int top_r = -1;
        for (int k = 0; k < 5; k++) if (rl.regions[k].x0 >= 270 && rl.regions[k].x1 <= 515 && rl.regions[k].y0 >= 40 && rl.regions[k].y1 <= 330) top_r = k;
        KP_CHECK(top_r >= 0);
        KP_CHECK(!region_owns_px(&rl, top_r, 390, 8));   /* Pass 2 > 32px cleared 50px top bulge over upper panel! */
        KP_CHECK(!region_owns_px(&rl, top_r, 271, 180)); /* Never jumped 7px left gutter onto neighbor! */
        KP_CHECK(!region_owns_px(&rl, top_r, 525, 318)); /* Never traced collinear bottom border past x=500 onto right panel! */
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);

        /* External T-junction neighbor border (Panel 1 bottom border at y=246 extending right from
         * Panel 2's right wall x=403, 28px below Panel 2's top border while Panel 2 has clean white
         * interior behind x=403, matching real overlapping T-junctions!) -> Panel 2 MUST NOT steal it! */
        {
            const int Wt = 540, Ht = 560;
            size_t npt = (size_t)Wt * (size_t)Ht;
            kp_canvas_t ct = kp_canvas_new(Wt, Ht, 255);
            kp_canvas_draw_panel(&ct, 20, 20, 520, 248, 4, 165, 14); /* wide top Panel 1 ending at y=248 */
            /* White sky strip right above Panel 1's bottom border with a grass/artwork line at x=440 */
            kp_canvas_fill_rect(&ct, 404, 230, 516, 244, 255);
            kp_canvas_fill_rect(&ct, 440, 200, 444, 246, 14);
            kp_canvas_draw_panel(&ct, 20, 218, 404, 540, 4, 250, 14); /* narrower bottom Panel 2 (white interior!) */
            uint8_t *pmt = (uint8_t *)calloc(2u * npt, 1u);
            KP_CHECK(pmt != NULL);
            fill_mask_rect(pmt + 0 * npt, Wt, Ht, 20, 20, 520, 214, 240);
            fill_mask_rect(pmt + 0 * npt, Wt, Ht, 406, 214, 520, 232, 240);
            fill_mask_rect(pmt + 1 * npt, Wt, Ht, 20, 218, 404, 540, 240);
            float cft[2] = {0.94f, 0.93f};
            kp_region_list_t rt;
            memset(&rt, 0, sizeof(rt));
            KP_CHECK_EQ(kp_segment_ml_masks_u8(ct.px, Wt, Ht, pmt, cft, 2, NULL, NULL, 0, NULL, 0, Wt, Ht, 255, 1, &rt), 0);
            KP_CHECK_EQ(rt.count, 2);
            int bot_i = (rt.regions[0].y0 > 100) ? 0 : 1;
            KP_CHECK(!region_owns_px(&rt, bot_i, 420, 246)); /* Panel 2 MUST NOT steal Panel 1's bottom border whisker! */
            KP_CHECK(region_owns_px(&rt, 1 - bot_i, 420, 246));
            kp_region_list_free(&rt);
            free(pmt); kp_canvas_free(&ct);
        }

        /* Stage 5 exact-D1 check on odd W=441: 0-ink blank island MUST be pruned, 1-ink island MUST stay! */
        const int W5 = 441, H5 = 520;
        size_t np5 = (size_t)W5 * (size_t)H5;
        kp_canvas_t c5 = kp_canvas_new(W5, H5, 255);
        kp_canvas_draw_panel(&c5, 30, 30, 411, 220, 4, 185, 14);
        kp_canvas_draw_panel(&c5, 30, 340, 411, 490, 4, 185, 14);
        c5.px[(size_t)280 * (size_t)W5 + 310u] = 15u; /* single 1-pixel ink dot inside right island! */
        uint8_t *pm5 = (uint8_t *)calloc(2u * np5, 1u);
        KP_CHECK(pm5 != NULL);
        fill_mask_rect(pm5 + 0 * np5, W5, H5, 30, 30, 411, 220, 240);
        fill_mask_rect(pm5 + 0 * np5, W5, H5, 80, 260, 160, 300, 240);  /* disconnected 0-ink island */
        fill_mask_rect(pm5 + 0 * np5, W5, H5, 270, 260, 350, 300, 240); /* disconnected 1-ink island */
        fill_mask_rect(pm5 + 1 * np5, W5, H5, 30, 340, 411, 490, 240);
        float c5f[2] = {0.93f, 0.93f};
        kp_region_list_t s1, s2;
        memset(&s1, 0, sizeof(s1)); memset(&s2, 0, sizeof(s2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c5.px, W5, H5, pm5, c5f, 2, NULL, NULL, 0, NULL, 0, W5, H5, 255, 1, &s1), 0);
        KP_CHECK_EQ(s1.count, 2);
        KP_CHECK(!region_owns_px(&s1, 0, 120, 280)); /* 0-ink island pruned by Stage 5! */
        KP_CHECK(region_owns_px(&s1, 0, 310, 280));  /* 1-ink island preserved by Stage 5! */
        kp_canvas_t c5m = kp_canvas_mirror_x(&c5);
        uint8_t *pm5_m = (uint8_t *)calloc(2u * np5, 1u);
        KP_CHECK(pm5_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H5; y++)
                for (int x = 0; x < W5; x++)
                    pm5_m[(size_t)k * np5 + (size_t)y * (size_t)W5 + (size_t)(W5 - 1 - x)] = pm5[(size_t)k * np5 + (size_t)y * (size_t)W5 + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c5m.px, W5, H5, pm5_m, c5f, 2, NULL, NULL, 0, NULL, 0, W5, H5, 255, 0, &s2), 0);
        assert_d1_region_lists_exact(&s1, &s2, W5, H5);
        kp_region_list_free(&s1); kp_region_list_free(&s2);
        free(pm5); free(pm5_m); kp_canvas_free(&c5); kp_canvas_free(&c5m);
    }

    /* 19E: Non-tautological Stage 3C tests — (1) same-row dual clusters owned by DIFFERENT panels
     * sharing a center rim -> exact D1; (2) framed window fully overlapped by slanted neighbor skirt
     * (cav_h145 > 0, cav_dom == 0) NOT stolen; (3) true 4.95px Euclidean 45-deg stroke (ca/rim4=1.70);
     * (4) dark-substrate black-filled white-outlined SFX! */
    {
        /* 19E-1: Left cavity dominated by Panel 0, right cavity dominated by Panel 1, sharing 4px center rim! */
        const int W = 560, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 274, 310, 4, 150, 14);
        kp_canvas_draw_panel(&c, 286, 20, 540, 310, 4, 150, 14);
        kp_canvas_draw_panel(&c, 20, 330, 540, 620, 4, 150, 14);
        /* Two symmetric white-filled outlined glyphs on y=240..346 (70% in top panel, 30% in bottom!)
         * sharing a 4px center dark rim at x=278..282 -> Panel 0 owns left glyph, Panel 1 owns right glyph! */
        kp_canvas_fill_rect(&c, 226, 240, 282, 346, 12);
        kp_canvas_fill_rect(&c, 230, 244, 278, 342, 250);
        kp_canvas_fill_rect(&c, 278, 240, 334, 346, 12);
        kp_canvas_fill_rect(&c, 282, 244, 330, 342, 250);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 276, 316, 240);
        fill_mask_rect(pm + 1 * np, W, H, 284, 20, 540, 316, 240);
        fill_mask_rect(pm + 2 * np, W, H, 20, 324, 540, 620, 240);
        float confs[3] = {0.93f, 0.93f, 0.94f};
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* 19E-2: Framed white window strictly inside Panel 0 fully covered by Panel 1's coarse skirt
         * (`pm[0]=240 > pm[1]=170`, so `cav_h145[1] >> 4` while `cav_dom[1] == 0`) adjacent (12px gap)
         * to a larger cross-seam outlined SFX glyph owned by Panel 1 -> without `cav_dom`, Stage 3C
         * falsely confirms Panel 0's window and clusters it with Panel 1's glyph, stealing the window! */
        const int W = 520, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        for (int y = 30; y < 530; y++) {
            int sx = 240 + ((y - 30) * 60) / 500;
            for (int x = 30; x < 490; x++) {
                if (x < sx - 6) {
                    c.px[(size_t)y * (size_t)W + (size_t)x] = (x >= sx - 10) ? 14u : 155u;
                    pm[0 * np + (size_t)y * (size_t)W + (size_t)x] = 240u;
                } else if (x > sx + 6) {
                    c.px[(size_t)y * (size_t)W + (size_t)x] = (x <= sx + 10) ? 14u : 155u;
                    pm[1 * np + (size_t)y * (size_t)W + (size_t)x] = 240u;
                }
            }
        }
        /* Panel 0's framed white window strictly inside Panel 0 at x=212..252, y=240..292 */
        kp_canvas_fill_rect(&c, 212, 240, 252, 292, 14);
        kp_canvas_fill_rect(&c, 216, 244, 248, 288, 250);
        /* Larger outlined SFX glyph 10px right (x=262..340, y=220..316) crossing seam, 85% in Panel 1! */
        kp_canvas_fill_rect(&c, 262, 220, 340, 316, 14);
        kp_canvas_fill_rect(&c, 266, 224, 336, 312, 250);
        /* Strong Panel 1 skirt (170 < 240) covering Panel 0's framed white window! */
        fill_mask_rect(pm + 1 * np, W, H, 206, 232, 270, 300, 170);
        float confs[2] = {0.92f, 0.93f};
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, left_i, 232, 266));     /* Panel 0's framed window MUST stay in Panel 0! */
        KP_CHECK(!region_owns_px(&rl, 1 - left_i, 232, 266));
        KP_CHECK(region_owns_px(&rl, 1 - left_i, 300, 266)); /* Panel 1's cross-seam SFX stays in Panel 1 */
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }
    {
        /* 19E-3: True Euclidean 4.95px-wide 45-deg white-filled outlined SFX (`ca/rim4 = 1.70 < 2.0`!)
         * + dark-substrate black-filled white-outlined SFX! */
        const int W = 520, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 490, 265, 4, 150, 14);
        kp_canvas_draw_panel(&c, 30, 285, 490, 530, 4, 110, 14);
        /* True Euclidean perpendicular distance along 45-deg diagonal: outer <= 6.5px (dark rim),
         * inner <= 2.45px (4.9px true perpendicular width -> ca/rim4 = 1.70 < 2.0, >= 4/3!) */
        for (int y = 215; y < 335; y++) {
            for (int x = 200; x < 320; x++) {
                double along = ((double)(x - 260) + (double)(y - 275)) * 0.70710678;
                double perp  = fabs(((double)(x - 260) - (double)(y - 275)) * 0.70710678);
                if (fabs(along) <= 58.0 && perp <= 6.5) c.px[(size_t)y * (size_t)W + (size_t)x] = 12u;
                if (fabs(along) <= 54.0 && perp <= 2.45) c.px[(size_t)y * (size_t)W + (size_t)x] = 250u;
            }
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 490, 265, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 285, 490, 530, 240);
        float confs[2] = {0.93f, 0.93f};
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int o_tl = region_owns_px(&rl, 0, 232, 247) ? 0 : 1;
        int o_br = region_owns_px(&rl, 0, 288, 303) ? 0 : 1;
        KP_CHECK_EQ(o_tl, o_br);
        kp_region_list_free(&rl);
        kp_canvas_free(&c);

        /* Dark page black-filled white-outlined cross-seam SFX (odd W=521 + exact D1!) */
        kp_canvas_t cd = kp_canvas_new(W, H, 8);
        kp_canvas_fill_rect(&cd, 30, 30, 490, 265, 220);
        kp_canvas_fill_rect(&cd, 34, 34, 486, 261, 65);
        kp_canvas_fill_rect(&cd, 30, 285, 490, 530, 220);
        kp_canvas_fill_rect(&cd, 34, 289, 486, 526, 65);
        kp_canvas_fill_rect(&cd, 216, 226, 284, 344, 245);
        kp_canvas_fill_rect(&cd, 220, 230, 280, 340, 12);
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cd.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 0, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int od_t = region_owns_px(&rl, 0, 250, 245) ? 0 : 1;
        int od_b = region_owns_px(&rl, 0, 250, 325) ? 0 : 1;
        KP_CHECK_EQ(od_t, od_b);
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&cd);
    }

    /* 19F: (1) Unframed inset precedence (`is_inset` sole guard); (2) 80px diagonal overhanging speedline
     * (`forbid_bg[i] = 1` sole guard); (3) corner-touching neighbor diagonal border with distant Panel 1
     * core (`p_other >= 128` wall-apron sole guard!) + exact D1! */
    {
        /* Part 1: Unframed borderless inset strictly inside host (no drawn border walls!) with
         * realistic tapered neural probability (core 235, body 165 >= 145) against full-confidence
         * host (255): `is_inset` is the sole guard preventing the host from swallowing the body! */
        const int W = 480, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 460, 540, 4, 195, 14);
        kp_canvas_fill_rect(&c, 130, 160, 350, 390, 160);
        kp_canvas_fill_rect(&c, 180, 220, 300, 330, 30);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 460, 540, 255);
        fill_mask_rect(pm + 1 * np, W, H, 130, 160, 350, 390, 165);
        fill_mask_rect(pm + 1 * np, W, H, 200, 240, 280, 310, 235);
        float confs[2] = {0.95f, 0.85f};
        kp_region_list_t rl, rl_mir;
        memset(&rl, 0, sizeof(rl));
        memset(&rl_mir, 0, sizeof(rl_mir));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int ins_i = (rl.regions[0].x0 > 80) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, ins_i, 240, 275));
        KP_CHECK(region_owns_px(&rl, ins_i, 150, 180));
        KP_CHECK(region_owns_px(&rl, ins_i, 330, 370));
        KP_CHECK(region_owns_px(&rl, 1 - ins_i, 50, 50));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pmm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pmm != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pmm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pmm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &rl_mir), 0);
        assert_d1_region_lists_exact(&rl, &rl_mir, W, H);
        kp_canvas_free(&cm); free(pmm);
        kp_region_list_free(&rl); kp_region_list_free(&rl_mir);
        free(pm); kp_canvas_free(&c);
    }
    {
        /* Part 2: Fine 45-degree 1px overhanging speedline/whip extending 80px from Panel 0's
         * bottom border (`forbid_bg[i] = 1` non-erasure invariant!) */
        const int W = 500, H = 500;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 470, 200, 4, 185, 14);
        kp_canvas_draw_panel(&c, 30, 380, 470, 470, 4, 185, 14);
        for (int t = 0; t < 82; t++) c.px[(size_t)(199 + t) * (size_t)W + (size_t)(200 + t)] = 18u;
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 470, 200, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 380, 470, 470, 240);
        float confs[2] = {0.93f, 0.93f};
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        KP_CHECK(region_owns_px(&rl, 0, 280, 279) || region_owns_px(&rl, 1, 280, 279));
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }
    {
        /* Part 3: External step-corner border theft with dark interior artwork behind straight
         * vertical wall (`wall_closed_at == 0`!) while abutting wider neighbor panel has tapered
         * neural mask (`pm=2` on its outer 4px top border, `pm=80 >= 48` 12px below): the
         * `oth` along-wall neighbor guard (+2200/px!) is the SOLE guard blocking border theft! */
        const int W = 560, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 120, 40, 520, 340, 4, 185, 14);
        kp_canvas_fill_rect(&c, 120, 300, 146, 340, 12); /* dark artwork behind x=120 -> wall_closed==0 */
        kp_canvas_draw_panel(&c, 20, 316, 120, 600, 4, 245, 14); /* wider neighbor abutting x=120 at y=316..319 */
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 120, 40, 520, 340, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 344, 120, 600, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 328, 120, 344, 80); /* tapered stride-8 mask >= 48 at 12px */
        fill_mask_rect(pm + 1 * np, W, H, 20, 316, 120, 328, 2);  /* faint blur on outer 4px border */
        float confs[2] = {0.93f, 0.94f};
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int top_i = (r1.regions[0].y0 < 100) ? 0 : 1;
        KP_CHECK(region_owns_px(&r1, 1 - top_i, 108, 318));
        KP_CHECK(!region_owns_px(&r1, top_i, 108, 318));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
}

/* T20: Bounded rim-driven SFX peeling, multi-line staircase text non-vacuum, Mode 2 shaded-balloon
 * Jordan-curve & overshoot guards, shaded/dark-bright insets + unframed negative control, thick/shaded
 * external T-junctions, narrow-gutter arch + gray-strip Jacobi snapping, and inset-adjacent corridors */
static void test_t20_peeler_scaling_shaded_balloons_insets_arch_and_corridors(void) {
    /* 20A: (1) Dark-rim + white-moat + 1px halftone SFX peeler complexity guard;
     *      (2) Staircase multi-line display text boxes MUST NOT vacuum hair in empty union corner! */
    {
        const int W = 520, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 500, 270, 4, 245, 14);
        kp_canvas_draw_panel(&c, 20, 290, 500, 540, 4, 245, 14);
        /* 220x220 box with 6px dark rim, 6px white moat, and 1px halftone checkerboard inside */
        kp_canvas_draw_rect_border(&c, 150, 170, 370, 390, 6, 12);
        for (int y = 182; y < 378; y++)
            for (int x = 162; x < 358; x++)
                if (((x + y) & 1) == 0) c.px[(size_t)y * (size_t)W + (size_t)x] = 18u;
        int tb[4] = { 150, 170, 370, 390 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 500, 270, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 290, 500, 540, 240);
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        int tb_m[4] = { W - tb[2], tb[1], W - tb[0], tb[3] };
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, tb_m, 1, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* Non-tautological frame-crossing SFX peeling check (8px border crossing a bold glyph
         * 70% in Top panel, 30% in Bottom panel -> peeler detaches border so glyph stays indivisible!) */
        const int W = 561, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 531, 276, 8, 235, 14);
        kp_canvas_draw_panel(&c, 30, 268, 531, 530, 8, 235, 14); /* shared 8px border at y=268..275! */
        kp_canvas_fill_rect(&c, 260, 232, 300, 300, 14); /* bold glyph straddling 8px border (62% top, 38% bot) */
        int tb[4] = { 230, 224, 330, 312 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 531, 272, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 272, 531, 530, 240);
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int top_i = (r1.regions[0].y0 < 100) ? 0 : 1;
        KP_CHECK(region_owns_px(&r1, top_i, 280, 248));
        KP_CHECK(region_owns_px(&r1, top_i, 280, 294)); /* bottom lobe stays unified with top panel! */
        KP_CHECK(!region_owns_px(&r1, 1 - top_i, 280, 294));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        int tb_m[4] = { W - tb[2], tb[1], W - tb[0], tb[3] };
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, tb_m, 1, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* Staircase multi-line title straddling vertical gutter: background hair sliver inside the
         * empty left corner of the union box (outside both individual `tb_all[i]`!) stays in Left! */
        const int W = 520, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 250, 540, 4, 210, 14);
        kp_canvas_draw_panel(&c, 266, 20, 500, 540, 4, 210, 14);
        /* Line 1 narrow box [240..440, 80..140], Line 2 wide box [170..440, 150..210] */
        kp_canvas_fill_rect(&c, 244, 84, 436, 136, 255);
        kp_canvas_fill_rect(&c, 252, 92, 276, 128, 12); /* letter on Line 1 */
        kp_canvas_fill_rect(&c, 340, 92, 420, 128, 12);
        kp_canvas_fill_rect(&c, 174, 154, 436, 206, 255);
        kp_canvas_fill_rect(&c, 182, 162, 206, 198, 12); /* protruding left letter on Line 2 */
        kp_canvas_fill_rect(&c, 320, 162, 420, 198, 12);
        /* Background hair sliver inside Left panel at [184..196, 86..134] (inside union, OUTSIDE tb0/tb1!) */
        kp_canvas_fill_rect(&c, 184, 86, 196, 134, 70);
        int tbs[8] = { 240, 80, 440, 140, 170, 150, 440, 210 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 250, 540, 240);
        fill_mask_rect(pm + 1 * np, W, H, 266, 20, 500, 540, 240);
        float confs[2] = { 0.93f, 0.95f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tbs, 2, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int li = (r1.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
        KP_CHECK(region_owns_px(&r1, ri, 194, 180)); /* protruding letter stays with title on Right! */
        KP_CHECK(region_owns_px(&r1, li, 190, 110)); /* hair sliver in union corner stays in Left! */
        KP_CHECK(!region_owns_px(&r1, ri, 190, 110));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        int tbs_m[8] = { W - tbs[2], tbs[1], W - tbs[0], tbs[3], W - tbs[6], tbs[5], W - tbs[4], tbs[7] };
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, tbs_m, 2, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 20B: Mode 2 shaded-balloon Jordan-curve negative control (uniform gray interior, NO outline)
     *      + real shaded balloon (g=140) with +12px oversized bmask over shaded panels (g=145)! */
    {
        const int W = 440, H = 560;
        size_t np = (size_t)W * (size_t)H;
        /* NegCtrl: uniform dark-gray g=110 interior, false bmask straddling border -> MUST NOT steal! */
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 410, 260, 4, 110, 14);
        kp_canvas_draw_panel(&c, 30, 280, 410, 530, 4, 110, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *bm = (uint8_t *)calloc(np, 1u);
        KP_CHECK(pm != NULL && bm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 410, 260, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 280, 410, 530, 240);
        fill_mask_rect(bm, W, H, 160, 170, 280, 320, 230);
        float pconfs[2] = { 0.92f, 0.92f }, bconfs[1] = { 0.93f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconfs, 2, bm, bconfs, 1, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int p0 = (rl.regions[0].y0 < 100) ? 0 : 1, p1 = 1 - p0;
        KP_CHECK(region_owns_px(&rl, p1, 220, 300));
        KP_CHECK(!region_owns_px(&rl, p0, 220, 300));
        kp_region_list_free(&rl);
        kp_canvas_free(&c);

        /* PosCtrl + Overshoot guard: real g=140 balloon with +12px bmask over g=145 panels + D1 */
        c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 410, 260, 4, 145, 14);
        kp_canvas_draw_panel(&c, 30, 280, 410, 530, 4, 145, 14);
        kp_canvas_fill_rect(&c, 166, 176, 274, 324, 14);
        kp_canvas_fill_rect(&c, 170, 180, 270, 320, 140);
        for (int ty = 198; ty <= 295; ty += 18) kp_canvas_fill_rect(&c, 195, ty, 245, ty + 7, 14);
        kp_canvas_fill_rect(&c, 210, 330, 230, 340, 14);
        memset(bm, 0, np);
        fill_mask_rect(bm, W, H, 154, 164, 286, 336, 230);
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pconfs, 2, bm, bconfs, 1, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        p0 = (r1.regions[0].y0 < 100) ? 0 : 1; p1 = 1 - p0;
        KP_CHECK(region_owns_px(&r1, p0, 220, 210));
        KP_CHECK(region_owns_px(&r1, p0, 220, 305)); /* balloon intact! */
        KP_CHECK(region_owns_px(&r1, p1, 220, 334)); /* outside art stays in Panel 1! */
        KP_CHECK(region_owns_px(&r1, p1, 158, 282)); /* Panel 1 border outside balloon NOT stolen! */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *bm_m = (uint8_t *)calloc(np, 1u);
        KP_CHECK(pm_m != NULL && bm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                bm_m[(size_t)y * (size_t)W + (size_t)(W - 1 - x)] = bm[(size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, pconfs, 2, bm_m, bconfs, 1, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(bm); free(pm_m); free(bm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 20C: Shaded-host inset (22px bulge over host art + dark-page bright A=210 inset + unframed
     *      20px white-matte negative control) + thick-border shaded-fill external T-junctions! */
    {
        const int W = 600, H = 640;
        size_t np = (size_t)W * (size_t)H;
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        /* 22px bulge into shaded host g=175 over dark host artwork */
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 580, 620, 4, 175, 14);
        kp_canvas_draw_panel(&c, 180, 180, 420, 440, 4, 145, 14);
        kp_canvas_fill_rect(&c, 162, 260, 172, 340, 14);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 580, 620, 240);
        fill_mask_rect(pm + 1 * np, W, H, 158, 180, 420, 440, 240);
        fill_mask_rect(pm + 1 * np, W, H, 390, 180, 420, 220, 40);
        float confs[2] = { 0.94f, 0.90f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int ins_i = (rl.regions[0].x0 > 100) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, 1 - ins_i, 166, 300)); /* host artwork NOT stolen by inset bulge! */
        KP_CHECK(region_owns_px(&rl, ins_i, 415, 185));     /* inset weak corner recovered! */
        kp_region_list_free(&rl); kp_canvas_free(&c);

        /* Dark-page bright-fill (A=210) framed inset over shaded dark host (g=60) */
        c = kp_canvas_new(W, H, 8);
        kp_canvas_draw_panel(&c, 20, 20, 580, 620, 4, 60, 235);
        kp_canvas_draw_panel(&c, 180, 180, 420, 440, 4, 210, 235);
        memset(pm, 0, 2u * np);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 580, 620, 240);
        fill_mask_rect(pm + 1 * np, W, H, 180, 180, 420, 440, 240);
        fill_mask_rect(pm + 1 * np, W, H, 390, 180, 420, 220, 40);
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 0, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        ins_i = (rl.regions[0].x0 > 100) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, ins_i, 415, 185));
        kp_region_list_free(&rl); kp_canvas_free(&c);

        /* Negative control: dark-page unframed 20px white-matte rect MUST NOT fire inset_act */
        c = kp_canvas_new(W, H, 8);
        kp_canvas_draw_panel(&c, 20, 20, 580, 620, 4, 75, 235);
        kp_canvas_fill_rect(&c, 200, 190, 400, 410, 240);
        kp_canvas_fill_rect(&c, 220, 210, 380, 390, 150);
        kp_canvas_fill_rect(&c, 375, 195, 395, 225, 230);
        memset(pm, 0, 2u * np);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 580, 620, 240);
        fill_mask_rect(pm + 1 * np, W, H, 200, 190, 400, 410, 240);
        fill_mask_rect(pm + 1 * np, W, H, 365, 190, 400, 235, 30);
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 0, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int host_i = (rl.regions[0].x0 < 50) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, host_i, 385, 210));
        kp_region_list_free(&rl); kp_canvas_free(&c);
        free(pm);
    }

    /* 20D: Non-tautological external T-junctions on shaded interior (fill=165/65) with thick 6px
     *      borders (Light & Dark) — both mid-wall T-bar AND corner T-junction with neighbor mask bulge! */
    for (int dark = 0; dark < 2; dark++) {
        const int W = 521, H = 560;
        size_t np = (size_t)W * (size_t)H;
        uint8_t fill_v = dark ? 65u : 165u;
        uint8_t brd_v = dark ? 235u : 14u;
        /* Part 1: True mid-wall external T-bar with Panel 0 bulging right along T-bar while Panel 1 stops 12px short */
        kp_canvas_t c = kp_canvas_new(W, H, dark ? 8u : 255u);
        kp_canvas_draw_panel(&c, 30, 30, 250, 520, 6, fill_v, brd_v);
        kp_canvas_draw_panel(&c, 264, 264, 491, 520, 6, fill_v, brd_v);
        kp_canvas_fill_rect(&c, 250, 264, 264, 270, brd_v);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 250, 520, 240);
        fill_mask_rect(pm + 0 * np, W, H, 250, 260, 286, 274, 200);
        fill_mask_rect(pm + 1 * np, W, H, 264, 276, 491, 520, 240);
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1;
        KP_CHECK(rl.regions[left_i].x1 <= 256);
        KP_CHECK(!region_owns_px(&rl, left_i, 274, 267));
        KP_CHECK(region_owns_px(&rl, 1 - left_i, 274, 267));
        kp_region_list_free(&rl); kp_canvas_free(&c);

        /* Part 2: Corner T-junction with Panel 0 underpredicted 4px & Panel 1 bulging right along y=244..250 */
        c = kp_canvas_new(W, H, dark ? 8u : 255u);
        kp_canvas_draw_panel(&c, 30, 30, 491, 250, 6, fill_v, brd_v);
        kp_canvas_draw_panel(&c, 30, 244, 406, 520, 6, fill_v, brd_v);
        memset(pm, 0, 2u * np);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 491, 240, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 244, 406, 520, 240);
        fill_mask_rect(pm + 1 * np, W, H, 406, 244, 445, 251, 200);
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int bot_i = (rl.regions[0].y0 > 150) ? 0 : 1;
        KP_CHECK(rl.regions[bot_i].x1 <= 410);
        KP_CHECK(!region_owns_px(&rl, bot_i, 425, 247));
        KP_CHECK(region_owns_px(&rl, 1 - bot_i, 425, 247));
        kp_region_list_free(&rl);
        free(pm); kp_canvas_free(&c);
    }

    /* 20E: Narrow-gutter interior arch line (12px inside) + 8px gutter & 14px neighbor bulge
     *      (both under=0 and under=3!) + medium-gray gutter strip (g=185) + exact D1! */
    for (int sub = 0; sub < 3; sub++) {
        const int W = 540, H = 560;
        size_t np = (size_t)W * (size_t)H;
        int gap = (sub < 2) ? 8 : 12;
        int bulge = (sub < 2) ? 14 : 28;
        int under = (sub == 0) ? 0 : 3;
        int rx0 = 260 + gap;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        if (sub == 2) kp_canvas_fill_rect(&c, 260, 40, rx0, 520, 185);
        kp_canvas_draw_panel(&c, 20, 40, 260, 520, 4, (sub < 2) ? 250u : 245u, 14);
        if (sub < 2) kp_canvas_fill_rect(&c, 244, 44, 247, 516, 18); /* 12px interior arch line */
        kp_canvas_draw_panel(&c, rx0, 40, 520, 520, 4, (sub < 2) ? 185u : 245u, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 40, 260 - under, 520, 240);
        fill_mask_rect(pm + 1 * np, W, H, rx0 - bulge, 40, 520, 520, 240);
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int li = (r1.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
        KP_CHECK(region_owns_px(&r1, li, 258, 280));
        KP_CHECK(region_owns_px(&r1, li, 259, 280));
        KP_CHECK(!region_owns_px(&r1, ri, 258, 280));
        KP_CHECK(region_owns_px(&r1, ri, rx0 + 1, 280));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 20F: Inset-adjacent 26px narrow panel corridor + unbroken right-wall extension across a
     *      3px external T-junction (both sealed & open bottom border, probing ALL corridor
     *      hatching columns + exact D1!) */
    for (int open_bot = 0; open_bot < 2; open_bot++) {
        const int W = 600, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Top-left Panel 0 [40..320, 40..420] with vertical hatching + bottom border at y=416..419 */
        kp_canvas_draw_panel(&c, 40, 40, 320, 420, 4, 235, 14);
        for (int hx = 296; hx < 316; hx += 6) kp_canvas_fill_rect(&c, hx, 44, hx + 2, 416, 35);
        /* Bottom host Panel 2 [20..560, 434..680] with 3px external T-junction hitting x=320 at y=400..402 */
        kp_canvas_draw_panel(&c, 20, 434, 560, 680, 4, 240, 14);
        kp_canvas_fill_rect(&c, 320, 400, 560, 403, 14);
        /* 4-wall inset Panel 1 [140..294, 320..520] leaving a 26px corridor x=294..320 beside Panel 0's wall! */
        kp_canvas_draw_panel(&c, 140, 320, 294, 520, 4, 220, 14);
        if (open_bot) kp_canvas_fill_rect(&c, 294, 415, 316, 421, 235);
        else kp_canvas_fill_rect(&c, 303, 415, 306, 421, 235);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        /* Panel 0's neural mask stops short at y=380 (40px shy of y=420 corner!) */
        fill_mask_rect(pm + 0 * np, W, H, 40, 40, 320, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 140, 320, 294, 520, 240);
        /* Bottom host mask wraps behind inset up to y=350 and bulges strongly into corridor! */
        fill_mask_rect(pm + 2 * np, W, H, 20, 434, 560, 680, 240);
        fill_mask_rect(pm + 2 * np, W, H, 140, 350, 294, 434, 220);
        fill_mask_rect(pm + 2 * np, W, H, 294, 384, 320, 434, 150);
        float confs[3] = { 0.93f, 0.91f, 0.94f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int top_i = -1, bot_i = -1;
        for (int k = 0; k < 3; k++) {
            if (r1.regions[k].y0 < 100) top_i = k;
            else if (r1.regions[k].y1 > 600) bot_i = k;
        }
        KP_CHECK(top_i >= 0 && bot_i >= 0);
        for (int hx = 296; hx < 316; hx += 6) {
            KP_CHECK(region_owns_px(&r1, top_i, hx, 370));
            KP_CHECK(!region_owns_px(&r1, bot_i, hx, 370));
            KP_CHECK(region_owns_px(&r1, top_i, hx, 408));
            KP_CHECK(!region_owns_px(&r1, bot_i, hx, 408));
        }
        KP_CHECK(region_owns_px(&r1, top_i, 318, 414)); /* Extended right wall reaches bottom corner! */
        KP_CHECK(region_owns_px(&r1, bot_i, 450, 436)); /* Bottom host preserves its top border! */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
}

/* =========================================================================
 * T21: Topological Inset, Jordan-Curve, Corner-Lock, Corridor & Peeler Guards (Exact D1):
 *   21A: Enclosed-cavity bubble guard protects 4-wall framed insets on 1..4px bulges
 *   21B: Unframed solid mid-gray slab (125 Light/Dark) must NOT trigger inset_act
 *   21C: Mode 2 shaded-balloon Jordan-curve NegCtrl with dense internal dark text holes
 *   21D: Full-bleed ARCH, 6px overshoot/shared-top/gap=1, mutual-bulge ARCH, shared-edge step corner
 *   21E: Inset-adjacent diagonal non-bleed A/B + Pass-1/Pass-2 soft-sliver rejection + 8px peeler
 *   21F: Gutter-crossing back-wall block + sealed drawn-frame cavity screentone completion
 *   21G: 144-dir SFX peeler halftone/lattice DoS complexity guard
 * ========================================================================= */
static void test_t21_inset_bright_cavity_jordan_perp_corridor_cavity_and_peeler_dos(void) {
    /* 21A: Enclosed bright-cavity contraction must NEVER erase a 4-wall framed inset on a 1..4px bulge inside a bright host! */
    for (int bulge = 1; bulge <= 4; bulge += 3) {
        const int W = 601, H = 800;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 581, 320, 4, 240, 14);
        kp_canvas_draw_panel(&c, 20, 340, 320, 580, 4, 245, 14);
        kp_canvas_draw_panel(&c, 120, 390, 260, 520, 4, 230, 14);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 581, 320, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 340, 320, 580, 240);
        fill_mask_rect(pm + 2 * np, W, H, 120 - bulge, 390, 260, 520, 240);
        float confs[3] = { 0.94f, 0.93f, 0.91f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 21B: Unframed solid mid-gray slab (g=125 Light & Dark) must NOT bypass thin_ok via th==0! */
    for (int dark = 0; dark < 2; dark++) {
        const int W = 601, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, dark ? 8u : 255u);
        kp_canvas_draw_panel(&c, 20, 20, 581, 620, 4, dark ? 40u : 235u, dark ? 235u : 14u);
        kp_canvas_fill_rect(&c, 200, 190, 401, 410, 125u); /* unframed solid mid-gray! */
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 581, 620, 240);
        fill_mask_rect(pm + 1 * np, W, H, 200, 190, 401, 410, 240);
        fill_mask_rect(pm + 1 * np, W, H, 365, 190, 401, 235, 30);
        float confs[2] = { 0.94f, 0.85f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int host_i = (rl.regions[0].x0 < 50) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, host_i, 385, 210));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 21C: Mode 2 shaded-balloon NegCtrl with dense internal dark hatching/text holes (NO outline!) */
    {
        const int W = 441, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 30, 30, 411, 260, 4, 130, 14);
        kp_canvas_draw_panel(&c, 30, 264, 411, 530, 4, 130, 14);
        for (int y = 185; y < 310; y += 5)
            for (int x = 165; x < 276; x += 6)
                if (y < 256 || y > 268) kp_canvas_fill_rect(&c, x, y, x + 3, y + 3, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *bm = (uint8_t *)calloc(np, 1u);
        KP_CHECK(pm != NULL && bm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 411, 260, 240);
        fill_mask_rect(pm + 1 * np, W, H, 30, 264, 411, 530, 240);
        fill_mask_rect(bm, W, H, 160, 180, 281, 315, 230);
        float pcf[2] = { 0.92f, 0.92f }, bcf[1] = { 0.93f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, pcf, 2, bm, bcf, 1, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int p1 = (rl.regions[0].y0 > 150) ? 0 : 1;
        KP_CHECK(region_owns_px(&rl, p1, 220, 295));
        KP_CHECK(!region_owns_px(&rl, 1 - p1, 220, 295));
        kp_region_list_free(&rl); free(pm); free(bm); kp_canvas_free(&c);
    }

    /* 21D: Full-bleed ARCH + 6px overshoot + mutual-bulge ARCH + shared-edge step corner + D1! */
    for (int sub = 0; sub < 4; sub++) {
        const int W = 541, H = 560;
        size_t np = (size_t)W * (size_t)H;
        int gap = (sub == 2) ? 1 : 8;
        int rx0 = 260 + gap;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        if (sub == 0) {
            /* Full-bleed top/bottom Panel 0 with 12px interior arch */
            kp_canvas_fill_rect(&c, 20, 0, 260, H, 250);
            kp_canvas_fill_rect(&c, 20, 0, 24, H, 14);
            kp_canvas_fill_rect(&c, 256, 0, 260, H, 14);
            kp_canvas_fill_rect(&c, 244, 4, 247, H - 4, 18);
            kp_canvas_draw_panel(&c, rx0, 40, 521, 520, 4, 185, 14);
        } else {
            kp_canvas_draw_panel(&c, 20, 40, 260, 520, 4, 250, 14);
            kp_canvas_fill_rect(&c, 244, 44, 247, 516, 18);
            kp_canvas_draw_panel(&c, rx0, 40, 521, 520, 4, 185, 14);
            if (sub == 1) kp_canvas_fill_rect(&c, rx0 - 6, 40, rx0, 44, 14); /* 6px overshoot */
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        int py0 = (sub == 0) ? 0 : 40, py1 = (sub == 0) ? H : 520;
        int l_bulge = (sub == 3) ? 14 : 0; /* sub==3: mutual bulge! */
        fill_mask_rect(pm + 0 * np, W, H, 20, py0, 260 + l_bulge, py1, 240);
        fill_mask_rect(pm + 1 * np, W, H, rx0 - 14, 40, 521, 520, 240);
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int li = (r1.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
        KP_CHECK(region_owns_px(&r1, li, 258, 280));
        KP_CHECK(!region_owns_px(&r1, ri, 258, 280));
        KP_CHECK(region_owns_px(&r1, ri, rx0 + 1, 280));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 21E: Shared-edge step corner clamp + Pass-1/Pass-2 soft-sliver rejection + 8px peeler */
    {
        const int W = 521, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 40, 320, 300, 4, 240, 14);
        kp_canvas_draw_panel(&c, 40, 296, 320, 600, 4, 240, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 40, 320, 300, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 310, 320, 600, 240); /* top underpredicted 14px! */
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1;
        KP_CHECK(rl.regions[top_i].y1 <= 303);
        KP_CHECK(!region_owns_px(&rl, top_i, 318, 308));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);

        /* Soft gray background sliver (g=88) inside a jet-black title box (g=12) MUST stay in Left! */
        const int SW = 721, SH = 720;
        size_t snp = (size_t)SW * (size_t)SH;
        c = kp_canvas_new(SW, SH, 255);
        kp_canvas_draw_panel(&c, 30, 30, 350, SH - 30, 4, 235, 14);
        kp_canvas_draw_panel(&c, 366, 30, SW - 30, SH - 30, 4, 235, 14);
        kp_canvas_fill_rect(&c, 342, 120, 452, 175, 255);
        kp_canvas_fill_rect(&c, 346, 128, 376, 168, 12);
        kp_canvas_fill_rect(&c, 386, 128, 446, 168, 12);
        kp_canvas_fill_rect(&c, 306, 128, 330, 168, 88); /* soft gray background sliver! */
        int tb[4] = { 298, 118, 456, 178 };
        pm = (uint8_t *)calloc(2u * snp, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * snp, SW, SH, 30, 30, 350, SH - 30, 240);
        fill_mask_rect(pm + 1 * snp, SW, SH, 366, 30, SW - 30, SH - 30, 240);
        float scf[2] = { 0.93f, 0.95f };
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, SW, SH, pm, scf, 2, NULL, NULL, 0, tb, 1, SW, SH, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int li = (rl.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
        KP_CHECK(region_owns_px(&rl, li, 318, 148));
        KP_CHECK(!region_owns_px(&rl, ri, 318, 148));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 21F: Gutter-crossing back-wall block (panel must NOT jump across white gutter onto an
     *      underpredicted neighbor's vertical frame wall, even when the neighbor's lower border
     *      is open/broken so opposing-wall non-crossing cannot mask the guard!) */
    for (int sub = 0; sub < 2; sub++) {
        const int W = 601, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        int rx0 = (sub == 0) ? 248 : 246;
        int r_bw = (sub == 0) ? 5 : 4;
        kp_canvas_draw_panel(&c, rx0, 40, 580, 680, r_bw, 225, 14);
        if (sub == 1) kp_canvas_fill_rect(&c, rx0 - 2, 470, rx0 + r_bw + 4, 670, 225);
        kp_canvas_fill_rect(&c, 20, 200, 240, 460, 245);
        kp_canvas_draw_rect_border(&c, 20, 200, 236, 460, 4, 14);
        kp_canvas_fill_rect(&c, 220, 240, 242, 420, 255);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 200, 241, 460, 240);
        fill_mask_rect(pm + 1 * np, W, H, rx0 + 4, 40, 580, 680, 240);
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int li = (rl.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
        KP_CHECK(rl.regions[li].y0 >= 190);
        KP_CHECK(rl.regions[li].x1 <= 242);
        KP_CHECK(!region_owns_px(&rl, li, rx0 + 1, 320));
        KP_CHECK(region_owns_px(&rl, ri, rx0 + 1, 320));
        KP_CHECK(!region_owns_px(&rl, li, rx0 + 2, 160));
        KP_CHECK(region_owns_px(&rl, ri, rx0 + 2, 160));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 21G: 144-dir SFX peeler halftone/lattice DoS guard (10 overlapping 280x280 checkerboard boxes) */
    {
        const int W = 800, H = 960;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 780, 460, 4, 240, 14);
        kp_canvas_draw_panel(&c, 20, 480, 780, 940, 4, 240, 14);
        for (int y = 260; y < 640; y++)
            for (int x = 160; x < 640; x++)
                if (((x + y) & 1) == 0) c.px[(size_t)y * (size_t)W + (size_t)x] = 20u;
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 460, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 480, 780, 940, 240);
        int tbs[40];
        for (int i = 0; i < 10; i++) {
            tbs[i * 4 + 0] = 200 + i * 4;
            tbs[i * 4 + 1] = 300 + i * 4;
            tbs[i * 4 + 2] = 480 + i * 4;
            tbs[i * 4 + 3] = 580 + i * 4;
        }
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tbs, 10, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
}

/* =========================================================================
 * T22: Cavity Jacobi Wavefront, K==1 Skirt Split, Atomic Overhangs, Inset Occlusion,
 *      Zero-Gutter Corner T-Junctions, Slanted Seam Apron & 1D Hatching Peeling (Exact D1):
 *   22A: Cavity wavefront non-jump across 1px/2px gutters + odd-width touching shared-wall D1
 *        + sealed narrow vertical-hatched channel completion & interior-box non-dust protection
 *   22B: Single-mask (K==1) clean-gutter split with soft pm=90 skirt outside box (exact D1)
 *   22C: Atomic CC non-shearing for local detached stroke straddling max_gap + connected sword
 *        straddling conn_max_gap (Light & Dark) + distant detached folio negative control
 *   22D: Inset-occluded host border + narrow 16/24px hatched corridor matrix (Light & Dark,
 *        sealed & open bottom, exact D1, zero erasure)
 *   22E: Zero-gutter 3-panel corner T-junction bulge (sw=4,6,8) + hatched TrueMidTBar
 *        + slanted border meeting wider abutting panel with hatched left wall (exact D1)
 *   22F: Dense 1D pitch=6 hatching cross-seam SFX peeling without false lattice rejection (D1)
 * ========================================================================= */
static void test_t22_cavity_wavefront_inset_occlusion_tjunc_and_overhang_atomicity(void) {
    /* 22A: Cavity wavefront non-jump across 0px/1px/2px gutters on odd width W=481 + sealed
     *      narrow hatched channels (48..255px) + interior-box tiny ink dot protection (exact D1) */
    for (int gap = 0; gap <= 2; gap++) {
        const int W = 481, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        int lx1 = 236;
        int rx0 = (gap == 0) ? (lx1 - 4) : (lx1 + gap);
        kp_canvas_draw_panel(&c, 24, 30, lx1, 520, 4, 240, 14);
        kp_canvas_draw_panel(&c, rx0, 30, 457, 520, 4, 240, 14);
        /* Narrow sealed vertical hatching channels (4x36 = 144px in [48..255]) + tiny 2x2 ink dot inside box */
        for (int hx = 192; hx < 224; hx += 6) kp_canvas_fill_rect(&c, hx, 120, hx + 2, 162, 18);
        kp_canvas_fill_rect(&c, 192, 120, 224, 122, 18);
        kp_canvas_fill_rect(&c, 192, 160, 224, 162, 18);
        kp_canvas_fill_rect(&c, 120, 240, 122, 242, 20); /* 2x2 interior dot inside pm==0 hole */
        kp_canvas_fill_rect(&c, 10, 10, 12, 12, 20);     /* 2x2 outer gutter dust speck */
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        /* Underpredict Left around right cavity, bottom half of narrow channels & interior dot hole! */
        fill_mask_rect(pm + 0 * np, W, H, 24, 30, lx1 - 12, 520, 240);
        fill_mask_rect(pm + 0 * np, W, H, 108, 228, 134, 254, 0);
        fill_mask_rect(pm + 0 * np, W, H, 192, 140, 224, 162, 0);
        fill_mask_rect(pm + 0 * np, W, H, 188, 124, 224, 140, 200);
        fill_mask_rect(pm + 1 * np, W, H, rx0 + 10, 30, 457, 520, 240);
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int li = (r1.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
        /* Left keeps its own border & interior dot & narrow hatched channels without jumping gutter! */
        KP_CHECK(region_owns_px(&r1, li, (gap >= 1) ? (lx1 - 2) : (lx1 - 4), 280));
        KP_CHECK(region_owns_px(&r1, li, 120, 240));
        KP_CHECK(!region_owns_px(&r1, li, 10, 10) && !region_owns_px(&r1, ri, 10, 10));
        KP_CHECK(region_owns_px(&r1, li, 195, 150));
        if (gap >= 1) {
            KP_CHECK(!region_owns_px(&r1, li, rx0 + 1, 280));
            KP_CHECK(region_owns_px(&r1, ri, rx0 + 1, 280));
        } else {
            KP_CHECK(region_owns_px(&r1, ri, rx0 + 3, 280));
        }
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 22B: K==1 clean-gutter split with soft pm=90 skirts outside box containing real ink (exact D1!) */
    {
        const int W = 501, H = 600;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 30, 461, 280, 4, 210, 14);
        kp_canvas_draw_panel(&c, 40, 320, 461, 570, 4, 210, 14);
        /* Ink inside the soft pm=90 skirt strictly outside box (x=22..36 < 40) on bottom half! */
        kp_canvas_fill_rect(&c, 22, 420, 36, 445, 18);
        uint8_t *pm = (uint8_t *)calloc(np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm, W, H, 40, 30, 461, 570, 240);
        /* Soft pm=90 skirts protruding outside box on both left & right across both halves! */
        fill_mask_rect(pm, W, H, 16, 30, 40, 570, 90);
        fill_mask_rect(pm, W, H, 461, 30, 485, 570, 90);
        float confs[1] = { 0.94f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 1, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int bi = (r1.regions[0].y0 > 200) ? 0 : 1;
        KP_CHECK(region_owns_px(&r1, bi, 28, 432));
        KP_CHECK(!region_owns_px(&r1, 1 - bi, 28, 432));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                pm_m[(size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 1, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 22C: Atomic CC non-shearing for local detached stroke straddling max_gap + connected sword
     *      straddling conn_max_gap strictly beyond BOTH panels' conn_max_gap (Light & Dark)
     *      + distant detached folio negative control! */
    for (int dark = 0; dark < 2; dark++) {
        const int W = 500, H = 720; /* min(W,H)=500 -> max_gap=32, conn_max_gap=96 */
        size_t np = (size_t)W * (size_t)H;
        uint8_t bg_c = dark ? 8u : 255u;
        uint8_t fill_c = dark ? 50u : 225u;
        uint8_t ink_c = dark ? 235u : 15u;
        kp_canvas_t c = kp_canvas_new(W, H, bg_c);
        kp_canvas_draw_panel(&c, 40, 30, 460, 260, 4, fill_c, ink_c);
        kp_canvas_draw_panel(&c, 40, 510, 460, 690, 4, fill_c, ink_c);
        /* 1) Local detached 16x4 stroke straddling max_gap=32 (y=290..294 -> dy=30..34 below y1=260) */
        kp_canvas_fill_rect(&c, 120, 290, 136, 294, ink_c);
        /* 2) Connected overhanging sword protruding from y=250..384 (dy=124 > conn_max_gap=96 from BOTH panels!) */
        kp_canvas_fill_rect(&c, 320, 250, 328, 384, ink_c);
        /* 3) Negative control: genuinely distant detached 16x4 folio strictly beyond max_gap (dy=44..48) */
        kp_canvas_fill_rect(&c, 220, 304, 236, 308, ink_c);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 30, 460, 260, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 510, 460, 690, 240);
        float confs[2] = { 0.94f, 0.94f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int top_i = (r1.regions[0].y0 < 100) ? 0 : 1;
        /* Entire straddling detached stroke owned atomically (0 sheared pixels!) */
        for (int y = 290; y < 294; y++)
            for (int x = 120; x < 136; x++)
                KP_CHECK(region_owns_px(&r1, top_i, x, y));
        /* Entire connected sword tip owned atomically (0 sheared tip pixels!) */
        for (int y = 260; y < 384; y++)
            for (int x = 320; x < 328; x++)
                KP_CHECK(region_owns_px(&r1, top_i, x, y));
        /* Distant folio negative control remains unowned! */
        KP_CHECK(!region_owns_px(&r1, 0, 228, 306));
        KP_CHECK(!region_owns_px(&r1, 1, 228, 306));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 22D: Inset-occluded host border + narrow 16/24px hatched corridor matrix (Light & Dark,
     *      sealed & open bottom, exact D1, zero erasure) */
    for (int dark = 0; dark < 2; dark++) {
        for (int corr = 16; corr <= 24; corr += 8) {
            for (int open_bot = 0; open_bot < 2; open_bot++) {
                const int W = 601, H = 720;
                size_t np = (size_t)W * (size_t)H;
                uint8_t bg_c = dark ? 8u : 255u;
                uint8_t f0 = dark ? 45u : 235u;
                uint8_t f1 = dark ? 55u : 220u;
                uint8_t f2 = dark ? 40u : 240u;
                uint8_t brd = dark ? 235u : 14u;
                uint8_t hatch = dark ? 210u : 35u;
                int ins_x1 = 320 - corr;
                kp_canvas_t c = kp_canvas_new(W, H, bg_c);
                kp_canvas_draw_panel(&c, 40, 40, 320, 420, 4, f0, brd);
                for (int hx = ins_x1 + 2; hx < 315; hx += 6) kp_canvas_fill_rect(&c, hx, 44, hx + 2, 416, hatch);
                kp_canvas_draw_panel(&c, 20, 434, 581, 680, 4, f2, brd);
                /* 4-wall inset occluding 35% of Top's bottom border AND 30% of Bottom's top border! */
                kp_canvas_draw_panel(&c, 120, 300, ins_x1, 520, 4, f1, brd);
                if (open_bot) kp_canvas_fill_rect(&c, ins_x1, 415, 316, 421, f0);
                uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
                KP_CHECK(pm != NULL);
                fill_mask_rect(pm + 0 * np, W, H, 40, 40, 320, 384, 240);
                fill_mask_rect(pm + 1 * np, W, H, 120, 300, ins_x1, 520, 240);
                fill_mask_rect(pm + 2 * np, W, H, 20, 434, 581, 680, 240);
                fill_mask_rect(pm + 2 * np, W, H, 120, 340, ins_x1, 434, 210);
                fill_mask_rect(pm + 2 * np, W, H, ins_x1, 392, 320, 434, 150);
                float confs[3] = { 0.93f, 0.91f, 0.94f };
                kp_region_list_t r1, r2;
                memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
                KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 1, &r1), 0);
                KP_CHECK_EQ(r1.count, 3);
                int top_i = -1, bot_i = -1;
                for (int k = 0; k < 3; k++) {
                    if (r1.regions[k].y0 < 100) top_i = k;
                    else if (r1.regions[k].y1 > 600) bot_i = k;
                }
                KP_CHECK(top_i >= 0 && bot_i >= 0);
                for (int hx = ins_x1 + 2; hx < 315; hx += 6) {
                    KP_CHECK(region_owns_px(&r1, top_i, hx, 370));
                    KP_CHECK(!region_owns_px(&r1, bot_i, hx, 370));
                    KP_CHECK(region_owns_px(&r1, top_i, hx, 406));
                    KP_CHECK(!region_owns_px(&r1, bot_i, hx, 406));
                }
                KP_CHECK(region_owns_px(&r1, bot_i, 450, 436));
                kp_canvas_t cm = kp_canvas_mirror_x(&c);
                uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
                KP_CHECK(pm_m != NULL);
                for (int k = 0; k < 3; k++)
                    for (int y = 0; y < H; y++)
                        for (int x = 0; x < W; x++)
                            pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
                KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 0, &r2), 0);
                assert_d1_region_lists_exact(&r1, &r2, W, H);
                kp_region_list_free(&r1); kp_region_list_free(&r2);
                free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
            }
        }
    }

    /* 22E: Zero-gutter 3-panel corner T-junction bulge (sw=4,6,8) + hatched TrueMidTBar
     *      + slanted border meeting abutting wider bottom panel with hatched left wall (D1!) */
    for (int sw = 4; sw <= 8; sw += 2) {
        const int W = 601, H = 600;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 581, 260, sw, 235, 14);
        kp_canvas_draw_panel(&c, 20, 260 - sw, 290, 560, sw, 235, 14);
        kp_canvas_draw_panel(&c, 290 - sw, 260 - sw, 581, 560, sw, 235, 14);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 581, 260 - sw, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 260 - sw, 290, 560, 240);
        /* 50px corner bulge on Bottom-Left along Top's bottom border */
        fill_mask_rect(pm + 1 * np, W, H, 290, 260 - sw, 340, 260 + 2, 220);
        fill_mask_rect(pm + 2 * np, W, H, 290, 260, 581, 560, 240);
        float confs[3] = { 0.94f, 0.93f, 0.93f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int bl_i = -1;
        for (int k = 0; k < 3; k++) if (r1.regions[k].y0 > 200 && r1.regions[k].x0 < 100) bl_i = k;
        KP_CHECK(bl_i >= 0);
        KP_CHECK(r1.regions[bl_i].x1 <= 294);
        KP_CHECK(!region_owns_px(&r1, bl_i, 318, 258));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    /* Hatched TrueMidTBar (Light & Dark): sparse 1-2px interior hatching behind closed wall */
    for (int dark = 0; dark < 2; dark++) {
        const int W = 521, H = 560;
        size_t np = (size_t)W * (size_t)H;
        uint8_t bg_c = dark ? 8u : 255u, fill_v = dark ? 55u : 230u, brd_v = dark ? 235u : 14u;
        kp_canvas_t c = kp_canvas_new(W, H, bg_c);
        kp_canvas_draw_panel(&c, 30, 30, 250, 520, 6, fill_v, brd_v);
        /* Vertical interior hatching behind Panel 0's right border (x=236..243, pitch 4) */
        for (int hy = 40; hy < 510; hy += 4) kp_canvas_fill_rect(&c, 232, hy, 244, hy + 1, brd_v);
        kp_canvas_draw_panel(&c, 264, 264, 491, 520, 6, fill_v, brd_v);
        kp_canvas_fill_rect(&c, 250, 264, 264, 270, brd_v);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 30, 250, 520, 240);
        fill_mask_rect(pm + 0 * np, W, H, 250, 260, 286, 274, 200);
        fill_mask_rect(pm + 1 * np, W, H, 264, 276, 491, 520, 240);
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1;
        KP_CHECK(rl.regions[left_i].x1 <= 256);
        KP_CHECK(!region_owns_px(&rl, left_i, 274, 267));
        KP_CHECK(region_owns_px(&rl, 1 - left_i, 274, 267));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    /* Slanted bottom border abutting wider lower panel with hatched left wall (zero diagonal stick!) */
    {
        const int W = 601, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Upper panel [90..560, 40..360] with sparse hatching behind left wall x=90..94 */
        kp_canvas_draw_panel(&c, 90, 40, 560, 360, 4, 235, 14);
        for (int hy = 50; hy < 350; hy += 5) kp_canvas_fill_rect(&c, 94, hy, 108, hy + 1, 20);
        /* Wider lower panel [20..560, 372..680] with slanted left top edge climbing to (20, 325) */
        kp_canvas_draw_panel(&c, 20, 372, 560, 680, 4, 225, 14);
        for (int x = 20; x < 84; x++) {
            int sy = 325 + ((x - 20) * 47) / 64;
            kp_canvas_fill_rect(&c, x, sy, x + 1, 376, 225);
            kp_canvas_fill_rect(&c, x, sy, x + 1, sy + 4, 14);
        }
        kp_canvas_fill_rect(&c, 20, 325, 24, 376, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 90, 40, 560, 360, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 372, 560, 680, 240);
        for (int x = 20; x < 84; x++) {
            int sy = 325 + ((x - 20) * 47) / 64;
            fill_mask_rect(pm + 1 * np, W, H, x, sy + 6, x + 1, 372, 230);
        }
        float confs[2] = { 0.94f, 0.93f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int top_i = (r1.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        KP_CHECK(r1.regions[top_i].x0 >= 84);
        KP_CHECK(!region_owns_px(&r1, top_i, 22, 336));
        KP_CHECK(region_owns_px(&r1, bot_i, 22, 336));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 22F: REAL physically-touching dense 1D pitch=6 hatching, 2px & 1px 45deg hatching,
     *      and 1px +/-45deg cross-hatching around cross-seam SFX (NO white wipe!) */
    for (int mode = 0; mode < 4; mode++) {
        const int W = 641, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 24, 24, 310, 616, 6, 240, 14);
        kp_canvas_draw_panel(&c, 326, 24, 617, 616, 6, 240, 14);
        if (mode == 0) {
            /* Dense 1D horizontal pitch=6 hatching extending outside tb (th=190 -> >30 crossings!) */
            for (int y = 200; y < 440; y += 6) {
                kp_canvas_fill_rect(&c, 36, y, 304, y + 2, 30);
                kp_canvas_fill_rect(&c, 332, y, 605, y + 2, 30);
            }
        } else if (mode == 1) {
            /* Dense 2px 45-deg diagonal pitch=8 hatching extending outside tb */
            for (int y = 200; y < 440; y++) {
                for (int x = 36; x < 605; x++) {
                    if (x >= 304 && x < 332) continue;
                    if (((x + y) % 8) < 2) c.px[(size_t)y * (size_t)W + (size_t)x] = 30u;
                }
            }
        } else if (mode == 2) {
            /* 1px 45-deg diagonal pitch=6 hatching (crosses tb rim ONLY via 8-connected diagonals!) */
            for (int y = 180; y < 460; y++) {
                for (int x = 36; x < 605; x++) {
                    if (x >= 304 && x < 332) continue;
                    if (((x + y) % 6) == 0) c.px[(size_t)y * (size_t)W + (size_t)x] = 25u;
                }
            }
        } else {
            /* 1px +/-45-deg cross-hatching pitch=8 */
            for (int y = 180; y < 460; y++) {
                for (int x = 36; x < 605; x++) {
                    if (x >= 304 && x < 332) continue;
                    if (((x + y) % 8) == 0 || (((x - y) % 8 + 8) % 8) == 0)
                        c.px[(size_t)y * (size_t)W + (size_t)x] = 25u;
                }
            }
        }
        /* Bold cross-seam SFX physically intersecting BOTH 6px vertical panel borders & hatching! */
        kp_canvas_fill_rect(&c, 294, 300, 428, 326, 12);
        kp_canvas_fill_rect(&c, 344, 300, 370, 364, 12);
        int tb[4] = { 286, (mode == 0) ? 225 : ((mode >= 2) ? 240 : 260),
                      444, (mode == 0) ? 415 : ((mode >= 2) ? 390 : 378) };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 24, 24, 310, 616, 240);
        fill_mask_rect(pm + 1 * np, W, H, 326, 24, 617, 616, 240);
        float confs[2] = { 0.93f, 0.94f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int li = (r1.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
        /* Cross-seam SFX glyph stays atomically owned by Right without shearing at x=310! */
        KP_CHECK(region_owns_px(&r1, ri, 298, 313));
        KP_CHECK(region_owns_px(&r1, ri, 400, 313));
        KP_CHECK(!region_owns_px(&r1, li, 298, 313));
        /* Surrounding Left hatching remains owned by Left! */
        if (mode == 0) KP_CHECK(region_owns_px(&r1, li, 180, 312));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        int tb_m[4] = { W - tb[2], tb[1], W - tb[0], tb[3] };
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, tb_m, 1, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
}

/* T23: Permanent synthetic regression suite for:
 *  - 23A: Slanted bottom-right panel border corner with rival blurry skirt across white gutter + T-bar
 *  - 23B: 1-2px narrow gutter vs concentric double-line border (overprediction & underprediction)
 *  - 23C: 3-wall framed inset with underpredicted corner under host cavity completion (2.5D Z-order)
 *  - 23D: Borderless shaded full-bleed panel adjacent to framed panel (Light & Dark, 0/4/12px gutter)
 *  - 23E: Dark-page full-range LUT toe guard (preserves dark shaded fills vs stretches lifted dark scans)
 *  - 23F: 0-ULP bit-exact parity of ROI-cropped Lanczos-3 mask resampler (`kp_resample_mask_roi_u8`) */
static void test_t23_slanted_corner_double_border_3wall_bleed_dark_lut_and_roi_resample(void) {
    /* 23A: Slanted bottom-right drawn border corner with rival blurry pm=135 skirt across white gutter
     *      + rival horizontal T-bar touching Panel 0's right border (must keep corner AND never steal T-bar!) */
    {
        const int W = 541, H = 600;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Panel 0: left x=60, right x=300, top y=40, slanted bottom from (60,300) down to (300,340), 5px border */
        kp_canvas_fill_rect(&c, 60, 40, 300, 300, 235);
        for (int x = 60; x < 300; x++) {
            int yb = 300 + ((x - 60) * 40) / 240;
            kp_canvas_fill_rect(&c, x, 295, x + 1, yb, 235);
            kp_canvas_fill_rect(&c, x, yb - 5, x + 1, yb + 1, 12);
        }
        kp_canvas_fill_rect(&c, 60, 40, 300, 45, 12);
        kp_canvas_fill_rect(&c, 60, 40, 65, 301, 12);
        kp_canvas_fill_rect(&c, 295, 40, 301, 341, 12);
        /* Panel 1 below-right [30..510, 354..560] with horizontal top bar at y=318..324 touching
         * Panel 0's right wall and Panel 1's interior on the right [318..510, 324..358], leaving a
         * clean white gutter at [301..318, 324..354] & [60..318, 341..354] around Panel 0's corner! */
        kp_canvas_draw_panel(&c, 30, 354, 510, 560, 5, 225, 12);
        kp_canvas_fill_rect(&c, 318, 324, 510, 360, 225);
        kp_canvas_fill_rect(&c, 301, 318, 510, 324, 12);
        kp_canvas_fill_rect(&c, 505, 318, 510, 360, 12);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        /* Panel 0 neural mask fades 18px early above its slanted bottom-right corner! */
        fill_mask_rect(pm + 0 * np, W, H, 60, 40, 300, 296, 240);
        /* Panel 1 neural mask bleeds upward across the white gutter onto Panel 0's slanted bottom border (pm=132)! */
        fill_mask_rect(pm + 1 * np, W, H, 30, 354, 510, 560, 240);
        fill_mask_rect(pm + 1 * np, W, H, 220, 326, 318, 335, 60);
        fill_mask_rect(pm + 1 * np, W, H, 220, 335, 318, 354, 136);
        fill_mask_rect(pm + 1 * np, W, H, 318, 318, 510, 354, 240);
        float confs[2] = { 0.93f, 0.94f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int p0 = (r1.regions[0].y0 < 100) ? 0 : 1, p1 = 1 - p0;
        /* Panel 0 retains its full slanted bottom-right border corner (no stolen hook on Panel 1!) */
        KP_CHECK(region_owns_px(&r1, p0, 290, 336));
        KP_CHECK(region_owns_px(&r1, p0, 297, 338));
        KP_CHECK(!region_owns_px(&r1, p1, 290, 336));
        /* Panel 0 does NOT steal Panel 1's horizontal bar past Panel 0's snapped right wall x=300! */
        KP_CHECK(!region_owns_px(&r1, p0, 315, 321));
        KP_CHECK(region_owns_px(&r1, p1, 315, 321));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* 23A2: Two panels sharing a 6px slanted diagonal border (0px gutter):
         * Panel 0's cavity is underpredicted; Panel 1's interior cavity is 100% clean (pm=240 inside cavity,
         * pm=0 on the shared slanted ink border). Symmetric clean-cavity wavefront collision must split
         * the shared border near its midpoint rather than letting Panel 0 march across all 6px into Panel 1! */
        const int W = 481, H = 540;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 40, 441, 500, 4, 230, 12);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        for (int x = 44; x < 437; x++) {
            int ys = 230 + ((x - 44) * 80) / 393; /* slanted shared 6px border [ys..ys+6) */
            kp_canvas_fill_rect(&c, x, ys, x + 1, ys + 6, 12);
            /* Panel 0 mask fades 24px above the slanted border (triggers cavity boost!) */
            for (int y = 44; y < ys - 24; y++) pm[0 * np + (size_t)y * (size_t)W + (size_t)x] = 240u;
            /* Panel 1 interior cavity is 100% clean (pm=240 strictly below the 6px border, pm=0 on border!) */
            for (int y = ys + 6; y < 496; y++) pm[1 * np + (size_t)y * (size_t)W + (size_t)x] = 240u;
        }
        float confs[2] = { 0.93f, 0.94f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int p0 = (r1.regions[0].y0 < 100) ? 0 : 1, p1 = 1 - p0;
        /* At x=240 (ys=270): top half of shared border (y=270) belongs to Panel 0;
         * bottom half right against Panel 1's interior (y=275) must NOT be stolen by Panel 0! */
        int ys_mid = 230 + ((240 - 44) * 80) / 393;
        KP_CHECK(region_owns_px(&r1, p0, 240, ys_mid));
        KP_CHECK(!region_owns_px(&r1, p0, 240, ys_mid + 5));
        KP_CHECK(region_owns_px(&r1, p1, 240, ys_mid + 5));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 23B: 1-2px narrow gutter with overprediction + concentric double-line border next to 2px gutter */
    for (int dark = 0; dark < 2; dark++) {
        for (int gap = 1; gap <= 2; gap++) {
            const int W = 521, H = 560;
            size_t np = (size_t)W * (size_t)H;
            uint8_t bg = dark ? 8u : 255u, fl = dark ? 35u : 235u, br = dark ? 235u : 14u;
            int lx1 = 240, rx0 = lx1 + gap;
            kp_canvas_t c = kp_canvas_new(W, H, bg);
            kp_canvas_draw_panel(&c, 24, 30, lx1, 520, 4, fl, br);
            kp_canvas_draw_panel(&c, rx0, 30, 497, 520, 4, fl, br);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 24, 30, lx1 + 5, 520, 240); /* Left overpredicts 5px */
            fill_mask_rect(pm + 1 * np, W, H, rx0 + 4, 30, 497, 520, 240); /* Right underpredicts 4px */
            float confs[2] = { 0.93f, 0.93f };
            kp_region_list_t r1, r2;
            memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
            KP_CHECK(region_owns_px(&r1, li, lx1 - 2, 280));
            KP_CHECK(!region_owns_px(&r1, li, rx0 + 1, 280));
            KP_CHECK(region_owns_px(&r1, ri, rx0 + 1, 280));
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm_m != NULL);
            for (int k = 0; k < 2; k++)
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++)
                        pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, dark ? 0 : 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }
    }
    {
        /* Concentric double-line border (outer 24..240, inner 30..234) next to 1px gutter + Right 241..497 */
        const int W = 521, H = 560;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 24, 30, 240, 520, 3, 255, 14);
        kp_canvas_draw_panel(&c, 30, 36, 234, 514, 3, 235, 14);
        kp_canvas_draw_panel(&c, 241, 30, 497, 520, 4, 235, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 30, 36, 234, 514, 240);
        fill_mask_rect(pm + 1 * np, W, H, 241, 30, 497, 520, 240);
        float confs[2] = { 0.93f, 0.93f };
        kp_region_list_t rl;
        memset(&rl, 0, sizeof(rl));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int li = (rl.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
        KP_CHECK(region_owns_px(&rl, li, 238, 280));
        KP_CHECK(region_owns_px(&rl, li, 239, 280));
        KP_CHECK(!region_owns_px(&rl, ri, 238, 280));
        KP_CHECK(!region_owns_px(&rl, ri, 239, 280));
        KP_CHECK(region_owns_px(&rl, ri, 242, 280));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    /* 23B2: 3-panel manga layout (top wide panel across 8px H-gutter + BL/BR across 2..4px V-gutter,
     *       Light & Dark, stride-8 soft masks) AND 2-panel BL+3/BR-6 narrow-gutter border preservation! */
    for (int dark = 0; dark < 2; dark++) {
        const int W = 521, H = 560;
        int mw = (W + 7) / 8, mh = (H + 7) / 8;
        size_t mp = (size_t)mw * (size_t)mh;
        uint8_t bg = dark ? 8u : 255u, fl = dark ? 38u : 235u, br = dark ? 235u : 14u;
        int top_y1 = 240, bot_y0 = 248, lx1 = 256, rx0 = 260;
        kp_canvas_t c = kp_canvas_new(W, H, bg);
        /* dark==0: wide top panel spanning above BL & BR;
         * dark==1: narrow header bar [236..240] separated by 8px H-gutter ending at rx0+4! */
        int top_x1 = (dark == 0) ? 497 : (rx0 + 4);
        kp_canvas_draw_panel(&c, 24, 24, top_x1, (dark == 0) ? top_y1 : 226, 4, fl, br);
        if (dark == 1) kp_canvas_fill_rect(&c, 24, 236, rx0 + 4, 240, br);
        kp_canvas_draw_panel(&c, 24, bot_y0, lx1, 536, 4, fl, br);
        kp_canvas_draw_panel(&c, rx0, bot_y0, 497, 536, 4, fl, br);
        uint8_t *pm = (uint8_t *)calloc(3u * mp, 1u);
        KP_CHECK(pm != NULL);
        fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 24, 24, top_x1, (dark == 0) ? top_y1 : 226, 0.65, 245);
        fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 24, bot_y0, lx1 + 3, 536, 0.65, 245);
        fill_soft_rect_s8(pm + 2 * mp, mw, mh, W, H, rx0 + 8, bot_y0, 497, 536, 0.65, 245);
        float confs[3] = { 0.94f, 0.93f, 0.93f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, mw, mh, dark ? 0 : 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int bl = -1, br_i = -1;
        for (int k = 0; k < 3; k++) {
            if (r1.regions[k].y0 >= bot_y0 - 15) {
                if (r1.regions[k].x0 < 100) bl = k;
                else br_i = k;
            }
        }
        KP_CHECK(bl >= 0 && br_i >= 0);
        for (int y = bot_y0 + 10; y < 526; y += 8) {
            for (int x = rx0; x < rx0 + 4; x++) {
                KP_CHECK(!region_owns_px(&r1, bl, x, y));
                KP_CHECK(region_owns_px(&r1, br_i, x, y));
            }
        }
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * mp, 1u);
        KP_CHECK(pm_m != NULL);
        mirror_masks_x(pm, pm_m, 3, mw, mh);
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, mw, mh, dark ? 0 : 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 23C: 3-wall framed inset with underpredicted corner under host cavity completion (2.5D Z-order) */
    {
        const int W = 561, H = 600;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 541, 580, 4, 240, 14);
        kp_canvas_fill_rect(&c, 180, 180, 380, 400, 210);
        kp_canvas_fill_rect(&c, 180, 180, 380, 184, 14);
        kp_canvas_fill_rect(&c, 180, 180, 184, 400, 14);
        kp_canvas_fill_rect(&c, 376, 180, 380, 400, 14);
        kp_canvas_fill_rect(&c, 344, 192, 370, 224, 18);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 541, 580, 240);
        fill_mask_rect(pm + 0 * np, W, H, 24, 24, 70, 70, 0);
        fill_mask_rect(pm + 1 * np, W, H, 180, 180, 380, 400, 240);
        fill_mask_rect(pm + 1 * np, W, H, 340, 180, 380, 230, 0);
        float confs[2] = { 0.94f, 0.90f };
        kp_region_list_t r1, r2;
        memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int hi = (r1.regions[0].x0 < 50) ? 0 : 1, ii = 1 - hi;
        KP_CHECK(!region_owns_px(&r1, hi, 355, 208));
        KP_CHECK(region_owns_px(&r1, ii, 355, 208));
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 23D: Borderless full-bleed panel adjacent to framed panel (Light & Dark, 0/4/12px gutters,
     *      realistic stride-8 Lanczos soft masks + exact outer-face border preservation + D1!) */
    {
        const int gaps[3] = { 0, 4, 12 };
        for (int dark = 0; dark < 2; dark++) {
            for (int gi = 0; gi < 3; gi++) {
                int gap = gaps[gi];
                const int W = 521, H = 560;
                int mw = (W + 7) / 8, mh = (H + 7) / 8;
                size_t mp = (size_t)mw * (size_t)mh;
                uint8_t bg = dark ? 8u : 255u, fl_b = dark ? 95u : 155u, fl_f = dark ? 42u : 235u, br = dark ? 235u : 14u;
                kp_canvas_t c = kp_canvas_new(W, H, bg);
                kp_canvas_fill_rect(&c, 0, 0, 240, H, fl_b);
                kp_canvas_fill_rect(&c, 160, 120, 232, 420, dark ? 180u : 45u);
                kp_canvas_draw_panel(&c, 240 + gap, 30, 501, 530, 4, fl_f, br);
                uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
                KP_CHECK(pm != NULL);
                fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 0, 0, 240 + gap + 12, H, 0.75, 245);
                fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 240 + gap - 4, 30, 501, 530, 0.75, 245);
                float confs[2] = { 0.93f, 0.94f };
                kp_region_list_t r1, r2;
                memset(&r1, 0, sizeof(r1)); memset(&r2, 0, sizeof(r2));
                KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, mw, mh, dark ? 0 : 255, 1, &r1), 0);
                KP_CHECK_EQ(r1.count, 2);
                int li = (r1.regions[0].x0 < 50) ? 0 : 1, ri = 1 - li;
                KP_CHECK(region_owns_px(&r1, li, 200, 280));
                KP_CHECK(!region_owns_px(&r1, ri, 220, 280));
                /* Framed panel keeps 100% of its 4px left border (incl. outer face x = 240+gap!) */
                for (int y = 40; y < 520; y += 8) {
                    for (int x = 240 + gap; x < 240 + gap + 4; x++) {
                        KP_CHECK(!region_owns_px(&r1, li, x, y));
                        KP_CHECK(region_owns_px(&r1, ri, x, y));
                    }
                }
                kp_canvas_t cm = kp_canvas_mirror_x(&c);
                uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
                KP_CHECK(pm_m != NULL);
                mirror_masks_x(pm, pm_m, 2, mw, mh);
                KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, mw, mh, dark ? 0 : 255, 0, &r2), 0);
                assert_d1_region_lists_exact(&r1, &r2, W, H);
                kp_region_list_free(&r1); kp_region_list_free(&r2);
                free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
            }
        }
    }

    /* 23E: Dark-page full-range LUT toe guard (clean dark page keeps fills > 35; lifted dark scan still stretches!) */
    {
        const int W = 320, H = 320;
        kp_canvas_t c = kp_canvas_new(W, H, 10u);
        kp_canvas_draw_panel(&c, 20, 20, 300, 300, 4, 48u, 236u);
        kp_photometry_t ph;
        KP_CHECK_EQ(kp_analyze_photometry_u8(c.px, W, H, &ph), 0);
        KP_CHECK_EQ(ph.substrate_kind, KP_SUBSTRATE_DARK);
        KP_CHECK_EQ(ph.needs_lut, 0);
        kp_canvas_free(&c);

        /* Negative control: genuinely lifted dark scan (bg=65, ink=185) MUST still trigger LUT stretch! */
        kp_canvas_t c2 = kp_canvas_new(W, H, 65u);
        kp_canvas_draw_panel(&c2, 20, 20, 300, 300, 4, 85u, 185u);
        KP_CHECK_EQ(kp_analyze_photometry_u8(c2.px, W, H, &ph), 0);
        KP_CHECK_EQ(ph.substrate_kind, KP_SUBSTRATE_DARK);
        KP_CHECK_EQ(ph.needs_lut, 1);
        kp_canvas_free(&c2);
    }

    /* 23F: 0-ULP bit-exact parity of ROI-cropped Lanczos-3 mask resampler (`kp_resample_mask_roi_u8`) */
    {
        const int pairs[3][4] = {
            { 160, 240, 1001, 1600 },
            { 240, 160, 501, 333 },
            { 120, 160, 120, 160 }
        };
        for (int pi = 0; pi < 3; pi++) {
            int sw = pairs[pi][0], sh = pairs[pi][1], dw = pairs[pi][2], dh = pairs[pi][3];
            size_t sn = (size_t)sw * (size_t)sh, dn = (size_t)dw * (size_t)dh;
            uint8_t *src = (uint8_t *)calloc(sn, 1u);
            uint8_t *ref = (uint8_t *)calloc(dn, 1u);
            uint8_t *got = (uint8_t *)calloc(dn, 1u);
            KP_CHECK(src && ref && got);
            /* Sparse off-center gradient blob inside src */
            for (int y = sh / 4; y < (sh * 3) / 5; y++)
                for (int x = sw / 5; x < (sw * 7) / 10; x++)
                    src[(size_t)y * (size_t)sw + (size_t)x] = (uint8_t)(40 + ((x * 7 + y * 11) % 210));
            KP_CHECK_EQ(resize_u8_separable(src, sw, sw, sh, ref, dw, dw, dh, 1), 0);
            kp_resample_plan_t plan;
            KP_CHECK_EQ(kp_resample_plan_init(&plan, sw, sh, dw, dh, 1), 0);
            int dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0;
            uint8_t *roi = NULL;
            size_t rcap = 0u;
            KP_CHECK_EQ(kp_resample_mask_roi_u8(&plan, src, &dx0, &dy0, &dx1, &dy1, &roi, &rcap, NULL), 1);
            int rw = dx1 - dx0, rh = dy1 - dy0;
            for (int y = 0; y < rh; y++)
                memcpy(got + (size_t)(dy0 + y) * (size_t)dw + (size_t)dx0, roi + (size_t)y * (size_t)rw, (size_t)rw);
            KP_CHECK_EQ(memcmp(ref, got, dn), 0);
            /* Empty mask returns 0 cleanly */
            memset(src, 0, sn);
            KP_CHECK_EQ(kp_resample_mask_roi_u8(&plan, src, &dx0, &dy0, &dx1, &dy1, &roi, &rcap, NULL), 0);
            free(roi);
            kp_resample_plan_free(&plan);
            free(src); free(ref); free(got);
        }
    }

    /* 23G: Meijster L2^2 EDT (`kp_seg_edt2_u8`) boundary safety, exact values & D1 mirror symmetry */
    {
        uint8_t dummy = 1u;
        int32_t dout = 0;
        KP_CHECK_EQ(kp_seg_edt2_u8(&dummy, 0, 10, &dout), -1);
        KP_CHECK_EQ(kp_seg_edt2_u8(&dummy, 40000, 1, &dout), -1);
        /* 1x32768 single-column max valid height: exact 32767^2 without signed 32-bit overflow! */
        const int H1 = 32768;
        uint8_t *col = (uint8_t *)malloc((size_t)H1);
        int32_t *dcol = (int32_t *)malloc((size_t)H1 * sizeof(int32_t));
        KP_CHECK(col && dcol);
        memset(col, 1, (size_t)H1);
        col[0] = 0u;
        KP_CHECK_EQ(kp_seg_edt2_u8(col, 1, H1, dcol), 0);
        KP_CHECK_EQ(dcol[0], 0);
        KP_CHECK_EQ(dcol[1], 1);
        KP_CHECK_EQ(dcol[H1 - 1], 32767 * 32767);
        /* All-nonzero 1x32768 column stays strictly non-negative <= INT32_MAX */
        col[0] = 1u;
        KP_CHECK_EQ(kp_seg_edt2_u8(col, 1, H1, dcol), 0);
        KP_CHECK(dcol[0] > 0 && dcol[H1 - 1] > 0);
        free(col); free(dcol);
        /* 2D exactness & exact D1 mirror symmetry */
        const int W2 = 41, H2 = 33;
        uint8_t *m2 = (uint8_t *)malloc((size_t)W2 * (size_t)H2);
        uint8_t *m2m = (uint8_t *)malloc((size_t)W2 * (size_t)H2);
        int32_t *d2 = (int32_t *)malloc((size_t)W2 * (size_t)H2 * sizeof(int32_t));
        int32_t *d2m = (int32_t *)malloc((size_t)W2 * (size_t)H2 * sizeof(int32_t));
        KP_CHECK(m2 && m2m && d2 && d2m);
        memset(m2, 1, (size_t)W2 * (size_t)H2);
        m2[7 * W2 + 11] = 0u; m2[25 * W2 + 31] = 0u;
        for (int y = 0; y < H2; y++)
            for (int x = 0; x < W2; x++)
                m2m[y * W2 + (W2 - 1 - x)] = m2[y * W2 + x];
        KP_CHECK_EQ(kp_seg_edt2_u8(m2, W2, H2, d2), 0);
        KP_CHECK_EQ(kp_seg_edt2_u8(m2m, W2, H2, d2m), 0);
        for (int y = 0; y < H2; y++)
            for (int x = 0; x < W2; x++)
                KP_CHECK_EQ(d2[y * W2 + x], d2m[y * W2 + (W2 - 1 - x)]);
        KP_CHECK_EQ(d2[10 * W2 + 15], 3 * 3 + 4 * 4);
        free(m2); free(m2m); free(d2); free(d2m);
    }

    /* 23H: Staggered 3-panel T-junctions (Vert & Horiz), 3 borderless-vs-framed topologies
     *      (TB-bleed ac==bc==0, horizon corner ac==1<bc==2, 0px dark-sky single-sided back-face),
     *      16px interior architectural line + 1px narrow gutter, and deep-interior halftone seam
     *      facing page margin — all with realistic stride-8 soft masks + exact D1 invariance! */
    {
        const int W = 512, H = 560;
        int mw = (W + 7) / 8, mh = (H + 7) / 8;
        size_t mp = (size_t)mw * (size_t)mh;
        float confs3[3] = { 0.94f, 0.93f, 0.93f };
        float confs2[2] = { 0.93f, 0.94f };

        /* 23H1: Staggered 3-panel Vertical & Horizontal T-junctions (Light & Dark, exact D1) */
        for (int dark = 0; dark < 2; dark++) {
            uint8_t bg = dark ? 8u : 255u, fl = dark ? 40u : 238u, br = dark ? 235u : 16u;
            /* Vertical T-junction: Tall-Right (260..488, 24..536), TL flush (24..260, 24..240), BL (24..256, 248..536) */
            kp_canvas_t c = kp_canvas_new(W, H, bg);
            kp_canvas_draw_panel(&c, 260, 24, 488, 536, 4, fl, br);
            kp_canvas_draw_panel(&c, 24, 24, 260, 240, 4, fl, br);
            kp_canvas_draw_panel(&c, 24, 248, 256, 536, 4, fl, br);
            uint8_t *pm = (uint8_t *)calloc(3u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 268, 24, 488, 536, 0.8, 245);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 24, 24, 260, 240, 0.8, 245);
            fill_soft_rect_s8(pm + 2 * mp, mw, mh, W, H, 24, 248, 264, 536, 0.8, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs3, 3, NULL, NULL, 0, NULL, 0, mw, mh, dark ? 0 : 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 3);
            int bl = -1, tr = -1;
            for (int k = 0; k < 3; k++) {
                if (r1.regions[k].x1 > 400) tr = k;
                else if (r1.regions[k].y0 > 200) bl = k;
            }
            KP_CHECK(bl >= 0 && tr >= 0);
            for (int y = 268; y < 516; y += 12) {
                for (int x = 260; x < 264; x++) {
                    KP_CHECK(!region_owns_px(&r1, bl, x, y));
                    KP_CHECK(region_owns_px(&r1, tr, x, y));
                }
            }
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(3u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 3, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs3, 3, NULL, NULL, 0, NULL, 0, mw, mh, dark ? 0 : 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23H2: Borderless vs framed (a) TB-bleed framed (ac==bc==0), (b) horizon touching corner (ac=1<bc=2),
         *       (c) dark borderless sky flush 0px against 4-wall framed (single-sided back-face recovery) */
        for (int sub = 0; sub < 3; sub++) {
            uint8_t bg = 255u, fl_f = 238u, br = 16u;
            kp_canvas_t c = kp_canvas_new(W, H, bg);
            if (sub == 0) {
                kp_canvas_fill_rect(&c, 0, 0, 248, H, 165u);
                kp_canvas_fill_rect(&c, 260, 0, 492, H, fl_f);
                kp_canvas_fill_rect(&c, 260, 0, 264, H, br);
                kp_canvas_fill_rect(&c, 488, 0, 492, H, br);
            } else if (sub == 1) {
                kp_canvas_fill_rect(&c, 0, 0, 252, H, 165u);
                kp_canvas_fill_rect(&c, 0, 22, 260, 38, 55u);
                kp_canvas_draw_panel(&c, 260, 24, 488, 536, 4, fl_f, br);
            } else {
                kp_canvas_fill_rect(&c, 0, 0, 260, H, 80u);
                kp_canvas_draw_panel(&c, 260, 24, 488, 536, 4, fl_f, br);
            }
            kp_canvas_fill_rect(&c, 80, 220, 170, 340, 45u);
            kp_canvas_fill_rect(&c, 330, 220, 420, 340, 45u);
            uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 0, 0, 272, H, 0.8, 245);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 256, (sub == 0) ? 0 : 24, 488, (sub == 0) ? H : 536, 0.8, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 50) ? 0 : 1, ri = 1 - li;
            for (int y = 60; y < 500; y += 16) {
                for (int x = 260; x < 264; x++) {
                    KP_CHECK(!region_owns_px(&r1, li, x, y));
                    KP_CHECK(region_owns_px(&r1, ri, x, y));
                }
            }
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23H3: 16px interior architectural line + 1px narrow gutter + overprediction (exact D1) */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255u);
            kp_canvas_draw_panel(&c, 24, 24, 252, 536, 4, 238u, 16u);
            kp_canvas_draw_panel(&c, 253, 24, 488, 536, 4, 238u, 16u);
            kp_canvas_fill_rect(&c, 229, 28, 232, 532, 16u);
            kp_canvas_fill_rect(&c, 90, 220, 170, 340, 55u);
            kp_canvas_fill_rect(&c, 330, 220, 410, 340, 55u);
            uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 24, 24, 256, 536, 0.8, 245);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 253, 24, 488, 536, 0.8, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
            for (int y = 60; y < 500; y += 16) {
                for (int x = 248; x < 252; x++) {
                    KP_CHECK(region_owns_px(&r1, li, x, y));
                    KP_CHECK(!region_owns_px(&r1, ri, x, y));
                }
            }
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23H4: Deep-interior dark seam (-40px) next to 45-deg halftone sleeve facing outer border + page margin */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255u);
            kp_canvas_draw_panel(&c, 24, 24, 488, 240, 4, 238u, 16u);
            kp_canvas_draw_panel(&c, 24, 256, 488, 536, 4, 242u, 16u);
            /* Deep vertical coat seam at x=444..447 + light 45-deg halftone dots in [448..484] */
            kp_canvas_fill_rect(&c, 444, 260, 447, 532, 18u);
            for (int y = 260; y < 532; y++)
                for (int x = 448; x < 484; x++)
                    if (((x + y) % 6) == 0 && ((x - y) % 6 + 6) % 6 == 0)
                        c.px[(size_t)y * (size_t)W + (size_t)x] = 35u;
            uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 24, 24, 488, 240, 0.7, 245);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 24, 256, 485, 536, 0.7, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int bi = (r1.regions[0].y0 > 200) ? 0 : 1;
            /* Entire halftone sleeve [448..484] + outer right border [484..487] stays 100% masked (0 holes!) */
            int holes = 0;
            for (int y = 270; y < 520; y++)
                for (int x = 448; x < 488; x++)
                    if (!region_owns_px(&r1, bi, x, y)) holes++;
            KP_CHECK_EQ(holes, 0);
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23I1: 1-over-2 symmetric borderless sky above TWO framed panels (order-independent recovery!) */
        {
            const int W4 = 400, H4 = 400;
            int mw4 = (W4 + 7) / 8, mh4 = (H4 + 7) / 8;
            size_t mp4 = (size_t)mw4 * (size_t)mh4;
            kp_canvas_t c = kp_canvas_new(W4, H4, 255u);
            kp_canvas_fill_rect(&c, 0, 0, W4, 160, 100u);
            kp_canvas_draw_panel(&c, 10, 160, 196, 370, 4, 245u, 10u);
            kp_canvas_draw_panel(&c, 204, 160, 390, 370, 4, 245u, 10u);
            uint8_t *pm = (uint8_t *)calloc(3u * mp4, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp4, mw4, mh4, W4, H4, 0, 0, W4, 174, 0.7, 245);
            fill_soft_rect_s8(pm + 1 * mp4, mw4, mh4, W4, H4, 10, 158, 196, 370, 0.7, 245);
            fill_soft_rect_s8(pm + 2 * mp4, mw4, mh4, W4, H4, 204, 158, 390, 370, 0.7, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W4, H4, pm, confs3, 3, NULL, NULL, 0, NULL, 0, mw4, mh4, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 3);
            int bl = -1, br_i = -1;
            for (int k = 0; k < 3; k++) {
                if (r1.regions[k].y0 >= 140) {
                    if (r1.regions[k].x0 < 100) bl = k;
                    else br_i = k;
                }
            }
            KP_CHECK(bl >= 0 && br_i >= 0);
            /* BOTH symmetric bottom panels recover their full top border at y=160! */
            KP_CHECK(region_owns_px(&r1, bl, 100, 161));
            KP_CHECK(region_owns_px(&r1, br_i, 300, 161));
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(3u * mp4, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 3, mw4, mh4);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W4, H4, pm_m, confs3, 3, NULL, NULL, 0, NULL, 0, mw4, mh4, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W4, H4);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23I2: Pitch-dark 0px-flush sky (sky=30 light & 225 dark) vs 4-wall framed: 0 border & 0 sky stolen! */
        for (int dark = 0; dark < 2; dark++) {
            uint8_t bg = dark ? 10u : 255u, sky = dark ? 225u : 30u, fl_f = dark ? 40u : 238u, br = dark ? 235u : 16u;
            kp_canvas_t c = kp_canvas_new(W, H, bg);
            kp_canvas_fill_rect(&c, 0, 0, 260, H, sky);
            kp_canvas_fill_rect(&c, 70, 230, 170, 330, dark ? 110u : 145u);
            kp_canvas_draw_panel(&c, 260, 24, 488, 536, 4, fl_f, br);
            kp_canvas_fill_rect(&c, 320, 230, 420, 330, dark ? 185u : 55u);
            uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 0, 0, 272, H, 0.8, 245);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 256, 24, 488, 536, 0.8, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, dark ? 0 : 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 50) ? 0 : 1, ri = 1 - li;
            KP_CHECK(region_owns_px(&r1, ri, 260, 280));
            KP_CHECK(region_owns_px(&r1, ri, 263, 280));
            KP_CHECK(!region_owns_px(&r1, li, 260, 280));
            KP_CHECK(region_owns_px(&r1, li, 257, 280));
            KP_CHECK(!region_owns_px(&r1, ri, 257, 280));
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, dark ? 0 : 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23I3: 1-wall full-bleed panel next to 3-wall open-left panel across 4px gutter (no false steal!) */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255u);
            kp_canvas_fill_rect(&c, 0, 0, 252, H, 236u);
            kp_canvas_fill_rect(&c, 248, 0, 252, H, 16u);
            kp_canvas_fill_rect(&c, 70, 220, 170, 340, 55u);
            kp_canvas_fill_rect(&c, 256, 24, 488, 536, 220u);
            kp_canvas_fill_rect(&c, 256, 24, 488, 28, 16u);
            kp_canvas_fill_rect(&c, 256, 532, 488, 536, 16u);
            kp_canvas_fill_rect(&c, 484, 24, 488, 536, 16u);
            kp_canvas_fill_rect(&c, 330, 220, 420, 340, 55u);
            uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 0, 0, 258, H, 0.85, 240);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 250, 24, 488, 536, 0.85, 240);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 50) ? 0 : 1, ri = 1 - li;
            KP_CHECK(region_owns_px(&r1, li, 249, 280));
            KP_CHECK(region_owns_px(&r1, li, 251, 280));
            KP_CHECK(!region_owns_px(&r1, ri, 249, 280));
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23I4: 8px gutter + Left +20px overprediction vs Right -10px underprediction w/ shaded interior */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255u);
            kp_canvas_draw_panel(&c, 24, 24, 240, 536, 4, 238u, 16u);
            kp_canvas_fill_rect(&c, 90, 220, 170, 340, 55u);
            kp_canvas_draw_panel(&c, 248, 24, 488, 536, 4, 238u, 16u);
            kp_canvas_fill_rect(&c, 256, 32, 480, 528, 120u);
            uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 24, 24, 260, 536, 0.85, 240);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 258, 24, 488, 536, 0.85, 240);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
            KP_CHECK(!region_owns_px(&r1, li, 249, 280));
            KP_CHECK(region_owns_px(&r1, ri, 249, 280));
            KP_CHECK(region_owns_px(&r1, li, 238, 280));
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23I5: 0px-flush shaded borderless vs 2-wall TB-bleed framed (bulge +24px, 100% border kept!) */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255u);
            kp_canvas_fill_rect(&c, 0, 0, 240, H, 155u);
            kp_canvas_fill_rect(&c, 60, 210, 180, 350, 55u);
            kp_canvas_fill_rect(&c, 240, 0, 492, H, 238u);
            kp_canvas_fill_rect(&c, 240, 0, 244, H, 16u);
            kp_canvas_fill_rect(&c, 488, 0, 492, H, 16u);
            kp_canvas_fill_rect(&c, 320, 210, 430, 350, 55u);
            uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 0, 0, 264, H, 0.8, 245);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 236, 0, 492, H, 0.8, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 50) ? 0 : 1, ri = 1 - li;
            for (int y = 40; y < H - 40; y += 20) {
                for (int x = 240; x < 244; x++) {
                    KP_CHECK(!region_owns_px(&r1, li, x, y));
                    KP_CHECK(region_owns_px(&r1, ri, x, y));
                }
            }
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23I6: Host panel w/ AA right wall + straddling distant foreground inset (must NOT drop host wall!) */
        {
            const int W6 = 541, H6 = 600;
            int mw6 = (W6 + 7) / 8, mh6 = (H6 + 7) / 8;
            size_t mp6 = (size_t)mw6 * (size_t)mh6;
            kp_canvas_t c = kp_canvas_new(W6, H6, 255u);
            /* Host panel [40..300, 40..320] with 1px AA right face (g=115 at x=299) */
            kp_canvas_draw_panel(&c, 40, 40, 299, 320, 4, 238u, 14u);
            kp_canvas_fill_rect(&c, 299, 40, 300, 320, 115u);
            /* Bottom-right panel [20..520, 350..570] with diagonal bar touching host right wall at y=300..305 */
            kp_canvas_draw_panel(&c, 20, 350, 520, 570, 4, 232u, 14u);
            kp_canvas_fill_rect(&c, 300, 300, 520, 306, 14u);
            kp_canvas_fill_rect(&c, 330, 306, 520, 354, 232u);
            /* Straddling 4-wall inset [150..275, 250..410] (>140px from host right wall x=299!) */
            kp_canvas_draw_panel(&c, 150, 250, 275, 410, 4, 215u, 14u);
            uint8_t *pm = (uint8_t *)calloc(3u * mp6, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp6, mw6, mh6, W6, H6, 40, 40, 294, 316, 0.7, 245);
            fill_soft_rect_s8(pm + 1 * mp6, mw6, mh6, W6, H6, 150, 250, 275, 410, 0.65, 245);
            fill_soft_rect_s8(pm + 2 * mp6, mw6, mh6, W6, H6, 20, 350, 520, 570, 0.7, 245);
            fill_soft_rect_s8(pm + 2 * mp6, mw6, mh6, W6, H6, 320, 300, 520, 354, 0.7, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W6, H6, pm, confs3, 3, NULL, NULL, 0, NULL, 0, mw6, mh6, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 3);
            int host_i = -1, bot_i = -1;
            for (int k = 0; k < 3; k++) {
                if (r1.regions[k].y0 < 100) host_i = k;
                else if (r1.regions[k].y1 > 500) bot_i = k;
            }
            KP_CHECK(host_i >= 0 && bot_i >= 0);
            /* Host right wall stays snapped at x<=301 — never leaks out along x=306..318! */
            KP_CHECK(!region_owns_px(&r1, host_i, 310, 303));
            KP_CHECK(region_owns_px(&r1, bot_i, 310, 303));
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(3u * mp6, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 3, mw6, mh6);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W6, H6, pm_m, confs3, 3, NULL, NULL, 0, NULL, 0, mw6, mh6, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W6, H6);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23I7: Pass 2b border floor nz_box invariant on underpredicted framed panel under dark sky */
        {
            const int W7 = 400, H7 = 400;
            size_t np7 = (size_t)W7 * (size_t)H7;
            kp_canvas_t c = kp_canvas_new(W7, H7, 255u);
            kp_canvas_fill_rect(&c, 0, 0, W7, 160, 100u);
            kp_canvas_draw_panel(&c, 40, 160, 360, 370, 4, 245u, 10u);
            uint8_t *pm = (uint8_t *)calloc(2u * np7, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np7, W7, H7, 0, 0, W7, 174, 240u);
            fill_mask_rect(pm + 1 * np7, W7, H7, 40, 164, 360, 370, 240u);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W7, H7, pm, confs2, 2, NULL, NULL, 0, NULL, 0, W7, H7, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int bi = (r1.regions[0].y0 > 100) ? 0 : 1;
            KP_CHECK(region_owns_px(&r1, bi, 200, 163));
            KP_CHECK(!region_owns_px(&r1, 1 - bi, 200, 163));
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * np7, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, W7, H7);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W7, H7, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, W7, H7, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W7, H7);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23I8: Tilted panel facing a partially-angled neighbor's vertical border across an empty
         *       white gutter (dirichlet closed-border lock MUST NOT lock neighbor's border without
         *       own inward interior backing behind the stroke!) */
        {
            const int W8 = 541, H8 = 480;
            size_t np8 = (size_t)W8 * (size_t)H8;
            kp_canvas_t c = kp_canvas_new(W8, H8, 255u);
            /* Left panel [40..252, 190..450] with slightly tilted right border (x=242 -> 252) */
            kp_canvas_fill_rect(&c, 40, 190, 240, 450, 238u);
            kp_canvas_fill_rect(&c, 40, 190, 44, 450, 14u);
            kp_canvas_fill_rect(&c, 40, 190, 244, 194, 14u);
            kp_canvas_fill_rect(&c, 40, 446, 254, 450, 14u);
            for (int y = 190; y < 450; y++) {
                int rx = 242 + ((y - 190) * 10) / 260;
                kp_canvas_fill_rect(&c, 238, y, rx, y + 1, 238u);
                kp_canvas_fill_rect(&c, rx, y, rx + 4, y + 1, 14u);
            }
            /* Right panel [262..500, 20..460]: upper-left slanted (y=20..180: x=330 -> 262) so
             * Right has no full-height vertical left wall, vertical lower-left at x=262..265! */
            kp_canvas_fill_rect(&c, 266, 180, 496, 456, 235u);
            kp_canvas_fill_rect(&c, 262, 180, 266, 460, 14u);
            kp_canvas_fill_rect(&c, 496, 20, 500, 460, 14u);
            kp_canvas_fill_rect(&c, 262, 456, 500, 460, 14u);
            kp_canvas_fill_rect(&c, 330, 20, 500, 24, 14u);
            for (int y = 20; y < 180; y++) {
                int lx = 330 - ((y - 20) * 68) / 160;
                kp_canvas_fill_rect(&c, lx + 4, y, 496, y + 1, 235u);
                kp_canvas_fill_rect(&c, lx, y, lx + 4, y + 1, 14u);
            }
            uint8_t *pm = (uint8_t *)calloc(2u * np8, 1u);
            KP_CHECK(pm != NULL);
            /* Left mask inside its tilted interior; Right mask starts 3px inside vertical wall (x=269) */
            fill_mask_rect(pm + 0 * np8, W8, H8, 40, 190, 252, 450, 240u);
            fill_mask_rect(pm + 1 * np8, W8, H8, 269, 180, 500, 460, 240u);
            for (int y = 20; y < 180; y++) {
                int lx = 330 - ((y - 20) * 68) / 160;
                fill_mask_rect(pm + 1 * np8, W8, H8, lx + 6, y, 500, y + 1, 240u);
            }
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W8, H8, pm, confs2, 2, NULL, NULL, 0, NULL, 0, W8, H8, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 100) ? 0 : 1, ri = 1 - li;
            /* Left MUST NOT steal Right's vertical left border at x=262..265 across the white gutter! */
            KP_CHECK(!region_owns_px(&r1, li, 263, 300));
            KP_CHECK(region_owns_px(&r1, ri, 263, 300));
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * np8, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, W8, H8);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W8, H8, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, W8, H8, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W8, H8);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23J1: 0px-flush borderless vs narrow 44px framed reaction strip (+16px stride-8 bulge!) */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255u);
            kp_canvas_fill_rect(&c, 0, 0, 240, H, 155u);
            kp_canvas_fill_rect(&c, 60, 210, 180, 350, 55u);
            kp_canvas_draw_panel(&c, 240, 24, 284, 536, 4, 238u, 16u);
            kp_canvas_fill_rect(&c, 252, 240, 272, 320, 55u);
            kp_canvas_draw_panel(&c, 292, 24, W - 24, 536, 4, 238u, 16u);
            kp_canvas_fill_rect(&c, 340, 210, 440, 350, 55u);
            uint8_t *pm = (uint8_t *)calloc(3u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 0, 0, 260, H, 0.8, 245);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 240, 24, 284, 536, 0.75, 245);
            fill_soft_rect_s8(pm + 2 * mp, mw, mh, W, H, 292, 24, W - 24, 536, 0.8, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs3, 3, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 3);
            int li = -1, mi = -1;
            for (int k = 0; k < 3; k++) {
                if (r1.regions[k].x0 < 50) li = k;
                else if (r1.regions[k].x1 < 290) mi = k;
            }
            KP_CHECK(li >= 0 && mi >= 0);
            for (int y = 60; y < 500; y += 20) {
                for (int x = 240; x < 244; x++) {
                    KP_CHECK(!region_owns_px(&r1, li, x, y));
                    KP_CHECK(region_owns_px(&r1, mi, x, y));
                }
            }
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(3u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 3, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs3, 3, NULL, NULL, 0, NULL, 0, mw, mh, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23J2: 1-cell (+8px) underpredicted 4-wall framed panel flush against dark-sky borderless */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255u);
            kp_canvas_fill_rect(&c, 0, 0, 260, H, 45u);
            kp_canvas_fill_rect(&c, 70, 220, 175, 340, 140u);
            kp_canvas_draw_panel(&c, 260, 24, W - 24, 536, 4, 238u, 16u);
            kp_canvas_fill_rect(&c, 320, 210, 430, 350, 55u);
            uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 0, 0, 274, H, 0.8, 245);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 268, 24, W - 24, 536, 0.8, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 50) ? 0 : 1, ri = 1 - li;
            for (int y = 60; y < 500; y += 20) {
                for (int x = 260; x < 264; x++) {
                    KP_CHECK(!region_owns_px(&r1, li, x, y));
                    KP_CHECK(region_owns_px(&r1, ri, x, y));
                }
                KP_CHECK(!region_owns_px(&r1, ri, 254, y));
            }
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23J3: Sub-cell (+4px) & 1-cell (+8px) underpredicted 2-wall TB-bleed framed vs borderless */
        for (int ru = 4; ru <= 8; ru += 4) {
            kp_canvas_t c = kp_canvas_new(W, H, 255u);
            kp_canvas_fill_rect(&c, 0, 0, 240, H, 155u);
            kp_canvas_fill_rect(&c, 60, 210, 180, 350, 55u);
            kp_canvas_fill_rect(&c, 240, 0, W - 20, H, 238u);
            kp_canvas_fill_rect(&c, 240, 0, 244, H, 16u);
            kp_canvas_fill_rect(&c, W - 24, 0, W - 20, H, 16u);
            kp_canvas_fill_rect(&c, 320, 210, 430, 350, 55u);
            uint8_t *pm = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp, mw, mh, W, H, 0, 0, 258, H, 0.8, 245);
            fill_soft_rect_s8(pm + 1 * mp, mw, mh, W, H, 240 + ru, 0, W - 20, H, 0.8, 245);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 50) ? 0 : 1, ri = 1 - li;
            for (int y = 40; y < H - 40; y += 20) {
                for (int x = 240; x < 244; x++) {
                    KP_CHECK(!region_owns_px(&r1, li, x, y));
                    KP_CHECK(region_owns_px(&r1, ri, x, y));
                }
            }
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw, mh);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W, H);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }

        /* 23J4: 1-wall full-bleed panel across 8px clean gutter from open-left 2-wall TB-bleed panel
         *       (b_bleed_2w MUST NOT falsely steal Left's real drawn border across the gutter!) */
        for (int sh = 0; sh <= 1; sh++) {
            const int W4 = 512, H4 = 560;
            int mw4 = (W4 + 7) / 8, mh4 = (H4 + 7) / 8;
            size_t mp4 = (size_t)mw4 * (size_t)mh4;
            kp_canvas_t c = kp_canvas_new(W4, H4, 255u);
            kp_canvas_fill_rect(&c, 0, 0, 252, H4, sh ? 235u : 155u);
            kp_canvas_fill_rect(&c, 248, 0, 252, H4, 16u);
            kp_canvas_fill_rect(&c, 60, 210, 180, 350, 55u);
            kp_canvas_fill_rect(&c, 260, 0, 492, H4, sh ? 220u : 252u);
            kp_canvas_fill_rect(&c, 488, 0, 492, H4, 16u);
            kp_canvas_fill_rect(&c, 320, 210, 430, 350, 55u);
            uint8_t *pm = (uint8_t *)calloc(2u * mp4, 1u);
            KP_CHECK(pm != NULL);
            fill_soft_rect_s8(pm + 0 * mp4, mw4, mh4, W4, H4, 0, 0, sh ? 260 : 254, H4, 0.85, 240);
            fill_soft_rect_s8(pm + 1 * mp4, mw4, mh4, W4, H4, 258, 0, 492, H4, 0.85, 240);
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W4, H4, pm, confs2, 2, NULL, NULL, 0, NULL, 0, mw4, mh4, 255, 1, &r1), 0);
            KP_CHECK_EQ(r1.count, 2);
            int li = (r1.regions[0].x0 < 50) ? 0 : 1, ri = 1 - li;
            for (int y = 40; y < H4 - 40; y += 20) {
                for (int x = 248; x < 252; x++) {
                    KP_CHECK(region_owns_px(&r1, li, x, y));
                    KP_CHECK(!region_owns_px(&r1, ri, x, y));
                }
            }
            kp_canvas_t cm = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * mp4, 1u);
            KP_CHECK(pm_m != NULL);
            mirror_masks_x(pm, pm_m, 2, mw4, mh4);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W4, H4, pm_m, confs2, 2, NULL, NULL, 0, NULL, 0, mw4, mh4, 255, 0, &r2), 0);
            assert_d1_region_lists_exact(&r1, &r2, W4, H4);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
        }
    }
}

/* T24: Top-2 geodesic k2 isolation (zero phantom affinity for distant panels k3..kK),
 *      kp_region_list_build strict offset/dim validation, mask_w<=0 guard, & Otsu INT_MAX overflow guard */
static void test_t24_top2_geodesic_isolation_and_bounds_hardening(void) {
    /* 24A: 3-panel layout where Panels 0 & 1 share a top-row wide gutter containing an isolated
     *      ink mark (x=232..248, y=120..150) outside Panels 0 & 1's masks; distant bottom Panel 2
     *      has a faint residual probability blip (pm=16) there. With strict Top-2 (k1, k2) geodesic
     *      reachability gating, Panel 2 gets zero geodesic affinity so top Panels 0/1 strictly own
     *      the seam ink (whereas omitting the k2 check lets Panel 2 steal it!). Exact D1 verified. */
    {
        const int W = 480, H = 560;
        const int mw = W / 8, mh = H / 8;
        const size_t mp = (size_t)mw * (size_t)mh;
        kp_canvas_t c = kp_canvas_new(W, H, 255u);
        /* Two framed top panels + wide bottom panel + equidistant top-row SFX text atom (232..248, 110..170).
         * Both top panels have faint tail overlap (pm=15) on the SFX atom and distant bottom Panel 2 has
         * sub-threshold noise overlap (pm=75 < 128). With strict Top-2 (k1, k2) geodesic reachability gating
         * (kp_geo_gate_reach_at), Bottom gets gr=0 so Top wins cleanly; omitting k2 gives Bottom phantom
         * geodesic reachability votes so Bottom steals the top-row SFX! */
        kp_canvas_draw_panel(&c, 24, 24, 212, 256, 4, 185u, 16u);
        kp_canvas_draw_panel(&c, 268, 24, 456, 256, 4, 185u, 16u);
        kp_canvas_draw_panel(&c, 24, 304, 456, 536, 4, 185u, 16u);
        kp_canvas_fill_rect(&c, 232, 110, 248, 170, 20u);
        int tbox[4] = { 232, 110, 248, 170 };
        int tbox_m[4] = { W - 248, 110, W - 232, 170 };

        uint8_t *pm = (uint8_t *)calloc(3u * mp, 1u);
        KP_CHECK(pm != NULL);
        fill_soft_rect_s8(pm + 0u * mp, mw, mh, W, H, 24, 24, 212, 256, 0.85, 240);
        fill_soft_rect_s8(pm + 1u * mp, mw, mh, W, H, 268, 24, 456, 256, 0.85, 240);
        fill_soft_rect_s8(pm + 2u * mp, mw, mh, W, H, 24, 304, 456, 536, 0.85, 240);
        for (int gy = 13; gy <= 22; gy++) {
            for (int gx = 28; gx <= 31; gx++) {
                pm[0u * mp + (size_t)gy * (size_t)mw + (size_t)gx] = 15u;
                pm[1u * mp + (size_t)gy * (size_t)mw + (size_t)gx] = 15u;
                pm[2u * mp + (size_t)gy * (size_t)mw + (size_t)gx] = 75u;
            }
        }
        float confs[3] = {0.93f, 0.93f, 0.93f};

        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, tbox, 1, mw, mh, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int top_owners = 0, bot_owners = 0;
        for (int i = 0; i < r1.count; i++) {
            /* Identify bottom panel by y1 > 400 (cannot be disguised if bottom panel stretches y0 upward!) */
            int is_bot = (r1.regions[i].y1 > 400);
            if (is_bot) KP_CHECK(r1.regions[i].y0 >= 295);
            if (region_owns_px(&r1, i, 240, 140)) {
                if (is_bot) bot_owners++;
                else top_owners++;
            }
        }
        KP_CHECK_EQ(top_owners, 1);
        KP_CHECK_EQ(bot_owners, 0);

        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * mp, 1u);
        KP_CHECK(pm_m != NULL);
        mirror_masks_x(pm, pm_m, 3, mw, mh);
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, tbox_m, 1, mw, mh, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 24B: kp_region_list_build rejects OOB poly_offset/poly_count and OOB mask_offset/mask_dims */
    {
        kp_region_list_t rl = {0};
        double poly[6] = {0, 0, 10, 0, 0, 10};
        uint8_t mask[16];
        memset(mask, 255, sizeof(mask));
        int32_t bad_poly[9] = {0, 0, 10, 10, 2, 3, -1, 0, 0}; /* (2+3)*2 = 10 > poly_xy_len(6) */
        int32_t bad_mask[9] = {0, 0, 4, 4, 0, 0, 8, 4, 4};    /* 8 + 16 = 24 > masks_len(16) */
        int32_t bad_mdim[9] = {0, 0, 4, 4, 0, 0, 0, -4, 4};   /* negative mask_w */
        int32_t ok_reg[9]   = {0, 0, 4, 4, 0, 3, 0, 4, 4};
        KP_CHECK_EQ(kp_region_list_build(&rl, bad_poly, 1, poly, 6, NULL, 0), -1);
        KP_CHECK_EQ(kp_region_list_build(&rl, bad_mask, 1, NULL, 0, mask, 16), -1);
        KP_CHECK_EQ(kp_region_list_build(&rl, bad_mdim, 1, NULL, 0, mask, 16), -1);
        KP_CHECK_EQ(kp_region_list_build(&rl, ok_reg, 1, poly, 6, mask, 16), 0);
        kp_region_list_free(&rl);
    }

    /* 24C: kp_segment_ml_masks_u8 rejects non-positive mask_w / mask_h when n_panels > 0 */
    {
        uint8_t g[64 * 64];
        memset(g, 255, sizeof(g));
        uint8_t pm[16] = {255};
        float cf[1] = {0.9f};
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(g, 64, 64, pm, cf, 1, NULL, NULL, 0, NULL, 0, 0, 8, 255, 1, &rl), -1);
        KP_CHECK_EQ(kp_segment_ml_masks_u8(g, 64, 64, pm, cf, 1, NULL, NULL, 0, NULL, 0, 8, -1, 255, 1, &rl), -1);
        kp_region_list_free(&rl);
    }

    /* 24D: kp_otsu_threshold_hist_c rejects total > INT_MAX / h_sum > INT_MAX cleanly (returns 128) */
    {
        int32_t h_big[256] = {0};
        h_big[10] = 1500000000;
        h_big[240] = 1500000000; /* h_sum = 3e9 > INT_MAX -> safely falls back to 128 without overflow! */
        KP_CHECK_EQ(kp_otsu_threshold_hist_c(h_big, 2500000000LL), 128);
        KP_CHECK_EQ(kp_otsu_threshold_hist_c(h_big, 1000LL), 128);
        /* Negative control: valid histogram with total == 2000 still finds exact midpoint */
        int32_t h_ok[256] = {0};
        h_ok[30] = 1000;
        h_ok[220] = 1000;
        int t = kp_otsu_threshold_hist_c(h_ok, 2000LL);
        KP_CHECK(t >= 30 && t <= 220);
    }

    /* 24E: Stage 5 shared-border hairline whisker reassignment + protruding-gutter negative control + exact D1 */
    {
        const int W = 400, H = 200;
        kp_canvas_t g = kp_canvas_new(W, H, 255);
        /* Two touching panels sharing vertical wall x=140 and continuous 4px bottom border y=176..180 */
        kp_canvas_draw_panel(&g, 20, 20, 140, 180, 4, 170, 15);
        kp_canvas_draw_panel(&g, 138, 20, 380, 180, 4, 170, 15);
        /* Add a protruding sword/line sticking 28px into white gutter at right edge x=380..400, y=90..94
         * (negative control: background on both sides -> MUST NOT be pruned or reassigned!) */
        kp_canvas_fill_rect(&g, 378, 90, 396, 94, 15);

        /* Synthetic ML masks: Panel 0 (right) over-extends a 4px bottom-border whisker 52px under Panel 1! */
        uint8_t *pm = (uint8_t *)calloc(2u * (size_t)W * (size_t)H, 1u);
        KP_CHECK(pm != NULL);
        for (int y = 20; y < 180; y++) {
            for (int x = 140; x < 396; x++) pm[(size_t)y * (size_t)W + (size_t)x] = 240u;
            for (int x = 20; x < 140; x++) {
                if (y >= 176 && x >= 88) pm[(size_t)y * (size_t)W + (size_t)x] = 245u; /* leaked 52px border whisker! */
                else pm[(size_t)W * (size_t)H + (size_t)y * (size_t)W + (size_t)x] = 240u;
            }
        }
        float pcf[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0}, rlm = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(g.px, W, H, pm, pcf, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        /* Right panel (RTL index 0) MUST snap cleanly to x0 >= 134 (whisker at x=88..137 reassigned!)
         * AND preserve its right gutter protrusion x1 >= 394 (negative control!) */
        KP_CHECK(rl.regions[0].x0 >= 134);
        KP_CHECK(rl.regions[0].x1 >= 394);
        /* Left panel (RTL index 1) MUST keep its complete unbroken bottom border y1 >= 178 */
        KP_CHECK(rl.regions[1].y1 >= 178);

        /* Exact D1 horizontal mirror equivariance */
        kp_canvas_t gm = kp_canvas_mirror_x(&g);
        uint8_t *pmm = (uint8_t *)calloc(2u * (size_t)W * (size_t)H, 1u);
        KP_CHECK(pmm != NULL);
        for (int k = 0; k < 2; k++) {
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pmm[(size_t)k * (size_t)W * (size_t)H + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] =
                        pm[(size_t)k * (size_t)W * (size_t)H + (size_t)y * (size_t)W + (size_t)x];
        }
        KP_CHECK_EQ(kp_segment_ml_masks_u8(gm.px, W, H, pmm, pcf, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &rlm), 0);
        KP_CHECK_EQ(rlm.count, 2);
        KP_CHECK_EQ(rlm.regions[0].x1, W - rl.regions[0].x0);
        KP_CHECK_EQ(rlm.regions[0].x0, W - rl.regions[0].x1);
        KP_CHECK_EQ(rlm.regions[1].y1, rl.regions[1].y1);
        free(pm); free(pmm);
        kp_region_list_free(&rl); kp_region_list_free(&rlm);
        kp_canvas_free(&g); kp_canvas_free(&gm);
    }

    /* 24F: Stage 5 Pass 2 negative controls:
     *   (a) Pass-1 blank-blob pruning on a thin touching 320x8 strip panel MUST NOT leave stale obox
     *       that lets Pass 2 erase the strip panel (count must stay 2!);
     *   (b) Pass-1 blank-blob pruning on a whiskered panel MUST NOT mask whisker cleanup;
     *   (c) Touching 10-degree slanted diagonal panels MUST NOT have their acute corners chopped! */
    {
        /* (a) Thin 320x8 touching strip panel + detached blank-paper ML blob pruned by Pass 1 */
        const int W = 400, H = 240;
        kp_canvas_t g = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&g, 40, 40, 360, 190, 4, 170, 15);
        kp_canvas_fill_rect(&g, 40, 190, 360, 198, 20); /* genuine dark 320x8 touching strip panel */
        uint8_t *pm = (uint8_t *)calloc(2u * (size_t)W * (size_t)H, 1u);
        KP_CHECK(pm != NULL);
        for (int y = 40; y < 190; y++)
            for (int x = 40; x < 360; x++) pm[(size_t)y * (size_t)W + (size_t)x] = 240u;
        for (int y = 190; y < 198; y++)
            for (int x = 40; x < 360; x++) pm[(size_t)W * (size_t)H + (size_t)y * (size_t)W + (size_t)x] = 240u;
        for (int y = 0; y < 34; y++)
            for (int x = 40; x < 120; x++) pm[(size_t)W * (size_t)H + (size_t)y * (size_t)W + (size_t)x] = 240u;
        float pcf[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(g.px, W, H, pm, pcf, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        free(pm);
        kp_region_list_free(&rl);
        kp_canvas_free(&g);

        /* (b) Touching whiskered panel + detached blank-paper ML blob pruned by Pass 1 */
        const int W2 = 400, H2 = 200;
        kp_canvas_t g2 = kp_canvas_new(W2, H2, 255);
        kp_canvas_draw_panel(&g2, 120, 20, 240, 180, 4, 170, 15);
        kp_canvas_draw_panel(&g2, 238, 20, 360, 180, 4, 170, 15);
        uint8_t *pm2 = (uint8_t *)calloc(2u * (size_t)W2 * (size_t)H2, 1u);
        KP_CHECK(pm2 != NULL);
        for (int y = 20; y < 180; y++) {
            for (int x = 240; x < 360; x++) pm2[(size_t)y * (size_t)W2 + (size_t)x] = 240u;
            for (int x = 120; x < 240; x++) {
                if (y >= 176 && x >= 188) pm2[(size_t)y * (size_t)W2 + (size_t)x] = 245u;
                else pm2[(size_t)W2 * (size_t)H2 + (size_t)y * (size_t)W2 + (size_t)x] = 240u;
            }
        }
        /* Detached zero-ink blank blob far left on Panel 0 (pruned by Pass 1) */
        for (int y = 40; y < 120; y++)
            for (int x = 10; x < 80; x++) pm2[(size_t)y * (size_t)W2 + (size_t)x] = 240u;
        kp_region_list_t rl2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(g2.px, W2, H2, pm2, pcf, 2, NULL, NULL, 0, NULL, 0, W2, H2, 255, 1, &rl2), 0);
        KP_CHECK_EQ(rl2.count, 2);
        KP_CHECK(rl2.regions[0].x0 >= 234); /* whisker at x=188..237 cleanly removed despite Pass-1 blank blob! */
        free(pm2);
        kp_region_list_free(&rl2);
        kp_canvas_free(&g2);

        /* (c) Touching 10-degree slanted diagonal panels MUST keep acute corners intact (zero corner chop!) */
        const int W3 = 600, H3 = 400;
        kp_canvas_t g3 = kp_canvas_new(W3, H3, 255);
        kp_canvas_draw_panel(&g3, 30, 30, 570, 370, 4, 175, 15);
        uint8_t *pm3 = (uint8_t *)calloc(2u * (size_t)W3 * (size_t)H3, 1u);
        KP_CHECK(pm3 != NULL);
        for (int y = 30; y < 370; y++) {
            for (int x = 30; x < 570; x++) {
                /* Diagonal divider y_div(x) = 368 - 0.18 * (x - 30): bottom-left acute corner at x=30 */
                int y_div = 368 - (int)((x - 30) * 18 / 100);
                if (y >= y_div - 2 && y <= y_div + 2) g3.px[(size_t)y * (size_t)W3 + (size_t)x] = 15u;
                if (y < y_div) pm3[(size_t)y * (size_t)W3 + (size_t)x] = 240u;
                else pm3[(size_t)W3 * (size_t)H3 + (size_t)y * (size_t)W3 + (size_t)x] = 240u;
            }
        }
        kp_region_list_t rl3 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(g3.px, W3, H3, pm3, pcf, 2, NULL, NULL, 0, NULL, 0, W3, H3, 255, 1, &rl3), 0);
        KP_CHECK_EQ(rl3.count, 2);
        /* Bottom diagonal panel's acute left tip MUST reach <= 42 (not chopped to 68+!) */
        int bot_idx = (rl3.regions[0].y1 >= rl3.regions[1].y1 && rl3.regions[0].y0 > rl3.regions[1].y0) ? 0 : 1;
        KP_CHECK(rl3.regions[bot_idx].x0 <= 42);
        free(pm3);
        kp_region_list_free(&rl3);
        kp_canvas_free(&g3);
    }
}

/* Helper: draw synthetic crisp block-letter glyphs along a horizontal line [x0..x0+n*(gw+gap)] */
static void draw_synth_h_phrase(
    kp_canvas_t *c, int x0, int y0, int n_chars, int gw, int gh, int sp, uint8_t ink_c, int with_star_and_i
) {
    int x = x0;
    if (with_star_and_i) {
        /* 4x4 asterisk satellite `*` at top-left */
        kp_canvas_fill_rect(c, x, y0 + 2, x + 4, y0 + 6, ink_c);
        x += 6;
    }
    for (int i = 0; i < n_chars; i++) {
        if (with_star_and_i && i == n_chars / 2) {
            /* 1px-wide skinny letter `I` (must NEVER split phrase!) */
            kp_canvas_fill_rect(c, x, y0, x + 1, y0 + gh, ink_c);
            x += 1 + sp;
            continue;
        }
        /* Hollow C/H-shaped glyph with realistic stroke fill (~50%) */
        kp_canvas_fill_rect(c, x, y0, x + 2, y0 + gh, ink_c);
        kp_canvas_fill_rect(c, x + gw - 2, y0, x + gw, y0 + gh, ink_c);
        kp_canvas_fill_rect(c, x, y0 + gh / 2, x + gw, y0 + gh / 2 + 2, ink_c);
        x += gw + sp;
    }
}

/* Helper: draw a wide touching-letter word CC (cw = 68px, ch = gh) with crisp multi-letter transitions */
static void draw_synth_touching_word(kp_canvas_t *c, int x0, int y0, int gh, uint8_t ink_c) {
    for (int i = 0; i < 8; i++) {
        int gx = x0 + i * 8;
        kp_canvas_fill_rect(c, gx, y0, gx + 2, y0 + gh, ink_c);
        kp_canvas_fill_rect(c, gx + 4, y0, gx + 6, y0 + gh, ink_c);
        /* Bottom baseline touch fusing all 8 letters into ONE 62px-wide CC! */
        kp_canvas_fill_rect(c, gx, y0 + gh - 2, gx + 8, y0 + gh, ink_c);
    }
}

/* =========================================================================
 * T25: Stage 3D Gutter Translator-Note Phrase Atomicity, Geometric Ownership,
 *      Exact-D1 Mirror Equivariance, Multi-DPI Scaling & Negative Controls:
 *   25A: Wide overhanging horizontal gutter note under narrow top-right panel
 *        (multi-panel straddle atomicity) + exact D1!
 *   25B: Centered horizontal note in tight gutter closer vertically to wrong wider
 *        panel above (`gap_up=2 < gap_dn=6`) + exact D1!
 *   25C: Equidistant open bottom-bleed (-> BELOW) vs solid-framed bottom-row panel
 *        trimmed flush at `y1==H` (-> ABOVE)!
 *   25D: Kerned touching-letter wide word + 1px skinny `I` + `*` satellite + 3-line
 *        stacked bottom outer-margin footnote!
 *   25E: Dark-substrate white gutter note + vertical inter-panel gutter note
 *        + 1.5x multi-DPI invariance + exact D1 mirror equivariance!
 *   25F: Adversarial negative controls (interior-panel white caption and distant
 *        outer-margin text beyond `max_note_gap`)!
 *   25G..25I: Interior enclosure, frame occlusion, sky-twig
 *        non-erasure, and diagonal hatching channel rejection!
 *   25J..25M: Stage 3B 1px gray anti-alias halo absorption, all-or-nothing
 *        overhanging `2u` non-bisection, descending comma `,`, equidistant satellite D1,
 *        sparse vertical note D1, 1-CC touching word, same-side Q12 candidate ranking
 *, borderless white-sky panel gap, and 2x DPI bold `I` + `*`!
 *   25N..25P: Half-open `edge_b` exact-D1 off-by-1, `pm >= 160` enclosure
 *        alignment, multi-line short-header `a_cbox`, all-or-nothing mixed-size
 *        `2u`, 2x DPI `16x40` bold `I`, light-gray `v=200` AA halo
 *, 1x1 `.` / `i`-tittle ROI satellites, OOB clean-channel
 *        honesty, and overlapping curved petal rejection!
 *   25Q..25U: Stride-8 unsnapped border self-occlusion, detached outer-margin
 *        footer beyond `max_gap`, 16-deg italic English & split-radical
 *        vertical Japanese kanji, `2u`-skip rogue 1-dot orphan guard,
 *        and `b1 == H - 1` 1px-AA edge footnote + crisp control!
 *   25V..25AA: Flush-left edge potential & prior hierarchy, multi-stage
 *        barrier-cache partial `in_panel` sequence, `off == 2` OOB non-clobber
 *        of `ok_side == 1`, 100% split-radical `is_rad_col` + 13-petal staggered
 *        vine chaining rejection, post-snap `snap_box[k]` unresolved footer
 *        + whole-block `2u` skip non-slicing, clean-band `a2_detach_bi` rescue
 *, pre-field foreign `pm` clear + 3-pass `±3px` JPEG AA halo absorption on
 *        overhanging 3-line bottom footnotes!
 *   25AB..25AF: Per-slice foreign `pm` clear on staggered & slanted panels,
 *        `orient=0` deferral of 3-col vertical notes & Pass-3 `snap_box` refresh,
 *        `a2_detach_bi`/`a2_promote_bi` panel-foreground guards + truncated-stump
 *        block abort & masked-phrase continuation, 2px-gapped vine
 *        & mismatched-height column rejection + thin `4px` / cradling `辶` CJK radicals (kills
 *        M128), `off==2` OOB `off1_ip` preservation + hollow/solid dashed border `rule_cnt`
 *        + dark-bg `78%` edge-strip fill ceiling!
 *   25AG..25AJ: Exact-D1 suffix-max `kp_gn_lines_are_staggered_vine` + close 2-line footnote
 *        density guard, Gestalt proximity `orient=0` deferral for narrow
 *        wrapped horizontal footnotes + Pass-2/3 `pm_cnt` decrement, severed skirt shard pruning,
 *        and full-note owner re-verification, inter-line panel-wing barrier +
 *        `a2_detach_bi` `pm >= 160` soft-skirt immunity, 3-pass halo `in_panel`
 *        shaded-panel guard + satellite `(ga, gb)` tie-breaking + vertical hollow `[||]` / solid
 *        square / barcode / single-art-CC controls!
 * ========================================================================= */
static void test_t25_gutter_translator_notes_atomicity_ownership_and_controls(void) {
    /* 25A: Wide overhanging horizontal gutter note under narrow top-right panel + exact D1 */
    {
        const int W = 801, H = 900;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Top-left wide panel [20..520, 20..420], Top-right narrow sign panel [540..780, 20..420] */
        kp_canvas_draw_panel(&c, 20, 20, 520, 420, 4, 210, 14);
        kp_canvas_draw_panel(&c, 540, 20, 780, 420, 4, 200, 14);
        /* Bottom-right panel [380..780, 444..860] (normal framed panel with bottom margin) */
        kp_canvas_draw_panel(&c, 380, 444, 780, 860, 4, 220, 14);
        /* Wide horizontal gutter note [480..774, 423..438] overhanging top-right panel by 60px left!
         * gap_up = 3px (420..423), gap_dn = 6px (438..444) -> MUST belong 100% atomically to top-right! */
        draw_synth_h_phrase(&c, 480, 423, 24, 9, 14, 3, 14, 1);

        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        /* Realistic blurry stride-8 skirts bleeding partially across the gutter! */
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 524, 428, 235);
        fill_mask_rect(pm + 1 * np, W, H, 536, 20, 780, 428, 240);
        fill_mask_rect(pm + 2 * np, W, H, 380, 434, 780, 860, 235);
        float confs[3] = { 0.94f, 0.95f, 0.93f };

        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int tr_i = -1, tl_i = -1, br_i = -1;
        for (int k = 0; k < 3; k++) {
            if (r1.regions[k].y0 < 100 && r1.regions[k].x1 > 700) tr_i = k;
            else if (r1.regions[k].y0 < 100) tl_i = k;
            else br_i = k;
        }
        KP_CHECK(tr_i >= 0 && tl_i >= 0 && br_i >= 0);
        /* 100% of crisp gutter-note ink (including overhanging left end x=480..540!) owned ONLY by top-right! */
        int note_ink = 0, tr_own = 0, other_own = 0;
        for (int y = 423; y < 438; y++) {
            for (int x = 480; x < 778; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                note_ink++;
                if (region_owns_px(&r1, tr_i, x, y)) tr_own++;
                if (region_owns_px(&r1, tl_i, x, y) || region_owns_px(&r1, br_i, x, y)) other_own++;
            }
        }
        KP_CHECK(note_ink > 300);
        KP_CHECK_EQ(tr_own, note_ink);
        KP_CHECK_EQ(other_own, 0);

        /* Exact D1 horizontal mirror equivariance */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 25B: Centered-below note closer vertically to WRONG wider panel above (`gap_up=2 < gap_dn=6`) + exact D1 */
    {
        const int W = 721, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Wider panel ABOVE [60..660, 20..380] (center = 360) */
        kp_canvas_draw_panel(&c, 60, 20, 660, 380, 4, 215, 14);
        /* Narrower open-bottom-bleed panel BELOW [60..380, 404..840] (center = 220, bleeds open at y=840!) */
        kp_canvas_fill_rect(&c, 60, 404, 380, H, 205);
        kp_canvas_fill_rect(&c, 60, 404, 380, 408, 14);
        kp_canvas_fill_rect(&c, 60, 404, 64, H, 14);
        kp_canvas_fill_rect(&c, 376, 404, 380, H, 14);
        /* Short horizontal note [184..258, 383..397] (center=221 -> 0.3% from BELOW, 23% from ABOVE!)
         * Vertically MUCH closer to ABOVE (`gap_up = 3` vs `gap_dn = 7`)! */
        draw_synth_h_phrase(&c, 184, 383, 6, 9, 14, 3, 14, 1);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 60, 20, 660, 388, 240); /* blurry skirt favors ABOVE! */
        fill_mask_rect(pm + 1 * np, W, H, 60, 402, 380, H, 240);
        float confs[2] = { 0.95f, 0.94f };

        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int top_i = (r1.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int note_ink = 0, bot_own = 0, top_own = 0;
        for (int y = 383; y < 397; y++) {
            for (int x = 184; x < 266; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                note_ink++;
                if (region_owns_px(&r1, bot_i, x, y)) bot_own++;
                if (region_owns_px(&r1, top_i, x, y)) top_own++;
            }
        }
        KP_CHECK(note_ink > 80);
        KP_CHECK_EQ(bot_own, note_ink);
        KP_CHECK_EQ(top_own, 0);

        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 25C: Open bottom-bleed (-> BELOW) vs solid-framed flush bottom (-> ABOVE) */
    for (int framed_bottom = 0; framed_bottom < 2; framed_bottom++) {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Top panel [120..600, 20..380] (center = 360) */
        kp_canvas_draw_panel(&c, 120, 20, 600, 380, 4, 215, 14);
        if (framed_bottom) {
            /* Framed bottom-row panel flush at y1==H (has solid drawn bottom border -> prior stays ABOVE!) */
            kp_canvas_draw_panel(&c, 140, 403, 600, H, 4, 215, 14);
        } else {
            /* True open bottom-bleed panel at y1==H (NO bottom border -> prior collapses to 0 -> BELOW wins!) */
            kp_canvas_fill_rect(&c, 140, 403, 600, H, 215);
            kp_canvas_fill_rect(&c, 140, 403, 600, 407, 14);
            kp_canvas_fill_rect(&c, 140, 403, 144, H, 14);
            kp_canvas_fill_rect(&c, 596, 403, 600, H, 14);
        }
        /* Equidistant note (gap_up=4, gap_dn=4; [278..465] center=371.5 -> +555 center advantage for BELOW,
         * which loses to +656 prior when bottom is framed, and wins cleanly when bottom bleeds open!) */
        draw_synth_h_phrase(&c, 278, 384, 16, 9, 15, 3, 14, 1);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 120, 20, 600, 382, 240);
        fill_mask_rect(pm + 1 * np, W, H, 140, 401, 600, H, 240);
        float confs[2] = { 0.94f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int want_i = framed_bottom ? top_i : bot_i;
        int note_ink = 0, want_own = 0;
        for (int y = 384; y < 399; y++) {
            for (int x = 272; x < 470; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                note_ink++;
                if (region_owns_px(&rl, want_i, x, y)) want_own++;
            }
        }
        KP_CHECK(note_ink > 200);
        KP_CHECK_EQ(want_own, note_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25D: Touching-letter wide word + 1px `I` + `*` satellite + 3-line stacked bottom footnote */
    {
        const int W = 700, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 680, 360, 4, 210, 14);
        kp_canvas_draw_panel(&c, 20, 390, 340, 740, 4, 210, 14);
        kp_canvas_draw_panel(&c, 360, 390, 680, 740, 4, 210, 14);
        /* Inter-panel note with a 64px touching-letter word + 1px `I` + normal letters */
        draw_synth_touching_word(&c, 180, 365, 14, 14);
        draw_synth_h_phrase(&c, 256, 365, 8, 8, 14, 3, 14, 1);
        /* 3-line stacked bottom outer-margin footnote straddling bottom-left & bottom-right seam */
        draw_synth_h_phrase(&c, 60, 746, 30, 8, 10, 3, 14, 1);
        draw_synth_h_phrase(&c, 60, 760, 30, 8, 10, 3, 14, 1);
        draw_synth_h_phrase(&c, 60, 774, 24, 8, 10, 3, 14, 1);

        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 680, 362, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 388, 340, 742, 240);
        fill_mask_rect(pm + 2 * np, W, H, 360, 388, 680, 742, 240);
        float confs[3] = { 0.95f, 0.94f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : ((rl.regions[1].y0 < 100) ? 1 : 2);
        /* Inter-panel touching-word + skinny `I` phrase goes 100% atomically to top panel */
        int mid_ink = 0, mid_top = 0;
        for (int y = 365; y < 379; y++) {
            for (int x = 180; x < 360; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                mid_ink++;
                if (region_owns_px(&rl, top_i, x, y)) mid_top++;
            }
        }
        KP_CHECK(mid_ink > 200);
        KP_CHECK_EQ(mid_top, mid_ink);
        /* All 3 stacked lines of the bottom footnote MUST share ONE single panel owner (0 shredding!) */
        int bot_own[3] = { 0, 0, 0 };
        int bot_ink = 0;
        for (int y = 746; y < 785; y++) {
            for (int x = 60; x < 420; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                bot_ink++;
                for (int k = 0; k < 3; k++) if (region_owns_px(&rl, k, x, y)) bot_own[k]++;
            }
        }
        int n_bot_owners = (bot_own[0] > 0) + (bot_own[1] > 0) + (bot_own[2] > 0);
        KP_CHECK(bot_ink > 400);
        KP_CHECK_EQ(n_bot_owners, 1);
        KP_CHECK_EQ(bot_own[0] + bot_own[1] + bot_own[2], bot_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25E: Dark-substrate white gutter note + vertical inter-panel note + 1.5x DPI + exact D1 */
    for (int dpi_i = 0; dpi_i < 2; dpi_i++) {
        int s = (dpi_i == 0) ? 2 : 3; /* 1.0x (560x640) vs 1.5x (840x960) */
        const int W = 280 * s + 1, H = 320 * s;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 10); /* dark substrate! */
        kp_canvas_draw_panel(&c, 16 * s, 16 * s, 264 * s, 146 * s, 2 * s, 40, 235);
        kp_canvas_draw_panel(&c, 16 * s, 166 * s, 128 * s, 304 * s, 2 * s, 40, 235);
        kp_canvas_draw_panel(&c, 152 * s, 166 * s, 264 * s, 304 * s, 2 * s, 40, 235);
        /* White-on-black horizontal gutter note centered under top panel (gap_up=3*s/2, gap_dn=4*s/2) */
        draw_synth_h_phrase(&c, 80 * s, 149 * s, 14, 4 * s, 7 * s, 2 * s, 240, 0);
        /* White-on-black vertical inter-panel note in vertical gutter [132*s..146*s, 200*s..275*s]
         * closer to RIGHT panel (preceding in RTL!) */
        for (int vi = 0; vi < 10; vi++) {
            int gy = 200 * s + vi * 7 * s;
            kp_canvas_fill_rect(&c, 138 * s, gy, 145 * s, gy + 2 * s, 240);
            kp_canvas_fill_rect(&c, 138 * s, gy + 4 * s, 145 * s, gy + 5 * s, 240);
            kp_canvas_fill_rect(&c, 141 * s, gy, 142 * s, gy + 5 * s, 240);
        }
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 16 * s, 16 * s, 264 * s, 146 * s, 240);
        fill_mask_rect(pm + 1 * np, W, H, 16 * s, 166 * s, 128 * s, 304 * s, 240);
        fill_mask_rect(pm + 2 * np, W, H, 152 * s, 166 * s, 264 * s, 304 * s, 240);
        float confs[3] = { 0.95f, 0.94f, 0.94f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 0, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int top_i = -1, br_i = -1;
        for (int k = 0; k < 3; k++) {
            if (r1.regions[k].y0 < 60 * s) top_i = k;
            else if (r1.regions[k].x1 > 200 * s) br_i = k;
        }
        KP_CHECK(top_i >= 0 && br_i >= 0);
        /* Horizontal dark-substrate note -> top panel */
        int h_ink = 0, h_top = 0;
        for (int y = 149 * s; y < 156 * s; y++)
            for (int x = 80 * s; x < 180 * s; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] > 110u) {
                    h_ink++;
                    if (region_owns_px(&r1, top_i, x, y)) h_top++;
                }
        KP_CHECK(h_ink > 80);
        KP_CHECK_EQ(h_top, h_ink);
        /* Vertical dark-substrate note -> right panel (preceding in RTL!) */
        int v_ink = 0, v_br = 0;
        for (int y = 200 * s; y < 275 * s; y++)
            for (int x = 136 * s; x < 147 * s; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] > 110u) {
                    v_ink++;
                    if (region_owns_px(&r1, br_i, x, y)) v_br++;
                }
        KP_CHECK(v_ink > 60);
        KP_CHECK_EQ(v_br, v_ink);

        /* Exact D1 mirror equivariance on dark substrate (vertical note mirrors to LEFT in LTR!) */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 0, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 25F: Adversarial Negative Controls:
     *   (1) Interior-panel white-background caption near bottom border MUST stay in its own panel;
     *   (2) Distant outer-margin text strictly beyond `max_note_gap` MUST remain background (-1)! */
    {
        const int W = 680, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 30, 640, 360, 4, 250, 14);
        kp_canvas_draw_panel(&c, 40, 390, 640, 720, 4, 250, 14);
        /* (1) Interior white-background caption near top of bottom panel (y=398..412, strictly inside!) */
        draw_synth_h_phrase(&c, 180, 398, 16, 8, 14, 3, 14, 0);
        /* (2) Distant detached outer-margin text at y=795..809 (75px > max_gap=41px below bottom panel!) */
        draw_synth_h_phrase(&c, 200, 795, 14, 8, 14, 3, 14, 0);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 30, 640, 360, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 390, 640, 720, 240);
        float confs[2] = { 0.94f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        /* Interior caption belongs 100% to bottom panel (NOT stolen by top panel!) */
        for (int y = 398; y < 412; y++) {
            for (int x = 180; x < 350; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    KP_CHECK(region_owns_px(&rl, bot_i, x, y));
                    KP_CHECK(!region_owns_px(&rl, top_i, x, y));
                }
            }
        }
        /* Distant outer-margin text (> max_note_gap) stays unowned background! */
        KP_CHECK(rl.regions[bot_i].y1 <= 730);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25G: Interior-enclosed cluster & frame-occluded cluster MUST stay in Top panel
     *      (a) Open-bleed enclosing upper panel + overlapping lower panel ->
     *      (b) Drawn bottom frame wall occluding closer/centered lower panel -> */
    for (int sub = 0; sub < 2; sub++) {
        const int W = 720, H = 700;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        int cy0 = (sub == 0) ? 315 : 319;
        if (sub == 0) {
            /* Borderless open-bleed upper panel [0..720, 0..355] (ink fill=180) */
            kp_canvas_fill_rect(&c, 0, 0, W, 305, 180);
            /* Overlapping borderless-top lower panel [140..500, 340..660]: NO drawn top border so
             * Bot's mask stays at y=330 (above Top's y=332..355 -> NOT occluded by M70!), making
             * M68's enclosure guard the SOLE barrier preventing Bot from stealing [315..327]! */
            kp_canvas_fill_rect(&c, 140, 340, 500, 660, 180);
            kp_canvas_fill_rect(&c, 140, 340, 144, 660, 14);
            kp_canvas_fill_rect(&c, 496, 340, 500, 660, 14);
            kp_canvas_fill_rect(&c, 140, 656, 500, 660, 14);
        } else {
            /* Open-top upper panel [20..700, 20..340] with solid bottom frame wall y=336..340
             * (Top's pm[0] stops at y=288 -> gap=31), while closer/centered lower panel sits at
             * y=358 (gap=27, 18px below Top's frame wall!) -> ONLY M70 line-of-sight blocks theft! */
            kp_canvas_fill_rect(&c, 20, 20, 700, 288, 180);
            kp_canvas_fill_rect(&c, 20, 336, 700, 340, 14);
            kp_canvas_draw_panel(&c, 140, 358, 500, 660, 4, 180, 14);
        }
        /* Interior text-like cluster inside top panel (center ~316, dead-centered over Bot [140..500]!) */
        draw_synth_h_phrase(&c, 290, cy0, 6, 6, 12, 3, 14, 0);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        if (sub == 0) {
            /* Top panel mask extends above & below cluster (y=0..355) while dipping to 80 (< 128)
             * strictly around the cluster; Bot's mask protrudes to y=330 (above Top's y=332..355),
             * so ONLY M68 enclosure guard prevents Bot from stealing the enclosed cluster! */
            fill_mask_rect(pm + 0 * np, W, H, 0, 0, W, 355, 240);
            fill_mask_rect(pm + 0 * np, W, H, 286, 312, 356, 331, 80);
            fill_mask_rect(pm + 1 * np, W, H, 140, 330, 500, 660, 240);
        } else {
            /* Top panel mask ends at y=288 (gap=31 > Bot's gap=27); Top's solid drawn frame wall at
             * y=336..340 is the sole barrier preventing Bot (centered & closer!) from stealing cluster! */
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 288, 240);
            fill_mask_rect(pm + 1 * np, W, H, 140, 358, 500, 660, 240);
        }

        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int int_ink = 0, int_top = 0;
        for (int y = cy0; y < cy0 + 12; y++) {
            for (int x = 290; x < 350; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                int_ink++;
                if (region_owns_px(&rl, top_i, x, y)) int_top++;
                KP_CHECK(!region_owns_px(&rl, bot_i, x, y));
            }
        }
        KP_CHECK(int_ink > 50);
        KP_CHECK_EQ(int_top, int_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25H: Unresolved borderless-sky vertical strokes inside panel top sky MUST NOT be erased
     *      (reproduces real-world sky-twig non-erasure invariant;) */
    {
        const int W = 640, H = 700;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Top borderless sky panel [20..620, 0..340] with bottom & side frame, open white top sky */
        kp_canvas_fill_rect(&c, 20, 120, 620, 340, 230);
        kp_canvas_fill_rect(&c, 20, 336, 620, 340, 14);
        kp_canvas_fill_rect(&c, 20, 0, 24, 340, 14);
        kp_canvas_fill_rect(&c, 616, 0, 620, 340, 14);
        /* Vertical stroke cluster in white top sky (y=8..76, x=496..512): clean channels, but
         * resolve_gutter_note_owner returns -1 because panel 0 encloses its y-range! */
        for (int vi = 0; vi < 6; vi++) {
            int gy = 10 + vi * 11;
            kp_canvas_fill_rect(&c, 498, gy, 510, gy + 2, 14);
            kp_canvas_fill_rect(&c, 498, gy + 5, 510, gy + 7, 14);
            kp_canvas_fill_rect(&c, 503, gy, 505, gy + 7, 14);
        }
        kp_canvas_draw_panel(&c, 20, 366, 620, 680, 4, 225, 14);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 0, 620, 340, 240);
        /* Neural mask dips in bright borderless sky pocket around the twigs */
        fill_mask_rect(pm + 0 * np, W, H, 488, 0, 524, 88, 0);
        fill_mask_rect(pm + 1 * np, W, H, 20, 366, 620, 680, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1;
        int twig_ink = 0, twig_top = 0;
        for (int y = 8; y < 80; y++) {
            for (int x = 496; x < 514; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                twig_ink++;
                if (region_owns_px(&rl, top_i, x, y)) twig_top++;
            }
        }
        KP_CHECK(twig_ink > 100);
        KP_CHECK_EQ(twig_top, twig_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25I: Diagonal pen-hatching tips near panel bottom edge MUST NOT be contracted into a gutter
     *      note or stolen by the lower panel */
    {
        const int W = 720, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Top panel [20..700, 20..340] (center 360) with white lower margin & diagonal hatching */
        kp_canvas_fill_rect(&c, 20, 20, 700, 290, 242);
        kp_canvas_fill_rect(&c, 20, 20, 24, 340, 14);
        kp_canvas_fill_rect(&c, 696, 20, 700, 340, 14);
        kp_canvas_fill_rect(&c, 20, 20, 700, 24, 14);
        /* Continuous vertical pen-hatching directly above tips (y=280..324, 1px every 6px -> ~83%
         * clean on BOTH off=1 and off=2 above y=324, with 1px horizontal offset so tips never fuse!) */
        for (int x = 385; x <= 433; x += 6) {
            kp_canvas_fill_rect(&c, x, 280, x + 1, 324, 18);
        }
        /* 7 disconnected 12px-tall crooked hatching tips at y=324..336, x=387..426 (center 407,
         * ~55% fill so NOT solid bars — clean-channel 88% vs 83% is the SOLE rejection gate) */
        for (int s = 0; s < 7; s++) {
            int gx = 387 + s * 6;
            kp_canvas_fill_rect(&c, gx, 324, gx + 2, 332, 18);
            kp_canvas_fill_rect(&c, gx + 2, 328, gx + 4, 336, 18);
        }
        /* Open-bleeding lower panel [307..507, 340..720] dead-centered (407) directly underneath! */
        kp_canvas_fill_rect(&c, 307, 340, 507, 720, 225);
        kp_canvas_fill_rect(&c, 307, 340, 507, 344, 14);
        kp_canvas_fill_rect(&c, 307, 340, 311, 720, 14);
        kp_canvas_fill_rect(&c, 503, 340, 507, 720, 14);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 321, 240);
        fill_mask_rect(pm + 0 * np, W, H, 20, 321, 383, 337, 240);
        fill_mask_rect(pm + 0 * np, W, H, 434, 321, 700, 337, 240);
        /* Top panel mask dips to 80 (< 128) right across the 7 hatching tips so Bot isn't occluded! */
        fill_mask_rect(pm + 0 * np, W, H, 383, 321, 434, 338, 80);
        fill_mask_rect(pm + 1 * np, W, H, 307, 340, 507, 720, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int hatch_ink = 0, hatch_top = 0;
        for (int y = 324; y < 336; y++) {
            for (int x = 387; x < 428; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                hatch_ink++;
                if (region_owns_px(&rl, top_i, x, y)) hatch_top++;
                KP_CHECK(!region_owns_px(&rl, bot_i, x, y));
            }
        }
        KP_CHECK(hatch_ink > 60);
        KP_CHECK_EQ(hatch_top, hatch_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25J: Stage 3B 1px gray anti-alias halo absorption, all-or-nothing overhanging `2u`
     *      non-bisection, and descending comma `,` punctuation attachment! */
    {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Top panel [60..660, 20..382] with borderless shaded bottom (gap_up=3 < gap_dn=8 -> detached
         * Stage 3B `3u` gray halo sits inside TOP's blurry skirt and closer to TOP, so M71 steals it!) */
        kp_canvas_fill_rect(&c, 60, 20, 660, 382, 215);
        kp_canvas_fill_rect(&c, 60, 20, 660, 24, 14);
        kp_canvas_fill_rect(&c, 60, 20, 64, 382, 14);
        kp_canvas_fill_rect(&c, 656, 20, 660, 382, 14);
        /* Open-bottom-bleed narrower panel BELOW [60..380, 406..H] (center=220, wins 4u note!) */
        kp_canvas_fill_rect(&c, 60, 406, 380, H, 205);
        kp_canvas_fill_rect(&c, 60, 406, 380, 410, 14);
        kp_canvas_fill_rect(&c, 60, 406, 64, H, 14);
        kp_canvas_fill_rect(&c, 376, 406, 380, H, 14);
        /* Centered horizontal note [156..284, 386..398] with descending comma `,` (y=396..402, 5px tall
         * hanging 4px below baseline!) + realistic 1px anti-aliased gray ring (`v=180`) around every glyph! */
        draw_synth_h_phrase(&c, 156, 386, 5, 8, 12, 3, 14, 1);
        /* Comma `,` at x=214..217, y=396..402 (ch=6 >= min_ch, hangs 4px below baseline y=398!) */
        kp_canvas_fill_rect(&c, 214, 396, 217, 400, 14);
        kp_canvas_fill_rect(&c, 213, 400, 216, 402, 14);
        draw_synth_h_phrase(&c, 224, 386, 5, 8, 12, 3, 14, 0);
        /* Stamp 1px gray anti-alias halo (v=180) on 4-neighbors of every crisp note pixel */
        for (int y = 385; y < 404; y++) {
            for (int x = 154; x < 286; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] != 255u) continue;
                int adj = (c.px[(size_t)y * (size_t)W + (size_t)(x - 1)] < 50u)
                       || (c.px[(size_t)y * (size_t)W + (size_t)(x + 1)] < 50u)
                       || (c.px[(size_t)(y - 1) * (size_t)W + (size_t)x] < 50u)
                       || (c.px[(size_t)(y + 1) * (size_t)W + (size_t)x] < 50u);
                if (adj) c.px[(size_t)y * (size_t)W + (size_t)x] = 180u;
            }
        }
        /* Overhanging ML text box protruding 55% out of top panel's open right side [610..700, 180..198]
         * -> Stage 3D MUST NOT split the overhanging half off from the interior half! */
        kp_canvas_fill_rect(&c, 656, 170, 660, 210, 255); /* open right edge of top panel */
        draw_synth_h_phrase(&c, 616, 182, 8, 7, 12, 3, 14, 0);
        int tb[4] = { 612, 178, 704, 198 };

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 60, 20, 660, 390, 240); /* blurry skirt favors ABOVE! */
        fill_mask_rect(pm + 1 * np, W, H, 60, 404, 380, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        /* Every crisp glyph pixel, descending comma `,`, AND 1px gray AA halo pixel MUST go 100% to bot_i! */
        int halo_px = 0, halo_bot = 0, comma_px = 0, comma_bot = 0;
        for (int y = 385; y < 404; y++) {
            for (int x = 154; x < 286; x++) {
                uint8_t v = c.px[(size_t)y * (size_t)W + (size_t)x];
                if (v == 180u) {
                    halo_px++;
                    if (region_owns_px(&rl, bot_i, x, y)) halo_bot++;
                    KP_CHECK(!region_owns_px(&rl, top_i, x, y));
                }
                if (v < 145u && x >= 213 && x < 218 && y >= 396 && y < 403) {
                    comma_px++;
                    if (region_owns_px(&rl, bot_i, x, y)) comma_bot++;
                }
            }
        }
        KP_CHECK(halo_px > 100);
        KP_CHECK_EQ(halo_bot, halo_px);
        KP_CHECK(comma_px >= 10);
        KP_CHECK_EQ(comma_bot, comma_px);
        /* Overhanging `2u` ML text cluster stays 100% unified on top_i (zero partial cannibalization!) */
        int ov_ink = 0, ov_top = 0;
        for (int y = 182; y < 195; y++) {
            for (int x = 616; x < 700; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    ov_ink++;
                    if (region_owns_px(&rl, top_i, x, y)) ov_top++;
                }
            }
        }
        KP_CHECK(ov_ink > 80);
        KP_CHECK_EQ(ov_top, ov_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25K: Exact-D1 equidistant satellite tie-break, exact-D1 sparse vertical AA-trim,
     *      and single 1-CC touching-letter word (`n_cand == 1`)! */
    {
        /* (a) Equidistant satellite `*` between two horizontal lines -> exact D1 mirror equivariance */
        const int W = 701, H = 500;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 340, 420, 4, 210, 14);
        kp_canvas_draw_panel(&c, 361, 20, 681, 420, 4, 210, 14);
        /* Left line [259..333), Right line [368..442), centered satellite [348..353) (exact gap=15 <= max_sg=16 both sides!) */
        draw_synth_h_phrase(&c, 259, 424, 7, 8, 14, 3, 14, 0);
        draw_synth_h_phrase(&c, 368, 424, 7, 8, 14, 3, 14, 0);
        kp_canvas_fill_rect(&c, 348, 428, 353, 433, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 340, 420, 240);
        fill_mask_rect(pm + 1 * np, W, H, 361, 20, 681, 420, 240);
        float confs[2] = { 0.94f, 0.94f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        /* Equidistant satellite MUST attach atomically to one owner (and mirror identically under D1!) */
        int sat_l = region_owns_px(&r1, 0, 350, 430), sat_r = region_owns_px(&r1, 1, 350, 430);
        KP_CHECK_EQ(sat_l + sat_r, 1);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (b) Symmetric sparse vertical gutter note centered at x=300 on W=601 (only center column
         *     x=300 has >=5% crisp ink; outer columns <5%) -> exact D1 mirror equivariance! */
        const int W = 601, H = 640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 0, 20, 280, 620, 210);
        kp_canvas_fill_rect(&c, 276, 20, 280, 620, 14);
        kp_canvas_fill_rect(&c, 321, 20, W, 620, 210);
        kp_canvas_fill_rect(&c, 321, 20, 325, 620, 14);
        for (int i = 0; i < 22; i++) {
            int gy = 80 + i * 21;
            kp_canvas_fill_rect(&c, 300, gy, 301, gy + 7, 14);
            kp_canvas_fill_rect(&c, 297, gy + 3, 304, gy + 4, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 0, 20, 280, 620, 240);
        fill_mask_rect(pm + 1 * np, W, H, 321, 20, W, 620, 240);
        float confs[2] = { 0.94f, 0.94f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (c) Single 1-CC wide touching-letter word (`n_cand == 1`) straddling gutter -> Top panel */
        const int W = 700, H = 700;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 680, 320, 4, 210, 14);
        kp_canvas_draw_panel(&c, 20, 348, 340, 680, 4, 210, 14);
        kp_canvas_draw_panel(&c, 360, 348, 680, 680, 4, 210, 14);
        /* Exactly ONE crisp CC in the entire gutter: 84px touching-letter word (gap_up=4 < gap_dn=10) */
        draw_synth_touching_word(&c, 308, 324, 14, 14);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 680, 320, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 348, 340, 680, 240);
        fill_mask_rect(pm + 2 * np, W, H, 360, 348, 680, 680, 240);
        float confs[3] = { 0.95f, 0.94f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : ((rl.regions[1].y0 < 100) ? 1 : 2);
        int w_ink = 0, w_top = 0;
        for (int y = 324; y < 338; y++) {
            for (int x = 308; x < 395; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    w_ink++;
                    if (region_owns_px(&rl, top_i, x, y)) w_top++;
                }
            }
        }
        KP_CHECK(w_ink > 200);
        KP_CHECK_EQ(w_top, w_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25L: Same-side Q12 candidate ranking (`ov(wrong_wide) > ov(true_narrow)`)
     *      and borderless white-sky panel gap preservation (`skirt_tol`) */
    {
        /* (a) Same-side Q12 ranking: narrow top-right panel [640..780] (ov=127, eff_cov=91%)
         *     beats wide top-left panel [20..620] (ov=160, eff_cov=52%) for overhanging note [460..767]! */
        const int W = 800, H = 900;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 620, 420, 4, 210, 14);
        kp_canvas_draw_panel(&c, 640, 20, 780, 420, 4, 200, 14);
        kp_canvas_draw_panel(&c, 20, 460, 780, 860, 4, 220, 14);
        draw_synth_h_phrase(&c, 460, 423, 26, 9, 14, 3, 14, 1);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 620, 420, 240);
        fill_mask_rect(pm + 1 * np, W, H, 640, 20, 780, 420, 240);
        fill_mask_rect(pm + 2 * np, W, H, 20, 460, 780, 860, 240);
        float confs[3] = { 0.95f, 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int tr_i = -1, tl_i = -1;
        for (int k = 0; k < 3; k++) {
            if (rl.regions[k].y0 < 100 && rl.regions[k].x0 < 100) tl_i = k;
            if (rl.regions[k].y0 < 100 && rl.regions[k].x0 > 400 && rl.regions[k].x1 > 700) tr_i = k;
        }
        KP_CHECK(tr_i >= 0 && tl_i >= 0 && tr_i != tl_i);
        KP_CHECK(rl.regions[tl_i].x1 <= 625);
        int n_ink = 0, n_tr = 0;
        for (int y = 423; y < 438; y++) {
            for (int x = 460; x < 778; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    n_ink++;
                    if (region_owns_px(&rl, tr_i, x, y)) n_tr++;
                }
            }
        }
        KP_CHECK(n_ink > 300);
        KP_CHECK_EQ(n_tr, n_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b) Borderless white-sky top panel (art ends y=346, pure white sky y=346..380) + framed
         *     bottom panel y=404..720 + note y=383..397 (gap_up=3 < gap_dn=7) -> Top panel wins! */
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 60, 20, 660, 346, 195);
        /* Realistic broken interior art silhouettes at y=354..364 (57% of note span, <25% of panel
         * width so not a panel border, 19px above note > skirt_tol=8!) -> */
        kp_canvas_fill_rect(&c, 225, 354, 265, 364, 20);
        kp_canvas_fill_rect(&c, 300, 354, 340, 364, 20);
        kp_canvas_fill_rect(&c, 375, 354, 415, 364, 20);
        kp_canvas_fill_rect(&c, 60, 20, 660, 24, 14);
        kp_canvas_fill_rect(&c, 60, 20, 64, 380, 14);
        kp_canvas_fill_rect(&c, 656, 20, 660, 380, 14);
        kp_canvas_draw_panel(&c, 60, 402, 660, 720, 4, 210, 14);
        draw_synth_h_phrase(&c, 220, 383, 18, 8, 14, 3, 14, 1);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 60, 20, 660, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 60, 402, 660, 720, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1;
        int n_ink = 0, n_top = 0;
        for (int y = 383; y < 397; y++) {
            for (int x = 220; x < 430; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    n_ink++;
                    if (region_owns_px(&rl, top_i, x, y)) n_top++;
                }
            }
        }
        KP_CHECK(n_ink > 200);
        KP_CHECK_EQ(n_top, n_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25M: High-DPI 2x (1600x2000) bold solid capital `I` (10x32, 100% fill) + superscript `*`
     *      (5px above cap height) + dashed 28x5 horizontal border-bar negative control! */
    {
        const int W = 1600, H = 2000;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 60, 40, 1540, 880, 8, 210, 14);
        kp_canvas_draw_panel(&c, 60, 950, 770, 1960, 8, 210, 14);
        kp_canvas_draw_panel(&c, 830, 950, 1540, 1960, 8, 210, 14);
        /* Superscript `*` hanging 5px above cap height (y=886..898), followed by glyphs + bold solid `I`
         * (`10x32` at x=780..790, 100% solid fill!) straddling the bottom split seam! */
        kp_canvas_fill_rect(&c, 640, 886, 652, 898, 14);
        draw_synth_h_phrase(&c, 662, 892, 5, 18, 32, 6, 14, 0);
        kp_canvas_fill_rect(&c, 788, 892, 798, 924, 14); /* 10x32 bold solid `I`! */
        draw_synth_h_phrase(&c, 808, 892, 6, 18, 32, 6, 14, 0);

        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 60, 40, 1540, 880, 240);
        fill_mask_rect(pm + 1 * np, W, H, 60, 950, 770, 1960, 240);
        fill_mask_rect(pm + 2 * np, W, H, 830, 950, 1540, 1960, 240);
        float confs[3] = { 0.95f, 0.94f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int top_i = (rl.regions[0].y0 < 200) ? 0 : ((rl.regions[1].y0 < 200) ? 1 : 2);
        /* Superscript `*`, bold solid `I`, and all glyphs belong 100% atomically to top_i! */
        int hi_ink = 0, hi_top = 0;
        for (int y = 886; y < 925; y++) {
            for (int x = 640; x < 960; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    hi_ink++;
                    if (region_owns_px(&rl, top_i, x, y)) hi_top++;
                }
            }
        }
        KP_CHECK(hi_ink > 1000);
        KP_CHECK_EQ(hi_top, hi_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* Dashed 28x5 horizontal border-bar negative control: MUST NOT contract into a gutter note!
         * Narrow Top [160..540] is centered directly over the dashes (gap_up=10) while wide Bot
         * [20..680] is 1px closer (gap_dn=9): if Stage 3D falsely contracts them, Top's +656 prior
         * + centering steals them from Bot! */
        const int W = 700, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 160, 20, 540, 340, 4, 210, 14);
        kp_canvas_draw_panel(&c, 20, 364, 680, 700, 4, 210, 14);
        /* 4 dashed 28x5 solid bars (each 100% fill, cw=28 > 3*ch=15) at y=350..355 */
        for (int d = 0; d < 4; d++) {
            int dx = 285 + d * 34;
            kp_canvas_fill_rect(&c, dx, 350, dx + 28, 355, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 160, 20, 540, 340, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 364, 680, 700, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        /* Dashed bars sit 9px above Bot (vs 10px below Top); Bot keeps them iff Stage 3D rejects! */
        KP_CHECK(rl.regions[top_i].y1 <= 346);
        KP_CHECK(region_owns_px(&rl, bot_i, 295, 352));
        KP_CHECK(!region_owns_px(&rl, top_i, 295, 352));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25N: Exact-D1 `edge_b = loc_b1 - 1`, multi-line short-header stacked note
     *      exact crisp box, and smooth stride-8 `pm=145` skirt tail alignment */
    {
        /* (a) Vertical gutter note with bar at `x = loc_b1 + near_out(8)` -> 0-ULP exact D1! */
        const int W = 704, H = 704;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 20, 40, 304, 664, 210); /* open-right borderless left panel */
        kp_canvas_fill_rect(&c, 311, 160, 313, 480, 14); /* crisp edge at cb=312 = loc_b1(304) + near_out(8)! */
        kp_canvas_draw_panel(&c, 356, 40, 684, 664, 4, 210, 14);
        /* Vertical gutter note [324..336, 200..440] */
        for (int i = 0; i < 16; i++) {
            int gy = 200 + i * 15;
            kp_canvas_fill_rect(&c, 324, gy, 336, gy + 2, 14);
            kp_canvas_fill_rect(&c, 324, gy + 8, 336, gy + 10, 14);
            kp_canvas_fill_rect(&c, 329, gy, 331, gy + 10, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 40, 304, 664, 240);
        fill_mask_rect(pm + 1 * np, W, H, 356, 40, 684, 664, 240);
        float confs[2] = { 0.94f, 0.94f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (b) Multi-line stacked footnote: short 4-char top line (`gap_up=3`) + wide 38-char bottom
         *     line (`gap_dn=9`) -> Top panel MUST own 100% of BOTH lines (short header never chopped!) */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 20, 680, 380, 4, 210, 14);
        kp_canvas_draw_panel(&c, 40, 422, 680, 800, 4, 210, 14);
        draw_synth_h_phrase(&c, 100, 383, 4, 7, 13, 2, 14, 0);
        draw_synth_h_phrase(&c, 100, 400, 38, 9, 13, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 20, 680, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 422, 680, 800, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1;
        int n_ink = 0, n_top = 0;
        for (int y = 383; y < 414; y++) {
            for (int x = 100; x < 580; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    n_ink++;
                    if (region_owns_px(&rl, top_i, x, y)) n_top++;
                }
            }
        }
        KP_CHECK(n_ink > 1500);
        KP_CHECK_EQ(n_top, n_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c) Smooth stride-8 neural skirt tail (`pm=145` extending 3px past note bottom) -> Bot
         *     panel still wins (no false enclosure abort from `pm in [128..159]`) */
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 60, 20, 660, 380, 215); /* borderless bottom on wide Top panel */
        kp_canvas_fill_rect(&c, 60, 20, 660, 24, 14);
        kp_canvas_fill_rect(&c, 60, 20, 64, 380, 14);
        kp_canvas_fill_rect(&c, 656, 20, 660, 380, 14);
        kp_canvas_fill_rect(&c, 60, 404, 380, H, 205); /* open-bottom narrower Bot panel */
        kp_canvas_fill_rect(&c, 60, 404, 380, 408, 14);
        kp_canvas_fill_rect(&c, 60, 404, 64, H, 14);
        kp_canvas_fill_rect(&c, 376, 404, 380, H, 14);
        draw_synth_h_phrase(&c, 184, 383, 6, 8, 10, 3, 14, 1);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 60, 20, 660, 388, 200);
        fill_mask_rect(pm + 0 * np, W, H, 60, 388, 660, 398, 145); /* smooth tail 5px past nb1_c=393! */
        fill_mask_rect(pm + 1 * np, W, H, 60, 404, 380, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int bot_i = (rl.regions[0].y0 < 100) ? 1 : 0;
        int n_ink = 0, n_bot = 0;
        for (int y = 383; y < 394; y++) {
            for (int x = 184; x < 260; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    n_ink++;
                    if (region_owns_px(&rl, bot_i, x, y)) n_bot++;
                }
            }
        }
        KP_CHECK(n_ink > 100);
        KP_CHECK_EQ(n_bot, n_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25O: True all-or-nothing `2u` guard (frame-crossing + mixed-size `2u`),
     *      2x DPI bold `16x40` `I` + `v=200` light-gray AA halo,
     *      and 3:1 `15x5` dashed solid border rule negative control! */
    {
        /* (a) Frame-crossing `2u` SFX + mixed-size gutter `2u` (32x34 initial + 7 normal letters):
         *     ZERO partial cannibalization of either `2u` supernode! */
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 60, 20, 660, 380, 4, 215, 14);
        kp_canvas_fill_rect(&c, 60, 404, 380, H, 205);
        kp_canvas_fill_rect(&c, 60, 404, 380, 408, 14);
        kp_canvas_fill_rect(&c, 60, 404, 64, H, 14);
        kp_canvas_fill_rect(&c, 376, 404, 380, H, 14);
        /* Mixed-size gutter `2u` text box: large 32x34 hollow `H` at x=150..182, y=366..400 + 7 normal 13px glyphs */
        kp_canvas_fill_rect(&c, 150, 366, 156, 400, 14);
        kp_canvas_fill_rect(&c, 176, 366, 182, 400, 14);
        kp_canvas_fill_rect(&c, 150, 380, 182, 386, 14);
        draw_synth_h_phrase(&c, 188, 385, 7, 9, 13, 3, 14, 0);
        int tb[4] = { 146, 362, 280, 402 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 60, 20, 660, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 60, 404, 380, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int big_top = 0, big_bot = 0, sm_top = 0, sm_bot = 0;
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        for (int y = 366; y < 400; y++) {
            for (int x = 150; x < 182; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                if (region_owns_px(&rl, top_i, x, y)) big_top++;
                if (region_owns_px(&rl, bot_i, x, y)) big_bot++;
            }
        }
        for (int y = 385; y < 398; y++) {
            for (int x = 188; x < 276; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                if (region_owns_px(&rl, top_i, x, y)) sm_top++;
                if (region_owns_px(&rl, bot_i, x, y)) sm_bot++;
            }
        }
        KP_CHECK(big_top + big_bot > 200 && sm_top + sm_bot > 200);
        /* Both big initial AND small glyphs MUST stay on the exact SAME single panel (no split!) */
        KP_CHECK((big_top > 0 && big_bot == 0 && sm_top > 0 && sm_bot == 0)
              || (big_bot > 0 && big_top == 0 && sm_bot > 0 && sm_top == 0));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b) 2x DPI (1600x1800) bold `16x40` solid capital `I` (aspect 2.5:1, cw=16 >= solid_min_dim,
         *) + `v=200u` light-gray 1px AA halo under blurry borderless Top skirt */
        const int W = 1600, H = 1800;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 120, 40, 1480, 756, 215); /* borderless bottom on wide Top panel */
        kp_canvas_fill_rect(&c, 120, 40, 1480, 48, 14);
        kp_canvas_fill_rect(&c, 120, 40, 128, 756, 14);
        kp_canvas_fill_rect(&c, 1472, 40, 1480, 756, 14);
        kp_canvas_fill_rect(&c, 120, 818, 820, H, 205); /* open-bottom narrower Bot panel */
        kp_canvas_fill_rect(&c, 120, 818, 820, 826, 14);
        kp_canvas_fill_rect(&c, 120, 818, 128, H, 14);
        kp_canvas_fill_rect(&c, 812, 818, 820, H, 14);
        draw_synth_h_phrase(&c, 340, 764, 4, 20, 40, 6, 14, 0);
        kp_canvas_fill_rect(&c, 452, 764, 468, 804, 14); /* 16x40 bold solid `I` (100% fill!) */
        draw_synth_h_phrase(&c, 476, 764, 4, 20, 40, 6, 14, 0);
        /* Stamp 1px light-gray AA halo (v=200u > 190u, < 220u!) on 4-neighbors of note */
        for (int y = 762; y < 806; y++) {
            for (int x = 338; x < 586; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] != 255u) continue;
                int adj = (c.px[(size_t)y * (size_t)W + (size_t)(x - 1)] < 50u)
                       || (c.px[(size_t)y * (size_t)W + (size_t)(x + 1)] < 50u)
                       || (c.px[(size_t)(y - 1) * (size_t)W + (size_t)x] < 50u)
                       || (c.px[(size_t)(y + 1) * (size_t)W + (size_t)x] < 50u);
                if (adj) c.px[(size_t)y * (size_t)W + (size_t)x] = 200u;
            }
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 120, 40, 1480, 780, 240); /* blurry skirt over top half of note! */
        fill_mask_rect(pm + 1 * np, W, H, 120, 818, 820, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int i_px = 0, i_bot = 0, aa_px = 0, aa_bot = 0;
        for (int y = 762; y < 806; y++) {
            for (int x = 338; x < 586; x++) {
                uint8_t v = c.px[(size_t)y * (size_t)W + (size_t)x];
                if (v == 200u) {
                    aa_px++;
                    if (region_owns_px(&rl, bot_i, x, y)) aa_bot++;
                    KP_CHECK(!region_owns_px(&rl, top_i, x, y));
                }
                if (v < 145u && x >= 452 && x < 468 && y >= 764 && y < 804) {
                    i_px++;
                    if (region_owns_px(&rl, bot_i, x, y)) i_bot++;
                }
            }
        }
        KP_CHECK_EQ(i_px, 16 * 40);
        KP_CHECK_EQ(i_bot, i_px);
        KP_CHECK(aa_px > 600);
        KP_CHECK_EQ(aa_bot, aa_px);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c) Dashed 15x5 (3:1) solid horizontal border rules negative control -> Bot keeps them! */
        const int W = 700, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 160, 20, 540, 340, 4, 210, 14);
        kp_canvas_draw_panel(&c, 20, 364, 680, 700, 4, 210, 14);
        for (int d = 0; d < 6; d++) {
            int dx = 285 + d * 22;
            kp_canvas_fill_rect(&c, dx, 350, dx + 15, 355, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 160, 20, 540, 340, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 364, 680, 700, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        KP_CHECK(rl.regions[top_i].y1 <= 345);
        KP_CHECK(region_owns_px(&rl, bot_i, 290, 352));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25P: 1-pixel periods `.` & lowercase `i`-tittles at 728px width,
     *      bleeding bottom-edge artwork OOB channel guard,
     *      and overlapping curved vertical petal negative control */
    {
        /* (a) 728px scan gutter note with 1x1 crisp `.` and `i`-tittles -> 100% atomic */
        const int W = 728, H = 900;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 20, 688, 380, 4, 210, 14);
        kp_canvas_fill_rect(&c, 40, 408, 360, H, 205);
        kp_canvas_fill_rect(&c, 40, 408, 360, 412, 14);
        kp_canvas_fill_rect(&c, 40, 408, 44, H, 14);
        kp_canvas_fill_rect(&c, 356, 408, 360, H, 14);
        /* Short phrase [140..237, 386..396] + 1px i-tittle at (172, 384) + 1px trailing `.` at (241, 395) */
        draw_synth_h_phrase(&c, 140, 386, 10, 7, 10, 3, 14, 0);
        c.px[(size_t)384 * (size_t)W + 172] = 14u; /* 1x1 crisp i-tittle (ca == 1!) */
        c.px[(size_t)395 * (size_t)W + 241] = 14u; /* 1x1 crisp trailing period `.` (ca == 1!) */
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 20, 688, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 408, 360, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        /* Both 1x1 dots MUST belong to bot_i (same panel as phrase, NOT stolen by top_i or erased!) */
        KP_CHECK(region_owns_px(&rl, bot_i, 172, 384));
        KP_CHECK(region_owns_px(&rl, bot_i, 241, 395));
        KP_CHECK(!region_owns_px(&rl, top_i, 172, 384));
        KP_CHECK(!region_owns_px(&rl, top_i, 241, 395));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b) Bleeding bottom-edge flower/artwork stems cut off at y=H with 89% clean upper channel
         *     (< 95%!) -> MUST NOT contract via fake OOB 100% clean channel! */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 350, 790, 4, 210, 14);
        kp_canvas_draw_panel(&c, 370, 20, 700, 790, 4, 210, 14);
        /* 12 stem-like blobs cut off at y=H (y=802..820, x=260..390) with separate 2px crossing
         * stems in the gaps at y=795..801 (89% clean on y=800..801: >=88%, <95%!) -> MUST NOT fuse! */
        draw_synth_h_phrase(&c, 260, 802, 12, 8, 18, 3, 14, 0);
        for (int s = 0; s < 7; s++) {
            int sx = 269 + s * 11; /* sits in 3px gap between letters (268..271), 1px away -> separate CC! */
            kp_canvas_fill_rect(&c, sx, 795, sx + 1, 802, 14);
            kp_canvas_fill_rect(&c, sx + 1, 795, sx + 2, 801, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 350, 790, 240);
        fill_mask_rect(pm + 1 * np, W, H, 370, 20, 700, 790, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        /* Without false Stage 3D fusion, left_i owns left stroke (x=261) and right_i owns right stroke (x=382)! */
        KP_CHECK(region_owns_px(&rl, left_i, 261, 810));
        KP_CHECK(region_owns_px(&rl, right_i, 382, 810));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c) Overlapping curved vertical artwork petals (`sum_slot_a > 1.38 * len_a`) between two side
         *     panels -> MUST NOT contract into a vertical Stage 3D gutter note! */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 345, 800, 4, 210, 14);
        kp_canvas_draw_panel(&c, 379, 20, 700, 800, 4, 210, 14);
        /* 3 disjoint parallel overlapping vertical C-petals (each cw=12, ch=28 <= max_cw=35,
         * ov_b=6 >= 6 so UF merges them, len_b=24 <= 2.4*12, len_a=44 >= 1.8*24):
         * x=[350..362] y=[300..328], x=[356..368] y=[308..336], x=[362..374] y=[316..344]
         * -> sum_slot_a=84 vs len_a=44 (191% > 138%!) -> */
        kp_canvas_fill_rect(&c, 350, 300, 352, 328, 14);
        kp_canvas_fill_rect(&c, 350, 300, 362, 302, 14);
        kp_canvas_fill_rect(&c, 350, 326, 354, 328, 14);
        kp_canvas_fill_rect(&c, 358, 308, 360, 336, 14);
        kp_canvas_fill_rect(&c, 356, 308, 368, 310, 14);
        kp_canvas_fill_rect(&c, 356, 334, 360, 336, 14);
        kp_canvas_fill_rect(&c, 372, 316, 374, 344, 14);
        kp_canvas_fill_rect(&c, 362, 316, 374, 318, 14);
        kp_canvas_fill_rect(&c, 362, 342, 374, 344, 14);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 345, 800, 240);
        fill_mask_rect(pm + 1 * np, W, H, 379, 20, 700, 800, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        /* Without false Stage 3D fusion, left_i owns left petal (x=351) and right_i owns right petal (x=373)! */
        KP_CHECK(region_owns_px(&rl, left_i, 351, 314));
        KP_CHECK(region_owns_px(&rl, right_i, 373, 330));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25Q: Realistic stride-8 unsnapped panel border MUST NOT self-occlude its own owner panel
     * + exact D1 mirror equivariance! */
    {
        const int W = 720, H = 800;
        const int MW = W / 8, MH = H / 8;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 16, 680, 380, 4, 215, 14);
        /* 20% left breakout across bottom wall so wall-snap leaves bottom border unsnapped */
        kp_canvas_fill_rect(&c, 44, 376, 185, 380, 215);
        kp_canvas_draw_panel(&c, 40, 412, 680, 784, 4, 210, 14);
        /* Horizontal gutter note at y=383..397 (gap_up=3px vs gap_dn=15px -> MUST go 100% to Top!) */
        draw_synth_h_phrase(&c, 260, 383, 18, 8, 14, 3, 14, 1);

        /* True stride-8 coarse masks bilinearly upsampled to full page (Top ends at cell y=47 -> y=376,
         * 4px short of outer border face y=379 so pm[379]=16 < 64!) */
        uint8_t *cm = (uint8_t *)calloc(2u * (size_t)MW * (size_t)MH, 1u);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(cm != NULL && pm != NULL);
        for (int my = 2; my < 47; my++)
            for (int mx = 5; mx < 85; mx++) cm[(size_t)my * (size_t)MW + (size_t)mx] = 240u;
        for (int my = 51; my < 98; my++)
            for (int mx = 5; mx < 85; mx++) cm[(size_t)MW * (size_t)MH + (size_t)my * (size_t)MW + (size_t)mx] = 240u;
        for (int k = 0; k < 2; k++) {
            const uint8_t *src = cm + (size_t)k * (size_t)MW * (size_t)MH;
            uint8_t *dst = pm + (size_t)k * np;
            for (int y = 0; y < H; y++) {
                float fy = ((float)y + 0.5f) / 8.0f - 0.5f;
                int y0 = (int)floorf(fy), y1 = y0 + 1;
                float wy = fy - (float)y0;
                if (y0 < 0) y0 = 0;
                if (y1 >= MH) y1 = MH - 1;
                for (int x = 0; x < W; x++) {
                    float fx = ((float)x + 0.5f) / 8.0f - 0.5f;
                    int x0 = (int)floorf(fx), x1 = x0 + 1;
                    float wx = fx - (float)x0;
                    if (x0 < 0) x0 = 0;
                    if (x1 >= MW) x1 = MW - 1;
                    float v00 = (float)src[(size_t)y0 * (size_t)MW + (size_t)x0];
                    float v01 = (float)src[(size_t)y0 * (size_t)MW + (size_t)x1];
                    float v10 = (float)src[(size_t)y1 * (size_t)MW + (size_t)x0];
                    float v11 = (float)src[(size_t)y1 * (size_t)MW + (size_t)x1];
                    float v = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01)
                            + wy * ((1.0f - wx) * v10 + wx * v11);
                    dst[(size_t)y * (size_t)W + (size_t)x] = (uint8_t)(v + 0.5f);
                }
            }
        }
        free(cm);

        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int n_ink = 0, n_top = 0, n_bot = 0;
        for (int y = 383; y < 397; y++) {
            for (int x = 258; x < 462; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n_ink++;
                if (region_owns_px(&rl, top_i, x, y)) n_top++;
                if (region_owns_px(&rl, bot_i, x, y)) n_bot++;
            }
        }
        KP_CHECK(n_ink > 300);
        KP_CHECK_EQ(n_top, n_ink);
        KP_CHECK_EQ(n_bot, 0);
        /* Exact D1 mirror equivariance */
        kp_canvas_t cm_img = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        kp_region_list_t rl_m = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm_img.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &rl_m), 0);
        assert_d1_region_lists_exact(&rl, &rl_m, W, H);
        kp_region_list_free(&rl); kp_region_list_free(&rl_m);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm_img);
    }

    /* 25R: Strictly detached outer-margin footer beyond `max_gap` (but within 70px blank-paper
     *      geodesic reach!) MUST remain background (NOT vacuumed into Bottom panel;) */
    {
        const int W = 680, H = 840; /* max_gap = 41 */
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 20, 640, 360, 4, 215, 14);
        kp_canvas_draw_panel(&c, 40, 390, 640, 720, 4, 215, 14);
        /* Outer-margin footer at y=772..786 (gap=52px > max_gap=41px, < 70px geodesic reach!) */
        draw_synth_h_phrase(&c, 180, 772, 24, 8, 14, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 20, 640, 360, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 390, 640, 720, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int bot_i = (rl.regions[0].y0 > 200) ? 0 : 1;
        KP_CHECK(rl.regions[bot_i].y1 <= 724);
        int f_ink = 0, f_owned = 0;
        for (int y = 772; y < 786; y++) {
            for (int x = 180; x < 450; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                f_ink++;
                if (region_owns_px(&rl, 0, x, y) || region_owns_px(&rl, 1, x, y)) f_owned++;
            }
        }
        KP_CHECK(f_ink > 200);
        KP_CHECK_EQ(f_owned, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25S: (a) 16-deg italic English horizontal gutter note (`sum_a / len_a ~ 1.25`)
     *      and (b) vertical Japanese gutter note with 50% split-radical kanji (`へん+つくり`)
     *      + exact D1 mirror equivariance on BOTH! */
    {
        /* (a) 16-deg italic English overhanging Top-right */
        const int W = 800, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 500, 380, 4, 210, 14);
        kp_canvas_draw_panel(&c, 520, 20, 780, 380, 4, 205, 14);
        kp_canvas_draw_panel(&c, 380, 408, 780, 800, 4, 215, 14);
        /* 24 slanted 16-deg italic glyphs [494..712, 383..397] overhanging TR [520..780] by 26px
         * over TL [20..500]: each glyph bbox is 11x14 at 9px pitch (2px gap on every row, 100%
         * disjoint CCs, sum_slot_a/len_a = 264/218 = 1.21 > 1.15, <= 1.38;) */
        for (int gi = 0; gi < 24; gi++) {
            int bx = 494 + gi * 9;
            for (int dy = 0; dy < 14; dy++) {
                int sx = bx + (13 - dy) * 4 / 13; /* 4px italic lean across 14px height (~16 deg) */
                kp_canvas_fill_rect(&c, sx, 383 + dy, sx + 2, 384 + dy, 14);
                kp_canvas_fill_rect(&c, sx + 5, 383 + dy, sx + 7, 384 + dy, 14);
                if (dy <= 1 || dy == 6 || dy >= 12) {
                    kp_canvas_fill_rect(&c, sx, 383 + dy, sx + 7, 384 + dy, 14);
                }
            }
        }
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 502, 384, 240);
        fill_mask_rect(pm + 1 * np, W, H, 518, 20, 780, 384, 240);
        fill_mask_rect(pm + 2 * np, W, H, 380, 406, 780, 800, 240);
        float confs[3] = { 0.95f, 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int tr_i = -1, tl_i = -1;
        for (int k = 0; k < 3; k++) {
            if (rl.regions[k].y0 < 100 && rl.regions[k].x1 > 700) tr_i = k;
            else if (rl.regions[k].y0 < 100 && rl.regions[k].x0 < 100) tl_i = k;
        }
        KP_CHECK(tr_i >= 0 && tl_i >= 0);
        int tot = 0, tr_cnt = 0, tl_cnt = 0;
        for (int y = 383; y < 397; y++) {
            for (int x = 492; x < 716; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                tot++;
                if (region_owns_px(&rl, tr_i, x, y)) tr_cnt++;
                if (region_owns_px(&rl, tl_i, x, y)) tl_cnt++;
            }
        }
        KP_CHECK(tot > 500);
        KP_CHECK_EQ(tr_cnt, tot);
        KP_CHECK_EQ(tl_cnt, 0);
        /* Exact D1 mirror check */
        kp_canvas_t cm_img = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        kp_region_list_t rl_m = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm_img.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &rl_m), 0);
        assert_d1_region_lists_exact(&rl, &rl_m, W, H);
        kp_region_list_free(&rl); kp_region_list_free(&rl_m);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm_img);
    }
    {
        /* (b) Vertical Japanese gutter note with 30% & 60% left-right split-radical kanji (`へん+つくり`):
         *     30% split breaks naive `reg_cnt` (7/13 = 53.8% < 60% without slot merge!), and
         *     60% split breaks naive `sum_raw_a / len_a` (1.42 > 1.38 without slot merge!) */
        for (int mode = 0; mode < 2; mode++) {
            const int W = 720, H = 820;
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 336, 400, 4, 210, 14);
            kp_canvas_draw_panel(&c, 20, 420, 336, 800, 4, 210, 14);
            kp_canvas_draw_panel(&c, 366, 20, 700, 800, 4, 215, 14);
            int pitch = (mode == 0) ? 19 : 17;
            for (int gi = 0; gi < 10; gi++) {
                int gy = 316 + gi * pitch;
                int is_split = (mode == 0) ? (gi == 1 || gi == 4 || gi == 7)
                                           : (gi == 0 || gi == 1 || gi == 3 || gi == 5 || gi == 6 || gi == 8);
                if (!is_split) {
                    /* Single-CC kanji (16x15 frame + cross) */
                    kp_canvas_fill_rect(&c, 346, gy, 362, gy + 2, 14);
                    kp_canvas_fill_rect(&c, 346, gy + 13, 362, gy + 15, 14);
                    kp_canvas_fill_rect(&c, 346, gy, 348, gy + 15, 14);
                    kp_canvas_fill_rect(&c, 360, gy, 362, gy + 15, 14);
                    kp_canvas_fill_rect(&c, 353, gy, 355, gy + 15, 14);
                } else {
                    /* Left-right split-radical kanji: 7x15 left radical + 7x15 right radical (2px gap!) */
                    kp_canvas_fill_rect(&c, 346, gy, 353, gy + 2, 14);
                    kp_canvas_fill_rect(&c, 346, gy + 6, 353, gy + 8, 14);
                    kp_canvas_fill_rect(&c, 349, gy, 351, gy + 15, 14);
                    kp_canvas_fill_rect(&c, 355, gy, 362, gy + 2, 14);
                    kp_canvas_fill_rect(&c, 355, gy + 13, 362, gy + 15, 14);
                    kp_canvas_fill_rect(&c, 355, gy, 357, gy + 15, 14);
                    kp_canvas_fill_rect(&c, 360, gy, 362, gy + 15, 14);
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 336, 400, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 420, 336, 800, 240);
            fill_mask_rect(pm + 2 * np, W, H, 366, 20, 700, 800, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 3);
            int right_i = -1;
            for (int k = 0; k < 3; k++) if (rl.regions[k].x1 > 600) right_i = k;
            KP_CHECK(right_i >= 0);
            int tot = 0, r_cnt = 0;
            for (int y = 315; y < 505; y++) {
                for (int x = 345; x < 363; x++) {
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                    tot++;
                    if (region_owns_px(&rl, right_i, x, y)) r_cnt++;
                }
            }
            KP_CHECK(tot > 500);
            KP_CHECK_EQ(r_cnt, tot);
            if (mode == 0) {
                kp_canvas_t cm_img = kp_canvas_mirror_x(&c);
                uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
                KP_CHECK(pm_m != NULL);
                for (int k = 0; k < 3; k++)
                    for (int y = 0; y < H; y++)
                        for (int x = 0; x < W; x++)
                            pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
                kp_region_list_t rl_m = {0};
                KP_CHECK_EQ(kp_segment_ml_masks_u8(cm_img.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &rl_m), 0);
                assert_d1_region_lists_exact(&rl, &rl_m, W, H);
                kp_region_list_free(&rl_m); free(pm_m); kp_canvas_free(&cm_img);
            }
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }

    /* 25T: Skipping an intact `2u` text box MUST NOT mint a rogue 1-dot `4u` orphan atom
     *      from a trailing period `.` sitting 4px outside the ML text box */
    {
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Wide Top [20..700, 20..380] (center=360) vs open-bottom Bot [120..440, 406..H] (dead-centered at 280!) */
        kp_canvas_draw_panel(&c, 20, 20, 700, 380, 4, 215, 14);
        kp_canvas_fill_rect(&c, 120, 406, 440, H, 205);
        kp_canvas_fill_rect(&c, 120, 406, 440, 410, 14);
        kp_canvas_fill_rect(&c, 120, 406, 124, H, 14);
        kp_canvas_fill_rect(&c, 436, 406, 440, H, 14);
        /* Mixed-size `2u` box `tb` stops 4px before trailing 3x3 period `.` at (278..281, 390..393)
         * (satellite-only CC: cw=3,ch=3 < min_ch=5, ca=9 > dust floor; gap_up=10 < gap_dn=13 so
         * variational geodesic keeps `.` with its `2u` phrase on Top, whereas minting a rogue
         * satellite-only `4u` orphan dead-centered over open-bleed Bot rips `.` onto Bot!) */
        kp_canvas_fill_rect(&c, 150, 366, 156, 398, 14);
        kp_canvas_fill_rect(&c, 176, 366, 182, 398, 14);
        kp_canvas_fill_rect(&c, 150, 380, 182, 386, 14);
        draw_synth_h_phrase(&c, 188, 384, 7, 9, 13, 3, 14, 0);
        kp_canvas_fill_rect(&c, 278, 390, 281, 393, 14); /* trailing period outside `tb`, x=279=Bot center! */
        int tb[4] = { 146, 362, 274, 400 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 120, 406, 440, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        /* Both `2u` phrase AND trailing period MUST stay on top_i (NOT ripped onto bot_i!) */
        KP_CHECK(region_owns_px(&rl, top_i, 188, 385));
        KP_CHECK(region_owns_px(&rl, top_i, 278, 390));
        KP_CHECK(region_owns_px(&rl, top_i, 280, 392));
        KP_CHECK(!region_owns_px(&rl, bot_i, 278, 390));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25U: Bottom-margin footnote 1px from trimmed page edge (`b1 == H - 1`) with 1px gray AA on
     *      row `H - 1` MUST stay atomic, while crisp bleeding strokes on `H - 1` reject! */
    for (int neg = 0; neg < 2; neg++) {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 350, 798, 4, 210, 14);
        kp_canvas_draw_panel(&c, 370, 20, 700, 798, 4, 210, 14);
        /* Footnote [300..488, 805..819] (b1 = 819 = H - 1, gap=4 so neg crisp strokes sit strictly
         * inside inter-letter gaps without 8-connecting to glyphs, lowering noncrisp to 83% < 88%!) */
        draw_synth_h_phrase(&c, 300, 805, 16, 8, 14, 4, 14, 0);
        for (int x = 298; x < 490; x++) {
            c.px[(size_t)804 * (size_t)W + (size_t)x] = 180u; /* 1px gray AA above */
            c.px[(size_t)819 * (size_t)W + (size_t)x] = 180u; /* 1px gray AA on row H - 1 */
        }
        if (neg) {
            /* Negative control: disconnected crisp bleeding strokes (v=14u) in every inter-letter gap
             * on row H - 1 (noncrisp = 83% < 88% -> off=2 OOB MUST NOT grant clean channel!) */
            for (int gi = 0; gi < 15; gi++) {
                int gx = 300 + gi * 12 + 9;
                c.px[(size_t)819 * (size_t)W + (size_t)gx] = 14u;
                c.px[(size_t)819 * (size_t)W + (size_t)(gx + 1)] = 14u;
            }
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 350, 798, 240);
        fill_mask_rect(pm + 1 * np, W, H, 370, 20, 700, 798, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        int n_ink = 0, n_l = 0, n_r = 0;
        for (int y = 805; y < 819; y++) {
            for (int x = 300; x < 495; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n_ink++;
                if (region_owns_px(&rl, left_i, x, y)) n_l++;
                if (region_owns_px(&rl, right_i, x, y)) n_r++;
            }
        }
        KP_CHECK(n_ink > 300);
        if (!neg) {
            /* Positive: 100% atomic on Right (0px shredded onto Left!) */
            KP_CHECK_EQ(n_r, n_ink);
            KP_CHECK_EQ(n_l, 0);
            /* Exact D1 mirror check */
            kp_canvas_t cm_img = kp_canvas_mirror_x(&c);
            uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm_m != NULL);
            for (int k = 0; k < 2; k++)
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++)
                        pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
            kp_region_list_t rl_m = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(cm_img.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &rl_m), 0);
            assert_d1_region_lists_exact(&rl, &rl_m, W, H);
            kp_region_list_free(&rl_m); free(pm_m); kp_canvas_free(&cm_img);
        } else {
            /* Negative control: MUST NOT contract (Left owns left overhang, Right owns right part) */
            KP_CHECK(n_l > 50 && n_r > 50);
        }
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25V: Typographic flush-edge alignment hierarchy (`center 4096 >> prior 656 > flush-edge 512`):
     *   (a) Flush-left horizontal note under full-width Top panel (gap=6) vs half-width open-bleed
     *       Bottom panel (gap=9) -> MUST attach 100% to Top (+ exact D1 mirror check;);
     *   (b) Negative control: off-edge note under closed Top panel (gap=8) vs accidentally flush-left
     *       closed Bottom panel (gap=8) -> `+656` prior MUST beat `512` flush-edge! */
    {
        /* (a) Flush-left over open-bleed */
        const int W = 1040, H = 960;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 48, 30, 1008, 440, 4, 215, 14);
        /* Open-bottom bleeding left half panel [0..500, 467..H] (no bottom frame -> foll_bleeds=1!) */
        kp_canvas_fill_rect(&c, 0, 467, 500, H, 210);
        kp_canvas_fill_rect(&c, 0, 467, 500, 471, 14);
        kp_canvas_fill_rect(&c, 496, 467, 500, H, 14);
        /* Flush-left note [53..328, 446..458] (gap_up=6, gap_dn=9, flush-left with Top x0=48!) */
        draw_synth_h_phrase(&c, 53, 446, 25, 8, 12, 3, 14, 1);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 48, 30, 1008, 442, 240);
        fill_mask_rect(pm + 1 * np, W, H, 0, 465, 500, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int top_i = (r1.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int n_ink = 0, n_top = 0, n_bot = 0;
        for (int y = 446; y < 458; y++) {
            for (int x = 50; x < 335; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n_ink++;
                if (region_owns_px(&r1, top_i, x, y)) n_top++;
                if (region_owns_px(&r1, bot_i, x, y)) n_bot++;
            }
        }
        KP_CHECK(n_ink > 350);
        KP_CHECK_EQ(n_top, n_ink);
        KP_CHECK_EQ(n_bot, 0);

        /* Exact D1 mirror equivariance (flush-left <-> flush-right!) */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (b) Negative control: closed-frame prior (+656) above MUST beat accidental flush-left below */
        const int W = 1100, H = 900;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 30, 657, 420, 4, 215, 14);
        kp_canvas_draw_panel(&c, 106, 452, 1080, 860, 4, 210, 14);
        /* Note [108..273, 428..444]: equal gaps (gap_up=8, gap_dn=8); flush-left with Bottom x0=106, off-edge under Top */
        draw_synth_h_phrase(&c, 108, 428, 15, 8, 16, 3, 14, 1);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 30, 657, 422, 240);
        fill_mask_rect(pm + 1 * np, W, H, 106, 450, 1080, 860, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int n_ink = 0, n_top = 0, n_bot = 0;
        for (int y = 428; y < 444; y++) {
            for (int x = 105; x < 280; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n_ink++;
                if (region_owns_px(&rl, top_i, x, y)) n_top++;
                if (region_owns_px(&rl, bot_i, x, y)) n_bot++;
            }
        }
        KP_CHECK(n_ink > 250);
        KP_CHECK_EQ(n_top, n_ink);
        KP_CHECK_EQ(n_bot, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25W: Multi-stage partial `in_panel` barrier cache sequence (exact UB/SEGV & alternating-band
     *      repro: Left phrase `g0` + shorter `g1` (`!same_b`, same `[u0,u1]`) + Right phrase `g2`
     *      with 3-col + 6-col `pm >= 160` barriers across gaps 1 & 2 -> exercises incremental
     *      slot-hit `sl->p_cnt >= 6`, witness commit, and band switch cleanly under ASan/UBSan;
     *) */
    {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Open-bottom TL [20..327, 20..380] and TR [337..700, 20..380] + far-below Bot [20..700, 520..800]
         * (no closed bottom frame wall at y=380 so neural `pm >= 160` barrier tabs stay unsnapped!) */
        kp_canvas_fill_rect(&c, 20, 20, 327, 380, 215);
        kp_canvas_fill_rect(&c, 20, 20, 327, 24, 14);
        kp_canvas_fill_rect(&c, 20, 20, 24, 380, 14);
        kp_canvas_fill_rect(&c, 337, 20, 700, 380, 215);
        kp_canvas_fill_rect(&c, 337, 20, 700, 24, 14);
        kp_canvas_fill_rect(&c, 696, 20, 700, 380, 14);
        kp_canvas_draw_panel(&c, 20, 520, 700, 800, 4, 215, 14);
        /* Left phrase [240..310, 396..410] (`g0` at x=300..310, max_gap=31), shorter `g1` [319..325, 397..409]
         * (`!same_b` so `dom_a1` is not tightened yet, while `min(ib0,jb0)=396, max(ib1,jb1)=410`
         * hits the exact same slot 0!), and Right phrase `g2..` [339..409, 396..410] (`gap(g0,g2)=29 <= 31`):
         * gap 1 (310..319) has 3 cols `pm>=160` at x=313..316 (`p_cnt=3 < 6`);
         * gap 2 (325..339) has 6 cols `pm>=160` at x=329..335 (`p_cnt` hits 6 in slot-hit path!) */
        draw_synth_h_phrase(&c, 240, 396, 6, 10, 14, 2, 14, 0);
        draw_synth_h_phrase(&c, 319, 397, 1, 6, 12, 2, 14, 0);
        draw_synth_h_phrase(&c, 339, 396, 6, 10, 14, 2, 14, 0);

        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 327, 382, 240);
        fill_mask_rect(pm + 1 * np, W, H, 337, 20, 700, 382, 240);
        fill_mask_rect(pm + 2 * np, W, H, 20, 520, 700, 800, 240);
        /* 3-col strip at x=313..316 and 6-col strip at x=329..335 (strictly inside white gutter!) */
        fill_mask_rect(pm + 0 * np, W, H, 313, 392, 316, 414, 200);
        fill_mask_rect(pm + 1 * np, W, H, 329, 392, 335, 414, 200);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int tl_i = -1, tr_i = -1;
        for (int k = 0; k < 3; k++) {
            if (rl.regions[k].y0 < 100 && rl.regions[k].x0 < 100) tl_i = k;
            else if (rl.regions[k].y0 < 100) tr_i = k;
        }
        KP_CHECK(tl_i >= 0 && tr_i >= 0);
        /* 6-col barrier at x=329..335 MUST keep Left phrase on tl_i and Right phrase on tr_i! */
        KP_CHECK(region_owns_px(&rl, tl_i, 241, 400));
        KP_CHECK(region_owns_px(&rl, tr_i, 400, 400));
        KP_CHECK(!region_owns_px(&rl, tr_i, 241, 400));
        KP_CHECK(!region_owns_px(&rl, tl_i, 400, 400));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25X: `off == 2` OOB MUST NOT clobber `ok_side == 1` at `b1 == H - 1`:
     *   (a) Positive: top channel is 91% clean (< 95%), row H-1 (`off=1`) is 100% clean (`ip=0%`),
     *       `off=2` is OOB -> MUST preserve `side_oob=0` & `max_clean=100%` so note stays atomic!
     *   (b) Negative control: top channel has `ip=100%` and row H-1 (`off=1`) has `ip=22%`
     *       (`100 + 22 = 122 > 110`) -> `off=2` OOB MUST NOT reset `best_ip=0` to sneak past `<= 110`! */
    for (int neg = 0; neg < 2; neg++) {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        if (!neg) {
            kp_canvas_draw_panel(&c, 20, 20, 350, 796, 4, 210, 14);
            kp_canvas_draw_panel(&c, 370, 20, 700, 796, 4, 210, 14);
        } else {
            /* Open-bottom panels so `pm >= 160` reaches `y=803..804` (`ip=100%`) & `y=819` (`ip=22%`) unsnapped! */
            kp_canvas_fill_rect(&c, 20, 20, 350, 796, 210);
            kp_canvas_fill_rect(&c, 20, 20, 350, 24, 14);
            kp_canvas_fill_rect(&c, 20, 20, 24, 796, 14);
            kp_canvas_fill_rect(&c, 370, 20, 700, 796, 210);
            kp_canvas_fill_rect(&c, 370, 20, 700, 24, 14);
            kp_canvas_fill_rect(&c, 696, 20, 700, 796, 14);
        }
        /* Footnote [300..490, 805..819] (b1 = 819 = H - 1 -> off=1 is y=819, off=2 is OOB!) */
        draw_synth_h_phrase(&c, 300, 805, 16, 8, 14, 4, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        if (!neg) {
            /* Positive: top rows y=803..804 have 9% isolated gray specks (clean=91% < 95%, >= 88%)
             * so ONLY row H-1 (`off=1`) provides `max_clean = 100% >= 95%`! */
            for (int x = 300; x < 316; x++) {
                c.px[(size_t)803 * (size_t)W + (size_t)x] = 170u;
                c.px[(size_t)804 * (size_t)W + (size_t)x] = 170u;
            }
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 350, 796, 240);
            fill_mask_rect(pm + 1 * np, W, H, 370, 20, 700, 796, 240);
        } else {
            /* Negative: top rows y=803..804 have 100% `in_panel` (`pm >= 160`) and row H-1 has 22% `in_panel`
             * (`100 + 22 = 122 > 110`) -> if `off=2` OOB clobbered `best_ip=0`, `100 + 0 <= 110` would falsely contract! */
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 350, 805, 240);
            fill_mask_rect(pm + 1 * np, W, H, 350, 20, 700, 805, 240);
            fill_mask_rect(pm + 0 * np, W, H, 290, 818, 344, H, 240); /* 22% of [298..490] on y=819! */
        }
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        int n_ink = 0, n_l = 0, n_r = 0;
        for (int y = 805; y < 819; y++) {
            for (int x = 300; x < 495; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n_ink++;
                if (region_owns_px(&rl, left_i, x, y)) n_l++;
                if (region_owns_px(&rl, right_i, x, y)) n_r++;
            }
        }
        KP_CHECK(n_ink > 300);
        if (!neg) {
            KP_CHECK_EQ(n_r, n_ink);
            KP_CHECK_EQ(n_l, 0);
        } else {
            KP_CHECK(n_l > 50 && n_r > 50);
        }
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25Y: Split-radical Japanese columns & bounded transitive slot-chaining:
     *   (a) 100% asymmetric split-radical vertical Japanese column (`5px 亻 + 2px gap + 10px 木`,
     *       zero single-CC bridging kanji!) overhanging Bottom-Right -> MUST unify via `is_rad_col`
     *       and attach 100% atomically to Right (+ exact D1 mirror check;);
     *   (b) Negative control: 13-petal staggered overlapping vine (`slot_cnt > 4 / sa > 1.5*max_la`)
     *       MUST be rejected by the Sub-stage 3b transitive slot-chaining cap! */
    {
        /* (a) 100% asymmetric split-radical vertical column (`5px + 2px gap + 10px` = 17px wide) */
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Two equal full-height panels Left [20..340, 20..820] & Right [375..700, 20..820]:
         * Merged `is_rad_col` block [350..367] has gap_l=10 vs gap_r=8 (+ RTL prior -> 100% Right!);
         * WITHOUT `is_rad_col`, left radical `亻` [350..355] alone has gap_l=10 vs gap_r=20 ->
         * Left steals `亻` while Right keeps `木`, splitting every kanji in half! */
        kp_canvas_draw_panel(&c, 20, 20, 340, 820, 4, 210, 14);
        kp_canvas_draw_panel(&c, 375, 20, 700, 820, 4, 210, 14);
        for (int gi = 0; gi < 8; gi++) {
            int gy = 320 + gi * 22;
            /* Left radical `亻` (5x16 at x=350..355) */
            kp_canvas_fill_rect(&c, 353, gy, 355, gy + 16, 14);
            kp_canvas_fill_rect(&c, 350, gy + 4, 354, gy + 6, 14);
            /* 2px clean vertical gap (x=355..357), then Right radical `木` (10x16 at x=357..367) */
            kp_canvas_fill_rect(&c, 361, gy, 363, gy + 16, 14);
            kp_canvas_fill_rect(&c, 357, gy + 5, 367, gy + 7, 14);
            kp_canvas_fill_rect(&c, 358, gy + 11, 366, gy + 13, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 342, 820, 240);
        fill_mask_rect(pm + 1 * np, W, H, 373, 20, 700, 820, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int right_i = (r1.regions[0].x1 > 650) ? 0 : 1;
        int n_ink = 0, n_r = 0;
        for (int y = 318; y < 500; y++) {
            for (int x = 348; x < 370; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n_ink++;
                if (region_owns_px(&r1, right_i, x, y)) n_r++;
            }
        }
        KP_CHECK(n_ink > 350);
        KP_CHECK_EQ(n_r, n_ink);
        /* Exact D1 mirror check */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (b) Negative control: 13-petal staggered overlapping vine (`slot_cnt=13 > 4`) */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 345, 800, 4, 210, 14);
        kp_canvas_draw_panel(&c, 379, 20, 700, 800, 4, 210, 14);
        /* 13 strictly 8-disjoint staggered left/right vine petals centered in gutter [345..379]:
         * each petal has bbox 6x14, pitch 7 (ov_a=7 >= 50% of 14), abutting at x=362 (ov_b=0, gb=0,
         * span_b=12 <= max_ch) so Sub-stage 3a merges all 13 into ONE raw line and Sub-stage 3b's
         * transitive slot-chaining cap (`slot_cnt=13 > 4`, `sa=98 > 1.5*14`) MUST reject! */
        for (int pi = 0; pi < 13; pi++) {
            int py = 240 + pi * 7;
            if ((pi & 1) == 0) {
                int sx = ((pi & 2) == 0) ? 356 : 359;
                kp_canvas_fill_rect(&c, sx, py, sx + 2, py + 14, 14);
                kp_canvas_fill_rect(&c, 356, py + 1, 362, py + 3, 14);
            } else {
                int sx = ((pi & 2) == 0) ? 366 : 363;
                kp_canvas_fill_rect(&c, sx, py, sx + 2, py + 14, 14);
                kp_canvas_fill_rect(&c, 362, py + 11, 368, py + 13, 14);
            }
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 345, 800, 240);
        fill_mask_rect(pm + 1 * np, W, H, 379, 20, 700, 800, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        /* Without false Stage 3D vine fusion, left petals belong to left_i and right petals to right_i! */
        KP_CHECK(region_owns_px(&rl, left_i, 357, 244));
        KP_CHECK(region_owns_px(&rl, right_i, 367, 250));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25Z: (a) Post-snap `snap_box[k]` for unresolved outer-margin footer (`gap=44 > max_gap=41`
     *          from snapped frame wall vs `gap=36 <= 41` from stale pre-snap stride-8 mask;);
     *      (b) Partial-CC glyph half-covered by skipped `2u` alongside 4 unboxed letters MUST NOT
     *          slice the glyph (`cc_skip` whole-CC skip;)! */
    {
        /* (a) Pre-snap +8px stride-8 overprediction beyond bottom drawn frame */
        const int W = 680, H = 840; /* max_gap = 41 */
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 20, 640, 360, 4, 215, 14);
        kp_canvas_draw_panel(&c, 40, 390, 640, 720, 4, 215, 14);
        /* Outer-margin footer at y=764..778 (gap=44 > max_gap=41 from wall y=720,
         * but gap=36 <= 41 from pre-snap mask y=728!) */
        draw_synth_h_phrase(&c, 180, 764, 22, 8, 14, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 20, 640, 360, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 390, 640, 728, 240); /* +8px stride-8 overpred snapped to 720! */
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int bot_i = (rl.regions[0].y0 > 200) ? 0 : 1;
        KP_CHECK(rl.regions[bot_i].y1 <= 724);
        int f_ink = 0, f_owned = 0;
        for (int y = 764; y < 778; y++) {
            for (int x = 180; x < 430; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                f_ink++;
                if (region_owns_px(&rl, 0, x, y) || region_owns_px(&rl, 1, x, y)) f_owned++;
            }
        }
        KP_CHECK(f_ink > 200);
        KP_CHECK_EQ(f_owned, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b) Whole-CC skip when a glyph CC is half-covered by a skipped `2u` box alongside >= 3 unboxed glyphs */
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 700, 380, 4, 215, 14);
        /* Open-bottom Bot [160..460, 408..H] dead-centered over the unboxed letters! */
        kp_canvas_fill_rect(&c, 160, 408, 460, H, 205);
        kp_canvas_fill_rect(&c, 160, 408, 460, 412, 14);
        kp_canvas_fill_rect(&c, 160, 408, 164, H, 14);
        kp_canvas_fill_rect(&c, 456, 408, 460, H, 14);
        /* Giant drop-cap 'H' [150..182, 366..398] + small letters [188..248, 384..397]:
         * `tb` covers the drop-cap 'H' plus HALF of glyph #1 (x=[188..193] inside `tb`, x=[193..197] outside!)
         * -> `tb` is skipped (mixed-size drop-cap!), while 4 unboxed letters [200..248] still form kept_core=4 >= 3!
         * Without whole-CC `cc_skip`, glyph #1 gets sliced in half (left half on Top, right half on Bot)! */
        kp_canvas_fill_rect(&c, 150, 366, 156, 398, 14);
        kp_canvas_fill_rect(&c, 176, 366, 182, 398, 14);
        kp_canvas_fill_rect(&c, 150, 380, 182, 386, 14);
        draw_synth_h_phrase(&c, 188, 384, 9, 9, 13, 3, 14, 0);
        int tb[4] = { 146, 362, 193, 400 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 160, 408, 460, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        /* Glyph #1 [188..197, 384..397] MUST remain 100% atomic on top_i (NOT sliced across top_i & bot_i!) */
        int g1_ink = 0, g1_top = 0, g1_bot = 0;
        for (int y = 384; y < 397; y++) {
            for (int x = 188; x < 197; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                g1_ink++;
                if (region_owns_px(&rl, top_i, x, y)) g1_top++;
                if (region_owns_px(&rl, bot_i, x, y)) g1_bot++;
            }
        }
        KP_CHECK(g1_ink > 30);
        KP_CHECK_EQ(g1_top, g1_ink);
        KP_CHECK_EQ(g1_bot, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AA: Real-pipeline structural regressions:
     *   (a) Gutter `2u` text box covering 92% clean-channeled horizontal note + 8% separated panel-interior
     *       foliage strictly below neighbor's top frame wall (`a2_detach_bi`) rescues 100% of
     *       gutter note onto Top while leaving Bottom's interior ink 100% untouched on Bottom (+ exact D1!);
     *   (b) Overhanging 3-line bottom footnote with stale foreign neural mask covering white paper under
     *       adjacent panel + 3px JPEG ringing tail (`gray=215` bridged via `gray=231`) clears foreign
     *       panel's empty bottom margin cleanly (`mar < 0.02`, 100% footnote on owner;)! */
    {
        /* (a) `a2_detach_bi`: oversized gutter `2u` box dipping into neighbor's interior foliage */
        const int W = 800, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 500, 380, 4, 215, 14);
        kp_canvas_draw_panel(&c, 60, 405, 760, 810, 4, 220, 14);
        /* Clean-channeled horizontal gutter note [68..480, 386..400] (gap_up=6, gap_dn=5;
         * centered under Top [20..500] + prior -> MUST go 100% to Top!) */
        draw_synth_h_phrase(&c, 68, 386, 36, 8, 14, 3, 14, 1);
        /* Small separated panel-interior ink cluster at [120..180, 414..426] strictly inside Bottom
         * (below Bottom's top frame wall y=405..409) dipped into by oversized ML text box `tb`! */
        kp_canvas_fill_rect(&c, 120, 414, 145, 424, 14);
        int tb[4] = { 64, 383, 486, 428 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 500, 382, 240);
        fill_mask_rect(pm + 1 * np, W, H, 60, 402, 760, 810, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int top_i = (r1.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int n_ink = 0, n_top = 0, n_bot = 0;
        for (int y = 386; y < 400; y++) {
            for (int x = 66; x < 484; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n_ink++;
                if (region_owns_px(&r1, top_i, x, y)) n_top++;
                if (region_owns_px(&r1, bot_i, x, y)) n_bot++;
            }
        }
        KP_CHECK(n_ink > 500);
        KP_CHECK_EQ(n_top, n_ink);
        KP_CHECK_EQ(n_bot, 0);
        /* Bottom's interior ink [120..145, 414..424] MUST remain untouched on Bottom! */
        KP_CHECK(region_owns_px(&r1, bot_i, 130, 418));
        KP_CHECK(!region_owns_px(&r1, top_i, 130, 418));
        /* Exact D1 mirror check */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        int tb_m[4] = { W - tb[2], tb[1], W - tb[0], tb[3] };
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, tb_m, 1, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (b) Overhanging 3-line bottom footnote with stale foreign neural mask + 3px JPEG ringing tail
         * */
        const int W = 640, H = 980;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        /* Top full-width panel [20..620, 20..300] */
        kp_canvas_draw_panel(&c, 20, 20, 620, 300, 4, 215, 14);
        /* Bottom row: Left panel [10..210, 560..920], Middle panel [222..440, 560..920], Right [452..630, 560..920] */
        kp_canvas_draw_panel(&c, 10, 560, 210, 920, 4, 215, 14);
        kp_canvas_draw_panel(&c, 222, 560, 440, 920, 4, 215, 14);
        kp_canvas_draw_panel(&c, 452, 560, 630, 920, 4, 215, 14);
        /* Break 20% of Middle's bottom frame so wall-snap leaves its stale blurry skirt unsnapped
         * (just like a speech bubble crossing a panel border in real manga!) */
        kp_canvas_fill_rect(&c, 226, 916, 280, 920, 215);
        /* 3-line bottom footnote [12..449, 924..962] flush-left with Left panel x0=10 (de=2),
         * overhanging completely across Middle [222..440] (de=9) -> Left cleanly wins! */
        draw_synth_h_phrase(&c, 12, 924, 40, 8, 10, 3, 14, 1);
        draw_synth_h_phrase(&c, 12, 938, 40, 8, 10, 3, 14, 0);
        draw_synth_h_phrase(&c, 12, 952, 40, 8, 10, 3, 14, 0);
        /* Inject realistic 3px JPEG mosquito-ringing tails off BOTH Line-3's bottom edge (y=962)
         * AND Line-2's rightmost letter (x=448 = 12+40*11-4 -> x=449,450,451 strictly past blk_box.x1=449!):
         * 1px=185, 2px=195, 3px=180 — absorbed iff BOTH `±3px` halo ROI AND 3-pass halo run */
        c.px[(size_t)962 * (size_t)W + 345u] = 185u;
        c.px[(size_t)963 * (size_t)W + 345u] = 195u;
        c.px[(size_t)964 * (size_t)W + 345u] = 180u;
        c.px[(size_t)943 * (size_t)W + 449u] = 185u;
        c.px[(size_t)943 * (size_t)W + 450u] = 195u;
        c.px[(size_t)943 * (size_t)W + 451u] = 180u;
        /* Plus an isolated 1px non-crisp JPEG dust speck at (350, 950) inside the inter-line gap
         * (`prev ∩ next` span `[12..449]`) under Middle's stale `pm=150` skirt: cleared to `is_dust`
         * iff pre-field foreign `pm` clear runs */
        c.px[(size_t)950 * (size_t)W + 350u] = 185u;

        uint8_t *pm = (uint8_t *)calloc(4u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 620, 300, 240);
        fill_mask_rect(pm + 1 * np, W, H, 10, 560, 210, 920, 240);
        fill_mask_rect(pm + 2 * np, W, H, 222, 560, 440, 920, 240);
        fill_mask_rect(pm + 2 * np, W, H, 222, 920, 440, 958, 150); /* stale foreign blurry skirt y=920..958! */
        fill_mask_rect(pm + 3 * np, W, H, 452, 560, 630, 920, 240);
        float confs[4] = { 0.95f, 0.95f, 0.95f, 0.95f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 4, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 4);
        int left_i = -1, mid_i = -1;
        for (int k = 0; k < 4; k++) {
            if (r1.regions[k].y0 > 400 && r1.regions[k].x0 < 50) left_i = k;
            else if (r1.regions[k].y0 > 400 && r1.regions[k].x0 >= 180 && r1.regions[k].x0 < 400) mid_i = k;
        }
        KP_CHECK(left_i >= 0 && mid_i >= 0);
        /* 100% of 3-line footnote crisp ink MUST belong to left_i (0px on mid_i!) */
        int fn_ink = 0, fn_l = 0, fn_m = 0;
        for (int y = 924; y < 963; y++) {
            for (int x = 10; x < 452; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                fn_ink++;
                if (region_owns_px(&r1, left_i, x, y)) fn_l++;
                if (region_owns_px(&r1, mid_i, x, y)) fn_m++;
            }
        }
        KP_CHECK(fn_ink > 1000);
        KP_CHECK_EQ(fn_l, fn_ink);
        KP_CHECK_EQ(fn_m, 0);
        /* Middle panel MUST NOT retain any stale white paper or 3px JPEG speck below its frame wall y=920!
         * (`y1 <= 924` => empty bottom margin <= 4px / 364px = 0.011 << 0.07; kills BOTH M85 and M86!) */
        KP_CHECK(r1.regions[mid_i].y1 <= 924);
        KP_CHECK(!region_owns_px(&r1, mid_i, 345, 964));
        KP_CHECK(region_owns_px(&r1, left_i, 451, 943));
        /* Exact D1 mirror check */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(4u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 4; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 4, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }

    /* 25AB: Exact-D1 per-slice foreign `pm` clear:
     *   (a) Staggered taller 4-walled Panel 1 with white interior + shaded art next to L-shaped 3-line
     *       footnote -> ZERO holes punched in Panel 1 interior, 100% shaded art intact + exact D1!;
     *   (b) Slanted diagonal-walled Panel 1 (no 4-walled axis-aligned frame!) beside L-shaped 2-line
     *       footnote -> per-slice `[sa0..sa1)` protects 100% of slanted interior wedge (0px lost)! */
    {
        /* (a) Staggered taller Panel 1 + L-shaped 3-line footnote */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 360, 340, 4, 215, 14);
        kp_canvas_draw_panel(&c, 380, 20, 700, 376, 4, 250, 14);
        kp_canvas_fill_rect(&c, 420, 354, 460, 366, 170); /* light shaded interior artwork */
        kp_canvas_draw_panel(&c, 20, 412, 700, 800, 4, 215, 14);
        /* 3-line L-shaped footnote: Lines 1-2 [100..350], Line 3 [100..560] below Panel 1 y1=376 */
        draw_synth_h_phrase(&c, 100, 344, 22, 8, 12, 3, 14, 0);
        draw_synth_h_phrase(&c, 100, 362, 22, 8, 12, 3, 14, 0);
        draw_synth_h_phrase(&c, 100, 382, 41, 8, 12, 3, 14, 0);

        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 360, 340, 240);
        fill_mask_rect(pm + 1 * np, W, H, 380, 20, 700, 376, 240);
        fill_mask_rect(pm + 2 * np, W, H, 20, 412, 700, 800, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int p0 = -1, p1 = -1;
        for (int k = 0; k < 3; k++) {
            if (r1.regions[k].y0 < 100 && r1.regions[k].x0 < 100) p0 = k;
            else if (r1.regions[k].y0 < 100 && r1.regions[k].x0 > 300) p1 = k;
        }
        KP_CHECK(p0 >= 0 && p1 >= 0);
        int p1_hole = 0, art_ok = 0, art_tot = 0;
        for (int y = 344; y < 372; y++) {
            for (int x = 384; x < 556; x++) {
                if (!region_owns_px(&r1, p1, x, y)) p1_hole++;
                if (x >= 420 && x < 460 && y >= 354 && y < 366) {
                    art_tot++;
                    if (region_owns_px(&r1, p1, x, y)) art_ok++;
                }
            }
        }
        KP_CHECK_EQ(p1_hole, 0);
        KP_CHECK_EQ(art_ok, art_tot);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (b) Slanted diagonal-walled Panel 1 (no 4-walled axis-aligned frame!) beside L-shaped footnote */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 360, 340, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 412, 700, 800, 4, 215, 14);
        /* Slanted right panel: top y=20..376, slanted left edge x0(y) from x=460 at y=20 to x=380 at y=376 */
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 360, 340, 240);
        fill_mask_rect(pm + 2 * np, W, H, 20, 412, 700, 800, 240);
        for (int y = 20; y < 376; y++) {
            int lx = 460 - ((y - 20) * 80) / 356;
            for (int x = lx; x < 700; x++) {
                int is_wall = (y < 24 || y >= 372 || x >= 696 || x < lx + 4);
                c.px[(size_t)y * (size_t)W + (size_t)x] = is_wall ? 14u : 250u;
                pm[1u * np + (size_t)y * (size_t)W + (size_t)x] = 240u;
            }
        }
        /* L-shaped 2-line footnote: Line 1 [100..350, 356..368], Line 2 [100..560, 378..390]
         * (`gb = 10 <= mhi = 12` so Lines 1 & 2 genuinely stack into ONE `4u` atom whose AABB
         * overlaps slanted Panel 1 [380..560, 356..376]!) */
        draw_synth_h_phrase(&c, 100, 356, 22, 8, 12, 3, 14, 0);
        draw_synth_h_phrase(&c, 100, 378, 41, 8, 12, 3, 14, 0);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int p1 = -1;
        for (int k = 0; k < 3; k++) if (rl.regions[k].y0 < 100 && rl.regions[k].x0 > 300) p1 = k;
        KP_CHECK(p1 >= 0);
        int slant_tot = 0, slant_lost = 0;
        for (int y = 356; y < 370; y++) {
            int lx = 460 - ((y - 20) * 80) / 356;
            for (int x = lx + 6; x < 556; x++) {
                slant_tot++;
                if (!region_owns_px(&rl, p1, x, y)) slant_lost++;
            }
        }
        KP_CHECK(slant_tot > 800);
        KP_CHECK_EQ(slant_lost, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AC: (a) `orient=0` deferral of 3-col x 6-row vertical Japanese note to `orient=1`;
     *       (b) Post-clear `snap_box[k]` + Pass-3 re-verification stops detached outer footer from
     *           anchoring to a trimmed foreign panel's stale pre-clear skirt! */
    {
        /* (a) 3-column x 6-row vertical Japanese gutter note (`bh_blk > bw_blk`, `nlines >= 3`) */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 300, 294, 800, 4, 215, 14);
        kp_canvas_draw_panel(&c, 384, 300, 700, 800, 4, 215, 14);
        /* 3 columns (x=310, 336, 362; width 16 each -> x=[310..378], gap_left=16, gap_right=6, gap_top=40!)
         * x 6 rows (y=300..404 -> bh=104 > bw=68) -> MUST defer from orient=0 to orient=1 -> 100% BR! */
        for (int col = 0; col < 3; col++) {
            int cx = 310 + col * 26;
            for (int row = 0; row < 6; row++) {
                int cy = 300 + row * 18;
                kp_canvas_fill_rect(&c, cx, cy, cx + 16, cy + 2, 14);
                kp_canvas_fill_rect(&c, cx, cy + 12, cx + 16, cy + 14, 14);
                kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 14, 14);
                kp_canvas_fill_rect(&c, cx + 14, cy, cx + 16, cy + 14, 14);
                kp_canvas_fill_rect(&c, cx + 7, cy, cx + 9, cy + 14, 14);
            }
        }
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 300, 294, 800, 240);
        fill_mask_rect(pm + 2 * np, W, H, 384, 300, 700, 800, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int br_i = -1, top_i = -1, bl_i = -1;
        for (int k = 0; k < 3; k++) {
            if (r1.regions[k].y0 < 100) top_i = k;
            else if (r1.regions[k].x0 < 100) bl_i = k;
            else br_i = k;
        }
        KP_CHECK(top_i >= 0 && bl_i >= 0 && br_i >= 0);
        int vn_ink = 0, vn_br = 0, vn_top = 0, vn_bl = 0;
        for (int y = 300; y < 406; y++) {
            for (int x = 308; x < 380; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                vn_ink++;
                if (region_owns_px(&r1, br_i, x, y)) vn_br++;
                if (region_owns_px(&r1, top_i, x, y)) vn_top++;
                if (region_owns_px(&r1, bl_i, x, y)) vn_bl++;
            }
        }
        KP_CHECK(vn_ink > 1000);
        KP_CHECK_EQ(vn_br, vn_ink);
        KP_CHECK_EQ(vn_top, 0);
        KP_CHECK_EQ(vn_bl, 0);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (b) Post-clear `snap_box[k]` + Pass-3 re-verification */
        const int W = 640, H = 1020; /* max_gap = 38 */
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 620, 300, 4, 215, 14);
        kp_canvas_draw_panel(&c, 10, 560, 210, 900, 4, 215, 14);
        kp_canvas_draw_panel(&c, 222, 560, 440, 900, 4, 215, 14);
        kp_canvas_draw_panel(&c, 452, 560, 630, 900, 4, 215, 14);
        kp_canvas_fill_rect(&c, 226, 896, 280, 900, 215); /* unsnapped Middle bottom wall */
        /* Note 1 [12..449, 904..944] owned by Left clears Middle's stale skirt [222..438, 904..944]! */
        draw_synth_h_phrase(&c, 12, 904, 40, 8, 10, 3, 14, 1);
        draw_synth_h_phrase(&c, 12, 918, 40, 8, 10, 3, 14, 0);
        draw_synth_h_phrase(&c, 12, 934, 40, 8, 10, 3, 14, 0);
        /* Detached outer footer at y=962..974 (62px > max_gap=38 below Middle wall y=900,
         * 18px <= 38 below stale pre-clear skirt y=944!) -> MUST stay 100% unowned! */
        draw_synth_h_phrase(&c, 250, 962, 14, 8, 12, 3, 14, 0);

        uint8_t *pm = (uint8_t *)calloc(4u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 620, 300, 240);
        fill_mask_rect(pm + 1 * np, W, H, 10, 560, 210, 900, 240);
        fill_mask_rect(pm + 2 * np, W, H, 222, 560, 440, 900, 240);
        fill_mask_rect(pm + 2 * np, W, H, 222, 904, 438, 944, 150); /* stale foreign skirt */
        fill_mask_rect(pm + 3 * np, W, H, 452, 560, 630, 900, 240);
        float confs[4] = { 0.95f, 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 4, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 4);
        int mid_i = -1;
        for (int k = 0; k < 4; k++)
            if (rl.regions[k].y0 > 400 && rl.regions[k].x0 >= 180 && rl.regions[k].x0 < 400) mid_i = k;
        KP_CHECK(mid_i >= 0);
        int f_ink = 0, f_own = 0;
        for (int y = 962; y < 974; y++) {
            for (int x = 250; x < 410; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                f_ink++;
                for (int k = 0; k < 4; k++) if (region_owns_px(&rl, k, x, y)) f_own++;
            }
        }
        KP_CHECK(f_ink > 200);
        KP_CHECK_EQ(f_own, 0);
        KP_CHECK(rl.regions[mid_i].y1 <= 904);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AD: ML `2u` text-box handoff safety & truncated-stump non-slicing:
     *   (a) `a2_detach_bi` MUST NOT split 2-line ML `2u` gutter footnote (`"OK"` trailer) OR vertical
     *       side-ruby/furigana where `pan_cnt == 0`;
     *   (b) `a2_promote_bi` MUST NOT steal overhanging interior `2u` text box out of Panel 0 when
     *       interior letters sit inside `pm >= 128` (`pan_cnt > 0`);
     *   (c) Truncated-stump reproducers: 4-char unboxed prefix continuing into (1) an
     *       unpromoted/undetached gutter `2u` box (true all-or-nothing `blk_had_skip`)
     *       and (2) a blocked panel-interior `2u` box (`kp_gn_line_continues_into_masked_phrase`,
     *) MUST NOT slice the prefix onto the opposite panel! */
    {
        /* (a1) 2-line ML `2u` gutter footnote (`"OK"` 2-char line 2 in white gutter, pan_cnt == 0) */
        const int W = 800, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 780, 380, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 422, 780, 820, 4, 215, 14);
        draw_synth_h_phrase(&c, 100, 385, 45, 8, 12, 3, 14, 1); /* Line 1: gap_up=5 */
        draw_synth_h_phrase(&c, 100, 403, 2, 8, 11, 3, 14, 0);  /* Line 2 "OK": gap_dn=8! */
        int tb[4] = { 96, 382, 600, 417 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 422, 780, 820, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 2);
        int top_i = (r1.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int ok_ink = 0, ok_top = 0, ok_bot = 0;
        for (int y = 403; y < 415; y++) {
            for (int x = 98; x < 124; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                ok_ink++;
                if (region_owns_px(&r1, top_i, x, y)) ok_top++;
                if (region_owns_px(&r1, bot_i, x, y)) ok_bot++;
            }
        }
        KP_CHECK(ok_ink > 40);
        KP_CHECK_EQ(ok_top, ok_ink);
        KP_CHECK_EQ(ok_bot, 0);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        int tb_m[4] = { W - tb[2], tb[1], W - tb[0], tb[3] };
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, tb_m, 1, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (a2) Vertical Japanese `2u` note + side ruby/furigana in white gutter (`pan_cnt == 0`) */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 334, 800, 4, 215, 14);
        kp_canvas_draw_panel(&c, 376, 20, 700, 800, 4, 215, 14);
        for (int i = 0; i < 14; i++) {
            int gy = 200 + i * 17;
            kp_canvas_fill_rect(&c, 342, gy, 358, gy + 2, 14);
            kp_canvas_fill_rect(&c, 342, gy + 12, 358, gy + 14, 14);
            kp_canvas_fill_rect(&c, 342, gy, 344, gy + 14, 14);
            kp_canvas_fill_rect(&c, 356, gy, 358, gy + 14, 14);
            kp_canvas_fill_rect(&c, 349, gy, 351, gy + 14, 14);
        }
        /* Side ruby/furigana [363..368, 240..280] strictly in white gutter closer to Right! */
        for (int i = 0; i < 4; i++) {
            int ry = 242 + i * 9;
            kp_canvas_fill_rect(&c, 363, ry, 368, ry + 5, 14);
            kp_canvas_fill_rect(&c, 365, ry + 1, 366, ry + 4, 255);
        }
        int tb[4] = { 339, 196, 371, 444 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 334, 800, 240);
        fill_mask_rect(pm + 1 * np, W, H, 376, 20, 700, 800, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        int main_l = 0, main_r = 0, ruby_l = 0, ruby_r = 0;
        for (int y = 200; y < 440; y++) {
            for (int x = 342; x < 358; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                if (region_owns_px(&rl, left_i, x, y)) main_l++;
                if (region_owns_px(&rl, right_i, x, y)) main_r++;
            }
            for (int x = 363; x < 368; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                if (region_owns_px(&rl, left_i, x, y)) ruby_l++;
                if (region_owns_px(&rl, right_i, x, y)) ruby_r++;
            }
        }
        KP_CHECK(main_l > 500 && ruby_l > 40);
        KP_CHECK_EQ(main_r, 0);
        KP_CHECK_EQ(ruby_r, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b) `a2_promote_bi` MUST NOT steal overhanging interior `2u` text box out of Panel 0 */
        const int W = 760, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 340, 700, 4, 215, 14);
        kp_canvas_fill_rect(&c, 336, 326, 340, 368, 255); /* open right neck of Panel 0 */
        kp_canvas_fill_rect(&c, 310, 330, 340, 360, 255); /* white interior text pocket inside Panel 0 */
        kp_canvas_draw_panel(&c, 360, 20, 740, 332, 4, 215, 14);  /* Panel 1 above protruding text */
        kp_canvas_draw_panel(&c, 360, 364, 740, 700, 4, 215, 14); /* Panel 2 below protruding text */
        /* Interior glyph inside Panel 0 [334..339, 341..351] spaced 16px (> ext=12, <= max_ch=23)
         * left of 12 protruding letters [355..484, 340..352]: bypasses masked-phrase continuation so
         * `a2_other_pan_cnt == 0` in `a2_promote_bi` is the SOLE guard blocking Panel 1 theft! */
        kp_canvas_fill_rect(&c, 334, 341, 339, 343, 14);
        kp_canvas_fill_rect(&c, 334, 349, 339, 351, 14);
        kp_canvas_fill_rect(&c, 334, 341, 336, 351, 14);
        draw_synth_h_phrase(&c, 355, 340, 12, 8, 12, 3, 14, 0);
        int tb[4] = { 332, 338, 488, 354 };
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 340, 700, 240);
        fill_mask_rect(pm + 1 * np, W, H, 360, 20, 740, 332, 240);
        fill_mask_rect(pm + 2 * np, W, H, 360, 364, 740, 700, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int p0 = -1;
        for (int k = 0; k < 3; k++) if (rl.regions[k].x0 < 100) p0 = k;
        KP_CHECK(p0 >= 0);
        int int_ink = 0, int_p0 = 0;
        for (int y = 340; y < 353; y++) {
            for (int x = 333; x < 340; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                int_ink++;
                if (region_owns_px(&rl, p0, x, y)) int_p0++;
            }
        }
        KP_CHECK(int_ink > 20);
        KP_CHECK_EQ(int_p0, int_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c1) Truncated-stump abort via `blk_had_skip`:
         *      4 unboxed prefix letters continuing into an unpromoted/undetached gutter `2u` box! */
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 700, 380, 4, 215, 14);
        /* Open-bottom Bot [100..260, 412..H] dead-centered at x=180 directly under prefix! */
        kp_canvas_fill_rect(&c, 100, 412, 260, H, 205);
        kp_canvas_fill_rect(&c, 100, 412, 260, 416, 14);
        kp_canvas_fill_rect(&c, 100, 412, 104, H, 14);
        kp_canvas_fill_rect(&c, 256, 412, 260, H, 14);
        /* Unboxed prefix [156..197, 384..396] (4 letters!) + boxed continuation [200..318, 384..396]
         * inside gutter `2u` box `tb` that ALSO holds a giant 2-line caption [200..318, 398..410] so maj < 75%! */
        draw_synth_h_phrase(&c, 156, 384, 15, 8, 12, 3, 14, 1);
        draw_synth_h_phrase(&c, 200, 398, 11, 8, 12, 3, 14, 0);
        int tb[4] = { 198, 382, 326, 411 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 100, 412, 260, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int pfx_ink = 0, pfx_top = 0, pfx_bot = 0;
        for (int y = 384; y < 397; y++) {
            for (int x = 155; x < 198; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                pfx_ink++;
                if (region_owns_px(&rl, top_i, x, y)) pfx_top++;
                if (region_owns_px(&rl, bot_i, x, y)) pfx_bot++;
            }
        }
        KP_CHECK(pfx_ink > 100);
        KP_CHECK_EQ(pfx_top, pfx_ink);
        KP_CHECK_EQ(pfx_bot, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c2) Truncated 4-char prefix continuing into blocked `1u` masked continuation
         *      (`kp_gn_line_continues_into_masked_phrase`) */
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 700, 380, 4, 215, 14);
        kp_canvas_fill_rect(&c, 100, 412, 260, H, 205);
        kp_canvas_fill_rect(&c, 100, 412, 260, 416, 14);
        kp_canvas_fill_rect(&c, 100, 412, 104, H, 14);
        kp_canvas_fill_rect(&c, 256, 412, 260, H, 14);
        /* Full phrase [156..318, 388..400] (gap_up=8 < gap_dn=12 so normal geo keeps prefix on Top,
         * while false Stage 3D contraction lets open-bleed centered Bot steal prefix!): continuation
         * [206..328] lies inside a `1u` bubble mask (`cc_blocked == 1`), while 4 unboxed prefix
         * letters [156..203] sit directly left (`ga=3 <= ext=12`)! */
        draw_synth_h_phrase(&c, 156, 388, 15, 8, 12, 3, 14, 1);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *bm = (uint8_t *)calloc(np, 1u);
        KP_CHECK(pm != NULL && bm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 100, 412, 260, H, 240);
        fill_mask_rect(bm, W, H, 205, 385, 330, 403, 240);
        float confs[2] = { 0.95f, 0.94f };
        float bconfs[1] = { 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, bm, bconfs, 1, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int pfx_ink = 0, pfx_top = 0, pfx_bot = 0;
        for (int y = 388; y < 401; y++) {
            for (int x = 155; x < 204; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                pfx_ink++;
                if (region_owns_px(&rl, top_i, x, y)) pfx_top++;
                if (region_owns_px(&rl, bot_i, x, y)) pfx_bot++;
            }
        }
        KP_CHECK(pfx_ink > 100);
        KP_CHECK_EQ(pfx_top, pfx_ink);
        KP_CHECK_EQ(pfx_bot, 0);
        kp_region_list_free(&rl); free(pm); free(bm); kp_canvas_free(&c);
    }

    /* 25AE: Staggered brickwork vine & mismatched column rejection + thin & cradling CJK radicals:
     *   (a1) 2px-gapped 13-petal staggered brickwork vine MUST NOT fuse columns;
     *   (a2) Incompatible `5x300` vs `18x70` columns MUST NOT fuse via `is_rad_col`;
     *   (b1) Thin `4px` (`< min_ch`) vertical left radical `亻` + `木` stays atomic;
     *   (b2) Interlocking cradling `辶` kanji (`80%` enclosed) stays 100% atomic! */
    {
        /* (a1) 2px-gapped 13-petal staggered brickwork vine (gb=2 <= max_ch/8 -> hits is_rad_col!) */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 345, 800, 4, 210, 14);
        kp_canvas_draw_panel(&c, 379, 20, 700, 800, 4, 215, 14);
        /* 13 staggered 14px-tall petals with 2px clean gap [361..363): each petal overlaps TWO
         * opposite-column petals by 50% >= 40% (staggered brickwork -> kp_gn_lines_are_staggered_vine!) */
        for (int pi = 0; pi < 13; pi++) {
            int py = 240 + pi * 7;
            if ((pi & 1) == 0) {
                int sx = ((pi & 2) == 0) ? 355 : 358;
                kp_canvas_fill_rect(&c, sx, py, sx + 2, py + 14, 14);
                kp_canvas_fill_rect(&c, 355, py + 1, 361, py + 3, 14);
            } else {
                int sx = ((pi & 2) == 0) ? 367 : 364;
                kp_canvas_fill_rect(&c, sx, py, sx + 2, py + 14, 14);
                kp_canvas_fill_rect(&c, 363, py + 11, 369, py + 13, 14);
            }
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 345, 800, 240);
        fill_mask_rect(pm + 1 * np, W, H, 379, 20, 700, 800, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        KP_CHECK(region_owns_px(&rl, left_i, 356, 244));
        KP_CHECK(!region_owns_px(&rl, right_i, 356, 244));
        KP_CHECK(region_owns_px(&rl, right_i, 368, 250));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (a2) Incompatible `5x300` col (`gap_l=7`) + `18x70` col (`gap_r=4`, `gb=2px`) */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 342, 800, 4, 210, 14);
        kp_canvas_draw_panel(&c, 371, 20, 700, 800, 4, 215, 14);
        /* Tall narrow 5px column x=[349..354], y=[150..450] (gap_left=7) */
        for (int i = 0; i < 20; i++) {
            int gy = 150 + i * 15;
            kp_canvas_fill_rect(&c, 349, gy, 354, gy + 2, 14);
            kp_canvas_fill_rect(&c, 349, gy + 10, 354, gy + 12, 14);
            kp_canvas_fill_rect(&c, 349, gy, 351, gy + 12, 14);
        }
        /* Short 11x16 column x=[356..367], y=[260..330] (`11 < 80%*16`, `gap_r=4`, `gb=2px`) */
        for (int i = 0; i < 4; i++) {
            int gy = 260 + i * 18;
            kp_canvas_fill_rect(&c, 356, gy, 367, gy + 2, 14);
            kp_canvas_fill_rect(&c, 356, gy + 14, 367, gy + 16, 14);
            kp_canvas_fill_rect(&c, 356, gy, 358, gy + 16, 14);
            kp_canvas_fill_rect(&c, 365, gy, 367, gy + 16, 14);
            kp_canvas_fill_rect(&c, 361, gy, 363, gy + 16, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 342, 800, 240);
        fill_mask_rect(pm + 1 * np, W, H, 371, 20, 700, 800, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        KP_CHECK(region_owns_px(&rl, left_i, 350, 151));
        KP_CHECK(!region_owns_px(&rl, right_i, 350, 151));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b1) Thin 4px (< min_ch=5) vertical left radical `亻` + `木` */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 338, 400, 4, 210, 14);
        kp_canvas_draw_panel(&c, 20, 420, 338, 800, 4, 210, 14);
        kp_canvas_draw_panel(&c, 368, 20, 700, 800, 4, 215, 14);
        for (int gi = 0; gi < 10; gi++) {
            int gy = 316 + gi * 17;
            /* Thin 4px left radical `亻` x=[344..348] (4 < min_ch=5 -> ROI satellite!) */
            kp_canvas_fill_rect(&c, 344, gy, 348, gy + 2, 14);
            kp_canvas_fill_rect(&c, 346, gy, 348, gy + 15, 14);
            /* 10px right radical `木` x=[351..361] (Left seam splits TL/BL so unbroken Right wins!) */
            kp_canvas_fill_rect(&c, 351, gy, 361, gy + 2, 14);
            kp_canvas_fill_rect(&c, 351, gy + 13, 361, gy + 15, 14);
            kp_canvas_fill_rect(&c, 355, gy, 357, gy + 15, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 338, 400, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 420, 338, 800, 240);
        fill_mask_rect(pm + 2 * np, W, H, 368, 20, 700, 800, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int right_i = -1;
        for (int k = 0; k < 3; k++) if (rl.regions[k].x0 > 300) right_i = k;
        KP_CHECK(right_i >= 0);
        int rad_ink = 0, rad_r = 0;
        for (int y = 316; y < 486; y++) {
            for (int x = 344; x < 349; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                rad_ink++;
                if (region_owns_px(&rl, right_i, x, y)) rad_r++;
            }
        }
        KP_CHECK(rad_ink > 250);
        KP_CHECK_EQ(rad_r, rad_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b2) Interlocking cradling `辶` kanji (`80%` enclosed inner component):
         *      Left panels end at x=341 (`gap_left=5 < gap_right=7`), so if Stage 3D fails to
         *      contract due to missing `enclosed`, Left shreds the kanji column across its seam! */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 341, 400, 4, 210, 14);
        kp_canvas_draw_panel(&c, 20, 420, 341, 800, 4, 210, 14);
        kp_canvas_draw_panel(&c, 369, 20, 700, 800, 4, 215, 14);
        for (int gi = 0; gi < 10; gi++) {
            int gy = 316 + gi * 17;
            if (gi != 3 && gi != 7) {
                /* Outer cradling L [346..362, gy..gy+15] + enclosed inner [351..362, gy..gy+11]! */
                kp_canvas_fill_rect(&c, 346, gy, 348, gy + 15, 14);
                kp_canvas_fill_rect(&c, 346, gy + 13, 362, gy + 15, 14);
                kp_canvas_fill_rect(&c, 351, gy, 362, gy + 2, 14);
                kp_canvas_fill_rect(&c, 351, gy + 9, 362, gy + 11, 14);
                kp_canvas_fill_rect(&c, 351, gy, 353, gy + 11, 14);
                kp_canvas_fill_rect(&c, 360, gy, 362, gy + 11, 14);
            } else {
                kp_canvas_fill_rect(&c, 346, gy, 362, gy + 2, 14);
                kp_canvas_fill_rect(&c, 346, gy + 13, 362, gy + 15, 14);
                kp_canvas_fill_rect(&c, 346, gy, 348, gy + 15, 14);
                kp_canvas_fill_rect(&c, 360, gy, 362, gy + 15, 14);
                kp_canvas_fill_rect(&c, 353, gy, 355, gy + 15, 14);
            }
        }
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 341, 400, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 420, 341, 800, 240);
        fill_mask_rect(pm + 2 * np, W, H, 369, 20, 700, 800, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int right_i = -1;
        for (int k = 0; k < 3; k++) if (rl.regions[k].x0 > 300) right_i = k;
        KP_CHECK(right_i >= 0);
        int k_ink = 0, k_r = 0;
        for (int y = 316; y < 486; y++) {
            for (int x = 345; x < 363; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                k_ink++;
                if (region_owns_px(&rl, right_i, x, y)) k_r++;
            }
        }
        KP_CHECK(k_ink > 1000);
        KP_CHECK_EQ(k_r, k_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AF: Channel honesty, decorative border rules, and dark-bg edge-strip ceiling:
     *   (a) `off==2` OOB MUST preserve row `H-1` `off1_ip` (`100% + 22% = 122% > 110%`);
     *   (b) Hollow `20x7` double-line border `[   ]` AND solid `13x7` dashed border MUST NOT contract
     *;
     *   (c) Dark-bg (`bg=0`) `78%` crisp white decorative strip MUST NOT contract! */
    {
        /* (a) `off==2` OOB `off1_ip` preservation */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 20, 20, 350, 796, 210);
        kp_canvas_fill_rect(&c, 20, 20, 350, 24, 14);
        kp_canvas_fill_rect(&c, 20, 20, 24, 796, 14);
        kp_canvas_fill_rect(&c, 370, 20, 700, 796, 210);
        kp_canvas_fill_rect(&c, 370, 20, 700, 24, 14);
        kp_canvas_fill_rect(&c, 696, 20, 700, 796, 14);
        draw_synth_h_phrase(&c, 300, 805, 16, 8, 14, 4, 14, 0);
        /* 15% gray AA on row H-1 (y=819) so `clean < 88%`, forcing `off==2` OOB branch! */
        for (int x = 350; x < 380; x++) c.px[(size_t)819 * (size_t)W + (size_t)x] = 180u;
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        /* 100% `in_panel` above y=805 (Left [20..350], Right [350..700]) AND 22% `in_panel` on row H-1! */
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 350, 805, 240);
        fill_mask_rect(pm + 1 * np, W, H, 350, 20, 700, 805, 240);
        fill_mask_rect(pm + 0 * np, W, H, 290, 818, 344, H, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        int n_l = 0, n_r = 0;
        for (int y = 805; y < 819; y++) {
            for (int x = 300; x < 495; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                if (region_owns_px(&rl, left_i, x, y)) n_l++;
                if (region_owns_px(&rl, right_i, x, y)) n_r++;
            }
        }
        KP_CHECK(n_l > 50 && n_r > 50);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    for (int sub = 0; sub < 2; sub++) {
        /* (b) sub=0: hollow 20x7 double-line border `[   ]`; sub=1: solid 13x7 dashed border */
        const int W = 700, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 160, 20, 540, 340, 4, 210, 14);
        kp_canvas_draw_panel(&c, 20, 366, 680, 700, 4, 210, 14);
        for (int d = 0; d < 6; d++) {
            if (sub == 0) {
                int bx = 265 + d * 28;
                kp_canvas_fill_rect(&c, bx, 350, bx + 20, 352, 14);
                kp_canvas_fill_rect(&c, bx, 355, bx + 20, 357, 14);
                kp_canvas_fill_rect(&c, bx, 350, bx + 2, 357, 14);
                kp_canvas_fill_rect(&c, bx + 18, 350, bx + 20, 357, 14);
            } else {
                int bx = 285 + d * 20;
                kp_canvas_fill_rect(&c, bx, 350, bx + 13, 357, 14);
            }
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 160, 20, 540, 340, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 366, 680, 700, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int px_x = (sub == 0) ? 266 : 290;
        KP_CHECK(region_owns_px(&rl, bot_i, px_x, 351));
        KP_CHECK(!region_owns_px(&rl, top_i, px_x, 351));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c) Dark-bg `78.1%` crisp white decorative strip */
        const int W = 700, H = 720;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 0);
        kp_canvas_draw_panel(&c, 160, 20, 540, 340, 4, 45, 240);
        kp_canvas_draw_panel(&c, 20, 373, 680, 700, 4, 45, 240);
        /* 10 square `14x14` white blocks with `3x11` dark slit (83.2% per-CC < 85% solid block,
         * `la == lb == 14` so NOT `rule_cnt`, overall `tot_area / (len_a*len_b) = 78.1% >= 75%`!) */
        for (int d = 0; d < 10; d++) {
            int bx = 275 + d * 15;
            kp_canvas_fill_rect(&c, bx, 350, bx + 14, 364, 245);
            kp_canvas_fill_rect(&c, bx + 5, 352, bx + 8, 363, 0);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 160, 20, 540, 340, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 373, 680, 700, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 0, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        KP_CHECK(region_owns_px(&rl, bot_i, 277, 355));
        KP_CHECK(!region_owns_px(&rl, top_i, 277, 355));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AG: Exact-D1 suffix-max `kp_gn_lines_are_staggered_vine` + close 2-line footnote preservation:
     *   (a) Wide enclosing CC + nested narrow CC inside tightly abutting parallel lines MUST produce
     *       bit-exact D1 horizontal mirror equivariance;
     *   (b) Genuine close-spaced 2-line 10px footnote (`gb=2, span_b=22 <= max_ch`) with 2 touching-letter
     *       pairs per line MUST stack atomically onto Top (NOT split by staggered-vine detector)! */
    {
        /* (a) Nested wide+narrow CCs in tightly abutting parallel lines -> exact D1 mirror */
        const int W = 800, H = 800;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 40, 760, 375, 4, 190, 15);
        /* Open-bottom Bot [40..760, 408..800] (gap_up=4 to Line 1 == gap_dn=4 to Line 2!):
         * merging vs splitting directly flips Line 2 between Top & Bot -> */
        kp_canvas_fill_rect(&c, 40, 408, 760, 800, 190);
        kp_canvas_fill_rect(&c, 40, 408, 760, 412, 15);
        /* Line 1 (y=[379..390), m1=4): 4 glyphs; Line 2 (y=[392..404), gb=2, m2=5): 4 staggered glyphs
         * PLUS narrow enclosed glyph [241..246) inside wide hollow-C [236..258)!
         * Exact suffix-max gives multi1=2 (>= 3/2) & multi2=2 (>= 4/2) in BOTH original & mirror,
         * whereas naive `a21 <= a10` early-break diverges orig (1 atom) vs mirror (2 atoms)! */
        int l1x[4][2] = { {180, 194}, {196, 212}, {214, 230}, {248, 268} };
        for (int i = 0; i < 4; i++) {
            int x0 = l1x[i][0], x1 = l1x[i][1];
            kp_canvas_fill_rect(&c, x0, 379, x0 + 2, 390, 15);
            kp_canvas_fill_rect(&c, x1 - 2, 379, x1, 390, 15);
            kp_canvas_fill_rect(&c, x0, 384, x1, 386, 15);
        }
        int l2x[3][2] = { {186, 204}, {205, 221}, {259, 274} };
        for (int i = 0; i < 3; i++) {
            int x0 = l2x[i][0], x1 = l2x[i][1];
            kp_canvas_fill_rect(&c, x0, 392, x0 + 2, 404, 15);
            kp_canvas_fill_rect(&c, x1 - 2, 392, x1, 404, 15);
            kp_canvas_fill_rect(&c, x0, 398, x1, 400, 15);
        }
        /* Wide hollow-C [236..258, 392..404) enclosing narrow glyph [241..246, 395..401)! */
        kp_canvas_fill_rect(&c, 236, 392, 258, 394, 15);
        kp_canvas_fill_rect(&c, 236, 402, 258, 404, 15);
        kp_canvas_fill_rect(&c, 236, 392, 238, 404, 15);
        kp_canvas_fill_rect(&c, 241, 395, 243, 401, 15);
        kp_canvas_fill_rect(&c, 244, 395, 246, 401, 15);
        kp_canvas_fill_rect(&c, 241, 398, 246, 400, 15);

        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 40, 760, 375, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 408, 760, 800, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (b) Genuine close-spaced 2-line 10px footnote with 2 touching-letter pairs/line */
        const int W = 720, H = 800;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 700, 340, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 372, 700, 780, 4, 215, 14);
        for (int i = 0; i < 2; i++) {
            int px = 200 + i * 20;
            draw_synth_h_phrase(&c, px, 346, 2, 8, 10, 1, 14, 0);
            kp_canvas_fill_rect(&c, px, 354, px + 17, 356, 14);
        }
        draw_synth_h_phrase(&c, 240, 346, 4, 7, 10, 3, 14, 0);
        draw_synth_h_phrase(&c, 200, 358, 4, 7, 10, 3, 14, 0);
        for (int i = 0; i < 2; i++) {
            int px = 240 + i * 20;
            draw_synth_h_phrase(&c, px, 358, 2, 8, 10, 1, 14, 0);
            kp_canvas_fill_rect(&c, px, 366, px + 17, 368, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 340, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 372, 700, 780, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int l2_ink = 0, l2_top = 0, l2_bot = 0;
        for (int y = 358; y < 368; y++) {
            for (int x = 200; x < 280; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                l2_ink++;
                if (region_owns_px(&rl, top_i, x, y)) l2_top++;
                if (region_owns_px(&rl, bot_i, x, y)) l2_bot++;
            }
        }
        KP_CHECK(l2_ink > 200);
        KP_CHECK_EQ(l2_top, l2_ink);
        KP_CHECK_EQ(l2_bot, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AH: Gestalt proximity `orient=0` deferral + Pass-2/3 `pm_cnt`, severed-shard pruning & full re-verify:
     *   (a) Narrow 4-line wrapped horizontal footnote (`bh > bw`, `avg_gx <= avg_gy`) in horizontal gutter
     *       `gap_up=4` below Right-Top vs `gap_left=28` from Left MUST stay `4u` on Right-Top;
     *   (b) Pass-2 `pm_cnt` decrement prevents ghost occlusion in Pass 3;
     *   (c) Severed non-artwork skirt shard pruning frees detached Note 3 in 3-note cascade;
     *   (d) Pass-3 full-note re-verification switches Note 2 when trimmed gap `36 <= max_gap=38`! */
    {
        /* (a) 4-line narrow horizontal footnote (`bw=45, bh=60`, `gx=3 < gy=4`) stays `4u` */
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 220, 820, 4, 215, 14);
        kp_canvas_draw_panel(&c, 240, 20, 700, 340, 4, 215, 14);
        kp_canvas_draw_panel(&c, 240, 420, 700, 820, 4, 215, 14);
        for (int ln = 0; ln < 4; ln++) draw_synth_h_phrase(&c, 248, 344 + ln * 16, 4, 9, 12, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 220, 820, 240);
        fill_mask_rect(pm + 1 * np, W, H, 240, 20, 700, 340, 240);
        fill_mask_rect(pm + 2 * np, W, H, 240, 420, 700, 820, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t r1 = {0}, r2 = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
        KP_CHECK_EQ(r1.count, 3);
        int rt_i = -1, left_i = -1;
        for (int k = 0; k < 3; k++) {
            if (r1.regions[k].x0 < 100) left_i = k;
            else if (r1.regions[k].y0 < 100) rt_i = k;
        }
        KP_CHECK(rt_i >= 0 && left_i >= 0);
        int fn_ink = 0, fn_rt = 0, fn_l = 0;
        for (int y = 344; y < 406; y++) {
            for (int x = 248; x < 296; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                fn_ink++;
                if (region_owns_px(&r1, rt_i, x, y)) fn_rt++;
                if (region_owns_px(&r1, left_i, x, y)) fn_l++;
            }
        }
        KP_CHECK(fn_ink > 700);
        KP_CHECK_EQ(fn_rt, fn_ink);
        KP_CHECK_EQ(fn_l, 0);
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm_m != NULL);
        for (int k = 0; k < 3; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        KP_CHECK_EQ(kp_segment_ml_masks_u8(cm.px, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
        assert_d1_region_lists_exact(&r1, &r2, W, H);
        kp_region_list_free(&r1); kp_region_list_free(&r2);
        free(pm); free(pm_m); kp_canvas_free(&c); kp_canvas_free(&cm);
    }
    {
        /* (b) Pass-2 `pm_cnt` decrement prevents ghost occlusion of true owner in Pass 3 */
        const int W = 800, H = 800; /* max_gap = 48 */
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 240, 316, 310, 4, 185, 15);  /* P0: Left (0% x-overlap w/ Note 2, closer geo!) */
        kp_canvas_draw_panel(&c, 40, 440, 760, 760, 4, 185, 15);  /* P1: Bottom (+ 3-row pm=200 leaked skirt!) */
        kp_canvas_draw_panel(&c, 318, 332, 500, 400, 4, 185, 15); /* P2: Middle (TRUE owner of Note 1 & Note 2!) */
        /* Note 1 (2-line stacked note owned by P2): y=[298..310) & y=[318..330), x=[318..474] */
        draw_synth_h_phrase(&c, 318, 298, 9, 12, 12, 6, 15, 0);
        draw_synth_h_phrase(&c, 318, 318, 9, 12, 12, 6, 15, 0);
        /* Note 2 (4-glyph note above Note 1): y=[281..288), x=[320..371] -> gap to P2 = 44 <= 48! */
        draw_synth_h_phrase(&c, 320, 281, 4, 9, 7, 5, 15, 0);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 240, 316, 310, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 440, 760, 760, 240);
        fill_mask_rect(pm + 1 * np, W, H, 320, 312, 470, 315, 200); /* 3-row pm=200 skirt in Note 1 gap -> pm_cnt=1! */
        fill_mask_rect(pm + 2 * np, W, H, 318, 332, 500, 400, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int p2_i = -1;
        for (int k = 0; k < 3; k++) if (region_owns_px(&rl, k, 410, 366)) p2_i = k;
        KP_CHECK(p2_i >= 0);
        int n2_ink = 0, n2_p2 = 0;
        for (int y = 281; y < 288; y++) {
            for (int x = 320; x < 372; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n2_ink++;
                if (region_owns_px(&rl, p2_i, x, y)) n2_p2++;
            }
        }
        KP_CHECK(n2_ink > 100);
        KP_CHECK_EQ(n2_p2, n2_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c) Severed non-artwork skirt shard pruning frees detached Note 3 in 3-note cascade */
        const int W = 640, H = 1040;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 10, 400, 210, 860, 4, 215, 14);
        kp_canvas_draw_panel(&c, 222, 400, 440, 860, 4, 215, 14);
        kp_canvas_fill_rect(&c, 226, 856, 300, 860, 215);
        kp_canvas_draw_panel(&c, 460, 400, 630, 860, 4, 215, 14);
        draw_synth_h_phrase(&c, 12, 864, 40, 8, 8, 3, 14, 0);
        draw_synth_h_phrase(&c, 12, 874, 40, 8, 8, 3, 14, 0);
        draw_synth_h_phrase(&c, 250, 896, 14, 8, 10, 3, 14, 0);
        draw_synth_h_phrase(&c, 250, 936, 14, 8, 10, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 10, 400, 210, 860, 240);
        fill_mask_rect(pm + 1 * np, W, H, 222, 400, 440, 860, 240);
        fill_mask_rect(pm + 1 * np, W, H, 222, 860, 440, 906, 150);
        fill_mask_rect(pm + 2 * np, W, H, 460, 400, 630, 860, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int n3_ink = 0, n3_own = 0;
        for (int y = 936; y < 946; y++) {
            for (int x = 250; x < 401; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n3_ink++;
                for (int k = 0; k < 3; k++) if (region_owns_px(&rl, k, x, y)) n3_own++;
            }
        }
        KP_CHECK(n3_ink > 200);
        KP_CHECK_EQ(n3_own, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (d) Pass-3 full-note re-verification switches Note 2 when trimmed gap 36 <= max_gap=38 */
        const int W = 640, H = 1040;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 10, 400, 210, 880, 4, 215, 14);
        kp_canvas_draw_panel(&c, 222, 400, 440, 880, 4, 215, 14);
        kp_canvas_fill_rect(&c, 226, 876, 300, 880, 215);
        kp_canvas_draw_panel(&c, 222, 938, 440, 1030, 4, 215, 14);
        draw_synth_h_phrase(&c, 12, 884, 40, 8, 8, 3, 14, 0);
        draw_synth_h_phrase(&c, 12, 894, 40, 8, 8, 3, 14, 0);
        draw_synth_h_phrase(&c, 250, 916, 14, 8, 10, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 10, 400, 210, 880, 240);
        fill_mask_rect(pm + 1 * np, W, H, 222, 400, 440, 880, 240);
        fill_mask_rect(pm + 1 * np, W, H, 222, 880, 440, 902, 150);
        fill_mask_rect(pm + 2 * np, W, H, 222, 938, 440, 1030, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int bot_i = -1, mid_i = -1;
        for (int k = 0; k < 3; k++) {
            if (region_owns_px(&rl, k, 330, 980)) bot_i = k;
            else if (region_owns_px(&rl, k, 330, 600)) mid_i = k;
        }
        KP_CHECK(bot_i >= 0 && mid_i >= 0);
        int n2_ink = 0, n2_bot = 0, n2_mid = 0;
        for (int y = 916; y < 926; y++) {
            for (int x = 250; x < 401; x++) {
                if (c.px[(size_t)y * (size_t)W + (size_t)x] >= 145u) continue;
                n2_ink++;
                if (region_owns_px(&rl, bot_i, x, y)) n2_bot++;
                if (region_owns_px(&rl, mid_i, x, y)) n2_mid++;
            }
        }
        KP_CHECK(n2_ink > 200);
        KP_CHECK_EQ(n2_bot, n2_ink);
        KP_CHECK_EQ(n2_mid, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AI: (a) Inter-line panel-wing barrier protects concave/slanted panel interior & shaded art
     *           protruding into a 2-line footnote's gap;
     *       (b) `a2_detach_bi` requires confident `pm >= 160` so sloppy `pm=150` gutter skirts never
     *           bisect a genuine 2-line ML `2u` footnote! */
    {
        /* (a) Concave white-interior panel wing + shaded art protruding 38% into inter-line gap */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 700, 336, 4, 215, 14);
        kp_canvas_fill_rect(&c, 530, 350, 700, 800, 250);
        kp_canvas_fill_rect(&c, 530, 796, 700, 800, 14);
        kp_canvas_fill_rect(&c, 696, 350, 700, 800, 14);
        kp_canvas_fill_rect(&c, 360, 355, 530, 367, 250);
        kp_canvas_fill_rect(&c, 380, 357, 440, 365, 175);
        draw_synth_h_phrase(&c, 100, 340, 38, 8, 14, 3, 14, 0);
        draw_synth_h_phrase(&c, 100, 368, 38, 8, 14, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 336, 240);
        fill_mask_rect(pm + 1 * np, W, H, 530, 350, 700, 800, 240);
        fill_mask_rect(pm + 1 * np, W, H, 360, 355, 530, 367, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int p1 = (rl.regions[0].y0 < 100) ? 1 : 0;
        int wing_lost = 0, art_lost = 0;
        for (int y = 355; y < 367; y++) {
            for (int x = 360; x < 518; x++) {
                if (!region_owns_px(&rl, p1, x, y)) {
                    wing_lost++;
                    if (x >= 380 && x < 440 && y >= 357 && y < 365) art_lost++;
                }
            }
        }
        KP_CHECK_EQ(wing_lost, 0);
        KP_CHECK_EQ(art_lost, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (a2) Right-half concave wing (`u_lo=370 > s=355`) + clean white-gutter 2-line footnote +
         *      5px-tall 46%-wide concave wing with exact D1 mirror checks */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        /* Sub-case 1: Right-half 12px 65%-wide concave wing + exact D1 mirror */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 700, 336, 4, 215, 14);
            kp_canvas_fill_rect(&c, 620, 350, 700, 800, 250);
            kp_canvas_fill_rect(&c, 620, 796, 700, 800, 14);
            kp_canvas_fill_rect(&c, 696, 350, 700, 800, 14);
            kp_canvas_fill_rect(&c, 460, 355, 620, 367, 250);
            draw_synth_h_phrase(&c, 370, 340, 22, 8, 14, 3, 14, 0);
            draw_synth_h_phrase(&c, 370, 368, 22, 8, 14, 3, 14, 0);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            uint8_t *img_m = (uint8_t *)malloc(np);
            uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL && img_m != NULL && pm_m != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 336, 240);
            fill_mask_rect(pm + 1 * np, W, H, 620, 350, 700, 800, 240);
            fill_mask_rect(pm + 1 * np, W, H, 460, 355, 620, 367, 240);
            mirror_masks_x(c.px, img_m, 1, W, H);
            mirror_masks_x(pm, pm_m, 2, W, H);
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(img_m, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
            KP_CHECK_EQ(r1.count, 2);
            KP_CHECK_EQ(r2.count, 2);
            int p1 = (r1.regions[0].y0 < 100) ? 1 : 0;
            int p1m = (r2.regions[0].y0 < 100) ? 1 : 0;
            int lost1 = 0, lost2 = 0;
            for (int y = 355; y < 367; y++) {
                for (int x = 460; x < 615; x++) {
                    if (!region_owns_px(&r1, p1, x, y)) lost1++;
                    if (!region_owns_px(&r2, p1m, W - 1 - x, y)) lost2++;
                }
            }
            KP_CHECK_EQ(lost1, 0);
            KP_CHECK_EQ(lost2, 0);
            int d1_diff = 0;
            for (int k = 0; k < 2; k++) {
                const kp_region_t *a = &r1.regions[k], *b = &r2.regions[k];
                KP_CHECK(b->x0 == W - a->x1 && b->x1 == W - a->x0 && b->y0 == a->y0 && b->y1 == a->y1);
                for (int y = a->y0; y < a->y1; y++)
                    for (int x = a->x0; x < a->x1; x++)
                        if (region_owns_px(&r1, k, x, y) != region_owns_px(&r2, k, W - 1 - x, y)) d1_diff++;
            }
            KP_CHECK_EQ(d1_diff, 0);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(img_m); free(pm_m); kp_canvas_free(&c);
        }
        /* Sub-case 2: Clean white-gutter 2-line footnote + tall side panel -> atomic & exact D1 */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 360, 196, 4, 215, 14);
            kp_canvas_fill_rect(&c, 20, 238, 360, H, 215);
            kp_canvas_fill_rect(&c, 20, 238, 360, 242, 14);
            kp_canvas_fill_rect(&c, 20, 238, 24, H, 14);
            kp_canvas_fill_rect(&c, 356, 238, 360, H, 14);
            kp_canvas_draw_panel(&c, 530, 20, 700, 800, 4, 215, 14);
            draw_synth_h_phrase(&c, 100, 200, 22, 8, 12, 3, 14, 0);
            draw_synth_h_phrase(&c, 100, 222, 22, 8, 12, 3, 14, 0);
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            uint8_t *img_m = (uint8_t *)malloc(np);
            uint8_t *pm_m = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL && img_m != NULL && pm_m != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 360, 196, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 238, 360, H, 240);
            fill_mask_rect(pm + 2 * np, W, H, 530, 20, 700, 800, 240);
            mirror_masks_x(c.px, img_m, 1, W, H);
            mirror_masks_x(pm, pm_m, 3, W, H);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(img_m, W, H, pm_m, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
            KP_CHECK_EQ(r1.count, 3);
            KP_CHECK_EQ(r2.count, 3);
            int tl1 = -1, bl1 = -1, tr2 = -1, br2 = -1;
            for (int k = 0; k < 3; k++) {
                if (region_owns_px(&r1, k, 100, 100)) tl1 = k;
                if (region_owns_px(&r1, k, 100, 500)) bl1 = k;
                if (region_owns_px(&r2, k, 620, 100)) tr2 = k;
                if (region_owns_px(&r2, k, 620, 500)) br2 = k;
            }
            KP_CHECK(tl1 >= 0 && bl1 >= 0 && tr2 >= 0 && br2 >= 0);
            int l2_tl1 = 0, l2_bl1 = 0, l2_tr2 = 0, l2_br2 = 0;
            for (int y = 222; y < 234; y++) {
                for (int x = 100; x < 340; x++) {
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&r1, tl1, x, y)) l2_tl1++;
                        if (region_owns_px(&r1, bl1, x, y)) l2_bl1++;
                        if (region_owns_px(&r2, tr2, W - 1 - x, y)) l2_tr2++;
                        if (region_owns_px(&r2, br2, W - 1 - x, y)) l2_br2++;
                    }
                }
            }
            KP_CHECK(l2_tl1 > 700 && l2_bl1 == 0);
            KP_CHECK_EQ(l2_tr2, l2_tl1);
            KP_CHECK_EQ(l2_br2, 0);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(img_m); free(pm_m); kp_canvas_free(&c);
        }
        /* Sub-case 3: 5px-tall 46%-wide concave panel wing */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 700, 96, 4, 215, 14);
            kp_canvas_fill_rect(&c, 540, 110, 700, 800, 250);
            kp_canvas_fill_rect(&c, 540, 796, 700, 800, 14);
            kp_canvas_fill_rect(&c, 696, 110, 700, 800, 14);
            kp_canvas_fill_rect(&c, 350, 117, 540, 122, 250);
            draw_synth_h_phrase(&c, 130, 100, 38, 8, 14, 3, 14, 0);
            draw_synth_h_phrase(&c, 130, 125, 38, 8, 14, 3, 14, 0);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 96, 240);
            fill_mask_rect(pm + 1 * np, W, H, 540, 110, 700, 800, 240);
            fill_mask_rect(pm + 1 * np, W, H, 350, 117, 540, 122, 240);
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 2);
            int p1 = (rl.regions[0].y0 < 80) ? 1 : 0;
            int lost = 0;
            for (int y = 117; y < 122; y++)
                for (int x = 350; x < 540; x++)
                    if (!region_owns_px(&rl, p1, x, y)) lost++;
            KP_CHECK_EQ(lost, 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
        /* Sub-case 4: orient=1 vertical concave wing + exact D1 mirror */
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 326, 800, 4, 215, 14);
            kp_canvas_fill_rect(&c, 376, 20, 700, 800, 250);
            kp_canvas_fill_rect(&c, 696, 20, 700, 800, 14);
            kp_canvas_fill_rect(&c, 376, 796, 700, 800, 14);
            kp_canvas_fill_rect(&c, 347, 320, 376, 520, 250);
            kp_canvas_fill_rect(&c, 349, 360, 355, 450, 175);
            for (int col = 0; col < 2; col++) {
                int cx = (col == 0) ? 330 : 360;
                for (int r = 0; r < 22; r++) {
                    int cy = 120 + r * 18;
                    kp_canvas_fill_rect(&c, cx, cy, cx + 14, cy + 2, 14);
                    kp_canvas_fill_rect(&c, cx, cy + 12, cx + 14, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx + 12, cy, cx + 14, cy + 14, 14);
                }
            }
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            uint8_t *img_m = (uint8_t *)malloc(np);
            uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm && img_m && pm_m);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 326, 800, 240);
            fill_mask_rect(pm + 1 * np, W, H, 376, 20, 700, 800, 240);
            fill_mask_rect(pm + 1 * np, W, H, 347, 320, 376, 520, 240);
            mirror_masks_x(c.px, img_m, 1, W, H);
            mirror_masks_x(pm, pm_m, 2, W, H);
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t r1 = {0}, r2 = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &r1), 0);
            KP_CHECK_EQ(kp_segment_ml_masks_u8(img_m, W, H, pm_m, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 0, &r2), 0);
            KP_CHECK_EQ(r1.count, 2);
            KP_CHECK_EQ(r2.count, 2);
            int pr = (r1.regions[0].x0 > 200) ? 0 : 1;
            int lost = 0, d1_diff = 0;
            for (int y = 320; y < 520; y++)
                for (int x = 347; x < 357; x++)
                    if (!region_owns_px(&r1, pr, x, y)) lost++;
            for (int k = 0; k < 2; k++) {
                const kp_region_t *a = &r1.regions[k], *b = &r2.regions[k];
                KP_CHECK(b->x0 == W - a->x1 && b->x1 == W - a->x0 && b->y0 == a->y0 && b->y1 == a->y1);
                for (int y = a->y0; y < a->y1; y++)
                    for (int x = a->x0; x < a->x1; x++)
                        if (region_owns_px(&r1, k, x, y) != region_owns_px(&r2, k, W - 1 - x, y)) d1_diff++;
            }
            KP_CHECK_EQ(lost, 0);
            KP_CHECK_EQ(d1_diff, 0);
            kp_region_list_free(&r1); kp_region_list_free(&r2);
            free(pm); free(img_m); free(pm_m); kp_canvas_free(&c);
        }
        /* Sub-case 5: Narrow 70px (11.7% < 15%) wing on 591px note & slanted 45-deg wing */
        {
            const int W2 = 760;
            size_t np2 = (size_t)W2 * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W2, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 740, 336, 4, 215, 14);
            kp_canvas_fill_rect(&c, 640, 350, 740, 800, 250);
            kp_canvas_fill_rect(&c, 640, 796, 740, 800, 14);
            kp_canvas_fill_rect(&c, 736, 350, 740, 800, 14);
            kp_canvas_fill_rect(&c, 570, 355, 640, 367, 250);
            kp_canvas_fill_rect(&c, 580, 357, 630, 365, 175);
            draw_synth_h_phrase(&c, 40, 340, 54, 8, 14, 3, 14, 0);
            draw_synth_h_phrase(&c, 40, 368, 54, 8, 14, 3, 14, 0);
            uint8_t *pm = (uint8_t *)calloc(2u * np2, 1u);
            uint8_t *ink = (uint8_t *)malloc(np2);
            int32_t *aid = (int32_t *)calloc(np2, sizeof(int32_t));
            uint8_t *ak = (uint8_t *)calloc(1024, 1u);
            int32_t *si32 = (int32_t *)malloc(np2 * sizeof(int32_t));
            uint8_t *sa = (uint8_t *)malloc(np2);
            uint8_t *sb = (uint8_t *)malloc(np2);
            KP_CHECK(pm && ink && aid && ak && si32 && sa && sb);
            fill_mask_rect(pm + 0 * np2, W2, H, 20, 20, 740, 336, 240);
            fill_mask_rect(pm + 1 * np2, W2, H, 640, 350, 740, 800, 240);
            fill_mask_rect(pm + 1 * np2, W2, H, 570, 355, 640, 367, 240);
            for (size_t i = 0; i < np2; i++) ink[i] = (c.px[i] < 220u);
            kp_spmask_t p[2];
            for (int k = 0; k < 2; k++) {
                p[k].pm = pm + (size_t)k * np2; p[k].box = kp_sbox_mk(0, 0, W2, H); p[k].nz_box = kp_sbox_mk(0, 0, W2, H);
            }
            int na = 0;
            KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(c.px, ink, 0, W2, H, 1, p, 2, aid, ak, 1024, &na, si32, sa, sb), 0);
            KP_CHECK_EQ(na, 2);
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W2, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W2, H, 255, 1, &rl), 0);
            int p1 = (rl.regions[0].y0 < 100) ? 1 : 0;
            int art_lost = 0;
            for (int y = 357; y < 365; y++)
                for (int x = 580; x < 630; x++)
                    if (!region_owns_px(&rl, p1, x, y)) art_lost++;
            KP_CHECK_EQ(art_lost, 0);
            kp_region_list_free(&rl);
            free(pm); free(ink); free(aid); free(ak); free(si32); free(sa); free(sb); kp_canvas_free(&c);
        }
    }
    {
        /* (b) 2-line ML `2u` footnote under sloppy `pm=150` Bot skirt over Line 2 `"OK"` */
        const int W = 800, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 780, 380, 4, 215, 14);
        kp_canvas_fill_rect(&c, 20, 420, 780, 820, 215);
        kp_canvas_fill_rect(&c, 20, 420, 24, 820, 14);
        kp_canvas_fill_rect(&c, 776, 420, 780, 820, 14);
        kp_canvas_fill_rect(&c, 20, 816, 780, 820, 14);
        draw_synth_h_phrase(&c, 100, 385, 45, 8, 12, 3, 14, 0);
        draw_synth_h_phrase(&c, 100, 403, 2, 8, 11, 3, 14, 0);
        int tb[4] = { 96, 382, 600, 417 };
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 402, 780, 820, 150);
        fill_mask_rect(pm + 1 * np, W, H, 20, 420, 780, 820, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int l1_top = 0, l1_bot = 0, l2_top = 0, l2_bot = 0;
        for (int y = 385; y < 397; y++)
            for (int x = 100; x < 595; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    if (region_owns_px(&rl, top_i, x, y)) l1_top++;
                    if (region_owns_px(&rl, bot_i, x, y)) l1_bot++;
                }
        for (int y = 403; y < 414; y++)
            for (int x = 100; x < 122; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    if (region_owns_px(&rl, top_i, x, y)) l2_top++;
                    if (region_owns_px(&rl, bot_i, x, y)) l2_bot++;
                }
        KP_CHECK((l1_top > 0 && l1_bot == 0 && l2_top > 40 && l2_bot == 0)
              || (l1_bot > 0 && l1_top == 0 && l2_bot > 40 && l2_top == 0));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AJ: 3-pass halo `in_panel` borderless-art guard, satellite `(ga, gb)` ranking, and
     *       vertical hollow `[||]` / solid square / barcode / single-art-CC controls:
     *   (a) 3-pass halo MUST NOT march into adjacent borderless shaded panel `g=175, pm=240`;
     *   (b) Thin `4px` `亻` radical with `ga == 0` MUST attach to closer Col 2 (`gb=2`) over taller Col 1 (`gb=4`);
     *   (c) Vertical hollow `7x20` `[||]` border, `7x7` solid squares, `10x16` barcode bars MUST reject,
     *       while a real 22-char note 8px from a single isolated interior art CC MUST stay contracted! */
    {
        /* (a) 3-pass halo MUST NOT march onto a 1px faint interior panel hair (`y=384, g=175, pm=240`)
         *     past a white sky strip `y=383` via a `y=385` AA bridge */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 60, 20, 660, 383, 175);
        kp_canvas_fill_rect(&c, 60, 384, 660, 385, 175); /* 1px thin interior panel line below 1px white sky y=383 */
        kp_canvas_fill_rect(&c, 60, 20, 660, 24, 14);
        kp_canvas_fill_rect(&c, 60, 20, 64, 385, 14);
        kp_canvas_fill_rect(&c, 656, 20, 660, 385, 14);
        kp_canvas_fill_rect(&c, 60, 404, 380, H, 205);
        kp_canvas_fill_rect(&c, 60, 404, 380, 408, 14);
        kp_canvas_fill_rect(&c, 60, 404, 64, H, 14);
        kp_canvas_fill_rect(&c, 376, 404, 380, H, 14);
        draw_synth_h_phrase(&c, 156, 386, 11, 8, 12, 3, 14, 0);
        for (int gi = 0; gi < 11; gi++) c.px[(size_t)385 * (size_t)W + (size_t)(157 + gi * 11)] = 205u;
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 60, 20, 660, 385, 240);
        fill_mask_rect(pm + 1 * np, W, H, 60, 404, 380, H, 240);
        float confs[2] = { 0.95f, 0.94f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int bot_i = (rl.regions[0].y0 < 100) ? 1 : 0;
        int stolen = 0;
        for (int x = 156; x < 280; x++)
            if (region_owns_px(&rl, bot_i, x, 384)) stolen++;
        KP_CHECK_EQ(stolen, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b) Satellite `(ga, gb)` ranking: thin `4px` `亻` (`ga==0`) attaches to closer Col 2 (`gb=2`)
         *     instead of taller Col 1 (`gb=4`) */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 322, 800, 4, 210, 14);
        kp_canvas_draw_panel(&c, 368, 20, 700, 800, 4, 215, 14);
        /* Col 1 (12 kanji, w=18, x=[326..344], gap_left=4 -> Left); Col 2 (8 kanji, w=10, x=[354..364], gap_right=4 -> Right)
         * Differing widths (`10 < 0.65 * 18`) keep Col 1 & Col 2 separate; `亻` [348..352] has gb1=4 > gb2=2! */
        for (int i = 0; i < 12; i++) {
            int gy = 250 + i * 20;
            kp_canvas_fill_rect(&c, 326, gy, 344, gy + 2, 14);
            kp_canvas_fill_rect(&c, 326, gy + 15, 344, gy + 17, 14);
            kp_canvas_fill_rect(&c, 326, gy, 328, gy + 17, 14);
            kp_canvas_fill_rect(&c, 342, gy, 344, gy + 17, 14);
            kp_canvas_fill_rect(&c, 334, gy, 336, gy + 17, 14);
        }
        kp_canvas_fill_rect(&c, 348, 310, 352, 312, 14);
        kp_canvas_fill_rect(&c, 350, 310, 352, 324, 14);
        for (int i = 0; i < 8; i++) {
            int gy = 270 + i * 16;
            kp_canvas_fill_rect(&c, 354, gy, 364, gy + 2, 14);
            kp_canvas_fill_rect(&c, 354, gy + 11, 364, gy + 13, 14);
            kp_canvas_fill_rect(&c, 354, gy, 356, gy + 13, 14);
            kp_canvas_fill_rect(&c, 362, gy, 364, gy + 13, 14);
            kp_canvas_fill_rect(&c, 358, gy, 360, gy + 13, 14);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 322, 800, 240);
        fill_mask_rect(pm + 1 * np, W, H, 368, 20, 700, 800, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int left_i = (rl.regions[0].x0 < 100) ? 0 : 1, right_i = 1 - left_i;
        KP_CHECK(region_owns_px(&rl, left_i, 330, 310));
        KP_CHECK(region_owns_px(&rl, right_i, 358, 310));
        KP_CHECK(region_owns_px(&rl, right_i, 350, 315));
        KP_CHECK(!region_owns_px(&rl, left_i, 350, 315));
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c) Vertical hollow `7x20` `[||]`, `7x7` solid squares, `10x16` barcode bars MUST reject,
         *     while real 22-char note 8px from single isolated interior art CC stays atomic on TR! */
        const int W = 800, H = 800;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 3; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            if (sub == 0) {
                kp_canvas_draw_panel(&c, 20, 200, 340, 560, 4, 215, 14);
                kp_canvas_draw_panel(&c, 366, 20, 780, 780, 4, 215, 14);
                for (int d = 0; d < 6; d++) {
                    int by = 280 + d * 28;
                    kp_canvas_fill_rect(&c, 350, by, 352, by + 20, 14);
                    kp_canvas_fill_rect(&c, 355, by, 357, by + 20, 14);
                    kp_canvas_fill_rect(&c, 350, by, 357, by + 2, 14);
                    kp_canvas_fill_rect(&c, 350, by + 18, 357, by + 20, 14);
                }
                fill_mask_rect(pm + 0 * np, W, H, 20, 200, 340, 560, 240);
                fill_mask_rect(pm + 1 * np, W, H, 366, 20, 780, 780, 240);
            } else {
                kp_canvas_draw_panel(&c, 160, 20, 540, 340, 4, 215, 14);
                kp_canvas_draw_panel(&c, 20, (sub == 1) ? 366 : 375, 780, 780, 4, 215, 14);
                if (sub == 1) {
                    for (int d = 0; d < 8; d++) kp_canvas_fill_rect(&c, 300 + d * 12, 350, 300 + d * 12 + 7, 357, 14);
                } else {
                    for (int d = 0; d < 8; d++) kp_canvas_fill_rect(&c, 280 + d * 18, 350, 280 + d * 18 + 10, 366, 14);
                }
                fill_mask_rect(pm + 0 * np, W, H, 160, 20, 540, 340, 240);
                fill_mask_rect(pm + 1 * np, W, H, 20, (sub == 1) ? 366 : 375, 780, 780, 240);
            }
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 2);
            if (sub == 0) {
                int right_i = (rl.regions[0].x0 > 200) ? 0 : 1, left_i = 1 - right_i;
                KP_CHECK(region_owns_px(&rl, right_i, 351, 281));
                KP_CHECK(!region_owns_px(&rl, left_i, 351, 281));
            } else {
                int bot_i = (rl.regions[0].y0 < 100) ? 1 : 0, top_i = 1 - bot_i;
                int tx = (sub == 1) ? 302 : 284;
                KP_CHECK(region_owns_px(&rl, bot_i, tx, 353));
                KP_CHECK(!region_owns_px(&rl, top_i, tx, 353));
            }
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 500, 380, 4, 215, 14);
            kp_canvas_draw_panel(&c, 520, 20, 780, 380, 4, 215, 14);
            kp_canvas_fill_rect(&c, 20, 370, 470, 780, 250);
            kp_canvas_fill_rect(&c, 20, 370, 24, 780, 14);
            kp_canvas_fill_rect(&c, 20, 776, 470, 780, 14);
            draw_synth_h_phrase(&c, 460, 384, 1, 8, 12, 0, 14, 0);
            kp_canvas_draw_panel(&c, 480, 412, 780, 780, 4, 215, 14);
            draw_synth_h_phrase(&c, 476, 384, 22, 8, 12, 3, 14, 0);
            uint8_t *pm = (uint8_t *)calloc(4u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 500, 380, 240);
            fill_mask_rect(pm + 1 * np, W, H, 520, 20, 780, 380, 240);
            fill_mask_rect(pm + 2 * np, W, H, 20, 370, 470, 780, 240);
            fill_mask_rect(pm + 3 * np, W, H, 480, 412, 780, 780, 240);
            float confs[4] = { 0.95f, 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 4, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 4);
            int tr_i = -1;
            for (int k = 0; k < 4; k++) if (rl.regions[k].y0 < 100 && rl.regions[k].x0 > 400) tr_i = k;
            KP_CHECK(tr_i >= 0);
            int n_ink = 0, n_tr = 0;
            for (int y = 384; y < 396; y++)
                for (int x = 476; x < 720; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        n_ink++;
                        if (region_owns_px(&rl, tr_i, x, y)) n_tr++;
                    }
            KP_CHECK(n_ink > 700);
            KP_CHECK_EQ(n_tr, n_ink);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }

    /* 25AK: (a) Even-width hollow-box exact-D1 check (`mx0` & `mx1` symmetry on asymmetric top gap);
     *       (b) Active-set sweep-line staggered-vine heap path (`m1+m2=280 > 256`) + exact D1 */
    {
        /* (a) Even-width 20x8 hollow boxes: (sub=0) intact -> rejected (n1=n2=0);
         *     (sub=1) 1px asymmetric gap at `mx1 = bx + 10` -> exact D1 (`n1 == n2`, kills mx0-only bug!) */
        const int W = 400, H = 400;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 380, 170, 4, 210, 14);
            kp_canvas_draw_panel(&c, 20, 210, 380, 380, 4, 210, 14);
            for (int d = 0; d < 6; d++) {
                int bx = 60 + d * 26;
                kp_canvas_fill_rect(&c, bx, 185, bx + 20, 187, 14);
                kp_canvas_fill_rect(&c, bx, 191, bx + 20, 193, 14);
                kp_canvas_fill_rect(&c, bx, 185, bx + 2, 193, 14);
                kp_canvas_fill_rect(&c, bx + 18, 185, bx + 20, 193, 14);
                if (sub == 1) {
                    /* Asymmetric 1px cut at `mx1 = bx + 10` on top edge (keeps CC connected via bottom!) */
                    kp_canvas_fill_rect(&c, bx + 10, 185, bx + 11, 187, 255);
                }
            }
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            uint8_t *img_m = (uint8_t *)malloc(np);
            uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
            uint8_t *ink1 = (uint8_t *)malloc(np);
            uint8_t *ink2 = (uint8_t *)malloc(np);
            int32_t *aid1 = (int32_t *)calloc(np, sizeof(int32_t));
            int32_t *aid2 = (int32_t *)calloc(np, sizeof(int32_t));
            uint8_t *ak1 = (uint8_t *)calloc(1024, 1u);
            uint8_t *ak2 = (uint8_t *)calloc(1024, 1u);
            int32_t *si32 = (int32_t *)malloc(np * sizeof(int32_t));
            uint8_t *sa = (uint8_t *)malloc(np);
            uint8_t *sb = (uint8_t *)malloc(np);
            KP_CHECK(pm && img_m && pm_m && ink1 && ink2 && aid1 && aid2 && ak1 && ak2 && si32 && sa && sb);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 380, 170, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 210, 380, 380, 240);
            mirror_masks_x(c.px, img_m, 1, W, H);
            mirror_masks_x(pm, pm_m, 2, W, H);
            for (size_t i = 0; i < np; i++) { ink1[i] = (c.px[i] < 220u); ink2[i] = (img_m[i] < 220u); }
            kp_spmask_t p1[2], p2[2];
            for (int k = 0; k < 2; k++) {
                p1[k].pm = pm + (size_t)k * np; p1[k].box = kp_sbox_mk(0, 0, W, H); p1[k].nz_box = kp_sbox_mk(0, 0, W, H);
                p2[k].pm = pm_m + (size_t)k * np; p2[k].box = kp_sbox_mk(0, 0, W, H); p2[k].nz_box = kp_sbox_mk(0, 0, W, H);
            }
            int n1 = 0, n2 = 0;
            KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(c.px, ink1, 0, W, H, 1, p1, 2, aid1, ak1, 1024, &n1, si32, sa, sb), 0);
            KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(img_m, ink2, 0, W, H, 0, p2, 2, aid2, ak2, 1024, &n2, si32, sa, sb), 0);
            if (sub == 0) {
                KP_CHECK_EQ(n1, 0);
                KP_CHECK_EQ(n2, 0);
            } else {
                KP_CHECK_EQ(n1, 1);
                KP_CHECK_EQ(n2, 1);
            }
            free(pm); free(img_m); free(pm_m); free(ink1); free(ink2);
            free(aid1); free(aid2); free(ak1); free(ak2); free(si32); free(sa); free(sb);
            kp_canvas_free(&c);
        }
    }
    {
        /* (b) Active-set sweep-line staggered-vine heap path (`m1=140, m2=140`, `280 > 256`,
         *     `16x10` brickwork `gb=2, span_b=22 <= 1.6*16`) + exact D1 */
        const int W = 2650, H = 800;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 40, W - 40, 370, 4, 190, 15);
        kp_canvas_draw_panel(&c, 40, 412, W - 40, H - 40, 4, 190, 15);
        for (int i = 0; i < 140; i++) {
            draw_synth_h_phrase(&c, 60 + i * 18, 378, 1, 16, 10, 0, 15, 0);
            draw_synth_h_phrase(&c, 69 + i * 18, 390, 1, 16, 10, 0, 15, 0);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *img_m = (uint8_t *)malloc(np);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *ink1 = (uint8_t *)malloc(np);
        uint8_t *ink2 = (uint8_t *)malloc(np);
        int32_t *aid1 = (int32_t *)calloc(np, sizeof(int32_t));
        int32_t *aid2 = (int32_t *)calloc(np, sizeof(int32_t));
        uint8_t *ak1 = (uint8_t *)calloc(1024, 1u);
        uint8_t *ak2 = (uint8_t *)calloc(1024, 1u);
        int32_t *si32 = (int32_t *)malloc(np * sizeof(int32_t));
        uint8_t *sa = (uint8_t *)malloc(np);
        uint8_t *sb = (uint8_t *)malloc(np);
        KP_CHECK(pm && img_m && pm_m && ink1 && ink2 && aid1 && aid2 && ak1 && ak2 && si32 && sa && sb);
        fill_mask_rect(pm + 0 * np, W, H, 40, 40, W - 40, 370, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 412, W - 40, H - 40, 240);
        mirror_masks_x(c.px, img_m, 1, W, H);
        mirror_masks_x(pm, pm_m, 2, W, H);
        for (size_t i = 0; i < np; i++) { ink1[i] = (c.px[i] < 220u); ink2[i] = (img_m[i] < 220u); }
        kp_spmask_t p1[2], p2[2];
        for (int k = 0; k < 2; k++) {
            p1[k].pm = pm + (size_t)k * np; p1[k].box = kp_sbox_mk(0, 0, W, H); p1[k].nz_box = kp_sbox_mk(0, 0, W, H);
            p2[k].pm = pm_m + (size_t)k * np; p2[k].box = kp_sbox_mk(0, 0, W, H); p2[k].nz_box = kp_sbox_mk(0, 0, W, H);
        }
        int n1 = 0, n2 = 0;
        KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(c.px, ink1, 0, W, H, 1, p1, 2, aid1, ak1, 1024, &n1, si32, sa, sb), 0);
        KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(img_m, ink2, 0, W, H, 0, p2, 2, aid2, ak2, 1024, &n2, si32, sa, sb), 0);
        KP_CHECK_EQ(n1, 0);
        KP_CHECK_EQ(n2, 0);
        int d1_diff = 0;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                if (aid1[(size_t)y * (size_t)W + (size_t)x] != aid2[(size_t)y * (size_t)W + (size_t)(W - 1 - x)]) d1_diff++;
        KP_CHECK_EQ(d1_diff, 0);
        free(pm); free(img_m); free(pm_m); free(ink1); free(ink2);
        free(aid1); free(aid2); free(ak1); free(ak2); free(si32); free(sa); free(sb);
        kp_canvas_free(&c);
    }

    /* 25AL: Gestalt proximity `kp_gn_block_prefers_vertical` adversarial suite:
     *   (a) 3-col x 6-row enclosing kanji `回` (`16x14` outer + `8x6` inner) -> defers to `5u` BR;
     *   (b) 4-line narrow horizontal footnote + trailing `.` satellite -> stays `4u` RT;
     *   (c) 4-line narrow horizontal footnote + colliding descender `,` & ascender `'` -> stays `4u` RT;
     *   (d) 4-line narrow 2-word horizontal footnote `"AB CD"` (`gx=2, word_gap=9, gy=4`) -> stays `4u` RT! */
    {
        /* (a) Enclosing kanji `回` (18x18 outer + 10x12 inner, non-ruby) & wide `門` (20x18) 3-col vertical note */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            int kw = (sub == 0) ? 18 : 20;
            int step = (sub == 0) ? (kw + 10) : (kw + 6);
            int rx0 = 310 + 3 * step + 2;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 300, 294, 800, 4, 215, 14);
            kp_canvas_draw_panel(&c, rx0, 300, 700, 800, 4, 215, 14);
            for (int col = 0; col < 3; col++) {
                int cx = 310 + col * step;
                for (int row = 0; row < 6; row++) {
                    int cy = 300 + row * 22;
                    kp_canvas_fill_rect(&c, cx, cy, cx + kw, cy + 2, 14);
                    kp_canvas_fill_rect(&c, cx, cy + 16, cx + kw, cy + 18, 14);
                    kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 18, 14);
                    kp_canvas_fill_rect(&c, cx + kw - 2, cy, cx + kw, cy + 18, 14);
                    int ix = cx + (kw - 10) / 2;
                    kp_canvas_fill_rect(&c, ix, cy + 3, ix + 10, cy + 5, 14);
                    kp_canvas_fill_rect(&c, ix, cy + 13, ix + 10, cy + 15, 14);
                    kp_canvas_fill_rect(&c, ix, cy + 3, ix + 2, cy + 15, 14);
                    kp_canvas_fill_rect(&c, ix + 8, cy + 3, ix + 10, cy + 15, 14);
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 300, 294, 800, 240);
            fill_mask_rect(pm + 2 * np, W, H, rx0, 300, 700, 800, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 3);
            int br_i = -1, top_i = -1, bl_i = -1;
            for (int k = 0; k < 3; k++) {
                if (region_owns_px(&rl, k, 350, 100)) top_i = k;
                else if (region_owns_px(&rl, k, 550, 500)) br_i = k;
                else if (region_owns_px(&rl, k, 100, 500)) bl_i = k;
            }
            KP_CHECK(br_i >= 0 && top_i >= 0 && bl_i >= 0);
            int nk_tot = 0, nk_br = 0, nk_top = 0, nk_bl = 0;
            for (int y = 300; y < 440; y++)
                for (int x = 310; x < rx0 - 2; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        nk_tot++;
                        if (region_owns_px(&rl, br_i, x, y)) nk_br++;
                        if (region_owns_px(&rl, top_i, x, y)) nk_top++;
                        if (region_owns_px(&rl, bl_i, x, y)) nk_bl++;
                    }
            KP_CHECK(nk_tot > 2000 && nk_br == nk_tot && nk_top == 0 && nk_bl == 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }
    {
        /* (b), (c), (d) Narrow 4-line horizontal footnotes with `.`, colliding `,`/`'`, and `"AB CD"`
         * in an ambiguous corner (`LEFT` at `x1=240`, `d_lr=8 <= max(4+4, 2*4)` so typography decides ->) */
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 3; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 240, 820, 4, 215, 14);
            kp_canvas_draw_panel(&c, 244, 20, 700, 340, 4, 215, 14);
            kp_canvas_draw_panel(&c, 244, 420, 700, 820, 4, 215, 14);
            for (int ln = 0; ln < 4; ln++) {
                int ly = ((sub == 1) ? 345 : 344) + ln * 16;
                if (sub == 0) {
                    draw_synth_h_phrase(&c, 248, ly, 4, 8, 12, 2, 14, 0);
                    kp_canvas_fill_rect(&c, 291, ly + 8, 294, ly + 11, 14);
                } else if (sub == 1) {
                    draw_synth_h_phrase(&c, 248, ly, 4, 8, 12, 3, 14, 0);
                    kp_canvas_fill_rect(&c, 289, ly + 13, 291, ly + 16, 14);
                    kp_canvas_fill_rect(&c, 248, ly - 3, 250, ly - 1, 14);
                } else {
                    draw_synth_h_phrase(&c, 248, ly, 2, 8, 12, 2, 14, 0);
                    draw_synth_h_phrase(&c, 248 + 18 + 9, ly, 2, 8, 12, 2, 14, 0);
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 240, 820, 240);
            fill_mask_rect(pm + 1 * np, W, H, 244, 20, 700, 340, 240);
            fill_mask_rect(pm + 2 * np, W, H, 244, 420, 700, 820, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 3);
            int left_i = -1, rt_i = -1;
            for (int k = 0; k < 3; k++) {
                if (region_owns_px(&rl, k, 100, 400)) left_i = k;
                else if (region_owns_px(&rl, k, 400, 100)) rt_i = k;
            }
            KP_CHECK(left_i >= 0 && rt_i >= 0);
            int fn_tot = 0, fn_rt = 0, fn_l = 0;
            for (int y = 342; y < 410; y++)
                for (int x = 248; x < 296; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        fn_tot++;
                        if (region_owns_px(&rl, rt_i, x, y)) fn_rt++;
                        if (region_owns_px(&rl, left_i, x, y)) fn_l++;
                    }
            KP_CHECK(fn_tot > 800 && fn_rt == fn_tot && fn_l == 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }

    /* 25AM: (a) `kp_seg_prune_severed_pm_shards` preserves `< 20%` shaded (`g=175, pm=240`) panel artwork
     *           lobes severed by an overhanging note;
     *       (b) `a2_detach_bi` requires `>= 85%` `pm >= 64` so a tiny clipped panel art speck never
     *           bisects a 2-line ML `2u` gutter footnote */
    {
        /* (a) Shaded <20% panel lobe (both adjacent to borderless P2 and >max_gap cloud) */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 360, 346, 4, 215, 14);
        kp_canvas_fill_rect(&c, 400, 20, 700, 312, 215);
        kp_canvas_fill_rect(&c, 400, 20, 700, 24, 14);
        kp_canvas_fill_rect(&c, 400, 20, 404, 312, 14);
        kp_canvas_fill_rect(&c, 696, 20, 700, 312, 14);
        kp_canvas_fill_rect(&c, 380, 376, 700, 800, 175);
        kp_canvas_fill_rect(&c, 380, 796, 700, 800, 14);
        kp_canvas_fill_rect(&c, 696, 376, 700, 800, 14);
        kp_canvas_fill_rect(&c, 420, 320, 600, 346, 175);
        draw_synth_h_phrase(&c, 40, 352, 52, 8, 12, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 360, 346, 240);
        fill_mask_rect(pm + 1 * np, W, H, 400, 20, 700, 312, 240);
        fill_mask_rect(pm + 2 * np, W, H, 380, 376, 700, 800, 240);
        fill_mask_rect(pm + 2 * np, W, H, 420, 346, 600, 376, 150);
        fill_mask_rect(pm + 2 * np, W, H, 420, 320, 600, 346, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 3);
        int p1 = -1, p2 = -1;
        for (int k = 0; k < 3; k++) {
            if (region_owns_px(&rl, k, 550, 600)) p1 = k;
            if (region_owns_px(&rl, k, 550, 100)) p2 = k;
        }
        KP_CHECK(p1 >= 0 && p2 >= 0);
        int lobe_p1 = 0, lobe_p2 = 0, lobe_tot = 0;
        for (int y = 320; y < 346; y++)
            for (int x = 420; x < 600; x++) {
                lobe_tot++;
                if (region_owns_px(&rl, p1, x, y)) lobe_p1++;
                if (region_owns_px(&rl, p2, x, y)) lobe_p2++;
            }
        KP_CHECK_EQ(lobe_p1, lobe_tot);
        KP_CHECK_EQ(lobe_p2, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b) Oversized ML `2u` 2-line gutter footnote clipping a 10x4 panel art speck OR a single
         *     connected 50%-panel / 50%-gutter protrusion (`pan160=50%, pan128=50%, pan64=50% < 85%`) */
        const int W = 800, H = 840;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 780, 380, 4, 215, 14);
            kp_canvas_fill_rect(&c, 20, 420, 780, 820, 215);
            kp_canvas_fill_rect(&c, 20, 420, 24, 820, 14);
            kp_canvas_fill_rect(&c, 776, 420, 780, 820, 14);
            kp_canvas_fill_rect(&c, 20, 816, 780, 820, 14);
            draw_synth_h_phrase(&c, 100, 385, 45, 8, 12, 3, 14, 0);
            if (sub == 0) {
                draw_synth_h_phrase(&c, 100, 403, 2, 8, 11, 3, 14, 0);
                kp_canvas_fill_rect(&c, 130, 421, 140, 425, 14);
            } else {
                /* Single connected 12x16 vertical bar straddling y=420 (50% in pm=240, 50% in pm=0!) */
                kp_canvas_fill_rect(&c, 100, 412, 112, 428, 14);
            }
            int tb[4] = { 96, 382, 600, 429 };
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 380, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 420, 780, 820, 240);
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 2);
            int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
            int l1_top = 0, l1_bot = 0, l2_top = 0, l2_bot = 0;
            for (int y = 385; y < 397; y++)
                for (int x = 100; x < 595; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&rl, top_i, x, y)) l1_top++;
                        if (region_owns_px(&rl, bot_i, x, y)) l1_bot++;
                    }
            int y2a = (sub == 0) ? 403 : 412, y2b = (sub == 0) ? 414 : 420;
            int x2b = (sub == 0) ? 122 : 112;
            for (int y = y2a; y < y2b; y++)
                for (int x = 100; x < x2b; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&rl, top_i, x, y)) l2_top++;
                        if (region_owns_px(&rl, bot_i, x, y)) l2_bot++;
                    }
            KP_CHECK((l1_top > 0 && l1_bot == 0 && l2_top > 40 && l2_bot == 0)
                  || (l1_bot > 0 && l1_top == 0 && l2_bot > 40 && l2_top == 0));
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }

    /* 25AN: (a) 2x2 shaded panel-body halo guard protects 0px-adjacent borderless shaded arm;
     *       (b) `kp_gn_line_continues_into_masked_phrase` wide-CC transition guard protects a real
     *           note 8px from a single `24x12` hollow interior art CC */
    {
        /* (a) Borderless shaded arm touching horizontal gutter note at 0px gap */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 60, 20, 660, 370, 175);
        kp_canvas_fill_rect(&c, 156, 370, 168, 386, 175);
        kp_canvas_draw_panel(&c, 60, 400, 380, H - 10, 4, 205, 14);
        draw_synth_h_phrase(&c, 156, 386, 13, 8, 12, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 60, 20, 660, 370, 240);
        fill_mask_rect(pm + 0 * np, W, H, 156, 370, 168, 386, 240);
        fill_mask_rect(pm + 1 * np, W, H, 60, 400, 380, H - 10, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int bot_i = (rl.regions[0].y0 < 100) ? 1 : 0;
        int stolen = 0;
        for (int x = 156; x < 168; x++) if (region_owns_px(&rl, bot_i, x, 385)) stolen++;
        KP_CHECK_EQ(stolen, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b) Single 24x12 hollow art CC (`tr = 2 < 6`) 8px left of real 22-char note */
        const int W = 800, H = 800;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 500, 380, 4, 215, 14);
        kp_canvas_draw_panel(&c, 520, 20, 780, 380, 4, 215, 14);
        kp_canvas_fill_rect(&c, 20, 370, 470, 780, 250);
        kp_canvas_fill_rect(&c, 20, 370, 24, 780, 14);
        kp_canvas_fill_rect(&c, 20, 776, 470, 780, 14);
        /* Single 24x12 H-shaped hollow art CC (`la=24 >= 2*12`, `tr=2 < 6`) */
        kp_canvas_fill_rect(&c, 444, 384, 446, 396, 14);
        kp_canvas_fill_rect(&c, 466, 384, 468, 396, 14);
        kp_canvas_fill_rect(&c, 444, 390, 468, 392, 14);
        kp_canvas_draw_panel(&c, 480, 412, 780, 780, 4, 215, 14);
        draw_synth_h_phrase(&c, 476, 384, 22, 8, 12, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(4u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 500, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 520, 20, 780, 380, 240);
        fill_mask_rect(pm + 2 * np, W, H, 20, 370, 470, 780, 240);
        fill_mask_rect(pm + 3 * np, W, H, 480, 412, 780, 780, 240);
        float confs[4] = { 0.95f, 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 4, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 4);
        int tr_i = -1;
        for (int k = 0; k < 4; k++) if (rl.regions[k].y0 < 100 && rl.regions[k].x0 > 400) tr_i = k;
        KP_CHECK(tr_i >= 0);
        int n_ink = 0, n_tr = 0;
        for (int y = 384; y < 396; y++)
            for (int x = 476; x < 720; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    n_ink++;
                    if (region_owns_px(&rl, tr_i, x, y)) n_tr++;
                }
        KP_CHECK(n_ink > 700 && n_tr == n_ink);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AO: Stage B8 Gestalt split-radical & column-gutter suite + 2-phase `is_rad_col` stacking:
     *   (a) 3-col x 6-row 100% and 2/3 split-radical `亻+木` vertical Japanese notes -> `5u` BR;
     *   (b) Narrow 4-line horizontal English notes (`"IN A"`, jittered ragged `"IN A"`, tight leading `gx=3,gy=2`)
     *       -> stay `4u` RT with zero deferral/shredding */
    {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 300, 294, 800, 4, 215, 14);
            kp_canvas_draw_panel(&c, 384, 300, 700, 800, 4, 215, 14);
            for (int col = 0; col < 3; col++) {
                int cx = 308 + col * 26;
                for (int row = 0; row < 6; row++) {
                    int cy = 300 + row * 18;
                    if (sub == 0 || col < 2) {
                        kp_canvas_fill_rect(&c, cx, cy, cx + 5, cy + 2, 14);
                        kp_canvas_fill_rect(&c, cx + 2, cy, cx + 4, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy + 3, cx + 16, cy + 5, 14);
                        kp_canvas_fill_rect(&c, cx + 10, cy, cx + 12, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy + 11, cx + 16, cy + 13, 14);
                    } else {
                        kp_canvas_fill_rect(&c, cx, cy, cx + 16, cy + 2, 14);
                        kp_canvas_fill_rect(&c, cx, cy + 12, cx + 16, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 14, cy, cx + 16, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy, cx + 9, cy + 14, 14);
                    }
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 300, 294, 800, 240);
            fill_mask_rect(pm + 2 * np, W, H, 384, 300, 700, 800, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 3);
            int br_i = -1, top_i = -1, bl_i = -1;
            for (int k = 0; k < 3; k++) {
                if (region_owns_px(&rl, k, 350, 100)) top_i = k;
                else if (region_owns_px(&rl, k, 500, 500)) br_i = k;
                else if (region_owns_px(&rl, k, 100, 500)) bl_i = k;
            }
            KP_CHECK(br_i >= 0 && top_i >= 0 && bl_i >= 0);
            int tot = 0, on_br = 0, on_top = 0, on_bl = 0;
            for (int y = 300; y < 410; y++)
                for (int x = 308; x < 378; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        tot++;
                        if (region_owns_px(&rl, br_i, x, y)) on_br++;
                        if (region_owns_px(&rl, top_i, x, y)) on_top++;
                        if (region_owns_px(&rl, bl_i, x, y)) on_bl++;
                    }
            KP_CHECK(tot > 1500 && on_br == tot && on_top == 0 && on_bl == 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
        /* (b) Narrow 4-line English notes ("IN A", ragged "IN A", tight leading gx=3 gy=2) in ambiguous
         *     corner (`LEFT` at `x1=238`, `d_lr=8 <= max(4+4, 2*4)` so pure typography decides ->) */
        for (int sub = 0; sub < 3; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 238, 800, 4, 215, 14);
            kp_canvas_draw_panel(&c, 242, 20, 700, 340, 4, 215, 14);
            kp_canvas_draw_panel(&c, 242, 420, 700, 800, 4, 215, 14);
            static const int xoff[4] = { 0, 5, 1, 6 };
            for (int ln = 0; ln < 4; ln++) {
                if (sub < 2) {
                    int ox = (sub == 1) ? xoff[ln] : 0;
                    int ly = 344 + ln * 16;
                    draw_synth_h_phrase(&c, 246 + ox, ly, 2, 8, 12, 2, 14, 0);
                    draw_synth_h_phrase(&c, 246 + ox + 18 + 8, ly, 1, 8, 12, 2, 14, 0);
                } else {
                    int ly = 344 + ln * 14;
                    draw_synth_h_phrase(&c, 246, ly, 4, 8, 12, 3, 14, 0);
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 238, 800, 240);
            fill_mask_rect(pm + 1 * np, W, H, 242, 20, 700, 340, 240);
            fill_mask_rect(pm + 2 * np, W, H, 242, 420, 700, 800, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            KP_CHECK_EQ(rl.count, 3);
            int rt_i = -1, left_i = -1, rb_i = -1;
            for (int k = 0; k < 3; k++) {
                if (region_owns_px(&rl, k, 100, 400)) left_i = k;
                else if (region_owns_px(&rl, k, 400, 100)) rt_i = k;
                else if (region_owns_px(&rl, k, 400, 600)) rb_i = k;
            }
            KP_CHECK(rt_i >= 0 && left_i >= 0 && rb_i >= 0);
            int tot = 0, on_rt = 0, on_l = 0, on_rb = 0;
            for (int y = 342; y < 410; y++)
                for (int x = 244; x < 296; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        tot++;
                        if (region_owns_px(&rl, rt_i, x, y)) on_rt++;
                        if (region_owns_px(&rl, left_i, x, y)) on_l++;
                        if (region_owns_px(&rl, rb_i, x, y)) on_rb++;
                    }
            KP_CHECK(tot > 600 && on_rt == tot && on_l == 0 && on_rb == 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }

    /* 25AP: Stage B8 per-CC `a2_detach_bi` stride-8 guard, shaded-tone `g<190` halo AA
     *       recovery, `art_px >= 4` shard dust guard, and `tr >= 4`
     *       merged 2-letter panel-word continuation guard */
    {
        /* (a) Stride-8 1-cell-shifted soft mask over tight 2-line ML `2u` footnote + 12x5 art speck */
        const int W = 800, H = 840;
        const int mw = W / 8, mh = H / 8;
        size_t s8_np = (size_t)mw * (size_t)mh;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 780, 384, 4, 215, 14);
        kp_canvas_fill_rect(&c, 20, 420, 780, 820, 215);
        kp_canvas_fill_rect(&c, 20, 420, 24, 820, 14);
        kp_canvas_fill_rect(&c, 776, 420, 780, 820, 14);
        kp_canvas_fill_rect(&c, 20, 816, 780, 820, 14);
        draw_synth_h_phrase(&c, 100, 390, 45, 8, 12, 3, 14, 0);
        draw_synth_h_phrase(&c, 100, 407, 2, 8, 11, 3, 14, 0);
        kp_canvas_fill_rect(&c, 130, 422, 142, 427, 14);
        int tb[4] = { 96, 388, 600, 430 };
        uint8_t *pm_s8 = (uint8_t *)calloc(2u * s8_np, 1u);
        KP_CHECK(pm_s8 != NULL);
        for (int my = 0; my < mh; my++) {
            double py = ((double)my + 0.5) * 8.0;
            for (int mx = 0; mx < mw; mx++) {
                double px = ((double)mx + 0.5) * 8.0;
                double dy0 = (py < 20.0) ? (20.0 - py) : ((py > 384.0) ? (py - 384.0) : -fmin(py - 20.0, 384.0 - py));
                double dx0 = (px < 20.0) ? (20.0 - px) : ((px > 780.0) ? (px - 780.0) : -fmin(px - 20.0, 780.0 - px));
                double sd0 = (dx0 > 0.0 && dy0 > 0.0) ? hypot(dx0 / 6.4, dy0 / 6.4) : fmax(dx0 / 6.4, dy0 / 6.4);
                int v0 = (int)lrint((1.0 / (1.0 + exp(sd0 * 2.2))) * 240.0);
                if (v0 > 0) pm_s8[(size_t)my * (size_t)mw + (size_t)mx] = (uint8_t)(v0 > 255 ? 255 : v0);
                double dy1 = (py < 412.0) ? (412.0 - py) : ((py > 820.0) ? (py - 820.0) : -fmin(py - 412.0, 820.0 - py));
                double sd1 = (dx0 > 0.0 && dy1 > 0.0) ? hypot(dx0 / 9.6, dy1 / 9.6) : fmax(dx0 / 9.6, dy1 / 9.6);
                int v1 = (int)lrint((1.0 / (1.0 + exp(sd1 * 2.2))) * 240.0);
                if (v1 > 0) pm_s8[s8_np + (size_t)my * (size_t)mw + (size_t)mx] = (uint8_t)(v1 > 255 ? 255 : v1);
            }
        }
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm_s8, confs, 2, NULL, NULL, 0, tb, 1, mw, mh, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int l1_top = 0, l1_bot = 0, l2_top = 0, l2_bot = 0;
        for (int y = 390; y < 402; y++)
            for (int x = 100; x < 595; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    if (region_owns_px(&rl, top_i, x, y)) l1_top++;
                    if (region_owns_px(&rl, bot_i, x, y)) l1_bot++;
                }
        for (int y = 407; y < 418; y++)
            for (int x = 100; x < 122; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    if (region_owns_px(&rl, top_i, x, y)) l2_top++;
                    if (region_owns_px(&rl, bot_i, x, y)) l2_bot++;
                }
        KP_CHECK((l1_top > 0 && l1_bot == 0 && l2_top > 40 && l2_bot == 0)
              || (l1_bot > 0 && l1_top == 0 && l2_bot > 40 && l2_top == 0));
        kp_region_list_free(&rl); free(pm_s8); kp_canvas_free(&c);
    }
    {
        /* (b) 1px note AA ring (g=175) + 2px faint JPEG ringing (g=212) under borderless pm=180 skirt */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_fill_rect(&c, 60, 20, 660, 360, 250);
        kp_canvas_fill_rect(&c, 60, 20, 660, 24, 14);
        kp_canvas_fill_rect(&c, 60, 20, 64, 360, 14);
        kp_canvas_fill_rect(&c, 656, 20, 660, 360, 14);
        kp_canvas_draw_panel(&c, 60, 404, 380, H - 10, 4, 205, 14);
        draw_synth_h_phrase(&c, 156, 386, 13, 8, 12, 3, 14, 0);
        for (int gi = 0; gi < 13; gi++) {
            int gx = 156 + gi * 11;
            kp_canvas_fill_rect(&c, gx, 385, gx + 8, 386, 175);
            kp_canvas_fill_rect(&c, gx, 384, gx + 8, 385, 212);
        }
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 60, 20, 660, 386, 180);
        fill_mask_rect(pm + 0 * np, W, H, 60, 20, 660, 360, 240);
        fill_mask_rect(pm + 1 * np, W, H, 60, 404, 380, H - 10, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
        int aa_tot = 0, aa_bot = 0, aa_top = 0;
        for (int gi = 0; gi < 13; gi++) {
            int gx = 156 + gi * 11;
            for (int x = gx; x < gx + 8; x++) {
                int adj_crisp = (c.px[(size_t)386 * (size_t)W + (size_t)x] < 145u)
                             || (x > 0 && c.px[(size_t)386 * (size_t)W + (size_t)(x - 1)] < 145u)
                             || (x + 1 < W && c.px[(size_t)386 * (size_t)W + (size_t)(x + 1)] < 145u);
                if (!adj_crisp) continue;
                aa_tot++;
                if (region_owns_px(&rl, bot_i, x, 385)) aa_bot++;
                if (region_owns_px(&rl, top_i, x, 385)) aa_top++;
            }
        }
        KP_CHECK(aa_tot >= 60 && aa_bot == aa_tot && aa_top == 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c) Severed white-gutter bleed shard with 1px `g=140` JPEG dust speck -> pruned */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 360, 346, 4, 215, 14);
        kp_canvas_draw_panel(&c, 400, 20, 700, 312, 4, 215, 14);
        kp_canvas_fill_rect(&c, 380, 376, 700, 800, 215);
        kp_canvas_fill_rect(&c, 380, 796, 700, 800, 14);
        kp_canvas_fill_rect(&c, 696, 376, 700, 800, 14);
        draw_synth_h_phrase(&c, 40, 352, 52, 8, 12, 3, 14, 0);
        c.px[(size_t)330 * (size_t)W + (size_t)500] = 140u;
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 360, 346, 240);
        fill_mask_rect(pm + 1 * np, W, H, 400, 20, 700, 312, 240);
        fill_mask_rect(pm + 2 * np, W, H, 380, 376, 700, 800, 240);
        fill_mask_rect(pm + 2 * np, W, H, 420, 346, 600, 376, 150);
        fill_mask_rect(pm + 2 * np, W, H, 420, 320, 600, 346, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        int p2 = -1;
        for (int k = 0; k < rl.count; k++) if (region_owns_px(&rl, k, 550, 600)) p2 = k;
        KP_CHECK(p2 >= 0);
        int ghost_px = 0;
        for (int y = 320; y < 346; y++)
            for (int x = 420; x < 600; x++)
                if (region_owns_px(&rl, p2, x, y)) ghost_px++;
        KP_CHECK_EQ(ghost_px, 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (d) Merged 2-letter panel word `"HI"` (`24x12, tr=4`) + 4-char gutter stump -> NOT stolen */
        const int W = 800, H = 800;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 780, 380, 4, 215, 14);
        kp_canvas_fill_rect(&c, 20, 384, 470, 780, 250);
        kp_canvas_fill_rect(&c, 20, 384, 24, 780, 14);
        kp_canvas_fill_rect(&c, 20, 776, 470, 780, 14);
        kp_canvas_fill_rect(&c, 440, 388, 442, 400, 14);
        kp_canvas_fill_rect(&c, 450, 388, 452, 400, 14);
        kp_canvas_fill_rect(&c, 440, 393, 452, 395, 14);
        kp_canvas_fill_rect(&c, 440, 398, 464, 400, 14);
        kp_canvas_fill_rect(&c, 458, 388, 460, 400, 14);
        draw_synth_h_phrase(&c, 472, 388, 4, 8, 12, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 380, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 384, 468, 780, 240);
        float confs[2] = { 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        KP_CHECK_EQ(rl.count, 2);
        int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bl_i = 1 - top_i;
        int stump_top = 0, stump_bl = 0;
        for (int y = 388; y < 400; y++)
            for (int x = 472; x < 514; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    if (region_owns_px(&rl, top_i, x, y)) stump_top++;
                    if (region_owns_px(&rl, bl_i, x, y)) stump_bl++;
                }
        KP_CHECK(stump_top == 0 && stump_bl > 180);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }

    /* 25AQ: Stage B9 first-principles geometry suite:
     *   (a) Mixed 1/2 & 2/3 split-radical `亻+木` + solid vertical columns -> atomic `5u` BR;
     *   (b) Thin `< min_ch` radical satellite `亻(4<5) + 木(10)` + solid `16x14` cols -> `5u` BR;
     *   (c) Proportional `"IN A"` column-width harmony, italic kerning `"AV AV"`,
     *       and horizontal-gutter 2:1 `"AB CD"` clearance guard -> all stay `4u` RT;
     *   (d) All-thin 3-part `4+4+4` direct `5u` stamping & 3-part `街` `5+6+5`;
     *   (e) Stride-8 shifted `l2_y=408` 2-line ML `2u` footnote intact + oversized ML `2u` box dipping into
     *       `200px` `pm=240` art + `16px` `pm=130` seam tip cleanly detached;
     *   (f) Narrow `40px` 2-line horizontal footnote + `6px` side-panel skirt graze stays merged + exact D1 */
    {
        /* (a) Mixed 1/2 & 2/3 split-radical + solid kanji vertical columns */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int n_sr = 3; n_sr <= 4; n_sr++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 300, 294, 800, 4, 215, 14);
            kp_canvas_draw_panel(&c, 384, 300, 700, 800, 4, 215, 14);
            for (int col = 0; col < 3; col++) {
                int cx = 308 + col * 26;
                for (int row = 0; row < 6; row++) {
                    int cy = 300 + row * 18;
                    if (row < n_sr) {
                        kp_canvas_fill_rect(&c, cx, cy, cx + 5, cy + 2, 14);
                        kp_canvas_fill_rect(&c, cx + 2, cy, cx + 4, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy + 3, cx + 16, cy + 5, 14);
                        kp_canvas_fill_rect(&c, cx + 10, cy, cx + 12, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy + 11, cx + 16, cy + 13, 14);
                    } else {
                        kp_canvas_fill_rect(&c, cx, cy, cx + 16, cy + 2, 14);
                        kp_canvas_fill_rect(&c, cx, cy + 12, cx + 16, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 14, cy, cx + 16, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy, cx + 9, cy + 14, 14);
                    }
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 300, 294, 800, 240);
            fill_mask_rect(pm + 2 * np, W, H, 384, 300, 700, 800, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            int br_i = -1, bl_i = -1, top_i = -1;
            for (int k = 0; k < rl.count; k++) {
                if (region_owns_px(&rl, k, 500, 500)) br_i = k;
                else if (region_owns_px(&rl, k, 100, 500)) bl_i = k;
                else if (region_owns_px(&rl, k, 350, 100)) top_i = k;
            }
            KP_CHECK(br_i >= 0 && bl_i >= 0 && top_i >= 0);
            int tot = 0, on_br = 0, on_bl = 0, on_top = 0;
            for (int y = 300; y < 410; y++)
                for (int x = 308; x < 378; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        tot++;
                        if (region_owns_px(&rl, br_i, x, y)) on_br++;
                        if (region_owns_px(&rl, bl_i, x, y)) on_bl++;
                        if (region_owns_px(&rl, top_i, x, y)) on_top++;
                    }
            KP_CHECK(tot > 1500 && on_br == tot && on_bl == 0 && on_top == 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }
    {
        /* (b) Thin `< min_ch` radical satellite `亻(cw=4 < min_ch=5) + 木(10)` + solid cols 1,2 */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 300, 294, 800, 4, 215, 14);
        kp_canvas_draw_panel(&c, 384, 300, 700, 800, 4, 215, 14);
        for (int col = 0; col < 3; col++) {
            int cx = 308 + col * 26;
            for (int row = 0; row < 6; row++) {
                int cy = 300 + row * 18;
                if (col == 0) {
                    kp_canvas_fill_rect(&c, cx, cy, cx + 4, cy + 2, 14);
                    kp_canvas_fill_rect(&c, cx + 1, cy, cx + 3, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx + 6, cy + 2, cx + 16, cy + 4, 14);
                    kp_canvas_fill_rect(&c, cx + 10, cy, cx + 12, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx + 6, cy + 10, cx + 16, cy + 12, 14);
                } else {
                    kp_canvas_fill_rect(&c, cx, cy, cx + 16, cy + 2, 14);
                    kp_canvas_fill_rect(&c, cx, cy + 12, cx + 16, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx + 14, cy, cx + 16, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx + 7, cy, cx + 9, cy + 14, 14);
                }
            }
        }
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 300, 294, 800, 240);
        fill_mask_rect(pm + 2 * np, W, H, 384, 300, 700, 800, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        int br_i = -1, bl_i = -1;
        for (int k = 0; k < rl.count; k++) {
            if (region_owns_px(&rl, k, 500, 500)) br_i = k;
            else if (region_owns_px(&rl, k, 100, 500)) bl_i = k;
        }
        KP_CHECK(br_i >= 0 && bl_i >= 0);
        int tot = 0, on_br = 0, on_bl = 0;
        for (int y = 300; y < 410; y++)
            for (int x = 308; x < 378; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    tot++;
                    if (region_owns_px(&rl, br_i, x, y)) on_br++;
                    if (region_owns_px(&rl, bl_i, x, y)) on_bl++;
                }
        KP_CHECK(tot > 1500 && on_br == tot && on_bl == 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (c1) Proportional "IN A" in symmetric corner;
         * (c2) Equal-width italic kerning "AV AV" in symmetric corner;
         * (c3) 2:1 manga font "AB CD" in horizontal gutter */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 3; sub++) {
            int lx1 = (sub < 2) ? 238 : 220;
            int rx0 = (sub < 2) ? 242 : 240;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, lx1, 800, 4, 215, 14);
            kp_canvas_draw_panel(&c, rx0, 20, 700, 340, 4, 215, 14);
            kp_canvas_draw_panel(&c, rx0, 420, 700, 800, 4, 215, 14);
            for (int ln = 0; ln < 4; ln++) {
                int ly = 344 + ln * 16;
                int bx = 246;
                if (sub == 0) {
                    /* Proportional I=5, N=8, gx=2, sp=7, A=8 -> cols width 15 vs 8 (53% < 65%) */
                    draw_synth_h_phrase(&c, bx, ly, 1, 5, 12, 0, 14, 0);
                    draw_synth_h_phrase(&c, bx + 7, ly, 1, 8, 12, 0, 14, 0);
                    draw_synth_h_phrase(&c, bx + 22, ly, 1, 8, 12, 0, 14, 0);
                } else if (sub == 1) {
                    /* Equal-width kerning "AV AV" (each pair 1px X-overlap, sp=8) */
                    for (int p = 0; p < 2; p++) {
                        int px = bx + p * 23;
                        kp_canvas_fill_rect(&c, px, ly, px + 2, ly + 12, 14);
                        kp_canvas_fill_rect(&c, px, ly, px + 6, ly + 2, 14);
                        kp_canvas_fill_rect(&c, px + 4, ly + 6, px + 8, ly + 12, 14);
                        kp_canvas_fill_rect(&c, px + 7, ly, px + 11, ly + 5, 14);
                        kp_canvas_fill_rect(&c, px + 13, ly, px + 15, ly + 12, 14);
                        kp_canvas_fill_rect(&c, px + 9, ly + 10, px + 15, ly + 12, 14);
                    }
                } else {
                    /* 2:1 manga font "AB CD" (6+2+6, sp=8, 6+2+6) in horizontal gutter (d_tb=4, d_lr=26) */
                    draw_synth_h_phrase(&c, bx, ly, 2, 6, 12, 2, 14, 0);
                    draw_synth_h_phrase(&c, bx + 22, ly, 2, 6, 12, 2, 14, 0);
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, lx1, 800, 240);
            fill_mask_rect(pm + 1 * np, W, H, rx0, 20, 700, 340, 240);
            fill_mask_rect(pm + 2 * np, W, H, rx0, 420, 700, 800, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            int rt_i = -1, left_i = -1;
            for (int k = 0; k < rl.count; k++) {
                if (region_owns_px(&rl, k, 450, 100)) rt_i = k;
                else if (region_owns_px(&rl, k, 100, 400)) left_i = k;
            }
            KP_CHECK(rt_i >= 0 && left_i >= 0);
            int tot = 0, on_rt = 0, on_l = 0;
            for (int y = 342; y < 410; y++)
                for (int x = 244; x < 305; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        tot++;
                        if (region_owns_px(&rl, rt_i, x, y)) on_rt++;
                        if (region_owns_px(&rl, left_i, x, y)) on_l++;
                    }
            KP_CHECK(tot > 500 && on_rt == tot && on_l == 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }
    {
        /* (d1) All-thin 3-part `4+4+4` (`< min_ch`) direct `5u` stamping;
         * (d2) 3-part `街` (`5+6+5` with 85.7% right radical) atomic `5u` */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            int step = (sub == 0) ? 26 : 28;
            int rx0 = (sub == 0) ? 386 : 396;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 300, 294, 800, 4, 215, 14);
            kp_canvas_draw_panel(&c, rx0, 300, 700, 800, 4, 215, 14);
            for (int col = 0; col < 3; col++) {
                int cx = 308 + col * step;
                for (int row = 0; row < 6; row++) {
                    int cy = 300 + row * ((sub == 0) ? 20 : 18);
                    if (sub == 0) {
                        /* 3 hollow 4x16 strokes (gap 2 -> 16x16 total, all cw=4 < min_ch=5!) */
                        for (int s = 0; s < 3; s++) {
                            int sx = cx + s * 6;
                            kp_canvas_fill_rect(&c, sx, cy, sx + 4, cy + 2, 14);
                            kp_canvas_fill_rect(&c, sx, cy + 14, sx + 4, cy + 16, 14);
                            kp_canvas_fill_rect(&c, sx, cy, sx + 1, cy + 16, 14);
                            kp_canvas_fill_rect(&c, sx + 3, cy, sx + 4, cy + 16, 14);
                        }
                    } else {
                        /* 5x14 (82.9%) + 6x14 (59.5%) + 5x14 (85.7%) */
                        kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 3, cy, cx + 5, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx, cy + 6, cx + 5, cy + 8, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy, cx + 9, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy, cx + 13, cy + 2, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy + 6, cx + 12, cy + 8, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy + 12, cx + 13, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 15, cy, cx + 20, cy + 2, 14);
                        kp_canvas_fill_rect(&c, cx + 15, cy, cx + 17, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 18, cy, cx + 20, cy + 14, 14);
                        kp_canvas_fill_rect(&c, cx + 15, cy + 7, cx + 20, cy + 9, 14);
                    }
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 300, 294, 800, 240);
            fill_mask_rect(pm + 2 * np, W, H, rx0, 300, 700, 800, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            int br_i = -1, bl_i = -1, top_i = -1;
            for (int k = 0; k < rl.count; k++) {
                if (region_owns_px(&rl, k, 500, 500)) br_i = k;
                else if (region_owns_px(&rl, k, 100, 500)) bl_i = k;
                else if (region_owns_px(&rl, k, 350, 100)) top_i = k;
            }
            KP_CHECK(br_i >= 0 && bl_i >= 0 && top_i >= 0);
            int tot = 0, on_br = 0, on_bl = 0, on_top = 0;
            for (int y = 300; y < 425; y++)
                for (int x = 308; x < rx0 - 2; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        tot++;
                        if (region_owns_px(&rl, br_i, x, y)) on_br++;
                        if (region_owns_px(&rl, bl_i, x, y)) on_bl++;
                        if (region_owns_px(&rl, top_i, x, y)) on_top++;
                    }
            KP_CHECK(tot > 1200 && on_br == tot && on_bl == 0 && on_top == 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }
    {
        /* (e1) Stride-8 shifted `l2_y=408` (1px clear of borderless panel) 2-line ML `2u` footnote intact;
         * (e2) Oversized ML `2u` box dipping into `200px` `pm=240` art + `16px` `pm=130` seam tip detached */
        const int W = 800, H = 840;
        const int mw = W / 8, mh = H / 8;
        size_t s8_np = (size_t)mw * (size_t)mh;
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 780, 384, 4, 215, 14);
            kp_canvas_fill_rect(&c, 20, 420, 780, 820, 215);
            kp_canvas_fill_rect(&c, 20, 420, 24, 820, 14);
            kp_canvas_fill_rect(&c, 776, 420, 780, 820, 14);
            kp_canvas_fill_rect(&c, 20, 816, 780, 820, 14);
            draw_synth_h_phrase(&c, 100, 390, 45, 8, 12, 3, 14, 0);
            draw_synth_h_phrase(&c, 100, 408, 2, 8, 11, 3, 14, 0);
            int tb[4] = { 96, 388, 600, 421 };
            uint8_t *pm_s8 = (uint8_t *)calloc(2u * s8_np, 1u);
            KP_CHECK(pm_s8 != NULL);
            for (int my = 0; my < mh; my++) {
                double py = ((double)my + 0.5) * 8.0;
                for (int mx = 0; mx < mw; mx++) {
                    double px = ((double)mx + 0.5) * 8.0;
                    double dy0 = (py < 20.0) ? (20.0 - py) : ((py > 384.0) ? (py - 384.0) : -fmin(py - 20.0, 384.0 - py));
                    double dx0 = (px < 20.0) ? (20.0 - px) : ((px > 780.0) ? (px - 780.0) : -fmin(px - 20.0, 780.0 - px));
                    double sd0 = (dx0 > 0.0 && dy0 > 0.0) ? hypot(dx0 / 6.4, dy0 / 6.4) : fmax(dx0 / 6.4, dy0 / 6.4);
                    int v0 = (int)lrint((1.0 / (1.0 + exp(sd0 * 2.2))) * 240.0);
                    if (v0 > 0) pm_s8[(size_t)my * (size_t)mw + (size_t)mx] = (uint8_t)(v0 > 255 ? 255 : v0);
                    double dy1 = (py < 412.0) ? (412.0 - py) : ((py > 820.0) ? (py - 820.0) : -fmin(py - 412.0, 820.0 - py));
                    double sd1 = (dx0 > 0.0 && dy1 > 0.0) ? hypot(dx0 / 9.6, dy1 / 9.6) : fmax(dx0 / 9.6, dy1 / 9.6);
                    int v1 = (int)lrint((1.0 / (1.0 + exp(sd1 * 2.2))) * 240.0);
                    if (v1 > 0) pm_s8[s8_np + (size_t)my * (size_t)mw + (size_t)mx] = (uint8_t)(v1 > 255 ? 255 : v1);
                }
            }
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm_s8, confs, 2, NULL, NULL, 0, tb, 1, mw, mh, 255, 1, &rl), 0);
            int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
            int l1_t = 0, l1_b = 0, l2_t = 0, l2_b = 0;
            for (int y = 390; y < 402; y++)
                for (int x = 100; x < 595; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&rl, top_i, x, y)) l1_t++;
                        if (region_owns_px(&rl, bot_i, x, y)) l1_b++;
                    }
            for (int y = 408; y < 419; y++)
                for (int x = 100; x < 122; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&rl, top_i, x, y)) l2_t++;
                        if (region_owns_px(&rl, bot_i, x, y)) l2_b++;
                    }
            KP_CHECK((l1_t > 0 && l1_b == 0 && l2_t > 40 && l2_b == 0)
                  || (l1_b > 0 && l1_t == 0 && l2_b > 40 && l2_t == 0));
            kp_region_list_free(&rl); free(pm_s8); kp_canvas_free(&c);
        }
        {
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 780, 380, 4, 215, 14);
            kp_canvas_fill_rect(&c, 20, 420, 780, 820, 215);
            kp_canvas_fill_rect(&c, 20, 420, 24, 820, 14);
            kp_canvas_fill_rect(&c, 776, 420, 780, 820, 14);
            kp_canvas_fill_rect(&c, 20, 816, 780, 820, 14);
            draw_synth_h_phrase(&c, 100, 385, 45, 8, 12, 3, 14, 0);
            kp_canvas_fill_rect(&c, 130, 422, 150, 432, 14); /* 200px core panel art (pm=240) */
            kp_canvas_fill_rect(&c, 200, 415, 204, 419, 14); /* 16px seam hair tip (pm=130, <= 10% oth_tot) */
            int tb[4] = { 96, 382, 600, 434 };
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 380, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 420, 780, 820, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 414, 780, 420, 130);
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
            int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
            int n_top = 0, n_bot = 0, art_bot = 0;
            for (int y = 385; y < 397; y++)
                for (int x = 100; x < 595; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&rl, top_i, x, y)) n_top++;
                        if (region_owns_px(&rl, bot_i, x, y)) n_bot++;
                    }
            for (int y = 422; y < 432; y++)
                for (int x = 130; x < 150; x++)
                    if (region_owns_px(&rl, bot_i, x, y)) art_bot++;
            KP_CHECK(n_top > 1500 && n_bot == 0 && art_bot == 200);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
        {
            /* (e3) Oversized ML `2u` box dipping into panel-interior art whose crisp pixels sit on
             *      sigmoid edge (`p160=35%`, `p128=65%`) while its 2px halo is 100% `in_panel` ->
             *      cleanly detached (panel-art halo invariant) */
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 780, 380, 4, 215, 14);
            kp_canvas_fill_rect(&c, 20, 420, 780, 820, 215);
            kp_canvas_fill_rect(&c, 20, 420, 24, 820, 14);
            kp_canvas_fill_rect(&c, 776, 420, 780, 820, 14);
            kp_canvas_fill_rect(&c, 20, 816, 780, 820, 14);
            draw_synth_h_phrase(&c, 100, 385, 45, 8, 12, 3, 14, 0);
            /* Single 20x10 hollow panel-interior art CC (52% fill < 85%) at [140..160, 426..436]
             * with p160=35%, p128=70%, surrounded on all 4 sides by `pm=240` (`in_panel` halo = 100% > 70%!) */
            kp_canvas_fill_rect(&c, 140, 426, 160, 428, 14);
            kp_canvas_fill_rect(&c, 140, 434, 160, 436, 14);
            kp_canvas_fill_rect(&c, 140, 426, 142, 436, 14);
            kp_canvas_fill_rect(&c, 158, 426, 160, 436, 14);
            int tb[4] = { 96, 382, 600, 440 };
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 380, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 420, 780, 820, 240);
            fill_mask_rect(pm + 1 * np, W, H, 140, 426, 160, 429, 100);
            fill_mask_rect(pm + 1 * np, W, H, 140, 429, 160, 433, 140);
            fill_mask_rect(pm + 1 * np, W, H, 140, 433, 160, 436, 190);
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
            int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
            int n_top = 0, n_bot = 0, art_bot = 0;
            for (int y = 385; y < 397; y++)
                for (int x = 100; x < 595; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&rl, top_i, x, y)) n_top++;
                        if (region_owns_px(&rl, bot_i, x, y)) n_bot++;
                    }
            for (int y = 426; y < 436; y++)
                for (int x = 140; x < 160; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u && region_owns_px(&rl, bot_i, x, y)) art_bot++;
            KP_CHECK(n_top > 1500 && n_bot == 0 && art_bot == 104);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }
    {
        /* (f) Narrow `24px` 2-line footnote + `6px` side-panel skirt graze stays merged + exact D1 */
        const int W = 800, H = 800;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 780, 340, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 410, 780, 780, 4, 215, 14);
        draw_synth_h_phrase(&c, 200, 360, 3, 6, 12, 3, 14, 0);
        draw_synth_h_phrase(&c, 200, 382, 3, 6, 12, 3, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *img_m = (uint8_t *)malloc(np);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *ink1 = (uint8_t *)malloc(np), *ink2 = (uint8_t *)malloc(np);
        int32_t *aid1 = (int32_t *)calloc(np, sizeof(int32_t)), *aid2 = (int32_t *)calloc(np, sizeof(int32_t));
        uint8_t *ak1 = (uint8_t *)calloc(1024, 1u), *ak2 = (uint8_t *)calloc(1024, 1u);
        int32_t *si32 = (int32_t *)malloc(np * sizeof(int32_t));
        uint8_t *sa = (uint8_t *)malloc(np), *sb = (uint8_t *)malloc(np);
        KP_CHECK(pm && img_m && pm_m && ink1 && ink2 && aid1 && aid2 && ak1 && ak2 && si32 && sa && sb);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 340, 240);
        fill_mask_rect(pm + 0 * np, W, H, 190, 374, 206, 378, 180); /* 6px graze into u_lo=200 */
        fill_mask_rect(pm + 1 * np, W, H, 20, 410, 780, 780, 240);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                img_m[(size_t)y * (size_t)W + (size_t)(W - 1 - x)] = c.px[(size_t)y * (size_t)W + (size_t)x];
                for (int k = 0; k < 2; k++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
            }
        for (size_t i = 0; i < np; i++) {
            ink1[i] = (c.px[i] < 220u) ? 1u : 0u;
            ink2[i] = (img_m[i] < 220u) ? 1u : 0u;
        }
        kp_spmask_t p1[2] = {0}, p2[2] = {0};
        for (int k = 0; k < 2; k++) {
            p1[k].pm = pm + (size_t)k * np; p1[k].nz_box = p1[k].box = kp_sbox_mk(0, 0, W, H);
            p2[k].pm = pm_m + (size_t)k * np; p2[k].nz_box = p2[k].box = kp_sbox_mk(0, 0, W, H);
        }
        int na1 = 0, na2 = 0;
        KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(c.px, ink1, 0, W, H, 1, p1, 2, aid1, ak1, 1024, &na1, si32, sa, sb), 0);
        KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(img_m, ink2, 0, W, H, 0, p2, 2, aid2, ak2, 1024, &na2, si32, sa, sb), 0);
        KP_CHECK_EQ(na1, 1);
        KP_CHECK_EQ(na2, 1);
        int d1_diff = 0;
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                if (aid1[(size_t)y * (size_t)W + (size_t)x] != aid2[(size_t)y * (size_t)W + (size_t)(W - 1 - x)]) d1_diff++;
        KP_CHECK_EQ(d1_diff, 0);
        free(pm); free(img_m); free(pm_m); free(ink1); free(ink2);
        free(aid1); free(aid2); free(ak1); free(ak2); free(si32); free(sa); free(sb);
        kp_canvas_free(&c);
    }

    /* 25AR: Stage B10 scale-invariant & boundary geometry suite:
     *   (a) Tall vertical Japanese note flanked by BL & BR starting 4px below Top panel -> `5u` BR;
     *   (b) Mixed all-thin `4+4+4` + solid vertical note (5r+1s & 2c+1s) -> atomic `5u` BR;
     *   (c) 3-col & 2-col vertical `14x14` notes + 1-2 `4x6` furigana marks -> `5u` BR;
     *   (d) 2x-DPI (`1440x1640`) 3-part `街` (`10+4+12+4+10`) vertical note -> atomic `5u` BR;
     *   (e) Shifted stride-8 bottom-heavy `"LL"` at `l2_y=408` intact & `60px` Line 2 +
     *       `650px` art intact;
     *   (f) 2x-DPI (`1600x1600`) narrow `48px` 2-line footnote + `12px` skirt graze stays merged + exact D1 */
    {
        /* (a) Flanked vertical note starting 4px below Top panel */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 20, 20, 700, 296, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 300, 290, 800, 4, 215, 14);
        kp_canvas_draw_panel(&c, 392, 300, 700, 800, 4, 215, 14);
        for (int col = 0; col < 3; col++) {
            int cx = 308 + col * 26;
            for (int row = 0; row < 6; row++) {
                int cy = 300 + row * 18;
                kp_canvas_fill_rect(&c, cx, cy, cx + 16, cy + 2, 14);
                kp_canvas_fill_rect(&c, cx, cy + 12, cx + 16, cy + 14, 14);
                kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 14, 14);
                kp_canvas_fill_rect(&c, cx + 14, cy, cx + 16, cy + 14, 14);
                kp_canvas_fill_rect(&c, cx + 7, cy, cx + 9, cy + 14, 14);
            }
        }
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 296, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 300, 290, 800, 240);
        fill_mask_rect(pm + 2 * np, W, H, 392, 300, 700, 800, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        int br_i = -1, top_i = -1;
        for (int k = 0; k < rl.count; k++) {
            if (region_owns_px(&rl, k, 500, 500)) br_i = k;
            else if (region_owns_px(&rl, k, 350, 100)) top_i = k;
        }
        KP_CHECK(br_i >= 0 && top_i >= 0);
        int tot = 0, on_br = 0, on_top = 0;
        for (int y = 300; y < 410; y++)
            for (int x = 308; x < 380; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    tot++;
                    if (region_owns_px(&rl, br_i, x, y)) on_br++;
                    if (region_owns_px(&rl, top_i, x, y)) on_top++;
                }
        KP_CHECK(tot > 1500 && on_br == tot && on_top == 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (b) Mixed all-thin `4+4+4` + solid (5r+1s and 2c+1s) -> atomic `5u` BR */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 300, 294, 800, 4, 215, 14);
            kp_canvas_draw_panel(&c, 386, 300, 700, 800, 4, 215, 14);
            for (int col = 0; col < 3; col++) {
                int cx = 308 + col * 26;
                for (int row = 0; row < 6; row++) {
                    int cy = 300 + row * 20;
                    int solid = (sub == 0) ? (row == 5) : (col == 2);
                    if (!solid) {
                        for (int s = 0; s < 3; s++) {
                            int sx = cx + s * 6;
                            kp_canvas_fill_rect(&c, sx, cy, sx + 4, cy + 2, 14);
                            kp_canvas_fill_rect(&c, sx, cy + 14, sx + 4, cy + 16, 14);
                            kp_canvas_fill_rect(&c, sx, cy, sx + 1, cy + 16, 14);
                            kp_canvas_fill_rect(&c, sx + 3, cy, sx + 4, cy + 16, 14);
                        }
                    } else {
                        kp_canvas_fill_rect(&c, cx, cy, cx + 16, cy + 2, 14);
                        kp_canvas_fill_rect(&c, cx, cy + 14, cx + 16, cy + 16, 14);
                        kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 16, 14);
                        kp_canvas_fill_rect(&c, cx + 14, cy, cx + 16, cy + 16, 14);
                        kp_canvas_fill_rect(&c, cx + 7, cy, cx + 9, cy + 16, 14);
                    }
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 300, 294, 800, 240);
            fill_mask_rect(pm + 2 * np, W, H, 386, 300, 700, 800, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            int br_i = -1, bl_i = -1;
            for (int k = 0; k < rl.count; k++) {
                if (region_owns_px(&rl, k, 500, 500)) br_i = k;
                else if (region_owns_px(&rl, k, 100, 500)) bl_i = k;
            }
            KP_CHECK(br_i >= 0 && bl_i >= 0);
            int tot = 0, on_br = 0, on_bl = 0;
            for (int y = 300; y < 425; y++)
                for (int x = 308; x < 380; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        tot++;
                        if (region_owns_px(&rl, br_i, x, y)) on_br++;
                        if (region_owns_px(&rl, bl_i, x, y)) on_bl++;
                    }
            KP_CHECK(tot > 1500 && on_br == tot && on_bl == 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }
    {
        /* (c1) 3-col 14x14 vertical note + 1 `4x6` furigana mark;
         * (c2) 2-col 14x14 vertical note + 2 `4x6` furigana marks */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            int ncols = (sub == 0) ? 3 : 2;
            int rx0 = (sub == 0) ? 392 : 368;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 300, 294, 800, 4, 215, 14);
            kp_canvas_draw_panel(&c, rx0, 300, 700, 800, 4, 215, 14);
            for (int col = 0; col < ncols; col++) {
                int cx = ((sub == 0) ? 308 : 316) + col * 26;
                for (int row = 0; row < 6; row++) {
                    int cy = 300 + row * 18;
                    kp_canvas_fill_rect(&c, cx, cy, cx + 14, cy + 2, 14);
                    kp_canvas_fill_rect(&c, cx, cy + 12, cx + 14, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx + 12, cy, cx + 14, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx + 6, cy, cx + 8, cy + 14, 14);
                }
            }
            if (sub == 0) {
                int fy = 300 + 2 * 18 + 2;
                kp_canvas_fill_rect(&c, 376, fy, 380, fy + 2, 14);
                kp_canvas_fill_rect(&c, 376, fy + 4, 380, fy + 6, 14);
                kp_canvas_fill_rect(&c, 376, fy, 378, fy + 6, 14);
            } else {
                for (int r = 1; r <= 2; r++) {
                    int fy = 300 + r * 18 + 2;
                    kp_canvas_fill_rect(&c, 308, fy, 312, fy + 2, 14);
                    kp_canvas_fill_rect(&c, 308, fy + 4, 312, fy + 6, 14);
                    kp_canvas_fill_rect(&c, 308, fy, 310, fy + 6, 14);
                }
            }
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 300, 294, 800, 240);
            fill_mask_rect(pm + 2 * np, W, H, rx0, 300, 700, 800, 240);
            float confs[3] = { 0.95f, 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
            int br_i = -1, bl_i = -1, top_i = -1;
            for (int k = 0; k < rl.count; k++) {
                if (region_owns_px(&rl, k, 500, 500)) br_i = k;
                else if (region_owns_px(&rl, k, 100, 500)) bl_i = k;
                else if (region_owns_px(&rl, k, 350, 100)) top_i = k;
            }
            KP_CHECK(br_i >= 0 && bl_i >= 0 && top_i >= 0);
            int tot = 0, on_br = 0, on_bl = 0, on_top = 0;
            for (int y = 300; y < 410; y++)
                for (int x = 306; x < rx0 - 2; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        tot++;
                        if (region_owns_px(&rl, br_i, x, y)) on_br++;
                        if (region_owns_px(&rl, bl_i, x, y)) on_bl++;
                        if (region_owns_px(&rl, top_i, x, y)) on_top++;
                    }
            KP_CHECK(tot > 1200 && on_br == tot && on_bl == 0 && on_top == 0);
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }
    {
        /* (d) 2x-DPI (`1440x1640`) 3-part `街` (`10+4+12+4+10`) vertical note -> atomic `5u` BR */
        const int W = 1440, H = 1640;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 40, 1400, 520, 8, 215, 14);
        kp_canvas_draw_panel(&c, 40, 600, 588, 1600, 8, 215, 14);
        kp_canvas_draw_panel(&c, 792, 600, 1400, 1600, 8, 215, 14);
        for (int col = 0; col < 3; col++) {
            int cx = 616 + col * 56;
            for (int row = 0; row < 6; row++) {
                int cy = 600 + row * 36;
                kp_canvas_fill_rect(&c, cx, cy, cx + 4, cy + 28, 14);
                kp_canvas_fill_rect(&c, cx + 6, cy, cx + 10, cy + 28, 14);
                kp_canvas_fill_rect(&c, cx, cy + 12, cx + 10, cy + 16, 14);
                kp_canvas_fill_rect(&c, cx + 14, cy, cx + 18, cy + 28, 14);
                kp_canvas_fill_rect(&c, cx + 14, cy, cx + 26, cy + 4, 14);
                kp_canvas_fill_rect(&c, cx + 14, cy + 12, cx + 24, cy + 16, 14);
                kp_canvas_fill_rect(&c, cx + 14, cy + 24, cx + 26, cy + 28, 14);
                kp_canvas_fill_rect(&c, cx + 30, cy, cx + 40, cy + 4, 14);
                kp_canvas_fill_rect(&c, cx + 30, cy, cx + 34, cy + 28, 14);
                kp_canvas_fill_rect(&c, cx + 36, cy, cx + 40, cy + 28, 14);
                kp_canvas_fill_rect(&c, cx + 30, cy + 14, cx + 40, cy + 18, 14);
            }
        }
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u);
        KP_CHECK(pm != NULL);
        fill_mask_rect(pm + 0 * np, W, H, 40, 40, 1400, 520, 240);
        fill_mask_rect(pm + 1 * np, W, H, 40, 600, 588, 1600, 240);
        fill_mask_rect(pm + 2 * np, W, H, 792, 600, 1400, 1600, 240);
        float confs[3] = { 0.95f, 0.95f, 0.95f };
        kp_region_list_t rl = {0};
        KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 3, NULL, NULL, 0, NULL, 0, W, H, 255, 1, &rl), 0);
        int br_i = -1, bl_i = -1;
        for (int k = 0; k < rl.count; k++) {
            if (region_owns_px(&rl, k, 1000, 1000)) br_i = k;
            else if (region_owns_px(&rl, k, 200, 1000)) bl_i = k;
        }
        KP_CHECK(br_i >= 0 && bl_i >= 0);
        int tot = 0, on_br = 0, on_bl = 0;
        for (int y = 600; y < 820; y++)
            for (int x = 614; x < 780; x++)
                if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                    tot++;
                    if (region_owns_px(&rl, br_i, x, y)) on_br++;
                    if (region_owns_px(&rl, bl_i, x, y)) on_bl++;
                }
        KP_CHECK(tot > 8000 && on_br == tot && on_bl == 0);
        kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
    }
    {
        /* (e1) Shifted stride-8 bottom-heavy `"LL"` at `l2_y=408` stays intact;
         * (e2) 2-line ML `2u` footnote with `60px` Line 2 + `650px` art stays intact */
        const int W = 800, H = 840;
        const int mw = W / 8, mh = H / 8;
        size_t s8_np = (size_t)mw * (size_t)mh;
        {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 780, 384, 4, 215, 14);
            kp_canvas_fill_rect(&c, 20, 420, 780, 820, 215);
            kp_canvas_fill_rect(&c, 20, 420, 24, 820, 14);
            kp_canvas_fill_rect(&c, 776, 420, 780, 820, 14);
            kp_canvas_fill_rect(&c, 20, 816, 780, 820, 14);
            draw_synth_h_phrase(&c, 100, 390, 45, 8, 12, 3, 14, 0);
            for (int g = 0; g < 2; g++) {
                int gx = 100 + g * 11;
                kp_canvas_fill_rect(&c, gx, 408, gx + 2, 419, 14);
                kp_canvas_fill_rect(&c, gx, 416, gx + 8, 419, 14);
            }
            int tb[4] = { 96, 388, 600, 421 };
            uint8_t *pm_s8 = (uint8_t *)calloc(2u * s8_np, 1u);
            KP_CHECK(pm_s8 != NULL);
            for (int my = 0; my < mh; my++) {
                double py = ((double)my + 0.5) * 8.0;
                for (int mx = 0; mx < mw; mx++) {
                    double px = ((double)mx + 0.5) * 8.0;
                    double dy0 = (py < 20.0) ? (20.0 - py) : ((py > 384.0) ? (py - 384.0) : -fmin(py - 20.0, 384.0 - py));
                    double dx0 = (px < 20.0) ? (20.0 - px) : ((px > 780.0) ? (px - 780.0) : -fmin(px - 20.0, 780.0 - px));
                    double sd0 = (dx0 > 0.0 && dy0 > 0.0) ? hypot(dx0 / 6.4, dy0 / 6.4) : fmax(dx0 / 6.4, dy0 / 6.4);
                    int v0 = (int)lrint((1.0 / (1.0 + exp(sd0 * 2.2))) * 240.0);
                    if (v0 > 0) pm_s8[(size_t)my * (size_t)mw + (size_t)mx] = (uint8_t)(v0 > 255 ? 255 : v0);
                    double dy1 = (py < 412.0) ? (412.0 - py) : ((py > 820.0) ? (py - 820.0) : -fmin(py - 412.0, 820.0 - py));
                    double sd1 = (dx0 > 0.0 && dy1 > 0.0) ? hypot(dx0 / 9.6, dy1 / 9.6) : fmax(dx0 / 9.6, dy1 / 9.6);
                    int v1 = (int)lrint((1.0 / (1.0 + exp(sd1 * 2.2))) * 240.0);
                    if (v1 > 0) pm_s8[s8_np + (size_t)my * (size_t)mw + (size_t)mx] = (uint8_t)(v1 > 255 ? 255 : v1);
                }
            }
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm_s8, confs, 2, NULL, NULL, 0, tb, 1, mw, mh, 255, 1, &rl), 0);
            int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
            int l1_t = 0, l1_b = 0, l2_t = 0, l2_b = 0;
            for (int y = 390; y < 402; y++)
                for (int x = 100; x < 595; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&rl, top_i, x, y)) l1_t++;
                        if (region_owns_px(&rl, bot_i, x, y)) l1_b++;
                    }
            for (int y = 408; y < 419; y++)
                for (int x = 100; x < 122; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&rl, top_i, x, y)) l2_t++;
                        if (region_owns_px(&rl, bot_i, x, y)) l2_b++;
                    }
            KP_CHECK((l1_t > 0 && l1_b == 0 && l2_t > 60 && l2_b == 0)
                  || (l1_b > 0 && l1_t == 0 && l2_b > 60 && l2_t == 0));
            kp_region_list_free(&rl); free(pm_s8); kp_canvas_free(&c);
        }
        {
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            kp_canvas_draw_panel(&c, 20, 20, 780, 380, 4, 215, 14);
            kp_canvas_fill_rect(&c, 20, 420, 780, 820, 215);
            kp_canvas_fill_rect(&c, 20, 420, 24, 820, 14);
            kp_canvas_fill_rect(&c, 776, 420, 780, 820, 14);
            kp_canvas_fill_rect(&c, 20, 816, 780, 820, 14);
            draw_synth_h_phrase(&c, 100, 385, 45, 8, 12, 3, 14, 0);
            kp_canvas_fill_rect(&c, 100, 405, 106, 415, 14); /* 60px Line 2 in pm=130 soft skirt */
            kp_canvas_fill_rect(&c, 140, 422, 205, 432, 14); /* 650px pm=240 art */
            int tb[4] = { 96, 382, 600, 434 };
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
            KP_CHECK(pm != NULL);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 380, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 420, 780, 820, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 404, 780, 420, 130);
            float confs[2] = { 0.95f, 0.95f };
            kp_region_list_t rl = {0};
            KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pm, confs, 2, NULL, NULL, 0, tb, 1, W, H, 255, 1, &rl), 0);
            int top_i = (rl.regions[0].y0 < 100) ? 0 : 1, bot_i = 1 - top_i;
            int l1_t = 0, l1_b = 0, l2_t = 0, l2_b = 0;
            for (int y = 385; y < 397; y++)
                for (int x = 100; x < 595; x++)
                    if (c.px[(size_t)y * (size_t)W + (size_t)x] < 145u) {
                        if (region_owns_px(&rl, top_i, x, y)) l1_t++;
                        if (region_owns_px(&rl, bot_i, x, y)) l1_b++;
                    }
            for (int y = 405; y < 415; y++)
                for (int x = 100; x < 106; x++) {
                    if (region_owns_px(&rl, top_i, x, y)) l2_t++;
                    if (region_owns_px(&rl, bot_i, x, y)) l2_b++;
                }
            KP_CHECK((l1_t > 0 && l1_b == 0 && l2_t == 60 && l2_b == 0)
                  || (l1_b > 0 && l1_t == 0 && l2_b == 60 && l2_t == 0));
            kp_region_list_free(&rl); free(pm); kp_canvas_free(&c);
        }
    }
    {
        /* (f) 2x-DPI (`1600x1600`) narrow `48px` 2-line footnote + `12px` skirt graze stays merged + exact D1 */
        const int W = 1600, H = 1600;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        kp_canvas_draw_panel(&c, 40, 40, 1560, 680, 8, 215, 14);
        kp_canvas_draw_panel(&c, 40, 820, 1560, 1560, 8, 215, 14);
        draw_synth_h_phrase(&c, 400, 720, 3, 12, 24, 6, 14, 0);
        draw_synth_h_phrase(&c, 400, 764, 3, 12, 24, 6, 14, 0);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *ink = (uint8_t *)malloc(np);
        int32_t *aid = (int32_t *)calloc(np, sizeof(int32_t));
        uint8_t *ak = (uint8_t *)calloc(1024, 1u);
        int32_t *si32 = (int32_t *)malloc(np * sizeof(int32_t));
        uint8_t *sa = (uint8_t *)malloc(np), *sb = (uint8_t *)malloc(np);
        KP_CHECK(pm && ink && aid && ak && si32 && sa && sb);
        fill_mask_rect(pm + 0 * np, W, H, 40, 40, 1560, 680, 240);
        fill_mask_rect(pm + 0 * np, W, H, 380, 748, 412, 756, 180); /* 12px graze into u_lo=400 */
        fill_mask_rect(pm + 1 * np, W, H, 40, 820, 1560, 1560, 240);
        for (size_t i = 0; i < np; i++) ink[i] = (c.px[i] < 220u) ? 1u : 0u;
        kp_spmask_t p1[2] = {0};
        for (int k = 0; k < 2; k++) {
            p1[k].pm = pm + (size_t)k * np; p1[k].nz_box = p1[k].box = kp_sbox_mk(0, 0, W, H);
        }
        int na = 0;
        KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(c.px, ink, 0, W, H, 1, p1, 2, aid, ak, 1024, &na, si32, sa, sb), 0);
        KP_CHECK_EQ(na, 1);
        /* Exact D1 mirror check (`rtl = 0`) */
        kp_canvas_t cm = kp_canvas_mirror_x(&c);
        uint8_t *pm_m = (uint8_t *)calloc(2u * np, 1u);
        uint8_t *ink_m = (uint8_t *)malloc(np);
        int32_t *aid_m = (int32_t *)calloc(np, sizeof(int32_t));
        uint8_t *ak_m = (uint8_t *)calloc(1024, 1u);
        KP_CHECK(pm_m && ink_m && aid_m && ak_m);
        for (int k = 0; k < 2; k++)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] = pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
        for (size_t i = 0; i < np; i++) ink_m[i] = (cm.px[i] < 220u) ? 1u : 0u;
        kp_spmask_t p2[2] = {0};
        for (int k = 0; k < 2; k++) {
            p2[k].pm = pm_m + (size_t)k * np; p2[k].nz_box = p2[k].box = kp_sbox_mk(0, 0, W, H);
        }
        int na_m = 0;
        KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(cm.px, ink_m, 0, W, H, 0, p2, 2, aid_m, ak_m, 1024, &na_m, si32, sa, sb), 0);
        KP_CHECK_EQ(na_m, 1);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                KP_CHECK_EQ(aid[(size_t)y * (size_t)W + (size_t)x], aid_m[(size_t)y * (size_t)W + (size_t)(W - 1 - x)]);
        free(pm); free(ink); free(aid); free(ak); free(si32); free(sa); free(sb);
        free(pm_m); free(ink_m); free(aid_m); free(ak_m);
        kp_canvas_free(&c); kp_canvas_free(&cm);
    }
}

/* =========================================================================
 * T26: Stage 3D v2 (2D Character-Cell + Local Anisotropic Graph) Regression
 *      & Exact-D1 Symmetry Suite
 *
 * Covers every orthogonal stage of the 2D Cell-Graph engine:
 *   (a) Stage 2 Two-Pass IDS Consolidation (`時`/`街` centered & 1px overhang,
 *       `口`+`欠`, `こ`/`=`, `言`/`三`, dakuten `゛`, touching-word `tr >= 6` &
 *       2-letter touching English across 4px leading negative controls)
 *   (b) Stage 3 4-Neighbor Graph (3-col 2.5-deg skew `cg=2..4`, staggered-Y,
 *       1px AA skew, small in-column kana `っ`/`。`, baseline-aligned mixed-case
 *       `"To do"`, sandwiched `"1 + 2"`, collinear H-chain colon `:` / italic)
 *   (c) Stage 3b Continuity-Cut H-Headers/Footers & T/L-Junctions (1L/2L/3L,
 *       wide-tracked `hp=30`, `3,3,2 @ 0.6em`, `6,6,4 @ cg=5`, dakuten,
 *       4-panel bounded vertical gutters, T-gutter unflanked V & L-junctions,
 *       3-row vertical paragraph breaks, ragged-H negative controls)
 *   (d) Stage 4 Ruby Absorption (`wall_crisp`, 8-per-6 staggered ruby, ryo-ruby
 *       1x/2x dark+light, short top ruby + drawn wall/panel-wing barrier),
 *       gap-ordered `<= 5*max_ch` V-block width-cap, 1-char & 2-char trailing
 *       stubs, page-edge bleeding-artwork OOB negative control, `15x10` wide-kana
 *   (e) 100-Case Randomized Exact-0-ULP D1 Mirror-Symmetry Fuzz
 * ========================================================================= */
static void t26_draw_box(kp_canvas_t *c, int x, int y, int gw, int gh, int b, int cross, uint8_t fg) {
    kp_canvas_fill_rect(c, x, y, x + gw, y + b, fg);
    kp_canvas_fill_rect(c, x, y + gh - b, x + gw, y + gh, fg);
    kp_canvas_fill_rect(c, x, y, x + b, y + gh, fg);
    kp_canvas_fill_rect(c, x + gw - b, y, x + gw, y + gh, fg);
    if (cross && gw >= 3 * b) {
        int mx = x + (gw - b) / 2;
        kp_canvas_fill_rect(c, mx, y, mx + b, y + gh, fg);
    }
}

static void t26_run_s3d_d1(
    const kp_canvas_t *c, const uint8_t *pm, int K, int is_dark,
    int *out_na, uint8_t *out_ak, int32_t *out_aid
) {
    int W = c->w, H = c->h;
    size_t np = (size_t)W * (size_t)H;
    uint8_t *ink = (uint8_t *)malloc(np), *sa = (uint8_t *)malloc(np), *sb = (uint8_t *)malloc(np);
    int32_t *si32 = (int32_t *)malloc(np * sizeof(int32_t));
    kp_canvas_t cm = kp_canvas_mirror_x(c);
    uint8_t *pm_m = (uint8_t *)malloc((size_t)K * np), *ink_m = (uint8_t *)malloc(np);
    int32_t *aid_m = (int32_t *)calloc(np, sizeof(int32_t));
    uint8_t *ak_m = (uint8_t *)calloc(1024, 1u);
    KP_CHECK(ink && sa && sb && si32 && pm_m && ink_m && aid_m && ak_m);
    for (size_t i = 0; i < np; i++) {
        ink[i] = is_dark ? (c->px[i] > 35u ? 1u : 0u) : (c->px[i] < 220u ? 1u : 0u);
        ink_m[i] = is_dark ? (cm.px[i] > 35u ? 1u : 0u) : (cm.px[i] < 220u ? 1u : 0u);
    }
    for (int k = 0; k < K; k++) {
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                pm_m[(size_t)k * np + (size_t)y * (size_t)W + (size_t)(W - 1 - x)] =
                    pm[(size_t)k * np + (size_t)y * (size_t)W + (size_t)x];
            }
        }
    }
    kp_spmask_t p1[6] = {0}, p2[6] = {0};
    for (int k = 0; k < K; k++) {
        p1[k].pm = (uint8_t *)(pm + (size_t)k * np);
        p1[k].nz_box = p1[k].box = kp_sbox_mk(0, 0, W, H);
        p2[k].pm = pm_m + (size_t)k * np;
        p2[k].nz_box = p2[k].box = kp_sbox_mk(0, 0, W, H);
    }
    memset(out_aid, 0, np * sizeof(int32_t));
    memset(out_ak, 0, 1024);
    int na1 = 0, na2 = 0;
    KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(c->px, ink, is_dark, W, H, 1, p1, K, out_aid, out_ak, 1024, &na1, si32, sa, sb), 0);
    KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(cm.px, ink_m, is_dark, W, H, 0, p2, K, aid_m, ak_m, 1024, &na2, si32, sa, sb), 0);
    KP_CHECK_EQ(na1, na2);
    for (int a = 1; a <= na1; a++) KP_CHECK_EQ(out_ak[a], ak_m[a]);
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            KP_CHECK_EQ(out_aid[(size_t)y * (size_t)W + (size_t)x],
                        aid_m[(size_t)y * (size_t)W + (size_t)(W - 1 - x)]);
        }
    }
    *out_na = na1;
    free(ink); free(sa); free(sb); free(si32);
    free(pm_m); free(ink_m); free(aid_m); free(ak_m); kp_canvas_free(&cm);
}

static void test_t26_stage3d_v2_cell_graph_and_r9_torture(void) {
    /* (a1) Multi-part IDS kanji (`時`/`街` centered & 1px overhang) + `口`+`欠` */
    for (int ov = 0; ov <= 1; ov++) {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 300, 290, 800, 4, 215, 14);
        kp_canvas_draw_panel(&c, 430, 300, 700, 800, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 300, 290, 800, 240);
        fill_mask_rect(pm + 2 * np, W, H, 430, 300, 700, 800, 240);
        for (int col = 0; col < 2; col++) {
            int bx = 320 + col * 36;
            for (int r = 0; r < 6; r++) {
                int y = 310 + r * 24;
                if (r % 2 == 0) {
                    t26_draw_box(&c, bx, y, 6, 18, 2, 0, 14);
                    t26_draw_box(&c, bx + 8, y - ov, 10, 8, 2, 0, 14);
                    t26_draw_box(&c, bx + 8, y + 10 + ov, 10, 8, 2, 0, 14);
                } else {
                    t26_draw_box(&c, bx, y, 5, 18, 1, 0, 14);
                    t26_draw_box(&c, bx + 7, y, 7, 8, 1, 0, 14);
                    t26_draw_box(&c, bx + 7, y + 10, 7, 8, 1, 0, 14);
                    t26_draw_box(&c, bx + 16, y, 5, 18, 1, 0, 14);
                }
            }
        }
        int na = 0;
        t26_run_s3d_d1(&c, pm, 3, 0, &na, ak, aid);
        KP_CHECK_EQ(na, 1);
        KP_CHECK_EQ(ak[1], 5u);
        free(pm); free(aid); kp_canvas_free(&c);
    }

    /* (a2) Stacked CJK `10x14` (`こ`/`=`) + `20x27` (`言`/`三`) vs touching English pairs across 4px leading */
    for (int sub = 0; sub < 2; sub++) {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 20, 20, 700, 310, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 430, 700, 800, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 310, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 430, 700, 800, 240);
        if (sub == 0) {
            /* 3 separate 2-part `10x14` lines separated by 15px gap -> 3 separate `4u` notes */
            for (int ln = 0; ln < 3; ln++) {
                int cy = 326 + ln * 29;
                for (int ch = 0; ch < 5; ch++) {
                    int cx = 248 + ch * 16;
                    kp_canvas_fill_rect(&c, cx, cy, cx + 10, cy + 2, 14);
                    kp_canvas_fill_rect(&c, cx, cy + 4, cx + 10, cy + 6, 14);
                    kp_canvas_fill_rect(&c, cx, cy, cx + 2, cy + 6, 14);
                    kp_canvas_fill_rect(&c, cx, cy + 8, cx + 10, cy + 10, 14);
                    kp_canvas_fill_rect(&c, cx, cy + 12, cx + 10, cy + 14, 14);
                    kp_canvas_fill_rect(&c, cx + 8, cy + 8, cx + 10, cy + 14, 14);
                }
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
            KP_CHECK_EQ(na, 3);
            KP_CHECK(ak[1] == 4u && ak[2] == 4u && ak[3] == 4u);
        } else {
            /* 3-line English footnote with 16x9 multi-stroke touching pairs (`tr>=6`) across 4px leading
             * AND a 1px-overhang colon `:` mid-line -> MUST stay 1 atomic `4u` block (zero mid-line tear!) */
            for (int ln = 0; ln < 3; ln++) {
                int ly = 330 + ln * 13;
                draw_synth_h_phrase(&c, 120, ly, 8, 7, 9, 2, 14, 0);
                /* 16x9 touching pair (`4` vertical stems => `tr >= 6`) at x=196..212 */
                kp_canvas_fill_rect(&c, 196, ly + 4, 212, ly + 5, 14);
                for (int st = 0; st < 4; st++) kp_canvas_fill_rect(&c, 196 + st * 4, ly, 198 + st * 4, ly + 9, 14);
                /* Colon `:` (2x5) at x=214..216 */
                kp_canvas_fill_rect(&c, 214, ly + 2, 216, ly + 4, 14);
                kp_canvas_fill_rect(&c, 214, ly + 5, 216, ly + 7, 14);
                draw_synth_h_phrase(&c, 219, ly, 10, 7, 9, 2, 14, 0);
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
            KP_CHECK_EQ(na, 1);
            KP_CHECK_EQ(ak[1], 4u);
            KP_CHECK_EQ(aid[(size_t)331 * (size_t)W + 121u], 1);
            KP_CHECK_EQ(aid[(size_t)331 * (size_t)W + 197u], 1);
            KP_CHECK_EQ(aid[(size_t)331 * (size_t)W + 283u], 1);
        }
        free(pm); free(aid); kp_canvas_free(&c);
    }

    /* (b1) 3-col 2.5-deg skew (`cg=2,3,4`), staggered-Y, 1px AA halo skew, and small in-column kana `っ`/`。` */
    for (int tc = 0; tc < 6; tc++) {
        const int W = 800, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 20, 40, 280, 780, 4, 215, 14);
        kp_canvas_draw_panel(&c, 520, 40, 780, 780, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 20, 40, 280, 780, 240);
        fill_mask_rect(pm + 1 * np, W, H, 520, 40, 780, 780, 240);
        if (tc < 5) {
            int cg = (tc < 3) ? (2 + tc) : ((tc == 3) ? 3 : 4);
            for (int col = 0; col < 3; col++) {
                for (int r = 0; r < 6; r++) {
                    int sx = (tc == 3) ? 0 : -(r * 2) / 3;
                    int yoff = (tc == 3 && col == 1) ? 9 : 0;
                    int x = 350 + col * (20 + cg) + sx;
                    int y = 200 + r * 22 + yoff;
                    if (tc == 4) kp_canvas_fill_rect(&c, x - 1, y - 1, x + 21, y + 21, 175);
                    t26_draw_box(&c, x, y, 20, 20, 2, 1, 14);
                }
            }
        } else {
            /* 3-col vertical note with 10x10 small kana (`っ`/`。`) at bottom-right inside col 0 */
            for (int col = 0; col < 3; col++) {
                for (int r = 0; r < 4; r++) {
                    int x = 340 + col * 30, y = 200 + r * 23;
                    if (col == 0 && (r == 1 || r == 3)) t26_draw_box(&c, x + 9, y + 10, 10, 10, 2, 0, 14);
                    else t26_draw_box(&c, x, y, 20, 20, 2, 1, 14);
                }
            }
        }
        int na = 0;
        t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
        KP_CHECK_EQ(na, 1);
        KP_CHECK_EQ(ak[1], 5u);
        free(pm); free(aid); kp_canvas_free(&c);
    }

    /* (b2) Baseline-aligned mixed-case Latin `"To do"` & sandwiched `"1 + 2"` in horizontal gutter -> `4u` */
    for (int sub = 0; sub < 2; sub++) {
        const int W = 720, H = 840;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 20, 20, 240, 820, 4, 215, 14);
        kp_canvas_draw_panel(&c, 244, 20, 700, 330, 4, 215, 14);
        kp_canvas_draw_panel(&c, 244, 425, 700, 820, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 240, 820, 240);
        fill_mask_rect(pm + 1 * np, W, H, 244, 20, 700, 330, 240);
        fill_mask_rect(pm + 2 * np, W, H, 244, 425, 700, 820, 240);
        for (int ln = 0; ln < 4; ln++) {
            if (sub == 0) {
                int ly = 336 + ln * 20;
                t26_draw_box(&c, 248, ly, 10, 16, 2, 1, 14);
                t26_draw_box(&c, 260, ly + 8, 5, 8, 1, 0, 14);
                t26_draw_box(&c, 267, ly, 10, 16, 2, 1, 14);
                t26_draw_box(&c, 279, ly + 8, 5, 8, 1, 0, 14);
            } else {
                int ly = 336 + ln * 18;
                t26_draw_box(&c, 248, ly, 10, 14, 2, 1, 14);
                kp_canvas_fill_rect(&c, 260, ly + 6, 265, ly + 8, 14);
                kp_canvas_fill_rect(&c, 262, ly + 4, 263, ly + 11, 14);
                t26_draw_box(&c, 267, ly, 10, 14, 2, 1, 14);
            }
        }
        int na = 0;
        t26_run_s3d_d1(&c, pm, 3, 0, &na, ak, aid);
        KP_CHECK_EQ(na, 1);
        KP_CHECK_EQ(ak[1], 4u);
        free(pm); free(aid); kp_canvas_free(&c);
    }

    /* (c1) Stage 3b Continuity-Cut H-Headers/Footers above V-stems (ALL 6 R9 #3 variants + bounded 4-panel + T-gutter) */
    for (int tc = 0; tc < 9; tc++) {
        int W = (tc < 6) ? 1000 : 720, H = (tc < 6) ? 1000 : 820;
        int K = (tc < 6) ? 2 : ((tc == 6) ? 4 : 3);
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc((size_t)K * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        int hx_c = 0, hy_c = 0, vx_c = 0, vy_c = 0;
        if (tc < 6) {
            kp_canvas_draw_panel(&c, 20, 40, 220, 960, 4, 215, 14);
            kp_canvas_draw_panel(&c, 780, 40, 980, 960, 4, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 20, 40, 220, 960, 240);
            fill_mask_rect(pm + 1 * np, W, H, 780, 40, 980, 960, 240);
            int n_hl = (tc == 0) ? 3 : ((tc == 1 || tc == 2) ? 1 : 2);
            int hp = (tc == 2) ? 30 : 24, vp = (tc == 2) ? 36 : ((tc == 4) ? 25 : 30);
            int gap_hv = (tc == 3) ? 12 : 14, h_y0 = 200;
            for (int hl = 0; hl < n_hl; hl++)
                for (int hc = 0; hc < 6; hc++)
                    t26_draw_box(&c, 360 + hc * hp, h_y0 + hl * 28, 20, 20, 2, 1, 14);
            int v_y0 = h_y0 + (n_hl - 1) * 28 + 20 + gap_hv;
            int rows[3] = { 4, 4, 4 };
            if (tc == 3) { rows[0] = 3; rows[1] = 3; rows[2] = 2; }
            else if (tc == 4) { rows[0] = 6; rows[1] = 6; rows[2] = 4; }
            else if (tc == 5) { rows[0] = 5; rows[1] = 5; rows[2] = 5; }
            for (int col = 0; col < 3; col++) {
                for (int r = 0; r < rows[col]; r++) {
                    int x = 360 + col * vp, y = v_y0 + r * 24;
                    t26_draw_box(&c, x, y, 20, 20, 2, 1, 14);
                    if (tc == 5 && col == 0 && r == 0) {
                        kp_canvas_fill_rect(&c, x + 21, y + 1, x + 23, y + 6, 14);
                        kp_canvas_fill_rect(&c, x + 24, y + 1, x + 26, y + 6, 14);
                    }
                }
            }
            hx_c = 361; hy_c = h_y0 + 1; vx_c = 361; vy_c = v_y0 + 25;
        } else if (tc == 6) {
            /* 4-panel bounded vertical gutter with 7-char H header */
            kp_canvas_draw_panel(&c, 20, 20, 700, 236, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 280, 276, 388, 4, 215, 14);
            kp_canvas_draw_panel(&c, 360, 280, 700, 388, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 396, 700, 800, 4, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 236, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 280, 276, 388, 240);
            fill_mask_rect(pm + 2 * np, W, H, 360, 280, 700, 388, 240);
            fill_mask_rect(pm + 3 * np, W, H, 20, 396, 700, 800, 240);
            for (int hc = 0; hc < 7; hc++) t26_draw_box(&c, 286 + hc * 20, 258, 14, 14, 2, 1, 14);
            for (int r = 1; r < 6; r++)
                for (int vc = 0; vc < 3; vc++) t26_draw_box(&c, 286 + vc * 24, 258 + r * 19, 14, 14, 2, 1, 14);
            hx_c = 286 + 6 * 20 + 1; hy_c = 259; vx_c = 287; vy_c = 258 + 2 * 19 + 1;
        } else {
            /* T-gutter top H header (tc=7) & bottom H footer (tc=8) beside 3-col V stem */
            kp_canvas_draw_panel(&c, 20, 20, 700, 240, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 290, 280, 800, 4, 215, 14);
            kp_canvas_draw_panel(&c, 460, 290, 700, 800, 4, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 240, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 290, 280, 800, 240);
            fill_mask_rect(pm + 2 * np, W, H, 460, 290, 700, 800, 240);
            int hy = (tc == 7) ? 256 : 420, vy = (tc == 7) ? 286 : 280;
            for (int hc = 0; hc < 6; hc++) t26_draw_box(&c, 305 + hc * 22, hy, 16, 16, 2, 1, 14);
            for (int col = 0; col < 3; col++)
                for (int r = 0; r < 5; r++) t26_draw_box(&c, 305 + col * 28, vy + r * 22, 16, 16, 2, 1, 14);
            hx_c = 305 + 5 * 22 + 1; hy_c = hy + 1; vx_c = 306; vy_c = vy + 2 * 22 + 1;
        }
        int na = 0;
        t26_run_s3d_d1(&c, pm, K, 0, &na, ak, aid);
        int32_t ah = aid[(size_t)hy_c * (size_t)W + (size_t)hx_c];
        int32_t av = aid[(size_t)vy_c * (size_t)W + (size_t)vx_c];
        KP_CHECK_EQ(na, 2);
        KP_CHECK(ah > 0 && av > 0 && ah != av && ak[ah] == 4u && ak[av] == 5u);
        free(pm); free(aid); kp_canvas_free(&c);
    }

    /* (c2) Unflanked ragged-H negative controls (`7/7/7/3`, `12/10/3/11/8`, `12/3/3/3`) -> MUST stay 1 `4u` */
    for (int sub = 0; sub < 3; sub++) {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 20, 20, 230, 800, 4, 215, 14);
        kp_canvas_draw_panel(&c, 240, 20, 700, 300, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 230, 800, 240);
        fill_mask_rect(pm + 1 * np, W, H, 240, 20, 700, 300, 240);
        if (sub == 0) {
            static const int cnts[4] = { 7, 7, 7, 3 };
            for (int r = 0; r < 4; r++)
                for (int k = 0; k < cnts[r]; k++) t26_draw_box(&c, 260 + k * 20, 330 + r * 18, 10, 14, 2, 1, 14);
        } else if (sub == 1) {
            static const int nch[5] = { 12, 10, 3, 11, 8 };
            for (int r = 0; r < 5; r++) {
                int lw = nch[r] * 9 - 2, x0 = 314 - lw / 2, ly = 330 + r * 19;
                for (int k = 0; k < nch[r]; k++) {
                    int gh = (k == 0) ? 15 : 13;
                    t26_draw_box(&c, x0 + k * 9, ly + (15 - gh), 7, gh, 2, 1, 14);
                }
            }
        } else {
            for (int k = 0; k < 12; k++) t26_draw_box(&c, 260 + k * 7, 330, 5, 14, 1, 1, 14);
            for (int r = 1; r <= 3; r++)
                for (int k = 0; k < 3; k++) t26_draw_box(&c, 260 + k * 7, 330 + r * 18, 5, 14, 1, 1, 14);
        }
        int na = 0;
        t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
        KP_CHECK_EQ(na, 1);
        KP_CHECK_EQ(ak[1], 4u);
        free(pm); free(aid); kp_canvas_free(&c);
    }

    /* (d1) Ruby absorption (8-per-6 staggered ruby, ryo-ruby light+dark@2x, short top ruby + wall/wing barrier) */
    for (int sub = 0; sub < 4; sub++) {
        int dpi = (sub == 2) ? 2 : 1;
        int is_dark = (sub == 2) ? 1 : 0;
        uint8_t bg = is_dark ? 10u : 255u, pfill = is_dark ? 45u : 215u, fg = is_dark ? 242u : 14u;
        int W = ((sub == 0) ? 800 : 720) * dpi, H = 820 * dpi;
        int K = (sub == 0) ? 2 : 3;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, bg);
        uint8_t *pm = (uint8_t *)calloc((size_t)K * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        if (sub == 0) {
            kp_canvas_draw_panel(&c, 20, 40, 280, 780, 4, pfill, fg);
            kp_canvas_draw_panel(&c, 520, 40, 780, 780, 4, pfill, fg);
            fill_mask_rect(pm + 0 * np, W, H, 20, 40, 280, 780, 240);
            fill_mask_rect(pm + 1 * np, W, H, 520, 40, 780, 780, 240);
            for (int col = 0; col < 2; col++) {
                int cx = 360 + col * 34;
                for (int r = 0; r < 6; r++) t26_draw_box(&c, cx, 200 + r * 24, 18, 18, 2, 1, fg);
                for (int f = 0; f < 8; f++) t26_draw_box(&c, cx + 21, 202 + f * 17, 9, 9, 2, 0, fg);
            }
        } else if (sub == 1 || sub == 2) {
            kp_canvas_draw_panel(&c, 20 * dpi, 20 * dpi, 700 * dpi, 286 * dpi, 4 * dpi, pfill, fg);
            kp_canvas_draw_panel(&c, 20 * dpi, 300 * dpi, 290 * dpi, 800 * dpi, 4 * dpi, pfill, fg);
            kp_canvas_draw_panel(&c, 390 * dpi, 300 * dpi, 700 * dpi, 800 * dpi, 4 * dpi, pfill, fg);
            fill_mask_rect(pm + 0 * np, W, H, 20 * dpi, 20 * dpi, 700 * dpi, 286 * dpi, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20 * dpi, 300 * dpi, 290 * dpi, 800 * dpi, 240);
            fill_mask_rect(pm + 2 * np, W, H, 390 * dpi, 300 * dpi, 700 * dpi, 800 * dpi, 240);
            for (int r = 0; r < 6; r++) {
                int cy = (302 + r * 20) * dpi;
                t26_draw_box(&c, 331 * dpi, cy, 16 * dpi, 16 * dpi, 2 * dpi, 1, fg);
                t26_draw_box(&c, 320 * dpi, cy + 3 * dpi, 9 * dpi, 9 * dpi, 2 * dpi, 0, fg);
                t26_draw_box(&c, 349 * dpi, cy + 3 * dpi, 9 * dpi, 9 * dpi, 2 * dpi, 0, fg);
            }
        } else {
            /* Short top ruby + drawn vertical barrier below ruby -> MUST stay 2 separate `5u` notes */
            kp_canvas_draw_panel(&c, 20, 20, 700, 286, 4, pfill, fg);
            kp_canvas_draw_panel(&c, 20, 300, 290, 800, 4, pfill, fg);
            kp_canvas_draw_panel(&c, 380, 300, 700, 800, 4, pfill, fg);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 286, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 300, 290, 800, 240);
            fill_mask_rect(pm + 2 * np, W, H, 380, 300, 700, 800, 240);
            for (int r = 0; r < 10; r++) {
                t26_draw_box(&c, 304, 302 + r * 20, 16, 16, 2, 1, fg);
                t26_draw_box(&c, 342, 312 + r * 20, 16, 16, 2, 1, fg);
            }
            for (int f = 0; f < 3; f++) t26_draw_box(&c, 322, 302 + f * 14, 10, 10, 2, 0, fg);
            kp_canvas_fill_rect(&c, 324, 355, 328, 530, fg);
        }
        int na = 0;
        t26_run_s3d_d1(&c, pm, K, is_dark, &na, ak, aid);
        if (sub == 3) {
            KP_CHECK_EQ(na, 2);
            KP_CHECK(ak[1] == 5u && ak[2] == 5u);
        } else {
            KP_CHECK_EQ(na, 1);
            KP_CHECK_EQ(ak[1], 5u);
        }
        free(pm); free(aid); kp_canvas_free(&c);
    }

    /* (d2) Gap-ordered `<= 5*max_ch` V-block width-cap, 1-char & 2-char stubs, 15x10 wide-kana,
     *      and bleeding bottom-edge artwork OOB negative control */
    for (int sub = 0; sub < 4; sub++) {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 20, 20, 700, 240, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 290, 230, 800, 4, 215, 14);
        kp_canvas_draw_panel(&c, 450, 290, 700, 800, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 240, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 290, 230, 800, 240);
        fill_mask_rect(pm + 2 * np, W, H, 450, 290, 700, 800, 240);
        if (sub == 0) {
            /* 7 cols across 164px (`> 5*max_ch=140`) with tighter 10px intra-block gaps & 16px inter-block gap */
            static const int col_x[7] = { 250, 274, 304, 328, 352, 376, 400 };
            for (int col = 0; col < 7; col++) {
                for (int r = 0; r < 3; r++) t26_draw_box(&c, col_x[col], 300 + r * 18, 14, 14, 2, 1, 14);
                if (col >= 2)
                    for (int r = 0; r < 6; r++) t26_draw_box(&c, col_x[col], 368 + r * 18, 14, 14, 2, 1, 14);
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, 3, 0, &na, ak, aid);
            KP_CHECK_EQ(na, 2);
            KP_CHECK(ak[1] == 5u && ak[2] == 5u);
            KP_CHECK_EQ(aid[(size_t)301 * (size_t)W + 305u], aid[(size_t)369 * (size_t)W + 305u]);
        } else if (sub == 1) {
            /* 2-col x 6-row + TWO adjacent top-flush 2-char stubs (`6,6,2,2`) + 1-char stub -> 1 atomic `5u` */
            for (int r = 0; r < 6; r++) {
                t26_draw_box(&c, 372, 300 + r * 18, 14, 14, 2, 1, 14);
                t26_draw_box(&c, 398, 300 + r * 18, 14, 14, 2, 1, 14);
            }
            for (int r = 0; r < 2; r++) {
                t26_draw_box(&c, 346, 300 + r * 18, 14, 14, 2, 1, 14);
                t26_draw_box(&c, 320, 300 + r * 18, 14, 14, 2, 1, 14);
            }
            t26_draw_box(&c, 294, 300, 14, 14, 2, 1, 14);
            int na = 0;
            t26_run_s3d_d1(&c, pm, 3, 0, &na, ak, aid);
            KP_CHECK_EQ(na, 1);
            KP_CHECK_EQ(ak[1], 5u);
            KP_CHECK_EQ(aid[(size_t)301 * (size_t)W + 295u], 1);
            KP_CHECK_EQ(aid[(size_t)301 * (size_t)W + 321u], 1);
            KP_CHECK_EQ(aid[(size_t)301 * (size_t)W + 347u], 1);
            KP_CHECK_EQ(aid[(size_t)391 * (size_t)W + 399u], 1);
        } else if (sub == 2) {
            /* 2+2 vertical `15x10` wide-kana (`口`/`ロ` hollow boxes, <= 2:1!) -> 1 atomic `5u` */
            static const int ry[4] = { 300, 313, 335, 348 };
            for (int col = 0; col < 3; col++)
                for (int r = 0; r < 4; r++) t26_draw_box(&c, 307 + col * 21, ry[r], 15, 10, 2, 0, 14);
            int na = 0;
            t26_run_s3d_d1(&c, pm, 3, 0, &na, ak, aid);
            KP_CHECK_EQ(na, 1);
            KP_CHECK_EQ(ak[1], 5u);
        } else {
            /* Bleeding bottom-edge petals touching `y = H` with 91.6% clean upper margin (< 95% OOB guard) -> `na = 0` */
            for (int k = 0; k < 10; k++) {
                t26_draw_box(&c, 250 + k * 16, H - 16, 12, 16, 2, 1, 14);
                kp_canvas_fill_rect(&c, 250 + k * 16 + 5, H - 18, 250 + k * 16 + 6, H - 16, 165);
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, 3, 0, &na, ak, aid);
            KP_CHECK_EQ(na, 0);
        }
        free(pm); free(aid); kp_canvas_free(&c);
    }

    /* (f) Targeted Stage 3D v2 & Stage 5 Invariants (2x-DPI a2 detach/promote caps, dense-ruby wall exclusion,
     *     1.5:1 solid dash adjacency, touching-word flag16, Pass 2A vertical IDS, Step 3b Rules 2 & 3,
     *     vertical edge OOB guard, collinear colon-split H merge, and 28%*em satellite reach) */
    {
        /* (f1) 2x DPI (1600x1600) `a2` detach: `50px` noncore tip (`>24, <=96`) detaches; `10x10` 88% speck (`100>96`) stays! */
        const int W = 1600, H = 1600;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), *ink = (uint8_t *)malloc(np), ak[1024] = {0};
            uint8_t *sa = (uint8_t *)malloc(np), *sb = (uint8_t *)malloc(np);
            int32_t *aid = (int32_t *)calloc(np, sizeof(int32_t)), *si32 = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && ink && sa && sb && aid && si32);
            kp_canvas_draw_panel(&c, 40, 40, 1560, 680, 6, 215, 14);
            kp_canvas_draw_panel(&c, 40, 820, 1560, 1560, 6, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 40, 40, 1560, 680, 240);
            fill_mask_rect(pm + 1 * np, W, H, 40, 820, 1560, 1560, 240);
            for (int k = 0; k < 10; k++) t26_draw_box(&c, 300 + k * 36, 730, 28, 32, 4, 1, 14);
            kp_canvas_fill_rect(&c, 300, 620, 324, 645, 14); /* 600px panel-core art (`pm=240`) */
            if (sub == 0) {
                kp_canvas_fill_rect(&c, 340, 684, 345, 694, 14); /* 50px noncore tip (`pm=120`) */
                fill_mask_rect(pm + 0 * np, W, H, 336, 680, 350, 698, 120);
            } else {
                kp_canvas_fill_rect(&c, 340, 684, 350, 694, 14); /* 10x10 88% block (`< solid_min_dim=16`) */
                kp_canvas_fill_rect(&c, 344, 688, 347, 692, 255);
                fill_mask_rect(pm + 0 * np, W, H, 336, 680, 354, 687, 160);
                fill_mask_rect(pm + 0 * np, W, H, 336, 687, 354, 698, 130);
            }
            for (size_t i = 0; i < np; i++) {
                ink[i] = (c.px[i] < 220u) ? 1u : 0u;
                int x = (int)(i % (size_t)W), y = (int)(i / (size_t)W);
                if (c.px[i] < 145u && x >= 295 && x < 700
                    && ((y >= 725 && y < 770) || (y >= 615 && y < 650) || (y >= 682 && y < 698))) {
                    aid[i] = 1;
                }
            }
            ak[1] = 2u;
            int na = 1;
            kp_spmask_t pa[2];
            memset(pa, 0, sizeof(pa));
            for (int k = 0; k < 2; k++) { pa[k].pm = pm + (size_t)k * np; pa[k].nz_box = pa[k].box = kp_sbox_mk(0, 0, W, H); }
            KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(c.px, ink, 0, W, H, 1, pa, 2, aid, ak, 1024, &na, si32, sa, sb), 0);
            if (sub == 0) { KP_CHECK_EQ(na, 2); KP_CHECK_EQ(ak[2], 4u); }
            else { KP_CHECK_EQ(na, 1); }
            free(pm); free(ink); free(sa); free(sb); free(aid); free(si32); kp_canvas_free(&c);
        }
    }
    {
        /* (f2) `a2` promote `5*max_ch` cap + `expands` guard (`sub=0`) & strict-majority `a2` clearing (`sub=1`) */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), *ink = (uint8_t *)malloc(np), ak[1024] = {0};
            uint8_t *sa = (uint8_t *)malloc(np), *sb = (uint8_t *)malloc(np);
            int32_t *aid = (int32_t *)calloc(np, sizeof(int32_t)), *si32 = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && ink && sa && sb && aid && si32);
            kp_canvas_draw_panel(&c, 20, 20, 700, 260, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, 470, 700, 800, 4, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 260, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, 470, 700, 800, 240);
            int na = 0;
            if (sub == 0) {
                /* 5 lines spanning y=300..438 (138px <= 5*28=140); a=1 expands 2px top+bot -> 142 > 140 -> abort! */
                for (int r = 0; r < 5; r++)
                    for (int k = 0; k < 8; k++) t26_draw_box(&c, 200 + k * 20, 300 + r * 30, 14, 18, 2, 1, 14);
                kp_canvas_fill_rect(&c, 178, 298, 180, 300, 14);
                kp_canvas_fill_rect(&c, 178, 438, 180, 440, 14);
                for (size_t i = 0; i < np; i++) {
                    ink[i] = (c.px[i] < 220u) ? 1u : 0u;
                    int x = (int)(i % (size_t)W), y = (int)(i / (size_t)W);
                    if (c.px[i] < 145u && x >= 176 && x < 370 && y >= 296 && y <= 442) aid[i] = 1;
                }
                ak[1] = 2u; na = 1;
            } else {
                /* a=1 covers bi=0 (y=340) + panel-core CC; a=2 covers <=50% of bi=1 (y=390) + 4px of same CC! */
                for (int k = 0; k < 10; k++) t26_draw_box(&c, 200 + k * 18, 340, 14, 14, 2, 1, 14);
                for (int k = 0; k < 6; k++) t26_draw_box(&c, 200 + k * 18, 390, 14, 14, 2, 1, 14);
                kp_canvas_fill_rect(&c, 220, 210, 236, 226, 14); /* 256px panel-core CC shared by a=1 & a=2 */
                kp_canvas_fill_rect(&c, 450, 390, 495, 410, 14); /* 900px gutter ink for a=2 so a=2 maj < 50% */
                for (size_t i = 0; i < np; i++) {
                    ink[i] = (c.px[i] < 220u) ? 1u : 0u;
                    int x = (int)(i % (size_t)W), y = (int)(i / (size_t)W);
                    if (c.px[i] >= 145u) continue;
                    if (y >= 338 && y <= 356 && x >= 198 && x < 390) aid[i] = 1;
                    else if (y >= 388 && y <= 414 && x >= 198 && x < 500) aid[i] = 2;
                    else if (y >= 210 && y < 226 && x >= 220 && x < 236) aid[i] = (x < 234) ? 1 : 2;
                }
                ak[1] = 2u; ak[2] = 2u; na = 2;
            }
            kp_spmask_t pa[2];
            memset(pa, 0, sizeof(pa));
            for (int k = 0; k < 2; k++) { pa[k].pm = pm + (size_t)k * np; pa[k].nz_box = pa[k].box = kp_sbox_mk(0, 0, W, H); }
            KP_CHECK_EQ(kp_seg_contract_gutter_note_atoms(c.px, ink, 0, W, H, 1, pa, 2, aid, ak, 1024, &na, si32, sa, sb), 0);
            if (sub == 0) { KP_CHECK_EQ(na, 1); }
            else { KP_CHECK_EQ(na, 3); KP_CHECK_EQ(ak[3], 4u); }
            free(pm); free(ink); free(sa); free(sb); free(aid); free(si32); kp_canvas_free(&c);
        }
    }
    {
        /* (f3) Tightly-packed furigana (83% vertical ink density) excluded from `wall_crisp` -> 1 atomic `5u` */
        const int W = 800, H = 820;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 20, 40, 280, 780, 4, 215, 14);
        kp_canvas_draw_panel(&c, 520, 40, 780, 780, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 20, 40, 280, 780, 240);
        fill_mask_rect(pm + 1 * np, W, H, 520, 40, 780, 780, 240);
        for (int r = 0; r < 6; r++) {
            t26_draw_box(&c, 350, 200 + r * 24, 18, 18, 2, 1, 14);
            t26_draw_box(&c, 384, 200 + r * 24, 18, 18, 2, 1, 14);
        }
        for (int f = 0; f < 11; f++) t26_draw_box(&c, 371, 200 + f * 12, 10, 10, 2, 0, 14);
        int na = 0;
        t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
        KP_CHECK_EQ(na, 1);
        KP_CHECK_EQ(ak[1], 5u);
        free(pm); free(aid); kp_canvas_free(&c);
    }
    {
        /* (f4..f9) 1.5:1 solid dash next to text, touching 2-letter 16x9 words, Pass 2A `こ`/`=`,
         *          Step 3b Rule 2 (3-over-3 pitch cut), Step 3b Rule 3 (2-char tip over 1-col V),
         *          vertical page-edge OOB petals, collinear colon-split, and 28%*em sat reach */
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 8; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            int K = 2;
            if (sub == 5) {
                /* Vertical page-edge petals 1px from x=0 (`x=1..17`, 1px gray AA on x=0 -> off==2 OOB
                 * `side_ok[0] == 2`!) with 91.6% inner clean margin (<95% OOB guard) -> na=0 */
                kp_canvas_draw_panel(&c, 60, 20, 700, 380, 4, 215, 14);
                kp_canvas_draw_panel(&c, 60, 420, 700, 800, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 60, 20, 700, 380, 240);
                fill_mask_rect(pm + 1 * np, W, H, 60, 420, 700, 800, 240);
                for (int k = 0; k < 10; k++) {
                    t26_draw_box(&c, 1, 260 + k * 16, 16, 12, 2, 1, 14);
                    kp_canvas_fill_rect(&c, 0, 260 + k * 16, 1, 260 + k * 16 + 12, 180);
                    kp_canvas_fill_rect(&c, 17, 260 + k * 16 + 5, 19, 260 + k * 16 + 6, 165);
                }
            } else if (sub == 3 || sub == 4 || sub == 7) {
                kp_canvas_draw_panel(&c, 20, 20, 240, 800, 4, 215, 14);
                kp_canvas_draw_panel(&c, 480, 20, 700, 800, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, 240, 800, 240);
                fill_mask_rect(pm + 1 * np, W, H, 480, 20, 700, 800, 240);
                if (sub == 3) {
                    /* Rule 2 ONLY: 2-row x 3-char H header (`gx=2`, `nbr_u>=0`) 12px above 3-col V stem (`gx=10`) */
                    for (int hr = 0; hr < 2; hr++)
                        for (int k = 0; k < 3; k++) t26_draw_box(&c, 320 + k * 18, 228 + hr * 20, 16, 16, 2, 1, 14);
                    for (int col = 0; col < 3; col++)
                        for (int r = 0; r < 5; r++) t26_draw_box(&c, 320 + col * 26, 276 + r * 20, 16, 16, 2, 1, 14);
                } else if (sub == 4) {
                    /* Rule 3: 2-char H tip (`gx=4`) 18px above 1-col V stem (`dy=4`) -> 1 `5u` excluding tip! */
                    t26_draw_box(&c, 340, 250, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, 360, 250, 16, 16, 2, 1, 14);
                    for (int r = 0; r < 5; r++) t26_draw_box(&c, 340, 284 + r * 20, 16, 16, 2, 1, 14);
                } else {
                    /* Step 4e 28%*em sat reach: 2-col V note + detached 5x5 speck at gx=7 (>28%*16=4, <=16) */
                    for (int col = 0; col < 2; col++)
                        for (int r = 0; r < 6; r++) t26_draw_box(&c, 340 + col * 24, 280 + r * 20, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, 387, 305, 5, 5, 1, 0, 14);
                }
            } else {
                kp_canvas_draw_panel(&c, 20, 20, 700, 320, 4, 215, 14);
                kp_canvas_draw_panel(&c, 20, 420, 700, 800, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, 700, 320, 240);
                fill_mask_rect(pm + 1 * np, W, H, 20, 420, 700, 800, 240);
                if (sub == 0) {
                    /* 5-char `10x10` H note + adjacent `13x7` (1.86:1) solid border dash `11px` right -> excluded! */
                    for (int k = 0; k < 5; k++) t26_draw_box(&c, 260 + k * 14, 350, 10, 10, 2, 1, 14);
                    kp_canvas_fill_rect(&c, 337, 352, 350, 359, 14);
                } else if (sub == 1) {
                    /* Mixed `7x9` letters + touching `16x9` 2-letter pair (`gy=3`) -> 1 `4u` */
                    for (int r = 0; r < 2; r++) {
                        int y = 340 + r * 12;
                        for (int k = 0; k < 3; k++) t26_draw_box(&c, 220 + k * 10, y, 7, 9, 1, 1, 14);
                        int x = 252;
                        for (int bar = 0; bar < 4; bar++) kp_canvas_fill_rect(&c, x + bar * 4, y, x + bar * 4 + 2, y + 9, 14);
                        kp_canvas_fill_rect(&c, x, y + 8, x + 16, y + 9, 14);
                        for (int k = 0; k < 3; k++) t26_draw_box(&c, 272 + k * 10, y, 7, 9, 1, 1, 14);
                    }
                } else if (sub == 2) {
                    /* Pass 2A vertical `⿱` (`14x4 + 14x4`, `gy=2` -> `14x10` cells; bars `< min_ch=5`) -> 1 `4u` */
                    for (int k = 0; k < 6; k++) {
                        t26_draw_box(&c, 260 + k * 20, 350, 14, 4, 1, 0, 14);
                        t26_draw_box(&c, 260 + k * 20, 356, 14, 4, 1, 0, 14);
                    }
                } else {
                    /* Collinear colon-split H line (`9px` + `5px` active `:` + `8px`) -> 1 atomic `4u` */
                    for (int k = 0; k < 5; k++) t26_draw_box(&c, 220 + k * 11, 350, 8, 9, 1, 1, 14);
                    t26_draw_box(&c, 275, 352, 4, 5, 1, 0, 14);
                    for (int k = 0; k < 6; k++) t26_draw_box(&c, 284 + k * 11, 351, 7, 8, 1, 1, 14);
                }
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, K, 0, &na, ak, aid);
            if (sub == 0) {
                KP_CHECK_EQ(na, 1); KP_CHECK_EQ(ak[1], 4u);
                KP_CHECK_EQ(aid[(size_t)355 * (size_t)W + 343u], 0);
            } else if (sub == 1) {
                KP_CHECK_EQ(na, 1); KP_CHECK_EQ(ak[1], 4u);
                KP_CHECK_EQ(aid[(size_t)344 * (size_t)W + 253u], 1);
                KP_CHECK_EQ(aid[(size_t)356 * (size_t)W + 253u], 1);
            } else if (sub == 2 || sub == 6) {
                KP_CHECK_EQ(na, 1); KP_CHECK_EQ(ak[1], 4u);
            } else if (sub == 3) {
                KP_CHECK_EQ(na, 2);
                int32_t ah = aid[(size_t)229 * (size_t)W + 321u];
                int32_t av = aid[(size_t)297 * (size_t)W + 321u];
                KP_CHECK(ah > 0 && av > 0 && ah != av && ak[ah] == 4u && ak[av] == 5u);
            } else if (sub == 4) {
                KP_CHECK_EQ(na, 1); KP_CHECK_EQ(ak[1], 5u);
                KP_CHECK_EQ(aid[(size_t)251 * (size_t)W + 341u], 0);
            } else if (sub == 5) {
                KP_CHECK_EQ(na, 0);
            } else {
                KP_CHECK_EQ(na, 1); KP_CHECK_EQ(ak[1], 5u);
                KP_CHECK_EQ(aid[(size_t)305 * (size_t)W + 387u], 0);
            }
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }

    /* (g) Stage B-V2-R1 Exact-D1 & Geometric Adversarial Regression Matrix:
     *     (g1) even-width center-bin D1 & 140px wide-word grid coverage; (g2) synchronous 3-tier ruby;
     *     (g3) split-column equal-XC D1, 2-col paragraph break & >64-col unbounded D1;
     *     (g4) Step 4d mutual-only nbr_r D1; (g5) Stage 2 dakuten + 1px AA, 時/街 + AA & crisp 二/=;
     *     (g6) 2.5-deg skewed 2-line H-note & gx=1,2 / gy=2 AA furigana;
     *     (g7) uniform >5*max_ch 7-col/8-col V-notes & 6-line H-footnote;
     *     (g8) H/V brickwork vines, thin barcodes & horizontal rule ladders -> 0;
     *     (g9) 1.86x touching 2-word pair; (g10) satellite wall-argmin & diagonal wall;
     *     (g11) vertical 3-char chouonpu ー & 2-row 3-char loose H-header above V-stem. */
    {
        /* (g1) Even-width w=800 center-bin exact-D1 (28x28 dx=60 & 140x16 touching word dx=10) */
        const int W = 800, H = 1200;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            kp_canvas_draw_panel(&c, 40, 40, 760, 480, 4, 215, 14);
            kp_canvas_draw_panel(&c, 40, 620, 760, 1140, 4, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 40, 40, 760, 480, 240);
            fill_mask_rect(pm + 1 * np, W, H, 40, 620, 760, 1140, 240);
            if (sub == 0) {
                t26_draw_box(&c, 260, 530, 28, 28, 3, 1, 14);
                t26_draw_box(&c, 298, 530, 28, 28, 3, 1, 14);
                t26_draw_box(&c, 386, 530, 28, 28, 3, 1, 14);
            } else {
                t26_draw_box(&c, 294, 535, 11, 16, 2, 1, 14);
                t26_draw_box(&c, 308, 535, 12, 16, 2, 1, 14);
                for (int b = 0; b < 14; b++) kp_canvas_fill_rect(&c, 330 + b * 10, 535, 330 + b * 10 + 4, 551, 14);
                kp_canvas_fill_rect(&c, 330, 549, 470, 551, 14);
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
            KP_CHECK_EQ(na, 1); KP_CHECK_EQ(ak[1], 4u);
            KP_CHECK_EQ(aid[(size_t)(sub == 0 ? 531 : 536) * (size_t)W + (size_t)(sub == 0 ? 261 : 295)], 1);
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }
    {
        /* (g2) Step 4a synchronous 3-tier ruby (8x8 + 15x15 + 25x25) -> 0-ULP exact-D1! */
        const int W = 800, H = 1200;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 40, 40, 344, 1140, 4, 215, 14);
        kp_canvas_draw_panel(&c, 425, 40, 760, 1140, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 40, 40, 344, 1140, 240);
        fill_mask_rect(pm + 1 * np, W, H, 425, 40, 760, 1140, 240);
        for (int r = 0; r < 5; r++) {
            t26_draw_box(&c, 360, 200 + r * 11, 8, 8, 1, 0, 14);
            t26_draw_box(&c, 371, 200 + r * 19, 15, 15, 2, 1, 14);
            t26_draw_box(&c, 390, 200 + r * 29, 25, 25, 3, 1, 14);
        }
        int na = 0;
        t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
        KP_CHECK(na >= 1);
        free(pm); free(aid); kp_canvas_free(&c);
    }
    {
        /* (g3) Split V-column equal-XC D1 (`sub=0`), 2-col paragraph-break V-note (`sub=1`) & 68-col D1 (`sub=2`) */
        for (int sub = 0; sub < 3; sub++) {
            int W = (sub == 2) ? 2400 : 801, H = (sub == 2) ? 2400 : 1200;
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(3u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            int K = (sub == 0) ? 3 : 2;
            if (sub == 0) {
                kp_canvas_draw_panel(&c, 40, 40, 330, 1140, 4, 215, 14);
                kp_canvas_draw_panel(&c, 455, 40, 760, 1140, 4, 215, 14);
                kp_canvas_draw_panel(&c, 336, 40, 448, 185, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 40, 40, 330, 1140, 240);
                fill_mask_rect(pm + 1 * np, W, H, 455, 40, 760, 1140, 240);
                fill_mask_rect(pm + 2 * np, W, H, 336, 40, 448, 185, 240);
                for (int r = 0; r < 3; r++) {
                    t26_draw_box(&c, 358, 200 + r * 20, 20, 16, 2, 1, 14);
                    t26_draw_box(&c, 362, 300 + r * 20, 12, 16, 2, 1, 14);
                }
                for (int r = 0; r < 8; r++) {
                    t26_draw_box(&c, 381, 200 + r * 20, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, 405, 200 + r * 20, 16, 16, 2, 1, 14);
                }
            } else if (sub == 1) {
                kp_canvas_draw_panel(&c, 40, 40, 330, 1140, 4, 215, 14);
                kp_canvas_draw_panel(&c, 455, 40, 760, 1140, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 40, 40, 330, 1140, 240);
                fill_mask_rect(pm + 1 * np, W, H, 455, 40, 760, 1140, 240);
                for (int r = 0; r < 3; r++) {
                    t26_draw_box(&c, 360, 200 + r * 22, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, 360, 300 + r * 22, 16, 16, 2, 1, 14);
                }
                for (int r = 0; r < 8; r++) t26_draw_box(&c, 386, 200 + r * 22, 16, 16, 2, 1, 14);
            } else {
                kp_canvas_draw_panel(&c, 20, 20, 300, 2380, 6, 215, 14);
                kp_canvas_draw_panel(&c, 2100, 20, 2380, 2380, 6, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, 300, 2380, 240);
                fill_mask_rect(pm + 1 * np, W, H, 2100, 20, 2380, 2380, 240);
                int cx = 1000;
                for (int col = 0; col < 68; col++) {
                    for (int r = 0; r < 10; r++) {
                        kp_canvas_fill_rect(&c, cx, 400 + r * 17, cx + 1, 414 + r * 17, 14);
                        kp_canvas_fill_rect(&c, cx, 412 + r * 17, cx + 2, 414 + r * 17, 14);
                    }
                    cx += 2 + ((col < 34) ? 2 : 4);
                }
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, K, 0, &na, ak, aid);
            if (sub < 2) { KP_CHECK_EQ(na, 1); KP_CHECK_EQ(ak[1], 5u); }
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }
    {
        /* (g4) Step 4d mutual-only nbr_r exact-D1 (3 shifted 12x12 cols + 1 16x16 col on odd w=801) */
        const int W = 801, H = 1200;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 40, 40, 260, 1140, 4, 215, 14);
        kp_canvas_draw_panel(&c, 400, 40, 760, 1140, 4, 215, 14);
        kp_canvas_draw_panel(&c, 268, 40, 392, 285, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 40, 40, 260, 1140, 240);
        fill_mask_rect(pm + 1 * np, W, H, 400, 40, 760, 1140, 240);
        fill_mask_rect(pm + 2 * np, W, H, 268, 40, 392, 285, 240);
        static const int cx3[3] = { 280, 295, 316 };
        for (int col = 0; col < 3; col++)
            for (int r = 0; r < 8; r++)
                t26_draw_box(&c, cx3[col] - ((r & 1) == 0 ? 3 : 0), 300 + r * 16, 12, 12, 2, 1, 14);
        for (int r = 0; r < 4; r++) t26_draw_box(&c, 331, 306 + r * 32, 16, 16, 2, 1, 14);
        int na = 0;
        t26_run_s3d_d1(&c, pm, 3, 0, &na, ak, aid);
        KP_CHECK(na >= 1);
        free(pm); free(aid); kp_canvas_free(&c);
    }
    {
        /* (g5) Stage 2 dakuten+AA (`sub=0`), 時+AA (`sub=1`), 街+AA (`sub=2`), crisp 二/= (`sub=3`);
         * (g6) 2.5-deg skewed 2-line H-note (`sub=4`), V-kanji + gx=1,2 AA ruby (`sub=5,6`), H-kanji + gy=2 AA ruby (`sub=7`) */
        const int W = 800, H = 1200;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 8; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            int is_h = (sub == 3 || sub == 4 || sub == 7) ? 1 : 0;
            if (is_h) {
                kp_canvas_draw_panel(&c, 40, 40, 760, 460, 4, 215, 14);
                kp_canvas_draw_panel(&c, 40, 640, 760, 1140, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 40, 40, 760, 460, 240);
                fill_mask_rect(pm + 1 * np, W, H, 40, 640, 760, 1140, 240);
            } else {
                kp_canvas_draw_panel(&c, 40, 40, 320, 1140, 4, 215, 14);
                kp_canvas_draw_panel(&c, 480, 40, 760, 1140, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 40, 40, 320, 1140, 240);
                fill_mask_rect(pm + 1 * np, W, H, 480, 40, 760, 1140, 240);
            }
            if (sub == 0) {
                for (int r = 0; r < 4; r++) {
                    int y = 260 + r * 20;
                    t26_draw_box(&c, 400, y, 12, 14, 2, 1, 14);
                    kp_canvas_fill_rect(&c, 413, y, 415, y + 4, 14);
                    kp_canvas_fill_rect(&c, 416, y, 418, y + 4, 14);
                }
            } else if (sub == 1) {
                for (int r = 0; r < 4; r++) {
                    int y = 260 + r * 22;
                    t26_draw_box(&c, 396, y, 6, 16, 1, 1, 14);
                    t26_draw_box(&c, 404, y, 9, 6, 1, 0, 14);
                    t26_draw_box(&c, 404, y + 8, 9, 8, 1, 1, 14);
                }
            } else if (sub == 2) {
                for (int r = 0; r < 4; r++) {
                    int y = 260 + r * 22;
                    t26_draw_box(&c, 394, y, 4, 17, 1, 0, 14);
                    t26_draw_box(&c, 400, y, 5, 7, 1, 0, 14);
                    t26_draw_box(&c, 400, y + 9, 5, 8, 1, 0, 14);
                    t26_draw_box(&c, 407, y, 5, 17, 1, 0, 14);
                }
            } else if (sub == 3) {
                for (int k = 0; k < 4; k++) {
                    kp_canvas_fill_rect(&c, 300 + k * 24 + 1, 530, 300 + k * 24 + 15, 532, 14);
                    kp_canvas_fill_rect(&c, 300 + k * 24, 537, 300 + k * 24 + 16, 539, 14);
                }
            } else if (sub == 4) {
                for (int r = 0; r < 2; r++)
                    for (int k = 0; k < 14; k++)
                        t26_draw_box(&c, 220 + k * 17, 520 + r * 20 + (k * 3) / 4, 12, 14, 2, 1, 14);
            } else if (sub == 5 || sub == 6) {
                int rgx = (sub == 5) ? 1 : 2;
                for (int r = 0; r < 5; r++) t26_draw_box(&c, 400, 260 + r * 22, 16, 16, 2, 1, 14);
                for (int r = 0; r < 6; r++) t26_draw_box(&c, 416 + rgx, 262 + r * 17, 7, 8, 1, 0, 14);
            } else {
                for (int k = 0; k < 6; k++) t26_draw_box(&c, 300 + k * 22, 540, 16, 16, 2, 1, 14);
                for (int k = 0; k < 6; k++) t26_draw_box(&c, 304 + k * 22, 530, 7, 8, 1, 0, 14);
            }
            if (sub != 3 && sub != 4) {
                /* Stamp 1px AA halo (v=175) around all glyph strokes inside gutter */
                for (int y = 250; y < 580; y++) {
                    for (int x = 290; x < 460; x++) {
                        if (c.px[(size_t)y * (size_t)W + (size_t)x] != 255u) continue;
                        if (c.px[(size_t)y * (size_t)W + (size_t)(x - 1)] < 50u
                            || c.px[(size_t)y * (size_t)W + (size_t)(x + 1)] < 50u
                            || c.px[(size_t)(y - 1) * (size_t)W + (size_t)x] < 50u
                            || c.px[(size_t)(y + 1) * (size_t)W + (size_t)x] < 50u) {
                            c.px[(size_t)y * (size_t)W + (size_t)x] = 175u;
                        }
                    }
                }
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
            KP_CHECK_EQ(na, 1);
            KP_CHECK_EQ(ak[1], is_h ? 4u : 5u);
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }
    {
        /* (g7) Uniform >5*max_ch: 7-col V (`sub=0`), 8-col V (`sub=1`), 6-line H (`sub=2`);
         * (g8) Negative controls: H-brickwork (`sub=3`), V-brickwork (`sub=4`), barcode (`sub=5`), rule ladder (`sub=6`);
         * (g9) 1.86x touching 2-word pair (`sub=7`); (g10) satellite wall-argmin (`sub=8`) & diag wall (`sub=9`);
         * (g11) vertical 3-char chouonpu ー (`sub=10`) & 2-row 3-char loose H-header over V-stem (`sub=11`) */
        const int W = 800, H = 1200;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 12; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            int is_h_gut = (sub == 2 || sub == 3 || sub == 5 || sub == 7 || sub == 8 || sub == 9) ? 1 : 0;
            if (is_h_gut) {
                kp_canvas_draw_panel(&c, 40, 40, 760, 420, 4, 215, 14);
                kp_canvas_draw_panel(&c, 40, 660, 760, 1140, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 40, 40, 760, 420, 240);
                fill_mask_rect(pm + 1 * np, W, H, 40, 660, 760, 1140, 240);
            } else {
                kp_canvas_draw_panel(&c, 40, 40, 280, 1140, 4, 215, 14);
                kp_canvas_draw_panel(&c, 520, 40, 760, 1140, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 40, 40, 280, 1140, 240);
                fill_mask_rect(pm + 1 * np, W, H, 520, 40, 760, 1140, 240);
            }
            if (sub == 0) {
                for (int col = 0; col < 7; col++)
                    for (int r = 0; r < 4; r++) t26_draw_box(&c, 320 + col * 24, 300 + r * 20, 16, 16, 2, 1, 14);
            } else if (sub == 1) {
                for (int col = 0; col < 8; col++)
                    for (int r = 0; r < 4; r++) t26_draw_box(&c, 318 + col * 21, 300 + r * 20, 16, 16, 2, 1, 14);
            } else if (sub == 2) {
                for (int r = 0; r < 6; r++)
                    for (int k = 0; k < 12; k++) t26_draw_box(&c, 220 + k * 22, 460 + r * 27, 16, 18, 2, 1, 14);
            } else if (sub == 3) {
                for (int k = 0; k < 8; k++) {
                    t26_draw_box(&c, 260 + k * 18, 520, 16, 8, 2, 0, 14);
                    t26_draw_box(&c, 269 + k * 18, 530, 16, 8, 2, 0, 14);
                }
            } else if (sub == 4) {
                for (int r = 0; r < 8; r++) {
                    t26_draw_box(&c, 380, 300 + r * 18, 8, 16, 2, 0, 14);
                    t26_draw_box(&c, 390, 309 + r * 18, 8, 16, 2, 0, 14);
                }
            } else if (sub == 5) {
                int bx = 280;
                for (int k = 0; k < 16; k++) {
                    int bw = 1 + (k % 4);
                    kp_canvas_fill_rect(&c, bx, 520, bx + bw, 542, 14);
                    bx += bw + 2 + (k & 1);
                }
            } else if (sub == 6) {
                for (int r = 0; r < 10; r++) kp_canvas_fill_rect(&c, 390, 300 + r * 6, 410, 302 + r * 6, 14);
            } else if (sub == 7) {
                for (int w_i = 0; w_i < 2; w_i++) {
                    int wx = 320 + w_i * 34;
                    for (int b = 0; b < 5; b++) kp_canvas_fill_rect(&c, wx + b * 5, 520, wx + b * 5 + 2, 534, 14);
                    kp_canvas_fill_rect(&c, wx, 532, wx + 26, 534, 14);
                }
            } else if (sub == 8) {
                for (int k = 0; k < 5; k++) t26_draw_box(&c, 315 + k * 17, 520, 14, 16, 2, 1, 14);
                kp_canvas_fill_rect(&c, 401, 500, 404, 560, 14);
                kp_canvas_fill_rect(&c, 406, 525, 410, 529, 14);
                for (int k = 0; k < 5; k++) t26_draw_box(&c, 418 + k * 17, 520, 14, 16, 2, 1, 14);
            } else if (sub == 9) {
                for (int k = 0; k < 5; k++) t26_draw_box(&c, 320 + k * 17, 520, 14, 16, 2, 1, 14);
                kp_canvas_fill_rect(&c, 314, 490, 317, 560, 14);
                kp_canvas_fill_rect(&c, 308, 514, 312, 518, 14); /* diagonally top-left behind vertical wall! */
            } else if (sub == 10) {
                t26_draw_box(&c, 390, 300, 16, 16, 2, 1, 14);
                kp_canvas_fill_rect(&c, 397, 322, 399, 338, 14);
                t26_draw_box(&c, 390, 344, 16, 16, 2, 1, 14);
            } else {
                for (int hr = 0; hr < 2; hr++)
                    for (int k = 0; k < 3; k++) t26_draw_box(&c, 360 + k * 22, 200 + hr * 22, 16, 16, 2, 1, 14);
                for (int col = 0; col < 2; col++)
                    for (int r = 0; r < 5; r++) t26_draw_box(&c, 360 + col * 28, 248 + r * 20, 16, 16, 2, 1, 14);
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
            if (sub == 0 || sub == 1 || sub == 10) {
                KP_CHECK_EQ(na, 1); KP_CHECK_EQ(ak[1], 5u);
                if (sub == 10) KP_CHECK_EQ(aid[(size_t)330 * (size_t)W + 397u], 1);
            } else if (sub == 2 || sub == 7) {
                KP_CHECK_EQ(na, 1); KP_CHECK_EQ(ak[1], 4u);
            } else if (sub >= 3 && sub <= 6) {
                KP_CHECK_EQ(na, 0);
            } else if (sub == 8) {
                KP_CHECK_EQ(na, 2);
                KP_CHECK_EQ(aid[(size_t)526 * (size_t)W + 407u], aid[(size_t)521 * (size_t)W + 419u]);
            } else if (sub == 9) {
                KP_CHECK_EQ(na, 1);
                KP_CHECK_EQ(aid[(size_t)515 * (size_t)W + 309u], 0);
            } else {
                KP_CHECK_EQ(na, 2);
                int32_t ah = aid[(size_t)201 * (size_t)W + 361u];
                int32_t av = aid[(size_t)269 * (size_t)W + 361u];
                KP_CHECK(ah > 0 && av > 0 && ah != av && ak[ah] == 4u && ak[av] == 5u);
            }
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }

    /* (e) 100-Case Randomized Exact-0-ULP D1 Mirror-Symmetry Fuzz across Stage 3D v2 */
    uint64_t rng = 0x5EED12349ABCDEF0ULL;
    for (int f = 0; f < 100; f++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        int W = 380 + (int)((rng >> 32) % 180u);
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        int H = 380 + (int)((rng >> 32) % 180u);
        int is_dark = (int)(rng & 1u);
        uint8_t bg = is_dark ? 10u : 255u, pfill = is_dark ? 45u : 215u, fg = is_dark ? 242u : 14u;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, bg);
        uint8_t *pm = (uint8_t *)calloc(3u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 10, 10, W - 10, 100, 3, pfill, fg);
        kp_canvas_draw_panel(&c, 10, 140, 120, H - 10, 3, pfill, fg);
        kp_canvas_draw_panel(&c, W - 120, 140, W - 10, H - 10, 3, pfill, fg);
        fill_mask_rect(pm + 0 * np, W, H, 10, 10, W - 10, 100, 240);
        fill_mask_rect(pm + 1 * np, W, H, 10, 140, 120, H - 10, 240);
        fill_mask_rect(pm + 2 * np, W, H, W - 120, 140, W - 10, H - 10, 240);
        int n_blk = 1 + (int)((rng >> 8) % 3u);
        for (int b = 0; b < n_blk; b++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            int bx = 135 + (int)((rng >> 32) % (unsigned)(W - 290));
            int by = 110 + (int)((rng >> 16) % (unsigned)(H - 200));
            int nc = 1 + (int)((rng >> 4) % 5u), nr = 1 + (int)((rng >> 8) % 5u);
            int gw = 8 + (int)((rng >> 12) % 10u), gh = 8 + (int)((rng >> 20) % 10u);
            int gx = 1 + (int)((rng >> 24) % 9u), gy = 1 + (int)((rng >> 28) % 9u);
            int skew = (int)((rng >> 1) % 3u) - 1;
            for (int r = 0; r < nr; r++) {
                for (int col = 0; col < nc; col++) {
                    int x = bx + col * (gw + gx) + r * skew;
                    int y = by + r * (gh + gy);
                    if (x >= 126 && x + gw < W - 126 && y >= 106 && y + gh < H - 16) {
                        t26_draw_box(&c, x, y, gw, gh, 2, (int)((r + col + f) & 1), fg);
                    }
                }
            }
        }
        int na = 0;
        t26_run_s3d_d1(&c, pm, 3, is_dark, &na, ak, aid);
        free(pm); free(aid); kp_canvas_free(&c);
    }

    /* (h) Zero-margin physical page-edge bleeding artwork (jagged bottom-edge petals where 3/4 cells
     *     bleed off `y == H` and 1/4 cell stops 8px above `H` with 100% pure white fog above, plus
     *     vertical left-edge bleed off `x == 0`) -> MUST reject (`na == 0`) with exact D1! */
    {
        const int W = 720, H = 820;
        size_t np = (size_t)W * (size_t)H;
        for (int sub = 0; sub < 2; sub++) {
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            if (sub == 0) {
                kp_canvas_draw_panel(&c, 20, 20, 350, 740, 4, 215, 14);
                kp_canvas_draw_panel(&c, 370, 20, 700, 740, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, 350, 740, 240);
                fill_mask_rect(pm + 1 * np, W, H, 370, 20, 700, 740, 240);
                /* 3 petals bleeding straight off y=H + 1 shorter petal ending at y=H-8 (pure white above!) */
                t26_draw_box(&c, 240, H - 18, 22, 18, 2, 1, 14);
                t26_draw_box(&c, 268, H - 20, 22, 12, 2, 1, 14);
                t26_draw_box(&c, 296, H - 22, 22, 22, 2, 1, 14);
                t26_draw_box(&c, 324, H - 16, 20, 16, 2, 1, 14);
            } else {
                kp_canvas_draw_panel(&c, 60, 20, 700, 380, 4, 215, 14);
                kp_canvas_draw_panel(&c, 60, 420, 700, 800, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 60, 20, 700, 380, 240);
                fill_mask_rect(pm + 1 * np, W, H, 60, 420, 700, 800, 240);
                for (int k = 0; k < 5; k++) {
                    t26_draw_box(&c, (k == 2) ? 3 : 0, 280 + k * 20, 16, 14, 2, 1, 14);
                }
            }
            int na = 0;
            t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
            KP_CHECK_EQ(na, 0);
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }

    /* (i) Stage B-V2-R2 adversarial geometry regressions (`R2-1 .. R2-6`):
     *   sub=0: R2-1 consecutive double-ruby corridor (`K1<->R1<->R2<->K2`, odd W=801) exact-D1!
     *   sub=1: R2-2 2-sided 1px-AA (`v=175`, `gap=2`) ryo-ruby V & 3-line H interior chains intact!
     *   sub=2: R2-3 7-col V with 1px gap jitter + 6-line H with descender + 6-col V + 1-char stub!
     *   sub=3: R2-4 unequal-gap 3-part kanji `街` (`4x17` + `gx=1` + `5x17` + `gx=2` + `5x17`)!
     *   sub=4: R2-5 half-pitch square kanji (`20x20, yoff=10`) merges (`na=1`), while `gap=3` elongated
     *          brickwork (`8x16` V & `16x8` H) rejects (`na=0`)!
     *   sub=5: R2-6 1px-sheared & tapered vertical/horizontal pen-hatching rejects (`na=0`)! */
    {
        for (int sub = 0; sub < 6; sub++) {
            const int W = (sub == 0) ? 801 : 800, H = (sub == 2) ? 1200 : 1000;
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            kp_canvas_draw_panel(&c, 20, 20, W - 20, 140, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, H - 140, W - 20, H - 20, 4, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, 140, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, H - 140, W - 20, H - 20, 240);
            if (sub == 0) {
                /* R2-1: Consecutive double-ruby corridor `K1<->R1<->R2<->K2` + K3 (exact D1 on W=801!) */
                for (int r = 0; r < 4; r++) {
                    int y = 260 + r * 41;
                    t26_draw_box(&c, 300, y, 24, 24, 2, 1, 14);
                    t26_draw_box(&c, 326, y + 4, 8, 15, 2, 1, 14);
                    t26_draw_box(&c, 338, y + 4, 8, 15, 2, 1, 14);
                    t26_draw_box(&c, 354, y, 24, 24, 2, 1, 14);
                    t26_draw_box(&c, 406, y + 19, 24, 24, 2, 1, 14);
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 1);
                KP_CHECK_EQ(ak[1], 5u);
            } else if (sub == 1) {
                /* R2-2: 3-line H (`gy=2, dx=2`) & ryo-ruby V (`gx=2`) with 1px gray AA (`v=175`) */
                for (int ln = 0; ln < 3; ln++) {
                    for (int k = 0; k < 8; k++) {
                        int x = 100 + k * 18, y = 300 + ln * 18;
                        kp_canvas_fill_rect(&c, x - 1, y - 1, x + 17, y + 17, 175);
                    }
                }
                for (int ln = 0; ln < 3; ln++)
                    for (int k = 0; k < 8; k++)
                        t26_draw_box(&c, 100 + k * 18, 300 + ln * 18, 16, 16, 2, 1, 14);
                for (int r = 0; r < 6; r++) {
                    int y = 520 + r * 20;
                    kp_canvas_fill_rect(&c, 379, y + 3, 389, y + 14, 175);
                    kp_canvas_fill_rect(&c, 389, y - 1, 407, y + 17, 175);
                    kp_canvas_fill_rect(&c, 407, y + 3, 417, y + 14, 175);
                }
                for (int r = 0; r < 6; r++) {
                    int y = 520 + r * 20;
                    t26_draw_box(&c, 380, y + 4, 8, 9, 2, 1, 14);
                    t26_draw_box(&c, 390, y, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, 408, y + 4, 8, 9, 2, 1, 14);
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                int id_h = aid[(size_t)320 * (size_t)W + 102u]; /* middle line of 3-line H */
                int id_v = aid[(size_t)542 * (size_t)W + 392u]; /* main kanji of ryo-ruby V */
                KP_CHECK(id_h >= 1 && ak[id_h] == 4u);
                KP_CHECK(id_v >= 1 && ak[id_v] == 5u);
            } else if (sub == 2) {
                /* R2-3: 7-col V with 1px gap jitter + 6-line H with descender + 6-col V + 1-char stub */
                const int vx[7] = { 100, 124, 148, 171, 195, 219, 243 }; /* gaps: 8,8,7,8,8,8 */
                for (int col = 0; col < 7; col++)
                    for (int r = 0; r < 8; r++)
                        t26_draw_box(&c, vx[col], 260 + r * 20, 16, 16, 2, 1, 14);
                const int hy[6] = { 560, 588, 615, 643, 671, 699 }; /* 155px > 5*max_ch=145, leading 12/11 + 19px descender */
                for (int ln = 0; ln < 6; ln++)
                    for (int k = 0; k < 8; k++)
                        t26_draw_box(&c, 100 + k * 19, hy[ln], 15, (ln == 2 && k == 3) ? 19 : 16, 2, 1, 14);
                for (int col = 0; col < 6; col++)
                    for (int r = 0; r < 8; r++)
                        t26_draw_box(&c, 480 + col * 24, 260 + r * 20, 16, 16, 2, 1, 14);
                t26_draw_box(&c, 480 + 6 * 24, 260, 16, 16, 2, 1, 14); /* 1-char top-flush stub */
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 3);
                int id_v7 = aid[(size_t)261 * (size_t)W + 101u];
                int id_h6 = aid[(size_t)561 * (size_t)W + 101u];
                int id_v6 = aid[(size_t)261 * (size_t)W + 481u];
                KP_CHECK(id_v7 >= 1 && ak[id_v7] == 5u && aid[(size_t)261 * (size_t)W + 244u] == id_v7);
                KP_CHECK(id_h6 >= 1 && ak[id_h6] == 4u && aid[(size_t)700 * (size_t)W + 101u] == id_h6);
                KP_CHECK(id_v6 >= 1 && ak[id_v6] == 5u && aid[(size_t)261 * (size_t)W + 625u] == id_v6);
            } else if (sub == 3) {
                /* R2-4: Unequal-gap 3-part kanji `街` (`4x17` + `gx=1` + `5x17` + `gx=2` + `5x17`) */
                for (int r = 0; r < 5; r++) {
                    int y = 300 + r * 22;
                    t26_draw_box(&c, 350, y, 4, 17, 1, 1, 14);
                    t26_draw_box(&c, 355, y, 5, 7, 1, 1, 14);
                    t26_draw_box(&c, 355, y + 9, 5, 8, 1, 1, 14);
                    t26_draw_box(&c, 362, y, 5, 17, 1, 1, 14);
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 1);
                KP_CHECK_EQ(ak[1], 5u);
                KP_CHECK_EQ(aid[(size_t)300 * (size_t)W + 350u], 1);
                KP_CHECK_EQ(aid[(size_t)300 * (size_t)W + 362u], 1);
            } else if (sub == 4) {
                /* R2-5: Half-pitch square kanji (`20x20, yoff=10`) -> `na=1`; `gap=3` elongated V+H vines -> `0`! */
                for (int col = 0; col < 3; col++)
                    for (int r = 0; r < 5; r++)
                        t26_draw_box(&c, 120 + col * 23, 300 + r * 22 + ((col & 1) ? 10 : 0), 20, 20, 2, 1, 14);
                for (int col = 0; col < 2; col++)
                    for (int r = 0; r < 8; r++)
                        t26_draw_box(&c, 420 + col * 11, 300 + r * 18 + ((col & 1) ? 9 : 0), 8, 16, 2, 1, 14);
                for (int row = 0; row < 2; row++)
                    for (int k = 0; k < 8; k++)
                        t26_draw_box(&c, 420 + k * 18 + ((row & 1) ? 9 : 0), 600 + row * 11, 16, 8, 2, 1, 14);
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 1);
                KP_CHECK_EQ(ak[1], 5u);
                KP_CHECK_EQ(aid[(size_t)301 * (size_t)W + 121u], 1);
                KP_CHECK_EQ(aid[(size_t)311 * (size_t)W + 144u], 1);
                KP_CHECK_EQ(aid[(size_t)301 * (size_t)W + 167u], 1);
                KP_CHECK_EQ(aid[(size_t)301 * (size_t)W + 421u], 0);
                KP_CHECK_EQ(aid[(size_t)601 * (size_t)W + 421u], 0);
            } else {
                /* R2-6: 1px-sheared & tapered vertical + horizontal pen-hatching -> `na == 0`! */
                for (int k = 0; k < 18; k++) {
                    int x = 120 + k * 6;
                    kp_canvas_fill_rect(&c, x, 300, x + 2, 311, 14);
                    kp_canvas_fill_rect(&c, x + 1, 311, x + 3, 322, 14); /* 1px sheared 3x22 (66.7%) */
                    kp_canvas_fill_rect(&c, x, 380, x + 2, 391, 14);
                    kp_canvas_fill_rect(&c, x, 391, x + 1, 402, 14); /* tapered 2x22 (72.7%) */
                }
                for (int r = 0; r < 14; r++) {
                    int y = 520 + r * 6;
                    kp_canvas_fill_rect(&c, 360, y, 371, y + 2, 14);
                    kp_canvas_fill_rect(&c, 371, y + 1, 382, y + 3, 14); /* 1px sheared 22x3 H-hatch */
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 0);
            }
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }

    /* (j) Stage B-V2-R3 targeted regressions (`R3-1 .. R3-4`):
     *   sub=0: R3-1 unequal-gap 3-part kanji (`4x20+1+6x20+2+4x20` & `3x18+1+7x18+2+3x18`) clears `32u`!
     *   sub=1: R3-2 2-line H & 2-col V at `gap=2` inside uniform `175u` light & `80u` dark shading -> `na=0`!
     *   sub=2: R3-3 6-line H + ruby (`>5*max_ch`) & 7-col V + ruby (`>5*max_ch`) stay atomic (`na=2`)!
     *   sub=3: R3-3 2x-DPI (`1600x2400`) 6-line H + 17% descender (`>5*max_ch`) stays atomic (`na=1`)!
     *   sub=4: R3-4 same-axis sheared dashed borders (`3x16` V, `25x5` H) & 2px-sheared `4x18`/`18x4` hatching -> `na=0`! */
    {
        for (int sub = 0; sub < 5; sub++) {
            const int W = (sub == 3) ? 1600 : 800;
            const int H = (sub == 3) ? 2400 : ((sub == 2) ? 1200 : 1000);
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            int pb = (sub == 3) ? 240 : 140;
            kp_canvas_draw_panel(&c, 20, 20, W - 20, pb, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, H - pb, W - 20, H - 20, 4, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, pb, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, H - pb, W - 20, H - 20, 240);
            if (sub == 0) {
                /* R3-1: `街` (`4x20` outer radicals hitting `32u`!) + `例`/`側` (`3x18` outer radicals) */
                for (int r = 0; r < 5; r++) {
                    int y = 260 + r * 25;
                    t26_draw_box(&c, 240, y, 4, 20, 1, 0, 14);
                    t26_draw_box(&c, 245, y, 6, 9, 1, 1, 14);
                    t26_draw_box(&c, 245, y + 11, 6, 9, 1, 1, 14);
                    t26_draw_box(&c, 253, y, 4, 20, 1, 0, 14);
                    int y2 = 260 + r * 23;
                    t26_draw_box(&c, 480, y2, 3, 18, 1, 0, 14);
                    t26_draw_box(&c, 484, y2, 7, 18, 1, 1, 14);
                    t26_draw_box(&c, 493, y2, 3, 18, 1, 0, 14);
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                int id1 = aid[(size_t)260 * (size_t)W + 240u], id2 = aid[(size_t)260 * (size_t)W + 480u];
                KP_CHECK(id1 >= 1 && ak[id1] == 5u && aid[(size_t)260 * (size_t)W + 253u] == id1);
                KP_CHECK(id2 >= 1 && ak[id2] == 5u && aid[(size_t)260 * (size_t)W + 493u] == id2);
            } else if (sub == 1) {
                /* R3-2: 2-line H (`gap=2`) & 2-col V (`gap=2`) inside uniform `175u` light & `80u` dark shading -> `na=0` (kills M125!) */
                for (int is_dark = 0; is_dark < 2; is_dark++) {
                    kp_canvas_t cs = kp_canvas_new(W, H, is_dark ? 10u : 255u);
                    uint8_t fg = is_dark ? 245u : 14u;
                    uint8_t sh = is_dark ? 80u : 175u;
                    kp_canvas_draw_panel(&cs, 20, 20, W - 20, pb, 4, is_dark ? 45u : 215u, fg);
                    kp_canvas_draw_panel(&cs, 20, H - pb, W - 20, H - 20, 4, is_dark ? 45u : 215u, fg);
                    kp_canvas_fill_rect(&cs, 140, 260, 460, 420, sh);
                    for (int ln = 0; ln < 2; ln++)
                        for (int k = 0; k < 8; k++)
                            t26_draw_box(&cs, 180 + k * 18, 300 + ln * 18, 16, 16, 2, 1, fg);
                    kp_canvas_fill_rect(&cs, 500, 260, 660, 520, sh);
                    for (int col = 0; col < 2; col++)
                        for (int r = 0; r < 6; r++)
                            t26_draw_box(&cs, 540 + col * 18, 300 + r * 17, 16, 16, 2, 1, fg);
                    int na = 0;
                    t26_run_s3d_d1(&cs, pm, 2, is_dark, &na, ak, aid);
                    KP_CHECK_EQ(na, 0);
                    kp_canvas_free(&cs);
                }
            } else if (sub == 2) {
                /* R3-3: 6-line H + top ruby (`151px > 145px`) AND 7-col V + ruby on Col 3 (`164px > 145px`) */
                for (int k = 0; k < 8; k++) t26_draw_box(&c, 100 + k * 20, 290, 8, 8, 1, 1, 14);
                for (int ln = 0; ln < 6; ln++)
                    for (int k = 0; k < 8; k++)
                        t26_draw_box(&c, 100 + k * 20, 300 + ln * 25, 16, 16, 2, 1, 14);
                const int vx[7] = { 440, 464, 488, 512, 540, 564, 588 };
                for (int col = 0; col < 7; col++)
                    for (int r = 0; r < 8; r++)
                        t26_draw_box(&c, vx[col], 260 + r * 20, 16, 16, 2, 1, 14);
                for (int r = 0; r < 8; r++) t26_draw_box(&c, 530, 263 + r * 20, 8, 9, 1, 1, 14);
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                int id_h = aid[(size_t)301 * (size_t)W + 101u], id_v = aid[(size_t)261 * (size_t)W + 441u];
                KP_CHECK(id_h >= 1 && ak[id_h] == 4u && aid[(size_t)426 * (size_t)W + 101u] == id_h);
                KP_CHECK(id_v >= 1 && ak[id_v] == 5u && aid[(size_t)261 * (size_t)W + 589u] == id_v);
            } else if (sub == 3) {
                /* R3-3: 2x-DPI (`1600x2400`) 6-line H (`36px` font, `18px` leading, ONE `42px` descender, `306px > 290px`) */
                for (int ln = 0; ln < 6; ln++)
                    for (int k = 0; k < 8; k++)
                        t26_draw_box(&c, 300 + k * 42, 600 + ln * 54, 32, (ln == 2 && k == 3) ? 42 : 36, 4, 1, 14);
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 1);
                KP_CHECK_EQ(ak[1], 4u);
                KP_CHECK_EQ(aid[(size_t)602 * (size_t)W + 302u], 1);
                KP_CHECK_EQ(aid[(size_t)872 * (size_t)W + 302u], 1);
            } else {
                /* R3-4: Same-axis sheared dashed border rules & 2px-sheared (`4x18` / `18x4`) hatching -> `na=0` */
                for (int r = 0; r < 6; r++) {
                    int y = 260 + r * 20;
                    kp_canvas_fill_rect(&c, 120, y, 122, y + 8, 14);
                    kp_canvas_fill_rect(&c, 121, y + 8, 123, y + 16, 14); /* 1px-sheared 3x16 V dashes */
                }
                for (int k = 0; k < 6; k++) {
                    int x = 220 + k * 30;
                    kp_canvas_fill_rect(&c, x, 260, x + 12, 263, 14);
                    kp_canvas_fill_rect(&c, x + 12, 262, x + 25, 265, 14); /* 2px-sheared 25x5 H dashes */
                }
                for (int k = 0; k < 16; k++) {
                    int x = 160 + k * 7;
                    kp_canvas_fill_rect(&c, x, 420, x + 2, 429, 14);
                    kp_canvas_fill_rect(&c, x + 2, 429, x + 4, 438, 14); /* 2px-sheared 4x18 V hatch */
                }
                for (int r = 0; r < 14; r++) {
                    int y = 520 + r * 7;
                    kp_canvas_fill_rect(&c, 500, y, 509, y + 2, 14);
                    kp_canvas_fill_rect(&c, 509, y + 2, 518, y + 4, 14); /* 2px-sheared 18x4 H hatch */
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 0);
            }
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }

    /* (k) Stage B-V2-R4 targeted regressions (`R4-1 .. R4-5`):
     *   sub=0: R4-1a/b sou-ruby (`総ルビ`) bare & ruby inter-block gaps stay `na=2`!
     *   sub=1: R4-1c/e mixed same-`cg2` batch + out-of-order >8em ruby corridor -> `na=2`, ZERO column theft!
     *   sub=2: R4-2 dual-side `h_ruby` single-nearest-host binding (direct S3D `na=2` + E2E ownership)!
     *   sub=3: R4-3 1px-jittered `18x4` & `22x3` sheared + `22x2` straight horizontal hatching -> `na=0`!
     *   sub=4: R4-4 1x-DPI (`800x1000`) 2-stroke hollow narrow radical (`5x20`) merges cleanly (`na=1, 5u`)!
     *   sub=5: R4-4 2x-DPI (`1600x2400`) 2-stroke hollow narrow radical (`10x40`) merges cleanly (`na=1, 5u`)!
     *   sub=6: R4-5 1-col V & 1-line H with sparse 1-char ruby/bouten on both sides + 1px AA -> `na=2`! */
    {
        for (int sub = 0; sub < 7; sub++) {
            const int W = (sub == 5) ? 1600 : 800;
            const int H = (sub == 5) ? 2400 : ((sub <= 2) ? 1200 : 1000);
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            int pb = (sub == 5) ? 240 : 140;
            kp_canvas_draw_panel(&c, 20, 20, W - 20, pb, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, H - pb, W - 20, H - 20, 4, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, pb, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, H - pb, W - 20, H - 20, 240);
            if (sub == 0) {
                /* R4-1a (top): Sou-ruby blocks + 22px bare inter-block gap -> na=2 */
                const int xa[6] = { 180, 212, 244, 282, 314, 346 };
                for (int ci = 0; ci < 6; ci++)
                    for (int r = 0; r < 8; r++) {
                        t26_draw_box(&c, xa[ci], 220 + r * 20, 16, 16, 2, 1, 14);
                        if (ci != 2 && ci != 5) t26_draw_box(&c, xa[ci] + 18, 223 + r * 20, 8, 9, 1, 1, 14);
                    }
                /* R4-1b (bottom): Sou-ruby blocks + 16px ruby inter-block gap -> na=2 */
                const int xb[6] = { 180, 212, 244, 286, 318, 350 };
                for (int ci = 0; ci < 6; ci++)
                    for (int r = 0; r < 8; r++) {
                        t26_draw_box(&c, xb[ci], 560 + r * 20, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, xb[ci] + 18, 563 + r * 20, 8, 9, 1, 1, 14);
                    }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 4);
                KP_CHECK(aid[(size_t)221 * (size_t)W + 181u] != aid[(size_t)221 * (size_t)W + 283u]);
                KP_CHECK(aid[(size_t)561 * (size_t)W + 181u] != aid[(size_t)561 * (size_t)W + 287u]);
            } else if (sub == 1) {
                /* R4-1c (top): mixed same-cg2 batch; R4-1e (bottom): >8em out-of-order non-theft */
                const int xc[7] = { 200, 224, 248, 282, 316, 340, 364 };
                for (int ci = 0; ci < 7; ci++)
                    for (int r = 0; r < 8; r++)
                        t26_draw_box(&c, xc[ci], 220 + r * 20, 16, 16, 2, 1, 14);
                for (int r = 0; r < 8; r++) t26_draw_box(&c, 266, 223 + r * 20, 8, 9, 1, 1, 14);
                const int xe[10] = { 100, 124, 148, 172, 206, 238, 262, 286, 310, 334 };
                for (int ci = 0; ci < 10; ci++)
                    for (int r = 0; r < 8; r++)
                        t26_draw_box(&c, xe[ci], 560 + r * 20, 16, 16, 2, 1, 14);
                for (int r = 0; r < 8; r++) t26_draw_box(&c, 190, 563 + r * 20, 8, 9, 1, 1, 14);
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 4);
                KP_CHECK(aid[(size_t)221 * (size_t)W + 201u] == aid[(size_t)221 * (size_t)W + 283u]);
                KP_CHECK(aid[(size_t)221 * (size_t)W + 283u] != aid[(size_t)221 * (size_t)W + 317u]);
                KP_CHECK(aid[(size_t)561 * (size_t)W + 101u] == aid[(size_t)561 * (size_t)W + 207u]);
                KP_CHECK(aid[(size_t)561 * (size_t)W + 207u] != aid[(size_t)561 * (size_t)W + 239u]);
            } else if (sub == 2) {
                /* R4-2: Dual-side `h_ruby` single-nearest-host binding (`Note 1` vs `ruby + Note 2`) */
                for (int ln = 0; ln < 4; ln++)
                    for (int k = 0; k < 8; k++) {
                        t26_draw_box(&c, 220 + k * 20, 200 + ln * 20, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 220 + k * 20, 293 + ln * 20, 16, 16, 2, 1, 14);
                    }
                for (int k = 0; k < 8; k++) t26_draw_box(&c, 220 + k * 20, 283, 8, 8, 1, 1, 14);
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                int id1 = aid[(size_t)201 * (size_t)W + 221u], id2 = aid[(size_t)294 * (size_t)W + 221u];
                KP_CHECK(id1 >= 1 && id2 >= 1 && id1 != id2);
                KP_CHECK_EQ(aid[(size_t)283 * (size_t)W + 220u], id2);
            } else if (sub == 3) {
                /* R4-3: 1px-jittered `18x4` & `22x3` sheared + `22x2` straight horizontal hatching -> `na=0` */
                const int jgy[13] = { 3, 4, 3, 5, 2, 4, 3, 4, 3, 5, 3, 4, 3 };
                int y1 = 260, y2 = 260, y3 = 260;
                for (int r = 0; r < 14; r++) {
                    kp_canvas_fill_rect(&c, 180, y1, 189, y1 + 2, 14);
                    kp_canvas_fill_rect(&c, 189, y1 + 2, 198, y1 + 4, 14);
                    kp_canvas_fill_rect(&c, 340, y2, 351, y2 + 2, 14);
                    kp_canvas_fill_rect(&c, 351, y2 + 1, 362, y2 + 3, 14);
                    kp_canvas_fill_rect(&c, 500, y3, 522, y3 + 2, 14);
                    if (r < 13) { y1 += 4 + jgy[r]; y2 += 3 + jgy[r]; y3 += 2 + jgy[r]; }
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 0);
            } else if (sub == 4) {
                /* R4-4: 1x-DPI (`800x1000`) 2-stroke hollow narrow radical (`5x20`) -> `na=1, 5u` */
                for (int r = 0; r < 5; r++) {
                    int y2 = 260 + r * 26;
                    t26_draw_box(&c, 380, y2, 4, 20, 1, 0, 14);
                    t26_draw_box(&c, 385, y2, 5, 20, 1, 0, 14);
                    t26_draw_box(&c, 392, y2, 4, 20, 1, 0, 14);
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 1);
                KP_CHECK_EQ(ak[1], 5u);
            } else if (sub == 5) {
                /* R4-4: 2x-DPI (`1600x2400`) 2-stroke hollow narrow radical (`10x40`) -> `na=1, 5u` */
                for (int r = 0; r < 5; r++) {
                    int y = 500 + r * 50;
                    t26_draw_box(&c, 780, y, 8, 40, 2, 0, 14);
                    t26_draw_box(&c, 790, y, 10, 40, 2, 0, 14);
                    t26_draw_box(&c, 804, y, 8, 40, 2, 0, 14);
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 1);
                KP_CHECK_EQ(ak[1], 5u);
            } else {
                /* R4-5: 1-col V & 1-line H with sparse 1-char ruby/bouten on both sides + 1px AA -> `na=2` */
                for (int r = 0; r < 6; r++) t26_draw_box(&c, 390, 240 + r * 20, 16, 16, 2, 1, 14);
                t26_draw_box(&c, 380, 243, 8, 9, 1, 1, 14);
                t26_draw_box(&c, 408, 303, 8, 9, 1, 1, 14);
                for (int k = 0; k < 6; k++) t26_draw_box(&c, 260 + k * 20, 500, 16, 16, 2, 1, 14);
                t26_draw_box(&c, 264, 490, 8, 8, 1, 1, 14);
                t26_draw_box(&c, 324, 518, 8, 8, 1, 1, 14);
                for (int y = 230; y < 540; y++) {
                    for (int x = 250; x < 430; x++) {
                        if (c.px[(size_t)y * (size_t)W + (size_t)x] != 255u) continue;
                        if (c.px[(size_t)y * (size_t)W + (size_t)(x - 1)] < 50u
                            || c.px[(size_t)y * (size_t)W + (size_t)(x + 1)] < 50u
                            || c.px[(size_t)(y - 1) * (size_t)W + (size_t)x] < 50u
                            || c.px[(size_t)(y + 1) * (size_t)W + (size_t)x] < 50u) {
                            c.px[(size_t)y * (size_t)W + (size_t)x] = 175u;
                        }
                    }
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                int idv = aid[(size_t)241 * (size_t)W + 391u], idh = aid[(size_t)501 * (size_t)W + 261u];
                KP_CHECK(idv >= 1 && ak[idv] == 5u && idh >= 1 && ak[idh] == 4u);
            }
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }

    /* (l) Stage B-V2-R5 targeted regressions (`R5-1 .. R5-3`):
     *   sub=0: R5-1(1) 2-line H-note + interior furigana (`gy=18 > max_h=16`) direct S3D & E2E atomic (`na=1`)!
     *   sub=1: R5-1(2) 4-line H sou-ruby (`8` & `12` chars/line, `gy=17`) stays `na=1, kind=4u`!
     *   sub=2: R5-1(3) 7-line H paragraph (`>5*max_ch`) + 1 interior ruby stays `na=1, kind=4u`!
     *   sub=3: R5-1(4) H-ruby `wing_hit` parity binds cleanly to non-wing host (`na=2`, no orphan)!
     *   sub=4: R5-2 1x & 2x DPI multi-column sheared/tapered horizontal hatching (`gy=2/3`) -> `na=0`!
     *   sub=5: R5-3(1) 2.8° & 1.4° skewed sou-ruby false-merge (`na=2`) and false-split (`na=1`)!
     *   sub=6: R5-3(2) 5-col sou-ruby V-block + detached 2-char/1-char stub (post-ruby `med_rb_dx2`) -> NOT stolen! */
    {
        for (int sub = 0; sub < 7; sub++) {
            const int W = (sub == 4) ? 1600 : 800;
            const int H = (sub == 4) ? 2400 : ((sub == 1 || sub == 2 || sub == 3 || sub == 5) ? 1200 : 1000);
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            int pb = (sub == 4) ? 240 : 140;
            if (sub == 0) {
                /* R5-1(1): 2-line H-note + interior furigana (`gy=18 > max_h=16`) — direct S3D & E2E atomic! */
                kp_canvas_draw_panel(&c, 20, 20, 780, 185, 4, 215, 14);
                kp_canvas_draw_panel(&c, 20, 270, 780, 980, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, 780, 185, 240);
                fill_mask_rect(pm + 1 * np, W, H, 20, 270, 780, 980, 240);
                for (int k = 0; k < 10; k++) {
                    t26_draw_box(&c, 180 + k * 20, 198, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, 184 + k * 20, 222, 8, 8, 1, 1, 14);
                    t26_draw_box(&c, 180 + k * 20, 232, 16, 16, 2, 1, 14);
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 1);
                KP_CHECK_EQ(ak[1], 4u);
                KP_CHECK_EQ(aid[(size_t)199 * (size_t)W + 181u], 1);
                KP_CHECK_EQ(aid[(size_t)233 * (size_t)W + 181u], 1);
                /* Also verify E2E `kp_segment_ml_masks_u8` does NOT bisect Line 0 vs Line 1 across panels! */
                int mw = (W + 7) / 8, mh = (H + 7) / 8;
                size_t mp = (size_t)mw * (size_t)mh;
                uint8_t *pms = (uint8_t *)calloc(2u * mp, 1u);
                KP_CHECK(pms != NULL);
                fill_soft_rect_s8(pms + 0 * mp, mw, mh, W, H, 20, 20, 780, 185, 0.8, 245);
                fill_soft_rect_s8(pms + 1 * mp, mw, mh, W, H, 20, 270, 780, 980, 0.8, 245);
                float confs[2] = { 0.94f, 0.94f };
                kp_region_list_t rl = {0};
                KP_CHECK_EQ(kp_segment_ml_masks_u8(c.px, W, H, pms, confs, 2, NULL, NULL, 0, NULL, 0, mw, mh, 255, 1, &rl), 0);
                KP_CHECK_EQ(rl.count, 2);
                int own0 = region_owns_px(&rl, 0, 181, 199) ? 0 : (region_owns_px(&rl, 1, 181, 199) ? 1 : -1);
                int own1 = region_owns_px(&rl, 0, 181, 233) ? 0 : (region_owns_px(&rl, 1, 181, 233) ? 1 : -1);
                KP_CHECK(own0 >= 0 && own0 == own1);
                kp_region_list_free(&rl);
                free(pms);
            } else if (sub == 1) {
                /* R5-1(2): 4-line horizontal sou-ruby (`8` chars/line top, `12` chars/line bottom, `gy=17`) -> both `4u`! */
                kp_canvas_draw_panel(&c, 20, 20, W - 20, pb, 4, 215, 14);
                kp_canvas_draw_panel(&c, 20, H - pb, W - 20, H - 20, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, pb, 240);
                fill_mask_rect(pm + 1 * np, W, H, 20, H - pb, W - 20, H - 20, 240);
                for (int ln = 0; ln < 4; ln++) {
                    int y_top = 200 + ln * 33;
                    int y_bot = 520 + ln * 33;
                    for (int k = 0; k < 8; k++) {
                        t26_draw_box(&c, 200 + k * 20, y_top, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 204 + k * 20, y_top - 10, 8, 8, 1, 1, 14);
                    }
                    for (int k = 0; k < 12; k++) {
                        t26_draw_box(&c, 200 + k * 20, y_bot, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 204 + k * 20, y_bot - 10, 8, 8, 1, 1, 14);
                    }
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                int id1 = aid[(size_t)201 * (size_t)W + 201u], id2 = aid[(size_t)521 * (size_t)W + 201u];
                KP_CHECK(id1 >= 1 && ak[id1] == 4u && aid[(size_t)300 * (size_t)W + 201u] == id1);
                KP_CHECK(id2 >= 1 && ak[id2] == 4u && aid[(size_t)620 * (size_t)W + 201u] == id2);
            } else if (sub == 2) {
                /* R5-1(3): 7-line H paragraph (`h=158 > 5*max_ch=140`) + ONE interior ruby -> `na=1, 4u`! */
                kp_canvas_draw_panel(&c, 20, 20, W - 20, pb, 4, 215, 14);
                kp_canvas_draw_panel(&c, 20, H - pb, W - 20, H - 20, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, pb, 240);
                fill_mask_rect(pm + 1 * np, W, H, 20, H - pb, W - 20, H - 20, 240);
                const int ys[7] = { 200, 222, 244, 276, 298, 320, 342 };
                for (int ln = 0; ln < 7; ln++)
                    for (int k = 0; k < 8; k++)
                        t26_draw_box(&c, 220 + k * 20, ys[ln], 16, 16, 2, 1, 14);
                for (int k = 0; k < 8; k++) t26_draw_box(&c, 224 + k * 20, 266, 8, 8, 1, 1, 14);
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 1);
                KP_CHECK_EQ(ak[1], 4u);
                KP_CHECK_EQ(aid[(size_t)201 * (size_t)W + 221u], 1);
                KP_CHECK_EQ(aid[(size_t)343 * (size_t)W + 221u], 1);
            } else if (sub == 3) {
                /* R5-1(4): `h_ruby_host` `wing_hit` parity binds ruby to non-wing Line 1 -> `na=2`, no orphan! */
                kp_canvas_draw_panel(&c, 20, 20, W - 20, pb, 4, 215, 14);
                kp_canvas_draw_panel(&c, 20, H - pb, W - 20, H - 20, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, pb, 240);
                fill_mask_rect(pm + 1 * np, W, H, 20, H - pb, W - 20, H - 20, 240);
                fill_mask_rect(pm + 0 * np, W, H, 220, 217, 290, 221, 240); /* 4-row panel wing */
                for (int k = 0; k < 8; k++) {
                    t26_draw_box(&c, 220 + k * 20, 200, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, 224 + k * 20, 221, 8, 8, 1, 1, 14);
                    t26_draw_box(&c, 220 + k * 20, 235, 16, 16, 2, 1, 14);
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                int id0 = aid[(size_t)201 * (size_t)W + 221u], id1 = aid[(size_t)236 * (size_t)W + 221u];
                KP_CHECK(id0 >= 1 && id1 >= 1 && id0 != id1);
                KP_CHECK_EQ(aid[(size_t)221 * (size_t)W + 224u], id1);
            } else if (sub == 4) {
                /* R5-2: Multi-col 2x-DPI (`36x8`) & 1x-DPI (`18x4` sheared, `22x3` jittered/tapered) H-hatching -> `na=0`! */
                kp_canvas_draw_panel(&c, 20, 20, W - 20, pb, 4, 215, 14);
                kp_canvas_draw_panel(&c, 20, H - pb, W - 20, H - 20, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, pb, 240);
                fill_mask_rect(pm + 1 * np, W, H, 20, H - pb, W - 20, H - 20, 240);
                /* 2x DPI: 4 cols x 2 rows of 36x8 sheared H-hatching (`gx=12, gy=3`) */
                for (int col = 0; col < 4; col++)
                    for (int r = 0; r < 2; r++) {
                        int x = 400 + col * 48, y = 600 + r * 11;
                        kp_canvas_fill_rect(&c, x, y, x + 18, y + 4, 14);
                        kp_canvas_fill_rect(&c, x + 18, y + 4, x + 36, y + 8, 14);
                    }
                int na2 = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na2, ak, aid);
                KP_CHECK_EQ(na2, 0);
                /* 1x DPI (`800x1000`): 4 cols of 18x4 sheared, 22x3 jittered, 22x3 tapered H-hatching -> `na=0`! */
                const int W1 = 800, H1 = 1000;
                size_t np1 = (size_t)W1 * (size_t)H1;
                kp_canvas_t c1 = kp_canvas_new(W1, H1, 255);
                uint8_t *pm1 = (uint8_t *)calloc(2u * np1, 1u);
                int32_t *aid1 = (int32_t *)malloc(np1 * sizeof(int32_t));
                KP_CHECK(pm1 && aid1);
                kp_canvas_draw_panel(&c1, 20, 20, W1 - 20, 140, 4, 215, 14);
                kp_canvas_draw_panel(&c1, 20, H1 - 140, W1 - 20, H1 - 20, 4, 215, 14);
                fill_mask_rect(pm1 + 0 * np1, W1, H1, 20, 20, W1 - 20, 140, 240);
                fill_mask_rect(pm1 + 1 * np1, W1, H1, 20, H1 - 140, W1 - 20, H1 - 20, 240);
                for (int col = 0; col < 4; col++) {
                    for (int r = 0; r < 4; r++) {
                        int x = 160 + col * 24, y = 260 + r * 6;
                        kp_canvas_fill_rect(&c1, x, y, x + 9, y + 2, 14);
                        kp_canvas_fill_rect(&c1, x + 9, y + 2, x + 18, y + 4, 14);
                    }
                    const int jg[5] = { 2, 4, 2, 4, 2 };
                    int yj = 400;
                    for (int r = 0; r < 6; r++) {
                        int x = 160 + col * 28;
                        kp_canvas_fill_rect(&c1, x, yj, x + 11, yj + 2, 14);
                        kp_canvas_fill_rect(&c1, x + 11, yj + 1, x + 22, yj + 3, 14);
                        if (r < 5) yj += 3 + jg[r];
                    }
                    for (int r = 0; r < 2; r++) {
                        int x = 440 + col * 28, y = 400 + r * 5;
                        kp_canvas_fill_rect(&c1, x, y, x + 22, y + 2, 14);
                        kp_canvas_fill_rect(&c1, x, y + 2, x + 10, y + 3, 14);
                    }
                }
                int na1 = 0;
                t26_run_s3d_d1(&c1, pm1, 2, 0, &na1, ak, aid1);
                KP_CHECK_EQ(na1, 0);
                free(pm1); free(aid1); kp_canvas_free(&c1);
            } else if (sub == 5) {
                /* R5-3(1): 2.8° skewed sou-ruby false-merge (`na=2`) AND false-split (`na=1`)! */
                kp_canvas_draw_panel(&c, 20, 20, W - 20, pb, 4, 215, 14);
                kp_canvas_draw_panel(&c, 20, H - pb, W - 20, H - 20, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, pb, 240);
                fill_mask_rect(pm + 1 * np, W, H, 20, H - pb, W - 20, H - 20, 240);
                /* Left: two 3-col sou-ruby blocks (`20px` bare gap, 18 rows, `sx = -r` -> `na=2`!) */
                const int xs[6] = { 100, 132, 164, 200, 232, 264 };
                for (int r = 0; r < 18; r++) {
                    int sx = -r, y = 200 + r * 20;
                    for (int ci = 0; ci < 6; ci++) {
                        t26_draw_box(&c, xs[ci] + sx, y, 16, 16, 2, 1, 14);
                        if (ci != 2 && ci != 5) t26_draw_box(&c, xs[ci] + sx + 18, y + 3, 8, 9, 1, 1, 14);
                    }
                }
                /* Right: single 3-col sou-ruby block (`rb_gap=12, ruby_pad=14`, 28 rows, `sx = -r` -> `na=1`!) */
                for (int r = 0; r < 28; r++) {
                    int sx = -r, y = 200 + r * 20;
                    for (int ci = 0; ci < 3; ci++) {
                        int cx = 520 + ci * 42 + sx;
                        t26_draw_box(&c, cx, y, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, cx + 20, y + 3, 10, 9, 1, 1, 14);
                    }
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 3);
                int id_a = aid[(size_t)201 * (size_t)W + 101u], id_b = aid[(size_t)201 * (size_t)W + 201u];
                int id_c0 = aid[(size_t)201 * (size_t)W + 521u], id_c2 = aid[(size_t)201 * (size_t)W + 605u];
                KP_CHECK(id_a >= 1 && id_b >= 1 && id_a != id_b);
                KP_CHECK(id_c0 >= 1 && id_c0 == id_c2 && ak[id_c0] == 5u);
            } else {
                /* R5-3(2): 5-col sou-ruby V-block (`w=154 > 5*max_ch=140`) + detached 2-char & 1-char stubs
                 * (`20px` past rightmost ruby) MUST NOT steal detached stubs! */
                kp_canvas_draw_panel(&c, 20, 20, W - 20, pb, 4, 215, 14);
                kp_canvas_draw_panel(&c, 20, H - pb, W - 20, H - 20, 4, 215, 14);
                fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, pb, 240);
                fill_mask_rect(pm + 1 * np, W, H, 20, H - pb, W - 20, H - 20, 240);
                /* Top: 5-col sou-ruby + detached 2-char stub at `x=274` (`20px` past ruby at `246..254`) */
                for (int ci = 0; ci < 5; ci++)
                    for (int r = 0; r < 8; r++) {
                        t26_draw_box(&c, 100 + ci * 32, 200 + r * 20, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 100 + ci * 32 + 18, 203 + r * 20, 8, 9, 1, 1, 14);
                    }
                for (int r = 0; r < 2; r++) t26_draw_box(&c, 274, 200 + r * 20, 16, 16, 2, 1, 14);
                /* Bottom: 5-col sou-ruby + detached 1-char stub at `x=274` */
                for (int ci = 0; ci < 5; ci++)
                    for (int r = 0; r < 8; r++) {
                        t26_draw_box(&c, 100 + ci * 32, 500 + r * 20, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 100 + ci * 32 + 18, 503 + r * 20, 8, 9, 1, 1, 14);
                    }
                t26_draw_box(&c, 274, 500, 16, 16, 2, 1, 14);
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                KP_CHECK_EQ(aid[(size_t)201 * (size_t)W + 275u], 0);
                KP_CHECK_EQ(aid[(size_t)501 * (size_t)W + 275u], 0);
            }
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }

    /* (m) Stage B-V2-R6 Geometry (`R6-1 .. R6-8`) + Optical (diagonal open-panel grass hatching wall) regressions:
     *   sub=0: R6-1 4-line H sou-ruby (4-char dense 1.5-ruby + ragged `{4,6,4,4}` + ragged `{8,8,8,4}`) -> `4u`!
     *   sub=1: R6-2 5-col V sou-ruby + uniform RTL 2-char trailing stub WITH its own ruby + 1px bare jitter -> `na=1` + E2E!
     *   sub=2: R6-3 2.86° skewed H-notes across 4px border, 6px panel wing, 24px gap, & skewed R4-2 dual-side H-ruby!
     *   sub=3: R6-4 1x & 2x DPI >5*max_ch H paragraph with descender + ruby -> atomic `na=1, 4u`!
     *   sub=4: R6-5 ±2.8° skewed V sou-ruby + detached stubs (Step 4b1/4b2) & 36px detached glyph (Step 4e) -> NOT stolen!
     *   sub=5: R6-6 2-char sparse interior H-ruby (`na=1`) + 3-col V-block & external 3..4-char small H-footnote (`na=2`)!
     *   sub=6: R6-7 4-char genuine H-footer kept (`x=378` not dropped) + 2-sided detached stubs (`left+right`) NOT slicing Row 0!
     *   sub=7: R6-8 18x5/36x10 3-step, 16x4 overlapping, mixed 20x2+20x3 H-hatching + diagonal open-panel grass wall -> `na=0`! */
    {
        for (int sub = 0; sub < 8; sub++) {
            const int W = (sub == 3 || sub == 7) ? 1600 : 800;
            const int H = (sub == 3 || sub == 7) ? 2400 : 1200;
            size_t np = (size_t)W * (size_t)H;
            kp_canvas_t c = kp_canvas_new(W, H, 255);
            uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
            int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
            KP_CHECK(pm && aid);
            int pb = (sub == 3 || sub == 7) ? 240 : 140;
            kp_canvas_draw_panel(&c, 20, 20, W - 20, pb, 4, 215, 14);
            kp_canvas_draw_panel(&c, 20, H - pb, W - 20, H - 20, 4, 215, 14);
            fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, pb, 240);
            fill_mask_rect(pm + 1 * np, W, H, 20, H - pb, W - 20, H - 20, 240);
            if (sub == 0) {
                /* R6-1: (a) 4-char dense 1.5-ruby, (b) ragged {4,6,4,4}, (c) ragged {8,8,8,4} -> 3x `4u`! */
                for (int ln = 0; ln < 4; ln++) {
                    int y = 240 + ln * 33;
                    for (int k = 0; k < 4; k++) t26_draw_box(&c, 120 + k * 20, y, 16, 16, 2, 1, 14);
                    for (int k = 0; k < 6; k++) t26_draw_box(&c, 120 + (k * 68) / 5, y - 10, 8, 8, 1, 1, 14);
                }
                const int rc1[4] = { 4, 6, 4, 4 };
                for (int ln = 0; ln < 4; ln++) {
                    int y = 240 + ln * 33;
                    for (int k = 0; k < rc1[ln]; k++) {
                        t26_draw_box(&c, 420 + k * 20, y, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 424 + k * 20, y - 10, 8, 8, 1, 1, 14);
                    }
                }
                const int rc2[4] = { 8, 8, 8, 4 };
                for (int ln = 0; ln < 4; ln++) {
                    int y = 560 + ln * 33;
                    for (int k = 0; k < rc2[ln]; k++) {
                        t26_draw_box(&c, 200 + k * 20, y, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 204 + k * 20, y - 10, 8, 8, 1, 1, 14);
                    }
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 3);
                int id1 = aid[(size_t)241 * (size_t)W + 121u], id2 = aid[(size_t)241 * (size_t)W + 421u], id3 = aid[(size_t)561 * (size_t)W + 201u];
                KP_CHECK(id1 >= 1 && ak[id1] == 4u && aid[(size_t)340 * (size_t)W + 121u] == id1);
                KP_CHECK(id2 >= 1 && ak[id2] == 4u && aid[(size_t)340 * (size_t)W + 421u] == id2);
                KP_CHECK(id3 >= 1 && ak[id3] == 4u && aid[(size_t)660 * (size_t)W + 201u] == id3);
            } else if (sub == 1) {
                /* R6-2: 5-col V sou-ruby + uniform RTL 2-char trailing stub WITH ruby (top) + 1px bare jitter (bot) */
                for (int ci = 0; ci < 5; ci++)
                    for (int r = 0; r < 8; r++) {
                        t26_draw_box(&c, 260 + ci * 32, 200 + r * 20, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 260 + ci * 32 + 18, 203 + r * 20, 8, 9, 1, 1, 14);
                    }
                for (int r = 0; r < 2; r++) {
                    t26_draw_box(&c, 228, 200 + r * 20, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, 246, 203 + r * 20, 8, 9, 1, 1, 14);
                }
                for (int ci = 0; ci < 5; ci++)
                    for (int r = 0; r < 8; r++) {
                        t26_draw_box(&c, 260 + ci * 32, 560 + r * 20, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 260 + ci * 32 + 18, 563 + r * 20, 8, 9, 1, 1, 14);
                    }
                for (int r = 0; r < 2; r++) t26_draw_box(&c, 227, 560 + r * 20, 16, 16, 2, 1, 14); /* 1px jitter gx=17 */
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                int id1 = aid[(size_t)201 * (size_t)W + 229u], id2 = aid[(size_t)561 * (size_t)W + 228u];
                KP_CHECK(id1 >= 1 && ak[id1] == 5u && aid[(size_t)201 * (size_t)W + 389u] == id1);
                KP_CHECK(id2 >= 1 && ak[id2] == 5u && aid[(size_t)561 * (size_t)W + 389u] == id2);
            } else if (sub == 2) {
                /* R6-3: 2.86° skewed H-notes across 4px border, 6px wing, 24px gap, & skewed R4-2 dual-side H-ruby */
                for (int k = 0; k < 16; k++) {
                    int x = 140 + k * 20, sy = k;
                    t26_draw_box(&c, x, 200 + sy, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, x, 228 + sy, 16, 16, 2, 1, 14);
                    kp_canvas_fill_rect(&c, x, 220 + sy, x + 20, 224 + sy, 14); /* 4px skewed crisp border */
                    t26_draw_box(&c, x, 360 + sy, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, x, 388 + sy, 16, 16, 2, 1, 14);
                    fill_mask_rect(pm + 0 * np, W, H, x, 379 + sy, x + 20, 385 + sy, 240); /* 6px skewed panel wing */
                    t26_draw_box(&c, x, 520 + sy, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, x, 560 + sy, 16, 16, 2, 1, 14); /* 24px gap > max_h=16 */
                }
                /* Skewed R4-2 (4-line Note 1 + ruby 7px below + 4-line Note 2 2px below ruby) */
                for (int k = 0; k < 12; k++) {
                    int x = 140 + k * 20, sy = k;
                    for (int ln = 0; ln < 4; ln++) {
                        t26_draw_box(&c, x, 700 + ln * 20 + sy, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, x, 793 + ln * 20 + sy, 16, 16, 2, 1, 14);
                    }
                    t26_draw_box(&c, x + 4, 783 + sy, 8, 8, 1, 1, 14);
                }
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 8);
                KP_CHECK(aid[(size_t)201 * (size_t)W + 141u] != aid[(size_t)229 * (size_t)W + 141u]);
                KP_CHECK(aid[(size_t)361 * (size_t)W + 141u] != aid[(size_t)389 * (size_t)W + 141u]);
                KP_CHECK(aid[(size_t)521 * (size_t)W + 141u] != aid[(size_t)561 * (size_t)W + 141u]);
                int rn1 = aid[(size_t)701 * (size_t)W + 141u], rn2 = aid[(size_t)794 * (size_t)W + 141u];
                KP_CHECK(rn1 >= 1 && rn2 >= 1 && rn1 != rn2 && aid[(size_t)783 * (size_t)W + 144u] == rn2);
            } else if (sub == 3) {
                /* R6-4: 2x-DPI 6-line H sou-ruby + 42px descender (top) + 1x-DPI 7-line H + descender + ruby */
                for (int ln = 0; ln < 6; ln++) {
                    int y = 480 + ln * 72;
                    for (int k = 0; k < 8; k++) {
                        t26_draw_box(&c, 300 + k * 40, y, 32, (ln == 1 && k == 3) ? 42 : 36, 4, 1, 14);
                        t26_draw_box(&c, 308 + k * 40, y - 20, 16, 16, 2, 1, 14);
                    }
                }
                int na2 = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na2, ak, aid);
                KP_CHECK_EQ(na2, 1);
                KP_CHECK_EQ(ak[1], 4u);
                const int W1 = 800, H1 = 1200;
                size_t np1 = (size_t)W1 * (size_t)H1;
                kp_canvas_t c1 = kp_canvas_new(W1, H1, 255);
                uint8_t *pm1 = (uint8_t *)calloc(2u * np1, 1u);
                int32_t *aid1 = (int32_t *)malloc(np1 * sizeof(int32_t));
                KP_CHECK(pm1 && aid1);
                kp_canvas_draw_panel(&c1, 20, 20, W1 - 20, 140, 4, 215, 14);
                kp_canvas_draw_panel(&c1, 20, H1 - 140, W1 - 20, H1 - 20, 4, 215, 14);
                fill_mask_rect(pm1 + 0 * np1, W1, H1, 20, 20, W1 - 20, 140, 240);
                fill_mask_rect(pm1 + 1 * np1, W1, H1, 20, H1 - 140, W1 - 20, H1 - 20, 240);
                const int ys[7] = { 200, 224, 248, 282, 306, 330, 354 };
                for (int ln = 0; ln < 7; ln++)
                    for (int k = 0; k < 8; k++)
                        t26_draw_box(&c1, 220 + k * 20, ys[ln], 16, (ln == 1 && k == 3) ? 19 : 16, 2, 1, 14);
                for (int k = 0; k < 8; k++) t26_draw_box(&c1, 224 + k * 20, 272, 8, 8, 1, 1, 14);
                int na1 = 0;
                t26_run_s3d_d1(&c1, pm1, 2, 0, &na1, ak, aid1);
                KP_CHECK_EQ(na1, 1);
                KP_CHECK_EQ(ak[1], 4u);
                free(pm1); free(aid1); kp_canvas_free(&c1);
            } else if (sub == 4) {
                /* R6-5: -2.8° skewed 5-col sou-ruby + detached 2-char stub (left) + -2.8° 24-row V + 36px glyph (right) */
                for (int r = 0; r < 18; r++) {
                    int sx = -r, y = 200 + r * 20;
                    for (int ci = 0; ci < 5; ci++) {
                        t26_draw_box(&c, 160 + ci * 32 + sx, y, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 160 + ci * 32 + sx + 18, y + 3, 8, 9, 1, 1, 14);
                    }
                }
                for (int r = 0; r < 2; r++) t26_draw_box(&c, 124, 200 + r * 20, 16, 16, 2, 1, 14); /* 20px left of Row 0 */
                for (int r = 0; r < 24; r++) {
                    int sx = -r, y = 200 + r * 20;
                    for (int ci = 0; ci < 3; ci++) t26_draw_box(&c, 520 + ci * 24 + sx, y, 16, 16, 2, 1, 14);
                }
                t26_draw_box(&c, 482, 240, 16, 16, 2, 1, 14); /* 36px left of Row 2 -> NOT stolen! */
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 2);
                KP_CHECK_EQ(aid[(size_t)201 * (size_t)W + 125u], 0);
                KP_CHECK_EQ(aid[(size_t)241 * (size_t)W + 483u], 0);
            } else if (sub == 5) {
                /* R6-6: 2-char sparse interior H-ruby (`na=1`) + 3-col V-block & external 3-char small H-footnote (`na=2`) */
                for (int k = 0; k < 10; k++) {
                    t26_draw_box(&c, 180 + k * 20, 200, 16, 16, 2, 1, 14);
                    t26_draw_box(&c, 180 + k * 20, 234, 16, 16, 2, 1, 14);
                }
                t26_draw_box(&c, 184, 224, 8, 8, 1, 1, 14);
                t26_draw_box(&c, 194, 224, 8, 8, 1, 1, 14);
                for (int ci = 0; ci < 3; ci++)
                    for (int r = 0; r < 5; r++)
                        t26_draw_box(&c, 300 + ci * 26, 480 + r * 20, 16, 16, 2, 1, 14);
                for (int k = 0; k < 3; k++) t26_draw_box(&c, 304 + k * 10, 581, 8, 8, 1, 1, 14); /* 3-char small H-footnote */
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK_EQ(na, 3);
                int idh = aid[(size_t)201 * (size_t)W + 181u];
                int idv = aid[(size_t)481 * (size_t)W + 301u], idf = aid[(size_t)581 * (size_t)W + 304u];
                KP_CHECK(idh >= 1 && ak[idh] == 4u && aid[(size_t)235 * (size_t)W + 181u] == idh);
                KP_CHECK(idv >= 1 && idf >= 1 && idv != idf && ak[idv] == 5u && ak[idf] == 4u);
            } else if (sub == 6) {
                /* R6-7: 4-char H-footer below 3-col V-block keeps 4th char + 2-sided detached stubs don't slice Row 0! */
                for (int ci = 0; ci < 3; ci++)
                    for (int r = 0; r < 6; r++)
                        t26_draw_box(&c, 100 + ci * 26, 200 + r * 20, 16, 16, 2, 1, 14);
                for (int k = 0; k < 4; k++) t26_draw_box(&c, 100 + k * 26, 322, 16, 16, 2, 1, 14);
                for (int ci = 0; ci < 5; ci++)
                    for (int r = 0; r < 8; r++) {
                        t26_draw_box(&c, 400 + ci * 32, 200 + r * 20, 16, 16, 2, 1, 14);
                        t26_draw_box(&c, 400 + ci * 32 + 18, 203 + r * 20, 8, 9, 1, 1, 14);
                    }
                t26_draw_box(&c, 364, 200, 16, 16, 2, 1, 14); /* detached 1-char LEFT */
                t26_draw_box(&c, 574, 200, 16, 16, 2, 1, 14); /* detached 1-char RIGHT */
                int na = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
                KP_CHECK(aid[(size_t)323 * (size_t)W + 179u] >= 1); /* 4th char of H-footer NEVER dropped! */
                int id5 = aid[(size_t)201 * (size_t)W + 401u];
                KP_CHECK(id5 >= 1 && ak[id5] == 5u && aid[(size_t)341 * (size_t)W + 401u] == id5);
                KP_CHECK_EQ(aid[(size_t)201 * (size_t)W + 365u], 0);
                KP_CHECK_EQ(aid[(size_t)201 * (size_t)W + 575u], 0);
            } else {
                /* R6-8: 2x 36x10 3-step + 1x 18x5 3-step, 16x4 overlapping, mixed 20x2+20x3 H-hatching + open-panel diagonal grass -> na=0! */
                for (int col = 0; col < 4; col++)
                    for (int r = 0; r < 6; r++) {
                        int x = 400 + col * 48, y = 500 + r * 14;
                        kp_canvas_fill_rect(&c, x, y, x + 12, y + 4, 14);
                        kp_canvas_fill_rect(&c, x + 12, y + 2, x + 24, y + 6, 14);
                        kp_canvas_fill_rect(&c, x + 24, y + 6, x + 36, y + 10, 14);
                    }
                int na2 = 0;
                t26_run_s3d_d1(&c, pm, 2, 0, &na2, ak, aid);
                KP_CHECK_EQ(na2, 0);
                const int W1 = 800, H1 = 1000;
                size_t np1 = (size_t)W1 * (size_t)H1;
                kp_canvas_t c1 = kp_canvas_new(W1, H1, 255);
                uint8_t *pm1 = (uint8_t *)calloc(2u * np1, 1u);
                int32_t *aid1 = (int32_t *)malloc(np1 * sizeof(int32_t));
                KP_CHECK(pm1 && aid1);
                kp_canvas_draw_panel(&c1, 20, 20, W1 - 20, 140, 4, 215, 14);
                kp_canvas_draw_panel(&c1, 20, H1 - 140, W1 - 20, H1 - 20, 4, 215, 14);
                fill_mask_rect(pm1 + 0 * np1, W1, H1, 20, 20, W1 - 20, 140, 240);
                fill_mask_rect(pm1 + 1 * np1, W1, H1, 20, H1 - 140, W1 - 20, H1 - 20, 240);
                for (int col = 0; col < 4; col++) {
                    for (int r = 0; r < 6; r++) {
                        int x = 120 + col * 24, y = 240 + r * 8;
                        kp_canvas_fill_rect(&c1, x, y, x + 6, y + 2, 14);
                        kp_canvas_fill_rect(&c1, x + 6, y + 1, x + 12, y + 3, 14);
                        kp_canvas_fill_rect(&c1, x + 12, y + 3, x + 18, y + 5, 14);
                        int x2 = 300 + col * 22, y2 = 240 + r * 7;
                        kp_canvas_fill_rect(&c1, x2, y2, x2 + 10, y2 + 2, 14);
                        kp_canvas_fill_rect(&c1, x2 + 6, y2 + 2, x2 + 16, y2 + 4, 14);
                    }
                    for (int r = 0; r < 4; r++) {
                        int x = 500 + col * 26, y = 240 + r * 5;
                        if (r & 1) {
                            kp_canvas_fill_rect(&c1, x, y, x + 10, y + 2, 14);
                            kp_canvas_fill_rect(&c1, x + 10, y + 1, x + 20, y + 3, 14);
                        } else {
                            kp_canvas_fill_rect(&c1, x, y, x + 20, y + 2, 14);
                        }
                    }
                }
                /* Diagonal non-candidate open-panel grass hatching wall + panel-interior art clumps poking 4px
                 * below an open bottom panel edge (80% inside core pm=240!) -> MUST reject (`na == 0`)! */
                fill_mask_rect(pm1 + 0 * np1, W1, H1, 20, 140, W1 - 20, 560, 240);
                t26_draw_box(&c1, 260, 544, 16, 20, 2, 1, 14);
                t26_draw_box(&c1, 282, 544, 16, 20, 2, 1, 14);
                for (int y = 520; y < 564; y++) {
                    int dx = (y - 520) / 3;
                    kp_canvas_fill_rect(&c1, 304 + dx, y, 307 + dx, y + 1, 14); /* continuous tilted panel-art stroke */
                }
                t26_draw_box(&c1, 324, 544, 16, 20, 2, 1, 14);
                t26_draw_box(&c1, 346, 544, 16, 20, 2, 1, 14);
                for (int k = 0; k < 4; k++) t26_draw_box(&c1, 460 + k * 22, 544, 16, 20, 2, 1, 14); /* 80% inside core panel */
                int na1 = 0;
                t26_run_s3d_d1(&c1, pm1, 2, 0, &na1, ak, aid1);
                KP_CHECK_EQ(na1, 0);
                free(pm1); free(aid1); kp_canvas_free(&c1);
            }
            free(pm); free(aid); kp_canvas_free(&c);
        }
    }

    /* (n) Stage B-V2-R7 Geometry (`R7-1`) exact-D1 regression: staggered 2-line H-note with
     *     equal-overlap ties (`+13px`, 11px vs 11px) AND asymmetric overlaps (`+11px`, 9px vs 13px)
     *     straddling a panel wing across the gap MUST accumulate all overlapping pairs symmetrically
     *     (invariant under horizontal reflection AND `(c1, c2)` swap -> `na == 2`, exact 0-ULP D1!). */
    for (int sub = 0; sub < 2; sub++) {
        const int W = 800, H = 800;
        size_t np = (size_t)W * (size_t)H;
        kp_canvas_t c = kp_canvas_new(W, H, 255);
        uint8_t *pm = (uint8_t *)calloc(2u * np, 1u), ak[1024];
        int32_t *aid = (int32_t *)malloc(np * sizeof(int32_t));
        KP_CHECK(pm && aid);
        kp_canvas_draw_panel(&c, 20, 20, W - 20, 120, 4, 215, 14);
        kp_canvas_draw_panel(&c, 20, 680, W - 20, H - 20, 4, 215, 14);
        fill_mask_rect(pm + 0 * np, W, H, 20, 20, W - 20, 120, 240);
        fill_mask_rect(pm + 1 * np, W, H, 20, 680, W - 20, H - 20, 240);
        int shift = (sub == 0) ? 13 : 11; /* sub=0: exact 11px vs 11px tie; sub=1: 9px vs 13px swap! */
        for (int k = 0; k < 5; k++) {
            t26_draw_box(&c, 200 + k * 26, 300, 24, 18, 2, 1, 14);
            t26_draw_box(&c, 200 + shift + k * 26, 326, 24, 18, 2, 1, 14);
        }
        /* Place 8px panel wing strictly in the smaller/leftmost overlapping intervals `[200+k*26 .. 200+shift+(k-1)*26+24)` */
        for (int k = 1; k < 5; k++) {
            int ox0 = 200 + k * 26;
            int ox1 = 200 + shift + (k - 1) * 26 + 24;
            fill_mask_rect(pm + 0 * np, W, H, ox0, 318, ox1, 326, 240);
        }
        int na = 0;
        t26_run_s3d_d1(&c, pm, 2, 0, &na, ak, aid);
        KP_CHECK_EQ(na, 2);
        int id0 = aid[(size_t)301 * (size_t)W + 201u];
        int id1 = aid[(size_t)327 * (size_t)W + (size_t)(201 + shift)];
        KP_CHECK(id0 >= 1 && id1 >= 1 && id0 != id1 && ak[id0] == 4u && ak[id1] == 4u);
        free(pm); free(aid); kp_canvas_free(&c);
    }
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_t01_exact_d1_mirror_equivariance);
    KP_RUN_TEST(test_t02_min2_monoid_and_geo_metric_bounds);
    KP_RUN_TEST(test_t03_duchi_simplex_projection_axioms);
    KP_RUN_TEST(test_t04_pdhg_flux_antisymmetry_and_contraction);
    KP_RUN_TEST(test_t05_cross_gutter_skirt_anti_peeling);
    KP_RUN_TEST(test_t06_thick_frame_vs_wide_gutter_monotonicity);
    KP_RUN_TEST(test_t07_t_junction_waveguide_immunity);
    KP_RUN_TEST(test_t08_cross_gutter_sfx_atomic_ownership);
    KP_RUN_TEST(test_t09_open_neck_protruding_balloon_atomicity);
    KP_RUN_TEST(test_t10_dark_substrate_white_balloon);
    KP_RUN_TEST(test_t11_nested_insets_permutation_invariant);
    KP_RUN_TEST(test_t12_wrapper_suppression_clean_gutters_and_bubble_guard);
    KP_RUN_TEST(test_t13_zero_ink_erasure_and_gutter_dust_filter);
    KP_RUN_TEST(test_t14_photometry_invariance_and_bounds);
    KP_RUN_TEST(test_t15_flush_slice_inset_band_diag_and_soft_seed);
    KP_RUN_TEST(test_t16_overhang_sfx_and_dark_shaded_balloon);
    KP_RUN_TEST(test_t17_clean_gutter_photometry_and_float_hardening);
    KP_RUN_TEST(test_t18_small_core_inset_skirt_balloon_wall_and_outlined_sfx);
    KP_RUN_TEST(test_t19_wall_overhang_nested_inset_stage3c_d1_and_non_erasure);
    KP_RUN_TEST(test_t20_peeler_scaling_shaded_balloons_insets_arch_and_corridors);
    KP_RUN_TEST(test_t21_inset_bright_cavity_jordan_perp_corridor_cavity_and_peeler_dos);
    KP_RUN_TEST(test_t22_cavity_wavefront_inset_occlusion_tjunc_and_overhang_atomicity);
    KP_RUN_TEST(test_t23_slanted_corner_double_border_3wall_bleed_dark_lut_and_roi_resample);
    KP_RUN_TEST(test_t24_top2_geodesic_isolation_and_bounds_hardening);
    KP_RUN_TEST(test_t25_gutter_translator_notes_atomicity_ownership_and_controls);
    KP_RUN_TEST(test_t26_stage3d_v2_cell_graph_and_r9_torture);
    return kp_test_summary("test_variational_segment");
}
