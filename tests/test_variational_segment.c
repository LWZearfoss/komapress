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
    return kp_test_summary("test_variational_segment");
}
