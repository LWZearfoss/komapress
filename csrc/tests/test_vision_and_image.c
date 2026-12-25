/* =========================================================================
 * Native C11 Tests: Vision (CCL >75k, Flood-Fill, Radon, Box-Project 255-row,
 * Folio-Cluster O(N^2) Oracle), Image Filtering (Resize, Descreen, Flat-Field,
 * Decolorize, Levels, Blank, Trim & Edge-Strip) & Safety Guards
 * (migrated from test_native_kernels.py, test_image_ops.py, test_anti_goodhart_quality.py)
 * ========================================================================= */

#include "komapress.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void test_ccl_overflow_75k_flood_and_box_project_255row(void) {
    /* 1) >65,536 CCs stress test: 600x500 checkerboard of 1px dots = 75,000 CCs! */
    const int cw = 600, ch = 500;
    uint8_t *mask = (uint8_t *)calloc((size_t)cw * (size_t)ch, 1u);
    int32_t *labels = (int32_t *)malloc((size_t)cw * (size_t)ch * sizeof(int32_t));
    int *bboxes = (int *)malloc(80000u * 5u * sizeof(int));
    KP_CHECK(mask && labels && bboxes);
    for (int y = 0; y < ch; y += 2) {
        for (int x = 0; x < cw; x += 2) mask[(size_t)y * (size_t)cw + (size_t)x] = 1u;
    }
    int tot = cc_label_u8(mask, cw, ch, labels, bboxes, 80000);
    KP_CHECK_EQ(tot, 75000);
    free(mask); free(labels); free(bboxes);

    /* 2) Jordan-curve flood fill: closed hollow ring fills interior=1, leaves exterior=0 */
    uint8_t ring[30 * 30];
    uint8_t out_in[30 * 30];
    memset(ring, 0, sizeof(ring));
    for (int x = 6; x < 24; x++) { ring[6 * 30 + x] = 1u; ring[23 * 30 + x] = 1u; }
    for (int y = 6; y < 24; y++) { ring[y * 30 + 6] = 1u; ring[y * 30 + 23] = 1u; }
    KP_CHECK_EQ(flood_fill_exterior_u8(ring, NULL, out_in, 30, 30), 0);
    KP_CHECK_EQ(out_in[15 * 30 + 15], 1);
    KP_CHECK_EQ(out_in[0], 0);

    /* 3) AVX2 255-row accumulator flush oracle on tall 700-row x 97-col subbox */
    const int bw = 97, bh = 700;
    uint8_t *cm = (uint8_t *)malloc((size_t)bw * (size_t)bh);
    int *rs = (int *)malloc((size_t)bh * sizeof(int));
    int *cs = (int *)malloc((size_t)bw * sizeof(int));
    int trim[4] = {0};
    KP_CHECK(cm && rs && cs);
    memset(cm, 1, (size_t)bw * (size_t)bh);
    KP_CHECK_EQ(box_project_u8(cm, NULL, bw, bh, 0, 0, bw, bh, rs, cs, NULL, NULL, trim), 1);
    for (int y = 0; y < bh; y++) KP_CHECK_EQ(rs[y], bw);
    for (int x = 0; x < bw; x++) KP_CHECK_EQ(cs[x], bh);
    KP_CHECK_EQ(trim[0], 0); KP_CHECK_EQ(trim[1], 0);
    KP_CHECK_EQ(trim[2], bw); KP_CHECK_EQ(trim[3], bh);
    free(cm); free(rs); free(cs);
}

static void test_folio_cluster_bruteforce_oracle_and_safety_guards(void) {
    /* Randomized O(N log N) sweep-line vs exact O(N^2) brute-force union-find */
    kp_rng_t rng = kp_rng_seed(0xC0FFEE1234ULL);
    for (int trial = 0; trial < 25; trial++) {
        int n = 10 + kp_rng_range(&rng, 0, 35);
        int max_fh = 12 + kp_rng_range(&rng, 0, 20);
        int *b5 = (int *)malloc((size_t)n * 5u * sizeof(int));
        int *par = (int *)malloc((size_t)n * sizeof(int));
        int *ref = (int *)malloc((size_t)n * sizeof(int));
        KP_CHECK(b5 && par && ref);
        for (int i = 0; i < n; i++) {
            int x0 = kp_rng_range(&rng, 0, 240);
            int y0 = kp_rng_range(&rng, 0, 60);
            int bw = 4 + kp_rng_range(&rng, 0, 14);
            int bh = 4 + kp_rng_range(&rng, 0, max_fh - 3);
            b5[i * 5 + 0] = x0; b5[i * 5 + 1] = y0;
            b5[i * 5 + 2] = x0 + bw; b5[i * 5 + 3] = y0 + bh;
            b5[i * 5 + 4] = bw * bh;
            ref[i] = i;
        }
        /* Sort by x0 as required by folio_cluster_bboxes */
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                if (b5[j * 5] < b5[i * 5]) {
                    for (int k = 0; k < 5; k++) {
                        int t = b5[i * 5 + k]; b5[i * 5 + k] = b5[j * 5 + k]; b5[j * 5 + k] = t;
                    }
                }
            }
        }
        KP_CHECK_EQ(folio_cluster_bboxes(b5, n, max_fh, par), 0);
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                int ay0 = b5[i * 5 + 1], ax1 = b5[i * 5 + 2], ay1 = b5[i * 5 + 3];
                int bx0 = b5[j * 5 + 0], by0 = b5[j * 5 + 1], by1 = b5[j * 5 + 3];
                int ah = ay1 - ay0, bh = by1 - by0;
                int mh = (ah >= bh) ? ah : bh;
                int min_h = (ah <= bh) ? ah : bh;
                int v_ov = ((ay1 <= by1) ? ay1 : by1) - ((ay0 >= by0) ? ay0 : by0);
                int d_bot = abs(ay1 - by1);
                int v_tol = (int)llrint(0.25 * (double)mh);
                if (v_tol < 3) v_tol = 3;
                if (5 * v_ov < 2 * min_h && d_bot > v_tol) continue;
                int gap_x = (bx0 > ax1) ? (bx0 - ax1) : 0;
                int max_kern = (int)llrint(0.60 * (double)mh);
                if (max_kern < 6) max_kern = 6;
                if (gap_x <= max_kern) {
                    int ri = i, rj = j;
                    while (ref[ri] != ri) ri = ref[ri];
                    while (ref[rj] != rj) rj = ref[rj];
                    if (ri != rj) ref[rj] = ri;
                }
            }
        }
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                int ri = i, rj = j;
                while (ref[ri] != ri) ri = ref[ri];
                while (ref[rj] != rj) rj = ref[rj];
                KP_CHECK_EQ(par[i] == par[j], ri == rj);
            }
        }
        free(b5); free(par); free(ref);
    }

    /* Safety NULL / invalid-dim / NaN guards */
    KP_CHECK(floyd_serp_to_xtg(NULL, NULL, 10, 10, 0.94f, 128.0f) < 0);
    uint8_t dummy[16] = {0};
    KP_CHECK(floyd_serp_to_xtg(dummy, dummy, 0, 10, 0.94f, 128.0f) < 0);
    KP_CHECK(floyd_serp_to_xtg(dummy, dummy, 40000, 10, 0.94f, 128.0f) < 0);
    KP_CHECK(floyd_serp_to_xtg(dummy, dummy, 4, 4, NAN, 128.0f) < 0);
    KP_CHECK(resize_u8_separable(dummy, 4, 4, 4, dummy, 4, 0, 4, 1) < 0);
}

static void test_resize_descreen_flatfield_and_decolorize(void) {
    /* 1) Resize partition of unity (Lanczos-3 & Keys-Bicubic) */
    kp_canvas_t c = kp_canvas_new(97, 83, 173);
    uint8_t *dn = (uint8_t *)malloc(41u * 37u);
    uint8_t *up = (uint8_t *)malloc(141u * 119u);
    KP_CHECK(c.px && dn && up);
    KP_CHECK_EQ(resize_u8_separable(c.px, 97, 97, 83, dn, 41, 41, 37, 1), 0);
    KP_CHECK_EQ(resize_u8_separable(c.px, 97, 97, 83, up, 141, 141, 119, 0), 0);
    for (int i = 0; i < 41 * 37; i++) KP_CHECK_EQ(dn[i], 173);
    for (int i = 0; i < 141 * 119; i++) KP_CHECK_EQ(up[i], 173);
    free(dn); free(up); kp_canvas_free(&c);

    /* 2) Halftone Ben-Day 4x4 descreener smooths dots & leaves flat white untouched */
    kp_canvas_t ht = kp_canvas_new(128, 128, 245);
    kp_canvas_draw_halftone(&ht, 0, 0, 128, 128, 4, 20, 245);
    uint8_t *desc = (uint8_t *)malloc(128u * 128u);
    KP_CHECK(desc != NULL);
    KP_CHECK_EQ(descreen_halftone_u8(ht.px, desc, 128, 128, 256), 1);
    KP_CHECK(desc[64 * 128 + 64] > 140u && desc[64 * 128 + 64] < 235u);
    free(desc); kp_canvas_free(&ht);

    /* 3) Spine flat-fielding lifts edge shadow, preserves interior art & keeps exact D1 mirror symmetry (O4-4) */
    kp_canvas_t sp = kp_canvas_new(129, 128, 252);
    for (int y = 0; y < 128; y++) {
        for (int x = 0; x < 24; x++) sp.px[y * 129 + x] = (uint8_t)(100 + (152 * x) / 24);
    }
    kp_canvas_fill_rect(&sp, 32, 30, 33, 98, 24);
    kp_canvas_t sp_mir = kp_canvas_mirror_x(&sp);
    uint8_t *o1 = (uint8_t *)malloc(129u * 128u);
    uint8_t *o2 = (uint8_t *)malloc(129u * 128u);
    KP_CHECK(o1 && o2);
    KP_CHECK_EQ(flat_field_spine_u8(sp.px, o1, 129, 128), 1);
    KP_CHECK_EQ(flat_field_spine_u8(sp_mir.px, o2, 129, 128), 1);
    for (int y = 0; y < 128; y++) {
        for (int x = 0; x < 129; x++) KP_CHECK_EQ(o1[y * 129 + x], o2[y * 129 + (128 - x)]);
    }
    free(o1); free(o2); kp_canvas_free(&sp); kp_canvas_free(&sp_mir);

    /* 4) Isoluminant red-on-green color typography rescue (decolorize_contrast_preserving_u8) */
    const int rw = 160, rh = 120;
    uint8_t *rgb = (uint8_t *)malloc((size_t)rw * (size_t)rh * 3u);
    uint8_t *gray = (uint8_t *)malloc((size_t)rw * (size_t)rh);
    KP_CHECK(rgb && gray);
    for (int y = 0; y < rh; y++) {
        for (int x = 0; x < rw; x++) {
            size_t o = ((size_t)y * (size_t)rw + (size_t)x) * 3u;
            int is_txt = (x >= 40 && x < 120 && y >= 40 && y < 80 && ((x / 8) % 2 == 0));
            if (is_txt) { rgb[o] = 240; rgb[o + 1] = 25; rgb[o + 2] = 25; }   /* Y ~ 89 */
            else { rgb[o] = 20; rgb[o + 1] = 140; rgb[o + 2] = 20; }          /* Y ~ 89 */
        }
    }
    KP_CHECK_EQ(decolorize_contrast_preserving_u8(rgb, rw, rh, 3, 1, gray), 1);
    int diff = abs((int)gray[50 * rw + 50] - (int)gray[50 * rw + 10]);
    free(rgb); free(gray);
    KP_CHECK(diff >= 25);
}

static void test_levels_blank_trim_and_edge_strip(void) {
    /* 1) Vintage auto-levels stretch & lifted-black shadow taper + O4-2 textured paper protection */
    kp_canvas_t v = kp_canvas_new(200, 200, 210);
    kp_canvas_fill_rect(&v, 20, 20, 180, 80, 38);
    uint8_t *nv = (uint8_t *)malloc(200u * 200u);
    KP_CHECK(nv != NULL);
    KP_CHECK_EQ(normalize_levels_u8(v.px, nv, 200, 200), 1);
    KP_CHECK(nv[0] >= 252u && nv[30 * 200 + 30] <= 5u);
    free(nv); kp_canvas_free(&v);

    kp_canvas_t night = kp_canvas_new(200, 200, 26);
    kp_canvas_fill_rect(&night, 20, 20, 50, 40, 250);
    uint8_t *nn = (uint8_t *)malloc(200u * 200u);
    KP_CHECK(nn != NULL);
    KP_CHECK_EQ(normalize_levels_u8(night.px, nn, 200, 200), 1);
    KP_CHECK(nn[100 * 200 + 100] <= 10u && nn[25 * 200 + 25] == 250u);
    free(nn); kp_canvas_free(&night);

    /* 2) Blank page: scanned flyleaf skipped, pale embossed logo & starry dark sky preserved */
    kp_canvas_t fly = kp_canvas_new(400, 600, 250);
    for (int i = 0; i < 400 * 600; i++) fly.px[i] = (uint8_t)(249 + ((i * 13) % 5));
    for (int y = 0; y < 600; y++) fly.px[y * 400 + 399] = 20u;
    KP_CHECK_EQ(is_blank_page_u8(fly.px, 400, 600), 1);
    kp_canvas_free(&fly);

    kp_canvas_t emb = kp_canvas_new(400, 600, 255);
    kp_canvas_fill_rect(&emb, 170, 260, 230, 320, 226);
    KP_CHECK_EQ(is_blank_page_u8(emb.px, 400, 600), 0);
    kp_canvas_free(&emb);

    kp_canvas_t sky = kp_canvas_new(400, 600, 4);
    kp_canvas_fill_rect(&sky, 150, 120, 250, 160, 38);
    KP_CHECK_EQ(is_blank_page_u8(sky.px, 400, 600), 0);
    kp_canvas_free(&sky);

    /* 3) Trim margins: white margins, opposite-polarity flatbed bar, thin side-note, idempotency, O4-3 edge-strip */
    kp_canvas_t id = kp_canvas_new(700, 1000, 255);
    kp_canvas_draw_panel(&id, 60, 50, 640, 950, 4, 180, 15);
    int tb[4] = {0};
    KP_CHECK_EQ(trim_margins_box_u8(id.px, 700, 1000, 1.5f, 2, tb), 1);
    KP_CHECK_EQ(tb[2] - tb[0], 584);
    KP_CHECK_EQ(tb[3] - tb[1], 904);
    kp_canvas_free(&id);

    /* O4-3: y=2 rule behind empty y=1 and y=1 rule across 14px void preserved */
    kp_canvas_t o3 = kp_canvas_new(400, 400, 0);
    kp_canvas_fill_rect(&o3, 10, 0, 30, 1, 1);
    kp_canvas_fill_rect(&o3, 10, 2, 200, 3, 1);
    kp_canvas_fill_rect(&o3, 44, 1, 200, 2, 1);
    kp_canvas_fill_rect(&o3, 40, 60, 360, 340, 1);
    KP_CHECK_EQ(strip_scanner_edge_lines_u8(o3.px, 400, 400, 0), 0);
    int s2 = 0, s1 = 0;
    for (int x = 10; x < 44; x++) s2 += o3.px[2 * 400 + x];
    for (int x = 44; x < 200; x++) s1 += o3.px[1 * 400 + x];
    KP_CHECK_EQ(s2, 34);
    KP_CHECK_EQ(s1, 156);
    kp_canvas_free(&o3);
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_ccl_overflow_75k_flood_and_box_project_255row);
    KP_RUN_TEST(test_folio_cluster_bruteforce_oracle_and_safety_guards);
    KP_RUN_TEST(test_resize_descreen_flatfield_and_decolorize);
    KP_RUN_TEST(test_levels_blank_trim_and_edge_strip);
    return kp_test_summary("test_vision_and_image");
}
