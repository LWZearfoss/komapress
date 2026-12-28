/*
 * Komapress Native Host Runtime & Hybrid Neural-Symbolic End-to-End Tests (Pure C11).
 *
 * Covers:
 *   1. Built-in FIPS-180-4 SHA-256 verification against NIST test vectors.
 *   2. Exact-D1 letterboxing (`kp_rtmdet_letterbox_d1_f32`) mirror symmetry across all 3 BGR channels.
 *   3. Exact-D1 half-pixel logit bilinear upsampling + sigmoid (`kp_rtmdet_upsample_logits_sigmoid_f32`).
 *   4. Hybrid neural-symbolic detector (`kp_rtmdet_create_mock` + `kp_rtmdet_detect_u8` + `kp_hybrid_arbitrate_u8`):
 *      - Clean 2-panel neural output accepted with bit-exact D1 symmetry & 0 defects.
 *      - Defective neural output (massive detached ink) lazily rescued by symbolic C11 engine!
 *      - Missing multi-panel neural output (0 panels) lazily rescued by symbolic C11 engine!
 *   5. Natural sorting (`kp_natural_compare`), PGM/PPM decoding, multi-worker chapter encoding determinism,
 *      atomic disk cache hit, and `.xtc` volume write + inspect round-trip!
 */
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <math.h>
#include <png.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>
#ifdef KP_HAVE_LIBJPEG
#include <jpeglib.h>
#endif

#include "komapress.h"
#include "kp_internal.h"
#include "kp_test_canvas.h"
#include "kp_test_harness.h"

static void test_sha256_nist_vectors(void) {
    char tmp[] = "/tmp/kp_sha_XXXXXX";
    int fd = mkstemp(tmp);
    KP_CHECK(fd >= 0);
    KP_CHECK_EQ(write(fd, "abc", 3), 3);
    close(fd);

    char hex[65] = {0};
    KP_CHECK_EQ(kp_sha256_file(tmp, hex), 0);
    KP_CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
    unlink(tmp);
}

static void test_letterbox_and_logit_upsample_d1_exact(void) {
    int W = 400, H = 600;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&c, 20, 30, 380, 280, 4, 175, 12);
    kp_canvas_draw_panel(&c, 20, 320, 380, 570, 4, 150, 12);
    kp_canvas_fill_rect(&c, 60, 80, 140, 200, 20);
    kp_canvas_t cm = kp_canvas_mirror_x(&c);

    size_t sz = 3u * 960u * 960u;
    float *t1 = (float *)malloc(sz * sizeof(float));
    float *t2 = (float *)malloc(sz * sizeof(float));
    KP_CHECK(t1 && t2);
    int nw1, nh1, px1, py1, nw2, nh2, px2, py2;
    KP_CHECK_EQ(kp_rtmdet_letterbox_d1_f32(c.px, W, H, 960, t1, &nw1, &nh1, &px1, &py1), 0);
    KP_CHECK_EQ(kp_rtmdet_letterbox_d1_f32(cm.px, W, H, 960, t2, &nw2, &nh2, &px2, &py2), 0);
    KP_CHECK_EQ(nw1, nw2);
    KP_CHECK_EQ(nh1, nh2);
    KP_CHECK_EQ(px1, px2);
    KP_CHECK_EQ(py1, py2);
    KP_CHECK_EQ(nw1 % 16, 0);
    KP_CHECK_EQ(nh1 % 16, 0);

    size_t plane = 960u * 960u;
    for (int ch = 0; ch < 3; ch++) {
        for (int y = py1; y < py1 + nh1; y += 5) {
            for (int x = px1; x < px1 + nw1; x += 3) {
                float a = t1[(size_t)ch * plane + (size_t)y * 960u + (size_t)x];
                float b = t2[(size_t)ch * plane + (size_t)y * 960u + (size_t)(959 - x)];
                KP_CHECK(fabsf(a - b) == 0.0f);
            }
        }
    }
    free(t1); free(t2);
    kp_canvas_free(&cm); kp_canvas_free(&c);

    /* Non-dyadic 600x900 -> 640x960 exact-D1 Q14 resample symmetry across ALL 3 BGR channels! */
    {
        int nw_w = 600, nw_h = 900;
        kp_canvas_t nc = kp_canvas_new(nw_w, nw_h, 255);
        for (int y = 0; y < nw_h; y++) {
            for (int x = 0; x < nw_w; x++) {
                nc.px[(size_t)y * (size_t)nw_w + (size_t)x] = (uint8_t)(((x * 11 + y * 17) ^ (x >> 1)) & 255);
            }
        }
        kp_canvas_t ncm = kp_canvas_mirror_x(&nc);
        float *nt1 = (float *)malloc(sz * sizeof(float));
        float *nt2 = (float *)malloc(sz * sizeof(float));
        KP_CHECK(nt1 && nt2);
        int a1, a2, b1, b2, c1, c2, d1, d2;
        KP_CHECK_EQ(kp_rtmdet_letterbox_d1_f32(nc.px, nw_w, nw_h, 960, nt1, &a1, &b1, &c1, &d1), 0);
        KP_CHECK_EQ(kp_rtmdet_letterbox_d1_f32(ncm.px, nw_w, nw_h, 960, nt2, &a2, &b2, &c2, &d2), 0);
        KP_CHECK_EQ(a1, 640);
        KP_CHECK_EQ(b1, 960);
        KP_CHECK_EQ(a1, a2);
        KP_CHECK_EQ(b1, b2);
        KP_CHECK_EQ(c1, c2);
        KP_CHECK_EQ(d1, d2);
        for (int y = d1; y < d1 + b1; y += 7) {
            for (int x = c1; x < c1 + a1; x += 5) {
                float va = nt1[(size_t)y * 960u + (size_t)x];
                float vb = nt2[(size_t)y * 960u + (size_t)(959 - x)];
                KP_CHECK(va == vb);
            }
        }
        free(nt1); free(nt2);
        kp_canvas_free(&ncm); kp_canvas_free(&nc);
    }

    /* Half-pixel logit bilinear upsample + sigmoid: exact D1 horizontal reflection! */
    float *l1 = (float *)calloc(120u * 120u, sizeof(float));
    float *l2 = (float *)calloc(120u * 120u, sizeof(float));
    KP_CHECK(l1 && l2);
    for (int y = 0; y < 120; y++) {
        for (int x = 0; x < 120; x++) {
            float v = (x >= 20 && x < 75 && y >= 15 && y < 100) ? (3.5f - 0.04f * (float)x) : -4.0f;
            l1[y * 120 + x] = v;
            l2[y * 120 + (119 - x)] = v;
        }
    }
    float *p1 = (float *)malloc((size_t)nw1 * (size_t)nh1 * sizeof(float));
    float *p2 = (float *)malloc((size_t)nw1 * (size_t)nh1 * sizeof(float));
    KP_CHECK(p1 && p2);
    KP_CHECK_EQ(kp_rtmdet_upsample_logits_sigmoid_f32(l1, 120, 120, nw1, nh1, px1, py1, 8, p1), 0);
    KP_CHECK_EQ(kp_rtmdet_upsample_logits_sigmoid_f32(l2, 120, 120, nw1, nh1, px1, py1, 8, p2), 0);
    for (int y = 0; y < nh1; y += 3) {
        for (int x = 0; x < nw1; x += 3) {
            KP_CHECK(fabsf(p1[y * nw1 + x] - p2[y * nw1 + (nw1 - 1 - x)]) < 1e-6f);
        }
    }
    free(l1); free(l2); free(p1); free(p2);
}

typedef struct {
    int mode; /* 0=clean 2-panel, 1=defective 2-panel (missing bottom panel), 2=empty */
    int nw, nh, px, py;
} mock_ctx_t;

static int mock_infer_cb(const float *tensor_nchw, void *user_ctx, kp_rtmdet_raw_t *out) {
    (void)tensor_nchw;
    mock_ctx_t *mc = (mock_ctx_t *)user_ctx;
    memset(out, 0, sizeof(*out));
    out->mask_dim = 120;
    out->mask_stride = 8;
    if (mc->mode == 2) return 0;

    int n = 2;
    out->n_dets = n;
    out->dets = (float *)calloc((size_t)n * 5u, sizeof(float));
    out->labels = (int64_t *)calloc((size_t)n, sizeof(int64_t));
    out->masks = (float *)malloc((size_t)n * 120u * 120u * sizeof(float));
    for (int i = 0; i < n * 120 * 120; i++) out->masks[i] = -6.0f;

    /* Panel 0 (top half) */
    out->labels[0] = 1;
    out->dets[0] = (float)(mc->px + 20);
    out->dets[1] = (float)(mc->py + 20);
    out->dets[2] = (float)(mc->px + mc->nw - 20);
    out->dets[3] = (float)(mc->py + mc->nh / 2 - 16);
    out->dets[4] = 0.94f;

    /* Panel 1 (bottom half in mode 0; tiny broken sliver in mode 1 so symbolic arbiter rescues!) */
    out->labels[1] = 1;
    out->dets[5] = (float)(mc->px + 20);
    out->dets[6] = (float)(mc->py + mc->nh / 2 + 16);
    out->dets[7] = (float)(mc->px + (mc->mode == 0 ? mc->nw - 20 : 120));
    out->dets[8] = (float)(mc->py + (mc->mode == 0 ? mc->nh - 20 : mc->nh / 2 + 116));
    out->dets[9] = 0.92f;

    for (int k = 0; k < n; k++) {
        int mx0 = (int)(out->dets[k * 5 + 0] / 8.0f);
        int my0 = (int)(out->dets[k * 5 + 1] / 8.0f);
        int mx1 = (int)(out->dets[k * 5 + 2] / 8.0f);
        int my1 = (int)(out->dets[k * 5 + 3] / 8.0f);
        for (int y = my0; y < my1 && y < 120; y++) {
            for (int x = mx0; x < mx1 && x < 120; x++) {
                out->masks[(size_t)k * 120u * 120u + (size_t)y * 120u + (size_t)x] = 6.0f;
            }
        }
    }
    return 0;
}

static void draw_grid_art(kp_canvas_t *c, int x0, int y0, int x1, int y1, int step) {
    for (int y = y0; y < y1; y += step) kp_canvas_fill_rect(c, x0, y, x1, y + 2, 40);
    for (int x = x0; x < x1; x += step) kp_canvas_fill_rect(c, x, y0, x + 2, y1, 40);
}

static void check_d1_regions(const kp_canvas_t *src, const kp_region_list_t *r1, const kp_region_list_t *r2) {
    KP_CHECK_EQ(r1->count, r2->count);
    for (int i = 0; i < r1->count; i++) {
        KP_CHECK_EQ(r2->regions[i].x0, src->w - r1->regions[i].x1);
        KP_CHECK_EQ(r2->regions[i].x1, src->w - r1->regions[i].x0);
        KP_CHECK_EQ(r2->regions[i].y0, r1->regions[i].y0);
        KP_CHECK_EQ(r2->regions[i].y1, r1->regions[i].y1);
    }
}

static void test_hybrid_arbitration_and_d1(void) {
    int W = 600, H = 900;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&c, 30, 30, 570, 430, 4, 180, 12);
    kp_canvas_draw_panel(&c, 30, 470, 570, 870, 4, 175, 12);
    draw_grid_art(&c, 50, 50, 550, 410, 24);
    draw_grid_art(&c, 50, 490, 550, 850, 24);

    float *tmp = (float *)malloc(3u * 960u * 960u * sizeof(float));
    mock_ctx_t mc = {0};
    KP_CHECK_EQ(kp_rtmdet_letterbox_d1_f32(c.px, W, H, 960, tmp, &mc.nw, &mc.nh, &mc.px, &mc.py), 0);
    free(tmp);

    /* Case 1: Clean 2-panel neural masks -> accepted with 0 defects & bit-exact D1 */
    mc.mode = 0;
    kp_rtmdet_t *det = kp_rtmdet_create_mock(mock_infer_cb, &mc, 1);
    KP_CHECK(det != NULL);
    kp_region_list_t r1 = {0}, r2 = {0};
    int bg1 = 0, bg2 = 0;
    KP_CHECK_EQ(kp_rtmdet_detect_u8(det, c.px, W, H, 1, 552, 768, 1, 0, &r1, &bg1), 0);
    KP_CHECK_EQ(r1.count, 2);
    kp_canvas_t cm = kp_canvas_mirror_x(&c);
    KP_CHECK_EQ(kp_rtmdet_detect_u8(det, cm.px, W, H, 0, 552, 768, 1, 0, &r2, &bg2), 0);
    KP_CHECK_EQ(r2.count, 2);
    check_d1_regions(&c, &r1, &r2);
    kp_region_list_free(&r1); kp_region_list_free(&r2);
    kp_canvas_free(&cm);

    /* Case 2: Defective neural output (drops bottom panel) -> symbolic safety gate rescues BOTH panels! */
    mc.mode = 1;
    KP_CHECK_EQ(kp_rtmdet_detect_u8(det, c.px, W, H, 1, 552, 768, 1, 0, &r1, &bg1), 0);
    KP_CHECK_EQ(r1.count, 2);
    KP_CHECK(r1.regions[1].x1 >= 550 && r1.regions[1].y1 >= 850);
    kp_region_list_free(&r1);

    /* Case 3: Empty neural output -> symbolic safety gate rescues BOTH panels! */
    mc.mode = 2;
    KP_CHECK_EQ(kp_rtmdet_detect_u8(det, c.px, W, H, 1, 552, 768, 1, 0, &r1, &bg1), 0);
    KP_CHECK_EQ(r1.count, 2);
    kp_region_list_free(&r1);

    kp_rtmdet_destroy(det);
    kp_canvas_free(&c);
}

/* Edge-box clamping, NaN score rejection, mask_stride==1 bounds, multithreaded mock safety,
 * and kp_hybrid_arbitrate_u8 corrupted-mask / splash / shadowed-scan invariants */
static int mock_nan_and_edge_cb(const float *tensor_nchw, void *user_ctx, kp_rtmdet_raw_t *out) {
    (void)tensor_nchw;
    int mode = *(const int *)user_ctx;
    memset(out, 0, sizeof(*out));
    if (mode == 0) {
        /* NaN confidence + out-of-bounds edge coordinates -> NaN dropped, valid edge boxes clamped cleanly! */
        out->mask_dim = 120;
        out->mask_stride = 8;
        out->n_dets = 3;
        out->dets = (float *)calloc(3u * 5u, sizeof(float));
        out->labels = (int64_t *)calloc(3u, sizeof(int64_t));
        out->masks = (float *)malloc(3u * 120u * 120u * sizeof(float));
        for (int i = 0; i < 3 * 120 * 120; i++) out->masks[i] = -6.0f;
        /* Det 0: NaN score MUST be rejected cleanly */
        out->labels[0] = 1;
        out->dets[0] = 100.0f; out->dets[1] = 100.0f; out->dets[2] = 500.0f; out->dets[3] = 500.0f;
        out->dets[4] = NAN;
        /* Det 1 & 2: left/right edge-overshooting panels (exact symmetric clamping!) */
        out->labels[1] = 1;
        out->dets[5] = -10.0f; out->dets[6] = 10.0f; out->dets[7] = 970.0f; out->dets[8] = 460.0f;
        out->dets[9] = 0.92f;
        out->labels[2] = 1;
        out->dets[10] = -10.0f; out->dets[11] = 500.0f; out->dets[12] = 970.0f; out->dets[13] = 970.0f;
        out->dets[14] = 0.91f;
        for (int y = 2; y < 56; y++) for (int x = 20; x < 100; x++) out->masks[1 * 120 * 120 + y * 120 + x] = 6.0f;
        for (int y = 64; y < 118; y++) for (int x = 20; x < 100; x++) out->masks[2 * 120 * 120 + y * 120 + x] = 6.0f;
    } else if (mode == 2) {
        /* Maskless box-only detections (raw.masks == NULL): MUST return 0 cleanly, NOT OOM (-1)! */
        out->mask_dim = 120;
        out->mask_stride = 8;
        out->n_dets = 2;
        out->dets = (float *)calloc(2u * 5u, sizeof(float));
        out->labels = (int64_t *)calloc(2u, sizeof(int64_t));
        out->masks = NULL;
        out->labels[0] = 1;
        out->dets[0] = 20.0f; out->dets[1] = 20.0f; out->dets[2] = 940.0f; out->dets[3] = 440.0f; out->dets[4] = 0.90f;
        out->labels[1] = 2;
        out->dets[5] = 200.0f; out->dets[6] = 100.0f; out->dets[7] = 300.0f; out->dets[8] = 150.0f; out->dets[9] = 0.88f;
    } else {
        /* mask_stride == 1 (full 960x960 probability mode) with small synthetic mask_dim=64 -> safe bounds check! */
        out->mask_dim = 64;
        out->mask_stride = 1;
        out->n_dets = 1;
        out->dets = (float *)calloc(5u, sizeof(float));
        out->labels = (int64_t *)calloc(1u, sizeof(int64_t));
        out->masks = (float *)calloc(64u * 64u, sizeof(float));
        out->labels[0] = 1;
        out->dets[0] = 10.0f; out->dets[1] = 10.0f; out->dets[2] = 50.0f; out->dets[3] = 50.0f; out->dets[4] = 0.90f;
    }
    return 0;
}

typedef struct {
    kp_rtmdet_t *det;
    const uint8_t *px;
    int w, h;
    int ok;
} thr_mock_arg_t;

static void *thr_mock_worker(void *arg) {
    thr_mock_arg_t *ta = (thr_mock_arg_t *)arg;
    kp_region_list_t rl = {0};
    int bg = 0;
    int rc = kp_rtmdet_detect_u8(ta->det, ta->px, ta->w, ta->h, 1, 552, 768, 1, 0, &rl, &bg);
    ta->ok = (rc == 0 && rl.count == 2);
    kp_region_list_free(&rl);
    return NULL;
}

static void test_rtmdet_hardening_and_arbitrate_bounds(void) {
    int W = 600, H = 900;
    kp_canvas_t c = kp_canvas_new(W, H, 255);
    kp_canvas_draw_panel(&c, 20, 20, 580, 420, 4, 175, 12);
    kp_canvas_draw_panel(&c, 20, 480, 580, 880, 4, 170, 12);
    draw_grid_art(&c, 40, 40, 560, 400, 24);
    draw_grid_art(&c, 40, 500, 560, 860, 24);

    /* 1) NaN score dropped + out-of-bounds edge coordinates clamped + multithreaded mock safety */
    int mode0 = 0;
    kp_rtmdet_t *det0 = kp_rtmdet_create_mock(mock_nan_and_edge_cb, &mode0, 1);
    KP_CHECK(det0 != NULL);
    pthread_t th[4];
    thr_mock_arg_t args[4];
    for (int t = 0; t < 4; t++) {
        args[t] = (thr_mock_arg_t){ det0, c.px, W, H, 0 };
        KP_CHECK_EQ(pthread_create(&th[t], NULL, thr_mock_worker, &args[t]), 0);
    }
    for (int t = 0; t < 4; t++) {
        pthread_join(th[t], NULL);
        KP_CHECK_EQ(args[t].ok, 1);
    }
    kp_rtmdet_destroy(det0);

    /* 2) mask_stride==1 with mask_dim < py+nh MUST NOT OOB-read (falls back cleanly to symbolic!) */
    int mode1 = 1;
    kp_rtmdet_t *det1 = kp_rtmdet_create_mock(mock_nan_and_edge_cb, &mode1, 1);
    KP_CHECK(det1 != NULL);
    kp_region_list_t r_s1 = {0};
    int bg_s1 = 0;
    KP_CHECK_EQ(kp_rtmdet_detect_u8(det1, c.px, W, H, 1, 552, 768, 1, 0, &r_s1, &bg_s1), 0);
    KP_CHECK_EQ(r_s1.count, 2);
    kp_region_list_free(&r_s1);
    kp_rtmdet_destroy(det1);

    /* 2b) Maskless box-only detections (`raw.masks == NULL`) return 0 cleanly instead of OOM -1! */
    int mode2 = 2;
    kp_rtmdet_t *det2 = kp_rtmdet_create_mock(mock_nan_and_edge_cb, &mode2, 1);
    KP_CHECK(det2 != NULL);
    KP_CHECK_EQ(kp_rtmdet_detect_u8(det2, c.px, W, H, 1, 552, 768, 1, 0, &r_s1, &bg_s1), 0);
    KP_CHECK_EQ(r_s1.count, 2);
    kp_region_list_free(&r_s1);
    kp_rtmdet_destroy(det2);

    /* 3) kp_hybrid_arbitrate_u8 rejects corrupted/OOB/inverted ML regions cleanly (rescues via symbolic!) */
    kp_region_t bad_regs[2];
    memset(bad_regs, 0, sizeof(bad_regs));
    bad_regs[0].x0 = 500; bad_regs[0].y0 = 100; bad_regs[0].x1 = 100; bad_regs[0].y1 = 400; /* inverted x0>x1 */
    bad_regs[0].mask_offset = -1;
    bad_regs[1].x0 = 20; bad_regs[1].y0 = 480; bad_regs[1].x1 = 580; bad_regs[1].y1 = 880;
    bad_regs[1].mask_offset = 999999; bad_regs[1].mask_w = 560; bad_regs[1].mask_h = 400;  /* OOB mask_offset */
    kp_region_list_t bad_ml = { bad_regs, 2, NULL, 0, NULL, 0 };
    kp_region_list_t out_fix = {0};
    int out_bg = 0;
    KP_CHECK_EQ(kp_hybrid_arbitrate_u8(c.px, W, H, &bad_ml, 255, 1, 552, 768, 1, 0, &out_fix, &out_bg), 0);
    KP_CHECK_EQ(out_fix.count, 2);
    kp_region_list_free(&out_fix);
    kp_canvas_free(&c);
}

static void wr_le16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)(v >> 8); }
static void wr_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
static void wr_le64(uint8_t *p, uint64_t v) { wr_le32(p, (uint32_t)v); wr_le32(p + 4, (uint32_t)(v >> 32)); }

static void test_codec_security_zip64_epub_and_cache_sig(void) {
    /* 1) kp_config_cache_signature responds to EVERY pipeline parameter */
    kp_config_t ca, cb;
    kp_config_default(&ca);
    char sa[256], sb[256];
    KP_CHECK(kp_config_cache_signature(&ca, sa, (int)sizeof(sa)) > 0);
    cb = ca; cb.footer_corner_pad = 36;
    KP_CHECK(kp_config_cache_signature(&cb, sb, (int)sizeof(sb)) > 0);
    KP_CHECK(strcmp(sa, sb) != 0);
    cb = ca; cb.margin_pad = 8;
    KP_CHECK(kp_config_cache_signature(&cb, sb, (int)sizeof(sb)) > 0);
    KP_CHECK(strcmp(sa, sb) != 0);
    cb = ca; cb.panel_gap = 24;
    KP_CHECK(kp_config_cache_signature(&cb, sb, (int)sizeof(sb)) > 0);
    KP_CHECK(strcmp(sa, sb) != 0);
    cb = ca; cb.target_zoom = 1.95f;
    KP_CHECK(kp_config_cache_signature(&cb, sb, (int)sizeof(sb)) > 0);
    KP_CHECK(strcmp(sa, sb) != 0);

    /* 2) Crafted ZIP64 wraparound archive (lfh_off = UINT64_MAX - 15) MUST fail closed cleanly! */
    char tmp_dir[] = "/tmp/kp_sec_test_XXXXXX";
    KP_CHECK(mkdtemp(tmp_dir) != NULL);
    char bad_cbz[512];
    snprintf(bad_cbz, sizeof(bad_cbz), "%s/wrap64.cbz", tmp_dir);
    {
        uint8_t z[256];
        memset(z, 0, sizeof(z));
        /* CDH at offset 0 (46 + 7 name + 28 ZIP64 extra = 81 bytes), EOCD at offset 81 (22 bytes) */
        const char *nm = "001.pgm";
        wr_le32(z + 0, 0x02014b50u);
        wr_le32(z + 20, 0xFFFFFFFFu); /* comp_sz -> ZIP64 */
        wr_le32(z + 24, 0xFFFFFFFFu); /* uncomp_sz -> ZIP64 */
        wr_le16(z + 28, 7u);
        wr_le16(z + 30, 28u);
        wr_le32(z + 42, 0xFFFFFFFFu); /* lfh_off -> ZIP64 */
        memcpy(z + 46, nm, 7);
        wr_le16(z + 53, 0x0001u); wr_le16(z + 55, 24u);
        wr_le64(z + 57, 32ULL);                /* uncomp_sz */
        wr_le64(z + 65, 32ULL);                /* comp_sz */
        wr_le64(z + 73, UINT64_MAX - 15ULL);   /* wraparound lfh_off! */
        wr_le32(z + 81, 0x06054b50u);
        wr_le16(z + 81 + 8, 1u);
        wr_le16(z + 81 + 10, 1u);
        wr_le32(z + 81 + 12, 81u);
        wr_le32(z + 81 + 16, 0u);
        FILE *f = fopen(bad_cbz, "wb");
        KP_CHECK(f != NULL);
        fwrite(z, 1u, 103u, f);
        fclose(f);

        kp_blob_list_t bl = {0};
        /* Must NOT crash/OOB under ASan: either returns -1 or extracts 0 images cleanly! */
        int rc = kp_encode_chapter_cached(bad_cbz, NULL, &ca, NULL, 1, 1, &bl);
        KP_CHECK(rc != 0 || bl.count == 0);
        kp_blob_list_free(&bl);
    }

    /* 3) Recursive directory chapter cache invalidation when nested image content changes */
    {
        char ch_dir[512], sub_dir[544], cache_dir[512], img_p[576];
        snprintf(ch_dir, sizeof(ch_dir), "%s/dir_ch", tmp_dir);
        snprintf(sub_dir, sizeof(sub_dir), "%s/sub", ch_dir);
        snprintf(cache_dir, sizeof(cache_dir), "%s/cache", tmp_dir);
        snprintf(img_p, sizeof(img_p), "%s/01.pgm", sub_dir);
        KP_CHECK_EQ(mkdir(ch_dir, 0755), 0);
        KP_CHECK_EQ(mkdir(sub_dir, 0755), 0);
        KP_CHECK_EQ(mkdir(cache_dir, 0755), 0);

        kp_canvas_t p1 = kp_canvas_new(300, 420, 255);
        kp_canvas_draw_panel(&p1, 20, 20, 280, 400, 4, 180, 12);
        FILE *f = fopen(img_p, "wb");
        KP_CHECK(f != NULL);
        fprintf(f, "P5\n%d %d\n255\n", p1.w, p1.h);
        fwrite(p1.px, 1u, (size_t)p1.w * (size_t)p1.h, f);
        fclose(f);
        kp_canvas_free(&p1);

        kp_blob_list_t b_a = {0}, b_b = {0};
        KP_CHECK_EQ(kp_encode_chapter_cached(ch_dir, cache_dir, &ca, NULL, 1, 1, &b_a), 0);
        KP_CHECK(b_a.count >= 1);

        /* Mutate nested image size & content -> recursive dir cache MUST invalidate (NOT serve stale blob!) */
        kp_canvas_t p2 = kp_canvas_new(320, 440, 255);
        kp_canvas_fill_rect(&p2, 20, 20, 300, 420, 30);
        f = fopen(img_p, "wb");
        KP_CHECK(f != NULL);
        fprintf(f, "P5\n%d %d\n255\n", p2.w, p2.h);
        fwrite(p2.px, 1u, (size_t)p2.w * (size_t)p2.h, f);
        fclose(f);
        kp_canvas_free(&p2);

        KP_CHECK_EQ(kp_encode_chapter_cached(ch_dir, cache_dir, &ca, NULL, 1, 1, &b_b), 0);
        KP_CHECK(b_b.count >= 1);
        KP_CHECK(b_a.data_len != b_b.data_len || memcmp(b_a.data, b_b.data, (size_t)b_a.data_len) != 0);
        kp_blob_list_free(&b_a);
        kp_blob_list_free(&b_b);
    }

    char rm_cmd[600];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", tmp_dir);
    if (system(rm_cmd) != 0) {}
}

static void test_codec_chapter_cache_and_xtc_roundtrip(void) {
    KP_CHECK(kp_natural_compare("page_2.png", "page_10.png") < 0);
    KP_CHECK(kp_natural_compare("ch01_p02.jpg", "ch01_p10.jpg") < 0);
    KP_CHECK(kp_natural_compare("p01.png", "p01.png") == 0);

    char tmp_dir[] = "/tmp/kp_ch_test_XXXXXX";
    KP_CHECK(mkdtemp(tmp_dir) != NULL);
    char ch_dir[512], cache_dir[512], xtc_path[512];
    snprintf(ch_dir, sizeof(ch_dir), "%s/ch1", tmp_dir);
    snprintf(cache_dir, sizeof(cache_dir), "%s/cache", tmp_dir);
    snprintf(xtc_path, sizeof(xtc_path), "%s/vol01.xtc", tmp_dir);
    KP_CHECK_EQ(mkdir(ch_dir, 0755), 0);
    KP_CHECK_EQ(mkdir(cache_dir, 0755), 0);

    /* Write 4 synthetic PGM pages */
    kp_canvas_t p = kp_canvas_new(600, 880, 255);
    kp_canvas_draw_panel(&p, 30, 30, 570, 420, 4, 180, 12);
    kp_canvas_draw_panel(&p, 30, 460, 570, 850, 4, 170, 12);
    for (int k = 1; k <= 4; k++) {
        char fp[600];
        snprintf(fp, sizeof(fp), "%s/p%d.pgm", ch_dir, k);
        FILE *f = fopen(fp, "wb");
        KP_CHECK(f != NULL);
        fprintf(f, "P5\n%d %d\n255\n", p.w, p.h);
        fwrite(p.px, 1u, (size_t)p.w * (size_t)p.h, f);
        fclose(f);
    }
    kp_canvas_free(&p);

    kp_config_t cfg;
    kp_config_default(&cfg);
    cfg.dither_mode = 4;
    cfg.progress_bar = 1;
    cfg.page_numbers = 1;

    /* Encode with workers=1 (populates cache) and workers=4 (fresh cache) -> byte-identical! */
    kp_blob_list_t b1 = {0}, b4 = {0}, bc = {0};
    KP_CHECK_EQ(kp_encode_chapter_cached(ch_dir, cache_dir, &cfg, NULL, 1, 1, &b1), 0);
    KP_CHECK_EQ(kp_encode_chapter_cached(ch_dir, NULL, &cfg, NULL, 4, 1, &b4), 0);
    KP_CHECK_EQ(kp_encode_chapter_cached(ch_dir, cache_dir, &cfg, NULL, 1, 1, &bc), 0); /* cache hit */
    KP_CHECK(b1.count >= 4);
    KP_CHECK_EQ(b1.count, b4.count);
    KP_CHECK_EQ(b1.data_len, b4.data_len);
    KP_CHECK(memcmp(b1.data, b4.data, (size_t)b1.data_len) == 0);
    KP_CHECK_EQ(b1.count, bc.count);
    KP_CHECK_EQ(b1.data_len, bc.data_len);
    KP_CHECK(memcmp(b1.data, bc.data, (size_t)b1.data_len) == 0);

    /* Write XTC volume and inspect round-trip */
    const uint8_t **ptrs = (const uint8_t **)malloc((size_t)b1.count * sizeof(const uint8_t *));
    for (int i = 0; i < b1.count; i++) ptrs[i] = b1.data + b1.offsets[i];
    const char *cnames[1] = { "Chapter 1" };
    int ccounts[1] = { b1.count };
    int tot_p = 0; int64_t tot_b = 0;
    KP_CHECK_EQ(kp_xtc_build_file(xtc_path, "Test Vol", "Author", "komapress", "en",
                                  cnames, ccounts, 1, ptrs, b1.sizes, b1.rots, b1.count,
                                  &cfg, &tot_p, &tot_b), 0);
    KP_CHECK_EQ(tot_p, b1.count);
    KP_CHECK(tot_b > 1000);
    free(ptrs);
    /* Verify atomic_write_file leaves world-readable 0644 permissions (not mkstemp 0600!) */
    struct stat xst;
    KP_CHECK_EQ(stat(xtc_path, &xst), 0);
    KP_CHECK((xst.st_mode & 0444) == 0444);

    kp_xtc_info_t info;
    kp_xtc_chapter_t *chaps = NULL;
    int n_chaps = 0;
    KP_CHECK_EQ(kp_xtc_inspect_file(xtc_path, &info, &chaps, &n_chaps), 0);
    KP_CHECK_EQ(info.page_count, b1.count);
    KP_CHECK_EQ(info.bit_depth, 1);
    KP_CHECK_EQ(n_chaps, 1);
    KP_CHECK(strcmp(chaps[0].name, "Chapter 1") == 0);
    KP_CHECK_EQ(chaps[0].start_page, 0);
    KP_CHECK_EQ(chaps[0].end_page, b1.count - 1);
    free(chaps);

    kp_blob_list_free(&b1); kp_blob_list_free(&b4); kp_blob_list_free(&bc);
    char rm_cmd[600];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", tmp_dir);
    if (system(rm_cmd) != 0) {}
}

static int mock_nan_rtmdet_infer(
    const float *tensor_nchw, void *user_ctx, kp_rtmdet_raw_t *out_raw
) {
    (void)tensor_nchw; (void)user_ctx;
    memset(out_raw, 0, sizeof(*out_raw));
    out_raw->n_dets = 3;
    out_raw->mask_dim = 120;
    out_raw->mask_stride = 8;
    out_raw->dets = (float *)calloc(15u, sizeof(float));
    out_raw->labels = (int64_t *)calloc(3u, sizeof(int64_t));
    out_raw->masks = (float *)calloc(3u * 120u * 120u, sizeof(float));
    if (!out_raw->dets || !out_raw->labels || !out_raw->masks) return -1;
    volatile float z = 0.0f;
    float nan_v = z / z;
    float inf_v = 1.0f / z;
    /* Det 0: NaN score; Det 1: +Inf x1; Det 2: inverted/degenerate box */
    out_raw->labels[0] = 1; out_raw->dets[0] = 10.0f; out_raw->dets[1] = 10.0f; out_raw->dets[2] = 200.0f; out_raw->dets[3] = 200.0f; out_raw->dets[4] = nan_v;
    out_raw->labels[1] = 1; out_raw->dets[5] = 10.0f; out_raw->dets[6] = 10.0f; out_raw->dets[7] = inf_v;  out_raw->dets[8] = 200.0f; out_raw->dets[9] = 0.99f;
    out_raw->labels[2] = 1; out_raw->dets[10] = 50.0f; out_raw->dets[11] = 50.0f; out_raw->dets[12] = 50.0f; out_raw->dets[13] = 200.0f; out_raw->dets[14] = 0.99f;
    return 0;
}

static int mock_malformed_rtmdet_infer(
    const float *tensor_nchw, void *user_ctx, kp_rtmdet_raw_t *out_raw
) {
    (void)tensor_nchw;
    int mode = *(const int *)user_ctx;
    memset(out_raw, 0, sizeof(*out_raw));
    if (mode == 0) {
        /* NULL dets/labels with positive n_dets -> MUST fail closed without NULL deref! */
        out_raw->n_dets = 1;
        out_raw->dets = NULL;
        out_raw->labels = NULL;
        return 0;
    }
    /* mode == 1: 64-bit invalid label 0x100000001LL (would truncate to 1!) + extreme score 1e20f (llround UB guard!) */
    out_raw->n_dets = 2;
    out_raw->mask_dim = 120;
    out_raw->mask_stride = 8;
    out_raw->dets = (float *)calloc(10u, sizeof(float));
    out_raw->labels = (int64_t *)calloc(2u, sizeof(int64_t));
    out_raw->masks = (float *)calloc(2u * 120u * 120u, sizeof(float));
    if (!out_raw->dets || !out_raw->labels || !out_raw->masks) return -1;
    out_raw->labels[0] = (int64_t)0x100000001LL; /* invalid label -> MUST be ignored, not truncated to 1! */
    out_raw->dets[0] = 10.0f; out_raw->dets[1] = 10.0f; out_raw->dets[2] = 950.0f; out_raw->dets[3] = 950.0f; out_raw->dets[4] = 0.99f;
    out_raw->labels[1] = 1; /* valid panel with extreme float score 1e20f -> clamped safely before llround! */
    out_raw->dets[5] = 40.0f; out_raw->dets[6] = 40.0f; out_raw->dets[7] = 900.0f; out_raw->dets[8] = 450.0f; out_raw->dets[9] = 1e20f;
    for (int i = 0; i < 120 * 120; i++) out_raw->masks[120 * 120 + i] = 4.0f;
    return 0;
}

static int mock_spread_audit_det(
    const uint8_t *gray, int w, int h, int rtl, int target_w, int target_h,
    int diagonal_panels, int split_wide_panels, void *user_ctx,
    kp_region_list_t *out_regions, int *out_bg
) {
    int *calls = (int *)user_ctx;
    if (calls) (*calls)++;
    (void)target_w; (void)target_h; (void)diagonal_panels; (void)split_wide_panels;
    int bg = infer_canvas_bg_u8(gray, w, h);
    if (out_bg) *out_bg = bg;
    return kp_split_clean_gutters_u8(gray, w, h, bg, rtl, out_regions);
}

static void write_zip_entry(
    FILE *f, const char *name, const uint8_t *comp_data, uint32_t comp_len,
    uint32_t uncomp_len, uint16_t method, uint32_t crc, uint32_t *out_off
) {
    long pos = ftell(f);
    *out_off = (uint32_t)pos;
    uint16_t nlen = (uint16_t)strlen(name);
    uint8_t lfh[30];
    memset(lfh, 0, sizeof(lfh));
    wr_le32(lfh + 0, 0x04034b50u);
    wr_le16(lfh + 4, 20u);
    wr_le16(lfh + 8, method);
    wr_le32(lfh + 14, crc);
    wr_le32(lfh + 18, comp_len);
    wr_le32(lfh + 22, uncomp_len);
    wr_le16(lfh + 26, nlen);
    fwrite(lfh, 1u, 30u, f);
    fwrite(name, 1u, nlen, f);
    if (comp_len > 0u) fwrite(comp_data, 1u, comp_len, f);
}

static void write_zip_stored_entry(
    FILE *f, const char *name, const uint8_t *data, uint32_t len, uint32_t *out_off
) {
    uint32_t crc = (uint32_t)crc32(0UL, data, len);
    write_zip_entry(f, name, data, len, len, 0u, crc, out_off);
}

static void test_systems_hardening_resampler_epub_audit_and_bounds(void) {
    /* 1) Production WASM32 page growth ceiling (65535 pages) & ZIP64 bounds helper */
    uint32_t exact_p = 0u;
    KP_CHECK_EQ(kp_wasm_grow_pages_calc(65519u, 65536u, &exact_p), 16);
    KP_CHECK_EQ(kp_wasm_grow_pages_calc(65520u, 65536u, &exact_p), 1);
    KP_CHECK_EQ(exact_p, 1u);
    KP_CHECK_EQ(kp_wasm_grow_pages_calc(65535u, 65536u, &exact_p), 0);
    KP_CHECK_EQ(kp_wasm_grow_pages_calc(65536u, 65536u, &exact_p), 0);
    uint64_t doff = 0u;
    KP_CHECK_EQ(kp_zip64_entry_bounds_ok(100ULL, UINT64_MAX - 10ULL, 0u, 0u, 10ULL, &doff), 0);
    KP_CHECK_EQ(kp_zip64_entry_bounds_ok(100ULL, 0ULL, 10u, 10u, 50ULL, &doff), 1);
    KP_CHECK_EQ(doff, 50ULL);

    /* 2) Extreme downscale resampling (20000->1 and 10000->3) MUST stay non-inverted & exact-D1! */
    {
        uint8_t *row_d = (uint8_t *)malloc(20000u);
        uint8_t *row_l = (uint8_t *)malloc(20000u);
        KP_CHECK(row_d && row_l);
        for (int x = 0; x < 20000; x++) {
            row_d[x] = (uint8_t)(x < 10000 ? 10 : 250);
            row_l[x] = (uint8_t)(x < 10000 ? 250 : 10);
        }
        uint8_t out1_a = 0, out1_b = 0;
        KP_CHECK_EQ(resize_u8_separable(row_d, 20000, 20000, 1, &out1_a, 1, 1, 1, 1), 0);
        KP_CHECK_EQ(resize_u8_separable(row_l, 20000, 20000, 1, &out1_b, 1, 1, 1, 1), 0);
        KP_CHECK(out1_a >= 115u && out1_a <= 145u);
        KP_CHECK_EQ(out1_a, out1_b);
        uint8_t out3_a[3] = {0}, out3_b[3] = {0};
        KP_CHECK_EQ(resize_u8_separable(row_d, 10000, 10000, 1, out3_a, 3, 3, 1, 1), 0);
        KP_CHECK_EQ(resize_u8_separable(row_d + 10000, 10000, 10000, 1, out3_b, 3, 3, 1, 1), 0);
        KP_CHECK(out3_a[0] <= 15u && out3_a[1] <= 15u && out3_a[2] <= 15u);
        KP_CHECK(out3_b[0] >= 245u && out3_b[1] >= 245u && out3_b[2] >= 245u);
        free(row_d); free(row_l);
    }

    /* 3) Non-finite RTMDet coordinates & scores rejected cleanly without crash */
    {
        kp_rtmdet_t *det = kp_rtmdet_create_mock(mock_nan_rtmdet_infer, NULL, 0);
        KP_CHECK(det != NULL);
        kp_canvas_t p = kp_canvas_new(400, 600, 255);
        kp_canvas_draw_panel(&p, 24, 24, 376, 280, 4, 175, 12);
        kp_canvas_draw_panel(&p, 24, 320, 376, 576, 4, 175, 12);
        kp_region_list_t rl = {0};
        int bg = 255;
        KP_CHECK_EQ(kp_rtmdet_detect_u8(det, p.px, p.w, p.h, 1, 480, 800, 1, 1, &rl, &bg), 0);
        KP_CHECK_EQ(rl.count, 2); /* cleanly rescued by symbolic C11 after rejecting NaN/+Inf dets! */
        kp_region_list_free(&rl);
        kp_canvas_free(&p);
        kp_rtmdet_destroy(det);
    }

    /* 4) kp_audit_page_with_detector_u8 audits ALL spread halves via detector callback */
    {
        kp_canvas_t sp = kp_canvas_new(1600, 1200, 255);
        for (int h_i = 0; h_i < 2; h_i++) {
            int ox = h_i * 800;
            kp_canvas_draw_panel(&sp, ox + 40, 40, ox + 380, 570, 4, 165, 12);
            kp_canvas_draw_panel(&sp, ox + 420, 40, ox + 760, 570, 4, 165, 12);
            kp_canvas_draw_panel(&sp, ox + 40, 620, ox + 380, 1160, 4, 165, 12);
            kp_canvas_draw_panel(&sp, ox + 420, 620, ox + 760, 1160, 4, 165, 12);
        }
        kp_config_t cfg;
        kp_config_default(&cfg);
        kp_page_audit_t reps[4];
        int det_calls = 0;
        int n_rep = kp_audit_page_with_detector_u8(
            sp.px, sp.w, sp.h, &cfg, 0, 0, mock_spread_audit_det, &det_calls, reps, 4
        );
        KP_CHECK_EQ(n_rep, 2);
        KP_CHECK_EQ(det_calls, 2);
        KP_CHECK_EQ(reps[0].n_boxes, 4);
        KP_CHECK_EQ(reps[1].n_boxes, 4);
        KP_CHECK(reps[0].defect_score == 0.0 && reps[1].defect_score == 0.0);
        kp_canvas_free(&sp);
    }

    /* 5) kp_xtc_build_file honors status_bar_reserve_bottom when stamping progress bar */
    char tmp_dir[] = "/tmp/kp_sys_test_XXXXXX";
    KP_CHECK(mkdtemp(tmp_dir) != NULL);
    {
        kp_config_t c0, c40;
        kp_config_default(&c0);
        c0.width = 200; c0.height = 300; c0.bit_depth = 1;
        c0.progress_bar = 1; c0.progress_bar_height = 6; c0.progress_bar_skip_cover = 0;
        c40 = c0;
        c40.status_bar_reserve_bottom = 40;
        size_t bsz = 22u + ((size_t)c0.width + 7u) / 8u * (size_t)c0.height;
        uint8_t *cv = (uint8_t *)malloc((size_t)c0.width * (size_t)c0.height);
        uint8_t *b0 = (uint8_t *)malloc(bsz);
        KP_CHECK(cv && b0);
        memset(cv, 255u, (size_t)c0.width * (size_t)c0.height);
        int blen = kp_render_canvas_to_page_u8(cv, c0.width, c0.height, c0.width, c0.height,
                                               1, 0, 1.0, 1.0f, 0.5f, NULL, 1, b0, (int)bsz);
        KP_CHECK(blen > 22);
        const uint8_t *ptrs[2] = { b0, b0 };
        int szs[2] = { blen, blen };
        int rots[2] = { 0, 0 };
        const char *cns[1] = { "Ch1" };
        int ccs[1] = { 2 };
        char p0[512], p40[512];
        snprintf(p0, sizeof(p0), "%s/sb0.xtc", tmp_dir);
        snprintf(p40, sizeof(p40), "%s/sb40.xtc", tmp_dir);
        KP_CHECK_EQ(kp_xtc_build_file(p0, "T", "", "", "en", cns, ccs, 1, ptrs, szs, rots, 2, &c0, NULL, NULL), 0);
        KP_CHECK_EQ(kp_xtc_build_file(p40, "T", "", "", "en", cns, ccs, 1, ptrs, szs, rots, 2, &c40, NULL, NULL), 0);
        /* Read both XTC files and verify status_bar_reserve_bottom=40 shifts stamped overlay pixels upward! */
        FILE *f0 = fopen(p0, "rb"), *f40 = fopen(p40, "rb");
        KP_CHECK(f0 && f40);
        fseek(f0, 0, SEEK_END); long l0 = ftell(f0); fseek(f0, 0, SEEK_SET);
        fseek(f40, 0, SEEK_END); long l40 = ftell(f40); fseek(f40, 0, SEEK_SET);
        KP_CHECK_EQ(l0, l40);
        uint8_t *d0 = (uint8_t *)malloc((size_t)l0), *d40 = (uint8_t *)malloc((size_t)l40);
        KP_CHECK(d0 && d40);
        KP_CHECK_EQ(fread(d0, 1u, (size_t)l0, f0), (size_t)l0);
        KP_CHECK_EQ(fread(d40, 1u, (size_t)l40, f40), (size_t)l40);
        fclose(f0); fclose(f40);
        KP_CHECK(memcmp(d0, d40, (size_t)l0) != 0);
        free(d0); free(d40); free(cv); free(b0);
    }

    /* 6) EPUB parser: RFC 3986 %20 percent-decoding + XML <!-- comments --> skipping + xml:id namespace boundary */
    {
        char epub_p[512];
        snprintf(epub_p, sizeof(epub_p), "%s/spine.epub", tmp_dir);
        const char *cont_xml =
            "<?xml version=\"1.0\"?><container><!-- <rootfile full-path=\"bogus.opf\"/> -->"
            "<rootfiles><rootfile full-path=\"OEBPS/content.opf\"/></rootfiles></container>";
        const char *opf_xml =
            "<package><manifest>"
            "<!-- <item id=\"p1\" href=\"images/page%20B.pgm\"/> -->"
            "<item xml:id=\"wrong\" title=\"id='fake'\" alt=\"a > b\" id=\"p1\" href=\"images/page%20B.pgm\"/>"
            "<item xml:id=\"wrong2\" alt=\"fake href='bad.pgm' > c\" id=\"p2\" href=\"images/page%20A.pgm\"/>"
            "</manifest><spine>"
            "<!-- <itemref idref=\"p2\"/> -->"
            "<itemref idref=\"p1\"/><itemref idref=\"p2\"/>"
            "</spine></package>";
        /* Two distinct PGM images: page B (mostly dark, spine 1st) vs page A (mostly white, spine 2nd) */
        uint8_t img_b[200 * 260 + 32], img_a[200 * 260 + 32];
        int hb = snprintf((char *)img_b, 32, "P5\n200 260\n255\n");
        memset(img_b + hb, 20u, 200u * 260u);
        memset(img_b + hb + 20u * 200u, 230u, 60u * 200u);
        int ha = snprintf((char *)img_a, 32, "P5\n200 260\n255\n");
        memset(img_a + ha, 240u, 200u * 260u);
        memset(img_a + ha + 40u * 200u, 30u, 80u * 200u);

        const char *names[4] = {
            "META-INF/container.xml", "OEBPS/content.opf", "OEBPS/images/page A.pgm", "OEBPS/images/page B.pgm"
        };
        const uint8_t *datas[4] = {
            (const uint8_t *)cont_xml, (const uint8_t *)opf_xml, img_a, img_b
        };
        uint32_t lens[4] = {
            (uint32_t)strlen(cont_xml), (uint32_t)strlen(opf_xml),
            (uint32_t)(ha + 200 * 260), (uint32_t)(hb + 200 * 260)
        };
        uint32_t offs[4] = {0};
        FILE *zf = fopen(epub_p, "wb");
        KP_CHECK(zf != NULL);
        for (int i = 0; i < 4; i++) write_zip_stored_entry(zf, names[i], datas[i], lens[i], &offs[i]);
        uint32_t cd_start = (uint32_t)ftell(zf);
        for (int i = 0; i < 4; i++) {
            uint16_t nlen = (uint16_t)strlen(names[i]);
            uint32_t crc = (uint32_t)crc32(0UL, datas[i], lens[i]);
            uint8_t cdh[46];
            memset(cdh, 0, sizeof(cdh));
            wr_le32(cdh + 0, 0x02014b50u);
            wr_le16(cdh + 4, 20u); wr_le16(cdh + 6, 20u);
            wr_le32(cdh + 16, crc);
            wr_le32(cdh + 20, lens[i]); wr_le32(cdh + 24, lens[i]);
            wr_le16(cdh + 28, nlen);
            wr_le32(cdh + 42, offs[i]);
            fwrite(cdh, 1u, 46u, zf);
            fwrite(names[i], 1u, nlen, zf);
        }
        uint32_t cd_sz = (uint32_t)ftell(zf) - cd_start;
        uint8_t eocd[22];
        memset(eocd, 0, sizeof(eocd));
        wr_le32(eocd + 0, 0x06054b50u);
        wr_le16(eocd + 8, 4u); wr_le16(eocd + 10, 4u);
        wr_le32(eocd + 12, cd_sz); wr_le32(eocd + 16, cd_start);
        fwrite(eocd, 1u, 22u, zf);
        fclose(zf);

        kp_config_t cfg;
        kp_config_default(&cfg);
        cfg.layout_mode = 2; /* whole page so each EPUB image emits exactly 1 screen */
        cfg.width = 200; cfg.height = 260; cfg.bit_depth = 1;
        kp_blob_list_t bl = {0};
        KP_CHECK_EQ(kp_encode_chapter_cached(epub_p, NULL, &cfg, NULL, 1, 1, &bl), 0);
        KP_CHECK_EQ(bl.count, 2);
        /* Verify page 0 came from spine-first `page B.pgm` (dark) and page 1 from `page A.pgm` (bright)! */
        uint8_t *g0 = (uint8_t *)malloc(200u * 260u);
        uint8_t *g1 = (uint8_t *)malloc(200u * 260u);
        KP_CHECK(g0 && g1);
        decode_xtg_to_u8(bl.data + bl.offsets[0] + 22, g0, 200, 260);
        decode_xtg_to_u8(bl.data + bl.offsets[1] + 22, g1, 200, 260);
        int64_t sum0 = 0, sum1 = 0;
        for (int i = 0; i < 200 * 260; i++) { sum0 += g0[i]; sum1 += g1[i]; }
        KP_CHECK(sum0 < sum1); /* dark `page B` sorted BEFORE bright `page A` despite alphabetical order! */
        free(g0); free(g1);
        kp_blob_list_free(&bl);
    }

    /* 7) RTMDet NULL dets/labels, 64-bit label bounds, extreme float score clamp, & XTC chapter-sum overflow guard */
    {
        kp_canvas_t p = kp_canvas_new(400, 600, 255);
        kp_canvas_draw_panel(&p, 24, 24, 376, 280, 4, 175, 12);
        kp_canvas_draw_panel(&p, 24, 320, 376, 576, 4, 175, 12);
        for (int mode = 0; mode <= 1; mode++) {
            int mval = mode;
            kp_rtmdet_t *det = kp_rtmdet_create_mock(mock_malformed_rtmdet_infer, &mval, 0);
            KP_CHECK(det != NULL);
            kp_region_list_t rl = {0};
            int bg = 255;
            int rc = kp_rtmdet_detect_u8(det, p.px, p.w, p.h, 1, 480, 800, 1, 1, &rl, &bg);
            if (mode == 0) {
                KP_CHECK_EQ(rc, -1); /* NULL dets/labels fails closed cleanly without deref */
            } else {
                KP_CHECK_EQ(rc, 0);
                KP_CHECK_EQ(rl.count, 2); /* 0x100000001LL ignored & 1e20f score safely clamped */
            }
            kp_region_list_free(&rl);
            kp_rtmdet_destroy(det);
        }
        kp_canvas_free(&p);

        kp_config_t cfg;
        kp_config_default(&cfg);
        cfg.width = 64; cfg.height = 64; cfg.bit_depth = 1;
        uint8_t dummy[22 + 8 * 64];
        memset(dummy, 0, sizeof(dummy));
        const uint8_t *ptrs[2] = { dummy, dummy };
        int szs[2] = { (int)sizeof(dummy), (int)sizeof(dummy) };
        int rots[2] = { 0, 0 };
        const char *cns2[2] = { "C1", "C2" };
        int ovf_cnts[2] = { INT_MAX, 2 };
        int neg_cnts[2] = { 2, 0 };
        char xbad[512];
        snprintf(xbad, sizeof(xbad), "%s/bad_ch.xtc", tmp_dir);
        KP_CHECK_EQ(kp_xtc_build_file(xbad, "T", "", "", "en", cns2, ovf_cnts, 2, ptrs, szs, rots, 2, &cfg, NULL, NULL), -1);
        KP_CHECK_EQ(kp_xtc_build_file(xbad, "T", "", "", "en", cns2, neg_cnts, 2, ptrs, szs, rots, 2, &cfg, NULL, NULL), -1);
    }

    /* 8) CLI multi-input chapter encoding + all documented flags (--spread-mode, --keep-cover-upright,
     *    --no-descreen, --no-flat-field, --no-contrast-color, --typography-pack, --xth-levels) */
    if (access("./build/komapress", X_OK) == 0) {
        char d1[512], d2[512], p1[560], p2[560], out_xtch[512], cmd_cli[2048];
        snprintf(d1, sizeof(d1), "%s/ch01", tmp_dir);
        snprintf(d2, sizeof(d2), "%s/ch02", tmp_dir);
        KP_CHECK_EQ(mkdir(d1, 0755), 0);
        KP_CHECK_EQ(mkdir(d2, 0755), 0);
        snprintf(p1, sizeof(p1), "%s/001.pgm", d1);
        snprintf(p2, sizeof(p2), "%s/001.pgm", d2);
        snprintf(out_xtch, sizeof(out_xtch), "%s/multi_vol.xtch", tmp_dir);
        kp_canvas_t c_ch = kp_canvas_new(400, 600, 255);
        kp_canvas_draw_panel(&c_ch, 24, 24, 376, 576, 4, 160, 12);
        FILE *f1 = fopen(p1, "wb");
        KP_CHECK(f1 != NULL);
        fprintf(f1, "P5\n400 600\n255\n");
        fwrite(c_ch.px, 1u, 400u * 600u, f1);
        fclose(f1);
        FILE *f2 = fopen(p2, "wb");
        KP_CHECK(f2 != NULL);
        fprintf(f2, "P5\n400 600\n255\n");
        fwrite(c_ch.px, 1u, 400u * 600u, f2);
        fclose(f2);
        kp_canvas_free(&c_ch);
        snprintf(cmd_cli, sizeof(cmd_cli),
                 "./build/komapress encode '%s' '%s' -o '%s' --layout whole --bit-depth 2 "
                 "--spread-mode split --keep-cover-upright --no-descreen --no-flat-field "
                 "--no-contrast-color --typography-pack --xth-levels 0.0,0.34,0.68,1.0 >/dev/null 2>&1",
                 d1, d2, out_xtch);
        KP_CHECK_EQ(system(cmd_cli), 0);
        /* Verify valid XTCH header with 2 pages and 2 chapters */
        FILE *fx = fopen(out_xtch, "rb");
        KP_CHECK(fx != NULL);
        uint8_t hdr[56];
        KP_CHECK_EQ(fread(hdr, 1u, 56u, fx), 56u);
        fclose(fx);
        KP_CHECK(memcmp(hdr, "XTCH", 4) == 0);
        uint16_t pc = (uint16_t)((uint16_t)hdr[6] | ((uint16_t)hdr[7] << 8));
        KP_CHECK_EQ((int)pc, 2);
        KP_CHECK_EQ((int)hdr[11], 1); /* hasChapters == 1 */

        /* Verify --spread-mode auto_rotate splits clean-gutter 2-page spreads into 2 upright pages,
         * whereas --spread-mode rotate keeps them as 1 rotated spread page! */
        char sp_dir[512], sp_pgm[560], sp_auto[512], sp_rot[512];
        snprintf(sp_dir, sizeof(sp_dir), "%s/spread_ch", tmp_dir);
        KP_CHECK_EQ(mkdir(sp_dir, 0755), 0);
        snprintf(sp_pgm, sizeof(sp_pgm), "%s/001.pgm", sp_dir);
        snprintf(sp_auto, sizeof(sp_auto), "%s/spread_auto.xtc", tmp_dir);
        snprintf(sp_rot, sizeof(sp_rot), "%s/spread_rot.xtc", tmp_dir);
        kp_canvas_t c_sp = kp_canvas_new(1200, 800, 255);
        kp_canvas_draw_panel(&c_sp, 40, 40, 560, 760, 4, 155, 12);
        kp_canvas_draw_panel(&c_sp, 640, 40, 1160, 760, 4, 155, 12);
        FILE *fsp = fopen(sp_pgm, "wb");
        KP_CHECK(fsp != NULL);
        fprintf(fsp, "P5\n1200 800\n255\n");
        fwrite(c_sp.px, 1u, 1200u * 800u, fsp);
        fclose(fsp);
        kp_canvas_free(&c_sp);

        snprintf(cmd_cli, sizeof(cmd_cli),
                 "./build/komapress encode '%s' -o '%s' --layout whole --spread-mode auto_rotate >/dev/null 2>&1",
                 sp_dir, sp_auto);
        KP_CHECK_EQ(system(cmd_cli), 0);
        FILE *fa = fopen(sp_auto, "rb");
        KP_CHECK(fa != NULL);
        KP_CHECK_EQ(fread(hdr, 1u, 56u, fa), 56u);
        fclose(fa);
        KP_CHECK_EQ((int)((uint16_t)hdr[6] | ((uint16_t)hdr[7] << 8)), 2);

        snprintf(cmd_cli, sizeof(cmd_cli),
                 "./build/komapress encode '%s' -o '%s' --layout whole --spread-mode upright >/dev/null 2>&1",
                 sp_dir, sp_rot);
        KP_CHECK_EQ(system(cmd_cli), 0);
        FILE *fr = fopen(sp_rot, "rb");
        KP_CHECK(fr != NULL);
        KP_CHECK_EQ(fread(hdr, 1u, 56u, fr), 56u);
        fclose(fr);
        KP_CHECK_EQ((int)((uint16_t)hdr[6] | ((uint16_t)hdr[7] << 8)), 1);

        /* Strict CLI argument validation on inspect and audit: reject unknown flags, missing values, extra args */
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress inspect '%s' --bogus-flag >/dev/null 2>&1", sp_rot);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress inspect '%s' extra_arg >/dev/null 2>&1", sp_rot);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress audit '%s' --bogus-flag >/dev/null 2>&1", sp_pgm);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress audit '%s' --device >/dev/null 2>&1", sp_pgm);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress audit '%s' extra_arg >/dev/null 2>&1", sp_pgm);
        KP_CHECK(system(cmd_cli) != 0);
        /* Strict CLI argument validation on version, devices, and encode numeric/ordering/missing-value guards */
        KP_CHECK(system("./build/komapress version --bogus >/dev/null 2>&1") != 0);
        KP_CHECK(system("./build/komapress devices --bogus >/dev/null 2>&1") != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o >/dev/null 2>&1", sp_pgm);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --width 4294967536 >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --width 240abc >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --bit-depth 4294967297 >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --workers -5 >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --bit-depth 1 --xth-levels 200,150,100,50 >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        /* Float32-narrowing monotonicity & full isspace() whitespace rejection on CLI options */
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --bit-depth 1 --xth-levels 100,100.00000001,200,255 >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --bit-depth 2 --xth-levels 0,1e-50,128,255 >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --bit-depth 2 --xth-levels 0,85,170,255.000001 >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --bit-depth 2 --xth-levels -1e-50,85,170,255 >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --bit-depth 2 --xth-levels ' 0,85,170,255' >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --width '\r600' >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --width '\v600' >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
        snprintf(cmd_cli, sizeof(cmd_cli), "./build/komapress encode '%s' -o '%s/bad.xtc' --width '\f600' >/dev/null 2>&1", sp_pgm, tmp_dir);
        KP_CHECK(system(cmd_cli) != 0);
    }

    char rm_cmd[600];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", tmp_dir);
    if (system(rm_cmd) != 0) {}
}

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} mem_png_vec_t;

static void mem_png_write_cb(png_structp ps, png_bytep data, png_size_t len) {
    mem_png_vec_t *v = (mem_png_vec_t *)png_get_io_ptr(ps);
    if (v->len + len > v->cap) {
        size_t nc = v->cap ? v->cap * 2u : 4096u;
        while (nc < v->len + len) nc *= 2u;
        uint8_t *nb = (uint8_t *)realloc(v->buf, nc);
        if (!nb) png_error(ps, "oom");
        v->buf = nb;
        v->cap = nc;
    }
    memcpy(v->buf + v->len, data, len);
    v->len += len;
}

static void mem_png_flush_cb(png_structp ps) { (void)ps; }

static uint8_t *encode_test_png(const uint8_t *pix, int w, int h, int color_type, size_t *out_len) {
    png_structp ps = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if (!ps) return NULL;
    png_infop pi = png_create_info_struct(ps);
    if (!pi) { png_destroy_write_struct(&ps, NULL); return NULL; }
    mem_png_vec_t vec = {NULL, 0u, 0u};
    if (setjmp(png_jmpbuf(ps))) {
        png_destroy_write_struct(&ps, &pi);
        free(vec.buf);
        return NULL;
    }
    png_set_write_fn(ps, &vec, mem_png_write_cb, mem_png_flush_cb);
    png_set_IHDR(ps, pi, (png_uint_32)w, (png_uint_32)h, 8, color_type,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(ps, pi);
    int ch = (color_type == PNG_COLOR_TYPE_RGBA) ? 4 : (color_type == PNG_COLOR_TYPE_RGB ? 3 : 1);
    for (int y = 0; y < h; y++) {
        png_write_row(ps, (png_const_bytep)(pix + (size_t)y * (size_t)w * (size_t)ch));
    }
    png_write_end(ps, NULL);
    png_destroy_write_struct(&ps, &pi);
    *out_len = vec.len;
    return vec.buf;
}

static uint8_t *raw_deflate_bytes(const uint8_t *src, size_t src_len, size_t *out_len) {
    z_stream zs;
    memset(&zs, 0, sizeof(zs));
    if (deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK) return NULL;
    size_t cap = deflateBound(&zs, (uLong)src_len) + 64u;
    uint8_t *dst = (uint8_t *)malloc(cap);
    if (!dst) { deflateEnd(&zs); return NULL; }
    zs.next_in = (Bytef *)(uintptr_t)src;
    zs.avail_in = (uInt)src_len;
    zs.next_out = (Bytef *)dst;
    zs.avail_out = (uInt)cap;
    int rc = deflate(&zs, Z_FINISH);
    *out_len = zs.total_out;
    deflateEnd(&zs);
    if (rc != Z_STREAM_END) { free(dst); return NULL; }
    return dst;
}

static void write_zip_file_multi(
    const char *path,
    const char **names,
    const uint8_t **raw_datas,
    const uint32_t *raw_lens,
    const uint16_t *methods,
    const uint32_t *crc_override,
    int count
) {
    FILE *zf = fopen(path, "wb");
    KP_CHECK(zf != NULL);
    uint32_t *offs = (uint32_t *)calloc((size_t)count, sizeof(uint32_t));
    uint32_t *clens = (uint32_t *)calloc((size_t)count, sizeof(uint32_t));
    uint32_t *crcs = (uint32_t *)calloc((size_t)count, sizeof(uint32_t));
    KP_CHECK(offs && clens && crcs);
    for (int i = 0; i < count; i++) {
        uint32_t crc = crc_override ? crc_override[i] : (uint32_t)crc32(0UL, raw_datas[i], raw_lens[i]);
        crcs[i] = crc;
        if (methods[i] == 8u) {
            size_t dlen = 0u;
            uint8_t *db = raw_deflate_bytes(raw_datas[i], raw_lens[i], &dlen);
            KP_CHECK(db != NULL);
            clens[i] = (uint32_t)dlen;
            write_zip_entry(zf, names[i], db, (uint32_t)dlen, raw_lens[i], 8u, crc, &offs[i]);
            free(db);
        } else {
            clens[i] = raw_lens[i];
            write_zip_entry(zf, names[i], raw_datas[i], raw_lens[i], raw_lens[i], 0u, crc, &offs[i]);
        }
    }
    uint32_t cd_start = (uint32_t)ftell(zf);
    for (int i = 0; i < count; i++) {
        uint16_t nlen = (uint16_t)strlen(names[i]);
        uint8_t cdh[46];
        memset(cdh, 0, sizeof(cdh));
        wr_le32(cdh + 0, 0x02014b50u);
        wr_le16(cdh + 4, 20u); wr_le16(cdh + 6, 20u);
        wr_le16(cdh + 10, methods[i]);
        wr_le32(cdh + 16, crcs[i]);
        wr_le32(cdh + 20, clens[i]);
        wr_le32(cdh + 24, raw_lens[i]);
        wr_le16(cdh + 28, nlen);
        wr_le32(cdh + 42, offs[i]);
        fwrite(cdh, 1u, 46u, zf);
        fwrite(names[i], 1u, nlen, zf);
    }
    uint32_t cd_sz = (uint32_t)ftell(zf) - cd_start;
    uint8_t eocd[22];
    memset(eocd, 0, sizeof(eocd));
    wr_le32(eocd + 0, 0x06054b50u);
    wr_le16(eocd + 8, (uint16_t)count);
    wr_le16(eocd + 10, (uint16_t)count);
    wr_le32(eocd + 12, cd_sz);
    wr_le32(eocd + 16, cd_start);
    fwrite(eocd, 1u, 22u, zf);
    fclose(zf);
    free(offs); free(clens); free(crcs);
}

static void test_codecs_zip_crc_epub_cache_and_cli_regressions(void) {
    char tmp_dir[] = "/tmp/kp_v401_rt_XXXXXX";
    KP_CHECK(mkdtemp(tmp_dir) != NULL);

    /* 1) Real libpng RGB & RGBA (transparent black -> composited on white 255!) + CRLF PNM */
    {
        uint8_t rgba[32 * 32 * 4];
        for (int y = 0; y < 32; y++) {
            for (int x = 0; x < 32; x++) {
                size_t o = ((size_t)y * 32u + (size_t)x) * 4u;
                if (x < 16) { rgba[o] = 0; rgba[o+1] = 0; rgba[o+2] = 0; rgba[o+3] = 0; }      /* fully transparent -> white */
                else { rgba[o] = 20; rgba[o+1] = 20; rgba[o+2] = 20; rgba[o+3] = 255; }       /* opaque dark -> ~20 */
            }
        }
        size_t png_len = 0u;
        uint8_t *png_bytes = encode_test_png(rgba, 32, 32, PNG_COLOR_TYPE_RGBA, &png_len);
        KP_CHECK(png_bytes != NULL && png_len > 32u);
        uint8_t *gray = NULL; int gw = 0, gh = 0;
        KP_CHECK_EQ(kp_decode_image_mem_to_gray(png_bytes, png_len, 0, &gray, &gw, &gh), 0);
        KP_CHECK_EQ(gw, 32); KP_CHECK_EQ(gh, 32);
        KP_CHECK(gray[16 * 32 + 4] >= 250u);  /* transparent -> white */
        KP_CHECK(gray[16 * 32 + 24] <= 30u);  /* opaque dark -> dark */
        kp_free_buf(gray);
        free(png_bytes);

        /* CRLF PNM header ("P5\r\n4 4\r\n255\r\n") must not lose the first pixel byte! */
        uint8_t crlf_pgm[14 + 16];
        memcpy(crlf_pgm, "P5\r\n4 4\r\n255\r\n", 14);
        for (int i = 0; i < 16; i++) crlf_pgm[14 + i] = (uint8_t)(40 + i * 10);
        KP_CHECK_EQ(kp_decode_image_mem_to_gray(crlf_pgm, sizeof(crlf_pgm), 0, &gray, &gw, &gh), 0);
        KP_CHECK_EQ(gw, 4); KP_CHECK_EQ(gh, 4);
        KP_CHECK_EQ((int)gray[0], 40);
        KP_CHECK_EQ((int)gray[15], 190);
        kp_free_buf(gray);
    }

#ifdef KP_HAVE_LIBJPEG
    /* 2) Real libjpeg RGB, Gray, Adobe CMYK (inverted), AND non-Adobe CMYK (non-inverted)! */
    {
        for (int adobe = 0; adobe <= 1; adobe++) {
            struct jpeg_compress_struct cj;
            struct jpeg_error_mgr jerr;
            unsigned char *jbuf = NULL;
            unsigned long jlen = 0;
            cj.err = jpeg_std_error(&jerr);
            jpeg_create_compress(&cj);
            jpeg_mem_dest(&cj, &jbuf, &jlen);
            cj.image_width = 32;
            cj.image_height = 32;
            cj.input_components = 4;
            cj.in_color_space = JCS_CMYK;
            jpeg_set_defaults(&cj);
            cj.write_Adobe_marker = adobe ? TRUE : FALSE;
            jpeg_set_quality(&cj, 98, TRUE);
            jpeg_start_compress(&cj, TRUE);
            uint8_t row[32 * 4];
            for (int y = 0; y < 32; y++) {
                for (int x = 0; x < 32; x++) {
                    /* Left half = pure WHITE paper; Right half = pure BLACK ink!
                     * Adobe CMYK is inverted (255=no ink/white, 0=full ink/black);
                     * Non-Adobe CMYK is direct (0=no ink/white, 255=full ink/black). */
                    uint8_t v = (x < 16) ? (adobe ? 255u : 0u) : (adobe ? 0u : 255u);
                    row[x * 4 + 0] = v; row[x * 4 + 1] = v; row[x * 4 + 2] = v; row[x * 4 + 3] = v;
                }
                JSAMPROW rp[1] = { row };
                jpeg_write_scanlines(&cj, rp, 1);
            }
            jpeg_finish_compress(&cj);
            jpeg_destroy_compress(&cj);
            uint8_t *gray = NULL; int gw = 0, gh = 0;
            KP_CHECK_EQ(kp_decode_image_mem_to_gray(jbuf, (size_t)jlen, 0, &gray, &gw, &gh), 0);
            KP_CHECK_EQ(gw, 32); KP_CHECK_EQ(gh, 32);
            KP_CHECK(gray[16 * 32 + 4] >= 220u);  /* left paper stays WHITE under both Adobe & non-Adobe CMYK! */
            KP_CHECK(gray[16 * 32 + 24] <= 35u);  /* right ink stays BLACK under both Adobe & non-Adobe CMYK! */
            kp_free_buf(gray);
            free(jbuf);
        }
    }
#endif

    /* 3) Deflate (method 8) CBZ + valid "012..013.pgm" accepted + "../evil.pgm" & "__MACOSX" ignored
     *    + corrupt ZIP CRC-32 rejected! */
    {
        uint8_t pgm[120 * 160 + 32];
        int hdr_n = snprintf((char *)pgm, 32, "P5\n120 160\n255\n");
        memset(pgm + hdr_n, 240u, 120u * 160u);
        memset(pgm + hdr_n + 20u * 120u, 20u, 40u * 120u);
        uint32_t plen = (uint32_t)(hdr_n + 120 * 160);

        char ok_cbz[512], bad_crc_cbz[512];
        snprintf(ok_cbz, sizeof(ok_cbz), "%s/deflate_ok.cbz", tmp_dir);
        snprintf(bad_crc_cbz, sizeof(bad_crc_cbz), "%s/bad_crc.cbz", tmp_dir);

        const char *ns[3] = { "012..013.pgm", "../evil.pgm", "sub/__MACOSX/._ghost.pgm" };
        const uint8_t *ds[3] = { pgm, pgm, pgm };
        uint32_t ls[3] = { plen, plen, plen };
        uint16_t ms[3] = { 8u, 0u, 0u };
        write_zip_file_multi(ok_cbz, ns, ds, ls, ms, NULL, 3);

        kp_config_t cfg;
        kp_config_default(&cfg);
        cfg.layout_mode = 2; cfg.width = 120; cfg.height = 160; cfg.bit_depth = 1;
        kp_blob_list_t bl = {0};
        KP_CHECK_EQ(kp_encode_chapter_cached(ok_cbz, NULL, &cfg, NULL, 1, 1, &bl), 0);
        KP_CHECK_EQ(bl.count, 1); /* ONLY valid deflated "012..013.pgm" decoded; traversal & __MACOSX rejected! */
        kp_blob_list_free(&bl);

        const char *ns1[1] = { "001.pgm" };
        const uint8_t *ds1[1] = { pgm };
        uint32_t ls1[1] = { plen };
        uint16_t ms1[1] = { 8u };
        uint32_t bad_crc[1] = { ((uint32_t)crc32(0UL, pgm, plen)) ^ 0x12345678u };
        write_zip_file_multi(bad_crc_cbz, ns1, ds1, ls1, ms1, bad_crc, 1);
        KP_CHECK(kp_encode_chapter_cached(bad_crc_cbz, NULL, &cfg, NULL, 1, 1, &bl) != 0);
        kp_blob_list_free(&bl);
    }

    /* 4) EPUB case-insensitive container/HTML, XML &amp; unescaping, & duplicate <itemref> DoS dedup */
    {
        char epub_p[512];
        snprintf(epub_p, sizeof(epub_p), "%s/hardened.epub", tmp_dir);
        const char *cont = "<CONTAINER><ROOTFILES><ROOTFILE FULL-PATH=\"OEBPS/content.opf\"/></ROOTFILES></CONTAINER>";
        const char *xhtml = "<html><body><IMG SRC=\"images/p1&amp;2.pgm\"/></body></html>";
        /* Build OPF with 1,500 duplicate <itemref idref="x1"/> entries -> MUST deduplicate to 1 page! */
        size_t opf_cap = 1500u * 32u + 512u;
        char *opf = (char *)malloc(opf_cap);
        KP_CHECK(opf != NULL);
        int off = snprintf(opf, opf_cap,
            "<package><manifest><item id=\"x1\" href=\"page1.xhtml\"/><item id=\"i1\" href=\"images/p1&amp;2.pgm\"/></manifest><spine>");
        for (int k = 0; k < 1500; k++) {
            off += snprintf(opf + off, opf_cap - (size_t)off, "<itemref idref=\"x1\"/>");
        }
        off += snprintf(opf + off, opf_cap - (size_t)off, "</spine></package>");

        uint8_t pgm[120 * 160 + 32];
        int hdr_n = snprintf((char *)pgm, 32, "P5\n120 160\n255\n");
        memset(pgm + hdr_n, 240u, 120u * 160u);
        memset(pgm + hdr_n + 20u * 120u, 20u, 40u * 120u);
        uint32_t plen = (uint32_t)(hdr_n + 120 * 160);

        const char *ns[4] = { "meta-inf/container.xml", "OEBPS/content.opf", "OEBPS/page1.xhtml", "OEBPS/images/p1&2.pgm" };
        const uint8_t *ds[4] = { (const uint8_t *)cont, (const uint8_t *)opf, (const uint8_t *)xhtml, pgm };
        uint32_t ls[4] = { (uint32_t)strlen(cont), (uint32_t)off, (uint32_t)strlen(xhtml), plen };
        uint16_t ms[4] = { 8u, 8u, 8u, 8u };
        write_zip_file_multi(epub_p, ns, ds, ls, ms, NULL, 4);
        free(opf);

        kp_config_t cfg;
        kp_config_default(&cfg);
        cfg.layout_mode = 2; cfg.width = 120; cfg.height = 160; cfg.bit_depth = 1;
        kp_blob_list_t bl = {0};
        KP_CHECK_EQ(kp_encode_chapter_cached(epub_p, NULL, &cfg, NULL, 1, 1, &bl), 0);
        KP_CHECK_EQ(bl.count, 1); /* Case-insensitive + &amp; resolved + 1500 duplicates deduped to 1! */
        kp_blob_list_free(&bl);
    }

    /* 5) Fail-closed on corrupt page (no silent drop, no truncated cache!) + .kp10 CRC-32 self-healing */
    {
        char ch_bad[512], ch_ok[512], cdir[512], p_good[560], p_bad[560], p_ok[560];
        snprintf(ch_bad, sizeof(ch_bad), "%s/ch_corrupt", tmp_dir);
        snprintf(ch_ok, sizeof(ch_ok), "%s/ch_clean", tmp_dir);
        snprintf(cdir, sizeof(cdir), "%s/kp10_cache/nested", tmp_dir);
        KP_CHECK_EQ(mkdir(ch_bad, 0755), 0);
        KP_CHECK_EQ(mkdir(ch_ok, 0755), 0);
        snprintf(p_good, sizeof(p_good), "%s/01.pgm", ch_bad);
        snprintf(p_bad, sizeof(p_bad), "%s/02.png", ch_bad);
        snprintf(p_ok, sizeof(p_ok), "%s/01.pgm", ch_ok);

        kp_canvas_t cv = kp_canvas_new(200, 260, 255);
        kp_canvas_draw_panel(&cv, 16, 16, 184, 244, 4, 160, 12);
        FILE *f = fopen(p_good, "wb"); KP_CHECK(f != NULL);
        fprintf(f, "P5\n200 260\n255\n"); fwrite(cv.px, 1u, 200u * 260u, f); fclose(f);
        f = fopen(p_ok, "wb"); KP_CHECK(f != NULL);
        fprintf(f, "P5\n200 260\n255\n"); fwrite(cv.px, 1u, 200u * 260u, f); fclose(f);
        f = fopen(p_bad, "wb"); KP_CHECK(f != NULL);
        fwrite("NOT_A_VALID_PNG_DATA", 1u, 20u, f); fclose(f);
        kp_canvas_free(&cv);

        kp_config_t cfg;
        kp_config_default(&cfg);
        cfg.layout_mode = 2; cfg.width = 200; cfg.height = 260; cfg.bit_depth = 1;
        kp_blob_list_t bl = {0};
        /* Corrupt page 02.png MUST fail closed (-1) and NOT write a cache file */
        KP_CHECK(kp_encode_chapter_cached(ch_bad, cdir, &cfg, NULL, 2, 1, &bl) != 0);
        kp_blob_list_free(&bl);

        /* Clean chapter succeeds & creates nested cache directory recursively (.kp10) */
        kp_blob_list_t b_ref = {0}, b_heal = {0};
        KP_CHECK_EQ(kp_encode_chapter_cached(ch_ok, cdir, &cfg, NULL, 1, 1, &b_ref), 0);
        KP_CHECK_EQ(b_ref.count, 1);

        /* Locate .kp10 cache file, flip 1 payload byte, verify CRC-32 detects & self-heals! */
        DIR *dp = opendir(cdir);
        KP_CHECK(dp != NULL);
        char cache_file[1024] = {0};
        int kp10_cnt = 0;
        struct dirent *de;
        while ((de = readdir(dp)) != NULL) {
            size_t nl = strlen(de->d_name);
            if (nl > 5u && strcmp(de->d_name + nl - 5u, ".kp10") == 0) {
                snprintf(cache_file, sizeof(cache_file), "%s/%s", cdir, de->d_name);
                kp10_cnt++;
            }
        }
        closedir(dp);
        KP_CHECK_EQ(kp10_cnt, 1); /* Only ch_ok cached; ch_bad wrote 0 cache files! */
        FILE *cf = fopen(cache_file, "r+b");
        KP_CHECK(cf != NULL);
        KP_CHECK_EQ(fseek(cf, 32L, SEEK_SET), 0);
        int b0 = fgetc(cf);
        KP_CHECK(b0 != EOF);
        KP_CHECK_EQ(fseek(cf, 32L, SEEK_SET), 0);
        fputc(b0 ^ 0xFF, cf);
        fclose(cf);

        KP_CHECK_EQ(kp_encode_chapter_cached(ch_ok, cdir, &cfg, NULL, 1, 1, &b_heal), 0);
        KP_CHECK_EQ(b_heal.count, b_ref.count);
        KP_CHECK_EQ(b_heal.data_len, b_ref.data_len);
        KP_CHECK(memcmp(b_heal.data, b_ref.data, (size_t)b_ref.data_len) == 0);
        kp_blob_list_free(&b_ref);
        kp_blob_list_free(&b_heal);
    }

    /* 6) CLI --help, -- sentinel, --device-ml validation, explicit --model failure, trailing slash chapter title */
    if (access("./build/komapress", X_OK) == 0) {
        char cmd[2048], ch_slash[512], p_slash[560], out_slash[512];
        KP_CHECK_EQ(system("./build/komapress --help >/dev/null 2>&1"), 0);
        KP_CHECK_EQ(system("./build/komapress -h >/dev/null 2>&1"), 0);

        snprintf(ch_slash, sizeof(ch_slash), "%s/my_chapter", tmp_dir);
        KP_CHECK_EQ(mkdir(ch_slash, 0755), 0);
        snprintf(p_slash, sizeof(p_slash), "%s/001.pgm", ch_slash);
        snprintf(out_slash, sizeof(out_slash), "%s/slash.xtc", tmp_dir);
        kp_canvas_t cv = kp_canvas_new(200, 260, 255);
        kp_canvas_draw_panel(&cv, 16, 16, 184, 244, 4, 160, 12);
        FILE *f = fopen(p_slash, "wb"); KP_CHECK(f != NULL);
        fprintf(f, "P5\n200 260\n255\n"); fwrite(cv.px, 1u, 200u * 260u, f); fclose(f);
        kp_canvas_free(&cv);

        snprintf(cmd, sizeof(cmd), "./build/komapress encode --layout whole -o '%s' -- '%s/' '%s/' >/dev/null 2>&1",
                 out_slash, ch_slash, ch_slash);
        KP_CHECK_EQ(system(cmd), 0);
        kp_xtc_info_t info;
        kp_xtc_chapter_t *chaps = NULL;
        int nc = 0;
        KP_CHECK_EQ(kp_xtc_inspect_file(out_slash, &info, &chaps, &nc), 0);
        KP_CHECK_EQ(nc, 2);
        KP_CHECK(strcmp(chaps[0].name, "my_chapter") == 0);
        KP_CHECK(strcmp(chaps[1].name, "my_chapter") == 0);
        free(chaps);

        snprintf(cmd, sizeof(cmd), "./build/komapress encode '%s' -o '%s/fail.xtc' --device-ml BOGUS >/dev/null 2>&1", ch_slash, tmp_dir);
        KP_CHECK(system(cmd) != 0);
        snprintf(cmd, sizeof(cmd), "./build/komapress encode '%s' -o '%s/fail.xtc' --model '%s/missing.onnx' >/dev/null 2>&1", ch_slash, tmp_dir, tmp_dir);
        KP_CHECK(system(cmd) != 0);
    }

    /* 7) Thread-safe atomic_write_file must NEVER clobber process umask or emit world-writable files */
    {
        mode_t prev_um = umask(0022);
        char out_a[512], out_b[512];
        snprintf(out_a, sizeof(out_a), "%s/perm_a.xtc", tmp_dir);
        snprintf(out_b, sizeof(out_b), "%s/perm_b.xtc", tmp_dir);
        uint8_t dummy_page[22 + 8];
        memset(dummy_page, 0, sizeof(dummy_page));
        dummy_page[0] = 'X'; dummy_page[1] = 'T'; dummy_page[2] = 'G';
        dummy_page[4] = 8; dummy_page[6] = 8; dummy_page[10] = 8;
        const uint8_t *ptrs[1] = { dummy_page };
        int szs[1] = { (int)sizeof(dummy_page) }, rots[1] = { 0 }, cnts[1] = { 1 };
        const char *cns[1] = { "Ch1" };
        kp_config_t wcfg;
        kp_config_default(&wcfg);
        wcfg.width = 8; wcfg.height = 8;
        int tp = 0; int64_t tb = 0;
        KP_CHECK_EQ(kp_xtc_build_file(out_a, "T", "A", "P", "en", cns, cnts, 1, ptrs, szs, rots, 1, &wcfg, &tp, &tb), 0);
        KP_CHECK_EQ(kp_xtc_build_file(out_b, "T", "A", "P", "en", cns, cnts, 1, ptrs, szs, rots, 1, &wcfg, &tp, &tb), 0);
        mode_t cur_um = umask(prev_um);
        KP_CHECK_EQ((int)cur_um, 0022);
        struct stat st_a, st_b;
        KP_CHECK_EQ(stat(out_a, &st_a), 0);
        KP_CHECK_EQ(stat(out_b, &st_b), 0);
        KP_CHECK_EQ((int)(st_a.st_mode & 0022), 0);
        KP_CHECK_EQ((int)(st_b.st_mode & 0022), 0);
    }

    char rm_cmd[600];
    snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf '%s'", tmp_dir);
    if (system(rm_cmd) != 0) {}
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_sha256_nist_vectors);
    KP_RUN_TEST(test_letterbox_and_logit_upsample_d1_exact);
    KP_RUN_TEST(test_hybrid_arbitration_and_d1);
    KP_RUN_TEST(test_rtmdet_hardening_and_arbitrate_bounds);
    KP_RUN_TEST(test_codec_chapter_cache_and_xtc_roundtrip);
    KP_RUN_TEST(test_codec_security_zip64_epub_and_cache_sig);
    KP_RUN_TEST(test_systems_hardening_resampler_epub_audit_and_bounds);
    KP_RUN_TEST(test_codecs_zip_crc_epub_cache_and_cli_regressions);
    return kp_test_summary("test_hybrid_runtime");
}
