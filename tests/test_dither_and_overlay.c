/* =========================================================================
 * Native C11 Tests: Dithering (1-bit XTG & 2-bit XTH), 4-Tone BIBO & Idempotency,
 * Bubble-Clean Sharpening, Non-div8 Canaries & Overlay Stamping
 * ========================================================================= */

#include "komapress.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void test_dither_modes_tonal_and_bubble_clean(void) {
    /* 1) Non-div8 dimensions & exact 1-bit tonal fidelity + Atkinson distinct from Floyd */
    const int w = 113, h = 71;
    kp_canvas_t grad = kp_canvas_new(w, h, 255);
    KP_CHECK(grad.px != NULL);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            grad.px[(size_t)y * (size_t)w + (size_t)x] = (uint8_t)((x * 255) / (w - 1));
        }
    }
    uint8_t lut[256];
    KP_CHECK_EQ(kp_gamma_lut_u8(1.0, lut), 0);

    size_t xtg_sz = (((size_t)w + 7u) / 8u) * (size_t)h;
    uint8_t *b_fl = (uint8_t *)malloc(xtg_sz);
    uint8_t *b_at = (uint8_t *)malloc(xtg_sz);
    uint8_t *b_os = (uint8_t *)malloc(xtg_sz);
    uint8_t *b_hf = (uint8_t *)malloc(xtg_sz);
    uint8_t *b_ho = (uint8_t *)malloc(xtg_sz);
    uint8_t *dec = (uint8_t *)malloc((size_t)w * (size_t)h);
    KP_CHECK(b_fl && b_at && b_os && b_hf && b_ho && dec);

    KP_CHECK_EQ(floyd_lut_to_xtg(grad.px, lut, b_fl, w, h, 0.94f, 128.0f), 0);
    KP_CHECK_EQ(atkinson_lut_to_xtg(grad.px, lut, b_at, w, h, 0.94f, 128.0f), 0);
    KP_CHECK_EQ(ostromoukhov_lut_to_xtg(grad.px, lut, b_os, w, h, 0.94f, 128.0f), 0);
    KP_CHECK_EQ(hybrid_floyd_lut_to_xtg(grad.px, lut, b_hf, w, h, 0.94f, 128.0f), 0);
    KP_CHECK_EQ(hybrid_ostro_lut_to_xtg(grad.px, lut, b_ho, w, h, 0.94f, 128.0f), 0);
    KP_CHECK(memcmp(b_fl, b_at, xtg_sz) != 0);
    KP_CHECK(memcmp(b_fl, b_os, xtg_sz) != 0);

    /* Tonal fidelity check on Ostromoukhov mid-gray 128: mean stays within [115..140] */
    kp_canvas_t mid = kp_canvas_new(128, 128, 128);
    uint8_t *b_mid = (uint8_t *)malloc((128u / 8u) * 128u);
    uint8_t *d_mid = (uint8_t *)malloc(128u * 128u);
    KP_CHECK(mid.px && b_mid && d_mid);
    KP_CHECK_EQ(ostromoukhov_serp_to_xtg(mid.px, b_mid, 128, 128, 0.94f, 128.0f), 0);
    KP_CHECK_EQ(decode_xtg_to_u8(b_mid, d_mid, 128, 128), 0);
    double msum = 0.0;
    for (int i = 0; i < 128 * 128; i++) msum += (double)d_mid[i];
    double mmean = msum / (128.0 * 128.0);
    KP_CHECK(mmean >= 115.0 && mmean <= 140.0);
    free(b_mid); free(d_mid); kp_canvas_free(&mid);

    /* Bubble-clean sharpens crisp exclamation mark on pure white AND white text on pure black */
    kp_canvas_t bub = kp_canvas_new(128, 96, 255);
    kp_canvas_fill_rect(&bub, 30, 20, 33, 60, 40);  /* thin exclamation stem */
    kp_canvas_fill_rect(&bub, 30, 66, 33, 70, 40);  /* dot */
    kp_canvas_fill_rect(&bub, 64, 0, 128, 96, 5);   /* black panel half */
    kp_canvas_fill_rect(&bub, 92, 24, 95, 64, 215); /* white text on black */
    size_t bsz = (128u / 8u) * 96u;
    uint8_t *b_out = (uint8_t *)malloc(bsz);
    uint8_t *b_dec = (uint8_t *)malloc(128u * 96u);
    KP_CHECK(b_out && b_dec);
    KP_CHECK_EQ(hybrid_ostro_lut_to_xtg(bub.px, lut, b_out, 128, 96, 0.94f, 128.0f), 0);
    KP_CHECK_EQ(decode_xtg_to_u8(b_out, b_dec, 128, 96), 0);
    KP_CHECK_EQ(b_dec[40 * 128 + 31], 0);   /* dark stroke crisp black */
    KP_CHECK_EQ(b_dec[40 * 128 + 10], 255); /* white bubble clean white */
    KP_CHECK_EQ(b_dec[40 * 128 + 93], 255); /* white-on-black stroke crisp white */
    KP_CHECK_EQ(b_dec[40 * 128 + 75], 0);   /* black background clean black */

    free(b_out); free(b_dec); kp_canvas_free(&bub);
    free(b_fl); free(b_at); free(b_os); free(b_hf); free(b_ho); free(dec);
    kp_canvas_free(&grad);
}

static void test_xth_4tone_bibo_and_idempotency(void) {
    /* 1) 2-bit XTH exact 4-tone roundtrip [0, 85, 170, 255] & binary idempotency */
    const int w = 64, h = 64;
    uint8_t lut[256];
    KP_CHECK_EQ(kp_gamma_lut_u8(1.0, lut), 0);
    kp_canvas_t tones = kp_canvas_new(w, h, 255);
    const uint8_t pal[4] = {0, 85, 170, 255};
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) tones.px[(size_t)y * (size_t)w + (size_t)x] = pal[x & 3];
    }
    size_t xth_sz = (size_t)w * (((size_t)h + 7u) / 8u) * 2u;
    uint8_t *out = (uint8_t *)malloc(xth_sz);
    uint8_t *dec = (uint8_t *)malloc((size_t)w * (size_t)h);
    KP_CHECK(out && dec);
    KP_CHECK_EQ(dither_lut_to_xth(tones.px, lut, out, w, h, 0, 0.0f, NULL), 0);
    KP_CHECK_EQ(decode_xth_to_u8(out, dec, w, h), 0);
    KP_CHECK_EQ(memcmp(tones.px, dec, (size_t)w * (size_t)h), 0);

    /* 2) Pure flat tone continuity across all 5 XTH modes (zero spikes) */
    for (int mode = 0; mode <= 4; mode++) {
        kp_canvas_t flat0 = kp_canvas_new(33, 35, 0);
        kp_canvas_t flat255 = kp_canvas_new(33, 35, 255);
        size_t fsz = 33u * ((35u + 7u) / 8u) * 2u;
        uint8_t *fo = (uint8_t *)malloc(fsz);
        uint8_t *fd = (uint8_t *)malloc(33u * 35u);
        KP_CHECK(flat0.px && flat255.px && fo && fd);
        KP_CHECK_EQ(dither_lut_to_xth(flat0.px, lut, fo, 33, 35, mode, 0.94f, NULL), 0);
        KP_CHECK_EQ(decode_xth_to_u8(fo, fd, 33, 35), 0);
        for (int i = 0; i < 33 * 35; i++) KP_CHECK_EQ(fd[i], 0);
        KP_CHECK_EQ(dither_lut_to_xth(flat255.px, lut, fo, 33, 35, mode, 0.94f, NULL), 0);
        KP_CHECK_EQ(decode_xth_to_u8(fo, fd, 33, 35), 0);
        for (int i = 0; i < 33 * 35; i++) KP_CHECK_EQ(fd[i], 255);
        free(fo); free(fd); kp_canvas_free(&flat0); kp_canvas_free(&flat255);
    }

    /* 3) Calibrated levels BIBO zero windup on extreme near-black/white ramp */
    float cal[4] = {12.0f, 70.0f, 185.0f, 243.0f};
    kp_canvas_t ramp = kp_canvas_new(97, 73, 0);
    for (int y = 0; y < 73; y++) {
        for (int x = 0; x < 97; x++) ramp.px[(size_t)y * 97u + (size_t)x] = (y < 36) ? 0u : 255u;
    }
    size_t rsz = 97u * ((73u + 7u) / 8u) * 2u;
    uint8_t *ro = (uint8_t *)malloc(rsz);
    uint8_t *rd = (uint8_t *)malloc(97u * 73u);
    KP_CHECK(ro && rd);
    KP_CHECK_EQ(dither_lut_to_xth(ramp.px, lut, ro, 97, 73, 4, 0.94f, cal), 0);
    KP_CHECK_EQ(decode_xth_to_u8(ro, rd, 97, 73), 0);
    /* Top dark half must stay 0 without windup bleeding white dots! */
    int bad_top = 0, bad_bot = 0;
    for (int y = 0; y < 35; y++) for (int x = 0; x < 97; x++) if (rd[y * 97 + x] != 0) bad_top++;
    for (int y = 38; y < 73; y++) for (int x = 0; x < 97; x++) if (rd[y * 97 + x] != 255) bad_bot++;
    KP_CHECK_EQ(bad_top, 0);
    KP_CHECK_EQ(bad_bot, 0);

    free(ro); free(rd); kp_canvas_free(&ramp);
    free(out); free(dec); kp_canvas_free(&tones);
}

static void test_overlay_xtg_xth_rotations_and_bezel_insets(void) {
    /* 1) 5x7 page number chip dimensions & non-empty ink */
    int cw = 0, ch = 0;
    KP_CHECK_EQ(render_page_number_chip_u8(4, 20, NULL, &cw, &ch, 0), 0);
    KP_CHECK(cw > 10 && ch == 11);
    uint8_t *chip = (uint8_t *)malloc((size_t)cw * (size_t)ch);
    KP_CHECK(chip != NULL);
    KP_CHECK_EQ(render_page_number_chip_u8(4, 20, chip, &cw, &ch, cw * ch), 0);
    int chip_ink = 0;
    for (int i = 0; i < cw * ch; i++) if (chip[i] == 0) chip_ink++;
    KP_CHECK(chip_ink > 20);
    free(chip);

    /* 2) EEGO A4 bezel insets + 32px corner pad: zero leakage outside y=[738..750), x=[32..520) */
    const int w = 552, h = 768;
    kp_canvas_t white = kp_canvas_new(w, h, 255);
    size_t xtg_sz = (((size_t)w + 7u) / 8u) * (size_t)h;
    uint8_t *xtg = (uint8_t *)malloc(xtg_sz);
    uint8_t *dec = (uint8_t *)malloc((size_t)w * (size_t)h);
    KP_CHECK(white.px && xtg && dec);
    KP_CHECK_EQ(floyd_serp_to_xtg(white.px, xtg, w, h, 0.0f, 128.0f), 0);
    int chaps[2] = {0, 10};
    KP_CHECK_EQ(stamp_overlay_c(xtg, w, h, 1, 1, 4, 20, chaps, 2, 4, 1, 0, 1, 1, 26, 12, 18, 12, 32), 1);
    KP_CHECK_EQ(decode_xtg_to_u8(xtg, dec, w, h), 0);
    int footer_ink = 0, leaked = 0;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            if (dec[(size_t)y * (size_t)w + (size_t)x] < 128u) {
                if (y >= 738 && y < 750 && x >= 32 && x < 520) footer_ink++;
                else leaked++;
            }
        }
    }
    KP_CHECK_EQ(leaked, 0);
    KP_CHECK(footer_ink > 200);
    free(xtg); free(dec); kp_canvas_free(&white);

    /* 3) 2-bit XTH unfilled track is LightGrey (170), filled track is Black (0), non-div8 dims (113x157) */
    const int nw = 113, nh = 157;
    kp_canvas_t w2 = kp_canvas_new(nw, nh, 255);
    size_t xth_sz = (size_t)nw * (((size_t)nh + 7u) / 8u) * 2u;
    uint8_t *xth = (uint8_t *)malloc(xth_sz);
    uint8_t *d2 = (uint8_t *)malloc((size_t)nw * (size_t)nh);
    KP_CHECK(w2.px && xth && d2);
    KP_CHECK_EQ(floyd_serp_to_xth(w2.px, xth, nw, nh, 0.0f), 0);
    int ch0[1] = {0};
    KP_CHECK_EQ(stamp_overlay_c(xth, nw, nh, 2, 2, 1, 10, ch0, 1, 4, 1, 0, 1, 0, 0, 0, 0, 0, 0), 1);
    KP_CHECK_EQ(decode_xth_to_u8(xth, d2, nw, nh), 0);
    KP_CHECK_EQ(d2[(size_t)(nh - 2) * (size_t)nw + 4u], 0);
    KP_CHECK_EQ(d2[(size_t)(nh - 2) * (size_t)nw + (size_t)(nw - 6)], 170);

    /* 4) Cover skip returns 0 (no-op) and tiny bezel bounds stay untouched */
    KP_CHECK_EQ(stamp_overlay_c(xth, nw, nh, 2, 2, 0, 10, ch0, 1, 4, 1, 0, 1, 1, 0, 0, 0, 0, 0), 0);
    kp_canvas_t tiny = kp_canvas_new(28, 28, 255);
    KP_CHECK_EQ(stamp_overlay_c(tiny.px, 28, 28, 0, 1, 1, 4, ch0, 1, 4, 1, 0, 1, 1, 0, 6, 0, 7, 0), 0);
    for (int i = 0; i < 28 * 28; i++) KP_CHECK_EQ(tiny.px[i], 255);

    /* 5) Invalid page_index MUST fail (-1) even when bar_height == 0 (validation before early skip) */
    KP_CHECK_EQ(stamp_overlay_c(tiny.px, 28, 28, 0, 1, -1, 4, ch0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0), -1);
    KP_CHECK_EQ(stamp_overlay_c(tiny.px, 28, 28, 0, 1, 4, 4, ch0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0), -1);

    /* 6) Small-screen bar_height guard: bar_height=24 on 80px screen (> 80/4 = 20) skips cleanly (no panel overlap!),
     *    while negative control bar_height=10 on 80px screen stamps normally */
    kp_canvas_t sm80 = kp_canvas_new(120, 80, 255);
    KP_CHECK_EQ(stamp_overlay_c(sm80.px, 120, 80, 0, 1, 2, 10, ch0, 1, 24, 1, 0, 1, 0, 0, 0, 0, 0, 0), 0);
    for (int i = 0; i < 120 * 80; i++) KP_CHECK_EQ(sm80.px[i], 255);
    KP_CHECK_EQ(stamp_overlay_c(sm80.px, 120, 80, 0, 1, 2, 10, ch0, 1, 10, 1, 0, 1, 0, 0, 0, 0, 0, 0), 1);
    kp_canvas_free(&sm80);
    kp_canvas_free(&tiny);
    free(xth); free(d2); kp_canvas_free(&w2);
}

static void test_ostromoukhov_exact_tonal_conservation_at_full_strength(void) {
    /* Verify levels that previously had non-conserving Q16 sums (5, 6, 10, 11, 12, 26, 128, 229)
     * maintain accurate mean gray at full error-diffusion strength == 1.0f with zero runaway drift. */
    const uint8_t levels[] = { 5u, 6u, 10u, 11u, 12u, 26u, 128u, 229u, 249u };
    const int w = 256, h = 256;
    size_t xtg_sz = ((size_t)w / 8u) * (size_t)h;
    uint8_t *xtg = (uint8_t *)malloc(xtg_sz);
    uint8_t *dec = (uint8_t *)malloc((size_t)w * (size_t)h);
    KP_CHECK(xtg && dec);
    for (size_t li = 0; li < sizeof(levels) / sizeof(levels[0]); li++) {
        kp_canvas_t c = kp_canvas_new(w, h, levels[li]);
        KP_CHECK(c.px != NULL);
        KP_CHECK_EQ(ostromoukhov_serp_to_xtg(c.px, xtg, w, h, 1.0f, 128.0f), 0);
        KP_CHECK_EQ(decode_xtg_to_u8(xtg, dec, w, h), 0);
        double sum = 0.0;
        for (int i = 0; i < w * h; i++) sum += (double)dec[i];
        double mean = sum / (double)(w * h);
        KP_CHECK(fabs(mean - (double)levels[li]) <= 3.0);
        kp_canvas_free(&c);
    }
    free(xtg); free(dec);
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_dither_modes_tonal_and_bubble_clean);
    KP_RUN_TEST(test_xth_4tone_bibo_and_idempotency);
    KP_RUN_TEST(test_overlay_xtg_xth_rotations_and_bezel_insets);
    KP_RUN_TEST(test_ostromoukhov_exact_tonal_conservation_at_full_strength);
    return kp_test_summary("test_dither_and_overlay");
}
