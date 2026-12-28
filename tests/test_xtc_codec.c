/* =========================================================================
 * Native C11 Unit & Regression Tests for L5 Gamma LUT, Bitplane Rotation,
 * Page Rendering & CrossPoint v2.1.0 XTC/XTCH Codec/Validator
 * (src/kp_dither.c, src/kp_xtc.c)
 * ========================================================================= */

#include "komapress.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <stdlib.h>
#include <string.h>

static void test_gamma_lut_and_xtg_rotation(void) {
    uint8_t lut1[256], lut2[256];
    KP_CHECK_EQ(kp_gamma_lut_u8(1.0, lut1), 0);
    for (int i = 0; i < 256; i++) KP_CHECK_EQ(lut1[i], i);

    KP_CHECK_EQ(kp_gamma_lut_u8(1.06, lut2), 0);
    KP_CHECK_EQ(lut2[0], 0);
    KP_CHECK_EQ(lut2[255], 255);
    for (int i = 1; i < 256; i++) KP_CHECK(lut2[i] >= lut2[i - 1]);

    /* Lossless 1-bit XTG rotation on odd dimensions (113x71): CW followed by CCW == exact identity! */
    const int sw = 113, sh = 71;
    kp_canvas_t cv = kp_canvas_new(sw, sh, 255);
    KP_CHECK(cv.px != NULL);
    for (int i = 0; i < sw * sh; i++) cv.px[i] = (uint8_t)((i * 37 + 11) & 255);

    size_t sz1 = ((size_t)sw + 7u) / 8u * (size_t)sh;
    size_t sz2 = ((size_t)sh + 7u) / 8u * (size_t)sw;
    uint8_t *b0 = (uint8_t *)malloc(sz1);
    uint8_t *bcw = (uint8_t *)malloc(sz2);
    uint8_t *bback = (uint8_t *)malloc(sz1);
    KP_CHECK(b0 && bcw && bback);

    KP_CHECK_EQ(floyd_serp_to_xtg(cv.px, b0, sw, sh, 0.94f, 128.0f), 0);
    KP_CHECK_EQ(kp_rotate_xtg_bits_90(b0, sw, sh, 1, bcw), 0);
    KP_CHECK_EQ(kp_rotate_xtg_bits_90(bcw, sh, sw, 2, bback), 0);
    KP_CHECK_EQ(memcmp(b0, bback, sz1), 0);

    free(b0); free(bcw); free(bback);
    kp_canvas_free(&cv);
}

static void test_render_canvas_and_xtc_roundtrip(void) {
    /* Render both 1-bit XTG (upright & rotated) and 2-bit XTH (with calibrated levels) */
    const int tw = 96, th = 144;
    kp_canvas_t up = kp_canvas_new(tw, th, 200);
    kp_canvas_t land = kp_canvas_new(th, tw, 180);
    KP_CHECK(up.px && land.px);
    kp_canvas_draw_panel(&up, 10, 10, 86, 134, 3, 220, 15);
    kp_canvas_draw_panel(&land, 10, 10, 134, 86, 3, 210, 15);

    int xtg_sz = 22 + ((tw + 7) / 8) * th;
    int xth_sz = 22 + tw * ((th + 7) / 8) * 2;
    uint8_t *p1_a = (uint8_t *)malloc((size_t)xtg_sz);
    uint8_t *p1_b = (uint8_t *)malloc((size_t)xtg_sz);
    uint8_t *p2_a = (uint8_t *)malloc((size_t)xth_sz);
    KP_CHECK(p1_a && p1_b && p2_a);

    KP_CHECK_EQ(kp_render_canvas_to_page_u8(up.px, tw, th, tw, th, 1, 4, 1.06, 0.94f, 128.0f, NULL, 1, p1_a, xtg_sz), xtg_sz);
    KP_CHECK_EQ(kp_render_canvas_to_page_u8(land.px, th, tw, tw, th, 1, 4, 1.06, 0.94f, 128.0f, NULL, 1, p1_b, xtg_sz), xtg_sz);
    float lv4[4] = {0.0f, 65.0f, 188.0f, 255.0f};
    KP_CHECK_EQ(kp_render_canvas_to_page_u8(land.px, th, tw, tw, th, 2, 4, 1.06, 0.94f, 128.0f, lv4, 2, p2_a, xth_sz), xth_sz);

    /* Assemble full XTC 1-bit volume with UTF-8 CJK metadata, progress bar, page numbers & cover thumbnail */
    const char *cnames[2] = {"Ch 1: \xe7\xac\xac" "1" "\xe8\xa9\xb1", "Ch 2"};
    const int cstarts[2] = {1, 2};
    const int cends[2] = {1, 2};
    const uint8_t *blobs[2] = {p1_a, p1_b};
    const int psizes[2] = {xtg_sz, xtg_sz};
    const int prots[2] = {0, 1};
    const int insets[4] = {6, 4, 8, 4};

    uint8_t *xtc_buf = NULL;
    uint64_t xtc_len = 0;
    KP_CHECK_EQ(
        kp_xtc_build_mem(
            1, tw, th, 1,
            "Test \xe6\xbc\xab\xe7\x94\xbb Title", "Author", "Pub", "ja", 1700000000u,
            cnames, cstarts, cends, 2,
            blobs, psizes, prots, 2,
            1, 4, 1, 1, insets, 6, 1,
            &xtc_buf, &xtc_len
        ),
        0
    );
    KP_CHECK(xtc_buf != NULL && xtc_len > 56 + 256);

    kp_xtc_info_t info;
    KP_CHECK_EQ(kp_xtc_validate_mem(xtc_buf, xtc_len, &info), 0);
    KP_CHECK_EQ(info.bit_depth, 1);
    KP_CHECK_EQ(info.page_count, 2);
    KP_CHECK_EQ(info.read_direction, 1);
    KP_CHECK_EQ(info.width, tw);
    KP_CHECK_EQ(info.height, th);
    KP_CHECK_EQ(info.chapter_count, 2);
    KP_CHECK_EQ(info.has_thumbnails, 1);
    KP_CHECK(info.thumb_width >= 8 && info.thumb_height >= 8);
    KP_CHECK_EQ(strcmp(info.title, "Test \xe6\xbc\xab\xe7\x94\xbb Title"), 0);

    /* Corrupt-container negative controls */
    uint8_t *bad = (uint8_t *)malloc((size_t)xtc_len);
    KP_CHECK(bad != NULL);
    memcpy(bad, xtc_buf, (size_t)xtc_len);
    bad[0] = 'Z';
    KP_CHECK(kp_xtc_validate_mem(bad, xtc_len, NULL) < 0); /* bad magic */
    memcpy(bad, xtc_buf, (size_t)xtc_len);
    bad[56] = 0xFFu;
    KP_CHECK(kp_xtc_validate_mem(bad, xtc_len, NULL) < 0); /* invalid UTF-8 title */
    memcpy(bad, xtc_buf, (size_t)xtc_len);
    KP_CHECK(kp_xtc_validate_mem(bad, 40, NULL) < 0); /* truncated header */
    KP_CHECK(kp_xtc_validate_mem(bad, xtc_len - 10, NULL) < 0); /* truncated thumbnail */

    /* Strict header flag & offset validation regressions */
    memcpy(bad, xtc_buf, (size_t)xtc_len);
    bad[8] = 2u; /* invalid readDirection (must be 0 or 1) */
    KP_CHECK(kp_xtc_validate_mem(bad, xtc_len, NULL) < 0);

    memcpy(bad, xtc_buf, (size_t)xtc_len);
    bad[11] = 2u; /* invalid hasChapters flag (must be 0 or 1) */
    KP_CHECK(kp_xtc_validate_mem(bad, xtc_len, NULL) < 0);

    memcpy(bad, xtc_buf, (size_t)xtc_len);
    memset(bad + 48, 0, 8); /* hasChapters == 1 but chapterOffset == 0 -> must reject */
    KP_CHECK(kp_xtc_validate_mem(bad, xtc_len, NULL) < 0);

    memcpy(bad, xtc_buf, (size_t)xtc_len);
    /* dataOffset = xtc_len + 16 (out of bounds!) -> must reject */
    uint64_t bad_doff = xtc_len + 16u;
    for (int k = 0; k < 8; k++) bad[32 + k] = (uint8_t)((bad_doff >> (k * 8)) & 0xFFu);
    KP_CHECK(kp_xtc_validate_mem(bad, xtc_len, NULL) < 0);

    memcpy(bad, xtc_buf, (size_t)xtc_len);
    /* Metadata claims 99 chapters (meta+246) while chapter table only holds 2 -> truncated chapter table rejected */
    bad[56 + 246] = 99u; bad[56 + 247] = 0u;
    KP_CHECK(kp_xtc_validate_mem(bad, xtc_len, NULL) < 0);

    memcpy(bad, xtc_buf, (size_t)xtc_len);
    /* Corrupt index entry 0 offset to overlap header/metadata (< 56) -> rejected */
    uint64_t idx_off = 0;
    for (int k = 0; k < 8; k++) idx_off |= ((uint64_t)bad[24 + k] << (k * 8));
    if (idx_off + 16u <= xtc_len) {
        uint64_t overlap_off = 64u; /* inside metadata [56..312) */
        for (int k = 0; k < 8; k++) bad[idx_off + (uint64_t)k] = (uint8_t)((overlap_off >> (k * 8)) & 0xFFu);
        KP_CHECK(kp_xtc_validate_mem(bad, xtc_len, NULL) < 0);
    }

    free(bad);
    kp_free_buf(xtc_buf);

    /* Assemble 2-bit XTCH volume & validate */
    const uint8_t *blobs2[1] = {p2_a};
    const int psizes2[1] = {xth_sz};
    const int prots2[1] = {2};
    uint8_t *xtch_buf = NULL;
    uint64_t xtch_len = 0;
    KP_CHECK_EQ(
        kp_xtc_build_mem(
            2, tw, th, 0, "XTCH Vol", "", "", "en", 0u,
            NULL, NULL, NULL, 0,
            blobs2, psizes2, prots2, 1,
            1, 4, 0, 1, insets, 4, 1,
            &xtch_buf, &xtch_len
        ),
        0
    );
    KP_CHECK_EQ(kp_xtc_validate_mem(xtch_buf, xtch_len, &info), 0);
    KP_CHECK_EQ(info.bit_depth, 2);
    KP_CHECK_EQ(info.page_count, 1);
    KP_CHECK_EQ(info.has_thumbnails, 1);
    kp_free_buf(xtch_buf);

    free(p1_a); free(p1_b); free(p2_a);
    kp_canvas_free(&up);
    kp_canvas_free(&land);
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_gamma_lut_and_xtg_rotation);
    KP_RUN_TEST(test_render_canvas_and_xtc_roundtrip);
    return kp_test_summary("test_xtc_codec");
}
