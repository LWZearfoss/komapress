/*
 * Bounded libFuzzer & standalone ASan/UBSan smoke target for komapress C11 kernels.
 *
 * Exercises odd dimensions, extreme thresholds/strengths, raw NaN/Inf bit-patterns,
 * and arbitrary masks/boxes across ALL exported C11 kernels (1-bit/2-bit dithering,
 * 2-pass CCL, screentone descreening, spine flat-fielding, small-angle rotation,
 * separable resizer, box projection, skew gutter scoring, panel ordering, and DP packing).
 *
 * Standalone smoke test (compiled & run by `make test-san` & CI):
 *   gcc -O1 -g -std=c11 -DSTANDALONE_FUZZ_SMOKE -fsanitize=address,undefined -Isrc -Iinclude \
 *     src/kp_*.c tests/fuzz_harness.c -lm -o /tmp/komapress_fuzz_smoke
 *   /tmp/komapress_fuzz_smoke
 *
 * Full libFuzzer run (60s bounded):
 *   clang -O1 -g -std=c11 -fsanitize=fuzzer,address,undefined -Isrc -Iinclude \
 *     src/kp_*.c tests/fuzz_harness.c -lm -o /tmp/komapress_fuzz
 *   /tmp/komapress_fuzz -max_total_time=60 -max_len=8192
 */
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "komapress.h"

static float read_f32(const uint8_t *p) {
    uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 16) return 0;

    int op = (int)(data[0] % 17u);
    int w = 1 + (int)(data[1] % 96u);
    int h = 1 + (int)(data[2] % 96u);
    int mode = (int)(data[3] % 6u);
    /* Inject raw float bit patterns (including NaN/Inf/negative) on ~25% of inputs */
    float strength = (data[7] & 4u) ? read_f32(data + 8) : ((float)data[4] / 255.0f);
    float thr = (data[7] & 8u) ? read_f32(data + 12) : (float)data[5];
    int strength_q8 = (int)data[6];
    const uint8_t *payload = data + 16;
    size_t plen = size - 16;

    size_t n = (size_t)w * (size_t)h;
    uint8_t *src = (uint8_t *)malloc(n);
    if (!src) return 0;
    for (size_t i = 0; i < n; i++) {
        src[i] = plen ? payload[i % plen] : 0u;
    }

    uint8_t lut[256];
    for (int i = 0; i < 256; i++) lut[i] = (uint8_t)i;

    if (op == 0) {
        size_t rb = ((size_t)w + 7u) / 8u;
        uint8_t *out = (uint8_t *)calloc(rb * (size_t)h, 1u);
        if (out) {
            (void)hybrid_ostro_lut_to_xtg(src, lut, out, w, h, strength, thr);
            (void)floyd_serp_to_xtg(src, out, w, h, strength, thr);
            (void)atkinson_serp_to_xtg(src, out, w, h, strength, thr);
            free(out);
        }
    } else if (op == 1) {
        size_t cb = ((size_t)h + 7u) / 8u;
        uint8_t *out = (uint8_t *)calloc((size_t)w * cb * 2u, 1u);
        float lv[4] = {0.0f, 68.0f, 182.0f, 255.0f};
        if (data[7] & 2u) lv[1] = read_f32(data + 8);
        if (out) {
            (void)dither_lut_to_xth(src, lut, out, w, h, mode, strength, (data[7] & 1u) ? lv : NULL);
            free(out);
        }
    } else if (op == 2) {
        uint8_t *mask = (uint8_t *)malloc(n);
        int32_t *labels = (int32_t *)malloc(n * sizeof(int32_t));
        int max_bb = 1 + (int)(data[7] % 64u);
        int *bboxes = (int *)malloc((size_t)max_bb * 5u * sizeof(int));
        if (mask && labels && bboxes) {
            for (size_t i = 0; i < n; i++) mask[i] = (src[i] > 127u) ? 1u : 0u;
            (void)cc_label_u8(mask, w, h, labels, bboxes, max_bb);
        }
        free(mask);
        free(labels);
        free(bboxes);
    } else if (op == 3) {
        uint8_t *dst = (uint8_t *)malloc(n);
        if (dst) {
            (void)descreen_halftone_u8(src, dst, w, h, strength_q8);
            free(dst);
        }
    } else if (op == 4) {
        uint8_t *dst = (uint8_t *)malloc(n);
        if (dst) {
            (void)flat_field_spine_u8(src, dst, w, h);
            free(dst);
        }
    } else if (op == 5) {
        int dw = w + 4, dh = h + 4;
        uint8_t *dst = (uint8_t *)malloc((size_t)dw * (size_t)dh);
        float c = (data[7] & 4u) ? read_f32(data + 8) : 0.99939f;
        float s = (data[7] & 8u) ? read_f32(data + 12) : 0.03490f;
        if (dst) {
            (void)rotate_small_angle_u8(src, w, h, dst, dw, dh, c, s, (int)data[7]);
            free(dst);
        }
    } else if (op == 6) {
        int dw = 1 + (int)(data[7] % 80u);
        int dh = 1 + (int)(data[6] % 80u);
        uint8_t *dst = (uint8_t *)malloc((size_t)dw * (size_t)dh);
        if (dst) {
            (void)resize_u8_separable(src, w, w, h, dst, dw, dw, dh, mode & 1);
            free(dst);
        }
    } else if (op == 7) {
        int *rs = (int *)malloc((size_t)h * sizeof(int));
        int *cs = (int *)malloc((size_t)w * sizeof(int));
        int trim[4] = {0};
        if (rs && cs) {
            for (size_t i = 0; i < n; i++) src[i] = (src[i] > 127u) ? 1u : 0u;
            (void)box_project_u8(src, src, w, h, 0, 0, w, h, rs, cs, rs, cs, trim);
        }
        free(rs);
        free(cs);
    } else if (op == 8) {
        float cos_a[2] = {(data[7] & 4u) ? read_f32(data + 8) : 1.0f, 0.9998f};
        float sin_a[2] = {(data[7] & 8u) ? read_f32(data + 12) : 0.0f, 0.0174f};
        int out_sc[2] = {0, 0};
        (void)skew_gutter_scores_u8(src, w, h, 0, h, (int)data[5], cos_a, sin_a, 2, out_sc);
    } else if (op == 9) {
        int nb = (int)(data[4] % 16u);
        int boxes[16 * 4];
        int out_idx[16];
        for (int i = 0; i < nb; i++) {
            int x0 = (int)(src[(size_t)(i * 4) % n]) * 4;
            int y0 = (int)(src[(size_t)(i * 4 + 1) % n]) * 4;
            int bw = 1 + (int)(src[(size_t)(i * 4 + 2) % n]) * 2;
            int bh = 1 + (int)(src[(size_t)(i * 4 + 3) % n]) * 2;
            boxes[i * 4] = x0;
            boxes[i * 4 + 1] = y0;
            boxes[i * 4 + 2] = x0 + bw;
            boxes[i * 4 + 3] = y0 + bh;
        }
        (void)order_panel_boxes_c(boxes, nb, data[5] & 1, (int)(data[6] % 40u), out_idx);
    } else if (op == 10) {
        int nb = 1 + (int)(data[4] % 12u);
        int boxes[12 * 4];
        float ms[12];
        int sc_start[12], sc_cnt[12], sc_lay[12];
        float p_scales[12];
        for (int i = 0; i < nb; i++) {
            int x0 = (int)(src[(size_t)(i * 4) % n]) * 2;
            int y0 = (int)(src[(size_t)(i * 4 + 1) % n]) * 2;
            int bw = 1 + (int)(src[(size_t)(i * 4 + 2) % n]) * 4;
            int bh = 1 + (int)(src[(size_t)(i * 4 + 3) % n]) * 4;
            boxes[i * 4] = x0;
            boxes[i * 4 + 1] = y0;
            boxes[i * 4 + 2] = x0 + bw;
            boxes[i * 4 + 3] = y0 + bh;
            ms[i] = (data[7] & 4u) ? read_f32(data + 8) : ((float)(src[(size_t)i % n]) / 255.0f);
        }
        (void)pack_upright_dp_c(
            boxes, nb, 1024, 1536, data[5] & 1, 480, 800,
            (data[7] & 8u) ? read_f32(data + 12) : 1.48f,
            2.35f, 0.65f, (int)(data[6] % 24u),
            (data[7] & 1u) ? ms : NULL,
            sc_start, sc_cnt, sc_lay, p_scales
        );
    } else if (op == 11) {
        kp_region_list_t rlist;
        memset(&rlist, 0, sizeof(rlist));
        int bg = (data[6] & 1) ? 0 : 255;
        (void)kp_split_clean_gutters_u8(src, w, h, bg, data[5] & 1, &rlist);
        kp_region_list_free(&rlist);
        /* Also fuzz variational segmentation with 2 arbitrary probability masks & 1 balloon */
        int mw = 8, mh = 8;
        uint8_t pm[2 * 64], bm[64];
        for (int i = 0; i < 128; i++) pm[i] = src[(size_t)i % n];
        for (int i = 0; i < 64; i++) bm[i] = src[(size_t)(i + 17) % n];
        float pcf[2] = {strength, 0.85f};
        float bcf[1] = {0.80f};
        int tbox[4] = {0, 0, w / 2 + 1, h / 2 + 1};
        (void)kp_segment_ml_masks_u8(src, w, h, pm, pcf, 2, bm, bcf, 1, tbox, 1, mw, mh, bg, data[5] & 1, &rlist);
        kp_region_list_free(&rlist);
    } else if (op == 12) {
        kp_config_t cfg;
        kp_config_default(&cfg);
        cfg.width = 16 + (int)(data[4] % 64u);
        cfg.height = 16 + (int)(data[5] % 64u);
        cfg.bit_depth = (data[6] & 1u) ? 2 : 1;
        cfg.layout_mode = (int)(data[7] % 3u);
        kp_page_result_t res;
        if (kp_process_page_u8(src, w, h, &cfg, data[3] & 1, data[6] & 2, &res) == 0) {
            kp_page_result_free(&res);
        }
    } else if (op == 13) {
        kp_config_t cfg;
        kp_config_default(&cfg);
        cfg.width = 24 + (int)(data[4] % 48u);
        cfg.height = 24 + (int)(data[5] % 48u);
        cfg.progress_bar = data[6] & 1;
        cfg.page_numbers = (data[6] >> 1) & 1;
        kp_page_audit_t reps[3];
        (void)kp_audit_page_u8(src, w, h, &cfg, 1, 0, reps, 3);
    } else if (op == 14) {
        int out_b[24 * 4];
        (void)kp_smart_split_landscape_halves_u8(src, w, h, (int)(data[6] % 6u), out_b, 24);
    } else if (op == 15) {
        kp_xtc_info_t info;
        (void)kp_xtc_validate_mem(data, (uint64_t)size, &info);
    } else {
        int32_t reg9[9] = {0, 0, w, h, 0, 0, -1, 0, 0};
        kp_region_list_t lst;
        if (kp_region_list_build(&lst, reg9, 1, NULL, 0, NULL, 0) == 0) {
            int dw = 8 + (int)(data[4] % 48u);
            int dh = 8 + (int)(data[5] % 48u);
            uint8_t *cv = (uint8_t *)malloc((size_t)dw * (size_t)dh);
            float sc = 0.5f;
            int ins[4] = {(int)(data[6] % 8u), (int)(data[7] % 8u), 2, 2};
            if (cv) {
                (void)kp_compose_screen_u8(src, w, h, &lst, 0, 1, &sc, (int)(data[3] % 4u),
                                           data[5] & 1, dw, dh, 4, (int)data[6], 4, ins, data[7] & 1, cv);
                free(cv);
            }
            kp_region_list_free(&lst);
        }
    }

    free(src);
    return 0;
}

#ifdef STANDALONE_FUZZ_SMOKE
#include <stdio.h>

int main(void) {
    uint8_t buf[256];
    uint32_t state = 0x9E3779B9u;
    for (int iter = 0; iter < 512; iter++) {
        size_t len = 16u + (size_t)(iter % 240);
        for (size_t i = 0; i < len; i++) {
            state = state * 1664525u + 1013904223u;
            buf[i] = (uint8_t)(state >> 24);
        }
        /* Force deterministic coverage of all 17 ops + raw NaN/Inf bits */
        buf[0] = (uint8_t)(iter % 17);
        if ((iter & 7) == 0) {
            buf[7] |= 14u;
            buf[8] = 0x00u; buf[9] = 0x00u; buf[10] = 0xC0u; buf[11] = 0x7Fu; /* quiet NaN */
            buf[12] = 0x00u; buf[13] = 0x00u; buf[14] = 0x80u; buf[15] = 0xFFu; /* -Inf */
        }
        (void)LLVMFuzzerTestOneInput(buf, len);
    }
    printf("[PASS] Standalone ASan/UBSan fuzz smoke (512 seeded inputs across all 17 kernel groups)!\n");
    return 0;
}
#endif
