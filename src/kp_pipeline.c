#include "kp_internal.h"

/* =========================================================================
 * L5 Full-Page End-to-End Pipeline, Device Presets & Trim-Ink-Lost Auditor
 * ========================================================================= */

static const kp_device_preset_t KP_DEVICE_PRESETS[] = {
    /* CrossPoint Readers (exact FreeInk SDK BoardConfig.h viewableInsets & bottomCornerRadius) */
    {"eego-a4",              "EEGO A4 / A4 Lite",                        552,  768, 238, {24,  8, 16,  8}, 40},
    {"xteink-x4",            "Xteink X4",                                480,  800, 219, { 9,  3,  3,  3},  0},
    {"xteink-x4-pro",        "Xteink X4 Pro / X4 Classic",               480,  800, 219, { 9,  7,  3,  7},  0},
    {"xteink-x3",            "Xteink X3",                                528,  792, 259, { 9,  3,  3,  3},  0},
    {"metalio-eink4-plus",   "Metalio E-Ink4 Plus",                      684, 1216, 300, { 2,  2, 12,  2},  0},
    {"metalio-eink4",        "Metalio E-Ink4",                           480,  800, 233, { 9,  3,  3,  3},  0},
    {"m5stack-papermono",    "M5Stack PaperMono",                        480,  800, 233, { 9,  7,  3,  7},  0},
    {"m5paper",              "M5Paper / M5PaperS3",                      540,  960, 235, { 9,  3,  3,  3},  0},
    {"lilygo-t5s3",          "LilyGo T5 E-Paper S3 Pro",                 540,  960, 235, { 9,  8,  3,  8},  0},
    {"waveshare-397",        "Waveshare 3.97\" / Sticky / Picco",        480,  800, 233, { 9,  3,  3,  3},  0},
    {"onepage",              "OnePage",                                  480,  800, 233, { 0,  0,  0,  0},  0},
    /* Kindle */
    {"kindle-basic",         "Kindle 6\" (Basic)",                      1072, 1448, 300, { 0,  0,  0,  0},  0},
    {"kindle-paperwhite",    "Kindle Paperwhite 6.8\" (11th Gen)",      1236, 1648, 300, { 0,  0,  0,  0},  0},
    {"kindle-paperwhite-12", "Kindle Paperwhite 7\" / Oasis / Colorsoft",1264,1680, 300, { 0,  0,  0,  0},  0},
    {"kindle-scribe",        "Kindle Scribe 10.2\"",                    1860, 2480, 300, { 0,  0,  0,  0},  0},
    /* Kobo */
    {"kobo-clara",           "Kobo Clara BW / 2E / Colour (6\")",       1072, 1448, 300, { 0,  0,  0,  0},  0},
    {"kobo-libra",           "Kobo Libra 2 / Colour (7\")",             1264, 1680, 300, { 0,  0,  0,  0},  0},
    {"kobo-sage",            "Kobo Sage (8\")",                         1440, 1920, 300, { 0,  0,  0,  0},  0},
    {"kobo-elipsa",          "Kobo Elipsa 2E (10.3\")",                 1404, 1872, 227, { 0,  0,  0,  0},  0},
    /* BOOX, PocketBook & reMarkable */
    {"boox-palma",           "BOOX Palma / Palma 2 (6.13\")",            824, 1648, 300, { 0,  0,  0,  0},  0},
    {"boox-page",            "BOOX Page / Go 7 / Leaf 2 (7\")",         1264, 1680, 300, { 0,  0,  0,  0},  0},
    {"boox-go-103",          "BOOX Go 10.3 / Note Air4 C (10.3\")",     1860, 2480, 300, { 0,  0,  0,  0},  0},
    {"pocketbook-era",       "PocketBook Era (7\")",                    1264, 1680, 300, { 0,  0,  0,  0},  0},
    {"pocketbook-inkpad-4",  "PocketBook InkPad 4 (7.8\")",             1404, 1872, 300, { 0,  0,  0,  0},  0},
    {"remarkable-2",         "reMarkable 2 (10.3\")",                   1404, 1872, 226, { 0,  0,  0,  0},  0},
    {"remarkable-paper-pro", "reMarkable Paper Pro (11.8\")",           1620, 2160, 229, { 0,  0,  0,  0},  0},
};

static const int KP_NUM_DEVICE_PRESETS = (int)(sizeof(KP_DEVICE_PRESETS) / sizeof(KP_DEVICE_PRESETS[0]));

static char kp_ascii_norm(char c) {
    if (c >= 'A' && c <= 'Z') return (char)(c + ('a' - 'A'));
    if (c == '_') return '-';
    return c;
}

static int kp_slug_eq(const char *a, const char *b) {
    while (*a == ' ' || *a == '\t') a++;
    size_t la = 0;
    while (a[la] != '\0') la++;
    while (la > 0 && (a[la - 1] == ' ' || a[la - 1] == '\t')) la--;
    size_t i = 0;
    while (i < la && b[i] != '\0') {
        if (kp_ascii_norm(a[i]) != b[i]) return 0;
        i++;
    }
    return (i == la && b[i] == '\0') ? 1 : 0;
}

KP_API int kp_device_preset_count(void) {
    return KP_NUM_DEVICE_PRESETS;
}

KP_API int kp_get_device_preset_by_index(int index, kp_device_preset_t *out_preset) {
    if (!out_preset || index < 0 || index >= KP_NUM_DEVICE_PRESETS) return -1;
    *out_preset = KP_DEVICE_PRESETS[index];
    return 0;
}

KP_API int kp_get_device_preset(const char *slug, kp_device_preset_t *out_preset) {
    if (!slug || !out_preset) return -1;
    for (int i = 0; i < KP_NUM_DEVICE_PRESETS; i++) {
        if (kp_slug_eq(slug, KP_DEVICE_PRESETS[i].slug)) {
            *out_preset = KP_DEVICE_PRESETS[i];
            return 0;
        }
    }
    return -1;
}

KP_API void kp_config_default(kp_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->width = 552;
    cfg->height = 768;
    cfg->bit_depth = 1;
    cfg->rtl = 1;
    cfg->layout_mode = 0;        /* smart_panels */
    cfg->landscape_rotation = 1; /* cw */
    cfg->spread_mode = 0;        /* split */
    cfg->split_spreads = 1;
    cfg->skip_blank_pages = 0;
    cfg->prune_page_numbers = 1;
    cfg->flat_field_illumination = 1;
    cfg->auto_deskew = 1;
    cfg->diagonal_panels = 1;
    cfg->split_wide_panels = 0;
    cfg->typography_aware_pack = 0;
    cfg->descreen_halftones = 1;
    cfg->keep_cover_upright = 0;
    cfg->margin_pad = 2;
    cfg->panel_gap = 12;
    cfg->dither_mode = 3;        /* hybrid */
    cfg->gamma = 1.06;
    cfg->dither_strength = 0.94f;
    cfg->threshold = 128.0f;
    cfg->has_xth_levels = 0;
    cfg->target_zoom = 1.48f;
    cfg->max_zoom = 2.45f;
    cfg->min_solo_ratio = 0.61f;
    cfg->progress_bar = 0;
    cfg->progress_bar_height = 4;
    cfg->progress_bar_skip_cover = 1;
    cfg->page_numbers = 0;
    cfg->footer_corner_pad = 0;
    cfg->embed_thumbnail = 0;
    cfg->contrast_preserving_color = 1;
}

static int kp_append_str(char *buf, int cap, int pos, const char *s, int *overflow) {
    while (*s) {
        if (pos + 1 < cap) buf[pos++] = *s++;
        else { if (overflow) *overflow = 1; break; }
    }
    if (cap > 0) buf[pos] = '\0';
    return pos;
}

static int kp_append_i32(char *buf, int cap, int pos, int32_t v, int *overflow) {
    char tmp[24];
    int n = 0;
    uint32_t uv;
    if (v < 0) {
        if (pos + 1 < cap) buf[pos++] = '-';
        else if (overflow) *overflow = 1;
        uv = (uint32_t)(-(int64_t)v);
    } else {
        uv = (uint32_t)v;
    }
    do {
        tmp[n++] = (char)('0' + (uv % 10u));
        uv /= 10u;
    } while (uv > 0u);
    while (n > 0) {
        if (pos + 1 < cap) buf[pos++] = tmp[--n];
        else { if (overflow) *overflow = 1; break; }
    }
    if (cap > 0) buf[pos] = '\0';
    return pos;
}

static int kp_append_scaled_d(char *buf, int cap, int pos, double v, double scale, int *overflow) {
    if (!kp_is_finite_d(v)) return kp_append_str(buf, cap, pos, "NaN", overflow);
    return kp_append_i32(buf, cap, pos, (int32_t)kp_round_half_even_d(v * scale), overflow);
}

KP_API int kp_config_cache_signature(const kp_config_t *cfg, char *out_buf, int max_bytes) {
    if (!cfg || !out_buf || max_bytes < 16) return -1;
    int p = 0, ovf = 0;
    p = kp_append_str(out_buf, max_bytes, p, "kp11:", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->width, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, "x", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->height, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":b", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->bit_depth, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":r", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->rtl ? 1 : 0, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":l", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->layout_mode, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":rot", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->landscape_rotation, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":sp", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->spread_mode, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":d", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->dither_mode, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":g", &ovf);
    p = kp_append_scaled_d(out_buf, max_bytes, p, cfg->gamma, 1000.0, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":s", &ovf);
    p = kp_append_scaled_d(out_buf, max_bytes, p, (double)cfg->dither_strength, 1000.0, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":f", &ovf);
    int32_t flags = (cfg->split_spreads ? 1 : 0) | ((cfg->skip_blank_pages ? 1 : 0) << 1)
                  | ((cfg->prune_page_numbers ? 1 : 0) << 2) | ((cfg->flat_field_illumination ? 1 : 0) << 3)
                  | ((cfg->auto_deskew ? 1 : 0) << 4) | ((cfg->diagonal_panels ? 1 : 0) << 5)
                  | ((cfg->split_wide_panels ? 1 : 0) << 6) | ((cfg->typography_aware_pack ? 1 : 0) << 7)
                  | ((cfg->descreen_halftones ? 1 : 0) << 8) | ((cfg->keep_cover_upright ? 1 : 0) << 9)
                  | ((cfg->contrast_preserving_color ? 1 : 0) << 10) | ((cfg->progress_bar ? 1 : 0) << 11)
                  | ((cfg->page_numbers ? 1 : 0) << 12) | ((cfg->progress_bar_skip_cover ? 1 : 0) << 13)
                  | ((cfg->embed_thumbnail ? 1 : 0) << 14);
    p = kp_append_i32(out_buf, max_bytes, p, flags, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":i", &ovf);
    for (int k = 0; k < 4; k++) {
        if (k) p = kp_append_str(out_buf, max_bytes, p, ",", &ovf);
        p = kp_append_i32(out_buf, max_bytes, p, cfg->bezel_insets[k], &ovf);
    }
    p = kp_append_str(out_buf, max_bytes, p, ":sb", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->status_bar_reserve_top, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ",", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->status_bar_reserve_bottom, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":pb", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->progress_bar_height, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":cp", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->footer_corner_pad, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":mp", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->margin_pad, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ",", &ovf);
    p = kp_append_i32(out_buf, max_bytes, p, cfg->panel_gap, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":th", &ovf);
    p = kp_append_scaled_d(out_buf, max_bytes, p, (double)cfg->threshold, 10.0, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ":z", &ovf);
    p = kp_append_scaled_d(out_buf, max_bytes, p, (double)cfg->target_zoom, 100.0, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ",", &ovf);
    p = kp_append_scaled_d(out_buf, max_bytes, p, (double)cfg->max_zoom, 100.0, &ovf);
    p = kp_append_str(out_buf, max_bytes, p, ",", &ovf);
    p = kp_append_scaled_d(out_buf, max_bytes, p, (double)cfg->min_solo_ratio, 100.0, &ovf);
    if (cfg->has_xth_levels) {
        p = kp_append_str(out_buf, max_bytes, p, ":xl", &ovf);
        for (int k = 0; k < 4; k++) {
            if (k) p = kp_append_str(out_buf, max_bytes, p, ",", &ovf);
            p = kp_append_scaled_d(out_buf, max_bytes, p, (double)cfg->xth_levels[k], 10.0, &ovf);
        }
    }
    if (ovf) return -1;
    return p;
}

/* =========================================================================
 * D4-Canonical Trim-Ink-Lost Measurement (Exact 2-Layer Flatbed + AA Guard)
 * ========================================================================= */

typedef struct {
    const uint8_t *img;
    uint8_t *mask;
    int rows;
    int cols;
    intptr_t rs;
    intptr_t cs;
} kp_view2d_t;

static inline uint8_t kp_v_img(const kp_view2d_t *v, int r, int c) {
    return v->img[(intptr_t)r * v->rs + (intptr_t)c * v->cs];
}

static inline uint8_t *kp_v_msk(const kp_view2d_t *v, int r, int c) {
    return v->mask + (intptr_t)r * v->rs + (intptr_t)c * v->cs;
}

static void kp_outer_opp_bar_span(
    const kp_view2d_t *v, int depth, int post_bg, int *out_s0, int *out_s1
) {
    *out_s0 = 0;
    *out_s1 = 0;
    if (v->rows <= 0 || depth <= 0) return;
    int n_cols = depth;
    uint8_t *col_opp = (uint8_t *)malloc((size_t)n_cols);
    uint8_t *col_same = (uint8_t *)malloc((size_t)n_cols);
    if (!col_opp || !col_same) {
        free(col_opp); free(col_same);
        return;
    }
    for (int c = 0; c < n_cols; c++) {
        int opp_cnt = 0, same_cnt = 0;
        for (int r = 0; r < v->rows; r++) {
            uint8_t px = kp_v_img(v, r, c);
            if (post_bg == 0) {
                opp_cnt += (px >= 235u);
                same_cnt += (px <= 35u);
            } else {
                opp_cnt += (px <= 35u);
                same_cnt += (px >= 235u);
            }
        }
        col_opp[c] = (((double)opp_cnt / (double)v->rows) >= 0.85) ? 1u : 0u;
        col_same[c] = (((double)same_cnt / (double)v->rows) >= 0.85) ? 1u : 0u;
    }

    int k = 0;
    while (k < n_cols && col_opp[k]) k++;
    if (k >= 4 || (k > 0 && k == n_cols)) {
        *out_s0 = 0;
        *out_s1 = k;
        free(col_opp); free(col_same);
        return;
    }

    int k0 = 0;
    while (k0 < n_cols && col_same[k0]) k0++;
    if (k0 < 1 || k0 >= n_cols) {
        free(col_opp); free(col_same);
        return;
    }
    int c0 = k0;
    while (c0 < n_cols && (c0 - k0) < 2 && !col_opp[c0]) c0++;
    if (c0 >= n_cols) {
        free(col_opp); free(col_same);
        return;
    }
    int k1 = 0;
    while (c0 + k1 < n_cols && col_opp[c0 + k1]) k1++;
    if (k1 >= 4 || (k1 > 0 && c0 + k1 == n_cols)) {
        *out_s0 = c0;
        *out_s1 = c0 + k1;
    }
    free(col_opp); free(col_same);
}

static void kp_clear_aa_ramp_view(
    const kp_view2d_t *v,
    int x_start,
    int x_end,
    int col_out,
    int col_in,
    int bright_to_dark,
    int step
) {
    int wv = v->cols;
    for (int x = x_start; x < x_end; x++) {
        int xp = kp_clamp_i(x - step, 0, wv - 1);
        int xn = kp_clamp_i(x + step, 0, wv - 1);
        for (int r = 0; r < v->rows; r++) {
            int vo = (int)kp_v_img(v, r, col_out);
            int vi = (int)kp_v_img(v, r, col_in);
            int vc = (int)kp_v_img(v, r, x);
            int vp = (int)kp_v_img(v, r, xp);
            int vn = (int)kp_v_img(v, r, xn);
            int aa;
            if (bright_to_dark) {
                aa = (vo >= 235) && (vi <= 95) && (vc >= 55) && (vp >= vc) && (vc > vn) && (vo > vc) && (vc >= vi + 35);
            } else {
                aa = (vo <= 48) && (vi >= 220) && (vc <= 200) && (vp <= vc) && (vc < vn) && (vo < vc) && (vc < vi);
            }
            if (aa) *kp_v_msk(v, r, x) = 0u;
        }
    }
}

static void kp_process_trimmed_side(
    const kp_view2d_t *sub_v,
    const kp_view2d_t *full_v,
    int depth,
    int post_bg,
    int *out_s0,
    int *out_s1
) {
    *out_s0 = 0;
    *out_s1 = 0;
    if (depth <= 0 || depth >= sub_v->cols || sub_v->rows <= 0) return;
    int wv = sub_v->cols;
    int s0 = 0, s1 = 0;
    kp_outer_opp_bar_span(sub_v, depth, post_bg, &s0, &s1);

    if (post_bg == 0) {
        if (s1 > s0) {
            for (int r = 0; r < sub_v->rows; r++) {
                for (int c = s0; c < s1; c++) {
                    if (kp_v_img(sub_v, r, c) >= 235u) *kp_v_msk(sub_v, r, c) = 0u;
                }
            }
            if (s0 > 0) {
                kp_clear_aa_ramp_view(full_v, kp_max_i(0, s0 - 2), s0, s0, kp_max_i(0, s0 - 3), 1, -1);
            }
            if (s1 == depth) {
                kp_clear_aa_ramp_view(sub_v, kp_max_i(s0, depth - 2), depth, kp_max_i(s0, depth - 3), depth, 1, 1);
            } else {
                kp_clear_aa_ramp_view(full_v, s1, kp_min_i(depth, s1 + 2), s1 - 1, kp_min_i(wv - 1, s1 + 2), 1, 1);
            }
        }
    } else {
        if (s1 > s0) {
            for (int r = 0; r < sub_v->rows; r++) {
                for (int c = s0; c < s1; c++) {
                    if (kp_v_img(sub_v, r, c) <= 48u) *kp_v_msk(sub_v, r, c) = 0u;
                }
            }
            if (s0 > 0) {
                kp_clear_aa_ramp_view(full_v, kp_max_i(0, s0 - 2), s0, s0, kp_max_i(0, s0 - 3), 0, -1);
            }
            if (s1 < depth) {
                kp_clear_aa_ramp_view(full_v, s1, kp_min_i(depth, s1 + 2), s1 - 1, kp_min_i(wv - 1, s1 + 2), 0, 1);
            }
        }
        if (s1 == depth) {
            kp_clear_aa_ramp_view(sub_v, kp_max_i(s0, depth - 2), depth, kp_max_i(s0, depth - 3), depth, 0, 1);
        } else {
            int col_out = kp_max_i(0, depth - 3);
            for (int x = kp_max_i(0, depth - 2); x < depth; x++) {
                int xp = kp_max_i(0, x - 1);
                int xn = x + 1;
                for (int r = 0; r < sub_v->rows; r++) {
                    int vi = (int)kp_v_img(sub_v, r, depth);
                    int vo = (int)kp_v_img(sub_v, r, col_out);
                    int vc = (int)kp_v_img(sub_v, r, x);
                    int vp = (int)kp_v_img(sub_v, r, xp);
                    int vn = (int)kp_v_img(sub_v, r, xn);
                    int aa = (vo >= 235) && (vc >= 80) && (vi + 35 < vc) && (vc + 35 < vo) && (vp >= vc) && (vc > vn);
                    if (aa) *kp_v_msk(sub_v, r, x) = 0u;
                }
            }
        }
    }
    *out_s0 = s0;
    *out_s1 = s1;
}

static void kp_clear_corner_band(
    const uint8_t *pre_trim, uint8_t *lost_mask, int pw, int post_bg,
    int y0_c, int y1_c, int x0_c, int x1_c
) {
    if (y1_c <= y0_c || x1_c <= x0_c) return;
    int64_t tot = (int64_t)(y1_c - y0_c) * (int64_t)(x1_c - x0_c);
    int64_t match = 0;
    for (int y = y0_c; y < y1_c; y++) {
        const uint8_t *row = pre_trim + (size_t)y * (size_t)pw;
        if (post_bg == 0) {
            for (int x = x0_c; x < x1_c; x++) match += (row[x] >= 235u);
        } else {
            for (int x = x0_c; x < x1_c; x++) match += (row[x] <= 35u);
        }
    }
    if ((double)match / (double)tot < 0.85) return;
    for (int y = y0_c; y < y1_c; y++) {
        const uint8_t *row = pre_trim + (size_t)y * (size_t)pw;
        uint8_t *mrow = lost_mask + (size_t)y * (size_t)pw;
        if (post_bg == 0) {
            for (int x = x0_c; x < x1_c; x++) {
                if (row[x] >= 235u) mrow[x] = 0u;
            }
        } else {
            for (int x = x0_c; x < x1_c; x++) {
                if (row[x] <= 48u) mrow[x] = 0u;
            }
        }
    }
}

static void kp_clear_corner_diag_aa(
    const uint8_t *pre_trim, uint8_t *lost_mask, int pw, int ph, int post_bg,
    int seam_y, int seam_x, int dy, int dx
) {
    for (int ky = 0; ky <= 1; ky++) {
        for (int kx = 0; kx <= 1; kx++) {
            int yy = seam_y + ky * dy;
            int xx = seam_x + kx * dx;
            if (yy < 0 || yy >= ph || xx < 0 || xx >= pw) continue;
            int yo = kp_clamp_i(yy - (ky + 1) * dy, 0, ph - 1);
            int xo = kp_clamp_i(xx - (kx + 1) * dx, 0, pw - 1);
            int yi = kp_clamp_i(yy + (2 - ky) * dy, 0, ph - 1);
            int xi = kp_clamp_i(xx + (2 - kx) * dx, 0, pw - 1);
            int yp = kp_clamp_i(yy - dy, 0, ph - 1);
            int xp = kp_clamp_i(xx - dx, 0, pw - 1);
            int yn = kp_clamp_i(yy + dy, 0, ph - 1);
            int xn = kp_clamp_i(xx + dx, 0, pw - 1);
            int vo = (int)pre_trim[(size_t)yo * (size_t)pw + (size_t)xo];
            int vi = (int)pre_trim[(size_t)yi * (size_t)pw + (size_t)xi];
            int vc = (int)pre_trim[(size_t)yy * (size_t)pw + (size_t)xx];
            int vp = (int)pre_trim[(size_t)yp * (size_t)pw + (size_t)xp];
            int vn = (int)pre_trim[(size_t)yn * (size_t)pw + (size_t)xn];
            int aa;
            if (post_bg == 0) {
                aa = (vo >= 235) && (vi <= 95) && (vc >= 55) && (vp >= vc) && (vc > vn) && (vo > vc) && (vc >= vi + 35);
            } else {
                aa = (vo <= 48) && (vi >= 220) && (vc <= 200) && (vp <= vc) && (vc < vn) && (vo < vc) && (vc < vi);
            }
            if (aa) lost_mask[(size_t)yy * (size_t)pw + (size_t)xx] = 0u;
        }
    }
}

KP_API int kp_measure_trim_ink_lost_u8(
    const uint8_t *pre_trim,
    int pw,
    int ph,
    int tx0,
    int ty0,
    int tx1,
    int ty1,
    int post_bg
) {
    if (!pre_trim || !valid_dims(pw, ph)) return -1;
    tx0 = kp_clamp_i(tx0, 0, pw);
    ty0 = kp_clamp_i(ty0, 0, ph);
    tx1 = kp_clamp_i(tx1, tx0, pw);
    ty1 = kp_clamp_i(ty1, ty0, ph);
    if (tx1 <= tx0 || ty1 <= ty0) return 0;
    if (tx0 == 0 && ty0 == 0 && tx1 == pw && ty1 == ph) return 0;

    /* Photometric & gray-substrate awareness: evaluate ink loss in canonical [0..255] space
     * so affine-compressed scans (0.55*I+55) and uniform mid-gray substrates (127) NEVER false-flag! */
    kp_photometry_t pm;
    int have_pm = (kp_analyze_photometry_u8(pre_trim, pw, ph, &pm) == 0);
    if (have_pm && pm.substrate_kind == KP_SUBSTRATE_FLAT) return 0;

    size_t n = (size_t)pw * (size_t)ph;
    uint8_t *canon = NULL;
    const uint8_t *img = pre_trim;
    if (have_pm && pm.substrate_kind != KP_SUBSTRATE_GRAY && (pm.plane_valid || pm.needs_lut)) {
        canon = (uint8_t *)malloc(n);
        if (!canon) return -1;
        if (kp_canonicalize_photometry_u8(pre_trim, pw, ph, &pm, canon) == 1) {
            img = canon;
        }
    }

    uint8_t *lost = (uint8_t *)malloc(n);
    if (!lost) { free(canon); return -1; }
    if (have_pm && pm.substrate_kind == KP_SUBSTRATE_GRAY) {
        int g_tol = kp_clamp_i(pm.outer_iqr + (pm.dyn_range * 10) / 100, 18, 36);
        int g_med = pm.outer_med;
        for (size_t i = 0; i < n; i++) {
            lost[i] = (kp_abs_i((int)img[i] - g_med) > g_tol) ? 1u : 0u;
        }
    } else if (post_bg == 255) {
        for (size_t i = 0; i < n; i++) lost[i] = (img[i] < 140u) ? 1u : 0u;
    } else {
        for (size_t i = 0; i < n; i++) lost[i] = (img[i] > 115u) ? 1u : 0u;
    }
    strip_scanner_edge_lines_u8(lost, pw, ph, 0);
    /* Exempt detached 1-3px full-width running-header/footer divider hairlines trimmed from outer <=6%
     * light-page margins (matching kp_trim_margins_box_work exact criterion). */
    if (post_bg == 255 && pw >= 200 && ph >= 200) {
        int max_m = (ph * 6) / 100;
        if (ty0 > 10) {
            int fr = -1;
            for (int y = 0; y < kp_min_i(max_m, ty0); y++) {
                const uint8_t *row = lost + (size_t)y * (size_t)pw;
                int cnt = 0;
                for (int x = 0; x < pw; x++) cnt += (row[x] != 0u);
                if (cnt > 0) { fr = y; break; }
            }
            if (fr >= 10 && fr < ty0) {
                int re = fr;
                while (re < ty0 && (re - fr) <= 4) {
                    const uint8_t *row = lost + (size_t)re * (size_t)pw;
                    int cnt = 0;
                    for (int x = 0; x < pw; x++) cnt += (row[x] != 0u);
                    if (cnt == 0) break;
                    re++;
                }
                int rh = re - fr;
                if (rh >= 1 && rh <= 3 && re <= ty0) {
                    int ok = 1;
                    for (int y = fr; y < re; y++) {
                        const uint8_t *row = lost + (size_t)y * (size_t)pw;
                        int cnt = 0;
                        for (int x = 0; x < pw; x++) cnt += (row[x] != 0u);
                        if (cnt * 100 < 80 * pw) { ok = 0; break; }
                    }
                    for (int y = re; y < kp_min_i(ph, re + 12) && ok; y++) {
                        const uint8_t *row = lost + (size_t)y * (size_t)pw;
                        for (int x = 0; x < pw; x++) if (row[x]) { ok = 0; break; }
                    }
                    if (ok) {
                        for (int y = fr; y < re; y++) memset(lost + (size_t)y * (size_t)pw, 0, (size_t)pw);
                    }
                }
            }
        }
        if (ph - ty1 > 10) {
            int lr = -1;
            for (int y = ph - 1; y >= kp_max_i(ty1, ph - max_m); y--) {
                const uint8_t *row = lost + (size_t)y * (size_t)pw;
                int cnt = 0;
                for (int x = 0; x < pw; x++) cnt += (row[x] != 0u);
                if (cnt > 0) { lr = y; break; }
            }
            if (lr >= 0 && (ph - 1 - lr) >= 10 && lr >= ty1) {
                int rs = lr;
                while (rs >= ty1 && (lr - rs) <= 4) {
                    const uint8_t *row = lost + (size_t)rs * (size_t)pw;
                    int cnt = 0;
                    for (int x = 0; x < pw; x++) cnt += (row[x] != 0u);
                    if (cnt == 0) break;
                    rs--;
                }
                int rh = lr - rs;
                if (rh >= 1 && rh <= 3 && rs + 1 >= ty1) {
                    int ok = 1;
                    for (int y = rs + 1; y <= lr; y++) {
                        const uint8_t *row = lost + (size_t)y * (size_t)pw;
                        int cnt = 0;
                        for (int x = 0; x < pw; x++) cnt += (row[x] != 0u);
                        if (cnt * 100 < 80 * pw) { ok = 0; break; }
                    }
                    for (int y = rs; y > kp_max_i(-1, rs - 12) && ok; y--) {
                        const uint8_t *row = lost + (size_t)y * (size_t)pw;
                        for (int x = 0; x < pw; x++) if (row[x]) { ok = 0; break; }
                    }
                    if (ok) {
                        for (int y = rs + 1; y <= lr; y++) memset(lost + (size_t)y * (size_t)pw, 0, (size_t)pw);
                    }
                }
            }
        }
    }
    if (have_pm && pm.substrate_kind == KP_SUBSTRATE_LIGHT
        && (pm.rim_px[0] > 0 || pm.rim_px[1] > 0 || pm.rim_px[2] > 0 || pm.rim_px[3] > 0)) {
        int r_t = kp_clamp_i(pm.rim_px[0], 0, ph / 4);
        int r_b = kp_clamp_i(pm.rim_px[1], 0, ph / 4);
        int r_l = kp_clamp_i(pm.rim_px[2], 0, pw / 4);
        int r_r = kp_clamp_i(pm.rim_px[3], 0, pw / 4);
        for (int y = 0; y < r_t; y++) memset(lost + (size_t)y * (size_t)pw, 0, (size_t)pw);
        for (int y = ph - r_b; y < ph; y++) memset(lost + (size_t)y * (size_t)pw, 0, (size_t)pw);
        for (int y = 0; y < ph; y++) {
            uint8_t *row = lost + (size_t)y * (size_t)pw;
            for (int x = 0; x < r_l; x++) row[x] = 0u;
            for (int x = pw - r_r; x < pw; x++) row[x] = 0u;
        }
    }
    for (int y = ty0; y < ty1; y++) {
        memset(lost + (size_t)y * (size_t)pw + (size_t)tx0, 0, (size_t)(tx1 - tx0));
    }

    intptr_t pws = (intptr_t)pw;
    int sL0 = 0, sL1 = 0, sR0 = 0, sR1 = 0, sT0 = 0, sT1 = 0, sB0 = 0, sB1 = 0;

    kp_view2d_t subL = {img + (intptr_t)ty0 * pws, lost + (intptr_t)ty0 * pws, ty1 - ty0, pw, pws, 1};
    kp_view2d_t fulL = {img, lost, ph, pw, pws, 1};
    kp_process_trimmed_side(&subL, &fulL, tx0, post_bg, &sL0, &sL1);

    kp_view2d_t subR = {img + (intptr_t)ty0 * pws + (pws - 1), lost + (intptr_t)ty0 * pws + (pws - 1), ty1 - ty0, pw, pws, -1};
    kp_view2d_t fulR = {img + (pws - 1), lost + (pws - 1), ph, pw, pws, -1};
    kp_process_trimmed_side(&subR, &fulR, pw - tx1, post_bg, &sR0, &sR1);

    kp_view2d_t subT = {img + (intptr_t)tx0, lost + (intptr_t)tx0, tx1 - tx0, ph, 1, pws};
    kp_view2d_t fulT = {img, lost, pw, ph, 1, pws};
    kp_process_trimmed_side(&subT, &fulT, ty0, post_bg, &sT0, &sT1);

    kp_view2d_t subB = {img + (intptr_t)(ph - 1) * pws + (intptr_t)tx0, lost + (intptr_t)(ph - 1) * pws + (intptr_t)tx0, tx1 - tx0, ph, 1, -pws};
    kp_view2d_t fulB = {img + (intptr_t)(ph - 1) * pws, lost + (intptr_t)(ph - 1) * pws, pw, ph, 1, -pws};
    kp_process_trimmed_side(&subB, &fulB, ph - ty1, post_bg, &sB0, &sB1);

    int x_has[2] = {sL1 > sL0, sR1 > sR0};
    int x_o[2][2] = {{sL0, sL1}, {pw - sR1, pw - sR0}};
    int x_c[2][2] = {{0, tx0}, {tx1, pw}};
    int x_d[2] = {1, -1};

    int y_has[2] = {sT1 > sT0, sB1 > sB0};
    int y_o[2][2] = {{sT0, sT1}, {ph - sB1, ph - sB0}};
    int y_c[2][2] = {{0, ty0}, {ty1, ph}};
    int y_d[2] = {1, -1};

    for (int yi = 0; yi < 2; yi++) {
        for (int xi = 0; xi < 2; xi++) {
            if (x_has[xi]) {
                kp_clear_corner_band(img, lost, pw, post_bg, y_c[yi][0], y_c[yi][1], x_o[xi][0], x_o[xi][1]);
            }
            if (y_has[yi]) {
                kp_clear_corner_band(img, lost, pw, post_bg, y_o[yi][0], y_o[yi][1], x_c[xi][0], x_c[xi][1]);
            }
            if (x_has[xi] && y_has[yi]) {
                kp_clear_corner_band(img, lost, pw, post_bg, y_o[yi][0], y_o[yi][1], x_o[xi][0], x_o[xi][1]);
                int sy = (y_d[yi] == 1) ? y_o[yi][1] : (y_o[yi][0] - 1);
                int sx = (x_d[xi] == 1) ? x_o[xi][1] : (x_o[xi][0] - 1);
                kp_clear_corner_diag_aa(img, lost, pw, ph, post_bg, sy, sx, y_d[yi], x_d[xi]);
            }
        }
    }

    int count = 0;
    for (size_t i = 0; i < n; i++) count += (lost[i] != 0u);
    free(lost);
    free(canon);
    return count;
}

/* =========================================================================
 * Full-Page End-to-End Pipeline (src/kp_pipeline.c)
 * ========================================================================= */

static uint8_t *kp_crop_copy_u8(const uint8_t *src, int sw, int x0, int y0, int x1, int y1) {
    int cw = x1 - x0, ch = y1 - y0;
    if (cw <= 0 || ch <= 0) return NULL;
    uint8_t *dst = (uint8_t *)malloc((size_t)cw * (size_t)ch);
    if (!dst) return NULL;
    for (int y = 0; y < ch; y++) {
        memcpy(dst + (size_t)y * (size_t)cw, src + (size_t)(y0 + y) * (size_t)sw + (size_t)x0, (size_t)cw);
    }
    return dst;
}

typedef struct {
    int32_t *sw;
    int32_t *sh;
    int32_t *srot;
    int32_t *slay;
    int32_t *coff;
    uint8_t *cbuf;
    int64_t clen;
    int64_t ccap;
    int32_t *boff;
    int32_t *bsz;
    uint8_t *bbuf;
    int64_t blen;
    int64_t bcap;
    int32_t count;
    int32_t cap;
} kp_page_acc_t;

static void kp_page_acc_free(kp_page_acc_t *a) {
    free(a->sw); free(a->sh); free(a->srot); free(a->slay);
    free(a->coff); free(a->cbuf);
    free(a->boff); free(a->bsz); free(a->bbuf);
    memset(a, 0, sizeof(*a));
}

static int kp_page_acc_push(
    kp_page_acc_t *a,
    const uint8_t *canvas,
    int cw,
    int ch,
    int rot_mode,
    int layout_id,
    const kp_config_t *cfg,
    int render_blobs
) {
    if (a->count >= a->cap) {
        int ncap = (a->cap > 0) ? (a->cap * 2) : 8;
        int32_t *nsw = (int32_t *)realloc(a->sw, (size_t)ncap * sizeof(int32_t));
        int32_t *nsh = (int32_t *)realloc(a->sh, (size_t)ncap * sizeof(int32_t));
        int32_t *nsr = (int32_t *)realloc(a->srot, (size_t)ncap * sizeof(int32_t));
        int32_t *nsl = (int32_t *)realloc(a->slay, (size_t)ncap * sizeof(int32_t));
        int32_t *nco = (int32_t *)realloc(a->coff, (size_t)ncap * sizeof(int32_t));
        if (!nsw || !nsh || !nsr || !nsl || !nco) {
            if (nsw) a->sw = nsw;
            if (nsh) a->sh = nsh;
            if (nsr) a->srot = nsr;
            if (nsl) a->slay = nsl;
            if (nco) a->coff = nco;
            return -1;
        }
        a->sw = nsw; a->sh = nsh; a->srot = nsr; a->slay = nsl; a->coff = nco;
        if (render_blobs) {
            int32_t *nbo = (int32_t *)realloc(a->boff, (size_t)ncap * sizeof(int32_t));
            int32_t *nbs = (int32_t *)realloc(a->bsz, (size_t)ncap * sizeof(int32_t));
            if (!nbo || !nbs) {
                if (nbo) a->boff = nbo;
                if (nbs) a->bsz = nbs;
                return -1;
            }
            a->boff = nbo; a->bsz = nbs;
        }
        a->cap = ncap;
    }

    int64_t csz = (int64_t)cw * (int64_t)ch;
    if (csz < 0 || a->clen > (int64_t)INT32_MAX - csz) return -1;
    if (a->clen + csz > a->ccap) {
        int64_t need = a->clen + csz;
        int64_t ncap = (a->ccap > 0) ? a->ccap : csz;
        while (ncap < need) {
            if (ncap > (int64_t)(SIZE_MAX / 2u) || ncap > (int64_t)(INT32_MAX / 2)) { ncap = need; break; }
            ncap *= 2;
        }
        uint8_t *nb = (uint8_t *)realloc(a->cbuf, (size_t)ncap);
        if (!nb) return -1;
        a->cbuf = nb;
        a->ccap = ncap;
    }
    if (csz > 0) memcpy(a->cbuf + a->clen, canvas, (size_t)csz);
    a->sw[a->count] = (int32_t)cw;
    a->sh[a->count] = (int32_t)ch;
    a->srot[a->count] = (int32_t)rot_mode;
    a->slay[a->count] = (int32_t)layout_id;
    a->coff[a->count] = (int32_t)a->clen;
    a->clen += csz;

    if (render_blobs) {
        int tw = cfg->width, th = cfg->height;
        int64_t dsz = (cfg->bit_depth == 1)
            ? (int64_t)(((tw + 7) / 8) * th)
            : (int64_t)(tw * ((th + 7) / 8) * 2);
        int64_t bsz = 22LL + dsz;
        if (bsz <= 0 || bsz > (int64_t)INT32_MAX || a->blen > (int64_t)INT32_MAX - bsz) return -1;
        if (a->blen + bsz > a->bcap) {
            int64_t need = a->blen + bsz;
            int64_t ncap = (a->bcap > 0) ? a->bcap : bsz;
            while (ncap < need) {
                if (ncap > (int64_t)(SIZE_MAX / 2u) || ncap > (int64_t)(INT32_MAX / 2)) { ncap = need; break; }
                ncap *= 2;
            }
            uint8_t *nb = (uint8_t *)realloc(a->bbuf, (size_t)ncap);
            if (!nb) return -1;
            a->bbuf = nb;
            a->bcap = ncap;
        }
        const float *lv = cfg->has_xth_levels ? cfg->xth_levels : NULL;
        int lrot = (cfg->landscape_rotation == 2) ? 2 : 1;
        int nwr = kp_render_canvas_to_page_u8(
            canvas, cw, ch, tw, th, cfg->bit_depth, cfg->dither_mode,
            cfg->gamma, cfg->dither_strength, cfg->threshold, lv, lrot,
            a->bbuf + a->blen, (int)bsz
        );
        if (nwr != (int)bsz) return -1;
        a->boff[a->count] = (int32_t)a->blen;
        a->bsz[a->count] = (int32_t)bsz;
        a->blen += bsz;
    }

    a->count++;
    return 0;
}

static int kp_single_region_compose(
    const uint8_t *gray, int gw, int gh, int x0, int y0, int x1, int y1,
    float scale, int layout_id, int rtl, int target_w, int target_h,
    int bg, int bottom_reserve, const int insets4[4], int descreen, uint8_t *out_canvas
) {
    kp_region_t reg;
    memset(&reg, 0, sizeof(reg));
    reg.x0 = (int32_t)x0; reg.y0 = (int32_t)y0; reg.x1 = (int32_t)x1; reg.y1 = (int32_t)y1;
    reg.mask_offset = -1;
    kp_region_list_t lst;
    memset(&lst, 0, sizeof(lst));
    lst.regions = &reg;
    lst.count = 1;
    return kp_compose_screen_u8(
        gray, gw, gh, &lst, 0, 1, &scale, layout_id, rtl,
        target_w, target_h, 0, bg, bottom_reserve, insets4, descreen, out_canvas
    );
}

static int kp_emit_whole_fallback(
    kp_page_acc_t *acc,
    const kp_config_t *cfg,
    int render_blobs,
    const uint8_t *cur_bp,
    int cur_bw,
    int cur_bh,
    int bg_v,
    int n_notes,
    const uint8_t *pre_note_cur,
    int hw,
    int hh,
    int vis_w,
    int pack_h,
    int footer_res,
    const int eff_ins[4],
    uint8_t *cv
) {
    const uint8_t *wp_src = cur_bp;
    int wp_w = cur_bw, wp_h = cur_bh, wp_bg = bg_v;
    uint8_t *wp_trim = NULL, *wp_norm = NULL;
    if (n_notes > 0 && pre_note_cur) {
        int ptb[4] = {0, 0, hw, hh};
        const uint8_t *pcur = pre_note_cur;
        int pw0 = hw, ph0 = hh;
        if (trim_margins_box_u8(pre_note_cur, hw, hh, 1.5f, cfg->margin_pad, ptb) == 1) {
            wp_trim = kp_crop_copy_u8(pre_note_cur, hw, ptb[0], ptb[1], ptb[2], ptb[3]);
            if (wp_trim) { pcur = wp_trim; pw0 = ptb[2] - ptb[0]; ph0 = ptb[3] - ptb[1]; }
        }
        wp_norm = (uint8_t *)malloc((size_t)pw0 * (size_t)ph0);
        if (wp_norm && normalize_levels_u8(pcur, wp_norm, pw0, ph0) == 1) wp_src = wp_norm;
        else wp_src = pcur;
        wp_w = pw0; wp_h = ph0;
        wp_bg = infer_canvas_bg_u8(wp_src, wp_w, wp_h);
    }
    float bsc = (float)kp_min_d((double)vis_w / (double)kp_max_i(1, wp_w), (double)pack_h / (double)kp_max_i(1, wp_h));
    int rc = kp_single_region_compose(
        wp_src, wp_w, wp_h, 0, 0, wp_w, wp_h, bsc, 0, cfg->rtl,
        cfg->width, cfg->height, wp_bg, footer_res, eff_ins, cfg->descreen_halftones, cv
    );
    free(wp_norm);
    free(wp_trim);
    if (rc != 0) return -1;
    return kp_page_acc_push(acc, cv, cfg->width, cfg->height, 0, 0, cfg, render_blobs);
}

static int kp_pack_with_typo(
    const uint8_t *bp, int bw, int bh, const kp_region_list_t *rlist,
    const kp_config_t *cfg, int vis_w, int pack_h,
    int *out_starts, int *out_counts, int *out_layouts, float *out_scales
) {
    int n = rlist->count;
    if (n <= 0) return 0;
    int *boxes = (int *)malloc((size_t)n * 4u * sizeof(int));
    if (!boxes) return -1;
    for (int i = 0; i < n; i++) {
        boxes[i * 4 + 0] = (int)rlist->regions[i].x0;
        boxes[i * 4 + 1] = (int)rlist->regions[i].y0;
        boxes[i * 4 + 2] = (int)rlist->regions[i].x1;
        boxes[i * 4 + 3] = (int)rlist->regions[i].y1;
    }
    float *min_sc = NULL;
    if (cfg->typography_aware_pack && n >= 2) {
        min_sc = (float *)malloc((size_t)n * sizeof(float));
        if (!min_sc) { free(boxes); return -1; }
        double base_sc = kp_min_d((double)vis_w / (double)kp_max_i(1, bw), (double)pack_h / (double)kp_max_i(1, bh));
        double max_z = kp_max_d(base_sc * (double)cfg->max_zoom, (double)vis_w / (double)kp_max_i(1, bw));
        if (estimate_panel_min_scales_c(bp, bw, bh, boxes, n, (float)base_sc, (float)max_z, 9.5f, min_sc) != 0) {
            free(min_sc); free(boxes); return -1;
        }
    }
    int n_scr = pack_upright_dp_c(
        boxes, n, bw, bh, cfg->rtl, vis_w, pack_h,
        cfg->target_zoom, cfg->max_zoom, cfg->min_solo_ratio, cfg->panel_gap,
        min_sc, out_starts, out_counts, out_layouts, out_scales
    );
    free(min_sc);
    free(boxes);
    return n_scr;
}

KP_API void kp_page_result_free(kp_page_result_t *res) {
    if (!res) return;
    free(res->screen_w);
    free(res->screen_h);
    free(res->screen_rot);
    free(res->screen_layout);
    free(res->canvas_offsets);
    free(res->canvases_u8);
    free(res->blob_offsets);
    free(res->blob_sizes);
    free(res->blobs_u8);
    memset(res, 0, sizeof(*res));
}

KP_API int kp_process_page_with_detector_u8(
    const uint8_t *raw_gray,
    int w,
    int h,
    const kp_config_t *cfg,
    int is_cover,
    int render_blobs,
    kp_region_detector_fn detector_fn,
    void *detector_ctx,
    kp_page_result_t *out_res
) {
    if (!raw_gray || !cfg || !out_res || !valid_dims(w, h) || !valid_dims(cfg->width, cfg->height)) return -1;
    memset(out_res, 0, sizeof(*out_res));

    int is_wide_input = ((double)w > (double)h * 1.15) ? 1 : 0;
    int spread_boxes[12];
    int n_halves = 1;
    if (cfg->spread_mode == 1 || !(cfg->split_spreads && is_wide_input)) {
        spread_boxes[0] = 0; spread_boxes[1] = 0; spread_boxes[2] = w; spread_boxes[3] = h;
        n_halves = 1;
    } else {
        int auto_rot = (cfg->spread_mode == 2) ? 1 : 0;
        n_halves = split_spread_boxes_u8(raw_gray, w, h, cfg->rtl, auto_rot, spread_boxes);
        if (n_halves <= 0) {
            spread_boxes[0] = 0; spread_boxes[1] = 0; spread_boxes[2] = w; spread_boxes[3] = h;
            n_halves = 1;
        }
    }
    int is_wide_unsplit = (is_wide_input && n_halves == 1) ? 1 : 0;

    int eff_ins[4] = {
        kp_clamp_i64_to_i((int64_t)cfg->bezel_insets[0] + (int64_t)cfg->status_bar_reserve_top, 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i(cfg->bezel_insets[1], 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i64_to_i((int64_t)cfg->bezel_insets[2] + (int64_t)cfg->status_bar_reserve_bottom, 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i(cfg->bezel_insets[3], 0, KOMAPRESS_MAX_DIM),
    };
    if ((int64_t)eff_ins[3] + (int64_t)eff_ins[1] >= (int64_t)cfg->width) {
        eff_ins[3] = 0; eff_ins[1] = 0;
    }
    if ((int64_t)eff_ins[0] + (int64_t)eff_ins[2] >= (int64_t)cfg->height) {
        eff_ins[0] = 0; eff_ins[2] = 0;
    }
    int vis_w = kp_clamp_i64_to_i((int64_t)cfg->width - (int64_t)eff_ins[3] - (int64_t)eff_ins[1], 1, cfg->width);
    int vis_h = kp_clamp_i64_to_i((int64_t)cfg->height - (int64_t)eff_ins[0] - (int64_t)eff_ins[2], 1, cfg->height);
    int base_footer_res = kp_footer_reserve_px(cfg->progress_bar, cfg->progress_bar_height, cfg->page_numbers, vis_h);

    kp_page_acc_t acc;
    memset(&acc, 0, sizeof(acc));
    int blanks_pruned = 0;
    int rc = 0;

    for (int hi = 0; hi < n_halves && rc == 0; hi++) {
        int half_is_cover = (is_cover && hi == 0) ? 1 : 0;
        int footer_res = (half_is_cover && cfg->progress_bar_skip_cover) ? 0 : base_footer_res;
        int pack_h = kp_max_i(1, vis_h - footer_res);
        int hx0 = spread_boxes[hi * 4 + 0];
        int hy0 = spread_boxes[hi * 4 + 1];
        int hx1 = spread_boxes[hi * 4 + 2];
        int hy1 = spread_boxes[hi * 4 + 3];
        int hw = hx1 - hx0, hh = hy1 - hy0;

        uint8_t *half_owned = NULL;
        const uint8_t *bp_raw = raw_gray;
        if (hx0 != 0 || hy0 != 0 || hx1 != w || hy1 != h) {
            half_owned = kp_crop_copy_u8(raw_gray, w, hx0, hy0, hx1, hy1);
            if (!half_owned) { rc = -1; break; }
            bp_raw = half_owned;
        }

        if (cfg->skip_blank_pages && is_blank_page_u8(bp_raw, hw, hh) == 1) {
            blanks_pruned++;
            free(half_owned);
            continue;
        }

        /* Preprocess: folio prune -> flat-field -> margin trim -> auto-levels */
        uint8_t *pruned_owned = NULL;
        const uint8_t *cur = bp_raw;
        if (cfg->prune_page_numbers) {
            uint8_t *tmp = (uint8_t *)malloc((size_t)hw * (size_t)hh);
            if (!tmp) { free(half_owned); rc = -1; break; }
            int prc = prune_page_numbers_u8(cur, tmp, hw, hh);
            if (prc == 1) {
                pruned_owned = tmp;
                cur = tmp;
                free(half_owned);
                half_owned = NULL;
            } else {
                free(tmp);
            }
        }

        uint8_t *ff_owned = NULL;
        if (cfg->flat_field_illumination && hw >= 64 && hh >= 64) {
            uint8_t *tmp = (uint8_t *)malloc((size_t)hw * (size_t)hh);
            if (!tmp) { free(pruned_owned); free(half_owned); rc = -1; break; }
            int frc = flat_field_spine_u8(cur, tmp, hw, hh);
            if (frc == 1) {
                ff_owned = tmp;
                cur = tmp;
                free(pruned_owned); pruned_owned = NULL;
                free(half_owned); half_owned = NULL;
            } else {
                free(tmp);
            }
        }

        /* Extract confirmed 90-degree rotated outer-margin footnotes in smart_panels mode
         * (skipped on covers so cover art is untouched; reverted if page stays whole-page). */
        const uint8_t *pre_note_cur = cur;
        uint8_t *note_clean_owned = NULL;
        int notes6[4 * 6];
        int n_notes = 0;
        if (cfg->layout_mode == 0 && !(cfg->keep_cover_upright && half_is_cover)
            && !(cfg->spread_mode == 2 && is_wide_unsplit && cfg->width < cfg->height && (double)hw > (double)hh * 1.15)) {
            uint8_t *tmp = (uint8_t *)malloc((size_t)hw * (size_t)hh);
            if (!tmp) { free(ff_owned); free(pruned_owned); free(half_owned); rc = -1; break; }
            int mrc = kp_extract_margin_notes_u8(cur, tmp, hw, hh, notes6, 4);
            if (mrc > 0) {
                n_notes = mrc;
                note_clean_owned = tmp;
                cur = tmp;
            } else {
                free(tmp);
            }
        }

        int tbox[4] = {0, 0, hw, hh};
        int trc = trim_margins_box_u8(cur, hw, hh, 1.5f, cfg->margin_pad, tbox);
        uint8_t *trim_owned = NULL;
        int bw = hw, bh = hh;
        if (trc == 1) {
            trim_owned = kp_crop_copy_u8(cur, hw, tbox[0], tbox[1], tbox[2], tbox[3]);
            if (!trim_owned) {
                free(note_clean_owned); free(ff_owned); free(pruned_owned); free(half_owned);
                rc = -1; break;
            }
            cur = trim_owned;
            bw = tbox[2] - tbox[0];
            bh = tbox[3] - tbox[1];
        }

        uint8_t *norm_owned = (uint8_t *)malloc((size_t)bw * (size_t)bh);
        if (!norm_owned) {
            free(trim_owned); free(note_clean_owned); free(ff_owned); free(pruned_owned); free(half_owned);
            rc = -1; break;
        }
        int nrc = normalize_levels_u8(cur, norm_owned, bw, bh);
        const uint8_t *bp = (nrc == 1) ? norm_owned : cur;
        if (nrc == 1) {
            free(trim_owned); trim_owned = NULL;
            free(note_clean_owned); note_clean_owned = NULL;
            if (n_notes == 0) {
                free(ff_owned); ff_owned = NULL;
                free(pruned_owned); pruned_owned = NULL;
                free(half_owned); half_owned = NULL;
            }
        } else {
            free(norm_owned); norm_owned = NULL;
            if (trim_owned) {
                free(note_clean_owned); note_clean_owned = NULL;
                if (n_notes == 0) {
                    free(ff_owned); ff_owned = NULL;
                    free(pruned_owned); pruned_owned = NULL;
                    free(half_owned); half_owned = NULL;
                }
            }
        }

        if (cfg->skip_blank_pages && is_blank_page_u8(bp, bw, bh) == 1) {
            blanks_pruned++;
            free(norm_owned); free(trim_owned); free(note_clean_owned); free(ff_owned); free(pruned_owned); free(half_owned);
            continue;
        }

        /* 1. Auto-rotate unsplit double-page spread */
        if (cfg->spread_mode == 2 && is_wide_unsplit && !(cfg->keep_cover_upright && half_is_cover)
            && cfg->width < cfg->height && (double)bw > (double)bh * 1.15) {
            int land_w = cfg->height, land_h = cfg->width;
            int l_rot = (cfg->landscape_rotation == 2) ? 2 : 1;
            int l_ins[4];
            kp_rotate_insets_for_landscape(eff_ins, l_rot, l_ins);
            int l_vw = kp_clamp_i64_to_i((int64_t)land_w - (int64_t)l_ins[3] - (int64_t)l_ins[1], 1, land_w);
            int l_vh = kp_clamp_i64_to_i((int64_t)land_h - (int64_t)l_ins[0] - (int64_t)l_ins[2], 1, land_h);
            int l_res = kp_footer_reserve_px(cfg->progress_bar, cfg->progress_bar_height, cfg->page_numbers, l_vh);
            int bg_v = infer_canvas_bg_u8(bp, bw, bh);
            float sc = (float)kp_min_d((double)l_vw / (double)kp_max_i(1, bw), (double)kp_max_i(1, l_vh - l_res) / (double)kp_max_i(1, bh));
            uint8_t *cv = (uint8_t *)malloc((size_t)land_w * (size_t)land_h);
            if (!cv || kp_single_region_compose(bp, bw, bh, 0, 0, bw, bh, sc, 0, cfg->rtl, land_w, land_h, bg_v, l_res, l_ins, cfg->descreen_halftones, cv) != 0
                || kp_page_acc_push(&acc, cv, land_w, land_h, l_rot, 0, cfg, render_blobs) != 0) {
                rc = -1;
            }
            free(cv);
        } else if (cfg->layout_mode == 0) {
            /* 2. Smart Panels + DP + Auto-Deskew */
            kp_region_list_t rlist;
            memset(&rlist, 0, sizeof(rlist));
            int bg_v = infer_canvas_bg_u8(bp, bw, bh);
            int det_rc = detector_fn
                ? detector_fn(bp, bw, bh, cfg->rtl, vis_w, pack_h, cfg->diagonal_panels, cfg->split_wide_panels, detector_ctx, &rlist, &bg_v)
                : kp_split_clean_gutters_u8(bp, bw, bh, bg_v, cfg->rtl, &rlist);
            if (det_rc != 0) {
                rc = -1;
            } else {
                int n_reg = rlist.count;
                int cap_n = kp_max_i(1, n_reg);
                int *sc_st = (int *)malloc((size_t)cap_n * sizeof(int));
                int *sc_ct = (int *)malloc((size_t)cap_n * sizeof(int));
                int *sc_ly = (int *)malloc((size_t)cap_n * sizeof(int));
                float *p_sc = (float *)malloc((size_t)cap_n * sizeof(float));
                if (!sc_st || !sc_ct || !sc_ly || !p_sc) {
                    rc = -1;
                } else {
                    int n_scr = kp_pack_with_typo(bp, bw, bh, &rlist, cfg, vis_w, pack_h, sc_st, sc_ct, sc_ly, p_sc);
                    if (n_scr < 0) rc = -1;

                    uint8_t *deskew_bp = NULL;
                    int cur_bw = bw, cur_bh = bh;
                    const uint8_t *cur_bp = bp;

                    if (rc == 0 && cfg->auto_deskew && n_scr == 0) {
                        double ang = 0.0;
                        if (estimate_skew_angle_u8(bp, bw, bh, &ang) == 0 && ang != 0.0) {
                            int b_fill = kp_border_ring_median(bp, bw, bh);
                            double rad = ang * KP_DEG2RAD;
                            double ca = kp_cos_d(rad), sa = kp_sin_d(rad);
                            int dw = kp_max_i(1, (int)kp_ceil_d(kp_abs_d((double)bw * ca) + kp_abs_d((double)bh * sa)));
                            int dh = kp_max_i(1, (int)kp_ceil_d(kp_abs_d((double)bw * sa) + kp_abs_d((double)bh * ca)));
                            uint8_t *rot_raw = (uint8_t *)malloc((size_t)dw * (size_t)dh);
                            if (rot_raw && rotate_small_angle_u8(bp, bw, bh, rot_raw, dw, dh, (float)ca, (float)sa, b_fill) == 0) {
                                int rot_pad = (bg_v == 0) ? kp_max_i(cfg->margin_pad, kp_round_half_even_d(0.025 * (double)kp_min_i(dw, dh))) : cfg->margin_pad;
                                int rtb[4] = {0, 0, dw, dh};
                                uint8_t *rot = rot_raw;
                                int rw = dw, rh = dh;
                                if (trim_margins_box_u8(rot_raw, dw, dh, 1.5f, rot_pad, rtb) == 1) {
                                    uint8_t *rt = kp_crop_copy_u8(rot_raw, dw, rtb[0], rtb[1], rtb[2], rtb[3]);
                                    if (rt) {
                                        free(rot_raw);
                                        rot = rt;
                                        rw = rtb[2] - rtb[0];
                                        rh = rtb[3] - rtb[1];
                                    }
                                }
                                kp_region_list_t rrlist;
                                memset(&rrlist, 0, sizeof(rrlist));
                                int r_bg = infer_canvas_bg_u8(rot, rw, rh);
                                int rdet_rc = detector_fn
                                    ? detector_fn(rot, rw, rh, cfg->rtl, vis_w, pack_h, cfg->diagonal_panels, cfg->split_wide_panels, detector_ctx, &rrlist, &r_bg)
                                    : kp_split_clean_gutters_u8(rot, rw, rh, r_bg, cfg->rtl, &rrlist);
                                if (rdet_rc == 0) {
                                    if (rrlist.count >= kp_max_i(3, n_reg + 2)) {
                                        int rn = rrlist.count;
                                        int *rst = (int *)malloc((size_t)rn * sizeof(int));
                                        int *rct = (int *)malloc((size_t)rn * sizeof(int));
                                        int *rly = (int *)malloc((size_t)rn * sizeof(int));
                                        float *rsc = (float *)malloc((size_t)rn * sizeof(float));
                                        if (rst && rct && rly && rsc) {
                                            int rn_scr = kp_pack_with_typo(rot, rw, rh, &rrlist, cfg, vis_w, pack_h, rst, rct, rly, rsc);
                                            if (rn_scr >= 2) {
                                                kp_region_list_free(&rlist);
                                                rlist = rrlist;
                                                memset(&rrlist, 0, sizeof(rrlist));
                                                free(sc_st); free(sc_ct); free(sc_ly); free(p_sc);
                                                sc_st = rst; sc_ct = rct; sc_ly = rly; p_sc = rsc;
                                                n_scr = rn_scr;
                                                bg_v = r_bg;
                                                deskew_bp = rot;
                                                rot = NULL;
                                                cur_bp = deskew_bp;
                                                cur_bw = rw;
                                                cur_bh = rh;
                                            } else {
                                                free(rst); free(rct); free(rly); free(rsc);
                                            }
                                        } else {
                                            free(rst); free(rct); free(rly); free(rsc);
                                        }
                                    }
                                    kp_region_list_free(&rrlist);
                                }
                                free(rot);
                            } else {
                                free(rot_raw);
                            }
                        }
                    }

                    if (rc == 0) {
                        uint8_t *cv = (uint8_t *)malloc((size_t)cfg->width * (size_t)cfg->height);
                        if (!cv) {
                            rc = -1;
                        } else if (n_scr == 0) {
                            if (kp_emit_whole_fallback(
                                    &acc, cfg, render_blobs, cur_bp, cur_bw, cur_bh, bg_v,
                                    n_notes, pre_note_cur, hw, hh, vis_w, pack_h, footer_res, eff_ins, cv) != 0) {
                                rc = -1;
                            }
                        } else {
                            /* Place each extracted outer-margin note immediately after the last screen
                             * whose panels vertically overlap the note's original page vertical span. */
                            int note_after[4];
                            for (int ni = 0; ni < n_notes; ni++) {
                                int ny0 = notes6[ni * 6 + 1] - tbox[1];
                                int ny1 = notes6[ni * 6 + 3] - tbox[1];
                                int best_s = n_scr - 1;
                                int any_ov = 0;
                                for (int s = 0; s < n_scr; s++) {
                                    int hit = 0;
                                    for (int j = 0; j < sc_ct[s]; j++) {
                                        const kp_region_t *rg = &rlist.regions[sc_st[s] + j];
                                        if ((int)rg->y1 >= ny0 && (int)rg->y0 <= ny1) { hit = 1; break; }
                                    }
                                    if (hit) { best_s = s; any_ov = 1; }
                                }
                                note_after[ni] = any_ov ? best_s : (n_scr - 1);
                            }
                            for (int s = 0; s < n_scr && rc == 0; s++) {
                                if (kp_compose_screen_u8(
                                        cur_bp, cur_bw, cur_bh, &rlist, sc_st[s], sc_ct[s],
                                        p_sc + sc_st[s], sc_ly[s], cfg->rtl, cfg->width, cfg->height,
                                        cfg->panel_gap, bg_v, footer_res, eff_ins, cfg->descreen_halftones, cv) != 0
                                    || kp_page_acc_push(&acc, cv, cfg->width, cfg->height, 0, sc_ly[s], cfg, render_blobs) != 0) {
                                    rc = -1;
                                    break;
                                }
                                for (int ni = 0; ni < n_notes && rc == 0; ni++) {
                                    if (note_after[ni] != s) continue;
                                    if (kp_compose_margin_note_screen_u8(
                                            pre_note_cur, hw, hh,
                                            notes6[ni * 6 + 0], notes6[ni * 6 + 1],
                                            notes6[ni * 6 + 2], notes6[ni * 6 + 3],
                                            notes6[ni * 6 + 5],
                                            cfg->width, cfg->height, bg_v, footer_res, eff_ins, cv) != 0
                                        || kp_page_acc_push(&acc, cv, cfg->width, cfg->height, 0, 1, cfg, render_blobs) != 0) {
                                        rc = -1;
                                    }
                                }
                            }
                        }
                        free(cv);
                    }
                    free(deskew_bp);
                }
                free(sc_st); free(sc_ct); free(sc_ly); free(p_sc);
                kp_region_list_free(&rlist);
            }
        } else if (cfg->layout_mode == 1 && !(cfg->keep_cover_upright && half_is_cover)) {
            /* 3. Landscape Halves */
            int is_port = (cfg->width < cfg->height) ? 1 : 0;
            int land_w = is_port ? cfg->height : cfg->width;
            int land_h = is_port ? cfg->width : cfg->height;
            int l_rot = is_port ? ((cfg->landscape_rotation == 2) ? 2 : 1) : 0;
            int l_ins[4];
            kp_rotate_insets_for_landscape(eff_ins, l_rot, l_ins);
            int l_vw = kp_clamp_i64_to_i((int64_t)land_w - (int64_t)l_ins[3] - (int64_t)l_ins[1], 1, land_w);
            int l_vh = kp_clamp_i64_to_i((int64_t)land_h - (int64_t)l_ins[0] - (int64_t)l_ins[2], 1, land_h);
            int l_res = kp_footer_reserve_px(cfg->progress_bar, cfg->progress_bar_height, cfg->page_numbers, l_vh);
            int l_ph = kp_max_i(1, l_vh - l_res);
            int sboxes[24 * 4];
            int ns = kp_smart_split_landscape_halves_u8(bp, bw, bh, cfg->margin_pad, sboxes, 24);
            if (ns <= 0) {
                rc = -1;
            } else {
                uint8_t *cv = (uint8_t *)malloc((size_t)land_w * (size_t)land_h);
                if (!cv) {
                    rc = -1;
                } else {
                    for (int si = 0; si < ns && rc == 0; si++) {
                        int sx0 = sboxes[si * 4 + 0], sy0 = sboxes[si * 4 + 1];
                        int sx1 = sboxes[si * 4 + 2], sy1 = sboxes[si * 4 + 3];
                        int sw_s = sx1 - sx0, sh_s = sy1 - sy0;
                        uint8_t *sl = kp_crop_copy_u8(bp, bw, sx0, sy0, sx1, sy1);
                        if (!sl) { rc = -1; break; }
                        int s_bg = infer_canvas_bg_u8(sl, sw_s, sh_s);
                        float sc = (float)kp_min_d((double)l_vw / (double)kp_max_i(1, sw_s), (double)l_ph / (double)kp_max_i(1, sh_s));
                        if (kp_single_region_compose(sl, sw_s, sh_s, 0, 0, sw_s, sh_s, sc, 0, cfg->rtl, land_w, land_h, s_bg, l_res, l_ins, cfg->descreen_halftones, cv) != 0
                            || kp_page_acc_push(&acc, cv, land_w, land_h, l_rot, 0, cfg, render_blobs) != 0) {
                            rc = -1;
                        }
                        free(sl);
                    }
                    free(cv);
                }
            }
        } else {
            /* 4. Whole Page */
            int bg_v = infer_canvas_bg_u8(bp, bw, bh);
            float sc = (float)kp_min_d((double)vis_w / (double)kp_max_i(1, bw), (double)pack_h / (double)kp_max_i(1, bh));
            uint8_t *cv = (uint8_t *)malloc((size_t)cfg->width * (size_t)cfg->height);
            if (!cv || kp_single_region_compose(bp, bw, bh, 0, 0, bw, bh, sc, 0, cfg->rtl, cfg->width, cfg->height, bg_v, footer_res, eff_ins, cfg->descreen_halftones, cv) != 0
                || kp_page_acc_push(&acc, cv, cfg->width, cfg->height, 0, 0, cfg, render_blobs) != 0) {
                rc = -1;
            }
            free(cv);
        }

        free(norm_owned); free(trim_owned); free(note_clean_owned); free(ff_owned); free(pruned_owned); free(half_owned);
    }

    if (rc != 0) {
        kp_page_acc_free(&acc);
        return -1;
    }
    out_res->n_screens = acc.count;
    out_res->n_halves = (int32_t)n_halves;
    out_res->n_blanks_pruned = (int32_t)blanks_pruned;
    out_res->screen_w = acc.sw;
    out_res->screen_h = acc.sh;
    out_res->screen_rot = acc.srot;
    out_res->screen_layout = acc.slay;
    out_res->canvas_offsets = acc.coff;
    out_res->canvases_u8 = acc.cbuf;
    out_res->canvases_len = acc.clen;
    out_res->blob_offsets = acc.boff;
    out_res->blob_sizes = acc.bsz;
    out_res->blobs_u8 = acc.bbuf;
    out_res->blobs_len = acc.blen;
    return 0;
}

KP_API int kp_process_page_u8(
    const uint8_t *raw_gray,
    int w,
    int h,
    const kp_config_t *cfg,
    int is_cover,
    int render_blobs,
    kp_page_result_t *out_res
) {
    return kp_process_page_with_detector_u8(raw_gray, w, h, cfg, is_cover, render_blobs, NULL, NULL, out_res);
}
