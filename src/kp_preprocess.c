#include "kp_internal.h"

/* =========================================================================
 * L2 Page Preprocessing: 90-deg Rotate, Skew Estimation, Spread Splitting,
 * Speech-Bubble Fold Avoidance, and 2D-CC Print Folio Pruning.
 * ========================================================================= */

KP_API int rotate_u8_90(const uint8_t *src, int w, int h, int dir, uint8_t *dst) {
    if (!src || !dst || !valid_dims(w, h) || dir < 0 || dir > 2) return -1;
    if (dir == 0) {
        if (dst != src) memcpy(dst, src, (size_t)w * (size_t)h);
        return 0;
    }
    int nw = h;
    int nh = w;
    if (dir == 1) {
        /* 90 deg CW: (x, y) -> (h - 1 - y, x) */
        for (int y = 0; y < h; y++) {
            int dst_x = nw - 1 - y;
            const uint8_t *srow = src + (size_t)y * (size_t)w;
            for (int x = 0; x < w; x++) {
                dst[(size_t)x * (size_t)nw + (size_t)dst_x] = srow[x];
            }
        }
    } else {
        /* 90 deg CCW: (x, y) -> (y, w - 1 - x) */
        for (int y = 0; y < h; y++) {
            const uint8_t *srow = src + (size_t)y * (size_t)w;
            for (int x = 0; x < w; x++) {
                dst[(size_t)(nh - 1 - x) * (size_t)nw + (size_t)y] = srow[x];
            }
        }
    }
    return 0;
}

/* Pillow-compatible separable area-scaled triangle (BILINEAR) resampler for fast skew estimation. */
static int kp_resize_triangle_u8(const uint8_t *src, int sw, int sh, uint8_t *dst, int dw, int dh) {
    int *xb = (int *)malloc((size_t)dw * 2u * sizeof(int));
    int *yb = (int *)malloc((size_t)dh * 2u * sizeof(int));
    if (!xb || !yb) {
        free(xb); free(yb);
        return -1;
    }
    double sx = (double)sw / (double)dw;
    double fx = (sx > 1.0) ? sx : 1.0;
    int kx = (int)kp_ceil_d(fx) * 2 + 1;
    double sy = (double)sh / (double)dh;
    double fy = (sy > 1.0) ? sy : 1.0;
    int ky = (int)kp_ceil_d(fy) * 2 + 1;

    int16_t *xk = (int16_t *)calloc((size_t)dw * (size_t)kx, sizeof(int16_t));
    int16_t *yk = (int16_t *)calloc((size_t)dh * (size_t)ky, sizeof(int16_t));
    double *tmpw = (double *)malloc((size_t)kp_max_i(kx, ky) * sizeof(double));
    uint8_t *inter = (uint8_t *)malloc((size_t)sh * (size_t)dw);
    if (!xk || !yk || !tmpw || !inter) {
        free(xb); free(yb); free(xk); free(yk); free(tmpw); free(inter);
        return -1;
    }

    for (int i = 0; i < dw; i++) {
        double center = ((double)i + 0.5) * sx;
        int xmin = (int)(center - fx + 0.5);
        int xmax = (int)(center + fx + 0.5);
        if (xmin < 0) xmin = 0;
        if (xmax > sw) xmax = sw;
        int cnt = xmax - xmin;
        double ww = 0.0;
        for (int j = 0; j < cnt; j++) {
            double d = kp_abs_d(((double)(xmin + j) + 0.5 - center) / fx);
            double wv = (d < 1.0) ? (1.0 - d) : 0.0;
            tmpw[j] = wv;
            ww += wv;
        }
        xb[i * 2] = xmin;
        xb[i * 2 + 1] = cnt;
        int16_t *krow = xk + (size_t)i * (size_t)kx;
        double inv = (ww > 0.0) ? (16384.0 / ww) : 0.0;
        for (int j = 0; j < cnt; j++) {
            krow[j] = (int16_t)kp_round_half_even_d(tmpw[j] * inv);
        }
    }

    for (int i = 0; i < dh; i++) {
        double center = ((double)i + 0.5) * sy;
        int ymin = (int)(center - fy + 0.5);
        int ymax = (int)(center + fy + 0.5);
        if (ymin < 0) ymin = 0;
        if (ymax > sh) ymax = sh;
        int cnt = ymax - ymin;
        double ww = 0.0;
        for (int j = 0; j < cnt; j++) {
            double d = kp_abs_d(((double)(ymin + j) + 0.5 - center) / fy);
            double wv = (d < 1.0) ? (1.0 - d) : 0.0;
            tmpw[j] = wv;
            ww += wv;
        }
        yb[i * 2] = ymin;
        yb[i * 2 + 1] = cnt;
        int16_t *krow = yk + (size_t)i * (size_t)ky;
        double inv = (ww > 0.0) ? (16384.0 / ww) : 0.0;
        for (int j = 0; j < cnt; j++) {
            krow[j] = (int16_t)kp_round_half_even_d(tmpw[j] * inv);
        }
    }

    for (int y = 0; y < sh; y++) {
        const uint8_t *srow = src + (size_t)y * (size_t)sw;
        uint8_t *trow = inter + (size_t)y * (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int xmin = xb[x * 2];
            int cnt = xb[x * 2 + 1];
            const int16_t *krow = xk + (size_t)x * (size_t)kx;
            int32_t acc = 8192;
            for (int j = 0; j < cnt; j++) acc += (int32_t)srow[xmin + j] * (int32_t)krow[j];
            int32_t v = acc >> 14;
            trow[x] = (uint8_t)kp_clamp_i(v, 0, 255);
        }
    }
    for (int y = 0; y < dh; y++) {
        int ymin = yb[y * 2];
        int cnt = yb[y * 2 + 1];
        const int16_t *krow = yk + (size_t)y * (size_t)ky;
        uint8_t *drow = dst + (size_t)y * (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int32_t acc = 8192;
            for (int j = 0; j < cnt; j++) {
                acc += (int32_t)inter[(size_t)(ymin + j) * (size_t)dw + (size_t)x] * (int32_t)krow[j];
            }
            int32_t v = acc >> 14;
            drow[x] = (uint8_t)kp_clamp_i(v, 0, 255);
        }
    }

    free(xb); free(yb); free(xk); free(yk); free(tmpw); free(inter);
    return 0;
}

KP_API int estimate_skew_angle_u8(const uint8_t *gray, int w, int h, double *out_angle) {
    if (!gray || !out_angle || !valid_dims(w, h)) return -1;
    *out_angle = 0.0;
    if (w < 180 || h < 220 || (double)h < (double)w * 1.15 || (double)h > (double)w * 2.5) {
        return 0;
    }
    int tw = 320;
    int th = kp_max_i(1, kp_round_half_even_d((double)tw * (double)h / (double)w));
    uint8_t *sm = (uint8_t *)malloc((size_t)tw * (size_t)th);
    if (!sm) return -1;
    if (kp_resize_triangle_u8(gray, w, h, sm, tw, th) != 0) {
        free(sm);
        return -1;
    }

    kp_photometry_t ph;
    if (kp_analyze_photometry_u8(sm, tw, th, &ph) != 0) {
        free(sm);
        return -1;
    }
    int fill_bg = ph.bg_val;
    int did_canon = 0;
    /* Canonicalize downsampled image for yellowed newsprint / lifted-black scans so
     * skew_gutter_scores_u8 operates in page-relative luminance space. */
    if (ph.needs_lut || ph.plane_valid) {
        uint8_t *sm_canon = (uint8_t *)malloc((size_t)tw * (size_t)th);
        if (sm_canon) {
            if (kp_canonicalize_photometry_u8(sm, tw, th, &ph, sm_canon) == 1) {
                free(sm);
                sm = sm_canon;
                did_canon = 1;
            } else {
                free(sm_canon);
            }
        }
    }

    int64_t n_px = (int64_t)tw * (int64_t)th;
    int64_t content_cnt = 0;
    int dark_c_thr = did_canon ? 33 : (ph.l_ink + (ph.dyn_range * 13) / 100);
    int light_c_thr = did_canon ? 204 : (ph.l_ink + (ph.dyn_range * 80) / 100);
    if (fill_bg == 0) {
        for (int64_t i = 0; i < n_px; i++) content_cnt += ((int)sm[i] > dark_c_thr);
    } else {
        for (int64_t i = 0; i < n_px; i++) content_cnt += ((int)sm[i] < light_c_thr);
    }
    double content_frac = (double)content_cnt / (double)n_px;
    if (content_frac < 0.08 || content_frac > 0.94) {
        free(sm);
        return 0;
    }

    int y_lo = (int)(0.10 * (double)th);
    int y_hi = (int)(0.90 * (double)th);
    int base_score = 0;
    for (int y = y_lo; y < y_hi; y++) {
        const uint8_t *row = sm + (size_t)y * (size_t)tw;
        int c = 0;
        if (fill_bg == 0) {
            for (int x = 0; x < tw; x++) c += (row[x] > 32u);
        } else {
            for (int x = 0; x < tw; x++) c += (row[x] < 205u);
        }
        if ((double)c / (double)tw <= 0.015) base_score++;
    }

    static const int k_steps[16] = {-9, -8, -7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7, 8, 9};
    double coarse_ang[16];
    float cos_a[16], sin_a[16];
    int scores[16];
    for (int i = 0; i < 16; i++) {
        coarse_ang[i] = (double)k_steps[i] * 0.4;
        double rad = coarse_ang[i] * KP_DEG2RAD;
        cos_a[i] = (float)kp_cos_d(rad);
        sin_a[i] = (float)kp_sin_d(rad);
    }
    if (skew_gutter_scores_u8(sm, tw, th, y_lo, y_hi, fill_bg, cos_a, sin_a, 16, scores) != 0) {
        free(sm);
        return -1;
    }
    double best_ang = 0.0;
    int best_score = base_score;
    /* Exact D1-symmetric angle selection: mirror-paired tie breaks to 0.0 instead of negative bias */
    int tie_opposite = 0;
    for (int i = 0; i < 16; i++) {
        if (scores[i] > best_score) {
            best_score = scores[i];
            best_ang = coarse_ang[i];
            tie_opposite = 0;
        } else if (scores[i] == best_score && best_ang != 0.0) {
            double aa = kp_abs_d(coarse_ang[i]);
            double ba = kp_abs_d(best_ang);
            if (aa < ba - 1e-6) {
                best_ang = coarse_ang[i];
                tie_opposite = 0;
            } else if (kp_abs_d(aa - ba) <= 1e-6 && coarse_ang[i] == -best_ang) {
                tie_opposite = 1;
            }
        }
    }
    if (tie_opposite || best_ang == 0.0 || best_score <= base_score + 2) {
        free(sm);
        return 0;
    }

    static const double k_deltas[4] = {-0.2, -0.1, 0.1, 0.2};
    double fine_ang[4];
    float fcos[4], fsin[4];
    int fscores[4];
    for (int i = 0; i < 4; i++) {
        fine_ang[i] = (double)kp_round_half_even_d((best_ang + k_deltas[i]) * 100.0) / 100.0;
        double rad = fine_ang[i] * KP_DEG2RAD;
        fcos[i] = (float)kp_cos_d(rad);
        fsin[i] = (float)kp_sin_d(rad);
    }
    if (skew_gutter_scores_u8(sm, tw, th, y_lo, y_hi, fill_bg, fcos, fsin, 4, fscores) != 0) {
        free(sm);
        return -1;
    }
    double refined_ang = best_ang;
    int refined_score = best_score;
    double refined_abs = kp_abs_d(refined_ang);
    /* Exact D1-symmetric tie-break: coarse step is 0.5 deg, so all 5 fine candidates around
     * best_ang != 0 have strictly distinct |angle| magnitudes; pick smallest |angle| on score ties. */
    for (int i = 0; i < 4; i++) {
        double fa = kp_abs_d(fine_ang[i]);
        if (fscores[i] > refined_score
            || (fscores[i] == refined_score && fa < refined_abs - 1e-9)) {
            refined_score = fscores[i];
            refined_ang = fine_ang[i];
            refined_abs = fa;
        }
    }
    free(sm);

    int min_req = kp_round_half_even_d(2.2 * (double)kp_max_i(4, base_score));
    if (refined_score < base_score + 10 || refined_score < min_req) {
        return 0;
    }
    *out_angle = refined_ang;
    return 0;
}

/* =========================================================================
 * Spread Seam Finder & Speech-Bubble Fold Avoidance
 * ========================================================================= */

static inline int kp_bubble_flank_half(int w) {
    return kp_clamp_i(kp_round_half_even_d(0.012 * (double)w), 12, 32);
}

KP_API int find_best_vertical_seam_u8(
    const uint8_t *gray,
    int w,
    int h,
    double target_x,
    int lo,
    int hi,
    int *out_clean
) {
    if (!gray || !valid_dims(w, h) || !kp_is_finite_d(target_x)) {
        if (out_clean) *out_clean = 0;
        return -1;
    }
    double tx_clamped = kp_clamp_d(target_x, 0.0, (double)(w - 1));
    if (lo < 1) lo = 1;
    if (hi > w - 2) hi = w - 2;
    if (hi < lo) {
        if (out_clean) *out_clean = 0;
        return kp_round_half_even_d(tx_clamped);
    }
    int best_x = lo;
    double best_score = -1e30;
    double best_unif = 0.0;
    double inv_h = 1.0 / (double)h;
    double inv_w = 1.0 / (double)w;

    for (int x = lo; x <= hi; x++) {
        int wc = 0, bc = 0;
        int64_t sum = 0, sum_sq = 0;
        for (int y = 0; y < h; y++) {
            uint8_t v = gray[(size_t)y * (size_t)w + (size_t)x];
            if (v >= 235u) wc++;
            if (v <= 25u) bc++;
            sum += (int64_t)v;
            sum_sq += (int64_t)v * (int64_t)v;
        }
        double wf = (double)wc * inv_h;
        double bf = (double)bc * inv_h;
        double mean = (double)sum * inv_h;
        double var = (double)sum_sq * inv_h - mean * mean;
        if (var < 0.0) var = 0.0;
        double col_std = kp_sqrt_d(var);
        double gray_smooth = (col_std < 14.0) ? kp_clamp_d(1.0 - 0.004 * col_std, 0.0, 1.0) : 0.0;
        double unif = kp_max_d(kp_max_d(wf, bf), gray_smooth);
        double score = unif - 0.8 * kp_abs_d((double)x - tx_clamped) * inv_w;
        if (score > best_score) {
            best_score = score;
            best_x = x;
            best_unif = unif;
        }
    }
    if (out_clean) *out_clean = (best_unif >= 0.90) ? 1 : 0;
    /* On continuous spreads with no uniform gutter (best_unif < 0.85), stay anchored at target_x
     * rather than drifting off-center into title text or artwork by chasing random pixel noise! */
    if (best_unif < 0.85) {
        return kp_clamp_i(kp_round_half_even_d(tx_clamped), lo, hi);
    }
    return best_x;
}

typedef struct {
    int i, j, lh;
    double tl, tr;
} kp_bline_t;

static int kp_win_has_horiz_lines(
    const uint8_t *ink_m,
    const uint8_t *bg_row,
    int sw,
    int rel_x,
    int min_flank,
    int y0,
    int y1,
    int min_lh,
    int max_lh,
    int max_gap
) {
    int wh = y1 - y0;
    if (wh <= 0) return 0;
    int bg_cnt = 0;
    for (int r = 0; r < wh; r++) bg_cnt += (bg_row[y0 + r] != 0);
    if ((double)bg_cnt / (double)wh < 0.12) return 0;

    int l_w = rel_x;
    int r_w = sw - rel_x - 1;
    if (l_w < min_flank || r_w < min_flank) return 0;

    kp_bline_t lines[128];
    int n_lines = 0;
    int r = 0;
    while (r < wh) {
        if (bg_row[y0 + r]) {
            r++;
            continue;
        }
        int rs = r;
        while (r < wh && !bg_row[y0 + r]) r++;
        int lh = r - rs;
        if (lh < min_lh || lh > max_lh) continue;
        int l_dark = 0, r_dark = 0;
        int l_tr = 0, r_tr = 0;
        int l_vr = 0, r_vr = 0;
        for (int rr = rs; rr < r; rr++) {
            const uint8_t *cur = ink_m + (size_t)(y0 + rr) * (size_t)sw;
            const uint8_t *prv = (rr > rs) ? (ink_m + (size_t)(y0 + rr - 1) * (size_t)sw) : NULL;
            for (int c = 0; c < l_w; c++) {
                uint8_t d = cur[c];
                l_dark += d;
                if (c > 0 && d != cur[c - 1]) l_tr++;
                if (prv && d != prv[c]) l_vr++;
            }
            for (int c = 0; c < r_w; c++) {
                int ci = rel_x + 1 + c;
                uint8_t d = cur[ci];
                r_dark += d;
                if (c > 0 && d != cur[ci - 1]) r_tr++;
                if (prv && d != prv[ci]) r_vr++;
            }
        }
        double ld = (double)l_dark / (double)(lh * l_w);
        double rd = (double)r_dark / (double)(lh * r_w);
        double tl = (l_w >= 2) ? ((double)l_tr / (double)(lh * (l_w - 1))) : 0.0;
        double tr = (r_w >= 2) ? ((double)r_tr / (double)(lh * (r_w - 1))) : 0.0;
        double vl = (lh >= 2) ? ((double)l_vr / (double)((lh - 1) * l_w)) : 0.0;
        double vr = (lh >= 2) ? ((double)r_vr / (double)((lh - 1) * r_w)) : 0.0;
        if (ld >= 0.14 && ld <= 0.65 && rd >= 0.14 && rd <= 0.65
            && tl >= 0.06 && tr >= 0.06 && vl >= 0.005 && vr >= 0.005) {
            if (n_lines < 128) {
                lines[n_lines].i = rs;
                lines[n_lines].j = r;
                lines[n_lines].lh = lh;
                lines[n_lines].tl = tl;
                lines[n_lines].tr = tr;
                n_lines++;
            }
        }
    }
    if (n_lines >= 3) {
        int min_h = lines[0].lh;
        int max_h = min_h;
        for (int k = 0; k < n_lines; k++) {
            if (lines[k].lh < min_h) min_h = lines[k].lh;
            if (lines[k].lh > max_h) max_h = lines[k].lh;
            if (k + 1 < n_lines) {
                int g = lines[k + 1].i - lines[k].j;
                if (g < 1 || g > max_gap) return 0;
            }
        }
        return ((double)max_h <= 2.3 * (double)min_h) ? 1 : 0;
    }
    if (n_lines == 2) {
        int gap = lines[1].i - lines[0].j;
        int min_h = kp_min_i(lines[0].lh, lines[1].lh);
        int max_h = kp_max_i(lines[0].lh, lines[1].lh);
        double min_t = kp_min_d(kp_min_d(lines[0].tl, lines[0].tr), kp_min_d(lines[1].tl, lines[1].tr));
        return (lines[0].i >= 2 && (wh - lines[1].j) >= 2 && gap >= 1 && gap <= max_gap
                && (double)max_h <= 1.8 * (double)min_h && min_t >= 0.08) ? 1 : 0;
    }
    return 0;
}

static int kp_win_has_tategaki(
    const uint8_t *ink_m,
    const uint8_t *bg_m,
    int sw,
    int rel_x,
    int y0,
    int y1,
    int min_lh,
    int max_lh,
    int max_gap
) {
    int wh = y1 - y0;
    if (wh <= 0 || sw <= 0 || sw > 128) return 0;
    uint8_t bg_col[128];
    int bg_col_cnt = 0;
    for (int c = 0; c < sw; c++) {
        int cnt = 0;
        for (int r = 0; r < wh; r++) cnt += (bg_m[(size_t)(y0 + r) * (size_t)sw + (size_t)c] != 0);
        bg_col[c] = (cnt >= wh - 1) ? 1u : 0u;
        bg_col_cnt += bg_col[c];
    }
    if ((double)bg_col_cnt / (double)sw < 0.12) return 0;

    int vc_i[64], vc_j[64], vc_w[64];
    int n_vc = 0;
    int c = 0;
    while (c < sw) {
        if (bg_col[c]) {
            c++;
            continue;
        }
        int ci = c;
        while (c < sw && !bg_col[c]) c++;
        int cj = c;
        int cw = cj - ci;
        if (cw < min_lh || cw > max_lh) continue;
        int ink_sum = 0, h_tr = 0, v_tr = 0;
        int n_glyphs = 0;
        int g_i[128], g_j[128];
        int in_g = 0, gs = 0;
        for (int r = 0; r < wh; r++) {
            const uint8_t *icur = ink_m + (size_t)(y0 + r) * (size_t)sw;
            const uint8_t *iprv = (r > 0) ? (ink_m + (size_t)(y0 + r - 1) * (size_t)sw) : NULL;
            const uint8_t *bcur = bg_m + (size_t)(y0 + r) * (size_t)sw;
            int all_bg = 1;
            for (int cc = ci; cc < cj; cc++) {
                if (!bcur[cc]) all_bg = 0;
                uint8_t d = icur[cc];
                ink_sum += d;
                if (cc > ci && d != icur[cc - 1]) h_tr++;
                if (iprv && d != iprv[cc]) v_tr++;
            }
            if (!all_bg) {
                if (!in_g) {
                    in_g = 1;
                    gs = r;
                }
            } else if (in_g) {
                int gh = r - gs;
                if (gh >= min_lh && gh <= max_lh && n_glyphs < 128) {
                    g_i[n_glyphs] = gs;
                    g_j[n_glyphs] = r;
                    n_glyphs++;
                }
                in_g = 0;
            }
        }
        if (in_g) {
            int gh = wh - gs;
            if (gh >= min_lh && gh <= max_lh && n_glyphs < 128) {
                g_i[n_glyphs] = gs;
                g_j[n_glyphs] = wh;
                n_glyphs++;
            }
        }
        double cd = (double)ink_sum / (double)(wh * cw);
        double cth = (cw >= 2) ? ((double)h_tr / (double)(wh * (cw - 1))) : 0.0;
        double ctv = (wh >= 2) ? ((double)v_tr / (double)((wh - 1) * cw)) : 0.0;
        if (cd >= 0.12 && cd <= 0.65 && cth >= 0.04 && ctv >= 0.04 && n_glyphs >= 2) {
            int min_gh = g_j[0] - g_i[0], max_gh = min_gh;
            for (int k = 1; k < n_glyphs; k++) {
                int gh = g_j[k] - g_i[k];
                if (gh < min_gh) min_gh = gh;
                if (gh > max_gh) max_gh = gh;
            }
            int ok = 0;
            if (n_glyphs >= 3 && (double)max_gh <= 2.5 * (double)min_gh) {
                ok = 1;
            } else if (n_glyphs == 2 && cth >= 0.06 && ctv >= 0.06
                       && (double)max_gh <= 1.8 * (double)min_gh
                       && (g_i[1] - g_j[0]) >= 1 && (g_i[1] - g_j[0]) <= max_gap) {
                ok = 1;
            }
            if (ok && n_vc < 64) {
                vc_i[n_vc] = ci;
                vc_j[n_vc] = cj;
                vc_w[n_vc] = cw;
                n_vc++;
            }
        }
    }
    for (int k = 0; k < n_vc; k++) {
        if (vc_i[k] < rel_x && vc_j[k] > rel_x + 1 && vc_i[k] > 0 && vc_j[k] < sw) return 1;
    }
    if (n_vc >= 2) {
        int has_l = 0, has_r = 0;
        int min_cw = vc_w[0], max_cw = vc_w[0];
        for (int k = 0; k < n_vc; k++) {
            if (vc_i[k] < rel_x) has_l = 1;
            if (vc_j[k] > rel_x + 1) has_r = 1;
            if (vc_w[k] < min_cw) min_cw = vc_w[k];
            if (vc_w[k] > max_cw) max_cw = vc_w[k];
        }
        if (has_l && has_r && (double)max_cw <= 2.3 * (double)min_cw) return 1;
    }
    return 0;
}

KP_API int col_slices_bubble_u8(const uint8_t *gray, int w, int h, int x) {
    if (!gray || !valid_dims(w, h) || x < 0 || x >= w) return 0;
    int half = kp_bubble_flank_half(w);
    int min_flank = kp_min_i(14, kp_max_i(8, half - 4));
    int x0 = kp_max_i(0, x - half);
    int x1 = kp_min_i(w, x + half + 1);
    int sw = x1 - x0;
    if (sw < 2 * min_flank + 1 || h < 60) return 0;
    int rel_x = x - x0;

    size_t n_strip = (size_t)h * (size_t)sw;
    uint8_t *dark = (uint8_t *)malloc(n_strip);
    uint8_t *bright = (uint8_t *)malloc(n_strip);
    uint8_t *wbg = (uint8_t *)malloc(n_strip);
    uint8_t *dbg = (uint8_t *)malloc(n_strip);
    uint8_t *wrow = (uint8_t *)malloc((size_t)h);
    uint8_t *drow = (uint8_t *)malloc((size_t)h);
    int *ps_w = (int *)malloc((size_t)(h + 1) * sizeof(int));
    int *ps_wm = (int *)malloc((size_t)(h + 1) * sizeof(int));
    int *ps_d = (int *)malloc((size_t)(h + 1) * sizeof(int));
    int *ps_dm = (int *)malloc((size_t)(h + 1) * sizeof(int));
    if (!dark || !bright || !wbg || !dbg || !wrow || !drow || !ps_w || !ps_wm || !ps_d || !ps_dm) {
        free(dark); free(bright); free(wbg); free(dbg); free(wrow); free(drow);
        free(ps_w); free(ps_wm); free(ps_d); free(ps_dm);
        return 0;
    }

    ps_w[0] = ps_wm[0] = ps_d[0] = ps_dm[0] = 0;
    for (int y = 0; y < h; y++) {
        const uint8_t *src = gray + (size_t)y * (size_t)w + (size_t)x0;
        size_t off = (size_t)y * (size_t)sw;
        int cw = 0, cwm = 0, cd = 0, cdm = 0;
        for (int c = 0; c < sw; c++) {
            uint8_t v = src[c];
            dark[off + (size_t)c] = (v < 140u) ? 1u : 0u;
            bright[off + (size_t)c] = (v > 175u) ? 1u : 0u;
            uint8_t is_w = (v >= 230u) ? 1u : 0u;
            uint8_t is_d = (v <= 45u) ? 1u : 0u;
            wbg[off + (size_t)c] = is_w;
            dbg[off + (size_t)c] = is_d;
            cw += is_w;
            if (v >= 140u && v < 228u) cwm++;
            cd += is_d;
            if (v > 45u && v <= 175u) cdm++;
        }
        wrow[y] = (cw >= sw - 1) ? 1u : 0u;
        drow[y] = (cd >= sw - 1) ? 1u : 0u;
        ps_w[y + 1] = ps_w[y] + cw;
        ps_wm[y + 1] = ps_wm[y] + cwm;
        ps_d[y + 1] = ps_d[y] + cd;
        ps_dm[y + 1] = ps_dm[y] + cdm;
    }

    double page_scale = kp_clamp_d(kp_max_d((double)h, (double)w * 0.5) / 1450.0, 0.5, 2.0);
    int min_lh = kp_max_i(4, kp_round_half_even_d(7.0 * kp_min_d(1.0, page_scale)));
    int max_lh = kp_max_i(38, kp_round_half_even_d(38.0 * page_scale));
    int max_gap = kp_max_i(26, kp_round_half_even_d(26.0 * page_scale));
    int win = kp_max_i(100, kp_min_i(h, kp_round_half_even_d(150.0 * kp_max_d(1.0, page_scale))));
    int win_small = kp_max_i(64, kp_min_i(h, kp_round_half_even_d(88.0 * kp_max_d(1.0, page_scale))));

    int wins[2] = {win, win_small};
    int n_wins = (win_small < win - 16) ? 2 : 1;
    int hit = 0;

    for (int wi = 0; wi < n_wins && !hit; wi++) {
        int cur_win = wins[wi];
        int cur_step = kp_max_i(16, cur_win / 5);
        int y_end = kp_max_i(1, h - cur_win + 1);
        for (int y0 = 0; y0 < y_end && !hit; y0 += cur_step) {
            int y1 = kp_min_i(h, y0 + cur_win);
            double area = (double)(y1 - y0) * (double)sw;
            double wf = (double)(ps_w[y1] - ps_w[y0]) / area;
            double wmf = (double)(ps_wm[y1] - ps_wm[y0]) / area;
            if (wf >= 0.48 && wmf <= 0.12) {
                if (kp_win_has_horiz_lines(dark, wrow, sw, rel_x, min_flank, y0, y1, min_lh, max_lh, max_gap)) {
                    hit = 1;
                    break;
                }
                if (wf >= 0.52 && wmf <= 0.08
                    && kp_win_has_tategaki(dark, wbg, sw, rel_x, y0, y1, min_lh, max_lh, max_gap)) {
                    hit = 1;
                    break;
                }
            }
            double df = (double)(ps_d[y1] - ps_d[y0]) / area;
            double dmf = (double)(ps_dm[y1] - ps_dm[y0]) / area;
            if (df >= 0.48 && dmf <= 0.12) {
                if (kp_win_has_horiz_lines(bright, drow, sw, rel_x, min_flank, y0, y1, min_lh, max_lh, max_gap)) {
                    hit = 1;
                    break;
                }
                if (df >= 0.52 && dmf <= 0.08
                    && kp_win_has_tategaki(bright, dbg, sw, rel_x, y0, y1, min_lh, max_lh, max_gap)) {
                    hit = 1;
                    break;
                }
            }
        }
    }

    free(dark); free(bright); free(wbg); free(dbg); free(wrow); free(drow);
    free(ps_w); free(ps_wm); free(ps_d); free(ps_dm);
    return hit;
}

static int kp_shift_is_clear(
    const uint8_t *gray, int w, int h, int p, int pad_clear, const int offsets[9], int8_t *cache
) {
    if (p - pad_clear < 0 || p + pad_clear >= w) return 0;
    for (int i = 0; i < 9; i++) {
        int x = p + offsets[i];
        if (x < 0 || x >= w) continue;
        if (cache[x] < 0) {
            cache[x] = (int8_t)col_slices_bubble_u8(gray, w, h, x);
        }
        if (cache[x] != 0) return 0;
    }
    return 1;
}

KP_API int shift_seam_off_bubble_u8(
    const uint8_t *gray,
    int w,
    int h,
    int mid,
    int lo_lim,
    int hi_lim,
    int rtl,
    int *out_shifted,
    int *out_clear
) {
    if (out_shifted) *out_shifted = 0;
    if (out_clear) *out_clear = 0;
    if (!gray || !valid_dims(w, h)) return mid;
    mid = kp_clamp_i(mid, 0, w - 1);
    lo_lim = kp_clamp_i(lo_lim, 0, w - 1);
    hi_lim = kp_clamp_i(hi_lim, 0, w - 1);

    int pad_clear = kp_bubble_flank_half(w) + 4;
    int q3 = (3 * pad_clear) / 4;
    int q2 = pad_clear / 2;
    int offsets[9] = {-pad_clear, -q3, -q2, -4, 0, 4, q2, q3, pad_clear};

    int8_t *cache = (int8_t *)malloc((size_t)w);
    if (!cache) return mid;
    memset(cache, -1, (size_t)w);

    if (kp_shift_is_clear(gray, w, h, mid, pad_clear, offsets, cache)) {
        free(cache);
        if (out_shifted) *out_shifted = 0;
        if (out_clear) *out_clear = 1;
        return mid;
    }

    if (hi_lim < lo_lim) {
        free(cache);
        return mid;
    }
    int max_r = kp_max_i(kp_max_i(0, mid - lo_lim), kp_max_i(0, hi_lim - mid));
    int res = mid;
    int shifted = 0;
    int clear = 0;
    for (int d = 6; d <= max_r; d += 6) {
        int first = rtl ? (mid + d) : (mid - d);
        int second = rtl ? (mid - d) : (mid + d);
        if (first >= lo_lim && first <= hi_lim && kp_shift_is_clear(gray, w, h, first, pad_clear, offsets, cache)) {
            res = first;
            shifted = 1;
            clear = 1;
            break;
        }
        if (second >= lo_lim && second <= hi_lim && kp_shift_is_clear(gray, w, h, second, pad_clear, offsets, cache)) {
            res = second;
            shifted = 1;
            clear = 1;
            break;
        }
    }
    free(cache);
    if (out_shifted) *out_shifted = shifted;
    if (out_clear) *out_clear = clear;
    return res;
}

static int kp_band_has_clean_seam(const uint8_t *gray, int w, int h, int x0, int x1_incl, int sub_med, int sub_tol) {
    if (x0 < 0) x0 = 0;
    if (x1_incl >= w) x1_incl = w - 1;
    if (x1_incl < x0 || h <= 0) return 0;
    /* Require a genuine contiguous page gutter (aligned with kp_audit_spread_seam_u8) rather than
     * a single 1px bright column inside a continuous double-page architectural drawing! */
    int min_thick = kp_max_i(3, kp_round_half_even_d(0.003 * (double)w));
    int run_w = 0, run_b = 0, run_s = 0;
    for (int x = x0; x <= x1_incl; x++) {
        int wc = 0, bc = 0, sc = 0;
        for (int y = 0; y < h; y++) {
            uint8_t v = gray[(size_t)y * (size_t)w + (size_t)x];
            if (v >= 235u) wc++;
            if (v <= 25u) bc++;
            if (sub_med >= 0 && kp_abs_i((int)v - sub_med) <= sub_tol) sc++;
        }
        double wf = (double)wc / (double)h;
        double bf = (double)bc / (double)h;
        double sf = (double)sc / (double)h;
        run_w = (wf >= 0.96) ? (run_w + 1) : 0;
        run_b = (bf >= 0.96) ? (run_b + 1) : 0;
        run_s = (sf >= 0.96) ? (run_s + 1) : 0;
        if (run_w >= min_thick || run_b >= min_thick || run_s >= min_thick) return 1;
    }
    return 0;
}

/* Find a nearby bubble-free seam column that avoids bisecting clustered text-like CCs on bright
 * ground (exact D1-symmetric search around `mid` / center when splitting continuous spreads). */
static int kp_shift_seam_off_text_ccs_u8(
    const uint8_t *gray, int w, int h, int mid, int lo_lim, int hi_lim, int rtl
) {
    if (!gray || w < 64 || h < 64) return mid;
    int cx0 = kp_max_i(0, lo_lim - (int)(0.04 * (double)w));
    int cx1 = kp_min_i(w, hi_lim + (int)(0.04 * (double)w));
    int sw = cx1 - cx0;
    if (sw < 16) return mid;
    size_t sn = 0;
    if (!kp_mul_size((size_t)sw, (size_t)h, &sn)) return mid;
    uint8_t *dark = (uint8_t *)malloc(sn);
    int32_t *labels = (int32_t *)kp_malloc_n(sn, sizeof(int32_t));
    const int max_bb = 32768;
    int *bboxes = (int *)kp_malloc_n((size_t)max_bb * 5u, sizeof(int));
    if (!dark || !labels || !bboxes) {
        free(dark); free(labels); free(bboxes);
        return mid;
    }
    for (int y = 0; y < h; y++) {
        const uint8_t *sr = gray + (size_t)y * (size_t)w + (size_t)cx0;
        uint8_t *dr = dark + (size_t)y * (size_t)sw;
        for (int x = 0; x < sw; x++) dr[x] = (sr[x] < 145u) ? 1u : 0u;
    }
    int total = cc_label_u8(dark, sw, h, labels, bboxes, max_bb);
    free(dark);
    free(labels);
    if (total <= 0) { free(bboxes); return mid; }
    int stored = (total > max_bb) ? max_bb : total;

    int sh_d = kp_min_i(h, w);
    int min_dim = kp_max_i(2, kp_round_half_even_d(0.002 * (double)sh_d));
    int max_dim = kp_max_i(14, kp_round_half_even_d(0.055 * (double)sh_d));
    int flat_h_lim = kp_max_i(4, kp_round_half_even_d(0.004 * (double)sh_d));
    int *tx0 = (int *)kp_malloc_n((size_t)stored, sizeof(int));
    int *ty0 = (int *)kp_malloc_n((size_t)stored, sizeof(int));
    int *tx1 = (int *)kp_malloc_n((size_t)stored, sizeof(int));
    int *ty1 = (int *)kp_malloc_n((size_t)stored, sizeof(int));
    if (!tx0 || !ty0 || !tx1 || !ty1) {
        free(tx0); free(ty0); free(tx1); free(ty1); free(bboxes);
        return mid;
    }
    int nt = 0;
    for (int k = 0; k < stored; k++) {
        int x0 = bboxes[k * 5 + 0], y0 = bboxes[k * 5 + 1];
        int x1 = bboxes[k * 5 + 2], y1 = bboxes[k * 5 + 3];
        int px = bboxes[k * 5 + 4];
        int bw = x1 - x0, bh = y1 - y0;
        int mx = kp_max_i(bw, bh), mn = kp_max_i(1, kp_min_i(bw, bh));
        if (px < 4 || mx < min_dim || mx > max_dim) continue;
        if (bh <= flat_h_lim && bw >= 3 * bh) continue;
        double aspect = (double)mx / (double)mn;
        double fill = (double)px / (double)kp_max_i(1, bw * bh);
        if (aspect > 5.5 || fill < 0.12 || fill > 0.92) continue;
        int py0 = kp_max_i(0, y0 - 6), py1 = kp_min_i(h, y1 + 6);
        int px0 = kp_max_i(0, x0 - 6), px1 = kp_min_i(sw, x1 + 6);
        int64_t br = 0, tot = (int64_t)(py1 - py0) * (int64_t)(px1 - px0);
        for (int yy = py0; yy < py1; yy++) {
            const uint8_t *sr = gray + (size_t)yy * (size_t)w + (size_t)cx0;
            for (int xx = px0; xx < px1; xx++) br += (sr[xx] >= 210u);
        }
        if (tot > 0 && br * 100LL >= 55LL * tot) {
            tx0[nt] = x0; ty0[nt] = y0; tx1[nt] = x1; ty1[nt] = y1;
            nt++;
        }
    }
    free(bboxes);

    int nbr_d = kp_max_i(40, kp_round_half_even_d(0.045 * (double)sh_d));
    /* Filter to clustered text-like CCs (>= 2 neighbors within nbr_d) via Y-sorted sweep (O(nt log nt) vs O(nt^2)!) */
    uint8_t *is_cl = (uint8_t *)calloc((size_t)kp_max_i(1, nt), 1u);
    int *ord = (int *)kp_malloc_n((size_t)kp_max_i(1, nt), sizeof(int));
    if (!is_cl || !ord) {
        free(ord); free(is_cl); free(tx0); free(ty0); free(tx1); free(ty1);
        return mid;
    }
    for (int i = 0; i < nt; i++) ord[i] = i;
    /* Shell sort by y-center ascending (deterministic, freestanding, zero qsort dependency) */
    for (int gap = nt / 2; gap > 0; gap /= 2) {
        for (int i = gap; i < nt; i++) {
            int oi = ord[i];
            int yci = ty0[oi] + ty1[oi];
            int j = i;
            while (j >= gap) {
                int oj = ord[j - gap];
                if (ty0[oj] + ty1[oj] > yci) {
                    ord[j] = oj;
                    j -= gap;
                } else {
                    break;
                }
            }
            ord[j] = oi;
        }
    }
    for (int a = 0; a < nt; a++) {
        int i = ord[a];
        int xci = tx0[i] + tx1[i], yci = ty0[i] + ty1[i];
        int nbrs = 0;
        for (int b = a - 1; b >= 0; b--) {
            int j = ord[b];
            if (yci - (ty0[j] + ty1[j]) > 2 * nbr_d) break;
            if (kp_abs_i((tx0[j] + tx1[j]) - xci) <= 2 * nbr_d) {
                if (++nbrs >= 2) break;
            }
        }
        if (nbrs < 2) {
            for (int b = a + 1; b < nt; b++) {
                int j = ord[b];
                if ((ty0[j] + ty1[j]) - yci > 2 * nbr_d) break;
                if (kp_abs_i((tx0[j] + tx1[j]) - xci) <= 2 * nbr_d) {
                    if (++nbrs >= 2) break;
                }
            }
        }
        if (nbrs >= 2) is_cl[i] = 1u;
    }
    free(ord);

    int *cross_cnt = (int *)calloc((size_t)sw, sizeof(int));
    if (cross_cnt) {
        for (int i = 0; i < nt; i++) {
            if (!is_cl[i]) continue;
            /* Exact D1-symmetric crossing interval matching kp_audit_spread_seam_u8 (`x0 < sx-1 && x1 > sx+1`) */
            int s0 = kp_max_i(0, tx0[i] + 2);
            int s1 = kp_min_i(sw - 1, tx1[i] - 2);
            for (int lx = s0; lx <= s1; lx++) cross_cnt[lx]++;
        }
        int best_x = mid;
        int cur_lx = kp_clamp_i(mid - cx0, 0, sw - 1);
        if (cross_cnt[cur_lx] >= 2) {
            int pad_clear = kp_bubble_flank_half(w) + 4;
            int q3 = (3 * pad_clear) / 4;
            int q2 = pad_clear / 2;
            int offsets[9] = {-pad_clear, -q3, -q2, -4, 0, 4, q2, q3, pad_clear};
            int8_t *bcache = (int8_t *)malloc((size_t)w);
            if (bcache) memset(bcache, -1, (size_t)w);
            int require_flank = (bcache && kp_shift_is_clear(gray, w, h, mid, pad_clear, offsets, bcache));
            int max_r = kp_max_i(kp_max_i(0, mid - lo_lim), kp_max_i(0, hi_lim - mid));
            int best_c = cross_cnt[cur_lx];
            for (int d = 1; d <= max_r; d++) {
                int cands[2] = { rtl ? (mid + d) : (mid - d), rtl ? (mid - d) : (mid + d) };
                for (int ci = 0; ci < 2; ci++) {
                    int cx = cands[ci];
                    if (cx < lo_lim || cx > hi_lim) continue;
                    int lx = cx - cx0;
                    if (lx < 0 || lx >= sw) continue;
                    if (cross_cnt[lx] >= best_c) continue;
                    int bub_ok = require_flank
                        ? kp_shift_is_clear(gray, w, h, cx, pad_clear, offsets, bcache)
                        : !col_slices_bubble_u8(gray, w, h, cx);
                    if (bub_ok) {
                        best_c = cross_cnt[lx];
                        best_x = cx;
                        if (best_c == 0) break;
                    }
                }
                if (best_c == 0) break;
            }
            free(bcache);
        }
        free(cross_cnt);
        free(is_cl); free(tx0); free(ty0); free(tx1); free(ty1);
        return best_x;
    }
    free(is_cl); free(tx0); free(ty0); free(tx1); free(ty1);
    return mid;
}

/* mode: 0 = always split (`split_spread_smart`), 1 = `auto_rotate` (split only if clean seam >= 0.90). */
static int kp_split_spread_boxes_canon(
    const uint8_t *gray,
    int w,
    int h,
    int rtl,
    int mode,
    int *out_boxes4
) {
    if (mode == 1) {
        kp_photometry_t ph;
        int sub_med = -1, sub_tol = 16;
        if (kp_analyze_photometry_u8(gray, w, h, &ph) == 0
            && ph.substrate_kind == KP_SUBSTRATE_GRAY
            && ph.outer_iqr <= kp_max_i(12, (ph.dyn_range * 10) / 100)) {
            sub_med = ph.outer_med;
            sub_tol = kp_max_i(14, (ph.dyn_range * 10) / 100);
        }
        int clean_seam = 0;
        if ((double)w > (double)h * 2.15) {
            int c1 = kp_band_has_clean_seam(gray, w, h, kp_max_i(1, (int)((double)w * 0.29)), kp_min_i(w - 1, (int)((double)w * 0.38)), sub_med, sub_tol);
            int c2 = kp_band_has_clean_seam(gray, w, h, kp_max_i(1, (int)((double)w * 0.62)), kp_min_i(w - 1, (int)((double)w * 0.71)), sub_med, sub_tol);
            clean_seam = (c1 && c2);
        } else {
            clean_seam = kp_band_has_clean_seam(gray, w, h, kp_max_i(1, (int)((double)w * 0.44)), kp_min_i(w - 1, (int)((double)w * 0.56)), sub_med, sub_tol);
        }
        if (!clean_seam) {
            out_boxes4[0] = 0; out_boxes4[1] = 0; out_boxes4[2] = w; out_boxes4[3] = h;
            return 1;
        }
    }

    if (w < 16 || h < 2) {
        int mid = kp_max_i(1, w / 2);
        int lx0 = 0, lx1 = mid;
        int rx0 = (mid < w) ? mid : 0, rx1 = (mid < w) ? w : mid;
        if (rtl) {
            out_boxes4[0] = rx0; out_boxes4[1] = 0; out_boxes4[2] = rx1; out_boxes4[3] = h;
            out_boxes4[4] = lx0; out_boxes4[5] = 0; out_boxes4[6] = lx1; out_boxes4[7] = h;
        } else {
            out_boxes4[0] = lx0; out_boxes4[1] = 0; out_boxes4[2] = lx1; out_boxes4[3] = h;
            out_boxes4[4] = rx0; out_boxes4[5] = 0; out_boxes4[6] = rx1; out_boxes4[7] = h;
        }
        return 2;
    }

    if ((double)w > (double)h * 2.15 && w >= 48) {
        int clean1 = 0, clean2 = 0, sh1 = 0, clr1 = 0, sh2 = 0, clr2 = 0;
        /* Exact mirror-symmetric 3-page gatefold bounds: lo2 = w - hi1, hi2 = w - lo1! */
        int gf_lo1 = kp_max_i(1, (int)((double)w * 0.24));
        int gf_hi1 = kp_min_i(w - 2, (int)((double)w * 0.41));
        int gf_lo2 = kp_max_i(1, w - gf_hi1);
        int gf_hi2 = kp_min_i(w - 2, w - gf_lo1);
        int b_lo1 = kp_max_i(1, (int)((double)w * 0.22));
        int b_hi1 = kp_min_i(w - 2, (int)((double)w * 0.43));
        int b_lo2 = kp_max_i(1, w - b_hi1);
        int b_hi2 = kp_min_i(w - 2, w - b_lo1);
        int c1 = find_best_vertical_seam_u8(gray, w, h, (double)w / 3.0, gf_lo1, gf_hi1, &clean1);
        int c2 = find_best_vertical_seam_u8(gray, w, h, 2.0 * (double)w / 3.0, gf_lo2, gf_hi2, &clean2);
        c1 = shift_seam_off_bubble_u8(gray, w, h, c1, b_lo1, b_hi1, rtl, &sh1, &clr1);
        c2 = shift_seam_off_bubble_u8(gray, w, h, c2, kp_max_i(c1 + 4, b_lo2), b_hi2, rtl, &sh2, &clr2);
        int c1_txt = kp_shift_seam_off_text_ccs_u8(gray, w, h, c1, gf_lo1, gf_hi1, rtl);
        if (c1_txt != c1) { c1 = c1_txt; sh1 = 1; }
        int c2_txt = kp_shift_seam_off_text_ccs_u8(gray, w, h, c2, kp_max_i(c1 + 4, gf_lo2), gf_hi2, rtl);
        if (c2_txt != c2) { c2 = c2_txt; sh2 = 1; }
        int ov1 = (sh1 || (clean1 && clr1)) ? 0 : kp_round_half_even_d((double)w * 0.012);
        int ov2 = (sh2 || (clean2 && clr2)) ? 0 : kp_round_half_even_d((double)w * 0.012);
        if (ov1 > 0 && ((c1 - ov1 > 0 && col_slices_bubble_u8(gray, w, h, c1 - ov1))
                        || (c1 + ov1 < w - 1 && col_slices_bubble_u8(gray, w, h, c1 + ov1)))) {
            ov1 = 0;
        }
        if (ov2 > 0 && ((c2 - ov2 > 0 && col_slices_bubble_u8(gray, w, h, c2 - ov2))
                        || (c2 + ov2 < w - 1 && col_slices_bubble_u8(gray, w, h, c2 + ov2)))) {
            ov2 = 0;
        }
        int b[3][4] = {
            {0, 0, kp_min_i(w, c1 + ov1), h},
            {kp_max_i(0, c1 - ov1), 0, kp_min_i(w, c2 + ov2), h},
            {kp_max_i(0, c2 - ov2), 0, w, h},
        };
        if (rtl) {
            memcpy(out_boxes4 + 0, b[2], 4u * sizeof(int));
            memcpy(out_boxes4 + 4, b[1], 4u * sizeof(int));
            memcpy(out_boxes4 + 8, b[0], 4u * sizeof(int));
        } else {
            memcpy(out_boxes4 + 0, b[0], 4u * sizeof(int));
            memcpy(out_boxes4 + 4, b[1], 4u * sizeof(int));
            memcpy(out_boxes4 + 8, b[2], 4u * sizeof(int));
        }
        return 3;
    }

    int clean_seam = 0, shifted = 0, mid_clear = 0;
    int s_lo = (int)((double)w * 0.47), s_hi = w - s_lo;
    int b_lo = kp_max_i(1, (int)((double)w * 0.42)), b_hi = kp_min_i(w - 2, w - b_lo);
    int t_lo = kp_max_i(1, (int)((double)w * 0.45)), t_hi = kp_min_i(w - 2, w - t_lo);
    int mid = find_best_vertical_seam_u8(gray, w, h, (double)w * 0.5, s_lo, s_hi, &clean_seam);
    mid = shift_seam_off_bubble_u8(gray, w, h, mid, b_lo, b_hi, rtl, &shifted, &mid_clear);
    int mid_txt = kp_shift_seam_off_text_ccs_u8(gray, w, h, mid, t_lo, t_hi, rtl);
    if (mid_txt != mid) {
        mid = mid_txt;
        shifted = 1;
    }
    int ov = (shifted || (clean_seam && mid_clear)) ? 0 : kp_round_half_even_d((double)w * 0.012);
    /* Never let blind +/-ov overlap slice into an adjacent-page speech bubble! */
    while (ov > 0 && ((mid - ov > 0 && col_slices_bubble_u8(gray, w, h, mid - ov))
                      || (mid + ov < w - 1 && col_slices_bubble_u8(gray, w, h, mid + ov)))) {
        ov /= 2;
    }
    int left[4] = {0, 0, kp_min_i(w, mid + ov), h};
    int right[4] = {kp_max_i(0, mid - ov), 0, w, h};
    if (rtl) {
        memcpy(out_boxes4 + 0, right, 4u * sizeof(int));
        memcpy(out_boxes4 + 4, left, 4u * sizeof(int));
    } else {
        memcpy(out_boxes4 + 0, left, 4u * sizeof(int));
        memcpy(out_boxes4 + 4, right, 4u * sizeof(int));
    }
    return 2;
}

KP_API int split_spread_boxes_u8(
    const uint8_t *gray,
    int w,
    int h,
    int rtl,
    int mode,
    int *out_boxes4
) {
    if (!gray || !out_boxes4 || !valid_dims(w, h) || (mode != 0 && mode != 1)) return -1;
    kp_photometry_t ph;
    uint8_t *canon_owned = NULL;
    const uint8_t *g_eff = gray;
    if (w >= 32 && h >= 32 && kp_analyze_photometry_u8(gray, w, h, &ph) == 0
        && ph.substrate_kind != KP_SUBSTRATE_FLAT && (ph.plane_valid || ph.needs_lut)) {
        canon_owned = (uint8_t *)malloc((size_t)w * (size_t)h);
        if (!canon_owned) return -1;
        if (kp_canonicalize_photometry_u8(gray, w, h, &ph, canon_owned) == 1) {
            g_eff = canon_owned;
        }
    }
    /* Exact D1 orientation canonicalization: LTR runs in the mirrored RTL canonical frame and maps
     * boxes back (`[w - x1, y0, w - x0, y1]`), guaranteeing bit-exact D1 equivariance on ALL spreads! */
    int rc;
    if (!rtl) {
        size_t np = (size_t)w * (size_t)h;
        uint8_t *mir = (uint8_t *)malloc(np);
        if (!mir) { free(canon_owned); return -1; }
        for (int y = 0; y < h; y++) {
            const uint8_t *sr = g_eff + (size_t)y * (size_t)w;
            uint8_t *dr = mir + (size_t)y * (size_t)w;
            for (int x = 0; x < w; x++) dr[w - 1 - x] = sr[x];
        }
        int m_boxes[12];
        rc = kp_split_spread_boxes_canon(mir, w, h, 1, mode, m_boxes);
        free(mir);
        if (rc > 0) {
            for (int i = 0; i < rc; i++) {
                out_boxes4[i * 4 + 0] = w - m_boxes[i * 4 + 2];
                out_boxes4[i * 4 + 1] = m_boxes[i * 4 + 1];
                out_boxes4[i * 4 + 2] = w - m_boxes[i * 4 + 0];
                out_boxes4[i * 4 + 3] = m_boxes[i * 4 + 3];
            }
        }
    } else {
        rc = kp_split_spread_boxes_canon(g_eff, w, h, 1, mode, out_boxes4);
    }
    free(canon_owned);
    return rc;
}

/* =========================================================================
 * 2D-CC Print Folio Pruning (`prune_page_numbers_u8`)
 * ========================================================================= */

typedef struct {
    int W, H;
    int cx0, cy0, cx1, cw;
    int zy0, zy1;
    int x_zones[3][2];
    int moat_h, min_fh, max_fh, max_fw;
    int min_border_run, border_search;
    int dust_px, side_dust, max_gap;
    int b_skip_max, dark_b_skip_max;
    int below_pad, vy_pad, erase_pad, edge_g;
    int dark_bg;
} kp_folio_spec_t;

static inline int kp_rect_sum_u8(const uint8_t *ink, int w, int x0, int y0, int x1, int y1) {
    if (x1 <= x0 || y1 <= y0) return 0;
    int s = 0;
    for (int y = y0; y < y1; y++) {
        const uint8_t *row = ink + (size_t)y * (size_t)w;
        for (int x = x0; x < x1; x++) s += (row[x] != 0);
    }
    return s;
}

static inline int kp_rect_any_u8(const uint8_t *ink, int w, int x0, int y0, int x1, int y1) {
    if (x1 <= x0 || y1 <= y0) return 0;
    for (int y = y0; y < y1; y++) {
        const uint8_t *row = ink + (size_t)y * (size_t)w;
        for (int x = x0; x < x1; x++) {
            if (row[x]) return 1;
        }
    }
    return 0;
}

static inline double kp_rect_mean_u8(const uint8_t *ink, int w, int x0, int y0, int x1, int y1) {
    int64_t area = (int64_t)(x1 - x0) * (int64_t)(y1 - y0);
    if (area <= 0) return 0.0;
    return (double)kp_rect_sum_u8(ink, w, x0, y0, x1, y1) / (double)area;
}

static int kp_has_bottom_panel_edge(
    const uint8_t *scan_ink,
    const kp_folio_spec_t *sp,
    int fx0, int fy0, int fx1, int fy1,
    int side_pad, int inner_pad
) {
    int bx0 = kp_max_i(sp->cx0, fx0 - kp_round_half_even_d(0.38 * (double)sp->cw));
    int bx1 = kp_min_i(sp->cx1, fx1 + kp_round_half_even_d(0.38 * (double)sp->cw));
    int by0 = kp_max_i(sp->cy0, fy0 - sp->border_search);
    int by1 = kp_max_i(sp->cy0, fy0 - sp->moat_h + 1);
    if (by1 <= by0 || bx1 - bx0 < sp->min_border_run) return 0;

    (void)inner_pad;
    int ab_x0 = kp_max_i(0, fx0);
    int ab_x1 = kp_min_i(sp->W, fx1);
    int max_ab = sp->dark_bg ? 0 : kp_max_i(4, sp->dust_px / 2);
    int lx0 = kp_max_i(0, fx0 - side_pad);
    int rx1 = kp_min_i(sp->W, fx1 + side_pad);
    int by_below = fy1 + sp->below_pad;
    int bridge_gap = kp_max_i(24, kp_round_half_even_d(0.045 * (double)sp->cw));
    int outer_gap = kp_max_i(36, kp_round_half_even_d(0.18 * (double)sp->cw));
    int min_narrow = kp_min_i(sp->min_border_run, kp_max_i(32, kp_round_half_even_d(0.075 * (double)sp->cw)));
    int corner_tol = kp_max_i(24, kp_round_half_even_d(0.045 * (double)sp->cw));

    int row_w = bx1 - bx0;
    int max_segs = row_w / 2 + 4;
    int *raw_segs = (int *)malloc((size_t)max_segs * 2u * sizeof(int));
    int *all_s = (int *)malloc((size_t)max_segs * sizeof(int));
    int *all_e = (int *)malloc((size_t)max_segs * sizeof(int));
    if (!raw_segs || !all_s || !all_e) {
        free(raw_segs); free(all_s); free(all_e);
        return 0;
    }

    int found = 0;
    for (int row_y = by1 - 1; row_y >= by0 && !found; row_y--) {
        const uint8_t *row = scan_ink + (size_t)row_y * (size_t)sp->W + (size_t)bx0;
        int rsum = 0;
        for (int x = 0; x < row_w; x++) rsum += (row[x] != 0);
        if (rsum < min_narrow) continue;

        int n_raw = kp_cluster_indices_u8(row, row_w, sp->max_gap, raw_segs, max_segs);
        if (n_raw > max_segs) n_raw = max_segs;
        int n_all = 0;
        int has_left_wide = 0, has_right_wide = 0;
        for (int i = 0; i < n_raw; i++) {
            int s = raw_segs[i * 2], e = raw_segs[i * 2 + 1];
            if (e - s >= min_narrow) {
                int ax0 = bx0 + s, ax1 = bx0 + e;
                all_s[n_all] = ax0;
                all_e[n_all] = ax1;
                n_all++;
                if (e - s >= sp->min_border_run) {
                    if (ax1 <= fx0 + 4 && (fx0 - ax1) <= bridge_gap) has_left_wide = 1;
                    if (ax0 >= fx1 - 4 && (ax0 - fx1) <= bridge_gap) has_right_wide = 1;
                }
            }
        }
        if (n_all == 0) continue;
        int bridged = (has_left_wide && has_right_wide);
        int out_y0 = kp_max_i(sp->cy0, row_y - sp->border_search);

        for (int i = 0; i < n_all; i++) {
            int ax0 = all_s[i], ax1 = all_e[i];
            int seg_len = ax1 - ax0;
            int is_wide = (seg_len >= sp->min_border_run);
            int ov_x = kp_min_i(ax1, fx1) - kp_max_i(ax0, fx0);
            int ol_x1 = kp_min_i(fx1, ax0 - 2);
            int or_x0 = kp_max_i(fx0, ax1 + 2);
            int overhang_l_ok = (ol_x1 <= fx0) || (kp_rect_sum_u8(scan_ink, sp->W, fx0, out_y0, ol_x1, fy0) <= max_ab);
            int overhang_r_ok = (fx1 <= or_x0) || (kp_rect_sum_u8(scan_ink, sp->W, or_x0, out_y0, fx1, fy0) <= max_ab);
            int tilt_l_ok = (ol_x1 > fx0) && kp_rect_any_u8(scan_ink, sp->W, fx0, kp_max_i(sp->cy0, row_y - 10), ol_x1, row_y + 1);
            int tilt_r_ok = (fx1 > or_x0) && kp_rect_any_u8(scan_ink, sp->W, or_x0, kp_max_i(sp->cy0, row_y - 10), fx1, row_y + 1);
            int direct_ov = (is_wide ? (ov_x >= 1) : (ov_x >= kp_max_i(1, (fx1 - fx0) / 3)))
                && (overhang_l_ok || (is_wide && tilt_l_ok))
                && (overhang_r_ok || (is_wide && tilt_r_ok));
            int tilted_ov = is_wide && !direct_ov
                && ((ax1 <= fx0 + 4 && (fx0 - ax1) <= corner_tol) || (ax0 >= fx1 - 4 && (ax0 - fx1) <= corner_tol))
                && kp_rect_any_u8(scan_ink, sp->W, fx0, kp_max_i(sp->cy0, row_y - 10), fx1, row_y + 1);
            int outer_l = is_wide && ax0 >= fx1 - 4 && (ax0 - fx1) <= outer_gap && overhang_l_ok
                && (fx0 <= sp->cx0 + 2 || kp_rect_sum_u8(scan_ink, sp->W, sp->cx0, out_y0, fx0, fy1) <= max_ab);
            int outer_r = is_wide && ax1 <= fx0 + 4 && (fx0 - ax1) <= outer_gap && overhang_r_ok
                && (fx1 >= sp->cx1 - 2 || kp_rect_sum_u8(scan_ink, sp->W, fx1, out_y0, sp->cx1, fy1) <= max_ab);
            if (!(direct_ov || tilted_ov || (is_wide && bridged && ax0 <= fx1 + bridge_gap && ax1 >= fx0 - bridge_gap) || outer_l || outer_r)) {
                continue;
            }
            int gap_y = fy0 - row_y;
            int b_skip = sp->dark_bg ? kp_min_i(sp->dark_b_skip_max, kp_max_i(1, gap_y / 6))
                                     : kp_min_i(sp->b_skip_max, kp_max_i(1, gap_y / 3));
            /* Advance past contiguous thick/wavy hand-drawn panel bottom border strokes while
             * preserving at least sp->moat_h of clean separation above fy0! */
            int b_end = row_y + b_skip;
            if (!sp->dark_bg) {
                int max_thick_y = kp_min_i(fy0 - sp->moat_h, row_y + kp_max_i(6, sp->b_skip_max * 3));
                while (b_end < max_thick_y) {
                    int r_cnt = kp_rect_sum_u8(scan_ink, sp->W, ax0, b_end, ax1, b_end + 1);
                    int f_cnt = kp_rect_sum_u8(scan_ink, sp->W, ab_x0, b_end, ab_x1, b_end + 1);
                    if (r_cnt * 10 >= seg_len || (f_cnt >= 6 && kp_rect_any_u8(scan_ink, sp->W, ab_x0, b_end - 1, ab_x1, b_end))) {
                        b_end++;
                    } else {
                        break;
                    }
                }
            }
            int cy_lo = b_end;
            int cy_hi = kp_min_i(fy0, cy_lo + kp_max_i(3, sp->moat_h + 1));
            if (cy_hi <= cy_lo) {
                cy_lo = row_y + 1;
                cy_hi = fy0;
            }
            if (cy_hi <= cy_lo || kp_rect_mean_u8(scan_ink, sp->W, ax0, cy_lo, ax1, cy_hi) >= 0.12) {
                continue;
            }
            if (fy0 > b_end && kp_rect_sum_u8(scan_ink, sp->W, ab_x0, b_end, ab_x1, fy0) > max_ab) {
                continue;
            }
            if (by_below < sp->H) {
                if (kp_rect_mean_u8(scan_ink, sp->W, lx0, by_below, rx1, sp->H) >= 0.025) continue;
                int nb0 = kp_max_i(ax0, fx0 - 2 * side_pad);
                int nb1 = kp_min_i(ax1, fx1 + 2 * side_pad);
                if (nb1 > nb0 && kp_rect_mean_u8(scan_ink, sp->W, nb0, by_below, nb1, sp->H) >= 0.025) continue;
                if (kp_rect_mean_u8(scan_ink, sp->W, ax0, by_below, ax1, sp->H) >= 0.12) continue;
                int cols_hit = 0;
                for (int x = ax0; x < ax1; x++) {
                    for (int y = by_below; y < sp->H; y++) {
                        if (scan_ink[(size_t)y * (size_t)sp->W + (size_t)x]) {
                            cols_hit++;
                            break;
                        }
                    }
                }
                if ((double)cols_hit / (double)(ax1 - ax0) >= 0.15) continue;
            }
            found = 1;
            break;
        }
    }

    free(raw_segs); free(all_s); free(all_e);
    return found;
}

static int kp_is_borderless_corner_folio(
    const uint8_t *scan_ink,
    const kp_folio_spec_t *sp,
    int fx0, int fy0, int fx1, int fy1,
    int64_t tot_area,
    int64_t page_total_ink,
    int n_cc,
    int min_cc_h
) {
    if (sp->dark_bg || page_total_ink < 20LL * kp_max_i(1, (int)tot_area)) return 0;
    int fw = fx1 - fx0, fh = fy1 - fy0;
    int ch = kp_max_i(1, sp->zy1 - sp->cy0);
    if (fy0 < kp_round_half_even_d(0.90 * (double)sp->H) || fy0 < sp->cy0 + kp_round_half_even_d(0.88 * (double)ch)) {
        return 0;
    }
    int in_left = (fx1 <= kp_round_half_even_d(0.105 * (double)sp->W));
    int in_right = (fx0 >= kp_round_half_even_d(0.895 * (double)sp->W));
    if (!in_left && !in_right) return 0;
    if (fh < kp_max_i(8, kp_round_half_even_d(0.008 * (double)sp->H))
        || fh > kp_round_half_even_d(0.022 * (double)sp->H)
        || (double)fw > 3.8 * (double)fh) {
        return 0;
    }
    if (n_cc > 0) {
        if (min_cc_h < kp_round_half_even_d(0.55 * (double)fh)) return 0;
        if (n_cc == 1 && fw >= kp_round_half_even_d(0.85 * (double)fh)) return 0;
    }
    int is_narrow_one = (n_cc == 1 && (double)fh >= 2.2 * (double)fw);
    double dens = kp_rect_mean_u8(scan_ink, sp->W, fx0, fy0, fx1, fy1);
    if (is_narrow_one) {
        if (dens < 0.18 || dens > 1.00) return 0;
    } else if (dens < 0.18 || dens > 0.65) {
        return 0;
    }
    int vx0 = kp_max_i(0, fx0 - 4 * fh);
    int vx1 = kp_min_i(sp->W, fx1 + 4 * fh);
    int req_v = kp_max_i(32, kp_round_half_even_d(0.03 * (double)sp->H));
    if (fy0 < req_v || kp_rect_any_u8(scan_ink, sp->W, vx0, fy0 - req_v, vx1, fy0)) return 0;
    int hy0 = kp_max_i(0, fy0 - fh);
    int hy1 = kp_min_i(sp->H, fy1 + fh);
    int req_h = kp_max_i(48, kp_round_half_even_d(0.08 * (double)sp->W));
    if (in_right) {
        if (fx0 < req_h || kp_rect_any_u8(scan_ink, sp->W, fx0 - req_h, hy0, fx0, hy1)) return 0;
    } else {
        if (fx1 + req_h > sp->W || kp_rect_any_u8(scan_ink, sp->W, fx1, hy0, fx1 + req_h, hy1)) return 0;
    }
    return 1;
}

/* Stable bottom-up mergesort on 5-int bboxes sorted by gx0 ascending (matches np.argsort(..., kind="mergesort")). */
static int kp_mergesort_boxes5_by_x0(int *boxes5, int n) {
    if (n <= 1) return 0;
    int *tmp = (int *)malloc((size_t)n * 5u * sizeof(int));
    if (!tmp) return -1;
    for (int width = 1; width < n; width *= 2) {
        for (int left = 0; left < n; left += 2 * width) {
            int mid = kp_min_i(left + width, n);
            int right = kp_min_i(left + 2 * width, n);
            int i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if (boxes5[i * 5] <= boxes5[j * 5]) {
                    memcpy(tmp + (size_t)k * 5u, boxes5 + (size_t)i * 5u, 5u * sizeof(int));
                    i++;
                } else {
                    memcpy(tmp + (size_t)k * 5u, boxes5 + (size_t)j * 5u, 5u * sizeof(int));
                    j++;
                }
                k++;
            }
            while (i < mid) {
                memcpy(tmp + (size_t)k * 5u, boxes5 + (size_t)i * 5u, 5u * sizeof(int));
                i++; k++;
            }
            while (j < right) {
                memcpy(tmp + (size_t)k * 5u, boxes5 + (size_t)j * 5u, 5u * sizeof(int));
                j++; k++;
            }
        }
        memcpy(boxes5, tmp, (size_t)n * 5u * sizeof(int));
    }
    free(tmp);
    return 0;
}

static int kp_find_folios_bottom(
    const uint8_t *scan_ink,
    const kp_folio_spec_t *sp,
    int64_t page_total_ink,
    kp_ivec_t *erase_boxes4
) {
    int sh = sp->zy1 - sp->zy0;
    int sw = sp->cx1 - sp->cx0;
    if (sh <= 0 || sw <= 0) return 0;

    uint8_t *strip = (uint8_t *)malloc((size_t)sh * (size_t)sw);
    int32_t *labels = (int32_t *)malloc((size_t)sh * (size_t)sw * sizeof(int32_t));
    const int k_max_bb = 65536;
    int *bboxes = (int *)malloc((size_t)k_max_bb * 5u * sizeof(int));
    if (!strip || !labels || !bboxes) {
        free(strip); free(labels); free(bboxes);
        return -1;
    }
    for (int y = 0; y < sh; y++) {
        memcpy(strip + (size_t)y * (size_t)sw,
               scan_ink + (size_t)(sp->zy0 + y) * (size_t)sp->W + (size_t)sp->cx0,
               (size_t)sw);
    }
    int total_cc = cc_label_u8(strip, sw, sh, labels, bboxes, k_max_bb);
    free(strip);
    free(labels);
    if (total_cc <= 0) {
        free(bboxes);
        return (total_cc < 0) ? -1 : 0;
    }
    int n_bb = (total_cc < k_max_bb) ? total_cc : k_max_bb;

    int *cand = (int *)malloc((size_t)n_bb * 5u * sizeof(int));
    if (!cand) {
        free(bboxes);
        return -1;
    }
    int n_cand = 0;
    for (int i = 0; i < n_bb; i++) {
        const int *b = bboxes + (size_t)i * 5u;
        int bw = b[2] - b[0], bh = b[3] - b[1];
        if (bh > sp->max_fh || bw > sp->max_fw || b[4] < 3) continue;
        int mid_x2 = 2 * sp->cx0 + b[0] + b[2];
        int in_z = 0;
        for (int z = 0; z < 3; z++) {
            if (mid_x2 >= 2 * sp->x_zones[z][0] && mid_x2 <= 2 * sp->x_zones[z][1]) {
                in_z = 1;
                break;
            }
        }
        if (in_z) {
            memcpy(cand + (size_t)n_cand * 5u, b, 5u * sizeof(int));
            n_cand++;
        }
    }
    free(bboxes);
    if (n_cand == 0) {
        free(cand);
        return 0;
    }
    if (kp_mergesort_boxes5_by_x0(cand, n_cand) != 0) {
        free(cand);
        return -1;
    }
    int *roots = (int *)malloc((size_t)n_cand * sizeof(int));
    int *root_to_cl = (int *)malloc((size_t)n_cand * sizeof(int));
    if (!roots || !root_to_cl) {
        free(cand); free(roots); free(root_to_cl);
        return -1;
    }
    if (folio_cluster_bboxes(cand, n_cand, sp->max_fh, roots) != 0) {
        free(cand); free(roots); free(root_to_cl);
        return -1;
    }
    for (int i = 0; i < n_cand; i++) root_to_cl[i] = -1;
    int n_cl = 0;
    for (int i = 0; i < n_cand; i++) {
        int r = roots[i];
        if (r >= 0 && r < n_cand && root_to_cl[r] < 0) root_to_cl[r] = n_cl++;
    }
    if (n_cl <= 0) {
        free(cand); free(roots); free(root_to_cl);
        return 0;
    }

    int *c_x0 = (int *)malloc((size_t)n_cl * sizeof(int));
    int *c_y0 = (int *)malloc((size_t)n_cl * sizeof(int));
    int *c_x1 = (int *)malloc((size_t)n_cl * sizeof(int));
    int *c_y1 = (int *)malloc((size_t)n_cl * sizeof(int));
    int64_t *c_area = (int64_t *)calloc((size_t)n_cl, sizeof(int64_t));
    int *c_ncc = (int *)calloc((size_t)n_cl, sizeof(int));
    int *c_minh = (int *)malloc((size_t)n_cl * sizeof(int));
    if (!c_x0 || !c_y0 || !c_x1 || !c_y1 || !c_area || !c_ncc || !c_minh) {
        free(cand); free(roots); free(root_to_cl);
        free(c_x0); free(c_y0); free(c_x1); free(c_y1); free(c_area); free(c_ncc); free(c_minh);
        return -1;
    }
    for (int k = 0; k < n_cl; k++) {
        c_x0[k] = 1 << 30;
        c_y0[k] = 1 << 30;
        c_x1[k] = 0;
        c_y1[k] = 0;
        c_minh[k] = 1 << 30;
    }
    for (int i = 0; i < n_cand; i++) {
        int r = roots[i];
        int cl = (r >= 0 && r < n_cand) ? root_to_cl[r] : -1;
        if (cl < 0 || cl >= n_cl) continue;
        const int *b = cand + (size_t)i * 5u;
        if (b[0] < c_x0[cl]) c_x0[cl] = b[0];
        if (b[1] < c_y0[cl]) c_y0[cl] = b[1];
        if (b[2] > c_x1[cl]) c_x1[cl] = b[2];
        if (b[3] > c_y1[cl]) c_y1[cl] = b[3];
        c_area[cl] += (int64_t)b[4];
        c_ncc[cl]++;
        int bh = b[3] - b[1];
        if (bh < c_minh[cl]) c_minh[cl] = bh;
    }
    free(cand);
    free(roots);
    free(root_to_cl);

    for (int k = 0; k < n_cl; k++) {
        int fw = c_x1[k] - c_x0[k];
        int fh = c_y1[k] - c_y0[k];
        if (fh < sp->min_fh || fh > sp->max_fh) continue;
        if (!(fw >= 4 || (fw >= 2 && (double)fh >= 2.2 * (double)fw))) continue;
        if (fw > sp->max_fw || (double)fw > 4.2 * (double)fh) continue;

        int fx0 = sp->cx0 + c_x0[k];
        int fy0 = sp->zy0 + c_y0[k];
        int fx1 = sp->cx0 + c_x1[k];
        int fy1 = sp->zy0 + c_y1[k];
        int64_t tot_area = c_area[k];

        if ((double)fw > 3.2 * (double)fh) {
            int wing = kp_max_i(4, kp_min_i(fw / 4, fh));
            int l_rows = 0, r_rows = 0;
            for (int y = fy0; y < fy1; y++) {
                if (kp_rect_any_u8(scan_ink, sp->W, fx0, y, fx0 + wing, y + 1)) l_rows++;
                if (kp_rect_any_u8(scan_ink, sp->W, fx1 - wing, y, fx1, y + 1)) r_rows++;
            }
            int lim_r = kp_max_i(4, fh / 3);
            int dash_flanked = (l_rows > 0 && r_rows > 0 && l_rows <= lim_r && r_rows <= lim_r);
            /* Also accept tracked 2-to-4-digit uniform-height serif folios (e.g. "010" at fw/fh=3.25) */
            int tracked_digits = (c_ncc[k] >= 2 && c_ncc[k] <= 4
                && c_minh[k] * 100 >= 70 * fh
                && kp_rect_mean_u8(scan_ink, sp->W, fx0, fy0, fx1, fy1) <= 0.65);
            if (!dash_flanked && !tracked_digits) continue;
        }
        if (tot_area < (int64_t)sp->dust_px && fw <= 4 && (double)fh < 2.2 * (double)fw) continue;
        if (fx0 < sp->edge_g || fx1 > sp->W - sp->edge_g) continue;

        int vy1 = kp_min_i(sp->H, fy1 + sp->vy_pad);
        int side_pad = kp_max_i(12, kp_round_half_even_d(kp_max_d(0.025 * (double)sp->cw, 1.5 * (double)fh)));
        int inner_pad = kp_min_i(side_pad, kp_max_i(5, kp_round_half_even_d(0.4 * (double)fh)));
        int lx0 = kp_max_i(0, fx0 - side_pad);
        int rx1 = kp_min_i(sp->W, fx1 + side_pad);

        if (fx0 > lx0) {
            if (kp_rect_any_u8(scan_ink, sp->W, kp_max_i(0, fx0 - inner_pad), fy0, fx0, vy1)
                || kp_rect_sum_u8(scan_ink, sp->W, lx0, fy0, fx0, vy1) > sp->side_dust) {
                continue;
            }
        }
        if (rx1 > fx1) {
            if (kp_rect_any_u8(scan_ink, sp->W, fx1, fy0, kp_min_i(sp->W, fx1 + inner_pad), vy1)
                || kp_rect_sum_u8(scan_ink, sp->W, fx1, fy0, rx1, vy1) > sp->side_dust) {
                continue;
            }
        }
        if (fy1 < sp->H && kp_rect_sum_u8(scan_ink, sp->W, lx0, fy1, rx1, sp->H) >= sp->dust_px) continue;
        if (fy0 < sp->moat_h) continue;
        if (kp_rect_any_u8(scan_ink, sp->W, kp_max_i(0, fx0 - 2), fy0 - sp->moat_h, kp_min_i(sp->W, fx1 + 2), fy0)) {
            continue;
        }
        if (kp_rect_mean_u8(scan_ink, sp->W, lx0, fy0 - sp->moat_h, rx1, fy0) >= 0.04) {
            continue;
        }

        double dens = kp_rect_mean_u8(scan_ink, sp->W, fx0, fy0, fx1, fy1);
        double max_dens = (c_ncc[k] == 1 && (double)fh >= 2.2 * (double)fw) ? 1.00 : 0.88;
        if (dens < 0.08 || dens > max_dens) continue;

        if (kp_has_bottom_panel_edge(scan_ink, sp, fx0, fy0, fx1, fy1, side_pad, inner_pad)
            || kp_is_borderless_corner_folio(scan_ink, sp, fx0, fy0, fx1, fy1, tot_area, page_total_ink, c_ncc[k], c_minh[k])) {
            int ep = sp->erase_pad;
            if (erase_boxes4->len > INT_MAX - 4 || !kp_ivec_reserve(erase_boxes4, erase_boxes4->len + 4)) {
                free(c_x0); free(c_y0); free(c_x1); free(c_y1); free(c_area); free(c_ncc); free(c_minh);
                return -1;
            }
            kp_ivec_push(erase_boxes4, kp_max_i(0, fx0 - ep));
            kp_ivec_push(erase_boxes4, kp_max_i(0, fy0 - ep));
            kp_ivec_push(erase_boxes4, kp_min_i(sp->W, fx1 + ep));
            kp_ivec_push(erase_boxes4, kp_min_i(sp->H, fy1 + ep));
        }
    }

    free(c_x0); free(c_y0); free(c_x1); free(c_y1); free(c_area); free(c_ncc); free(c_minh);
    return 0;
}

typedef struct { int x0, y0, x1, y1, area; } kp_digit_t;

static int kp_find_folios_vertical_side(
    const uint8_t *scan_ink,
    const kp_folio_spec_t *sp,
    kp_ivec_t *erase_boxes4
) {
    if (sp->dark_bg) return 0;
    int ch = kp_max_i(1, sp->zy1 - sp->cy0);
    int sy0 = kp_max_i(sp->cy0, sp->zy1 - kp_max_i(48, kp_round_half_even_d(0.22 * (double)ch)));
    int sy1 = sp->zy1;
    if (sy1 - sy0 < 32) return 0;
    int side_w = kp_max_i(24, kp_round_half_even_d(0.055 * (double)sp->cw));
    int max_dw = kp_max_i(10, kp_round_half_even_d(0.024 * (double)sp->cw));
    int max_dh = kp_max_i(12, kp_round_half_even_d(0.025 * (double)ch));
    int max_cl_h = kp_max_i(24, kp_round_half_even_d(0.060 * (double)ch));
    int min_v_run = kp_max_i(36, kp_round_half_even_d(0.12 * (double)ch));
    int b_search = kp_max_i(16, kp_round_half_even_d(0.055 * (double)sp->cw));
    int moat_x = kp_max_i(3, kp_round_half_even_d(0.003 * (double)sp->cw));
    int min_dot_dh = kp_max_i(9, kp_round_half_even_d(0.0085 * (double)ch));

    int sh = sy1 - sy0;
    uint8_t *col_buf = (uint8_t *)malloc((size_t)sp->H);
    int *segs = (int *)malloc((size_t)(sp->H + 4) * sizeof(int));
    if (!col_buf || !segs) {
        free(col_buf); free(segs);
        return -1;
    }

    for (int is_right = 0; is_right <= 1; is_right++) {
        int zx0 = is_right ? kp_max_i(sp->cx0, sp->cx1 - side_w) : sp->cx0;
        int zx1 = is_right ? sp->cx1 : kp_min_i(sp->cx1, sp->cx0 + side_w);
        int sw = zx1 - zx0;
        if (sw < 8) continue;

        uint8_t *strip = (uint8_t *)malloc((size_t)sh * (size_t)sw);
        int32_t *labels = (int32_t *)malloc((size_t)sh * (size_t)sw * sizeof(int32_t));
        const int k_max_bb = 4096;
        int *bboxes = (int *)malloc((size_t)k_max_bb * 5u * sizeof(int));
        if (!strip || !labels || !bboxes) {
            free(strip); free(labels); free(bboxes); free(col_buf); free(segs);
            return -1;
        }
        for (int y = 0; y < sh; y++) {
            memcpy(strip + (size_t)y * (size_t)sw,
                   scan_ink + (size_t)(sy0 + y) * (size_t)sp->W + (size_t)zx0,
                   (size_t)sw);
        }
        int total_cc = cc_label_u8(strip, sw, sh, labels, bboxes, k_max_bb);
        free(strip);
        free(labels);
        if (total_cc <= 0) {
            free(bboxes);
            continue;
        }
        int n_bb = (total_cc < k_max_bb) ? total_cc : k_max_bb;
        kp_digit_t *digits = (kp_digit_t *)malloc((size_t)n_bb * sizeof(kp_digit_t));
        if (!digits) {
            free(bboxes); free(col_buf); free(segs);
            return -1;
        }
        int n_dig = 0;
        for (int k = 0; k < n_bb; k++) {
            int gx0 = zx0 + bboxes[k * 5 + 0];
            int gy0 = sy0 + bboxes[k * 5 + 1];
            int gx1 = zx0 + bboxes[k * 5 + 2];
            int gy1 = sy0 + bboxes[k * 5 + 3];
            int area = bboxes[k * 5 + 4];
            int dw = gx1 - gx0, dh = gy1 - gy0;
            if (dw >= 2 && dw <= max_dw && dh >= 6 && dh <= max_dh && area >= 12) {
                double fill = (double)area / (double)(dw * dh);
                int is_one = ((double)dh >= 2.2 * (double)dw) && (fill >= 0.20 && fill <= 1.00);
                int is_std = (dw >= 4) && (fill >= 0.20 && fill <= 0.78);
                if (is_one || is_std) {
                    digits[n_dig].x0 = gx0; digits[n_dig].y0 = gy0;
                    digits[n_dig].x1 = gx1; digits[n_dig].y1 = gy1;
                    digits[n_dig].area = area;
                    n_dig++;
                }
            }
        }
        free(bboxes);
        if (n_dig == 0) {
            free(digits);
            continue;
        }
        /* Stable insertion sort by y0 ascending */
        for (int i = 1; i < n_dig; i++) {
            kp_digit_t key = digits[i];
            int j = i - 1;
            while (j >= 0 && digits[j].y0 > key.y0) {
                digits[j + 1] = digits[j];
                j--;
            }
            digits[j + 1] = key;
        }

        /* Group vertically stacked digits */
        int *grp_head = (int *)malloc((size_t)n_dig * sizeof(int));
        int *grp_tail = (int *)malloc((size_t)n_dig * sizeof(int));
        int *grp_len = (int *)malloc((size_t)n_dig * sizeof(int));
        int *dig_next = (int *)malloc((size_t)n_dig * sizeof(int));
        if (!grp_head || !grp_tail || !grp_len || !dig_next) {
            free(digits); free(grp_head); free(grp_tail); free(grp_len); free(dig_next);
            free(col_buf); free(segs);
            return -1;
        }
        int n_grp = 0;
        for (int i = 0; i < n_dig; i++) {
            dig_next[i] = -1;
            int placed = 0;
            for (int g = 0; g < n_grp; g++) {
                const kp_digit_t *last = &digits[grp_tail[g]];
                int ov_x = kp_min_i(last->x1, digits[i].x1) - kp_max_i(last->x0, digits[i].x0);
                int v_gap = digits[i].y0 - last->y1;
                int min_w = kp_min_i(last->x1 - last->x0, digits[i].x1 - digits[i].x0);
                int max_vg = kp_max_i(10, kp_round_half_even_d(1.1 * (double)(last->y1 - last->y0)));
                if ((double)ov_x >= 0.45 * (double)min_w && v_gap >= -2 && v_gap <= max_vg) {
                    dig_next[grp_tail[g]] = i;
                    grp_tail[g] = i;
                    grp_len[g]++;
                    placed = 1;
                    break;
                }
            }
            if (!placed) {
                grp_head[n_grp] = i;
                grp_tail[n_grp] = i;
                grp_len[n_grp] = 1;
                n_grp++;
            }
        }

        for (int g = 0; g < n_grp; g++) {
            if (grp_len[g] < 1 || grp_len[g] > 3) continue;
            int min_d = 1 << 30, max_d = 0, all_dots = 1;
            int fx0 = 1 << 30, fy0 = 1 << 30, fx1 = 0, fy1 = 0;
            for (int cur = grp_head[g]; cur >= 0; cur = dig_next[cur]) {
                int dw = digits[cur].x1 - digits[cur].x0;
                int dh = digits[cur].y1 - digits[cur].y0;
                if (dh < min_d) min_d = dh;
                if (dh > max_d) max_d = dh;
                if (!(dh <= kp_round_half_even_d(1.15 * (double)dw) && dh < min_dot_dh)) all_dots = 0;
                if (digits[cur].x0 < fx0) fx0 = digits[cur].x0;
                if (digits[cur].y0 < fy0) fy0 = digits[cur].y0;
                if (digits[cur].x1 > fx1) fx1 = digits[cur].x1;
                if (digits[cur].y1 > fy1) fy1 = digits[cur].y1;
            }
            if ((double)max_d > 1.55 * (double)min_d || all_dots) continue;
            int fw = fx1 - fx0, fh = fy1 - fy0;
            if (fw > max_dw || fh < kp_max_i(10, sp->min_fh) || fh > max_cl_h) continue;
            if (fx0 < 1 || fx1 > sp->W - 1) continue;

            int v_pad = kp_max_i(14, kp_round_half_even_d(1.5 * (double)fw));
            int vy0 = kp_max_i(0, fy0 - v_pad);
            int vy1 = kp_min_i(sp->H, fy1 + v_pad);
            int bx0, bx1, step_x, start_x, end_x;
            if (is_right) {
                if (fx1 < sp->W && kp_rect_sum_u8(scan_ink, sp->W, fx1, vy0, sp->W, vy1) >= sp->dust_px) continue;
                if (fx0 < moat_x || kp_rect_any_u8(scan_ink, sp->W, fx0 - moat_x, vy0, fx0, vy1)) continue;
                if (kp_rect_any_u8(scan_ink, sp->W, fx0, vy0, fx1, fy0) || kp_rect_any_u8(scan_ink, sp->W, fx0, fy1, fx1, vy1)) continue;
                bx0 = kp_max_i(sp->cx0, fx0 - b_search);
                bx1 = kp_max_i(sp->cx0, fx0 - moat_x);
                start_x = bx1 - 1; end_x = bx0 - 1; step_x = -1;
            } else {
                if (fx0 > 0 && kp_rect_sum_u8(scan_ink, sp->W, 0, vy0, fx0, vy1) >= sp->dust_px) continue;
                if (fx1 + moat_x > sp->W || kp_rect_any_u8(scan_ink, sp->W, fx1, vy0, fx1 + moat_x, vy1)) continue;
                if (kp_rect_any_u8(scan_ink, sp->W, fx0, vy0, fx1, fy0) || kp_rect_any_u8(scan_ink, sp->W, fx0, fy1, fx1, vy1)) continue;
                bx0 = kp_min_i(sp->cx1, fx1 + moat_x);
                bx1 = kp_min_i(sp->cx1, fx1 + b_search);
                start_x = bx0; end_x = bx1; step_x = 1;
            }
            int by0 = kp_max_i(sp->cy0, fy0 - kp_round_half_even_d(0.35 * (double)ch));
            int by1 = kp_min_i(sp->zy1, fy1 + kp_round_half_even_d(0.15 * (double)ch));
            int bh = by1 - by0;
            if (bh < min_v_run) continue;

            int found_border = 0;
            for (int col_x = start_x; col_x != end_x && !found_border; col_x += step_x) {
                int csum = 0;
                for (int y = 0; y < bh; y++) {
                    uint8_t v = scan_ink[(size_t)(by0 + y) * (size_t)sp->W + (size_t)col_x] ? 1u : 0u;
                    col_buf[y] = v;
                    csum += v;
                }
                if (csum < min_v_run) continue;
                int max_s = bh / 2 + 2;
                int ns = kp_cluster_indices_u8(col_buf, bh, sp->max_gap, segs, max_s);
                if (ns > max_s) ns = max_s;
                for (int si = 0; si < ns; si++) {
                    int ay0 = by0 + segs[si * 2], ay1 = by0 + segs[si * 2 + 1];
                    if (ay1 - ay0 < min_v_run) continue;
                    if (ay0 <= fy1 && ay1 >= fy0) {
                        int gx_lo = is_right ? (col_x + 2) : fx1;
                        int gx_hi = is_right ? fx0 : (col_x - 1);
                        if (gx_hi > gx_lo && !kp_rect_any_u8(scan_ink, sp->W, gx_lo, kp_max_i(ay0, fy0 - 4), gx_hi, kp_min_i(ay1, fy1 + 4))) {
                            found_border = 1;
                            break;
                        }
                    }
                }
            }
            if (found_border) {
                int ep = sp->erase_pad;
                if (erase_boxes4->len > INT_MAX - 4 || !kp_ivec_reserve(erase_boxes4, erase_boxes4->len + 4)) {
                    free(digits); free(grp_head); free(grp_tail); free(grp_len); free(dig_next);
                    free(col_buf); free(segs);
                    return -1;
                }
                kp_ivec_push(erase_boxes4, kp_max_i(0, fx0 - ep));
                kp_ivec_push(erase_boxes4, kp_max_i(0, fy0 - ep));
                kp_ivec_push(erase_boxes4, kp_min_i(sp->W, fx1 + ep));
                kp_ivec_push(erase_boxes4, kp_min_i(sp->H, fy1 + ep));
            }
        }
        free(digits); free(grp_head); free(grp_tail); free(grp_len); free(dig_next);
    }

    free(col_buf); free(segs);
    return 0;
}

KP_API int prune_page_numbers_u8(const uint8_t *src, uint8_t *dst, int w, int h) {
    if (!src || !dst || !valid_dims(w, h)) return -1;
    if (w < 200 || h < 280 || (double)h > (double)w * 2.5) return 0;

    size_t n_px = (size_t)w * (size_t)h;
    kp_photometry_t ph;
    if (kp_analyze_photometry_u8(src, w, h, &ph) != 0) return -1;
    if (ph.substrate_kind == KP_SUBSTRATE_FLAT) {
        /* Sparse folio-only flyleaf guard (< 0.5% ink area has q995 - q005 < 24):
         * recover exact affine-invariant [min_v, max_v] anchors when genuine ink exists! */
        uint8_t min_v = 255u, max_v = 0u;
        for (size_t i = 0; i < n_px; i++) {
            uint8_t v = src[i];
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        if ((int)max_v - (int)min_v < 24) return 0;
        ph.l_ink = (int)min_v;
        ph.l_paper = (int)max_v;
        ph.dyn_range = (int)max_v - (int)min_v;
        ph.substrate_kind = (ph.outer_med * 2 < (int)min_v + (int)max_v)
            ? KP_SUBSTRATE_DARK : KP_SUBSTRATE_LIGHT;
    }

    uint8_t *canon_buf = NULL;
    const uint8_t *scan_src = src;
    kp_photometry_t ph_scan = ph;
    /* Canonicalize illumination/contrast for folio detection so Lambertian lighting ramps &
     * darkened scans never blind folio ink thresholding (while still erasing onto original `src`!). */
    if (ph.plane_valid || ph.needs_lut) {
        canon_buf = (uint8_t *)malloc(n_px);
        if (!canon_buf) return -1;
        if (kp_canonicalize_photometry_u8(src, w, h, &ph, canon_buf) == 1) {
            scan_src = canon_buf;
            if (kp_analyze_photometry_u8(scan_src, w, h, &ph_scan) != 0) {
                free(canon_buf);
                return -1;
            }
        }
    }

    int32_t hist[256];
    int64_t btot = kp_border_ring_hist(scan_src, w, h, 0, 4, hist);
    double b_med = ph_scan.rim_recovered ? (double)ph_scan.inset_med
                                         : kp_hist_percentile_d(hist, 256, btot, 50.0);
    int dark_bg = (ph_scan.substrate_kind == KP_SUBSTRATE_DARK);
    int bg_fill = 255;
    int ink_thr = 200;
    if (dark_bg) {
        bg_fill = kp_clamp_i(kp_round_half_even_d(b_med), 0, kp_max_i(20, ph_scan.l_ink + 20));
        ink_thr = kp_min_i(240, kp_round_half_even_d(b_med) + kp_max_i(28, (ph_scan.dyn_range * 18) / 100));
    } else if (b_med >= (double)ph_scan.l_ink + 0.35 * (double)ph_scan.dyn_range) {
        bg_fill = kp_clamp_i(kp_round_half_even_d(b_med), 64, 255);
        int margin = kp_max_i(18, (ph_scan.dyn_range * 12) / 100);
        ink_thr = kp_max_i(ph_scan.l_ink + 10, kp_min_i(200, kp_round_half_even_d(b_med) - margin));
    } else {
        free(canon_buf);
        return 0;
    }

    uint8_t *ink_u8 = (uint8_t *)malloc(n_px);
    int *row_sums = (int *)malloc((size_t)h * sizeof(int));
    int *col_sums = (int *)malloc((size_t)w * sizeof(int));
    if (!ink_u8 || !row_sums || !col_sums) {
        free(ink_u8); free(row_sums); free(col_sums); free(canon_buf);
        return -1;
    }
    if (dark_bg) {
        for (size_t i = 0; i < n_px; i++) ink_u8[i] = (scan_src[i] > (uint8_t)ink_thr) ? 1u : 0u;
    } else {
        for (size_t i = 0; i < n_px; i++) ink_u8[i] = (scan_src[i] < (uint8_t)ink_thr) ? 1u : 0u;
    }
    free(canon_buf);
    canon_buf = NULL;

    strip_scanner_edge_lines_u8(ink_u8, w, h, 0);
    /* Peel confirmed thin flatbed scanner rims from ink_u8 so rims never mask corner folios */
    if (!dark_bg && (ph.rim_px[0] > 0 || ph.rim_px[1] > 0 || ph.rim_px[2] > 0 || ph.rim_px[3] > 0)) {
        int r_t = kp_clamp_i(ph.rim_px[0], 0, h / 4);
        int r_b = kp_clamp_i(ph.rim_px[1], 0, h / 4);
        int r_l = kp_clamp_i(ph.rim_px[2], 0, w / 4);
        int r_r = kp_clamp_i(ph.rim_px[3], 0, w / 4);
        for (int y = 0; y < r_t; y++) memset(ink_u8 + (size_t)y * (size_t)w, 0, (size_t)w);
        for (int y = h - r_b; y < h; y++) memset(ink_u8 + (size_t)y * (size_t)w, 0, (size_t)w);
        for (int y = 0; y < h; y++) {
            uint8_t *row = ink_u8 + (size_t)y * (size_t)w;
            for (int x = 0; x < r_l; x++) row[x] = 0u;
            for (int x = w - r_r; x < w; x++) row[x] = 0u;
        }
    }
    int tbox[4] = {0, 0, 0, 0};
    int has_ink = box_project_u8(ink_u8, NULL, w, h, 0, 0, w, h, row_sums, col_sums, NULL, NULL, tbox);
    if (has_ink <= 0) {
        free(ink_u8); free(row_sums); free(col_sums);
        return (has_ink < 0) ? -1 : 0;
    }
    int cx0 = tbox[0], cy0 = tbox[1], cx1 = tbox[2], cy1 = tbox[3];
    int cw = cx1 - cx0, ch = cy1 - cy0;
    int64_t page_total_ink = 0;
    for (int y = cy0; y < cy1; y++) page_total_ink += (int64_t)row_sums[y];
    free(row_sums);
    free(col_sums);

    if (cw < 140 || ch < 200 || ((double)page_total_ink / (double)((int64_t)cw * (int64_t)ch)) < 0.008) {
        /* Standalone bottom-margin folio on an otherwise blank flyleaf:
         * prune ONLY when all ink on the page sits strictly inside the bottom 10% margin,
         * clears outer page edges, satisfies glyph aspect & density bounds, and lies in the
         * left/center/right folio horizontal zone. */
        int min_fh_fl = kp_max_i(5, kp_round_half_even_d(0.0075 * (double)h));
        int max_fh_fl = kp_max_i(12, kp_round_half_even_d(0.028 * (double)h));
        int max_fw_fl = kp_max_i(24, kp_round_half_even_d(0.105 * (double)w));
        int fl_edge_x = kp_round_half_even_d(0.26 * (double)w);
        int fl_ctr_x = kp_round_half_even_d(0.39 * (double)w);
        int in_fl_x = (cx1 <= fl_edge_x) || (cx0 >= w - fl_edge_x)
                   || (cx0 >= fl_ctr_x && cx1 <= w - fl_ctr_x);
        double fl_dens = (cw > 0 && ch > 0) ? ((double)page_total_ink / (double)((int64_t)cw * (int64_t)ch)) : 0.0;
        double fl_max_dens = ((double)ch >= 2.2 * (double)cw) ? 1.00 : 0.88;
        int fl_aspect_ok = (cw <= kp_max_i(24, kp_round_half_even_d(4.2 * (double)ch)));
        int fl_dens_ok = (fl_dens >= 0.08 && fl_dens <= fl_max_dens);
        int fl_edge_ok = (cx0 >= 4 && cx1 <= w - 4 && cy1 <= h - 4);
        if (cy0 >= (h * 90) / 100 && ch >= min_fh_fl && ch <= max_fh_fl && cw <= max_fw_fl
            && in_fl_x && fl_aspect_ok && fl_dens_ok && fl_edge_ok) {
            int pad = kp_max_i(2, kp_round_half_even_d(2.0 * kp_max_d(0.45, (double)kp_max_i(w, h) / 1450.0)));
            int ex0 = kp_max_i(0, cx0 - pad), ey0 = kp_max_i(0, cy0 - pad);
            int ex1 = kp_min_i(w, cx1 + pad), ey1 = kp_min_i(h, cy1 + pad);
            /* Sample fill luminance directly from original `src` (never canonicalized `scan_src`)! */
            int32_t rhist[256];
            memset(rhist, 0, sizeof(rhist));
            int64_t rtot = 0;
            int rx0 = kp_max_i(0, ex0 - 6), ry0 = kp_max_i(0, ey0 - 6);
            int rx1 = kp_min_i(w, ex1 + 6), ry1 = kp_min_i(h, ey1 + 6);
            for (int y = ry0; y < ry1; y++) {
                const uint8_t *sr = src + (size_t)y * (size_t)w;
                for (int x = rx0; x < rx1; x++) {
                    if (x >= ex0 && x < ex1 && y >= ey0 && y < ey1) continue;
                    rhist[sr[x]]++;
                    rtot++;
                }
            }
            uint8_t fl_fill = (rtot > 0)
                ? (uint8_t)kp_clamp_i(kp_round_half_even_d(kp_hist_percentile_d(rhist, 256, rtot, 50.0)), 0, 255)
                : (uint8_t)kp_clamp_i(ph.rim_recovered ? ph.inset_med : bg_fill, 0, 255);
            if (dst != src) memcpy(dst, src, n_px);
            for (int y = ey0; y < ey1; y++) {
                memset(dst + (size_t)y * (size_t)w + (size_t)ex0, fl_fill, (size_t)(ex1 - ex0));
            }
            free(ink_u8);
            return 1;
        }
        free(ink_u8);
        return 0;
    }

    double dpi_scale = kp_max_d(0.45, (double)kp_max_i(w, h) / 1450.0);
    int ref_h = kp_max_i(ch, kp_round_half_even_d(0.85 * (double)h));
    int ref_w = kp_max_i(cw, kp_round_half_even_d(0.85 * (double)w));
    int zone_h = kp_max_i(32, kp_round_half_even_d(0.13 * (double)ch));

    kp_folio_spec_t sp;
    sp.W = w; sp.H = h;
    sp.cx0 = cx0; sp.cy0 = cy0; sp.cx1 = cx1; sp.cw = cw;
    sp.zy0 = kp_max_i(cy0, cy1 - zone_h); sp.zy1 = cy1;
    sp.x_zones[0][0] = cx0; sp.x_zones[0][1] = kp_min_i(cx1, cx0 + kp_round_half_even_d(0.26 * (double)cw));
    sp.x_zones[1][0] = kp_max_i(cx0, cx1 - kp_round_half_even_d(0.26 * (double)cw)); sp.x_zones[1][1] = cx1;
    sp.x_zones[2][0] = cx0 + kp_round_half_even_d(0.39 * (double)cw);
    sp.x_zones[2][1] = cx0 + kp_round_half_even_d(0.61 * (double)cw);
    sp.moat_h = kp_max_i(2, kp_round_half_even_d(0.0020 * (double)ch));
    sp.min_fh = kp_max_i(5, kp_round_half_even_d(0.0075 * (double)ref_h));
    sp.max_fh = kp_max_i(12, kp_round_half_even_d(0.028 * (double)ref_h));
    sp.max_fw = kp_max_i(24, kp_round_half_even_d(0.105 * (double)ref_w));
    sp.min_border_run = kp_max_i(24, kp_round_half_even_d(0.12 * (double)cw));
    sp.border_search = kp_max_i(18, kp_round_half_even_d(0.095 * (double)ch));
    sp.dust_px = kp_clamp_i(kp_round_half_even_d(0.000012 * (double)ref_w * (double)ref_h), 8, 64);
    sp.side_dust = kp_max_i(3, kp_round_half_even_d(3.0 * dpi_scale * dpi_scale));
    sp.max_gap = kp_max_i(4, kp_round_half_even_d(4.0 * dpi_scale));
    sp.b_skip_max = kp_max_i(2, kp_round_half_even_d(3.0 * dpi_scale));
    sp.dark_b_skip_max = kp_max_i(2, kp_round_half_even_d(2.0 * dpi_scale));
    sp.below_pad = kp_max_i(2, kp_round_half_even_d(4.0 * dpi_scale));
    sp.vy_pad = kp_max_i(2, kp_round_half_even_d(3.0 * dpi_scale));
    sp.erase_pad = kp_max_i(2, kp_round_half_even_d(2.0 * dpi_scale));
    sp.edge_g = kp_max_i(3, kp_round_half_even_d(0.0025 * (double)kp_min_i(w, h)));
    sp.dark_bg = dark_bg;

    kp_ivec_t erase_boxes4 = {0};
    int rc = 0;
    if (sp.zy1 - sp.zy0 > sp.moat_h + sp.min_fh) {
        rc = kp_find_folios_bottom(ink_u8, &sp, page_total_ink, &erase_boxes4);
    }
    if (rc == 0) {
        rc = kp_find_folios_vertical_side(ink_u8, &sp, &erase_boxes4);
    }
    free(ink_u8);
    if (rc != 0) {
        kp_ivec_free(&erase_boxes4);
        return -1;
    }
    int n_boxes = erase_boxes4.len / 4;
    if (n_boxes == 0) {
        kp_ivec_free(&erase_boxes4);
        return 0;
    }
    int erased_any = 0;
    for (int i = 0; i < n_boxes; i++) {
        int ex0 = erase_boxes4.data[i * 4 + 0];
        int ey0 = erase_boxes4.data[i * 4 + 1];
        int ex1 = erase_boxes4.data[i * 4 + 2];
        int ey1 = erase_boxes4.data[i * 4 + 3];
        /* Sample the local 6px surrounding paper ring around [ex0, ey0, ex1, ey1) so full-bleed
         * dark edges elsewhere on the page NEVER paint a gray blotch onto pure-white paper,
         * and textured dark artwork (e.g. hatched steel studs, clouds, foliage) NEVER gets erased
         * as a dark-margin folio! */
        int local_fill = bg_fill;
        int32_t lhist[256];
        memset(lhist, 0, sizeof(lhist));
        int64_t ltot = 0;
        int rpad = 6;
        int rx0 = kp_max_i(0, ex0 - rpad), rx1 = kp_min_i(w, ex1 + rpad);
        int ry0 = kp_max_i(0, ey0 - rpad), ry1 = kp_min_i(h, ey1 + rpad);
        for (int y = ry0; y < ry1; y++) {
            const uint8_t *sr = src + (size_t)y * (size_t)w;
            for (int x = rx0; x < rx1; x++) {
                if (y >= ey0 && y < ey1 && x >= ex0 && x < ex1) continue;
                lhist[sr[x]]++;
                ltot++;
            }
        }
        if (ltot >= 16) {
            if (dark_bg) {
                double lp25 = kp_hist_percentile_d(lhist, 256, ltot, 25.0);
                double lp50 = kp_hist_percentile_d(lhist, 256, ltot, 50.0);
                double lp75 = kp_hist_percentile_d(lhist, 256, ltot, 75.0);
                /* Dark-bg folio MUST sit inside a flat, truly dark margin ring (not hatched mid-dark art!) */
                int max_ring_med = kp_max_i(22, ph.l_ink + 22);
                if (lp50 > (double)max_ring_med || (lp75 - lp25) > 10.0) continue;
                local_fill = kp_clamp_i(kp_round_half_even_d(lp50), 0, 80);
            } else {
                double lp = kp_hist_percentile_d(lhist, 256, ltot, 75.0);
                local_fill = kp_clamp_i(kp_round_half_even_d(lp), 64, 255);
            }
        }
        if (!erased_any) {
            if (dst != src) memcpy(dst, src, n_px);
            erased_any = 1;
        }
        for (int y = ey0; y < ey1; y++) {
            memset(dst + (size_t)y * (size_t)w + (size_t)ex0, local_fill, (size_t)(ex1 - ex0));
        }
    }
    kp_ivec_free(&erase_boxes4);
    return erased_any ? 1 : 0;
}

/* =========================================================================
 * Outer-Margin 90-Degree Rotated Text / Translator Footnote Extraction (L2)
 * ========================================================================= */

typedef struct {
    int x0;
    int y0;
    int x1;
    int y1;
    int area;
    int cc_id;
} kp_mn_cc_t;

static void kp_mn_sort_ints(int *arr, int n) {
    for (int i = 1; i < n; i++) {
        int key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

static void kp_mn_sort_doubles(double *arr, int n) {
    for (int i = 1; i < n; i++) {
        double key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

/* Score how strongly a horizontally-oriented grayscale strip matches upright Latin typography.
 * Strictly 180-degree antisymmetric: score(rot_cw) == -score(rot_ccw) on symmetric line splits.
 * Fuses italic-deskewed left-vs-right glyph boundary smoothness, left-vs-right vertical stem
 * mass, baseline-vs-capline punctuation gravity, ascender/descender balance, and multi-line
 * ragged-right paragraph alignment. */
static double kp_mn_score_upright_u8(const uint8_t *img, int w, int h) {
    if (!img || !valid_dims(w, h) || w < 16 || h < 8) return 0.0;
    size_t np = 0u;
    if (!kp_mul_size((size_t)w, (size_t)h, &np) || np == 0u) return 0.0;
    int32_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0; i < np; i++) hist[img[i]]++;
    int bg = (int)kp_round_half_even_d(kp_hist_percentile_d(hist, 256, (int64_t)np, 75.0));
    int fg = (int)kp_round_half_even_d(kp_hist_percentile_d(hist, 256, (int64_t)np, 2.0));
    if (bg - fg < 16) return 0.0;
    int thr = (bg + fg) / 2;

    uint8_t *mask = (uint8_t *)malloc(np);
    int *row_cnt = (int *)calloc((size_t)h, sizeof(int));
    if (!mask || !row_cnt) {
        free(mask);
        free(row_cnt);
        return 0.0;
    }
    int peak = 1;
    for (int y = 0; y < h; y++) {
        const uint8_t *sr = img + (size_t)y * (size_t)w;
        uint8_t *mr = mask + (size_t)y * (size_t)w;
        int rc = 0;
        for (int x = 0; x < w; x++) {
            uint8_t v = (sr[x] < thr) ? 1u : 0u;
            mr[x] = v;
            rc += (int)v;
        }
        row_cnt[y] = rc;
        if (rc > peak) peak = rc;
    }

    int lthr = kp_max_i(2, (peak * 12) / 100);
    int ly0_arr[8], ly1_arr[8];
    int n_lines = 0;
    int in_l = 0, cur_y0 = 0;
    for (int y = 0; y < h; y++) {
        if (row_cnt[y] >= lthr && !in_l) {
            in_l = 1;
            cur_y0 = y;
        } else if (row_cnt[y] < lthr && in_l) {
            if (y - cur_y0 >= 5 && n_lines < 8) {
                ly0_arr[n_lines] = cur_y0;
                ly1_arr[n_lines] = y;
                n_lines++;
            }
            in_l = 0;
        }
    }
    if (in_l && h - cur_y0 >= 5 && n_lines < 8) {
        ly0_arr[n_lines] = cur_y0;
        ly1_arr[n_lines] = h;
        n_lines++;
    }
    if (n_lines == 0) {
        free(mask);
        free(row_cnt);
        return 0.0;
    }

    /* Multi-line ragged-right paragraph alignment cue */
    double ragged_score = 0.0;
    if (n_lines >= 2) {
        int lx0[8], lx1[8];
        int valid_spans = 0;
        for (int li = 0; li < n_lines; li++) {
            int fx = w, ex = -1;
            for (int y = ly0_arr[li]; y < ly1_arr[li]; y++) {
                const uint8_t *mr = mask + (size_t)y * (size_t)w;
                for (int x = 0; x < w; x++) {
                    if (mr[x]) {
                        if (x < fx) fx = x;
                        if (x > ex) ex = x;
                    }
                }
            }
            if (ex >= fx) {
                lx0[valid_spans] = fx;
                lx1[valid_spans] = ex;
                valid_spans++;
            }
        }
        if (valid_spans >= 2) {
            int lh0 = kp_max_i(1, ly1_arr[0] - ly0_arr[0]);
            int l_align = kp_abs_i(lx0[0] - lx0[valid_spans - 1]);
            int r_align = kp_abs_i(lx1[0] - lx1[valid_spans - 1]);
            int r_short = lx1[0] - lx1[valid_spans - 1];
            int l_short = lx0[0] - lx0[valid_spans - 1];
            if (r_short > lh0 && l_align * 2 < r_short) ragged_score += 2.5;
            else if (l_short > lh0 && r_align * 2 < l_short) ragged_score -= 2.5;
        }
    }

    int max_lh = 1;
    for (int li = 0; li < n_lines; li++) {
        int lh = ly1_arr[li] - ly0_arr[li];
        if (lh > max_lh) max_lh = lh;
    }
    int shear_pad = kp_max_i(8, max_lh);
    int col_buf_len = w + 2 * shear_pad + 4;
    int *col_acc = (int *)malloc((size_t)col_buf_len * sizeof(int));
    uint8_t *dmask = (uint8_t *)malloc((size_t)max_lh * (size_t)w);
    int32_t *lbls = (int32_t *)malloc((size_t)max_lh * (size_t)w * sizeof(int32_t));
    const int k_max_bb = 2048;
    int *bbs = (int *)malloc((size_t)k_max_bb * 5u * sizeof(int));
    if (!col_acc || !dmask || !lbls || !bbs) {
        free(col_acc); free(dmask); free(lbls); free(bbs);
        free(mask); free(row_cnt);
        return ragged_score;
    }

    double asc_score = 0.0;
    double asym_sum = 0.0;
    double stem_sum = 0.0;
    double punc_score = 0.0;

    for (int li = 0; li < n_lines; li++) {
        int ly0 = ly0_arr[li], ly1 = ly1_arr[li];
        int lh = ly1 - ly0;
        if (lh < 6) continue;

        /* Mixed-case ascender vs descender overhang around dense x-height band */
        int lmax = 1;
        for (int r = 0; r < lh; r++) {
            if (row_cnt[ly0 + r] > lmax) lmax = row_cnt[ly0 + r];
        }
        int d_first = -1, d_last = -1;
        int d_thr = (lmax * 45) / 100;
        for (int r = 0; r < lh; r++) {
            if (row_cnt[ly0 + r] >= d_thr) {
                if (d_first < 0) d_first = r;
                d_last = r;
            }
        }
        if (d_first >= 0) {
            double top_ov = (double)d_first / (double)lh;
            double bot_ov = (double)((lh - 1) - d_last) / (double)lh;
            asc_score += (top_ov - bot_ov) * 2.0;
        }

        /* Estimate optimal italic shear maximizing slanted vertical-stroke sharpness */
        double best_s = 0.0;
        int64_t best_sharp = -1;
        for (int si = -7; si <= 7; si++) {
            double s = (double)si * 0.05;
            memset(col_acc, 0, (size_t)col_buf_len * sizeof(int));
            for (int r = 0; r < lh; r++) {
                int dy = (lh - 1) - r;
                int dx = kp_round_half_even_d(s * (double)dy);
                const uint8_t *mr = mask + (size_t)(ly0 + r) * (size_t)w;
                for (int x = 0; x < w; x++) {
                    if (mr[x]) {
                        int k = x - dx + shear_pad;
                        if (k >= 0 && k < col_buf_len) col_acc[k]++;
                    }
                }
            }
            int64_t sharp = 0;
            for (int k = 0; k < col_buf_len; k++) {
                int64_t v = (int64_t)col_acc[k];
                sharp += v * v;
            }
            if (sharp > best_sharp) {
                best_sharp = sharp;
                best_s = s;
            }
        }

        /* Deskew single line into compact binary grid */
        memset(dmask, 0, (size_t)lh * (size_t)w);
        for (int r = 0; r < lh; r++) {
            int dy = (lh - 1) - r;
            int dx = kp_round_half_even_d(best_s * (double)dy);
            const uint8_t *mr = mask + (size_t)(ly0 + r) * (size_t)w;
            uint8_t *dr = dmask + (size_t)r * (size_t)w;
            for (int x = 0; x < w; x++) {
                if (mr[x]) {
                    int nx = x - dx;
                    if (nx >= 0 && nx < w) dr[nx] = 1u;
                }
            }
        }

        int tot_cc = cc_label_u8(dmask, w, lh, lbls, bbs, k_max_bb);
        int nc = (tot_cc > 0) ? kp_min_i(tot_cc, k_max_bb) : 0;
        for (int ci = 0; ci < nc; ci++) {
            int cx0 = bbs[ci * 5 + 0];
            int cy0 = bbs[ci * 5 + 1];
            int cx1 = bbs[ci * 5 + 2];
            int cy1 = bbs[ci * 5 + 3];
            int area = bbs[ci * 5 + 4];
            int gw = cx1 - cx0, gh = cy1 - cy0;
            if (area < 3) continue;
            if (gh * 100 <= lh * 45 && gw * 100 <= lh * 55) {
                double cy = 0.5 * (double)(cy0 + cy1) / (double)lh;
                if (cy >= 0.65) punc_score += 0.35;
                else if (cy <= 0.35) punc_score -= 0.35;
                continue;
            }
            if (gh * 2 < lh || gw < 3 || gw * 10 > lh * 14) continue;
            int32_t cid = (int32_t)(ci + 1);
            int sum_l = 0, sum_r = 0, rows_hit = 0;
            for (int r = cy0; r < cy1; r++) {
                const int32_t *lr = lbls + (size_t)r * (size_t)w;
                int fl = -1, fr = -1;
                for (int x = cx0; x < cx1; x++) {
                    if (lr[x] == cid) {
                        if (fl < 0) fl = x;
                        fr = x;
                    }
                }
                if (fl >= 0) {
                    sum_l += (fl - cx0);
                    sum_r += ((cx1 - 1) - fr);
                    rows_hit++;
                }
            }
            if (rows_hit < 5) continue;
            double rl = (double)sum_l / ((double)rows_hit * (double)gw);
            double rr = (double)sum_r / ((double)rows_hit * (double)gw);
            int q = kp_max_i(1, (gw * 30) / 100);
            int l_max_c = 0, r_max_c = 0;
            for (int x = cx0; x < cx0 + q; x++) {
                int c = 0;
                for (int r = cy0; r < cy1; r++) {
                    if (lbls[(size_t)r * (size_t)w + (size_t)x] == cid) c++;
                }
                if (c > l_max_c) l_max_c = c;
            }
            for (int x = cx1 - q; x < cx1; x++) {
                int c = 0;
                for (int r = cy0; r < cy1; r++) {
                    if (lbls[(size_t)r * (size_t)w + (size_t)x] == cid) c++;
                }
                if (c > r_max_c) r_max_c = c;
            }
            asym_sum += (rr - rl);
            stem_sum += ((double)(l_max_c - r_max_c) / (double)gh);
        }
    }

    free(col_acc); free(dmask); free(lbls); free(bbs);
    free(mask); free(row_cnt);
    return asym_sum + 0.6 * stem_sum + punc_score + asc_score + ragged_score;
}

KP_API int kp_extract_margin_notes_u8(
    const uint8_t *src,
    uint8_t *dst_cleaned,
    int w,
    int h,
    int *out_notes6,
    int max_notes
) {
    if (!src || !valid_dims(w, h) || max_notes < 0 || (max_notes > 0 && !out_notes6)) return -1;
    if (w < 200 || h < 200 || max_notes == 0) return 0;

    kp_photometry_t ph;
    if (kp_analyze_photometry_u8(src, w, h, &ph) != 0) return -1;
    if (ph.dyn_range < 24 || ph.substrate_kind == KP_SUBSTRATE_DARK) return 0;

    int ink_thr = kp_clamp_i(
        ph.l_ink + ((ph.l_paper - ph.l_ink) * 58) / 100,
        ph.l_ink + 12,
        kp_max_i(ph.l_ink + 12, ph.l_paper - 22)
    );
    int bg_fill = kp_clamp_i(ph.l_paper, 160, 255);

    int outer_w = kp_clamp_i(kp_round_half_even_d(0.14 * (double)w), 32, w / 3);
    int max_cc_h = kp_max_i(40, kp_round_half_even_d(0.11 * (double)h));
    int max_cc_w = kp_max_i(16, kp_round_half_even_d(0.045 * (double)w));
    int max_cc_area = kp_max_i(900, kp_round_half_even_d(0.0012 * (double)w * (double)h));
    int max_strip_w = kp_max_i(16, kp_round_half_even_d(0.095 * (double)w));
    int min_strip_h = kp_max_i(48, kp_round_half_even_d(0.14 * (double)h));
    int max_vgap = kp_max_i(36, kp_round_half_even_d(0.045 * (double)h));

    size_t strip_px = (size_t)outer_w * (size_t)h;
    uint8_t *mask = (uint8_t *)malloc(strip_px);
    int32_t *labels = (int32_t *)malloc(strip_px * sizeof(int32_t));
    const int k_max_bb = 4096;
    int *bboxes = (int *)malloc((size_t)k_max_bb * 5u * sizeof(int));
    kp_mn_cc_t *panel_ccs = (kp_mn_cc_t *)malloc((size_t)k_max_bb * sizeof(kp_mn_cc_t));
    kp_mn_cc_t *out_ccs = (kp_mn_cc_t *)malloc((size_t)k_max_bb * sizeof(kp_mn_cc_t));
    uint8_t *in_run = (uint8_t *)malloc((size_t)(k_max_bb + 1));
    int *col_cnt = (int *)malloc((size_t)outer_w * sizeof(int));
    if (!mask || !labels || !bboxes || !panel_ccs || !out_ccs || !in_run || !col_cnt) {
        free(mask); free(labels); free(bboxes);
        free(panel_ccs); free(out_ccs); free(in_run); free(col_cnt);
        return -1;
    }

    int n_found = 0;
    int copied_dst = 0;

    for (int side = 0; side <= 1 && n_found < max_notes; side++) {
        int sx = (side == 0) ? 0 : (w - outer_w);
        for (int y = 0; y < h; y++) {
            const uint8_t *sr = src + (size_t)y * (size_t)w + (size_t)sx;
            uint8_t *mr = mask + (size_t)y * (size_t)outer_w;
            for (int x = 0; x < outer_w; x++) {
                mr[x] = (sr[x] <= ink_thr) ? 1u : 0u;
            }
        }

        int tot_cc = cc_label_u8(mask, outer_w, h, labels, bboxes, k_max_bb);
        if (tot_cc < 16) continue;
        int nc = kp_min_i(tot_cc, k_max_bb);

        int n_pan = 0, n_small = 0;
        kp_mn_cc_t *dots_ccs = (kp_mn_cc_t *)malloc((size_t)nc * sizeof(kp_mn_cc_t));
        if (!dots_ccs) continue;
        int n_dots = 0;
        for (int i = 0; i < nc; i++) {
            int x0 = bboxes[i * 5 + 0], y0 = bboxes[i * 5 + 1];
            int x1 = bboxes[i * 5 + 2], y1 = bboxes[i * 5 + 3];
            int area = bboxes[i * 5 + 4];
            int cw = x1 - x0, ch = y1 - y0;
            int touches_inner = (side == 0) ? (x1 >= outer_w - 1) : (x0 <= 1);
            if (touches_inner || ch > max_cc_h || cw > max_cc_w || area > max_cc_area) {
                panel_ccs[n_pan].x0 = x0; panel_ccs[n_pan].y0 = y0;
                panel_ccs[n_pan].x1 = x1; panel_ccs[n_pan].y1 = y1;
                panel_ccs[n_pan].area = area; panel_ccs[n_pan].cc_id = i + 1;
                n_pan++;
            } else if (area >= 4 && cw >= 2 && ch >= 2) {
                out_ccs[n_small].x0 = x0; out_ccs[n_small].y0 = y0;
                out_ccs[n_small].x1 = x1; out_ccs[n_small].y1 = y1;
                out_ccs[n_small].area = area; out_ccs[n_small].cc_id = i + 1;
                n_small++;
            } else if (dots_ccs && area >= 1 && cw <= 8 && ch <= 8) {
                dots_ccs[n_dots].x0 = x0; dots_ccs[n_dots].y0 = y0;
                dots_ccs[n_dots].x1 = x1; dots_ccs[n_dots].y1 = y1;
                dots_ccs[n_dots].area = area; dots_ccs[n_dots].cc_id = i + 1;
                n_dots++;
            }
        }
        if (n_small < 16) { free(dots_ccs); continue; }

        /* Keep strictly outer-margin CCs separated by >= 1 clean pixel from overlapping panel CCs */
        int n_out = 0;
        for (int i = 0; i < n_small; i++) {
            kp_mn_cc_t c = out_ccs[i];
            int ok = 1;
            for (int p = 0; p < n_pan; p++) {
                if (c.y1 >= panel_ccs[p].y0 - 6 && c.y0 <= panel_ccs[p].y1 + 6) {
                    if (side == 0 && c.x1 + 1 > panel_ccs[p].x0) { ok = 0; break; }
                    if (side == 1 && c.x0 < panel_ccs[p].x1 + 1) { ok = 0; break; }
                }
            }
            if (ok) out_ccs[n_out++] = c;
        }
        if (n_out < 16) { free(dots_ccs); continue; }

        /* Exact D1-symmetric sort by (y0 asc, outer-distance asc) */
        for (int i = 1; i < n_out; i++) {
            kp_mn_cc_t key = out_ccs[i];
            int kdist = (side == 0) ? key.x0 : (outer_w - key.x1);
            int j = i - 1;
            while (j >= 0) {
                int jdist = (side == 0) ? out_ccs[j].x0 : (outer_w - out_ccs[j].x1);
                if (out_ccs[j].y0 > key.y0 || (out_ccs[j].y0 == key.y0 && jdist > kdist)) {
                    out_ccs[j + 1] = out_ccs[j];
                    j--;
                } else {
                    break;
                }
            }
            out_ccs[j + 1] = key;
        }

        /* Group into contiguous horizontally-aligned vertical column runs */
        uint8_t *used_cc = (uint8_t *)calloc((size_t)n_out, 1u);
        int max_hgap = kp_max_i(10, kp_round_half_even_d(0.015 * (double)w));
        for (int seed = 0; seed < n_out && n_found < max_notes; seed++) {
            if (!used_cc || used_cc[seed]) continue;
            used_cc[seed] = 1u;
            int rx0 = out_ccs[seed].x0, ry0 = out_ccs[seed].y0;
            int rx1 = out_ccs[seed].x1, ry1 = out_ccs[seed].y1;
            int r_count = 1;
            memset(in_run, 0, (size_t)(nc + 1));
            if (out_ccs[seed].cc_id > 0 && out_ccs[seed].cc_id <= nc) in_run[out_ccs[seed].cc_id] = 1u;
            int grew = 1;
            while (grew) {
                grew = 0;
                for (int k = seed + 1; k < n_out; k++) {
                    if (used_cc[k]) continue;
                    kp_mn_cc_t c = out_ccs[k];
                    if (c.y0 > ry1 + max_vgap) break;
                    if (c.y1 >= ry0 - max_vgap && c.x0 <= rx1 + max_hgap && c.x1 >= rx0 - max_hgap) {
                        int nrx0 = kp_min_i(rx0, c.x0), nrx1 = kp_max_i(rx1, c.x1);
                        int nry0 = kp_min_i(ry0, c.y0), nry1 = kp_max_i(ry1, c.y1);
                        if (nrx1 - nrx0 <= max_strip_w) {
                            /* Invariant: candidate margin-note box must NEVER bridge across or overlap any panel CC! */
                            int hits_panel = 0;
                            for (int p = 0; p < n_pan; p++) {
                                if (nrx0 < panel_ccs[p].x1 && nrx1 > panel_ccs[p].x0
                                    && nry0 < panel_ccs[p].y1 && nry1 > panel_ccs[p].y0) {
                                    hits_panel = 1;
                                    break;
                                }
                            }
                            if (!hits_panel) {
                                used_cc[k] = 1u;
                                rx0 = nrx0; rx1 = nrx1;
                                ry0 = nry0; ry1 = nry1;
                                if (c.cc_id > 0 && c.cc_id <= nc) in_run[c.cc_id] = 1u;
                                r_count++;
                                grew = 1;
                            }
                        }
                    }
                }
            }
            if (r_count < 16) continue;
            int rw = rx1 - rx0, rh = ry1 - ry0;
            if (rw < 8 || rw > max_strip_w) continue;
            if (rh < kp_max_i(min_strip_h, 5 * rw)) continue;

            /* Outer clearance: strictly outside run toward page edge must be blank (< 16 non-run ink px) */
            int outer_noise = 0;
            for (int y = ry0; y < ry1; y++) {
                const uint8_t *mr = mask + (size_t)y * (size_t)outer_w;
                if (side == 0) {
                    for (int x = 0; x < rx0; x++) outer_noise += (int)mr[x];
                } else {
                    for (int x = rx1; x < outer_w; x++) outer_noise += (int)mr[x];
                }
            }
            if (outer_noise >= 16) continue;

            /* Topological separation: every run-ink pixel's inner neighbor along the strip edge must
             * NOT touch any non-run ink, and the strip must sit cleanly outside the inner panel edge. */
            int bridged = 0;
            for (int y = ry0; y < ry1 && !bridged; y++) {
                const int32_t *lr = labels + (size_t)y * (size_t)outer_w;
                int edge_x = -1;
                if (side == 0) {
                    for (int x = rx1 - 1; x >= rx0; x--) {
                        int32_t cid = lr[x];
                        if (cid > 0 && cid <= nc && in_run[cid]) { edge_x = x; break; }
                    }
                    if (edge_x >= 0 && edge_x + 1 < outer_w) {
                        int32_t nb = lr[edge_x + 1];
                        if (nb > 0 && (nb > nc || !in_run[nb])) bridged = 1;
                    }
                } else {
                    for (int x = rx0; x < rx1; x++) {
                        int32_t cid = lr[x];
                        if (cid > 0 && cid <= nc && in_run[cid]) { edge_x = x; break; }
                    }
                    if (edge_x > 0) {
                        int32_t nb = lr[edge_x - 1];
                        if (nb > 0 && (nb > nc || !in_run[nb])) bridged = 1;
                    }
                }
            }
            if (bridged) continue;

            /* Continuous vertical moat invariant: there must exist at least ONE column strictly on
             * the inner side of the strip with <= 1 ink pixel across the entire vertical span [ry0, ry1).
             * Rejects full-bleed screentone/halftone art extending continuously across the margin! */
            int moat_win = kp_max_i(4, kp_round_half_even_d(0.012 * (double)w));
            int has_clean_moat = 0;
            if (side == 0) {
                int m_hi = kp_min_i(outer_w - 1, rx1 + moat_win);
                for (int mx = rx1; mx <= m_hi; mx++) {
                    int m_ink = 0;
                    for (int y = ry0; y < ry1; y++) {
                        m_ink += (int)mask[(size_t)y * (size_t)outer_w + (size_t)mx];
                        if (m_ink > 1) break;
                    }
                    if (m_ink <= 1) { has_clean_moat = 1; break; }
                }
            } else {
                int m_lo = kp_max_i(0, rx0 - 1 - moat_win);
                for (int mx = rx0 - 1; mx >= m_lo; mx--) {
                    int m_ink = 0;
                    for (int y = ry0; y < ry1; y++) {
                        m_ink += (int)mask[(size_t)y * (size_t)outer_w + (size_t)mx];
                        if (m_ink > 1) break;
                    }
                    if (m_ink <= 1) { has_clean_moat = 1; break; }
                }
            }
            if (!has_clean_moat) continue;

            /* Solid dark printed ink invariant (rejects pale mid-gray halftone stipple!) */
            {
                int32_t ihist[256];
                memset(ihist, 0, sizeof(ihist));
                int64_t itot = 0;
                for (int y = ry0; y < ry1; y++) {
                    const uint8_t *sr = src + (size_t)y * (size_t)w + (size_t)sx;
                    const int32_t *lr = labels + (size_t)y * (size_t)outer_w;
                    for (int x = rx0; x < rx1; x++) {
                        int32_t cid = lr[x];
                        if (cid > 0 && cid <= nc && in_run[cid]) {
                            ihist[sr[x]]++;
                            itot++;
                        }
                    }
                }
                int max_med_ink = ph.l_ink + ((ph.l_paper - ph.l_ink) * 42) / 100;
                if (itot < 64 || kp_hist_percentile_d(ihist, 256, itot, 50.0) > (double)max_med_ink) {
                    continue;
                }
            }

            /* Require real adjacent body/panel ink on the inner side across [ry0, ry1) */
            int body_rows = 0, sample_rows = 0;
            int bx0 = (side == 0) ? kp_min_i(w, sx + rx1 + 1) : 0;
            int bx1 = (side == 0) ? w : kp_max_i(0, sx + rx0 - 1);
            if (bx1 - bx0 < w / 3) continue;
            for (int y = ry0; y < ry1; y += 3) {
                const uint8_t *sr = src + (size_t)y * (size_t)w;
                int cnt = 0;
                for (int x = bx0; x < bx1; x += 2) {
                    if (sr[x] <= ink_thr) {
                        cnt++;
                        if (cnt >= 3) break;
                    }
                }
                if (cnt >= 3) body_rows++;
                sample_rows++;
            }
            if (sample_rows == 0 || body_rows * 10 < sample_rows) continue;

            /* Segment parallel vertical text lines (1..4 columns) strictly from run pixels */
            int peak_c = 1;
            for (int x = 0; x < rw; x++) {
                int c = 0;
                for (int y = ry0; y < ry1; y++) {
                    int32_t cid = labels[(size_t)y * (size_t)outer_w + (size_t)(rx0 + x)];
                    if (cid > 0 && cid <= nc && in_run[cid]) c++;
                }
                col_cnt[x] = c;
                if (c > peak_c) peak_c = c;
            }
            int lthr = kp_max_i(2, (peak_c * 5) / 100);
            int lx0_a[8], lx1_a[8];
            int n_vlines = 0;
            int in_vl = 0, vl0 = 0;
            for (int x = 0; x < rw; x++) {
                if (col_cnt[x] >= lthr && !in_vl) { in_vl = 1; vl0 = x; }
                else if (col_cnt[x] < lthr && in_vl) {
                    if (x - vl0 >= 5 && n_vlines < 8) {
                        lx0_a[n_vlines] = vl0; lx1_a[n_vlines] = x; n_vlines++;
                    }
                    in_vl = 0;
                }
            }
            if (in_vl && rw - vl0 >= 5 && n_vlines < 8) {
                lx0_a[n_vlines] = vl0; lx1_a[n_vlines] = rw; n_vlines++;
            }
            if (n_vlines < 1 || n_vlines > 4) continue;

            int min_lw = rw, max_lw = 0;
            for (int li = 0; li < n_vlines; li++) {
                int lw = lx1_a[li] - lx0_a[li];
                if (lw < min_lw) min_lw = lw;
                if (lw > max_lw) max_lw = lw;
            }
            if (max_lw > max_cc_w || max_lw > 2 * min_lw) continue;

            /* High-density horizontal-set text rhythm per line (occ >= 0.65) */
            int occ_ok = 1;
            for (int li = 0; li < n_vlines; li++) {
                int first_y = -1, last_y = -1, ink_rows = 0;
                for (int y = ry0; y < ry1; y++) {
                    const int32_t *lr = labels + (size_t)y * (size_t)outer_w + (size_t)rx0;
                    int hit = 0;
                    for (int x = lx0_a[li]; x < lx1_a[li]; x++) {
                        int32_t cid = lr[x];
                        if (cid > 0 && cid <= nc && in_run[cid]) { hit = 1; break; }
                    }
                    if (hit) {
                        if (first_y < 0) first_y = y;
                        last_y = y;
                        ink_rows++;
                    }
                }
                int span = (first_y >= 0) ? (last_y - first_y + 1) : 0;
                if (ink_rows < 10 || span <= 0 || ink_rows * 100 < span * 65) {
                    occ_ok = 0;
                    break;
                }
            }
            if (!occ_ok) continue;

            /* Glyph aspect & fill consistency (strictly separates 90-deg rotated text from 0-deg upright!) */
            int *gws = (int *)malloc((size_t)r_count * sizeof(int));
            int *ghs = (int *)malloc((size_t)r_count * sizeof(int));
            double *fills = (double *)malloc((size_t)r_count * sizeof(double));
            if (!gws || !ghs || !fills) {
                free(gws); free(ghs); free(fills);
                continue;
            }
            int ng = 0, max_gw = 0, real_stroke_ccs = 0;
            for (int k = 0; k < n_out; k++) {
                kp_mn_cc_t c = out_ccs[k];
                if (c.cc_id <= 0 || c.cc_id > nc || !in_run[c.cc_id]) continue;
                if (c.area < 8) continue;
                int gw = c.x1 - c.x0, gh = c.y1 - c.y0;
                gws[ng] = gw;
                ghs[ng] = gh;
                fills[ng] = (double)c.area / (double)(gw * gh);
                if (gw > max_gw) max_gw = gw;
                if (kp_max_i(gw, gh) >= 6 && c.area >= 14) real_stroke_ccs++;
                ng++;
            }
            int glyph_ok = 0;
            if (ng >= 14 && real_stroke_ccs * 10 >= ng * 6
                && max_gw <= kp_round_half_even_d(1.85 * (double)max_lw)) {
                kp_mn_sort_ints(gws, ng);
                kp_mn_sort_ints(ghs, ng);
                kp_mn_sort_doubles(fills, ng);
                double med_w = (ng & 1) ? (double)gws[ng / 2] : 0.5 * (double)(gws[ng / 2 - 1] + gws[ng / 2]);
                double med_h = (ng & 1) ? (double)ghs[ng / 2] : 0.5 * (double)(ghs[ng / 2 - 1] + ghs[ng / 2]);
                double med_f = (ng & 1) ? fills[ng / 2] : 0.5 * (fills[ng / 2 - 1] + fills[ng / 2]);
                if (med_w >= 1.05 * med_h && med_f >= 0.22 && med_f <= 0.90) {
                    glyph_ok = 1;
                }
            }
            free(gws); free(ghs); free(fills);
            if (!glyph_ok) continue;

            /* Retain tiny terminal punctuation (e.g. trailing '.') aligned strictly within [rx0, rx1) */
            if (dots_ccs) {
                int dot_pad = kp_max_i(8, max_lw);
                for (int di = 0; di < n_dots; di++) {
                    kp_mn_cc_t d = dots_ccs[di];
                    if (d.x0 >= rx0 && d.x1 <= rx1 && d.y1 >= ry0 - dot_pad && d.y0 <= ry1 + dot_pad) {
                        int nry0 = kp_min_i(ry0, d.y0), nry1 = kp_max_i(ry1, d.y1);
                        int hits_p = 0;
                        for (int p = 0; p < n_pan; p++) {
                            if (rx0 < panel_ccs[p].x1 && rx1 > panel_ccs[p].x0
                                && nry0 < panel_ccs[p].y1 && nry1 > panel_ccs[p].y0) {
                                hits_p = 1; break;
                            }
                        }
                        if (!hits_p) {
                            if (d.cc_id > 0 && d.cc_id <= nc) in_run[d.cc_id] = 1u;
                            ry0 = nry0;
                            ry1 = nry1;
                        }
                    }
                }
                rh = ry1 - ry0;
            }

            /* Extract isolated grayscale strip (bg-padded, ZERO leakage from adjacent panel border!) */
            int gx0 = sx + rx0, gy0 = ry0, gx1 = sx + rx1, gy1 = ry1;
            int pad = 2;
            int pw = rw + 2 * pad, ph_s = rh + 2 * pad;
            uint8_t *crop = (uint8_t *)malloc((size_t)pw * (size_t)ph_s);
            uint8_t *rot_cw = (uint8_t *)malloc((size_t)pw * (size_t)ph_s);
            uint8_t *rot_ccw = (uint8_t *)malloc((size_t)pw * (size_t)ph_s);
            if (!crop || !rot_cw || !rot_ccw) {
                free(crop); free(rot_cw); free(rot_ccw);
                continue;
            }
            memset(crop, bg_fill, (size_t)pw * (size_t)ph_s);
            for (int y = 0; y < rh; y++) {
                const uint8_t *sr = src + (size_t)(gy0 + y) * (size_t)w + (size_t)gx0;
                const int32_t *lr = labels + (size_t)(ry0 + y) * (size_t)outer_w + (size_t)rx0;
                uint8_t *dr = crop + (size_t)(y + pad) * (size_t)pw + (size_t)pad;
                for (int x = 0; x < rw; x++) {
                    int32_t cid = lr[x];
                    /* Keep run ink and background inside strip; mask any stray non-run corner speck */
                    if (cid > 0 && (cid > nc || !in_run[cid])) dr[x] = (uint8_t)bg_fill;
                    else dr[x] = sr[x];
                }
            }
            rotate_u8_90(crop, pw, ph_s, 1, rot_cw);
            rotate_u8_90(crop, pw, ph_s, 2, rot_ccw);
            double sc_cw = kp_mn_score_upright_u8(rot_cw, ph_s, pw);
            double sc_ccw = kp_mn_score_upright_u8(rot_ccw, ph_s, pw);
            free(crop); free(rot_cw); free(rot_ccw);

            if (kp_abs_d(sc_cw - sc_ccw) < 0.80) continue;
            int rot_dir = (sc_cw >= sc_ccw) ? 1 : 2;

            out_notes6[n_found * 6 + 0] = gx0;
            out_notes6[n_found * 6 + 1] = gy0;
            out_notes6[n_found * 6 + 2] = gx1;
            out_notes6[n_found * 6 + 3] = gy1;
            out_notes6[n_found * 6 + 4] = side;
            out_notes6[n_found * 6 + 5] = rot_dir;
            n_found++;

            if (dst_cleaned) {
                if (!copied_dst) {
                    if (dst_cleaned != src) memcpy(dst_cleaned, src, (size_t)w * (size_t)h);
                    copied_dst = 1;
                }
                /* Sample local surrounding paper color cleanly */
                int32_t lhist[256];
                memset(lhist, 0, sizeof(lhist));
                int64_t ltot = 0;
                int ex0 = kp_max_i(0, gx0 - 4), ex1 = kp_min_i(w, gx1 + 4);
                int ey0 = kp_max_i(0, gy0 - 4), ey1 = kp_min_i(h, gy1 + 4);
                for (int y = ey0; y < ey1; y++) {
                    const uint8_t *sr = src + (size_t)y * (size_t)w;
                    for (int x = ex0; x < ex1; x++) {
                        if (y >= gy0 && y < gy1 && x >= gx0 && x < gx1) continue;
                        if (sr[x] > ink_thr) {
                            lhist[sr[x]]++;
                            ltot++;
                        }
                    }
                }
                int local_fill = (ltot >= 16)
                    ? kp_clamp_i(kp_round_half_even_d(kp_hist_percentile_d(lhist, 256, ltot, 75.0)), 160, 255)
                    : bg_fill;
                /* Surgically erase strictly the run's pixels (plus 1px anti-alias halo clamped inside
                 * [gx0, gx1) x [gy0, gy1) and never overwriting non-run panel borders!). */
                for (int y = gy0; y < gy1; y++) {
                    uint8_t *dr = dst_cleaned + (size_t)y * (size_t)w;
                    const int32_t *lr = labels + (size_t)y * (size_t)outer_w;
                    for (int x = gx0; x < gx1; x++) {
                        int lx = x - sx;
                        int32_t cid = lr[lx];
                        if (cid > 0 && (cid > nc || !in_run[cid])) continue;
                        dr[x] = (uint8_t)local_fill;
                    }
                }
            }
        }
        free(used_cc);
        free(dots_ccs);
    }

    free(mask); free(labels); free(bboxes);
    free(panel_ccs); free(out_ccs); free(in_run); free(col_cnt);
    return n_found;
}
