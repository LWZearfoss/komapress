#include "kp_internal.h"

/* =========================================================================
 * L3 Orthogonal Speech-Bubble / Typography Cut Vetoes, Gutter Footnote
 * Absorption, Noisy Gutter Seam Selection & Detached Edge-Sliver Trimming.
 * ========================================================================= */

static inline double kp_patch_htrans_lt(const uint8_t *p, int stride, int r0, int r1, int c0, int c1, uint8_t thr) {
    int bh = r1 - r0, bw = c1 - c0;
    if (bh <= 0 || bw < 2) return 0.0;
    int64_t tr = 0;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = p + (size_t)r * (size_t)stride;
        int prev = (row[c0] < thr);
        for (int c = c0 + 1; c < c1; c++) {
            int cur = (row[c] < thr);
            if (cur != prev) tr++;
            prev = cur;
        }
    }
    return (double)tr / (double)((int64_t)bh * (int64_t)(bw - 1));
}

static inline double kp_patch_vtrans_lt(const uint8_t *p, int stride, int r0, int r1, int c0, int c1, uint8_t thr) {
    int bh = r1 - r0, bw = c1 - c0;
    if (bh < 2 || bw <= 0) return 0.0;
    int64_t tr = 0;
    for (int r = r0 + 1; r < r1; r++) {
        const uint8_t *cur = p + (size_t)r * (size_t)stride;
        const uint8_t *prv = p + (size_t)(r - 1) * (size_t)stride;
        for (int c = c0; c < c1; c++) {
            if ((cur[c] < thr) != (prv[c] < thr)) tr++;
        }
    }
    return (double)tr / (double)((int64_t)(bh - 1) * (int64_t)bw);
}

static inline double kp_patch_htrans_gt(const uint8_t *p, int stride, int r0, int r1, int c0, int c1, uint8_t thr) {
    int bh = r1 - r0, bw = c1 - c0;
    if (bh <= 0 || bw < 2) return 0.0;
    int64_t tr = 0;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = p + (size_t)r * (size_t)stride;
        int prev = (row[c0] > thr);
        for (int c = c0 + 1; c < c1; c++) {
            int cur = (row[c] > thr);
            if (cur != prev) tr++;
            prev = cur;
        }
    }
    return (double)tr / (double)((int64_t)bh * (int64_t)(bw - 1));
}

static inline double kp_patch_vtrans_gt(const uint8_t *p, int stride, int r0, int r1, int c0, int c1, uint8_t thr) {
    int bh = r1 - r0, bw = c1 - c0;
    if (bh < 2 || bw <= 0) return 0.0;
    int64_t tr = 0;
    for (int r = r0 + 1; r < r1; r++) {
        const uint8_t *cur = p + (size_t)r * (size_t)stride;
        const uint8_t *prv = p + (size_t)(r - 1) * (size_t)stride;
        for (int c = c0; c < c1; c++) {
            if ((cur[c] > thr) != (prv[c] > thr)) tr++;
        }
    }
    return (double)tr / (double)((int64_t)(bh - 1) * (int64_t)bw);
}

static int kp_veto_black_gutter_text(
    const uint8_t *patch,
    int ic0, int ic1,
    int bs, int be,
    int depth, int L,
    double dpi_scale,
    int flank_d
) {
    uint8_t *col_mask = (uint8_t *)calloc((size_t)L, 1u);
    int max_cl = L / 2 + 4;
    int *cl = (int *)malloc((size_t)max_cl * 2u * sizeof(int));
    if (!col_mask || !cl) {
        free(col_mask); free(cl);
        return 0;
    }

    /* Mode 1c: Localized bright-pixel clusters directly inside in_cut */
    int any_bright = 0;
    for (int r = ic0; r < ic1; r++) {
        const uint8_t *row = patch + (size_t)r * (size_t)L;
        for (int c = 0; c < L; c++) {
            if (row[c] > KP_WHITE_TEXT_THR) {
                col_mask[c] = 1u;
                any_bright = 1;
            }
        }
    }
    if (any_bright) {
        int c_gap = kp_max_i(8, kp_round_half_even_d(18.0 * dpi_scale));
        int pad_x = kp_max_i(6, kp_round_half_even_d(16.0 * dpi_scale));
        int n_cl = kp_cluster_indices_u8(col_mask, L, c_gap, cl, max_cl);
        if (n_cl > max_cl) n_cl = max_cl;
        int sa0 = kp_max_i(0, bs - flank_d), sa1 = kp_max_i(1, bs);
        int sb0 = kp_min_i(depth - 1, be), sb1 = kp_min_i(depth, be + flank_d);
        for (int i = 0; i < n_cl; i++) {
            int lx0 = kp_max_i(0, cl[i * 2] - pad_x);
            int lx1 = kp_min_i(L, cl[i * 2 + 1] + pad_x);
            if (lx1 - lx0 < 2) continue;
            int max_tr = 0;
            for (int r = ic0; r < ic1; r++) {
                const uint8_t *row = patch + (size_t)r * (size_t)L;
                int tr = 0;
                int prev = (row[lx0] > KP_WHITE_TEXT_THR);
                for (int c = lx0 + 1; c < lx1; c++) {
                    int cur = (row[c] > KP_WHITE_TEXT_THR);
                    if (cur != prev) tr++;
                    prev = cur;
                }
                if (tr > max_tr) max_tr = tr;
            }
            if (max_tr < 4) continue;
            if (sa1 <= sa0 || sb1 <= sb0) continue;
            if (kp_patch_frac_le(patch, L, sa0, sa1, lx0, lx1, KP_BLACK_CONTENT_THR) >= 0.42
                && kp_patch_frac_le(patch, L, sb0, sb1, lx0, lx1, KP_BLACK_CONTENT_THR) >= 0.42
                && kp_patch_frac_ge(patch, L, sa0, sa1, lx0, lx1, KP_PAPER_WHITE_THR) >= 0.03
                && kp_patch_frac_ge(patch, L, sb0, sb1, lx0, lx1, KP_PAPER_WHITE_THR) >= 0.03) {
                free(col_mask); free(cl);
                return 1;
            }
        }
    }

    /* Mode 1d: Between-word / between-line white text straddling a narrow solid-black gutter */
    if ((be - bs) > kp_max_i(10, kp_round_half_even_d(12.0 * dpi_scale)) || bs < 2 || be > depth - 2) {
        free(col_mask); free(cl);
        return 0;
    }
    int sa0 = kp_max_i(0, bs - flank_d), sa1 = bs;
    int sb0 = be, sb1 = kp_min_i(depth, be + flank_d);
    if (sa1 - sa0 < 2 || sb1 - sb0 < 2) {
        free(col_mask); free(cl);
        return 0;
    }
    memset(col_mask, 0, (size_t)L);
    int any_both = 0;
    for (int c = 0; c < L; c++) {
        int ha = 0, hb = 0;
        for (int r = sa0; r < sa1; r++) {
            if (patch[(size_t)r * (size_t)L + (size_t)c] > KP_WHITE_TEXT_THR) { ha = 1; break; }
        }
        if (!ha) continue;
        for (int r = sb0; r < sb1; r++) {
            if (patch[(size_t)r * (size_t)L + (size_t)c] > KP_WHITE_TEXT_THR) { hb = 1; break; }
        }
        if (hb) {
            col_mask[c] = 1u;
            any_both = 1;
        }
    }
    if (!any_both) {
        free(col_mask); free(cl);
        return 0;
    }

    int w_gap = kp_max_i(6, kp_round_half_even_d(9.0 * dpi_scale));
    int min_cw = kp_max_i(6, kp_round_half_even_d(10.0 * dpi_scale));
    int max_cw = kp_max_i(72, (int)(0.45 * (double)L));
    int sep_d = kp_max_i(3, kp_round_half_even_d(4.0 * dpi_scale));
    int sep_w = kp_max_i(3, kp_round_half_even_d(3.0 * dpi_scale));
    int n_cl = kp_cluster_indices_u8(col_mask, L, w_gap, cl, max_cl);
    if (n_cl > max_cl) n_cl = max_cl;
    int sr0 = kp_max_i(0, bs - sep_d), sr1 = kp_min_i(depth, be + sep_d);

    for (int i = 0; i < n_cl; i++) {
        int cx0 = cl[i * 2], cx1 = cl[i * 2 + 1];
        int cw = cx1 - cx0;
        if (cw < min_cw || cw > max_cw) continue;
        int top_ok = (cx0 <= 1) || (kp_patch_frac_le(patch, L, sr0, sr1, kp_max_i(0, cx0 - sep_w), cx0, KP_BLACK_CONTENT_THR) >= 0.85);
        int bot_ok = (cx1 >= L - 1) || (kp_patch_frac_le(patch, L, sr0, sr1, cx1, kp_min_i(L, cx1 + sep_w), KP_BLACK_CONTENT_THR) >= 0.85);
        if (!top_ok || !bot_ok) continue;
        double dba = kp_patch_frac_le(patch, L, sa0, sa1, cx0, cx1, KP_BLACK_CONTENT_THR);
        double dbb = kp_patch_frac_le(patch, L, sb0, sb1, cx0, cx1, KP_BLACK_CONTENT_THR);
        double wa = kp_patch_frac_gt(patch, L, sa0, sa1, cx0, cx1, KP_WHITE_TEXT_THR);
        double wb = kp_patch_frac_gt(patch, L, sb0, sb1, cx0, cx1, KP_WHITE_TEXT_THR);
        if (dba >= 0.22 && dbb >= 0.22 && wa >= 0.08 && wa <= 0.78 && wb >= 0.08 && wb <= 0.78) {
            double twa = kp_max_d(
                kp_patch_htrans_gt(patch, L, sa0, sa1, cx0, cx1, KP_WHITE_TEXT_THR),
                kp_patch_vtrans_gt(patch, L, sa0, sa1, cx0, cx1, KP_WHITE_TEXT_THR));
            double twb = kp_max_d(
                kp_patch_htrans_gt(patch, L, sb0, sb1, cx0, cx1, KP_WHITE_TEXT_THR),
                kp_patch_vtrans_gt(patch, L, sb0, sb1, cx0, cx1, KP_WHITE_TEXT_THR));
            if (twa >= 0.08 && twb >= 0.08) {
                free(col_mask); free(cl);
                return 1;
            }
        }
    }
    free(col_mask); free(cl);
    return 0;
}

static int kp_veto_white_borderless_bubble(
    const uint8_t *patch,
    int icc0, int icc1,
    int bs, int be,
    int depth, int L,
    int max_dim,
    double dpi_scale,
    int flank_d
) {
    int max_gap = kp_max_i(18, kp_round_half_even_d(0.025 * (double)max_dim));
    if ((be - bs) > max_gap || bs < 2 || be > depth - 2) return 0;
    int sa0 = kp_max_i(0, bs - flank_d), sa1 = bs;
    int sb0 = be, sb1 = kp_min_i(depth, be + flank_d);
    if (sa1 - sa0 < 2 || sb1 - sb0 < 2) return 0;

    int edge_d = kp_max_i(5, kp_round_half_even_d(5.0 * dpi_scale));
    int ea0 = kp_max_i(0, bs - edge_d), ea1 = bs;
    int eb0 = be, eb1 = kp_min_i(depth, be + edge_d);
    int eah = ea1 - ea0, ebh = eb1 - eb0;
    int border_run = kp_max_i(24, kp_round_half_even_d(48.0 * dpi_scale));

    uint8_t *ea_b = (uint8_t *)malloc((size_t)kp_max_i(1, eah) * (size_t)L);
    uint8_t *eb_b = (uint8_t *)malloc((size_t)kp_max_i(1, ebh) * (size_t)L);
    uint8_t *bcol_a = (uint8_t *)malloc((size_t)L);
    uint8_t *bcol_b = (uint8_t *)malloc((size_t)L);
    uint8_t *both_dark = (uint8_t *)calloc((size_t)L, 1u);
    int max_cl = L / 2 + 4;
    int *cl = (int *)malloc((size_t)max_cl * 2u * sizeof(int));
    if (!ea_b || !eb_b || !bcol_a || !bcol_b || !both_dark || !cl) {
        free(ea_b); free(eb_b); free(bcol_a); free(bcol_b); free(both_dark); free(cl);
        return 0;
    }

    for (int r = 0; r < eah; r++) {
        const uint8_t *src = patch + (size_t)(ea0 + r) * (size_t)L;
        uint8_t *dst = ea_b + (size_t)r * (size_t)L;
        for (int c = 0; c < L; c++) dst[c] = (src[c] < KP_DARK_BORDER_THR) ? 1u : 0u;
    }
    for (int r = 0; r < ebh; r++) {
        const uint8_t *src = patch + (size_t)(eb0 + r) * (size_t)L;
        uint8_t *dst = eb_b + (size_t)r * (size_t)L;
        for (int c = 0; c < L; c++) dst[c] = (src[c] < KP_DARK_BORDER_THR) ? 1u : 0u;
    }
    kp_border_col_mask_u8(ea_b, eah, L, border_run, bcol_a);
    kp_border_col_mask_u8(eb_b, ebh, L, border_run, bcol_b);

    int any_bd = 0;
    for (int c = 0; c < L; c++) {
        if (bcol_a[c] || bcol_b[c]) continue;
        int ha = 0, hb = 0;
        for (int r = sa0; r < sa1; r++) {
            if (patch[(size_t)r * (size_t)L + (size_t)c] < KP_BUBBLE_INK_THR) { ha = 1; break; }
        }
        if (!ha) continue;
        for (int r = sb0; r < sb1; r++) {
            if (patch[(size_t)r * (size_t)L + (size_t)c] < KP_BUBBLE_INK_THR) { hb = 1; break; }
        }
        if (hb) {
            both_dark[c] = 1u;
            any_bd = 1;
        }
    }
    if (!any_bd) {
        free(ea_b); free(eb_b); free(bcol_a); free(bcol_b); free(both_dark); free(cl);
        return 0;
    }

    int merge_gap = kp_max_i(8, kp_round_half_even_d(14.0 * dpi_scale));
    double min_t = kp_clamp_d(0.04 / dpi_scale, 0.015, 0.06);
    int min_cw = kp_max_i(12, kp_round_half_even_d(24.0 * dpi_scale));
    int max_cw = kp_max_i(180, (int)(0.60 * (double)L));
    int n_cl = kp_cluster_indices_u8(both_dark, L, merge_gap, cl, max_cl);
    if (n_cl > max_cl) n_cl = max_cl;

    int hit = 0;
    for (int i = 0; i < n_cl && !hit; i++) {
        int cx0 = cl[i * 2], cx1 = cl[i * 2 + 1];
        int cw = cx1 - cx0;
        if (cw < min_cw || cw > max_cw) continue;
        if (kp_patch_frac_ge(patch, L, icc0, icc1, cx0, cx1, KP_PAPER_WHITE_THR) < 0.96) continue;
        if (cw >= border_run) {
            int has_b = 0;
            for (int r = 0; r < eah && !has_b; r++) {
                if (kp_line_is_continuous_border_u8(ea_b + (size_t)r * (size_t)L + (size_t)cx0, cw, 0.50)) has_b = 1;
            }
            for (int r = 0; r < ebh && !has_b; r++) {
                if (kp_line_is_continuous_border_u8(eb_b + (size_t)r * (size_t)L + (size_t)cx0, cw, 0.50)) has_b = 1;
            }
            if (has_b) continue;
        }
        double swa = kp_patch_frac_ge(patch, L, sa0, sa1, cx0, cx1, KP_PAPER_WHITE_THR);
        double swb = kp_patch_frac_ge(patch, L, sb0, sb1, cx0, cx1, KP_PAPER_WHITE_THR);
        double sda = kp_patch_frac_lt(patch, L, sa0, sa1, cx0, cx1, KP_BUBBLE_INK_THR);
        double sdb = kp_patch_frac_lt(patch, L, sb0, sb1, cx0, cx1, KP_BUBBLE_INK_THR);
        if (swa >= 0.35 && swb >= 0.35 && sda >= 0.04 && sda <= 0.62 && sdb >= 0.04 && sdb <= 0.62) {
            double ta = kp_patch_htrans_lt(patch, L, sa0, sa1, cx0, cx1, KP_DARK_BORDER_THR);
            double tb = kp_patch_htrans_lt(patch, L, sb0, sb1, cx0, cx1, KP_DARK_BORDER_THR);
            if (ta >= min_t && tb >= min_t) hit = 1;
        }
    }

    free(ea_b); free(eb_b); free(bcol_a); free(bcol_b); free(both_dark); free(cl);
    return hit;
}

static int kp_is_wide_foreground_bridge(
    const uint8_t *patch, int bs, int be, int depth, int x0, int x1, int L, double dpi_scale
) {
    if ((x1 - x0) < kp_max_i(28, (int)(0.085 * (double)L))) return 0;
    int br_d = kp_max_i(4, kp_round_half_even_d(8.0 * dpi_scale));
    int a0 = kp_max_i(0, bs - br_d), a1 = kp_max_i(1, bs);
    int b0 = kp_min_i(depth - 1, be), b1 = kp_min_i(depth, be + br_d);
    if (a1 <= a0 || b1 <= b0) return 0;
    return (kp_patch_frac_lt(patch, L, a0, a1, x0, x1, 185u) >= 0.35
            && kp_patch_frac_lt(patch, L, b0, b1, x0, x1, 185u) >= 0.35) ? 1 : 0;
}

static int kp_is_local_dust_sealed(
    const uint8_t *patch, int bs, int be, int depth, int x0, int x1, int L, int edge_d, double dpi_scale
) {
    int sx0 = kp_max_i(0, x0 - 2), sx1 = kp_min_i(L, x1 + 2);
    if (sx1 <= sx0) return 0;
    int ea0 = kp_max_i(0, bs - edge_d), ea1 = kp_max_i(1, bs);
    int eb0 = kp_min_i(depth - 1, be), eb1 = kp_min_i(depth, be + edge_d);
    double ea_max = 0.0, eb_max = 0.0;
    for (int r = ea0; r < ea1; r++) {
        double f = kp_patch_frac_lt(patch, L, r, r + 1, sx0, sx1, KP_DARK_BORDER_THR);
        if (f > ea_max) ea_max = f;
    }
    for (int r = eb0; r < eb1; r++) {
        double f = kp_patch_frac_lt(patch, L, r, r + 1, sx0, sx1, KP_DARK_BORDER_THR);
        if (f > eb_max) eb_max = f;
    }
    if (ea_max >= 0.60 && eb_max >= 0.60) return 1;
    int thin_speck = ((x1 - x0) <= kp_max_i(4, kp_round_half_even_d(4.0 * dpi_scale)));
    return (thin_speck && (ea_max >= 0.90 || eb_max >= 0.90)) ? 1 : 0;
}

static int kp_veto_direct_or_vertical_note(
    const uint8_t *patch, int tr0, int tr1,
    int sa0, int sa1, int sb0, int sb1,
    int bs, int be, int depth, int L,
    int x0, int x1, int lx0, int lx1,
    int pad_x, int flank_d, double dpi_scale,
    int mode1b_min_cw, int mode1b_max_cw
) {
    int max_trans = 0;
    if (lx1 - lx0 >= 2) {
        for (int r = tr0; r < tr1; r++) {
            const uint8_t *row = patch + (size_t)r * (size_t)L;
            int tr = 0;
            int prev = (row[lx0] < 165u);
            for (int c = lx0 + 1; c < lx1; c++) {
                int cur = (row[c] < 165u);
                if (cur != prev) tr++;
                prev = cur;
            }
            if (tr > max_trans) max_trans = tr;
        }
    }

    double wa = kp_patch_frac_ge(patch, L, sa0, sa1, lx0, lx1, KP_PAPER_WHITE_THR);
    double wb = kp_patch_frac_ge(patch, L, sb0, sb1, lx0, lx1, KP_PAPER_WHITE_THR);
    double da = kp_patch_frac_lt(patch, L, sa0, sa1, lx0, lx1, KP_BUBBLE_INK_THR);
    double db = kp_patch_frac_lt(patch, L, sb0, sb1, lx0, lx1, KP_BUBBLE_INK_THR);
    if ((max_trans >= 4 && wa >= 0.42 && wb >= 0.42 && da >= 0.03 && db >= 0.03)
        || (max_trans >= 8 && wa >= 0.30 && wb >= 0.30 && da >= 0.12 && db >= 0.12
            && kp_patch_frac_ge(patch, L, sa0, sa1, lx0, lx1, 185u) >= 0.55
            && kp_patch_frac_ge(patch, L, sb0, sb1, lx0, lx1, 185u) >= 0.55)) {
        return 1;
    }

    int cw = x1 - x0;
    /* Mode 1e: Inverted dark speech bubble straddling a white gutter */
    if (cw >= kp_max_i(20, kp_round_half_even_d(28.0 * dpi_scale))) {
        int ca0 = kp_max_i(0, bs - flank_d), ca1 = kp_max_i(1, bs);
        int cb0 = kp_min_i(depth - 1, be), cb1 = kp_min_i(depth, be + flank_d);
        int cc0 = kp_max_i(0, bs), cc1 = kp_min_i(depth, kp_max_i(bs + 1, be));
        if (ca1 > ca0 && cb1 > cb0 && cc1 > cc0
            && kp_patch_frac_le(patch, L, cc0, cc1, x0, x1, 55u) >= 0.35
            && kp_patch_frac_le(patch, L, ca0, ca1, x0, x1, 55u) >= 0.25
            && kp_patch_frac_le(patch, L, cb0, cb1, x0, x1, 55u) >= 0.25
            && kp_patch_frac_gt(patch, L, ca0, ca1, x0, x1, KP_WHITE_TEXT_THR) >= 0.03
            && kp_patch_frac_gt(patch, L, cb0, cb1, x0, x1, KP_WHITE_TEXT_THR) >= 0.03) {
            return 1;
        }
    }

    if (cw < kp_max_i(6, kp_round_half_even_d(6.0 * dpi_scale)) || cw > mode1b_max_cw) return 0;
    int tx_pad = kp_min_i(pad_x, kp_max_i(4, cw / 3));
    int tx0 = kp_max_i(0, x0 - tx_pad), tx1 = kp_min_i(L, x1 + tx_pad);
    int ta0 = kp_max_i(0, bs - flank_d), ta1 = kp_max_i(1, bs);
    int tb0 = kp_min_i(depth - 1, be), tb1 = kp_min_i(depth, be + flank_d);
    if (ta1 - ta0 < 2 || tb1 - tb0 < 2 || tx1 - tx0 < 2) return 0;

    double twa = kp_patch_frac_ge(patch, L, ta0, ta1, tx0, tx1, KP_PAPER_WHITE_THR);
    double twb = kp_patch_frac_ge(patch, L, tb0, tb1, tx0, tx1, KP_PAPER_WHITE_THR);
    double tda = kp_patch_frac_lt(patch, L, ta0, ta1, tx0, tx1, KP_BUBBLE_INK_THR);
    double tdb = kp_patch_frac_lt(patch, L, tb0, tb1, tx0, tx1, KP_BUBBLE_INK_THR);
    if (!(twa >= 0.35 && twb >= 0.35 && tda >= 0.05 && tda <= 0.62 && tdb >= 0.05 && tdb <= 0.62)) return 0;

    double ta = kp_patch_htrans_lt(patch, L, ta0, ta1, tx0, tx1, KP_DARK_BORDER_THR);
    double tb = kp_patch_htrans_lt(patch, L, tb0, tb1, tx0, tx1, KP_DARK_BORDER_THR);
    double va = kp_patch_vtrans_lt(patch, L, ta0, ta1, tx0, tx1, KP_DARK_BORDER_THR);
    double vb = kp_patch_vtrans_lt(patch, L, tb0, tb1, tx0, tx1, KP_DARK_BORDER_THR);
    if (cw < mode1b_min_cw) {
        return (va >= 0.045 && vb >= 0.045 && ta >= 0.02 && tb >= 0.02) ? 1 : 0;
    }
    return (ta >= 0.035 && tb >= 0.035 && va >= 0.005 && vb >= 0.005) ? 1 : 0;
}

static int kp_veto_continuous_perp_frame(
    const uint8_t *patch, int bs, int be, int depth, int L, double dpi_scale, int dark_thr, int gutter_thr
) {
    int frame_flank = kp_max_i(10, kp_round_half_even_d(16.0 * dpi_scale));
    int v0 = kp_max_i(0, bs - frame_flank), v1 = kp_min_i(depth, be + frame_flank);
    int vh = v1 - v0;
    if (vh < (be - bs) + kp_max_i(16, kp_round_half_even_d(24.0 * dpi_scale))) return 0;
    int edge_w = kp_max_i(8, kp_min_i(L / 4, kp_round_half_even_d(0.03 * (double)L)));
    if (edge_w < 3) return 0;
    int thick_ok = ((be - bs) >= kp_max_i(4, kp_round_half_even_d(4.0 * dpi_scale)));
    int in_s = bs - v0;
    int in_e = kp_max_i(bs + 1, be) - v0;
    int thin_sides = 0;

    uint8_t *wall_cols = (uint8_t *)malloc((size_t)edge_w);
    int *wcl = (int *)malloc((size_t)(edge_w + 4) * sizeof(int));
    if (!wall_cols || !wcl) {
        free(wall_cols); free(wcl);
        return 0;
    }

    int sides[2][2] = {{0, edge_w}, {L - edge_w, L}};
    for (int side = 0; side < 2; side++) {
        int c0 = sides[side][0], c1 = sides[side][1];
        int sw = c1 - c0;
        if (thick_ok) {
            int any_w = 0;
            for (int c = 0; c < sw; c++) {
                int all_d = 1;
                for (int r = v0; r < v1; r++) {
                    if (patch[(size_t)r * (size_t)L + (size_t)(c0 + c)] >= (uint8_t)dark_thr) {
                        all_d = 0;
                        break;
                    }
                }
                wall_cols[c] = (uint8_t)all_d;
                if (all_d) any_w = 1;
            }
            if (any_w) {
                int ncl = kp_cluster_indices_u8(wall_cols, sw, 1, wcl, edge_w / 2 + 2);
                for (int i = 0; i < ncl; i++) {
                    int ws = wcl[i * 2], we = wcl[i * 2 + 1];
                    if (we - ws < 3) continue;
                    int abs_s = c0 + ws, abs_e = c0 + we;
                    int in_c0 = (side == 0) ? abs_e : kp_max_i(0, abs_s - 4);
                    int in_c1 = (side == 0) ? kp_min_i(L, abs_e + 4) : abs_s;
                    int ha = 0, hb = 0;
                    for (int r = v0; r < bs && !ha; r++) {
                        for (int c = in_c0; c < in_c1; c++) {
                            if (patch[(size_t)r * (size_t)L + (size_t)c] < (uint8_t)gutter_thr) { ha = 1; break; }
                        }
                    }
                    for (int r = be; r < v1 && !hb; r++) {
                        for (int c = in_c0; c < in_c1; c++) {
                            if (patch[(size_t)r * (size_t)L + (size_t)c] < (uint8_t)gutter_thr) { hb = 1; break; }
                        }
                    }
                    if (ha && hb) {
                        free(wall_cols); free(wcl);
                        return 1;
                    }
                }
            }
        }
        int k_lim = kp_max_i(1, sw - 2);
        int side_thin = 0;
        for (int k = 0; k < k_lim && !side_thin; k++) {
            int k_end = kp_min_i(sw, k + 3);
            int in_all = 1;
            int tot_hit = 0;
            for (int r = 0; r < vh; r++) {
                const uint8_t *row = patch + (size_t)(v0 + r) * (size_t)L + (size_t)c0;
                int any_k = 0;
                for (int c = k; c < k_end; c++) {
                    if (row[c] < (uint8_t)dark_thr) { any_k = 1; break; }
                }
                if (any_k) tot_hit++;
                else if (r >= in_s && r < in_e) in_all = 0;
            }
            if (in_all && (double)tot_hit / (double)vh >= 0.92) side_thin = 1;
        }
        if (side_thin) thin_sides++;
    }
    free(wall_cols); free(wcl);

    if (thin_sides < 2) return 0;
    for (int r = v0; r < bs; r++) {
        for (int c = edge_w; c < L - edge_w; c++) {
            if (patch[(size_t)r * (size_t)L + (size_t)c] < (uint8_t)gutter_thr) return 1;
        }
    }
    for (int r = be; r < v1; r++) {
        for (int c = edge_w; c < L - edge_w; c++) {
            if (patch[(size_t)r * (size_t)L + (size_t)c] < (uint8_t)gutter_thr) return 1;
        }
    }
    return 0;
}

static int kp_has_spanning_border_rect(
    const uint8_t *patch, int L, int r0, int r1, int c0, int c1, uint8_t *row_buf
) {
    int gw = c1 - c0;
    if (r1 <= r0 || gw < 16) return 0;
    int end_pad = (gw < 4) ? gw : 4;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = patch + (size_t)r * (size_t)L + (size_t)c0;
        int l_any = 0, r_any = 0;
        for (int c = 0; c < gw; c++) {
            uint8_t b = (row[c] < KP_DARK_BORDER_THR) ? 1u : 0u;
            row_buf[c] = b;
            if (b) {
                if (c < end_pad) l_any = 1;
                if (c >= gw - end_pad) r_any = 1;
            }
        }
        if (l_any && r_any && kp_line_is_continuous_border_u8(row_buf, gw, 0.50)) return 1;
    }
    return 0;
}

static int kp_span_is_straddling_bubble(
    const uint8_t *patch, int ic0, int ic1, int bs, int be, int depth, int L,
    int a, int b, int min_gap_m2, int max_gap_m2, int edge_d, int flank_d,
    double min_white, int boundary, uint8_t *row_buf
) {
    int gw = b - a;
    if (gw < min_gap_m2 || gw > max_gap_m2) return 0;
    if (kp_patch_frac_ge(patch, L, ic0, ic1, a, b, KP_PAPER_WHITE_THR) < min_white) return 0;
    int ea0 = kp_max_i(0, bs - edge_d), ea1 = kp_max_i(1, bs);
    int eb0 = kp_min_i(depth - 1, be), eb1 = kp_min_i(depth, be + edge_d);
    if (kp_has_spanning_border_rect(patch, L, ea0, ea1, a, b, row_buf)
        || kp_has_spanning_border_rect(patch, L, eb0, eb1, a, b, row_buf)) {
        return 0;
    }
    int sa0 = kp_max_i(0, bs - flank_d), sa1 = kp_max_i(1, bs);
    int sb0 = kp_min_i(depth - 1, be), sb1 = kp_min_i(depth, be + flank_d);
    if (sa1 <= sa0 || sb1 <= sb0) return 0;
    double swa = kp_patch_frac_ge(patch, L, sa0, sa1, a, b, KP_PAPER_WHITE_THR);
    double swb = kp_patch_frac_ge(patch, L, sb0, sb1, a, b, KP_PAPER_WHITE_THR);
    double sda = kp_patch_frac_lt(patch, L, sa0, sa1, a, b, KP_BUBBLE_INK_THR);
    double sdb = kp_patch_frac_lt(patch, L, sb0, sb1, a, b, KP_BUBBLE_INK_THR);
    if (boundary) {
        return (swa >= 0.65 && swb >= 0.65 && sda >= 0.035 && sdb >= 0.035) ? 1 : 0;
    }
    if (swa >= 0.45 && swb >= 0.45) {
        if ((sda >= 0.025 && sdb >= 0.025)
            || (kp_min_d(swa, swb) >= 0.80 && kp_max_d(swa, swb) >= 0.85
                && kp_min_d(sda, sdb) >= 0.015 && kp_max_d(sda, sdb) >= 0.08)) {
            return 1;
        }
    }
    return (swa >= 0.85 && swb >= 0.85 && kp_max_d(sda, sdb) >= 0.012
            && gw <= kp_max_i(80, (int)(0.18 * (double)L))) ? 1 : 0;
}

static int kp_veto_white_gutter_ink(
    const uint8_t *patch,
    int b0, int b1, int ic0, int ic1, int icc0, int icc1,
    const uint8_t *dark_cols,
    int bs, int be, int depth, int L,
    double dpi_scale, int flank_d, int veto_wide_bridge
) {
    int c_gap = kp_max_i(8, kp_round_half_even_d(18.0 * dpi_scale));
    int pad_x = kp_max_i(6, kp_round_half_even_d(16.0 * dpi_scale));
    int edge_d = kp_max_i(5, kp_round_half_even_d(5.0 * dpi_scale));
    int sealed_max_cw = kp_max_i(8, kp_round_half_even_d(16.0 * dpi_scale));
    int mode1b_min_cw = kp_max_i(8, kp_round_half_even_d(12.0 * dpi_scale));
    int mode1b_max_cw = kp_max_i(64, kp_round_half_even_d(140.0 * dpi_scale));
    int min_gap_m2 = kp_max_i(11, kp_round_half_even_d(22.0 * dpi_scale));
    int max_gap_m2 = kp_max_i(180, (int)(0.60 * (double)L));
    int tr0 = ((be - bs) >= 5) ? icc0 : b0;
    int tr1 = ((be - bs) >= 5) ? icc1 : b1;

    int max_cl = L / 2 + 4;
    int *cl = (int *)malloc((size_t)max_cl * 2u * sizeof(int));
    uint8_t *row_buf = (uint8_t *)malloc((size_t)L);
    if (!cl || !row_buf) {
        free(cl); free(row_buf);
        return 0;
    }
    int n_cl = kp_cluster_indices_u8(dark_cols, L, c_gap, cl, max_cl);
    if (n_cl > max_cl) n_cl = max_cl;

    int sa0 = kp_max_i(0, bs - flank_d), sa1 = kp_max_i(1, bs);
    int sb0 = kp_min_i(depth - 1, be), sb1 = kp_min_i(depth, be + flank_d);
    int hit = 0;

    for (int i = 0; i < n_cl && !hit; i++) {
        int x0 = cl[i * 2], x1 = cl[i * 2 + 1];
        int cw = x1 - x0;
        int lx0 = kp_max_i(0, x0 - pad_x), lx1 = kp_min_i(L, x1 + pad_x);
        if (sa1 <= sa0 || sb1 <= sb0 || lx1 <= lx0) continue;
        if (veto_wide_bridge && kp_is_wide_foreground_bridge(patch, bs, be, depth, x0, x1, L, dpi_scale)) {
            hit = 1;
            break;
        }
        int loc_sealed = (cw <= sealed_max_cw) && kp_is_local_dust_sealed(patch, bs, be, depth, x0, x1, L, edge_d, dpi_scale);
        if (!loc_sealed && kp_veto_direct_or_vertical_note(
                patch, tr0, tr1, sa0, sa1, sb0, sb1, bs, be, depth, L,
                x0, x1, lx0, lx1, pad_x, flank_d, dpi_scale, mode1b_min_cw, mode1b_max_cw)) {
            hit = 1;
            break;
        }
        for (int step = 1; step <= 2; step++) {
            if (i + step >= n_cl) break;
            int nx0 = cl[(i + step) * 2];
            if (kp_span_is_straddling_bubble(
                    patch, ic0, ic1, bs, be, depth, L, x1, nx0,
                    min_gap_m2, max_gap_m2, edge_d, flank_d,
                    (step == 1) ? 0.90 : 0.78, 0, row_buf)) {
                hit = 1;
                break;
            }
        }
    }

    if (!hit && n_cl > 0) {
        int bnd[2][4] = {
            {cl[0], cl[1], 0, cl[0]},
            {cl[(n_cl - 1) * 2], cl[(n_cl - 1) * 2 + 1], cl[(n_cl - 1) * 2 + 1], L},
        };
        for (int k = 0; k < 2 && !hit; k++) {
            int cs = bnd[k][0], ce = bnd[k][1], a = bnd[k][2], b = bnd[k][3];
            int ha = 0, hb = 0;
            for (int r = sa0; r < sa1 && !ha; r++) {
                for (int c = cs; c < ce; c++) {
                    if (patch[(size_t)r * (size_t)L + (size_t)c] < KP_DARK_BORDER_THR) { ha = 1; break; }
                }
            }
            for (int r = sb0; r < sb1 && !hb; r++) {
                for (int c = cs; c < ce; c++) {
                    if (patch[(size_t)r * (size_t)L + (size_t)c] < KP_DARK_BORDER_THR) { hb = 1; break; }
                }
            }
            if (ha && hb && kp_span_is_straddling_bubble(
                    patch, ic0, ic1, bs, be, depth, L, a, b,
                    min_gap_m2, max_gap_m2, edge_d, flank_d, 0.92, 1, row_buf)) {
                hit = 1;
            }
        }
    }

    free(cl); free(row_buf);
    return hit;
}

KP_API int cut_slices_speech_bubble_u8(
    const uint8_t *g,
    int w,
    int h,
    int axis,
    int s,
    int e,
    int a0,
    int a1,
    int veto_wide_bridge,
    int veto_frame,
    int gutter_luma
) {
    if (!g || !valid_dims(w, h) || (axis != 0 && axis != 1)) return 0;
    int axis_len = (axis == 0) ? h : w;
    if (s < 0 || e < s || e > axis_len) return 0;
    int perp_len = (axis == 0) ? w : h;
    a0 = kp_clamp_i(a0, 0, perp_len);
    a1 = kp_clamp_i(a1, a0, perp_len);
    int L = a1 - a0;
    if (L < 20) return 0;

    int max_dim = kp_max_i(h, w);
    double dpi_scale = kp_max_d(0.45, (double)max_dim / KP_REF_PAGE_DIM);
    int flank_d = kp_max_i(10, kp_round_half_even_d(20.0 * dpi_scale));
    int pad_d = flank_d + 2;

    int depth = 0, bs = 0, be = 0;
    uint8_t *patch = NULL;
    if (axis == 0) {
        int r0 = kp_max_i(0, s - pad_d), r1 = kp_min_i(h, e + pad_d);
        depth = r1 - r0;
        if (depth <= 0) return 0;
        bs = s - r0; be = e - r0;
        patch = (uint8_t *)malloc((size_t)depth * (size_t)L);
        if (!patch) return 0;
        for (int r = 0; r < depth; r++) {
            memcpy(patch + (size_t)r * (size_t)L, g + (size_t)(r0 + r) * (size_t)w + (size_t)a0, (size_t)L);
        }
    } else {
        int c0 = kp_max_i(0, s - pad_d), c1 = kp_min_i(w, e + pad_d);
        depth = c1 - c0;
        if (depth <= 0) return 0;
        bs = s - c0; be = e - c0;
        patch = (uint8_t *)malloc((size_t)depth * (size_t)L);
        if (!patch) return 0;
        for (int c = 0; c < depth; c++) {
            uint8_t *dst = patch + (size_t)c * (size_t)L;
            for (int r = 0; r < L; r++) {
                dst[r] = g[(size_t)(a0 + r) * (size_t)w + (size_t)(c0 + c)];
            }
        }
    }

    int b0 = kp_max_i(0, bs - 1), b1 = kp_min_i(depth, be + 1);
    int ic0 = kp_max_i(0, bs), ic1 = kp_min_i(depth, kp_max_i(bs + 1, be));
    if (b1 <= b0 || ic1 <= ic0) {
        free(patch);
        return 0;
    }
    int icc0 = ((be - bs) >= 5) ? (bs + 1) : ic0;
    int icc1 = ((be - bs) >= 5) ? (be - 1) : ic1;
    icc0 = kp_clamp_i(icc0, 0, depth);
    icc1 = kp_clamp_i(icc1, icc0, depth);
    if (icc1 <= icc0) { icc0 = ic0; icc1 = ic1; }

    int res = 0;
    if (kp_patch_frac_le(patch, L, icc0, icc1, 0, L, KP_BLACK_CONTENT_THR) >= 0.70) {
        res = kp_veto_black_gutter_text(patch, ic0, ic1, bs, be, depth, L, dpi_scale, flank_d);
        free(patch);
        return res;
    }

    int dark_thr = (gutter_luma < 0) ? KP_DARK_BORDER_THR : kp_min_i(KP_DARK_BORDER_THR, kp_max_i(45, gutter_luma - 28));
    int gutter_thr = (gutter_luma < 0) ? KP_WHITE_CONTENT_THR : kp_min_i(KP_WHITE_CONTENT_THR, kp_max_i(60, gutter_luma - 24));
    int cut_dark_thr = (gutter_luma < 0) ? 175 : kp_min_i(175, kp_max_i(55, gutter_luma - 28));

    uint8_t *dark_cols = (uint8_t *)calloc((size_t)L, 1u);
    if (!dark_cols) {
        free(patch);
        return 0;
    }
    int any_dark = 0;
    for (int r = icc0; r < icc1; r++) {
        const uint8_t *row = patch + (size_t)r * (size_t)L;
        for (int c = 0; c < L; c++) {
            if (row[c] < (uint8_t)cut_dark_thr) {
                dark_cols[c] = 1u;
                any_dark = 1;
            }
        }
    }
    if (any_dark) {
        if (veto_frame && kp_veto_continuous_perp_frame(patch, bs, be, depth, L, dpi_scale, dark_thr, gutter_thr)) {
            free(dark_cols); free(patch);
            return 1;
        }
        if (kp_veto_white_gutter_ink(
                patch, b0, b1, ic0, ic1, icc0, icc1, dark_cols, bs, be, depth, L,
                dpi_scale, flank_d, veto_wide_bridge)) {
            free(dark_cols); free(patch);
            return 1;
        }
    }
    free(dark_cols);
    res = kp_veto_white_borderless_bubble(patch, icc0, icc1, bs, be, depth, L, max_dim, dpi_scale, flank_d);
    free(patch);
    return res;
}

static int kp_cached_border_row(
    const uint8_t *dark_strip, int w, int abs_r, int8_t *border_cache
) {
    if (border_cache && border_cache[abs_r] >= 0) return border_cache[abs_r];
    int ok = kp_line_is_continuous_border_u8(dark_strip + (size_t)abs_r * (size_t)w, w, 0.65);
    if (border_cache) border_cache[abs_r] = (int8_t)ok;
    return ok;
}

KP_API int maybe_absorb_gutter_footnote_u8(
    const uint8_t *gray_sub,
    const uint8_t *dark_strip,
    const int *row_dark_all,
    int w,
    int h,
    int s,
    int e,
    int min_piece,
    int box_y0,
    int page_h,
    int8_t *border_cache,
    int *out_4
) {
    if (!gray_sub || !dark_strip || !row_dark_all || !out_4 || !valid_dims(w, h)) return -1;
    int length = h;
    double dpi_scale = kp_max_d(0.45, (double)kp_max_i(h, w) / KP_REF_PAGE_DIM);
    int min_note_h = kp_max_i(4, kp_round_half_even_d(5.0 * dpi_scale));
    int max_note_h = kp_max_i(14, kp_round_half_even_d(0.022 * (double)kp_max_i(h, w)));
    int top_search = kp_max_i(4, kp_round_half_even_d(6.0 * dpi_scale));
    int bot_start = kp_max_i(5, min_note_h + 1);

    if (min_piece < 0 || s < 4 || e < s || e >= length || (int64_t)e >= (int64_t)length - (int64_t)min_piece) return 0;
    double min_border_px = 0.65 * (double)w;
    int top_lo = kp_max_i(0, s - top_search);
    int top_max = 0;
    for (int r = top_lo; r < s; r++) {
        if (row_dark_all[r] > top_max) top_max = row_dark_all[r];
    }
    if ((double)top_max < min_border_px) return 0;

    int max_scan = kp_min_i(length - min_piece, e + kp_max_i(20, kp_round_half_even_d(0.028 * (double)kp_max_i(h, w))));
    if (max_scan <= e + bot_start + 1) return 0;

    int scan_len = max_scan - e;
    int head_max = 0;
    for (int r = 0; r < min_note_h && r < scan_len; r++) {
        if (row_dark_all[e + r] > head_max) head_max = row_dark_all[e + r];
    }
    if ((double)head_max >= 0.38 * (double)w) return 0;

    int bot_border_rel = -1;
    for (int r = bot_start; r < scan_len; r++) {
        if ((double)row_dark_all[e + r] >= min_border_px && kp_cached_border_row(dark_strip, w, e + r, border_cache)) {
            bot_border_rel = r;
            break;
        }
    }
    if (bot_border_rel < bot_start + 1) return 0;

    int edge_m = kp_min_i(6, w / 20);
    int *int_dark = (int *)malloc((size_t)bot_border_rel * sizeof(int));
    if (!int_dark) return -1;
    for (int r = 0; r < bot_border_rel; r++) {
        const uint8_t *row = dark_strip + (size_t)(e + r) * (size_t)w;
        int sum = 0;
        for (int x = edge_m; x < w - edge_m; x++) sum += (row[x] != 0);
        int_dark[r] = sum;
    }
    int gap_end = bot_border_rel;
    if (gap_end >= 2 && int_dark[gap_end - 1] > 0 && (double)int_dark[gap_end - 1] < 0.25 * (double)w && int_dark[gap_end - 2] == 0) {
        gap_end--;
    }
    int gap_start = gap_end;
    while (gap_start > 0 && int_dark[gap_start - 1] == 0) gap_start--;
    free(int_dark);

    int gap_below = gap_end - gap_start;
    if (gap_below < 1 || gap_start < min_note_h || gap_start > max_note_h) return 0;
    int pre_max = 0;
    for (int r = 0; r < gap_start; r++) {
        if (row_dark_all[e + r] > pre_max) pre_max = row_dark_all[e + r];
    }
    if ((double)pre_max >= 0.38 * (double)w) return 0;

    int gap_above = e - s;
    if (gap_above >= 2 * gap_below + kp_max_i(3, kp_round_half_even_d(4.0 * dpi_scale))) return 0;

    int has_top_border = 0;
    for (int abs_r = top_lo; abs_r < s; abs_r++) {
        if ((double)row_dark_all[abs_r] >= min_border_px && kp_cached_border_row(dark_strip, w, abs_r, border_cache)) {
            has_top_border = 1;
            break;
        }
    }
    if (!has_top_border) return 0;

    if (kp_patch_frac_ge(gray_sub, w, e, e + gap_start, 0, w, 225u) < 0.62) return 0;
    int min_fn_ink = kp_max_i(10, kp_round_half_even_d(16.0 * dpi_scale * dpi_scale));
    int fn_ink = 0;
    int fn_xs_cnt = 0, fx0 = w, fx1 = 0;
    for (int x = 0; x < w; x++) {
        int col_hit = 0;
        for (int r = e; r < e + gap_start; r++) {
            if (gray_sub[(size_t)r * (size_t)w + (size_t)x] < KP_WHITE_CONTENT_THR) {
                fn_ink++;
                col_hit = 1;
            }
        }
        if (col_hit) {
            fn_xs_cnt++;
            if (x < fx0) fx0 = x;
            if (x + 1 > fx1) fx1 = x + 1;
        }
    }
    if (fn_ink < min_fn_ink) return 0;

    /* V-07: protect footnotes straddling an upper-row vertical gutter */
    if (fn_xs_cnt >= 16 && s >= min_piece && fx1 - fx0 >= 16) {
        int cx0 = fx0 + 4, cx1 = fx1 - 4;
        int cw = cx1 - cx0;
        int up_run = 0, up_vsplit = 0;
        for (int x = cx0; x < cx1; x++) {
            int cnt = 0;
            for (int r = 0; r < s; r++) cnt += (gray_sub[(size_t)r * (size_t)w + (size_t)x] < KP_WHITE_CONTENT_THR);
            if ((double)cnt / (double)s <= 0.015) {
                up_run++;
                if (up_run >= 3) { up_vsplit = 1; break; }
            } else {
                up_run = 0;
            }
        }
        int lo_r0 = e + bot_border_rel;
        int lo_h = length - lo_r0;
        int lo_vsplit = 0;
        if (lo_h >= min_piece && cw > 0) {
            int lo_run = 0;
            for (int x = cx0; x < cx1; x++) {
                int cnt = 0;
                for (int r = lo_r0; r < length; r++) cnt += (gray_sub[(size_t)r * (size_t)w + (size_t)x] < KP_WHITE_CONTENT_THR);
                if ((double)cnt / (double)lo_h <= 0.015) {
                    lo_run++;
                    if (lo_run >= 3) { lo_vsplit = 1; break; }
                } else {
                    lo_run = 0;
                }
            }
        }
        if (up_vsplit && !lo_vsplit) {
            out_4[0] = s; out_4[1] = e; out_4[2] = s; out_4[3] = e;
            return 1;
        }
    }

    /* Equidistant footnote above a bottom-bleeding lower panel */
    if (page_h > 0 && kp_abs_i(gap_above - gap_below) <= kp_max_i(1, kp_round_half_even_d(1.5 * dpi_scale))) {
        int bleed_eps = kp_max_i(4, kp_round_half_even_d(0.005 * (double)page_h));
        if (((int64_t)box_y0 + (int64_t)length) >= ((int64_t)page_h - (int64_t)bleed_eps)
            && ((int64_t)box_y0 + (int64_t)s) > (int64_t)bleed_eps && fn_xs_cnt > 0) {
            int64_t b_r0_64 = (int64_t)e + (int64_t)bot_border_rel + (int64_t)min_piece;
            double bot_edge_ink = kp_patch_frac_lt(gray_sub, w, kp_max_i(0, length - 4), length, fx0, fx1, KP_WHITE_CONTENT_THR);
            if ((int64_t)length > b_r0_64 && bot_edge_ink >= 0.05) {
                int b_r0 = (int)b_r0_64;
                int has_gutter = 0;
                int fw = fx1 - fx0;
                for (int r = b_r0; r < length; r++) {
                    int cnt = 0;
                    for (int x = fx0; x < fx1; x++) cnt += (gray_sub[(size_t)r * (size_t)w + (size_t)x] < KP_WHITE_CONTENT_THR);
                    if ((double)cnt / (double)fw <= 0.015) { has_gutter = 1; break; }
                }
                if (!has_gutter) {
                    out_4[0] = s; out_4[1] = e; out_4[2] = s; out_4[3] = e;
                    return 1;
                }
            }
        }
    }

    int cut_upper = e + kp_min_i(bot_border_rel, gap_start + kp_min_i(2, kp_max_i(1, (gap_below + 1) / 2)));
    int cut_lower = e + bot_border_rel;
    if (cut_lower > length - min_piece) return 0;
    out_4[0] = cut_upper;
    out_4[1] = cut_lower;
    out_4[2] = e + gap_start;
    out_4[3] = e + gap_end;
    return 1;
}

static void kp_noisy_flank_walls(
    const uint8_t *ds, int cols, int s, int e, int length, int wall_d, int c0, int c1,
    double *out_ws, double *out_we
) {
    int cw = c1 - c0;
    double ws = 0.0, we = 0.0;
    if (cw > 0) {
        int sa0 = kp_max_i(0, s - wall_d);
        for (int r = sa0; r < s; r++) {
            const uint8_t *row = ds + (size_t)r * (size_t)cols;
            int cnt = 0;
            for (int c = c0; c < c1; c++) cnt += (row[c] != 0);
            double f = (double)cnt / (double)cw;
            if (f > ws) ws = f;
        }
        int eb1 = kp_min_i(length, e + wall_d);
        for (int r = e; r < eb1; r++) {
            const uint8_t *row = ds + (size_t)r * (size_t)cols;
            int cnt = 0;
            for (int c = c0; c < c1; c++) cnt += (row[c] != 0);
            double f = (double)cnt / (double)cw;
            if (f > we) we = f;
        }
    }
    *out_ws = ws;
    *out_we = we;
}

static void kp_noisy_flank_attached(
    const uint8_t *ds, int cols, int s, int e, int length, int cont_d, int c0, int c1,
    int *out_sa, int *out_ea
) {
    int in_s0 = 0, in_e1 = 0;
    const uint8_t *r_top = ds + (size_t)s * (size_t)cols;
    const uint8_t *r_bot = ds + (size_t)(e - 1) * (size_t)cols;
    for (int c = c0; c < c1; c++) {
        if (r_top[c]) in_s0 = 1;
        if (r_bot[c]) in_e1 = 1;
    }
    int ext_s = 0, ext_e = 0;
    if (in_s0) {
        int sa0 = kp_max_i(0, s - cont_d);
        for (int r = sa0; r < s && !ext_s; r++) {
            const uint8_t *row = ds + (size_t)r * (size_t)cols;
            for (int c = c0; c < c1; c++) if (row[c]) { ext_s = 1; break; }
        }
    }
    if (in_e1) {
        int eb1 = kp_min_i(length, e + cont_d);
        for (int r = e; r < eb1 && !ext_e; r++) {
            const uint8_t *row = ds + (size_t)r * (size_t)cols;
            for (int c = c0; c < c1; c++) if (row[c]) { ext_e = 1; break; }
        }
    }
    *out_sa = (in_s0 && ext_s);
    *out_ea = (in_e1 && ext_e);
}

KP_API int choose_noisy_gutter_seam_u8(
    const uint8_t *dark_strip,
    int strip_rows,
    int strip_cols,
    const int *ink_profile,
    int s,
    int e,
    int length,
    int axis,
    int rtl
) {
    if (!ink_profile || length <= 0 || length > KOMAPRESS_MAX_DIM || s < 0 || e <= s || e > length) {
        return (s >= 0) ? s : 0;
    }
    int min_val = ink_profile[s];
    for (int i = s + 1; i < e; i++) {
        if (ink_profile[i] < min_val) min_val = ink_profile[i];
    }

    if (min_val > 0 && dark_strip && e > s + 2 && strip_rows == length && valid_dims(strip_cols, strip_rows)) {
        int other_len = strip_cols;
        int *col_sums = (int *)kp_calloc_n((size_t)other_len, sizeof(int));
        uint8_t *col_pos = (uint8_t *)kp_malloc_n((size_t)other_len, 1u);
        int max_cl = other_len / 2 + 4;
        int *cl = (int *)kp_malloc_n((size_t)max_cl * 2u, sizeof(int));
        int *sig = (int *)kp_malloc_n((size_t)max_cl * 2u, sizeof(int));
        if (col_sums && col_pos && cl && sig) {
            for (int r = s; r < e; r++) {
                const uint8_t *row = dark_strip + (size_t)r * (size_t)other_len;
                for (int c = 0; c < other_len; c++) col_sums[c] += (row[c] != 0);
            }
            for (int c = 0; c < other_len; c++) col_pos[c] = (col_sums[c] > 0) ? 1u : 0u;
            int c_gap = kp_max_i(6, kp_round_half_even_d(0.015 * (double)other_len));
            int n_cl = kp_cluster_indices_u8(col_pos, other_len, c_gap, cl, max_cl);
            if (n_cl > max_cl) n_cl = max_cl;
            int min_span = kp_max_i(8, kp_round_half_even_d(0.012 * (double)other_len));
            int max_span = (int)(0.65 * (double)other_len);
            int n_sig = 0;
            for (int i = 0; i < n_cl; i++) {
                int cw = cl[i * 2 + 1] - cl[i * 2];
                if (cw >= min_span && cw <= max_span) {
                    sig[n_sig * 2] = cl[i * 2];
                    sig[n_sig * 2 + 1] = cl[i * 2 + 1];
                    n_sig++;
                }
            }
            if (n_sig > 0) {
                int wall_d = kp_max_i(3, kp_round_half_even_d(0.005 * (double)length));
                int cont_d = 4 * wall_d;
                int best_idx = 0;
                int64_t best_sum = -1;
                int best_tie = 0;
                for (int i = 0; i < n_sig; i++) {
                    int c0 = sig[i * 2], c1 = sig[i * 2 + 1];
                    int64_t cs = 0;
                    for (int c = c0; c < c1; c++) cs += (int64_t)col_sums[c];
                    int tie = (axis == 0 && rtl) ? c0 : -c0;
                    if (cs > best_sum || (cs == best_sum && tie > best_tie)) {
                        best_sum = cs;
                        best_tie = tie;
                        best_idx = i;
                    }
                }
                int p0 = sig[best_idx * 2], p1 = sig[best_idx * 2 + 1];
                double ws = 0.0, we = 0.0;
                int att_s = 0, att_e = 0;
                kp_noisy_flank_walls(dark_strip, other_len, s, e, length, wall_d, p0, p1, &ws, &we);
                kp_noisy_flank_attached(dark_strip, other_len, s, e, length, cont_d, p0, p1, &att_s, &att_e);

                /* Case A: Open-frame overhanging white bubble backed by opposite solid frame wall */
                if (att_s && we >= 0.50 && ws <= 0.32) {
                    int conflict = 0;
                    const uint8_t *r_bot = dark_strip + (size_t)(e - 1) * (size_t)other_len;
                    for (int i = 0; i < n_sig && !conflict; i++) {
                        if (i == best_idx) continue;
                        int c0 = sig[i * 2], c1 = sig[i * 2 + 1];
                        int hit_b = 0;
                        for (int c = c0; c < c1; c++) if (r_bot[c]) { hit_b = 1; break; }
                        if (!hit_b) continue;
                        double ows = 0.0, owe = 0.0;
                        kp_noisy_flank_walls(dark_strip, other_len, s, e, length, wall_d, c0, c1, &ows, &owe);
                        if (owe <= 0.32) conflict = 1;
                    }
                    if (!conflict) { free(col_sums); free(col_pos); free(cl); free(sig); return e; }
                }
                if (att_e && ws >= 0.50 && we <= 0.32) {
                    int conflict = 0;
                    const uint8_t *r_top = dark_strip + (size_t)s * (size_t)other_len;
                    for (int i = 0; i < n_sig && !conflict; i++) {
                        if (i == best_idx) continue;
                        int c0 = sig[i * 2], c1 = sig[i * 2 + 1];
                        int hit_t = 0;
                        for (int c = c0; c < c1; c++) if (r_top[c]) { hit_t = 1; break; }
                        if (!hit_t) continue;
                        double ows = 0.0, owe = 0.0;
                        kp_noisy_flank_walls(dark_strip, other_len, s, e, length, wall_d, c0, c1, &ows, &owe);
                        if (ows <= 0.32) conflict = 1;
                    }
                    if (!conflict) { free(col_sums); free(col_pos); free(cl); free(sig); return s; }
                }

                /* Case B: One-sided protruding dark/inverted bubble attached strictly to one side with zero ink opposite */
                int e_clear = 1, s_clear = 1;
                for (int r = e; r < kp_min_i(length, e + cont_d) && e_clear; r++) {
                    const uint8_t *row = dark_strip + (size_t)r * (size_t)other_len;
                    for (int c = p0; c < p1; c++) if (row[c]) { e_clear = 0; break; }
                }
                for (int r = kp_max_i(0, s - cont_d); r < s && s_clear; r++) {
                    const uint8_t *row = dark_strip + (size_t)r * (size_t)other_len;
                    for (int c = p0; c < p1; c++) if (row[c]) { s_clear = 0; break; }
                }
                if (att_s && !att_e && e_clear) {
                    int conflict = 0;
                    for (int i = 0; i < n_sig && !conflict; i++) {
                        if (i == best_idx) continue;
                        int oa_s = 0, oa_e = 0;
                        kp_noisy_flank_attached(dark_strip, other_len, s, e, length, cont_d, sig[i * 2], sig[i * 2 + 1], &oa_s, &oa_e);
                        if (oa_e) conflict = 1;
                    }
                    if (!conflict) { free(col_sums); free(col_pos); free(cl); free(sig); return e; }
                }
                if (att_e && !att_s && s_clear) {
                    int conflict = 0;
                    for (int i = 0; i < n_sig && !conflict; i++) {
                        if (i == best_idx) continue;
                        int oa_s = 0, oa_e = 0;
                        kp_noisy_flank_attached(dark_strip, other_len, s, e, length, cont_d, sig[i * 2], sig[i * 2 + 1], &oa_s, &oa_e);
                        if (oa_s) conflict = 1;
                    }
                    if (!conflict) { free(col_sums); free(col_pos); free(cl); free(sig); return s; }
                }
            }
        }
        free(col_sums); free(col_pos); free(cl); free(sig);
    }

    int seg_n = e - s;
    int n_runs = 0;
    int last_rs = 0, last_re = 0;
    int best_rs = 0, best_re = 0, best_len = -1, best_tie = 0;
    int i = 0;
    while (i < seg_n) {
        if (ink_profile[s + i] != min_val) { i++; continue; }
        int rs = i;
        while (i < seg_n && ink_profile[s + i] == min_val) i++;
        int re = i;
        int rlen = re - rs;
        n_runs++;
        last_rs = rs; last_re = re;
        if (axis == 1) {
            int tie = rtl ? rs : -rs;
            if (rlen > best_len || (rlen == best_len && tie > best_tie)) {
                best_len = rlen; best_tie = tie; best_rs = rs; best_re = re;
            }
        } else {
            if (rlen > best_len) {
                best_len = rlen; best_rs = rs; best_re = re;
            }
        }
    }
    if (axis == 0 && min_val == 0 && n_runs >= 2) {
        return s + (last_rs + last_re) / 2;
    }
    if (axis == 1) {
        return s + (rtl ? ((best_rs + best_re + 1) / 2) : ((best_rs + best_re) / 2));
    }
    return s + (best_rs + best_re) / 2;
}

static int kp_edge_sliver_shift(
    const uint8_t *g, const uint8_t *content_u8, int W,
    int x0, int y0, int bw, int bh,
    int slv, int moat, int max_drop, int side /* 0=L, 1=R, 2=T, 3=B */
) {
    int slv_sum = 0;
    int moat_sum = 0;
    int moat_area = 0;
    int line_len = (side < 2) ? bh : bw;
    uint8_t *line_buf = (uint8_t *)malloc((size_t)kp_max_i(1, line_len));
    if (!line_buf) return 0;

    if (side == 0 || side == 1) {
        int sx0 = (side == 0) ? x0 : (x0 + bw - slv);
        int mx0 = (side == 0) ? (x0 + slv) : (x0 + bw - slv - moat);
        moat_area = bh * moat;
        for (int y = 0; y < bh; y++) {
            const uint8_t *crow = content_u8 + (size_t)(y0 + y) * (size_t)W;
            for (int c = 0; c < slv; c++) slv_sum += (crow[sx0 + c] != 0);
            for (int c = 0; c < moat; c++) moat_sum += (crow[mx0 + c] != 0);
        }
        if (slv_sum == 0 || (double)moat_sum / (double)moat_area >= 0.002 || slv_sum > max_drop) {
            free(line_buf);
            return 0;
        }
        for (int c = 0; c < slv; c++) {
            for (int y = 0; y < bh; y++) line_buf[y] = (g[(size_t)(y0 + y) * (size_t)W + (size_t)(sx0 + c)] < 90u) ? 1u : 0u;
            if (kp_line_is_continuous_border_u8(line_buf, bh, 0.50)) {
                free(line_buf);
                return 0;
            }
        }
        free(line_buf);
        int rest_n = bw - slv;
        for (int i = 0; i < rest_n; i++) {
            int col = (side == 0) ? (x0 + slv + i) : (x0 + bw - 1 - slv - i);
            int csum = 0;
            for (int y = 0; y < bh; y++) csum += (content_u8[(size_t)(y0 + y) * (size_t)W + (size_t)col] != 0);
            if ((double)csum / (double)bh >= 0.005) {
                return (i >= moat) ? (slv + i) : 0;
            }
        }
        return 0;
    } else {
        int sy0 = (side == 2) ? y0 : (y0 + bh - slv);
        int my0 = (side == 2) ? (y0 + slv) : (y0 + bh - slv - moat);
        moat_area = bw * moat;
        for (int r = 0; r < slv; r++) {
            const uint8_t *crow = content_u8 + (size_t)(sy0 + r) * (size_t)W + (size_t)x0;
            for (int x = 0; x < bw; x++) slv_sum += (crow[x] != 0);
        }
        for (int r = 0; r < moat; r++) {
            const uint8_t *crow = content_u8 + (size_t)(my0 + r) * (size_t)W + (size_t)x0;
            for (int x = 0; x < bw; x++) moat_sum += (crow[x] != 0);
        }
        if (slv_sum == 0 || (double)moat_sum / (double)moat_area >= 0.002 || slv_sum > max_drop) {
            free(line_buf);
            return 0;
        }
        for (int r = 0; r < slv; r++) {
            const uint8_t *grow = g + (size_t)(sy0 + r) * (size_t)W + (size_t)x0;
            for (int x = 0; x < bw; x++) line_buf[x] = (grow[x] < 90u) ? 1u : 0u;
            if (kp_line_is_continuous_border_u8(line_buf, bw, 0.50)) {
                free(line_buf);
                return 0;
            }
        }
        free(line_buf);
        int rest_n = bh - slv;
        for (int i = 0; i < rest_n; i++) {
            int row_y = (side == 2) ? (y0 + slv + i) : (y0 + bh - 1 - slv - i);
            const uint8_t *crow = content_u8 + (size_t)row_y * (size_t)W + (size_t)x0;
            int rsum = 0;
            for (int x = 0; x < bw; x++) rsum += (crow[x] != 0);
            if ((double)rsum / (double)bw >= 0.005) {
                return (i >= moat) ? (slv + i) : 0;
            }
        }
        return 0;
    }
}

KP_API int trim_box_detached_edge_slivers_u8(
    const uint8_t *g,
    const uint8_t *content_u8,
    int w,
    int h,
    const int *in_box4,
    int *out_box4
) {
    if (!g || !content_u8 || !in_box4 || !out_box4 || !valid_dims(w, h)) return -1;
    int x0 = in_box4[0], y0 = in_box4[1], x1 = in_box4[2], y1 = in_box4[3];
    out_box4[0] = x0; out_box4[1] = y0; out_box4[2] = x1; out_box4[3] = y1;
    if (x0 < 0 || y0 < 0 || x1 > w || y1 > h || x1 <= x0 || y1 <= y0) return 0;

    int bw = x1 - x0, bh = y1 - y0;
    int min_box = kp_max_i(32, kp_round_half_even_d(0.04 * (double)kp_min_i(h, w)));
    if (bw < min_box || bh < min_box) return 0;

    int64_t tot_ink = 0;
    for (int y = y0; y < y1; y++) {
        const uint8_t *row = content_u8 + (size_t)y * (size_t)w;
        for (int x = x0; x < x1; x++) tot_ink += (row[x] != 0);
    }
    if (tot_ink < (int64_t)kp_max_i(64, kp_round_half_even_d(0.0001 * (double)h * (double)w))) return 0;

    int eff_dim = kp_min_i(kp_max_i(h, w), (int)(2.5 * (double)kp_min_i(h, w)));
    double dpi_scale = kp_max_d(0.45, (double)eff_dim / KP_REF_PAGE_DIM);
    int slv = kp_max_i(3, kp_round_half_even_d(3.5 * dpi_scale));
    int moat_x = kp_max_i(12, kp_round_half_even_d(0.035 * (double)bw));
    int moat_y = kp_max_i(12, kp_round_half_even_d(0.035 * (double)bh));
    int max_drop = kp_max_i(200, (int)(0.02 * (double)tot_ink));

    int nx0 = x0, ny0 = y0, nx1 = x1, ny1 = y1;
    if (bw > slv + 2 * moat_x) {
        if (x0 == 0) nx0 += kp_edge_sliver_shift(g, content_u8, w, x0, y0, bw, bh, slv, moat_x, max_drop, 0);
        if (x1 == w) nx1 -= kp_edge_sliver_shift(g, content_u8, w, x0, y0, bw, bh, slv, moat_x, max_drop, 1);
    }
    if (bh > slv + 2 * moat_y) {
        if (y0 == 0) ny0 += kp_edge_sliver_shift(g, content_u8, w, x0, y0, bw, bh, slv, moat_y, max_drop, 2);
        if (y1 == h) ny1 -= kp_edge_sliver_shift(g, content_u8, w, x0, y0, bw, bh, slv, moat_y, max_drop, 3);
    }
    if (nx1 - nx0 >= 32 && ny1 - ny0 >= 32) {
        out_box4[0] = nx0; out_box4[1] = ny0; out_box4[2] = nx1; out_box4[3] = ny1;
    }
    return 0;
}
