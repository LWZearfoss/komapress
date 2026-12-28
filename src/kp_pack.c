#include "kp_internal.h"

/* =========================================================================
 * L4 Global DP Upright Panel Packer, Typography Floor, Screen Compositor &
 * Bubble-Safe Landscape-Halves Slicer (C11/WASM)
 * (order_panel_boxes_c lives in L1 src/kp_photometry.c for strict DAG layering.)
 * ========================================================================= */

#define KP_DP_MAX_K 6

typedef struct {
    int ux0, uy0, ux1, uy1;
    int64_t union_area;
    int64_t overlap_area;
    int64_t min_panel_area;
    int connected;
    int has_side_by_side;
} kp_union_stats_t;

typedef struct {
    int layout;
    int is_overlap;
    double fill;
    double scales[KP_DP_MAX_K];
} kp_dp_cand_t;

/* Unified axis-agnostic 1D piecewise-linear strip solver (Lean 4 `solveStrip1D_fit_and_harmony`).
 * Serves both vertical stacks (major=hs, minor=ws) and horizontal rows (major=ws, minor=hs)
 * with exact <= 1.60x intra-screen scale harmony. */
static int kp_solve_strip1d_c(
    const int *major, const int *minor, int k,
    double max_z, int target_major, int target_minor, int gap,
    double *out_scales, double *out_fill
) {
    if (k < 1 || k > 4) return 0;
    double avail_maj = (double)target_major - (double)(k - 1) * (double)gap;
    if (avail_maj <= 0.0) return 0;
    double caps[4], bps[5];
    double min_cap = max_z;
    for (int i = 0; i < k; i++) {
        caps[i] = (double)target_minor / (double)(minor[i] > 1 ? minor[i] : 1);
        if (caps[i] < min_cap) min_cap = caps[i];
    }
    /* Intra-screen scale harmony (Lean 4 `solveStrip1D_fit_and_harmony`): strictly cap eff_max_z <= 1.60 * min_cap
     * so mismatched panels never exceed 1.60x disparity; small-text panels isolate via DP typography cost. */
    double eff_max_z = max_z;
    if (k > 1 && 1.60 * min_cap < eff_max_z) eff_max_z = 1.60 * min_cap;
    int nbps = 0;
    for (int i = 0; i < k; i++) {
        if (caps[i] < eff_max_z) bps[nbps++] = caps[i];
    }
    bps[nbps++] = eff_max_z;
    for (int i = 1; i < nbps; i++) {
        double key = bps[i]; int j = i - 1;
        while (j >= 0 && bps[j] > key) { bps[j + 1] = bps[j]; j--; }
        bps[j + 1] = key;
    }
    double eval_max = 0.0;
    for (int i = 0; i < k; i++) eval_max += (double)major[i] * (eff_max_z < caps[i] ? eff_max_z : caps[i]);
    double z_opt = 0.0;
    int found = 0;
    if (eval_max <= avail_maj) {
        z_opt = eff_max_z; found = 1;
    } else {
        double z_lo = 0.0;
        for (int bi = 0; bi < nbps; bi++) {
            double z_hi = bps[bi];
            double ev = 0.0;
            for (int i = 0; i < k; i++) ev += (double)major[i] * (z_hi < caps[i] ? z_hi : caps[i]);
            if (ev >= avail_maj) {
                double fixed_m = 0.0, slope = 0.0;
                for (int i = 0; i < k; i++) {
                    if (caps[i] < z_hi - 1e-9) fixed_m += (double)major[i] * caps[i];
                    else slope += (double)major[i];
                }
                z_opt = (slope > 1e-9) ? ((avail_maj - fixed_m) / slope) : z_lo;
                found = 1;
                break;
            }
            z_lo = z_hi;
        }
    }
    if (!found) return 0;
    double used = 0.0;
    for (int i = 0; i < k; i++) {
        double s = (z_opt < caps[i]) ? z_opt : caps[i];
        out_scales[i] = s;
        used += ((double)major[i] * s) * ((double)minor[i] * s);
    }
    *out_fill = used / ((double)target_major * (double)target_minor);
    return 1;
}

/* Unified exact-int64 horizontal-row reading-order predicate (Lean 4 `pairIsRow_mirror_equivariant`).
 * is_grid == 0: 1-row hstack pair (permits tall vertical sidebars & reaction slivers).
 * is_grid == 1: 2-panel row inside a multi-row 2D grid (enforces balanced row geometry). */
static int kp_pair_is_row_c(const int *b0, const int *b1, int rtl, int is_grid) {
    int64_t w0 = (int64_t)kp_max_i(1, b0[2] - b0[0]);
    int64_t h0 = (int64_t)kp_max_i(1, b0[3] - b0[1]);
    int64_t w1 = (int64_t)kp_max_i(1, b1[2] - b1[0]);
    int64_t h1 = (int64_t)kp_max_i(1, b1[3] - b1[1]);
    int64_t max_h = (h0 > h1) ? h0 : h1, min_h = (h0 < h1) ? h0 : h1;
    int64_t max_w = (w0 > w1) ? w0 : w1, min_w = (w0 < w1) ? w0 : w1;
    if (max_h * 100LL > 150LL * min_h) return 0;
    int64_t y_ov = (int64_t)kp_min_i(b0[3], b1[3]) - (int64_t)kp_max_i(b0[1], b1[1]);
    int64_t cx0_2 = (int64_t)b0[0] + (int64_t)b0[2];
    int64_t cx1_2 = (int64_t)b1[0] + (int64_t)b1[2];
    if (rtl && cx0_2 <= cx1_2) return 0;
    if (!rtl && cx0_2 >= cx1_2) return 0;

    if (is_grid) {
        if (y_ov * 100LL < 35LL * min_h) return 0;
        if (max_w * 100LL > 260LL * min_w) return 0;
        if (w0 * 100LL > 150LL * h0 || w1 * 100LL > 150LL * h1) return 0;
    } else {
        if (y_ov * 100LL < 40LL * min_h) return 0;
        int is_vert_sidebar = ((h0 * 10LL >= 55LL * w0 && h1 * 100LL >= 70LL * w1)
                               || (h1 * 10LL >= 55LL * w1 && h0 * 100LL >= 70LL * w0))
                              && (y_ov * 100LL >= 65LL * min_h);
        if (!is_vert_sidebar) {
            if (h0 * 100LL < 105LL * w0 || h1 * 100LL < 105LL * w1) return 0;
            int is_sliver = (h0 * 10LL >= 28LL * w0) || (h1 * 10LL >= 28LL * w1);
            int64_t max_wr_10 = (is_sliver && y_ov * 100LL >= 80LL * min_h) ? 55LL
                              : (y_ov * 100LL >= 70LL * min_h ? 32LL : 22LL);
            if (max_w * 10LL > max_wr_10 * min_w) return 0;
        }
    }
    return 1;
}

/* Single source of truth mapping repacked layout IDs to row-count descriptors summing to k.
 * Returns number of rows (> 0), or 0 when (layout_id, k) is not a valid repacked shape. */
static int kp_dp_layout_rows(int layout_id, int k, int *out_row_counts) {
    if (layout_id == KP_LAYOUT_SOLO && k == 1) {
        out_row_counts[0] = 1;
        return 1;
    }
    if (layout_id == KP_LAYOUT_VSTACK && k >= 2 && k <= 4) {
        for (int i = 0; i < k; i++) out_row_counts[i] = 1;
        return k;
    }
    if (layout_id == KP_LAYOUT_HSTACK && k == 2) {
        out_row_counts[0] = 2;
        return 1;
    }
    if (layout_id == KP_LAYOUT_GRID_TOP2 && (k == 3 || k == 4)) {
        out_row_counts[0] = 2;
        out_row_counts[1] = k - 2;
        return 2;
    }
    if (layout_id == KP_LAYOUT_GRID_BOT2 && k == 3) {
        out_row_counts[0] = 1;
        out_row_counts[1] = 2;
        return 2;
    }
    return 0;
}

/* Paradigm 1 Solver: Unified Row-Major Grid solver covering solo, vstack, hstack, and any R-row
 * 2D grid (Lean 4 `solveStrip1D_fit_and_harmony` + `solveGridRows_fit_and_exact_harmony`). */
static int kp_solve_rows_c(
    const int *boxes4, const int *ws, const int *hs, int k,
    const int *row_counts, int n_rows, int rtl,
    double max_z, int target_w, int target_h, int gap,
    double *out_scales, double *out_fill
) {
    int max_cols = 1;
    for (int r = 0; r < n_rows; r++) {
        if (row_counts[r] > max_cols) max_cols = row_counts[r];
    }
    if (n_rows == 1 && k == 1) {
        double sx = (double)target_w / (double)(ws[0] > 1 ? ws[0] : 1);
        double sy = (double)target_h / (double)(hs[0] > 1 ? hs[0] : 1);
        double sc = (sx < sy) ? sx : sy;
        if (max_z < sc) sc = max_z;
        out_scales[0] = sc;
        *out_fill = ((double)ws[0] * sc) * ((double)hs[0] * sc) / ((double)target_w * (double)target_h);
        return 1;
    }
    if (max_cols == 1) {
        return kp_solve_strip1d_c(hs, ws, k, max_z, target_h, target_w, gap, out_scales, out_fill);
    }
    if (n_rows == 1) {
        if (k != 2 || !kp_pair_is_row_c(boxes4, boxes4 + 4, rtl, 0)) return 0;
        return kp_solve_strip1d_c(ws, hs, 2, max_z, target_w, target_h, gap, out_scales, out_fill);
    }

    /* General R-row 2D repacked grid: never tear overlapping panels apart (composite handles overlaps). */
    for (int a = 0; a < k; a++) {
        const int *ba = boxes4 + (size_t)a * 4u;
        for (int b = a + 1; b < k; b++) {
            const int *bb = boxes4 + (size_t)b * 4u;
            int ox = kp_min_i(ba[2], bb[2]) - kp_max_i(ba[0], bb[0]);
            int oy = kp_min_i(ba[3], bb[3]) - kp_max_i(ba[1], bb[1]);
            if (ox > 0 && oy > 0) return 0;
        }
    }
    double avail_h = (double)target_h - (double)(n_rows - 1) * (double)gap;
    if (avail_h <= 0.0) return 0;
    double sc = max_z;
    double sum_rh = 0.0;
    int off = 0;
    for (int r = 0; r < n_rows; r++) {
        int rn = row_counts[r];
        if (rn == 2 && !kp_pair_is_row_c(boxes4 + (size_t)off * 4u, boxes4 + (size_t)(off + 1) * 4u, rtl, 1)) {
            return 0;
        }
        double aw = (double)target_w - (double)(rn - 1) * (double)gap;
        if (aw <= 0.0) return 0;
        double rw = 0.0, rh = 0.0;
        for (int c = 0; c < rn; c++) {
            rw += (double)ws[off + c];
            if ((double)hs[off + c] > rh) rh = (double)hs[off + c];
        }
        double sw = aw / rw;
        if (sw < sc) sc = sw;
        sum_rh += rh;
        off += rn;
    }
    double sh = avail_h / sum_rh;
    if (sh < sc) sc = sh;
    if (sc <= 0.0) return 0;

    double used = 0.0;
    for (int m = 0; m < k; m++) {
        out_scales[m] = sc;
        used += ((double)ws[m] * sc) * ((double)hs[m] * sc);
    }
    *out_fill = used / ((double)target_w * (double)target_h);
    return 1;
}

/* Compute exact union bounding box, exact union area, overlap area, overlap-graph connectivity,
 * and side-by-side multiplicity across k in [2..6] boxes via O(k^2) coordinate compression
 * (Lean 4 `rect_union_and_overlap_mirrorX`: 100% exact-D1 mirror invariant). */
static int kp_boxes_union_stats_c(const int *boxes4, int k, kp_union_stats_t *out) {
    if (k < 2 || k > KP_DP_MAX_K || !out) return 0;
    int ux0 = boxes4[0], uy0 = boxes4[1], ux1 = boxes4[2], uy1 = boxes4[3];
    int64_t min_pa = (int64_t)kp_max_i(1, ux1 - ux0) * (int64_t)kp_max_i(1, uy1 - uy0);
    for (int m = 0; m < k; m++) {
        const int *b = boxes4 + (size_t)m * 4u;
        if (b[0] < ux0) ux0 = b[0];
        if (b[1] < uy0) uy0 = b[1];
        if (b[2] > ux1) ux1 = b[2];
        if (b[3] > uy1) uy1 = b[3];
        int64_t pa = (int64_t)kp_max_i(1, b[2] - b[0]) * (int64_t)kp_max_i(1, b[3] - b[1]);
        if (pa < min_pa) min_pa = pa;
    }
    if (ux1 <= ux0 || uy1 <= uy0) return 0;

    double uni_d = 0.0, ov_d = 0.0;
    kp_boxes_union_area_d(boxes4, k, &uni_d, &ov_d);
    int64_t uni_a = (int64_t)uni_d, ov_a = (int64_t)ov_d;

    uint8_t vis = 1u;
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int a = 0; a < k; a++) {
            if (!(vis & (1u << (unsigned)a))) continue;
            const int *ba = boxes4 + (size_t)a * 4u;
            for (int b = 0; b < k; b++) {
                if (vis & (1u << (unsigned)b)) continue;
                const int *bb = boxes4 + (size_t)b * 4u;
                int ox = kp_min_i(ba[2], bb[2]) - kp_max_i(ba[0], bb[0]);
                int oy = kp_min_i(ba[3], bb[3]) - kp_max_i(ba[1], bb[1]);
                if (ox > 0 && oy > 0) {
                    vis |= (uint8_t)(1u << (unsigned)b);
                    changed = 1;
                }
            }
        }
    }

    int has_sbs = 0;
    for (int a = 0; a < k && !has_sbs; a++) {
        const int *ba = boxes4 + (size_t)a * 4u;
        int64_t wa = (int64_t)kp_max_i(1, ba[2] - ba[0]);
        int64_t ha = (int64_t)kp_max_i(1, ba[3] - ba[1]);
        int64_t cxa2 = (int64_t)ba[0] + (int64_t)ba[2];
        for (int b = a + 1; b < k; b++) {
            const int *bb = boxes4 + (size_t)b * 4u;
            int64_t wb = (int64_t)kp_max_i(1, bb[2] - bb[0]);
            int64_t hb = (int64_t)kp_max_i(1, bb[3] - bb[1]);
            int64_t cxb2 = (int64_t)bb[0] + (int64_t)bb[2];
            int64_t min_h = (ha < hb) ? ha : hb;
            int64_t min_w = (wa < wb) ? wa : wb;
            int64_t y_ov = (int64_t)kp_min_i(ba[3], bb[3]) - (int64_t)kp_max_i(ba[1], bb[1]);
            int64_t x_ov = (int64_t)kp_min_i(ba[2], bb[2]) - (int64_t)kp_max_i(ba[0], bb[0]);
            if (x_ov < 0) x_ov = 0;
            if (y_ov * 100LL >= 35LL * min_h && x_ov * 100LL <= 35LL * min_w && cxa2 != cxb2) {
                has_sbs = 1;
                break;
            }
        }
    }

    out->ux0 = ux0; out->uy0 = uy0; out->ux1 = ux1; out->uy1 = uy1;
    out->union_area = uni_a;
    out->overlap_area = ov_a;
    out->min_panel_area = min_pa;
    out->connected = (vis == (uint8_t)((1u << (unsigned)k) - 1u)) ? 1 : 0;
    out->has_side_by_side = has_sbs;
    return 1;
}

/* Reject composites whose union rectangle encloses a significant non-member panel (exact-D1 invariant). */
static int kp_boxes_nonmember_intrusion_ok(
    const int *all_boxes4, int n, int start, int k,
    int ux0, int uy0, int ux1, int uy1,
    int max_panel_pm, int max_tot_pm
) {
    int64_t urect = (int64_t)(ux1 - ux0) * (int64_t)(uy1 - uy0);
    if (urect <= 0) return 0;
    int64_t tot_intr = 0;
    for (int m = 0; m < n; m++) {
        if (m >= start && m < start + k) continue;
        const int *b = all_boxes4 + (size_t)m * 4u;
        int64_t ox = (int64_t)kp_min_i(b[2], ux1) - (int64_t)kp_max_i(b[0], ux0);
        int64_t oy = (int64_t)kp_min_i(b[3], uy1) - (int64_t)kp_max_i(b[1], uy0);
        if (ox <= 0 || oy <= 0) continue;
        int64_t intr = ox * oy;
        int64_t pa = (int64_t)kp_max_i(1, b[2] - b[0]) * (int64_t)kp_max_i(1, b[3] - b[1]);
        if (intr * 1000LL >= (int64_t)max_panel_pm * pa) return 0;
        tot_intr += intr;
        if (tot_intr * 1000LL > (int64_t)max_tot_pm * urect) return 0;
    }
    return 1;
}

/* Paradigm 2 Solver: Native 2D Spatial Composite (KP_LAYOUT_COMPOSITE, Lean 4 `solveComposite_fit_and_exact_harmony`):
 * - Overlapping regime: slanted diagonals, overhanging speech bubbles/text boxes, interlocking groups.
 * - Clean-gutter regime: compact 2D clusters (2-over-1, 1-over-2, 2x2, 3-across, column+stack, 2x3). */
static int kp_solve_composite_c(
    const int *all_boxes4, int n, int start, int k, int rtl,
    double max_z, int target_w, int target_h,
    double *out_scales, double *out_fill, int *out_is_overlap
) {
    const int *boxes4 = all_boxes4 + (size_t)start * 4u;
    kp_union_stats_t st;
    if (!kp_boxes_union_stats_c(boxes4, k, &st)) return 0;
    int64_t uw = (int64_t)st.ux1 - (int64_t)st.ux0;
    int64_t uh = (int64_t)st.uy1 - (int64_t)st.uy0;
    if (uw <= 0 || uh <= 0 || uw > KOMAPRESS_MAX_DIM || uh > KOMAPRESS_MAX_DIM) return 0;
    int64_t urect = uw * uh;

    int is_ov = (st.connected && st.overlap_area > 0 && st.overlap_area * 200LL >= st.min_panel_area) ? 1 : 0;
    if (is_ov) {
        if (st.union_area * 100LL < 72LL * urect) return 0;
        if (!kp_boxes_nonmember_intrusion_ok(all_boxes4, n, start, k, st.ux0, st.uy0, st.ux1, st.uy1, 350, 180)) return 0;
    } else {
        if (!st.has_side_by_side) return 0;
        if (k == 2 && kp_pair_is_row_c(boxes4, boxes4 + 4, rtl, 0)) return 0;
        if (st.union_area * 100LL < 76LL * urect) return 0;
        if (!kp_boxes_nonmember_intrusion_ok(all_boxes4, n, start, k, st.ux0, st.uy0, st.ux1, st.uy1, 120, 60)) return 0;
    }

    double sx = (double)target_w / (double)uw;
    double sy = (double)target_h / (double)uh;
    double sc = (sx < sy) ? sx : sy;
    if (max_z < sc) sc = max_z;
    for (int m = 0; m < k; m++) out_scales[m] = sc;
    *out_fill = ((double)st.union_area * sc * sc) / ((double)target_w * (double)target_h);
    if (out_is_overlap) *out_is_overlap = is_ov;
    return 1;
}

KP_API int pack_upright_dp_c(
    const int *boxes4,
    int n,
    int page_w,
    int page_h,
    int rtl,
    int target_w,
    int target_h,
    float target_zoom_f,
    float max_zoom_f,
    float min_solo_ratio_f,
    int gap,
    const float *min_scales,
    int *out_screen_start,
    int *out_screen_count,
    int *out_screen_layout,
    float *out_panel_scales
) {
    if (n < 0 || n > 4096 || page_w <= 0 || page_h <= 0 || target_w <= 0 || target_h <= 0 || gap < 0) return -1;
    if (!kp_is_finite_f(target_zoom_f) || !kp_is_finite_f(max_zoom_f) || !kp_is_finite_f(min_solo_ratio_f)) return -1;
    if (target_zoom_f <= 0.0f || max_zoom_f <= 0.0f || min_solo_ratio_f < 0.0f) return -1;
    if (!out_screen_start || !out_screen_count || !out_screen_layout || !out_panel_scales) return -1;
    if (n > 0 && (!boxes4 || !kp_boxes4_valid(boxes4, n))) return -1;
    if (min_scales != NULL) {
        for (int i = 0; i < n; i++) {
            if (!kp_is_finite_f(min_scales[i]) || min_scales[i] < 0.0f) return -1;
        }
    }

    if (n == 0) return 0;
    double sx_b = (double)target_w / (double)page_w;
    double sy_b = (double)target_h / (double)page_h;
    double base_scale = (sx_b < sy_b) ? sx_b : sy_b;
    if (n == 1) {
        int bw0 = boxes4[2] - boxes4[0];
        int bh0 = boxes4[3] - boxes4[1];
        /* Preserve a genuine tight single-panel crop (e.g. removing asymmetric blank page margin)
         * instead of discarding boxes4[0] into whole_fallback! */
        if (bw0 >= 32 && bh0 >= 32
            && ((int64_t)bw0 * 100LL < 96LL * (int64_t)page_w
                || (int64_t)bh0 * 100LL < 96LL * (int64_t)page_h)) {
            double s0 = (double)target_w / (double)bw0;
            double sh0 = (double)target_h / (double)bh0;
            if (sh0 < s0) s0 = sh0;
            double max_z1 = base_scale * (double)max_zoom_f;
            if ((double)target_w / (double)page_w > max_z1) max_z1 = (double)target_w / (double)page_w;
            if (s0 > max_z1) s0 = max_z1;
            out_screen_start[0] = 0;
            out_screen_count[0] = 1;
            out_screen_layout[0] = KP_LAYOUT_SOLO;
            out_panel_scales[0] = (float)s0;
            return 1;
        }
        out_panel_scales[0] = (float)base_scale;
        return 0;
    }

    /* Uniform-column tall Suri/webtoon strips (H > 2.65*W): preserve full column scale across all strips! */
    if ((double)page_h > (double)page_w * KP_WEBTOON_ASPECT_RATIO) {
        int max_bw = 0;
        for (int i = 0; i < n; i++) {
            const int *b = boxes4 + (size_t)i * 4u;
            int bw = b[2] - b[0];
            if (bw > max_bw) max_bw = bw;
        }
        int uniform_col = (max_bw >= (int)(0.35 * (double)page_w));
        for (int i = 0; i < n && uniform_col; i++) {
            const int *b = boxes4 + (size_t)i * 4u;
            if ((double)(b[2] - b[0]) < 0.90 * (double)max_bw) uniform_col = 0;
            if (i > 0 && b[1] < boxes4[(size_t)(i - 1) * 4u + 1u]) uniform_col = 0;
        }
        if (uniform_col) {
            double wt_max_z = base_scale * (double)max_zoom_f;
            if ((double)target_w / (double)page_w > wt_max_z) wt_max_z = (double)target_w / (double)page_w;
            double col_s = (double)target_w / (double)(max_bw > 1 ? max_bw : 1);
            if (col_s > wt_max_z) col_s = wt_max_z;
            int n_scr_wt = 0;
            int idx = 0;
            while (idx < n) {
                const int *b0 = boxes4 + (size_t)idx * 4u;
                double bw0 = (double)(b0[2] - b0[0] > 1 ? b0[2] - b0[0] : 1);
                double bh0 = (double)(b0[3] - b0[1] > 1 ? b0[3] - b0[1] : 1);
                double s_solo0 = ((double)target_w / bw0 < (double)target_h / bh0)
                    ? ((double)target_w / bw0) : ((double)target_h / bh0);
                if (s_solo0 > wt_max_z) s_solo0 = wt_max_z;
                double sum_h = bh0 * col_s;
                int cnt = 1;
                if (bh0 * col_s <= (double)target_h + 1e-6) {
                    while (idx + cnt < n && cnt < 4) {
                        const int *bk = boxes4 + (size_t)(idx + cnt) * 4u;
                        double bhk = (double)(bk[3] - bk[1] > 1 ? bk[3] - bk[1] : 1);
                        double next_h = sum_h + (double)gap + bhk * col_s;
                        if (next_h <= (double)target_h + 1e-6) {
                            sum_h = next_h;
                            cnt++;
                        } else {
                            break;
                        }
                    }
                }
                out_screen_start[n_scr_wt] = idx;
                out_screen_count[n_scr_wt] = cnt;
                out_screen_layout[n_scr_wt] = (cnt == 1) ? KP_LAYOUT_SOLO : KP_LAYOUT_VSTACK;
                if (cnt == 1) {
                    out_panel_scales[idx] = (float)s_solo0;
                } else {
                    for (int m = 0; m < cnt; m++) {
                        out_panel_scales[idx + m] = (float)col_s;
                    }
                }
                n_scr_wt++;
                idx += cnt;
            }
            return n_scr_wt;
        }
    }

    double target_zoom = (double)target_zoom_f;
    double max_zoom = (double)max_zoom_f;
    double min_solo_ratio = (double)min_solo_ratio_f;
    double max_z = base_scale * max_zoom;
    if ((double)target_w / (double)page_w > max_z) max_z = (double)target_w / (double)page_w;

    double *solo_scales = (double *)malloc((size_t)n * sizeof(double));
    double *solo_fills  = (double *)malloc((size_t)n * sizeof(double));
    double *dp          = (double *)malloc((size_t)(n + 1) * sizeof(double));
    int    *ch_prev     = (int *)malloc((size_t)(n + 1) * sizeof(int));
    int    *ch_layout   = (int *)malloc((size_t)(n + 1) * sizeof(int));
    double *ch_scales   = (double *)malloc((size_t)(n + 1) * (size_t)KP_DP_MAX_K * sizeof(double));
    if (!solo_scales || !solo_fills || !dp || !ch_prev || !ch_layout || !ch_scales) {
        free(solo_scales); free(solo_fills); free(dp); free(ch_prev); free(ch_layout); free(ch_scales);
        return -1;
    }

    double max_solo = 0.0;
    double tgt_area = (double)target_w * (double)target_h;
    for (int i = 0; i < n; i++) {
        const int *b = boxes4 + (size_t)i * 4u;
        double bw = (double)(b[2] - b[0] > 1 ? b[2] - b[0] : 1);
        double bh = (double)(b[3] - b[1] > 1 ? b[3] - b[1] : 1);
        double s = (double)target_w / bw;
        double sh = (double)target_h / bh;
        if (sh < s) s = sh;
        if (max_z < s) s = max_z;
        solo_scales[i] = s;
        solo_fills[i] = (bw * s) * (bh * s) / tgt_area;
        if (s > max_solo) max_solo = s;
    }

    if (max_solo <= base_scale * 1.12) {
        free(solo_scales); free(solo_fills); free(dp); free(ch_prev); free(ch_layout); free(ch_scales);
        out_panel_scales[0] = (float)base_scale;
        return 0;
    }

    const double INF = 1e9;
    for (int i = 0; i <= n; i++) { dp[i] = INF; ch_prev[i] = -1; ch_layout[i] = 0; }
    dp[0] = 0.0;

    for (int i = 0; i < n; i++) {
        if (dp[i] >= INF) continue;
        int j_max = (i + KP_DP_MAX_K < n) ? (i + KP_DP_MAX_K) : n;
        for (int j = i + 1; j <= j_max; j++) {
            int k = j - i;
            int ws[KP_DP_MAX_K] = {0}, hs[KP_DP_MAX_K] = {0};
            for (int m = 0; m < k; m++) {
                const int *b = boxes4 + (size_t)(i + m) * 4u;
                ws[m] = (b[2] - b[0] > 1) ? (b[2] - b[0]) : 1;
                hs[m] = (b[3] - b[1] > 1) ? (b[3] - b[1]) : 1;
            }
            static const int ROW_LAYOUTS[5] = {
                KP_LAYOUT_SOLO, KP_LAYOUT_VSTACK, KP_LAYOUT_HSTACK,
                KP_LAYOUT_GRID_TOP2, KP_LAYOUT_GRID_BOT2
            };
            kp_dp_cand_t cands[6];
            int nc = 0;
            for (int li = 0; li < 5; li++) {
                int rc_rows[4];
                int nr = kp_dp_layout_rows(ROW_LAYOUTS[li], k, rc_rows);
                if (nr > 0 && kp_solve_rows_c(boxes4 + (size_t)i * 4u, ws, hs, k, rc_rows, nr, rtl,
                                              max_z, target_w, target_h, gap, cands[nc].scales, &cands[nc].fill)) {
                    cands[nc].layout = ROW_LAYOUTS[li];
                    cands[nc].is_overlap = 0;
                    nc++;
                }
            }
            if (k >= 2 && kp_solve_composite_c(boxes4, n, i, k, rtl, max_z, target_w, target_h,
                                               cands[nc].scales, &cands[nc].fill, &cands[nc].is_overlap)) {
                cands[nc].layout = KP_LAYOUT_COMPOSITE;
                nc++;
            }

            for (int ci = 0; ci < nc; ci++) {
                int lay = cands[ci].layout;
                int is_ov = cands[ci].is_overlap;
                const double *scs = cands[ci].scales;
                double fill = cands[ci].fill;
                int ok = 1;
                for (int m = 0; m < k; m++) {
                    if (scs[m] < base_scale * 0.99) { ok = 0; break; }
                }
                if (!ok) continue;
                /* On cramped high-resolution multi-panel pages (n >= 3, base_scale < 0.62) where
                 * individual panels gain >= 14% scale by splitting across 2+ screens, refuse to cram
                 * all n panels onto 1 single whole-page-scale screen (eliminates cramped_undersplit!). */
                if (n >= 3 && k == n && base_scale < 0.62 && max_solo > base_scale * 1.12) {
                    double max_k_sc = 0.0;
                    for (int m = 0; m < k; m++) {
                        if (scs[m] > max_k_sc) max_k_sc = scs[m];
                    }
                    if (max_k_sc <= base_scale * 1.04) continue;
                }

                double min_gf = solo_fills[i], max_gf = solo_fills[i];
                int has_true_sliver = 0;
                for (int m = 0; m < k; m++) {
                    if (solo_fills[i + m] < min_gf) min_gf = solo_fills[i + m];
                    if (solo_fills[i + m] > max_gf) max_gf = solo_fills[i + m];
                    int mx_d = kp_max_i(ws[m], hs[m]), mn_d = kp_max_i(1, kp_min_i(ws[m], hs[m]));
                    if (solo_fills[i + m] < 0.25 && (int64_t)mx_d * 10LL >= 22LL * (int64_t)mn_d) {
                        has_true_sliver = 1;
                    }
                }
                int sliver_ok = ((lay == KP_LAYOUT_VSTACK || lay == KP_LAYOUT_HSTACK)
                                 && k == 2 && has_true_sliver && max_gf >= 0.35);
                double min_pack_zoom = (target_zoom < 1.40) ? target_zoom : 1.40;
                for (int m = 0; m < k; m++) {
                    if (sliver_ok && solo_fills[i + m] < 0.25) continue;
                    if (scs[m] < min_solo_ratio * solo_scales[i + m]) { ok = 0; break; }
                    double eff_min_pz = (lay == KP_LAYOUT_COMPOSITE && is_ov && scs[m] >= 0.78 * solo_scales[i + m])
                        ? (min_pack_zoom * 0.85) : min_pack_zoom;
                    if (k > 1 && solo_scales[i + m] >= base_scale * target_zoom && scs[m] < base_scale * eff_min_pz) { ok = 0; break; }
                }
                if (!ok) continue;

                double f_pen1 = (0.85 - fill > 0.0) ? (0.85 - fill) : 0.0;
                double f_pen2 = (0.36 - fill > 0.0) ? (0.36 - fill) : 0.0;
                double cost = 1.0 + 0.90 * f_pen1 + 2.4 * f_pen2 * f_pen2;
                if (k == 1 && fill < 0.16) {
                    double tiny = 0.16 - fill;
                    cost += 90.0 * tiny * tiny;
                }
                for (int m = 0; m < k; m++) {
                    double mag = scs[m] / base_scale;
                    double solo_mag = solo_scales[i + m] / base_scale;
                    if (!(sliver_ok && solo_fills[i + m] < 0.25)) {
                        double desired = (target_zoom < solo_mag) ? target_zoom : solo_mag;
                        if (mag < desired) cost += 2.2 * (desired - mag);
                        if (solo_mag >= 1.75 && mag < 1.55) cost += 0.45 * (1.55 - mag);
                    }
                    if (min_scales != NULL) {
                        double req_sc = (double)min_scales[i + m];
                        if (solo_scales[i + m] < req_sc) req_sc = solo_scales[i + m];
                        if (scs[m] < req_sc * 0.96) {
                            double def = (req_sc - scs[m]) / (base_scale > 1e-6 ? base_scale : 1e-6);
                            cost += 8.0 * def * def;
                        }
                    }
                }
                if (lay == KP_LAYOUT_HSTACK || lay == KP_LAYOUT_GRID_TOP2 || lay == KP_LAYOUT_GRID_BOT2) cost += 0.04;
                /* Prefer native 2D composite over separated/repacked layouts when scale is competitive:
                 * stronger bonus for overlapping diagonals/bubbles, gentle bonus for clean 2D blocks. */
                if (lay == KP_LAYOUT_COMPOSITE) cost -= (is_ov ? 0.12 : 0.03);

                if (dp[i] + cost < dp[j]) {
                    dp[j] = dp[i] + cost;
                    ch_prev[j] = i;
                    ch_layout[j] = lay;
                    for (int m = 0; m < k; m++) ch_scales[(size_t)j * (size_t)KP_DP_MAX_K + (size_t)m] = scs[m];
                }
            }
        }
    }

    int n_scr = 0;
    int cur = n;
    while (cur > 0) {
        if (ch_prev[cur] < 0) {
            free(solo_scales); free(solo_fills); free(dp); free(ch_prev); free(ch_layout); free(ch_scales);
            out_panel_scales[0] = (float)base_scale;
            return 0;
        }
        int prev = ch_prev[cur];
        out_screen_start[n_scr] = prev;
        out_screen_count[n_scr] = cur - prev;
        out_screen_layout[n_scr] = ch_layout[cur];
        for (int m = 0; m < cur - prev; m++) {
            out_panel_scales[prev + m] = (float)ch_scales[(size_t)cur * (size_t)KP_DP_MAX_K + (size_t)m];
        }
        n_scr++;
        cur = prev;
    }
    for (int l = 0, r = n_scr - 1; l < r; l++, r--) {
        int ts = out_screen_start[l]; out_screen_start[l] = out_screen_start[r]; out_screen_start[r] = ts;
        int tc = out_screen_count[l]; out_screen_count[l] = out_screen_count[r]; out_screen_count[r] = tc;
        int tl = out_screen_layout[l]; out_screen_layout[l] = out_screen_layout[r]; out_screen_layout[r] = tl;
    }

    double max_achieved = 0.0;
    for (int i = 0; i < n; i++) {
        double m = (double)out_panel_scales[i] / base_scale;
        if (m > max_achieved) max_achieved = m;
    }
    int collapse = (max_achieved <= 1.12);
    if (!collapse && n_scr >= 2) {
        double min_fill = 1e9;
        double f0 = 0.0, f1 = 0.0;
        for (int s = 0; s < n_scr; s++) {
            double used = 0.0;
            int st = out_screen_start[s], cnt = out_screen_count[s];
            if (out_screen_layout[s] == KP_LAYOUT_COMPOSITE && cnt >= 2 && cnt <= KP_DP_MAX_K) {
                kp_union_stats_t ust;
                double sc = (double)out_panel_scales[st];
                if (kp_boxes_union_stats_c(boxes4 + (size_t)st * 4u, cnt, &ust)) {
                    used = (double)ust.union_area * sc * sc;
                }
            } else {
                for (int m = 0; m < cnt; m++) {
                    const int *b = boxes4 + (size_t)(st + m) * 4u;
                    double sc = (double)out_panel_scales[st + m];
                    double bw_m = (double)kp_max_i(1, b[2] - b[0]);
                    double bh_m = (double)kp_max_i(1, b[3] - b[1]);
                    used += (bw_m * sc) * (bh_m * sc);
                }
            }
            double fl = used / tgt_area;
            if (fl < min_fill) min_fill = fl;
            if (s == 0) f0 = fl;
            if (s == 1) f1 = fl;
        }
        double low_fill_lim = (n >= 3 && base_scale < 0.62) ? 0.24 : 0.30;
        if (max_achieved <= 1.25 && min_fill < low_fill_lim) collapse = 1;
        if (!collapse && n_scr == 2 && min_fill < 0.22) {
            int main_s = (f0 >= f1) ? 0 : 1;
            double main_mag = 0.0;
            int st = out_screen_start[main_s], cnt = out_screen_count[main_s];
            for (int m = 0; m < cnt; m++) {
                double mm = (double)out_panel_scales[st + m] / base_scale;
                if (mm > main_mag) main_mag = mm;
            }
            if (main_mag <= 1.20) collapse = 1;
        }
    }

    free(solo_scales); free(solo_fills); free(dp); free(ch_prev); free(ch_layout); free(ch_scales);
    if (collapse) {
        out_panel_scales[0] = (float)base_scale;
        return 0;
    }
    return n_scr;
}

/* =========================================================================
 * Typography-Density Minimum Legible Scale Floor Estimator
 * ========================================================================= */

KP_API int estimate_panel_min_scales_c(
    const uint8_t *gray,
    int w,
    int h,
    const int *boxes4,
    int n_boxes,
    float base_scale,
    float max_z,
    float min_glyph_px,
    float *out_scales
) {
    if (!gray || !valid_dims(w, h) || n_boxes < 0 || n_boxes > 4096) return -1;
    if (!kp_is_finite_f(base_scale) || !kp_is_finite_f(max_z) || !kp_is_finite_f(min_glyph_px)) return -1;
    if (n_boxes == 0) return 0;
    if (!boxes4 || !out_scales) return -1;

    int short_d = (h < w) ? h : w;
    if (short_d < 1) short_d = 1;
    int min_dim = (int)(((int64_t)short_d * 4LL + 500LL) / 1000LL);
    if (min_dim < 3) min_dim = 3;
    int max_dim = (int)(((int64_t)short_d * 42LL + 500LL) / 1000LL);
    if (max_dim < 18) max_dim = 18;
    if (max_dim > KOMAPRESS_MAX_DIM) max_dim = KOMAPRESS_MAX_DIM;

    int32_t *h_hist = (int32_t *)malloc((size_t)(max_dim + 1) * sizeof(int32_t));
    if (!h_hist) return -1;

    uint8_t *dark = NULL;
    int32_t *labels = NULL;
    size_t pix_cap = 0;

    int bbox_cap = 4096;
    int *bboxes = (int *)malloc((size_t)bbox_cap * 5u * sizeof(int));
    if (!bboxes) {
        free(h_hist);
        return -1;
    }

    int rc = 0;
    for (int bi = 0; bi < n_boxes; bi++) {
        int x0 = kp_clamp_i(boxes4[bi * 4], 0, w);
        int y0 = kp_clamp_i(boxes4[bi * 4 + 1], 0, h);
        int x1 = kp_clamp_i(boxes4[bi * 4 + 2], x0, w);
        int y1 = kp_clamp_i(boxes4[bi * 4 + 3], y0, h);
        int bw = x1 - x0;
        int bh = y1 - y0;
        if (bw < 32 || bh < 32) {
            out_scales[bi] = base_scale;
            continue;
        }

        size_t sub_n = (size_t)bw * (size_t)bh;
        int64_t bright_cnt = 0;
        int64_t dark_cnt = 0;
        for (int y = 0; y < bh; y++) {
            const uint8_t *row = gray + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
            for (int x = 0; x < bw; x++) {
                bright_cnt += (row[x] >= 225u);
                dark_cnt += (row[x] <= 45u);
            }
        }
        int check_white_bubbles = (((double)bright_cnt / (double)sub_n) >= 0.025);
        int check_dark_bubbles = (((double)dark_cnt / (double)sub_n) >= 0.12);
        if (!check_white_bubbles && !check_dark_bubbles) {
            out_scales[bi] = base_scale;
            continue;
        }

        if (!dark || !labels || sub_n > pix_cap) {
            free(dark);
            free(labels);
            dark = (uint8_t *)malloc(sub_n);
            labels = (int32_t *)kp_malloc_n(sub_n, sizeof(int32_t));
            if (!dark || !labels) {
                rc = -1;
                break;
            }
            pix_cap = sub_n;
        }

        double best_req = (double)base_scale;
        for (int polarity = 0; polarity < 2; polarity++) {
            if (polarity == 0 && !check_white_bubbles) continue;
            if (polarity == 1 && !check_dark_bubbles) continue;

            for (int y = 0; y < bh; y++) {
                const uint8_t *row = gray + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
                uint8_t *drow = dark + (size_t)y * (size_t)bw;
                if (polarity == 0) {
                    for (int x = 0; x < bw; x++) drow[x] = (row[x] < 140u) ? 1u : 0u;
                } else {
                    for (int x = 0; x < bw; x++) drow[x] = (row[x] > 180u) ? 1u : 0u;
                }
            }

            int total = cc_label_u8(dark, bw, bh, labels, bboxes, bbox_cap);
            if (total < 0) { rc = -1; break; }
            if (total > bbox_cap && total <= 524288) {
                free(bboxes);
                bboxes = (int *)malloc((size_t)total * 5u * sizeof(int));
                if (!bboxes) { rc = -1; break; }
                bbox_cap = total;
                total = cc_label_u8(dark, bw, bh, labels, bboxes, bbox_cap);
                if (total < 0) { rc = -1; break; }
            }
            int stored = (total < bbox_cap) ? total : bbox_cap;

            memset(h_hist, 0, (size_t)(max_dim + 1) * sizeof(int32_t));
            int n_heights = 0;
            for (int k = 0; k < stored; k++) {
                int cx0 = bboxes[k * 5];
                int cy0 = bboxes[k * 5 + 1];
                int cx1 = bboxes[k * 5 + 2];
                int cy1 = bboxes[k * 5 + 3];
                int px = bboxes[k * 5 + 4];
                int cw = cx1 - cx0;
                int ch = cy1 - cy0;
                if (px < 6 || ch < min_dim || ch > max_dim || cw > max_dim) continue;
                int mx_d = (cw > ch) ? cw : ch;
                int mn_d = (cw < ch) ? cw : ch;
                if (mn_d < 1) mn_d = 1;
                double aspect = (double)mx_d / (double)mn_d;
                double area_d = (double)((cw * ch > 1) ? (cw * ch) : 1);
                double fill = (double)px / area_d;
                if (aspect > 4.0 || fill < 0.14 || fill > 0.88) continue;

                int py0 = (cy0 - 2 > 0) ? (cy0 - 2) : 0;
                int py1 = (cy1 + 2 < bh) ? (cy1 + 2) : bh;
                int px0 = (cx0 - 2 > 0) ? (cx0 - 2) : 0;
                int px1 = (cx1 + 2 < bw) ? (cx1 + 2) : bw;
                int64_t p_tot = (int64_t)(py1 - py0) * (int64_t)(px1 - px0);
                int64_t p_bg = 0;
                for (int y = py0; y < py1; y++) {
                    const uint8_t *row = gray + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
                    if (polarity == 0) {
                        for (int x = px0; x < px1; x++) p_bg += (row[x] >= 220u);
                    } else {
                        for (int x = px0; x < px1; x++) p_bg += (row[x] <= 55u);
                    }
                }
                if (p_tot > 0 && ((double)p_bg / (double)p_tot) >= 0.35) {
                    h_hist[ch]++;
                    n_heights++;
                }
            }

            if (n_heights >= 8) {
                double q25_h = kp_hist_percentile_d(h_hist, max_dim + 1, (int64_t)n_heights, 25.0);
                double denom = (q25_h > 4.0) ? q25_h : 4.0;
                double req = (double)min_glyph_px / denom;
                if (req > (double)max_z) req = (double)max_z;
                if (req > best_req) best_req = req;
            }
        }
        if (rc != 0) break;
        out_scales[bi] = (float)best_req;
    }

    free(dark);
    free(labels);
    free(bboxes);
    free(h_hist);
    return rc;
}

/* =========================================================================
 * Bezel Inset Rotation, Footer Reserve & Screen Compositor
 * ========================================================================= */

KP_API int kp_rotate_insets_for_landscape(
    const int *in_insets4,
    int rot_mode,
    int *out_insets4
) {
    if (!in_insets4 || !out_insets4) return -1;
    int it = kp_max_i(0, in_insets4[0]);
    int ir = kp_max_i(0, in_insets4[1]);
    int ib = kp_max_i(0, in_insets4[2]);
    int il = kp_max_i(0, in_insets4[3]);
    if (rot_mode == 1) { /* cw */
        out_insets4[0] = ir; out_insets4[1] = ib; out_insets4[2] = il; out_insets4[3] = it;
    } else if (rot_mode == 2) { /* ccw */
        out_insets4[0] = il; out_insets4[1] = it; out_insets4[2] = ir; out_insets4[3] = ib;
    } else {
        out_insets4[0] = it; out_insets4[1] = ir; out_insets4[2] = ib; out_insets4[3] = il;
    }
    return 0;
}

KP_API int kp_footer_reserve_px(
    int progress_bar,
    int bar_height,
    int page_numbers,
    int screen_h
) {
    if (screen_h <= 0) return 0;
    int64_t bar_h = progress_bar ? ((int64_t)kp_max_i(0, bar_height) + 2LL) : 0LL;
    int64_t num_h = page_numbers ? 12LL : 0LL;
    int64_t res = kp_max_i64(bar_h, num_h);
    return (res > 0LL) ? (int)kp_min_i64(res, (int64_t)(screen_h / 4)) : 0;
}

static int kp_resize_into_canvas(
    const uint8_t *crop_u8, int cw_b, int ch_b,
    uint8_t *canvas, int cw_c, int ch_c,
    int x, int y, int nw, int nh,
    int is_lanczos,
    int min_x, int min_y, int max_x, int max_y
) {
    (void)ch_c;
    int dx0 = kp_max_i(min_x, x);
    int dy0 = kp_max_i(min_y, y);
    int dx1 = kp_min_i(max_x, x + nw);
    int dy1 = kp_min_i(max_y, y + nh);
    if (dx1 <= dx0 || dy1 <= dy0) return 0;

    if (dx0 == x && dy0 == y && (dx1 - dx0) == nw && (dy1 - dy0) == nh) {
        if (cw_b == nw && ch_b == nh) {
            for (int r = 0; r < nh; r++) {
                memcpy(canvas + (size_t)(dy0 + r) * (size_t)cw_c + (size_t)dx0,
                       crop_u8 + (size_t)r * (size_t)cw_b, (size_t)nw);
            }
            return 0;
        }
        return resize_u8_separable(
            crop_u8, cw_b, cw_b, ch_b,
            canvas + (size_t)dy0 * (size_t)cw_c + (size_t)dx0, cw_c, nw, nh,
            is_lanczos
        );
    }

    /* Clipped paste: resize to true (nw, nh) first so aspect ratio is never distorted */
    const uint8_t *src_full = crop_u8;
    uint8_t *tmp = NULL;
    if (cw_b != nw || ch_b != nh) {
        tmp = (uint8_t *)malloc((size_t)nw * (size_t)nh);
        if (!tmp) return -1;
        if (resize_u8_separable(crop_u8, cw_b, cw_b, ch_b, tmp, nw, nw, nh, is_lanczos) != 0) {
            free(tmp);
            return -1;
        }
        src_full = tmp;
    }
    int sx0 = dx0 - x, sy0 = dy0 - y;
    int copy_w = dx1 - dx0, copy_h = dy1 - dy0;
    for (int r = 0; r < copy_h; r++) {
        memcpy(canvas + (size_t)(dy0 + r) * (size_t)cw_c + (size_t)dx0,
               src_full + (size_t)(sy0 + r) * (size_t)nw + (size_t)sx0, (size_t)copy_w);
    }
    free(tmp);
    return 0;
}

typedef struct {
    uint8_t *crop;
    int cw;
    int ch;
    int nw;
    int nh;
} kp_comp_item_t;

/* Copy rect [x0, y0, x1, y1] from gray (gw x gh), filling out-of-bounds pixels with substrate bg_u8. */
static void kp_copy_rect_padded_u8(
    const uint8_t *gray, int gw, int gh,
    int x0, int y0, int x1, int y1, uint8_t bg_u8, uint8_t *dst
) {
    int cw = x1 - x0, ch = y1 - y0;
    if (x0 >= 0 && y0 >= 0 && x1 <= gw && y1 <= gh) {
        for (int r = 0; r < ch; r++) {
            memcpy(dst + (size_t)r * (size_t)cw,
                   gray + (size_t)(y0 + r) * (size_t)gw + (size_t)x0, (size_t)cw);
        }
        return;
    }
    memset(dst, bg_u8, (size_t)cw * (size_t)ch);
    int rx0 = kp_max_i(0, x0), ry0 = kp_max_i(0, y0);
    int rx1 = kp_min_i(gw, x1), ry1 = kp_min_i(gh, y1);
    if (rx1 > rx0 && ry1 > ry0) {
        int ox = rx0 - x0, oy = ry0 - y0, cw_in = rx1 - rx0;
        for (int r = ry0; r < ry1; r++) {
            memcpy(dst + (size_t)(oy + (r - ry0)) * (size_t)cw + (size_t)ox,
                   gray + (size_t)r * (size_t)gw + (size_t)rx0, (size_t)cw_in);
        }
    }
}

/* Descreen a panel/composite crop BEFORE masking so halftone blur never bleeds bg across mask edges. */
static int kp_maybe_descreen_u8(uint8_t **crop_io, int cw, int ch, int nw, int nh, int descreen) {
    if (!descreen || cw < 32 || ch < 32) return 0;
    if (!(nw < (int)((double)cw * 0.92) || nh < (int)((double)ch * 0.92))) return 0;
    uint8_t *desc = (uint8_t *)malloc((size_t)cw * (size_t)ch);
    if (!desc) return -1;
    if (descreen_halftone_u8(*crop_io, desc, cw, ch, 256) == 1) {
        free(*crop_io);
        *crop_io = desc;
    } else {
        free(desc);
    }
    return 0;
}

/* Rasterize a region's combined polygon and/or binary pixel ownership mask into out_mask (cw x ch). */
static void kp_rasterize_region_mask_u8(
    const kp_region_list_t *regions, const kp_region_t *reg, int cw, int ch, uint8_t *out_mask
) {
    size_t csz = (size_t)cw * (size_t)ch;
    if (reg->poly_count >= 3 && reg->poly_offset >= 0 && regions->poly_xy
        && (int64_t)reg->poly_offset * 2LL + (int64_t)reg->poly_count * 2LL <= (int64_t)regions->poly_xy_len) {
        if (kp_rasterize_poly_u8(regions->poly_xy + (size_t)reg->poly_offset * 2u,
                                 reg->poly_count, reg->x0, reg->y0, cw, ch, out_mask) != 0) {
            memset(out_mask, 1, csz);
        }
    } else {
        memset(out_mask, 1, csz);
    }
    if (reg->mask_offset >= 0 && regions->masks_u8
        && reg->mask_w == cw && reg->mask_h == ch
        && (int64_t)reg->mask_offset + (int64_t)csz <= (int64_t)regions->masks_len) {
        const uint8_t *mk = regions->masks_u8 + (size_t)reg->mask_offset;
        for (size_t k = 0; k < csz; k++) if (!mk[k]) out_mask[k] = 0u;
    }
}

/* Primitive 1: Native 2D Spatial Composite compositor (KP_LAYOUT_COMPOSITE).
 * Renders member panels [start_idx .. start_idx + count - 1] in exact native page coordinates
 * inside their bounding union while masking out any non-member panels. */
static int kp_compose_composite_u8(
    const uint8_t *gray, int gw, int gh,
    const kp_region_list_t *regions, int start_idx, int count, const float *scales,
    int target_w, int target_h, int il, int it, int avail_w, int avail_h,
    uint8_t bg_u8, int descreen_halftones, uint8_t *out_canvas
) {
    int ux0 = regions->regions[start_idx].x0, uy0 = regions->regions[start_idx].y0;
    int ux1 = regions->regions[start_idx].x1, uy1 = regions->regions[start_idx].y1;
    for (int i = 0; i < count; i++) {
        const kp_region_t *reg = &regions->regions[start_idx + i];
        if (!kp_is_finite_f(scales[i]) || scales[i] <= 0.0f) return -1;
        int64_t cw64 = (int64_t)reg->x1 - (int64_t)reg->x0;
        int64_t ch64 = (int64_t)reg->y1 - (int64_t)reg->y0;
        if (cw64 <= 0 || ch64 <= 0 || cw64 > KOMAPRESS_MAX_DIM || ch64 > KOMAPRESS_MAX_DIM) return -1;
        if (reg->x0 < ux0) ux0 = reg->x0;
        if (reg->y0 < uy0) uy0 = reg->y0;
        if (reg->x1 > ux1) ux1 = reg->x1;
        if (reg->y1 > uy1) uy1 = reg->y1;
    }
    int64_t uw64 = (int64_t)ux1 - (int64_t)ux0, uh64 = (int64_t)uy1 - (int64_t)uy0;
    size_t usz = 0;
    if (uw64 <= 0 || uh64 <= 0 || uw64 > KOMAPRESS_MAX_DIM || uh64 > KOMAPRESS_MAX_DIM
        || !kp_mul_size((size_t)uw64, (size_t)uh64, &usz) || usz > (128u * 1024u * 1024u)) {
        return -1;
    }
    int uw = (int)uw64, uh = (int)uh64;
    uint8_t *comp_crop = (uint8_t *)malloc(usz);
    uint8_t *comp_mask = (uint8_t *)calloc(usz, 1u);
    if (!comp_crop || !comp_mask) { free(comp_crop); free(comp_mask); return -1; }

    kp_copy_rect_padded_u8(gray, gw, gh, ux0, uy0, ux1, uy1, bg_u8, comp_crop);
    for (int i = 0; i < count; i++) {
        const kp_region_t *reg = &regions->regions[start_idx + i];
        int cw_b = reg->x1 - reg->x0, ch_b = reg->y1 - reg->y0;
        uint8_t *sub = (uint8_t *)malloc((size_t)cw_b * (size_t)ch_b);
        if (!sub) { free(comp_crop); free(comp_mask); return -1; }
        kp_rasterize_region_mask_u8(regions, reg, cw_b, ch_b, sub);
        int ox = reg->x0 - ux0, oy = reg->y0 - uy0;
        for (int r = 0; r < ch_b; r++) {
            uint8_t *dst_m = comp_mask + (size_t)(oy + r) * (size_t)uw + (size_t)ox;
            const uint8_t *src_m = sub + (size_t)r * (size_t)cw_b;
            for (int c = 0; c < cw_b; c++) if (src_m[c]) dst_m[c] = 1u;
        }
        free(sub);
    }

    double sc_fit = kp_min_d((double)scales[0], kp_min_d((double)avail_w / (double)uw, (double)avail_h / (double)uh));
    int nw = kp_clamp_i(kp_round_half_even_d((double)uw * sc_fit), 1, avail_w);
    int nh = kp_clamp_i(kp_round_half_even_d((double)uh * sc_fit), 1, avail_h);
    if (kp_maybe_descreen_u8(&comp_crop, uw, uh, nw, nh, descreen_halftones) != 0) {
        free(comp_crop); free(comp_mask);
        return -1;
    }
    for (size_t k = 0; k < usz; k++) if (!comp_mask[k]) comp_crop[k] = bg_u8;
    free(comp_mask);

    int x = il + kp_max_i(0, (avail_w - nw) / 2);
    int y = it + kp_max_i(0, (avail_h - nh) / 2);
    double sc_eff = (double)nw / (double)kp_max_i(1, uw);
    int crc = kp_resize_into_canvas(
        comp_crop, uw, uh, out_canvas, target_w, target_h,
        x, y, nw, nh, (sc_eff <= 1.0) ? 1 : 0,
        il, it, il + avail_w, it + avail_h
    );
    free(comp_crop);
    return crc;
}

/* Primitive 2: Unified Row-Major Grid compositor covering whole, solo, vstack, hstack,
 * grid_top2, and grid_bot2 with graceful gap tightening, uniform proportional fit scaling,
 * RTL/LTR per-row ordering, and safe bezel-inset clamping. */
static int kp_compose_rows_u8(
    kp_comp_item_t *items, int count, const int *row_counts, int n_rows, int rtl,
    int target_w, int target_h, int il, int it, int avail_w, int avail_h,
    int gap, uint8_t *out_canvas
) {
    int eff_gap = kp_clamp_i(gap, 0, KOMAPRESS_MAX_DIM);
    int row_off[64];
    int max_cols = 1, off = 0;
    for (int r = 0; r < n_rows; r++) {
        row_off[r] = off;
        off += row_counts[r];
        if (row_counts[r] > max_cols) max_cols = row_counts[r];
    }

    int64_t row_w[64], row_h[64];
    int64_t tot_h64 = 0, max_rw64 = 0, req_red = 0;
    for (int r = 0; r < n_rows; r++) {
        int rn = row_counts[r], ro = row_off[r];
        int64_t sw = (int64_t)eff_gap * (int64_t)(rn - 1), mh = 0;
        for (int c = 0; c < rn; c++) {
            sw += (int64_t)items[ro + c].nw;
            if ((int64_t)items[ro + c].nh > mh) mh = (int64_t)items[ro + c].nh;
        }
        row_w[r] = sw; row_h[r] = mh;
        if (sw > max_rw64) max_rw64 = sw;
        if (sw > (int64_t)avail_w && rn > 1) {
            int64_t hr = (sw - (int64_t)avail_w + (int64_t)(rn - 2)) / (int64_t)(rn - 1);
            if (hr > req_red) req_red = hr;
        }
        tot_h64 += mh;
    }
    tot_h64 += (int64_t)eff_gap * (int64_t)(n_rows - 1);
    if (tot_h64 > (int64_t)avail_h && n_rows > 1) {
        int64_t vr = (tot_h64 - (int64_t)avail_h + (int64_t)(n_rows - 2)) / (int64_t)(n_rows - 1);
        if (vr > req_red) req_red = vr;
    }
    if (req_red > 0) {
        eff_gap -= (int)kp_min_i64((int64_t)kp_max_i(0, eff_gap - 2), req_red);
        tot_h64 = (int64_t)eff_gap * (int64_t)(n_rows - 1);
        max_rw64 = 0;
        for (int r = 0; r < n_rows; r++) {
            int rn = row_counts[r], ro = row_off[r];
            int64_t sw = (int64_t)eff_gap * (int64_t)(rn - 1);
            for (int c = 0; c < rn; c++) sw += (int64_t)items[ro + c].nw;
            row_w[r] = sw;
            if (sw > max_rw64) max_rw64 = sw;
            tot_h64 += row_h[r];
        }
    }

    if (max_rw64 > (int64_t)avail_w || tot_h64 > (int64_t)avail_h) {
        /* Uniform floor scaling guarantees exact containment in both axes & preserves visual harmony */
        double ratio = 1.0;
        for (int r = 0; r < n_rows; r++) {
            int64_t rg = (int64_t)eff_gap * (int64_t)(row_counts[r] - 1);
            int64_t sum_w = row_w[r] - rg;
            if (sum_w > 0 && row_w[r] > (int64_t)avail_w) {
                double rr = (double)kp_max_i64(1LL, (int64_t)avail_w - rg) / (double)sum_w;
                if (rr < ratio) ratio = rr;
            }
        }
        int64_t sum_rh = tot_h64 - (int64_t)eff_gap * (int64_t)(n_rows - 1);
        if (sum_rh > 0 && tot_h64 > (int64_t)avail_h) {
            double rr = (double)kp_max_i64(1LL, (int64_t)avail_h - (int64_t)eff_gap * (int64_t)(n_rows - 1)) / (double)sum_rh;
            if (rr < ratio) ratio = rr;
        }
        for (int i = 0; i < count; i++) {
            items[i].nw = kp_max_i(1, kp_min_i(avail_w, (int)((double)items[i].nw * ratio)));
            items[i].nh = kp_max_i(1, kp_min_i(avail_h, (int)((double)items[i].nh * ratio)));
        }
        tot_h64 = (int64_t)eff_gap * (int64_t)(n_rows - 1);
        for (int r = 0; r < n_rows; r++) {
            int rn = row_counts[r], ro = row_off[r];
            int64_t sw = (int64_t)eff_gap * (int64_t)(rn - 1), mh = 0;
            for (int c = 0; c < rn; c++) {
                sw += (int64_t)items[ro + c].nw;
                if ((int64_t)items[ro + c].nh > mh) mh = (int64_t)items[ro + c].nh;
            }
            row_w[r] = sw; row_h[r] = mh;
            tot_h64 += mh;
        }
    }

    int y = it + (int)kp_max_i64(0LL, ((int64_t)avail_h - tot_h64) / 2LL);
    for (int r = 0; r < n_rows; r++) {
        int rn = row_counts[r], ro = row_off[r];
        int x = il + (int)kp_max_i64(0LL, ((int64_t)avail_w - row_w[r]) / 2LL);
        for (int c = 0; c < rn; c++) {
            int idx = (rtl && rn > 1) ? (ro + rn - 1 - c) : (ro + c);
            const kp_comp_item_t *it_p = &items[idx];
            double sc_eff = (max_cols == 1)
                ? ((double)it_p->nh / (double)kp_max_i(1, it_p->ch))
                : ((double)it_p->nw / (double)kp_max_i(1, it_p->cw));
            int py = y + (int)kp_max_i64(0LL, (row_h[r] - (int64_t)it_p->nh) / 2LL);
            if (kp_resize_into_canvas(
                    it_p->crop, it_p->cw, it_p->ch,
                    out_canvas, target_w, target_h,
                    x, py, it_p->nw, it_p->nh, (sc_eff <= 1.0) ? 1 : 0,
                    il, it, il + avail_w, it + avail_h) != 0) {
                return -1;
            }
            x += it_p->nw + eff_gap;
        }
        y += (int)row_h[r] + eff_gap;
    }
    return 0;
}

KP_API int kp_compose_screen_u8(
    const uint8_t *gray,
    int gw,
    int gh,
    const kp_region_list_t *regions,
    int start_idx,
    int count,
    const float *scales,
    int layout_id, /* KP_LAYOUT_* (0=whole..6=grid_bot2) */
    int rtl,
    int target_w,
    int target_h,
    int gap,
    int bg,
    int bottom_reserve,
    const int *insets4,
    int descreen_halftones,
    uint8_t *out_canvas
) {
    if (!gray || !out_canvas || !valid_dims(gw, gh) || !valid_dims(target_w, target_h)) return -1;
    if (count < 0 || count > 64) return -1;
    if (count > 0 && (!regions || !regions->regions || !scales || start_idx < 0
                      || regions->count < count || start_idx > regions->count - count)) {
        return -1;
    }

    uint8_t bg_u8 = (uint8_t)kp_clamp_i(bg, 0, 255);
    memset(out_canvas, bg_u8, (size_t)target_w * (size_t)target_h);
    if (count == 0) return 0;

    int it = insets4 ? kp_max_i(0, insets4[0]) : 0;
    int ir = insets4 ? kp_max_i(0, insets4[1]) : 0;
    int ib = insets4 ? kp_max_i(0, insets4[2]) : 0;
    int il = insets4 ? kp_max_i(0, insets4[3]) : 0;
    if ((int64_t)il + (int64_t)ir >= (int64_t)target_w) { il = 0; ir = 0; }
    if ((int64_t)it + (int64_t)ib >= (int64_t)target_h) { it = 0; ib = 0; }
    int avail_w = kp_max_i(1, target_w - il - ir);
    int vis_h = kp_max_i(1, target_h - it - ib);
    int res = kp_max_i(0, kp_min_i(bottom_reserve, vis_h / 4));
    int avail_h = kp_max_i(1, vis_h - res);

    if (layout_id == KP_LAYOUT_COMPOSITE && count >= 2) {
        return kp_compose_composite_u8(
            gray, gw, gh, regions, start_idx, count, scales,
            target_w, target_h, il, it, avail_w, avail_h,
            bg_u8, descreen_halftones, out_canvas
        );
    }

    kp_comp_item_t *items = (kp_comp_item_t *)calloc((size_t)count, sizeof(kp_comp_item_t));
    if (!items) return -1;

    int rc = 0;
    for (int i = 0; i < count; i++) {
        const kp_region_t *reg = &regions->regions[start_idx + i];
        int64_t cw64 = (int64_t)reg->x1 - (int64_t)reg->x0;
        int64_t ch64 = (int64_t)reg->y1 - (int64_t)reg->y0;
        if (cw64 <= 0 || ch64 <= 0 || cw64 > KOMAPRESS_MAX_DIM || ch64 > KOMAPRESS_MAX_DIM
            || !kp_is_finite_f(scales[i]) || scales[i] <= 0.0f) {
            rc = -1;
            break;
        }
        int cw_b = (int)cw64, ch_b = (int)ch64;
        size_t csz = (size_t)cw_b * (size_t)ch_b;
        uint8_t *crop = (uint8_t *)malloc(csz);
        if (!crop) { rc = -1; break; }
        kp_copy_rect_padded_u8(gray, gw, gh, reg->x0, reg->y0, reg->x1, reg->y1, bg_u8, crop);

        double sc_fit = kp_min_d((double)scales[i], kp_min_d((double)avail_w / (double)cw_b, (double)avail_h / (double)ch_b));
        int nw = kp_clamp_i(kp_round_half_even_d((double)cw_b * sc_fit), 1, avail_w);
        int nh = kp_clamp_i(kp_round_half_even_d((double)ch_b * sc_fit), 1, avail_h);
        if (kp_maybe_descreen_u8(&crop, cw_b, ch_b, nw, nh, descreen_halftones) != 0) {
            free(crop); rc = -1; break;
        }
        if ((reg->poly_count >= 3 && reg->poly_offset >= 0 && regions->poly_xy)
            || (reg->mask_offset >= 0 && regions->masks_u8)) {
            uint8_t *mk = (uint8_t *)malloc(csz);
            if (!mk) { free(crop); rc = -1; break; }
            kp_rasterize_region_mask_u8(regions, reg, cw_b, ch_b, mk);
            for (size_t k = 0; k < csz; k++) if (!mk[k]) crop[k] = bg_u8;
            free(mk);
        }
        items[i].crop = crop; items[i].cw = cw_b; items[i].ch = ch_b; items[i].nw = nw; items[i].nh = nh;
    }

    if (rc == 0) {
        int row_counts[64];
        int n_rows = kp_dp_layout_rows(layout_id, count, row_counts);
        if (n_rows <= 0) {
            for (int i = 0; i < count; i++) row_counts[i] = 1;
            n_rows = count;
        }
        rc = kp_compose_rows_u8(
            items, count, row_counts, n_rows, rtl,
            target_w, target_h, il, it, avail_w, avail_h, gap, out_canvas
        );
    }

    for (int i = 0; i < count; i++) free(items[i].crop);
    free(items);
    return rc;
}

/* =========================================================================
 * Bubble-Safe Landscape-Halves Slicer
 * ========================================================================= */

static void kp_find_best_horizontal_cut(
    const uint8_t *arr, int w, int h, double target_frac, double window,
    int *out_cut_y, int *out_clean
) {
    int tf_pm = kp_clamp_i(kp_round_half_even_d(target_frac * 1000.0), 0, 1000);
    int win_pm = kp_clamp_i(kp_round_half_even_d(window * 1000.0), 0, 500);
    int lo_pm = kp_max_i(0, tf_pm - win_pm);
    int hi_pm = kp_min_i(1000, tf_pm + win_pm);
    int y_lo = kp_max_i(1, (int)(((int64_t)h * (int64_t)lo_pm) / 1000LL));
    int y_hi = kp_min_i(h - 1, (int)(((int64_t)h * (int64_t)hi_pm) / 1000LL));
    if (y_hi <= y_lo) {
        *out_cut_y = (int)(((int64_t)h * (int64_t)tf_pm) / 1000LL);
        *out_clean = 0;
        return;
    }
    int n = kp_clamp_i(y_hi - y_lo, 1, h);
    double *uniform = (double *)malloc((size_t)n * sizeof(double));
    uint8_t *clean_m = (uint8_t *)malloc((size_t)n);
    if (!uniform || !clean_m) {
        free(uniform); free(clean_m);
        *out_cut_y = (int)((double)h * target_frac);
        *out_clean = 0;
        return;
    }
    kp_photometry_t ph;
    int have_ph = (kp_analyze_photometry_u8(arr, w, h, &ph) == 0 && ph.dyn_range >= 24);
    int sub_tol = have_ph ? kp_max_i(16, (ph.dyn_range * 10) / 100) : 18;
    int any_clean = 0;
    for (int i = 0; i < n; i++) {
        const uint8_t *row = arr + (size_t)(y_lo + i) * (size_t)w;
        int wc = 0, bc = 0, sc = 0;
        for (int x = 0; x < w; x++) {
            wc += (row[x] >= 238u);
            bc += (row[x] <= 22u);
            if (have_ph) sc += (kp_abs_i((int)row[x] - ph.outer_med) <= sub_tol);
        }
        double wr = (double)wc / (double)w;
        double br = (double)bc / (double)w;
        double sr = (double)sc / (double)w;
        double ur = kp_max_d(kp_max_d(wr, br), sr);
        uniform[i] = ur;
        clean_m[i] = (ur >= 0.96) ? 1u : 0u;
        if (clean_m[i]) any_clean = 1;
    }

    double target_idx = (double)h * target_frac - (double)y_lo;
    if (any_clean) {
        double best_score = -1e9;
        int best_y = -1;
        int i = 0;
        while (i < n) {
            if (!clean_m[i]) { i++; continue; }
            int j = i;
            while (j < n && clean_m[j]) j++;
            if (!kp_cut_slices_bubble_u8(arr, w, h, 0, y_lo + i, y_lo + j, 0, w)) {
                double center = (double)(i + j - 1) * 0.5;
                int run_w = j - i;
                double dist_pen = kp_abs_d(center - target_idx) / kp_max_d(1.0, (double)n);
                double u_sum = 0.0;
                for (int k = i; k < j; k++) u_sum += uniform[k];
                double u_mean = u_sum / (double)run_w;
                double score = (double)kp_min_i(run_w, 20) * 0.08 + u_mean - 0.35 * dist_pen;
                if (score > best_score) {
                    best_score = score;
                    best_y = y_lo + kp_round_half_even_d(center);
                }
            }
            i = j;
        }
        if (best_y >= 0) {
            free(uniform); free(clean_m);
            *out_cut_y = best_y;
            *out_clean = 1;
            return;
        }
    }

    double best_s = -1e30;
    int best_i = 0;
    for (int i = 0; i < n; i++) {
        double grad = 0.0;
        if (w >= 2) {
            const uint8_t *row = arr + (size_t)(y_lo + i) * (size_t)w;
            int64_t gsum = 0;
            for (int x = 1; x < w; x++) gsum += kp_abs_i((int)row[x] - (int)row[x - 1]);
            grad = ((double)gsum / (double)(w - 1)) / 255.0;
        }
        double dist_pen = kp_abs_d((double)i - target_idx) / kp_max_d(1.0, (double)n);
        double sc = uniform[i] - 0.6 * grad - 0.25 * dist_pen;
        if (sc > best_s) {
            /* Avoid bisecting speech bubbles on fallback when a nearby non-bubble row exists */
            int cy = y_lo + i;
            if (kp_cut_slices_bubble_u8(arr, w, h, 0, kp_max_i(0, cy - 2), kp_min_i(h, cy + 3), 0, w)) {
                sc -= 0.45;
            }
            if (sc > best_s) {
                best_s = sc;
                best_i = i;
            }
        }
    }
    free(uniform); free(clean_m);
    *out_cut_y = y_lo + best_i;
    *out_clean = 0;
}

static void kp_trim_slice_box(
    const uint8_t *gray, int w, int y0, int y1, int pad, int out4[4]
) {
    int sh = y1 - y0;
    out4[0] = 0; out4[1] = y0; out4[2] = w; out4[3] = y1;
    if (w < 16 || sh < 16) return;
    int tb[4] = {0, 0, 0, 0};
    int rc = trim_margins_box_u8(gray + (size_t)y0 * (size_t)w, w, sh, 1.5f, pad, tb);
    if (rc == 1) {
        out4[0] = tb[0];
        out4[1] = y0 + tb[1];
        out4[2] = tb[2];
        out4[3] = y0 + tb[3];
    }
}

KP_API int kp_smart_split_landscape_halves_u8(
    const uint8_t *gray,
    int w,
    int h,
    int pad,
    int *out_boxes4,
    int max_boxes
) {
    if (!gray || !valid_dims(w, h) || max_boxes < 0 || (max_boxes > 0 && !out_boxes4)) return -1;
    double aspect = (double)h / (double)w;
    if (aspect <= 1.05) {
        if (max_boxes >= 1) {
            out_boxes4[0] = 0; out_boxes4[1] = 0; out_boxes4[2] = w; out_boxes4[3] = h;
        }
        return 1;
    }

    if (aspect > 2.15) {
        int n_slices = kp_max_i(3, kp_min_i(24, kp_round_half_even_d(aspect / 0.85)));
        int cuts_y[24] = {0}, cuts_c[24] = {0};
        int n_cuts = n_slices - 1;
        for (int idx = 1; idx < n_slices; idx++) {
            double frac = (double)idx / (double)n_slices;
            double win = kp_min_d(0.10, 0.35 / (double)n_slices);
            kp_find_best_horizontal_cut(gray, w, h, frac, win, &cuts_y[idx - 1], &cuts_c[idx - 1]);
        }
        int out_n = 0;
        int y_prev = 0;
        for (int idx = 0; idx < n_cuts; idx++) {
            int cy = cuts_y[idx], is_clean = cuts_c[idx];
            int ov = is_clean ? 0 : kp_max_i(1, (int)((double)h * (0.08 / (double)n_slices)));
            int y_end = kp_min_i(h, cy + ov);
            if (y_end - y_prev > 20) {
                int tb[4];
                kp_trim_slice_box(gray, w, y_prev, y_end, pad, tb);
                if (out_n < max_boxes) memcpy(out_boxes4 + (size_t)out_n * 4u, tb, 4u * sizeof(int));
                out_n++;
            }
            y_prev = kp_max_i(0, cy - ov);
            if (idx == n_cuts - 1 && h - y_prev > 20) {
                int tb[4];
                kp_trim_slice_box(gray, w, y_prev, h, pad, tb);
                if (out_n < max_boxes) memcpy(out_boxes4 + (size_t)out_n * 4u, tb, 4u * sizeof(int));
                out_n++;
            }
        }
        if (out_n == 0) {
            if (max_boxes >= 1) {
                out_boxes4[0] = 0; out_boxes4[1] = 0; out_boxes4[2] = w; out_boxes4[3] = h;
            }
            return 1;
        }
        return out_n;
    }

    int cut_y = h / 2, is_clean = 0;
    kp_find_best_horizontal_cut(gray, w, h, 0.50, 0.16, &cut_y, &is_clean);
    int ov = is_clean ? 0 : (int)((double)h * 0.06);
    int top_b[4], bot_b[4];
    kp_trim_slice_box(gray, w, 0, kp_min_i(h, cut_y + ov), pad, top_b);
    kp_trim_slice_box(gray, w, kp_max_i(0, cut_y - ov), h, pad, bot_b);
    if (max_boxes >= 1) memcpy(out_boxes4, top_b, 4u * sizeof(int));
    if (max_boxes >= 2) memcpy(out_boxes4 + 4, bot_b, 4u * sizeof(int));
    return 2;
}

/* =========================================================================
 * Extracted Outer-Margin Footnote Card Compositor with Word-Boundary Reflow
 * ========================================================================= */

typedef struct {
    int line_idx;
    int x0;
    int x1;
} kp_note_word_t;

static int kp_note_pack_words_greedy(
    const kp_note_word_t *words,
    int n_words,
    int max_w,
    int word_gap,
    int *out_line_of_word
) {
    int line = 0;
    int cur_w = 0;
    for (int i = 0; i < n_words; i++) {
        int ww = words[i].x1 - words[i].x0;
        if (cur_w > 0 && cur_w + word_gap + ww > max_w) {
            line++;
            cur_w = ww;
        } else {
            cur_w = (cur_w == 0) ? ww : (cur_w + word_gap + ww);
        }
        if (out_line_of_word) out_line_of_word[i] = line;
    }
    return (n_words > 0) ? (line + 1) : 0;
}

KP_API int kp_compose_margin_note_screen_u8(
    const uint8_t *page_gray,
    int page_w,
    int page_h,
    int x0,
    int y0,
    int x1,
    int y1,
    int rot_dir,
    int target_w,
    int target_h,
    int bg,
    int bottom_reserve,
    const int *insets4,
    uint8_t *out_canvas
) {
    if (!page_gray || !out_canvas || !valid_dims(page_w, page_h) || !valid_dims(target_w, target_h)) {
        return -1;
    }
    int cx0 = kp_clamp_i(x0, 0, page_w);
    int cy0 = kp_clamp_i(y0, 0, page_h);
    int cx1 = kp_clamp_i(x1, cx0, page_w);
    int cy1 = kp_clamp_i(y1, cy0, page_h);
    int nw = cx1 - cx0, nh = cy1 - cy0;
    if (nw <= 0 || nh <= 0) return -1;

    int ins_t = 0, ins_r = 0, ins_b = 0, ins_l = 0;
    if (insets4) {
        ins_t = kp_clamp_i(insets4[0], 0, target_h);
        ins_r = kp_clamp_i(insets4[1], 0, target_w);
        ins_b = kp_clamp_i(insets4[2], 0, target_h);
        ins_l = kp_clamp_i(insets4[3], 0, target_w);
        if (ins_l + ins_r >= target_w) { ins_l = 0; ins_r = 0; }
        if (ins_t + ins_b >= target_h) { ins_t = 0; ins_b = 0; }
    }
    int vis_w = kp_max_i(1, target_w - ins_l - ins_r);
    int vis_h = kp_max_i(1, target_h - ins_t - ins_b);
    int b_res = kp_clamp_i(bottom_reserve, 0, vis_h - 1);
    int avail_h = kp_max_i(1, vis_h - b_res);
    uint8_t bg_u8 = (uint8_t)kp_clamp_i(bg, 0, 255);

    /* Crop strictly [cx0, cx1) x [cy0, cy1) into a bg-padded strip so adjacent panel borders never leak */
    int pad = 2;
    int sw = nw + 2 * pad, sh = nh + 2 * pad;
    uint8_t *crop = (uint8_t *)malloc((size_t)sw * (size_t)sh);
    uint8_t *rot_buf = (uint8_t *)malloc((size_t)sw * (size_t)sh);
    if (!crop || !rot_buf) {
        free(crop); free(rot_buf);
        return -1;
    }
    memset(crop, bg_u8, (size_t)sw * (size_t)sh);
    for (int y = 0; y < nh; y++) {
        memcpy(crop + (size_t)(y + pad) * (size_t)sw + (size_t)pad,
               page_gray + (size_t)(cy0 + y) * (size_t)page_w + (size_t)cx0,
               (size_t)nw);
    }
    int rdir = (rot_dir == 2) ? 2 : 1;
    if (rotate_u8_90(crop, sw, sh, rdir, rot_buf) != 0) {
        free(crop); free(rot_buf);
        return -1;
    }
    free(crop);
    int rw = sh, rh = sw;

    /* Adaptive polarity-aware ink threshold on rotated strip (supports both dark-on-light & white-on-black) */
    int32_t hist[256];
    memset(hist, 0, sizeof(hist));
    size_t rpx = (size_t)rw * (size_t)rh;
    for (size_t i = 0; i < rpx; i++) hist[rot_buf[i]]++;
    int p02 = (int)kp_round_half_even_d(kp_hist_percentile_d(hist, 256, (int64_t)rpx, 2.0));
    int p25 = (int)kp_round_half_even_d(kp_hist_percentile_d(hist, 256, (int64_t)rpx, 25.0));
    int p75 = (int)kp_round_half_even_d(kp_hist_percentile_d(hist, 256, (int64_t)rpx, 75.0));
    int p98 = (int)kp_round_half_even_d(kp_hist_percentile_d(hist, 256, (int64_t)rpx, 98.0));
    int border_med = kp_border_ring_median(rot_buf, rw, rh);
    int dark_text = 1;
    int thr = (p75 + p02) / 2;
    uint8_t paper_fill = (uint8_t)kp_clamp_i(p75, 0, 255);
    if (border_med < 128 && p98 >= p25 + 12) {
        dark_text = 0;
        thr = (p98 + p25) / 2;
        paper_fill = (uint8_t)kp_clamp_i(p25, 0, 255);
    } else if (p75 < p02 + 12 && p98 >= p25 + 12) {
        dark_text = 0;
        thr = (p98 + p25) / 2;
        paper_fill = (uint8_t)kp_clamp_i(p25, 0, 255);
    }

    /* Segment horizontal text lines via row ink projection */
    int *row_cnt = (int *)calloc((size_t)rh, sizeof(int));
    if (!row_cnt) { free(rot_buf); return -1; }
    int rpeak = 1;
    for (int y = 0; y < rh; y++) {
        const uint8_t *rr = rot_buf + (size_t)y * (size_t)rw;
        int c = 0;
        for (int x = 0; x < rw; x++) {
            int is_ink = dark_text ? ((int)rr[x] < thr) : ((int)rr[x] > thr);
            c += is_ink;
        }
        row_cnt[y] = c;
        if (c > rpeak) rpeak = c;
    }
    int rthr = kp_max_i(2, (rpeak * 10) / 100);
    int ly0_a[8], ly1_a[8];
    int n_lines = 0, in_l = 0, cur_y0 = 0;
    for (int y = 0; y < rh; y++) {
        if (row_cnt[y] >= rthr && !in_l) { in_l = 1; cur_y0 = y; }
        else if (row_cnt[y] < rthr && in_l) {
            if (y - cur_y0 >= 5 && n_lines < 8) {
                ly0_a[n_lines] = cur_y0; ly1_a[n_lines] = y; n_lines++;
            }
            in_l = 0;
        }
    }
    if (in_l && rh - cur_y0 >= 5 && n_lines < 8) {
        ly0_a[n_lines] = cur_y0; ly1_a[n_lines] = rh; n_lines++;
    }
    if (n_lines == 0) {
        ly0_a[0] = 0; ly1_a[0] = rh; n_lines = 1;
    }

    int line_h = ly1_a[0] - ly0_a[0];
    if (n_lines >= 2) {
        int lhs[8];
        for (int i = 0; i < n_lines; i++) lhs[i] = ly1_a[i] - ly0_a[i];
        for (int i = 1; i < n_lines; i++) {
            int k = lhs[i], j = i - 1;
            while (j >= 0 && lhs[j] > k) { lhs[j + 1] = lhs[j]; j--; }
            lhs[j + 1] = k;
        }
        line_h = lhs[n_lines / 2];
    }
    line_h = kp_max_i(6, line_h);

    /* Split adjacent lines strictly at their minimum-ink valley row (never steal neighbor descenders!) */
    for (int i = 0; i + 1 < n_lines; i++) {
        int va = kp_max_i(ly0_a[i] + 2, ly1_a[i] - 1);
        int vb = kp_min_i(ly1_a[i + 1] - 2, ly0_a[i + 1] + 1);
        if (va <= vb) {
            int best_y = (ly1_a[i] + ly0_a[i + 1]) / 2;
            int best_c = row_cnt[best_y];
            for (int y = va; y <= vb; y++) {
                if (row_cnt[y] < best_c) {
                    best_c = row_cnt[y];
                    best_y = y;
                }
            }
            ly1_a[i] = kp_min_i(ly1_a[i] + 1, best_y);
            ly0_a[i + 1] = kp_max_i(ly0_a[i + 1] - 1, best_y + 1);
        }
    }
    if (n_lines > 0) {
        /* Expand outer top/bottom line edges to full ink extent so sparse mixed-case
         * ascenders/descenders (e.g. g, j, p, q, y) are NEVER clipped! */
        int top_ink = ly0_a[0];
        for (int y = 0; y < ly0_a[0]; y++) {
            if (row_cnt[y] > 0) { top_ink = y; break; }
        }
        int bot_ink = ly1_a[n_lines - 1];
        for (int y = rh - 1; y >= ly1_a[n_lines - 1]; y--) {
            if (row_cnt[y] > 0) { bot_ink = y + 1; break; }
        }
        ly0_a[0] = kp_max_i(0, top_ink - 1);
        ly1_a[n_lines - 1] = kp_min_i(rh, bot_ink + 1);
    }
    free(row_cnt);

    int card_margin = kp_clamp_i(vis_w / 20, 10, 32);
    int card_pad = kp_clamp_i(vis_w / 24, 10, 28);
    int text_w = vis_w - 2 * card_margin - 2 * card_pad;
    int text_h = avail_h - 2 * card_margin - 2 * card_pad;
    if (text_w < 32) text_w = kp_min_i(vis_w, 32);
    if (text_h < 32) text_h = kp_min_i(avail_h, 32);
    text_w = kp_clamp_i(text_w, 1, vis_w);
    text_h = kp_clamp_i(text_h, 1, avail_h);

    const uint8_t *blk_src = rot_buf;
    int blk_w = rw, blk_h = rh;
    uint8_t *reflow_buf = NULL;

    double sc_raw = kp_min_d((double)text_w / (double)rw, (double)text_h / (double)rh);
    if (sc_raw * (double)line_h < 18.0 && rw > line_h * 10) {
        /* Word-boundary line reflow so long margin notes render at crisp, legible e-ink size */
        double target_cap = kp_clamp_d((double)vis_w * 0.044, 20.0, 27.0);
        int wrap_w = kp_clamp_i(
            kp_round_half_even_d((double)text_w * (double)line_h / target_cap),
            kp_max_i(64, line_h * 8),
            rw
        );
        int *col_c = (int *)malloc((size_t)rw * sizeof(int));
        kp_note_word_t *words = (kp_note_word_t *)malloc(512u * sizeof(kp_note_word_t));
        int n_words = 0;
        if (col_c && words) {
            for (int li = 0; li < n_lines; li++) {
                int y_a = ly0_a[li], y_b = ly1_a[li];
                int first_x = rw, last_x = -1;
                for (int x = 0; x < rw; x++) {
                    int c = 0;
                    for (int y = y_a; y < y_b; y++) {
                        uint8_t px = rot_buf[(size_t)y * (size_t)rw + (size_t)x];
                        if (dark_text ? ((int)px < thr) : ((int)px > thr)) c++;
                    }
                    col_c[x] = c;
                    if (c > 0) {
                        if (x < first_x) first_x = x;
                        last_x = x;
                    }
                }
                if (last_x < first_x) continue;

                /* Bimodal Otsu gap split separating inter-letter kerning from inter-word spaces
                 * (ignores outlier huge gaps > 2*line_h so punctuation/bullet offsets never skew Otsu). */
                int base_wgap = kp_max_i(3, kp_round_half_even_d(0.30 * (double)line_h));
                int max_wgap = kp_max_i(base_wgap, kp_round_half_even_d(0.75 * (double)line_h));
                int hist_cap = kp_clamp_i(line_h * 2, 16, 63);
                int gap_hist[64];
                memset(gap_hist, 0, sizeof(gap_hist));
                int total_gaps = 0, max_obs_gap = 0;
                {
                    int gx = first_x;
                    while (gx <= last_x) {
                        while (gx <= last_x && col_c[gx] > 0) gx++;
                        int gs = gx;
                        while (gx <= last_x && col_c[gx] == 0) gx++;
                        if (gx <= last_x) {
                            int gw = gx - gs;
                            if (gw >= 1 && gw <= hist_cap) {
                                gap_hist[gw]++;
                                total_gaps++;
                                if (gw > max_obs_gap) max_obs_gap = gw;
                            }
                        }
                    }
                }
                int min_wgap = base_wgap;
                if (total_gaps >= 6 && max_obs_gap >= base_wgap + 2) {
                    double best_var = -1.0;
                    int best_t = base_wgap;
                    double tot_sum = 0.0;
                    for (int b = 1; b <= max_obs_gap; b++) tot_sum += (double)b * (double)gap_hist[b];
                    int w0 = 0;
                    double s0 = 0.0;
                    for (int t = 1; t < max_obs_gap; t++) {
                        w0 += gap_hist[t];
                        s0 += (double)t * (double)gap_hist[t];
                        int w1 = total_gaps - w0;
                        if (w0 <= 0 || w1 <= 0) continue;
                        double m0 = s0 / (double)w0;
                        double m1 = (tot_sum - s0) / (double)w1;
                        double bv = (double)w0 * (double)w1 * (m1 - m0) * (m1 - m0);
                        if (bv > best_var) {
                            best_var = bv;
                            best_t = t + 1;
                        }
                    }
                    min_wgap = kp_clamp_i(best_t, base_wgap, max_wgap);
                }
                /* If line is wider than wrap_w and has < 2 clean gaps >= min_wgap, relax */
                if (last_x - first_x + 1 > wrap_w) {
                    int ngaps = 0, run0 = 0;
                    for (int x = first_x; x <= last_x; x++) {
                        if (col_c[x] == 0) run0++;
                        else { if (run0 >= min_wgap) ngaps++; run0 = 0; }
                    }
                    if (ngaps < 2 && min_wgap > 2) min_wgap = kp_max_i(2, base_wgap - 1);
                }

                int wx0 = first_x, x = first_x;
                while (x <= last_x && n_words < 500) {
                    while (x <= last_x && col_c[x] > 0) x++;
                    int gap_s = x;
                    while (x <= last_x && col_c[x] == 0) x++;
                    int gap_w = x - gap_s;
                    if (gap_w >= min_wgap || x > last_x) {
                        int wx1 = gap_s;
                        while (wx1 > wx0 && col_c[wx1 - 1] == 0) wx1--;
                        while (wx0 < wx1 && col_c[wx0] == 0) wx0++;
                        if (wx1 > wx0) {
                            /* If a single chunk still exceeds wrap_w, split at its widest internal gap */
                            int sub0 = wx0;
                            while (wx1 - sub0 > wrap_w && n_words < 500) {
                                int split_hi = kp_min_i(wx1 - 1, sub0 + wrap_w);
                                int split_lo = sub0 + kp_max_i(16, wrap_w / 3);
                                int best_x = split_hi, best_c = 1000000;
                                for (int sx = split_hi; sx >= split_lo; sx--) {
                                    if (col_c[sx] < best_c) {
                                        best_c = col_c[sx];
                                        best_x = sx;
                                        if (best_c == 0) break;
                                    }
                                }
                                int se = best_x;
                                while (se > sub0 && col_c[se - 1] == 0) se--;
                                if (se > sub0) {
                                    words[n_words].line_idx = li;
                                    words[n_words].x0 = sub0;
                                    words[n_words].x1 = se;
                                    n_words++;
                                }
                                sub0 = (best_c == 0) ? (best_x + 1) : ((best_x > sub0) ? best_x : (sub0 + 1));
                                while (sub0 < wx1 && col_c[sub0] == 0) sub0++;
                            }
                            if (wx1 > sub0 && n_words < 500) {
                                words[n_words].line_idx = li;
                                words[n_words].x0 = sub0;
                                words[n_words].x1 = wx1;
                                n_words++;
                            }
                        }
                        wx0 = x;
                    }
                }
            }

            if (n_words >= 2) {
                int word_gap = kp_max_i(5, kp_round_half_even_d(0.45 * (double)line_h));
                int line_gap = kp_max_i(6, kp_round_half_even_d(0.50 * (double)line_h));
                int max_ww = 1, tot_ww = 0;
                for (int i = 0; i < n_words; i++) {
                    int ww = words[i].x1 - words[i].x0;
                    if (ww > max_ww) max_ww = ww;
                    tot_ww += ww;
                }
                int eff_wrap = kp_max_i(wrap_w, max_ww);
                int *wline = (int *)malloc((size_t)n_words * sizeof(int));
                if (wline) {
                    int n_out_l = kp_note_pack_words_greedy(words, n_words, eff_wrap, word_gap, wline);
                    if (n_out_l >= 2) {
                        int total_span = tot_ww + kp_max_i(0, n_words - n_out_l) * word_gap;
                        int bal_w = kp_clamp_i(total_span / n_out_l + line_h * 2, max_ww, eff_wrap);
                        int n_bal = kp_note_pack_words_greedy(words, n_words, bal_w, word_gap, NULL);
                        if (n_bal <= n_out_l) {
                            n_out_l = kp_note_pack_words_greedy(words, n_words, bal_w, word_gap, wline);
                        }
                    }

                    int max_line_h = line_h;
                    for (int li = 0; li < n_lines; li++) {
                        int lh = ly1_a[li] - ly0_a[li];
                        if (lh > max_line_h) max_line_h = lh;
                    }
                    int rf_w = 1;
                    for (int ol = 0; ol < n_out_l; ol++) {
                        int lw_sum = 0;
                        for (int i = 0; i < n_words; i++) {
                            if (wline[i] != ol) continue;
                            int ww = words[i].x1 - words[i].x0;
                            lw_sum = (lw_sum == 0) ? ww : (lw_sum + word_gap + ww);
                        }
                        if (lw_sum > rf_w) rf_w = lw_sum;
                    }
                    int rf_h = n_out_l * max_line_h + kp_max_i(0, n_out_l - 1) * line_gap;
                    size_t rf_px = 0;
                    if (rf_w > 0 && rf_h > 0 && kp_mul_size((size_t)rf_w, (size_t)rf_h, &rf_px)
                        && rf_px <= (32u * 1024u * 1024u)) {
                        reflow_buf = (uint8_t *)malloc(rf_px);
                        if (reflow_buf) {
                            memset(reflow_buf, paper_fill, rf_px);
                            for (int ol = 0; ol < n_out_l; ol++) {
                                int dst_y = ol * (max_line_h + line_gap);
                                int dst_x = 0;
                                for (int i = 0; i < n_words; i++) {
                                    if (wline[i] != ol) continue;
                                    int li = words[i].line_idx;
                                    int wy0 = ly0_a[li], wy1 = ly1_a[li];
                                    int wh = wy1 - wy0;
                                    int ww = words[i].x1 - words[i].x0;
                                    int y_off = dst_y + (max_line_h - wh) / 2;
                                    for (int r = 0; r < wh; r++) {
                                        memcpy(reflow_buf + (size_t)(y_off + r) * (size_t)rf_w + (size_t)dst_x,
                                               rot_buf + (size_t)(wy0 + r) * (size_t)rw + (size_t)words[i].x0,
                                               (size_t)ww);
                                    }
                                    dst_x += ww + word_gap;
                                }
                            }
                            blk_src = reflow_buf;
                            blk_w = rf_w;
                            blk_h = rf_h;
                        }
                    }
                    free(wline);
                }
            }
        }
        free(col_c);
        free(words);
    }

    /* Scale text block cleanly into viewport (cap upscale at 2.0x; bicubic on upscale to avoid Lanczos ringing) */
    double sc = kp_min_d((double)text_w / (double)blk_w, (double)text_h / (double)blk_h);
    if (sc > 2.0) sc = 2.0;
    int dw = kp_clamp_i(kp_round_half_even_d((double)blk_w * sc), 1, kp_min_i(text_w, vis_w));
    int dh = kp_clamp_i(kp_round_half_even_d((double)blk_h * sc), 1, kp_min_i(text_h, avail_h));

    uint8_t *scaled = (uint8_t *)malloc((size_t)dw * (size_t)dh);
    if (!scaled) {
        free(reflow_buf);
        free(rot_buf);
        return -1;
    }
    int use_lanczos = (sc <= 1.0) ? 1 : 0;
    int rrc = resize_u8_separable(blk_src, blk_w, blk_w, blk_h, scaled, dw, dw, dh, use_lanczos);
    free(reflow_buf);
    free(rot_buf);
    if (rrc != 0) {
        free(scaled);
        return -1;
    }

    memset(out_canvas, bg_u8, (size_t)target_w * (size_t)target_h);
    int ox = kp_clamp_i(ins_l + (vis_w - dw) / 2, ins_l, target_w - dw);
    int oy = kp_clamp_i(ins_t + (avail_h - dh) / 2, ins_t, target_h - dh);
    for (int y = 0; y < dh; y++) {
        memcpy(out_canvas + (size_t)(oy + y) * (size_t)target_w + (size_t)ox,
               scaled + (size_t)y * (size_t)dw,
               (size_t)dw);
    }
    free(scaled);

    /* Subtle 1px hairline footnote card border around padded text block */
    int fx0 = kp_max_i(ins_l + 4, ox - card_pad);
    int fy0 = kp_max_i(ins_t + 4, oy - card_pad);
    int fx1 = kp_min_i(target_w - ins_r - 5, ox + dw + card_pad - 1);
    int fy1 = kp_min_i(ins_t + avail_h - 5, oy + dh + card_pad - 1);
    if (fx1 - fx0 >= 8 && fy1 - fy0 >= 8) {
        uint8_t bv = (bg_u8 >= 128u) ? 72u : 184u;
        for (int x = fx0; x <= fx1; x++) {
            out_canvas[(size_t)fy0 * (size_t)target_w + (size_t)x] = bv;
            out_canvas[(size_t)fy1 * (size_t)target_w + (size_t)x] = bv;
        }
        for (int y = fy0; y <= fy1; y++) {
            out_canvas[(size_t)y * (size_t)target_w + (size_t)fx0] = bv;
            out_canvas[(size_t)y * (size_t)target_w + (size_t)fx1] = bv;
        }
    }
    return 0;
}
