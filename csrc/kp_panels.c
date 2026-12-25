#include "kp_internal.h"

/* =========================================================================
 * L4 Unified Manga & Comic Panel Detection, 8-CC Pinwheel Splitter,
 * Sparse-Radon Diagonal Polygon Masking & Wide-Panoramic Sub-Splitter.
 * ========================================================================= */

typedef struct {
    kp_box_t *data;
    int len;
    int cap;
} kp_boxvec_t;

static void kp_boxvec_free(kp_boxvec_t *v) {
    free(v->data);
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static int kp_boxvec_push(kp_boxvec_t *v, kp_box_t b) {
    if (v->len >= v->cap) {
        int ncap = (v->cap > 0) ? (v->cap * 2) : 16;
        if (ncap < v->len + 1) ncap = v->len + 1;
        kp_box_t *p = (kp_box_t *)realloc(v->data, (size_t)ncap * sizeof(kp_box_t));
        if (!p) return 0;
        v->data = p;
        v->cap = ncap;
    }
    v->data[v->len++] = b;
    return 1;
}

static int kp_boxvec_extend(kp_boxvec_t *dst, const kp_boxvec_t *src) {
    for (int i = 0; i < src->len; i++) {
        if (!kp_boxvec_push(dst, src->data[i])) return 0;
    }
    return 1;
}

static inline kp_box_t kp_mkbox(int x0, int y0, int x1, int y1) {
    kp_box_t b;
    b.x0 = (int32_t)x0; b.y0 = (int32_t)y0;
    b.x1 = (int32_t)x1; b.y1 = (int32_t)y1;
    return b;
}

static int kp_order_boxvec(kp_boxvec_t *v, int rtl, int tol) {
    int n = v->len;
    if (n <= 1) return 1;
    int *flat = (int *)malloc((size_t)n * 4u * sizeof(int));
    int *ord = (int *)malloc((size_t)n * sizeof(int));
    kp_box_t *tmp = (kp_box_t *)malloc((size_t)n * sizeof(kp_box_t));
    if (!flat || !ord || !tmp) {
        free(flat); free(ord); free(tmp);
        return 0;
    }
    for (int i = 0; i < n; i++) {
        flat[i * 4 + 0] = v->data[i].x0;
        flat[i * 4 + 1] = v->data[i].y0;
        flat[i * 4 + 2] = v->data[i].x1;
        flat[i * 4 + 3] = v->data[i].y1;
    }
    int rc = order_panel_boxes_c(flat, n, rtl, tol, ord);
    if (rc == 0) {
        for (int i = 0; i < n; i++) tmp[i] = v->data[ord[i]];
        memcpy(v->data, tmp, (size_t)n * sizeof(kp_box_t));
    }
    free(flat); free(ord); free(tmp);
    return rc == 0;
}

/* =========================================================================
 * 1D Dust Sliver Peeling, Box Trimming & Webtoon Slicer
 * ========================================================================= */

KP_API int kp_peel_dust_sliver_1d(
    const int *counts,
    int n,
    int total_ink,
    int *out_lo,
    int *out_hi
) {
    if (!out_lo || !out_hi) return -1;
    if (!counts || n < 48 || total_ink < 1600) {
        *out_lo = 0;
        *out_hi = (n > 0) ? n : 0;
        return 0;
    }
    const int max_slv = 6;
    int min_moat = kp_max_i(10, kp_round_half_even_d(0.03 * (double)n));
    int lo = 0, hi = n;

    /* Left/Top peel (up to 2 nested <=4px dust specks; side cap <= total_ink/400) */
    int64_t peeled_lo = 0;
    for (int pass = 0; pass < 2; pass++) {
        int step_lo = lo;
        int s_lim = kp_min_i(max_slv + 1, hi - lo - min_moat);
        for (int s = 1; s < s_lim; s++) {
            if (counts[lo + s] > 1) continue;
            int64_t slv_ink = 0;
            int slv_max = 0;
            for (int k = 0; k < s; k++) {
                int c = kp_max_i(0, counts[lo + k]);
                slv_ink += (int64_t)c;
                if (c > slv_max) slv_max = c;
            }
            if (slv_ink > 4 || slv_max > 4) break;
            int m = lo + s;
            int64_t moat_ink = 0;
            while (m < hi && counts[m] <= 1) {
                moat_ink += (int64_t)kp_max_i(0, counts[m]);
                m++;
            }
            int moat_len = m - (lo + s);
            if (moat_len >= min_moat && m < hi && moat_ink <= (int64_t)kp_max_i(2, moat_len / 20)) {
                if (400LL * (peeled_lo + slv_ink + moat_ink) <= (int64_t)total_ink) {
                    step_lo = m;
                    peeled_lo += slv_ink + moat_ink;
                }
                break;
            }
        }
        if (step_lo == lo) break;
        lo = step_lo;
    }

    /* Right/Bottom peel (exact D1 mirror dual) */
    int64_t peeled_hi = 0;
    for (int pass = 0; pass < 2; pass++) {
        int step_hi = hi;
        int s_lim = kp_min_i(max_slv + 1, hi - lo - min_moat);
        for (int s = 1; s < s_lim; s++) {
            if (counts[hi - 1 - s] > 1) continue;
            int64_t slv_ink = 0;
            int slv_max = 0;
            for (int k = 0; k < s; k++) {
                int c = kp_max_i(0, counts[hi - s + k]);
                slv_ink += (int64_t)c;
                if (c > slv_max) slv_max = c;
            }
            if (slv_ink > 4 || slv_max > 4) break;
            int m = hi - 1 - s;
            int64_t moat_ink = 0;
            while (m >= lo && counts[m] <= 1) {
                moat_ink += (int64_t)kp_max_i(0, counts[m]);
                m--;
            }
            int moat_len = (hi - s) - (m + 1);
            if (moat_len >= min_moat && m >= lo && moat_ink <= (int64_t)kp_max_i(2, moat_len / 20)) {
                if (400LL * (peeled_hi + slv_ink + moat_ink) <= (int64_t)total_ink) {
                    step_hi = m + 1;
                    peeled_hi += slv_ink + moat_ink;
                }
                break;
            }
        }
        if (step_hi == hi) break;
        hi = step_hi;
    }

    *out_lo = lo;
    *out_hi = hi;
    return 0;
}

static int kp_trim_box_u8(const uint8_t *content_u8, int img_w, int img_h, kp_box_t box, kp_box_t *out_box) {
    int x0 = box.x0, y0 = box.y0, x1 = box.x1, y1 = box.y1;
    if (x1 <= x0 || y1 <= y0) return 0;
    int bw_in = x1 - x0, bh_in = y1 - y0;
    int *rs = (int *)malloc((size_t)bh_in * sizeof(int));
    int *cs = (int *)malloc((size_t)bw_in * sizeof(int));
    if (!rs || !cs) { free(rs); free(cs); return -1; }
    int t4[4] = {0, 0, 0, 0};
    int rc = box_project_u8(content_u8, NULL, img_w, img_h, x0, y0, x1, y1, rs, cs, NULL, NULL, t4);
    if (rc <= 0) { free(rs); free(cs); return (rc < 0) ? -1 : 0; }

    int tx0 = t4[0], ty0 = t4[1], tx1 = t4[2], ty1 = t4[3];
    int bw = tx1 - tx0, bh = ty1 - ty0;
    if (bw < 48 || bh < 48) {
        free(rs); free(cs);
        *out_box = kp_mkbox(tx0, ty0, tx1, ty1);
        return 1;
    }
    int tot = 0;
    for (int r = ty0 - y0; r < ty1 - y0; r++) tot += rs[r];
    int ly0 = 0, ly1 = bh, lx0 = 0, lx1 = bw;
    kp_peel_dust_sliver_1d(rs + (ty0 - y0), bh, tot, &ly0, &ly1);
    kp_peel_dust_sliver_1d(cs + (tx0 - x0), bw, tot, &lx0, &lx1);
    free(rs); free(cs);

    if (lx0 == 0 && lx1 == bw && ly0 == 0 && ly1 == bh) {
        *out_box = kp_mkbox(tx0, ty0, tx1, ty1);
        return 1;
    }
    int nx0 = tx0 + lx0, ny0 = ty0 + ly0, nx1 = tx0 + lx1, ny1 = ty0 + ly1;
    if (nx1 <= nx0 || ny1 <= ny0) {
        *out_box = kp_mkbox(tx0, ty0, tx1, ty1);
        return 1;
    }
    int nbw = nx1 - nx0, nbh = ny1 - ny0;
    int *rs2 = (int *)malloc((size_t)nbh * sizeof(int));
    int *cs2 = (int *)malloc((size_t)nbw * sizeof(int));
    if (!rs2 || !cs2) { free(rs2); free(cs2); return -1; }
    int t2[4] = {0, 0, 0, 0};
    int rc2 = box_project_u8(content_u8, NULL, img_w, img_h, nx0, ny0, nx1, ny1, rs2, cs2, NULL, NULL, t2);
    free(rs2); free(cs2);
    if (rc2 > 0) {
        *out_box = kp_mkbox(t2[0], t2[1], t2[2], t2[3]);
    } else {
        *out_box = kp_mkbox(nx0, ny0, nx1, ny1);
    }
    return 1;
}

static int kp_suri_vertical_strips_vec(
    const uint8_t *g, int w, int h, int tw, int th, int bg_val, kp_boxvec_t *out
) {
    int64_t band64 = ((int64_t)th * (int64_t)w) / (int64_t)kp_max_i(1, tw);
    int band = (band64 >= (int64_t)h) ? h : kp_max_i(1, (int)band64);
    if (band >= h) return kp_boxvec_push(out, kp_mkbox(0, 0, w, h)) ? 0 : -1;
    if (!g) {
        int n = (h + band - 1) / band;
        if (n <= 1) return kp_boxvec_push(out, kp_mkbox(0, 0, w, h)) ? 0 : -1;
        for (int i = 0; i < n; i++) {
            int sy = (int)(((int64_t)i * (int64_t)(h - band)) / (int64_t)(n - 1));
            int ey = kp_min_i(h, sy + band);
            if (!kp_boxvec_push(out, kp_mkbox(0, sy, w, ey))) return -1;
        }
        return 0;
    }

    size_t npix = (size_t)w * (size_t)h;
    uint8_t *faint_u8 = (uint8_t *)malloc(npix);
    uint8_t *fg_u8 = (uint8_t *)malloc(npix);
    double *row_fg = (double *)malloc((size_t)h * sizeof(double));
    uint8_t *low_mask = (uint8_t *)malloc((size_t)h);
    int *runs = (int *)malloc((size_t)(h / 2 + 4) * 2u * sizeof(int));
    if (!faint_u8 || !fg_u8 || !row_fg || !low_mask || !runs) {
        free(faint_u8); free(fg_u8); free(row_fg); free(low_mask); free(runs);
        return -1;
    }

    if (bg_val == 255) {
        for (size_t i = 0; i < npix; i++) {
            faint_u8[i] = (g[i] < 242u) ? 1u : 0u;
            fg_u8[i] = (g[i] < KP_WHITE_CONTENT_THR) ? 1u : 0u;
        }
    } else {
        int32_t bhist[256];
        int64_t btot = kp_border_ring_hist(g, w, h, 0, 2, bhist);
        int b_med_d = kp_round_half_even_d(kp_hist_percentile_d(bhist, 256, btot, 50.0));
        uint8_t dark_faint_thr = (uint8_t)kp_min_i(64, kp_max_i(18, b_med_d + 14));
        for (size_t i = 0; i < npix; i++) {
            faint_u8[i] = (g[i] > dark_faint_thr) ? 1u : 0u;
            fg_u8[i] = (g[i] > 32u) ? 1u : 0u;
        }
    }
    strip_scanner_edge_lines_u8(faint_u8, w, h, 0);
    strip_scanner_edge_lines_u8(fg_u8, w, h, 0);

    for (int r = 0; r < h; r++) {
        const uint8_t *row = fg_u8 + (size_t)r * (size_t)w;
        int sum = 0;
        for (int c = 0; c < w; c++) sum += (row[c] != 0);
        row_fg[r] = (double)sum / (double)w;
    }

    int min_tail = kp_max_i(32, (int)(0.18 * (double)band));
    kp_boxvec_t strips = {NULL, 0, 0};
    int y = 0, used_gutter = 0;
    while (y < h) {
        if (h - y <= band) {
            if (strips.len > 0 && (h - y) < min_tail
                && (h - strips.data[strips.len - 1].y0) <= (int)(1.18 * (double)band)) {
                strips.data[strips.len - 1].y1 = h;
            } else {
                int sy = used_gutter ? y : kp_max_i(0, h - band);
                if (!kp_boxvec_push(&strips, kp_mkbox(0, sy, w, h))) {
                    kp_boxvec_free(&strips);
                    free(faint_u8); free(fg_u8); free(row_fg); free(low_mask); free(runs);
                    return -1;
                }
            }
            break;
        }
        int lo = y + kp_max_i(1, (int)(0.58 * (double)band));
        int hi = kp_min_i(kp_max_i(lo, h - min_tail), y + band);
        int nr = 0;
        if (hi > lo) {
            int span = hi - lo;
            for (int i = 0; i < span; i++) low_mask[i] = (row_fg[lo + i] <= 0.008) ? 1u : 0u;
            nr = kp_find_runs_u8(low_mask, span, 2, runs, h / 2 + 4);
            if (nr > h / 2 + 4) nr = h / 2 + 4;
        }
        if (nr > 0) {
            int cut = lo + (runs[(nr - 1) * 2] + runs[(nr - 1) * 2 + 1]) / 2;
            if (!kp_boxvec_push(&strips, kp_mkbox(0, y, w, cut))) {
                kp_boxvec_free(&strips);
                free(faint_u8); free(fg_u8); free(row_fg); free(low_mask); free(runs);
                return -1;
            }
            y = cut;
            used_gutter = 1;
        } else {
            int ov = kp_max_i(8, (int)(0.05 * (double)band));
            if (!kp_boxvec_push(&strips, kp_mkbox(0, y, w, kp_min_i(h, y + band)))) {
                kp_boxvec_free(&strips);
                free(faint_u8); free(fg_u8); free(row_fg); free(low_mask); free(runs);
                return -1;
            }
            y = kp_max_i(y + 1, y + band - ov);
            used_gutter = 0;
        }
    }
    free(fg_u8); free(row_fg); free(low_mask); free(runs);

    kp_boxvec_t kept = {NULL, 0, 0};
    for (int i = 0; i < strips.len; i++) {
        int sy0 = strips.data[i].y0, sy1 = strips.data[i].y1;
        int64_t fsum = 0;
        for (int r = sy0; r < sy1; r++) {
            const uint8_t *row = faint_u8 + (size_t)r * (size_t)w;
            for (int c = 0; c < w; c++) fsum += (row[c] != 0);
        }
        int64_t min_f = (int64_t)kp_max_i(16, (int)(0.0005 * (double)w * (double)(sy1 - sy0)));
        if (fsum >= min_f) {
            if (!kp_boxvec_push(&kept, strips.data[i])) {
                kp_boxvec_free(&strips); kp_boxvec_free(&kept); free(faint_u8);
                return -1;
            }
        }
    }
    kp_boxvec_t *use_v = (kept.len > 0) ? &kept : &strips;
    if (use_v->len == 0) {
        if (!kp_boxvec_push(&kept, kp_mkbox(0, 0, w, h))) {
            kp_boxvec_free(&strips); kp_boxvec_free(&kept); free(faint_u8);
            return -1;
        }
        use_v = &kept;
    }

    const int pad_s = 4;
    kp_box_t page_tb;
    int gx0 = 0, gx1 = w;
    if (kp_trim_box_u8(faint_u8, w, h, kp_mkbox(0, 0, w, h), &page_tb) > 0) {
        if ((page_tb.x1 - page_tb.x0) >= kp_max_i(32, (int)(0.35 * (double)w))) {
            gx0 = kp_max_i(0, page_tb.x0 - pad_s);
            gx1 = kp_min_i(w, page_tb.x1 + pad_s);
        }
    }

    for (int i = 0; i < use_v->len; i++) {
        kp_box_t s = use_v->data[i];
        kp_box_t tb;
        int tr = kp_trim_box_u8(faint_u8, w, h, kp_mkbox(gx0, s.y0, gx1, s.y1), &tb);
        if (tr < 0) {
            kp_boxvec_free(&strips); kp_boxvec_free(&kept); free(faint_u8);
            return -1;
        }
        kp_box_t fin = (tr > 0)
            ? kp_mkbox(gx0, kp_max_i(s.y0, tb.y0 - pad_s), gx1, kp_min_i(s.y1, tb.y1 + pad_s))
            : kp_mkbox(gx0, s.y0, gx1, s.y1);
        if (!kp_boxvec_push(out, fin)) {
            kp_boxvec_free(&strips); kp_boxvec_free(&kept); free(faint_u8);
            return -1;
        }
    }

    kp_boxvec_free(&strips);
    kp_boxvec_free(&kept);
    free(faint_u8);
    return 0;
}

KP_API int kp_suri_vertical_strips_u8(
    const uint8_t *g,
    int w,
    int h,
    int tw,
    int th,
    int bg_val,
    int *out_boxes4,
    int max_boxes
) {
    if (!valid_dims(w, h) || tw <= 0 || th <= 0 || tw > KOMAPRESS_MAX_DIM || th > KOMAPRESS_MAX_DIM
        || max_boxes < 0 || (max_boxes > 0 && !out_boxes4)) return -1;
    kp_boxvec_t v = {NULL, 0, 0};
    if (kp_suri_vertical_strips_vec(g, w, h, tw, th, bg_val, &v) != 0) {
        kp_boxvec_free(&v);
        return -1;
    }
    int n = v.len;
    int copy_n = kp_min_i(n, max_boxes);
    for (int i = 0; i < copy_n; i++) {
        out_boxes4[i * 4 + 0] = v.data[i].x0;
        out_boxes4[i * 4 + 1] = v.data[i].y0;
        out_boxes4[i * 4 + 2] = v.data[i].x1;
        out_boxes4[i * 4 + 3] = v.data[i].y1;
    }
    kp_boxvec_free(&v);
    return n;
}

/* =========================================================================
 * XY-Cut Core: Border Verification, Cut Bounds, Brightness & Conservation
 * ========================================================================= */

typedef struct {
    int rtl;
    double noise;
    int gh;
    int gv;
    int min_piece;
    int stop_w;
    int stop_h;
    int max_depth;
    int border_mode; /* 0=none, 1=either, 2=both */
    double min_frac;
    int veto_bubbles;
    int veto_wide_bridge;
    int dark_is_subset;
    double min_child_bright;
    int gutter_luma; /* -1 = none */
} kp_xycut_spec_t;

static int kp_has_border_line_near(
    const int *counts,
    int n_c,
    int length_other,
    int pos,
    int band,
    double min_frac,
    const uint8_t *dark_strip /* shape: n_c x length_other, or NULL */
) {
    int lo = kp_max_i(0, pos - band);
    int hi = kp_min_i(n_c, pos + band + 1);
    if (hi <= lo) return 0;
    double thr = min_frac * (double)length_other;
    int max_c = -1;
    for (int r = lo; r < hi; r++) {
        if (counts[r] > max_c) max_c = counts[r];
    }
    if ((double)max_c < thr) return 0;
    if (!dark_strip) return 1;
    int step = kp_max_i(2, band / 4);
    for (int r = lo; r < hi; r++) {
        if ((double)counts[r] < thr) continue;
        double c_r = (double)counts[r];
        double c_lo = (r >= step) ? (double)counts[r - step] : 0.0;
        double c_hi = (r + step < n_c) ? (double)counts[r + step] : 0.0;
        if (kp_min_d(c_lo, c_hi) > 0.75 * c_r) continue;
        if (kp_line_is_continuous_border_u8(dark_strip + (size_t)r * (size_t)length_other, length_other, min_frac)) {
            return 1;
        }
    }
    return 0;
}

static int kp_children_pass_brightness(
    const uint8_t *g, int img_w,
    int x0, int y0, int x1, int y1,
    const int *bounds2, int n_bounds, int axis, double min_bright
) {
    if (min_bright <= 0.0) return 1;
    for (int i = 0; i < n_bounds; i++) {
        int a = bounds2[i * 2], b = bounds2[i * 2 + 1];
        if (b <= a) continue;
        int r0 = (axis == 0) ? (y0 + a) : y0;
        int r1 = (axis == 0) ? (y0 + b) : y1;
        int c0 = (axis == 0) ? x0 : (x0 + a);
        int c1 = (axis == 0) ? x1 : (x0 + b);
        if (kp_patch_frac_gt(g, img_w, r0, r1, c0, c1, 35u) < min_bright) return 0;
    }
    return 1;
}

static int kp_violates_ink_conservation(
    const uint8_t *g, int img_w,
    const uint8_t *content_u8, int c_stride, int sw, int sh,
    const kp_box_t *boxes, int n_boxes,
    int bg_val, int page_area, double max_frac, int min_total,
    int ox, int oy, int crisp_thr
) {
    size_t np = (size_t)sw * (size_t)sh;
    uint8_t *uncov = (uint8_t *)malloc(np);
    if (!uncov) return 1;
    int64_t tot_ink = 0;
    for (int r = 0; r < sh; r++) {
        const uint8_t *crow = content_u8 + (size_t)r * (size_t)c_stride;
        uint8_t *urow = uncov + (size_t)r * (size_t)sw;
        for (int c = 0; c < sw; c++) {
            uint8_t v = (crow[c] != 0) ? 1u : 0u;
            urow[c] = v;
            tot_ink += v;
        }
    }
    if (tot_ink < (int64_t)min_total) {
        free(uncov);
        return 0;
    }
    for (int i = 0; i < n_boxes; i++) {
        int r0 = kp_max_i(0, boxes[i].y0 - oy), r1 = kp_min_i(sh, boxes[i].y1 - oy);
        int c0 = kp_max_i(0, boxes[i].x0 - ox), c1 = kp_min_i(sw, boxes[i].x1 - ox);
        for (int r = r0; r < r1; r++) {
            if (c1 > c0) memset(uncov + (size_t)r * (size_t)sw + (size_t)c0, 0, (size_t)(c1 - c0));
        }
    }
    int64_t dropped = 0;
    for (size_t i = 0; i < np; i++) dropped += uncov[i];
    if ((double)dropped / (double)tot_ink > max_frac) {
        free(uncov);
        return 1;
    }
    int64_t crisp_cap = (int64_t)kp_max_i(200, (int)(0.0012 * (double)page_area));
    if (dropped > crisp_cap) {
        int64_t crisp_dropped = 0;
        for (int r = 0; r < sh; r++) {
            const uint8_t *urow = uncov + (size_t)r * (size_t)sw;
            const uint8_t *grow = g + (size_t)(oy + r) * (size_t)img_w + (size_t)ox;
            for (int c = 0; c < sw; c++) {
                if (!urow[c]) continue;
                if (bg_val == 255) crisp_dropped += (grow[c] < (uint8_t)crisp_thr);
                else crisp_dropped += (grow[c] > 115u);
            }
        }
        if (crisp_dropped > crisp_cap) {
            free(uncov);
            return 1;
        }
    }
    free(uncov);
    return 0;
}

static int kp_bounds_from_cuts(
    const uint8_t *g, int img_w, int img_h,
    int box_x0, int box_y0, int box_x1, int box_y1,
    const int *cuts2, int n_cuts, int length, int min_piece,
    const int *ink_profile, const int *counts, int other_len,
    const kp_xycut_spec_t *spec,
    const uint8_t *dark_strip, /* shape: length x other_len, or NULL */
    int axis,
    const uint8_t *gray_sub,   /* shape: length x other_len when axis==0, else NULL */
    int border_band,
    int8_t *border_cache,
    int **out_bounds2,
    int *out_n
) {
    *out_bounds2 = NULL;
    *out_n = 0;
    if (n_cuts <= 0) return 0;

    int *cand = (int *)malloc((size_t)n_cuts * 2u * sizeof(int));
    int *sel = (int *)malloc((size_t)n_cuts * 2u * sizeof(int));
    if (!cand || !sel) { free(cand); free(sel); return -1; }

    int n_cand = 0;
    for (int i = 0; i < n_cuts; i++) {
        int s = cuts2[i * 2], e = cuts2[i * 2 + 1];
        if (s < min_piece || length - e < min_piece) continue;
        if (spec->border_mode != 0 && counts) {
            int left_b = kp_has_border_line_near(counts, length, other_len, kp_max_i(0, s - 1), border_band, spec->min_frac, dark_strip);
            int right_b = kp_has_border_line_near(counts, length, other_len, kp_min_i(length - 1, e), border_band, spec->min_frac, dark_strip);
            if ((spec->border_mode == 1 && !(left_b || right_b)) || (spec->border_mode == 2 && !(left_b && right_b))) {
                continue;
            }
        }
        if (spec->veto_bubbles) {
            int vs = (axis == 0) ? (box_y0 + s) : (box_x0 + s);
            int ve = (axis == 0) ? (box_y0 + e) : (box_x0 + e);
            int a0 = (axis == 0) ? box_x0 : box_y0;
            int a1 = (axis == 0) ? box_x1 : box_y1;
            if (cut_slices_speech_bubble_u8(g, img_w, img_h, axis, vs, ve, a0, a1, spec->veto_wide_bridge, 1, spec->gutter_luma)) {
                continue;
            }
        }
        cand[n_cand * 2] = s;
        cand[n_cand * 2 + 1] = e;
        n_cand++;
    }
    if (n_cand == 0) { free(cand); free(sel); return 0; }

    int n_sel = n_cand;
    if (axis != 0) {
        n_sel = kp_select_symmetric_cuts(cand, n_cand, length, min_piece, sel, n_cand);
        if (n_sel < 0) n_sel = 0;
    } else {
        memcpy(sel, cand, (size_t)n_cand * 2u * sizeof(int));
    }
    free(cand);

    int *bounds = (int *)malloc((size_t)(n_sel + 2) * 2u * sizeof(int));
    if (!bounds) { free(sel); return -1; }
    int nb = 0, prev = 0;

    for (int i = 0; i < n_sel; i++) {
        int s = sel[i * 2], e = sel[i * 2 + 1];
        if (s - prev < min_piece || length - e < min_piece) continue;
        if (axis == 0 && gray_sub && dark_strip && counts && spec->border_mode != 0) {
            int ab4[4] = {0, 0, 0, 0};
            int ab = maybe_absorb_gutter_footnote_u8(
                gray_sub, dark_strip, counts, other_len, length, s, e, min_piece,
                box_y0, img_h, border_cache, ab4
            );
            if (ab == 1) {
                int vetoed = 0;
                if (spec->veto_bubbles) {
                    vetoed = cut_slices_speech_bubble_u8(
                        g, img_w, img_h, 0, box_y0 + ab4[2], box_y0 + ab4[3],
                        box_x0, box_x1, spec->veto_wide_bridge, 1, spec->gutter_luma
                    );
                }
                if (!vetoed) {
                    bounds[nb * 2] = prev;
                    bounds[nb * 2 + 1] = ab4[0];
                    nb++;
                    prev = ab4[1];
                    continue;
                }
            }
        }
        int64_t seg_sum = 0;
        int seg_max = 0;
        if (ink_profile && e > s) {
            for (int k = s; k < e; k++) {
                seg_sum += ink_profile[k];
                if (ink_profile[k] > seg_max) seg_max = ink_profile[k];
            }
        }
        if (ink_profile && e > s && seg_sum > 0) {
            int mid = choose_noisy_gutter_seam_u8(
                dark_strip, dark_strip ? length : 0, dark_strip ? other_len : 0,
                ink_profile, s, e, length, axis, spec->rtl
            );
            if (spec->veto_bubbles && other_len > 0 && seg_max > (int)(0.026 * (double)other_len)) {
                int q_len = e - s;
                uint8_t *qm = (uint8_t *)malloc((size_t)q_len);
                int *qr = (int *)malloc((size_t)(q_len / 2 + 4) * 2u * sizeof(int));
                int veto_q = 0;
                if (qm && qr) {
                    double qthr = 0.026 * (double)other_len;
                    for (int k = 0; k < q_len; k++) qm[k] = ((double)ink_profile[s + k] <= qthr) ? 1u : 0u;
                    int nqr = kp_find_runs_u8(qm, q_len, 2, qr, q_len / 2 + 4);
                    if (nqr > q_len / 2 + 4) nqr = q_len / 2 + 4;
                    int a0 = (axis == 0) ? box_x0 : box_y0;
                    int a1 = (axis == 0) ? box_x1 : box_y1;
                    int base = (axis == 0) ? box_y0 : box_x0;
                    for (int q = 0; q < nqr && !veto_q; q++) {
                        if (cut_slices_speech_bubble_u8(
                                g, img_w, img_h, axis, base + s + qr[q * 2], base + s + qr[q * 2 + 1],
                                a0, a1, spec->veto_wide_bridge, 1, spec->gutter_luma)) {
                            veto_q = 1;
                        }
                    }
                    if (!veto_q) {
                        int half = kp_max_i(3, kp_min_i(6, (e - s) / 4));
                        int ms = kp_max_i(0, mid - half), me = kp_min_i(length, mid + half);
                        if (cut_slices_speech_bubble_u8(
                                g, img_w, img_h, axis, base + ms, base + me,
                                a0, a1, spec->veto_wide_bridge, 1, spec->gutter_luma)) {
                            veto_q = 1;
                        }
                    }
                }
                free(qm); free(qr);
                if (veto_q) continue;
            }
            bounds[nb * 2] = prev;
            bounds[nb * 2 + 1] = mid;
            nb++;
            prev = mid;
        } else {
            bounds[nb * 2] = prev;
            bounds[nb * 2 + 1] = s;
            nb++;
            prev = e;
        }
    }
    bounds[nb * 2] = prev;
    bounds[nb * 2 + 1] = length;
    nb++;
    free(sel);

    if (nb <= 1) {
        free(bounds);
        return 0;
    }
    *out_bounds2 = bounds;
    *out_n = nb;
    return 1;
}

static int kp_bottom_crossing_is_compact_logo(
    const uint8_t *g, int img_w,
    int x0, int x1, int y1, int w, int h,
    const int *dcs, int border_band,
    int vs_c, int ve_c, int check_y1_c, int is_left_c
) {
    int bh_bot = y1 - check_y1_c;
    int bw_bot = ve_c - vs_c;
    if (bh_bot <= 0 || bw_bot <= 0) return 1;

    int first_y = -1, last_y = -1;
    for (int r = 0; r < bh_bot; r++) {
        const uint8_t *row = g + (size_t)(check_y1_c + r) * (size_t)img_w + (size_t)(x0 + vs_c);
        for (int c = 0; c < bw_bot; c++) {
            if (row[c] < KP_DARK_BORDER_THR) {
                if (first_y < 0) first_y = r;
                last_y = r;
                break;
            }
        }
    }
    if (first_y < 0) return 1;

    int b_span = last_y - first_y + 1;
    int by0_a = check_y1_c + first_y;
    int by1_a = check_y1_c + last_y + 1;

    int mid_l = x0 + (vs_c + ve_c) / 2;
    int mid_r = x0 + (vs_c + ve_c + 1) / 2;
    int flank_w = kp_max_i(16, (int)(0.025 * (double)w));
    int fl_l0 = kp_max_i(x0, mid_l - flank_w), fl_l1 = mid_l;
    int fl_r0 = mid_r, fl_r1 = kp_min_i(x1, mid_r + flank_w);

    if (fl_l1 > fl_l0 && fl_r1 > fl_r0) {
        double wl = kp_patch_frac_ge(g, img_w, by0_a, by1_a, fl_l0, fl_l1, 225u);
        double wr = kp_patch_frac_ge(g, img_w, by0_a, by1_a, fl_r0, fl_r1, 225u);
        if (wl >= 0.35 && wr >= 0.35) {
            double il = kp_patch_frac_lt(g, img_w, by0_a, by1_a, fl_l0, fl_l1, 145u);
            double ir = kp_patch_frac_lt(g, img_w, by0_a, by1_a, fl_r0, fl_r1, 145u);
            double tl = 0.0, tr = 0.0;
            int bh_a = by1_a - by0_a;
            if (fl_l1 - fl_l0 >= 2) {
                int64_t cnt = 0;
                for (int r = by0_a; r < by1_a; r++) {
                    const uint8_t *row = g + (size_t)r * (size_t)img_w;
                    int prev = (row[fl_l0] < 145u);
                    for (int c = fl_l0 + 1; c < fl_l1; c++) {
                        int cur = (row[c] < 145u);
                        if (cur != prev) cnt++;
                        prev = cur;
                    }
                }
                tl = (double)cnt / (double)((int64_t)bh_a * (int64_t)(fl_l1 - fl_l0 - 1));
            }
            if (fl_r1 - fl_r0 >= 2) {
                int64_t cnt = 0;
                for (int r = by0_a; r < by1_a; r++) {
                    const uint8_t *row = g + (size_t)r * (size_t)img_w;
                    int prev = (row[fl_r0] < 145u);
                    for (int c = fl_r0 + 1; c < fl_r1; c++) {
                        int cur = (row[c] < 145u);
                        if (cur != prev) cnt++;
                        prev = cur;
                    }
                }
                tr = (double)cnt / (double)((int64_t)bh_a * (int64_t)(fl_r1 - fl_r0 - 1));
            }
            if ((il >= 0.04 && ir >= 0.04 && tl >= 0.025 && tr >= 0.025)
                || (il >= 0.05 && tl >= 0.03 && wr >= 0.70)
                || (ir >= 0.05 && tr >= 0.03 && wl >= 0.70)) {
                return 0;
            }
        }
        double dl = kp_patch_frac_le(g, img_w, by0_a, by1_a, fl_l0, fl_l1, 55u);
        double dr = kp_patch_frac_le(g, img_w, by0_a, by1_a, fl_r0, fl_r1, 55u);
        double bl = kp_patch_frac_gt(g, img_w, by0_a, by1_a, fl_l0, fl_l1, 195u);
        double br = kp_patch_frac_gt(g, img_w, by0_a, by1_a, fl_r0, fl_r1, 195u);
        double btl = 0.0, btr = 0.0;
        int bh_a = by1_a - by0_a;
        if (fl_l1 - fl_l0 >= 2) {
            int64_t cnt = 0;
            for (int r = by0_a; r < by1_a; r++) {
                const uint8_t *row = g + (size_t)r * (size_t)img_w;
                int prev = (row[fl_l0] > 195u);
                for (int c = fl_l0 + 1; c < fl_l1; c++) {
                    int cur = (row[c] > 195u);
                    if (cur != prev) cnt++;
                    prev = cur;
                }
            }
            btl = (double)cnt / (double)((int64_t)bh_a * (int64_t)(fl_l1 - fl_l0 - 1));
        }
        if (fl_r1 - fl_r0 >= 2) {
            int64_t cnt = 0;
            for (int r = by0_a; r < by1_a; r++) {
                const uint8_t *row = g + (size_t)r * (size_t)img_w;
                int prev = (row[fl_r0] > 195u);
                for (int c = fl_r0 + 1; c < fl_r1; c++) {
                    int cur = (row[c] > 195u);
                    if (cur != prev) cnt++;
                    prev = cur;
                }
            }
            btr = (double)cnt / (double)((int64_t)bh_a * (int64_t)(fl_r1 - fl_r0 - 1));
        }
        if (dl >= 0.35 && dr >= 0.35 && ((bl >= 0.04 && btl >= 0.025) || (br >= 0.04 && btr >= 0.025))) {
            return 0;
        }
        if (b_span >= 24 && ((dl >= 0.35 && bl >= 0.04 && btl >= 0.025) || (dr >= 0.35 && br >= 0.04 && btr >= 0.025))) {
            int db_x0 = kp_max_i(x0, x0 + vs_c - 2 * flank_w);
            int db_x1 = kp_min_i(x1, x0 + ve_c + 2 * flank_w);
            int db_w = db_x1 - db_x0;
            if (db_w >= 24) {
                uint8_t *dcols = (uint8_t *)malloc((size_t)db_w);
                int *druns = (int *)malloc((size_t)(db_w / 2 + 4) * 2u * sizeof(int));
                if (dcols && druns) {
                    for (int c = 0; c < db_w; c++) {
                        int dcnt = 0;
                        for (int r = by0_a; r < by1_a; r++) dcnt += (g[(size_t)r * (size_t)img_w + (size_t)(db_x0 + c)] <= 55u);
                        dcols[c] = ((double)dcnt / (double)bh_a >= 0.40) ? 1u : 0u;
                    }
                    int ndr = kp_find_runs_u8(dcols, db_w, 24, druns, db_w / 2 + 4);
                    if (ndr > db_w / 2 + 4) ndr = db_w / 2 + 4;
                    int wall_edge = is_left_c ? (x0 + ve_c) : (x0 + vs_c);
                    int bridge = 0;
                    for (int i = 0; i < ndr; i++) {
                        int gx_a = db_x0 + druns[i * 2];
                        int gx_b = db_x0 + druns[i * 2 + 1];
                        if (gx_a < wall_edge && wall_edge < gx_b) { bridge = 1; break; }
                    }
                    free(dcols); free(druns);
                    if (bridge) return 0;
                } else {
                    free(dcols); free(druns);
                }
            }
        }
    }

    int wb_c0 = is_left_c ? (x0 + ve_c) : kp_max_i(x0, x0 + vs_c - border_band);
    int wb_c1 = is_left_c ? kp_min_i(x1, x0 + ve_c + border_band) : (x0 + vs_c);
    if (wb_c1 > wb_c0 && b_span >= 24) {
        int bw_band = wb_c1 - wb_c0;
        int dmax = -1;
        for (int c = 0; c < bw_band; c++) {
            int v = dcs[wb_c0 - x0 + c];
            if (v > dmax) dmax = v;
        }
        int any_peak = 0;
        double min_wfrac = 2.0;
        for (int c = 0; c < bw_band; c++) {
            if (dcs[wb_c0 - x0 + c] >= dmax - 2) {
                any_peak = 1;
                int wcnt = 0;
                for (int r = by0_a; r < by1_a; r++) wcnt += (g[(size_t)r * (size_t)img_w + (size_t)(wb_c0 + c)] >= 225u);
                double wf = (double)wcnt / (double)(by1_a - by0_a);
                if (wf < min_wfrac) min_wfrac = wf;
            }
        }
        if (any_peak && min_wfrac >= 0.65) return 0;
        if (b_span >= kp_max_i(36, (int)(0.045 * (double)h))) {
            if (kp_patch_frac_ge(g, img_w, by0_a, by1_a, wb_c0, wb_c1, 225u) >= 0.70) return 0;
        }
    }
    return 1;
}

static int kp_xycut_mask(
    const uint8_t *g,
    const uint8_t *content_u8,
    const uint8_t *dark_u8,
    int img_w,
    int img_h,
    kp_box_t box,
    const kp_xycut_spec_t *spec,
    int depth,
    kp_boxvec_t *out
) {
    int bx0 = box.x0, by0 = box.y0, bx1 = box.x1, by1 = box.y1;
    if (bx1 <= bx0 || by1 <= by0) return 0;

    int need_dark = (spec->border_mode != 0);
    int raw_w = bx1 - bx0, raw_h = by1 - by0;
    int *rs_raw = (int *)malloc((size_t)raw_h * sizeof(int));
    int *cs_raw = (int *)malloc((size_t)raw_w * sizeof(int));
    int *drs_raw = need_dark ? (int *)malloc((size_t)raw_h * sizeof(int)) : NULL;
    int *dcs_raw = need_dark ? (int *)malloc((size_t)raw_w * sizeof(int)) : NULL;
    if (!rs_raw || !cs_raw || (need_dark && (!drs_raw || !dcs_raw))) {
        free(rs_raw); free(cs_raw); free(drs_raw); free(dcs_raw);
        return -1;
    }

    int t4[4] = {0, 0, 0, 0};
    int rc = box_project_u8(
        content_u8, need_dark ? dark_u8 : NULL, img_w, img_h,
        bx0, by0, bx1, by1, rs_raw, cs_raw, drs_raw, dcs_raw, t4
    );
    if (rc <= 0) {
        free(rs_raw); free(cs_raw); free(drs_raw); free(dcs_raw);
        return (rc < 0) ? -1 : 0;
    }
    int x0 = t4[0], y0 = t4[1], x1 = t4[2], y1 = t4[3];
    int w = x1 - x0, h = y1 - y0;

    /* Peel isolated <=6px scanner dust slivers (<=4px total) behind wide empty moats */
    if (w >= 48 && h >= 48) {
        int tot_t = 0;
        for (int r = y0 - by0; r < y1 - by0; r++) tot_t += rs_raw[r];
        int ly0 = 0, ly1 = h, lx0 = 0, lx1 = w;
        kp_peel_dust_sliver_1d(rs_raw + (y0 - by0), h, tot_t, &ly0, &ly1);
        kp_peel_dust_sliver_1d(cs_raw + (x0 - bx0), w, tot_t, &lx0, &lx1);
        if (lx0 > 0 || lx1 < w || ly0 > 0 || ly1 < h) {
            int nbx0 = x0 + lx0, nby0 = y0 + ly0, nbx1 = x0 + lx1, nby1 = y0 + ly1;
            int nbw = nbx1 - nbx0, nbh = nby1 - nby0;
            int *rs2 = (int *)malloc((size_t)nbh * sizeof(int));
            int *cs2 = (int *)malloc((size_t)nbw * sizeof(int));
            int *drs2 = need_dark ? (int *)malloc((size_t)nbh * sizeof(int)) : NULL;
            int *dcs2 = need_dark ? (int *)malloc((size_t)nbw * sizeof(int)) : NULL;
            if (!rs2 || !cs2 || (need_dark && (!drs2 || !dcs2))) {
                free(rs2); free(cs2); free(drs2); free(dcs2);
                free(rs_raw); free(cs_raw); free(drs_raw); free(dcs_raw);
                return -1;
            }
            int t2[4] = {0, 0, 0, 0};
            int rc2 = box_project_u8(
                content_u8, need_dark ? dark_u8 : NULL, img_w, img_h,
                nbx0, nby0, nbx1, nby1, rs2, cs2, drs2, dcs2, t2
            );
            free(rs_raw); free(cs_raw); free(drs_raw); free(dcs_raw);
            rs_raw = rs2; cs_raw = cs2; drs_raw = drs2; dcs_raw = dcs2;
            bx0 = nbx0; by0 = nby0; bx1 = nbx1; by1 = nby1;
            if (rc2 > 0) {
                x0 = t2[0]; y0 = t2[1]; x1 = t2[2]; y1 = t2[3];
                w = x1 - x0; h = y1 - y0;
            }
        }
    }

    if (depth >= spec->max_depth || (spec->stop_w > 0 && spec->stop_h > 0 && w <= spec->stop_w && h <= spec->stop_h)) {
        free(rs_raw); free(cs_raw); free(drs_raw); free(dcs_raw);
        return kp_boxvec_push(out, kp_mkbox(x0, y0, x1, y1)) ? 0 : -1;
    }

    const int *rs = NULL, *cs = NULL, *drs = NULL, *dcs = NULL;
    int *rs_own = NULL, *cs_own = NULL, *drs_own = NULL, *dcs_own = NULL;
    if (x0 == bx0 && y0 == by0 && x1 == bx1 && y1 == by1) {
        rs = rs_raw; cs = cs_raw; drs = drs_raw; dcs = dcs_raw;
    } else if (!need_dark || spec->dark_is_subset) {
        rs = rs_raw + (y0 - by0);
        cs = cs_raw + (x0 - bx0);
        drs = drs_raw ? (drs_raw + (y0 - by0)) : NULL;
        dcs = dcs_raw ? (dcs_raw + (x0 - bx0)) : NULL;
    } else {
        rs_own = (int *)malloc((size_t)h * sizeof(int));
        cs_own = (int *)malloc((size_t)w * sizeof(int));
        drs_own = (int *)malloc((size_t)h * sizeof(int));
        dcs_own = (int *)malloc((size_t)w * sizeof(int));
        if (!rs_own || !cs_own || !drs_own || !dcs_own) {
            free(rs_own); free(cs_own); free(drs_own); free(dcs_own);
            free(rs_raw); free(cs_raw); free(drs_raw); free(dcs_raw);
            return -1;
        }
        int dummy[4];
        box_project_u8(content_u8, dark_u8, img_w, img_h, x0, y0, x1, y1, rs_own, cs_own, drs_own, dcs_own, dummy);
        rs = rs_own; cs = cs_own; drs = drs_own; dcs = dcs_own;
    }

    uint8_t *dark_sub = NULL;
    uint8_t *gray_sub = NULL;
    uint8_t *dark_sub_t = NULL;
    int8_t *fn_border_cache = NULL;
    if (need_dark) {
        dark_sub = (uint8_t *)malloc((size_t)h * (size_t)w);
        gray_sub = (uint8_t *)malloc((size_t)h * (size_t)w);
        fn_border_cache = (int8_t *)malloc((size_t)h);
        if (!dark_sub || !gray_sub || !fn_border_cache) {
            free(dark_sub); free(gray_sub); free(fn_border_cache);
            free(rs_own); free(cs_own); free(drs_own); free(dcs_own);
            free(rs_raw); free(cs_raw); free(drs_raw); free(dcs_raw);
            return -1;
        }
        for (int r = 0; r < h; r++) {
            memcpy(dark_sub + (size_t)r * (size_t)w, dark_u8 + (size_t)(y0 + r) * (size_t)img_w + (size_t)x0, (size_t)w);
            memcpy(gray_sub + (size_t)r * (size_t)w, g + (size_t)(y0 + r) * (size_t)img_w + (size_t)x0, (size_t)w);
        }
        memset(fn_border_cache, -1, (size_t)h);
    }

    int border_band = kp_max_i(6, kp_round_half_even_d(0.0143 * kp_sqrt_d((double)img_h * (double)img_w)));

    /* Helper macro to free all locals before returning or recursing */
    #define KP_XYCUT_CLEANUP() do { \
        free(dark_sub); free(gray_sub); free(dark_sub_t); free(fn_border_cache); \
        free(rs_own); free(cs_own); free(drs_own); free(dcs_own); \
        free(rs_raw); free(cs_raw); free(drs_raw); free(dcs_raw); \
    } while (0)

    /* Step 0: V-08 / Formal 1B — symmetrically peel full-height vertical side-margin blurb columns */
    if (depth <= 1 && need_dark && dcs && h >= (int)(0.55 * (double)img_h) && w >= (int)(0.55 * (double)img_w)) {
        dark_sub_t = (uint8_t *)malloc((size_t)w * (size_t)h);
        uint8_t *vmask = (uint8_t *)malloc((size_t)w);
        int *vruns = (int *)malloc((size_t)(w / 2 + 4) * 2u * sizeof(int));
        uint8_t *row_has = (uint8_t *)malloc((size_t)h);
        int *rruns = (int *)malloc((size_t)(h / 2 + 4) * 2u * sizeof(int));
        if (!dark_sub_t || !vmask || !vruns || !row_has || !rruns) {
            free(vmask); free(vruns); free(row_has); free(rruns);
            KP_XYCUT_CLEANUP();
            return -1;
        }
        for (int r = 0; r < h; r++) {
            const uint8_t *srow = dark_sub + (size_t)r * (size_t)w;
            for (int c = 0; c < w; c++) dark_sub_t[(size_t)c * (size_t)h + (size_t)r] = srow[c];
        }
        int max_col_gap = kp_max_i(32, (int)(0.08 * (double)h));
        int peeled = 0;
        int parts_v[3][2];
        int n_parts_v = 0;

        for (int noisy_pass = 0; noisy_pass <= 1 && !peeled; noisy_pass++) {
            int thr_cs = noisy_pass ? (int)(0.08 * (double)h) : 0;
            for (int c = 0; c < w; c++) vmask[c] = (cs[c] <= thr_cs) ? 1u : 0u;
            int nvr = kp_find_runs_u8(vmask, w, kp_max_i(4, spec->gv), vruns, w / 2 + 4);
            if (nvr > w / 2 + 4) nvr = w / 2 + 4;

            int max_side_w = (int)((noisy_pass ? 0.10 : 0.12) * (double)w);
            int min_wall = (int)((noisy_pass ? 0.72 : 0.55) * (double)h);
            double min_dens = noisy_pass ? 0.08 : 0.035;

            int has_l = 0, bl_vs = 0, bl_ve = 0, bl_cut = 0;
            int has_r = 0, br_vs = 0, br_ve = 0, br_cut = 0;

            for (int vi = 0; vi < nvr; vi++) {
                int vs = vruns[vi * 2], ve = vruns[vi * 2 + 1];
                int side_l = 0, side_r = 0;
                if (vs >= 6 && vs <= max_side_w) {
                    int peak_l = 0;
                    int l1 = kp_min_i(w, ve + border_band + 1);
                    for (int c = ve; c < l1; c++) if (dcs[c] > peak_l) peak_l = dcs[c];
                    if ((!noisy_pass && kp_has_border_line_near(dcs, w, h, kp_min_i(w - 1, ve), border_band, 0.45, dark_sub_t))
                        || (peak_l >= min_wall && kp_has_border_line_near(dcs, w, h, kp_min_i(w - 1, ve), border_band, 0.22, dark_sub_t))) {
                        side_l = 1;
                    }
                }
                if ((w - ve) >= 6 && (w - ve) <= max_side_w) {
                    int peak_r = 0;
                    int r0 = kp_max_i(0, vs - border_band - 1);
                    for (int c = r0; c < vs; c++) if (dcs[c] > peak_r) peak_r = dcs[c];
                    if ((!noisy_pass && kp_has_border_line_near(dcs, w, h, kp_max_i(0, vs - 1), border_band, 0.45, dark_sub_t))
                        || (peak_r >= min_wall && kp_has_border_line_near(dcs, w, h, kp_max_i(0, vs - 1), border_band, 0.22, dark_sub_t))) {
                        side_r = 1;
                    }
                }
                for (int s_idx = 0; s_idx < 2; s_idx++) {
                    int is_left = (s_idx == 0);
                    if (is_left ? !side_l : !side_r) continue;
                    int c0 = is_left ? x0 : (x0 + ve);
                    int c1 = is_left ? (x0 + vs) : x1;
                    int first_r = -1, last_r = -1;
                    int64_t crisp_sum = 0;
                    for (int r = 0; r < h; r++) {
                        const uint8_t *grow = g + (size_t)(y0 + r) * (size_t)img_w;
                        int hit = 0;
                        for (int c = c0; c < c1; c++) {
                            if (grow[c] < 140u) { crisp_sum++; hit = 1; }
                        }
                        row_has[r] = (uint8_t)hit;
                        if (hit) {
                            if (first_r < 0) first_r = r;
                            last_r = r;
                        }
                    }
                    if (first_r < 0) continue;
                    int y_span = last_r - first_r + 1;
                    int col_area = kp_max_i(1, y_span * kp_max_i(1, c1 - c0));
                    int n_runs_c = kp_find_runs_u8(row_has, h, 3, rruns, h / 2 + 4);
                    if (!(y_span >= (int)(0.55 * (double)h)
                          && crisp_sum >= (int64_t)kp_max_i(120, (int)(min_dens * (double)col_area))
                          && n_runs_c >= 6)) {
                        continue;
                    }
                    /* Reject multi-scene narrow outer columns separated by >= 8% h blank gap */
                    int has_igap = 0;
                    int zrun = 0;
                    for (int r = first_r; r <= last_r; r++) {
                        if (!row_has[r]) {
                            zrun++;
                            if (zrun >= max_col_gap) { has_igap = 1; break; }
                        } else {
                            zrun = 0;
                        }
                    }
                    if (has_igap) continue;

                    if (spec->veto_bubbles) {
                        int full_veto = cut_slices_speech_bubble_u8(g, img_w, img_h, 1, x0 + vs, x0 + ve, y0, y1, 0, 1, spec->gutter_luma);
                        if (full_veto) {
                            if (!noisy_pass) continue;
                            int wall_peak = 0;
                            if (is_left) {
                                int l1 = kp_min_i(w, ve + border_band + 1);
                                for (int c = ve; c < l1; c++) if (dcs[c] > wall_peak) wall_peak = dcs[c];
                            } else {
                                int r0 = kp_max_i(0, vs - border_band - 1);
                                for (int c = r0; c < vs; c++) if (dcs[c] > wall_peak) wall_peak = dcs[c];
                            }
                            int min_g_cs = h;
                            for (int c = vs; c < ve; c++) if (cs[c] < min_g_cs) min_g_cs = cs[c];
                            int check_y1 = y1 - (int)(0.12 * (double)h);
                            int allow_logo = (
                                wall_peak >= (int)(0.75 * (double)h)
                                && min_g_cs <= (int)(0.045 * (double)h)
                                && y_span >= (int)(0.65 * (double)h)
                                && n_runs_c >= 10
                                && check_y1 > y0 + 24
                                && !cut_slices_speech_bubble_u8(g, img_w, img_h, 1, x0 + vs, x0 + ve, y0, check_y1, 0, 1, spec->gutter_luma)
                                && kp_bottom_crossing_is_compact_logo(g, img_w, x0, x1, y1, w, h, dcs, border_band, vs, ve, check_y1, is_left)
                            );
                            if (!allow_logo) continue;
                        }
                    }

                    int cut_coord = noisy_pass
                        ? choose_noisy_gutter_seam_u8(dark_sub_t, w, h, cs, vs, ve, w, 1, spec->rtl)
                        : (is_left ? vs : ve);
                    if (is_left) {
                        if (!has_l || vs > bl_vs) { has_l = 1; bl_vs = vs; bl_ve = ve; bl_cut = cut_coord; }
                    } else {
                        if (!has_r || ve < br_ve) { has_r = 1; br_vs = vs; br_ve = ve; br_cut = cut_coord; }
                    }
                }
            }

            if (has_l || has_r) {
                n_parts_v = 0;
                if (has_l && has_r) {
                    int l_end = noisy_pass ? bl_cut : bl_vs;
                    int mid_s = noisy_pass ? bl_cut : bl_ve;
                    int mid_e = noisy_pass ? br_cut : br_vs;
                    int r_beg = noisy_pass ? br_cut : br_ve;
                    if (mid_e - mid_s >= spec->min_piece) {
                        parts_v[0][0] = 0; parts_v[0][1] = l_end;
                        parts_v[1][0] = mid_s; parts_v[1][1] = mid_e;
                        parts_v[2][0] = r_beg; parts_v[2][1] = w;
                        n_parts_v = 3;
                    } else {
                        has_r = 0;
                    }
                }
                if (n_parts_v == 0) {
                    if (has_l) {
                        parts_v[0][0] = 0; parts_v[0][1] = noisy_pass ? bl_cut : bl_vs;
                        parts_v[1][0] = noisy_pass ? bl_cut : bl_ve; parts_v[1][1] = w;
                        n_parts_v = 2;
                    } else {
                        parts_v[0][0] = 0; parts_v[0][1] = noisy_pass ? br_cut : br_vs;
                        parts_v[1][0] = noisy_pass ? br_cut : br_ve; parts_v[1][1] = w;
                        n_parts_v = 2;
                    }
                }
                peeled = 1;
            }
        }
        free(vmask); free(vruns); free(row_has); free(rruns);

        if (peeled) {
            KP_XYCUT_CLEANUP();
            if (spec->rtl) {
                for (int i = 0; i < n_parts_v / 2; i++) {
                    int t0 = parts_v[i][0], t1 = parts_v[i][1];
                    parts_v[i][0] = parts_v[n_parts_v - 1 - i][0];
                    parts_v[i][1] = parts_v[n_parts_v - 1 - i][1];
                    parts_v[n_parts_v - 1 - i][0] = t0;
                    parts_v[n_parts_v - 1 - i][1] = t1;
                }
            }
            for (int i = 0; i < n_parts_v; i++) {
                int a = parts_v[i][0], b_v = parts_v[i][1];
                if (b_v <= a) continue;
                if (b_v - a < spec->min_piece) {
                    kp_box_t tb;
                    int tr = kp_trim_box_u8(content_u8, img_w, img_h, kp_mkbox(x0 + a, y0, x0 + b_v, y1), &tb);
                    if (tr < 0) return -1;
                    if (tr > 0 && !kp_boxvec_push(out, tb)) return -1;
                } else {
                    if (kp_xycut_mask(g, content_u8, dark_u8, img_w, img_h, kp_mkbox(x0 + a, y0, x0 + b_v, y1), spec, depth + 1, out) != 0) {
                        return -1;
                    }
                }
            }
            return 0;
        }
    }

    /* Step 1: Try horizontal splits first */
    {
        uint8_t *hmask = (uint8_t *)malloc((size_t)h);
        int *hruns = (int *)malloc((size_t)(h / 2 + 4) * 2u * sizeof(int));
        if (!hmask || !hruns) {
            free(hmask); free(hruns);
            KP_XYCUT_CLEANUP();
            return -1;
        }
        double r_thr = spec->noise * (double)w;
        for (int r = 0; r < h; r++) hmask[r] = ((double)rs[r] <= r_thr) ? 1u : 0u;
        int nhr = kp_find_runs_u8(hmask, h, spec->gh, hruns, h / 2 + 4);
        if (nhr > h / 2 + 4) nhr = h / 2 + 4;

        int *bs = NULL, n_bs = 0;
        int brc = kp_bounds_from_cuts(
            g, img_w, img_h, x0, y0, x1, y1,
            hruns, nhr, h, spec->min_piece, rs, drs, w, spec,
            dark_sub, 0, gray_sub, border_band, fn_border_cache, &bs, &n_bs
        );
        if (brc < 0) { free(hmask); free(hruns); KP_XYCUT_CLEANUP(); return -1; }

        if (n_bs == 0 && need_dark && spec->noise <= 0.03 && gray_sub && dark_sub && drs && spec->gh >= 2) {
            int max_drs = 0;
            for (int r = 0; r < h; r++) if (drs[r] > max_drs) max_drs = drs[r];
            if ((double)max_drs >= 0.65 * (double)w) {
                double fn_thr = kp_max_d(spec->noise, 0.008) * (double)w;
                for (int r = 0; r < h; r++) hmask[r] = ((double)rs[r] <= fn_thr) ? 1u : 0u;
                int nfr = kp_find_runs_u8(hmask, h, 1, hruns, h / 2 + 4);
                if (nfr > h / 2 + 4) nfr = h / 2 + 4;
                int *fn_b = (int *)malloc((size_t)(nfr + 2) * 2u * sizeof(int));
                if (!fn_b) { free(hmask); free(hruns); KP_XYCUT_CLEANUP(); return -1; }
                int nfb = 0, fn_prev = 0;
                for (int i = 0; i < nfr; i++) {
                    int s = hruns[i * 2], e = hruns[i * 2 + 1];
                    if (s - fn_prev >= spec->min_piece && h - e >= spec->min_piece) {
                        int ab4[4] = {0, 0, 0, 0};
                        int ab = maybe_absorb_gutter_footnote_u8(
                            gray_sub, dark_sub, drs, w, h, s, e, spec->min_piece,
                            y0, img_h, fn_border_cache, ab4
                        );
                        if (ab == 1) {
                            int veto = 0;
                            if (spec->veto_bubbles) {
                                veto = cut_slices_speech_bubble_u8(g, img_w, img_h, 0, y0 + s, y0 + e, x0, x1, spec->veto_wide_bridge, 1, spec->gutter_luma)
                                    || cut_slices_speech_bubble_u8(g, img_w, img_h, 0, y0 + ab4[2], y0 + ab4[3], x0, x1, spec->veto_wide_bridge, 1, spec->gutter_luma);
                            }
                            if (!veto) {
                                fn_b[nfb * 2] = fn_prev;
                                fn_b[nfb * 2 + 1] = ab4[0];
                                nfb++;
                                fn_prev = ab4[1];
                            }
                        }
                    }
                }
                if (nfb > 0) {
                    fn_b[nfb * 2] = fn_prev;
                    fn_b[nfb * 2 + 1] = h;
                    nfb++;
                    bs = fn_b;
                    n_bs = nfb;
                } else {
                    free(fn_b);
                }
            }
        }
        free(hmask); free(hruns);

        if (n_bs > 0 && !kp_children_pass_brightness(g, img_w, x0, y0, x1, y1, bs, n_bs, 0, spec->min_child_bright)) {
            free(bs); bs = NULL; n_bs = 0;
        }
        if (n_bs > 0) {
            KP_XYCUT_CLEANUP();
            for (int i = 0; i < n_bs; i++) {
                int a = bs[i * 2], b = bs[i * 2 + 1];
                if (b > a) {
                    if (kp_xycut_mask(g, content_u8, dark_u8, img_w, img_h, kp_mkbox(x0, y0 + a, x1, y0 + b), spec, depth + 1, out) != 0) {
                        free(bs);
                        return -1;
                    }
                }
            }
            free(bs);
            return 0;
        }
    }

    /* Step 2: Try vertical splits */
    {
        if (need_dark && !dark_sub_t) {
            dark_sub_t = (uint8_t *)malloc((size_t)w * (size_t)h);
            if (!dark_sub_t) { KP_XYCUT_CLEANUP(); return -1; }
            for (int r = 0; r < h; r++) {
                const uint8_t *srow = dark_sub + (size_t)r * (size_t)w;
                for (int c = 0; c < w; c++) dark_sub_t[(size_t)c * (size_t)h + (size_t)r] = srow[c];
            }
        }
        uint8_t *vmask = (uint8_t *)malloc((size_t)w);
        int *vruns = (int *)malloc((size_t)(w / 2 + 4) * 2u * sizeof(int));
        if (!vmask || !vruns) {
            free(vmask); free(vruns);
            KP_XYCUT_CLEANUP();
            return -1;
        }
        double c_thr = spec->noise * (double)h;
        for (int c = 0; c < w; c++) vmask[c] = ((double)cs[c] <= c_thr) ? 1u : 0u;
        int nvr = kp_find_runs_u8(vmask, w, spec->gv, vruns, w / 2 + 4);
        if (nvr > w / 2 + 4) nvr = w / 2 + 4;

        int *bs = NULL, n_bs = 0;
        int brc = kp_bounds_from_cuts(
            g, img_w, img_h, x0, y0, x1, y1,
            vruns, nvr, w, spec->min_piece, cs, dcs, h, spec,
            dark_sub_t, 1, NULL, border_band, NULL, &bs, &n_bs
        );
        free(vmask); free(vruns);
        if (brc < 0) { KP_XYCUT_CLEANUP(); return -1; }

        if (n_bs > 0) {
            /* Guard against shredding unframed giant cover/chapter logo banners */
            if ((double)h < 0.26 * (double)img_h && (double)w > 0.65 * (double)img_w && need_dark) {
                int h_bordered = 0;
                for (int i = 0; i < n_bs; i++) {
                    int a = bs[i * 2], b = bs[i * 2 + 1];
                    if (b > a && kp_box_has_horizontal_border_u8(g, img_w, img_h, x0 + a, y0, x0 + b, y1, 0.50, KP_DARK_BORDER_THR)) {
                        h_bordered++;
                    }
                }
                if (h_bordered < kp_max_i(2, n_bs - 1)) {
                    free(bs); bs = NULL; n_bs = 0;
                }
            }
        }
        if (n_bs > 0 && !kp_children_pass_brightness(g, img_w, x0, y0, x1, y1, bs, n_bs, 1, spec->min_child_bright)) {
            free(bs); bs = NULL; n_bs = 0;
        }
        if (n_bs > 0) {
            KP_XYCUT_CLEANUP();
            if (spec->rtl) {
                for (int i = 0; i < n_bs / 2; i++) {
                    int t0 = bs[i * 2], t1 = bs[i * 2 + 1];
                    bs[i * 2] = bs[(n_bs - 1 - i) * 2];
                    bs[i * 2 + 1] = bs[(n_bs - 1 - i) * 2 + 1];
                    bs[(n_bs - 1 - i) * 2] = t0;
                    bs[(n_bs - 1 - i) * 2 + 1] = t1;
                }
            }
            for (int i = 0; i < n_bs; i++) {
                int a = bs[i * 2], b = bs[i * 2 + 1];
                if (b > a) {
                    if (kp_xycut_mask(g, content_u8, dark_u8, img_w, img_h, kp_mkbox(x0 + a, y0, x0 + b, y1), spec, depth + 1, out) != 0) {
                        free(bs);
                        return -1;
                    }
                }
            }
            free(bs);
            return 0;
        }
    }

    KP_XYCUT_CLEANUP();
    #undef KP_XYCUT_CLEANUP
    return kp_boxvec_push(out, kp_mkbox(x0, y0, x1, y1)) ? 0 : -1;
}

/* =========================================================================
 * Orphan Absorption, 8-CC Splitter & Panel Set Validation
 * ========================================================================= */

typedef struct {
    int64_t dist2;
    int idx;
} kp_dist_idx_t;

static void kp_sort_dist_idx(kp_dist_idx_t *arr, int n) {
    for (int i = 1; i < n; i++) {
        kp_dist_idx_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && (arr[j].dist2 > key.dist2 || (arr[j].dist2 == key.dist2 && arr[j].idx > key.idx))) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

static void kp_absorb_nearby_orphans(
    const uint8_t *content_u8, int W, int H,
    kp_box_t *keep, int n_keep,
    const kp_box_t *orphans, int n_orphans
) {
    if (n_orphans <= 0 || n_keep <= 0 || (double)H > (double)W * KP_WEBTOON_ASPECT_RATIO) return;
    int64_t page_area = (int64_t)W * (int64_t)H;
    int max_dist = kp_max_i(28, kp_round_half_even_d(0.08 * (double)kp_min_i(W, H)));
    int min_o_side = kp_max_i(6, kp_round_half_even_d(0.010 * (double)kp_min_i(W, H)));
    int64_t min_o_ink = (int64_t)kp_max_i(80, kp_round_half_even_d(0.00018 * (double)page_area));

    kp_box_t *rem = (kp_box_t *)malloc((size_t)n_orphans * sizeof(kp_box_t));
    if (!rem) return;
    int n_rem = 0;
    for (int i = 0; i < n_orphans; i++) {
        kp_box_t ob = orphans[i];
        if ((ob.x1 - ob.x0) < min_o_side || (ob.y1 - ob.y0) < min_o_side) continue;
        int64_t ink = 0;
        for (int r = ob.y0; r < ob.y1; r++) {
            const uint8_t *row = content_u8 + (size_t)r * (size_t)W;
            for (int c = ob.x0; c < ob.x1; c++) ink += (row[c] != 0);
        }
        if (ink >= min_o_ink) rem[n_rem++] = ob;
    }
    if (n_rem == 0 || n_rem > 2 * n_keep) { free(rem); return; }

    kp_box_t *next_rem = (kp_box_t *)malloc((size_t)n_rem * sizeof(kp_box_t));
    kp_dist_idx_t *cands = (kp_dist_idx_t *)malloc((size_t)n_keep * sizeof(kp_dist_idx_t));
    int64_t *o_best_d2 = (int64_t *)malloc((size_t)n_rem * sizeof(int64_t));
    int *o_order = (int *)malloc((size_t)n_rem * sizeof(int));
    if (!next_rem || !cands || !o_best_d2 || !o_order) {
        free(rem); free(next_rem); free(cands); free(o_best_d2); free(o_order);
        return;
    }

    for (int iter = 0; iter < 3 && n_rem > 0; iter++) {
        for (int oi = 0; oi < n_rem; oi++) {
            kp_box_t ob = rem[oi];
            int64_t best = 1000000000000LL;
            for (int k = 0; k < n_keep; k++) {
                kp_box_t kb = keep[k];
                int dx = kp_max_i(0, kp_max_i(ob.x0 - kb.x1, kb.x0 - ob.x1));
                int dy = kp_max_i(0, kp_max_i(ob.y0 - kb.y1, kb.y0 - ob.y1));
                if (kp_max_i(dx, dy) <= max_dist) {
                    int64_t d2 = (int64_t)dx * (int64_t)dx + (int64_t)dy * (int64_t)dy;
                    if (d2 < best) best = d2;
                }
            }
            o_best_d2[oi] = best;
            o_order[oi] = oi;
        }
        /* Stable insertion sort on o_best_d2 */
        for (int i = 1; i < n_rem; i++) {
            int key_idx = o_order[i];
            int64_t key_d = o_best_d2[key_idx];
            int j = i - 1;
            while (j >= 0 && o_best_d2[o_order[j]] > key_d) {
                o_order[j + 1] = o_order[j];
                j--;
            }
            o_order[j + 1] = key_idx;
        }

        int n_next = 0, progressed = 0;
        for (int ii = 0; ii < n_rem; ii++) {
            kp_box_t ob = rem[o_order[ii]];
            int nc = 0;
            for (int k = 0; k < n_keep; k++) {
                kp_box_t kb = keep[k];
                int dx = kp_max_i(0, kp_max_i(ob.x0 - kb.x1, kb.x0 - ob.x1));
                int dy = kp_max_i(0, kp_max_i(ob.y0 - kb.y1, kb.y0 - ob.y1));
                if (kp_max_i(dx, dy) <= max_dist) {
                    cands[nc].dist2 = (int64_t)dx * (int64_t)dx + (int64_t)dy * (int64_t)dy;
                    cands[nc].idx = k;
                    nc++;
                }
            }
            kp_sort_dist_idx(cands, nc);
            int64_t ob_area = (int64_t)(ob.x1 - ob.x0) * (int64_t)(ob.y1 - ob.y0);
            int absorbed = 0;
            for (int ci = 0; ci < nc; ci++) {
                int idx_k = cands[ci].idx;
                kp_box_t kb = keep[idx_k];
                kp_box_t m = kp_mkbox(kp_min_i(kb.x0, ob.x0), kp_min_i(kb.y0, ob.y0), kp_max_i(kb.x1, ob.x1), kp_max_i(kb.y1, ob.y1));
                int64_t m_area = (int64_t)(m.x1 - m.x0) * (int64_t)(m.y1 - m.y0);
                int64_t kb_area = (int64_t)(kb.x1 - kb.x0) * (int64_t)(kb.y1 - kb.y0);
                if (m_area > (int64_t)(1.35 * (double)kb_area) + 2LL * ob_area) continue;
                int ov_inc = 0;
                for (int j = 0; j < n_keep; j++) {
                    if (j == idx_k) continue;
                    kp_box_t jb = keep[j];
                    int64_t ov_m = (int64_t)kp_max_i(0, kp_min_i(m.x1, jb.x1) - kp_max_i(m.x0, jb.x0))
                                 * (int64_t)kp_max_i(0, kp_min_i(m.y1, jb.y1) - kp_max_i(m.y0, jb.y0));
                    int64_t ov_k = (int64_t)kp_max_i(0, kp_min_i(kb.x1, jb.x1) - kp_max_i(kb.x0, jb.x0))
                                 * (int64_t)kp_max_i(0, kp_min_i(kb.y1, jb.y1) - kp_max_i(kb.y0, jb.y0));
                    if (ov_m > ov_k) { ov_inc = 1; break; }
                }
                if (!ov_inc) {
                    keep[idx_k] = m;
                    absorbed = 1;
                    progressed = 1;
                    break;
                }
            }
            if (!absorbed) next_rem[n_next++] = ob;
        }
        if (!progressed || n_next == 0) break;
        memcpy(rem, next_rem, (size_t)n_next * sizeof(kp_box_t));
        n_rem = n_next;
    }

    free(rem); free(next_rem); free(cands); free(o_best_d2); free(o_order);
}

static int kp_is_concave_corner_inset(const uint8_t *g, int img_w, int img_h, kp_box_t a, kp_box_t b) {
    int64_t aa = (int64_t)(a.x1 - a.x0) * (int64_t)(a.y1 - a.y0);
    int64_t ba = (int64_t)(b.x1 - b.x0) * (int64_t)(b.y1 - b.y0);
    int fl_l = (kp_abs_i(a.x0 - b.x0) <= 8);
    int fl_r = (kp_abs_i(a.x1 - b.x1) <= 8);
    int fl_t = (kp_abs_i(a.y0 - b.y0) <= 8);
    int fl_b = (kp_abs_i(a.y1 - b.y1) <= 8);
    if (!((double)aa >= 0.12 * (double)ba && (double)aa <= 0.48 * (double)ba && (fl_l ^ fl_r) && (fl_t ^ fl_b))) {
        return 0;
    }
    int pad = kp_max_i(3, kp_round_half_even_d(4.0 * kp_max_d(0.45, (double)kp_max_i(img_h, img_w) / KP_REF_PAGE_DIM)));
    int hy = fl_t ? a.y1 : a.y0;
    int vx = fl_l ? a.x1 : a.x0;
    int h_ok = kp_has_continuous_border_in_band_u8(
        g, img_w, img_h, a.x0, kp_max_i(0, hy - pad), a.x1, kp_min_i(img_h, hy + pad + 1),
        KP_DARK_BORDER_THR, 0.55, 0
    );
    if (!h_ok) return 0;
    return kp_has_continuous_border_in_band_u8(
        g, img_w, img_h, kp_max_i(0, vx - pad), a.y0, kp_min_i(img_w, vx + pad + 1), a.y1,
        KP_DARK_BORDER_THR, 0.55, 1
    );
}

static int kp_cc_split_box_vec(
    const uint8_t *g, const uint8_t *content_u8, int img_w, int img_h,
    kp_box_t box, int page_area, int rtl, kp_boxvec_t *out
) {
    int x0 = box.x0, y0 = box.y0, x1 = box.x1, y1 = box.y1;
    int w = x1 - x0, h = y1 - y0;
    int min_cc_side = kp_max_i(80, kp_round_half_even_d(180.0 * kp_max_d(0.45, (double)kp_max_i(img_h, img_w) / KP_REF_PAGE_DIM)));
    if (w < min_cc_side || h < min_cc_side) return kp_boxvec_push(out, box) ? 0 : -1;

    int64_t sub_sum = 0;
    for (int r = y0; r < y1; r++) {
        const uint8_t *crow = content_u8 + (size_t)r * (size_t)img_w;
        for (int c = x0; c < x1; c++) sub_sum += (crow[c] != 0);
    }
    if ((double)sub_sum / (double)((int64_t)w * (int64_t)h) > 0.96) {
        return kp_boxvec_push(out, box) ? 0 : -1;
    }

    int step = kp_max_i(2, kp_min_i(4, kp_round_half_even_d((double)kp_min_i(w, h) / 320.0)));
    int min_side = kp_max_i(16, (int)((double)kp_min_i(w, h) * 0.14));
    double min_area = 0.04 * (double)page_area;

    kp_box_t raw_cand[48];
    int n_raw = 0;
    int steps[2] = {step, 1};
    int n_steps = (step > 1) ? 2 : 1;
    for (int si = 0; si < n_steps; si++) {
        int cur_step = steps[si];
        int min_side_ds = kp_max_i(10, ((int)((double)kp_min_i(w, h) * 0.14)) / cur_step);
        int min_area_ds = kp_max_i(80, (int)(min_area / (double)(cur_step * cur_step)));
        int tmp_b[48 * 4];
        int nr = cc_find_bboxes_subbox_ds(content_u8, img_w, img_h, x0, y0, x1, y1, cur_step, min_side_ds, min_area_ds, tmp_b, 48);
        int cnt = 0;
        for (int i = 0; i < nr; i++) {
            int bw_c = tmp_b[i * 4 + 2] - tmp_b[i * 4 + 0];
            int bh_c = tmp_b[i * 4 + 3] - tmp_b[i * 4 + 1];
            if (kp_min_i(bw_c, bh_c) >= min_side && (double)((int64_t)bw_c * (int64_t)bh_c) >= min_area) {
                raw_cand[cnt++] = kp_mkbox(tmp_b[i * 4 + 0], tmp_b[i * 4 + 1], tmp_b[i * 4 + 2], tmp_b[i * 4 + 3]);
            }
        }
        if (cnt >= 2) { n_raw = cnt; break; }
    }
    if (n_raw < 2 || n_raw > 24) return kp_boxvec_push(out, box) ? 0 : -1;

    kp_box_t keep[24];
    int n_keep = 0;
    for (int i = 0; i < n_raw; i++) {
        kp_box_t a = raw_cand[i];
        int nested = 0;
        for (int j = 0; j < n_raw; j++) {
            if (i == j) continue;
            kp_box_t b = raw_cand[j];
            if (a.x0 >= b.x0 - 4 && a.y0 >= b.y0 - 4 && a.x1 <= b.x1 + 4 && a.y1 <= b.y1 + 4
                && !kp_is_concave_corner_inset(g, img_w, img_h, a, b)) {
                nested = 1;
                break;
            }
        }
        if (!nested) keep[n_keep++] = a;
    }
    if (n_keep < 2 || n_keep > 7) return kp_boxvec_push(out, box) ? 0 : -1;

    int bordered = 0;
    for (int i = 0; i < n_keep; i++) {
        if (kp_box_has_panel_border_u8(g, img_w, img_h, keep[i].x0, keep[i].y0, keep[i].x1, keep[i].y1, 0.40, KP_DARK_BORDER_THR)) {
            bordered++;
        }
    }
    if (bordered < 2) return kp_boxvec_push(out, box) ? 0 : -1;

    for (int i = 0; i < n_keep; i++) {
        for (int j = i + 1; j < n_keep; j++) {
            kp_box_t a = keep[i], c = keep[j];
            int64_t ov = (int64_t)kp_max_i(0, kp_min_i(a.x1, c.x1) - kp_max_i(a.x0, c.x0))
                       * (int64_t)kp_max_i(0, kp_min_i(a.y1, c.y1) - kp_max_i(a.y0, c.y0));
            int64_t min_a = kp_min_i64((int64_t)(a.x1 - a.x0) * (int64_t)(a.y1 - a.y0),
                                       (int64_t)(c.x1 - c.x0) * (int64_t)(c.y1 - c.y0));
            if ((double)ov > 0.15 * (double)min_a
                && !(kp_is_concave_corner_inset(g, img_w, img_h, a, c) || kp_is_concave_corner_inset(g, img_w, img_h, c, a))) {
                return kp_boxvec_push(out, box) ? 0 : -1;
            }
        }
    }

    /* Absorb adjacent detached text/bubble/footnote clusters before conservation check */
    uint8_t *rem = (uint8_t *)malloc((size_t)w * (size_t)h);
    if (!rem) return -1;
    int any_rem = 0;
    for (int r = 0; r < h; r++) {
        const uint8_t *crow = content_u8 + (size_t)(y0 + r) * (size_t)img_w + (size_t)x0;
        uint8_t *rrow = rem + (size_t)r * (size_t)w;
        for (int c = 0; c < w; c++) rrow[c] = (crow[c] != 0) ? 1u : 0u;
    }
    for (int i = 0; i < n_keep; i++) {
        int r0 = kp_max_i(0, keep[i].y0 - y0), r1 = kp_min_i(h, keep[i].y1 - y0);
        int c0 = kp_max_i(0, keep[i].x0 - x0), c1 = kp_min_i(w, keep[i].x1 - x0);
        for (int r = r0; r < r1; r++) {
            if (c1 > c0) memset(rem + (size_t)r * (size_t)w + (size_t)c0, 0, (size_t)(c1 - c0));
        }
    }
    for (size_t i = 0; i < (size_t)w * (size_t)h; i++) {
        if (rem[i]) { any_rem = 1; break; }
    }
    if (any_rem) {
        int r_dil = kp_max_i(3, kp_round_half_even_d(0.006 * (double)kp_min_i(img_h, img_w)));
        uint8_t *dil = (uint8_t *)malloc((size_t)w * (size_t)h);
        int32_t *lbl = (int32_t *)malloc((size_t)w * (size_t)h * sizeof(int32_t));
        int *r_boxes = (int *)malloc(512u * 5u * sizeof(int));
        kp_box_t *orphans = (kp_box_t *)malloc(256u * sizeof(kp_box_t));
        if (dil && lbl && r_boxes && orphans && dilate_u8_c(rem, dil, w, h, r_dil) == 0) {
            int tot_r = cc_label_u8(dil, w, h, lbl, r_boxes, 512);
            int nr_b = kp_min_i(kp_max_i(0, tot_r), 256);
            int min_d = kp_max_i(6, kp_round_half_even_d(0.010 * (double)kp_min_i(img_h, img_w)));
            int n_orp = 0;
            for (int k = 0; k < nr_b; k++) {
                int rx0 = r_boxes[k * 5 + 0], ry0 = r_boxes[k * 5 + 1];
                int rx1 = r_boxes[k * 5 + 2], ry1 = r_boxes[k * 5 + 3];
                if ((rx1 - rx0) < min_d || (ry1 - ry0) < min_d) continue;
                int fx0 = rx1, fy0 = ry1, fx1 = rx0, fy1 = ry0;
                for (int r = ry0; r < ry1; r++) {
                    const uint8_t *rrow = rem + (size_t)r * (size_t)w;
                    for (int c = rx0; c < rx1; c++) {
                        if (rrow[c]) {
                            if (c < fx0) fx0 = c;
                            if (c + 1 > fx1) fx1 = c + 1;
                            if (r < fy0) fy0 = r;
                            if (r + 1 > fy1) fy1 = r + 1;
                        }
                    }
                }
                if (fx1 > fx0 && fy1 > fy0) {
                    orphans[n_orp++] = kp_mkbox(x0 + fx0, y0 + fy0, x0 + fx1, y0 + fy1);
                }
            }
            if (n_orp > 0) {
                kp_absorb_nearby_orphans(content_u8, img_w, img_h, keep, n_keep, orphans, n_orp);
            }
        }
        free(dil); free(lbl); free(r_boxes); free(orphans);
    }
    free(rem);

    if (kp_violates_ink_conservation(
            g, img_w, content_u8 + (size_t)y0 * (size_t)img_w + (size_t)x0, img_w, w, h,
            keep, n_keep, 255, page_area, 0.025, 1, x0, y0, KP_CRISP_INK_THR)) {
        return kp_boxvec_push(out, box) ? 0 : -1;
    }

    int max_cc_gap = kp_max_i(24, (int)(0.025 * (double)kp_max_i(img_h, img_w)));
    int min_ov = kp_max_i(16, kp_round_half_even_d(0.035 * (double)kp_min_i(img_h, img_w)));
    for (int i = 0; i < n_keep; i++) {
        for (int j = i + 1; j < n_keep; j++) {
            kp_box_t a = keep[i], c = keep[j];
            int x_ov0 = kp_max_i(a.x0, c.x0), x_ov1 = kp_min_i(a.x1, c.x1);
            if (x_ov1 - x_ov0 >= min_ov) {
                if (c.y0 - a.y1 >= 0 && c.y0 - a.y1 <= max_cc_gap
                    && cut_slices_speech_bubble_u8(g, img_w, img_h, 0, a.y1, c.y0, x_ov0, x_ov1, 0, 1, -1)) {
                    return kp_boxvec_push(out, box) ? 0 : -1;
                }
                if (a.y0 - c.y1 >= 0 && a.y0 - c.y1 <= max_cc_gap
                    && cut_slices_speech_bubble_u8(g, img_w, img_h, 0, c.y1, a.y0, x_ov0, x_ov1, 0, 1, -1)) {
                    return kp_boxvec_push(out, box) ? 0 : -1;
                }
            }
            int y_ov0 = kp_max_i(a.y0, c.y0), y_ov1 = kp_min_i(a.y1, c.y1);
            if (y_ov1 - y_ov0 >= min_ov) {
                if (c.x0 - a.x1 >= 0 && c.x0 - a.x1 <= max_cc_gap
                    && cut_slices_speech_bubble_u8(g, img_w, img_h, 1, a.x1, c.x0, y_ov0, y_ov1, 0, 1, -1)) {
                    return kp_boxvec_push(out, box) ? 0 : -1;
                }
                if (a.x0 - c.x1 >= 0 && a.x0 - c.x1 <= max_cc_gap
                    && cut_slices_speech_bubble_u8(g, img_w, img_h, 1, c.x1, a.x0, y_ov0, y_ov1, 0, 1, -1)) {
                    return kp_boxvec_push(out, box) ? 0 : -1;
                }
            }
        }
    }

    kp_boxvec_t kv = {NULL, 0, 0};
    for (int i = 0; i < n_keep; i++) {
        if (!kp_boxvec_push(&kv, keep[i])) { kp_boxvec_free(&kv); return -1; }
    }
    int tol = kp_max_i(6, kp_round_half_even_d(0.012 * (double)kp_max_i(w, h)));
    if (!kp_order_boxvec(&kv, rtl, tol)) { kp_boxvec_free(&kv); return -1; }
    int ok = kp_boxvec_extend(out, &kv);
    kp_boxvec_free(&kv);
    return ok ? 0 : -1;
}

KP_API int kp_cc_split_box_u8(
    const uint8_t *g,
    const uint8_t *content_u8,
    int w,
    int h,
    const int *box4,
    int page_area,
    int rtl,
    int *out_boxes4,
    int max_boxes
) {
    if (!g || !content_u8 || !box4 || !valid_dims(w, h) || max_boxes < 0 || (max_boxes > 0 && !out_boxes4)) return -1;
    if (box4[0] < 0 || box4[1] < 0 || box4[2] <= box4[0] || box4[3] <= box4[1] || box4[2] > w || box4[3] > h) return -1;
    kp_boxvec_t v = {NULL, 0, 0};
    if (kp_cc_split_box_vec(g, content_u8, w, h, kp_mkbox(box4[0], box4[1], box4[2], box4[3]), page_area, rtl, &v) != 0) {
        kp_boxvec_free(&v);
        return -1;
    }
    int n = v.len;
    int cn = kp_min_i(n, max_boxes);
    for (int i = 0; i < cn; i++) {
        out_boxes4[i * 4 + 0] = v.data[i].x0;
        out_boxes4[i * 4 + 1] = v.data[i].y0;
        out_boxes4[i * 4 + 2] = v.data[i].x1;
        out_boxes4[i * 4 + 3] = v.data[i].y1;
    }
    kp_boxvec_free(&v);
    return n;
}

static double kp_median_d(double *arr, int n) {
    if (n <= 0) return 0.0;
    for (int i = 1; i < n; i++) {
        double key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key) { arr[j + 1] = arr[j]; j--; }
        arr[j + 1] = key;
    }
    if (n & 1) return arr[n / 2];
    return 0.5 * (arr[n / 2 - 1] + arr[n / 2]);
}

static int kp_is_toc_or_sparse_title(
    const uint8_t *g, const uint8_t *content_u8, int W, int H,
    const kp_box_t *keep, int n_keep, int bg_val, int border_thr
) {
    if (n_keep >= 7) {
        int toc_rows = 0;
        for (int i = 0; i < n_keep; i++) {
            kp_box_t kb = keep[i];
            int bw = kb.x1 - kb.x0, bh = kb.y1 - kb.y0;
            if ((double)bw >= 0.80 * (double)W && (double)bh <= 0.16 * (double)H
                && kp_patch_frac_gt(content_u8, W, kb.y0, kb.y1, kb.x0, kb.x1, 0u) < 0.25
                && !kp_box_has_vertical_border_u8(g, W, H, kb.x0, kb.y0, kb.x1, kb.y1, 0.50, border_thr)) {
                toc_rows++;
            }
        }
        if (toc_rows >= (int)(0.80 * (double)n_keep)) return 1;
    }
    if (bg_val != 255) return 0;

    double *inks = (double *)malloc((size_t)n_keep * sizeof(double));
    if (!inks) return 0;
    for (int i = 0; i < n_keep; i++) {
        kp_box_t kb = keep[i];
        inks[i] = kp_patch_frac_gt(content_u8, W, kb.y0, kb.y1, kb.x0, kb.x1, 0u);
    }
    double med_ink = kp_median_d(inks, n_keep);
    free(inks);

    if (med_ink < 0.09) {
        int pad = kp_max_i(3, kp_round_half_even_d(4.0 * kp_max_d(0.45, (double)kp_max_i(H, W) / KP_REF_PAGE_DIM)));
        int framed = 0;
        for (int i = 0; i < n_keep; i++) {
            kp_box_t kb = keep[i];
            int ok = kp_box_has_horizontal_border_u8(g, W, H, kb.x0, kb.y0, kb.x1, kb.y1, 0.40, border_thr)
                  && kp_box_has_vertical_border_u8(g, W, H, kb.x0, kb.y0, kb.x1, kb.y1, 0.40, border_thr);
            if (!ok && (double)(kb.x1 - kb.x0) >= 0.85 * (double)W) {
                int top_b = kp_has_continuous_border_in_band_u8(g, W, H, kb.x0, kp_max_i(0, kb.y0 - pad), kb.x1, kp_min_i(H, kb.y0 + pad + 1), border_thr, 0.70, 0);
                int bot_b = kp_has_continuous_border_in_band_u8(g, W, H, kb.x0, kp_max_i(0, kb.y1 - pad - 1), kb.x1, kp_min_i(H, kb.y1 + pad), border_thr, 0.70, 0);
                if ((top_b && bot_b) || (kb.y0 <= 4 && bot_b) || (kb.y1 >= H - 4 && top_b)) ok = 1;
            }
            if (ok) framed++;
        }
        if (framed < 2) return 1;
    }
    if (n_keep <= 5 && med_ink < 0.25) {
        int any_b = 0;
        for (int i = 0; i < n_keep; i++) {
            kp_box_t kb = keep[i];
            if (kp_box_has_panel_border_u8(g, W, H, kb.x0, kb.y0, kb.x1, kb.y1, 0.40, border_thr)) {
                any_b = 1;
                break;
            }
        }
        if (!any_b) return 1;
    }
    return 0;
}

static int kp_validate_panel_set(
    const uint8_t *g, const uint8_t *content_u8, int W, int H,
    const kp_boxvec_t *raw_boxes, int bg_val, int rtl, int tol,
    int crisp_thr, int border_thr, kp_boxvec_t *out
) {
    int64_t page_area = (int64_t)W * (int64_t)H;
    double min_side = kp_max_d(18.0, (double)kp_min_i(W, H) * 0.055);
    kp_boxvec_t keep = {NULL, 0, 0};
    kp_boxvec_t orphans = {NULL, 0, 0};

    for (int i = 0; i < raw_boxes->len; i++) {
        kp_box_t b = raw_boxes->data[i];
        int bw = b.x1 - b.x0, bh = b.y1 - b.y0;
        int is_k = ((double)kp_min_i(bw, bh) >= min_side && (double)((int64_t)bw * (int64_t)bh) >= 0.018 * (double)page_area);
        if (!is_k && bg_val == 255 && bw >= 8 && (double)bh >= 0.55 * (double)H && (double)bw <= 0.12 * (double)W) {
            int64_t csum = 0;
            for (int r = b.y0; r < b.y1; r++) {
                const uint8_t *grow = g + (size_t)r * (size_t)W;
                for (int c = b.x0; c < b.x1; c++) csum += (grow[c] < 140u);
            }
            if (csum >= (int64_t)kp_max_i(120, (int)(0.035 * (double)bw * (double)bh))) is_k = 1;
        }
        if (!kp_boxvec_push(is_k ? &keep : &orphans, b)) {
            kp_boxvec_free(&keep); kp_boxvec_free(&orphans);
            return -1;
        }
    }

    if (keep.len < 2 || kp_is_toc_or_sparse_title(g, content_u8, W, H, keep.data, keep.len, bg_val, border_thr)) {
        kp_boxvec_free(&keep); kp_boxvec_free(&orphans);
        return 0;
    }

    kp_absorb_nearby_orphans(content_u8, W, H, keep.data, keep.len, orphans.data, orphans.len);
    kp_boxvec_free(&orphans);

    for (int i = 0; i < keep.len; i++) {
        int in_b[4] = {keep.data[i].x0, keep.data[i].y0, keep.data[i].x1, keep.data[i].y1};
        int out_b[4];
        if (trim_box_detached_edge_slivers_u8(g, content_u8, W, H, in_b, out_b) == 0) {
            keep.data[i] = kp_mkbox(out_b[0], out_b[1], out_b[2], out_b[3]);
        }
    }

    if (kp_violates_ink_conservation(
            g, W, content_u8, W, W, H, keep.data, keep.len, bg_val, (int)page_area, 0.022, 400, 0, 0, crisp_thr)) {
        kp_boxvec_free(&keep);
        return 0;
    }
    if (!kp_order_boxvec(&keep, rtl, tol)) { kp_boxvec_free(&keep); return -1; }
    *out = keep;
    return 1;
}

static double kp_max_solo_mag(const kp_boxvec_t *v, int target_w, int target_h, double base_scale) {
    double best = 0.0;
    for (int i = 0; i < v->len; i++) {
        int bw = kp_max_i(1, v->data[i].x1 - v->data[i].x0);
        int bh = kp_max_i(1, v->data[i].y1 - v->data[i].y0);
        double mag = kp_min_d((double)target_w / (double)bw, (double)target_h / (double)bh) / base_scale;
        if (i == 0 || mag > best) best = mag;
    }
    return best;
}

static double kp_dropped_ink_fraction(const uint8_t *content_u8, int W, int H, const kp_boxvec_t *boxes) {
    size_t np = (size_t)W * (size_t)H;
    int64_t total = 0;
    for (size_t i = 0; i < np; i++) total += (content_u8[i] != 0);
    if (total < 400) return 0.0;
    uint8_t *cov = (uint8_t *)calloc(np, 1u);
    if (!cov) return 1.0;
    for (int i = 0; i < boxes->len; i++) {
        int r0 = kp_max_i(0, boxes->data[i].y0), r1 = kp_min_i(H, boxes->data[i].y1);
        int c0 = kp_max_i(0, boxes->data[i].x0), c1 = kp_min_i(W, boxes->data[i].x1);
        for (int r = r0; r < r1; r++) {
            if (c1 > c0) memset(cov + (size_t)r * (size_t)W + (size_t)c0, 1, (size_t)(c1 - c0));
        }
    }
    int64_t dropped = 0;
    for (size_t i = 0; i < np; i++) dropped += (content_u8[i] != 0 && !cov[i]);
    free(cov);
    return (double)dropped / (double)total;
}

static int kp_subsplit_dark_column(
    const uint8_t *g, const uint8_t *dark_u8, int W, int H,
    kp_box_t box, int rtl, int gh, int gv, kp_boxvec_t *out
) {
    int x0 = box.x0, y0 = box.y0, x1 = box.x1, y1 = box.y1;
    int bw = x1 - x0, bh = y1 - y0;
    if (!((double)bh > 0.68 * (double)H && (double)bw < 0.50 * (double)W)) {
        return kp_boxvec_push(out, box) ? 0 : -1;
    }
    /* Sample border ring of subbox directly */
    uint8_t *sub = (uint8_t *)malloc((size_t)bw * (size_t)bh);
    if (!sub) return -1;
    for (int r = 0; r < bh; r++) {
        memcpy(sub + (size_t)r * (size_t)bw, g + (size_t)(y0 + r) * (size_t)W + (size_t)x0, (size_t)bw);
    }
    int t = kp_max_i(2, kp_round_half_even_d((double)kp_min_i(bw, bh) * 0.025));
    int32_t bhist[256];
    int64_t btot = kp_border_ring_hist(sub, bw, bh, 0, t, bhist);
    free(sub);
    int64_t bdark = 0;
    for (int v = 0; v < 32; v++) bdark += bhist[v];
    if ((double)bdark / (double)kp_max_i64(1, btot) < 0.45) {
        return kp_boxvec_push(out, box) ? 0 : -1;
    }

    size_t np = (size_t)W * (size_t)H;
    uint8_t *black_c = (uint8_t *)malloc(np);
    if (!black_c) return -1;
    for (size_t i = 0; i < np; i++) black_c[i] = (g[i] > 32u) ? 1u : 0u;

    kp_xycut_spec_t spec = {
        rtl, 0.008, kp_max_i(3, gh), kp_max_i(4, gv), kp_max_i(24, (int)((double)bh * 0.14)),
        0, 0, 3, 0, 0.35, 1, 0, 0, 0.0, -1
    };
    kp_boxvec_t parts = {NULL, 0, 0};
    int rc = kp_xycut_mask(g, black_c, dark_u8, W, H, box, &spec, 0, &parts);
    if (rc != 0) { free(black_c); kp_boxvec_free(&parts); return -1; }

    int ok = (parts.len >= 2 && parts.len <= 5);
    int bright = 0;
    for (int i = 0; i < parts.len && ok; i++) {
        kp_box_t p = parts.data[i];
        if ((double)(p.y1 - p.y0) < 0.12 * (double)H) { ok = 0; break; }
        int64_t psum = 0;
        for (int r = p.y0; r < p.y1; r++) {
            const uint8_t *grow = g + (size_t)r * (size_t)W;
            for (int c = p.x0; c < p.x1; c++) psum += grow[c];
        }
        double mean = (double)psum / (double)((int64_t)(p.x1 - p.x0) * (int64_t)(p.y1 - p.y0));
        if (mean >= 75.0) bright++;
    }
    if (ok && bright >= 2
        && !kp_violates_ink_conservation(
            g, W, black_c + (size_t)y0 * (size_t)W + (size_t)x0, W, bw, bh,
            parts.data, parts.len, 0, W * H, 0.025, 400, x0, y0, KP_CRISP_INK_THR)) {
        int er = kp_boxvec_extend(out, &parts) ? 0 : -1;
        free(black_c); kp_boxvec_free(&parts);
        return er;
    }
    free(black_c); kp_boxvec_free(&parts);
    return kp_boxvec_push(out, box) ? 0 : -1;
}

static int kp_run_three_pass(
    const uint8_t *g, const uint8_t *content_u8, const uint8_t *dark_u8, int W, int H,
    kp_box_t init_box, int rtl, int gh, int gv, int min_piece, int stop_w, int stop_h,
    int border_mode, int allow_sfx_pass, int dark_is_subset, int gutter_luma,
    kp_boxvec_t *out
) {
    int page_area = W * H;
    int min_wh = kp_min_i(W, H);
    kp_xycut_spec_t p1 = { rtl, 0.004, gh, gv, min_piece, stop_w, stop_h, 6, border_mode, 0.33, 1, 0, dark_is_subset, 0.0, gutter_luma };
    kp_xycut_spec_t p2 = { rtl, 0.026, kp_max_i(2, gh), kp_max_i(2, gv - 1), kp_max_i(20, (int)((double)min_wh * 0.11)), stop_w, stop_h, 3, border_mode, 0.36, 1, 0, dark_is_subset, 0.0, gutter_luma };
    kp_xycut_spec_t p3 = { rtl, 0.11, kp_max_i(3, gh), kp_max_i(3, gv), kp_max_i(min_piece, (int)((double)min_wh * 0.13)), stop_w, stop_h, 3, 2, 0.52, 1, 1, dark_is_subset, 0.0, gutter_luma };
    kp_xycut_spec_t p3_sub = { rtl, 0.024, kp_max_i(2, gh), kp_max_i(2, gv), kp_max_i(20, (int)((double)min_wh * 0.11)), stop_w, stop_h, 3, border_mode, 0.36, 1, 0, dark_is_subset, 0.0, gutter_luma };

    kp_boxvec_t boxes = {NULL, 0, 0};
    if (kp_xycut_mask(g, content_u8, dark_u8, W, H, init_box, &p1, 0, &boxes) != 0) {
        kp_boxvec_free(&boxes);
        return -1;
    }

    kp_boxvec_t refined = {NULL, 0, 0};
    for (int i = 0; i < boxes.len; i++) {
        kp_box_t b = boxes.data[i];
        int bw = b.x1 - b.x0, bh = b.y1 - b.y0;
        int is_big = ((double)((int64_t)bw * (int64_t)bh) / (double)page_area > 0.32);
        int is_wide_strip = ((double)bw > 0.72 * (double)W && (double)bh >= 0.09 * (double)H && (double)bh < 0.38 * (double)H);
        if (is_big || is_wide_strip) {
            kp_boxvec_t parts = {NULL, 0, 0};
            if (kp_xycut_mask(g, content_u8, dark_u8, W, H, b, &p2, 0, &parts) != 0) {
                kp_boxvec_free(&parts); kp_boxvec_free(&refined); kp_boxvec_free(&boxes);
                return -1;
            }
            int valid = (parts.len >= 2 && parts.len <= 6);
            double min_pa = 0.07 * (double)((int64_t)bw * (int64_t)bh);
            for (int k = 0; k < parts.len && valid; k++) {
                kp_box_t p = parts.data[k];
                if ((double)((int64_t)(p.x1 - p.x0) * (int64_t)(p.y1 - p.y0)) < min_pa) valid = 0;
            }
            if (valid) {
                int ok = kp_boxvec_extend(&refined, &parts);
                kp_boxvec_free(&parts);
                if (!ok) { kp_boxvec_free(&refined); kp_boxvec_free(&boxes); return -1; }
                continue;
            }
            kp_boxvec_free(&parts);
        }
        if (!kp_boxvec_push(&refined, b)) { kp_boxvec_free(&refined); kp_boxvec_free(&boxes); return -1; }
    }
    kp_boxvec_free(&boxes);

    for (int i = 0; i < refined.len; i++) {
        kp_box_t b = refined.data[i];
        int bw = b.x1 - b.x0, bh = b.y1 - b.y0;
        double area_frac = (double)((int64_t)bw * (int64_t)bh) / (double)page_area;
        if (allow_sfx_pass && area_frac > 0.44) {
            kp_boxvec_t parts = {NULL, 0, 0};
            if (kp_xycut_mask(g, content_u8, dark_u8, W, H, b, &p3, 0, &parts) != 0) {
                kp_boxvec_free(&parts); kp_boxvec_free(&refined);
                return -1;
            }
            int valid = (parts.len >= 2 && parts.len <= 10);
            double min_pa = 0.08 * (double)((int64_t)bw * (int64_t)bh);
            for (int k = 0; k < parts.len && valid; k++) {
                kp_box_t p = parts.data[k];
                if ((double)((int64_t)(p.x1 - p.x0) * (int64_t)(p.y1 - p.y0)) < min_pa) valid = 0;
            }
            if (valid) {
                for (int k = 0; k < parts.len; k++) {
                    kp_box_t sp = parts.data[k];
                    kp_boxvec_t sub_p = {NULL, 0, 0};
                    if (kp_xycut_mask(g, content_u8, dark_u8, W, H, sp, &p3_sub, 0, &sub_p) != 0) {
                        kp_boxvec_free(&sub_p); kp_boxvec_free(&parts); kp_boxvec_free(&refined);
                        return -1;
                    }
                    int64_t sp_area = (int64_t)(sp.x1 - sp.x0) * (int64_t)(sp.y1 - sp.y0);
                    int s_valid = (sub_p.len >= 2 && sub_p.len <= 4);
                    for (int q = 0; q < sub_p.len && s_valid; q++) {
                        kp_box_t qb = sub_p.data[q];
                        if ((double)((int64_t)(qb.x1 - qb.x0) * (int64_t)(qb.y1 - qb.y0)) < 0.08 * (double)sp_area) s_valid = 0;
                    }
                    int ok = s_valid ? kp_boxvec_extend(out, &sub_p) : kp_boxvec_push(out, sp);
                    kp_boxvec_free(&sub_p);
                    if (!ok) { kp_boxvec_free(&parts); kp_boxvec_free(&refined); return -1; }
                }
                kp_boxvec_free(&parts);
                continue;
            }
            kp_boxvec_free(&parts);
        }

        if (area_frac > 0.48) {
            kp_boxvec_t cc_p = {NULL, 0, 0};
            if (kp_cc_split_box_vec(g, content_u8, W, H, b, page_area, rtl, &cc_p) != 0) {
                kp_boxvec_free(&cc_p); kp_boxvec_free(&refined);
                return -1;
            }
            if (cc_p.len >= 2
                && !kp_violates_ink_conservation(
                    g, W, content_u8 + (size_t)b.y0 * (size_t)W + (size_t)b.x0, W, bw, bh,
                    cc_p.data, cc_p.len, 255, page_area, 0.025, 400, b.x0, b.y0, KP_CRISP_INK_THR)) {
                int ok = kp_boxvec_extend(out, &cc_p);
                kp_boxvec_free(&cc_p);
                if (!ok) { kp_boxvec_free(&refined); return -1; }
                continue;
            }
            kp_boxvec_free(&cc_p);
        }

        if (!kp_boxvec_push(out, b)) { kp_boxvec_free(&refined); return -1; }
    }
    kp_boxvec_free(&refined);
    return 0;
}

/* =========================================================================
 * Black-Gutter & Gray-Gutter Flashback Detectors & Main detect_panels
 * ========================================================================= */

typedef struct {
    int valid;
    kp_box_t inner;
    int32_t perim_hist[256];
    int64_t perim_tot;
    int32_t outer_hist[256];
    int64_t outer_tot;
} kp_inner_rings_t;

static void kp_compute_inner_rings(const uint8_t *g, int W, int H, kp_inner_rings_t *r) {
    memset(r, 0, sizeof(*r));
    size_t np = (size_t)W * (size_t)H;
    uint8_t *m = (uint8_t *)malloc(np);
    if (!m) return;
    for (size_t i = 0; i < np; i++) m[i] = (g[i] < 230u) ? 1u : 0u;
    kp_box_t inn;
    int tr = kp_trim_box_u8(m, W, H, kp_mkbox(0, 0, W, H), &inn);
    free(m);
    if (tr <= 0) return;

    int iw = inn.x1 - inn.x0, ih = inn.y1 - inn.y0;
    uint8_t *sub = (uint8_t *)malloc((size_t)iw * (size_t)ih);
    if (!sub) return;
    for (int y = 0; y < ih; y++) {
        memcpy(sub + (size_t)y * (size_t)iw, g + (size_t)(inn.y0 + y) * (size_t)W + (size_t)inn.x0, (size_t)iw);
    }
    int t_p = kp_max_i(3, kp_round_half_even_d((double)kp_min_i(iw, ih) * 0.018));
    int outer_t = kp_max_i(2, kp_round_half_even_d(2.0 * kp_max_d(0.45, (double)kp_max_i(H, W) / KP_REF_PAGE_DIM)));
    r->inner = inn;
    r->perim_tot = kp_border_ring_hist(sub, iw, ih, 0, t_p, r->perim_hist);
    r->outer_tot = kp_border_ring_hist(sub, iw, ih, 0, outer_t, r->outer_hist);
    r->valid = 1;
    free(sub);
}

static int kp_try_black_gutter(
    const uint8_t *g, const uint8_t *dark_u8, int W, int H,
    const kp_inner_rings_t *rings,
    int is_dark_canvas, int rtl, int gh, int gv, int min_piece, int stop_w, int stop_h, int tol,
    kp_boxvec_t *out
) {
    if (!rings->valid) return 0;
    int page_area = W * H;
    int ix0 = rings->inner.x0, iy0 = rings->inner.y0, ix1 = rings->inner.x1, iy1 = rings->inner.y1;

    int64_t p_dark_cnt = 0, o_dark_cnt = 0;
    for (int v = 0; v < 52; v++) {
        p_dark_cnt += rings->perim_hist[v];
        o_dark_cnt += rings->outer_hist[v];
    }
    double perim_dark = (double)p_dark_cnt / (double)kp_max_i64(1, rings->perim_tot);
    double outer_dark = (double)o_dark_cnt / (double)kp_max_i64(1, rings->outer_tot);
    double eff_dark = kp_max_d(perim_dark, is_dark_canvas ? outer_dark : 0.0);
    if (eff_dark < 0.25 || kp_patch_frac_gt(g, W, iy0, iy1, ix0, ix1, 55u) < 0.14) return 0;

    const int32_t *med_h = (is_dark_canvas && o_dark_cnt > 0) ? rings->outer_hist : rings->perim_hist;
    int64_t med_tot = (is_dark_canvas && o_dark_cnt > 0) ? o_dark_cnt : p_dark_cnt;
    int black_thr = kp_max_i(28, kp_min_i(52, kp_round_half_even_d(kp_hist_percentile_d(med_h, 52, med_tot, 50.0)) + 20));

    size_t np = (size_t)W * (size_t)H;
    uint8_t *black_c = (uint8_t *)malloc(np);
    if (!black_c) return -1;
    for (size_t i = 0; i < np; i++) black_c[i] = (g[i] > (uint8_t)black_thr) ? 1u : 0u;
    strip_scanner_edge_lines_u8(black_c, W, H, 0);

    double noises[2] = {0.008, 0.042};
    int ghs[2] = {kp_max_i(3, gh), kp_max_i(6, gh)};
    int gvs[2] = {kp_max_i(4, gv), kp_max_i(6, gv)};
    int n_passes = (eff_dark >= 0.42) ? 2 : 1;
    int min_wh = kp_min_i(W, H);
    double min_dside = kp_max_d(24.0, (double)min_wh * 0.08);

    for (int pi = 0; pi < n_passes; pi++) {
        kp_xycut_spec_t spec = {
            rtl, noises[pi], ghs[pi], gvs[pi], kp_max_i(min_piece, (int)((double)min_wh * 0.11)),
            stop_w, stop_h, 6, 0, 0.35, 1, 0, 0, 0.25, -1
        };
        kp_boxvec_t dboxes = {NULL, 0, 0};
        if (kp_xycut_mask(g, black_c, dark_u8, W, H, rings->inner, &spec, 0, &dboxes) != 0) {
            kp_boxvec_free(&dboxes); free(black_c); return -1;
        }
        kp_boxvec_t dkeep = {NULL, 0, 0};
        kp_boxvec_t dorphans = {NULL, 0, 0};
        for (int i = 0; i < dboxes.len; i++) {
            kp_box_t b = dboxes.data[i];
            int bw = b.x1 - b.x0, bh = b.y1 - b.y0;
            int is_k = ((double)kp_min_i(bw, bh) >= min_dside && (double)((int64_t)bw * (int64_t)bh) >= 0.03 * (double)page_area);
            if (!kp_boxvec_push(is_k ? &dkeep : &dorphans, b)) {
                kp_boxvec_free(&dboxes); kp_boxvec_free(&dkeep); kp_boxvec_free(&dorphans); free(black_c); return -1;
            }
        }
        kp_boxvec_free(&dboxes);

        if (dkeep.len >= 2) {
            /* S34 p12 / Formal 1C: refine oversized Pass-1 rows (>34% area) when eff_dark >= 0.42 */
            if (noises[pi] < 0.02 && eff_dark >= 0.42) {
                kp_xycut_spec_t p2_b = {
                    rtl, 0.042, kp_max_i(6, gh), kp_max_i(6, gv), kp_max_i(min_piece, (int)((double)min_wh * 0.11)),
                    stop_w, stop_h, 3, 0, 0.35, 1, 0, 0, 0.25, -1
                };
                kp_boxvec_t ref_dk = {NULL, 0, 0};
                for (int i = 0; i < dkeep.len; i++) {
                    kp_box_t kb = dkeep.data[i];
                    int kbw = kb.x1 - kb.x0, kbh = kb.y1 - kb.y0;
                    if ((double)((int64_t)kbw * (int64_t)kbh) / (double)page_area > 0.34) {
                        kp_boxvec_t sub_p = {NULL, 0, 0};
                        kp_boxvec_t sub_k = {NULL, 0, 0};
                        if (kp_xycut_mask(g, black_c, dark_u8, W, H, kb, &p2_b, 0, &sub_p) != 0) {
                            kp_boxvec_free(&sub_p); kp_boxvec_free(&sub_k); kp_boxvec_free(&ref_dk);
                            kp_boxvec_free(&dkeep); kp_boxvec_free(&dorphans); free(black_c);
                            return -1;
                        }
                        for (int q = 0; q < sub_p.len; q++) {
                            kp_box_t p = sub_p.data[q];
                            int pw = p.x1 - p.x0, ph = p.y1 - p.y0;
                            if ((double)kp_min_i(pw, ph) >= min_dside && (double)((int64_t)pw * (int64_t)ph) >= 0.03 * (double)page_area) {
                                if (!kp_boxvec_push(&sub_k, p)) {
                                    kp_boxvec_free(&sub_p); kp_boxvec_free(&sub_k); kp_boxvec_free(&ref_dk);
                                    kp_boxvec_free(&dkeep); kp_boxvec_free(&dorphans); free(black_c);
                                    return -1;
                                }
                            }
                        }
                        kp_boxvec_free(&sub_p);
                        if (sub_k.len >= 2 && sub_k.len <= 6
                            && !kp_violates_ink_conservation(
                                g, W, black_c + (size_t)kb.y0 * (size_t)W + (size_t)kb.x0, W, kbw, kbh,
                                sub_k.data, sub_k.len, 0, page_area, 0.028, 400, kb.x0, kb.y0, KP_CRISP_INK_THR)) {
                            int ok = kp_boxvec_extend(&ref_dk, &sub_k);
                            kp_boxvec_free(&sub_k);
                            if (!ok) {
                                kp_boxvec_free(&ref_dk); kp_boxvec_free(&dkeep); kp_boxvec_free(&dorphans); free(black_c);
                                return -1;
                            }
                            continue;
                        }
                        kp_boxvec_free(&sub_k);
                    }
                    if (!kp_boxvec_push(&ref_dk, kb)) {
                        kp_boxvec_free(&ref_dk); kp_boxvec_free(&dkeep); kp_boxvec_free(&dorphans); free(black_c);
                        return -1;
                    }
                }
                kp_boxvec_free(&dkeep);
                dkeep = ref_dk;
            }
            kp_absorb_nearby_orphans(black_c, W, H, dkeep.data, dkeep.len, dorphans.data, dorphans.len);
            int bright_panels = 0;
            uint8_t br_thr = (uint8_t)kp_max_i(35, black_thr + 5);
            for (int i = 0; i < dkeep.len; i++) {
                kp_box_t b = dkeep.data[i];
                int64_t s_v = 0, s_b = 0;
                int64_t area = (int64_t)(b.x1 - b.x0) * (int64_t)(b.y1 - b.y0);
                for (int r = b.y0; r < b.y1; r++) {
                    const uint8_t *grow = g + (size_t)r * (size_t)W;
                    for (int c = b.x0; c < b.x1; c++) {
                        s_v += grow[c];
                        s_b += (grow[c] > br_thr);
                    }
                }
                if ((double)s_v / (double)area >= 95.0 && (double)s_b / (double)area >= 0.55) bright_panels++;
            }
            if (bright_panels >= 2
                && !kp_violates_ink_conservation(
                    g, W, black_c + (size_t)iy0 * (size_t)W + (size_t)ix0, W, ix1 - ix0, iy1 - iy0,
                    dkeep.data, dkeep.len, 0, page_area, 0.028, 400, ix0, iy0, KP_CRISP_INK_THR)) {
                kp_boxvec_free(&dorphans);
                free(black_c);
                if (!kp_order_boxvec(&dkeep, rtl, tol)) { kp_boxvec_free(&dkeep); return -1; }
                *out = dkeep;
                return 1;
            }
        }
        kp_boxvec_free(&dkeep);
        kp_boxvec_free(&dorphans);
    }
    free(black_c);
    return 0;
}

static int kp_try_gray_gutter(
    const uint8_t *g, const uint8_t *dark_u8, int W, int H,
    const kp_inner_rings_t *rings,
    int rtl, int gh, int gv, int min_piece, int stop_w, int stop_h, int tol,
    kp_boxvec_t *out
) {
    if (!rings->valid) return 0;
    int32_t omid_hist[256];
    memset(omid_hist, 0, sizeof(omid_hist));
    int64_t omid_cnt = 0, pmid_cnt = 0;
    for (int v = 110; v <= 215; v++) {
        omid_hist[v] = rings->outer_hist[v];
        omid_cnt += rings->outer_hist[v];
        pmid_cnt += rings->perim_hist[v];
    }
    if ((double)omid_cnt < 0.35 * (double)rings->outer_tot || (double)pmid_cnt < 0.30 * (double)rings->perim_tot) {
        return 0;
    }
    int gtone = kp_round_half_even_d(kp_hist_percentile_d(omid_hist, 256, omid_cnt, 50.0));
    int64_t near_cnt = 0;
    for (int v = kp_max_i(0, gtone - 22); v <= kp_min_i(255, gtone + 22); v++) near_cnt += rings->outer_hist[v];
    if ((double)near_cnt / (double)kp_max_i64(1, rings->outer_tot) < 0.62) return 0;

    double sum1 = 0.0, sum2 = 0.0;
    for (int v = 110; v <= 215; v++) {
        double c = (double)omid_hist[v];
        sum1 += c * (double)v;
        sum2 += c * (double)v * (double)v;
    }
    double mean = sum1 / (double)omid_cnt;
    double var = kp_max_d(0.0, sum2 / (double)omid_cnt - mean * mean);
    if (kp_sqrt_d(var) > 20.0) return 0;

    size_t np = (size_t)W * (size_t)H;
    uint8_t *gray_c = (uint8_t *)malloc(np);
    if (!gray_c) return -1;
    int64_t c_cnt = 0;
    for (size_t i = 0; i < np; i++) {
        int v = (int)g[i];
        int is_gut = (kp_abs_i(v - gtone) <= 24 || v >= 242);
        gray_c[i] = is_gut ? (uint8_t)0u : (uint8_t)1u;
        c_cnt += (!is_gut);
    }
    if ((double)c_cnt / (double)np < 0.12) { free(gray_c); return 0; }

    int gray_dark_thr = kp_min_i(KP_DARK_BORDER_THR, kp_max_i(45, gtone - 28));
    uint8_t *gray_dark_own = NULL;
    const uint8_t *gray_dark_u8 = dark_u8;
    if (gray_dark_thr < KP_DARK_BORDER_THR) {
        gray_dark_own = (uint8_t *)malloc(np);
        if (!gray_dark_own) { free(gray_c); return -1; }
        for (size_t i = 0; i < np; i++) gray_dark_own[i] = (g[i] < (uint8_t)gray_dark_thr) ? 1u : 0u;
        gray_dark_u8 = gray_dark_own;
    }
    int gray_crisp_thr = kp_min_i(KP_CRISP_INK_THR, gray_dark_thr);

    kp_boxvec_t gboxes = {NULL, 0, 0};
    int rc = kp_run_three_pass(
        g, gray_c, gray_dark_u8, W, H, rings->inner,
        rtl, gh, gv, min_piece, stop_w, stop_h, 1, 0, 0, gtone, &gboxes
    );
    free(gray_dark_own);
    if (rc != 0) { kp_boxvec_free(&gboxes); free(gray_c); return -1; }

    kp_boxvec_t gres = {NULL, 0, 0};
    int vr = kp_validate_panel_set(g, gray_c, W, H, &gboxes, 255, rtl, tol, gray_crisp_thr, gray_dark_thr, &gres);
    kp_boxvec_free(&gboxes);
    free(gray_c);
    if (vr <= 0) { kp_boxvec_free(&gres); return vr; }

    uint8_t *crisp_m = (uint8_t *)malloc(np);
    if (!crisp_m) { kp_boxvec_free(&gres); return -1; }
    for (size_t i = 0; i < np; i++) crisp_m[i] = (g[i] < (uint8_t)gray_crisp_thr) ? 1u : 0u;
    double df = kp_dropped_ink_fraction(crisp_m, W, H, &gres);
    free(crisp_m);
    if (df <= 0.022) {
        *out = gres;
        return 1;
    }
    kp_boxvec_free(&gres);
    return 0;
}

static int kp_detect_panels_vec(
    const uint8_t *g, int W, int H, int rtl, int target_w, int target_h,
    kp_boxvec_t *out, int *out_bg_val
) {
    if (W < 64 || H < 64) {
        *out_bg_val = infer_canvas_bg_u8(g, W, H);
        return kp_boxvec_push(out, kp_mkbox(0, 0, W, H)) ? 0 : -1;
    }
    int gh = kp_min_i(3, kp_max_i(2, kp_round_half_even_d((double)H * 0.0020)));
    int gv = 3;
    int min_piece = kp_max_i(18, kp_round_half_even_d((double)kp_min_i(W, H) * 0.10));
    int stop_w = (int)((double)W * 0.60);
    int stop_h = (int)((double)H * 0.36);
    int tol = kp_max_i(6, kp_round_half_even_d(0.012 * (double)kp_max_i(W, H)));
    double base_scale = kp_min_d((double)target_w / (double)W, (double)target_h / (double)H);

    size_t np = (size_t)W * (size_t)H;
    uint8_t *dark_u8 = (uint8_t *)malloc(np);
    if (!dark_u8) return -1;
    for (size_t i = 0; i < np; i++) dark_u8[i] = (g[i] < KP_DARK_BORDER_THR) ? 1u : 0u;

    kp_inner_rings_t rings;
    int rings_computed = 0;
    int is_dark_canvas = (infer_canvas_bg_u8(g, W, H) == 0);

    /* 1) Dark-canvas black-gutter priority */
    if (is_dark_canvas) {
        kp_compute_inner_rings(g, W, H, &rings);
        rings_computed = 1;
        kp_boxvec_t dark_first = {NULL, 0, 0};
        int dr = kp_try_black_gutter(g, dark_u8, W, H, &rings, 1, rtl, gh, gv, min_piece, stop_w, stop_h, tol, &dark_first);
        if (dr < 0) { free(dark_u8); return -1; }
        if (dr == 1) {
            free(dark_u8);
            *out = dark_first;
            *out_bg_val = 0;
            return 0;
        }
    }

    /* 2) White-gutter 3-pass XY-cut + 8-CC + dark-column subsplit */
    kp_boxvec_t white_res = {NULL, 0, 0};
    int has_white = 0;
    {
        uint8_t *white_c = (uint8_t *)malloc(np);
        if (!white_c) { free(dark_u8); return -1; }
        for (size_t i = 0; i < np; i++) {
            white_c[i] = (g[i] < KP_WHITE_CONTENT_THR) ? 1u : 0u;
        }
        strip_scanner_edge_lines_u8(white_c, W, H, 0);
        int64_t wc_sum = 0;
        for (size_t i = 0; i < np; i++) wc_sum += white_c[i];
        if ((double)wc_sum / (double)np >= 0.030) {
            kp_boxvec_t wboxes = {NULL, 0, 0};
            int r3 = kp_run_three_pass(
                g, white_c, dark_u8, W, H, kp_mkbox(0, 0, W, H),
                rtl, gh, gv, min_piece, stop_w, stop_h, 1, 1, 1, -1, &wboxes
            );
            if (r3 != 0) { kp_boxvec_free(&wboxes); free(white_c); free(dark_u8); return -1; }
            int vr = kp_validate_panel_set(g, white_c, W, H, &wboxes, 255, rtl, tol, KP_CRISP_INK_THR, KP_DARK_BORDER_THR, &white_res);
            kp_boxvec_free(&wboxes);
            if (vr < 0) { free(white_c); free(dark_u8); return -1; }
            if (vr == 1) {
                has_white = 1;
                kp_boxvec_t exp_v = {NULL, 0, 0};
                int changed = 0;
                for (int i = 0; i < white_res.len; i++) {
                    int prev_n = exp_v.len;
                    if (kp_subsplit_dark_column(g, dark_u8, W, H, white_res.data[i], rtl, gh, gv, &exp_v) != 0) {
                        kp_boxvec_free(&exp_v); kp_boxvec_free(&white_res); free(white_c); free(dark_u8);
                        return -1;
                    }
                    if (exp_v.len - prev_n > 1) changed = 1;
                }
                if (changed) {
                    if (!kp_order_boxvec(&exp_v, rtl, tol)) {
                        kp_boxvec_free(&exp_v); kp_boxvec_free(&white_res); free(white_c); free(dark_u8);
                        return -1;
                    }
                    kp_boxvec_free(&white_res);
                    white_res = exp_v;
                } else {
                    kp_boxvec_free(&exp_v);
                }
            }
        }
        free(white_c);
    }

    if (has_white && white_res.len >= 3 && kp_max_solo_mag(&white_res, target_w, target_h, base_scale) > 1.25) {
        free(dark_u8);
        *out = white_res;
        *out_bg_val = 255;
        return 0;
    }

    /* 3) Black-gutter (non-dark outer border) & gray-gutter flashback pages */
    if (!rings_computed) {
        kp_compute_inner_rings(g, W, H, &rings);
        rings_computed = 1;
    }
    if (!has_white && !is_dark_canvas) {
        kp_boxvec_t dark_res = {NULL, 0, 0};
        int dr = kp_try_black_gutter(g, dark_u8, W, H, &rings, 0, rtl, gh, gv, min_piece, stop_w, stop_h, tol, &dark_res);
        if (dr < 0) { kp_boxvec_free(&white_res); free(dark_u8); return -1; }
        if (dr == 1) {
            kp_boxvec_free(&white_res);
            free(dark_u8);
            *out = dark_res;
            *out_bg_val = 0;
            return 0;
        }
    }

    kp_boxvec_t gres = {NULL, 0, 0};
    int gr = kp_try_gray_gutter(g, dark_u8, W, H, &rings, rtl, gh, gv, min_piece, stop_w, stop_h, tol, &gres);
    free(dark_u8);
    if (gr < 0) { kp_boxvec_free(&white_res); return -1; }
    if (gr == 1 && (!has_white
                    || (gres.len > white_res.len
                        && kp_max_solo_mag(&gres, target_w, target_h, base_scale)
                           > kp_max_solo_mag(&white_res, target_w, target_h, base_scale) + 0.15))) {
        kp_boxvec_free(&white_res);
        *out = gres;
        *out_bg_val = 255;
        return 0;
    }
    kp_boxvec_free(&gres);

    if (has_white) {
        *out = white_res;
        *out_bg_val = 255;
        return 0;
    }

    int bg_w = infer_canvas_bg_u8(g, W, H);
    *out_bg_val = bg_w;
    if ((double)H > (double)W * KP_WEBTOON_ASPECT_RATIO) {
        return kp_suri_vertical_strips_vec(g, W, H, target_w, target_h, bg_w, out);
    }
    return kp_boxvec_push(out, kp_mkbox(0, 0, W, H)) ? 0 : -1;
}

KP_API int kp_detect_panels_u8(
    const uint8_t *g,
    int w,
    int h,
    int rtl,
    int target_w,
    int target_h,
    int *out_boxes4,
    int max_boxes,
    int *out_bg_val
) {
    if (!g || !valid_dims(w, h) || target_w <= 0 || target_h <= 0 || max_boxes < 0 || (max_boxes > 0 && !out_boxes4)) {
        return -1;
    }
    kp_boxvec_t v = {NULL, 0, 0};
    int bg = 255;
    if (kp_detect_panels_vec(g, w, h, rtl, target_w, target_h, &v, &bg) != 0) {
        kp_boxvec_free(&v);
        return -1;
    }
    if (out_bg_val) *out_bg_val = bg;
    int n = v.len;
    int cn = kp_min_i(n, max_boxes);
    for (int i = 0; i < cn; i++) {
        out_boxes4[i * 4 + 0] = v.data[i].x0;
        out_boxes4[i * 4 + 1] = v.data[i].y0;
        out_boxes4[i * 4 + 2] = v.data[i].x1;
        out_boxes4[i * 4 + 3] = v.data[i].y1;
    }
    kp_boxvec_free(&v);
    return n;
}

/* =========================================================================
 * Sparse-Radon Diagonal Gutter Polygon Masking
 * ========================================================================= */

typedef struct {
    float score;
    int deg;
    int yc_d;
    int orig;
} kp_radon_cand_t;

static void kp_sort_radon_cands(kp_radon_cand_t *arr, int n) {
    /* Deterministic stable descending sort by score (tie-break: original order) */
    for (int i = 1; i < n; i++) {
        kp_radon_cand_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && (arr[j].score < key.score || (arr[j].score == key.score && arr[j].orig > key.orig))) {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

static int kp_tight_bbox_in_poly(
    const uint8_t *g, int W, int H,
    const double *poly_xy, int n_poly, int bg_val, kp_box_t *out_box
) {
    if (n_poly < 3) return 0;
    double min_x = poly_xy[0], max_x = poly_xy[0];
    double min_y = poly_xy[1], max_y = poly_xy[1];
    for (int i = 1; i < n_poly; i++) {
        double px = poly_xy[i * 2], py = poly_xy[i * 2 + 1];
        if (px < min_x) min_x = px;
        if (px > max_x) max_x = px;
        if (py < min_y) min_y = py;
        if (py > max_y) max_y = py;
    }
    int px0 = kp_max_i(0, kp_min_i(W - 1, (int)kp_floor_d(min_x)));
    int py0 = kp_max_i(0, kp_min_i(H - 1, (int)kp_floor_d(min_y)));
    int px1 = kp_max_i(px0 + 1, kp_min_i(W, (int)kp_ceil_d(max_x)));
    int py1 = kp_max_i(py0 + 1, kp_min_i(H, (int)kp_ceil_d(max_y)));
    int bw = px1 - px0, bh = py1 - py0;
    if (bw < 2 || bh < 2) return 0;

    uint8_t *pm = (uint8_t *)malloc((size_t)bw * (size_t)bh);
    if (!pm) return -1;
    if (kp_rasterize_poly_u8(poly_xy, n_poly, px0, py0, bw, bh, pm) != 0) { free(pm); return -1; }

    int fx0 = bw, fy0 = bh, fx1 = 0, fy1 = 0;
    for (int r = 0; r < bh; r++) {
        const uint8_t *prow = pm + (size_t)r * (size_t)bw;
        const uint8_t *grow = g + (size_t)(py0 + r) * (size_t)W + (size_t)px0;
        for (int c = 0; c < bw; c++) {
            if (!prow[c]) continue;
            int is_ink = (bg_val == 255) ? (grow[c] < KP_WHITE_CONTENT_THR) : (grow[c] > 28u);
            if (is_ink) {
                if (c < fx0) fx0 = c;
                if (c + 1 > fx1) fx1 = c + 1;
                if (r < fy0) fy0 = r;
                if (r + 1 > fy1) fy1 = r + 1;
            }
        }
    }
    free(pm);
    if (fx1 <= fx0 || fy1 <= fy0) return 0;
    *out_box = kp_mkbox(px0 + fx0, py0 + fy0, px0 + fx1, py0 + fy1);
    return 1;
}

KP_API int kp_find_best_diagonal_cut_u8(
    const uint8_t *g,
    int img_w,
    int img_h,
    const int *box4,
    const double *poly_xy,
    int n_poly,
    int bg_val,
    double *out_pa_xy,
    int *out_na,
    double *out_pb_xy,
    int *out_nb,
    int max_pts,
    int *out_fam
) {
    if (!g || !box4 || !poly_xy || n_poly < 3 || !out_pa_xy || !out_na || !out_pb_xy || !out_nb
        || max_pts < 3 || !valid_dims(img_w, img_h)) {
        return -1;
    }
    *out_na = 0;
    *out_nb = 0;
    if (out_fam) *out_fam = 0;

    int x0 = box4[0], y0 = box4[1], x1 = box4[2], y1 = box4[3];
    if (x0 < 0 || y0 < 0 || x1 > img_w || y1 > img_h || x1 <= x0 || y1 <= y0) return 0;
    int bw = x1 - x0, bh = y1 - y0;
    double dpi_scale = kp_max_d(0.45, (double)kp_max_i(img_h, img_w) / KP_REF_PAGE_DIM);
    int min_diag_dim = kp_max_i(48, kp_round_half_even_d(0.10 * (double)kp_max_i(img_h, img_w)));
    if (bw < min_diag_dim || bh < min_diag_dim) return 0;

    int is_white_bg = (bg_val == 255);
    double gut_ratio = is_white_bg
        ? kp_patch_frac_ge(g, img_w, y0, y1, x0, x1, 215u)
        : kp_patch_frac_le(g, img_w, y0, y1, x0, x1, 28u);
    if (gut_ratio < 0.005) return 0;

    int is_full_rect = (
        n_poly == 4
        && kp_abs_d(poly_xy[0] - (double)x0) <= 0.5 && kp_abs_d(poly_xy[1] - (double)y0) <= 0.5
        && kp_abs_d(poly_xy[2] - (double)x1) <= 0.5 && kp_abs_d(poly_xy[3] - (double)y0) <= 0.5
        && kp_abs_d(poly_xy[4] - (double)x1) <= 0.5 && kp_abs_d(poly_xy[5] - (double)y1) <= 0.5
        && kp_abs_d(poly_xy[6] - (double)x0) <= 0.5 && kp_abs_d(poly_xy[7] - (double)y1) <= 0.5
    );

    int ds = kp_max_i(2, kp_min_i(4, kp_min_i(bw, bh) / 160));
    int sw = bw / ds, sh = bh / ds;
    if (sw < 28 || sh < 28) return 0;

    uint8_t *sub = (uint8_t *)malloc((size_t)bw * (size_t)bh);
    uint8_t *gut_ds = (uint8_t *)malloc((size_t)sw * (size_t)sh);
    uint8_t *pmask = NULL;
    uint8_t *pm_ds = NULL;
    if (!sub || !gut_ds) { free(sub); free(gut_ds); return -1; }
    for (int r = 0; r < bh; r++) {
        memcpy(sub + (size_t)r * (size_t)bw, g + (size_t)(y0 + r) * (size_t)img_w + (size_t)x0, (size_t)bw);
    }
    if (radon_downsample_u8(sub, bw, bw, bh, ds, is_white_bg, gut_ds) != 0) {
        free(sub); free(gut_ds); return -1;
    }

    if (!is_full_rect) {
        pmask = (uint8_t *)malloc((size_t)bw * (size_t)bh);
        pm_ds = (uint8_t *)calloc((size_t)sw * (size_t)sh, 1u);
        if (!pmask || !pm_ds) { free(sub); free(gut_ds); free(pmask); free(pm_ds); return -1; }
        kp_rasterize_poly_u8(poly_xy, n_poly, x0, y0, bw, bh, pmask);
        for (int r = 0; r < sh; r++) {
            for (int c = 0; c < sw; c++) {
                uint8_t hit = 0;
                for (int dr = 0; dr < ds && !hit; dr++) {
                    const uint8_t *prow = pmask + (size_t)(r * ds + dr) * (size_t)bw + (size_t)(c * ds);
                    for (int dc = 0; dc < ds; dc++) if (prow[dc]) { hit = 1; break; }
                }
                pm_ds[(size_t)r * (size_t)sw + (size_t)c] = hit;
            }
        }
    }

    int coarse_degs[110];
    float tan_degs[110];
    int n_degs = 0;
    for (int d = -58; d <= -4; d++) {
        coarse_degs[n_degs] = d;
        tan_degs[n_degs] = (float)kp_tan_d((double)d * (KP_PI / 180.0));
        n_degs++;
    }
    for (int d = 4; d <= 58; d++) {
        coarse_degs[n_degs] = d;
        tan_degs[n_degs] = (float)kp_tan_d((double)d * (KP_PI / 180.0));
        n_degs++;
    }

    const int max_radon_out = 1760;
    float *r_sc = (float *)malloc((size_t)max_radon_out * sizeof(float));
    int *r_di = (int *)malloc((size_t)max_radon_out * sizeof(int));
    int *r_yc = (int *)malloc((size_t)max_radon_out * sizeof(int));
    kp_radon_cand_t *rcands = (kp_radon_cand_t *)malloc((size_t)max_radon_out * sizeof(kp_radon_cand_t));
    uint8_t *ma_buf = (uint8_t *)malloc((size_t)bw * (size_t)bh);
    uint8_t *mb_buf = (uint8_t *)malloc((size_t)bw * (size_t)bh);
    if (!r_sc || !r_di || !r_yc || !rcands || !ma_buf || !mb_buf) {
        free(r_sc); free(r_di); free(r_yc); free(rcands); free(ma_buf); free(mb_buf);
        free(sub); free(gut_ds); free(pmask); free(pm_ds);
        return -1;
    }

    int has_best = 0;
    double best_score = -1e30;
    double best_pa[64], best_pb[64];
    int best_na = 0, best_nb = 0, best_fam = 0;

    for (int fam = 0; fam < 2; fam++) {
        int W_d = (fam == 0) ? sw : sh;
        int H_d = (fam == 0) ? sh : sw;
        uint8_t *gd_t = NULL;
        uint8_t *md_t = NULL;
        const uint8_t *gd = gut_ds;
        const uint8_t *md = pm_ds;
        if (fam == 1) {
            gd_t = (uint8_t *)malloc((size_t)W_d * (size_t)H_d);
            if (!gd_t) { has_best = -1; break; }
            for (int r = 0; r < sh; r++) {
                for (int c = 0; c < sw; c++) gd_t[(size_t)c * (size_t)sh + (size_t)r] = gut_ds[(size_t)r * (size_t)sw + (size_t)c];
            }
            gd = gd_t;
            if (pm_ds) {
                md_t = (uint8_t *)malloc((size_t)W_d * (size_t)H_d);
                if (!md_t) { free(gd_t); has_best = -1; break; }
                for (int r = 0; r < sh; r++) {
                    for (int c = 0; c < sw; c++) md_t[(size_t)c * (size_t)sh + (size_t)r] = pm_ds[(size_t)r * (size_t)sw + (size_t)c];
                }
                md = md_t;
            }
        }

        int y_lo = (int)(0.14 * (double)H_d);
        int y_hi = (int)(0.86 * (double)H_d);
        if (y_hi <= y_lo) { free(gd_t); free(md_t); continue; }

        int min_span = kp_max_i(20, kp_min_i((int)(0.62 * (double)W_d), (int)(0.75 * (double)H_d)));
        int min_votes = (int)(0.84 * (double)min_span);
        int max_rw = kp_max_i(18, (int)(0.16 * (double)H_d));
        int nc = radon_coarse_u8(gd, md, W_d, H_d, tan_degs, n_degs, y_lo, y_hi, min_span, min_votes, max_rw, r_sc, r_di, r_yc, max_radon_out);
        free(gd_t); free(md_t);
        if (nc <= 0) continue;

        for (int i = 0; i < nc; i++) {
            rcands[i].score = r_sc[i];
            rcands[i].deg = coarse_degs[r_di[i]];
            rcands[i].yc_d = r_yc[i];
            rcands[i].orig = i;
        }
        kp_sort_radon_cands(rcands, nc);

        int pk_deg[10], pk_yc[10], n_pk = 0;
        for (int i = 0; i < nc && n_pk < 10; i++) {
            int ok = 1;
            for (int p = 0; p < n_pk; p++) {
                if (kp_abs_i(rcands[i].deg - pk_deg[p]) < 4 && kp_abs_i(rcands[i].yc_d - pk_yc[p]) < 8) {
                    ok = 0;
                    break;
                }
            }
            if (ok) {
                pk_deg[n_pk] = rcands[i].deg;
                pk_yc[n_pk] = rcands[i].yc_d;
                n_pk++;
            }
        }

        int Hf = (fam == 0) ? bh : bw;
        int Wf = (fam == 0) ? bw : bh;
        int img_row_stride = (fam == 0) ? bw : 1;
        int img_col_stride = (fam == 0) ? 1 : bw;
        double cxf = (double)(Wf - 1) * 0.5;
        int *xs_in = (int *)malloc((size_t)Wf * sizeof(int));
        int *y_in = (int *)malloc((size_t)Wf * sizeof(int));
        if (!xs_in || !y_in) { free(xs_in); free(y_in); has_best = -1; break; }

        static const double d_degs[5] = {-1.5, -0.75, 0.0, 0.75, 1.5};

        for (int pki = 0; pki < n_pk; pki++) {
            int deg0 = pk_deg[pki];
            int yc0 = kp_round_half_even_d(((double)pk_yc[pki] + 0.5) * (double)ds);

            int has_bs = 0;
            double bs_loc = -1e30, bs_gut_frac = 0.0, bs_m = 0.0, bs_inv_cos = 1.0;
            int bs_yc = yc0, bs_mid_r = 0, bs_gs = 0, bs_ge = 0, bs_L_in = 0, bs_n_rows = 0;
            uint8_t *bs_strip = NULL;

            for (int di = 0; di < 5; di++) {
                double deg_f = (double)deg0 + d_degs[di];
                double adeg = kp_abs_d(deg_f);
                if (adeg < 3.5 || adeg > 58.0) continue;
                double m = kp_tan_d(deg_f * (KP_PI / 180.0));
                double inv_cos = kp_hypot_d(1.0, m);

                int L_in = 0;
                for (int x = 0; x < Wf; x++) {
                    int yl = kp_round_half_even_d((double)yc0 + m * ((double)x - cxf));
                    if (yl < 0 || yl >= Hf) continue;
                    if (pmask) {
                        int pr = (fam == 0) ? yl : x;
                        int pc = (fam == 0) ? x : yl;
                        if (!pmask[(size_t)pr * (size_t)bw + (size_t)pc]) continue;
                    }
                    xs_in[L_in] = x;
                    y_in[L_in] = yl;
                    L_in++;
                }
                double geom_chord = kp_min_d((double)Wf, (double)Hf / kp_max_d(1e-3, kp_abs_d(m)));
                int min_L = kp_max_i(48, kp_max_i((int)(0.65 * geom_chord), (int)(0.32 * (double)Wf)));
                if (L_in < min_L) continue;

                int half_s = (int)kp_ceil_d(kp_max_d(44.0, 3.0 * (double)ds) * inv_cos);
                int n_rows = 2 * half_s + 1;
                uint8_t *strip = (uint8_t *)malloc((size_t)n_rows * (size_t)L_in);
                float *row_gut = (float *)malloc((size_t)n_rows * sizeof(float));
                uint8_t *rg_mask = (uint8_t *)malloc((size_t)n_rows);
                int *rruns = (int *)malloc((size_t)(n_rows / 2 + 4) * 2u * sizeof(int));
                if (!strip || !row_gut || !rg_mask || !rruns) {
                    free(strip); free(row_gut); free(rg_mask); free(rruns);
                    continue;
                }
                if (radon_sample_strip_u8(sub, img_row_stride, img_col_stride, Wf, Hf, xs_in, y_in, L_in, half_s, is_white_bg, strip, row_gut) != 0) {
                    free(strip); free(row_gut); free(rg_mask); free(rruns);
                    continue;
                }

                float min_row_gut = is_white_bg ? 0.86f : 0.90f;
                for (int r = 0; r < n_rows; r++) rg_mask[r] = (row_gut[r] >= min_row_gut) ? 1u : 0u;
                int nrr = kp_find_runs_u8(rg_mask, n_rows, 4, rruns, n_rows / 2 + 4);
                if (nrr > n_rows / 2 + 4) nrr = n_rows / 2 + 4;
                free(rg_mask);

                int gs = -1, ge = -1, best_rlen = -1;
                double max_off = (double)kp_max_i(18, 3 * ds + 6) * inv_cos;
                for (int ri = 0; ri < nrr; ri++) {
                    int rs_r = rruns[ri * 2], re_r = rruns[ri * 2 + 1];
                    if (kp_abs_d(0.5 * (double)(rs_r + re_r) - (double)half_s) <= max_off) {
                        if (re_r - rs_r > best_rlen) {
                            best_rlen = re_r - rs_r;
                            gs = rs_r; ge = re_r;
                        }
                    }
                }
                free(rruns);
                if (gs < 0) { free(strip); free(row_gut); continue; }

                double gut_w_perp = (double)(ge - gs) / inv_cos;
                double min_gut_w = kp_max_d(2.5, 4.5 * kp_min_d(1.0, (double)kp_min_i(bw, bh) / 800.0));
                if (gut_w_perp < min_gut_w || gut_w_perp > kp_max_d(36.0, 0.08 * (double)kp_min_i(bw, bh))) {
                    free(strip); free(row_gut); continue;
                }
                if (adeg < 5.5 && kp_abs_d(m) * (double)L_in < kp_max_d(36.0, 2.5 * gut_w_perp)) {
                    free(strip); free(row_gut); continue;
                }

                double gut_sum = 0.0;
                for (int r = gs; r < ge; r++) gut_sum += (double)row_gut[r];
                double gut_frac = gut_sum / (double)(ge - gs);
                free(row_gut);

                double b_score = 0.0;
                if (is_white_bg) {
                    int search_b = kp_max_i(8, kp_round_half_even_d(12.0 * inv_cos));
                    double up_m = 0.0, dn_m = 0.0;
                    int ur0 = kp_max_i(0, gs - search_b);
                    for (int r = ur0; r < gs; r++) {
                        double f = kp_patch_frac_lt(strip, L_in, r, r + 1, 0, L_in, 150u);
                        if (f > up_m) up_m = f;
                    }
                    int dr1 = kp_min_i(n_rows, ge + search_b);
                    for (int r = ge; r < dr1; r++) {
                        double f = kp_patch_frac_lt(strip, L_in, r, r + 1, 0, L_in, 150u);
                        if (f > dn_m) dn_m = f;
                    }
                    b_score = up_m + dn_m;
                }

                double loc_score = 0.05 * kp_min_d(gut_w_perp, 40.0) + gut_frac + 0.6 * b_score;
                if (!has_bs || loc_score > bs_loc) {
                    free(bs_strip);
                    bs_strip = strip;
                    has_bs = 1;
                    bs_loc = loc_score;
                    bs_gut_frac = gut_frac;
                    bs_m = m;
                    bs_inv_cos = inv_cos;
                    bs_yc = yc0;
                    bs_mid_r = half_s;
                    bs_gs = gs;
                    bs_ge = ge;
                    bs_L_in = L_in;
                    bs_n_rows = n_rows;
                } else {
                    free(strip);
                }
            }

            if (!has_bs || !bs_strip) { free(bs_strip); continue; }

            /* Flank border & width-parallelism verification */
            int search_b = kp_max_i(8, kp_round_half_even_d(12.0 * bs_inv_cos));
            int ur0 = kp_max_i(0, bs_gs - search_b), ur1 = bs_gs;
            int dr0 = bs_ge, dr1 = kp_min_i(bs_n_rows, bs_ge + search_b);
            int flank_ok = 1;
            if (is_white_bg) {
                uint8_t *lbuf = (uint8_t *)malloc((size_t)bs_L_in);
                if (!lbuf) { free(bs_strip); continue; }
                int has_up = 0, has_dn = 0;
                for (int r = ur0; r < ur1 && !has_up; r++) {
                    const uint8_t *row = bs_strip + (size_t)r * (size_t)bs_L_in;
                    for (int c = 0; c < bs_L_in; c++) lbuf[c] = (row[c] < 150u) ? 1u : 0u;
                    if (kp_line_is_continuous_border_u8(lbuf, bs_L_in, 0.45)) has_up = 1;
                }
                for (int r = dr0; r < dr1 && !has_dn; r++) {
                    const uint8_t *row = bs_strip + (size_t)r * (size_t)bs_L_in;
                    for (int c = 0; c < bs_L_in; c++) lbuf[c] = (row[c] < 150u) ? 1u : 0u;
                    if (kp_line_is_continuous_border_u8(lbuf, bs_L_in, 0.45)) has_dn = 1;
                }
                free(lbuf);
                if (!(has_up && has_dn)) flank_ok = 0;

                int t3 = bs_L_in / 3;
                if (flank_ok && t3 >= kp_max_i(12, kp_round_half_even_d(24.0 * dpi_scale))) {
                    int thirds[3][2] = {{0, t3}, {t3, bs_L_in - t3}, {bs_L_in - t3, bs_L_in}};
                    double fws[3];
                    int n_fw = 0;
                    for (int ti = 0; ti < 3; ti++) {
                        int a_t = thirds[ti][0], b_t = thirds[ti][1];
                        if (b_t <= a_t || ur1 <= ur0 || dr1 <= dr0) continue;
                        double umax = 0.0, dmax = 0.0;
                        for (int r = ur0; r < ur1; r++) {
                            double f = kp_patch_frac_lt(bs_strip, bs_L_in, r, r + 1, a_t, b_t, 150u);
                            if (f > umax) umax = f;
                        }
                        for (int r = dr0; r < dr1; r++) {
                            double f = kp_patch_frac_lt(bs_strip, bs_L_in, r, r + 1, a_t, b_t, 150u);
                            if (f > dmax) dmax = f;
                        }
                        if (umax < 0.30 || dmax < 0.30) continue;
                        int s_t = bs_gs, e_t = bs_ge;
                        while (s_t > 0 && kp_patch_frac_ge(bs_strip, bs_L_in, s_t - 1, s_t, a_t, b_t, 212u) >= 0.80) s_t--;
                        while (e_t < bs_n_rows && kp_patch_frac_ge(bs_strip, bs_L_in, e_t, e_t + 1, a_t, b_t, 212u) >= 0.80) e_t++;
                        fws[n_fw++] = (double)(e_t - s_t) / bs_inv_cos;
                    }
                    if (n_fw >= 2) {
                        double w_lo = fws[0], w_hi = fws[0];
                        for (int k = 1; k < n_fw; k++) {
                            if (fws[k] < w_lo) w_lo = fws[k];
                            if (fws[k] > w_hi) w_hi = fws[k];
                        }
                        if (w_hi > kp_max_d(w_lo * 1.40, w_lo + 6.0)) flank_ok = 0;
                    }
                }
            } else {
                if (ur1 <= ur0 || dr1 <= dr0) flank_ok = 0;
                else if (kp_patch_frac_ge(bs_strip, bs_L_in, ur0, ur1, 0, bs_L_in, 95u) < 0.55
                         || kp_patch_frac_ge(bs_strip, bs_L_in, dr0, dr1, 0, bs_L_in, 95u) < 0.55) {
                    flank_ok = 0;
                }
            }
            if (!flank_ok) { free(bs_strip); continue; }

            /* Speech-bubble veto on rectified strip */
            int core_s = (bs_ge - bs_gs >= 6) ? (bs_gs + 1) : bs_gs;
            int core_e = (bs_ge - bs_gs >= 6) ? (bs_ge - 1) : bs_ge;
            if (cut_slices_speech_bubble_u8(bs_strip, bs_L_in, bs_n_rows, 0, core_s, core_e, 0, bs_L_in, 0, 1, -1)) {
                free(bs_strip);
                continue;
            }

            /* Symmetric crisp-ink-free diagonal seam snap */
            int gn = bs_ge - bs_gs;
            double *gut_sl = (double *)malloc((size_t)gn * sizeof(double));
            double *crisp_cl = (double *)malloc((size_t)gn * sizeof(double));
            if (!gut_sl || !crisp_cl) { free(gut_sl); free(crisp_cl); free(bs_strip); continue; }
            double max_clean = -1.0;
            for (int k = 0; k < gn; k++) {
                int r = bs_gs + k;
                gut_sl[k] = is_white_bg
                    ? kp_patch_frac_ge(bs_strip, bs_L_in, r, r + 1, 0, bs_L_in, 212u)
                    : kp_patch_frac_le(bs_strip, bs_L_in, r, r + 1, 0, bs_L_in, 28u);
                crisp_cl[k] = is_white_bg
                    ? kp_patch_frac_ge(bs_strip, bs_L_in, r, r + 1, 0, bs_L_in, 145u)
                    : kp_patch_frac_le(bs_strip, bs_L_in, r, r + 1, 0, bs_L_in, 180u);
                if (crisp_cl[k] > max_clean) max_clean = crisp_cl[k];
            }
            double max_g = -1.0;
            for (int k = 0; k < gn; k++) {
                if (crisp_cl[k] >= max_clean - 1e-6 && gut_sl[k] > max_g) max_g = gut_sl[k];
            }
            double mid_off = 0.5 * (double)(gn - 1);
            double min_d = 1e30;
            for (int k = 0; k < gn; k++) {
                if (crisp_cl[k] >= max_clean - 1e-6 && gut_sl[k] >= max_g - 1e-4) {
                    double d = kp_abs_d((double)k - mid_off);
                    if (d < min_d) min_d = d;
                }
            }
            int tied_first = -1, tied_last = -1;
            for (int k = 0; k < gn; k++) {
                if (crisp_cl[k] >= max_clean - 1e-6 && gut_sl[k] >= max_g - 1e-4
                    && kp_abs_d(kp_abs_d((double)k - mid_off) - min_d) <= 1e-6) {
                    if (tied_first < 0) tied_first = k;
                    tied_last = k;
                }
            }
            free(gut_sl); free(crisp_cl);
            double best_r_f = (double)bs_gs + 0.5 * (double)(tied_first + tied_last);
            int best_r = kp_round_half_even_d(best_r_f);

            /* 2D 8-CC SFX bridge check clamped strictly inside [bs_gs, bs_ge) */
            int br_y0 = kp_max_i(bs_gs, best_r - 3), br_y1 = kp_min_i(bs_ge, best_r + 4);
            int br_h = br_y1 - br_y0;
            int sfx_bridge = 0;
            if (br_h >= 3) {
                uint8_t *br_fg = (uint8_t *)malloc((size_t)br_h * (size_t)bs_L_in);
                int any_fg = 0;
                if (br_fg) {
                    for (int r = 0; r < br_h; r++) {
                        const uint8_t *srow = bs_strip + (size_t)(br_y0 + r) * (size_t)bs_L_in;
                        uint8_t *drow = br_fg + (size_t)r * (size_t)bs_L_in;
                        for (int c = 0; c < bs_L_in; c++) {
                            uint8_t v = is_white_bg ? (srow[c] < 145u ? 1u : 0u) : (srow[c] > 180u ? 1u : 0u);
                            drow[c] = v;
                            if (v) any_fg = 1;
                        }
                    }
                    if (any_fg) {
                        int32_t *br_lbl = (int32_t *)malloc((size_t)br_h * (size_t)bs_L_in * sizeof(int32_t));
                        int *br_bb = (int *)malloc(2048u * 5u * sizeof(int));
                        if (br_lbl && br_bb) {
                            int tot = cc_label_u8(br_fg, bs_L_in, br_h, br_lbl, br_bb, 2048);
                            int nb = kp_min_i(kp_max_i(0, tot), 2048);
                            int n_bridge = 0;
                            int64_t bridge_px = 0;
                            for (int bi = 0; bi < nb; bi++) {
                                if (br_bb[bi * 5 + 1] == 0 && br_bb[bi * 5 + 3] == br_h) {
                                    n_bridge++;
                                    bridge_px += br_bb[bi * 5 + 4];
                                }
                            }
                            if (n_bridge >= 2 || bridge_px >= (int64_t)kp_max_i(24, kp_round_half_even_d(24.0 * dpi_scale))) {
                                sfx_bridge = 1;
                            }
                        }
                        free(br_lbl); free(br_bb);
                    }
                    free(br_fg);
                }
            }
            free(bs_strip);
            if (sfx_bridge) continue;

            double yc_ctr = (double)bs_yc + (best_r_f - (double)bs_mid_r);
            double a_c = 0.0, b_c = 0.0, c_c = 0.0;
            if (fam == 0) {
                a_c = -bs_m; b_c = 1.0; c_c = bs_m * ((double)x0 + cxf + 0.5) - ((double)y0 + yc_ctr + 0.5);
            } else {
                a_c = 1.0; b_c = -bs_m; c_c = bs_m * ((double)y0 + cxf + 0.5) - ((double)x0 + yc_ctr + 0.5);
            }

            double pa[64], pb[64];
            int na = kp_clip_poly_halfplane(poly_xy, n_poly, a_c, b_c, c_c, pa, 32);
            int nb = kp_clip_poly_halfplane(poly_xy, n_poly, -a_c, -b_c, -c_c, pb, 32);
            if (na < 3 || nb < 3 || na > 32 || nb > 32) continue;

            double area_tot = kp_max_d(1.0, kp_poly_area(poly_xy, n_poly));
            double aa = kp_poly_area(pa, na), ab = kp_poly_area(pb, nb);
            if (kp_min_d(aa, ab) / area_tot < 0.14) continue;

            kp_rasterize_poly_u8(pa, na, x0, y0, bw, bh, ma_buf);
            kp_rasterize_poly_u8(pb, nb, x0, y0, bw, bh, mb_buf);
            int64_t cnt_a = 0, ink_a = 0, cnt_b = 0, ink_b = 0;
            size_t snp = (size_t)bw * (size_t)bh;
            for (size_t idx = 0; idx < snp; idx++) {
                uint8_t v = sub[idx];
                int is_ink = is_white_bg ? (v < KP_WHITE_CONTENT_THR) : (v > 40u);
                if (ma_buf[idx]) { cnt_a++; ink_a += is_ink; }
                if (mb_buf[idx]) { cnt_b++; ink_b += is_ink; }
            }
            double da = (cnt_a > 0) ? ((double)ink_a / (double)cnt_a) : 0.0;
            double db = (cnt_b > 0) ? ((double)ink_b / (double)cnt_b) : 0.0;
            if (da < 0.06 || db < 0.06) continue;

            double score = bs_gut_frac + 0.25 * ((double)bs_L_in / (double)Wf) + 0.15 * kp_min_d(aa, ab) / area_tot;
            if (!has_best || score > best_score) {
                has_best = 1;
                best_score = score;
                best_na = na; best_nb = nb; best_fam = fam;
                memcpy(best_pa, pa, (size_t)na * 2u * sizeof(double));
                memcpy(best_pb, pb, (size_t)nb * 2u * sizeof(double));
            }
        }
        free(xs_in); free(y_in);
    }

    free(r_sc); free(r_di); free(r_yc); free(rcands); free(ma_buf); free(mb_buf);
    free(sub); free(gut_ds); free(pmask); free(pm_ds);

    if (has_best < 0) return -1;
    if (has_best == 0) return 0;
    int cna = kp_min_i(best_na, max_pts);
    int cnb = kp_min_i(best_nb, max_pts);
    memcpy(out_pa_xy, best_pa, (size_t)cna * 2u * sizeof(double));
    memcpy(out_pb_xy, best_pb, (size_t)cnb * 2u * sizeof(double));
    *out_na = cna;
    *out_nb = cnb;
    if (out_fam) *out_fam = best_fam;
    return 1;
}

/* =========================================================================
 * Dynamic Region Builder, Recursive Diagonal Split & Wide Panoramic Split
 * ========================================================================= */

typedef struct {
    kp_region_t *regs;
    int len;
    int cap;
    kp_dvec_t polys;
    kp_u8vec_t masks;
} kp_regbuilder_t;

static void kp_regbuilder_free(kp_regbuilder_t *rb) {
    free(rb->regs);
    kp_dvec_free(&rb->polys);
    kp_u8vec_free(&rb->masks);
    memset(rb, 0, sizeof(*rb));
}

static int kp_regbuilder_push(
    kp_regbuilder_t *rb, kp_box_t box,
    const double *poly_xy, int poly_count,
    const uint8_t *mask_u8, int mask_w, int mask_h
) {
    if (rb->len >= rb->cap) {
        int ncap = (rb->cap > 0) ? (rb->cap * 2) : 16;
        kp_region_t *p = (kp_region_t *)realloc(rb->regs, (size_t)ncap * sizeof(kp_region_t));
        if (!p) return 0;
        rb->regs = p;
        rb->cap = ncap;
    }
    kp_region_t r;
    r.x0 = box.x0; r.y0 = box.y0; r.x1 = box.x1; r.y1 = box.y1;
    if (poly_xy && poly_count > 0) {
        r.poly_offset = rb->polys.len / 2;
        r.poly_count = poly_count;
        for (int i = 0; i < poly_count * 2; i++) {
            if (!kp_dvec_push(&rb->polys, poly_xy[i])) return 0;
        }
    } else {
        r.poly_offset = 0;
        r.poly_count = 0;
    }
    if (mask_u8 && mask_w > 0 && mask_h > 0) {
        r.mask_offset = rb->masks.len;
        r.mask_w = mask_w;
        r.mask_h = mask_h;
        if (!kp_u8vec_append(&rb->masks, mask_u8, (int32_t)((int64_t)mask_w * (int64_t)mask_h))) return 0;
    } else {
        r.mask_offset = -1;
        r.mask_w = 0;
        r.mask_h = 0;
    }
    rb->regs[rb->len++] = r;
    return 1;
}

static void kp_regbuilder_move_to_list(kp_regbuilder_t *rb, kp_region_list_t *out) {
    out->regions = rb->regs;
    out->count = rb->len;
    out->poly_xy = rb->polys.data;
    out->poly_xy_len = rb->polys.len;
    out->masks_u8 = rb->masks.data;
    out->masks_len = rb->masks.len;
    memset(rb, 0, sizeof(*rb));
}

static int kp_emit_leaf_poly_region(kp_regbuilder_t *rb, kp_box_t box, const double *poly_xy, int n_poly, int depth) {
    if (depth <= 0) return kp_regbuilder_push(rb, box, NULL, 0, NULL, 0, 0);
    double rounded[64];
    int n = kp_min_i(n_poly, 32);
    for (int i = 0; i < n * 2; i++) rounded[i] = (double)kp_round_half_even_d(poly_xy[i]);
    return kp_regbuilder_push(rb, box, rounded, n, NULL, 0, 0);
}

static int kp_split_diagonal_region(
    const uint8_t *g, int W, int H,
    kp_box_t box, const double *poly_xy, int n_poly,
    int bg_val, int page_area, int rtl, int depth, int max_depth,
    kp_regbuilder_t *rb
) {
    int bw = box.x1 - box.x0, bh = box.y1 - box.y0;
    double af = (double)((int64_t)bw * (int64_t)bh) / (double)kp_max_i(1, page_area);
    int is_wide_row = (depth == 0 && af >= 0.22 && (double)bw >= 0.78 * (double)W && (double)bw >= 1.5 * (double)bh);
    if (depth >= max_depth || (af < 0.34 && !is_wide_row)) {
        return kp_emit_leaf_poly_region(rb, box, poly_xy, n_poly, depth) ? 0 : -1;
    }

    int box4[4] = {box.x0, box.y0, box.x1, box.y1};
    double pa[64], pb[64];
    int na = 0, nb = 0, fam = 0;
    int rc = kp_find_best_diagonal_cut_u8(g, W, H, box4, poly_xy, n_poly, bg_val, pa, &na, pb, &nb, 32, &fam);
    if (rc < 0) return -1;
    if (rc == 0) return kp_emit_leaf_poly_region(rb, box, poly_xy, n_poly, depth) ? 0 : -1;

    double cxa = 0.0, cya = 0.0, cxb = 0.0, cyb = 0.0;
    kp_poly_centroid(pa, na, &cxa, &cya);
    kp_poly_centroid(pb, nb, &cxb, &cyb);
    int a_first = 0;
    if (kp_abs_d(cya - cyb) < 0.45 * kp_abs_d(cxa - cxb)) {
        a_first = rtl ? (cxa > cxb) : (cxa < cxb);
    } else {
        a_first = (cya < cyb);
    }

    const double *ord_p[2] = { a_first ? pa : pb, a_first ? pb : pa };
    int ord_n[2] = { a_first ? na : nb, a_first ? nb : na };
    int min_side = kp_max_i(16, kp_round_half_even_d((double)kp_min_i(W, H) * 0.08));
    kp_box_t cboxes[2];
    for (int i = 0; i < 2; i++) {
        int tb = kp_tight_bbox_in_poly(g, W, H, ord_p[i], ord_n[i], bg_val, &cboxes[i]);
        if (tb < 0) return -1;
        if (tb == 0) return kp_emit_leaf_poly_region(rb, box, poly_xy, n_poly, depth) ? 0 : -1;
        int cw = cboxes[i].x1 - cboxes[i].x0, ch = cboxes[i].y1 - cboxes[i].y0;
        if (kp_min_i(cw, ch) < min_side || (double)((int64_t)cw * (int64_t)ch) / (double)kp_max_i(1, page_area) < 0.03) {
            return kp_emit_leaf_poly_region(rb, box, poly_xy, n_poly, depth) ? 0 : -1;
        }
    }
    for (int i = 0; i < 2; i++) {
        if (kp_split_diagonal_region(g, W, H, cboxes[i], ord_p[i], ord_n[i], bg_val, page_area, rtl, depth + 1, max_depth, rb) != 0) {
            return -1;
        }
    }
    return 0;
}

static int kp_col_hits_wide_panel_bubble(const uint8_t *sub, int bw, int bh, int x) {
    double dpi_scale = kp_max_d(0.45, (double)kp_max_i(bh, bw) / KP_REF_PAGE_DIM);
    int edge_m = kp_max_i(6, kp_round_half_even_d(8.0 * dpi_scale));
    if (x < edge_m || x >= bw - edge_m || bh < kp_max_i(36, kp_round_half_even_d(60.0 * dpi_scale))) return 0;

    int cut_r = kp_max_i(2, kp_round_half_even_d(3.0 * dpi_scale));
    if (cut_slices_speech_bubble_u8(sub, bw, bh, 1, kp_max_i(0, x - cut_r), kp_min_i(bw, x + cut_r), 0, bh, 0, 0, -1)) {
        return 1;
    }

    int half = kp_max_i(8, kp_round_half_even_d(14.0 * dpi_scale));
    int x0 = kp_max_i(0, x - half), x1 = kp_min_i(bw, x + half + 1);
    int sw = x1 - x0;
    int rel = x - x0;
    int min_flank = kp_max_i(5, kp_round_half_even_d(8.0 * dpi_scale));
    if (rel < min_flank || (sw - rel - 1) < min_flank) return 0;

    uint8_t *white_row = (uint8_t *)malloc((size_t)bh);
    uint8_t *has_b_row = (uint8_t *)malloc((size_t)bh);
    uint8_t *non_w_row = (uint8_t *)malloc((size_t)bh);
    int *runs = (int *)malloc((size_t)(bh / 2 + 4) * 2u * sizeof(int));
    int *lruns = (int *)malloc((size_t)(bh / 2 + 4) * 2u * sizeof(int));
    if (!white_row || !has_b_row || !non_w_row || !runs || !lruns) {
        free(white_row); free(has_b_row); free(non_w_row); free(runs); free(lruns);
        return 0;
    }
    for (int r = 0; r < bh; r++) {
        const uint8_t *row = sub + (size_t)r * (size_t)bw + (size_t)x0;
        int wcnt = 0;
        for (int c = 0; c < sw; c++) wcnt += (row[c] >= 232u);
        double wf = (double)wcnt / (double)sw;
        white_row[r] = (wf >= 0.90) ? 1u : 0u;
        has_b_row[r] = (wf >= 0.42) ? 1u : 0u;
        non_w_row[r] = white_row[r] ? (uint8_t)0u : (uint8_t)1u;
    }

    int min_run_h = kp_max_i(14, kp_round_half_even_d(26.0 * dpi_scale));
    int min_w_rows = kp_max_i(3, kp_round_half_even_d(4.0 * dpi_scale));
    int min_lh = kp_max_i(4, kp_round_half_even_d(7.0 * dpi_scale));
    int max_lh = kp_max_i(24, kp_round_half_even_d(44.0 * dpi_scale));
    int nr = kp_find_runs_u8(has_b_row, bh, min_run_h, runs, bh / 2 + 4);
    if (nr > bh / 2 + 4) nr = bh / 2 + 4;

    int hit = 0;
    for (int ri = 0; ri < nr && !hit; ri++) {
        int ry0 = runs[ri * 2], ry1 = runs[ri * 2 + 1];
        int w_sum = 0;
        for (int r = ry0; r < ry1; r++) w_sum += white_row[r];
        if (w_sum < min_w_rows) continue;
        int64_t mid_cnt = 0;
        for (int r = ry0; r < ry1; r++) {
            const uint8_t *row = sub + (size_t)r * (size_t)bw + (size_t)x0;
            for (int c = 0; c < sw; c++) mid_cnt += (row[c] >= 145u && row[c] < 228u);
        }
        if ((double)mid_cnt / (double)((int64_t)(ry1 - ry0) * (int64_t)sw) > 0.14) continue;

        int nlr = kp_find_runs_u8(non_w_row + ry0, ry1 - ry0, min_lh, lruns, bh / 2 + 4);
        if (nlr > bh / 2 + 4) nlr = bh / 2 + 4;
        for (int li = 0; li < nlr && !hit; li++) {
            int ly0 = ry0 + lruns[li * 2], ly1 = ry0 + lruns[li * 2 + 1];
            if (ly1 - ly0 > max_lh) continue;
            int lh = ly1 - ly0;
            int lw = rel, rw = sw - rel - 1;
            int64_t ld = 0, rd = 0, lt = 0, rt = 0;
            for (int r = ly0; r < ly1; r++) {
                const uint8_t *row = sub + (size_t)r * (size_t)bw + (size_t)x0;
                int prev_l = (row[0] < 145u);
                ld += prev_l;
                for (int c = 1; c < lw; c++) {
                    int cur = (row[c] < 145u);
                    ld += cur;
                    if (cur != prev_l) lt++;
                    prev_l = cur;
                }
                int prev_r = (row[rel + 1] < 145u);
                rd += prev_r;
                for (int c = rel + 2; c < sw; c++) {
                    int cur = (row[c] < 145u);
                    rd += cur;
                    if (cur != prev_r) rt++;
                    prev_r = cur;
                }
            }
            double ldf = (double)ld / (double)((int64_t)lh * (int64_t)lw);
            double rdf = (double)rd / (double)((int64_t)lh * (int64_t)rw);
            if (ldf >= 0.08 && ldf <= 0.65 && rdf >= 0.08 && rdf <= 0.65) {
                double tl = (double)lt / (double)((int64_t)lh * (int64_t)(lw - 1));
                double tr = (double)rt / (double)((int64_t)lh * (int64_t)(rw - 1));
                if (tl >= 0.04 && tr >= 0.04) hit = 1;
            }
        }
    }
    free(white_row); free(has_b_row); free(non_w_row); free(runs); free(lruns);
    return hit;
}

static int kp_subsplit_wide_region(
    const uint8_t *g, int W, int H,
    const kp_region_t *reg, const double *poly_xy, const uint8_t *masks_u8,
    int bg_val, int rtl, int target_w, int target_h,
    kp_regbuilder_t *rb
) {
    kp_box_t box = kp_mkbox(reg->x0, reg->y0, reg->x1, reg->y1);
    const double *r_poly = (reg->poly_count > 0 && poly_xy) ? (poly_xy + (size_t)reg->poly_offset * 2u) : NULL;
    const uint8_t *r_mask = (reg->mask_offset >= 0 && masks_u8) ? (masks_u8 + (size_t)reg->mask_offset) : NULL;

    if (r_poly || r_mask) {
        return kp_regbuilder_push(rb, box, r_poly, reg->poly_count, r_mask, reg->mask_w, reg->mask_h) ? 0 : -1;
    }

    int x0 = reg->x0, y0 = reg->y0, x1 = reg->x1, y1 = reg->y1;
    int bw = x1 - x0, bh = y1 - y0;
    if (bw < kp_max_i(160, kp_round_half_even_d(0.28 * (double)W))
        || bh < kp_max_i(72, kp_round_half_even_d(0.14 * (double)H))) {
        return kp_regbuilder_push(rb, box, NULL, 0, NULL, 0, 0) ? 0 : -1;
    }
    double aspect = (double)bw / (double)bh;
    if (aspect < 2.2 || aspect > 5.0 || (double)bw < 0.78 * (double)W
        || ((double)target_w / (double)bw) >= 0.75 * ((double)target_h / (double)bh)) {
        return kp_regbuilder_push(rb, box, NULL, 0, NULL, 0, 0) ? 0 : -1;
    }

    /* D1 orientation canonicalization: the seam search below (first-wins tie-breaking, truncated
     * search bounds, left-first probing) is defined ONLY in the canonical RTL frame. For LTR we
     * mirror the sub-image, search in the canonical frame, and map the seam back (mid -> bw - mid).
     * This makes LTR(mirror(page)) == mirror(RTL(page)) hold by construction. */
    uint8_t *sub = (uint8_t *)malloc((size_t)bw * (size_t)bh);
    if (!sub) return -1;
    for (int r = 0; r < bh; r++) {
        const uint8_t *src_row = g + (size_t)(y0 + r) * (size_t)W + (size_t)x0;
        uint8_t *dst_row = sub + (size_t)r * (size_t)bw;
        if (rtl) {
            memcpy(dst_row, src_row, (size_t)bw);
        } else {
            for (int c = 0; c < bw; c++) dst_row[c] = src_row[bw - 1 - c];
        }
    }

    int clean = 0;
    int mid = find_best_vertical_seam_u8(sub, bw, bh, (double)bw * 0.5, (int)((double)bw * 0.40), (int)((double)bw * 0.60), &clean);
    int pad_clear = kp_max_i(12, kp_min_i(32, kp_round_half_even_d(0.012 * (double)bw))) + 4;
    int lo_s = kp_max_i(pad_clear + 4, (int)((double)bw * 0.30));
    int hi_s = kp_min_i(bw - pad_clear - 4, (int)((double)bw * 0.70));
    if (hi_s <= lo_s || mid < 0) {
        free(sub);
        return kp_regbuilder_push(rb, box, NULL, 0, NULL, 0, 0) ? 0 : -1;
    }
    int shifted = 0, mid_clear = 0;
    mid = shift_seam_off_bubble_u8(sub, bw, bh, mid, lo_s, hi_s, 1, &shifted, &mid_clear);
    if (!mid_clear) {
        free(sub);
        return kp_regbuilder_push(rb, box, NULL, 0, NULL, 0, 0) ? 0 : -1;
    }

    int8_t *hit_cache = (int8_t *)malloc((size_t)bw);
    if (!hit_cache) { free(sub); return -1; }
    memset(hit_cache, -1, (size_t)bw);

    int q3 = (3 * pad_clear) / 4, q2 = pad_clear / 2;
    int offsets[9] = {-pad_clear, -q3, -q2, -4, 0, 4, q2, q3, pad_clear};

    #define KP_SEAM_CLEAR(PX, OUT_OK) do { \
        int _px = (PX); \
        int _ok = 1; \
        if (_px - pad_clear < 0 || _px + pad_clear >= bw) { _ok = 0; } \
        for (int _oi = 0; _oi < 9 && _ok; _oi++) { \
            int _q = _px + offsets[_oi]; \
            if (_q >= 6 && _q < bw - 6) { \
                if (hit_cache[_q] < 0) hit_cache[_q] = (int8_t)kp_col_hits_wide_panel_bubble(sub, bw, bh, _q); \
                if (hit_cache[_q]) _ok = 0; \
            } \
        } \
        if (_ok) { \
            int _sh = 0, _cl = 0; \
            shift_seam_off_bubble_u8(sub, bw, bh, _px, _px, _px, 1, &_sh, &_cl); \
            _ok = _cl; \
        } \
        (OUT_OK) = _ok; \
    } while (0)

    int is_clear = 0;
    KP_SEAM_CLEAR(mid, is_clear);
    if (!is_clear) {
        int found_safe = 0;
        int max_r = kp_max_i(mid - lo_s, hi_s - mid);
        for (int d = 6; d <= max_r; d += 6) {
            /* Canonical-frame probe order (left-first), identical to the v3.0.0 golden RTL path */
            if (mid - d >= lo_s) {
                int c_l = 0;
                KP_SEAM_CLEAR(mid - d, c_l);
                if (c_l) { mid = mid - d; shifted = 1; found_safe = 1; break; }
            }
            if (mid + d <= hi_s) {
                int c_r = 0;
                KP_SEAM_CLEAR(mid + d, c_r);
                if (c_r) { mid = mid + d; shifted = 1; found_safe = 1; break; }
            }
        }
        if (!found_safe) {
            free(hit_cache); free(sub);
            return kp_regbuilder_push(rb, box, NULL, 0, NULL, 0, 0) ? 0 : -1;
        }
    }
    #undef KP_SEAM_CLEAR
    free(hit_cache);
    free(sub);
    if (!rtl) mid = bw - mid; /* map canonical-frame seam back to the page frame */

    int ov = (shifted || (clean && mid_clear)) ? 0 : kp_round_half_even_d((double)bw * 0.015);
    int lx0 = x0, lx1 = kp_min_i(x1, x0 + mid + ov);
    int rx0 = kp_max_i(x0, x0 + mid - ov), rx1 = x1;
    int min_sub_w = kp_max_i(48, kp_round_half_even_d(0.10 * (double)W));
    if ((lx1 - lx0) < min_sub_w || (rx1 - rx0) < min_sub_w) {
        return kp_regbuilder_push(rb, box, NULL, 0, NULL, 0, 0) ? 0 : -1;
    }

    double d_l = (bg_val == 255)
        ? kp_patch_frac_lt(g, W, y0, y1, lx0, lx1, KP_WHITE_CONTENT_THR)
        : kp_patch_frac_gt(g, W, y0, y1, lx0, lx1, 40u);
    double d_r = (bg_val == 255)
        ? kp_patch_frac_lt(g, W, y0, y1, rx0, rx1, KP_WHITE_CONTENT_THR)
        : kp_patch_frac_gt(g, W, y0, y1, rx0, rx1, 40u);
    if (d_l < 0.08 || d_r < 0.08) {
        return kp_regbuilder_push(rb, box, NULL, 0, NULL, 0, 0) ? 0 : -1;
    }

    kp_box_t left = kp_mkbox(lx0, y0, lx1, y1);
    kp_box_t right = kp_mkbox(rx0, y0, rx1, y1);
    if (rtl) {
        if (!kp_regbuilder_push(rb, right, NULL, 0, NULL, 0, 0)) return -1;
        if (!kp_regbuilder_push(rb, left, NULL, 0, NULL, 0, 0)) return -1;
    } else {
        if (!kp_regbuilder_push(rb, left, NULL, 0, NULL, 0, 0)) return -1;
        if (!kp_regbuilder_push(rb, right, NULL, 0, NULL, 0, 0)) return -1;
    }
    return 0;
}

KP_API int kp_detect_panel_regions_u8(
    const uint8_t *g,
    int w,
    int h,
    int rtl,
    int target_w,
    int target_h,
    int diagonal_panels,
    int split_wide_panels,
    kp_region_list_t *out_list,
    int *out_bg_val
) {
    if (!g || !out_list || !valid_dims(w, h) || target_w <= 0 || target_h <= 0) return -1;
    memset(out_list, 0, sizeof(*out_list));

    kp_boxvec_t boxes = {NULL, 0, 0};
    int bg_val = 255;
    if (kp_detect_panels_vec(g, w, h, rtl, target_w, target_h, &boxes, &bg_val) != 0) {
        kp_boxvec_free(&boxes);
        return -1;
    }
    if (out_bg_val) *out_bg_val = bg_val;

    int page_area = w * h;
    kp_regbuilder_t rb;
    memset(&rb, 0, sizeof(rb));

    for (int i = 0; i < boxes.len; i++) {
        kp_box_t bt = boxes.data[i];
        int bw_r = bt.x1 - bt.x0, bh_r = bt.y1 - bt.y0;
        double af = (double)((int64_t)bw_r * (int64_t)bh_r) / (double)kp_max_i(1, page_area);
        if (diagonal_panels && w >= 80 && h >= 80 && (double)h <= (double)w * KP_WEBTOON_ASPECT_RATIO
            && (af >= 0.34 || (af >= 0.22 && (double)bw_r >= 0.78 * (double)w && (double)bw_r >= 1.5 * (double)bh_r))) {
            double init_poly[8] = {
                (double)bt.x0, (double)bt.y0,
                (double)bt.x1, (double)bt.y0,
                (double)bt.x1, (double)bt.y1,
                (double)bt.x0, (double)bt.y1
            };
            if (kp_split_diagonal_region(g, w, h, bt, init_poly, 4, bg_val, page_area, rtl, 0, 2, &rb) != 0) {
                kp_regbuilder_free(&rb);
                kp_boxvec_free(&boxes);
                return -1;
            }
            continue;
        }
        if (!kp_regbuilder_push(&rb, bt, NULL, 0, NULL, 0, 0)) {
            kp_regbuilder_free(&rb);
            kp_boxvec_free(&boxes);
            return -1;
        }
    }
    kp_boxvec_free(&boxes);

    kp_region_list_t cur_list;
    memset(&cur_list, 0, sizeof(cur_list));
    kp_regbuilder_move_to_list(&rb, &cur_list);

    if (cur_list.count >= 2) {
        kp_region_list_t post_list;
        memset(&post_list, 0, sizeof(post_list));
        int prc = kp_postprocess_regions_u8(g, w, h, bg_val, rtl ? 1 : 0, &cur_list, &post_list);
        kp_region_list_free(&cur_list);
        if (prc != 0) {
            kp_region_list_free(&post_list);
            return -1;
        }
        cur_list = post_list;
    }

    if (split_wide_panels && w >= 160 && h >= 90) {
        kp_regbuilder_t wb;
        memset(&wb, 0, sizeof(wb));
        for (int i = 0; i < cur_list.count; i++) {
            if (kp_subsplit_wide_region(
                    g, w, h, &cur_list.regions[i], cur_list.poly_xy, cur_list.masks_u8,
                    bg_val, rtl, target_w, target_h, &wb) != 0) {
                kp_regbuilder_free(&wb);
                kp_region_list_free(&cur_list);
                return -1;
            }
        }
        kp_region_list_free(&cur_list);
        kp_regbuilder_move_to_list(&wb, &cur_list);
    }

    *out_list = cur_list;
    return 0;
}
