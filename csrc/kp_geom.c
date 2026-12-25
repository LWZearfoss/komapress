#include "kp_internal.h"

/* =========================================================================
 * L1 Geometry Primitives, 1D Runs/Clusters, Border Predicates,
 * D1 Symmetric Cut DP, Polygon Clip/Scanline Rasterizer, & Panel Order DAG.
 * ========================================================================= */

KP_API int kp_find_runs_u8(
    const uint8_t *mask,
    int n,
    int min_len,
    int *out_spans2,
    int max_spans
) {
    if (!mask || n < 0 || min_len < 1 || max_spans < 0) return -1;
    if (max_spans > 0 && !out_spans2) return -1;
    if (n < min_len) return 0;
    int count = 0;
    int i = 0;
    while (i < n) {
        if (!mask[i]) {
            i++;
            continue;
        }
        int s = i;
        while (i < n && mask[i]) i++;
        if (i - s >= min_len) {
            if (count < max_spans) {
                out_spans2[count * 2] = s;
                out_spans2[count * 2 + 1] = i;
            }
            count++;
        }
    }
    return count;
}

KP_API int kp_cluster_indices_u8(
    const uint8_t *mask,
    int n,
    int max_gap,
    int *out_spans2,
    int max_spans
) {
    if (!mask || n < 0 || max_gap < 0 || max_spans < 0) return -1;
    if (max_spans > 0 && !out_spans2) return -1;
    int count = 0;
    int in_cl = 0;
    int cl_s = 0;
    int cl_last = 0;
    for (int i = 0; i < n; i++) {
        if (!mask[i]) continue;
        if (!in_cl) {
            cl_s = i;
            cl_last = i;
            in_cl = 1;
        } else if (i - cl_last > max_gap) {
            if (count < max_spans) {
                out_spans2[count * 2] = cl_s;
                out_spans2[count * 2 + 1] = cl_last + 1;
            }
            count++;
            cl_s = i;
            cl_last = i;
        } else {
            cl_last = i;
        }
    }
    if (in_cl) {
        if (count < max_spans) {
            out_spans2[count * 2] = cl_s;
            out_spans2[count * 2 + 1] = cl_last + 1;
        }
        count++;
    }
    return count;
}

KP_API int kp_max_bridged_run_u8(const uint8_t *line, int n) {
    if (!line || n <= 0) return 0;
    int best = 0;
    int cur = 0;
    for (int i = 0; i < n; i++) {
        int b = line[i] != 0;
        if (!b && i > 0 && i + 1 < n && line[i - 1] != 0 && line[i + 1] != 0) {
            b = 1;
        }
        if (b) {
            cur++;
            if (cur > best) best = cur;
        } else {
            cur = 0;
        }
    }
    return best;
}

KP_API int kp_line_is_continuous_border_u8(const uint8_t *line, int n, double min_frac) {
    if (!line || n < 16) return 0;
    int ones = 0;
    int trans = 0;
    int prev = (line[0] != 0);
    for (int i = 0; i < n; i++) {
        int v = (line[i] != 0);
        ones += v;
        if (i > 0 && v != prev) trans++;
        prev = v;
    }
    if ((double)ones / (double)n < min_frac) return 0;
    int mbr = kp_max_bridged_run_u8(line, n);
    int thr_hi = kp_max_i(10, (int)(0.16 * (double)n));
    if (mbr >= thr_hi) return 1;
    if (n < 120) {
        return (mbr >= kp_max_i(8, (int)(0.22 * (double)n)) && trans <= 4) ? 1 : 0;
    }
    return (mbr >= 10 && trans <= kp_max_i(10, (int)(0.025 * (double)n))) ? 1 : 0;
}

KP_API int kp_has_continuous_border_in_band_u8(
    const uint8_t *gray,
    int w,
    int h,
    int x0,
    int y0,
    int x1,
    int y1,
    int border_thr,
    double min_frac,
    int vertical
) {
    if (!gray || !valid_dims(w, h)) return 0;
    x0 = kp_clamp_i(x0, 0, w);
    x1 = kp_clamp_i(x1, 0, w);
    y0 = kp_clamp_i(y0, 0, h);
    y1 = kp_clamp_i(y1, 0, h);
    int bw = x1 - x0;
    int bh = y1 - y0;
    if (bw <= 0 || bh <= 0) return 0;

    int line_len = vertical ? bh : bw;
    if (line_len < 16) return 0;
    uint8_t *buf = (uint8_t *)malloc((size_t)line_len);
    if (!buf) return 0;

    int found = 0;
    if (!vertical) {
        for (int y = y0; y < y1 && !found; y++) {
            const uint8_t *row = gray + (size_t)y * (size_t)w + (size_t)x0;
            for (int x = 0; x < bw; x++) buf[x] = (row[x] < border_thr) ? 1u : 0u;
            if (kp_line_is_continuous_border_u8(buf, bw, min_frac)) found = 1;
        }
    } else {
        for (int x = x0; x < x1 && !found; x++) {
            for (int y = 0; y < bh; y++) {
                buf[y] = (gray[(size_t)(y0 + y) * (size_t)w + (size_t)x] < border_thr) ? 1u : 0u;
            }
            if (kp_line_is_continuous_border_u8(buf, bh, min_frac)) found = 1;
        }
    }
    free(buf);
    return found;
}

KP_API int kp_border_col_mask_u8(
    const uint8_t *edge_bool,
    int rows,
    int cols,
    int min_run,
    uint8_t *out_mask
) {
    if (!out_mask || rows < 0 || cols < 0 || min_run < 1) return -1;
    if (cols > 0) memset(out_mask, 0, (size_t)cols);
    if (!edge_bool || rows == 0 || cols < min_run) return 0;
    for (int r = 0; r < rows; r++) {
        const uint8_t *row = edge_bool + (size_t)r * (size_t)cols;
        int sum = 0;
        for (int c = 0; c < cols; c++) sum += (row[c] != 0);
        if (sum < min_run) continue;
        int c = 0;
        while (c < cols) {
            int b = (row[c] != 0) || (c > 0 && c + 1 < cols && row[c - 1] != 0 && row[c + 1] != 0);
            if (!b) {
                c++;
                continue;
            }
            int s = c;
            while (c < cols) {
                int bc = (row[c] != 0) || (c > 0 && c + 1 < cols && row[c - 1] != 0 && row[c + 1] != 0);
                if (!bc) break;
                c++;
            }
            if (c - s >= min_run) {
                memset(out_mask + s, 1, (size_t)(c - s));
            }
        }
    }
    return 0;
}

KP_API int kp_box_has_horizontal_border_u8(
    const uint8_t *gray,
    int w,
    int h,
    int x0,
    int y0,
    int x1,
    int y1,
    double min_frac,
    int border_thr
) {
    if (!gray || !valid_dims(w, h)) return 0;
    if (((int64_t)x1 - (int64_t)x0) < 16LL || ((int64_t)y1 - (int64_t)y0) < 16LL) return 0;
    double dpi = kp_max_d(0.45, (double)kp_max_i(h, w) / 1450.0);
    int pad = kp_max_i(3, kp_round_half_even_d(4.0 * dpi));
    int cx0 = kp_clamp_i(x0, 0, w), cx1 = kp_clamp_i(x1, cx0, w);
    int t0 = kp_clamp_i64_to_i((int64_t)y0 - (int64_t)pad, 0, h);
    int t1 = kp_clamp_i64_to_i((int64_t)y0 + (int64_t)pad + 1LL, t0, h);
    if (kp_has_continuous_border_in_band_u8(gray, w, h, cx0, t0, cx1, t1, border_thr, min_frac, 0)) {
        return 1;
    }
    int b0 = kp_clamp_i64_to_i((int64_t)y1 - (int64_t)pad - 1LL, 0, h);
    int b1 = kp_clamp_i64_to_i((int64_t)y1 + (int64_t)pad, b0, h);
    return kp_has_continuous_border_in_band_u8(gray, w, h, cx0, b0, cx1, b1, border_thr, min_frac, 0);
}

KP_API int kp_box_has_vertical_border_u8(
    const uint8_t *gray,
    int w,
    int h,
    int x0,
    int y0,
    int x1,
    int y1,
    double min_frac,
    int border_thr
) {
    if (!gray || !valid_dims(w, h)) return 0;
    if (((int64_t)x1 - (int64_t)x0) < 16LL || ((int64_t)y1 - (int64_t)y0) < 16LL) return 0;
    double dpi = kp_max_d(0.45, (double)kp_max_i(h, w) / 1450.0);
    int pad = kp_max_i(3, kp_round_half_even_d(4.0 * dpi));
    int cy0 = kp_clamp_i(y0, 0, h), cy1 = kp_clamp_i(y1, cy0, h);
    int l0 = kp_clamp_i64_to_i((int64_t)x0 - (int64_t)pad, 0, w);
    int l1 = kp_clamp_i64_to_i((int64_t)x0 + (int64_t)pad + 1LL, l0, w);
    if (kp_has_continuous_border_in_band_u8(gray, w, h, l0, cy0, l1, cy1, border_thr, min_frac, 1)) {
        return 1;
    }
    int r0 = kp_clamp_i64_to_i((int64_t)x1 - (int64_t)pad - 1LL, 0, w);
    int r1 = kp_clamp_i64_to_i((int64_t)x1 + (int64_t)pad, r0, w);
    return kp_has_continuous_border_in_band_u8(gray, w, h, r0, cy0, r1, cy1, border_thr, min_frac, 1);
}

KP_API int kp_box_has_panel_border_u8(
    const uint8_t *gray,
    int w,
    int h,
    int x0,
    int y0,
    int x1,
    int y1,
    double min_frac,
    int border_thr
) {
    return kp_box_has_horizontal_border_u8(gray, w, h, x0, y0, x1, y1, min_frac, border_thr)
        || kp_box_has_vertical_border_u8(gray, w, h, x0, y0, x1, y1, min_frac, border_thr);
}

/* D1 mirror-equivariant DP selecting max-count, max-gutter, minimum-imbalance cuts (Formal 1E-i). */
KP_API int kp_select_symmetric_cuts(
    const int *cuts2,
    int n_cuts,
    int length,
    int min_piece,
    int *out_cuts2,
    int max_out
) {
    if (n_cuts < 0 || n_cuts > KOMAPRESS_MAX_DIM || length < 0 || length > KOMAPRESS_MAX_DIM
        || min_piece < 0 || max_out < 0) {
        return -1;
    }
    if (n_cuts > 0 && !cuts2) return -1;
    if (max_out > 0 && !out_cuts2) return -1;
    if (n_cuts == 0) return 0;

    int *vs = (int *)kp_malloc_n((size_t)n_cuts, sizeof(int));
    int *ve = (int *)kp_malloc_n((size_t)n_cuts, sizeof(int));
    if (!vs || !ve) {
        free(vs); free(ve);
        return -1;
    }
    int k = 0;
    for (int i = 0; i < n_cuts; i++) {
        int s = cuts2[i * 2];
        int e = cuts2[i * 2 + 1];
        if (s >= min_piece && e >= s && e <= length && ((int64_t)length - (int64_t)e) >= (int64_t)min_piece) {
            vs[k] = s;
            ve[k] = e;
            k++;
        }
    }
    if (k <= 1) {
        if (k == 1 && max_out >= 1) {
            out_cuts2[0] = vs[0];
            out_cuts2[1] = ve[0];
        }
        free(vs); free(ve);
        return k;
    }

    int *dp_cnt = (int *)kp_malloc_n((size_t)k, sizeof(int));
    int64_t *dp_gsum = (int64_t *)kp_malloc_n((size_t)k, sizeof(int64_t));
    int64_t *dp_nsq = (int64_t *)kp_malloc_n((size_t)k, sizeof(int64_t));
    int *dp_prev = (int *)kp_malloc_n((size_t)k, sizeof(int));
    int *chosen = (int *)kp_malloc_n((size_t)k, sizeof(int));
    if (!dp_cnt || !dp_gsum || !dp_nsq || !dp_prev || !chosen) {
        free(vs); free(ve); free(dp_cnt); free(dp_gsum); free(dp_nsq); free(dp_prev); free(chosen);
        return -1;
    }

    for (int i = 0; i < k; i++) {
        int64_t si = (int64_t)vs[i];
        int64_t ei = (int64_t)ve[i];
        int64_t gw = ei - si;
        int b_cnt = 1;
        int64_t b_gsum = gw;
        int64_t b_nsq = -(si * si);
        int b_prev = -1;
        for (int j = 0; j < i; j++) {
            int64_t gap = si - (int64_t)ve[j];
            if (gap >= (int64_t)min_piece) {
                int c_cnt = dp_cnt[j] + 1;
                int64_t c_gsum = dp_gsum[j] + gw;
                int64_t c_nsq = dp_nsq[j] - gap * gap;
                int better = 0;
                if (c_cnt != b_cnt) better = (c_cnt > b_cnt);
                else if (c_gsum != b_gsum) better = (c_gsum > b_gsum);
                else if (c_nsq != b_nsq) better = (c_nsq > b_nsq);
                if (better) {
                    b_cnt = c_cnt;
                    b_gsum = c_gsum;
                    b_nsq = c_nsq;
                    b_prev = j;
                }
            }
        }
        dp_cnt[i] = b_cnt;
        dp_gsum[i] = b_gsum;
        dp_nsq[i] = b_nsq;
        dp_prev[i] = b_prev;
    }

    int best_i = 0;
    int64_t tail0 = (int64_t)(length - ve[0]);
    int64_t best_fin_nsq = dp_nsq[0] - tail0 * tail0;
    for (int i = 1; i < k; i++) {
        int64_t tail = (int64_t)(length - ve[i]);
        int64_t fin_nsq = dp_nsq[i] - tail * tail;
        int better = 0;
        if (dp_cnt[i] != dp_cnt[best_i]) better = (dp_cnt[i] > dp_cnt[best_i]);
        else if (dp_gsum[i] != dp_gsum[best_i]) better = (dp_gsum[i] > dp_gsum[best_i]);
        else if (fin_nsq != best_fin_nsq) better = (fin_nsq > best_fin_nsq);
        if (better) {
            best_i = i;
            best_fin_nsq = fin_nsq;
        }
    }

    int n_out = 0;
    for (int cur = best_i; cur >= 0; cur = dp_prev[cur]) {
        chosen[n_out++] = cur;
    }
    for (int i = 0; i < n_out; i++) {
        int idx = chosen[n_out - 1 - i];
        if (i < max_out) {
            out_cuts2[i * 2] = vs[idx];
            out_cuts2[i * 2 + 1] = ve[idx];
        }
    }

    free(vs); free(ve); free(dp_cnt); free(dp_gsum); free(dp_nsq); free(dp_prev); free(chosen);
    return n_out;
}

/* Sutherland-Hodgman clip a polygon to half-plane a*x + b*y + c <= 1e-6. */
KP_API int kp_clip_poly_halfplane(
    const double *in_xy,
    int n_in,
    double a,
    double b,
    double c,
    double *out_xy,
    int max_out
) {
    if (n_in < 0 || max_out < 0) return -1;
    if (n_in == 0) return 0;
    if (!in_xy || (max_out > 0 && !out_xy)) return -1;

    int count = 0;
    for (int i = 0; i < n_in; i++) {
        int j = (i + 1 == n_in) ? 0 : (i + 1);
        double x1 = in_xy[i * 2], y1 = in_xy[i * 2 + 1];
        double x2 = in_xy[j * 2], y2 = in_xy[j * 2 + 1];
        double d1 = a * x1 + b * y1 + c;
        double d2 = a * x2 + b * y2 + c;
        int in1 = (d1 <= 1e-6);
        int in2 = (d2 <= 1e-6);
        if (in1) {
            if (count < max_out) {
                out_xy[count * 2] = x1;
                out_xy[count * 2 + 1] = y1;
            }
            count++;
        }
        if (in1 != in2) {
            double denom = d1 - d2;
            if (kp_abs_d(denom) > 1e-9) {
                double t = d1 / denom;
                if (count < max_out) {
                    out_xy[count * 2] = x1 + t * (x2 - x1);
                    out_xy[count * 2 + 1] = y1 + t * (y2 - y1);
                }
                count++;
            }
        }
    }
    return count;
}

KP_API double kp_poly_area(const double *xy, int n) {
    if (!xy || n < 3) return 0.0;
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        int j = (i + 1 == n) ? 0 : (i + 1);
        s += xy[i * 2] * xy[j * 2 + 1] - xy[j * 2] * xy[i * 2 + 1];
    }
    return 0.5 * kp_abs_d(s);
}

KP_API int kp_poly_centroid(const double *xy, int n, double *out_cx, double *out_cy) {
    if (!out_cx || !out_cy) return -1;
    if (!xy || n <= 0) {
        *out_cx = 0.0;
        *out_cy = 0.0;
        return 0;
    }
    double a2 = 0.0, cx = 0.0, cy = 0.0;
    for (int i = 0; i < n; i++) {
        int j = (i + 1 == n) ? 0 : (i + 1);
        double x1 = xy[i * 2], y1 = xy[i * 2 + 1];
        double x2 = xy[j * 2], y2 = xy[j * 2 + 1];
        double cr = x1 * y2 - x2 * y1;
        a2 += cr;
        cx += (x1 + x2) * cr;
        cy += (y1 + y2) * cr;
    }
    if (kp_abs_d(a2) > 1e-6) {
        *out_cx = cx / (3.0 * a2);
        *out_cy = cy / (3.0 * a2);
    } else {
        double sx = 0.0, sy = 0.0;
        for (int i = 0; i < n; i++) {
            sx += xy[i * 2];
            sy += xy[i * 2 + 1];
        }
        *out_cx = sx / (double)n;
        *out_cy = sy / (double)n;
    }
    return 0;
}

/* Exact scanline polygon rasterizer in box-local coordinates [x0..x0+bw) x [y0..y0+bh).
 * Writes 255 inside, 0 outside using pixel-center half-open scanline intersections (zero overlap crack). */
KP_API int kp_rasterize_poly_u8(
    const double *poly_xy,
    int n_pts,
    int x0,
    int y0,
    int bw,
    int bh,
    uint8_t *out_mask
) {
    if (!out_mask || !valid_dims(bw, bh)) return -1;
    memset(out_mask, 0, (size_t)bw * (size_t)bh);
    if (!poly_xy || n_pts < 3 || n_pts > 1024) return (n_pts < 3) ? 0 : -1;

    double *lx = (double *)malloc((size_t)n_pts * sizeof(double));
    double *ly = (double *)malloc((size_t)n_pts * sizeof(double));
    double *xs = (double *)malloc((size_t)n_pts * sizeof(double));
    if (!lx || !ly || !xs) {
        free(lx); free(ly); free(xs);
        return -1;
    }
    for (int i = 0; i < n_pts; i++) {
        double px = poly_xy[i * 2];
        double py = poly_xy[i * 2 + 1];
        if (!kp_is_finite_d(px) || !kp_is_finite_d(py)) {
            free(lx); free(ly); free(xs);
            return -1;
        }
        lx[i] = px - (double)x0;
        ly[i] = py - (double)y0;
    }

    for (int y = 0; y < bh; y++) {
        double py = (double)y + 0.5;
        int nx = 0;
        for (int i = 0; i < n_pts; i++) {
            int j = (i + 1 == n_pts) ? 0 : (i + 1);
            double xi = lx[i], yi = ly[i], xj = lx[j], yj = ly[j];
            if ((yi <= py && py < yj) || (yj <= py && py < yi)) {
                /* Canonicalize edge direction (y_lo < y_hi) so reversed shared edges produce bit-exact xs */
                if (yi > yj) {
                    double tx = xi, ty = yi;
                    xi = xj; yi = yj;
                    xj = tx; yj = ty;
                }
                double t = (py - yi) / (yj - yi);
                xs[nx++] = xi + t * (xj - xi);
            }
        }
        if (nx < 2) continue;
        for (int i = 1; i < nx; i++) {
            double key = xs[i];
            int k = i - 1;
            while (k >= 0 && xs[k] > key) {
                xs[k + 1] = xs[k];
                k--;
            }
            xs[k + 1] = key;
        }
        uint8_t *row = out_mask + (size_t)y * (size_t)bw;
        for (int i = 0; i + 1 < nx; i += 2) {
            /* Pixel centers x + 0.5 strictly inside [xs[i], xs[i+1]) -> ceil(xs[i] - 0.5) .. ceil(xs[i+1] - 0.5) */
            double sx_d = kp_clamp_d(kp_ceil_d(xs[i] - 0.5), 0.0, (double)bw);
            double ex_d = kp_clamp_d(kp_ceil_d(xs[i + 1] - 0.5), 0.0, (double)bw);
            int sx = (int)sx_d;
            int ex = (int)ex_d;
            if (sx < 0) sx = 0;
            if (ex > bw) ex = bw;
            if (ex > sx) {
                memset(row + sx, 255, (size_t)(ex - sx));
            }
        }
    }

    free(lx); free(ly); free(xs);
    return 0;
}

/* =========================================================================
 * Magi-Inspired Topological DAG & Recursive-Cut Panel Reading-Order Engine
 * (L1 — callable by both L4 kp_panels.c and L5 kp_pack.c without cycles!)
 * ========================================================================= */

typedef struct { double x0, y0, x1, y1; } kp_rect_d;

static kp_rect_d kp_erode_rect_d(kp_rect_d r, double factor) {
    double w = r.x1 - r.x0; if (w < 1e-6) w = 1e-6;
    double h = r.y1 - r.y0; if (h < 1e-6) h = 1e-6;
    double cx = 0.5 * (r.x0 + r.x1), cy = 0.5 * (r.y0 + r.y1);
    double ew = (w < h) ? (factor * (w / h)) : factor;
    double eh = (w < h) ? factor : (factor * (h / w));
    double nw = w * (1.0 - ew), nh = h * (1.0 - eh);
    kp_rect_d out = { cx - 0.5 * nw, cy - 0.5 * nh, cx + 0.5 * nw, cy + 0.5 * nh };
    return out;
}

static double kp_box_dist_d(kp_rect_d a, kp_rect_d b) {
    double dx = 0.0, dy = 0.0;
    if (a.x0 - b.x1 > dx) dx = a.x0 - b.x1;
    if (b.x0 - a.x1 > dx) dx = b.x0 - a.x1;
    if (a.y0 - b.y1 > dy) dy = a.y0 - b.y1;
    if (b.y0 - a.y1 > dy) dy = b.y0 - a.y1;
    return kp_sqrt_d(dx * dx + dy * dy);
}

static int kp_box_inter_d(kp_rect_d a, kp_rect_d b) {
    return (a.x0 <= b.x1 && b.x0 <= a.x1 && a.y0 <= b.y1 && b.y0 <= a.y1);
}

static int kp_merge_ranges_d(double *s, double *e, int m) {
    if (m <= 1) return m;
    for (int i = 1; i < m; i++) {
        double ks = s[i], ke = e[i];
        int j = i - 1;
        while (j >= 0 && (s[j] > ks || (s[j] == ks && e[j] > ke))) {
            s[j + 1] = s[j]; e[j + 1] = e[j]; j--;
        }
        s[j + 1] = ks; e[j + 1] = ke;
    }
    int out = 1;
    for (int i = 1; i < m; i++) {
        if (s[i] > e[out - 1]) {
            s[out] = s[i]; e[out] = e[i]; out++;
        } else if (e[i] > e[out - 1]) {
            e[out - 1] = e[i];
        }
    }
    return out;
}

static int kp_resolve_diag_cuts(int a, int b, const kp_rect_d *rects, int n, int rtl) {
    kp_rect_d *cur = (kp_rect_d *)malloc((size_t)n * sizeof(kp_rect_d));
    int *idxs = (int *)malloc((size_t)n * sizeof(int));
    double *rs = (double *)malloc((size_t)n * sizeof(double));
    double *re = (double *)malloc((size_t)n * sizeof(double));
    if (!cur || !idxs || !rs || !re) {
        free(cur); free(idxs); free(rs); free(re);
        return -1;
    }
    memcpy(cur, rects, (size_t)n * sizeof(kp_rect_d));
    int result = -1;
    for (int it = 0; it < 24 && result < 0; it++) {
        kp_rect_d ub = {
            cur[a].x0 < cur[b].x0 ? cur[a].x0 : cur[b].x0,
            cur[a].y0 < cur[b].y0 ? cur[a].y0 : cur[b].y0,
            cur[a].x1 > cur[b].x1 ? cur[a].x1 : cur[b].x1,
            cur[a].y1 > cur[b].y1 ? cur[a].y1 : cur[b].y1
        };
        int m = 0;
        for (int i = 0; i < n; i++) {
            if (kp_box_inter_d(cur[i], ub)) idxs[m++] = i;
        }
        for (int k = 0; k < m; k++) { rs[k] = cur[idxs[k]].y0; re[k] = cur[idxs[k]].y1; }
        int ny = kp_merge_ranges_d(rs, re, m);
        int ga = -1, gb = -1;
        for (int gi = 0; gi < ny; gi++) {
            for (int k = 0; k < m; k++) {
                int ii = idxs[k];
                if (rs[gi] <= cur[ii].y0 && cur[ii].y0 <= cur[ii].y1 && cur[ii].y1 <= re[gi]) {
                    if (ii == a) ga = gi;
                    if (ii == b) gb = gi;
                }
            }
        }
        if (ga >= 0 && gb >= 0 && ga != gb) { result = (ga < gb) ? 1 : 0; break; }

        for (int k = 0; k < m; k++) { rs[k] = cur[idxs[k]].x0; re[k] = cur[idxs[k]].x1; }
        int nx = kp_merge_ranges_d(rs, re, m);
        if (rtl) {
            for (int l = 0, r = nx - 1; l < r; l++, r--) {
                double ts = rs[l]; rs[l] = rs[r]; rs[r] = ts;
                double te = re[l]; re[l] = re[r]; re[r] = te;
            }
        }
        ga = -1; gb = -1;
        for (int gi = 0; gi < nx; gi++) {
            for (int k = 0; k < m; k++) {
                int ii = idxs[k];
                if (rs[gi] <= cur[ii].x0 && cur[ii].x0 <= cur[ii].x1 && cur[ii].x1 <= re[gi]) {
                    if (ii == a) ga = gi;
                    if (ii == b) gb = gi;
                }
            }
        }
        if (ga >= 0 && gb >= 0 && ga != gb) { result = (ga < gb) ? 1 : 0; break; }
        for (int i = 0; i < n; i++) cur[i] = kp_erode_rect_d(cur[i], 0.05);
    }
    free(cur); free(idxs); free(rs); free(re);
    return result;
}

static int kp_geom_cmp(const int *ba, const int *bb, int rtl) {
    int64_t ka[4] = { (int64_t)ba[1], rtl ? -(int64_t)ba[2] : (int64_t)ba[0], (int64_t)ba[3], rtl ? -(int64_t)ba[0] : (int64_t)ba[2] };
    int64_t kb[4] = { (int64_t)bb[1], rtl ? -(int64_t)bb[2] : (int64_t)bb[0], (int64_t)bb[3], rtl ? -(int64_t)bb[0] : (int64_t)bb[2] };
    for (int i = 0; i < 4; i++) {
        if (ka[i] != kb[i]) return (ka[i] < kb[i]) ? -1 : 1;
    }
    return 0;
}

static int kp_pairwise_precedes(int a, int b, const int *boxes4, const int *sub_ids, const kp_rect_d *rects, int n, int rtl) {
    const int *ba = boxes4 + (size_t)sub_ids[a] * 4u;
    const int *bb = boxes4 + (size_t)sub_ids[b] * 4u;
    double area_a = (double)(ba[2] - ba[0]) * (double)(ba[3] - ba[1]);
    double area_b = (double)(bb[2] - bb[0]) * (double)(bb[3] - bb[1]);
    if (area_a < 1.0) area_a = 1.0;
    if (area_b < 1.0) area_b = 1.0;

    int ix = (ba[2] < bb[2] ? ba[2] : bb[2]) - (ba[0] > bb[0] ? ba[0] : bb[0]);
    int iy = (ba[3] < bb[3] ? ba[3] : bb[3]) - (ba[1] > bb[1] ? ba[1] : bb[1]);
    if (ix > 0 && iy > 0) {
        double inter = (double)ix * (double)iy;
        if (inter / area_b >= 0.85 && area_a >= 1.8 * area_b) return 1;
        if (inter / area_a >= 0.85 && area_b >= 1.8 * area_a) return 0;
    }

    double ha = (double)(ba[3] - ba[1]); if (ha < 1.0) ha = 1.0;
    double hb = (double)(bb[3] - bb[1]); if (hb < 1.0) hb = 1.0;
    double min_h = (ha < hb) ? ha : hb;
    double v_ov = (double)((ba[3] < bb[3] ? ba[3] : bb[3]) - (ba[1] > bb[1] ? ba[1] : bb[1]));
    if (v_ov > 0.0 && v_ov < 0.25 * min_h) {
        double ya_m = 0.5 * (double)(ba[1] + ba[3]);
        double yb_m = 0.5 * (double)(bb[1] + bb[3]);
        double dy = ya_m - yb_m; if (dy < 0.0) dy = -dy;
        if (dy > 0.20 * min_h) return (ya_m < yb_m) ? 1 : 0;
    }

    kp_rect_d ra = rects[a], rb = rects[b];
    double cax = 0.5 * (ra.x0 + ra.x1), cay = 0.5 * (ra.y0 + ra.y1);
    double cbx = 0.5 * (rb.x0 + rb.x1), cby = 0.5 * (rb.y0 + rb.y1);
    double dcx = cax - cbx; if (dcx < 0.0) dcx = -dcx;
    double dcy = cay - cby; if (dcy < 0.0) dcy = -dcy;
    if (dcx < 1e-4 && dcy < 1e-4) {
        if (area_a != area_b) return (area_a > area_b) ? 1 : 0;
        int gc = kp_geom_cmp(ba, bb, rtl);
        if (gc != 0) return (gc < 0) ? 1 : 0;
        return (sub_ids[a] < sub_ids[b]) ? 1 : 0;
    }

    for (int it = 0; it < 24; it++) {
        int above_ab = (ra.y1 < rb.y0);
        int above_ba = (rb.y1 < ra.y0);
        int first_ab = rtl ? (ra.x0 > rb.x1) : (ra.x1 < rb.x0);
        int first_ba = rtl ? (rb.x0 > ra.x1) : (rb.x1 < ra.x0);
        if (above_ab && !first_ba) return 1;
        if (above_ba && !first_ab) return 0;
        if (first_ab && !above_ba) return 1;
        if (first_ba && !above_ab) return 0;
        if ((above_ba && first_ab) || (above_ab && first_ba)) {
            int cr = kp_resolve_diag_cuts(a, b, rects, n, rtl);
            if (cr >= 0) return cr;
            break;
        }
        ra = kp_erode_rect_d(ra, 0.05);
        rb = kp_erode_rect_d(rb, 0.05);
    }
    if (dcy > 1e-3) return (cay < cby) ? 1 : 0;
    return rtl ? (cax > cbx ? 1 : 0) : (cax < cbx ? 1 : 0);
}

static int kp_order_magi_dag(const int *boxes4, const int *raw_sub_ids, int n, int rtl, int tol, int *out_ids) {
    int *sub_ids = (int *)malloc((size_t)n * sizeof(int));
    kp_rect_d *rects = (kp_rect_d *)malloc((size_t)n * sizeof(kp_rect_d));
    uint8_t *adj = (uint8_t *)calloc((size_t)n * (size_t)n, 1u);
    double *wts = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    int *color = (int *)malloc((size_t)n * sizeof(int));
    int *path = (int *)malloc((size_t)n * sizeof(int));
    int *stk_u = (int *)malloc((size_t)n * sizeof(int));
    int *stk_v = (int *)malloc((size_t)n * sizeof(int));
    int *indeg = (int *)calloc((size_t)n, sizeof(int));
    int *ready = (int *)malloc((size_t)n * sizeof(int));
    uint8_t *seen = (uint8_t *)calloc((size_t)n, 1u);
    if (!sub_ids || !rects || !adj || !wts || !color || !path || !stk_u || !stk_v || !indeg || !ready || !seen) {
        free(sub_ids); free(rects); free(adj); free(wts); free(color); free(path);
        free(stk_u); free(stk_v); free(indeg); free(ready); free(seen);
        return -1;
    }
    memcpy(sub_ids, raw_sub_ids, (size_t)n * sizeof(int));
    for (int i = 1; i < n; i++) {
        int key = sub_ids[i];
        const int *bk = boxes4 + (size_t)key * 4u;
        int j = i - 1;
        while (j >= 0 && kp_geom_cmp(boxes4 + (size_t)sub_ids[j] * 4u, bk, rtl) > 0) {
            sub_ids[j + 1] = sub_ids[j];
            j--;
        }
        sub_ids[j + 1] = key;
    }

    for (int i = 0; i < n; i++) {
        const int *b = boxes4 + (size_t)sub_ids[i] * 4u;
        kp_rect_d r = { (double)b[0], (double)b[1], (double)b[2], (double)b[3] };
        rects[i] = kp_erode_rect_d(r, 0.05);
    }
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            int prec = kp_pairwise_precedes(i, j, boxes4, sub_ids, rects, n, rtl);
            int u = prec ? i : j, v = prec ? j : i;
            adj[(size_t)u * (size_t)n + (size_t)v] = 1u;
            wts[(size_t)u * (size_t)n + (size_t)v] = kp_box_dist_d(rects[u], rects[v]);
        }
    }

    for (int iter = 0; iter < n * n; iter++) {
        memset(color, 0, (size_t)n * sizeof(int));
        int cyc_len = 0;
        int cyc_start = 0;
        for (int st = 0; st < n && cyc_len == 0; st++) {
            if (color[st] != 0) continue;
            color[st] = 1;
            int plen = 1; path[0] = st;
            int sp = 1; stk_u[0] = st; stk_v[0] = 0;
            while (sp > 0 && cyc_len == 0) {
                int u = stk_u[sp - 1];
                int v = stk_v[sp - 1];
                while (v < n && !adj[(size_t)u * (size_t)n + (size_t)v]) v++;
                if (v >= n) {
                    color[u] = 2;
                    plen--;
                    sp--;
                } else {
                    stk_v[sp - 1] = v + 1;
                    if (color[v] == 1) {
                        for (int k = 0; k < plen; k++) {
                            if (path[k] == v) { cyc_start = k; cyc_len = plen - k; break; }
                        }
                    } else if (color[v] == 0) {
                        color[v] = 1;
                        path[plen++] = v;
                        stk_u[sp] = v;
                        stk_v[sp] = 0;
                        sp++;
                    }
                }
            }
        }
        if (cyc_len == 0) break;
        int wu = path[cyc_start], wv = path[cyc_start + (1 % cyc_len)];
        double bw = wts[(size_t)wu * (size_t)n + (size_t)wv];
        for (int k = 1; k < cyc_len; k++) {
            int eu = path[cyc_start + k];
            int ev = path[cyc_start + ((k + 1) % cyc_len)];
            double ew = wts[(size_t)eu * (size_t)n + (size_t)ev];
            int better = 0;
            if (ew > bw) {
                better = 1;
            } else if (ew == bw) {
                int c0 = kp_geom_cmp(boxes4 + (size_t)sub_ids[eu] * 4u, boxes4 + (size_t)sub_ids[wu] * 4u, rtl);
                if (c0 > 0) better = 1;
                else if (c0 == 0 && kp_geom_cmp(boxes4 + (size_t)sub_ids[ev] * 4u, boxes4 + (size_t)sub_ids[wv] * 4u, rtl) > 0) better = 1;
            }
            if (better) { wu = eu; wv = ev; bw = ew; }
        }
        adj[(size_t)wu * (size_t)n + (size_t)wv] = 0u;
    }

    for (int u = 0; u < n; u++) {
        for (int v = 0; v < n; v++) {
            if (adj[(size_t)u * (size_t)n + (size_t)v]) indeg[v]++;
        }
    }
    int rlen = 0;
    int min_y = boxes4[(size_t)sub_ids[0] * 4u + 1u];
    for (int i = 0; i < n; i++) {
        int y0 = boxes4[(size_t)sub_ids[i] * 4u + 1u];
        if (y0 < min_y) min_y = y0;
        if (indeg[i] == 0) ready[rlen++] = i;
    }
    int64_t tier_step = (int64_t)tol * 3LL;
    if (tier_step < 24LL) tier_step = 24LL;
    int olen = 0;
    while (rlen > 0) {
        int best_k = 0;
        for (int k = 1; k < rlen; k++) {
            int ia = ready[k], ib = ready[best_k];
            const int *ba = boxes4 + (size_t)sub_ids[ia] * 4u;
            const int *bb = boxes4 + (size_t)sub_ids[ib] * 4u;
            int64_t ta = ((int64_t)ba[1] - (int64_t)min_y) / tier_step;
            int64_t tb = ((int64_t)bb[1] - (int64_t)min_y) / tier_step;
            int less = 0;
            if (ta != tb) less = (ta < tb);
            else {
                int64_t xa = rtl ? -((int64_t)ba[0] + (int64_t)ba[2]) : ((int64_t)ba[0] + (int64_t)ba[2]);
                int64_t xb = rtl ? -((int64_t)bb[0] + (int64_t)bb[2]) : ((int64_t)bb[0] + (int64_t)bb[2]);
                if (xa != xb) less = (xa < xb);
                else if (ba[1] != bb[1]) less = (ba[1] < bb[1]);
                else {
                    int ea = rtl ? -ba[2] : ba[0];
                    int eb = rtl ? -bb[2] : bb[0];
                    if (ea != eb) less = (ea < eb);
                    else less = (kp_geom_cmp(ba, bb, rtl) < 0);
                }
            }
            if (less) best_k = k;
        }
        int u = ready[best_k];
        for (int k = best_k; k + 1 < rlen; k++) ready[k] = ready[k + 1];
        rlen--;
        out_ids[olen++] = sub_ids[u];
        seen[u] = 1u;
        for (int v = 0; v < n; v++) {
            if (adj[(size_t)u * (size_t)n + (size_t)v]) {
                indeg[v]--;
                if (indeg[v] == 0) ready[rlen++] = v;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        if (!seen[i]) out_ids[olen++] = sub_ids[i];
    }

    free(sub_ids); free(rects); free(adj); free(wts); free(color); free(path);
    free(stk_u); free(stk_v); free(indeg); free(ready); free(seen);
    return 0;
}

static int kp_is_pure_vstack(const int *boxes4, const int *ids, int m, int tol, double *out_med) {
    if (m < 4) return 0;
    int min_x0 = boxes4[(size_t)ids[0] * 4u], max_x1 = boxes4[(size_t)ids[0] * 4u + 2u];
    for (int i = 1; i < m; i++) {
        int x0 = boxes4[(size_t)ids[i] * 4u], x1 = boxes4[(size_t)ids[i] * 4u + 2u];
        if (x0 < min_x0) min_x0 = x0;
        if (x1 > max_x1) max_x1 = x1;
    }
    int col_w = max_x1 - min_x0;
    if (col_w < 1) col_w = 1;
    int *by_y = (int *)malloc((size_t)m * sizeof(int));
    int *gaps = (int *)malloc((size_t)(m - 1) * sizeof(int));
    if (!by_y || !gaps) { free(by_y); free(gaps); return 0; }
    memcpy(by_y, ids, (size_t)m * sizeof(int));
    for (int i = 1; i < m; i++) {
        int key = by_y[i], ky = boxes4[(size_t)key * 4u + 1u];
        int j = i - 1;
        while (j >= 0 && boxes4[(size_t)by_y[j] * 4u + 1u] > ky) { by_y[j + 1] = by_y[j]; j--; }
        by_y[j + 1] = key;
    }
    for (int k = 0; k < m; k++) {
        const int *b = boxes4 + (size_t)by_y[k] * 4u;
        double min_w_f = (k == 0 && m >= 5) ? 0.55 : 0.70;
        if ((double)(b[2] - b[0]) < min_w_f * (double)col_w) { free(by_y); free(gaps); return 0; }
    }
    int ok = 1;
    for (int k = 1; k < m; k++) {
        int g = boxes4[(size_t)by_y[k] * 4u + 1u] - boxes4[(size_t)by_y[k - 1] * 4u + 3u];
        if (g < -tol) { ok = 0; break; }
        gaps[k - 1] = (g > 0) ? g : 0;
    }
    if (ok) {
        int ng = m - 1;
        for (int i = 1; i < ng; i++) {
            int key = gaps[i], j = i - 1;
            while (j >= 0 && gaps[j] > key) { gaps[j + 1] = gaps[j]; j--; }
            gaps[j + 1] = key;
        }
        *out_med = (ng & 1) ? (double)gaps[ng / 2] : 0.5 * (double)(gaps[ng / 2 - 1] + gaps[ng / 2]);
    }
    free(by_y); free(gaps);
    return ok;
}

static void kp_sort_ids_2k(const int *boxes4, int *ids, int n, int mode) {
    for (int i = 1; i < n; i++) {
        int key = ids[i];
        const int *bk = boxes4 + (size_t)key * 4u;
        int j = i - 1;
        while (j >= 0) {
            const int *bj = boxes4 + (size_t)ids[j] * 4u;
            int gt = 0;
            if (mode == 0) gt = (bj[0] > bk[0]);
            else if (mode == 1) gt = (bj[1] > bk[1] || (bj[1] == bk[1] && bj[3] > bk[3]));
            else if (mode == 2) gt = (bj[2] < bk[2] || (bj[2] == bk[2] && bj[0] < bk[0]));
            else gt = (bj[0] > bk[0] || (bj[0] == bk[0] && bj[2] > bk[2]));
            if (!gt) break;
            ids[j + 1] = ids[j];
            j--;
        }
        ids[j + 1] = key;
    }
}

static int kp_order_recursive(const int *boxes4, const int *ids, int n, int rtl, int tol, int *out_ids) {
    if (n <= 1) {
        if (n == 1) out_ids[0] = ids[0];
        return 0;
    }
    int *tmp = (int *)malloc((size_t)n * sizeof(int));
    if (!tmp) return -1;

    /* 1) Dual-column 4-koma guard */
    if (n >= 8) {
        memcpy(tmp, ids, (size_t)n * sizeof(int));
        kp_sort_ids_2k(boxes4, tmp, n, 0);
        int reach = boxes4[(size_t)tmp[0] * 4u + 2u];
        int best_i = -1, best_gap = -1;
        for (int i = 1; i < n; i++) {
            int gap_x = boxes4[(size_t)tmp[i] * 4u] - reach;
            if (gap_x >= -tol) {
                double hl = 0.0, hr = 0.0;
                if (kp_is_pure_vstack(boxes4, tmp, i, tol, &hl) && kp_is_pure_vstack(boxes4, tmp + i, n - i, tol, &hr)) {
                    double med_h = 0.5 * (hl + hr);
                    if (med_h < 1.0) med_h = 1.0;
                    double min_g = (2.0 * (double)tol > 1.65 * med_h) ? (2.0 * (double)tol) : (1.65 * med_h);
                    if ((double)gap_x >= min_g && (best_i < 0 || gap_x > best_gap)) {
                        best_i = i;
                        best_gap = gap_x;
                    }
                }
            }
            int x1 = boxes4[(size_t)tmp[i] * 4u + 2u];
            if (x1 > reach) reach = x1;
        }
        if (best_i > 0) {
            int rc;
            if (rtl) {
                rc = kp_order_recursive(boxes4, tmp + best_i, n - best_i, rtl, tol, out_ids);
                if (rc == 0) rc = kp_order_recursive(boxes4, tmp, best_i, rtl, tol, out_ids + (n - best_i));
            } else {
                rc = kp_order_recursive(boxes4, tmp, best_i, rtl, tol, out_ids);
                if (rc == 0) rc = kp_order_recursive(boxes4, tmp + best_i, n - best_i, rtl, tol, out_ids + best_i);
            }
            free(tmp);
            return rc;
        }
    }

    /* 2) Clean horizontal tier cut */
    memcpy(tmp, ids, (size_t)n * sizeof(int));
    kp_sort_ids_2k(boxes4, tmp, n, 1);
    int reach_y = boxes4[(size_t)tmp[0] * 4u + 3u];
    for (int i = 1; i < n; i++) {
        int y0 = boxes4[(size_t)tmp[i] * 4u + 1u];
        int y1 = boxes4[(size_t)tmp[i] * 4u + 3u];
        if ((int64_t)y0 >= (int64_t)reach_y - (int64_t)tol && y1 > reach_y) {
            int rc = kp_order_recursive(boxes4, tmp, i, rtl, tol, out_ids);
            if (rc == 0) rc = kp_order_recursive(boxes4, tmp + i, n - i, rtl, tol, out_ids + i);
            free(tmp);
            return rc;
        }
        if (y1 > reach_y) reach_y = y1;
    }

    /* 3) Clean vertical column cut (mirror-symmetric leading-side peel) */
    int *by_x = (int *)malloc((size_t)n * sizeof(int));
    if (!by_x) { free(tmp); return -1; }
    memcpy(by_x, ids, (size_t)n * sizeof(int));
    if (rtl) {
        kp_sort_ids_2k(boxes4, by_x, n, 2);
        int reach_l = boxes4[(size_t)by_x[0] * 4u];
        for (int i = 1; i < n; i++) {
            int x0 = boxes4[(size_t)by_x[i] * 4u];
            int x1 = boxes4[(size_t)by_x[i] * 4u + 2u];
            if ((int64_t)x1 <= (int64_t)reach_l + (int64_t)tol && x0 < reach_l) {
                int rc = kp_order_recursive(boxes4, by_x, i, rtl, tol, out_ids);
                if (rc == 0) rc = kp_order_recursive(boxes4, by_x + i, n - i, rtl, tol, out_ids + i);
                free(by_x); free(tmp);
                return rc;
            }
            if (x0 < reach_l) reach_l = x0;
        }
    } else {
        kp_sort_ids_2k(boxes4, by_x, n, 3);
        int reach_r = boxes4[(size_t)by_x[0] * 4u + 2u];
        for (int i = 1; i < n; i++) {
            int x0 = boxes4[(size_t)by_x[i] * 4u];
            int x1 = boxes4[(size_t)by_x[i] * 4u + 2u];
            if ((int64_t)x0 >= (int64_t)reach_r - (int64_t)tol && x1 > reach_r) {
                int rc = kp_order_recursive(boxes4, by_x, i, rtl, tol, out_ids);
                if (rc == 0) rc = kp_order_recursive(boxes4, by_x + i, n - i, rtl, tol, out_ids + i);
                free(by_x); free(tmp);
                return rc;
            }
            if (x1 > reach_r) reach_r = x1;
        }
    }

    /* 3b) Nearly-clean vertical 2-column split */
    if (n >= 4) {
        int min_y_all = boxes4[(size_t)ids[0] * 4u + 1u], max_y_all = boxes4[(size_t)ids[0] * 4u + 3u];
        for (int i = 1; i < n; i++) {
            int y0 = boxes4[(size_t)ids[i] * 4u + 1u], y1 = boxes4[(size_t)ids[i] * 4u + 3u];
            if (y0 < min_y_all) min_y_all = y0;
            if (y1 > max_y_all) max_y_all = y1;
        }
        int span_h = max_y_all - min_y_all;
        if (span_h < 1) span_h = 1;
        memcpy(by_x, ids, (size_t)n * sizeof(int));
        for (int i = 1; i < n; i++) {
            int key = by_x[i];
            const int *bk = boxes4 + (size_t)key * 4u;
            int km = rtl ? -(bk[0] + bk[2]) : (bk[0] + bk[2]);
            int j = i - 1;
            while (j >= 0) {
                const int *bj = boxes4 + (size_t)by_x[j] * 4u;
                int jm = rtl ? -(bj[0] + bj[2]) : (bj[0] + bj[2]);
                if (jm < km || (jm == km && kp_geom_cmp(bj, bk, rtl) <= 0)) break;
                by_x[j + 1] = by_x[j];
                j--;
            }
            by_x[j + 1] = key;
        }
        int best_ci = -1, best_ov = 1 << 30;
        for (int i = 1; i < n; i++) {
            int l_x0 = boxes4[(size_t)by_x[0] * 4u], l_x1 = boxes4[(size_t)by_x[0] * 4u + 2u];
            int l_y0 = boxes4[(size_t)by_x[0] * 4u + 1u], l_y1 = boxes4[(size_t)by_x[0] * 4u + 3u];
            for (int k = 1; k < i; k++) {
                const int *b = boxes4 + (size_t)by_x[k] * 4u;
                if (b[0] < l_x0) l_x0 = b[0];
                if (b[2] > l_x1) l_x1 = b[2];
                if (b[1] < l_y0) l_y0 = b[1];
                if (b[3] > l_y1) l_y1 = b[3];
            }
            int r_x0 = boxes4[(size_t)by_x[i] * 4u], r_x1 = boxes4[(size_t)by_x[i] * 4u + 2u];
            int r_y0 = boxes4[(size_t)by_x[i] * 4u + 1u], r_y1 = boxes4[(size_t)by_x[i] * 4u + 3u];
            for (int k = i + 1; k < n; k++) {
                const int *b = boxes4 + (size_t)by_x[k] * 4u;
                if (b[0] < r_x0) r_x0 = b[0];
                if (b[2] > r_x1) r_x1 = b[2];
                if (b[1] < r_y0) r_y0 = b[1];
                if (b[3] > r_y1) r_y1 = b[3];
            }
            int ov = rtl ? (r_x1 - l_x0) : (l_x1 - r_x0);
            int w_l = l_x1 - l_x0, w_r = r_x1 - r_x0;
            int min_cw = (w_l < w_r) ? w_l : w_r;
            if (min_cw < 1) min_cw = 1;
            int lim = (int)(0.09 * (double)min_cw);
            if (lim < tol) lim = tol;
            int h_l = l_y1 - l_y0, h_r = r_y1 - r_y0;
            int l_ok = (i >= 2 && h_l * 10 >= span_h * 7) || (i == 1 && h_l * 10 >= span_h * 8);
            int r_ok = ((n - i) >= 2 && h_r * 10 >= span_h * 7) || ((n - i) == 1 && h_r * 10 >= span_h * 8);
            if (ov <= lim && l_ok && r_ok && ov < best_ov) {
                best_ov = ov;
                best_ci = i;
            }
        }
        if (best_ci > 0) {
            int rc = kp_order_recursive(boxes4, by_x, best_ci, rtl, tol, out_ids);
            if (rc == 0) rc = kp_order_recursive(boxes4, by_x + best_ci, n - best_ci, rtl, tol, out_ids + best_ci);
            free(by_x); free(tmp);
            return rc;
        }
    }
    free(by_x);

    /* 4) Interlocking / overlapping cluster -> bounded Magi DAG on `by_y` (`tmp`) */
    int rc = kp_order_magi_dag(boxes4, tmp, n, rtl, tol, out_ids);
    free(tmp);
    return rc;
}

KP_API int order_panel_boxes_c(
    const int *boxes4,
    int n,
    int rtl,
    int tol,
    int *out_order
) {
    if (n < 0 || n > 4096 || tol < 0 || tol > KOMAPRESS_MAX_DIM) return -1;
    if (n == 0) return 0;
    if (!boxes4 || !out_order || !kp_boxes4_valid(boxes4, n)) return -1;
    if (n == 1) { out_order[0] = 0; return 0; }
    int *ids = (int *)malloc((size_t)n * sizeof(int));
    if (!ids) return -1;
    for (int i = 0; i < n; i++) ids[i] = i;
    int rc = kp_order_recursive(boxes4, ids, n, rtl ? 1 : 0, tol, out_order);
    free(ids);
    return rc;
}
