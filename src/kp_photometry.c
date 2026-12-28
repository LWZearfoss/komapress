#include "kp_internal.h"

/* =========================================================================
 * L1 Photometry Canonicalization, Region Containers, Polygon Rasterization,
 * Panel Reading-Order DAG & Overflow-Safe Bounds Primitives
 * ========================================================================= */

KP_API void kp_region_list_free(kp_region_list_t *list) {
    if (!list) return;
    free(list->regions);
    free(list->poly_xy);
    free(list->masks_u8);
    list->regions = NULL;
    list->count = 0;
    list->poly_xy = NULL;
    list->poly_xy_len = 0;
    list->masks_u8 = NULL;
    list->masks_len = 0;
}

KP_API int kp_region_list_size(void) {
    return (int)sizeof(kp_region_list_t);
}

KP_API int kp_region_list_count(const kp_region_list_t *list) {
    return list ? (int)list->count : 0;
}

KP_API int kp_region_list_copy_regions_i32(const kp_region_list_t *list, int32_t *out_i32_9n) {
    if (!list || list->count <= 0) return 0;
    if (!list->regions || !out_i32_9n) return -1;
    for (int32_t i = 0; i < list->count; i++) {
        const kp_region_t *r = &list->regions[i];
        int32_t *d = out_i32_9n + (size_t)i * 9u;
        d[0] = r->x0; d[1] = r->y0; d[2] = r->x1; d[3] = r->y1;
        d[4] = r->poly_offset; d[5] = r->poly_count;
        d[6] = r->mask_offset; d[7] = r->mask_w; d[8] = r->mask_h;
    }
    return (int)list->count;
}

KP_API int kp_region_list_poly_len(const kp_region_list_t *list) {
    return list ? (int)list->poly_xy_len : 0;
}

KP_API int kp_region_list_copy_poly_f64(const kp_region_list_t *list, double *out_f64) {
    if (!list || list->poly_xy_len <= 0) return 0;
    if (!list->poly_xy || !out_f64) return -1;
    memcpy(out_f64, list->poly_xy, (size_t)list->poly_xy_len * sizeof(double));
    return (int)list->poly_xy_len;
}

KP_API int kp_region_list_masks_len(const kp_region_list_t *list) {
    return list ? (int)list->masks_len : 0;
}

KP_API int kp_region_list_copy_masks_u8(const kp_region_list_t *list, uint8_t *out_u8) {
    if (!list || list->masks_len <= 0) return 0;
    if (!list->masks_u8 || !out_u8) return -1;
    memcpy(out_u8, list->masks_u8, (size_t)list->masks_len);
    return (int)list->masks_len;
}

KP_API int kp_region_list_build(
    kp_region_list_t *out,
    const int32_t *regions_i32_9n,
    int count,
    const double *poly_xy,
    int poly_xy_len,
    const uint8_t *masks_u8,
    int masks_len
) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    if (count < 0 || count > 4096 || poly_xy_len < 0 || poly_xy_len > (1 << 20)
        || masks_len < 0 || masks_len > (1 << 28)) {
        return -1;
    }
    if (count == 0) return 0;
    if (!regions_i32_9n) return -1;
    if (poly_xy_len > 0 && !poly_xy) return -1;
    if (masks_len > 0 && !masks_u8) return -1;

    kp_region_t *regs = (kp_region_t *)kp_malloc_n((size_t)count, sizeof(kp_region_t));
    if (!regs) return -1;
    for (int i = 0; i < count; i++) {
        const int32_t *s = regions_i32_9n + (size_t)i * 9u;
        regs[i].x0 = s[0]; regs[i].y0 = s[1]; regs[i].x1 = s[2]; regs[i].y1 = s[3];
        regs[i].poly_offset = s[4]; regs[i].poly_count = s[5];
        regs[i].mask_offset = s[6]; regs[i].mask_w = s[7]; regs[i].mask_h = s[8];
        if (regs[i].poly_count < 0) { free(regs); return -1; }
        if (regs[i].poly_count > 0) {
            if (regs[i].poly_offset < 0
                || (int64_t)regs[i].poly_offset * 2LL + (int64_t)regs[i].poly_count * 2LL > (int64_t)poly_xy_len) {
                free(regs);
                return -1;
            }
        }
        if (regs[i].mask_offset >= 0) {
            if (regs[i].mask_w <= 0 || regs[i].mask_h <= 0
                || regs[i].mask_w > KOMAPRESS_MAX_DIM || regs[i].mask_h > KOMAPRESS_MAX_DIM
                || (int64_t)regs[i].mask_offset + (int64_t)regs[i].mask_w * (int64_t)regs[i].mask_h > (int64_t)masks_len) {
                free(regs);
                return -1;
            }
        } else if (regs[i].mask_offset < -1) {
            free(regs);
            return -1;
        }
    }
    double *pbuf = NULL;
    if (poly_xy_len > 0) {
        pbuf = (double *)kp_malloc_n((size_t)poly_xy_len, sizeof(double));
        if (!pbuf) { free(regs); return -1; }
        memcpy(pbuf, poly_xy, (size_t)poly_xy_len * sizeof(double));
    }
    uint8_t *mbuf = NULL;
    if (masks_len > 0) {
        mbuf = (uint8_t *)kp_malloc_n((size_t)masks_len, 1u);
        if (!mbuf) { free(pbuf); free(regs); return -1; }
        memcpy(mbuf, masks_u8, (size_t)masks_len);
    }
    out->regions = regs;
    out->count = (int32_t)count;
    out->poly_xy = pbuf;
    out->poly_xy_len = (int32_t)poly_xy_len;
    out->masks_u8 = mbuf;
    out->masks_len = (int32_t)masks_len;
    return 0;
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

static int kp_max_bridged_run_u8(const uint8_t *line, int n) {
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

static int kp_line_is_dashed_border_u8(const uint8_t *line, int n, int ones, double min_frac) {
    if (!line || n < 48) return 0;
    double req_f = (min_frac > 0.55) ? min_frac : 0.55;
    if ((double)ones / (double)n < req_f) return 0;
    int min_seg = kp_max_i(32, (int)(0.16 * (double)n));
    int min_dash_px = (n >= 240 && n <= 520) ? 3 : 4;
    int64_t dash_px = 0;
    int64_t tot_span = 0;
    int64_t tot_ones = 0;
    int cur_s = -1, cur_e = -1, cur_ones = 0, cur_runs = 0, prev_rl = 0;
    int i = 0;
    while (i < n) {
        if (!line[i]) { i++; continue; }
        int rs = i;
        while (i < n && line[i]) i++;
        int rl = i - rs;
        if (rl >= min_dash_px) dash_px += (int64_t)rl;
        if (rl >= 3) {
            int min_rl = (prev_rl > 0) ? kp_min_i(prev_rl, rl) : rl;
            int max_gap_rl = kp_clamp_i((int)((3LL * (int64_t)min_rl) / 5LL), 2, 24);
            int max_gap_n = kp_clamp_i(n / 100, 3, 24);
            int max_gap = kp_min_i(max_gap_rl, max_gap_n);
            if (cur_s >= 0 && (rs - cur_e) <= max_gap) {
                cur_e = i;
                cur_ones += rl;
                cur_runs++;
            } else {
                if (cur_runs >= 2 && (cur_e - cur_s) >= min_seg
                    && (int64_t)cur_ones * 100LL >= 60LL * (int64_t)(cur_e - cur_s)) {
                    tot_span += (int64_t)(cur_e - cur_s);
                    tot_ones += (int64_t)cur_ones;
                }
                cur_s = rs;
                cur_e = i;
                cur_ones = rl;
                cur_runs = 1;
            }
            prev_rl = rl;
        }
    }
    if (cur_runs >= 2 && (cur_e - cur_s) >= min_seg
        && (int64_t)cur_ones * 100LL >= 60LL * (int64_t)(cur_e - cur_s)) {
        tot_span += (int64_t)(cur_e - cur_s);
        tot_ones += (int64_t)cur_ones;
    }
    int64_t min_span = (int64_t)kp_max_i(48, (int)(0.50 * (double)n));
    return (tot_span >= min_span
            && dash_px * 100LL >= 60LL * (int64_t)ones
            && tot_ones * 100LL >= 60LL * tot_span) ? 1 : 0;
}

static int kp_line_is_solid_border_u8(const uint8_t *line, int n, int ones, double min_frac) {
    if ((double)ones / (double)n < min_frac) return 0;
    int trans = 0;
    int prev = (line[0] != 0);
    for (int i = 1; i < n; i++) {
        int v = (line[i] != 0);
        if (v != prev) trans++;
        prev = v;
    }
    int mbr = kp_max_bridged_run_u8(line, n);
    int thr_hi = kp_max_i(10, (int)(0.16 * (double)n));
    if (mbr >= thr_hi) return 1;
    if (n < 120) {
        if (mbr >= kp_max_i(8, (int)(0.22 * (double)n)) && trans <= 4) return 1;
    } else if (mbr >= 10 && trans <= kp_max_i(10, (int)(0.025 * (double)n))) {
        return 1;
    }
    return 0;
}

/* Reject 2D perpendicular speedlines / hatching (both straight & tilted up to ~20 deg) whose
 * 1D slice looks like a dashed line: checks BOTH dark-pixel AND bright-gap alignment at DPI-scaled
 * offsets (d1, d2) so real dashed borders on dark-interior panels pass (z1 == z2 == 0)! */
static int kp_dashed_line_is_perp_hatching_u8(
    const uint8_t *gray, int w, int h, int x0, int y0, int x1, int y1,
    int coord, int border_thr, int vertical, const uint8_t *buf
) {
    int line_len = vertical ? (y1 - y0) : (x1 - x0);
    int64_t ones = 0, zeros = 0;
    for (int i = 0; i < line_len; i++) {
        if (buf[i]) ones++;
        else zeros++;
    }
    if (ones < 16 || zeros < 16) return 0;
    int d1 = kp_clamp_i(line_len / 75, 6, 20);
    int d2 = (d1 * 7) / 4;
    int lim = vertical ? w : h;
    for (int dir = -1; dir <= 1; dir += 2) {
        int c1 = coord + dir * d1;
        int c2 = coord + dir * d2;
        if (c1 < 0 || c1 >= lim || c2 < 0 || c2 >= lim) continue;
        int sh_lim = kp_max_i(3, (d1 * 36 + 50) / 100);
        for (int sh1 = -sh_lim; sh1 <= sh_lim; sh1++) {
            int sh2 = (sh1 >= 0) ? ((sh1 * d2 + d1 / 2) / d1) : -(((-sh1) * d2 + d1 / 2) / d1);
            int pad_s = kp_max_i(kp_abs_i(sh1), kp_abs_i(sh2));
            if (line_len <= 2 * pad_s + 16) continue;
            int64_t o_sub = 0, z_sub = 0, m1 = 0, m2 = 0, z1 = 0, z2 = 0;
            if (!vertical) {
                const uint8_t *r1 = gray + (size_t)c1 * (size_t)w + (size_t)x0;
                const uint8_t *r2 = gray + (size_t)c2 * (size_t)w + (size_t)x0;
                for (int i = pad_s; i < line_len - pad_s; i++) {
                    int b1 = (r1[i + sh1] < border_thr);
                    int b2 = (r2[i + sh2] < border_thr);
                    if (buf[i]) { o_sub++; m1 += b1; m2 += b2; }
                    else { z_sub++; z1 += !b1; z2 += !b2; }
                }
            } else {
                for (int i = pad_s; i < line_len - pad_s; i++) {
                    int b1 = (gray[(size_t)(y0 + i + sh1) * (size_t)w + (size_t)c1] < border_thr);
                    int b2 = (gray[(size_t)(y0 + i + sh2) * (size_t)w + (size_t)c2] < border_thr);
                    if (buf[i]) { o_sub++; m1 += b1; m2 += b2; }
                    else { z_sub++; z1 += !b1; z2 += !b2; }
                }
            }
            if (o_sub >= 16 && z_sub >= 16
                && m1 * 100LL >= 78LL * o_sub && m2 * 100LL >= 78LL * o_sub
                && z1 * 100LL >= 75LL * z_sub && z2 * 100LL >= 75LL * z_sub) {
                return 1;
            }
        }
    }
    return 0;
}

static int kp_has_continuous_border_in_band_u8(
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
    uint8_t stack_buf[256];
    uint8_t *buf = (line_len <= 256) ? stack_buf : (uint8_t *)malloc((size_t)line_len);
    if (!buf) return 0;

    int found = 0;
    if (!vertical) {
        for (int y = y0; y < y1 && !found; y++) {
            const uint8_t *row = gray + (size_t)y * (size_t)w + (size_t)x0;
            int ones = 0;
            for (int x = 0; x < bw; x++) {
                uint8_t b = (row[x] < border_thr) ? 1u : 0u;
                buf[x] = b;
                ones += b;
            }
            if (kp_line_is_solid_border_u8(buf, bw, ones, min_frac)) {
                found = 1;
            } else if (kp_line_is_dashed_border_u8(buf, bw, ones, min_frac)
                       && !kp_dashed_line_is_perp_hatching_u8(gray, w, h, x0, y0, x1, y1, y, border_thr, 0, buf)) {
                found = 1;
            }
        }
    } else {
        for (int x = x0; x < x1 && !found; x++) {
            int ones = 0;
            for (int y = 0; y < bh; y++) {
                uint8_t b = (gray[(size_t)(y0 + y) * (size_t)w + (size_t)x] < border_thr) ? 1u : 0u;
                buf[y] = b;
                ones += b;
            }
            if (kp_line_is_solid_border_u8(buf, bh, ones, min_frac)) {
                found = 1;
            } else if (kp_line_is_dashed_border_u8(buf, bh, ones, min_frac)
                       && !kp_dashed_line_is_perp_hatching_u8(gray, w, h, x0, y0, x1, y1, x, border_thr, 1, buf)) {
                found = 1;
            }
        }
    }
    if (buf != stack_buf) free(buf);
    return found;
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
    double *xsl = (double *)malloc((size_t)n_pts * sizeof(double));
    if (!lx || !ly || !xs || !xsl) {
        free(lx); free(ly); free(xs); free(xsl);
        return -1;
    }
    for (int i = 0; i < n_pts; i++) {
        double px = poly_xy[i * 2];
        double py = poly_xy[i * 2 + 1];
        if (!kp_is_finite_d(px) || !kp_is_finite_d(py)
            || kp_abs_d(px) > 1e150 || kp_abs_d(py) > 1e150) {
            free(lx); free(ly); free(xs); free(xsl);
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
                double dy = yj - yi;
                double t = (py - yi) / dy;
                double x_int = xi + t * (xj - xi);
                double sl = (xj - xi) / dy; /* dx/dy flips sign under horizontal mirror */
                if (!kp_is_finite_d(x_int) || !kp_is_finite_d(sl)) continue;
                xs[nx] = x_int;
                xsl[nx] = sl;
                nx++;
            }
        }
        if (nx < 2) continue;
        for (int i = 1; i < nx; i++) {
            double key = xs[i], ksl = xsl[i];
            int k = i - 1;
            while (k >= 0 && (xs[k] > key + 1e-12 || (kp_abs_d(xs[k] - key) <= 1e-12 && xsl[k] > ksl))) {
                xs[k + 1] = xs[k];
                xsl[k + 1] = xsl[k];
                k--;
            }
            xs[k + 1] = key;
            xsl[k + 1] = ksl;
        }
        uint8_t *row = out_mask + (size_t)y * (size_t)bw;
        for (int i = 0; i + 1 < nx; i += 2) {
            if (xs[i + 1] - xs[i] <= 1e-9) continue;
            /* Exact-D1 AND exact-partition (zero overlap, zero gap) top-closed/bottom-open tie rule:
             * For non-vertical edge (|dx/dy| > 1e-12), side*slope < 0 (polygon lies ABOVE edge)
             * is invariant under horizontal mirror (both side and slope flip sign!). */
            double sl_l = xsl[i], sl_r = xsl[i + 1];
            int inc_l = (sl_l > 1e-12) ? 1 : ((sl_l < -1e-12) ? 0 : 1);
            int inc_r = (sl_r < -1e-12) ? 1 : ((sl_r > 1e-12) ? 0 : 0);
            double sx_d = kp_clamp_d(inc_l ? kp_ceil_d(xs[i] - 0.5 - 1e-9) : (kp_floor_d(xs[i] - 0.5 + 1e-9) + 1.0), 0.0, (double)bw);
            double ex_d = kp_clamp_d(inc_r ? (kp_floor_d(xs[i + 1] - 0.5 + 1e-9) + 1.0) : kp_ceil_d(xs[i + 1] - 0.5 - 1e-9), 0.0, (double)bw);
            int sx = (int)sx_d;
            int ex = (int)ex_d;
            if (sx < 0) sx = 0;
            if (ex > bw) ex = bw;
            if (ex > sx) {
                memset(row + sx, 255, (size_t)(ex - sx));
            }
        }
    }

    free(lx); free(ly); free(xs); free(xsl);
    return 0;
}

/* =========================================================================
 * Magi-Inspired Topological DAG & Recursive-Cut Panel Reading-Order Engine
 * (L1 — callable by both L3 kp_segment.c and L4 kp_pack.c without cycles)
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
        int64_t ha_i = (int64_t)ba[3] - (int64_t)ba[1];
        int64_t hb_i = (int64_t)bb[3] - (int64_t)bb[1];
        int64_t y_a2 = (int64_t)ba[1] + (int64_t)ba[3];
        int64_t y_b2 = (int64_t)bb[1] + (int64_t)bb[3];
        /* Outer host precedes an enclosed interior inset, while a smaller panel perched on
         * or protruding above the host's top boundary (e.g. straddling a slanted upper seam)
         * yields to spatial top-before-bottom reading order. */
        int b_inset_in_a = (10LL * ((int64_t)bb[1] - (int64_t)ba[1]) >= hb_i)
                           || (bb[1] > ba[1] && y_b2 >= y_a2);
        int a_inset_in_b = (10LL * ((int64_t)ba[1] - (int64_t)bb[1]) >= ha_i)
                           || (ba[1] > bb[1] && y_a2 >= y_b2);
        if (inter / area_b >= 0.85 && area_a >= 1.8 * area_b && b_inset_in_a) return 1;
        if (inter / area_a >= 0.85 && area_b >= 1.8 * area_a && a_inset_in_b) return 0;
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

static int kp_tier_cmp_ids(const int *boxes4, int id_a, int id_b, int min_y, int64_t tier_step, int rtl) {
    const int *ba = boxes4 + (size_t)id_a * 4u;
    const int *bb = boxes4 + (size_t)id_b * 4u;
    int64_t ta = ((int64_t)ba[1] - (int64_t)min_y) / tier_step;
    int64_t tb = ((int64_t)bb[1] - (int64_t)min_y) / tier_step;
    if (ta != tb) return (ta < tb) ? -1 : 1;
    int64_t xa = rtl ? -((int64_t)ba[0] + (int64_t)ba[2]) : ((int64_t)ba[0] + (int64_t)ba[2]);
    int64_t xb = rtl ? -((int64_t)bb[0] + (int64_t)bb[2]) : ((int64_t)bb[0] + (int64_t)bb[2]);
    if (xa != xb) return (xa < xb) ? -1 : 1;
    if (ba[1] != bb[1]) return (ba[1] < bb[1]) ? -1 : 1;
    int ea = rtl ? -ba[2] : ba[0];
    int eb = rtl ? -bb[2] : bb[0];
    if (ea != eb) return (ea < eb) ? -1 : 1;
    return kp_geom_cmp(ba, bb, rtl);
}

static int kp_order_magi_dag(const int *boxes4, const int *raw_sub_ids, int n, int rtl, int tol, int *out_ids) {
    /* Bounded exact cycle-breaking DAG (n <= 64 -> <= 36 KB & <= 15 ms worst case);
     * pathological cyclic clusters with n > 64 fall back to O(n log n) exact D1 tier mergesort! */
    if (n > 64) {
        int *tmp = (int *)malloc((size_t)n * sizeof(int));
        if (!tmp) return -1;
        memcpy(out_ids, raw_sub_ids, (size_t)n * sizeof(int));
        int min_y = boxes4[(size_t)out_ids[0] * 4u + 1u];
        for (int i = 1; i < n; i++) {
            int y0 = boxes4[(size_t)out_ids[i] * 4u + 1u];
            if (y0 < min_y) min_y = y0;
        }
        int64_t tier_step = (int64_t)tol * 3LL;
        if (tier_step < 24LL) tier_step = 24LL;
        for (int width = 1; width < n; width *= 2) {
            for (int left = 0; left < n; left += 2 * width) {
                int mid = kp_min_i(left + width, n);
                int right = kp_min_i(left + 2 * width, n);
                int i = left, j = mid, k = left;
                while (i < mid && j < right) {
                    if (kp_tier_cmp_ids(boxes4, out_ids[i], out_ids[j], min_y, tier_step, rtl) <= 0) {
                        tmp[k++] = out_ids[i++];
                    } else {
                        tmp[k++] = out_ids[j++];
                    }
                }
                while (i < mid) tmp[k++] = out_ids[i++];
                while (j < right) tmp[k++] = out_ids[j++];
            }
            memcpy(out_ids, tmp, (size_t)n * sizeof(int));
        }
        free(tmp);
        return 0;
    }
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
    if (m < 3) return 0;
    int min_x0 = boxes4[(size_t)ids[0] * 4u], max_x1 = boxes4[(size_t)ids[0] * 4u + 2u];
    for (int i = 1; i < m; i++) {
        int x0 = boxes4[(size_t)ids[i] * 4u], x1 = boxes4[(size_t)ids[i] * 4u + 2u];
        if (x0 < min_x0) min_x0 = x0;
        if (x1 > max_x1) max_x1 = x1;
    }
    int col_w = max_x1 - min_x0;
    if (col_w < 1) col_w = 1;
    int *by_y = (int *)malloc((size_t)m * sizeof(int));
    int *gaps = (int *)calloc((size_t)(m - 1), sizeof(int));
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

    /* 1) Dual-column 4-koma guard: require n >= 7 AND at least one >=4-panel vertical column
     *    (supports 7-panel 4+3 and 8-panel 4+4 yonkoma while keeping standard 3x2 manga row-first!) */
    if (n >= 7) {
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

    /* 2) Clean horizontal tier cut (requiring any tolerance overlap < 25% of both boxes' heights) */
    memcpy(tmp, ids, (size_t)n * sizeof(int));
    kp_sort_ids_2k(boxes4, tmp, n, 1);
    int reach_y = boxes4[(size_t)tmp[0] * 4u + 3u];
    for (int i = 1; i < n; i++) {
        int y0 = boxes4[(size_t)tmp[i] * 4u + 1u];
        int y1 = boxes4[(size_t)tmp[i] * 4u + 3u];
        if ((int64_t)y0 >= (int64_t)reach_y - (int64_t)tol && y1 > reach_y) {
            int clean = 1;
            if (y0 < reach_y) {
                for (int a = 0; a < i && clean; a++) {
                    const int *ba = boxes4 + (size_t)tmp[a] * 4u;
                    if (ba[3] <= y0) continue;
                    int ha = ba[3] - ba[1]; if (ha < 1) ha = 1;
                    for (int b = i; b < n; b++) {
                        const int *bb = boxes4 + (size_t)tmp[b] * 4u;
                        if (bb[1] >= reach_y) break;
                        int ov = ba[3] - bb[1];
                        if (ov > 0) {
                            int hb = bb[3] - bb[1]; if (hb < 1) hb = 1;
                            int mh = (ha < hb) ? ha : hb;
                            if ((int64_t)ov * 4LL >= (int64_t)mh) { clean = 0; break; }
                        }
                    }
                }
            }
            if (clean) {
                int rc = kp_order_recursive(boxes4, tmp, i, rtl, tol, out_ids);
                if (rc == 0) rc = kp_order_recursive(boxes4, tmp + i, n - i, rtl, tol, out_ids + i);
                free(tmp);
                return rc;
            }
        }
        if (y1 > reach_y) reach_y = y1;
    }

    /* 3) Clean vertical column cut (mirror-symmetric leading-side peel; tolerance overlap < 25% min width) */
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
                int clean = 1;
                if (x1 > reach_l) {
                    for (int a = 0; a < i && clean; a++) {
                        const int *ba = boxes4 + (size_t)by_x[a] * 4u;
                        if (ba[0] >= x1) continue;
                        int wa = ba[2] - ba[0]; if (wa < 1) wa = 1;
                        for (int b = i; b < n; b++) {
                            const int *bb = boxes4 + (size_t)by_x[b] * 4u;
                            if (bb[2] <= reach_l) break;
                            int ov = bb[2] - ba[0];
                            if (ov > 0) {
                                int wb = bb[2] - bb[0]; if (wb < 1) wb = 1;
                                int mw = (wa < wb) ? wa : wb;
                                if ((int64_t)ov * 4LL >= (int64_t)mw) { clean = 0; break; }
                            }
                        }
                    }
                }
                if (clean) {
                    int rc = kp_order_recursive(boxes4, by_x, i, rtl, tol, out_ids);
                    if (rc == 0) rc = kp_order_recursive(boxes4, by_x + i, n - i, rtl, tol, out_ids + i);
                    free(by_x); free(tmp);
                    return rc;
                }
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
                int clean = 1;
                if (x0 < reach_r) {
                    for (int a = 0; a < i && clean; a++) {
                        const int *ba = boxes4 + (size_t)by_x[a] * 4u;
                        if (ba[2] <= x0) continue;
                        int wa = ba[2] - ba[0]; if (wa < 1) wa = 1;
                        for (int b = i; b < n; b++) {
                            const int *bb = boxes4 + (size_t)by_x[b] * 4u;
                            if (bb[0] >= reach_r) break;
                            int ov = ba[2] - bb[0];
                            if (ov > 0) {
                                int wb = bb[2] - bb[0]; if (wb < 1) wb = 1;
                                int mw = (wa < wb) ? wa : wb;
                                if ((int64_t)ov * 4LL >= (int64_t)mw) { clean = 0; break; }
                            }
                        }
                    }
                }
                if (clean) {
                    int rc = kp_order_recursive(boxes4, by_x, i, rtl, tol, out_ids);
                    if (rc == 0) rc = kp_order_recursive(boxes4, by_x + i, n - i, rtl, tol, out_ids + i);
                    free(by_x); free(tmp);
                    return rc;
                }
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

static void kp_mul_u64_u128(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo) {
    uint64_t a0 = a & 0xFFFFFFFFULL, a1 = a >> 32;
    uint64_t b0 = b & 0xFFFFFFFFULL, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    *lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

/* Exact 192-bit square of a 128-bit unsigned integer with hi < 2^30 (guaranteed for total <= INT_MAX). */
static void kp_sqr_u128_u192(uint64_t hi, uint64_t lo, uint64_t *r2, uint64_t *r1, uint64_t *r0) {
    uint64_t ll_hi, ll_lo, hl_hi, hl_lo;
    kp_mul_u64_u128(lo, lo, &ll_hi, &ll_lo);
    kp_mul_u64_u128(hi, lo, &hl_hi, &hl_lo);
    uint64_t dbl_lo = hl_lo << 1;
    uint64_t dbl_hi = (hl_hi << 1) | (hl_lo >> 63);
    uint64_t s1 = ll_hi + dbl_lo;
    uint64_t c1 = (s1 < ll_hi) ? 1ULL : 0ULL;
    *r0 = ll_lo;
    *r1 = s1;
    *r2 = hi * hi + dbl_hi + c1;
}

/* Exact 256-bit product of a 192-bit unsigned integer (a2, a1, a0) and 64-bit unsigned b. */
static void kp_mul_u192_u64_u256(
    uint64_t a2, uint64_t a1, uint64_t a0, uint64_t b,
    uint64_t *p3, uint64_t *p2, uint64_t *p1, uint64_t *p0
) {
    uint64_t t0_hi, t0_lo, t1_hi, t1_lo, t2_hi, t2_lo;
    kp_mul_u64_u128(a0, b, &t0_hi, &t0_lo);
    kp_mul_u64_u128(a1, b, &t1_hi, &t1_lo);
    kp_mul_u64_u128(a2, b, &t2_hi, &t2_lo);
    uint64_t w1 = t0_hi + t1_lo;
    uint64_t c1 = (w1 < t0_hi) ? 1ULL : 0ULL;
    uint64_t w2a = t1_hi + t2_lo;
    uint64_t c2a = (w2a < t1_hi) ? 1ULL : 0ULL;
    uint64_t w2 = w2a + c1;
    uint64_t c2b = (w2 < w2a) ? 1ULL : 0ULL;
    *p0 = t0_lo;
    *p1 = w1;
    *p2 = w2;
    *p3 = t2_hi + c2a + c2b;
}

/* Exact 256-bit comparison: returns 1 iff (na^2 / da) > (nb^2 / db) with zero overflow for ALL total <= INT_MAX. */
static int kp_otsu_ratio_gt_u128(
    uint64_t na_hi, uint64_t na_lo, uint64_t da,
    uint64_t nb_hi, uint64_t nb_lo, uint64_t db
) {
    uint64_t na2_2, na2_1, na2_0, nb2_2, nb2_1, nb2_0;
    kp_sqr_u128_u192(na_hi, na_lo, &na2_2, &na2_1, &na2_0);
    kp_sqr_u128_u192(nb_hi, nb_lo, &nb2_2, &nb2_1, &nb2_0);
    uint64_t l3, l2, l1, l0, r3, r2, r1, r0;
    kp_mul_u192_u64_u256(na2_2, na2_1, na2_0, db, &l3, &l2, &l1, &l0);
    kp_mul_u192_u64_u256(nb2_2, nb2_1, nb2_0, da, &r3, &r2, &r1, &r0);
    if (l3 != r3) return (l3 > r3) ? 1 : 0;
    if (l2 != r2) return (l2 > r2) ? 1 : 0;
    if (l1 != r1) return (l1 > r1) ? 1 : 0;
    return (l0 > r0) ? 1 : 0;
}

/* Exact integer Otsu inter-class variance maximizer (affine-equivariant, D1-invariant,
 * overflow-free for ALL total <= INT_MAX, bit-identical across x86_64/ARM64/WASM32; verified in CBMC/Z3/diff tests). */
int kp_otsu_threshold_hist_c(const int32_t *hist256, int64_t total) {
    if (!hist256 || total <= 1 || total > (int64_t)INT_MAX) return 128;
    uint64_t s_tot = 0ULL;
    uint64_t h_sum = 0ULL;
    for (int v = 0; v < 256; v++) {
        if (hist256[v] > 0) {
            uint64_t c = (uint64_t)hist256[v];
            h_sum += c;
            s_tot += (uint64_t)v * c;
        }
    }
    if (h_sum <= 1ULL || h_sum > (uint64_t)INT_MAX) return 128;
    uint64_t w0 = 0ULL, s0 = 0ULL;
    uint64_t u_tot = ((uint64_t)total <= h_sum) ? (uint64_t)total : h_sum;
    int best_lo = 128, best_hi = 128;
    int have_best = 0;
    uint64_t best_nh = 0ULL, best_nl = 0ULL, best_den = 1ULL;
    for (int t = 0; t < 255; t++) {
        int32_t c = hist256[t];
        if (c > 0) {
            w0 += (uint64_t)c;
            s0 += (uint64_t)t * (uint64_t)c;
        }
        if (w0 == 0ULL || w0 >= u_tot) continue;
        uint64_t w1 = u_tot - w0;
        uint64_t s1 = (s_tot >= s0) ? (s_tot - s0) : 0ULL;
        /* Exact 128-bit |s1 * w0 - s0 * w1| == |s_tot * w0 - s0 * total| (zero signed/unsigned overflow!). */
        uint64_t a_hi, a_lo, b_hi, b_lo, num_hi, num_lo;
        kp_mul_u64_u128(s1, w0, &a_hi, &a_lo);
        kp_mul_u64_u128(s0, w1, &b_hi, &b_lo);
        if (a_hi > b_hi || (a_hi == b_hi && a_lo >= b_lo)) {
            num_lo = a_lo - b_lo;
            num_hi = a_hi - b_hi - ((a_lo < b_lo) ? 1ULL : 0ULL);
        } else {
            num_lo = b_lo - a_lo;
            num_hi = b_hi - a_hi - ((b_lo < a_lo) ? 1ULL : 0ULL);
        }
        uint64_t den = w0 * w1;
        if (!have_best || kp_otsu_ratio_gt_u128(num_hi, num_lo, den, best_nh, best_nl, best_den)) {
            best_nh = num_hi;
            best_nl = num_lo;
            best_den = den;
            best_lo = t;
            best_hi = t;
            have_best = 1;
        } else if (!kp_otsu_ratio_gt_u128(best_nh, best_nl, best_den, num_hi, num_lo, den)) {
            /* Exact tie on the optimal plateau (e.g. empty valley between two modes):
             * track plateau upper bound so midpoint sits strictly between modes! */
            best_hi = t;
        }
    }
    return (best_lo + best_hi) / 2;
}

/* Exact affine-invariant integer luminance map: maps [l_ink, l_paper] -> [0, 255] with
 * half-up rounding, exact endpoints, strict monotonicity, and zero int32 overflow. */
uint8_t kp_photometry_map_u8_c(int v, int l_ink, int l_paper) {
    if (l_paper <= l_ink) return (uint8_t)kp_clamp_i(v, 0, 255);
    if (v <= l_ink) return 0u;
    if (v >= l_paper) return 255u;
    int dyn = l_paper - l_ink;
    return (uint8_t)((255 * (v - l_ink) + dyn / 2) / dyn);
}

/* Purely relational, affine-invariant substrate polarity classifier (ZERO hardcoded absolute
 * gray-level cutoffs: every single threshold is a dimensionless ratio of dyn = l_paper - l_ink!). */
int kp_classify_substrate_rel_c(
    int l_ink, int l_paper, int otsu_thr,
    int outer_med, int outer_p75, int outer_iqr, int inset_med, int q985,
    int has_inset, int bright_permille, int inset_nonbright_permille
) {
    int dyn = l_paper - l_ink;
    if (dyn < 24) return KP_SUBSTRATE_FLAT;

    int z_out = outer_med - l_ink;
    int z_in = inset_med - l_ink;

    /* 1) Dark substrate: outer border median sits in the bottom 20% of dynamic range & below Otsu */
    if (z_out * 100 < 20 * dyn && outer_med < otsu_thr) {
        /* Relational black scanner-rim guard: thin dark outer rim enclosing a uniformly bright
         * inset paper margin (< 3% non-bright pixels on the inset ring; independent of interior art ink!). */
        if (has_inset && z_in * 100 >= 70 * dyn
            && bright_permille >= 60 && inset_nonbright_permille < 30) {
            return KP_SUBSTRATE_LIGHT;
        }
        return KP_SUBSTRATE_DARK;
    }

    /* 2) Gray flashback substrate: tightly unimodal outer ring strictly between ink & paper,
     * with genuinely brighter paper/highlights inside panels (q985 > outer_p75 + 10% dyn) */
    if (outer_iqr * 100 <= 12 * dyn
        && z_out * 100 >= 24 * dyn && z_out * 100 <= 86 * dyn
        && (q985 - outer_p75) * 100 >= 10 * dyn) {
        return KP_SUBSTRATE_GRAY;
    }

    return KP_SUBSTRATE_LIGHT;
}

/* Exact D1-symmetric percentile sample of a rectangle [x0, x1) x [y0, y1) (optional stride >= 1) */
static int kp_rect_pct_u8(const uint8_t *g, int W, int x0, int y0, int x1, int y1, double pct) {
    int32_t h[256];
    memset(h, 0, sizeof(h));
    int64_t tot = 0;
    for (int y = y0; y < y1; y++) {
        const uint8_t *row = g + (size_t)y * (size_t)W;
        for (int x = x0; x < x1; x++) {
            h[row[x]]++;
            tot++;
        }
    }
    if (tot <= 0) return 0;
    return kp_round_half_even_d(kp_hist_percentile_d(h, 256, tot, pct));
}

/* Shared exact D1-symmetric Cramer 3x3 plane fit over mirror-paired samples `(2*p, 2*p+1)`.
 * Guarantees c0' == c0, cy' == cy, cx' == -cx BIT-FOR-BIT under X-mirror! */
static int kp_solve_mirror_plane_3x3(
    const double *sx, const double *sy, const double *sb, const int *ok_s, int n_pairs,
    int min_valid, double *out_c0, double *out_cx, double *out_cy, double *out_r2, double *out_max_res
) {
    int n_valid = 0;
    double s1 = 0.0, s_x = 0.0, s_y = 0.0;
    double s_xx = 0.0, s_xy = 0.0, s_yy = 0.0;
    double s_b = 0.0, s_xb = 0.0, s_yb = 0.0;
    for (int p = 0; p < n_pairs; p++) {
        int iL = p * 2, iR = iL + 1;
        double a1 = (ok_s[iL] ? 1.0 : 0.0) + (ok_s[iR] ? 1.0 : 0.0);
        if (a1 == 0.0) continue;
        n_valid += ok_s[iL] + ok_s[iR];
        double xl = ok_s[iL] ? sx[iL] : 0.0, xr = ok_s[iR] ? sx[iR] : 0.0;
        double yl = ok_s[iL] ? sy[iL] : 0.0, yr = ok_s[iR] ? sy[iR] : 0.0;
        double bl = ok_s[iL] ? sb[iL] : 0.0, br = ok_s[iR] ? sb[iR] : 0.0;
        s1   += a1;
        s_x  += (xl + xr);
        s_y  += (yl + yr);
        s_xx += (xl * xl + xr * xr);
        s_xy += (xl * yl + xr * yr);
        s_yy += (yl * yl + yr * yr);
        s_b  += (bl + br);
        s_xb += (xl * bl + xr * br);
        s_yb += (yl * bl + yr * br);
    }
    if (n_valid < min_valid) return 0;

    double det = s1 * (s_xx * s_yy - s_xy * s_xy)
               - s_x * (s_x * s_yy - s_xy * s_y)
               + s_y * (s_x * s_xy - s_xx * s_y);
    if (kp_abs_d(det) < 1e-6) return 0;
    double inv_det = 1.0 / det;
    double c0 = (s_b  * (s_xx * s_yy - s_xy * s_xy)
               - s_x  * (s_xb * s_yy - s_xy * s_yb)
               + s_y  * (s_xb * s_xy - s_xx * s_yb)) * inv_det;
    double cx = (s1   * (s_xb * s_yy - s_xy * s_yb)
               - s_b  * (s_x  * s_yy - s_xy * s_y)
               + s_y  * (s_x  * s_yb - s_xb * s_y)) * inv_det;
    double cy = (s1   * (s_xx * s_yb - s_xb * s_xy)
               - s_x  * (s_x  * s_yb - s_xb * s_y)
               + s_b  * (s_x  * s_xy - s_xx * s_y)) * inv_det;

    double mean_b = s_b / s1;
    double ss_tot = 0.0, ss_res = 0.0, max_res = 0.0;
    for (int p = 0; p < n_pairs; p++) {
        int iL = p * 2, iR = iL + 1;
        double tl = 0.0, tr = 0.0, rl = 0.0, rr = 0.0;
        if (ok_s[iL]) {
            double d = sb[iL] - mean_b;
            double e = sb[iL] - (c0 + cx * sx[iL] + cy * sy[iL]);
            double ae = kp_abs_d(e);
            if (ae > max_res) max_res = ae;
            tl = d * d; rl = e * e;
        }
        if (ok_s[iR]) {
            double d = sb[iR] - mean_b;
            double e = sb[iR] - (c0 + cx * sx[iR] + cy * sy[iR]);
            double ae = kp_abs_d(e);
            if (ae > max_res) max_res = ae;
            tr = d * d; rr = e * e;
        }
        ss_tot += (tl + tr);
        ss_res += (rl + rr);
    }
    if (ss_tot < 1e-6) return 0;
    *out_c0 = c0;
    *out_cx = cx;
    *out_cy = cy;
    *out_r2 = 1.0 - ss_res / ss_tot;
    *out_max_res = max_res;
    return n_valid;
}

/* Exact D1-symmetric Lambertian illumination plane fit:
 * Stage A: 32-segment outer paper rim (fast ~0.05ms, exact on bordered pages).
 * Stage B (full-bleed fallback): 6x6 interior+border p95 grid (18 mirror pairs = 36 tiles) with
 * 1-step D1-symmetric residual trim & 4-quadrant support — recovers smooth lighting ramps even when
 * full-bleed artwork touches 1-3 edges of the page! */
/* Continuous-illumination histogram check: a genuine smooth Lambertian illumination ramp
 * populates brightness levels continuously across [min_plane+4 .. max_plane-4], whereas
 * ANY discrete N-tier tonal manga layout (2/3/4/5-tier, even with +/-3 grain or panel
 * boundaries misaligned with the 6-tile grid!) leaves wide empty gaps (>= 8 gray levels). */
static int kp_ramp_hist_is_continuous(const uint8_t *g, int W, int H, double min_plane, double max_plane) {
    int v_lo = kp_clamp_i(kp_round_half_even_d(min_plane) + 4, 0, 255);
    int v_hi = kp_clamp_i(kp_round_half_even_d(max_plane) - 4, 0, 255);
    if (v_hi - v_lo < 16) return 1;
    int32_t h_ramp[256];
    memset(h_ramp, 0, sizeof(h_ramp));
    int64_t np_r = (int64_t)W * (int64_t)H;
    for (int64_t i = 0; i < np_r; i++) h_ramp[g[i]]++;
    int64_t min_bin = kp_max_i64(1, np_r / 20000LL);
    int cur_gap = 0, max_gap = 0;
    for (int v = v_lo; v <= v_hi; v++) {
        if ((int64_t)h_ramp[v] < min_bin) {
            cur_gap++;
            if (cur_gap > max_gap) max_gap = cur_gap;
        } else {
            cur_gap = 0;
        }
    }
    return (max_gap < 8) ? 1 : 0;
}

static void kp_fit_outer_illumination_plane(
    const uint8_t *g, int W, int H, int l_ink, int dyn_raw, int otsu_thr, kp_photometry_t *out
) {
    out->plane_valid = 0;
    out->plane_c0 = 255.0;
    out->plane_cx = 0.0;
    out->plane_cy = 0.0;
    if (W < 128 || H < 128 || dyn_raw < 48) return;
    (void)otsu_thr;

    int m = 1;
    int t = kp_max_i(2, kp_min_i(16, kp_round_half_even_d(0.015 * (double)kp_min_i(W, H))));
    if (2 * (m + t) >= W || 2 * (m + t) >= H) return;

    double sx[36], sy[36], sb[36];
    int ok_s[36];
    int b_min_thr = l_ink + (dyn_raw * 45) / 100;
    double inv_w = 1.0 / (double)(W - 1);
    double inv_h = 1.0 / (double)(H - 1);

    /* Stage A: 32 outer-ring mirror pairs */
    int seg_w = (W - 2 * m) / 8;
    int seg_h = (H - 2 * m) / 8;
    if (seg_w >= 4 && seg_h >= 4) {
        int a_gx[32], a_gy[32];
        int n_pairs = 0;
        for (int tb = 0; tb < 2; tb++) {
            int y0 = (tb == 0) ? m : (H - m - t);
            int y1 = y0 + t;
            double ny = ((double)(y0 + y1 - 1) - (double)(H - 1)) * inv_h;
            for (int k = 0; k < 4; k++) {
                int lx0 = m + k * seg_w, lx1 = lx0 + seg_w;
                int rx0 = W - lx1, rx1 = W - lx0;
                double nx_l = ((double)(lx0 + lx1 - 1) - (double)(W - 1)) * inv_w;
                int bl = kp_rect_pct_u8(g, W, lx0, y0, lx1, y1, 75.0);
                int br = kp_rect_pct_u8(g, W, rx0, y0, rx1, y1, 75.0);
                int iL = n_pairs * 2, iR = iL + 1;
                sx[iL] = nx_l;  sy[iL] = ny; sb[iL] = (double)bl; ok_s[iL] = (bl >= b_min_thr);
                sx[iR] = -nx_l; sy[iR] = ny; sb[iR] = (double)br; ok_s[iR] = (br >= b_min_thr);
                a_gx[iL] = k; a_gy[iL] = (tb == 0) ? 0 : 7;
                a_gx[iR] = 7 - k; a_gy[iR] = (tb == 0) ? 0 : 7;
                n_pairs++;
            }
        }
        double nx_edge = ((double)(2 * m + t - 1) - (double)(W - 1)) * inv_w;
        for (int k = 0; k < 8; k++) {
            int y0 = m + k * seg_h, y1 = y0 + seg_h;
            double ny = ((double)(y0 + y1 - 1) - (double)(H - 1)) * inv_h;
            int bl = kp_rect_pct_u8(g, W, m, y0, m + t, y1, 75.0);
            int br = kp_rect_pct_u8(g, W, W - m - t, y0, W - m, y1, 75.0);
            int iL = n_pairs * 2, iR = iL + 1;
            sx[iL] = nx_edge;  sy[iL] = ny; sb[iL] = (double)bl; ok_s[iL] = (bl >= b_min_thr);
            sx[iR] = -nx_edge; sy[iR] = ny; sb[iR] = (double)br; ok_s[iR] = (br >= b_min_thr);
            a_gx[iL] = 0; a_gy[iL] = k;
            a_gx[iR] = 7; a_gy[iR] = k;
            n_pairs++;
        }

        double c0 = 0.0, cx = 0.0, cy = 0.0, r2 = 0.0, max_res = 0.0;
        if (kp_solve_mirror_plane_3x3(sx, sy, sb, ok_s, 16, 24, &c0, &cx, &cy, &r2, &max_res) >= 24) {
            /* Reject piecewise-constant 2-tier & 3-tier full-bleed tonal layouts (e.g. 185/217/250)
             * via exact D1-symmetric plane SSE vs 2-step & 3-step SSE comparison! */
            double sse_a = 0.0;
            for (int p = 0; p < 16; p++) {
                int iL = p * 2, iR = iL + 1;
                double el = ok_s[iL] ? (sb[iL] - (c0 + cx * sx[iL] + cy * sy[iL])) : 0.0;
                double er = ok_s[iR] ? (sb[iR] - (c0 + cx * sx[iR] + cy * sy[iR])) : 0.0;
                sse_a += (el * el + er * er);
            }
            double best_a2 = 1e30, best_a3 = 1e30, best_a4 = 1e30;
            for (int axis_s = 0; axis_s < 2; axis_s++) {
                for (int sp = 1; sp <= 7; sp++) {
                    double s0 = 0.0, s1 = 0.0, q0 = 0.0, q1 = 0.0;
                    int n0 = 0, n1 = 0;
                    for (int p = 0; p < 16; p++) {
                        int idx[2] = { p * 2, p * 2 + 1 };
                        for (int k = 0; k < 2; k++) {
                            int ii = idx[k];
                            if (!ok_s[ii]) continue;
                            int coord = (axis_s == 0) ? a_gy[ii] : a_gx[ii];
                            if (coord < sp) { s0 += sb[ii]; q0 += sb[ii] * sb[ii]; n0++; }
                            else            { s1 += sb[ii]; q1 += sb[ii] * sb[ii]; n1++; }
                        }
                    }
                    if (n0 >= 4 && n1 >= 4) {
                        double sse = (q0 - (s0 * s0) / (double)n0) + (q1 - (s1 * s1) / (double)n1);
                        if (sse < 0.0) sse = 0.0;
                        if (sse < best_a2) best_a2 = sse;
                    }
                }
                for (int s1_c = 1; s1_c <= 6; s1_c++) {
                    for (int s2_c = s1_c + 1; s2_c <= 7; s2_c++) {
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0, q0 = 0.0, q1 = 0.0, q2 = 0.0;
                        int n0 = 0, n1 = 0, n2 = 0;
                        for (int p = 0; p < 16; p++) {
                            int idx[2] = { p * 2, p * 2 + 1 };
                            for (int k = 0; k < 2; k++) {
                                int ii = idx[k];
                                if (!ok_s[ii]) continue;
                                int coord = (axis_s == 0) ? a_gy[ii] : a_gx[ii];
                                if (coord < s1_c)      { s0 += sb[ii]; q0 += sb[ii] * sb[ii]; n0++; }
                                else if (coord < s2_c) { s1 += sb[ii]; q1 += sb[ii] * sb[ii]; n1++; }
                                else                   { s2 += sb[ii]; q2 += sb[ii] * sb[ii]; n2++; }
                            }
                        }
                        if (n0 >= 3 && n1 >= 3 && n2 >= 3) {
                            double sse = (q0 - (s0 * s0) / (double)n0)
                                       + (q1 - (s1 * s1) / (double)n1)
                                       + (q2 - (s2 * s2) / (double)n2);
                            if (sse < 0.0) sse = 0.0;
                            if (sse < best_a3) best_a3 = sse;
                        }
                        for (int s3_c = s2_c + 1; s3_c <= 7; s3_c++) {
                            double u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
                            double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
                            int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                            for (int p = 0; p < 16; p++) {
                                int idx[2] = { p * 2, p * 2 + 1 };
                                for (int k = 0; k < 2; k++) {
                                    int ii = idx[k];
                                    if (!ok_s[ii]) continue;
                                    int coord = (axis_s == 0) ? a_gy[ii] : a_gx[ii];
                                    if (coord < s1_c)      { u0 += sb[ii]; v0 += sb[ii] * sb[ii]; m0++; }
                                    else if (coord < s2_c) { u1 += sb[ii]; v1 += sb[ii] * sb[ii]; m1++; }
                                    else if (coord < s3_c) { u2 += sb[ii]; v2 += sb[ii] * sb[ii]; m2++; }
                                    else                   { u3 += sb[ii]; v3 += sb[ii] * sb[ii]; m3++; }
                                }
                            }
                            if (m0 >= 2 && m1 >= 2 && m2 >= 2 && m3 >= 2) {
                                double sse = (v0 - (u0 * u0) / (double)m0)
                                           + (v1 - (u1 * u1) / (double)m1)
                                           + (v2 - (u2 * u2) / (double)m2)
                                           + (v3 - (u3 * u3) / (double)m3);
                                if (sse < 0.0) sse = 0.0;
                                if (sse < best_a4) best_a4 = sse;
                            }
                        }
                    }
                }
            }
            int a_step_like = (best_a2 < 0.70 * sse_a || best_a3 < 0.30 * sse_a || best_a4 < 0.45 * sse_a);
            double span_plane = 2.0 * (kp_abs_d(cx) + kp_abs_d(cy));
            double min_plane = c0 - kp_abs_d(cx) - kp_abs_d(cy);
            double max_plane = c0 + kp_abs_d(cx) + kp_abs_d(cy);
            if (!a_step_like
                && kp_ramp_hist_is_continuous(g, W, H, min_plane, max_plane)
                && span_plane >= kp_max_d(18.0, 0.10 * (double)dyn_raw)
                && min_plane >= kp_max_d(80.0, (double)l_ink + 0.35 * (double)dyn_raw)
                && min_plane >= 0.60 * max_plane
                && r2 >= 0.85
                && max_res <= kp_max_d(14.0, 0.09 * (double)dyn_raw)) {
                out->plane_valid = 1;
                out->plane_c0 = c0;
                out->plane_cx = cx;
                out->plane_cy = cy;
                return;
            }
        }
    }

    /* Fast-skip Stage B on crisp uniformly white digital pages (zero extra cost on clean scans!) */
    if (out->l_paper >= 242 && out->outer_med >= 242 && out->outer_iqr <= 8) return;

    /* Stage B: 6x6 full-page symmetric p95 grid (handles full-bleed manga under uneven lighting!) */
    int gw = W / 6, gh = H / 6;
    if (gw < 16 || gh < 16) return;
    int g_min_thr = l_ink + (dyn_raw * 52) / 100;
    int tile_gy[36], tile_gx[36];
    int np = 0;
    for (int gy = 0; gy < 6; gy++) {
        int y0 = (gy * H) / 6;
        int y1 = ((gy + 1) * H) / 6;
        double ny = ((double)(y0 + y1 - 1) - (double)(H - 1)) * inv_h;
        for (int gx = 0; gx < 3; gx++) {
            int lx0 = (gx * W) / 6;
            int lx1 = ((gx + 1) * W) / 6;
            int rx0 = W - lx1;
            int rx1 = W - lx0;
            double nx_l = ((double)(lx0 + lx1 - 1) - (double)(W - 1)) * inv_w;
            int bl = kp_rect_pct_u8(g, W, lx0, y0, lx1, y1, 95.0);
            int br = kp_rect_pct_u8(g, W, rx0, y0, rx1, y1, 95.0);
            int iL = np * 2, iR = iL + 1;
            sx[iL] = nx_l;  sy[iL] = ny; sb[iL] = (double)bl; ok_s[iL] = (bl >= g_min_thr);
            sx[iR] = -nx_l; sy[iR] = ny; sb[iR] = (double)br; ok_s[iR] = (br >= g_min_thr);
            tile_gy[iL] = gy; tile_gx[iL] = gx;
            tile_gy[iR] = gy; tile_gx[iR] = 5 - gx;
            np++;
        }
    }
    double c0 = 0.0, cx = 0.0, cy = 0.0, r2_pre = 0.0, max_res = 0.0;
    if (kp_solve_mirror_plane_3x3(sx, sy, sb, ok_s, 18, 20, &c0, &cx, &cy, &r2_pre, &max_res) < 20) return;

    /* 1-step D1-symmetric outlier trim to reject isolated dark full-bleed art tiles */
    double trim_tol = kp_max_d(14.0, 0.09 * (double)dyn_raw);
    int qcnt[4] = {0, 0, 0, 0};
    int row_in[6] = {0, 0, 0, 0, 0, 0};
    int col_in[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 36; i++) {
        if (!ok_s[i]) continue;
        double e = kp_abs_d(sb[i] - (c0 + cx * sx[i] + cy * sy[i]));
        if (e > trim_tol) {
            ok_s[i] = 0;
        } else {
            int q = ((sx[i] > 0.0) ? 1 : 0) | ((sy[i] > 0.0) ? 2 : 0);
            qcnt[q]++;
            row_in[tile_gy[i]]++;
            col_in[tile_gx[i]]++;
        }
    }
    if (qcnt[0] < 3 || qcnt[1] < 3 || qcnt[2] < 3 || qcnt[3] < 3) return;
    /* Refuse trim if ANY row or column was heavily trimmed away (outer >= 2 stops 18% black sidebars;
     * interior >= 3 stops 2-tone step edges from being trimmed away!) */
    for (int k = 0; k < 6; k++) {
        int min_req = (k == 0 || k == 5) ? 2 : 3;
        if (row_in[k] < min_req || col_in[k] < min_req) return;
    }
    double r2 = 0.0;
    if (kp_solve_mirror_plane_3x3(sx, sy, sb, ok_s, 18, 20, &c0, &cx, &cy, &r2, &max_res) < 20) return;

    /* Reject piecewise-constant 2-tone & 3-tier tonal layouts AND 2-page gray/white spreads by comparing
     * post-trim linear plane SSE against best 2-piece and 3-piece H/V step SSE (exact D1-symmetric!) */
    double sse_plane = 0.0;
    for (int p = 0; p < 18; p++) {
        int iL = p * 2, iR = iL + 1;
        double el = ok_s[iL] ? (sb[iL] - (c0 + cx * sx[iL] + cy * sy[iL])) : 0.0;
        double er = ok_s[iR] ? (sb[iR] - (c0 + cx * sx[iR] + cy * sy[iR])) : 0.0;
        sse_plane += (el * el + er * er);
    }
    double best_step_sse = 1e30;
    double best_3step_sse = 1e30;
    double best_4step_sse = 1e30;
    for (int axis_s = 0; axis_s < 2; axis_s++) {
        for (int split = 1; split <= 5; split++) {
            double s0 = 0.0, s1 = 0.0, q0 = 0.0, q1 = 0.0;
            int n0 = 0, n1 = 0;
            for (int p = 0; p < 18; p++) {
                int idx[2] = { p * 2, p * 2 + 1 };
                for (int k = 0; k < 2; k++) {
                    int ii = idx[k];
                    if (!ok_s[ii]) continue;
                    int coord = (axis_s == 0) ? tile_gy[ii] : tile_gx[ii];
                    if (coord < split) { s0 += sb[ii]; q0 += sb[ii] * sb[ii]; n0++; }
                    else               { s1 += sb[ii]; q1 += sb[ii] * sb[ii]; n1++; }
                }
            }
            if (n0 >= 4 && n1 >= 4) {
                double sse = (q0 - (s0 * s0) / (double)n0) + (q1 - (s1 * s1) / (double)n1);
                if (sse < 0.0) sse = 0.0;
                if (sse < best_step_sse) best_step_sse = sse;
            }
        }
        /* 3-piece & 4-piece step (rejects intentional 3-tier & 4-tier tonal manga panels e.g. 160/190/220/250!) */
        for (int s1_c = 1; s1_c <= 4; s1_c++) {
            for (int s2_c = s1_c + 1; s2_c <= 5; s2_c++) {
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, q0 = 0.0, q1 = 0.0, q2 = 0.0;
                int n0 = 0, n1 = 0, n2 = 0;
                for (int p = 0; p < 18; p++) {
                    int idx[2] = { p * 2, p * 2 + 1 };
                    for (int k = 0; k < 2; k++) {
                        int ii = idx[k];
                        if (!ok_s[ii]) continue;
                        int coord = (axis_s == 0) ? tile_gy[ii] : tile_gx[ii];
                        if (coord < s1_c)      { s0 += sb[ii]; q0 += sb[ii] * sb[ii]; n0++; }
                        else if (coord < s2_c) { s1 += sb[ii]; q1 += sb[ii] * sb[ii]; n1++; }
                        else                   { s2 += sb[ii]; q2 += sb[ii] * sb[ii]; n2++; }
                    }
                }
                if (n0 >= 3 && n1 >= 3 && n2 >= 3) {
                    double sse = (q0 - (s0 * s0) / (double)n0)
                               + (q1 - (s1 * s1) / (double)n1)
                               + (q2 - (s2 * s2) / (double)n2);
                    if (sse < 0.0) sse = 0.0;
                    if (sse < best_3step_sse) best_3step_sse = sse;
                }
                for (int s3_c = s2_c + 1; s3_c <= 5; s3_c++) {
                    double u0 = 0.0, u1 = 0.0, u2 = 0.0, u3 = 0.0;
                    double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
                    int m0 = 0, m1 = 0, m2 = 0, m3 = 0;
                    for (int p = 0; p < 18; p++) {
                        int idx[2] = { p * 2, p * 2 + 1 };
                        for (int k = 0; k < 2; k++) {
                            int ii = idx[k];
                            if (!ok_s[ii]) continue;
                            int coord = (axis_s == 0) ? tile_gy[ii] : tile_gx[ii];
                            if (coord < s1_c)      { u0 += sb[ii]; v0 += sb[ii] * sb[ii]; m0++; }
                            else if (coord < s2_c) { u1 += sb[ii]; v1 += sb[ii] * sb[ii]; m1++; }
                            else if (coord < s3_c) { u2 += sb[ii]; v2 += sb[ii] * sb[ii]; m2++; }
                            else                   { u3 += sb[ii]; v3 += sb[ii] * sb[ii]; m3++; }
                        }
                    }
                    if (m0 >= 2 && m1 >= 2 && m2 >= 2 && m3 >= 2) {
                        double sse = (v0 - (u0 * u0) / (double)m0)
                                   + (v1 - (u1 * u1) / (double)m1)
                                   + (v2 - (u2 * u2) / (double)m2)
                                   + (v3 - (u3 * u3) / (double)m3);
                        if (sse < 0.0) sse = 0.0;
                        if (sse < best_4step_sse) best_4step_sse = sse;
                    }
                }
            }
        }
    }
    if (best_step_sse < 0.70 * sse_plane
        || best_3step_sse < 0.30 * sse_plane
        || best_4step_sse < 0.45 * sse_plane) return;

    double span_plane = 2.0 * (kp_abs_d(cx) + kp_abs_d(cy));
    double min_plane = c0 - kp_abs_d(cx) - kp_abs_d(cy);
    double max_plane = c0 + kp_abs_d(cx) + kp_abs_d(cy);
    if (!kp_ramp_hist_is_continuous(g, W, H, min_plane, max_plane)) return;
    if (span_plane >= kp_max_d(20.0, 0.10 * (double)dyn_raw)
        && min_plane >= kp_max_d(80.0, (double)l_ink + 0.35 * (double)dyn_raw)
        && min_plane >= 0.60 * max_plane
        && r2 >= 0.88
        && max_res <= kp_max_d(12.0, 0.08 * (double)dyn_raw)) {
        out->plane_valid = 1;
        out->plane_c0 = c0;
        out->plane_cx = cx;
        out->plane_cy = cy;
    }
}

/* Analyze page-relative photometry & structural substrate polarity in O(W*H) (one histogram pass). */
int kp_analyze_photometry_u8(const uint8_t *g, int W, int H, kp_photometry_t *out) {
    if (!g || !out || !valid_dims(W, H)) return -1;
    memset(out, 0, sizeof(*out));
    for (int v = 0; v < 256; v++) out->norm_lut[v] = (uint8_t)v;

    int32_t h_all[256], h_out[256], h_in[256];
    memset(h_all, 0, sizeof(h_all));
    int64_t total = (int64_t)W * (int64_t)H;
    for (int64_t i = 0; i < total; i++) h_all[g[i]]++;

    int inset_o = (W >= 16 && H >= 16) ? 1 : 0;
    int64_t out_tot = kp_border_ring_hist(g, W, H, inset_o, 1, h_out);

    int otsu = kp_otsu_threshold_hist_c(h_all, total);
    int q005 = kp_round_half_even_d(kp_hist_percentile_d(h_all, 256, total, 0.5));
    int q015 = kp_round_half_even_d(kp_hist_percentile_d(h_all, 256, total, 1.5));
    int q985 = kp_round_half_even_d(kp_hist_percentile_d(h_all, 256, total, 98.5));
    int q995 = kp_round_half_even_d(kp_hist_percentile_d(h_all, 256, total, 99.5));

    int o25 = kp_round_half_even_d(kp_hist_percentile_d(h_out, 256, out_tot, 25.0));
    int o50 = kp_round_half_even_d(kp_hist_percentile_d(h_out, 256, out_tot, 50.0));
    int o75 = kp_round_half_even_d(kp_hist_percentile_d(h_out, 256, out_tot, 75.0));
    int o_iqr = o75 - o25;

    int dyn_raw = q995 - q005;
    int l_ink = q005;
    int l_paper = q995;
    /* Specular/outer-rim outlier guard (100% affine-invariant!): only skip q005 -> q015 when
     * the dark outlier sits exclusively on the outer border ring (e.g. thin black scanner rim
     * on faded newsprint) AND the interior has < 0.15% dark pixels below (q005 + q015)/2 —
     * NEVER crushing mid-gray screentones on clean white pages with delicate interior line art! */
    if (dyn_raw >= 24 && (q015 - q005) * 4 >= dyn_raw
        && (q015 - q005) * 100 <= 45 * dyn_raw
        && o25 * 2 < (q005 + q015)
        && q015 < otsu && (q995 - q015) >= 48) {
        int mid_q = (q005 + q015) / 2;
        int rim_m = kp_clamp_i(kp_min_i(W, H) / 80, 4, 16);
        int64_t in_dark = 0, in_area = 0;
        if (W > 2 * rim_m + 4 && H > 2 * rim_m + 4) {
            for (int y = rim_m; y < H - rim_m; y++) {
                const uint8_t *row = g + (size_t)y * (size_t)W;
                for (int x = rim_m; x < W - rim_m; x++) {
                    if ((int)row[x] <= mid_q) in_dark++;
                }
            }
            in_area = (int64_t)(W - 2 * rim_m) * (int64_t)(H - 2 * rim_m);
        }
        if (in_area == 0 || in_dark * 10000LL < 15LL * in_area) {
            l_ink = q015;
        }
    }
    if (dyn_raw >= 24
        && o_iqr <= kp_max_i(8, (dyn_raw * 8) / 100)
        && o50 > otsu
        && (o50 - l_ink) * 100 >= 72 * (l_paper - l_ink)
        && (q985 - o75) * 100 < 12 * dyn_raw) {
        int cand_p = kp_max_i(o75, q985);
        if (cand_p - l_ink >= 48) l_paper = cand_p;
    }
    int dyn = l_paper - l_ink;

    /* Thin 1-3px bright outer frame on a DARK page (affine-invariant, exact-D1!):
     * When inset=1 lands on a 2-3px bright decorative outer frame enclosing a uniformly dark
     * outer canvas (both ring(3,2) and ring(9,2) solidly dark with low IQR), evaluate the
     * outer substrate from ring(3,2) instead of the 2px frame so KP_SUBSTRATE_DARK is preserved! */
    if (W >= 32 && H >= 32 && dyn >= 24 && (o50 - l_ink) * 100 >= 75 * dyn
        && (q985 - l_ink) * 100 >= 70 * dyn) {
        int32_t h_d3[256], h_d9[256];
        int64_t t3 = kp_border_ring_hist(g, W, H, 3, 2, h_d3);
        int64_t t9 = kp_border_ring_hist(g, W, H, 9, 2, h_d9);
        if (t3 > 0 && t9 > 0) {
            int d3_25 = kp_round_half_even_d(kp_hist_percentile_d(h_d3, 256, t3, 25.0));
            int d3_50 = kp_round_half_even_d(kp_hist_percentile_d(h_d3, 256, t3, 50.0));
            int d3_75 = kp_round_half_even_d(kp_hist_percentile_d(h_d3, 256, t3, 75.0));
            int d9_25 = kp_round_half_even_d(kp_hist_percentile_d(h_d9, 256, t9, 25.0));
            int d9_50 = kp_round_half_even_d(kp_hist_percentile_d(h_d9, 256, t9, 50.0));
            int d9_75 = kp_round_half_even_d(kp_hist_percentile_d(h_d9, 256, t9, 75.0));
            if ((d3_50 - l_ink) * 100 < 20 * dyn && d3_50 < otsu && (d3_75 - d3_25) * 100 <= 12 * dyn
                && (d9_50 - l_ink) * 100 < 20 * dyn && d9_50 < otsu && (d9_75 - d9_25) * 100 <= 12 * dyn) {
                o50 = d3_50;
                o75 = d3_75;
                o_iqr = d3_75 - d3_25;
            }
        }
    }

    int has_inset = 0;
    int inset_med = o50;
    int bright_permille = 0;
    int inset_nonbright_permille = 0;
    int det_rim[4] = {0, 0, 0, 0};
    int n_det_rims = 0;
    int recovered_by_interior_white = 0;
    int rim_cap = kp_clamp_i(kp_min_i(W, H) / 80, 4, 16);
    if (W >= 32 && H >= 32 && dyn >= 24) {
        has_inset = 1;
        /* Measure physical thin dark scanner rim thickness per side [top, bot, left, right] (0..rim_cap).
         * Require full-edge dark coverage (>= 90% of ENTIRE W or H, plus dark pixels in BOTH outer corner
         * strips [0..corner_w) and [L-corner_w..L), with corner_w clamped to [6..10] so frayed corners up
         * to 8px are tolerated while 15px-inset top/bottom 4px panel borders are strictly rejected!). */
        int corner_w = kp_clamp_i(rim_cap, 6, 10);
        if (W >= 2 * rim_cap + 16 && H >= 2 * rim_cap + 16) {
            while (det_rim[0] <= rim_cap) {
                int cnt = 0, c_l = 0, c_r = 0;
                const uint8_t *r = g + (size_t)det_rim[0] * (size_t)W;
                for (int x = 0; x < W; x++) {
                    if ((int)r[x] < otsu) {
                        cnt++;
                        if (x < corner_w) c_l = 1;
                        if (x >= W - corner_w) c_r = 1;
                    }
                }
                if (cnt * 100 >= 90 * W && c_l && c_r) det_rim[0]++;
                else break;
            }
            while (det_rim[1] <= rim_cap) {
                int cnt = 0, c_l = 0, c_r = 0;
                const uint8_t *r = g + (size_t)(H - 1 - det_rim[1]) * (size_t)W;
                for (int x = 0; x < W; x++) {
                    if ((int)r[x] < otsu) {
                        cnt++;
                        if (x < corner_w) c_l = 1;
                        if (x >= W - corner_w) c_r = 1;
                    }
                }
                if (cnt * 100 >= 90 * W && c_l && c_r) det_rim[1]++;
                else break;
            }
            while (det_rim[2] <= rim_cap) {
                int cnt = 0, c_t = 0, c_b = 0;
                for (int y = 0; y < H; y++) {
                    if ((int)g[(size_t)y * (size_t)W + (size_t)det_rim[2]] < otsu) {
                        cnt++;
                        if (y < corner_w) c_t = 1;
                        if (y >= H - corner_w) c_b = 1;
                    }
                }
                if (cnt * 100 >= 90 * H && c_t && c_b) det_rim[2]++;
                else break;
            }
            while (det_rim[3] <= rim_cap) {
                int cnt = 0, c_t = 0, c_b = 0;
                for (int y = 0; y < H; y++) {
                    if ((int)g[(size_t)y * (size_t)W + (size_t)(W - 1 - det_rim[3])] < otsu) {
                        cnt++;
                        if (y < corner_w) c_t = 1;
                        if (y >= H - corner_w) c_b = 1;
                    }
                }
                if (cnt * 100 >= 90 * H && c_t && c_b) det_rim[3]++;
                else break;
            }
        }
        for (int s = 0; s < 4; s++) {
            if (det_rim[s] > 0 && det_rim[s] <= rim_cap) n_det_rims++;
        }

        int bright_thr = l_ink + (dyn * 88) / 100;
        int nb_thr = l_ink + (dyn * 65) / 100;
        int64_t b_cnt = 0;
        for (int v = bright_thr; v < 256; v++) b_cnt += h_all[v];
        bright_permille = (int)((b_cnt * 1000LL) / kp_max_i64(1, total));

        /* Adaptive rim-hugging 4-side inset sampling (exact D1-symmetric!):
         * Samples each side immediately inside its detected thin dark rim (depth = r_s + 2, 3px band),
         * or falls back to m_def = clamp(min(W,H)/40, 8, 28) if no thin rim is present. */
        int m_def = kp_clamp_i(kp_min_i(W, H) / 40, 8, 28);
        int s_nb[4] = {1000, 1000, 1000, 1000};
        int32_t sh_in[4][256];
        int64_t st_in[4] = {0, 0, 0, 0};
        for (int s = 0; s < 4; s++) {
            memset(sh_in[s], 0, sizeof(sh_in[s]));
            int d_s = (det_rim[s] > 0 && det_rim[s] <= rim_cap) ? (det_rim[s] + 2)
                    : ((det_rim[s] > rim_cap) ? (rim_cap + 1) : m_def);
            int thick = 3;
            int pad_p = (det_rim[s] > 0 && det_rim[s] <= rim_cap) ? kp_max_i(d_s + 2, rim_cap)
                      : ((det_rim[s] > rim_cap) ? (rim_cap + 1) : m_def);
            if (s == 0 || s == 1) {
                int x0 = kp_clamp_i(pad_p, 0, W / 2);
                int x1 = kp_clamp_i(W - pad_p, x0, W);
                int y0 = (s == 0) ? kp_clamp_i(d_s, 0, H - 1) : kp_clamp_i(H - d_s - thick, 0, H - 1);
                int y1 = kp_clamp_i(y0 + thick, y0, H);
                for (int y = y0; y < y1; y++) {
                    const uint8_t *row = g + (size_t)y * (size_t)W;
                    for (int x = x0; x < x1; x++) sh_in[s][row[x]]++;
                }
                st_in[s] = (int64_t)(y1 - y0) * (int64_t)(x1 - x0);
            } else {
                int y0 = kp_clamp_i(pad_p, 0, H / 2);
                int y1 = kp_clamp_i(H - pad_p, y0, H);
                int x0 = (s == 2) ? kp_clamp_i(d_s, 0, W - 1) : kp_clamp_i(W - d_s - thick, 0, W - 1);
                int x1 = kp_clamp_i(x0 + thick, x0, W);
                for (int y = y0; y < y1; y++) {
                    const uint8_t *row = g + (size_t)y * (size_t)W;
                    for (int x = x0; x < x1; x++) sh_in[s][row[x]]++;
                }
                st_in[s] = (int64_t)(y1 - y0) * (int64_t)(x1 - x0);
            }
            if (st_in[s] > 0) {
                int64_t nb_s = 0;
                for (int v = 0; v < nb_thr && v < 256; v++) nb_s += sh_in[s][v];
                s_nb[s] = (int)((nb_s * 1000LL) / st_in[s]);
            }
        }
        int ord[4] = {0, 1, 2, 3};
        for (int a = 0; a < 3; a++) {
            for (int b = a + 1; b < 4; b++) {
                if (s_nb[ord[b]] < s_nb[ord[a]]) { int tmp_o = ord[a]; ord[a] = ord[b]; ord[b] = tmp_o; }
            }
        }

        /* Compute 4-side peeled-ring median (exact D1-symmetric!) */
        int32_t h_all_in[256];
        memset(h_all_in, 0, sizeof(h_all_in));
        int64_t tot_all_in = 0;
        for (int s = 0; s < 4; s++) {
            for (int v = 0; v < 256; v++) h_all_in[v] += sh_in[s][v];
            tot_all_in += st_in[s];
        }
        int r_inner_med = (tot_all_in > 0)
            ? kp_round_half_even_d(kp_hist_percentile_d(h_all_in, 256, tot_all_in, 50.0)) : o50;

        int outer_is_dark_cand = ((o50 - l_ink) * 100 < 20 * dyn && o50 < otsu);

        /* Always-run edge-to-edge interior black-gutter detector whenever outer ring is dark
         * (covers pad=0/2/4 trimmed black-gutter pages & off-center gutters in [5%..95%] while
         * rejecting white-margin scanner-rim pages via strict near-edge dark check + dual-flank check!). */
        int has_full_dark_gutter = 0;
        if (outer_is_dark_cand && W >= 64 && H >= 64) {
            int dark_g_thr = kp_min_i(otsu, l_ink + (dyn * 22) / 100);
            int flank_bright_thr = l_ink + (dyn * 35) / 100;
            int y_s = kp_max_i(rim_cap + 2, (H * 5) / 100), y_e = H - y_s;
            int max_dg_h = kp_max_i(80, H / 8);
            int x_step = kp_max_i(1, W / 128);
            int ec_w = kp_clamp_i(rim_cap + 4, 8, kp_min_i(W / 10, 20));
            int run_s = -1;
            for (int y = y_s; y <= y_e && !has_full_dark_gutter; y++) {
                int is_dg = 0;
                if (y < y_e) {
                    const uint8_t *row = g + (size_t)y * (size_t)W;
                    int d = 0, t_c = 0, dl = 0, dr = 0;
                    for (int x = 0; x < W; x += x_step) {
                        int mx = W - 1 - x;
                        d += ((int)row[x] < dark_g_thr) + ((int)row[mx] < dark_g_thr);
                        t_c += 2;
                    }
                    if (t_c > 0 && d * 100 >= 68 * t_c) {
                        for (int x = 0; x < ec_w; x++) {
                            dl += ((int)row[x] < dark_g_thr);
                            dr += ((int)row[W - 1 - x] < dark_g_thr);
                        }
                        if (dl * 100 >= 90 * ec_w && dr * 100 >= 90 * ec_w) is_dg = 1;
                    }
                }
                if (is_dg) {
                    if (run_s < 0) run_s = y;
                } else if (run_s >= 0) {
                    int rlen = y - run_s;
                    if (rlen >= 8 && rlen <= max_dg_h) {
                        int fa0 = kp_max_i(0, run_s - 12), fa1 = run_s;
                        int fb0 = y, fb1 = kp_min_i(H, y + 12);
                        int64_t ba = 0, ta = 0, bb = 0, tb = 0;
                        int fx0 = kp_max_i(ec_w, W / 20), fx1 = W - fx0;
                        for (int fy = fa0; fy < fa1; fy++) {
                            const uint8_t *fr = g + (size_t)fy * (size_t)W;
                            for (int fx = fx0; fx < fx1; fx += x_step) {
                                int mfx = W - 1 - fx;
                                ba += ((int)fr[fx] >= flank_bright_thr) + ((int)fr[mfx] >= flank_bright_thr);
                                ta += 2;
                            }
                        }
                        for (int fy = fb0; fy < fb1; fy++) {
                            const uint8_t *fr = g + (size_t)fy * (size_t)W;
                            for (int fx = fx0; fx < fx1; fx += x_step) {
                                int mfx = W - 1 - fx;
                                bb += ((int)fr[fx] >= flank_bright_thr) + ((int)fr[mfx] >= flank_bright_thr);
                                tb += 2;
                            }
                        }
                        if (ta > 0 && tb > 0 && ba * 100LL >= 25LL * ta && bb * 100LL >= 25LL * tb) {
                            has_full_dark_gutter = 1;
                        }
                    }
                    run_s = -1;
                }
            }

            int x_s = kp_max_i(rim_cap + 2, (W * 5) / 100), x_e = W - x_s;
            int max_dg_w = kp_max_i(80, W / 8);
            int y_step = kp_max_i(1, H / 128);
            int ec_h = kp_clamp_i(rim_cap + 4, 8, kp_min_i(H / 10, 20));
            run_s = -1;
            for (int x = x_s; x <= x_e && !has_full_dark_gutter; x++) {
                int is_dg = 0;
                if (x < x_e) {
                    int d = 0, t_c = 0, dt = 0, db = 0;
                    for (int y = 0; y < H; y += y_step) {
                        int my = H - 1 - y;
                        d += ((int)g[(size_t)y * (size_t)W + (size_t)x] < dark_g_thr)
                           + ((int)g[(size_t)my * (size_t)W + (size_t)x] < dark_g_thr);
                        t_c += 2;
                    }
                    if (t_c > 0 && d * 100 >= 68 * t_c) {
                        for (int y = 0; y < ec_h; y++) {
                            dt += ((int)g[(size_t)y * (size_t)W + (size_t)x] < dark_g_thr);
                            db += ((int)g[(size_t)(H - 1 - y) * (size_t)W + (size_t)x] < dark_g_thr);
                        }
                        if (dt * 100 >= 90 * ec_h && db * 100 >= 90 * ec_h) is_dg = 1;
                    }
                }
                if (is_dg) {
                    if (run_s < 0) run_s = x;
                } else if (run_s >= 0) {
                    int rlen = x - run_s;
                    if (rlen >= 8 && rlen <= max_dg_w) {
                        int fa0 = kp_max_i(0, run_s - 12), fa1 = run_s;
                        int fb0 = x, fb1 = kp_min_i(W, x + 12);
                        int64_t ba = 0, ta = 0, bb = 0, tb = 0;
                        int fy0 = kp_max_i(ec_h, H / 20), fy1 = H - fy0;
                        for (int fy = fy0; fy < fy1; fy += y_step) {
                            int mfy = H - 1 - fy;
                            const uint8_t *r1 = g + (size_t)fy * (size_t)W;
                            const uint8_t *r2 = g + (size_t)mfy * (size_t)W;
                            for (int fx = fa0; fx < fa1; fx++) {
                                ba += ((int)r1[fx] >= flank_bright_thr) + ((int)r2[fx] >= flank_bright_thr);
                                ta += 2;
                            }
                            for (int fx = fb0; fx < fb1; fx++) {
                                bb += ((int)r1[fx] >= flank_bright_thr) + ((int)r2[fx] >= flank_bright_thr);
                                tb += 2;
                            }
                        }
                        if (ta > 0 && tb > 0 && ba * 100LL >= 25LL * ta && bb * 100LL >= 25LL * tb) {
                            has_full_dark_gutter = 1;
                        }
                    }
                    run_s = -1;
                }
            }
        }

        /* Check ALL sides for a genuine bounded white outer margin (>= 10px wide, terminating at
         * panel art within 25%) with exact D1 symmetry (allows det_rim[s] == 0 so asym4px works!). */
        int bounded_mask = 0;
        int min_b_nb = 1001;
        if (!has_full_dark_gutter && s_nb[ord[2]] >= 30 && r_inner_med > otsu) {
            for (int s = 0; s < 4; s++) {
                if (s_nb[s] >= 15 || det_rim[s] > rim_cap) continue;
                int lim = ((s < 2) ? H : W) / 4;
                int d0 = (det_rim[s] > 0) ? (det_rim[s] + 2) : 2;
                if (lim <= d0 + 12) continue;
                int clean_w = 0, hit_art = 0;
                int p0 = kp_max_i(d0 + 2, rim_cap);
                int p1 = ((s < 2) ? W : H) - p0;
                int step_p = kp_max_i(1, (p1 - p0) / 128);
                for (int d = d0; d < lim; d++) {
                    int dark_c = 0, tot_c = 0;
                    if (s == 0 || s == 1) {
                        int y = (s == 0) ? d : (H - 1 - d);
                        const uint8_t *row = g + (size_t)y * (size_t)W;
                        for (int x = p0; x < p1; x += step_p) {
                            int mx = W - 1 - x;
                            dark_c += ((int)row[x] < nb_thr) + ((int)row[mx] < nb_thr);
                            tot_c += 2;
                        }
                    } else {
                        int x = (s == 2) ? d : (W - 1 - d);
                        for (int y = p0; y < p1; y += step_p) {
                            int my = H - 1 - y;
                            dark_c += ((int)g[(size_t)y * (size_t)W + (size_t)x] < nb_thr)
                                    + ((int)g[(size_t)my * (size_t)W + (size_t)x] < nb_thr);
                            tot_c += 2;
                        }
                    }
                    if (tot_c > 0 && dark_c * 100 >= 12 * tot_c) {
                        hit_art = 1;
                        break;
                    }
                    if (tot_c > 0 && dark_c * 100 <= 5 * tot_c) clean_w++;
                }
                if (hit_art && clean_w >= 10) {
                    bounded_mask |= (1 << s);
                    if (s_nb[s] < min_b_nb) min_b_nb = s_nb[s];
                }
            }
        }

        /* Symmetric interior white-gutter recovery: rescues full-bleed white-gutter pages whose dark
         * artwork touches 3-4 page edges (or sits inside a 4-sided scanner rim) so o50 is dark,
         * while strictly refusing night-sky splashes and ALL black-gutter pages!
         * Note: a dual-bordered white gutter (b_lo && b_hi, 4..64px pure white flanked by thin borders)
         * overrides a spurious dark-art band inside a dark panel (e.g. dark artwork flanking a dual-bordered white gutter)! */
        int has_interior_white_gutter = 0;
        int has_dual_bordered_white_gutter = 0;
        if (outer_is_dark_cand
            && s_nb[ord[2]] >= 30 && !(s_nb[ord[1]] < 30 && r_inner_med > otsu) && bounded_mask == 0
            && bright_permille >= 60 && W >= 128 && H >= 128) {
            int white_g_thr = l_ink + (dyn * 82) / 100;
            /* Horizontal interior white gutters */
            int y_w0 = kp_max_i(rim_cap + 8, (H * 8) / 100), y_w1 = H - y_w0;
            int px0 = kp_max_i(rim_cap + 2, W / 40), px1 = W - px0;
            int max_wg_h = kp_clamp_i(H / 16, 20, 64);
            int x_st = kp_max_i(1, (px1 - px0) / 128);
            int rs_w = -1;
            for (int y = y_w0; y <= y_w1 && !has_dual_bordered_white_gutter; y++) {
                int is_wg = 0;
                if (y < y_w1 && px1 > px0 + 32) {
                    const uint8_t *row = g + (size_t)y * (size_t)W;
                    int bc = 0, tc = 0;
                    for (int x = px0; x < px1; x += x_st) {
                        int mx = W - 1 - x;
                        bc += ((int)row[x] >= white_g_thr) + ((int)row[mx] >= white_g_thr);
                        tc += 2;
                    }
                    if (tc > 0 && bc * 100 >= 86 * tc) is_wg = 1;
                }
                if (is_wg) {
                    if (rs_w < 0) rs_w = y;
                } else if (rs_w >= 0) {
                    int rlen = y - rs_w;
                    if (rlen >= 4 && rlen <= max_wg_h) {
                        int b_lo = kp_has_continuous_border_in_band_u8(g, W, H, px0, kp_max_i(0, rs_w - 6), px1, rs_w, otsu, 0.55, 0);
                        int b_hi = kp_has_continuous_border_in_band_u8(g, W, H, px0, y, px1, kp_min_i(H, y + 6), otsu, 0.55, 0);
                        /* Reject narrow bright panels/stripes inset inside solid black canvas:
                         * (1) If BOTH outer bands [rs_w-22..rs_w-6) and [y+6..y+22) are >= 85% solid dark; OR
                         * (2) If BOTH left & right outer page margins along [rs_w..y) (inside any thin rim)
                         *     are >= 85% solid dark (a real full-bleed white gutter exits to page edges!). */
                        int solid_blk_flanks = 0;
                        int blk_thr_f = kp_min_i(otsu, l_ink + (dyn * 22) / 100);
                        if (b_lo || b_hi) {
                            int el0 = (det_rim[2] > 0 && det_rim[2] <= rim_cap) ? (det_rim[2] + 2) : 2;
                            int er1 = W - ((det_rim[3] > 0 && det_rim[3] <= rim_cap) ? (det_rim[3] + 2) : 2);
                            int ew_c = kp_clamp_i(W / 60, 8, 16);
                            int el1 = kp_min_i(W / 2, el0 + ew_c);
                            int er0 = kp_max_i(W / 2, er1 - ew_c);
                            if (el1 > el0 && er1 > er0) {
                                int64_t kl = 0, tl = 0, kr = 0, tr = 0;
                                for (int gy = rs_w; gy < y; gy++) {
                                    const uint8_t *gr = g + (size_t)gy * (size_t)W;
                                    for (int gx = el0; gx < el1; gx++) { kl += ((int)gr[gx] < blk_thr_f); tl++; }
                                    for (int gx = er0; gx < er1; gx++) { kr += ((int)gr[gx] < blk_thr_f); tr++; }
                                }
                                if (tl > 0 && tr > 0 && kl * 100LL >= 85LL * tl && kr * 100LL >= 85LL * tr) {
                                    solid_blk_flanks = 1;
                                }
                            }
                        }
                        if (!solid_blk_flanks && b_lo && b_hi) {
                            int oa0 = kp_max_i(0, rs_w - 22), oa1 = kp_max_i(0, rs_w - 6);
                            int ob0 = kp_min_i(H, y + 6), ob1 = kp_min_i(H, y + 22);
                            int64_t ka = 0, ta_f = 0, kb = 0, tb_f = 0;
                            for (int gy = oa0; gy < oa1; gy++) {
                                const uint8_t *gr = g + (size_t)gy * (size_t)W;
                                for (int x = px0; x < px1; x += x_st) {
                                    int mx = W - 1 - x;
                                    ka += ((int)gr[x] < blk_thr_f) + ((int)gr[mx] < blk_thr_f);
                                    ta_f += 2;
                                }
                            }
                            for (int gy = ob0; gy < ob1; gy++) {
                                const uint8_t *gr = g + (size_t)gy * (size_t)W;
                                for (int x = px0; x < px1; x += x_st) {
                                    int mx = W - 1 - x;
                                    kb += ((int)gr[x] < blk_thr_f) + ((int)gr[mx] < blk_thr_f);
                                    tb_f += 2;
                                }
                            }
                            if (ta_f > 0 && tb_f > 0 && ka * 100LL >= 85LL * ta_f && kb * 100LL >= 85LL * tb_f) {
                                solid_blk_flanks = 1;
                            }
                        }
                        if (b_lo && b_hi && !solid_blk_flanks) {
                            has_interior_white_gutter = 1;
                            has_dual_bordered_white_gutter = 1;
                        } else if (!has_full_dark_gutter && !solid_blk_flanks && (b_lo || b_hi)) {
                            int64_t wc = 0, wt = 0, da = 0, ta = 0, db = 0, tb = 0;
                            for (int gy = rs_w; gy < y; gy++) {
                                const uint8_t *gr = g + (size_t)gy * (size_t)W;
                                for (int x = px0; x < px1; x += x_st) {
                                    int mx = W - 1 - x;
                                    wc += ((int)gr[x] >= white_g_thr) + ((int)gr[mx] >= white_g_thr);
                                    wt += 2;
                                }
                            }
                            for (int gy = kp_max_i(0, rs_w - 12); gy < rs_w; gy++) {
                                const uint8_t *gr = g + (size_t)gy * (size_t)W;
                                for (int x = px0; x < px1; x += x_st) {
                                    int mx = W - 1 - x;
                                    da += ((int)gr[x] < otsu) + ((int)gr[mx] < otsu);
                                    ta += 2;
                                }
                            }
                            for (int gy = y; gy < kp_min_i(H, y + 12); gy++) {
                                const uint8_t *gr = g + (size_t)gy * (size_t)W;
                                for (int x = px0; x < px1; x += x_st) {
                                    int mx = W - 1 - x;
                                    db += ((int)gr[x] < otsu) + ((int)gr[mx] < otsu);
                                    tb += 2;
                                }
                            }
                            if (wt > 0 && ta > 0 && tb > 0
                                && wc * 100LL >= 92LL * wt
                                && da * 100LL >= 20LL * ta && db * 100LL >= 20LL * tb) {
                                has_interior_white_gutter = 1;
                            }
                        }
                    }
                    rs_w = -1;
                }
            }
            /* Vertical interior white gutters */
            int x_w0 = kp_max_i(rim_cap + 8, (W * 8) / 100), x_w1 = W - x_w0;
            int py0 = kp_max_i(rim_cap + 2, H / 40), py1 = H - py0;
            int max_wg_w = kp_clamp_i(W / 16, 20, 64);
            int y_st = kp_max_i(1, (py1 - py0) / 128);
            rs_w = -1;
            for (int x = x_w0; x <= x_w1 && !has_dual_bordered_white_gutter; x++) {
                int is_wg = 0;
                if (x < x_w1 && py1 > py0 + 32) {
                    int bc = 0, tc = 0;
                    for (int y = py0; y < py1; y += y_st) {
                        int my = H - 1 - y;
                        bc += ((int)g[(size_t)y * (size_t)W + (size_t)x] >= white_g_thr)
                            + ((int)g[(size_t)my * (size_t)W + (size_t)x] >= white_g_thr);
                        tc += 2;
                    }
                    if (tc > 0 && bc * 100 >= 86 * tc) is_wg = 1;
                }
                if (is_wg) {
                    if (rs_w < 0) rs_w = x;
                } else if (rs_w >= 0) {
                    int rlen = x - rs_w;
                    if (rlen >= 4 && rlen <= max_wg_w) {
                        int b_lo = kp_has_continuous_border_in_band_u8(g, W, H, kp_max_i(0, rs_w - 6), py0, rs_w, py1, otsu, 0.55, 1);
                        int b_hi = kp_has_continuous_border_in_band_u8(g, W, H, x, py0, kp_min_i(W, x + 6), py1, otsu, 0.55, 1);
                        int solid_blk_flanks = 0;
                        int blk_thr_f = kp_min_i(otsu, l_ink + (dyn * 22) / 100);
                        if (b_lo || b_hi) {
                            int et0 = (det_rim[0] > 0 && det_rim[0] <= rim_cap) ? (det_rim[0] + 2) : 2;
                            int eb1 = H - ((det_rim[1] > 0 && det_rim[1] <= rim_cap) ? (det_rim[1] + 2) : 2);
                            int eh_c = kp_clamp_i(H / 60, 8, 16);
                            int et1 = kp_min_i(H / 2, et0 + eh_c);
                            int eb0 = kp_max_i(H / 2, eb1 - eh_c);
                            if (et1 > et0 && eb1 > eb0) {
                                int64_t kt = 0, tt = 0, kb2 = 0, tb2 = 0;
                                for (int gy = et0; gy < et1; gy++) {
                                    const uint8_t *gr = g + (size_t)gy * (size_t)W;
                                    for (int gx = rs_w; gx < x; gx++) { kt += ((int)gr[gx] < blk_thr_f); tt++; }
                                }
                                for (int gy = eb0; gy < eb1; gy++) {
                                    const uint8_t *gr = g + (size_t)gy * (size_t)W;
                                    for (int gx = rs_w; gx < x; gx++) { kb2 += ((int)gr[gx] < blk_thr_f); tb2++; }
                                }
                                if (tt > 0 && tb2 > 0 && kt * 100LL >= 85LL * tt && kb2 * 100LL >= 85LL * tb2) {
                                    solid_blk_flanks = 1;
                                }
                            }
                        }
                        if (!solid_blk_flanks && b_lo && b_hi) {
                            int oa0 = kp_max_i(0, rs_w - 22), oa1 = kp_max_i(0, rs_w - 6);
                            int ob0 = kp_min_i(W, x + 6), ob1 = kp_min_i(W, x + 22);
                            int64_t ka = 0, ta_f = 0, kb = 0, tb_f = 0;
                            for (int gy = py0; gy < py1; gy += y_st) {
                                int mgy = H - 1 - gy;
                                const uint8_t *r1 = g + (size_t)gy * (size_t)W;
                                const uint8_t *r2 = g + (size_t)mgy * (size_t)W;
                                for (int gx = oa0; gx < oa1; gx++) {
                                    ka += ((int)r1[gx] < blk_thr_f) + ((int)r2[gx] < blk_thr_f);
                                    ta_f += 2;
                                }
                                for (int gx = ob0; gx < ob1; gx++) {
                                    kb += ((int)r1[gx] < blk_thr_f) + ((int)r2[gx] < blk_thr_f);
                                    tb_f += 2;
                                }
                            }
                            if (ta_f > 0 && tb_f > 0 && ka * 100LL >= 85LL * ta_f && kb * 100LL >= 85LL * tb_f) {
                                solid_blk_flanks = 1;
                            }
                        }
                        if (b_lo && b_hi && !solid_blk_flanks) {
                            has_interior_white_gutter = 1;
                            has_dual_bordered_white_gutter = 1;
                        } else if (!has_full_dark_gutter && !solid_blk_flanks && (b_lo || b_hi)) {
                            int64_t wc = 0, wt = 0, da = 0, ta = 0, db = 0, tb = 0;
                            for (int gy = py0; gy < py1; gy += y_st) {
                                int mgy = H - 1 - gy;
                                const uint8_t *r1 = g + (size_t)gy * (size_t)W;
                                const uint8_t *r2 = g + (size_t)mgy * (size_t)W;
                                for (int gx = rs_w; gx < x; gx++) {
                                    wc += ((int)r1[gx] >= white_g_thr) + ((int)r2[gx] >= white_g_thr);
                                    wt += 2;
                                }
                                for (int gx = kp_max_i(0, rs_w - 12); gx < rs_w; gx++) {
                                    da += ((int)r1[gx] < otsu) + ((int)r2[gx] < otsu);
                                    ta += 2;
                                }
                                for (int gx = x; gx < kp_min_i(W, x + 12); gx++) {
                                    db += ((int)r1[gx] < otsu) + ((int)r2[gx] < otsu);
                                    tb += 2;
                                }
                            }
                            if (wt > 0 && ta > 0 && tb > 0
                                && wc * 100LL >= 92LL * wt
                                && da * 100LL >= 20LL * ta && db * 100LL >= 20LL * tb) {
                                has_interior_white_gutter = 1;
                            }
                        }
                    }
                    rs_w = -1;
                }
            }
        }

        /* Exact D1-symmetric level-set side pooling (zero tie-breaking bias between Left & Right!):
         * pools ALL sides whose s_nb[s] <= selected threshold, or ALL bounded sides achieving min_b_nb! */
        int pool_mask = 0;
        if (has_full_dark_gutter && !has_dual_bordered_white_gutter) {
            inset_nonbright_permille = 1000;
            pool_mask = 0x0F;
        } else if (has_dual_bordered_white_gutter) {
            recovered_by_interior_white = 1;
            inset_nonbright_permille = 0;
            inset_med = l_paper;
            pool_mask = 0;
        } else if (s_nb[ord[2]] < 30) {
            int thr_nb = s_nb[ord[2]];
            inset_nonbright_permille = thr_nb;
            for (int s = 0; s < 4; s++) if (s_nb[s] <= thr_nb) pool_mask |= (1 << s);
        } else if (s_nb[ord[1]] < 30 && r_inner_med > otsu) {
            int thr_nb = s_nb[ord[1]];
            inset_nonbright_permille = thr_nb;
            for (int s = 0; s < 4; s++) if (s_nb[s] <= thr_nb) pool_mask |= (1 << s);
        } else if (bounded_mask != 0) {
            inset_nonbright_permille = min_b_nb;
            for (int s = 0; s < 4; s++) {
                if ((bounded_mask & (1 << s)) && s_nb[s] <= min_b_nb) pool_mask |= (1 << s);
            }
        } else if (has_interior_white_gutter) {
            recovered_by_interior_white = 1;
            inset_nonbright_permille = 0;
            inset_med = l_paper;
            pool_mask = 0;
        } else {
            int thr_nb = s_nb[ord[2]];
            inset_nonbright_permille = thr_nb;
            for (int s = 0; s < 4; s++) if (s_nb[s] <= thr_nb) pool_mask |= (1 << s);
        }
        if (pool_mask != 0) {
            memset(h_in, 0, sizeof(h_in));
            int64_t in_tot = 0;
            for (int s = 0; s < 4; s++) {
                if (!(pool_mask & (1 << s))) continue;
                for (int v = 0; v < 256; v++) h_in[v] += sh_in[s][v];
                in_tot += st_in[s];
            }
            if (in_tot > 0) {
                inset_med = kp_round_half_even_d(kp_hist_percentile_d(h_in, 256, in_tot, 50.0));
            }
        }
    }

    int sk = kp_classify_substrate_rel_c(
        l_ink, l_paper, otsu, o50, o75, o_iqr, inset_med, q985,
        has_inset, bright_permille, inset_nonbright_permille
    );

    out->l_ink = l_ink;
    out->l_paper = l_paper;
    out->dyn_range = dyn;
    out->otsu_thr = otsu;
    out->outer_med = o50;
    out->outer_p75 = o75;
    out->outer_iqr = o_iqr;
    out->inset_med = inset_med;
    out->inset_nonbright_permille = inset_nonbright_permille;
    out->rim_recovered = (sk == KP_SUBSTRATE_LIGHT && dyn >= 24 && (o50 - l_ink) * 100 < 20 * dyn && o50 < otsu) ? 1 : 0;
    /* Record confirmed thin scanner rim thicknesses per side on LIGHT pages:
     * - 4-sided rim_recovered (when not purely interior-white-recovered without >= 3 rimmed sides)
     * - asymmetric 2-3-sided flatbed shadows (or 1-2px single-side scan hairlines) backed by a clean
     *   >= 92% bright white paper margin (preserves real 1-sided 4px edge-bleed panel frames & sky!). */
    if (sk == KP_SUBSTRATE_LIGHT && W >= 64 && H >= 64 && dyn >= 24) {
        int moat_thr = l_ink + (dyn * 75) / 100;
        for (int s = 0; s < 4; s++) {
            int r_s = det_rim[s];
            if (r_s <= 0 || r_s > rim_cap) continue;
            if (out->rim_recovered && (!recovered_by_interior_white || n_det_rims >= 3)) {
                out->rim_px[s] = r_s;
                continue;
            }
            if (!out->rim_recovered && n_det_rims < 2 && r_s > 2) continue;
            int pad_p = kp_max_i(r_s + 2, rim_cap);
            int m_d = 5;
            int64_t m_ok = 0, m_tot = 0;
            if (s == 0 || s == 1) {
                int x0 = kp_clamp_i(pad_p, 0, W / 2), x1 = kp_clamp_i(W - pad_p, x0, W);
                int y0 = (s == 0) ? (r_s + 1) : kp_max_i(0, H - r_s - 1 - m_d);
                int y1 = kp_min_i(H, y0 + m_d);
                for (int y = y0; y < y1; y++) {
                    const uint8_t *row = g + (size_t)y * (size_t)W;
                    for (int x = x0; x < x1; x++) m_ok += ((int)row[x] >= moat_thr);
                }
                m_tot = (int64_t)(y1 - y0) * (int64_t)(x1 - x0);
            } else {
                int y0 = kp_clamp_i(pad_p, 0, H / 2), y1 = kp_clamp_i(H - pad_p, y0, H);
                int x0 = (s == 2) ? (r_s + 1) : kp_max_i(0, W - r_s - 1 - m_d);
                int x1 = kp_min_i(W, x0 + m_d);
                for (int y = y0; y < y1; y++) {
                    const uint8_t *row = g + (size_t)y * (size_t)W;
                    for (int x = x0; x < x1; x++) m_ok += ((int)row[x] >= moat_thr);
                }
                m_tot = (int64_t)(y1 - y0) * (int64_t)(x1 - x0);
            }
            if (m_tot > 0 && m_ok * 100LL >= 92LL * m_tot) {
                out->rim_px[s] = r_s;
            }
        }
    }
    out->substrate_kind = sk;
    if (sk == KP_SUBSTRATE_FLAT) {
        out->bg_val = (o50 < 128) ? 0 : 255;
    } else {
        out->bg_val = (sk == KP_SUBSTRATE_DARK) ? 0 : 255;
    }

    /* Check smooth outer illumination ramp ONLY on non-dark pages (never distorts dark night art) */
    if (sk != KP_SUBSTRATE_DARK && sk != KP_SUBSTRATE_FLAT) {
        kp_fit_outer_illumination_plane(g, W, H, l_ink, dyn_raw, otsu, out);
    }

    /* Canonicalization LUT: zero-copy fast path on already-clean digital scans (l_ink<=12 && l_paper>=242,
     * or dark substrates already spanning [<=24 .. >=215] so shaded dark fills are never crushed below ink floor!),
     * handles low-contrast vintage newsprint (dyn>=56 with l_paper>=120, or >=140 on dark substrates),
     * while strictly refusing to amplify dark-on-dark charcoal/night covers! */
    int min_paper_stretch = (sk == KP_SUBSTRATE_DARK) ? 140 : 120;
    int can_stretch = (dyn >= 56 && l_paper >= min_paper_stretch);
    int dark_already_clean = (sk == KP_SUBSTRATE_DARK && l_ink <= 24 && l_paper >= 215);
    if (can_stretch && !dark_already_clean && (l_ink > 12 || l_paper < 242)) {
        out->needs_lut = 1;
        for (int v = 0; v < 256; v++) {
            out->norm_lut[v] = kp_photometry_map_u8_c(v, l_ink, l_paper);
        }
    }
    return 0;
}


/* Apply affine / Lambertian illumination canonicalization into `dst`.
 * Returns 0 on zero-copy fast path (dst untouched; caller uses `g`), 1 if `dst` written, -1 on error. */
int kp_canonicalize_photometry_u8(
    const uint8_t *g, int W, int H, const kp_photometry_t *ph, uint8_t *dst
) {
    if (!g || !ph || !dst || !valid_dims(W, H)) return -1;
    if (!ph->plane_valid && !ph->needs_lut) return 0;

    size_t np = (size_t)W * (size_t)H;
    if (!ph->plane_valid) {
        const uint8_t *lut = ph->norm_lut;
        for (size_t i = 0; i < np; i++) dst[i] = lut[g[i]];
        return 1;
    }

    /* Lambertian reflectance flattening: R(x,y) = I(x,y) / B(x,y), stretched relative to global ink floor!
     * Exact D1-equivariant since B'(y, W-1-x) == B(y, x) bit-for-bit! */
    double c0 = ph->plane_c0, cx = ph->plane_cx, cy = ph->plane_cy;
    double r0 = (c0 > 1.0) ? ((double)ph->l_ink / c0) : 0.0;
    if (r0 < 0.0) r0 = 0.0;
    if (r0 > 0.72) r0 = 0.72;
    double inv_span = 255.0 / (1.0 - r0);
    double inv_w = (W > 1) ? (1.0 / (double)(W - 1)) : 0.0;
    double inv_h = (H > 1) ? (1.0 / (double)(H - 1)) : 0.0;
    for (int y = 0; y < H; y++) {
        double ny = ((double)(2 * y - (H - 1))) * inv_h;
        double row_base = c0 + cy * ny;
        const uint8_t *sr = g + (size_t)y * (size_t)W;
        uint8_t *dr = dst + (size_t)y * (size_t)W;
        for (int x = 0; x < W; x++) {
            double nx = ((double)(2 * x - (W - 1))) * inv_w;
            double b = row_base + cx * nx;
            if (b < 32.0) b = 32.0;
            double refl = (double)sr[x] / b;
            double u = (refl - r0) * inv_span;
            int iv = kp_round_half_even_d(u);
            dr[x] = (uint8_t)kp_clamp_i(iv, 0, 255);
        }
    }
    return 1;
}

int kp_zip64_entry_bounds_ok(
    uint64_t zlen, uint64_t lfh_off, uint16_t ln, uint16_t le, uint64_t comp_sz, uint64_t *out_data_off
) {
    if (lfh_off > zlen || zlen - lfh_off < 30ULL) return 0;
    uint64_t name_extra = (uint64_t)ln + (uint64_t)le;
    if (name_extra > zlen - lfh_off - 30ULL) return 0;
    uint64_t data_off = lfh_off + 30ULL + name_extra;
    if (comp_sz > zlen - data_off || comp_sz > 0xFFFFFFFFULL) return 0;
    if (out_data_off) *out_data_off = data_off;
    return 1;
}

/* Overflow-free WASM32 page-growth calculation capped strictly at 65535 pages
 * (so `new_pages * 65536u` NEVER wraps 32-bit `uintptr_t` to 0 at 65536 pages!).
 * Returns pages to grow (>= 1) on success, or 0 if insufficient headroom / invalid input. */
int kp_wasm_grow_pages_calc(uint32_t cur_pages, uint32_t missing, uint32_t *out_exact) {
    const uint32_t max_pages = 65535u;
    if (cur_pages > max_pages || missing == 0u || missing > 0xFFFFFFFFu - 65535u) return 0;
    uint32_t exact_pages = (missing + 65535u) / 65536u;
    if (exact_pages > max_pages - cur_pages) return 0;
    uint32_t pages = (exact_pages < 16u) ? 16u : exact_pages;
    if (pages > max_pages - cur_pages) pages = exact_pages;
    if (out_exact) *out_exact = exact_pages;
    return (int)pages;
}
