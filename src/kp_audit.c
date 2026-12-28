#include "kp_internal.h"

/* =========================================================================
 * L5 Native 10-Axis Orthogonal QA Auditor & Scoring Engine (src/kp_audit.c)
 * ========================================================================= */

static inline double kp_round_nd(double v, double scale) {
    if (!kp_is_finite_d(v) || !(scale > 0.0)) return 0.0;
    double vs = v * scale;
    if (vs >= 4503599627370496.0 || vs <= -4503599627370496.0) return v;
    int64_t i = (int64_t)vs;
    double d = vs - (double)i;
    if (d > 0.5) i += 1;
    else if (d < -0.5) i -= 1;
    else if (d == 0.5) { if (i & 1LL) i += 1; }
    else if (d == -0.5) { if (i & 1LL) i -= 1; }
    return (double)i / scale;
}

static inline uint8_t kp_is_fg(uint8_t v, int bg_val, uint8_t dark_thr, uint8_t light_thr) {
    return (bg_val == 255) ? (uint8_t)(v < dark_thr) : (uint8_t)(v > light_thr);
}

static int kp_rasterize_region_into_mask(
    const kp_region_list_t *list, int idx, int page_w, int page_h,
    int *out_x0, int *out_y0, int *out_x1, int *out_y1, uint8_t **out_sub
) {
    const kp_region_t *reg = &list->regions[idx];
    int x0 = kp_clamp_i((int)reg->x0, 0, page_w);
    int y0 = kp_clamp_i((int)reg->y0, 0, page_h);
    int x1 = kp_clamp_i((int)reg->x1, x0, page_w);
    int y1 = kp_clamp_i((int)reg->y1, y0, page_h);
    *out_x0 = x0; *out_y0 = y0; *out_x1 = x1; *out_y1 = y1;
    *out_sub = NULL;
    if (x1 <= x0 || y1 <= y0) return 0;

    int cw = x1 - x0, ch = y1 - y0;
    size_t csz = (size_t)cw * (size_t)ch;
    uint8_t *sub = (uint8_t *)malloc(csz);
    if (!sub) return -1;

    if (reg->poly_count >= 3 && reg->poly_offset >= 0 && list->poly_xy
        && (int64_t)reg->poly_offset * 2LL + (int64_t)reg->poly_count * 2LL <= (int64_t)list->poly_xy_len) {
        if (kp_rasterize_poly_u8(list->poly_xy + (size_t)reg->poly_offset * 2u, reg->poly_count, x0, y0, cw, ch, sub) != 0) {
            memset(sub, 1, csz);
        } else {
            for (size_t k = 0; k < csz; k++) sub[k] = (sub[k] != 0u) ? 1u : 0u;
        }
    } else {
        memset(sub, 1, csz);
    }

    if (reg->mask_offset >= 0 && list->masks_u8 && reg->mask_w == cw && reg->mask_h == ch
        && (int64_t)reg->mask_offset + (int64_t)csz <= (int64_t)list->masks_len) {
        const uint8_t *mk = list->masks_u8 + (size_t)reg->mask_offset;
        for (size_t k = 0; k < csz; k++) {
            if (!mk[k]) sub[k] = 0u;
        }
    }
    *out_sub = sub;
    return 0;
}

/* ---- 1. Detached Dropped Ink ---- */

KP_API int kp_audit_detached_dropped_ink_u8(
    const uint8_t *gray, int w, int h, const int *boxes4, int n_boxes, int bg_val, int *out_4
) {
    if (!gray || !valid_dims(w, h) || n_boxes < 0 || n_boxes > 4096 || (n_boxes > 0 && !boxes4) || !out_4) return -1;
    size_t n = (size_t)w * (size_t)h;
    uint8_t *exact_u = (uint8_t *)calloc(n, 1u);
    uint8_t *dil_u = (uint8_t *)calloc(n, 1u);
    uint8_t *detached = (uint8_t *)malloc(n);
    if (!exact_u || !dil_u || !detached) {
        free(exact_u); free(dil_u); free(detached);
        return -1;
    }

    int btol = kp_max_i(2, kp_round_half_even_d(0.0025 * (double)kp_min_i(h, w)));
    for (int i = 0; i < n_boxes; i++) {
        int x0 = boxes4[i * 4 + 0], y0 = boxes4[i * 4 + 1];
        int x1 = boxes4[i * 4 + 2], y1 = boxes4[i * 4 + 3];
        int ex0 = kp_clamp_i(x0, 0, w), ey0 = kp_clamp_i(y0, 0, h);
        int ex1 = kp_clamp_i(x1, ex0, w), ey1 = kp_clamp_i(y1, ey0, h);
        for (int y = ey0; y < ey1; y++) {
            memset(exact_u + (size_t)y * (size_t)w + (size_t)ex0, 1, (size_t)(ex1 - ex0));
        }
        int dx0 = kp_clamp_i64_to_i((int64_t)x0 - (int64_t)btol, 0, w);
        int dy0 = kp_clamp_i64_to_i((int64_t)y0 - (int64_t)btol, 0, h);
        int dx1 = kp_clamp_i64_to_i((int64_t)x1 + (int64_t)btol, dx0, w);
        int dy1 = kp_clamp_i64_to_i((int64_t)y1 + (int64_t)btol, dy0, h);
        for (int y = dy0; y < dy1; y++) {
            memset(dil_u + (size_t)y * (size_t)w + (size_t)dx0, 1, (size_t)(dx1 - dx0));
        }
    }

    int raw_dropped = 0, any_det = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t fg = kp_is_fg(gray[i], bg_val, 140u, 115u);
        if (fg && !exact_u[i]) raw_dropped++;
        uint8_t d = (fg && !dil_u[i]) ? 1u : 0u;
        detached[i] = d;
        if (d) any_det = 1;
    }
    free(exact_u);
    free(dil_u);

    int cc_count = 0, tot_px = 0, max_cc = 0;
    if (any_det) {
        const int max_bb = 16384;
        int32_t *labels = (int32_t *)kp_malloc_n(n, sizeof(int32_t));
        int *bboxes = (int *)kp_malloc_n((size_t)max_bb * 5u, sizeof(int));
        if (!labels || !bboxes) {
            free(labels); free(bboxes); free(detached);
            return -1;
        }
        int total = cc_label_u8(detached, w, h, labels, bboxes, max_bb);
        free(labels);
        if (total < 0) { free(bboxes); free(detached); return -1; }
        int stored = kp_min_i(total, max_bb);
        int min_px = kp_max_i(6, kp_round_half_even_d(0.000008 * (double)n));
        int edge_lim = kp_clamp_i(kp_round_half_even_d(0.004 * (double)kp_min_i(w, h)), 3, 6);
        for (int k = 0; k < stored; k++) {
            int bx0 = bboxes[k * 5 + 0], by0 = bboxes[k * 5 + 1];
            int bx1 = bboxes[k * 5 + 2], by1 = bboxes[k * 5 + 3];
            int px = bboxes[k * 5 + 4];
            int bw = bx1 - bx0, bh = by1 - by0;
            int is_edge = (((bx0 <= 1 || bx1 >= w - 1) && bw <= edge_lim) || ((by0 <= 1 || by1 >= h - 1) && bh <= edge_lim));
            if (is_edge) continue;
            if (px >= min_px && kp_max_i(bw, bh) >= 3) {
                cc_count++;
                tot_px += px;
                if (px > max_cc) max_cc = px;
            }
        }
        free(bboxes);
    }
    free(detached);

    out_4[0] = raw_dropped;
    out_4[1] = cc_count;
    out_4[2] = tot_px;
    out_4[3] = max_cc;
    return 0;
}

/* ---- 2. Overlap & Content Conservation ---- */

KP_API int kp_audit_overlap_conservation_u8(
    const uint8_t *gray, int w, int h, const kp_region_list_t *regions, int bg_val,
    double *out_cov_frac, int *out_dup_px, double *out_dup_frac, int *out_dup_max_cc
) {
    if (!gray || !valid_dims(w, h) || !out_cov_frac || !out_dup_px || !out_dup_frac || !out_dup_max_cc) return -1;
    if (regions && (regions->count < 0 || regions->count > 4096 || (regions->count > 0 && !regions->regions))) return -1;
    size_t n = (size_t)w * (size_t)h;
    int64_t total_fg = 0;
    for (size_t i = 0; i < n; i++) total_fg += kp_is_fg(gray[i], bg_val, 140u, 115u);

    if (total_fg == 0 || !regions || regions->count <= 0) {
        *out_cov_frac = 1.0;
        *out_dup_px = 0;
        *out_dup_frac = 0.0;
        *out_dup_max_cc = 0;
        return 0;
    }

    uint16_t *cover = (uint16_t *)calloc(n, sizeof(uint16_t));
    if (!cover) return -1;
    for (int i = 0; i < regions->count; i++) {
        int x0, y0, x1, y1;
        uint8_t *sub = NULL;
        if (kp_rasterize_region_into_mask(regions, i, w, h, &x0, &y0, &x1, &y1, &sub) != 0) {
            free(cover);
            return -1;
        }
        if (sub) {
            int cw = x1 - x0;
            for (int y = y0; y < y1; y++) {
                uint16_t *crow = cover + (size_t)y * (size_t)w + (size_t)x0;
                const uint8_t *srow = sub + (size_t)(y - y0) * (size_t)cw;
                for (int x = 0; x < cw; x++) crow[x] = (uint16_t)(crow[x] + srow[x]);
            }
            free(sub);
        }
    }

    uint8_t *dup_mask = (uint8_t *)malloc(n);
    if (!dup_mask) { free(cover); return -1; }
    int64_t covered_fg = 0;
    int any_dup = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t fg = kp_is_fg(gray[i], bg_val, 140u, 115u);
        if (fg && cover[i] >= 1u) covered_fg++;
        uint8_t dm = (fg && cover[i] >= 2u) ? 1u : 0u;
        dup_mask[i] = dm;
        if (dm) any_dup = 1;
    }
    free(cover);

    int dup_px = 0, dup_max_cc = 0;
    if (any_dup) {
        const int max_bb = 16384;
        int32_t *labels = (int32_t *)kp_malloc_n(n, sizeof(int32_t));
        int *bboxes = (int *)kp_malloc_n((size_t)max_bb * 5u, sizeof(int));
        if (!labels || !bboxes) {
            free(labels); free(bboxes); free(dup_mask);
            return -1;
        }
        int total = cc_label_u8(dup_mask, w, h, labels, bboxes, max_bb);
        free(labels);
        if (total < 0) { free(bboxes); free(dup_mask); return -1; }
        int stored = kp_min_i(total, max_bb);
        int min_dup = kp_max_i(20, kp_round_half_even_d(0.00002 * (double)n));
        for (int k = 0; k < stored; k++) {
            int bx0 = bboxes[k * 5 + 0], by0 = bboxes[k * 5 + 1];
            int bx1 = bboxes[k * 5 + 2], by1 = bboxes[k * 5 + 3];
            int px = bboxes[k * 5 + 4];
            if (px >= min_dup && kp_min_i(bx1 - bx0, by1 - by0) >= 4) {
                dup_px += px;
                if (px > dup_max_cc) dup_max_cc = px;
            }
        }
        free(bboxes);
    }
    free(dup_mask);

    *out_cov_frac = kp_round_nd((double)covered_fg / (double)total_fg, 10000.0);
    *out_dup_px = dup_px;
    *out_dup_frac = kp_round_nd((double)dup_px / (double)total_fg, 10000.0);
    *out_dup_max_cc = dup_max_cc;
    return 0;
}

KP_API int kp_audit_mask_erased_ink_u8(
    const uint8_t *gray, int w, int h, const kp_region_list_t *regions, int bg_val,
    int *out_erased_px, int *out_erased_max_cc
) {
    if (!gray || !valid_dims(w, h) || !out_erased_px || !out_erased_max_cc) return -1;
    if (regions && (regions->count < 0 || regions->count > 4096 || (regions->count > 0 && !regions->regions))) return -1;
    *out_erased_px = 0;
    *out_erased_max_cc = 0;
    if (!regions || regions->count <= 0) return 0;

    int any_masked = 0;
    for (int i = 0; i < regions->count; i++) {
        if (regions->regions[i].mask_offset >= 0 || regions->regions[i].poly_count > 0) {
            any_masked = 1;
            break;
        }
    }
    if (!any_masked) return 0;

    size_t n = 0;
    if (!kp_mul_size((size_t)w, (size_t)h, &n)) return -1;
    uint8_t *in_box = (uint8_t *)calloc(n, 1u);
    uint8_t *cov = (uint8_t *)calloc(n, 1u);
    uint8_t *erased = (uint8_t *)malloc(n);
    if (!in_box || !cov || !erased) {
        free(in_box); free(cov); free(erased);
        return -1;
    }

    for (int i = 0; i < regions->count; i++) {
        const kp_region_t *rg = &regions->regions[i];
        int bx0 = kp_clamp_i(rg->x0, 0, w), by0 = kp_clamp_i(rg->y0, 0, h);
        int bx1 = kp_clamp_i(rg->x1, bx0, w), by1 = kp_clamp_i(rg->y1, by0, h);
        for (int y = by0; y < by1; y++) {
            memset(in_box + (size_t)y * (size_t)w + (size_t)bx0, 1, (size_t)(bx1 - bx0));
        }
        int x0, y0, x1, y1;
        uint8_t *sub = NULL;
        if (kp_rasterize_region_into_mask(regions, i, w, h, &x0, &y0, &x1, &y1, &sub) != 0) {
            free(in_box); free(cov); free(erased);
            return -1;
        }
        if (sub) {
            int cw = x1 - x0;
            for (int y = y0; y < y1; y++) {
                uint8_t *crow = cov + (size_t)y * (size_t)w + (size_t)x0;
                const uint8_t *srow = sub + (size_t)(y - y0) * (size_t)cw;
                for (int x = 0; x < cw; x++) {
                    if (srow[x]) crow[x] = 1u;
                }
            }
            free(sub);
        }
    }

    int any_er = 0;
    for (size_t i = 0; i < n; i++) {
        uint8_t fg = kp_is_fg(gray[i], bg_val, 140u, 115u);
        uint8_t e = (fg && in_box[i] && !cov[i]) ? 1u : 0u;
        erased[i] = e;
        if (e) any_er = 1;
    }
    free(in_box);
    free(cov);

    int er_px = 0, er_max_cc = 0;
    if (any_er) {
        const int max_bb = 16384;
        int32_t *labels = (int32_t *)kp_malloc_n(n, sizeof(int32_t));
        int *bboxes = (int *)kp_malloc_n((size_t)max_bb * 5u, sizeof(int));
        if (!labels || !bboxes) {
            free(labels); free(bboxes); free(erased);
            return -1;
        }
        int total = cc_label_u8(erased, w, h, labels, bboxes, max_bb);
        free(labels);
        if (total < 0) { free(bboxes); free(erased); return -1; }
        int stored = kp_min_i(total, max_bb);
        int min_px = kp_max_i(8, kp_round_half_even_d(0.00001 * (double)n));
        for (int k = 0; k < stored; k++) {
            int bx0 = bboxes[k * 5 + 0], by0 = bboxes[k * 5 + 1];
            int bx1 = bboxes[k * 5 + 2], by1 = bboxes[k * 5 + 3];
            int px = bboxes[k * 5 + 4];
            if (px >= min_px && kp_max_i(bx1 - bx0, by1 - by0) >= 3) {
                er_px += px;
                if (px > er_max_cc) er_max_cc = px;
            }
        }
        free(bboxes);
    }
    free(erased);
    *out_erased_px = er_px;
    *out_erased_max_cc = er_max_cc;
    return 0;
}

/* ---- 3. Text & Speech-Bubble Bisection ---- */

typedef struct {
    int32_t cid;
    int32_t x0, y0, x1, y1, px;
} kp_text_cc_t;

static int kp_find_text_like_ccs(
    const uint8_t *gray, int w, int h, int ref_short,
    int32_t **out_labels, kp_text_cc_t **out_ccs, int *out_n
) {
    size_t n = (size_t)w * (size_t)h;
    int sh_d = (ref_short > 0) ? ref_short : kp_min_i(h, w);
    uint8_t *dark = (uint8_t *)malloc(n);
    int32_t *labels = (int32_t *)kp_malloc_n(n, sizeof(int32_t));
    const int max_bb = 32768;
    int *bboxes = (int *)kp_malloc_n((size_t)max_bb * 5u, sizeof(int));
    if (!dark || !labels || !bboxes) {
        free(dark); free(labels); free(bboxes);
        return -1;
    }
    for (size_t i = 0; i < n; i++) dark[i] = (gray[i] < 145u) ? 1u : 0u;
    int total = cc_label_u8(dark, w, h, labels, bboxes, max_bb);
    free(dark);
    if (total < 0) { free(labels); free(bboxes); return -1; }
    int stored = kp_min_i(total, max_bb);

    int min_dim = kp_max_i(2, kp_round_half_even_d(0.002 * (double)sh_d));
    int max_dim = kp_max_i(14, kp_round_half_even_d(0.055 * (double)sh_d));
    int flat_h_lim = kp_max_i(4, kp_round_half_even_d(0.004 * (double)sh_d));

    kp_text_cc_t *ccs = (kp_text_cc_t *)malloc((size_t)kp_max_i(1, stored) * sizeof(kp_text_cc_t));
    if (!ccs) { free(labels); free(bboxes); return -1; }
    int cnt = 0;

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

        int py0 = kp_max_i(0, y0 - 2), py1 = kp_min_i(h, y1 + 2);
        int px0 = kp_max_i(0, x0 - 2), px1 = kp_min_i(w, x1 + 2);
        if (kp_patch_frac_ge(gray, w, py0, py1, px0, px1, 205u) >= 0.30) {
            ccs[cnt].cid = (int32_t)(k + 1);
            ccs[cnt].x0 = (int32_t)x0; ccs[cnt].y0 = (int32_t)y0;
            ccs[cnt].x1 = (int32_t)x1; ccs[cnt].y1 = (int32_t)y1;
            ccs[cnt].px = (int32_t)px;
            cnt++;
        }
    }
    free(bboxes);
    *out_labels = labels;
    *out_ccs = ccs;
    *out_n = cnt;
    return 0;
}

typedef struct {
    int32_t bid;
    int32_t rid;
} kp_bid_rid_t;

static inline int kp_bid_rid_lt(kp_bid_rid_t a, kp_bid_rid_t b) {
    return (a.bid < b.bid) || (a.bid == b.bid && a.rid < b.rid);
}

static void kp_sort_bid_rid(kp_bid_rid_t *arr, int n) {
    for (int start = n / 2 - 1; start >= 0; start--) {
        int root = start;
        while (root * 2 + 1 < n) {
            int child = root * 2 + 1;
            if (child + 1 < n && kp_bid_rid_lt(arr[child], arr[child + 1])) child++;
            if (!kp_bid_rid_lt(arr[root], arr[child])) break;
            kp_bid_rid_t tmp = arr[root]; arr[root] = arr[child]; arr[child] = tmp;
            root = child;
        }
    }
    for (int end = n - 1; end > 0; end--) {
        kp_bid_rid_t tmp = arr[end]; arr[end] = arr[0]; arr[0] = tmp;
        int root = 0;
        while (root * 2 + 1 < end) {
            int child = root * 2 + 1;
            if (child + 1 < end && kp_bid_rid_lt(arr[child], arr[child + 1])) child++;
            if (!kp_bid_rid_lt(arr[root], arr[child])) break;
            kp_bid_rid_t t2 = arr[root]; arr[root] = arr[child]; arr[child] = t2;
            root = child;
        }
    }
}

KP_API int kp_audit_bubble_text_bisection_u8(
    const uint8_t *gray, int w, int h, const kp_region_list_t *regions,
    int *out_bisected_text, int *out_bisected_bubbles
) {
    if (!gray || !valid_dims(w, h) || !out_bisected_text || !out_bisected_bubbles) return -1;
    if (regions && (regions->count < 0 || regions->count > 4096 || (regions->count > 0 && !regions->regions))) return -1;
    *out_bisected_text = 0;
    *out_bisected_bubbles = 0;
    if (!regions || regions->count <= 1) return 0;

    size_t n = (size_t)w * (size_t)h;
    int n_reg = regions->count;
    int32_t *owner = (int32_t *)calloc(n, sizeof(int32_t));
    if (!owner) return -1;
    for (int i = 0; i < n_reg; i++) {
        int x0, y0, x1, y1;
        uint8_t *sub = NULL;
        if (kp_rasterize_region_into_mask(regions, i, w, h, &x0, &y0, &x1, &y1, &sub) != 0) {
            free(owner);
            return -1;
        }
        if (sub) {
            int cw = x1 - x0;
            int32_t ridx = (int32_t)(i + 1);
            for (int y = y0; y < y1; y++) {
                int32_t *orow = owner + (size_t)y * (size_t)w + (size_t)x0;
                const uint8_t *srow = sub + (size_t)(y - y0) * (size_t)cw;
                for (int x = 0; x < cw; x++) {
                    if (orow[x] == 0 && srow[x]) orow[x] = ridx;
                }
            }
            free(sub);
        }
    }

    int32_t *labels = NULL;
    kp_text_cc_t *tccs = NULL;
    int n_tccs = 0;
    if (kp_find_text_like_ccs(gray, w, h, 0, &labels, &tccs, &n_tccs) != 0) {
        free(owner);
        return -1;
    }
    if (n_tccs == 0) {
        free(labels); free(tccs); free(owner);
        return 0;
    }

    int32_t *reg_cnt = (int32_t *)calloc((size_t)(n_reg + 1), sizeof(int32_t));
    int32_t *prim_owner = (int32_t *)calloc((size_t)n_tccs, sizeof(int32_t));
    if (!reg_cnt || !prim_owner) {
        free(reg_cnt); free(prim_owner); free(labels); free(tccs); free(owner);
        return -1;
    }

    int bisected_text = 0;
    for (int ti = 0; ti < n_tccs; ti++) {
        const kp_text_cc_t *tc = &tccs[ti];
        int touched[64];
        int n_touched = 0;
        int overflow_touched = 0;
        for (int y = tc->y0; y < tc->y1; y++) {
            const int32_t *lrow = labels + (size_t)y * (size_t)w;
            const int32_t *orow = owner + (size_t)y * (size_t)w;
            for (int x = tc->x0; x < tc->x1; x++) {
                if (lrow[x] == tc->cid) {
                    int r = orow[x];
                    if (r > 0 && r <= n_reg) {
                        if (reg_cnt[r] == 0) {
                            if (n_touched < 64) touched[n_touched++] = r;
                            else overflow_touched = 1;
                        }
                        reg_cnt[r]++;
                    }
                }
            }
        }
        int best_r = 0, best_c = 0, second_c = 0;
        if (!overflow_touched) {
            for (int u = 0; u < n_touched; u++) {
                int r = touched[u];
                int c = reg_cnt[r];
                reg_cnt[r] = 0;
                if (c > best_c || (c == best_c && (best_r == 0 || r < best_r))) { second_c = best_c; best_c = c; best_r = r; }
                else if (c > second_c) { second_c = c; }
            }
        } else {
            for (int r = 1; r <= n_reg; r++) {
                int c = reg_cnt[r];
                reg_cnt[r] = 0;
                if (c > best_c || (c == best_c && (best_r == 0 || r < best_r))) { second_c = best_c; best_c = c; best_r = r; }
                else if (c > second_c) { second_c = c; }
            }
        }
        if (best_r > 0) {
            prim_owner[ti] = (int32_t)best_r;
            int min_sec = kp_max_i(3, kp_round_half_even_d(0.22 * (double)tc->px));
            if (second_c >= min_sec) bisected_text++;
        }
    }
    free(reg_cnt);
    free(labels);
    free(owner);

    /* Detect enclosed bright speech bubbles via exterior flood-fill */
    uint8_t *barrier = (uint8_t *)malloc(n);
    uint8_t *enclosed = (uint8_t *)malloc(n);
    int32_t *b_labels = (int32_t *)kp_malloc_n(n, sizeof(int32_t));
    const int max_bb = 8192;
    int *b_boxes = (int *)kp_malloc_n((size_t)max_bb * 5u, sizeof(int));
    if (!barrier || !enclosed || !b_labels || !b_boxes) {
        free(barrier); free(enclosed); free(b_labels); free(b_boxes); free(prim_owner); free(tccs);
        return -1;
    }
    for (size_t i = 0; i < n; i++) barrier[i] = (gray[i] < 175u) ? 1u : 0u;
    if (flood_fill_exterior_u8(barrier, NULL, enclosed, w, h) != 0) {
        free(barrier); free(enclosed); free(b_labels); free(b_boxes); free(prim_owner); free(tccs);
        return -1;
    }
    for (size_t i = 0; i < n; i++) barrier[i] = (enclosed[i] > 0u && gray[i] >= 210u) ? 1u : 0u;
    free(enclosed);
    int b_total = cc_label_u8(barrier, w, h, b_labels, b_boxes, max_bb);
    free(barrier);
    if (b_total < 0) {
        free(b_labels); free(b_boxes); free(prim_owner); free(tccs);
        return -1;
    }
    int b_stored = kp_min_i(b_total, max_bb);
    double page_area = (double)n;
    int min_b_area = kp_max_i(180, kp_round_half_even_d(0.0012 * page_area));
    int max_b_area = kp_round_half_even_d(0.16 * page_area);

    kp_bid_rid_t *pairs = (kp_bid_rid_t *)malloc((size_t)n_tccs * sizeof(kp_bid_rid_t));
    if (!pairs) { free(b_labels); free(b_boxes); free(prim_owner); free(tccs); return -1; }
    int n_pairs = 0;
    uint8_t *matched_tcc = (uint8_t *)calloc((size_t)kp_max_i(1, n_tccs), 1u);
    if (!matched_tcc) { free(pairs); free(b_labels); free(b_boxes); free(prim_owner); free(tccs); return -1; }

    for (int ti = 0; ti < n_tccs; ti++) {
        int ro = prim_owner[ti];
        if (ro <= 0) continue;
        const kp_text_cc_t *tc = &tccs[ti];
        int py0 = kp_max_i(0, tc->y0 - 1), py1 = kp_min_i(h, tc->y1 + 1);
        int px0 = kp_max_i(0, tc->x0 - 1), px1 = kp_min_i(w, tc->x1 + 1);
        int best_bid = 0, best_px = -1;
        for (int y = py0; y < py1; y++) {
            const int32_t *bl = b_labels + (size_t)y * (size_t)w;
            for (int x = px0; x < px1; x++) {
                int cb = bl[x];
                if (cb <= 0 || cb > b_stored) continue;
                int bx0 = b_boxes[(cb - 1) * 5 + 0], by0 = b_boxes[(cb - 1) * 5 + 1];
                int bx1 = b_boxes[(cb - 1) * 5 + 2], by1 = b_boxes[(cb - 1) * 5 + 3];
                int bpx = b_boxes[(cb - 1) * 5 + 4];
                if (bpx >= min_b_area && bpx <= max_b_area
                    && (double)(bx1 - bx0) <= 0.70 * (double)w
                    && (double)(by1 - by0) <= 0.65 * (double)h
                    && bpx > best_px) {
                    best_bid = cb;
                    best_px = bpx;
                }
            }
        }
        if (best_bid > 0) {
            pairs[n_pairs].bid = (int32_t)best_bid;
            pairs[n_pairs].rid = (int32_t)ro;
            n_pairs++;
            matched_tcc[ti] = 1u;
        }
    }
    free(b_labels);
    free(b_boxes);

    /* Dark-canvas fallback: isolate white speech bubbles touching thin white panel frames
     * by filling bright-ringed dialogue glyphs and opening with radius 4 (severs <= 8px frames
     * while preserving >= 20px speech bubble interiors). */
    if (infer_canvas_bg_u8(gray, w, h) == 0) {
        int any_unmatched = 0;
        for (int ti = 0; ti < n_tccs; ti++) {
            if (prim_owner[ti] > 0 && !matched_tcc[ti]) { any_unmatched = 1; break; }
        }
        if (any_unmatched) {
            uint8_t *bm = (uint8_t *)malloc(n);
            uint8_t *tmp = (uint8_t *)malloc(n);
            int32_t *dlbl = (int32_t *)kp_malloc_n(n, sizeof(int32_t));
            int *dbox = (int *)kp_malloc_n((size_t)max_bb * 5u, sizeof(int));
            if (bm && tmp && dlbl && dbox) {
                for (size_t i = 0; i < n; i++) bm[i] = (gray[i] >= 210u) ? 1u : 0u;
                for (int ti = 0; ti < n_tccs; ti++) {
                    const kp_text_cc_t *tc = &tccs[ti];
                    int r_tot = 0, r_br = 0;
                    int ry0 = kp_max_i(0, tc->y0 - 2), ry1 = kp_min_i(h, tc->y1 + 2);
                    int rx0 = kp_max_i(0, tc->x0 - 2), rx1 = kp_min_i(w, tc->x1 + 2);
                    for (int y = ry0; y < ry1; y++) {
                        const uint8_t *gr = gray + (size_t)y * (size_t)w;
                        for (int x = rx0; x < rx1; x++) {
                            if (x >= tc->x0 && x < tc->x1 && y >= tc->y0 && y < tc->y1) continue;
                            r_tot++;
                            if (gr[x] >= 210u) r_br++;
                        }
                    }
                    if (r_tot > 0 && r_br * 100 >= 45 * r_tot) {
                        for (int y = tc->y0; y < tc->y1; y++) {
                            memset(bm + (size_t)y * (size_t)w + (size_t)tc->x0, 1, (size_t)(tc->x1 - tc->x0));
                        }
                    }
                }
                /* Morphological opening (radius 4): erode via dual of dilate, then dilate back */
                for (size_t i = 0; i < n; i++) tmp[i] = (uint8_t)(bm[i] ? 0u : 1u);
                if (dilate_u8_c(tmp, bm, w, h, 4) == 0) {
                    for (size_t i = 0; i < n; i++) tmp[i] = (uint8_t)(bm[i] ? 0u : 1u);
                    if (dilate_u8_c(tmp, bm, w, h, 4) == 0) {
                        int d_tot = cc_label_u8(bm, w, h, dlbl, dbox, max_bb);
                        int d_stored = (d_tot > 0) ? kp_min_i(d_tot, max_bb) : 0;
                        int bid_off = max_bb + 1;
                        for (int ti = 0; ti < n_tccs; ti++) {
                            if (matched_tcc[ti] || prim_owner[ti] <= 0) continue;
                            const kp_text_cc_t *tc = &tccs[ti];
                            int py0 = kp_max_i(0, tc->y0 - 1), py1 = kp_min_i(h, tc->y1 + 1);
                            int px0 = kp_max_i(0, tc->x0 - 1), px1 = kp_min_i(w, tc->x1 + 1);
                            int best_bid = 0, best_px = -1;
                            for (int y = py0; y < py1; y++) {
                                const int32_t *bl = dlbl + (size_t)y * (size_t)w;
                                for (int x = px0; x < px1; x++) {
                                    int cb = bl[x];
                                    if (cb <= 0 || cb > d_stored) continue;
                                    int bx0 = dbox[(cb - 1) * 5 + 0], by0 = dbox[(cb - 1) * 5 + 1];
                                    int bx1 = dbox[(cb - 1) * 5 + 2], by1 = dbox[(cb - 1) * 5 + 3];
                                    int bpx = dbox[(cb - 1) * 5 + 4];
                                    if (bpx >= min_b_area && bpx <= max_b_area
                                        && (double)(bx1 - bx0) <= 0.70 * (double)w
                                        && (double)(by1 - by0) <= 0.65 * (double)h
                                        && bpx > best_px) {
                                        best_bid = cb;
                                        best_px = bpx;
                                    }
                                }
                            }
                            if (best_bid > 0) {
                                pairs[n_pairs].bid = (int32_t)(bid_off + best_bid);
                                pairs[n_pairs].rid = (int32_t)prim_owner[ti];
                                n_pairs++;
                            }
                        }
                    }
                }
            }
            free(bm); free(tmp); free(dlbl); free(dbox);
        }
    }
    free(matched_tcc);
    free(prim_owner);
    free(tccs);

    int bisected_bubbles = 0;
    if (n_pairs > 1) {
        kp_sort_bid_rid(pairs, n_pairs);
        int p = 0;
        while (p < n_pairs) {
            int bid = pairs[p].bid;
            int q = p;
            while (q < n_pairs && pairs[q].bid == bid) q++;
            int tot_c = q - p;
            if (tot_c >= 6) {
                int top1 = 0, top2 = 0;
                int r = p;
                while (r < q) {
                    int rid = pairs[r].rid;
                    int s = r;
                    while (s < q && pairs[s].rid == rid) s++;
                    int c = s - r;
                    if (c > top1) { top2 = top1; top1 = c; }
                    else if (c > top2) { top2 = c; }
                    r = s;
                }
                if (top2 >= 3) bisected_bubbles++;
            }
            p = q;
        }
    }
    free(pairs);

    *out_bisected_text = bisected_text;
    *out_bisected_bubbles = bisected_bubbles;
    return 0;
}

/* ---- 4. Per-Box Clean Unsplit Gutters ---- */

static int kp_count_clean_gutters_1d(
    const double *u_frac, const double *fg_frac, int n, int min_thick,
    double lo_frac, double hi_frac, int require_panel_edge
) {
    int i0 = (int)((double)n * lo_frac);
    int i1 = n - (int)((double)n * (1.0 - hi_frac));
    if (i1 <= i0 + min_thick || n <= 0) return 0;
    double fg_sum = 0.0;
    for (int i = 0; i < n; i++) fg_sum += fg_frac[i];
    double fg_mean = fg_sum / (double)n;
    if (require_panel_edge && fg_mean < 0.04) return 0;

    int edge_band = kp_max_i(6, kp_round_half_even_d(0.015 * (double)n));
    int *rs_arr = (int *)malloc((size_t)n * sizeof(int));
    int *re_arr = (int *)malloc((size_t)n * sizeof(int));
    if (!rs_arr || !re_arr) { free(rs_arr); free(re_arr); return 0; }
    int n_runs = 0;

    int m = i1 - i0;
    int idx = 0;
    while (idx < m) {
        if (u_frac[i0 + idx] < 0.975) { idx++; continue; }
        int j = idx;
        while (j < m && u_frac[i0 + j] >= 0.975) j++;
        if (j - idx >= min_thick) {
            int rs = i0 + idx, re = i0 + j;
            double bf = 0.0, af = 0.0;
            for (int k = 0; k < rs; k++) if (fg_frac[k] > bf) bf = fg_frac[k];
            for (int k = re; k < n; k++) if (fg_frac[k] > af) af = fg_frac[k];
            if (bf >= 0.08 && af >= 0.08) {
                int ok = 1;
                if (require_panel_edge) {
                    double ab = 0.0, aa = 0.0;
                    int b0 = kp_max_i(0, rs - edge_band);
                    for (int k = b0; k < rs; k++) if (fg_frac[k] > ab) ab = fg_frac[k];
                    int a1 = kp_min_i(n, re + edge_band);
                    for (int k = re; k < a1; k++) if (fg_frac[k] > aa) aa = fg_frac[k];
                    if (kp_max_d(ab, aa) < 0.35) ok = 0;
                }
                if (ok) {
                    rs_arr[n_runs] = rs;
                    re_arr[n_runs] = re;
                    n_runs++;
                }
            }
        }
        idx = j;
    }

    int count = 0;
    if (!(n_runs >= 8 && fg_mean < 0.25)) {
        int min_piece = kp_max_i(48, kp_round_half_even_d(0.14 * (double)n));
        int last_e = 0;
        for (int k = 0; k < n_runs; k++) {
            if (rs_arr[k] - last_e >= min_piece && (n - re_arr[k]) >= min_piece) {
                count++;
                last_e = re_arr[k];
            }
        }
    }
    free(rs_arr);
    free(re_arr);
    return count;
}

static int kp_audit_per_box_undersplit_impl(
    const uint8_t *gray, int w, int h, const int *boxes4, int n_boxes,
    int bg_val, int page_w, int page_h, int *out_3
) {
    if (!gray || !valid_dims(w, h) || !valid_dims(page_w, page_h)
        || n_boxes < 0 || n_boxes > 4096 || (n_boxes > 0 && !boxes4) || !out_3) {
        return -1;
    }
    double page_area = (double)kp_max_i64(1LL, (int64_t)page_h * (int64_t)page_w);
    int min_th_h = kp_max_i(4, kp_round_half_even_d(0.0035 * (double)page_h));
    int min_th_w = kp_max_i(4, kp_round_half_even_d(0.004 * (double)page_w));
    int max_dim = kp_max_i(w, h);
    double *uf = (double *)malloc((size_t)max_dim * sizeof(double));
    double *ff = (double *)malloc((size_t)max_dim * sizeof(double));
    int *col_u = (int *)malloc((size_t)w * sizeof(int));
    if (!uf || !ff || !col_u) { free(uf); free(ff); free(col_u); return -1; }

    int tot_h = 0, tot_v = 0, worst = 0;
    for (int bi = 0; bi < n_boxes; bi++) {
        int x0 = kp_clamp_i(boxes4[bi * 4 + 0], 0, w);
        int y0 = kp_clamp_i(boxes4[bi * 4 + 1], 0, h);
        int x1 = kp_clamp_i(boxes4[bi * 4 + 2], x0, w);
        int y1 = kp_clamp_i(boxes4[bi * 4 + 3], y0, h);
        int bw = x1 - x0, bh = y1 - y0;
        if (bw < 120 || bh < 120) continue;
        if (((double)bw * (double)bh) / page_area < 0.14) continue;

        memset(col_u, 0, (size_t)bw * sizeof(int));
        for (int y = 0; y < bh; y++) {
            const uint8_t *row = gray + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
            int ru = 0;
            if (bg_val == 255) {
                for (int x = 0; x < bw; x++) {
                    int u = (row[x] >= 235u);
                    ru += u;
                    col_u[x] += u;
                }
            } else {
                for (int x = 0; x < bw; x++) {
                    int u = (row[x] <= 25u);
                    ru += u;
                    col_u[x] += u;
                }
            }
            uf[y] = (double)ru / (double)bw;
            ff[y] = 1.0 - uf[y];
        }
        int nh = kp_count_clean_gutters_1d(uf, ff, bh, min_th_h, 0.12, 0.88, 1);

        for (int x = 0; x < bw; x++) {
            uf[x] = (double)col_u[x] / (double)bh;
            ff[x] = 1.0 - uf[x];
        }
        int nv = kp_count_clean_gutters_1d(uf, ff, bw, min_th_w, 0.15, 0.85, 1);

        tot_h += nh;
        tot_v += nv;
        if (nh + nv > worst) worst = nh + nv;
    }

    free(uf); free(ff); free(col_u);
    out_3[0] = tot_h;
    out_3[1] = tot_v;
    out_3[2] = worst;
    return 0;
}

KP_API int kp_audit_per_box_undersplit_u8(
    const uint8_t *gray, int w, int h, const int *boxes4, int n_boxes, int bg_val, int *out_3
) {
    return kp_audit_per_box_undersplit_impl(gray, w, h, boxes4, n_boxes, bg_val, w, h, out_3);
}

/* ---- 5. Spread Seam Integrity ---- */

KP_API int kp_audit_spread_seam_u8(
    const uint8_t *gray, int w, int h, int was_split, int split_x,
    int *out_is_wide, int *out_bisected_text, double *out_seam_ink_frac, int *out_missed_gutter
) {
    if (!gray || !valid_dims(w, h) || !out_is_wide || !out_bisected_text || !out_seam_ink_frac || !out_missed_gutter) {
        return -1;
    }
    *out_is_wide = 0;
    *out_bisected_text = 0;
    *out_seam_ink_frac = 0.0;
    *out_missed_gutter = 0;
    if ((double)w <= (double)h * 1.15) return 0;

    *out_is_wide = 1;
    int bg_val = infer_canvas_bg_u8(gray, w, h);

    if (!was_split) {
        double *cu = (double *)malloc((size_t)w * sizeof(double));
        double *cf = (double *)malloc((size_t)w * sizeof(double));
        int *col_u = (int *)calloc((size_t)w, sizeof(int));
        if (!cu || !cf || !col_u) { free(cu); free(cf); free(col_u); return -1; }
        for (int y = 0; y < h; y++) {
            const uint8_t *row = gray + (size_t)y * (size_t)w;
            if (bg_val == 255) {
                for (int x = 0; x < w; x++) col_u[x] += (row[x] >= 235u);
            } else {
                for (int x = 0; x < w; x++) col_u[x] += (row[x] <= 25u);
            }
        }
        for (int x = 0; x < w; x++) {
            cu[x] = (double)col_u[x] / (double)h;
            cf[x] = 1.0 - cu[x];
        }
        int min_thick = kp_max_i(4, kp_round_half_even_d(0.004 * (double)w));
        *out_missed_gutter = (kp_count_clean_gutters_1d(cu, cf, w, min_thick, 0.44, 0.56, 0) > 0) ? 1 : 0;
        free(cu); free(cf); free(col_u);
        return 0;
    }

    int sx = (split_x < 0) ? (w / 2) : kp_clamp_i(split_x, 1, kp_max_i(1, w - 2));
    int bx0 = kp_max_i(0, sx - 2), bx1 = kp_min_i(w, sx + 2);
    int64_t fg_cnt = 0, band_tot = (int64_t)h * (int64_t)(bx1 - bx0);
    for (int y = 0; y < h; y++) {
        const uint8_t *row = gray + (size_t)y * (size_t)w;
        for (int x = bx0; x < bx1; x++) fg_cnt += kp_is_fg(row[x], bg_val, 140u, 115u);
    }
    *out_seam_ink_frac = (band_tot > 0) ? kp_round_nd((double)fg_cnt / (double)band_tot, 10000.0) : 0.0;

    int cx0 = kp_max_i(0, sx - (int)(0.06 * (double)w));
    int cx1 = kp_min_i(w, sx + (int)(0.06 * (double)w));
    int sw = cx1 - cx0;
    if (sw <= 0) return 0;

    uint8_t *strip = (uint8_t *)malloc((size_t)sw * (size_t)h);
    if (!strip) return -1;
    for (int y = 0; y < h; y++) {
        memcpy(strip + (size_t)y * (size_t)sw, gray + (size_t)y * (size_t)w + (size_t)cx0, (size_t)sw);
    }

    int32_t *labels = NULL;
    kp_text_cc_t *tccs = NULL;
    int n_tccs = 0;
    int rc = kp_find_text_like_ccs(strip, sw, h, kp_min_i(h, w), &labels, &tccs, &n_tccs);
    free(labels);
    if (rc != 0) { free(strip); return -1; }

    int local_sx = sx - cx0;
    int nbr_d = kp_max_i(40, kp_round_half_even_d(0.045 * (double)kp_min_i(h, w)));
    int crossed = 0;
    for (int i = 0; i < n_tccs; i++) {
        const kp_text_cc_t *tc = &tccs[i];
        if (!(tc->x0 < local_sx - 1 && tc->x1 > local_sx + 1)) continue;
        int py0 = kp_max_i(0, tc->y0 - 6), py1 = kp_min_i(h, tc->y1 + 6);
        int px0 = kp_max_i(0, tc->x0 - 6), px1 = kp_min_i(sw, tc->x1 + 6);
        if (kp_patch_frac_ge(strip, sw, py0, py1, px0, px1, 210u) < 0.55) continue;
        int nbrs = 0;
        for (int j = 0; j < n_tccs; j++) {
            if (j != i
                && kp_abs_i((tccs[j].x0 + tccs[j].x1) - (tc->x0 + tc->x1)) <= 2 * nbr_d
                && kp_abs_i((tccs[j].y0 + tccs[j].y1) - (tc->y0 + tc->y1)) <= 2 * nbr_d) {
                nbrs++;
            }
        }
        if (nbrs >= 2) crossed++;
    }
    free(tccs);
    free(strip);
    *out_bisected_text = crossed;
    return 0;
}

/* ---- 6. Reading-Order Monotonicity & Mirror Symmetry ---- */

KP_API int kp_audit_reading_order_u8(
    const int *boxes4, int n_boxes, int page_w, int page_h, int rtl,
    int *out_inversions, int *out_mirror_ok
) {
    if (!out_inversions || !out_mirror_ok || n_boxes < 0 || n_boxes > 4096 || (n_boxes > 0 && !boxes4)) return -1;
    *out_inversions = 0;
    *out_mirror_ok = 1;
    if (n_boxes <= 1) return 0;

    int tol = kp_max_i(6, kp_round_half_even_d(0.012 * (double)kp_max_i(0, kp_max_i(page_w, page_h))));
    int64_t tol64 = (int64_t)tol;
    int inv = 0;
    for (int i = 0; i < n_boxes; i++) {
        int64_t ax0 = (int64_t)boxes4[i * 4 + 0], ay0 = (int64_t)boxes4[i * 4 + 1];
        int64_t ax1 = (int64_t)boxes4[i * 4 + 2], ay1 = (int64_t)boxes4[i * 4 + 3];
        for (int j = i + 1; j < n_boxes; j++) {
            int64_t bx0 = (int64_t)boxes4[j * 4 + 0], by0 = (int64_t)boxes4[j * 4 + 1];
            int64_t bx1 = (int64_t)boxes4[j * 4 + 2], by1 = (int64_t)boxes4[j * 4 + 3];
            int strictly_above = (by1 <= ay0 + tol64);
            int64_t ov_x = kp_min_i64(ax1, bx1) - kp_max_i64(ax0, bx0);
            int64_t min_w = kp_min_i64(ax1 - ax0, bx1 - bx0);
            int same_col = ((double)ov_x >= 0.35 * (double)min_w);
            if (strictly_above && same_col) { inv++; continue; }
            int64_t ov_y = kp_min_i64(ay1, by1) - kp_max_i64(ay0, by0);
            int64_t min_h = kp_min_i64(ay1 - ay0, by1 - by0);
            int same_row = ((double)ov_y >= 0.55 * (double)min_h);
            if (same_row) {
                if (rtl && bx0 >= ax1 - tol64) inv++;
                else if (!rtl && ax0 >= bx1 - tol64) inv++;
            }
        }
    }

    int *mir = (int *)kp_malloc_n((size_t)n_boxes * 4u, sizeof(int));
    int *ord1 = (int *)kp_malloc_n((size_t)n_boxes, sizeof(int));
    int *ord2 = (int *)kp_malloc_n((size_t)n_boxes, sizeof(int));
    if (!mir || !ord1 || !ord2) { free(mir); free(ord1); free(ord2); return -1; }
    for (int i = 0; i < n_boxes; i++) {
        mir[i * 4 + 0] = kp_clamp_i64_to_i((int64_t)page_w - (int64_t)boxes4[i * 4 + 2], INT_MIN, INT_MAX);
        mir[i * 4 + 1] = boxes4[i * 4 + 1];
        mir[i * 4 + 2] = kp_clamp_i64_to_i((int64_t)page_w - (int64_t)boxes4[i * 4 + 0], INT_MIN, INT_MAX);
        mir[i * 4 + 3] = boxes4[i * 4 + 3];
    }
    int rc1 = order_panel_boxes_c(boxes4, n_boxes, rtl ? 1 : 0, tol, ord1);
    int rc2 = order_panel_boxes_c(mir, n_boxes, rtl ? 0 : 1, tol, ord2);
    int mir_ok = (rc1 == 0 && rc2 == 0) ? 1 : 0;
    if (mir_ok) {
        for (int i = 0; i < n_boxes; i++) {
            const int *a = boxes4 + (size_t)ord1[i] * 4u;
            const int *b = boxes4 + (size_t)ord2[i] * 4u;
            if (a[0] != b[0] || a[1] != b[1] || a[2] != b[2] || a[3] != b[3]) {
                mir_ok = 0;
                break;
            }
        }
    }
    free(mir); free(ord1); free(ord2);
    *out_inversions = inv;
    *out_mirror_ok = mir_ok;
    return 0;
}

/* ---- 7. Packing Geometry ---- */

KP_API int kp_audit_packing_geometry(
    const int *boxes4, const float *scales, const int *screen_starts, const int *screen_counts,
    int n_screens, int target_w, int target_h,
    double *out_min_scale, double *out_max_disp, double *out_min_fill
) {
    if (!out_min_scale || !out_max_disp || !out_min_fill || n_screens < 0 || n_screens > 4096) return -1;
    if (n_screens == 0) {
        *out_min_scale = 1.0; *out_max_disp = 1.0; *out_min_fill = 1.0;
        return 0;
    }
    if (!boxes4 || !scales || !screen_starts || !screen_counts) return -1;

    double min_sc = 1e9, max_disp = 1.0, min_fill = 1.0;
    double scr_area = (double)kp_max_i64(1LL, (int64_t)kp_max_i(1, target_w) * (int64_t)kp_max_i(1, target_h));

    for (int s = 0; s < n_screens; s++) {
        int st = screen_starts[s], cnt = screen_counts[s];
        if (st < 0 || cnt < 0 || (int64_t)st + (int64_t)cnt > (int64_t)INT_MAX) return -1;
        if (cnt == 0) continue;
        double lo = 1e30, hi = -1e30, used = 0.0;
        for (int m = 0; m < cnt; m++) {
            float scf = scales[st + m];
            if (!kp_is_finite_f(scf) || scf <= 0.0f) return -1;
            double sc = (double)scf;
            if (sc < lo) lo = sc;
            if (sc > hi) hi = sc;
            const int *b = boxes4 + (size_t)(st + m) * 4u;
            int64_t bw64 = kp_max_i64(0LL, (int64_t)b[2] - (int64_t)b[0]);
            int64_t bh64 = kp_max_i64(0LL, (int64_t)b[3] - (int64_t)b[1]);
            used += ((double)bw64 * sc) * ((double)bh64 * sc);
        }
        if (lo < min_sc) min_sc = lo;
        if (cnt >= 2 && lo > 1e-6) {
            double disp = hi / lo;
            if (kp_is_finite_d(disp) && disp > max_disp) max_disp = disp;
        }
        /* Avoid double-counting overlapping panels on uniform-scale composite screens (O(k^2) union sweep). */
        if (cnt >= 2 && cnt <= 6 && (hi - lo) <= 1e-4 * hi) {
            int has_ov = 0;
            for (int a = 0; a < cnt && !has_ov; a++) {
                const int *ba = boxes4 + (size_t)(st + a) * 4u;
                for (int b = a + 1; b < cnt; b++) {
                    const int *bb = boxes4 + (size_t)(st + b) * 4u;
                    if (kp_min_i(ba[2], bb[2]) > kp_max_i(ba[0], bb[0])
                        && kp_min_i(ba[3], bb[3]) > kp_max_i(ba[1], bb[1])) {
                        has_ov = 1;
                        break;
                    }
                }
            }
            if (has_ov) {
                double uni_a = 0.0;
                kp_boxes_union_area_d(boxes4 + (size_t)st * 4u, cnt, &uni_a, NULL);
                used = uni_a * hi * hi;
            }
        }
        double fl = used / scr_area;
        if (kp_is_finite_d(fl) && fl < min_fill) min_fill = fl;
    }

    *out_min_scale = kp_round_nd((min_sc < 1e8) ? min_sc : 1.0, 10000.0);
    *out_max_disp = kp_round_nd(max_disp, 1000.0);
    *out_min_fill = kp_round_nd(min_fill, 10000.0);
    return 0;
}

/* ---- 8. Rendered Screen Quality (O(W) Separable Ring Buffer, Bit-Exact!) ---- */

KP_API int kp_audit_rendered_screen_u8(
    const uint8_t *canvas_gray, const uint8_t *rendered_gray, const uint8_t *stamped_gray,
    int w, int h, int bg_val, int footer_rows, const int *insets4, kp_screen_audit_t *out_m
) {
    if (!canvas_gray || !rendered_gray || !valid_dims(w, h) || !out_m) return -1;
    memset(out_m, 0, sizeof(*out_m));

    int it = insets4 ? kp_clamp_i(insets4[0], 0, h) : 0;
    int ir = insets4 ? kp_clamp_i(insets4[1], 0, w) : 0;
    int ib = insets4 ? kp_clamp_i(insets4[2], 0, h) : 0;
    int il = insets4 ? kp_clamp_i(insets4[3], 0, w) : 0;
    int f_rows = kp_clamp_i(footer_rows, 0, h);

    size_t n = (size_t)w * (size_t)h;
    double sum = 0.0, sum2 = 0.0;
    int64_t rend_fg_cnt = 0;
    for (size_t i = 0; i < n; i++) {
        double v = (double)canvas_gray[i];
        sum += v;
        sum2 += v * v;
        rend_fg_cnt += (bg_val == 255) ? (rendered_gray[i] < 128u) : (rendered_gray[i] >= 128u);
    }
    double mean = sum / (double)n;
    double var = (sum2 / (double)n) - mean * mean;
    double canvas_std = (var > 0.0) ? kp_sqrt_d(var) : 0.0;
    double rend_fg_frac = (double)rend_fg_cnt / (double)n;

    /* Exact edge-padded 11x11 box mean via O(W) 11-row sliding ring buffer (radius=5) */
    uint16_t *hsum_ring = (uint16_t *)malloc(11u * (size_t)w * sizeof(uint16_t));
    int32_t *col_sum = (int32_t *)calloc((size_t)w, sizeof(int32_t));
    if (!hsum_ring || !col_sum) { free(hsum_ring); free(col_sum); return -1; }

    /* Helper lambda-equivalent: compute horizontal 11-tap edge-padded sum for row ry */
    for (int ky = -5; ky <= 5; ky++) {
        int ry = kp_clamp_i(ky, 0, h - 1);
        const uint8_t *row = canvas_gray + (size_t)ry * (size_t)w;
        uint16_t *hs = hsum_ring + (size_t)(ky + 5) * (size_t)w;
        int acc = (int)row[0] * 6;
        for (int kx = 1; kx <= 5; kx++) acc += (int)row[kp_min_i(kx, w - 1)];
        hs[0] = (uint16_t)acc;
        col_sum[0] += acc;
        for (int x = 1; x < w; x++) {
            acc += (int)row[kp_min_i(x + 5, w - 1)] - (int)row[kp_max_i(x - 6, 0)];
            hs[x] = (uint16_t)acc;
            col_sum[x] += acc;
        }
    }

    int vis_w = kp_clamp_i64_to_i((int64_t)w - (int64_t)il - (int64_t)ir, 1, w);
    int y_bot = kp_clamp_i64_to_i(kp_max_i64((int64_t)it + 1LL, (int64_t)h - (int64_t)ib), 1, h);
    int body_h = kp_clamp_i64_to_i((int64_t)y_bot - (int64_t)it - (int64_t)f_rows, 1, h);
    int body_y1 = kp_clamp_i64_to_i((int64_t)it + (int64_t)body_h, it, h);
    int body_x1 = kp_clamp_i64_to_i((int64_t)w - (int64_t)ir, il, w);
    int f_y0 = kp_clamp_i64_to_i(kp_max_i64((int64_t)it, (int64_t)y_bot - (int64_t)f_rows), 0, h);

    int32_t *body_col_cnt = (int32_t *)calloc((size_t)vis_w, sizeof(int32_t));
    int32_t *body_row_cnt = (int32_t *)calloc((size_t)body_h, sizeof(int32_t));
    if (!body_col_cnt || !body_row_cnt) {
        free(hsum_ring); free(col_sum); free(body_col_cnt); free(body_row_cnt);
        return -1;
    }

    int n_seeds = 0, survived = 0;
    int footer_coll = 0, footer_tcoll = 0;
    int f_changed_any = 0, f_has_dark = 0, f_has_bright = 0;
    int body_any_fg = 0, raw_min_x = vis_w, raw_max_x = -1, raw_min_y = body_h, raw_max_y = -1;

    for (int y = 0; y < h; y++) {
        if (y > 0) {
            /* Slide 11-row vertical window: drop y-6, add y+5 */
            int drop_slot = (y - 1) % 11;
            const uint16_t *old_hs = hsum_ring + (size_t)drop_slot * (size_t)w;
            int ry_new = kp_min_i(y + 5, h - 1);
            const uint8_t *row_n = canvas_gray + (size_t)ry_new * (size_t)w;
            uint16_t *new_hs = hsum_ring + (size_t)drop_slot * (size_t)w;
            int acc = (int)row_n[0] * 6;
            for (int kx = 1; kx <= 5; kx++) acc += (int)row_n[kp_min_i(kx, w - 1)];
            col_sum[0] += acc - (int)old_hs[0];
            new_hs[0] = (uint16_t)acc;
            for (int x = 1; x < w; x++) {
                acc += (int)row_n[kp_min_i(x + 5, w - 1)] - (int)row_n[kp_max_i(x - 6, 0)];
                col_sum[x] += acc - (int)old_hs[x];
                new_hs[x] = (uint16_t)acc;
            }
        }

        const uint8_t *crow = canvas_gray + (size_t)y * (size_t)w;
        const uint8_t *rrow = rendered_gray + (size_t)y * (size_t)w;
        const uint8_t *srow = stamped_gray ? (stamped_gray + (size_t)y * (size_t)w) : NULL;
        int in_body_y = (y >= it && y < body_y1);
        int in_footer_y = (srow != NULL && y >= f_y0 && y < y_bot && y < h);

        for (int x = 0; x < w; x++) {
            int is_seed = (crow[x] < 105u && col_sum[x] >= 22385); /* 185 * 121 = 22385 */
            if (is_seed) {
                n_seeds++;
                int ym1 = kp_max_i(0, y - 1), yp1 = kp_min_i(h - 1, y + 1);
                int xm1 = kp_max_i(0, x - 1), xp1 = kp_min_i(w - 1, x + 1);
                int dark3 = (rendered_gray[(size_t)ym1 * (size_t)w + (size_t)xm1] < 128u)
                         || (rendered_gray[(size_t)ym1 * (size_t)w + (size_t)x]   < 128u)
                         || (rendered_gray[(size_t)ym1 * (size_t)w + (size_t)xp1] < 128u)
                         || (rendered_gray[(size_t)y   * (size_t)w + (size_t)xm1] < 128u)
                         || (rrow[x] < 128u)
                         || (rendered_gray[(size_t)y   * (size_t)w + (size_t)xp1] < 128u)
                         || (rendered_gray[(size_t)yp1 * (size_t)w + (size_t)xm1] < 128u)
                         || (rendered_gray[(size_t)yp1 * (size_t)w + (size_t)x]   < 128u)
                         || (rendered_gray[(size_t)yp1 * (size_t)w + (size_t)xp1] < 128u);
                if (dark3) survived++;
            }

            uint8_t rfg = (bg_val == 255) ? (uint8_t)(rrow[x] < 128u) : (uint8_t)(rrow[x] >= 128u);
            if (in_body_y && x >= il && x < body_x1 && rfg) {
                int bx = x - il, by = y - it;
                body_col_cnt[bx]++;
                body_row_cnt[by]++;
                body_any_fg = 1;
                if (bx < raw_min_x) raw_min_x = bx;
                if (bx > raw_max_x) raw_max_x = bx;
                if (by < raw_min_y) raw_min_y = by;
                if (by > raw_max_y) raw_max_y = by;
            }
            if (in_footer_y) {
                if (rrow[x] != srow[x]) {
                    f_changed_any = 1;
                    if (rfg) footer_coll++;
                    if (is_seed) footer_tcoll++;
                }
                if (srow[x] < 64u) f_has_dark = 1;
                if (srow[x] > 192u) f_has_bright = 1;
            }
        }
    }

    double off_x = 0.0, off_y = 0.0;
    if (body_any_fg) {
        int c_thr = kp_max_i(2, kp_round_half_even_d(0.005 * (double)body_h));
        int r_thr = kp_max_i(2, kp_round_half_even_d(0.005 * (double)vis_w));
        /* Honor ONLY contiguous bridged runs (gap <= 2px) spanning >= 50% of panel extent so
         * 1-3px open-bleed panel borders count while isolated 1x1 margin specks NEVER blind centering! */
        int border_w_req = vis_w / 2;
        int border_h_req = body_h / 2;
        int x_lo = -1, x_hi = -1, y_lo = -1, y_hi = -1;
        for (int x = 0; x < vis_w; x++) {
            if (body_col_cnt[x] >= c_thr) { if (x_lo < 0) x_lo = x; x_hi = x; }
        }
        for (int y = 0; y < body_h; y++) {
            if (body_row_cnt[y] >= r_thr) { if (y_lo < 0) y_lo = y; y_hi = y; }
            if (body_row_cnt[y] >= border_w_req) {
                const uint8_t *rrow = rendered_gray + (size_t)(it + y) * (size_t)w + (size_t)il;
                int run_s = -1, run_e = -1, run_fg = 0, gap = 0;
                for (int x = 0; x < vis_w; x++) {
                    uint8_t rfg = (bg_val == 255) ? (uint8_t)(rrow[x] < 128u) : (uint8_t)(rrow[x] >= 128u);
                    if (rfg) {
                        if (run_s < 0) { run_s = x; run_fg = 0; }
                        run_e = x;
                        run_fg++;
                        gap = 0;
                    } else if (run_s >= 0) {
                        gap++;
                        if (gap > 2) {
                            if (run_e - run_s + 1 >= border_w_req && run_fg * 100 >= 65 * (run_e - run_s + 1)) {
                                if (x_lo < 0 || run_s < x_lo) x_lo = run_s;
                                if (run_e > x_hi) x_hi = run_e;
                            }
                            run_s = -1; run_e = -1; run_fg = 0; gap = 0;
                        }
                    }
                }
                if (run_s >= 0 && run_e - run_s + 1 >= border_w_req && run_fg * 100 >= 65 * (run_e - run_s + 1)) {
                    if (x_lo < 0 || run_s < x_lo) x_lo = run_s;
                    if (run_e > x_hi) x_hi = run_e;
                }
            }
        }
        for (int x = 0; x < vis_w; x++) {
            if (body_col_cnt[x] >= border_h_req) {
                int run_s = -1, run_e = -1, run_fg = 0, gap = 0;
                for (int y = 0; y < body_h; y++) {
                    uint8_t v = rendered_gray[(size_t)(it + y) * (size_t)w + (size_t)(il + x)];
                    uint8_t rfg = (bg_val == 255) ? (uint8_t)(v < 128u) : (uint8_t)(v >= 128u);
                    if (rfg) {
                        if (run_s < 0) { run_s = y; run_fg = 0; }
                        run_e = y;
                        run_fg++;
                        gap = 0;
                    } else if (run_s >= 0) {
                        gap++;
                        if (gap > 2) {
                            if (run_e - run_s + 1 >= border_h_req && run_fg * 100 >= 65 * (run_e - run_s + 1)) {
                                if (y_lo < 0 || run_s < y_lo) y_lo = run_s;
                                if (run_e > y_hi) y_hi = run_e;
                            }
                            run_s = -1; run_e = -1; run_fg = 0; gap = 0;
                        }
                    }
                }
                if (run_s >= 0 && run_e - run_s + 1 >= border_h_req && run_fg * 100 >= 65 * (run_e - run_s + 1)) {
                    if (y_lo < 0 || run_s < y_lo) y_lo = run_s;
                    if (run_e > y_hi) y_hi = run_e;
                }
            }
        }
        if (x_lo < 0) { x_lo = raw_min_x; x_hi = raw_max_x; }
        if (y_lo < 0) { y_lo = raw_min_y; y_hi = raw_max_y; }
        off_x = (double)kp_abs_i(x_lo - (vis_w - 1 - x_hi)) / (double)vis_w;
        off_y = (double)kp_abs_i(y_lo - (body_h - 1 - y_hi)) / (double)body_h;
    }

    free(hsum_ring);
    free(col_sum);
    free(body_col_cnt);
    free(body_row_cnt);

    double surv = (n_seeds >= 20) ? ((double)survived / (double)n_seeds) : 1.0;
    out_m->stroke_survival_frac = kp_round_nd(surv, 10000.0);
    out_m->stroke_seed_px = (int32_t)n_seeds;
    out_m->rendered_fg_frac = kp_round_nd(rend_fg_frac, 10000.0);
    out_m->is_washed_out = (canvas_std >= 22.0 && rend_fg_frac < 0.008) ? 1 : 0;
    out_m->is_crushed = (canvas_std >= 22.0 && rend_fg_frac > 0.96) ? 1 : 0;
    out_m->is_near_empty = (rend_fg_frac < 0.004) ? 1 : 0;
    out_m->center_offset_x_frac = kp_round_nd(off_x, 10000.0);
    out_m->center_offset_y_frac = kp_round_nd(off_y, 10000.0);
    out_m->footer_collision_px = (int32_t)footer_coll;
    out_m->footer_text_collision_px = (int32_t)footer_tcoll;
    out_m->footer_legible = (!f_changed_any || (f_has_dark && f_has_bright)) ? 1 : 0;
    return 0;
}

/* ---- 9. Folio Precision & Recall Audit ---- */

KP_API int kp_audit_folio_u8(
    const uint8_t *raw_gray, const uint8_t *pruned_gray, int rw, int rh,
    const uint8_t *trimmed_gray, int tw, int th,
    int *out_pruned_px, int *out_fp_risk, int *out_surviving
) {
    if (!raw_gray || !pruned_gray || !trimmed_gray || !valid_dims(rw, rh) || !valid_dims(tw, th)
        || !out_pruned_px || !out_fp_risk || !out_surviving) {
        return -1;
    }

    int pruned_px = 0;
    int py0 = rh, py1 = -1, px0 = rw, px1 = -1;
    for (int y = 0; y < rh; y++) {
        const uint8_t *r0 = raw_gray + (size_t)y * (size_t)rw;
        const uint8_t *r1 = pruned_gray + (size_t)y * (size_t)rw;
        for (int x = 0; x < rw; x++) {
            if (r0[x] != r1[x]) {
                pruned_px++;
                if (y < py0) py0 = y;
                if (y + 1 > py1) py1 = y + 1;
                if (x < px0) px0 = x;
                if (x + 1 > px1) px1 = x + 1;
            }
        }
    }
    int fp_risk = 0;
    if (pruned_px > 0) {
        int in_top = (py1 <= (int)((double)rh * 0.12));
        int in_bot = (py0 >= (int)((double)rh * 0.86));
        int bw = px1 - px0, bh = py1 - py0;
        if (!(in_top || in_bot) || bw > (int)((double)rw * 0.14) || bh > (int)((double)rh * 0.06)) {
            fp_risk = 1;
        }
    }

    int surviving = 0;
    if (th >= 400 && tw >= 300) {
        int bot_start = (int)(((int64_t)th * 92LL) / 100LL);
        int bh_bot = th - bot_start;
        if (bh_bot <= 0) {
            if (out_pruned_px) *out_pruned_px = pruned_px;
            if (out_fp_risk) *out_fp_risk = fp_risk;
            if (out_surviving) *out_surviving = 0;
            return 0;
        }
        int *rcnt = (int *)calloc((size_t)bh_bot, sizeof(int));
        if (!rcnt) return -1;
        for (int y = 0; y < bh_bot; y++) {
            const uint8_t *row = trimmed_gray + (size_t)(bot_start + y) * (size_t)tw;
            int c = 0;
            for (int x = 0; x < tw; x++) c += (row[x] < 170u);
            rcnt[y] = c;
        }
        for (int r = bh_bot - 1; r >= 0; r--) {
            if (rcnt[r] > 1) continue;
            int sy0 = bot_start + r + 1;
            int min_x = tw, max_x = -1, min_y = th, max_y = -1, px2 = 0;
            for (int y = sy0; y < th; y++) {
                const uint8_t *row = trimmed_gray + (size_t)y * (size_t)tw;
                for (int x = 0; x < tw; x++) {
                    if (row[x] < 170u) {
                        px2++;
                        if (x < min_x) min_x = x;
                        if (x > max_x) max_x = x;
                        if (y < min_y) min_y = y;
                        if (y > max_y) max_y = y;
                    }
                }
            }
            if (px2 == 0) continue;
            int bw2 = max_x - min_x + 1;
            int bh2 = max_y - min_y + 1;
            if (px2 >= 15 && px2 <= 900 && bw2 >= 4 && bw2 <= (int)((double)tw * 0.065)
                && bh2 >= 6 && bh2 <= (int)((double)th * 0.032)) {
                int moat = 0, k = r;
                while (k >= 0 && rcnt[k] <= 1) { moat++; k--; }
                if (moat >= 3) {
                    double fill2 = (double)px2 / (double)kp_max_i(1, bw2 * bh2);
                    int mx0 = min_x, mx1 = max_x + 1;
                    int above_y1 = bot_start + r - moat + 1;
                    int above_y0 = kp_max_i(0, above_y1 - kp_max_i(12, bh2 + 4));
                    int collinear_dash = 0;
                    if (bw2 <= 6 && fill2 >= 0.68 && above_y1 > above_y0) {
                        int px_lo = kp_max_i(0, mx0 - 2), px_hi = kp_min_i(tw, mx1 + 2);
                        int pad_cols = px_hi - px_lo;
                        uint8_t col_hit[16];
                        memset(col_hit, 0, sizeof(col_hit));
                        int ab_any = 0;
                        double max_row_mean = 0.0;
                        for (int y = above_y0; y < above_y1; y++) {
                            const uint8_t *row = trimmed_gray + (size_t)y * (size_t)tw;
                            int r_hit = 0;
                            for (int x = mx0; x < mx1; x++) {
                                if (row[x] < 170u) { r_hit++; ab_any = 1; }
                            }
                            double rm = (double)r_hit / (double)kp_max_i(1, mx1 - mx0);
                            if (rm > max_row_mean) max_row_mean = rm;
                            for (int x = px_lo; x < px_hi; x++) {
                                if (row[x] < 170u && (x - px_lo) < 16) col_hit[x - px_lo] = 1u;
                            }
                        }
                        int n_pad_cols = 0;
                        for (int c = 0; c < kp_min_i(16, pad_cols); c++) n_pad_cols += col_hit[c];
                        if (ab_any && n_pad_cols <= bw2 + 2 && max_row_mean >= 0.70) {
                            collinear_dash = 1;
                        }
                    }
                    if (fill2 >= 0.20 && !collinear_dash) surviving = 1;
                }
            }
            break;
        }
        free(rcnt);
    }

    *out_pruned_px = pruned_px;
    *out_fp_risk = fp_risk;
    *out_surviving = surviving;
    return 0;
}

/* ---- 10. Per-Box Empty Margin ---- */

static int kp_audit_box_empty_margin_impl(
    const uint8_t *gray, int w, int h, const int *boxes4, int n_boxes, int bg_val,
    int allow_full_single, double *out_worst_frac, int *out_flagged_boxes
) {
    if (!gray || !valid_dims(w, h) || n_boxes < 0 || n_boxes > 4096 || (n_boxes > 0 && !boxes4)
        || !out_worst_frac || !out_flagged_boxes) {
        return -1;
    }
    int is_full_single = (allow_full_single && n_boxes == 1
                          && boxes4[0] == 0 && boxes4[1] == 0 && boxes4[2] == w && boxes4[3] == h);
    double worst_frac = 0.0;
    int flagged = 0;
    int *col_c = (int *)malloc((size_t)w * sizeof(int));
    int *row_c = (int *)malloc((size_t)h * sizeof(int));
    uint8_t *col_b = (uint8_t *)malloc((size_t)w);
    uint8_t *row_b = (uint8_t *)malloc((size_t)h);
    if (!col_c || !row_c || !col_b || !row_b) { free(col_c); free(row_c); free(col_b); free(row_b); return -1; }

    for (int bi = 0; bi < n_boxes; bi++) {
        int x0 = kp_clamp_i(boxes4[bi * 4 + 0], 0, w);
        int y0 = kp_clamp_i(boxes4[bi * 4 + 1], 0, h);
        int x1 = kp_clamp_i(boxes4[bi * 4 + 2], x0, w);
        int y1 = kp_clamp_i(boxes4[bi * 4 + 3], y0, h);
        int bw = x1 - x0, bh = y1 - y0;
        if (bw < 64 || bh < 64) continue;

        memset(col_c, 0, (size_t)bw * sizeof(int));
        memset(col_b, 0, (size_t)bw);
        memset(row_b, 0, (size_t)bh);
        int slv = kp_max_i(4, kp_min_i(6, kp_round_half_even_d(0.004 * (double)kp_min_i(bw, bh))));
        int slv_det = slv + 2;
        int paper_med = (bg_val == 255) ? 255 : 0;
        if (is_full_single) {
            /* Sample the peeled INSET ring strictly inside slv_det (never the outer rim itself!)
             * and clamp to canvas polarity so L+R or 3/4-sided rims can NEVER self-blind 4B! */
            int32_t ih[256];
            memset(ih, 0, sizeof(ih));
            int64_t itot = 0;
            int off = slv_det;
            int thick = 4;
            if (w > 2 * (off + thick) && h > 2 * (off + thick)) {
                for (int y = off; y < off + thick; y++) {
                    const uint8_t *rt = gray + (size_t)y * (size_t)w;
                    const uint8_t *rb = gray + (size_t)(h - 1 - y) * (size_t)w;
                    for (int x = off; x < w - off; x++) { ih[rt[x]]++; ih[rb[x]]++; itot += 2; }
                }
                for (int y = off + thick; y < h - off - thick; y++) {
                    const uint8_t *rm = gray + (size_t)y * (size_t)w;
                    for (int x = off; x < off + thick; x++) {
                        ih[rm[x]]++; ih[rm[w - 1 - x]]++; itot += 2;
                    }
                }
            }
            int inset_med = (bg_val == 255) ? 255 : 0;
            if (itot > 0) {
                int64_t half = itot / 2, acc = 0;
                for (int v = 0; v < 256; v++) {
                    acc += ih[v];
                    if (acc > half) { inset_med = v; break; }
                }
            }
            paper_med = (bg_val == 255) ? kp_max_i(inset_med, 180) : kp_min_i(inset_med, 75);
        }
        int l_crisp = 0, r_crisp = 0, t_crisp = 0, b_crisp = 0;
        for (int y = 0; y < bh; y++) {
            const uint8_t *row = gray + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
            int rc = 0;
            if (bg_val == 255) {
                for (int x = 0; x < bw; x++) {
                    int f = (row[x] < 200u);
                    rc += f;
                    col_c[x] += f;
                    if (is_full_single && row[x] < 190u && (paper_med - (int)row[x]) >= 38) {
                        if (x < slv_det) l_crisp++;
                        if (x >= bw - slv_det) r_crisp++;
                        if (y < slv_det) t_crisp++;
                        if (y >= bh - slv_det) b_crisp++;
                    }
                }
            } else {
                for (int x = 0; x < bw; x++) {
                    int f = (row[x] > 55u);
                    rc += f;
                    col_c[x] += f;
                    if (is_full_single && row[x] > 65u && ((int)row[x] - paper_med) >= 38) {
                        if (x < slv_det) l_crisp++;
                        if (x >= bw - slv_det) r_crisp++;
                        if (y < slv_det) t_crisp++;
                        if (y >= bh - slv_det) b_crisp++;
                    }
                }
            }
            row_c[y] = rc;
        }
        /* Pixels along long contiguous dense panel borders (gap <= 1px, fill >= 65%, span >= 50% of box dim)
         * count as active panel geometry without letting stray specks or dotted lines blind empty-margin! */
        int border_w_req = bw / 2;
        int border_h_req = bh / 2;
        for (int y = 0; y < bh; y++) {
            if (row_c[y] >= border_w_req) {
                const uint8_t *row = gray + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
                int run_s = -1, run_e = -1, run_fg = 0, gap = 0;
                for (int x = 0; x < bw; x++) {
                    int f = (bg_val == 255) ? (row[x] < 200u) : (row[x] > 55u);
                    if (f) {
                        if (run_s < 0) { run_s = x; run_fg = 0; }
                        run_e = x;
                        run_fg++;
                        gap = 0;
                    } else if (run_s >= 0) {
                        gap++;
                        if (gap > 1) {
                            if (run_e - run_s + 1 >= border_w_req && run_fg * 100 >= 65 * (run_e - run_s + 1)) {
                                for (int k = run_s; k <= run_e; k++) col_b[k] = 1u;
                            }
                            run_s = -1; run_e = -1; run_fg = 0; gap = 0;
                        }
                    }
                }
                if (run_s >= 0 && run_e - run_s + 1 >= border_w_req && run_fg * 100 >= 65 * (run_e - run_s + 1)) {
                    for (int k = run_s; k <= run_e; k++) col_b[k] = 1u;
                }
            }
        }
        for (int x = 0; x < bw; x++) {
            if (col_c[x] >= border_h_req) {
                int run_s = -1, run_e = -1, run_fg = 0, gap = 0;
                for (int y = 0; y < bh; y++) {
                    uint8_t v = gray[(size_t)(y0 + y) * (size_t)w + (size_t)(x0 + x)];
                    int f = (bg_val == 255) ? (v < 200u) : (v > 55u);
                    if (f) {
                        if (run_s < 0) { run_s = y; run_fg = 0; }
                        run_e = y;
                        run_fg++;
                        gap = 0;
                    } else if (run_s >= 0) {
                        gap++;
                        if (gap > 1) {
                            if (run_e - run_s + 1 >= border_h_req && run_fg * 100 >= 65 * (run_e - run_s + 1)) {
                                for (int k = run_s; k <= run_e; k++) row_b[k] = 1u;
                            }
                            run_s = -1; run_e = -1; run_fg = 0; gap = 0;
                        }
                    }
                }
                if (run_s >= 0 && run_e - run_s + 1 >= border_h_req && run_fg * 100 >= 65 * (run_e - run_s + 1)) {
                    for (int k = run_s; k <= run_e; k++) row_b[k] = 1u;
                }
            }
        }

        double box_worst = 0.0;

        if (bw > slv_det * 4) {
            int l_has = is_full_single ? (l_crisp >= 24 || l_crisp * 1000 >= 6 * slv_det * bh) : 1;
            int r_has = is_full_single ? (r_crisp >= 24 || r_crisp * 1000 >= 6 * slv_det * bh) : 1;
            if (!(is_full_single && !l_has)) {
                for (int c = slv; c < bw; c++) {
                    if (col_b[c] || (double)col_c[c] / (double)bh >= 0.005) {
                        double gf = (double)(c - slv) / (double)bw;
                        if (gf > box_worst) box_worst = gf;
                        break;
                    }
                }
            }
            if (!(is_full_single && !r_has)) {
                for (int c = bw - slv - 1; c >= 0; c--) {
                    if (col_b[c] || (double)col_c[c] / (double)bh >= 0.005) {
                        double gf = (double)((bw - slv - 1) - c) / (double)bw;
                        if (gf > box_worst) box_worst = gf;
                        break;
                    }
                }
            }
        }
        if (bh > slv_det * 4) {
            int t_has = is_full_single ? (t_crisp >= 24 || t_crisp * 1000 >= 6 * slv_det * bw) : 1;
            int b_has = is_full_single ? (b_crisp >= 24 || b_crisp * 1000 >= 6 * slv_det * bw) : 1;
            if (!(is_full_single && !t_has)) {
                for (int r = slv; r < bh; r++) {
                    if (row_b[r] || (double)row_c[r] / (double)bw >= 0.005) {
                        double gf = (double)(r - slv) / (double)bh;
                        if (gf > box_worst) box_worst = gf;
                        break;
                    }
                }
            }
            if (!(is_full_single && !b_has)) {
                for (int r = bh - slv - 1; r >= 0; r--) {
                    if (row_b[r] || (double)row_c[r] / (double)bw >= 0.005) {
                        double gf = (double)((bh - slv - 1) - r) / (double)bh;
                        if (gf > box_worst) box_worst = gf;
                        break;
                    }
                }
            }
        }

        if (box_worst >= 0.04) flagged++;
        if (box_worst > worst_frac) worst_frac = box_worst;
    }

    free(col_c);
    free(row_c);
    free(col_b);
    free(row_b);
    *out_worst_frac = kp_round_nd(worst_frac, 10000.0);
    *out_flagged_boxes = flagged;
    return 0;
}

KP_API int kp_audit_box_empty_margin_u8(
    const uint8_t *gray, int w, int h, const int *boxes4, int n_boxes, int bg_val,
    double *out_worst_frac, int *out_flagged_boxes
) {
    return kp_audit_box_empty_margin_impl(gray, w, h, boxes4, n_boxes, bg_val, 1, out_worst_frac, out_flagged_boxes);
}

/* ---- Page Defect Scoring & Issue Bitmask ---- */

KP_API double kp_audit_score_page(
    const kp_page_audit_t *m,
    int cramped_splittable,
    double eval_center_offset_x,
    uint32_t *out_flags
) {
    if (!m) {
        if (out_flags) *out_flags = 0u;
        return 0.0;
    }
    uint32_t f = 0u;
    double sc = 0.0;

    if (m->order_inversions > 0) {
        f |= KP_ISSUE_ORDER_INVERSIONS;
        sc += 50.0 * (double)m->order_inversions;
    }
    if (!m->mirror_symmetric) {
        f |= KP_ISSUE_MIRROR_ASYMMETRY;
        sc += 20.0;
    }
    if (m->detached_max_cc_px >= 40 || m->detached_px >= 120) {
        f |= KP_ISSUE_DETACHED_DROPPED_INK;
        sc += kp_min_d(40.0, (double)m->detached_px / 15.0);
    }
    if (m->duplicate_ink_px >= 120 && m->duplicate_ink_frac >= 0.008) {
        f |= KP_ISSUE_DUPLICATE_OVERLAP_INK;
        sc += kp_min_d(35.0, m->duplicate_ink_frac * 500.0);
    }
    if (m->bisected_bubbles > 0) {
        f |= KP_ISSUE_BISECTED_BUBBLES;
        sc += 35.0 * (double)m->bisected_bubbles;
    }
    if (m->bisected_text_ccs >= 1) {
        f |= KP_ISSUE_BISECTED_TEXT_CCS;
        sc += kp_min_d(30.0, 6.0 * (double)m->bisected_text_ccs);
    }
    if (m->trim_ink_lost_px >= 60) {
        f |= KP_ISSUE_TRIM_INK_LOST;
        sc += kp_min_d(35.0, (double)m->trim_ink_lost_px / 10.0);
    }
    if (m->max_box_empty_margin_frac >= 0.055) {
        f |= KP_ISSUE_BOX_EMPTY_MARGIN;
        sc += kp_min_d(30.0, m->max_box_empty_margin_frac * 150.0);
    }
    if (eval_center_offset_x >= 0.08) {
        f |= KP_ISSUE_RENDERED_OFFCENTER_X;
        sc += kp_min_d(25.0, eval_center_offset_x * 120.0);
    }
    if (m->spread_seam_bisected_text >= 3) {
        f |= KP_ISSUE_SPREAD_SEAM_TEXT;
        sc += kp_min_d(30.0, 5.0 * (double)m->spread_seam_bisected_text);
    }
    if (m->spread_missed_gutter) {
        f |= KP_ISSUE_SPREAD_MISSED_GUTTER;
        sc += 15.0;
    }
    if (m->worst_box_unsplit_gutters >= 2 && m->min_effective_scale < 0.62 && cramped_splittable) {
        f |= KP_ISSUE_CRAMPED_UNDERSPLIT;
        sc += 12.0 + 4.0 * (double)m->worst_box_unsplit_gutters;
    }
    if (m->max_scale_disparity >= 1.85) {
        f |= KP_ISSUE_SCALE_DISPARITY;
        sc += kp_min_d(15.0, (m->max_scale_disparity - 1.5) * 10.0);
    }
    if (m->folio_fp_risk) {
        f |= KP_ISSUE_FOLIO_FP_RISK;
        sc += 30.0;
    }
    if (m->surviving_folio_suspect) {
        f |= KP_ISSUE_SURVIVING_FOLIO;
        sc += 8.0;
    }
    if (m->min_stroke_survival < 0.80) {
        f |= KP_ISSUE_LOW_STROKE_SURVIVAL;
        sc += kp_min_d(40.0, (0.85 - m->min_stroke_survival) * 120.0);
    }
    if (m->any_washed_out) {
        f |= KP_ISSUE_WASHED_OUT_SCREEN;
        sc += 35.0;
    }
    if (m->any_crushed) {
        f |= KP_ISSUE_CRUSHED_SCREEN;
        sc += 35.0;
    }
    if (m->any_near_empty) {
        f |= KP_ISSUE_NEAR_EMPTY_SCREEN;
        sc += 15.0;
    }
    if (!m->all_footers_legible) {
        f |= KP_ISSUE_ILLEGIBLE_FOOTER;
        sc += 20.0;
    }
    if (m->max_footer_text_collision_px >= 18) {
        f |= KP_ISSUE_FOOTER_TEXT_COLLISION;
        sc += kp_min_d(20.0, (double)m->max_footer_text_collision_px / 6.0);
    }

    if (out_flags) *out_flags = f;
    return kp_round_nd(sc, 100.0);
}

/* ---- End-to-End Native C11 Page Audit ---- */

static uint8_t *kp_audit_crop_u8(const uint8_t *src, int sw, int x0, int y0, int x1, int y1) {
    int cw = x1 - x0, ch = y1 - y0;
    uint8_t *dst = (uint8_t *)malloc((size_t)cw * (size_t)ch);
    if (!dst) return NULL;
    for (int y = 0; y < ch; y++) {
        memcpy(dst + (size_t)y * (size_t)cw, src + (size_t)(y0 + y) * (size_t)sw + (size_t)x0, (size_t)cw);
    }
    return dst;
}

KP_API int kp_audit_page_with_detector_u8(
    const uint8_t *raw_gray,
    int w,
    int h,
    const kp_config_t *cfg,
    int simulate_footer,
    int is_cover,
    kp_region_detector_fn detector_fn,
    void *detector_ctx,
    kp_page_audit_t *out_reports,
    int max_reports
) {
    if (!raw_gray || !cfg || !out_reports || max_reports <= 0 || !valid_dims(w, h) || !valid_dims(cfg->width, cfg->height)) {
        return -1;
    }

    int is_wide_input = ((double)w > (double)h * 1.15) ? 1 : 0;
    int spread_boxes[12];
    int n_halves = 1;
    if (cfg->spread_mode == 1 || !(cfg->split_spreads && is_wide_input)) {
        spread_boxes[0] = 0; spread_boxes[1] = 0; spread_boxes[2] = w; spread_boxes[3] = h;
    } else {
        n_halves = split_spread_boxes_u8(raw_gray, w, h, cfg->rtl, (cfg->spread_mode == 2) ? 1 : 0, spread_boxes);
        if (n_halves <= 0) {
            spread_boxes[0] = 0; spread_boxes[1] = 0; spread_boxes[2] = w; spread_boxes[3] = h;
            n_halves = 1;
        }
    }
    int was_split = (n_halves >= 2) ? 1 : 0;
    int is_wide_unsplit = (is_wide_input && n_halves == 1) ? 1 : 0;
    int sp_wide = 0, sp_btext = 0, sp_missed = 0;
    double sp_ink = 0.0;
    if (was_split && n_halves >= 2) {
        /* Audit ALL (n_halves - 1) seams (supports both 2-page spreads and 3-page gatefolds!)
         * using exact seam midpoints invariant to overlap `ov`. */
        int ord_x[3][2];
        int nh_c = kp_min_i(n_halves, 3);
        for (int i = 0; i < nh_c; i++) {
            ord_x[i][0] = spread_boxes[i * 4 + 0];
            ord_x[i][1] = spread_boxes[i * 4 + 2];
        }
        for (int i = 1; i < nh_c; i++) {
            int k0 = ord_x[i][0], k1 = ord_x[i][1], j = i - 1;
            while (j >= 0 && ord_x[j][0] > k0) {
                ord_x[j + 1][0] = ord_x[j][0]; ord_x[j + 1][1] = ord_x[j][1]; j--;
            }
            ord_x[j + 1][0] = k0; ord_x[j + 1][1] = k1;
        }
        for (int i = 0; i + 1 < nh_c; i++) {
            int sx = (ord_x[i][1] + ord_x[i + 1][0]) / 2;
            int w1 = 0, b1 = 0, m1 = 0;
            double ink1 = 0.0;
            if (kp_audit_spread_seam_u8(raw_gray, w, h, 1, sx, &w1, &b1, &ink1, &m1) != 0) return -1;
            sp_wide = sp_wide || w1;
            sp_btext += b1;
            if (ink1 > sp_ink) sp_ink = ink1;
            sp_missed = sp_missed || m1;
        }
    } else {
        if (kp_audit_spread_seam_u8(raw_gray, w, h, 0, -1, &sp_wide, &sp_btext, &sp_ink, &sp_missed) != 0) {
            return -1;
        }
    }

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
    int footer_res = kp_footer_reserve_px(cfg->progress_bar, cfg->progress_bar_height, cfg->page_numbers, vis_h);
    int pack_h = kp_max_i(1, vis_h - footer_res);

    int emitted = 0;
    for (int hi = 0; hi < n_halves && emitted < max_reports; hi++) {
        kp_page_audit_t *rep = &out_reports[emitted];
        memset(rep, 0, sizeof(*rep));
        rep->half_index = (int32_t)hi;
        rep->bg_val = 255;
        rep->is_wide_spread = (int32_t)sp_wide;
        rep->spread_seam_bisected_text = (int32_t)sp_btext;
        rep->spread_seam_ink_frac = sp_ink;
        rep->spread_missed_gutter = (int32_t)sp_missed;
        rep->ink_coverage_frac = 1.0;
        rep->mirror_symmetric = 1;
        rep->min_effective_scale = 1.0;
        rep->max_scale_disparity = 1.0;
        rep->min_screen_fill = 1.0;
        rep->min_stroke_survival = 1.0;
        rep->all_footers_legible = 1;

        int hx0 = spread_boxes[hi * 4 + 0], hy0 = spread_boxes[hi * 4 + 1];
        int hx1 = spread_boxes[hi * 4 + 2], hy1 = spread_boxes[hi * 4 + 3];
        int hw = hx1 - hx0, hh = hy1 - hy0;
        uint8_t *half_owned = NULL;
        const uint8_t *bp_raw = raw_gray;
        if (hx0 != 0 || hy0 != 0 || hx1 != w || hy1 != h) {
            half_owned = kp_audit_crop_u8(raw_gray, w, hx0, hy0, hx1, hy1);
            if (!half_owned) return -1;
            bp_raw = half_owned;
        }
        if (cfg->skip_blank_pages && is_blank_page_u8(bp_raw, hw, hh) == 1) {
            rep->status = 1;
            free(half_owned);
            emitted++;
            continue;
        }

        uint8_t *pruned_owned = NULL;
        const uint8_t *pruned = bp_raw;
        if (cfg->prune_page_numbers) {
            uint8_t *tmp = (uint8_t *)malloc((size_t)hw * (size_t)hh);
            if (!tmp) { free(half_owned); return -1; }
            if (prune_page_numbers_u8(bp_raw, tmp, hw, hh) == 1) { pruned_owned = tmp; pruned = tmp; }
            else free(tmp);
        }
        uint8_t *ff_owned = NULL;
        const uint8_t *pre_trim = pruned;
        if (cfg->flat_field_illumination && hw >= 64 && hh >= 64) {
            uint8_t *tmp = (uint8_t *)malloc((size_t)hw * (size_t)hh);
            if (!tmp) { free(pruned_owned); free(half_owned); return -1; }
            if (flat_field_spine_u8(pruned, tmp, hw, hh) == 1) { ff_owned = tmp; pre_trim = tmp; }
            else free(tmp);
        }
        int half_is_cover_pre = (is_cover && hi == 0) ? 1 : 0;
        if (cfg->layout_mode == 0 && !(cfg->keep_cover_upright && half_is_cover_pre)
            && !(cfg->spread_mode == 2 && is_wide_unsplit && cfg->width < cfg->height && (double)hw > (double)hh * 1.15)) {
            int notes6[4 * 6];
            uint8_t *tmp = (uint8_t *)malloc((size_t)hw * (size_t)hh);
            if (!tmp) { free(ff_owned); free(pruned_owned); free(half_owned); return -1; }
            if (kp_extract_margin_notes_u8(pre_trim, tmp, hw, hh, notes6, 4) > 0) {
                free(ff_owned);
                ff_owned = tmp;
                pre_trim = tmp;
            } else {
                free(tmp);
            }
        }

        int tbox[4] = {0, 0, hw, hh};
        int trc = trim_margins_box_u8(pre_trim, hw, hh, 1.5f, cfg->margin_pad, tbox);
        uint8_t *trim_owned = NULL;
        const uint8_t *trimmed = pre_trim;
        int bw = hw, bh = hh;
        if (trc == 1) {
            trim_owned = kp_audit_crop_u8(pre_trim, hw, tbox[0], tbox[1], tbox[2], tbox[3]);
            if (!trim_owned) { free(ff_owned); free(pruned_owned); free(half_owned); return -1; }
            trimmed = trim_owned;
            bw = tbox[2] - tbox[0];
            bh = tbox[3] - tbox[1];
        }
        int post_bg = infer_canvas_bg_u8(trimmed, bw, bh);
        int trim_lost = (trc == 1) ? kp_measure_trim_ink_lost_u8(pre_trim, hw, hh, tbox[0], tbox[1], tbox[2], tbox[3], post_bg) : 0;
        rep->trim_ink_lost_px = (int32_t)kp_max_i(0, trim_lost);

        uint8_t *norm_owned = (uint8_t *)malloc((size_t)bw * (size_t)bh);
        if (!norm_owned) { free(trim_owned); free(ff_owned); free(pruned_owned); free(half_owned); return -1; }
        const uint8_t *bp = (normalize_levels_u8(trimmed, norm_owned, bw, bh) == 1) ? norm_owned : trimmed;
        if (cfg->skip_blank_pages && is_blank_page_u8(bp, bw, bh) == 1) {
            rep->status = 2;
            free(norm_owned); free(trim_owned); free(ff_owned); free(pruned_owned); free(half_owned);
            emitted++;
            continue;
        }

        /* Align layout staging 100% with kp_process_page_u8:
         * auto_rotate spread, smart_panels (+ auto_deskew), landscape_halves, or whole. */
        int half_is_cover = (is_cover && hi == 0) ? 1 : 0;
        int rot_arg = 0; /* 0=none, 1=cw, 2=ccw */
        int use_auto_rot = (cfg->spread_mode == 2 && is_wide_unsplit && !(cfg->keep_cover_upright && half_is_cover)
                            && cfg->width < cfg->height && (double)bw > (double)bh * 1.15) ? 1 : 0;
        int use_land_halves = (!use_auto_rot && cfg->layout_mode == 1 && !(cfg->keep_cover_upright && half_is_cover)) ? 1 : 0;

        uint8_t *deskew_owned = NULL;
        kp_region_list_t rlist, comp_rlist;
        memset(&rlist, 0, sizeof(rlist));
        memset(&comp_rlist, 0, sizeof(comp_rlist));
        int bg_val = post_bg;
        int slice_bg[24];
        for (int sbi = 0; sbi < 24; sbi++) slice_bg[sbi] = post_bg;
        int n_reg = 0, n_scr = 0;
        int *boxes = NULL, *comp_boxes = NULL, *sc_st = NULL, *sc_ct = NULL, *sc_ly = NULL;
        float *p_sc = NULL;

        int eval_tw = cfg->width, eval_th = cfg->height;
        int eval_ins[4] = {eff_ins[0], eff_ins[1], eff_ins[2], eff_ins[3]};
        int eval_vis_w = vis_w, eval_footer_res = footer_res;

        if (use_auto_rot) {
            eval_tw = cfg->height;
            eval_th = cfg->width;
            rot_arg = (cfg->landscape_rotation == 2) ? 2 : 1;
            kp_rotate_insets_for_landscape(eff_ins, rot_arg, eval_ins);
            eval_vis_w = kp_clamp_i64_to_i((int64_t)eval_tw - (int64_t)eval_ins[3] - (int64_t)eval_ins[1], 1, eval_tw);
            int eval_vis_h = kp_clamp_i64_to_i((int64_t)eval_th - (int64_t)eval_ins[0] - (int64_t)eval_ins[2], 1, eval_th);
            eval_footer_res = kp_footer_reserve_px(cfg->progress_bar, cfg->progress_bar_height, cfg->page_numbers, eval_vis_h);
            int eval_pack_h = kp_max_i(1, eval_vis_h - eval_footer_res);
            bg_val = infer_canvas_bg_u8(bp, bw, bh);
            kp_region_t *one = (kp_region_t *)calloc(1u, sizeof(kp_region_t));
            boxes = (int *)malloc(4u * sizeof(int));
            sc_st = (int *)malloc(sizeof(int));
            sc_ct = (int *)malloc(sizeof(int));
            sc_ly = (int *)malloc(sizeof(int));
            p_sc = (float *)malloc(sizeof(float));
            if (!one || !boxes || !sc_st || !sc_ct || !sc_ly || !p_sc) {
                free(one); free(boxes); free(sc_st); free(sc_ct); free(sc_ly); free(p_sc);
                free(norm_owned); free(trim_owned); free(ff_owned); free(pruned_owned); free(half_owned);
                return -1;
            }
            one->x1 = (int32_t)bw; one->y1 = (int32_t)bh; one->mask_offset = -1;
            rlist.regions = one; rlist.count = 1;
            n_reg = 1; n_scr = 1;
            boxes[0] = 0; boxes[1] = 0; boxes[2] = bw; boxes[3] = bh;
            sc_st[0] = 0; sc_ct[0] = 1; sc_ly[0] = 0;
            p_sc[0] = (float)kp_min_d((double)eval_vis_w / (double)kp_max_i(1, bw), (double)eval_pack_h / (double)kp_max_i(1, bh));
        } else if (use_land_halves) {
            int is_port = (cfg->width < cfg->height) ? 1 : 0;
            eval_tw = is_port ? cfg->height : cfg->width;
            eval_th = is_port ? cfg->width : cfg->height;
            rot_arg = is_port ? ((cfg->landscape_rotation == 2) ? 2 : 1) : 0;
            kp_rotate_insets_for_landscape(eff_ins, rot_arg, eval_ins);
            eval_vis_w = kp_clamp_i64_to_i((int64_t)eval_tw - (int64_t)eval_ins[3] - (int64_t)eval_ins[1], 1, eval_tw);
            int eval_vis_h = kp_clamp_i64_to_i((int64_t)eval_th - (int64_t)eval_ins[0] - (int64_t)eval_ins[2], 1, eval_th);
            eval_footer_res = kp_footer_reserve_px(cfg->progress_bar, cfg->progress_bar_height, cfg->page_numbers, eval_vis_h);
            int eval_pack_h = kp_max_i(1, eval_vis_h - eval_footer_res);
            bg_val = infer_canvas_bg_u8(bp, bw, bh);
            int sboxes[24 * 4];
            int ns = kp_smart_split_landscape_halves_u8(bp, bw, bh, cfg->margin_pad, sboxes, 24);
            if (ns <= 0) {
                sboxes[0] = 0; sboxes[1] = 0; sboxes[2] = bw; sboxes[3] = bh;
                ns = 1;
            }
            kp_region_t *one = (kp_region_t *)calloc(1u, sizeof(kp_region_t));
            kp_region_t *sregs = (kp_region_t *)calloc((size_t)ns, sizeof(kp_region_t));
            boxes = (int *)malloc(4u * sizeof(int));
            comp_boxes = (int *)malloc((size_t)ns * 4u * sizeof(int));
            sc_st = (int *)malloc((size_t)ns * sizeof(int));
            sc_ct = (int *)malloc((size_t)ns * sizeof(int));
            sc_ly = (int *)malloc((size_t)ns * sizeof(int));
            p_sc = (float *)malloc((size_t)ns * sizeof(float));
            if (!one || !sregs || !boxes || !comp_boxes || !sc_st || !sc_ct || !sc_ly || !p_sc) {
                free(one); free(sregs); free(boxes); free(comp_boxes); free(sc_st); free(sc_ct); free(sc_ly); free(p_sc);
                free(norm_owned); free(trim_owned); free(ff_owned); free(pruned_owned); free(half_owned);
                return -1;
            }
            one->x1 = (int32_t)bw; one->y1 = (int32_t)bh; one->mask_offset = -1;
            rlist.regions = one; rlist.count = 1;
            boxes[0] = 0; boxes[1] = 0; boxes[2] = bw; boxes[3] = bh;
            for (int si = 0; si < ns; si++) {
                int sx0 = sboxes[si * 4 + 0], sy0 = sboxes[si * 4 + 1];
                int sx1 = sboxes[si * 4 + 2], sy1 = sboxes[si * 4 + 3];
                sregs[si].x0 = (int32_t)sx0; sregs[si].y0 = (int32_t)sy0;
                sregs[si].x1 = (int32_t)sx1; sregs[si].y1 = (int32_t)sy1;
                sregs[si].mask_offset = -1;
                comp_boxes[si * 4 + 0] = sx0; comp_boxes[si * 4 + 1] = sy0;
                comp_boxes[si * 4 + 2] = sx1; comp_boxes[si * 4 + 3] = sy1;
                sc_st[si] = si; sc_ct[si] = 1; sc_ly[si] = 0;
                p_sc[si] = (float)kp_min_d((double)eval_vis_w / (double)kp_max_i(1, sx1 - sx0),
                                           (double)eval_pack_h / (double)kp_max_i(1, sy1 - sy0));
                slice_bg[si] = bg_val;
                if (sx1 > sx0 && sy1 > sy0) {
                    uint8_t *sl = kp_audit_crop_u8(bp, bw, sx0, sy0, sx1, sy1);
                    if (sl) {
                        slice_bg[si] = infer_canvas_bg_u8(sl, sx1 - sx0, sy1 - sy0);
                        free(sl);
                    }
                }
            }
            comp_rlist.regions = sregs; comp_rlist.count = ns;
            n_reg = 1; n_scr = ns;
        } else {
            if (cfg->layout_mode == 0) {
                bg_val = infer_canvas_bg_u8(bp, bw, bh);
                int det_rc = detector_fn
                    ? detector_fn(bp, bw, bh, cfg->rtl, vis_w, pack_h, cfg->diagonal_panels, cfg->split_wide_panels, detector_ctx, &rlist, &bg_val)
                    : kp_split_clean_gutters_u8(bp, bw, bh, bg_val, cfg->rtl, &rlist);
                if (det_rc != 0) {
                    free(norm_owned); free(trim_owned); free(ff_owned); free(pruned_owned); free(half_owned);
                    return -1;
                }
            } else {
                kp_region_t *one = (kp_region_t *)calloc(1u, sizeof(kp_region_t));
                if (!one) { free(norm_owned); free(trim_owned); free(ff_owned); free(pruned_owned); free(half_owned); return -1; }
                one->x1 = (int32_t)bw; one->y1 = (int32_t)bh; one->mask_offset = -1;
                rlist.regions = one; rlist.count = 1;
                bg_val = infer_canvas_bg_u8(bp, bw, bh);
            }
            n_reg = rlist.count;
            boxes = (int *)malloc((size_t)kp_max_i(1, n_reg) * 4u * sizeof(int));
            sc_st = (int *)malloc((size_t)kp_max_i(1, n_reg) * sizeof(int));
            sc_ct = (int *)malloc((size_t)kp_max_i(1, n_reg) * sizeof(int));
            sc_ly = (int *)malloc((size_t)kp_max_i(1, n_reg) * sizeof(int));
            p_sc = (float *)malloc((size_t)kp_max_i(1, n_reg) * sizeof(float));
            if (!boxes || !sc_st || !sc_ct || !sc_ly || !p_sc) {
                free(boxes); free(sc_st); free(sc_ct); free(sc_ly); free(p_sc);
                kp_region_list_free(&rlist);
                free(norm_owned); free(trim_owned); free(ff_owned); free(pruned_owned); free(half_owned);
                return -1;
            }
            for (int i = 0; i < n_reg; i++) {
                boxes[i * 4 + 0] = rlist.regions[i].x0;
                boxes[i * 4 + 1] = rlist.regions[i].y0;
                boxes[i * 4 + 2] = rlist.regions[i].x1;
                boxes[i * 4 + 3] = rlist.regions[i].y1;
            }
            if (cfg->layout_mode == 0 && n_reg >= 1) {
                float *min_sc = NULL;
                if (cfg->typography_aware_pack && n_reg >= 2) {
                    min_sc = (float *)malloc((size_t)n_reg * sizeof(float));
                    if (min_sc) {
                        double bsc = kp_min_d((double)vis_w / (double)kp_max_i(1, bw), (double)pack_h / (double)kp_max_i(1, bh));
                        double mz = kp_max_d(bsc * (double)cfg->max_zoom, (double)vis_w / (double)kp_max_i(1, bw));
                        if (estimate_panel_min_scales_c(bp, bw, bh, boxes, n_reg, (float)bsc, (float)mz, 9.5f, min_sc) != 0) {
                            free(min_sc); min_sc = NULL;
                        }
                    }
                }
                n_scr = pack_upright_dp_c(boxes, n_reg, bw, bh, cfg->rtl, vis_w, pack_h,
                                          cfg->target_zoom, cfg->max_zoom, cfg->min_solo_ratio, cfg->panel_gap,
                                          min_sc, sc_st, sc_ct, sc_ly, p_sc);
                free(min_sc);
            }
            /* Auto-deskew fallback matching kp_process_page_u8 when smart_panels collapsed */
            if (cfg->layout_mode == 0 && cfg->auto_deskew && n_scr <= 0) {
                double ang = 0.0;
                if (estimate_skew_angle_u8(bp, bw, bh, &ang) == 0 && ang != 0.0) {
                    int b_fill = kp_border_ring_median(bp, bw, bh);
                    double rad = ang * KP_DEG2RAD;
                    double ca = kp_cos_d(rad), sa = kp_sin_d(rad);
                    int dw = kp_max_i(1, (int)kp_ceil_d(kp_abs_d((double)bw * ca) + kp_abs_d((double)bh * sa)));
                    int dh = kp_max_i(1, (int)kp_ceil_d(kp_abs_d((double)bw * sa) + kp_abs_d((double)bh * ca)));
                    uint8_t *rot_raw = (uint8_t *)malloc((size_t)dw * (size_t)dh);
                    if (rot_raw && rotate_small_angle_u8(bp, bw, bh, rot_raw, dw, dh, (float)ca, (float)sa, b_fill) == 0) {
                        int rot_pad = (bg_val == 0) ? kp_max_i(cfg->margin_pad, kp_round_half_even_d(0.025 * (double)kp_min_i(dw, dh))) : cfg->margin_pad;
                        int rtb[4] = {0, 0, dw, dh};
                        uint8_t *rot = rot_raw;
                        int rw = dw, rh = dh;
                        if (trim_margins_box_u8(rot_raw, dw, dh, 1.5f, rot_pad, rtb) == 1) {
                            uint8_t *rt = kp_audit_crop_u8(rot_raw, dw, rtb[0], rtb[1], rtb[2], rtb[3]);
                            if (rt) { free(rot_raw); rot = rt; rw = rtb[2] - rtb[0]; rh = rtb[3] - rtb[1]; }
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
                                int *rboxes = (int *)malloc((size_t)rn * 4u * sizeof(int));
                                int *rst = (int *)malloc((size_t)rn * sizeof(int));
                                int *rct = (int *)malloc((size_t)rn * sizeof(int));
                                int *rly = (int *)malloc((size_t)rn * sizeof(int));
                                float *rsc = (float *)malloc((size_t)rn * sizeof(float));
                                if (rboxes && rst && rct && rly && rsc) {
                                    for (int i = 0; i < rn; i++) {
                                        rboxes[i * 4 + 0] = rrlist.regions[i].x0; rboxes[i * 4 + 1] = rrlist.regions[i].y0;
                                        rboxes[i * 4 + 2] = rrlist.regions[i].x1; rboxes[i * 4 + 3] = rrlist.regions[i].y1;
                                    }
                                    float *rmin_sc = NULL;
                                    if (cfg->typography_aware_pack && rn >= 2) {
                                        rmin_sc = (float *)malloc((size_t)rn * sizeof(float));
                                        if (rmin_sc) {
                                            double rbsc = kp_min_d((double)vis_w / (double)kp_max_i(1, rw), (double)pack_h / (double)kp_max_i(1, rh));
                                            double rmz = kp_max_d(rbsc * (double)cfg->max_zoom, (double)vis_w / (double)kp_max_i(1, rw));
                                            if (estimate_panel_min_scales_c(rot, rw, rh, rboxes, rn, (float)rbsc, (float)rmz, 9.5f, rmin_sc) != 0) {
                                                free(rmin_sc); rmin_sc = NULL;
                                            }
                                        }
                                    }
                                    int rn_scr = pack_upright_dp_c(rboxes, rn, rw, rh, cfg->rtl, vis_w, pack_h,
                                                                   cfg->target_zoom, cfg->max_zoom, cfg->min_solo_ratio, cfg->panel_gap,
                                                                   rmin_sc, rst, rct, rly, rsc);
                                    free(rmin_sc);
                                    if (rn_scr >= 2) {
                                        kp_region_list_free(&rlist);
                                        rlist = rrlist; memset(&rrlist, 0, sizeof(rrlist));
                                        free(boxes); free(sc_st); free(sc_ct); free(sc_ly); free(p_sc);
                                        boxes = rboxes; sc_st = rst; sc_ct = rct; sc_ly = rly; p_sc = rsc;
                                        n_reg = rn; n_scr = rn_scr; bg_val = r_bg;
                                        deskew_owned = rot; rot = NULL;
                                        bp = deskew_owned; bw = rw; bh = rh;
                                    } else {
                                        free(rboxes); free(rst); free(rct); free(rly); free(rsc);
                                    }
                                } else {
                                    free(rboxes); free(rst); free(rct); free(rly); free(rsc);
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
            if (n_scr <= 0) {
                kp_region_list_free(&rlist);
                kp_region_t *one = (kp_region_t *)calloc(1u, sizeof(kp_region_t));
                if (!one) {
                    free(boxes); free(sc_st); free(sc_ct); free(sc_ly); free(p_sc);
                    free(deskew_owned); free(norm_owned); free(trim_owned); free(ff_owned);
                    free(pruned_owned); free(half_owned);
                    return -1;
                }
                one->x1 = (int32_t)bw; one->y1 = (int32_t)bh; one->mask_offset = -1;
                rlist.regions = one; rlist.count = 1;
                n_reg = 1;
                boxes[0] = 0; boxes[1] = 0; boxes[2] = bw; boxes[3] = bh;
                sc_st[0] = 0; sc_ct[0] = 1; sc_ly[0] = 0;
                p_sc[0] = (float)kp_min_d((double)vis_w / (double)kp_max_i(1, bw), (double)pack_h / (double)kp_max_i(1, bh));
                n_scr = 1;
            }
        }

        rep->bg_val = (int32_t)bg_val;
        rep->n_boxes = (int32_t)n_reg;
        rep->n_screens = (int32_t)n_scr;

        int f_px = 0, f_fp = 0, f_surv = 0;
        kp_audit_folio_u8(bp_raw, pruned, hw, hh, bp, bw, bh, &f_px, &f_fp, &f_surv);
        rep->folio_pruned_px = (int32_t)f_px;
        rep->folio_fp_risk = (int32_t)f_fp;
        rep->surviving_folio_suspect = (int32_t)f_surv;

        int drop4[4] = {0, 0, 0, 0};
        kp_audit_detached_dropped_ink_u8(bp, bw, bh, boxes, n_reg, bg_val, drop4);
        int mask_er_px = 0, mask_er_cc = 0;
        if (kp_audit_mask_erased_ink_u8(bp, bw, bh, &rlist, bg_val, &mask_er_px, &mask_er_cc) == 0 && mask_er_px > 0) {
            drop4[0] += mask_er_px;
            drop4[2] += mask_er_px;
            if (mask_er_cc > drop4[3]) drop4[3] = mask_er_cc;
        }
        rep->raw_dropped_px = (int32_t)drop4[0];
        rep->detached_cc_count = (int32_t)drop4[1];
        rep->detached_px = (int32_t)drop4[2];
        rep->detached_max_cc_px = (int32_t)drop4[3];

        int dup_px = 0, dup_max = 0;
        kp_audit_overlap_conservation_u8(bp, bw, bh, &rlist, bg_val, &rep->ink_coverage_frac, &dup_px, &rep->duplicate_ink_frac, &dup_max);
        rep->duplicate_ink_px = (int32_t)dup_px;
        rep->duplicate_max_cc_px = (int32_t)dup_max;

        int b_txt = 0, b_bub = 0;
        kp_audit_bubble_text_bisection_u8(bp, bw, bh, &rlist, &b_txt, &b_bub);
        rep->bisected_text_ccs = (int32_t)b_txt;
        rep->bisected_bubbles = (int32_t)b_bub;

        int any_masked_pg = 0;
        for (int i = 0; i < n_reg; i++) {
            if (rlist.regions[i].mask_offset >= 0 || rlist.regions[i].poly_count >= 3) {
                any_masked_pg = 1;
                break;
            }
        }
        if (!any_masked_pg) {
            int und3[3] = {0, 0, 0};
            kp_audit_per_box_undersplit_u8(bp, bw, bh, boxes, n_reg, bg_val, und3);
            rep->box_unsplit_h_gutters = (int32_t)und3[0];
            rep->box_unsplit_v_gutters = (int32_t)und3[1];
            rep->worst_box_unsplit_gutters = (int32_t)und3[2];

            int off_cnt = 0;
            kp_audit_box_empty_margin_u8(bp, bw, bh, boxes, n_reg, bg_val, &rep->max_box_empty_margin_frac, &off_cnt);
            rep->offcenter_box_count = (int32_t)off_cnt;
        } else {
            int tot_h = 0, tot_v = 0, worst_g = 0, em_cnt = 0;
            double em_max = 0.0;
            for (int i = 0; i < n_reg; i++) {
                uint8_t *rmask = NULL;
                int ox0 = 0, oy0 = 0, ox1 = 0, oy1 = 0;
                if (kp_rasterize_region_into_mask(&rlist, i, bw, bh, &ox0, &oy0, &ox1, &oy1, &rmask) != 0 || !rmask) {
                    free(rmask);
                    continue;
                }
                int rw = ox1 - ox0, rh = oy1 - oy0;
                if (rw <= 0 || rh <= 0) {
                    free(rmask);
                    continue;
                }
                uint8_t *crop = (uint8_t *)kp_malloc_n((size_t)rw, (size_t)rh);
                if (crop) {
                    for (int y = 0; y < rh; y++) {
                        const uint8_t *gr = bp + (size_t)(oy0 + y) * (size_t)bw + (size_t)ox0;
                        const uint8_t *mr = rmask + (size_t)y * (size_t)rw;
                        uint8_t *cr = crop + (size_t)y * (size_t)rw;
                        for (int x = 0; x < rw; x++) cr[x] = mr[x] ? gr[x] : (uint8_t)bg_val;
                    }
                    int lbox[4] = { 0, 0, rw, rh };
                    int lu3[3] = { 0, 0, 0 };
                    double lem = 0.0;
                    int lemc = 0;
                    int allow_fs = (n_reg == 1 && ox0 == 0 && oy0 == 0 && ox1 == bw && oy1 == bh) ? 1 : 0;
                    if (kp_audit_per_box_undersplit_impl(crop, rw, rh, lbox, 1, bg_val, bw, bh, lu3) == 0
                        && kp_audit_box_empty_margin_impl(crop, rw, rh, lbox, 1, bg_val, allow_fs, &lem, &lemc) == 0) {
                        tot_h += lu3[0];
                        tot_v += lu3[1];
                        if (lu3[2] > worst_g) worst_g = lu3[2];
                        if (lem > em_max) em_max = lem;
                        em_cnt += lemc;
                    }
                }
                free(crop); free(rmask);
            }
            rep->box_unsplit_h_gutters = (int32_t)tot_h;
            rep->box_unsplit_v_gutters = (int32_t)tot_v;
            rep->worst_box_unsplit_gutters = (int32_t)worst_g;
            rep->max_box_empty_margin_frac = em_max;
            rep->offcenter_box_count = (int32_t)em_cnt;
        }

        int o_inv = 0, o_mir = 1;
        kp_audit_reading_order_u8(boxes, n_reg, bw, bh, cfg->rtl, &o_inv, &o_mir);
        rep->order_inversions = (int32_t)o_inv;
        rep->mirror_symmetric = (int32_t)o_mir;

        const int *pack_boxes = (use_land_halves && comp_boxes) ? comp_boxes : boxes;
        const kp_region_list_t *comp_rl = (use_land_halves && comp_rlist.count > 0) ? &comp_rlist : &rlist;
        kp_audit_packing_geometry(pack_boxes, p_sc, sc_st, sc_ct, n_scr, cfg->width, cfg->height,
                                  &rep->min_effective_scale, &rep->max_scale_disparity, &rep->min_screen_fill);

        /* Render & audit each output screen (handling landscape rotation back to logical visual frame) */
        int tw = cfg->width, th = cfg->height;
        int is_land = (rot_arg != 0 && tw != th) ? 1 : 0;
        size_t scr_px = (size_t)tw * (size_t)th;
        size_t blob_sz = 22u + ((cfg->bit_depth == 1) ? (((size_t)tw + 7u) / 8u) * (size_t)th : (size_t)tw * (((size_t)th + 7u) / 8u) * 2u);
        uint8_t *cv = (uint8_t *)malloc(scr_px);
        uint8_t *blob = (uint8_t *)malloc(blob_sz);
        uint8_t *rend_phys = (uint8_t *)malloc(scr_px);
        uint8_t *rend_vis = is_land ? (uint8_t *)malloc(scr_px) : NULL;
        uint8_t *stamp_phys = (uint8_t *)malloc(scr_px);
        uint8_t *stamp_vis = is_land ? (uint8_t *)malloc(scr_px) : NULL;
        int eval_fh = kp_max_i(12, eval_footer_res);
        int stamp_active = (simulate_footer && (cfg->progress_bar || cfg->page_numbers)) ? 1 : 0;
        double first_rend_fg = 0.0;

        if (cv && blob && rend_phys && stamp_phys && (!is_land || (rend_vis && stamp_vis))) {
            const float *lv = cfg->has_xth_levels ? cfg->xth_levels : NULL;
            int unrot_dir = (rot_arg == 1) ? 2 : 1; /* undo CW via CCW and vice-versa */
            for (int si = 0; si < n_scr; si++) {
                int scr_bg = (use_land_halves && si < 24) ? slice_bg[si] : bg_val;
                if (kp_compose_screen_u8(bp, bw, bh, comp_rl, sc_st[si], sc_ct[si], p_sc + sc_st[si], sc_ly[si],
                                         cfg->rtl, eval_tw, eval_th, cfg->panel_gap, scr_bg, eval_footer_res, eval_ins, cfg->descreen_halftones, cv) != 0) {
                    continue;
                }
                if (kp_render_canvas_to_page_u8(cv, eval_tw, eval_th, tw, th, cfg->bit_depth, cfg->dither_mode,
                                                cfg->gamma, cfg->dither_strength, cfg->threshold, lv, (rot_arg == 2) ? 2 : 1, blob, (int)blob_sz) <= 0) {
                    continue;
                }
                if (cfg->bit_depth == 1) decode_xtg_to_u8(blob + 22, rend_phys, tw, th);
                else decode_xth_to_u8(blob + 22, rend_phys, tw, th);
                const uint8_t *rend_ptr = rend_phys;
                if (is_land) {
                    rotate_u8_90(rend_phys, tw, th, unrot_dir, rend_vis);
                    rend_ptr = rend_vis;
                }

                const uint8_t *st_ptr = NULL;
                if (stamp_active) {
                    int ch0 = 0;
                    int tot_p = kp_max_i(10, n_scr + 2);
                    int pi = kp_max_i(1, si + 1);
                    stamp_overlay_c(blob + 22, tw, th, cfg->bit_depth, cfg->bit_depth, pi, tot_p, &ch0, 1,
                                    cfg->progress_bar_height, 1, rot_arg, cfg->progress_bar, cfg->page_numbers,
                                    eff_ins[0], eff_ins[1], eff_ins[2], eff_ins[3], cfg->footer_corner_pad);
                    if (cfg->bit_depth == 1) decode_xtg_to_u8(blob + 22, stamp_phys, tw, th);
                    else decode_xth_to_u8(blob + 22, stamp_phys, tw, th);
                    if (is_land) {
                        rotate_u8_90(stamp_phys, tw, th, unrot_dir, stamp_vis);
                        st_ptr = stamp_vis;
                    } else {
                        st_ptr = stamp_phys;
                    }
                }

                kp_screen_audit_t sm;
                if (kp_audit_rendered_screen_u8(cv, rend_ptr, st_ptr, eval_tw, eval_th, scr_bg, eval_fh, eval_ins, &sm) == 0) {
                    if (si == 0) first_rend_fg = sm.rendered_fg_frac;
                    if (sm.stroke_survival_frac < rep->min_stroke_survival) rep->min_stroke_survival = sm.stroke_survival_frac;
                    if (sm.is_washed_out) rep->any_washed_out = 1;
                    if (sm.is_crushed) rep->any_crushed = 1;
                    if (sm.is_near_empty) rep->any_near_empty = 1;
                    if (sm.center_offset_x_frac > rep->max_center_offset_x) rep->max_center_offset_x = sm.center_offset_x_frac;
                    if (sm.footer_collision_px > rep->max_footer_collision_px) rep->max_footer_collision_px = sm.footer_collision_px;
                    if (sm.footer_text_collision_px > rep->max_footer_text_collision_px) rep->max_footer_text_collision_px = sm.footer_text_collision_px;
                    if (!sm.footer_legible) rep->all_footers_legible = 0;
                }
            }
        }
        free(cv); free(blob); free(rend_phys); free(rend_vis); free(stamp_phys); free(stamp_vis);

        int is_min_full = (n_reg == 1 && boxes[0] == 0 && boxes[1] == 0 && boxes[2] == bw && boxes[3] == bh
                           && rep->max_box_empty_margin_frac < 0.055);
        double src_fg_frac = 1.0;
        if (is_min_full) {
            int64_t fgc = 0;
            size_t bn = (size_t)bw * (size_t)bh;
            for (size_t i = 0; i < bn; i++) fgc += kp_is_fg(bp[i], bg_val, 200u, 55u);
            src_fg_frac = (double)fgc / (double)kp_max_i64(1, (int64_t)bn);
            if (src_fg_frac >= 0.025) is_min_full = 0;
        }
        if (is_min_full && n_scr == 1 && !rep->any_washed_out && rep->min_stroke_survival >= 0.90
            && src_fg_frac >= 0.001 && src_fg_frac < 0.015
            && first_rend_fg >= 0.50 * src_fg_frac && first_rend_fg >= 0.001) {
            /* Faithful single-screen minimalist title card (e.g. "Volume 6") whose source page
             * itself has < 1.5% ink is not a mis-cropped near-empty sliver screen. */
            rep->any_near_empty = 0;
        }
        double eval_off_x = is_min_full ? 0.0 : rep->max_center_offset_x;

        double max_w_cap = (n_reg > 0) ? 0.0 : 1.0;
        double max_h_cap = (n_reg > 0) ? 0.0 : 1.0;
        int cur_vis_h = kp_clamp_i64_to_i((int64_t)eval_th - (int64_t)eval_ins[0] - (int64_t)eval_ins[2], 1, eval_th);
        int cur_pack_h = kp_max_i(1, cur_vis_h - eval_footer_res);
        for (int i = 0; i < n_reg; i++) {
            double cw = (double)eval_vis_w / (double)kp_max_i(1, boxes[i * 4 + 2] - boxes[i * 4 + 0]);
            double ch = (double)cur_pack_h / (double)kp_max_i(1, boxes[i * 4 + 3] - boxes[i * 4 + 1]);
            if (cw > max_w_cap) max_w_cap = cw;
            if (ch > max_h_cap) max_h_cap = ch;
        }
        int has_h = (rep->box_unsplit_h_gutters > 0);
        int has_v = (rep->box_unsplit_v_gutters > 0);
        int cramped_splittable = ((has_h && has_v)
                                  || (has_h && max_w_cap > rep->min_effective_scale * 1.12)
                                  || (has_v && max_h_cap > rep->min_effective_scale * 1.12)) ? 1 : 0;

        uint32_t flags = 0u;
        rep->defect_score = kp_audit_score_page(rep, cramped_splittable, eval_off_x, &flags);
        rep->issue_flags = flags;

        free(boxes); free(comp_boxes); free(sc_st); free(sc_ct); free(sc_ly); free(p_sc);
        kp_region_list_free(&rlist);
        kp_region_list_free(&comp_rlist);
        free(deskew_owned); free(norm_owned); free(trim_owned); free(ff_owned); free(pruned_owned); free(half_owned);
        emitted++;
    }
    return emitted;
}

KP_API int kp_audit_page_u8(
    const uint8_t *raw_gray,
    int w,
    int h,
    const kp_config_t *cfg,
    int simulate_footer,
    int is_cover,
    kp_page_audit_t *out_reports,
    int max_reports
) {
    return kp_audit_page_with_detector_u8(
        raw_gray, w, h, cfg, simulate_footer, is_cover, NULL, NULL, out_reports, max_reports
    );
}

/* =========================================================================
 * Single-Source Neuro-Symbolic Hybrid Safety Gate (Native C11 & WASM)
 * ========================================================================= */

static int kp_clone_region_list(const kp_region_list_t *src, kp_region_list_t *dst) {
    memset(dst, 0, sizeof(*dst));
    if (!src || src->count <= 0) return 0;
    size_t rsz = (size_t)src->count * sizeof(kp_region_t);
    dst->regions = (kp_region_t *)malloc(rsz);
    if (!dst->regions) return -1;
    memcpy(dst->regions, src->regions, rsz);
    dst->count = src->count;
    if (src->poly_xy && src->poly_xy_len > 0) {
        size_t psz = (size_t)src->poly_xy_len * sizeof(double);
        dst->poly_xy = (double *)malloc(psz);
        if (!dst->poly_xy) { kp_region_list_free(dst); return -1; }
        memcpy(dst->poly_xy, src->poly_xy, psz);
        dst->poly_xy_len = src->poly_xy_len;
    }
    if (src->masks_u8 && src->masks_len > 0) {
        dst->masks_u8 = (uint8_t *)malloc((size_t)src->masks_len);
        if (!dst->masks_u8) { kp_region_list_free(dst); return -1; }
        memcpy(dst->masks_u8, src->masks_u8, (size_t)src->masks_len);
        dst->masks_len = src->masks_len;
    }
    return 0;
}

static int kp_make_whole_region(int w, int h, kp_region_list_t *out) {
    memset(out, 0, sizeof(*out));
    out->regions = (kp_region_t *)calloc(1u, sizeof(kp_region_t));
    if (!out->regions) return -1;
    out->regions[0].x0 = 0; out->regions[0].y0 = 0;
    out->regions[0].x1 = w; out->regions[0].y1 = h;
    out->regions[0].mask_offset = -1;
    out->count = 1;
    return 0;
}

static double kp_eval_candidate_defect_score(
    const uint8_t *g,
    int w,
    int h,
    const kp_region_list_t *regs,
    int bg_val,
    int rtl,
    int target_w,
    int target_h
) {
    if (!regs || !regs->regions || regs->count <= 0 || regs->count > 4096) return 1e9;
    int n = regs->count;
    int *boxes = (int *)kp_malloc_n((size_t)n * 4u, sizeof(int));
    if (!boxes) return 1e9;
    for (int i = 0; i < n; i++) {
        int rx0 = regs->regions[i].x0, ry0 = regs->regions[i].y0;
        int rx1 = regs->regions[i].x1, ry1 = regs->regions[i].y1;
        if (rx0 < 0 || ry0 < 0 || rx1 > w || ry1 > h || rx1 <= rx0 || ry1 <= ry0) {
            free(boxes);
            return 1e9;
        }
        int bw = rx1 - rx0, bh = ry1 - ry0;
        if (regs->regions[i].mask_offset >= 0) {
            if (!regs->masks_u8 || regs->regions[i].mask_w != bw || regs->regions[i].mask_h != bh
                || (int64_t)regs->regions[i].mask_offset + (int64_t)bw * (int64_t)bh > (int64_t)regs->masks_len) {
                free(boxes);
                return 1e9;
            }
        }
        if (regs->regions[i].poly_count > 0) {
            if (!regs->poly_xy || regs->regions[i].poly_offset < 0
                || (int64_t)regs->regions[i].poly_offset * 2LL + (int64_t)regs->regions[i].poly_count * 2LL > (int64_t)regs->poly_xy_len) {
                free(boxes);
                return 1e9;
            }
        }
        boxes[i * 4 + 0] = rx0;
        boxes[i * 4 + 1] = ry0;
        boxes[i * 4 + 2] = rx1;
        boxes[i * 4 + 3] = ry1;
    }

    kp_page_audit_t rep;
    memset(&rep, 0, sizeof(rep));
    rep.bg_val = bg_val;
    rep.n_boxes = n;
    rep.mirror_symmetric = 1;
    rep.min_stroke_survival = 1.0;
    rep.all_footers_legible = 1;
    double base_scale = kp_min_d((double)target_w / (double)kp_max_i(1, w),
                                 (double)target_h / (double)kp_max_i(1, h));
    rep.min_effective_scale = base_scale;
    rep.max_scale_disparity = 1.0;
    rep.min_screen_fill = 1.0;

    int drop4[4] = {0, 0, 0, 0};
    int mer_px = 0, mer_cc = 0;
    int und3[3] = {0, 0, 0};
    int audit_rc = 0;
    audit_rc |= kp_audit_detached_dropped_ink_u8(g, w, h, boxes, n, bg_val, drop4);
    audit_rc |= kp_audit_mask_erased_ink_u8(g, w, h, regs, bg_val, &mer_px, &mer_cc);
    audit_rc |= kp_audit_overlap_conservation_u8(
        g, w, h, regs, bg_val,
        &rep.ink_coverage_frac, &rep.duplicate_ink_px, &rep.duplicate_ink_frac, &rep.duplicate_max_cc_px
    );
    audit_rc |= kp_audit_bubble_text_bisection_u8(g, w, h, regs, &rep.bisected_text_ccs, &rep.bisected_bubbles);
    audit_rc |= kp_audit_reading_order_u8(boxes, n, w, h, rtl, &rep.order_inversions, &rep.mirror_symmetric);
    if (audit_rc != 0) {
        free(boxes);
        return 1e9;
    }
    rep.detached_px = drop4[2] + mer_px;
    rep.detached_max_cc_px = kp_max_i(drop4[3], mer_cc);

    /* Mask/polygon-aware per-box undersplit & empty-margin audits (preventing false penalties on
     * valid protruding-bubble masked panels or diagonal polygons whose bbox overlaps a neighbor!) */
    int any_masked = 0;
    for (int i = 0; i < n; i++) {
        if (regs->regions[i].mask_offset >= 0 || regs->regions[i].poly_count >= 3) { any_masked = 1; break; }
    }
    if (!any_masked) {
        if (kp_audit_per_box_undersplit_u8(g, w, h, boxes, n, bg_val, und3) != 0
            || kp_audit_box_empty_margin_u8(g, w, h, boxes, n, bg_val, &rep.max_box_empty_margin_frac, &rep.offcenter_box_count) != 0) {
            free(boxes);
            return 1e9;
        }
        rep.box_unsplit_h_gutters = und3[0];
        rep.box_unsplit_v_gutters = und3[1];
        rep.worst_box_unsplit_gutters = und3[2];
    } else {
        int tot_h = 0, tot_v = 0, worst_g = 0, em_cnt = 0;
        double em_max = 0.0;
        for (int i = 0; i < n; i++) {
            int x0 = boxes[i * 4 + 0], y0 = boxes[i * 4 + 1];
            int x1 = boxes[i * 4 + 2], y1 = boxes[i * 4 + 3];
            int bw = x1 - x0, bh = y1 - y0;
            size_t bsz = (size_t)bw * (size_t)bh;
            uint8_t *crop = (uint8_t *)malloc(bsz);
            uint8_t *rmask = NULL;
            int ox0 = 0, oy0 = 0, ox1 = 0, oy1 = 0;
            if (!crop || kp_rasterize_region_into_mask(regs, i, w, h, &ox0, &oy0, &ox1, &oy1, &rmask) != 0 || !rmask) {
                free(crop); free(rmask); free(boxes);
                return 1e9;
            }
            for (int y = 0; y < bh; y++) {
                const uint8_t *gr = g + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
                const uint8_t *mr = rmask + (size_t)y * (size_t)bw;
                uint8_t *cr = crop + (size_t)y * (size_t)bw;
                for (int x = 0; x < bw; x++) cr[x] = mr[x] ? gr[x] : (uint8_t)bg_val;
            }
            int lbox[4] = { 0, 0, bw, bh };
            int lu3[3] = { 0, 0, 0 };
            double lem = 0.0;
            int lemc = 0;
            int allow_fs = (n == 1 && x0 == 0 && y0 == 0 && x1 == w && y1 == h) ? 1 : 0;
            int rcu = kp_audit_per_box_undersplit_impl(crop, bw, bh, lbox, 1, bg_val, w, h, lu3);
            int rce = kp_audit_box_empty_margin_impl(crop, bw, bh, lbox, 1, bg_val, allow_fs, &lem, &lemc);
            free(crop); free(rmask);
            if (rcu != 0 || rce != 0) { free(boxes); return 1e9; }
            tot_h += lu3[0];
            tot_v += lu3[1];
            if (lu3[2] > worst_g) worst_g = lu3[2];
            if (lem > em_max) em_max = lem;
            em_cnt += lemc;
        }
        rep.box_unsplit_h_gutters = tot_h;
        rep.box_unsplit_v_gutters = tot_v;
        rep.worst_box_unsplit_gutters = worst_g;
        rep.max_box_empty_margin_frac = em_max;
        rep.offcenter_box_count = em_cnt;
    }

    /* Region-level crisp-ink centering & near-empty density (supports BOTH pixel masks & polygons) */
    double max_cx = 0.0;
    int any_near_empty = 0;
    for (int i = 0; i < n; i++) {
        int x0 = boxes[i * 4 + 0], y0 = boxes[i * 4 + 1];
        int x1 = boxes[i * 4 + 2], y1 = boxes[i * 4 + 3];
        int bw = x1 - x0, bh = y1 - y0;
        if (bw < 16 || bh < 16) continue;
        const uint8_t *m = NULL;
        uint8_t *poly_m = NULL;
        if (regs->regions[i].poly_count >= 3) {
            int ox0 = 0, oy0 = 0, ox1 = 0, oy1 = 0;
            if (kp_rasterize_region_into_mask(regs, i, w, h, &ox0, &oy0, &ox1, &oy1, &poly_m) != 0 || !poly_m) {
                free(poly_m); free(boxes);
                return 1e9;
            }
            m = poly_m;
        } else if (regs->regions[i].mask_offset >= 0) {
            m = regs->masks_u8 + regs->regions[i].mask_offset;
        }
        int64_t fg_cnt = 0, cr_cnt = 0;
        int first_x = bw, last_x = -1, c_first_x = bw, c_last_x = -1;
        for (int y = 0; y < bh; y++) {
            const uint8_t *gr = g + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
            const uint8_t *mr = m ? (m + (size_t)y * (size_t)bw) : NULL;
            for (int x = 0; x < bw; x++) {
                if (mr && !mr[x]) continue;
                uint8_t v = gr[x];
                int is_f = (bg_val == 0) ? (v > 55u) : (v < 200u);
                if (is_f) {
                    fg_cnt++;
                    if (x < first_x) first_x = x;
                    if (x > last_x) last_x = x;
                    int is_c = (bg_val == 0) ? (v > 75u) : (v < 180u);
                    if (is_c) {
                        cr_cnt++;
                        if (x < c_first_x) c_first_x = x;
                        if (x > c_last_x) c_last_x = x;
                    }
                }
            }
        }
        free(poly_m);
        if (fg_cnt * 1000LL < 5LL * (int64_t)bw * (int64_t)bh && n >= 2) any_near_empty = 1;
        int lx = (cr_cnt >= 32) ? c_first_x : first_x;
        int rx = (cr_cnt >= 32) ? c_last_x : last_x;
        if (rx >= lx) {
            double cx = kp_abs_d((double)lx - (double)(bw - 1 - rx)) / (double)bw;
            if (cx > max_cx) max_cx = cx;
        }
    }

    /* Packing geometry + rendered-screen centering & density verification */
    int *sc_st = (int *)kp_malloc_n((size_t)n, sizeof(int));
    int *sc_ct = (int *)kp_malloc_n((size_t)n, sizeof(int));
    int *sc_ly = (int *)kp_malloc_n((size_t)n, sizeof(int));
    float *p_sc = (float *)kp_malloc_n((size_t)n, sizeof(float));
    int n_scr = 0;
    int pack_ok = 0;
    if (sc_st && sc_ct && sc_ly && p_sc) {
        n_scr = pack_upright_dp_c(boxes, n, w, h, rtl, target_w, target_h,
                                  1.48f, 2.45f, 0.61f, 12, NULL, sc_st, sc_ct, sc_ly, p_sc);
        if (n_scr >= 0) {
            pack_ok = 1;
        }
        if (n_scr > 0) {
            kp_audit_packing_geometry(boxes, p_sc, sc_st, sc_ct, n_scr, target_w, target_h,
                                      &rep.min_effective_scale, &rep.max_scale_disparity, &rep.min_screen_fill);
            size_t scr_px = (size_t)target_w * (size_t)target_h;
            uint8_t *cv = (uint8_t *)malloc(scr_px);
            uint8_t *rend = (uint8_t *)malloc(scr_px);
            int zins[4] = {0, 0, 0, 0};
            if (cv && rend) {
                for (int si = 0; si < n_scr; si++) {
                    if (kp_compose_screen_u8(g, w, h, regs, sc_st[si], sc_ct[si], p_sc + sc_st[si], sc_ly[si],
                                             rtl, target_w, target_h, 12, bg_val, 0, zins, 0, cv) != 0) {
                        pack_ok = 0;
                        break;
                    }
                    for (size_t p = 0; p < scr_px; p++) rend[p] = (cv[p] < 128u) ? 0u : 255u;
                    kp_screen_audit_t sm;
                    if (kp_audit_rendered_screen_u8(cv, rend, NULL, target_w, target_h, bg_val, 0, zins, &sm) == 0) {
                        if (sm.center_offset_x_frac > max_cx) max_cx = sm.center_offset_x_frac;
                        if (sm.is_near_empty && n >= 2) any_near_empty = 1;
                    }
                }
            } else {
                pack_ok = 0;
            }
            free(cv); free(rend);
        } else if (n_scr == 0) {
            /* Whole-page collapse: synthesize single whole-page screen matching kp_audit_page_with_detector_u8! */
            int wbox[4] = {0, 0, w, h};
            int wst[1] = {0}, wct[1] = {1};
            float wsc[1] = {(float)base_scale};
            kp_audit_packing_geometry(wbox, wsc, wst, wct, 1, target_w, target_h,
                                      &rep.min_effective_scale, &rep.max_scale_disparity, &rep.min_screen_fill);
            kp_region_t wreg;
            memset(&wreg, 0, sizeof(wreg));
            wreg.x1 = (int32_t)w; wreg.y1 = (int32_t)h; wreg.mask_offset = -1;
            kp_region_list_t wlist;
            memset(&wlist, 0, sizeof(wlist));
            wlist.regions = &wreg; wlist.count = 1;
            size_t scr_px = (size_t)target_w * (size_t)target_h;
            uint8_t *cv = (uint8_t *)malloc(scr_px);
            uint8_t *rend = (uint8_t *)malloc(scr_px);
            int zins[4] = {0, 0, 0, 0};
            if (cv && rend) {
                if (kp_compose_screen_u8(g, w, h, &wlist, 0, 1, wsc, 0, rtl, target_w, target_h, 12, bg_val, 0, zins, 0, cv) == 0) {
                    for (size_t p = 0; p < scr_px; p++) rend[p] = (cv[p] < 128u) ? 0u : 255u;
                    kp_screen_audit_t sm;
                    if (kp_audit_rendered_screen_u8(cv, rend, NULL, target_w, target_h, bg_val, 0, zins, &sm) == 0) {
                        if (sm.center_offset_x_frac > max_cx) max_cx = sm.center_offset_x_frac;
                    }
                } else {
                    pack_ok = 0;
                }
            } else {
                pack_ok = 0;
            }
            free(cv); free(rend);
            n_scr = 1;
        }
    }
    free(sc_st); free(sc_ct); free(sc_ly); free(p_sc);
    if (!pack_ok) {
        free(boxes);
        return 1e9;
    }

    rep.n_screens = n_scr;
    rep.any_near_empty = any_near_empty;
    rep.max_center_offset_x = max_cx;

    /* Minimalist whole-page title-card exemption matching kp_audit_page_with_detector_u8:
     * NEVER zeroes real unsplit gutters or empty margins on collapsed multi-panel pages! */
    int is_min_full = (n == 1 && boxes[0] <= 2 && boxes[1] <= 2
                       && boxes[2] >= w - 2 && boxes[3] >= h - 2
                       && rep.max_box_empty_margin_frac < 0.055
                       && rep.box_unsplit_h_gutters == 0
                       && rep.box_unsplit_v_gutters == 0);
    if (is_min_full) {
        int64_t fgc = 0;
        size_t bn = (size_t)w * (size_t)h;
        for (size_t i = 0; i < bn; i++) fgc += kp_is_fg(g[i], bg_val, 200u, 55u);
        double src_fg_frac = (double)fgc / (double)kp_max_i64(1, (int64_t)bn);
        if (src_fg_frac >= 0.025) is_min_full = 0;
    }
    if (is_min_full) {
        rep.max_center_offset_x = 0.0;
        max_cx = 0.0;
    }

    double max_w_cap = 0.0, max_h_cap = 0.0;
    for (int i = 0; i < n; i++) {
        double cw = (double)target_w / (double)kp_max_i(1, boxes[i * 4 + 2] - boxes[i * 4 + 0]);
        double ch = (double)target_h / (double)kp_max_i(1, boxes[i * 4 + 3] - boxes[i * 4 + 1]);
        if (cw > max_w_cap) max_w_cap = cw;
        if (ch > max_h_cap) max_h_cap = ch;
    }
    int has_h = (rep.box_unsplit_h_gutters > 0);
    int has_v = (rep.box_unsplit_v_gutters > 0);
    int cramped_splittable = ((has_h && has_v)
                              || (has_h && max_w_cap > rep.min_effective_scale * 1.12)
                              || (has_v && max_h_cap > rep.min_effective_scale * 1.12)) ? 1 : 0;

    free(boxes);
    uint32_t flags = 0u;
    return kp_audit_score_page(&rep, cramped_splittable, max_cx, &flags);
}

KP_API int kp_hybrid_arbitrate_u8(
    const uint8_t *g,
    int w,
    int h,
    const kp_region_list_t *ml_regions,
    int bg_val,
    int rtl,
    int target_w,
    int target_h,
    int diagonal_panels,
    int split_wide_panels,
    kp_region_list_t *out_regions,
    int *out_bg
) {
    if (!g || !out_regions || !valid_dims(w, h) || !valid_dims(target_w, target_h)) return -1;
    (void)diagonal_panels;
    (void)split_wide_panels;
    memset(out_regions, 0, sizeof(*out_regions));
    int eff_bg = (bg_val == 0) ? 0 : 255;
    if (out_bg) *out_bg = eff_bg;

    if (w < 64 || h < 64) {
        return kp_make_whole_region(w, h, out_regions);
    }

    /* Photometric canonicalization matching kp_segment_ml_masks_u8 (zero-copy on clean digital scans) */
    const uint8_t *g_eff = g;
    uint8_t *canon_owned = NULL;
    size_t np = 0;
    if (kp_mul_size((size_t)w, (size_t)h, &np)) {
        kp_photometry_t ph_c;
        if (kp_analyze_photometry_u8(g, w, h, &ph_c) == 0 && (ph_c.plane_valid || ph_c.needs_lut)) {
            canon_owned = (uint8_t *)malloc(np);
            if (canon_owned) {
                if (kp_canonicalize_photometry_u8(g, w, h, &ph_c, canon_owned) == 1) {
                    g_eff = canon_owned;
                } else {
                    free(canon_owned);
                    canon_owned = NULL;
                }
            }
        }
    }

    if (!ml_regions || ml_regions->count <= 1) {
        kp_region_list_t sym_regs;
        memset(&sym_regs, 0, sizeof(sym_regs));
        if (kp_split_clean_gutters_u8(g_eff, w, h, eff_bg, rtl, &sym_regs) == 0
            && sym_regs.count >= 2) {
            double sym_sc = kp_eval_candidate_defect_score(g_eff, w, h, &sym_regs, eff_bg, rtl, target_w, target_h);
            if (sym_sc == 0.0) {
                free(canon_owned);
                *out_regions = sym_regs;
                if (out_bg) *out_bg = eff_bg;
                return 0;
            }
        }
        kp_region_list_free(&sym_regs);
        free(canon_owned);
        return kp_make_whole_region(w, h, out_regions);
    }

    double ml_sc = kp_eval_candidate_defect_score(g_eff, w, h, ml_regions, eff_bg, rtl, target_w, target_h);
    if (ml_sc == 0.0) {
        free(canon_owned);
        return kp_clone_region_list(ml_regions, out_regions);
    }

    kp_region_list_t sym_regs;
    memset(&sym_regs, 0, sizeof(sym_regs));
    if (kp_split_clean_gutters_u8(g_eff, w, h, eff_bg, rtl, &sym_regs) == 0
        && sym_regs.count >= 1) {
        double sym_sc = kp_eval_candidate_defect_score(g_eff, w, h, &sym_regs, eff_bg, rtl, target_w, target_h);
        /* Never discard a multi-panel neural segmentation for an unsplit whole page (count == 1)
         * unless ml_sc >= 20.0 (real structural/content defect, not a minor empty-margin nit). */
        int allow_sym = (sym_regs.count >= 2) ? (sym_sc < ml_sc && sym_sc < 1e8)
                                              : (sym_sc < ml_sc && sym_sc < 1e8 && ml_sc >= 20.0);
        if (allow_sym) {
            free(canon_owned);
            *out_regions = sym_regs;
            if (out_bg) *out_bg = eff_bg;
            return 0;
        }
    }
    kp_region_list_free(&sym_regs);
    free(canon_owned);
    if (ml_sc >= 1e8) {
        return kp_make_whole_region(w, h, out_regions);
    }
    return kp_clone_region_list(ml_regions, out_regions);
}
