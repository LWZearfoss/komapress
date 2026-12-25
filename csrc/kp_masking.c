#include "kp_internal.h"

/* =========================================================================
 * L3 Exact 2D Region Ownership Masking (Jordan-Curve CC Exclusion),
 * Panel-Scoped Gutter Footnote Reattribution & Seam Overhanging Glyph Rescue.
 * ========================================================================= */

typedef struct {
    int32_t x0, y0, x1, y1;
    double *poly;      /* 2 * poly_count doubles, or NULL */
    int32_t poly_count;
    uint8_t *mask;     /* (y1-y0) * (x1-x0) bytes (0/255), or NULL */
} kp_wreg_t;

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

static void kp_wreg_array_free(kp_wreg_t *arr, int n) {
    if (!arr) return;
    for (int i = 0; i < n; i++) {
        free(arr[i].poly);
        free(arr[i].mask);
    }
    free(arr);
}

static int kp_wreg_from_list(const kp_region_list_t *in_list, int w, int h, kp_wreg_t **out_arr, int *out_n) {
    if (!in_list || in_list->count < 0 || in_list->count > 4096) return -1;
    if (in_list->poly_xy_len < 0 || in_list->poly_xy_len > (1 << 20)) return -1;
    if (in_list->masks_len < 0 || in_list->masks_len > (1 << 28)) return -1;
    int n = in_list->count;
    *out_n = n;
    if (n == 0) {
        *out_arr = NULL;
        return 0;
    }
    if (!in_list->regions) return -1;
    kp_wreg_t *arr = (kp_wreg_t *)kp_calloc_n((size_t)n, sizeof(kp_wreg_t));
    if (!arr) return -1;
    for (int i = 0; i < n; i++) {
        const kp_region_t *r = &in_list->regions[i];
        if (r->x0 < 0 || r->y0 < 0 || r->x1 <= r->x0 || r->y1 <= r->y0 || r->x1 > w || r->y1 > h) {
            kp_wreg_array_free(arr, n);
            return -1;
        }
        arr[i].x0 = r->x0; arr[i].y0 = r->y0;
        arr[i].x1 = r->x1; arr[i].y1 = r->y1;
        if (r->poly_count < 0 || r->poly_count > 1024) {
            kp_wreg_array_free(arr, n);
            return -1;
        }
        if (r->poly_count > 0) {
            if (!in_list->poly_xy || r->poly_offset < 0
                || (int64_t)r->poly_offset * 2LL + (int64_t)r->poly_count * 2LL > (int64_t)in_list->poly_xy_len) {
                kp_wreg_array_free(arr, n);
                return -1;
            }
            size_t nb = 0u;
            if (!kp_mul_size((size_t)r->poly_count, 2u * sizeof(double), &nb)) {
                kp_wreg_array_free(arr, n);
                return -1;
            }
            arr[i].poly = (double *)kp_malloc_n((size_t)r->poly_count * 2u, sizeof(double));
            if (!arr[i].poly) { kp_wreg_array_free(arr, n); return -1; }
            memcpy(arr[i].poly, in_list->poly_xy + (size_t)r->poly_offset * 2u, nb);
            arr[i].poly_count = r->poly_count;
        }
        if (r->mask_offset >= 0) {
            int bw = r->x1 - r->x0, bh = r->y1 - r->y0;
            if (bw <= 0 || bh <= 0 || r->mask_w != bw || r->mask_h != bh) {
                kp_wreg_array_free(arr, n);
                return -1;
            }
            size_t msz = 0u;
            if (!kp_mul_size((size_t)bw, (size_t)bh, &msz)
                || !in_list->masks_u8
                || (int64_t)r->mask_offset + (int64_t)msz > (int64_t)in_list->masks_len) {
                kp_wreg_array_free(arr, n);
                return -1;
            }
            arr[i].mask = (uint8_t *)kp_malloc_n((size_t)bw, (size_t)bh);
            if (!arr[i].mask) { kp_wreg_array_free(arr, n); return -1; }
            memcpy(arr[i].mask, in_list->masks_u8 + (size_t)r->mask_offset, msz);
        }
    }
    *out_arr = arr;
    return 0;
}

static int kp_wreg_to_list(const kp_wreg_t *arr, int n, kp_region_list_t *out_list) {
    memset(out_list, 0, sizeof(*out_list));
    if (n < 0 || n > 4096) return -1;
    if (n == 0) return 0;
    out_list->regions = (kp_region_t *)kp_calloc_n((size_t)n, sizeof(kp_region_t));
    if (!out_list->regions) return -1;
    out_list->count = n;

    int64_t tot_verts = 0;
    int64_t tot_mask_bytes = 0;
    for (int i = 0; i < n; i++) {
        if (arr[i].poly_count < 0 || arr[i].poly_count > 1024) {
            kp_region_list_free(out_list);
            return -1;
        }
        tot_verts += (int64_t)arr[i].poly_count;
        if (arr[i].mask) {
            tot_mask_bytes += (int64_t)(arr[i].x1 - arr[i].x0) * (int64_t)(arr[i].y1 - arr[i].y0);
        }
    }
    if (tot_verts > (int64_t)(1 << 19) || tot_mask_bytes > (int64_t)(1 << 28)) {
        kp_region_list_free(out_list);
        return -1;
    }
    if (tot_verts > 0) {
        out_list->poly_xy = (double *)kp_malloc_n((size_t)tot_verts * 2u, sizeof(double));
        if (!out_list->poly_xy) { kp_region_list_free(out_list); return -1; }
        out_list->poly_xy_len = (int32_t)(tot_verts * 2LL);
    }
    if (tot_mask_bytes > 0) {
        out_list->masks_u8 = (uint8_t *)kp_malloc_n((size_t)tot_mask_bytes, 1u);
        if (!out_list->masks_u8) { kp_region_list_free(out_list); return -1; }
        out_list->masks_len = (int32_t)tot_mask_bytes;
    }

    int32_t v_off = 0;
    int32_t m_off = 0;
    for (int i = 0; i < n; i++) {
        kp_region_t *dst = &out_list->regions[i];
        dst->x0 = arr[i].x0; dst->y0 = arr[i].y0;
        dst->x1 = arr[i].x1; dst->y1 = arr[i].y1;
        if (arr[i].poly && arr[i].poly_count > 0) {
            dst->poly_offset = v_off;
            dst->poly_count = arr[i].poly_count;
            memcpy(out_list->poly_xy + (size_t)v_off * 2u, arr[i].poly, (size_t)arr[i].poly_count * 2u * sizeof(double));
            v_off += arr[i].poly_count;
        } else {
            dst->poly_offset = 0;
            dst->poly_count = 0;
        }
        if (arr[i].mask) {
            int bw = arr[i].x1 - arr[i].x0, bh = arr[i].y1 - arr[i].y0;
            int32_t sz = (int32_t)((int64_t)bw * (int64_t)bh);
            dst->mask_offset = m_off;
            dst->mask_w = bw;
            dst->mask_h = bh;
            memcpy(out_list->masks_u8 + (size_t)m_off, arr[i].mask, (size_t)sz);
            m_off += sz;
        } else {
            dst->mask_offset = -1;
            dst->mask_w = 0;
            dst->mask_h = 0;
        }
    }
    return 0;
}

/* =========================================================================
 * Pass A: Overlap Exclusion Masking (Jordan-Curve Connected Components)
 * ========================================================================= */

static int kp_apply_overlap_work(const uint8_t *g, int W, int H, int bg_val, kp_wreg_t *regs, int n) {
    if (n < 2 || (double)H > (double)W * KP_WEBTOON_ASPECT_RATIO) return 0;

    /* Find connected overlap clusters among non-polygon regions */
    uint8_t *adj = (uint8_t *)calloc((size_t)n * (size_t)n, 1u);
    uint8_t *seen = (uint8_t *)calloc((size_t)n, 1u);
    int *stk = (int *)malloc((size_t)n * sizeof(int));
    int *comp = (int *)malloc((size_t)n * sizeof(int));
    if (!adj || !seen || !stk || !comp) {
        free(adj); free(seen); free(stk); free(comp);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (regs[i].poly_count > 0) continue;
        for (int j = i + 1; j < n; j++) {
            if (regs[j].poly_count > 0) continue;
            if (kp_min_i(regs[i].x1, regs[j].x1) > kp_max_i(regs[i].x0, regs[j].x0)
                && kp_min_i(regs[i].y1, regs[j].y1) > kp_max_i(regs[i].y0, regs[j].y0)) {
                adj[(size_t)i * (size_t)n + (size_t)j] = 1u;
                adj[(size_t)j * (size_t)n + (size_t)i] = 1u;
            }
        }
    }

    double dpi_scale = kp_max_d(0.45, (double)kp_max_i(H, W) / KP_REF_PAGE_DIM);
    int tol_px = kp_max_i(2, kp_round_half_even_d(3.0 * dpi_scale));
    int dil_r = kp_max_i(1, kp_round_half_even_d(2.0 * dpi_scale));
    int close_r = kp_clamp_i(kp_round_half_even_d(5.0 * dpi_scale), 4, 6);

    int rc_all = 0;
    for (int start = 0; start < n && rc_all == 0; start++) {
        if (seen[start]) continue;
        int has_edge = 0;
        for (int j = 0; j < n; j++) if (adj[(size_t)start * (size_t)n + (size_t)j]) { has_edge = 1; break; }
        if (!has_edge) continue;

        int sp = 0, m = 0;
        stk[sp++] = start;
        seen[start] = 1u;
        while (sp > 0) {
            int u = stk[--sp];
            comp[m++] = u;
            for (int v = 0; v < n; v++) {
                if (adj[(size_t)u * (size_t)n + (size_t)v] && !seen[v]) {
                    seen[v] = 1u;
                    stk[sp++] = v;
                }
            }
        }
        /* Sort cluster indices ascending (deterministic, matches Python) */
        for (int i = 1; i < m; i++) {
            int key = comp[i], j = i - 1;
            while (j >= 0 && comp[j] > key) { comp[j + 1] = comp[j]; j--; }
            comp[j + 1] = key;
        }

        int ux0 = regs[comp[0]].x0, uy0 = regs[comp[0]].y0;
        int ux1 = regs[comp[0]].x1, uy1 = regs[comp[0]].y1;
        for (int k = 1; k < m; k++) {
            const kp_wreg_t *r = &regs[comp[k]];
            if (r->x0 < ux0) ux0 = r->x0;
            if (r->y0 < uy0) uy0 = r->y0;
            if (r->x1 > ux1) ux1 = r->x1;
            if (r->y1 > uy1) uy1 = r->y1;
        }
        int uw = ux1 - ux0, uh = uy1 - uy0;
        if (uw < 8 || uh < 8) continue;

        size_t u_px = (size_t)uw * (size_t)uh;
        uint8_t *ink_u8 = (uint8_t *)malloc(u_px);
        int32_t *labels = (int32_t *)malloc(u_px * sizeof(int32_t));
        int max_bb = 65536;
        int *bboxes = (int *)malloc((size_t)max_bb * 5u * sizeof(int));
        if (!ink_u8 || !labels || !bboxes) {
            free(ink_u8); free(labels); free(bboxes);
            rc_all = -1;
            break;
        }
        for (int y = 0; y < uh; y++) {
            const uint8_t *srow = g + (size_t)(uy0 + y) * (size_t)W + (size_t)ux0;
            uint8_t *drow = ink_u8 + (size_t)y * (size_t)uw;
            if (bg_val == 255) {
                for (int x = 0; x < uw; x++) drow[x] = (srow[x] < KP_WHITE_CONTENT_THR) ? 1u : 0u;
            } else {
                for (int x = 0; x < uw; x++) drow[x] = (srow[x] > KP_BLACK_CONTENT_THR) ? 1u : 0u;
            }
        }
        int total_cc = cc_label_u8(ink_u8, uw, uh, labels, bboxes, max_bb);
        if (total_cc > max_bb) {
            int *bboxes2 = (int *)realloc(bboxes, (size_t)total_cc * 5u * sizeof(int));
            if (!bboxes2) {
                free(ink_u8); free(labels); free(bboxes);
                rc_all = -1;
                break;
            }
            bboxes = bboxes2;
            max_bb = total_cc;
            total_cc = cc_label_u8(ink_u8, uw, uh, labels, bboxes, max_bb);
        }
        if (total_cc <= 1) {
            free(ink_u8); free(labels); free(bboxes);
            continue;
        }
        int n_stored = (total_cc < max_bb) ? total_cc : max_bb;

        int *lboxes = (int *)malloc((size_t)m * 4u * sizeof(int));
        int64_t *areas = (int64_t *)malloc((size_t)m * sizeof(int64_t));
        uint8_t *enclosed = (uint8_t *)calloc((size_t)m * (size_t)m, 1u); /* enclosed[j*m + idx] == 1 iff idx inside j */
        uint8_t *fits = (uint8_t *)calloc((size_t)m * (size_t)n_stored, 1u);
        int16_t *owner_lut = (int16_t *)calloc((size_t)(total_cc + 1), sizeof(int16_t));
        uint8_t **silhouettes = (uint8_t **)calloc((size_t)m, sizeof(uint8_t *));
        uint8_t *rejected_by_sil = (uint8_t *)calloc((size_t)n_stored, 1u);
        if (!lboxes || !areas || !enclosed || !fits || !owner_lut || !silhouettes || !rejected_by_sil) {
            free(ink_u8); free(labels); free(bboxes); free(lboxes); free(areas);
            free(enclosed); free(fits); free(owner_lut); free(silhouettes); free(rejected_by_sil);
            rc_all = -1;
            break;
        }

        for (int idx = 0; idx < m; idx++) {
            const kp_wreg_t *r = &regs[comp[idx]];
            int lx0 = r->x0 - ux0, ly0 = r->y0 - uy0, lx1 = r->x1 - ux0, ly1 = r->y1 - uy0;
            lboxes[idx * 4 + 0] = lx0; lboxes[idx * 4 + 1] = ly0;
            lboxes[idx * 4 + 2] = lx1; lboxes[idx * 4 + 3] = ly1;
            areas[idx] = (int64_t)(lx1 - lx0) * (int64_t)(ly1 - ly0);
            uint8_t *frow = fits + (size_t)idx * (size_t)n_stored;
            for (int c = 0; c < n_stored; c++) {
                const int *bb = bboxes + (size_t)c * 5u;
                if (bb[0] >= lx0 - tol_px && bb[1] >= ly0 - tol_px
                    && bb[2] <= lx1 + tol_px && bb[3] <= ly1 + tol_px) {
                    frow[c] = 1u;
                }
            }
        }
        for (int idx = 0; idx < m; idx++) {
            int lx0 = lboxes[idx * 4], ly0 = lboxes[idx * 4 + 1];
            int lx1 = lboxes[idx * 4 + 2], ly1 = lboxes[idx * 4 + 3];
            for (int j = 0; j < m; j++) {
                if (j != idx && lx0 >= lboxes[j * 4] - tol_px && ly0 >= lboxes[j * 4 + 1] - tol_px
                    && lx1 <= lboxes[j * 4 + 2] + tol_px && ly1 <= lboxes[j * 4 + 3] + tol_px
                    && areas[idx] < areas[j]) {
                    enclosed[(size_t)j * (size_t)m + (size_t)idx] = 1u;
                }
            }
        }

        /* Compute Jordan silhouettes for strictly enclosed non-rectangular insets */
        int sil_r = kp_min_i(close_r, 4);
        for (int idx = 0; idx < m; idx++) {
            int is_enc = 0;
            for (int j = 0; j < m; j++) if (enclosed[(size_t)j * (size_t)m + (size_t)idx]) { is_enc = 1; break; }
            if (!is_enc) continue;
            int lx0 = lboxes[idx * 4], ly0 = lboxes[idx * 4 + 1];
            int lx1 = lboxes[idx * 4 + 2], ly1 = lboxes[idx * 4 + 3];
            int bw_i = lx1 - lx0, bh_i = ly1 - ly0;
            if (bw_i < 24 || bh_i < 24) continue;

            const uint8_t *frow = fits + (size_t)idx * (size_t)n_stored;
            int min_span_i = kp_max_i(12, kp_round_half_even_d(0.25 * (double)kp_min_i(bw_i, bh_i)));
            int min_area_i = kp_max_i(64, (int)(0.02 * (double)bw_i * (double)bh_i));
            uint8_t *frame_lut = (uint8_t *)calloc((size_t)(total_cc + 1), 1u);
            if (!frame_lut) { rc_all = -1; break; }
            int n_frame = 0;
            for (int c = 0; c < n_stored; c++) {
                if (!frow[c]) continue;
                const int *bb = bboxes + (size_t)c * 5u;
                if ((bb[2] - bb[0]) >= min_span_i || (bb[3] - bb[1]) >= min_span_i || bb[4] >= min_area_i) {
                    frame_lut[c + 1] = 1u;
                    n_frame++;
                }
            }
            if (n_frame == 0) { free(frame_lut); continue; }

            if (bw_i + 2 > KOMAPRESS_MAX_DIM || bh_i + 2 > KOMAPRESS_MAX_DIM || !valid_dims(bw_i + 2, bh_i + 2)) {
                free(frame_lut);
                continue;
            }
            size_t ipx = (size_t)bw_i * (size_t)bh_i;
            int pw_i = bw_i + 2, ph_i = bh_i + 2;
            size_t ppx = (size_t)pw_i * (size_t)ph_i;
            uint8_t *frame_u8 = (uint8_t *)malloc(ipx);
            uint8_t *frame_dil = (uint8_t *)malloc(ipx);
            uint8_t *pad_b = (uint8_t *)calloc(ppx, 1u);
            uint8_t *pad_s = (uint8_t *)calloc(ppx, 1u);
            uint8_t *sil_pad = (uint8_t *)malloc(ppx);
            uint8_t *ext_u8 = (uint8_t *)malloc(ppx);
            uint8_t *ext_dil = (uint8_t *)malloc(ppx);
            if (frame_u8 && frame_dil && pad_b && pad_s && sil_pad && ext_u8 && ext_dil) {
                for (int y = 0; y < bh_i; y++) {
                    const int32_t *lrow = labels + (size_t)(ly0 + y) * (size_t)uw + (size_t)lx0;
                    uint8_t *drow = frame_u8 + (size_t)y * (size_t)bw_i;
                    for (int x = 0; x < bw_i; x++) drow[x] = frame_lut[lrow[x]];
                }
                if (dilate_u8_c(frame_u8, frame_dil, bw_i, bh_i, sil_r) == 0) {
                    for (int y = 0; y < bh_i; y++) {
                        memcpy(pad_b + (size_t)(y + 1) * (size_t)pw_i + 1u, frame_dil + (size_t)y * (size_t)bw_i, (size_t)bw_i);
                    }
                    memset(pad_s, 1, (size_t)pw_i);
                    memset(pad_s + (size_t)(ph_i - 1) * (size_t)pw_i, 1, (size_t)pw_i);
                    for (int y = 0; y < ph_i; y++) {
                        pad_s[(size_t)y * (size_t)pw_i] = 1u;
                        pad_s[(size_t)y * (size_t)pw_i + (size_t)(pw_i - 1)] = 1u;
                    }
                    if (flood_fill_exterior_u8(pad_b, pad_s, sil_pad, pw_i, ph_i) == 0) {
                        for (size_t q = 0; q < ppx; q++) ext_u8[q] = (sil_pad[q] == 0u) ? 1u : 0u;
                        if (dilate_u8_c(ext_u8, ext_dil, pw_i, ph_i, sil_r) == 0) {
                            uint8_t *sil = (uint8_t *)malloc(ipx);
                            if (sil) {
                                int64_t sil_sum = 0;
                                for (int y = 0; y < bh_i; y++) {
                                    size_t poff = (size_t)(y + 1) * (size_t)pw_i + 1u;
                                    size_t ioff = (size_t)y * (size_t)bw_i;
                                    for (int x = 0; x < bw_i; x++) {
                                        uint8_t v = ((sil_pad[poff + (size_t)x] != 0u && ext_dil[poff + (size_t)x] == 0u)
                                                     || frame_u8[ioff + (size_t)x] != 0u) ? 1u : 0u;
                                        sil[ioff + (size_t)x] = v;
                                        sil_sum += v;
                                    }
                                }
                                double sm = (double)sil_sum / (double)ipx;
                                if (sm >= 0.25 && sm <= 0.96) {
                                    silhouettes[idx] = sil;
                                } else {
                                    free(sil);
                                }
                            }
                        }
                    }
                }
            }
            free(frame_lut); free(frame_u8); free(frame_dil);
            free(pad_b); free(pad_s); free(sil_pad); free(ext_u8); free(ext_dil);
        }

        /* Assign unique CC ownership (respecting non-rectangular inset silhouettes) */
        int any_rejected = 0;
        for (int idx = 0; idx < m; idx++) {
            int lx0 = lboxes[idx * 4], ly0 = lboxes[idx * 4 + 1];
            int lx1 = lboxes[idx * 4 + 2], ly1 = lboxes[idx * 4 + 3];
            int bw_i = lx1 - lx0, bh_i = ly1 - ly0;
            const uint8_t *frow = fits + (size_t)idx * (size_t)n_stored;
            const uint8_t *sil = silhouettes[idx];
            for (int c = 0; c < n_stored; c++) {
                if (!frow[c]) continue;
                int other_fit = 0;
                for (int j = 0; j < m; j++) {
                    if (j != idx && !enclosed[(size_t)j * (size_t)m + (size_t)idx]
                        && fits[(size_t)j * (size_t)n_stored + (size_t)c]) {
                        other_fit = 1;
                        break;
                    }
                }
                if (other_fit) continue;
                if (sil) {
                    const int *bb = bboxes + (size_t)c * 5u;
                    int sx0 = kp_max_i(0, bb[0] - lx0), sy0 = kp_max_i(0, bb[1] - ly0);
                    int sx1 = kp_min_i(bw_i, bb[2] - lx0), sy1 = kp_min_i(bh_i, bb[3] - ly0);
                    int in_sil = 0;
                    for (int y = sy0; y < sy1 && !in_sil; y++) {
                        const uint8_t *srow = sil + (size_t)y * (size_t)bw_i;
                        for (int x = sx0; x < sx1; x++) if (srow[x]) { in_sil = 1; break; }
                    }
                    if (!in_sil) {
                        rejected_by_sil[c] = 1u;
                        any_rejected = 1;
                        continue;
                    }
                }
                owner_lut[c + 1] = (int16_t)(idx + 1);
            }
        }

        /* Reclaim silhouette-rejected CCs into enclosing parents in ascending area order (C ⊂ B ⊂ A safe!) */
        if (any_rejected) {
            int *order_a = (int *)malloc((size_t)m * sizeof(int));
            if (order_a) {
                for (int i = 0; i < m; i++) order_a[i] = i;
                for (int i = 1; i < m; i++) {
                    int key = order_a[i], j = i - 1;
                    while (j >= 0 && areas[order_a[j]] > areas[key]) { order_a[j + 1] = order_a[j]; j--; }
                    order_a[j + 1] = key;
                }
                for (int oi = 0; oi < m; oi++) {
                    int idx = order_a[oi];
                    int has_child = 0;
                    for (int j = 0; j < m; j++) if (enclosed[(size_t)idx * (size_t)m + (size_t)j]) { has_child = 1; break; }
                    if (!has_child) continue;
                    int lx0 = lboxes[idx * 4], ly0 = lboxes[idx * 4 + 1];
                    int lx1 = lboxes[idx * 4 + 2], ly1 = lboxes[idx * 4 + 3];
                    int bw_i = lx1 - lx0, bh_i = ly1 - ly0;
                    const uint8_t *frow = fits + (size_t)idx * (size_t)n_stored;
                    const uint8_t *sil_p = silhouettes[idx];
                    for (int c = 0; c < n_stored; c++) {
                        if (!rejected_by_sil[c] || !frow[c] || owner_lut[c + 1] != 0) continue;
                        int other_fit = 0;
                        for (int j = 0; j < m; j++) {
                            if (j != idx
                                && !enclosed[(size_t)j * (size_t)m + (size_t)idx]
                                && !enclosed[(size_t)idx * (size_t)m + (size_t)j]
                                && fits[(size_t)j * (size_t)n_stored + (size_t)c]) {
                                other_fit = 1;
                                break;
                            }
                        }
                        if (other_fit) continue;
                        if (sil_p) {
                            const int *bb = bboxes + (size_t)c * 5u;
                            int sx0 = kp_max_i(0, bb[0] - lx0), sy0 = kp_max_i(0, bb[1] - ly0);
                            int sx1 = kp_min_i(bw_i, bb[2] - lx0), sy1 = kp_min_i(bh_i, bb[3] - ly0);
                            int in_sil = 0;
                            for (int y = sy0; y < sy1 && !in_sil; y++) {
                                const uint8_t *srow = sil_p + (size_t)y * (size_t)bw_i;
                                for (int x = sx0; x < sx1; x++) if (srow[x]) { in_sil = 1; break; }
                            }
                            if (!in_sil) continue;
                        }
                        owner_lut[c + 1] = (int16_t)(idx + 1);
                    }
                }
                free(order_a);
            }
        }
        for (int idx = 0; idx < m; idx++) free(silhouettes[idx]);
        free(silhouettes);
        free(rejected_by_sil);

        int16_t *owner_map = (int16_t *)malloc(u_px * sizeof(int16_t));
        uint8_t *valid_own = (uint8_t *)calloc((size_t)m, 1u);
        uint8_t **filled_masks = (uint8_t **)calloc((size_t)m, sizeof(uint8_t *));
        if (!owner_map || !valid_own || !filled_masks) {
            free(ink_u8); free(labels); free(bboxes); free(lboxes); free(areas);
            free(enclosed); free(fits); free(owner_lut);
            free(owner_map); free(valid_own); free(filled_masks);
            rc_all = -1;
            break;
        }
        for (size_t q = 0; q < u_px; q++) {
            int16_t ov = owner_lut[labels[q]];
            owner_map[q] = ov;
            if (ov > 0 && ov <= m) valid_own[ov - 1] = 1u;
        }
        int n_valid = 0;
        for (int idx = 0; idx < m; idx++) n_valid += valid_own[idx];

        if (n_valid >= 2) {
            uint8_t *own_k = (uint8_t *)malloc(u_px);
            uint8_t *other_ink = (uint8_t *)malloc(u_px);
            uint8_t *dil_tmp = (uint8_t *)malloc(u_px);
            uint8_t *seeds = (uint8_t *)malloc(u_px);
            uint8_t *filled_k = (uint8_t *)malloc(u_px);
            uint8_t *ext_u8 = (uint8_t *)malloc(u_px);
            uint8_t *excl_u = (uint8_t *)malloc(u_px);
            uint8_t *enc_u = (uint8_t *)malloc(u_px);
            uint8_t *obox_u = (uint8_t *)malloc(u_px);
            if (!own_k || !other_ink || !dil_tmp || !seeds || !filled_k || !ext_u8 || !excl_u || !enc_u || !obox_u) {
                rc_all = -1;
            } else {
                for (int idx = 0; idx < m; idx++) {
                    filled_masks[idx] = (uint8_t *)calloc(u_px, 1u);
                    if (!filled_masks[idx]) { rc_all = -1; break; }
                    if (!valid_own[idx]) continue;
                    int16_t me = (int16_t)(idx + 1);
                    for (size_t q = 0; q < u_px; q++) {
                        int16_t ov = owner_map[q];
                        own_k[q] = (ov == me) ? 1u : 0u;
                        other_ink[q] = (ov > 0 && ov != me && !enclosed[(size_t)idx * (size_t)m + (size_t)(ov - 1)]) ? 1u : 0u;
                    }
                    if (dilate_u8_c(own_k, dil_tmp, uw, uh, close_r) != 0) { rc_all = -1; break; }
                    for (size_t q = 0; q < u_px; q++) dil_tmp[q] = (dil_tmp[q] != 0u && other_ink[q] == 0u) ? 1u : 0u;
                    memcpy(seeds, other_ink, u_px);
                    int lx0 = lboxes[idx * 4], ly0 = lboxes[idx * 4 + 1];
                    int lx1 = lboxes[idx * 4 + 2], ly1 = lboxes[idx * 4 + 3];
                    if (lx0 > 0) {
                        int xw = kp_max_i(1, lx0 - dil_r);
                        for (int y = 0; y < uh; y++) memset(seeds + (size_t)y * (size_t)uw, 1, (size_t)xw);
                    }
                    if (lx1 < uw) {
                        int xs = kp_min_i(uw - 1, lx1 + dil_r);
                        for (int y = 0; y < uh; y++) memset(seeds + (size_t)y * (size_t)uw + (size_t)xs, 1, (size_t)(uw - xs));
                    }
                    if (ly0 > 0) {
                        int yh = kp_max_i(1, ly0 - dil_r);
                        memset(seeds, 1, (size_t)yh * (size_t)uw);
                    }
                    if (ly1 < uh) {
                        int ys = kp_min_i(uh - 1, ly1 + dil_r);
                        memset(seeds + (size_t)ys * (size_t)uw, 1, (size_t)(uh - ys) * (size_t)uw);
                    }
                    int any_seed = 0;
                    for (size_t q = 0; q < u_px; q++) if (seeds[q]) { any_seed = 1; break; }
                    if (!any_seed) {
                        memcpy(filled_masks[idx], own_k, u_px);
                    } else {
                        if (flood_fill_exterior_u8(dil_tmp, seeds, filled_k, uw, uh) != 0) { rc_all = -1; break; }
                        for (size_t q = 0; q < u_px; q++) ext_u8[q] = (filled_k[q] == 0u) ? 1u : 0u;
                        if (dilate_u8_c(ext_u8, dil_tmp, uw, uh, close_r) != 0) { rc_all = -1; break; }
                        uint8_t *fm = filled_masks[idx];
                        for (size_t q = 0; q < u_px; q++) {
                            fm[q] = ((filled_k[q] != 0u && dil_tmp[q] == 0u) || own_k[q] != 0u) ? 1u : 0u;
                        }
                    }
                }

                for (int idx = 0; idx < m && rc_all == 0; idx++) {
                    if (!valid_own[idx]) continue;
                    int lx0 = lboxes[idx * 4], ly0 = lboxes[idx * 4 + 1];
                    int lx1 = lboxes[idx * 4 + 2], ly1 = lboxes[idx * 4 + 3];
                    memset(excl_u, 0, u_px);
                    memset(enc_u, 0, u_px);
                    memset(obox_u, 0, u_px);
                    int any_excl = 0;
                    for (int jdx = 0; jdx < m; jdx++) {
                        if (jdx == idx || !valid_own[jdx]) continue;
                        int bx0 = lboxes[jdx * 4], by0 = lboxes[jdx * 4 + 1];
                        int bx1 = lboxes[jdx * 4 + 2], by1 = lboxes[jdx * 4 + 3];
                        if (kp_min_i(lx1, bx1) > kp_max_i(lx0, bx0) && kp_min_i(ly1, by1) > kp_max_i(ly0, by0)) {
                            const uint8_t *fj = filled_masks[jdx];
                            int is_c = enclosed[(size_t)idx * (size_t)m + (size_t)jdx];
                            for (int y = by0; y < by1; y++) {
                                size_t roff = (size_t)y * (size_t)uw;
                                for (int x = bx0; x < bx1; x++) {
                                    size_t q = roff + (size_t)x;
                                    obox_u[q] = 1u;
                                    if (fj[q]) {
                                        excl_u[q] = 1u;
                                        any_excl = 1;
                                        if (is_c) enc_u[q] = 1u;
                                    }
                                }
                            }
                        }
                    }
                    if (!any_excl) continue;
                    if (dilate_u8_c(excl_u, dil_tmp, uw, uh, dil_r) != 0) { rc_all = -1; break; }
                    const uint8_t *fi = filled_masks[idx];
                    int16_t me = (int16_t)(idx + 1);
                    int bw_l = lx1 - lx0, bh_l = ly1 - ly0;
                    int has_ink_hit = 0;
                    for (int y = ly0; y < ly1 && !has_ink_hit; y++) {
                        size_t roff = (size_t)y * (size_t)uw;
                        for (int x = lx0; x < lx1; x++) {
                            size_t q = roff + (size_t)x;
                            if (!ink_u8[q]) continue;
                            int own_eff = ((fi[q] != 0u && enc_u[q] == 0u) || owner_map[q] == me);
                            int unowned_ink = (ink_u8[q] != 0u && excl_u[q] == 0u);
                            if (dil_tmp[q] && !own_eff && !unowned_ink && obox_u[q]) {
                                has_ink_hit = 1;
                                break;
                            }
                        }
                    }
                    if (!has_ink_hit) continue;

                    kp_wreg_t *reg = &regs[comp[idx]];
                    if (!reg->mask) {
                        reg->mask = (uint8_t *)malloc((size_t)bw_l * (size_t)bh_l);
                        if (!reg->mask) { rc_all = -1; break; }
                        memset(reg->mask, 255, (size_t)bw_l * (size_t)bh_l);
                    }
                    for (int y = 0; y < bh_l; y++) {
                        size_t roff = (size_t)(ly0 + y) * (size_t)uw;
                        uint8_t *mrow = reg->mask + (size_t)y * (size_t)bw_l;
                        for (int x = 0; x < bw_l; x++) {
                            size_t q = roff + (size_t)(lx0 + x);
                            int own_eff = ((fi[q] != 0u && enc_u[q] == 0u) || owner_map[q] == me);
                            int unowned_ink = (ink_u8[q] != 0u && excl_u[q] == 0u);
                            if (dil_tmp[q] && !own_eff && !unowned_ink && obox_u[q]) {
                                mrow[x] = 0u;
                            }
                        }
                    }
                }
            }
            free(own_k); free(other_ink); free(dil_tmp); free(seeds);
            free(filled_k); free(ext_u8); free(excl_u); free(enc_u); free(obox_u);
        }

        for (int idx = 0; idx < m; idx++) free(filled_masks[idx]);
        free(filled_masks); free(owner_map); free(valid_own);
        free(ink_u8); free(labels); free(bboxes); free(lboxes); free(areas);
        free(enclosed); free(fits); free(owner_lut);
    }

    free(adj); free(seen); free(stk); free(comp);
    return rc_all;
}

/* =========================================================================
 * Pass B: Gutter Footnote Reattribution
 * ========================================================================= */

static int kp_uf_find_int(int *parent, int a) {
    while (parent[a] != a) {
        parent[a] = parent[parent[a]];
        a = parent[a];
    }
    return a;
}

static int kp_find_pair_footnote_boxes(
    const uint8_t *g, int W, int H,
    const kp_wreg_t *u_reg, const kp_wreg_t *l_reg,
    double dpi_scale, int min_note_h, int max_note_h,
    int max_scan, int top_search, int min_fn_ink, int bleed_eps,
    int *out_y_bot, kp_ivec_t *out_boxes4
) {
    out_boxes4->len = 0;
    int ux0 = u_reg->x0, uy0 = u_reg->y0, ux1 = u_reg->x1, uy1 = u_reg->y1;
    int lx0 = l_reg->x0, ly0 = l_reg->y0, lx1 = l_reg->x1, ly1 = l_reg->y1;
    int ox0 = kp_max_i(ux0, lx0), ox1 = kp_min_i(ux1, lx1);
    int ow = ox1 - ox0;
    if (ow < 16) return 0;

    int u_top_lo = (ly0 < uy1) ? kp_max_i(uy0, ly0 - top_search) : kp_max_i(uy0, uy1 - top_search);
    int u_top_hi = (ly0 < uy1) ? kp_min_i(uy1, ly0) : uy1;
    if (u_top_hi <= u_top_lo) return 0;

    uint8_t *row_buf = (uint8_t *)malloc((size_t)kp_max_i(ow, lx1 - lx0));
    if (!row_buf) return -1;
    int uw = ux1 - ux0, lw = lx1 - lx0;

    int y_top = -1;
    for (int r = u_top_lo; r < u_top_hi; r++) {
        const uint8_t *grow = g + (size_t)r * (size_t)W + (size_t)ox0;
        const uint8_t *umr = u_reg->mask ? (u_reg->mask + (size_t)(r - uy0) * (size_t)uw + (size_t)(ox0 - ux0)) : NULL;
        for (int x = 0; x < ow; x++) {
            row_buf[x] = (grow[x] < KP_DARK_BORDER_THR && (!umr || umr[x] != 0u)) ? 1u : 0u;
        }
        if (kp_line_is_continuous_border_u8(row_buf, ow, 0.55)) y_top = r;
    }
    if (y_top < 0) { free(row_buf); return 0; }

    if (ly0 < uy1 && y_top == u_top_hi - 1) {
        int cont_hi = kp_min_i(uy1, y_top + 1 + kp_max_i(3, kp_round_half_even_d(4.0 * dpi_scale)));
        for (int r_y = y_top + 1; r_y < cont_hi; r_y++) {
            const uint8_t *grow = g + (size_t)r_y * (size_t)W + (size_t)ox0;
            const uint8_t *umr = u_reg->mask ? (u_reg->mask + (size_t)(r_y - uy0) * (size_t)uw + (size_t)(ox0 - ux0)) : NULL;
            for (int x = 0; x < ow; x++) {
                row_buf[x] = (grow[x] < KP_DARK_BORDER_THR && (!umr || umr[x] != 0u)) ? 1u : 0u;
            }
            if (kp_line_is_continuous_border_u8(row_buf, ow, 0.55)) y_top = r_y;
            else break;
        }
    }

    int min_bot_margin = kp_max_i(6, kp_round_half_even_d(10.0 * dpi_scale));
    int scan_lo = kp_max_i(ly0, y_top + 1);
    int scan_hi = kp_min_i(ly1 - min_bot_margin, scan_lo + max_scan);
    if (scan_hi <= scan_lo + min_note_h + 1) { free(row_buf); return 0; }

    int y_bot = -1;
    for (int r = scan_lo; r < scan_hi; r++) {
        const uint8_t *grow = g + (size_t)r * (size_t)W + (size_t)ox0;
        const uint8_t *lmr = l_reg->mask ? (l_reg->mask + (size_t)(r - ly0) * (size_t)lw + (size_t)(ox0 - lx0)) : NULL;
        for (int x = 0; x < ow; x++) {
            row_buf[x] = (grow[x] < KP_DARK_BORDER_THR && (!lmr || lmr[x] != 0u)) ? 1u : 0u;
        }
        if (kp_line_is_continuous_border_u8(row_buf, ow, 0.55)) {
            y_bot = r;
            break;
        }
    }
    if (y_bot < 0 || (y_bot - y_top - 1) < min_note_h + 2) { free(row_buf); return 0; }

    int gy0 = y_top + 1, gy1 = y_bot;
    int gh = gy1 - gy0;
    size_t spx = (size_t)gh * (size_t)lw;
    uint8_t *strip_ink = (uint8_t *)malloc(spx);
    int32_t *labels = (int32_t *)malloc(spx * sizeof(int32_t));
    const int k_max_bb = 4096;
    int *bboxes = (int *)malloc((size_t)k_max_bb * 5u * sizeof(int));
    if (!strip_ink || !labels || !bboxes) {
        free(row_buf); free(strip_ink); free(labels); free(bboxes);
        return -1;
    }
    for (int y = 0; y < gh; y++) {
        int abs_y = gy0 + y;
        const uint8_t *grow = g + (size_t)abs_y * (size_t)W + (size_t)lx0;
        const uint8_t *lmr = (l_reg->mask && abs_y >= ly0 && abs_y < ly1)
            ? (l_reg->mask + (size_t)(abs_y - ly0) * (size_t)lw) : NULL;
        uint8_t *drow = strip_ink + (size_t)y * (size_t)lw;
        for (int x = 0; x < lw; x++) {
            drow[x] = (grow[x] < KP_WHITE_CONTENT_THR && (!lmr || lmr[x] != 0u)) ? 1u : 0u;
        }
    }
    int total_cc = cc_label_u8(strip_ink, lw, gh, labels, bboxes, k_max_bb);
    free(labels);
    if (total_cc <= 0) {
        free(row_buf); free(strip_ink); free(bboxes);
        return (total_cc < 0) ? -1 : 0;
    }
    int n_bb = (total_cc < k_max_bb) ? total_cc : k_max_bb;

    int min_aa_h = kp_max_i(3, kp_round_half_even_d(3.0 * dpi_scale));
    int min_comp_area = kp_max_i(2, kp_round_half_even_d(2.0 * dpi_scale * dpi_scale));
    uint8_t *l_att = (uint8_t *)calloc((size_t)lw, 1u);
    int *fl = (int *)malloc((size_t)n_bb * 5u * sizeof(int));
    if (!l_att || !fl) {
        free(row_buf); free(strip_ink); free(bboxes); free(l_att); free(fl);
        return -1;
    }
    int nf = 0;
    for (int k = 0; k < n_bb; k++) {
        const int *b = bboxes + (size_t)k * 5u;
        int cx0 = b[0], cy0 = b[1], cx1 = b[2], cy1 = b[3], area = b[4];
        if (cy1 >= gh - 1 || cy0 == 0) {
            if ((cy1 - cy0) >= min_aa_h) memset(l_att + cx0, 1, (size_t)(cx1 - cx0));
        } else if ((cy1 - cy0) <= max_note_h && area >= min_comp_area) {
            memcpy(fl + (size_t)nf * 5u, b, 5u * sizeof(int));
            nf++;
        }
    }
    free(bboxes);
    if (nf == 0) {
        free(row_buf); free(strip_ink); free(l_att); free(fl);
        return 0;
    }

    int min_kern = kp_max_i(6, kp_round_half_even_d(10.0 * dpi_scale));
    int *parent = (int *)malloc((size_t)nf * sizeof(int));
    if (!parent) {
        free(row_buf); free(strip_ink); free(l_att); free(fl);
        return -1;
    }
    for (int i = 0; i < nf; i++) parent[i] = i;
    for (int a = 0; a < nf; a++) {
        const int *fa = fl + (size_t)a * 5u;
        int ha = fa[3] - fa[1];
        for (int b = a + 1; b < nf; b++) {
            const int *fb = fl + (size_t)b * 5u;
            int gap_x = kp_max_i(fa[0], fb[0]) - kp_min_i(fa[2], fb[2]);
            int kern = kp_max_i(min_kern, kp_round_half_even_d(1.1 * (double)kp_max_i(ha, fb[3] - fb[1])));
            if (gap_x <= kern) {
                int ra = kp_uf_find_int(parent, a), rb = kp_uf_find_int(parent, b);
                if (ra != rb) parent[rb] = ra;
            }
        }
    }

    int *root_map = (int *)malloc((size_t)nf * sizeof(int));
    int *gx0 = (int *)malloc((size_t)nf * sizeof(int));
    int *gy0_g = (int *)malloc((size_t)nf * sizeof(int));
    int *gx1 = (int *)malloc((size_t)nf * sizeof(int));
    int *gy1_g = (int *)malloc((size_t)nf * sizeof(int));
    int *gink = (int *)calloc((size_t)nf, sizeof(int));
    if (!root_map || !gx0 || !gy0_g || !gx1 || !gy1_g || !gink) {
        free(row_buf); free(strip_ink); free(l_att); free(fl); free(parent);
        free(root_map); free(gx0); free(gy0_g); free(gx1); free(gy1_g); free(gink);
        return -1;
    }
    for (int i = 0; i < nf; i++) root_map[i] = -1;
    int ng = 0;
    for (int i = 0; i < nf; i++) {
        int r = kp_uf_find_int(parent, i);
        if (root_map[r] < 0) {
            int gidx = ng++;
            root_map[r] = gidx;
            gx0[gidx] = fl[i * 5 + 0]; gy0_g[gidx] = fl[i * 5 + 1];
            gx1[gidx] = fl[i * 5 + 2]; gy1_g[gidx] = fl[i * 5 + 3];
            gink[gidx] = fl[i * 5 + 4];
        } else {
            int gidx = root_map[r];
            if (fl[i * 5 + 0] < gx0[gidx]) gx0[gidx] = fl[i * 5 + 0];
            if (fl[i * 5 + 1] < gy0_g[gidx]) gy0_g[gidx] = fl[i * 5 + 1];
            if (fl[i * 5 + 2] > gx1[gidx]) gx1[gidx] = fl[i * 5 + 2];
            if (fl[i * 5 + 3] > gy1_g[gidx]) gy1_g[gidx] = fl[i * 5 + 3];
            gink[gidx] += fl[i * 5 + 4];
        }
    }

    int h_sep = kp_max_i(6, kp_round_half_even_d(6.0 * dpi_scale));
    int min_fn_w = kp_max_i(10, kp_round_half_even_d(16.0 * dpi_scale));
    int own_delta = kp_max_i(2, kp_round_half_even_d(2.0 * dpi_scale));
    int eq_tol = kp_max_i(1, kp_round_half_even_d(1.5 * dpi_scale));
    int l_bleeds_bottom = (ly1 >= H - bleed_eps) && (uy0 > bleed_eps);
    int b_pad = kp_max_i(1, kp_round_half_even_d(dpi_scale));

    for (int gi = 0; gi < ng; gi++) {
        int fx0 = gx0[gi], fy0 = gy0_g[gi], fx1 = gx1[gi], fy1 = gy1_g[gi];
        int fw = fx1 - fx0, fh = fy1 - fy0;
        if (fh < min_note_h || fh > max_note_h) continue;
        if (fw < kp_max_i(min_fn_w, kp_round_half_even_d(1.8 * (double)fh)) || gink[gi] < min_fn_ink) continue;

        int ax0 = lx0 + fx0, ay0 = gy0 + fy0, ax1 = lx0 + fx1, ay1 = gy0 + fy1;
        double u_cov = (double)kp_max_i(0, kp_min_i(ux1, ax1) - kp_max_i(ux0, ax0)) / (double)kp_max_i(1, ax1 - ax0);
        if (u_cov < 0.72) continue;

        if (l_reg->mask) {
            int ly_lo = kp_max_i(ay0, ly0), ly_hi = kp_min_i(ay1, ly1);
            if (ly_hi <= ly_lo) continue;
            int any_s = 0;
            for (int y = ly_lo - gy0; y < ly_hi - gy0 && !any_s; y++) {
                const uint8_t *srow = strip_ink + (size_t)y * (size_t)lw;
                for (int x = fx0; x < fx1; x++) if (srow[x]) { any_s = 1; break; }
            }
            if (!any_s) continue;
        }
        int att_hit = 0;
        for (int x = kp_max_i(0, fx0 - h_sep); x < kp_min_i(lw, fx1 + h_sep); x++) {
            if (l_att[x]) { att_hit = 1; break; }
        }
        if (att_hit) continue;

        int ub0 = kp_max_i(0, y_bot - b_pad), ub1 = kp_min_i(H, y_bot + b_pad + 1);
        int has_ub = 0;
        for (int r = ub0; r < ub1 && !has_ub; r++) {
            const uint8_t *grow = g + (size_t)r * (size_t)W + (size_t)ax0;
            for (int x = 0; x < fw; x++) row_buf[x] = (grow[x] < KP_DARK_BORDER_THR) ? 1u : 0u;
            if (kp_line_is_continuous_border_u8(row_buf, fw, 0.75)) has_ub = 1;
        }
        if (!has_ub) continue;

        int gap_above = fy0, gap_below = gh - fy1;
        if (gap_above < 1 || gap_below < 1) continue;
        if (fw < 4) continue;
        int w_cnt = 0, tr_cnt = 0;
        for (int r = ay0; r < ay1; r++) {
            const uint8_t *grow = g + (size_t)r * (size_t)W;
            int prev = (grow[ax0] < KP_DARK_BORDER_THR);
            for (int x = ax0; x < ax1; x++) {
                if (grow[x] >= 225u) w_cnt++;
                if (x > ax0) {
                    int cur = (grow[x] < KP_DARK_BORDER_THR);
                    if (cur != prev) tr_cnt++;
                    prev = cur;
                }
            }
        }
        if ((double)w_cnt / (double)(fw * fh) < 0.28) continue;
        if ((double)tr_cnt / (double)(fh * (fw - 1)) < 0.04) continue;
        if (gap_below < gap_above - own_delta) continue;
        if (kp_abs_i(gap_above - gap_below) <= eq_tol && l_bleeds_bottom) continue;

        kp_ivec_push(out_boxes4, ax0);
        kp_ivec_push(out_boxes4, ay0);
        kp_ivec_push(out_boxes4, ax1);
        kp_ivec_push(out_boxes4, ay1);
    }

    free(row_buf); free(strip_ink); free(l_att); free(fl); free(parent);
    free(root_map); free(gx0); free(gy0_g); free(gx1); free(gy1_g); free(gink);
    if (out_boxes4->len > 0) {
        *out_y_bot = y_bot;
        return 1;
    }
    return 0;
}

static int kp_reattribute_footnotes_work(const uint8_t *g, int W, int H, int bg_val, kp_wreg_t *regs, int n) {
    if (bg_val != 255 || n < 2 || (double)H > (double)W * KP_WEBTOON_ASPECT_RATIO) return 0;

    double dpi_scale = kp_max_d(0.45, (double)kp_max_i(H, W) / KP_REF_PAGE_DIM);
    int max_gutter_gap = kp_max_i(8, kp_round_half_even_d(12.0 * dpi_scale));
    int min_panel_w = kp_max_i(20, kp_round_half_even_d(40.0 * dpi_scale));
    int min_note_h = kp_max_i(4, kp_round_half_even_d(5.0 * dpi_scale));
    int max_note_h = kp_max_i(14, kp_round_half_even_d(0.022 * (double)kp_max_i(H, W)));
    int max_scan = kp_max_i(20, kp_round_half_even_d(0.032 * (double)kp_max_i(H, W)));
    int top_search = kp_max_i(4, kp_round_half_even_d(8.0 * dpi_scale));
    int min_fn_ink = kp_max_i(10, kp_round_half_even_d(16.0 * dpi_scale * dpi_scale));
    int bleed_eps = kp_max_i(4, kp_round_half_even_d(0.005 * (double)H));
    int pad = kp_max_i(2, kp_round_half_even_d(2.0 * dpi_scale));
    int min_bot_margin = kp_max_i(6, kp_round_half_even_d(10.0 * dpi_scale));

    kp_ivec_t fn_boxes = {0};
    for (int i = 0; i < n; i++) {
        if (regs[i].poly_count > 0 || (regs[i].x1 - regs[i].x0) < min_panel_w) continue;
        for (int j = 0; j < n; j++) {
            if (i == j || regs[j].poly_count > 0) continue;
            int ux0 = regs[i].x0, uy0 = regs[i].y0, ux1 = regs[i].x1, uy1 = regs[i].y1;
            int lx0 = regs[j].x0, ly0 = regs[j].y0, lx1 = regs[j].x1, ly1 = regs[j].y1;
            int uw = ux1 - ux0, lw = lx1 - lx0;
            if (lw < min_panel_w || (ly0 - uy1) < -max_scan || (ly0 - uy1) > max_gutter_gap) continue;
            int ow = kp_min_i(ux1, lx1) - kp_max_i(ux0, lx0);
            if (ow < kp_max_i(min_panel_w, kp_round_half_even_d(0.35 * (double)kp_min_i(uw, lw)))) continue;

            int y_bot = 0;
            int found = kp_find_pair_footnote_boxes(
                g, W, H, &regs[i], &regs[j], dpi_scale, min_note_h, max_note_h,
                max_scan, top_search, min_fn_ink, bleed_eps, &y_bot, &fn_boxes
            );
            if (found < 0) { kp_ivec_free(&fn_boxes); return -1; }
            if (found == 0) continue;

            int n_fn = fn_boxes.len / 4;
            int min_fx0 = fn_boxes.data[0], max_fx1 = fn_boxes.data[2], max_fy1 = fn_boxes.data[3];
            for (int f = 1; f < n_fn; f++) {
                if (fn_boxes.data[f * 4 + 0] < min_fx0) min_fx0 = fn_boxes.data[f * 4 + 0];
                if (fn_boxes.data[f * 4 + 2] > max_fx1) max_fx1 = fn_boxes.data[f * 4 + 2];
                if (fn_boxes.data[f * 4 + 3] > max_fy1) max_fy1 = fn_boxes.data[f * 4 + 3];
            }

            /* 1) Extend U and paint transferred footnote boxes */
            int new_ux0 = kp_max_i(0, kp_min_i(ux0, min_fx0 - pad));
            int new_ux1 = kp_min_i(W, kp_max_i(ux1, max_fx1 + pad));
            int new_uy1 = kp_max_i(uy1, kp_min_i(y_bot, max_fy1 + pad));
            if (!(new_ux0 == ux0 && new_ux1 == ux1 && new_uy1 == uy1 && regs[i].mask == NULL)) {
                int u_bw = new_ux1 - new_ux0, u_bh = new_uy1 - uy0;
                uint8_t *u_keep = (uint8_t *)calloc((size_t)u_bw * (size_t)u_bh, 1u);
                if (!u_keep) { kp_ivec_free(&fn_boxes); return -1; }
                int ox_off = ux0 - new_ux0;
                int old_uw = ux1 - ux0, old_uh = uy1 - uy0;
                for (int y = 0; y < old_uh; y++) {
                    if (regs[i].mask) {
                        memcpy(u_keep + (size_t)y * (size_t)u_bw + (size_t)ox_off,
                               regs[i].mask + (size_t)y * (size_t)old_uw, (size_t)old_uw);
                    } else {
                        memset(u_keep + (size_t)y * (size_t)u_bw + (size_t)ox_off, 255, (size_t)old_uw);
                    }
                }
                for (int f = 0; f < n_fn; f++) {
                    int fx0 = fn_boxes.data[f * 4 + 0], fy0 = fn_boxes.data[f * 4 + 1];
                    int fx1 = fn_boxes.data[f * 4 + 2], fy1 = fn_boxes.data[f * 4 + 3];
                    int py0 = kp_max_i(0, fy0 - pad - uy0);
                    int py1 = kp_min_i(u_bh, kp_min_i(kp_max_i(0, y_bot - uy0), fy1 + pad - uy0));
                    int px0 = kp_max_i(0, fx0 - pad - new_ux0);
                    int px1 = kp_min_i(u_bw, fx1 + pad - new_ux0);
                    for (int y = py0; y < py1; y++) {
                        if (px1 > px0) memset(u_keep + (size_t)y * (size_t)u_bw + (size_t)px0, 255, (size_t)(px1 - px0));
                    }
                }
                free(regs[i].mask);
                regs[i].x0 = new_ux0; regs[i].x1 = new_ux1; regs[i].y1 = new_uy1;
                regs[i].mask = u_keep;
            }

            /* 2) Mask out transferred footnote boxes from L and trim top of L if empty above y_bot */
            int l_bw = lx1 - lx0, l_bh = ly1 - ly0;
            uint8_t *l_keep = regs[j].mask;
            if (!l_keep) {
                l_keep = (uint8_t *)malloc((size_t)l_bw * (size_t)l_bh);
                if (!l_keep) { kp_ivec_free(&fn_boxes); return -1; }
                memset(l_keep, 255, (size_t)l_bw * (size_t)l_bh);
                regs[j].mask = l_keep;
            }
            for (int f = 0; f < n_fn; f++) {
                int fx0 = fn_boxes.data[f * 4 + 0], fy0 = fn_boxes.data[f * 4 + 1];
                int fx1 = fn_boxes.data[f * 4 + 2], fy1 = fn_boxes.data[f * 4 + 3];
                int py0 = kp_max_i(0, fy0 - pad - ly0);
                int py1 = kp_min_i(l_bh, kp_min_i(kp_max_i(0, y_bot - ly0), fy1 + pad - ly0));
                int px0 = kp_max_i(0, fx0 - pad - lx0);
                int px1 = kp_min_i(l_bw, fx1 + pad - lx0);
                for (int y = py0; y < py1; y++) {
                    if (px1 > px0) memset(l_keep + (size_t)y * (size_t)l_bw + (size_t)px0, 0, (size_t)(px1 - px0));
                }
            }
            int rem_above = 0;
            for (int y = ly0; y < y_bot && !rem_above; y++) {
                const uint8_t *grow = g + (size_t)y * (size_t)W + (size_t)lx0;
                const uint8_t *mrow = l_keep + (size_t)(y - ly0) * (size_t)l_bw;
                for (int x = 0; x < l_bw; x++) {
                    if (grow[x] < KP_WHITE_CONTENT_THR && mrow[x] != 0u) { rem_above = 1; break; }
                }
            }
            if (!rem_above && y_bot < ly1 - min_bot_margin) {
                int new_bh = ly1 - y_bot;
                int any_zero = 0;
                size_t t_off = (size_t)(y_bot - ly0) * (size_t)l_bw;
                size_t new_sz = (size_t)new_bh * (size_t)l_bw;
                for (size_t q = 0; q < new_sz; q++) {
                    if (l_keep[t_off + q] == 0u) { any_zero = 1; break; }
                }
                if (any_zero) {
                    uint8_t *tm = (uint8_t *)malloc(new_sz);
                    if (!tm) { kp_ivec_free(&fn_boxes); return -1; }
                    memcpy(tm, l_keep + t_off, new_sz);
                    free(regs[j].mask);
                    regs[j].mask = tm;
                } else {
                    free(regs[j].mask);
                    regs[j].mask = NULL;
                }
                regs[j].y0 = y_bot;
            }

            /* 3) Mask transferred footnote boxes out of overlapping siblings */
            for (int ks = 0; ks < n; ks++) {
                if (ks == i || ks == j || regs[ks].poly_count > 0) continue;
                int sx0 = regs[ks].x0, sy0 = regs[ks].y0, sx1 = regs[ks].x1, sy1 = regs[ks].y1;
                int any_ov = 0;
                for (int f = 0; f < n_fn; f++) {
                    int fx0 = fn_boxes.data[f * 4 + 0], fy0 = fn_boxes.data[f * 4 + 1];
                    int fx1 = fn_boxes.data[f * 4 + 2], fy1 = fn_boxes.data[f * 4 + 3];
                    if (kp_min_i(sx1, fx1 + pad) > kp_max_i(sx0, fx0 - pad)
                        && kp_min_i(sy1, kp_min_i(y_bot, fy1 + pad)) > kp_max_i(sy0, fy0 - pad)) {
                        any_ov = 1;
                        break;
                    }
                }
                if (!any_ov) continue;
                int sbw = sx1 - sx0, sbh = sy1 - sy0;
                if (!regs[ks].mask) {
                    regs[ks].mask = (uint8_t *)malloc((size_t)sbw * (size_t)sbh);
                    if (!regs[ks].mask) { kp_ivec_free(&fn_boxes); return -1; }
                    memset(regs[ks].mask, 255, (size_t)sbw * (size_t)sbh);
                }
                for (int f = 0; f < n_fn; f++) {
                    int fx0 = fn_boxes.data[f * 4 + 0], fy0 = fn_boxes.data[f * 4 + 1];
                    int fx1 = fn_boxes.data[f * 4 + 2], fy1 = fn_boxes.data[f * 4 + 3];
                    if (kp_min_i(sx1, fx1 + pad) <= kp_max_i(sx0, fx0 - pad)
                        || kp_min_i(sy1, kp_min_i(y_bot, fy1 + pad)) <= kp_max_i(sy0, fy0 - pad)) {
                        continue;
                    }
                    int py0 = kp_max_i(0, fy0 - pad - sy0);
                    int py1 = kp_min_i(sbh, kp_min_i(kp_max_i(0, y_bot - sy0), fy1 + pad - sy0));
                    int px0 = kp_max_i(0, fx0 - pad - sx0);
                    int px1 = kp_min_i(sbw, fx1 + pad - sx0);
                    for (int y = py0; y < py1; y++) {
                        if (px1 > px0) memset(regs[ks].mask + (size_t)y * (size_t)sbw + (size_t)px0, 0, (size_t)(px1 - px0));
                    }
                }
            }
        }
    }
    kp_ivec_free(&fn_boxes);
    return 0;
}

/* =========================================================================
 * Pass C: Seam-Overhanging Compact Glyph Rescue (2-Panel & 3+ T-Junctions)
 * ========================================================================= */

typedef struct {
    int owner_idx;
    int tx0, ty0, tx1, ty1;
    uint8_t *xfer; /* (ty1-ty0) * (tx1-tx0) */
} kp_xfer_t;

static int kp_active_side_px(
    const kp_wreg_t *reg_s,
    const int32_t *labels, int sw, int sx0, int sy0, int32_t target_lbl,
    int rx0, int ry0, int rx1, int ry1
) {
    int ix0 = kp_max_i(rx0, reg_s->x0), iy0 = kp_max_i(ry0, reg_s->y0);
    int ix1 = kp_min_i(rx1, reg_s->x1), iy1 = kp_min_i(ry1, reg_s->y1);
    if (ix1 <= ix0 || iy1 <= iy0) return 0;
    int rbw = reg_s->x1 - reg_s->x0;
    int cnt = 0;
    for (int y = iy0; y < iy1; y++) {
        const int32_t *lrow = labels + (size_t)(y - sy0) * (size_t)sw;
        const uint8_t *mrow = reg_s->mask ? (reg_s->mask + (size_t)(y - reg_s->y0) * (size_t)rbw) : NULL;
        for (int x = ix0; x < ix1; x++) {
            if (lrow[x - sx0] == target_lbl && (!mrow || mrow[x - reg_s->x0] != 0u)) cnt++;
        }
    }
    return cnt;
}

static int kp_rescue_glyphs_work(const uint8_t *g, int W, int H, int bg_val, int rtl_mode, kp_wreg_t *regs, int n) {
    if (bg_val != 255 || n < 2 || (double)H > (double)W * KP_WEBTOON_ASPECT_RATIO) return 0;

    int short_d = kp_min_i(H, W);
    int max_dim = kp_max_i(14, kp_round_half_even_d(0.055 * (double)short_d));
    int min_dim = kp_max_i(4, kp_round_half_even_d(0.005 * (double)short_d));
    int band_half = kp_min_i(max_dim + 4, 40);
    int max_overhang = kp_min_i(max_dim, 28);
    int pad = 2;
    int thin_h_lim = kp_max_i(4, kp_round_half_even_d(0.004 * (double)short_d));

    int *orig = (int *)malloc((size_t)n * 4u * sizeof(int));
    int *ov_panels = (int *)malloc((size_t)n * sizeof(int));
    int *act_ids = (int *)malloc((size_t)n * sizeof(int));
    int *act_cnts = (int *)malloc((size_t)n * sizeof(int));
    if (!orig || !ov_panels || !act_ids || !act_cnts) {
        free(orig); free(ov_panels); free(act_ids); free(act_cnts);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        orig[i * 4 + 0] = regs[i].x0; orig[i * 4 + 1] = regs[i].y0;
        orig[i * 4 + 2] = regs[i].x1; orig[i * 4 + 3] = regs[i].y1;
    }

    int rc_all = 0;
    for (int i = 0; i < n && rc_all == 0; i++) {
        if (regs[i].poly_count > 0) continue;
        for (int j = i + 1; j < n && rc_all == 0; j++) {
            if (regs[j].poly_count > 0) continue;
            int ax0 = orig[i * 4 + 0], ay0 = orig[i * 4 + 1], ax1 = orig[i * 4 + 2], ay1 = orig[i * 4 + 3];
            int bx0 = orig[j * 4 + 0], by0 = orig[j * 4 + 1], bx1 = orig[j * 4 + 2], by1 = orig[j * 4 + 3];

            int seam_axis = -1, lo_end = 0, hi_start = 0, lo_idx = i, hi_idx = j, ov0 = 0, ov1 = 0;
            int min_ov_len = kp_max_i(24, max_dim);
            if (kp_abs_i(ax1 - bx0) <= 4 && kp_min_i(ay1, by1) - kp_max_i(ay0, by0) >= min_ov_len) {
                seam_axis = 1; lo_end = ax1; hi_start = bx0; lo_idx = i; hi_idx = j;
                ov0 = kp_max_i(ay0, by0); ov1 = kp_min_i(ay1, by1);
            } else if (kp_abs_i(bx1 - ax0) <= 4 && kp_min_i(ay1, by1) - kp_max_i(ay0, by0) >= min_ov_len) {
                seam_axis = 1; lo_end = bx1; hi_start = ax0; lo_idx = j; hi_idx = i;
                ov0 = kp_max_i(ay0, by0); ov1 = kp_min_i(ay1, by1);
            } else if (kp_abs_i(ay1 - by0) <= 4 && kp_min_i(ax1, bx1) - kp_max_i(ax0, bx0) >= min_ov_len) {
                seam_axis = 0; lo_end = ay1; hi_start = by0; lo_idx = i; hi_idx = j;
                ov0 = kp_max_i(ax0, bx0); ov1 = kp_min_i(ax1, bx1);
            } else if (kp_abs_i(by1 - ay0) <= 4 && kp_min_i(ax1, bx1) - kp_max_i(ax0, bx0) >= min_ov_len) {
                seam_axis = 0; lo_end = by1; hi_start = ay0; lo_idx = j; hi_idx = i;
                ov0 = kp_max_i(ax0, bx0); ov1 = kp_min_i(ax1, bx1);
            }
            if (seam_axis < 0) continue;

            int seam_lo = kp_min_i(lo_end, hi_start), seam_hi = kp_max_i(lo_end, hi_start);
            int sx0, sy0, sx1, sy1;
            if (seam_axis == 1) {
                sx0 = kp_max_i(0, seam_lo - band_half); sy0 = kp_max_i(0, ov0 - max_overhang);
                sx1 = kp_min_i(W, seam_hi + band_half); sy1 = kp_min_i(H, ov1 + max_overhang);
            } else {
                sx0 = kp_max_i(0, ov0 - max_overhang); sy0 = kp_max_i(0, seam_lo - band_half);
                sx1 = kp_min_i(W, ov1 + max_overhang); sy1 = kp_min_i(H, seam_hi + band_half);
            }
            int sw = sx1 - sx0, sh = sy1 - sy0;
            if (sw < 6 || sh < 6) continue;

            size_t spx = (size_t)sw * (size_t)sh;
            uint8_t *dark = (uint8_t *)malloc(spx);
            int32_t *labels = (int32_t *)malloc(spx * sizeof(int32_t));
            const int k_max_bb = 4096;
            int *bboxes = (int *)malloc((size_t)k_max_bb * 5u * sizeof(int));
            if (!dark || !labels || !bboxes) {
                free(dark); free(labels); free(bboxes);
                rc_all = -1;
                break;
            }
            for (int y = 0; y < sh; y++) {
                const uint8_t *grow = g + (size_t)(sy0 + y) * (size_t)W + (size_t)sx0;
                uint8_t *drow = dark + (size_t)y * (size_t)sw;
                for (int x = 0; x < sw; x++) drow[x] = (grow[x] < 145u) ? 1u : 0u;
            }
            int tot = cc_label_u8(dark, sw, sh, labels, bboxes, k_max_bb);
            free(dark);
            if (tot <= 0) {
                free(labels); free(bboxes);
                continue;
            }
            int n_bb = (tot < k_max_bb) ? tot : k_max_bb;

            kp_xfer_t *xfers = NULL;
            int n_xf = 0, cap_xf = 0;

            for (int k_cc = 0; k_cc < n_bb; k_cc++) {
                const int *bb = bboxes + (size_t)k_cc * 5u;
                int cx0 = bb[0], cy0 = bb[1], cx1 = bb[2], cy1 = bb[3], px = bb[4];
                int cw = cx1 - cx0, ch = cy1 - cy0;
                if (px < 8 || kp_max_i(cw, ch) < min_dim || kp_max_i(cw, ch) > max_dim) continue;
                if (ch <= thin_h_lim && cw >= 3 * ch) continue;
                double aspect = (double)kp_max_i(cw, ch) / (double)kp_max_i(1, kp_min_i(cw, ch));
                double fill = (double)px / (double)kp_max_i(1, cw * ch);
                if (aspect > 4.5 || fill < 0.14 || fill > 0.90) continue;

                int gx0 = sx0 + cx0, gy0 = sy0 + cy0, gx1 = sx0 + cx1, gy1 = sy0 + cy1;
                if (seam_axis == 1) {
                    if (!(gx0 < lo_end && gx1 > hi_start && gy1 > ov0 && gy0 < ov1)) continue;
                } else {
                    if (!(gy0 < lo_end && gy1 > hi_start && gx1 > ov0 && gx0 < ov1)) continue;
                }

                int32_t lbl_id = (int32_t)(k_cc + 1);
                int n_ovp = 0;
                for (int kp = 0; kp < n; kp++) {
                    if (regs[kp].poly_count > 0) continue;
                    const int *ob = orig + (size_t)kp * 4u;
                    if (kp_min_i(ob[2], gx1) > kp_max_i(ob[0], gx0)
                        && kp_min_i(ob[3], gy1) > kp_max_i(ob[1], gy0)) {
                        ov_panels[n_ovp++] = kp;
                    }
                }

                int owner_idx = -1;
                if (n_ovp >= 3) {
                    int n_act = 0, tot_act = 0, max_cnt = 0;
                    for (int pi = 0; pi < n_ovp; pi++) {
                        int kp = ov_panels[pi];
                        int cnt = kp_active_side_px(&regs[kp], labels, sw, sx0, sy0, lbl_id, gx0, gy0, gx1, gy1);
                        if (cnt > 0) {
                            act_ids[n_act] = kp;
                            act_cnts[n_act] = cnt;
                            n_act++;
                            tot_act += cnt;
                            if (cnt > max_cnt) max_cnt = cnt;
                        }
                    }
                    if (n_act < 2) continue;
                    if ((tot_act - max_cnt) < kp_max_i(3, kp_round_half_even_d(0.18 * (double)tot_act))) continue;
                    int pp_y0 = kp_max_i(0, gy0 - 3), pp_y1 = kp_min_i(H, gy1 + 3);
                    int pp_x0 = kp_max_i(0, gx0 - 3), pp_x1 = kp_min_i(W, gx1 + 3);
                    if (kp_patch_frac_ge(g, W, pp_y0, pp_y1, pp_x0, pp_x1, KP_WHITE_CONTENT_THR) < 0.35) continue;

                    int n_win = 0, single_w = -1;
                    for (int ai = 0; ai < n_act; ai++) {
                        if (act_cnts[ai] == max_cnt) { single_w = act_ids[ai]; n_win++; }
                    }
                    if (n_win == 1) {
                        owner_idx = single_w;
                    } else if (rtl_mode >= 0) {
                        int best_k = -1, best_k0 = 0, best_k1 = 0, tie_cnt = 0;
                        for (int ai = 0; ai < n_act; ai++) {
                            if (act_cnts[ai] != max_cnt) continue;
                            int kp = act_ids[ai];
                            const int *bp = orig + (size_t)kp * 4u;
                            int cx_p = bp[0] + bp[2];
                            int k0 = rtl_mode ? -cx_p : cx_p;
                            int k1 = bp[1] + bp[3];
                            if (best_k < 0 || k0 < best_k0 || (k0 == best_k0 && k1 < best_k1)) {
                                best_k = kp; best_k0 = k0; best_k1 = k1; tie_cnt = 1;
                            } else if (k0 == best_k0 && k1 == best_k1) {
                                tie_cnt++;
                            }
                        }
                        if (tie_cnt != 1) continue;
                        owner_idx = best_k;
                    } else {
                        continue;
                    }
                } else {
                    int lo_px, hi_px;
                    if (seam_axis == 1) {
                        int lo_cut = kp_clamp_i(lo_end - gx0, 0, cw);
                        int hi_cut = kp_clamp_i(hi_start - gx0, 0, cw);
                        lo_px = kp_active_side_px(&regs[lo_idx], labels, sw, sx0, sy0, lbl_id, gx0, gy0, gx0 + lo_cut, gy1);
                        hi_px = kp_active_side_px(&regs[hi_idx], labels, sw, sx0, sy0, lbl_id, gx0 + hi_cut, gy0, gx1, gy1);
                    } else {
                        int lo_cut = kp_clamp_i(lo_end - gy0, 0, ch);
                        int hi_cut = kp_clamp_i(hi_start - gy0, 0, ch);
                        lo_px = kp_active_side_px(&regs[lo_idx], labels, sw, sx0, sy0, lbl_id, gx0, gy0, gx1, gy0 + lo_cut);
                        hi_px = kp_active_side_px(&regs[hi_idx], labels, sw, sx0, sy0, lbl_id, gx0, gy0 + hi_cut, gx1, gy1);
                    }
                    int side_tot = lo_px + hi_px;
                    if (side_tot <= 0 || kp_min_i(lo_px, hi_px) < kp_max_i(3, kp_round_half_even_d(0.18 * (double)side_tot))) {
                        continue;
                    }
                    int pp_y0 = kp_max_i(0, gy0 - 3), pp_y1 = kp_min_i(H, gy1 + 3);
                    int pp_x0 = kp_max_i(0, gx0 - 3), pp_x1 = kp_min_i(W, gx1 + 3);
                    if (kp_patch_frac_ge(g, W, pp_y0, pp_y1, pp_x0, pp_x1, KP_WHITE_CONTENT_THR) < 0.35) continue;

                    if (lo_px > hi_px) owner_idx = lo_idx;
                    else if (hi_px > lo_px) owner_idx = hi_idx;
                    else if (seam_axis == 1 && rtl_mode >= 0) owner_idx = rtl_mode ? hi_idx : lo_idx;
                    else continue;
                }

                const int *ob = orig + (size_t)owner_idx * 4u;
                int ov_amt = kp_max_i(kp_max_i(ob[0] - gx0, gx1 - ob[2]), kp_max_i(ob[1] - gy0, gy1 - ob[3]));
                if (ov_amt > max_overhang) continue;

                int lx0_p = kp_max_i(0, cx0 - pad), ly0_p = kp_max_i(0, cy0 - pad);
                int lx1_p = kp_min_i(sw, cx1 + pad), ly1_p = kp_min_i(sh, cy1 + pad);
                int pw_x = lx1_p - lx0_p, ph_x = ly1_p - ly0_p;
                if (pw_x <= 0 || ph_x <= 0) continue;

                size_t xsz = (size_t)pw_x * (size_t)ph_x;
                uint8_t *cc_u8 = (uint8_t *)malloc(xsz);
                uint8_t *dil_x = (uint8_t *)malloc(xsz);
                if (!cc_u8 || !dil_x) { free(cc_u8); free(dil_x); rc_all = -1; break; }
                for (int y = 0; y < ph_x; y++) {
                    const int32_t *lrow = labels + (size_t)(ly0_p + y) * (size_t)sw + (size_t)lx0_p;
                    uint8_t *crow = cc_u8 + (size_t)y * (size_t)pw_x;
                    for (int x = 0; x < pw_x; x++) crow[x] = (lrow[x] == lbl_id) ? 1u : 0u;
                }
                int drc = dilate_u8_c(cc_u8, dil_x, pw_x, ph_x, pad);
                free(cc_u8);
                if (drc != 0) { free(dil_x); rc_all = -1; break; }
                int any_xf = 0;
                for (int y = 0; y < ph_x; y++) {
                    const int32_t *lrow = labels + (size_t)(ly0_p + y) * (size_t)sw + (size_t)lx0_p;
                    uint8_t *xrow = dil_x + (size_t)y * (size_t)pw_x;
                    for (int x = 0; x < pw_x; x++) {
                        int other_cc = (lrow[x] > 0 && lrow[x] != lbl_id);
                        xrow[x] = (xrow[x] != 0u && !other_cc) ? 1u : 0u;
                        if (xrow[x]) any_xf = 1;
                    }
                }
                if (!any_xf) { free(dil_x); continue; }
                if (n_xf >= cap_xf) {
                    int ncap = (cap_xf > 0) ? (cap_xf * 2) : 16;
                    kp_xfer_t *nx = (kp_xfer_t *)realloc(xfers, (size_t)ncap * sizeof(kp_xfer_t));
                    if (!nx) { free(dil_x); rc_all = -1; break; }
                    xfers = nx;
                    cap_xf = ncap;
                }
                xfers[n_xf].owner_idx = owner_idx;
                xfers[n_xf].tx0 = sx0 + lx0_p; xfers[n_xf].ty0 = sy0 + ly0_p;
                xfers[n_xf].tx1 = sx0 + lx1_p; xfers[n_xf].ty1 = sy0 + ly1_p;
                xfers[n_xf].xfer = dil_x;
                n_xf++;
            }
            free(labels);
            free(bboxes);

            for (int t = 0; t < n_xf && rc_all == 0; t++) {
                int oidx = xfers[t].owner_idx;
                int tx0 = xfers[t].tx0, ty0 = xfers[t].ty0, tx1 = xfers[t].tx1, ty1 = xfers[t].ty1;
                int tw_x = tx1 - tx0, th_x = ty1 - ty0;
                const uint8_t *xm = xfers[t].xfer;

                kp_wreg_t *oreg = &regs[oidx];
                int ox0 = oreg->x0, oy0 = oreg->y0, ox1 = oreg->x1, oy1 = oreg->y1;
                int ex0 = kp_min_i(ox0, tx0), ey0 = kp_min_i(oy0, ty0);
                int ex1 = kp_max_i(ox1, tx1), ey1 = kp_max_i(oy1, ty1);
                int ew = ex1 - ex0, eh = ey1 - ey0;
                uint8_t *o_keep = (uint8_t *)calloc((size_t)ew * (size_t)eh, 1u);
                if (!o_keep) { rc_all = -1; break; }
                int dx_o = ox0 - ex0, dy_o = oy0 - ey0;
                int old_ow = ox1 - ox0, old_oh = oy1 - oy0;
                for (int y = 0; y < old_oh; y++) {
                    uint8_t *dst = o_keep + (size_t)(dy_o + y) * (size_t)ew + (size_t)dx_o;
                    if (oreg->mask) memcpy(dst, oreg->mask + (size_t)y * (size_t)old_ow, (size_t)old_ow);
                    else memset(dst, 255, (size_t)old_ow);
                }
                for (int y = 0; y < th_x; y++) {
                    uint8_t *dst = o_keep + (size_t)(ty0 - ey0 + y) * (size_t)ew + (size_t)(tx0 - ex0);
                    const uint8_t *xrow = xm + (size_t)y * (size_t)tw_x;
                    for (int x = 0; x < tw_x; x++) if (xrow[x]) dst[x] = 255u;
                }
                free(oreg->mask);
                oreg->x0 = ex0; oreg->y0 = ey0; oreg->x1 = ex1; oreg->y1 = ey1;
                oreg->mask = o_keep;

                /* Broadcast-mask transferred CC pixels out of donor AND all overlapping siblings */
                for (int ko = 0; ko < n; ko++) {
                    if (ko == oidx || regs[ko].poly_count > 0) continue;
                    kp_wreg_t *kreg = &regs[ko];
                    int kx0 = kreg->x0, ky0 = kreg->y0, kx1 = kreg->x1, ky1 = kreg->y1;
                    int ix0 = kp_max_i(kx0, tx0), iy0 = kp_max_i(ky0, ty0);
                    int ix1 = kp_min_i(kx1, tx1), iy1 = kp_min_i(ky1, ty1);
                    if (ix1 <= ix0 || iy1 <= iy0) continue;
                    int any_sub = 0;
                    for (int y = iy0; y < iy1 && !any_sub; y++) {
                        const uint8_t *xrow = xm + (size_t)(y - ty0) * (size_t)tw_x;
                        for (int x = ix0; x < ix1; x++) if (xrow[x - tx0]) { any_sub = 1; break; }
                    }
                    if (!any_sub) continue;
                    int kw = kx1 - kx0, kh = ky1 - ky0;
                    if (!kreg->mask) {
                        kreg->mask = (uint8_t *)malloc((size_t)kw * (size_t)kh);
                        if (!kreg->mask) { rc_all = -1; break; }
                        memset(kreg->mask, 255, (size_t)kw * (size_t)kh);
                    }
                    for (int y = iy0; y < iy1; y++) {
                        const uint8_t *xrow = xm + (size_t)(y - ty0) * (size_t)tw_x;
                        uint8_t *krow = kreg->mask + (size_t)(y - ky0) * (size_t)kw;
                        for (int x = ix0; x < ix1; x++) if (xrow[x - tx0]) krow[x - kx0] = 0u;
                    }
                }
            }
            for (int t = 0; t < n_xf; t++) free(xfers[t].xfer);
            free(xfers);
        }
    }

    free(orig); free(ov_panels); free(act_ids); free(act_cnts);
    return rc_all;
}

/* =========================================================================
 * Public Stage & Combined Region Masking Entrypoints
 * ========================================================================= */

KP_API int kp_apply_overlap_exclusion_masks_u8(
    const uint8_t *g, int w, int h, int bg_val,
    const kp_region_list_t *in_list, kp_region_list_t *out_list
) {
    if (!out_list) return -1;
    memset(out_list, 0, sizeof(*out_list));
    if (!g || !in_list || !valid_dims(w, h)) return -1;
    kp_wreg_t *work = NULL;
    int n = 0;
    if (kp_wreg_from_list(in_list, w, h, &work, &n) != 0) return -1;
    int rc = kp_apply_overlap_work(g, w, h, bg_val, work, n);
    if (rc == 0) rc = kp_wreg_to_list(work, n, out_list);
    kp_wreg_array_free(work, n);
    return rc;
}

KP_API int kp_reattribute_gutter_footnotes_u8(
    const uint8_t *g, int w, int h, int bg_val,
    const kp_region_list_t *in_list, kp_region_list_t *out_list
) {
    if (!out_list) return -1;
    memset(out_list, 0, sizeof(*out_list));
    if (!g || !in_list || !valid_dims(w, h)) return -1;
    kp_wreg_t *work = NULL;
    int n = 0;
    if (kp_wreg_from_list(in_list, w, h, &work, &n) != 0) return -1;
    int rc = kp_reattribute_footnotes_work(g, w, h, bg_val, work, n);
    if (rc == 0) rc = kp_wreg_to_list(work, n, out_list);
    kp_wreg_array_free(work, n);
    return rc;
}

KP_API int kp_rescue_seam_overhanging_glyphs_u8(
    const uint8_t *g, int w, int h, int bg_val, int rtl_mode,
    const kp_region_list_t *in_list, kp_region_list_t *out_list
) {
    if (!out_list) return -1;
    memset(out_list, 0, sizeof(*out_list));
    if (!g || !in_list || !valid_dims(w, h)) return -1;
    kp_wreg_t *work = NULL;
    int n = 0;
    if (kp_wreg_from_list(in_list, w, h, &work, &n) != 0) return -1;
    int rc = kp_rescue_glyphs_work(g, w, h, bg_val, rtl_mode, work, n);
    if (rc == 0) rc = kp_wreg_to_list(work, n, out_list);
    kp_wreg_array_free(work, n);
    return rc;
}

KP_API int kp_postprocess_regions_u8(
    const uint8_t *g, int w, int h, int bg_val, int rtl_mode,
    const kp_region_list_t *in_list, kp_region_list_t *out_list
) {
    if (!out_list) return -1;
    memset(out_list, 0, sizeof(*out_list));
    if (!g || !in_list || !valid_dims(w, h)) return -1;
    kp_wreg_t *work = NULL;
    int n = 0;
    if (kp_wreg_from_list(in_list, w, h, &work, &n) != 0) return -1;
    int rc = kp_apply_overlap_work(g, w, h, bg_val, work, n);
    if (rc == 0) rc = kp_reattribute_footnotes_work(g, w, h, bg_val, work, n);
    if (rc == 0) rc = kp_rescue_glyphs_work(g, w, h, bg_val, rtl_mode, work, n);
    if (rc == 0) rc = kp_wreg_to_list(work, n, out_list);
    kp_wreg_array_free(work, n);
    return rc;
}
