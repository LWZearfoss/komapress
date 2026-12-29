/* =========================================================================
 * Komapress L3a: Exact-D1 Meijster L2^2 EDT & Atomic Quotient Contraction
 *
 * Contracts speech balloons, text/SFX clusters (with exact int32 Meijster
 * Euclidean morphological opening + straight-border peeling), compact margin
 * glyphs, and unpredicted outlined cross-seam SFX into indivisible supernodes.
 * ========================================================================= */

#include "kp_seg_internal.h"

/* Exact-D1 canonical comparator for boxes (flips X under mirror + rtl toggle). */
int kp_seg_box_less_d1(kp_sbox_t a, int ca, kp_sbox_t b, int cb, int w, int rtl) {
    if (ca != cb) return ca > cb;
    int64_t aa = (int64_t)(a.x1 - a.x0) * (int64_t)(a.y1 - a.y0);
    int64_t ba = (int64_t)(b.x1 - b.x0) * (int64_t)(b.y1 - b.y0);
    if (aa != ba) return aa > ba;
    if (a.y0 != b.y0) return a.y0 < b.y0;
    if (a.y1 != b.y1) return a.y1 < b.y1;
    int ax0 = rtl ? (w - a.x1) : a.x0;
    int bx0 = rtl ? (w - b.x1) : b.x0;
    if (ax0 != bx0) return ax0 < bx0;
    int ax1 = rtl ? (w - a.x0) : a.x1;
    int bx1 = rtl ? (w - b.x0) : b.x1;
    return ax1 < bx1;
}


int *kp_seg_cc_label_dyn(
    const uint8_t *mask, int w, int h, int32_t *lbls, int init_cap, int max_cap, int *out_n
) {
    *out_n = 0;
    int cap = kp_max_i(16, init_cap);
    int *boxes = (int *)kp_malloc_n((size_t)cap * 5u, sizeof(int));
    if (!boxes) return NULL;
    int tot = cc_label_u8(mask, w, h, lbls, boxes, cap);
    if (tot < 0) { free(boxes); return NULL; }
    if (tot > cap) {
        int new_cap = kp_min_i(tot, max_cap);
        int *nb = (int *)kp_malloc_n((size_t)new_cap * 5u, sizeof(int));
        if (!nb) { *out_n = cap; return boxes; }
        free(boxes);
        boxes = nb;
        tot = cc_label_u8(mask, w, h, lbls, boxes, new_cap);
        if (tot < 0) { free(boxes); return NULL; }
        *out_n = kp_min_i(tot, new_cap);
        return boxes;
    }
    *out_n = tot;
    return boxes;
}


/* Exact-D1 2-Pass Squared Euclidean Distance Transform (Meijster 2000, O(W*H) int32):
 * Computes `out_d2[y*w + x] = min_{u,v : mask[v*w+u] == 0} ((x - u)^2 + (y - v)^2)`.
 * Every pixel with `mask == 0` gets `0`; pixels with `mask != 0` get exact squared Euclidean
 * distance to the nearest zero pixel (capped at `(w + h)^2`). Strictly 0-ULP D1 symmetric! */
static inline int64_t kp_seg_floor_div_i64(int64_t num, int64_t den) {
    return (num >= 0) ? (num / den) : -(((-num) + den - 1) / den);
}

int kp_seg_edt2_u8(const uint8_t *mask, int w, int h, int32_t *out_d2) {
    if (!valid_dims(w, h) || !mask || !out_d2) return -1;
    int32_t inf_1d = kp_min_i(w + h + 1, 46340);
    int *s_stk = (int *)kp_malloc_n((size_t)w, sizeof(int));
    int *t_stk = (int *)kp_malloc_n((size_t)w, sizeof(int));
    int32_t *row_g2 = (int32_t *)kp_malloc_n((size_t)w, sizeof(int32_t));
    if (!s_stk || !t_stk || !row_g2) {
        free(s_stk); free(t_stk); free(row_g2);
        return -1;
    }
    /* Pass 1: exact 1D vertical distance along each column (stored squared in `out_d2`) */
    for (int x = 0; x < w; x++) {
        int32_t d = mask[x] ? inf_1d : 0;
        out_d2[x] = d;
        for (int y = 1; y < h; y++) {
            size_t idx = (size_t)y * (size_t)w + (size_t)x;
            d = mask[idx] ? ((d < inf_1d) ? (d + 1) : inf_1d) : 0;
            out_d2[idx] = d;
        }
        for (int y = h - 2; y >= 0; y--) {
            size_t idx = (size_t)y * (size_t)w + (size_t)x;
            int32_t dn = out_d2[idx + (size_t)w] + 1;
            if (dn < out_d2[idx]) out_d2[idx] = dn;
        }
        for (int y = 0; y < h; y++) {
            size_t idx = (size_t)y * (size_t)w + (size_t)x;
            int64_t dv = (int64_t)out_d2[idx];
            int64_t sq = dv * dv;
            out_d2[idx] = (sq > 2147483647LL) ? 2147483647 : (int32_t)sq;
        }
    }
    /* Pass 2: exact 1D lower envelope of parabolas f_u(x) = (x - u)^2 + g2[u] per row */
    for (int y = 0; y < h; y++) {
        int32_t *dr = out_d2 + (size_t)y * (size_t)w;
        memcpy(row_g2, dr, (size_t)w * sizeof(int32_t));
        int q = 0;
        s_stk[0] = 0;
        t_stk[0] = 0;
        for (int u = 1; u < w; u++) {
            while (q >= 0) {
                int su = s_stk[q];
                int64_t tq = (int64_t)t_stk[q];
                int64_t f_old = (tq - (int64_t)su) * (tq - (int64_t)su) + (int64_t)row_g2[su];
                int64_t f_new = (tq - (int64_t)u) * (tq - (int64_t)u) + (int64_t)row_g2[u];
                if (f_old > f_new) q--;
                else break;
            }
            if (q < 0) {
                q = 0;
                s_stk[0] = u;
                t_stk[0] = 0;
            } else {
                int su = s_stk[q];
                int64_t num = (int64_t)u * (int64_t)u - (int64_t)su * (int64_t)su
                            + (int64_t)row_g2[u] - (int64_t)row_g2[su];
                int64_t den = 2LL * (int64_t)(u - su);
                int64_t sep = 1 + kp_seg_floor_div_i64(num, den);
                if (sep < (int64_t)w) {
                    q++;
                    s_stk[q] = u;
                    t_stk[q] = (int)sep;
                }
            }
        }
        for (int x = w - 1; x >= 0; x--) {
            while (q > 0 && x < t_stk[q]) q--;
            int su = s_stk[q];
            int64_t dx = (int64_t)(x - su);
            int64_t val = dx * dx + (int64_t)row_g2[su];
            dr[x] = (val > 2147483647LL) ? 2147483647 : (int32_t)val;
        }
    }
    free(s_stk); free(t_stk); free(row_g2);
    return 0;
}

int kp_seg_contract_atoms(
    const uint8_t *g_eff, const uint8_t *ink, int is_dark, int w, int h, int rtl,
    const kp_spmask_t *p_arr, int K,
    const uint8_t *balloon_masks, const float *balloon_confs, int n_balloons,
    const int *text_boxes_xyxy, int n_text_boxes,
    int mask_w, int mask_h,
    kp_resample_plan_t *rplan,
    int32_t *atom_id,     /* out: W*H, 0=none, 1..n_atoms = supernode ID */
    uint8_t *atom_kind,   /* out: max_atoms, 1=balloon, 2=text/sfx, 3=glyph */
    int max_atoms,
    int *out_n_atoms,
    int32_t *scratch_i32,
    uint8_t *scratch_u8_a,
    uint8_t *scratch_u8_b
) {
    size_t np = (size_t)w * (size_t)h;
    int64_t page_area = (int64_t)np;
    int n_atoms = 0;

    /* 3A. Neural Speech-Balloon Supernodes (exact-D1 canonical order, ROI-cropped 0-ULP resample) */
    if (n_balloons > 0 && balloon_masks && balloon_confs && mask_w > 0 && mask_h > 0 && rplan) {
        kp_sbmask_t b_arr[KP_SEG_MAX_BALLOONS];
        memset(b_arr, 0, sizeof(b_arr));
        int nb_use = 0;
        uint8_t *bm_roi = NULL;
        size_t bm_roi_cap = 0u;

        for (int i = 0; i < n_balloons; i++) {
            const uint8_t *bsrc = balloon_masks + (size_t)i * (size_t)mask_w * (size_t)mask_h;
            int dx0 = 0, dy0 = 0, dx1 = 0, dy1 = 0;
            int rrc = kp_resample_mask_roi_u8(rplan, bsrc, &dx0, &dy0, &dx1, &dy1, &bm_roi, &bm_roi_cap, NULL);
            if (rrc <= 0) continue;
            int dw_r = dx1 - dx0, dh_r = dy1 - dy0;
            int bx0 = w, by0 = h, bx1 = -1, by1 = -1;
            int64_t core_area = 0;
            for (int ly = 0; ly < dh_r; ly++) {
                const uint8_t *br = bm_roi + (size_t)ly * (size_t)dw_r;
                int gy = dy0 + ly;
                for (int lx = 0; lx < dw_r; lx++) {
                    if (br[lx] >= 128u) {
                        int gx = dx0 + lx;
                        core_area++;
                        if (gx < bx0) bx0 = gx;
                        if (gx > bx1) bx1 = gx;
                        if (gy < by0) by0 = gy;
                        if (gy > by1) by1 = gy;
                    }
                }
            }
            if (core_area < 32 || bx1 < bx0 || by1 < by0) continue;
            bx1++; by1++;
            int rx0 = kp_max_i(0, bx0 - 4), ry0 = kp_max_i(0, by0 - 4);
            int rx1 = kp_min_i(w, bx1 + 4), ry1 = kp_min_i(h, by1 + 4);
            int rw = rx1 - rx0, rh = ry1 - ry0;
            size_t rsz = (size_t)rw * (size_t)rh;
            uint8_t *sub_mask = (uint8_t *)calloc(rsz, 1u);
            uint8_t *bm_sub = (uint8_t *)calloc(rsz, 1u);
            if (!sub_mask || !bm_sub) { free(sub_mask); free(bm_sub); continue; }
            {
                int ox0 = kp_max_i(rx0, dx0), oy0 = kp_max_i(ry0, dy0);
                int ox1 = kp_min_i(rx1, dx1), oy1 = kp_min_i(ry1, dy1);
                if (ox1 > ox0 && oy1 > oy0) {
                    int cw = ox1 - ox0;
                    for (int y = oy0; y < oy1; y++) {
                        memcpy(bm_sub + (size_t)(y - ry0) * (size_t)rw + (size_t)(ox0 - rx0),
                               bm_roi + (size_t)(y - dy0) * (size_t)dw_r + (size_t)(ox0 - dx0),
                               (size_t)cw);
                    }
                }
            }

            int used_closure = 0;
            /* Mode 1: Enclosed bright speech-bubble cavity (light pages) */
            if (!is_dark) {
                uint8_t *bar = (uint8_t *)malloc(rsz);
                uint8_t *enc = (uint8_t *)malloc(rsz);
                uint8_t *cav = (uint8_t *)calloc(rsz, 1u);
                int32_t *clbl = (int32_t *)kp_malloc_n(rsz, sizeof(int32_t));
                if (bar && enc && cav && clbl) {
                    for (int y = 0; y < rh; y++) {
                        const uint8_t *gr = g_eff + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
                        uint8_t *br = bar + (size_t)y * (size_t)rw;
                        for (int x = 0; x < rw; x++) br[x] = (gr[x] < 175u) ? 1u : 0u;
                    }
                    if (flood_fill_exterior_u8(bar, NULL, enc, rw, rh) == 0) {
                        for (int y = 0; y < rh; y++) {
                            const uint8_t *gr = g_eff + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
                            uint8_t *er = enc + (size_t)y * (size_t)rw;
                            for (int x = 0; x < rw; x++) er[x] = (er[x] && gr[x] >= 200u) ? 1u : 0u;
                        }
                        int nc = 0;
                        int *cbox = kp_seg_cc_label_dyn(enc, rw, rh, clbl, 256, 16384, &nc);
                        if (cbox) {
                            int64_t kept = 0;
                            for (int ci = 0; ci < nc; ci++) {
                                int cx0 = cbox[ci * 5 + 0], cy0 = cbox[ci * 5 + 1];
                                int cx1 = cbox[ci * 5 + 2], cy1 = cbox[ci * 5 + 3];
                                int ca = cbox[ci * 5 + 4];
                                if (ca < 24) continue;
                                int32_t cid = (int32_t)(ci + 1);
                                int ov = 0;
                                for (int y = cy0; y < cy1; y++) {
                                    const int32_t *lr = clbl + (size_t)y * (size_t)rw;
                                    const uint8_t *bmr = bm_sub + (size_t)y * (size_t)rw;
                                    for (int x = cx0; x < cx1; x++) if (lr[x] == cid && bmr[x] >= 128u) ov++;
                                }
                                if ((int64_t)ov * 100LL >= 45LL * (int64_t)ca) {
                                    kept += ov;
                                    for (int y = cy0; y < cy1; y++) {
                                        const int32_t *lr = clbl + (size_t)y * (size_t)rw;
                                        uint8_t *cr = cav + (size_t)y * (size_t)rw;
                                        for (int x = cx0; x < cx1; x++) if (lr[x] == cid) cr[x] = 1u;
                                    }
                                }
                            }
                            free(cbox);
                            if (kept * 100LL >= 25LL * core_area) {
                                int pw = rw + 2, ph = rh + 2;
                                uint8_t *pad = (uint8_t *)calloc((size_t)pw * (size_t)ph, 1u);
                                uint8_t *penc = (uint8_t *)malloc((size_t)pw * (size_t)ph);
                                uint8_t *full = (uint8_t *)malloc(rsz);
                                if (pad && penc && full) {
                                    for (int y = 0; y < rh; y++) {
                                        memcpy(pad + (size_t)(y + 1) * (size_t)pw + 1u, cav + (size_t)y * (size_t)rw, (size_t)rw);
                                    }
                                    if (flood_fill_exterior_u8(pad, NULL, penc, pw, ph) == 0) {
                                        for (int y = 0; y < rh; y++) {
                                            const uint8_t *cr = cav + (size_t)y * (size_t)rw;
                                            const uint8_t *er = penc + (size_t)(y + 1) * (size_t)pw + 1u;
                                            uint8_t *fr = full + (size_t)y * (size_t)rw;
                                            for (int x = 0; x < rw; x++) fr[x] = (cr[x] || er[x]) ? 1u : 0u;
                                        }
                                        if (dilate_u8_c(full, sub_mask, rw, rh, 2) == 0) {
                                            used_closure = 1;
                                        }
                                    }
                                }
                                free(pad); free(penc); free(full);
                            }
                        }
                    }
                }
                free(bar); free(enc); free(cav); free(clbl);
            }

            /* Mode 2: Constrained bright/shaded interior BFS + bounded <=3px dark-outline wavefront
             * (handles open-neck protruding balloons, dark-page white/shaded bubbles, AND light-page
             * toned/shaded speech balloons even after aggressive vintage/lifted-ink Stage 0 LUT stretch!).
             * For shaded light-page passes (`m2_pass >= 1`), require confident core seeds (`bm >= 185`)
             * and Jordan-curve dark-outline enclosure per connected component (>= 55% of exterior
             * boundary pixels abutting a contrasting dark outline), rejecting uniform gray panel
             * interiors AND blurry +12px balloon_mask overshoot outside the balloon outline! */
            for (int m2_pass = 0; m2_pass < (is_dark ? 1 : 3) && !used_closure; m2_pass++) {
                int shaded_light = (!is_dark && m2_pass >= 1);
                uint8_t br_seed_thr = is_dark ? 135u : ((m2_pass == 0) ? 195u : ((m2_pass == 1) ? 115u : 92u));
                uint8_t br_grow_thr = is_dark ? 125u : ((m2_pass == 0) ? 185u : ((m2_pass == 1) ? 105u : 84u));
                uint8_t bm_seed_thr = shaded_light ? 185u : 165u;
                int64_t hi_bm = 0, br_seeds = 0;
                for (int y = 0; y < rh; y++) {
                    const uint8_t *gr = g_eff + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
                    const uint8_t *bmr = bm_sub + (size_t)y * (size_t)rw;
                    for (int x = 0; x < rw; x++) {
                        if (bmr[x] >= bm_seed_thr) {
                            hi_bm++;
                            if (gr[x] >= br_seed_thr) br_seeds++;
                        }
                    }
                }
                if (br_seeds >= 32 && br_seeds * 100LL >= 25LL * kp_max_i64(1, hi_bm)) {
                    uint8_t *bin = (uint8_t *)calloc(rsz, 1u);
                    int32_t *q = (int32_t *)kp_malloc_n(rsz, sizeof(int32_t));
                    int pw = rw + 2, ph = rh + 2;
                    uint8_t *pad = (uint8_t *)calloc((size_t)pw * (size_t)ph, 1u);
                    uint8_t *penc = (uint8_t *)malloc((size_t)pw * (size_t)ph);
                    uint8_t *wfa = (uint8_t *)malloc(rsz);
                    uint8_t *wfb = (uint8_t *)malloc(rsz);
                    uint8_t *near3 = (uint8_t *)malloc(rsz);
                    if (bin && q && pad && penc && wfa && wfb && near3) {
                        uint8_t bm_grow_thr = is_dark ? 128u : ((m2_pass == 0) ? 95u : ((m2_pass == 1) ? 135u : 145u));
                        int qh = 0, qt = 0;
                        for (int y = 0; y < rh; y++) {
                            const uint8_t *gr = g_eff + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
                            const uint8_t *bmr = bm_sub + (size_t)y * (size_t)rw;
                            for (int x = 0; x < rw; x++) {
                                if (bmr[x] >= bm_seed_thr && gr[x] >= br_seed_thr) {
                                    size_t li = (size_t)y * (size_t)rw + (size_t)x;
                                    bin[li] = 1u;
                                    q[qt++] = (int32_t)li;
                                }
                            }
                        }
                        static const int dx4[4] = {-1, 1, 0, 0};
                        static const int dy4[4] = {0, 0, -1, 1};
                        while (qh < qt) {
                            int32_t cur = q[qh++];
                            int cy = cur / rw, cx = cur - cy * rw;
                            for (int d = 0; d < 4; d++) {
                                int nx = cx + dx4[d], ny = cy + dy4[d];
                                if (nx < 0 || nx >= rw || ny < 0 || ny >= rh) continue;
                                size_t ni = (size_t)ny * (size_t)rw + (size_t)nx;
                                if (bin[ni]) continue;
                                size_t gi = (size_t)(ry0 + ny) * (size_t)w + (size_t)(rx0 + nx);
                                if (g_eff[gi] >= br_grow_thr && bm_sub[ni] >= bm_grow_thr) {
                                    bin[ni] = 1u;
                                    q[qt++] = (int32_t)ni;
                                }
                            }
                        }
                        int shaded_ok = 1;
                        if (shaded_light) {
                            shaded_ok = 0;
                            int32_t *mlbl = (int32_t *)kp_malloc_n(rsz, sizeof(int32_t));
                            if (mlbl) {
                                int nbc = 0;
                                int *bcbox = kp_seg_cc_label_dyn(bin, rw, rh, mlbl, 64, 4096, &nbc);
                                if (bcbox) {
                                    uint8_t *keep_bc = (uint8_t *)calloc((size_t)kp_max_i(1, nbc), 1u);
                                    int kept_px = 0;
                                    if (keep_bc) {
                                        for (int ci = 0; ci < nbc; ci++) {
                                            int cx0 = bcbox[ci * 5 + 0], cy0 = bcbox[ci * 5 + 1];
                                            int cx1 = bcbox[ci * 5 + 2], cy1 = bcbox[ci * 5 + 3];
                                            int ca = bcbox[ci * 5 + 4];
                                            if (ca < 24) continue;
                                            int32_t cid = (int32_t)(ci + 1);
                                            int64_t sum_g = 0;
                                            for (int y = cy0; y < cy1; y++) {
                                                const int32_t *lr = mlbl + (size_t)y * (size_t)rw;
                                                const uint8_t *gr = g_eff + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
                                                for (int x = cx0; x < cx1; x++) if (lr[x] == cid) sum_g += (int64_t)gr[x];
                                            }
                                            int mean_g = (int)(sum_g / (int64_t)ca);
                                            int out_thr = kp_min_i(110, mean_g - 35);
                                            /* Hole-fill component first so internal dark text/hatching holes
                                             * never masquerade as a Jordan-curve exterior dark outline! */
                                            int cw_c = cx1 - cx0, ch_c = cy1 - cy0;
                                            int pw_c = cw_c + 2, ph_c = ch_c + 2;
                                            size_t psz_c = (size_t)pw_c * (size_t)ph_c;
                                            uint8_t *cpad = (uint8_t *)calloc(psz_c, 1u);
                                            uint8_t *cenc = (uint8_t *)malloc(psz_c);
                                            int bnd_tot = 0, bnd_out = 0;
                                            if (cpad && cenc) {
                                                for (int y = 0; y < ch_c; y++) {
                                                    const int32_t *lr = mlbl + (size_t)(cy0 + y) * (size_t)rw + (size_t)cx0;
                                                    uint8_t *pr = cpad + (size_t)(y + 1) * (size_t)pw_c + 1u;
                                                    for (int x = 0; x < cw_c; x++) if (lr[x] == cid) pr[x] = 1u;
                                                }
                                                if (flood_fill_exterior_u8(cpad, NULL, cenc, pw_c, ph_c) == 0) {
                                                    for (int y = 0; y < ch_c; y++) {
                                                        for (int x = 0; x < cw_c; x++) {
                                                            size_t pi = (size_t)(y + 1) * (size_t)pw_c + (size_t)(x + 1);
                                                            if (!cpad[pi] && !cenc[pi]) continue;
                                                            for (int d = 0; d < 4; d++) {
                                                                int nx = x + dx4[d], ny = y + dy4[d];
                                                                size_t ni = (size_t)(ny + 1) * (size_t)pw_c + (size_t)(nx + 1);
                                                                if (cpad[ni] || cenc[ni]) continue;
                                                                bnd_tot++;
                                                                int gx = rx0 + cx0 + nx, gy = ry0 + cy0 + ny;
                                                                if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
                                                                    uint8_t vg = g_eff[(size_t)gy * (size_t)w + (size_t)gx];
                                                                    if ((int)vg <= out_thr) bnd_out++;
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            free(cpad); free(cenc);
                                            if (bnd_tot >= 16 && bnd_out * 100 >= 75 * bnd_tot
                                                && (int64_t)ca * 4LL >= core_area) {
                                                keep_bc[ci] = 1u;
                                                kept_px += ca;
                                            }
                                        }
                                        for (size_t li = 0; li < rsz; li++) {
                                            int32_t c = mlbl[li];
                                            if (c <= 0 || c > nbc || !keep_bc[c - 1]) bin[li] = 0u;
                                        }
                                        if (kept_px >= 32) shaded_ok = 1;
                                        free(keep_bc);
                                    }
                                    free(bcbox);
                                }
                                free(mlbl);
                            }
                        }
                        if (shaded_ok) {
                            for (int y = 0; y < rh; y++) {
                                memcpy(pad + (size_t)(y + 1) * (size_t)pw + 1u, bin + (size_t)y * (size_t)rw, (size_t)rw);
                            }
                        }
                        if (shaded_ok && flood_fill_exterior_u8(pad, NULL, penc, pw, ph) == 0) {
                            int64_t cov = 0;
                            for (int y = 0; y < rh; y++) {
                                const uint8_t *br = bin + (size_t)y * (size_t)rw;
                                const uint8_t *er = penc + (size_t)(y + 1) * (size_t)pw + 1u;
                                const uint8_t *bmr = bm_sub + (size_t)y * (size_t)rw;
                                uint8_t *ar = wfa + (size_t)y * (size_t)rw;
                                for (int x = 0; x < rw; x++) {
                                    uint8_t inside = (br[x] || er[x]) ? 1u : 0u;
                                    ar[x] = inside;
                                    if (inside && bmr[x] >= 128u) cov++;
                                }
                            }
                            if (cov * 100LL >= 25LL * core_area) {
                                if (!is_dark && dilate_u8_c(bin, near3, rw, rh, 3) == 0) {
                                    for (int step = 0; step < 3; step++) {
                                        memcpy(wfb, wfa, rsz);
                                        uint8_t dthr = shaded_light ? ((m2_pass == 1) ? 95u : 76u)
                                                                    : ((step == 0) ? 195u : 185u);
                                        for (int y = 0; y < rh; y++) {
                                            const uint8_t *gr = g_eff + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
                                            int yn0 = (y > 0) ? y - 1 : 0, yn1 = (y + 1 < rh) ? y + 1 : rh - 1;
                                            for (int x = 0; x < rw; x++) {
                                                size_t li = (size_t)y * (size_t)rw + (size_t)x;
                                                if (wfa[li] || !near3[li] || gr[x] >= dthr) continue;
                                                int xn0 = (x > 0) ? x - 1 : 0, xn1 = (x + 1 < rw) ? x + 1 : rw - 1;
                                                int adj = 0;
                                                for (int ny = yn0; ny <= yn1 && !adj; ny++) {
                                                    const uint8_t *ar = wfa + (size_t)ny * (size_t)rw;
                                                    for (int nx = xn0; nx <= xn1; nx++) if (ar[nx]) { adj = 1; break; }
                                                }
                                                if (adj) wfb[li] = 1u;
                                            }
                                        }
                                        uint8_t *swp = wfa; wfa = wfb; wfb = swp;
                                    }
                                } else if (is_dark) {
                                    memcpy(wfb, wfa, rsz);
                                    for (int y = 0; y < rh; y++) {
                                        const uint8_t *gr = g_eff + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
                                        const uint8_t *bmr = bm_sub + (size_t)y * (size_t)rw;
                                        int yn0 = (y > 0) ? y - 1 : 0, yn1 = (y + 1 < rh) ? y + 1 : rh - 1;
                                        for (int x = 0; x < rw; x++) {
                                            size_t li = (size_t)y * (size_t)rw + (size_t)x;
                                            if (wfa[li] || gr[x] < 115u || bmr[x] < 110u) continue;
                                            int xn0 = (x > 0) ? x - 1 : 0, xn1 = (x + 1 < rw) ? x + 1 : rw - 1;
                                            int adj = 0;
                                            for (int ny = yn0; ny <= yn1 && !adj; ny++) {
                                                const uint8_t *ar = wfa + (size_t)ny * (size_t)rw;
                                                for (int nx = xn0; nx <= xn1; nx++) if (ar[nx]) { adj = 1; break; }
                                            }
                                            if (adj) wfb[li] = 1u;
                                        }
                                    }
                                    uint8_t *swp = wfa; wfa = wfb; wfb = swp;
                                }
                                memcpy(sub_mask, wfa, rsz);
                                used_closure = 1;
                            }
                        }
                    }
                    free(bin); free(q); free(pad); free(penc); free(wfa); free(wfb); free(near3);
                }
            }

            /* Mode 3: Dark/shaded/borderless balloon (tight interior + contained ink CCs) */
            if (!used_closure) {
                uint8_t *imask = (uint8_t *)calloc(rsz, 1u);
                int32_t *ilbl = (int32_t *)kp_malloc_n(rsz, sizeof(int32_t));
                if (imask && ilbl) {
                    for (int y = 0; y < rh; y++) {
                        const uint8_t *ir = ink + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
                        const uint8_t *bmr = bm_sub + (size_t)y * (size_t)rw;
                        uint8_t *mr = sub_mask + (size_t)y * (size_t)rw;
                        uint8_t *imr = imask + (size_t)y * (size_t)rw;
                        for (int x = 0; x < rw; x++) {
                            if (ir[x]) imr[x] = 1u;
                            else if (bmr[x] >= 165u) mr[x] = 1u;
                        }
                    }
                    int ni = 0;
                    int *ibox = kp_seg_cc_label_dyn(imask, rw, rh, ilbl, 512, 16384, &ni);
                    if (ibox) {
                        for (int ci = 0; ci < ni; ci++) {
                            int cx0 = ibox[ci * 5 + 0], cy0 = ibox[ci * 5 + 1];
                            int cx1 = ibox[ci * 5 + 2], cy1 = ibox[ci * 5 + 3];
                            int ca = ibox[ci * 5 + 4];
                            int32_t cid = (int32_t)(ci + 1);
                            int touches_rim = (cx0 == 0 || cy0 == 0 || cx1 == rw || cy1 == rh);
                            if (touches_rim) continue;
                            int in128 = 0;
                            for (int y = cy0; y < cy1; y++) {
                                const int32_t *lr = ilbl + (size_t)y * (size_t)rw;
                                const uint8_t *bmr = bm_sub + (size_t)y * (size_t)rw;
                                for (int x = cx0; x < cx1; x++) if (lr[x] == cid && bmr[x] >= 128u) in128++;
                            }
                            if ((int64_t)in128 * 100LL >= 65LL * (int64_t)ca) {
                                for (int y = cy0; y < cy1; y++) {
                                    const int32_t *lr = ilbl + (size_t)y * (size_t)rw;
                                    uint8_t *mr = sub_mask + (size_t)y * (size_t)rw;
                                    for (int x = cx0; x < cx1; x++) if (lr[x] == cid) mr[x] = 1u;
                                }
                            }
                        }
                        free(ibox);
                    }
                }
                free(imask); free(ilbl);
            }

            free(bm_sub);
            int64_t ma = 0;
            for (size_t p = 0; p < rsz; p++) ma += (sub_mask[p] != 0u);
            if (ma < 24) { free(sub_mask); continue; }
            float cf = balloon_confs[i];
            int cq = kp_is_finite_f(cf) ? kp_clamp_i(kp_round_half_even_d((double)cf * 10000.0), 0, 10000) : 0;
            kp_sbox_t rbox = kp_sbox_mk(rx0, ry0, rx1, ry1);

            int slot = -1;
            if (nb_use < KP_SEG_MAX_BALLOONS) {
                slot = nb_use++;
            } else {
                int worst = 0;
                for (int k = 1; k < KP_SEG_MAX_BALLOONS; k++) {
                    if (kp_seg_box_less_d1(b_arr[worst].box, b_arr[worst].conf_q, b_arr[k].box, b_arr[k].conf_q, w, rtl)) {
                        worst = k;
                    }
                }
                if (kp_seg_box_less_d1(rbox, cq, b_arr[worst].box, b_arr[worst].conf_q, w, rtl)) {
                    free(b_arr[worst].bm);
                    slot = worst;
                }
            }
            if (slot >= 0) {
                b_arr[slot].box = rbox;
                b_arr[slot].conf_q = cq;
                b_arr[slot].bm = sub_mask;
            } else {
                free(sub_mask);
            }
        }
        free(bm_roi);

        /* Canonical D1 sort, stamp weakest first so strongest balloon owns overlaps deterministically */
        for (int i = 1; i < nb_use; i++) {
            kp_sbmask_t key = b_arr[i];
            int j = i - 1;
            while (j >= 0 && kp_seg_box_less_d1(key.box, key.conf_q, b_arr[j].box, b_arr[j].conf_q, w, rtl)) {
                b_arr[j + 1] = b_arr[j];
                j--;
            }
            b_arr[j + 1] = key;
        }
        for (int bi = nb_use - 1; bi >= 0; bi--) {
            if (n_atoms + 1 >= max_atoms) break;
            int32_t aid = (int32_t)(++n_atoms);
            atom_kind[aid] = 1u;
            kp_sbox_t bb = b_arr[bi].box;
            int bw = bb.x1 - bb.x0, bh = bb.y1 - bb.y0;
            for (int y = 0; y < bh; y++) {
                const uint8_t *mr = b_arr[bi].bm + (size_t)y * (size_t)bw;
                int32_t *ar = atom_id + (size_t)(bb.y0 + y) * (size_t)w + (size_t)bb.x0;
                for (int x = 0; x < bw; x++) if (mr[x]) ar[x] = aid;
            }
        }
        for (int bi = 0; bi < nb_use; bi++) free(b_arr[bi].bm);
    }

    /* 3B. Neural Text/SFX Clusters + Compact Non-Frame Crisp Ink Atoms */
    kp_sbox_t t_clus[KP_SEG_MAX_TEXT];
    int32_t t_clus_aid[KP_SEG_MAX_TEXT];
    kp_sbox_t tb_all[KP_SEG_MAX_TEXT];
    int tb_clus[KP_SEG_MAX_TEXT];
    int nt_all = 0;
    int n_tclus = 0;
    if (n_text_boxes > 0 && text_boxes_xyxy) {
        int nt = 0;
        for (int i = 0; i < n_text_boxes; i++) {
            int x0 = kp_clamp_i(text_boxes_xyxy[i * 4 + 0] - 2, 0, w - 1);
            int y0 = kp_clamp_i(text_boxes_xyxy[i * 4 + 1] - 2, 0, h - 1);
            int x1 = kp_clamp_i(text_boxes_xyxy[i * 4 + 2] + 2, x0 + 1, w);
            int y1 = kp_clamp_i(text_boxes_xyxy[i * 4 + 3] + 2, y0 + 1, h);
            int64_t ta = (int64_t)(x1 - x0) * (int64_t)(y1 - y0);
            if (ta * 100LL >= 8LL * page_area) continue;
            kp_sbox_t cand = kp_sbox_mk(x0, y0, x1, y1);
            if (nt < KP_SEG_MAX_TEXT) {
                tb_all[nt++] = cand;
            } else {
                int worst = 0;
                for (int q = 1; q < KP_SEG_MAX_TEXT; q++) {
                    if (kp_seg_box_less_d1(tb_all[worst], 0, tb_all[q], 0, w, rtl)) worst = q;
                }
                if (kp_seg_box_less_d1(cand, 0, tb_all[worst], 0, w, rtl)) tb_all[worst] = cand;
            }
        }
        for (int i = 1; i < nt; i++) {
            kp_sbox_t key = tb_all[i];
            int j = i - 1;
            while (j >= 0 && kp_seg_box_less_d1(key, 0, tb_all[j], 0, w, rtl)) {
                tb_all[j + 1] = tb_all[j];
                j--;
            }
            tb_all[j + 1] = key;
        }
        nt_all = nt;
        /* Group adjacent same-line/same-paragraph text boxes (never merging across distinct single-owner panels!) */
        int par[KP_SEG_MAX_TEXT];
        int8_t tb_dom[KP_SEG_MAX_TEXT];
        for (int i = 0; i < nt; i++) {
            par[i] = i;
            tb_dom[i] = -1;
            int32_t oc[KP_SEG_MAX_PANELS];
            memset(oc, 0, (size_t)K * sizeof(int32_t));
            int tot = 0;
            for (int y = tb_all[i].y0; y < tb_all[i].y1; y++) {
                for (int x = tb_all[i].x0; x < tb_all[i].x1; x++) {
                    int bk = -1; uint8_t bv = 127u;
                    for (int k = 0; k < K; k++) {
                        uint8_t pv = p_arr[k].pm[(size_t)y * (size_t)w + (size_t)x];
                        if (pv > bv) { bv = pv; bk = k; }
                    }
                    if (bk >= 0) { oc[bk]++; tot++; }
                }
            }
            if (tot > 0) {
                int bk = 0;
                for (int k = 1; k < K; k++) if (oc[k] > oc[bk]) bk = k;
                if ((int64_t)oc[bk] * 100LL >= 92LL * (int64_t)tot) tb_dom[i] = (int8_t)bk;
            }
        }
        for (int i = 0; i < nt; i++) {
            int aw = tb_all[i].x1 - tb_all[i].x0, ah = tb_all[i].y1 - tb_all[i].y0;
            int a_wide = (aw > 4 * kp_max_i(8, ah) && aw * 100 >= 30 * w);
            for (int j = i + 1; j < nt; j++) {
                if (tb_dom[i] >= 0 && tb_dom[j] >= 0 && tb_dom[i] != tb_dom[j]) continue;
                int bw = tb_all[j].x1 - tb_all[j].x0, bh = tb_all[j].y1 - tb_all[j].y0;
                int b_wide = (bw > 4 * kp_max_i(8, bh) && bw * 100 >= 30 * w);
                int dx = kp_max_i(0, kp_max_i(tb_all[i].x0 - tb_all[j].x1, tb_all[j].x0 - tb_all[i].x1));
                int dy = kp_max_i(0, kp_max_i(tb_all[i].y0 - tb_all[j].y1, tb_all[j].y0 - tb_all[i].y1));
                int mh = kp_max_i(ah, bh), minh = kp_max_i(4, kp_min_i(ah, bh));
                int same_line = (dy <= kp_max_i(4, mh / 2) && dx <= kp_max_i(24, (18 * mh) / 10) && mh <= 3 * minh);
                int same_para = (!a_wide && !b_wide && dx <= kp_max_i(10, kp_min_i(aw, bw) / 3)
                                 && dy <= kp_max_i(12, mh) && mh <= 3 * minh);
                if (same_line || same_para) {
                    int ra = i, rb = j;
                    while (par[ra] != ra) ra = par[ra];
                    while (par[rb] != rb) rb = par[rb];
                    if (ra != rb) { if (ra < rb) par[rb] = ra; else par[ra] = rb; }
                }
            }
        }
        int rmap[KP_SEG_MAX_TEXT];
        for (int i = 0; i < nt; i++) rmap[i] = -1;
        for (int i = 0; i < nt; i++) {
            int r = i;
            while (par[r] != r) r = par[r];
            if (rmap[r] < 0) {
                rmap[r] = n_tclus;
                t_clus[n_tclus] = tb_all[i];
                t_clus_aid[n_tclus] = 0;
                n_tclus++;
            } else {
                kp_sbox_t *c = &t_clus[rmap[r]];
                c->x0 = kp_min_i(c->x0, tb_all[i].x0); c->y0 = kp_min_i(c->y0, tb_all[i].y0);
                c->x1 = kp_max_i(c->x1, tb_all[i].x1); c->y1 = kp_max_i(c->y1, tb_all[i].y1);
            }
            tb_clus[i] = rmap[r];
        }
    }

    /* Label crisp non-balloon ink CCs and contract text/SFX & compact glyphs into supernodes */
    uint8_t *crisp = scratch_u8_a;
    int32_t *clbl = scratch_i32;
    if (crisp && clbl) {
        int tb_ref_g[KP_SEG_MAX_TEXT];
        uint8_t *crisp_cc = crisp;
        if (nt_all == 0 && n_atoms == 0) {
            /* Single-pass fused crisp threshold + 4-isolated 1x1 singleton filter directly from
             * `g_eff` (never faults zero-filled `atom_id`, skips 100K+ halftone singletons!). */
            for (int y = 0; y < h; y++) {
                const uint8_t *rc = g_eff + (size_t)y * (size_t)w;
                uint8_t *dr = crisp + (size_t)y * (size_t)w;
                if (y > 0 && y + 1 < h && w >= 2) {
                    const uint8_t *rm = rc - (size_t)w;
                    const uint8_t *rp = rc + (size_t)w;
                    if (is_dark) {
                        dr[0] = (rc[0] > 110u && (rc[1] > 110u || rm[0] > 110u || rp[0] > 110u)) ? 1u : 0u;
                        for (int x = 1; x < w - 1; x++) {
                            dr[x] = (rc[x] > 110u && (rc[x - 1] > 110u || rc[x + 1] > 110u || rm[x] > 110u || rp[x] > 110u)) ? 1u : 0u;
                        }
                        dr[w - 1] = (rc[w - 1] > 110u && (rc[w - 2] > 110u || rm[w - 1] > 110u || rp[w - 1] > 110u)) ? 1u : 0u;
                    } else {
                        dr[0] = (rc[0] < 145u && (rc[1] < 145u || rm[0] < 145u || rp[0] < 145u)) ? 1u : 0u;
                        for (int x = 1; x < w - 1; x++) {
                            dr[x] = (rc[x] < 145u && (rc[x - 1] < 145u || rc[x + 1] < 145u || rm[x] < 145u || rp[x] < 145u)) ? 1u : 0u;
                        }
                        dr[w - 1] = (rc[w - 1] < 145u && (rc[w - 2] < 145u || rm[w - 1] < 145u || rp[w - 1] < 145u)) ? 1u : 0u;
                    }
                } else {
                    const uint8_t *rm = (y > 0) ? (rc - (size_t)w) : NULL;
                    const uint8_t *rp = (y + 1 < h) ? (rc + (size_t)w) : NULL;
                    if (is_dark) {
                        for (int x = 0; x < w; x++) {
                            if (rc[x] <= 110u) { dr[x] = 0u; continue; }
                            int has_n = (x > 0 && rc[x - 1] > 110u) || (x + 1 < w && rc[x + 1] > 110u)
                                     || (rm && rm[x] > 110u) || (rp && rp[x] > 110u);
                            dr[x] = has_n ? 1u : 0u;
                        }
                    } else {
                        for (int x = 0; x < w; x++) {
                            if (rc[x] >= 145u) { dr[x] = 0u; continue; }
                            int has_n = (x > 0 && rc[x - 1] < 145u) || (x + 1 < w && rc[x + 1] < 145u)
                                     || (rm && rm[x] < 145u) || (rp && rp[x] < 145u);
                            dr[x] = has_n ? 1u : 0u;
                        }
                    }
                }
            }
        } else {
            if (n_atoms > 0) {
                if (is_dark) {
                    for (size_t i = 0; i < np; i++) crisp[i] = (atom_id[i] == 0 && g_eff[i] > 110u) ? 1u : 0u;
                } else {
                    for (size_t i = 0; i < np; i++) crisp[i] = (atom_id[i] == 0 && g_eff[i] < 145u) ? 1u : 0u;
                }
            } else {
                if (is_dark) {
                    for (size_t i = 0; i < np; i++) crisp[i] = (g_eff[i] > 110u) ? 1u : 0u;
                } else {
                    for (size_t i = 0; i < np; i++) crisp[i] = (g_eff[i] < 145u) ? 1u : 0u;
                }
            }
            /* Precompute per-text-box 10th-percentile peak ink luminance (exact D1) BEFORE Pass 1
             * so BOTH Pass 1 and Pass 2 reject soft mid-gray background slivers sitting inside a
             * jet-black title box even after Pass 1 has already contracted the title glyphs! */
            for (int ti = 0; ti < nt_all; ti++) {
                uint32_t thist[256];
                memset(thist, 0, sizeof(thist));
                uint32_t tcnt = 0u;
                kp_sbox_t tb = tb_all[ti];
                for (int y = tb.y0; y < tb.y1; y++) {
                    const uint8_t *cr = crisp + (size_t)y * (size_t)w;
                    const uint8_t *gr = g_eff + (size_t)y * (size_t)w;
                    for (int x = tb.x0; x < tb.x1; x++) {
                        if (cr[x]) { thist[gr[x]]++; tcnt++; }
                    }
                }
                int ref_g = is_dark ? 255 : 0;
                if (tcnt > 0u) {
                    uint32_t target = tcnt / 10u;
                    uint32_t acc = 0u;
                    if (is_dark) {
                        for (int b = 255; b >= 0; b--) { acc += thist[b]; if (acc > target) { ref_g = b; break; } }
                    } else {
                        for (int b = 0; b < 256; b++) { acc += thist[b]; if (acc > target) { ref_g = b; break; } }
                    }
                }
                tb_ref_g[ti] = ref_g;
            }
            /* Prune 4-isolated 1x1 halftone singletons before CC labeling (keep `crisp` untouched if nt_all > 0). */
            crisp_cc = (nt_all > 0) ? scratch_u8_b : crisp;
            if (crisp_cc) {
                if (crisp_cc != crisp) memcpy(crisp_cc, crisp, np);
                for (int y = 0; y < h; y++) {
                    const uint8_t *rm = (y > 0) ? (crisp + (size_t)(y - 1) * (size_t)w) : NULL;
                    const uint8_t *rc = crisp + (size_t)y * (size_t)w;
                    const uint8_t *rp = (y + 1 < h) ? (crisp + (size_t)(y + 1) * (size_t)w) : NULL;
                    uint8_t *dr = crisp_cc + (size_t)y * (size_t)w;
                    for (int x = 0; x < w; x++) {
                        if (!rc[x]) continue;
                        int has_n = (x > 0 && rc[x - 1]) || (x + 1 < w && rc[x + 1])
                                 || (rm && rm[x]) || (rp && rp[x]);
                        if (!has_n) dr[x] = 0u;
                    }
                }
            }
        }
        int nc = 0;
        int *cbox = kp_seg_cc_label_dyn(crisp_cc ? crisp_cc : crisp, w, h, clbl, 16384, 262144, &nc);
        if (cbox) {
            int max_g_px = kp_max_i(4000, (int)(page_area / 250));
            int max_g_w = (w * 12) / 100, max_g_h = (h * 12) / 100;
            int max_sfx_px = kp_max_i(20000, (int)(page_area / 35));
            int max_sfx_w = (w * 35) / 100, max_sfx_h = (h * 30) / 100;

            for (int ci = 0; ci < nc; ci++) {
                int cx0 = cbox[ci * 5 + 0], cy0 = cbox[ci * 5 + 1];
                int cx1 = cbox[ci * 5 + 2], cy1 = cbox[ci * 5 + 3];
                int ca = cbox[ci * 5 + 4];
                int cw = cx1 - cx0, ch = cy1 - cy0;
                if (ca < 8) continue;

                /* Check overlap against individual ML text/SFX boxes `tb_all[ti]` (mapping to
                 * shared cluster `tb_clus[ti]`), NOT the inflated rectangular union box `t_clus`,
                 * so staircase corners of multi-line display titles never vacuum up panel artwork! */
                int matched_tc = -1;
                if (nt_all > 0 && ca <= max_sfx_px && cw <= max_sfx_w && ch <= max_sfx_h) {
                    int64_t best_ov = 0;
                    int64_t c_ba = kp_max_i64(1, (int64_t)cw * (int64_t)ch);
                    int cc_mean_g = -1;
                    for (int ti = 0; ti < nt_all; ti++) {
                        int tc = tb_clus[ti];
                        if (tc < 0 || tc >= n_tclus) continue;
                        int ow = kp_max_i(0, kp_min_i(cx1, tb_all[ti].x1) - kp_max_i(cx0, tb_all[ti].x0));
                        int oh = kp_max_i(0, kp_min_i(cy1, tb_all[ti].y1) - kp_max_i(cy0, tb_all[ti].y0));
                        int64_t ov = (int64_t)ow * (int64_t)oh;
                        if (ov <= best_ov) continue;
                        int64_t ta = kp_max_i64(1, (int64_t)(tb_all[ti].x1 - tb_all[ti].x0)
                                                 * (int64_t)(tb_all[ti].y1 - tb_all[ti].y0));
                        if (ov * 100LL >= 25LL * c_ba || ov * 100LL >= 40LL * ta) {
                            if (cc_mean_g < 0) {
                                int32_t cid_m = (int32_t)(ci + 1);
                                int64_t sg = 0;
                                for (int y = cy0; y < cy1; y++) {
                                    const int32_t *lr = clbl + (size_t)y * (size_t)w;
                                    const uint8_t *gr = g_eff + (size_t)y * (size_t)w;
                                    for (int x = cx0; x < cx1; x++) if (lr[x] == cid_m) sg += (int64_t)gr[x];
                                }
                                cc_mean_g = (int)(sg / (int64_t)ca);
                            }
                            if (is_dark ? (cc_mean_g + 65 < tb_ref_g[ti]) : (cc_mean_g > tb_ref_g[ti] + 65)) {
                                continue;
                            }
                            best_ov = ov;
                            matched_tc = tc;
                        }
                    }
                }

                int32_t target_aid = 0;
                if (matched_tc >= 0) {
                    if (t_clus_aid[matched_tc] == 0 && n_atoms + 1 < max_atoms) {
                        t_clus_aid[matched_tc] = (int32_t)(++n_atoms);
                        atom_kind[t_clus_aid[matched_tc]] = 2u;
                    }
                    target_aid = t_clus_aid[matched_tc];
                } else if (ca <= max_g_px && cw <= max_g_w && ch <= max_g_h) {
                    /* Strict compact text-glyph geometry filter: never contract thin panel border
                     * hairlines (aspect > 4.5), solid rectangles (fill > 0.90), or dark-embedded
                     * artwork corners into glyph supernodes — let anisotropic geodesic TV-L1 cut them! */
                    int mx = kp_max_i(cw, ch), mn = kp_max_i(1, kp_min_i(cw, ch));
                    if (mx * 10 > 45 * mn) continue;
                    int64_t b_area = (int64_t)cw * (int64_t)ch;
                    if ((int64_t)ca * 100LL > 90LL * b_area || (int64_t)ca * 100LL < 12LL * b_area) continue;
                    /* Require >= 35% clean substrate surround in 2px halo (true glyphs sit on paper/bubble!) */
                    int hy0 = kp_max_i(0, cy0 - 2), hy1 = kp_min_i(h, cy1 + 2);
                    int hx0 = kp_max_i(0, cx0 - 2), hx1 = kp_min_i(w, cx1 + 2);
                    int h_tot = 0, h_bg = 0;
                    for (int y = hy0; y < hy1; y++) {
                        const uint8_t *gr = g_eff + (size_t)y * (size_t)w;
                        for (int x = hx0; x < hx1; x++) {
                            if (x >= cx0 && x < cx1 && y >= cy0 && y < cy1) continue;
                            h_tot++;
                            if (is_dark ? (gr[x] <= 55u) : (gr[x] >= 200u)) h_bg++;
                        }
                    }
                    if (h_tot == 0 || h_bg * 100 < 35 * h_tot) continue;
                    /* Only contract if it actually straddles or sits in the uncertainty band
                     * (exact D1 symmetric sampling from both horizontal ends!). */
                    int near_seam = 0;
                    int first_p = -1;
                    int y_step = kp_max_i(1, ch / 4), x_step = kp_max_i(1, cw / 4);
                    for (int y = cy0; y < cy1 && !near_seam; y += y_step) {
                        for (int dx = 0; dx < cw && !near_seam; dx += x_step) {
                            int xs2[2] = { cx0 + dx, cx1 - 1 - dx };
                            int n_xs = (xs2[0] == xs2[1]) ? 1 : 2;
                            for (int xi = 0; xi < n_xs; xi++) {
                                size_t idx = (size_t)y * (size_t)w + (size_t)xs2[xi];
                                int best_p = -1; uint8_t best_v = 0u, sec_v = 0u;
                                for (int k = 0; k < K; k++) {
                                    uint8_t pv = p_arr[k].pm[idx];
                                    if (pv > best_v) { sec_v = best_v; best_v = pv; best_p = k; }
                                    else if (pv > sec_v) { sec_v = pv; }
                                }
                                if (best_v < 215u || sec_v > 20u) { near_seam = 1; break; }
                                if (first_p < 0) first_p = best_p;
                                else if (best_p != first_p) { near_seam = 1; break; }
                            }
                        }
                    }
                    if (near_seam && n_atoms + 1 < max_atoms) {
                        target_aid = (int32_t)(++n_atoms);
                        atom_kind[target_aid] = 3u;
                    }
                }

                if (target_aid > 0) {
                    int32_t cid = (int32_t)(ci + 1);
                    for (int y = cy0; y < cy1; y++) {
                        const int32_t *lr = clbl + (size_t)y * (size_t)w;
                        int32_t *ar = atom_id + (size_t)y * (size_t)w;
                        for (int x = cx0; x < cx1; x++) {
                            if (lr[x] == cid && ar[x] == 0) ar[x] = target_aid;
                        }
                    }
                }
            }
            free(cbox);
        }

        /* Frame-crossing SFX/Text contraction: operates per individual neural text box `tb_all[ti]`
         * (reusing `t_clus_aid[tc]` for multi-glyph clusters!), peels thin (DPI-scaled <= max_ft)
         * contiguous crossing straight panel border rays across a dense 144-direction exact-D1
         * symmetric polar fan (M=36 per octant -> <=0.79 deg max angle error -> ZERO blind spots
         * across all 0..180 deg even on wide boxes!) using single-pass rim-driven ray-tracing
         * backed by O(tw*th) precomputed exact-D1 horizontal/vertical crisp run lengths.
         * Worst-case bounded O(thin_rim * L) with ZERO cubic interior ray-casting! */
        int max_sfx_w_f = (w * 35) / 100, max_sfx_h_f = (h * 35) / 100;
        int max_ft = kp_clamp_i(kp_round_half_even_d(0.013 * (double)kp_min_i(w, h)), 9, 16);
        enum { KP_PEEL_M = 36, KP_PEEL_NDIRS = 4 * KP_PEEL_M };
        int dir_dx[KP_PEEL_NDIRS], dir_dy[KP_PEEL_NDIRS];
        {
            int di = 0;
            for (int s = -KP_PEEL_M; s <= KP_PEEL_M; s++) { dir_dx[di] = KP_PEEL_M; dir_dy[di] = s; di++; }
            for (int s = -(KP_PEEL_M - 1); s <= (KP_PEEL_M - 1); s++) { dir_dx[di] = s; dir_dy[di] = KP_PEEL_M; di++; }
        }
        for (int ti = 0; ti < nt_all; ti++) {
            int tc = tb_clus[ti];
            if (tc < 0 || tc >= n_tclus) continue;
            if (t_clus_aid[tc] == 0 && n_atoms + 1 >= max_atoms) continue;
            kp_sbox_t tb = tb_all[ti];
            int tw = tb.x1 - tb.x0, th = tb.y1 - tb.y0;
            if (tw < 6 || th < 6 || tw > max_sfx_w_f || th > max_sfx_h_f) continue;

            int any_unowned = 0;
            for (int y = tb.y0; y < tb.y1 && !any_unowned; y++) {
                const uint8_t *cr = crisp + (size_t)y * (size_t)w;
                const int32_t *ar = atom_id + (size_t)y * (size_t)w;
                for (int x = tb.x0; x < tb.x1; x++) {
                    if (cr[x] && ar[x] == 0) { any_unowned = 1; break; }
                }
            }
            if (!any_unowned) continue;

            size_t lsz = (size_t)tw * (size_t)th;
            uint8_t *lmask = (uint8_t *)calloc(lsz, 1u);
            uint8_t *to_peel = (uint8_t *)calloc(lsz, 1u);
            uint8_t *run_h = (uint8_t *)calloc(lsz, 1u);
            uint8_t *run_v = (uint8_t *)calloc(lsz, 1u);
            int32_t *llbl = (int32_t *)kp_malloc_n(lsz, sizeof(int32_t));
            int rim_cap = 2 * (tw + th);
            int *rx_arr = (int *)kp_malloc_n((size_t)rim_cap, sizeof(int));
            int *ry_arr = (int *)kp_malloc_n((size_t)rim_cap, sizeof(int));
            if (!lmask || !to_peel || !run_h || !run_v || !llbl || !rx_arr || !ry_arr) {
                free(lmask); free(to_peel); free(run_h); free(run_v); free(llbl);
                free(rx_arr); free(ry_arr);
                continue;
            }

            /* Exact-D1 Meijster L2^2 Euclidean Opening (r^2=2): when `tb` holds a thick display/SFX
             * core (local radius >= 4, width >= 7px), separate 1..2px background hatching (`thin_m`,
             * edt2 <= 2 everywhere) from >= 4px panel borders & thick SFX (`Open_{r^2=2}`).
             * Rim-connected hatching is peeled BEFORE rim counting & run-length measurement so
             * dense 1D/45deg hatching never inflates perpendicular run-lengths or rim counts! */
            uint8_t *thin_m = (uint8_t *)calloc(lsz, 1u);
            int32_t *pbfs = (int32_t *)kp_malloc_n(lsz, sizeof(int32_t));
            if (thin_m && pbfs) {
                int pad = 6;
                int px0 = kp_max_i(0, tb.x0 - pad), py0 = kp_max_i(0, tb.y0 - pad);
                int px1 = kp_min_i(w, tb.x1 + pad), py1 = kp_min_i(h, tb.y1 + pad);
                int pw = px1 - px0, ph = py1 - py0;
                size_t psz = (size_t)pw * (size_t)ph;
                uint8_t *pbin = (uint8_t *)kp_malloc_n(psz, 1u);
                int32_t *pedt = (int32_t *)kp_malloc_n(psz, sizeof(int32_t));
                if (pbin && pedt) {
                    for (int py = 0; py < ph; py++) {
                        const uint8_t *cr = crisp + (size_t)(py0 + py) * (size_t)w + (size_t)px0;
                        uint8_t *dr = pbin + (size_t)py * (size_t)pw;
                        for (int px = 0; px < pw; px++) dr[px] = (uint8_t)(cr[px] ? 1u : 0u);
                    }
                    if (kp_seg_edt2_u8(pbin, pw, ph, pedt) == 0) {
                        int ox = tb.x0 - px0, oy = tb.y0 - py0;
                        int core_px = 0;
                        for (int ly = 0; ly < th; ly++) {
                            const int32_t *er = pedt + (size_t)(oy + ly) * (size_t)pw + (size_t)ox;
                            for (int lx = 0; lx < tw; lx++) {
                                if (er[lx] >= 16) core_px++;
                            }
                        }
                        if (core_px >= 64) {
                            uint8_t *pseed = (uint8_t *)kp_malloc_n(psz, 1u);
                            if (pseed) {
                                for (size_t pi = 0; pi < psz; pi++) {
                                    pseed[pi] = (uint8_t)((pedt[pi] > 2) ? 0u : 1u);
                                }
                                if (kp_seg_edt2_u8(pseed, pw, ph, pedt) == 0) {
                                    int qh = 0, qt = 0;
                                    for (int ly = 0; ly < th; ly++) {
                                        const uint8_t *cr = crisp + (size_t)(tb.y0 + ly) * (size_t)w + (size_t)tb.x0;
                                        const int32_t *er = pedt + (size_t)(oy + ly) * (size_t)pw + (size_t)ox;
                                        uint8_t *tr = thin_m + (size_t)ly * (size_t)tw;
                                        for (int lx = 0; lx < tw; lx++) {
                                            if (cr[lx] && er[lx] > 2) tr[lx] = 1u;
                                        }
                                    }
                                    for (int ly = 0; ly < th; ly++) {
                                        int gy = tb.y0 + ly;
                                        for (int lx = 0; lx < tw; lx++) {
                                            if (lx != 0 && lx != tw - 1 && ly != 0 && ly != th - 1) continue;
                                            size_t li = (size_t)ly * (size_t)tw + (size_t)lx;
                                            if (!thin_m[li] || to_peel[li]) continue;
                                            int gx = tb.x0 + lx;
                                            int ext = 0;
                                            for (int dy = -1; dy <= 1 && !ext; dy++) {
                                                int ny = ly + dy, egy = gy + dy;
                                                if (egy < 0 || egy >= h) continue;
                                                for (int dx = -1; dx <= 1 && !ext; dx++) {
                                                    int nx = lx + dx, egx = gx + dx;
                                                    if (egx < 0 || egx >= w) continue;
                                                    if (nx >= 0 && nx < tw && ny >= 0 && ny < th) continue;
                                                    if (crisp[(size_t)egy * (size_t)w + (size_t)egx]) ext = 1;
                                                }
                                            }
                                            if (ext) {
                                                to_peel[li] = 1u;
                                                pbfs[qt++] = (int32_t)li;
                                            }
                                        }
                                    }
                                    while (qh < qt) {
                                        int32_t cur = pbfs[qh++];
                                        int cx = (int)(cur % tw), cy = (int)(cur / tw);
                                        for (int dy = -1; dy <= 1; dy++) {
                                            int ny = cy + dy;
                                            if (ny < 0 || ny >= th) continue;
                                            for (int dx = -1; dx <= 1; dx++) {
                                                if (dx == 0 && dy == 0) continue;
                                                int nx = cx + dx;
                                                if (nx < 0 || nx >= tw) continue;
                                                size_t ni = (size_t)ny * (size_t)tw + (size_t)nx;
                                                if (thin_m[ni] && !to_peel[ni]) {
                                                    to_peel[ni] = 1u;
                                                    pbfs[qt++] = (int32_t)ni;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            free(pseed);
                        }
                    }
                }
                free(pbin); free(pedt);
            }

            /* Precompute exact-D1 symmetric opened crisp run lengths (`crisp && !thin_m`) in O(tw * th) */
            int any_thin = 0;
            int max_ft_diag = 2 * max_ft;
            for (int ly = 0; ly < th; ly++) {
                const uint8_t *cr = crisp + (size_t)(tb.y0 + ly) * (size_t)w + (size_t)tb.x0;
                const uint8_t *tr = thin_m ? (thin_m + (size_t)ly * (size_t)tw) : NULL;
                uint8_t *rh_row = run_h + (size_t)ly * (size_t)tw;
                int lx = 0;
                while (lx < tw) {
                    if (!cr[lx] || (tr && tr[lx])) { lx++; continue; }
                    int a = lx;
                    while (lx < tw && cr[lx] && !(tr && tr[lx])) lx++;
                    int rlen = lx - a;
                    uint8_t rl_u8 = (rlen > 255) ? 255u : (uint8_t)rlen;
                    if (rlen <= max_ft_diag) any_thin = 1;
                    for (int qx = a; qx < lx; qx++) rh_row[qx] = rl_u8;
                }
            }
            for (int lx = 0; lx < tw; lx++) {
                int gx = tb.x0 + lx;
                int ly = 0;
                while (ly < th) {
                    size_t li0 = (size_t)ly * (size_t)tw + (size_t)lx;
                    if (!crisp[(size_t)(tb.y0 + ly) * (size_t)w + (size_t)gx] || (thin_m && thin_m[li0])) { ly++; continue; }
                    int a = ly;
                    while (ly < th && crisp[(size_t)(tb.y0 + ly) * (size_t)w + (size_t)gx]
                           && !(thin_m && thin_m[(size_t)ly * (size_t)tw + (size_t)lx])) ly++;
                    int rlen = ly - a;
                    uint8_t rl_u8 = (rlen > 255) ? 255u : (uint8_t)rlen;
                    if (rlen <= max_ft_diag) any_thin = 1;
                    for (int qy = a; qy < ly; qy++) run_v[(size_t)qy * (size_t)tw + (size_t)lx] = rl_u8;
                }
            }

            /* Collect thin exterior-connected crisp rim pixels & count per-side crossing segments
             * in O(tw + th). A real panel border produces <= 12 isolated crossings per side;
             * halftone screentones, checkerboards, and thin-run lattices trigger dozens/hundreds
             * of perimeter crossings and are rejected in O(tw + th) before launching rays! */
            int n_rim = 0;
            int side_segs[4] = { 0, 0, 0, 0 };
            if (any_thin) {
                for (int edge = 0; edge < 2; edge++) {
                    int gy = (edge == 0) ? tb.y0 : (tb.y1 - 1);
                    int oy = (edge == 0) ? (gy - 1) : (gy + 1);
                    int ly = gy - tb.y0;
                    if (oy < 0 || oy >= h) continue;
                    int in_seg = 0;
                    for (int lx = 0; lx < tw; lx++) {
                        int gx = tb.x0 + lx;
                        size_t li = (size_t)ly * (size_t)tw + (size_t)lx;
                        int ext = 0;
                        if (crisp[(size_t)gy * (size_t)w + (size_t)gx] && !to_peel[li]) {
                            ext = crisp[(size_t)oy * (size_t)w + (size_t)gx]
                                || (gx > 0 && crisp[(size_t)oy * (size_t)w + (size_t)(gx - 1)])
                                || (gx + 1 < w && crisp[(size_t)oy * (size_t)w + (size_t)(gx + 1)]);
                        }
                        if (ext) {
                            if (!in_seg) { side_segs[edge]++; in_seg = 1; }
                            if (((int)run_h[li] <= max_ft_diag || (int)run_v[li] <= max_ft_diag) && n_rim < rim_cap) {
                                rx_arr[n_rim] = gx; ry_arr[n_rim] = gy; n_rim++;
                            }
                        } else {
                            in_seg = 0;
                        }
                    }
                }
                for (int edge = 0; edge < 2; edge++) {
                    int gx = (edge == 0) ? tb.x0 : (tb.x1 - 1);
                    int ox = (edge == 0) ? (gx - 1) : (gx + 1);
                    int lx = gx - tb.x0;
                    if (ox < 0 || ox >= w) continue;
                    int in_seg = 0;
                    for (int ly = 1; ly + 1 < th; ly++) {
                        int gy = tb.y0 + ly;
                        size_t li = (size_t)ly * (size_t)tw + (size_t)lx;
                        int ext = 0;
                        if (crisp[(size_t)gy * (size_t)w + (size_t)gx] && !to_peel[li]) {
                            ext = crisp[(size_t)gy * (size_t)w + (size_t)ox]
                                || (gy > 0 && crisp[(size_t)(gy - 1) * (size_t)w + (size_t)ox])
                                || (gy + 1 < h && crisp[(size_t)(gy + 1) * (size_t)w + (size_t)ox]);
                        }
                        if (ext) {
                            if (!in_seg) { side_segs[2 + edge]++; in_seg = 1; }
                            if (((int)run_h[li] <= max_ft_diag || (int)run_v[li] <= max_ft_diag) && n_rim < rim_cap) {
                                rx_arr[n_rim] = gx; ry_arr[n_rim] = gy; n_rim++;
                            }
                        } else {
                            in_seg = 0;
                        }
                    }
                }
            }
            if (((side_segs[0] > 12 || side_segs[1] > 12) && (side_segs[2] > 12 || side_segs[3] > 12))
                || side_segs[0] > 28 || side_segs[1] > 28 || side_segs[2] > 28 || side_segs[3] > 28
                || (n_rim > 64 && n_rim * 100 > 45 * rim_cap)
                || n_rim > 128) {
                n_rim = 0;
            }

            /* Single-pass exact-D1 rim-driven straight-ray peeling across all 144 directions:
             * only launches from thin exterior-entering rim pixels (`perp_run <= ft_lim` &
             * inward half-space `n_inward . v > 0`), verifies >= 60% direct centerline hits on
             * sloped rays (blocks halftone/checkerboard bridging) and >= 5px exterior continuation
             * on at least one end (protects tight-box protruding glyphs), and marks `to_peel`
             * read-only along confirmed rim-to-rim rays! */
            for (int d = 0; d < KP_PEEL_NDIRS && n_rim > 0; d++) {
                int dx = dir_dx[d], dy = dir_dy[d];
                int adx = kp_abs_i(dx), ady = kp_abs_i(dy);
                int h_maj = (adx >= ady);
                int maj = h_maj ? adx : ady;
                int mnr = h_maj ? ady : adx;
                int px = h_maj ? 0 : 1, py = h_maj ? 1 : 0;
                int ft_lim = max_ft + (mnr * max_ft) / maj;
                int is_sloped = (dx != 0 && dy != 0);
                int max_steps = (h_maj ? tw : th) + 2;
                const uint8_t *perp_run = h_maj ? run_v : run_h;

                for (int ri = 0; ri < n_rim; ri++) {
                    int gx = rx_arr[ri], gy = ry_arr[ri];
                    int lx0 = gx - tb.x0, ly0 = gy - tb.y0;
                    if ((int)perp_run[(size_t)ly0 * (size_t)tw + (size_t)lx0] > ft_lim) continue;
                    for (int sgn = -1; sgn <= 1; sgn += 2) {
                        int vx = sgn * dx, vy = sgn * dy;
                        int enters = ((gx == tb.x0 && vx > 0) || (gx == tb.x1 - 1 && vx < 0)
                                      || (gy == tb.y0 && vy > 0) || (gy == tb.y1 - 1 && vy < 0));
                        if (!enters) continue;
                        int hit_exit = 0;
                        int direct_hits = 0;
                        int miss_run = 0;
                        for (int s = 1; s <= max_steps; s++) {
                            int nx, ny;
                            if (h_maj) {
                                nx = gx + sgn * s * ((dx > 0) ? 1 : -1);
                                int num = sgn * s * dy;
                                int off = (num >= 0) ? ((2 * num + adx) / (2 * adx))
                                                     : -((-2 * num + adx) / (2 * adx));
                                ny = gy + off;
                            } else {
                                ny = gy + sgn * s * ((dy > 0) ? 1 : -1);
                                int num = sgn * s * dx;
                                int off = (num >= 0) ? ((2 * num + ady) / (2 * ady))
                                                     : -((-2 * num + ady) / (2 * ady));
                                nx = gx + off;
                            }
                            if (nx < tb.x0 || nx >= tb.x1 || ny < tb.y0 || ny >= tb.y1) {
                                int exit_ext = 0;
                                for (int es = 0; es < 5; es++) {
                                    int ts = s + es;
                                    int ex_x, ex_y;
                                    if (h_maj) {
                                        ex_x = gx + sgn * ts * ((dx > 0) ? 1 : -1);
                                        int num = sgn * ts * dy;
                                        int off = (num >= 0) ? ((2 * num + adx) / (2 * adx))
                                                             : -((-2 * num + adx) / (2 * adx));
                                        ex_y = gy + off;
                                    } else {
                                        ex_y = gy + sgn * ts * ((dy > 0) ? 1 : -1);
                                        int num = sgn * ts * dx;
                                        int off = (num >= 0) ? ((2 * num + ady) / (2 * ady))
                                                             : -((-2 * num + ady) / (2 * ady));
                                        ex_x = gx + off;
                                    }
                                    if (ex_x < 0 || ex_x >= w || ex_y < 0 || ex_y >= h) {
                                        if (es > 0) exit_ext = 5;
                                        break;
                                    }
                                    int ok_e = (crisp[(size_t)ex_y * (size_t)w + (size_t)ex_x] != 0u);
                                    if (!ok_e && is_sloped) {
                                        int ax = ex_x + px, ay = ex_y + py;
                                        int bx = ex_x - px, by = ex_y - py;
                                        if ((ax >= 0 && ax < w && ay >= 0 && ay < h && crisp[(size_t)ay * (size_t)w + (size_t)ax])
                                            || (bx >= 0 && bx < w && by >= 0 && by < h && crisp[(size_t)by * (size_t)w + (size_t)bx])) {
                                            ok_e = 1;
                                        }
                                    }
                                    if (!ok_e) break;
                                    exit_ext++;
                                }
                                if (exit_ext >= 1
                                    && (kp_abs_i(nx - gx) + kp_abs_i(ny - gy)) >= 6
                                    && (!is_sloped || direct_hits * 5 >= 3 * (s - 1))) {
                                    int entry_ext = 0;
                                    if (exit_ext < 5) {
                                        for (int es = 1; es <= 5; es++) {
                                            int ex_x, ex_y;
                                            if (h_maj) {
                                                ex_x = gx - sgn * es * ((dx > 0) ? 1 : -1);
                                                int num = -sgn * es * dy;
                                                int off = (num >= 0) ? ((2 * num + adx) / (2 * adx))
                                                                     : -((-2 * num + adx) / (2 * adx));
                                                ex_y = gy + off;
                                            } else {
                                                ex_y = gy - sgn * es * ((dy > 0) ? 1 : -1);
                                                int num = -sgn * es * dx;
                                                int off = (num >= 0) ? ((2 * num + ady) / (2 * ady))
                                                                     : -((-2 * num + ady) / (2 * ady));
                                                ex_x = gx + off;
                                            }
                                            if (ex_x < 0 || ex_x >= w || ex_y < 0 || ex_y >= h) {
                                                if (es > 1) entry_ext = 5;
                                                break;
                                            }
                                            int ok_e = (crisp[(size_t)ex_y * (size_t)w + (size_t)ex_x] != 0u);
                                            if (!ok_e && is_sloped) {
                                                int ax = ex_x + px, ay = ex_y + py;
                                                int bx = ex_x - px, by = ex_y - py;
                                                if ((ax >= 0 && ax < w && ay >= 0 && ay < h && crisp[(size_t)ay * (size_t)w + (size_t)ax])
                                                    || (bx >= 0 && bx < w && by >= 0 && by < h && crisp[(size_t)by * (size_t)w + (size_t)bx])) {
                                                    ok_e = 1;
                                                }
                                            }
                                            if (!ok_e) break;
                                            entry_ext++;
                                        }
                                    }
                                    if (exit_ext >= 5 || entry_ext >= 5) hit_exit = s;
                                }
                                break;
                            }
                            int on_center = (crisp[(size_t)ny * (size_t)w + (size_t)nx] != 0u);
                            int on_line = on_center;
                            if (on_center) {
                                direct_hits++;
                                miss_run = 0;
                            } else if (is_sloped) {
                                int ax = nx + px, ay = ny + py;
                                int bx = nx - px, by = ny - py;
                                if ((ax >= tb.x0 && ax < tb.x1 && ay >= tb.y0 && ay < tb.y1 && crisp[(size_t)ay * (size_t)w + (size_t)ax])
                                    || (bx >= tb.x0 && bx < tb.x1 && by >= tb.y0 && by < tb.y1 && crisp[(size_t)by * (size_t)w + (size_t)bx])) {
                                    on_line = 1;
                                    miss_run++;
                                }
                            }
                            if (!on_line || miss_run > 2) break;
                        }
                        if (hit_exit > 0) {
                            int dk_lo = is_sloped ? -1 : 0;
                            int dk_hi = is_sloped ? 1 : 0;
                            for (int s = 0; s < hit_exit; s++) {
                                int nx, ny;
                                if (h_maj) {
                                    nx = gx + sgn * s * ((dx > 0) ? 1 : -1);
                                    int num = sgn * s * dy;
                                    int off = (num >= 0) ? ((2 * num + adx) / (2 * adx))
                                                         : -((-2 * num + adx) / (2 * adx));
                                    ny = gy + off;
                                } else {
                                    ny = gy + sgn * s * ((dy > 0) ? 1 : -1);
                                    int num = sgn * s * dx;
                                    int off = (num >= 0) ? ((2 * num + ady) / (2 * ady))
                                                         : -((-2 * num + ady) / (2 * ady));
                                    nx = gx + off;
                                }
                                for (int dk = dk_lo; dk <= dk_hi; dk++) {
                                    int ex = nx + dk * px, ey = ny + dk * py;
                                    if (ex < tb.x0 || ex >= tb.x1 || ey < tb.y0 || ey >= tb.y1) continue;
                                    size_t li = (size_t)(ey - tb.y0) * (size_t)tw + (size_t)(ex - tb.x0);
                                    if (crisp[(size_t)ey * (size_t)w + (size_t)ex] && (int)perp_run[li] <= ft_lim) {
                                        to_peel[li] = 1u;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            free(rx_arr);
            free(ry_arr);
            free(run_h);
            free(run_v);

            /* Also peel any `thin_m` hatching stub directly attached to a newly peeled panel border */
            if (thin_m && pbfs) {
                int qh = 0, qt = 0;
                for (int ly = 0; ly < th; ly++) {
                    for (int lx = 0; lx < tw; lx++) {
                        size_t li = (size_t)ly * (size_t)tw + (size_t)lx;
                        if (!thin_m[li] || to_peel[li]) continue;
                        int adj_peel = 0;
                        for (int dy = -1; dy <= 1 && !adj_peel; dy++) {
                            int ny = ly + dy;
                            if (ny < 0 || ny >= th) continue;
                            for (int dx = -1; dx <= 1; dx++) {
                                int nx = lx + dx;
                                if (nx < 0 || nx >= tw) continue;
                                if (to_peel[(size_t)ny * (size_t)tw + (size_t)nx]) { adj_peel = 1; break; }
                            }
                        }
                        if (adj_peel) {
                            to_peel[li] = 1u;
                            pbfs[qt++] = (int32_t)li;
                        }
                    }
                }
                while (qh < qt) {
                    int32_t cur = pbfs[qh++];
                    int cx = (int)(cur % tw), cy = (int)(cur / tw);
                    for (int dy = -1; dy <= 1; dy++) {
                        int ny = cy + dy;
                        if (ny < 0 || ny >= th) continue;
                        for (int dx = -1; dx <= 1; dx++) {
                            if (dx == 0 && dy == 0) continue;
                            int nx = cx + dx;
                            if (nx < 0 || nx >= tw) continue;
                            size_t ni = (size_t)ny * (size_t)tw + (size_t)nx;
                            if (thin_m[ni] && !to_peel[ni]) {
                                to_peel[ni] = 1u;
                                pbfs[qt++] = (int32_t)ni;
                            }
                        }
                    }
                }
            }
            free(thin_m);
            free(pbfs);

            int kept_pre = 0;
            for (int ly = 0; ly < th; ly++) {
                int gy = tb.y0 + ly;
                const uint8_t *cr = crisp + (size_t)gy * (size_t)w + (size_t)tb.x0;
                const int32_t *ar = atom_id + (size_t)gy * (size_t)w + (size_t)tb.x0;
                const uint8_t *pr = to_peel + (size_t)ly * (size_t)tw;
                uint8_t *lmr = lmask + (size_t)ly * (size_t)tw;
                for (int lx = 0; lx < tw; lx++) {
                    if (cr[lx] && ar[lx] == 0 && !pr[lx]) {
                        lmr[lx] = 1u;
                        kept_pre++;
                    }
                }
            }

            if (kept_pre >= 12) {
                int nlc = 0;
                int *lcbox = kp_seg_cc_label_dyn(lmask, tw, th, llbl, 128, 4096, &nlc);
                if (lcbox) {
                    int32_t aid_use = t_clus_aid[tc];
                    int total_acc = 0;
                    uint8_t *acc_cc = (uint8_t *)calloc((size_t)kp_max_i(1, nlc), 1u);
                    if (acc_cc) {
                        uint32_t box_hist[256];
                        memset(box_hist, 0, sizeof(box_hist));
                        uint32_t box_tot = 0u;
                        for (int ci = 0; ci < nlc; ci++) {
                            int lx0 = lcbox[ci * 5 + 0], ly0 = lcbox[ci * 5 + 1];
                            int lx1 = lcbox[ci * 5 + 2], ly1 = lcbox[ci * 5 + 3];
                            int ca = lcbox[ci * 5 + 4];
                            if (ca < 8) continue;
                            int32_t cid = (int32_t)(ci + 1);
                            int ext_touch = 0;
                            for (int ly = ly0; ly < ly1; ly++) {
                                const int32_t *lr = llbl + (size_t)ly * (size_t)tw;
                                int gy = tb.y0 + ly;
                                for (int lx = lx0; lx < lx1; lx++) {
                                    if (lr[lx] != cid) continue;
                                    int gx = tb.x0 + lx;
                                    int touches = 0;
                                    if (lx == 0 && gx > 0 && crisp[(size_t)gy * (size_t)w + (size_t)(gx - 1)]) touches = 1;
                                    else if (lx == tw - 1 && gx + 1 < w && crisp[(size_t)gy * (size_t)w + (size_t)(gx + 1)]) touches = 1;
                                    else if (ly == 0 && gy > 0 && crisp[(size_t)(gy - 1) * (size_t)w + (size_t)gx]) touches = 1;
                                    else if (ly == th - 1 && gy + 1 < h && crisp[(size_t)(gy + 1) * (size_t)w + (size_t)gx]) touches = 1;
                                    if (touches) ext_touch++;
                                }
                            }
                            /* Reject external hair/artwork blobs protruding into tb's edge */
                            if (ext_touch == 0 || (ca >= 32 && ext_touch < 10 && ext_touch * 100 < 10 * ca)) {
                                acc_cc[ci] = 1u;
                                total_acc += ca;
                                if (ca >= 24) {
                                    for (int ly = ly0; ly < ly1; ly++) {
                                        const int32_t *lr = llbl + (size_t)ly * (size_t)tw;
                                        const uint8_t *gr = g_eff + (size_t)(tb.y0 + ly) * (size_t)w + (size_t)tb.x0;
                                        for (int lx = lx0; lx < lx1; lx++) {
                                            if (lr[lx] == cid) { box_hist[gr[lx]]++; box_tot++; }
                                        }
                                    }
                                }
                            }
                        }
                        /* Photometrically relative background-shading sliver rejection: if `tb` contains
                         * crisp high-contrast lettering (e.g. jet-black display titles), discard soft gray
                         * background hair/shading slivers inside `tb`'s rectangular margin (> 65 luma softer
                         * than the box's own 25th-percentile ink!) while preserving uniform gray katakana! */
                        if (box_tot >= 64u || nt_all > 0) {
                            int box_ref_g = tb_ref_g[ti];
                            if (box_tot >= 64u) {
                                uint32_t target_q = is_dark ? ((box_tot * 3u) / 4u) : (box_tot / 4u);
                                uint32_t acc_h = 0u;
                                int rem_ref_g = is_dark ? 255 : 0;
                                for (int b = 0; b < 256; b++) {
                                    acc_h += box_hist[b];
                                    if (acc_h > target_q) { rem_ref_g = b; break; }
                                }
                                box_ref_g = is_dark ? kp_max_i(box_ref_g, rem_ref_g) : kp_min_i(box_ref_g, rem_ref_g);
                            }
                            for (int ci = 0; ci < nlc; ci++) {
                                if (!acc_cc[ci]) continue;
                                int lx0 = lcbox[ci * 5 + 0], ly0 = lcbox[ci * 5 + 1];
                                int lx1 = lcbox[ci * 5 + 2], ly1 = lcbox[ci * 5 + 3];
                                int ca = lcbox[ci * 5 + 4];
                                int32_t cid = (int32_t)(ci + 1);
                                int64_t sum_g = 0;
                                for (int ly = ly0; ly < ly1; ly++) {
                                    const int32_t *lr = llbl + (size_t)ly * (size_t)tw;
                                    const uint8_t *gr = g_eff + (size_t)(tb.y0 + ly) * (size_t)w + (size_t)tb.x0;
                                    for (int lx = lx0; lx < lx1; lx++) if (lr[lx] == cid) sum_g += (int64_t)gr[lx];
                                }
                                int cc_mean = (int)(sum_g / (int64_t)kp_max_i(1, ca));
                                int soft_bg = is_dark
                                    ? (cc_mean + 65 < box_ref_g && cc_mean <= 180)
                                    : (cc_mean > box_ref_g + 65 && cc_mean >= 75);
                                if (soft_bg) {
                                    acc_cc[ci] = 0u;
                                    total_acc -= ca;
                                }
                            }
                        }
                        if (total_acc >= 12) {
                            if (aid_use == 0 && n_atoms + 1 < max_atoms) {
                                aid_use = (int32_t)(++n_atoms);
                                t_clus_aid[tc] = aid_use;
                                atom_kind[aid_use] = 2u;
                            }
                            if (aid_use > 0) {
                                for (int ly = 0; ly < th; ly++) {
                                    const int32_t *lr = llbl + (size_t)ly * (size_t)tw;
                                    int32_t *ar = atom_id + (size_t)(tb.y0 + ly) * (size_t)w + (size_t)tb.x0;
                                    for (int lx = 0; lx < tw; lx++) {
                                        int32_t c = lr[lx];
                                        if (c > 0 && c <= nlc && acc_cc[c - 1] && ar[lx] == 0) {
                                            ar[lx] = aid_use;
                                        }
                                    }
                                }
                            }
                        }
                        free(acc_cc);
                    }
                    free(lcbox);
                }
            }
            free(lmask); free(to_peel); free(llbl);
        }
    }

    *out_n_atoms = n_atoms;
    return 0;
}

/* Stage 3C: Unpredicted outlined cross-seam SFX & balloons (photometric dual on light & dark pages).
 * Runs AFTER drawn frame-wall snapping so blurry stride-8 mask skirts behind unbroken drawn
 * panel borders never masquerade as cross-seam cavities. Requires the UN-DILATED interior
 * cavity (`elbl == cid`) to hold confident strictly-dominant probability (`pm >= 145` and
 * `pm[k] > pm[other]`) from BOTH panels, and stamps clusters in exact-D1 canonical order! */
int kp_seg_contract_outlined_sfx_atoms(
    const uint8_t *g_eff, int is_dark, int w, int h, int rtl,
    const kp_spmask_t *p_arr, int K,
    int32_t *atom_id, uint8_t *atom_kind, int max_atoms, int *io_n_atoms,
    int32_t *scratch_i32, uint8_t *scratch_u8_a, uint8_t *scratch_u8_b
) {
    int n_atoms = *io_n_atoms;
    if (K < 2 || w <= 0 || h <= 0 || n_atoms + 1 >= max_atoms) return 0;
    size_t np = (size_t)w * (size_t)h;
    uint8_t *bar_d = scratch_u8_a;
    uint8_t *enc_d = scratch_u8_b;
    int32_t *elbl = scratch_i32;
    if (!bar_d || !enc_d || !elbl) return -1;
    int have_enc = 0;
    if (is_dark) {
        for (size_t i = 0; i < np; i++) bar_d[i] = (g_eff[i] > 80u) ? 1u : 0u;
    } else {
        for (size_t i = 0; i < np; i++) bar_d[i] = (g_eff[i] < 175u) ? 1u : 0u;
    }
    if (flood_fill_exterior_u8(bar_d, NULL, enc_d, w, h) == 0) {
        if (is_dark) {
            for (size_t i = 0; i < np; i++) enc_d[i] = (enc_d[i] && g_eff[i] <= 55u) ? 1u : 0u;
        } else {
            for (size_t i = 0; i < np; i++) enc_d[i] = (enc_d[i] && g_eff[i] >= 200u) ? 1u : 0u;
        }
        have_enc = 1;
    }
    if (have_enc) {
        int nec = 0;
        int *ecbox = kp_seg_cc_label_dyn(enc_d, w, h, elbl, 512, 16384, &nec);
        if (ecbox && nec > 0) {
            int64_t min_cav = kp_max_i64(120, (int64_t)np / 10000LL);
            int64_t max_cav = ((int64_t)np * 4LL) / 100LL;
            int max_cw = (w * 45) / 100, max_ch = (h * 45) / 100;
            int clus_gap = kp_clamp_i(kp_min_i(w, h) / 36, 18, 32);

            typedef struct {
                int32_t cid;
                kp_sbox_t box;
                int pa, pb;
                int64_t area;
                int par;
                int32_t aid;
            } kp_sfx3c_t;
            int cap_cands = kp_min_i(nec, 4096);
            kp_sfx3c_t *cands = (kp_sfx3c_t *)kp_malloc_n((size_t)cap_cands, sizeof(kp_sfx3c_t));
            uint8_t *clus_confirmed = (uint8_t *)calloc((size_t)cap_cands, 1u);
            kp_sbox_t *clus_box = (kp_sbox_t *)kp_malloc_n((size_t)cap_cands, sizeof(kp_sbox_t));
            int64_t *clus_area = (int64_t *)calloc((size_t)cap_cands, sizeof(int64_t));
            int *root_order = (int *)kp_malloc_n((size_t)cap_cands, sizeof(int));
            int n_cands = 0;
            if (cands && clus_confirmed && clus_box && clus_area && root_order) {
                static const int d4x[4] = {-1, 1, 0, 0};
                static const int d4y[4] = {0, 0, -1, 1};
                for (int ci = 0; ci < nec && n_cands < cap_cands; ci++) {
                    int bx0 = ecbox[ci * 5 + 0], by0 = ecbox[ci * 5 + 1];
                    int bx1 = ecbox[ci * 5 + 2], by1 = ecbox[ci * 5 + 3];
                    int64_t ca = (int64_t)ecbox[ci * 5 + 4];
                    int cw = bx1 - bx0, ch = by1 - by0;
                    if (ca < min_cav || ca > max_cav || cw > max_cw || ch > max_ch) continue;
                    if (bx0 <= 1 || by0 <= 1 || bx1 >= w - 1 || by1 >= h - 1) continue;
                    /* Reject thin background hatching slits (aspect > 4.5:1) */
                    int mx_d = kp_max_i(cw, ch), mn_d = kp_max_i(1, kp_min_i(cw, ch));
                    if ((int64_t)mx_d * 10LL > 45LL * (int64_t)mn_d) continue;
                    /* Stage 3C requires >= 1 overlapping panel (cav_dom >= 24) and >= 2 distinct
                     * panels within exact +12px support (`p_near` scans [bx0-12..bx1+12]). */
                    int near_k[KP_SEG_MAX_PANELS];
                    int ov_k[KP_SEG_MAX_PANELS];
                    int n_near_p = 0, n_ov = 0;
                    for (int k = 0; k < K; k++) {
                        kp_sbox_t bk = p_arr[k].box, nz = p_arr[k].nz_box;
                        int kx0 = kp_min_i(bk.x0, nz.x0), ky0 = kp_min_i(bk.y0, nz.y0);
                        int kx1 = kp_max_i(bk.x1, nz.x1), ky1 = kp_max_i(bk.y1, nz.y1);
                        if (kx1 > bx0 - 12 && kx0 < bx1 + 12 && ky1 > by0 - 12 && ky0 < by1 + 12) {
                            near_k[n_near_p++] = k;
                            if (kx1 > bx0 && kx0 < bx1 && ky1 > by0 && ky0 < by1) ov_k[n_ov++] = k;
                        }
                    }
                    if (n_near_p < 2 || n_ov < 1) continue;
                    int32_t cid = (int32_t)(ci + 1);
                    int64_t owned_px = 0, rim_tot = 0, rim_crisp = 0, rim_in_atom = 0;
                    int64_t cav_h145[KP_SEG_MAX_PANELS], cav_dom[KP_SEG_MAX_PANELS];
                    memset(cav_h145, 0, sizeof(cav_h145));
                    memset(cav_dom, 0, sizeof(cav_dom));
                    int has_prev_atoms = (n_atoms > 0);
                    for (int y = by0; y < by1; y++) {
                        const int32_t *lr = elbl + (size_t)y * (size_t)w;
                        const int32_t *ar = has_prev_atoms ? (atom_id + (size_t)y * (size_t)w) : NULL;
                        size_t grow = (size_t)y * (size_t)w;
                        for (int x = bx0; x < bx1; x++) {
                            if (lr[x] != cid) continue;
                            if (ar && ar[x] != 0) owned_px++;
                            size_t gi = grow + (size_t)x;
                            int b_k = -1;
                            uint8_t b_v = 0u, s_v = 0u;
                            for (int oi = 0; oi < n_ov; oi++) {
                                int k = ov_k[oi];
                                uint8_t pv = p_arr[k].pm[gi];
                                if (pv >= 145u) cav_h145[k]++;
                                if (pv > b_v) { s_v = b_v; b_v = pv; b_k = k; }
                                else if (pv > s_v) { s_v = pv; }
                            }
                            if (b_k >= 0 && b_v >= 145u && b_v > s_v) cav_dom[b_k]++;
                            for (int d = 0; d < 4; d++) {
                                int nx = x + d4x[d], ny = y + d4y[d];
                                size_t ni = (size_t)ny * (size_t)w + (size_t)nx;
                                if (elbl[ni] != cid) {
                                    rim_tot++;
                                    if (has_prev_atoms && atom_id[ni] != 0) rim_in_atom++;
                                    int nx2 = kp_clamp_i(x + 2 * d4x[d], 0, w - 1);
                                    int ny2 = kp_clamp_i(y + 2 * d4y[d], 0, h - 1);
                                    uint8_t v1 = g_eff[ni], v2 = g_eff[(size_t)ny2 * (size_t)w + (size_t)nx2];
                                    if (is_dark ? (v1 > 110u || v2 > 110u) : (v1 < 145u || v2 < 145u)) {
                                        rim_crisp++;
                                    }
                                }
                            }
                        }
                    }
                    /* Require crisp outline, NOT a white gutter pocket trapped between
                     * already-contracted dark SFX strokes (`rim_in_atom < 35%`), legible
                     * interior width (`3*Area >= 4*Rim4`), AND >= 24 strictly dominant interior
                     * pixels in at least one panel BEFORE running the 5-step ROI dilation! */
                    if (owned_px * 4LL >= ca || rim_tot < 16 || rim_crisp * 100LL < 70LL * rim_tot
                        || rim_in_atom * 100LL >= 35LL * rim_tot || 3LL * ca < 4LL * rim_tot) continue;
                    int has_dom24 = 0;
                    for (int oi = 0; oi < n_ov; oi++) {
                        if (cav_dom[ov_k[oi]] >= 24) { has_dom24 = 1; break; }
                    }
                    if (!has_dom24) continue;

                    /* Expand bounded 5px outline wavefront inside padded local ROI */
                    int rx0 = kp_max_i(0, bx0 - 8), ry0 = kp_max_i(0, by0 - 8);
                    int rx1 = kp_min_i(w, bx1 + 8), ry1 = kp_min_i(h, by1 + 8);
                    int rw = rx1 - rx0, rh = ry1 - ry0;
                    size_t rsz = (size_t)rw * (size_t)rh;
                    uint8_t *wa = (uint8_t *)calloc(rsz, 1u);
                    uint8_t *wb = (uint8_t *)malloc(rsz);
                    if (!wa || !wb) { free(wa); free(wb); continue; }
                    for (int y = by0; y < by1; y++) {
                        const int32_t *lr = elbl + (size_t)y * (size_t)w;
                        uint8_t *wr = wa + (size_t)(y - ry0) * (size_t)rw;
                        for (int x = bx0; x < bx1; x++) if (lr[x] == cid) wr[x - rx0] = 1u;
                    }
                    for (int step = 0; step < 5; step++) {
                        memcpy(wb, wa, rsz);
                        for (int ly = 0; ly < rh; ly++) {
                            const uint8_t *gr = g_eff + (size_t)(ry0 + ly) * (size_t)w + (size_t)rx0;
                            int yn0 = (ly > 0) ? ly - 1 : 0, yn1 = (ly + 1 < rh) ? ly + 1 : rh - 1;
                            for (int lx = 0; lx < rw; lx++) {
                                size_t li = (size_t)ly * (size_t)rw + (size_t)lx;
                                if (wa[li] || (is_dark ? (gr[lx] < 90u) : (gr[lx] >= 165u))) continue;
                                int xn0 = (lx > 0) ? lx - 1 : 0, xn1 = (lx + 1 < rw) ? lx + 1 : rw - 1;
                                int adj = 0;
                                for (int ny = yn0; ny <= yn1 && !adj; ny++) {
                                    const uint8_t *arw = wa + (size_t)ny * (size_t)rw;
                                    for (int nx = xn0; nx <= xn1; nx++) if (arw[nx]) { adj = 1; break; }
                                }
                                if (adj) wb[li] = 1u;
                            }
                        }
                        uint8_t *sw = wa; wa = wb; wb = sw;
                    }
                    int64_t p_hits[KP_SEG_MAX_PANELS];
                    memset(p_hits, 0, sizeof(p_hits));
                    for (int ly = 0; ly < rh; ly++) {
                        size_t grow = (size_t)(ry0 + ly) * (size_t)w + (size_t)rx0;
                        const uint8_t *wr = wa + (size_t)ly * (size_t)rw;
                        for (int lx = 0; lx < rw; lx++) {
                            if (!wr[lx]) continue;
                            size_t gi = grow + (size_t)lx;
                            for (int ni = 0; ni < n_near_p; ni++) {
                                int k = near_k[ni];
                                if (p_arr[k].pm[gi] >= 110u) p_hits[k]++;
                            }
                        }
                    }
                    int k1 = -1, k2 = -1;
                    int64_t h1 = 0, h2 = 0;
                    for (int ni = 0; ni < n_near_p; ni++) {
                        int k = near_k[ni];
                        if (p_hits[k] > h1) { h2 = h1; k2 = k1; h1 = p_hits[k]; k1 = k; }
                        else if (p_hits[k] > h2) { h2 = p_hits[k]; k2 = k; }
                    }
                    /* Require BOTH panels to STRICTLY DOMINATE (`pm[k] > pm[other]`, >= 145) pixels
                     * of the UN-DILATED interior cavity itself (rejects windows inside Panel A merely
                     * grazed by Panel B's overlapping blurry skirt across a slanted seam!), >= 20%
                     * of the cavity inside confident panel territory, and minor panel >= 8%! */
                    int confirmed_cross = (k1 >= 0 && k2 >= 0 && h1 >= 24 && h2 >= 20
                                           && h2 * 100LL >= 8LL * (h1 + h2)
                                           && cav_dom[k1] >= 24 && cav_dom[k2] >= 4
                                           && (cav_h145[k1] + cav_h145[k2]) * 100LL >= 20LL * ca);
                    if (!confirmed_cross && k1 >= 0 && h1 >= 24 && cav_dom[k1] >= 24) {
                        int64_t p_near[KP_SEG_MAX_PANELS];
                        memset(p_near, 0, sizeof(p_near));
                        int nx0 = kp_max_i(0, bx0 - 12), ny0 = kp_max_i(0, by0 - 12);
                        int nx1 = kp_min_i(w, bx1 + 12), ny1 = kp_min_i(h, by1 + 12);
                        for (int y = ny0; y < ny1; y++) {
                            size_t grow = (size_t)y * (size_t)w;
                            for (int x = nx0; x < nx1; x++) {
                                size_t gi = grow + (size_t)x;
                                for (int ni = 0; ni < n_near_p; ni++) {
                                    int k = near_k[ni];
                                    if (k != k1 && p_arr[k].pm[gi] >= 110u) p_near[k]++;
                                }
                            }
                        }
                        int best_nk = -1;
                        int64_t best_nh = 0;
                        for (int ni = 0; ni < n_near_p; ni++) {
                            int k = near_k[ni];
                            if (k != k1 && p_near[k] > best_nh) { best_nh = p_near[k]; best_nk = k; }
                        }
                        if (best_nk >= 0 && best_nh >= 48) k2 = best_nk;
                        else k2 = -1;
                    } else if (!confirmed_cross) {
                        k2 = -1;
                    }
                    free(wa); free(wb);
                    if (k1 >= 0 && k2 >= 0) {
                        int pa = (k1 < k2) ? k1 : k2;
                        int pb = (k1 < k2) ? k2 : k1;
                        int64_t a_pa = kp_max_i64(1, p_arr[pa].area);
                        int64_t a_pb = kp_max_i64(1, p_arr[pb].area);
                        if (ca * 100LL < 35LL * a_pa && ca * 100LL < 35LL * a_pb) {
                            cands[n_cands].cid = cid;
                            cands[n_cands].box = kp_sbox_mk(bx0, by0, bx1, by1);
                            cands[n_cands].pa = pa;
                            cands[n_cands].pb = pb;
                            cands[n_cands].area = confirmed_cross ? ca : -ca;
                            cands[n_cands].par = n_cands;
                            cands[n_cands].aid = 0;
                            n_cands++;
                        }
                    }
                }

                /* Exact-D1 order-independent union-find clustering of adjacent same-seam outlined SFX */
                for (int i = 0; i < n_cands; i++) {
                    for (int j = i + 1; j < n_cands; j++) {
                        if (cands[i].pa != cands[j].pa || cands[i].pb != cands[j].pb) continue;
                        int dx = kp_max_i(0, kp_max_i(cands[i].box.x0 - cands[j].box.x1,
                                                      cands[j].box.x0 - cands[i].box.x1));
                        int dy = kp_max_i(0, kp_max_i(cands[i].box.y0 - cands[j].box.y1,
                                                      cands[j].box.y0 - cands[i].box.y1));
                        if (dx <= clus_gap && dy <= clus_gap) {
                            int ri = i, rj = j;
                            while (cands[ri].par != ri) ri = cands[ri].par;
                            while (cands[rj].par != rj) rj = cands[rj].par;
                            if (ri != rj) {
                                if (ri < rj) cands[rj].par = ri;
                                else cands[ri].par = rj;
                            }
                        }
                    }
                }
                for (int i = 0; i < n_cands; i++) {
                    clus_box[i] = kp_sbox_mk(w, h, 0, 0);
                    clus_area[i] = 0;
                }
                for (int i = 0; i < n_cands; i++) {
                    int r = i;
                    while (cands[r].par != r) r = cands[r].par;
                    if (cands[i].area > 0) clus_confirmed[r] = 1u;
                    int64_t aa = (cands[i].area > 0) ? cands[i].area : -cands[i].area;
                    clus_area[r] += aa;
                    if (cands[i].box.x0 < clus_box[r].x0) clus_box[r].x0 = cands[i].box.x0;
                    if (cands[i].box.y0 < clus_box[r].y0) clus_box[r].y0 = cands[i].box.y0;
                    if (cands[i].box.x1 > clus_box[r].x1) clus_box[r].x1 = cands[i].box.x1;
                    if (cands[i].box.y1 > clus_box[r].y1) clus_box[r].y1 = cands[i].box.y1;
                }
                /* Sort confirmed cluster roots in exact-D1 canonical order BEFORE stamping! */
                int n_roots = 0;
                for (int i = 0; i < n_cands; i++) {
                    if (cands[i].par == i && clus_confirmed[i]) root_order[n_roots++] = i;
                }
                for (int i = 1; i < n_roots; i++) {
                    int rk = root_order[i];
                    int qk = (clus_area[rk] > 2147483647LL) ? 2147483647 : (int)clus_area[rk];
                    int j = i - 1;
                    while (j >= 0) {
                        int rj = root_order[j];
                        int qj = (clus_area[rj] > 2147483647LL) ? 2147483647 : (int)clus_area[rj];
                        if (kp_seg_box_less_d1(clus_box[rk], qk, clus_box[rj], qj, w, rtl)) {
                            root_order[j + 1] = root_order[j];
                            j--;
                        } else break;
                    }
                    root_order[j + 1] = rk;
                }

                /* Materialize each confirmed Stage 3C cluster in canonical D1 order */
                for (int ri = 0; ri < n_roots; ri++) {
                    int r = root_order[ri];
                    if (n_atoms + 1 >= max_atoms) break;
                    int32_t aid_use = (int32_t)(++n_atoms);
                    cands[r].aid = aid_use;
                    atom_kind[aid_use] = 1u;
                    for (int i = 0; i < n_cands; i++) {
                        int cr = i;
                        while (cands[cr].par != cr) cr = cands[cr].par;
                        if (cr != r) continue;
                        int32_t cid = cands[i].cid;
                        int bx0 = cands[i].box.x0, by0 = cands[i].box.y0;
                        int bx1 = cands[i].box.x1, by1 = cands[i].box.y1;
                        int rx0 = kp_max_i(0, bx0 - 8), ry0 = kp_max_i(0, by0 - 8);
                        int rx1 = kp_min_i(w, bx1 + 8), ry1 = kp_min_i(h, by1 + 8);
                        int rw = rx1 - rx0, rh = ry1 - ry0;
                        size_t rsz = (size_t)rw * (size_t)rh;
                        uint8_t *wa = (uint8_t *)calloc(rsz, 1u);
                        uint8_t *wb = (uint8_t *)malloc(rsz);
                        if (!wa || !wb) { free(wa); free(wb); continue; }
                        for (int y = by0; y < by1; y++) {
                            const int32_t *lr = elbl + (size_t)y * (size_t)w;
                            uint8_t *wr = wa + (size_t)(y - ry0) * (size_t)rw;
                            for (int x = bx0; x < bx1; x++) if (lr[x] == cid) wr[x - rx0] = 1u;
                        }
                        for (int step = 0; step < 5; step++) {
                            memcpy(wb, wa, rsz);
                            for (int ly = 0; ly < rh; ly++) {
                                const uint8_t *gr = g_eff + (size_t)(ry0 + ly) * (size_t)w + (size_t)rx0;
                                int yn0 = (ly > 0) ? ly - 1 : 0, yn1 = (ly + 1 < rh) ? ly + 1 : rh - 1;
                                for (int lx = 0; lx < rw; lx++) {
                                    size_t li = (size_t)ly * (size_t)rw + (size_t)lx;
                                    if (wa[li] || (is_dark ? (gr[lx] < 90u) : (gr[lx] >= 165u))) continue;
                                    int xn0 = (lx > 0) ? lx - 1 : 0, xn1 = (lx + 1 < rw) ? lx + 1 : rw - 1;
                                    int adj = 0;
                                    for (int ny = yn0; ny <= yn1 && !adj; ny++) {
                                        const uint8_t *arw = wa + (size_t)ny * (size_t)rw;
                                        for (int nx = xn0; nx <= xn1; nx++) if (arw[nx]) { adj = 1; break; }
                                    }
                                    if (adj) wb[li] = 1u;
                                }
                            }
                            uint8_t *sw = wa; wa = wb; wb = sw;
                        }
                        for (int ly = 0; ly < rh; ly++) {
                            int32_t *ar = atom_id + (size_t)(ry0 + ly) * (size_t)w + (size_t)rx0;
                            const uint8_t *wr = wa + (size_t)ly * (size_t)rw;
                            for (int lx = 0; lx < rw; lx++) {
                                if (wr[lx] && ar[lx] == 0) ar[lx] = aid_use;
                            }
                        }
                        free(wa); free(wb);
                    }
                }
            }
            free(cands);
            free(clus_confirmed);
            free(clus_box);
            free(clus_area);
            free(root_order);
        }
        free(ecbox);
    }
    *io_n_atoms = n_atoms;
    return 0;
}

/* =========================================================================
 * Stage 3D: Exact-D1 2D Character-Cell & Local-Anisotropic-Graph Gutter-Note
 * Atom Contraction (Horizontal `4u` & Vertical `5u`)
 *
 * Runs AFTER drawn frame-wall snapping & enclosed-cavity completion so panel
 * interiors have `pm >= 160` while inter-panel gutters & outer margins stay
 * outside (`pm < 160`).
 *
 * Architecture (5 orthogonal, exact-D1, O(N log N) stages — zero competing
 * 1D axis-aligned pipelines and zero ad-hoc arbitration flag webs):
 *   1. Exterior Gutter Masking & Candidate Collection (`in_panel`, `crisp`,
 *      gutter `2u` detection, non-solid/non-rule exterior glyph CCs + sub-em
 *      radicals/dakuten/satellites).
 *   2. Exact-D1 2D Character-Cell Consolidation (gap-ordered synchronous UF
 *      collapsing multi-part CJK kanji `時`/`街`/`語`/`動`, thin `< min_ch`
 *      radicals `亻+木`, dakuten `゛`, and `i`/`j` dots into uniform 2D cells
 *      BEFORE any chain or orientation analysis).
 *   3. Exact-D1 2D 4-Neighbor Graph & Continuity-Cut H/V Chains (mutual
 *      nearest-neighbor links across ±3.5° skew, staggered Y, and 1px AA;
 *      vertical chain cuts at inter-block H-header/footer discontinuities).
 *   4. 2D Block Grouping & Single-Criterion Gestalt Orientation Arbitration
 *      (local pairwise `med_dx` vs `med_dy`, furigana/ruby absorption,
 *      top-flush narrow-kana & 1-char stub inclusion, true gutter confinement,
 *      per-cell local exterior white-halo & masked-phrase continuation guards).
 *   5. Satellite Attachment & Unified Single-Pass Halo Stamping (`4u`/`5u`
 *      + strict-majority `2u` handoff/detach + 3-pass AA halo absorption).
 * ========================================================================= */

typedef struct {
    int32_t cid;
    int x0, y0, x1, y1;
    int area;
    uint8_t flags; /* bit0: H-core, bit1: V-core, bit2: sub-em/sat, bit3: hollow */
} kp_gn_cc_t;

typedef struct {
    int x0, y0, x1, y1;
    int area;
    int n_ccs;
    int max_tr;
    int cc_head;   /* linked list of `cands` indices via `cand_next` */
    uint8_t flags; /* bit0: H-elig, bit1: V-elig, bit2: hollow-only */
} kp_gn_cell_t;

typedef struct {
    int u, v;
    int dist;
    int pad;
} kp_gn_pair_t;

static int kp_gn_uf_find(int *par, int x) {
    int r = x;
    while (par[r] != r) r = par[r];
    while (par[x] != r) { int n = par[x]; par[x] = r; x = n; }
    return r;
}

static void kp_gn_uf_union(int *par, int a, int b) {
    int ra = kp_gn_uf_find(par, a), rb = kp_gn_uf_find(par, b);
    if (ra != rb) {
        if (ra < rb) par[rb] = ra;
        else par[ra] = rb;
    }
}

static void kp_gn_heapsort_ints(int *arr, int n) {
    for (int start = n / 2 - 1; start >= 0; start--) {
        int root = start;
        for (;;) {
            int child = root * 2 + 1;
            if (child >= n) break;
            if (child + 1 < n && arr[child] < arr[child + 1]) child++;
            if (arr[root] < arr[child]) {
                int t = arr[root]; arr[root] = arr[child]; arr[child] = t;
                root = child;
            } else break;
        }
    }
    for (int end = n - 1; end > 0; end--) {
        int t = arr[0]; arr[0] = arr[end]; arr[end] = t;
        int root = 0;
        for (;;) {
            int child = root * 2 + 1;
            if (child >= end) break;
            if (child + 1 < end && arr[child] < arr[child + 1]) child++;
            if (arr[root] < arr[child]) {
                int t2 = arr[root]; arr[root] = arr[child]; arr[child] = t2;
                root = child;
            } else break;
        }
    }
}

static void kp_gn_heapsort_pairs(kp_gn_pair_t *arr, int n) {
    for (int start = n / 2 - 1; start >= 0; start--) {
        int root = start;
        for (;;) {
            int child = root * 2 + 1;
            if (child >= n) break;
            if (child + 1 < n && arr[child].dist < arr[child + 1].dist) child++;
            if (arr[root].dist < arr[child].dist) {
                kp_gn_pair_t t = arr[root]; arr[root] = arr[child]; arr[child] = t;
                root = child;
            } else break;
        }
    }
    for (int end = n - 1; end > 0; end--) {
        kp_gn_pair_t t = arr[0]; arr[0] = arr[end]; arr[end] = t;
        int root = 0;
        for (;;) {
            int child = root * 2 + 1;
            if (child >= end) break;
            if (child + 1 < end && arr[child].dist < arr[child + 1].dist) child++;
            if (arr[root].dist < arr[child].dist) {
                kp_gn_pair_t t2 = arr[root]; arr[root] = arr[child]; arr[child] = t2;
                root = child;
            } else break;
        }
    }
}

static void kp_gn_heapsort_blks_d1(
    int *idx, int n, const kp_sbox_t *blk_box, const int *blk_area, int w, int rtl
) {
    for (int start = n / 2 - 1; start >= 0; start--) {
        int root = start;
        for (;;) {
            int child = 2 * root + 1;
            if (child >= n) break;
            if (child + 1 < n && kp_seg_box_less_d1(blk_box[idx[child]], blk_area[idx[child]],
                                                    blk_box[idx[child + 1]], blk_area[idx[child + 1]], w, rtl)) {
                child++;
            }
            if (kp_seg_box_less_d1(blk_box[idx[root]], blk_area[idx[root]],
                                   blk_box[idx[child]], blk_area[idx[child]], w, rtl)) {
                int tmp = idx[root]; idx[root] = idx[child]; idx[child] = tmp;
                root = child;
            } else break;
        }
    }
    for (int end = n - 1; end > 0; end--) {
        int tmp = idx[0]; idx[0] = idx[end]; idx[end] = tmp;
        int root = 0;
        for (;;) {
            int child = 2 * root + 1;
            if (child >= end) break;
            if (child + 1 < end && kp_seg_box_less_d1(blk_box[idx[child]], blk_area[idx[child]],
                                                      blk_box[idx[child + 1]], blk_area[idx[child + 1]], w, rtl)) {
                child++;
            }
            if (kp_seg_box_less_d1(blk_box[idx[root]], blk_area[idx[root]],
                                   blk_box[idx[child]], blk_area[idx[child]], w, rtl)) {
                int t2 = idx[root]; idx[root] = idx[child]; idx[child] = t2;
                root = child;
            } else break;
        }
    }
}

static int64_t kp_gn_cc_box_dist2(const int *cbox, int ci, kp_sbox_t b) {
    int cx0 = cbox[ci * 5 + 0], cy0 = cbox[ci * 5 + 1];
    int cx1 = cbox[ci * 5 + 2], cy1 = cbox[ci * 5 + 3];
    int64_t gx = (int64_t)kp_max_i(0, kp_max_i(b.x0 - cx1, cx0 - b.x1));
    int64_t gy = (int64_t)kp_max_i(0, kp_max_i(b.y0 - cy1, cy0 - b.y1));
    return gx * gx + gy * gy;
}

static inline int kp_gn_is_solid_block(int cw, int ch, int ca, int solid_min_dim) {
    int64_t bbox_a = (int64_t)cw * (int64_t)ch;
    return (cw >= solid_min_dim && ch >= solid_min_dim
            && kp_min_i(cw, ch) * 3 >= 2 * kp_max_i(cw, ch)
            && (int64_t)ca * 100LL >= 92LL * bbox_a);
}

static int kp_gn_cc_mid_transitions(
    const int32_t *clbl, int w, int32_t cid, int x0, int y0, int x1, int y1, int orient
) {
    int a0 = orient ? y0 : x0, a1 = orient ? y1 : x1;
    int b0 = orient ? x0 : y0, b1 = orient ? x1 : y1;
    int bh = b1 - b0;
    if (a1 - a0 < 2 || bh <= 0) return 0;
    int m0 = b0 + bh / 3, m1 = b1 - bh / 3;
    if (m1 <= m0) { m0 = (b0 + b1) / 2; m1 = m0 + 1; }
    int best_tr = 0;
    for (int b = m0; b < m1; b++) {
        int tr = 0, prev = 0;
        for (int a = a0; a < a1; a++) {
            size_t idx = orient ? ((size_t)a * (size_t)w + (size_t)b)
                                : ((size_t)b * (size_t)w + (size_t)a);
            int cur = (clbl[idx] == cid) ? 1 : 0;
            if (a > a0 && cur != prev) tr++;
            prev = cur;
        }
        if (tr > best_tr) best_tr = tr;
    }
    return best_tr;
}

/* Exact-D1 single-stroke run test: returns 1 iff every scanline in the middle third along the
 * long axis crosses at most 1 ink run of `cid` (so 2-stroke hollow vertical radicals `日`/`目`/`月`
 * `[1,0,0,0,1]` return 0, while single-stroke straight/sheared/tapered hatching returns 1!). */
static int kp_gn_cc_is_single_run(
    const int32_t *clbl, int w, int32_t cid, int x0, int y0, int x1, int y1, int orient
) {
    int a0 = orient ? y0 : x0, a1 = orient ? y1 : x1;
    int b0 = orient ? x0 : y0, b1 = orient ? x1 : y1;
    int bh = b1 - b0;
    if (a1 <= a0 || bh <= 0) return 0;
    int m0 = b0 + bh / 3, m1 = b1 - bh / 3;
    if (m1 <= m0) { m0 = (b0 + b1) / 2; m1 = m0 + 1; }
    for (int b = m0; b < m1; b++) {
        int runs = 0, prev = 0;
        for (int a = a0; a < a1; a++) {
            size_t idx = orient ? ((size_t)a * (size_t)w + (size_t)b)
                                : ((size_t)b * (size_t)w + (size_t)a);
            int cur = (clbl[idx] == cid) ? 1 : 0;
            if (cur && !prev) {
                runs++;
                if (runs > 1) return 0;
            }
            prev = cur;
        }
    }
    return 1;
}

static int kp_gn_cc_is_hollow_box(
    const int32_t *clbl, int w, int32_t cid, int x0, int y0, int x1, int y1
) {
    int cw = x1 - x0, ch = y1 - y0;
    if (kp_min_i(cw, ch) < 6) return 0;
    /* Only flag elongated hollow border bars (`> 2:1` like `[======]` or `[||]`),
     * never square/wide CJK kana & kanji glyphs (`口`, `ロ`, `日`, `15x10`, `18x9`)! */
    if (kp_max_i(cw, ch) <= 2 * kp_min_i(cw, ch)) return 0;
    int mx0 = (x0 + x1 - 1) / 2, mx1 = (x0 + x1) / 2;
    int my0 = (y0 + y1 - 1) / 2, my1 = (y0 + y1) / 2;
    int h_edges = (clbl[(size_t)y0 * (size_t)w + (size_t)mx0] == cid
                   && clbl[(size_t)(y1 - 1) * (size_t)w + (size_t)mx0] == cid
                   && clbl[(size_t)y0 * (size_t)w + (size_t)mx1] == cid
                   && clbl[(size_t)(y1 - 1) * (size_t)w + (size_t)mx1] == cid);
    int v_edges = (clbl[(size_t)my0 * (size_t)w + (size_t)x0] == cid
                   && clbl[(size_t)my0 * (size_t)w + (size_t)(x1 - 1)] == cid
                   && clbl[(size_t)my1 * (size_t)w + (size_t)x0] == cid
                   && clbl[(size_t)my1 * (size_t)w + (size_t)(x1 - 1)] == cid);
    int mid_empty = (clbl[(size_t)my0 * (size_t)w + (size_t)mx0] != cid
                     && clbl[(size_t)my0 * (size_t)w + (size_t)mx1] != cid
                     && clbl[(size_t)my1 * (size_t)w + (size_t)mx0] != cid
                     && clbl[(size_t)my1 * (size_t)w + (size_t)mx1] != cid);
    return (h_edges && v_edges && mid_empty) ? 1 : 0;
}

static void kp_gn_cc_halo_stats(
    const uint8_t *g_eff, const uint8_t *crisp, const uint8_t *in_panel, int is_dark, int w, int h,
    int cx0, int cy0, int cx1, int cy1,
    int *out_tot, int *out_bg, int *out_pan, int *out_sub
) {
    int hy0 = kp_max_i(0, cy0 - 2), hy1 = kp_min_i(h, cy1 + 2);
    int hx0 = kp_max_i(0, cx0 - 2), hx1 = kp_min_i(w, cx1 + 2);
    int h_tot = 0, h_bg = 0, h_pan = 0, h_sub = 0;
    for (int band = 0; band < 2; band++) {
        int y0 = (band == 0) ? hy0 : cy1;
        int y1 = (band == 0) ? cy0 : hy1;
        for (int y = y0; y < y1; y++) {
            size_t row = (size_t)y * (size_t)w;
            const uint8_t *gr = g_eff + row, *cr = crisp + row, *ipr = in_panel + row;
            for (int x = hx0; x < hx1; x++) {
                h_tot++;
                if (!cr[x]) {
                    h_sub++;
                    if (is_dark ? (gr[x] <= 85u) : (gr[x] >= 170u)) h_bg++;
                    if (ipr[x]) h_pan++;
                }
            }
        }
    }
    for (int y = cy0; y < cy1; y++) {
        size_t row = (size_t)y * (size_t)w;
        const uint8_t *gr = g_eff + row, *cr = crisp + row, *ipr = in_panel + row;
        for (int x = hx0; x < cx0; x++) {
            h_tot++;
            if (!cr[x]) {
                h_sub++;
                if (is_dark ? (gr[x] <= 60u) : (gr[x] >= 195u)) h_bg++;
                if (ipr[x]) h_pan++;
            }
        }
        for (int x = cx1; x < hx1; x++) {
            h_tot++;
            if (!cr[x]) {
                h_sub++;
                if (is_dark ? (gr[x] <= 60u) : (gr[x] >= 195u)) h_bg++;
                if (ipr[x]) h_pan++;
            }
        }
    }
    *out_tot = h_tot; *out_bg = h_bg; *out_pan = h_pan; *out_sub = h_sub;
}

static uint32_t *kp_gn_build_transverse_pref(
    const uint8_t *crisp, const int32_t *clbl, const uint8_t *is_cand_cc, int nc,
    const uint8_t *in_panel, int w, int h, int orient
) {
    if (orient == 0) {
        size_t n_el = 0u;
        if (!kp_mul_size((size_t)(h + 1), (size_t)w, &n_el)) return NULL;
        uint32_t *pref = (uint32_t *)kp_malloc_n(n_el, sizeof(uint32_t));
        if (!pref) return NULL;
        memset(pref, 0, (size_t)w * sizeof(uint32_t));
        for (int y = 0; y < h; y++) {
            size_t row = (size_t)y * (size_t)w;
            const uint8_t *cr = crisp + row;
            const int32_t *lr = clbl + row;
            const uint8_t *ipr = in_panel + row;
            const uint32_t *prev = pref + (size_t)y * (size_t)w;
            uint32_t *dst = pref + (size_t)(y + 1) * (size_t)w;
            for (int x = 0; x < w; x++) {
                uint32_t wc = 0u;
                if (cr[x]) {
                    int32_t cid = lr[x];
                    if (!(cid > 0 && cid <= nc && is_cand_cc && is_cand_cc[cid - 1])) wc = 1u;
                }
                dst[x] = prev[x] + (((uint32_t)ipr[x] << 16) | wc);
            }
        }
        return pref;
    }
    size_t n_el = 0u;
    if (!kp_mul_size((size_t)h, (size_t)(w + 1), &n_el)) return NULL;
    uint32_t *pref = (uint32_t *)kp_malloc_n(n_el, sizeof(uint32_t));
    if (!pref) return NULL;
    for (int y = 0; y < h; y++) {
        size_t row = (size_t)y * (size_t)w;
        const uint8_t *cr = crisp + row;
        const int32_t *lr = clbl + row;
        const uint8_t *ipr = in_panel + row;
        uint32_t *dst = pref + (size_t)y * (size_t)(w + 1);
        uint32_t acc = 0u;
        dst[0] = 0u;
        for (int x = 0; x < w; x++) {
            uint32_t wc = 0u;
            if (cr[x]) {
                int32_t cid = lr[x];
                if (!(cid > 0 && cid <= nc && is_cand_cc && is_cand_cc[cid - 1])) wc = 1u;
            }
            acc += (((uint32_t)ipr[x] << 16) | wc);
            dst[x + 1] = acc;
        }
    }
    return pref;
}

static inline uint32_t kp_gn_pref_col_diff(
    const uint32_t *pref, int w, int orient, int a, int b0, int b1
) {
    if (orient == 0) {
        return pref[(size_t)b1 * (size_t)w + (size_t)a]
             - pref[(size_t)b0 * (size_t)w + (size_t)a];
    }
    size_t row = (size_t)a * (size_t)(w + 1);
    return pref[row + (size_t)b1] - pref[row + (size_t)b0];
}

static inline int kp_gn_col_is_crisp_barrier(
    const uint32_t *pref, int w, int lim_b, int orient, int a, int b0, int b1
) {
    int bh = b1 - b0;
    uint32_t d_mid = kp_gn_pref_col_diff(pref, w, orient, a, b0, b1);
    int c_cnt = (int)(d_mid & 0xFFFFu);
    if (c_cnt * 10 < 7 * bh) return 0;
    int ext_lo0 = kp_max_i(0, b0 - 4);
    int ext_hi1 = kp_min_i(lim_b, b1 + 4);
    if (b0 > ext_lo0 && (int)(kp_gn_pref_col_diff(pref, w, orient, a, ext_lo0, b0) & 0xFFFFu) >= 2) {
        return 1;
    }
    if (ext_hi1 > b1 && (int)(kp_gn_pref_col_diff(pref, w, orient, a, b1, ext_hi1) & 0xFFFFu) >= 2) {
        return 1;
    }
    return 0;
}

static int kp_gn_gap_has_barrier_pref(
    const uint32_t *pref, const uint32_t *pref_perp, int w, int h, int orient,
    int ga0, int ga1, int gb0, int gb1, int check_panel
) {
    int lim_a = orient ? h : w;
    int lim_b = orient ? w : h;
    int a0 = kp_clamp_i(ga0, 0, lim_a);
    int a1 = kp_clamp_i(ga1, a0, lim_a);
    int b0 = kp_clamp_i(gb0, 0, lim_b);
    int b1 = kp_clamp_i(gb1, b0, lim_b);
    if (a1 <= a0 || b1 <= b0) return 0;
    int p_cols = 0;
    for (int a = a0; a < a1; a++) {
        if (kp_gn_col_is_crisp_barrier(pref, w, lim_b, orient, a, b0, b1)) return 1;
        if (check_panel) {
            int p_cnt = (int)(kp_gn_pref_col_diff(pref, w, orient, a, b0, b1) >> 16);
            if (p_cnt * 10 >= 9 * (b1 - b0)) {
                p_cols++;
                if (p_cols >= 6) return 1;
            }
        }
    }
    /* Diagonal/slanted crisp barrier generalization: catches tilted panel borders & continuous
     * open-panel diagonal hatching cutting across >= 70% of [b0..b1) and extending past b0/b1! */
    if (pref_perp) {
        int bh = b1 - b0, cov_b = 0;
        for (int b = b0; b < b1; b++) {
            if ((kp_gn_pref_col_diff(pref_perp, w, 1 - orient, b, a0, a1) & 0xFFFFu) > 0u) cov_b++;
        }
        if (cov_b * 10 >= 7 * bh) {
            int ea0 = kp_max_i(0, a0 - 4), ea1 = kp_min_i(lim_a, a1 + 4);
            int ext_lo0 = kp_max_i(0, b0 - 4), ext_hi1 = kp_min_i(lim_b, b1 + 4);
            int lo_c = 0, hi_c = 0;
            for (int b = ext_lo0; b < b0; b++) {
                if ((kp_gn_pref_col_diff(pref_perp, w, 1 - orient, b, ea0, ea1) & 0xFFFFu) > 0u) lo_c++;
            }
            if (lo_c >= 2) return 1;
            for (int b = b1; b < ext_hi1; b++) {
                if ((kp_gn_pref_col_diff(pref_perp, w, 1 - orient, b, ea0, ea1) & 0xFFFFu) > 0u) hi_c++;
            }
            if (hi_c >= 2) return 1;
        }
    }
    return 0;
}

static void kp_gn_block_gutter_clearances(
    const uint8_t *in_panel, const uint32_t *pref_h, int w, int h, kp_sbox_t box, int scan_lim,
    int *out_top, int *out_bot, int *out_left, int *out_right
) {
    int bx0 = kp_clamp_i(box.x0, 0, w), bx1 = kp_clamp_i(box.x1, bx0, w);
    int by0 = kp_clamp_i(box.y0, 0, h), by1 = kp_clamp_i(box.y1, by0, h);
    int d_top = scan_lim, d_bot = scan_lim, d_left = scan_lim, d_right = scan_lim;
    int bw = bx1 - bx0, bh = by1 - by0;
    if (bw > 0) {
        for (int dy = 1; dy <= scan_lim && by0 - dy >= 0; dy++) {
            const uint8_t *row = in_panel + (size_t)(by0 - dy) * (size_t)w;
            int cnt = 0;
            for (int x = bx0; x < bx1; x++) cnt += row[x];
            if (cnt * 10 >= 5 * bw) { d_top = dy; break; }
        }
        for (int dy = 0; dy < scan_lim && by1 + dy < h; dy++) {
            const uint8_t *row = in_panel + (size_t)(by1 + dy) * (size_t)w;
            int cnt = 0;
            for (int x = bx0; x < bx1; x++) cnt += row[x];
            if (cnt * 10 >= 5 * bw) { d_bot = dy + 1; break; }
        }
    }
    if (bh > 0) {
        for (int dx = 1; dx <= scan_lim && bx0 - dx >= 0; dx++) {
            int cnt = (int)(kp_gn_pref_col_diff(pref_h, w, 0, bx0 - dx, by0, by1) >> 16);
            if (cnt * 10 >= 5 * bh) { d_left = dx; break; }
        }
        for (int dx = 0; dx < scan_lim && bx1 + dx < w; dx++) {
            int cnt = (int)(kp_gn_pref_col_diff(pref_h, w, 0, bx1 + dx, by0, by1) >> 16);
            if (cnt * 10 >= 5 * bh) { d_right = dx + 1; break; }
        }
    }
    *out_top = d_top; *out_bot = d_bot; *out_left = d_left; *out_right = d_right;
}

static void kp_gn_gutter_orient_flags(
    const uint8_t *in_panel, const uint32_t *pref_h, int w, int h,
    kp_sbox_t box, int max_ch, int *out_in_hg, int *out_in_vg
) {
    int bw = box.x1 - box.x0, bh = box.y1 - box.y0;
    int scan_lim = 2 * max_ch, gutter_pad = kp_max_i(4, max_ch / 7);
    int dt = scan_lim, db = scan_lim, dl = scan_lim, dr = scan_lim;
    kp_gn_block_gutter_clearances(in_panel, pref_h, w, h, box, scan_lim, &dt, &db, &dl, &dr);
    int d_tb = kp_min_i(dt, db), d_lr = kp_min_i(dl, dr);
    int fl_tb = (dt < scan_lim && db < scan_lim) ? 1 : 0;
    int fl_lr = (dl < scan_lim && dr < scan_lim) ? 1 : 0;
    if (out_in_hg) {
        *out_in_hg = ((fl_tb && !fl_lr)
                      || (d_tb < scan_lim && (fl_tb || (d_lr == scan_lim && bw >= bh))
                          && (d_lr == scan_lim ? (d_lr > d_tb + gutter_pad)
                                               : (d_lr > kp_max_i(d_tb + gutter_pad, 2 * d_tb))))) ? 1 : 0;
    }
    if (out_in_vg) {
        *out_in_vg = ((fl_lr && !fl_tb)
                      || (d_lr < scan_lim && (fl_lr || d_tb == scan_lim)
                          && (d_tb == scan_lim ? (d_tb > d_lr + gutter_pad)
                                               : (d_tb > kp_max_i(d_lr + gutter_pad, 2 * d_lr))))) ? 1 : 0;
    }
}

/* =========================================================================
 * Stage 1: Exterior Masking, Gutter `2u` Detection & Candidate Collection
 * ========================================================================= */
static int kp_gn_build_masks_and_a2(
    const uint8_t *g_eff, int is_dark, int w, int h,
    const kp_spmask_t *p_arr, int K,
    const int32_t *atom_id, const uint8_t *atom_kind, int orig_n_atoms,
    uint8_t *in_panel, uint8_t *crisp,
    uint8_t **out_a2_in_gutter, int64_t **out_a2_crisp_tot, kp_sbox_t **out_a2_cbox
) {
    size_t np = (size_t)w * (size_t)h;
    *out_a2_in_gutter = NULL;
    *out_a2_crisp_tot = NULL;
    *out_a2_cbox = NULL;

    if (is_dark) {
        for (size_t i = 0; i < np; i++) crisp[i] = (g_eff[i] > 110u) ? 1u : 0u;
    } else {
        for (size_t i = 0; i < np; i++) crisp[i] = (g_eff[i] < 145u) ? 1u : 0u;
    }
    memset(in_panel, 0, np);
    for (int k = 0; k < K; k++) {
        int y0 = kp_clamp_i(p_arr[k].nz_box.y0, 0, h);
        int y1 = kp_clamp_i(p_arr[k].nz_box.y1, y0, h);
        int x0 = kp_clamp_i(p_arr[k].nz_box.x0, 0, w);
        int x1 = kp_clamp_i(p_arr[k].nz_box.x1, x0, w);
        for (int y = y0; y < y1; y++) {
            size_t row = (size_t)y * (size_t)w;
            const uint8_t *pr = p_arr[k].pm + row;
            const uint8_t *cr = crisp + row;
            const int32_t *ar = atom_id + row;
            uint8_t *ipr = in_panel + row;
            for (int x = x0; x < x1; x++) {
                if (pr[x] < 160u) continue;
                int32_t aid_p = ar[x];
                if (!cr[x] || (aid_p > 0 && aid_p <= orig_n_atoms && atom_kind[aid_p] == 1u)) {
                    ipr[x] = 1u;
                }
            }
        }
    }

    if (orig_n_atoms <= 0 || orig_n_atoms >= INT_MAX) return 0;
    int has_any_a2 = 0;
    for (int a = 1; a <= orig_n_atoms; a++) {
        if (atom_kind[a] == 2u) { has_any_a2 = 1; break; }
    }
    if (!has_any_a2) return 0;

    size_t n_a2 = (size_t)orig_n_atoms + 1u;
    int64_t *a2_rim = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
    int64_t *a2_pan = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
    int64_t *a2_crisp_tot = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
    uint8_t *a2_in_gutter = (uint8_t *)kp_calloc_n(n_a2, 1u);
    kp_sbox_t *a2_cbox = (kp_sbox_t *)kp_malloc_n(n_a2, sizeof(kp_sbox_t));
    if (!a2_rim || !a2_pan || !a2_crisp_tot || !a2_in_gutter || !a2_cbox) {
        free(a2_rim); free(a2_pan); free(a2_crisp_tot); free(a2_in_gutter); free(a2_cbox);
        return -1;
    }
    for (int a = 0; a <= orig_n_atoms; a++) a2_cbox[a] = kp_sbox_mk(w, h, -1, -1);

    for (int y = 0; y < h; y++) {
        size_t row = (size_t)y * (size_t)w;
        const int32_t *ar = atom_id + row;
        for (int x = 0; x < w; x++) {
            int32_t aid = ar[x];
            if (aid <= 0 || aid > orig_n_atoms || atom_kind[aid] != 2u) continue;
            size_t p = row + (size_t)x;
            if (crisp[p]) {
                a2_crisp_tot[aid]++;
                if (x < a2_cbox[aid].x0) a2_cbox[aid].x0 = x;
                if (y < a2_cbox[aid].y0) a2_cbox[aid].y0 = y;
                if (x + 1 > a2_cbox[aid].x1) a2_cbox[aid].x1 = x + 1;
                if (y + 1 > a2_cbox[aid].y1) a2_cbox[aid].y1 = y + 1;
            }
            if (x > 0 && !crisp[p - 1u]) { a2_rim[aid]++; if (in_panel[p - 1u]) a2_pan[aid]++; }
            if (x + 1 < w && !crisp[p + 1u]) { a2_rim[aid]++; if (in_panel[p + 1u]) a2_pan[aid]++; }
            if (y > 0 && !crisp[p - (size_t)w]) { a2_rim[aid]++; if (in_panel[p - (size_t)w]) a2_pan[aid]++; }
            if (y + 1 < h && !crisp[p + (size_t)w]) { a2_rim[aid]++; if (in_panel[p + (size_t)w]) a2_pan[aid]++; }
        }
    }
    int any_a2_in_gutter = 0;
    for (int a = 1; a <= orig_n_atoms; a++) {
        if (a2_rim[a] > 0 && a2_crisp_tot[a] > 0 && a2_pan[a] * 100LL <= 70LL * a2_rim[a]) {
            a2_in_gutter[a] = 1u;
            any_a2_in_gutter = 1;
        }
    }
    free(a2_rim); free(a2_pan);
    if (!any_a2_in_gutter) {
        free(a2_in_gutter); free(a2_crisp_tot); free(a2_cbox);
        return 0;
    }
    *out_a2_in_gutter = a2_in_gutter;
    *out_a2_crisp_tot = a2_crisp_tot;
    *out_a2_cbox = a2_cbox;
    return 0;
}

static int kp_gn_build_cc_blocked(
    const int32_t *clbl, const int32_t *atom_id, const uint8_t *atom_kind,
    const uint8_t *a2_in_gutter, int orig_n_atoms, size_t np, int nc,
    uint8_t **out_cc_blocked
) {
    *out_cc_blocked = NULL;
    if (orig_n_atoms <= 0 || nc <= 0) return 0;
    int has_blocking = 0;
    for (int a = 1; a <= orig_n_atoms; a++) {
        uint8_t ak = atom_kind[a];
        if (ak == 1u || (ak == 2u && (!a2_in_gutter || !a2_in_gutter[a]))) {
            has_blocking = 1; break;
        }
    }
    if (!has_blocking) return 0;

    uint8_t *cc_blocked = (uint8_t *)kp_calloc_n((size_t)nc, 1u);
    if (!cc_blocked) return -1;
    for (size_t p = 0; p < np; p++) {
        int32_t cid = clbl[p];
        if (cid <= 0 || cid > nc || cc_blocked[cid - 1]) continue;
        int32_t aid = atom_id[p];
        if (aid > 0 && aid <= orig_n_atoms) {
            uint8_t ak = atom_kind[aid];
            if (ak == 1u || (ak == 2u && (!a2_in_gutter || !a2_in_gutter[aid]))) {
                cc_blocked[cid - 1] = 1u;
            }
        }
    }
    *out_cc_blocked = cc_blocked;
    return 0;
}

static int kp_gn_collect_cands(
    const uint8_t *g_eff, const uint8_t *crisp, const uint8_t *in_panel, int is_dark, int w, int h,
    const int32_t *clbl, const int *cbox, int nc, const uint8_t *cc_blocked,
    int min_ch, int max_ch, int max_cw, int solid_min_dim,
    kp_gn_cc_t **out_cands, int *out_n_cand
) {
    *out_cands = NULL; *out_n_cand = 0;
    int cand_cap = 256, n_cand = 0;
    kp_gn_cc_t *cands = (kp_gn_cc_t *)kp_malloc_n((size_t)cand_cap, sizeof(kp_gn_cc_t));
    if (!cands) return -1;

    int min_stroke = kp_max_i(1, min_ch / 8);
    int min_core_a = kp_max_i(5, min_ch * min_stroke);
    for (int ci = 0; ci < nc; ci++) {
        if (cc_blocked && cc_blocked[ci]) continue;
        int cx0 = cbox[ci * 5 + 0], cy0 = cbox[ci * 5 + 1];
        int cx1 = cbox[ci * 5 + 2], cy1 = cbox[ci * 5 + 3];
        int ca = cbox[ci * 5 + 4];
        int cw = cx1 - cx0, ch = cy1 - cy0;
        if (ca < 3 || (ch > max_ch && cw > max_ch)) continue;
        if (kp_gn_is_solid_block(cw, ch, ca, solid_min_dim)) continue;

        int h_tot = 0, h_bg = 0, h_pan = 0, h_sub = 0;
        kp_gn_cc_halo_stats(g_eff, crisp, in_panel, is_dark, w, h, cx0, cy0, cx1, cy1,
                            &h_tot, &h_bg, &h_pan, &h_sub);
        if (h_tot == 0 || h_sub == 0 || h_pan * 100 > 70 * h_sub || h_bg * 100 < 30 * h_tot) continue;

        int32_t cid = (int32_t)(ci + 1);
        int64_t bbox_a = (int64_t)cw * (int64_t)ch;
        int flat_h_rule = (cw * 2 >= 3 * ch && (int64_t)ca * 100LL >= 90LL * bbox_a);
        int flat_v_rule = (ch * 2 >= 3 * cw && (int64_t)ca * 100LL >= 90LL * bbox_a);

        uint8_t fl = 0u;
        if (ca >= min_core_a) {
            int h_ok = (ch >= min_ch && ch <= max_ch && cw >= min_stroke && !flat_h_rule);
            if (h_ok && cw > max_cw) {
                if ((int64_t)ca * 100LL < 18LL * bbox_a || (int64_t)ca * 100LL >= 85LL * bbox_a
                    || kp_gn_cc_mid_transitions(clbl, w, cid, cx0, cy0, cx1, cy1, 0) < 8) {
                    h_ok = 0;
                }
            }
            int v_ok = (cw <= max_ch && ch >= min_ch && ch <= max_ch && cw >= min_stroke && !flat_v_rule);
            if (!v_ok && cw >= min_ch && cw <= max_ch && ch >= min_stroke && !flat_v_rule) {
                v_ok = 1;
            }
            if (v_ok && ch > max_cw) {
                if ((int64_t)ca * 100LL < 18LL * bbox_a || (int64_t)ca * 100LL >= 85LL * bbox_a
                    || kp_gn_cc_mid_transitions(clbl, w, cid, cx0, cy0, cx1, cy1, 1) < 8) {
                    v_ok = 0;
                }
            }
            if (h_ok) fl |= 1u;
            if (v_ok) fl |= 2u;
        }
        if (fl == 0u) {
            /* Sub-em radicals (`亻`, `氵`), dakuten (`゛`), `i`-dots & punctuation (`*`, `-`, `.`) */
            if (cw <= max_ch && ch <= max_ch && !(flat_h_rule && cw >= 2 * min_ch)
                && !(flat_v_rule && ch >= 2 * min_ch)) {
                fl = 4u;
            } else {
                continue;
            }
        } else if (kp_gn_cc_is_hollow_box(clbl, w, cid, cx0, cy0, cx1, cy1)) {
            fl |= 8u;
        }
        if (cw * 2 >= 3 * ch && kp_gn_cc_mid_transitions(clbl, w, cid, cx0, cy0, cx1, cy1, 0) >= 6) {
            fl |= 16u; /* multi-letter touching horizontal word (never vertical sub-radical!) */
        }
        /* Single-stroke razor-thin vertical/horizontal pen-hatching needle flags (32u / 64u / 128u):
         * uses `kp_gn_cc_is_single_run` so 2-stroke hollow vertical radicals (`日`/`目`/`月` `5x20`/`10x40`)
         * are NEVER flagged, while 1px/2px/3-step sheared & tapered single-stroke hatching is caught! */
        if ((cw <= kp_max_i(3, ch / 5)
             || (cw * 4 <= ch && (int64_t)ca * 100LL <= 70LL * bbox_a)
             || (cw * 3 <= ch && (int64_t)ca * 100LL <= 55LL * bbox_a))
            && ch >= 2 * min_ch
            && kp_gn_cc_is_single_run(clbl, w, cid, cx0, cy0, cx1, cy1, 0)) {
            fl |= 32u;
        }
        if ((ch <= kp_max_i(3, cw / 5)
             || (ch * 4 <= cw && (int64_t)ca * 100LL <= 70LL * bbox_a)
             || (ch * 3 <= cw && (int64_t)ca * 100LL <= 55LL * bbox_a))
            && cw >= 2 * min_ch
            && kp_gn_cc_is_single_run(clbl, w, cid, cx0, cy0, cx1, cy1, 1)) {
            fl |= 64u;
            if ((int64_t)ca * 100LL < 85LL * bbox_a) fl |= 128u; /* sheared/tapered H hatching */
        }

        if (n_cand >= cand_cap) {
            int ncap = (cand_cap < nc) ? kp_min_i(nc, cand_cap * 2) : (cand_cap + 256);
            size_t nbytes = 0u;
            if (!kp_mul_size((size_t)ncap, sizeof(kp_gn_cc_t), &nbytes)) { free(cands); return -1; }
            kp_gn_cc_t *nc_arr = (kp_gn_cc_t *)realloc(cands, nbytes);
            if (!nc_arr) { free(cands); return -1; }
            cands = nc_arr; cand_cap = ncap;
        }
        cands[n_cand].cid = cid;
        cands[n_cand].x0 = cx0; cands[n_cand].y0 = cy0;
        cands[n_cand].x1 = cx1; cands[n_cand].y1 = cy1;
        cands[n_cand].area = ca;
        cands[n_cand].flags = fl;
        n_cand++;
    }
    *out_cands = cands; *out_n_cand = n_cand;
    return 0;
}

/* =========================================================================
 * Stage 2: Exact-D1 2D Character-Cell Consolidation (Gap-Ordered Synchronous UF)
 * Collapses multi-part kanji (`時`, `街`, `語`, `動`), thin radicals (`亻+木`),
 * dakuten (`゛`), and `i`/`j` dots into uniform 2D cells BEFORE line/col graphs.
 * ========================================================================= */
static int kp_gn_pair_is_subchar(
    kp_gn_cc_t a, kp_gn_cc_t b, int max_ch, int mode, int *out_dist
) {
    int aw = a.x1 - a.x0, ah = a.y1 - a.y0;
    int bw = b.x1 - b.x0, bh = b.y1 - b.y0;
    if (aw > max_ch || ah > max_ch || bw > max_ch || bh > max_ch) return 0;
    int gx = kp_max_i(0, kp_max_i(b.x0 - a.x1, a.x0 - b.x1));
    int gy = kp_max_i(0, kp_max_i(b.y0 - a.y1, a.y0 - b.y1));
    int cw = kp_max_i(a.x1, b.x1) - kp_min_i(a.x0, b.x0);
    int ch = kp_max_i(a.y1, b.y1) - kp_min_i(a.y0, b.y0);
    if (cw > max_ch || ch > max_ch) return 0;

    int max_h = kp_max_i(ah, bh), min_h = kp_min_i(ah, bh);
    int max_w = kp_max_i(aw, bw), min_w = kp_min_i(aw, bw);
    int ov_x = kp_min_i(a.x1, b.x1) - kp_max_i(a.x0, b.x0);
    int ov_y = kp_min_i(a.y1, b.y1) - kp_max_i(a.y0, b.y0);

    if (mode == 0) {
        /* Pass 2A (Vertical `⿱` stacking): `土`+`寸 -> 寺`, `田`+`心 -> 思`, `こ`/`=`/`二`, `言`/`三`, `氵`/`彳`/`圭`, `i`-dot */
        if (((a.flags & 128u) && (b.flags & 64u)) || ((b.flags & 128u) && (a.flags & 64u))) {
            return 0; /* never fuse sheared/tapered or mixed H hatching strokes */
        }
        int max_sv_gy = kp_max_i(2, kp_min_i(max_w / 4, (4 * max_h + 5) / 10));
        int flat_bar = (!(a.flags & 16u) && !(b.flags & 16u)
                        && !(a.flags & 128u) && !(b.flags & 128u)
                        && max_h * 3 <= max_w && gy <= kp_max_i(3, max_w / 3) && ch <= max_w) ? 1 : 0;
        if (ov_x > 0 && ov_x * 2 >= min_w && (gy <= kp_max_i(3, max_h / 3) || flat_bar)) {
            int sub_v = (!(a.flags & 16u) && !(b.flags & 16u) && gy <= max_sv_gy
                         && min_h * 100 < 65 * max_w && max_h * 100 <= 85 * max_w
                         && ch <= max_ch) ? 1 : 0;
            int rad_v = (!(a.flags & 16u) && !(b.flags & 16u) && gy <= 2
                         && max_w <= kp_max_i(10, max_ch / 3) && max_h * 2 <= max_ch
                         && ch <= max_ch && min_h * 100 < 95 * max_w + 150) ? 1 : 0;
            int dot_v = (!(a.flags & 16u) && !(b.flags & 16u)
                         && min_h * 100 < 40 * max_h && min_w * 100 >= 40 * max_w && min_w <= max_w + 2
                         && kp_abs_i((a.x0 + a.x1) - (b.x0 + b.x1)) <= kp_max_i(2, max_w / 2)
                         && gy <= kp_max_i(3, max_h / 3) && ch <= max_ch) ? 1 : 0;
            if (sub_v || flat_bar || rad_v || dot_v) { *out_dist = gy * 16 + ((min_w * 100 < 80 * max_w) ? 4 : 0); return 1; }
        }
        return 0;
    }
    /* Pass 2B (Horizontal `⿰`/`⿲` consolidation): `日`+`寺 -> 時`, `彳`+`圭`+`亍 -> 街`, `亻`+`木`, `口`+`欠`, `か`/`し`+`゛` */
    if (ov_y > 0 && gx <= kp_max_i(2, max_h / 4)) {
        if ((a.flags & 32u) && (b.flags & 32u)) return 0; /* never fuse adjacent vertical hatching needles */
        int crad_y = (ov_y * 2 >= min_h && ((a.y0 >= b.y0 - 2 && a.y1 <= b.y1 + 2)
                                            || (b.y0 >= a.y0 - 2 && b.y1 <= a.y1 + 2))) ? 1 : 0;
        int thin_rad = ((ah >= bh && aw * 100 <= 55 * ah) || (bh >= ah && bw * 100 <= 55 * bh)) ? 1 : 0;
        int h_min_pct = thin_rad ? 35 : 55;
        int sub_h = (crad_y && min_h * 100 >= h_min_pct * max_h
                     && min_w * 100 < 65 * max_h && max_w * 100 <= 85 * max_h
                     && cw * 100 <= 140 * max_h) ? 1 : 0;
        const kp_gn_cc_t *sm = (ah <= bh) ? &a : &b;
        const kp_gn_cc_t *bg = (ah <= bh) ? &b : &a;
        int sm_w = sm->x1 - sm->x0, sm_h = sm->y1 - sm->y0, bg_h = bg->y1 - bg->y0;
        int dak_top = (sm->y0 >= bg->y0 - 3 && sm->y0 <= bg->y0 + (bg_h + 2) / 3
                       && sm->y1 <= bg->y0 + (70 * bg_h) / 100) ? 1 : 0;
        int dak_h = (ov_y * 2 >= min_h && dak_top && sm_w * 100 <= 50 * bg_h && sm_h * 100 <= 60 * bg_h
                     && cw * 100 <= 140 * max_h && gx <= kp_max_i(2, max_h / 5)) ? 1 : 0;
        if (sub_h || dak_h) { *out_dist = gx * 16 + ((min_h * 100 < 80 * max_h) ? 4 : 0); return 1; }
    }
    /* Pair of tiny dakuten dots (`2x5` + `2x5`, `gx <= 3`, `ov_y >= 50%`) */
    if ((a.flags & 4u) && (b.flags & 4u) && ov_y > 0 && ov_y * 2 >= min_h
        && gx <= 3 && cw <= 10 && ch <= 10) {
        *out_dist = gx * 16; return 1;
    }
    return 0;
}

static int kp_gn_consolidate_2d_cells(
    const kp_gn_cc_t *cands, int n_cand, const int32_t *clbl,
    const uint32_t *pref_h, const uint32_t *pref_v, int w, int h, int max_ch,
    kp_gn_cell_t **out_cells, int *out_n_cells, int **out_cand_next
) {
    *out_cells = NULL; *out_n_cells = 0; *out_cand_next = NULL;
    if (n_cand <= 0) return 0;

    /* 2D exact-D1 spatial grid: odd bin counts with bin width >= 2*max_ch+4 guarantee BOTH
     * self-symmetric center bins on even/odd widths AND zero grid-boundary neighbor drops! */
    int c_step = kp_max_i(16, 2 * max_ch + 4);
    int nbx = kp_max_i(1, w / c_step);
    if ((nbx & 1) == 0 && nbx > 1) nbx--;
    int nby = kp_max_i(1, h / c_step);
    if ((nby & 1) == 0 && nby > 1) nby--;
    size_t n_grid = 0u;
    if (!kp_mul_size((size_t)nbx, (size_t)nby, &n_grid)) return -1;

    int *g_head = (int *)kp_calloc_n(n_grid, sizeof(int));
    int *g_next = (int *)kp_calloc_n((size_t)n_cand, sizeof(int));
    int *par = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *bx0 = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *by0 = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *bx1 = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *by1 = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *cnt = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    uint8_t *bfl = (uint8_t *)kp_malloc_n((size_t)n_cand, 1u);
    int *t_par = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *t_x0 = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *t_y0 = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *t_x1 = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *t_y1 = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *t_cnt = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    uint8_t *t_fl = (uint8_t *)kp_malloc_n((size_t)n_cand, 1u);
    int *touched = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    uint8_t *t_ok = (uint8_t *)kp_calloc_n((size_t)n_cand, 1u);
    int e_cap = kp_max_i(64, n_cand * 2);
    kp_gn_pair_t *edges = (kp_gn_pair_t *)kp_malloc_n((size_t)e_cap, sizeof(kp_gn_pair_t));
    if (!g_head || !g_next || !par || !bx0 || !by0 || !bx1 || !by1 || !cnt || !bfl
        || !t_par || !t_x0 || !t_y0 || !t_x1 || !t_y1 || !t_cnt || !t_fl
        || !touched || !t_ok || !edges) {
        free(g_head); free(g_next); free(par); free(bx0); free(by0); free(bx1); free(by1);
        free(cnt); free(bfl); free(t_par); free(t_x0); free(t_y0); free(t_x1); free(t_y1);
        free(t_cnt); free(t_fl); free(touched); free(t_ok); free(edges);
        return -1;
    }
    for (int i = 0; i < n_cand; i++) {
        par[i] = i;
        bx0[i] = cands[i].x0; by0[i] = cands[i].y0;
        bx1[i] = cands[i].x1; by1[i] = cands[i].y1;
        cnt[i] = 1; bfl[i] = cands[i].flags; t_par[i] = -1;
    }

    /* Two-Pass Exact-D1 IDS Consolidation:
     *   mode=0: Vertical subparts (`土+寸 -> 寺`, `田+心 -> 思`, `こ`/`=`, `言`/`三`, `i`-dot)
     *   mode=1: Horizontal radicals (`日+寺 -> 時`, `彳+圭+亍 -> 街`, `亻+木`, `口+欠`, `し+゛`) */
    int oom = 0;
    for (int mode = 0; mode < 2 && !oom; mode++) {
        for (size_t g = 0; g < n_grid; g++) g_head[g] = -1;
        for (int i = 0; i < n_cand; i++) {
            if (kp_gn_uf_find(par, i) != i) continue;
            int bx = kp_sym_bin_inline(bx0[i] + bx1[i] - 1, 2 * w - 1, nbx);
            int by = kp_sym_bin_inline(by0[i] + by1[i] - 1, 2 * h - 1, nby);
            size_t gi = (size_t)by * (size_t)nbx + (size_t)bx;
            g_next[i] = g_head[gi];
            g_head[gi] = i;
        }
        int n_e = 0;
        for (int i = 0; i < n_cand && !oom; i++) {
            if (kp_gn_uf_find(par, i) != i) continue;
            kp_gn_cc_t ci = {0, bx0[i], by0[i], bx1[i], by1[i], 0, bfl[i]};
            if ((ci.x1 - ci.x0) > max_ch || (ci.y1 - ci.y0) > max_ch) continue;
            int bx = kp_sym_bin_inline(ci.x0 + ci.x1 - 1, 2 * w - 1, nbx);
            int by = kp_sym_bin_inline(ci.y0 + ci.y1 - 1, 2 * h - 1, nby);
            int x_lo = kp_max_i(0, bx - 1), x_hi = kp_min_i(nbx - 1, bx + 1);
            int y_lo = kp_max_i(0, by - 1), y_hi = kp_min_i(nby - 1, by + 1);
            for (int ny = y_lo; ny <= y_hi && !oom; ny++) {
                for (int nx = x_lo; nx <= x_hi && !oom; nx++) {
                    for (int j = g_head[(size_t)ny * (size_t)nbx + (size_t)nx]; j >= 0; j = g_next[j]) {
                        if (j <= i) continue;
                        kp_gn_cc_t cj = {0, bx0[j], by0[j], bx1[j], by1[j], 0, bfl[j]};
                        int d = 0;
                        if (!kp_gn_pair_is_subchar(ci, cj, max_ch, mode, &d)) continue;
                        int gx0 = kp_min_i(ci.x1, cj.x1), gx1 = kp_max_i(ci.x0, cj.x0);
                        int gy0 = kp_min_i(ci.y1, cj.y1), gy1 = kp_max_i(ci.y0, cj.y0);
                        if (gx1 > gx0 && kp_gn_gap_has_barrier_pref(pref_h, pref_v, w, h, 0, gx0, gx1,
                                                                    kp_min_i(ci.y0, cj.y0),
                                                                    kp_max_i(ci.y1, cj.y1), 1)) continue;
                        if (gy1 > gy0 && kp_gn_gap_has_barrier_pref(pref_v, pref_h, w, h, 1, gy0, gy1,
                                                                    kp_min_i(ci.x0, cj.x0),
                                                                    kp_max_i(ci.x1, cj.x1), 1)) continue;
                        if (n_e >= e_cap) {
                            if (e_cap > INT_MAX / 2) { oom = 1; break; }
                            int ncap = e_cap * 2;
                            size_t nb = 0u;
                            if (!kp_mul_size((size_t)ncap, sizeof(kp_gn_pair_t), &nb)) { oom = 1; break; }
                            kp_gn_pair_t *ne = (kp_gn_pair_t *)realloc(edges, nb);
                            if (!ne) { oom = 1; break; }
                            edges = ne; e_cap = ncap;
                        }
                        edges[n_e].u = i; edges[n_e].v = j; edges[n_e].dist = d; edges[n_e].pad = 0;
                        n_e++;
                    }
                }
            }
        }
        if (oom) break;

        kp_gn_heapsort_pairs(edges, n_e);
        for (int e0 = 0; e0 < n_e;) {
            int d = edges[e0].dist, e1 = e0 + 1;
            while (e1 < n_e && edges[e1].dist == d) e1++;
            int n_t = 0;
            for (int e = e0; e < e1; e++) {
                int r1 = kp_gn_uf_find(par, edges[e].u);
                int r2 = kp_gn_uf_find(par, edges[e].v);
                if (r1 == r2) continue;
                kp_gn_cc_t a = {0, bx0[r1], by0[r1], bx1[r1], by1[r1], 0, bfl[r1]};
                kp_gn_cc_t b = {0, bx0[r2], by0[r2], bx1[r2], by1[r2], 0, bfl[r2]};
                int dd = 0;
                if (!kp_gn_pair_is_subchar(a, b, max_ch, mode, &dd)) continue;
                if (t_par[r1] < 0) {
                    t_par[r1] = r1; t_x0[r1] = bx0[r1]; t_y0[r1] = by0[r1];
                    t_x1[r1] = bx1[r1]; t_y1[r1] = by1[r1]; t_cnt[r1] = cnt[r1]; t_fl[r1] = bfl[r1];
                    touched[n_t++] = r1;
                }
                if (t_par[r2] < 0) {
                    t_par[r2] = r2; t_x0[r2] = bx0[r2]; t_y0[r2] = by0[r2];
                    t_x1[r2] = bx1[r2]; t_y1[r2] = by1[r2]; t_cnt[r2] = cnt[r2]; t_fl[r2] = bfl[r2];
                    touched[n_t++] = r2;
                }
                kp_gn_uf_union(t_par, r1, r2);
            }
            for (int i = 0; i < n_t; i++) {
                int u = touched[i], tr = kp_gn_uf_find(t_par, u);
                if (tr != u) {
                    if (t_x0[u] < t_x0[tr]) t_x0[tr] = t_x0[u];
                    if (t_y0[u] < t_y0[tr]) t_y0[tr] = t_y0[u];
                    if (t_x1[u] > t_x1[tr]) t_x1[tr] = t_x1[u];
                    if (t_y1[u] > t_y1[tr]) t_y1[tr] = t_y1[u];
                    t_cnt[tr] += t_cnt[u];
                    t_fl[tr] |= t_fl[u];
                    /* Multi-CC kanji intermediates (`彳+圭`) are no longer single-stroke hatching needles! */
                    if (t_cnt[tr] > 1) t_fl[tr] &= (uint8_t)(~(32u | 64u | 128u));
                }
            }
            for (int i = 0; i < n_t; i++) {
                int u = touched[i];
                if (kp_gn_uf_find(t_par, u) != u) continue;
                int cw = t_x1[u] - t_x0[u], ch = t_y1[u] - t_y0[u];
                if (mode == 0) {
                    /* Pass 2A preserves tall vertical sub-radicals (`寺`/`言`/`氵`/`彳`/`圭`/`i`-dot)
                     * and wide stacked `二`/`=` before Pass 2B attaches horizontal radicals! */
                    t_ok[u] = (cw <= max_ch && ch <= max_ch && t_cnt[u] <= 6) ? 1u : 0u;
                } else {
                    int ar_lim = (t_cnt[u] >= 3) ? 150 : 140;
                    /* Horizontal consolidation widens narrow vertical radicals toward 1:1: cap excessive
                     * width without rejecting still-narrow 2-part intermediates (`彳+圭` before `+亍`)! */
                    t_ok[u] = (cw <= max_ch && ch <= max_ch && t_cnt[u] <= 6
                               && cw * 100 <= ar_lim * ch) ? 1u : 0u;
                }
            }
            for (int i = 0; i < n_t; i++) {
                int u = touched[i], tr = kp_gn_uf_find(t_par, u);
                if (t_ok[tr] && u != tr) kp_gn_uf_union(par, tr, u);
            }
            for (int i = 0; i < n_t; i++) {
                int u = touched[i], tr = kp_gn_uf_find(t_par, u);
                if (t_ok[tr]) {
                    int nr = kp_gn_uf_find(par, u);
                    bx0[nr] = t_x0[tr]; by0[nr] = t_y0[tr];
                    bx1[nr] = t_x1[tr]; by1[nr] = t_y1[tr];
                    cnt[nr] = t_cnt[tr]; bfl[nr] = t_fl[tr];
                }
            }
            for (int i = 0; i < n_t; i++) { t_par[touched[i]] = -1; t_ok[touched[i]] = 0u; }
            e0 = e1;
        }
    }
    free(g_head); free(g_next);
    free(bx0); free(by0); free(bx1); free(by1); free(cnt); free(bfl);
    free(t_par); free(t_x0); free(t_y0); free(t_x1); free(t_y1); free(t_cnt); free(t_fl);
    free(touched); free(t_ok); free(edges);
    if (oom) { free(par); return -1; }

    int *r_to_cell = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    int *cand_next = (int *)kp_malloc_n((size_t)n_cand, sizeof(int));
    if (!r_to_cell || !cand_next) {
        free(r_to_cell); free(cand_next); free(par);
        return -1;
    }
    int n_cells = 0;
    for (int i = 0; i < n_cand; i++) {
        int r = kp_gn_uf_find(par, i);
        r_to_cell[i] = (r == i) ? n_cells++ : -1;
    }
    kp_gn_cell_t *cells = (kp_gn_cell_t *)kp_calloc_n((size_t)kp_max_i(1, n_cells), sizeof(kp_gn_cell_t));
    if (!cells) { free(r_to_cell); free(cand_next); free(par); return -1; }
    for (int k = 0; k < n_cells; k++) {
        cells[k].x0 = w; cells[k].y0 = h; cells[k].x1 = -1; cells[k].y1 = -1;
        cells[k].cc_head = -1;
        cells[k].flags = 4u; /* hollow-only until a non-hollow CC is seen */
    }
    for (int i = 0; i < n_cand; i++) {
        int k = r_to_cell[kp_gn_uf_find(par, i)];
        kp_gn_cell_t *cl = &cells[k];
        if (cands[i].x0 < cl->x0) cl->x0 = cands[i].x0;
        if (cands[i].y0 < cl->y0) cl->y0 = cands[i].y0;
        if (cands[i].x1 > cl->x1) cl->x1 = cands[i].x1;
        if (cands[i].y1 > cl->y1) cl->y1 = cands[i].y1;
        cl->area += cands[i].area;
        cl->n_ccs++;
        if (cands[i].flags & 1u) cl->flags |= 1u;
        if (cands[i].flags & 2u) cl->flags |= 2u;
        if (!(cands[i].flags & 8u)) cl->flags &= (uint8_t)(~4u);
        cand_next[i] = cl->cc_head;
        cl->cc_head = i;
    }
    /* Promote consolidated multi-part cells (e.g. `亻(4x14)+木(10x14)`, `二`/`=`, `朋`) and compute wide-word transitions */
    for (int k = 0; k < n_cells; k++) {
        kp_gn_cell_t *cl = &cells[k];
        int cw = cl->x1 - cl->x0, ch = cl->y1 - cl->y0;
        if (cl->n_ccs >= 2) cl->flags &= (uint8_t)(~4u); /* multi-part composite kanji is never a single hollow border dash */
        if (cl->n_ccs >= 2 && cw <= max_ch && ch <= max_ch && ((cl->flags & 3u) || (cw >= 5 && ch >= 5))) {
            if (ch >= 5) cl->flags |= 1u;
            if (cw >= 5) cl->flags |= 2u;
        }
        if (cl->n_ccs == 1 && (cw * 2 >= 3 * ch || ch * 2 >= 3 * cw)) {
            int ci = cl->cc_head;
            int ori = (ch >= 2 * cw) ? 1 : 0;
            cl->max_tr = kp_gn_cc_mid_transitions(clbl, w, cands[ci].cid,
                                                  cands[ci].x0, cands[ci].y0,
                                                  cands[ci].x1, cands[ci].y1, ori);
        }
    }
    free(r_to_cell); free(par);
    *out_cells = cells; *out_n_cells = n_cells; *out_cand_next = cand_next;
    return 0;
}

/* =========================================================================
 * Stage 3: Exact-D1 2D 4-Neighbor Graph & Continuity-Cut H/V Chains
 * ========================================================================= */
typedef struct {
    int *nbr_l, *nbr_r, *nbr_u, *nbr_d;
    int *dx_l, *dx_r, *dy_u, *dy_d;
    int *h_cid, *h_len; /* horizontal chain id & length for each active cell */
    int *v_cid;         /* vertical chain id for each active cell */
    int n_hc, n_vc;
} kp_gn_graph_t;

static void kp_gn_graph_free(kp_gn_graph_t *g) {
    free(g->nbr_l); free(g->nbr_r); free(g->nbr_u); free(g->nbr_d);
    free(g->dx_l); free(g->dx_r); free(g->dy_u); free(g->dy_d);
    free(g->h_cid); free(g->h_len); free(g->v_cid);
    memset(g, 0, sizeof(*g));
}

static int kp_gn_build_4nbr_graph(
    const kp_gn_cell_t *cells, const int *act_idx, int n_act,
    const uint32_t *pref_h, const uint32_t *pref_v, int w, int h, int max_ch,
    kp_gn_graph_t *g
) {
    memset(g, 0, sizeof(*g));
    if (n_act <= 0) return 0;

    g->nbr_l = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->nbr_r = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->nbr_u = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->nbr_d = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->dx_l  = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->dx_r  = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->dy_u  = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->dy_d  = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->h_cid = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->h_len = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    g->v_cid = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    if (!g->nbr_l || !g->nbr_r || !g->nbr_u || !g->nbr_d
        || !g->dx_l || !g->dx_r || !g->dy_u || !g->dy_d
        || !g->h_cid || !g->h_len || !g->v_cid) {
        kp_gn_graph_free(g);
        return -1;
    }

    /* Exact-D1 odd-binned spatial grid with bin width >= max observed cell span + max gap + 4:
     * guarantees self-symmetric center bins on even/odd widths AND zero boundary drops for wide words! */
    int max_cw_obs = max_ch, max_ch_obs = max_ch;
    for (int i = 0; i < n_act; i++) {
        const kp_gn_cell_t *c = &cells[act_idx[i]];
        int cw = c->x1 - c->x0, ch_i = c->y1 - c->y0;
        if (cw > max_cw_obs) max_cw_obs = cw;
        if (ch_i > max_ch_obs) max_ch_obs = ch_i;
    }
    int max_gap_g = kp_max_i(12, (22 * kp_max_i(max_cw_obs, max_ch_obs) + 5) / 10);
    int step_x = kp_max_i(16, max_cw_obs + max_gap_g + 4);
    int step_y = kp_max_i(16, max_ch_obs + max_gap_g + 4);
    int nbx = kp_max_i(1, w / step_x);
    if ((nbx & 1) == 0 && nbx > 1) nbx--;
    int nby = kp_max_i(1, h / step_y);
    if ((nby & 1) == 0 && nby > 1) nby--;
    size_t n_grid = 0u;
    if (!kp_mul_size((size_t)nbx, (size_t)nby, &n_grid)) { kp_gn_graph_free(g); return -1; }
    int *g_head = (int *)kp_calloc_n(n_grid, sizeof(int));
    int *g_next = (int *)kp_calloc_n((size_t)n_act, sizeof(int));
    int *tie_h  = (int *)kp_calloc_n((size_t)n_act * 2u, sizeof(int));
    int *tie_v  = (int *)kp_calloc_n((size_t)n_act * 2u, sizeof(int));
    int *bov_h  = (int *)kp_calloc_n((size_t)n_act * 2u, sizeof(int));
    int *bov_v  = (int *)kp_calloc_n((size_t)n_act * 2u, sizeof(int));
    if (!g_head || !g_next || !tie_h || !tie_v || !bov_h || !bov_v) {
        free(g_head); free(g_next); free(tie_h); free(tie_v); free(bov_h); free(bov_v);
        kp_gn_graph_free(g);
        return -1;
    }
    for (size_t k = 0; k < n_grid; k++) g_head[k] = -1;
    for (int i = 0; i < n_act; i++) {
        g->nbr_l[i] = -1; g->nbr_r[i] = -1; g->nbr_u[i] = -1; g->nbr_d[i] = -1;
        g->dx_l[i] = INT_MAX; g->dx_r[i] = INT_MAX; g->dy_u[i] = INT_MAX; g->dy_d[i] = INT_MAX;
        const kp_gn_cell_t *c = &cells[act_idx[i]];
        int bx = kp_sym_bin_inline(c->x0 + c->x1 - 1, 2 * w - 1, nbx);
        int by = kp_sym_bin_inline(c->y0 + c->y1 - 1, 2 * h - 1, nby);
        size_t gi = (size_t)by * (size_t)nbx + (size_t)bx;
        g_next[i] = g_head[gi];
        g_head[gi] = i;
    }

    /* Exact-D1 symmetric 4-neighbor scan */
    for (int i = 0; i < n_act; i++) {
        const kp_gn_cell_t *ci = &cells[act_idx[i]];
        int iw = ci->x1 - ci->x0, ih = ci->y1 - ci->y0;
        int ixc = ci->x0 + ci->x1, iyc = ci->y0 + ci->y1;
        int bx = kp_sym_bin_inline(ixc - 1, 2 * w - 1, nbx);
        int by = kp_sym_bin_inline(iyc - 1, 2 * h - 1, nby);
        int x_lo = kp_max_i(0, bx - 1), x_hi = kp_min_i(nbx - 1, bx + 1);
        int y_lo = kp_max_i(0, by - 1), y_hi = kp_min_i(nby - 1, by + 1);
        for (int ny = y_lo; ny <= y_hi; ny++) {
            for (int nx = x_lo; nx <= x_hi; nx++) {
                for (int j = g_head[(size_t)ny * (size_t)nbx + (size_t)nx]; j >= 0; j = g_next[j]) {
                    if (j == i) continue;
                    const kp_gn_cell_t *cj = &cells[act_idx[j]];
                    int jw = cj->x1 - cj->x0, jh = cj->y1 - cj->y0;
                    int jxc = cj->x0 + cj->x1, jyc = cj->y0 + cj->y1;
                    int min_w = kp_min_i(iw, jw), max_w = kp_max_i(iw, jw);
                    int min_h = kp_min_i(ih, jh), max_h = kp_max_i(ih, jh);
                    int ov_x = kp_min_i(ci->x1, cj->x1) - kp_max_i(ci->x0, cj->x0);
                    int ov_y = kp_min_i(ci->y1, cj->y1) - kp_max_i(ci->y0, cj->y0);

                    /* Horizontal candidate (`j` strictly left or right of `i`, allowing italic overhang
                     * and baseline-aligned mixed-case Latin (`>= 48%` when taller glyph is non-square
                     * `w < 85% h`), while excluding CJK furigana/ruby `< 62%` beside square kanji!) */
                    int big_w = (ih >= jh) ? iw : jw;
                    int latin_base = (big_w * 100 < 85 * max_h
                                      && kp_abs_i(ci->y1 - cj->y1) <= kp_max_i(2, max_h / 8)) ? 1 : 0;
                    int h_ratio_ok = latin_base ? (min_h * 100 >= 48 * max_h)
                                                : (min_h * 100 >= 62 * max_h);
                    int cradled_ruby = (min_h * 100 < 65 * max_h
                                        && ((ci->y0 >= cj->y0 + 2 && ci->y1 <= cj->y1 - 2)
                                            || (cj->y0 >= ci->y0 + 2 && cj->y1 <= ci->y1 - 2))) ? 1 : 0;
                    if ((ci->flags & 1u) && (cj->flags & 1u) && !cradled_ruby && h_ratio_ok
                        && (ov_y * 2 >= min_h || kp_abs_i(iyc - jyc) * 10 <= 7 * max_h)) {
                        int max_dx = kp_max_i(12, (22 * max_h + 5) / 10);
                        int side = -1, dx = INT_MAX;
                        int max_ov_it = kp_max_i(2, min_w / 4);
                        if (jxc > ixc && cj->x0 > ci->x0 && cj->x1 > ci->x1 && (ci->x1 - cj->x0) <= max_ov_it) {
                            side = 1; dx = kp_max_i(0, cj->x0 - ci->x1);
                        } else if (jxc < ixc && ci->x0 > cj->x0 && ci->x1 > cj->x1 && (cj->x1 - ci->x0) <= max_ov_it) {
                            side = 0; dx = kp_max_i(0, ci->x0 - cj->x1);
                        }
                        if (side >= 0 && dx <= max_dx) {
                            int *cur_d = (side == 0) ? &g->dx_l[i] : &g->dx_r[i];
                            int *cur_n = (side == 0) ? &g->nbr_l[i] : &g->nbr_r[i];
                            int *cur_ov = &bov_h[i * 2 + side];
                            int *cur_t = &tie_h[i * 2 + side];
                            if (dx < *cur_d || (dx == *cur_d && ov_y >= *cur_ov)) {
                                int ga0 = (side == 0) ? cj->x1 : ci->x1;
                                int ga1 = (side == 0) ? ci->x0 : cj->x0;
                                if (ga1 <= ga0 || !kp_gn_gap_has_barrier_pref(pref_h, pref_v, w, h, 0, ga0, ga1,
                                                                              kp_min_i(ci->y0, cj->y0),
                                                                              kp_max_i(ci->y1, cj->y1), 1)) {
                                    if (dx < *cur_d || ov_y > *cur_ov) {
                                        *cur_d = dx; *cur_n = j; *cur_ov = ov_y; *cur_t = 0;
                                    } else if (cj->y0 < cells[act_idx[*cur_n]].y0) {
                                        *cur_n = j; *cur_t = 0;
                                    } else if (cj->y0 == cells[act_idx[*cur_n]].y0) {
                                        *cur_t = 1;
                                    }
                                }
                            }
                        }
                    }

                    /* Vertical candidate (`j` strictly above or below `i`, allowing narrow & small kana `っ`/`。` inside V col) */
                    if ((ci->flags & 2u) && (cj->flags & 2u)) {
                        int comb_x = kp_max_i(ci->x1, cj->x1) - kp_min_i(ci->x0, cj->x0);
                        int in_col_sm = (min_h * 100 >= 35 * max_h
                                         && comb_x <= kp_min_i(max_ch, (125 * max_w) / 100)
                                         && ((ci->x0 >= cj->x0 - 2 && ci->x1 <= cj->x1 + 2)
                                             || (cj->x0 >= ci->x0 - 2 && cj->x1 <= ci->x1 + 2))) ? 1 : 0;
                        int h_ok_v = (min_h * 100 >= 55 * max_h || in_col_sm) ? 1 : 0;
                        int w_ok = (min_w * 10 >= 4 * max_w || in_col_sm
                                    || (min_h * 100 >= 65 * max_h
                                        && comb_x <= kp_min_i(max_ch, (125 * max_h) / 100))) ? 1 : 0;
                        int align_x = (ov_x * 2 >= min_w || kp_abs_i(ixc - jxc) * 10 <= 9 * max_w) ? 1 : 0;
                        if (h_ok_v && w_ok && align_x) {
                            int ref_v = kp_max_i(max_h, max_w);
                            int max_dy = kp_max_i(12, (22 * ref_v + 5) / 10);
                            int side = -1, dy = INT_MAX;
                            if (cj->y0 >= ci->y1) { side = 1; dy = cj->y0 - ci->y1; }
                            else if (ci->y0 >= cj->y1) { side = 0; dy = ci->y0 - cj->y1; }
                            if (side >= 0 && dy <= max_dy) {
                                int *cur_d = (side == 0) ? &g->dy_u[i] : &g->dy_d[i];
                                int *cur_n = (side == 0) ? &g->nbr_u[i] : &g->nbr_d[i];
                                int *cur_ov = &bov_v[i * 2 + side];
                                int *cur_t = &tie_v[i * 2 + side];
                                int dc_new = kp_abs_i(ixc - jxc);
                                int better = 0, exact_tie = 0;
                                if (dy < *cur_d) better = 1;
                                else if (dy == *cur_d) {
                                    if (ov_x > *cur_ov) better = 1;
                                    else if (ov_x == *cur_ov && *cur_n >= 0) {
                                        const kp_gn_cell_t *cn = &cells[act_idx[*cur_n]];
                                        int dc_old = kp_abs_i(ixc - (cn->x0 + cn->x1));
                                        if (dc_new < dc_old) better = 1;
                                        else if (dc_new == dc_old) exact_tie = 1;
                                    }
                                }
                                if (better || exact_tie) {
                                    int ga0 = (side == 0) ? cj->y1 : ci->y1;
                                    int ga1 = (side == 0) ? ci->y0 : cj->y0;
                                    if (ga1 <= ga0 || !kp_gn_gap_has_barrier_pref(pref_v, pref_h, w, h, 1, ga0, ga1,
                                                                                  kp_min_i(ci->x0, cj->x0),
                                                                                  kp_max_i(ci->x1, cj->x1), 1)) {
                                        if (better) {
                                            *cur_d = dy; *cur_n = j; *cur_ov = ov_x; *cur_t = 0;
                                        } else {
                                            *cur_t = 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    for (int i = 0; i < n_act; i++) {
        if (tie_h[i * 2 + 0]) { g->nbr_l[i] = -1; g->dx_l[i] = INT_MAX; }
        if (tie_h[i * 2 + 1]) { g->nbr_r[i] = -1; g->dx_r[i] = INT_MAX; }
        if (tie_v[i * 2 + 0]) { g->nbr_u[i] = -1; g->dy_u[i] = INT_MAX; }
        if (tie_v[i * 2 + 1]) { g->nbr_d[i] = -1; g->dy_d[i] = INT_MAX; }
    }
    free(g_head); free(g_next); free(tie_h); free(tie_v); free(bov_h); free(bov_v);

    /* Step 3a: Build mutual L<->R horizontal chains */
    int *uf = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    int *clen = (int *)kp_calloc_n((size_t)n_act, sizeof(int));
    int *rmap = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    if (!uf || !clen || !rmap) {
        free(uf); free(clen); free(rmap); kp_gn_graph_free(g); return -1;
    }
    for (int i = 0; i < n_act; i++) uf[i] = i;
    for (int i = 0; i < n_act; i++) {
        int r = g->nbr_r[i];
        if (r >= 0 && g->nbr_l[r] == i) kp_gn_uf_union(uf, i, r);
    }
    int n_hc = 0;
    for (int i = 0; i < n_act; i++) {
        int rt = kp_gn_uf_find(uf, i);
        clen[rt]++;
        rmap[i] = (rt == i) ? n_hc++ : -1;
    }
    for (int i = 0; i < n_act; i++) {
        int rt = kp_gn_uf_find(uf, i);
        g->h_cid[i] = rmap[rt];
        g->h_len[i] = clen[rt];
    }
    g->n_hc = n_hc;

    /* Step 3b: Build mutual U<->D vertical chains WITH exact-D1 continuity cuts at
     * inter-block H-header/footer boundaries (immune to phase, flushness & wide tracking!) */
    for (int i = 0; i < n_act; i++) uf[i] = i;
    for (int u = 0; u < n_act; u++) {
        int v = g->nbr_d[u];
        if (v < 0 || g->nbr_u[v] != u) continue;
        int gap = g->dy_d[u];
        int h_u = cells[act_idx[u]].y1 - cells[act_idx[u]].y0;
        int h_v = cells[act_idx[v]].y1 - cells[act_idx[v]].y0;
        int em = kp_max_i(h_u, h_v);
        int u_hl = g->h_len[u], v_hl = g->h_len[v];
        int u_gx = kp_min_i(g->dx_l[u], g->dx_r[u]);
        int v_gx = kp_min_i(g->dx_l[v], g->dx_r[v]);
        int cut = 0;

        /* Rule 0: Cut horizontal ruby / small H-footnote chains (`h_len >= 3`, or `>= 2` parallel to
         * a `>= 3`-char host line) from vertical `in_col_sm` links; real vertical small kana (`っ`/`。`)
         * sit isolated (`h_len == 1`) inside a column! */
        if (kp_min_i(h_u, h_v) * 100 < 65 * em) {
            int sm_hl = (h_u < h_v) ? u_hl : v_hl;
            int bg_hl = (h_u < h_v) ? v_hl : u_hl;
            if (sm_hl >= 3 || (sm_hl >= 2 && bg_hl >= 3)) cut = 1;
        }

        /* Rule 1: Horizontal run-length jump (`H header` hlen >= V hlen + 2 && hlen >= 4),
         * skipping vertical paragraph breaks where the wide side is itself strongly vertical */
        if (!cut && gap >= kp_max_i(5, em / 3)) {
            int wide_u = (u_hl >= v_hl + 2 && u_hl >= 4) ? 1 : 0;
            int wide_v = (v_hl >= u_hl + 2 && v_hl >= 4) ? 1 : 0;
            if (wide_u || wide_v) {
                int w_gx = wide_u ? u_gx : v_gx;
                int o_gx = wide_u ? v_gx : u_gx;
                int own_dy = wide_u ? g->dy_u[u] : g->dy_d[v];
                int own_nxt = wide_u ? g->nbr_u[u] : g->nbr_d[v];
                int has_3rows = (own_nxt >= 0
                                 && (wide_u ? (g->nbr_u[own_nxt] >= 0) : (g->nbr_d[own_nxt] >= 0))) ? 1 : 0;
                int wide_is_vert = (has_3rows && own_dy < INT_MAX
                                    && (int64_t)w_gx >= (int64_t)own_dy + 4
                                    && w_gx >= o_gx) ? 1 : 0;
                if (!wide_is_vert
                    && (gap >= kp_max_i(8, (em + 1) / 2) || w_gx <= gap || w_gx < o_gx)) {
                    cut = 1;
                }
            }
        }
        /* Rule 2: Inter-block vertical gap (`>= 0.5 em`) + 1.5x tighter horizontal pitch on one side */
        if (!cut && gap >= kp_max_i(8, (em + 1) / 2)) {
            int tdx = kp_min_i(em / 2, (gap * 2) / 3);
            int u_tight = (u_hl >= 3 && u_gx <= tdx) ? 1 : 0;
            int v_tight = (v_hl >= 3 && v_gx <= tdx) ? 1 : 0;
            if ((u_tight && (!v_tight || u_gx * 3 <= 2 * v_gx))
                || (v_tight && (!u_tight || v_gx * 3 <= 2 * u_gx))) {
                cut = 1;
            }
        }
        /* Rule 3: Isolated 1-row horizontal tip separated by >= 2x intra-column vertical pitch
         * with strictly tighter horizontal spacing than the V stem (preserves uniform-spacing Row 0
         * and small in-column kana `っ`/`。`!) */
        if (!cut && gap >= kp_max_i(8, (em + 1) / 2)) {
            int u_tip = (g->nbr_u[u] < 0 && u_hl >= 2 && u_gx <= gap
                         && ((v_gx == INT_MAX && h_v * 100 >= 75 * h_u) || (v_gx < INT_MAX && u_gx < v_gx))
                         && g->dy_d[v] < INT_MAX && (int64_t)gap >= 2 * (int64_t)g->dy_d[v] + 4) ? 1 : 0;
            int v_tip = (g->nbr_d[v] < 0 && v_hl >= 2 && v_gx <= gap
                         && ((u_gx == INT_MAX && h_u * 100 >= 75 * h_v) || (u_gx < INT_MAX && v_gx < u_gx))
                         && g->dy_u[u] < INT_MAX && (int64_t)gap >= 2 * (int64_t)g->dy_u[u] + 4) ? 1 : 0;
            if (u_tip || v_tip) cut = 1;
        }
        if (!cut) kp_gn_uf_union(uf, u, v);
    }
    int n_vc = 0;
    for (int i = 0; i < n_act; i++) {
        int rt = kp_gn_uf_find(uf, i);
        rmap[i] = (rt == i) ? n_vc++ : -1;
    }
    for (int i = 0; i < n_act; i++) {
        g->v_cid[i] = rmap[kp_gn_uf_find(uf, i)];
    }
    g->n_vc = n_vc;

    free(uf); free(clen); free(rmap);
    return 0;
}

/* =========================================================================
 * Stage 4: Clean Chain Validation, 2D Block Grouping & Single-Rule Arbitration
 * ========================================================================= */
static int kp_gn_line_continues_into_masked_phrase(
    const uint8_t *g_eff, const uint8_t *crisp, const uint8_t *in_panel, int is_dark,
    int w, int h, int orient, const int32_t *clbl, const int *cbox, int nc,
    const uint8_t *cc_blocked, const uint32_t *pref,
    int a0, int a1, int b0, int b1, int med_h, int solid_min_dim,
    const uint8_t *in_this_line, int *end_seen, int end_tag
) {
    int lim_a = orient ? h : w;
    int lim_b = orient ? w : h;
    int ext = kp_max_i(8, med_h);
    int ext3 = 3 * ext;
    int len_b = b1 - b0;
    for (int side = 0; side < 2; side++) {
        int wa0 = (side == 0) ? kp_max_i(0, a0 - ext3) : a1;
        int wa1 = (side == 0) ? a0 : kp_min_i(lim_a, a1 + ext3);
        if (wa1 <= wa0) continue;
        int wy0 = orient ? wa0 : b0, wy1 = orient ? wa1 : b1;
        int wx0 = orient ? b0 : wa0, wx1 = orient ? b1 : wa1;
        int near_pan = 0, pan_cnt = 0;
        for (int y = wy0; y < wy1; y++) {
            const int32_t *lr = clbl + (size_t)y * (size_t)w;
            for (int x = wx0; x < wx1; x++) {
                int32_t cid = lr[x];
                if (cid <= 0 || cid > nc) continue;
                int ci = (int)(cid - 1);
                if (in_this_line[ci] || end_seen[ci] == end_tag) continue;
                end_seen[ci] = end_tag;
                int cx0 = cbox[ci * 5 + 0], cy0 = cbox[ci * 5 + 1];
                int cx1 = cbox[ci * 5 + 2], cy1 = cbox[ci * 5 + 3];
                int ca = cbox[ci * 5 + 4];
                int cw = cx1 - cx0, ch = cy1 - cy0;
                if (ca < 5 || kp_gn_is_solid_block(cw, ch, ca, solid_min_dim)) continue;
                int ca0 = orient ? cy0 : cx0, ca1 = orient ? cy1 : cx1;
                int cb0 = orient ? cx0 : cy0, cb1 = orient ? cx1 : cy1;
                int la = ca1 - ca0, lb = cb1 - cb0;
                if (la > 8 * med_h || lb * 10 < 6 * med_h || lb * 10 > 16 * med_h) continue;
                if ((int64_t)ca * 100LL >= 85LL * (int64_t)cw * (int64_t)ch) continue;
                int ov_b = kp_min_i(b1, cb1) - kp_max_i(b0, cb0);
                if (ov_b * 10 < 6 * kp_min_i(len_b, lb)) continue;
                int ga = (side == 0) ? (a0 - ca1) : (ca0 - a1);
                if (ga < 0 || ga > ext3) continue;
                int g0 = (side == 0) ? ca1 : a1;
                int g1 = (side == 0) ? a0 : ca0;
                int cb_bar = 0;
                int ub0 = kp_min_i(b0, cb0), ub1 = kp_max_i(b1, cb1);
                for (int a = g0; a < g1; a++) {
                    if (kp_gn_col_is_crisp_barrier(pref, w, lim_b, orient, a, ub0, ub1)) {
                        cb_bar = 1; break;
                    }
                }
                if (cb_bar) continue;
                if (ga <= ext && cc_blocked && cc_blocked[ci]) return 1;
                int h_tot = 0, h_bg = 0, h_pan = 0, h_sub = 0;
                kp_gn_cc_halo_stats(g_eff, crisp, in_panel, is_dark, w, h, cx0, cy0, cx1, cy1,
                                    &h_tot, &h_bg, &h_pan, &h_sub);
                if (h_tot > 0 && h_sub > 0 && h_pan * 100 > 70 * h_sub && h_bg * 100 >= 30 * h_tot) {
                    if (ga <= ext) near_pan = 1;
                    int multi_w = (la >= 2 * med_h
                                   && kp_gn_cc_mid_transitions(clbl, w, cid, cx0, cy0, cx1, cy1, orient) >= 4) ? 1 : 0;
                    pan_cnt += multi_w ? 2 : 1;
                    if (near_pan && pan_cnt >= 2) return 1;
                }
            }
        }
    }
    return 0;
}

/* Exact-D1 symmetric check whether pixel `(a, p)` (or its `±1` diagonal corner along `a`)
 * belongs to a valid candidate glyph CC (`is_cand_cc`). */
static inline int kp_gn_cand_near_px(
    const int32_t *clbl, const uint8_t *is_cand_cc, int nc, int w, int h, int orient, int a, int p
) {
    if (!is_cand_cc) return 0;
    int lim_a = orient ? h : w;
    for (int da = -1; da <= 1; da++) {
        int aa = a + da;
        if (aa < 0 || aa >= lim_a) continue;
        size_t idx = orient ? ((size_t)aa * (size_t)w + (size_t)p)
                            : ((size_t)p * (size_t)w + (size_t)aa);
        int32_t cid = clbl[idx];
        if (cid > 0 && cid <= nc && is_cand_cc[cid - 1]) return 1;
    }
    return 0;
}

/* Evaluate one margin probe pixel at `(a, p1)` (with outer neighbors `p2`, `p3`) cleanly and
 * symmetrically: distinguishes 1px AA between two adjacent candidate text chains (`gap = 1..2px`,
 * e.g. ryo-ruby or tightly leaded 3-line H / 3-col V) from uniform halftone shading (`out_paper=0`). */
static inline void kp_gn_eval_margin_px(
    const uint8_t *g_eff, const int32_t *clbl, const uint8_t *is_cand_cc, int nc,
    int is_dark, int w, int h, int orient, int a, int p1, int p2, int p3, int off,
    int *out_ok, int *out_st, int *out_paper, int *out_nc
) {
    int lim_b = orient ? w : h;
    size_t i1 = orient ? ((size_t)a * (size_t)w + (size_t)p1)
                       : ((size_t)p1 * (size_t)w + (size_t)a);
    uint8_t v1 = g_eff[i1];
    int ok1 = (is_dark ? (v1 <= 60u) : (v1 >= 195u)) ? 1 : 0;
    int aa1 = (is_dark ? (v1 <= 85u) : (v1 >= 170u)) ? 1 : 0;
    int nc1 = (is_dark ? (v1 <= 110u) : (v1 >= 145u)) ? 1 : 0;
    int ok = ok1, ok_st = ok1, ok_paper = ok1;
    if (!ok && off == 1 && clbl[i1] <= 0 && nc1 && p2 >= 0 && p2 < lim_b) {
        size_t i2 = orient ? ((size_t)a * (size_t)w + (size_t)p2)
                           : ((size_t)p2 * (size_t)w + (size_t)a);
        uint8_t v2 = g_eff[i2];
        if (is_dark ? (v2 <= 60u) : (v2 >= 195u)) {
            ok = 1; ok_st = 1; ok_paper = 1;
        } else if (aa1) {
            if (kp_gn_cand_near_px(clbl, is_cand_cc, nc, w, h, orient, a, p2)) {
                ok = 1; ok_st = 1;
            } else if (clbl[i2] <= 0 && (is_dark ? (v2 <= 85u) : (v2 >= 170u))) {
                ok = 1;
                if (p3 >= 0 && p3 < lim_b
                    && kp_gn_cand_near_px(clbl, is_cand_cc, nc, w, h, orient, a, p3)) {
                    ok_st = 1;
                }
            }
        }
    }
    *out_ok = ok; *out_st = ok_st; *out_paper = ok_paper; *out_nc = nc1;
}

/* Per-cell local outer-margin paper check (100% skew-invariant, staggered-Y-invariant, AA-tolerant):
 * verifies that along BOTH sides of every cell in a chain, pixels 1px outside (or 2px past soft AA)
 * are clean paper (`>= 88%` of total cell span on each side, `>= 95%` strict on at least one side,
 * and `<= 25%` panel overlap on at least one side). Sets `*out_has_paper = 1u` iff at least one side
 * touches real substrate paper (`>= 195u` light / `<= 60u` dark) rather than interior AA-only neighbors,
 * so multi-line blocks inside uniform `175u`/`80u` halftone shading cannot mutually self-certify! */
static int kp_gn_chain_has_clean_local_margin(
    const uint8_t *g_eff, const uint8_t *in_panel, const int32_t *clbl,
    const uint8_t *is_cand_cc, int nc, int is_dark, int w, int h, int orient,
    const kp_gn_cell_t *cells, const int *act_idx, const kp_gn_graph_t *gr,
    int chain_id, const int *members, int n_mem, uint8_t *out_has_paper
) {
    if (out_has_paper) *out_has_paper = 0u;
    int lim_b = orient ? w : h;
    int side_strict_pct[2] = { -1, -1 }, side_paper_pct[2] = { -1, -1 };
    int side_ip_pct[2] = { 100, 100 }, side_ok[2] = { 0, 0 };
    for (int side = 0; side < 2; side++) {
        int off1_nc_ok = 0, off1_ip = 100;
        for (int off = 1; off <= 2; off++) {
            int sc = 0, s_strict = 0, s_paper = 0, snc = 0, sip = 0, stot = 0, oob_px = 0;
            for (int m = 0; m < n_mem; m++) {
                const kp_gn_cell_t *c = &cells[act_idx[members[m]]];
                int a0 = orient ? c->y0 : c->x0, a1 = orient ? c->y1 : c->x1;
                int b0 = orient ? c->x0 : c->y0, b1 = orient ? c->x1 : c->y1;
                int p1 = (side == 0) ? (b0 - off) : (b1 - 1 + off);
                if (p1 < 0 || p1 >= lim_b) {
                    /* Zero-margin physical page-edge bleed (`b0 == 0` or `b1 == lim_b`): never a floating note */
                    if (off == 1) return 0;
                    oob_px += kp_max_i(0, a1 - a0);
                    continue;
                }
                int p2 = (side == 0) ? (b0 - off - 1) : (b1 + off);
                int p3 = (side == 0) ? (b0 - off - 2) : (b1 + off + 1);
                for (int a = a0; a < a1; a++) {
                    size_t i1 = orient ? ((size_t)a * (size_t)w + (size_t)p1)
                                       : ((size_t)p1 * (size_t)w + (size_t)a);
                    int ok = 0, ok_st = 0, ok_pap = 0, nc1 = 0;
                    kp_gn_eval_margin_px(g_eff, clbl, is_cand_cc, nc, is_dark, w, h, orient,
                                         a, p1, p2, p3, off, &ok, &ok_st, &ok_pap, &nc1);
                    if (ok) sc++;
                    if (ok_st) s_strict++;
                    if (ok_pap) s_paper++;
                    if (nc1) snc++;
                    if (in_panel[i1]) sip++;
                    stot++;
                }
            }
            if (oob_px > 0 && (stot <= 0 || oob_px * 2 >= stot + oob_px)) {
                /* Majority (or all) of chain sits 1px from trimmed edge (`off == 2` OOB): require
                 * verified non-crisp row at `off == 1` plus clean in-bounds cells; opposite side >= 95%! */
                if (off == 2 && !side_ok[side] && off1_nc_ok
                    && (stot <= 0 || (sc * 100) / stot >= 88)) {
                    side_ok[side] = 2;
                    side_ip_pct[side] = off1_ip;
                }
                break;
            }
            if (stot <= 0) break;
            int cp = (sc * 100) / stot;
            int sp = (s_strict * 100) / stot;
            int pp = (s_paper * 100) / stot;
            int ncp = (snc * 100) / stot;
            int ip = (sip * 100) / stot;
            if (off == 1 && ncp >= 88 && ip <= 25) { off1_nc_ok = 1; off1_ip = ip; }
            if (sp > side_strict_pct[side]) side_strict_pct[side] = sp;
            if (pp > side_paper_pct[side]) side_paper_pct[side] = pp;
            if (cp >= 88) {
                if (!side_ok[side] || ip < side_ip_pct[side]) side_ip_pct[side] = ip;
                side_ok[side] = 1;
            }
        }
        if (!side_ok[side]) return 0;
    }
    int rp_best[2] = { -1, -1 };
    if (orient == 0 && n_mem >= 2 && gr) {
        /* Skew-invariant exact-D1 piecewise inter-cell gap envelope check: scans each cell AND
         * each mutual L<->R inter-cell gap at its exact linear midpoint Y envelope (follows ±3.5°
         * scan skew cleanly without jumping into empty sky above jagged petals or slicing lines!). */
        int sp_best[2] = { -1, -1 };
        for (int side = 0; side < 2; side++) {
            int s_ok = 0, off1_nc = 0;
            for (int off = 1; off <= 2; off++) {
                int sc = 0, s_strict = 0, s_paper = 0, snc = 0, stot = 0, oob_px = 0;
                for (int m = 0; m < n_mem; m++) {
                    int u = members[m];
                    const kp_gn_cell_t *cu = &cells[act_idx[u]];
                    /* Scan cell span */
                    int yu = (side == 0) ? (cu->y0 - off) : (cu->y1 - 1 + off);
                    if (yu < 0 || yu >= h) {
                        if (off == 1) return 0;
                        oob_px += kp_max_i(0, cu->x1 - cu->x0);
                    } else {
                        int y2 = (side == 0) ? (cu->y0 - off - 1) : (cu->y1 + off);
                        int y3 = (side == 0) ? (cu->y0 - off - 2) : (cu->y1 + off + 1);
                        for (int x = cu->x0; x < cu->x1; x++) {
                            int ok = 0, ok_st = 0, ok_pap = 0, nc1 = 0;
                            kp_gn_eval_margin_px(g_eff, clbl, is_cand_cc, nc, is_dark, w, h, 0,
                                                 x, yu, y2, y3, off, &ok, &ok_st, &ok_pap, &nc1);
                            if (ok) sc++;
                            if (ok_st) s_strict++;
                            if (ok_pap) s_paper++;
                            if (nc1) snc++;
                            stot++;
                        }
                    }
                    /* Scan mutual L<->R inter-cell gap `[cu.x1 .. cv.x0)` at linear midpoint Y */
                    int v = gr->nbr_r[u];
                    if (v >= 0 && gr->nbr_l[v] == u && gr->h_cid[v] == chain_id) {
                        const kp_gn_cell_t *cv = &cells[act_idx[v]];
                        int gx0 = cu->x1, gx1 = cv->x0;
                        if (gx1 > gx0) {
                            int y_ref = (side == 0) ? ((cu->y0 + cv->y0) / 2) : ((cu->y1 + cv->y1) / 2);
                            int yg = (side == 0) ? (y_ref - off) : (y_ref - 1 + off);
                            if (yg < 0 || yg >= h) {
                                if (off == 1) return 0;
                                oob_px += gx1 - gx0;
                            } else {
                                int y2 = (side == 0) ? (y_ref - off - 1) : (y_ref + off);
                                int y3 = (side == 0) ? (y_ref - off - 2) : (y_ref + off + 1);
                                for (int x = gx0; x < gx1; x++) {
                                    int ok = 0, ok_st = 0, ok_pap = 0, nc1 = 0;
                                    kp_gn_eval_margin_px(g_eff, clbl, is_cand_cc, nc, is_dark, w, h, 0,
                                                         x, yg, y2, y3, off, &ok, &ok_st, &ok_pap, &nc1);
                                    if (ok) sc++;
                                    if (ok_st) s_strict++;
                                    if (ok_pap) s_paper++;
                                    if (nc1) snc++;
                                    stot++;
                                }
                            }
                        }
                    }
                }
                if (oob_px > 0 && (stot <= 0 || oob_px * 2 >= stot + oob_px)) {
                    if (off == 2 && !s_ok && off1_nc && (stot <= 0 || (sc * 100) / stot >= 88)) s_ok = 2;
                    break;
                }
                if (stot <= 0) break;
                int cp = (sc * 100) / stot;
                int sp = (s_strict * 100) / stot;
                int pp = (s_paper * 100) / stot;
                if (off == 1 && (snc * 100) / stot >= 88) off1_nc = 1;
                if (sp > sp_best[side]) sp_best[side] = sp;
                if (pp > rp_best[side]) rp_best[side] = pp;
                if (cp >= 88) s_ok = 1;
            }
            if (!s_ok) return 0;
        }
        if (sp_best[0] < 0 && sp_best[1] < 0) return 0;
        if (kp_max_i(sp_best[0], sp_best[1]) < 95) return 0;
    }
    if (side_ok[0] == 2 && side_ok[1] == 2) return 0;
    int max_cl = 0;
    if (side_ok[0] == 1 && side_strict_pct[0] > max_cl) max_cl = side_strict_pct[0];
    if (side_ok[1] == 1 && side_strict_pct[1] > max_cl) max_cl = side_strict_pct[1];
    if (max_cl < 95) return 0;
    if (kp_min_i(side_ip_pct[0], side_ip_pct[1]) > 25 || (side_ip_pct[0] + side_ip_pct[1]) > 110) return 0;
    if (out_has_paper) {
        int max_pap = 0;
        if (side_ok[0] == 1 && side_paper_pct[0] > max_pap) max_pap = side_paper_pct[0];
        if (side_ok[1] == 1 && side_paper_pct[1] > max_pap) max_pap = side_paper_pct[1];
        /* Uniform 175u/80u halftone shading yields 0% real substrate paper, while real notes with
         * sparse 1-char ruby/bouten on both sides retain >=50% real paper (`max_cl >= 95` already
         * enforces 95% total clean+AA margin!). */
        int env_pap = (orient == 0 && n_mem >= 2 && gr) ? (kp_max_i(rp_best[0], rp_best[1]) >= 50) : 1;
        *out_has_paper = (max_pap >= 50 && env_pap) ? 1u : 0u;
    }
    return 1;
}

typedef struct {
    kp_sbox_t box;
    int med_w, med_h, med_em;
    int med_step2; /* 2x median intra-chain gap */
    int n_mem;
    int mem_off;
    uint8_t valid; /* 0=invalid, 1=full, 2=2-cell V/short H stub, 3=ruby lane, 4=2-cell H-ruby cand */
    uint8_t has_paper; /* 1u iff >=50% real substrate paper on at least one outer margin */
    int ruby_host;
} kp_gn_chain_t;

static int kp_gn_build_chains_info(
    const uint8_t *g_eff, const uint8_t *crisp, const uint8_t *in_panel, int is_dark,
    int w, int h, int orient, int min_ch, int solid_min_dim,
    const int32_t *clbl, const int *cbox, int nc, const uint8_t *cc_blocked,
    const uint8_t *is_cand_cc,
    const uint32_t *pref, const kp_gn_cc_t *cands, const int *cand_next,
    const kp_gn_cell_t *cells, const int *act_idx, int n_act,
    const kp_gn_graph_t *gr, kp_gn_chain_t **out_ch, int **out_mem
) {
    int n_c = orient ? gr->n_vc : gr->n_hc;
    *out_ch = NULL; *out_mem = NULL;
    if (n_c <= 0) return 0;

    kp_gn_chain_t *ch = (kp_gn_chain_t *)kp_calloc_n((size_t)n_c, sizeof(kp_gn_chain_t));
    int *mem = (int *)kp_calloc_n((size_t)kp_max_i(1, n_act), sizeof(int));
    int *cur = (int *)kp_calloc_n((size_t)n_c, sizeof(int));
    int *tmp_w = (int *)kp_malloc_n((size_t)kp_max_i(1, n_act), sizeof(int));
    int *tmp_h = (int *)kp_malloc_n((size_t)kp_max_i(1, n_act), sizeof(int));
    int *tmp_g = (int *)kp_malloc_n((size_t)kp_max_i(1, n_act), sizeof(int));
    uint8_t *in_line = (uint8_t *)kp_calloc_n((size_t)nc, 1u);
    int *end_seen = (int *)kp_calloc_n((size_t)nc, sizeof(int));
    if (!ch || !mem || !cur || !tmp_w || !tmp_h || !tmp_g || !in_line || !end_seen) {
        free(ch); free(mem); free(cur); free(tmp_w); free(tmp_h); free(tmp_g);
        free(in_line); free(end_seen);
        return -1;
    }

    const int *cid_arr = orient ? gr->v_cid : gr->h_cid;
    for (int i = 0; i < n_act; i++) ch[cid_arr[i]].n_mem++;
    int off = 0;
    for (int c = 0; c < n_c; c++) {
        ch[c].mem_off = off; cur[c] = off; off += ch[c].n_mem;
        ch[c].box = kp_sbox_mk(w, h, -1, -1);
        ch[c].ruby_host = -1;
    }
    for (int i = 0; i < n_act; i++) {
        int c = cid_arr[i];
        mem[cur[c]++] = i;
    }
    free(cur);

    for (int c = 0; c < n_c; c++) {
        int nm = ch[c].n_mem, mo = ch[c].mem_off;
        if (nm <= 0) continue;
        int n_hol = 0, n_solid = 0, n_orig = 0, tot_tr = 0, ng = 0;
        int64_t sum_a = 0, tot_area = 0, cell_sub = 0, cell_pan = 0;
        for (int k = 0; k < nm; k++) {
            int ai = mem[mo + k];
            const kp_gn_cell_t *cl = &cells[act_idx[ai]];
            if (cl->x0 < ch[c].box.x0) ch[c].box.x0 = cl->x0;
            if (cl->y0 < ch[c].box.y0) ch[c].box.y0 = cl->y0;
            if (cl->x1 > ch[c].box.x1) ch[c].box.x1 = cl->x1;
            if (cl->y1 > ch[c].box.y1) ch[c].box.y1 = cl->y1;
            tmp_w[k] = cl->x1 - cl->x0;
            tmp_h[k] = cl->y1 - cl->y0;
            sum_a += (int64_t)(orient ? tmp_h[k] : tmp_w[k]);
            tot_area += (int64_t)cl->area;
            for (int cy = cl->y0; cy < cl->y1; cy++) {
                size_t crow = (size_t)cy * (size_t)w;
                for (int cx = cl->x0; cx < cl->x1; cx++) {
                    if (!crisp[crow + (size_t)cx]) {
                        cell_sub++;
                        if (in_panel[crow + (size_t)cx]) cell_pan++;
                    }
                }
            }
            n_orig += cl->n_ccs;
            tot_tr += cl->max_tr;
            if (cl->flags & 4u) n_hol++;
            int all_h_bars = (orient == 1 && cl->cc_head >= 0) ? 1 : 0;
            int all_sh_h = (cl->cc_head >= 0) ? 1 : 0;
            if (cl->cc_head >= 0) {
                for (int ci = cl->cc_head; ci >= 0; ci = cand_next[ci]) {
                    if (!(cands[ci].flags & 64u)) all_h_bars = 0;
                    if (!(cands[ci].flags & 128u)) all_sh_h = 0;
                }
            }
            if ((int64_t)cl->area * 100LL >= 92LL * (int64_t)tmp_w[k] * (int64_t)tmp_h[k]
                || all_h_bars || all_sh_h
                || (cl->n_ccs == 1 && cl->cc_head >= 0
                    && (cands[cl->cc_head].flags & (32u | 64u)))) {
                n_solid++;
            }
            int nxt = orient ? gr->nbr_d[ai] : gr->nbr_r[ai];
            if (nxt >= 0 && cid_arr[nxt] == c) {
                tmp_g[ng++] = orient ? gr->dy_d[ai] : gr->dx_r[ai];
            }
        }
        kp_gn_heapsort_ints(tmp_w, nm);
        kp_gn_heapsort_ints(tmp_h, nm);
        ch[c].med_w = (tmp_w[(nm - 1) / 2] + tmp_w[nm / 2]) / 2;
        ch[c].med_h = (tmp_h[(nm - 1) / 2] + tmp_h[nm / 2]) / 2;
        ch[c].med_em = kp_max_i(ch[c].med_w, ch[c].med_h);
        if (ng > 0) {
            kp_gn_heapsort_ints(tmp_g, ng);
            ch[c].med_step2 = tmp_g[(ng - 1) / 2] + tmp_g[ng / 2];
        } else {
            ch[c].med_step2 = -1;
        }
        if (n_hol * 2 > nm || n_solid * 2 > nm) continue;
        /* Reject open-panel interior artwork clumps sitting >70% inside core panel interior (`pm >= 160`) */
        if (cell_sub > 0 && cell_pan * 100LL > 70LL * cell_sub) continue;

        int a0 = orient ? ch[c].box.y0 : ch[c].box.x0;
        int a1 = orient ? ch[c].box.y1 : ch[c].box.x1;
        int b0 = orient ? ch[c].box.x0 : ch[c].box.y0;
        int b1 = orient ? ch[c].box.x1 : ch[c].box.y1;
        int len_a = a1 - a0, len_b = b1 - b0;
        int med_b = orient ? ch[c].med_w : ch[c].med_h;
        if (med_b < min_ch && ch[c].med_h < min_ch) continue;
        /* Anti-hatching non-overlap check along reading axis & solid decorative strip (`>= 75%` ink fill) */
        if (nm >= 2 && sum_a * 100LL > 138LL * (int64_t)kp_max_i(1, len_a)) continue;
        if (nm >= 3 && tot_area * 100LL >= 75LL * (int64_t)kp_max_i(1, len_a) * (int64_t)kp_max_i(1, len_b)) continue;

        uint8_t cand_valid = 0u;
        if (orient == 0) {
            int min_la = (nm >= 2) ? kp_max_i(24, (18 * ch[c].med_h) / 10)
                                   : kp_max_i(24, 3 * ch[c].med_h);
            if (nm >= 3 && len_a >= min_la) {
                cand_valid = 1u;
            } else if (nm >= 3 && len_a >= kp_max_i(14, ch[c].med_h)) {
                cand_valid = 2u; /* short narrow 3-char H-line tail stub (attaches to adjacent full H-line) */
            } else if (nm == 2 && len_a >= min_la) {
                /* Also check for a sandwiched small operator/punctuation CC (`+`, `-`, `:`, `.`)
                 * between the 2 horizontal cells (e.g. `"1 + 2"`)! */
                int sand_cnt = 0;
                if (n_orig < 3 && tot_tr < 8) {
                    const kp_gn_cell_t *c0 = &cells[act_idx[mem[mo]]];
                    const kp_gn_cell_t *c1 = &cells[act_idx[mem[mo + 1]]];
                    int gx0 = kp_min_i(c0->x1, c1->x1), gx1 = kp_max_i(c0->x0, c1->x0);
                    int gy0 = kp_min_i(c0->y0, c1->y0), gy1 = kp_max_i(c0->y1, c1->y1);
                    if (gx1 > gx0) {
                        for (int y = gy0; y < gy1 && !sand_cnt; y++) {
                            const int32_t *lr = clbl + (size_t)y * (size_t)w;
                            for (int x = gx0; x < gx1; x++) {
                                int32_t cid = lr[x];
                                if (cid <= 0 || cid > nc) continue;
                                int ci = (int)(cid - 1);
                                if (cc_blocked && cc_blocked[ci]) continue;
                                if (cbox[ci * 5 + 0] >= gx0 && cbox[ci * 5 + 2] <= gx1
                                    && cbox[ci * 5 + 1] >= gy0 - 2 && cbox[ci * 5 + 3] <= gy1 + 2
                                    && cbox[ci * 5 + 4] >= 4) {
                                    sand_cnt = 1; break;
                                }
                            }
                        }
                    }
                }
                if (n_orig >= 3 || tot_tr >= 8 || sand_cnt) cand_valid = 1u;
                else if (ch[c].med_h >= min_ch) cand_valid = 4u; /* 2-char H-ruby candidate */
            } else if (nm == 2 && ch[c].med_h >= min_ch && len_a >= kp_max_i(10, ch[c].med_h)) {
                cand_valid = 4u; /* sparse 2-char interior H-ruby candidate (Step 4c-a only!) */
            } else if (nm == 1 && len_a >= min_la && tot_tr >= 12) {
                cand_valid = 1u;
            }
        } else {
            int min_la = (nm >= 3) ? kp_max_i(24, (18 * ch[c].med_em) / 10)
                                   : kp_max_i(24, 3 * ch[c].med_em);
            if (nm >= 3 && len_a >= min_la) {
                cand_valid = 1u;
            } else if (nm == 2 && ch[c].med_h >= min_ch && len_a >= kp_max_i(16, 2 * ch[c].med_h)) {
                /* Check for a sandwiched vertical chouonpu (`ー`, `flat_v_rule`) between the 2 cells
                 * (e.g. 3-char vertical `ラ ー メ`), symmetric with orient==0 `"1 + 2"`! */
                int sand_v = 0;
                const kp_gn_cell_t *c0 = &cells[act_idx[mem[mo]]];
                const kp_gn_cell_t *c1 = &cells[act_idx[mem[mo + 1]]];
                int gy0 = kp_min_i(c0->y1, c1->y1), gy1 = kp_max_i(c0->y0, c1->y0);
                int gx0 = kp_min_i(c0->x0, c1->x0), gx1 = kp_max_i(c0->x1, c1->x1);
                if (gy1 > gy0 && gy1 - gy0 >= (ch[c].med_em * 5) / 10) {
                    for (int y = gy0; y < gy1 && !sand_v; y++) {
                        const int32_t *lr = clbl + (size_t)y * (size_t)w;
                        for (int x = gx0; x < gx1; x++) {
                            int32_t cid = lr[x];
                            if (cid <= 0 || cid > nc) continue;
                            int ci = (int)(cid - 1);
                            if (cc_blocked && cc_blocked[ci]) continue;
                            int cw_i = cbox[ci * 5 + 2] - cbox[ci * 5 + 0];
                            int ch_i = cbox[ci * 5 + 3] - cbox[ci * 5 + 1];
                            if (cbox[ci * 5 + 1] >= gy0 && cbox[ci * 5 + 3] <= gy1
                                && cbox[ci * 5 + 0] >= gx0 - 2 && cbox[ci * 5 + 2] <= gx1 + 2
                                && ch_i * 100 >= 55 * ch[c].med_em && cw_i <= ch[c].med_em) {
                                sand_v = 1; break;
                            }
                        }
                    }
                }
                cand_valid = sand_v ? 1u : 2u; /* 1u = 3-char with chouonpu, 2u = 2-char trailing stub */
            } else if (nm == 1 && len_a >= min_la && tot_tr >= 12) {
                cand_valid = 1u;
            }
        }
        if (cand_valid == 0u) continue;
        uint8_t c_has_paper = 0u;
        if (!kp_gn_chain_has_clean_local_margin(g_eff, in_panel, clbl, is_cand_cc, nc, is_dark,
                                                w, h, orient, cells, act_idx, gr, c, mem + mo, nm,
                                                &c_has_paper)) {
            continue;
        }
        /* Reject truncated stumps that continue directly into masked panel dialogue/art */
        for (int k = 0; k < nm; k++) {
            for (int ci = cells[act_idx[mem[mo + k]]].cc_head; ci >= 0; ci = cand_next[ci]) {
                in_line[cands[ci].cid - 1] = 1u;
            }
        }
        int trunc = kp_gn_line_continues_into_masked_phrase(
            g_eff, crisp, in_panel, is_dark, w, h, orient, clbl, cbox, nc, cc_blocked, pref,
            a0, a1, b0, b1, kp_max_i(min_ch, orient ? ch[c].med_em : ch[c].med_h),
            solid_min_dim, in_line, end_seen, c + 1);
        for (int k = 0; k < nm; k++) {
            for (int ci = cells[act_idx[mem[mo + k]]].cc_head; ci >= 0; ci = cand_next[ci]) {
                in_line[cands[ci].cid - 1] = 0u;
            }
        }
        if (trunc) continue;
        ch[c].valid = cand_valid;
        ch[c].has_paper = c_has_paper;
    }

    free(tmp_w); free(tmp_h); free(tmp_g); free(in_line); free(end_seen);
    *out_ch = ch; *out_mem = mem;
    return 0;
}

/* Exact-D1 panel-wing & full-line panel-barrier hit predicate shared by skew-aligned & fallback checks. */
static int kp_gn_wing_counts_hit(const int *w_cnt, const int *w_tot, int n_dy, int wing_min) {
    int w_rows = 0, w_wide = 0, w_full = 0;
    for (int dy = 0; dy < n_dy; dy++) {
        if (w_tot[dy] > 0 && w_cnt[dy] * 10 >= 9 * w_tot[dy]) {
            w_full++;
            if (w_full >= 6 && w_cnt[dy] >= wing_min) return 1;
        }
        if (w_cnt[dy] >= wing_min) {
            w_rows++;
            if (w_tot[dy] > 0 && w_cnt[dy] * 4 >= w_tot[dy]) w_wide++;
            if (w_rows >= 6 || w_wide >= 4) return 1;
        }
    }
    return 0;
}

static int kp_gn_hgap_has_wing(
    const uint32_t *pref_v, int w, int ga0, int ga1, int ox0, int ox1, int wing_min
) {
    if (ga1 <= ga0 || ox1 <= ox0) return 0;
    int ow = kp_max_i(1, ox1 - ox0);
    int w_cnt[64] = {0}, w_tot[64] = {0};
    int n_dy = kp_min_i(64, ga1 - ga0);
    for (int dy = 0; dy < n_dy; dy++) {
        w_cnt[dy] = (int)(kp_gn_pref_col_diff(pref_v, w, 1, ga0 + dy, ox0, ox1) >> 16);
        w_tot[dy] = ow;
    }
    return kp_gn_wing_counts_hit(w_cnt, w_tot, n_dy, wing_min);
}

/* Unified exact-D1 axis-agnostic pairwise gap (in 2x coords) between overlapping cells of two
 * chains `c1` and `c2` (`orient == 1`: V-chains along X; `orient == 0`: H-chains along Y).
 * Immune to ±3.5° scan skew, single-glyph descenders, and >64 cells; checks per-cell-pair crisp
 * barriers, skew-aligned panel wings (`orient == 0 && wing_min > 0`), and staggered brickwork! */
static int kp_gn_chains_pairwise_gap2(
    const kp_gn_cell_t *cells, const int *act_idx, const int *cmem,
    const kp_gn_chain_t *c1, const kp_gn_chain_t *c2,
    const uint32_t *pref_h, const uint32_t *pref_v, int w, int h,
    int orient, int wing_min,
    int **io_gbuf, int *io_gcap, int *out_has_barrier, int *out_brick_rej,
    int *out_side
) {
    *out_has_barrier = 0;
    if (out_brick_rej) *out_brick_rej = 0;
    if (out_side) *out_side = 0;
    int ng = 0, brick_hits1 = 0, brick_hits2 = 0, n_lo = 0, n_hi = 0;
    int wing_cnt[64], wing_tot[64], max_wdy = 0;
    if (!orient && wing_min > 0) {
        memset(wing_cnt, 0, sizeof(wing_cnt));
        memset(wing_tot, 0, sizeof(wing_tot));
    }
    for (int i = 0; i < c1->n_mem; i++) {
        const kp_gn_cell_t *a = &cells[act_idx[cmem[c1->mem_off + i]]];
        int as = orient ? (a->y1 - a->y0) : (a->x1 - a->x0);
        int n_ov40 = 0, close_ov40 = 0;
        for (int j = 0; j < c2->n_mem; j++) {
            const kp_gn_cell_t *b = &cells[act_idx[cmem[c2->mem_off + j]]];
            int bs = orient ? (b->y1 - b->y0) : (b->x1 - b->x0);
            int ob0 = orient ? kp_max_i(a->y0, b->y0) : kp_max_i(a->x0, b->x0);
            int ob1 = orient ? kp_min_i(a->y1, b->y1) : kp_min_i(a->x1, b->x1);
            int ov = ob1 - ob0;
            if (ov <= 0 || ov * 3 < kp_min_i(as, bs)) continue;
            int ctr1 = orient ? (a->x0 + a->x1) : (a->y0 + a->y1);
            int ctr2 = orient ? (b->x0 + b->x1) : (b->y0 + b->y1);
            if (ctr1 < ctr2) n_lo++;
            else if (ctr1 > ctr2) n_hi++;
            int gap = orient ? kp_max_i(0, kp_max_i(b->x0 - a->x1, a->x0 - b->x1))
                             : kp_max_i(0, kp_max_i(b->y0 - a->y1, a->y0 - b->y1));
            if (ov * 10 >= 4 * kp_max_i(as, bs)) {
                n_ov40++;
                if (gap <= 3) close_ov40++;
            }
            int ga0 = orient ? ((a->x1 <= b->x0) ? a->x1 : b->x1)
                             : ((a->y1 <= b->y0) ? a->y1 : b->y1);
            int ga1 = orient ? ((a->x1 <= b->x0) ? b->x0 : a->x0)
                             : ((a->y1 <= b->y0) ? b->y0 : a->y0);
            if (ga1 > ga0) {
                const uint32_t *pmain = orient ? pref_h : pref_v;
                const uint32_t *pperp = orient ? pref_v : pref_h;
                if (kp_gn_gap_has_barrier_pref(pmain, pperp, w, h, 1 - orient, ga0, ga1, ob0, ob1,
                                               orient ? 1 : (wing_min <= 0))) {
                    *out_has_barrier = 1;
                    return INT_MAX;
                }
                if (!orient && wing_min > 0) {
                    int n_dy = kp_min_i(64, ga1 - ga0);
                    if (n_dy > max_wdy) max_wdy = n_dy;
                    for (int dy = 0; dy < n_dy; dy++) {
                        wing_cnt[dy] += (int)(kp_gn_pref_col_diff(pref_v, w, 1, ga0 + dy, ob0, ob1) >> 16);
                        wing_tot[dy] += ov;
                    }
                }
            }
            if (ng >= *io_gcap) {
                int ncap = (*io_gcap < 64) ? 64 : ((*io_gcap <= INT_MAX / 2) ? (*io_gcap * 2) : INT_MAX);
                size_t nb = 0u;
                if (ncap <= *io_gcap || !kp_mul_size((size_t)ncap, sizeof(int), &nb)) {
                    *out_has_barrier = -1;
                    return INT_MAX;
                }
                int *nbuf = (int *)realloc(*io_gbuf, nb);
                if (!nbuf) { *out_has_barrier = -1; return INT_MAX; }
                *io_gbuf = nbuf; *io_gcap = ncap;
            }
            (*io_gbuf)[ng++] = 2 * gap;
        }
        if (n_ov40 >= 2 && close_ov40 >= 2) brick_hits1++;
    }
    if (!orient && wing_min > 0 && max_wdy > 0 && kp_gn_wing_counts_hit(wing_cnt, wing_tot, max_wdy, wing_min)) {
        *out_has_barrier = 1;
        return INT_MAX;
    }
    for (int j = 0; j < c2->n_mem; j++) {
        const kp_gn_cell_t *b = &cells[act_idx[cmem[c2->mem_off + j]]];
        int bs = orient ? (b->y1 - b->y0) : (b->x1 - b->x0);
        int n_ov40 = 0, close_ov40 = 0;
        for (int i = 0; i < c1->n_mem; i++) {
            const kp_gn_cell_t *a = &cells[act_idx[cmem[c1->mem_off + i]]];
            int as = orient ? (a->y1 - a->y0) : (a->x1 - a->x0);
            int ov = orient ? (kp_min_i(a->y1, b->y1) - kp_max_i(a->y0, b->y0))
                            : (kp_min_i(a->x1, b->x1) - kp_max_i(a->x0, b->x0));
            if (ov <= 0 || ov * 10 < 4 * kp_max_i(as, bs)) continue;
            int gap = orient ? kp_max_i(0, kp_max_i(b->x0 - a->x1, a->x0 - b->x1))
                             : kp_max_i(0, kp_max_i(b->y0 - a->y1, a->y0 - b->y1));
            n_ov40++;
            if (gap <= 3) close_ov40++;
        }
        if (n_ov40 >= 2 && close_ov40 >= 2) brick_hits2++;
    }
    if (orient) {
        int elong_v = (c1->med_h * 10 >= 13 * kp_max_i(1, c1->med_w)
                       && c2->med_h * 10 >= 13 * kp_max_i(1, c2->med_w)) ? 1 : 0;
        if (elong_v && (brick_hits1 >= 3 || brick_hits2 >= 3)) {
            if (out_brick_rej && brick_hits1 >= 3 && brick_hits2 >= 3
                && (brick_hits1 + brick_hits2) * 10 >= 5 * kp_max_i(1, c1->n_mem + c2->n_mem - 2)) {
                *out_brick_rej = 1;
            }
            *out_has_barrier = 1;
            return INT_MAX;
        }
    } else if (c1->n_mem >= 4 && c2->n_mem >= 4) {
        int elong_h = (c1->med_w * 10 >= 13 * kp_max_i(1, c1->med_h)
                       && c2->med_w * 10 >= 13 * kp_max_i(1, c2->med_h)) ? 1 : 0;
        if (elong_h && (brick_hits1 >= 3 || brick_hits2 >= 3)) {
            if (out_brick_rej && brick_hits1 >= 3 && brick_hits2 >= 3
                && (brick_hits1 + brick_hits2) * 10 >= 5 * kp_max_i(1, c1->n_mem + c2->n_mem - 2)) {
                *out_brick_rej = 1;
            }
            *out_has_barrier = 1;
            return INT_MAX;
        }
    }
    if (out_side) {
        if (n_lo > n_hi) *out_side = -1;
        else if (n_hi > n_lo) *out_side = 1;
        else {
            int bc1 = orient ? (c1->box.x0 + c1->box.x1) : (c1->box.y0 + c1->box.y1);
            int bc2 = orient ? (c2->box.x0 + c2->box.x1) : (c2->box.y0 + c2->box.y1);
            *out_side = (bc1 < bc2) ? -1 : ((bc1 > bc2) ? 1 : 0);
        }
    }
    if (ng == 0) {
        int gap = orient ? kp_max_i(0, kp_max_i(c2->box.x0 - c1->box.x1, c1->box.x0 - c2->box.x1))
                         : kp_max_i(0, kp_max_i(c2->box.y0 - c1->box.y1, c1->box.y0 - c2->box.y1));
        int ga0 = orient ? ((c1->box.x1 <= c2->box.x0) ? c1->box.x1 : c2->box.x1)
                         : ((c1->box.y1 <= c2->box.y0) ? c1->box.y1 : c2->box.y1);
        int ga1 = orient ? ((c1->box.x1 <= c2->box.x0) ? c2->box.x0 : c1->box.x0)
                         : ((c1->box.y1 <= c2->box.y0) ? c2->box.y0 : c1->box.y0);
        int ob0 = orient ? kp_max_i(c1->box.y0, c2->box.y0) : kp_max_i(c1->box.x0, c2->box.x0);
        int ob1 = orient ? kp_min_i(c1->box.y1, c2->box.y1) : kp_min_i(c1->box.x1, c2->box.x1);
        if (ga1 > ga0) {
            const uint32_t *pmain = orient ? pref_h : pref_v;
            const uint32_t *pperp = orient ? pref_v : pref_h;
            if (kp_gn_gap_has_barrier_pref(pmain, pperp, w, h, 1 - orient, ga0, ga1, ob0, ob1, 1)) {
                *out_has_barrier = 1;
                return INT_MAX;
            }
            if (!orient && wing_min > 0 && kp_gn_hgap_has_wing(pref_v, w, ga0, ga1, ob0, ob1, wing_min)) {
                *out_has_barrier = 1;
                return INT_MAX;
            }
        }
        return 2 * gap;
    }
    kp_gn_heapsort_ints(*io_gbuf, ng);
    return ((*io_gbuf)[(ng - 1) / 2] + (*io_gbuf)[ng / 2]) / 2;
}

/* Unified skew-invariant exact-D1 facing ruby lane width (2x coords) between chains `i` and `j`. */
static int kp_gn_pair_rpad2(
    const kp_gn_chain_t *ch, const int *r_head, const int *r_next,
    const int *ch_rpad2, const int *ch_rside, int i, int j, int pair_side, int orient
) {
    if (pair_side == 0) return 0;
    int pi = 0, pj = 0;
    int ov0 = orient ? kp_max_i(ch[i].box.y0, ch[j].box.y0) : kp_max_i(ch[i].box.x0, ch[j].box.x0);
    int ov1 = orient ? kp_min_i(ch[i].box.y1, ch[j].box.y1) : kp_min_i(ch[i].box.x1, ch[j].box.x1);
    for (int r = r_head[i]; r >= 0; r = r_next[r]) {
        int r0 = orient ? ch[r].box.y0 : ch[r].box.x0;
        int r1 = orient ? ch[r].box.y1 : ch[r].box.x1;
        if (ch[r].valid == 3u && ch_rside[r] == -pair_side
            && kp_min_i(r1, ov1) > kp_max_i(r0, ov0)) {
            if (ch_rpad2[r] > pi) pi = ch_rpad2[r];
        }
    }
    for (int r = r_head[j]; r >= 0; r = r_next[r]) {
        int r0 = orient ? ch[r].box.y0 : ch[r].box.x0;
        int r1 = orient ? ch[r].box.y1 : ch[r].box.x1;
        if (ch[r].valid == 3u && ch_rside[r] == pair_side
            && kp_min_i(r1, ov1) > kp_max_i(r0, ov0)) {
            if (ch_rpad2[r] > pj) pj = ch_rpad2[r];
        }
    }
    return pi + pj;
}

/* Skew-invariant local X-bounds of V-block `bi` within Y-band `[qy0 - pad_y .. qy1 + pad_y]`. */
static void kp_gn_vblk_local_x(
    const kp_gn_cell_t *cells, const int *act_idx, int n_act, const int *act_vb,
    int bi, int qy0, int qy1, int pad_y, int fb_x0, int fb_x1, int *out_x0, int *out_x1
) {
    int lx0 = INT_MAX, lx1 = INT_MIN, lo_y = qy0 - pad_y, hi_y = qy1 + pad_y;
    for (int k = 0; k < n_act; k++) {
        if (act_vb[k] != bi) continue;
        const kp_gn_cell_t *c = &cells[act_idx[k]];
        if (c->y1 <= lo_y || c->y0 >= hi_y) continue;
        if (c->x0 < lx0) lx0 = c->x0;
        if (c->x1 > lx1) lx1 = c->x1;
    }
    if (lx0 <= lx1) { *out_x0 = lx0; *out_x1 = lx1; }
    else { *out_x0 = fb_x0; *out_x1 = fb_x1; }
}

typedef struct {
    kp_sbox_t box;
    int area;
    int n_cols;
    int max_rows;
    int med_em;
    int med_dx2;
    int med_rb_dx2;
    int med_dy2;
    uint8_t has_paper;
    uint8_t has_rb_l;
    uint8_t has_rb_r;
    uint8_t keep;
} kp_gn_blk_t;

/* Synchronous exact-D1 ruby absorption shared by V (orient==1) & H (orient==0) chains. */
static int kp_gn_absorb_ruby_lanes(
    kp_gn_chain_t *ch, int n_c, const int *cmem,
    const kp_gn_cell_t *cells, const int *act_idx,
    const uint32_t *pref_h, const uint32_t *pref_v, int w, int h, int rtl,
    int orient, int wing_min, const int *h_in_vb, const int *act_vb, const kp_gn_blk_t *vb,
    int **io_pw_gbuf, int *io_pw_gcap,
    int *rb0, int *rb1, int *rhead, int *rnext, int *ch_rpad2, int *ch_rside
) {
    size_t nc_alloc = (size_t)kp_max_i(1, n_c);
    int *pick = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *rg2  = (int *)kp_calloc_n(nc_alloc, sizeof(int));
    int *rsd  = (int *)kp_calloc_n(nc_alloc, sizeof(int));
    if (!pick || !rg2 || !rsd) { free(pick); free(rg2); free(rsd); return -1; }
    for (int i = 0; i < n_c; i++) {
        rb0[i] = orient ? ch[i].box.x0 : ch[i].box.y0;
        rb1[i] = orient ? ch[i].box.x1 : ch[i].box.y1;
        rhead[i] = -1; rnext[i] = -1; pick[i] = -1;
    }
    int oom = 0;
    for (int i = 0; i < n_c && !oom; i++) {
        if (ch[i].valid == 0u) continue;
        int best_h = -1, best_g2 = INT_MAX, best_sd = 0;
        int span_i = orient ? (ch[i].box.y1 - ch[i].box.y0) : (ch[i].box.x1 - ch[i].box.x0);
        for (int j = 0; j < n_c && !oom; j++) {
            if (j == i || (ch[j].valid != 1u && ch[j].valid != 2u)) continue;
            if (!orient && h_in_vb && h_in_vb[i] != h_in_vb[j] && (h_in_vb[i] >= 0 || h_in_vb[j] >= 0)) {
                int ok_vb = 0;
                if (h_in_vb[j] >= 0) {
                    int vbi = h_in_vb[j];
                    if (ch[i].box.y0 >= vb[vbi].box.y0 && ch[i].box.y1 <= vb[vbi].box.y1) {
                        ok_vb = 1;
                    } else {
                        for (int k = 0; k < ch[i].n_mem; k++) {
                            if (act_vb[cmem[ch[i].mem_off + k]] == vbi) { ok_vb = 1; break; }
                        }
                    }
                }
                if (!ok_vb) continue;
            }
            if (ch[i].med_h * 100 >= 65 * ch[j].med_h || ch[i].med_h * 100 < 40 * ch[j].med_h) continue;
            int ov = orient ? (kp_min_i(ch[i].box.y1, ch[j].box.y1) - kp_max_i(ch[i].box.y0, ch[j].box.y0))
                            : (kp_min_i(ch[i].box.x1, ch[j].box.x1) - kp_max_i(ch[i].box.x0, ch[j].box.x0));
            if (ov <= 0 || ov * 2 < span_i) continue;
            int bar = 0, r_sd = 0;
            int g2 = kp_gn_chains_pairwise_gap2(cells, act_idx, cmem, &ch[i], &ch[j], pref_h, pref_v,
                                                w, h, orient, wing_min, io_pw_gbuf, io_pw_gcap,
                                                &bar, NULL, &r_sd);
            if (bar < 0) { oom = 1; break; }
            int host_em = orient ? ch[j].med_em : ch[j].med_h;
            if (bar || g2 > 2 * kp_max_i(4, (45 * host_em) / 100)) continue;
            if (g2 < best_g2
                || (g2 == best_g2 && best_h >= 0
                    && kp_seg_box_less_d1(ch[j].box, ch[j].n_mem, ch[best_h].box, ch[best_h].n_mem, w, rtl))) {
                best_g2 = g2; best_h = j; best_sd = r_sd;
            }
        }
        pick[i] = best_h; rg2[i] = best_g2; rsd[i] = best_sd;
    }
    if (!oom) {
        for (int i = 0; i < n_c; i++) {
            int h_id = pick[i];
            if (h_id >= 0 && pick[h_id] < 0) {
                ch[i].valid = 3u;
                ch[i].ruby_host = h_id;
                ch_rpad2[i] = 2 * (orient ? ch[i].med_w : ch[i].med_h) + rg2[i];
                ch_rside[i] = rsd[i];
                rnext[i] = rhead[h_id];
                rhead[h_id] = i;
                int c0 = orient ? ch[i].box.x0 : ch[i].box.y0;
                int c1 = orient ? ch[i].box.x1 : ch[i].box.y1;
                if (c0 < rb0[h_id]) rb0[h_id] = c0;
                if (c1 > rb1[h_id]) rb1[h_id] = c1;
            }
        }
    }
    free(pick); free(rg2); free(rsd);
    return oom ? -1 : 0;
}

/* Gap-ordered synchronous exact-D1 batch UF shared by V-block (orient==1) & H-block (orient==0) grouping. */
static int kp_gn_batch_uf_chains(
    kp_gn_chain_t *ch, int n_c, const int *rb0, const int *rb1,
    kp_gn_pair_t *edges, int n_e, const uint8_t *brick_rej,
    int orient, int max_ch, int *out_c_to_blk, int *out_n_blk
) {
    *out_n_blk = 0;
    for (int i = 0; i < n_c; i++) {
        if (brick_rej[i]) ch[i].valid = 0u;
    }
    for (int i = 0; i < n_c; i++) {
        if (ch[i].valid == 3u && ch[i].ruby_host >= 0 && brick_rej[ch[i].ruby_host]) ch[i].valid = 0u;
    }
    size_t nc_alloc = (size_t)kp_max_i(1, n_c);
    int *par     = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *c0      = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *c1      = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *c_mbare = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *c_mrb   = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *c_mraw  = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *c_em    = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *t_par   = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *t_c0    = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *t_c1    = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *t_mbare = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *t_mrb   = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *t_mraw  = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    int *t_em    = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    uint8_t *t_rhythm = (uint8_t *)kp_malloc_n(nc_alloc, 1u);
    int *t_tch   = (int *)kp_malloc_n(nc_alloc, sizeof(int));
    uint8_t *t_ok = (uint8_t *)kp_calloc_n(nc_alloc, 1u);
    if (!par || !c0 || !c1 || !c_mbare || !c_mrb || !c_mraw || !c_em
        || !t_par || !t_c0 || !t_c1 || !t_mbare || !t_mrb || !t_mraw || !t_em
        || !t_rhythm || !t_tch || !t_ok) {
        free(par); free(c0); free(c1); free(c_mbare); free(c_mrb); free(c_mraw); free(c_em);
        free(t_par); free(t_c0); free(t_c1); free(t_mbare); free(t_mrb); free(t_mraw); free(t_em);
        free(t_rhythm); free(t_tch); free(t_ok);
        return -1;
    }
    for (int i = 0; i < n_c; i++) {
        par[i] = i; out_c_to_blk[i] = -1;
        c0[i] = rb0[i]; c1[i] = rb1[i];
        c_mbare[i] = INT_MAX; c_mrb[i] = INT_MAX; c_mraw[i] = INT_MAX;
        c_em[i] = ch[i].med_h; t_par[i] = -1; t_rhythm[i] = 1u;
    }

    kp_gn_heapsort_pairs(edges, n_e);
    for (int e0 = 0; e0 < n_e;) {
        int d = edges[e0].dist, e1 = e0 + 1;
        while (e1 < n_e && edges[e1].dist == d) e1++;
        int n_t = 0;
        for (int e = e0; e < e1; e++) {
            if (ch[edges[e].u].valid == 0u || ch[edges[e].v].valid == 0u) continue;
            int r1 = kp_gn_uf_find(par, edges[e].u);
            int r2 = kp_gn_uf_find(par, edges[e].v);
            if (r1 == r2) continue;
            if (t_par[r1] < 0) {
                t_par[r1] = r1; t_c0[r1] = c0[r1]; t_c1[r1] = c1[r1];
                t_mbare[r1] = c_mbare[r1]; t_mrb[r1] = c_mrb[r1]; t_mraw[r1] = c_mraw[r1];
                t_em[r1] = c_em[r1]; t_rhythm[r1] = 1u;
                t_tch[n_t++] = r1;
            }
            if (t_par[r2] < 0) {
                t_par[r2] = r2; t_c0[r2] = c0[r2]; t_c1[r2] = c1[r2];
                t_mbare[r2] = c_mbare[r2]; t_mrb[r2] = c_mrb[r2]; t_mraw[r2] = c_mraw[r2];
                t_em[r2] = c_em[r2]; t_rhythm[r2] = 1u;
                t_tch[n_t++] = r2;
            }
            if (d > 0) {
                int is_rb_e = (edges[e].pad > 0) ? 1 : 0;
                int raw_e = is_rb_e ? edges[e].pad : d;
                int ok1 = 1, ok2 = 1;
                if (!is_rb_e) {
                    if (c_mbare[r1] < INT_MAX) {
                        int dt1 = orient ? kp_max_i(4, c_mbare[r1] / 4)
                                         : kp_max_i(kp_max_i(6, c_mbare[r1] / 4), (c_em[r1] * 56) / 100);
                        ok1 = (d <= c_mbare[r1] + dt1);
                    } else if (c_mraw[r1] < INT_MAX) {
                        ok1 = (d <= c_mraw[r1]);
                    }
                    if (c_mbare[r2] < INT_MAX) {
                        int dt2 = orient ? kp_max_i(4, c_mbare[r2] / 4)
                                         : kp_max_i(kp_max_i(6, c_mbare[r2] / 4), (c_em[r2] * 56) / 100);
                        ok2 = (d <= c_mbare[r2] + dt2);
                    } else if (c_mraw[r2] < INT_MAX) {
                        ok2 = (d <= c_mraw[r2]);
                    }
                } else {
                    if (c_mrb[r1] < INT_MAX) ok1 = (d <= c_mrb[r1] + kp_max_i(4, c_mrb[r1] / 4));
                    else if (c_mbare[r1] < INT_MAX) ok1 = (d <= c_mbare[r1] + kp_max_i(4, c_mbare[r1] / 4));
                    if (c_mrb[r2] < INT_MAX) ok2 = (d <= c_mrb[r2] + kp_max_i(4, c_mrb[r2] / 4));
                    else if (c_mbare[r2] < INT_MAX) ok2 = (d <= c_mbare[r2] + kp_max_i(4, c_mbare[r2] / 4));
                }
                if (!ok1 || !ok2) { t_rhythm[r1] = 0u; t_rhythm[r2] = 0u; }
                if (!is_rb_e) {
                    if (d < t_mbare[r1]) t_mbare[r1] = d;
                    if (d < t_mbare[r2]) t_mbare[r2] = d;
                } else {
                    if (d < t_mrb[r1]) t_mrb[r1] = d;
                    if (d < t_mrb[r2]) t_mrb[r2] = d;
                }
                if (raw_e < t_mraw[r1]) t_mraw[r1] = raw_e;
                if (raw_e < t_mraw[r2]) t_mraw[r2] = raw_e;
            }
            kp_gn_uf_union(t_par, r1, r2);
        }
        for (int k = 0; k < n_t; k++) {
            int u = t_tch[k], tr = kp_gn_uf_find(t_par, u);
            if (tr != u) {
                if (t_c0[u] < t_c0[tr]) t_c0[tr] = t_c0[u];
                if (t_c1[u] > t_c1[tr]) t_c1[tr] = t_c1[u];
                if (t_mbare[u] < t_mbare[tr]) t_mbare[tr] = t_mbare[u];
                if (t_mrb[u] < t_mrb[tr]) t_mrb[tr] = t_mrb[u];
                if (t_mraw[u] < t_mraw[tr]) t_mraw[tr] = t_mraw[u];
                if (t_em[u] > t_em[tr]) t_em[tr] = t_em[u];
                if (!t_rhythm[u]) t_rhythm[tr] = 0u;
            }
        }
        for (int k = 0; k < n_t; k++) {
            int u = t_tch[k];
            if (kp_gn_uf_find(t_par, u) != u) continue;
            int span_lim = t_rhythm[u] ? (8 * max_ch) : (5 * max_ch);
            t_ok[u] = (t_c1[u] - t_c0[u] <= span_lim) ? 1u : 0u;
        }
        for (int k = 0; k < n_t; k++) {
            int u = t_tch[k], tr = kp_gn_uf_find(t_par, u);
            if (t_ok[tr] && u != tr) kp_gn_uf_union(par, tr, u);
        }
        for (int k = 0; k < n_t; k++) {
            int u = t_tch[k], tr = kp_gn_uf_find(t_par, u);
            if (t_ok[tr]) {
                int nr = kp_gn_uf_find(par, u);
                c0[nr] = t_c0[tr]; c1[nr] = t_c1[tr]; c_em[nr] = t_em[tr];
                c_mbare[nr] = t_mbare[tr]; c_mrb[nr] = t_mrb[tr]; c_mraw[nr] = t_mraw[tr];
            }
        }
        for (int k = 0; k < n_t; k++) {
            t_par[t_tch[k]] = -1; t_ok[t_tch[k]] = 0u; t_rhythm[t_tch[k]] = 1u;
        }
        e0 = e1;
    }

    for (int i = 0; i < n_c; i++) {
        if (ch[i].valid == 3u && ch[i].ruby_host >= 0) kp_gn_uf_union(par, i, ch[i].ruby_host);
    }
    int n_blk = 0;
    for (int i = 0; i < n_c; i++) {
        if (ch[i].valid != 1u) continue;
        int r = kp_gn_uf_find(par, i);
        if (out_c_to_blk[r] < 0) out_c_to_blk[r] = n_blk++;
    }
    for (int i = 0; i < n_c; i++) {
        if (ch[i].valid != 0u) {
            int r = kp_gn_uf_find(par, i);
            if (out_c_to_blk[r] >= 0) out_c_to_blk[i] = out_c_to_blk[r];
        }
    }
    free(par); free(c0); free(c1); free(c_mbare); free(c_mrb); free(c_mraw); free(c_em);
    free(t_par); free(t_c0); free(t_c1); free(t_mbare); free(t_mrb); free(t_mraw); free(t_em);
    free(t_rhythm); free(t_tch); free(t_ok);
    *out_n_blk = n_blk;
    return 0;
}

/* Shared candidate-block scorer for top-flush 2-char (Step 4b1) & 1-char (Step 4b2) V-stubs. */
static int kp_gn_vstub_try_block(
    const kp_gn_cell_t *cells, const int *act_idx, int n_act, const int *act_vb,
    const kp_gn_blk_t *vb, const kp_sbox_t *vb_snap, int bi,
    kp_sbox_t sbox, int s_ch, int max_ch, int is_single_cell, int h_len_i,
    const uint32_t *pref_h, const uint32_t *pref_v, int w, int h,
    int *out_gx, int *out_lim
) {
    if (!vb[bi].keep) return 0;
    if (is_single_cell && vb[bi].n_cols < 2) return 0;
    int em = vb[bi].med_em;
    if (is_single_cell) {
        int cw = sbox.x1 - sbox.x0;
        if (s_ch * 100 < 65 * em || s_ch * 100 > 140 * em || cw * 10 > 14 * em) return 0;
    } else {
        if (s_ch * 100 < 75 * em || s_ch * 100 > 135 * em) return 0;
        if (sbox.y1 > vb_snap[bi].y1 + em) return 0;
    }
    if (kp_abs_i(sbox.y0 - vb_snap[bi].y0) > kp_max_i(4, em / 2)) return 0;
    int lx0 = 0, lx1 = 0;
    kp_gn_vblk_local_x(cells, act_idx, n_act, act_vb, bi, sbox.y0, sbox.y1,
                       kp_max_i(4, em), vb_snap[bi].x0, vb_snap[bi].x1, &lx0, &lx1);
    if (sbox.x1 > lx0 && sbox.x0 < lx1) return 0;
    int gx = kp_max_i(0, kp_max_i(lx0 - sbox.x1, sbox.x0 - lx1));
    int max_sg = is_single_cell ? kp_min_i(max_ch, (15 * em) / 10) : kp_max_i(8, (15 * em) / 10);
    if (gx < 2 || gx > max_sg) return 0;
    int side_has_rb = (sbox.x1 <= lx0) ? (int)vb[bi].has_rb_l : (int)vb[bi].has_rb_r;
    int uniform_st = 0;
    if (side_has_rb) {
        uniform_st = (vb[bi].med_rb_dx2 < INT_MAX
                      && 2 * (int64_t)gx <= (int64_t)vb[bi].med_rb_dx2 + kp_max_i(4, vb[bi].med_rb_dx2 / 4)) ? 1 : 0;
    } else if (vb[bi].med_rb_dx2 < vb[bi].med_dx2) {
        uniform_st = (vb[bi].med_dx2 < INT_MAX && 2 * (int64_t)gx <= (int64_t)vb[bi].med_dx2 + 2) ? 1 : 0;
    } else {
        uniform_st = (vb[bi].med_dx2 < INT_MAX
                      && 2 * (int64_t)gx <= (int64_t)vb[bi].med_dx2 + kp_max_i(4, vb[bi].med_dx2 / 4)) ? 1 : 0;
    }
    int s_lim = uniform_st ? (8 * max_ch) : (5 * max_ch);
    int n_bw = kp_max_i(vb_snap[bi].x1, sbox.x1) - kp_min_i(vb_snap[bi].x0, sbox.x0);
    if (n_bw > s_lim) return 0;
    int ga0 = (sbox.x1 <= lx0) ? sbox.x1 : lx1;
    int ga1 = (sbox.x1 <= lx0) ? lx0 : sbox.x0;
    if (ga1 > ga0 && kp_gn_gap_has_barrier_pref(pref_h, pref_v, w, h, 0, ga0, ga1,
                                                sbox.y0, sbox.y1, 1)) return 0;
    if (is_single_cell && h_len_i >= vb[bi].n_cols + 2) return 0;
    *out_gx = gx;
    *out_lim = s_lim;
    return 1;
}

/* Step 4e: Emit winning H/V blocks, attach nearby exterior satellites, and sort in exact-D1 order. */
static int kp_gn_emit_blocks(
    const uint8_t *g_eff, const uint8_t *crisp, const uint8_t *in_panel, int is_dark,
    int w, int h, int rtl, int min_ch, int max_ch, int solid_min_dim,
    const int *cbox, int nc, const uint8_t *cc_blocked,
    const uint32_t *pref_h, const uint32_t *pref_v,
    const kp_gn_cc_t *cands, const int *cand_next,
    const kp_gn_cell_t *cells, const int *act_idx, int n_act,
    const kp_gn_blk_t *hb, int n_hb, const int *act_hb,
    const kp_gn_blk_t *vb, int n_vb, const int *act_vb,
    int *out_n_blks, kp_sbox_t **out_box, uint8_t **out_kind, int **out_cc_blk
) {
    int n_raw_out = 0;
    for (int bi = 0; bi < n_hb; bi++) if (hb[bi].keep) n_raw_out++;
    for (int bi = 0; bi < n_vb; bi++) if (vb[bi].keep) n_raw_out++;
    if (n_raw_out <= 0) return 0;

    int *hb_to_out = (int *)kp_malloc_n((size_t)kp_max_i(1, n_hb), sizeof(int));
    int *vb_to_out = (int *)kp_malloc_n((size_t)kp_max_i(1, n_vb), sizeof(int));
    kp_sbox_t *raw_cbox = (kp_sbox_t *)kp_malloc_n((size_t)n_raw_out, sizeof(kp_sbox_t));
    kp_sbox_t *raw_box  = (kp_sbox_t *)kp_malloc_n((size_t)n_raw_out, sizeof(kp_sbox_t));
    int *raw_area = (int *)kp_calloc_n((size_t)n_raw_out, sizeof(int));
    int *raw_em   = (int *)kp_calloc_n((size_t)n_raw_out, sizeof(int));
    uint8_t *raw_kind = (uint8_t *)kp_calloc_n((size_t)n_raw_out, 1u);
    int *blk_ord  = (int *)kp_malloc_n((size_t)n_raw_out, sizeof(int));
    int *inv_ord  = (int *)kp_malloc_n((size_t)n_raw_out, sizeof(int));
    kp_sbox_t *out_b = (kp_sbox_t *)kp_malloc_n((size_t)n_raw_out, sizeof(kp_sbox_t));
    uint8_t *out_k = (uint8_t *)kp_calloc_n((size_t)n_raw_out, 1u);
    int *cc_blk = (int *)kp_malloc_n((size_t)nc, sizeof(int));
    int *blk_cc_head = (int *)kp_malloc_n((size_t)n_raw_out, sizeof(int));
    int *blk_cc_next = (int *)kp_malloc_n((size_t)kp_max_i(1, nc), sizeof(int));
    if (!hb_to_out || !vb_to_out || !raw_cbox || !raw_box || !raw_area || !raw_em
        || !raw_kind || !blk_ord || !inv_ord || !out_b || !out_k || !cc_blk
        || !blk_cc_head || !blk_cc_next) {
        free(hb_to_out); free(vb_to_out); free(raw_cbox); free(raw_box); free(raw_area);
        free(raw_em); free(raw_kind); free(blk_ord); free(inv_ord);
        free(out_b); free(out_k); free(cc_blk); free(blk_cc_head); free(blk_cc_next);
        return -1;
    }

    int oi = 0;
    for (int bi = 0; bi < n_hb; bi++) {
        if (hb[bi].keep) {
            hb_to_out[bi] = oi; raw_kind[oi] = 4u; raw_em[oi] = hb[bi].med_em;
            raw_cbox[oi] = kp_sbox_mk(w, h, -1, -1); raw_box[oi] = kp_sbox_mk(w, h, -1, -1);
            blk_cc_head[oi] = -1;
            oi++;
        } else hb_to_out[bi] = -1;
    }
    for (int bi = 0; bi < n_vb; bi++) {
        if (vb[bi].keep) {
            vb_to_out[bi] = oi; raw_kind[oi] = 5u; raw_em[oi] = vb[bi].med_em;
            raw_cbox[oi] = kp_sbox_mk(w, h, -1, -1); raw_box[oi] = kp_sbox_mk(w, h, -1, -1);
            blk_cc_head[oi] = -1;
            oi++;
        } else vb_to_out[bi] = -1;
    }
    for (int ci = 0; ci < nc; ci++) { cc_blk[ci] = -1; blk_cc_next[ci] = -1; }

    for (int i = 0; i < n_act; i++) {
        int out_bi = -1;
        if (act_hb[i] >= 0 && hb_to_out[act_hb[i]] >= 0) out_bi = hb_to_out[act_hb[i]];
        else if (act_vb[i] >= 0 && vb_to_out[act_vb[i]] >= 0) out_bi = vb_to_out[act_vb[i]];
        if (out_bi < 0) continue;
        for (int k = cells[act_idx[i]].cc_head; k >= 0; k = cand_next[k]) {
            int ci = (int)(cands[k].cid - 1);
            cc_blk[ci] = out_bi;
        }
    }
    for (int ci = 0; ci < nc; ci++) {
        int bi = cc_blk[ci];
        if (bi < 0) continue;
        if (cbox[ci * 5 + 0] < raw_cbox[bi].x0) raw_cbox[bi].x0 = cbox[ci * 5 + 0];
        if (cbox[ci * 5 + 1] < raw_cbox[bi].y0) raw_cbox[bi].y0 = cbox[ci * 5 + 1];
        if (cbox[ci * 5 + 2] > raw_cbox[bi].x1) raw_cbox[bi].x1 = cbox[ci * 5 + 2];
        if (cbox[ci * 5 + 3] > raw_cbox[bi].y1) raw_cbox[bi].y1 = cbox[ci * 5 + 3];
        raw_area[bi] += cbox[ci * 5 + 4];
        blk_cc_next[ci] = blk_cc_head[bi];
        blk_cc_head[bi] = ci;
    }
    for (int bi = 0; bi < n_raw_out; bi++) raw_box[bi] = raw_cbox[bi];

    for (int ci = 0; ci < nc; ci++) {
        if (cc_blk[ci] >= 0 || (cc_blocked && cc_blocked[ci])) continue;
        int cx0 = cbox[ci * 5 + 0], cy0 = cbox[ci * 5 + 1];
        int cx1 = cbox[ci * 5 + 2], cy1 = cbox[ci * 5 + 3];
        int cw = cx1 - cx0, ch_i = cy1 - cy0, ca = cbox[ci * 5 + 4];
        if (ca < 1 || cw > max_ch || ch_i > max_ch || kp_gn_is_solid_block(cw, ch_i, ca, solid_min_dim)) continue;
        int best_bi = -1;
        int64_t best_d2 = 0;
        kp_sbox_t best_bb = kp_sbox_mk(0, 0, 0, 0);
        for (int bi = 0; bi < n_raw_out; bi++) {
            if (raw_area[bi] <= 0) continue;
            kp_sbox_t cbb = raw_cbox[bi];
            int em = kp_max_i(min_ch, raw_em[bi]);
            if (cw * 10 > 12 * em || ch_i * 10 > 12 * em) continue;
            int is_v = (raw_kind[bi] == 5u) ? 1 : 0;
            int max_gx = is_v ? kp_max_i(3, (28 * em) / 100) : kp_max_i(6, em);
            int max_gy = is_v ? kp_max_i(6, em) : kp_max_i(3, (28 * em) / 100);
            int gx_c = kp_max_i(0, kp_max_i(cbb.x0 - cx1, cx0 - cbb.x1));
            int gy_c = kp_max_i(0, kp_max_i(cbb.y0 - cy1, cy0 - cbb.y1));
            if (gx_c > max_gx || gy_c > max_gy) continue;
            kp_sbox_t bb = cbb;
            int pad_loc = kp_max_i(4, em);
            int lx0 = INT_MAX, ly0 = INT_MAX, lx1 = INT_MIN, ly1 = INT_MIN;
            for (int bc = blk_cc_head[bi]; bc >= 0; bc = blk_cc_next[bc]) {
                int bx0 = cbox[bc * 5 + 0], by0 = cbox[bc * 5 + 1];
                int bx1 = cbox[bc * 5 + 2], by1 = cbox[bc * 5 + 3];
                int hit = is_v ? (by1 > cy0 - pad_loc && by0 < cy1 + pad_loc)
                               : (bx1 > cx0 - pad_loc && bx0 < cx1 + pad_loc);
                if (!hit) continue;
                if (bx0 < lx0) lx0 = bx0;
                if (by0 < ly0) ly0 = by0;
                if (bx1 > lx1) lx1 = bx1;
                if (by1 > ly1) ly1 = by1;
            }
            if (lx0 <= lx1 && ly0 <= ly1) bb = kp_sbox_mk(lx0, ly0, lx1, ly1);
            int gx = kp_max_i(0, kp_max_i(bb.x0 - cx1, cx0 - bb.x1));
            int gy = kp_max_i(0, kp_max_i(bb.y0 - cy1, cy0 - bb.y1));
            if (gx > max_gx || gy > max_gy) continue;
            if (is_v) {
                int nbx0 = kp_min_i(raw_box[bi].x0, cx0), nbx1 = kp_max_i(raw_box[bi].x1, cx1);
                if (nbx1 - nbx0 > 8 * max_ch) continue;
                if (gx > 0 && (cw * 100 >= 70 * em || ch_i * 100 >= 70 * em)) continue;
            } else {
                int nby0 = kp_min_i(raw_box[bi].y0, cy0), nby1 = kp_max_i(raw_box[bi].y1, cy1);
                if (nby1 - nby0 > 8 * max_ch) continue;
                if (gy > 0 && (cw * 100 >= 70 * em || ch_i * 100 >= 70 * em)) continue;
            }
            int gx0 = kp_min_i(cx1, bb.x1), gx1 = kp_max_i(cx0, bb.x0);
            int gy0 = kp_min_i(cy1, bb.y1), gy1 = kp_max_i(cy0, bb.y0);
            if (gx1 > gx0) {
                int oy0 = kp_max_i(cy0, bb.y0), oy1 = kp_min_i(cy1, bb.y1);
                if (oy1 <= oy0) { oy0 = cy0; oy1 = cy1; }
                if (kp_gn_gap_has_barrier_pref(pref_h, pref_v, w, h, 0, gx0, gx1, oy0, oy1, 1)) continue;
            }
            if (gy1 > gy0) {
                int ox0 = kp_max_i(cx0, bb.x0), ox1 = kp_min_i(cx1, bb.x1);
                if (ox1 <= ox0) { ox0 = cx0; ox1 = cx1; }
                if (kp_gn_gap_has_barrier_pref(pref_v, pref_h, w, h, 1, gy0, gy1, ox0, ox1, 1)) continue;
            }
            int64_t d2 = kp_gn_cc_box_dist2(cbox, ci, bb);
            if (best_bi < 0 || d2 < best_d2
                || (d2 == best_d2
                    && kp_seg_box_less_d1(cbb, raw_area[bi], raw_cbox[best_bi], raw_area[best_bi], w, rtl))) {
                best_bi = bi; best_d2 = d2; best_bb = bb;
            }
        }
        if (best_bi >= 0) {
            int h_tot = 0, h_bg = 0, h_pan = 0, h_sub = 0;
            kp_gn_cc_halo_stats(g_eff, crisp, in_panel, is_dark, w, h, cx0, cy0, cx1, cy1,
                                &h_tot, &h_bg, &h_pan, &h_sub);
            if (h_tot == 0 || h_sub == 0 || h_bg * 100 < 25 * h_tot) continue;
            int gx_s = kp_max_i(0, kp_max_i(best_bb.x0 - cx1, cx0 - best_bb.x1));
            int gy_s = kp_max_i(0, kp_max_i(best_bb.y0 - cy1, cy0 - best_bb.y1));
            if (h_pan * 100 > 70 * h_sub
                && (h_bg * 100 < 35 * h_tot || gx_s > kp_max_i(3, raw_em[best_bi] / 2)
                    || gy_s > kp_max_i(3, raw_em[best_bi] / 2))) {
                continue;
            }
            cc_blk[ci] = best_bi;
        }
    }
    free(blk_cc_head); free(blk_cc_next);

    for (int bi = 0; bi < n_raw_out; bi++) {
        raw_box[bi] = kp_sbox_mk(w, h, -1, -1); raw_area[bi] = 0;
    }
    for (int ci = 0; ci < nc; ci++) {
        int bi = cc_blk[ci];
        if (bi < 0) continue;
        if (cbox[ci * 5 + 0] < raw_box[bi].x0) raw_box[bi].x0 = cbox[ci * 5 + 0];
        if (cbox[ci * 5 + 1] < raw_box[bi].y0) raw_box[bi].y0 = cbox[ci * 5 + 1];
        if (cbox[ci * 5 + 2] > raw_box[bi].x1) raw_box[bi].x1 = cbox[ci * 5 + 2];
        if (cbox[ci * 5 + 3] > raw_box[bi].y1) raw_box[bi].y1 = cbox[ci * 5 + 3];
        raw_area[bi] += cbox[ci * 5 + 4];
    }
    int n_out = 0;
    for (int bi = 0; bi < n_raw_out; bi++) {
        inv_ord[bi] = -1;
        if (raw_area[bi] > 0) blk_ord[n_out++] = bi;
    }
    kp_gn_heapsort_blks_d1(blk_ord, n_out, raw_box, raw_area, w, rtl);
    for (int k = 0; k < n_out; k++) {
        int rbi = blk_ord[k];
        inv_ord[rbi] = k;
        out_b[k] = raw_box[rbi];
        out_k[k] = raw_kind[rbi];
    }
    for (int ci = 0; ci < nc; ci++) {
        if (cc_blk[ci] >= 0) cc_blk[ci] = inv_ord[cc_blk[ci]];
    }
    free(hb_to_out); free(vb_to_out); free(raw_cbox); free(raw_box);
    free(raw_area); free(raw_em); free(raw_kind); free(blk_ord); free(inv_ord);
    *out_n_blks = n_out; *out_box = out_b; *out_kind = out_k; *out_cc_blk = cc_blk;
    return 0;
}

/* Steps 4b1 & 4b2: Synchronously attach top-flush 2-char and 1-char trailing V-stubs (exact-D1). */
static int kp_gn_attach_vstubs(
    const kp_gn_cell_t *cells, const int *act_idx, int n_act, const kp_gn_graph_t *gr,
    const kp_gn_chain_t *vc, int n_vc, const int *vmem, int *v_to_vb,
    kp_gn_blk_t *vb, int n_vb, int *act_vb,
    const uint32_t *pref_h, const uint32_t *pref_v, int w, int h, int rtl, int max_ch
) {
    size_t nvb_alloc = (size_t)kp_max_i(1, n_vb);
    size_t nvc_alloc = (size_t)kp_max_i(1, n_vc);
    kp_sbox_t *vb_snap = (kp_sbox_t *)kp_malloc_n(nvb_alloc, sizeof(kp_sbox_t));
    int *vb_cand_x0 = (int *)kp_malloc_n(nvb_alloc, sizeof(int));
    int *vb_cand_x1 = (int *)kp_malloc_n(nvb_alloc, sizeof(int));
    int *vb_lim     = (int *)kp_malloc_n(nvb_alloc, sizeof(int));
    int *vc_pick    = (int *)kp_malloc_n(nvc_alloc, sizeof(int));
    int *act_pick   = (int *)kp_malloc_n((size_t)kp_max_i(1, n_act), sizeof(int));
    if (!vb_snap || !vb_cand_x0 || !vb_cand_x1 || !vb_lim || !vc_pick || !act_pick) {
        free(vb_snap); free(vb_cand_x0); free(vb_cand_x1); free(vb_lim); free(vc_pick); free(act_pick);
        return -1;
    }
    for (int pass2 = 0; pass2 < 2; pass2++) {
        int any_st2 = 0;
        for (int bi = 0; bi < n_vb; bi++) {
            vb_snap[bi] = vb[bi].box;
            vb_cand_x0[bi] = vb[bi].box.x0;
            vb_cand_x1[bi] = vb[bi].box.x1;
            vb_lim[bi] = 8 * max_ch;
        }
        for (int i = 0; i < n_vc; i++) {
            vc_pick[i] = -1;
            if (vc[i].valid != 2u || v_to_vb[i] >= 0) continue;
            int best_bi = -1, best_gx = INT_MAX, best_lim = 5 * max_ch;
            for (int bi = 0; bi < n_vb; bi++) {
                int gx = 0, s_lim = 0;
                if (!kp_gn_vstub_try_block(cells, act_idx, n_act, act_vb, vb, vb_snap, bi,
                                           vc[i].box, vc[i].med_h, max_ch, 0, 0,
                                           pref_h, pref_v, w, h, &gx, &s_lim)) continue;
                if (gx < best_gx
                    || (gx == best_gx && best_bi >= 0
                        && kp_seg_box_less_d1(vb_snap[bi], vb[bi].area, vb_snap[best_bi], vb[best_bi].area, w, rtl))) {
                    best_gx = gx; best_bi = bi; best_lim = s_lim;
                }
            }
            if (best_bi >= 0) {
                vc_pick[i] = best_bi;
                if (vc[i].box.x0 < vb_cand_x0[best_bi]) vb_cand_x0[best_bi] = vc[i].box.x0;
                if (vc[i].box.x1 > vb_cand_x1[best_bi]) vb_cand_x1[best_bi] = vc[i].box.x1;
                if (best_lim < vb_lim[best_bi]) vb_lim[best_bi] = best_lim;
            }
        }
        for (int i = 0; i < n_vc; i++) {
            int bi = vc_pick[i];
            if (bi < 0 || vb_cand_x1[bi] - vb_cand_x0[bi] > vb_lim[bi]) continue;
            v_to_vb[i] = bi;
            if (vc[i].box.x0 < vb[bi].box.x0) { vb[bi].box.x0 = vc[i].box.x0; vb[bi].has_rb_l = 0u; }
            if (vc[i].box.y0 < vb[bi].box.y0) vb[bi].box.y0 = vc[i].box.y0;
            if (vc[i].box.x1 > vb[bi].box.x1) { vb[bi].box.x1 = vc[i].box.x1; vb[bi].has_rb_r = 0u; }
            if (vc[i].box.y1 > vb[bi].box.y1) vb[bi].box.y1 = vc[i].box.y1;
            vb[bi].n_cols++;
            for (int k = 0; k < vc[i].n_mem; k++) {
                int ai = vmem[vc[i].mem_off + k];
                act_vb[ai] = bi;
                vb[bi].area += cells[act_idx[ai]].area;
            }
            any_st2 = 1;
        }
        if (!any_st2) break;
    }

    for (int bi = 0; bi < n_vb; bi++) {
        vb_snap[bi] = vb[bi].box;
        vb_cand_x0[bi] = vb[bi].box.x0;
        vb_cand_x1[bi] = vb[bi].box.x1;
        vb_lim[bi] = 8 * max_ch;
    }
    for (int i = 0; i < n_act; i++) {
        act_pick[i] = -1;
        if (act_vb[i] >= 0) continue;
        const kp_gn_cell_t *c = &cells[act_idx[i]];
        kp_sbox_t sbox = kp_sbox_mk(c->x0, c->y0, c->x1, c->y1);
        int best_bi = -1, best_gx = INT_MAX, best_lim = 5 * max_ch;
        for (int bi = 0; bi < n_vb; bi++) {
            int gx = 0, s_lim = 0;
            if (!kp_gn_vstub_try_block(cells, act_idx, n_act, act_vb, vb, vb_snap, bi,
                                       sbox, c->y1 - c->y0, max_ch, 1, gr->h_len[i],
                                       pref_h, pref_v, w, h, &gx, &s_lim)) continue;
            if (gx < best_gx
                || (gx == best_gx && best_bi >= 0
                    && kp_seg_box_less_d1(vb_snap[bi], vb[bi].area, vb_snap[best_bi], vb[best_bi].area, w, rtl))) {
                best_gx = gx; best_bi = bi; best_lim = s_lim;
            }
        }
        if (best_bi >= 0) {
            act_pick[i] = best_bi;
            if (c->x0 < vb_cand_x0[best_bi]) vb_cand_x0[best_bi] = c->x0;
            if (c->x1 > vb_cand_x1[best_bi]) vb_cand_x1[best_bi] = c->x1;
            if (best_lim < vb_lim[best_bi]) vb_lim[best_bi] = best_lim;
        }
    }
    for (int i = 0; i < n_act; i++) {
        int bi = act_pick[i];
        if (bi < 0 || vb_cand_x1[bi] - vb_cand_x0[bi] > vb_lim[bi]) continue;
        const kp_gn_cell_t *c = &cells[act_idx[i]];
        act_vb[i] = bi;
        if (c->x0 < vb[bi].box.x0) vb[bi].box.x0 = c->x0;
        if (c->y0 < vb[bi].box.y0) vb[bi].box.y0 = c->y0;
        if (c->x1 > vb[bi].box.x1) vb[bi].box.x1 = c->x1;
        if (c->y1 > vb[bi].box.y1) vb[bi].box.y1 = c->y1;
        vb[bi].n_cols++;
        vb[bi].area += c->area;
    }
    free(vb_snap); free(vb_cand_x0); free(vb_cand_x1); free(vb_lim); free(vc_pick); free(act_pick);
    return 0;
}

/* Steps 4a..4b2: Absorb V-ruby lanes, build & evaluate V-blocks, and attach trailing V-stubs. */
static int kp_gn_build_vblocks(
    const uint8_t *in_panel, int w, int h, int rtl, int max_ch,
    const uint32_t *pref_h, const uint32_t *pref_v,
    const kp_gn_cell_t *cells, const int *act_idx, int n_act,
    const kp_gn_graph_t *gr, const kp_gn_chain_t *hc,
    kp_gn_chain_t *vc, const int *vmem,
    kp_gn_blk_t **out_vb, int *out_n_vb, int **out_act_vb
) {
    *out_vb = NULL; *out_n_vb = 0; *out_act_vb = NULL;
    int n_vc = gr->n_vc;
    size_t nvc_alloc = (size_t)kp_max_i(1, n_vc);
    int *pw_gbuf = NULL, pw_gcap = 0;

    int *v_rb0    = (int *)kp_malloc_n(nvc_alloc, sizeof(int));
    int *v_rb1    = (int *)kp_malloc_n(nvc_alloc, sizeof(int));
    int *v_rhead  = (int *)kp_malloc_n(nvc_alloc, sizeof(int));
    int *v_rnext  = (int *)kp_malloc_n(nvc_alloc, sizeof(int));
    int *vc_rpad2 = (int *)kp_calloc_n(nvc_alloc, sizeof(int));
    int *vc_rside = (int *)kp_calloc_n(nvc_alloc, sizeof(int));
    int *v_to_vb  = (int *)kp_malloc_n(nvc_alloc, sizeof(int));
    int *act_vb   = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    uint8_t *v_brick_rej = (uint8_t *)kp_calloc_n(nvc_alloc, 1u);
    int ve_cap = kp_max_i(64, n_vc * 2), n_ve = 0;
    kp_gn_pair_t *vedges = (kp_gn_pair_t *)kp_malloc_n((size_t)ve_cap, sizeof(kp_gn_pair_t));
    if (!v_rb0 || !v_rb1 || !v_rhead || !v_rnext || !vc_rpad2 || !vc_rside
        || !v_to_vb || !act_vb || !v_brick_rej || !vedges) {
        free(v_rb0); free(v_rb1); free(v_rhead); free(v_rnext); free(vc_rpad2); free(vc_rside);
        free(v_to_vb); free(act_vb); free(v_brick_rej); free(vedges);
        return -1;
    }
    for (int i = 0; i < n_act; i++) act_vb[i] = -1;

    int oom = kp_gn_absorb_ruby_lanes(vc, n_vc, vmem, cells, act_idx, pref_h, pref_v, w, h, rtl,
                                      1, 0, NULL, NULL, NULL, &pw_gbuf, &pw_gcap,
                                      v_rb0, v_rb1, v_rhead, v_rnext, vc_rpad2, vc_rside);
    for (int i = 0; i < n_vc && !oom; i++) {
        if (vc[i].valid != 1u && vc[i].valid != 2u) continue;
        for (int j = i + 1; j < n_vc && !oom; j++) {
            if (vc[j].valid != 1u && vc[j].valid != 2u) continue;
            if (vc[i].valid == 2u && vc[j].valid == 2u) continue;
            int max_em = kp_max_i(vc[i].med_em, vc[j].med_em);
            int max_h = kp_max_i(vc[i].med_h, vc[j].med_h);
            int min_h = kp_min_i(vc[i].med_h, vc[j].med_h);
            if (min_h * 100 < 75 * max_h) continue;
            int rb_gap = kp_max_i(0, kp_max_i(v_rb0[j] - v_rb1[i], v_rb0[i] - v_rb1[j]));
            if (rb_gap > kp_max_i(12, (16 * max_em) / 10)) continue;
            int ov_y = kp_min_i(vc[i].box.y1, vc[j].box.y1) - kp_max_i(vc[i].box.y0, vc[j].box.y0);
            int min_ly = kp_min_i(vc[i].box.y1 - vc[i].box.y0, vc[j].box.y1 - vc[j].box.y0);
            if (ov_y <= 0) continue;
            int flush_tol = kp_max_i(4, max_em / 3);
            int top_flush = (kp_abs_i(vc[i].box.y0 - vc[j].box.y0) <= flush_tol) ? 1 : 0;
            int bot_flush = (kp_abs_i(vc[i].box.y1 - vc[j].box.y1) <= flush_tol) ? 1 : 0;
            int min_w = kp_min_i(vc[i].med_w, vc[j].med_w), max_w = kp_max_i(vc[i].med_w, vc[j].med_w);
            int narrow_pair = (min_w * 100 < 65 * max_w) ? 1 : 0;
            int stub_pair = (vc[i].valid == 2u || vc[j].valid == 2u) ? 1 : 0;
            if (narrow_pair || stub_pair) {
                int sm = narrow_pair ? ((vc[i].med_w < vc[j].med_w) ? i : j)
                                     : ((vc[i].valid == 2u) ? i : j);
                int bg = (sm == i) ? j : i;
                if (!top_flush || vc[sm].box.y1 > vc[bg].box.y1 + max_em) continue;
                if (ov_y * 100 < 20 * min_ly) continue;
            } else {
                if (ov_y * 100 < 35 * min_ly && !((top_flush || bot_flush) && ov_y * 100 >= 15 * min_ly)) continue;
            }
            int bar = 0, brej = 0, pair_side = 0;
            int cg2 = kp_gn_chains_pairwise_gap2(cells, act_idx, vmem, &vc[i], &vc[j], pref_h, pref_v,
                                                 w, h, 1, 0, &pw_gbuf, &pw_gcap, &bar, &brej, &pair_side);
            if (bar < 0) { oom = -1; break; }
            if (brej) { v_brick_rej[i] = 1u; v_brick_rej[j] = 1u; }
            int rpad2 = kp_gn_pair_rpad2(vc, v_rhead, v_rnext, vc_rpad2, vc_rside, i, j, pair_side, 1);
            if (bar || cg2 < 2 || cg2 > 2 * kp_max_i(8, (15 * max_em) / 10) + rpad2) continue;
            if (n_ve >= ve_cap) {
                if (ve_cap > INT_MAX / 2) { oom = -1; break; }
                int ncap = ve_cap * 2;
                size_t nb = 0u;
                if (!kp_mul_size((size_t)ncap, sizeof(kp_gn_pair_t), &nb)) { oom = -1; break; }
                kp_gn_pair_t *ne = (kp_gn_pair_t *)realloc(vedges, nb);
                if (!ne) { oom = -1; break; }
                vedges = ne; ve_cap = ncap;
            }
            vedges[n_ve].u = i; vedges[n_ve].v = j;
            vedges[n_ve].dist = kp_max_i(2, cg2 - rpad2);
            vedges[n_ve].pad = (rpad2 > 0) ? cg2 : 0;
            n_ve++;
        }
    }
    int n_vb = 0;
    if (!oom) {
        oom = kp_gn_batch_uf_chains(vc, n_vc, v_rb0, v_rb1, vedges, n_ve, v_brick_rej,
                                    1, max_ch, v_to_vb, &n_vb);
    }
    free(v_rb0); free(v_rb1); free(v_brick_rej); free(vedges);
    if (oom) {
        free(pw_gbuf); free(v_rhead); free(v_rnext); free(vc_rpad2); free(vc_rside);
        free(v_to_vb); free(act_vb);
        return -1;
    }

    kp_gn_blk_t *vb = (kp_gn_blk_t *)kp_calloc_n((size_t)kp_max_i(1, n_vb), sizeof(kp_gn_blk_t));
    int gbuf_cap = kp_max_i(64, n_act + n_vc);
    int *gap_buf    = (int *)kp_malloc_n((size_t)gbuf_cap, sizeof(int));
    int *rb_gap_buf = (int *)kp_malloc_n((size_t)gbuf_cap, sizeof(int));
    int *col_ids    = (int *)kp_malloc_n(nvc_alloc, sizeof(int));
    int *col_par    = (int *)kp_malloc_n(nvc_alloc, sizeof(int));
    if (!vb || !gap_buf || !rb_gap_buf || !col_ids || !col_par) {
        free(vb); free(gap_buf); free(rb_gap_buf); free(col_ids); free(col_par);
        free(pw_gbuf); free(v_rhead); free(v_rnext); free(vc_rpad2); free(vc_rside);
        free(v_to_vb); free(act_vb);
        return -1;
    }
    for (int bi = 0; bi < n_vb; bi++) {
        vb[bi].box = kp_sbox_mk(w, h, -1, -1);
        vb[bi].med_dx2 = INT_MAX;
        vb[bi].med_rb_dx2 = INT_MAX;
        vb[bi].med_dy2 = INT_MAX;
    }
    for (int i = 0; i < n_vc; i++) {
        int bi = v_to_vb[i];
        if (bi < 0) continue;
        if (vc[i].has_paper) vb[bi].has_paper = 1u;
        if (vc[i].box.x0 < vb[bi].box.x0) vb[bi].box.x0 = vc[i].box.x0;
        if (vc[i].box.y0 < vb[bi].box.y0) vb[bi].box.y0 = vc[i].box.y0;
        if (vc[i].box.x1 > vb[bi].box.x1) vb[bi].box.x1 = vc[i].box.x1;
        if (vc[i].box.y1 > vb[bi].box.y1) vb[bi].box.y1 = vc[i].box.y1;
        if (vc[i].valid != 3u) {
            int eff_rows = (vc[i].valid == 1u) ? kp_max_i(3, vc[i].n_mem) : vc[i].n_mem;
            if (eff_rows > vb[bi].max_rows) vb[bi].max_rows = eff_rows;
            if (vc[i].med_em > vb[bi].med_em) vb[bi].med_em = vc[i].med_em;
        }
        for (int k = 0; k < vc[i].n_mem; k++) {
            int ai = vmem[vc[i].mem_off + k];
            act_vb[ai] = bi;
            vb[bi].area += cells[act_idx[ai]].area;
        }
    }

    int eval_oom = 0;
    for (int bi = 0; bi < n_vb && !eval_oom; bi++) {
        int bw = vb[bi].box.x1 - vb[bi].box.x0, bh = vb[bi].box.y1 - vb[bi].box.y0;
        if (!vb[bi].has_paper || bw <= 0 || bh <= 0 || bw > 8 * max_ch) { vb[bi].keep = 0u; continue; }
        int ndy = 0, ndx = 0;
        for (int i = 0; i < n_vc; i++) {
            if (v_to_vb[i] != bi || vc[i].valid == 3u) continue;
            for (int k = 0; k < vc[i].n_mem; k++) {
                int ai = vmem[vc[i].mem_off + k];
                int d = gr->nbr_d[ai];
                if (d >= 0 && gr->v_cid[d] == i) gap_buf[ndy++] = 2 * gr->dy_d[ai];
            }
        }
        if (ndy > 0) {
            kp_gn_heapsort_ints(gap_buf, ndy);
            vb[bi].med_dy2 = (gap_buf[(ndy - 1) / 2] + gap_buf[ndy / 2]) / 2;
        }
        int n_ci = 0;
        for (int i = 0; i < n_vc; i++) {
            if (v_to_vb[i] == bi && vc[i].valid != 3u) { col_par[n_ci] = n_ci; col_ids[n_ci++] = i; }
        }
        if (n_ci > 0) {
            int min_xc = INT_MAX, max_xc = INT_MIN;
            for (int a = 0; a < n_ci; a++) {
                int xc = vc[col_ids[a]].box.x0 + vc[col_ids[a]].box.x1;
                if (xc < min_xc) min_xc = xc;
                if (xc > max_xc) max_xc = xc;
            }
            int edge_tol2 = 2 * kp_max_i(4, vb[bi].med_em);
            for (int a = 0; a < n_ci; a++) {
                int ci = col_ids[a];
                int xc = vc[ci].box.x0 + vc[ci].box.x1;
                for (int r = v_rhead[ci]; r >= 0; r = v_rnext[r]) {
                    if (vc[r].valid != 3u) continue;
                    if (vc_rside[r] < 0 && xc <= min_xc + edge_tol2) vb[bi].has_rb_l = 1u;
                    if (vc_rside[r] > 0 && xc >= max_xc - edge_tol2) vb[bi].has_rb_r = 1u;
                }
            }
        }
        for (int a = 0; a < n_ci; a++) {
            const kp_gn_chain_t *ca = &vc[col_ids[a]];
            int aw = ca->box.x1 - ca->box.x0;
            for (int b = a + 1; b < n_ci; b++) {
                const kp_gn_chain_t *cb = &vc[col_ids[b]];
                int bw_c = cb->box.x1 - cb->box.x0;
                int ov_x = kp_min_i(ca->box.x1, cb->box.x1) - kp_max_i(ca->box.x0, cb->box.x0);
                if (ov_x > 0 && ov_x * 2 >= kp_min_i(aw, bw_c)) kp_gn_uf_union(col_par, a, b);
            }
        }
        int n_ucols = 0;
        for (int a = 0; a < n_ci; a++) if (kp_gn_uf_find(col_par, a) == a) n_ucols++;
        vb[bi].n_cols = n_ucols;
        for (int a = 0; a < n_ci && !eval_oom; a++) {
            const kp_gn_chain_t *ca = &vc[col_ids[a]];
            int aw = ca->box.x1 - ca->box.x0, xca = ca->box.x0 + ca->box.x1;
            for (int b = a + 1; b < n_ci && !eval_oom; b++) {
                const kp_gn_chain_t *cb = &vc[col_ids[b]];
                int bw_c = cb->box.x1 - cb->box.x0, xcb = cb->box.x0 + cb->box.x1;
                int ov_x = kp_min_i(ca->box.x1, cb->box.x1) - kp_max_i(ca->box.x0, cb->box.x0);
                if (ov_x > 0 && ov_x * 2 >= kp_min_i(aw, bw_c)) continue;
                int ov_y0 = kp_max_i(ca->box.y0, cb->box.y0), ov_y1 = kp_min_i(ca->box.y1, cb->box.y1);
                if (ov_y1 <= ov_y0) continue;
                int x_lo = kp_min_i(xca, xcb), x_hi = kp_max_i(xca, xcb);
                int has_mid = 0;
                for (int c = 0; c < n_ci; c++) {
                    if (c == a || c == b) continue;
                    const kp_gn_chain_t *cc = &vc[col_ids[c]];
                    int xcc = cc->box.x0 + cc->box.x1;
                    if (xcc > x_lo && xcc < x_hi
                        && kp_min_i(cc->box.y1, ov_y1) > kp_max_i(cc->box.y0, ov_y0)) {
                        has_mid = 1; break;
                    }
                }
                if (has_mid) continue;
                int bar = 0, pair_side = 0;
                int g2 = kp_gn_chains_pairwise_gap2(cells, act_idx, vmem, ca, cb, pref_h, pref_v,
                                                    w, h, 1, 0, &pw_gbuf, &pw_gcap, &bar, NULL, &pair_side);
                if (bar < 0) { eval_oom = 1; break; }
                if (!bar && g2 < INT_MAX) {
                    if (ndx >= gbuf_cap) {
                        if (gbuf_cap > INT_MAX / 2) { eval_oom = 1; break; }
                        int ncap = gbuf_cap * 2;
                        size_t nb = 0u;
                        if (!kp_mul_size((size_t)ncap, sizeof(int), &nb)) { eval_oom = 1; break; }
                        int *ng = (int *)realloc(gap_buf, nb);
                        if (!ng) { eval_oom = 1; break; }
                        gap_buf = ng;
                        int *nrg = (int *)realloc(rb_gap_buf, nb);
                        if (!nrg) { eval_oom = 1; break; }
                        rb_gap_buf = nrg;
                        gbuf_cap = ncap;
                    }
                    int rpad2 = kp_gn_pair_rpad2(vc, v_rhead, v_rnext, vc_rpad2, vc_rside,
                                                 col_ids[a], col_ids[b], pair_side, 1);
                    gap_buf[ndx] = g2;
                    rb_gap_buf[ndx] = kp_max_i(2, g2 - rpad2);
                    ndx++;
                }
            }
        }
        if (eval_oom) break;
        if (ndx > 0) {
            kp_gn_heapsort_ints(gap_buf, ndx);
            vb[bi].med_dx2 = (gap_buf[(ndx - 1) / 2] + gap_buf[ndx / 2]) / 2;
            kp_gn_heapsort_ints(rb_gap_buf, ndx);
            vb[bi].med_rb_dx2 = (rb_gap_buf[(ndx - 1) / 2] + rb_gap_buf[ndx / 2]) / 2;
        }
        int in_hg = 0, in_vg = 0;
        kp_gn_gutter_orient_flags(in_panel, pref_h, w, h, vb[bi].box, max_ch, &in_hg, &in_vg);
        int wide_h_strip = (vb[bi].n_cols >= 4 && vb[bi].n_cols >= 2 * vb[bi].max_rows
                            && (vb[bi].med_dx2 == INT_MAX || vb[bi].med_dy2 == INT_MAX
                                || vb[bi].med_dx2 <= vb[bi].med_dy2)) ? 1 : 0;
        int n_short_cols = 0, n_v_hcov = 0, n_multi_cc = 0, n_v_cells = 0, v_med_w = 0, v_med_h = 0;
        for (int i = 0; i < n_vc; i++) {
            if (v_to_vb[i] != bi || vc[i].valid == 3u) continue;
            if (vc[i].n_mem < vb[bi].max_rows) n_short_cols++;
            if (vc[i].med_w > v_med_w) v_med_w = vc[i].med_w;
            if (vc[i].med_h > v_med_h) v_med_h = vc[i].med_h;
            for (int k = 0; k < vc[i].n_mem; k++) {
                int ai = vmem[vc[i].mem_off + k];
                n_v_cells++;
                if (cells[act_idx[ai]].n_ccs >= 2) n_multi_cc++;
                if (hc[gr->h_cid[ai]].valid == 1u) n_v_hcov++;
            }
        }
        int ragged_h_cols = (!in_vg && vb[bi].n_cols >= 4 && n_short_cols >= 2
                             && n_short_cols * 2 >= vb[bi].n_cols && vb[bi].max_rows <= 4) ? 1 : 0;
        int has_protruding_h = 0;
        for (int i = 0; i < n_vc && !has_protruding_h; i++) {
            if (v_to_vb[i] != bi || vc[i].valid == 3u) continue;
            for (int k = 0; k < vc[i].n_mem; k++) {
                int ai = vmem[vc[i].mem_off + k];
                int hcid = gr->h_cid[ai];
                if (gr->h_len[ai] >= vb[bi].n_cols + 2 && gr->h_len[ai] >= 4
                    && hc[hcid].med_step2 >= 0
                    && (vb[bi].med_dy2 == INT_MAX || hc[hcid].med_step2 < vb[bi].med_dy2 + 4)) {
                    has_protruding_h = 1;
                    break;
                }
            }
        }
        int cg_margin2 = (in_vg || (bh > bw && !in_hg)) ? 1 : 4;
        uint8_t keep_v = 0u;
        if (!in_hg && !wide_h_strip && !ragged_h_cols && !has_protruding_h) {
            if (vb[bi].n_cols == 1 && vb[bi].max_rows >= 3) {
                int wide_h_words = (v_med_w > v_med_h && n_multi_cc * 2 >= n_v_cells
                                    && vb[bi].med_dy2 < INT_MAX
                                    && (int64_t)vb[bi].med_dy2 * 10 > 13 * (int64_t)v_med_h) ? 1 : 0;
                if (!wide_h_words) keep_v = 1u;
            } else if (vb[bi].n_cols >= 2 && vb[bi].med_dx2 < INT_MAX && vb[bi].med_dy2 < INT_MAX) {
                if ((int64_t)vb[bi].med_dx2 >= (int64_t)vb[bi].med_dy2 + cg_margin2) {
                    keep_v = 1u;
                } else if ((in_vg && bh >= 2 * bw && (vb[bi].med_dx2 >= vb[bi].med_dy2 || n_v_hcov == 0))
                           || (bh * 10 >= 18 * bw && vb[bi].max_rows >= 2 * vb[bi].n_cols
                               && vb[bi].med_dx2 >= vb[bi].med_dy2)) {
                    keep_v = 1u;
                }
            }
        }
        vb[bi].keep = keep_v;
    }
    free(pw_gbuf); free(gap_buf); free(rb_gap_buf); free(col_ids); free(col_par);
    free(v_rhead); free(v_rnext); free(vc_rpad2); free(vc_rside);
    if (eval_oom || kp_gn_attach_vstubs(cells, act_idx, n_act, gr, vc, n_vc, vmem, v_to_vb,
                                        vb, n_vb, act_vb, pref_h, pref_v, w, h, rtl, max_ch) != 0) {
        free(v_to_vb); free(vb); free(act_vb);
        return -1;
    }
    free(v_to_vb);
    *out_vb = vb; *out_n_vb = n_vb; *out_act_vb = act_vb;
    return 0;
}

/* Steps 4c..4c-b: Tag V-owned H-chains, absorb H-ruby lanes, and build H-blocks. */
static int kp_gn_build_hblocks(
    int w, int h, int rtl, int max_ch,
    const uint32_t *pref_h, const uint32_t *pref_v,
    const kp_gn_cell_t *cells, const int *act_idx, int n_act,
    const kp_gn_blk_t *vb, const int *act_vb,
    kp_gn_chain_t *hc, int n_hc, const int *hmem,
    kp_gn_blk_t **out_hb, int *out_n_hb, int **out_h_to_hb, int **out_act_hb
) {
    *out_hb = NULL; *out_n_hb = 0; *out_h_to_hb = NULL; *out_act_hb = NULL;
    size_t nhc_alloc = (size_t)kp_max_i(1, n_hc);
    int *pw_gbuf = NULL, pw_gcap = 0;

    int *h_in_vb = (int *)kp_malloc_n(nhc_alloc, sizeof(int));
    int *h_to_hb = (int *)kp_malloc_n(nhc_alloc, sizeof(int));
    int *act_hb  = (int *)kp_malloc_n((size_t)n_act, sizeof(int));
    int *h_rb0   = (int *)kp_malloc_n(nhc_alloc, sizeof(int));
    int *h_rb1   = (int *)kp_malloc_n(nhc_alloc, sizeof(int));
    int *h_rhead = (int *)kp_malloc_n(nhc_alloc, sizeof(int));
    int *h_rnext = (int *)kp_malloc_n(nhc_alloc, sizeof(int));
    int *hc_rpad2 = (int *)kp_calloc_n(nhc_alloc, sizeof(int));
    int *hc_rside = (int *)kp_calloc_n(nhc_alloc, sizeof(int));
    uint8_t *h_brick_rej = (uint8_t *)kp_calloc_n(nhc_alloc, 1u);
    int he_cap = kp_max_i(64, n_hc * 2), n_he = 0;
    kp_gn_pair_t *hedges = (kp_gn_pair_t *)kp_malloc_n((size_t)he_cap, sizeof(kp_gn_pair_t));
    if (!h_in_vb || !h_to_hb || !act_hb || !h_rb0 || !h_rb1 || !h_rhead || !h_rnext
        || !hc_rpad2 || !hc_rside || !h_brick_rej || !hedges) {
        free(h_in_vb); free(h_to_hb); free(act_hb); free(h_rb0); free(h_rb1);
        free(h_rhead); free(h_rnext); free(hc_rpad2); free(hc_rside);
        free(h_brick_rej); free(hedges);
        return -1;
    }
    for (int i = 0; i < n_hc; i++) {
        h_to_hb[i] = -1; h_in_vb[i] = -1;
        if (hc[i].valid == 0u) continue;
        int sole = -2;
        for (int k = 0; k < hc[i].n_mem; k++) {
            int bi = act_vb[hmem[hc[i].mem_off + k]];
            if (bi < 0 || !vb[bi].keep) { sole = -1; break; }
            if (sole == -2) sole = bi;
            else if (sole != bi) { sole = -1; break; }
        }
        if (sole >= 0) h_in_vb[i] = sole;
    }
    for (int i = 0; i < n_act; i++) act_hb[i] = -1;

    int ref_dim_h = kp_min_i(w, h);
    int wing_min = kp_max_i(12, (3 * ref_dim_h + 100) / 200);
    int oom = kp_gn_absorb_ruby_lanes(hc, n_hc, hmem, cells, act_idx, pref_h, pref_v, w, h, rtl,
                                      0, wing_min, h_in_vb, act_vb, vb, &pw_gbuf, &pw_gcap,
                                      h_rb0, h_rb1, h_rhead, h_rnext, hc_rpad2, hc_rside);
    for (int i = 0; i < n_hc && !oom; i++) {
        if (hc[i].valid != 1u && hc[i].valid != 2u) continue;
        for (int j = i + 1; j < n_hc && !oom; j++) {
            if (hc[j].valid != 1u && hc[j].valid != 2u) continue;
            if (hc[i].valid == 2u && hc[j].valid == 2u) continue;
            if (h_in_vb[i] != h_in_vb[j] && (h_in_vb[i] >= 0 || h_in_vb[j] >= 0)) continue;
            int min_h = kp_min_i(hc[i].med_h, hc[j].med_h), max_h = kp_max_i(hc[i].med_h, hc[j].med_h);
            if (min_h * 100 < 65 * max_h) continue;
            int ov_y = kp_min_i(hc[i].box.y1, hc[j].box.y1) - kp_max_i(hc[i].box.y0, hc[j].box.y0);
            int gx = kp_max_i(0, kp_max_i(hc[j].box.x0 - hc[i].box.x1, hc[i].box.x0 - hc[j].box.x1));
            int ov_x = kp_min_i(hc[i].box.x1, hc[j].box.x1) - kp_max_i(hc[i].box.x0, hc[j].box.x0);
            if (ov_x <= kp_max_i(4, max_h / 2)
                && ov_y * 2 >= kp_min_i(hc[i].box.y1 - hc[i].box.y0, hc[j].box.y1 - hc[j].box.y0)
                && gx <= kp_max_i(6, (15 * max_h) / 10)) {
                int ga0 = (hc[i].box.x1 <= hc[j].box.x0) ? hc[i].box.x1 : hc[j].box.x1;
                int ga1 = (hc[i].box.x1 <= hc[j].box.x0) ? hc[j].box.x0 : hc[i].box.x0;
                if (ga1 <= ga0 || !kp_gn_gap_has_barrier_pref(pref_h, pref_v, w, h, 0, ga0, ga1,
                                                              kp_min_i(hc[i].box.y0, hc[j].box.y0),
                                                              kp_max_i(hc[i].box.y1, hc[j].box.y1), 1)) {
                    if (n_he >= he_cap) {
                        if (he_cap > INT_MAX / 2) { oom = -1; break; }
                        int ncap = he_cap * 2;
                        size_t nb = 0u;
                        if (!kp_mul_size((size_t)ncap, sizeof(kp_gn_pair_t), &nb)) { oom = -1; break; }
                        kp_gn_pair_t *ne = (kp_gn_pair_t *)realloc(hedges, nb);
                        if (!ne) { oom = -1; break; }
                        hedges = ne; he_cap = ncap;
                    }
                    hedges[n_he].u = i; hedges[n_he].v = j; hedges[n_he].dist = 0; hedges[n_he].pad = 0;
                    n_he++;
                }
                continue;
            }
            int rb_gy = kp_max_i(0, kp_max_i(h_rb0[j] - h_rb1[i], h_rb0[i] - h_rb1[j]));
            if (rb_gy > kp_max_i(12, (16 * max_h) / 10)) continue;
            if (ov_x <= 0) continue;
            int min_lx = kp_min_i(hc[i].box.x1 - hc[i].box.x0, hc[j].box.x1 - hc[j].box.x0);
            int edge_tol = kp_max_i(12, max_h);
            int flush_x = (kp_abs_i(hc[i].box.x0 - hc[j].box.x0) <= edge_tol
                           || kp_abs_i(hc[i].box.x1 - hc[j].box.x1) <= edge_tol) ? 1 : 0;
            if (ov_x * 100 < 35 * min_lx && !(flush_x && ov_x * 100 >= 15 * min_lx)) continue;
            int bar = 0, brej = 0, pair_side = 0;
            int cg2 = kp_gn_chains_pairwise_gap2(cells, act_idx, hmem, &hc[i], &hc[j], pref_h, pref_v,
                                                 w, h, 0, wing_min, &pw_gbuf, &pw_gcap, &bar, &brej, &pair_side);
            if (bar < 0) { oom = -1; break; }
            if (brej) { h_brick_rej[i] = 1u; h_brick_rej[j] = 1u; }
            int rpad2 = kp_gn_pair_rpad2(hc, h_rhead, h_rnext, hc_rpad2, hc_rside, i, j, pair_side, 0);
            if (bar || cg2 > 2 * kp_max_i(8, max_h) + rpad2) continue;
            if (n_he >= he_cap) {
                if (he_cap > INT_MAX / 2) { oom = -1; break; }
                int ncap = he_cap * 2;
                size_t nb = 0u;
                if (!kp_mul_size((size_t)ncap, sizeof(kp_gn_pair_t), &nb)) { oom = -1; break; }
                kp_gn_pair_t *ne = (kp_gn_pair_t *)realloc(hedges, nb);
                if (!ne) { oom = -1; break; }
                hedges = ne; he_cap = ncap;
            }
            hedges[n_he].u = i; hedges[n_he].v = j;
            hedges[n_he].dist = kp_max_i(2, cg2 - rpad2);
            hedges[n_he].pad = (rpad2 > 0) ? cg2 : 0;
            n_he++;
        }
    }
    int n_hb = 0;
    if (!oom) {
        oom = kp_gn_batch_uf_chains(hc, n_hc, h_rb0, h_rb1, hedges, n_he, h_brick_rej,
                                    0, max_ch, h_to_hb, &n_hb);
    }
    free(pw_gbuf); free(h_in_vb); free(h_rb0); free(h_rb1);
    free(h_rhead); free(h_rnext); free(hc_rpad2); free(hc_rside);
    free(h_brick_rej); free(hedges);
    if (oom) { free(h_to_hb); free(act_hb); return -1; }

    kp_gn_blk_t *hb = (kp_gn_blk_t *)kp_calloc_n((size_t)kp_max_i(1, n_hb), sizeof(kp_gn_blk_t));
    if (!hb) { free(h_to_hb); free(act_hb); return -1; }
    for (int bi = 0; bi < n_hb; bi++) {
        hb[bi].box = kp_sbox_mk(w, h, -1, -1);
        hb[bi].med_dx2 = INT_MAX;
        hb[bi].med_dy2 = INT_MAX;
    }
    for (int i = 0; i < n_hc; i++) {
        int bi = h_to_hb[i];
        if (bi < 0) continue;
        if (hc[i].has_paper) hb[bi].has_paper = 1u;
        if (hc[i].box.x0 < hb[bi].box.x0) hb[bi].box.x0 = hc[i].box.x0;
        if (hc[i].box.y0 < hb[bi].box.y0) hb[bi].box.y0 = hc[i].box.y0;
        if (hc[i].box.x1 > hb[bi].box.x1) hb[bi].box.x1 = hc[i].box.x1;
        if (hc[i].box.y1 > hb[bi].box.y1) hb[bi].box.y1 = hc[i].box.y1;
        if (hc[i].valid != 3u) {
            hb[bi].max_rows++;
            if (hc[i].n_mem > hb[bi].n_cols) hb[bi].n_cols = hc[i].n_mem;
            if (hc[i].med_h > hb[bi].med_em) hb[bi].med_em = hc[i].med_h;
        }
        for (int k = 0; k < hc[i].n_mem; k++) {
            int ai = hmem[hc[i].mem_off + k];
            act_hb[ai] = bi;
            hb[bi].area += cells[act_idx[ai]].area;
        }
    }
    *out_hb = hb; *out_n_hb = n_hb; *out_h_to_hb = h_to_hb; *out_act_hb = act_hb;
    return 0;
}

static int kp_gn_group_and_arbitrate(
    const uint8_t *g_eff, const uint8_t *crisp, const uint8_t *in_panel, int is_dark,
    int w, int h, int rtl, int min_ch, int max_ch, int solid_min_dim,
    const int32_t *clbl, const int *cbox, int nc, const uint8_t *cc_blocked,
    const uint8_t *is_cand_cc,
    const uint32_t *pref_h, const uint32_t *pref_v,
    const kp_gn_cc_t *cands, const int *cand_next,
    const kp_gn_cell_t *cells, int n_cells,
    int *out_n_blks, kp_sbox_t **out_box, uint8_t **out_kind, int **out_cc_blk
) {
    *out_n_blks = 0; *out_box = NULL; *out_kind = NULL; *out_cc_blk = NULL;
    int ret = -1;
    kp_gn_graph_t gr;
    memset(&gr, 0, sizeof(gr));
    int *act_idx = NULL, *hmem = NULL, *vmem = NULL;
    kp_gn_chain_t *hc = NULL, *vc = NULL;
    kp_gn_blk_t *vb = NULL, *hb = NULL;
    int *act_vb = NULL, *h_to_hb = NULL, *act_hb = NULL, *gap_buf = NULL;
    int n_vb = 0, n_hb = 0;

    act_idx = (int *)kp_malloc_n((size_t)kp_max_i(1, n_cells), sizeof(int));
    if (!act_idx) goto cleanup;
    int n_act = 0;
    for (int k = 0; k < n_cells; k++) {
        if (cells[k].flags & 3u) act_idx[n_act++] = k;
    }
    if (n_act <= 0) { ret = 0; goto cleanup; }

    if (kp_gn_build_4nbr_graph(cells, act_idx, n_act, pref_h, pref_v, w, h, max_ch, &gr) != 0) goto cleanup;
    if (kp_gn_build_chains_info(g_eff, crisp, in_panel, is_dark, w, h, 0, min_ch, solid_min_dim,
                                clbl, cbox, nc, cc_blocked, is_cand_cc, pref_h, cands, cand_next,
                                cells, act_idx, n_act, &gr, &hc, &hmem) != 0
        || kp_gn_build_chains_info(g_eff, crisp, in_panel, is_dark, w, h, 1, min_ch, solid_min_dim,
                                   clbl, cbox, nc, cc_blocked, is_cand_cc, pref_v, cands, cand_next,
                                   cells, act_idx, n_act, &gr, &vc, &vmem) != 0) {
        goto cleanup;
    }
    if (kp_gn_build_vblocks(in_panel, w, h, rtl, max_ch, pref_h, pref_v,
                            cells, act_idx, n_act, &gr, hc, vc, vmem,
                            &vb, &n_vb, &act_vb) != 0) {
        goto cleanup;
    }
    if (kp_gn_build_hblocks(w, h, rtl, max_ch, pref_h, pref_v,
                            cells, act_idx, n_act, vb, act_vb, hc, gr.n_hc, hmem,
                            &hb, &n_hb, &h_to_hb, &act_hb) != 0) {
        goto cleanup;
    }
    gap_buf = (int *)kp_malloc_n((size_t)kp_max_i(64, n_act), sizeof(int));
    if (!gap_buf) goto cleanup;

    /* Step 4d: Single-Criterion Exact-D1 H-vs-V Arbitration! */
    int n_hc = gr.n_hc;
    for (int bi = 0; bi < n_hb; bi++) {
        int bw = hb[bi].box.x1 - hb[bi].box.x0, bh = hb[bi].box.y1 - hb[bi].box.y0;
        if (!hb[bi].has_paper || bw <= 0 || bh <= 0 || bh > 8 * max_ch) { hb[bi].keep = 0u; continue; }
        int in_hg = 0;
        kp_gn_gutter_orient_flags(in_panel, pref_h, w, h, hb[bi].box, max_ch, &in_hg, NULL);

        int ndx = 0, ndy = 0, n_tot = 0, n_v_cov = 0, all_v_tall = 1;
        int max_out_run = 0, all_out_detached = 1;
        for (int i = 0; i < n_hc; i++) {
            if (h_to_hb[i] != bi || hc[i].valid == 3u) continue;
            for (int k = 0; k < hc[i].n_mem; k++) {
                int ai = hmem[hc[i].mem_off + k];
                int is_vrb = (vc[gr.v_cid[ai]].valid == 3u) ? 1 : 0;
                n_tot++;
                if (!is_vrb) {
                    int prev = ai, cur = gr.nbr_r[ai], steps = 0;
                    while (cur >= 0 && gr.nbr_l[cur] == prev
                           && vc[gr.v_cid[cur]].valid == 3u && steps < n_act) {
                        prev = cur;
                        cur = gr.nbr_r[cur];
                        steps++;
                    }
                    if (cur >= 0 && gr.nbr_l[cur] == prev && act_hb[cur] == bi
                        && hc[gr.h_cid[cur]].valid != 3u) {
                        int r_gap = kp_max_i(0, cells[act_idx[cur]].x0 - cells[act_idx[ai]].x1);
                        gap_buf[ndx++] = 2 * r_gap;
                    }
                }
                int vbi = act_vb[ai];
                if (vbi >= 0 && vb[vbi].keep) {
                    n_v_cov++;
                    int vbh = vb[vbi].box.y1 - vb[vbi].box.y0;
                    if (vbh < 2 * bh) all_v_tall = 0;
                } else if (!is_vrb) {
                    if (max_out_run < 1) max_out_run = 1;
                    for (int dir = 0; dir < 2; dir++) {
                        int prev = ai, cur = dir ? gr.nbr_r[ai] : gr.nbr_l[ai], steps = 0;
                        while (cur >= 0 && (dir ? gr.nbr_l[cur] : gr.nbr_r[cur]) == prev
                               && vc[gr.v_cid[cur]].valid == 3u && steps < n_act) {
                            prev = cur;
                            cur = dir ? gr.nbr_r[cur] : gr.nbr_l[cur];
                            steps++;
                        }
                        if (cur >= 0 && (dir ? gr.nbr_l[cur] : gr.nbr_r[cur]) == prev
                            && gr.h_cid[cur] == i) {
                            int nb_vbi = act_vb[cur];
                            if (nb_vbi < 0 || !vb[nb_vbi].keep) {
                                max_out_run = 2;
                            } else if (vb[nb_vbi].med_dx2 < INT_MAX) {
                                const kp_gn_cell_t *ca = &cells[act_idx[ai]];
                                const kp_gn_cell_t *cb = &cells[act_idx[cur]];
                                int og = kp_max_i(0, kp_max_i(cb->x0 - ca->x1, ca->x0 - cb->x1));
                                if (2 * (int64_t)og <= (int64_t)vb[nb_vbi].med_dx2 + 2) all_out_detached = 0;
                            }
                        }
                    }
                }
            }
        }
        int v_cov_dom = (n_tot > 0
                         && (n_v_cov == n_tot
                             || (n_v_cov >= 2 && n_v_cov * 2 >= n_tot
                                 && max_out_run <= 1 && all_out_detached))) ? 1 : 0;
        if (ndx > 0) {
            kp_gn_heapsort_ints(gap_buf, ndx);
            hb[bi].med_dx2 = (gap_buf[(ndx - 1) / 2] + gap_buf[ndx / 2]) / 2;
        }
        for (int i = 0; i < n_hc; i++) {
            if (h_to_hb[i] != bi || hc[i].valid == 3u) continue;
            for (int k = 0; k < hc[i].n_mem; k++) {
                int ai = hmem[hc[i].mem_off + k];
                if (vc[gr.v_cid[ai]].valid == 3u) continue;
                int prev = ai, cur = gr.nbr_d[ai], steps = 0;
                while (cur >= 0 && gr.nbr_u[cur] == prev
                       && hc[gr.h_cid[cur]].valid == 3u && steps < n_act) {
                    prev = cur;
                    cur = gr.nbr_d[cur];
                    steps++;
                }
                if (cur >= 0 && gr.nbr_u[cur] == prev && act_hb[cur] == bi
                    && vc[gr.v_cid[cur]].valid != 3u) {
                    int d_gap = kp_max_i(0, cells[act_idx[cur]].y0 - cells[act_idx[ai]].y1);
                    gap_buf[ndy++] = 2 * d_gap;
                }
            }
        }
        if (ndy > 0) {
            kp_gn_heapsort_ints(gap_buf, ndy);
            hb[bi].med_dy2 = (gap_buf[(ndy - 1) / 2] + gap_buf[ndy / 2]) / 2;
        }

        int max_nr_cols = 0;
        for (int i = 0; i < n_hc; i++) {
            if (h_to_hb[i] != bi || hc[i].valid == 3u) continue;
            int row_nr = 0;
            for (int k = 0; k < hc[i].n_mem; k++) {
                int ai = hmem[hc[i].mem_off + k];
                if (vc[gr.v_cid[ai]].valid != 3u) row_nr++;
            }
            if (row_nr > max_nr_cols) max_nr_cols = row_nr;
        }
        int wide_h_strip = (max_nr_cols >= 4 && max_nr_cols >= 2 * hb[bi].max_rows
                            && !(hb[bi].max_rows == 1 && all_v_tall)
                            && (hb[bi].med_dx2 == INT_MAX || hb[bi].med_dy2 == INT_MAX
                                || hb[bi].med_dx2 <= hb[bi].med_dy2)) ? 1 : 0;
        int defer_to_v = 0;
        if (v_cov_dom && !in_hg && !wide_h_strip) {
            if (hb[bi].max_rows == 1 && all_v_tall) {
                defer_to_v = 1;
            } else if (hb[bi].med_dx2 == INT_MAX && hb[bi].med_dy2 < INT_MAX) {
                defer_to_v = 1;
            } else if (hb[bi].med_dx2 < INT_MAX && hb[bi].med_dy2 < INT_MAX
                       && hb[bi].med_dx2 >= hb[bi].med_dy2) {
                defer_to_v = 1;
            }
        }
        hb[bi].keep = defer_to_v ? (uint8_t)0u : (uint8_t)1u;
    }

    for (int bi = 0; bi < n_vb; bi++) {
        if (!vb[bi].keep) continue;
        int n_vtot = 0, n_hclaim = 0;
        for (int i = 0; i < n_act; i++) {
            if (act_vb[i] != bi) continue;
            n_vtot++;
            int hbi = act_hb[i];
            if (hbi >= 0 && hb[hbi].keep) n_hclaim++;
        }
        if (n_hclaim > 0 && (n_vtot - n_hclaim < 3 || n_hclaim * 2 >= n_vtot)) {
            vb[bi].keep = 0u;
        }
    }

    ret = kp_gn_emit_blocks(g_eff, crisp, in_panel, is_dark, w, h, rtl, min_ch, max_ch, solid_min_dim,
                            cbox, nc, cc_blocked, pref_h, pref_v, cands, cand_next,
                            cells, act_idx, n_act, hb, n_hb, act_hb, vb, n_vb, act_vb,
                            out_n_blks, out_box, out_kind, out_cc_blk);

cleanup:
    free(gap_buf); free(hb); free(h_to_hb); free(act_hb);
    free(vb); free(act_vb); free(hc); free(hmem); free(vc); free(vmem);
    kp_gn_graph_free(&gr); free(act_idx);
    return ret;
}

/* =========================================================================
 * Stage 5: Unified Exact-D1 `2u` Handoff/Detach & 3-Pass AA Halo Stamping
 * ========================================================================= */
static int kp_gn_stamp_note_blocks(
    const uint8_t *g_eff, const uint8_t *ink, const uint8_t *crisp, const uint8_t *in_panel,
    int is_dark, int w, int h, int max_ch, int solid_min_dim,
    const kp_spmask_t *p_arr, int K,
    const int32_t *clbl, const int *cbox, int nc,
    int n_blks, kp_sbox_t *blk_box, const uint8_t *blk_kind, const int *cc_blk,
    const uint8_t *a2_in_gutter, const int64_t *a2_crisp_tot, const kp_sbox_t *a2_cbox,
    int orig_n_atoms, int32_t *atom_id, uint8_t *atom_kind,
    int max_atoms, int *io_n_atoms
) {
    if (n_blks <= 0) return 0;
    size_t np = (size_t)w * (size_t)h;
    int n_atoms = *io_n_atoms;
    int has_a2 = (a2_in_gutter != NULL && orig_n_atoms > 0 && orig_n_atoms < INT_MAX) ? 1 : 0;
    size_t n_a2 = has_a2 ? ((size_t)orig_n_atoms + 1u) : 0u;

    int32_t *blk_aid = (int32_t *)kp_calloc_n((size_t)n_blks, sizeof(int32_t));
    uint8_t *blk_had_skip = (uint8_t *)kp_calloc_n((size_t)n_blks, 1u);
    int *a2_bi_buf = has_a2 ? (int *)kp_malloc_n(2u * n_a2, sizeof(int)) : NULL;
    if (!blk_aid || !blk_had_skip || (has_a2 && !a2_bi_buf)) {
        free(blk_aid); free(blk_had_skip); free(a2_bi_buf);
        return -1;
    }
    int *a2_promote_bi = a2_bi_buf;
    int *a2_detach_bi = a2_bi_buf ? (a2_bi_buf + n_a2) : NULL;

    if (has_a2) {
        int *a2_maj_bi = (int *)kp_malloc_n(n_a2, sizeof(int));
        int64_t *a2_maj_bal = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
        int64_t *a2_maj_cnt = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
        uint8_t *a2_other_in_band = (uint8_t *)kp_calloc_n(n_a2, 1u);
        int64_t *a2_other_pan64 = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
        int64_t *a2_other_pan128 = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
        int64_t *a2_other_pan160 = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
        int64_t *a2_other_tot = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
        int64_t *a2_other_noncore_px = (int64_t *)kp_calloc_n(n_a2, sizeof(int64_t));
        int32_t *cc_oth_aid = (int32_t *)kp_calloc_n((size_t)nc, sizeof(int32_t));
        int *cc_oth_tot = (int *)kp_calloc_n((size_t)nc, sizeof(int));
        int *cc_oth_p128 = (int *)kp_calloc_n((size_t)nc, sizeof(int));
        int *cc_oth_p160 = (int *)kp_calloc_n((size_t)nc, sizeof(int));
        kp_sbox_t *prom_box = (kp_sbox_t *)kp_malloc_n((size_t)n_blks, sizeof(kp_sbox_t));
        if (!a2_maj_bi || !a2_maj_bal || !a2_maj_cnt || !a2_other_in_band
            || !a2_other_pan64 || !a2_other_pan128 || !a2_other_pan160 || !a2_other_tot
            || !a2_other_noncore_px || !cc_oth_aid || !cc_oth_tot || !cc_oth_p128 || !cc_oth_p160
            || !prom_box) {
            free(a2_maj_bi); free(a2_maj_bal); free(a2_maj_cnt); free(a2_other_in_band);
            free(a2_other_pan64); free(a2_other_pan128); free(a2_other_pan160); free(a2_other_tot);
            free(a2_other_noncore_px); free(cc_oth_aid); free(cc_oth_tot); free(cc_oth_p128); free(cc_oth_p160);
            free(prom_box); free(blk_aid); free(blk_had_skip); free(a2_bi_buf);
            return -1;
        }
        for (int bi = 0; bi < n_blks; bi++) prom_box[bi] = blk_box[bi];
        for (int a = 0; a <= orig_n_atoms; a++) {
            a2_maj_bi[a] = -1; a2_promote_bi[a] = -1; a2_detach_bi[a] = -1;
        }
        for (size_t p = 0; p < np; p++) {
            int32_t cid = clbl[p];
            if (cid <= 0 || cid > nc) continue;
            int bi = cc_blk[cid - 1];
            if (bi < 0) continue;
            int32_t aid = atom_id[p];
            if (aid <= 0 || aid > orig_n_atoms || !a2_in_gutter[aid]) continue;
            if (a2_maj_bal[aid] == 0) { a2_maj_bi[aid] = bi; a2_maj_bal[aid] = 1; }
            else if (a2_maj_bi[aid] == bi) a2_maj_bal[aid]++;
            else a2_maj_bal[aid]--;
        }
        for (size_t p = 0; p < np; p++) {
            int32_t aid = atom_id[p];
            if (aid <= 0 || aid > orig_n_atoms || !a2_in_gutter[aid]) continue;
            int maj_bi = a2_maj_bi[aid];
            if (maj_bi < 0) continue;
            int32_t cid = clbl[p];
            if (cid > 0 && cid <= nc && cc_blk[cid - 1] == maj_bi) a2_maj_cnt[aid]++;
        }
        int any_strict_maj = 0;
        for (int a = 1; a <= orig_n_atoms; a++) {
            if (a2_maj_bi[a] >= 0) {
                if (a2_maj_cnt[a] * 2LL > a2_crisp_tot[a]) any_strict_maj = 1;
                else a2_maj_bi[a] = -1;
            }
        }
        if (any_strict_maj) {
            for (int y = 0; y < h; y++) {
                size_t row = (size_t)y * (size_t)w;
                for (int x = 0; x < w; x++) {
                    size_t p = row + (size_t)x;
                    if (!crisp[p]) continue;
                    int32_t aid = atom_id[p];
                    if (aid <= 0 || aid > orig_n_atoms || !a2_in_gutter[aid]) continue;
                    int maj_bi = a2_maj_bi[aid];
                    if (maj_bi < 0) continue;
                    int32_t cid = clbl[p];
                    int bi = (cid > 0 && cid <= nc) ? cc_blk[cid - 1] : -1;
                    if (bi == maj_bi) continue;
                    kp_sbox_t bb = blk_box[maj_bi];
                    int bo = (blk_kind[maj_bi] == 5u) ? 1 : 0;
                    int cb = bo ? x : y;
                    int bb_b0 = bo ? bb.x0 : bb.y0, bb_b1 = bo ? bb.x1 : bb.y1;
                    if (cb >= bb_b0 - 1 && cb < bb_b1 + 1) a2_other_in_band[aid] = 1u;
                    a2_other_tot[aid]++;
                    uint8_t max_pm = 0u;
                    for (int k = 0; k < K; k++) if (p_arr[k].pm[p] > max_pm) max_pm = p_arr[k].pm[p];
                    if (max_pm >= 160u) {
                        a2_other_pan160[aid]++;
                        if (cid > 0 && cid <= nc) cc_oth_p160[cid - 1]++;
                    }
                    if (max_pm >= 128u) {
                        a2_other_pan128[aid]++;
                        if (cid > 0 && cid <= nc) cc_oth_p128[cid - 1]++;
                    }
                    if (max_pm >= 64u) a2_other_pan64[aid]++;
                    if (cid > 0 && cid <= nc) {
                        int ci = (int)(cid - 1);
                        if (cc_oth_aid[ci] == 0) cc_oth_aid[ci] = aid;
                        else if (cc_oth_aid[ci] > 0 && cc_oth_aid[ci] != aid) {
                            a2_other_in_band[cc_oth_aid[ci]] = 1u;
                            a2_other_in_band[aid] = 1u;
                            cc_oth_aid[ci] = -1;
                        } else if (cc_oth_aid[ci] < 0) {
                            a2_other_in_band[aid] = 1u;
                        }
                        cc_oth_tot[ci]++;
                    }
                }
            }
        }
        for (int ci = 0; ci < nc; ci++) {
            int32_t oa = cc_oth_aid[ci];
            if (oa <= 0 || oa > orig_n_atoms) continue;
            int is_pan_core = ((int64_t)cc_oth_p160[ci] * 10LL >= 9LL * (int64_t)cc_oth_tot[ci]) ? 1 : 0;
            if (!is_pan_core && cc_oth_p160[ci] > 0
                && (int64_t)cc_oth_p128[ci] * 2LL >= (int64_t)cc_oth_tot[ci]) {
                int cc_w = cbox[ci * 5 + 2] - cbox[ci * 5 + 0];
                int cc_h = cbox[ci * 5 + 3] - cbox[ci * 5 + 1];
                if ((cc_w > 2 * max_ch && cc_h > 2 * max_ch) || cc_w > 4 * max_ch || cc_h > 4 * max_ch
                    || kp_gn_is_solid_block(cc_w, cc_h, cbox[ci * 5 + 4], solid_min_dim)) {
                    is_pan_core = 1;
                } else {
                    int h_tot = 0, h_bg = 0, h_pan = 0, h_sub = 0;
                    kp_gn_cc_halo_stats(g_eff, crisp, in_panel, is_dark, w, h,
                                        cbox[ci * 5 + 0], cbox[ci * 5 + 1],
                                        cbox[ci * 5 + 2], cbox[ci * 5 + 3],
                                        &h_tot, &h_bg, &h_pan, &h_sub);
                    if (h_sub > 0 && h_pan * 100 > 70 * h_sub) is_pan_core = 1;
                }
            }
            if (!is_pan_core) a2_other_noncore_px[oa] += (int64_t)cc_oth_tot[ci];
        }
        int64_t sdim2 = (int64_t)solid_min_dim * (int64_t)solid_min_dim;
        int64_t speck_cap = sdim2 / 8LL;
        int64_t tip_cap = (sdim2 * 3LL) / 8LL;
        for (int a = 1; a <= orig_n_atoms; a++) {
            int bi = a2_maj_bi[a];
            if (!a2_in_gutter[a] || bi < 0 || a2_crisp_tot[a] <= 0) continue;
            int bo = (blk_kind[bi] == 5u) ? 1 : 0;
            kp_sbox_t ab = a2_cbox[a], bb = blk_box[bi];
            int ab_a0 = bo ? ab.y0 : ab.x0, ab_a1 = bo ? ab.y1 : ab.x1;
            int ab_b0 = bo ? ab.x0 : ab.y0, ab_b1 = bo ? ab.x1 : ab.y1;
            int bb_a0 = bo ? bb.y0 : bb.x0, bb_a1 = bo ? bb.y1 : bb.x1;
            int bb_b0 = bo ? bb.x0 : bb.y0, bb_b1 = bo ? bb.x1 : bb.y1;
            int64_t oth_tot = a2_other_tot[a];
            if (a2_maj_cnt[a] * 100LL >= 75LL * a2_crisp_tot[a]
                && a2_other_pan128[a] == 0
                && ab_b0 >= bb_b0 - 2 && ab_b1 <= bb_b1 + 2
                && ab_a0 >= bb_a0 - max_ch && ab_a1 <= bb_a1 + max_ch) {
                a2_promote_bi[a] = bi;
                if (ab.x0 < prom_box[bi].x0) prom_box[bi].x0 = ab.x0;
                if (ab.y0 < prom_box[bi].y0) prom_box[bi].y0 = ab.y0;
                if (ab.x1 > prom_box[bi].x1) prom_box[bi].x1 = ab.x1;
                if (ab.y1 > prom_box[bi].y1) prom_box[bi].y1 = ab.y1;
            } else if (a2_maj_cnt[a] * 100LL >= 75LL * a2_crisp_tot[a]
                       && !a2_other_in_band[a] && oth_tot > 0
                       && a2_other_pan160[a] * 4LL >= oth_tot
                       && a2_other_pan64[a] * 100LL >= 85LL * oth_tot
                       && (a2_other_noncore_px[a] <= speck_cap
                           || (a2_other_noncore_px[a] <= tip_cap
                               && a2_other_noncore_px[a] * 10LL <= oth_tot))) {
                a2_detach_bi[a] = bi;
            }
        }
        for (int a = 1; a <= orig_n_atoms; a++) {
            int bi = a2_promote_bi[a];
            if (bi < 0) continue;
            int over = (blk_kind[bi] == 5u)
                ? (prom_box[bi].x1 - prom_box[bi].x0 > 5 * max_ch)
                : (prom_box[bi].y1 - prom_box[bi].y0 > 5 * max_ch);
            if (!over) continue;
            kp_sbox_t ab = a2_cbox[a], bb = blk_box[bi];
            int expands = (blk_kind[bi] == 5u)
                ? (ab.x0 < bb.x0 || ab.x1 > bb.x1)
                : (ab.y0 < bb.y0 || ab.y1 > bb.y1);
            if (expands) a2_promote_bi[a] = -1;
        }
        free(a2_maj_bi); free(a2_maj_bal); free(a2_maj_cnt); free(a2_other_in_band);
        free(a2_other_pan64); free(a2_other_pan128); free(a2_other_pan160); free(a2_other_tot);
        free(a2_other_noncore_px); free(cc_oth_aid); free(cc_oth_tot); free(cc_oth_p128); free(cc_oth_p160);
        free(prom_box);

        for (size_t p = 0; p < np; p++) {
            int32_t cid = clbl[p];
            if (cid <= 0 || cid > nc) continue;
            int bi = cc_blk[cid - 1];
            if (bi < 0 || blk_had_skip[bi]) continue;
            int32_t aid = atom_id[p];
            if (aid > 0 && aid <= orig_n_atoms && a2_in_gutter[aid]
                && a2_promote_bi[aid] != bi && a2_detach_bi[aid] != bi) {
                blk_had_skip[bi] = 1u;
            }
        }
    }

    int any_stamped_blk = 0;
    for (int bi = 0; bi < n_blks; bi++) {
        if (n_atoms + 1 >= max_atoms) break;
        if (blk_had_skip[bi]) continue;
        int32_t aid_use = (int32_t)(++n_atoms);
        atom_kind[aid_use] = blk_kind[bi];
        blk_aid[bi] = aid_use;
        any_stamped_blk = 1;
    }
    if (a2_promote_bi && any_stamped_blk) {
        for (int a = 1; a <= orig_n_atoms; a++) {
            int bi = a2_promote_bi[a];
            if (bi < 0 || blk_aid[bi] <= 0) continue;
            kp_sbox_t ab = a2_cbox[a];
            if (ab.x0 < blk_box[bi].x0) blk_box[bi].x0 = ab.x0;
            if (ab.y0 < blk_box[bi].y0) blk_box[bi].y0 = ab.y0;
            if (ab.x1 > blk_box[bi].x1) blk_box[bi].x1 = ab.x1;
            if (ab.y1 > blk_box[bi].y1) blk_box[bi].y1 = ab.y1;
        }
    }
    if (any_stamped_blk) {
        for (size_t p = 0; p < np; p++) {
            int32_t old_aid = atom_id[p];
            if (a2_promote_bi && old_aid > 0 && old_aid <= orig_n_atoms && a2_promote_bi[old_aid] >= 0) {
                int pbi = a2_promote_bi[old_aid];
                if (blk_aid[pbi] > 0) { atom_id[p] = blk_aid[pbi]; continue; }
            }
            int32_t cid = clbl[p];
            if (cid <= 0 || cid > nc) continue;
            int bi = cc_blk[cid - 1];
            if (bi >= 0 && blk_aid[bi] > 0) atom_id[p] = blk_aid[bi];
        }
    }

    for (int bi = 0; bi < n_blks; bi++) {
        int32_t aid_use = blk_aid[bi];
        if (aid_use <= 0) continue;
        int rx0 = kp_max_i(0, blk_box[bi].x0 - 3), ry0 = kp_max_i(0, blk_box[bi].y0 - 3);
        int rx1 = kp_min_i(w, blk_box[bi].x1 + 3), ry1 = kp_min_i(h, blk_box[bi].y1 + 3);
        int rw = rx1 - rx0, rh = ry1 - ry0;
        uint8_t *halo = (uint8_t *)kp_calloc_n((size_t)rw, (size_t)rh);
        if (!halo) { free(blk_aid); free(blk_had_skip); free(a2_bi_buf); return -1; }
        for (int hpass = 0; hpass < 3; hpass++) {
            int any_h = 0;
            memset(halo, 0, (size_t)rw * (size_t)rh);
            for (int ly = 0; ly < rh; ly++) {
                int gy = ry0 + ly;
                size_t grow = (size_t)gy * (size_t)w;
                for (int lx = 0; lx < rw; lx++) {
                    int gx = rx0 + lx;
                    size_t gi = grow + (size_t)gx;
                    if (!ink[gi] || atom_id[gi] != 0) continue;
                    if (hpass > 0 && (crisp[gi] || in_panel[gi])) continue;
                    if (in_panel[gi]) {
                        int adj_paper = (gx > 0 && (is_dark ? (g_eff[gi - 1u] <= 65u) : (g_eff[gi - 1u] >= 190u)))
                                     || (gx + 1 < w && (is_dark ? (g_eff[gi + 1u] <= 65u) : (g_eff[gi + 1u] >= 190u)))
                                     || (gy > 0 && (is_dark ? (g_eff[gi - (size_t)w] <= 65u) : (g_eff[gi - (size_t)w] >= 190u)))
                                     || (gy + 1 < h && (is_dark ? (g_eff[gi + (size_t)w] <= 65u) : (g_eff[gi + (size_t)w] >= 190u)));
                        if (!adj_paper) continue;
                        int in_shaded_body = 0;
                        for (int by = gy - 1; by <= gy && !in_shaded_body; by++) {
                            if (by < 0 || by + 1 >= h) continue;
                            for (int bx = gx - 1; bx <= gx && !in_shaded_body; bx++) {
                                if (bx < 0 || bx + 1 >= w) continue;
                                int all_sh = 1, has_far = 0;
                                for (int qy = by; qy <= by + 1 && all_sh; qy++) {
                                    size_t qrow = (size_t)qy * (size_t)w;
                                    for (int qx = bx; qx <= bx + 1; qx++) {
                                        size_t qi = qrow + (size_t)qx;
                                        uint8_t qg = g_eff[qi];
                                        int q_sh = is_dark ? (qg > 65u) : (qg < 190u);
                                        if (!q_sh || atom_id[qi] != 0 || (!in_panel[qi] && !crisp[qi])) {
                                            all_sh = 0; break;
                                        }
                                        int q_near = 0;
                                        int qyn0 = kp_max_i(0, qy - 1), qyn1 = kp_min_i(h - 1, qy + 1);
                                        int qxn0 = kp_max_i(0, qx - 1), qxn1 = kp_min_i(w - 1, qx + 1);
                                        for (int ry = qyn0; ry <= qyn1 && !q_near; ry++) {
                                            size_t rrow = (size_t)ry * (size_t)w;
                                            for (int rx = qxn0; rx <= qxn1; rx++) {
                                                if (atom_id[rrow + (size_t)rx] == aid_use) { q_near = 1; break; }
                                            }
                                        }
                                        if (!q_near) has_far = 1;
                                    }
                                }
                                if (all_sh && has_far) in_shaded_body = 1;
                            }
                        }
                        if (in_shaded_body) continue;
                    }
                    int touch_other = 0, adj_aid = 0;
                    int yn0 = kp_max_i(0, gy - 1), yn1 = kp_min_i(h - 1, gy + 1);
                    int xn0 = kp_max_i(0, gx - 1), xn1 = kp_min_i(w - 1, gx + 1);
                    for (int ny = yn0; ny <= yn1; ny++) {
                        size_t nrow = (size_t)ny * (size_t)w;
                        for (int nx = xn0; nx <= xn1; nx++) {
                            size_t ni = nrow + (size_t)nx;
                            if (atom_id[ni] == aid_use) adj_aid = 1;
                            if (crisp[ni] && atom_id[ni] != aid_use) {
                                if (hpass > 0 || ny == gy || nx == gx) touch_other = 1;
                            }
                        }
                    }
                    if (adj_aid && !touch_other) {
                        halo[(size_t)ly * (size_t)rw + (size_t)lx] = 1u;
                        any_h = 1;
                    }
                }
            }
            if (!any_h) break;
            for (int ly = 0; ly < rh; ly++) {
                int32_t *ar = atom_id + (size_t)(ry0 + ly) * (size_t)w + (size_t)rx0;
                const uint8_t *hr = halo + (size_t)ly * (size_t)rw;
                for (int lx = 0; lx < rw; lx++) if (hr[lx]) ar[lx] = aid_use;
            }
        }
        free(halo);
    }

    free(blk_aid); free(blk_had_skip); free(a2_bi_buf);
    *io_n_atoms = n_atoms;
    return 0;
}

int kp_seg_contract_gutter_note_atoms(
    const uint8_t *g_eff, const uint8_t *ink, int is_dark, int w, int h, int rtl,
    const kp_spmask_t *p_arr, int K,
    int32_t *atom_id, uint8_t *atom_kind, int max_atoms, int *io_n_atoms,
    int32_t *scratch_i32, uint8_t *scratch_u8_a, uint8_t *scratch_u8_b
) {
    if (!g_eff || !ink || !p_arr || K < 2 || !atom_id || !atom_kind || !io_n_atoms
        || !scratch_i32 || !scratch_u8_a || !scratch_u8_b) return 0;
    size_t np = (size_t)w * (size_t)h;
    int n_atoms = *io_n_atoms;
    if (n_atoms + 2 >= max_atoms) return 0;

    uint8_t *in_panel = scratch_u8_a;
    uint8_t *crisp = scratch_u8_b;
    int orig_n_atoms = n_atoms;
    uint8_t *a2_in_gutter = NULL;
    int64_t *a2_crisp_tot = NULL;
    kp_sbox_t *a2_cbox = NULL;
    if (kp_gn_build_masks_and_a2(g_eff, is_dark, w, h, p_arr, K, atom_id, atom_kind,
                                 orig_n_atoms, in_panel, crisp,
                                 &a2_in_gutter, &a2_crisp_tot, &a2_cbox) != 0) {
        return -1;
    }

    int32_t *clbl = scratch_i32;
    int nc = 0;
    int *cbox = kp_seg_cc_label_dyn(crisp, w, h, clbl, 8192, 131072, &nc);
    if (!cbox) {
        free(a2_in_gutter); free(a2_crisp_tot); free(a2_cbox);
        return -1;
    }
    if (nc <= 0) {
        free(cbox); free(a2_in_gutter); free(a2_crisp_tot); free(a2_cbox);
        return 0;
    }

    uint8_t *cc_blocked = NULL;
    if (kp_gn_build_cc_blocked(clbl, atom_id, atom_kind, a2_in_gutter, orig_n_atoms, np, nc,
                               &cc_blocked) != 0) {
        free(cbox); free(a2_in_gutter); free(a2_crisp_tot); free(a2_cbox);
        return -1;
    }

    int ref_dim = kp_min_i(w, h);
    int min_ch = kp_max_i(5, kp_round_half_even_d(0.005 * (double)ref_dim));
    int max_ch = kp_max_i(28, kp_round_half_even_d(0.036 * (double)ref_dim));
    int max_cw = kp_max_i(36, kp_round_half_even_d(0.048 * (double)ref_dim));
    int solid_min_dim = kp_max_i(8, kp_round_half_even_d(0.010 * (double)ref_dim));

    kp_gn_cc_t *cands = NULL;
    int n_cand = 0;
    if (kp_gn_collect_cands(g_eff, crisp, in_panel, is_dark, w, h, clbl, cbox, nc,
                            cc_blocked, min_ch, max_ch, max_cw, solid_min_dim,
                            &cands, &n_cand) != 0) {
        free(cc_blocked); free(cbox); free(a2_in_gutter); free(a2_crisp_tot); free(a2_cbox);
        return -1;
    }
    if (n_cand < 1) {
        free(cands); free(cc_blocked); free(cbox); free(a2_in_gutter); free(a2_crisp_tot); free(a2_cbox);
        return 0;
    }

    uint8_t *is_cand_cc = (uint8_t *)kp_calloc_n((size_t)nc, 1u);
    if (!is_cand_cc) {
        free(cands); free(cc_blocked); free(cbox); free(a2_in_gutter); free(a2_crisp_tot); free(a2_cbox);
        return -1;
    }
    for (int i = 0; i < n_cand; i++) {
        int ci = (int)(cands[i].cid - 1);
        if (ci >= 0 && ci < nc) is_cand_cc[ci] = 1u;
    }
    uint32_t *pref_h = kp_gn_build_transverse_pref(crisp, clbl, is_cand_cc, nc, in_panel, w, h, 0);
    uint32_t *pref_v = kp_gn_build_transverse_pref(crisp, clbl, is_cand_cc, nc, in_panel, w, h, 1);
    if (!pref_h || !pref_v) {
        free(is_cand_cc); free(pref_h); free(pref_v); free(cands); free(cc_blocked); free(cbox);
        free(a2_in_gutter); free(a2_crisp_tot); free(a2_cbox);
        return -1;
    }

    kp_gn_cell_t *cells = NULL;
    int n_cells = 0;
    int *cand_next = NULL;
    int n_blks = 0;
    kp_sbox_t *blk_box = NULL;
    uint8_t *blk_kind = NULL;
    int *cc_blk = NULL;
    int oom = 0;

    if (kp_gn_consolidate_2d_cells(cands, n_cand, clbl, pref_h, pref_v, w, h, max_ch,
                                   &cells, &n_cells, &cand_next) != 0) {
        oom = 1;
    }
    if (!oom && n_cells > 0) {
        if (kp_gn_group_and_arbitrate(
                g_eff, crisp, in_panel, is_dark, w, h, rtl, min_ch, max_ch, solid_min_dim,
                clbl, cbox, nc, cc_blocked, is_cand_cc, pref_h, pref_v, cands, cand_next,
                cells, n_cells, &n_blks, &blk_box, &blk_kind, &cc_blk) != 0) {
            oom = 1;
        }
    }
    free(is_cand_cc);
    free(cells); free(cand_next); free(pref_h); free(pref_v); free(cands); free(cc_blocked);

    if (!oom && n_blks > 0) {
        if (kp_gn_stamp_note_blocks(
                g_eff, ink, crisp, in_panel, is_dark, w, h, max_ch, solid_min_dim,
                p_arr, K, clbl, cbox, nc, n_blks, blk_box, blk_kind, cc_blk,
                a2_in_gutter, a2_crisp_tot, a2_cbox, orig_n_atoms,
                atom_id, atom_kind, max_atoms, &n_atoms) != 0) {
            oom = 1;
        }
    }
    free(blk_box); free(blk_kind); free(cc_blk);
    free(cbox); free(a2_in_gutter); free(a2_crisp_tot); free(a2_cbox);
    if (oom) return -1;
    *io_n_atoms = n_atoms;
    return 0;
}
