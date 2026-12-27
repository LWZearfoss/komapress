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

