/* =========================================================================
 * Komapress L3b: Drawn Frame-Wall Snapping & Enclosed Cavity Completion
 *
 * Detects exact drawn frame borders (distinguishing 1-2px narrow gutters from
 * concentric double-line borders via planar bridge topology), enforces
 * Jordan-curve non-penetration & 2.5D 3/4-wall inset precedence, and completes
 * enclosed drawn-frame cavities via symmetric border-ink wavefront propagation.
 * ========================================================================= */

#include "kp_seg_internal.h"

/* Exact-D1 planar-topology concentric double-border bridge check:
 * returns 1 iff drawn frame ink continues UNBROKEN along the outer border `wp` from `span_lo` or
 * `span_hi` to a solid perpendicular bridge across `[best_wp .. wp]` that terminates on the outer
 * side (distinguishes a genuine concentric double-line border from both an unrelated panel across
 * an empty horizontal gutter AND a wide top/bottom panel whose border continues past `wp`!). */
static int kp_seg_wall_has_double_bridge(
    const uint8_t *g_eff, int is_dark, int w, int h,
    int is_vert, int best_wp, int wp, int span_lo, int span_hi
) {
    int p_lo = kp_min_i(best_wp, wp), p_hi = kp_max_i(best_wp, wp);
    if (p_hi - p_lo > 14 || p_hi <= p_lo + 1) return 0;
    int s_lim = is_vert ? h : w;
    int lim = is_vert ? w : h;
    if (p_lo < 0 || p_hi >= lim) return 0;
    int out_s = (wp > best_wp) ? 1 : -1;
    int ends_hit = 0;
    for (int bi = 0; bi < 2; bi++) {
        int found = 0;
        /* Check inward [span_lo..span_lo+6) or [span_hi-6..span_hi), then walk strictly outward
         * along unbroken outer-wall ink (stops immediately at any empty horizontal/vertical gutter!). */
        int in_s0 = (bi == 0) ? kp_max_i(0, span_lo) : kp_max_i(0, span_hi - 6);
        int in_s1 = (bi == 0) ? kp_min_i(s_lim, span_lo + 6) : kp_min_i(s_lim, span_hi);
        for (int s = in_s0; s < in_s1 && !found; s++) {
            int solid = 1;
            for (int p = p_lo; p <= p_hi; p++) {
                size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)p)
                                     : ((size_t)p * (size_t)w + (size_t)s);
                uint8_t v = g_eff[idx];
                if (!(is_dark ? (v > 110u) : (v < 145u))) { solid = 0; break; }
            }
            if (solid) {
                int term_out = 0;
                for (int st = 1; st <= 5; st++) {
                    int cp = wp + st * out_s;
                    if (cp < 0 || cp >= lim) { term_out = 1; break; }
                    size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                         : ((size_t)cp * (size_t)w + (size_t)s);
                    uint8_t v = g_eff[idx];
                    if (!(is_dark ? (v > 110u) : (v < 145u))) { term_out = 1; break; }
                }
                int term_end = 0;
                int step_s0 = (bi == 0) ? -1 : 1;
                for (int st = 1; st <= 10; st++) {
                    int cs = s + st * step_s0;
                    if (cs < 0 || cs >= s_lim) { term_end = 1; break; }
                    int any_wp = 0;
                    for (int k = 0; k <= 1; k++) {
                        int cp = wp - k * out_s;
                        if (cp < p_lo || cp > p_hi) continue;
                        size_t idx = is_vert ? ((size_t)cs * (size_t)w + (size_t)cp)
                                             : ((size_t)cp * (size_t)w + (size_t)cs);
                        uint8_t v = g_eff[idx];
                        if (is_dark ? (v > 110u) : (v < 145u)) { any_wp = 1; break; }
                    }
                    if (!any_wp) { term_end = 1; break; }
                }
                if (term_out && term_end) found = 1;
            }
        }
        int step_s = (bi == 0) ? -1 : 1;
        int start_s = (bi == 0) ? (span_lo - 1) : span_hi;
        for (int off = 0; off < 16 && !found; off++) {
            int s = start_s + off * step_s;
            if (s < 0 || s >= s_lim) break;
            /* Require unbroken drawn ink along the outer wall `wp` (within 1px inward) to cross! */
            int wp_ink = 0;
            for (int k = 0; k <= 1; k++) {
                int cp = wp - k * out_s;
                if (cp < p_lo || cp > p_hi) continue;
                size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                     : ((size_t)cp * (size_t)w + (size_t)s);
                uint8_t v = g_eff[idx];
                if (is_dark ? (v > 110u) : (v < 145u)) { wp_ink = 1; break; }
            }
            if (!wp_ink) break;
            int solid = 1;
            for (int p = p_lo; p <= p_hi; p++) {
                size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)p)
                                     : ((size_t)p * (size_t)w + (size_t)s);
                uint8_t v = g_eff[idx];
                if (!(is_dark ? (v > 110u) : (v < 145u))) { solid = 0; break; }
            }
            if (solid) {
                int term_out = 0;
                for (int st = 1; st <= 5; st++) {
                    int cp = wp + st * out_s;
                    if (cp < 0 || cp >= lim) { term_out = 1; break; }
                    size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                         : ((size_t)cp * (size_t)w + (size_t)s);
                    uint8_t v = g_eff[idx];
                    if (!(is_dark ? (v > 110u) : (v < 145u))) { term_out = 1; break; }
                }
                /* Genuine concentric double-border corner is an L-corner (`wp` stops past `s`),
                 * NOT a staggered 3-panel T-junction where `wp` runs unbroken into another panel! */
                int term_end = 0;
                for (int st = 1; st <= 10; st++) {
                    int cs = s + st * step_s;
                    if (cs < 0 || cs >= s_lim) { term_end = 1; break; }
                    int any_wp = 0;
                    for (int k = 0; k <= 1; k++) {
                        int cp = wp - k * out_s;
                        if (cp < p_lo || cp > p_hi) continue;
                        size_t idx = is_vert ? ((size_t)cs * (size_t)w + (size_t)cp)
                                             : ((size_t)cp * (size_t)w + (size_t)cs);
                        uint8_t v = g_eff[idx];
                        if (is_dark ? (v > 110u) : (v < 145u)) { any_wp = 1; break; }
                    }
                    if (!any_wp) { term_end = 1; break; }
                }
                if (term_out && term_end) found = 1;
            }
        }
        ends_hit += found;
    }
    return (ends_hit >= 1);
}

/* Exact-D1 Jordan-curve inward perpendicular corner count (0, 1, or 2):
 * checks whether drawn perpendicular frame strokes extend continuously inward (`-out_s`) from
 * `wp_face` at the low and/or high endpoints of a candidate wall (separates framed panels from
 * borderless panels that snapped onto the back face of a framed neighbor's border!). */
static int kp_seg_wall_inward_corners(
    const uint8_t *g_eff, int is_dark, int w, int h,
    int is_vert, int out_s, int wp_face, int w_lo, int w_hi
) {
    int lim = is_vert ? w : h;
    int s_lim = is_vert ? h : w;
    int bands[2][2] = {
        { kp_max_i(0, w_lo - 2), kp_min_i(s_lim, w_lo + 6) },
        { kp_max_i(0, w_hi - 6), kp_min_i(s_lim, w_hi + 2) }
    };
    int hits = 0;
    for (int bi = 0; bi < 2; bi++) {
        int ok = 0;
        for (int s = bands[bi][0]; s < bands[bi][1] && !ok; s++) {
            int run = 0;
            for (int st = 0; st <= 12; st++) {
                int cp = wp_face - st * out_s;
                if (cp < 0 || cp >= lim) break;
                size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                     : ((size_t)cp * (size_t)w + (size_t)s);
                uint8_t v = g_eff[idx];
                int ok_v = (st <= 1) ? (is_dark ? (v > 110u) : (v < 145u))
                                     : (is_dark ? (v > 180u) : (v < 75u));
                if (ok_v) run++;
                else break;
            }
            if (run >= 10) ok = 1;
        }
        hits += ok;
    }
    return hits;
}

void kp_seg_snap_drawn_frame_walls(
    const uint8_t *g_eff, int is_dark, int w, int h,
    kp_spmask_t *p_arr, int K, const int32_t *atom_id,
    const uint8_t *is_inset,
    int wall_pos[KP_SEG_MAX_PANELS][4],
    int wall_lo[KP_SEG_MAX_PANELS][4],
    int wall_hi[KP_SEG_MAX_PANELS][4],
    int wall_thick[KP_SEG_MAX_PANELS][4],
    uint8_t inset_act[KP_SEG_MAX_PANELS],
    int32_t *scratch_i32
) {
    memset(inset_act, 0, (size_t)KP_SEG_MAX_PANELS);
    uint8_t has_host[KP_SEG_MAX_PANELS];
    uint32_t non_host_mask[KP_SEG_MAX_PANELS];
    memset(has_host, 0, sizeof(has_host));
    for (int k = 0; k < K; k++) {
        for (int s = 0; s < 4; s++) {
            wall_pos[k][s] = -1;
            wall_lo[k][s] = 0;
            wall_hi[k][s] = 0;
            wall_thick[k][s] = 4;
        }
        kp_sbox_t bk = p_arr[k].box;
        int64_t ba_k = kp_max_i64(1, (int64_t)(bk.x1 - bk.x0) * (int64_t)(bk.y1 - bk.y0));
        uint32_t nhm = 0u;
        for (int m = 0; m < K; m++) {
            if (m == k) continue;
            int host = (is_inset && is_inset[k * KP_SEG_MAX_PANELS + m]) ? 1 : 0;
            if (!host && p_arr[k].area * 100LL < 55LL * p_arr[m].area) {
                kp_sbox_t bm = p_arr[m].box;
                int ix0 = kp_max_i(bk.x0, bm.x0), iy0 = kp_max_i(bk.y0, bm.y0);
                int ix1 = kp_min_i(bk.x1, bm.x1), iy1 = kp_min_i(bk.y1, bm.y1);
                if (ix1 - ix0 > 24 && iy1 - iy0 > 24) {
                    int64_t ov = (int64_t)(ix1 - ix0) * (int64_t)(iy1 - iy0);
                    if (ov * 100LL >= 30LL * ba_k) host = 1;
                }
            }
            if (host) has_host[k] = 1u;
            else nhm |= (1u << (unsigned)m);
        }
        non_host_mask[k] = nhm;
    }

    size_t np = (size_t)w * (size_t)h;
    uint32_t *pm_bits = (uint32_t *)scratch_i32;
    if (pm_bits) {
        memset(pm_bits, 0, np * sizeof(uint32_t));
        for (int m = 0; m < K; m++) {
            uint32_t bit = 1u << (unsigned)m;
            const uint8_t *pm_m = p_arr[m].pm;
            kp_sbox_t bm = p_arr[m].box;
            int my0 = kp_max_i(0, bm.y0), my1 = kp_min_i(h, bm.y1);
            int mx0 = kp_max_i(0, bm.x0), mx1 = kp_min_i(w, bm.x1);
            for (int y = my0; y < my1; y++) {
                const uint8_t *sr = pm_m + (size_t)y * (size_t)w;
                uint32_t *dr = pm_bits + (size_t)y * (size_t)w;
                for (int x = mx0; x < mx1; x++) {
                    if (sr[x] >= 128u) dr[x] |= bit;
                }
            }
        }
    }

    /* Compute exact-D1 inset-excluded 10%-trimmed body boxes `trim_box[k]` and per-panel
     * inset occlusion bitmask `inset_occ_mask[k]` so narrow corner bulges (<=10% of span)
     * or foreground insets sitting across a host's border never hide the host's drawn walls! */
    kp_sbox_t trim_box[KP_SEG_MAX_PANELS];
    uint32_t inset_occ_mask[KP_SEG_MAX_PANELS];
    for (int k = 0; k < K; k++) { trim_box[k] = p_arr[k].box; inset_occ_mask[k] = 0u; }
    if (pm_bits) {
        int max_dim = kp_max_i(w, h);
        int *ehist = (int *)kp_malloc_n((size_t)max_dim * 2u, sizeof(int));
        int *cy0_arr = (int *)kp_malloc_n((size_t)w, sizeof(int));
        int *cy1_arr = (int *)kp_malloc_n((size_t)w, sizeof(int));
        int *act_x = (int *)kp_malloc_n((size_t)w, sizeof(int));
        if (ehist && cy0_arr && cy1_arr && act_x) {
            int *h_lo = ehist;
            int *h_hi = ehist + max_dim;
            for (int k = 0; k < K; k++) {
                kp_sbox_t bk = p_arr[k].box;
                int bx0 = kp_max_i(0, bk.x0), bx1 = kp_min_i(w, bk.x1);
                int by0 = kp_max_i(0, bk.y0), by1 = kp_min_i(h, bk.y1);
                if (bx1 - bx0 < 48 || by1 - by0 < 48) continue;
                uint32_t bit_k = 1u << (unsigned)k;
                uint32_t ins_k = 0u;
                for (int a = 0; a < K; a++) {
                    if (a == k) continue;
                    int is_sub = (is_inset && is_inset[a * KP_SEG_MAX_PANELS + k]) ? 1 : 0;
                    if (!is_sub && p_arr[a].area * 100LL < 55LL * p_arr[k].area && has_host[a]) {
                        kp_sbox_t ba = p_arr[a].box;
                        int ix0 = kp_max_i(bx0, ba.x0), iy0 = kp_max_i(by0, ba.y0);
                        int ix1 = kp_min_i(bx1, ba.x1), iy1 = kp_min_i(by1, ba.y1);
                        if (ix1 - ix0 > 24 && iy1 - iy0 > 24) {
                            int64_t ov = (int64_t)(ix1 - ix0) * (int64_t)(iy1 - iy0);
                            int64_t a_ba = kp_max_i64(1, (int64_t)(ba.x1 - ba.x0) * (int64_t)(ba.y1 - ba.y0));
                            if (ov * 100LL >= 30LL * a_ba) is_sub = 1;
                        }
                    }
                    if (is_sub) ins_k |= (1u << (unsigned)a);
                }
                inset_occ_mask[k] = ins_k;
                memset(h_lo + bx0, 0, (size_t)(bx1 - bx0) * sizeof(int));
                memset(h_hi + bx0, 0, (size_t)(bx1 - bx0) * sizeof(int));
                /* Fast exact boundary scan: find per-row [rx0, rx1] from both ends, then
                 * top-down cy0 and bottom-up cy1 via shrinking active-column frontier! */
                int nr = 0;
                for (int y = by0; y < by1; y++) {
                    const uint32_t *pr = pm_bits + (size_t)y * (size_t)w;
                    int rx0 = w;
                    for (int x = bx0; x < bx1; x++) {
                        uint32_t m = pr[x];
                        if ((m & bit_k) && !(m & ins_k)) { rx0 = x; break; }
                    }
                    if (rx0 < w) {
                        int rx1 = rx0;
                        for (int x = bx1 - 1; x > rx0; x--) {
                            uint32_t m = pr[x];
                            if ((m & bit_k) && !(m & ins_k)) { rx1 = x; break; }
                        }
                        h_lo[rx0]++;
                        h_hi[rx1]++;
                        nr++;
                    }
                }
                int act_n = 0;
                for (int x = bx0; x < bx1; x++) {
                    cy0_arr[x] = h;
                    cy1_arr[x] = -1;
                    act_x[act_n++] = x;
                }
                for (int y = by0; y < by1 && act_n > 0; y++) {
                    const uint32_t *pr = pm_bits + (size_t)y * (size_t)w;
                    int next_n = 0;
                    for (int ai = 0; ai < act_n; ai++) {
                        int x = act_x[ai];
                        uint32_t m = pr[x];
                        if ((m & bit_k) && !(m & ins_k)) cy0_arr[x] = y;
                        else act_x[next_n++] = x;
                    }
                    act_n = next_n;
                }
                act_n = 0;
                for (int x = bx0; x < bx1; x++) {
                    if (cy0_arr[x] < h) act_x[act_n++] = x;
                }
                for (int y = by1 - 1; y >= by0 && act_n > 0; y--) {
                    const uint32_t *pr = pm_bits + (size_t)y * (size_t)w;
                    int next_n = 0;
                    for (int ai = 0; ai < act_n; ai++) {
                        int x = act_x[ai];
                        uint32_t m = pr[x];
                        if ((m & bit_k) && !(m & ins_k)) cy1_arr[x] = y;
                        else act_x[next_n++] = x;
                    }
                    act_n = next_n;
                }
                int nx0 = bx0, nx1 = bx1;
                if (nr >= 32) {
                    int tr = (nr * 10) / 100;
                    int acc = 0;
                    for (int x = bx0; x < bx1; x++) { acc += h_lo[x]; if (acc > tr) { nx0 = x; break; } }
                    acc = 0;
                    for (int x = bx1 - 1; x >= bx0; x--) { acc += h_hi[x]; if (acc > tr) { nx1 = x + 1; break; } }
                }
                memset(h_lo + by0, 0, (size_t)(by1 - by0) * sizeof(int));
                memset(h_hi + by0, 0, (size_t)(by1 - by0) * sizeof(int));
                int nc = 0;
                for (int x = bx0; x < bx1; x++) {
                    if (cy1_arr[x] >= cy0_arr[x]) {
                        h_lo[cy0_arr[x]]++;
                        h_hi[cy1_arr[x]]++;
                        nc++;
                    }
                }
                int ny0 = by0, ny1 = by1;
                if (nc >= 32) {
                    int tc = (nc * 10) / 100;
                    int acc = 0;
                    for (int y = by0; y < by1; y++) { acc += h_lo[y]; if (acc > tc) { ny0 = y; break; } }
                    acc = 0;
                    for (int y = by1 - 1; y >= by0; y--) { acc += h_hi[y]; if (acc > tc) { ny1 = y + 1; break; } }
                }
                if (nx1 - nx0 >= 48 && ny1 - ny0 >= 48) {
                    trim_box[k] = kp_sbox_mk(nx0, ny0, nx1, ny1);
                }
            }
        }
        free(ehist); free(cy0_arr); free(cy1_arr); free(act_x);
    }

    uint8_t blocked_by_other[KP_SEG_MAX_PANELS][4];
    uint8_t blocked_near_edge[KP_SEG_MAX_PANELS][4];
    uint8_t wall_is_thin[KP_SEG_MAX_PANELS][4];
    uint8_t corner_locked[KP_SEG_MAX_PANELS][4];
    int wall_pos_r0[KP_SEG_MAX_PANELS][4];
    int wall_lo_r0[KP_SEG_MAX_PANELS][4];
    int wall_hi_r0[KP_SEG_MAX_PANELS][4];
    int wall_thick_r0[KP_SEG_MAX_PANELS][4];
    uint8_t wall_is_thin_r0[KP_SEG_MAX_PANELS][4];
    memset(blocked_by_other, 0, sizeof(blocked_by_other));
    memset(blocked_near_edge, 0, sizeof(blocked_near_edge));
    memset(wall_is_thin, 0, sizeof(wall_is_thin));
    memset(corner_locked, 0, sizeof(corner_locked));
    for (int k = 0; k < K; k++) {
        for (int s = 0; s < 4; s++) {
            wall_pos_r0[k][s] = -1;
            wall_lo_r0[k][s] = 0;
            wall_hi_r0[k][s] = 0;
            wall_thick_r0[k][s] = 4;
            wall_is_thin_r0[k][s] = 0u;
        }
    }
    uint32_t *pm_bits_cur = pm_bits;
    uint32_t *pm_bits_r2 = NULL;

    for (int jround = 0; jround < 2; jround++) {
        if (jround == 1) {
            for (int k = 0; k < K; k++) {
                for (int s = 0; s < 4; s++) {
                    wall_pos_r0[k][s] = wall_pos[k][s];
                    wall_lo_r0[k][s] = wall_lo[k][s];
                    wall_hi_r0[k][s] = wall_hi[k][s];
                    wall_thick_r0[k][s] = wall_thick[k][s];
                    wall_is_thin_r0[k][s] = wall_is_thin[k][s];
                }
            }
            int any_retry = 0;
            for (int k = 0; k < K && !any_retry; k++) {
                for (int s = 0; s < 4; s++) {
                    if (blocked_by_other[k][s]) { any_retry = 1; break; }
                }
            }
            if (!any_retry || !pm_bits) break;
            pm_bits_r2 = (uint32_t *)kp_malloc_n(np, sizeof(uint32_t));
            if (!pm_bits_r2) break;
            memcpy(pm_bits_r2, pm_bits, np * sizeof(uint32_t));
            /* Clear each panel's exterior bulge bit in `pm_bits_r2` for Round-0 walls whose outer
             * edge was NOT itself blocked (`!blocked_near_edge`) and whose existing perpendicular
             * drawn frame borders do NOT all continue unbroken past `wp` across `off = 1..7`
             * (an interior arch/pillar line strictly inside a panel's continuing frame borders is
             * never an exterior bulge edge, while a wall whose 2 perpendicular borders BOTH stop
             * cleanly at `wp` is certified as a true outer corner and locked against Round-1 jump!). */
            for (int k = 0; k < K; k++) {
                uint32_t clr = ~(1u << (unsigned)k);
                for (int side = 0; side < 4; side++) {
                    int wp = wall_pos[k][side];
                    if (wp < 0 || blocked_near_edge[k][side]) continue;
                    int is_v = (side < 2), out_s = (side == 0 || side == 2) ? -1 : 1;
                    int lim = is_v ? w : h, s_lim = is_v ? h : w;
                    int n_perp = 0, perp_cont = 0;
                    int ps0 = is_v ? 2 : 0;
                    for (int psi = 0; psi < 2; psi++) {
                        int ps = ps0 + psi;
                        int pw = wall_pos[k][ps];
                        if (pw < 0) continue;
                        n_perp++;
                        int p_out = (ps == 0 || ps == 2) ? -1 : 1;
                        int p_th = kp_clamp_i(wall_thick[k][ps], 3, 6);
                        int cont_ok = 1;
                        for (int off = 1; off <= 7 && cont_ok; off++) {
                            int cp = wp + off * out_s;
                            if (cp < 0 || cp >= lim) { cont_ok = 0; break; }
                            int has_i = 0;
                            for (int tw_i = 0; tw_i <= p_th && !has_i; tw_i++) {
                                int pt = pw - tw_i * p_out;
                                if (pt < 0 || pt >= s_lim) break;
                                size_t idx = is_v ? ((size_t)pt * (size_t)w + (size_t)cp)
                                                  : ((size_t)cp * (size_t)w + (size_t)pt);
                                uint8_t vt = g_eff[idx];
                                if (is_dark ? (vt > 110u) : (vt < 145u)) has_i = 1;
                            }
                            if (!has_i) cont_ok = 0;
                        }
                        if (cont_ok) perp_cont++;
                    }
                    if (blocked_by_other[k][side] && n_perp > 0 && perp_cont == n_perp) {
                        continue;
                    }
                    if (n_perp == 2 && perp_cont == 0) {
                        corner_locked[k][side] = 1u;
                    }
                    int c_lo = kp_max_i(0, wall_lo[k][side] - 8);
                    int c_hi = kp_min_i(s_lim, wall_hi[k][side] + 8);
                    int b_lo = is_v ? p_arr[k].box.x0 : p_arr[k].box.y0;
                    int b_hi = is_v ? p_arr[k].box.x1 : p_arr[k].box.y1;
                    for (int s = c_lo; s < c_hi; s++) {
                        int in_span = (s >= wall_lo[k][side] && s < wall_hi[k][side]);
                        if (in_span && !kp_seg_wall_closed_at(g_eff, is_dark, w, h, is_v, out_s, wp, s, wall_thick[k][side])) {
                            continue;
                        }
                        for (int off = 2; ; off++) {
                            int cp = wp + off * out_s;
                            if (out_s < 0 ? (cp < b_lo) : (cp >= b_hi)) break;
                            if (cp < 0 || cp >= lim) break;
                            size_t idx = is_v ? ((size_t)s * (size_t)w + (size_t)cp)
                                              : ((size_t)cp * (size_t)w + (size_t)s);
                            if (atom_id && atom_id[idx] != 0) continue;
                            pm_bits_r2[idx] &= clr;
                        }
                    }
                }
            }
            pm_bits_cur = pm_bits_r2;
        }

        for (int k = 0; k < K; k++) {
            kp_sbox_t b = trim_box[k];
            uint32_t nh_k = non_host_mask[k];
            uint32_t ins_occ_k = inset_occ_mask[k];
            int k_is_inset_cand = (has_host[k] != 0u);
            for (int side = 0; side < 4; side++) {
                if (jround == 1 && (!blocked_by_other[k][side] || corner_locked[k][side])) continue;
                int is_vert = (side < 2);
                int out_s = (side == 0 || side == 2) ? -1 : 1;
                int lim = is_vert ? w : h;
                int s_lim = is_vert ? h : w;
                int opp_span = is_vert ? (b.x1 - b.x0) : (b.y1 - b.y0);
                int e0 = (side == 0) ? b.x0 : ((side == 1) ? (b.x1 - 1) : ((side == 2) ? b.y0 : (b.y1 - 1)));
                int span_lo = is_vert ? b.y0 : b.x0;
                int span_hi = is_vert ? b.y1 : b.x1;
                int span = span_hi - span_lo;
                if (span < 64) continue;
                int trim = (span * 8) / 100;
                int s0 = span_lo + trim, s1 = span_hi - trim;
                if (s1 - s0 < 48) continue;

                int max_in = kp_clamp_i((opp_span * 16) / 100, 16, 80);
                int best_wp = -1, best_wt = 4, best_di_pct = 0, best_is_thin = 0, best_was_dbl = 0;
                int empty_after = 0;
                int crossed_empty = 0;
                int out_empty = 0;
                const uint8_t *pm_k = p_arr[k].pm;
                size_t step_s = is_vert ? (size_t)w : 1u;
                /* Two-stage exact 0-ULP direct-ink + 3-px ink_ok gate: every wall predicate requires
                 * `non_atom >= 40 && direct_ink >= 15% && ink_ok >= 85%`. Pre-count ONLY
                 * (non_atom, direct_ink, ink_ok) from `g_eff` in a streaming pass (rejects 100% of
                 * interior halftone slices where ink_ok == 50% < 85% without touching pm_k/pm_bits!) */
                int v_non_atom[100], v_direct_ink[100], v_ink_ok[100];
                int use_vpre = is_vert;
                if (use_vpre) {
                    int n_sl = max_in + 17;
                    memset(v_non_atom, 0, (size_t)n_sl * sizeof(int));
                    memset(v_direct_ink, 0, (size_t)n_sl * sizeof(int));
                    memset(v_ink_ok, 0, (size_t)n_sl * sizeof(int));
                    int x_lo = lim, x_hi = -1;
                    for (int d = -max_in; d <= 16; d++) {
                        int wp = e0 + d * out_s;
                        if (wp >= 2 && wp <= lim - 3) {
                            if (wp < x_lo) x_lo = wp;
                            if (wp > x_hi) x_hi = wp;
                        }
                    }
                    if (x_hi >= x_lo) {
                        int x_cnt = x_hi - x_lo + 1;
                        int cnt_na[100], cnt_di[100], cnt_io[100];
                        memset(cnt_na, 0, (size_t)x_cnt * sizeof(int));
                        memset(cnt_di, 0, (size_t)x_cnt * sizeof(int));
                        memset(cnt_io, 0, (size_t)x_cnt * sizeof(int));
                        int has_skip = (atom_id != NULL) || (pm_bits_cur != NULL && ins_occ_k != 0u);
                        int o1 = -out_s, o2 = -2 * out_s;
                        if (!has_skip) {
                            int span_n = s1 - s0;
                            for (int i = 0; i < x_cnt; i++) cnt_na[i] = span_n;
                            if (is_dark) {
                                for (int s = s0; s < s1; s++) {
                                    const uint8_t *gr = g_eff + (size_t)s * (size_t)w + (size_t)x_lo;
                                    for (int i = 0; i < x_cnt; i++) {
                                        int c0 = (gr[i] > 110u);
                                        cnt_di[i] += c0;
                                        cnt_io[i] += (c0 | (gr[i + o1] > 110u) | (gr[i + o2] > 110u));
                                    }
                                }
                            } else {
                                for (int s = s0; s < s1; s++) {
                                    const uint8_t *gr = g_eff + (size_t)s * (size_t)w + (size_t)x_lo;
                                    for (int i = 0; i < x_cnt; i++) {
                                        int c0 = (gr[i] < 145u);
                                        cnt_di[i] += c0;
                                        cnt_io[i] += (c0 | (gr[i + o1] < 145u) | (gr[i + o2] < 145u));
                                    }
                                }
                            }
                        } else {
                            for (int s = s0; s < s1; s++) {
                                size_t row = (size_t)s * (size_t)w + (size_t)x_lo;
                                const uint8_t *gr = g_eff + row;
                                const int32_t *ar = atom_id ? (atom_id + row) : NULL;
                                const uint32_t *br = (pm_bits_cur && ins_occ_k) ? (pm_bits_cur + row) : NULL;
                                for (int i = 0; i < x_cnt; i++) {
                                    if ((ar && ar[i] != 0) || (br && (br[i] & ins_occ_k))) continue;
                                    cnt_na[i]++;
                                    if (is_dark) {
                                        int c0 = (gr[i] > 110u);
                                        cnt_di[i] += c0;
                                        cnt_io[i] += (c0 | (gr[i + o1] > 110u) | (gr[i + o2] > 110u));
                                    } else {
                                        int c0 = (gr[i] < 145u);
                                        cnt_di[i] += c0;
                                        cnt_io[i] += (c0 | (gr[i + o1] < 145u) | (gr[i + o2] < 145u));
                                    }
                                }
                            }
                        }
                        for (int d = -max_in; d <= 16; d++) {
                            int wp = e0 + d * out_s;
                            if (wp >= x_lo && wp <= x_hi) {
                                int di = d + max_in;
                                v_non_atom[di] = cnt_na[wp - x_lo];
                                v_direct_ink[di] = cnt_di[wp - x_lo];
                                v_ink_ok[di] = cnt_io[wp - x_lo];
                            }
                        }
                    }
                }
                for (int d = -max_in; d <= 16; d++) {
                    int wp = e0 + d * out_s;
                    if (wp < 2 || wp > lim - 3) continue;
                    int non_atom = 0, ink_ok = 0, thin_ok = 0, gap_ok = 0, direct_ink = 0;
                    int other_own = 0, other_p1 = 0, other_beyond = 0, own_beyond = 0, own_at_wp = 0;
                    int64_t th_sum = 0, th_cnt = 0;
                    size_t base_wp = is_vert ? (size_t)wp : ((size_t)wp * (size_t)w);
                    int p_in1 = kp_clamp_i(wp - out_s, 0, lim - 1);
                    int p_in2 = kp_clamp_i(wp - 2 * out_s, 0, lim - 1);
                    size_t base_in1 = is_vert ? (size_t)p_in1 : ((size_t)p_in1 * (size_t)w);
                    size_t base_in2 = is_vert ? (size_t)p_in2 : ((size_t)p_in2 * (size_t)w);
                    if (use_vpre) {
                        int di = d + max_in;
                        non_atom = v_non_atom[di];
                        direct_ink = v_direct_ink[di];
                        ink_ok = v_ink_ok[di];
                    } else {
                        const uint8_t *gr = g_eff + base_wp;
                        const uint8_t *gi1 = g_eff + base_in1;
                        const uint8_t *gi2 = g_eff + base_in2;
                        if (!atom_id && (!pm_bits_cur || !ins_occ_k)) {
                            non_atom = s1 - s0;
                            if (is_dark) {
                                for (int s = s0; s < s1; s++) {
                                    int c0 = (gr[s] > 110u);
                                    direct_ink += c0;
                                    ink_ok += (c0 | (gi1[s] > 110u) | (gi2[s] > 110u));
                                }
                            } else {
                                for (int s = s0; s < s1; s++) {
                                    int c0 = (gr[s] < 145u);
                                    direct_ink += c0;
                                    ink_ok += (c0 | (gi1[s] < 145u) | (gi2[s] < 145u));
                                }
                            }
                        } else {
                            const int32_t *ar = atom_id ? (atom_id + base_wp) : NULL;
                            const uint32_t *br = (pm_bits_cur && ins_occ_k) ? (pm_bits_cur + base_wp) : NULL;
                            for (int s = s0; s < s1; s++) {
                                if ((ar && ar[s] != 0) || (br && (br[s] & ins_occ_k))) continue;
                                non_atom++;
                                if (is_dark) {
                                    int c0 = (gr[s] > 110u);
                                    direct_ink += c0;
                                    ink_ok += (c0 | (gi1[s] > 110u) | (gi2[s] > 110u));
                                } else {
                                    int c0 = (gr[s] < 145u);
                                    direct_ink += c0;
                                    ink_ok += (c0 | (gi1[s] < 145u) | (gi2[s] < 145u));
                                }
                            }
                        }
                    }
                    if (d >= 0 && best_wp < 0 && non_atom > 0 && direct_ink * 100 < 15 * non_atom) {
                        out_empty++;
                    }
                    if (best_wp >= 0) {
                        if (non_atom > 0 && direct_ink * 100 < 15 * non_atom) {
                            empty_after++;
                            if (empty_after >= 16 && d >= 0) break;
                            if (empty_after >= 1) crossed_empty = 1;
                        } else {
                            empty_after = 0;
                        }
                    }
                    if (non_atom < 40 || direct_ink * 100 < 15 * non_atom || ink_ok * 100 < 85 * non_atom) continue;
                    int p_b3 = kp_clamp_i(wp + 3 * out_s, 0, lim - 1);
                    int p_ex1 = wp + out_s, p_ex2 = wp + 2 * out_s;
                    size_t base_b3 = is_vert ? (size_t)p_b3 : ((size_t)p_b3 * (size_t)w);
                    size_t base_ex1 = is_vert ? (size_t)p_ex1 : ((size_t)p_ex1 * (size_t)w);
                    size_t base_ex2 = is_vert ? (size_t)p_ex2 : ((size_t)p_ex2 * (size_t)w);
                    {
                        size_t off_s = (size_t)s0 * step_s;
                        for (int s = s0; s < s1; s++, off_s += step_s) {
                            size_t idx = base_wp + off_s;
                            if ((atom_id && atom_id[idx] != 0)
                                || (pm_bits_cur && ins_occ_k && (pm_bits_cur[idx] & ins_occ_k))) continue;
                            if (pm_k[idx] >= 128u) own_at_wp++;
                            size_t ib3 = base_b3 + off_s;
                            if (pm_k[ib3] >= 128u) own_beyond++;
                            if (pm_bits_cur) {
                                if (pm_bits_cur[idx] & nh_k) other_own++;
                                if (pm_bits_cur[base_ex1 + off_s] & nh_k) other_p1++;
                                if (pm_bits_cur[ib3] & nh_k) other_beyond++;
                            } else {
                                for (int m = 0; m < K; m++) {
                                    if ((nh_k & (1u << (unsigned)m)) && p_arr[m].pm[idx] >= 128u) { other_own++; break; }
                                }
                            }
                            uint8_t v_cur = g_eff[idx];
                            uint8_t v_in1 = g_eff[base_in1 + off_s];
                            uint8_t v_in2 = g_eff[base_in2 + off_s];
                            int has_ink = 0;
                            uint8_t v_wall = v_cur;
                            if (is_dark) {
                                if (v_cur > 110u) { has_ink = 1; v_wall = v_cur; }
                                if (v_in1 > 110u && (!has_ink || v_in1 > v_wall)) { v_wall = v_in1; has_ink = 1; }
                                if (v_in2 > 110u && (!has_ink || v_in2 > v_wall)) { v_wall = v_in2; has_ink = 1; }
                            } else {
                                if (v_cur < 145u) { has_ink = 1; v_wall = v_cur; }
                                if (v_in1 < 145u && (!has_ink || v_in1 < v_wall)) { v_wall = v_in1; has_ink = 1; }
                                if (v_in2 < 145u && (!has_ink || v_in2 < v_wall)) { v_wall = v_in2; has_ink = 1; }
                            }
                            uint8_t vx1 = g_eff[base_ex1 + off_s], vx2 = g_eff[base_ex2 + off_s];
                            int has_gap = (has_ink || (is_dark ? (vx1 <= 55u || vx2 <= 55u) : (vx1 >= 195u || vx2 >= 195u)))
                                && (kp_seg_wall_ext_clear(v_wall, vx1, is_dark, k_is_inset_cand)
                                    || kp_seg_wall_ext_clear(v_wall, vx2, is_dark, k_is_inset_cand));
                            if (has_gap) gap_ok++;
                        }
                    }
                    int is_thin_wall = 0;
                    int is_step_wall = (non_atom >= 40 && ink_ok * 100 >= 90 * non_atom && gap_ok * 100 >= 85 * non_atom);
                    if (non_atom >= 40
                        && direct_ink * 100 >= 15 * non_atom
                        && ink_ok * 100 >= 85 * non_atom
                        && gap_ok * 100 >= 72 * non_atom) {
                        /* Only measure 13-px stroke thickness on genuine wall candidates (~3% of slices, 0-ULP identical!) */
                        size_t off_s2 = (size_t)s0 * step_s;
                        for (int s = s0; s < s1; s++, off_s2 += step_s) {
                            size_t idx = base_wp + off_s2;
                            if ((atom_id && atom_id[idx] != 0)
                                || (pm_bits_cur && ins_occ_k && (pm_bits_cur[idx] & ins_occ_k))) continue;
                            uint8_t v_cur = g_eff[idx];
                            uint8_t v_in1 = g_eff[base_in1 + off_s2];
                            uint8_t v_in2 = g_eff[base_in2 + off_s2];
                            int has_ink = 0;
                            uint8_t v_wall = v_cur;
                            if (is_dark) {
                                if (v_cur > 110u) { has_ink = 1; v_wall = v_cur; }
                                if (v_in1 > 110u && (!has_ink || v_in1 > v_wall)) { v_wall = v_in1; has_ink = 1; }
                                if (v_in2 > 110u && (!has_ink || v_in2 > v_wall)) { v_wall = v_in2; has_ink = 1; }
                            } else {
                                if (v_cur < 145u) { has_ink = 1; v_wall = v_cur; }
                                if (v_in1 < 145u && (!has_ink || v_in1 < v_wall)) { v_wall = v_in1; has_ink = 1; }
                                if (v_in2 < 145u && (!has_ink || v_in2 < v_wall)) { v_wall = v_in2; has_ink = 1; }
                            }
                            if (has_ink) {
                                int th = 0;
                                /* Self-consistent stroke thickness band: `v_wall` always satisfies
                                 * `rel_ink`, so uniform solid mid-gray slabs produce th=13 > 11
                                 * (never th == 0!) while real borders on shaded interiors give 2..9. */
                                int rel_ink = is_dark ? kp_max_i(111, (int)v_wall - 18)
                                                      : kp_min_i(144, (int)v_wall + 45);
                                for (int t = 0; t <= 12; t++) {
                                    int pt = wp - t * out_s;
                                    if (pt < 0 || pt >= lim) break;
                                    size_t it = is_vert ? ((size_t)s * (size_t)w + (size_t)pt)
                                                        : ((size_t)pt * (size_t)w + (size_t)s);
                                    uint8_t vt = g_eff[it];
                                    if (is_dark ? ((int)vt >= rel_ink) : ((int)vt <= rel_ink)) th++;
                                    else if (t >= 3) break;
                                }
                                if (th >= 1 && th <= 11) {
                                    thin_ok++;
                                    if (th >= 2 && th <= 9) { th_sum += (int64_t)th; th_cnt++; }
                                }
                            }
                        }
                        is_thin_wall = (thin_ok * 100 >= 75 * non_atom);
                    }
                    if (non_atom >= 40
                        && direct_ink * 100 >= 15 * non_atom
                        && ink_ok * 100 >= 85 * non_atom
                        && (is_thin_wall || is_step_wall)
                        && gap_ok * 100 >= 72 * non_atom) {
                        if (other_own * 2 >= non_atom) {
                            /* Break mutual-bulge overlap deadlocks when `k` has not yet found any
                             * interior wall (`best_wp < 0`) and `k` itself owns `wp` (`d <= 0`),
                             * and allow contiguous 1px advancement along the exact same drawn
                             * stroke (`!crossed_empty && wp == best_wp + out_s`) so `wall_pos`
                             * lands on the true outer border face rather than stopping 1px inside! */
                            int mutual_cont = (jround == 0 && best_wp >= 0 && !crossed_empty
                                               && wp == best_wp + out_s && direct_ink * 100 >= 50 * non_atom
                                               && d <= 2 && is_thin_wall);
                            int mutual_first = (jround == 0 && best_wp < 0 && d <= 0
                                                && own_at_wp * 2 >= non_atom) || mutual_cont;
                            if (jround == 0) {
                                blocked_by_other[k][side] = 1u;
                                if (!mutual_first && d >= -3 && own_beyond * 2 < non_atom
                                    && !(crossed_empty && other_beyond * 2 >= non_atom)) {
                                    blocked_near_edge[k][side] = 1u;
                                }
                            }
                            if (!mutual_first) {
                                if (crossed_empty && (own_beyond * 2 >= non_atom || other_beyond * 2 >= non_atom)) break;
                                continue;
                            }
                        }
                        if (crossed_empty && other_p1 * 2 >= non_atom) {
                            if (jround == 0) blocked_by_other[k][side] = 1u;
                            break;
                        }
                        int dbl_bridge = (crossed_empty && best_wp >= 0 && other_p1 * 2 < non_atom)
                            ? kp_seg_wall_has_double_bridge(g_eff, is_dark, w, h, is_vert, best_wp, wp, span_lo, span_hi)
                            : 0;
                        if (crossed_empty && best_wp >= 0 && !dbl_bridge && pm_bits_cur && nh_k != 0u) {
                            /* Jordan-curve outward-corner veto: if perpendicular crisp borders at `wp`
                             * turn outward into a neighbor (`out_c > in_c`), `wp` is unmistakably that
                             * neighbor's frame border across the empty gutter! */
                            int out_c = kp_seg_wall_inward_corners(g_eff, is_dark, w, h, is_vert, -out_s, wp, span_lo, span_hi);
                            int in_c = kp_seg_wall_inward_corners(g_eff, is_dark, w, h, is_vert, out_s, wp, span_lo, span_hi);
                            if (out_c > in_c) {
                                if (jround == 0) blocked_by_other[k][side] = 1u;
                                break;
                            }
                            /* Topological direct-neighbor lookahead across <= 32px:
                             * if stepping outward from `wp` reaches a non-host neighbor BEFORE
                             * crossing an empty gutter into a new CRISP drawn border wall (<75/>180,
                             * never mid-gray shaded fills!), `wp` is that neighbor's border! */
                            int hit_nbr_direct = 0;
                            int seen_non_ink = 0;
                            for (int la = 1; la <= 32; la++) {
                                int cp = wp + la * out_s;
                                if (cp < 0 || cp >= lim) break;
                                int cp1 = cp + out_s;
                                int has_cp1 = (cp1 >= 0 && cp1 < lim);
                                int lt = 0, lo = 0, link = 0, link1 = 0;
                                size_t base_cp = is_vert ? (size_t)cp : ((size_t)cp * (size_t)w);
                                size_t base_cp1 = has_cp1 ? (is_vert ? (size_t)cp1 : ((size_t)cp1 * (size_t)w)) : 0u;
                                size_t off_s = (size_t)s0 * step_s;
                                for (int s = s0; s < s1; s++, off_s += step_s) {
                                    size_t idx = base_cp + off_s;
                                    if ((atom_id && atom_id[idx] != 0)
                                        || (pm_bits_cur && ins_occ_k && (pm_bits_cur[idx] & ins_occ_k))) continue;
                                    lt++;
                                    if (pm_bits_cur[idx] & nh_k) lo++;
                                    uint8_t vc = g_eff[idx];
                                    if (is_dark ? (vc > 180u) : (vc < 75u)) link++;
                                    if (has_cp1) {
                                        uint8_t vc1 = g_eff[base_cp1 + off_s];
                                        if (is_dark ? (vc1 > 180u) : (vc1 < 75u)) link1++;
                                    }
                                }
                                if (lt > 0 && link * 2 < lt) seen_non_ink = 1;
                                if (seen_non_ink && lt > 0 && (link * 2 >= lt || link1 * 2 >= lt)) break;
                                if (la >= 2 && lt > 0 && lo * 2 >= lt) { hit_nbr_direct = 1; break; }
                            }
                            if (hit_nbr_direct) {
                                if (jround == 0) blocked_by_other[k][side] = 1u;
                                break;
                            }
                        }
                        /* Never jump outward past panel `k`'s own mask box across an empty gutter
                         * onto the back face of another non-host panel's drawn border! */
                        int cur_dbl = dbl_bridge || (!crossed_empty && best_was_dbl);
                        if (d > 0 && other_beyond * 2 >= non_atom && !cur_dbl && !(d <= 3 && out_empty == 0)) {
                            if (jround == 0 && d <= 4 && out_empty == 0) blocked_by_other[k][side] = 1u;
                            break;
                        }
                        int di_pct = (direct_ink * 100) / non_atom;
                        if (best_wp >= 0 && !crossed_empty && best_di_pct >= 50 && di_pct < 50) continue;
                        int strip_ok = 1;
                        if (d < -16 || (!is_thin_wall && d < -6)) {
                            int64_t st_tot = 0, st_bg = 0;
                            int seen_clear_cols = 0;
                            int step_lim = (-d) - 2;
                            uint8_t ref_wall = is_dark ? 235u : 20u;
                            for (int off = 2; off <= step_lim; off++) {
                                int cp = wp + off * out_s;
                                if (cp < 0 || cp >= lim) break;
                                int64_t col_tot = 0, col_other = 0, col_bg = 0;
                                for (int s = s0; s < s1; s++) {
                                    size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                                         : ((size_t)cp * (size_t)w + (size_t)s);
                                    if (atom_id && atom_id[idx] != 0) continue;
                                    col_tot++;
                                    if (pm_bits_cur && (pm_bits_cur[idx] & nh_k)) { col_other++; continue; }
                                    uint8_t vc = g_eff[idx];
                                    if (kp_seg_wall_ext_clear(ref_wall, vc, is_dark, k_is_inset_cand)) col_bg++;
                                }
                                if (col_tot > 0 && col_other * 2LL >= col_tot) break;
                                int64_t rem = col_tot - col_other;
                                if (rem > 0 && col_bg * 2LL >= rem) {
                                    seen_clear_cols++;
                                } else if (seen_clear_cols >= 3 && pm_bits_cur) {
                                    /* Stop cleanly upon hitting a neighbor panel's underpredicted frame border! */
                                    int hit_nbr = 0;
                                    for (int la = 1; la <= 24 && !hit_nbr; la++) {
                                        int np_c = cp + la * out_s;
                                        if (np_c < 0 || np_c >= lim) break;
                                        int64_t lt = 0, lo = 0;
                                        for (int s = s0; s < s1; s++) {
                                            size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)np_c)
                                                                 : ((size_t)np_c * (size_t)w + (size_t)s);
                                            if (atom_id && atom_id[idx] != 0) continue;
                                            lt++;
                                            if (pm_bits_cur[idx] & nh_k) lo++;
                                        }
                                        if (lt > 0 && lo * 2LL >= lt) hit_nbr = 1;
                                    }
                                    if (hit_nbr) break;
                                }
                                st_tot += rem;
                                st_bg += col_bg;
                            }
                            int64_t min_bg_pct = k_is_inset_cand ? 60LL : 85LL;
                            if (st_tot > 0 && st_bg * 100LL < min_bg_pct * st_tot) strip_ok = 0;
                        }
                        if (strip_ok) {
                            best_wp = wp;
                            best_is_thin = is_thin_wall;
                            best_was_dbl = cur_dbl;
                            best_di_pct = (crossed_empty || di_pct > best_di_pct) ? di_pct : best_di_pct;
                            best_wt = (th_cnt >= 16)
                                ? kp_clamp_i((int)((th_sum + th_cnt / 2) / th_cnt), 3, 8)
                                : 4;
                            empty_after = 0;
                            crossed_empty = 0;
                        }
                    }
                }
                if (best_wp >= 0) {
                    wall_pos[k][side] = best_wp;
                    wall_thick[k][side] = best_wt;
                    wall_is_thin[k][side] = (uint8_t)best_is_thin;
                    /* Exact-D1 symmetric continuous wall endpoint tracing inside [span_lo, span_hi)
                     * (tolerates up to 4px scan tilt via `probe_tw` and <= 16px internal overhangs),
                     * followed by strictly UNBROKEN (`gap_run == 0`) corner extension up to 64px past
                     * `span_lo`/`span_hi` while exterior substrate stays clear and no neighbor mask
                     * owns the pixel — recovers underpredicted 90-degree & diagonal corners without
                     * EVER jumping even a 2px collinear gutter onto another panel! */
                    int mid_lo = (s0 + s1 - 1) / 2;
                    int mid_hi = (s0 + s1) / 2;
                    int ws_lo = span_hi, ws_hi = span_lo;
                    int probe_tw = kp_clamp_i(best_wt, 3, 5);
                    for (int dir_t = -1; dir_t <= 1; dir_t += 2) {
                        int gap_run = 0;
                        int s_start = (dir_t < 0) ? mid_hi : mid_lo;
                        for (int s = s_start; s >= span_lo && s < span_hi; s += dir_t) {
                            int has_i = 0;
                            for (int tw_i = 0; tw_i <= probe_tw && !has_i; tw_i++) {
                                int pt = kp_clamp_i(best_wp - tw_i * out_s, 0, lim - 1);
                                size_t it = is_vert ? ((size_t)s * (size_t)w + (size_t)pt)
                                                    : ((size_t)pt * (size_t)w + (size_t)s);
                                uint8_t vt = g_eff[it];
                                if (is_dark ? (vt > 110u) : (vt < 145u)) has_i = 1;
                            }
                            if (has_i) {
                                gap_run = 0;
                                if (s < ws_lo) ws_lo = s;
                                if (s + 1 > ws_hi) ws_hi = s + 1;
                            } else {
                                gap_run++;
                                if (gap_run > 16) break;
                            }
                        }
                    }
                    if (ws_lo < ws_hi) {
                        int p_ex1 = kp_clamp_i(best_wp + out_s, 0, lim - 1);
                        int p_ex2 = kp_clamp_i(best_wp + 2 * out_s, 0, lim - 1);
                        if (ws_lo <= span_lo + 4) {
                            int ext_lim = kp_max_i(0, span_lo - 64);
                            int no_gap_run = 0;
                            int cand_lo = ws_lo;
                            int p_in1 = kp_clamp_i(best_wp - out_s, 0, lim - 1);
                            for (int s = ws_lo - 1; s >= ext_lim; s--) {
                                size_t i0 = is_vert ? ((size_t)s * (size_t)w + (size_t)p_in1)
                                                    : ((size_t)p_in1 * (size_t)w + (size_t)s);
                                if (pm_bits_cur && (pm_bits_cur[i0] & nh_k)) break;
                                int has_i = 0;
                                uint8_t vw = is_dark ? 0u : 255u;
                                for (int tw_i = 0; tw_i <= kp_min_i(3, probe_tw); tw_i++) {
                                    int pt = kp_clamp_i(best_wp - tw_i * out_s, 0, lim - 1);
                                    size_t it = is_vert ? ((size_t)s * (size_t)w + (size_t)pt)
                                                        : ((size_t)pt * (size_t)w + (size_t)s);
                                    uint8_t vt = g_eff[it];
                                    if (is_dark ? (vt > 110u) : (vt < 145u)) {
                                        if (!has_i || (is_dark ? (vt > vw) : (vt < vw))) vw = vt;
                                        has_i = 1;
                                    }
                                }
                                if (!has_i) break;
                                size_t ix1 = is_vert ? ((size_t)s * (size_t)w + (size_t)p_ex1)
                                                     : ((size_t)p_ex1 * (size_t)w + (size_t)s);
                                size_t ix2 = is_vert ? ((size_t)s * (size_t)w + (size_t)p_ex2)
                                                     : ((size_t)p_ex2 * (size_t)w + (size_t)s);
                                int gclr = kp_seg_wall_ext_clear(vw, g_eff[ix1], is_dark, k_is_inset_cand)
                                        || kp_seg_wall_ext_clear(vw, g_eff[ix2], is_dark, k_is_inset_cand);
                                if (gclr) {
                                    no_gap_run = 0;
                                    cand_lo = s;
                                } else {
                                    no_gap_run++;
                                    if (no_gap_run > 6) break;
                                }
                            }
                            ws_lo = cand_lo;
                        }
                        if (ws_hi >= span_hi - 4) {
                            int ext_lim = kp_min_i(s_lim, span_hi + 64);
                            int no_gap_run = 0;
                            int cand_hi = ws_hi;
                            int p_in1 = kp_clamp_i(best_wp - out_s, 0, lim - 1);
                            for (int s = ws_hi; s < ext_lim; s++) {
                                size_t i0 = is_vert ? ((size_t)s * (size_t)w + (size_t)p_in1)
                                                    : ((size_t)p_in1 * (size_t)w + (size_t)s);
                                if (pm_bits_cur && (pm_bits_cur[i0] & nh_k)) break;
                                int has_i = 0;
                                uint8_t vw = is_dark ? 0u : 255u;
                                for (int tw_i = 0; tw_i <= kp_min_i(3, probe_tw); tw_i++) {
                                    int pt = kp_clamp_i(best_wp - tw_i * out_s, 0, lim - 1);
                                    size_t it = is_vert ? ((size_t)s * (size_t)w + (size_t)pt)
                                                        : ((size_t)pt * (size_t)w + (size_t)s);
                                    uint8_t vt = g_eff[it];
                                    if (is_dark ? (vt > 110u) : (vt < 145u)) {
                                        if (!has_i || (is_dark ? (vt > vw) : (vt < vw))) vw = vt;
                                        has_i = 1;
                                    }
                                }
                                if (!has_i) break;
                                size_t ix1 = is_vert ? ((size_t)s * (size_t)w + (size_t)p_ex1)
                                                     : ((size_t)p_ex1 * (size_t)w + (size_t)s);
                                size_t ix2 = is_vert ? ((size_t)s * (size_t)w + (size_t)p_ex2)
                                                     : ((size_t)p_ex2 * (size_t)w + (size_t)s);
                                int gclr = kp_seg_wall_ext_clear(vw, g_eff[ix1], is_dark, k_is_inset_cand)
                                        || kp_seg_wall_ext_clear(vw, g_eff[ix2], is_dark, k_is_inset_cand);
                                if (gclr) {
                                    no_gap_run = 0;
                                    cand_hi = s + 1;
                                } else {
                                    no_gap_run++;
                                    if (no_gap_run > 6) break;
                                }
                            }
                            ws_hi = cand_hi;
                        }
                    }
                    wall_lo[k][side] = (ws_lo < ws_hi) ? ws_lo : span_lo;
                    wall_hi[k][side] = (ws_lo < ws_hi) ? ws_hi : span_hi;
                }
            }
        }
    }

    /* Post-pass order-independent preservation of verified initial thin walls when a
     * borderless neighbor's bulge still overlapped in the second pass, followed by the opposing-wall
     * non-crossing & Jordan-curve corner-continuity resolution (0-ULP exact D1). */
    if (pm_bits_r2) {
        uint8_t restore_r0[KP_SEG_MAX_PANELS][4];
        memset(restore_r0, 0, sizeof(restore_r0));
        for (int k = 0; k < K; k++) {
            for (int s = 0; s < 4; s++) {
                if (wall_pos[k][s] >= 0 || wall_pos_r0[k][s] < 0 || !wall_is_thin_r0[k][s]) continue;
                int opp = s ^ 1;
                int axis = s / 2;
                int crosses = 0;
                for (int b = 0; b < K && !crosses; b++) {
                    if (b == k || !(non_host_mask[k] & (1u << (unsigned)b))) continue;
                    if (wall_pos[b][opp] < 0) continue;
                    int ov = kp_min_i(wall_hi_r0[k][s], wall_hi[b][opp]) - kp_max_i(wall_lo_r0[k][s], wall_lo[b][opp]);
                    if (ov < 24) continue;
                    int ck = (axis == 0) ? (p_arr[k].box.x0 + p_arr[k].box.x1) : (p_arr[k].box.y0 + p_arr[k].box.y1);
                    int cb = (axis == 0) ? (p_arr[b].box.x0 + p_arr[b].box.x1) : (p_arr[b].box.y0 + p_arr[b].box.y1);
                    if ((s & 1) ? (ck < cb && wall_pos_r0[k][s] >= wall_pos[b][opp])
                                : (ck > cb && wall_pos_r0[k][s] <= wall_pos[b][opp])) {
                        crosses = 1;
                    }
                }
                if (!crosses) restore_r0[k][s] = 1u;
            }
        }
        for (int k = 0; k < K; k++) {
            for (int s = 0; s < 4; s++) {
                if (!restore_r0[k][s]) continue;
                wall_pos[k][s] = wall_pos_r0[k][s];
                wall_lo[k][s] = wall_lo_r0[k][s];
                wall_hi[k][s] = wall_hi_r0[k][s];
                wall_thick[k][s] = wall_thick_r0[k][s];
                wall_is_thin[k][s] = wall_is_thin_r0[k][s];
            }
        }
        uint8_t revert_r0[KP_SEG_MAX_PANELS][4];
        memset(revert_r0, 0, sizeof(revert_r0));
        for (int a = 0; a < K; a++) {
            for (int b = 0; b < K; b++) {
                if (a == b || !(non_host_mask[a] & (1u << (unsigned)b))
                    || !(non_host_mask[b] & (1u << (unsigned)a))) continue;
                for (int axis = 0; axis < 2; axis++) {
                    int sa = axis * 2 + 1; /* right (1) or bottom (3) */
                    int sb = axis * 2 + 0; /* left (0) or top (2) */
                    if (wall_pos[a][sa] < 0 || wall_pos[b][sb] < 0) continue;
                    int ov = kp_min_i(wall_hi[a][sa], wall_hi[b][sb]) - kp_max_i(wall_lo[a][sa], wall_lo[b][sb]);
                    if (ov < 24) continue;
                    /* Check opposing geometry: a's center < b's center along axis */
                    int ca = (axis == 0) ? (p_arr[a].box.x0 + p_arr[a].box.x1) : (p_arr[a].box.y0 + p_arr[a].box.y1);
                    int cb = (axis == 0) ? (p_arr[b].box.x0 + p_arr[b].box.x1) : (p_arr[b].box.y0 + p_arr[b].box.y1);
                    if (ca >= cb) continue;
                    if (wall_pos[a][sa] >= wall_pos[b][sb]) {
                        int a_r0 = wall_pos_r0[a][sa], b_r0 = wall_pos_r0[b][sb];
                        int a_jumped = (a_r0 >= 0 && wall_pos[a][sa] > a_r0);
                        int b_jumped = (b_r0 >= 0 && wall_pos[b][sb] < b_r0);
                        if (a_jumped && !b_jumped && a_r0 < wall_pos[b][sb]) revert_r0[a][sa] = 1u;
                        else if (b_jumped && !a_jumped && wall_pos[a][sa] < b_r0) revert_r0[b][sb] = 1u;
                        else if (a_jumped && b_jumped) {
                            /* Pick whichever panel jumped further past its Round-0 wall */
                            int da = wall_pos[a][sa] - a_r0, db = b_r0 - wall_pos[b][sb];
                            if (da > db && a_r0 < wall_pos[b][sb]) revert_r0[a][sa] = 1u;
                            else if (db > da && wall_pos[a][sa] < b_r0) revert_r0[b][sb] = 1u;
                            else if (a_r0 < b_r0) { revert_r0[a][sa] = 1u; revert_r0[b][sb] = 1u; }
                        }
                    }
                }
            }
        }
        for (int k = 0; k < K; k++) {
            for (int s = 0; s < 4; s++) {
                if (!revert_r0[k][s]) continue;
                wall_pos[k][s] = wall_pos_r0[k][s];
                wall_lo[k][s] = wall_lo_r0[k][s];
                wall_hi[k][s] = wall_hi_r0[k][s];
                wall_thick[k][s] = wall_thick_r0[k][s];
                wall_is_thin[k][s] = wall_is_thin_r0[k][s];
            }
        }
    }

    /* Order-independent Jordan-curve resolution for:
     * (1) Any remaining crossed opposing walls (`wall_pos[a][sa] >= wall_pos[b][sb]`):
     *     drop the side with fewer crisp inward perpendicular drawn frame corners (`ac < bc`),
     *     breaking `ac == 0 && bc == 0` ties by count of other verified thin walls!
     * (2) Single-sided back-face steals (a borderless panel with 0 other thin walls snapped onto
     *     the back face of an adjacent framed panel whose outer face was flush against a dark sky):
     *     drop the borderless panel's back-face wall and recover the framed panel's outer face! */
    {
        uint8_t drop_wall[KP_SEG_MAX_PANELS][4];
        uint8_t rec_has[KP_SEG_MAX_PANELS][4];
        int rec_ov[KP_SEG_MAX_PANELS][4];
        int rec_pos[KP_SEG_MAX_PANELS][4], rec_lo[KP_SEG_MAX_PANELS][4];
        int rec_hi[KP_SEG_MAX_PANELS][4], rec_wt[KP_SEG_MAX_PANELS][4];
        memset(drop_wall, 0, sizeof(drop_wall));
        memset(rec_has, 0, sizeof(rec_has));
        memset(rec_ov, 0, sizeof(rec_ov));
        int thin_tot[KP_SEG_MAX_PANELS];
        for (int k = 0; k < K; k++) {
            thin_tot[k] = (wall_pos[k][0] >= 0 && wall_is_thin[k][0])
                        + (wall_pos[k][1] >= 0 && wall_is_thin[k][1])
                        + (wall_pos[k][2] >= 0 && wall_is_thin[k][2])
                        + (wall_pos[k][3] >= 0 && wall_is_thin[k][3]);
        }
        for (int a = 0; a < K; a++) {
            for (int b = 0; b < K; b++) {
                if (a == b || !(non_host_mask[a] & (1u << (unsigned)b))
                    || !(non_host_mask[b] & (1u << (unsigned)a))) continue;
                if ((inset_occ_mask[a] & (1u << (unsigned)b))
                    || (inset_occ_mask[b] & (1u << (unsigned)a))) continue;
                for (int axis = 0; axis < 2; axis++) {
                    int sa = axis * 2 + 1;
                    int sb = axis * 2 + 0;
                    if (wall_pos[a][sa] < 0 || wall_pos[b][sb] < 0) continue;
                    int ov = kp_min_i(wall_hi[a][sa], wall_hi[b][sb]) - kp_max_i(wall_lo[a][sa], wall_lo[b][sb]);
                    if (ov < 24) continue;
                    int ca = (axis == 0) ? (p_arr[a].box.x0 + p_arr[a].box.x1) : (p_arr[a].box.y0 + p_arr[a].box.y1);
                    int cb = (axis == 0) ? (p_arr[b].box.x0 + p_arr[b].box.x1) : (p_arr[b].box.y0 + p_arr[b].box.y1);
                    if (ca >= cb) continue;
                    if (wall_pos[a][sa] >= wall_pos[b][sb] && wall_pos[a][sa] - wall_pos[b][sb] <= 16) {
                        int is_vert = (axis == 0);
                        int ac = kp_seg_wall_inward_corners(g_eff, is_dark, w, h, is_vert, +1,
                                                            wall_pos[a][sa], wall_lo[a][sa], wall_hi[a][sa]);
                        int bc = kp_seg_wall_inward_corners(g_eff, is_dark, w, h, is_vert, -1,
                                                            wall_pos[b][sb], wall_lo[b][sb], wall_hi[b][sb]);
                        int a_oth = thin_tot[a] - (wall_is_thin[a][sa] ? 1 : 0);
                        int b_oth = thin_tot[b] - (wall_is_thin[b][sb] ? 1 : 0);
                        if (ac < bc) drop_wall[a][sa] = 1u;
                        else if (bc < ac) drop_wall[b][sb] = 1u;
                        else if (ac == 0 && bc == 0) {
                            if (a_oth == 0 && b_oth >= 1) drop_wall[a][sa] = 1u;
                            else if (b_oth == 0 && a_oth >= 1) drop_wall[b][sb] = 1u;
                        }
                    }
                }
            }
        }
        /* Single-sided back-face steal recovery (order-independent, 0-ULP exact D1 across all 4 sides):
         * recovers ALL matching framed neighbors `b` (supports 1-over-2 & 2-over-1 layouts), requires
         * physical Jordan-curve perpendicular corner continuity into `b` (never steals across a gutter!),
         * and clamps the relative-contrast backward stroke walk at `b`'s perpendicular wall endpoint! */
        for (int k = 0; k < K; k++) {
            for (int side = 0; side < 4; side++) {
                int wp = wall_pos[k][side];
                if (wp < 0 || drop_wall[k][side]) continue;
                int k_oth = thin_tot[k] - (wall_is_thin[k][side] ? 1 : 0);
                if (k_oth > 0) continue;
                int is_vert = (side < 2);
                int out_s = (side == 0 || side == 2) ? -1 : 1;
                int opp = side ^ 1;
                int lim = is_vert ? w : h;
                int ps0 = is_vert ? 2 : 0, ps1 = is_vert ? 3 : 1;
                int ck = is_vert ? (p_arr[k].box.x0 + p_arr[k].box.x1) : (p_arr[k].box.y0 + p_arr[k].box.y1);
                for (int b = 0; b < K; b++) {
                    if (b == k || !(non_host_mask[k] & (1u << (unsigned)b))
                        || !(non_host_mask[b] & (1u << (unsigned)k))) continue;
                    if ((inset_occ_mask[k] & (1u << (unsigned)b))
                        || (inset_occ_mask[b] & (1u << (unsigned)k))) continue;
                    if (wall_pos[b][opp] >= 0) continue;
                    int cb = is_vert ? (p_arr[b].box.x0 + p_arr[b].box.x1) : (p_arr[b].box.y0 + p_arr[b].box.y1);
                    if ((out_s > 0) ? (ck >= cb) : (ck <= cb)) continue;
                    int s_lim_b = is_vert ? h : w;
                    int b_s0 = (wall_pos[b][ps0] >= 0) ? wall_pos[b][ps0]
                                                       : (is_vert ? p_arr[b].box.y0 : p_arr[b].box.x0);
                    int b_s1 = (wall_pos[b][ps1] >= 0) ? (wall_pos[b][ps1] + 1)
                                                       : (is_vert ? p_arr[b].box.y1 : p_arr[b].box.x1);
                    int ov0 = kp_max_i(wall_lo[k][side], b_s0);
                    int ov1 = kp_min_i(wall_hi[k][side], b_s1);
                    if (ov1 - ov0 < 24) continue;
                    int b_bleed_2w = (thin_tot[b] == 1 && wall_pos[b][side] >= 0 && wall_is_thin[b][side]
                                      && b_s0 <= 4 && b_s1 >= s_lim_b - 4);
                    if (thin_tot[b] < 2 && !b_bleed_2w) continue;
                    int b_perp_near = 0;
                    int perp_lim = -1;
                    if (!b_bleed_2w) {
                        for (int pi = 0; pi < 2; pi++) {
                            int ps = (pi == 0) ? ps0 : ps1;
                            if (wall_pos[b][ps] < 0 || !wall_is_thin[b][ps]) continue;
                            int end_p = (out_s > 0) ? wall_lo[b][ps] : (wall_hi[b][ps] - 1);
                            int dist_out = (wp - end_p) * out_s;
                            if (dist_out >= -2 && dist_out <= 10) {
                                b_perp_near++;
                                if (perp_lim < 0 || ((end_p - perp_lim) * out_s > 0)) perp_lim = end_p;
                            } else if (dist_out >= -16 && dist_out < -2) {
                                /* `b`'s perpendicular wall endpoint was truncated inward by `k`'s
                                 * overlapping bulge: verify unbroken drawn ink along `wall_pos[b][ps]`
                                 * from `wp` all the way to `end_p` (rejects any empty gutter!). */
                                int pwp = wall_pos[b][ps];
                                int p_in = (ps == 0 || ps == 2) ? 1 : -1;
                                int pwth = kp_clamp_i(wall_thick[b][ps], 3, 8);
                                int p_lim = is_vert ? h : w;
                                int cont_ok = 1;
                                for (int st = 1; st <= -dist_out && cont_ok; st++) {
                                    int cp = wp + st * out_s;
                                    if (cp < 0 || cp >= lim) { cont_ok = 0; break; }
                                    int has_i = 0;
                                    for (int tw = 0; tw < pwth; tw++) {
                                        int pp = pwp + tw * p_in;
                                        if (pp < 0 || pp >= p_lim) break;
                                        size_t ix = is_vert ? ((size_t)pp * (size_t)w + (size_t)cp)
                                                            : ((size_t)cp * (size_t)w + (size_t)pp);
                                        uint8_t gv = g_eff[ix];
                                        if (is_dark ? (gv > 110u) : (gv < 145u)) { has_i = 1; break; }
                                    }
                                    if (!has_i) cont_ok = 0;
                                }
                                if (cont_ok) b_perp_near++;
                            }
                        }
                        if (b_perp_near < 1) continue;
                    } else {
                        int b_edge = (out_s > 0) ? (is_vert ? p_arr[b].box.x0 : p_arr[b].box.y0)
                                                 : ((is_vert ? p_arr[b].box.x1 : p_arr[b].box.y1) - 1);
                        int d_be = (b_edge - wp) * out_s;
                        if (d_be < -4 || d_be > 14) continue;
                    }
                    /* Confirm `wp` faces directly into `b`'s interior (at +4px or +10px for <=1-cell
                     * underprediction) while `k` terminates shallowly (<= 36px)! */
                    int s_cnt = 0, b_in_cnt = 0, k_term_cnt = 0, k_bulge_cnt = 0;
                    int bg_out_cnt = 0, nonbg_in_cnt = 0;
                    int cp_in = wp + 4 * out_s;
                    if (cp_in < 0 || cp_in >= lim) continue;
                    int cp_in10 = kp_clamp_i(wp + 10 * out_s, 0, lim - 1);
                    int cp_o1 = kp_clamp_i(wp + 1 * out_s, 0, lim - 1);
                    int cp_o2 = kp_clamp_i(wp + 2 * out_s, 0, lim - 1);
                    int cp_o6 = kp_clamp_i(wp + 6 * out_s, 0, lim - 1);
                    int cp_o14 = kp_clamp_i(wp + 14 * out_s, 0, lim - 1);
                    for (int s = ov0; s < ov1; s++) {
                        size_t i_in = is_vert ? ((size_t)s * (size_t)w + (size_t)cp_in)
                                              : ((size_t)cp_in * (size_t)w + (size_t)s);
                        if (atom_id && atom_id[i_in] != 0) continue;
                        size_t i_in10 = is_vert ? ((size_t)s * (size_t)w + (size_t)cp_in10)
                                                : ((size_t)cp_in10 * (size_t)w + (size_t)s);
                        s_cnt++;
                        if (p_arr[b].pm[i_in] >= 128u || p_arr[b].pm[i_in10] >= 128u) b_in_cnt++;
                        if (b_bleed_2w) {
                            size_t i_o1 = is_vert ? ((size_t)s * (size_t)w + (size_t)cp_o1)
                                                  : ((size_t)cp_o1 * (size_t)w + (size_t)s);
                            size_t i_o2 = is_vert ? ((size_t)s * (size_t)w + (size_t)cp_o2)
                                                  : ((size_t)cp_o2 * (size_t)w + (size_t)s);
                            size_t i_o6 = is_vert ? ((size_t)s * (size_t)w + (size_t)cp_o6)
                                                  : ((size_t)cp_o6 * (size_t)w + (size_t)s);
                            size_t i_o14 = is_vert ? ((size_t)s * (size_t)w + (size_t)cp_o14)
                                                   : ((size_t)cp_o14 * (size_t)w + (size_t)s);
                            if (p_arr[k].pm[i_o6] >= 128u) k_bulge_cnt++;
                            uint8_t g1 = g_eff[i_o1], g2 = g_eff[i_o2], g14 = g_eff[i_o14];
                            if (is_dark ? (g1 <= 25u && g2 <= 25u) : (g1 >= 245u && g2 >= 245u)) bg_out_cnt++;
                            if (is_dark ? (g14 >= 40u) : (g14 <= 235u)) nonbg_in_cnt++;
                        }
                        int k_end = 0;
                        for (int off = 1; off <= 36; off++) {
                            int cp = wp + off * out_s;
                            if (cp < 0 || cp >= lim) { k_end = 1; break; }
                            size_t ix = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                                : ((size_t)cp * (size_t)w + (size_t)s);
                            if (p_arr[k].pm[ix] < 32u) { k_end = 1; break; }
                        }
                        if (k_end) k_term_cnt++;
                    }
                    if (s_cnt < 24 || b_in_cnt * 2 < s_cnt || k_term_cnt * 2 < s_cnt) continue;
                    if (b_bleed_2w) {
                        if (k_bulge_cnt * 2 < s_cnt) continue;
                        if (bg_out_cnt * 5 >= 4 * s_cnt && nonbg_in_cnt * 5 >= 4 * s_cnt) continue;
                    }
                    /* Walk backward (-out_s) across `b`'s drawn stroke using tight relative contrast
                     * vs `wp` and capping at both `perp_lim` and `b`'s own verified frame thickness
                     * `max_b_wt` (zero over-walk even into pitch-dark 0px-flush borderless skies!). */
                    int max_b_wt = 4;
                    for (int s2 = 0; s2 < 4; s2++) {
                        if (s2 != opp && wall_pos[b][s2] >= 0 && wall_is_thin[b][s2]
                            && wall_thick[b][s2] > max_b_wt) {
                            max_b_wt = wall_thick[b][s2];
                        }
                    }
                    int outer_wp = wp;
                    int stroke_w = 1;
                    int wp_in1 = kp_clamp_i(wp - out_s, 0, lim - 1);
                    for (int st = 1; st < kp_min_i(8, max_b_wt); st++) {
                        int cp = wp - st * out_s;
                        if (cp < 0 || cp >= lim) break;
                        if (perp_lim >= 0 && ((out_s > 0) ? (cp < perp_lim) : (cp > perp_lim))) break;
                        int ct = 0, ci = 0;
                        for (int s = ov0; s < ov1; s++) {
                            size_t ix = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                                : ((size_t)cp * (size_t)w + (size_t)s);
                            if (atom_id && atom_id[ix] != 0) continue;
                            size_t iw0 = is_vert ? ((size_t)s * (size_t)w + (size_t)wp)
                                                 : ((size_t)wp * (size_t)w + (size_t)s);
                            size_t iw1 = is_vert ? ((size_t)s * (size_t)w + (size_t)wp_in1)
                                                 : ((size_t)wp_in1 * (size_t)w + (size_t)s);
                            uint8_t vw0 = g_eff[iw0], vw1 = g_eff[iw1];
                            uint8_t vw = is_dark ? ((vw0 > vw1) ? vw0 : vw1)
                                                 : ((vw0 < vw1) ? vw0 : vw1);
                            ct++;
                            uint8_t vc = g_eff[ix];
                            if (is_dark ? (vc > 180u && (int)vc >= (int)vw - 12)
                                        : (vc < 75u && (int)vc <= (int)vw + 12)) ci++;
                        }
                        if (ct > 0 && ci * 100 >= 60 * ct) {
                            outer_wp = cp;
                            stroke_w = st + 1;
                        } else {
                            break;
                        }
                    }
                    /* Require physical continuous perpendicular corner ink extending from `outer_wp`
                     * directly into `b` for 3/4-wall panels (0px gutter gap), or stroke_w >= 2 for
                     * 2-wall full-bleed TB/LR panels! */
                    if (!b_bleed_2w) {
                        if (perp_lim >= 0 && kp_abs_i(perp_lim - outer_wp) > 5) continue;
                        int b_corners = kp_seg_wall_inward_corners(g_eff, is_dark, w, h, is_vert, -out_s,
                                                                   outer_wp, b_s0, b_s1);
                        if (b_corners < 1) continue;
                    } else {
                        if (stroke_w < 2) continue;
                        if (bg_out_cnt * 5 >= 4 * s_cnt) {
                            int cp_ki = kp_clamp_i(outer_wp - 2 * out_s, 0, lim - 1);
                            int kt = 0, ks = 0;
                            for (int s = ov0; s < ov1; s++) {
                                size_t iki = is_vert ? ((size_t)s * (size_t)w + (size_t)cp_ki)
                                                     : ((size_t)cp_ki * (size_t)w + (size_t)s);
                                if (atom_id && atom_id[iki] != 0) continue;
                                kt++;
                                uint8_t gk = g_eff[iki];
                                if (is_dark ? (gk >= 65u) : (gk <= 190u)) ks++;
                            }
                            if (kt <= 0 || ks * 2 < kt) continue;
                        }
                    }
                    drop_wall[k][side] = 1u;
                    int cur_ov = ov1 - ov0;
                    int cur_wt = kp_clamp_i(stroke_w, 3, 8);
                    int better = !rec_has[b][opp]
                        || (cur_ov > rec_ov[b][opp])
                        || (cur_ov == rec_ov[b][opp] && (outer_wp - rec_pos[b][opp]) * (-out_s) > 0)
                        || (cur_ov == rec_ov[b][opp] && outer_wp == rec_pos[b][opp] && cur_wt > rec_wt[b][opp]);
                    if (better) {
                        rec_has[b][opp] = 1u;
                        rec_ov[b][opp] = cur_ov;
                        rec_pos[b][opp] = outer_wp;
                        rec_lo[b][opp] = b_s0;
                        rec_hi[b][opp] = b_s1;
                        rec_wt[b][opp] = cur_wt;
                    }
                }
            }
        }
        for (int k = 0; k < K; k++) {
            for (int s = 0; s < 4; s++) {
                if (drop_wall[k][s]) {
                    wall_pos[k][s] = -1;
                    wall_is_thin[k][s] = 0u;
                } else if (rec_has[k][s] && wall_pos[k][s] < 0) {
                    wall_pos[k][s] = rec_pos[k][s];
                    wall_lo[k][s] = rec_lo[k][s];
                    wall_hi[k][s] = rec_hi[k][s];
                    wall_thick[k][s] = rec_wt[k][s];
                    wall_is_thin[k][s] = 1u;
                }
            }
        }
    }

    /* Clamp unbroken corner extensions strictly within each panel's OWN detected perpendicular
     * walls (prevents a panel on a shared-edge step corner from walking down an adjacent panel's
     * collinear outer border past its own bottom/top/left/right frame wall!). */
    for (int k = 0; k < K; k++) {
        for (int vs = 0; vs < 2; vs++) {
            if (wall_pos[k][vs] < 0) continue;
            if (wall_pos[k][2] >= 0 && wall_lo[k][vs] < wall_pos[k][2]) {
                wall_lo[k][vs] = wall_pos[k][2];
            }
            if (wall_pos[k][3] >= 0 && wall_hi[k][vs] > wall_pos[k][3] + 1) {
                wall_hi[k][vs] = wall_pos[k][3] + 1;
            }
            if (wall_lo[k][vs] >= wall_hi[k][vs]) {
                wall_lo[k][vs] = p_arr[k].box.y0;
                wall_hi[k][vs] = p_arr[k].box.y1;
            }
        }
        for (int hs = 2; hs < 4; hs++) {
            if (wall_pos[k][hs] < 0) continue;
            if (wall_pos[k][0] >= 0 && wall_lo[k][hs] < wall_pos[k][0]) {
                wall_lo[k][hs] = wall_pos[k][0];
            }
            if (wall_pos[k][1] >= 0 && wall_hi[k][hs] > wall_pos[k][1] + 1) {
                wall_hi[k][hs] = wall_pos[k][1] + 1;
            }
            if (wall_lo[k][hs] >= wall_hi[k][hs]) {
                wall_lo[k][hs] = p_arr[k].box.x0;
                wall_hi[k][hs] = p_arr[k].box.x1;
            }
        }
    }

    /* 90-degree exact-D1 corner completion: whenever adjacent vertical + horizontal walls meet
     * within <= 32px of their traced endpoints via unbroken drawn frame ink, snap both endpoints
     * flush to `(wx, wy)` so rounded neural mask corners never shear a 90-degree panel corner! */
    for (int k = 0; k < K; k++) {
        for (int vs = 0; vs < 2; vs++) {
            int wx = wall_pos[k][vs];
            if (wx < 0) continue;
            int out_x = (vs == 0) ? -1 : 1;
            for (int hs = 2; hs < 4; hs++) {
                int wy = wall_pos[k][hs];
                if (wy < 0) continue;
                int out_y = (hs == 2) ? -1 : 1;
                int y_end = (hs == 2) ? wall_lo[k][vs] : (wall_hi[k][vs] - 1);
                int x_end = (vs == 0) ? wall_lo[k][hs] : (wall_hi[k][hs] - 1);
                int dy_c = (hs == 2) ? (y_end - wy) : (wy - y_end);
                int dx_c = (vs == 0) ? (x_end - wx) : (wx - x_end);
                if (dy_c >= 0 && dy_c <= 32 && dx_c >= 0 && dx_c <= 32) {
                    int ok_v = 1, ok_h = 1;
                    int y0 = kp_min_i(wy, y_end), y1 = kp_max_i(wy, y_end);
                    for (int y = y0; y <= y1 && ok_v; y++) {
                        int hi_v = 0;
                        for (int tw_i = 0; tw_i <= 4 && !hi_v; tw_i++) {
                            int px_c = kp_clamp_i(wx - tw_i * out_x, 0, w - 1);
                            uint8_t vt = g_eff[(size_t)y * (size_t)w + (size_t)px_c];
                            if (is_dark ? (vt > 110u) : (vt < 145u)) hi_v = 1;
                        }
                        if (!hi_v) ok_v = 0;
                    }
                    int x0 = kp_min_i(wx, x_end), x1 = kp_max_i(wx, x_end);
                    for (int x = x0; x <= x1 && ok_h; x++) {
                        int hi_h = 0;
                        for (int tw_i = 0; tw_i <= 4 && !hi_h; tw_i++) {
                            int py_c = kp_clamp_i(wy - tw_i * out_y, 0, h - 1);
                            uint8_t vt = g_eff[(size_t)py_c * (size_t)w + (size_t)x];
                            if (is_dark ? (vt > 110u) : (vt < 145u)) hi_h = 1;
                        }
                        if (!hi_h) ok_h = 0;
                    }
                    if (ok_v && ok_h) {
                        if (hs == 2) wall_lo[k][vs] = kp_min_i(wall_lo[k][vs], wy);
                        else wall_hi[k][vs] = kp_max_i(wall_hi[k][vs], wy + 1);
                        if (vs == 0) wall_lo[k][hs] = kp_min_i(wall_lo[k][hs], wx);
                        else wall_hi[k][hs] = kp_max_i(wall_hi[k][hs], wx + 1);
                    }
                }
            }
        }
    }

    /* Identify 4-wall framed insets (read-only) before mutating probability masks:
     * require genuine thin drawn border strokes (`wall_is_thin == 1`) on all 4 sides so
     * unframed solid bright/dark rectangles inside a host never falsely trigger `inset_act`! */
    for (int a = 0; a < K; a++) {
        if (wall_pos[a][0] < 0 || wall_pos[a][1] < 0 || wall_pos[a][2] < 0 || wall_pos[a][3] < 0) continue;
        if (!wall_is_thin[a][0] || !wall_is_thin[a][1] || !wall_is_thin[a][2] || !wall_is_thin[a][3]) continue;
        int ix0 = wall_pos[a][0], ix1 = wall_pos[a][1] + 1;
        int iy0 = wall_pos[a][2], iy1 = wall_pos[a][3] + 1;
        if (ix1 <= ix0 + 16 || iy1 <= iy0 + 16) continue;
        int any_host = 0;
        if (is_inset) {
            for (int b = 0; b < K; b++) if (is_inset[a * KP_SEG_MAX_PANELS + b]) { any_host = 1; break; }
        }
        if (!any_host) {
            int64_t cov_u = 0, tot_u = 0;
            for (int y = iy0; y < iy1; y++) {
                for (int x = ix0; x < ix1; x++) {
                    tot_u++;
                    for (int b = 0; b < K; b++) {
                        if (b == a || p_arr[a].area * 100LL >= 55LL * p_arr[b].area) continue;
                        kp_sbox_t bb = p_arr[b].box;
                        if (x >= bb.x0 && x < bb.x1 && y >= bb.y0 && y < bb.y1) { cov_u++; break; }
                    }
                }
            }
            if (tot_u > 0 && cov_u * 100LL >= 65LL * tot_u) any_host = 1;
        }
        if (any_host) inset_act[a] = 1u;
    }

    /* Pass 2 (order-independent): zero coarse probability skirts strictly outside each CLOSED
     * drawn wall column all the way to the page boundary `lim` (eliminates detached floating mask
     * islands stranded beyond 32px, while NEVER erasing legitimate connected overhangs breaking
     * through an open wall column!). On an open wall column, still clear skirts stepping onto
     * another non-host sibling's confident territory (`pm_bits_cur[idx] & non_host_mask[k]`, closes
     * corner T-junction leaks onto neighbor borders without ever touching open-gutter overhangs!). */
    for (int k = 0; k < K; k++) {
        uint32_t nh_k = non_host_mask[k];
        for (int side = 0; side < 4; side++) {
            int best_wp = wall_pos[k][side];
            if (best_wp < 0) continue;
            int is_vert = (side < 2);
            int out_s = (side == 0 || side == 2) ? -1 : 1;
            int lim = is_vert ? w : h;
            int s_lim = is_vert ? h : w;
            int c_lo = kp_max_i(0, wall_lo[k][side] - 8);
            int c_hi = kp_min_i(s_lim, wall_hi[k][side] + 8);
            int ps_lo = is_vert ? 2 : 0;
            int ps_hi = is_vert ? 3 : 1;
            int wt_lo = (wall_pos[k][ps_lo] >= 0) ? kp_clamp_i(wall_thick[k][ps_lo], 3, 9) : 0;
            int wt_hi = (wall_pos[k][ps_hi] >= 0) ? kp_clamp_i(wall_thick[k][ps_hi], 3, 9) : 0;
            /* Clear the full +/-5 probe footprint of kp_seg_wall_closed_at past panel k's own
             * perpendicular border so zero-gutter 3-panel corner T-junctions stay closed! */
            int s_in_lo = (wall_pos[k][ps_lo] >= 0) ? (wall_pos[k][ps_lo] + wt_lo + 5) : 0;
            int s_in_hi = (wall_pos[k][ps_hi] >= 0) ? (wall_pos[k][ps_hi] - wt_hi - 5) : (s_lim - 1);
            int nz_lo = is_vert ? p_arr[k].nz_box.x0 : p_arr[k].nz_box.y0;
            int nz_hi = is_vert ? p_arr[k].nz_box.x1 : p_arr[k].nz_box.y1;
            if (out_s < 0 ? (best_wp - 2 < nz_lo) : (best_wp + 2 >= nz_hi)) continue;
            for (int s = c_lo; s < c_hi; s++) {
                int in_wall_span = (s >= wall_lo[k][side] && s < wall_hi[k][side]);
                int closed = 1;
                if (!inset_act[k] && in_wall_span) {
                    closed = kp_seg_wall_closed_at(g_eff, is_dark, w, h, is_vert, out_s, best_wp, s, wall_thick[k][side]);
                    /* At a 90-degree corner where `s` sits on panel `k`'s OWN perpendicular border,
                     * `in_clear` inside `kp_seg_wall_closed_at` probes panel `k`'s own perpendicular
                     * stroke; re-check interior clearance just inside the corner (`s_probe`) when
                     * border ink is unbroken at `s` so external corner T-junctions stay closed! */
                    if (!closed && s_in_lo <= s_in_hi && (s < s_in_lo || s > s_in_hi)) {
                        int s_probe = (s < s_in_lo) ? s_in_lo : s_in_hi;
                        int corner_lim = ((s < s_in_lo) ? wt_lo : wt_hi) + 7;
                        if (kp_abs_i(s - s_probe) <= corner_lim) {
                            int brd_ok = 0;
                            int ptw = kp_min_i(4, kp_clamp_i(wall_thick[k][side], 3, 9));
                            for (int tw_i = 0; tw_i <= ptw && !brd_ok; tw_i++) {
                                int pt = kp_clamp_i(best_wp - tw_i * out_s, 0, lim - 1);
                                size_t it = is_vert ? ((size_t)s * (size_t)w + (size_t)pt)
                                                    : ((size_t)pt * (size_t)w + (size_t)s);
                                uint8_t vt = g_eff[it];
                                if (is_dark ? (vt > 110u) : (vt < 145u)) brd_ok = 1;
                            }
                            if (brd_ok && kp_seg_wall_closed_at(g_eff, is_dark, w, h, is_vert, out_s, best_wp, s_probe, wall_thick[k][side])) {
                                closed = 1;
                            }
                        }
                    }
                    /* At a foreground 4-wall inset junction (`s == ins_lo - 1` or `s == ins_hi + 1`),
                     * `kp_seg_wall_closed_at`'s +/-1 probe touches the inset's perpendicular wall;
                     * if `best_wp` itself is unbroken and exterior-clear at `s` AND closed 1px further
                     * clear of the inset, keep `s` closed so no 1px mask needle leaks beside the inset! */
                    if (!closed) {
                        for (int a = 0; a < K && !closed; a++) {
                            if (a == k || !inset_act[a]) continue;
                            int ap0 = is_vert ? wall_pos[a][0] : wall_pos[a][2];
                            int ap1 = is_vert ? wall_pos[a][1] : wall_pos[a][3];
                            int as0 = is_vert ? wall_pos[a][2] : wall_pos[a][0];
                            int as1 = is_vert ? wall_pos[a][3] : wall_pos[a][1];
                            if (best_wp < ap0 - 4 || best_wp > ap1 + 4) continue;
                            if (s != as0 - 1 && s != as1 + 1) continue;
                            int s_clr = (s == as0 - 1) ? (as0 - 2) : (as1 + 2);
                            if (s_clr < 0 || s_clr >= s_lim) continue;
                            int ptw = kp_min_i(4, kp_clamp_i(wall_thick[k][side], 3, 9));
                            int has_i = 0;
                            uint8_t vw = is_dark ? 0u : 255u;
                            for (int tw_i = 0; tw_i <= ptw; tw_i++) {
                                int pt = kp_clamp_i(best_wp - tw_i * out_s, 0, lim - 1);
                                size_t it = is_vert ? ((size_t)s * (size_t)w + (size_t)pt)
                                                    : ((size_t)pt * (size_t)w + (size_t)s);
                                uint8_t vt = g_eff[it];
                                if (is_dark ? (vt > 110u) : (vt < 145u)) {
                                    if (!has_i || (is_dark ? (vt > vw) : (vt < vw))) vw = vt;
                                    has_i = 1;
                                }
                            }
                            int pe1 = best_wp + out_s, pe2 = best_wp + 2 * out_s;
                            if (has_i && pe1 >= 0 && pe1 < lim && pe2 >= 0 && pe2 < lim) {
                                size_t ix1 = is_vert ? ((size_t)s * (size_t)w + (size_t)pe1)
                                                     : ((size_t)pe1 * (size_t)w + (size_t)s);
                                size_t ix2 = is_vert ? ((size_t)s * (size_t)w + (size_t)pe2)
                                                     : ((size_t)pe2 * (size_t)w + (size_t)s);
                                if ((kp_seg_wall_ext_clear(vw, g_eff[ix1], is_dark, 0)
                                     || kp_seg_wall_ext_clear(vw, g_eff[ix2], is_dark, 0))
                                    && kp_seg_wall_closed_at(g_eff, is_dark, w, h, is_vert, out_s, best_wp, s_clr, wall_thick[k][side])) {
                                    closed = 1;
                                }
                            }
                        }
                    }
                }
                int hit_other = 0;
                for (int off = 2; ; off++) {
                    int cp = best_wp + off * out_s;
                    if (out_s < 0 ? (cp < nz_lo) : (cp >= nz_hi)) break;
                    if (cp < 0 || cp >= lim) break;
                    size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                         : ((size_t)cp * (size_t)w + (size_t)s);
                    if (pm_bits_cur && (pm_bits_cur[idx] & nh_k)) hit_other = 1;
                    if (atom_id && atom_id[idx] != 0) continue;
                    if (closed || hit_other) {
                        p_arr[k].pm[idx] = 0u;
                    }
                }
            }
        }
    }

    /* Pass 2b (exact-D1 Jordan-curve exterior wall non-penetration):
     * When framed panel `m` has a verified closed thin drawn border wall (`wall_is_thin[m][side]`),
     * any non-host neighbor `k` (including a borderless full-bleed panel!) whose mask bulges
     * shallowly (<= 24px) across that closed wall into `m`'s interior has its penetrating skirt
     * cleared inside `m`'s wall and across any immediately adjacent pure page-background gutter! */
    for (int m = 0; m < K; m++) {
        uint32_t nh_m = non_host_mask[m];
        for (int side = 0; side < 4; side++) {
            int wp = wall_pos[m][side];
            if (wp < 0 || !wall_is_thin[m][side]) continue;
            int is_vert = (side < 2);
            int out_s = (side == 0 || side == 2) ? -1 : 1;
            int in_s = -out_s;
            int lim = is_vert ? w : h;
            int s_lo = wall_lo[m][side], s_hi = wall_hi[m][side];
            if (s_hi <= s_lo) continue;
            int wth = wall_thick[m][side];
            int cm = is_vert ? (p_arr[m].box.x0 + p_arr[m].box.x1) : (p_arr[m].box.y0 + p_arr[m].box.y1);
            int m_span = is_vert ? (p_arr[m].box.x1 - p_arr[m].box.x0) : (p_arr[m].box.y1 - p_arr[m].box.y0);
            int max_pen = kp_min_i(36, kp_max_i(24, m_span - 8));
            for (int k = 0; k < K; k++) {
                if (k == m || (inset_occ_mask[m] & (1u << (unsigned)k))) continue;
                /* Never run Pass 2b across an unresolved crossed opposing shared wall! */
                int opp = side ^ 1;
                if (wall_pos[k][opp] >= 0) {
                    int ck = is_vert ? (p_arr[k].box.x0 + p_arr[k].box.x1) : (p_arr[k].box.y0 + p_arr[k].box.y1);
                    int ov_mk = kp_min_i(s_hi, wall_hi[k][opp]) - kp_max_i(s_lo, wall_lo[k][opp]);
                    int diff_mk = (out_s > 0) ? (wp - wall_pos[k][opp]) : (wall_pos[k][opp] - wp);
                    if (ov_mk >= 24 && diff_mk >= 0 && diff_mk <= 16
                        && ((out_s > 0) ? (cm < ck) : (cm > ck))) continue;
                }
                int k_lo = is_vert ? p_arr[k].nz_box.x0 : p_arr[k].nz_box.y0;
                int k_hi = is_vert ? p_arr[k].nz_box.x1 : p_arr[k].nz_box.y1;
                if (wp < k_lo || wp >= k_hi) continue;
                int ks_lo = kp_max_i(s_lo, is_vert ? p_arr[k].nz_box.y0 : p_arr[k].nz_box.x0);
                int ks_hi = kp_min_i(s_hi, is_vert ? p_arr[k].nz_box.y1 : p_arr[k].nz_box.x1);
                if (ks_hi <= ks_lo) continue;
                for (int s = ks_lo; s < ks_hi; s++) {
                    size_t i_wp = is_vert ? ((size_t)s * (size_t)w + (size_t)wp)
                                          : ((size_t)wp * (size_t)w + (size_t)s);
                    if (p_arr[k].pm[i_wp] == 0u) continue;
                    /* Require `k` to approach from OUTSIDE `m`'s wall (`wp + out_s`) and terminate
                     * shallowly (<= max_pen) inside `m`'s interior! */
                    int p_out1 = wp + out_s;
                    if (p_out1 < 0 || p_out1 >= lim) continue;
                    size_t i_out1 = is_vert ? ((size_t)s * (size_t)w + (size_t)p_out1)
                                            : ((size_t)p_out1 * (size_t)w + (size_t)s);
                    if (p_arr[k].pm[i_out1] == 0u) continue;
                    int pen = -1;
                    for (int off = 1; off <= max_pen; off++) {
                        int cp = wp + off * in_s;
                        if (cp < 0 || cp >= lim) { pen = off; break; }
                        size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                             : ((size_t)cp * (size_t)w + (size_t)s);
                        if (p_arr[k].pm[idx] < 32u) { pen = off; break; }
                    }
                    if (pen <= 0) continue;
                    if (!kp_seg_wall_closed_at(g_eff, is_dark, w, h, is_vert, out_s, wp, s, wth)) continue;
                    for (int off = 0; off < 56; off++) {
                        int cp = wp + off * in_s;
                        if (cp < 0 || cp >= lim) break;
                        size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                             : ((size_t)cp * (size_t)w + (size_t)s);
                        if (off >= pen && (p_arr[k].pm[idx] == 0u || p_arr[k].pm[idx] >= 32u)) break;
                        if (atom_id && atom_id[idx] != 0) continue;
                        p_arr[k].pm[idx] = 0u;
                    }
                    /* Floor `m`'s own verified closed drawn border ink so 0px-flush borderless
                     * panels never split `m`'s border 50/50 in Stage 4 geodesic/PDHG! */
                    for (int off = 0; off < wth; off++) {
                        int cp = wp + off * in_s;
                        if (cp < 0 || cp >= lim) break;
                        size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                             : ((size_t)cp * (size_t)w + (size_t)s);
                        if (atom_id && atom_id[idx] != 0) continue;
                        uint8_t gv = g_eff[idx];
                        if ((is_dark ? (gv > 110u) : (gv < 145u)) && p_arr[m].pm[idx] < 220u) {
                            p_arr[m].pm[idx] = 220u;
                            int px_m = is_vert ? cp : s, py_m = is_vert ? s : cp;
                            if (px_m < p_arr[m].nz_box.x0) p_arr[m].nz_box.x0 = px_m;
                            if (px_m + 1 > p_arr[m].nz_box.x1) p_arr[m].nz_box.x1 = px_m + 1;
                            if (py_m < p_arr[m].nz_box.y0) p_arr[m].nz_box.y0 = py_m;
                            if (py_m + 1 > p_arr[m].nz_box.y1) p_arr[m].nz_box.y1 = py_m + 1;
                        }
                    }
                    if (nh_m & (1u << (unsigned)k)) {
                        for (int off = 1; off <= 24; off++) {
                            int cp = wp + off * out_s;
                            if (cp < 0 || cp >= lim) break;
                            size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)cp)
                                                 : ((size_t)cp * (size_t)w + (size_t)s);
                            if (atom_id && atom_id[idx] != 0) break;
                            uint8_t gv = g_eff[idx];
                            if (!(is_dark ? (gv <= 38u) : (gv >= 215u))) break;
                            p_arr[k].pm[idx] = 0u;
                        }
                    }
                }
            }
        }
    }
    free(pm_bits_r2);

    /* Pass 3 (order-independent & transitive on nested insets A < B < C!):
     * Handles both 4-wall framed insets (`inset_act[a]`) AND 3-wall framed insets (`is_inset[a][b]`
     * with >= 3 verified thin drawn walls whose open side is bounded by the traced perpendicular
     * wall endpoints!). Step 3a floors inset interiors FIRST; Step 3b zeroes larger hosts SECOND. */
    int p3_box[KP_SEG_MAX_PANELS][4];
    uint8_t p3_act[KP_SEG_MAX_PANELS];
    memset(p3_act, 0, sizeof(p3_act));
    for (int a = 0; a < K; a++) {
        if (inset_act[a]) {
            p3_box[a][0] = wall_pos[a][0]; p3_box[a][1] = wall_pos[a][1] + 1;
            p3_box[a][2] = wall_pos[a][2]; p3_box[a][3] = wall_pos[a][3] + 1;
            p3_act[a] = 1u;
            continue;
        }
        int nw_thin = (wall_pos[a][0] >= 0 && wall_is_thin[a][0])
                    + (wall_pos[a][1] >= 0 && wall_is_thin[a][1])
                    + (wall_pos[a][2] >= 0 && wall_is_thin[a][2])
                    + (wall_pos[a][3] >= 0 && wall_is_thin[a][3]);
        if (nw_thin < 3 || !is_inset) continue;
        int a_has_host = 0;
        for (int b = 0; b < K; b++) if (is_inset[a * KP_SEG_MAX_PANELS + b]) { a_has_host = 1; break; }
        if (!a_has_host) continue;
        int ix0 = (wall_pos[a][0] >= 0) ? wall_pos[a][0]
                : kp_max_i(p_arr[a].box.x0, kp_max_i(wall_lo[a][2], wall_lo[a][3]));
        int ix1 = (wall_pos[a][1] >= 0) ? (wall_pos[a][1] + 1)
                : kp_min_i(p_arr[a].box.x1, kp_min_i(wall_hi[a][2], wall_hi[a][3]));
        int iy0 = (wall_pos[a][2] >= 0) ? wall_pos[a][2]
                : kp_max_i(p_arr[a].box.y0, kp_max_i(wall_lo[a][0], wall_lo[a][1]));
        int iy1 = (wall_pos[a][3] >= 0) ? (wall_pos[a][3] + 1)
                : kp_min_i(p_arr[a].box.y1, kp_min_i(wall_hi[a][0], wall_hi[a][1]));
        if (ix1 > ix0 + 16 && iy1 > iy0 + 16) {
            p3_box[a][0] = ix0; p3_box[a][1] = ix1;
            p3_box[a][2] = iy0; p3_box[a][3] = iy1;
            p3_act[a] = 2u;
        }
    }
    for (int a = 0; a < K; a++) {
        if (!p3_act[a]) continue;
        int ix0 = p3_box[a][0], ix1 = p3_box[a][1];
        int iy0 = p3_box[a][2], iy1 = p3_box[a][3];
        if (ix0 < p_arr[a].nz_box.x0) p_arr[a].nz_box.x0 = ix0;
        if (ix1 > p_arr[a].nz_box.x1) p_arr[a].nz_box.x1 = ix1;
        if (iy0 < p_arr[a].nz_box.y0) p_arr[a].nz_box.y0 = iy0;
        if (iy1 > p_arr[a].nz_box.y1) p_arr[a].nz_box.y1 = iy1;
        for (int y = iy0; y < iy1; y++) {
            size_t row = (size_t)y * (size_t)w;
            for (int x = ix0; x < ix1; x++) {
                size_t idx = row + (size_t)x;
                if (atom_id && atom_id[idx] != 0) continue;
                int sub_owned = 0;
                if (is_inset) {
                    for (int c = 0; c < K; c++) {
                        if (is_inset[c * KP_SEG_MAX_PANELS + a] && p_arr[c].pm[idx] >= 128u) {
                            sub_owned = 1;
                            break;
                        }
                    }
                }
                if (!sub_owned && p_arr[a].pm[idx] < 220u) p_arr[a].pm[idx] = 220u;
            }
        }
    }
    for (int a = 0; a < K; a++) {
        if (!p3_act[a]) continue;
        int ix0 = p3_box[a][0], ix1 = p3_box[a][1];
        int iy0 = p3_box[a][2], iy1 = p3_box[a][3];
        for (int b = 0; b < K; b++) {
            if (b == a) continue;
            if (p3_act[a] == 2u && (!is_inset || !is_inset[a * KP_SEG_MAX_PANELS + b])) continue;
            if (p_arr[a].area * 100LL >= 55LL * p_arr[b].area) continue;
            for (int y = iy0; y < iy1; y++) {
                size_t row = (size_t)y * (size_t)w;
                for (int x = ix0; x < ix1; x++) {
                    size_t idx = row + (size_t)x;
                    if (atom_id && atom_id[idx] != 0) continue;
                    p_arr[b].pm[idx] = 0u;
                }
            }
        }
    }

    /* Pass 4 (exact-D1 order-independent): reinforce each panel's verified unbroken border stroke
     * [best_wp .. best_wp - 8*out_s] using a read-only occupancy check on wall strips only! */
    typedef struct { size_t idx; uint8_t k; } kp_p4_write_t;
    size_t p4_cap = 0u;
    for (int k = 0; k < K; k++) {
        for (int side = 0; side < 4; side++) {
            if (wall_pos[k][side] >= 0 && wall_hi[k][side] > wall_lo[k][side]) {
                p4_cap += (size_t)(wall_hi[k][side] - wall_lo[k][side]) * 9u;
            }
        }
    }
    kp_p4_write_t *p4_buf = (p4_cap > 0u) ? (kp_p4_write_t *)kp_malloc_n(p4_cap, sizeof(kp_p4_write_t)) : NULL;
    size_t p4_n = 0u;
    if (p4_buf) {
        for (int k = 0; k < K; k++) {
            for (int side = 0; side < 4; side++) {
                int best_wp = wall_pos[k][side];
                if (best_wp < 0) continue;
                int is_vert = (side < 2);
                int out_s = (side == 0 || side == 2) ? -1 : 1;
                int lim = is_vert ? w : h;
                for (int s = wall_lo[k][side]; s < wall_hi[k][side]; s++) {
                    int in_stroke = 0;
                    for (int tw_i = 0; tw_i <= 8; tw_i++) {
                        int pt = best_wp - tw_i * out_s;
                        if (pt < 0 || pt >= lim) break;
                        size_t idx = is_vert ? ((size_t)s * (size_t)w + (size_t)pt)
                                             : ((size_t)pt * (size_t)w + (size_t)s);
                        if (atom_id && atom_id[idx] != 0) break;
                        uint8_t vt = g_eff[idx];
                        if (!(is_dark ? (vt > 110u) : (vt < 145u))) {
                            if (in_stroke || tw_i >= 2) break;
                            continue;
                        }
                        in_stroke = 1;
                        if (p_arr[k].pm[idx] >= 220u) continue;
                        int contested = 0;
                        for (int m = 0; m < K; m++) {
                            if (m != k && p_arr[m].pm[idx] >= 128u) { contested = 1; break; }
                        }
                        if (!contested && p4_n < p4_cap) {
                            p4_buf[p4_n].idx = idx;
                            p4_buf[p4_n].k = (uint8_t)k;
                            p4_n++;
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < p4_n; i++) {
            uint8_t kk = p4_buf[i].k;
            size_t idx = p4_buf[i].idx;
            p_arr[kk].pm[idx] = 220u;
            int py = (int)(idx / (size_t)w), px_i = (int)(idx - (size_t)py * (size_t)w);
            if (px_i < p_arr[kk].nz_box.x0) p_arr[kk].nz_box.x0 = px_i;
            if (px_i + 1 > p_arr[kk].nz_box.x1) p_arr[kk].nz_box.x1 = px_i + 1;
            if (py < p_arr[kk].nz_box.y0) p_arr[kk].nz_box.y0 = py;
            if (py + 1 > p_arr[kk].nz_box.y1) p_arr[kk].nz_box.y1 = py + 1;
        }
        free(p4_buf);
    }
}

static inline int8_t kp_cav_eval_pixel(
    const int8_t *cav_owner, int x, int y, int w, int h, size_t gi,
    int K, const int *wall_pos,
    const uint8_t ins_has_guard[KP_SEG_MAX_PANELS],
    const int *ins_guard,
    const uint8_t *is_inset, const kp_spmask_t *p_arr
) {
    int8_t cand = -1;
    int conflict = 0;
    int8_t nvs[4];
    int nn = 0;
    if (x > 0) nvs[nn++] = cav_owner[gi - 1u];
    if (x + 1 < w) nvs[nn++] = cav_owner[gi + 1u];
    if (y > 0) nvs[nn++] = cav_owner[gi - (size_t)w];
    if (y + 1 < h) nvs[nn++] = cav_owner[gi + (size_t)w];
    for (int ni = 0; ni < nn; ni++) {
        int8_t nv = nvs[ni];
        if (nv == -2) { conflict = 1; break; }
        if (nv >= 0) {
            int8_t n_dom = (int8_t)(nv & 63);
            if (cand < 0) cand = nv;
            else if ((cand & 63) != n_dom) { conflict = 1; break; }
            else if ((cand & 64) && !(nv & 64)) cand = nv;
        }
    }
    if (conflict) return -2;
    if (cand < 0) return -1;
    int dom = (int)(cand & 63);
    if (wall_pos[dom * 4 + 0] >= 0 && x < wall_pos[dom * 4 + 0]) return -1;
    if (wall_pos[dom * 4 + 1] >= 0 && x > wall_pos[dom * 4 + 1]) return -1;
    if (wall_pos[dom * 4 + 2] >= 0 && y < wall_pos[dom * 4 + 2]) return -1;
    if (wall_pos[dom * 4 + 3] >= 0 && y > wall_pos[dom * 4 + 3]) return -1;
    for (int a = 0; a < K; a++) {
        if (a == dom) continue;
        if ((ins_has_guard[a] == 1u
             || (ins_has_guard[a] == 2u && is_inset && is_inset[a * KP_SEG_MAX_PANELS + dom]))
            && x >= ins_guard[a * 4 + 0] && x <= ins_guard[a * 4 + 1]
            && y >= ins_guard[a * 4 + 2] && y <= ins_guard[a * 4 + 3]) {
            return -1;
        } else if (is_inset && is_inset[a * KP_SEG_MAX_PANELS + dom]
                   && p_arr[a].pm[gi] >= 32u) {
            return -1;
        } else if (p_arr[a].pm[gi] >= 148u) {
            return -1;
        }
    }
    return cand;
}

/* Exact-D1 Enclosed Drawn-Frame Cavity Mask Completion:
 * When a coarse neural mask fades inside a narrow panel corner or inset-adjacent corridor
 * completely sealed by drawn frame borders (topologically unreachable from the page exterior),
 * hole-fill the strictly single-panel-dominated (>= 95%) enclosed cavity and its adjacent
 * <= 2px inner frame border so screentone dots and border corners never drop to background
 * or leak to a neighboring panel across the closed frame wall! */
void kp_seg_complete_enclosed_cavities(
    const uint8_t *g_eff, int is_dark, int w, int h,
    kp_spmask_t *p_arr, int K, const int32_t *atom_id,
    const uint8_t *is_inset,
    const int *wall_pos,
    const uint8_t inset_act[KP_SEG_MAX_PANELS],
    int32_t *scratch_i32, uint8_t *scratch_u8_a, uint8_t *scratch_u8_b
) {
    if (K <= 0 || w <= 0 || h <= 0) return;
    size_t np = (size_t)w * (size_t)h;
    uint8_t *cav_bar = scratch_u8_a;
    uint8_t *cav_enc = scratch_u8_b;
    int32_t *cav_lbl = scratch_i32;
    if (!cav_bar || !cav_enc || !cav_lbl) return;
    if (atom_id) {
        if (is_dark) {
            for (size_t i = 0; i < np; i++) cav_bar[i] = (atom_id[i] != 0 || g_eff[i] > 190u) ? 1u : 0u;
        } else {
            for (size_t i = 0; i < np; i++) cav_bar[i] = (atom_id[i] != 0 || g_eff[i] < 60u) ? 1u : 0u;
        }
    } else {
        if (is_dark) {
            for (size_t i = 0; i < np; i++) cav_bar[i] = (g_eff[i] > 190u) ? 1u : 0u;
        } else {
            for (size_t i = 0; i < np; i++) cav_bar[i] = (g_eff[i] < 60u) ? 1u : 0u;
        }
    }
    if (flood_fill_exterior_u8(cav_bar, NULL, cav_enc, w, h) != 0) return;
    /* Keep strictly open enclosed interiors (exclude `cav_bar` border pixels themselves) so
     * 0px-gutter touching panels never fuse and wall reinforcement stays strictly inside `cav_bar`! */
    for (size_t i = 0; i < np; i++) {
        if (cav_bar[i]) cav_enc[i] = 0u;
    }
    int n_cav = 0;
    int *cbox = kp_seg_cc_label_dyn(cav_enc, w, h, cav_lbl, 1024, 65536, &n_cav);
    if (!cbox) return;
    if (n_cav <= 0) { free(cbox); return; }

    /* 2-Pass Order-Independent Exact-D1 Jacobi Completion (lazily allocates `cav_owner` ONLY
     * when >= 1 cavity actually requires boosting — zero 1.4MB page-fault cost on clean pages!):
     * Pass A evaluates every disjoint enclosed cavity strictly read-only against pre-mutation `p_arr`
     * and stamps accepted open-interior pixels into `cav_owner` (-1 = none, 0..K-1 = owner);
     * Pass B runs a synchronous 3-step 4-connected wavefront STRICTLY inside `cav_bar` (impossible
     * to jump across even a 1px white gutter, marking multi-panel collisions as contested -2);
     * Pass C commits `cav_owner >= 0` to `p_arr` and updates tight boxes! */
    typedef struct { int32_t cid; int bx0, by0, bx1, by1; int8_t dom; } kp_clean_cav_t;
    kp_clean_cav_t *clean_cavs = NULL;
    int n_clean = 0, cap_clean = 0;
    int8_t *cav_owner = NULL;
    int any_boost = 0;
    int ubx0 = w, uby0 = h, ubx1 = 0, uby1 = 0;

    /* Precompute 2.5D Z-order guard boxes for all 3-wall or 4-wall insets */
    int ins_guard[KP_SEG_MAX_PANELS][4];
    uint8_t ins_has_guard[KP_SEG_MAX_PANELS];
    memset(ins_has_guard, 0, sizeof(ins_has_guard));
    for (int a = 0; a < K; a++) {
        int nw = (wall_pos[a * 4 + 0] >= 0) + (wall_pos[a * 4 + 1] >= 0)
               + (wall_pos[a * 4 + 2] >= 0) + (wall_pos[a * 4 + 3] >= 0);
        if (inset_act[a]) {
            ins_guard[a][0] = wall_pos[a * 4 + 0];
            ins_guard[a][1] = wall_pos[a * 4 + 1];
            ins_guard[a][2] = wall_pos[a * 4 + 2];
            ins_guard[a][3] = wall_pos[a * 4 + 3];
            ins_has_guard[a] = 1u;
        } else if (nw >= 3) {
            ins_guard[a][0] = (wall_pos[a * 4 + 0] >= 0) ? wall_pos[a * 4 + 0] : p_arr[a].box.x0;
            ins_guard[a][1] = (wall_pos[a * 4 + 1] >= 0) ? wall_pos[a * 4 + 1] : (p_arr[a].box.x1 - 1);
            ins_guard[a][2] = (wall_pos[a * 4 + 2] >= 0) ? wall_pos[a * 4 + 2] : p_arr[a].box.y0;
            ins_guard[a][3] = (wall_pos[a * 4 + 3] >= 0) ? wall_pos[a * 4 + 3] : (p_arr[a].box.y1 - 1);
            ins_has_guard[a] = 2u;
        }
    }

    for (int ci = 0; ci < n_cav; ci++) {
        int bx0 = cbox[ci * 5 + 0], by0 = cbox[ci * 5 + 1];
        int bx1 = cbox[ci * 5 + 2], by1 = cbox[ci * 5 + 3];
        int ca = cbox[ci * 5 + 4];
        if (ca < 48) continue;
        /* Only test panels whose exact nonzero-mask envelope overlaps this cavity! */
        int ov_k[KP_SEG_MAX_PANELS];
        int n_ov = 0;
        for (int k = 0; k < K; k++) {
            kp_sbox_t bk = p_arr[k].box, nz = p_arr[k].nz_box;
            int kx0 = kp_min_i(bk.x0, nz.x0), ky0 = kp_min_i(bk.y0, nz.y0);
            int kx1 = kp_max_i(bk.x1, nz.x1), ky1 = kp_max_i(bk.y1, nz.y1);
            if (kx1 > bx0 && kx0 < bx1 && ky1 > by0 && ky0 < by1) {
                ov_k[n_ov++] = k;
            }
        }
        if (n_ov == 0) continue;
        int32_t cid = (int32_t)(ci + 1);
        int32_t pcnt[KP_SEG_MAX_PANELS], p180[KP_SEG_MAX_PANELS];
        memset(pcnt, 0, (size_t)K * sizeof(int32_t));
        memset(p180, 0, (size_t)K * sizeof(int32_t));
        int32_t tot_conf = 0;
        if (n_ov == 1) {
            int k0 = ov_k[0];
            const uint8_t *pm0 = p_arr[k0].pm;
            kp_sbox_t bk0 = p_arr[k0].box, nz0 = p_arr[k0].nz_box;
            int sy0 = kp_max_i(by0, kp_min_i(bk0.y0, nz0.y0));
            int sy1 = kp_min_i(by1, kp_max_i(bk0.y1, nz0.y1));
            int sx0 = kp_max_i(bx0, kp_min_i(bk0.x0, nz0.x0));
            int sx1 = kp_min_i(bx1, kp_max_i(bk0.x1, nz0.x1));
            int32_t c0 = 0, c180 = 0;
            for (int y = sy0; y < sy1; y++) {
                const int32_t *lr = cav_lbl + (size_t)y * (size_t)w;
                const uint8_t *pr = pm0 + (size_t)y * (size_t)w;
                for (int x = sx0; x < sx1; x++) {
                    if (lr[x] != cid) continue;
                    uint8_t pv = pr[x];
                    if (pv >= 180u) { c180++; c0++; }
                    else if (pv > 127u) c0++;
                }
            }
            pcnt[k0] = c0; p180[k0] = c180; tot_conf = c0;
        } else {
            for (int y = by0; y < by1; y++) {
                const int32_t *lr = cav_lbl + (size_t)y * (size_t)w;
                size_t row = (size_t)y * (size_t)w;
                for (int x = bx0; x < bx1; x++) {
                    if (lr[x] != cid) continue;
                    size_t p = row + (size_t)x;
                    int best_k = -1; uint8_t best_v = 127u;
                    for (int oi = 0; oi < n_ov; oi++) {
                        int k = ov_k[oi];
                        uint8_t pv = p_arr[k].pm[p];
                        if (pv >= 180u) p180[k]++;
                        if (pv > best_v) { best_v = pv; best_k = k; }
                    }
                    if (best_k >= 0) { pcnt[best_k]++; tot_conf++; }
                }
            }
        }
        int dom = -1;
        int32_t dom_cnt = 0, sec_cnt = 0;
        for (int k = 0; k < K; k++) {
            if (pcnt[k] > dom_cnt) { sec_cnt = dom_cnt; dom_cnt = pcnt[k]; dom = k; }
            else if (pcnt[k] > sec_cnt) { sec_cnt = pcnt[k]; }
        }
        if (dom < 0 || tot_conf <= 0) continue;
        /* Large cavities require >= 256 confident pixels (<= 3% runner-up); smaller inter-hatching
         * channels inside framed panels (48..255px) require >= 24 confident pixels and 0 runner-up! */
        if (ca >= 256) {
            if (dom_cnt < 256) continue;
            if ((int64_t)sec_cnt * 100LL > 3LL * (int64_t)tot_conf) continue;
        } else {
            if (dom_cnt < 24 || sec_cnt > 0) continue;
        }
        if ((int64_t)dom_cnt * 100LL < 95LL * (int64_t)tot_conf) continue;
        if ((int64_t)ca * 100LL > 250LL * kp_max_i64(1, p_arr[dom].area)) continue;
        int other_sig = 0;
        for (int q = 0; q < K; q++) {
            if (q == dom) continue;
            if (p_arr[q].area > 0 && (int64_t)pcnt[q] * 100LL >= 10LL * p_arr[q].area) {
                other_sig = 1;
                break;
            }
        }
        if (other_sig) continue;

        /* Record clean cavities as read-only competitors (stamped ONLY if any_boost triggers!) */
        if (p180[dom] >= ca) {
            if (n_clean >= cap_clean) {
                int nc = (cap_clean == 0) ? 32 : (cap_clean * 2);
                kp_clean_cav_t *tmp = (kp_clean_cav_t *)realloc(clean_cavs, (size_t)nc * sizeof(kp_clean_cav_t));
                if (tmp) { clean_cavs = tmp; cap_clean = nc; }
            }
            if (n_clean < cap_clean) {
                clean_cavs[n_clean].cid = cid;
                clean_cavs[n_clean].bx0 = bx0; clean_cavs[n_clean].by0 = by0;
                clean_cavs[n_clean].bx1 = bx1; clean_cavs[n_clean].by1 = by1;
                clean_cavs[n_clean].dom = (int8_t)dom;
                n_clean++;
            }
            continue;
        }
        if (!cav_owner) {
            cav_owner = (int8_t *)malloc(np);
            if (!cav_owner) { free(clean_cavs); free(cbox); return; }
            memset(cav_owner, -1, np);
        }

        /* Hole-fill `cid` inside its padded bbox so interior screentone dots & fine hatching
         * inside the sealed cavity receive full coverage together with their surrounding paper! */
        int rw = bx1 - bx0, rh = by1 - by0;
        int pw = rw + 2, ph = rh + 2;
        size_t psz = (size_t)pw * (size_t)ph;
        uint8_t *cpad = (uint8_t *)calloc(psz, 1u);
        uint8_t *cenc = (uint8_t *)malloc(psz);
        if (cpad && cenc) {
            for (int y = 0; y < rh; y++) {
                const int32_t *lr = cav_lbl + (size_t)(by0 + y) * (size_t)w + (size_t)bx0;
                uint8_t *pr = cpad + (size_t)(y + 1) * (size_t)pw + 1u;
                for (int x = 0; x < rw; x++) if (lr[x] == cid) pr[x] = 1u;
            }
            if (flood_fill_exterior_u8(cpad, NULL, cenc, pw, ph) == 0) {
                for (int y = 0; y < rh; y++) {
                    int gy = by0 + y;
                    size_t grow = (size_t)gy * (size_t)w;
                    for (int x = 0; x < rw; x++) {
                        size_t pi = (size_t)(y + 1) * (size_t)pw + (size_t)(x + 1);
                        if (!cpad[pi] && !cenc[pi]) continue;
                        int gx = bx0 + x;
                        size_t gi = grow + (size_t)gx;
                        if (atom_id && atom_id[gi] != 0) continue;
                        int blocked = 0;
                        for (int a = 0; a < K && !blocked; a++) {
                            if (a == dom) continue;
                            if ((ins_has_guard[a] == 1u
                                 || (ins_has_guard[a] == 2u && is_inset && is_inset[a * KP_SEG_MAX_PANELS + dom]))
                                && gx >= ins_guard[a][0] && gx <= ins_guard[a][1]
                                && gy >= ins_guard[a][2] && gy <= ins_guard[a][3]) {
                                blocked = 1;
                            } else if (is_inset && is_inset[a * KP_SEG_MAX_PANELS + dom]
                                       && p_arr[a].pm[gi] >= 32u) {
                                blocked = 1;
                            } else if (p_arr[a].pm[gi] >= 128u) {
                                blocked = 1;
                            }
                        }
                        if (blocked) continue;
                        int8_t cur_o = cav_owner[gi];
                        if (cur_o == -1) {
                            cav_owner[gi] = (int8_t)dom;
                            any_boost = 1;
                            if (gx < ubx0) ubx0 = gx;
                            if (gx + 1 > ubx1) ubx1 = gx + 1;
                            if (gy < uby0) uby0 = gy;
                            if (gy + 1 > uby1) uby1 = gy + 1;
                        } else if (cur_o != (int8_t)dom) {
                            cav_owner[gi] = -2;
                        }
                    }
                }
            }
        }
        free(cpad); free(cenc);
    }
    free(cbox);

    if (any_boost) {
        /* Stamp clean cavities as read-only wavefront competitors (`dom | 64`) BEFORE reusing `cav_lbl`! */
        for (int ci = 0; ci < n_clean; ci++) {
            int32_t cid = clean_cavs[ci].cid;
            int8_t tag = (int8_t)(clean_cavs[ci].dom | 64);
            for (int y = clean_cavs[ci].by0; y < clean_cavs[ci].by1; y++) {
                const int32_t *lr = cav_lbl + (size_t)y * (size_t)w;
                int8_t *orw = cav_owner + (size_t)y * (size_t)w;
                for (int x = clean_cavs[ci].bx0; x < clean_cavs[ci].bx1; x++) {
                    if (lr[x] == cid && orw[x] == -1) orw[x] = tag;
                }
            }
        }
        /* Pass B: Exact 0-ULP level-by-level frontier queue for the 7-step crisp drawn-border
         * wavefront inside `cav_bar` (plus 1 final 1px anti-alias edge step for g<205/g>50),
         * clamped inside each panel's snapped axis-aligned `wall_pos[dom]`, with symmetric
         * clean-cavity collision. Reuses dead `cav_enc` (scratch_u8_b) as per-step dedup stamp
         * and `cav_lbl` (scratch_i32) bytes [0..np) as `back_mark`. */
        int wx0 = kp_max_i(0, ubx0 - 8), wy0 = kp_max_i(0, uby0 - 8);
        int wx1 = kp_min_i(w, ubx1 + 8), wy1 = kp_min_i(h, uby1 + 8);
        int8_t *back_mark = (int8_t *)cav_lbl;
        uint8_t *q_stamp = cav_enc;
        for (int y = wy0; y < wy1; y++) {
            size_t row = (size_t)y * (size_t)w;
            memset(q_stamp + row + (size_t)wx0, 0, (size_t)(wx1 - wx0));
            memset(back_mark + row + (size_t)wx0, 0, (size_t)(wx1 - wx0));
        }
        size_t w_area = (size_t)(wx1 - wx0) * (size_t)(wy1 - wy0);
        size_t q_cap = (w_area > 4096u) ? 4096u : (size_t)kp_max_i(64, (int)w_area);
        size_t c_cap = 1024u;
        int32_t *q_cur = (int32_t *)kp_malloc_n(q_cap, sizeof(int32_t));
        int32_t *q_nxt = (int32_t *)kp_malloc_n(q_cap, sizeof(int32_t));
        int32_t *upd_i = (int32_t *)kp_malloc_n(q_cap, sizeof(int32_t));
        int8_t *upd_v = (int8_t *)kp_malloc_n(q_cap, 1u);
        int32_t *clean_bar = (int32_t *)kp_malloc_n(c_cap, sizeof(int32_t));
        size_t q_cur_n = 0u, q_nxt_cap = q_cap, upd_cap = q_cap, clean_bar_n = 0u;
        int q_ok = (q_cur && q_nxt && upd_i && upd_v && clean_bar);

        if (q_ok) {
            /* Seed step-0 frontier: every unclaimed `cav_bar` pixel in [wx0,wx1)x[wy0,wy1)
             * adjacent to any `cav_owner != -1` pixel (fast-skipping 8 zero bytes of `cav_bar`). */
            for (int y = wy0; y < wy1 && q_ok; y++) {
                size_t row = (size_t)y * (size_t)w;
                const uint8_t *br = cav_bar + row;
                int x = wx0;
                while (x < wx1) {
                    if (x + 8 <= wx1) {
                        uint64_t b8;
                        memcpy(&b8, br + x, 8u);
                        if (b8 == 0u) { x += 8; continue; }
                    }
                    if (!br[x]) { x++; continue; }
                    size_t gi = row + (size_t)x;
                    if (cav_owner[gi] == -1 && !(atom_id && atom_id[gi] != 0)) {
                        int has_n = (x > 0 && cav_owner[gi - 1u] != -1)
                                 || (x + 1 < w && cav_owner[gi + 1u] != -1)
                                 || (y > 0 && cav_owner[gi - (size_t)w] != -1)
                                 || (y + 1 < h && cav_owner[gi + (size_t)w] != -1);
                        if (has_n) {
                            if (q_cur_n >= q_cap) {
                                size_t nc = q_cap * 2u;
                                int32_t *nq = (int32_t *)realloc(q_cur, nc * sizeof(int32_t));
                                if (!nq) { q_ok = 0; break; }
                                q_cur = nq; q_cap = nc;
                            }
                            q_cur[q_cur_n++] = (int32_t)gi;
                            q_stamp[gi] = 1u;
                        }
                    }
                    x++;
                }
            }

            /* Steps 0..6: exact synchronous level-by-level propagation strictly inside `cav_bar` */
            for (int step = 0; step < 7 && q_cur_n > 0u && q_ok; step++) {
                size_t n_upd = 0u;
                for (size_t qi = 0u; qi < q_cur_n; qi++) {
                    size_t gi = (size_t)q_cur[qi];
                    if (cav_owner[gi] != -1) continue;
                    int y = (int)(gi / (size_t)w);
                    int x = (int)(gi - (size_t)y * (size_t)w);
                    int8_t out_v = kp_cav_eval_pixel(cav_owner, x, y, w, h, gi, K, wall_pos,
                                                     ins_has_guard, &ins_guard[0][0], is_inset, p_arr);
                    if (out_v != -1) {
                        if (n_upd >= upd_cap) {
                            size_t nc = upd_cap * 2u;
                            int32_t *ni_a = (int32_t *)realloc(upd_i, nc * sizeof(int32_t));
                            int8_t *nv_a = ni_a ? (int8_t *)realloc(upd_v, nc) : NULL;
                            if (!ni_a || !nv_a) {
                                if (ni_a) upd_i = ni_a;
                                if (nv_a) upd_v = nv_a;
                                q_ok = 0; break;
                            }
                            upd_i = ni_a; upd_v = nv_a; upd_cap = nc;
                        }
                        upd_i[n_upd] = (int32_t)gi;
                        upd_v[n_upd] = out_v;
                        n_upd++;
                    }
                }
                if (!q_ok || n_upd == 0u) break;
                size_t q_nxt_n = 0u;
                uint8_t nst = (uint8_t)(step + 2);
                for (size_t ui = 0u; ui < n_upd && q_ok; ui++) {
                    size_t gi = (size_t)upd_i[ui];
                    int8_t ov = upd_v[ui];
                    cav_owner[gi] = ov;
                    if (ov >= 64) {
                        if (clean_bar_n >= c_cap) {
                            size_t nc = c_cap * 2u;
                            int32_t *ncb = (int32_t *)realloc(clean_bar, nc * sizeof(int32_t));
                            if (!ncb) { q_ok = 0; break; }
                            clean_bar = ncb; c_cap = nc;
                        }
                        clean_bar[clean_bar_n++] = (int32_t)gi;
                    }
                    if (step < 6) {
                        int y = (int)(gi / (size_t)w);
                        int x = (int)(gi - (size_t)y * (size_t)w);
                        size_t nbrs[4];
                        int nn = 0;
                        if (x > wx0) nbrs[nn++] = gi - 1u;
                        if (x + 1 < wx1) nbrs[nn++] = gi + 1u;
                        if (y > wy0) nbrs[nn++] = gi - (size_t)w;
                        if (y + 1 < wy1) nbrs[nn++] = gi + (size_t)w;
                        for (int ni = 0; ni < nn; ni++) {
                            size_t nidx = nbrs[ni];
                            if (cav_owner[nidx] == -1 && cav_bar[nidx] && q_stamp[nidx] != nst
                                && !(atom_id && atom_id[nidx] != 0)) {
                                if (q_nxt_n >= q_nxt_cap) {
                                    size_t nc = q_nxt_cap * 2u;
                                    int32_t *nq = (int32_t *)realloc(q_nxt, nc * sizeof(int32_t));
                                    if (!nq) { q_ok = 0; break; }
                                    q_nxt = nq; q_nxt_cap = nc;
                                }
                                q_stamp[nidx] = nst;
                                q_nxt[q_nxt_n++] = (int32_t)nidx;
                            }
                        }
                    }
                }
                int32_t *swp = q_cur; q_cur = q_nxt; q_nxt = swp;
                size_t swc = q_cap; q_cap = q_nxt_cap; q_nxt_cap = swc;
                q_cur_n = q_nxt_n;
            }

            /* Step 7 (`aa_step = 1`): single read-only scan collecting updates without full-window memcpy */
            if (q_ok) {
                size_t n_upd = 0u;
                for (int y = wy0; y < wy1 && q_ok; y++) {
                    size_t row = (size_t)y * (size_t)w;
                    const uint8_t *gr = g_eff + row;
                    for (int x = wx0; x < wx1; x++) {
                        size_t gi = row + (size_t)x;
                        if (cav_owner[gi] != -1 || (atom_id && atom_id[gi] != 0)) continue;
                        if (!cav_bar[gi] && !(is_dark ? (gr[x] > 50u) : (gr[x] < 205u))) continue;
                        int8_t out_v = kp_cav_eval_pixel(cav_owner, x, y, w, h, gi, K, wall_pos,
                                                         ins_has_guard, &ins_guard[0][0], is_inset, p_arr);
                        if (out_v != -1) {
                            if (n_upd >= upd_cap) {
                                size_t nc = upd_cap * 2u;
                                int32_t *ni_a = (int32_t *)realloc(upd_i, nc * sizeof(int32_t));
                                int8_t *nv_a = ni_a ? (int8_t *)realloc(upd_v, nc) : NULL;
                                if (!ni_a || !nv_a) {
                                    if (ni_a) upd_i = ni_a;
                                    if (nv_a) upd_v = nv_a;
                                    q_ok = 0; break;
                                }
                                upd_i = ni_a; upd_v = nv_a; upd_cap = nc;
                            }
                            upd_i[n_upd] = (int32_t)gi;
                            upd_v[n_upd] = out_v;
                            n_upd++;
                        }
                    }
                }
                for (size_t ui = 0u; ui < n_upd && q_ok; ui++) {
                    size_t gi = (size_t)upd_i[ui];
                    int8_t ov = upd_v[ui];
                    cav_owner[gi] = ov;
                    if (ov >= 64 && cav_bar[gi]) {
                        if (clean_bar_n >= c_cap) {
                            size_t nc = c_cap * 2u;
                            int32_t *ncb = (int32_t *)realloc(clean_bar, nc * sizeof(int32_t));
                            if (!ncb) { q_ok = 0; break; }
                            clean_bar = ncb; c_cap = nc;
                        }
                        clean_bar[clean_bar_n++] = (int32_t)gi;
                    }
                }
            }

            /* Exact 0-ULP 7-step backward wave strictly over `clean_bar` rim pixels (zero full-window scans!) */
            if (q_ok && clean_bar_n > 0u) {
                q_cur_n = 0u;
                for (size_t ci = 0u; ci < clean_bar_n && q_ok; ci++) {
                    size_t gi = (size_t)clean_bar[ci];
                    int8_t ov = cav_owner[gi];
                    if (ov < 64 || !cav_bar[gi]) continue;
                    int y = (int)(gi / (size_t)w);
                    int x = (int)(gi - (size_t)y * (size_t)w);
                    int8_t dom = (int8_t)(ov & 63);
                    int touch_rival = 0;
                    int8_t nvs[4];
                    int nn = 0;
                    if (x > wx0) nvs[nn++] = cav_owner[gi - 1u];
                    if (x + 1 < wx1) nvs[nn++] = cav_owner[gi + 1u];
                    if (y > wy0) nvs[nn++] = cav_owner[gi - (size_t)w];
                    if (y + 1 < wy1) nvs[nn++] = cav_owner[gi + (size_t)w];
                    for (int ni = 0; ni < nn; ni++) {
                        int8_t nv = nvs[ni];
                        if (nv == -2 || (nv >= 0 && !(nv & 64) && (nv & 63) != dom)) {
                            touch_rival = 1;
                            break;
                        }
                    }
                    if (touch_rival) {
                        back_mark[gi] = 1;
                        if (q_cur_n >= q_cap) {
                            size_t nc = q_cap * 2u;
                            int32_t *nq = (int32_t *)realloc(q_cur, nc * sizeof(int32_t));
                            if (!nq) { q_ok = 0; break; }
                            q_cur = nq; q_cap = nc;
                        }
                        q_cur[q_cur_n++] = (int32_t)gi;
                    }
                }
                for (int s = 1; s < 7 && q_cur_n > 0u && q_ok; s++) {
                    size_t q_nxt_n = 0u;
                    for (size_t qi = 0u; qi < q_cur_n && q_ok; qi++) {
                        size_t gi = (size_t)q_cur[qi];
                        int8_t ov = cav_owner[gi];
                        int y = (int)(gi / (size_t)w);
                        int x = (int)(gi - (size_t)y * (size_t)w);
                        size_t nbrs[4];
                        int nn = 0;
                        if (x > wx0) nbrs[nn++] = gi - 1u;
                        if (x + 1 < wx1) nbrs[nn++] = gi + 1u;
                        if (y > wy0) nbrs[nn++] = gi - (size_t)w;
                        if (y + 1 < wy1) nbrs[nn++] = gi + (size_t)w;
                        for (int ni = 0; ni < nn; ni++) {
                            size_t nidx = nbrs[ni];
                            if (cav_owner[nidx] == ov && cav_bar[nidx] && back_mark[nidx] == 0) {
                                back_mark[nidx] = (int8_t)(s + 1);
                                if (q_nxt_n >= q_nxt_cap) {
                                    size_t nc = q_nxt_cap * 2u;
                                    int32_t *nq = (int32_t *)realloc(q_nxt, nc * sizeof(int32_t));
                                    if (!nq) { q_ok = 0; break; }
                                    q_nxt = nq; q_nxt_cap = nc;
                                }
                                q_nxt[q_nxt_n++] = (int32_t)nidx;
                            }
                        }
                    }
                    int32_t *swp = q_cur; q_cur = q_nxt; q_nxt = swp;
                    size_t swc = q_cap; q_cap = q_nxt_cap; q_nxt_cap = swc;
                    q_cur_n = q_nxt_n;
                }
            }
        }
        free(q_cur); free(q_nxt); free(upd_i); free(upd_v); free(clean_bar);

        /* Pass C: Commit ONLY when wavefront completed without OOM (preserving exact-D1 symmetry!) */
        if (q_ok) {
            const uint64_t all_neg1 = 0xFFFFFFFFFFFFFFFFULL;
            for (int y = wy0; y < wy1; y++) {
                size_t row = (size_t)y * (size_t)w;
                const uint8_t *gr = g_eff + row;
                const int8_t *orw = cav_owner + row;
                int x = wx0;
                while (x < wx1) {
                    if (x + 8 <= wx1) {
                        uint64_t o8;
                        memcpy(&o8, orw + x, 8u);
                        if (o8 == all_neg1) { x += 8; continue; }
                    }
                    int8_t ov = orw[x];
                    if (ov < 0) { x++; continue; }
                    size_t gi = row + (size_t)x;
                    if ((ov & 64) && back_mark[gi] == 0) { x++; continue; }
                    int dom = (int)(ov & 63);
                    if (dom >= K) { x++; continue; }
                    if (p_arr[dom].pm[gi] < 200u) {
                        p_arr[dom].pm[gi] = 200u;
                        if (x < p_arr[dom].box.x0) p_arr[dom].box.x0 = x;
                        if (x + 1 > p_arr[dom].box.x1) p_arr[dom].box.x1 = x + 1;
                        if (y < p_arr[dom].box.y0) p_arr[dom].box.y0 = y;
                        if (y + 1 > p_arr[dom].box.y1) p_arr[dom].box.y1 = y + 1;
                        if (x < p_arr[dom].nz_box.x0) p_arr[dom].nz_box.x0 = x;
                        if (x + 1 > p_arr[dom].nz_box.x1) p_arr[dom].nz_box.x1 = x + 1;
                        if (y < p_arr[dom].nz_box.y0) p_arr[dom].nz_box.y0 = y;
                        if (y + 1 > p_arr[dom].nz_box.y1) p_arr[dom].nz_box.y1 = y + 1;
                    }
                    int is_bink = cav_bar[gi] || (is_dark ? (gr[x] > 50u) : (gr[x] < 205u));
                    uint8_t clr_thr = is_bink ? 148u : 128u;
                    for (int q = 0; q < K; q++) {
                        if (q == dom || inset_act[q]) continue;
                        if (is_inset && is_inset[q * KP_SEG_MAX_PANELS + dom]) continue;
                        if (p_arr[q].pm[gi] < clr_thr) p_arr[q].pm[gi] = 0u;
                    }
                    x++;
                }
            }
        }
    }
    free(clean_cavs);
    free(cav_owner);
}

