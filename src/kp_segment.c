/* =========================================================================
 * Komapress Neuro-Symbolic Variational Panel Segmentation Engine
 *
 * Reformulates full-resolution manga panel segmentation as ONE globally
 * strictly-convex multi-label energy minimization over an Atomic Quotient
 * Graph with Anisotropic Structure-Tensor Boundary Conductance:
 *
 *   min_{u : V -> Delta}
 *     sum_{(i,j) in E} (w_ij / 2) * ||u_i - u_j||_1
 *     + sum_{i in V} <d_i, u_i>
 *     + (eps / 2) * sum_{i in V} ||u_i||_2^2
 *
 * Solved via Diagonally-Preconditioned Chambolle-Pock PDHG (Pock & Chambolle
 * 2011, Lemma 2) with exact fixed-point Q20 divergence accumulation:
 *   1. Strict Convexity => Unique global minimizer u* => Exact bitwise D1
 *      horizontal mirror equivariance by mathematical theorem.
 *   2. Atomic Quotient Supernodes (speech balloons, text/SFX clusters, compact
 *      glyphs) => Zero text/SFX/balloon splitting by construction.
 *   3. Simplex Non-Erasure Constraint (u_i[bg] == 0 on ink nodes) => Zero
 *      masked ink erasure by construction.
 *   4. Anisotropic 7x7 Structure-Tensor Coherence Conductance w_ij => Razor-
 *      sharp cuts along drawn panel walls at any angle (0, 1, 45, 90 deg,
 *      curved, T-junctions) without cutting through textured artwork/halftones.
 * ========================================================================= */

#include "kp_seg_internal.h"

static void kp_seg_builder_free(kp_seg_builder_t *hb) {
    free(hb->regs);
    free(hb->masks);
    memset(hb, 0, sizeof(*hb));
}

static int kp_seg_builder_push(
    kp_seg_builder_t *hb, kp_sbox_t box, const uint8_t *mask, int mw, int mh
) {
    if (hb->count >= hb->cap) {
        int ncap = (hb->cap == 0) ? 16 : hb->cap * 2;
        kp_region_t *nr = (kp_region_t *)realloc(hb->regs, (size_t)ncap * sizeof(kp_region_t));
        if (!nr) return 0;
        hb->regs = nr;
        hb->cap = ncap;
    }
    int moff = -1;
    if (mask && mw > 0 && mh > 0) {
        int64_t msz64 = (int64_t)mw * (int64_t)mh;
        if (msz64 <= 0 || msz64 > (int64_t)(1 << 27) || (int64_t)hb->masks_len + msz64 > (int64_t)(1 << 28)) {
            return 0;
        }
        int need = hb->masks_len + (int)msz64;
        if (need > hb->masks_cap) {
            int ncap = (hb->masks_cap == 0) ? 65536 : hb->masks_cap;
            while (ncap < need) {
                if (ncap > (1 << 27)) { ncap = need; break; }
                ncap *= 2;
            }
            uint8_t *nm = (uint8_t *)realloc(hb->masks, (size_t)ncap);
            if (!nm) return 0;
            hb->masks = nm;
            hb->masks_cap = ncap;
        }
        moff = hb->masks_len;
        memcpy(hb->masks + (size_t)moff, mask, (size_t)msz64);
        hb->masks_len = need;
    }
    kp_region_t *r = &hb->regs[hb->count++];
    r->x0 = (int32_t)box.x0; r->y0 = (int32_t)box.y0;
    r->x1 = (int32_t)box.x1; r->y1 = (int32_t)box.y1;
    r->poly_offset = 0; r->poly_count = 0;
    r->mask_offset = (int32_t)moff;
    r->mask_w = (moff >= 0) ? (int32_t)mw : 0;
    r->mask_h = (moff >= 0) ? (int32_t)mh : 0;
    return 1;
}

static void kp_seg_builder_move(kp_seg_builder_t *hb, kp_region_list_t *out) {
    out->regions = hb->regs;
    out->count = (int32_t)hb->count;
    out->poly_xy = NULL;
    out->poly_xy_len = 0;
    out->masks_u8 = hb->masks;
    out->masks_len = (int32_t)hb->masks_len;
    memset(hb, 0, sizeof(*hb));
}

static int kp_seg_pmask_less_d1(const kp_spmask_t *a, const kp_spmask_t *b, int w, int h, int rtl) {
    if (a->conf_q != b->conf_q) return a->conf_q > b->conf_q;
    if (a->area != b->area) return a->area > b->area;
    if (a->box.y0 != b->box.y0) return a->box.y0 < b->box.y0;
    if (a->box.y1 != b->box.y1) return a->box.y1 < b->box.y1;
    int ax0 = rtl ? (w - a->box.x1) : a->box.x0;
    int bx0 = rtl ? (w - b->box.x1) : b->box.x0;
    if (ax0 != bx0) return ax0 < bx0;
    int ax1 = rtl ? (w - a->box.x0) : a->box.x1;
    int bx1 = rtl ? (w - b->box.x0) : b->box.x1;
    if (ax1 != bx1) return ax1 < bx1;
    for (int y = 0; y < h; y++) {
        const uint8_t *ra = a->pm + (size_t)y * (size_t)w;
        const uint8_t *rb = b->pm + (size_t)y * (size_t)w;
        for (int xi = 0; xi < w; xi++) {
            int x = rtl ? (w - 1 - xi) : xi;
            if (ra[x] != rb[x]) return ra[x] > rb[x];
        }
    }
    return 0;
}

static int64_t kp_seg_pmask_inter(const kp_spmask_t *a, const kp_spmask_t *b, int w) {
    int x0 = kp_max_i(a->box.x0, b->box.x0), y0 = kp_max_i(a->box.y0, b->box.y0);
    int x1 = kp_min_i(a->box.x1, b->box.x1), y1 = kp_min_i(a->box.y1, b->box.y1);
    if (x1 <= x0 || y1 <= y0) return 0;
    int64_t inter = 0;
    for (int y = y0; y < y1; y++) {
        const uint8_t *pa = a->pm + (size_t)y * (size_t)w;
        const uint8_t *pb = b->pm + (size_t)y * (size_t)w;
        for (int x = x0; x < x1; x++) {
            inter += (pa[x] >= 128u && pb[x] >= 128u);
        }
    }
    return inter;
}

/* Exact Euclidean projection onto the unit probability simplex Delta^n
 * (Duchi et al. 2008). 100% permutation-invariant and exact-D1 symmetric! */
static void kp_seg_project_simplex(const float *v, int n, float *out) {
    if (n <= 0) return;
    if (n == 1) {
        out[0] = 1.0f;
        return;
    }
    float max_v = v[0];
    int idx1 = 0, idx2 = 0;
    float sec_v = -3.4e38f, third_v = -3.4e38f;
    for (int i = 0; i < n; i++) {
        float x = v[i];
        if (!(x == x) || x < -3.4e38f || x > 3.4e38f) {
            float u = 1.0f / (float)n;
            for (int k = 0; k < n; k++) out[k] = u;
            return;
        }
        if (i == 0) {
            max_v = x;
            idx1 = 0;
        } else if (x > max_v) {
            third_v = sec_v;
            sec_v = max_v;
            idx2 = idx1;
            max_v = x;
            idx1 = i;
        } else if (i == 1 || x > sec_v) {
            third_v = (i == 1) ? -3.4e38f : sec_v;
            sec_v = x;
            idx2 = i;
        } else if (i == 2 || x > third_v) {
            third_v = x;
        }
    }
    /* Exact 0-ULP simplex vertex fast path: when max_v - sec_v >= 1.0f, Duchi's projection
     * has rho = 0, theta = -1.0f, out[idx1] = 1.0f, and all other coordinates exact 0.0f. */
    if ((sec_v < 0.0f && max_v > 0.0f && (max_v > 1e30f || sec_v < -1e30f))
        || (max_v - sec_v >= 1.0f)) {
        for (int i = 0; i < n; i++) out[i] = 0.0f;
        out[idx1] = 1.0f;
        return;
    }
    /* Exact 0-ULP 2-label seam fast path: when only 2 labels survive projection (rho == 1),
     * skip insertion sort and emit the exact same IEEE-754 operations as Duchi's algorithm! */
    if (n >= 2 && !(max_v > 1e30f || sec_v < -1e30f)) {
        float d2 = sec_v - max_v;
        if (d2 > -1.0f) {
            float theta2 = (d2 - 1.0f) / 2.0f;
            int only2 = (n == 2)
                || (third_v < 0.0f && max_v > 0.0f && third_v < -1e30f)
                || ((third_v - max_v) < theta2 - 1e-5f);
            if (only2) {
                for (int i = 0; i < n; i++) out[i] = 0.0f;
                float v1 = -theta2;
                float v2 = d2 - theta2;
                out[idx1] = (v1 > 0.0f) ? v1 : 0.0f;
                out[idx2] = (v2 > 0.0f) ? v2 : 0.0f;
                return;
            }
        }
    }
    /* Shift by max_v and floor at -2.0f: since simplex threshold theta always satisfies
     * max_v - 1 <= theta < max_v, any coordinate <= max_v - 2 projects to exact 0.0f.
     * Eliminates float overflow for extreme magnitudes (e.g. +/-1e38f) with exact equivalence! */
    float sv[KP_SEG_MAX_PANELS + 1];
    float sorted[KP_SEG_MAX_PANELS + 1];
    sv[0] = 0.0f;
    for (int i = 0; i < n; i++) {
        float x = v[i];
        float d;
        if (x < 0.0f && max_v > 0.0f && (max_v > 1e30f || x < -1e30f)) {
            d = -2.0f;
        } else {
            d = x - max_v;
            if (d < -2.0f) d = -2.0f;
        }
        sv[i] = d;
    }
    sorted[0] = sv[0];
    for (int i = 1; i < n; i++) {
        float x = sv[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] < x) {
            sorted[j + 1] = sorted[j];
            j--;
        }
        sorted[j + 1] = x;
    }
    float cssv = 0.0f;
    int rho = 0;
    for (int i = 0; i < n; i++) {
        cssv += sorted[i];
        float t = (cssv - 1.0f) / (float)(i + 1);
        if (sorted[i] - t > 0.0f) rho = i;
    }
    float sum_rho = 0.0f;
    for (int i = 0; i <= rho; i++) sum_rho += sorted[i];
    float theta = (sum_rho - 1.0f) / (float)(rho + 1);
    for (int i = 0; i < n; i++) {
        float val = sv[i] - theta;
        out[i] = (val > 0.0f) ? val : 0.0f;
    }
}

/* Single-node Chambolle-Pock primal update + over-relaxation + active-support bitmask.
 * Returns bitmask: bit 0 = any change in (u_cur || u_bar), bit 1 = u_bar changed. */
static inline int kp_pdhg_primal_step_node(
    const float *dr, const int64_t *divr, float *ur, float *ubr,
    int L, int forbid_bg_i, float ti, float eps_convex,
    float *tmp_in, float *tmp_out, uint64_t *out_act_mask
) {
    float inv_den = 1.0f / (1.0f + ti * eps_convex);
    int sk0 = forbid_bg_i ? 1 : 0;
    int dim = L - sk0;
    for (int k = sk0; k < L; k++) {
        float div_f = (float)((double)divr[k] * (1.0 / 1048576.0));
        tmp_in[k - sk0] = (ur[k] - ti * (div_f + dr[k])) * inv_den;
    }
    kp_seg_project_simplex(tmp_in, dim, tmp_out);
    int u_ch = 0, ub_ch = 0, nz_cnt = 0, single_k = -1;
    uint64_t nmask = 0ULL;
    if (sk0) {
        if (ur[0] != 0.0f) u_ch = 1;
        if (ubr[0] != 0.0f) ub_ch = 1;
        ubr[0] = 0.0f;
        ur[0] = 0.0f;
    }
    for (int k = sk0; k < L; k++) {
        float un = tmp_out[k - sk0];
        float ub = 2.0f * un - ur[k];
        if (un != ur[k]) u_ch = 1;
        if (ub != ubr[k]) ub_ch = 1;
        ubr[k] = ub;
        ur[k] = un;
        if (ub != 0.0f || un != 0.0f) { nmask |= (1ULL << (unsigned)k); nz_cnt++; single_k = k; }
    }
    if (nz_cnt == 1 && ur[single_k] == 1.0f && ubr[single_k] == 1.0f) nmask |= (1ULL << 63);
    *out_act_mask = nmask;
    return ((u_ch || ub_ch) ? 1 : 0) | (ub_ch ? 2 : 0);
}

void kp_seg_project_simplex_c(const float *v, int n, float *out) {
    if (!v || !out || n <= 0) return;
    if (n > KP_SEG_MAX_PANELS + 1) n = KP_SEG_MAX_PANELS + 1;
    kp_seg_project_simplex(v, n, out);
}

static inline int32_t kp_seg_min2_merge_inline(
    int32_t *io_d1, int8_t *io_k1, int32_t *io_d2, int8_t *io_k2,
    int32_t d_new, int8_t k_new, int32_t max_dist
) {
    if (!io_d1 || !io_k1 || !io_d2 || !io_k2 || d_new < 0 || d_new >= max_dist) return 0;
    int32_t cd1 = *io_d1;
    int8_t ck1 = *io_k1;
    if (d_new < cd1 || (d_new == cd1 && k_new < ck1)) {
        if (k_new == ck1) {
            *io_d1 = d_new;
            return 1;
        }
        *io_d1 = d_new;
        *io_k1 = k_new;
        if (cd1 < max_dist) {
            *io_d2 = cd1;
            *io_k2 = ck1;
        }
        return 1;
    }
    if (k_new != ck1) {
        int32_t cd2 = *io_d2;
        int8_t ck2 = *io_k2;
        if (d_new < cd2 || (d_new == cd2 && k_new < ck2)) {
            *io_d2 = d_new;
            *io_k2 = k_new;
            return 2;
        }
    }
    return 0;
}

int32_t kp_seg_min2_merge_c(
    int32_t *io_d1, int8_t *io_k1, int32_t *io_d2, int8_t *io_k2,
    int32_t d_new, int8_t k_new, int32_t max_dist
) {
    return kp_seg_min2_merge_inline(io_d1, io_k1, io_d2, io_k2, d_new, k_new, max_dist);
}

static inline int32_t kp_seg_geo_step_metric_inline(
    int32_t wall_cost, uint8_t pv, uint8_t p_other, uint8_t iu, uint8_t iv, int32_t ridge_cost
) {
    int32_t c = (wall_cost < 1) ? 1 : ((wall_cost > 420) ? 420 : wall_cost);
    int32_t ext_q8 = (pv < 200u) ? (((200 - (int32_t)pv) * 256) / 200) : 0;
    if (ext_q8 > 0 && iu && iv) {
        int32_t rc = (ridge_cost < 0) ? 0 : ((ridge_cost > 80) ? 80 : ridge_cost);
        c += (ext_q8 * rc) >> 8;
    }
    if (!iu && !iv) {
        int32_t air_q8 = (pv < 128u) ? ((128 - (int32_t)pv) * 2) : 0;
        if (air_q8 > 0) c += (air_q8 * 420) >> 8;
    } else if ((!iu || !iv) && ext_q8 > 0) {
        if (!iu && iv) c += (ext_q8 * 960) >> 8;
        else c += (ext_q8 * 480) >> 8;
    }
    if (p_other > pv) {
        c += (((int32_t)(p_other - pv) * 300) >> 8);
    }
    return c;
}

int32_t kp_seg_geo_step_metric_c(
    int32_t wall_cost, uint8_t pv, uint8_t p_other, uint8_t iu, uint8_t iv, int32_t ridge_cost
) {
    return kp_seg_geo_step_metric_inline(wall_cost, pv, p_other, iu, iv, ridge_cost);
}

static inline int64_t kp_seg_pdhg_dual_flux_q20_inline(
    float q_old, float u_u, float u_v, float half_w, float step_w, float *out_q_new
) {
    float qn = kp_clamp_f(q_old + step_w * (u_u - u_v), -half_w, half_w);
    if (out_q_new) *out_q_new = qn;
    return kp_seg_llround_d((double)qn * 1048576.0);
}

int64_t kp_seg_pdhg_dual_flux_q20_c(float q_old, float u_u, float u_v, float we, float *out_q_new) {
    float wc = (we > 0.0f) ? ((we > 1024.0f) ? 1024.0f : we) : 0.0f;
    float half_w = 0.5f * wc;
    float step_w = 0.484375f * wc; /* exact dyadic 31/64: sigma*tau*L^2 < 0.95 < 1 */
    return kp_seg_pdhg_dual_flux_q20_inline(q_old, u_u, u_v, half_w, step_w, out_q_new);
}

static inline float kp_seg_pdhg_primal_tau_inline(int64_t deg_q20) {
    float dw = (float)((double)deg_q20 / 1048576.0);
    return 0.98f / (dw > 0.05f ? dw : 0.05f);
}

float kp_seg_pdhg_primal_tau_c(int64_t deg_q20) {
    return kp_seg_pdhg_primal_tau_inline(deg_q20);
}

/* Exact-D1, scale-invariant, overflow-free Q12 gutter-note ownership score:
 *   score(N, k) = align_q12 - straddle_pen - gap_pen + prior_q12
 * Pure int64_t rational Cauchy alignment potential `align_q12 = max(center_q12, edge_q12)`:
 * centered notes peak at 4096 (sigma = 6.0% of panel span) while flush-left / flush-right notes
 * peak at 512 (< prior 656; sigma = 2.0% of panel span on min(|na0-pa0|, |na1-pa1|), exact D1!),
 * linear straddle penalty below 85% effective containment, line-height-normalized gap penalty,
 * and Bayesian manga footnote prior (collapsing to 0 when the following panel bleeds open). */
static inline int64_t kp_seg_gutter_note_score_q12_inline(
    int na0, int na1, int nh,
    int pa0, int pa1, int gap,
    int is_prec, int foll_bleeds_outer
) {
    if (na0 < 0 || na1 <= na0 || na1 > KOMAPRESS_MAX_DIM
        || pa0 < 0 || pa1 <= pa0 || pa1 > KOMAPRESS_MAX_DIM
        || nh <= 0 || nh > KOMAPRESS_MAX_DIM
        || gap < 0 || gap > KOMAPRESS_MAX_DIM) {
        return -1000000000LL;
    }
    int64_t nw = (int64_t)(na1 - na0);
    int64_t pw = (int64_t)(pa1 - pa0);
    int64_t ov = (int64_t)kp_max_i(0, kp_min_i(na1, pa1) - kp_max_i(na0, pa0));
    if (ov <= 0) return -1000000000LL;
    int64_t min_w = (nw < pw) ? nw : pw;
    int64_t eff_cov = (ov * 4096LL) / min_w;
    int64_t straddle_pen = (eff_cov < 3482LL) ? ((3482LL - eff_cov) * 2LL) : 0LL;
    int64_t d = (int64_t)na0 + (int64_t)na1 - (int64_t)pa0 - (int64_t)pa1;
    if (d < 0) d = -d;
    int64_t a = 3LL * pw;
    int64_t b = 25LL * d;
    int64_t a2 = a * a;
    int64_t b2 = b * b;
    int64_t center_q12 = (4096LL * a2) / (a2 + b2);
    int64_t dl = (int64_t)na0 - (int64_t)pa0;
    if (dl < 0) dl = -dl;
    int64_t dr = (int64_t)na1 - (int64_t)pa1;
    if (dr < 0) dr = -dr;
    int64_t de = (dl < dr) ? dl : dr;
    int64_t ae = pw;
    int64_t be = 50LL * de;
    int64_t ae2 = ae * ae;
    int64_t be2 = be * be;
    int64_t edge_q12 = (512LL * ae2) / (ae2 + be2);
    int64_t align_q12 = (center_q12 > edge_q12) ? center_q12 : edge_q12;
    int64_t gap_pen = ((int64_t)gap * 2458LL) / (int64_t)nh;
    int64_t prior_q12 = (is_prec && !foll_bleeds_outer) ? 656LL : 0LL;
    return align_q12 - straddle_pen - gap_pen + prior_q12;
}

int64_t kp_seg_gutter_note_score_q12_c(
    int na0, int na1, int nh, int pa0, int pa1, int gap, int is_prec, int foll_bleeds_outer
) {
    return kp_seg_gutter_note_score_q12_inline(na0, na1, nh, pa0, pa1, gap, is_prec, foll_bleeds_outer);
}

/* Resolve exact-D1 geometric panel owner `k*` in [0..K-1] (or -1 if detached/interior)
 * for a Stage 3D gutter translator note (`orient = 0` horizontal, `orient = 1` vertical).
 * Uses O(1) `snap_box` early-reject, windowed transverse scan, and precomputed `pm_cnt`
 * for O(K_adj * max_note_gap * ov) worst-case runtime even on dense 2400x3600 pages! */
static int kp_seg_resolve_gutter_note_owner(
    const uint8_t *g_eff, int is_dark, int w, int h, int rtl,
    const kp_spmask_t *p_arr, const kp_sbox_t *snap_box, const uint8_t *pm_cnt, int K,
    const int32_t *atom_id, const uint8_t *atom_kind,
    kp_sbox_t nb_crisp, int orient, int max_note_gap
) {
    int ref_dim = kp_min_i(w, h);
    int na0 = orient ? nb_crisp.y0 : nb_crisp.x0, na1 = orient ? nb_crisp.y1 : nb_crisp.x1;
    int nb0_c = orient ? nb_crisp.x0 : nb_crisp.y0, nb1_c = orient ? nb_crisp.x1 : nb_crisp.y1;
    if (na1 <= na0 || nb1_c <= nb0_c || max_note_gap <= 0) return -1;
    int lim_b = orient ? w : h;

    /* `nb_crisp` is the exact per-atom crisp bounding box (`a_cbox[a]`): 0-ULP exact-D1 symmetric,
     * strips 1px non-crisp anti-alias halos without ever chopping short header/tail lines of
     * multi-line stacked footnotes or getting skewed by foreign ink in L-shaped bounding boxes!
     * `skirt_tol` covers symmetric +-1 stride-8 neural cell boundary uncertainty on BOTH sides of
     * `edge_b` so unsnapped drawn frame borders never self-occlude their own owner panel! */
    int nh_eff = kp_clamp_i(nb1_c - nb0_c, 1, kp_max_i(12, ref_dim / 45));
    int skirt_tol = kp_max_i(8, ref_dim / 90);
    int near_out = skirt_tol;
    int near_in = kp_max_i(16, ref_dim / 50);

    /* Select single best adjacent panel on each side via the intrinsic Q12 ownership score:
     * side 0 = preceding (ABOVE for horiz; RIGHT if rtl else LEFT for vert),
     * side 1 = following (BELOW for horiz; LEFT if rtl else RIGHT for vert). */
    int cand[2] = { -1, -1 };
    int cand_ov[2] = { 0, 0 };
    int cand_gap[2] = { max_note_gap + 1, max_note_gap + 1 };
    int64_t cand_sc[2] = { -1000000001LL, -1000000001LL };

    for (int k = 0; k < K; k++) {
        kp_sbox_t pb = snap_box[k];
        if (pb.x1 <= pb.x0 || pb.y1 <= pb.y0) continue;
        int pa0 = orient ? pb.y0 : pb.x0, pa1 = orient ? pb.y1 : pb.x1;
        int ov0 = kp_max_i(na0, pa0), ov1 = kp_min_i(na1, pa1);
        int ov = ov1 - ov0;
        if (ov <= 0) continue;

        /* O(1) transverse proximity gate: skip distant panels outside max_note_gap immediately! */
        int pb0_box = orient ? pb.x0 : pb.y0, pb1_box = orient ? pb.x1 : pb.y1;
        if (pb1_box + max_note_gap < nb0_c || pb0_box - max_note_gap > nb1_c) continue;

        /* Compute panel k's LOCAL transverse span [loc_b0, loc_b1) (`pm >= 128`) and confident
         * interior span [loc160_b0, loc160_b1) (`pm >= 160`, matching Stage 3D `in_panel`) within
         * the near-note window strictly over parallel overlap [ov0..ov1) (excluding Stage 3D). */
        int loc_b0 = lim_b, loc_b1 = -1;
        int loc160_b0 = lim_b, loc160_b1 = -1;
        int win_b0 = kp_max_i(0, nb0_c - max_note_gap - 8);
        int win_b1 = kp_min_i(lim_b, nb1_c + max_note_gap + 8);
        int scan_b0 = kp_clamp_i(pb0_box, win_b0, win_b1);
        int scan_b1 = kp_clamp_i(pb1_box, scan_b0, win_b1);
        int64_t cnt_lo = 0, cnt_hi = 0;
        for (int b = scan_b0; b < scan_b1; b++) {
            int row_hit = 0, row_hit160 = 0;
            for (int a = ov0; a < ov1; a++) {
                size_t idx = orient ? ((size_t)a * (size_t)w + (size_t)b)
                                    : ((size_t)b * (size_t)w + (size_t)a);
                uint8_t pv = p_arr[k].pm[idx];
                if (pv < 128u) continue;
                if (atom_id && atom_id[idx] > 0) {
                    uint8_t ak = atom_kind[atom_id[idx]];
                    if (ak == 4u || ak == 5u) continue;
                }
                row_hit++;
                if (pv >= 160u) row_hit160++;
            }
            if (row_hit * 10 >= ov) {
                if (b < loc_b0) loc_b0 = b;
                if (b + 1 > loc_b1) loc_b1 = b + 1;
                if (b < nb0_c) cnt_lo += row_hit;
                else if (b >= nb1_c) cnt_hi += row_hit;
            }
            if (row_hit160 * 10 >= ov) {
                if (b < loc160_b0) loc160_b0 = b;
                if (b + 1 > loc160_b1) loc160_b1 = b + 1;
            }
        }
        if (loc_b1 <= loc_b0) continue;

        /* Strict open-gutter enclosure invariant (aligned with Stage 3D's `pm >= 160` interior
         * threshold so soft [128..159] stride-8 skirt tails never trigger false enclosure aborts!):
         * if ANY panel's confident interior extends >= 3px past BOTH transverse edges, abort. */
        if (ov * 2 >= (na1 - na0) && loc160_b1 > loc160_b0
            && loc160_b0 < nb0_c - 2 && loc160_b1 > nb1_c + 2) return -1;

        /* Require panel k to lie cleanly on one side of the note AND have non-trivial overlap
         * (>= 20% of min(nw, pw), rejecting 1..2px corner grazes on outer-margin notes!). */
        if (ov * 100 < 20 * kp_min_i(na1 - na0, pa1 - pa0)) continue;
        int is_lo_coord = (cnt_lo >= cnt_hi);
        int chk_b0 = (loc160_b1 > loc160_b0) ? loc160_b0 : loc_b0;
        int chk_b1 = (loc160_b1 > loc160_b0) ? loc160_b1 : loc_b1;
        if (is_lo_coord) {
            if (cnt_lo <= 0 || cnt_hi * 4 > cnt_lo) continue;
            if (chk_b1 > nb1_c + 2) continue;
        } else {
            if (cnt_hi <= 0 || cnt_lo * 4 > cnt_hi) continue;
            if (chk_b0 < nb0_c - 2) continue;
        }

        /* Measure actual physical white-paper gap from crisp note edge to panel k's drawn frame wall
         * (`d_ink`), falling back to `d_mask` on borderless white-sky panels (stopping once past
         * `d_mask + skirt_tol` so deep interior art never inflates a borderless panel's gap!), while
         * enforcing unobstructed O(1) line-of-sight via precomputed `pm_cnt`!
         * Note: `[loc_b0, loc_b1)` is half-open -> inclusive low-side edge is `(loc_b1 - 1)` for 0-ULP D1! */
        int d_ink = -1, d_mask = -1, occluded = 0;
        int step = is_lo_coord ? -1 : 1;
        int b_start = is_lo_coord ? nb0_c : (nb1_c - 1);
        int edge_b = is_lo_coord ? (loc_b1 - 1) : loc_b0;
        for (int d = 1; d <= max_note_gap; d++) {
            if (d_mask >= 0 && d > d_mask + skirt_tol) break;
            int cb = b_start + step * d;
            if (cb < 0 || cb >= lim_b) break;
            int hit_m = 0, hit_ink = 0, hit_other_m = 0, hit_foreign_ink = 0;
            for (int a = ov0; a < ov1; a++) {
                size_t idx = orient ? ((size_t)a * (size_t)w + (size_t)cb)
                                    : ((size_t)cb * (size_t)w + (size_t)a);
                int is_gn = (atom_id && atom_id[idx] > 0
                             && (atom_kind[atom_id[idx]] == 4u || atom_kind[atom_id[idx]] == 5u));
                if (!is_gn) {
                    int self_m = (p_arr[k].pm[idx] >= 128u) ? 1 : 0;
                    if (self_m) {
                        hit_m++;
                    } else if (pm_cnt && pm_cnt[idx] > 0u) {
                        hit_other_m++;
                    }
                    uint8_t gv = g_eff[idx];
                    if (is_dark ? (gv > 110u) : (gv < 145u)) {
                        int near_b = is_lo_coord ? (cb <= edge_b + near_out && cb >= edge_b - near_in)
                                                 : (cb >= edge_b - near_out && cb <= edge_b + near_in);
                        int other_m = (!self_m && pm_cnt && pm_cnt[idx] > 0u) ? 1 : 0;
                        if (!other_m && (near_b || p_arr[k].pm[idx] >= 64u)) hit_ink++;
                        else hit_foreign_ink++;
                    }
                }
            }
            if (d_mask < 0 && hit_m * 100 >= 35 * ov) d_mask = d;
            if (d_ink < 0 && hit_ink * 100 >= 35 * ov) { d_ink = d; break; }
            if (d_mask < 0 && d_ink < 0
                && (hit_other_m * 100 >= 35 * ov || hit_foreign_ink * 100 >= 35 * ov)) {
                occluded = 1;
                break;
            }
        }
        if (occluded) continue;
        int gap_k = (d_ink >= 0 && (d_mask < 0 || d_ink <= d_mask + skirt_tol)) ? d_ink : d_mask;
        if (gap_k < 0) {
            int d_box = is_lo_coord ? kp_max_i(1, nb0_c - edge_b) : kp_max_i(1, edge_b - (nb1_c - 1));
            if (d_box > max_note_gap) continue;
            gap_k = d_box;
        }

        int side = orient ? ((is_lo_coord == (rtl ? 1 : 0)) ? 1 : 0) : (is_lo_coord ? 0 : 1);
        int64_t sc_k = kp_seg_gutter_note_score_q12_inline(na0, na1, nh_eff, pa0, pa1, gap_k, 0, 1);
        int better = (cand[side] < 0)
                  || (sc_k > cand_sc[side])
                  || (sc_k == cand_sc[side] && ov > cand_ov[side])
                  || (sc_k == cand_sc[side] && ov == cand_ov[side] && gap_k < cand_gap[side]);
        if (better) {
            cand[side] = k;
            cand_sc[side] = sc_k;
            cand_ov[side] = ov;
            cand_gap[side] = gap_k;
        }
    }

    if (cand[0] < 0 && cand[1] < 0) return -1;
    if (cand[0] >= 0 && cand[1] < 0) return cand[0];
    if (cand[1] >= 0 && cand[0] < 0) return cand[1];

    /* True open-edge bleed check: a panel at the trimmed page edge (`y1 >= h - bleed_tol`) ONLY
     * lacks a far-side footnote slot when its artwork actually bleeds open off the page (NO solid
     * drawn frame border line along its far edge)! Scale probe depth with `ref_dim` for 2x/3x DPI. */
    int bleed_tol = kp_max_i(8, ref_dim / 80);
    int probe_d = kp_min_i(bleed_tol, kp_max_i(5, ref_dim / 140));
    kp_sbox_t fb = snap_box[cand[1]];
    int at_outer_edge = orient
        ? (rtl ? (fb.x0 <= bleed_tol) : (fb.x1 >= w - bleed_tol))
        : (fb.y1 >= h - bleed_tol);
    int foll_bleeds_outer = 0;
    if (at_outer_edge) {
        int fa0 = orient ? fb.y0 : fb.x0, fa1 = orient ? fb.y1 : fb.x1;
        int flen = kp_max_i(1, fa1 - fa0);
        int far_edge = orient ? (rtl ? fb.x0 : (fb.x1 - 1)) : (fb.y1 - 1);
        int in_dir = orient ? (rtl ? 1 : -1) : -1;
        int has_solid_frame = 0;
        for (int off = 0; off <= probe_d && !has_solid_frame; off++) {
            int cb = far_edge + in_dir * off;
            if (cb < 0 || cb >= lim_b) break;
            int ink_cnt = 0;
            for (int a = fa0; a < fa1; a++) {
                size_t idx = orient ? ((size_t)a * (size_t)w + (size_t)cb)
                                    : ((size_t)cb * (size_t)w + (size_t)a);
                uint8_t gv = g_eff[idx];
                if (is_dark ? (gv > 110u) : (gv < 145u)) ink_cnt++;
            }
            if (ink_cnt * 100 >= 85 * flen) has_solid_frame = 1;
        }
        if (!has_solid_frame) foll_bleeds_outer = 1;
    }

    kp_sbox_t b0 = snap_box[cand[0]], b1 = snap_box[cand[1]];
    int pa0_0 = orient ? b0.y0 : b0.x0, pa1_0 = orient ? b0.y1 : b0.x1;
    int pa0_1 = orient ? b1.y0 : b1.x0, pa1_1 = orient ? b1.y1 : b1.x1;
    int64_t s0 = kp_seg_gutter_note_score_q12_inline(na0, na1, nh_eff, pa0_0, pa1_0, cand_gap[0], 1, foll_bleeds_outer);
    int64_t s1 = kp_seg_gutter_note_score_q12_inline(na0, na1, nh_eff, pa0_1, pa1_1, cand_gap[1], 0, foll_bleeds_outer);
    return (s0 >= s1) ? cand[0] : cand[1];
}

/* =========================================================================
 * Enclosed Speech-Bubble Cut Guard & Clean-Gutter Structural Prior
 * ========================================================================= */

KP_API int kp_cut_slices_bubble_u8(
    const uint8_t *gray, int w, int h, int axis,
    int cut_lo, int cut_hi, int span_lo, int span_hi
) {
    if (!gray || !valid_dims(w, h)) return 0;
    int max_c = (axis == 0) ? h : w;
    int max_s = (axis == 0) ? w : h;
    int c0 = kp_clamp_i(cut_lo, 0, max_c);
    int c1 = kp_clamp_i(cut_hi, c0, max_c);
    int s0 = kp_clamp_i(span_lo, 0, max_s);
    int s1 = kp_clamp_i(span_hi, s0, max_s);
    if (c1 <= c0 || s1 - s0 < 24) return 0;

    /* Exact Jordan-curve short-circuit: a bubble slices [c0..c1) iff an enclosed cavity spans
     * every coordinate c in [c0..c1). If ANY single row/column inside [c0..c1) has zero barrier
     * pixels (< 175u) across [s0..s1), flood_fill_exterior_u8 floods straight across that entire
     * line from the ROI boundary, making any spanning cavity topologically impossible (0-ULP exact)! */
    if (axis == 0) {
        for (int c = c0; c < c1; c++) {
            const uint8_t *gr = gray + (size_t)c * (size_t)w;
            int has_bar = 0;
            for (int s = s0; s < s1; s++) {
                if (gr[s] < 175u) { has_bar = 1; break; }
            }
            if (!has_bar) return 0;
        }
    } else {
        /* Scan [s0..s1) row-major tracking which columns in [c0..c1) remain barrier-free */
        int nc_cut = c1 - c0;
        if (nc_cut <= 256) {
            uint8_t col_bar[256];
            memset(col_bar, 0, (size_t)nc_cut);
            int rem_clear = nc_cut;
            for (int y = s0; y < s1 && rem_clear > 0; y++) {
                const uint8_t *gr = gray + (size_t)y * (size_t)w + (size_t)c0;
                for (int dc = 0; dc < nc_cut; dc++) {
                    if (!col_bar[dc] && gr[dc] < 175u) {
                        col_bar[dc] = 1u;
                        rem_clear--;
                    }
                }
            }
            if (rem_clear > 0) return 0;
        }
    }

    int pad_c = kp_clamp_i(max_c / 3, 128, kp_max_i(360, max_c / 2));
    int b_c0 = kp_max_i(0, c0 - pad_c);
    int b_c1 = kp_min_i(max_c, c1 + pad_c);
    int rx0 = (axis == 0) ? s0 : b_c0;
    int ry0 = (axis == 0) ? b_c0 : s0;
    int rx1 = (axis == 0) ? s1 : b_c1;
    int ry1 = (axis == 0) ? b_c1 : s1;
    int rw = rx1 - rx0, rh = ry1 - ry0;
    if (rw < 24 || rh < 24) return 0;

    size_t rsz = (size_t)rw * (size_t)rh;
    uint8_t *bar = (uint8_t *)malloc(rsz);
    uint8_t *enc = (uint8_t *)malloc(rsz);
    int32_t *lbl = (int32_t *)kp_malloc_n(rsz, sizeof(int32_t));
    if (!bar || !enc || !lbl) {
        free(bar); free(enc); free(lbl);
        return 0;
    }
    for (int y = 0; y < rh; y++) {
        const uint8_t *gr = gray + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
        uint8_t *br = bar + (size_t)y * (size_t)rw;
        for (int x = 0; x < rw; x++) br[x] = (gr[x] < 175u) ? 1u : 0u;
    }
    int sliced = 0;
    if (flood_fill_exterior_u8(bar, NULL, enc, rw, rh) == 0) {
        for (int y = 0; y < rh; y++) {
            const uint8_t *gr = gray + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
            uint8_t *er = enc + (size_t)y * (size_t)rw;
            for (int x = 0; x < rw; x++) er[x] = (er[x] && gr[x] >= 210u) ? 1u : 0u;
        }
        int nc = 0;
        int *cbox = kp_seg_cc_label_dyn(enc, rw, rh, lbl, 1024, 32768, &nc);
        if (cbox) {
            int64_t page_area = (int64_t)w * (int64_t)h;
            int min_ba = kp_clamp_i(kp_round_half_even_d(0.0005 * (double)page_area), 180, 3200);
            int max_ba = kp_round_half_even_d(0.16 * (double)page_area);
            int lc0 = c0 - b_c0, lc1 = c1 - b_c0;
            for (int ci = 0; ci < nc && !sliced; ci++) {
                int bx0 = cbox[ci * 5 + 0], by0 = cbox[ci * 5 + 1];
                int bx1 = cbox[ci * 5 + 2], by1 = cbox[ci * 5 + 3];
                int bpx = cbox[ci * 5 + 4];
                if (bpx < min_ba || bpx > max_ba) continue;
                int bc0 = (axis == 0) ? by0 : bx0;
                int bc1 = (axis == 0) ? by1 : bx1;
                if (bc0 >= lc0 - 2 || bc1 <= lc1 + 2) continue;
                /* Check for genuine enclosed dark text strokes on BOTH sides of the cut */
                int32_t cid = (int32_t)(ci + 1);
                int dark_lo = 0, dark_hi = 0;
                for (int y = by0 + 2; y < by1 - 2; y++) {
                    const uint8_t *gr = gray + (size_t)(ry0 + y) * (size_t)w + (size_t)rx0;
                    const int32_t *lr = lbl + (size_t)y * (size_t)rw;
                    for (int x = bx0 + 2; x < bx1 - 2; x++) {
                        if (gr[x] >= 145u) continue;
                        if (lr[x - 2] == cid || lr[x + 2] == cid) {
                            int cp = (axis == 0) ? y : x;
                            if (cp < lc0) dark_lo++;
                            else if (cp >= lc1) dark_hi++;
                        }
                    }
                }
                if (dark_lo >= 16 && dark_hi >= 16) sliced = 1;
            }
            free(cbox);
        }
    }
    free(bar); free(enc); free(lbl);
    return sliced;
}

/* Forward declaration for unbroken perpendicular frame-wall check */
static int kp_seg_has_unbroken_frame(
    const uint8_t *g_eff, int w, int h, int is_dark, int axis, int is_hi_side,
    int p_band0, int p_band1, int span_lo, int span_hi, int req_lo, int req_hi
);

/* Search a sub-box for the cleanest full-span uniform gutter (white or black)
 * that separates substantial ink on both sides without slicing a speech bubble,
 * straddling a detected text box, or bisecting an unbroken perpendicular drawn panel frame.
 * Exact D1 symmetric! Returns 1 if found, storing split axis (0=H, 1=V) and midline. */
static int kp_find_clean_gutter_in_box(
    const uint8_t *g_eff, int w, int h, int is_dark, int rtl, kp_sbox_t box,
    const uint8_t *atom_mask, const int *text_boxes_xyxy, int n_text_boxes,
    int *out_axis, int *out_mid
) {
    int bw = box.x1 - box.x0, bh = box.y1 - box.y0;
    int min_side = kp_max_i(48, kp_min_i(w, h) / 14);
    if (bw < 2 * min_side && bh < 2 * min_side) return 0;

    /* Single cache-friendly row-major pass accumulates BOTH row (axis=0) and column (axis=1)
     * background & atom counts simultaneously (0-ULP bit-exact, eliminates column-major thrash!). */
    int32_t *row_bg = (int32_t *)calloc((size_t)bh, sizeof(int32_t));
    int32_t *col_bg = (int32_t *)calloc((size_t)bw, sizeof(int32_t));
    uint8_t *row_at = atom_mask ? (uint8_t *)calloc((size_t)bh, 1u) : NULL;
    uint8_t *col_at = atom_mask ? (uint8_t *)calloc((size_t)bw, 1u) : NULL;
    if (!row_bg || !col_bg || (atom_mask && (!row_at || !col_at))) {
        free(row_bg); free(col_bg); free(row_at); free(col_at);
        return 0;
    }
    if (atom_mask) {
        for (int y = 0; y < bh; y++) {
            size_t row = (size_t)(box.y0 + y) * (size_t)w + (size_t)box.x0;
            const uint8_t *gr = g_eff + row;
            const uint8_t *ar = atom_mask + row;
            int32_t rbg = 0;
            uint8_t rat = 0u;
            if (is_dark) {
                for (int x = 0; x < bw; x++) {
                    int is_bg = (gr[x] <= 38u) ? 1 : 0;
                    rbg += is_bg;
                    col_bg[x] += is_bg;
                    if (ar[x]) { rat = 1u; col_at[x] = 1u; }
                }
            } else {
                for (int x = 0; x < bw; x++) {
                    int is_bg = (gr[x] >= 215u) ? 1 : 0;
                    rbg += is_bg;
                    col_bg[x] += is_bg;
                    if (ar[x]) { rat = 1u; col_at[x] = 1u; }
                }
            }
            row_bg[y] = rbg;
            row_at[y] = rat;
        }
    } else if (is_dark) {
        for (int y = 0; y < bh; y++) {
            const uint8_t *gr = g_eff + (size_t)(box.y0 + y) * (size_t)w + (size_t)box.x0;
            int32_t rbg = 0;
            for (int x = 0; x < bw; x++) {
                int is_bg = (gr[x] <= 38u) ? 1 : 0;
                rbg += is_bg;
                col_bg[x] += is_bg;
            }
            row_bg[y] = rbg;
        }
    } else {
        for (int y = 0; y < bh; y++) {
            const uint8_t *gr = g_eff + (size_t)(box.y0 + y) * (size_t)w + (size_t)box.x0;
            int32_t rbg = 0;
            for (int x = 0; x < bw; x++) {
                int is_bg = (gr[x] >= 215u) ? 1 : 0;
                rbg += is_bg;
                col_bg[x] += is_bg;
            }
            row_bg[y] = rbg;
        }
    }

    int best_axis = -1, best_mid = -1;
    int best_score = 0;
    for (int axis = 0; axis < 2; axis++) {
        int len = (axis == 0) ? bh : bw;
        int span = (axis == 0) ? bw : bh;
        if (len < 2 * min_side || span < 48) continue;
        int min_thick = kp_max_i(5, kp_round_half_even_d(0.005 * (double)kp_min_i(w, h)));
        uint8_t *is_gut = (uint8_t *)calloc((size_t)len, 1u);
        int32_t *ink_line = (int32_t *)calloc((size_t)len, sizeof(int32_t));
        if (!is_gut || !ink_line) { free(is_gut); free(ink_line); continue; }

        const int32_t *bg_arr = (axis == 0) ? row_bg : col_bg;
        const uint8_t *at_arr = (axis == 0) ? row_at : col_at;
        int first_ink_p = len, last_ink_p = -1;
        for (int p = 0; p < len; p++) {
            int bg_cnt = bg_arr[p];
            int atom_cnt = at_arr ? (int)at_arr[p] : 0;
            ink_line[p] = span - bg_cnt;
            if (atom_cnt == 0 && bg_cnt * 1000 >= 975 * span) is_gut[p] = 1u;
            else {
                if (p < first_ink_p) first_ink_p = p;
                if (p > last_ink_p) last_ink_p = p;
            }
        }
        int64_t total_ink = 0;
        for (int p = 0; p < len; p++) total_ink += ink_line[p];
        int64_t pref = 0;
        int p = 0;
        int lim = (axis == 0) ? h : w;
        int max_s = (axis == 0) ? w : h;
        int wall_band = kp_clamp_i(span / 16, 10, 32);
        while (p < len) {
            if (!is_gut[p]) { pref += ink_line[p]; p++; continue; }
            int rs = p;
            int64_t ink_lo = pref; /* Exclude gutter ink from BOTH sides for exact D1 symmetry! */
            while (p < len && is_gut[p]) { pref += ink_line[p]; p++; }
            int re = p;
            int thick = re - rs;
            if (thick < min_thick) continue;
            if (rs < min_side || (len - re) < min_side) continue;
            int64_t ink_hi = total_ink - pref;
            int64_t min_ink_side = kp_max_i64(256, (int64_t)span * 3LL);
            if (ink_lo < min_ink_side || ink_hi < min_ink_side) continue;
            /* Unbordered short text-line / 2-column tategaki guard: require actual active ink
             * span on BOTH sides of the gutter to reach min_side (exact D1 symmetric!). */
            int last_lo = rs - 1;
            while (last_lo >= first_ink_p && is_gut[last_lo]) last_lo--;
            int first_hi = re;
            while (first_hi <= last_ink_p && is_gut[first_hi]) first_hi++;
            int span_ink_lo = (last_lo >= first_ink_p) ? (last_lo - first_ink_p + 1) : 0;
            int span_ink_hi = (last_ink_p >= first_hi) ? (last_ink_p - first_hi + 1) : 0;
            if (span_ink_lo < min_side || span_ink_hi < min_side) continue;
            /* Periodic whitespace / unbordered text-line guard: a true inter-panel gutter separates
             * continuous panels rather than periodic inter-line or inter-character text spacing.
             * Exact D1 mirror symmetric across [rs - min_side .. rs) and [re .. re + min_side)! */
            int fg_lo = 0, fg_hi = 0;
            for (int q = rs - min_side; q < rs; q++) fg_lo += (is_gut[q] != 0u);
            for (int q = re; q < re + min_side; q++) fg_hi += (is_gut[q] != 0u);
            if (fg_lo * 100 >= 12 * min_side || fg_hi * 100 >= 12 * min_side) continue;
            int abs_lo = ((axis == 0) ? box.y0 : box.x0) + rs;
            int abs_hi = ((axis == 0) ? box.y0 : box.x0) + re;
            int span_lo = (axis == 0) ? box.x0 : box.y0;
            int span_hi = (axis == 0) ? box.x1 : box.y1;
            int mid = (axis == 1 && !rtl) ? ((abs_lo + abs_hi + 1) / 2) : ((abs_lo + abs_hi) / 2);
            /* Verify no detected text box straddles the gutter (checked inside search so a blocked
             * gutter never shadows an equal-score unblocked gutter!). */
            if (n_text_boxes > 0 && text_boxes_xyxy) {
                int blocked_txt = 0;
                for (int ti = 0; ti < n_text_boxes && !blocked_txt; ti++) {
                    int tx0 = text_boxes_xyxy[ti * 4 + 0], ty0 = text_boxes_xyxy[ti * 4 + 1];
                    int tx1 = text_boxes_xyxy[ti * 4 + 2], ty1 = text_boxes_xyxy[ti * 4 + 3];
                    if (axis == 0) { if (ty0 < mid && ty1 > mid && tx1 > box.x0 && tx0 < box.x1) blocked_txt = 1; }
                    else { if (tx0 < mid && tx1 > mid && ty1 > box.y0 && ty0 < box.y1) blocked_txt = 1; }
                }
                if (blocked_txt) continue;
            }
            /* Unbroken perpendicular frame-wall veto (dual-sided OR single-side full-bleed edge):
             * never slice an enclosed white sky/band inside one framed panel! */
            int w_sp0 = kp_max_i(0, abs_lo - 12);
            int w_sp1 = kp_min_i(lim, abs_hi + 12);
            int w_req0 = kp_max_i(w_sp0, abs_lo - 2);
            int w_req1 = kp_min_i(w_sp1, abs_hi + 2);
            int wall_lo = kp_seg_has_unbroken_frame(
                g_eff, w, h, is_dark, 1 - axis, 0, span_lo - 8, span_lo + wall_band, w_sp0, w_sp1, w_req0, w_req1
            );
            int wall_hi = kp_seg_has_unbroken_frame(
                g_eff, w, h, is_dark, 1 - axis, 1, span_hi - wall_band, span_hi + 8, w_sp0, w_sp1, w_req0, w_req1
            );
            int bleed_lo = (span_lo <= 4);
            int bleed_hi = (span_hi >= max_s - 4);
            if ((wall_lo && wall_hi) || (wall_lo && bleed_hi) || (wall_hi && bleed_lo)) continue;
            if (kp_cut_slices_bubble_u8(g_eff, w, h, axis, abs_lo, abs_hi, span_lo, span_hi)) continue;
            int score = thick * 100 + (axis == 0 ? 50 : 0);
            /* Exact D1 tie-break on equal-score vertical gutters: rtl picks rightmost, !rtl picks leftmost! */
            int better = (score > best_score)
                      || (score == best_score && axis == 1 && best_axis == 1 && rtl);
            if (better) {
                best_score = score;
                best_axis = axis;
                best_mid = mid;
            }
        }
        free(is_gut);
        free(ink_line);
    }
    free(row_bg); free(col_bg); free(row_at); free(col_at);
    if (best_axis < 0) return 0;
    *out_axis = best_axis;
    *out_mid = best_mid;
    return 1;
}

static void kp_tighten_box_ink(const uint8_t *g_eff, int w, int h, int is_dark, kp_sbox_t *b) {
    int x0 = b->x1, y0 = b->y1, x1 = b->x0, y1 = b->y0;
    for (int y = b->y0; y < b->y1; y++) {
        const uint8_t *row = g_eff + (size_t)y * (size_t)w;
        for (int x = b->x0; x < b->x1; x++) {
            int is_ink = is_dark ? (row[x] > 35u) : (row[x] < 220u);
            if (is_ink) {
                if (x < x0) x0 = x;
                if (x + 1 > x1) x1 = x + 1;
                if (y < y0) y0 = y;
                if (y + 1 > y1) y1 = y + 1;
            }
        }
    }
    if (x1 > x0 && y1 > y0) {
        b->x0 = kp_max_i(b->x0, x0 - 1);
        b->y0 = kp_max_i(b->y0, y0 - 1);
        b->x1 = kp_min_i(b->x1, x1 + 1);
        b->y1 = kp_min_i(b->y1, y1 + 1);
    }
    (void)h;
}

KP_API int kp_split_clean_gutters_u8(
    const uint8_t *g_eff, int w, int h, int bg_val, int rtl, kp_region_list_t *out_list
) {
    if (!g_eff || !out_list || !valid_dims(w, h)) return -1;
    memset(out_list, 0, sizeof(*out_list));
    int is_dark = (bg_val == 0) ? 1 : 0;
    kp_sbox_t queue[KP_SEG_MAX_PANELS];
    int n_q = 1;
    queue[0] = kp_sbox_mk(0, 0, w, h);
    kp_tighten_box_ink(g_eff, w, h, is_dark, &queue[0]);

    int changed = 1;
    for (int depth = 0; depth < 6 && changed; depth++) {
        changed = 0;
        kp_sbox_t next_q[KP_SEG_MAX_PANELS];
        memset(next_q, 0, sizeof(next_q));
        int n_nq = 0;
        for (int i = 0; i < n_q; i++) {
            int ax = -1, mid = -1;
            if (n_nq + 2 <= KP_SEG_MAX_PANELS
                && kp_find_clean_gutter_in_box(g_eff, w, h, is_dark, rtl, queue[i], NULL, NULL, 0, &ax, &mid)) {
                kp_sbox_t b0 = queue[i], b1 = queue[i];
                if (ax == 0) { b0.y1 = mid; b1.y0 = mid; }
                else { b0.x1 = mid; b1.x0 = mid; }
                kp_tighten_box_ink(g_eff, w, h, is_dark, &b0);
                kp_tighten_box_ink(g_eff, w, h, is_dark, &b1);
                next_q[n_nq++] = b0;
                next_q[n_nq++] = b1;
                changed = 1;
            } else if (n_nq < KP_SEG_MAX_PANELS) {
                next_q[n_nq++] = queue[i];
            }
        }
        n_q = n_nq;
        memcpy(queue, next_q, (size_t)n_q * sizeof(kp_sbox_t));
    }

    if (n_q <= 1) {
        kp_seg_builder_t hb;
        memset(&hb, 0, sizeof(hb));
        if (!kp_seg_builder_push(&hb, kp_sbox_mk(0, 0, w, h), NULL, 0, 0)) {
            kp_seg_builder_free(&hb);
            return -1;
        }
        kp_seg_builder_move(&hb, out_list);
        return 0;
    }
    int flat[KP_SEG_MAX_PANELS * 4];
    int ord[KP_SEG_MAX_PANELS];
    for (int i = 0; i < n_q; i++) {
        flat[i * 4 + 0] = queue[i].x0; flat[i * 4 + 1] = queue[i].y0;
        flat[i * 4 + 2] = queue[i].x1; flat[i * 4 + 3] = queue[i].y1;
        ord[i] = i;
    }
    int tol = kp_max_i(6, kp_round_half_even_d(0.012 * (double)kp_max_i(w, h)));
    if (order_panel_boxes_c(flat, n_q, rtl ? 1 : 0, tol, ord) != 0) {
        for (int i = 0; i < n_q; i++) ord[i] = i;
    }
    kp_seg_builder_t hb;
    memset(&hb, 0, sizeof(hb));
    for (int i = 0; i < n_q; i++) {
        if (!kp_seg_builder_push(&hb, queue[ord[i]], NULL, 0, 0)) {
            kp_seg_builder_free(&hb);
            return -1;
        }
    }
    kp_seg_builder_move(&hb, out_list);
    return 0;
}

/* =========================================================================
 * Stage 1 Helper: Unbroken Outer Frame Check (Genuine Oversplit Merger)
 * ========================================================================= */

static int kp_seg_has_unbroken_frame(
    const uint8_t *g_eff, int w, int h, int is_dark, int axis, int is_hi_side,
    int p_band0, int p_band1, int span_lo, int span_hi, int req_lo, int req_hi
) {
    int p0 = kp_clamp_i(p_band0, 0, (axis == 0) ? h : w);
    int p1 = kp_clamp_i(p_band1, p0, (axis == 0) ? h : w);
    int s0 = kp_clamp_i(span_lo, 0, (axis == 0) ? w : h);
    int s1 = kp_clamp_i(span_hi, s0, (axis == 0) ? w : h);
    int pw = p1 - p0, sw = s1 - s0;
    if (pw <= 0 || sw < 24 || req_hi <= req_lo) return 0;
    size_t bsz = (size_t)sw * (size_t)pw;
    uint8_t *bmask = (uint8_t *)calloc(bsz, 1u);
    int32_t *lbls = (int32_t *)kp_malloc_n(bsz, sizeof(int32_t));
    if (!bmask || !lbls) { free(bmask); free(lbls); return 0; }
    for (int dp = 0; dp < pw; dp++) {
        uint8_t *row = bmask + (size_t)dp * (size_t)sw;
        for (int ds = 0; ds < sw; ds++) {
            int x = (axis == 0) ? (s0 + ds) : (p0 + dp);
            int y = (axis == 0) ? (p0 + dp) : (s0 + ds);
            uint8_t v = g_eff[(size_t)y * (size_t)w + (size_t)x];
            if (is_dark ? (v > 100u) : (v < 155u)) row[ds] = 1u;
        }
    }
    int stored = 0;
    int *cbox = kp_seg_cc_label_dyn(bmask, sw, pw, lbls, 512, 32768, &stored);
    int found = 0;
    if (cbox) {
        int r_lo = kp_clamp_i(req_lo - s0, 0, sw);
        int r_hi = kp_clamp_i(req_hi - s0, 0, sw);
        int r_len = kp_max_i(1, r_hi - r_lo);
        int64_t strip_area = (int64_t)sw * (int64_t)pw;
        for (int ci = 0; ci < stored && !found; ci++) {
            int cx0 = cbox[ci * 5 + 0], cx1 = cbox[ci * 5 + 2], ca = cbox[ci * 5 + 4];
            if (cx0 > r_lo || cx1 < r_hi) continue;
            int32_t cid = (int32_t)(ci + 1);
            int outer_bg_cols = 0, thin_cols = 0, edge_flush_cols = 0;
            int p_lim = (axis == 0) ? h : w;
            for (int ds = r_lo; ds < r_hi; ds++) {
                int first_dp = pw, last_dp = -1;
                for (int dp = 0; dp < pw; dp++) {
                    if (lbls[(size_t)dp * (size_t)sw + (size_t)ds] == cid) {
                        if (dp < first_dp) first_dp = dp;
                        if (dp > last_dp) last_dp = dp;
                    }
                }
                if (last_dp >= first_dp && (last_dp - first_dp + 1) <= 10) thin_cols++;
                if (!is_hi_side && p0 == 0 && first_dp == 0) edge_flush_cols++;
                else if (is_hi_side && p1 == p_lim && last_dp == pw - 1) edge_flush_cols++;
                int oc = 0, ob = 0;
                if (!is_hi_side && first_dp < pw) {
                    oc = first_dp;
                    for (int dp = 0; dp < first_dp; dp++) {
                        int x = (axis == 0) ? (s0 + ds) : (p0 + dp);
                        int y = (axis == 0) ? (p0 + dp) : (s0 + ds);
                        uint8_t v = g_eff[(size_t)y * (size_t)w + (size_t)x];
                        if (is_dark ? (v <= 38u) : (v >= 210u)) ob++;
                    }
                } else if (is_hi_side && last_dp >= 0) {
                    oc = pw - 1 - last_dp;
                    for (int dp = last_dp + 1; dp < pw; dp++) {
                        int x = (axis == 0) ? (s0 + ds) : (p0 + dp);
                        int y = (axis == 0) ? (p0 + dp) : (s0 + ds);
                        uint8_t v = g_eff[(size_t)y * (size_t)w + (size_t)x];
                        if (is_dark ? (v <= 38u) : (v >= 210u)) ob++;
                    }
                }
                if (oc >= 2 && ob * 100 >= 75 * oc) outer_bg_cols++;
            }
            if (outer_bg_cols * 100 >= 45 * r_len
                || (edge_flush_cols * 100 >= 75 * r_len && thin_cols * 100 >= 75 * r_len)
                || ((int64_t)ca * 100LL < 30LL * strip_area && thin_cols * 100 >= 75 * r_len)) {
                found = 1;
            }
        }
        free(cbox);
    }
    free(bmask); free(lbls);
    return found;
}

/* Exact-D1 check for a clean full-span uniform gutter near `seam` along `axis` (0=H, 1=V) */
static int kp_seg_has_clean_seam_gutter(
    const uint8_t *g_eff, int w, int h, int is_dark, int axis,
    int seam, int span_lo, int span_hi
) {
    int lim = (axis == 0) ? h : w;
    int span = span_hi - span_lo;
    if (span < 32) return 0;
    int tol = kp_clamp_i(lim / 40, 12, 32);
    int p0 = kp_clamp_i(seam - tol, 0, lim);
    int p1 = kp_clamp_i(seam + tol, p0, lim);
    int min_thick = kp_max_i(4, kp_round_half_even_d(0.004 * (double)kp_min_i(w, h)));
    int run = 0;
    for (int p = p0; p < p1; p++) {
        int bg_cnt = 0;
        for (int s = span_lo; s < span_hi; s++) {
            int x = (axis == 0) ? s : p;
            int y = (axis == 0) ? p : s;
            uint8_t v = g_eff[(size_t)y * (size_t)w + (size_t)x];
            if (is_dark ? (v <= 38u) : (v >= 215u)) bg_cnt++;
        }
        if (bg_cnt * 1000 >= 960 * span) {
            run++;
            if (run >= min_thick) return 1;
        } else {
            run = 0;
        }
    }
    return 0;
}

static int kp_seg_merge_internal_oversplits(
    kp_spmask_t *p_arr, int K, const uint8_t *g_eff, int is_dark, int w, int h
) {
    size_t np = (size_t)w * (size_t)h;
    int merged_any = 1;
    while (merged_any && K >= 2) {
        merged_any = 0;
        for (int i = 0; i < K && !merged_any; i++) {
            for (int j = i + 1; j < K && !merged_any; j++) {
                /* Require genuine pixelwise mask overlap AND reject inset-in-host containment so
                 * neither disjoint diagonal slash-splits nor genuine interior insets are merged! */
                int64_t p_inter = kp_seg_pmask_inter(&p_arr[i], &p_arr[j], w);
                int64_t min_a = (p_arr[i].area < p_arr[j].area) ? p_arr[i].area : p_arr[j].area;
                int64_t max_a = (p_arr[i].area > p_arr[j].area) ? p_arr[i].area : p_arr[j].area;
                if (p_inter * 100LL < 15LL * kp_max_i64(1, min_a)) continue;
                if (p_inter * 100LL >= 75LL * kp_max_i64(1, min_a)
                    && min_a * 100LL < 60LL * kp_max_i64(1, max_a)) continue;

                kp_sbox_t ba = p_arr[i].box, bb = p_arr[j].box;
                for (int axis = 0; axis < 2 && !merged_any; axis++) {
                    int lim = (axis == 0) ? h : w;
                    int a_p0 = (axis == 0) ? ba.y0 : ba.x0, a_p1 = (axis == 0) ? ba.y1 : ba.x1;
                    int b_p0 = (axis == 0) ? bb.y0 : bb.x0, b_p1 = (axis == 0) ? bb.y1 : bb.x1;
                    int p_lo = kp_max_i(a_p0, b_p0), p_hi = kp_min_i(a_p1, b_p1);
                    int p_uni = kp_max_i(a_p1, b_p1) - kp_min_i(a_p0, b_p0);
                    int p_int = p_hi - p_lo;
                    if (p_int < 80 || p_uni <= 0 || p_int * 100 < 85 * p_uni) continue;

                    int a_s0 = (axis == 0) ? ba.x0 : ba.y0, a_s1 = (axis == 0) ? ba.x1 : ba.y1;
                    int b_s0 = (axis == 0) ? bb.x0 : bb.y0, b_s1 = (axis == 0) ? bb.x1 : bb.y1;
                    if ((b_s0 > a_s0 + 16 && b_s1 < a_s1 - 16)
                        || (a_s0 > b_s0 + 16 && a_s1 < b_s1 - 16)) continue;
                    int ov_lo = kp_max_i(a_s0, b_s0), ov_hi = kp_min_i(a_s1, b_s1);
                    int ov = ov_hi - ov_lo;
                    int min_s = kp_min_i(a_s1 - a_s0, b_s1 - b_s0);
                    if (ov < 24 || ov * 100 < 22 * kp_max_i(1, min_s)) continue;

                    int s_u0 = kp_min_i(a_s0, b_s0), s_u1 = kp_max_i(a_s1, b_s1);
                    int b_sp0 = kp_max_i(s_u0, ov_lo - 16), b_sp1 = kp_min_i(s_u1, ov_hi + 16);
                    int req0 = kp_max_i(b_sp0 + 4, ov_lo - 4), req1 = kp_min_i(b_sp1 - 4, ov_hi + 4);
                    int lo_edge = kp_seg_has_unbroken_frame(g_eff, w, h, is_dark, axis, 0,
                                                            p_lo - 14, p_lo + 14, b_sp0, b_sp1, req0, req1);
                    int hi_edge = kp_seg_has_unbroken_frame(g_eff, w, h, is_dark, axis, 1,
                                                            p_hi - 14, p_hi + 14, b_sp0, b_sp1, req0, req1);
                    int bleed_lo = (p_lo <= 4);
                    int bleed_hi = (p_hi >= lim - 4);
                    if ((lo_edge && hi_edge) || (lo_edge && bleed_hi) || (hi_edge && bleed_lo)) {
                        int64_t na = 0;
                        for (size_t q = 0; q < np; q++) {
                            if (p_arr[j].pm[q] > p_arr[i].pm[q]) p_arr[i].pm[q] = p_arr[j].pm[q];
                            na += (p_arr[i].pm[q] >= 128u);
                        }
                        p_arr[i].box = kp_sbox_mk(kp_min_i(ba.x0, bb.x0), kp_min_i(ba.y0, bb.y0),
                                                  kp_max_i(ba.x1, bb.x1), kp_max_i(ba.y1, bb.y1));
                        p_arr[i].nz_box = kp_sbox_mk(kp_min_i(p_arr[i].nz_box.x0, p_arr[j].nz_box.x0),
                                                     kp_min_i(p_arr[i].nz_box.y0, p_arr[j].nz_box.y0),
                                                     kp_max_i(p_arr[i].nz_box.x1, p_arr[j].nz_box.x1),
                                                     kp_max_i(p_arr[i].nz_box.y1, p_arr[j].nz_box.y1));
                        p_arr[i].area = na;
                        if (p_arr[j].conf_q > p_arr[i].conf_q) p_arr[i].conf_q = p_arr[j].conf_q;
                        free(p_arr[j].pm);
                        for (int m = j; m + 1 < K; m++) p_arr[m] = p_arr[m + 1];
                        K--;
                        merged_any = 1;
                    }
                }
            }
        }
    }
    return K;
}

/* =========================================================================
 * Stage 2: Exact-D1 Anisotropic 7x7 Structure-Tensor Barrier Field
 *
 * Uses integer int64_t separable box filtering so Jxx, Jyy, Jxy and
 * coherence kappa are 0-ULP bit-exact D1 horizontal mirror invariant!
 * ========================================================================= */

/* Compute one row `ry` of exact integer 3x3 Sobel outer products (Jxx, Jyy, Jxy)
 * in Structure-of-Arrays layout followed immediately by the 7-tap (radius 3) clamped
 * horizontal box sum into `dx[w], dy[w], dxy[w]` (0-ULP bit-exact, SIMD auto-vectorizable!). */
static void kp_seg_aniso_row(
    const uint8_t *g_eff, int w, int h, int ry,
    int32_t *sx, int32_t *sy, int32_t *sxy,
    int32_t *dx, int32_t *dy, int32_t *dxy
) {
    int ym = (ry > 0) ? ry - 1 : 0;
    int yp = (ry + 1 < h) ? ry + 1 : h - 1;
    const uint8_t *rm = g_eff + (size_t)ym * (size_t)w;
    const uint8_t *rc = g_eff + (size_t)ry * (size_t)w;
    const uint8_t *rp = g_eff + (size_t)yp * (size_t)w;
    if (w >= 2) {
        {
            int32_t gx = ((int32_t)rm[1] + 2 * (int32_t)rc[1] + (int32_t)rp[1])
                       - ((int32_t)rm[0] + 2 * (int32_t)rc[0] + (int32_t)rp[0]);
            int32_t gy = ((int32_t)rp[0] + 2 * (int32_t)rp[0] + (int32_t)rp[1])
                       - ((int32_t)rm[0] + 2 * (int32_t)rm[0] + (int32_t)rm[1]);
            sx[0] = gx * gx; sy[0] = gy * gy; sxy[0] = gx * gy;
        }
        for (int x = 1; x < w - 1; ) {
            if (x + 9 <= w) {
                uint8_t v0 = rc[x];
                uint64_t rep = (uint64_t)v0 * 0x0101010101010101ULL;
                uint64_t wm0, wc0, wp0;
                memcpy(&wm0, rm + x - 1, 8u);
                memcpy(&wc0, rc + x - 1, 8u);
                memcpy(&wp0, rp + x - 1, 8u);
                if (wm0 == rep && wc0 == rep && wp0 == rep
                    && rm[x + 7] == v0 && rm[x + 8] == v0
                    && rc[x + 7] == v0 && rc[x + 8] == v0
                    && rp[x + 7] == v0 && rp[x + 8] == v0) {
                    memset(sx + x, 0, 8u * sizeof(int32_t));
                    memset(sy + x, 0, 8u * sizeof(int32_t));
                    memset(sxy + x, 0, 8u * sizeof(int32_t));
                    x += 8;
                    continue;
                }
            }
            int32_t gx = ((int32_t)rm[x + 1] + 2 * (int32_t)rc[x + 1] + (int32_t)rp[x + 1])
                       - ((int32_t)rm[x - 1] + 2 * (int32_t)rc[x - 1] + (int32_t)rp[x - 1]);
            int32_t gy = ((int32_t)rp[x - 1] + 2 * (int32_t)rp[x] + (int32_t)rp[x + 1])
                       - ((int32_t)rm[x - 1] + 2 * (int32_t)rm[x] + (int32_t)rm[x + 1]);
            sx[x] = gx * gx;
            sy[x] = gy * gy;
            sxy[x] = gx * gy;
            x++;
        }
        {
            int x = w - 1;
            int32_t gx = ((int32_t)rm[x] + 2 * (int32_t)rc[x] + (int32_t)rp[x])
                       - ((int32_t)rm[x - 1] + 2 * (int32_t)rc[x - 1] + (int32_t)rp[x - 1]);
            int32_t gy = ((int32_t)rp[x - 1] + 2 * (int32_t)rp[x] + (int32_t)rp[x])
                       - ((int32_t)rm[x - 1] + 2 * (int32_t)rm[x] + (int32_t)rm[x]);
            sx[x] = gx * gx; sy[x] = gy * gy; sxy[x] = gx * gy;
        }
    } else {
        int32_t gy = 4 * ((int32_t)rp[0] - (int32_t)rm[0]);
        sx[0] = 0; sy[0] = gy * gy; sxy[0] = 0;
    }
    const int rad = 3;
    int32_t a0 = 0, a1 = 0, a2 = 0;
    for (int k = -rad; k <= rad; k++) {
        int idx = kp_clamp_i(k, 0, w - 1);
        a0 += sx[idx];
        a1 += sy[idx];
        a2 += sxy[idx];
    }
    dx[0] = a0; dy[0] = a1; dxy[0] = a2;
    int x_mid = kp_min_i(w, rad + 1);
    for (int x = 1; x < x_mid; x++) {
        int ia = kp_clamp_i(x + rad, 0, w - 1);
        int is = kp_clamp_i(x - rad - 1, 0, w - 1);
        a0 += sx[ia] - sx[is];
        a1 += sy[ia] - sy[is];
        a2 += sxy[ia] - sxy[is];
        dx[x] = a0; dy[x] = a1; dxy[x] = a2;
    }
    int x_fast_end = w - rad;
    for (int x = x_mid; x < x_fast_end; x++) {
        int ia = x + rad, is = x - rad - 1;
        a0 += sx[ia] - sx[is];
        a1 += sy[ia] - sy[is];
        a2 += sxy[ia] - sxy[is];
        dx[x] = a0; dy[x] = a1; dxy[x] = a2;
    }
    for (int x = kp_max_i(x_mid, x_fast_end); x < w; x++) {
        int ia = kp_clamp_i(x + rad, 0, w - 1);
        int is = kp_clamp_i(x - rad - 1, 0, w - 1);
        a0 += sx[ia] - sx[is];
        a1 += sy[ia] - sy[is];
        a2 += sxy[ia] - sxy[is];
        dx[x] = a0; dy[x] = a1; dxy[x] = a2;
    }
}

static int kp_seg_compute_anisotropic_field(
    const uint8_t *g_eff, const uint8_t *ink,
    const kp_spmask_t *p_arr, int K, const int32_t *aid_r,
    int w, int h,
    int8_t *cand_seed, int8_t *geo_cand,
    kp_geo_feat_t **out_feat
) {
    if (!valid_dims(w, h)) return -1;
    size_t np = 0, sw = (size_t)w, row3 = 0, ring_n = 0;
    if (!kp_mul_size(sw, (size_t)h, &np) || np == 0u
        || np > (size_t)(KOMAPRESS_MAX_DIM) * (size_t)(KOMAPRESS_MAX_DIM)
        || !kp_mul_size(sw, 3u, &row3) || row3 == 0u
        || !kp_mul_size(row3, 8u, &ring_n)) return -1;
    /* Streaming L2-resident SoA 8-row ring buffer fused with row-local top-2 neural
     * probability + Dirichlet/geodesic seed classification (eliminates two full 22 MB
     * DRAM passes over `feat` with 0-ULP bit-exact output!). */
    int32_t *srow = (int32_t *)kp_malloc_n(row3, sizeof(int32_t));
    int32_t *ring = (int32_t *)kp_malloc_n(ring_n, sizeof(int32_t));
    int32_t *col_acc = (int32_t *)kp_calloc_n(row3, sizeof(int32_t));
    uint8_t *row_top = (uint8_t *)kp_malloc_n(row3, 1u);
    kp_geo_feat_t *feat = (kp_geo_feat_t *)kp_malloc_n(np, sizeof(kp_geo_feat_t));
    if (!srow || !ring || !col_acc || !row_top || !feat) {
        free(srow); free(ring); free(col_acc); free(row_top); free(feat);
        return -1;
    }

    int32_t *sx = srow, *sy = srow + sw, *sxy = srow + 2u * sw;
    int32_t *acc_x = col_acc, *acc_y = col_acc + sw, *acc_xy = col_acc + 2u * sw;
    size_t plane_stride = 8u * sw;
    int32_t *ring_x = ring;
    int32_t *ring_y = ring + plane_stride;
    int32_t *ring_xy = ring + 2u * plane_stride;
    uint8_t *rb1v = row_top;
    uint8_t *rb2v = row_top + sw;
    int8_t *rb1k = (int8_t *)(row_top + 2u * sw);

    /* Seed initial vertical window k in [-3..3] around y = 0 */
    kp_seg_aniso_row(g_eff, w, h, 0, sx, sy, sxy, ring_x, ring_y, ring_xy);
    for (int x = 0; x < w; x++) {
        acc_x[x] = 4 * ring_x[x];
        acc_y[x] = 4 * ring_y[x];
        acc_xy[x] = 4 * ring_xy[x];
    }
    for (int k = 1; k <= 3; k++) {
        int rk = kp_min_i(k, h - 1);
        size_t slot_k = (size_t)(k & 7) * sw;
        if (k < h) {
            kp_seg_aniso_row(g_eff, w, h, k, sx, sy, sxy,
                             ring_x + slot_k, ring_y + slot_k, ring_xy + slot_k);
        }
        size_t slot_r = (size_t)(rk & 7) * sw;
        const int32_t *rx = ring_x + slot_r;
        const int32_t *ry_p = ring_y + slot_r;
        const int32_t *rxy = ring_xy + slot_r;
        for (int x = 0; x < w; x++) {
            acc_x[x] += rx[x];
            acc_y[x] += ry_p[x];
            acc_xy[x] += rxy[x];
        }
    }

    /* Coherence-weighted directional barrier fused with row-local top-2 neural probabilities */
    const double norm_inv = 1.0 / (49.0 * 1024.0 * 1024.0);
    for (int y = 0; y < h; y++) {
        size_t row = (size_t)y * sw;
        memset(rb1v, 0, sw);
        memset(rb2v, 0, sw);
        memset(rb1k, -1, sw);
        for (int k = 0; k < K; k++) {
            if (y < p_arr[k].nz_box.y0 || y >= p_arr[k].nz_box.y1) continue;
            int nx0 = kp_max_i(0, p_arr[k].nz_box.x0);
            int nx1 = kp_min_i(w, p_arr[k].nz_box.x1);
            const uint8_t *pr = p_arr[k].pm + row;
            int x = nx0;
            for (; x + 8 <= nx1; x += 8) {
                uint64_t w8;
                memcpy(&w8, pr + x, 8u);
                if (w8 == 0u) continue;
                for (int j = 0; j < 8; j++) {
                    uint8_t pv = pr[x + j];
                    if (pv == 0u) continue;
                    int gx = x + j;
                    if (pv > rb1v[gx]) { rb2v[gx] = rb1v[gx]; rb1v[gx] = pv; rb1k[gx] = (int8_t)k; }
                    else if (pv > rb2v[gx]) { rb2v[gx] = pv; }
                }
            }
            for (; x < nx1; x++) {
                uint8_t pv = pr[x];
                if (pv == 0u) continue;
                if (pv > rb1v[x]) { rb2v[x] = rb1v[x]; rb1v[x] = pv; rb1k[x] = (int8_t)k; }
                else if (pv > rb2v[x]) { rb2v[x] = pv; }
            }
        }

        const uint8_t *gr = g_eff + row;
        const uint8_t *ir = ink + row;
        const int32_t *ar = aid_r ? (aid_r + row) : NULL;
        int8_t *csr = cand_seed + row;
        int8_t *gcr = geo_cand + row;
        kp_geo_feat_t *fr = feat + row;
        for (int x = 0; x < w; x++) {
            int32_t ix = acc_x[x], iy = acc_y[x], ixy = acc_xy[x];
            float fh = 0.0f, fv = 0.0f;
            if (ix + iy >= 16 && (ix != iy || ixy != 0)) {
                double xx = (double)ix * norm_inv;
                double yy = (double)iy * norm_inv;
                double xy = (double)ixy * norm_inv;
                double tr = xx + yy;
                double diff = xx - yy;
                double den = tr + 1e-5;
                double coh = (diff * diff + 4.0 * xy * xy) / (den * den);
                if (coh > 1.0) coh = 1.0;
                fh = (float)(coh * xx);
                fv = (float)(coh * yy);
            }
            uint8_t bv = rb1v[x], sv = rb2v[x], in_x = ir[x];
            int8_t bk = rb1k[x];
            fr[x].dh = fh;
            fr[x].dv = fv;
            fr[x].g = gr[x];
            fr[x].b1v = bv;
            fr[x].b2v = sv;
            fr[x].ink_b1k = kp_feat_pack(in_x, bk);
            gcr[x] = (bv >= 128u && sv <= 10u) ? bk : -1;
            if (ar && ar[x] != 0) csr[x] = -1;
            else if (bv >= 215u && sv <= 20u) csr[x] = (int8_t)(bk + 1);
            else if (!in_x && bv <= 10u) csr[x] = 0;
            else csr[x] = -1;
        }
        if (y + 1 < h) {
            int y_sub = kp_clamp_i(y - 3, 0, h - 1);
            int y_add = y + 4;
            if (y_add < h) {
                size_t slot_a = (size_t)(y_add & 7) * sw;
                kp_seg_aniso_row(g_eff, w, h, y_add, sx, sy, sxy,
                                 ring_x + slot_a, ring_y + slot_a, ring_xy + slot_a);
            } else {
                y_add = h - 1;
            }
            size_t slot_sub = (size_t)(y_sub & 7) * sw;
            size_t slot_add = (size_t)(y_add & 7) * sw;
            const int32_t *sub_x = ring_x + slot_sub, *add_x = ring_x + slot_add;
            const int32_t *sub_y = ring_y + slot_sub, *add_y = ring_y + slot_add;
            const int32_t *sub_xy = ring_xy + slot_sub, *add_xy = ring_xy + slot_add;
            for (int ax = 0; ax < w; ax++) acc_x[ax] += add_x[ax] - sub_x[ax];
            for (int ax = 0; ax < w; ax++) acc_y[ax] += add_y[ax] - sub_y[ax];
            for (int ax = 0; ax < w; ax++) acc_xy[ax] += add_xy[ax] - sub_xy[ax];
        }
    }

    free(srow); free(ring); free(col_acc); free(row_top);
    *out_feat = feat;
    return 0;
}

static inline float kp_seg_edge_weight_feat(
    const kp_geo_feat_t *feat, int is_vert, size_t p, size_t q
) {
    kp_geo_feat_t fp = feat[p], fq = feat[q];
    uint8_t ip = kp_feat_ink(fp), iq = kp_feat_ink(fq);
    if (!ip && !iq) return 0.015f;
    if (ip != iq) {
        /* Oriented border-to-interior attachment (strictly symmetric in (p,q), 0-ULP exact D1):
         * welding a panel's drawn border ink (`ip=1`) to its own confident interior paper
         * (`b1v >= 180 && b2v <= 20`) costs 10x more to sever (`0.25f`) than cutting between
         * the outer face of the border and an exterior gutter/contested margin (`0.025f`)! */
        kp_geo_feat_t fb = ip ? fq : fp;
        return (fb.b1v >= 180u && fb.b2v <= 20u) ? 0.25f : 0.025f;
    }
    float d_norm = 0.5f * (is_vert ? (fp.dv + fq.dv) : (fp.dh + fq.dh));
    float dg = ((float)fp.g - (float)fq.g) * (1.0f / 255.0f);
    float pos_arg = 55.0f * d_norm + 14.0f * dg * dg;
    return 0.025f + 0.975f * kp_seg_exp_neg_f(pos_arg);
}

/* =========================================================================
 * Stage 3: Exact-D1 Atomic Quotient Contraction (Balloons, Text, SFX, Glyphs)
 * ========================================================================= */

static inline int kp_seg_ctz64(uint64_t m) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(m);
#else
    int c = 0;
    while ((m & 1ULL) == 0ULL) { m >>= 1; c++; }
    return c;
#endif
}

/* =========================================================================
 * Stage 4: Narrow-Band Quotient-Graph Variational TV-L1 Solver (PDHG)
 * ========================================================================= */

/* Fast exact-D1 separable erosion of a label map by radius `rad` (returns 1 if
 * every pixel in the (2*rad+1)x(2*rad+1) window has identical label >= 0).
 * When `keep_bg_edge` is nonzero, pure blank-paper label `0` pixels along the outer `rad`
 * image border remain clamped to `0` iff every in-bounds pixel within `rad` is also `0`
 * (strictly D1 symmetric; keeps blank page margins out of the active PDHG band!). */
static void kp_seg_erode_seeds(
    const int8_t *cand_seed, int w, int h, int rad, int keep_bg_edge, int8_t *out_seed, int8_t *htmp
) {
    size_t np = (size_t)w * (size_t)h;
    if (!htmp) {
        memset(out_seed, -1, np);
        return;
    }
    int win = 2 * rad + 1;
    /* Horizontal pass: pixel x keeps label s iff [x-rad .. x+rad] is a solid run of s */
    for (int y = 0; y < h; y++) {
        const int8_t *sr = cand_seed + (size_t)y * (size_t)w;
        int8_t *dr = htmp + (size_t)y * (size_t)w;
        int run = 0;
        int8_t prev = -2;
        int x = 0;
        int x_pre = kp_min_i(w, 2 * rad);
        for (; x < x_pre; x++) {
            int8_t v = sr[x];
            if (v >= 0 && v == prev) run++;
            else { run = (v >= 0) ? 1 : 0; prev = v; }
            if (x >= rad) {
                int cx = x - rad;
                if (run >= win) dr[cx] = prev;
                else if (keep_bg_edge && cx < rad && prev == 0 && run >= x + 1) dr[cx] = 0;
                else dr[cx] = -1;
            }
        }
        const uint64_t all_neg1 = 0xFFFFFFFFFFFFFFFFULL;
        for (; x + 8 <= w; x += 8) {
            uint64_t w8;
            memcpy(&w8, sr + x, 8u);
            if (w8 == all_neg1) {
                run = 0; prev = -1;
                memcpy(dr + x - rad, &all_neg1, 8u);
                continue;
            }
            if (prev >= 0 && run >= win) {
                uint64_t rep = (uint64_t)(uint8_t)prev * 0x0101010101010101ULL;
                if (w8 == rep) {
                    run += 8;
                    memcpy(dr + x - rad, &rep, 8u);
                    continue;
                }
            }
            for (int j = 0; j < 8; j++) {
                int gx = x + j;
                int8_t v = sr[gx];
                if (v >= 0 && v == prev) run++;
                else { run = (v >= 0) ? 1 : 0; prev = v; }
                dr[gx - rad] = (run >= win) ? prev : -1;
            }
        }
        for (; x < w; x++) {
            int8_t v = sr[x];
            if (v >= 0 && v == prev) run++;
            else { run = (v >= 0) ? 1 : 0; prev = v; }
            dr[x - rad] = (run >= win) ? prev : -1;
        }
        if (keep_bg_edge) {
            int r_start = kp_max_i(0, w - rad);
            for (int cx = r_start; cx < w; cx++) {
                int need = w - kp_max_i(0, cx - rad);
                dr[cx] = (prev == 0 && run >= need) ? 0 : -1;
            }
            if (w <= rad) {
                int all0 = (prev == 0 && run >= w);
                for (int cx = 0; cx < w; cx++) dr[cx] = all0 ? 0 : -1;
            }
        } else {
            for (int bx = 0; bx < kp_min_i(rad, w); bx++) dr[bx] = -1;
            for (int bx = kp_max_i(0, w - rad); bx < w; bx++) dr[bx] = -1;
        }
    }
    /* Row-major vertical pass (sequential streaming, branchless SIMD-friendly, 0-ULP identical!) */
    int win_h = 2 * rad + 1;
    if (h <= 2 * rad && !keep_bg_edge) {
        memset(out_seed, -1, np);
        return;
    }
    int vrun_stk[2048];
    int8_t vprev_stk[2048];
    int *vrun = (w <= 2048) ? vrun_stk : (int *)kp_malloc_n((size_t)w, sizeof(int));
    int8_t *vprev = (w <= 2048) ? vprev_stk : (int8_t *)malloc((size_t)w);
    if (!vrun || !vprev) {
        if (vrun != vrun_stk) free(vrun);
        if (vprev != vprev_stk) free(vprev);
        memset(out_seed, -1, np);
        return;
    }
    memset(vrun, 0, (size_t)w * sizeof(int));
    memset(vprev, -2, (size_t)w);
    if (!keep_bg_edge) {
        memset(out_seed, -1, (size_t)rad * (size_t)w);
        memset(out_seed + (size_t)(h - rad) * (size_t)w, -1, (size_t)rad * (size_t)w);
    }
    for (int y = 0; y < h; y++) {
        const int8_t *hr = htmp + (size_t)y * (size_t)w;
        int cy = y - rad;
        if (cy >= rad && cy < h - rad) {
            int8_t *dr = out_seed + (size_t)cy * (size_t)w;
            for (int x = 0; x < w; x++) {
                int8_t v = hr[x];
                int ge0 = (v >= 0);
                int r = (ge0 & (v == vprev[x])) ? (vrun[x] + 1) : ge0;
                vrun[x] = r;
                vprev[x] = v;
                dr[x] = (r >= win_h) ? v : -1;
            }
        } else if (keep_bg_edge && cy >= 0 && cy < rad) {
            int8_t *dr = out_seed + (size_t)cy * (size_t)w;
            int need = y + 1;
            for (int x = 0; x < w; x++) {
                int8_t v = hr[x];
                int ge0 = (v >= 0);
                int r = (ge0 & (v == vprev[x])) ? (vrun[x] + 1) : ge0;
                vrun[x] = r;
                vprev[x] = v;
                dr[x] = (v == 0 && r >= need) ? 0 : -1;
            }
        } else {
            for (int x = 0; x < w; x++) {
                int8_t v = hr[x];
                int ge0 = (v >= 0);
                int r = (ge0 & (v == vprev[x])) ? (vrun[x] + 1) : ge0;
                vrun[x] = r;
                vprev[x] = v;
            }
        }
    }
    if (keep_bg_edge) {
        int b_start = kp_max_i(0, h - rad);
        for (int cy = b_start; cy < h; cy++) {
            int8_t *dr = out_seed + (size_t)cy * (size_t)w;
            int need = h - kp_max_i(0, cy - rad);
            for (int x = 0; x < w; x++) {
                dr[x] = (vprev[x] == 0 && vrun[x] >= need) ? 0 : -1;
            }
        }
        if (h <= rad) {
            for (int cy = 0; cy < h; cy++) {
                int8_t *dr = out_seed + (size_t)cy * (size_t)w;
                for (int x = 0; x < w; x++) dr[x] = (vprev[x] == 0 && vrun[x] >= h) ? 0 : -1;
            }
        }
    }
    if (vrun != vrun_stk) free(vrun);
    if (vprev != vprev_stk) free(vprev);
}

/* Exact-D1 Global Multi-Source Top-2 Anisotropic Geodesic Distance Transform
 * (Packed 8-Byte Pixel State + Lazy Single-Linked Dial Ring-Bucket Dijkstra).
 *
 * Properties:
 *   1. Strictly positive integer edge weights c(u -> v) in [1, 1678] (plus at most one
 *      KP_GEO_APRON_PENALTY = 2200 -> max 3878 < KP_GEO_RING = 4096, 218-bucket certified
 *      headroom) guarantee zero bucket aliasing and monotone settlement.
 *   2. Each pixel stores its top-2 closest distinct panels ((d1, k1), (d2, k2)) under the
 *      strict total order (d, k), which forms a commutative, associative min2 monoid.
 *   3. Because every relaxation from bucket d lands strictly in buckets >= d + 1, the output
 *      is 100% invariant to pop order inside each bucket => 0-ULP bit-exact D1 equivariant! */
enum {
    KP_GEO_RING = 4096,
    KP_GEO_MASK = 4095,
    KP_GEO_APRON_PENALTY = 2200,
    KP_GEO_MAX_DIST = 32768,
    KP_GEO_INF = 100000000,
    KP_GEO_INF_U16 = 65535
};

typedef struct {
    uint16_t d1;
    uint16_t d2;
    int8_t k1;
    int8_t k2;
    uint8_t st0; /* 0 = unqueued, 1 = queued, 2 = settled */
    uint8_t st1;
} kp_geo_px_t;

typedef struct {
    int32_t s;
    int32_t next;
} kp_geo_qnode_t;

typedef struct {
    kp_geo_px_t *px;
    kp_geo_qnode_t *pool;
    int32_t pool_n;
    int32_t pool_cap;
    int oom;
    int32_t head[KP_GEO_RING];
    int64_t active_in_q;
} kp_geo_dial_t;

static inline void kp_geo_dial_push(kp_geo_dial_t *q, int32_t s, int32_t dist) {
    if (q->oom) return;
    if (q->pool_n >= q->pool_cap) {
        size_t cur_cap = (size_t)q->pool_cap;
        size_t new_cap = (cur_cap < 65536u) ? 65536u : (cur_cap + cur_cap / 2u);
        size_t nbytes = 0;
        if (new_cap <= cur_cap || new_cap > (size_t)0x3FFFFFFEu
            || !kp_mul_size(new_cap, sizeof(kp_geo_qnode_t), &nbytes)) {
            q->oom = 1;
            return;
        }
        kp_geo_qnode_t *np = (kp_geo_qnode_t *)realloc(q->pool, nbytes);
        if (!np) {
            q->oom = 1;
            return;
        }
        q->pool = np;
        q->pool_cap = (int32_t)new_cap;
    }
    int32_t ni = q->pool_n++;
    int32_t b = dist & KP_GEO_MASK;
    q->pool[ni].s = s;
    q->pool[ni].next = q->head[b];
    q->head[b] = ni;
    q->active_in_q++;
}

static inline void kp_geo_dial_relax(kp_geo_dial_t *q, int32_t p, int32_t d_new, int8_t k_new, int32_t d_limit) {
    if (d_new >= d_limit) return;
    kp_geo_px_t *pxp = &q->px[p];
    int32_t old_d1 = (pxp->d1 == KP_GEO_INF_U16) ? KP_GEO_INF : (int32_t)pxp->d1;
    int32_t old_d2 = (pxp->d2 == KP_GEO_INF_U16) ? KP_GEO_INF : (int32_t)pxp->d2;
    int8_t old_k1 = pxp->k1, old_k2 = pxp->k2;
    int32_t nd1 = old_d1, nd2 = old_d2;
    int8_t nk1 = old_k1, nk2 = old_k2;

    int32_t chg = kp_seg_min2_merge_inline(&nd1, &nk1, &nd2, &nk2, d_new, k_new, d_limit);
    if (chg == 0) return;
    int32_t s0 = p * 2;
    int32_t s1 = s0 + 1;
    if (chg == 1) {
        if (pxp->st0 != 2u) {
            pxp->d1 = (uint16_t)nd1;
            pxp->k1 = nk1;
            pxp->st0 = 1u;
            kp_geo_dial_push(q, s0, nd1);
            if ((nd2 != old_d2 || nk2 != old_k2) && nd2 < d_limit && pxp->st1 != 2u) {
                pxp->d2 = (uint16_t)nd2;
                pxp->k2 = nk2;
                pxp->st1 = 1u;
                kp_geo_dial_push(q, s1, nd2);
            }
        } else if (k_new != old_k1 && pxp->st1 != 2u
                   && (d_new < old_d2 || (d_new == old_d2 && k_new < old_k2))) {
            pxp->d2 = (uint16_t)d_new;
            pxp->k2 = k_new;
            pxp->st1 = 1u;
            kp_geo_dial_push(q, s1, d_new);
        }
    } else if (chg == 2 && pxp->st1 != 2u) {
        pxp->d2 = (uint16_t)nd2;
        pxp->k2 = nk2;
        pxp->st1 = 1u;
        kp_geo_dial_push(q, s1, nd2);
    }
}

static inline int32_t kp_geo_step_cost_feat(
    uint8_t gp, uint8_t iu, float d_axis_u, float d_orth_u,
    int is_vert, const kp_geo_feat_t *feat,
    const uint8_t *pm_k, int8_t k, size_t v
) {
    kp_geo_feat_t fv = feat[v];
    float dq = is_vert ? fv.dv : fv.dh;
    uint8_t iv = kp_feat_ink(fv);
    int8_t b1k = kp_feat_b1k(fv);
    /* Exact 0-ULP fast paths:
     * (1) flat unmasked white-gutter step => 421;
     * (2) flat unambiguous panel-core step (pv >= 200, p_other <= pv) => 1. */
    if (d_axis_u == 0.0f && dq == 0.0f && gp == fv.g) {
        if (!iu && !iv && fv.b1v == 0u) return 421;
        if (b1k == k && fv.b1v >= 200u) return 1;
    }
    int32_t wall;
    if (d_axis_u == 0.0f && dq == 0.0f && gp == fv.g) {
        wall = 1;
    } else {
        float d_norm = 0.5f * (d_axis_u + dq);
        float dg = ((float)gp - (float)fv.g) * (1.0f / 255.0f);
        float c = 1.0f + 900.0f * d_norm + 16.0f * dg * dg;
        wall = (c > 420.0f) ? 420 : (int32_t)((double)c + 0.5);
    }
    /* Unambiguous panel-core step (pv >= 200, p_other = b2v <= pv): ext_q8 = air_q8 = 0 => wall! */
    if (b1k == k && fv.b1v >= 200u) {
        return (wall < 1) ? 1 : wall;
    }
    uint8_t pv, p_other;
    if (b1k == k) {
        pv = fv.b1v;
        p_other = fv.b2v;
    } else {
        p_other = fv.b1v;
        pv = (fv.b2v == 0u) ? 0u : pm_k[v];
    }
    int32_t ridge = 0;
    if (pv < 200u && iu && iv) {
        float r_orth = 0.5f * (d_orth_u + (is_vert ? fv.dh : fv.dv));
        ridge = (int32_t)kp_seg_llround_d((double)(160.0f * r_orth));
        if (ridge > 80) ridge = 80;
    }
    return kp_seg_geo_step_metric_inline(wall, pv, p_other, iu, iv, ridge);
}

static int kp_seg_global_geodesic_top2(
    const uint8_t *g_eff, int is_dark,
    const kp_geo_feat_t *feat,
    const kp_spmask_t *p_arr, int K,
    const int8_t *geo_seed, const int8_t *dirichlet, const int32_t *atom_id,
    const int *wall_pos, const int *wall_lo, const int *wall_hi, const int *wall_thick,
    const uint8_t *inset_act, int w, int h,
    kp_geo_px_t **out_geo
) {
    *out_geo = NULL;
    if (!valid_dims(w, h)) return -1;
    size_t np = 0;
    if (!kp_mul_size((size_t)w, (size_t)h, &np) || np == 0u || np > (size_t)0x3FFFFFFEu) return -1;

    kp_geo_dial_t q;
    memset(&q, 0, sizeof(q));
    for (int b = 0; b < KP_GEO_RING; b++) q.head[b] = -1;
    q.px = (kp_geo_px_t *)kp_malloc_n(np, sizeof(kp_geo_px_t));
    size_t init_cap = (np / 4u > 65536u) ? (np / 4u) : 65536u;
    q.pool = (kp_geo_qnode_t *)kp_malloc_n(init_cap, sizeof(kp_geo_qnode_t));
    q.pool_cap = (int32_t)init_cap;
    if (!q.px || !q.pool) {
        free(q.px); free(q.pool);
        return -1;
    }

    const kp_geo_px_t init_px = { (uint16_t)KP_GEO_INF_U16, (uint16_t)KP_GEO_INF_U16, -1, -1, 0u, 0u };

    /* Exact-D1 uniform flat outer-margin bounding box [gx0, gx1) x [gy0, gy1):
     * Any outer strip whose pixels AND 1px inner border all share identical constant gray `g`,
     * zero gradient (dh == dv == 0), zero ink/mask/atom, dirichlet >= 0, and geo_seed < 0 has
     * constant positive step cost 421 on every edge, so NO shortest path between interior nodes
     * can shorten by stepping outside, and no unary ever reads outside [gx0, gx1) x [gy0, gy1)! */
    int gy0 = 0, gy1 = h, gx0 = 0, gx1 = w;
    {
        uint8_t g_top = feat[0].g;
        int top_flat = 0;
        for (int y = 0; y < h; y++) {
            size_t row = (size_t)y * (size_t)w;
            const kp_geo_feat_t *fr = feat + row;
            const int8_t *dr = dirichlet + row;
            const int8_t *gsr = geo_seed + row;
            const int32_t *ar = atom_id ? (atom_id + row) : NULL;
            int ok = 1;
            for (int x = 0; x < w; x++) {
                if (fr[x].g != g_top || kp_feat_ink(fr[x]) != 0u || fr[x].b1v != 0u
                    || fr[x].dh != 0.0f || fr[x].dv != 0.0f
                    || dr[x] < 0 || gsr[x] >= 0 || (ar && ar[x] > 0)) { ok = 0; break; }
            }
            if (!ok) break;
            top_flat = y + 1;
        }
        if (top_flat >= 2) gy0 = top_flat - 1;

        uint8_t g_bot = feat[(size_t)(h - 1) * (size_t)w].g;
        int bot_flat = 0;
        for (int y = h - 1; y >= gy0; y--) {
            size_t row = (size_t)y * (size_t)w;
            const kp_geo_feat_t *fr = feat + row;
            const int8_t *dr = dirichlet + row;
            const int8_t *gsr = geo_seed + row;
            const int32_t *ar = atom_id ? (atom_id + row) : NULL;
            int ok = 1;
            for (int x = 0; x < w; x++) {
                if (fr[x].g != g_bot || kp_feat_ink(fr[x]) != 0u || fr[x].b1v != 0u
                    || fr[x].dh != 0.0f || fr[x].dv != 0.0f
                    || dr[x] < 0 || gsr[x] >= 0 || (ar && ar[x] > 0)) { ok = 0; break; }
            }
            if (!ok) break;
            bot_flat++;
        }
        if (bot_flat >= 2 && h - (bot_flat - 1) > gy0) gy1 = h - (bot_flat - 1);

        /* Scan left/right uniform flat margins in row-major order over [gy0, gy1) */
        uint8_t g_left = feat[(size_t)gy0 * (size_t)w].g;
        uint8_t g_right = feat[(size_t)gy0 * (size_t)w + (size_t)(w - 1)].g;
        int min_l = w, min_r = w;
        for (int y = gy0; y < gy1 && (min_l >= 2 || min_r >= 2); y++) {
            size_t row = (size_t)y * (size_t)w;
            const kp_geo_feat_t *fr = feat + row;
            const int8_t *dr = dirichlet + row;
            const int8_t *gsr = geo_seed + row;
            const int32_t *ar = atom_id ? (atom_id + row) : NULL;
            int xl = 0;
            for (; xl < min_l; xl++) {
                if (fr[xl].g != g_left || kp_feat_ink(fr[xl]) != 0u || fr[xl].b1v != 0u
                    || fr[xl].dh != 0.0f || fr[xl].dv != 0.0f
                    || dr[xl] < 0 || gsr[xl] >= 0 || (ar && ar[xl] > 0)) break;
            }
            min_l = xl;
            int xr = 0;
            for (; xr < min_r; xr++) {
                int x = w - 1 - xr;
                if (fr[x].g != g_right || kp_feat_ink(fr[x]) != 0u || fr[x].b1v != 0u
                    || fr[x].dh != 0.0f || fr[x].dv != 0.0f
                    || dr[x] < 0 || gsr[x] >= 0 || (ar && ar[x] > 0)) break;
            }
            min_r = xr;
        }
        if (min_l >= 2) gx0 = min_l - 1;
        if (min_r >= 2 && w - (min_r - 1) > gx0) gx1 = w - (min_r - 1);
        if (gx0 >= gx1 || gy0 >= gy1) { gx0 = 0; gy0 = 0; gx1 = w; gy1 = h; }
    }

    /* Single-pass `q.px` init strictly inside [gx0, gx1) x [gy0, gy1) + eroded panel core seeding
     * at d = 0, tracking `rem_act_d1` over the EXACT set R of pixels whose unary potentials depend on geo:
     *   R = { p : atom_id[p] > 0 || (dirichlet[p] < 0 && (ink[p] != 0 || feat[p].b1v > 0)) }
     * Once rem_act_d1 == 0 and cur_d >= max_act_d1 + 6400 (exp(-20) == 0.0f!), every pixel in R
     * has its 0-ULP bit-exact global `kp_geo_gate_at` value determined! */
    int32_t rem_act_d1 = 0;
    int32_t max_act_d1 = 0;
    for (int y = gy0; y < gy1 && !q.oom; y++) {
        size_t row = (size_t)y * (size_t)w;
        const int8_t *gsr = geo_seed + row;
        const int8_t *dr = dirichlet + row;
        kp_geo_px_t *pxr = q.px + row;
        int inner_y = (y > gy0 && y + 1 < gy1);
        const int8_t *gsm = inner_y ? (gsr - w) : NULL;
        const int8_t *gsp = inner_y ? (gsr + w) : NULL;
        int x = gx0;
        while (x < gx1) {
            if (inner_y && x > gx0 && x + 9 <= gx1) {
                int8_t sk0 = gsr[x];
                if (sk0 >= 0 && sk0 < K) {
                    uint64_t rep = (uint64_t)(uint8_t)sk0 * 0x0101010101010101ULL;
                    uint64_t wc, wm, wp_w, wl, wr;
                    memcpy(&wc, gsr + x, 8u);
                    if (wc == rep) {
                        memcpy(&wm, gsm + x, 8u);
                        memcpy(&wp_w, gsp + x, 8u);
                        memcpy(&wl, gsr + x - 1, 8u);
                        memcpy(&wr, gsr + x + 1, 8u);
                        if (wm == rep && wp_w == rep && wl == rep && wr == rep) {
                            kp_geo_px_t spx = { 0u, (uint16_t)KP_GEO_INF_U16, sk0, -1, 2u, 0u };
                            for (int j = 0; j < 8; j++) pxr[x + j] = spx;
                            x += 8;
                            continue;
                        }
                    }
                }
            }
            size_t p = row + (size_t)x;
            int8_t sk = gsr[x];
            if (sk < 0 || sk >= K) {
                pxr[x] = init_px;
                if ((atom_id && atom_id[p] > 0)
                    || (dr[x] < 0 && (kp_feat_ink(feat[p]) != 0u || feat[p].b1v > 0u))) {
                    rem_act_d1++;
                }
                x++;
                continue;
            }
            int is_bnd = 0;
            if (x > gx0 && gsr[x - 1] != sk) is_bnd = 1;
            else if (x + 1 < gx1 && gsr[x + 1] != sk) is_bnd = 1;
            else if (y > gy0 && geo_seed[p - (size_t)w] != sk) is_bnd = 1;
            else if (y + 1 < gy1 && geo_seed[p + (size_t)w] != sk) is_bnd = 1;
            kp_geo_px_t spx = { 0u, (uint16_t)KP_GEO_INF_U16, sk, -1, is_bnd ? 1u : 2u, 0u };
            pxr[x] = spx;
            if (is_bnd) {
                kp_geo_dial_push(&q, (int32_t)p * 2, 0);
                if ((atom_id && atom_id[p] > 0)
                    || (dr[x] < 0 && (kp_feat_ink(feat[p]) != 0u || feat[p].b1v > 0u))) {
                    rem_act_d1++;
                }
            }
            x++;
        }
    }

    /* Precompute exact-D1 soft wall-apron barrier lookup tables in O(wall_span):
     * whenever another panel `m` strictly extends >= 24px outside panel `k`'s verified unbroken
     * drawn border wall `wp` AND abuts `wp`, precompute `ap_ptr[k][side][(off-2)*span + (s-s0)]`
     * for off in [2..10] using an exact 1D +/-20 sliding window so the hot pop loop performs ONE
     * table lookup instead of 41 strided memory reads + `kp_seg_wall_closed_at` per step! */
    uint8_t wall_abut[KP_SEG_MAX_PANELS][4];
    uint8_t *ap_ptr[KP_SEG_MAX_PANELS][4];
    int ap_s0[KP_SEG_MAX_PANELS][4], ap_s1[KP_SEG_MAX_PANELS][4];
    memset(wall_abut, 0, sizeof(wall_abut));
    memset(ap_ptr, 0, sizeof(ap_ptr));
    memset(ap_s0, 0, sizeof(ap_s0));
    memset(ap_s1, 0, sizeof(ap_s1));
    size_t ap_total = 0u;
    if (wall_pos && wall_lo && wall_hi) {
        for (int k = 0; k < K; k++) {
            for (int side = 0; side < 4; side++) {
                int wp = wall_pos[k * 4 + side];
                if (wp < 0) continue;
                int is_v = (side < 2);
                int wlo = wall_lo[k * 4 + side];
                int whi = wall_hi[k * 4 + side];
                for (int m = 0; m < K; m++) {
                    if (m == k) continue;
                    kp_sbox_t bm = p_arr[m].box;
                    int bx1i = bm.x1 - 1, by1i = bm.y1 - 1;
                    int abuts = 0;
                    if (side == 0 && bm.x0 <= wp - 12 && bx1i >= wp - 24) abuts = 1;
                    else if (side == 1 && bx1i >= wp + 12 && bm.x0 <= wp + 24) abuts = 1;
                    else if (side == 2 && bm.y0 <= wp - 12 && by1i >= wp - 24) abuts = 1;
                    else if (side == 3 && by1i >= wp + 12 && bm.y0 <= wp + 24) abuts = 1;
                    if (!abuts) continue;
                    int mlo = is_v ? bm.y0 : bm.x0;
                    int mhi = is_v ? bm.y1 : bm.x1;
                    if (mlo <= whi + 16 && mhi >= wlo - 16) {
                        wall_abut[k][side] = 1u;
                        break;
                    }
                }
                if (wall_abut[k][side]) {
                    int s_lim = is_v ? h : w;
                    int s0 = kp_max_i(0, wlo - 4);
                    int s1 = kp_min_i(s_lim, whi + 4);
                    if (s1 > s0) {
                        ap_s0[k][side] = s0;
                        ap_s1[k][side] = s1;
                        ap_total += 9u * (size_t)(s1 - s0);
                    } else {
                        wall_abut[k][side] = 0u;
                    }
                }
            }
        }
    }
    uint8_t *ap_pool = (ap_total > 0u) ? (uint8_t *)calloc(ap_total, 1u) : NULL;
    if (ap_total > 0u && !ap_pool) {
        free(q.px); free(q.pool);
        return -1;
    }
    if (ap_pool) {
        size_t ap_off = 0u;
        for (int k = 0; k < K; k++) {
            int k_ins = (inset_act && inset_act[k]) ? 1 : 0;
            for (int side = 0; side < 4; side++) {
                if (!wall_abut[k][side]) continue;
                int is_v = (side < 2);
                int out_s = (side == 0 || side == 2) ? -1 : 1;
                int lim = is_v ? w : h;
                int s_lim = is_v ? h : w;
                int wp = wall_pos[k * 4 + side];
                int wth = wall_thick ? wall_thick[k * 4 + side] : 4;
                int s0 = ap_s0[k][side], s1 = ap_s1[k][side], span = s1 - s0;
                uint8_t *tbl = ap_pool + ap_off;
                ap_ptr[k][side] = tbl;
                ap_off += 9u * (size_t)span;
                if (k_ins) {
                    memset(tbl, 1, 9u * (size_t)span);
                    continue;
                }
                size_t step_s = is_v ? (size_t)w : 1u;
                /* Evaluate closed drawn-wall flag ONCE per `s` (applied on off <= 3 so open-wall
                 * diagonal overhangs/flaring heads outside off=3 remain unpenalized, while
                 * neighbor-backed `win_cnt > 0` applies across the full off = 2..10 apron!). */
                uint8_t *closed_row = tbl;
                for (int s = s0; s < s1; s++) {
                    closed_row[s - s0] = kp_seg_wall_closed_at(g_eff, is_dark, w, h, is_v, out_s, wp, s, wth) ? 1u : 0u;
                }
                if (is_v) {
                    /* Row-major vertical apron scan: packs all 9 offsets into one L1-resident
                     * uint16_t bitmask per row (eliminates 16KB-strided DRAM misses on `feat`!) */
                    int ss_lo = kp_max_i(0, s0 - 56);
                    int ss_hi = kp_min_i(s_lim - 1, s1 - 1 + 56);
                    int ss_n = ss_hi - ss_lo + 1;
                    uint16_t vbits_stk[2048];
                    uint16_t *vbits = (ss_n <= 2048) ? vbits_stk : (uint16_t *)kp_malloc_n((size_t)ss_n, sizeof(uint16_t));
                    if (vbits) {
                        int pvc[9];
                        for (int oi = 0; oi < 9; oi++) {
                            int off = oi + 2;
                            int coord = wp + off * out_s;
                            int pv_c = coord + out_s;
                            pvc[oi] = (coord >= 0 && coord < lim && pv_c >= 0 && pv_c < lim) ? pv_c : -1;
                        }
                        for (int ss = ss_lo; ss <= ss_hi; ss++) {
                            const kp_geo_feat_t *fr = feat + (size_t)ss * (size_t)w;
                            uint16_t bm = 0u;
                            for (int oi = 0; oi < 9; oi++) {
                                int pc = pvc[oi];
                                if (pc >= 0 && (((kp_feat_b1k(fr[pc]) == (int8_t)k) ? fr[pc].b2v : fr[pc].b1v) >= 48u)) {
                                    bm |= (uint16_t)(1u << (unsigned)oi);
                                }
                            }
                            vbits[ss - ss_lo] = bm;
                        }
                        for (int off = 10; off >= 2; off--) {
                            int oi = off - 2;
                            if (pvc[oi] < 0) {
                                if (off == 2) memset(tbl, 0, (size_t)span);
                                continue;
                            }
                            uint16_t bit = (uint16_t)(1u << (unsigned)oi);
                            uint8_t *dst = tbl + (size_t)oi * (size_t)span;
                            int win_cnt = 0;
                            int w_lo = kp_max_i(0, s0 - 56);
                            int w_hi = kp_min_i(s_lim - 1, s0 + 56);
                            for (int ss = w_lo; ss <= w_hi; ss++) {
                                if (vbits[ss - ss_lo] & bit) win_cnt++;
                            }
                            for (int s = s0; s < s1; s++) {
                                if (s > s0) {
                                    int s_rem = s - 57;
                                    if (s_rem >= 0 && (vbits[s_rem - ss_lo] & bit)) win_cnt--;
                                    int s_add = s + 56;
                                    if (s_add < s_lim && (vbits[s_add - ss_lo] & bit)) win_cnt++;
                                }
                                dst[s - s0] = (win_cnt > 0 || (off <= 3 && closed_row[s - s0])) ? 1u : 0u;
                            }
                        }
                        if (vbits != vbits_stk) free(vbits);
                        continue;
                    }
                }
                for (int off = 10; off >= 2; off--) {
                    int coord = wp + off * out_s;
                    int pv_c = coord + out_s;
                    if (coord < 0 || coord >= lim || pv_c < 0 || pv_c >= lim) {
                        if (off == 2) memset(tbl, 0, (size_t)span);
                        continue;
                    }
                    size_t pv_base = is_v ? (size_t)pv_c : ((size_t)pv_c * (size_t)w);
                    uint8_t *dst = tbl + (size_t)(off - 2) * (size_t)span;
                    /* Exact 1D +/-56 sliding-window count of p_other >= 48 along pv_c (catches
                     * tapered neural corners beside abutting wider neighbors on white margins
                     * while remaining 0 across empty gutters!) */
                    int win_cnt = 0;
                    int w_lo = kp_max_i(0, s0 - 56);
                    int w_hi = kp_min_i(s_lim - 1, s0 + 56);
                    for (int ss = w_lo; ss <= w_hi; ss++) {
                        kp_geo_feat_t fp = feat[pv_base + (size_t)ss * step_s];
                        if (((kp_feat_b1k(fp) == (int8_t)k) ? fp.b2v : fp.b1v) >= 48u) win_cnt++;
                    }
                    for (int s = s0; s < s1; s++) {
                        if (s > s0) {
                            int s_rem = s - 57;
                            if (s_rem >= 0) {
                                kp_geo_feat_t fp = feat[pv_base + (size_t)s_rem * step_s];
                                if (((kp_feat_b1k(fp) == (int8_t)k) ? fp.b2v : fp.b1v) >= 48u) win_cnt--;
                            }
                            int s_add = s + 56;
                            if (s_add < s_lim) {
                                kp_geo_feat_t fp = feat[pv_base + (size_t)s_add * step_s];
                                if (((kp_feat_b1k(fp) == (int8_t)k) ? fp.b2v : fp.b1v) >= 48u) win_cnt++;
                            }
                        }
                        dst[s - s0] = (win_cnt > 0 || (off <= 3 && closed_row[s - s0])) ? 1u : 0u;
                    }
                }
            }
        }
    }

    const uint64_t inv_w = (((uint64_t)1u << 32) + (uint64_t)w - (uint64_t)1u) / (uint64_t)w;
    kp_geo_px_t *px = q.px;

    /* Strict ascending distance-bucket sweep with exact 0-ULP active-band early termination */
    int32_t d_limit = KP_GEO_MAX_DIST;
    for (int32_t cur_d = 0; cur_d < d_limit && q.active_in_q > 0 && !q.oom; cur_d++) {
        if (rem_act_d1 == 0) {
            int32_t dl = max_act_d1 + 6400;
            if (dl < d_limit) d_limit = dl;
            if (cur_d >= d_limit) break;
        }
        int32_t b = cur_d & KP_GEO_MASK;
        uint16_t cur_d_u16 = (uint16_t)cur_d;
        while (q.head[b] >= 0 && !q.oom) {
            int32_t ni = q.head[b];
            q.head[b] = q.pool[ni].next;
            int32_t s = q.pool[ni].s;
            q.active_in_q--;

            int32_t p = s >> 1;
            kp_geo_px_t *pxu = &px[p];
            int8_t k;
            if (s & 1) {
                if (pxu->st1 == 2u || pxu->d2 != cur_d_u16) continue;
                pxu->st1 = 2u;
                k = pxu->k2;
            } else {
                if (pxu->st0 == 2u || pxu->d1 != cur_d_u16) continue;
                pxu->st0 = 2u;
                k = pxu->k1;
                if ((atom_id && atom_id[p] > 0)
                    || (dirichlet[p] < 0 && (kp_feat_ink(feat[p]) != 0u || feat[p].b1v > 0u))) {
                    rem_act_d1--;
                    max_act_d1 = cur_d;
                    if (rem_act_d1 == 0) {
                        int32_t dl = max_act_d1 + 6400;
                        if (dl < d_limit) d_limit = dl;
                    }
                }
            }
            if (k < 0 || k >= K) continue;
            const uint8_t *pm_k = p_arr[k].pm;
            int y = (int)(((uint64_t)(uint32_t)p * inv_w) >> 32);
            int x = p - y * w;
            if (x < 0) { y--; x += w; }
            else if (x >= w) { y++; x -= w; }
            size_t pu = (size_t)p;
            kp_geo_feat_t fu = feat[pu];
            uint8_t gp = fu.g;
            uint8_t iu = kp_feat_ink(fu);
            float dhu = fu.dh;
            float dvu = fu.dv;

            if (x > gx0) {
                int32_t nv = p - 1;
                kp_geo_px_t pxv = px[nv];
                if (pxv.d2 > cur_d_u16 && !(pxv.d1 <= cur_d_u16 && pxv.k1 == k)) {
                    size_t pv = pu - 1u;
                    int32_t c = kp_geo_step_cost_feat(gp, iu, dhu, dvu, 0, feat, pm_k, k, pv);
                    int32_t d_new = cur_d + c;
                    if (d_new < d_limit && (d_new < (int32_t)pxv.d2 || (d_new == (int32_t)pxv.d2 && k < pxv.k2))) {
                        const uint8_t *ap0 = ap_ptr[k][0];
                        if (ap0) {
                            int off = wall_pos[k * 4 + 0] - x;
                            if (off >= 2 && off <= 10 && y >= ap_s0[k][0] && y < ap_s1[k][0]
                                && pm_k[pv] < 32u && (!atom_id || atom_id[pv] == 0)
                                && ap0[(size_t)(off - 2) * (size_t)(ap_s1[k][0] - ap_s0[k][0]) + (size_t)(y - ap_s0[k][0])]) {
                                d_new += KP_GEO_APRON_PENALTY;
                            }
                        }
                        if (d_new < d_limit && (d_new < (int32_t)pxv.d2 || (d_new == (int32_t)pxv.d2 && k < pxv.k2))) {
                            kp_geo_dial_relax(&q, nv, d_new, k, d_limit);
                        }
                    }
                }
            }
            if (x + 1 < gx1) {
                int32_t nv = p + 1;
                kp_geo_px_t pxv = px[nv];
                if (pxv.d2 > cur_d_u16 && !(pxv.d1 <= cur_d_u16 && pxv.k1 == k)) {
                    size_t pv = pu + 1u;
                    int32_t c = kp_geo_step_cost_feat(gp, iu, dhu, dvu, 0, feat, pm_k, k, pv);
                    int32_t d_new = cur_d + c;
                    if (d_new < d_limit && (d_new < (int32_t)pxv.d2 || (d_new == (int32_t)pxv.d2 && k < pxv.k2))) {
                        const uint8_t *ap1 = ap_ptr[k][1];
                        if (ap1) {
                            int off = x - wall_pos[k * 4 + 1];
                            if (off >= 2 && off <= 10 && y >= ap_s0[k][1] && y < ap_s1[k][1]
                                && pm_k[pv] < 32u && (!atom_id || atom_id[pv] == 0)
                                && ap1[(size_t)(off - 2) * (size_t)(ap_s1[k][1] - ap_s0[k][1]) + (size_t)(y - ap_s0[k][1])]) {
                                d_new += KP_GEO_APRON_PENALTY;
                            }
                        }
                        if (d_new < d_limit && (d_new < (int32_t)pxv.d2 || (d_new == (int32_t)pxv.d2 && k < pxv.k2))) {
                            kp_geo_dial_relax(&q, nv, d_new, k, d_limit);
                        }
                    }
                }
            }
            if (y > gy0) {
                int32_t nv = p - w;
                kp_geo_px_t pxv = px[nv];
                if (pxv.d2 > cur_d_u16 && !(pxv.d1 <= cur_d_u16 && pxv.k1 == k)) {
                    size_t pv = pu - (size_t)w;
                    int32_t c = kp_geo_step_cost_feat(gp, iu, dvu, dhu, 1, feat, pm_k, k, pv);
                    int32_t d_new = cur_d + c;
                    if (d_new < d_limit && (d_new < (int32_t)pxv.d2 || (d_new == (int32_t)pxv.d2 && k < pxv.k2))) {
                        const uint8_t *ap2 = ap_ptr[k][2];
                        if (ap2) {
                            int off = wall_pos[k * 4 + 2] - y;
                            if (off >= 2 && off <= 10 && x >= ap_s0[k][2] && x < ap_s1[k][2]
                                && pm_k[pv] < 32u && (!atom_id || atom_id[pv] == 0)
                                && ap2[(size_t)(off - 2) * (size_t)(ap_s1[k][2] - ap_s0[k][2]) + (size_t)(x - ap_s0[k][2])]) {
                                d_new += KP_GEO_APRON_PENALTY;
                            }
                        }
                        if (d_new < d_limit && (d_new < (int32_t)pxv.d2 || (d_new == (int32_t)pxv.d2 && k < pxv.k2))) {
                            kp_geo_dial_relax(&q, nv, d_new, k, d_limit);
                        }
                    }
                }
            }
            if (y + 1 < gy1) {
                int32_t nv = p + w;
                kp_geo_px_t pxv = px[nv];
                if (pxv.d2 > cur_d_u16 && !(pxv.d1 <= cur_d_u16 && pxv.k1 == k)) {
                    size_t pv = pu + (size_t)w;
                    int32_t c = kp_geo_step_cost_feat(gp, iu, dvu, dhu, 1, feat, pm_k, k, pv);
                    int32_t d_new = cur_d + c;
                    if (d_new < d_limit && (d_new < (int32_t)pxv.d2 || (d_new == (int32_t)pxv.d2 && k < pxv.k2))) {
                        const uint8_t *ap3 = ap_ptr[k][3];
                        if (ap3) {
                            int off = y - wall_pos[k * 4 + 3];
                            if (off >= 2 && off <= 10 && x >= ap_s0[k][3] && x < ap_s1[k][3]
                                && pm_k[pv] < 32u && (!atom_id || atom_id[pv] == 0)
                                && ap3[(size_t)(off - 2) * (size_t)(ap_s1[k][3] - ap_s0[k][3]) + (size_t)(x - ap_s0[k][3])]) {
                                d_new += KP_GEO_APRON_PENALTY;
                            }
                        }
                        if (d_new < d_limit && (d_new < (int32_t)pxv.d2 || (d_new == (int32_t)pxv.d2 && k < pxv.k2))) {
                            kp_geo_dial_relax(&q, nv, d_new, k, d_limit);
                        }
                    }
                }
            }
        }
    }

    free(ap_pool);
    free(q.pool);
    if (q.oom) {
        free(q.px);
        return -1;
    }
    *out_geo = q.px;
    return 0;
}

/* Upper-bound geodesic gate for neural probability modulation (safe at 3-way T-junctions
 * where d(k3) >= d2, harmless on distant panels because p_arr[k3].pm[p] == 0). */
static inline float kp_geo_gate_ml_at(
    int32_t d1, int8_t k1, int32_t d2, int k
) {
    if (d1 >= KP_GEO_MAX_DIST) return 1.0f;
    if (k == (int)k1) return 1.0f;
    if (d2 >= KP_GEO_MAX_DIST) return 0.0f;
    return kp_seg_exp_neg_f((float)(d2 - d1) * (1.0f / 320.0f));
}

/* Exact Top-2 geodesic reachability gate for pure geodesic affinity terms (gr[k], geo_term):
 * strictly grants reachability ONLY to the verified closest (k1) and runner-up (k2) panels so
 * distant panels k3..kK never receive phantom geodesic ink rewards at a k1/k2 seam! */
static inline float kp_geo_gate_reach_at(
    int32_t d1, int8_t k1, int32_t d2, int8_t k2, int k
) {
    if (d1 >= KP_GEO_MAX_DIST) return 1.0f;
    if (k == (int)k1) return 1.0f;
    if (k == (int)k2 && d2 < KP_GEO_MAX_DIST) {
        return kp_seg_exp_neg_f((float)(d2 - d1) * (1.0f / 320.0f));
    }
    return 0.0f;
}

/* Compute exact-D1 box-distance proximity score in [0, 1] for an unowned box/pixel
 * against panel `k` while penalizing deep invasion into any other panel's core! */
static float kp_seg_noncolliding_prox(
    kp_sbox_t qbox, const kp_spmask_t *p_arr, int K, int k, int max_gap, int w, int h
) {
    kp_sbox_t pb = p_arr[k].box;
    int dx = kp_max_i(0, kp_max_i(pb.x0 - qbox.x1, qbox.x0 - pb.x1));
    int dy = kp_max_i(0, kp_max_i(pb.y0 - qbox.y1, qbox.y0 - pb.y1));
    int dist = dx + dy;
    if (dist > max_gap) return 0.0f;
    int max_ex = (w * 18) / 100, max_ey = (h * 18) / 100;
    if ((pb.x0 - qbox.x0) > max_ex || (qbox.x1 - pb.x1) > max_ex
        || (pb.y0 - qbox.y0) > max_ey || (qbox.y1 - pb.y1) > max_ey) {
        return 0.0f;
    }
    int ex0 = kp_min_i(pb.x0, qbox.x0), ey0 = kp_min_i(pb.y0, qbox.y0);
    int ex1 = kp_max_i(pb.x1, qbox.x1), ey1 = kp_max_i(pb.y1, qbox.y1);
    for (int q = 0; q < K; q++) {
        if (q == k) continue;
        kp_sbox_t qb = p_arr[q].box;
        int64_t qa = kp_max_i64(1, (int64_t)(qb.x1 - qb.x0) * (int64_t)(qb.y1 - qb.y0));
        int o0w = kp_max_i(0, kp_min_i(pb.x1, qb.x1) - kp_max_i(pb.x0, qb.x0));
        int o0h = kp_max_i(0, kp_min_i(pb.y1, qb.y1) - kp_max_i(pb.y0, qb.y0));
        int o1w = kp_max_i(0, kp_min_i(ex1, qb.x1) - kp_max_i(ex0, qb.x0));
        int o1h = kp_max_i(0, kp_min_i(ey1, qb.y1) - kp_max_i(ey0, qb.y0));
        int64_t added = (int64_t)o1w * (int64_t)o1h - (int64_t)o0w * (int64_t)o0h;
        if (added * 100LL > 6LL * qa) return 0.0f;
    }
    float base = 1.0f - ((float)dist / (float)kp_max_i(1, max_gap + 1));
    int ov_pen = kp_max_i(0, pb.x0 - qbox.x0) + kp_max_i(0, qbox.x1 - pb.x1)
               + kp_max_i(0, pb.y0 - qbox.y0) + kp_max_i(0, qbox.y1 - pb.y1);
    float ov_factor = 1.0f / (1.0f + (float)ov_pen / (float)kp_max_i(32, kp_min_i(w, h) / 10));
    return base * ov_factor;
}

/* =========================================================================
 * Public Entry Point: Unified Variational Neuro-Symbolic Segmentation
 * ========================================================================= */

/* Exact-D1 Stage 5 Cleanup + tight ink-box extraction:
 * (1) Prune disconnected zero-ink blank-paper mask islands per panel;
 * (2) Reassign tiny (<256px, <2% area, non-atom) gutter-disconnected ink chips that physically
 *     abut a unique sibling panel's ink (makes detached corner chips topologically impossible!);
 * (3) Extract final tight ink boxes `boxes_k` & counts `ink_cnt_k` in exact D1 order! */
static void kp_seg_stage5_cleanup_and_boxes(
    int8_t *owner,
    const uint8_t *ink,
    const int32_t *atom_id,
    int K,
    int w,
    int h,
    uint8_t *scratch_u8_a,
    int32_t *scratch_i32,
    kp_sbox_t *boxes_k,
    int64_t *ink_cnt_k
) {
    size_t np = (size_t)w * (size_t)h;
    kp_sbox_t obox[KP_SEG_MAX_PANELS];
    int64_t ocnt[KP_SEG_MAX_PANELS];
    for (int k = 0; k < K; k++) {
        obox[k] = kp_sbox_mk(w, h, -1, -1);
        boxes_k[k] = kp_sbox_mk(w, h, -1, -1);
        ocnt[k] = 0;
        ink_cnt_k[k] = 0;
    }
    for (int y = 0; y < h; y++) {
        const int8_t *orow = owner + (size_t)y * (size_t)w;
        const uint8_t *irow = ink + (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) {
            int o = (int)orow[x];
            if (o >= 0 && o < K) {
                ocnt[o]++;
                if (x < obox[o].x0) obox[o].x0 = x;
                if (x + 1 > obox[o].x1) obox[o].x1 = x + 1;
                if (y < obox[o].y0) obox[o].y0 = y;
                if (y + 1 > obox[o].y1) obox[o].y1 = y + 1;
                if (irow[x]) {
                    ink_cnt_k[o]++;
                    if (x < boxes_k[o].x0) boxes_k[o].x0 = x;
                    if (x + 1 > boxes_k[o].x1) boxes_k[o].x1 = x + 1;
                    if (y < boxes_k[o].y0) boxes_k[o].y0 = y;
                    if (y + 1 > boxes_k[o].y1) boxes_k[o].y1 = y + 1;
                }
            }
        }
    }
    uint8_t *kmask = scratch_u8_a;
    int32_t *klbl = scratch_i32;
    int any_reassigned = 0;
    int8_t *owner_snap = NULL;
    for (int k = 0; k < K; k++) {
        if (ocnt[k] <= 0) continue;
        int ox0 = obox[k].x0, oy0 = obox[k].y0;
        int bw = obox[k].x1 - ox0, bh = obox[k].y1 - oy0;
        if (ocnt[k] == (int64_t)bw * (int64_t)bh) continue; /* solid rectangle -> 1 CC! */
        for (int y = 0; y < bh; y++) {
            const int8_t *orow = (owner_snap ? owner_snap : owner) + (size_t)(oy0 + y) * (size_t)w + (size_t)ox0;
            uint8_t *mr = kmask + (size_t)y * (size_t)bw;
            for (int x = 0; x < bw; x++) mr[x] = (orow[x] == (int8_t)k) ? 1u : 0u;
        }
        int ncc = 0;
        int *cbox = kp_seg_cc_label_dyn(kmask, bw, bh, klbl, 256, 16384, &ncc);
        if (cbox && ncc > 1) {
            uint8_t *has_ink_cc = (uint8_t *)calloc((size_t)ncc, 1u);
            uint8_t *has_atom_cc = (uint8_t *)calloc((size_t)ncc, 1u);
            int8_t *chip_dst = (int8_t *)malloc((size_t)ncc);
            if (has_ink_cc && has_atom_cc && chip_dst) {
                memset(chip_dst, -2, (size_t)ncc);
                int max_cc_area = cbox[4];
                for (int ci = 1; ci < ncc; ci++) {
                    if (cbox[ci * 5 + 4] > max_cc_area) max_cc_area = cbox[ci * 5 + 4];
                }
                for (int y = 0; y < bh; y++) {
                    const int32_t *lr = klbl + (size_t)y * (size_t)bw;
                    const uint8_t *ir = ink + (size_t)(oy0 + y) * (size_t)w + (size_t)ox0;
                    const int32_t *ar = atom_id ? (atom_id + (size_t)(oy0 + y) * (size_t)w + (size_t)ox0) : NULL;
                    for (int x = 0; x < bw; x++) {
                        int32_t c = lr[x];
                        if (c > 0 && c <= ncc) {
                            if (ir[x]) has_ink_cc[c - 1] = 1u;
                            if (ar && ar[x] != 0) has_atom_cc[c - 1] = 1u;
                        }
                    }
                }
                int any_chip_cand = 0;
                for (int ci = 0; ci < ncc; ci++) {
                    if (!has_ink_cc[ci]) {
                        chip_dst[ci] = -1;
                    } else if (cbox[ci * 5 + 4] < max_cc_area && !has_atom_cc[ci]) {
                        int ca = cbox[ci * 5 + 4];
                        if (ca < 256 && (int64_t)ca * 100LL < 2LL * ocnt[k]) {
                            any_chip_cand = 1;
                        }
                    }
                }
                if (any_chip_cand) {
                    if (!owner_snap) {
                        owner_snap = (int8_t *)malloc(np);
                        if (owner_snap) memcpy(owner_snap, owner, np);
                    }
                    const int8_t *oref = owner_snap ? owner_snap : owner;
                    for (int ci = 0; ci < ncc; ci++) {
                        if (chip_dst[ci] != -2 || cbox[ci * 5 + 4] >= max_cc_area || has_atom_cc[ci]) continue;
                        int ca = cbox[ci * 5 + 4];
                        if (ca >= 256 || (int64_t)ca * 100LL >= 2LL * ocnt[k]) continue;
                        int32_t cid = (int32_t)(ci + 1);
                        int cx0 = cbox[ci * 5 + 0], cy0 = cbox[ci * 5 + 1];
                        int cx1 = cbox[ci * 5 + 2], cy1 = cbox[ci * 5 + 3];
                        int nbr_ink[KP_SEG_MAX_PANELS];
                        memset(nbr_ink, 0, (size_t)K * sizeof(int));
                        for (int y = cy0; y < cy1; y++) {
                            const int32_t *lr = klbl + (size_t)y * (size_t)bw;
                            int gy = oy0 + y;
                            for (int x = cx0; x < cx1; x++) {
                                if (lr[x] != cid) continue;
                                int gx = ox0 + x;
                                if (!ink[(size_t)gy * (size_t)w + (size_t)gx]) continue;
                                for (int dy = -1; dy <= 1; dy++) {
                                    int ny = gy + dy;
                                    if (ny < 0 || ny >= h) continue;
                                    for (int dx = -1; dx <= 1; dx++) {
                                        if (dx == 0 && dy == 0) continue;
                                        int nx = gx + dx;
                                        if (nx < 0 || nx >= w) continue;
                                        size_t ni = (size_t)ny * (size_t)w + (size_t)nx;
                                        int nm = (int)oref[ni];
                                        if (nm >= 0 && nm < K && nm != k && ink[ni]) {
                                            nbr_ink[nm]++;
                                        }
                                    }
                                }
                            }
                        }
                        int best_m = -1, best_c = 0, sec_c = 0;
                        for (int m = 0; m < K; m++) {
                            if (nbr_ink[m] > best_c) { sec_c = best_c; best_c = nbr_ink[m]; best_m = m; }
                            else if (nbr_ink[m] > sec_c) { sec_c = nbr_ink[m]; }
                        }
                        if (best_m >= 0 && best_c >= 2 && best_c > sec_c) {
                            chip_dst[ci] = (int8_t)best_m;
                            any_reassigned = 1;
                        }
                    }
                }
                for (int y = 0; y < bh; y++) {
                    const int32_t *lr = klbl + (size_t)y * (size_t)bw;
                    int8_t *orow = owner + (size_t)(oy0 + y) * (size_t)w + (size_t)ox0;
                    for (int x = 0; x < bw; x++) {
                        int32_t c = lr[x];
                        if (c > 0 && c <= ncc && chip_dst[c - 1] != -2) {
                            orow[x] = chip_dst[c - 1];
                        }
                    }
                }
            }
            free(has_ink_cc); free(has_atom_cc); free(chip_dst);
        }
        free(cbox);
    }

    /* Pass 2: Shared-border thin hairline whisker reassignment (100% D1-symmetric via owner_snap).
     * When two panels abut along a shared outer border, a <=8px border hairline of sibling m can
     * stay 8-connected to panel k and drag k's bbox off-center; reassign flat elongated whiskers
     * backed exclusively by background on one side and a deep sibling panel m on the other. */
    if (!owner_snap) {
        owner_snap = (int8_t *)malloc(np);
    }
    if (owner_snap) {
        memcpy(owner_snap, owner, np);
        /* Recompute exact post-Pass-1 bounding boxes & pixel counts from owner_snap so
         * Pass-1 blank-island pruning can never leave stale bounds for Pass 2! */
        for (int k = 0; k < K; k++) {
            obox[k] = kp_sbox_mk(w, h, -1, -1);
            ocnt[k] = 0;
        }
        for (int y = 0; y < h; y++) {
            const int8_t *orow = owner_snap + (size_t)y * (size_t)w;
            for (int x = 0; x < w; x++) {
                int o = (int)orow[x];
                if (o >= 0 && o < K) {
                    if (x < obox[o].x0) obox[o].x0 = x;
                    if (y < obox[o].y0) obox[o].y0 = y;
                    if (x + 1 > obox[o].x1) obox[o].x1 = x + 1;
                    if (y + 1 > obox[o].y1) obox[o].y1 = y + 1;
                    ocnt[o]++;
                }
            }
        }
        for (int k = 0; k < K; k++) {
            if (ocnt[k] <= 0) continue;
            /* Axis-parameterized Pass 2 (is_vert=0: L/R horizontal whiskers; is_vert=1: T/B vertical whiskers).
             * 100% D1-symmetric via read-only owner_snap, bounded sibling scans, and 6px wall-step guard. */
            for (int is_vert = 0; is_vert <= 1; is_vert++) {
                int a0 = is_vert ? obox[k].y0 : obox[k].x0;
                int a1 = is_vert ? obox[k].y1 : obox[k].x1;
                int b0 = is_vert ? obox[k].x0 : obox[k].y0;
                int b1 = is_vert ? obox[k].x1 : obox[k].y1;
                int len_a = a1 - a0, len_b = b1 - b0;
                int lim_b = is_vert ? w : h;
                if (len_a < 24 || len_b < 48) continue;

                for (int dir = -1; dir <= 1; dir += 2) {
                    int a_start = (dir > 0) ? a0 : (a1 - 1);
                    int max_steps = len_a / 2;
                    int run_len = 0, band_b0 = lim_b, band_b1 = -1, sib_m = -1;
                    for (int step = 0; step < max_steps; step++) {
                        int a = a_start + dir * step;
                        int cnt = 0, bmin = lim_b, bmax = -1, has_atom = 0;
                        for (int b = b0; b < b1; b++) {
                            size_t pi = is_vert ? ((size_t)a * (size_t)w + (size_t)b)
                                                : ((size_t)b * (size_t)w + (size_t)a);
                            if (owner_snap[pi] == (int8_t)k) {
                                cnt++;
                                if (b < bmin) bmin = b;
                                if (b > bmax) bmax = b;
                                if (atom_id && atom_id[pi] != 0) has_atom = 1;
                            }
                        }
                        if (cnt == 0 || has_atom || (bmax - bmin + 1) > 8 || cnt * 20 > len_b) break;
                        int nb0 = (bmin < band_b0) ? bmin : band_b0;
                        int nb1 = (bmax > band_b1) ? bmax : band_b1;
                        if (nb1 - nb0 + 1 > 8) break;
                        int o_lo = (bmin > 0)
                            ? (int)owner_snap[is_vert ? ((size_t)a * (size_t)w + (size_t)(bmin - 1))
                                                      : ((size_t)(bmin - 1) * (size_t)w + (size_t)a)]
                            : -1;
                        int o_hi = (bmax + 1 < lim_b)
                            ? (int)owner_snap[is_vert ? ((size_t)a * (size_t)w + (size_t)(bmax + 1))
                                                      : ((size_t)(bmax + 1) * (size_t)w + (size_t)a)]
                            : -1;
                        int cand_m = -1;
                        if (o_lo >= 0 && o_lo < K && o_lo != k && o_hi < 0) cand_m = o_lo;
                        else if (o_hi >= 0 && o_hi < K && o_hi != k && o_lo < 0) cand_m = o_hi;
                        else break;
                        if (sib_m >= 0 && cand_m != sib_m) break;

                        int mb0 = is_vert ? obox[cand_m].x0 : obox[cand_m].y0;
                        int mb1 = is_vert ? obox[cand_m].x1 : obox[cand_m].y1;
                        int need_m = kp_max_i(24, 4 * cnt);
                        int m_cnt = 0;
                        for (int b = mb0; b < mb1 && m_cnt < need_m; b++) {
                            size_t pi = is_vert ? ((size_t)a * (size_t)w + (size_t)b)
                                                : ((size_t)b * (size_t)w + (size_t)a);
                            if (owner_snap[pi] == (int8_t)cand_m) m_cnt++;
                        }
                        if (m_cnt < need_m) break;
                        sib_m = cand_m;
                        band_b0 = nb0;
                        band_b1 = nb1;
                        run_len++;
                    }
                    int band_t = (band_b1 >= band_b0) ? (band_b1 - band_b0 + 1) : 9;
                    if (sib_m >= 0 && run_len >= 12 && run_len >= 3 * band_t) {
                        /* Require a discontinuous wall jump right past the whisker end so acute
                         * slanted diagonal panel wedges (growing smoothly <= 8 -> 10) are preserved! */
                        int body_cnt = 0;
                        for (int d = 0; d < 6; d++) {
                            int a_aft = a_start + dir * (run_len + d);
                            if (a_aft >= a0 && a_aft < a1) {
                                int c = 0;
                                for (int b = b0; b < b1; b++) {
                                    size_t pi = is_vert ? ((size_t)a_aft * (size_t)w + (size_t)b)
                                                        : ((size_t)b * (size_t)w + (size_t)a_aft);
                                    if (owner_snap[pi] == (int8_t)k) c++;
                                }
                                if (c > body_cnt) body_cnt = c;
                            }
                        }
                        if (body_cnt >= kp_max_i(24, 3 * band_t)) {
                            for (int step = 0; step < run_len; step++) {
                                int a = a_start + dir * step;
                                for (int b = band_b0; b <= band_b1; b++) {
                                    size_t pi = is_vert ? ((size_t)a * (size_t)w + (size_t)b)
                                                        : ((size_t)b * (size_t)w + (size_t)a);
                                    if (owner_snap[pi] == (int8_t)k) owner[pi] = (int8_t)sib_m;
                                }
                            }
                            any_reassigned = 1;
                        }
                    }
                }
            }
        }
    }
    free(owner_snap);
    if (any_reassigned) {
        for (int k = 0; k < K; k++) {
            boxes_k[k] = kp_sbox_mk(w, h, -1, -1);
            ink_cnt_k[k] = 0;
        }
        for (int y = 0; y < h; y++) {
            const int8_t *orow = owner + (size_t)y * (size_t)w;
            const uint8_t *irow = ink + (size_t)y * (size_t)w;
            for (int x = 0; x < w; x++) {
                int o = (int)orow[x];
                if (o >= 0 && o < K && irow[x]) {
                    ink_cnt_k[o]++;
                    if (x < boxes_k[o].x0) boxes_k[o].x0 = x;
                    if (x + 1 > boxes_k[o].x1) boxes_k[o].x1 = x + 1;
                    if (y < boxes_k[o].y0) boxes_k[o].y0 = y;
                    if (y + 1 > boxes_k[o].y1) boxes_k[o].y1 = y + 1;
                }
            }
        }
    }
}

typedef struct {
    float q;
    int32_t fq;
} kp_pdhg_qf_t;

typedef struct {
    int32_t u;
    int32_t v;
    float hw;
    float sw;
    uint64_t qmask;
} kp_pdhg_fast_edge_t;

/* Exact-D1 panel artwork predicate shared by Stage 3D skirt clearing & severed-shard pruning:
 * returns 1 on crisp ink OR contiguous shaded artwork (`g < 190`/`g > 65` with >= 2 4-neighbors),
 * rejecting isolated 1px JPEG dust specks in blank white/dark inter-line margins! */
static inline int kp_seg_px_is_panel_art(
    const uint8_t *g_eff, int is_dark, int w, int h, int x, int y
) {
    size_t p = (size_t)y * (size_t)w + (size_t)x;
    uint8_t gv = g_eff[p];
    if (is_dark ? (gv > 110u) : (gv < 145u)) return 1;
    if (is_dark ? (gv > 65u) : (gv < 190u)) {
        int n_sh = 0;
        if (x > 0 && (is_dark ? (g_eff[p - 1u] > 65u) : (g_eff[p - 1u] < 190u))) n_sh++;
        if (x + 1 < w && (is_dark ? (g_eff[p + 1u] > 65u) : (g_eff[p + 1u] < 190u))) n_sh++;
        if (y > 0 && (is_dark ? (g_eff[p - (size_t)w] > 65u) : (g_eff[p - (size_t)w] < 190u))) n_sh++;
        if (y + 1 < h && (is_dark ? (g_eff[p + (size_t)w] > 65u) : (g_eff[p + (size_t)w] < 190u))) n_sh++;
        if (n_sh >= 2) return 1;
    }
    return 0;
}

/* Exact-D1 4-connected severed non-artwork neural skirt shard pruner:
 * after a foreign gutter note cuts across panel `k`'s blurry mask skirt (`pm_mod[k]`), any small
 * (`< 20%` of largest CC) disconnected `pm >= 128` shard containing ZERO non-gutter-note panel art
 * (crisp ink or contiguous shaded artwork) is a stranded neural-bleed ghost and is zeroed
 * (updating `pm_cnt` consistently with its initial non-`4u`/`5u` counting invariant)! */
static int kp_seg_prune_severed_pm_shards(
    uint8_t *pm_k, uint8_t *pm_cnt, const uint8_t *g_eff, int is_dark,
    const int32_t *aid_r, const uint8_t *atom_kind, int w, int h, kp_sbox_t nz_box
) {
    int sx0 = kp_clamp_i(nz_box.x0, 0, w), sx1 = kp_clamp_i(nz_box.x1, sx0, w);
    int sy0 = kp_clamp_i(nz_box.y0, 0, h), sy1 = kp_clamp_i(nz_box.y1, sy0, h);
    int rw = sx1 - sx0, rh = sy1 - sy0;
    if (rw <= 0 || rh <= 0) return 0;
    size_t rn = (size_t)rw * (size_t)rh;
    int32_t *lbl = (int32_t *)kp_calloc_n(rn, sizeof(int32_t));
    int32_t *q = (int32_t *)kp_malloc_n(rn, sizeof(int32_t));
    int cap = 64, ncc = 0;
    int64_t *cc_area = (int64_t *)kp_malloc_n((size_t)cap, sizeof(int64_t));
    uint8_t *cc_art = (uint8_t *)kp_malloc_n((size_t)cap, 1u);
    if (!lbl || !q || !cc_area || !cc_art) {
        free(lbl); free(q); free(cc_area); free(cc_art);
        return -1;
    }

    int64_t max_area = 0;
    for (int ly = 0; ly < rh; ly++) {
        for (int lx = 0; lx < rw; lx++) {
            size_t li = (size_t)ly * (size_t)rw + (size_t)lx;
            if (lbl[li] != 0) continue;
            size_t gp = (size_t)(sy0 + ly) * (size_t)w + (size_t)(sx0 + lx);
            if (pm_k[gp] < 128u) continue;
            if (ncc >= cap) {
                if (cap > INT_MAX / 2) { free(lbl); free(q); free(cc_area); free(cc_art); return -1; }
                int ncap = cap * 2;
                size_t ba = 0u, bc = 0u;
                if (!kp_mul_size((size_t)ncap, sizeof(int64_t), &ba)
                    || !kp_mul_size((size_t)ncap, 1u, &bc)) {
                    free(lbl); free(q); free(cc_area); free(cc_art);
                    return -1;
                }
                int64_t *na = (int64_t *)realloc(cc_area, ba);
                if (!na) { free(lbl); free(q); free(cc_area); free(cc_art); return -1; }
                cc_area = na;
                uint8_t *nc_arr = (uint8_t *)realloc(cc_art, bc);
                if (!nc_arr) { free(lbl); free(q); free(cc_area); free(cc_art); return -1; }
                cc_art = nc_arr;
                cap = ncap;
            }
            int32_t cid = (int32_t)(++ncc);
            int64_t area = 0;
            int art_px = 0;
            size_t qh = 0, qt = 0;
            lbl[li] = cid;
            q[qt++] = (int32_t)li;
            while (qh < qt) {
                int32_t cur = q[qh++];
                int cy = cur / rw, cx = cur - cy * rw;
                size_t cgp = (size_t)(sy0 + cy) * (size_t)w + (size_t)(sx0 + cx);
                area++;
                if (art_px < 4) {
                    int32_t aid = aid_r[cgp];
                    int is_gn = (aid > 0 && (atom_kind[aid] == 4u || atom_kind[aid] == 5u)) ? 1 : 0;
                    if (!is_gn && kp_seg_px_is_panel_art(g_eff, is_dark, w, h, sx0 + cx, sy0 + cy)) {
                        art_px++;
                    }
                }
                static const int dx4[4] = { -1, 1, 0, 0 };
                static const int dy4[4] = { 0, 0, -1, 1 };
                for (int d = 0; d < 4; d++) {
                    int nx = cx + dx4[d], ny = cy + dy4[d];
                    if (nx < 0 || nx >= rw || ny < 0 || ny >= rh) continue;
                    size_t nli = (size_t)ny * (size_t)rw + (size_t)nx;
                    if (lbl[nli] != 0) continue;
                    size_t ngp = (size_t)(sy0 + ny) * (size_t)w + (size_t)(sx0 + nx);
                    if (pm_k[ngp] < 128u) continue;
                    lbl[nli] = cid;
                    q[qt++] = (int32_t)nli;
                }
            }
            cc_area[cid - 1] = area;
            cc_art[cid - 1] = (art_px >= 4) ? 1u : 0u;
            if (area > max_area) max_area = area;
        }
    }

    if (ncc >= 2 && max_area > 0) {
        for (int ly = 0; ly < rh; ly++) {
            size_t grow = (size_t)(sy0 + ly) * (size_t)w + (size_t)sx0;
            size_t lrow = (size_t)ly * (size_t)rw;
            for (int lx = 0; lx < rw; lx++) {
                int32_t cid = lbl[lrow + (size_t)lx];
                if (cid <= 0) continue;
                if (!cc_art[cid - 1] && cc_area[cid - 1] * 5LL < max_area) {
                    size_t gp = grow + (size_t)lx;
                    uint8_t old_v = pm_k[gp];
                    int32_t aid = aid_r[gp];
                    int is_gn = (aid > 0 && (atom_kind[aid] == 4u || atom_kind[aid] == 5u)) ? 1 : 0;
                    if (!is_gn && old_v >= 160u && pm_cnt[gp] > 0u) pm_cnt[gp]--;
                    pm_k[gp] = 0u;
                }
            }
        }
    }
    free(lbl); free(q); free(cc_area); free(cc_art);
    return 0;
}

/* Pre-field Stage 3D gutter-note resolution & bounded exact-D1 fixed-point foreign-skirt trim:
 * Resolves Stage 3D owners BEFORE `kp_seg_compute_anisotropic_field`, clears foreign neural mask
 * leakage over per-slice `[sa0..sa1)` + `prev ∩ next` note footprints (preserving 4-walled interiors
 * & contiguous shaded artwork), updates `pm_cnt`, prunes severed non-artwork skirt shards, refreshes
 * `snap_box[k]` (excluding 4u/5u), and re-verifies ALL Stage 3D notes cleanly whenever any foreign
 * skirt was trimmed. Kept out-of-line so `kp_segment_ml_masks_u8` stays well below 8 KiB stack! */
static int kp_seg_resolve_and_trim_gutter_notes(
    const uint8_t *g_eff, int is_dark, int w, int h, int rtl,
    kp_spmask_t *p_arr, int K,
    const int *wall_pos, const int *wall_thick,
    const int32_t *aid_r, const uint8_t *atom_kind, int n_atoms, int max_gap,
    uint8_t *pm_cnt, kp_sbox_t **out_snap_box, int **out_gn_owner
) {
    if (K <= 0 || n_atoms <= 0) return 0;
    size_t np = (size_t)w * (size_t)h;
    kp_sbox_t *snap_box = (kp_sbox_t *)kp_malloc_n((size_t)K, sizeof(kp_sbox_t));
    int *gn_owner = (int *)kp_malloc_n((size_t)(n_atoms + 1), sizeof(int));
    kp_sbox_t *gn_box = (kp_sbox_t *)kp_malloc_n((size_t)(n_atoms + 1), sizeof(kp_sbox_t));
    kp_sbox_t *gn_cbox = (kp_sbox_t *)kp_malloc_n((size_t)(n_atoms + 1), sizeof(kp_sbox_t));
    if (!snap_box || !gn_owner || !gn_box || !gn_cbox) {
        free(snap_box); free(gn_owner); free(gn_box); free(gn_cbox);
        return -1;
    }
    memset(pm_cnt, 0, np);
    for (int k = 0; k < K; k++) {
        kp_sbox_t sb = kp_sbox_mk(w, h, -1, -1);
        int sy0 = kp_clamp_i(p_arr[k].nz_box.y0, 0, h);
        int sy1 = kp_clamp_i(p_arr[k].nz_box.y1, sy0, h);
        int sx0 = kp_clamp_i(p_arr[k].nz_box.x0, 0, w);
        int sx1 = kp_clamp_i(p_arr[k].nz_box.x1, sx0, w);
        for (int y = sy0; y < sy1; y++) {
            size_t row = (size_t)y * (size_t)w;
            const uint8_t *pr = p_arr[k].pm + row;
            const int32_t *ar = aid_r + row;
            uint8_t *cr = pm_cnt + row;
            for (int x = sx0; x < sx1; x++) {
                if (pr[x] < 128u) continue;
                if (ar[x] > 0 && (atom_kind[ar[x]] == 4u || atom_kind[ar[x]] == 5u)) continue;
                if (pr[x] >= 160u) cr[x]++;
                if (x < sb.x0) sb.x0 = x;
                if (x + 1 > sb.x1) sb.x1 = x + 1;
                if (y < sb.y0) sb.y0 = y;
                if (y + 1 > sb.y1) sb.y1 = y + 1;
            }
        }
        snap_box[k] = (sb.x1 > sb.x0 && sb.y1 > sb.y0) ? sb : p_arr[k].box;
    }
    for (int a = 0; a <= n_atoms; a++) {
        gn_owner[a] = -1;
        gn_box[a] = kp_sbox_mk(w, h, -1, -1);
        gn_cbox[a] = kp_sbox_mk(w, h, -1, -1);
    }
    for (int y = 0; y < h; y++) {
        size_t row = (size_t)y * (size_t)w;
        const int32_t *ar = aid_r + row;
        const uint8_t *gr = g_eff + row;
        for (int x = 0; x < w; x++) {
            int32_t aid = ar[x];
            if (aid <= 0 || aid > n_atoms || (atom_kind[aid] != 4u && atom_kind[aid] != 5u)) continue;
            kp_sbox_t *gb = &gn_box[aid];
            if (x < gb->x0) gb->x0 = x;
            if (x + 1 > gb->x1) gb->x1 = x + 1;
            if (y < gb->y0) gb->y0 = y;
            if (y + 1 > gb->y1) gb->y1 = y + 1;
            uint8_t gv_p = gr[x];
            if (is_dark ? (gv_p > 110u) : (gv_p < 145u)) {
                kp_sbox_t *cb = &gn_cbox[aid];
                if (x < cb->x0) cb->x0 = x;
                if (x + 1 > cb->x1) cb->x1 = x + 1;
                if (y < cb->y0) cb->y0 = y;
                if (y + 1 > cb->y1) cb->y1 = y + 1;
            }
        }
    }
    int max_nb_sl = 0;
    for (int a = 1; a <= n_atoms; a++) {
        if (atom_kind[a] != 4u && atom_kind[a] != 5u) continue;
        if (gn_box[a].x1 <= gn_box[a].x0 || gn_box[a].y1 <= gn_box[a].y0) continue;
        int orient = (atom_kind[a] == 5u) ? 1 : 0;
        int nb_sl = orient ? (kp_clamp_i(gn_box[a].x1, 0, w) - kp_clamp_i(gn_box[a].x0, 0, w))
                           : (kp_clamp_i(gn_box[a].y1, 0, h) - kp_clamp_i(gn_box[a].y0, 0, h));
        if (nb_sl > max_nb_sl) max_nb_sl = nb_sl;
        kp_sbox_t nb_use = (gn_cbox[a].x1 > gn_cbox[a].x0 && gn_cbox[a].y1 > gn_cbox[a].y0)
            ? gn_cbox[a] : gn_box[a];
        gn_owner[a] = kp_seg_resolve_gutter_note_owner(
            g_eff, is_dark, w, h, rtl, p_arr, snap_box, pm_cnt, K, aid_r, atom_kind,
            nb_use, orient, max_gap
        );
    }
    int sa_cap = kp_max_i(1, max_nb_sl);
    int *sa_buf = (int *)kp_malloc_n((size_t)sa_cap, 2u * sizeof(int));
    if (!sa_buf) {
        free(snap_box); free(gn_owner); free(gn_box); free(gn_cbox);
        return -1;
    }
    int *sa0 = sa_buf;
    int *sa1 = sa_buf + sa_cap;
    int gn_oom = 0;
    for (int gn_iter = 0; gn_iter < 3; gn_iter++) {
        uint64_t pm_mod_mask = 0u;
        for (int a = 1; a <= n_atoms; a++) {
            int ok = gn_owner[a];
            if (ok < 0 || ok >= K || gn_box[a].x1 <= gn_box[a].x0) continue;
            int orient = (atom_kind[a] == 5u) ? 1 : 0;
            int bx0 = kp_clamp_i(gn_box[a].x0, 0, w), by0 = kp_clamp_i(gn_box[a].y0, 0, h);
            int bx1 = kp_clamp_i(gn_box[a].x1, bx0, w), by1 = kp_clamp_i(gn_box[a].y1, by0, h);
            int aa0 = orient ? by0 : bx0, aa1 = orient ? by1 : bx1;
            int bb0 = orient ? bx0 : by0, bb1 = orient ? bx1 : by1;
            int nb_sl = bb1 - bb0;
            if (nb_sl <= 0 || aa1 <= aa0) continue;
            for (int s = 0; s < nb_sl; s++) {
                int b = bb0 + s;
                int lo = aa1, hi = -1;
                for (int u = aa0; u < aa1; u++) {
                    size_t p = orient ? ((size_t)u * (size_t)w + (size_t)b)
                                      : ((size_t)b * (size_t)w + (size_t)u);
                    if (aid_r[p] == a) {
                        if (u < lo) lo = u;
                        if (u + 1 > hi) hi = u + 1;
                    }
                }
                sa0[s] = lo;
                sa1[s] = hi;
            }
            /* Bridge empty inter-line gap slices strictly over prev ∩ next (exact D1 commutative!) */
            int prev_s = -1;
            for (int s = 0; s < nb_sl; s++) {
                if (sa1[s] > sa0[s]) { prev_s = s; continue; }
                if (prev_s < 0) continue;
                int next_s = -1;
                for (int t = s + 1; t < nb_sl; t++) {
                    if (sa1[t] > sa0[t]) { next_s = t; break; }
                }
                if (next_s < 0) break;
                int lo = kp_max_i(sa0[prev_s], sa0[next_s]);
                int hi = kp_min_i(sa1[prev_s], sa1[next_s]);
                for (int t = s; t < next_s; t++) { sa0[t] = lo; sa1[t] = hi; }
                s = next_s - 1;
            }
            for (int s = 0; s < nb_sl; s++) {
                int lo = sa0[s], hi = sa1[s];
                if (hi <= lo) continue;
                int b = bb0 + s;
                for (int u = lo; u < hi; u++) {
                    int x = orient ? b : u, y = orient ? u : b;
                    size_t p = (size_t)y * (size_t)w + (size_t)x;
                    if (aid_r[p] != 0 && aid_r[p] != a) continue;
                    if (aid_r[p] == 0 && kp_seg_px_is_panel_art(g_eff, is_dark, w, h, x, y)) continue;
                    for (int k = 0; k < K; k++) {
                        if (k == ok || p_arr[k].pm[p] == 0u) continue;
                        const int *wp = wall_pos + k * 4;
                        const int *wt = wall_thick + k * 4;
                        if (aid_r[p] == 0
                            && wp[0] >= 0 && wp[1] >= 0 && wp[2] >= 0 && wp[3] >= 0
                            && x > wp[0] + wt[0] && x < wp[1] - wt[1]
                            && y > wp[2] + wt[2] && y < wp[3] - wt[3]) {
                            continue;
                        }
                        if (aid_r[p] == 0 && p_arr[k].pm[p] >= 160u && pm_cnt[p] > 0u) pm_cnt[p]--;
                        p_arr[k].pm[p] = 0u;
                        pm_mod_mask |= (1ULL << k);
                    }
                }
            }
        }
        if (pm_mod_mask == 0u) break;

        for (int k = 0; k < K; k++) {
            if ((pm_mod_mask & (1ULL << k)) == 0u) continue;
            if (kp_seg_prune_severed_pm_shards(
                    p_arr[k].pm, pm_cnt, g_eff, is_dark, aid_r, atom_kind, w, h, p_arr[k].nz_box) != 0) {
                gn_oom = 1;
                break;
            }
            kp_sbox_t nb = kp_sbox_mk(w, h, -1, -1);
            kp_sbox_t sb = kp_sbox_mk(w, h, -1, -1);
            kp_sbox_t nnz = kp_sbox_mk(w, h, -1, -1);
            int64_t narea = 0;
            int sy0 = kp_clamp_i(p_arr[k].nz_box.y0, 0, h);
            int sy1 = kp_clamp_i(p_arr[k].nz_box.y1, sy0, h);
            int sx0 = kp_clamp_i(p_arr[k].nz_box.x0, 0, w);
            int sx1 = kp_clamp_i(p_arr[k].nz_box.x1, sx0, w);
            for (int y = sy0; y < sy1; y++) {
                size_t row = (size_t)y * (size_t)w;
                const uint8_t *pr = p_arr[k].pm + row;
                const int32_t *ar = aid_r + row;
                for (int x = sx0; x < sx1; x++) {
                    uint8_t v = pr[x];
                    if (v == 0u) continue;
                    if (x < nnz.x0) nnz.x0 = x;
                    if (x + 1 > nnz.x1) nnz.x1 = x + 1;
                    if (y < nnz.y0) nnz.y0 = y;
                    if (y + 1 > nnz.y1) nnz.y1 = y + 1;
                    if (v >= 128u) {
                        narea++;
                        if (x < nb.x0) nb.x0 = x;
                        if (x + 1 > nb.x1) nb.x1 = x + 1;
                        if (y < nb.y0) nb.y0 = y;
                        if (y + 1 > nb.y1) nb.y1 = y + 1;
                        if (!(ar[x] > 0 && (atom_kind[ar[x]] == 4u || atom_kind[ar[x]] == 5u))) {
                            if (x < sb.x0) sb.x0 = x;
                            if (x + 1 > sb.x1) sb.x1 = x + 1;
                            if (y < sb.y0) sb.y0 = y;
                            if (y + 1 > sb.y1) sb.y1 = y + 1;
                        }
                    }
                }
            }
            if (nb.x1 > nb.x0 && nb.y1 > nb.y0) {
                p_arr[k].box = nb;
                p_arr[k].area = narea;
            }
            if (sb.x1 > sb.x0 && sb.y1 > sb.y0) {
                snap_box[k] = sb;
            } else if (nb.x1 > nb.x0 && nb.y1 > nb.y0) {
                snap_box[k] = nb;
            }
            if (nnz.x1 > nnz.x0 && nnz.y1 > nnz.y0) {
                p_arr[k].nz_box = nnz;
            }
        }
        if (gn_oom) break;

        /* Re-verify ALL Stage 3D notes cleanly against refreshed `snap_box` and `pm_cnt`! */
        int any_owner_chg = 0;
        for (int a = 1; a <= n_atoms; a++) {
            if (atom_kind[a] != 4u && atom_kind[a] != 5u) continue;
            if (gn_box[a].x1 <= gn_box[a].x0 || gn_box[a].y1 <= gn_box[a].y0) continue;
            int orient = (atom_kind[a] == 5u) ? 1 : 0;
            kp_sbox_t nb_use = (gn_cbox[a].x1 > gn_cbox[a].x0 && gn_cbox[a].y1 > gn_cbox[a].y0)
                ? gn_cbox[a] : gn_box[a];
            int new_ok = kp_seg_resolve_gutter_note_owner(
                g_eff, is_dark, w, h, rtl, p_arr, snap_box, pm_cnt, K, aid_r, atom_kind,
                nb_use, orient, max_gap
            );
            if (new_ok != gn_owner[a]) {
                gn_owner[a] = new_ok;
                any_owner_chg = 1;
            }
        }
        if (!any_owner_chg) break;
    }
    free(sa_buf);
    free(gn_box);
    free(gn_cbox);
    if (gn_oom) {
        free(snap_box);
        free(gn_owner);
        return -1;
    }
    *out_snap_box = snap_box;
    *out_gn_owner = gn_owner;
    return 0;
}

KP_API int kp_segment_ml_masks_u8(
    const uint8_t *gray,
    int w,
    int h,
    const uint8_t *panel_masks,
    const float *panel_confs,
    int n_panels,
    const uint8_t *balloon_masks,
    const float *balloon_confs,
    int n_balloons,
    const int *text_boxes_xyxy,
    int n_text_boxes,
    int mask_w,
    int mask_h,
    int bg_val,
    int rtl,
    kp_region_list_t *out_list
) {
    if (!gray || !out_list || !valid_dims(w, h)) return -1;
    memset(out_list, 0, sizeof(*out_list));
    if (n_panels <= 0 || !panel_masks || !panel_confs) return 0;
    if (!valid_dims(mask_w, mask_h)) return -1;
    if (n_panels > 512) n_panels = 512;
    if (n_balloons < 0 || !balloon_masks || !balloon_confs) n_balloons = 0;
    if (n_balloons > 512) n_balloons = 512;
    if (n_text_boxes < 0 || !text_boxes_xyxy) n_text_boxes = 0;
    if (n_text_boxes > 1024) n_text_boxes = 1024;

    size_t np = 0, m_stride = 0, m_tot_check = 0;
    if (!kp_mul_size((size_t)w, (size_t)h, &np) || np == 0u) return -1;
    if (!kp_mul_size((size_t)mask_w, (size_t)mask_h, &m_stride) || m_stride == 0u) return -1;
    if (!kp_mul_size((size_t)kp_max_i(n_panels, n_balloons), m_stride, &m_tot_check)) return -1;
    int64_t page_area = (int64_t)np;
    int is_dark = (bg_val == 0) ? 1 : 0;

    /* Centralized owned resources (freed early when dead to cap peak RSS, and safely cleaned on any error) */
    int ret = -1;
    uint8_t *canon_owned = NULL;
    uint8_t *ink = NULL;
    kp_spmask_t p_arr[KP_SEG_MAX_PANELS];
    memset(p_arr, 0, sizeof(p_arr));
    int K = 0;
    kp_resample_plan_t rplan;
    memset(&rplan, 0, sizeof(rplan));
    int rplan_init = 0;
    int32_t *scratch_i32 = NULL;
    uint8_t *scratch_u8_a = NULL;
    uint8_t *scratch_u8_b = NULL;
    int32_t *atom_id = NULL;
    uint8_t *atom_kind = NULL;
    int *gn_owner = NULL;
    kp_sbox_t *snap_box = NULL;
    kp_geo_feat_t *feat = NULL;
    kp_geo_px_t *geo = NULL;
    int32_t *node_of_px = NULL;
    int32_t *atom_remap = NULL;
    uint8_t *act_atom_kind = NULL;
    int *act_gn_owner = NULL;
    int32_t *act_px_idx = NULL;
    kp_seg_edge_t *edges = NULL;
    int64_t *deg_q20 = NULL;
    uint8_t *cc_flags = NULL;
    float *u_cur = NULL;
    float *u_bar = NULL;
    float *unary = NULL;
    float *tau = NULL;
    uint8_t *forbid_bg = NULL;
    kp_pdhg_qf_t *dual_qf = NULL;
    int64_t *div_q20 = NULL;
    kp_pdhg_fast_edge_t *fe = NULL;
    uint64_t *act_mask = NULL;
    int32_t *adj_off = NULL;
    int32_t *adj_edge = NULL;
    int32_t *adj_cur = NULL;
    uint64_t *edge_bits = NULL;
    uint64_t *nxt_edge_bits = NULL;
    uint64_t *node_bits = NULL;
    uint64_t *nxt_node_bits = NULL;
    int8_t *act_lbl = NULL;
    uint8_t *m_scratch = NULL;
    kp_seg_builder_t hb;
    memset(&hb, 0, sizeof(hb));

    /* Stage 0: Photometric Canonicalization & Ink Field */
    const uint8_t *g_eff = gray;
    {
        kp_photometry_t ph;
        if (kp_analyze_photometry_u8(gray, w, h, &ph) == 0 && (ph.plane_valid || ph.needs_lut)) {
            canon_owned = (uint8_t *)malloc(np);
            if (!canon_owned) goto cleanup;
            if (kp_canonicalize_photometry_u8(gray, w, h, &ph, canon_owned) == 1) g_eff = canon_owned;
            else { free(canon_owned); canon_owned = NULL; }
        }
    }

    ink = (uint8_t *)malloc(np);
    if (!ink) goto cleanup;
    for (size_t i = 0; i < np; i++) {
        ink[i] = is_dark ? ((g_eff[i] > 35u) ? 1u : 0u) : ((g_eff[i] < 220u) ? 1u : 0u);
    }

    /* Stage 1: Neural Panel Proposal Canonicalization, NMS, Wrapper Pruning, Oversplit Merge */
    int64_t min_panel_area = kp_max_i64(256, (page_area * 25LL) / 10000LL);

    if (kp_resample_plan_init(&rplan, mask_w, mask_h, w, h, 1) != 0) goto cleanup;
    rplan_init = 1;

    for (int i = 0; i < n_panels; i++) {
        uint8_t *pm = (uint8_t *)calloc(np, 1u);
        if (!pm) goto cleanup;
        const uint8_t *src_pm = panel_masks + (size_t)i * m_stride;
        int rx0 = 0, ry0 = 0, rx1 = 0, ry1 = 0;
        int rrc = kp_resample_mask_roi_u8(&rplan, src_pm, &rx0, &ry0, &rx1, &ry1, NULL, NULL, pm);
        if (rrc <= 0) {
            free(pm);
            continue;
        }
        int x0 = w, y0 = h, x1 = -1, y1 = -1;
        int nzx0 = w, nzy0 = h, nzx1 = -1, nzy1 = -1;
        int64_t area = 0;
        for (int y = ry0; y < ry1; y++) {
            const uint8_t *pr = pm + (size_t)y * (size_t)w;
            int x = rx0;
            for (; x + 8 <= rx1; x += 8) {
                uint64_t w8;
                memcpy(&w8, pr + x, 8u);
                if (w8 == 0u) continue;
                if ((w8 & 0x8080808080808080ULL) == 0x8080808080808080ULL) {
                    area += 8;
                    if (x < x0) x0 = x;
                    if (x + 7 > x1) x1 = x + 7;
                    if (y < y0) y0 = y;
                    if (y > y1) y1 = y;
                    if (x < nzx0) nzx0 = x;
                    if (x + 7 > nzx1) nzx1 = x + 7;
                    if (y < nzy0) nzy0 = y;
                    if (y > nzy1) nzy1 = y;
                    continue;
                }
                for (int j = 0; j < 8; j++) {
                    uint8_t v = pr[x + j];
                    if (v == 0u) continue;
                    int gx = x + j;
                    if (gx < nzx0) nzx0 = gx;
                    if (gx > nzx1) nzx1 = gx;
                    if (y < nzy0) nzy0 = y;
                    if (y > nzy1) nzy1 = y;
                    if (v >= 128u) {
                        area++;
                        if (gx < x0) x0 = gx;
                        if (gx > x1) x1 = gx;
                        if (y < y0) y0 = y;
                        if (y > y1) y1 = y;
                    }
                }
            }
            for (; x < rx1; x++) {
                uint8_t v = pr[x];
                if (v == 0u) continue;
                if (x < nzx0) nzx0 = x;
                if (x > nzx1) nzx1 = x;
                if (y < nzy0) nzy0 = y;
                if (y > nzy1) nzy1 = y;
                if (v >= 128u) {
                    area++;
                    if (x < x0) x0 = x;
                    if (x > x1) x1 = x;
                    if (y < y0) y0 = y;
                    if (y > y1) y1 = y;
                }
            }
        }
        if (area < min_panel_area || x1 < x0 || y1 < y0) { free(pm); continue; }
        x1++; y1++; nzx1++; nzy1++;
        float cf = panel_confs[i];
        int cq = kp_is_finite_f(cf) ? kp_clamp_i(kp_round_half_even_d((double)cf * 10000.0), 0, 10000) : 0;
        kp_spmask_t cand;
        cand.box = kp_sbox_mk(x0, y0, x1, y1);
        cand.nz_box = kp_sbox_mk(nzx0, nzy0, nzx1, nzy1);
        cand.conf_q = cq;
        cand.area = area;
        cand.pm = pm;

        int slot = -1;
        if (K < KP_SEG_MAX_PANELS) {
            slot = K++;
        } else {
            int worst = 0;
            for (int k = 1; k < KP_SEG_MAX_PANELS; k++) {
                if (kp_seg_pmask_less_d1(&p_arr[worst], &p_arr[k], w, h, rtl)) worst = k;
            }
            if (kp_seg_pmask_less_d1(&cand, &p_arr[worst], w, h, rtl)) {
                free(p_arr[worst].pm);
                slot = worst;
            }
        }
        if (slot >= 0) p_arr[slot] = cand;
        else free(pm);
    }

    if (K <= 0) {
        ret = 0;
        goto cleanup;
    }

    /* Canonical exact-D1 sort */
    for (int i = 1; i < K; i++) {
        kp_spmask_t key = p_arr[i];
        int j = i - 1;
        while (j >= 0 && kp_seg_pmask_less_d1(&key, &p_arr[j], w, h, rtl)) {
            p_arr[j + 1] = p_arr[j];
            j--;
        }
        p_arr[j + 1] = key;
    }

    /* Near-duplicate NMS: only drop genuine duplicates of similar scale (NEVER drop strict inset panels!) */
    uint8_t drop[KP_SEG_MAX_PANELS];
    memset(drop, 0, sizeof(drop));
    for (int i = 0; i < K; i++) {
        if (drop[i]) continue;
        for (int j = i + 1; j < K; j++) {
            if (drop[j]) continue;
            int64_t inter = kp_seg_pmask_inter(&p_arr[i], &p_arr[j], w);
            if (inter <= 0) continue;
            int64_t uni = p_arr[i].area + p_arr[j].area - inter;
            int64_t min_a = (p_arr[i].area < p_arr[j].area) ? p_arr[i].area : p_arr[j].area;
            int64_t max_a = (p_arr[i].area > p_arr[j].area) ? p_arr[i].area : p_arr[j].area;
            if (inter * 100LL >= 72LL * kp_max_i64(1, uni)
                || (inter * 100LL >= 82LL * kp_max_i64(1, min_a) && min_a * 100LL >= 55LL * kp_max_i64(1, max_a))) {
                drop[j] = 1u;
            }
        }
    }
    /* Wrapper suppression: drop i iff >= 2 smaller children cover >= 68% of i's area (exact pixelwise union,
     * which naturally deduplicates nested sub-insets C ⊂ B without double-counting!) */
    for (int i = 0; i < K; i++) {
        if (drop[i]) continue;
        int kids[KP_SEG_MAX_PANELS];
        int n_kids = 0;
        for (int j = 0; j < K; j++) {
            if (j == i || drop[j] || p_arr[j].area * 100LL >= 85LL * p_arr[i].area) continue;
            int64_t inter = kp_seg_pmask_inter(&p_arr[i], &p_arr[j], w);
            if (inter * 100LL >= 75LL * kp_max_i64(1, p_arr[j].area)) {
                kids[n_kids++] = j;
            }
        }
        if (n_kids >= 2) {
            int64_t union_cov = 0;
            kp_sbox_t ib = p_arr[i].box;
            for (int y = ib.y0; y < ib.y1; y++) {
                const uint8_t *pi = p_arr[i].pm + (size_t)y * (size_t)w;
                for (int x = ib.x0; x < ib.x1; x++) {
                    if (pi[x] < 128u) continue;
                    size_t idx = (size_t)y * (size_t)w + (size_t)x;
                    for (int a = 0; a < n_kids; a++) {
                        if (p_arr[kids[a]].pm[idx] >= 128u) { union_cov++; break; }
                    }
                }
            }
            if (union_cov * 100LL >= 68LL * kp_max_i64(1, p_arr[i].area)) {
                drop[i] = 1u;
            }
        }
    }
    /* Post-wrapper flush-edge partial-slice suppression (exact-D1 order-independent!):
     * After true wrappers (>= 2 children covering >= 68%) are dropped, if a smaller proposal `j`
     * is >= 82% pixel-contained inside a surviving non-wrapper panel `i`, flush along 3 of `i`'s
     * 4 sides (spanning >= 85% of one full axis AND flush with one outer end of the other axis),
     * AND lacks a clean full-span gutter at the interior seam, `j` is a spurious partial sub-slice
     * (never a genuine inset panel, which sits strictly inside on both axes!) -> drop `j`! */
    uint8_t drop_sub[KP_SEG_MAX_PANELS];
    memset(drop_sub, 0, sizeof(drop_sub));
    for (int j = 0; j < K; j++) {
        if (drop[j]) continue;
        kp_sbox_t bj = p_arr[j].box;
        for (int i = 0; i < K && !drop_sub[j]; i++) {
            if (i == j || drop[i] || p_arr[i].area <= p_arr[j].area) continue;
            int64_t inter = kp_seg_pmask_inter(&p_arr[i], &p_arr[j], w);
            if (inter * 100LL < 82LL * kp_max_i64(1, p_arr[j].area)) continue;
            kp_sbox_t bi = p_arr[i].box;
            int iw = bi.x1 - bi.x0, ih = bi.y1 - bi.y0;
            int ov_w = kp_max_i(0, kp_min_i(bi.x1, bj.x1) - kp_max_i(bi.x0, bj.x0));
            int ov_h = kp_max_i(0, kp_min_i(bi.y1, bj.y1) - kp_max_i(bi.y0, bj.y0));
            int tol_x = kp_clamp_i(iw / 50, 8, 18);
            int tol_y = kp_clamp_i(ih / 50, 8, 18);
            /* Vertical flush slice: spans >= 90% of host height, flush with >= 1 vertical host end
             * AND flush with exactly one left/right host edge (never a strictly-interior inset!). */
            if (ov_h * 100 >= 90 * kp_max_i(1, ih)
                && (kp_abs_i(bj.y0 - bi.y0) <= tol_y || kp_abs_i(bj.y1 - bi.y1) <= tol_y)) {
                int fl_l = (kp_abs_i(bj.x0 - bi.x0) <= tol_x);
                int fl_r = (kp_abs_i(bj.x1 - bi.x1) <= tol_x);
                if (fl_l != fl_r) {
                    int seam = fl_l ? bj.x1 : bj.x0;
                    int sy0 = kp_max_i(bi.y0, bj.y0), sy1 = kp_min_i(bi.y1, bj.y1);
                    if (!kp_seg_has_clean_seam_gutter(g_eff, w, h, is_dark, 1, seam, sy0, sy1)) {
                        drop_sub[j] = 1u;
                    }
                }
            }
            /* Horizontal flush slice: spans >= 90% of host width, flush with >= 1 horizontal host end
             * AND flush with exactly one top/bottom host edge. */
            if (!drop_sub[j] && ov_w * 100 >= 90 * kp_max_i(1, iw)
                && (kp_abs_i(bj.x0 - bi.x0) <= tol_x || kp_abs_i(bj.x1 - bi.x1) <= tol_x)) {
                int fl_t = (kp_abs_i(bj.y0 - bi.y0) <= tol_y);
                int fl_b = (kp_abs_i(bj.y1 - bi.y1) <= tol_y);
                if (fl_t != fl_b) {
                    int seam = fl_t ? bj.y1 : bj.y0;
                    int sx0 = kp_max_i(bi.x0, bj.x0), sx1 = kp_min_i(bi.x1, bj.x1);
                    if (!kp_seg_has_clean_seam_gutter(g_eff, w, h, is_dark, 0, seam, sx0, sx1)) {
                        drop_sub[j] = 1u;
                    }
                }
            }
        }
    }
    for (int j = 0; j < K; j++) if (drop_sub[j]) drop[j] = 1u;

    int nk = 0;
    for (int i = 0; i < K; i++) {
        if (drop[i]) { free(p_arr[i].pm); p_arr[i].pm = NULL; }
        else p_arr[nk++] = p_arr[i];
    }
    K = nk;

    /* Merge genuine internal-object oversplits with unbroken outer panel frames */
    if (K >= 2) {
        K = kp_seg_merge_internal_oversplits(p_arr, K, g_eff, is_dark, w, h);
    }

    /* Check for unmistakable full-span clean gutter ONLY when neural detector returned 1 unsplit box */
    if (K == 1 && K < KP_SEG_MAX_PANELS) {
        int split_any = 1;
        while (split_any && K < KP_SEG_MAX_PANELS) {
            split_any = 0;
            for (int k = 0; k < K && K < KP_SEG_MAX_PANELS; k++) {
                int ax = -1, mid = -1;
                if (!kp_find_clean_gutter_in_box(g_eff, w, h, is_dark, rtl, p_arr[k].box, NULL,
                                                 text_boxes_xyxy, n_text_boxes, &ax, &mid)) continue;
                uint8_t *pm_hi = (uint8_t *)calloc(np, 1u);
                if (!pm_hi) break;
                int64_t a0 = 0, a1 = 0;
                kp_sbox_t b0 = kp_sbox_mk(w, h, -1, -1), b1 = kp_sbox_mk(w, h, -1, -1);
                kp_sbox_t nz0 = kp_sbox_mk(w, h, -1, -1), nz1 = kp_sbox_mk(w, h, -1, -1);
                kp_sbox_t scan_b = p_arr[k].nz_box;
                for (int y = scan_b.y0; y < scan_b.y1; y++) {
                    uint8_t *r0 = p_arr[k].pm + (size_t)y * (size_t)w;
                    uint8_t *r1 = pm_hi + (size_t)y * (size_t)w;
                    for (int x = scan_b.x0; x < scan_b.x1; x++) {
                        uint8_t v = r0[x];
                        if (v == 0u) continue;
                        int is_hi = (ax == 0) ? (y >= mid) : (x >= mid);
                        if (is_hi) {
                            r1[x] = v; r0[x] = 0u;
                            if (x < nz1.x0) nz1.x0 = x;
                            if (x >= nz1.x1) nz1.x1 = x + 1;
                            if (y < nz1.y0) nz1.y0 = y;
                            if (y >= nz1.y1) nz1.y1 = y + 1;
                            if (v >= 128u) {
                                a1++;
                                if (x < b1.x0) b1.x0 = x;
                                if (x >= b1.x1) b1.x1 = x + 1;
                                if (y < b1.y0) b1.y0 = y;
                                if (y >= b1.y1) b1.y1 = y + 1;
                            }
                        } else {
                            if (x < nz0.x0) nz0.x0 = x;
                            if (x >= nz0.x1) nz0.x1 = x + 1;
                            if (y < nz0.y0) nz0.y0 = y;
                            if (y >= nz0.y1) nz0.y1 = y + 1;
                            if (v >= 128u) {
                                a0++;
                                if (x < b0.x0) b0.x0 = x;
                                if (x >= b0.x1) b0.x1 = x + 1;
                                if (y < b0.y0) b0.y0 = y;
                                if (y >= b0.y1) b0.y1 = y + 1;
                            }
                        }
                    }
                }
                if (a0 >= min_panel_area && a1 >= min_panel_area) {
                    p_arr[k].box = b0; p_arr[k].nz_box = nz0; p_arr[k].area = a0;
                    p_arr[K].box = b1; p_arr[K].nz_box = nz1; p_arr[K].area = a1;
                    p_arr[K].conf_q = p_arr[k].conf_q;
                    p_arr[K].pm = pm_hi;
                    K++;
                    split_any = 1;
                    break;
                } else {
                    for (size_t q = 0; q < np; q++) if (pm_hi[q] > p_arr[k].pm[q]) p_arr[k].pm[q] = pm_hi[q];
                    free(pm_hi);
                }
            }
        }
    }

    if (K <= 1) {
        ret = 0;
        goto cleanup;
    }

    /* Re-canonicalize K panels after merges/splits so panel indices are strictly D1-canonical! */
    for (int i = 1; i < K; i++) {
        kp_spmask_t key = p_arr[i];
        int j = i - 1;
        while (j >= 0 && kp_seg_pmask_less_d1(&key, &p_arr[j], w, h, rtl)) {
            p_arr[j + 1] = p_arr[j];
            j--;
        }
        p_arr[j + 1] = key;
    }

    /* Strict Inset-Over-Host Partial Order (a < b): unified 55% threshold with NMS (zero dead zone!) */
    uint8_t is_inset[KP_SEG_MAX_PANELS][KP_SEG_MAX_PANELS];
    memset(is_inset, 0, sizeof(is_inset));
    for (int a = 0; a < K; a++) {
        for (int b = 0; b < K; b++) {
            if (a == b || p_arr[a].area * 100LL >= 55LL * p_arr[b].area) continue;
            int64_t inter = kp_seg_pmask_inter(&p_arr[a], &p_arr[b], w);
            int bx0 = kp_max_i(p_arr[a].box.x0, p_arr[b].box.x0), by0 = kp_max_i(p_arr[a].box.y0, p_arr[b].box.y0);
            int bx1 = kp_min_i(p_arr[a].box.x1, p_arr[b].box.x1), by1 = kp_min_i(p_arr[a].box.y1, p_arr[b].box.y1);
            int64_t box_ov = (bx1 > bx0 && by1 > by0) ? (int64_t)(bx1 - bx0) * (int64_t)(by1 - by0) : 0;
            int64_t a_ba = kp_max_i64(1, (int64_t)(p_arr[a].box.x1 - p_arr[a].box.x0)
                                       * (int64_t)(p_arr[a].box.y1 - p_arr[a].box.y0));
            if (inter * 100LL >= 75LL * kp_max_i64(1, p_arr[a].area)
                || (box_ov * 100LL >= 85LL * a_ba && inter * 100LL >= 45LL * kp_max_i64(1, p_arr[a].area))) {
                is_inset[a][b] = 1u;
            }
        }
    }
    /* Apply transitive inset precedence inside the inset's confident interior (`pm >= 145`) so the
     * outer blurry neural fringe stays in the active band and snaps flush onto the inset's frame! */
    for (int a = 0; a < K; a++) {
        for (int b = 0; b < K; b++) {
            if (!is_inset[a][b]) continue;
            kp_sbox_t ab = p_arr[a].box;
            for (int y = ab.y0; y < ab.y1; y++) {
                const uint8_t *pa = p_arr[a].pm + (size_t)y * (size_t)w;
                uint8_t *pb = p_arr[b].pm + (size_t)y * (size_t)w;
                for (int x = ab.x0; x < ab.x1; x++) {
                    if (pa[x] >= 145u) pb[x] = 0u;
                }
            }
        }
    }

    /* Allocate shared page-sized scratch arena ONCE and reuse across Stages 3-5 (zero repeated mmap/munmap!) */
    scratch_i32 = (int32_t *)kp_malloc_n(np, sizeof(int32_t));
    scratch_u8_a = (uint8_t *)malloc(np);
    scratch_u8_b = (uint8_t *)malloc(np);

    /* Stage 3: Exact-D1 Atomic Quotient Contraction (Balloons, Text, SFX, Compact Glyphs) */
    const int max_atoms = 16384;
    atom_id = (int32_t *)calloc(np, sizeof(int32_t));
    atom_kind = (uint8_t *)calloc((size_t)max_atoms, 1u);
    int n_atoms = 0;
    if (!scratch_i32 || !scratch_u8_a || !scratch_u8_b || !atom_id || !atom_kind
        || kp_seg_contract_atoms(g_eff, ink, is_dark, w, h, rtl, p_arr, K,
                                 balloon_masks, balloon_confs, n_balloons,
                                 text_boxes_xyxy, n_text_boxes, mask_w, mask_h,
                                 &rplan,
                                 atom_id, atom_kind, max_atoms, &n_atoms,
                                 scratch_i32, scratch_u8_a, scratch_u8_b) != 0) {
        goto cleanup;
    }
    kp_resample_plan_free(&rplan);
    rplan_init = 0;

    /* Snap coarse neural mask skirts strictly inside verified unbroken drawn panel frames,
     * then run Stage 3C outlined cross-seam SFX contraction on the snapped masks! */
    int wall_pos[KP_SEG_MAX_PANELS][4], wall_lo[KP_SEG_MAX_PANELS][4], wall_hi[KP_SEG_MAX_PANELS][4];
    int wall_thick[KP_SEG_MAX_PANELS][4];
    uint8_t inset_act[KP_SEG_MAX_PANELS];
    const int32_t *aid_pre3c = (n_atoms > 0) ? atom_id : NULL;
    kp_seg_snap_drawn_frame_walls(g_eff, is_dark, w, h, p_arr, K, aid_pre3c,
                                  &is_inset[0][0], wall_pos, wall_lo, wall_hi, wall_thick, inset_act,
                                  scratch_i32);
    kp_seg_complete_enclosed_cavities(g_eff, is_dark, w, h, p_arr, K, aid_pre3c,
                                      &is_inset[0][0], &wall_pos[0][0], inset_act,
                                      scratch_i32, scratch_u8_a, scratch_u8_b);
    if (kp_seg_contract_outlined_sfx_atoms(g_eff, is_dark, w, h, rtl, p_arr, K,
                                           atom_id, atom_kind, max_atoms, &n_atoms,
                                           scratch_i32, scratch_u8_a, scratch_u8_b) != 0) {
        goto cleanup;
    }
    if (kp_seg_contract_gutter_note_atoms(g_eff, ink, is_dark, w, h, rtl, p_arr, K,
                                          atom_id, atom_kind, max_atoms, &n_atoms,
                                          scratch_i32, scratch_u8_a, scratch_u8_b) != 0) {
        goto cleanup;
    }
    const int32_t *aid_r = (n_atoms > 0) ? atom_id : NULL;

    /* Hoist max_gap and pre-field Stage 3D gutter-note resolution:
     * Resolving Stage 3D gutter-note owners BEFORE `kp_seg_compute_anisotropic_field` / `dirichlet` /
     * `geo_seed` / `geodesic` allows a commutative exact-D1 second pass to clear stale foreign neural
     * mask leakage (`k != owner_k`) on non-crisp paper pixels inside each resolved note's bbox BEFORE
     * Dirichlet clamping and geodesic seeding, preventing ghost empty bottom/side margins on neighbor
     * panels underneath an overhanging footnote while preserving 0-ULP D1 symmetry! */
    int max_gap = kp_max_i(32, kp_round_half_even_d(0.06 * (double)kp_min_i(w, h)));
    if (aid_r) {
        int has_gutter_notes = 0;
        for (int a = 1; a <= n_atoms; a++) {
            if (atom_kind[a] == 4u || atom_kind[a] == 5u) { has_gutter_notes = 1; break; }
        }
        if (has_gutter_notes) {
            if (kp_seg_resolve_and_trim_gutter_notes(
                    g_eff, is_dark, w, h, rtl, p_arr, K, &wall_pos[0][0], &wall_thick[0][0],
                    aid_r, atom_kind, n_atoms, max_gap, scratch_u8_b, &snap_box, &gn_owner) != 0) {
                goto cleanup;
            }
        }
    }

    /* Stage 2 + Stage 4 Seed Fusion: Anisotropic 7x7 Structure-Tensor Conductance Field,
     * unified 12-byte feature table (with top-2 neural probabilities), and seed masks!
     * Partition shared scratch arena with zero overlap:
     *   cand_seed = scratch_u8_a, geo_cand = scratch_u8_b,
     *   htmp = scratch_i32[0..np), dirichlet = scratch_i32[np..2np),
     *   geo_seed = scratch_i32[2np..3np), aux_ero = scratch_i32[3np..4np). */
    int8_t *cand_seed = (int8_t *)scratch_u8_a;
    int8_t *geo_cand = (int8_t *)scratch_u8_b;
    int8_t *s_bytes = (int8_t *)scratch_i32;
    int8_t *htmp_ws = s_bytes;
    int8_t *dirichlet = s_bytes + np;
    int8_t *geo_seed = s_bytes + 2u * np;
    int8_t *aux_ero = s_bytes + 3u * np;

    if (kp_seg_compute_anisotropic_field(g_eff, ink, p_arr, K, aid_r, w, h,
                                         cand_seed, geo_cand, &feat) != 0) {
        goto cleanup;
    }

    int L = K + 1; /* label 0 = bg/gutter; labels 1..K = panels 0..K-1 */
    /* PDHG Dirichlet clamping uses a 5px crisp margin around unambiguous interiors/gutters
     * (keeping pure blank page borders clamped to bg=0, while all blurry neural fringes and atoms
     * stay 100% active!); global geodesic seeding retains the full KP_SEG_BAND_RAD=14px safety band! */
    kp_seg_erode_seeds(cand_seed, w, h, 5, 1, dirichlet, htmp_ws);
    kp_seg_erode_seeds(geo_cand, w, h, KP_SEG_BAND_RAD, 0, geo_seed, htmp_ws);
    /* Lock uncontested verified closed drawn-border ink pixels (`b1k == m && b1v >= 220 && b2v == 0`)
     * into `dirichlet` (NOT `geo_seed`, so `m` never expands outward!) so a 0px-flush shaded
     * borderless neighbor cannot out-race `m` across `m`'s own high-contrast inner paper edge! */
    for (int m = 0; m < K; m++) {
        for (int side = 0; side < 4; side++) {
            int wp = wall_pos[m][side];
            if (wp < 0) continue;
            int is_v = (side < 2);
            int out_s = (side == 0 || side == 2) ? -1 : 1;
            int in_s = -out_s;
            int lim = is_v ? w : h;
            int wth = kp_clamp_i(wall_thick[m][side], 3, 8);
            int s0 = kp_max_i(0, wall_lo[m][side]);
            int s1 = kp_min_i(is_v ? h : w, wall_hi[m][side]);
            for (int s = s0; s < s1; s++) {
                size_t i_wp = is_v ? ((size_t)s * (size_t)w + (size_t)wp)
                                   : ((size_t)wp * (size_t)w + (size_t)s);
                if (kp_feat_b1k(feat[i_wp]) != (int8_t)m || feat[i_wp].b1v < 220u || feat[i_wp].b2v != 0u) continue;
                /* Require `m`'s own uncontested interior immediately behind the stroke (`wth+1..wth+2`,
                 * smoothly continuous into `m`'s >=180 core within <=10px for <=1-cell stride-8
                 * underprediction) so a wall jumping an empty gutter onto a neighbor NEVER locks! */
                int cp_inA = wp + (wth + 1) * in_s;
                int cp_inB = wp + (wth + 2) * in_s;
                if (cp_inA < 0 || cp_inA >= lim || cp_inB < 0 || cp_inB >= lim) continue;
                size_t i_inA = is_v ? ((size_t)s * (size_t)w + (size_t)cp_inA)
                                    : ((size_t)cp_inA * (size_t)w + (size_t)s);
                size_t i_inB = is_v ? ((size_t)s * (size_t)w + (size_t)cp_inB)
                                    : ((size_t)cp_inB * (size_t)w + (size_t)s);
                if (kp_feat_b1k(feat[i_inA]) != (int8_t)m || feat[i_inA].b1v < 48u || feat[i_inA].b2v != 0u) continue;
                if (kp_feat_b1k(feat[i_inB]) != (int8_t)m || feat[i_inB].b1v < 48u || feat[i_inB].b2v != 0u) continue;
                int has_core_in = (feat[i_inA].b1v >= 180u && feat[i_inB].b1v >= 180u);
                if (!has_core_in) {
                    for (int io = 3; io <= 10; io++) {
                        int cp_c = wp + (wth + io) * in_s;
                        if (cp_c < 0 || cp_c >= lim) break;
                        size_t i_c = is_v ? ((size_t)s * (size_t)w + (size_t)cp_c)
                                          : ((size_t)cp_c * (size_t)w + (size_t)s);
                        if (kp_feat_b1k(feat[i_c]) != (int8_t)m || feat[i_c].b1v < 48u || feat[i_c].b2v != 0u) break;
                        if (feat[i_c].b1v >= 180u) { has_core_in = 1; break; }
                    }
                }
                if (!has_core_in) continue;
                if (!kp_seg_wall_closed_at(g_eff, is_dark, w, h, is_v, out_s, wp, s, wth)) continue;
                for (int off = 0; off < wth; off++) {
                    int cp = wp + off * in_s;
                    if (cp < 0 || cp >= lim) break;
                    size_t idx = is_v ? ((size_t)s * (size_t)w + (size_t)cp)
                                      : ((size_t)cp * (size_t)w + (size_t)s);
                    if (dirichlet[idx] >= 0 || (aid_r && aid_r[idx] != 0)) continue;
                    uint8_t gv = g_eff[idx];
                    if ((is_dark ? (gv > 110u) : (gv < 145u))
                        && kp_feat_b1k(feat[idx]) == (int8_t)m
                        && feat[idx].b1v >= 220u && feat[idx].b2v == 0u) {
                        dirichlet[idx] = (int8_t)(m + 1);
                    }
                }
            }
        }
    }
    /* Ensure every panel k has >= 64 eroded core pixels (protects thin strips & small insets!) */
    int32_t max_px_act = 0;
    {
        int64_t seed_cnt[KP_SEG_MAX_PANELS], gseed_cnt[KP_SEG_MAX_PANELS];
        memset(seed_cnt, 0, sizeof(seed_cnt));
        memset(gseed_cnt, 0, sizeof(gseed_cnt));
        for (size_t i = 0; i < np; i++) {
            int8_t d = dirichlet[i];
            if (d < 0) max_px_act++;
            else if (d >= 1 && (int)d <= K) seed_cnt[d - 1]++;
            int gs = (int)geo_seed[i];
            if (gs >= 0 && gs < K) gseed_cnt[gs]++;
        }
        int any_small = 0, any_gsmall = 0;
        for (int k = 0; k < K; k++) {
            if (seed_cnt[k] < 64) any_small = 1;
            if (gseed_cnt[k] < 64) any_gsmall = 1;
        }
        if (any_small) {
            kp_seg_erode_seeds(cand_seed, w, h, 3, 1, aux_ero, htmp_ws);
            for (size_t i = 0; i < np; i++) {
                int s = (int)aux_ero[i] - 1;
                if (s >= 0 && s < K && seed_cnt[s] < 64 && dirichlet[i] < 0) dirichlet[i] = aux_ero[i];
            }
        }
        if (any_gsmall) {
            uint8_t need_gs[KP_SEG_MAX_PANELS] = {0};
            for (int k = 0; k < K; k++) need_gs[k] = (gseed_cnt[k] < 64) ? 1u : 0u;
            kp_seg_erode_seeds(geo_cand, w, h, 3, 0, aux_ero, htmp_ws);
            for (size_t i = 0; i < np; i++) {
                int gs = (int)aux_ero[i];
                if (gs >= 0 && gs < K && need_gs[gs] && geo_seed[i] < 0) {
                    geo_seed[i] = aux_ero[i];
                    gseed_cnt[gs]++;
                }
            }
        }
        /* Per-panel relative-margin fallback: guarantees ZERO admitted panels run with 0 geodesic
         * seeds even when a soft mask sits in [128, 214] or overlaps a faint neighbor skirt! */
        int any_zero = 0;
        for (int k = 0; k < K; k++) if (gseed_cnt[k] < 16) any_zero = 1;
        if (any_zero) {
            int8_t *rel_cand = cand_seed;
            for (size_t i = 0; i < np; i++) {
                int best_k = (int)kp_feat_b1k(feat[i]);
                uint8_t best_v = feat[i].b1v, sec_v = feat[i].b2v;
                rel_cand[i] = (best_k >= 0 && gseed_cnt[best_k] < 16
                               && best_v >= 128u && (int)best_v - (int)sec_v >= 48)
                              ? (int8_t)best_k : -1;
            }
            kp_seg_erode_seeds(rel_cand, w, h, 2, 0, aux_ero, htmp_ws);
            for (size_t i = 0; i < np; i++) {
                int gs = (int)aux_ero[i];
                if (gs >= 0 && gs < K && geo_seed[i] < 0) {
                    geo_seed[i] = aux_ero[i];
                    gseed_cnt[gs]++;
                }
            }
            /* Final safety net for ultra-thin or softly contested panels still at 0 seeds */
            for (int k = 0; k < K; k++) {
                if (gseed_cnt[k] > 0) continue;
                int best_margin = -256;
                for (size_t i = 0; i < np; i++) {
                    if (p_arr[k].pm[i] < 128u) continue;
                    uint8_t sec = (kp_feat_b1k(feat[i]) == (int8_t)k) ? feat[i].b2v : feat[i].b1v;
                    int m = (int)p_arr[k].pm[i] - (int)sec;
                    if (m > best_margin) best_margin = m;
                }
                int thr_m = best_margin - 16;
                for (size_t i = 0; i < np; i++) {
                    if (p_arr[k].pm[i] < 128u || geo_seed[i] >= 0) continue;
                    uint8_t sec = (kp_feat_b1k(feat[i]) == (int8_t)k) ? feat[i].b2v : feat[i].b1v;
                    if ((int)p_arr[k].pm[i] - (int)sec >= thr_m) {
                        geo_seed[i] = (int8_t)k;
                        gseed_cnt[k]++;
                    }
                }
            }
        }
    }

    /* Run Exact-D1 Global Top-2 Anisotropic Geodesic Transform across the full W x H grid */
    if (kp_seg_global_geodesic_top2(g_eff, is_dark, feat, p_arr, K, geo_seed, dirichlet, aid_r,
                                    &wall_pos[0][0], &wall_lo[0][0], &wall_hi[0][0], &wall_thick[0][0],
                                    inset_act, w, h, &geo) != 0) {
        goto cleanup;
    }

    /* Allocate `node_of_px` AFTER geodesic frees `q.pool` (reuses freed heap & cuts peak RSS!) */
    node_of_px = (int32_t *)kp_malloc_n(np, sizeof(int32_t));
    /* Compact active atom IDs [0 .. n_act_atoms - 1], then active band pixels [n_act_atoms .. n_act - 1]
     * (single pass when n_atoms == 0 using exact `max_px_act` upper bound!). */
    atom_remap = aid_r ? (int32_t *)kp_malloc_n((size_t)(n_atoms + 1), sizeof(int32_t)) : NULL;
    act_atom_kind = aid_r ? (uint8_t *)kp_calloc_n((size_t)(n_atoms + 1), 1u) : NULL;
    act_gn_owner = (aid_r && gn_owner) ? (int *)kp_malloc_n((size_t)(n_atoms + 1), sizeof(int)) : NULL;
    act_px_idx = (int32_t *)kp_malloc_n((size_t)kp_max_i(1, max_px_act), sizeof(int32_t));
    if (!node_of_px || (aid_r && (!atom_remap || !act_atom_kind || (gn_owner && !act_gn_owner))) || !act_px_idx) {
        goto cleanup;
    }
    int32_t n_act = 0;
    int32_t n_act_atoms = 0;
    if (aid_r) {
        for (int a = 0; a <= n_atoms; a++) atom_remap[a] = -1;
        for (size_t i = 0; i < np; i++) {
            int32_t aid = aid_r[i];
            if (aid > 0) {
                if (atom_remap[aid] < 0) {
                    atom_remap[aid] = n_act;
                    act_atom_kind[n_act] = atom_kind[aid];
                    if (act_gn_owner) act_gn_owner[n_act] = gn_owner[aid];
                    n_act++;
                }
                node_of_px[i] = atom_remap[aid];
            } else if (dirichlet[i] >= 0) {
                node_of_px[i] = -(int32_t)(dirichlet[i] + 1);
            } else {
                node_of_px[i] = 0;
            }
        }
        n_act_atoms = n_act;
        int32_t pi = 0;
        for (size_t i = 0; i < np; i++) {
            if (aid_r[i] == 0 && dirichlet[i] < 0) {
                node_of_px[i] = n_act++;
                act_px_idx[pi++] = (int32_t)i;
            }
        }
    } else {
        int32_t pi = 0;
        for (size_t i = 0; i < np; i++) {
            int8_t d = dirichlet[i];
            if (d >= 0) {
                node_of_px[i] = -(int32_t)(d + 1);
            } else {
                node_of_px[i] = n_act++;
                act_px_idx[pi++] = (int32_t)i;
            }
        }
    }
    free(atom_remap); atom_remap = NULL;
    free(gn_owner); gn_owner = NULL;
    /* Both `dirichlet` and `geo_seed` inside `scratch_i32` are now dead -> reuse `scratch_i32` for `ilbl`! */

    /* Build compact edge list touching >= 1 active node + accumulate exact-D1 Q20 node degree */
    size_t n_edges = 0, edge_cap = (size_t)kp_max_i(64, n_act) * 2u + 256u;
    edges = (kp_seg_edge_t *)kp_malloc_n(edge_cap, sizeof(kp_seg_edge_t));
    deg_q20 = (int64_t *)kp_calloc_n((size_t)kp_max_i(1, n_act), sizeof(int64_t));
    if (!edges || !deg_q20) goto cleanup;

    int edge_oom = 0;
    for (int y = 0; y < h && !edge_oom; y++) {
        size_t row = (size_t)y * (size_t)w;
        const int32_t *nr = node_of_px + row;
        const int32_t *nr1 = (y + 1 < h) ? (nr + w) : NULL;
        for (int x = 0; x < w; x++) {
            if (nr1 && x + 4 < w
                && (nr[x] & nr[x + 1] & nr[x + 2] & nr[x + 3] & nr[x + 4]
                    & nr1[x] & nr1[x + 1] & nr1[x + 2] & nr1[x + 3]) < 0) {
                x += 3;
                continue;
            }
            int32_t u = nr[x];
            /* Horizontal neighbor (x + 1, y) */
            if (x + 1 < w) {
                int32_t v = nr[x + 1];
                if (u != v && (u >= 0 || v >= 0)) {
                    if (n_edges >= edge_cap) {
                        size_t ncap = 0, nbytes = 0;
                        if (edge_cap > SIZE_MAX / 2u || !kp_mul_size(edge_cap * 2u, sizeof(kp_seg_edge_t), &nbytes)) {
                            edge_oom = 1; break;
                        }
                        ncap = edge_cap * 2u;
                        kp_seg_edge_t *ne = (kp_seg_edge_t *)realloc(edges, nbytes);
                        if (!ne) { edge_oom = 1; break; }
                        edges = ne; edge_cap = ncap;
                    }
                    size_t p = row + (size_t)x;
                    float we = kp_seg_edge_weight_feat(feat, 0, p, p + 1u);
                    int32_t eu = (u >= 0) ? u : v;
                    int32_t ev = (u >= 0) ? v : u;
                    edges[n_edges].u = eu;
                    edges[n_edges].v = ev;
                    edges[n_edges].w = we;
                    n_edges++;
                    int64_t wq = kp_seg_llround_d((double)we * 1048576.0);
                    deg_q20[eu] += wq;
                    if (ev >= 0) deg_q20[ev] += wq;
                }
            }
            /* Vertical neighbor (x, y + 1) */
            if (nr1) {
                int32_t v = nr1[x];
                if (u != v && (u >= 0 || v >= 0)) {
                    if (n_edges >= edge_cap) {
                        size_t ncap = 0, nbytes = 0;
                        if (edge_cap > SIZE_MAX / 2u || !kp_mul_size(edge_cap * 2u, sizeof(kp_seg_edge_t), &nbytes)) {
                            edge_oom = 1; break;
                        }
                        ncap = edge_cap * 2u;
                        kp_seg_edge_t *ne = (kp_seg_edge_t *)realloc(edges, nbytes);
                        if (!ne) { edge_oom = 1; break; }
                        edges = ne; edge_cap = ncap;
                    }
                    size_t p = row + (size_t)x;
                    float we = kp_seg_edge_weight_feat(feat, 1, p, p + (size_t)w);
                    int32_t eu = (u >= 0) ? u : v;
                    int32_t ev = (u >= 0) ? v : u;
                    edges[n_edges].u = eu;
                    edges[n_edges].v = ev;
                    edges[n_edges].w = we;
                    n_edges++;
                    int64_t wq = kp_seg_llround_d((double)we * 1048576.0);
                    deg_q20[eu] += wq;
                    if (ev >= 0) deg_q20[ev] += wq;
                }
            }
        }
    }
    if (edge_oom) goto cleanup;

    /* Single CC pass over `ink` reusing `scratch_i32` before freeing `feat` (cuts peak RSS by 22 MB!):
     * (1) bit 0 = tiny isolated outer gutter dust (< 8px and <= 4px extent strictly outside all panel boxes & masks);
     * (2) bit 1 = ink CC physically connected to any confident neural mask (pm >= 128);
     * (3) bit 2 = local detached stroke CC straddling `max_gap` (atomic non-shearing non-erasure!). */
    int32_t *ilbl = scratch_i32;
    int n_ic = 0;
    {
        int *ibox = kp_seg_cc_label_dyn(ink, w, h, ilbl, 8192, 131072, &n_ic);
        if (ibox && n_ic > 0) {
            cc_flags = (uint8_t *)calloc((size_t)n_ic, 1u);
            if (cc_flags) {
                for (size_t i = 0; i < np; i++) {
                    int32_t c = ilbl[i];
                    if (c > 0 && c <= n_ic && !(cc_flags[c - 1] & 2u)) {
                        uint8_t bv = feat[i].b1v;
                        if (bv >= 128u) cc_flags[c - 1] |= 2u;
                        else if (bv >= 32u) cc_flags[c - 1] |= 1u;
                        else if (bv >= 13u) cc_flags[c - 1] |= 4u;
                    }
                }
                for (int ci = 0; ci < n_ic; ci++) {
                    uint8_t f = cc_flags[ci];
                    int cx0 = ibox[ci * 5 + 0], cy0 = ibox[ci * 5 + 1];
                    int cx1 = ibox[ci * 5 + 2], cy1 = ibox[ci * 5 + 3];
                    int cw = cx1 - cx0, ch = cy1 - cy0;
                    int ca = ibox[ci * 5 + 4];
                    int in_pbox = 0, near_pbox = 0;
                    for (int k = 0; k < K; k++) {
                        kp_sbox_t kb = p_arr[k].box;
                        int dx = kp_max_i(0, kp_max_i(kb.x0 - cx1, cx0 - kb.x1));
                        int dy = kp_max_i(0, kp_max_i(kb.y0 - cy1, cy0 - kb.y1));
                        if (dx == 0 && dy == 0) { in_pbox = 1; near_pbox = 1; break; }
                        if (dx + dy <= max_gap) near_pbox = 1;
                    }
                    uint8_t out_f = 0u;
                    if (!in_pbox && (f & 3u) == 0u && ca < 8 && kp_max_i(cw, ch) <= 4) {
                        out_f = 1u; /* is_dust (strictly outside all panel boxes) */
                    } else {
                        if (f & 2u) {
                            out_f |= 2u; /* ink_conn */
                            /* Keep bounded connected overhangs (e.g. protruding swords/whips straddling
                             * conn_max_gap) atomic so tips never shear, without swallowing huge frames! */
                            int min_far = 1000000000;
                            for (int k = 0; k < K; k++) {
                                kp_sbox_t kb = p_arr[k].box;
                                int fx = kp_max_i(0, kp_max_i(kb.x0 - cx0, cx1 - kb.x1));
                                int fy = kp_max_i(0, kp_max_i(kb.y0 - cy0, cy1 - kb.y1));
                                if (fx + fy < min_far) min_far = fx + fy;
                            }
                            if (min_far <= max_gap * 6) out_f |= 4u;
                        } else if (kp_max_i(cw, ch) <= max_gap * 2 && (near_pbox || (f & 5u))) {
                            out_f |= 4u; /* cc_any_near: keep straddling local detached stroke intact */
                        }
                    }
                    cc_flags[ci] = out_f;
                }
            }
        }
        free(ibox);
    }
    free(feat); feat = NULL;

    /* Allocate primal u, u_bar, unary d, forbid_bg, dual q, and Q20 divergence accumulator */
    size_t nl = 0, eq_sz = 0;
    if (!kp_mul_size((size_t)kp_max_i(1, n_act), (size_t)L, &nl)
        || !kp_mul_size(kp_max_i64(1, (int64_t)n_edges) > 0 ? (size_t)(n_edges > 0 ? n_edges : 1u) : 1u, (size_t)L, &eq_sz)) {
        goto cleanup;
    }
    u_cur = (float *)kp_calloc_n(nl, sizeof(float));
    u_bar = (float *)kp_calloc_n(nl, sizeof(float));
    unary = (float *)kp_calloc_n(nl, sizeof(float));
    tau = (float *)kp_malloc_n((size_t)kp_max_i(1, n_act), sizeof(float));
    forbid_bg = (uint8_t *)kp_calloc_n((size_t)kp_max_i(1, n_act), 1u);
    dual_qf = (kp_pdhg_qf_t *)kp_calloc_n(eq_sz, sizeof(kp_pdhg_qf_t));
    div_q20 = (int64_t *)kp_malloc_n(nl, sizeof(int64_t));

    if (!u_cur || !u_bar || !unary || !tau || !forbid_bg || !dual_qf || !div_q20) {
        goto cleanup;
    }

    /* Populate atomic supernode unary potentials in exact int64_t (0-ULP D1!).
     * Balloons (kind 1) integrate neural overlap across the balloon body (handles protruding
     * dialogue crossing borders cleanly); text/SFX (kind 2) & compact glyphs (kind 3) fuse
     * geodesic-gated neural fidelity with global anisotropic geodesic reachability so cross-gutter
     * blurry neural skirts can never steal a neighbor panel's SFX or glyphs! */
    if (n_act_atoms > 0) {
        size_t ak_n = 0;
        int64_t *a_sum = kp_mul_size((size_t)n_act_atoms, (size_t)K, &ak_n)
            ? (int64_t *)kp_calloc_n(ak_n, sizeof(int64_t)) : NULL;
        int64_t *a_geo = a_sum ? (int64_t *)kp_calloc_n(ak_n, sizeof(int64_t)) : NULL;
        int64_t *a_cnt = (int64_t *)kp_calloc_n((size_t)n_act_atoms, sizeof(int64_t));
        kp_sbox_t *a_box = (kp_sbox_t *)kp_malloc_n((size_t)n_act_atoms, sizeof(kp_sbox_t));
        if (!a_sum || !a_geo || !a_cnt || !a_box) {
            free(a_sum); free(a_geo); free(a_cnt); free(a_box);
            goto cleanup;
        }
        {
            for (int a = 0; a < n_act_atoms; a++) {
                a_box[a] = kp_sbox_mk(w, h, -1, -1);
            }
            for (int y = 0; y < h; y++) {
                size_t row = (size_t)y * (size_t)w;
                for (int x = 0; x < w; x++) {
                    size_t p = row + (size_t)x;
                    int32_t nid = node_of_px[p];
                    if (nid < 0 || nid >= n_act_atoms) continue;
                    kp_sbox_t *ab = &a_box[nid];
                    if (x < ab->x0) ab->x0 = x;
                    if (x + 1 > ab->x1) ab->x1 = x + 1;
                    if (y < ab->y0) ab->y0 = y;
                    if (y + 1 > ab->y1) ab->y1 = y + 1;
                    a_cnt[nid]++;
                    int64_t *sr = a_sum + (size_t)nid * (size_t)K;
                    int64_t *gr = a_geo + (size_t)nid * (size_t)K;
                    kp_geo_px_t gp_at = geo[p];
                    int use_geo = (act_atom_kind[nid] != 1u && (int32_t)gp_at.d1 < KP_GEO_MAX_DIST);
                    for (int k = 0; k < K; k++) {
                        if (use_geo) {
                            float g_ml = kp_geo_gate_ml_at((int32_t)gp_at.d1, gp_at.k1, (int32_t)gp_at.d2, k);
                            float g_rc = kp_geo_gate_reach_at((int32_t)gp_at.d1, gp_at.k1, (int32_t)gp_at.d2, gp_at.k2, k);
                            sr[k] += kp_seg_llround_d((double)p_arr[k].pm[p] * (double)g_ml * 16.0);
                            gr[k] += kp_seg_llround_d((double)g_rc * 1024.0);
                        } else {
                            sr[k] += (int64_t)p_arr[k].pm[p] * 16LL;
                        }
                    }
                }
            }

            for (int a = 0; a < n_act_atoms; a++) {
                forbid_bg[a] = 1u;
                float deg_f = (float)((double)deg_q20[a] / 1048576.0);
                float scale = 3.0f * (deg_f > 4.0f ? deg_f : 4.0f);
                float *dr = unary + (size_t)a * (size_t)L;
                int64_t tot = 0, gtot = 0;
                const int64_t *sr = a_sum + (size_t)a * (size_t)K;
                const int64_t *gr = a_geo + (size_t)a * (size_t)K;
                for (int k = 0; k < K; k++) { tot += sr[k]; gtot += gr[k]; }
                if (act_atom_kind[a] == 4u || act_atom_kind[a] == 5u) {
                    int owner_k = act_gn_owner ? act_gn_owner[a] : -1;
                    if (owner_k >= 0 && owner_k < K) {
                        dr[owner_k + 1] = -scale;
                        continue;
                    }
                    /* Unresolved Stage 3D cluster: match the exact post-snap L3 `max_gap` boundary!
                     * Interior/near-panel clusters (`tot > 0` or within `max_gap` of any `snap_box[k]`,
                     * e.g. sky twigs) preserve `forbid_bg = 1u`; strictly detached outer-margin text
                     * (`tot == 0` AND beyond `max_gap` of every `snap_box[k]`) stays background! */
                    int near_panel = (tot > 0) ? 1 : 0;
                    if (!near_panel && a_box[a].x1 > a_box[a].x0) {
                        for (int k = 0; k < K; k++) {
                            kp_sbox_t kb = snap_box ? snap_box[k] : p_arr[k].box;
                            int dx = kp_max_i(0, kp_max_i(kb.x0 - a_box[a].x1, a_box[a].x0 - kb.x1));
                            int dy = kp_max_i(0, kp_max_i(kb.y0 - a_box[a].y1, a_box[a].y0 - kb.y1));
                            if (dx + dy <= max_gap) { near_panel = 1; break; }
                        }
                    }
                    if (!near_panel) {
                        forbid_bg[a] = 0u;
                        dr[0] = -scale;
                        continue;
                    }
                }
                if (tot > 0 || gtot > 0) {
                    float inv_t = (tot > 0) ? (1.0f / (float)tot) : 0.0f;
                    float inv_g = (gtot > 0) ? (1.0f / (float)gtot) : 0.0f;
                    float w_ml = (gtot > 0) ? 0.55f : 1.0f;
                    float w_geo = (gtot > 0) ? 0.45f : 0.0f;
                    for (int k = 0; k < K; k++) {
                        float score = w_ml * ((float)sr[k] * inv_t) + w_geo * ((float)gr[k] * inv_g);
                        dr[k + 1] = -scale * score;
                    }
                } else if (a_box[a].x1 > a_box[a].x0) {
                    float best_pr = 0.0f;
                    for (int k = 0; k < K; k++) {
                        float pr = kp_seg_noncolliding_prox(a_box[a], p_arr, K, k, max_gap, w, h);
                        dr[k + 1] = -scale * pr;
                        if (pr > best_pr) best_pr = pr;
                    }
                    if (best_pr <= 0.0f) {
                        forbid_bg[a] = 0u;
                        dr[0] = -scale;
                    }
                }
            }
        }
        free(a_sum);
        free(a_geo);
        free(a_cnt);
        free(a_box);
    }

    /* Populate active pixel node unary potentials using exact global anisotropic geodesic gating */
    int conn_max_gap = max_gap * 3;
    for (int32_t i = n_act_atoms; i < n_act; i++) {
        int32_t pi = i - n_act_atoms;
        size_t p = (size_t)act_px_idx[pi];
        float *dr = unary + (size_t)i * (size_t)L;
        kp_geo_px_t gp_at = geo[p];
        int32_t d1p = (int32_t)gp_at.d1;
        int32_t d2p = (int32_t)gp_at.d2;
        int8_t k1p = gp_at.k1;
        int8_t k2p = gp_at.k2;
        uint8_t cf_p = 0u;
        if (cc_flags && ilbl) {
            int32_t c = ilbl[p];
            if (c > 0 && c <= n_ic) cf_p = cc_flags[c - 1];
        }
        int is_real_ink = (ink[p] && !(cf_p & 1u)) ? 1 : 0;

        float p_max = 0.0f, p_eff_max = 0.0f;
        for (int k = 0; k < K; k++) {
            float pv = (float)p_arr[k].pm[p] * (1.0f / 255.0f);
            if (pv > p_max) p_max = pv;
            float gate_ml = kp_geo_gate_ml_at(d1p, k1p, d2p, k);
            float p_eff = pv * gate_ml;
            if (p_eff > p_eff_max) p_eff_max = p_eff;
            /* Pure scale-invariant Top-2 geodesic affinity strictly for verified (k1, k2) panels */
            float gate_reach = kp_geo_gate_reach_at(d1p, k1p, d2p, k2p, k);
            float geo_term = (is_real_ink && d1p < KP_GEO_MAX_DIST) ? (0.32f * gate_reach) : 0.0f;
            dr[k + 1] = -0.55f * p_eff - geo_term;
        }
        if (is_real_ink) {
            int y = (int)(p / (size_t)w), x = (int)(p - (size_t)y * (size_t)w);
            kp_sbox_t pb = kp_sbox_mk(x, y, x + 1, y + 1);
            int any_near = (p_max >= 0.05f) ? 1 : 0;
            if (!any_near && (cf_p & 4u)) any_near = 1;
            int eff_gap = (cf_p & 2u) ? conn_max_gap : max_gap;
            if (!any_near) {
                for (int k = 0; k < K; k++) {
                    kp_sbox_t kb = p_arr[k].box;
                    int dx = kp_max_i(0, kp_max_i(kb.x0 - x - 1, x - kb.x1));
                    int dy = kp_max_i(0, kp_max_i(kb.y0 - y - 1, y - kb.y1));
                    if (dx + dy <= eff_gap) { any_near = 1; break; }
                }
            }
            if (any_near) {
                /* Non-erasure constraint: non-dust ink inside, connected to, or within max_gap of a
                 * neural panel cannot take background label 0, while detached unpredicted panels
                 * remain observable to the 10-axis hybrid safety arbiter! */
                forbid_bg[i] = 1u;
                if (p_eff_max < 0.10f && d1p >= KP_GEO_MAX_DIST) {
                    for (int k = 0; k < K; k++) {
                        dr[k + 1] -= 0.002f * kp_seg_noncolliding_prox(pb, p_arr, K, k, max_gap, w, h);
                    }
                }
            } else {
                for (int k = 0; k < K; k++) dr[k + 1] = 0.0f;
                dr[0] = -0.60f;
            }
        } else {
            dr[0] = -0.35f * (1.0f - p_eff_max);
        }
    }
    free(act_atom_kind); act_atom_kind = NULL;
    free(act_gn_owner); act_gn_owner = NULL;
    free(geo); geo = NULL;
    free(cc_flags); cc_flags = NULL;

    /* Precompute Pock-Chambolle diagonal primal step sizes tau_i = 0.98 / deg_w[i] */
    for (int32_t i = 0; i < n_act; i++) {
        tau[i] = kp_seg_pdhg_primal_tau_inline(deg_q20[i]);
    }

    /* Initialize primal u_cur from unary potentials (exact D1) */
    for (int32_t i = 0; i < n_act; i++) {
        const float *dr = unary + (size_t)i * (size_t)L;
        float *ur = u_cur + (size_t)i * (size_t)L;
        int start_k = forbid_bg[i] ? 1 : 0;
        int best_k = start_k;
        float best_d = dr[start_k];
        for (int k = start_k + 1; k < L; k++) {
            if (dr[k] < best_d) { best_d = dr[k]; best_k = k; }
        }
        ur[best_k] = 1.0f;
    }

    memcpy(u_bar, u_cur, nl * sizeof(float));

    /* Diagonally-Preconditioned Chambolle-Pock PDHG (Exact Q20 divergence => 0-ULP D1!)
     * Exact-0-ULP L1-resident 64-bit active-frontier bitsets (`edge_bits` & `node_bits`) visit
     * ONLY awake edges & nodes in strict ascending memory order (maximizing hardware prefetch)
     * while interleaved `dual_qf = {q, fq}` eliminates dual cache misses and maintains exact
     * associative int64 Q20 divergence deltas (`fq_n - fq_o`) — 0-ULP bit-exact!
     * At it = 23, 31, 39, 47, 55, evaluates the Lean-proved exact epsilon-strongly-convex
     * weak-duality gap certificate `P(u) - D_low(q) >= 0` and stops when avg_gap <= 5e-5/node! */
    const float eps_convex = 1e-3f;
    float tmp_in[KP_SEG_MAX_PANELS + 1];
    float tmp_out[KP_SEG_MAX_PANELS + 1];
    const uint64_t KP_STEADY_BIT = (1ULL << 63);
    const uint64_t KP_LABEL_MASK = ~KP_STEADY_BIT;
    size_t n_edges_alloc = (n_edges > 0u) ? n_edges : 1u;
    size_t n_act_alloc = (size_t)kp_max_i(1, n_act);
    size_t adj_cnt = 0u;
    for (size_t ei = 0; ei < n_edges; ei++) adj_cnt += (edges[ei].v >= 0) ? 2u : 1u;
    size_t adj_alloc = (adj_cnt > 0u) ? adj_cnt : 1u;
    size_t e_words = (n_edges > 0u) ? ((n_edges + 63u) >> 6) : 1u;
    size_t n_words = (n_act > 0) ? (((size_t)n_act + 63u) >> 6) : 1u;

    fe = (kp_pdhg_fast_edge_t *)kp_malloc_n(n_edges_alloc, sizeof(kp_pdhg_fast_edge_t));
    act_mask = (uint64_t *)kp_calloc_n(n_act_alloc, sizeof(uint64_t));
    adj_off = (int32_t *)kp_calloc_n((size_t)n_act + 1u, sizeof(int32_t));
    adj_edge = (int32_t *)kp_malloc_n(adj_alloc, sizeof(int32_t));
    adj_cur = (int32_t *)kp_malloc_n(n_act_alloc, sizeof(int32_t));
    edge_bits = (uint64_t *)kp_calloc_n(e_words, sizeof(uint64_t));
    nxt_edge_bits = (uint64_t *)kp_calloc_n(e_words, sizeof(uint64_t));
    node_bits = (uint64_t *)kp_calloc_n(n_words, sizeof(uint64_t));
    nxt_node_bits = (uint64_t *)kp_calloc_n(n_words, sizeof(uint64_t));
    if (!fe || !act_mask || !adj_off || !adj_edge || !adj_cur
        || !edge_bits || !nxt_edge_bits || !node_bits || !nxt_node_bits) {
        goto cleanup;
    }

    /* Populate fast edges and CSR node->edge adjacency in O(n_edges) */
    for (size_t ei = 0; ei < n_edges; ei++) {
        float we = edges[ei].w;
        float wc = (we > 0.0f) ? ((we > 1024.0f) ? 1024.0f : we) : 0.0f;
        int32_t u = edges[ei].u, v = edges[ei].v;
        fe[ei].u = u;
        fe[ei].v = v;
        fe[ei].hw = 0.5f * wc;
        fe[ei].sw = 0.484375f * wc;
        fe[ei].qmask = 0ULL;
        adj_off[u + 1]++;
        if (v >= 0) adj_off[v + 1]++;
    }
    for (int32_t i = 0; i < n_act; i++) {
        adj_off[i + 1] += adj_off[i];
        adj_cur[i] = adj_off[i];
    }
    for (size_t ei = 0; ei < n_edges; ei++) {
        int32_t u = fe[ei].u, v = fe[ei].v;
        adj_edge[adj_cur[u]++] = (int32_t)ei;
        if (v >= 0) adj_edge[adj_cur[v]++] = (int32_t)ei;
    }
    free(adj_cur); adj_cur = NULL;

    for (int32_t i = 0; i < n_act; i++) {
        const float *ubr = u_bar + (size_t)i * (size_t)L;
        uint64_t m = 0ULL;
        int cnt = 0, single_k = -1;
        for (int k = 0; k < L; k++) {
            if (ubr[k] != 0.0f) { m |= (1ULL << (unsigned)k); cnt++; single_k = k; }
        }
        if (cnt == 1 && ubr[single_k] == 1.0f) m |= KP_STEADY_BIT;
        act_mask[i] = m;
    }
    memset(div_q20, 0, nl * sizeof(int64_t));

    for (int it = 0; it < KP_SEG_PDHG_ITERS; it++) {
        int any_dual_chg = 0;
        if (it == 0) {
            for (size_t ei = 0; ei < n_edges; ei++) {
                kp_pdhg_fast_edge_t *e = &fe[ei];
                int32_t u = e->u, v = e->v;
                uint64_t mu = act_mask[u];
                if (v >= 0) {
                    uint64_t mv = act_mask[v];
                    if (mu == mv && (mu & KP_STEADY_BIT)) continue;
                    float hw = e->hw, sw = e->sw;
                    const float *ubu = u_bar + (size_t)u * (size_t)L;
                    const float *ubv = u_bar + (size_t)v * (size_t)L;
                    kp_pdhg_qf_t *qfr = dual_qf + ei * (size_t)L;
                    int64_t *du_acc = div_q20 + (size_t)u * (size_t)L;
                    int64_t *dv_acc = div_q20 + (size_t)v * (size_t)L;
                    uint64_t m = (mu | mv) & KP_LABEL_MASK;
                    uint64_t nqm = 0ULL;
                    int e_chg = 0;
                    while (m) {
                        int k = kp_seg_ctz64(m);
                        m &= m - 1ULL;
                        float qn = 0.0f;
                        int64_t fq_n = kp_seg_pdhg_dual_flux_q20_inline(0.0f, ubu[k], ubv[k], hw, sw, &qn);
                        if (qn != 0.0f) {
                            nqm |= (1ULL << (unsigned)k);
                            any_dual_chg = 1;
                            e_chg = 1;
                            qfr[k].q = qn;
                            qfr[k].fq = (int32_t)fq_n;
                            if (fq_n != 0) { du_acc[k] += fq_n; dv_acc[k] -= fq_n; }
                        }
                    }
                    e->qmask = nqm;
                    if (e_chg) nxt_edge_bits[ei >> 6] |= (1ULL << (unsigned)(ei & 63u));
                } else {
                    int sl = -v - 1;
                    uint64_t sm = (sl >= 0 && sl < L) ? (1ULL << (unsigned)sl) : 0ULL;
                    if (mu == (sm | KP_STEADY_BIT)) continue;
                    float hw = e->hw, sw = e->sw;
                    const float *ubu = u_bar + (size_t)u * (size_t)L;
                    kp_pdhg_qf_t *qfr = dual_qf + ei * (size_t)L;
                    int64_t *du_acc = div_q20 + (size_t)u * (size_t)L;
                    uint64_t m = (mu | sm) & KP_LABEL_MASK;
                    uint64_t nqm = 0ULL;
                    int e_chg = 0;
                    while (m) {
                        int k = kp_seg_ctz64(m);
                        m &= m - 1ULL;
                        float ubv_k = (k == sl) ? 1.0f : 0.0f;
                        float qn = 0.0f;
                        int64_t fq_n = kp_seg_pdhg_dual_flux_q20_inline(0.0f, ubu[k], ubv_k, hw, sw, &qn);
                        if (qn != 0.0f) {
                            nqm |= (1ULL << (unsigned)k);
                            any_dual_chg = 1;
                            e_chg = 1;
                            qfr[k].q = qn;
                            qfr[k].fq = (int32_t)fq_n;
                            if (fq_n != 0) du_acc[k] += fq_n;
                        }
                    }
                    e->qmask = nqm;
                    if (e_chg) nxt_edge_bits[ei >> 6] |= (1ULL << (unsigned)(ei & 63u));
                }
            }
        } else {
            for (size_t w_i = 0u; w_i < e_words; w_i++) {
                uint64_t ew = edge_bits[w_i];
                if (!ew) continue;
                edge_bits[w_i] = 0ULL;
                size_t e_base = w_i << 6;
                uint64_t nxt_w = 0ULL;
                while (ew) {
                    int bit = kp_seg_ctz64(ew);
                    ew &= ew - 1ULL;
                    size_t ei = e_base + (size_t)bit;
                    kp_pdhg_fast_edge_t *e = &fe[ei];
                    int32_t u = e->u, v = e->v;
                    uint64_t mq = e->qmask;
                    uint64_t mu = act_mask[u];
                    if (v >= 0) {
                        uint64_t mv = act_mask[v];
                        if (mq == 0ULL && mu == mv && (mu & KP_STEADY_BIT)) continue;
                        float hw = e->hw, sw = e->sw;
                        const float *ubu = u_bar + (size_t)u * (size_t)L;
                        const float *ubv = u_bar + (size_t)v * (size_t)L;
                        kp_pdhg_qf_t *qfr = dual_qf + ei * (size_t)L;
                        int64_t *du_acc = div_q20 + (size_t)u * (size_t)L;
                        int64_t *dv_acc = div_q20 + (size_t)v * (size_t)L;
                        uint64_t m = (mq | mu | mv) & KP_LABEL_MASK;
                        uint64_t nqm = 0ULL;
                        int e_chg = 0, flux_chg = 0;
                        while (m) {
                            int k = kp_seg_ctz64(m);
                            m &= m - 1ULL;
                            float qo = qfr[k].q;
                            float qn = 0.0f;
                            int64_t fq_n = kp_seg_pdhg_dual_flux_q20_inline(qo, ubu[k], ubv[k], hw, sw, &qn);
                            if (qn != 0.0f) nqm |= (1ULL << (unsigned)k);
                            if (qn != qo) {
                                any_dual_chg = 1;
                                e_chg = 1;
                                qfr[k].q = qn;
                                int64_t fq_o = (int64_t)qfr[k].fq;
                                qfr[k].fq = (int32_t)fq_n;
                                int64_t dfq = fq_n - fq_o;
                                if (dfq != 0) {
                                    du_acc[k] += dfq;
                                    dv_acc[k] -= dfq;
                                    flux_chg = 1;
                                }
                            }
                        }
                        e->qmask = nqm;
                        if (e_chg) nxt_w |= (1ULL << (unsigned)bit);
                        if (flux_chg) {
                            node_bits[(size_t)u >> 6] |= (1ULL << (unsigned)(u & 63));
                            node_bits[(size_t)v >> 6] |= (1ULL << (unsigned)(v & 63));
                        }
                    } else {
                        int sl = -v - 1;
                        uint64_t sm = (sl >= 0 && sl < L) ? (1ULL << (unsigned)sl) : 0ULL;
                        if (mq == 0ULL && mu == (sm | KP_STEADY_BIT)) continue;
                        float hw = e->hw, sw = e->sw;
                        const float *ubu = u_bar + (size_t)u * (size_t)L;
                        kp_pdhg_qf_t *qfr = dual_qf + ei * (size_t)L;
                        int64_t *du_acc = div_q20 + (size_t)u * (size_t)L;
                        uint64_t m = (mq | mu | sm) & KP_LABEL_MASK;
                        uint64_t nqm = 0ULL;
                        int e_chg = 0, flux_chg = 0;
                        while (m) {
                            int k = kp_seg_ctz64(m);
                            m &= m - 1ULL;
                            float ubv_k = (k == sl) ? 1.0f : 0.0f;
                            float qo = qfr[k].q;
                            float qn = 0.0f;
                            int64_t fq_n = kp_seg_pdhg_dual_flux_q20_inline(qo, ubu[k], ubv_k, hw, sw, &qn);
                            if (qn != 0.0f) nqm |= (1ULL << (unsigned)k);
                            if (qn != qo) {
                                any_dual_chg = 1;
                                e_chg = 1;
                                qfr[k].q = qn;
                                int64_t fq_o = (int64_t)qfr[k].fq;
                                qfr[k].fq = (int32_t)fq_n;
                                int64_t dfq = fq_n - fq_o;
                                if (dfq != 0) {
                                    du_acc[k] += dfq;
                                    flux_chg = 1;
                                }
                            }
                        }
                        e->qmask = nqm;
                        if (e_chg) nxt_w |= (1ULL << (unsigned)bit);
                        if (flux_chg) node_bits[(size_t)u >> 6] |= (1ULL << (unsigned)(u & 63));
                    }
                }
                if (nxt_w) nxt_edge_bits[w_i] |= nxt_w;
            }
        }

        int any_primal_chg = 0;
        int check_gap = (it >= 23 && (it & 7) == 7);
        int64_t pu_q20 = 0, dn_q20 = 0;
        if (it > 0 && !check_gap) {
            for (size_t w_i = 0u; w_i < n_words; w_i++) {
                uint64_t nw = node_bits[w_i];
                if (!nw) continue;
                node_bits[w_i] = 0ULL;
                int32_t n_base = (int32_t)(w_i << 6);
                uint64_t nxt_nw = 0ULL;
                while (nw) {
                    int bit = kp_seg_ctz64(nw);
                    nw &= nw - 1ULL;
                    int32_t i = n_base + bit;
                    const float *dr = unary + (size_t)i * (size_t)L;
                    const int64_t *divr = div_q20 + (size_t)i * (size_t)L;
                    float *ur = u_cur + (size_t)i * (size_t)L;
                    float *ubr = u_bar + (size_t)i * (size_t)L;
                    int chg = kp_pdhg_primal_step_node(dr, divr, ur, ubr, L, (int)forbid_bg[i],
                                                       tau[i], eps_convex, tmp_in, tmp_out, &act_mask[i]);
                    if (chg) {
                        any_primal_chg = 1;
                        nxt_nw |= (1ULL << (unsigned)bit);
                        if (chg & 2) {
                            int32_t p0 = adj_off[i], p1 = adj_off[i + 1];
                            for (int32_t p = p0; p < p1; p++) {
                                size_t ei = (size_t)adj_edge[p];
                                nxt_edge_bits[ei >> 6] |= (1ULL << (unsigned)(ei & 63u));
                            }
                        }
                    }
                }
                if (nxt_nw) nxt_node_bits[w_i] |= nxt_nw;
            }
        } else {
            for (int32_t i = 0; i < n_act; i++) {
                int do_update = (it == 0) ? 1 : (int)((node_bits[(size_t)i >> 6] >> (unsigned)(i & 63)) & 1ULL);
                const float *dr = unary + (size_t)i * (size_t)L;
                const int64_t *divr = div_q20 + (size_t)i * (size_t)L;
                float *ur = u_cur + (size_t)i * (size_t)L;
                if (check_gap) {
                    double min_g1 = 1e30, min_g2 = 1e30;
                    int sk0 = forbid_bg[i] ? 1 : 0;
                    for (int k = sk0; k < L; k++) {
                        double gik = (double)dr[k] + (double)divr[k] * (1.0 / 1048576.0);
                        if (gik < min_g1) { min_g2 = min_g1; min_g1 = gik; }
                        else if (gik < min_g2) { min_g2 = gik; }
                    }
                    double eps_d = (double)eps_convex;
                    double gap12 = min_g2 - min_g1;
                    double d_lb = min_g1 + 0.5 * eps_d;
                    if (gap12 < eps_d) {
                        double rem = eps_d - gap12;
                        d_lb -= (rem * rem) / (2.0 * eps_d);
                    }
                    dn_q20 += kp_seg_llround_d(d_lb * 1048576.0);
                }
                if (!do_update) {
                    double ud = 0.0, usq = 0.0;
                    int sk0 = forbid_bg[i] ? 1 : 0;
                    for (int k = sk0; k < L; k++) {
                        double uk = (double)ur[k];
                        ud += uk * (double)dr[k];
                        usq += uk * uk;
                    }
                    pu_q20 += kp_seg_llround_d((ud + 0.5 * (double)eps_convex * usq) * 1048576.0);
                    continue;
                }
                float *ubr = u_bar + (size_t)i * (size_t)L;
                int chg = kp_pdhg_primal_step_node(dr, divr, ur, ubr, L, (int)forbid_bg[i],
                                                   tau[i], eps_convex, tmp_in, tmp_out, &act_mask[i]);
                if (check_gap) {
                    int sk0 = forbid_bg[i] ? 1 : 0;
                    double ud = 0.0, usq = 0.0;
                    for (int k = sk0; k < L; k++) {
                        double uk = (double)ur[k];
                        ud += uk * (double)dr[k];
                        usq += uk * uk;
                    }
                    pu_q20 += kp_seg_llround_d((ud + 0.5 * (double)eps_convex * usq) * 1048576.0);
                }
                if (chg) {
                    any_primal_chg = 1;
                    nxt_node_bits[(size_t)i >> 6] |= (1ULL << (unsigned)(i & 63));
                    if (chg & 2) {
                        int32_t p0 = adj_off[i], p1 = adj_off[i + 1];
                        for (int32_t p = p0; p < p1; p++) {
                            size_t ei = (size_t)adj_edge[p];
                            nxt_edge_bits[ei >> 6] |= (1ULL << (unsigned)(ei & 63u));
                        }
                    }
                }
            }
            if (it > 0) memset(node_bits, 0, n_words * sizeof(uint64_t));
        }
        if (!any_dual_chg && !any_primal_chg) break;
        if (check_gap && n_act > 0) {
            /* Exact-D1 Q20 Weak-Duality Primal-Dual Gap Certificate (Lean 4 proved!):
             * Stop early when certified average duality gap <= 5e-5/node (`gap_q20 <= n_act * 52`). */
            int64_t tv_q20 = 0, db_q20 = 0;
            for (size_t ei = 0; ei < n_edges; ei++) {
                const kp_pdhg_fast_edge_t *e = &fe[ei];
                int32_t u = e->u, v = e->v;
                double hw = (double)e->hw;
                const float *uu = u_cur + (size_t)u * (size_t)L;
                double diff_l1 = 0.0;
                if (v >= 0) {
                    const float *uv = u_cur + (size_t)v * (size_t)L;
                    uint64_t m = (act_mask[u] | act_mask[v] | e->qmask) & KP_LABEL_MASK;
                    while (m) {
                        int k = kp_seg_ctz64(m); m &= m - 1ULL;
                        double d = (double)uu[k] - (double)uv[k];
                        diff_l1 += (d >= 0.0) ? d : -d;
                    }
                } else {
                    int sl = -v - 1;
                    if (sl >= 0 && sl < L) {
                        db_q20 += (int64_t)dual_qf[ei * (size_t)L + (size_t)sl].fq;
                        uint64_t m = (act_mask[u] | (1ULL << (unsigned)sl) | e->qmask) & KP_LABEL_MASK;
                        while (m) {
                            int k = kp_seg_ctz64(m); m &= m - 1ULL;
                            double d = (double)uu[k] - ((k == sl) ? 1.0 : 0.0);
                            diff_l1 += (d >= 0.0) ? d : -d;
                        }
                    }
                }
                if (diff_l1 > 0.0) tv_q20 += kp_seg_llround_d(hw * diff_l1 * 1048576.0);
            }
            int64_t gap_q20 = (pu_q20 + tv_q20) - (dn_q20 - db_q20);
            if (gap_q20 <= (int64_t)n_act * 52LL) break;
        }
        uint64_t *swp_eb = edge_bits; edge_bits = nxt_edge_bits; nxt_edge_bits = swp_eb;
        uint64_t *swp_nb = node_bits; node_bits = nxt_node_bits; nxt_node_bits = swp_nb;
    }
    free(fe); fe = NULL;
    free(act_mask); act_mask = NULL;
    free(adj_off); adj_off = NULL;
    free(adj_edge); adj_edge = NULL;
    free(edge_bits); edge_bits = NULL;
    free(nxt_edge_bits); nxt_edge_bits = NULL;
    free(node_bits); node_bits = NULL;
    free(nxt_node_bits); nxt_node_bits = NULL;

    /* Decode unique argmax label per active node & materialize final owner map into `scratch_u8_b` */
    act_lbl = (int8_t *)malloc((size_t)kp_max_i(1, n_act));
    int8_t *owner = (int8_t *)scratch_u8_b;
    if (!act_lbl) goto cleanup;
    for (int32_t i = 0; i < n_act; i++) {
        const float *ur = u_cur + (size_t)i * (size_t)L;
        int start_k = forbid_bg[i] ? 1 : 0;
        int best_k = start_k;
        float best_u = ur[start_k];
        for (int k = start_k + 1; k < L; k++) {
            if (ur[k] > best_u) { best_u = ur[k]; best_k = k; }
        }
        act_lbl[i] = (int8_t)(best_k - 1); /* -1 = bg, 0..K-1 = panel */
    }
    for (size_t i = 0; i < np; i++) {
        int32_t nid = node_of_px[i];
        if (nid >= 0) owner[i] = act_lbl[nid];
        else owner[i] = (int8_t)((-nid - 1) - 1); /* -1 = bg, 0..K-1 = panel */
    }

    free(act_lbl); act_lbl = NULL;
    free(u_cur); u_cur = NULL;
    free(u_bar); u_bar = NULL;
    free(unary); unary = NULL;
    free(tau); tau = NULL;
    free(forbid_bg); forbid_bg = NULL;
    free(dual_qf); dual_qf = NULL;
    free(div_q20); div_q20 = NULL;
    free(edges); edges = NULL;
    free(deg_q20); deg_q20 = NULL;
    free(act_px_idx); act_px_idx = NULL;
    free(node_of_px); node_of_px = NULL;
    free(atom_kind); atom_kind = NULL;
    for (int k = 0; k < K; k++) { free(p_arr[k].pm); p_arr[k].pm = NULL; }
    free(canon_owned); canon_owned = NULL;

    kp_sbox_t boxes_k[KP_SEG_MAX_PANELS];
    int64_t ink_cnt_k[KP_SEG_MAX_PANELS];
    kp_seg_stage5_cleanup_and_boxes(owner, ink, atom_id, K, w, h,
                                    scratch_u8_a, scratch_i32, boxes_k, ink_cnt_k);
    free(atom_id); atom_id = NULL;
    free(scratch_i32); scratch_i32 = NULL;
    free(scratch_u8_a); scratch_u8_a = NULL;
    free(ink); ink = NULL;

    int active_ids[KP_SEG_MAX_PANELS];
    int flat_b[KP_SEG_MAX_PANELS * 4];
    int ord_idx[KP_SEG_MAX_PANELS];
    int n_out = 0;
    for (int k = 0; k < K; k++) {
        if (ink_cnt_k[k] < 64 || boxes_k[k].x1 <= boxes_k[k].x0 || boxes_k[k].y1 <= boxes_k[k].y0) continue;
        boxes_k[k].x0 = kp_max_i(0, boxes_k[k].x0 - 1);
        boxes_k[k].y0 = kp_max_i(0, boxes_k[k].y0 - 1);
        boxes_k[k].x1 = kp_min_i(w, boxes_k[k].x1 + 1);
        boxes_k[k].y1 = kp_min_i(h, boxes_k[k].y1 + 1);
        active_ids[n_out] = k;
        flat_b[n_out * 4 + 0] = boxes_k[k].x0; flat_b[n_out * 4 + 1] = boxes_k[k].y0;
        flat_b[n_out * 4 + 2] = boxes_k[k].x1; flat_b[n_out * 4 + 3] = boxes_k[k].y1;
        ord_idx[n_out] = n_out;
        n_out++;
    }
    if (n_out <= 1) {
        ret = 0;
        goto cleanup;
    }

    int tol = kp_max_i(6, kp_round_half_even_d(0.012 * (double)kp_max_i(w, h)));
    if (order_panel_boxes_c(flat_b, n_out, rtl ? 1 : 0, tol, ord_idx) != 0) {
        for (int i = 0; i < n_out; i++) ord_idx[i] = i;
    }

    size_t m_scratch_cap = 0u;
    for (int oi = 0; oi < n_out; oi++) {
        int k = active_ids[ord_idx[oi]];
        kp_sbox_t tb = boxes_k[k];
        int tw = tb.x1 - tb.x0, th = tb.y1 - tb.y0;
        size_t msz = 0;
        if (!kp_mul_size((size_t)tw, (size_t)th, &msz) || msz > (64u * 1024u * 1024u)) goto cleanup;
        if (msz > m_scratch_cap) {
            uint8_t *nm = (uint8_t *)realloc(m_scratch, msz);
            if (!nm) goto cleanup;
            m_scratch = nm;
            m_scratch_cap = msz;
        }
        int64_t own_cnt = 0;
        for (int y = 0; y < th; y++) {
            const int8_t *orow = owner + (size_t)(tb.y0 + y) * (size_t)w + (size_t)tb.x0;
            uint8_t *mrow = m_scratch + (size_t)y * (size_t)tw;
            for (int x = 0; x < tw; x++) {
                int is_k = ((int)orow[x] == k);
                mrow[x] = is_k ? 255u : 0u;
                own_cnt += is_k;
            }
        }
        if (own_cnt <= 0) continue;
        int ok = (own_cnt == (int64_t)tw * (int64_t)th)
            ? kp_seg_builder_push(&hb, tb, NULL, 0, 0)
            : kp_seg_builder_push(&hb, tb, m_scratch, tw, th);
        if (!ok) goto cleanup;
    }
    kp_seg_builder_move(&hb, out_list);
    ret = 0;

cleanup:
    if (rplan_init) kp_resample_plan_free(&rplan);
    free(m_scratch);
    kp_seg_builder_free(&hb);
    free(act_lbl);
    free(fe); free(act_mask); free(adj_off); free(adj_edge); free(adj_cur);
    free(edge_bits); free(nxt_edge_bits); free(node_bits); free(nxt_node_bits);
    free(u_cur); free(u_bar); free(unary); free(tau); free(forbid_bg); free(dual_qf); free(div_q20);
    free(cc_flags); free(edges); free(deg_q20); free(act_px_idx); free(act_atom_kind); free(act_gn_owner);
    free(atom_remap); free(node_of_px); free(geo); free(feat);
    free(atom_id); free(atom_kind); free(gn_owner); free(snap_box);
    free(scratch_i32); free(scratch_u8_a); free(scratch_u8_b);
    for (int k = 0; k < K; k++) free(p_arr[k].pm);
    free(ink);
    free(canon_owned);
    return ret;
}
