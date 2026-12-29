/* =========================================================================
 * Komapress L3 Variational Segmentation Internal Header
 *
 * Shared private types, inline geometric predicates, and acyclic L3 internal
 * interfaces across:
 *   - L3a: src/kp_seg_atoms.c  (Meijster L2^2 EDT & Stage 3 atomic contraction)
 *   - L3b: src/kp_seg_walls.c  (Drawn frame-wall snapping & cavity completion)
 *   - L3c: src/kp_segment.c    (Geodesic + Incremental PDHG variational solver)
 * ========================================================================= */
#ifndef KOMAPRESS_SEG_INTERNAL_H
#define KOMAPRESS_SEG_INTERNAL_H

#include "kp_internal.h"

/* Freestanding deterministic exp(-x) for x >= 0 (no <math.h> dependency in wasm32/aarch64!).
 * Uses range reduction t = -x / 64 in [-0.3125, 0] with 6th-order Horner Taylor + 6 squarings:
 * relative accuracy < 5e-6 on [0, 12] (< 1.1e-5 on [0, 20)), NaN-safe, and bit-exact across IEEE-754 targets. */
static inline float kp_seg_exp_neg_f(float x) {
    if (!(x > 0.0f)) return (x == x) ? 1.0f : 0.0f;
    if (x >= 20.0f) return 0.0f;
    float t = -x * 0.015625f;
    float p = 1.0f + t * (1.0f + t * (0.5f + t * (0.16666667f + t * (0.041666668f
              + t * (0.0083333338f + t * 0.0013888889f)))));
    p *= p; p *= p; p *= p; p *= p; p *= p; p *= p;
    return p;
}

static inline int64_t kp_seg_llround_d(double v) {
    if (!(v == v)) return 0;
    if (v >= 9223372036854774784.0) return INT64_MAX;
    if (v <= -9223372036854774784.0) return INT64_MIN;
    double a = (v >= 0.0) ? v : -v;
    double f = kp_floor_d(a);
    int64_t r = (int64_t)f + (((a - f) >= 0.5) ? 1 : 0);
    return (v >= 0.0) ? r : -r;
}

enum {
    KP_SEG_MAX_PANELS = 32,
    KP_SEG_MAX_BALLOONS = 64,
    KP_SEG_MAX_TEXT = 128,
    KP_SEG_BAND_RAD = 14,
    KP_SEG_PDHG_ITERS = 64
};

typedef struct {
    int x0, y0, x1, y1;
} kp_sbox_t;

typedef struct {
    kp_sbox_t box;
    kp_sbox_t nz_box;
    int conf_q;
    int64_t area;
    uint8_t *pm; /* W * H uint8 neural probability */
} kp_spmask_t;

typedef struct {
    float dh;
    float dv;
    uint8_t g;
    uint8_t b1v;
    uint8_t b2v;
    uint8_t ink_b1k; /* bit 7 = ink (0/1), bits 0..5 = (b1k + 1) in [0..32] */
} kp_geo_feat_t;

static inline uint8_t kp_feat_ink(kp_geo_feat_t f) { return (uint8_t)(f.ink_b1k >> 7); }
static inline int8_t kp_feat_b1k(kp_geo_feat_t f) { return (int8_t)((int)(f.ink_b1k & 0x3Fu) - 1); }
static inline uint8_t kp_feat_pack(uint8_t ink_v, int8_t b1k_v) {
    return (uint8_t)(((ink_v ? 1u : 0u) << 7) | (unsigned)(b1k_v + 1));
}

typedef struct {
    kp_sbox_t box;
    int conf_q;
    uint8_t *bm; /* roi_w * roi_h binary mask */
} kp_sbmask_t;

typedef struct {
    kp_region_t *regs;
    int count;
    int cap;
    uint8_t *masks;
    int masks_len;
    int masks_cap;
} kp_seg_builder_t;

typedef struct {
    int32_t u;      /* active node index in [0 .. N_act - 1] */
    int32_t v;      /* >= 0: active node; < 0: fixed Dirichlet seed -(seed_label + 1) */
    float w;        /* anisotropic TV-L1 edge conductance w_e in (0, 1] */
} kp_seg_edge_t;

static inline kp_sbox_t kp_sbox_mk(int x0, int y0, int x1, int y1) {
    kp_sbox_t b = { x0, y0, x1, y1 };
    return b;
}

static inline float kp_clamp_f(float v, float lo, float hi) {
    /* NaN- and Inf-safe clamp: whenever lo <= hi, guarantees lo <= result <= hi for ALL floats! */
    return (v >= lo) ? ((v <= hi) ? v : hi) : lo;
}


/* Unified exact-D1 relative-contrast exterior substrate clearance predicate:
 * accepts clean paper/gutter substrate (>= 195 light / <= 55 dark) OR a contrasting shaded
 * gutter/host exterior (inset over shaded host >= 135 light / <= 120 dark with >= 55 contrast;
 * regular panel against gray gutter >= 165 light / <= 90 dark with >= 65 contrast). */
static inline int kp_seg_wall_ext_clear(uint8_t v_wall, uint8_t v_ext, int is_dark, int is_inset_cand) {
    if (is_dark) {
        if (v_ext <= 55u) return 1;
        if (v_wall >= 210u && v_ext <= 120u && (int)v_wall - (int)v_ext >= 90) return 1;
        return is_inset_cand ? (v_ext <= 120u && (int)v_wall - (int)v_ext >= 55)
                             : (v_ext <= 100u && (int)v_wall - (int)v_ext >= 65);
    }
    if (v_ext >= 195u) return 1;
    if (v_wall <= 45u && v_ext >= 135u && (int)v_ext - (int)v_wall >= 90) return 1;
    return is_inset_cand ? (v_ext >= 135u && (int)v_ext - (int)v_wall >= 55)
                         : (v_ext >= 155u && (int)v_ext - (int)v_wall >= 65);
}

/* Exact-D1 per-coordinate closed-wall predicate: returns 1 iff drawn border ink exists at
 * `wp .. wp - min(4, wall_th)*out_s` AND either (a) clean/contrasting exterior substrate exists
 * right outside (`wp + 1..2*out_s`), OR (b) nothing dark enters the wall from inside the panel
 * just past its measured border thickness (`wp - (wall_th + 1..2)*out_s` across `[s-4..s+4]`,
 * cleanly closing external T-junction neighbor borders on both white & shaded interiors and
 * thick 3..7px frames!). Returns 0 wherever a connected dark overhang (vertical or diagonal
 * sword/arm/SFX) or bright protruding head/bubble physically breaks through `wp`! */
static inline int kp_seg_wall_closed_at(
    const uint8_t *g_eff, int is_dark, int w, int h,
    int is_vert, int out_s, int wp, int s, int wall_th
) {
    int lim = is_vert ? w : h;
    int s_lim = is_vert ? h : w;
    int p_ex1 = wp + out_s, p_ex2 = wp + 2 * out_s;
    if (p_ex1 < 0 || p_ex1 >= lim || p_ex2 < 0 || p_ex2 >= lim) return 0;
    int wt = kp_clamp_i(wall_th, 3, 9);
    int probe_tw = kp_min_i(4, wt);
    for (int ds = -1; ds <= 1; ds++) {
        int cs = kp_clamp_i(s + ds, 0, s_lim - 1);
        int has_ink = 0;
        uint8_t v_wall = is_dark ? 0u : 255u;
        for (int tw_i = 0; tw_i <= probe_tw; tw_i++) {
            int pt = kp_clamp_i(wp - tw_i * out_s, 0, lim - 1);
            size_t it = is_vert ? ((size_t)cs * (size_t)w + (size_t)pt)
                                : ((size_t)pt * (size_t)w + (size_t)cs);
            uint8_t vt = g_eff[it];
            if (is_dark ? (vt > 110u) : (vt < 145u)) {
                if (!has_ink || (is_dark ? (vt > v_wall) : (vt < v_wall))) v_wall = vt;
                has_ink = 1;
            }
        }
        if (!has_ink) return 0;
        size_t ix1 = is_vert ? ((size_t)cs * (size_t)w + (size_t)p_ex1)
                             : ((size_t)p_ex1 * (size_t)w + (size_t)cs);
        size_t ix2 = is_vert ? ((size_t)cs * (size_t)w + (size_t)p_ex2)
                             : ((size_t)p_ex2 * (size_t)w + (size_t)cs);
        uint8_t vx1 = g_eff[ix1], vx2 = g_eff[ix2];
        int has_gap = kp_seg_wall_ext_clear(v_wall, vx1, is_dark, 0)
                   || kp_seg_wall_ext_clear(v_wall, vx2, is_dark, 0);
        if (!has_gap) {
            int p_inA = wp - (wt + 1) * out_s, p_inB = wp - (wt + 2) * out_s;
            if (p_inA < 0 || p_inA >= lim || p_inB < 0 || p_inB >= lim) return 0;
            /* Allow sparse 1-2px interior hatching lines behind a closed drawn border while still
             * returning 0 (open) behind solid dark interior artwork or >=4px protruding overhangs:
             * require >= 6 of the 9 positions in [cs-4..cs+4] to be clear paper (exact D1!). */
            int clear_cnt = 0;
            for (int fs = -4; fs <= 4; fs++) {
                int fcs = kp_clamp_i(cs + fs, 0, s_lim - 1);
                size_t iA = is_vert ? ((size_t)fcs * (size_t)w + (size_t)p_inA)
                                    : ((size_t)p_inA * (size_t)w + (size_t)fcs);
                size_t iB = is_vert ? ((size_t)fcs * (size_t)w + (size_t)p_inB)
                                    : ((size_t)p_inB * (size_t)w + (size_t)fcs);
                uint8_t vA = g_eff[iA], vB = g_eff[iB];
                if (is_dark ? (vA <= 140u && vB <= 140u) : (vA >= 115u && vB >= 115u)) clear_cnt++;
            }
            if (clear_cnt < 6) return 0;
        }
    }
    return 1;
}

/* Exact-D1 Unbroken Drawn Frame-Wall Clamping (2-Round Synchronous Jacobi):
 * Coarse stride-8 neural masks blur +/-13px (or bulge across gutters up to ~16% of panel width)
 * past crisp straight drawn panel borders. Runs 2 exact-D1 synchronous Jacobi wall-detection
 * rounds (so uncontested neighbor bulges clear before contested walls re-scan, preventing
 * interior arch-line trapping), handles both thin drawn strokes & dark/bright step-edge walls,
 * extends endpoints along strictly unbroken corner ink (never crossing collinear gutters),
 * and records `wall_pos`, `wall_lo`, `wall_hi`, `wall_thick`, and `inset_act`. */

/* L3a: src/kp_seg_atoms.c */
int kp_seg_box_less_d1(kp_sbox_t a, int ca, kp_sbox_t b, int cb, int w, int rtl);
int *kp_seg_cc_label_dyn(
    const uint8_t *mask, int w, int h, int32_t *lbls, int init_cap, int max_cap, int *out_n
);
int kp_seg_edt2_u8(const uint8_t *mask, int w, int h, int32_t *out_d2);
int kp_seg_contract_atoms(
    const uint8_t *g_eff, const uint8_t *ink, int is_dark, int w, int h, int rtl,
    const kp_spmask_t *p_arr, int K,
    const uint8_t *balloon_masks, const float *balloon_confs, int n_balloons,
    const int *text_boxes_xyxy, int n_text_boxes,
    int mask_w, int mask_h,
    kp_resample_plan_t *rplan,
    int32_t *atom_id,
    uint8_t *atom_kind,
    int max_atoms,
    int *out_n_atoms,
    int32_t *scratch_i32,
    uint8_t *scratch_u8_a,
    uint8_t *scratch_u8_b
);
int kp_seg_contract_outlined_sfx_atoms(
    const uint8_t *g_eff, int is_dark, int w, int h, int rtl,
    const kp_spmask_t *p_arr, int K,
    int32_t *atom_id, uint8_t *atom_kind, int max_atoms, int *io_n_atoms,
    int32_t *scratch_i32, uint8_t *scratch_u8_a, uint8_t *scratch_u8_b
);
int kp_seg_contract_gutter_note_atoms(
    const uint8_t *g_eff, const uint8_t *ink, int is_dark, int w, int h, int rtl,
    const kp_spmask_t *p_arr, int K,
    int32_t *atom_id, uint8_t *atom_kind, int max_atoms, int *io_n_atoms,
    int32_t *scratch_i32, uint8_t *scratch_u8_a, uint8_t *scratch_u8_b
);

/* L3b: src/kp_seg_walls.c */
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
);
void kp_seg_complete_enclosed_cavities(
    const uint8_t *g_eff, int is_dark, int w, int h,
    kp_spmask_t *p_arr, int K, const int32_t *atom_id,
    const uint8_t *is_inset,
    const int *wall_pos,
    const uint8_t inset_act[KP_SEG_MAX_PANELS],
    int32_t *scratch_i32, uint8_t *scratch_u8_a, uint8_t *scratch_u8_b
);

#endif /* KOMAPRESS_SEG_INTERNAL_H */
