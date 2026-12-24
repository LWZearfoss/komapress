#ifndef KOMAPRESS_EINK_FAST_H
#define KOMAPRESS_EINK_FAST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KOMAPRESS_MAX_DIM 32768

/* Serpentine Floyd-Steinberg 1-bit dithering into CrossPoint XTG (row-major, MSB-first, 0=Black, 1=White). */
int floyd_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* True Serpentine Bill Atkinson 1-bit dithering (6/8 error diffusion) into CrossPoint XTG. */
int atkinson_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Canonical Ostromoukhov (SIGGRAPH 2001) variable-coefficient serpentine 1-bit dithering into XTG. */
int ostromoukhov_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Hybrid 1-bit XTG renderer: Serpentine Floyd-Steinberg + dark-ink-gated speech-bubble clean + white-on-black text. */
int hybrid_bubble_clean_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *gamma_gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Hybrid Ostromoukhov 1-bit XTG renderer: Ostromoukhov 2001 + dark-ink-gated speech-bubble clean. */
int hybrid_ostromoukhov_bubble_clean_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *gamma_gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Fused gamma-LUT 1-bit XTG renderers (zero intermediate gamma_gray allocation). */
int floyd_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

int atkinson_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

int ostromoukhov_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

int hybrid_floyd_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

int hybrid_ostro_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Backwards-compatible alias for hybrid_bubble_clean_to_xtg. */
int atkinson_bubble_clean_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *gamma_gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Serpentine Floyd-Steinberg 4-level (2-bit) dithering into CrossPoint XTH (2 column-major RTL bit-planes). */
int floyd_serp_to_xth(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength
);

/* Single-pass row-major projection & tight bounding-box trim for uint8 content (and optional dark) masks.
 * Writes trimmed coords into out_trim[4] = {tx0, ty0, tx1, ty1} (half-open), and row/col sums over
 * the input box [x0, y0, x1, y1). Returns 1 if non-empty, 0 if empty, -1 on invalid args. */
int box_project_u8(
    const uint8_t *content_mask,
    const uint8_t *dark_mask,
    int img_w,
    int img_h,
    int x0,
    int y0,
    int x1,
    int y1,
    int *row_sums,
    int *col_sums,
    int *dark_row_sums,
    int *dark_col_sums,
    int *out_trim
);

/* Fast 8-connected component bounding-box extractor on a binary uint8 mask.
 * Writes [minx, miny, maxx_incl, maxy_incl] into out_boxes. Returns count or -1 on error. */
int cc_find_bboxes(
    const uint8_t *mask,
    int w,
    int h,
    int min_side,
    int min_area,
    int *out_boxes,
    int max_boxes
);

/* Fast block-OR downsampled 8-CC bounding-box extractor directly from a full-page sub-box [x0,y0,x1,y1).
 * Outputs boxes in full-page coordinates [bx0, by0, bx1, by1) (half-open). Returns count or -1 on error. */
int cc_find_bboxes_subbox_ds(
    const uint8_t *mask,
    int img_w,
    int img_h,
    int x0,
    int y0,
    int x1,
    int y1,
    int step,
    int min_side_ds,
    int min_area_ds,
    int *out_boxes,
    int max_boxes
);

/* Full-resolution 8-connected component labeling.
 * Writes 1-based labels into out_labels[w*h] (0 for background).
 * For each component id in [1..min(count, max_bboxes)], writes 5 ints into out_bboxes:
 * {x0, y0, x1_excl, y1_excl, pixel_count}. Returns total CC count or -1 on error. */
int cc_label_u8(
    const uint8_t *mask,
    int w,
    int h,
    int32_t *out_labels,
    int *out_bboxes,
    int max_bboxes
);

/* Exact 4-connected exterior flood-fill (discrete Jordan-curve interior/hole fill).
 * Seeds from (seeds != 0 && barrier == 0), or all 4 outer image borders when seeds == NULL.
 * Writes out_interior[i] = 1 for barrier and enclosed interior pixels, 0 for reachable exterior.
 * Returns 0 on success or -1 on invalid args / OOM. */
int flood_fill_exterior_u8(
    const uint8_t *barrier,
    const uint8_t *seeds,
    uint8_t *out_interior,
    int w,
    int h
);

/* Zero-copy 4-way unrolled 256-bin histogram over sub-rectangle [x0..x1) x [y0..y1). */
int hist_u8_rect(
    const uint8_t *gray,
    int w,
    int h,
    int x0,
    int y0,
    int x1,
    int y1,
    int32_t *hist256
);

/* Fast 256-entry uint8 LUT mapping dst[i] = lut256[src[i]] for n bytes. */
int lut_apply_u8(
    const uint8_t *src,
    const uint8_t *lut256,
    uint8_t *dst,
    int n
);

/* Coarse Sparse-Radon slanted-gutter detector across n_degs slopes.
 * pm_ds may be NULL when the polygon covers the entire [0..w_d) x [0..h_d) rectangle.
 * Writes up to max_out candidate (score, deg_idx, yc_mid) triples. Returns count or -1 on error. */
int radon_coarse_u8(
    const uint8_t *gut_ds,
    const uint8_t *pm_ds,
    int w_d,
    int h_d,
    const float *tan_degs,
    int n_degs,
    int y_lo,
    int y_hi,
    int min_span,
    int min_votes,
    int max_rw,
    float *out_scores,
    int *out_deg_idx,
    int *out_yc,
    int max_out
);

/* Early-aborting bilinear rotated row-gutter scorer for small-angle skew estimation.
 * Evaluates n_angles given precomputed (cos_a[i], sin_a[i]) in one C call. Returns 0 or -1. */
int skew_gutter_scores_u8(
    const uint8_t *sm,
    int w,
    int h,
    int y_lo,
    int y_hi,
    int fill_bg,
    const float *cos_a,
    const float *sin_a,
    int n_angles,
    int *out_scores
);

/* Fast integer block-downsample for diagonal Radon gutter detection (eliminates float64 block-mean). */
int radon_downsample_u8(
    const uint8_t *sub,
    int stride,
    int bw,
    int bh,
    int ds,
    int is_white_bg,
    uint8_t *out_gut_ds
);

/* Exact O(N log N) sweep-line union-find clustering on x0-sorted folio glyph boxes [x0,y0,x1,y1,area].
 * Writes root index [0..n-1] into out_parent[n]. Returns 0 on success or -1 on invalid args. */
int folio_cluster_bboxes(
    const int *bboxes5,
    int n,
    int max_fh,
    int *out_parent
);

/* Fast strided diagonal strip sampler & row-gutter fraction calculator (replaces 2D NumPy fancy indexing). */
int radon_sample_strip_u8(
    const uint8_t *img,
    int row_stride,
    int col_stride,
    int wf,
    int hf,
    const int *xs_in,
    const int *y_in,
    int l_in,
    int half_s,
    int is_white_bg,
    uint8_t *out_strip,
    float *out_row_gut
);

/* Freestanding AVX2-dispatched separable Lanczos-3 (is_lanczos=1) / Keys-Bicubic (is_lanczos=0) u8 resizer.
 * Reads [0..sw) x [0..sh) with row stride `src_stride` and writes [0..dw) x [0..dh) into `dst` with `dst_stride`. */
int resize_u8_separable(
    const uint8_t *src,
    int src_stride,
    int sw,
    int sh,
    uint8_t *dst,
    int dst_stride,
    int dw,
    int dh,
    int is_lanczos
);

#ifdef __cplusplus
}
#endif

#endif /* KOMAPRESS_EINK_FAST_H */
