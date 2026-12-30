#ifndef KOMAPRESS_H
#define KOMAPRESS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KOMAPRESS_VERSION_MAJOR 4
#define KOMAPRESS_VERSION_MINOR 1
#define KOMAPRESS_VERSION_PATCH 0
#define KOMAPRESS_VERSION_STRING "4.1.0"

#define KOMAPRESS_MAX_DIM 32768

#if defined(_WIN32) || defined(__CYGWIN__)
#if defined(KOMAPRESS_BUILDING_DLL)
#define KP_API __declspec(dllexport)
#elif defined(KOMAPRESS_DLL)
#define KP_API __declspec(dllimport)
#else
#define KP_API
#endif
#elif defined(__GNUC__) && !defined(__wasm__)
#define KP_API __attribute__((visibility("default")))
#else
#define KP_API
#endif

/* =========================================================================
 * Shared Core Value Types
 * ========================================================================= */

typedef struct kp_box_t {
    int32_t x0;
    int32_t y0;
    int32_t x1;
    int32_t y1;
} kp_box_t;

/* Flat-arena panel region descriptor (engine-owned via kp_region_list_t). */
typedef struct kp_region_t {
    int32_t x0;
    int32_t y0;
    int32_t x1;
    int32_t y1;
    int32_t poly_offset; /* vertex index into poly_xy (each vertex is 2 doubles: x, y) */
    int32_t poly_count;  /* 0 when rectangular (no polygon) */
    int32_t mask_offset; /* byte offset into masks_u8, or -1 when unmasked */
    int32_t mask_w;      /* x1 - x0 when mask_offset >= 0 */
    int32_t mask_h;      /* y1 - y0 when mask_offset >= 0 */
} kp_region_t;

typedef struct kp_region_list_t {
    kp_region_t *regions;
    int32_t count;
    double *poly_xy;
    int32_t poly_xy_len; /* number of doubles (= 2 * total vertices) */
    uint8_t *masks_u8;
    int32_t masks_len;   /* total bytes in masks_u8 */
} kp_region_list_t;

/* =========================================================================
 * Dithering, Bitplane Codecs & Overlays (src/kp_dither.c)
 * ========================================================================= */

/* Serpentine Floyd-Steinberg 1-bit dithering into CrossPoint XTG (row-major, MSB-first, 0=Black, 1=White). */
KP_API int floyd_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* True Serpentine Bill Atkinson 1-bit dithering (6/8 error diffusion) into CrossPoint XTG. */
KP_API int atkinson_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Canonical Ostromoukhov (SIGGRAPH 2001) variable-coefficient serpentine 1-bit dithering into XTG. */
KP_API int ostromoukhov_serp_to_xtg(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Hybrid 1-bit XTG renderer: Serpentine Floyd-Steinberg + dark-ink-gated speech-bubble clean + white-on-black text. */
KP_API int hybrid_bubble_clean_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *gamma_gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Hybrid Ostromoukhov 1-bit XTG renderer: Ostromoukhov 2001 + dark-ink-gated speech-bubble clean. */
KP_API int hybrid_ostromoukhov_bubble_clean_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *gamma_gray,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Fused gamma-LUT 1-bit XTG renderers (zero intermediate gamma_gray allocation). */
KP_API int floyd_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

KP_API int atkinson_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

KP_API int ostromoukhov_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

KP_API int hybrid_floyd_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

KP_API int hybrid_ostro_lut_to_xtg(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    float strength,
    float thr
);

/* Serpentine Floyd-Steinberg 4-level (2-bit) dithering into CrossPoint XTH (2 column-major RTL bit-planes). */
KP_API int floyd_serp_to_xth(
    const uint8_t *gray,
    uint8_t *out,
    int w,
    int h,
    float strength
);

/* Unified 2-bit XTH 4-level dithering with fused gamma LUT, Ostromoukhov/Atkinson/Floyd,
 * 2-bit Bubble-Clean, and optional calibrated 4-level reflectance centroids `levels4` (NULL -> {0,85,170,255}).
 * mode: 0=floyd, 1=ostromoukhov, 2=atkinson, 3=hybrid_floyd, 4=hybrid_ostro. */
KP_API int dither_lut_to_xth(
    const uint8_t *raw_gray,
    const uint8_t *lut256,
    uint8_t *out,
    int w,
    int h,
    int mode,
    float strength,
    const float *levels4
);

/* Decode raw 1-bit XTG payload (without 22-byte header) directly into w*h uint8 (0=Black, 255=White). */
KP_API int decode_xtg_to_u8(
    const uint8_t *payload,
    uint8_t *out_gray,
    int w,
    int h
);

/* Decode raw 2-bit XTH payload (without 22-byte header) directly into w*h uint8 ({255,85,170,0}). */
KP_API int decode_xth_to_u8(
    const uint8_t *payload,
    uint8_t *out_gray,
    int w,
    int h
);

/* Render crisp 11px-tall 5x7 pixel-font `N/Total` white-halo badge into out_chip (0=Black, 255=White).
 * When out_chip == NULL, writes dimensions into *out_w and *out_h and returns 0. */
KP_API int render_page_number_chip_u8(
    int page_index,
    int total_pages,
    uint8_t *out_chip,
    int *out_w,
    int *out_h,
    int max_bytes
);

/* Stamp progress bar and/or 5x7 synthetic page number directly in-place onto:
 *   target_fmt == 0: raw 8-bit grayscale buffer `buf` (w * h bytes)
 *   target_fmt == 1: raw 1-bit XTG payload `buf` (without 22-byte header, ((w+7)/8)*h bytes)
 *   target_fmt == 2: raw 2-bit XTH payload `buf` (without 22-byte header, w*((h+7)/8)*2 bytes)
 * rot_mode: 0=none, 1=cw, 2=ccw.
 * Returns 1 if stamped, 0 if skipped (no-op), or -1 on invalid args / OOM. */
KP_API int stamp_overlay_c(
    uint8_t *buf,
    int w,
    int h,
    int target_fmt,
    int bit_depth,
    int page_index,
    int total_pages,
    const int *chapter_starts,
    int n_chapters,
    int bar_height,
    int skip_cover,
    int rot_mode,
    int show_progress_bar,
    int show_page_numbers,
    int inset_top,
    int inset_right,
    int inset_bottom,
    int inset_left,
    int corner_pad
);

KP_API int kp_gamma_lut_u8(double gamma, uint8_t *out_lut256);

KP_API int kp_rotate_xtg_bits_90(
    const uint8_t *src_xtg,
    int sw,
    int sh,
    int rot_dir,
    uint8_t *dst_xtg
);

KP_API int kp_render_canvas_to_page_u8(
    const uint8_t *canvas,
    int cw,
    int ch,
    int target_w,
    int target_h,
    int bit_depth,
    int dither_mode,
    double gamma,
    float strength,
    float thr,
    const float *xth_levels4,
    int landscape_rot,
    uint8_t *out_blob,
    int max_bytes
);

/* =========================================================================
 * Vision, Morphology & Connected-Components Kernels (src/kp_vision.c)
 * ========================================================================= */

KP_API int box_project_u8(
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

KP_API int cc_find_bboxes(
    const uint8_t *mask,
    int w,
    int h,
    int min_side,
    int min_area,
    int *out_boxes,
    int max_boxes
);

KP_API int cc_find_bboxes_subbox_ds(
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

KP_API int cc_label_u8(
    const uint8_t *mask,
    int w,
    int h,
    int32_t *out_labels,
    int *out_bboxes,
    int max_bboxes
);

KP_API int flood_fill_exterior_u8(
    const uint8_t *barrier,
    const uint8_t *seeds,
    uint8_t *out_interior,
    int w,
    int h
);

KP_API int dilate_u8_c(
    const uint8_t *src,
    uint8_t *dst,
    int w,
    int h,
    int radius
);

KP_API int hist_u8_rect(
    const uint8_t *gray,
    int w,
    int h,
    int x0,
    int y0,
    int x1,
    int y1,
    int32_t *hist256
);

KP_API int lut_apply_u8(
    const uint8_t *src,
    const uint8_t *lut256,
    uint8_t *dst,
    int n
);

KP_API int skew_gutter_scores_u8(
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

KP_API int folio_cluster_bboxes(
    const int *bboxes5,
    int n,
    int max_fh,
    int *out_parent
);

/* =========================================================================
 * Image Resampling, Filtering & Preprocessing Kernels (src/kp_image.c)
 * ========================================================================= */

KP_API int resize_u8_separable(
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

KP_API int descreen_halftone_u8(
    const uint8_t *src,
    uint8_t *dst,
    int w,
    int h,
    int strength_q8
);

KP_API int flat_field_spine_u8(
    const uint8_t *src,
    uint8_t *dst,
    int w,
    int h
);

KP_API int rotate_small_angle_u8(
    const uint8_t *src,
    int sw,
    int sh,
    uint8_t *dst,
    int dw,
    int dh,
    float cos_a,
    float sin_a,
    int fill_bg
);

KP_API int decolorize_contrast_preserving_u8(
    const uint8_t *rgb,
    int w,
    int h,
    int channels,
    int write_rec601,
    uint8_t *out_gray
);

KP_API int normalize_levels_u8(
    const uint8_t *src,
    uint8_t *dst,
    int w,
    int h
);

KP_API int is_blank_page_u8(
    const uint8_t *gray,
    int w,
    int h
);

KP_API int infer_canvas_bg_u8(
    const uint8_t *gray,
    int w,
    int h
);

KP_API int strip_scanner_edge_lines_u8(
    uint8_t *ink,
    int w,
    int h,
    int edge_px
);

KP_API int trim_margins_box_u8(
    const uint8_t *gray,
    int w,
    int h,
    float power,
    int pad,
    int *out_box4
);

/* =========================================================================
 * Photometry, Region Containers, Polygon Rasterization & Order DAG (L1)
 * (src/kp_photometry.c)
 * ========================================================================= */

KP_API int kp_cluster_indices_u8(
    const uint8_t *mask,
    int n,
    int max_gap,
    int *out_spans2,
    int max_spans
);

KP_API int kp_rasterize_poly_u8(
    const double *poly_xy,
    int n_pts,
    int x0,
    int y0,
    int bw,
    int bh,
    uint8_t *out_mask
);

KP_API void kp_region_list_free(kp_region_list_t *list);
KP_API int kp_region_list_size(void);
KP_API int kp_region_list_count(const kp_region_list_t *list);
KP_API int kp_region_list_copy_regions_i32(const kp_region_list_t *list, int32_t *out_i32_9n);
KP_API int kp_region_list_poly_len(const kp_region_list_t *list);
KP_API int kp_region_list_copy_poly_f64(const kp_region_list_t *list, double *out_f64);
KP_API int kp_region_list_masks_len(const kp_region_list_t *list);
KP_API int kp_region_list_copy_masks_u8(const kp_region_list_t *list, uint8_t *out_u8);
KP_API int kp_region_list_build(
    kp_region_list_t *out,
    const int32_t *regions_i32_9n,
    int count,
    const double *poly_xy,
    int poly_xy_len,
    const uint8_t *masks_u8,
    int masks_len
);

/* =========================================================================
 * Page Preprocessing: Skew, Spreads & Folio Pruning (src/kp_preprocess.c)
 * ========================================================================= */

KP_API int rotate_u8_90(const uint8_t *src, int w, int h, int dir, uint8_t *dst);

KP_API int estimate_skew_angle_u8(const uint8_t *gray, int w, int h, double *out_angle);

KP_API int col_slices_bubble_u8(const uint8_t *gray, int w, int h, int x);

KP_API int find_best_vertical_seam_u8(
    const uint8_t *gray,
    int w,
    int h,
    double target_x,
    int lo,
    int hi,
    int *out_clean
);

KP_API int shift_seam_off_bubble_u8(
    const uint8_t *gray,
    int w,
    int h,
    int mid,
    int lo_lim,
    int hi_lim,
    int rtl,
    int *out_shifted,
    int *out_clear
);

KP_API int split_spread_boxes_u8(
    const uint8_t *gray,
    int w,
    int h,
    int rtl,
    int mode,
    int *out_boxes4
);

KP_API int prune_page_numbers_u8(const uint8_t *src, uint8_t *dst, int w, int h);

/* Extract and optionally erase confirmed 90-degree rotated outer-margin text strips
 * (e.g. vertical translator footnotes / editor marginalia).
 * Output stride is 6 ints per note: {x0, y0, x1, y1, side (0=left,1=right), rot_dir (1=cw,2=ccw)}.
 * Returns number of notes extracted (0..max_notes), or -1 on invalid args / OOM. */
KP_API int kp_extract_margin_notes_u8(
    const uint8_t *src,
    uint8_t *dst_cleaned,
    int w,
    int h,
    int *out_notes6,
    int max_notes
);

/* =========================================================================
 * Variational Neuro-Symbolic Segmentation Engine (L3)
 * (src/kp_segment.c)
 * ========================================================================= */

KP_API int kp_cut_slices_bubble_u8(
    const uint8_t *g,
    int w,
    int h,
    int axis,
    int s,
    int e,
    int a0,
    int a1
);

KP_API int kp_split_clean_gutters_u8(
    const uint8_t *g_eff,
    int w,
    int h,
    int bg_val,
    int rtl,
    kp_region_list_t *out_list
);

KP_API int kp_segment_ml_masks_u8(
    const uint8_t *g,
    int w,
    int h,
    const uint8_t *panel_masks_u8,
    const float *panel_confs,
    int n_panels,
    const uint8_t *balloon_masks_u8,
    const float *balloon_confs,
    int n_balloons,
    const int *text_boxes_xyxy,
    int n_text_boxes,
    int mask_w,
    int mask_h,
    int bg_val,
    int rtl,
    kp_region_list_t *out_list
);

/* =========================================================================
 * Reading-Order DAG, Global DP Packer, Compositor & Landscape Slicer (L4)
 * (src/kp_photometry.c, src/kp_pack.c)
 * ========================================================================= */

KP_API int order_panel_boxes_c(
    const int *boxes4,
    int n,
    int rtl,
    int tol,
    int *out_order
);

/* Screen layout identifiers emitted by pack_upright_dp_c and consumed by kp_compose_screen_u8. */
#define KP_LAYOUT_WHOLE     0
#define KP_LAYOUT_SOLO      1
#define KP_LAYOUT_VSTACK    2
#define KP_LAYOUT_HSTACK    3
#define KP_LAYOUT_COMPOSITE 4
#define KP_LAYOUT_GRID_TOP2 5
#define KP_LAYOUT_GRID_BOT2 6

KP_API int pack_upright_dp_c(
    const int *boxes4,
    int n,
    int page_w,
    int page_h,
    int rtl,
    int target_w,
    int target_h,
    float target_zoom,
    float max_zoom,
    float min_solo_ratio,
    int gap,
    const float *min_scales,
    int *out_screen_start,
    int *out_screen_count,
    int *out_screen_layout,
    float *out_panel_scales
);

KP_API int estimate_panel_min_scales_c(
    const uint8_t *gray,
    int w,
    int h,
    const int *boxes4,
    int n_boxes,
    float base_scale,
    float max_z,
    float min_glyph_px,
    float *out_scales
);

KP_API int kp_rotate_insets_for_landscape(
    const int *in_insets4,
    int rot_mode,
    int *out_insets4
);

KP_API int kp_footer_reserve_px(
    int progress_bar,
    int bar_height,
    int page_numbers,
    int screen_h
);

KP_API int kp_compose_screen_u8(
    const uint8_t *gray,
    int gw,
    int gh,
    const kp_region_list_t *regions,
    int start_idx,
    int count,
    const float *scales,
    int layout_id,
    int rtl,
    int target_w,
    int target_h,
    int gap,
    int bg,
    int bottom_reserve,
    const int *insets4,
    int descreen_halftones,
    uint8_t *out_canvas
);

/* Rotate an extracted outer-margin vertical footnote upright (rot_dir: 1=CW, 2=CCW),
 * word-boundary reflow when needed for legible e-ink cap height, and compose onto a
 * clean bordered target_w x target_h canvas respecting bezel insets & footer reserve. */
KP_API int kp_compose_margin_note_screen_u8(
    const uint8_t *page_gray,
    int page_w,
    int page_h,
    int x0,
    int y0,
    int x1,
    int y1,
    int rot_dir,
    int target_w,
    int target_h,
    int bg,
    int bottom_reserve,
    const int *insets4,
    uint8_t *out_canvas
);

KP_API int kp_smart_split_landscape_halves_u8(
    const uint8_t *gray,
    int w,
    int h,
    int pad,
    int *out_boxes4,
    int max_boxes
);

/* =========================================================================
 * CrossPoint v2.1.0 XTC/XTCH Binary Container Codec & Validator (L4)
 * (src/kp_xtc.c)
 * ========================================================================= */

typedef struct kp_xtc_info_t {
    int32_t bit_depth;
    int32_t version_major;
    int32_t version_minor;
    int32_t page_count;
    int32_t read_direction;
    int32_t width;
    int32_t height;
    int32_t chapter_count;
    int32_t has_thumbnails;
    int32_t thumb_width;
    int32_t thumb_height;
    uint64_t thumb_offset;
    char title[129];
    char author[65];
    char publisher[33];
    char language[17];
} kp_xtc_info_t;

KP_API void kp_free_buf(void *ptr);

KP_API int kp_xtc_build_thumbnail_u8(
    const uint8_t *page0_blob,
    int page0_len,
    int max_side,
    int landscape_rot,
    uint8_t *out_blob,
    int max_out,
    int *out_tw,
    int *out_th
);

KP_API int kp_xtc_build_mem(
    int bit_depth,
    int width,
    int height,
    int rtl,
    const char *title,
    const char *author,
    const char *publisher,
    const char *language,
    uint32_t created_ts,
    const char *const *chapter_names,
    const int *chapter_starts_1,
    const int *chapter_ends_1,
    int n_chapters,
    const uint8_t *const *page_blobs,
    const int *page_sizes,
    const int *page_rots,
    int n_pages,
    int show_progress_bar,
    int bar_height,
    int skip_cover,
    int show_page_numbers,
    const int *insets4,
    int corner_pad,
    int embed_thumbnail,
    uint8_t **out_buf,
    uint64_t *out_size
);

typedef struct kp_xtc_chapter_t {
    char name[81];
    int32_t start_page; /* 0-indexed inclusive */
    int32_t end_page;   /* 0-indexed inclusive */
} kp_xtc_chapter_t;

KP_API int kp_xtc_validate_mem(
    const uint8_t *buf,
    uint64_t size,
    kp_xtc_info_t *out_info
);

KP_API int kp_xtc_read_chapters_mem(
    const uint8_t *buf,
    uint64_t size,
    kp_xtc_chapter_t *out_chapters,
    int max_chapters
);

/* =========================================================================
 * Full-Page End-to-End Pipeline & Device Presets (L5)
 * (src/kp_pipeline.c)
 * ========================================================================= */

typedef struct kp_device_preset_t {
    const char *slug;
    const char *name;
    int32_t width;
    int32_t height;
    int32_t ppi;
    int32_t bezel_insets[4]; /* top, right, bottom, left */
    int32_t footer_corner_pad;
} kp_device_preset_t;

typedef struct kp_config_t {
    int32_t width;
    int32_t height;
    int32_t bit_depth;               /* 1 (XTG) or 2 (XTH) */
    int32_t rtl;                     /* 1 = RTL, 0 = LTR */
    int32_t layout_mode;             /* 0 = smart_panels, 1 = landscape_halves, 2 = whole */
    int32_t landscape_rotation;      /* 1 = cw, 2 = ccw */
    int32_t spread_mode;             /* 0 = split, 1 = upright, 2 = auto_rotate */
    int32_t split_spreads;
    int32_t skip_blank_pages;
    int32_t prune_page_numbers;
    int32_t flat_field_illumination;
    int32_t auto_deskew;
    int32_t diagonal_panels;         /* reserved ABI field (variational solver handles diagonals unconditionally) */
    int32_t split_wide_panels;       /* reserved ABI field */
    int32_t typography_aware_pack;
    int32_t descreen_halftones;
    int32_t keep_cover_upright;
    int32_t margin_pad;
    int32_t panel_gap;
    int32_t dither_mode;             /* 0=floyd, 1=ostromoukhov, 2=atkinson, 3=hybrid, 4=hybrid_ostro */
    double gamma;
    float dither_strength;
    float threshold;
    int32_t has_xth_levels;
    float xth_levels[4];
    float target_zoom;
    float max_zoom;
    float min_solo_ratio;
    int32_t bezel_insets[4];         /* top, right, bottom, left */
    int32_t status_bar_reserve_top;
    int32_t status_bar_reserve_bottom;
    int32_t progress_bar;
    int32_t progress_bar_height;
    int32_t progress_bar_skip_cover;
    int32_t page_numbers;
    int32_t footer_corner_pad;
    int32_t embed_thumbnail;
    int32_t contrast_preserving_color;
} kp_config_t;

typedef struct kp_page_result_t {
    int32_t n_screens;
    int32_t n_halves;
    int32_t n_blanks_pruned;
    int32_t *screen_w;       /* length n_screens */
    int32_t *screen_h;       /* length n_screens */
    int32_t *screen_rot;     /* length n_screens (0=none, 1=cw, 2=ccw) */
    int32_t *screen_layout;  /* length n_screens (0=whole, 1=solo, 2=vstack, 3=hstack, 4=composite, 5=grid_top2, 6=grid_bot2) */
    int32_t *canvas_offsets; /* length n_screens (byte offset into canvases_u8) */
    uint8_t *canvases_u8;
    int64_t canvases_len;
    int32_t *blob_offsets;   /* length n_screens, or NULL if render_blobs==0 */
    int32_t *blob_sizes;     /* length n_screens, or NULL */
    uint8_t *blobs_u8;
    int64_t blobs_len;
} kp_page_result_t;

typedef int (*kp_region_detector_fn)(
    const uint8_t *gray,
    int w,
    int h,
    int rtl,
    int target_w,
    int target_h,
    int diagonal_panels,
    int split_wide_panels,
    void *user_ctx,
    kp_region_list_t *out_regions,
    int *out_bg
);

KP_API int kp_device_preset_count(void);
KP_API int kp_get_device_preset_by_index(int index, kp_device_preset_t *out_preset);
KP_API int kp_get_device_preset(const char *slug, kp_device_preset_t *out_preset);
KP_API void kp_config_default(kp_config_t *cfg);
KP_API int kp_config_cache_signature(const kp_config_t *cfg, char *out_buf, int max_bytes);
KP_API int kp_measure_trim_ink_lost_u8(
    const uint8_t *pre_trim,
    int pw,
    int ph,
    int tx0,
    int ty0,
    int tx1,
    int ty1,
    int post_bg
);
KP_API int kp_process_page_with_detector_u8(
    const uint8_t *raw_gray,
    int w,
    int h,
    const kp_config_t *cfg,
    int is_cover,
    int render_blobs,
    kp_region_detector_fn detector_fn,
    void *detector_ctx,
    kp_page_result_t *out_res
);
KP_API int kp_process_page_u8(
    const uint8_t *raw_gray,
    int w,
    int h,
    const kp_config_t *cfg,
    int is_cover,
    int render_blobs,
    kp_page_result_t *out_res
);
KP_API void kp_page_result_free(kp_page_result_t *res);

/* =========================================================================
 * Native 10-Axis Orthogonal QA Auditor, Scoring & Hybrid Safety Gate (L5)
 * (src/kp_audit.c)
 * ========================================================================= */

#define KP_ISSUE_ORDER_INVERSIONS       (1u << 0)
#define KP_ISSUE_MIRROR_ASYMMETRY       (1u << 1)
#define KP_ISSUE_DETACHED_DROPPED_INK   (1u << 2)
#define KP_ISSUE_DUPLICATE_OVERLAP_INK  (1u << 3)
#define KP_ISSUE_BISECTED_BUBBLES       (1u << 4)
#define KP_ISSUE_BISECTED_TEXT_CCS      (1u << 5)
#define KP_ISSUE_TRIM_INK_LOST          (1u << 6)
#define KP_ISSUE_BOX_EMPTY_MARGIN       (1u << 7)
#define KP_ISSUE_RENDERED_OFFCENTER_X   (1u << 8)
#define KP_ISSUE_SPREAD_SEAM_TEXT       (1u << 9)
#define KP_ISSUE_SPREAD_MISSED_GUTTER   (1u << 10)
#define KP_ISSUE_CRAMPED_UNDERSPLIT     (1u << 11)
#define KP_ISSUE_SCALE_DISPARITY        (1u << 12)
#define KP_ISSUE_FOLIO_FP_RISK          (1u << 13)
#define KP_ISSUE_SURVIVING_FOLIO        (1u << 14)
#define KP_ISSUE_LOW_STROKE_SURVIVAL    (1u << 15)
#define KP_ISSUE_WASHED_OUT_SCREEN      (1u << 16)
#define KP_ISSUE_CRUSHED_SCREEN         (1u << 17)
#define KP_ISSUE_NEAR_EMPTY_SCREEN      (1u << 18)
#define KP_ISSUE_ILLEGIBLE_FOOTER       (1u << 19)
#define KP_ISSUE_FOOTER_TEXT_COLLISION  (1u << 20)

typedef struct kp_screen_audit_t {
    int32_t screen_index;
    int32_t layout;
    double stroke_survival_frac;
    int32_t stroke_seed_px;
    double rendered_fg_frac;
    int32_t is_washed_out;
    int32_t is_crushed;
    int32_t is_near_empty;
    double center_offset_x_frac;
    double center_offset_y_frac;
    int32_t footer_collision_px;
    int32_t footer_text_collision_px;
    int32_t footer_legible;
} kp_screen_audit_t;

typedef struct kp_page_audit_t {
    int32_t half_index;
    int32_t status; /* 0 = ok, 1 = blank_pre, 2 = blank_post */
    int32_t bg_val;
    int32_t n_boxes;
    int32_t n_screens;
    int32_t is_wide_spread;
    int32_t spread_seam_bisected_text;
    double spread_seam_ink_frac;
    int32_t spread_missed_gutter;
    int32_t raw_dropped_px;
    int32_t detached_cc_count;
    int32_t detached_px;
    int32_t detached_max_cc_px;
    double ink_coverage_frac;
    int32_t duplicate_ink_px;
    double duplicate_ink_frac;
    int32_t duplicate_max_cc_px;
    int32_t bisected_text_ccs;
    int32_t bisected_bubbles;
    int32_t box_unsplit_h_gutters;
    int32_t box_unsplit_v_gutters;
    int32_t worst_box_unsplit_gutters;
    int32_t order_inversions;
    int32_t mirror_symmetric;
    double min_effective_scale;
    double max_scale_disparity;
    double min_screen_fill;
    double max_box_empty_margin_frac;
    int32_t offcenter_box_count;
    int32_t trim_ink_lost_px;
    int32_t folio_pruned_px;
    int32_t folio_fp_risk;
    int32_t surviving_folio_suspect;
    double min_stroke_survival;
    int32_t any_washed_out;
    int32_t any_crushed;
    int32_t any_near_empty;
    double max_center_offset_x;
    int32_t max_footer_collision_px;
    int32_t max_footer_text_collision_px;
    int32_t all_footers_legible;
    uint32_t issue_flags;
    double defect_score;
} kp_page_audit_t;

KP_API int kp_audit_detached_dropped_ink_u8(
    const uint8_t *gray, int w, int h, const int *boxes4, int n_boxes, int bg_val, int *out_4
);
KP_API int kp_audit_overlap_conservation_u8(
    const uint8_t *gray, int w, int h, const kp_region_list_t *regions, int bg_val,
    double *out_cov_frac, int *out_dup_px, double *out_dup_frac, int *out_dup_max_cc
);
KP_API int kp_audit_mask_erased_ink_u8(
    const uint8_t *gray, int w, int h, const kp_region_list_t *regions, int bg_val,
    int *out_erased_px, int *out_erased_max_cc
);
KP_API int kp_audit_bubble_text_bisection_u8(
    const uint8_t *gray, int w, int h, const kp_region_list_t *regions,
    int *out_bisected_text, int *out_bisected_bubbles
);
KP_API int kp_audit_per_box_undersplit_u8(
    const uint8_t *gray, int w, int h, const int *boxes4, int n_boxes, int bg_val, int *out_3
);
KP_API int kp_audit_spread_seam_u8(
    const uint8_t *gray, int w, int h, int was_split, int split_x,
    int *out_is_wide, int *out_bisected_text, double *out_seam_ink_frac, int *out_missed_gutter
);
KP_API int kp_audit_reading_order_u8(
    const int *boxes4, int n_boxes, int page_w, int page_h, int rtl,
    int *out_inversions, int *out_mirror_ok
);
KP_API int kp_audit_packing_geometry(
    const int *boxes4, const float *scales, const int *screen_starts, const int *screen_counts,
    int n_screens, int target_w, int target_h,
    double *out_min_scale, double *out_max_disp, double *out_min_fill
);
KP_API int kp_audit_rendered_screen_u8(
    const uint8_t *canvas_gray, const uint8_t *rendered_gray, const uint8_t *stamped_gray,
    int w, int h, int bg_val, int footer_rows, const int *insets4, kp_screen_audit_t *out_m
);
KP_API int kp_audit_folio_u8(
    const uint8_t *raw_gray, const uint8_t *pruned_gray, int rw, int rh,
    const uint8_t *trimmed_gray, int tw, int th,
    int *out_pruned_px, int *out_fp_risk, int *out_surviving
);
KP_API int kp_audit_box_empty_margin_u8(
    const uint8_t *gray, int w, int h, const int *boxes4, int n_boxes, int bg_val,
    double *out_worst_frac, int *out_flagged_boxes
);
KP_API double kp_audit_score_page(
    const kp_page_audit_t *m,
    int cramped_splittable,
    double eval_center_offset_x,
    uint32_t *out_flags
);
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
);
KP_API int kp_audit_page_u8(
    const uint8_t *raw_gray,
    int w,
    int h,
    const kp_config_t *cfg,
    int simulate_footer,
    int is_cover,
    kp_page_audit_t *out_reports,
    int max_reports
);

/* Single-source neuro-symbolic hybrid safety gate (shared by Native C11 & WASM):
 * evaluates variational neural regions via full 10-axis C11 auditing and lazily
 * arbitrates against clean-gutter structural priors only on misses or defects. */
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
);

#ifndef __wasm__
/* =========================================================================
 * Native Host Runtime: RTMDet-Ins Neural Engine, Image/CBZ Codec & Volumes (Host Runtime)
 * (src/host/kp_rtmdet.c, src/host/kp_codec.c)
 * ========================================================================= */

#define KOMAPRESS_DEFAULT_MODEL_FILENAME "rtmdet-manga-layout-960.onnx"
#define KOMAPRESS_DEFAULT_MODEL_SHA256   "5b3135c6b038926d7291629e4dca6fbeeec68e4710537f2a65b20d695942d60e"
#define KOMAPRESS_DEFAULT_MODEL_URL      "https://huggingface.co/fumetodev/rtmdet-manga-layout-onnx/resolve/main/rtmdet-manga-layout-960.onnx"

typedef struct kp_rtmdet_t kp_rtmdet_t;

typedef struct kp_rtmdet_raw_t {
    int n_dets;
    float *dets;      /* n_dets * 5: x0, y0, x1, y1, score */
    int64_t *labels;  /* n_dets: 0=balloon, 1=panel, 2=text_line, 3=sfx */
    float *masks;     /* n_dets * mask_dim * mask_dim (probabilities if stride==1, logits if stride>1) */
    int mask_dim;
    int mask_stride;  /* 1 for 960x960 probabilities, 8 for 120x120 logits */
} kp_rtmdet_raw_t;

typedef int (*kp_rtmdet_mock_infer_fn)(
    const float *tensor_nchw,
    void *user_ctx,
    kp_rtmdet_raw_t *out_raw
);

KP_API void kp_rtmdet_raw_free(kp_rtmdet_raw_t *raw);
KP_API int kp_sha256_file(const char *path, char out_hex[65]);
KP_API int kp_rtmdet_letterbox_d1_f32(
    const uint8_t *gray,
    int w,
    int h,
    int input_size,
    float *out_nchw,
    int *out_nw,
    int *out_nh,
    int *out_px,
    int *out_py
);
KP_API int kp_rtmdet_upsample_logits_sigmoid_f32(
    const float *logits,
    int mh_src,
    int mw_src,
    int nw,
    int nh,
    int px,
    int py,
    int stride,
    float *out_probs
);
/* Fast-120 ONNX protobuf trimmer: rewires RTMDet-Ins's `masks` output directly from
 * `/Reshape_33` (120x120 logits) and drops the 960x960 `/Resize` + `/Sigmoid` tail.
 * Sets *out_patched=1 and allocates *out_bytes (caller frees with kp_free_buf) on rewrite,
 * or sets *out_patched=0 (*out_bytes=NULL, *out_len=0) when graph does not match. */
KP_API int kp_rtmdet_rewrite_fast120_onnx(
    const uint8_t *in_bytes,
    size_t in_len,
    uint8_t **out_bytes,
    size_t *out_len,
    int *out_patched
);

KP_API kp_rtmdet_t *kp_rtmdet_create(
    const char *model_path,
    const char *device_pref,
    const char *ov_cache_dir,
    int threads,
    int d1_tta
);
KP_API kp_rtmdet_t *kp_rtmdet_create_mock(
    kp_rtmdet_mock_infer_fn infer_fn,
    void *user_ctx,
    int d1_tta
);
KP_API const char *kp_rtmdet_device_name(const kp_rtmdet_t *det);
KP_API void kp_rtmdet_destroy(kp_rtmdet_t *det);
KP_API int kp_rtmdet_detect_u8(
    kp_rtmdet_t *det,
    const uint8_t *gray,
    int w,
    int h,
    int rtl,
    int target_w,
    int target_h,
    int diagonal_panels,
    int split_wide_panels,
    kp_region_list_t *out_regions,
    int *out_bg
);

typedef struct kp_blob_list_t {
    int32_t count;
    int32_t *offsets;
    int32_t *sizes;
    int32_t *rots;
    uint8_t *data;
    int64_t data_len;
} kp_blob_list_t;

typedef struct kp_canvas_list_t {
    int32_t count;
    int32_t *widths;
    int32_t *heights;
    int32_t *rots;
    int64_t *offsets;
    uint8_t *data;
    int64_t data_len;
} kp_canvas_list_t;

KP_API void kp_blob_list_free(kp_blob_list_t *list);
KP_API void kp_canvas_list_free(kp_canvas_list_t *list);
KP_API int kp_natural_compare(const char *a, const char *b);
KP_API int kp_decode_image_mem_to_gray(
    const uint8_t *data,
    size_t len,
    int contrast_preserving_color,
    uint8_t **out_gray,
    int *out_w,
    int *out_h
);
KP_API int kp_encode_image_mem(
    const uint8_t *data,
    size_t len,
    const kp_config_t *cfg,
    kp_rtmdet_t *det,
    int is_cover,
    kp_page_result_t *out_res
);
KP_API int kp_encode_chapter_cached(
    const char *source_path,
    const char *cache_dir,
    const kp_config_t *cfg,
    kp_rtmdet_t *det,
    int workers,
    int is_first_chapter,
    kp_blob_list_t *out_blobs
);
KP_API int kp_encode_chapter_canvases(
    const char *source_path,
    const kp_config_t *cfg,
    kp_rtmdet_t *det,
    int workers,
    int is_first_chapter,
    kp_canvas_list_t *out_canvases
);
KP_API int kp_xtc_build_file(
    const char *output_path,
    const char *title,
    const char *author,
    const char *publisher,
    const char *language,
    const char *const *chapter_names,
    const int *chapter_page_counts,
    int n_chapters,
    const uint8_t *const *page_blobs,
    const int *page_sizes,
    const int *page_rots,
    int n_pages,
    const kp_config_t *cfg,
    int *out_total_pages,
    int64_t *out_bytes
);
KP_API int kp_cbz_build_file(
    const char *output_path,
    const char *title,
    const char *author,
    const char *publisher,
    const char *language,
    const char *const *chapter_names,
    const int *chapter_page_counts,
    int n_chapters,
    const uint8_t *const *page_grays,
    const int *page_widths,
    const int *page_heights,
    const int *page_rots,
    int n_pages,
    const kp_config_t *cfg,
    int *out_total_pages,
    int64_t *out_bytes
);
KP_API int kp_epub_build_file(
    const char *output_path,
    const char *title,
    const char *author,
    const char *publisher,
    const char *language,
    const char *const *chapter_names,
    const int *chapter_page_counts,
    int n_chapters,
    const uint8_t *const *page_grays,
    const int *page_widths,
    const int *page_heights,
    const int *page_rots,
    int n_pages,
    const kp_config_t *cfg,
    int *out_total_pages,
    int64_t *out_bytes
);
KP_API int kp_xtc_inspect_file(
    const char *xtc_path,
    kp_xtc_info_t *out_info,
    kp_xtc_chapter_t **out_chapters,
    int *out_n_chapters
);
#endif /* !__wasm__ */

#ifdef __cplusplus
}
#endif

#endif /* KOMAPRESS_H */
