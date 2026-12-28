/*
 * Komapress Layer 8 Meta-Verification: Automated Mutation-Testing Audit across Layers 1-6.
 *
 * Pure C11 harness that injects targeted first-principles defects (one at a time into an isolated
 * temporary copy of `include/`, `src/`, `tests/`, `formal/` — never touching the working tree!)
 * and certifies that real host CBMC symbolic harnesses (exit code 10) and native C11 test suites
 * kill 100.0% of mutants across the Variational Quotient-Graph, Photometry, Pack, Audit, Preprocess,
 * and Pipeline layers.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    const char *id;
    const char *rel_file;
    const char *target;
    const char *replacement;
    int is_cbmc;
    const char *killer;
} kp_mutant_t;

static const kp_mutant_t MUTANTS[] = {
    /* ---- CBMC Symbolic Verification Killers (18 mutants across all 9 harnesses) ---- */
    {"M01_geo_min2_tie_break_drop", "src/kp_segment.c",
     "if (d_new < cd1 || (d_new == cd1 && k_new < ck1)) {",
     "if (d_new < cd1) {",
     1, "harness_seg_min2_merge_exact"},
    {"M02_geo_min2_demote_bypass", "src/kp_segment.c",
     "if (cd1 < max_dist) {\n            *io_d2 = cd1;\n            *io_k2 = ck1;\n        }",
     "if (0 && cd1 < max_dist) {\n            *io_d2 = cd1;\n            *io_k2 = ck1;\n        }",
     1, "harness_seg_min2_merge_exact"},
    {"M03_geo_min2_oob_guard", "src/kp_segment.c",
     "if (!io_d1 || !io_k1 || !io_d2 || !io_k2 || d_new < 0 || d_new >= max_dist) return 0;",
     "if (!io_d1 || !io_k1 || !io_d2 || !io_k2 || d_new < 0) return 0;",
     1, "harness_seg_min2_merge_exact"},
    {"M04_geo_step_wall_floor", "src/kp_segment.c",
     "int32_t c = (wall_cost < 1) ? 1 : ((wall_cost > 420) ? 420 : wall_cost);",
     "int32_t c = (wall_cost < 0) ? 0 : ((wall_cost > 420) ? 420 : wall_cost);",
     1, "harness_seg_geo_step_metric_exact"},
    {"M05_geo_step_ring_overflow", "src/kp_segment.c",
     "if (!iu && iv) c += (ext_q8 * 960) >> 8;",
     "if (!iu && iv) c += (ext_q8 * 4200) >> 8;",
     1, "harness_seg_geo_step_metric_exact"},
    {"M06_geo_step_trespass_sign", "src/kp_segment.c",
     "if (p_other > pv) {\n        c += (((int32_t)(p_other - pv) * 300) >> 8);\n    }",
     "if (p_other > pv) {\n        c -= (((int32_t)(p_other - pv) * 300) >> 8);\n    }",
     1, "harness_seg_geo_step_metric_exact"},
    {"M07_simplex_pos_clamp_drop", "src/kp_segment.c",
     "out[i] = (val > 0.0f) ? val : 0.0f;",
     "out[i] = val;",
     1, "harness_seg_project_simplex_exact"},
    {"M08_pdhg_dual_clamp_asym", "src/kp_segment.c",
     "float qn = kp_clamp_f(q_old + step_w * (u_u - u_v), -half_w, half_w);",
     "float qn = kp_clamp_f(q_old + step_w * (u_u - u_v), -2.0f * half_w, half_w);",
     1, "harness_seg_pdhg_flux_and_tau_exact"},
    {"M09_pdhg_primal_tau_diverge", "src/kp_segment.c",
     "return 0.98f / (dw > 0.05f ? dw : 0.05f);",
     "return 1.25f / (dw > 0.05f ? dw : 0.05f);",
     1, "harness_seg_pdhg_flux_and_tau_exact"},
    {"M10_photometry_map_round_drop", "src/kp_photometry.c",
     "return (uint8_t)((255 * (v - l_ink) + dyn / 2) / dyn);",
     "return (uint8_t)((255 * (v - l_ink)) / dyn);",
     1, "harness_photometry_affine_and_polarity_exact"},
    {"M11_substrate_rel_hardcoded_dark", "src/kp_photometry.c",
     "if (z_out * 100 < 20 * dyn && outer_med < otsu_thr) {",
     "if (outer_med < 40 && outer_med < otsu_thr) {",
     1, "harness_photometry_affine_and_polarity_exact"},
    {"M12_substrate_rim_guard_loose", "src/kp_photometry.c",
     "&& bright_permille >= 60 && inset_nonbright_permille < 30) {",
     "&& bright_permille >= 60 && inset_nonbright_permille < 120) {",
     1, "harness_photometry_affine_and_polarity_exact"},
    {"M13_sym_bin_d1_mirror_break", "src/kp_internal.h",
     "if (two_c1 > len64) {\n        int64_t mc = len64 - 1LL - (int64_t)c;\n        int mbin = (int)(((2LL * mc + 1LL) * (int64_t)n_bins) / (2LL * len64));\n        return n_bins - 1 - mbin;\n    }",
     "if (two_c1 > len64) {\n        return (int)(((int64_t)c * (int64_t)n_bins) / len64);\n    }",
     1, "harness_sym_bin_and_overflow_exact"},
    {"M14_zip64_comp_sz_oob", "src/kp_photometry.c",
     "if (comp_sz > zlen - data_off || comp_sz > 0xFFFFFFFFULL) return 0;",
     "if (comp_sz > 0xFFFFFFFFULL) return 0;",
     1, "harness_zip64_and_wasm_alloc_bounds_exact"},
    {"M15_wasm_grow_65536_wrap", "src/kp_photometry.c",
     "const uint32_t max_pages = 65535u;",
     "const uint32_t max_pages = 65536u;",
     1, "harness_zip64_and_wasm_alloc_bounds_exact"},
    {"M16_otsu_plateau_midpoint_drop", "src/kp_photometry.c",
     "return (best_lo + best_hi) / 2;",
     "return best_lo;",
     1, "harness_otsu_threshold_exact"},

    /* ---- Native C11 Variational / Pack / Audit / Preprocess / Pipeline Killers (45 mutants) ---- */
    {"M17_nms_inset_scale_guard_drop", "src/kp_segment.c",
     "|| (inter * 100LL >= 82LL * kp_max_i64(1, min_a) && min_a * 100LL >= 55LL * kp_max_i64(1, max_a))) {",
     "|| inter * 100LL >= 82LL * kp_max_i64(1, min_a)) {",
     0, "tests/test_variational_segment.c"},
    {"M18_wrapper_union_dedup_drop", "src/kp_segment.c",
     "if (p_arr[kids[a]].pm[idx] >= 128u) { union_cov++; break; }",
     "if (p_arr[kids[a]].pm[idx] >= 128u) { union_cov++; }",
     0, "tests/test_variational_segment.c"},
    {"M19_oversplit_merge_bypass", "src/kp_segment.c",
     "K = kp_seg_merge_internal_oversplits(p_arr, K, g_eff, is_dark, w, h);",
     "(void)g_eff;",
     0, "tests/test_variational_segment.c"},
    {"M20_frame_crossing_sfx_bypass", "src/kp_seg_atoms.c",
     "if (t_clus_aid[tc] == 0 && n_atoms + 1 >= max_atoms) continue;",
     "if (1 || (t_clus_aid[tc] == 0 && n_atoms + 1 >= max_atoms)) continue;",
     0, "tests/test_variational_segment.c"},
    {"M21_clean_gutter_unbroken_frame_drop", "src/kp_segment.c",
     "if ((wall_lo && wall_hi) || (wall_lo && bleed_hi) || (wall_hi && bleed_lo)) continue;",
     "if (0 && wall_lo && wall_hi) continue;",
     0, "tests/test_variational_segment.c"},
    {"M22_clean_gutter_bubble_guard_drop", "src/kp_segment.c",
     "if (kp_cut_slices_bubble_u8(g_eff, w, h, axis, abs_lo, abs_hi, span_lo, span_hi)) continue;",
     "if (0 && kp_cut_slices_bubble_u8(g_eff, w, h, axis, abs_lo, abs_hi, span_lo, span_hi)) continue;",
     0, "tests/test_variational_segment.c"},
    {"M23_forbid_bg_non_erasure_drop", "src/kp_segment.c",
     "forbid_bg[i] = 1u;",
     "forbid_bg[i] = 0u;",
     0, "tests/test_variational_segment.c"},
    {"M24_any_near_unbounded_reclaim", "src/kp_segment.c",
     "int any_near = (p_max >= 0.05f) ? 1 : 0;",
     "int any_near = 1; (void)p_max;",
     0, "tests/test_variational_segment.c"},
    {"M25_clean_gutter_d1_midline_asym", "src/kp_segment.c",
     "int mid = (axis == 1 && !rtl) ? ((abs_lo + abs_hi + 1) / 2) : ((abs_lo + abs_hi) / 2);",
     "int mid = (abs_lo + abs_hi) / 2;",
     0, "tests/test_variational_segment.c"},
    {"M26_inset_over_host_suppress_drop", "src/kp_segment.c",
     "is_inset[a][b] = 1u;",
     "is_inset[a][b] = 0u;",
     0, "tests/test_variational_segment.c"},
    {"M27_pack_scale_harmony_cap_drop", "src/kp_pack.c",
     "if (k > 1 && 1.60 * min_cap < eff_max_z) eff_max_z = 1.60 * min_cap;",
     "if (0 && k > 1 && 1.60 * min_cap < eff_max_z) eff_max_z = 1.60 * min_cap;",
     0, "tests/test_audit_and_regress.c"},
    {"M28_audit_mask_erased_ink_drop", "src/kp_audit.c",
     "uint8_t e = (fg && in_box[i] && !cov[i]) ? 1u : 0u;",
     "uint8_t e = 0u; (void)fg;",
     0, "tests/test_audit_and_regress.c"},
    {"M29_audit_hybrid_arbiter_rescue_drop", "src/kp_audit.c",
     "if (kp_split_clean_gutters_u8(g_eff, w, h, eff_bg, rtl, &sym_regs) == 0\n            && sym_regs.count >= 2) {",
     "if (0 && kp_split_clean_gutters_u8(g_eff, w, h, eff_bg, rtl, &sym_regs) == 0\n            && sym_regs.count >= 2) {",
     0, "tests/test_audit_and_regress.c"},
    {"M30_folio_sparse_flyleaf_guard_drop", "src/kp_preprocess.c",
     "if (ph.substrate_kind == KP_SUBSTRATE_FLAT) {",
     "if (0 && ph.substrate_kind == KP_SUBSTRATE_FLAT) {",
     0, "tests/test_audit_and_regress.c"},
    {"M31_pipeline_post_preprocess_blank_drop", "src/kp_pipeline.c",
     "if (cfg->skip_blank_pages && is_blank_page_u8(bp, bw, bh) == 1) {",
     "if (0 && cfg->skip_blank_pages && is_blank_page_u8(bp, bw, bh) == 1) {",
     0, "tests/test_audit_and_regress.c"},
    {"M32_photometry_ramp_step_guard_drop", "src/kp_photometry.c",
     "if (best_step_sse < 0.70 * sse_plane\n        || best_3step_sse < 0.30 * sse_plane\n        || best_4step_sse < 0.45 * sse_plane) return;",
     "if (0 && best_step_sse < 0.70 * sse_plane && best_3step_sse < 0.30 * sse_plane && best_4step_sse < 0.45 * sse_plane) return;",
     0, "tests/test_variational_segment.c"},
    {"M33_walls_double_border_bridge_drop", "src/kp_seg_walls.c",
     "? kp_seg_wall_has_double_bridge(g_eff, is_dark, w, h, is_vert, best_wp, wp, span_lo, span_hi)",
     "? 0",
     0, "tests/test_variational_segment.c"},
    {"M34_walls_cavity_symmetric_rival_drop", "src/kp_seg_walls.c",
     "int8_t tag = (int8_t)(clean_cavs[ci].dom | 64);",
     "int8_t tag = (int8_t)-1;",
     0, "tests/test_variational_segment.c"},
    {"M35_atoms_edt_hatch_open_drop", "src/kp_seg_atoms.c",
     "pseed[pi] = (uint8_t)((pedt[pi] > 2) ? 0u : 1u);",
     "pseed[pi] = 0u;",
     0, "tests/test_variational_segment.c"},
    {"M36_photometry_dark_fullrange_toe_drop", "src/kp_photometry.c",
     "int dark_already_clean = (sk == KP_SUBSTRATE_DARK && l_ink <= 24 && l_paper >= 215);",
     "int dark_already_clean = 0;",
     0, "tests/test_variational_segment.c"},
    {"M37_walls_double_bridge_gutter_leak", "src/kp_seg_walls.c",
     "if (!wp_ink) break;",
     "if (0 && !wp_ink) break;",
     0, "tests/test_variational_segment.c"},
    {"M38_walls_crossed_borderless_drop", "src/kp_seg_walls.c",
     "if (ac < bc) drop_wall[a][sa] = 1u;",
     "if (0 && ac < bc) drop_wall[a][sa] = 1u;",
     0, "tests/test_variational_segment.c"},
    {"M39_atoms_thin_rim_8conn_drop", "src/kp_seg_atoms.c",
     "if (nx >= 0 && nx < tw && ny >= 0 && ny < th) continue;",
     "if ((dx != 0 && dy != 0) || (nx >= 0 && nx < tw && ny >= 0 && ny < th)) continue;",
     0, "tests/test_variational_segment.c"},
    {"M40_walls_pass2b_lanczos_tail_drop", "src/kp_seg_walls.c",
     "if (p_arr[k].pm[idx] < 32u) { pen = off; break; }",
     "if (p_arr[k].pm[idx] == 0u) { pen = off; break; }",
     0, "tests/test_variational_segment.c"},
    {"M41_walls_double_bridge_tjunc_leak", "src/kp_seg_walls.c",
     "/* Genuine concentric double-border corner is an L-corner (`wp` stops past `s`),\n                 * NOT a staggered 3-panel T-junction where `wp` runs unbroken into another panel! */\n                int term_end = 0;",
     "int term_end = 1;",
     0, "tests/test_variational_segment.c"},
    {"M42_walls_backface_single_sided_drop", "src/kp_seg_walls.c",
     "if (better) {\n                        rec_has[b][opp] = 1u;",
     "if (0 && better) {\n                        rec_has[b][opp] = 1u;",
     0, "tests/test_variational_segment.c"},
    {"M43_walls_tb_bleed_tiebreak_drop", "src/kp_seg_walls.c",
     "if (a_oth == 0 && b_oth >= 1) drop_wall[a][sa] = 1u;",
     "if (0 && a_oth == 0 && b_oth >= 1) drop_wall[a][sa] = 1u;",
     0, "tests/test_variational_segment.c"},
    {"M44_walls_interior_empty_early_break", "src/kp_seg_walls.c",
     "if (empty_after >= 16 && d >= 0) break;",
     "if (empty_after >= 16) break;",
     0, "tests/test_variational_segment.c"},
    {"M45_walls_rec_corner_conn_drop", "src/kp_seg_walls.c",
     "if (b_corners < 1) continue;",
     "if (0 && b_corners < 1) continue;",
     0, "tests/test_variational_segment.c"},
    {"M46_walls_strip_nbr_la24_drop", "src/kp_seg_walls.c",
     "for (int la = 1; la <= 24 && !hit_nbr; la++) {",
     "for (int la = 1; la <= 6 && !hit_nbr; la++) {",
     0, "tests/test_variational_segment.c"},
    {"M47_walls_rec_max_b_wt_drop", "src/kp_seg_walls.c",
     "for (int st = 1; st < kp_min_i(8, max_b_wt); st++) {",
     "for (int st = 1; st <= 8; st++) {",
     0, "tests/test_variational_segment.c"},
    {"M48_seg_closed_brd_dirichlet_drop", "src/kp_segment.c",
     "dirichlet[idx] = (int8_t)(m + 1);",
     "(void)gv;",
     0, "tests/test_variational_segment.c"},
    {"M49_walls_pass2b_nzbox_update_drop", "src/kp_seg_walls.c",
     "if (py_m < p_arr[m].nz_box.y0) p_arr[m].nz_box.y0 = py_m;",
     "(void)py_m;",
     0, "tests/test_variational_segment.c"},
    {"M50_seg_dirichlet_inward_back_drop", "src/kp_segment.c",
     "if (kp_feat_b1k(feat[i_inA]) != (int8_t)m || feat[i_inA].b1v < 48u || feat[i_inA].b2v != 0u) continue;\n"
     "                if (kp_feat_b1k(feat[i_inB]) != (int8_t)m || feat[i_inB].b1v < 48u || feat[i_inB].b2v != 0u) continue;\n"
     "                int has_core_in = (feat[i_inA].b1v >= 180u && feat[i_inB].b1v >= 180u);\n"
     "                if (!has_core_in) {\n"
     "                    for (int io = 3; io <= 10; io++) {\n"
     "                        int cp_c = wp + (wth + io) * in_s;\n"
     "                        if (cp_c < 0 || cp_c >= lim) break;\n"
     "                        size_t i_c = is_v ? ((size_t)s * (size_t)w + (size_t)cp_c)\n"
     "                                          : ((size_t)cp_c * (size_t)w + (size_t)s);\n"
     "                        if (kp_feat_b1k(feat[i_c]) != (int8_t)m || feat[i_c].b1v < 48u || feat[i_c].b2v != 0u) break;\n"
     "                        if (feat[i_c].b1v >= 180u) { has_core_in = 1; break; }\n"
     "                    }\n"
     "                }\n"
     "                if (!has_core_in) continue;",
     "(void)i_inA; (void)i_inB;",
     0, "tests/test_variational_segment.c"},
    {"M51_walls_pass2b_narrow_strip_drop", "src/kp_seg_walls.c",
     "int max_pen = kp_min_i(36, kp_max_i(24, m_span - 8));",
     "int max_pen = kp_min_i(36, kp_max_i(24, m_span / 2));",
     0, "tests/test_variational_segment.c"},
    {"M52_walls_rec_trunc_perp_ink_drop", "src/kp_seg_walls.c",
     "} else if (dist_out >= -16 && dist_out < -2) {",
     "} else if (0 && dist_out >= -16 && dist_out < -2) {",
     0, "tests/test_variational_segment.c"},
    {"M53_walls_rec_bleed_2w_drop", "src/kp_seg_walls.c",
     "int b_bleed_2w = (thin_tot[b] == 1 && wall_pos[b][side] >= 0 && wall_is_thin[b][side]",
     "int b_bleed_2w = (0 && thin_tot[b] == 1 && wall_pos[b][side] >= 0 && wall_is_thin[b][side]",
     0, "tests/test_variational_segment.c"},
    {"M54_walls_rec_bleed_2w_bulge_o6_drop", "src/kp_seg_walls.c",
     "if (p_arr[k].pm[i_o6] >= 128u) k_bulge_cnt++;",
     "if (p_arr[k].pm[i_o2] >= 128u) k_bulge_cnt++;",
     0, "tests/test_variational_segment.c"},
    /* ---- v4.0.1 Regression, Bounds & Universal Packing Killers (M55..M63) ---- */
    {"M55_pack_margin_note_tiny_clamp_drop", "src/kp_pack.c",
     "int dw = kp_clamp_i(kp_round_half_even_d((double)blk_w * sc), 1, kp_min_i(text_w, vis_w));",
     "int dw = kp_clamp_i(kp_round_half_even_d((double)blk_w * sc), 32, text_w);",
     0, "tests/test_layout_and_pack.c"},
    {"M56_seg_geo_gate_reach_k2_drop", "src/kp_segment.c",
     "if (k == (int)k2 && d2 < KP_GEO_MAX_DIST) {",
     "if (d2 < KP_GEO_MAX_DIST) { (void)k2;",
     0, "tests/test_variational_segment.c"},
    {"M57_audit_hybrid_whole_collapse_guard_drop", "src/kp_audit.c",
     "int allow_sym = (sym_regs.count >= 2) ? (sym_sc < ml_sc && sym_sc < 1e8)\n"
     "                                              : (sym_sc < ml_sc && sym_sc < 1e8 && ml_sc >= 20.0);",
     "int allow_sym = (sym_sc < ml_sc && sym_sc < 1e8);",
     0, "tests/test_audit_and_regress.c"},
    {"M58_photometry_otsu_total_overflow_guard_drop", "src/kp_photometry.c",
     "if (!hist256 || total <= 1 || total > (int64_t)INT_MAX) return 128;",
     "if (!hist256 || total <= 1) return 128;",
     1, "harness_otsu_threshold_exact"},
    {"M59_photometry_region_build_mask_bounds_drop", "src/kp_photometry.c",
     "|| (int64_t)regs[i].mask_offset + (int64_t)regs[i].mask_w * (int64_t)regs[i].mask_h > (int64_t)masks_len) {",
     "|| 0) {",
     1, "harness_region_list_build_bounds_exact"},
    {"M60_preprocess_skew_canon_drop", "src/kp_preprocess.c",
     "if (kp_canonicalize_photometry_u8(sm, tw, th, &ph, sm_canon) == 1) {",
     "if (0 && kp_canonicalize_photometry_u8(sm, tw, th, &ph, sm_canon) == 1) {",
     0, "tests/test_preprocess.c"},
    {"M61_pack_composite_overlap_drop", "src/kp_pack.c",
     "if (k >= 2 && kp_solve_composite_c(boxes4, n, i, k, rtl, max_z, target_w, target_h,",
     "if (0 && k >= 2 && kp_solve_composite_c(boxes4, n, i, k, rtl, max_z, target_w, target_h,",
     0, "tests/test_layout_and_pack.c"},
    {"M62_pack_grid2_row_order_drop", "src/kp_pack.c",
     "if (layout_id == KP_LAYOUT_GRID_TOP2 && (k == 3 || k == 4)) {",
     "if (0 && layout_id == KP_LAYOUT_GRID_TOP2 && (k == 3 || k == 4)) {",
     0, "tests/test_layout_and_pack.c"},
    {"M63_pack_composite_intruder_guard_drop", "src/kp_pack.c",
     "if (!kp_boxes_nonmember_intrusion_ok(all_boxes4, n, start, k, st.ux0, st.uy0, st.ux1, st.uy1, 120, 60)) return 0;",
     "if (0 && !kp_boxes_nonmember_intrusion_ok(all_boxes4, n, start, k, st.ux0, st.uy0, st.ux1, st.uy1, 120, 60)) return 0;",
     0, "tests/test_layout_and_pack.c"},
};

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static char *read_all(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    buf[nr] = '\0';
    fclose(fp);
    if (out_len) *out_len = nr;
    return buf;
}

static int write_all(const char *path, const char *buf, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t nw = fwrite(buf, 1, len, fp);
    fclose(fp);
    return (nw == len) ? 0 : -1;
}

static int run_cbmc_mutant(const char *base, const char *fn) {
    const char *unit = (strncmp(fn, "harness_seg_", 12) == 0) ? "src/kp_segment.c" : "src/kp_photometry.c";
    int unwind = (strcmp(fn, "harness_otsu_threshold_exact") == 0) ? 260 : 8;

    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
             "cbmc '%s/formal/cbmc_harnesses.c' '%s/%s' "
             "-I'%s/src' -I'%s/include' -DKP_DISABLE_AVX2 --object-bits 12 "
             "--bounds-check --pointer-check --signed-overflow-check --div-by-zero-check "
             "--unwinding-assertions --unwind %d --function '%s' >/dev/null 2>&1",
             base, base, unit, base, base, unwind, fn);
    int st = system(cmd);
    if (!WIFEXITED(st)) return -1;
    int ec = WEXITSTATUS(st);
    if (ec == 10) return 1; /* CBMC VERIFICATION FAILED -> mutant killed! */
    if (ec == 0) return 0;  /* CBMC VERIFICATION SUCCESSFUL -> mutant survived! */
    return -1;              /* Tool missing (127) or compile/parse error (6) -> ERROR! */
}

static const char *CORE_UNITS[] = {
    "kp_audit", "kp_dither", "kp_image", "kp_pack", "kp_photometry",
    "kp_pipeline", "kp_preprocess", "kp_seg_atoms", "kp_seg_walls", "kp_segment", "kp_vision", "kp_xtc"
};
static const size_t N_CORE_UNITS = sizeof(CORE_UNITS) / sizeof(CORE_UNITS[0]);

static int run_ctest_mutant(const char *base, const char *obj_dir, const char *mut_rel, const char *test_rel, size_t idx) {
    char cmd[4096];
    char mut_obj[640] = "";
    char skip_unit[64] = "";

    /* If mut_rel is src/kp_X.c, recompile ONLY that one .c file and link with precompiled objects! */
    if (strncmp(mut_rel, "src/kp_", 7) == 0) {
        const char *slash = strrchr(mut_rel, '/');
        const char *dot = strrchr(mut_rel, '.');
        if (slash && dot && dot > slash + 1) {
            snprintf(skip_unit, sizeof(skip_unit), "%.*s", (int)(dot - (slash + 1)), slash + 1);
            snprintf(mut_obj, sizeof(mut_obj), "%s/mut_%zu.o", base, idx);
            snprintf(cmd, sizeof(cmd),
                     "gcc -O2 -std=c11 -ffp-contract=off -I'%s/src' -I'%s/include' -c '%s/%s' -o '%s' 2>'%s/compile_%zu.err'",
                     base, base, base, mut_rel, mut_obj, base, idx);
            if (system(cmd) != 0) return -1;
        }
    }

    char link_objs[2048] = "";
    size_t off = 0;
    for (size_t u = 0; u < N_CORE_UNITS; u++) {
        if (skip_unit[0] && strcmp(CORE_UNITS[u], skip_unit) == 0) {
            off += (size_t)snprintf(link_objs + off, sizeof(link_objs) - off, " '%s'", mut_obj);
        } else {
            off += (size_t)snprintf(link_objs + off, sizeof(link_objs) - off, " '%s/%s.o'", obj_dir, CORE_UNITS[u]);
        }
    }
    /* Include host runtime sources for test_hybrid_runtime.c */
    char extra_src[512] = "";
    if (strstr(test_rel, "test_hybrid_runtime")) {
        snprintf(extra_src, sizeof(extra_src), "'%s/src/host/kp_rtmdet.c' '%s/src/host/kp_codec.c'", base, base);
    }

    char bin_path[640];
    snprintf(bin_path, sizeof(bin_path), "%s/mut_test_%zu", base, idx);
    snprintf(cmd, sizeof(cmd),
             "gcc -O2 -std=c11 -ffp-contract=off -I'%s/src' -I'%s/include' -I'%s/tests' "
             "%s %s '%s/%s' -lm -ldl -o '%s' 2>'%s/compile_%zu.err'",
             base, base, base, link_objs, extra_src, base, test_rel, bin_path, base, idx);
    if (system(cmd) != 0) {
        fprintf(stderr, "[ERROR] Mutant %zu failed to compile (%s)\n", idx, test_rel);
        return -1;
    }
    snprintf(cmd, sizeof(cmd), "'%s' >/dev/null 2>&1", bin_path);
    int st = system(cmd);
    return (!WIFEXITED(st) || WEXITSTATUS(st) != 0) ? 1 : 0;
}

int main(void) {
    double t0 = now_sec();
    size_t n_mut = sizeof(MUTANTS) / sizeof(MUTANTS[0]);
    printf("=== Komapress Layer 8 Meta-Verification (Automated Mutation Audit: %zu Mutants) ===\n", n_mut);

    if (system("command -v cbmc >/dev/null 2>&1") != 0) {
        fprintf(stderr, "[FAIL] cbmc not found in PATH — cannot certify CBMC mutants\n");
        return 1;
    }

    char tmp_dir[] = "/tmp/kp_mutate_XXXXXX";
    if (!mkdtemp(tmp_dir)) {
        fprintf(stderr, "[FAIL] mkdtemp failed\n");
        return 1;
    }
    char cmd[4096];
    snprintf(cmd, sizeof(cmd), "mkdir -p '%s/objs' && cp -r include src tests formal '%s/'", tmp_dir, tmp_dir);
    if (system(cmd) != 0) {
        fprintf(stderr, "[FAIL] Failed to stage isolated mutation workspace\n");
        return 1;
    }

    char obj_dir[512];
    snprintf(obj_dir, sizeof(obj_dir), "%s/objs", tmp_dir);
    for (size_t u = 0; u < N_CORE_UNITS; u++) {
        snprintf(cmd, sizeof(cmd),
                 "gcc -O2 -std=c11 -ffp-contract=off -I'%s/src' -I'%s/include' -c '%s/src/%s.c' -o '%s/%s.o'",
                 tmp_dir, tmp_dir, tmp_dir, CORE_UNITS[u], obj_dir, CORE_UNITS[u]);
        if (system(cmd) != 0) {
            fprintf(stderr, "[FAIL] Precompile failed for %s\n", CORE_UNITS[u]);
            return 1;
        }
    }

    enum { MAX_MUTANTS = 128 };
    if (n_mut > MAX_MUTANTS) {
        fprintf(stderr, "[FAIL] Too many mutants (%zu > %d)\n", n_mut, MAX_MUTANTS);
        return 1;
    }
    int results[MAX_MUTANTS];
    double dts[MAX_MUTANTS];
    for (size_t i = 0; i < n_mut; i++) { results[i] = -1; dts[i] = 0.0; }

    const size_t MAX_JOBS = 8;
    size_t next_idx = 0;
    size_t active = 0;
    pid_t pids[MAX_MUTANTS] = {0};
    size_t pid_idx[MAX_MUTANTS] = {0};

    while (next_idx < n_mut || active > 0) {
        while (next_idx < n_mut && active < MAX_JOBS) {
            size_t i = next_idx++;
            pid_t pid = fork();
            if (pid == 0) {
                char wdir[128];
                snprintf(wdir, sizeof(wdir), "%s/w_%zu", tmp_dir, i);
                char wcmd[2048];
                snprintf(wcmd, sizeof(wcmd), "mkdir -p '%s' && cp -r '%s/include' '%s/src' '%s/tests' '%s/formal' '%s/'",
                         wdir, tmp_dir, tmp_dir, tmp_dir, tmp_dir, wdir);
                if (system(wcmd) != 0) _exit(2);

                const kp_mutant_t *m = &MUTANTS[i];
                char fpath[640];
                snprintf(fpath, sizeof(fpath), "%s/%s", wdir, m->rel_file);
                size_t orig_len = 0;
                char *orig = read_all(fpath, &orig_len);
                if (!orig) _exit(2);
                const char *hit = strstr(orig, m->target);
                if (!hit || strstr(hit + 1, m->target) != NULL) { free(orig); _exit(3); }
                size_t pre = (size_t)(hit - orig);
                size_t tlen = strlen(m->target);
                size_t rlen = strlen(m->replacement);
                size_t mlen = orig_len - tlen + rlen;
                char *mut = (char *)malloc(mlen + 1u);
                if (!mut) { free(orig); _exit(2); }
                memcpy(mut, orig, pre);
                memcpy(mut + pre, m->replacement, rlen);
                memcpy(mut + pre + rlen, orig + pre + tlen, orig_len - pre - tlen);
                mut[mlen] = '\0';
                write_all(fpath, mut, mlen);
                free(mut);
                free(orig);

                double mt0 = now_sec();
                int res = m->is_cbmc ? run_cbmc_mutant(wdir, m->killer)
                                     : run_ctest_mutant(wdir, obj_dir, m->rel_file, m->killer, i);
                double dt = now_sec() - mt0;
                char rpath[640];
                snprintf(rpath, sizeof(rpath), "%s/res_%zu.txt", tmp_dir, i);
                FILE *rf = fopen(rpath, "w");
                if (rf) { fprintf(rf, "%d %.3f\n", res, dt); fclose(rf); }
                snprintf(wcmd, sizeof(wcmd), "rm -rf '%s'", wdir);
                if (system(wcmd) != 0) {}
                _exit(0);
            } else if (pid > 0) {
                pids[active] = pid;
                pid_idx[active] = i;
                active++;
            } else {
                fprintf(stderr, "[FAIL] fork failed\n");
                return 1;
            }
        }
        int status = 0;
        pid_t done = wait(&status);
        if (done > 0) {
            for (size_t a = 0; a < active; a++) {
                if (pids[a] == done) {
                    size_t idx = pid_idx[a];
                    char rpath[640];
                    snprintf(rpath, sizeof(rpath), "%s/res_%zu.txt", tmp_dir, idx);
                    FILE *rf = fopen(rpath, "r");
                    if (rf) {
                        if (fscanf(rf, "%d %lf", &results[idx], &dts[idx]) != 2) {
                            results[idx] = -1;
                        }
                        fclose(rf);
                    }
                    pids[a] = pids[active - 1];
                    pid_idx[a] = pid_idx[active - 1];
                    active--;
                    break;
                }
            }
        }
    }

    size_t killed = 0, survivors = 0, errors = 0;
    for (size_t i = 0; i < n_mut; i++) {
        const kp_mutant_t *m = &MUTANTS[i];
        if (results[i] == 1) {
            killed++;
            printf("  [KILLED]   %s (by %s in %.2fs)\n", m->id, m->killer, dts[i]);
        } else if (results[i] == 0) {
            survivors++;
            printf("  [SURVIVED] %s (NOT caught by %s!)\n", m->id, m->killer);
        } else {
            errors++;
            printf("  [ERROR]    %s (rc=%d)\n", m->id, results[i]);
        }
    }

    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", tmp_dir);
    if (system(cmd) != 0) {}

    printf("Mutation Kill Rate: %zu/%zu (%.1f%%) in %.1fs\n",
           killed, n_mut, 100.0 * (double)killed / (double)n_mut, now_sec() - t0);
    if (errors > 0 || survivors > 0) {
        fprintf(stderr, "[FAIL] Mutation audit failed (survivors=%zu, errors=%zu)\n", survivors, errors);
        return 1;
    }
    printf("[PASS] 100%% mutation kill rate certified across Layers 1-6!\n");
    return 0;
}
