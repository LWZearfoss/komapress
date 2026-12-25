"""Single-source mandatory C11 accelerator loader and ctypes bindings for komapress."""

from __future__ import annotations

import ctypes
import math
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np

_LIB: ctypes.CDLL | None = None
_LOAD_LOCK = threading.Lock()

_U8P = ctypes.POINTER(ctypes.c_uint8)
_I8P = ctypes.POINTER(ctypes.c_int8)
_I32P = ctypes.POINTER(ctypes.c_int)
_I32T_P = ctypes.POINTER(ctypes.c_int32)
_F32P = ctypes.POINTER(ctypes.c_float)
_F64P = ctypes.POINTER(ctypes.c_double)
_INT = ctypes.c_int
_FLT = ctypes.c_float
_DBL = ctypes.c_double


class _KpRegion(ctypes.Structure):
    _fields_ = [
        ("x0", ctypes.c_int32),
        ("y0", ctypes.c_int32),
        ("x1", ctypes.c_int32),
        ("y1", ctypes.c_int32),
        ("poly_offset", ctypes.c_int32),
        ("poly_count", ctypes.c_int32),
        ("mask_offset", ctypes.c_int32),
        ("mask_w", ctypes.c_int32),
        ("mask_h", ctypes.c_int32),
    ]


class _KpRegionList(ctypes.Structure):
    _fields_ = [
        ("regions", ctypes.POINTER(_KpRegion)),
        ("count", ctypes.c_int32),
        ("poly_xy", _F64P),
        ("poly_xy_len", ctypes.c_int32),
        ("masks_u8", _U8P),
        ("masks_len", ctypes.c_int32),
    ]


class _KpXtcInfo(ctypes.Structure):
    _fields_ = [
        ("bit_depth", ctypes.c_int32),
        ("version_major", ctypes.c_int32),
        ("version_minor", ctypes.c_int32),
        ("page_count", ctypes.c_int32),
        ("read_direction", ctypes.c_int32),
        ("width", ctypes.c_int32),
        ("height", ctypes.c_int32),
        ("chapter_count", ctypes.c_int32),
        ("has_thumbnails", ctypes.c_int32),
        ("thumb_width", ctypes.c_int32),
        ("thumb_height", ctypes.c_int32),
        ("thumb_offset", ctypes.c_uint64),
        ("title", ctypes.c_char * 129),
        ("author", ctypes.c_char * 65),
        ("publisher", ctypes.c_char * 33),
        ("language", ctypes.c_char * 17),
    ]


class _KpScreenAudit(ctypes.Structure):
    _fields_ = [
        ("screen_index", ctypes.c_int32),
        ("layout", ctypes.c_int32),
        ("stroke_survival_frac", ctypes.c_double),
        ("stroke_seed_px", ctypes.c_int32),
        ("rendered_fg_frac", ctypes.c_double),
        ("is_washed_out", ctypes.c_int32),
        ("is_crushed", ctypes.c_int32),
        ("is_near_empty", ctypes.c_int32),
        ("center_offset_x_frac", ctypes.c_double),
        ("center_offset_y_frac", ctypes.c_double),
        ("footer_collision_px", ctypes.c_int32),
        ("footer_text_collision_px", ctypes.c_int32),
        ("footer_legible", ctypes.c_int32),
    ]


class _KpPageAudit(ctypes.Structure):
    _fields_ = [
        ("half_index", ctypes.c_int32),
        ("status", ctypes.c_int32),
        ("bg_val", ctypes.c_int32),
        ("n_boxes", ctypes.c_int32),
        ("n_screens", ctypes.c_int32),
        ("is_wide_spread", ctypes.c_int32),
        ("spread_seam_bisected_text", ctypes.c_int32),
        ("spread_seam_ink_frac", ctypes.c_double),
        ("spread_missed_gutter", ctypes.c_int32),
        ("raw_dropped_px", ctypes.c_int32),
        ("detached_cc_count", ctypes.c_int32),
        ("detached_px", ctypes.c_int32),
        ("detached_max_cc_px", ctypes.c_int32),
        ("ink_coverage_frac", ctypes.c_double),
        ("duplicate_ink_px", ctypes.c_int32),
        ("duplicate_ink_frac", ctypes.c_double),
        ("duplicate_max_cc_px", ctypes.c_int32),
        ("bisected_text_ccs", ctypes.c_int32),
        ("bisected_bubbles", ctypes.c_int32),
        ("box_unsplit_h_gutters", ctypes.c_int32),
        ("box_unsplit_v_gutters", ctypes.c_int32),
        ("worst_box_unsplit_gutters", ctypes.c_int32),
        ("order_inversions", ctypes.c_int32),
        ("mirror_symmetric", ctypes.c_int32),
        ("min_effective_scale", ctypes.c_double),
        ("max_scale_disparity", ctypes.c_double),
        ("min_screen_fill", ctypes.c_double),
        ("max_box_empty_margin_frac", ctypes.c_double),
        ("offcenter_box_count", ctypes.c_int32),
        ("trim_ink_lost_px", ctypes.c_int32),
        ("folio_pruned_px", ctypes.c_int32),
        ("folio_fp_risk", ctypes.c_int32),
        ("surviving_folio_suspect", ctypes.c_int32),
        ("min_stroke_survival", ctypes.c_double),
        ("any_washed_out", ctypes.c_int32),
        ("any_crushed", ctypes.c_int32),
        ("any_near_empty", ctypes.c_int32),
        ("max_center_offset_x", ctypes.c_double),
        ("max_footer_collision_px", ctypes.c_int32),
        ("max_footer_text_collision_px", ctypes.c_int32),
        ("all_footers_legible", ctypes.c_int32),
        ("issue_flags", ctypes.c_uint32),
        ("defect_score", ctypes.c_double),
    ]


_REG_LIST_P = ctypes.POINTER(_KpRegionList)
_XTC_INFO_P = ctypes.POINTER(_KpXtcInfo)
_SCREEN_AUDIT_P = ctypes.POINTER(_KpScreenAudit)
_PAGE_AUDIT_P = ctypes.POINTER(_KpPageAudit)
_U32P = ctypes.POINTER(ctypes.c_uint32)
_CHAR_PP = ctypes.POINTER(ctypes.c_char_p)
_U8_PP = ctypes.POINTER(_U8P)
_U64P = ctypes.POINTER(ctypes.c_uint64)
_VOID_FUNCS = {"kp_region_list_free", "kp_free_buf"}
_DBL_FUNCS = {"kp_audit_score_page"}

_SIGNATURES: dict[str, list[object]] = {
    # Dither, bitplane codecs & overlays (csrc/kp_dither.c)
    "floyd_serp_to_xtg": [_U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "atkinson_serp_to_xtg": [_U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "ostromoukhov_serp_to_xtg": [_U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "hybrid_bubble_clean_to_xtg": [_U8P, _U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "hybrid_ostromoukhov_bubble_clean_to_xtg": [_U8P, _U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "floyd_lut_to_xtg": [_U8P, _U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "atkinson_lut_to_xtg": [_U8P, _U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "ostromoukhov_lut_to_xtg": [_U8P, _U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "hybrid_floyd_lut_to_xtg": [_U8P, _U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "hybrid_ostro_lut_to_xtg": [_U8P, _U8P, _U8P, _INT, _INT, _FLT, _FLT],
    "floyd_serp_to_xth": [_U8P, _U8P, _INT, _INT, _FLT],
    "dither_lut_to_xth": [_U8P, _U8P, _U8P, _INT, _INT, _INT, _FLT, _F32P],
    "decode_xtg_to_u8": [_U8P, _U8P, _INT, _INT],
    "decode_xth_to_u8": [_U8P, _U8P, _INT, _INT],
    "render_page_number_chip_u8": [_INT, _INT, _U8P, _I32P, _I32P, _INT],
    "stamp_overlay_c": [
        _U8P, _INT, _INT, _INT, _INT, _INT, _INT, _I32P, _INT, _INT,
        _INT, _INT, _INT, _INT, _INT, _INT, _INT, _INT, _INT,
    ],
    "kp_gamma_lut_u8": [_DBL, _U8P],
    "kp_rotate_xtg_bits_90": [_U8P, _INT, _INT, _INT, _U8P],
    "kp_render_canvas_to_page_u8": [
        _U8P, _INT, _INT, _INT, _INT, _INT, _INT, _DBL, _FLT, _FLT, _F32P, _INT, _U8P, _INT,
    ],
    # Vision, morphology, CCL & geometry (csrc/kp_vision.c)
    "box_project_u8": [_U8P, _U8P, _INT, _INT, _INT, _INT, _INT, _INT, _I32P, _I32P, _I32P, _I32P, _I32P],
    "cc_find_bboxes": [_U8P, _INT, _INT, _INT, _INT, _I32P, _INT],
    "cc_find_bboxes_subbox_ds": [_U8P, _INT, _INT, _INT, _INT, _INT, _INT, _INT, _INT, _INT, _I32P, _INT],
    "cc_label_u8": [_U8P, _INT, _INT, _I32T_P, _I32P, _INT],
    "flood_fill_exterior_u8": [_U8P, _U8P, _U8P, _INT, _INT],
    "dilate_u8_c": [_U8P, _U8P, _INT, _INT, _INT],
    "hist_u8_rect": [_U8P, _INT, _INT, _INT, _INT, _INT, _INT, _I32T_P],
    "lut_apply_u8": [_U8P, _U8P, _U8P, _INT],
    "radon_coarse_u8": [_U8P, _U8P, _INT, _INT, _F32P, _INT, _INT, _INT, _INT, _INT, _INT, _F32P, _I32P, _I32P, _INT],
    "skew_gutter_scores_u8": [_U8P, _INT, _INT, _INT, _INT, _INT, _F32P, _F32P, _INT, _I32P],
    "radon_downsample_u8": [_U8P, _INT, _INT, _INT, _INT, _INT, _U8P],
    "folio_cluster_bboxes": [_I32P, _INT, _INT, _I32P],
    "radon_sample_strip_u8": [_U8P, _INT, _INT, _INT, _INT, _I32P, _I32P, _INT, _INT, _INT, _U8P, _F32P],
    # Image resampling & preprocessing (csrc/kp_image.c)
    "resize_u8_separable": [_U8P, _INT, _INT, _INT, _U8P, _INT, _INT, _INT, _INT],
    "descreen_halftone_u8": [_U8P, _U8P, _INT, _INT, _INT],
    "flat_field_spine_u8": [_U8P, _U8P, _INT, _INT],
    "rotate_small_angle_u8": [_U8P, _INT, _INT, _U8P, _INT, _INT, _FLT, _FLT, _INT],
    "decolorize_contrast_preserving_u8": [_U8P, _INT, _INT, _INT, _INT, _U8P],
    "normalize_levels_u8": [_U8P, _U8P, _INT, _INT],
    "is_blank_page_u8": [_U8P, _INT, _INT],
    "infer_canvas_bg_u8": [_U8P, _INT, _INT],
    "strip_scanner_edge_lines_u8": [_U8P, _INT, _INT, _INT],
    "trim_margins_box_u8": [_U8P, _INT, _INT, _FLT, _INT, _I32P],
    # Geometry & preprocessing (csrc/kp_geom.c, csrc/kp_preprocess.c)
    "kp_rasterize_poly_u8": [_F64P, _INT, _INT, _INT, _INT, _INT, _U8P],
    "rotate_u8_90": [_U8P, _INT, _INT, _INT, _U8P],
    "estimate_skew_angle_u8": [_U8P, _INT, _INT, _F64P],
    "col_slices_bubble_u8": [_U8P, _INT, _INT, _INT],
    "find_best_vertical_seam_u8": [_U8P, _INT, _INT, _DBL, _INT, _INT, _I32P],
    "shift_seam_off_bubble_u8": [_U8P, _INT, _INT, _INT, _INT, _INT, _INT, _I32P, _I32P],
    "split_spread_boxes_u8": [_U8P, _INT, _INT, _INT, _INT, _I32P],
    "prune_page_numbers_u8": [_U8P, _U8P, _INT, _INT],
    # Orthogonal cut vetoes, gutter footnotes & 2D region masking (csrc/kp_veto.c, csrc/kp_masking.c)
    "cut_slices_speech_bubble_u8": [_U8P, _INT, _INT, _INT, _INT, _INT, _INT, _INT, _INT, _INT, _INT],
    "maybe_absorb_gutter_footnote_u8": [_U8P, _U8P, _I32P, _INT, _INT, _INT, _INT, _INT, _INT, _INT, _I8P, _I32P],
    "choose_noisy_gutter_seam_u8": [_U8P, _INT, _INT, _I32P, _INT, _INT, _INT, _INT, _INT],
    "trim_box_detached_edge_slivers_u8": [_U8P, _U8P, _INT, _INT, _I32P, _I32P],
    "kp_region_list_free": [_REG_LIST_P],
    "kp_apply_overlap_exclusion_masks_u8": [_U8P, _INT, _INT, _INT, _REG_LIST_P, _REG_LIST_P],
    "kp_reattribute_gutter_footnotes_u8": [_U8P, _INT, _INT, _INT, _REG_LIST_P, _REG_LIST_P],
    "kp_rescue_seam_overhanging_glyphs_u8": [_U8P, _INT, _INT, _INT, _INT, _REG_LIST_P, _REG_LIST_P],
    "kp_postprocess_regions_u8": [_U8P, _INT, _INT, _INT, _INT, _REG_LIST_P, _REG_LIST_P],
    # Unified panel detection, 8-CC, diagonal & wide-panoramic engine (csrc/kp_panels.c)
    "kp_peel_dust_sliver_1d": [_I32P, _INT, _INT, _I32P, _I32P],
    "kp_suri_vertical_strips_u8": [_U8P, _INT, _INT, _INT, _INT, _INT, _I32P, _INT],
    "kp_cc_split_box_u8": [_U8P, _U8P, _INT, _INT, _I32P, _INT, _INT, _I32P, _INT],
    "kp_detect_panels_u8": [_U8P, _INT, _INT, _INT, _INT, _INT, _I32P, _INT, _I32P],
    "kp_find_best_diagonal_cut_u8": [
        _U8P, _INT, _INT, _I32P, _F64P, _INT, _INT, _F64P, _I32P, _F64P, _I32P, _INT, _I32P
    ],
    "kp_detect_panel_regions_u8": [_U8P, _INT, _INT, _INT, _INT, _INT, _INT, _INT, _REG_LIST_P, _I32P],
    # Reading-order DAG, Global DP, compositor & landscape slicer (csrc/kp_geom.c, csrc/kp_pack.c)
    "order_panel_boxes_c": [_I32P, _INT, _INT, _INT, _I32P],
    "pack_upright_dp_c": [
        _I32P, _INT, _INT, _INT, _INT, _INT, _INT, _FLT, _FLT, _FLT, _INT, _F32P, _I32P, _I32P, _I32P, _F32P
    ],
    "estimate_panel_min_scales_c": [_U8P, _INT, _INT, _I32P, _INT, _FLT, _FLT, _FLT, _F32P],
    "kp_rotate_insets_for_landscape": [_I32P, _INT, _I32P],
    "kp_footer_reserve_px": [_INT, _INT, _INT, _INT],
    "kp_compose_screen_u8": [
        _U8P, _INT, _INT, _REG_LIST_P, _INT, _INT, _F32P, _INT, _INT,
        _INT, _INT, _INT, _INT, _INT, _I32P, _INT, _U8P,
    ],
    "kp_smart_split_landscape_halves_u8": [_U8P, _INT, _INT, _INT, _I32P, _INT],
    # CrossPoint v2.1.0 XTC/XTCH binary container codec & validator (csrc/kp_xtc.c)
    "kp_free_buf": [ctypes.c_void_p],
    "kp_xtc_build_thumbnail_u8": [_U8P, _INT, _INT, _INT, _U8P, _INT, _I32P, _I32P],
    "kp_xtc_build_mem": [
        _INT, _INT, _INT, _INT,
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32,
        _CHAR_PP, _I32P, _I32P, _INT,
        _U8_PP, _I32P, _I32P, _INT,
        _INT, _INT, _INT, _INT, _I32P, _INT, _INT,
        _U8_PP, _U64P,
    ],
    "kp_xtc_validate_mem": [_U8P, ctypes.c_uint64, _XTC_INFO_P],
    # Full-page pipeline & 10-axis orthogonal QA auditor (csrc/kp_pipeline.c, csrc/kp_audit.c)
    "kp_measure_trim_ink_lost_u8": [_U8P, _INT, _INT, _INT, _INT, _INT, _INT, _INT],
    "kp_audit_detached_dropped_ink_u8": [_U8P, _INT, _INT, _I32P, _INT, _INT, _I32P],
    "kp_audit_overlap_conservation_u8": [_U8P, _INT, _INT, _REG_LIST_P, _INT, _F64P, _I32P, _F64P, _I32P],
    "kp_audit_bubble_text_bisection_u8": [_U8P, _INT, _INT, _REG_LIST_P, _I32P, _I32P],
    "kp_audit_per_box_undersplit_u8": [_U8P, _INT, _INT, _I32P, _INT, _INT, _I32P],
    "kp_audit_spread_seam_u8": [_U8P, _INT, _INT, _INT, _INT, _I32P, _I32P, _F64P, _I32P],
    "kp_audit_reading_order_u8": [_I32P, _INT, _INT, _INT, _INT, _I32P, _I32P],
    "kp_audit_packing_geometry": [_I32P, _F32P, _I32P, _I32P, _INT, _INT, _INT, _F64P, _F64P, _F64P],
    "kp_audit_rendered_screen_u8": [_U8P, _U8P, _U8P, _INT, _INT, _INT, _INT, _I32P, _SCREEN_AUDIT_P],
    "kp_audit_folio_u8": [_U8P, _U8P, _INT, _INT, _U8P, _INT, _INT, _I32P, _I32P, _I32P],
    "kp_audit_box_empty_margin_u8": [_U8P, _INT, _INT, _I32P, _INT, _INT, _F64P, _I32P],
    "kp_audit_score_page": [_PAGE_AUDIT_P, _INT, _DBL, _U32P],
}

_LUT_FN_MAP = {
    "floyd": "floyd_lut_to_xtg",
    "atkinson": "atkinson_lut_to_xtg",
    "ostromoukhov": "ostromoukhov_lut_to_xtg",
    "hybrid": "hybrid_floyd_lut_to_xtg",
    "hybrid_ostro": "hybrid_ostro_lut_to_xtg",
}
_XTH_MODE_MAP = {"floyd": 0, "ostromoukhov": 1, "atkinson": 2, "hybrid": 3, "hybrid_ostro": 4}
_LAYOUT_NAMES = {0: "whole", 1: "solo", 2: "vstack", 3: "hstack"}
_LAYOUT_IDS = {"whole": 0, "solo": 1, "vstack": 2, "hstack": 3}


def _discover_library_paths() -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    candidates: list[Path] = []
    for pattern in ("_eink_fast*.so", "_eink_fast*.dylib", "_eink_fast*.dll", "_eink_fast*.pyd", "libeink_fast.so"):
        candidates.extend(sorted(pkg_dir.glob(pattern)))
    return candidates


def _load_native() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LOAD_LOCK:
        if _LIB is not None:
            return _LIB
        errors: list[str] = []
        for path in _discover_library_paths():
            try:
                lib = ctypes.CDLL(str(path))
                for fn_name, argtypes in _SIGNATURES.items():
                    fn = getattr(lib, fn_name)
                    fn.argtypes = argtypes
                    fn.restype = None if fn_name in _VOID_FUNCS else (_DBL if fn_name in _DBL_FUNCS else _INT)
                _LIB = lib
                return lib
            except (OSError, AttributeError) as exc:
                errors.append(f"{path.name}: {exc}")
        detail = f" (load errors: {'; '.join(errors)})" if errors else ""
        raise RuntimeError(
            "komapress requires its compiled C11 accelerator (_eink_fast). "
            "Install a prebuilt wheel or compile from source with `pip install .` / `make build`."
            + detail
        )


def is_native_available() -> bool:
    """Return True when the mandatory compiled C11 shared library is loaded."""
    try:
        _load_native()
        return True
    except RuntimeError:
        return False


def get_native_lib() -> ctypes.CDLL:
    """Return the loaded mandatory ctypes CDLL."""
    return _load_native()


def _u8_2d(arr: np.ndarray, name: str = "gray") -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.uint8)
    if out.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got ndim={out.ndim}")
    if out.shape[0] <= 0 or out.shape[1] <= 0:
        raise ValueError(f"{name} must have non-zero dimensions, got shape={out.shape}")
    return out


def _u8_payload(payload: bytes | bytearray | memoryview | np.ndarray, expected: int, label: str) -> np.ndarray:
    buf = (
        np.frombuffer(payload, dtype=np.uint8)
        if isinstance(payload, (bytes, bytearray, memoryview))
        else np.ascontiguousarray(payload, dtype=np.uint8)
    )
    if buf.nbytes != expected:
        raise ValueError(f"{label} length {buf.nbytes} != expected {expected} bytes")
    return buf


def _valid_positive_dims(w: int, h: int, label: str = "dimensions") -> tuple[int, int]:
    wi, hi = int(w), int(h)
    if wi <= 0 or hi <= 0:
        raise ValueError(f"{label} must be positive, got ({wi}, {hi})")
    return wi, hi


def _p_u8(arr: np.ndarray) -> ctypes._Pointer[ctypes.c_uint8]:
    return arr.ctypes.data_as(_U8P)


def _p_i32(arr: np.ndarray) -> ctypes._Pointer[ctypes.c_int]:
    return arr.ctypes.data_as(_I32P)


def _p_f32(arr: np.ndarray) -> ctypes._Pointer[ctypes.c_float]:
    return arr.ctypes.data_as(_F32P)


# ---------------------------------------------------------------------------
# Dithering, bitplane codecs & overlays
# ---------------------------------------------------------------------------


def _call_xtg_1in(fn_name: str, gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    g = _u8_2d(gray)
    h, w = g.shape
    out = np.empty(((w + 7) // 8) * h, dtype=np.uint8)
    rc = getattr(_load_native(), fn_name)(_p_u8(g), _p_u8(out), w, h, float(strength), float(thr))
    if rc != 0:
        raise RuntimeError(f"{fn_name} failed with status {rc}")
    return out


def _call_xtg_2in(fn_name: str, raw_gray: np.ndarray, gamma_gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    raw = _u8_2d(raw_gray, "raw_gray")
    gam = _u8_2d(gamma_gray, "gamma_gray")
    if gam.shape != raw.shape:
        raise ValueError(f"gamma_gray shape {gam.shape} != raw_gray shape {raw.shape}")
    h, w = raw.shape
    out = np.empty(((w + 7) // 8) * h, dtype=np.uint8)
    rc = getattr(_load_native(), fn_name)(_p_u8(raw), _p_u8(gam), _p_u8(out), w, h, float(strength), float(thr))
    if rc != 0:
        raise RuntimeError(f"{fn_name} failed with status {rc}")
    return out


def floyd_serp_to_xtg(gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    return _call_xtg_1in("floyd_serp_to_xtg", gray, strength, thr)


def atkinson_serp_to_xtg(gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    return _call_xtg_1in("atkinson_serp_to_xtg", gray, strength, thr)


def ostromoukhov_serp_to_xtg(gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    return _call_xtg_1in("ostromoukhov_serp_to_xtg", gray, strength, thr)


def hybrid_bubble_clean_to_xtg(raw_gray: np.ndarray, gamma_gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    return _call_xtg_2in("hybrid_bubble_clean_to_xtg", raw_gray, gamma_gray, strength, thr)


def hybrid_ostromoukhov_bubble_clean_to_xtg(
    raw_gray: np.ndarray, gamma_gray: np.ndarray, strength: float, thr: float
) -> np.ndarray:
    return _call_xtg_2in("hybrid_ostromoukhov_bubble_clean_to_xtg", raw_gray, gamma_gray, strength, thr)


def floyd_serp_to_xth(gray: np.ndarray, strength: float) -> np.ndarray:
    g = _u8_2d(gray)
    h, w = g.shape
    out = np.empty(w * ((h + 7) // 8) * 2, dtype=np.uint8)
    rc = _load_native().floyd_serp_to_xth(_p_u8(g), _p_u8(out), w, h, float(strength))
    if rc != 0:
        raise RuntimeError(f"floyd_serp_to_xth failed with status {rc}")
    return out


def dither_lut_to_xtg(mode: str, raw_gray: np.ndarray, lut256: np.ndarray, strength: float, thr: float) -> np.ndarray:
    raw = _u8_2d(raw_gray, "raw_gray")
    lut = np.ascontiguousarray(lut256, dtype=np.uint8)
    if lut.shape != (256,):
        raise ValueError(f"lut256 must have shape (256,), got {lut.shape}")
    h, w = raw.shape
    fn_name = _LUT_FN_MAP.get(mode, "floyd_lut_to_xtg")
    out = np.empty(((w + 7) // 8) * h, dtype=np.uint8)
    rc = getattr(_load_native(), fn_name)(_p_u8(raw), _p_u8(lut), _p_u8(out), w, h, float(strength), float(thr))
    if rc != 0:
        raise RuntimeError(f"{fn_name} failed with status {rc}")
    return out


def dither_lut_to_xth(
    mode: str,
    raw_gray: np.ndarray,
    lut256: np.ndarray,
    strength: float,
    levels4: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    raw = _u8_2d(raw_gray, "raw_gray")
    lut = np.ascontiguousarray(lut256, dtype=np.uint8)
    if lut.shape != (256,):
        raise ValueError(f"lut256 must have shape (256,), got {lut.shape}")
    h, w = raw.shape
    out = np.empty(w * ((h + 7) // 8) * 2, dtype=np.uint8)
    if levels4 is not None:
        if len(levels4) != 4:
            raise ValueError(f"levels4 must have length 4, got {len(levels4)}")
        lv = np.ascontiguousarray(levels4, dtype=np.float32)
        lv_ptr = _p_f32(lv)
    else:
        lv_ptr = ctypes.cast(0, _F32P)
    rc = _load_native().dither_lut_to_xth(
        _p_u8(raw), _p_u8(lut), _p_u8(out), w, h, _XTH_MODE_MAP.get(mode, 0), float(strength), lv_ptr
    )
    if rc != 0:
        raise RuntimeError(f"dither_lut_to_xth failed with status {rc}")
    return out


def decode_xtg_to_u8(payload: bytes | np.ndarray, w: int, h: int) -> np.ndarray:
    wi, hi = _valid_positive_dims(w, h, "xtg dimensions")
    exp = ((wi + 7) // 8) * hi
    buf = _u8_payload(payload, exp, "xtg payload")
    out = np.empty((hi, wi), dtype=np.uint8)
    rc = _load_native().decode_xtg_to_u8(_p_u8(buf), _p_u8(out), wi, hi)
    if rc != 0:
        raise RuntimeError(f"decode_xtg_to_u8 failed with status {rc}")
    return out


def decode_xth_to_u8(payload: bytes | np.ndarray, w: int, h: int) -> np.ndarray:
    wi, hi = _valid_positive_dims(w, h, "xth dimensions")
    exp = wi * ((hi + 7) // 8) * 2
    buf = _u8_payload(payload, exp, "xth payload")
    out = np.empty((hi, wi), dtype=np.uint8)
    rc = _load_native().decode_xth_to_u8(_p_u8(buf), _p_u8(out), wi, hi)
    if rc != 0:
        raise RuntimeError(f"decode_xth_to_u8 failed with status {rc}")
    return out


def render_page_number_chip_u8(page_index: int, total_pages: int) -> np.ndarray:
    lib = _load_native()
    cw, ch = ctypes.c_int(0), ctypes.c_int(0)
    rc = lib.render_page_number_chip_u8(int(page_index), int(total_pages), ctypes.cast(0, _U8P), ctypes.byref(cw), ctypes.byref(ch), 0)
    if rc != 0:
        raise ValueError(f"Invalid page chip parameters: page_index={page_index}, total_pages={total_pages}")
    out = np.empty((ch.value, cw.value), dtype=np.uint8)
    rc2 = lib.render_page_number_chip_u8(int(page_index), int(total_pages), _p_u8(out), ctypes.byref(cw), ctypes.byref(ch), int(out.size))
    if rc2 != 0:
        raise RuntimeError(f"render_page_number_chip_u8 failed with status {rc2}")
    return out


def _invoke_stamp_overlay(
    arr: np.ndarray, w: int, h: int, target_fmt: int, bit_depth: int, *,
    page_index: int, total_pages: int, chapter_starts: Sequence[int], bar_height: int,
    skip_cover: bool, rot_mode: int, show_progress_bar: bool, show_page_numbers: bool,
    insets: tuple[int, int, int, int], corner_pad: int,
) -> int:
    n_ch = len(chapter_starts)
    ch_arr = np.ascontiguousarray(chapter_starts, dtype=np.int32) if n_ch > 0 else np.empty(0, dtype=np.int32)
    ch_ptr = _p_i32(ch_arr) if n_ch > 0 else ctypes.cast(0, _I32P)
    it, ir, ib, il = (max(0, int(v)) for v in insets)
    rc = _load_native().stamp_overlay_c(
        _p_u8(arr), int(w), int(h), int(target_fmt), int(bit_depth),
        int(page_index), int(total_pages), ch_ptr, n_ch, int(bar_height),
        1 if skip_cover else 0, int(rot_mode), 1 if show_progress_bar else 0,
        1 if show_page_numbers else 0, it, ir, ib, il, max(0, int(corner_pad)),
    )
    if rc < 0:
        raise RuntimeError(f"stamp_overlay_c failed with status {rc}")
    return int(rc)


def stamp_overlay_on_payload(payload: bytes, w: int, h: int, *, bit_depth: int, **kw: Any) -> bytes | None:
    """Stamp overlay onto raw XTG/XTH payload bytes via C11; returns None when skipped (no-op)."""
    wi, hi = _valid_positive_dims(w, h, "payload dimensions")
    bd = int(bit_depth)
    if bd not in (1, 2):
        raise ValueError(f"bit_depth must be 1 or 2, got {bit_depth!r}")
    exp = ((wi + 7) // 8) * hi if bd == 1 else wi * ((hi + 7) // 8) * 2
    arr = _u8_payload(payload, exp, "overlay payload").copy()
    rc = _invoke_stamp_overlay(arr, wi, hi, bd, bd, **kw)
    return arr.tobytes() if rc == 1 else None


def stamp_overlay_on_gray_u8(gray: np.ndarray, *, bit_depth: int, **kw: Any) -> np.ndarray:
    """Stamp progress bar and/or 5x7 page numbers onto a 2D grayscale uint8 canvas via C11."""
    arr = _u8_2d(gray, "gray").copy()
    h, w = arr.shape
    _invoke_stamp_overlay(arr, w, h, 0, int(bit_depth), **kw)
    return arr


# ---------------------------------------------------------------------------
# Vision, morphology, CCL & geometry
# ---------------------------------------------------------------------------


def box_project_u8(
    content_u8: np.ndarray, dark_u8: np.ndarray | None, x0: int, y0: int, x1: int, y1: int
) -> tuple[list[int] | None, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    cm = np.ascontiguousarray(content_u8, dtype=np.uint8)
    if cm.ndim != 2:
        raise ValueError(f"content_u8 must be 2D, got ndim={cm.ndim}")
    img_h, img_w = cm.shape
    dm: np.ndarray | None = None
    if dark_u8 is not None:
        dm = np.ascontiguousarray(dark_u8, dtype=np.uint8)
        if dm.shape != cm.shape:
            raise ValueError(f"dark_u8 shape {dm.shape} != content_u8 shape {cm.shape}")
    if x0 < 0 or y0 < 0 or x1 > img_w or y1 > img_h or x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid subbox [{x0}, {y0}, {x1}, {y1}) for image {img_w}x{img_h}")

    bh, bw = y1 - y0, x1 - x0
    rs, cs, trim = np.empty(bh, dtype=np.int32), np.empty(bw, dtype=np.int32), np.empty(4, dtype=np.int32)
    drs = np.empty(bh, dtype=np.int32) if dm is not None else None
    dcs = np.empty(bw, dtype=np.int32) if dm is not None else None
    rc = _load_native().box_project_u8(
        _p_u8(cm), _p_u8(dm) if dm is not None else _U8P(),
        img_w, img_h, x0, y0, x1, y1,
        _p_i32(rs), _p_i32(cs),
        _p_i32(drs) if drs is not None else _I32P(),
        _p_i32(dcs) if dcs is not None else _I32P(),
        _p_i32(trim),
    )
    if rc < 0:
        raise RuntimeError(f"box_project_u8 failed with status {rc}")
    return (None if rc == 0 else [int(trim[0]), int(trim[1]), int(trim[2]), int(trim[3])]), rs, cs, drs, dcs


def cc_find_bboxes_subbox_ds(
    content_u8: np.ndarray, x0: int, y0: int, x1: int, y1: int,
    step: int, min_side_ds: int, min_area_ds: int, max_boxes: int = 32,
) -> list[list[int]]:
    cm = np.ascontiguousarray(content_u8, dtype=np.uint8)
    if cm.ndim != 2:
        raise ValueError(f"content_u8 must be 2D, got ndim={cm.ndim}")
    img_h, img_w = cm.shape
    if x0 < 0 or y0 < 0 or x1 > img_w or y1 > img_h or x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid subbox [{x0}, {y0}, {x1}, {y1}) for image {img_w}x{img_h}")
    if not (1 <= step <= 64):
        raise ValueError(f"step must be in [1, 64], got {step}")
    if max_boxes <= 0:
        raise ValueError(f"max_boxes must be > 0, got {max_boxes}")
    out_buf = np.empty(max_boxes * 4, dtype=np.int32)
    n = _load_native().cc_find_bboxes_subbox_ds(
        _p_u8(cm), img_w, img_h, x0, y0, x1, y1, step, min_side_ds, min_area_ds, _p_i32(out_buf), max_boxes
    )
    if n < 0:
        raise RuntimeError(f"cc_find_bboxes_subbox_ds failed with status {n}")
    return [[int(out_buf[k * 4 + j]) for j in range(4)] for k in range(n)]


def cc_label_u8(mask: np.ndarray, max_bboxes: int = 65536) -> tuple[np.ndarray, np.ndarray, int]:
    m = _u8_2d(mask, "mask")
    if max_bboxes < 0:
        raise ValueError(f"max_bboxes must be >= 0, got {max_bboxes}")
    h, w = m.shape
    labels = np.empty((h, w), dtype=np.int32)
    bbox_buf = np.empty((max_bboxes, 5), dtype=np.int32) if max_bboxes > 0 else np.empty((0, 5), dtype=np.int32)
    bbox_ptr = _p_i32(bbox_buf) if max_bboxes > 0 else _I32P()
    n = _load_native().cc_label_u8(_p_u8(m), w, h, labels.ctypes.data_as(_I32T_P), bbox_ptr, max_bboxes)
    if n < 0:
        raise RuntimeError(f"cc_label_u8 failed with status {n}")
    return labels, bbox_buf[: min(n, max_bboxes)].copy(), int(n)


def flood_fill_exterior_u8(barrier: np.ndarray, seeds: np.ndarray | None = None) -> np.ndarray:
    bar = _u8_2d(barrier, "barrier")
    h, w = bar.shape
    s_u8: np.ndarray | None = None
    if seeds is not None:
        s_u8 = _u8_2d(seeds, "seeds")
        if s_u8.shape != (h, w):
            raise ValueError(f"seeds shape {s_u8.shape} != barrier shape {(h, w)}")
    out = np.empty((h, w), dtype=np.uint8)
    rc = _load_native().flood_fill_exterior_u8(_p_u8(bar), _p_u8(s_u8) if s_u8 is not None else _U8P(), _p_u8(out), w, h)
    if rc != 0:
        raise RuntimeError(f"flood_fill_exterior_u8 failed with status {rc}")
    return out


def dilate_u8(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or mask.size == 0:
        return mask
    m = _u8_2d(mask, "mask")
    h, w = m.shape
    out = np.empty((h, w), dtype=np.uint8)
    rc = _load_native().dilate_u8_c(_p_u8(m), _p_u8(out), w, h, int(radius))
    if rc != 0:
        raise RuntimeError(f"dilate_u8_c failed with status {rc}")
    return out


def hist_u8_rect(arr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    if x1 <= x0 or y1 <= y0:
        return np.zeros(256, dtype=np.int64)
    h32 = np.empty(256, dtype=np.int32)
    rc = _load_native().hist_u8_rect(_p_u8(a), w, h, int(x0), int(y0), int(x1), int(y1), h32.ctypes.data_as(_I32T_P))
    if rc != 0:
        raise RuntimeError(f"hist_u8_rect failed with status {rc}")
    return h32.astype(np.int64)


def lut_apply_u8(arr: np.ndarray, lut256: np.ndarray) -> np.ndarray:
    a = _u8_2d(arr, "arr")
    lut = np.ascontiguousarray(lut256, dtype=np.uint8)
    if lut.shape != (256,):
        raise ValueError(f"lut256 must have shape (256,), got {lut.shape}")
    out = np.empty_like(a)
    rc = _load_native().lut_apply_u8(_p_u8(a), _p_u8(lut), _p_u8(out), int(a.size))
    if rc != 0:
        raise RuntimeError(f"lut_apply_u8 failed with status {rc}")
    return out


def radon_coarse_u8(
    gut_ds: np.ndarray, pm_ds: np.ndarray | None, degs: list[int],
    y_lo: int, y_hi: int, min_span: int, min_votes: int, max_rw: int,
) -> list[tuple[float, int, int]]:
    gd = _u8_2d(gut_ds, "gut_ds")
    h_d, w_d = gd.shape
    md: np.ndarray | None = None
    if pm_ds is not None:
        md = _u8_2d(pm_ds, "pm_ds")
        if md.shape != gd.shape:
            raise ValueError(f"pm_ds shape {md.shape} != gut_ds shape {gd.shape}")
    if len(degs) == 0:
        return []
    tans = np.ascontiguousarray([math.tan(math.radians(d)) for d in degs], dtype=np.float32)
    max_out = max(64, len(degs) * 16)
    out_sc, out_di, out_yc = np.empty(max_out, dtype=np.float32), np.empty(max_out, dtype=np.int32), np.empty(max_out, dtype=np.int32)
    cnt = _load_native().radon_coarse_u8(
        _p_u8(gd), _p_u8(md) if md is not None else ctypes.cast(0, _U8P), w_d, h_d,
        _p_f32(tans), len(degs), int(y_lo), int(y_hi), int(min_span), int(min_votes), int(max_rw),
        _p_f32(out_sc), _p_i32(out_di), _p_i32(out_yc), max_out,
    )
    if cnt < 0:
        raise RuntimeError(f"radon_coarse_u8 failed with status {cnt}")
    return [(float(out_sc[k]), degs[int(out_di[k])], int(out_yc[k])) for k in range(cnt)]


def skew_gutter_scores_u8(sm: np.ndarray, y_lo: int, y_hi: int, fill_bg: int, angles_deg: list[float]) -> list[int]:
    sm_u8 = _u8_2d(sm, "sm")
    h, w = sm_u8.shape
    n_ang = len(angles_deg)
    if n_ang == 0:
        return []
    rads = [math.radians(a) for a in angles_deg]
    cos_a = np.ascontiguousarray([math.cos(r) for r in rads], dtype=np.float32)
    sin_a = np.ascontiguousarray([math.sin(r) for r in rads], dtype=np.float32)
    out = np.empty(n_ang, dtype=np.int32)
    rc = _load_native().skew_gutter_scores_u8(
        _p_u8(sm_u8), w, h, int(y_lo), int(y_hi), int(fill_bg), _p_f32(cos_a), _p_f32(sin_a), n_ang, _p_i32(out)
    )
    if rc != 0:
        raise RuntimeError(f"skew_gutter_scores_u8 failed with status {rc}")
    return [int(v) for v in out.tolist()]


def radon_downsample_u8(sub: np.ndarray, ds: int, is_white_bg: bool) -> np.ndarray:
    if sub.ndim != 2:
        raise ValueError(f"sub must be 2D, got ndim={sub.ndim}")
    if int(ds) <= 0:
        raise ValueError(f"ds must be >= 1, got {ds}")
    if sub.dtype != np.uint8 or sub.strides[1] != 1:
        sub = np.ascontiguousarray(sub, dtype=np.uint8)
    bh, bw = sub.shape
    sw, sh = bw // ds, bh // ds
    if sw <= 0 or sh <= 0:
        return np.empty((max(0, sh), max(0, sw)), dtype=np.uint8)
    out = np.empty((sh, sw), dtype=np.uint8)
    rc = _load_native().radon_downsample_u8(_p_u8(sub), int(sub.strides[0]), bw, bh, int(ds), int(bool(is_white_bg)), _p_u8(out))
    if rc != 0:
        raise RuntimeError(f"radon_downsample_u8 failed with status {rc}")
    return out


def folio_cluster_bboxes(cand_sorted: np.ndarray, max_fh: int) -> np.ndarray:
    if cand_sorted.ndim != 2 or cand_sorted.shape[1] != 5:
        raise ValueError(f"cand_sorted must have shape (N, 5), got {cand_sorted.shape}")
    n = cand_sorted.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int32)
    arr = np.ascontiguousarray(cand_sorted, dtype=np.int32)
    out = np.empty(n, dtype=np.int32)
    rc = _load_native().folio_cluster_bboxes(_p_i32(arr), n, int(max_fh), _p_i32(out))
    if rc != 0:
        raise RuntimeError(f"folio_cluster_bboxes failed with status {rc}")
    return out


def radon_sample_strip_u8(
    img_f: np.ndarray, xs_in: np.ndarray, y_in: np.ndarray, half_s: int, is_white_bg: bool
) -> tuple[np.ndarray, np.ndarray]:
    if img_f.ndim != 2 or img_f.shape[0] <= 0 or img_f.shape[1] <= 0:
        raise ValueError(f"img_f must be non-empty 2D, got shape={img_f.shape}")
    if img_f.dtype != np.uint8 or img_f.strides[0] <= 0 or img_f.strides[1] <= 0:
        img_f = np.ascontiguousarray(img_f, dtype=np.uint8)
    hf, wf = img_f.shape
    l_in = xs_in.size
    if half_s < 0 or l_in <= 0:
        raise ValueError(f"Invalid radon_sample_strip_u8 args: l_in={l_in}, half_s={half_s}")
    xs_i32 = np.ascontiguousarray(xs_in, dtype=np.int32).reshape(-1)
    y_i32 = np.ascontiguousarray(y_in, dtype=np.int32).reshape(-1)
    if y_i32.size < l_in:
        raise ValueError(f"y_in length {y_i32.size} < xs_in length {l_in}")
    if int(np.min(xs_i32)) < 0 or int(np.max(xs_i32)) >= wf:
        raise ValueError(f"xs_in out of bounds [0, {wf})")
    n_rows = 2 * half_s + 1
    strip = np.empty((n_rows, l_in), dtype=np.uint8)
    row_gut = np.empty(n_rows, dtype=np.float32)
    rc = _load_native().radon_sample_strip_u8(
        _p_u8(img_f), int(img_f.strides[0]), int(img_f.strides[1]), int(wf), int(hf),
        _p_i32(xs_i32), _p_i32(y_i32), int(l_in), int(half_s), int(bool(is_white_bg)),
        _p_u8(strip), _p_f32(row_gut),
    )
    if rc != 0:
        raise RuntimeError(f"radon_sample_strip_u8 failed with status {rc}")
    return strip, row_gut


# ---------------------------------------------------------------------------
# Image resampling, filtering & preprocessing
# ---------------------------------------------------------------------------


def resize_u8_into(src_view: np.ndarray, dst_view: np.ndarray, *, is_lanczos: bool) -> bool:
    if src_view.ndim != 2 or dst_view.ndim != 2 or src_view.dtype != np.uint8 or dst_view.dtype != np.uint8:
        return False
    if src_view.strides[1] != 1 or dst_view.strides[1] != 1:
        return False
    sh, sw = src_view.shape
    dh, dw = dst_view.shape
    if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
        return False
    rc = _load_native().resize_u8_separable(
        _p_u8(src_view), int(src_view.strides[0]), int(sw), int(sh),
        _p_u8(dst_view), int(dst_view.strides[0]), int(dw), int(dh),
        1 if is_lanczos else 0,
    )
    return bool(rc == 0)


def descreen_halftone_u8(arr: np.ndarray, strength_q8: int = 256) -> np.ndarray:
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    if strength_q8 <= 0 or w < 32 or h < 32:
        return a
    out = np.empty_like(a)
    rc = _load_native().descreen_halftone_u8(_p_u8(a), _p_u8(out), w, h, int(strength_q8))
    if rc == 1:
        return out
    if rc == 0:
        return a
    raise RuntimeError(f"descreen_halftone_u8 failed with status {rc}")


def flat_field_spine_u8(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    if w < 64 or h < 64:
        return a, False
    out = np.empty_like(a)
    rc = _load_native().flat_field_spine_u8(_p_u8(a), _p_u8(out), w, h)
    if rc == 1:
        return out, True
    if rc == 0:
        return a, False
    raise RuntimeError(f"flat_field_spine_u8 failed with status {rc}")


def rotate_small_angle_u8(arr: np.ndarray, angle_deg: float, fill_bg: int = 255) -> np.ndarray:
    a = _u8_2d(arr, "arr")
    sh, sw = a.shape
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    dw = max(1, int(math.ceil(abs(sw * c) + abs(sh * s))))
    dh = max(1, int(math.ceil(abs(sw * s) + abs(sh * c))))
    out = np.empty((dh, dw), dtype=np.uint8)
    rc = _load_native().rotate_small_angle_u8(_p_u8(a), sw, sh, _p_u8(out), dw, dh, float(c), float(s), int(fill_bg))
    if rc != 0:
        raise RuntimeError(f"rotate_small_angle_u8 failed with status {rc}")
    return out


@overload
def decolorize_contrast_preserving(
    rgb: np.ndarray, *, return_none_if_rec601: Literal[False] = False
) -> np.ndarray: ...
@overload
def decolorize_contrast_preserving(
    rgb: np.ndarray, *, return_none_if_rec601: Literal[True]
) -> np.ndarray | None: ...
def decolorize_contrast_preserving(
    rgb: np.ndarray, *, return_none_if_rec601: bool = False
) -> np.ndarray | None:
    """Convert HxWx{3,4} RGB/RGBA uint8 image to grayscale while rescuing isoluminant color typography via C11."""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return None if return_none_if_rec601 else np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, c = int(rgb.shape[0]), int(rgb.shape[1]), int(rgb.shape[2])
    if h == 0 or w == 0:
        return None if return_none_if_rec601 else np.empty((h, w), dtype=np.uint8)
    ch = 4 if c == 4 else 3
    src = np.ascontiguousarray(rgb[:, :, :ch], dtype=np.uint8)
    out = np.empty((h, w), dtype=np.uint8)
    rc = _load_native().decolorize_contrast_preserving_u8(
        _p_u8(src), w, h, ch, 0 if return_none_if_rec601 else 1, _p_u8(out)
    )
    if rc < 0:
        raise RuntimeError(f"decolorize_contrast_preserving_u8 failed with status {rc}")
    if rc == 0 and return_none_if_rec601:
        return None
    return out


def probe_isoluminant_color(rgb: np.ndarray) -> bool:
    """Zero-allocation C11 coarse probe returning True if `rgb` needs contrast-preserving decolorization."""
    if rgb.ndim != 3 or rgb.shape[2] < 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        return False
    ch = 4 if rgb.shape[2] == 4 else 3
    src = np.ascontiguousarray(rgb[:, :, :ch], dtype=np.uint8)
    rc = _load_native().decolorize_contrast_preserving_u8(
        _p_u8(src), int(src.shape[1]), int(src.shape[0]), ch, 0, ctypes.cast(0, _U8P)
    )
    return bool(rc == 1)


def normalize_levels_u8(arr: np.ndarray) -> np.ndarray | None:
    """Run C11 histogram-LUT auto-levels + shadow taper; returns None if unchanged."""
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    out = np.empty_like(a)
    rc = _load_native().normalize_levels_u8(_p_u8(a), _p_u8(out), w, h)
    if rc < 0:
        raise RuntimeError(f"normalize_levels_u8 failed with status {rc}")
    return out if rc == 1 else None


def is_blank_page_u8(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    rc = _load_native().is_blank_page_u8(_p_u8(a), w, h)
    if rc < 0:
        raise RuntimeError(f"is_blank_page_u8 failed with status {rc}")
    return bool(rc == 1)


def infer_canvas_bg_u8(arr: np.ndarray) -> int:
    if arr.size == 0:
        return 255
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    rc = _load_native().infer_canvas_bg_u8(_p_u8(a), w, h)
    if rc < 0:
        raise RuntimeError(f"infer_canvas_bg_u8 failed with status {rc}")
    return int(rc)


def strip_scanner_edge_lines_u8(ink: np.ndarray, edge_px: int | None = None, *, inplace: bool = False) -> np.ndarray:
    is_bool = ink.dtype == np.bool_
    if inplace and ink.dtype == np.uint8 and ink.flags.c_contiguous:
        out = ink
    else:
        out = np.ascontiguousarray(ink, dtype=np.uint8).copy()
    if out.ndim != 2 or out.shape[0] <= 0 or out.shape[1] <= 0:
        return out.astype(np.bool_) if is_bool else out
    h, w = out.shape
    epx = 0 if edge_px is None else int(edge_px)
    if edge_px is not None and epx <= 0:
        return out.astype(np.bool_) if is_bool else out
    rc = _load_native().strip_scanner_edge_lines_u8(_p_u8(out), w, h, epx)
    if rc != 0:
        raise RuntimeError(f"strip_scanner_edge_lines_u8 failed with status {rc}")
    if is_bool:
        res = out != 0
        if inplace:
            ink[:] = res
            return ink
        return res
    return out


def trim_margins_box_u8(arr: np.ndarray, power: float = 1.5, pad: int = 2) -> tuple[int, int, int, int] | None:
    """Compute adaptive crop box `(x0, y0, x1, y1)` in C11; returns None when page stays untouched."""
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    box = np.empty(4, dtype=np.int32)
    rc = _load_native().trim_margins_box_u8(_p_u8(a), w, h, float(power), int(pad), _p_i32(box))
    if rc < 0:
        raise RuntimeError(f"trim_margins_box_u8 failed with status {rc}")
    if rc == 0:
        return None
    return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))


def rasterize_poly_u8(poly_xy: Sequence[tuple[float, float]], x0: int, y0: int, bw: int, bh: int) -> np.ndarray:
    """Rasterize polygon into box-local (bh, bw) uint8 mask (255 inside, 0 outside) via C11."""
    out = np.zeros((bh, bw), dtype=np.uint8)
    n = len(poly_xy)
    if n < 3 or bw <= 0 or bh <= 0:
        return out
    flat = np.ascontiguousarray(poly_xy, dtype=np.float64).reshape(n * 2)
    rc = _load_native().kp_rasterize_poly_u8(flat.ctypes.data_as(_F64P), n, int(x0), int(y0), int(bw), int(bh), _p_u8(out))
    if rc != 0:
        raise RuntimeError(f"kp_rasterize_poly_u8 failed with status {rc}")
    return out


def rotate_u8_90(arr: np.ndarray, direction: int) -> np.ndarray:
    """Rotate 2D uint8 image 90 deg (direction: 0=none, 1=cw, 2=ccw) via C11."""
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    out = np.empty((h, w) if direction == 0 else (w, h), dtype=np.uint8)
    rc = _load_native().rotate_u8_90(_p_u8(a), w, h, int(direction), _p_u8(out))
    if rc != 0:
        raise RuntimeError(f"rotate_u8_90 failed with status {rc}")
    return out


def estimate_skew_angle_u8(arr: np.ndarray) -> float:
    """Estimate small-angle scan skew (±0.6°..±3.8°) in C11."""
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    ang = ctypes.c_double(0.0)
    rc = _load_native().estimate_skew_angle_u8(_p_u8(a), w, h, ctypes.byref(ang))
    if rc != 0:
        raise RuntimeError(f"estimate_skew_angle_u8 failed with status {rc}")
    return float(ang.value)


def col_slices_bubble_u8(arr: np.ndarray, x: int) -> bool:
    """Return True when vertical fold column `x` slices a speech bubble (horiz/inverted/tategaki) via C11."""
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    return bool(_load_native().col_slices_bubble_u8(_p_u8(a), w, h, int(x)) == 1)


def find_best_vertical_seam_u8(arr: np.ndarray, target_x: float, lo: int, hi: int) -> tuple[int, bool]:
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    clean = ctypes.c_int(0)
    x = _load_native().find_best_vertical_seam_u8(_p_u8(a), w, h, float(target_x), int(lo), int(hi), ctypes.byref(clean))
    if x < 0:
        raise RuntimeError(f"find_best_vertical_seam_u8 failed with status {x}")
    return int(x), bool(clean.value == 1)


def shift_seam_off_bubble_u8(
    arr: np.ndarray, mid: int, lo_lim: int, hi_lim: int, *, rtl: bool = True
) -> tuple[int, bool, bool]:
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    shifted = ctypes.c_int(0)
    clear = ctypes.c_int(0)
    res = _load_native().shift_seam_off_bubble_u8(
        _p_u8(a), w, h, int(mid), int(lo_lim), int(hi_lim), 1 if rtl else 0,
        ctypes.byref(shifted), ctypes.byref(clear),
    )
    return int(res), bool(shifted.value == 1), bool(clear.value == 1)


def split_spread_boxes_u8(arr: np.ndarray, *, rtl: bool = True, auto_rotate: bool = False) -> list[tuple[int, int, int, int]]:
    """Compute spread split crop boxes [(x0, y0, x1, y1), ...] in reading order via C11."""
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    boxes = np.empty(12, dtype=np.int32)
    n = _load_native().split_spread_boxes_u8(_p_u8(a), w, h, 1 if rtl else 0, 1 if auto_rotate else 0, _p_i32(boxes))
    if n < 0:
        raise RuntimeError(f"split_spread_boxes_u8 failed with status {n}")
    return [(int(boxes[i * 4]), int(boxes[i * 4 + 1]), int(boxes[i * 4 + 2]), int(boxes[i * 4 + 3])) for i in range(n)]


def prune_page_numbers_u8(arr: np.ndarray) -> np.ndarray | None:
    """Erase verified bottom/side-margin print folios via C11; returns None when page is untouched."""
    a = _u8_2d(arr, "arr")
    h, w = a.shape
    out = np.empty_like(a)
    rc = _load_native().prune_page_numbers_u8(_p_u8(a), _p_u8(out), w, h)
    if rc < 0:
        raise RuntimeError(f"prune_page_numbers_u8 failed with status {rc}")
    return out if rc == 1 else None


# ---------------------------------------------------------------------------
# Orthogonal cut vetoes, gutter footnotes & 2D region masking (L3)
# ---------------------------------------------------------------------------


def cut_slices_speech_bubble(
    g: np.ndarray,
    axis: int,
    s: int,
    e: int,
    a0: int,
    a1: int,
    veto_wide_bridge: bool = False,
    *,
    veto_frame: bool = True,
    gutter_luma: int | None = None,
) -> bool:
    """Localized sliding-window speech-bubble / typography cut veto via C11."""
    arr = _u8_2d(g, "g")
    h, w = arr.shape
    gl = -1 if gutter_luma is None else int(gutter_luma)
    rc = _load_native().cut_slices_speech_bubble_u8(
        _p_u8(arr), w, h, int(axis), int(s), int(e), int(a0), int(a1),
        1 if veto_wide_bridge else 0, 1 if veto_frame else 0, gl,
    )
    return bool(rc == 1)


def maybe_absorb_gutter_footnote(
    gray_sub: np.ndarray,
    dark_strip: np.ndarray,
    row_dark_all: np.ndarray,
    s: int,
    e: int,
    length: int,
    min_piece: int,
    border_cache: np.ndarray | dict[int, bool] | None = None,
    *,
    box_y0: int = 0,
    page_h: int = 0,
) -> tuple[int, int, int, int] | None:
    """Keep detached 1-line gutter footnotes intact on their owning panel via C11."""
    gs = _u8_2d(gray_sub, "gray_sub")
    ds = _u8_2d(dark_strip, "dark_strip")
    h, w = gs.shape
    if ds.shape != (h, w):
        raise ValueError(f"dark_strip shape {ds.shape} != gray_sub shape {(h, w)}")
    if int(length) != h:
        raise ValueError(f"length {length} != gray_sub height {h}")
    rda = np.ascontiguousarray(row_dark_all, dtype=np.int32).reshape(-1)
    if rda.size < h:
        raise ValueError(f"row_dark_all length {rda.size} < gray_sub height {h}")
    cache_arr: np.ndarray | None = None
    if isinstance(border_cache, np.ndarray) and border_cache.dtype == np.int8 and border_cache.size >= h:
        cache_arr = np.ascontiguousarray(border_cache, dtype=np.int8)
    cache_ptr = cache_arr.ctypes.data_as(_I8P) if cache_arr is not None else ctypes.cast(0, _I8P)
    out4 = np.empty(4, dtype=np.int32)
    rc = _load_native().maybe_absorb_gutter_footnote_u8(
        _p_u8(gs), _p_u8(ds), _p_i32(rda), w, h, int(s), int(e), int(min_piece),
        int(box_y0), int(page_h), cache_ptr, _p_i32(out4),
    )
    if rc < 0:
        raise RuntimeError(f"maybe_absorb_gutter_footnote_u8 failed with status {rc}")
    if rc == 0:
        return None
    return (int(out4[0]), int(out4[1]), int(out4[2]), int(out4[3]))


def choose_noisy_gutter_seam(
    dark_strip: np.ndarray | None,
    ink_profile: np.ndarray,
    s: int,
    e: int,
    length: int,
    axis: int,
    *,
    rtl: bool = True,
) -> int:
    """Choose a bubble-safe split coordinate inside a noisy gutter `[s, e)` via C11."""
    prof = np.ascontiguousarray(ink_profile, dtype=np.int32).reshape(-1)
    if int(length) < 0 or prof.size < int(length):
        raise ValueError(f"ink_profile length {prof.size} < length {length}")
    if dark_strip is not None and dark_strip.ndim == 2 and dark_strip.size > 0:
        ds = np.ascontiguousarray(dark_strip, dtype=np.uint8)
        ds_ptr = _p_u8(ds)
        sr, sc = int(ds.shape[0]), int(ds.shape[1])
    else:
        ds = None
        ds_ptr = ctypes.cast(0, _U8P)
        sr, sc = 0, 0
    return int(
        _load_native().choose_noisy_gutter_seam_u8(
            ds_ptr, sr, sc, _p_i32(prof), int(s), int(e), int(length), int(axis), 1 if rtl else 0
        )
    )


def trim_box_detached_edge_slivers(
    g: np.ndarray,
    content_u8: np.ndarray,
    box: Sequence[int],
) -> list[int]:
    """Strip thin outer page-boundary scanner slivers separated by a wide empty moat via C11."""
    arr = _u8_2d(g, "g")
    cu8 = _u8_2d(content_u8, "content_u8")
    if cu8.shape != arr.shape:
        raise ValueError(f"content_u8 shape {cu8.shape} != g shape {arr.shape}")
    if len(box) != 4:
        raise ValueError(f"box must have 4 ints, got len={len(box)}")
    h, w = arr.shape
    in_b = np.ascontiguousarray([int(box[0]), int(box[1]), int(box[2]), int(box[3])], dtype=np.int32)
    out_b = np.empty(4, dtype=np.int32)
    rc = _load_native().trim_box_detached_edge_slivers_u8(_p_u8(arr), _p_u8(cu8), w, h, _p_i32(in_b), _p_i32(out_b))
    if rc != 0:
        raise RuntimeError(f"trim_box_detached_edge_slivers_u8 failed with status {rc}")
    return [int(out_b[0]), int(out_b[1]), int(out_b[2]), int(out_b[3])]


def _pack_region_list(
    regions: Sequence[Any],
) -> tuple[_KpRegionList, tuple[Any, ...]]:
    """Marshal Python region objects (`.box`, `.polygon`, `.mask`) into a contiguous `_KpRegionList`."""
    n = len(regions)
    if n == 0:
        return _KpRegionList(), ()
    reg_arr = (_KpRegion * n)()
    poly_chunks: list[np.ndarray] = []
    mask_chunks: list[np.ndarray] = []
    v_off = 0
    m_off = 0
    for i, reg in enumerate(regions):
        bx0, by0, bx1, by1 = (int(reg.box[0]), int(reg.box[1]), int(reg.box[2]), int(reg.box[3]))
        r = reg_arr[i]
        r.x0, r.y0, r.x1, r.y1 = bx0, by0, bx1, by1
        poly = reg.polygon
        if poly is not None and len(poly) > 0:
            pc = len(poly)
            p_arr = np.ascontiguousarray(poly, dtype=np.float64).reshape(pc * 2)
            poly_chunks.append(p_arr)
            r.poly_offset = v_off
            r.poly_count = pc
            v_off += pc
        else:
            r.poly_offset = 0
            r.poly_count = 0
        mask = reg.mask
        if mask is not None:
            m_arr = _u8_2d(mask, "region.mask")
            mh, mw = int(m_arr.shape[0]), int(m_arr.shape[1])
            mask_chunks.append(m_arr.reshape(-1))
            r.mask_offset = m_off
            r.mask_w = mw
            r.mask_h = mh
            m_off += mw * mh
        else:
            r.mask_offset = -1
            r.mask_w = 0
            r.mask_h = 0

    poly_buf = np.concatenate(poly_chunks) if poly_chunks else np.empty(0, dtype=np.float64)
    mask_buf = np.concatenate(mask_chunks) if mask_chunks else np.empty(0, dtype=np.uint8)
    lst = _KpRegionList(
        regions=reg_arr,
        count=n,
        poly_xy=poly_buf.ctypes.data_as(_F64P) if poly_buf.size > 0 else ctypes.cast(0, _F64P),
        poly_xy_len=int(poly_buf.size),
        masks_u8=_p_u8(mask_buf) if mask_buf.size > 0 else ctypes.cast(0, _U8P),
        masks_len=int(mask_buf.size),
    )
    return lst, (reg_arr, poly_buf, mask_buf)


def _unpack_region_list(
    lst: _KpRegionList,
) -> list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], ...] | None, np.ndarray | None]]:
    """Copy a C-owned `_KpRegionList` into standalone Python tuples `(box, polygon, mask)`."""
    n = int(lst.count)
    if n <= 0 or not lst.regions:
        return []
    poly_view = (
        np.ctypeslib.as_array(lst.poly_xy, shape=(int(lst.poly_xy_len),))
        if (lst.poly_xy and lst.poly_xy_len > 0)
        else None
    )
    mask_view = (
        np.ctypeslib.as_array(lst.masks_u8, shape=(int(lst.masks_len),))
        if (lst.masks_u8 and lst.masks_len > 0)
        else None
    )
    out: list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], ...] | None, np.ndarray | None]] = []
    for i in range(n):
        r = lst.regions[i]
        box = (int(r.x0), int(r.y0), int(r.x1), int(r.y1))
        poly: tuple[tuple[int, int], ...] | None = None
        if r.poly_count > 0 and poly_view is not None:
            o = int(r.poly_offset) * 2
            pc = int(r.poly_count)
            sub_p = poly_view[o : o + pc * 2]
            poly = tuple((int(round(float(sub_p[k * 2]))), int(round(float(sub_p[k * 2 + 1])))) for k in range(pc))
        mask: np.ndarray | None = None
        if r.mask_offset >= 0 and mask_view is not None:
            mo = int(r.mask_offset)
            mw, mh = int(r.mask_w), int(r.mask_h)
            mask = mask_view[mo : mo + mw * mh].reshape((mh, mw)).copy()
        out.append((box, poly, mask))
    return out


def _call_region_transform(
    fn_name: str,
    g: np.ndarray,
    regions: Sequence[Any],
    bg_val: int,
    *,
    rtl_mode: int | None = None,
) -> list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], ...] | None, np.ndarray | None]]:
    arr = _u8_2d(g, "g")
    h, w = arr.shape
    in_lst, _keep = _pack_region_list(regions)
    out_lst = _KpRegionList()
    lib = _load_native()
    fn = getattr(lib, fn_name)
    if rtl_mode is None:
        rc = fn(_p_u8(arr), w, h, int(bg_val), ctypes.byref(in_lst), ctypes.byref(out_lst))
    else:
        rc = fn(_p_u8(arr), w, h, int(bg_val), int(rtl_mode), ctypes.byref(in_lst), ctypes.byref(out_lst))
    if rc != 0:
        lib.kp_region_list_free(ctypes.byref(out_lst))
        raise RuntimeError(f"{fn_name} failed with status {rc}")
    try:
        return _unpack_region_list(out_lst)
    finally:
        lib.kp_region_list_free(ctypes.byref(out_lst))


def apply_overlap_exclusion_masks_c(
    g: np.ndarray, regions: Sequence[Any], bg_val: int
) -> list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], ...] | None, np.ndarray | None]]:
    return _call_region_transform("kp_apply_overlap_exclusion_masks_u8", g, regions, bg_val)


def reattribute_gutter_footnotes_c(
    g: np.ndarray, regions: Sequence[Any], bg_val: int
) -> list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], ...] | None, np.ndarray | None]]:
    return _call_region_transform("kp_reattribute_gutter_footnotes_u8", g, regions, bg_val)


def rescue_seam_overhanging_glyphs_c(
    g: np.ndarray, regions: Sequence[Any], bg_val: int, *, rtl: bool | None = None
) -> list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], ...] | None, np.ndarray | None]]:
    rtl_mode = -1 if rtl is None else (1 if rtl else 0)
    return _call_region_transform("kp_rescue_seam_overhanging_glyphs_u8", g, regions, bg_val, rtl_mode=rtl_mode)


def postprocess_regions_c(
    g: np.ndarray, regions: Sequence[Any], bg_val: int, *, rtl: bool | None = None
) -> list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], ...] | None, np.ndarray | None]]:
    rtl_mode = -1 if rtl is None else (1 if rtl else 0)
    return _call_region_transform("kp_postprocess_regions_u8", g, regions, bg_val, rtl_mode=rtl_mode)


# ---------------------------------------------------------------------------
# Unified panel detection, 8-CC, diagonal & wide-panoramic engine (L4)
# ---------------------------------------------------------------------------


def peel_dust_sliver_1d(counts: np.ndarray, total_ink: int) -> tuple[int, int]:
    c = np.ascontiguousarray(counts, dtype=np.int32)
    lo, hi = ctypes.c_int(0), ctypes.c_int(int(c.size))
    rc = _load_native().kp_peel_dust_sliver_1d(_p_i32(c), int(c.size), int(total_ink), ctypes.byref(lo), ctypes.byref(hi))
    if rc != 0:
        raise RuntimeError(f"kp_peel_dust_sliver_1d failed with status {rc}")
    return int(lo.value), int(hi.value)


def suri_vertical_strips_u8(
    w: int, h: int, *, tw: int, th: int, g: np.ndarray | None = None, bg_val: int = 255
) -> list[list[int]]:
    if g is not None and g.shape == (h, w):
        arr = _u8_2d(g, "g")
        g_ptr = _p_u8(arr)
    else:
        arr = None
        g_ptr = ctypes.cast(0, _U8P)
    cap = 64
    for _ in range(2):
        buf = np.empty(cap * 4, dtype=np.int32)
        n = _load_native().kp_suri_vertical_strips_u8(g_ptr, int(w), int(h), int(tw), int(th), int(bg_val), _p_i32(buf), cap)
        if n < 0:
            raise RuntimeError(f"kp_suri_vertical_strips_u8 failed with status {n}")
        if n <= cap:
            return [[int(buf[i * 4 + j]) for j in range(4)] for i in range(n)]
        cap = int(n)
    raise RuntimeError("kp_suri_vertical_strips_u8 exceeded capacity")


def cc_split_box_u8(
    g: np.ndarray, content_u8: np.ndarray, box: Sequence[int], page_area: int, *, rtl: bool = True
) -> list[list[int]]:
    arr = _u8_2d(g, "g")
    cu8 = _u8_2d(content_u8, "content_u8")
    if cu8.shape != arr.shape:
        raise ValueError(f"content_u8 shape {cu8.shape} != g shape {arr.shape}")
    if len(box) != 4:
        raise ValueError(f"box must have 4 ints, got len={len(box)}")
    h, w = arr.shape
    b4 = np.ascontiguousarray([int(box[0]), int(box[1]), int(box[2]), int(box[3])], dtype=np.int32)
    out = np.empty(32 * 4, dtype=np.int32)
    n = _load_native().kp_cc_split_box_u8(_p_u8(arr), _p_u8(cu8), w, h, _p_i32(b4), int(page_area), 1 if rtl else 0, _p_i32(out), 32)
    if n < 0:
        raise RuntimeError(f"kp_cc_split_box_u8 failed with status {n}")
    return [[int(out[i * 4 + j]) for j in range(4)] for i in range(min(int(n), 32))]


def detect_panels_u8(
    g: np.ndarray, *, rtl: bool = True, target_w: int = 480, target_h: int = 800
) -> tuple[list[list[int]], int]:
    arr = _u8_2d(g, "g")
    h, w = arr.shape
    bg = ctypes.c_int(255)
    cap = 64
    for _ in range(2):
        buf = np.empty(cap * 4, dtype=np.int32)
        n = _load_native().kp_detect_panels_u8(
            _p_u8(arr), w, h, 1 if rtl else 0, int(target_w), int(target_h), _p_i32(buf), cap, ctypes.byref(bg)
        )
        if n < 0:
            raise RuntimeError(f"kp_detect_panels_u8 failed with status {n}")
        if n <= cap:
            return [[int(buf[i * 4 + j]) for j in range(4)] for i in range(n)], int(bg.value)
        cap = int(n)
    raise RuntimeError("kp_detect_panels_u8 exceeded capacity")


def find_best_diagonal_cut_u8(
    g: np.ndarray,
    box: tuple[int, int, int, int],
    poly: Sequence[tuple[float, float]],
    bg_val: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], int] | None:
    arr = _u8_2d(g, "g")
    h, w = arr.shape
    n_p = len(poly)
    if n_p < 3:
        return None
    b4 = np.ascontiguousarray([int(box[0]), int(box[1]), int(box[2]), int(box[3])], dtype=np.int32)
    p_flat = np.ascontiguousarray(poly, dtype=np.float64).reshape(n_p * 2)
    pa = np.empty(64, dtype=np.float64)
    pb = np.empty(64, dtype=np.float64)
    na, nb, fam = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    rc = _load_native().kp_find_best_diagonal_cut_u8(
        _p_u8(arr), w, h, _p_i32(b4), p_flat.ctypes.data_as(_F64P), n_p, int(bg_val),
        pa.ctypes.data_as(_F64P), ctypes.byref(na), pb.ctypes.data_as(_F64P), ctypes.byref(nb), 32, ctypes.byref(fam),
    )
    if rc < 0:
        raise RuntimeError(f"kp_find_best_diagonal_cut_u8 failed with status {rc}")
    if rc == 0:
        return None
    poly_a = [(float(pa[i * 2]), float(pa[i * 2 + 1])) for i in range(int(na.value))]
    poly_b = [(float(pb[i * 2]), float(pb[i * 2 + 1])) for i in range(int(nb.value))]
    return poly_a, poly_b, int(fam.value)


def detect_panel_regions_c(
    g: np.ndarray,
    *,
    rtl: bool = True,
    target_w: int = 480,
    target_h: int = 800,
    diagonal_panels: bool = True,
    split_wide_panels: bool = False,
) -> tuple[list[tuple[tuple[int, int, int, int], tuple[tuple[int, int], ...] | None, np.ndarray | None]], int]:
    arr = _u8_2d(g, "g")
    h, w = arr.shape
    out_lst = _KpRegionList()
    bg = ctypes.c_int(255)
    lib = _load_native()
    rc = lib.kp_detect_panel_regions_u8(
        _p_u8(arr), w, h, 1 if rtl else 0, int(target_w), int(target_h),
        1 if diagonal_panels else 0, 1 if split_wide_panels else 0,
        ctypes.byref(out_lst), ctypes.byref(bg),
    )
    if rc != 0:
        lib.kp_region_list_free(ctypes.byref(out_lst))
        raise RuntimeError(f"kp_detect_panel_regions_u8 failed with status {rc}")
    try:
        return _unpack_region_list(out_lst), int(bg.value)
    finally:
        lib.kp_region_list_free(ctypes.byref(out_lst))


# ---------------------------------------------------------------------------
# Reading-order DAG, Global DP upright packer & typography floor
# ---------------------------------------------------------------------------


def order_panel_boxes(boxes: list[list[int]], rtl: bool = True, tol: int = 12) -> list[list[int]]:
    """Order detected panel bounding boxes in natural manga/comic reading order via C11."""
    n = len(boxes)
    if n <= 1:
        return list(boxes)
    flat = np.ascontiguousarray(boxes, dtype=np.int32).reshape(n * 4)
    out_idx = np.empty(n, dtype=np.int32)
    rc = _load_native().order_panel_boxes_c(_p_i32(flat), n, 1 if rtl else 0, int(tol), _p_i32(out_idx))
    if rc != 0:
        raise RuntimeError(f"order_panel_boxes_c failed with status {rc}")
    return [boxes[int(i)] for i in out_idx.tolist()]


def pack_upright_dp_c(
    page_w: int, page_h: int, boxes: list[list[int]], *,
    rtl: bool, target_w: int, target_h: int, target_zoom: float, max_zoom: float,
    min_solo_ratio: float, gap: int, min_scales: Sequence[float] | None = None,
) -> list[tuple[list[list[int]], list[float], str]]:
    """Run single-source C11 Global DP upright panel packer."""
    n = len(boxes)
    base_scale = min(target_w / float(max(1, page_w)), target_h / float(max(1, page_h)))
    if n <= 1:
        return [([[0, 0, page_w, page_h]], [base_scale], "whole")]
    flat = np.ascontiguousarray(boxes, dtype=np.int32).reshape(n * 4)
    sc_start = np.empty(n, dtype=np.int32)
    sc_cnt = np.empty(n, dtype=np.int32)
    sc_lay = np.empty(n, dtype=np.int32)
    p_scales = np.empty(n, dtype=np.float32)
    if min_scales is not None and len(min_scales) >= n:
        ms_arr = np.ascontiguousarray(min_scales[:n], dtype=np.float32)
        ms_ptr = _p_f32(ms_arr)
    else:
        ms_ptr = ctypes.cast(0, _F32P)
    n_scr = _load_native().pack_upright_dp_c(
        _p_i32(flat), n, int(page_w), int(page_h), 1 if rtl else 0,
        int(target_w), int(target_h), float(target_zoom), float(max_zoom), float(min_solo_ratio),
        int(gap), ms_ptr, _p_i32(sc_start), _p_i32(sc_cnt), _p_i32(sc_lay), _p_f32(p_scales),
    )
    if n_scr < 0:
        raise RuntimeError(f"pack_upright_dp_c failed with status {n_scr}")
    if n_scr == 0:
        return [([[0, 0, page_w, page_h]], [base_scale], "whole")]
    screens: list[tuple[list[list[int]], list[float], str]] = []
    for s in range(int(n_scr)):
        st, cnt = int(sc_start[s]), int(sc_cnt[s])
        screens.append((boxes[st : st + cnt], [float(p_scales[st + m]) for m in range(cnt)], _LAYOUT_NAMES.get(int(sc_lay[s]), "solo")))
    return screens


def estimate_panel_min_scales(
    gray: np.ndarray,
    boxes: Sequence[Sequence[int]],
    *,
    base_scale: float,
    max_z: float,
    min_glyph_px: float = 9.5,
) -> list[float]:
    """Estimate per-panel minimum legible scale floor from enclosed-bubble text CC heights via C11."""
    n = len(boxes)
    if n == 0:
        return []
    g = _u8_2d(gray)
    h, w = g.shape
    flat = np.ascontiguousarray([[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes], dtype=np.int32).reshape(n * 4)
    out = np.empty(n, dtype=np.float32)
    rc = _load_native().estimate_panel_min_scales_c(
        _p_u8(g), w, h, _p_i32(flat), n, float(base_scale), float(max_z), float(min_glyph_px), _p_f32(out)
    )
    if rc != 0:
        raise RuntimeError(f"estimate_panel_min_scales_c failed with status {rc}")
    return [float(v) for v in out.tolist()]


def gamma_lut_u8(gamma: float) -> np.ndarray:
    """Compute canonical 256-entry uint8 gamma lookup table via C11."""
    out = np.empty(256, dtype=np.uint8)
    rc = _load_native().kp_gamma_lut_u8(float(gamma), _p_u8(out))
    if rc != 0:
        raise ValueError(f"kp_gamma_lut_u8 failed for gamma={gamma!r} (status {rc})")
    return out


def rotate_xtg_bits_90(src_xtg: np.ndarray, sw: int, sh: int, rot_dir: int) -> np.ndarray:
    """Losslessly rotate packed 1-bit MSB-first XTG bitplane (rot_dir: 0=none, 1=cw, 2=ccw) via C11."""
    wi, hi = _valid_positive_dims(sw, sh, "xtg dimensions")
    rd = int(rot_dir)
    if rd not in (0, 1, 2):
        raise ValueError(f"rot_dir must be 0, 1, or 2, got {rot_dir!r}")
    src = _u8_payload(src_xtg, ((wi + 7) // 8) * hi, "src_xtg")
    dw, dh = (wi, hi) if rd == 0 else (hi, wi)
    out = np.empty(((dw + 7) // 8) * dh, dtype=np.uint8)
    rc = _load_native().kp_rotate_xtg_bits_90(_p_u8(src), wi, hi, rd, _p_u8(out))
    if rc != 0:
        raise RuntimeError(f"kp_rotate_xtg_bits_90 failed with status {rc}")
    return out


def render_canvas_to_page_c(
    canvas: np.ndarray,
    target_w: int,
    target_h: int,
    *,
    bit_depth: int,
    dither_mode: str,
    gamma: float,
    strength: float,
    threshold: float,
    xth_levels: tuple[float, float, float, float] | None = None,
    landscape_rot: int = 1,
) -> bytes:
    """Render 2D grayscale canvas into complete 22-byte header + XTG/XTH payload via C11."""
    arr = _u8_2d(canvas, "canvas")
    ch, cw = arr.shape
    tw, th = _valid_positive_dims(target_w, target_h, "target dimensions")
    bd = int(bit_depth)
    if bd not in (1, 2):
        raise ValueError(f"bit_depth must be 1 or 2, got {bit_depth!r}")
    data_sz = ((tw + 7) // 8) * th if bd == 1 else tw * ((th + 7) // 8) * 2
    out = np.empty(22 + data_sz, dtype=np.uint8)
    if xth_levels is not None:
        if len(xth_levels) != 4:
            raise ValueError(f"xth_levels must have length 4, got {len(xth_levels)}")
        lv = np.ascontiguousarray(xth_levels, dtype=np.float32)
        lv_ptr = _p_f32(lv)
    else:
        lv_ptr = ctypes.cast(0, _F32P)
    n = _load_native().kp_render_canvas_to_page_u8(
        _p_u8(arr), cw, ch, tw, th, bd, _XTH_MODE_MAP.get(dither_mode, 0),
        float(gamma), float(strength), float(threshold), lv_ptr, int(landscape_rot),
        _p_u8(out), int(out.size),
    )
    if n < 0:
        raise RuntimeError(f"kp_render_canvas_to_page_u8 failed with status {n}")
    return out[:n].tobytes()


def rotate_insets_for_landscape_c(
    insets: tuple[int, int, int, int], rot_mode: int
) -> tuple[int, int, int, int]:
    """Map portrait bezel insets `(top, right, bottom, left)` into logical landscape coordinates via C11."""
    if len(insets) != 4:
        raise ValueError(f"insets must have length 4, got {len(insets)}")
    in4 = np.ascontiguousarray([int(v) for v in insets], dtype=np.int32)
    out4 = np.empty(4, dtype=np.int32)
    rc = _load_native().kp_rotate_insets_for_landscape(_p_i32(in4), int(rot_mode), _p_i32(out4))
    if rc != 0:
        raise RuntimeError(f"kp_rotate_insets_for_landscape failed with status {rc}")
    return (int(out4[0]), int(out4[1]), int(out4[2]), int(out4[3]))


def footer_reserve_px_c(progress_bar: bool, bar_height: int, page_numbers: bool, screen_h: int) -> int:
    """Compute footer vertical clearance in pixels via C11."""
    return int(
        _load_native().kp_footer_reserve_px(
            1 if progress_bar else 0, int(bar_height), 1 if page_numbers else 0, int(screen_h)
        )
    )


class _SimpleRegion:
    __slots__ = ("box", "polygon", "mask")

    def __init__(self, box: Sequence[int], polygon: Any, mask: Any) -> None:
        self.box = box
        self.polygon = polygon
        self.mask = mask


def compose_screen_u8_c(
    gray: np.ndarray,
    grp: Sequence[Sequence[int]],
    scales: Sequence[float],
    layout: str,
    *,
    rtl: bool = True,
    target_w: int = 480,
    target_h: int = 800,
    gap: int = 12,
    bg: int = 255,
    polygons: Sequence[Sequence[tuple[int, int]] | None] | None = None,
    masks: Sequence[np.ndarray | None] | None = None,
    bottom_reserve: int = 0,
    insets: tuple[int, int, int, int] = (0, 0, 0, 0),
    descreen_halftones: bool = False,
) -> np.ndarray:
    """Compose 1-4 panels directly onto a `(target_h, target_w)` uint8 canvas via single-source C11."""
    g = _u8_2d(gray)
    gh, gw = g.shape
    tw, th = _valid_positive_dims(target_w, target_h, "target dimensions")
    if len(insets) != 4:
        raise ValueError(f"insets must have length 4, got {len(insets)}")
    n = len(grp)
    if len(scales) != n:
        raise ValueError(f"scales length {len(scales)} != grp length {n}")
    regs = [
        _SimpleRegion(
            grp[i],
            polygons[i] if (polygons is not None and i < len(polygons)) else None,
            masks[i] if (masks is not None and i < len(masks)) else None,
        )
        for i in range(n)
    ]
    reg_lst, _keep = _pack_region_list(regs)
    sc_arr = np.ascontiguousarray(scales, dtype=np.float32) if n > 0 else np.empty(0, dtype=np.float32)
    sc_ptr = _p_f32(sc_arr) if n > 0 else ctypes.cast(0, _F32P)
    ins_arr = np.ascontiguousarray([int(v) for v in insets], dtype=np.int32)
    out = np.empty((th, tw), dtype=np.uint8)
    rc = _load_native().kp_compose_screen_u8(
        _p_u8(g), gw, gh, ctypes.byref(reg_lst), 0, n, sc_ptr,
        _LAYOUT_IDS.get(layout, 2), 1 if rtl else 0,
        tw, th, int(gap), int(bg), int(bottom_reserve),
        _p_i32(ins_arr), 1 if descreen_halftones else 0, _p_u8(out),
    )
    if rc != 0:
        raise RuntimeError(f"kp_compose_screen_u8 failed with status {rc}")
    return out


def smart_split_landscape_halves_boxes_u8(gray: np.ndarray, pad: int = 2) -> list[tuple[int, int, int, int]]:
    """Compute bubble-safe landscape-halves / webtoon slice crop boxes via C11."""
    g = _u8_2d(gray)
    h, w = g.shape
    out = np.empty(24 * 4, dtype=np.int32)
    n = _load_native().kp_smart_split_landscape_halves_u8(_p_u8(g), w, h, int(pad), _p_i32(out), 24)
    if n < 0:
        raise RuntimeError(f"kp_smart_split_landscape_halves_u8 failed with status {n}")
    return [(int(out[i * 4]), int(out[i * 4 + 1]), int(out[i * 4 + 2]), int(out[i * 4 + 3])) for i in range(min(int(n), 24))]


def xtc_build_thumbnail_u8(
    page0_blob: bytes, max_side: int = 200, rot_mode: int = 0
) -> tuple[bytes, int, int]:
    """Build upright 1-bit XTG cover thumbnail from page 0 blob via C11."""
    buf = np.frombuffer(page0_blob, dtype=np.uint8)
    ms = max(8, int(max_side))
    out_cap = 22 + ((ms + 7) // 8) * ms + 64
    out = np.empty(out_cap, dtype=np.uint8)
    tw, th = ctypes.c_int(0), ctypes.c_int(0)
    n = _load_native().kp_xtc_build_thumbnail_u8(
        _p_u8(buf), int(buf.size), ms, int(rot_mode), _p_u8(out), out_cap, ctypes.byref(tw), ctypes.byref(th)
    )
    if n <= 0:
        raise RuntimeError(f"kp_xtc_build_thumbnail_u8 failed with status {n}")
    return out[:n].tobytes(), int(tw.value), int(th.value)


def _cstr_utf8(text: str) -> bytes:
    return text.split("\x00", 1)[0].encode("utf-8", errors="ignore")


def xtc_build_mem(
    *,
    bit_depth: int,
    width: int,
    height: int,
    rtl: bool,
    title: str,
    author: str,
    publisher: str,
    language: str,
    created_ts: int,
    chapters: Sequence[tuple[str, int, int]],
    page_blobs: Sequence[bytes],
    page_rots: Sequence[int],
    show_progress_bar: bool,
    bar_height: int,
    skip_cover: bool,
    show_page_numbers: bool,
    insets: tuple[int, int, int, int],
    corner_pad: int,
    embed_thumbnail: bool,
) -> bytes:
    """Assemble full CrossPoint v2.1.0 XTC/XTCH container in memory via single-source C11."""
    lib = _load_native()
    n_ch = len(chapters)
    n_pg = len(page_blobs)
    if len(page_rots) != n_pg:
        raise ValueError(f"page_rots length {len(page_rots)} != page_blobs length {n_pg}")
    if len(insets) != 4:
        raise ValueError(f"insets must have length 4, got {len(insets)}")

    ch_bytes = [_cstr_utf8(name) for name, _, _ in chapters]
    ch_names_arr = (ctypes.c_char_p * n_ch)(*ch_bytes) if n_ch > 0 else ctypes.cast(0, _CHAR_PP)
    ch_s1 = np.ascontiguousarray([int(s1) for _, s1, _ in chapters], dtype=np.int32) if n_ch > 0 else np.empty(0, dtype=np.int32)
    ch_e1 = np.ascontiguousarray([int(e1) for _, _, e1 in chapters], dtype=np.int32) if n_ch > 0 else np.empty(0, dtype=np.int32)

    pg_arrs = [np.frombuffer(b, dtype=np.uint8) for b in page_blobs]
    pg_ptrs = (_U8P * n_pg)(*(_p_u8(a) for a in pg_arrs))
    pg_sizes = np.ascontiguousarray([int(a.size) for a in pg_arrs], dtype=np.int32)
    pg_rots = np.ascontiguousarray([int(r) for r in page_rots], dtype=np.int32)
    ins_arr = np.ascontiguousarray([max(0, int(v)) for v in insets], dtype=np.int32)

    out_ptr = _U8P()
    out_sz = ctypes.c_uint64(0)
    rc = lib.kp_xtc_build_mem(
        int(bit_depth), int(width), int(height), 1 if rtl else 0,
        _cstr_utf8(title), _cstr_utf8(author), _cstr_utf8(publisher), _cstr_utf8(language),
        int(created_ts) & 0xFFFFFFFF,
        ch_names_arr,
        _p_i32(ch_s1) if n_ch > 0 else ctypes.cast(0, _I32P),
        _p_i32(ch_e1) if n_ch > 0 else ctypes.cast(0, _I32P),
        n_ch,
        pg_ptrs, _p_i32(pg_sizes), _p_i32(pg_rots), n_pg,
        1 if show_progress_bar else 0, int(bar_height), 1 if skip_cover else 0,
        1 if show_page_numbers else 0, _p_i32(ins_arr), max(0, int(corner_pad)),
        1 if embed_thumbnail else 0,
        ctypes.byref(out_ptr), ctypes.byref(out_sz),
    )
    if rc != 0:
        if out_ptr:
            lib.kp_free_buf(out_ptr)
        raise RuntimeError(f"kp_xtc_build_mem failed with status {rc}")
    try:
        return ctypes.string_at(out_ptr, int(out_sz.value))
    finally:
        lib.kp_free_buf(out_ptr)


def xtc_validate_mem(data: bytes) -> dict[str, Any]:
    """Validate an in-memory CrossPoint v2.1.0 XTC/XTCH container via single-source C11."""
    buf = np.frombuffer(data, dtype=np.uint8)
    info = _KpXtcInfo()
    rc = _load_native().kp_xtc_validate_mem(
        _p_u8(buf) if buf.size > 0 else ctypes.cast(0, _U8P),
        int(buf.size),
        ctypes.byref(info),
    )
    if rc != 0:
        raise ValueError(f"Invalid XTC/XTCH container (C11 validator rc={rc})")
    return {
        "bit_depth": int(info.bit_depth),
        "version": (int(info.version_major), int(info.version_minor)),
        "page_count": int(info.page_count),
        "read_direction": int(info.read_direction),
        "width": int(info.width),
        "height": int(info.height),
        "chapter_count": int(info.chapter_count),
        "has_thumbnails": bool(info.has_thumbnails),
        "thumb_width": int(info.thumb_width),
        "thumb_height": int(info.thumb_height),
        "thumb_offset": int(info.thumb_offset),
        "title": bytes(info.title).split(b"\x00", 1)[0].decode("utf-8", errors="strict"),
        "author": bytes(info.author).split(b"\x00", 1)[0].decode("utf-8", errors="strict"),
        "publisher": bytes(info.publisher).split(b"\x00", 1)[0].decode("utf-8", errors="strict"),
        "language": bytes(info.language).split(b"\x00", 1)[0].decode("utf-8", errors="strict"),
    }


# ---------------------------------------------------------------------------
# Full-page pipeline helpers & 10-axis orthogonal QA auditor (L6)
# ---------------------------------------------------------------------------


def measure_trim_ink_lost_u8(
    pre_trim: np.ndarray, tx0: int, ty0: int, tx1: int, ty1: int, post_bg: int
) -> int:
    """Measure real lost interior ink after margin trim via D4-canonical C11."""
    arr = _u8_2d(pre_trim, "pre_trim")
    ph, pw = arr.shape
    rc = _load_native().kp_measure_trim_ink_lost_u8(
        _p_u8(arr), pw, ph, int(tx0), int(ty0), int(tx1), int(ty1), int(post_bg)
    )
    if rc < 0:
        raise RuntimeError(f"kp_measure_trim_ink_lost_u8 failed with status {rc}")
    return int(rc)


def audit_detached_dropped_ink_c(
    gray: np.ndarray, boxes: Sequence[Sequence[int]], bg_val: int
) -> dict[str, int]:
    g = _u8_2d(gray)
    h, w = g.shape
    n = len(boxes)
    flat = np.ascontiguousarray([[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes], dtype=np.int32).reshape(n * 4) if n > 0 else np.empty(0, dtype=np.int32)
    out4 = np.empty(4, dtype=np.int32)
    rc = _load_native().kp_audit_detached_dropped_ink_u8(
        _p_u8(g), w, h, _p_i32(flat) if n > 0 else ctypes.cast(0, _I32P), n, int(bg_val), _p_i32(out4)
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_detached_dropped_ink_u8 failed with status {rc}")
    return {
        "raw_dropped_px": int(out4[0]),
        "detached_cc_count": int(out4[1]),
        "detached_px": int(out4[2]),
        "detached_max_cc_px": int(out4[3]),
    }


def audit_overlap_conservation_c(
    gray: np.ndarray, regions: Sequence[Any], bg_val: int
) -> dict[str, float | int]:
    g = _u8_2d(gray)
    h, w = g.shape
    rlst, _keep = _pack_region_list(regions)
    cov, dup_f = ctypes.c_double(1.0), ctypes.c_double(0.0)
    dup_px, dup_max = ctypes.c_int(0), ctypes.c_int(0)
    rc = _load_native().kp_audit_overlap_conservation_u8(
        _p_u8(g), w, h, ctypes.byref(rlst), int(bg_val),
        ctypes.byref(cov), ctypes.byref(dup_px), ctypes.byref(dup_f), ctypes.byref(dup_max),
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_overlap_conservation_u8 failed with status {rc}")
    return {
        "ink_coverage_frac": float(cov.value),
        "duplicate_ink_px": int(dup_px.value),
        "duplicate_ink_frac": float(dup_f.value),
        "duplicate_max_cc_px": int(dup_max.value),
    }


def audit_bubble_text_bisection_c(
    gray: np.ndarray, regions: Sequence[Any]
) -> dict[str, int]:
    g = _u8_2d(gray)
    h, w = g.shape
    rlst, _keep = _pack_region_list(regions)
    bt, bb = ctypes.c_int(0), ctypes.c_int(0)
    rc = _load_native().kp_audit_bubble_text_bisection_u8(
        _p_u8(g), w, h, ctypes.byref(rlst), ctypes.byref(bt), ctypes.byref(bb)
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_bubble_text_bisection_u8 failed with status {rc}")
    return {"bisected_text_ccs": int(bt.value), "bisected_bubbles": int(bb.value)}


def audit_per_box_undersplit_c(
    gray: np.ndarray, boxes: Sequence[Sequence[int]], bg_val: int
) -> dict[str, int]:
    g = _u8_2d(gray)
    h, w = g.shape
    n = len(boxes)
    flat = np.ascontiguousarray([[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes], dtype=np.int32).reshape(n * 4) if n > 0 else np.empty(0, dtype=np.int32)
    out3 = np.empty(3, dtype=np.int32)
    rc = _load_native().kp_audit_per_box_undersplit_u8(
        _p_u8(g), w, h, _p_i32(flat) if n > 0 else ctypes.cast(0, _I32P), n, int(bg_val), _p_i32(out3)
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_per_box_undersplit_u8 failed with status {rc}")
    return {
        "box_unsplit_h_gutters": int(out3[0]),
        "box_unsplit_v_gutters": int(out3[1]),
        "worst_box_unsplit_gutters": int(out3[2]),
    }


def audit_spread_seam_c(
    gray: np.ndarray, *, was_split: bool, split_x: int | None = None
) -> dict[str, float | int | bool]:
    g = _u8_2d(gray)
    h, w = g.shape
    is_w, bt, miss = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    ink_f = ctypes.c_double(0.0)
    rc = _load_native().kp_audit_spread_seam_u8(
        _p_u8(g), w, h, 1 if was_split else 0, -1 if split_x is None else int(split_x),
        ctypes.byref(is_w), ctypes.byref(bt), ctypes.byref(ink_f), ctypes.byref(miss),
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_spread_seam_u8 failed with status {rc}")
    return {
        "is_wide_spread": bool(is_w.value),
        "spread_seam_bisected_text": int(bt.value),
        "spread_seam_ink_frac": float(ink_f.value),
        "spread_missed_gutter": bool(miss.value),
    }


def audit_reading_order_c(
    boxes: Sequence[Sequence[int]], page_w: int, page_h: int, *, rtl: bool = True
) -> dict[str, int | bool]:
    n = len(boxes)
    flat = np.ascontiguousarray([[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes], dtype=np.int32).reshape(n * 4) if n > 0 else np.empty(0, dtype=np.int32)
    inv, mir = ctypes.c_int(0), ctypes.c_int(1)
    rc = _load_native().kp_audit_reading_order_u8(
        _p_i32(flat) if n > 0 else ctypes.cast(0, _I32P), n, int(page_w), int(page_h), 1 if rtl else 0,
        ctypes.byref(inv), ctypes.byref(mir),
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_reading_order_u8 failed with status {rc}")
    return {"order_inversions": int(inv.value), "mirror_symmetric": bool(mir.value)}


def audit_packing_geometry_c(
    screens: Sequence[tuple[list[list[int]], list[float], str]], target_w: int, target_h: int
) -> dict[str, float]:
    n_scr = len(screens)
    if n_scr == 0:
        return {"min_effective_scale": 1.0, "max_scale_disparity": 1.0, "min_screen_fill": 1.0}
    flat_boxes: list[list[int]] = []
    flat_scales: list[float] = []
    starts: list[int] = []
    counts: list[int] = []
    for grp, scs, _ in screens:
        starts.append(len(flat_boxes))
        counts.append(len(grp))
        for b, sc in zip(grp, scs, strict=True):
            flat_boxes.append([int(b[0]), int(b[1]), int(b[2]), int(b[3])])
            flat_scales.append(float(sc))
    b_arr = np.ascontiguousarray(flat_boxes, dtype=np.int32).reshape(-1) if flat_boxes else np.empty(0, dtype=np.int32)
    s_arr = np.ascontiguousarray(flat_scales, dtype=np.float32) if flat_scales else np.empty(0, dtype=np.float32)
    st_arr = np.ascontiguousarray(starts, dtype=np.int32)
    ct_arr = np.ascontiguousarray(counts, dtype=np.int32)
    mn_sc, mx_dp, mn_fl = ctypes.c_double(1.0), ctypes.c_double(1.0), ctypes.c_double(1.0)
    rc = _load_native().kp_audit_packing_geometry(
        _p_i32(b_arr) if b_arr.size > 0 else ctypes.cast(0, _I32P),
        _p_f32(s_arr) if s_arr.size > 0 else ctypes.cast(0, _F32P),
        _p_i32(st_arr), _p_i32(ct_arr), n_scr, int(target_w), int(target_h),
        ctypes.byref(mn_sc), ctypes.byref(mx_dp), ctypes.byref(mn_fl),
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_packing_geometry failed with status {rc}")
    return {
        "min_effective_scale": float(mn_sc.value),
        "max_scale_disparity": float(mx_dp.value),
        "min_screen_fill": float(mn_fl.value),
    }


def audit_rendered_screen_c(
    canvas_gray: np.ndarray,
    rendered_gray: np.ndarray,
    stamped_gray: np.ndarray | None,
    bg_val: int,
    *,
    footer_rows: int = 16,
    insets: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> dict[str, float | int | bool]:
    cg = _u8_2d(canvas_gray, "canvas_gray")
    rg = _u8_2d(rendered_gray, "rendered_gray")
    if cg.shape != rg.shape:
        raise ValueError(f"canvas_gray shape {cg.shape} != rendered_gray shape {rg.shape}")
    sg: np.ndarray | None = None
    if stamped_gray is not None:
        sg = _u8_2d(stamped_gray, "stamped_gray")
        if sg.shape != rg.shape:
            raise ValueError(f"stamped_gray shape {sg.shape} != rendered_gray shape {rg.shape}")
    if len(insets) != 4:
        raise ValueError(f"insets must have length 4, got {len(insets)}")
    h, w = rg.shape
    ins_arr = np.ascontiguousarray([max(0, int(v)) for v in insets], dtype=np.int32)
    out = _KpScreenAudit()
    rc = _load_native().kp_audit_rendered_screen_u8(
        _p_u8(cg), _p_u8(rg), _p_u8(sg) if sg is not None else ctypes.cast(0, _U8P),
        w, h, int(bg_val), int(footer_rows), _p_i32(ins_arr), ctypes.byref(out),
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_rendered_screen_u8 failed with status {rc}")
    return {
        "stroke_survival_frac": float(out.stroke_survival_frac),
        "stroke_seed_px": int(out.stroke_seed_px),
        "rendered_fg_frac": float(out.rendered_fg_frac),
        "is_washed_out": bool(out.is_washed_out),
        "is_crushed": bool(out.is_crushed),
        "is_near_empty": bool(out.is_near_empty),
        "center_offset_x_frac": float(out.center_offset_x_frac),
        "center_offset_y_frac": float(out.center_offset_y_frac),
        "footer_collision_px": int(out.footer_collision_px),
        "footer_text_collision_px": int(out.footer_text_collision_px),
        "footer_legible": bool(out.footer_legible),
    }


def audit_folio_c(
    raw_gray: np.ndarray, pruned_gray: np.ndarray, trimmed_gray: np.ndarray
) -> dict[str, int | bool]:
    rg = _u8_2d(raw_gray, "raw_gray")
    pg = _u8_2d(pruned_gray, "pruned_gray")
    if pg.shape != rg.shape:
        raise ValueError(f"pruned_gray shape {pg.shape} != raw_gray shape {rg.shape}")
    tg = _u8_2d(trimmed_gray, "trimmed_gray")
    rh, rw = rg.shape
    th, tw = tg.shape
    p_px, fp, surv = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    rc = _load_native().kp_audit_folio_u8(
        _p_u8(rg), _p_u8(pg), rw, rh, _p_u8(tg), tw, th,
        ctypes.byref(p_px), ctypes.byref(fp), ctypes.byref(surv),
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_folio_u8 failed with status {rc}")
    return {
        "folio_pruned_px": int(p_px.value),
        "folio_fp_risk": bool(fp.value),
        "surviving_folio_suspect": bool(surv.value),
    }


def audit_box_empty_margin_c(
    gray: np.ndarray, boxes: Sequence[Sequence[int]], bg_val: int
) -> dict[str, float | int]:
    g = _u8_2d(gray)
    h, w = g.shape
    n = len(boxes)
    flat = np.ascontiguousarray([[int(b[0]), int(b[1]), int(b[2]), int(b[3])] for b in boxes], dtype=np.int32).reshape(n * 4) if n > 0 else np.empty(0, dtype=np.int32)
    wf = ctypes.c_double(0.0)
    fl = ctypes.c_int(0)
    rc = _load_native().kp_audit_box_empty_margin_u8(
        _p_u8(g), w, h, _p_i32(flat) if n > 0 else ctypes.cast(0, _I32P), n, int(bg_val),
        ctypes.byref(wf), ctypes.byref(fl),
    )
    if rc != 0:
        raise RuntimeError(f"kp_audit_box_empty_margin_u8 failed with status {rc}")
    return {"max_box_empty_margin_frac": float(wf.value), "offcenter_box_count": int(fl.value)}


def audit_score_page_c(
    *,
    detached_max_cc_px: int,
    detached_px: int,
    duplicate_ink_px: int,
    duplicate_ink_frac: float,
    bisected_text_ccs: int,
    bisected_bubbles: int,
    worst_box_unsplit_gutters: int,
    cramped_splittable: bool,
    spread_seam_bisected_text: int,
    spread_missed_gutter: bool,
    order_inversions: int,
    mirror_symmetric: bool,
    min_effective_scale: float,
    max_scale_disparity: float,
    max_box_empty_margin_frac: float,
    trim_ink_lost_px: int,
    folio_fp_risk: bool,
    surviving_folio_suspect: bool,
    min_stroke_survival: float,
    any_washed_out: bool,
    any_crushed: bool,
    any_near_empty: bool,
    max_center_offset_x: float,
    max_footer_text_collision_px: int,
    all_footers_legible: bool,
) -> tuple[int, float]:
    m = _KpPageAudit(
        detached_max_cc_px=int(detached_max_cc_px),
        detached_px=int(detached_px),
        duplicate_ink_px=int(duplicate_ink_px),
        duplicate_ink_frac=float(duplicate_ink_frac),
        bisected_text_ccs=int(bisected_text_ccs),
        bisected_bubbles=int(bisected_bubbles),
        worst_box_unsplit_gutters=int(worst_box_unsplit_gutters),
        spread_seam_bisected_text=int(spread_seam_bisected_text),
        spread_missed_gutter=1 if spread_missed_gutter else 0,
        order_inversions=int(order_inversions),
        mirror_symmetric=1 if mirror_symmetric else 0,
        min_effective_scale=float(min_effective_scale),
        max_scale_disparity=float(max_scale_disparity),
        max_box_empty_margin_frac=float(max_box_empty_margin_frac),
        trim_ink_lost_px=int(trim_ink_lost_px),
        folio_fp_risk=1 if folio_fp_risk else 0,
        surviving_folio_suspect=1 if surviving_folio_suspect else 0,
        min_stroke_survival=float(min_stroke_survival),
        any_washed_out=1 if any_washed_out else 0,
        any_crushed=1 if any_crushed else 0,
        any_near_empty=1 if any_near_empty else 0,
        max_footer_text_collision_px=int(max_footer_text_collision_px),
        all_footers_legible=1 if all_footers_legible else 0,
    )
    flags = ctypes.c_uint32(0)
    score = float(
        _load_native().kp_audit_score_page(
            ctypes.byref(m), 1 if cramped_splittable else 0, float(max_center_offset_x), ctypes.byref(flags)
        )
    )
    return int(flags.value), score
