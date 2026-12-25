"""Thin Python API wrapping the single-source C11/WASM panel & diagonal engine (`csrc/kp_panels.c`)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from komapress._capi import (
    apply_overlap_exclusion_masks_c,
    cc_split_box_u8,
    cut_slices_speech_bubble,
    detect_panel_regions_c,
    detect_panels_u8,
    find_best_diagonal_cut_u8,
    infer_canvas_bg_u8,
    peel_dust_sliver_1d,
    reattribute_gutter_footnotes_c,
    rescue_seam_overhanging_glyphs_c,
    suri_vertical_strips_u8,
)
from komapress._capi import order_panel_boxes as _order_boxes
from komapress.config import DEFAULT_HEIGHT, DEFAULT_WIDTH

_cut_slices_speech_bubble = cut_slices_speech_bubble
_peel_dust_sliver_1d = peel_dust_sliver_1d
find_best_diagonal_cut = find_best_diagonal_cut_u8


@dataclass(frozen=True, slots=True)
class PanelRegion:
    """Detected panel bounding box plus optional polygon or exact 2D pixel clip mask."""

    box: tuple[int, int, int, int]
    polygon: tuple[tuple[int, int], ...] | None = None
    mask: np.ndarray | None = field(default=None, compare=False, repr=False)


def _as_gray_u8(gray: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(gray, np.ndarray):
        return gray if (gray.dtype == np.uint8 and gray.flags.c_contiguous) else np.ascontiguousarray(gray, dtype=np.uint8)
    return np.asarray(gray, dtype=np.uint8)


def infer_canvas_bg(g: np.ndarray) -> int:
    """Infer optimal letterbox/pillarbox canvas background (0 for dark bleed, 255 for bright/paper) via C11."""
    return infer_canvas_bg_u8(g)


def _suri_vertical_strips(
    w: int,
    h: int,
    tw: int = DEFAULT_WIDTH,
    th: int = DEFAULT_HEIGHT,
    g: np.ndarray | None = None,
    bg_val: int = 255,
) -> list[list[int]]:
    return suri_vertical_strips_u8(w, h, tw=tw, th=th, g=g, bg_val=bg_val)


def _cc_split_box(
    g: np.ndarray, content_u8: np.ndarray, box: list[int], page_area: int, rtl: bool = True
) -> list[list[int]]:
    return cc_split_box_u8(g, content_u8, box, page_area, rtl=rtl)


def apply_overlap_exclusion_masks(g: np.ndarray, regions: list[PanelRegion], bg_val: int) -> list[PanelRegion]:
    """Attach exact 2D connected-component exclusion masks to overlapping panels via C11."""
    return [PanelRegion(box=b, polygon=p, mask=m) for b, p, m in apply_overlap_exclusion_masks_c(g, regions, bg_val)]


def reattribute_gutter_footnotes(g: np.ndarray, regions: list[PanelRegion], bg_val: int) -> list[PanelRegion]:
    """Post-split panel-pair attribution for detached gutter footnotes via C11."""
    return [PanelRegion(box=b, polygon=p, mask=m) for b, p, m in reattribute_gutter_footnotes_c(g, regions, bg_val)]


def rescue_seam_overhanging_glyphs(
    g: np.ndarray, regions: list[PanelRegion], bg_val: int, *, rtl: bool | None = None
) -> list[PanelRegion]:
    """Transfer compact white-pocket glyphs protruding across a straight panel seam via C11."""
    return [
        PanelRegion(box=b, polygon=p, mask=m)
        for b, p, m in rescue_seam_overhanging_glyphs_c(g, regions, bg_val, rtl=rtl)
    ]


def detect_panels(
    gray: Image.Image | np.ndarray,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
) -> tuple[list[list[int]], int]:
    """Detect ordered manga/comic panels; returns `(boxes, canvas_bg_gray)` via single-source C11."""
    return detect_panels_u8(_as_gray_u8(gray), rtl=rtl, target_w=target_w, target_h=target_h)


def detect_panel_regions(
    gray: Image.Image | np.ndarray,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    *,
    diagonal_panels: bool = True,
    split_wide_panels: bool = False,
) -> tuple[list[PanelRegion], int]:
    """Detect ordered manga/comic panels with diagonal polygon masks, 2D CC masking & wide-panel sub-splits via C11."""
    raw, bg_val = detect_panel_regions_c(
        _as_gray_u8(gray),
        rtl=rtl,
        target_w=target_w,
        target_h=target_h,
        diagonal_panels=diagonal_panels,
        split_wide_panels=split_wide_panels,
    )
    return [PanelRegion(box=b, polygon=p, mask=m) for b, p, m in raw], bg_val


__all__ = [
    "PanelRegion",
    "apply_overlap_exclusion_masks",
    "detect_panel_regions",
    "detect_panels",
    "find_best_diagonal_cut",
    "infer_canvas_bg",
    "reattribute_gutter_footnotes",
    "rescue_seam_overhanging_glyphs",
    "_cc_split_box",
    "_cut_slices_speech_bubble",
    "_order_boxes",
    "_peel_dust_sliver_1d",
    "_suri_vertical_strips",
]
