"""Single-source-of-truth page preprocessing, panel layout, deskew, and canvas composition pipeline.

Shared by `xtc.py`, `audit.py`, and benchmark scripts so production encoding and QA auditing
never drift out of lockstep across spread modes, status-bar reserves, flat-fielding, or deskew.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from komapress._capi import (
    estimate_panel_min_scales,
    flat_field_spine_u8,
    footer_reserve_px_c,
    measure_trim_ink_lost_u8,
    rotate_small_angle_u8,
    split_spread_boxes_u8,
    trim_margins_box_u8,
)
from komapress.config import EncoderConfig, LandscapeRotation
from komapress.detectors import PanelDetector, get_detector
from komapress.image_ops import (
    decode_gray_image,
    estimate_skew_angle,
    is_blank_page,
    normalize_levels,
    prune_page_numbers,
    split_spread_smart,
    trim_margins,
)
from komapress.packer import (
    compose_screen_u8,
    pack_upright_dp,
    rotate_insets_for_landscape,
    smart_split_landscape_halves,
)
from komapress.panels import PanelRegion, detect_panel_regions, infer_canvas_bg


class EncodedPage(bytes):
    """`bytes` subclass carrying optional in-memory orientation metadata for `build_xtc_volume`.

    Transparently satisfies `isinstance(p, bytes)`, `len(p)`, `struct.unpack`, and file I/O
    while letting `build_xtc_volume` orient footers and cover thumbnails accurately per page
    (including mixed upright + `spread_mode="auto_rotate"` spreads and `keep_cover_upright`).
    """

    landscape_rotation: LandscapeRotation | None = None

    def __new__(cls, data: bytes, landscape_rotation: LandscapeRotation | None = None) -> EncodedPage:
        obj = super().__new__(cls, data)
        obj.landscape_rotation = landscape_rotation
        return obj


@dataclass(frozen=True, slots=True)
class PagePreprocessResult:
    bp_norm: np.ndarray
    pruned_arr: np.ndarray
    pre_trim_arr: np.ndarray
    trim_ink_lost_px: int
    blank_post: bool


@dataclass(frozen=True, slots=True)
class PageLayoutResult:
    bp_final: np.ndarray
    regions: list[PanelRegion]
    boxes: list[list[int]]
    bg_val: int
    screens: list[tuple[list[list[int]], list[float], str]]
    canvases: list[np.ndarray]
    landscape_rotation: LandscapeRotation | None
    screen_bgs: tuple[int, ...] = ()


def effective_insets(cfg: EncoderConfig) -> tuple[int, int, int, int]:
    """Combine hardware bezel insets with CrossPoint native status-bar top/bottom reserves."""
    it, ir, ib, il = cfg.bezel_insets
    return (it + cfg.status_bar_reserve_top, ir, ib + cfg.status_bar_reserve_bottom, il)


def footer_reserve_px(cfg: EncoderConfig, screen_h: int) -> int:
    """Reserve clean bottom clearance when progress bar or page numbers are stamped (H-GEO-10B)."""
    return footer_reserve_px_c(cfg.progress_bar, cfg.progress_bar_height, cfg.page_numbers, screen_h)


def resolve_detector(cfg: EncoderConfig, detector: PanelDetector | None) -> PanelDetector | None:
    if detector is not None:
        return detector
    key = cfg.detector.strip().lower()
    if key == "classical":
        return None
    return get_detector(key)


def detect_regions(
    bp: Image.Image | np.ndarray,
    cfg: EncoderConfig,
    detector: PanelDetector | None,
    *,
    target_w: int | None = None,
    target_h: int | None = None,
) -> tuple[list[PanelRegion], int]:
    tw = cfg.width if target_w is None else target_w
    th = cfg.height if target_h is None else target_h
    if detector is not None:
        pil_bp = bp if isinstance(bp, Image.Image) else Image.fromarray(bp, mode="L")
        return detector.detect(pil_bp, rtl=cfg.rtl, target_w=tw, target_h=th)
    return detect_panel_regions(
        bp,
        rtl=cfg.rtl,
        target_w=tw,
        target_h=th,
        diagonal_panels=cfg.diagonal_panels,
        split_wide_panels=cfg.split_wide_panels,
    )


def decode_and_split_spreads(
    img_bytes: bytes,
    cfg: EncoderConfig,
) -> tuple[np.ndarray, list[np.ndarray], bool, bool, int | None]:
    """Decode raw bytes to grayscale uint8 and apply `split_spreads` / `spread_mode` splitting."""
    gray_arr = np.asarray(
        decode_gray_image(img_bytes, contrast_preserving_color=cfg.contrast_preserving_color),
        dtype=np.uint8,
    )
    h, w = gray_arr.shape
    is_wide_input = w > h * 1.15
    if cfg.spread_mode == "upright" or not (cfg.split_spreads and is_wide_input):
        base_pages = [gray_arr]
    elif cfg.spread_mode == "auto_rotate":
        boxes = split_spread_boxes_u8(gray_arr, rtl=cfg.rtl, auto_rotate=True)
        base_pages = (
            [gray_arr]
            if len(boxes) == 1
            else [np.ascontiguousarray(gray_arr[y0:y1, x0:x1]) for x0, y0, x1, y1 in boxes]
        )
    else:
        base_pages = split_spread_smart(gray_arr, rtl=cfg.rtl)

    was_split = len(base_pages) >= 2
    split_x = (
        int(base_pages[0].shape[1])
        if (was_split and not cfg.rtl)
        else (w - int(base_pages[0].shape[1]) if was_split else None)
    )
    return gray_arr, base_pages, is_wide_input, was_split, split_x


def preprocess_base_page(bp_raw: np.ndarray, cfg: EncoderConfig) -> PagePreprocessResult:
    """Run folio pruning -> spine flat-field -> margin trim -> level normalization in lockstep."""
    pruned = prune_page_numbers(bp_raw) if cfg.prune_page_numbers else bp_raw
    pre_trim = pruned
    if cfg.flat_field_illumination:
        pre_trim, _ = flat_field_spine_u8(pruned)
    tbox = trim_margins_box_u8(pre_trim, power=1.5, pad=cfg.margin_pad)
    if tbox is not None:
        tx0, ty0, tx1, ty1 = tbox
        trimmed = np.ascontiguousarray(pre_trim[ty0:ty1, tx0:tx1])
    else:
        tx0, ty0, tx1, ty1 = 0, 0, int(pre_trim.shape[1]), int(pre_trim.shape[0])
        trimmed = pre_trim
    post_bg = infer_canvas_bg(trimmed)
    trim_ink_lost = 0 if tbox is None else measure_trim_ink_lost_u8(pre_trim, tx0, ty0, tx1, ty1, post_bg)
    norm = normalize_levels(trimmed)
    blank_post = bool(cfg.skip_blank_pages and (trimmed is not bp_raw) and is_blank_page(norm))
    return PagePreprocessResult(
        bp_norm=norm,
        pruned_arr=pruned,
        pre_trim_arr=pre_trim,
        trim_ink_lost_px=trim_ink_lost,
        blank_post=blank_post,
    )


def _compute_min_scales(
    bp: np.ndarray, boxes: list[list[int]], cfg: EncoderConfig, vis_w: int, pack_h: int
) -> list[float] | None:
    if not (cfg.typography_aware_pack and len(boxes) >= 2):
        return None
    bw = max(1, int(bp.shape[1]))
    bh = max(1, int(bp.shape[0]))
    base_sc = min(vis_w / float(bw), pack_h / float(bh))
    max_z = max(base_sc * cfg.max_zoom, vis_w / float(bw))
    return estimate_panel_min_scales(bp, boxes, base_scale=base_sc, max_z=max_z)


def layout_base_page(
    bp: np.ndarray,
    cfg: EncoderConfig,
    eff_det: PanelDetector | None,
    *,
    is_cover: bool = False,
    is_wide_unsplit: bool = False,
) -> PageLayoutResult:
    """Run auto-rotate spread / smart_panels (+deskew) / landscape_halves / whole layout & compose canvases."""
    eff_ins = effective_insets(cfg)
    vis_w = max(1, cfg.width - eff_ins[3] - eff_ins[1])
    vis_h = max(1, cfg.height - eff_ins[0] - eff_ins[2])
    footer_res = footer_reserve_px(cfg, vis_h)
    pack_h = max(1, vis_h - footer_res)

    # Continuous unsplit double-page spread auto-rotation (+50% linear scale on portrait e-ink)
    if (
        cfg.spread_mode == "auto_rotate"
        and is_wide_unsplit
        and not (cfg.keep_cover_upright and is_cover)
        and cfg.width < cfg.height
        and bp.shape[1] > bp.shape[0] * 1.15
    ):
        land_w, land_h = cfg.height, cfg.width
        l_insets = rotate_insets_for_landscape(eff_ins, cfg.landscape_rotation)
        l_vw = max(1, land_w - l_insets[3] - l_insets[1])
        l_vh = max(1, land_h - l_insets[0] - l_insets[2])
        l_res = footer_reserve_px(cfg, l_vh)
        bg_val = infer_canvas_bg(bp)
        gh, gw = bp.shape
        sc = min(l_vw / float(max(1, gw)), max(1, l_vh - l_res) / float(max(1, gh)))
        canvas = compose_screen_u8(
            bp, [[0, 0, gw, gh]], [sc], "whole",
            rtl=cfg.rtl, target_w=land_w, target_h=land_h, gap=0, bg=bg_val,
            bottom_reserve=l_res, insets=l_insets, descreen_halftones=cfg.descreen_halftones,
        )
        return PageLayoutResult(
            bp_final=bp,
            regions=[PanelRegion(box=(0, 0, gw, gh))],
            boxes=[[0, 0, gw, gh]],
            bg_val=bg_val,
            screens=[([[0, 0, gw, gh]], [sc], "whole")],
            canvases=[canvas],
            landscape_rotation=cfg.landscape_rotation,
        )

    if cfg.layout_mode == "smart_panels":
        regions, bg_val = detect_regions(bp, cfg, eff_det, target_w=vis_w, target_h=pack_h)
        boxes = [list(r.box) for r in regions]
        min_sc = _compute_min_scales(bp, boxes, cfg, vis_w, pack_h)
        screens = pack_upright_dp(
            bp, boxes, rtl=cfg.rtl, target_w=vis_w, target_h=pack_h,
            target_zoom=cfg.target_zoom, max_zoom=cfg.max_zoom,
            min_solo_ratio=cfg.min_solo_ratio, gap=cfg.panel_gap, min_scales=min_sc,
        )
        if cfg.auto_deskew and len(screens) == 1 and screens[0][2] == "whole":
            ang = estimate_skew_angle(bp)
            if ang != 0.0:
                # H-OPT-11: Fill rotation wedges with true border paper median (prevents white wedges on yellowed scans)
                h_b, w_b = bp.shape
                ring = (
                    np.concatenate([bp[:4, :].ravel(), bp[-4:, :].ravel(), bp[:, :4].ravel(), bp[:, -4:].ravel()])
                    if h_b > 8 and w_b > 8
                    else np.concatenate([bp[0, :], bp[-1, :], bp[:, 0], bp[:, -1]])
                )
                b_fill = int(round(float(np.median(ring))))
                rot_raw = rotate_small_angle_u8(bp, ang, fill_bg=b_fill)
                rot_pad = (
                    max(cfg.margin_pad, int(round(0.025 * min(rot_raw.shape))))
                    if bg_val == 0
                    else cfg.margin_pad
                )
                rot = trim_margins(rot_raw, pad=rot_pad)
                r_regions, r_bg = detect_regions(rot, cfg, eff_det, target_w=vis_w, target_h=pack_h)
                r_boxes = [list(r.box) for r in r_regions]
                if len(r_boxes) >= max(3, len(boxes) + 2):
                    r_min_sc = _compute_min_scales(rot, r_boxes, cfg, vis_w, pack_h)
                    r_screens = pack_upright_dp(
                        rot, r_boxes, rtl=cfg.rtl, target_w=vis_w, target_h=pack_h,
                        target_zoom=cfg.target_zoom, max_zoom=cfg.max_zoom,
                        min_solo_ratio=cfg.min_solo_ratio, gap=cfg.panel_gap, min_scales=r_min_sc,
                    )
                    if len(r_screens) >= 2:
                        bp, regions, boxes, bg_val, screens = rot, r_regions, r_boxes, r_bg, r_screens

        bh_bp, bw_bp = bp.shape
        whole_fallback = (
            len(screens) == 1
            and screens[0][2] == "whole"
            and screens[0][0] == [[0, 0, bw_bp, bh_bp]]
        )
        if whole_fallback:
            regions = [PanelRegion(box=(0, 0, bw_bp, bh_bp))]
            boxes = [[0, 0, bw_bp, bh_bp]]

        canvases: list[np.ndarray] = []
        pos = 0
        for grp, scs, layout in screens:
            if whole_fallback or pos + len(grp) > len(regions):
                grp_polys, grp_masks = None, None
            else:
                grp_polys = [regions[pos + m].polygon for m in range(len(grp))]
                grp_masks = [regions[pos + m].mask for m in range(len(grp))]
                pos += len(grp)
            canvases.append(
                compose_screen_u8(
                    bp, grp, scs, layout,
                    rtl=cfg.rtl, target_w=cfg.width, target_h=cfg.height,
                    gap=cfg.panel_gap, bg=bg_val, polygons=grp_polys, masks=grp_masks,
                    bottom_reserve=footer_res, insets=eff_ins, descreen_halftones=cfg.descreen_halftones,
                )
            )
        return PageLayoutResult(bp, regions, boxes, bg_val, screens, canvases, None)

    if cfg.layout_mode == "landscape_halves" and not (cfg.keep_cover_upright and is_cover):
        is_portrait_screen = cfg.width < cfg.height
        land_w, land_h = (cfg.height, cfg.width) if is_portrait_screen else (cfg.width, cfg.height)
        l_rot = cfg.landscape_rotation if is_portrait_screen else None
        l_insets = rotate_insets_for_landscape(eff_ins, l_rot)
        land_vis_w = max(1, land_w - l_insets[3] - l_insets[1])
        land_vis_h = max(1, land_h - l_insets[0] - l_insets[2])
        land_res = footer_reserve_px(cfg, land_vis_h)
        land_pack_h = max(1, land_vis_h - land_res)
        slices = smart_split_landscape_halves(bp, pad=cfg.margin_pad)
        bg_val = infer_canvas_bg(bp)
        canvases = []
        screens = []
        screen_bgs: list[int] = []
        for sl in slices:
            sh, sw = sl.shape
            s_bg = infer_canvas_bg(sl)
            screen_bgs.append(s_bg)
            sc = min(land_vis_w / float(max(1, sw)), land_pack_h / float(max(1, sh)))
            screens.append(([[0, 0, sw, sh]], [sc], "whole"))
            canvases.append(
                compose_screen_u8(
                    sl, [[0, 0, sw, sh]], [sc], "whole",
                    rtl=cfg.rtl, target_w=land_w, target_h=land_h, gap=0, bg=s_bg,
                    bottom_reserve=land_res, insets=l_insets, descreen_halftones=cfg.descreen_halftones,
                )
            )
        gh, gw = bp.shape
        return PageLayoutResult(
            bp,
            [PanelRegion(box=(0, 0, gw, gh))],
            [[0, 0, gw, gh]],
            bg_val,
            screens,
            canvases,
            l_rot,
            tuple(screen_bgs),
        )

    gh, gw = bp.shape
    bg_val = infer_canvas_bg(bp)
    sc = min(vis_w / float(max(1, gw)), pack_h / float(max(1, gh)))
    canvas = compose_screen_u8(
        bp, [[0, 0, gw, gh]], [sc], "whole",
        rtl=cfg.rtl, target_w=cfg.width, target_h=cfg.height, gap=0, bg=bg_val,
        bottom_reserve=footer_res, insets=eff_ins, descreen_halftones=cfg.descreen_halftones,
    )
    return PageLayoutResult(
        bp,
        [PanelRegion(box=(0, 0, gw, gh))],
        [[0, 0, gw, gh]],
        bg_val,
        [([[0, 0, gw, gh]], [sc], "whole")],
        [canvas],
        None,
    )
