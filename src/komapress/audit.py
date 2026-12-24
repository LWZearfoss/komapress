"""End-to-end layout, content-conservation, and rendered-screen QA auditor for komapress."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from komapress._audit_metrics import (
    measure_bubble_and_text_bisection,
    measure_detached_dropped_ink,
    measure_folio_audit,
    measure_overlap_and_conservation,
    measure_packing_geometry,
    measure_per_box_empty_margin,
    measure_per_box_undersplit,
    measure_reading_order_and_symmetry,
    measure_rendered_screen_quality,
    measure_spread_seam_integrity,
)
from komapress.config import EncoderConfig
from komapress.detectors import PanelDetector
from komapress.dither import render_canvas_to_page
from komapress.image_ops import (
    decode_gray_image,
    estimate_skew_angle,
    is_blank_page,
    normalize_levels,
    prune_page_numbers,
    split_spread_smart,
    trim_margins,
)
from komapress.overlay import stamp_progress_bar_on_page
from komapress.packer import (
    compose_screen,
    pack_upright_dp,
    rotate_insets_for_landscape,
    smart_split_landscape_halves,
)
from komapress.panels import PanelRegion, infer_canvas_bg
from komapress.sources import iter_source_images
from komapress.xtc import _detect_regions, _footer_reserve_px, _resolve_detector, decode_page_blob


@dataclass(frozen=True, slots=True)
class ScreenAuditMetrics:
    screen_index: int
    layout: str
    stroke_survival_frac: float
    stroke_seed_px: int
    rendered_fg_frac: float
    is_washed_out: bool
    is_crushed: bool
    is_near_empty: bool
    center_offset_x_frac: float
    center_offset_y_frac: float
    footer_collision_px: int
    footer_text_collision_px: int
    footer_legible: bool


@dataclass(frozen=True, slots=True)
class PageAuditReport:
    label: str
    half_index: int
    status: str  # "ok", "blank_pre", "blank_post"
    bg_val: int
    n_boxes: int
    n_screens: int
    boxes: tuple[tuple[int, int, int, int], ...]
    # Spread metrics
    is_wide_spread: bool
    spread_seam_bisected_text: int
    spread_seam_ink_frac: float
    spread_missed_gutter: bool
    # Content conservation & dropped/duplicate ink
    raw_dropped_px: int
    detached_cc_count: int
    detached_px: int
    detached_max_cc_px: int
    ink_coverage_frac: float
    duplicate_ink_px: int
    duplicate_ink_frac: float
    duplicate_max_cc_px: int
    # Cut & split quality
    bisected_text_ccs: int
    bisected_bubbles: int
    box_unsplit_h_gutters: int
    box_unsplit_v_gutters: int
    worst_box_unsplit_gutters: int
    # Ordering & packing
    order_inversions: int
    mirror_symmetric: bool
    min_effective_scale: float
    max_scale_disparity: float
    min_screen_fill: float
    max_box_empty_margin_frac: float
    offcenter_box_count: int
    trim_ink_lost_px: int
    # Folio audit
    folio_pruned_px: int
    folio_fp_risk: bool
    surviving_folio_suspect: bool
    # Post-render worst-across-screens aggregates
    min_stroke_survival: float
    any_washed_out: bool
    any_crushed: bool
    any_near_empty: bool
    max_center_offset_x: float
    max_footer_collision_px: int
    max_footer_text_collision_px: int
    all_footers_legible: bool
    screens: tuple[ScreenAuditMetrics, ...]
    # Triage summary
    issues: tuple[str, ...]
    defect_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _score_and_flag_page(
    *,
    detached_max_cc_px: int,
    detached_px: int,
    duplicate_ink_px: int,
    duplicate_ink_frac: float,
    bisected_text_ccs: int,
    bisected_bubbles: int,
    worst_box_unsplit_gutters: int,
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
) -> tuple[tuple[str, ...], float]:
    issues: list[str] = []
    score = 0.0

    if order_inversions > 0:
        issues.append(f"order_inversions:{order_inversions}")
        score += 50.0 * order_inversions
    if not mirror_symmetric:
        issues.append("mirror_asymmetry")
        score += 20.0
    if detached_max_cc_px >= 40 or detached_px >= 120:
        issues.append(f"detached_dropped_ink:{detached_px}px(max_cc={detached_max_cc_px})")
        score += min(40.0, detached_px / 15.0)
    if duplicate_ink_px >= 120 and duplicate_ink_frac >= 0.008:
        issues.append(f"duplicate_overlap_ink:{duplicate_ink_px}px({duplicate_ink_frac:.1%})")
        score += min(35.0, duplicate_ink_frac * 500.0)
    if bisected_bubbles > 0:
        issues.append(f"bisected_bubbles:{bisected_bubbles}")
        score += 35.0 * bisected_bubbles
    if bisected_text_ccs >= 1:
        issues.append(f"bisected_text_ccs:{bisected_text_ccs}")
        score += min(30.0, 6.0 * bisected_text_ccs)
    if trim_ink_lost_px >= 60:
        issues.append(f"trim_ink_lost:{trim_ink_lost_px}px")
        score += min(35.0, trim_ink_lost_px / 10.0)
    if max_box_empty_margin_frac >= 0.055:
        issues.append(f"box_empty_margin:{max_box_empty_margin_frac:.1%}")
        score += min(30.0, max_box_empty_margin_frac * 150.0)
    if max_center_offset_x >= 0.08:
        issues.append(f"rendered_offcenter_x:{max_center_offset_x:.1%}")
        score += min(25.0, max_center_offset_x * 120.0)
    if spread_seam_bisected_text >= 3:
        issues.append(f"spread_seam_text:{spread_seam_bisected_text}")
        score += min(30.0, 5.0 * spread_seam_bisected_text)
    if spread_missed_gutter:
        issues.append("spread_missed_gutter")
        score += 15.0
    if worst_box_unsplit_gutters >= 2 and min_effective_scale < 0.62:
        issues.append(f"cramped_undersplit:gutters={worst_box_unsplit_gutters},scale={min_effective_scale:.2f}")
        score += 12.0 + 4.0 * worst_box_unsplit_gutters
    if max_scale_disparity >= 1.85:
        issues.append(f"scale_disparity:{max_scale_disparity:.2f}x")
        score += min(15.0, (max_scale_disparity - 1.5) * 10.0)
    if folio_fp_risk:
        issues.append("folio_fp_risk")
        score += 30.0
    if surviving_folio_suspect:
        issues.append("surviving_folio")
        score += 8.0
    if min_stroke_survival < 0.80:
        issues.append(f"low_stroke_survival:{min_stroke_survival:.2f}")
        score += min(40.0, (0.85 - min_stroke_survival) * 120.0)
    if any_washed_out:
        issues.append("washed_out_screen")
        score += 35.0
    if any_crushed:
        issues.append("crushed_screen")
        score += 35.0
    if any_near_empty:
        issues.append("near_empty_screen")
        score += 15.0
    if not all_footers_legible:
        issues.append("illegible_footer")
        score += 20.0
    if max_footer_text_collision_px >= 18:
        issues.append(f"footer_text_collision:{max_footer_text_collision_px}px")
        score += min(20.0, max_footer_text_collision_px / 6.0)

    return tuple(issues), round(score, 2)


def _blank_report(
    label: str,
    half_idx: int,
    status: str,
    spread_m: dict[str, Any],
) -> PageAuditReport:
    return PageAuditReport(
        label=label,
        half_index=half_idx,
        status=status,
        bg_val=255,
        n_boxes=0,
        n_screens=0,
        boxes=(),
        is_wide_spread=bool(spread_m["is_wide_spread"]),
        spread_seam_bisected_text=int(spread_m["spread_seam_bisected_text"]),
        spread_seam_ink_frac=float(spread_m["spread_seam_ink_frac"]),
        spread_missed_gutter=bool(spread_m["spread_missed_gutter"]),
        raw_dropped_px=0,
        detached_cc_count=0,
        detached_px=0,
        detached_max_cc_px=0,
        ink_coverage_frac=1.0,
        duplicate_ink_px=0,
        duplicate_ink_frac=0.0,
        duplicate_max_cc_px=0,
        bisected_text_ccs=0,
        bisected_bubbles=0,
        box_unsplit_h_gutters=0,
        box_unsplit_v_gutters=0,
        worst_box_unsplit_gutters=0,
        order_inversions=0,
        mirror_symmetric=True,
        min_effective_scale=1.0,
        max_scale_disparity=1.0,
        min_screen_fill=1.0,
        max_box_empty_margin_frac=0.0,
        offcenter_box_count=0,
        trim_ink_lost_px=0,
        folio_pruned_px=0,
        folio_fp_risk=False,
        surviving_folio_suspect=False,
        min_stroke_survival=1.0,
        any_washed_out=False,
        any_crushed=False,
        any_near_empty=False,
        max_center_offset_x=0.0,
        max_footer_collision_px=0,
        max_footer_text_collision_px=0,
        all_footers_legible=True,
        screens=(),
        issues=(),
        defect_score=0.0,
    )


def _run_layout_for_base_page(
    bp: Image.Image,
    cfg: EncoderConfig,
    eff_det: PanelDetector | None,
) -> tuple[Image.Image, list[PanelRegion], list[list[int]], int, list[tuple[list[list[int]], list[float], str]], list[Image.Image]]:
    """Mirror `encode_image_to_canvases` layout + deskew logic while retaining intermediate regions & screens."""
    it, ir, ib, il = cfg.bezel_insets
    vis_w = max(1, cfg.width - il - ir)
    vis_h = max(1, cfg.height - it - ib)
    footer_res = _footer_reserve_px(cfg, vis_h)
    pack_h = max(1, vis_h - footer_res)
    if cfg.layout_mode == "smart_panels":
        regions, bg_val = _detect_regions(bp, cfg, eff_det)
        boxes = [list(r.box) for r in regions]
        screens = pack_upright_dp(
            bp, boxes, rtl=cfg.rtl, target_w=vis_w, target_h=pack_h,
            target_zoom=cfg.target_zoom, max_zoom=cfg.max_zoom,
            min_solo_ratio=cfg.min_solo_ratio, gap=cfg.panel_gap,
        )
        if cfg.auto_deskew and len(screens) == 1 and screens[0][2] == "whole":
            ang = estimate_skew_angle(bp)
            if ang != 0.0:
                rot_raw = bp.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg_val)
                rot_pad = max(cfg.margin_pad, int(round(0.025 * min(rot_raw.size)))) if bg_val == 0 else cfg.margin_pad
                rot = trim_margins(rot_raw, pad=rot_pad)
                r_regions, r_bg = _detect_regions(rot, cfg, eff_det)
                r_boxes = [list(r.box) for r in r_regions]
                if len(r_boxes) >= max(3, len(boxes) + 2):
                    r_screens = pack_upright_dp(
                        rot, r_boxes, rtl=cfg.rtl, target_w=vis_w, target_h=pack_h,
                        target_zoom=cfg.target_zoom, max_zoom=cfg.max_zoom,
                        min_solo_ratio=cfg.min_solo_ratio, gap=cfg.panel_gap,
                    )
                    if len(r_screens) >= 2:
                        bp, regions, boxes, bg_val, screens = rot, r_regions, r_boxes, r_bg, r_screens

        whole_fallback = (
            len(screens) == 1
            and screens[0][2] == "whole"
            and screens[0][0] == [[0, 0, bp.width, bp.height]]
        )
        if whole_fallback:
            regions = [PanelRegion(box=(0, 0, bp.width, bp.height))]
            boxes = [[0, 0, bp.width, bp.height]]

        canvases: list[Image.Image] = []
        pos = 0
        for grp, scs, layout in screens:
            if whole_fallback or pos + len(grp) > len(regions):
                grp_polys, grp_masks = None, None
            else:
                grp_polys = [regions[pos + m].polygon for m in range(len(grp))]
                grp_masks = [regions[pos + m].mask for m in range(len(grp))]
                pos += len(grp)
            canvases.append(
                compose_screen(
                    bp, grp, scs, layout, rtl=cfg.rtl, target_w=cfg.width, target_h=cfg.height,
                    gap=cfg.panel_gap, bg=bg_val, polygons=grp_polys, masks=grp_masks,
                    bottom_reserve=footer_res, insets=cfg.bezel_insets,
                )
            )
        return bp, regions, boxes, bg_val, screens, canvases

    if cfg.layout_mode == "landscape_halves":
        land_w, land_h = cfg.height, cfg.width
        l_rot = cfg.landscape_rotation if cfg.width != cfg.height else None
        l_insets = rotate_insets_for_landscape(cfg.bezel_insets, l_rot)
        l_it, l_ir, l_ib, l_il = l_insets
        land_vis_w = max(1, land_w - l_il - l_ir)
        land_vis_h = max(1, land_h - l_it - l_ib)
        land_res = _footer_reserve_px(cfg, land_vis_h)
        land_pack_h = max(1, land_vis_h - land_res)
        slices = smart_split_landscape_halves(bp, pad=cfg.margin_pad)
        bg_val = infer_canvas_bg(np.asarray(bp, dtype=np.uint8))
        canvases = []
        screens = []
        for sl in slices:
            sw, sh = sl.size
            s_bg = infer_canvas_bg(np.asarray(sl, dtype=np.uint8))
            sc = min(land_vis_w / float(max(1, sw)), land_pack_h / float(max(1, sh)))
            screens.append(([[0, 0, sw, sh]], [sc], "whole"))
            canvases.append(
                compose_screen(
                    sl, [[0, 0, sw, sh]], [sc], "whole",
                    rtl=cfg.rtl, target_w=land_w, target_h=land_h, gap=0, bg=s_bg,
                    bottom_reserve=land_res, insets=l_insets,
                )
            )
        regs = [PanelRegion(box=(0, 0, bp.width, bp.height))]
        return bp, regs, [[0, 0, bp.width, bp.height]], bg_val, screens, canvases

    gw, gh = bp.size
    bg_val = infer_canvas_bg(np.asarray(bp, dtype=np.uint8))
    sc = min(vis_w / float(max(1, gw)), pack_h / float(max(1, gh)))
    canvas = compose_screen(
        bp, [[0, 0, gw, gh]], [sc], "whole",
        rtl=cfg.rtl, target_w=cfg.width, target_h=cfg.height, gap=0, bg=bg_val,
        bottom_reserve=footer_res, insets=cfg.bezel_insets,
    )
    regs = [PanelRegion(box=(0, 0, gw, gh))]
    return bp, regs, [[0, 0, gw, gh]], bg_val, [([[0, 0, gw, gh]], [sc], "whole")], [canvas]


def audit_image_bytes(
    img_bytes: bytes,
    config: EncoderConfig | None = None,
    *,
    label: str = "page",
    detector: PanelDetector | None = None,
    simulate_footer: bool = True,
) -> list[PageAuditReport]:
    """Run full geometric, content-conservation, and rendered-screen audit on one raw image."""
    cfg = config or EncoderConfig()
    eff_det = _resolve_detector(cfg, detector)
    gray = decode_gray_image(img_bytes)
    gray_arr = np.asarray(gray, dtype=np.uint8)
    w, h = gray.size
    should_split = cfg.split_spreads and w > h * 1.15
    base_pages = split_spread_smart(gray, rtl=cfg.rtl) if should_split else [gray]
    was_split = len(base_pages) >= 2
    split_x = base_pages[0].width if (was_split and not cfg.rtl) else (w - base_pages[0].width if was_split else None)
    spread_m = measure_spread_seam_integrity(gray_arr, was_split=was_split, split_x=split_x)

    reports: list[PageAuditReport] = []
    for half_idx, bp_raw in enumerate(base_pages):
        if cfg.skip_blank_pages and is_blank_page(bp_raw):
            reports.append(_blank_report(label, half_idx, "blank_pre", spread_m))
            continue

        raw_arr = np.asarray(bp_raw, dtype=np.uint8)
        bp_pruned = prune_page_numbers(bp_raw) if cfg.prune_page_numbers else bp_raw
        pruned_arr = np.asarray(bp_pruned, dtype=np.uint8)
        bp_trimmed = trim_margins(bp_pruned, pad=cfg.margin_pad)
        trimmed_arr = np.asarray(bp_trimmed, dtype=np.uint8)
        pre_bg = infer_canvas_bg(pruned_arr)
        trim_ink_lost = (
            max(0, int((pruned_arr < 140).sum()) - int((trimmed_arr < 140).sum()))
            if pre_bg == 255
            else max(0, int((pruned_arr > 115).sum()) - int((trimmed_arr > 115).sum()))
        )
        bp_norm = normalize_levels(bp_trimmed)
        if cfg.skip_blank_pages and is_blank_page(bp_norm):
            reports.append(_blank_report(label, half_idx, "blank_post", spread_m))
            continue

        bp_final, regions, boxes, bg_val, screens, canvases = _run_layout_for_base_page(bp_norm, cfg, eff_det)
        arr = np.asarray(bp_final, dtype=np.uint8)
        folio_m = measure_folio_audit(raw_arr, pruned_arr, arr)
        drop_m = measure_detached_dropped_ink(arr, boxes, bg_val)
        ov_m = measure_overlap_and_conservation(arr, regions, bg_val)
        bisect_m = measure_bubble_and_text_bisection(arr, regions)
        under_m = measure_per_box_undersplit(arr, boxes, bg_val)
        margin_m = measure_per_box_empty_margin(arr, boxes, bg_val)
        ord_m = measure_reading_order_and_symmetry(boxes, bp_final.width, bp_final.height, rtl=cfg.rtl)
        pack_m = measure_packing_geometry(screens, cfg.width, cfg.height)

        screen_reports: list[ScreenAuditMetrics] = []
        is_land = cfg.layout_mode == "landscape_halves" and cfg.width != cfg.height
        rot_arg = cfg.landscape_rotation if is_land else None
        vis_insets = rotate_insets_for_landscape(cfg.bezel_insets, rot_arg)
        stamp_active = simulate_footer and (cfg.progress_bar or cfg.page_numbers)
        vis_h_eval = max(1, (cfg.width if is_land else cfg.height) - vis_insets[0] - vis_insets[2])
        footer_h = _footer_reserve_px(cfg, vis_h_eval)
        eval_footer_h = max(12, footer_h)

        for sidx, (canvas, (_grp, _scs, layout)) in enumerate(zip(canvases, screens, strict=True)):
            blob = render_canvas_to_page(canvas, cfg)
            rendered = decode_page_blob(blob)
            stamped_arr: np.ndarray | None = None
            if stamp_active:
                stamped_blob = stamp_progress_bar_on_page(
                    blob,
                    page_index=max(1, sidx + 1),
                    total_pages=max(10, len(canvases) + 2),
                    chapter_starts=[0],
                    bar_height=cfg.progress_bar_height,
                    landscape_rotation=rot_arg,
                    show_progress_bar=cfg.progress_bar,
                    show_page_numbers=cfg.page_numbers,
                    insets=cfg.bezel_insets,
                    corner_pad=cfg.footer_corner_pad,
                )
                stamped_arr = decode_page_blob(stamped_blob)
            if rot_arg == "cw":
                rendered = np.rot90(rendered, k=1)
                if stamped_arr is not None:
                    stamped_arr = np.rot90(stamped_arr, k=1)
            elif rot_arg == "ccw":
                rendered = np.rot90(rendered, k=3)
                if stamped_arr is not None:
                    stamped_arr = np.rot90(stamped_arr, k=3)
            canvas_arr = np.asarray(canvas.convert("L"), dtype=np.uint8)
            sm = measure_rendered_screen_quality(
                canvas_arr, rendered, stamped_arr, bg_val, footer_rows=eval_footer_h, insets=vis_insets
            )
            screen_reports.append(
                ScreenAuditMetrics(
                    screen_index=sidx,
                    layout=layout,
                    stroke_survival_frac=float(sm["stroke_survival_frac"]),
                    stroke_seed_px=int(sm["stroke_seed_px"]),
                    rendered_fg_frac=float(sm["rendered_fg_frac"]),
                    is_washed_out=bool(sm["is_washed_out"]),
                    is_crushed=bool(sm["is_crushed"]),
                    is_near_empty=bool(sm["is_near_empty"]),
                    center_offset_x_frac=float(sm["center_offset_x_frac"]),
                    center_offset_y_frac=float(sm["center_offset_y_frac"]),
                    footer_collision_px=int(sm["footer_collision_px"]),
                    footer_text_collision_px=int(sm["footer_text_collision_px"]),
                    footer_legible=bool(sm["footer_legible"]),
                )
            )

        min_stroke = min((s.stroke_survival_frac for s in screen_reports), default=1.0)
        any_washed = any(s.is_washed_out for s in screen_reports)
        any_crushed = any(s.is_crushed for s in screen_reports)
        any_empty = any(s.is_near_empty for s in screen_reports)
        max_off_x = max((s.center_offset_x_frac for s in screen_reports), default=0.0)
        max_fcoll = max((s.footer_collision_px for s in screen_reports), default=0)
        max_ftcoll = max((s.footer_text_collision_px for s in screen_reports), default=0)
        all_fleg = all(s.footer_legible for s in screen_reports)

        issues, score = _score_and_flag_page(
            detached_max_cc_px=int(drop_m["detached_max_cc_px"]),
            detached_px=int(drop_m["detached_px"]),
            duplicate_ink_px=int(ov_m["duplicate_ink_px"]),
            duplicate_ink_frac=float(ov_m["duplicate_ink_frac"]),
            bisected_text_ccs=int(bisect_m["bisected_text_ccs"]),
            bisected_bubbles=int(bisect_m["bisected_bubbles"]),
            worst_box_unsplit_gutters=int(under_m["worst_box_unsplit_gutters"]),
            spread_seam_bisected_text=int(spread_m["spread_seam_bisected_text"]),
            spread_missed_gutter=bool(spread_m["spread_missed_gutter"]),
            order_inversions=int(ord_m["order_inversions"]),
            mirror_symmetric=bool(ord_m["mirror_symmetric"]),
            min_effective_scale=float(pack_m["min_effective_scale"]),
            max_scale_disparity=float(pack_m["max_scale_disparity"]),
            max_box_empty_margin_frac=float(margin_m["max_box_empty_margin_frac"]),
            trim_ink_lost_px=trim_ink_lost,
            folio_fp_risk=bool(folio_m["folio_fp_risk"]),
            surviving_folio_suspect=bool(folio_m["surviving_folio_suspect"]),
            min_stroke_survival=min_stroke,
            any_washed_out=any_washed,
            any_crushed=any_crushed,
            any_near_empty=any_empty,
            max_center_offset_x=max_off_x,
            max_footer_text_collision_px=max_ftcoll,
            all_footers_legible=all_fleg,
        )

        reports.append(
            PageAuditReport(
                label=label,
                half_index=half_idx,
                status="ok",
                bg_val=bg_val,
                n_boxes=len(boxes),
                n_screens=len(screen_reports),
                boxes=tuple((int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in boxes),
                is_wide_spread=bool(spread_m["is_wide_spread"]),
                spread_seam_bisected_text=int(spread_m["spread_seam_bisected_text"]),
                spread_seam_ink_frac=float(spread_m["spread_seam_ink_frac"]),
                spread_missed_gutter=bool(spread_m["spread_missed_gutter"]),
                raw_dropped_px=int(drop_m["raw_dropped_px"]),
                detached_cc_count=int(drop_m["detached_cc_count"]),
                detached_px=int(drop_m["detached_px"]),
                detached_max_cc_px=int(drop_m["detached_max_cc_px"]),
                ink_coverage_frac=float(ov_m["ink_coverage_frac"]),
                duplicate_ink_px=int(ov_m["duplicate_ink_px"]),
                duplicate_ink_frac=float(ov_m["duplicate_ink_frac"]),
                duplicate_max_cc_px=int(ov_m["duplicate_max_cc_px"]),
                bisected_text_ccs=int(bisect_m["bisected_text_ccs"]),
                bisected_bubbles=int(bisect_m["bisected_bubbles"]),
                box_unsplit_h_gutters=int(under_m["box_unsplit_h_gutters"]),
                box_unsplit_v_gutters=int(under_m["box_unsplit_v_gutters"]),
                worst_box_unsplit_gutters=int(under_m["worst_box_unsplit_gutters"]),
                order_inversions=int(ord_m["order_inversions"]),
                mirror_symmetric=bool(ord_m["mirror_symmetric"]),
                min_effective_scale=float(pack_m["min_effective_scale"]),
                max_scale_disparity=float(pack_m["max_scale_disparity"]),
                min_screen_fill=float(pack_m["min_screen_fill"]),
                max_box_empty_margin_frac=float(margin_m["max_box_empty_margin_frac"]),
                offcenter_box_count=int(margin_m["offcenter_box_count"]),
                trim_ink_lost_px=trim_ink_lost,
                folio_pruned_px=int(folio_m["folio_pruned_px"]),
                folio_fp_risk=bool(folio_m["folio_fp_risk"]),
                surviving_folio_suspect=bool(folio_m["surviving_folio_suspect"]),
                min_stroke_survival=min_stroke,
                any_washed_out=any_washed,
                any_crushed=any_crushed,
                any_near_empty=any_empty,
                max_center_offset_x=max_off_x,
                max_footer_collision_px=max_fcoll,
                max_footer_text_collision_px=max_ftcoll,
                all_footers_legible=all_fleg,
                screens=tuple(screen_reports),
                issues=issues,
                defect_score=score,
            )
        )

    return reports


def audit_chapter_source(
    source_path: str | Path,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
    simulate_footer: bool = True,
) -> list[PageAuditReport]:
    """Run full multi-metric layout & rendered-screen QA audit across every image in a chapter source."""
    src = Path(source_path)
    cfg = config or EncoderConfig()
    eff_det = _resolve_detector(cfg, detector)
    out: list[PageAuditReport] = []
    for label, raw_bytes in iter_source_images(src, pdf_target_height=cfg.pdf_target_height):
        out.extend(
            audit_image_bytes(
                raw_bytes,
                cfg,
                label=label,
                detector=eff_det,
                simulate_footer=simulate_footer,
            )
        )
    return out


__all__ = [
    "PageAuditReport",
    "ScreenAuditMetrics",
    "audit_chapter_source",
    "audit_image_bytes",
]
