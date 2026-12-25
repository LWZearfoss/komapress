"""End-to-end layout, content-conservation, and rendered-screen QA auditor for komapress."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from komapress._capi import (
    audit_box_empty_margin_c as measure_per_box_empty_margin,
)
from komapress._capi import (
    audit_bubble_text_bisection_c as measure_bubble_and_text_bisection,
)
from komapress._capi import (
    audit_detached_dropped_ink_c as measure_detached_dropped_ink,
)
from komapress._capi import (
    audit_folio_c as measure_folio_audit,
)
from komapress._capi import (
    audit_overlap_conservation_c as measure_overlap_and_conservation,
)
from komapress._capi import (
    audit_packing_geometry_c as measure_packing_geometry,
)
from komapress._capi import (
    audit_per_box_undersplit_c as measure_per_box_undersplit,
)
from komapress._capi import (
    audit_reading_order_c as measure_reading_order_and_symmetry,
)
from komapress._capi import (
    audit_rendered_screen_c as measure_rendered_screen_quality,
)
from komapress._capi import (
    audit_score_page_c,
)
from komapress._capi import (
    audit_spread_seam_c as measure_spread_seam_integrity,
)
from komapress._pipeline import (
    decode_and_split_spreads,
    effective_insets,
    footer_reserve_px,
    layout_base_page,
    preprocess_base_page,
    resolve_detector,
)
from komapress.config import EncoderConfig
from komapress.detectors import PanelDetector
from komapress.dither import render_canvas_to_page
from komapress.image_ops import is_blank_page
from komapress.overlay import stamp_progress_bar_on_page
from komapress.packer import rotate_insets_for_landscape
from komapress.sources import iter_source_images
from komapress.xtc import decode_page_blob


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
    cramped_splittable: bool = True,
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
    flags, score = audit_score_page_c(
        detached_max_cc_px=detached_max_cc_px,
        detached_px=detached_px,
        duplicate_ink_px=duplicate_ink_px,
        duplicate_ink_frac=duplicate_ink_frac,
        bisected_text_ccs=bisected_text_ccs,
        bisected_bubbles=bisected_bubbles,
        worst_box_unsplit_gutters=worst_box_unsplit_gutters,
        cramped_splittable=cramped_splittable,
        spread_seam_bisected_text=spread_seam_bisected_text,
        spread_missed_gutter=spread_missed_gutter,
        order_inversions=order_inversions,
        mirror_symmetric=mirror_symmetric,
        min_effective_scale=min_effective_scale,
        max_scale_disparity=max_scale_disparity,
        max_box_empty_margin_frac=max_box_empty_margin_frac,
        trim_ink_lost_px=trim_ink_lost_px,
        folio_fp_risk=folio_fp_risk,
        surviving_folio_suspect=surviving_folio_suspect,
        min_stroke_survival=min_stroke_survival,
        any_washed_out=any_washed_out,
        any_crushed=any_crushed,
        any_near_empty=any_near_empty,
        max_center_offset_x=max_center_offset_x,
        max_footer_text_collision_px=max_footer_text_collision_px,
        all_footers_legible=all_footers_legible,
    )
    issues: list[str] = []
    if flags & (1 << 0):
        issues.append(f"order_inversions:{order_inversions}")
    if flags & (1 << 1):
        issues.append("mirror_asymmetry")
    if flags & (1 << 2):
        issues.append(f"detached_dropped_ink:{detached_px}px(max_cc={detached_max_cc_px})")
    if flags & (1 << 3):
        issues.append(f"duplicate_overlap_ink:{duplicate_ink_px}px({duplicate_ink_frac:.1%})")
    if flags & (1 << 4):
        issues.append(f"bisected_bubbles:{bisected_bubbles}")
    if flags & (1 << 5):
        issues.append(f"bisected_text_ccs:{bisected_text_ccs}")
    if flags & (1 << 6):
        issues.append(f"trim_ink_lost:{trim_ink_lost_px}px")
    if flags & (1 << 7):
        issues.append(f"box_empty_margin:{max_box_empty_margin_frac:.1%}")
    if flags & (1 << 8):
        issues.append(f"rendered_offcenter_x:{max_center_offset_x:.1%}")
    if flags & (1 << 9):
        issues.append(f"spread_seam_text:{spread_seam_bisected_text}")
    if flags & (1 << 10):
        issues.append("spread_missed_gutter")
    if flags & (1 << 11):
        issues.append(f"cramped_undersplit:gutters={worst_box_unsplit_gutters},scale={min_effective_scale:.2f}")
    if flags & (1 << 12):
        issues.append(f"scale_disparity:{max_scale_disparity:.2f}x")
    if flags & (1 << 13):
        issues.append("folio_fp_risk")
    if flags & (1 << 14):
        issues.append("surviving_folio")
    if flags & (1 << 15):
        issues.append(f"low_stroke_survival:{min_stroke_survival:.2f}")
    if flags & (1 << 16):
        issues.append("washed_out_screen")
    if flags & (1 << 17):
        issues.append("crushed_screen")
    if flags & (1 << 18):
        issues.append("near_empty_screen")
    if flags & (1 << 19):
        issues.append("illegible_footer")
    if flags & (1 << 20):
        issues.append(f"footer_text_collision:{max_footer_text_collision_px}px")

    return tuple(issues), score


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


def audit_image_bytes(
    img_bytes: bytes,
    config: EncoderConfig | None = None,
    *,
    label: str = "page",
    detector: PanelDetector | None = None,
    simulate_footer: bool = True,
    is_cover: bool = False,
) -> list[PageAuditReport]:
    """Run full geometric, content-conservation, and rendered-screen audit on one raw image."""
    cfg = config or EncoderConfig()
    eff_det = resolve_detector(cfg, detector)
    gray_arr, base_pages, is_wide_input, was_split, split_x = decode_and_split_spreads(img_bytes, cfg)
    spread_m = measure_spread_seam_integrity(gray_arr, was_split=was_split, split_x=split_x)
    is_wide_unsplit = is_wide_input and len(base_pages) == 1
    eff_ins = effective_insets(cfg)

    reports: list[PageAuditReport] = []
    for half_idx, raw_arr in enumerate(base_pages):
        if cfg.skip_blank_pages and is_blank_page(raw_arr):
            reports.append(_blank_report(label, half_idx, "blank_pre", spread_m))
            continue

        prep = preprocess_base_page(raw_arr, cfg)
        if prep.blank_post:
            reports.append(_blank_report(label, half_idx, "blank_post", spread_m))
            continue

        lay_res = layout_base_page(
            prep.bp_norm,
            cfg,
            eff_det,
            is_cover=(is_cover and half_idx == 0),
            is_wide_unsplit=is_wide_unsplit,
        )
        arr = lay_res.bp_final
        regions, boxes, bg_val = lay_res.regions, lay_res.boxes, lay_res.bg_val
        screens, canvases = lay_res.screens, lay_res.canvases
        bh_f, bw_f = int(arr.shape[0]), int(arr.shape[1])

        folio_m = measure_folio_audit(raw_arr, prep.pruned_arr, arr)
        drop_m = measure_detached_dropped_ink(arr, boxes, bg_val)
        ov_m = measure_overlap_and_conservation(arr, regions, bg_val)
        bisect_m = measure_bubble_and_text_bisection(arr, regions)
        under_m = measure_per_box_undersplit(arr, boxes, bg_val)
        margin_m = measure_per_box_empty_margin(arr, boxes, bg_val)
        ord_m = measure_reading_order_and_symmetry(boxes, bw_f, bh_f, rtl=cfg.rtl)
        pack_m = measure_packing_geometry(screens, cfg.width, cfg.height)

        screen_reports: list[ScreenAuditMetrics] = []
        rot_arg = lay_res.landscape_rotation
        is_land = rot_arg is not None and cfg.width != cfg.height
        vis_insets = rotate_insets_for_landscape(eff_ins, rot_arg)
        stamp_active = simulate_footer and (cfg.progress_bar or cfg.page_numbers)
        vis_h_eval = max(1, (cfg.width if is_land else cfg.height) - vis_insets[0] - vis_insets[2])
        footer_h = footer_reserve_px(cfg, vis_h_eval)
        eval_footer_h = max(12, footer_h)

        for sidx, (canvas_arr, (_grp, _scs, layout)) in enumerate(zip(canvases, screens, strict=True)):
            blob = render_canvas_to_page(canvas_arr, cfg)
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
                    insets=eff_ins,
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
            scr_bg = lay_res.screen_bgs[sidx] if sidx < len(lay_res.screen_bgs) else bg_val
            sm = measure_rendered_screen_quality(
                canvas_arr, rendered, stamped_arr, scr_bg, footer_rows=eval_footer_h, insets=vis_insets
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
        # Intentionally untrimmed single-box minimalist pages (title cards / corner spot illustrations)
        # preserve original page asymmetry by design; only penalize off-center rendering when caused by
        # panel cropping/margins or multi-panel framing.
        is_minimalist_full = (
            len(boxes) == 1
            and int(boxes[0][0]) == 0
            and int(boxes[0][1]) == 0
            and int(boxes[0][2]) == bw_f
            and int(boxes[0][3]) == bh_f
            and float(margin_m["max_box_empty_margin_frac"]) < 0.055
            and float(((arr < 200) if bg_val == 255 else (arr > 55)).mean()) < 0.12
        )
        eval_off_x = 0.0 if is_minimalist_full else max_off_x
        max_fcoll = max((s.footer_collision_px for s in screen_reports), default=0)
        max_ftcoll = max((s.footer_text_collision_px for s in screen_reports), default=0)
        all_fleg = all(s.footer_legible for s in screen_reports)
        trim_ink_lost = prep.trim_ink_lost_px

        # Horizontal-only gutters on an already width-limited box cannot gain upright scale when split
        vis_w_eval = max(1, (cfg.height if is_land else cfg.width) - vis_insets[1] - vis_insets[3])
        max_w_cap = max((vis_w_eval / float(max(1, b[2] - b[0])) for b in boxes), default=1.0)
        cramped_splittable = (
            int(under_m["box_unsplit_v_gutters"]) > 0
            or max_w_cap > float(pack_m["min_effective_scale"]) * 1.12
        )

        issues, score = _score_and_flag_page(
            detached_max_cc_px=int(drop_m["detached_max_cc_px"]),
            detached_px=int(drop_m["detached_px"]),
            duplicate_ink_px=int(ov_m["duplicate_ink_px"]),
            duplicate_ink_frac=float(ov_m["duplicate_ink_frac"]),
            bisected_text_ccs=int(bisect_m["bisected_text_ccs"]),
            bisected_bubbles=int(bisect_m["bisected_bubbles"]),
            worst_box_unsplit_gutters=int(under_m["worst_box_unsplit_gutters"]),
            cramped_splittable=cramped_splittable,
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
            max_center_offset_x=eval_off_x,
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
    eff_det = resolve_detector(cfg, detector)
    out: list[PageAuditReport] = []
    for idx, (label, raw_bytes) in enumerate(iter_source_images(src, pdf_target_height=cfg.pdf_target_height)):
        out.extend(
            audit_image_bytes(
                raw_bytes,
                cfg,
                label=label,
                detector=eff_det,
                simulate_footer=simulate_footer,
                is_cover=(idx == 0),
            )
        )
    return out


__all__ = [
    "PageAuditReport",
    "ScreenAuditMetrics",
    "audit_chapter_source",
    "audit_image_bytes",
]
