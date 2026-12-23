"""Orthogonal geometric, content-conservation, and rendered-screen quality metrics for komapress."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

from komapress._native import cc_label_u8, flood_fill_exterior_u8
from komapress._ordering import order_panel_boxes
from komapress.panels import PanelRegion, infer_canvas_bg


def _fg_mask(gray: np.ndarray, bg_val: int, dark_thr: int = 140, light_thr: int = 115) -> np.ndarray:
    return (gray < dark_thr) if bg_val == 255 else (gray > light_thr)


def rasterize_region_mask(region: PanelRegion, page_h: int, page_w: int) -> np.ndarray:
    """Rasterize the exact active pixels rendered by `compose_screen` for one PanelRegion."""
    x0, y0, x1, y1 = region.box
    x0 = max(0, min(page_w, int(x0)))
    y0 = max(0, min(page_h, int(y0)))
    x1 = max(x0, min(page_w, int(x1)))
    y1 = max(y0, min(page_h, int(y1)))
    mask = np.zeros((page_h, page_w), dtype=bool)
    if x1 <= x0 or y1 <= y0:
        return mask

    cw, ch = x1 - x0, y1 - y0
    if region.polygon is not None and len(region.polygon) >= 3:
        poly_img = Image.new("L", (cw, ch), 0)
        rel_pts = [(px - x0, py - y0) for (px, py) in region.polygon]
        ImageDraw.Draw(poly_img).polygon(rel_pts, fill=255)
        sub = np.asarray(poly_img, dtype=np.uint8) > 0
    else:
        sub = np.ones((ch, cw), dtype=bool)

    if region.mask is not None and region.mask.shape == (ch, cw):
        sub = sub & (region.mask > 0)

    mask[y0:y1, x0:x1] = sub
    return mask


def measure_detached_dropped_ink(
    gray: np.ndarray,
    boxes: Sequence[Sequence[int]],
    bg_val: int,
) -> dict[str, int]:
    """Measure foreground ink truly detached from every panel box (ignores 1-2px frame hairlines)."""
    h, w = gray.shape
    fg = _fg_mask(gray, bg_val)
    exact_union = np.zeros((h, w), dtype=bool)
    dilated_union = np.zeros((h, w), dtype=bool)
    border_tol = max(2, int(round(0.0025 * min(h, w))))

    for b in boxes:
        x0, y0, x1, y1 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        exact_union[max(0, y0) : min(h, y1), max(0, x0) : min(w, x1)] = True
        dilated_union[max(0, y0 - border_tol) : min(h, y1 + border_tol), max(0, x0 - border_tol) : min(w, x1 + border_tol)] = True

    raw_dropped = int((fg & (~exact_union)).sum())
    detached = fg & (~dilated_union)
    if not detached.any():
        return {"raw_dropped_px": raw_dropped, "detached_cc_count": 0, "detached_px": 0, "detached_max_cc_px": 0}

    _, bboxes, _ = cc_label_u8(detached.astype(np.uint8), max_bboxes=16384)
    min_px = max(6, int(round(0.000008 * h * w)))
    cc_count = 0
    tot_px = 0
    max_cc = 0
    for bx0, by0, bx1, by1, px in bboxes.tolist():
        bw, bh = bx1 - bx0, by1 - by0
        # Ignore 1-3px physical page-edge scanner hairlines deliberately stripped by _strip_scanner_edge_lines
        is_edge_line = (
            ((bx0 <= 1 or bx1 >= w - 1) and bw <= 3)
            or ((by0 <= 1 or by1 >= h - 1) and bh <= 3)
        )
        if is_edge_line:
            continue
        if px >= min_px and max(bw, bh) >= 3:
            cc_count += 1
            tot_px += px
            if px > max_cc:
                max_cc = px

    return {
        "raw_dropped_px": raw_dropped,
        "detached_cc_count": cc_count,
        "detached_px": tot_px,
        "detached_max_cc_px": max_cc,
    }


def measure_overlap_and_conservation(
    gray: np.ndarray,
    regions: Sequence[PanelRegion],
    bg_val: int,
) -> dict[str, float | int]:
    """Measure unmasked duplicate ink rendered across >=2 panels and total ink conservation."""
    h, w = gray.shape
    fg = _fg_mask(gray, bg_val)
    total_fg = int(fg.sum())
    if total_fg == 0 or not regions:
        return {"ink_coverage_frac": 1.0, "duplicate_ink_px": 0, "duplicate_ink_frac": 0.0, "duplicate_max_cc_px": 0}

    cover_count = np.zeros((h, w), dtype=np.uint16)
    for reg in regions:
        cover_count += rasterize_region_mask(reg, h, w).astype(np.uint16)

    covered_fg = int((fg & (cover_count >= 1)).sum())
    dup_mask = fg & (cover_count >= 2)
    dup_px = 0
    dup_max_cc = 0
    if dup_mask.any():
        _, bboxes, _ = cc_label_u8(dup_mask.astype(np.uint8), max_bboxes=16384)
        min_dup_px = max(20, int(round(0.00002 * h * w)))
        for bx0, by0, bx1, by1, px in bboxes.tolist():
            if px >= min_dup_px and min(bx1 - bx0, by1 - by0) >= 4:
                dup_px += px
                if px > dup_max_cc:
                    dup_max_cc = px

    return {
        "ink_coverage_frac": round(covered_fg / float(total_fg), 4),
        "duplicate_ink_px": dup_px,
        "duplicate_ink_frac": round(dup_px / float(total_fg), 4),
        "duplicate_max_cc_px": dup_max_cc,
    }


def _find_text_like_ccs(
    gray: np.ndarray,
    *,
    ref_short: int | None = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int, int, int]]]:
    """Return `(labels, text_ccs)` where each entry is `(label_id, x0, y0, x1, y1, px)`."""
    h, w = gray.shape
    short = min(h, w) if ref_short is None else ref_short
    dark = (gray < 145).astype(np.uint8)
    labels, bboxes, _ = cc_label_u8(dark, max_bboxes=32768)
    min_dim = max(2, int(round(0.002 * short)))
    max_dim = max(14, int(round(0.055 * short)))
    text_ccs: list[tuple[int, int, int, int, int, int]] = []

    for idx, (x0, y0, x1, y1, px) in enumerate(bboxes.tolist(), start=1):
        bw, bh = x1 - x0, y1 - y0
        if px < 4 or max(bw, bh) < min_dim or max(bw, bh) > max_dim:
            continue
        aspect = max(bw, bh) / float(max(1, min(bw, bh)))
        fill = px / float(max(1, bw * bh))
        if aspect > 5.5 or fill < 0.12 or fill > 0.92:
            continue
        # Verify bright local background (speech-bubble / caption lettering)
        py0, py1 = max(0, y0 - 2), min(h, y1 + 2)
        px0, px1 = max(0, x0 - 2), min(w, x1 + 2)
        patch = gray[py0:py1, px0:px1]
        if float((patch >= 205).mean()) >= 0.30:
            text_ccs.append((idx, x0, y0, x1, y1, px))

    return labels, text_ccs


def measure_bubble_and_text_bisection(
    gray: np.ndarray,
    regions: Sequence[PanelRegion],
) -> dict[str, int]:
    """Detect split cuts that physically bisect text strokes or slice enclosed speech bubbles."""
    if len(regions) <= 1:
        return {"bisected_text_ccs": 0, "bisected_bubbles": 0}

    h, w = gray.shape
    owner = np.zeros((h, w), dtype=np.int32)
    for ridx, reg in enumerate(regions, start=1):
        rm = rasterize_region_mask(reg, h, w)
        # First-writer ownership for clean disjoint partition; overlaps are checked separately
        owner[(owner == 0) & rm] = ridx

    labels, text_ccs = _find_text_like_ccs(gray)
    if not text_ccs:
        return {"bisected_text_ccs": 0, "bisected_bubbles": 0}

    bisected_text = 0
    cc_primary_owner: dict[int, int] = {}
    for cid, x0, y0, x1, y1, px in text_ccs:
        sub_mask = labels[y0:y1, x0:x1] == cid
        owners = owner[y0:y1, x0:x1][sub_mask]
        nz = owners[owners > 0]
        if nz.size == 0:
            continue
        vals, cnts = np.unique(nz, return_counts=True)
        order = np.argsort(-cnts)
        cc_primary_owner[cid] = int(vals[order[0]])
        if vals.size >= 2 and int(cnts[order[1]]) >= max(3, int(round(0.22 * px))):
            bisected_text += 1

    # Detect enclosed bright speech bubbles using exterior flood fill on dark outlines
    barrier = (gray < 175).astype(np.uint8)
    enclosed = flood_fill_exterior_u8(barrier)
    bubble_white = ((enclosed > 0) & (gray >= 210)).astype(np.uint8)
    b_labels, b_boxes, _ = cc_label_u8(bubble_white, max_bboxes=8192)
    page_area = float(h * w)
    min_b_area = max(180, int(round(0.0012 * page_area)))
    max_b_area = int(round(0.16 * page_area))

    # Map each text CC to the enclosing bubble label (if surrounded by one)
    bubble_owners: dict[int, dict[int, int]] = {}
    for cid, x0, y0, x1, y1, _ in text_ccs:
        ro = cc_primary_owner.get(cid, 0)
        if ro <= 0:
            continue
        bl = b_labels[max(0, y0 - 1) : min(h, y1 + 1), max(0, x0 - 1) : min(w, x1 + 1)]
        pos = bl[bl > 0]
        if pos.size == 0:
            continue
        best_bid, best_px = 0, -1
        for cand_b in np.unique(pos).tolist():
            if cand_b <= len(b_boxes):
                bx0, by0, bx1, by1, b_px = (int(v) for v in b_boxes[cand_b - 1])
                if min_b_area <= b_px <= max_b_area and (bx1 - bx0) <= 0.70 * w and (by1 - by0) <= 0.65 * h and b_px > best_px:
                    best_bid, best_px = cand_b, b_px
        if best_bid > 0:
            om = bubble_owners.setdefault(best_bid, {})
            om[ro] = om.get(ro, 0) + 1

    bisected_bubbles = 0
    for om in bubble_owners.values():
        counts = sorted(om.values(), reverse=True)
        if len(counts) >= 2 and counts[1] >= 3 and sum(counts) >= 6:
            bisected_bubbles += 1

    return {"bisected_text_ccs": bisected_text, "bisected_bubbles": bisected_bubbles}


def _count_clean_gutters_1d(
    uniform_frac: np.ndarray,
    fg_frac: np.ndarray,
    min_thick: int,
    *,
    lo_frac: float = 0.12,
    hi_frac: float = 0.88,
    uniform_thr: float = 0.975,
    side_fg_thr: float = 0.08,
) -> int:
    n = len(uniform_frac)
    i0 = int(n * lo_frac)
    i1 = int(n * hi_frac)
    if i1 <= i0 + min_thick:
        return 0
    clean = uniform_frac[i0:i1] >= uniform_thr
    runs: list[tuple[int, int]] = []
    idx, m = 0, len(clean)
    while idx < m:
        if not clean[idx]:
            idx += 1
            continue
        j = idx
        while j < m and clean[j]:
            j += 1
        if (j - idx) >= min_thick:
            before_fg = float(fg_frac[: i0 + idx].max()) if (i0 + idx) > 0 else 0.0
            after_fg = float(fg_frac[i0 + j :].max()) if (i0 + j) < n else 0.0
            if before_fg >= side_fg_thr and after_fg >= side_fg_thr:
                runs.append((i0 + idx, i0 + j))
        idx = j
    # Reject dense prose/glossary/credits line-spacing lists (>=8 evenly spaced thin bands)
    if len(runs) >= 8 and float(fg_frac.mean()) < 0.25:
        return 0
    min_piece = max(48, int(round(0.14 * n)))
    count, last_e = 0, 0
    for rs, re in runs:
        if rs - last_e >= min_piece and (n - re) >= min_piece:
            count += 1
            last_e = re
    return count


def measure_per_box_undersplit(
    gray: np.ndarray,
    boxes: Sequence[Sequence[int]],
    bg_val: int,
) -> dict[str, int]:
    """Check inside EVERY emitted box (not just whole pages) for clean unsplit internal gutters."""
    h, w = gray.shape
    page_area = float(max(1, h * w))
    min_thick_h = max(4, int(round(0.0035 * h)))
    min_thick_w = max(4, int(round(0.004 * w)))
    uniform = (gray >= 235) if bg_val == 255 else (gray <= 25)
    fg = ~uniform

    tot_h = 0
    tot_v = 0
    worst = 0
    for b in boxes:
        x0, y0, x1, y1 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
        bw, bh = x1 - x0, y1 - y0
        if bw < 120 or bh < 120:
            continue
        if (bw * bh) / page_area < 0.14:
            continue
        u_sub = uniform[y0:y1, x0:x1]
        f_sub = fg[y0:y1, x0:x1]
        nh = _count_clean_gutters_1d(u_sub.mean(axis=1), f_sub.mean(axis=1), min_thick_h)
        nv = _count_clean_gutters_1d(u_sub.mean(axis=0), f_sub.mean(axis=0), min_thick_w, lo_frac=0.15, hi_frac=0.85)
        tot_h += nh
        tot_v += nv
        if (nh + nv) > worst:
            worst = nh + nv

    return {
        "box_unsplit_h_gutters": tot_h,
        "box_unsplit_v_gutters": tot_v,
        "worst_box_unsplit_gutters": worst,
    }


def measure_spread_seam_integrity(
    gray: np.ndarray,
    *,
    was_split: bool,
    split_x: int | None = None,
) -> dict[str, float | int | bool]:
    """Detect false splits across spanning text/bubbles or missed splits on wide spread pages."""
    h, w = gray.shape
    if w <= h * 1.15:
        return {"is_wide_spread": False, "spread_seam_bisected_text": 0, "spread_seam_ink_frac": 0.0, "spread_missed_gutter": False}

    bg_val = infer_canvas_bg(gray)
    uniform = (gray >= 235) if bg_val == 255 else (gray <= 25)
    fg = _fg_mask(gray, bg_val)

    if not was_split:
        col_u = uniform.mean(axis=0)
        col_f = (~uniform).mean(axis=0)
        min_thick = max(4, int(round(0.004 * w)))
        missed = _count_clean_gutters_1d(col_u, col_f, min_thick, lo_frac=0.44, hi_frac=0.56) > 0
        return {"is_wide_spread": True, "spread_seam_bisected_text": 0, "spread_seam_ink_frac": 0.0, "spread_missed_gutter": missed}

    sx = w // 2 if split_x is None else max(1, min(w - 2, int(split_x)))
    seam_band = fg[:, max(0, sx - 2) : min(w, sx + 3)]
    seam_ink_frac = float(seam_band.mean()) if seam_band.size else 0.0

    # Count clustered bubble-pocket text CCs in the center 12% strip that physically cross x == sx
    cx0, cx1 = max(0, sx - int(0.06 * w)), min(w, sx + int(0.06 * w))
    strip = gray[:, cx0:cx1]
    _, text_ccs = _find_text_like_ccs(strip, ref_short=min(h, w))
    local_sx, sw = sx - cx0, cx1 - cx0
    crossed = 0
    for idx_t, (_, tx0, ty0, tx1, ty1, _) in enumerate(text_ccs):
        if not (tx0 < local_sx - 1 and tx1 > local_sx + 2):
            continue
        p = strip[max(0, ty0 - 6) : min(h, ty1 + 6), max(0, tx0 - 6) : min(sw, tx1 + 6)]
        if float((p >= 210).mean()) < 0.55:
            continue
        nbr_d = max(40, int(round(0.045 * min(h, w))))
        nbrs = sum(
            1 for j, (_, nx0, ny0, nx1, ny1, _) in enumerate(text_ccs)
            if j != idx_t and abs(nx0 - tx0) <= nbr_d and abs(ny0 - ty0) <= nbr_d
        )
        if nbrs >= 2:
            crossed += 1

    return {
        "is_wide_spread": True,
        "spread_seam_bisected_text": crossed,
        "spread_seam_ink_frac": round(seam_ink_frac, 4),
        "spread_missed_gutter": False,
    }


def measure_reading_order_and_symmetry(
    boxes: Sequence[Sequence[int]],
    page_w: int,
    page_h: int,
    *,
    rtl: bool = True,
) -> dict[str, int | bool]:
    """Verify pairwise reading-order monotonicity and exact RTL<->LTR mirror symmetry."""
    n = len(boxes)
    if n <= 1:
        return {"order_inversions": 0, "mirror_symmetric": True}

    tol = max(6, int(round(0.012 * max(page_w, page_h))))
    inversions = 0
    for i in range(n):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = boxes[j]
            # Definite inversion: later box sits strictly above earlier box without horizontal separation
            strictly_above = by1 <= ay0 + tol
            same_col = min(ax1, bx1) - max(ax0, bx0) >= 0.35 * min(ax1 - ax0, bx1 - bx0)
            if strictly_above and same_col:
                inversions += 1
                continue
            # Definite horizontal inversion: same row band, wrong horizontal direction
            same_row = min(ay1, by1) - max(ay0, by0) >= 0.55 * min(ay1 - ay0, by1 - by0)
            if same_row:
                if rtl and bx0 >= ax1 - tol:
                    inversions += 1
                elif (not rtl) and ax0 >= bx1 - tol:
                    inversions += 1

    # RTL <-> LTR mirror invariance of `order_panel_boxes`
    b_list = [list(b) for b in boxes]
    ordered_main = order_panel_boxes(b_list, rtl=rtl, tol=tol)
    mir = [[page_w - b[2], b[1], page_w - b[0], b[3]] for b in b_list]
    ordered_mir = order_panel_boxes(mir, rtl=(not rtl), tol=tol)
    unmir = [[page_w - b[2], b[1], page_w - b[0], b[3]] for b in ordered_mir]
    mirror_ok = ordered_main == unmir

    return {"order_inversions": inversions, "mirror_symmetric": mirror_ok}


def measure_packing_geometry(
    screens: Sequence[tuple[list[list[int]], list[float], str]],
    target_w: int,
    target_h: int,
) -> dict[str, float]:
    """Compute effective legibility scale floor, intra-screen zoom disparity, and area fill."""
    if not screens:
        return {"min_effective_scale": 1.0, "max_scale_disparity": 1.0, "min_screen_fill": 1.0}

    min_scale = 1e9
    max_disp = 1.0
    min_fill = 1.0
    screen_area = float(max(1, target_w * target_h))

    for grp, scs, _layout in screens:
        if not scs:
            continue
        lo = min(scs)
        hi = max(scs)
        if lo < min_scale:
            min_scale = lo
        if len(scs) >= 2 and lo > 1e-6:
            disp = hi / lo
            if disp > max_disp:
                max_disp = disp
        used = sum((b[2] - b[0]) * sc * (b[3] - b[1]) * sc for b, sc in zip(grp, scs, strict=True))
        fill = used / screen_area
        if fill < min_fill:
            min_fill = fill

    return {
        "min_effective_scale": round(min_scale if min_scale < 1e8 else 1.0, 4),
        "max_scale_disparity": round(max_disp, 3),
        "min_screen_fill": round(min_fill, 4),
    }


def _box_mean_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast exact integral-image box filter (no SciPy dependency)."""
    h, w = arr.shape
    p = np.pad(arr.astype(np.float32), radius, mode="edge")
    cs = np.pad(p, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    k = 2 * radius + 1
    tot = cs[k : k + h, k : k + w] - cs[:h, k : k + w] - cs[k : k + h, :w] + cs[:h, :w]
    return tot / float(k * k)


def _min_pool_3x3(arr: np.ndarray) -> np.ndarray:
    p = np.pad(arr, 1, mode="edge")
    return np.minimum.reduce(
        [
            p[0:-2, 0:-2], p[0:-2, 1:-1], p[0:-2, 2:],
            p[1:-1, 0:-2], p[1:-1, 1:-1], p[1:-1, 2:],
            p[2:, 0:-2],   p[2:, 1:-1],   p[2:, 2:],
        ]
    )


def measure_rendered_screen_quality(
    canvas_gray: np.ndarray,
    rendered_gray: np.ndarray,
    stamped_gray: np.ndarray | None,
    bg_val: int,
    *,
    footer_rows: int = 16,
) -> dict[str, float | int | bool]:
    """Audit the ACTUAL decoded 1-bit/2-bit XTC pixels for stroke survival, dither health, centering & footer."""
    h, w = rendered_gray.shape
    canvas_std = float(canvas_gray.std())
    rend_fg = (rendered_gray < 128) if bg_val == 255 else (rendered_gray >= 128)
    rend_fg_frac = float(rend_fg.mean())

    # 1. Text/micro-stroke survival in bright bubble pockets (high-contrast dark strokes on white)
    local_mean = _box_mean_2d(canvas_gray, radius=5)
    # Candidate crisp dark stroke pixels sitting inside bright surroundings (speech bubbles / captions)
    stroke_seeds = (canvas_gray < 105) & (local_mean >= 185.0)
    n_seeds = int(stroke_seeds.sum())
    if n_seeds >= 20:
        # Allow 1px subpixel shift tolerance via 3x3 min-pool on decoded output
        survived = (_min_pool_3x3(rendered_gray) < 128) & stroke_seeds
        stroke_survival = float(survived.sum()) / float(n_seeds)
    else:
        stroke_survival = 1.0

    # 2. Crushed / washed-out / near-empty detection on decoded output
    is_washed_out = (canvas_std >= 22.0) and (rend_fg_frac < 0.008)
    is_crushed = (canvas_std >= 22.0) and (rend_fg_frac > 0.96)
    is_near_empty = rend_fg_frac < 0.004

    # 3. Rendered centering asymmetry (excluding bottom footer band and 1-2px outer scan hairlines)
    body_h = max(1, h - footer_rows)
    body_fg = rend_fg[:body_h, :]
    off_x = 0.0
    off_y = 0.0
    if body_fg.any():
        col_has = body_fg.sum(axis=0) >= max(2, int(round(0.005 * body_h)))
        row_has = body_fg.sum(axis=1) >= max(2, int(round(0.005 * w)))
        xs = np.flatnonzero(col_has) if col_has.any() else np.where(body_fg)[1]
        ys = np.flatnonzero(row_has) if row_has.any() else np.where(body_fg)[0]
        lm = int(xs[0])
        rm = w - 1 - int(xs[-1])
        tm = int(ys[0])
        bm = body_h - 1 - int(ys[-1])
        off_x = abs(lm - rm) / float(max(1, w))
        off_y = abs(tm - bm) / float(max(1, body_h))

    # 4. Stamped footer collision (both raw artwork overlap and text-stroke collision) & contrast legibility
    footer_collision_px = 0
    footer_text_collision_px = 0
    footer_legible = True
    if stamped_gray is not None and h > footer_rows:
        pre_strip = rendered_gray[-footer_rows:, :]
        post_strip = stamped_gray[-footer_rows:, :]
        changed = pre_strip != post_strip
        pre_fg = (pre_strip < 128) if bg_val == 255 else (pre_strip >= 128)
        footer_collision_px = int((changed & pre_fg).sum())
        footer_text_collision_px = int((changed & stroke_seeds[-footer_rows:, :]).sum())
        if changed.any():
            # Verify the footer strip maintains both dark and bright pixels for visibility
            footer_legible = bool((post_strip < 64).any() and (post_strip > 192).any())

    return {
        "stroke_survival_frac": round(stroke_survival, 4),
        "stroke_seed_px": n_seeds,
        "rendered_fg_frac": round(rend_fg_frac, 4),
        "is_washed_out": is_washed_out,
        "is_crushed": is_crushed,
        "is_near_empty": is_near_empty,
        "center_offset_x_frac": round(off_x, 4),
        "center_offset_y_frac": round(off_y, 4),
        "footer_collision_px": footer_collision_px,
        "footer_text_collision_px": footer_text_collision_px,
        "footer_legible": footer_legible,
    }


def measure_folio_audit(
    raw_gray: np.ndarray,
    pruned_gray: np.ndarray,
    trimmed_gray: np.ndarray,
) -> dict[str, int | bool]:
    """Audit both folio-pruning precision (no false interior erasure) and recall (no surviving folio)."""
    rh, rw = raw_gray.shape
    diff = raw_gray != pruned_gray
    pruned_px = int(diff.sum())
    fp_risk = False
    if pruned_px > 0:
        ys, xs = np.where(diff)
        py0, py1 = int(ys.min()), int(ys.max()) + 1
        px0, px1 = int(xs.min()), int(xs.max()) + 1
        # Flag if pruned pixels fall deep inside the interior (outside top 10% and bottom 12%)
        in_top = py1 <= int(rh * 0.12)
        in_bot = py0 >= int(rh * 0.86)
        bw, bh = px1 - px0, py1 - py0
        if not (in_top or in_bot) or bw > int(rw * 0.14) or bh > int(rh * 0.06):
            fp_risk = True

    # Recall check: look for isolated compact cluster in bottom 8% of trimmed page behind a clean moat
    th, tw = trimmed_gray.shape
    surviving = False
    if th >= 400 and tw >= 300:
        fg = trimmed_gray < 170
        bot_start = int(th * 0.92)
        row_cnt = fg[bot_start:, :].sum(axis=1)
        empty = np.where(row_cnt <= 1)[0]
        if len(empty) > 0:
            for idx in range(len(empty) - 1, -1, -1):
                r = int(empty[idx])
                sub = fg[bot_start + r + 1 :, :]
                if not sub.any():
                    continue
                ys2, xs2 = np.where(sub)
                bw2 = int(xs2.max() - xs2.min() + 1)
                bh2 = int(ys2.max() - ys2.min() + 1)
                px2 = int(sub.sum())
                if 15 <= px2 <= 900 and 4 <= bw2 <= int(tw * 0.065) and 6 <= bh2 <= int(th * 0.032):
                    moat = 0
                    k = r
                    while k >= 0 and row_cnt[k] <= 1:
                        moat += 1
                        k -= 1
                    if moat >= 3:
                        surviving = True
                break

    return {
        "folio_pruned_px": pruned_px,
        "folio_fp_risk": fp_risk,
        "surviving_folio_suspect": surviving,
    }


def measure_per_box_empty_margin(
    gray: np.ndarray,
    boxes: Sequence[Sequence[int]],
    bg_val: int,
) -> dict[str, float | int]:
    """Detect panel boxes containing a wide empty internal margin band (e.g. from 1px edge scan lines)."""
    h, w = gray.shape
    fg = _fg_mask(gray, bg_val, dark_thr=200, light_thr=55)
    worst_frac = 0.0
    flagged_boxes = 0

    for b in boxes:
        x0, y0, x1, y1 = max(0, int(b[0])), max(0, int(b[1])), min(w, int(b[2])), min(h, int(b[3]))
        bw, bh = x1 - x0, y1 - y0
        if bw < 64 or bh < 64:
            continue
        sub = fg[y0:y1, x0:x1]
        slv = max(4, min(6, int(round(0.004 * min(bw, bh)))))
        box_worst = 0.0
        if bw > slv * 4:
            col_fg = sub.mean(axis=0)
            for side_arr in (col_fg[slv:], col_fg[:-slv][::-1]):
                after = np.flatnonzero(side_arr >= 0.005)
                if after.size > 0:
                    gap_frac = int(after[0]) / float(bw)
                    if gap_frac > box_worst:
                        box_worst = gap_frac
        if bh > slv * 4:
            row_fg = sub.mean(axis=1)
            for side_arr in (row_fg[slv:], row_fg[:-slv][::-1]):
                after = np.flatnonzero(side_arr >= 0.005)
                if after.size > 0:
                    gap_frac = int(after[0]) / float(bh)
                    if gap_frac > box_worst:
                        box_worst = gap_frac
        if box_worst >= 0.04:
            flagged_boxes += 1
        if box_worst > worst_frac:
            worst_frac = box_worst

    return {
        "max_box_empty_margin_frac": round(worst_frac, 4),
        "offcenter_box_count": flagged_boxes,
    }
