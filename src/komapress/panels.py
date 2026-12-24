"""Unified multi-gutter manga & comic panel detection and topological reading-order sorting.

Supports:
- White-gutter 3-pass continuous-stroke border-validated XY-cut + C-accelerated 8-CC splitter
  (handles interlocking/pinwheel/wavy layouts while keeping borderless organic illustrations intact)
- Post-validation dark-column sub-splitting (e.g. stacked bright panels inside a black column)
- Solid black flashback gutters & perimeter-verified gray-gutter flashbacks
- Localized sliding-window speech-bubble, narration-box, dark-bg white-text, borderless inter-line
  bubble, and wide-foreground cut veto across all passes
- Zero-deletion minimum-ink split seams & mathematical zero-ink-loss invariant (<= 2.2%)
- Dual-column 4-koma (yonkoma) reading-order recognition & overlapping diagonal-gutter RTL/LTR sorting
- Ultra-tall webtoon strip slicing & dark-border full-bleed background inference
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image

from komapress._diagonal import split_diagonal_region, subsplit_wide_panoramic_region
from komapress._geom import (
    CRISP_INK_THR,
    DARK_BORDER_THR,
    REF_PAGE_DIM,
    WHITE_GUTTER_THR,
    PanelRegion,
    border_col_mask,
    cluster_indices,
    dilate_u8,
    find_runs,
    has_continuous_border_in_band,
    line_is_continuous_border,
    sample_border_ring,
)
from komapress._masking import apply_overlap_exclusion_masks, reattribute_gutter_footnotes
from komapress._native import box_project_u8, cc_find_bboxes_subbox_ds, cc_label_u8
from komapress._ordering import order_panel_boxes as _order_boxes
from komapress._veto import (
    choose_noisy_gutter_seam,
    cut_slices_speech_bubble,
    maybe_absorb_gutter_footnote,
    trim_box_detached_edge_slivers,
)
from komapress.config import DEFAULT_HEIGHT, DEFAULT_WIDTH, WEBTOON_ASPECT_RATIO
from komapress.image_ops import _strip_scanner_edge_lines

# Backward-compatible private aliases for internal tests and callers
_find_runs = find_runs
_cluster_indices = cluster_indices
_line_is_continuous_border = line_is_continuous_border
_has_continuous_border_in_band = has_continuous_border_in_band
_border_col_mask = border_col_mask
_cut_slices_speech_bubble = cut_slices_speech_bubble
_maybe_absorb_gutter_footnote = maybe_absorb_gutter_footnote


@dataclass(frozen=True, slots=True)
class _XYCutSpec:
    """Immutable parameter bundle for recursive XY-cut panel partitioning."""

    rtl: bool = True
    noise: float = 0.004
    gh: int = 3
    gv: int = 4
    min_piece: int = 60
    stop_w: int = 0
    stop_h: int = 0
    max_depth: int = 6
    border_mode: str = "either"
    min_frac: float = 0.35
    veto_bubbles: bool = True
    veto_wide_bridge: bool = False
    dark_is_subset: bool = True
    min_child_bright: float = 0.0


def infer_canvas_bg(g: np.ndarray) -> int:
    """Infer optimal letterbox/pillarbox canvas background (0 for dark bleed, 255 for bright/paper).

    Samples a 1px-inset perimeter ring so 1px white scanner edge artifacts do not force white
    pillarboxes on dark bleeds, while staying safely inside `trim_margins(..., pad=2)` white
    borders. Also guards against thin 2..8px black outer frames enclosing bright interior artwork.
    """
    if g.size == 0:
        return 255
    H, W = g.shape
    ring1 = sample_border_ring(g, inset=1, thickness=1) if (H >= 16 and W >= 16) else sample_border_ring(g)
    if float(np.median(ring1)) >= 40.0:
        return 255
    if H >= 32 and W >= 32:
        m_in = min(28, max(8, min(H, W) // 40))
        ring_in = sample_border_ring(g, inset=m_in, thickness=1)
        # Only flip to white canvas for a thin black outer frame around a genuine white-gutter
        # page (bright interior ring, white paper presence, and NO solid black interior gutters!).
        if (
            float(np.median(ring_in)) >= 180.0
            and float((g >= 225).mean()) >= 0.12
            and float((g[m_in : H - m_in, m_in : W - m_in] <= 28).mean()) < 0.015
        ):
            return 255
    return 0


def _suri_vertical_strips(
    w: int, h: int, tw: int = DEFAULT_WIDTH, th: int = DEFAULT_HEIGHT,
    g: np.ndarray | None = None, bg_val: int = 255,
) -> list[list[int]]:
    """Content-aware gutter-snapping vertical slicer for ultra-tall webtoons and long text notes."""
    band = max(1, (th * w) // max(1, tw))
    if band >= h:
        return [[0, 0, w, h]]
    if g is None or g.shape != (h, w):
        n = (h + band - 1) // band
        return [[0, (i * (h - band)) // (n - 1), w, min(h, (i * (h - band)) // (n - 1) + band)] for i in range(n)] if n > 1 else [[0, 0, w, h]]
    row_fg = (g < WHITE_GUTTER_THR).mean(axis=1) if bg_val == 255 else (g > 32).mean(axis=1)
    strips: list[list[int]] = []
    y, used_gutter = 0, False
    while y < h:
        if h - y <= band:
            strips.append([0, y if used_gutter else max(0, h - band), w, h])
            break
        lo, hi = y + max(1, int(0.58 * band)), min(h - 1, y + band)
        runs = find_runs(row_fg[lo:hi] <= 0.008, 2)
        if runs:
            cut = lo + (runs[-1][0] + runs[-1][1]) // 2
            strips.append([0, y, w, cut])
            y, used_gutter = cut, True
        else:
            ov = max(8, int(0.05 * band))
            strips.append([0, y, w, min(h, y + band)])
            y = max(y + 1, y + band - ov)
    return strips or [[0, 0, w, h]]


def _trim_box_u8(content_u8: np.ndarray, box: list[int]) -> list[int] | None:
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return None
    tbox, _, _, _, _ = box_project_u8(content_u8, None, x0, y0, x1, y1)
    return tbox


def _has_border_line_near(
    counts: np.ndarray,
    length_other: int,
    pos: int,
    band: int = 12,
    min_frac: float = 0.35,
    dark_strip: np.ndarray | None = None,
) -> bool:
    """Check if a genuine continuous straight panel frame exists within `band` px of `pos`."""
    lo = max(0, pos - band)
    hi = min(len(counts), pos + band + 1)
    if hi <= lo:
        return False
    sub_c = counts[lo:hi]
    thr = min_frac * length_other
    if float(sub_c.max()) < thr:
        return False
    if dark_strip is None:
        return True
    # Verify at least one qualifying row/col in the band is a sharp continuous straight border
    # (rejects both prose text and smooth curved borderless silhouettes whose width grows as sqrt(d))
    step = max(2, band // 4)
    n_c = len(counts)
    for idx in np.flatnonzero(sub_c >= thr):
        r = lo + int(idx)
        c_r = float(counts[r])
        c_lo = float(counts[r - step]) if r >= step else 0.0
        c_hi = float(counts[r + step]) if r + step < n_c else 0.0
        if min(c_lo, c_hi) > 0.75 * c_r:
            continue
        if line_is_continuous_border(dark_strip[r] != 0, min_frac):
            return True
    return False


def _bounds_from_cuts(
    cuts: list[tuple[int, int]],
    length: int,
    min_piece: int,
    ink_profile: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    other_len: int = 0,
    border_mode: str = "none",
    min_frac: float = 0.35,
    veto_fn=None,
    dark_strip: np.ndarray | None = None,
    axis: int = -1,
    gray_sub: np.ndarray | None = None,
    border_band: int = 12,
    border_cache: dict[int, bool] | None = None,
    box_y0: int = 0,
    page_h: int = 0,
) -> list[tuple[int, int]] | None:
    """Turn gutter runs into piece bounds with zero ink deletion and upper-panel footnote preservation."""
    b: list[tuple[int, int]] = []
    prev = 0
    for s, e in cuts:
        if s - prev < min_piece or length - e < min_piece:
            continue
        if border_mode != "none" and counts is not None:
            left_b = _has_border_line_near(
                counts, other_len, max(0, s - 1), band=border_band, min_frac=min_frac, dark_strip=dark_strip
            )
            right_b = _has_border_line_near(
                counts, other_len, min(length - 1, e), band=border_band, min_frac=min_frac, dark_strip=dark_strip
            )
            if (border_mode == "either" and not (left_b or right_b)) or (
                border_mode == "both" and not (left_b and right_b)
            ):
                continue
        if veto_fn is not None and veto_fn(s, e):
            continue

        if (
            axis == 0
            and gray_sub is not None
            and dark_strip is not None
            and counts is not None
            and border_mode != "none"
        ):
            absorbed = maybe_absorb_gutter_footnote(
                gray_sub,
                dark_strip,
                counts,
                s,
                e,
                length,
                min_piece,
                border_cache=border_cache,
                box_y0=box_y0,
                page_h=page_h,
            )
            if absorbed is not None and (veto_fn is None or not veto_fn(absorbed[2], absorbed[3])):
                b.append((prev, absorbed[0]))
                prev = absorbed[1]
                continue

        if ink_profile is not None and e > s and int(ink_profile[s:e].sum()) > 0:
            mid = choose_noisy_gutter_seam(dark_strip, ink_profile, s, e, length, axis)
            # Monotonicity guard: if a wide noisy gutter (e.g. Pass 3) swallowed higher-ink rows/cols
            # (>2.6% span), re-check the quietest inner sub-run and chosen seam so Pass 3 can never
            # bypass a Pass 2 speech-bubble veto by widening the gutter envelope across bubble text.
            if veto_fn is not None and other_len > 0 and int(ink_profile[s:e].max()) > int(0.026 * other_len):
                q_runs = find_runs(ink_profile[s:e] <= 0.026 * other_len, 2)
                if any(veto_fn(s + qs, s + qe) for qs, qe in q_runs):
                    continue
                half = max(3, min(6, (e - s) // 4))
                if veto_fn(max(0, mid - half), min(length, mid + half)):
                    continue
            b.append((prev, mid))
            prev = mid
        else:
            b.append((prev, s))
            prev = e
    b.append((prev, length))
    return b if len(b) > 1 else None


def _box_has_horizontal_border(g: np.ndarray, b: list[int], min_frac: float = 0.50) -> bool:
    """Verify a box has a continuous straight dark top or bottom panel frame (rejects logo letters)."""
    H, W = g.shape
    x0, y0, x1, y1 = b
    if x1 - x0 < 16 or y1 - y0 < 16:
        return False
    pad = max(3, int(round(4 * max(0.45, max(H, W) / REF_PAGE_DIM))))
    top_band = g[max(0, y0 - pad) : min(H, y0 + pad + 1), x0:x1] < DARK_BORDER_THR
    bot_band = g[max(0, y1 - pad - 1) : min(H, y1 + pad), x0:x1] < DARK_BORDER_THR
    return has_continuous_border_in_band(top_band, min_frac) or has_continuous_border_in_band(bot_band, min_frac)


def _box_has_vertical_border(g: np.ndarray, b: list[int], min_frac: float = 0.40) -> bool:
    """Verify a box has a continuous straight dark left or right panel frame."""
    H, W = g.shape
    x0, y0, x1, y1 = b
    if x1 - x0 < 16 or y1 - y0 < 16:
        return False
    pad = max(3, int(round(4 * max(0.45, max(H, W) / REF_PAGE_DIM))))
    left_band = (g[y0:y1, max(0, x0 - pad) : min(W, x0 + pad + 1)] < DARK_BORDER_THR).T
    right_band = (g[y0:y1, max(0, x1 - pad - 1) : min(W, x1 + pad)] < DARK_BORDER_THR).T
    return has_continuous_border_in_band(left_band, min_frac) or has_continuous_border_in_band(right_band, min_frac)


def _box_has_panel_border(g: np.ndarray, b: list[int], min_frac: float = 0.40) -> bool:
    """Verify a CC-detected box has at least one genuine continuous straight dark panel frame edge."""
    return _box_has_horizontal_border(g, b, min_frac=min_frac) or _box_has_vertical_border(g, b, min_frac=min_frac)


def _children_pass_brightness(
    g: np.ndarray, x0: int, y0: int, x1: int, y1: int, bounds: list[tuple[int, int]], axis: int, min_bright: float
) -> bool:
    """Return True if every child slice along `axis` satisfies the `min_bright` non-black floor."""
    if min_bright <= 0.0:
        return True
    for a, b in bounds:
        if b <= a:
            continue
        sub = g[y0 + a : y0 + b, x0:x1] if axis == 0 else g[y0:y1, x0 + a : x0 + b]
        if float((sub > 35).mean()) < min_bright:
            return False
    return True


def _violates_ink_conservation(
    g: np.ndarray,
    content_u8: np.ndarray,
    boxes: list[list[int]],
    *,
    bg_val: int,
    page_area: int,
    max_frac: float = 0.022,
    min_total: int = 400,
    origin: tuple[int, int] = (0, 0),
) -> bool:
    """Single-pass ink-conservation + absolute crisp-ink guard shared by XY-cut and 8-CC splitters."""
    ox, oy = origin
    uncov = content_u8 != 0
    tot_ink = int(uncov.sum())
    if tot_ink < min_total:
        return False
    for bx0, by0, bx1, by1 in boxes:
        uncov[by0 - oy : by1 - oy, bx0 - ox : bx1 - ox] = False
    dropped = int(uncov.sum())
    if dropped / float(tot_ink) > max_frac:
        return True
    crisp_cap = max(200, int(0.0012 * page_area))
    if dropped > crisp_cap:
        sh, sw = content_u8.shape
        g_sub = g[oy : oy + sh, ox : ox + sw]
        crisp_dropped = int((g_sub[uncov] < CRISP_INK_THR).sum()) if bg_val == 255 else int((g_sub[uncov] > 115).sum())
        if crisp_dropped > crisp_cap:
            return True
    return False


def _xycut_mask(
    g: np.ndarray,
    content_u8: np.ndarray,
    dark_u8: np.ndarray,
    box: list[int],
    spec: _XYCutSpec,
    depth: int = 0,
) -> list[list[int]]:
    bx0, by0, bx1, by1 = box
    if bx1 <= bx0 or by1 <= by0:
        return []

    need_dark = spec.border_mode != "none"
    t, rs_raw, cs_raw, drs_raw, dcs_raw = box_project_u8(
        content_u8, dark_u8 if need_dark else None, bx0, by0, bx1, by1
    )
    if t is None:
        return []

    x0, y0, x1, y1 = t
    w, h = x1 - x0, y1 - y0
    if depth >= spec.max_depth or (spec.stop_w > 0 and spec.stop_h > 0 and w <= spec.stop_w and h <= spec.stop_h):
        return [t]

    if t == box:
        rs, cs, drs, dcs = rs_raw, cs_raw, drs_raw, dcs_raw
    elif not need_dark or spec.dark_is_subset:
        rs = rs_raw[y0 - by0 : y1 - by0]
        cs = cs_raw[x0 - bx0 : x1 - bx0]
        drs = drs_raw[y0 - by0 : y1 - by0] if drs_raw is not None else None
        dcs = dcs_raw[x0 - bx0 : x1 - bx0] if dcs_raw is not None else None
    else:
        _, rs, cs, drs, dcs = box_project_u8(content_u8, dark_u8, x0, y0, x1, y1)

    dark_sub = dark_u8[y0:y1, x0:x1] if need_dark else None
    gray_sub = g[y0:y1, x0:x1] if need_dark else None
    border_band = max(6, int(round(0.0143 * math.sqrt(float(g.shape[0] * g.shape[1])))))
    fn_border_cache: dict[int, bool] = {}

    # 1) Try horizontal splits first
    r_veto = (
        (lambda s, e: cut_slices_speech_bubble(g, 0, y0 + s, y0 + e, x0, x1, veto_wide_bridge=spec.veto_wide_bridge))
        if spec.veto_bubbles
        else None
    )
    bs = _bounds_from_cuts(
        find_runs(rs <= spec.noise * w, spec.gh), h, spec.min_piece,
        ink_profile=rs, counts=drs, other_len=w, border_mode=spec.border_mode, min_frac=spec.min_frac,
        veto_fn=r_veto, dark_strip=dark_sub, axis=0, gray_sub=gray_sub,
        border_band=border_band, border_cache=fn_border_cache, box_y0=y0, page_h=g.shape[0],
    )
    if (
        not bs
        and need_dark
        and spec.noise <= 0.03
        and gray_sub is not None
        and dark_sub is not None
        and drs is not None
        and spec.gh >= 2
        and float(drs.max()) >= 0.65 * w
    ):
        # Rescue double-bordered narrow horizontal gutters filled by a 1-line translator footnote
        # whose top/bottom white margins are only 1..(gh-1) px tall (O(1) prefilter -> O(H*W) total).
        fn_bounds: list[tuple[int, int]] = []
        fn_prev = 0
        for s, e in find_runs(rs <= max(spec.noise, 0.008) * w, 1):
            if s - fn_prev >= spec.min_piece and h - e >= spec.min_piece:
                absorbed = maybe_absorb_gutter_footnote(
                    gray_sub, dark_sub, drs, s, e, h, spec.min_piece,
                    border_cache=fn_border_cache, box_y0=y0, page_h=g.shape[0],
                )
                if absorbed is not None and (
                    r_veto is None or (not r_veto(s, e) and not r_veto(absorbed[2], absorbed[3]))
                ):
                    fn_bounds.append((fn_prev, absorbed[0]))
                    fn_prev = absorbed[1]
        if fn_bounds:
            fn_bounds.append((fn_prev, h))
            bs = fn_bounds

    if bs and not _children_pass_brightness(g, x0, y0, x1, y1, bs, 0, spec.min_child_bright):
        bs = None
    if bs:
        res: list[list[int]] = []
        for a, b in bs:
            if b > a:
                res.extend(_xycut_mask(g, content_u8, dark_u8, [x0, y0 + a, x1, y0 + b], spec, depth + 1))
        return res

    # 2) Try vertical splits
    c_veto = (
        (lambda s, e: cut_slices_speech_bubble(g, 1, x0 + s, x0 + e, y0, y1, veto_wide_bridge=spec.veto_wide_bridge))
        if spec.veto_bubbles
        else None
    )
    bs = _bounds_from_cuts(
        find_runs(cs <= spec.noise * h, spec.gv), w, spec.min_piece,
        ink_profile=cs, counts=dcs, other_len=h, border_mode=spec.border_mode, min_frac=spec.min_frac,
        veto_fn=c_veto, dark_strip=(dark_sub.T if dark_sub is not None else None), axis=1,
        border_band=border_band,
    )
    if bs:
        # Guard against shredding unframed giant cover/chapter logo banners into isolated letter chunks
        img_h, img_w = g.shape
        if h < 0.26 * img_h and w > 0.65 * img_w and need_dark:
            h_bordered = sum(
                1 for a, b in bs
                if b > a and _box_has_horizontal_border(g, [x0 + a, y0, x0 + b, y1], min_frac=0.50)
            )
            if h_bordered < max(2, len(bs) - 1):
                bs = None
    if bs and not _children_pass_brightness(g, x0, y0, x1, y1, bs, 1, spec.min_child_bright):
        bs = None
    if bs:
        if spec.rtl:
            bs = list(reversed(bs))
        res = []
        for a, b in bs:
            if b > a:
                res.extend(_xycut_mask(g, content_u8, dark_u8, [x0 + a, y0, x0 + b, y1], spec, depth + 1))
        return res

    return [t]


def _cc_split_box(
    g: np.ndarray, content_u8: np.ndarray, box: list[int], page_area: int, rtl: bool = True
) -> list[list[int]]:
    """C-accelerated 8-connected component panel splitter for wavy/diagonal/staggered clusters."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    min_cc_side = max(80, int(round(180 * max(0.45, max(g.shape[0], g.shape[1]) / REF_PAGE_DIM))))
    if w < min_cc_side or h < min_cc_side:
        return [box]

    sub = content_u8[y0:y1, x0:x1]
    if float(sub.mean()) > 0.96:
        return [box]

    step = max(2, min(4, int(round(min(w, h) / 320.0))))
    min_side_ds = max(10, int(min(w, h) * 0.14) // step)
    min_area_ds = max(80, int((0.04 * page_area) / (step * step)))
    raw_cand = cc_find_bboxes_subbox_ds(content_u8, x0, y0, x1, y1, step, min_side_ds, min_area_ds, max_boxes=32)
    if len(raw_cand) < 2 or len(raw_cand) > 12:
        return [box]

    min_side = max(16, int(min(w, h) * 0.14))
    cand = [
        b for b in raw_cand
        if min(b[2] - b[0], b[3] - b[1]) >= min_side and ((b[2] - b[0]) * (b[3] - b[1])) >= 0.04 * page_area
    ]
    if len(cand) < 2 or len(cand) > 7:
        return [box]

    keep = [
        a for i, a in enumerate(cand)
        if not any(
            i != j and a[0] >= b[0] - 4 and a[1] >= b[1] - 4 and a[2] <= b[2] + 4 and a[3] <= b[3] + 4
            for j, b in enumerate(cand)
        )
    ]
    if len(keep) < 2 or sum(1 for kb in keep if _box_has_panel_border(g, kb, min_frac=0.40)) < 2:
        return [box]

    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            a, c = keep[i], keep[j]
            ov = max(0, min(a[2], c[2]) - max(a[0], c[0])) * max(0, min(a[3], c[3]) - max(a[1], c[1]))
            min_a = min((a[2] - a[0]) * (a[3] - a[1]), (c[2] - c[0]) * (c[3] - c[1]))
            if ov > 0.15 * min_a:
                return [box]

    # Absorb adjacent detached text/bubble/footnote clusters (e.g. overhanging words or footnotes)
    # before conservation checks so small residual CCs outside panel frames are never dropped.
    rem = sub != 0
    for kx0, ky0, kx1, ky1 in keep:
        rem[ky0 - y0 : ky1 - y0, kx0 - x0 : kx1 - x0] = False
    if rem.any():
        r_dil = max(3, int(round(0.006 * min(g.shape[0], g.shape[1]))))
        _, r_boxes, _ = cc_label_u8(dilate_u8(np.ascontiguousarray(rem, dtype=np.uint8), r_dil), max_bboxes=512)
        min_d = max(6, int(round(0.010 * min(g.shape[0], g.shape[1]))))
        orphans = []
        for rx0, ry0, rx1, ry1, _ in r_boxes.tolist()[:256]:
            if (rx1 - rx0) < min_d or (ry1 - ry0) < min_d:
                continue
            ys_r, xs_r = np.nonzero(rem[ry0:ry1, rx0:rx1])
            if ys_r.size > 0:
                orphans.append([
                    x0 + rx0 + int(xs_r.min()), y0 + ry0 + int(ys_r.min()),
                    x0 + rx0 + int(xs_r.max()) + 1, y0 + ry0 + int(ys_r.max()) + 1,
                ])
        if orphans:
            _absorb_nearby_orphans(content_u8, keep, orphans, g.shape[1], g.shape[0])

    if _violates_ink_conservation(
        g, sub, keep, bg_val=255, page_area=page_area, max_frac=0.025, min_total=1, origin=(x0, y0)
    ):
        return [box]

    # Guard against bypassing speech-bubble veto when a borderless inter-line white gap disconnects 8-CCs
    max_cc_gap = max(24, int(0.025 * max(g.shape[0], g.shape[1])))
    min_ov = max(16, int(round(0.035 * min(g.shape[0], g.shape[1]))))
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            a, c = keep[i], keep[j]
            x_ov0, x_ov1 = max(a[0], c[0]), min(a[2], c[2])
            if x_ov1 - x_ov0 >= min_ov:
                if 0 <= c[1] - a[3] <= max_cc_gap and cut_slices_speech_bubble(g, 0, a[3], c[1], x_ov0, x_ov1):
                    return [box]
                if 0 <= a[1] - c[3] <= max_cc_gap and cut_slices_speech_bubble(g, 0, c[3], a[1], x_ov0, x_ov1):
                    return [box]
            y_ov0, y_ov1 = max(a[1], c[1]), min(a[3], c[3])
            if y_ov1 - y_ov0 >= min_ov:
                if 0 <= c[0] - a[2] <= max_cc_gap and cut_slices_speech_bubble(g, 1, a[2], c[0], y_ov0, y_ov1):
                    return [box]
                if 0 <= a[0] - c[2] <= max_cc_gap and cut_slices_speech_bubble(g, 1, c[2], a[0], y_ov0, y_ov1):
                    return [box]

    return _order_boxes(keep, rtl=rtl, tol=max(6, int(round(0.012 * max(w, h)))))


def _dropped_ink_fraction(content_u8: np.ndarray, boxes: list[list[int]]) -> float:
    content_b = content_u8 != 0
    total = int(content_b.sum())
    if total < 400:
        return 0.0
    cov = np.zeros(content_b.shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        cov[y0:y1, x0:x1] = True
    return int((content_b & ~cov).sum()) / float(total)


def _max_solo_mag(boxes: list[list[int]], target_w: int, target_h: int, base_scale: float) -> float:
    return max(
        min(target_w / float(max(1, b[2] - b[0])), target_h / float(max(1, b[3] - b[1]))) / base_scale
        for b in boxes
    )


def _is_toc_or_sparse_title(g: np.ndarray, content_u8: np.ndarray, keep: list[list[int]], bg_val: int) -> bool:
    """Reject ruled Table of Contents / index pages and sparse unbordered minimalist title pages."""
    H, W = g.shape
    if len(keep) >= 7:
        toc_rows = sum(
            1
            for kb in keep
            if (kb[2] - kb[0]) >= 0.80 * W
            and (kb[3] - kb[1]) <= 0.16 * H
            and float((content_u8[kb[1] : kb[3], kb[0] : kb[2]] != 0).mean()) < 0.25
        )
        if toc_rows >= int(0.80 * len(keep)):
            return True

    if bg_val != 255:
        return False
    med_ink = float(np.median([float((content_u8[kb[1] : kb[3], kb[0] : kb[2]] != 0).mean()) for kb in keep]))
    if med_ink < 0.09:
        closed = sum(
            1
            for kb in keep
            if _box_has_horizontal_border(g, kb, min_frac=0.40) and _box_has_vertical_border(g, kb, min_frac=0.40)
        )
        if closed < 2:
            return True
    return (
        len(keep) <= 5
        and med_ink < 0.25
        and not any(_box_has_panel_border(g, kb, min_frac=0.40) for kb in keep)
    )


def _absorb_nearby_orphans(
    content_u8: np.ndarray, keep: list[list[int]], orphans: list[list[int]], W: int, H: int
) -> None:
    """Absorb nearby ink-bearing floating dialogue/narration boxes into their nearest kept panel."""
    if not orphans or H > W * WEBTOON_ASPECT_RATIO:
        return
    page_area = W * H
    max_dist = max(28, int(round(0.08 * min(W, H))))
    min_o_side = max(6, int(round(0.010 * min(W, H))))
    min_o_ink = max(80, int(round(0.00018 * page_area)))
    qualifying = [
        ob for ob in orphans
        if (ob[2] - ob[0]) >= min_o_side and (ob[3] - ob[1]) >= min_o_side
        and int((content_u8[ob[1] : ob[3], ob[0] : ob[2]] != 0).sum()) >= min_o_ink
    ]
    if not qualifying or len(qualifying) > 2 * len(keep):
        return
    remaining = list(qualifying)
    for _ in range(3):
        next_rem: list[list[int]] = []
        progressed = False
        scored: list[tuple[int, list[int], list[tuple[int, int]]]] = []
        for ob in remaining:
            cands = sorted(
                (dx * dx + dy * dy, idx_k)
                for idx_k, kb in enumerate(keep)
                if max(dx := max(0, max(ob[0] - kb[2], kb[0] - ob[2])), dy := max(0, max(ob[1] - kb[3], kb[1] - ob[3]))) <= max_dist
            )
            scored.append((cands[0][0] if cands else 10**12, ob, cands))
        for _, ob, cands in sorted(scored, key=lambda t: t[0]):
            ob_area = (ob[2] - ob[0]) * (ob[3] - ob[1])
            absorbed = False
            for _d2, idx_k in cands:
                kb = keep[idx_k]
                m = [min(kb[0], ob[0]), min(kb[1], ob[1]), max(kb[2], ob[2]), max(kb[3], ob[3])]
                if (m[2] - m[0]) * (m[3] - m[1]) > int(1.35 * (kb[2] - kb[0]) * (kb[3] - kb[1])) + 2 * ob_area:
                    continue
                if not any(
                    idx_j != idx_k
                    and max(0, min(m[2], jb[2]) - max(m[0], jb[0])) * max(0, min(m[3], jb[3]) - max(m[1], jb[1]))
                    > max(0, min(kb[2], jb[2]) - max(kb[0], jb[0])) * max(0, min(kb[3], jb[3]) - max(kb[1], jb[1]))
                    for idx_j, jb in enumerate(keep)
                ):
                    keep[idx_k], absorbed, progressed = m, True, True
                    break
            if not absorbed:
                next_rem.append(ob)
        if not progressed or not next_rem:
            break
        remaining = next_rem


def _validate_panel_set(
    g: np.ndarray, content_u8: np.ndarray, raw_boxes: list[list[int]], bg_val: int, rtl: bool, tol: int
) -> tuple[list[list[int]], int] | None:
    """Filter tiny slivers, reject TOC/sparse titles, absorb floating orphans, and enforce zero ink loss."""
    H, W = g.shape
    page_area = W * H
    min_side = max(18, min(W, H) * 0.055)
    keep: list[list[int]] = []
    orphans: list[list[int]] = []
    for b in raw_boxes:
        if min(b[2] - b[0], b[3] - b[1]) >= min_side and ((b[2] - b[0]) * (b[3] - b[1])) / float(page_area) >= 0.018:
            keep.append(list(b))
        else:
            orphans.append(list(b))
    if len(keep) < 2 or _is_toc_or_sparse_title(g, content_u8, keep, bg_val):
        return None
    _absorb_nearby_orphans(content_u8, keep, orphans, W, H)
    keep = [trim_box_detached_edge_slivers(g, content_u8, b) for b in keep]
    if _violates_ink_conservation(g, content_u8, keep, bg_val=bg_val, page_area=page_area, max_frac=0.022):
        return None
    return _order_boxes(keep, rtl=rtl, tol=tol), bg_val


def _subsplit_dark_column(
    g: np.ndarray, dark_u8: np.ndarray, box: list[int], rtl: bool, gh: int, gv: int
) -> list[list[int]]:
    """Sub-split a tall dark column enclosing stacked bright panels separated by black gutters."""
    H, W = g.shape
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    if not (bh > 0.68 * H and bw < 0.50 * W):
        return [box]
    sub = g[y0:y1, x0:x1]
    t = max(2, int(round(min(bw, bh) * 0.025)))
    if float((sample_border_ring(sub, inset=0, thickness=t) < 32).mean()) < 0.45:
        return [box]
    black_content_u8 = np.ascontiguousarray(g > 32, dtype=np.uint8)
    spec = _XYCutSpec(
        rtl=rtl, noise=0.008, gh=max(3, gh), gv=max(4, gv), min_piece=max(24, int(bh * 0.14)),
        max_depth=3, border_mode="none", veto_bubbles=True, dark_is_subset=False,
    )
    parts = _xycut_mask(g, black_content_u8, dark_u8, box, spec)
    if 2 <= len(parts) <= 5 and all((p[3] - p[1]) >= 0.12 * H for p in parts):
        bright = sum(1 for p in parts if float(g[p[1] : p[3], p[0] : p[2]].mean()) >= 75.0)
        rel_parts = [[p[0] - x0, p[1] - y0, p[2] - x0, p[3] - y0] for p in parts]
        if bright >= 2 and _dropped_ink_fraction(black_content_u8[y0:y1, x0:x1], rel_parts) <= 0.025:
            return parts
    return [box]


def _apply_dark_column_subsplits(
    g: np.ndarray, dark_u8: np.ndarray, boxes: list[list[int]], rtl: bool, gh: int, gv: int, tol: int
) -> list[list[int]]:
    expanded: list[list[int]] = []
    changed = False
    for b in boxes:
        sp = _subsplit_dark_column(g, dark_u8, b, rtl=rtl, gh=gh, gv=gv)
        if len(sp) > 1:
            changed = True
        expanded.extend(sp)
    return _order_boxes(expanded, rtl=rtl, tol=tol) if changed else boxes


def _run_three_pass(
    g: np.ndarray,
    content_u8: np.ndarray,
    dark_u8: np.ndarray,
    init_box: list[int],
    *,
    rtl: bool,
    gh: int,
    gv: int,
    min_piece: int,
    stop_w: int,
    stop_h: int,
    border_mode: str,
    allow_sfx_pass: bool = True,
    dark_is_subset: bool = True,
) -> list[list[int]]:
    """Run clean XY-cut (Pass 1), noise-tolerant refinement (Pass 2), and SFX / 8-CC split (Pass 3)."""
    H, W = g.shape
    page_area = W * H
    p1_spec = _XYCutSpec(
        rtl=rtl, noise=0.004, gh=gh, gv=gv, min_piece=min_piece, stop_w=stop_w, stop_h=stop_h,
        border_mode=border_mode, min_frac=0.33, veto_bubbles=True, dark_is_subset=dark_is_subset,
    )
    p2_spec = _XYCutSpec(
        rtl=rtl, noise=0.026, gh=max(2, gh), gv=max(2, gv - 1), min_piece=max(20, int(min(W, H) * 0.11)),
        stop_w=stop_w, stop_h=stop_h, max_depth=3, border_mode=border_mode, min_frac=0.36,
        veto_bubbles=True, dark_is_subset=dark_is_subset,
    )
    p3_spec = _XYCutSpec(
        rtl=rtl, noise=0.11, gh=max(3, gh), gv=max(3, gv), min_piece=max(min_piece, int(min(W, H) * 0.13)),
        stop_w=stop_w, stop_h=stop_h, max_depth=3, border_mode="both", min_frac=0.52,
        veto_bubbles=True, veto_wide_bridge=True, dark_is_subset=dark_is_subset,
    )
    p3_sub_spec = _XYCutSpec(
        rtl=rtl, noise=0.024, gh=max(2, gh), gv=max(2, gv), min_piece=max(20, int(min(W, H) * 0.11)),
        stop_w=stop_w, stop_h=stop_h, max_depth=3, border_mode=border_mode, min_frac=0.36,
        veto_bubbles=True, dark_is_subset=dark_is_subset,
    )

    boxes = _xycut_mask(g, content_u8, dark_u8, init_box, p1_spec)
    refined: list[list[int]] = []
    for b in boxes:
        bw, bh = b[2] - b[0], b[3] - b[1]
        is_big = (bw * bh) / float(page_area) > 0.32
        is_wide_strip = (bw > 0.72 * W) and (0.09 * H <= bh < 0.38 * H)
        if is_big or is_wide_strip:
            parts = _xycut_mask(g, content_u8, dark_u8, b, p2_spec)
            if 2 <= len(parts) <= 6 and all((p[2] - p[0]) * (p[3] - p[1]) >= 0.07 * bw * bh for p in parts):
                refined.extend(parts)
                continue
        refined.append(b)

    final_boxes: list[list[int]] = []
    for b in refined:
        bw, bh = b[2] - b[0], b[3] - b[1]
        area_frac = (bw * bh) / float(page_area)
        if allow_sfx_pass and area_frac > 0.44:
            parts = _xycut_mask(g, content_u8, dark_u8, b, p3_spec)
            if 2 <= len(parts) <= 6 and all((p[2] - p[0]) * (p[3] - p[1]) >= 0.08 * bw * bh for p in parts):
                for sp in parts:
                    sub_p = _xycut_mask(g, content_u8, dark_u8, sp, p3_sub_spec)
                    sp_area = (sp[2] - sp[0]) * (sp[3] - sp[1])
                    if 2 <= len(sub_p) <= 4 and all((q[2] - q[0]) * (q[3] - q[1]) >= 0.08 * sp_area for q in sub_p):
                        final_boxes.extend(sub_p)
                    else:
                        final_boxes.append(sp)
                continue

        if area_frac > 0.48:
            cc_parts = _cc_split_box(g, content_u8, b, page_area, rtl=rtl)
            if len(cc_parts) >= 2:
                final_boxes.extend(cc_parts)
                continue

        final_boxes.append(b)
    return final_boxes


def _try_black_gutter(
    g: np.ndarray, dark_u8: np.ndarray, inner: list[int] | None, perim: np.ndarray | None,
    outer_ring: np.ndarray | None, sub_inner: np.ndarray | None, *,
    is_dark_canvas: bool, rtl: bool, gh: int, gv: int, min_piece: int, stop_w: int, stop_h: int, tol: int,
) -> tuple[list[list[int]], int] | None:
    """Detect bright manga panels framed by solid black flashback gutters."""
    if inner is None or perim is None or outer_ring is None or sub_inner is None:
        return None
    H, W = g.shape
    page_area = W * H
    ix0, iy0, ix1, iy1 = inner
    perim_dark_vals = perim[perim < 52]
    perim_dark = float(perim_dark_vals.size) / float(max(1, perim.size))
    outer_dark_vals = outer_ring[outer_ring < 52]
    outer_dark = float(outer_dark_vals.size) / float(max(1, outer_ring.size))
    eff_dark = max(perim_dark, outer_dark if is_dark_canvas else 0.0)
    if eff_dark < 0.25 or float((sub_inner > 55).mean()) < 0.14:
        return None

    med_src = outer_dark_vals if (is_dark_canvas and outer_dark_vals.size > 0) else perim_dark_vals
    black_thr = max(28, min(52, int(round(float(np.median(med_src)))) + 20))
    black_content_u8 = np.ascontiguousarray(g > black_thr, dtype=np.uint8)
    black_passes = [(0.008, max(3, gh), max(4, gv))]
    if eff_dark >= 0.42:
        black_passes.append((0.042, max(6, gh), max(6, gv)))

    for b_noise, b_gh, b_gv in black_passes:
        spec = _XYCutSpec(
            rtl=rtl, noise=b_noise, gh=b_gh, gv=b_gv, min_piece=max(min_piece, int(min(W, H) * 0.11)),
            stop_w=stop_w, stop_h=stop_h, border_mode="none", veto_bubbles=True,
            dark_is_subset=False, min_child_bright=0.25,
        )
        dboxes = _xycut_mask(g, black_content_u8, dark_u8, inner, spec)
        dkeep = [
            b for b in dboxes
            if min(b[2] - b[0], b[3] - b[1]) >= max(24, min(W, H) * 0.08)
            and ((b[2] - b[0]) * (b[3] - b[1])) / float(page_area) >= 0.03
        ]
        if len(dkeep) >= 2:
            # Require genuine filled bright panels (>=55% non-black interior), rejecting white-on-black title pages
            bright_panels = sum(
                1 for b in dkeep
                if float(g[b[1] : b[3], b[0] : b[2]].mean()) >= 95.0
                and float((g[b[1] : b[3], b[0] : b[2]] > max(35, black_thr + 5)).mean()) >= 0.55
            )
            rel_dkeep = [[b[0] - ix0, b[1] - iy0, b[2] - ix0, b[3] - iy0] for b in dkeep]
            if bright_panels >= 2 and _dropped_ink_fraction(black_content_u8[iy0:iy1, ix0:ix1], rel_dkeep) <= 0.028:
                return _order_boxes(dkeep, rtl=rtl, tol=tol), 0
    return None


def _try_gray_gutter(
    g: np.ndarray, dark_u8: np.ndarray, inner: list[int] | None, perim: np.ndarray | None,
    outer_ring: np.ndarray | None, *, rtl: bool, gh: int, gv: int, min_piece: int, stop_w: int, stop_h: int, tol: int,
) -> tuple[list[list[int]], int] | None:
    """Detect perimeter-verified flat-gray flashback gutter pages."""
    if inner is None or perim is None or outer_ring is None:
        return None
    outer_mid = outer_ring[(outer_ring >= 110) & (outer_ring <= 215)]
    perim_mid = perim[(perim >= 110) & (perim <= 215)]
    if outer_mid.size < 0.35 * outer_ring.size or perim_mid.size < 0.30 * perim.size:
        return None
    gtone = int(round(float(np.median(outer_mid))))
    if float((np.abs(outer_ring.astype(np.int16) - gtone) <= 22).mean()) < 0.62 or float(outer_mid.std()) > 20.0:
        return None
    gray_gutter = (np.abs(g.astype(np.int16) - gtone) <= 24) | (g >= 242)
    gray_content_u8 = np.ascontiguousarray(~gray_gutter, dtype=np.uint8)
    if float(gray_content_u8.mean()) < 0.12:
        return None
    gboxes = _run_three_pass(
        g, gray_content_u8, dark_u8, inner,
        rtl=rtl, gh=gh, gv=gv, min_piece=min_piece, stop_w=stop_w, stop_h=stop_h,
        border_mode="either", allow_sfx_pass=False, dark_is_subset=False,
    )
    gres = _validate_panel_set(g, gray_content_u8, gboxes, 255, rtl=rtl, tol=tol)
    if gres is not None and _dropped_ink_fraction(np.ascontiguousarray(g < CRISP_INK_THR, dtype=np.uint8), gres[0]) <= 0.022:
        return gres
    return None


def detect_panels(
    gray: Image.Image | np.ndarray,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
) -> tuple[list[list[int]], int]:
    """Detect ordered manga/comic panels; returns `(boxes, canvas_bg_gray)`."""
    g = gray if (isinstance(gray, np.ndarray) and gray.dtype == np.uint8) else np.asarray(gray, dtype=np.uint8)
    H, W = g.shape
    if W < 64 or H < 64:
        return [[0, 0, W, H]], infer_canvas_bg(g)

    gh = max(2, int(round(H * 0.0025)))
    gv = max(3, int(round(W * 0.0035)))
    min_piece = max(18, int(round(min(W, H) * 0.10)))
    stop_w = int(W * 0.60)
    stop_h = int(H * 0.36)
    tol = max(6, int(round(0.012 * max(W, H))))
    dark_u8 = np.ascontiguousarray(g < DARK_BORDER_THR, dtype=np.uint8)
    base_scale = min(target_w / float(W), target_h / float(H))

    # Lazily compute inner bounds & perimeter rings ONLY when dark/gray gutter fallback is needed
    inner_cache: list[tuple[list[int] | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]] = []

    def _get_inner_rings() -> tuple[list[int] | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        if not inner_cache:
            inn = _trim_box_u8(np.ascontiguousarray(g < 230, dtype=np.uint8), [0, 0, W, H])
            if inn is None:
                inner_cache.append((None, None, None, None))
            else:
                ix0, iy0, ix1, iy1 = inn
                sub_in = g[iy0:iy1, ix0:ix1]
                t_p = max(3, int(round(min(ix1 - ix0, iy1 - iy0) * 0.018)))
                outer_t = max(2, int(round(2 * max(0.45, max(H, W) / REF_PAGE_DIM))))
                inner_cache.append((inn, sample_border_ring(sub_in, 0, t_p), sample_border_ring(sub_in, 0, outer_t), sub_in))
        return inner_cache[0]

    is_dark_canvas = infer_canvas_bg(g) == 0

    # --- 1) DARK-CANVAS BLACK-GUTTER PRIORITY (with seamless fallback to WHITE-GUTTER!) ---
    if is_dark_canvas:
        inner, perim, outer_ring, sub_inner = _get_inner_rings()
        dark_first = _try_black_gutter(
            g, dark_u8, inner, perim, outer_ring, sub_inner,
            is_dark_canvas=True, rtl=rtl, gh=gh, gv=gv, min_piece=min_piece, stop_w=stop_w, stop_h=stop_h, tol=tol,
        )
        if dark_first is not None:
            return dark_first

    # --- 2) WHITE-GUTTER PAGES ---
    white_res: tuple[list[list[int]], int] | None = None
    white_content_u8 = np.ascontiguousarray(g < WHITE_GUTTER_THR, dtype=np.uint8)
    # Clear detached 1..edge_px scanner/spine edge lines on ALL white-gutter pages (prevents
    # edge slivers adjacent to full-bleed panels from trapping empty right/left margins in boxes!)
    _strip_scanner_edge_lines(white_content_u8, inplace=True)
    if float(white_content_u8.mean()) >= 0.030:
        wboxes = _run_three_pass(
            g, white_content_u8, dark_u8, [0, 0, W, H],
            rtl=rtl, gh=gh, gv=gv, min_piece=min_piece, stop_w=stop_w, stop_h=stop_h,
            border_mode="either", allow_sfx_pass=True, dark_is_subset=True,
        )
        white_res = _validate_panel_set(g, white_content_u8, wboxes, 255, rtl=rtl, tol=tol)
        if white_res is not None:
            white_res = (_apply_dark_column_subsplits(g, dark_u8, white_res[0], rtl, gh, gv, tol), white_res[1])

    if white_res is not None and len(white_res[0]) >= 3 and _max_solo_mag(white_res[0], target_w, target_h, base_scale) > 1.25:
        return white_res

    # --- 3) BLACK-GUTTER (non-dark outer border) & GRAY-GUTTER FLASHBACK PAGES ---
    inner, perim, outer_ring, sub_inner = _get_inner_rings()
    if white_res is None and not is_dark_canvas:
        dark_res = _try_black_gutter(
            g, dark_u8, inner, perim, outer_ring, sub_inner,
            is_dark_canvas=False, rtl=rtl, gh=gh, gv=gv, min_piece=min_piece, stop_w=stop_w, stop_h=stop_h, tol=tol,
        )
        if dark_res is not None:
            return dark_res

    gres = _try_gray_gutter(
        g, dark_u8, inner, perim, outer_ring,
        rtl=rtl, gh=gh, gv=gv, min_piece=min_piece, stop_w=stop_w, stop_h=stop_h, tol=tol,
    )
    if gres is not None and (
        white_res is None
        or (
            len(gres[0]) > len(white_res[0])
            and _max_solo_mag(gres[0], target_w, target_h, base_scale)
            > _max_solo_mag(white_res[0], target_w, target_h, base_scale) + 0.15
        )
    ):
        return gres

    if white_res is not None:
        return white_res

    if H > W * WEBTOON_ASPECT_RATIO:
        bg_w = infer_canvas_bg(g)
        return _suri_vertical_strips(W, H, tw=target_w, th=target_h, g=g, bg_val=bg_w), bg_w
    return [[0, 0, W, H]], infer_canvas_bg(g)


def detect_panel_regions(
    gray: Image.Image | np.ndarray,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    *,
    diagonal_panels: bool = True,
    split_wide_panels: bool = False,
) -> tuple[list[PanelRegion], int]:
    """Detect ordered manga/comic panels with optional diagonal polygon masks & wide-panel sub-splits."""
    g = gray if (isinstance(gray, np.ndarray) and gray.dtype == np.uint8) else np.asarray(gray, dtype=np.uint8)
    boxes, bg_val = detect_panels(g, rtl=rtl, target_w=target_w, target_h=target_h)
    H, W = g.shape
    page_area = W * H

    regions: list[PanelRegion] = []
    for b in boxes:
        bt = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
        if diagonal_panels and W >= 80 and H >= 80 and H <= W * WEBTOON_ASPECT_RATIO:
            if ((bt[2] - bt[0]) * (bt[3] - bt[1])) / float(max(1, page_area)) >= 0.34:
                init_poly = [(float(bt[0]), float(bt[1])), (float(bt[2]), float(bt[1])), (float(bt[2]), float(bt[3])), (float(bt[0]), float(bt[3]))]
                regions.extend(split_diagonal_region(g, bt, init_poly, bg_val, page_area, rtl=rtl))
                continue
        regions.append(PanelRegion(box=bt))
    if len(regions) >= 2:
        regions = reattribute_gutter_footnotes(g, apply_overlap_exclusion_masks(g, regions, bg_val), bg_val)
    if split_wide_panels and W >= 160 and H >= 90:
        regions = [
            sub for reg in regions
            for sub in subsplit_wide_panoramic_region(g, reg, bg_val=bg_val, rtl=rtl, target_w=target_w, target_h=target_h)
        ]
    return regions, bg_val
