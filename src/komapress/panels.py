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

from dataclasses import dataclass

import numpy as np
from PIL import Image

from komapress._diagonal import split_diagonal_region, subsplit_wide_panoramic_region
from komapress._native import box_project_u8, cc_find_bboxes_subbox_ds
from komapress.config import DEFAULT_HEIGHT, DEFAULT_WIDTH

WHITE_GUTTER_THR = 205


@dataclass(frozen=True, slots=True)
class PanelRegion:
    """Detected panel bounding box plus optional polygon clip mask (for slanted/diagonal gutters)."""

    box: tuple[int, int, int, int]
    polygon: tuple[tuple[int, int], ...] | None = None


def infer_canvas_bg(g: np.ndarray) -> int:
    """Infer optimal letterbox/pillarbox canvas background (0 for dark bleed, 255 for bright/paper).

    Samples an inset perimeter ring when the image is large enough so 1px white scan artifacts on
    dark full-bleed pages do not force bright white pillarboxes.
    """
    if g.size == 0:
        return 255
    H, W = g.shape
    if H >= 24 and W >= 24:
        m = min(6, max(2, min(H, W) // 80))
        border = np.concatenate([
            g[m : m + 2, m : W - m].ravel(),
            g[H - m - 2 : H - m, m : W - m].ravel(),
            g[m : H - m, m : m + 2].ravel(),
            g[m : H - m, W - m - 2 : W - m].ravel(),
        ])
    else:
        border = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]])
    return 0 if float(np.median(border)) < 40.0 else 255


def _suri_vertical_strips(w: int, h: int, tw: int = DEFAULT_WIDTH, th: int = DEFAULT_HEIGHT) -> list[list[int]]:
    """Evenly-overlapped vertical bands sized to target aspect ratio for ultra-tall webtoons."""
    band = max(1, (th * w) // max(1, tw))
    if band >= h:
        return [[0, 0, w, h]]
    n = (h + band - 1) // band
    if n <= 1:
        return [[0, 0, w, h]]
    out: list[list[int]] = []
    for i in range(n):
        y0 = (i * (h - band)) // (n - 1)
        out.append([0, y0, w, min(h, y0 + band)])
    return out


def _trim_box_u8(content_u8: np.ndarray, box: list[int]) -> list[int] | None:
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return None
    tbox, _, _, _, _ = box_project_u8(content_u8, None, x0, y0, x1, y1)
    return tbox


def _find_runs(blank: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Vectorized run-length finder returning half-open (start, end) spans of True with len >= min_len."""
    n = blank.size
    if n < min_len or not blank.any():
        return []
    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = blank
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts = edges[0::2]
    ends = edges[1::2]
    keep = (ends - starts) >= min_len
    if not keep.any():
        return []
    return [(int(s), int(e)) for s, e in zip(starts[keep], ends[keep], strict=True)]


def _max_bridged_run(line_bool: np.ndarray) -> int:
    """Longest contiguous True run in a 1D mask after bridging 1px ink anti-aliasing gaps."""
    n = line_bool.size
    if n == 0 or not line_bool.any():
        return 0
    if n >= 3:
        # Bridge single-pixel gaps (T F T -> T T T) without joining distinct letters in prose text
        bridged = line_bool.copy()
        bridged[1:-1] |= line_bool[:-2] & line_bool[2:]
    else:
        bridged = line_bool
    padded = np.empty(n + 2, dtype=np.bool_)
    padded[0] = False
    padded[1:-1] = bridged
    padded[-1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    if edges.size < 2:
        return 0
    return int((edges[1::2] - edges[0::2]).max())


def _line_is_continuous_border(line_bool: np.ndarray, min_frac: float) -> bool:
    """Distinguish a genuine straight comic panel frame from a horizontal line of dense prose text."""
    L = line_bool.size
    if L < 16:
        return False
    if float(line_bool.mean()) < min_frac:
        return False
    # Prose lines have 40-120 ink<->white transitions and tiny max dark runs (<15px);
    # real panel borders (even broken by speech bubbles) have long continuous straight segments!
    max_run = _max_bridged_run(line_bool)
    min_run = max(20, int(0.16 * L))
    if max_run >= min_run:
        return True
    trans = int((line_bool[1:] != line_bool[:-1]).sum())
    return trans <= max(12, int(0.025 * L))


def _has_border_line_near(
    counts: np.ndarray,
    length_other: int,
    pos: int,
    band: int = 12,
    min_frac: float = 0.35,
    dark_strip: np.ndarray | None = None,
) -> bool:
    """Check if a genuine continuous straight panel frame exists within `band` px of `pos`."""
    n = len(counts)
    lo = max(0, pos - band)
    hi = min(n, pos + band + 1)
    if hi <= lo:
        return False
    sub_c = counts[lo:hi]
    if float(sub_c.max()) < min_frac * length_other:
        return False
    if dark_strip is None:
        return True
    # Verify at least one qualifying row/col in the band is a continuous stroke (rejects prose text!)
    thr = min_frac * length_other
    cand_idxs = np.flatnonzero(sub_c >= thr)
    for idx in cand_idxs:
        if _line_is_continuous_border(dark_strip[lo + int(idx)] != 0, min_frac):
            return True
    return False


def _cut_slices_speech_bubble(
    g: np.ndarray, axis: int, s: int, e: int, a0: int, a1: int, veto_wide_bridge: bool = False
) -> bool:
    """Localized sliding-window veto across a candidate cut band [s, e).

    Catches:
    1) Direct letter stroke hits inside white speech bubbles
    2) Between-word / between-line cuts inside outlined OR borderless floating white speech bubbles
    3) Symmetric dark-background white-text bubbles (checked strictly inside `in_cut`)
    4) Wide continuous shaded foreground objects (e.g. character heads) bridging Pass-3 cuts
    """
    H, W = g.shape
    span = a1 - a0
    if span < 20:
        return False

    dpi_scale = max(1.0, max(H, W) / 1450.0)
    flank_d = max(22, int(round(20 * dpi_scale)))
    pad_d = flank_d + 2
    if axis == 0:
        r0 = max(0, s - pad_d)
        r1 = min(H, e + pad_d)
        patch = g[r0:r1, a0:a1]
        bs = s - r0
        be = e - r0
    else:
        c0 = max(0, s - pad_d)
        c1 = min(W, e + pad_d)
        patch = g[a0:a1, c0:c1].T
        bs = s - c0
        be = e - c0

    depth, L = patch.shape
    b0 = max(0, bs - 1)
    b1 = min(depth, be + 1)
    if b1 <= b0:
        return False

    band = patch[b0:b1, :]
    in_cut = patch[max(0, bs) : min(depth, max(bs + 1, be)), :]
    dark_cols = (in_cut < 175).any(axis=0)

    # Mode 2b: Borderless floating white speech bubble sliced cleanly between two lines of text
    # (0 dark pixels inside `in_cut`, bright white paper on both sides with aligned text strokes
    # and NO continuous dark panel border separating them!)
    if not dark_cols.any():
        max_gap = max(36, int(0.025 * max(H, W)))
        if (be - bs) > max_gap:
            return False
        sa_all = patch[max(0, bs - flank_d) : max(1, bs), :]
        sb_all = patch[min(depth - 1, be) : min(depth, be + flank_d), :]
        if sa_all.size == 0 or sb_all.size == 0:
            return False
        both_dark = (sa_all < 150).any(axis=0) & (sb_all < 150).any(axis=0)
        if not both_dark.any():
            return False
        bxs = np.flatnonzero(both_dark)
        b_clusters: list[tuple[int, int]] = []
        merge_gap = max(16, int(round(14 * dpi_scale)))
        cs, ce = int(bxs[0]), int(bxs[0])
        for x in bxs[1:]:
            xi = int(x)
            if xi - ce <= merge_gap:
                ce = xi
            else:
                b_clusters.append((cs, ce + 1))
                cs, ce = xi, xi
        b_clusters.append((cs, ce + 1))
        min_t = max(0.015, 0.04 / dpi_scale)
        for cx0, cx1 in b_clusters:
            cw = cx1 - cx0
            if not (24 <= cw <= max(340, int(0.60 * L))):
                continue
            sa = sa_all[:, cx0:cx1]
            sb = sb_all[:, cx0:cx1]
            # Bordered panel edges right at bs-1 or be have a continuous straight dark line -> NOT a bubble!
            edge_a = patch[max(0, bs - 3) : max(1, bs), cx0:cx1] < 155
            edge_b = patch[min(depth - 1, be) : min(depth, be + 3), cx0:cx1] < 155
            has_border_a = any(_line_is_continuous_border(edge_a[r], 0.50) for r in range(edge_a.shape[0]))
            has_border_b = any(_line_is_continuous_border(edge_b[r], 0.50) for r in range(edge_b.shape[0]))
            if has_border_a or has_border_b:
                continue
            swa, swb = float((sa >= 232).mean()), float((sb >= 232).mean())
            sda, sdb = float((sa < 150).mean()), float((sb < 150).mean())
            if swa >= 0.45 and swb >= 0.45 and 0.04 <= sda <= 0.52 and 0.04 <= sdb <= 0.52:
                ta = float(((sa[:, 1:] < 155) != (sa[:, :-1] < 155)).mean())
                tb = float(((sb[:, 1:] < 155) != (sb[:, :-1] < 155)).mean())
                if ta >= min_t and tb >= min_t:
                    return True
        return False

    xs = np.flatnonzero(dark_cols)
    clusters: list[tuple[int, int]] = []
    cs, ce = int(xs[0]), int(xs[0])
    for x in xs[1:]:
        xi = int(x)
        if xi - ce <= 18:
            ce = xi
        else:
            clusters.append((cs, ce + 1))
            cs, ce = xi, xi
    clusters.append((cs, ce + 1))

    for idx_c, (x0, x1) in enumerate(clusters):
        cw = x1 - x0
        lx0, lx1 = max(0, x0 - 16), min(L, x1 + 16)
        side_a = patch[max(0, bs - 20) : max(1, bs), lx0:lx1]
        side_b = patch[min(depth - 1, be) : min(depth, be + 20), lx0:lx1]
        if side_a.size == 0 or side_b.size == 0:
            continue

        # Pass-3 foreground face/body bridge protection
        if veto_wide_bridge and cw >= max(56, int(0.085 * L)):
            bridge_a = patch[max(0, bs - 8) : max(1, bs), x0:x1]
            bridge_b = patch[min(depth - 1, be) : min(depth, be + 8), x0:x1]
            if bridge_a.size > 0 and bridge_b.size > 0:
                if float((bridge_a < 185).mean()) >= 0.35 and float((bridge_b < 185).mean()) >= 0.35:
                    return True

        sub_band = band[:, lx0:lx1]
        if sub_band.shape[1] >= 2:
            dark_tr = ((sub_band[:, 1:] < 165) != (sub_band[:, :-1] < 165)).sum(axis=1)
            max_trans = int(dark_tr.max()) if dark_tr.size else 0
        else:
            max_trans = 0

        # Dark-background white-text transitions checked strictly inside `in_cut`
        sub_cut = in_cut[:, lx0:lx1]
        if sub_cut.shape[1] >= 2 and (sub_cut > 195).any():
            bright_tr = ((sub_cut[:, 1:] > 195) != (sub_cut[:, :-1] > 195)).sum(axis=1)
            max_bright_trans = int(bright_tr.max()) if bright_tr.size else 0
        else:
            max_bright_trans = 0

        wa = float((side_a >= 232).mean())
        wb = float((side_b >= 232).mean())
        da = float((side_a < 150).mean())
        db = float((side_b < 150).mean())
        dark_bg_a = float((side_a <= 38).mean())
        dark_bg_b = float((side_b <= 38).mean())

        # Mode 1: Direct text stroke hit inside a white speech bubble
        if max_trans >= 4 and wa >= 0.42 and wb >= 0.42 and da >= 0.03 and db >= 0.03:
            return True

        # Mode 1b: Single crossing stroke with rich white-bubble text on both sides
        if cw <= 140 and wa >= 0.50 and wb >= 0.50 and 0.05 <= da <= 0.50 and 0.05 <= db <= 0.50:
            ta = float(((side_a[:, 1:] < 155) != (side_a[:, :-1] < 155)).mean())
            tb = float(((side_b[:, 1:] < 155) != (side_b[:, :-1] < 155)).mean())
            if ta >= 0.035 and tb >= 0.035:
                return True

        # Mode 1c: Symmetric dark-background white-text speech bubble veto
        if max_bright_trans >= 4 and dark_bg_a >= 0.42 and dark_bg_b >= 0.42 and wa >= 0.03 and wb >= 0.03:
            return True

        # Mode 2: Between-word / between-line cut inside an enclosed white bubble or narration box
        # (Scale-invariant upper bound handles tall vertical Japanese speech bubbles & high-DPI scans!)
        if idx_c + 1 < len(clusters):
            nx0, _nx1 = clusters[idx_c + 1]
            gap_w = nx0 - x1
            if 22 <= gap_w <= max(340, int(0.60 * L)):
                mid_white = float((in_cut[:, x1:nx0] >= 232).mean())
                if mid_white >= 0.90:
                    sa = patch[max(0, bs - 22) : max(1, bs), x1:nx0]
                    sb = patch[min(depth - 1, be) : min(depth, be + 22), x1:nx0]
                    if sa.size > 0 and sb.size > 0:
                        swa, swb = float((sa >= 232).mean()), float((sb >= 232).mean())
                        sda, sdb = float((sa < 150).mean()), float((sb < 150).mean())
                        if swa >= 0.45 and swb >= 0.45 and sda >= 0.035 and sdb >= 0.035:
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
) -> list[tuple[int, int]] | None:
    """Turn gutter runs into piece bounds with zero ink deletion on non-empty cuts."""
    b: list[tuple[int, int]] = []
    prev = 0
    for s, e in cuts:
        if s - prev >= min_piece and length - e >= min_piece:
            if border_mode != "none" and counts is not None:
                left_b = _has_border_line_near(
                    counts, other_len, max(0, s - 1), band=12, min_frac=min_frac, dark_strip=dark_strip
                )
                right_b = _has_border_line_near(
                    counts, other_len, min(length - 1, e), band=12, min_frac=min_frac, dark_strip=dark_strip
                )
                if border_mode == "either" and not (left_b or right_b):
                    continue
                if border_mode == "both" and not (left_b and right_b):
                    continue
            if veto_fn is not None and veto_fn(s, e):
                continue

            has_ink = ink_profile is not None and int(ink_profile[s:e].sum()) > 0
            if has_ink and e > s:
                mid = s + int(np.argmin(ink_profile[s:e]))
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
    if x1 - x0 < 20 or y1 - y0 < 20:
        return False
    pad = 4
    top_band = g[max(0, y0 - pad) : min(H, y0 + pad + 1), x0:x1] < 155
    for r in range(top_band.shape[0]):
        if _line_is_continuous_border(top_band[r], min_frac):
            return True
    bot_band = g[max(0, y1 - pad - 1) : min(H, y1 + pad), x0:x1] < 155
    for r in range(bot_band.shape[0]):
        if _line_is_continuous_border(bot_band[r], min_frac):
            return True
    return False


def _box_has_panel_border(g: np.ndarray, b: list[int], min_frac: float = 0.40) -> bool:
    """Verify a CC-detected box has at least one genuine continuous straight dark panel frame edge."""
    H, W = g.shape
    x0, y0, x1, y1 = b
    if x1 - x0 < 20 or y1 - y0 < 20:
        return False
    if _box_has_horizontal_border(g, b, min_frac=min_frac):
        return True
    pad = 4
    left_band = (g[y0:y1, max(0, x0 - pad) : min(W, x0 + pad + 1)] < 155).T
    for c in range(left_band.shape[0]):
        if _line_is_continuous_border(left_band[c], min_frac):
            return True
    right_band = (g[y0:y1, max(0, x1 - pad - 1) : min(W, x1 + pad)] < 155).T
    for c in range(right_band.shape[0]):
        if _line_is_continuous_border(right_band[c], min_frac):
            return True
    return False


def _xycut_mask(
    g: np.ndarray,
    content_u8: np.ndarray,
    dark_u8: np.ndarray,
    box: list[int],
    rtl: bool = True,
    noise: float = 0.004,
    gh: int = 3,
    gv: int = 4,
    min_piece: int = 60,
    stop_w: int = 0,
    stop_h: int = 0,
    max_depth: int = 6,
    depth: int = 0,
    border_mode: str = "either",
    min_frac: float = 0.35,
    veto_bubbles: bool = True,
    veto_wide_bridge: bool = False,
    dark_is_subset: bool = True,
) -> list[list[int]]:
    bx0, by0, bx1, by1 = box
    if bx1 <= bx0 or by1 <= by0:
        return []

    need_dark = border_mode != "none"
    t, rs_raw, cs_raw, drs_raw, dcs_raw = box_project_u8(
        content_u8, dark_u8 if need_dark else None, bx0, by0, bx1, by1
    )
    if t is None:
        return []

    x0, y0, x1, y1 = t
    w, h = x1 - x0, y1 - y0
    if depth >= max_depth:
        return [t]
    if stop_w > 0 and stop_h > 0 and w <= stop_w and h <= stop_h:
        return [t]

    if t == box:
        rs, cs, drs, dcs = rs_raw, cs_raw, drs_raw, dcs_raw
    elif not need_dark or dark_is_subset:
        rs = rs_raw[y0 - by0 : y1 - by0]
        cs = cs_raw[x0 - bx0 : x1 - bx0]
        drs = drs_raw[y0 - by0 : y1 - by0] if drs_raw is not None else None
        dcs = dcs_raw[x0 - bx0 : x1 - bx0] if dcs_raw is not None else None
    else:
        _, rs, cs, drs, dcs = box_project_u8(content_u8, dark_u8, x0, y0, x1, y1)

    dark_sub = dark_u8[y0:y1, x0:x1] if need_dark else None

    r_veto = (
        (lambda s, e: _cut_slices_speech_bubble(g, 0, y0 + s, y0 + e, x0, x1, veto_wide_bridge=veto_wide_bridge))
        if veto_bubbles
        else None
    )
    blank_r = rs <= noise * w
    bs = _bounds_from_cuts(
        _find_runs(blank_r, gh), h, min_piece,
        ink_profile=rs, counts=drs, other_len=w, border_mode=border_mode, min_frac=min_frac,
        veto_fn=r_veto, dark_strip=dark_sub,
    )
    if bs:
        res: list[list[int]] = []
        for a, b in bs:
            if b - a > 0:
                res.extend(
                    _xycut_mask(
                        g, content_u8, dark_u8, [x0, y0 + a, x1, y0 + b], rtl, noise, gh, gv, min_piece,
                        stop_w, stop_h, max_depth, depth + 1, border_mode, min_frac,
                        veto_bubbles, veto_wide_bridge, dark_is_subset,
                    )
                )
        return res

    c_veto = (
        (lambda s, e: _cut_slices_speech_bubble(g, 1, x0 + s, x0 + e, y0, y1, veto_wide_bridge=veto_wide_bridge))
        if veto_bubbles
        else None
    )
    blank_c = cs <= noise * h
    bs = _bounds_from_cuts(
        _find_runs(blank_c, gv), w, min_piece,
        ink_profile=cs, counts=dcs, other_len=h, border_mode=border_mode, min_frac=min_frac,
        veto_fn=c_veto, dark_strip=(dark_sub.T if dark_sub is not None else None),
    )
    if bs:
        # Guard against shredding unframed giant cover/chapter logo banners (e.g. "C H A P T E R  1")
        # into isolated letter chunks while STILL splitting framed 3- and 4-panel horizontal rows!
        img_h, img_w = g.shape
        if h < 0.26 * img_h and w > 0.65 * img_w and border_mode != "none":
            h_bordered = sum(
                1 for a, b in bs
                if b - a > 0 and _box_has_horizontal_border(g, [x0 + a, y0, x0 + b, y1], min_frac=0.50)
            )
            if h_bordered < max(2, len(bs) - 1):
                bs = None
    if bs:
        if rtl:
            bs = list(reversed(bs))
        res = []
        for a, b in bs:
            if b - a > 0:
                res.extend(
                    _xycut_mask(
                        g, content_u8, dark_u8, [x0 + a, y0, x0 + b, y1], rtl, noise, gh, gv, min_piece,
                        stop_w, stop_h, max_depth, depth + 1, border_mode, min_frac,
                        veto_bubbles, veto_wide_bridge, dark_is_subset,
                    )
                )
        return res

    return [t]


def _cc_split_box(
    g: np.ndarray, content_u8: np.ndarray, box: list[int], page_area: int, rtl: bool = True
) -> list[list[int]]:
    """C-accelerated 8-connected component panel splitter for wavy/diagonal/staggered clusters."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 180 or h < 180:
        return [box]

    sub = content_u8[y0:y1, x0:x1]
    # Fast early-exit for solid full-bleed art (no white gutters possible above 96% ink density)
    if float(sub.mean()) > 0.96:
        return [box]

    step = 3
    min_side_ds = max(12, int(min(w, h) * 0.14) // step)
    min_area_ds = max(100, int((0.04 * page_area) / (step * step)))
    raw_cand = cc_find_bboxes_subbox_ds(
        content_u8, x0, y0, x1, y1, step, min_side_ds, min_area_ds, max_boxes=32
    )
    if len(raw_cand) < 2 or len(raw_cand) > 12:
        return [box]

    min_side = max(45, int(min(w, h) * 0.14))
    cand = [
        b for b in raw_cand
        if min(b[2] - b[0], b[3] - b[1]) >= min_side
        and ((b[2] - b[0]) * (b[3] - b[1])) >= 0.04 * page_area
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
    if len(keep) < 2:
        return [box]

    bordered = sum(1 for kb in keep if _box_has_panel_border(g, kb, min_frac=0.40))
    if bordered < 2:
        return [box]

    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            a, c = keep[i], keep[j]
            iw = max(0, min(a[2], c[2]) - max(a[0], c[0]))
            ih = max(0, min(a[3], c[3]) - max(a[1], c[1]))
            ov = iw * ih
            min_a = min((a[2] - a[0]) * (a[3] - a[1]), (c[2] - c[0]) * (c[3] - c[1]))
            if ov > 0.15 * min_a:
                return [box]

    # Verify zero-ink-loss inside this box
    sub_cov = np.zeros((h, w), dtype=bool)
    for bx0, by0, bx1, by1 in keep:
        sub_cov[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0] = True
    sub_b = sub != 0
    tot_ink = int(sub_b.sum())
    if tot_ink > 0 and int((sub_b & ~sub_cov).sum()) / float(tot_ink) > 0.025:
        return [box]

    # Guard against bypassing speech-bubble veto when a borderless inter-line white gap disconnects
    # an upper and lower half into two separate 8-CC components!
    max_cc_gap = max(36, int(0.025 * max(g.shape[0], g.shape[1])))
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            a, c = keep[i], keep[j]
            # Check vertical adjacency (horizontal gap between a and c)
            x_ov0, x_ov1 = max(a[0], c[0]), min(a[2], c[2])
            if x_ov1 - x_ov0 >= 40:
                if 0 <= c[1] - a[3] <= max_cc_gap and _cut_slices_speech_bubble(g, 0, a[3], c[1], x_ov0, x_ov1):
                    return [box]
                if 0 <= a[1] - c[3] <= max_cc_gap and _cut_slices_speech_bubble(g, 0, c[3], a[1], x_ov0, x_ov1):
                    return [box]
            # Check horizontal adjacency (vertical gap between a and c)
            y_ov0, y_ov1 = max(a[1], c[1]), min(a[3], c[3])
            if y_ov1 - y_ov0 >= 40:
                if 0 <= c[0] - a[2] <= max_cc_gap and _cut_slices_speech_bubble(g, 1, a[2], c[0], y_ov0, y_ov1):
                    return [box]
                if 0 <= a[0] - c[2] <= max_cc_gap and _cut_slices_speech_bubble(g, 1, c[2], a[0], y_ov0, y_ov1):
                    return [box]

    return _order_boxes(keep, rtl=rtl, tol=max(6, int(round(0.012 * max(w, h)))))


def _is_pure_vertical_stack(col: list[list[int]], tol: int, min_panels: int = 4) -> tuple[bool, float]:
    """Return (is_stack, median_vertical_gap) if `col` is a clean single-column stack of >=min_panels."""
    if len(col) < min_panels:
        return False, 0.0
    col_x0 = min(b[0] for b in col)
    col_x1 = max(b[2] for b in col)
    col_w = max(1, col_x1 - col_x0)
    if any((b[2] - b[0]) < 0.70 * col_w for b in col):
        return False, 0.0
    by_y = sorted(col, key=lambda b: b[1])
    gaps: list[int] = []
    for k in range(1, len(by_y)):
        gap = by_y[k][1] - by_y[k - 1][3]
        if gap < -tol:
            return False, 0.0
        gaps.append(max(0, gap))
    return True, float(np.median(gaps))


def _order_boxes(boxes: list[list[int]], rtl: bool = True, tol: int = 12) -> list[list[int]]:
    """Recursive reading-order sort handling standard tiers, dual-column 4-koma, and diagonal overlaps."""
    if len(boxes) <= 1:
        return list(boxes)

    # Dual-column 4-koma (yonkoma) recognition:
    # Two full-height vertical stacks (>=4 uniform panels each) separated by a wide center gutter
    # (>= 2.0x the internal horizontal gaps between stacked panels) so 3x2 grids never false-trigger!
    if len(boxes) >= 8:
        by_x = sorted(boxes, key=lambda b: b[0])
        reach = by_x[0][2]
        best_split = None
        for i in range(1, len(by_x)):
            gap_x = by_x[i][0] - reach
            if gap_x >= -tol:
                left = by_x[:i]
                right = by_x[i:]
                ok_l, hgap_l = _is_pure_vertical_stack(left, tol, min_panels=4)
                ok_r, hgap_r = _is_pure_vertical_stack(right, tol, min_panels=4)
                if ok_l and ok_r:
                    med_h = max(1.0, 0.5 * (hgap_l + hgap_r))
                    if gap_x >= max(24.0, 2.0 * med_h):
                        if best_split is None or gap_x > best_split[0]:
                            best_split = (gap_x, left, right)
            reach = max(reach, by_x[i][2])
        if best_split is not None:
            _, left, right = best_split
            ol = _order_boxes(left, rtl, tol)
            or_ = _order_boxes(right, rtl, tol)
            return (or_ + ol) if rtl else (ol + or_)

    by_y = sorted(boxes, key=lambda b: b[1])
    reach = by_y[0][3]
    for i in range(1, len(by_y)):
        if by_y[i][1] >= reach - tol:
            return _order_boxes(by_y[:i], rtl, tol) + _order_boxes(by_y[i:], rtl, tol)
        reach = max(reach, by_y[i][3])

    by_x = sorted(boxes, key=lambda b: b[0])
    reach = by_x[0][2]
    for i in range(1, len(by_x)):
        if by_x[i][0] >= reach - tol:
            left = _order_boxes(by_x[:i], rtl, tol)
            right = _order_boxes(by_x[i:], rtl, tol)
            return (right + left) if rtl else (left + right)
        reach = max(reach, by_x[i][2])

    # Fallback for interlocking / diagonal-gutter overlapping bounding boxes:
    # Cluster panels sharing >=45% vertical overlap into the same horizontal tier, then sort by center X
    # so slanted side-by-side panels preserve exact RTL/LTR reading order even when their y0 edges differ.
    out: list[list[int]] = []
    row: list[list[int]] = []
    for b in by_y:
        if row:
            bh = max(1, b[3] - b[1])
            same_tier = any(
                (min(b[3], r[3]) - max(b[1], r[1])) >= 0.45 * min(bh, max(1, r[3] - r[1]))
                for r in row
            )
            if not same_tier:
                out.extend(sorted(row, key=lambda x: -(x[0] + x[2]) if rtl else (x[0] + x[2])))
                row = []
        row.append(b)
    if row:
        out.extend(sorted(row, key=lambda x: -(x[0] + x[2]) if rtl else (x[0] + x[2])))
    return out


def _dropped_ink_fraction(content_u8: np.ndarray, boxes: list[list[int]]) -> float:
    content_b = content_u8 != 0
    total = int(content_b.sum())
    if total < 400:
        return 0.0
    cov = np.zeros(content_b.shape, dtype=bool)
    for x0, y0, x1, y1 in boxes:
        cov[y0:y1, x0:x1] = True
    return int((content_b & ~cov).sum()) / float(total)


def detect_panels(
    gray: Image.Image,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
) -> tuple[list[list[int]], int]:
    """Detect ordered manga/comic panels; returns `(boxes, canvas_bg_gray)`."""
    g = np.asarray(gray, dtype=np.uint8)
    H, W = g.shape
    if W < 120 or H < 120:
        return [[0, 0, W, H]], infer_canvas_bg(g)

    gh = max(2, int(round(H * 0.0025)))
    gv = max(3, int(round(W * 0.0035)))
    min_piece = max(45, int(round(min(W, H) * 0.10)))
    stop_w = int(W * 0.60)
    stop_h = int(H * 0.36)
    tol = max(6, int(round(0.012 * max(W, H))))
    dark_u8 = np.ascontiguousarray(g < 155, dtype=np.uint8)
    page_area = W * H
    base_scale = min(target_w / float(W), target_h / float(H))

    def _max_solo_mag(bxs: list[list[int]]) -> float:
        return max(
            min(target_w / float(max(1, b[2] - b[0])), target_h / float(max(1, b[3] - b[1]))) / base_scale
            for b in bxs
        )

    def _validate_and_return(
        raw_boxes: list[list[int]], content_u8: np.ndarray, bg_val: int
    ) -> tuple[list[list[int]], int] | None:
        keep = [
            b for b in raw_boxes
            if min(b[2] - b[0], b[3] - b[1]) >= max(35, min(W, H) * 0.055)
            and ((b[2] - b[0]) * (b[3] - b[1])) / float(page_area) >= 0.018
        ]
        if len(keep) < 2:
            return None
        if _dropped_ink_fraction(content_u8, keep) > 0.022:
            return None
        return _order_boxes(keep, rtl=rtl, tol=tol), bg_val

    def _subsplit_dark_column(b: list[int]) -> list[list[int]]:
        x0, y0, x1, y1 = b
        bw, bh = x1 - x0, y1 - y0
        if not (bh > 0.68 * H and bw < 0.50 * W):
            return [b]
        sub = g[y0:y1, x0:x1]
        t = max(2, int(round(min(bw, bh) * 0.025)))
        perim = np.concatenate([sub[:t, :].ravel(), sub[-t:, :].ravel(), sub[:, :t].ravel(), sub[:, -t:].ravel()])
        if float((perim < 32).mean()) < 0.45:
            return [b]
        black_content_u8 = np.ascontiguousarray(g > 32, dtype=np.uint8)
        parts = _xycut_mask(
            g, black_content_u8, dark_u8, b, rtl=rtl, noise=0.008, gh=max(3, gh), gv=max(4, gv),
            min_piece=max(45, int(bh * 0.14)), stop_w=0, stop_h=0, max_depth=3,
            border_mode="none", veto_bubbles=True, dark_is_subset=False,
        )
        if 2 <= len(parts) <= 5 and all((p[3] - p[1]) >= 0.12 * H for p in parts):
            bright = sum(1 for p in parts if float(g[p[1]:p[3], p[0]:p[2]].mean()) >= 75.0)
            rel_parts = [[p[0] - x0, p[1] - y0, p[2] - x0, p[3] - y0] for p in parts]
            if bright >= 2 and _dropped_ink_fraction(black_content_u8[y0:y1, x0:x1], rel_parts) <= 0.025:
                return parts
        return [b]

    def _apply_dark_column_subsplits(boxes: list[list[int]]) -> list[list[int]]:
        expanded: list[list[int]] = []
        changed = False
        for b in boxes:
            sp = _subsplit_dark_column(b)
            if len(sp) > 1:
                changed = True
            expanded.extend(sp)
        return _order_boxes(expanded, rtl=rtl, tol=tol) if changed else boxes

    def _run_three_pass(
        content_u8: np.ndarray,
        init_box: list[int],
        border_mode: str,
        allow_sfx_pass: bool = True,
        dark_is_subset: bool = True,
    ) -> list[list[int]]:
        boxes = _xycut_mask(
            g, content_u8, dark_u8, init_box, rtl=rtl, noise=0.004, gh=gh, gv=gv,
            min_piece=min_piece, stop_w=stop_w, stop_h=stop_h,
            border_mode=border_mode, min_frac=0.33, veto_bubbles=True, dark_is_subset=dark_is_subset,
        )
        refined: list[list[int]] = []
        for b in boxes:
            bw, bh = b[2] - b[0], b[3] - b[1]
            area_frac = (bw * bh) / float(page_area)
            is_big = area_frac > 0.32
            is_wide_strip = (bw > 0.72 * W) and (bh >= 0.09 * H) and (bh < 0.38 * H)
            if is_big or is_wide_strip:
                parts = _xycut_mask(
                    g, content_u8, dark_u8, b, rtl=rtl, noise=0.026, gh=max(2, gh), gv=max(2, gv),
                    min_piece=max(40, int(min(W, H) * 0.11)),
                    stop_w=stop_w, stop_h=stop_h, max_depth=3,
                    border_mode=border_mode, min_frac=0.36, veto_bubbles=True, dark_is_subset=dark_is_subset,
                )
                if 2 <= len(parts) <= 6 and all(
                    (p[2] - p[0]) * (p[3] - p[1]) >= 0.07 * bw * bh for p in parts
                ):
                    refined.extend(parts)
                else:
                    refined.append(b)
            else:
                refined.append(b)

        final_boxes: list[list[int]] = []
        for b in refined:
            bw, bh = b[2] - b[0], b[3] - b[1]
            if allow_sfx_pass and (bw * bh) / float(page_area) > 0.44:
                parts = _xycut_mask(
                    g, content_u8, dark_u8, b, rtl=rtl, noise=0.11, gh=max(3, gh), gv=max(3, gv),
                    min_piece=max(min_piece, int(min(W, H) * 0.13)),
                    stop_w=stop_w, stop_h=stop_h, max_depth=3,
                    border_mode="both", min_frac=0.52, veto_bubbles=True, veto_wide_bridge=True,
                    dark_is_subset=dark_is_subset,
                )
                if 2 <= len(parts) <= 6 and all(
                    (p[2] - p[0]) * (p[3] - p[1]) >= 0.08 * bw * bh for p in parts
                ):
                    for sp in parts:
                        sub_p = _xycut_mask(
                            g, content_u8, dark_u8, sp, rtl=rtl, noise=0.024, gh=max(2, gh), gv=max(2, gv),
                            min_piece=max(40, int(min(W, H) * 0.11)),
                            stop_w=stop_w, stop_h=stop_h, max_depth=3,
                            border_mode=border_mode, min_frac=0.36, veto_bubbles=True,
                            dark_is_subset=dark_is_subset,
                        )
                        if 2 <= len(sub_p) <= 4 and all(
                            (q[2] - q[0]) * (q[3] - q[1]) >= 0.08 * (sp[2] - sp[0]) * (sp[3] - sp[1])
                            for q in sub_p
                        ):
                            final_boxes.extend(sub_p)
                        else:
                            final_boxes.append(sp)
                    continue

            if (bw * bh) / float(page_area) > 0.48:
                cc_parts = _cc_split_box(g, content_u8, b, page_area, rtl=rtl)
                if len(cc_parts) >= 2:
                    final_boxes.extend(cc_parts)
                    continue

            final_boxes.append(b)
        return final_boxes

    # --- 1) WHITE-GUTTER PAGES ---
    # Continuous-stroke border validation lets us safely support clean low-ink linework pages (>=3.0% ink)
    # while still keeping unframed sparse title/TOC/prose pages intact!
    white_res: tuple[list[list[int]], int] | None = None
    white_content_u8 = np.ascontiguousarray(g < WHITE_GUTTER_THR, dtype=np.uint8)
    if float(white_content_u8.mean()) >= 0.030:
        wboxes = _run_three_pass(
            white_content_u8, [0, 0, W, H], border_mode="either", allow_sfx_pass=True, dark_is_subset=True
        )
        white_res = _validate_and_return(wboxes, white_content_u8, 255)
        if white_res is not None:
            white_res = (_apply_dark_column_subsplits(white_res[0]), white_res[1])

    if white_res is not None and len(white_res[0]) >= 3 and _max_solo_mag(white_res[0]) > 1.25:
        return white_res

    # --- 2) BLACK-GUTTER & GRAY-GUTTER FLASHBACK PAGES ---
    inner = _trim_box_u8(np.ascontiguousarray(g < 230, dtype=np.uint8), [0, 0, W, H])
    if inner is not None:
        ix0, iy0, ix1, iy1 = inner
        iw, ih = ix1 - ix0, iy1 - iy0
        sub = g[iy0:iy1, ix0:ix1]
        t = max(3, int(round(min(iw, ih) * 0.018)))
        perim = np.concatenate([sub[:t, :].ravel(), sub[-t:, :].ravel(), sub[:, :t].ravel(), sub[:, -t:].ravel()])

        # 2a) Solid black gutters (when white-gutter pass found no split)
        if white_res is None:
            black_content_u8 = np.ascontiguousarray(g > 28, dtype=np.uint8)
            if float((perim < 36).mean()) >= 0.45 and float((sub > 55).mean()) >= 0.14:
                dboxes = _xycut_mask(
                    g, black_content_u8, dark_u8, inner, rtl=rtl, noise=0.008, gh=max(3, gh), gv=max(4, gv),
                    min_piece=max(min_piece, int(min(W, H) * 0.11)),
                    stop_w=stop_w, stop_h=stop_h, border_mode="none", veto_bubbles=True, dark_is_subset=False,
                )
                dkeep = [
                    b for b in dboxes
                    if min(b[2] - b[0], b[3] - b[1]) >= max(45, min(W, H) * 0.08)
                    and ((b[2] - b[0]) * (b[3] - b[1])) / float(page_area) >= 0.03
                ]
                if len(dkeep) >= 2:
                    # Require genuine filled bright panels (>=60% non-black interior), rejecting
                    # white-on-black title typography pages where ~45-55% of each box is black between letters!
                    bright_panels = sum(
                        1 for b in dkeep
                        if float(g[b[1]:b[3], b[0]:b[2]].mean()) >= 95.0
                        and float((g[b[1]:b[3], b[0]:b[2]] > 35).mean()) >= 0.60
                    )
                    if bright_panels >= 2 and _dropped_ink_fraction(black_content_u8, dkeep) <= 0.022:
                        return _order_boxes(dkeep, rtl=rtl, tol=tol), 0

        # 2b) Perimeter-verified gray-gutter flashback pages:
        # Check OUTERMOST edge of `inner` (2px ring, NOT 1.8% deep inside panel interiors!)
        # so bordered flat-gray digital/L-shaped panels with dark outer frames are NOT mistaken for gray gutters!
        outer_ring = np.concatenate([
            sub[:2, :].ravel(), sub[-2:, :].ravel(), sub[:, :2].ravel(), sub[:, -2:].ravel()
        ])
        outer_mid = outer_ring[(outer_ring >= 110) & (outer_ring <= 215)]
        perim_mid = perim[(perim >= 110) & (perim <= 215)]
        if outer_mid.size >= 0.35 * outer_ring.size and perim_mid.size >= 0.30 * perim.size:
            gtone = int(round(float(np.median(outer_mid))))
            if float((np.abs(outer_ring.astype(np.int16) - gtone) <= 22).mean()) >= 0.35:
                gray_gutter = (np.abs(g.astype(np.int16) - gtone) <= 24) | (g >= 242)
                gray_content_u8 = np.ascontiguousarray(~gray_gutter, dtype=np.uint8)
                if float(gray_content_u8.mean()) >= 0.12:
                    gboxes = _run_three_pass(
                        gray_content_u8, inner, border_mode="either", allow_sfx_pass=False, dark_is_subset=False
                    )
                    gres = _validate_and_return(gboxes, gray_content_u8, 255)
                    if gres is not None and _dropped_ink_fraction(
                        np.ascontiguousarray(g < 140, dtype=np.uint8), gres[0]
                    ) <= 0.022:
                        if white_res is None or (
                            len(gres[0]) > len(white_res[0])
                            and _max_solo_mag(gres[0]) > _max_solo_mag(white_res[0]) + 0.15
                        ):
                            return gres

    if white_res is not None:
        return white_res

    # --- 3) Ultra-tall webtoon / vertical strip guard ---
    if H > W * 2.15:
        return _suri_vertical_strips(W, H, tw=target_w, th=target_h), infer_canvas_bg(g)

    # Full-bleed fallback with automatic dark/bright background inference
    return [[0, 0, W, H]], infer_canvas_bg(g)


def detect_panel_regions(
    gray: Image.Image,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    *,
    diagonal_panels: bool = True,
    split_wide_panels: bool = False,
) -> tuple[list[PanelRegion], int]:
    """Detect ordered manga/comic panels with optional diagonal polygon masks & wide-panel sub-splits."""
    boxes, bg_val = detect_panels(gray, rtl=rtl, target_w=target_w, target_h=target_h)
    g = np.asarray(gray, dtype=np.uint8)
    H, W = g.shape
    page_area = W * H

    regions: list[PanelRegion] = []
    for b in boxes:
        bt = (int(b[0]), int(b[1]), int(b[2]), int(b[3]))
        if diagonal_panels and W >= 220 and H >= 220 and H <= W * 2.15:
            bw, bh = bt[2] - bt[0], bt[3] - bt[1]
            if (bw * bh) / float(max(1, page_area)) >= 0.34:
                init_poly: list[tuple[float, float]] = [
                    (float(bt[0]), float(bt[1])),
                    (float(bt[2]), float(bt[1])),
                    (float(bt[2]), float(bt[3])),
                    (float(bt[0]), float(bt[3])),
                ]
                regions.extend(split_diagonal_region(g, bt, init_poly, bg_val, page_area, rtl=rtl))
                continue
        regions.append(PanelRegion(box=bt))

    if split_wide_panels and W >= 240 and H >= 120:
        expanded: list[PanelRegion] = []
        for reg in regions:
            expanded.extend(
                subsplit_wide_panoramic_region(
                    g, reg, bg_val=bg_val, rtl=rtl, target_w=target_w, target_h=target_h
                )
            )
        regions = expanded

    return regions, bg_val
