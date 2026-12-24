"""Closed-form Global DP upright panel packer, canvas compositor, and optional landscape-halves slicer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

from komapress._native_vision import resize_u8_into
from komapress.config import DEFAULT_HEIGHT, DEFAULT_WIDTH, WEBTOON_ASPECT_RATIO, LandscapeRotation
from komapress.image_ops import trim_margins


def rotate_insets_for_landscape(
    insets: tuple[int, int, int, int],
    landscape_rotation: LandscapeRotation | None,
) -> tuple[int, int, int, int]:
    """Map native portrait bezel insets `(top, right, bottom, left)` into logical viewing coordinates."""
    it, ir, ib, il = insets
    if landscape_rotation == "cw":
        # Visual (vx, vy) -> physical (x=w-1-vy, y=vx): top=right, right=bottom, bottom=left, left=top
        return (ir, ib, il, it)
    if landscape_rotation == "ccw":
        # Visual (vx, vy) -> physical (x=vy, y=h-1-vx): top=left, right=top, bottom=right, left=bottom
        return (il, it, ir, ib)
    return (it, ir, ib, il)


def _solve_vstack_scales(
    boxes: list[list[int]],
    max_z: float,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    gap: int = 12,
) -> tuple[float, list[float], float] | None:
    """Closed-form uniform relative magnification solver for 2-4 vertically stacked panels."""
    k = len(boxes)
    avail_h = target_h - (k - 1) * gap
    if avail_h <= 0:
        return None
    ws = [b[2] - b[0] for b in boxes]
    hs = [b[3] - b[1] for b in boxes]
    caps = [target_w / float(w) for w in ws]
    bps = sorted({c for c in caps if c < max_z} | {max_z})

    def eval_h(z: float) -> float:
        return sum(h * min(z, c) for h, c in zip(hs, caps, strict=True))

    if eval_h(max_z) <= avail_h:
        z_opt: float | None = max_z
    else:
        z_lo = 0.0
        z_opt = None
        for z_hi in bps:
            if eval_h(z_hi) >= avail_h:
                fixed_h = sum(h * c for h, c in zip(hs, caps, strict=True) if c < z_hi - 1e-9)
                slope = sum(h for h, c in zip(hs, caps, strict=True) if c >= z_hi - 1e-9)
                z_opt = (avail_h - fixed_h) / slope if slope > 1e-9 else z_lo
                break
            z_lo = z_hi
        if z_opt is None:
            return None

    scales = [min(z_opt, c) for c in caps]
    used_area = sum((w * s) * (h * s) for w, h, s in zip(ws, hs, scales, strict=True))
    return (z_opt, scales, used_area / float(target_w * target_h))


def _solve_hstack_scales(
    boxes: list[list[int]],
    max_z: float,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    gap: int = 12,
) -> tuple[float, list[float], float] | None:
    """Closed-form uniform relative magnification solver for 2 side-by-side panels."""
    if len(boxes) != 2:
        return None
    avail_w = target_w - gap
    if avail_w <= 0:
        return None
    ws = [b[2] - b[0] for b in boxes]
    hs = [b[3] - b[1] for b in boxes]
    caps = [target_h / float(h) for h in hs]
    bps = sorted({c for c in caps if c < max_z} | {max_z})

    def eval_w(z: float) -> float:
        return sum(w * min(z, c) for w, c in zip(ws, caps, strict=True))

    if eval_w(max_z) <= avail_w:
        z_opt: float | None = max_z
    else:
        z_lo = 0.0
        z_opt = None
        for z_hi in bps:
            if eval_w(z_hi) >= avail_w:
                fixed_w = sum(w * c for w, c in zip(ws, caps, strict=True) if c < z_hi - 1e-9)
                slope = sum(w for w, c in zip(ws, caps, strict=True) if c >= z_hi - 1e-9)
                z_opt = (avail_w - fixed_w) / slope if slope > 1e-9 else z_lo
                break
            z_lo = z_hi
        if z_opt is None:
            return None

    scales = [min(z_opt, c) for c in caps]
    used_area = sum((w * s) * (h * s) for w, h, s in zip(ws, hs, scales, strict=True))
    return (z_opt, scales, used_area / float(target_w * target_h))


def _can_hstack_pair(b0: list[int], b1: list[int], rtl: bool) -> bool:
    """Allow side-by-side placement ONLY when two panels sat side-by-side in the same row originally."""
    w0, h0 = b0[2] - b0[0], b0[3] - b0[1]
    w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
    if h0 < 1.05 * w0 or h1 < 1.05 * w1:
        return False
    if max(h0, h1) > 1.50 * min(h0, h1):
        return False
    y_ov = min(b0[3], b1[3]) - max(b0[1], b1[1])
    if y_ov < 0.40 * min(h0, h1):
        return False
    # Allow dramatic narrow vertical reaction/divider slivers beside a height-aligned tall panel
    is_sliver = (h0 >= 2.8 * w0) or (h1 >= 2.8 * w1)
    if is_sliver and y_ov >= 0.80 * min(h0, h1):
        max_w_ratio = 5.5
    elif y_ov >= 0.70 * min(h0, h1):
        max_w_ratio = 3.2
    else:
        max_w_ratio = 2.2
    if max(w0, w1) > max_w_ratio * min(w0, w1):
        return False
    cx0 = (b0[0] + b0[2]) * 0.5
    cx1 = (b1[0] + b1[2]) * 0.5
    if rtl and cx0 <= cx1:
        return False
    if not rtl and cx0 >= cx1:
        return False
    return True


def pack_upright_dp(
    gray: Image.Image | np.ndarray,
    boxes: list[list[int]],
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    target_zoom: float = 1.48,
    max_zoom: float = 2.45,
    min_solo_ratio: float = 0.61,
    gap: int = 12,
) -> list[tuple[list[list[int]], list[float], str]]:
    """Optimal Global Dynamic Programming packer (1-4 consecutive panels per upright screen)."""
    W, H = (int(gray.shape[1]), int(gray.shape[0])) if isinstance(gray, np.ndarray) else gray.size
    base_scale = min(target_w / float(W), target_h / float(H))
    n = len(boxes)
    if n <= 1:
        return [([[0, 0, W, H]], [base_scale], "whole")]

    # Full-width tall Suri strips (H > 2.65*W, full-width AND screen-tall bands) render 1 per screen;
    # short multi-panel webtoon strips (e.g. 700x250) fall through to Global DP so 2-3 stack cleanly!
    if (
        H > W * WEBTOON_ASPECT_RATIO
        and all((b[2] - b[0]) >= 0.92 * W for b in boxes)
        and all((b[3] - b[1]) >= 0.85 * W for b in boxes)
    ):
        return [
            ([b], [min(target_w / float(b[2] - b[0]), target_h / float(b[3] - b[1]))], "solo")
            for b in boxes
        ]

    # Never let max_z fall below full screen width on tall pages
    max_z = max(base_scale * max_zoom, target_w / float(W))
    solo_scales = [
        min(target_w / float(b[2] - b[0]), target_h / float(b[3] - b[1]), max_z)
        for b in boxes
    ]
    solo_fills = [
        ((b[2] - b[0]) * sc * (b[3] - b[1]) * sc) / float(target_w * target_h)
        for b, sc in zip(boxes, solo_scales, strict=True)
    ]
    if max(solo_scales) <= base_scale * 1.12:
        return [([[0, 0, W, H]], [base_scale], "whole")]

    INF = 1e9
    dp = [INF] * (n + 1)
    choice: list[tuple[int, list[list[int]], list[float], str] | None] = [None] * (n + 1)
    dp[0] = 0.0

    for i in range(n):
        if dp[i] >= INF:
            continue
        for j in range(i + 1, min(n, i + 4) + 1):
            grp = boxes[i:j]
            k = j - i
            cands: list[tuple[str, list[float], float]] = []
            if k == 1:
                cands.append(("solo", [solo_scales[i]], solo_fills[i]))
            else:
                res_v = _solve_vstack_scales(grp, max_z, target_w=target_w, target_h=target_h, gap=gap)
                if res_v is not None:
                    cands.append(("vstack", res_v[1], res_v[2]))
                if k == 2 and _can_hstack_pair(grp[0], grp[1], rtl):
                    res_h = _solve_hstack_scales(grp, max_z, target_w=target_w, target_h=target_h, gap=gap)
                    if res_h is not None:
                        cands.append(("hstack", res_h[1], res_h[2]))

            for layout, scs, fill in cands:
                if any(sc < base_scale * 0.99 for sc in scs):
                    continue
                # Relax solo-scale floor ONLY for ultra-low-fill solo slivers (fill < 0.25) stacked
                # vertically with a neighbor so thin empty strips never waste an entire 80%-blank page!
                grp_fills = solo_fills[i:j]
                sliver_ok = layout == "vstack" and k == 2 and min(grp_fills) < 0.25 and max(grp_fills) >= 0.35
                if any(
                    sc < min_solo_ratio * solo_scales[i + m] and not (sliver_ok and grp_fills[m] < 0.25)
                    for m, sc in enumerate(scs)
                ):
                    continue
                if any(
                    solo_scales[i + m] >= base_scale * target_zoom
                    and sc < base_scale * 1.40
                    and not (sliver_ok and grp_fills[m] < 0.25)
                    for m, sc in enumerate(scs)
                ):
                    continue

                cost = 1.0 + 0.90 * max(0.0, 0.85 - fill) + 2.4 * (max(0.0, 0.36 - fill) ** 2)
                for m, sc in enumerate(scs):
                    mag = sc / base_scale
                    solo_mag = solo_scales[i + m] / base_scale
                    desired = min(target_zoom, solo_mag)
                    if mag < desired:
                        cost += 2.2 * (desired - mag)
                    if solo_mag >= 1.75 and mag < 1.55:
                        cost += 0.45 * (1.55 - mag)
                if layout == "hstack":
                    cost += 0.04

                if dp[i] + cost < dp[j]:
                    dp[j] = dp[i] + cost
                    choice[j] = (i, grp, scs, layout)

    screens: list[tuple[list[list[int]], list[float], str]] = []
    cur = n
    while cur > 0:
        entry = choice[cur]
        if entry is None:
            return [([[0, 0, W, H]], [base_scale], "whole")]
        prev, grp, scs, layout = entry
        screens.append((grp, scs, layout))
        cur = prev
    screens.reverse()

    max_achieved_mag = max(sc / base_scale for _, scs, _ in screens for sc in scs)
    if max_achieved_mag <= 1.13:
        return [([[0, 0, W, H]], [base_scale], "whole")]
    if len(screens) >= 2:
        fills = [
            sum((b[2] - b[0]) * s * (b[3] - b[1]) * s for b, s in zip(grp, scs, strict=True)) / float(target_w * target_h)
            for grp, scs, _ in screens
        ]
        if max_achieved_mag <= 1.25 and min(fills) < 0.30:
            return [([[0, 0, W, H]], [base_scale], "whole")]
        # Collapse 2-screen cover/badge splits where a tiny orphan badge (<22% fill) sits beside
        # a main illustration that barely gained any zoom (<=1.20x)
        if len(screens) == 2 and min(fills) < 0.22:
            main_idx = 0 if fills[0] >= fills[1] else 1
            main_mag = max(s / base_scale for s in screens[main_idx][1])
            if main_mag <= 1.20:
                return [([[0, 0, W, H]], [base_scale], "whole")]
    return screens


def _resize_into_canvas(
    crop_u8: np.ndarray,
    canvas: np.ndarray,
    x: int,
    y: int,
    nw: int,
    nh: int,
    *,
    is_lanczos: bool,
    clip_bounds: tuple[int, int, int, int] | None = None,
) -> None:
    """Resize `crop_u8` into `canvas` at `(x, y)` with exact PIL.Image.paste-equivalent clipping."""
    ch_b, cw_b = crop_u8.shape
    ch_c, cw_c = canvas.shape
    min_x, min_y, max_x, max_y = clip_bounds if clip_bounds is not None else (0, 0, cw_c, ch_c)
    dx0, dy0 = max(min_x, x), max(min_y, y)
    dx1, dy1 = min(max_x, x + nw), min(max_y, y + nh)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    if dx0 == x and dy0 == y and (dx1 - dx0) == nw and (dy1 - dy0) == nh:
        dst_view = canvas[dy0:dy1, dx0:dx1]
        if cw_b == nw and ch_b == nh:
            dst_view[:] = crop_u8
            return
        if resize_u8_into(crop_u8, dst_view, is_lanczos=is_lanczos):
            return
        filt = Image.Resampling.LANCZOS if is_lanczos else Image.Resampling.BICUBIC
        rc = Image.fromarray(crop_u8, mode="L").resize((nw, nh), filt)
        dst_view[:] = np.asarray(rc, dtype=np.uint8)
        return
    # Clipped paste: resize to true (nw, nh) first so aspect ratio is never distorted, then blit in-bounds slice
    if cw_b == nw and ch_b == nh:
        full = crop_u8
    else:
        full = np.empty((nh, nw), dtype=np.uint8)
        if not resize_u8_into(crop_u8, full, is_lanczos=is_lanczos):
            filt = Image.Resampling.LANCZOS if is_lanczos else Image.Resampling.BICUBIC
            full = np.asarray(Image.fromarray(crop_u8, mode="L").resize((nw, nh), filt), dtype=np.uint8)
    sx0, sy0 = dx0 - x, dy0 - y
    canvas[dy0:dy1, dx0:dx1] = full[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]


def compose_screen_u8(
    gray: Image.Image | np.ndarray,
    grp: list[list[int]],
    scales: list[float],
    layout: str,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    gap: int = 12,
    bg: int = 255,
    polygons: Sequence[Sequence[tuple[int, int]] | None] | None = None,
    masks: Sequence[np.ndarray | None] | None = None,
    bottom_reserve: int = 0,
    insets: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> np.ndarray:
    """Compose 1-4 panels directly onto a `(target_h, target_w)` uint8 canvas (zero PIL round-trips)."""
    gray_arr = (
        gray
        if (isinstance(gray, np.ndarray) and gray.dtype == np.uint8)
        else np.asarray(gray, dtype=np.uint8)
    )
    gh, gw = gray_arr.shape
    canvas = np.full((target_h, target_w), bg, dtype=np.uint8)
    it, ir, ib, il = (max(0, int(v)) for v in insets)
    if il + ir >= target_w:
        il = ir = 0
    if it + ib >= target_h:
        it = ib = 0
    avail_w = max(1, target_w - il - ir)
    vis_h = max(1, target_h - it - ib)
    avail_h = max(1, vis_h - max(0, min(bottom_reserve, vis_h // 6)))
    dims: list[tuple[np.ndarray, int, int]] = []
    for idx, (b, sc) in enumerate(zip(grp, scales, strict=True)):
        x0, y0, x1, y1 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        if 0 <= x0 < x1 <= gw and 0 <= y0 < y1 <= gh:
            crop_u8 = gray_arr[y0:y1, x0:x1]
        else:
            src_im = gray if isinstance(gray, Image.Image) else Image.fromarray(gray_arr, mode="L")
            crop_u8 = np.asarray(src_im.crop((x0, y0, x1, y1)), dtype=np.uint8)
        ch_b, cw_b = crop_u8.shape
        poly = polygons[idx] if (polygons is not None and idx < len(polygons)) else None
        if poly is not None and len(poly) >= 3:
            local_poly = [(int(px) - x0, int(py) - y0) for px, py in poly]
            mask = Image.new("L", (cw_b, ch_b), 0)
            ImageDraw.Draw(mask).polygon(local_poly, fill=255)
            crop_u8 = np.where(np.asarray(mask, dtype=np.uint8) != 0, crop_u8, np.uint8(bg))
        pix_mask = masks[idx] if (masks is not None and idx < len(masks)) else None
        if pix_mask is not None and pix_mask.shape == (ch_b, cw_b):
            crop_u8 = np.where(pix_mask != 0, crop_u8, np.uint8(bg))
        nw = max(1, min(avail_w, int(round(cw_b * sc))))
        nh = max(1, min(avail_h, int(round(ch_b * sc))))
        dims.append((crop_u8, nw, nh))

    if layout == "hstack" and len(dims) == 2:
        ordered = [dims[1], dims[0]] if rtl else [dims[0], dims[1]]
        eff_gap = gap
        tot_w = ordered[0][1] + ordered[1][1] + eff_gap
        if tot_w > avail_w:
            over = tot_w - avail_w
            eff_gap = max(min(eff_gap, 2), eff_gap - over)
            tot_w = ordered[0][1] + ordered[1][1] + eff_gap
            if tot_w > avail_w:
                idx_max = 0 if ordered[0][1] >= ordered[1][1] else 1
                c, nw, nh = ordered[idx_max]
                new_nw = max(1, nw - (tot_w - avail_w))
                new_nh = max(1, min(avail_h, int(round(nh * (new_nw / float(max(1, nw)))))))
                ordered[idx_max] = (c, new_nw, new_nh)
                tot_w = ordered[0][1] + ordered[1][1] + eff_gap
        clip_box = (il, it, il + avail_w, it + avail_h)
        if tot_w > avail_w:
            fit_w = max(1, avail_w - eff_gap * (len(ordered) - 1))
            sum_w = max(1, sum(d[1] for d in ordered))
            ratio = fit_w / float(sum_w)
            ordered = [
                (c, max(1, int(nw * ratio)), max(1, min(avail_h, int(round(nh * ratio)))))
                for c, nw, nh in ordered
            ]
            tot_w = sum(d[1] for d in ordered) + eff_gap * (len(ordered) - 1)
        x = il + max(0, (avail_w - tot_w) // 2)
        for c, nw, nh in ordered:
            sc_eff = nw / float(max(1, c.shape[1]))
            y = it + max(0, (avail_h - nh) // 2)
            _resize_into_canvas(c, canvas, x, y, nw, nh, is_lanczos=(sc_eff <= 1.0), clip_bounds=clip_box)
            x += nw + eff_gap
    else:
        eff_gap = gap
        tot_h = sum(d[2] for d in dims) + eff_gap * (len(dims) - 1)
        if tot_h > avail_h and len(dims) > 1:
            over = tot_h - avail_h
            reduce_per = min(max(0, eff_gap - 2), (over + len(dims) - 2) // (len(dims) - 1))
            if reduce_per > 0:
                eff_gap -= reduce_per
                tot_h = sum(d[2] for d in dims) + eff_gap * (len(dims) - 1)
        if tot_h > avail_h:
            over = tot_h - avail_h
            idx_max = max(range(len(dims)), key=lambda idx: dims[idx][2])
            c, nw, nh = dims[idx_max]
            if nh - over >= 1:
                new_nh = nh - over
                new_nw = max(1, min(avail_w, int(round(nw * (new_nh / float(max(1, nh)))))))
                dims[idx_max] = (c, new_nw, new_nh)
                tot_h = sum(d[2] for d in dims) + eff_gap * (len(dims) - 1)
        if tot_h > avail_h:
            fit_h = max(1, avail_h - eff_gap * (len(dims) - 1))
            sum_h = max(1, sum(d[2] for d in dims))
            ratio = fit_h / float(sum_h)
            dims = [
                (c, max(1, min(avail_w, int(round(nw * ratio)))), max(1, int(nh * ratio)))
                for c, nw, nh in dims
            ]
            tot_h = sum(d[2] for d in dims) + eff_gap * (len(dims) - 1)
        clip_box = (il, it, il + avail_w, it + avail_h)
        y = it + max(0, (avail_h - tot_h) // 2)
        for c, nw, nh in dims:
            sc_eff = nh / float(max(1, c.shape[0]))
            x = il + max(0, (avail_w - nw) // 2)
            _resize_into_canvas(c, canvas, x, y, nw, nh, is_lanczos=(sc_eff <= 1.0), clip_bounds=clip_box)
            y += nh + eff_gap
    return canvas


def compose_screen(
    gray: Image.Image,
    grp: list[list[int]],
    scales: list[float],
    layout: str,
    rtl: bool = True,
    target_w: int = DEFAULT_WIDTH,
    target_h: int = DEFAULT_HEIGHT,
    gap: int = 12,
    bg: int = 255,
    polygons: Sequence[Sequence[tuple[int, int]] | None] | None = None,
    masks: Sequence[np.ndarray | None] | None = None,
    bottom_reserve: int = 0,
    insets: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> Image.Image:
    """Compose 1-4 panels onto a `(target_w, target_h)` canvas with polygon/pixel masks, bezel insets & footer reserve."""
    return Image.fromarray(
        compose_screen_u8(
            gray,
            grp,
            scales,
            layout,
            rtl=rtl,
            target_w=target_w,
            target_h=target_h,
            gap=gap,
            bg=bg,
            polygons=polygons,
            masks=masks,
            bottom_reserve=bottom_reserve,
            insets=insets,
        ),
        mode="L",
    )


# ---- Optional Landscape Smart-Halves Mode ----

def _find_best_horizontal_cut(arr: np.ndarray, target_frac: float, window: float = 0.15) -> tuple[int, bool]:
    h, _w = arr.shape
    y_lo = max(1, int(h * (target_frac - window)))
    y_hi = min(h - 1, int(h * (target_frac + window)))
    if y_hi <= y_lo:
        return int(h * target_frac), False

    band = arr[y_lo:y_hi, :]
    white_ratio = (band >= 238).mean(axis=1)
    black_ratio = (band <= 22).mean(axis=1)
    uniform_ratio = np.maximum(white_ratio, black_ratio)

    clean_mask = uniform_ratio >= 0.96
    target_idx = h * target_frac - y_lo
    if clean_mask.any():
        best_score = -1e9
        best_y = int(h * target_frac)
        n = len(clean_mask)
        i = 0
        while i < n:
            if not clean_mask[i]:
                i += 1
                continue
            j = i
            while j < n and clean_mask[j]:
                j += 1
            center = (i + j - 1) / 2.0
            run_width = j - i
            dist_pen = abs(center - target_idx) / max(1.0, n)
            score = min(run_width, 20) * 0.08 + float(uniform_ratio[i:j].mean()) - 0.35 * dist_pen
            if score > best_score:
                best_score = score
                best_y = y_lo + int(round(center))
            i = j
        return best_y, True

    grad = (
        np.abs(np.diff(band.astype(np.float32), axis=1)).mean(axis=1) / 255.0
        if band.shape[1] >= 2
        else np.zeros(band.shape[0], dtype=np.float32)
    )
    dist_pen = np.abs(np.arange(len(uniform_ratio)) - target_idx) / max(1.0, len(uniform_ratio))
    scores = uniform_ratio - 0.6 * grad - 0.25 * dist_pen
    return y_lo + int(np.argmax(scores)), False


def smart_split_landscape_halves(
    gray: Image.Image | np.ndarray, pad: int = 2
) -> list[Image.Image | np.ndarray]:
    """Split a trimmed manga page cleanly into landscape-friendly halves (or thirds if ultra-tall)."""
    is_arr = isinstance(gray, np.ndarray)
    w, h = (int(gray.shape[1]), int(gray.shape[0])) if is_arr else gray.size
    if w <= 0 or h <= 0 or (h / float(w)) <= 1.05:
        return [gray]
    arr = gray if is_arr else np.asarray(gray, dtype=np.uint8)

    def _slice_y(a: int, b: int) -> Image.Image | np.ndarray:
        return np.ascontiguousarray(arr[a:b, :]) if is_arr else gray.crop((0, a, w, b))

    aspect = h / float(w)
    if aspect > 2.15:
        # Scale strip count with page aspect ratio so ultra-tall webtoons never shrink into tiny strips
        n_slices = max(3, min(24, int(round(aspect / 0.85))))
        cuts: list[tuple[int, bool]] = []
        for idx in range(1, n_slices):
            frac = idx / float(n_slices)
            win = min(0.10, 0.35 / n_slices)
            cuts.append(_find_best_horizontal_cut(arr, frac, window=win))
        parts: list[Image.Image | np.ndarray] = []
        y_prev = 0
        for idx, (cy, is_clean) in enumerate(cuts):
            ov = 0 if is_clean else max(1, int(h * (0.08 / n_slices)))
            y_end = min(h, cy + ov)
            if y_end > y_prev:
                parts.append(_slice_y(y_prev, y_end))
            y_prev = max(0, cy - ov)
            if idx == len(cuts) - 1 and h > y_prev:
                parts.append(_slice_y(y_prev, h))
        return [trim_margins(p, pad=pad) for p in parts if (p.shape[0] if isinstance(p, np.ndarray) else p.height) > 20] or [gray]

    cut_y, is_clean = _find_best_horizontal_cut(arr, 0.50, window=0.16)
    overlap = 0 if is_clean else int(h * 0.06)
    top = trim_margins(_slice_y(0, min(h, cut_y + overlap)), pad=pad)
    bot = trim_margins(_slice_y(max(0, cut_y - overlap), h), pad=pad)
    return [top, bot]
