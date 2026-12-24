"""Image decoding, adaptive margin cropping, histogram-LUT level normalization, and spread splitting."""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFile, ImageOps

from komapress._geom import REF_PAGE_DIM, cluster_indices, find_runs, sample_border_ring
from komapress._native import box_project_u8, cc_label_u8
from komapress._native_vision import folio_cluster_bboxes, hist_u8_rect, lut_apply_u8, skew_gutter_scores_u8

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"})


def natural_sort_key(text: str) -> list[int | str]:
    """Human-friendly alphanumeric sort key (e.g. 'ch2' before 'ch10')."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def is_valid_archive_image(name: str) -> bool:
    """Filter out directories, dotfiles, __MACOSX resource forks, and non-image entries."""
    if not name or name.endswith("/"):
        return False
    parts = [p for p in name.replace("\\", "/").split("/") if p]
    if not parts:
        return False
    if any(p.startswith(".") or p == "__MACOSX" for p in parts):
        return False
    dot = parts[-1].rfind(".")
    return dot >= 0 and parts[-1][dot:].lower() in IMAGE_EXTS


def decode_gray_image(img_bytes: bytes) -> Image.Image:
    """Decode arbitrary comic/manga image bytes into clean 8-bit grayscale ('L').

    Handles:
    - EXIF orientation tags (1..8)
    - Animated GIF / multi-frame WebP (takes frame 0)
    - 16-bit grayscale PNGs (including I;16 with tRNS single-color transparency — never clips to 8-bit first!)
    - RGBA / LA / PA and palette/RGB/L images with tRNS chunks composited cleanly onto pure white
    - 32-bit integer ('I') and floating-point ('F') images
    - Truncated JPEGs via LOAD_TRUNCATED_IMAGES
    """
    with Image.open(io.BytesIO(img_bytes)) as im:
        if getattr(im, "n_frames", 1) > 1:
            im.seek(0)
        if im.getexif().get(274, 1) in (2, 3, 4, 5, 6, 7, 8):
            im = ImageOps.exif_transpose(im)
        mode = im.mode

        # Handle 16-bit modes BEFORE generic transparency compositing so I;16+tRNS never clips >=255!
        if mode.startswith("I;16"):
            arr = np.asarray(im, dtype=np.float32)
            trns = im.info.get("transparency")
            if isinstance(trns, int):
                arr = np.where(arr == float(trns), 65535.0, arr)
            arr = np.clip(np.round(arr * (255.0 / 65535.0)), 0.0, 255.0)
            return Image.fromarray(arr.astype(np.uint8), mode="L")

        if mode == "I":
            arr = np.asarray(im, dtype=np.float32)
            trns = im.info.get("transparency")
            mx = float(arr.max()) if arr.size else 0.0
            denom = 65535.0 if mx <= 65535.0 else mx
            if isinstance(trns, int):
                arr = np.where(arr == float(trns), max(1.0, denom), arr)
            arr = np.clip(np.round(arr * (255.0 / max(1.0, denom))), 0.0, 255.0)
            return Image.fromarray(arr.astype(np.uint8), mode="L")

        if mode == "F":
            arr = np.asarray(im, dtype=np.float32)
            if arr.size and float(arr.max()) <= 1.0 and float(arr.min()) >= 0.0:
                arr = arr * 255.0
            return Image.fromarray(np.clip(np.round(arr), 0.0, 255.0).astype(np.uint8), mode="L")

        if mode in ("RGBA", "LA", "PA") or ("transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg.convert("L")

        if mode == "L":
            im.load()
            return im.copy()
        return im.convert("L")


def _as_u8(gray: Image.Image | np.ndarray) -> np.ndarray:
    """Zero-copy uint8 2D view when passed a contiguous ndarray; single conversion for PIL Image."""
    if isinstance(gray, np.ndarray):
        return gray if (gray.dtype == np.uint8 and gray.flags.c_contiguous) else np.ascontiguousarray(gray, dtype=np.uint8)
    return np.asarray(gray, dtype=np.uint8)


def _gray_wh(gray: Image.Image | np.ndarray) -> tuple[int, int]:
    return (int(gray.shape[1]), int(gray.shape[0])) if isinstance(gray, np.ndarray) else gray.size


def _hist_percentile(cdf: np.ndarray, total: int, pct: float) -> float:
    """Exact linear-interpolated percentile from a 256-bin uint8 histogram CDF."""
    if total <= 1:
        return float(int(np.searchsorted(cdf, 1, side="left")))
    idx = (pct / 100.0) * (total - 1)
    i_lo = int(math.floor(idx))
    i_hi = int(math.ceil(idx))
    v_lo = int(np.searchsorted(cdf, i_lo + 1, side="left"))
    if i_lo == i_hi:
        return float(v_lo)
    v_hi = int(np.searchsorted(cdf, i_hi + 1, side="left"))
    return float(v_lo) + (idx - i_lo) * float(v_hi - v_lo)


def _strip_scanner_edge_lines(
    ink: np.ndarray, edge_px: int | None = None, *, inplace: bool = False
) -> np.ndarray:
    """Clear detached 1..edge_px physical-edge-contiguous scanner/spine lines per segment.

    Walks strictly inward from each physical image boundary (`k=0`), evaluating each contiguous
    segment locally against an inward 3px moat. Strictly detached outer specks (`conn == 0`) are
    stripped regardless of length; longer edge lines are stripped while guarding pre-cropped panel
    frames whose perpendicular corners drop straight into the moat.
    """
    H, W = ink.shape
    if edge_px is None:
        edge_px = max(3, min(8, int(round(min(H, W) * 0.004))))
    if edge_px <= 0 or H < 2 * (edge_px + 3) or W < 2 * (edge_px + 3):
        return ink if inplace else ink.copy()

    out = ink
    copied = inplace
    zero_val = False if ink.dtype == np.bool_ else 0

    def _ensure_out() -> np.ndarray:
        nonlocal out, copied
        if not copied:
            out = ink.copy()
            copied = True
        return out

    def _clear_edge_segments(strip_u: np.ndarray, moat_u: np.ndarray, clear_fn) -> None:
        # strip_u has shape (edge_px, N), ordered from physical edge (row 0) inward!
        if not (strip_u != 0).any():
            return
        edge_b = strip_u[0] != 0
        N = edge_b.size
        min_seg = max(24, int(round(0.03 * N)))

        moat_b = moat_u != 0
        moat_any = moat_b.any(axis=0)
        if N >= 3:
            moat_dil = moat_any.copy()
            moat_dil[1:] |= moat_any[:-1]
            moat_dil[:-1] |= moat_any[1:]
        else:
            moat_dil = moat_any
        moat_all = moat_b.all(axis=0)

        cleared0 = np.zeros(N, dtype=np.bool_)
        # Cluster physical-edge ink merging all <=4px gaps cleanly (including 3px gaps!)
        for s, e in cluster_indices(edge_b, max_gap=5):
            seg_len = e - s
            seg0 = edge_b[s:e]
            cnt0 = int(seg0.sum())
            if cnt0 == 0:
                continue
            conn0 = int((seg0 & moat_dil[s:e]).sum()) / float(cnt0)
            is_long = (seg_len / float(N)) >= 0.45
            # Strictly detached physical-edge specks (0px touching inward moat) are always scan artifacts
            if conn0 == 0.0:
                pass
            elif seg_len < min_seg or cnt0 < min_seg:
                continue
            elif is_long:
                if conn0 >= 0.40:
                    continue
                # Guard pre-cropped panel frames whose perpendicular corners drop straight into the moat
                c_left = moat_all[max(0, s - 2) : min(N, s + 3)].any()
                c_right = moat_all[max(0, e - 3) : min(N, e + 2)].any()
                if c_left and c_right:
                    continue
            elif conn0 >= 0.15:
                continue

            # Confirmed detached scanner edge line on row 0; propagate inward while contiguous
            clear_fn(0, s, e)
            cleared0[s:e] = True
            prev_mask = seg0
            for k in range(1, strip_u.shape[0]):
                cur = strip_u[k, s:e] != 0
                if not cur.any():
                    break
                adj = prev_mask.copy()
                if prev_mask.size >= 2:
                    adj[1:] |= prev_mask[:-1]
                    adj[:-1] |= prev_mask[1:]
                if not (cur & adj).any():
                    break
                cnt_k = int(cur.sum())
                conn_k = int((cur & moat_dil[s:e]).sum()) / float(cnt_k)
                if conn_k == 0.0 or (is_long and conn_k < 0.40) or conn_k < 0.15:
                    clear_fn(k, s, e)
                    prev_mask = cur
                else:
                    break

        # Clear strictly isolated <=4px (<=6px total) dust specks inside k=1..edge_px-1 with a 10px
        # pure-empty halo on both flanks and into the inward moat (e.g. stray 1px JPEG/scan specks).
        rem_inner = (strip_u[1:] != 0).any(axis=0)
        if rem_inner.any():
            rem_edge0 = edge_b & ~cleared0
            for s, e in cluster_indices(rem_inner, max_gap=10):
                if (e - s) <= 4 and int((strip_u[1:, s:e] != 0).sum()) <= 6:
                    h0, h1 = max(0, s - 10), min(N, e + 10)
                    if not moat_any[h0:h1].any() and not rem_edge0[h0:h1].any():
                        for k in range(1, strip_u.shape[0]):
                            clear_fn(k, s, e)

    def _clr_top(k: int, s: int, e: int) -> None:
        _ensure_out()[k, s:e] = zero_val

    def _clr_bot(k: int, s: int, e: int) -> None:
        _ensure_out()[H - 1 - k, s:e] = zero_val

    def _clr_left(k: int, s: int, e: int) -> None:
        _ensure_out()[s:e, k] = zero_val

    def _clr_right(k: int, s: int, e: int) -> None:
        _ensure_out()[s:e, W - 1 - k] = zero_val

    _clear_edge_segments(ink[:edge_px, :], ink[edge_px : edge_px + 3, :], _clr_top)
    _clear_edge_segments(ink[H - 1 : H - edge_px - 1 : -1, :], ink[H - edge_px - 3 : H - edge_px, :], _clr_bot)
    _clear_edge_segments(ink[:, :edge_px].T, ink[:, edge_px : edge_px + 3].T, _clr_left)
    _clear_edge_segments(ink[:, W - 1 : W - edge_px - 1 : -1].T, ink[:, W - edge_px - 3 : W - edge_px].T, _clr_right)
    return out


def _band_has_localized_ink(
    mask_u8: np.ndarray, axis: int, si: int, ei: int, other_dim: int, min_local_ink: int
) -> bool:
    """Reject 1D projection aliasing where scattered 2x2px margin dust across a wide page sums >= min_peak."""
    sub = (mask_u8[si:ei, :] != 0) if axis == 0 else (mask_u8[:, si:ei].T != 0)
    col_any = sub.any(axis=0)
    if not col_any.any():
        return False
    max_gap = max(8, int(round(0.012 * other_dim)))
    return any(int(sub[:, cx0:cx1].sum()) >= min_local_ink for cx0, cx1 in cluster_indices(col_any, max_gap=max_gap))


def _significant_span(
    counts: np.ndarray,
    min_peak: int,
    other_dim: int,
    *,
    mask_u8: np.ndarray | None = None,
    axis: int = 0,
) -> tuple[int, int] | None:
    """Find outer [first, last] indices of real content, ignoring noisy margins & isolated edge specks."""
    n = counts.size
    if n == 0:
        return None
    dense = counts >= 2
    if not dense.any():
        core = np.flatnonzero(counts >= min_peak)
        return (int(core[0]), int(core[-1])) if core.size else None

    # Bridge 1px gaps so multi-stroke lettering / dotted borders form coherent 1D bands
    bridged = dense.copy()
    if n >= 3:
        bridged[1:-1] |= dense[:-2] & dense[2:]

    max_band_w = max(36, int(round(0.06 * n)))
    min_band_ink = max(24, int(round(0.018 * other_dim)))
    high_peak = max(16, int(round(0.025 * other_dim)))

    # Identify substantial bands: either a primary content core (peak >= min_peak AND total ink >= min_band_ink,
    # rejecting isolated 2x8px margin dust specks!) or a compact dense peripheral text band (side-margin notes).
    # For low-peak outer bands, verify 2D spatial locality so scattered paper speckles across 1,000px never alias!
    first = -1
    last = -1
    for si, ei in find_runs(bridged, 1):
        bw = ei - si
        seg = counts[si:ei]
        tot = int(seg.sum())
        peak = int(seg.max())
        is_core = peak >= min_peak and (tot >= min_band_ink or bw >= max(6, int(round(0.006 * n))))
        is_side_note = bw <= max_band_w and tot >= min_band_ink and (tot / float(bw)) >= 2.2
        if is_core or is_side_note:
            if mask_u8 is not None and peak < high_peak:
                req_local = min_band_ink if is_side_note and not is_core else max(16, int(round(0.016 * other_dim)))
                if not _band_has_localized_ink(mask_u8, axis, si, ei, other_dim, req_local):
                    continue
            if first < 0:
                first = si
            last = ei - 1

    if first < 0:
        core = np.flatnonzero(counts >= min_peak)
        if core.size == 0:
            return None
        first, last = int(core[0]), int(core[-1])

    # Walk outward along contiguous non-zero pixels (scale-normalized) so thin attached strokes stay intact
    max_walk = max(8, int(round(0.01 * n)))
    steps = 0
    while first > 0 and counts[first - 1] > 0 and steps < max_walk:
        first -= 1
        steps += 1
    steps = 0
    while last + 1 < n and counts[last + 1] > 0 and steps < max_walk:
        last += 1
        steps += 1
    return first, last


def _trim_opposite_polarity_edges(
    arr: np.ndarray, x0: int, y0: int, x1: int, y1: int, *, main_is_dark: bool, t_white: int, pad: int
) -> tuple[int, int, int, int]:
    """Independently trim clean opposite-polarity scanner margin bars (e.g. white flatbed bar on dark bleed)."""
    sub = arr[y0:y1, x0:x1]
    sh, sw = sub.shape
    if sw < 64 or sh < 64:
        return x0, y0, x1, y1

    edge_meds = (
        float(np.median(sub[:, :4])),   # left
        float(np.median(sub[:, -4:])),  # right
        float(np.median(sub[:4, :])),   # top
        float(np.median(sub[-4:, :])),  # bottom
    )
    if main_is_dark:
        trig = [m >= 200.0 for m in edge_meds]
    else:
        trig = [m < 35.0 for m in edge_meds]
    if not any(trig):
        return x0, y0, x1, y1

    if main_is_dark:
        opp_med = max(m for m, on in zip(edge_meds, trig, strict=True) if on)
        t_eff = min(t_white, max(120, int(round(opp_med)) - 18))
        opp_u8 = np.ascontiguousarray(sub < t_eff, dtype=np.uint8)
    else:
        opp_med = min(m for m, on in zip(edge_meds, trig, strict=True) if on)
        t_dark = max(24, min(68, int(round(opp_med)) + 20))
        opp_u8 = np.ascontiguousarray(sub > t_dark, dtype=np.uint8)

    _strip_scanner_edge_lines(opp_u8, inplace=True)
    tbox, row_counts, col_counts, _, _ = box_project_u8(opp_u8, None, 0, 0, sw, sh)
    if tbox is None:
        return x0, y0, x1, y1

    nx0, ny0, nx1, ny1 = x0, y0, x1, y1
    min_bar_x, max_bar_x = max(6, int(round(0.01 * sw))), int(round(0.22 * sw))
    min_bar_y, max_bar_y = max(6, int(round(0.01 * sh))), int(round(0.22 * sh))

    def _is_pure_bar(strip: np.ndarray) -> bool:
        if strip.size == 0:
            return False
        return float((strip >= 235).mean()) >= 0.985 if main_is_dark else float((strip <= 28).mean()) >= 0.985

    if trig[0] or trig[1]:
        xs = _significant_span(col_counts, min_peak=max(2, sh // 200), other_dim=sh, mask_u8=opp_u8, axis=1)
        if xs is not None:
            if trig[0] and min_bar_x <= xs[0] <= max_bar_x and _is_pure_bar(sub[:, : max(1, xs[0] - pad)]):
                nx0 = x0 + max(0, xs[0] - pad)
            if trig[1]:
                r_bar = sw - (xs[1] + 1)
                if min_bar_x <= r_bar <= max_bar_x and _is_pure_bar(sub[:, min(sw - 1, xs[1] + 1 + pad) :]):
                    nx1 = x0 + min(sw, xs[1] + 1 + pad)
    if trig[2] or trig[3]:
        ys = _significant_span(row_counts, min_peak=max(2, sw // 200), other_dim=sw, mask_u8=opp_u8, axis=0)
        if ys is not None:
            if trig[2] and min_bar_y <= ys[0] <= max_bar_y and _is_pure_bar(sub[: max(1, ys[0] - pad), :]):
                ny0 = y0 + max(0, ys[0] - pad)
            if trig[3]:
                b_bar = sh - (ys[1] + 1)
                if min_bar_y <= b_bar <= max_bar_y and _is_pure_bar(sub[min(sh - 1, ys[1] + 1 + pad) :, :]):
                    ny1 = y0 + min(sh, ys[1] + 1 + pad)

    return nx0, ny0, nx1, ny1


def trim_margins(gray: Image.Image | np.ndarray, power: float = 1.5, pad: int = 2) -> Image.Image | np.ndarray:
    """Adaptive border margin crop (handles pure white, lifted black, yellowed scans, and thin side text)."""
    w, h = _gray_wh(gray)
    if w < 16 or h < 16:
        return gray
    arr = _as_u8(gray)
    t = int(max(1, min(254, 255.0 - 16.0 * power)))
    border = sample_border_ring(arr)
    b_med = float(np.median(border))
    main_is_dark = b_med < 40.0
    if main_is_dark:
        # Guard against tightly pre-cropped pages whose outer 1px edge IS a thin black panel frame
        # enclosing bright interior artwork (never treat a black panel border as a dark margin!).
        if w >= 32 and h >= 32:
            m_in = min(28, max(8, min(w, h) // 40))
            ring_in = sample_border_ring(arr, inset=m_in, thickness=1)
            if float(np.median(ring_in)) >= 120.0 and float((arr < 40).mean()) < 0.20:
                return gray
            ring4 = sample_border_ring(arr, inset=0, thickness=4)
            dark_ring = ring4[ring4 < 80]
            b_p98 = float(np.percentile(dark_ring, 98)) if dark_ring.size else b_med
        else:
            dark_b = border[border < 80]
            b_p98 = float(np.percentile(dark_b, 98)) if dark_b.size else b_med
        t_dark = max(24, min(68, max(int(round(b_med)) + 18, int(round(b_p98)) + 16)))
        mask_u8 = np.ascontiguousarray(arr > t_dark, dtype=np.uint8)
    elif b_med >= 170.0:
        t_eff = min(t, max(120, int(round(b_med)) - 18))
        mask_u8 = np.ascontiguousarray(arr < t_eff, dtype=np.uint8)
    else:
        return gray

    # Strip detached scanner spine/edge shadows in-place (zero extra copies!) before projection
    _strip_scanner_edge_lines(mask_u8, inplace=True)
    tbox, row_counts, col_counts, _, _ = box_project_u8(mask_u8, None, 0, 0, w, h)
    if tbox is None:
        return gray

    min_c = max(2, h // 200)
    min_r = max(2, w // 200)
    x_span = _significant_span(col_counts, min_peak=min_c, other_dim=h, mask_u8=mask_u8, axis=1)
    y_span = _significant_span(row_counts, min_peak=min_r, other_dim=w, mask_u8=mask_u8, axis=0)
    if x_span is None or y_span is None:
        return gray

    x0 = max(0, x_span[0] - pad)
    x1 = min(w, x_span[1] + 1 + pad)
    y0 = max(0, y_span[0] - pad)
    y1 = min(h, y_span[1] + 1 + pad)
    x0, y0, x1, y1 = _trim_opposite_polarity_edges(arr, x0, y0, x1, y1, main_is_dark=main_is_dark, t_white=t, pad=pad)
    if (x1 - x0) < w * 0.40 or (y1 - y0) < h * 0.40:
        return gray
    if x0 == 0 and y0 == 0 and x1 == w and y1 == h:
        return gray
    if isinstance(gray, np.ndarray):
        return np.ascontiguousarray(arr[y0:y1, x0:x1])
    return gray.crop((x0, y0, x1, y1))


def normalize_levels(gray: Image.Image | np.ndarray) -> Image.Image | np.ndarray:
    """Fast O(256) histogram-LUT clamped auto-levels + smooth lifted-black shadow-floor taper.

    - Standard / vintage scans: stretches clamped [0.5%, 97.2%] into [0, 255] when dynamic span >= 120
      with lo <= 64 and hi >= 186 (cleaning yellowed/faded vintage scans without blowing out dark pages).
    - Dark pages / covers with lifted scanner haze (post-stretch median <= 48 and p10 in [10, 38]):
      smoothly anchors lifted near-black background toward pure black below gray=50, tapering linearly
      to zero by gray=90 so highlights, moons, and white titles remain 100% untouched.
    """
    w, h = _gray_wh(gray)
    total = w * h
    if total == 0:
        return gray

    arr = _as_u8(gray)
    hist = hist_u8_rect(arr, 0, 0, w, h)
    cdf = np.cumsum(hist)
    lo = _hist_percentile(cdf, total, 0.5)
    hi = _hist_percentile(cdf, total, 97.2)

    x = np.arange(256, dtype=np.float32)
    lut_f = x.copy()
    changed = False

    if (hi - lo) >= 120.0 and lo <= 64.0 and hi >= 186.0:
        lo_c = min(lo, 56.0)
        hi_c = max(hi, 196.0)
        if hi_c - lo_c > 1.0 and (lo_c > 0.0 or hi_c < 255.0):
            lut_f = np.clip((lut_f - np.float32(lo_c)) * np.float32(255.0 / (hi_c - lo_c)), 0.0, 255.0)
            changed = True

    # Check post-stretch shadow plateau (works even on dark covers that contain bright white art/titles!)
    med_in = _hist_percentile(cdf, total, 50.0)
    med_post = float(lut_f[min(255, max(0, int(round(med_in))))])
    if med_post <= 48.0:
        p10_in = _hist_percentile(cdf, total, 10.0)
        p10_post = float(lut_f[min(255, max(0, int(round(p10_in))))])
        if 10.0 <= p10_post <= 38.0:
            raw_shift = (
                max(p10_post - 2.0, med_post - 6.0)
                if (med_post - p10_post) <= 10.0
                else (p10_post - 2.0)
            )
            shift = min(raw_shift, 28.0)
            if shift > 2.0:
                taper = np.clip((np.float32(90.0) - lut_f) / np.float32(40.0), 0.0, 1.0)
                lut_f = np.clip(lut_f - np.float32(shift) * taper, 0.0, 255.0)
                changed = True

    if not changed:
        return gray
    lut = lut_f.astype(np.uint8)
    out = lut_apply_u8(arr, lut)
    return out if isinstance(gray, np.ndarray) else Image.fromarray(out, mode="L")


def _find_best_vertical_seam(arr: np.ndarray, target_x: float, lo: int, hi: int) -> tuple[int, bool]:
    w = arr.shape[1]
    lo = max(1, lo)
    hi = min(w - 2, hi)
    if hi < lo:
        return int(round(target_x)), False
    band = arr[:, lo : hi + 1]
    white_frac = (band >= 235).mean(axis=0)
    black_frac = (band <= 25).mean(axis=0)
    unif = np.maximum(white_frac, black_frac)
    center_pen = np.abs(np.arange(lo, hi + 1) - target_x) / float(w)
    score = unif - 0.8 * center_pen
    best_idx = int(np.argmax(score))
    return lo + best_idx, float(unif[best_idx]) >= 0.90


def _bubble_flank_half(W: int) -> int:
    """Scale-normalized horizontal flank half-width for vertical fold speech-bubble detection."""
    return max(12, min(32, int(round(0.012 * W))))


def _col_slices_bubble(arr: np.ndarray, x: int) -> bool:
    """High-precision detector for a multi-line white speech bubble / caption box straddling vertical fold `x`.

    Requires >= 3 uniform-height horizontal text bands separated by pure-white inter-line gaps,
    with crisp letter-stroke density, horizontal transitions, AND internal vertical stroke variation
    on BOTH flanks over a clean paper-white background (low midtone). Rejects crosshatching,
    solid/dashed speedlines, hair, clothing folds, and halftone shading.
    """
    H, W = arr.shape
    half = _bubble_flank_half(W)
    min_flank = min(14, max(8, half - 4))
    x0, x1 = max(0, x - half), min(W, x + half + 1)
    if x1 - x0 < 2 * min_flank + 1 or H < 60:
        return False
    strip = arr[:, x0:x1]
    rel_x = x - x0
    dark = strip < 140
    mid = (strip >= 140) & (strip < 228)
    white_row = (strip >= 230).sum(axis=1) >= (strip.shape[1] - 1)

    page_scale = max(0.5, min(2.0, max(H, W * 0.5) / REF_PAGE_DIM))
    min_lh = max(4, int(round(7 * min(1.0, page_scale))))
    max_lh = max(38, int(round(38 * page_scale)))
    max_gap = max(26, int(round(26 * page_scale)))
    win = max(100, min(H, int(round(150 * max(1.0, page_scale)))))
    step = max(20, win // 5)

    for y0 in range(0, max(1, H - win + 1), step):
        y1 = min(H, y0 + win)
        w_sub = strip[y0:y1]
        if float((w_sub >= 230).mean()) < 0.48:
            continue
        if float(mid[y0:y1].mean()) > 0.12:
            continue
        wr = white_row[y0:y1]
        if float(wr.mean()) < 0.12:
            continue
        lines: list[tuple[int, int, int]] = []
        for i, j in find_runs(~wr, min_lh):
            lh = j - i
            if lh <= max_lh:
                l_band = dark[y0 + i : y0 + j, :rel_x]
                r_band = dark[y0 + i : y0 + j, rel_x + 1 :]
                if l_band.shape[1] >= min_flank and r_band.shape[1] >= min_flank:
                    ld = float(l_band.mean())
                    rd = float(r_band.mean())
                    tl = float((l_band[:, 1:] != l_band[:, :-1]).mean())
                    tr = float((r_band[:, 1:] != r_band[:, :-1]).mean())
                    vl = float((l_band[1:, :] != l_band[:-1, :]).mean())
                    vr = float((r_band[1:, :] != r_band[:-1, :]).mean())
                    if (
                        0.16 <= ld <= 0.62
                        and 0.16 <= rd <= 0.62
                        and tl >= 0.06
                        and tr >= 0.06
                        and vl >= 0.005
                        and vr >= 0.005
                    ):
                        lines.append((i, j, lh))
        if len(lines) >= 3:
            lhs = [lh for _, _, lh in lines]
            gaps = [lines[k + 1][0] - lines[k][1] for k in range(len(lines) - 1)]
            if max(lhs) <= 2.3 * min(lhs) and all(1 <= g <= max_gap for g in gaps):
                return True
    return False


def _shift_seam_off_bubble(arr: np.ndarray, mid: int, lo_lim: int, hi_lim: int) -> tuple[int, bool, bool]:
    """If binding fold `mid` slices or grazes a speech bubble, shift `mid` cleanly past the bubble's
    outer edge within `[lo_lim, hi_lim]`.

    Uses a scale-normalized `±(half + 4)px` clearance kernel around each candidate cut position
    (matching `_col_slices_bubble`'s flank radius plus border margin, so `not _is_clear(p)` is the
    exact morphological dilation `[bx0 - 4, bx1 + 4]` of every bubble). This guarantees word-space
    gaps inside a bubble, edges near `mid`, wide bubbles exceeding `[lo_lim, hi_lim]`, and flanking
    adjacent bubbles are never sliced with zero overlap.
    Returns `(adjusted_mid, shifted, seam_is_bubble_clear)`.
    """
    W = arr.shape[1]
    pad_clear = _bubble_flank_half(W) + 4
    q3 = (3 * pad_clear) // 4
    q2 = pad_clear // 2
    offsets = (-pad_clear, -q3, -q2, -4, 0, 4, q2, q3, pad_clear)
    cache: dict[int, bool] = {}

    def _hit(x: int) -> bool:
        if x < 0 or x >= W:
            return False
        res = cache.get(x)
        if res is None:
            res = _col_slices_bubble(arr, x)
            cache[x] = res
        return res

    def _is_clear(p: int) -> bool:
        if p - pad_clear < 0 or p + pad_clear >= W:
            return False
        return not any(_hit(p + k) for k in offsets)

    if _is_clear(mid):
        return mid, False, True

    max_r = max(mid - lo_lim, hi_lim - mid)
    for d in range(6, max_r + 1, 6):
        if mid - d >= lo_lim and _is_clear(mid - d):
            return mid - d, True, True
        if mid + d <= hi_lim and _is_clear(mid + d):
            return mid + d, True, True
    return mid, False, False


def split_spread_smart(gray: Image.Image | np.ndarray, rtl: bool = True) -> list[Image.Image | np.ndarray]:
    """Split a double-page (or 3-page foldout) spread along the quietest binding seam(s).

    - Automatically shifts a binding seam off any straddling multi-line speech bubble (within 42%..58%)
      so dialogue near the center fold is never truncated mid-word — even across white center gutters.
    - Adds a subtle 1.2% overlap ONLY when continuous artwork (or an unshiftable wide bubble) crosses a fold.
    """
    is_arr = isinstance(gray, np.ndarray)
    w, h = _gray_wh(gray)
    arr = _as_u8(gray)

    def _slice_x(a: int, b: int) -> Image.Image | np.ndarray:
        return np.ascontiguousarray(arr[:, a:b]) if is_arr else gray.crop((a, 0, b, h))

    if w < 16 or h < 2:
        mid = max(1, w // 2)
        left = _slice_x(0, mid)
        right = _slice_x(mid, w) if mid < w else left
        return [right, left] if rtl else [left, right]

    # 3-page panoramic foldout (w > 2.15 * h) -> split into 3 smart pages
    if w > h * 2.15 and w >= 48:
        c1, clean1 = _find_best_vertical_seam(arr, w / 3.0, int(w * 0.30), int(w * 0.37))
        c2, clean2 = _find_best_vertical_seam(arr, 2.0 * w / 3.0, int(w * 0.63), int(w * 0.70))
        c1, sh1, clr1 = _shift_seam_off_bubble(arr, c1, max(1, int(w * 0.27)), min(w - 2, int(w * 0.40)))
        c2, sh2, clr2 = _shift_seam_off_bubble(arr, c2, max(c1 + 4, int(w * 0.60)), min(w - 2, int(w * 0.73)))
        ov1 = 0 if (sh1 or (clean1 and clr1)) else int(round(w * 0.012))
        ov2 = 0 if (sh2 or (clean2 and clr2)) else int(round(w * 0.012))
        p_left = _slice_x(0, min(w, c1 + ov1))
        p_mid = _slice_x(max(0, c1 - ov1), min(w, c2 + ov2))
        p_right = _slice_x(max(0, c2 - ov2), w)
        return [p_right, p_mid, p_left] if rtl else [p_left, p_mid, p_right]

    mid, clean_seam = _find_best_vertical_seam(arr, w / 2.0, int(w * 0.47), int(w * 0.53))
    mid, shifted, mid_clear = _shift_seam_off_bubble(arr, mid, max(1, int(w * 0.42)), min(w - 2, int(w * 0.58)))
    # When shifted directly to a bubble's outer edge, use 0 overlap so the other half doesn't get a chopped edge
    ov = 0 if (shifted or (clean_seam and mid_clear)) else int(round(w * 0.012))
    left = _slice_x(0, min(w, mid + ov))
    right = _slice_x(max(0, mid - ov), w)
    return [right, left] if rtl else [left, right]


def estimate_skew_angle(gray: Image.Image | np.ndarray) -> float:
    """Fast (~1–2 ms) small-angle skew detector for crooked book scans (±0.6°..±3.8°).

    Returns a non-zero correction angle ONLY when a global rotation produces a dramatic jump in
    clean orthogonal horizontal gutters (preventing false triggers on intentionally slanted art
    or continuous ultra-tall webtoon strips).
    """
    w, h = _gray_wh(gray)
    if w < 180 or h < 220 or h < w * 1.15 or h > w * 2.5:
        return 0.0
    tw = 320
    th = max(1, int(round(tw * h / float(w))))
    src_im = gray if isinstance(gray, Image.Image) else Image.fromarray(_as_u8(gray), mode="L")
    sm = src_im.resize((tw, th), Image.Resampling.BILINEAR)
    sm_a = np.asarray(sm, dtype=np.uint8)

    # Determine page gutter background first so content-density check works on BOTH white & black gutters
    border = sample_border_ring(sm_a, inset=0, thickness=4)
    fill_bg = 0 if float(np.median(border)) < 40.0 else 255
    content_frac = float((sm_a > 32).mean()) if fill_bg == 0 else float((sm_a < 205).mean())
    if not (0.08 <= content_frac <= 0.94):
        return 0.0

    # Measure clean horizontal gutter rows inside the middle 80% of page height
    y_lo, y_hi = int(0.10 * th), int(0.90 * th)

    def _gutter_score(arr_u8: np.ndarray) -> int:
        mid_band = arr_u8[y_lo:y_hi, :]
        if fill_bg == 0:
            return int(((mid_band > 32).mean(axis=1) <= 0.015).sum())
        return int(((mid_band < 205).mean(axis=1) <= 0.015).sum())

    base_score = _gutter_score(sm_a)
    best_ang = 0.0
    best_score = base_score
    # Dense 0.4-degree coarse sweep removes half-grid blind spots on 3-row pages
    coarse_angles = [step * 0.4 for step in (-9, -8, -7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7, 8, 9)]
    c_scores = skew_gutter_scores_u8(sm_a, y_lo, y_hi, fill_bg, coarse_angles)
    if c_scores is not None:
        for ang, sc in zip(coarse_angles, c_scores, strict=True):
            if sc > best_score:
                best_score = sc
                best_ang = ang
    else:
        for ang in coarse_angles:
            rot = sm.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=fill_bg)
            sc = _gutter_score(np.asarray(rot, dtype=np.uint8))
            if sc > best_score:
                best_score = sc
                best_ang = ang

    if best_ang == 0.0 or best_score <= base_score + 2:
        return 0.0

    # Fine-tune within ±0.2° around best coarse angle BEFORE applying the strict acceptance gate
    refined_ang = best_ang
    refined_score = best_score
    fine_angles = [round(best_ang + delta, 2) for delta in (-0.2, -0.1, 0.1, 0.2)]
    f_scores = skew_gutter_scores_u8(sm_a, y_lo, y_hi, fill_bg, fine_angles)
    if f_scores is not None:
        for ang, sc in zip(fine_angles, f_scores, strict=True):
            if sc > refined_score:
                refined_score = sc
                refined_ang = ang
    else:
        for ang in fine_angles:
            rot = sm.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=fill_bg)
            sc = _gutter_score(np.asarray(rot, dtype=np.uint8))
            if sc > refined_score:
                refined_score = sc
                refined_ang = ang

    if refined_score < base_score + 10 or refined_score < int(round(2.2 * max(4, base_score))):
        return 0.0
    return refined_ang


def is_blank_page(gray: Image.Image | np.ndarray) -> bool:
    """Return True ONLY when a page is effectively uniform blank paper or solid black (scanner separator).

    Samples an inset interior via a single-pass C histogram (ignoring outer 2.5% scanner spine
    shadows) and verifies low variance (std < 4.5), tight histogram tail (p005 >= p50 - 20 /
    p995 <= p50 + 20), AND fewer than 64 crisp ink pixels so real scanned blank flyleaves are
    skipped while pale embossed covers, starry dark skies, and minimalist title pages are preserved.
    """
    w, h = _gray_wh(gray)
    if w <= 0 or h <= 0:
        return True
    arr = _as_u8(gray)
    if min(w, h) >= 120:
        m = min(28, int(round(0.025 * min(w, h))))
        hist = hist_u8_rect(arr, m, m, w - m, h - m)
        total = (w - 2 * m) * (h - 2 * m)
    else:
        hist = hist_u8_rect(arr, 0, 0, w, h)
        total = w * h
    if total <= 0:
        return True

    vals = np.arange(256, dtype=np.float64)
    mean = float(np.dot(hist, vals)) / float(total)
    var = float(np.dot(hist, (vals - mean) ** 2)) / float(total)
    if var >= 4.5 * 4.5:
        return False

    cdf = np.cumsum(hist)
    p50 = _hist_percentile(cdf, total, 50.0)
    max_ink_px = max(24, min(180, int(round(total * 0.00003))))
    if p50 >= 185.0:
        p005 = _hist_percentile(cdf, total, 0.5)
        if p005 < p50 - 20.0:
            return False
        ink_thr = min(190, max(100, int(round(p50)) - 65))
        return int(hist[:ink_thr].sum()) < max_ink_px
    if p50 <= 40.0:
        p995 = _hist_percentile(cdf, total, 99.5)
        if p995 > p50 + 20.0:
            return False
        ink_thr = max(65, min(155, int(round(p50)) + 65))
        return int(hist[ink_thr + 1 :].sum()) < max_ink_px
    return False


@dataclass(frozen=True, slots=True)
class _FolioSpec:
    """Scale-invariant geometric parameters for bottom-margin print folio detection."""

    W: int
    H: int
    cx0: int
    cy0: int
    cx1: int
    cw: int
    zy0: int
    zy1: int
    x_zones: tuple[tuple[int, int], ...]
    moat_h: int
    min_fh: int
    max_fh: int
    max_fw: int
    min_border_run: int
    border_search: int
    dust_px: int
    side_dust: int
    max_gap: int
    b_skip_max: int
    dark_b_skip_max: int
    below_pad: int
    vy_pad: int
    erase_pad: int
    edge_g: int
    dark_bg: bool


def _has_bottom_panel_edge(
    scan_ink: np.ndarray,
    spec: _FolioSpec,
    fbox: tuple[int, int, int, int],
    *,
    side_pad: int,
    inner_pad: int,
) -> bool:
    """Verify a genuine horizontal panel BOTTOM edge sits cleanly above a bottom-margin folio.

    Requires:
    1. A contiguous horizontal ink run `[ax0, ax1]` of length >= `spec.min_border_run` above `fy0`.
    2. Empty outer margin (`< 12%` ink) directly beneath `[ax0, ax1]` (tolerating scaled scan tilt
       on white paper and anti-aliased 1–2px overhang on dark-bg pages) — rejecting solid adjacent panels.
    3. Zero intervening text/artwork between that border and `fy0` directly above the folio
       (rejecting speech-bubble words like `MADE / IT!!`, stacked logos, and interior art).
    4. Clean outer bottom margin below `fy1` locally under the folio and nearby border segment
       (`< 2.5%`), plus `< 12%` across the full border span (rejecting interior marks above lower panels
       while tolerating distant page-center spine bleed).
    """
    fx0, fy0, fx1, fy1 = fbox
    bx0 = max(spec.cx0, fx0 - int(round(0.32 * spec.cw)))
    bx1 = min(spec.cx1, fx1 + int(round(0.32 * spec.cw)))
    by0 = max(spec.cy0, fy0 - spec.border_search)
    by1 = max(spec.cy0, fy0 - spec.moat_h + 1)
    if by1 <= by0 or bx1 - bx0 < spec.min_border_run:
        return False

    ab_x0 = max(0, fx0 - max(3, inner_pad // 2))
    ab_x1 = min(spec.W, fx1 + max(3, inner_pad // 2))
    max_ab = 0 if spec.dark_bg else max(4, spec.dust_px // 2)
    lx0 = max(0, fx0 - side_pad)
    rx1 = min(spec.W, fx1 + side_pad)
    by_below = fy1 + spec.below_pad

    for row_y in range(by1 - 1, by0 - 1, -1):
        row = scan_ink[row_y, bx0:bx1]
        if int(row.sum()) < spec.min_border_run:
            continue
        for s, e in cluster_indices(row, max_gap=spec.max_gap):
            if (e - s) < spec.min_border_run:
                continue
            ax0, ax1 = bx0 + s, bx0 + e
            gap_y = fy0 - row_y
            b_skip = (
                min(spec.dark_b_skip_max, max(1, gap_y // 6))
                if spec.dark_bg
                else min(spec.b_skip_max, max(1, gap_y // 3))
            )
            cy_lo = row_y + b_skip
            cy_hi = min(fy0, cy_lo + max(3, spec.moat_h + 1))
            if cy_hi <= cy_lo:
                cy_lo, cy_hi = row_y + 1, fy0
            if cy_hi <= cy_lo or float(scan_ink[cy_lo:cy_hi, ax0:ax1].mean()) >= 0.12:
                continue
            if fy0 > row_y + b_skip and int(scan_ink[row_y + b_skip : fy0, ab_x0:ab_x1].sum()) > max_ab:
                continue
            if by_below < spec.H:
                if float(scan_ink[by_below : spec.H, lx0:rx1].mean()) >= 0.025:
                    continue
                nb0, nb1 = max(ax0, fx0 - 2 * side_pad), min(ax1, fx1 + 2 * side_pad)
                if nb1 > nb0 and float(scan_ink[by_below : spec.H, nb0:nb1].mean()) >= 0.025:
                    continue
                below_span = scan_ink[by_below : spec.H, ax0:ax1]
                if float(below_span.mean()) >= 0.12 or float(below_span.any(axis=0).mean()) >= 0.15:
                    continue
            return True
    return False


def _find_folios_in_bottom_margin(
    scan_ink: np.ndarray,
    spec: _FolioSpec,
) -> list[tuple[int, int, int, int]]:
    """Locate verified bottom-margin folio boxes using 2D connected components.

    Using 2D CCs instead of 1D zone-wide row projection isolates corner folios (e.g. `13`) even when
    a speech bubble or panel bleed protrudes into the bottom margin 20-30px away in the same zone,
    while enforcing true bottom-panel-edge & physical-margin invariants against interior dialogue/art.
    """
    strip = np.ascontiguousarray(scan_ink[spec.zy0 : spec.zy1, spec.cx0 : spec.cx1], dtype=np.uint8)
    _labels, bboxes, total_cc = cc_label_u8(strip, max_bboxes=65536)
    if total_cc == 0 or bboxes.shape[0] == 0:
        return []

    # Vectorized compact glyph filtering inside left/right/center folio zones (exact integer midpoints)
    bw_a = bboxes[:, 2] - bboxes[:, 0]
    bh_a = bboxes[:, 3] - bboxes[:, 1]
    keep = (bh_a <= spec.max_fh) & (bw_a <= spec.max_fw) & (bboxes[:, 4] >= 3)
    if not keep.any():
        return []
    mid_x2 = 2 * spec.cx0 + bboxes[:, 0] + bboxes[:, 2]
    zmask = np.zeros(bboxes.shape[0], dtype=np.bool_)
    for zx0, zx1 in spec.x_zones:
        zmask |= (mid_x2 >= 2 * zx0) & (mid_x2 <= 2 * zx1)
    cand = bboxes[keep & zmask]
    if cand.shape[0] == 0:
        return []

    # Sort by gx0 ascending for exact O(N log N) sweep-line union-find (C11 fast path + bit-exact Python fallback!)
    order = np.argsort(cand[:, 0], kind="mergesort")
    cand = cand[order]
    cx0_off, zy0_off = spec.cx0, spec.zy0
    roots = folio_cluster_bboxes(cand, spec.max_fh)
    uniq_roots, inv = np.unique(roots, return_inverse=True)
    n_cl = uniq_roots.size
    c_x0 = np.full(n_cl, 1 << 30, dtype=np.int32)
    c_y0 = np.full(n_cl, 1 << 30, dtype=np.int32)
    c_x1 = np.zeros(n_cl, dtype=np.int32)
    c_y1 = np.zeros(n_cl, dtype=np.int32)
    c_area = np.zeros(n_cl, dtype=np.int64)
    np.minimum.at(c_x0, inv, cand[:, 0])
    np.minimum.at(c_y0, inv, cand[:, 1])
    np.maximum.at(c_x1, inv, cand[:, 2])
    np.maximum.at(c_y1, inv, cand[:, 3])
    np.add.at(c_area, inv, cand[:, 4])
    c_fw = c_x1 - c_x0
    c_fh = c_y1 - c_y0
    plausible = np.flatnonzero(
        (c_fh >= spec.min_fh) & (c_fh <= spec.max_fh)
        & (c_fw >= 4) & (c_fw <= spec.max_fw)
        & (c_fw <= 3.2 * c_fh)
    )
    cluster_boxes = [
        (
            cx0_off + int(c_x0[k]),
            zy0_off + int(c_y0[k]),
            cx0_off + int(c_x1[k]),
            zy0_off + int(c_y1[k]),
            int(c_area[k]),
        )
        for k in plausible.tolist()
    ]

    erase_boxes: list[tuple[int, int, int, int]] = []
    for fx0, fy0, fx1, fy1, tot_area in cluster_boxes:
        fw, fh = fx1 - fx0, fy1 - fy0
        if not (spec.min_fh <= fh <= spec.max_fh) or not (4 <= fw <= spec.max_fw) or fw > 3.2 * fh:
            continue
        if tot_area < spec.dust_px and fw <= 4:
            continue
        # Print folios sit inside horizontal margins, never cropped flush against raw left/right edges
        if fx0 < spec.edge_g or fx1 > spec.W - spec.edge_g:
            continue

        # Horizontal moat proportional to both page width and folio height:
        # strictly zero ink right next to the folio (blocking adjacent kanji/art), scaled stray dust in outer pad.
        vy0 = max(0, fy0 - min(spec.vy_pad, max(0, spec.moat_h - 1)))
        vy1 = min(spec.H, fy1 + spec.vy_pad)
        side_pad = max(12, int(round(max(0.025 * spec.cw, 1.5 * fh))))
        inner_pad = min(side_pad, max(5, int(round(0.4 * fh))))
        lx0 = max(0, fx0 - side_pad)
        rx1 = min(spec.W, fx1 + side_pad)
        if fx0 > lx0 and (
            scan_ink[vy0:vy1, max(0, fx0 - inner_pad) : fx0].any()
            or int(scan_ink[vy0:vy1, lx0:fx0].sum()) > spec.side_dust
        ):
            continue
        if rx1 > fx1 and (
            scan_ink[vy0:vy1, fx1 : min(spec.W, fx1 + inner_pad)].any()
            or int(scan_ink[vy0:vy1, fx1:rx1].sum()) > spec.side_dust
        ):
            continue

        # Outermost check (allowing <dust_px specks below) + inward pure-background moat
        if fy1 < spec.H and int(scan_ink[fy1 : spec.H, lx0:rx1].sum()) >= spec.dust_px:
            continue
        if fy0 < spec.moat_h or scan_ink[fy0 - spec.moat_h : fy0, lx0:rx1].any():
            continue

        # Typography ink density check (reject faint noise or solid filled blocks)
        dens = float(scan_ink[fy0:fy1, fx0:fx1].mean())
        if not (0.08 <= dens <= 0.88):
            continue

        # Strictly outside-panel-frame verification: true horizontal panel bottom edge above folio
        if _has_bottom_panel_edge(scan_ink, spec, (fx0, fy0, fx1, fy1), side_pad=side_pad, inner_pad=inner_pad):
            ep = spec.erase_pad
            erase_boxes.append((max(0, fx0 - ep), max(0, fy0 - ep), min(spec.W, fx1 + ep), min(spec.H, fy1 + ep)))
    return erase_boxes


def prune_page_numbers(gray: Image.Image | np.ndarray) -> Image.Image | np.ndarray:
    """Cleanly erase floating print folio / page numbers in the outer bottom margin before cropping.

    Uses 2D connected components inside the bottom margin strip to isolate compact print folios
    surrounded on all 4 sides by a pure-background moat strictly OUTSIDE a continuous straight
    horizontal panel border. Handles pure white, yellowed vintage paper (`b_med >= 165`), solid
    black margins (`b_med < 40`), 1-4px scanner edge lines, protruding speech bubbles beside a
    corner folio, and stray 1px dust specks while preserving kanji, credits, headers, and art.
    """
    W, H = _gray_wh(gray)
    if W < 200 or H < 280 or H > W * 2.5:
        return gray

    arr = _as_u8(gray)
    b_med = float(np.median(sample_border_ring(arr, inset=0, thickness=4)))
    dark_bg = b_med < 40.0
    if dark_bg:
        bg_fill = int(max(0, min(20, round(b_med))))
        ink = arr > max(55, int(round(b_med)) + 45)
    elif b_med >= 165.0:
        bg_fill = int(max(165, min(255, round(b_med))))
        ink_thr = min(200, max(110, int(round(b_med)) - 22))
        ink = arr < ink_thr
    else:
        return gray

    # Surgically ignore detached scanner edge/spine lines & project bounds in one single C11 pass!
    ink_u8 = np.ascontiguousarray(ink, dtype=np.uint8)
    _strip_scanner_edge_lines(ink_u8, inplace=True)
    tbox, row_sums, _, _, _ = box_project_u8(ink_u8, None, 0, 0, W, H)
    if tbox is None:
        return gray
    cx0, cy0, cx1, cy1 = tbox
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw < 140 or ch < 200 or (float(row_sums[cy0:cy1].sum()) / float(cw * ch)) < 0.04:
        return gray
    scan_ink = ink_u8 != 0

    dpi_scale = max(0.45, max(W, H) / REF_PAGE_DIM)
    moat_h = max(2, int(round(0.0020 * ch)))
    min_fh = max(5, int(round(0.0075 * ch)))
    max_fh = max(12, int(round(0.028 * ch)))
    max_fw = max(24, int(round(0.075 * cw)))
    min_border_run = max(24, int(round(0.12 * cw)))
    border_search = max(18, int(round(0.06 * ch)))
    dust_px = max(8, min(64, int(round(0.000012 * cw * ch))))
    x_zones = (
        (cx0, min(cx1, cx0 + int(round(0.26 * cw)))),
        (max(cx0, cx1 - int(round(0.26 * cw))), cx1),
        (cx0 + int(round(0.39 * cw)), cx0 + int(round(0.61 * cw))),
    )

    zone_h = max(32, int(round(0.13 * ch)))
    zy0, zy1 = max(cy0, cy1 - zone_h), cy1
    spec = _FolioSpec(
        W=W,
        H=H,
        cx0=cx0,
        cy0=cy0,
        cx1=cx1,
        cw=cw,
        zy0=zy0,
        zy1=zy1,
        x_zones=x_zones,
        moat_h=moat_h,
        min_fh=min_fh,
        max_fh=max_fh,
        max_fw=max_fw,
        min_border_run=min_border_run,
        border_search=border_search,
        dust_px=dust_px,
        side_dust=max(3, int(round(3 * dpi_scale * dpi_scale))),
        max_gap=max(3, int(round(3 * dpi_scale))),
        b_skip_max=max(2, int(round(3 * dpi_scale))),
        dark_b_skip_max=max(2, int(round(2 * dpi_scale))),
        below_pad=max(2, int(round(4 * dpi_scale))),
        vy_pad=max(2, int(round(3 * dpi_scale))),
        erase_pad=max(2, int(round(2 * dpi_scale))),
        edge_g=max(3, int(round(0.0025 * min(W, H)))),
        dark_bg=dark_bg,
    )
    erase_boxes = _find_folios_in_bottom_margin(scan_ink, spec) if zy1 - zy0 > moat_h + min_fh else []

    if not erase_boxes:
        return gray
    out = arr.copy()
    for ex0, ey0, ex1, ey1 in erase_boxes:
        out[ey0:ey1, ex0:ex1] = bg_fill
    return out if isinstance(gray, np.ndarray) else Image.fromarray(out, mode="L")
