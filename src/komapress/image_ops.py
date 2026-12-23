"""Image decoding, adaptive margin cropping, histogram-LUT level normalization, and spread splitting."""

from __future__ import annotations

import io
import math
import re

import numpy as np
from PIL import Image, ImageFile, ImageOps

from komapress._native import box_project_u8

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
            return im.copy()
        return im.convert("L")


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


def trim_margins(gray: Image.Image, power: float = 1.5, pad: int = 2) -> Image.Image:
    """Adaptive border margin crop (handles pure white, solid black, and yellowed vintage scans)."""
    w, h = gray.size
    if w < 16 or h < 16:
        return gray
    arr = np.asarray(gray, dtype=np.uint8)
    t = int(max(1, min(254, 255.0 - 16.0 * power)))
    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    b_med = float(np.median(border))
    if b_med < 40.0:
        mask_u8 = np.ascontiguousarray(arr > 24, dtype=np.uint8)
    elif b_med >= 170.0:
        t_eff = min(t, max(120, int(round(b_med)) - 18))
        mask_u8 = np.ascontiguousarray(arr < t_eff, dtype=np.uint8)
    else:
        return gray

    tbox, row_counts, col_counts, _, _ = box_project_u8(mask_u8, None, 0, 0, w, h)
    if tbox is None:
        return gray

    min_c = max(2, h // 200)
    min_r = max(2, w // 200)
    xs = np.flatnonzero(col_counts >= min_c)
    ys = np.flatnonzero(row_counts >= min_r)
    if xs.size == 0 or ys.size == 0:
        return gray

    x0 = max(0, int(xs[0]) - pad)
    x1 = min(w, int(xs[-1]) + 1 + pad)
    y0 = max(0, int(ys[0]) - pad)
    y1 = min(h, int(ys[-1]) + 1 + pad)
    if (x1 - x0) < w * 0.40 or (y1 - y0) < h * 0.40:
        return gray
    if x0 == 0 and y0 == 0 and x1 == w and y1 == h:
        return gray
    return gray.crop((x0, y0, x1, y1))


def normalize_levels(gray: Image.Image) -> Image.Image:
    """Fast O(256) histogram-LUT clamped auto-levels + smooth lifted-black shadow-floor taper.

    - Standard / vintage scans: stretches clamped [0.5%, 97.2%] into [0, 255] when dynamic span >= 120
      with lo <= 64 and hi >= 186 (cleaning yellowed/faded vintage scans without blowing out dark pages).
    - Dark pages / covers with lifted scanner haze (post-stretch median <= 48 and p10 in [10, 38]):
      smoothly anchors lifted near-black background toward pure black below gray=50, tapering linearly
      to zero by gray=90 so highlights, moons, and white titles remain 100% untouched.
    """
    w, h = gray.size
    total = w * h
    if total == 0:
        return gray

    hist = np.asarray(gray.histogram()[:256], dtype=np.int64)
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
    return gray.point(lut.tolist())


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


def split_spread_smart(gray: Image.Image, rtl: bool = True) -> list[Image.Image]:
    """Split a double-page (or 3-page foldout) spread along the quietest binding seam(s).

    Adds a subtle 1.2% overlap ONLY when artwork crosses a fold (seam uniformity < 90%).
    """
    w, h = gray.size
    if w < 16 or h < 2:
        mid = max(1, w // 2)
        left = gray.crop((0, 0, mid, h))
        right = gray.crop((mid, 0, w, h)) if mid < w else left
        return [right, left] if rtl else [left, right]

    arr = np.asarray(gray, dtype=np.uint8)

    # 3-page panoramic foldout (w > 2.15 * h) -> split into 3 smart pages
    if w > h * 2.15 and w >= 48:
        c1, clean1 = _find_best_vertical_seam(arr, w / 3.0, int(w * 0.30), int(w * 0.37))
        c2, clean2 = _find_best_vertical_seam(arr, 2.0 * w / 3.0, int(w * 0.63), int(w * 0.70))
        ov1 = 0 if clean1 else int(round(w * 0.012))
        ov2 = 0 if clean2 else int(round(w * 0.012))
        p_left = gray.crop((0, 0, min(w, c1 + ov1), h))
        p_mid = gray.crop((max(0, c1 - ov1), 0, min(w, c2 + ov2), h))
        p_right = gray.crop((max(0, c2 - ov2), 0, w, h))
        return [p_right, p_mid, p_left] if rtl else [p_left, p_mid, p_right]

    mid, clean_seam = _find_best_vertical_seam(arr, w / 2.0, int(w * 0.47), int(w * 0.53))
    ov = 0 if clean_seam else int(round(w * 0.012))
    left = gray.crop((0, 0, min(w, mid + ov), h))
    right = gray.crop((max(0, mid - ov), 0, w, h))
    return [right, left] if rtl else [left, right]
