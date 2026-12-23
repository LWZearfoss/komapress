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


def _col_slices_bubble(arr: np.ndarray, x: int) -> bool:
    """High-precision detector for a multi-line white speech bubble / caption box straddling vertical fold `x`.

    Requires >= 3 uniform-height horizontal text bands separated by pure-white inter-line gaps,
    with crisp letter-stroke density, horizontal transitions, AND internal vertical stroke variation
    on BOTH flanks over a clean paper-white background (low midtone). Rejects crosshatching,
    solid/dashed speedlines, hair, clothing folds, and halftone shading.
    """
    H, W = arr.shape
    half = 24
    x0, x1 = max(0, x - half), min(W, x + half + 1)
    if x1 - x0 < 40 or H < 90:
        return False
    strip = arr[:, x0:x1]
    rel_x = x - x0
    dark = strip < 140
    mid = (strip >= 140) & (strip < 228)
    white_row = (strip >= 230).sum(axis=1) >= (strip.shape[1] - 1)
    win = 150
    for y0 in range(0, max(1, H - win + 1), 30):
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
        i = 0
        n = len(wr)
        while i < n:
            if wr[i]:
                i += 1
                continue
            j = i
            while j < n and not wr[j]:
                j += 1
            lh = j - i
            if 7 <= lh <= 38:
                l_band = dark[y0 + i : y0 + j, :rel_x]
                r_band = dark[y0 + i : y0 + j, rel_x + 1 :]
                if l_band.shape[1] >= 14 and r_band.shape[1] >= 14:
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
            i = j
        if len(lines) >= 3:
            lhs = [lh for _, _, lh in lines]
            gaps = [lines[k + 1][0] - lines[k][1] for k in range(len(lines) - 1)]
            if max(lhs) <= 2.3 * min(lhs) and all(1 <= g <= 26 for g in gaps):
                return True
    return False


def _shift_seam_off_bubble(arr: np.ndarray, mid: int, lo_lim: int, hi_lim: int) -> tuple[int, bool, bool]:
    """If binding fold `mid` slices or grazes a speech bubble, shift `mid` cleanly past the bubble's
    outer edge within `[lo_lim, hi_lim]`.

    Uses a full `±28px` clearance kernel around each candidate cut position (matching `_col_slices_bubble`'s
    24px flank radius plus border margin, so `not _is_clear(p)` is the exact morphological dilation
    `[bx0 - 4, bx1 + 4]` of every bubble). This guarantees word-space gaps inside a bubble, edges near
    `mid`, wide bubbles exceeding `[lo_lim, hi_lim]`, and flanking adjacent bubbles are never sliced
    with zero overlap.
    Returns `(adjusted_mid, shifted, seam_is_bubble_clear)`.
    """
    W = arr.shape[1]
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
        if p - 28 < 0 or p + 28 >= W:
            return False
        for k in (-28, -20, -12, -4, 0, 4, 12, 20, 28):
            if _hit(p + k):
                return False
        return True

    if _is_clear(mid):
        return mid, False, True

    max_r = max(mid - lo_lim, hi_lim - mid)
    for d in range(6, max_r + 1, 6):
        if mid - d >= lo_lim and _is_clear(mid - d):
            return mid - d, True, True
        if mid + d <= hi_lim and _is_clear(mid + d):
            return mid + d, True, True
    return mid, False, False


def split_spread_smart(gray: Image.Image, rtl: bool = True) -> list[Image.Image]:
    """Split a double-page (or 3-page foldout) spread along the quietest binding seam(s).

    - Automatically shifts a binding seam off any straddling multi-line speech bubble (within 42%..58%)
      so dialogue near the center fold is never truncated mid-word — even across white center gutters.
    - Adds a subtle 1.2% overlap ONLY when continuous artwork (or an unshiftable wide bubble) crosses a fold.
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
        c1, sh1, clr1 = _shift_seam_off_bubble(arr, c1, max(1, int(w * 0.27)), min(w - 2, int(w * 0.40)))
        c2, sh2, clr2 = _shift_seam_off_bubble(arr, c2, max(c1 + 4, int(w * 0.60)), min(w - 2, int(w * 0.73)))
        ov1 = 0 if (sh1 or (clean1 and clr1)) else int(round(w * 0.012))
        ov2 = 0 if (sh2 or (clean2 and clr2)) else int(round(w * 0.012))
        p_left = gray.crop((0, 0, min(w, c1 + ov1), h))
        p_mid = gray.crop((max(0, c1 - ov1), 0, min(w, c2 + ov2), h))
        p_right = gray.crop((max(0, c2 - ov2), 0, w, h))
        return [p_right, p_mid, p_left] if rtl else [p_left, p_mid, p_right]

    mid, clean_seam = _find_best_vertical_seam(arr, w / 2.0, int(w * 0.47), int(w * 0.53))
    mid, shifted, mid_clear = _shift_seam_off_bubble(arr, mid, max(1, int(w * 0.42)), min(w - 2, int(w * 0.58)))
    # When shifted directly to a bubble's outer edge, use 0 overlap so the other half doesn't get a chopped edge
    ov = 0 if (shifted or (clean_seam and mid_clear)) else int(round(w * 0.012))
    left = gray.crop((0, 0, min(w, mid + ov), h))
    right = gray.crop((max(0, mid - ov), 0, w, h))
    return [right, left] if rtl else [left, right]


def estimate_skew_angle(gray: Image.Image) -> float:
    """Fast (~1–2 ms) small-angle skew detector for crooked book scans (±0.6°..±3.8°).

    Returns a non-zero correction angle ONLY when a global rotation produces a dramatic jump in
    clean orthogonal horizontal gutters (preventing false triggers on intentionally slanted art
    or continuous ultra-tall webtoon strips).
    """
    w, h = gray.size
    if w < 180 or h < 220 or h < w * 1.15 or h > w * 2.5:
        return 0.0
    tw = 320
    th = max(1, int(round(tw * h / float(w))))
    sm = gray.resize((tw, th), Image.Resampling.BILINEAR)
    sm_a = np.asarray(sm, dtype=np.uint8)

    # Determine page gutter background first so content-density check works on BOTH white & black gutters
    border = np.concatenate([sm_a[:4, :].ravel(), sm_a[-4:, :].ravel(), sm_a[:, :4].ravel(), sm_a[:, -4:].ravel()])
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
    for step in (-9, -8, -7, -6, -5, -4, -3, -2, 2, 3, 4, 5, 6, 7, 8, 9):
        ang = step * 0.4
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
    for delta in (-0.2, -0.1, 0.1, 0.2):
        ang = round(best_ang + delta, 2)
        rot = sm.rotate(ang, resample=Image.Resampling.BILINEAR, fillcolor=fill_bg)
        sc = _gutter_score(np.asarray(rot, dtype=np.uint8))
        if sc > refined_score:
            refined_score = sc
            refined_ang = ang

    if refined_score < base_score + 10 or refined_score < int(round(2.2 * max(4, base_score))):
        return 0.0
    return refined_ang


def is_blank_page(gray: Image.Image) -> bool:
    """Return True ONLY when a page is effectively pure uniform blank white or black (scanner separator).

    Requires >= 99.6% uniform pixels, standard deviation < 4.0, AND fewer than 64 high-contrast
    ink pixels so high-resolution minimalist title/divider pages (e.g. a small 'FIN' on a
    1400x2000 white canvas) are never falsely discarded.
    """
    arr = np.asarray(gray, dtype=np.uint8)
    if arr.size == 0:
        return True
    if float(arr.std()) >= 4.0:
        return False
    if float((arr >= 242).mean()) >= 0.996:
        return int((arr < 190).sum()) < 64
    if float((arr <= 14).mean()) >= 0.996:
        return int((arr > 65).sum()) < 64
    return False


def _has_continuous_h_border(ink_strip: np.ndarray, min_run: int) -> bool:
    """Return True if any row in `ink_strip` contains a contiguous dark/ink run >= `min_run` pixels."""
    if ink_strip.size == 0 or ink_strip.shape[1] < min_run:
        return False
    for r in range(ink_strip.shape[0]):
        row = ink_strip[r]
        if int(row.sum()) < min_run:
            continue
        # Allow tiny 1-2px halftone/scan gaps inside a printed panel frame line
        padded = np.concatenate(([False], row, [False]))
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(~padded[1:] & padded[:-1])
        if len(starts) == 0:
            continue
        cur_s, cur_e = int(starts[0]), int(ends[0])
        best = cur_e - cur_s
        for s, e in zip(starts[1:], ends[1:], strict=True):
            si, ei = int(s), int(e)
            if si - cur_e <= 2:
                cur_e = ei
            else:
                if cur_e - cur_s > best:
                    best = cur_e - cur_s
                cur_s, cur_e = si, ei
        if cur_e - cur_s > best:
            best = cur_e - cur_s
        if best >= min_run:
            return True
    return False


def prune_page_numbers(gray: Image.Image) -> Image.Image:
    """Cleanly erase floating print folio / page numbers in the outer bottom margin before cropping.

    Only removes tiny isolated compact blobs (`7 <= h <= 2.8% H`, `4 <= w <= 7.5% W`, surrounded on
    all sides by a pure-background moat) that sit strictly OUTSIDE a continuous straight horizontal
    panel border in the bottom margin. Handles pure white, yellowed vintage paper (`b_med >= 165`),
    solid black margins (`b_med < 40`), 1-4px scanner edge lines, and stray 1px dust specks while
    preserving speech bubbles, spaced cover credits, top headers, and bleeding artwork.
    """
    W, H = gray.size
    if W < 300 or H < 400 or H > W * 2.5:
        return gray

    arr = np.asarray(gray, dtype=np.uint8)
    border = np.concatenate([arr[:4, :].ravel(), arr[-4:, :].ravel(), arr[:, :4].ravel(), arr[:, -4:].ravel()])
    b_med = float(np.median(border))
    if b_med < 40.0:
        bg_fill = int(max(0, min(20, round(b_med))))
        ink = arr > max(55, int(round(b_med)) + 45)
    elif b_med >= 165.0:
        bg_fill = int(max(165, min(255, round(b_med))))
        ink_thr = min(200, max(110, int(round(b_med)) - 22))
        ink = arr < ink_thr
    else:
        return gray

    # Surgically ignore ONLY continuous 1-4px scanner edge/spine lines (>= 45% edge occupancy) so
    # they cannot hide a corner folio, while preserving real folios that touch the extreme image border!
    scan_ink = ink.copy()
    edge_px = 4
    for r in (*range(edge_px), *range(H - edge_px, H)):
        if float(ink[r, :].mean()) >= 0.45:
            scan_ink[r, :] = False
    for c in (*range(edge_px), *range(W - edge_px, W)):
        if float(ink[:, c].mean()) >= 0.45:
            scan_ink[:, c] = False

    ys_all = np.flatnonzero(scan_ink.any(axis=1))
    xs_all = np.flatnonzero(scan_ink.any(axis=0))
    if ys_all.size == 0 or xs_all.size == 0:
        return gray
    cy0, cy1 = int(ys_all[0]), int(ys_all[-1]) + 1
    cx0, cx1 = int(xs_all[0]), int(xs_all[-1]) + 1
    cw, ch = cx1 - cx0, cy1 - cy0
    if cw < 200 or ch < 300:
        return gray
    if float(scan_ink[cy0:cy1, cx0:cx1].mean()) < 0.04:
        return gray

    moat_h = max(8, int(round(0.006 * ch)))
    side_pad = max(12, int(round(0.014 * cw)))
    max_fh = max(38, int(round(0.028 * ch)))
    max_fw = max(88, int(round(0.075 * cw)))
    min_border_run = max(100, int(round(0.20 * cw)))
    border_search = max(52, int(round(0.045 * ch)))

    x_zones = [
        (cx0, min(cx1, cx0 + int(round(0.22 * cw)))),
        (max(cx0, cx1 - int(round(0.22 * cw))), cx1),
        (cx0 + int(round(0.39 * cw)), cx0 + int(round(0.61 * cw))),
    ]

    erase_boxes: list[tuple[int, int, int, int]] = []
    # Tankobon/comic print folios live strictly in the outer bottom margin directly below a closed
    # horizontal panel border (requiring a genuine panel border avoids cover/title credits & top art!).
    zone_h = max(56, int(round(0.068 * ch)))
    zy0 = max(cy0, cy1 - zone_h)
    zy1 = cy1
    if zy1 - zy0 > moat_h + 6:
        for zx0, zx1 in x_zones:
            if zx1 - zx0 < 24:
                continue
            sub = scan_ink[zy0:zy1, zx0:zx1]
            row_has = sub.any(axis=1)
            if not row_has.any():
                continue

            # Walk upward from outermost bottom ink, skipping isolated 1-3px dust specks (< 16 ink px)
            # so a single scanner speck below a folio cannot blind folio detection in this corner.
            search_end = int(row_has.size)
            fy0 = fy1 = -1
            for _ in range(4):
                nz_rows = np.flatnonzero(row_has[:search_end])
                if nz_rows.size == 0:
                    break
                r_end = int(nz_rows[-1])
                r_start = r_end
                while r_start > 0 and row_has[r_start - 1]:
                    r_start -= 1
                cand_h = r_end - r_start + 1
                if cand_h < 7 and int(sub[r_start : r_end + 1, :].sum()) < 16:
                    search_end = r_start
                    continue
                fy0, fy1 = zy0 + r_start, zy0 + r_end + 1
                break

            if fy0 < 0:
                continue

            fh = fy1 - fy0
            if not (7 <= fh <= max_fh):
                continue

            # Tight horizontal bounds inside the zone
            col_has = scan_ink[fy0:fy1, zx0:zx1].any(axis=0)
            cxs = np.flatnonzero(col_has)
            if cxs.size == 0:
                continue
            fx0, fx1 = zx0 + int(cxs[0]), zx0 + int(cxs[-1]) + 1
            fw = fx1 - fx0
            if not (4 <= fw <= max_fw) or fw > 3.8 * fh:
                continue

            # Reject widely spaced cover/credit lettering (e.g. "I   S   H"): digits have compact kerning!
            inner_gaps = np.diff(cxs) - 1
            if inner_gaps.size > 0 and int(inner_gaps.max()) > max(8, int(round(0.45 * fh))):
                continue

            # Horizontal moat: pure background on BOTH left & right of folio (never part of a word or border!)
            vy0, vy1 = max(0, fy0 - 3), min(H, fy1 + 3)
            lx0 = max(0, fx0 - side_pad)
            rx1 = min(W, fx1 + side_pad)
            if fx0 > lx0 and scan_ink[vy0:vy1, lx0:fx0].any():
                continue
            if rx1 > fx1 and scan_ink[vy0:vy1, fx1:rx1].any():
                continue

            # Outermost check (allowing <16px dust specks below) + inward pure-background moat
            if fy1 < H and int(scan_ink[fy1:H, lx0:rx1].sum()) >= 16:
                continue
            if fy0 < moat_h or scan_ink[fy0 - moat_h : fy0, lx0:rx1].any():
                continue

            # Typography ink density check (reject faint noise or solid filled blocks)
            dens = float(scan_ink[fy0:fy1, fx0:fx1].mean())
            if not (0.08 <= dens <= 0.88):
                continue

            # Strictly outside-panel-frame verification: MUST have a straight continuous horizontal
            # panel border directly across the moat above the folio!
            bx0 = max(cx0, fx0 - int(round(0.32 * cw)))
            bx1 = min(cx1, fx1 + int(round(0.32 * cw)))
            border_band = scan_ink[max(cy0, fy0 - border_search) : max(cy0, fy0 - moat_h + 1), bx0:bx1]
            if _has_continuous_h_border(border_band, min_border_run):
                erase_boxes.append((max(0, fx0 - 2), max(0, fy0 - 2), min(W, fx1 + 2), min(H, fy1 + 2)))

    if not erase_boxes:
        return gray
    out = arr.copy()
    for ex0, ey0, ex1, ey1 in erase_boxes:
        out[ey0:ey1, ex0:ex1] = bg_fill
    return Image.fromarray(out, mode="L")
