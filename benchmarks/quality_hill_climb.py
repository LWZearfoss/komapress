#!/usr/bin/env python3
"""12-Axis Anti-Goodhart Quality & Hill-Climbing Evaluation Suite for komapress.

Evaluates every rendering, preprocessing, panel-detection, and packing change across
paired PRIMARY METRICS and ADVERSARIAL COUNTER-METRICS on both a Dev Split and a
Frozen Held-Out Validation Split (unseen screentone angles/periods, JPEG Q45 scan
compression, scanner noise, fine cross-hatching, speedlines, dramatic dark bleeds,
dense multi-stroke CJK-like counters, isoluminant color covers, and interlocking layouts).

Every counter-metric is explicitly designed to be un-gameable by blur or dither noise
(e.g., Pearson correlation against crisp downscaled stroke references rather than raw
gradient energy, enclosed white-hole preservation for dense glyphs, and multi-scale
physical e-ink dot-gain HVS error).

Usage:
    python benchmarks/quality_hill_climb.py [--json out.json]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from komapress import EncoderConfig
from komapress._capi import order_panel_boxes
from komapress.audit import audit_image_bytes
from komapress.dither import render_canvas_to_page
from komapress.image_ops import decode_gray_image
from komapress.xtc import decode_page_blob, encode_image_bytes


def _load_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _to_png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _to_jpg(im: Image.Image, quality: int = 45) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _gauss_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Exact separable Gaussian filter (no SciPy dependency)."""
    r = max(1, int(math.ceil(3.0 * sigma)))
    xs = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= k.sum()
    a = img.astype(np.float64)
    pad_h = np.pad(a, ((0, 0), (r, r)), mode="edge")
    tmp = np.zeros_like(a)
    for i, wv in enumerate(k):
        tmp += wv * pad_h[:, i : i + a.shape[1]]
    pad_v = np.pad(tmp, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(a)
    for i, wv in enumerate(k):
        out += wv * pad_v[i : i + a.shape[0], :]
    return out


def simulate_eink_optical(rendered_u8: np.ndarray, dot_gain: float = 0.08) -> np.ndarray:
    """Physical electrophoretic reflectance model: microcapsule black dot-gain + 14:1 contrast."""
    ink = 1.0 - rendered_u8.astype(np.float64) / 255.0
    ink_spread = _gauss_blur(ink, sigma=0.55)
    eff_ink = np.clip(ink + dot_gain * np.maximum(0.0, ink_spread - ink) * (1.0 - ink), 0.0, 1.0)
    r_black, r_white = 0.03, 0.42
    refl = r_white - eff_ink * (r_white - r_black)
    norm_refl = (refl - r_black) / (r_white - r_black)
    return np.clip(norm_refl * 255.0, 0.0, 255.0)


def moire_beat_energy(img_u8: np.ndarray) -> float:
    """Spurious low-to-mid beat-frequency spectral power ratio f in [0.015, 0.16] cyc/px."""
    f = img_u8.astype(np.float64) - float(img_u8.mean())
    h, w = f.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(f * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    fr = np.sqrt(fx * fx + fy * fy)
    beat = (fr >= 0.015) & (fr <= 0.16)
    tot = fr >= 0.015
    return float(spec[beat].sum() / max(1e-9, spec[tot].sum()))


def _pearson_corr(a: np.ndarray, b: np.ndarray, max_shift: int = 3) -> float:
    """Shift-tolerant structural correlation against crisp reference (immune to 1-3px trim offset; dither crashes -> ~0)."""
    h = min(a.shape[0], b.shape[0])
    w = min(a.shape[1], b.shape[1])
    if h <= 2 * max_shift + 4 or w <= 2 * max_shift + 4:
        return 0.0
    a0 = a[max_shift : h - max_shift, max_shift : w - max_shift].astype(np.float64)
    fa = a0 - a0.mean()
    na = float(np.sqrt((fa * fa).sum()))
    if na <= 1e-9:
        return 0.0
    best = -1.0
    sh, sw = a0.shape
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            b0 = b[max_shift + dy : max_shift + dy + sh, max_shift + dx : max_shift + dx + sw].astype(np.float64)
            fb = b0 - b0.mean()
            nb = float(np.sqrt((fb * fb).sum()))
            if nb > 1e-9:
                c = float((fa * fb).sum() / (na * nb))
                if c > best:
                    best = c
    return max(0.0, best)


def multiscale_hvs_rmse(rendered_u8: np.ndarray, ref_cont_u8: np.ndarray) -> dict[str, float]:
    """Evaluate physical e-ink optical fidelity at 3 viewing scales (close, normal 30cm, macro)."""
    opt_rend = simulate_eink_optical(rendered_u8)
    opt_ref = ref_cont_u8.astype(np.float64)
    out = {}
    for label, sig in (("close_0p9", 0.9), ("read_1p7", 1.7), ("macro_3p2", 3.2)):
        diff = _gauss_blur(opt_rend, sig) - _gauss_blur(opt_ref, sig)
        out[label] = round(float(np.sqrt(np.mean(diff * diff))), 3)
    return out


def make_screentone(
    h: int, w: int, period: float, fill_frac: float = 0.45, angle_deg: float = 45.0, noise_std: float = 0.0
) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = math.radians(angle_deg)
    u = (xx * math.cos(rad) + yy * math.sin(rad)) / period
    v = (-xx * math.sin(rad) + yy * math.cos(rad)) / period
    dist = np.sqrt((u - np.round(u)) ** 2 + (v - np.round(v)) ** 2)
    r = math.sqrt(fill_frac / math.pi)
    alpha = np.clip((dist - r) / 0.12 + 0.5, 0.0, 1.0)
    arr = alpha * 255.0
    if noise_std > 0.0:
        rng = np.random.default_rng(int(period * 100 + angle_deg * 10))
        arr = arr + rng.normal(0.0, noise_std, size=arr.shape)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def _crop_scaled(rend: np.ndarray, ox: int, oy: int, sc: float, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    return rend[
        oy + int(round(y0 * sc)) : oy + int(round(y1 * sc)),
        ox + int(round(x0 * sc)) : ox + int(round(x1 * sc)),
    ]


def _eval_screentone_and_hatching_split(
    cfg: EncoderConfig,
    specs: list[tuple[float, float, float, float, int | None]],
) -> dict[str, Any]:
    """Axis 1 (Moire) + Axis 2 Counter (Speedline/Cross-Hatching/Bubble Correlation) + Axis 3 (3-Scale HVS)."""
    moire_vals: list[float] = []
    hvs_close: list[float] = []
    hvs_read: list[float] = []
    hvs_macro: list[float] = []
    speedline_corr: list[float] = []
    hatching_corr: list[float] = []
    bubble_corr: list[float] = []

    cfg_whole = EncoderConfig(**{**asdict(cfg), "layout_mode": "whole", "margin_pad": 0, "progress_bar": False, "page_numbers": False})

    for period, angle, fill, noise, jpg_q in specs:
        h, w = 900, 600
        tone = make_screentone(h, w, period=period, fill_frac=fill, angle_deg=angle, noise_std=noise)
        pil = Image.fromarray(tone, mode="L")
        dr = ImageDraw.Draw(pil)

        # Region A (top-right): Speech bubble with crisp dark text (MUST stay bit-sharp!)
        dr.ellipse([320, 40, 560, 230], fill=255, outline=0, width=4)
        dr.text((365, 112), "SHARP!", fill=0, font=_load_font(30))

        # Region B (bottom-left): Fine 1D parallel speedlines (spacing 9px, 2px dark strokes — MUST NOT descreen!)
        dr.rectangle([30, 560, 280, 860], fill=255, outline=0, width=3)
        for sx in range(44, 270, 9):
            dr.line([sx, 570, sx, 850], fill=15, width=2)

        # Region C (bottom-right): Artistic 45/135 cross-hatching (spacing 11px, 2px dark strokes — MUST NOT descreen!)
        dr.rectangle([310, 560, 570, 860], fill=255, outline=0, width=3)
        for off in range(-280, 320, 11):
            dr.line([315, 565 + off, 565, 815 + off], fill=20, width=2)
            dr.line([565, 565 + off, 315, 815 + off], fill=20, width=2)
        dr.rectangle([310, 560, 570, 860], outline=0, width=3)

        dr.rectangle([0, 0, w - 1, h - 1], outline=0, width=4)
        src_u8 = np.asarray(pil, dtype=np.uint8)

        img_bytes = _to_jpg(pil, jpg_q) if jpg_q is not None else _to_png(pil)
        blobs = encode_image_bytes(img_bytes, cfg_whole)
        rend = decode_page_blob(blobs[0])
        rh, rw = rend.shape

        sc = min(rw / float(w), rh / float(h))
        ox = (rw - int(round(w * sc))) // 2
        oy = (rh - int(round(h * sc))) // 2

        # 1. Pure screentone region: [25..285, 45..520]
        tone_crop = _crop_scaled(rend, ox, oy, sc, 25, 45, 285, 520)
        moire_vals.append(moire_beat_energy(tone_crop))

        # Ideal continuous-tone reference for screentone crop
        ideal_full = _gauss_blur(tone, sigma=max(1.5, period * 0.65)).clip(0, 255).astype(np.uint8)
        ref_im = Image.fromarray(ideal_full[45:520, 25:285], mode="L").resize(
            (tone_crop.shape[1], tone_crop.shape[0]), Image.Resampling.LANCZOS
        )
        hvs = multiscale_hvs_rmse(tone_crop, np.asarray(ref_im, dtype=np.uint8))
        hvs_close.append(hvs["close_0p9"])
        hvs_read.append(hvs["read_1p7"])
        hvs_macro.append(hvs["macro_3p2"])

        # 2a. Counter-Metric: Speedline structural correlation vs crisp downscaled reference (dither noise -> corr ~ 0!)
        sp_crop = _crop_scaled(rend, ox, oy, sc, 44, 575, 265, 845)
        sp_ref = np.asarray(
            Image.fromarray(src_u8[575:845, 44:265], mode="L").resize((sp_crop.shape[1], sp_crop.shape[0]), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        speedline_corr.append(_pearson_corr(sp_crop, sp_ref))

        # 2b. Counter-Metric: Artistic cross-hatching structural correlation vs crisp downscaled reference!
        ha_crop = _crop_scaled(rend, ox, oy, sc, 325, 575, 555, 845)
        ha_ref = np.asarray(
            Image.fromarray(src_u8[575:845, 325:555], mode="L").resize((ha_crop.shape[1], ha_crop.shape[0]), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        hatching_corr.append(_pearson_corr(ha_crop, ha_ref))

        # 2c. Counter-Metric: Speech bubble text correlation vs crisp downscaled reference!
        bub_crop = _crop_scaled(rend, ox, oy, sc, 355, 80, 525, 190)
        bub_ref = np.asarray(
            Image.fromarray(src_u8[80:190, 355:525], mode="L").resize((bub_crop.shape[1], bub_crop.shape[0]), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
        bubble_corr.append(_pearson_corr(bub_crop, bub_ref))

    return {
        "mean_moire_beat_energy": round(float(np.mean(moire_vals)), 5),
        "max_moire_beat_energy": round(float(np.max(moire_vals)), 5),
        "hvs_rmse_close_0p9": round(float(np.mean(hvs_close)), 3),
        "hvs_rmse_read_1p7": round(float(np.mean(hvs_read)), 3),
        "hvs_rmse_macro_3p2": round(float(np.mean(hvs_macro)), 3),
        "counter_speedline_corr": round(float(np.mean(speedline_corr)), 4),
        "counter_hatching_corr": round(float(np.mean(hatching_corr)), 4),
        "counter_bubble_text_corr": round(float(np.mean(bubble_corr)), 4),
    }


def _eval_typography_and_counters(cfg: EncoderConfig) -> dict[str, Any]:
    """Axis 5 (Typography + Dense CJK White-Counter Preservation + White-on-Black) <-> Axis 6 Counter (Page Turns)."""
    w, h = 1050, 1500
    img = Image.new("L", (w, h), 255)
    dr = ImageDraw.Draw(img)
    panels = [
        (50, 50, 995, 360),     # silent establishing art
        (540, 388, 995, 760),   # silent action panel
        (50, 388, 512, 760),    # dense tiny 13px dialogue + 4 hollow 2x2 kanji-like counter grids!
        (540, 788, 995, 1110),  # white-on-black dark caption panel!
        (50, 788, 512, 1110),   # dense tiny 13px dialogue
        (50, 1138, 995, 1445),  # silent wide ending art
    ]
    font_small = _load_font(13)
    font_wob = _load_font(22)
    for idx, (x0, y0, x1, y1) in enumerate(panels):
        if idx == 3:
            dr.rectangle([x0, y0, x1, y1], fill=14, outline=0, width=5)
            dr.text((x0 + 45, y0 + 115), "WHITE ON BLACK\nCAPTION TEXT", fill=252, font=font_wob)
        else:
            dr.rectangle([x0, y0, x1, y1], fill=200, outline=0, width=5)
            for k in range(x0 + 25, x1 - 25, 35):
                dr.line([k, y0 + 25, k + 30, y1 - 25], fill=110, width=2)
            if idx in (2, 4):
                dr.ellipse([x0 + 25, y0 + 25, x1 - 25, y0 + 215], fill=255, outline=0, width=3)
                dr.text(
                    (x0 + 58, y0 + 56),
                    "Dense small manga\ndialogue with tight\nletters and counters!",
                    fill=0,
                    font=font_small,
                )
                # 4 hollow 2x2 kanji-like multi-stroke grids (18x18 outer box, 2px strokes, 6x6 white counter holes)
                gx0, gy0 = x0 + 95, y0 + 152
                for ci in range(4):
                    cx = gx0 + ci * 30
                    dr.rectangle([cx, gy0, cx + 18, gy0 + 18], outline=0, width=2)
                    dr.line([cx, gy0 + 9, cx + 18, gy0 + 9], fill=0, width=2)
                    dr.line([cx + 9, gy0, cx + 9, gy0 + 18], fill=0, width=2)

    png = _to_png(img)
    rep = audit_image_bytes(png, cfg)[0]
    blobs = encode_image_bytes(png, cfg)

    # Verify white-on-black panel actually preserved bright pixels STRICTLY inside its largest dark CC
    # (eroded 10px inward so outer white paper margins can NEVER inflate this metric!)
    from komapress._capi import cc_label_u8

    def _measure_wob_interior(page_blobs: list[bytes]) -> int:
        best = 0
        for bl in page_blobs:
            dec = decode_page_blob(bl)
            dark_mask = np.ascontiguousarray(dec < 64, dtype=np.uint8)
            labels, bboxes, _tot = cc_label_u8(dark_mask, max_bboxes=4096)
            if bboxes.shape[0] == 0:
                continue
            areas = bboxes[:, 4]
            big_idx = int(np.argmax(areas))
            x0d, y0d, x1d, y1d, area = [int(v) for v in bboxes[big_idx].tolist()]
            if area < 4000 or (x1d - x0d) < 60 or (y1d - y0d) < 60:
                continue
            inner_dark = labels[y0d + 10 : y1d - 10, x0d + 10 : x1d - 10]
            inner_dec = dec[y0d + 10 : y1d - 10, x0d + 10 : x1d - 10]
            # Count bright text pixels strictly inside the eroded bbox of the dark panel
            if float((inner_dark == big_idx + 1).mean()) >= 0.45:
                best = max(best, int((inner_dec > 200).sum()))
        return best

    wob_interior_white = _measure_wob_interior(blobs)

    # Measure enclosed white counter holes inside the 4 hollow 2x2 kanji-like grids (16 white holes/panel)
    kanji_holes = 0
    for bl in blobs:
        dec = decode_page_blob(bl)
        bright = np.ascontiguousarray(dec > 200, dtype=np.uint8)
        _, wb, _ = cc_label_u8(bright, max_bboxes=8192)
        for bx0, by0, bx1, by1, bpx in wb.tolist():
            bw_c, bh_c = bx1 - bx0, by1 - by0
            if 2 <= bw_c <= 14 and 2 <= bh_c <= 14 and 4 <= bpx <= 140:
                # Confirm tiny bright hole is completely framed by dark strokes
                y_lo, y_hi = max(0, by0 - 2), min(dec.shape[0], by1 + 2)
                x_lo, x_hi = max(0, bx0 - 2), min(dec.shape[1], bx1 + 2)
                ring = dec[y_lo:y_hi, x_lo:x_hi]
                if float((ring < 64).mean()) >= 0.35:
                    kanji_holes += 1

    return {
        "n_panels": len(rep.boxes),
        "n_screens": rep.n_screens,
        "min_effective_scale": rep.min_effective_scale,
        "min_rendered_text_px_est": round(rep.min_effective_scale * 13.0, 2),
        "min_stroke_survival": rep.min_stroke_survival,
        "wob_interior_bright_px": wob_interior_white,
        "kanji_counter_holes_open": kanji_holes,
        "counter_screens_per_page": rep.n_screens,
        "counter_min_screen_fill": rep.min_screen_fill,
        "audit_defect_score": rep.defect_score,
    }


def _eval_illumination_and_false_positives(cfg: EncoderConfig) -> dict[str, Any]:
    """Axis 7 (Spine Shadow Recovery: Left, Right) <-> Axis 8 Counter (Dark-Bleed, Black-Gutter Guard)."""
    w, h = 1050, 1500
    panels = [
        (50, 50, 995, 360), (540, 388, 995, 760), (50, 388, 512, 760),
        (540, 788, 995, 1110), (50, 788, 512, 1110), (50, 1138, 995, 1445),
    ]
    base = Image.new("L", (w, h), 255)
    dr = ImageDraw.Draw(base)
    for b in panels:
        dr.rectangle(b, fill=185, outline=0, width=5)
    clean_arr = np.asarray(base, dtype=np.uint8)

    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)
    left_atten = np.where(xs < 0.22, 0.36 + 0.64 * (xs / 0.22) ** 1.3, 1.0)
    right_atten = left_atten[::-1]
    left_spine = np.clip(np.round(clean_arr * left_atten[None, :]), 0, 255).astype(np.uint8)
    right_spine = np.clip(np.round(clean_arr * right_atten[None, :]), 0, 255).astype(np.uint8)

    # Counter-Case A: Black-gutter flashback page (MUST NOT bleach!)
    blk = Image.new("L", (w, h), 8)
    drb = ImageDraw.Draw(blk)
    for b in panels:
        drb.rectangle(b, fill=185, outline=255, width=4)
    blk_arr = np.asarray(blk, dtype=np.uint8)

    # Counter-Case B: Half-black dramatic bleed page (left 40% intentional black art, right 60% white paper)
    bleed = clean_arr.copy()
    bleed[:, : int(w * 0.40)] = 15

    rep_left = audit_image_bytes(_to_png(Image.fromarray(left_spine, mode="L")), cfg)[0]
    rep_right = audit_image_bytes(_to_png(Image.fromarray(right_spine, mode="L")), cfg)[0]
    rep_blk = audit_image_bytes(_to_png(Image.fromarray(blk_arr, mode="L")), cfg)[0]
    blobs_bleed = encode_image_bytes(
        _to_png(Image.fromarray(bleed, mode="L")),
        EncoderConfig(**{**asdict(cfg), "layout_mode": "whole", "progress_bar": False, "page_numbers": False}),
    )
    dec_bleed = decode_page_blob(blobs_bleed[0])
    bleed_left_luma = float(dec_bleed[:, : dec_bleed.shape[1] // 3].mean())

    return {
        "left_spine_panels": len(rep_left.boxes),
        "right_spine_panels": len(rep_right.boxes),
        "counter_black_gutter_panels": len(rep_blk.boxes),
        "counter_dramatic_bleed_left_luma": round(bleed_left_luma, 1),
        "counter_dramatic_bleed_preserved": bool(bleed_left_luma < 50.0),
    }


def _eval_adversarial_descreen_guards() -> dict[str, Any]:
    """Negative-control & positive-band guards: 13px bubble, 2D 26.5-deg cross-hatching, stipple, border, 45deg p=4.2."""
    from komapress._capi import descreen_halftone_u8

    im_b = Image.new("L", (160, 120), 255)
    dr_b = ImageDraw.Draw(im_b)
    f13 = _load_font(13)
    for i, line in enumerate(["Wait! Stop right", "there! You cannot", "read tiny 13px", "dialogue blurred!"]):
        dr_b.text((10, 12 + i * 20), line, fill=10, font=f13)
    bub = np.asarray(im_b, dtype=np.uint8)
    bub_out = descreen_halftone_u8(bub, 256)
    bub_corr = _pearson_corr(bub_out, bub, max_shift=0)

    # 2D 26.5-deg + 116.5-deg cross-hatching (8px spacing, 2px strokes) MUST NOT be obliterated!
    im_h = Image.new("L", (160, 160), 250)
    dr_h = ImageDraw.Draw(im_h)
    for ang in (26.5, 116.5):
        rad = math.radians(ang)
        dx, dy = math.cos(rad), math.sin(rad)
        nx, ny = -dy, dx
        for off in range(-240, 240, 8):
            cx, cy = 80.0 + nx * off, 80.0 + ny * off
            dr_h.line([(cx - dx * 400, cy - dy * 400), (cx + dx * 400, cy + dy * 400)], fill=18, width=2)
    h26 = np.asarray(im_h, dtype=np.uint8)
    h26_chg = int(np.count_nonzero(h26 != descreen_halftone_u8(h26, 256)))

    rng = np.random.default_rng(42)
    stip = np.where(rng.random((128, 128)) < 0.30, 25, 245).astype(np.uint8)
    stip_chg = int(np.count_nonzero(stip != descreen_halftone_u8(stip, 256)))

    border = np.full((128, 128), 250, dtype=np.uint8)
    border[10:118, 10] = 90
    border[10:118, 117] = 90
    border[10, 10:118] = 90
    border[117, 10:118] = 90
    border_chg = int(np.count_nonzero(border != descreen_halftone_u8(border, 256)))

    # Positive halftone band guard: 45deg period=4.2px (65-70 LPI touching-dot screen) MUST descreen >=90%!
    yy, xx = np.mgrid[0:192, 0:192].astype(np.float64)
    rad45 = math.radians(45.0)
    u45 = (xx * math.cos(rad45) + yy * math.sin(rad45)) / 4.2
    v45 = (-xx * math.sin(rad45) + yy * math.cos(rad45)) / 4.2
    ht42 = np.where(((u45 - np.round(u45)) ** 2 + (v45 - np.round(v45)) ** 2) <= (0.45 / math.pi), 18, 245).astype(np.uint8)
    ht42_cov = float(np.mean(descreen_halftone_u8(ht42, 256) != ht42))

    return {
        "bubble_13px_corr": round(bub_corr, 4),
        "hatch_26deg_changed_px": h26_chg,
        "stipple_30pct_changed_px": stip_chg,
        "mid_dark_border_changed_px": border_chg,
        "halftone_45deg_p42_coverage": round(ht42_cov, 4),
    }


def _eval_color_decolorization(cfg: EncoderConfig) -> dict[str, Any]:
    """Axis 9 (Isoluminant Color-Cover Contrast) <-> Axis 10 Counter (Photo Monotonicity & Grayscale Identity)."""
    iso = Image.new("RGB", (480, 680), (30, 145, 45))
    dr = ImageDraw.Draw(iso)
    dr.rectangle([60, 220, 420, 420], fill=(220, 45, 45))
    dr.text((115, 295), "TITLE!", fill=(30, 145, 45), font=_load_font(54))
    gray_iso = np.asarray(
        decode_gray_image(_to_png(iso), contrast_preserving_color=cfg.contrast_preserving_color), dtype=np.float64
    )
    bg_mean = float(gray_iso[40:160, 60:420].mean())
    fg_mean = float(gray_iso[240:285, 80:400].mean())
    iso_contrast = abs(fg_mean - bg_mean)

    # Counter-Case: Photographic warm skin-tone gradient MUST remain monotonic
    photo = np.zeros((300, 300, 3), dtype=np.uint8)
    for x in range(300):
        t = x / 299.0
        photo[:, x, 0] = int(round(40 + 205 * t))
        photo[:, x, 1] = int(round(30 + 180 * t))
        photo[:, x, 2] = int(round(25 + 150 * t))
    gray_photo = np.asarray(
        decode_gray_image(
            _to_png(Image.fromarray(photo, mode="RGB")),
            contrast_preserving_color=cfg.contrast_preserving_color,
        ),
        dtype=np.float64,
    )
    col_means = gray_photo.mean(axis=0)
    monotonic_ok = bool(np.all(np.diff(col_means[::15]) >= -1.0) and (col_means[-1] - col_means[0]) > 140.0)

    g_src = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    g_dec = np.asarray(
        decode_gray_image(
            _to_png(Image.fromarray(g_src, mode="L")),
            contrast_preserving_color=cfg.contrast_preserving_color,
        ),
        dtype=np.uint8,
    )
    gray_exact = bool(np.array_equal(g_src, g_dec))

    return {
        "isoluminant_contrast_delta": round(iso_contrast, 2),
        "counter_photo_monotonic_ok": monotonic_ok,
        "counter_grayscale_bit_exact": gray_exact,
    }


def _eval_2bit_xth_and_layout_invariants() -> dict[str, Any]:
    """Verify 2-bit XTH mode differentiation + Bubble-Clean + cyclic ordering shift/permutation invariants."""
    tone = make_screentone(240, 240, period=4.5, fill_frac=0.45)
    pil = Image.fromarray(tone, mode="L")
    dr = ImageDraw.Draw(pil)
    dr.ellipse([50, 50, 190, 190], fill=255, outline=0, width=3)
    dr.text((80, 108), "2BIT", fill=0, font=_load_font(26))
    arr = np.asarray(pil, dtype=np.uint8)

    b_floyd = render_canvas_to_page(arr, EncoderConfig(width=240, height=240, bit_depth=2, dither_mode="floyd"))
    b_ostro = render_canvas_to_page(arr, EncoderConfig(width=240, height=240, bit_depth=2, dither_mode="ostromoukhov"))
    b_hyb = render_canvas_to_page(arr, EncoderConfig(width=240, height=240, bit_depth=2, dither_mode="hybrid_ostro"))

    rng = np.random.default_rng(42)
    shift_flips = 0
    perm_flips = 0
    mirror_flips = 0
    # Include deliberate pinwheel/interlocking cyclic layouts + random overlapping 6-panel clusters!
    cases: list[list[list[int]]] = [
        [[100, 100, 520, 360], [540, 100, 820, 620], [380, 380, 820, 860], [100, 380, 360, 860]],
        [[40, 40, 620, 260], [640, 40, 960, 680], [340, 280, 620, 960], [40, 280, 320, 680], [40, 700, 960, 960]],
    ]
    for _ in range(78):
        boxes = []
        for _k in range(6):
            x0 = int(rng.integers(20, 550))
            y0 = int(rng.integers(20, 750))
            bw = int(rng.integers(180, 420))
            bh = int(rng.integers(180, 420))
            boxes.append([x0, y0, x0 + bw, y0 + bh])
        cases.append(boxes)

    for boxes in cases:
        o_base = order_panel_boxes(boxes, rtl=True, tol=16)
        shifted = [[b[0] + 19, b[1] + 29, b[2] + 19, b[3] + 29] for b in boxes]
        o_shift = [[b[0] - 19, b[1] - 29, b[2] - 19, b[3] - 29] for b in order_panel_boxes(shifted, rtl=True, tol=16)]
        if o_shift != o_base:
            shift_flips += 1
        perm_idx = rng.permutation(len(boxes))
        permed = [boxes[int(i)] for i in perm_idx]
        if order_panel_boxes(permed, rtl=True, tol=16) != o_base:
            perm_flips += 1
        max_x = max(b[2] for b in boxes)
        mir = [[max_x - b[2], b[1], max_x - b[0], b[3]] for b in boxes]
        o_mir = [[max_x - b[2], b[1], max_x - b[0], b[3]] for b in order_panel_boxes(mir, rtl=False, tol=16)]
        if o_mir != o_base:
            mirror_flips += 1

    return {
        "xth_floyd_vs_ostro_diff": bool(b_floyd != b_ostro),
        "xth_ostro_vs_hybrid_diff": bool(b_ostro != b_hyb),
        "ordering_shift_flips": shift_flips,
        "ordering_perm_flips": perm_flips,
        "ordering_mirror_flips": mirror_flips,
        "ordering_trials": len(cases),
    }


def run_suite(cfg: EncoderConfig) -> dict[str, Any]:
    t0 = time.perf_counter()
    dev_specs = [
        (3.2, 45.0, 0.45, 0.0, None),
        (4.1, 45.0, 0.45, 0.0, None),
        (5.2, 45.0, 0.45, 0.0, None),
        (6.4, 45.0, 0.45, 0.0, None),
    ]
    heldout_specs = [
        (2.9, 30.0, 0.35, 6.0, None),
        (3.7, 60.0, 0.55, 0.0, 45),
        (4.8, 0.0, 0.28, 8.0, 55),
        (7.2, 37.0, 0.65, 5.0, None),
    ]
    return {
        "config_summary": {
            "width": cfg.width,
            "height": cfg.height,
            "bit_depth": cfg.bit_depth,
            "dither_mode": cfg.dither_mode,
            "descreen_halftones": cfg.descreen_halftones,
            "typography_aware_pack": cfg.typography_aware_pack,
        },
        "dev_screentone_and_counters": _eval_screentone_and_hatching_split(cfg, dev_specs),
        "heldout_screentone_and_counters": _eval_screentone_and_hatching_split(cfg, heldout_specs),
        "typography_and_ergonomics": _eval_typography_and_counters(cfg),
        "adversarial_descreen_guards": _eval_adversarial_descreen_guards(),
        "illumination_and_fp_guards": _eval_illumination_and_false_positives(cfg),
        "color_decolorization": _eval_color_decolorization(cfg),
        "xth_and_ordering_invariants": _eval_2bit_xth_and_layout_invariants(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="12-Axis Anti-Goodhart Quality Suite for komapress")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON report")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--no-descreen", action="store_true")
    parser.add_argument("--typo-pack", action="store_true")
    args = parser.parse_args()
    cfg = EncoderConfig(
        width=args.width,
        height=args.height,
        layout_mode="smart_panels",
        dither_mode="hybrid_ostro",
        descreen_halftones=not args.no_descreen,
        typography_aware_pack=args.typo_pack,
    )
    rep = run_suite(cfg)
    txt = json.dumps(rep, indent=2)
    if args.json:
        args.json.write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
