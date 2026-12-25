"""1-bit XTG and 2-bit XTH e-ink dithering and canvas rendering (thin C11 wrapper)."""

from __future__ import annotations

import functools

import numpy as np
from PIL import Image

from komapress._capi import dither_lut_to_xtg, gamma_lut_u8, render_canvas_to_page_c
from komapress.config import EncoderConfig

XTC_PAGE_HEADER_SIZE = 22


@functools.lru_cache(maxsize=32)
def gamma_lut(gamma: float) -> np.ndarray:
    """Cached 256-entry uint8 gamma lookup table backed by single-source C11 `kp_gamma_lut_u8`."""
    return gamma_lut_u8(float(gamma))


def render_canvas_to_xtg_bits(canvas: Image.Image | np.ndarray, config: EncoderConfig) -> np.ndarray:
    """Dither a grayscale canvas of any (w, h) into raw packed 1-bit XTG row-major bytes."""
    raw_arr = (
        canvas
        if isinstance(canvas, np.ndarray) and canvas.dtype == np.uint8 and canvas.flags.c_contiguous
        else np.ascontiguousarray(canvas, dtype=np.uint8)
    )
    lut = gamma_lut(config.gamma)
    return dither_lut_to_xtg(config.dither_mode, raw_arr, lut, config.dither_strength, config.threshold)


def render_canvas_to_page(canvas: Image.Image | np.ndarray, config: EncoderConfig) -> bytes:
    """Render a grayscale canvas into a CrossPoint XTG (1-bit) or XTH (2-bit) page blob via C11."""
    if isinstance(canvas, np.ndarray):
        if canvas.ndim != 2:
            raise ValueError(f"Expected 2D grayscale array, got shape {canvas.shape}")
        ch, cw = canvas.shape
        raw_arr = canvas
    else:
        cw, ch = canvas.size
        raw_arr = np.asarray(canvas, dtype=np.uint8)
    tw, th = config.width, config.height
    needs_rotate = (cw == th and ch == tw and tw != th)
    if not needs_rotate and (cw != tw or ch != th):
        raise ValueError(f"Canvas size {(cw, ch)} does not match config {(tw, th)}")
    return render_canvas_to_page_c(
        raw_arr,
        tw,
        th,
        bit_depth=config.bit_depth,
        dither_mode=config.dither_mode,
        gamma=config.gamma,
        strength=config.dither_strength,
        threshold=config.threshold,
        xth_levels=config.xth_levels,
        landscape_rot=2 if config.landscape_rotation == "ccw" else 1,
    )
