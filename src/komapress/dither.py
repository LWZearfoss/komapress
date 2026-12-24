"""1-bit XTG and 2-bit XTH e-ink dithering and canvas rendering."""

from __future__ import annotations

import functools
import struct

import numpy as np
from PIL import Image

from komapress._native import floyd_serp_to_xth
from komapress._native_vision import dither_lut_to_xtg, lut_apply_u8
from komapress.config import EncoderConfig

XTC_PAGE_HEADER_SIZE = 22


@functools.lru_cache(maxsize=32)
def gamma_lut(gamma: float) -> np.ndarray:
    """Cached 256-entry uint8 gamma lookup table."""
    return np.clip(
        np.round(np.power(np.arange(256, dtype=np.float32) / 255.0, float(gamma)) * 255.0),
        0,
        255,
    ).astype(np.uint8)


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
    """Render a grayscale canvas into a CrossPoint XTG (1-bit) or XTH (2-bit) page blob.

    When `canvas.size == (height, width)` (used by `landscape_halves` mode):
    - 1-bit XTG dithers in the reader's visual row orientation then rotates the 1-bit matrix losslessly.
    - 2-bit XTH rotates the grayscale canvas first then applies 4-level Serpentine Floyd-Steinberg dithering.
    """
    if isinstance(canvas, np.ndarray):
        if canvas.ndim != 2:
            raise ValueError(f"Expected 2D grayscale array, got shape {canvas.shape}")
        ch, cw = canvas.shape
    else:
        cw, ch = canvas.size
    tw, th = config.width, config.height
    needs_rotate = (cw == th and ch == tw and tw != th)
    if not needs_rotate and (cw != tw or ch != th):
        raise ValueError(f"Canvas size {(cw, ch)} does not match config {(tw, th)}")

    if config.bit_depth == 1:
        packed = render_canvas_to_xtg_bits(canvas, config)
        if needs_rotate:
            rb = (cw + 7) // 8
            bits = np.unpackbits(packed.reshape(ch, rb), axis=1)[:, :cw]
            k = 1 if config.landscape_rotation == "ccw" else 3
            rot_bits = np.rot90(bits, k=k)
            raw = np.packbits(rot_bits, axis=1).tobytes()
        else:
            raw = packed.tobytes()
        header = struct.pack("<4sHHBBIQ", b"XTG\x00", tw, th, 0, 0, len(raw), 0)
        return header + raw

    # 2-bit XTH (4-level grayscale, column-major right-to-left dual bit-planes)
    if needs_rotate:
        if isinstance(canvas, np.ndarray):
            k = 1 if config.landscape_rotation == "ccw" else 3
            raw_arr = np.ascontiguousarray(np.rot90(canvas, k=k), dtype=np.uint8)
        else:
            rot_img = (
                canvas.transpose(Image.Transpose.ROTATE_90)
                if config.landscape_rotation == "ccw"
                else canvas.transpose(Image.Transpose.ROTATE_270)
            )
            raw_arr = np.ascontiguousarray(rot_img, dtype=np.uint8)
    else:
        raw_arr = (
            canvas
            if isinstance(canvas, np.ndarray) and canvas.dtype == np.uint8 and canvas.flags.c_contiguous
            else np.ascontiguousarray(canvas, dtype=np.uint8)
        )
    gam_arr = lut_apply_u8(raw_arr, gamma_lut(config.gamma))
    raw = floyd_serp_to_xth(gam_arr, config.dither_strength).tobytes()
    header = struct.pack("<4sHHBBIQ", b"XTH\x00", tw, th, 0, 0, len(raw), 0)
    return header + raw
