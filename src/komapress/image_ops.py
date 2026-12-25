"""Image decoding (Pillow boundary) and thin C11 preprocessing wrappers."""

from __future__ import annotations

import io
import re
from typing import overload

import numpy as np
from PIL import Image, ImageFile, ImageOps

from komapress._capi import (
    col_slices_bubble_u8,
    decolorize_contrast_preserving,
    estimate_skew_angle_u8,
    find_best_vertical_seam_u8,
    is_blank_page_u8,
    normalize_levels_u8,
    prune_page_numbers_u8,
    shift_seam_off_bubble_u8,
    split_spread_boxes_u8,
    strip_scanner_edge_lines_u8,
    trim_margins_box_u8,
)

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


def decode_gray_image(img_bytes: bytes, *, contrast_preserving_color: bool = True) -> Image.Image:
    """Decode arbitrary comic/manga image bytes into clean 8-bit grayscale ('L').

    Handles:
    - EXIF orientation tags (1..8)
    - Animated GIF / multi-frame WebP (takes frame 0)
    - 16-bit grayscale PNGs (including I;16 with tRNS single-color transparency — never clips to 8-bit first!)
    - RGBA / LA / PA and palette/RGB/L images with tRNS chunks composited cleanly onto pure white
    - 32-bit integer ('I') and floating-point ('F') images
    - Truncated JPEGs via LOAD_TRUNCATED_IMAGES
    """
    with Image.open(io.BytesIO(img_bytes)) as opened:
        if getattr(opened, "n_frames", 1) > 1:
            opened.seek(0)
        im: Image.Image = opened
        if im.getexif().get(274, 1) in (2, 3, 4, 5, 6, 7, 8):
            im = ImageOps.exif_transpose(im)
        mode = im.mode

        # Handle 16-bit modes BEFORE generic transparency compositing so I;16+tRNS never clips >=255!
        if mode.startswith("I;16"):
            arr = np.asarray(im, dtype=np.float32)
            trns = im.info.get("transparency")
            if isinstance(trns, (bytes, bytearray)) and len(trns) >= 2:
                trns = int.from_bytes(trns[:2], "big")
            if isinstance(trns, int):
                arr = np.where(arr == float(trns), 65535.0, arr)
            return Image.fromarray(np.clip(np.round(arr * (255.0 / 65535.0)), 0.0, 255.0).astype(np.uint8), mode="L")

        if mode == "I":
            arr = np.asarray(im, dtype=np.float32)
            trns = im.info.get("transparency")
            mx = float(np.max(arr)) if arr.size else 0.0
            denom = 255.0 if mx <= 255.0 else (65535.0 if mx <= 65535.0 else mx)
            if isinstance(trns, int):
                arr = np.where(arr == float(trns), max(1.0, denom), arr)
            return Image.fromarray(np.clip(np.round(arr * (255.0 / max(1.0, denom))), 0.0, 255.0).astype(np.uint8), mode="L")

        if mode == "F":
            arr = np.asarray(im, dtype=np.float32)
            if arr.size and float(np.max(arr)) <= 1.0 and float(np.min(arr)) >= 0.0:
                arr = arr * 255.0
            return Image.fromarray(np.clip(np.round(arr), 0.0, 255.0).astype(np.uint8), mode="L")

        if mode in ("RGBA", "LA", "PA") or ("transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            if contrast_preserving_color:
                decol = decolorize_contrast_preserving(np.asarray(bg, dtype=np.uint8), return_none_if_rec601=True)
                if decol is not None:
                    return Image.fromarray(decol, mode="L")
            return bg.convert("L")

        if mode == "L":
            im.load()
            return im.copy()
        if contrast_preserving_color and mode in ("RGB", "P", "CMYK", "YCbCr"):
            rgb = im if mode == "RGB" else im.convert("RGB")
            decol = decolorize_contrast_preserving(np.asarray(rgb, dtype=np.uint8), return_none_if_rec601=True)
            if decol is not None:
                return Image.fromarray(decol, mode="L")
            return rgb.convert("L")
        return im.convert("L")


def _as_u8(gray: Image.Image | np.ndarray) -> np.ndarray:
    """Zero-copy uint8 2D view when passed a contiguous ndarray; single conversion for PIL Image."""
    if isinstance(gray, np.ndarray):
        return gray if (gray.dtype == np.uint8 and gray.flags.c_contiguous) else np.ascontiguousarray(gray, dtype=np.uint8)
    return np.asarray(gray, dtype=np.uint8)


def _gray_wh(gray: Image.Image | np.ndarray) -> tuple[int, int]:
    return (int(gray.shape[1]), int(gray.shape[0])) if isinstance(gray, np.ndarray) else gray.size


def _strip_scanner_edge_lines(
    ink: np.ndarray, edge_px: int | None = None, *, inplace: bool = False
) -> np.ndarray:
    """Clear detached 1..edge_px physical-edge-contiguous scanner/spine lines via single-source C11."""
    return strip_scanner_edge_lines_u8(ink, edge_px=edge_px, inplace=inplace)


@overload
def trim_margins(gray: Image.Image, power: float = 1.5, pad: int = 2) -> Image.Image: ...
@overload
def trim_margins(gray: np.ndarray, power: float = 1.5, pad: int = 2) -> np.ndarray: ...
def trim_margins(gray: Image.Image | np.ndarray, power: float = 1.5, pad: int = 2) -> Image.Image | np.ndarray:
    """Adaptive border margin crop (handles pure white, lifted black, yellowed scans, and thin side text) via C11."""
    w, h = _gray_wh(gray)
    if w < 16 or h < 16:
        return gray
    arr = _as_u8(gray)
    box = trim_margins_box_u8(arr, power=power, pad=pad)
    if box is None:
        return gray
    x0, y0, x1, y1 = box
    if isinstance(gray, np.ndarray):
        return np.ascontiguousarray(arr[y0:y1, x0:x1])
    return gray.crop((x0, y0, x1, y1))


@overload
def normalize_levels(gray: Image.Image) -> Image.Image: ...
@overload
def normalize_levels(gray: np.ndarray) -> np.ndarray: ...
def normalize_levels(gray: Image.Image | np.ndarray) -> Image.Image | np.ndarray:
    """Fast O(256) histogram-LUT clamped auto-levels + smooth lifted-black shadow-floor taper via C11."""
    w, h = _gray_wh(gray)
    if w * h == 0:
        return gray
    out = normalize_levels_u8(_as_u8(gray))
    if out is None:
        return gray
    return out if isinstance(gray, np.ndarray) else Image.fromarray(out, mode="L")


def _bubble_flank_half(W: int) -> int:
    return max(12, min(32, int(round(0.012 * W))))


def _find_best_vertical_seam(arr: np.ndarray, target_x: float, lo: int, hi: int) -> tuple[int, bool]:
    return find_best_vertical_seam_u8(arr, target_x, lo, hi)


def _col_slices_bubble(arr: np.ndarray, x: int) -> bool:
    return col_slices_bubble_u8(arr, x)


def _shift_seam_off_bubble(
    arr: np.ndarray, mid: int, lo_lim: int, hi_lim: int, *, rtl: bool = True
) -> tuple[int, bool, bool]:
    return shift_seam_off_bubble_u8(arr, mid, lo_lim, hi_lim, rtl=rtl)


@overload
def split_spread_smart(gray: Image.Image, rtl: bool = True) -> list[Image.Image]: ...
@overload
def split_spread_smart(gray: np.ndarray, rtl: bool = True) -> list[np.ndarray]: ...
def split_spread_smart(gray: Image.Image | np.ndarray, rtl: bool = True) -> list[Image.Image] | list[np.ndarray]:
    """Split a double-page (or 3-page foldout) spread along the quietest bubble-safe seam(s) via C11."""
    arr = _as_u8(gray)
    boxes = split_spread_boxes_u8(arr, rtl=rtl, auto_rotate=False)
    if isinstance(gray, np.ndarray):
        return [np.ascontiguousarray(arr[y0:y1, x0:x1]) for x0, y0, x1, y1 in boxes]
    return [gray.crop((x0, y0, x1, y1)) for x0, y0, x1, y1 in boxes]


def estimate_skew_angle(gray: Image.Image | np.ndarray) -> float:
    """Fast small-angle skew detector for crooked book scans (±0.6°..±3.8°) via C11."""
    w, h = _gray_wh(gray)
    if w < 180 or h < 220 or h < w * 1.15 or h > w * 2.5:
        return 0.0
    return estimate_skew_angle_u8(_as_u8(gray))


def is_blank_page(gray: Image.Image | np.ndarray) -> bool:
    """Return True ONLY when a page is effectively uniform blank paper or solid black (via C11)."""
    w, h = _gray_wh(gray)
    if w <= 0 or h <= 0:
        return True
    return is_blank_page_u8(_as_u8(gray))


@overload
def prune_page_numbers(gray: Image.Image) -> Image.Image: ...
@overload
def prune_page_numbers(gray: np.ndarray) -> np.ndarray: ...
def prune_page_numbers(gray: Image.Image | np.ndarray) -> Image.Image | np.ndarray:
    """Cleanly erase floating print folio / page numbers in outer margins via single-source C11."""
    w, h = _gray_wh(gray)
    if w < 200 or h < 280 or h > w * 2.5:
        return gray
    out = prune_page_numbers_u8(_as_u8(gray))
    if out is None:
        return gray
    return out if isinstance(gray, np.ndarray) else Image.fromarray(out, mode="L")
