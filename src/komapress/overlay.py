"""Fast, bitplane-exact reading progress bar & synthetic page-number overlays powered by C11."""

from __future__ import annotations

import struct
from collections.abc import Sequence

import numpy as np

from komapress._capi import (
    decode_xtg_to_u8,
    decode_xth_to_u8,
    render_page_number_chip_u8,
    stamp_overlay_on_gray_u8,
    stamp_overlay_on_payload,
)
from komapress.config import LandscapeRotation

XTG_MAGIC = b"XTG\x00"
XTH_MAGIC = b"XTH\x00"
XTG_HEADER_FMT = "<4sHHBBIQ"
XTC_PAGE_HEADER_SIZE = 22
_ROT_MAP: dict[LandscapeRotation | None, int] = {None: 0, "cw": 1, "ccw": 2}


def decode_xtg_page(page_bytes: bytes) -> np.ndarray:
    """Decode an XTG (1-bit) page blob into an `(H, W)` uint8 array (0=Black, 255=White)."""
    if len(page_bytes) < XTC_PAGE_HEADER_SIZE:
        raise ValueError("Truncated XTG page header")
    magic, w, h, _cm, _comp, dsz, _csum = struct.unpack(XTG_HEADER_FMT, page_bytes[:XTC_PAGE_HEADER_SIZE])
    if magic != XTG_MAGIC:
        raise ValueError(f"Expected XTG magic, got {magic!r}")
    expected = ((w + 7) // 8) * h
    if dsz != expected or len(page_bytes) != XTC_PAGE_HEADER_SIZE + expected:
        raise ValueError(f"XTG payload size mismatch: declared={dsz}, expected={expected}")
    return decode_xtg_to_u8(page_bytes[XTC_PAGE_HEADER_SIZE:], w, h)


def decode_xth_page(page_bytes: bytes) -> np.ndarray:
    """Decode an XTH (2-bit) page blob into an `(H, W)` uint8 4-tone array matching CrossPoint's LUT."""
    if len(page_bytes) < XTC_PAGE_HEADER_SIZE:
        raise ValueError("Truncated XTH page header")
    magic, w, h, _cm, _comp, dsz, _csum = struct.unpack(XTG_HEADER_FMT, page_bytes[:XTC_PAGE_HEADER_SIZE])
    if magic != XTH_MAGIC:
        raise ValueError(f"Expected XTH magic, got {magic!r}")
    expected = w * ((h + 7) // 8) * 2
    if dsz != expected or len(page_bytes) != XTC_PAGE_HEADER_SIZE + expected:
        raise ValueError(f"XTH payload size mismatch: declared={dsz}, expected={expected}")
    return decode_xth_to_u8(page_bytes[XTC_PAGE_HEADER_SIZE:], w, h)


def decode_page_blob(page_bytes: bytes) -> np.ndarray:
    """Decode either an XTG (1-bit) or XTH (2-bit) page blob into an `(H, W)` uint8 array."""
    if len(page_bytes) < 4:
        raise ValueError("Empty page blob")
    if page_bytes[:4] == XTG_MAGIC:
        return decode_xtg_page(page_bytes)
    if page_bytes[:4] == XTH_MAGIC:
        return decode_xth_page(page_bytes)
    raise ValueError(f"Unknown page magic: {page_bytes[:4]!r}")


def render_page_number_chip(page_index: int, total_pages: int) -> np.ndarray:
    """Render a crisp 11px-tall `N/Total` white-halo pixel-font badge (`uint8`, 0=Black, 255=White)."""
    return render_page_number_chip_u8(page_index, total_pages)


def _build_visual_bar_strip(
    logical_w: int,
    page_index: int,
    total_pages: int,
    chapter_starts: Sequence[int],
    bar_height: int,
    bit_depth: int,
) -> np.ndarray:
    """Reference visual progress strip generator used by bitplane overlay tests."""
    total_h = bar_height + 1
    strip = np.full((total_h, logical_w), 255 if bit_depth == 1 else 170, dtype=np.uint8)
    strip[0, :] = 255
    if bit_depth == 1 and bar_height >= 2:
        strip[-1, :] = 0
        strip[1:, 0] = 0
        strip[1:, -1] = 0
    frac = min(1.0, max(0.0, float(page_index + 1) / float(total_pages)))
    filled_w = max(1, min(logical_w, int(round(logical_w * frac))))
    strip[1:, :filled_w] = 0
    for cs in chapter_starts:
        if 0 < cs < total_pages:
            tx = max(1, min(logical_w - 2, int(round(logical_w * float(cs) / float(total_pages)))))
            strip[1:, tx] = 255 if tx < filled_w else 0
    return strip


def stamp_progress_bar_on_page(
    page_blob: bytes, page_index: int, total_pages: int, *, chapter_starts: Sequence[int] = (),
    bar_height: int = 4, skip_cover: bool = True, landscape_rotation: LandscapeRotation | None = None,
    show_progress_bar: bool = True, show_page_numbers: bool = False,
    insets: tuple[int, int, int, int] = (0, 0, 0, 0), corner_pad: int = 0,
) -> bytes:
    """Stamp a sleek reading progress bar and/or 5x7 synthetic page number directly onto an XTG/XTH blob."""
    if not show_progress_bar and not show_page_numbers:
        return page_blob
    if total_pages <= 0:
        return page_blob
    if show_progress_bar and bar_height <= 0:
        if not show_page_numbers:
            return page_blob
        show_progress_bar = False
    if page_index < 0 or page_index >= total_pages:
        raise ValueError(f"page_index {page_index} out of range for total_pages={total_pages}")
    if skip_cover and page_index == 0 and total_pages > 1:
        return page_blob
    if len(page_blob) < XTC_PAGE_HEADER_SIZE:
        raise ValueError("Truncated XTC page blob header")

    magic, w, h, _cm, _comp, dsz, _csum = struct.unpack(XTG_HEADER_FMT, page_blob[:XTC_PAGE_HEADER_SIZE])
    if magic not in (XTG_MAGIC, XTH_MAGIC):
        raise ValueError(f"Unsupported page magic for overlay: {magic!r}")
    if landscape_rotation not in _ROT_MAP:
        raise ValueError(f"Invalid landscape_rotation: {landscape_rotation!r}")

    bit_depth = 1 if magic == XTG_MAGIC else 2
    expected = ((w + 7) // 8) * h if bit_depth == 1 else w * ((h + 7) // 8) * 2
    if dsz != expected or len(page_blob) != XTC_PAGE_HEADER_SIZE + expected:
        raise ValueError(f"Page payload size mismatch: declared={dsz}, expected={expected}")

    stamped = stamp_overlay_on_payload(
        page_blob[XTC_PAGE_HEADER_SIZE:], w, h,
        bit_depth=bit_depth, page_index=page_index, total_pages=total_pages,
        chapter_starts=chapter_starts, bar_height=bar_height, skip_cover=skip_cover,
        rot_mode=_ROT_MAP[landscape_rotation], show_progress_bar=show_progress_bar,
        show_page_numbers=show_page_numbers, insets=insets, corner_pad=corner_pad,
    )
    return page_blob if stamped is None else page_blob[:XTC_PAGE_HEADER_SIZE] + stamped


def stamp_overlay_on_gray(
    gray: np.ndarray, page_index: int, total_pages: int, *, chapter_starts: Sequence[int] = (),
    bar_height: int = 4, bit_depth: int = 2, skip_cover: bool = True,
    landscape_rotation: LandscapeRotation | None = None, show_progress_bar: bool = True,
    show_page_numbers: bool = False, insets: tuple[int, int, int, int] = (0, 0, 0, 0), corner_pad: int = 0,
) -> np.ndarray:
    """Stamp progress bar and/or 5x7 page number directly onto a grayscale `(H, W)` uint8 canvas."""
    if (not show_progress_bar and not show_page_numbers) or total_pages <= 0:
        return gray
    if skip_cover and page_index == 0 and total_pages > 1:
        return gray
    if landscape_rotation not in _ROT_MAP:
        raise ValueError(f"Invalid landscape_rotation: {landscape_rotation!r}")
    return stamp_overlay_on_gray_u8(
        gray, bit_depth=1 if bit_depth == 1 else 2, page_index=page_index, total_pages=total_pages,
        chapter_starts=chapter_starts, bar_height=bar_height, skip_cover=skip_cover,
        rot_mode=_ROT_MAP[landscape_rotation], show_progress_bar=show_progress_bar,
        show_page_numbers=show_page_numbers, insets=insets, corner_pad=corner_pad,
    )
