"""Fast, bitplane-exact reading progress bar overlay for CrossPoint XTG (1-bit) and XTH (2-bit) pages."""

from __future__ import annotations

import struct
from collections.abc import Sequence

import numpy as np

from komapress.config import LandscapeRotation

XTG_MAGIC = b"XTG\x00"
XTH_MAGIC = b"XTH\x00"
XTG_HEADER_FMT = "<4sHHBBIQ"
XTC_PAGE_HEADER_SIZE = 22


def _build_visual_bar_strip(
    logical_w: int,
    page_index: int,
    total_pages: int,
    chapter_starts: Sequence[int],
    bar_height: int,
    bit_depth: int,
) -> np.ndarray:
    """Build a `(bar_height + 1, logical_w)` uint8 visual progress strip.

    - Row 0: pure white (`255`) 1px separator halo so the bar remains legible over dark full-bleed panels.
    - Rows 1..bar_height: subtle track (white in 1-bit with 1px black bottom rule; light gray `170` in 2-bit),
      solid black (`0`) progress fill left-to-right, and crisp contrasting 1px chapter tick notches.
    """
    total_h = bar_height + 1
    track_val = 255 if bit_depth == 1 else 170
    strip = np.full((total_h, logical_w), track_val, dtype=np.uint8)
    strip[0, :] = 255  # 1px white contrast halo separating bar from artwork

    if bit_depth == 1 and bar_height >= 2:
        # Subtle 1px bottom hairline so the unfilled track remains visible on pure white pages
        strip[-1, :] = 0
        strip[1:, 0] = 0
        strip[1:, -1] = 0

    frac = min(1.0, max(0.0, float(page_index + 1) / float(total_pages)))
    filled_w = max(1, min(logical_w, int(round(logical_w * frac))))
    strip[1:, :filled_w] = 0

    # Contrasting 1px chapter boundary tick marks (white inside filled portion, black in unfilled portion)
    for cs in chapter_starts:
        if 0 < cs < total_pages:
            tx = max(1, min(logical_w - 2, int(round(logical_w * float(cs) / float(total_pages)))))
            strip[1:, tx] = 255 if tx < filled_w else 0

    return strip


def _pack_xth_columns(gray_cols: np.ndarray) -> tuple[bytes, bytes]:
    """Encode a `(H, cols)` uint8 array of {0, 85, 170, 255} values into XTH dual bitplanes (RTL col order).

    CrossPoint XTH LUT (`_XTH_TO_GRAY = [255, 85, 170, 0]`):
      255 -> 0 (b1=0, b2=0)
       85 -> 1 (b1=0, b2=1)
      170 -> 2 (b1=1, b2=0)
        0 -> 3 (b1=1, b2=1)
    """
    b1_mat = ((gray_cols < 43) | ((gray_cols >= 128) & (gray_cols < 213))).astype(np.uint8)
    b2_mat = (gray_cols < 128).astype(np.uint8)
    # Columns stored right-to-left (x = W-1 down to 0), each column packed MSB-first along Y
    p1 = np.packbits(b1_mat[:, ::-1].T, axis=1).tobytes()
    p2 = np.packbits(b2_mat[:, ::-1].T, axis=1).tobytes()
    return p1, p2


def stamp_progress_bar_on_page(
    page_blob: bytes,
    page_index: int,
    total_pages: int,
    *,
    chapter_starts: Sequence[int] = (),
    bar_height: int = 4,
    skip_cover: bool = True,
    landscape_rotation: LandscapeRotation | None = None,
) -> bytes:
    """Stamp a sleek reading progress bar directly onto an encoded XTG (1-bit) or XTH (2-bit) page blob.

    - `page_index`: 0-based page index in the combined volume (`0 .. total_pages - 1`).
    - `chapter_starts`: 0-based page indices where chapters begin (drawn as contrasting 1px ticks).
    - `landscape_rotation`: pass `None` for upright portrait pages, or `"cw"`/`"ccw"` for rotated
      `landscape_halves` pages so the bar is stamped along the reader's visual bottom edge.
    """
    if total_pages <= 0 or bar_height <= 0:
        return page_blob
    if page_index < 0 or page_index >= total_pages:
        raise ValueError(f"page_index {page_index} out of range for total_pages={total_pages}")
    if skip_cover and page_index == 0 and total_pages > 1:
        return page_blob
    if len(page_blob) < XTC_PAGE_HEADER_SIZE:
        raise ValueError("Truncated XTC page blob header")

    magic, w, h, _cm, _comp, dsz, _csum = struct.unpack(XTG_HEADER_FMT, page_blob[:XTC_PAGE_HEADER_SIZE])
    if magic not in (XTG_MAGIC, XTH_MAGIC):
        raise ValueError(f"Unsupported page magic for progress bar: {magic!r}")
    if landscape_rotation not in (None, "cw", "ccw"):
        raise ValueError(f"Invalid landscape_rotation: {landscape_rotation!r}")

    bit_depth = 1 if magic == XTG_MAGIC else 2
    lw, lh = (h, w) if landscape_rotation is not None else (w, h)
    total_h = bar_height + 1
    if lw < 16 or lh < total_h + 4:
        return page_blob

    strip = _build_visual_bar_strip(lw, page_index, total_pages, chapter_starts, bar_height, bit_depth)

    if bit_depth == 1:
        rb = (w + 7) // 8
        expected = rb * h
        if dsz != expected or len(page_blob) != XTC_PAGE_HEADER_SIZE + expected:
            raise ValueError(f"XTG payload size mismatch: declared={dsz}, expected={expected}")

        if landscape_rotation is None:
            # Fast path: pack ONLY the bottom `total_h` rows and patch the tail directly!
            bits = (strip >= 128).astype(np.uint8)
            packed = np.packbits(bits, axis=1).tobytes()
            out = bytearray(page_blob)
            start = XTC_PAGE_HEADER_SIZE + (h - total_h) * rb
            out[start : start + len(packed)] = packed
            return bytes(out)

        # Rotated landscape halves: transform strip via the exact same np.rot90 as dither.py
        bits = np.unpackbits(
            np.frombuffer(page_blob[XTC_PAGE_HEADER_SIZE:], dtype=np.uint8).reshape(h, rb),
            axis=1,
        )[:, :w].copy()
        if landscape_rotation == "cw":
            rot_strip = (np.rot90(strip, k=3) >= 128).astype(np.uint8)  # shape (h, total_h)
            bits[:, :total_h] = rot_strip
        else:
            rot_strip = (np.rot90(strip, k=1) >= 128).astype(np.uint8)  # shape (h, total_h)
            bits[:, w - total_h :] = rot_strip
        packed = np.packbits(bits, axis=1).tobytes()
        return page_blob[:XTC_PAGE_HEADER_SIZE] + packed

    # 2-bit XTH (column-major right-to-left dual bitplanes)
    cb = (h + 7) // 8
    plane_sz = w * cb
    expected = plane_sz * 2
    if dsz != expected or len(page_blob) != XTC_PAGE_HEADER_SIZE + expected:
        raise ValueError(f"XTH payload size mismatch: declared={dsz}, expected={expected}")

    payload = np.frombuffer(page_blob[XTC_PAGE_HEADER_SIZE:], dtype=np.uint8)
    if landscape_rotation is not None:
        # Fast column-slice patch: rotated strip touches ONLY `total_h` physical columns!
        out = bytearray(page_blob)
        if landscape_rotation == "cw":
            rot_cols = np.rot90(strip, k=3)  # physical x = 0 .. total_h - 1
            col_start = w - total_h  # in RTL column storage, x=0 is at col=w-1
        else:
            rot_cols = np.rot90(strip, k=1)  # physical x = w - total_h .. w - 1
            col_start = 0  # in RTL column storage, x=w-1 is at col=0
        p1_patch, p2_patch = _pack_xth_columns(rot_cols)
        off1 = XTC_PAGE_HEADER_SIZE + col_start * cb
        off2 = XTC_PAGE_HEADER_SIZE + plane_sz + col_start * cb
        out[off1 : off1 + len(p1_patch)] = p1_patch
        out[off2 : off2 + len(p2_patch)] = p2_patch
        return bytes(out)

    # Portrait XTH: patch bottom `total_h` rows across all columns (CrossPoint LUT: [255, 85, 170, 0])
    p1 = np.unpackbits(payload[:plane_sz].reshape(w, cb), axis=1)[:, :h].copy()
    p2 = np.unpackbits(payload[plane_sz:].reshape(w, cb), axis=1)[:, :h].copy()
    # Columns in p1/p2 are stored right-to-left (col 0 == x=w-1), so reverse strip horizontally
    s_rtl = strip[:, ::-1].T  # shape (w, total_h)
    p1[:, h - total_h :] = ((s_rtl < 43) | ((s_rtl >= 128) & (s_rtl < 213))).astype(np.uint8)
    p2[:, h - total_h :] = (s_rtl < 128).astype(np.uint8)
    packed_p1 = np.packbits(p1, axis=1).tobytes()
    packed_p2 = np.packbits(p2, axis=1).tobytes()
    return page_blob[:XTC_PAGE_HEADER_SIZE] + packed_p1 + packed_p2
