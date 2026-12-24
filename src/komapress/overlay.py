"""Fast, bitplane-exact reading progress bar & synthetic page-number overlays for CrossPoint XTG/XTH."""

from __future__ import annotations

import struct
from collections.abc import Sequence

import numpy as np

from komapress.config import LandscapeRotation

XTG_MAGIC = b"XTG\x00"
XTH_MAGIC = b"XTH\x00"
XTG_HEADER_FMT = "<4sHHBBIQ"
XTC_PAGE_HEADER_SIZE = 22

# CrossPoint XTH 2-bit LUT -> 8-bit grayscale for preview/decoding
_XTH_TO_GRAY = np.array([255, 85, 170, 0], dtype=np.uint8)


def decode_xtg_page(page_bytes: bytes) -> np.ndarray:
    """Decode an XTG (1-bit) page blob into an `(H, W)` uint8 array (0=Black, 255=White)."""
    if len(page_bytes) < XTC_PAGE_HEADER_SIZE:
        raise ValueError("Truncated XTG page header")
    magic, w, h, _cm, _comp, dsz, _csum = struct.unpack(XTG_HEADER_FMT, page_bytes[:XTC_PAGE_HEADER_SIZE])
    if magic != XTG_MAGIC:
        raise ValueError(f"Expected XTG magic, got {magic!r}")
    rb = (w + 7) // 8
    expected = rb * h
    if dsz != expected or len(page_bytes) != XTC_PAGE_HEADER_SIZE + expected:
        raise ValueError(f"XTG payload size mismatch: declared={dsz}, expected={expected}")
    bits = np.unpackbits(
        np.frombuffer(page_bytes[XTC_PAGE_HEADER_SIZE:], dtype=np.uint8).reshape(h, rb), axis=1
    )[:, :w]
    return (bits * 255).astype(np.uint8)


def decode_xth_page(page_bytes: bytes) -> np.ndarray:
    """Decode an XTH (2-bit) page blob into an `(H, W)` uint8 4-tone array matching CrossPoint's LUT."""
    if len(page_bytes) < XTC_PAGE_HEADER_SIZE:
        raise ValueError("Truncated XTH page header")
    magic, w, h, _cm, _comp, dsz, _csum = struct.unpack(XTG_HEADER_FMT, page_bytes[:XTC_PAGE_HEADER_SIZE])
    if magic != XTH_MAGIC:
        raise ValueError(f"Expected XTH magic, got {magic!r}")
    cb = (h + 7) // 8
    plane_sz = w * cb
    expected = plane_sz * 2
    if dsz != expected or len(page_bytes) != XTC_PAGE_HEADER_SIZE + expected:
        raise ValueError(f"XTH payload size mismatch: declared={dsz}, expected={expected}")
    payload = np.frombuffer(page_bytes[XTC_PAGE_HEADER_SIZE:], dtype=np.uint8)
    p1 = np.unpackbits(payload[:plane_sz].reshape(w, cb), axis=1)[:, :h]
    p2 = np.unpackbits(payload[plane_sz:].reshape(w, cb), axis=1)[:, :h]
    pv_rtl = ((p1 << 1) | p2).T  # shape (h, w), columns stored right-to-left
    pv = pv_rtl[:, ::-1]
    return _XTH_TO_GRAY[pv]


def decode_page_blob(page_bytes: bytes) -> np.ndarray:
    """Decode either an XTG (1-bit) or XTH (2-bit) page blob into an `(H, W)` uint8 array."""
    if len(page_bytes) < 4:
        raise ValueError("Empty page blob")
    if page_bytes[:4] == XTG_MAGIC:
        return decode_xtg_page(page_bytes)
    if page_bytes[:4] == XTH_MAGIC:
        return decode_xth_page(page_bytes)
    raise ValueError(f"Unknown page magic: {page_bytes[:4]!r}")

# Ultra-crisp 5x7 pixel-exact bitmap font (digits 0-9 and '/') — zero external font files required!
_GLYPHS_5X7: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("01110", "10001", "00001", "00110", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
}


def render_page_number_chip(page_index: int, total_pages: int) -> np.ndarray:
    """Render a crisp 11px-tall `N/Total` white-halo pixel-font badge (`uint8`, 0=Black, 255=White)."""
    label = f"{page_index + 1}/{total_pages}"
    glyph_w = 5
    glyph_h = 7
    spacing = 1
    pad_x = 3
    pad_y = 2
    text_w = len(label) * glyph_w + max(0, len(label) - 1) * spacing
    chip = np.full((glyph_h + 2 * pad_y, text_w + 2 * pad_x), 255, dtype=np.uint8)
    x = pad_x
    for ch in label:
        rows = _GLYPHS_5X7.get(ch)
        if rows is not None:
            for ry, bits in enumerate(rows):
                for rx, b in enumerate(bits):
                    if b == "1":
                        chip[pad_y + ry, x + rx] = 0
        x += glyph_w + spacing
    return chip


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


def _gray_to_xth_planes(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map uint8 grayscale {0, 85, 170, 255} to CrossPoint XTH dual bitplanes (LUT [255, 85, 170, 0])."""
    b1 = ((gray < 43) | ((gray >= 128) & (gray < 213))).astype(np.uint8)
    b2 = (gray < 128).astype(np.uint8)
    return b1, b2


def _pack_xth_columns(gray_cols: np.ndarray) -> tuple[bytes, bytes]:
    """Encode a `(H, cols)` uint8 array of {0, 85, 170, 255} values into XTH dual bitplanes (RTL col order)."""
    b1_mat, b2_mat = _gray_to_xth_planes(gray_cols)
    p1 = np.packbits(b1_mat[:, ::-1].T, axis=1).tobytes()
    p2 = np.packbits(b2_mat[:, ::-1].T, axis=1).tobytes()
    return p1, p2


def _patch_visual_rect_on_blob(
    page_blob: bytes,
    bit_depth: int,
    w: int,
    h: int,
    rect: np.ndarray,
    vy0: int,
    vx0: int,
    landscape_rotation: LandscapeRotation | None,
) -> bytes:
    """Stamp a visual `(rh, rw)` uint8 patch at `(vy0, vx0)` onto an XTG or XTH page blob."""
    rh, rw = rect.shape

    if bit_depth == 1:
        rb = (w + 7) // 8
        # Fast tail-overwrite path for full-width bottom portrait strips
        if landscape_rotation is None and vx0 == 0 and rw == w:
            packed = np.packbits((rect >= 128).astype(np.uint8), axis=1).tobytes()
            out = bytearray(page_blob)
            start = XTC_PAGE_HEADER_SIZE + vy0 * rb
            out[start : start + len(packed)] = packed
            return bytes(out)

        bits = np.unpackbits(
            np.frombuffer(page_blob[XTC_PAGE_HEADER_SIZE:], dtype=np.uint8).reshape(h, rb),
            axis=1,
        )[:, :w].copy()
        if landscape_rotation is None:
            bits[vy0 : vy0 + rh, vx0 : vx0 + rw] = (rect >= 128).astype(np.uint8)
        elif landscape_rotation == "cw":
            # visual (vy, vx) -> physical (y=vx, x=w-1-vy) (matches np.rot90(..., k=3))
            rot_patch = (np.rot90(rect, k=3) >= 128).astype(np.uint8)
            px0 = w - (vy0 + rh)
            bits[vx0 : vx0 + rw, px0 : px0 + rh] = rot_patch
        else:
            # visual (vy, vx) -> physical (y=h-1-vx, x=vy) (matches np.rot90(..., k=1))
            rot_patch = (np.rot90(rect, k=1) >= 128).astype(np.uint8)
            py0 = h - (vx0 + rw)
            bits[py0 : py0 + rw, vy0 : vy0 + rh] = rot_patch
        return page_blob[:XTC_PAGE_HEADER_SIZE] + np.packbits(bits, axis=1).tobytes()

    # 2-bit XTH (column-major RTL dual bitplanes)
    cb = (h + 7) // 8
    plane_sz = w * cb
    payload = np.frombuffer(page_blob[XTC_PAGE_HEADER_SIZE:], dtype=np.uint8)

    # Fast column-slice path for full-width rotated strips
    if landscape_rotation is not None and vx0 == 0 and rw == h:
        out = bytearray(page_blob)
        if landscape_rotation == "cw":
            rot_cols = np.rot90(rect, k=3)
            px0 = w - (vy0 + rh)
        else:
            rot_cols = np.rot90(rect, k=1)
            px0 = vy0
        col_start = w - (px0 + rh)  # RTL column order: x=px0+rh-1 -> col_start
        p1_patch, p2_patch = _pack_xth_columns(rot_cols)
        off1 = XTC_PAGE_HEADER_SIZE + col_start * cb
        off2 = XTC_PAGE_HEADER_SIZE + plane_sz + col_start * cb
        out[off1 : off1 + len(p1_patch)] = p1_patch
        out[off2 : off2 + len(p2_patch)] = p2_patch
        return bytes(out)

    p1 = np.unpackbits(payload[:plane_sz].reshape(w, cb), axis=1)[:, :h].copy()
    p2 = np.unpackbits(payload[plane_sz:].reshape(w, cb), axis=1)[:, :h].copy()

    if landscape_rotation is None:
        s_rtl = rect[:, ::-1].T  # shape (rw, rh)
        c0 = w - (vx0 + rw)
        b1, b2 = _gray_to_xth_planes(s_rtl)
        p1[c0 : c0 + rw, vy0 : vy0 + rh] = b1
        p2[c0 : c0 + rw, vy0 : vy0 + rh] = b2
    elif landscape_rotation == "cw":
        rot_patch = np.rot90(rect, k=3)
        s_rtl = rot_patch[:, ::-1].T
        c0 = vy0
        b1, b2 = _gray_to_xth_planes(s_rtl)
        p1[c0 : c0 + rh, vx0 : vx0 + rw] = b1
        p2[c0 : c0 + rh, vx0 : vx0 + rw] = b2
    else:
        rot_patch = np.rot90(rect, k=1)
        s_rtl = rot_patch[:, ::-1].T
        c0 = w - (vy0 + rh)
        py0 = h - (vx0 + rw)
        b1, b2 = _gray_to_xth_planes(s_rtl)
        p1[c0 : c0 + rh, py0 : py0 + rw] = b1
        p2[c0 : c0 + rh, py0 : py0 + rw] = b2

    return page_blob[:XTC_PAGE_HEADER_SIZE] + np.packbits(p1, axis=1).tobytes() + np.packbits(p2, axis=1).tobytes()


def stamp_progress_bar_on_page(
    page_blob: bytes,
    page_index: int,
    total_pages: int,
    *,
    chapter_starts: Sequence[int] = (),
    bar_height: int = 4,
    skip_cover: bool = True,
    landscape_rotation: LandscapeRotation | None = None,
    show_progress_bar: bool = True,
    show_page_numbers: bool = False,
    insets: tuple[int, int, int, int] = (0, 0, 0, 0),
    corner_pad: int = 0,
) -> bytes:
    """Stamp a sleek reading progress bar and/or crisp 5×7 synthetic page number (`N/Total`)
    directly onto an encoded XTG (1-bit) or XTH (2-bit) page blob.

    - `page_index`: 0-based page index in the combined volume (`0 .. total_pages - 1`).
    - `chapter_starts`: 0-based page indices where chapters begin (drawn as contrasting 1px ticks).
    - `landscape_rotation`: `None` for upright portrait pages, or `"cw"`/`"ccw"` for rotated
      `landscape_halves` pages so the overlay lands along the reader's visual bottom edge.
    - `insets`: native portrait bezel insets `(top, right, bottom, left)` rotated automatically.
    - `corner_pad`: extra horizontal corner clearance keeping the footer inside rounded glass corners.
    """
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
    if landscape_rotation not in (None, "cw", "ccw"):
        raise ValueError(f"Invalid landscape_rotation: {landscape_rotation!r}")

    bit_depth = 1 if magic == XTG_MAGIC else 2
    expected = ((w + 7) // 8) * h if bit_depth == 1 else w * ((h + 7) // 8) * 2
    if dsz != expected or len(page_blob) != XTC_PAGE_HEADER_SIZE + expected:
        raise ValueError(f"Page payload size mismatch: declared={dsz}, expected={expected}")

    lw, lh = (h, w) if landscape_rotation is not None else (w, h)
    it, ir, ib, il = (max(0, int(v)) for v in insets)
    if landscape_rotation == "cw":
        l_it, l_ir, l_ib, l_il = ir, ib, il, it
    elif landscape_rotation == "ccw":
        l_it, l_ir, l_ib, l_il = il, it, ir, ib
    else:
        l_it, l_ir, l_ib, l_il = it, ir, ib, il
    cp = max(0, int(corner_pad))
    x_left = max(l_il, cp)
    x_right = lw - max(l_ir, cp)
    avail_lw = x_right - x_left
    y_bot = lh - l_ib
    avail_lh = y_bot - l_it
    if avail_lw < 16 or avail_lh < 8:
        return page_blob

    # Case 1: Progress bar ONLY (bit-exact fast path)
    if show_progress_bar and not show_page_numbers:
        total_h = bar_height + 1
        if avail_lw < 16 or avail_lh < total_h + 4:
            return page_blob
        strip = _build_visual_bar_strip(avail_lw, page_index, total_pages, chapter_starts, bar_height, bit_depth)
        return _patch_visual_rect_on_blob(page_blob, bit_depth, w, h, strip, y_bot - total_h, x_left, landscape_rotation)

    chip = render_page_number_chip(page_index, total_pages)
    ch_h, ch_w = chip.shape

    # Case 2: Synthetic page numbers ONLY (compact bottom-right badge, zero full-width footprint!)
    if show_page_numbers and not show_progress_bar:
        if avail_lw < ch_w + 4 or avail_lh < ch_h + 4:
            return page_blob
        return _patch_visual_rect_on_blob(
            page_blob, bit_depth, w, h, chip, y_bot - ch_h, x_right - ch_w, landscape_rotation
        )

    # Case 3: Progress bar + synthetic page number combined on the bottom edge (zero overlap!)
    bar_total_h = bar_height + 1
    if avail_lw < ch_w + 20 or avail_lh < max(bar_total_h, ch_h) + 4:
        if avail_lw >= 16 and avail_lh >= bar_total_h + 4:
            strip = _build_visual_bar_strip(avail_lw, page_index, total_pages, chapter_starts, bar_height, bit_depth)
            return _patch_visual_rect_on_blob(
                page_blob, bit_depth, w, h, strip, y_bot - bar_total_h, x_left, landscape_rotation
            )
        return page_blob

    bar_w = avail_lw - ch_w
    bar_strip = _build_visual_bar_strip(bar_w, page_index, total_pages, chapter_starts, bar_height, bit_depth)
    # Stamp progress bar on bottom-left [x_left..x_left+bar_w) and page-number badge on bottom-right [x_right-ch_w..x_right)
    out_blob = _patch_visual_rect_on_blob(
        page_blob, bit_depth, w, h, bar_strip, y_bot - bar_total_h, x_left, landscape_rotation
    )
    return _patch_visual_rect_on_blob(
        out_blob, bit_depth, w, h, chip, y_bot - ch_h, x_right - ch_w, landscape_rotation
    )
