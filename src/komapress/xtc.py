"""CrossPoint v2.1.0 XTC/XTCH binary container writer, reader, validator, and chapter encoder."""

from __future__ import annotations

import hashlib
import logging
import os
import struct
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from komapress._native import floyd_serp_to_xtg
from komapress.config import EncoderConfig
from komapress.detectors import PanelDetector, get_detector
from komapress.dither import render_canvas_to_page
from komapress.image_ops import (
    decode_gray_image,
    estimate_skew_angle,
    is_blank_page,
    normalize_levels,
    prune_page_numbers,
    split_spread_smart,
    trim_margins,
)
from komapress.overlay import (
    XTC_PAGE_HEADER_SIZE,
    XTG_HEADER_FMT,
    XTG_MAGIC,
    XTH_MAGIC,
    stamp_progress_bar_on_page,
)
from komapress.packer import (
    compose_screen,
    pack_upright_dp,
    rotate_insets_for_landscape,
    smart_split_landscape_halves,
)
from komapress.panels import PanelRegion, detect_panel_regions, infer_canvas_bg
from komapress.sources import iter_source_images

log = logging.getLogger("komapress")

XTC_MAGIC = b"XTC\x00"
XTCH_MAGIC = b"XTCH"

XTC_HEADER_FMT = "<4sBBHBBBBIQQQQQ"
XTC_HEADER_SIZE = 56
XTC_METADATA_SIZE = 256
XTC_CHAPTER_SIZE = 96
XTC_PAGE_ENTRY_SIZE = 16

# CrossPoint XTH 2-bit LUT -> 8-bit grayscale for preview/decoding
_XTH_TO_GRAY = np.array([255, 85, 170, 0], dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class XtcChapter:
    name: str
    start_page: int  # 0-based inclusive (matches CrossPoint XtcParser)
    end_page: int    # 0-based inclusive


@dataclass(frozen=True, slots=True)
class XtcPageEntry:
    offset: int
    size: int
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class XtcMetadata:
    magic: bytes
    version: tuple[int, int]
    bit_depth: int
    page_count: int
    read_direction: int  # 1 = RTL, 0 = LTR
    width: int
    height: int
    title: str
    author: str
    chapters: tuple[XtcChapter, ...]
    pages: tuple[XtcPageEntry, ...]
    publisher: str = ""
    language: str = ""
    has_thumbnails: bool = False
    thumb_width: int = 0
    thumb_height: int = 0


def _resolve_detector(cfg: EncoderConfig, detector: PanelDetector | None) -> PanelDetector | None:
    if detector is not None:
        return detector
    key = cfg.detector.strip().lower()
    if key == "classical":
        return None
    if key == "onnx":
        return get_detector("onnx", model_path=cfg.detector_model)
    kwargs = {"model_path": cfg.detector_model} if cfg.detector_model else {}
    return get_detector(key, **kwargs)


def _detect_regions(
    bp: Image.Image, cfg: EncoderConfig, detector: PanelDetector | None
) -> tuple[list[PanelRegion], int]:
    if detector is not None:
        return detector.detect(bp, rtl=cfg.rtl, target_w=cfg.width, target_h=cfg.height)
    return detect_panel_regions(
        bp,
        rtl=cfg.rtl,
        target_w=cfg.width,
        target_h=cfg.height,
        diagonal_panels=cfg.diagonal_panels,
        split_wide_panels=cfg.split_wide_panels,
    )


def _footer_reserve_px(cfg: EncoderConfig, screen_h: int) -> int:
    """Reserve clean bottom clearance when progress bar or page numbers are stamped."""
    bar_h = (cfg.progress_bar_height + 2) if cfg.progress_bar else 0
    num_h = 12 if cfg.page_numbers else 0
    reserve = max(bar_h, num_h)
    return min(reserve, screen_h // 8) if reserve > 0 else 0


def encode_image_to_canvases(
    img_bytes: bytes,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
) -> list[Image.Image]:
    """Run full decode -> spread split -> folio prune -> trim -> normalize -> panel/layout pipeline."""
    cfg = config or EncoderConfig()
    eff_det = _resolve_detector(cfg, detector)
    gray = decode_gray_image(img_bytes)
    w, h = gray.size
    if cfg.split_spreads and w > h * 1.15:
        base_pages = split_spread_smart(gray, rtl=cfg.rtl)
    else:
        base_pages = [gray]

    it, ir, ib, il = cfg.bezel_insets
    vis_w = max(1, cfg.width - il - ir)
    vis_h = max(1, cfg.height - it - ib)
    footer_res = _footer_reserve_px(cfg, vis_h)
    pack_h = max(1, vis_h - footer_res)
    canvases: list[Image.Image] = []
    for bp in base_pages:
        if cfg.skip_blank_pages and is_blank_page(bp):
            continue
        if cfg.prune_page_numbers:
            bp = prune_page_numbers(bp)
        bp = normalize_levels(trim_margins(bp, pad=cfg.margin_pad))
        if cfg.skip_blank_pages and is_blank_page(bp):
            continue
        if cfg.layout_mode == "smart_panels":
            regions, bg_val = _detect_regions(bp, cfg, eff_det)
            boxes = [list(r.box) for r in regions]
            screens = pack_upright_dp(
                bp,
                boxes,
                rtl=cfg.rtl,
                target_w=vis_w,
                target_h=pack_h,
                target_zoom=cfg.target_zoom,
                max_zoom=cfg.max_zoom,
                min_solo_ratio=cfg.min_solo_ratio,
                gap=cfg.panel_gap,
            )
            # Automatic crooked-scan deskew: ONLY when straight packing collapsed to 1 whole screen
            # (either p=1 or unsplit full-width strips from mild 1.0..1.6 deg skew) AND a small global
            # rotation unlocks genuine multi-panel zoomed screens!
            if cfg.auto_deskew and len(screens) == 1 and screens[0][2] == "whole":
                ang = estimate_skew_angle(bp)
                if ang != 0.0:
                    rot_raw = bp.rotate(ang, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=bg_val)
                    # On black-gutter pages preserve enough outer black border so panel detection's
                    # perimeter black-gutter check succeeds after rotation.
                    rot_pad = (
                        max(cfg.margin_pad, int(round(0.025 * min(rot_raw.size))))
                        if bg_val == 0
                        else cfg.margin_pad
                    )
                    rot = trim_margins(rot_raw, pad=rot_pad)
                    r_regions, r_bg = _detect_regions(rot, cfg, eff_det)
                    r_boxes = [list(r.box) for r in r_regions]
                    if len(r_boxes) >= max(3, len(boxes) + 2):
                        r_screens = pack_upright_dp(
                            rot,
                            r_boxes,
                            rtl=cfg.rtl,
                            target_w=vis_w,
                            target_h=pack_h,
                            target_zoom=cfg.target_zoom,
                            max_zoom=cfg.max_zoom,
                            min_solo_ratio=cfg.min_solo_ratio,
                            gap=cfg.panel_gap,
                        )
                        if len(r_screens) >= 2:
                            bp, regions, boxes, bg_val, screens = rot, r_regions, r_boxes, r_bg, r_screens
            whole_fallback = (
                len(screens) == 1
                and screens[0][2] == "whole"
                and screens[0][0] == [[0, 0, bp.width, bp.height]]
            )
            pos = 0
            for grp, scs, layout in screens:
                if whole_fallback or pos + len(grp) > len(regions):
                    grp_polys = None
                    grp_masks = None
                else:
                    grp_polys = [regions[pos + m].polygon for m in range(len(grp))]
                    grp_masks = [regions[pos + m].mask for m in range(len(grp))]
                    pos += len(grp)
                canvases.append(
                    compose_screen(
                        bp,
                        grp,
                        scs,
                        layout,
                        rtl=cfg.rtl,
                        target_w=cfg.width,
                        target_h=cfg.height,
                        gap=cfg.panel_gap,
                        bg=bg_val,
                        polygons=grp_polys,
                        masks=grp_masks,
                        bottom_reserve=footer_res,
                        insets=cfg.bezel_insets,
                    )
                )
        elif cfg.layout_mode == "landscape_halves":
            land_w, land_h = cfg.height, cfg.width
            l_rot = cfg.landscape_rotation if cfg.width != cfg.height else None
            l_insets = rotate_insets_for_landscape(cfg.bezel_insets, l_rot)
            l_it, l_ir, l_ib, l_il = l_insets
            land_vis_w = max(1, land_w - l_il - l_ir)
            land_vis_h = max(1, land_h - l_it - l_ib)
            land_res = _footer_reserve_px(cfg, land_vis_h)
            land_pack_h = max(1, land_vis_h - land_res)
            slices = smart_split_landscape_halves(bp, pad=cfg.margin_pad)
            for sl in slices:
                sw, sh = sl.size
                bg_val = infer_canvas_bg(np.asarray(sl, dtype=np.uint8))
                sc = min(land_vis_w / float(max(1, sw)), land_pack_h / float(max(1, sh)))
                canvases.append(
                    compose_screen(
                        sl, [[0, 0, sw, sh]], [sc], "whole",
                        rtl=cfg.rtl, target_w=land_w, target_h=land_h, gap=0, bg=bg_val,
                        bottom_reserve=land_res,
                        insets=l_insets,
                    )
                )
        else:  # "whole"
            gw, gh = bp.size
            bg_val = infer_canvas_bg(np.asarray(bp, dtype=np.uint8))
            sc = min(vis_w / float(max(1, gw)), pack_h / float(max(1, gh)))
            canvases.append(
                compose_screen(
                    bp, [[0, 0, gw, gh]], [sc], "whole",
                    rtl=cfg.rtl, target_w=cfg.width, target_h=cfg.height, gap=0, bg=bg_val,
                    bottom_reserve=footer_res,
                    insets=cfg.bezel_insets,
                )
            )
    return canvases


def encode_image_bytes(
    img_bytes: bytes,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
) -> list[bytes]:
    """Convert raw comic/manga image bytes into 1+ CrossPoint XTG (1-bit) or XTH (2-bit) page blobs."""
    cfg = config or EncoderConfig()
    return [render_canvas_to_page(c, cfg) for c in encode_image_to_canvases(img_bytes, cfg, detector=detector)]


def encode_chapter_canvases(
    source_path: Path,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
) -> list[Image.Image]:
    """Encode a directory, image, CBZ/ZIP, EPUB, PDF, or CBR archive into rendered grayscale canvases."""
    cfg = config or EncoderConfig()
    eff_det = _resolve_detector(cfg, detector)
    canvases: list[Image.Image] = []
    for label, raw_bytes in iter_source_images(source_path, pdf_target_height=cfg.pdf_target_height):
        try:
            canvases.extend(encode_image_to_canvases(raw_bytes, cfg, detector=eff_det))
        except Exception as exc:
            log.warning("Skipping unreadable image %s in %s: %s", label, source_path.name, exc)
    return canvases


def encode_chapter_source(
    source_path: Path,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
) -> list[bytes]:
    """Encode a directory, single image, CBZ/ZIP, EPUB comic, PDF, or CBR/RAR archive into XTG/XTH pages."""
    cfg = config or EncoderConfig()
    eff_det = _resolve_detector(cfg, detector)
    pages: list[bytes] = []
    for label, raw_bytes in iter_source_images(source_path, pdf_target_height=cfg.pdf_target_height):
        try:
            pages.extend(encode_image_bytes(raw_bytes, cfg, detector=eff_det))
        except Exception as exc:
            log.warning("Skipping unreadable image %s in %s: %s", label, source_path.name, exc)
    return pages


def get_or_encode_chapter_cached(
    source_path: Path,
    cache_dir: Path,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
) -> list[bytes]:
    """Encode a chapter with thread-safe, config-versioned atomic disk caching."""
    cfg = config or EncoderConfig()
    cache_dir.mkdir(parents=True, exist_ok=True)
    page_sz = cfg.page_size
    ext = ".xtgc" if cfg.bit_depth == 1 else ".xthc"

    if source_path.is_dir():
        stat_sig = "|".join(
            f"{p.relative_to(source_path)}:{p.stat().st_size}:{p.stat().st_mtime_ns}"
            for p in sorted(source_path.rglob("*"), key=lambda x: str(x))
            if p.is_file()
        )
    else:
        st = source_path.stat()
        stat_sig = f"{source_path.resolve()}:{st.st_size}:{st.st_mtime_ns}"

    key = hashlib.sha1(f"{stat_sig}:{cfg.cache_signature()}".encode()).hexdigest()
    cache_file = cache_dir / f"{key}{ext}"

    if cache_file.exists():
        raw = cache_file.read_bytes()
        if len(raw) >= 4:
            count = struct.unpack("<I", raw[:4])[0]
            if len(raw) == 4 + count * page_sz:
                return [raw[4 + i * page_sz : 4 + (i + 1) * page_sz] for i in range(count)]

    pages = encode_chapter_source(source_path, cfg, detector=detector)
    tmp = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<I", len(pages)))
        for p in pages:
            f.write(p)
    os.replace(tmp, cache_file)
    return pages


def _padded_utf8(text: str, size: int) -> bytes:
    """Encode UTF-8 safely without splitting multi-byte codepoints at the `size - 1` boundary."""
    raw = text.encode("utf-8", errors="ignore")[: size - 1].decode("utf-8", errors="ignore").encode("utf-8")
    return raw + b"\x00" * (size - len(raw))


def _build_cover_thumbnail_xtg(
    page0_blob: bytes,
    max_side: int = 200,
    landscape_rotation: str | None = None,
) -> tuple[bytes, int, int]:
    """Build an upright downscaled 1-bit XTG cover thumbnail from page 0 for stock Xteink `thumbOffset`."""
    arr = decode_page_blob(page0_blob)
    if landscape_rotation == "cw":
        arr = np.rot90(arr, k=1)
    elif landscape_rotation == "ccw":
        arr = np.rot90(arr, k=3)
    src = Image.fromarray(arr, mode="L")
    sw, sh = src.size
    scale = min(1.0, float(max_side) / float(max(1, sw, sh)))
    tw = max(8, int(round(sw * scale)))
    th = max(8, int(round(sh * scale)))
    thumb = src.resize((tw, th), Image.Resampling.LANCZOS)
    t_arr = np.ascontiguousarray(thumb, dtype=np.uint8)
    raw = floyd_serp_to_xtg(t_arr, 0.94, 128.0).tobytes()
    header = struct.pack(XTG_HEADER_FMT, XTG_MAGIC, tw, th, 0, 0, len(raw), 0)
    return header + raw, tw, th


def build_xtc_volume(
    output_path: Path,
    title: str,
    author: str,
    chapters: Iterable[tuple[str, list[bytes]]],
    config: EncoderConfig | None = None,
    *,
    bit_depth: int | None = None,
    width: int | None = None,
    height: int | None = None,
    rtl: bool | None = None,
    publisher: str = "",
    language: str = "",
    progress_bar: bool | None = None,
    progress_bar_height: int | None = None,
    progress_bar_skip_cover: bool | None = None,
    page_numbers: bool | None = None,
    embed_thumbnail: bool | None = None,
) -> tuple[int, int]:
    """Assemble encoded XTG/XTH page blobs into a CrossPoint v2.1.0 compliant `.xtc`/`.xtch` volume."""
    cfg = config or EncoderConfig()
    eff_bd = cfg.bit_depth if bit_depth is None else bit_depth
    eff_w = cfg.width if width is None else width
    eff_h = cfg.height if height is None else height
    eff_rtl = cfg.rtl if rtl is None else rtl
    eff_bar = cfg.progress_bar if progress_bar is None else progress_bar
    eff_bar_h = cfg.progress_bar_height if progress_bar_height is None else progress_bar_height
    eff_skip_cover = cfg.progress_bar_skip_cover if progress_bar_skip_cover is None else progress_bar_skip_cover
    eff_page_nums = cfg.page_numbers if page_numbers is None else page_numbers
    eff_thumb = cfg.embed_thumbnail if embed_thumbnail is None else embed_thumbnail

    if eff_bd not in (1, 2):
        raise ValueError(f"bit_depth must be 1 or 2, got {eff_bd}")
    if eff_bar and (
        not isinstance(eff_bar_h, int) or isinstance(eff_bar_h, bool) or not (2 <= eff_bar_h <= 24)
    ):
        raise ValueError(f"progress_bar_height must be an int in [2, 24], got {eff_bar_h!r}")

    expected_magic = XTG_MAGIC if eff_bd == 1 else XTH_MAGIC
    expected_data_sz = (
        ((eff_w + 7) // 8) * eff_h if eff_bd == 1 else eff_w * ((eff_h + 7) // 8) * 2
    )
    expected_page_sz = XTC_PAGE_HEADER_SIZE + expected_data_sz

    all_pages: list[bytes] = []
    chap_records: list[tuple[str, int, int]] = []

    for chap_name, chap_pages in chapters:
        if not chap_pages:
            continue
        start_1 = len(all_pages) + 1
        for p in chap_pages:
            if len(p) != expected_page_sz:
                raise ValueError(
                    f"Page blob size mismatch: expected {expected_page_sz} bytes, got {len(p)} bytes"
                )
            p_magic, pw, ph, _cm, _comp, dsz, _csum = struct.unpack(XTG_HEADER_FMT, p[:XTC_PAGE_HEADER_SIZE])
            if p_magic != expected_magic or pw != eff_w or ph != eff_h or dsz != expected_data_sz:
                raise ValueError(
                    f"Page blob header mismatch: expected {expected_magic!r} {eff_w}x{eff_h} "
                    f"({expected_data_sz}B), got {p_magic!r} {pw}x{ph} ({dsz}B)"
                )
            all_pages.append(p)
        end_1 = len(all_pages)
        chap_records.append((chap_name, start_1, end_1))

    if not all_pages:
        raise ValueError("Cannot build empty XTC volume")
    if len(all_pages) > 65535:
        raise ValueError(f"XTC max pageCount is 65535, got {len(all_pages)}")

    metadata_offset = XTC_HEADER_SIZE
    chapter_offset = metadata_offset + XTC_METADATA_SIZE
    chapters_size = len(chap_records) * XTC_CHAPTER_SIZE
    page_table_offset = chapter_offset + chapters_size
    page_table_size = len(all_pages) * XTC_PAGE_ENTRY_SIZE
    data_offset = page_table_offset + page_table_size

    file_magic = XTC_MAGIC if eff_bd == 1 else XTCH_MAGIC
    read_dir = 1 if eff_rtl else 0

    rot_arg = cfg.landscape_rotation if (cfg.layout_mode == "landscape_halves" and eff_w != eff_h) else None

    thumb_blob_info: tuple[bytes, int, int] | None = None
    if eff_thumb:
        thumb_blob_info = _build_cover_thumbnail_xtg(all_pages[0], landscape_rotation=rot_arg)

    if eff_bar or eff_page_nums:
        chap_starts_0 = [start_1 - 1 for _, start_1, _ in chap_records]
        total_n = len(all_pages)
        all_pages = [
            stamp_progress_bar_on_page(
                blob,
                idx,
                total_n,
                chapter_starts=chap_starts_0,
                bar_height=eff_bar_h,
                skip_cover=eff_skip_cover,
                landscape_rotation=rot_arg,
                show_progress_bar=eff_bar,
                show_page_numbers=eff_page_nums,
                insets=cfg.bezel_insets,
                corner_pad=cfg.footer_corner_pad,
            )
            for idx, blob in enumerate(all_pages)
        ]

    page_table = bytearray()
    cur_off = data_offset
    for page_data in all_pages:
        page_table += struct.pack("<QIHH", cur_off, len(page_data), eff_w, eff_h)
        cur_off += len(page_data)

    thumb_section = b""
    thumb_offset = 0
    if thumb_blob_info is not None:
        thumb_blob, tw, th = thumb_blob_info
        thumb_offset = cur_off
        thumb_entry = struct.pack("<QIHH", thumb_offset + XTC_PAGE_ENTRY_SIZE, len(thumb_blob), tw, th)
        thumb_section = thumb_entry + thumb_blob

    header = struct.pack(
        XTC_HEADER_FMT,
        file_magic,
        1,  # versionMajor
        0,  # versionMinor
        len(all_pages),
        read_dir,
        1,  # hasMetadata
        1 if eff_thumb else 0,  # hasThumbnails
        1 if chap_records else 0,  # hasChapters
        0,  # currentPage
        metadata_offset,
        page_table_offset,
        data_offset,
        thumb_offset,
        chapter_offset if chap_records else 0,
    )

    metadata = (
        _padded_utf8(title, 128)
        + _padded_utf8(author, 64)
        + _padded_utf8(publisher, 32)
        + _padded_utf8(language, 16)
        + struct.pack("<IHH", 0, 0, min(65535, len(chap_records)))
        + (b"\x00" * 8)
    )
    chapter_bytes = bytearray()
    for name, start_1, end_1 in chap_records:
        chapter_bytes += _padded_utf8(name, 80)
        chapter_bytes += struct.pack("<HH", start_1, end_1)
        chapter_bytes += b"\x00" * 12

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("wb") as f:
        f.write(header)
        f.write(metadata)
        f.write(chapter_bytes)
        f.write(page_table)
        for page_data in all_pages:
            f.write(page_data)
        if thumb_section:
            f.write(thumb_section)
    os.replace(tmp, output_path)
    return len(all_pages), len(chap_records)


# ---- Strict CrossPoint XTC/XTCH Spec Reader & Pixel Decoders ----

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


def inspect_xtc(path: Path) -> XtcMetadata:
    """Parse and strictly validate a CrossPoint `.xtc`/`.xtch` container (mirrors XtcParser.cpp)."""
    data = path.read_bytes()
    file_size = len(data)
    if file_size < XTC_HEADER_SIZE:
        raise ValueError(f"File too small for XTC header ({file_size} bytes)")

    (
        magic,
        ver_maj,
        ver_min,
        page_count,
        read_dir,
        has_meta,
        has_thumbs,
        has_chapters,
        _cur_page,
        meta_off,
        pt_off,
        data_off,
        thumb_off,
        chap_off,
    ) = struct.unpack(XTC_HEADER_FMT, data[:XTC_HEADER_SIZE])

    if magic not in (XTC_MAGIC, XTCH_MAGIC):
        raise ValueError(f"Invalid XTC magic: {magic!r}")
    if (ver_maj, ver_min) not in ((1, 0), (0, 1)):
        raise ValueError(f"Unsupported XTC version: {ver_maj}.{ver_min}")
    if page_count == 0:
        raise ValueError("XTC pageCount is 0")

    bit_depth = 2 if magic == XTCH_MAGIC else 1

    title = ""
    author = ""
    publisher = ""
    language = ""
    if has_meta:
        if meta_off + XTC_METADATA_SIZE > file_size:
            raise ValueError("Metadata block exceeds file bounds")
        title = data[meta_off : meta_off + 128].split(b"\x00", 1)[0].decode("utf-8", errors="strict")
        author = data[meta_off + 128 : meta_off + 192].split(b"\x00", 1)[0].decode("utf-8", errors="strict")
        publisher = data[meta_off + 192 : meta_off + 224].split(b"\x00", 1)[0].decode("utf-8", errors="strict")
        language = data[meta_off + 224 : meta_off + 240].split(b"\x00", 1)[0].decode("utf-8", errors="strict")

    pt_size = page_count * XTC_PAGE_ENTRY_SIZE
    if pt_off < 48 or pt_off + pt_size > file_size:
        raise ValueError("Page table exceeds file bounds")

    expected_page_magic = XTG_MAGIC if bit_depth == 1 else XTH_MAGIC
    pages: list[XtcPageEntry] = []
    for i in range(page_count):
        off = pt_off + i * XTC_PAGE_ENTRY_SIZE
        p_off, p_sz, p_w, p_h = struct.unpack("<QIHH", data[off : off + XTC_PAGE_ENTRY_SIZE])
        if p_w == 0 or p_h == 0:
            raise ValueError(f"Page {i} has zero dimension ({p_w}x{p_h})")
        if p_off < XTC_HEADER_SIZE or p_sz < XTC_PAGE_HEADER_SIZE or p_off + p_sz > file_size:
            raise ValueError(f"Page {i} payload [{p_off}:{p_off + p_sz}] exceeds file size {file_size}")
        p_magic, hdr_w, hdr_h, _cm, _comp, dsz, _csum = struct.unpack(
            XTG_HEADER_FMT, data[p_off : p_off + XTC_PAGE_HEADER_SIZE]
        )
        expected_dsz = ((hdr_w + 7) // 8) * hdr_h if bit_depth == 1 else hdr_w * ((hdr_h + 7) // 8) * 2
        if (
            p_magic != expected_page_magic
            or hdr_w == 0
            or hdr_h == 0
            or hdr_w != p_w
            or hdr_h != p_h
            or dsz != expected_dsz
            or p_sz != XTC_PAGE_HEADER_SIZE + expected_dsz
        ):
            raise ValueError(
                f"Page {i} header corrupt: magic={p_magic!r} (expected {expected_page_magic!r}), "
                f"dims={hdr_w}x{hdr_h} vs table {p_w}x{p_h}, dsz={dsz} vs expected {expected_dsz}"
            )
        pages.append(XtcPageEntry(offset=p_off, size=p_sz, width=p_w, height=p_h))

    chapters: list[XtcChapter] = []
    if has_chapters == 1 and pt_off >= XTC_HEADER_SIZE and chap_off != 0:
        if chap_off < XTC_HEADER_SIZE or chap_off >= file_size:
            raise ValueError(f"Chapter table offset {chap_off} out of bounds for file size {file_size}")
        max_off = pt_off if pt_off > chap_off else (data_off if data_off > chap_off else file_size)
        chap_count = max(0, (max_off - chap_off) // XTC_CHAPTER_SIZE)
        for i in range(chap_count):
            off = chap_off + i * XTC_CHAPTER_SIZE
            raw_ch = data[off : off + XTC_CHAPTER_SIZE]
            name = raw_ch[:80].split(b"\x00", 1)[0].decode("utf-8", errors="strict")
            start_1, end_1 = struct.unpack("<HH", raw_ch[0x50:0x54])
            if not name and start_1 == 0 and end_1 == 0:
                break
            start_0 = max(0, start_1 - 1)
            end_0 = min(page_count - 1, max(0, end_1 - 1))
            if start_0 <= end_0 < page_count:
                chapters.append(XtcChapter(name=name, start_page=start_0, end_page=end_0))

    thumb_w = 0
    thumb_h = 0
    has_thumbnails = False
    if has_thumbs:
        min_data_off = max(XTC_HEADER_SIZE, pt_off + pt_size)
        if thumb_off < min_data_off or thumb_off + XTC_PAGE_ENTRY_SIZE > file_size:
            raise ValueError(f"Thumbnail table offset {thumb_off} out of bounds for file size {file_size}")
        t_off, t_sz, t_w, t_h = struct.unpack("<QIHH", data[thumb_off : thumb_off + XTC_PAGE_ENTRY_SIZE])
        if t_w == 0 or t_h == 0:
            raise ValueError(f"Thumbnail has zero dimension ({t_w}x{t_h})")
        if t_off < min_data_off or t_sz < XTC_PAGE_HEADER_SIZE or t_off + t_sz > file_size:
            raise ValueError(f"Thumbnail payload [{t_off}:{t_off + t_sz}] exceeds file size {file_size}")
        t_magic, thdr_w, thdr_h, _tcm, _tcomp, tdsz, _tcsum = struct.unpack(
            XTG_HEADER_FMT, data[t_off : t_off + XTC_PAGE_HEADER_SIZE]
        )
        t_expected = ((thdr_w + 7) // 8) * thdr_h
        if (
            t_magic != XTG_MAGIC
            or thdr_w == 0
            or thdr_h == 0
            or thdr_w != t_w
            or thdr_h != t_h
            or tdsz != t_expected
            or t_sz != XTC_PAGE_HEADER_SIZE + t_expected
        ):
            raise ValueError("Thumbnail XTG header corrupt")
        has_thumbnails = True
        thumb_w = t_w
        thumb_h = t_h

    return XtcMetadata(
        magic=magic,
        version=(ver_maj, ver_min),
        bit_depth=bit_depth,
        page_count=page_count,
        read_direction=read_dir,
        width=pages[0].width,
        height=pages[0].height,
        title=title,
        author=author,
        chapters=tuple(chapters),
        pages=tuple(pages),
        publisher=publisher,
        language=language,
        has_thumbnails=has_thumbnails,
        thumb_width=thumb_w,
        thumb_height=thumb_h,
    )


def read_xtc_thumbnail(path: Path) -> np.ndarray | None:
    """Read and decode the embedded 1-bit cover thumbnail from an XTC/XTCH file, or None if absent."""
    meta = inspect_xtc(path)
    if not meta.has_thumbnails:
        return None
    data = path.read_bytes()
    thumb_off = struct.unpack_from("<Q", data, 0x28)[0]
    t_off, t_sz, _tw, _th = struct.unpack_from("<QIHH", data, thumb_off)
    return decode_xtg_page(data[t_off : t_off + t_sz])


def read_xtc_page(path: Path, page_index: int) -> np.ndarray:
    """Read and decode a single page (0-based index) from an `.xtc` or `.xtch` file."""
    meta = inspect_xtc(path)
    if not (0 <= page_index < meta.page_count):
        raise IndexError(f"Page index {page_index} out of range (0..{meta.page_count - 1})")
    entry = meta.pages[page_index]
    with path.open("rb") as f:
        f.seek(entry.offset)
        blob = f.read(entry.size)
    return decode_page_blob(blob)
