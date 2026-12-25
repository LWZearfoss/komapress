"""CrossPoint v2.1.0 XTC/XTCH binary container writer, reader, validator, and chapter encoder."""

from __future__ import annotations

import hashlib
import logging
import os
import struct
import threading
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
from PIL import Image

from komapress._capi import xtc_build_mem, xtc_build_thumbnail_u8, xtc_validate_mem
from komapress._pipeline import (
    EncodedPage,
    decode_and_split_spreads,
    effective_insets,
    layout_base_page,
    preprocess_base_page,
)
from komapress._pipeline import resolve_detector as _resolve_detector
from komapress.config import EncoderConfig, LandscapeRotation
from komapress.detectors import PanelDetector
from komapress.dither import render_canvas_to_page
from komapress.image_ops import is_blank_page
from komapress.overlay import (
    XTC_PAGE_HEADER_SIZE,
    XTG_HEADER_FMT,
    XTG_MAGIC,
    XTH_MAGIC,
)
from komapress.overlay import decode_page_blob as decode_page_blob
from komapress.overlay import decode_xtg_page as decode_xtg_page
from komapress.overlay import decode_xth_page as decode_xth_page
from komapress.sources import iter_source_images

log = logging.getLogger("komapress")

XTC_MAGIC = b"XTC\x00"
XTCH_MAGIC = b"XTCH"

XTC_HEADER_FMT = "<4sBBHBBBBIQQQQQ"
XTC_HEADER_SIZE = 56
XTC_METADATA_SIZE = 256
XTC_CHAPTER_SIZE = 96
XTC_PAGE_ENTRY_SIZE = 16

_CACHE_V2_MAGIC = b"KPC2"
_ROT_TO_BYTE: dict[LandscapeRotation | None, int] = {None: 0, "cw": 1, "ccw": 2}
_BYTE_TO_ROT: dict[int, LandscapeRotation | None] = {0: None, 1: "cw", 2: "ccw"}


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


def _encode_image_to_arrays_with_rot(
    img_bytes: bytes,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
    is_cover: bool = False,
) -> list[tuple[np.ndarray, LandscapeRotation | None]]:
    """Run single-source decode -> spread split -> preprocess -> layout pipeline, preserving per-page rotation."""
    cfg = config or EncoderConfig()
    eff_det = _resolve_detector(cfg, detector)
    _gray_arr, base_pages, is_wide_input, _was_split, _split_x = decode_and_split_spreads(img_bytes, cfg)
    is_wide_unsplit = is_wide_input and len(base_pages) == 1
    out: list[tuple[np.ndarray, LandscapeRotation | None]] = []
    for half_idx, bp_raw in enumerate(base_pages):
        if cfg.skip_blank_pages and is_blank_page(bp_raw):
            continue
        prep = preprocess_base_page(bp_raw, cfg)
        if prep.blank_post:
            continue
        res = layout_base_page(
            prep.bp_norm,
            cfg,
            eff_det,
            is_cover=(is_cover and half_idx == 0),
            is_wide_unsplit=is_wide_unsplit,
        )
        for canvas in res.canvases:
            out.append((canvas, res.landscape_rotation))
    return out


def _encode_image_to_arrays(
    img_bytes: bytes,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
    is_cover: bool = False,
) -> list[np.ndarray]:
    """Run full decode -> spread split -> folio prune -> trim -> normalize -> panel/layout pipeline."""
    return [a for a, _ in _encode_image_to_arrays_with_rot(img_bytes, config, detector=detector, is_cover=is_cover)]


def encode_image_to_canvases(
    img_bytes: bytes, config: EncoderConfig | None = None, *, detector: PanelDetector | None = None, is_cover: bool = False
) -> list[Image.Image]:
    """Run full decode -> spread split -> folio prune -> trim -> normalize -> panel/layout pipeline."""
    return [Image.fromarray(a, mode="L") for a in _encode_image_to_arrays(img_bytes, config, detector=detector, is_cover=is_cover)]


def encode_image_bytes(
    img_bytes: bytes, config: EncoderConfig | None = None, *, detector: PanelDetector | None = None, is_cover: bool = False
) -> list[bytes]:
    """Convert raw comic/manga image bytes into 1+ CrossPoint XTG (1-bit) or XTH (2-bit) page blobs."""
    cfg = config or EncoderConfig()
    return [
        EncodedPage(render_canvas_to_page(a, cfg), landscape_rotation=rot)
        for a, rot in _encode_image_to_arrays_with_rot(img_bytes, cfg, detector=detector, is_cover=is_cover)
    ]


_T = TypeVar("_T")


def _encode_source_stream(
    source_path: Path,
    cfg: EncoderConfig,
    workers: int,
    fn: Callable[[bytes, bool], list[_T]],
    *,
    is_first_chapter: bool = True,
) -> list[_T]:
    """Stream-encode images from `source_path` with bounded sliding-window multi-threading."""
    n_workers = max(1, int(workers))
    items = iter_source_images(source_path, pdf_target_height=cfg.pdf_target_height)
    out: list[_T] = []
    if n_workers <= 1:
        for idx, (label, raw_bytes) in enumerate(items):
            try:
                out.extend(fn(raw_bytes, is_first_chapter and idx == 0))
            except Exception as exc:
                log.warning("Skipping unreadable image %s in %s: %s", label, source_path.name, exc)
        return out
    pending: deque[tuple[str, Future[list[_T]]]] = deque()

    def _drain_one() -> None:
        p_lbl, fut = pending.popleft()
        try:
            out.extend(fut.result())
        except Exception as exc:
            log.warning("Skipping unreadable image %s in %s: %s", p_lbl, source_path.name, exc)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for idx, (label, raw_bytes) in enumerate(items):
            pending.append((label, pool.submit(fn, raw_bytes, is_first_chapter and idx == 0)))
            if len(pending) >= n_workers * 2:
                _drain_one()
        while pending:
            _drain_one()
    return out


def encode_chapter_canvases(
    source_path: Path,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
    workers: int = 1,
    is_first_chapter: bool = True,
) -> list[Image.Image]:
    """Encode a directory, image, CBZ/ZIP, EPUB, PDF, or CBR archive into rendered grayscale canvases."""
    cfg = config or EncoderConfig()
    eff_det = _resolve_detector(cfg, detector)
    return _encode_source_stream(
        source_path,
        cfg,
        workers,
        lambda b, cov: encode_image_to_canvases(b, cfg, detector=eff_det, is_cover=cov),
        is_first_chapter=is_first_chapter,
    )


def encode_chapter_source(
    source_path: Path,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
    workers: int = 1,
    is_first_chapter: bool = True,
) -> list[bytes]:
    """Encode a directory, single image, CBZ/ZIP, EPUB comic, PDF, or CBR/RAR archive into XTG/XTH pages."""
    cfg = config or EncoderConfig()
    eff_det = _resolve_detector(cfg, detector)
    return _encode_source_stream(
        source_path,
        cfg,
        workers,
        lambda b, cov: encode_image_bytes(b, cfg, detector=eff_det, is_cover=cov),
        is_first_chapter=is_first_chapter,
    )


def get_or_encode_chapter_cached(
    source_path: Path,
    cache_dir: Path,
    config: EncoderConfig | None = None,
    *,
    detector: PanelDetector | None = None,
    workers: int = 1,
    is_first_chapter: bool = True,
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

    cov_tag = f":cov={int(is_first_chapter)}" if cfg.keep_cover_upright else ""
    key = hashlib.sha1(f"{stat_sig}:{cfg.cache_signature()}{cov_tag}".encode()).hexdigest()
    cache_file = cache_dir / f"{key}{ext}"

    if cache_file.exists():
        raw = cache_file.read_bytes()
        if len(raw) >= 8 and raw[:4] == _CACHE_V2_MAGIC:
            count = struct.unpack("<I", raw[4:8])[0]
            if len(raw) == 8 + count + count * page_sz:
                rots = raw[8 : 8 + count]
                base = 8 + count
                return [
                    EncodedPage(
                        raw[base + i * page_sz : base + (i + 1) * page_sz],
                        landscape_rotation=_BYTE_TO_ROT.get(rots[i], None),
                    )
                    for i in range(count)
                ]
        elif len(raw) >= 4:
            count = struct.unpack("<I", raw[:4])[0]
            if len(raw) == 4 + count * page_sz:
                return [raw[4 + i * page_sz : 4 + (i + 1) * page_sz] for i in range(count)]

    pages = encode_chapter_source(
        source_path, cfg, detector=detector, workers=workers, is_first_chapter=is_first_chapter
    )
    tmp = cache_file.with_name(f"{cache_file.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("wb") as f:
        if cfg.spread_mode == "auto_rotate" or cfg.keep_cover_upright:
            f.write(_CACHE_V2_MAGIC)
            f.write(struct.pack("<I", len(pages)))
            f.write(bytes(_ROT_TO_BYTE.get(getattr(p, "landscape_rotation", None), 0) for p in pages))
        else:
            f.write(struct.pack("<I", len(pages)))
        for p in pages:
            f.write(p)
    os.replace(tmp, cache_file)
    return pages


def _build_cover_thumbnail_xtg(
    page0_blob: bytes,
    max_side: int = 200,
    landscape_rotation: str | None = None,
) -> tuple[bytes, int, int]:
    """Build an upright downscaled 1-bit XTG cover thumbnail from page 0 via single-source C11."""
    rot_mode = 1 if landscape_rotation == "cw" else (2 if landscape_rotation == "ccw" else 0)
    return xtc_build_thumbnail_u8(page0_blob, max_side=max_side, rot_mode=rot_mode)


def validate_xtc_bytes(data: bytes) -> dict[str, object]:
    """Strictly validate an in-memory CrossPoint v2.1.0 XTC/XTCH volume via C11."""
    return xtc_validate_mem(data)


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
    page_rotations: Sequence[LandscapeRotation | None] | None = None,
) -> tuple[int, int]:
    """Assemble encoded XTG/XTH page blobs into a CrossPoint v2.1.0 compliant `.xtc`/`.xtch` volume via C11."""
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

    default_rot: LandscapeRotation | None = (
        cfg.landscape_rotation if (cfg.layout_mode == "landscape_halves" and eff_w < eff_h) else None
    )

    def _page_rot_int(idx: int, blob: bytes) -> int:
        if page_rotations is not None and idx < len(page_rotations):
            r = page_rotations[idx]
        elif isinstance(blob, EncodedPage):
            r = blob.landscape_rotation
        else:
            r = None if (idx == 0 and cfg.keep_cover_upright) else default_rot
        return _ROT_TO_BYTE.get(r, 0)

    raw_xtc = xtc_build_mem(
        bit_depth=eff_bd,
        width=eff_w,
        height=eff_h,
        rtl=eff_rtl,
        title=title,
        author=author,
        publisher=publisher,
        language=language,
        created_ts=0,
        chapters=chap_records,
        page_blobs=all_pages,
        page_rots=[_page_rot_int(idx, blob) for idx, blob in enumerate(all_pages)],
        show_progress_bar=eff_bar,
        bar_height=eff_bar_h,
        skip_cover=eff_skip_cover,
        show_page_numbers=eff_page_nums,
        insets=effective_insets(cfg),
        corner_pad=cfg.footer_corner_pad,
        embed_thumbnail=eff_thumb,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f"{output_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with tmp.open("wb") as f:
        f.write(raw_xtc)
    os.replace(tmp, output_path)
    return len(all_pages), len(chap_records)


# ---- Strict CrossPoint XTC/XTCH Spec Reader ----

def _read_exact(fh, offset: int, size: int) -> bytes:
    fh.seek(offset)
    buf = fh.read(size)
    if len(buf) != size:
        raise ValueError(f"Unexpected EOF reading {size} bytes at offset {offset}")
    return buf


def inspect_xtc(path: Path) -> XtcMetadata:
    """Parse and strictly validate a CrossPoint `.xtc`/`.xtch` container in O(1) streaming RAM."""
    file_size = path.stat().st_size
    if file_size < XTC_HEADER_SIZE:
        raise ValueError(f"File too small for XTC header ({file_size} bytes)")

    with path.open("rb") as fh:
        hdr = _read_exact(fh, 0, XTC_HEADER_SIZE)
        (
            magic, ver_maj, ver_min, page_count, read_dir,
            has_meta, has_thumbs, has_chapters, _cur_page,
            meta_off, pt_off, data_off, thumb_off, chap_off,
        ) = struct.unpack(XTC_HEADER_FMT, hdr)

        if magic not in (XTC_MAGIC, XTCH_MAGIC):
            raise ValueError(f"Invalid XTC magic: {magic!r}")
        if (ver_maj, ver_min) not in ((1, 0), (0, 1)):
            raise ValueError(f"Unsupported XTC version: {ver_maj}.{ver_min}")
        if page_count == 0:
            raise ValueError("XTC pageCount is 0")

        bit_depth = 2 if magic == XTCH_MAGIC else 1
        title = author = publisher = language = ""
        meta_chap_count = 0
        if has_meta:
            if meta_off < XTC_HEADER_SIZE or meta_off + XTC_METADATA_SIZE > file_size:
                raise ValueError("Metadata block exceeds file bounds")
            mb = _read_exact(fh, meta_off, XTC_METADATA_SIZE)
            title = mb[:128].split(b"\x00", 1)[0].decode("utf-8", errors="strict")
            author = mb[128:192].split(b"\x00", 1)[0].decode("utf-8", errors="strict")
            publisher = mb[192:224].split(b"\x00", 1)[0].decode("utf-8", errors="strict")
            language = mb[224:240].split(b"\x00", 1)[0].decode("utf-8", errors="strict")
            meta_chap_count = struct.unpack("<H", mb[246:248])[0]

        pt_size = page_count * XTC_PAGE_ENTRY_SIZE
        if pt_off < XTC_HEADER_SIZE or pt_off + pt_size > file_size:
            raise ValueError("Page table exceeds file bounds")

        pt_raw = _read_exact(fh, pt_off, pt_size)
        expected_page_magic = XTG_MAGIC if bit_depth == 1 else XTH_MAGIC
        pages: list[XtcPageEntry] = []
        for i in range(page_count):
            p_off, p_sz, p_w, p_h = struct.unpack_from("<QIHH", pt_raw, i * XTC_PAGE_ENTRY_SIZE)
            if p_w == 0 or p_h == 0:
                raise ValueError(f"Page {i} has zero dimension ({p_w}x{p_h})")
            if p_w > 32768 or p_h > 32768:
                raise ValueError(f"Page {i} has excessive dimension ({p_w}x{p_h})")
            if p_off < XTC_HEADER_SIZE or p_sz < XTC_PAGE_HEADER_SIZE or p_off + p_sz > file_size:
                raise ValueError(f"Page {i} payload [{p_off}:{p_off + p_sz}] exceeds file size {file_size}")
            p_magic, hdr_w, hdr_h, cm, comp, dsz, _csum = struct.unpack(
                XTG_HEADER_FMT, _read_exact(fh, p_off, XTC_PAGE_HEADER_SIZE)
            )
            expected_dsz = ((hdr_w + 7) // 8) * hdr_h if bit_depth == 1 else hdr_w * ((hdr_h + 7) // 8) * 2
            if (
                p_magic != expected_page_magic or hdr_w == 0 or hdr_h == 0 or hdr_w > 32768 or hdr_h > 32768
                or hdr_w != p_w or hdr_h != p_h or cm != 0 or comp != 0 or dsz != expected_dsz
                or p_sz != XTC_PAGE_HEADER_SIZE + expected_dsz
            ):
                raise ValueError(f"Page {i} header corrupt: magic={p_magic!r}, dims={hdr_w}x{hdr_h}, cm={cm}, comp={comp}, dsz={dsz}")
            pages.append(XtcPageEntry(offset=p_off, size=p_sz, width=p_w, height=p_h))

        chapters: list[XtcChapter] = []
        if has_chapters == 1 and pt_off >= XTC_HEADER_SIZE and chap_off != 0:
            if chap_off < XTC_HEADER_SIZE or chap_off >= file_size:
                raise ValueError(f"Chapter table offset {chap_off} out of bounds for file size {file_size}")
            max_off = pt_off if pt_off > chap_off else (data_off if data_off > chap_off else file_size)
            chap_count = min(65535, max(0, (max_off - chap_off) // XTC_CHAPTER_SIZE))
            if meta_chap_count > 0:
                chap_count = min(chap_count, meta_chap_count)
            if chap_count > 0:
                fh.seek(chap_off)
                for _ in range(chap_count):
                    raw_ch = fh.read(XTC_CHAPTER_SIZE)
                    if len(raw_ch) != XTC_CHAPTER_SIZE:
                        break
                    name = raw_ch[:80].split(b"\x00", 1)[0].decode("utf-8", errors="strict")
                    start_1, end_1 = struct.unpack("<HH", raw_ch[0x50:0x54])
                    if not name and start_1 == 0 and end_1 == 0:
                        break
                    if start_1 == 0 or end_1 == 0 or start_1 > end_1 or end_1 > page_count:
                        continue
                    chapters.append(XtcChapter(name=name, start_page=start_1 - 1, end_page=end_1 - 1))

        thumb_w = thumb_h = 0
        has_thumbnails = False
        if has_thumbs:
            min_data_off = max(XTC_HEADER_SIZE, pt_off + pt_size)
            if thumb_off < min_data_off or thumb_off + XTC_PAGE_ENTRY_SIZE > file_size:
                raise ValueError(f"Thumbnail table offset {thumb_off} out of bounds for file size {file_size}")
            t_off, t_sz, t_w, t_h = struct.unpack("<QIHH", _read_exact(fh, thumb_off, XTC_PAGE_ENTRY_SIZE))
            if t_w == 0 or t_h == 0:
                raise ValueError(f"Thumbnail has zero dimension ({t_w}x{t_h})")
            if t_w > 32768 or t_h > 32768:
                raise ValueError(f"Thumbnail has excessive dimension ({t_w}x{t_h})")
            if t_off < min_data_off or t_sz < XTC_PAGE_HEADER_SIZE or t_off + t_sz > file_size:
                raise ValueError(f"Thumbnail payload [{t_off}:{t_off + t_sz}] exceeds file size {file_size}")
            t_magic, thdr_w, thdr_h, tcm, tcomp, tdsz, _tcsum = struct.unpack(
                XTG_HEADER_FMT, _read_exact(fh, t_off, XTC_PAGE_HEADER_SIZE)
            )
            t_expected = ((thdr_w + 7) // 8) * thdr_h
            if (
                t_magic != XTG_MAGIC or thdr_w == 0 or thdr_h == 0 or thdr_w > 32768 or thdr_h > 32768
                or thdr_w != t_w or thdr_h != t_h or tcm != 0 or tcomp != 0 or tdsz != t_expected
                or t_sz != XTC_PAGE_HEADER_SIZE + t_expected
            ):
                raise ValueError("Thumbnail XTG header corrupt")
            has_thumbnails, thumb_w, thumb_h = True, t_w, t_h

    return XtcMetadata(
        magic=magic, version=(ver_maj, ver_min), bit_depth=bit_depth, page_count=page_count,
        read_direction=read_dir, width=pages[0].width, height=pages[0].height,
        title=title, author=author, chapters=tuple(chapters), pages=tuple(pages),
        publisher=publisher, language=language, has_thumbnails=has_thumbnails,
        thumb_width=thumb_w, thumb_height=thumb_h,
    )


def read_xtc_thumbnail(path: Path) -> np.ndarray | None:
    """Read and decode the embedded 1-bit cover thumbnail in O(1) RAM, or None if absent."""
    meta = inspect_xtc(path)
    if not meta.has_thumbnails:
        return None
    with path.open("rb") as fh:
        thumb_off = struct.unpack("<Q", _read_exact(fh, 0x28, 8))[0]
        t_off, t_sz, _tw, _th = struct.unpack("<QIHH", _read_exact(fh, thumb_off, XTC_PAGE_ENTRY_SIZE))
        blob = _read_exact(fh, t_off, t_sz)
    return decode_xtg_page(blob)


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
