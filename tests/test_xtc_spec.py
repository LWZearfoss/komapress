"""Strict CrossPoint v2.1.0 XTC/XTCH binary container format, config validation, and round-trip tests."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from komapress.config import EncoderConfig
from komapress.dither import render_canvas_to_page
from komapress.xtc import (
    XTC_HEADER_SIZE,
    XTC_MAGIC,
    XTCH_MAGIC,
    build_xtc_volume,
    inspect_xtc,
    read_xtc_page,
)


@pytest.mark.parametrize("bit_depth,rtl,w,h", [
    (1, True, 552, 768),
    (1, False, 480, 800),
    (1, True, 553, 301),
    (2, True, 528, 792),
    (2, False, 129, 131),
])
def test_xtc_and_xtch_full_spec_roundtrip(tmp_path: Path, bit_depth: int, rtl: bool, w: int, h: int):
    cfg = EncoderConfig(width=w, height=h, bit_depth=bit_depth, rtl=rtl, gamma=1.0)
    p0 = render_canvas_to_page(Image.new("L", (w, h), 0), cfg)
    p1 = render_canvas_to_page(Image.new("L", (w, h), 255), cfg)
    p2 = render_canvas_to_page(Image.new("L", (w, h), 170 if bit_depth == 2 else 0), cfg)

    out = tmp_path / f"book{cfg.file_extension}"
    title = "日本語タイトル 🚀 " + "A" * 140
    author = "著者名 ✍️ " + "B" * 80

    n_pages, n_chaps = build_xtc_volume(
        out,
        title=title,
        author=author,
        chapters=[("Chapter 1 — 開始", [p0, p1]), ("Empty Chapter", []), ("Chapter 2", [p2])],
        config=cfg,
    )
    assert n_pages == 3 and n_chaps == 2

    meta = inspect_xtc(out)
    assert meta.magic == (XTC_MAGIC if bit_depth == 1 else XTCH_MAGIC)
    assert meta.version == (1, 0)
    assert meta.bit_depth == bit_depth
    assert meta.page_count == 3
    assert meta.read_direction == (1 if rtl else 0)
    assert meta.width == w and meta.height == h
    assert meta.title.startswith("日本語タイトル 🚀 ") and len(meta.title.encode("utf-8")) <= 127
    assert meta.author.startswith("著者名 ✍️ ") and len(meta.author.encode("utf-8")) <= 63
    assert len(meta.chapters) == 2
    assert meta.chapters[0].name == "Chapter 1 — 開始"
    assert (meta.chapters[0].start_page, meta.chapters[0].end_page) == (0, 1)
    assert meta.chapters[1].name == "Chapter 2"
    assert (meta.chapters[1].start_page, meta.chapters[1].end_page) == (2, 2)

    raw = out.read_bytes()
    assert raw[0x08] == (1 if rtl else 0)
    assert raw[0x09] == 1
    assert raw[0x0B] == 1
    chap_off = struct.unpack_from("<Q", raw, 0x30)[0]
    assert chap_off == XTC_HEADER_SIZE + 256
    s1, e1 = struct.unpack_from("<HH", raw, chap_off + 0x50)
    assert (s1, e1) == (1, 2)

    d0 = read_xtc_page(out, 0)
    d1 = read_xtc_page(out, 1)
    d2 = read_xtc_page(out, 2)
    assert d0.shape == (h, w) and np.all(d0 == 0)
    assert d1.shape == (h, w) and np.all(d1 == 255)
    assert d2.shape == (h, w) and np.all(d2 == (170 if bit_depth == 2 else 0))


def test_xtc_and_config_strict_validation_guards(tmp_path: Path):
    cfg = EncoderConfig(width=64, height=32, bit_depth=1)
    p0 = render_canvas_to_page(Image.new("L", (64, 32), 255), cfg)

    # Empty volume & >65535 pages guards
    with pytest.raises(ValueError, match="empty"):
        build_xtc_volume(tmp_path / "empty.xtc", "T", "A", [("Ch 1", [])], config=cfg)
    with pytest.raises(ValueError, match="65535"):
        build_xtc_volume(tmp_path / "huge.xtc", "T", "A", [("Ch 1", [p0] * 65536)], config=cfg)

    # Swapped-dimension blob with IDENTICAL byte length (32x64 vs 64x32) MUST be rejected!
    cfg_swapped = EncoderConfig(width=32, height=64, bit_depth=1)
    p_swapped = render_canvas_to_page(Image.new("L", (32, 64), 255), cfg_swapped)
    assert len(p_swapped) == len(p0)
    with pytest.raises(ValueError, match="header mismatch"):
        build_xtc_volume(tmp_path / "swapped.xtc", "T", "A", [("Ch 1", [p_swapped])], config=cfg)

    # Corrupt inner page magic & out-of-bounds chapter offset caught by inspect_xtc
    valid_path = tmp_path / "valid.xtc"
    build_xtc_volume(valid_path, "T", "A", [("Ch 1", [p0])], config=cfg)
    meta = inspect_xtc(valid_path)

    bad_page = bytearray(valid_path.read_bytes())
    bad_page[meta.pages[0].offset : meta.pages[0].offset + 4] = b"JUNK"
    p_bad_magic = tmp_path / "bad_page_magic.xtc"
    p_bad_magic.write_bytes(bad_page)
    with pytest.raises(ValueError, match="header corrupt"):
        inspect_xtc(p_bad_magic)

    bad_chap = bytearray(valid_path.read_bytes())
    struct.pack_into("<Q", bad_chap, 0x30, 99999999)
    p_bad_chap = tmp_path / "bad_chap.xtc"
    p_bad_chap.write_bytes(bad_chap)
    with pytest.raises(ValueError, match="Chapter table offset"):
        inspect_xtc(p_bad_chap)

    # Strict EncoderConfig guards (NaN, Inf, negative margin_pad, invalid zooms, strength > 1.0)
    with pytest.raises(ValueError):
        EncoderConfig(gamma=float("nan"))
    with pytest.raises(ValueError):
        EncoderConfig(dither_strength=1.25)
    with pytest.raises(ValueError):
        EncoderConfig(margin_pad=-1)
    with pytest.raises(ValueError):
        EncoderConfig(target_zoom=0.5)
    with pytest.raises(ValueError):
        EncoderConfig(target_zoom=2.0, max_zoom=1.5)
    with pytest.raises(ValueError):
        EncoderConfig(min_solo_ratio=1.5)
