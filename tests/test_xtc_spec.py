"""Strict CrossPoint v2.1.0 XTC/XTCH binary container format, config validation, and round-trip tests."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from komapress.config import EncoderConfig
from komapress.dither import render_canvas_to_page
from komapress.overlay import render_page_number_chip
from komapress.xtc import (
    XTC_HEADER_SIZE,
    XTC_MAGIC,
    XTCH_MAGIC,
    build_xtc_volume,
    inspect_xtc,
    read_xtc_page,
    read_xtc_thumbnail,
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
    with pytest.raises(ValueError):
        EncoderConfig(bit_depth=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EncoderConfig(panel_gap=True)
    with pytest.raises(ValueError):
        EncoderConfig(margin_pad=False)

    # Cache signature isolates every per-page rendering & detection option
    base = EncoderConfig().cache_signature()
    assert EncoderConfig(dither_mode="hybrid_ostro").cache_signature() != base
    assert EncoderConfig(prune_page_numbers=False).cache_signature() != base
    assert EncoderConfig(skip_blank_pages=True).cache_signature() != base
    assert EncoderConfig(diagonal_panels=False).cache_signature() != base
    assert EncoderConfig(split_wide_panels=True).cache_signature() != base
    assert EncoderConfig(detector="custom").cache_signature() != base


@pytest.mark.parametrize("bit_depth", [1, 2])
def test_xtc_embed_thumbnail_roundtrip_and_corruption_guards(tmp_path: Path, bit_depth: int):
    cfg = EncoderConfig(width=240, height=360, bit_depth=bit_depth, embed_thumbnail=True, page_numbers=True)
    c0 = Image.new("L", (240, 360), 40)
    ImageDraw.Draw(c0).rectangle([40, 60, 200, 300], fill=230)
    p0 = render_canvas_to_page(c0, cfg)
    p1 = render_canvas_to_page(Image.new("L", (240, 360), 200), cfg)

    out = tmp_path / f"thumb_{bit_depth}{cfg.file_extension}"
    build_xtc_volume(out, title="Thumb Vol", author="Auth", chapters=[("Ch 1", [p0, p1])], config=cfg)

    meta = inspect_xtc(out)
    assert meta.has_thumbnails is True
    assert 0 < meta.thumb_width <= 200 and 0 < meta.thumb_height <= 200
    thumb = read_xtc_thumbnail(out)
    assert thumb is not None
    assert thumb.shape == (meta.thumb_height, meta.thumb_width)
    assert float(thumb[meta.thumb_height // 3 : 2 * meta.thumb_height // 3, meta.thumb_width // 3 : 2 * meta.thumb_width // 3].mean()) > 180.0
    assert float(thumb[:8, :].mean()) < 40.0

    dec1 = read_xtc_page(out, 1)
    chip1 = render_page_number_chip(1, 2)
    assert np.array_equal(dec1[-chip1.shape[0] :, -chip1.shape[1] :], chip1)

    bad = bytearray(out.read_bytes())
    struct.pack_into("<Q", bad, 0x28, 0)
    bad_p = tmp_path / "bad_thumb.xtc"
    bad_p.write_bytes(bad)
    with pytest.raises(ValueError, match="Thumbnail table offset"):
        inspect_xtc(bad_p)


def test_xtc_landscape_thumbnail_upright_and_strict_bounds(tmp_path: Path):
    """Landscape-halves cover thumbnail stays upright; zero-dim & overlapping thumbnail entries are rejected."""
    cfg_l = EncoderConfig(
        width=240, height=360, layout_mode="landscape_halves", landscape_rotation="cw", embed_thumbnail=True
    )
    land_c = Image.new("L", (360, 240), 255)
    ImageDraw.Draw(land_c).rectangle([0, 0, 359, 60], fill=0)
    p0_l = render_canvas_to_page(land_c, cfg_l)
    xtc_l = tmp_path / "land_thumb.xtc"
    build_xtc_volume(xtc_l, "Land", "Auth", [("Ch 1", [p0_l])], config=cfg_l)

    th = read_xtc_thumbnail(xtc_l)
    assert th is not None
    assert th.shape[1] > th.shape[0]
    assert float(th[: th.shape[0] // 5, :].mean()) < 30.0
    assert float(th[-th.shape[0] // 4 :, :].mean()) > 220.0

    raw = bytearray(xtc_l.read_bytes())
    thumb_off = struct.unpack_from("<Q", raw, 0x28)[0]
    struct.pack_into("<QIHH", raw, thumb_off, thumb_off + 16, 22, 0, 10)
    bad_zero = tmp_path / "zero_thumb.xtc"
    bad_zero.write_bytes(raw)
    with pytest.raises(ValueError, match="zero dimension"):
        inspect_xtc(bad_zero)

    raw2 = bytearray(xtc_l.read_bytes())
    struct.pack_into("<QIHH", raw2, thumb_off, 56, 22, 8, 8)
    bad_ov = tmp_path / "overlap_thumb.xtc"
    bad_ov.write_bytes(raw2)
    with pytest.raises(ValueError, match="exceeds file size"):
        inspect_xtc(bad_ov)
