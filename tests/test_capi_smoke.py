"""Python C-API ctypes ABI smoke, config/archive security, streaming XTC & CLI/benchmark boundary tests."""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from komapress import _capi
from komapress.cli import main as cli_main
from komapress.config import EncoderConfig
from komapress.devices import get_device_preset, list_device_presets
from komapress.dither import render_canvas_to_page
from komapress.image_ops import decode_gray_image
from komapress.metadata import extract_comic_metadata
from komapress.overlay import render_page_number_chip
from komapress.sources import MAX_ARCHIVE_IMAGE_BYTES, _iter_epub_images, _iter_zip_images
from komapress.xtc import (
    build_xtc_volume,
    decode_page_blob,
    encode_image_bytes,
    inspect_xtc,
    read_xtc_page,
    read_xtc_thumbnail,
)
from tests.conftest import make_grid_page


def test_capi_non_contiguous_strided_views_and_preset_smoke() -> None:
    """ctypes wrappers cleanly handle non-contiguous NumPy views & all device presets."""
    full = np.full((120, 120), 200, dtype=np.uint8)
    full[20:100, 20:100] = 50
    sub = full[10:110, 10:110]  # non-contiguous view
    assert not sub.flags["C_CONTIGUOUS"]
    box = _capi.trim_margins_box_u8(sub, 1.5, 2)
    assert box == (8, 8, 92, 92)
    hist = _capi.hist_u8_rect(sub, 0, 0, 100, 100)
    assert int(hist.sum()) == 10000

    presets = list_device_presets()
    assert len(presets) == 6
    for p in presets:
        cfg = p.to_config()
        assert cfg.width == p.width and cfg.height == p.height
    assert get_device_preset("eego-a4").bezel_insets == (26, 12, 18, 12)


def test_config_validation_and_cache_signature_isolation() -> None:
    """EncoderConfig rejects NaN/Inf/booleans/invalid ranges and cache_signature isolates every setting."""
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

    base = EncoderConfig().cache_signature()
    for ov in (
        {"dither_mode": "hybrid_ostro"},
        {"prune_page_numbers": False},
        {"skip_blank_pages": True},
        {"diagonal_panels": False},
        {"split_wide_panels": True},
        {"detector": "custom"},
        {"embed_thumbnail": True},
    ):
        assert EncoderConfig(**ov).cache_signature() != base  # type: ignore[arg-type]
    c_bar = EncoderConfig(progress_bar=True, progress_bar_skip_cover=True)
    assert c_bar.with_overrides(progress_bar_skip_cover=False).cache_signature() != c_bar.cache_signature()


def test_streaming_inspect_xtc_thumbnails_and_hostile_corruption_guards(tmp_path: Path) -> None:
    """Streaming disk inspect_xtc, thumbnail roundtrips, swapped-dim rejection, and H-PAR-07 hostile headers."""
    cfg = EncoderConfig(width=240, height=360, bit_depth=1, embed_thumbnail=True, page_numbers=True)
    c0 = Image.new("L", (240, 360), 40)
    ImageDraw.Draw(c0).rectangle([40, 60, 200, 300], fill=230)
    p0 = render_canvas_to_page(c0, cfg)
    p1 = render_canvas_to_page(Image.new("L", (240, 360), 200), cfg)

    with pytest.raises(ValueError, match="empty"):
        build_xtc_volume(tmp_path / "empty.xtc", "T", "A", [("Ch 1", [])], config=cfg)
    with pytest.raises(ValueError, match="65535"):
        build_xtc_volume(tmp_path / "huge.xtc", "T", "A", [("Ch 1", [p0] * 65536)], config=cfg)

    p_swapped = render_canvas_to_page(Image.new("L", (360, 240), 255), EncoderConfig(width=360, height=240, bit_depth=1))
    with pytest.raises(ValueError, match="header mismatch"):
        build_xtc_volume(tmp_path / "swapped.xtc", "T", "A", [("Ch 1", [p_swapped])], config=cfg)

    out = tmp_path / "thumb.xtc"
    build_xtc_volume(out, title="Thumb Vol", author="Auth", chapters=[("Ch 1", [p0, p1])], config=cfg)
    meta = inspect_xtc(out)
    assert meta.has_thumbnails and 0 < meta.thumb_width <= 200 and 0 < meta.thumb_height <= 200
    thumb = read_xtc_thumbnail(out)
    assert thumb is not None and thumb.shape == (meta.thumb_height, meta.thumb_width)
    dec1 = read_xtc_page(out, 1)
    chip1 = render_page_number_chip(1, 2)
    assert np.array_equal(dec1[-chip1.shape[0] :, -chip1.shape[1] :], chip1)

    # Corrupt magic, chapter offset, thumbnail offset, zero-dim thumbnail, overlapping thumbnail
    bad_magic = bytearray(out.read_bytes())
    bad_magic[meta.pages[0].offset : meta.pages[0].offset + 4] = b"JUNK"
    p_bm = tmp_path / "bm.xtc"
    p_bm.write_bytes(bad_magic)
    with pytest.raises(ValueError, match="header corrupt"):
        inspect_xtc(p_bm)

    bad_ch = bytearray(out.read_bytes())
    struct.pack_into("<Q", bad_ch, 0x30, 99999999)
    p_bc = tmp_path / "bc.xtc"
    p_bc.write_bytes(bad_ch)
    with pytest.raises(ValueError, match="Chapter table offset"):
        inspect_xtc(p_bc)

    bad_th = bytearray(out.read_bytes())
    struct.pack_into("<Q", bad_th, 0x28, 0)
    p_bt = tmp_path / "bt.xtc"
    p_bt.write_bytes(bad_th)
    with pytest.raises(ValueError, match="Thumbnail table offset"):
        inspect_xtc(p_bt)

    # H-PAR-07: hostile dimensions (>32768), nonzero colorMode/compression, header-overlapping pt_off, ghost chapter
    def _mk_xtc(name: str, pw: int = 16, ph: int = 16, cm: int = 0, comp: int = 0, pt_off_ov: int | None = None, ghost: bool = False) -> Path:
        dsz = ((pw + 7) // 8) * ph
        blob = struct.pack("<4sHHBBIQ", b"XTG\x00", pw, ph, cm, comp, dsz, 0) + (b"\xff" * dsz)
        meta_off = 56
        chap_off = meta_off + 256 if ghost else 0
        pt_off = pt_off_ov if pt_off_ov is not None else (chap_off + 96 if ghost else meta_off + 256)
        data_off = (meta_off + 256) if pt_off_ov is not None else (pt_off + 16)
        hdr = struct.pack(
            "<4sBBHBBBBIQQQQQ", b"XTC\x00", 1, 0, 1, 1, 1, 0, 1 if ghost else 0, 0,
            meta_off, pt_off, data_off, 0, chap_off,
        )
        m = bytearray(256)
        m[:1] = b"T"
        struct.pack_into("<IHH", m, 240, 0, 0, 1 if ghost else 0)
        if pt_off_ov is not None:
            struct.pack_into("<IHH", m, 0, len(blob), pw, ph)
            raw = hdr + bytes(m) + blob
        else:
            chap = (b"Ghost0" + b"\x00" * 74 + struct.pack("<HH", 0, 0) + b"\x00" * 12) if ghost else b""
            pt = struct.pack("<QIHH", data_off, len(blob), pw, ph)
            raw = hdr + bytes(m) + chap + pt + blob
        p = tmp_path / name
        p.write_bytes(raw)
        return p

    with pytest.raises(ValueError, match="excessive dimension"):
        inspect_xtc(_mk_xtc("big.xtc", pw=40000, ph=1))
    with pytest.raises(ValueError):
        inspect_xtc(_mk_xtc("badcm.xtc", cm=99, comp=7))
    with pytest.raises(ValueError):
        inspect_xtc(_mk_xtc("ptov.xtc", pt_off_ov=48))
    assert inspect_xtc(_mk_xtc("ghost.xtc", ghost=True)).chapters == ()


def test_archive_security_zip_bomb_encoded_epub_and_duplicate_names(tmp_path: Path) -> None:
    """D-16 zip bomb rejection, H-PAR-08 percent-encoded EPUB OPF, H-PAR-09 duplicate ZIP names."""
    buf_w = io.BytesIO()
    Image.new("L", (32, 32), 255).save(buf_w, format="PNG")
    buf_b = io.BytesIO()
    Image.new("L", (32, 32), 0).save(buf_b, format="PNG")

    bomb = tmp_path / "bomb.cbz"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("001_bomb.png", b"\x00" * (MAX_ARCHIVE_IMAGE_BYTES + 1024 * 1024))
        zf.writestr("002_good.png", buf_w.getvalue())
    assert [n for n, _ in _iter_zip_images(bomb)] == ["002_good.png"]

    epub_p = tmp_path / "enc.epub"
    with zipfile.ZipFile(epub_p, "w") as zf:
        zf.writestr(
            "META-INF/container.xml",
            '<container xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="OEBPS/My%20Book.opf"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/My Book.opf",
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Encoded Title</dc:title></metadata>'
            '<manifest><item id="p1" href="p1.xhtml" media-type="application/xhtml+xml"/></manifest>'
            '<spine><itemref idref="p1"/></spine></package>',
        )
        zf.writestr("OEBPS/p1.xhtml", '<html><body><img src="img.png"/></body></html>')
        zf.writestr("OEBPS/img.png", buf_w.getvalue())
    assert extract_comic_metadata(epub_p).title == "Encoded Title"
    assert [n for n, _ in _iter_epub_images(epub_p)] == ["OEBPS/img.png"]

    dup_cbz = tmp_path / "dup.cbz"
    with zipfile.ZipFile(dup_cbz, "w") as zf:
        zf.writestr("01.png", buf_w.getvalue())
        zf.writestr("01.png", buf_b.getvalue())
    dup_means = [float(np.asarray(decode_gray_image(raw)).mean()) for _, raw in _iter_zip_images(dup_cbz)]
    assert dup_means == [255.0, 0.0]


def test_cli_cbz_overlay_auto_rotate_insets_and_d29_xtch_roundtrip(tmp_path: Path) -> None:
    """D-17 CLI CBZ overlay, auto_rotate rotated-inset CBZ overlay, and D-29 non-div8 XTCH roundtrip."""
    in_cbz = tmp_path / "ch1.cbz"
    with zipfile.ZipFile(in_cbz, "w") as zf:
        for i in range(2):
            buf = io.BytesIO()
            Image.new("L", (552, 768), 240).save(buf, format="PNG")
            zf.writestr(f"p{i + 1:02d}.png", buf.getvalue())
    out_cbz = tmp_path / "out.cbz"
    assert cli_main([
        "convert", str(in_cbz), "-o", str(out_cbz), "--format", "cbz",
        "--layout", "whole", "--progress-bar", "--page-numbers", "--no-skip-cover-bar",
    ]) == 0
    with zipfile.ZipFile(out_cbz, "r") as zf:
        pngs = sorted(n for n in zf.namelist() if n.endswith(".png"))
        p1 = np.asarray(Image.open(io.BytesIO(zf.read(pngs[0]))).convert("L"), dtype=np.uint8)
        p2 = np.asarray(Image.open(io.BytesIO(zf.read(pngs[1]))).convert("L"), dtype=np.uint8)
        assert int((p1[-40:, :] == 0).sum()) > 500 and int((p2[-40:, :] == 0).sum()) > int((p1[-40:, :] == 0).sum())

    # Spread auto_rotate CBZ respects rotated bezel + status-bar insets
    spread = np.full((900, 1600), 255, dtype=np.uint8)
    spread[80:820, 80:1520] = 150
    sp_in = tmp_path / "spread_in.cbz"
    with zipfile.ZipFile(sp_in, "w") as zf:
        for i in range(2):
            buf = io.BytesIO()
            Image.fromarray(spread, mode="L").save(buf, format="PNG")
            zf.writestr(f"{i:03d}.png", buf.getvalue())
    sp_out = tmp_path / "spread_out.cbz"
    assert cli_main([
        "convert", str(sp_in), "-o", str(sp_out), "--format", "cbz",
        "--device", "eego-a4", "--spread-mode", "auto_rotate",
        "--status-bar-bottom", "20", "--progress-bar", "--page-numbers",
    ]) == 0
    with zipfile.ZipFile(sp_out) as zf:
        imgs = [n for n in sorted(zf.namelist()) if n.endswith((".png", ".webp", ".jpg"))]
        im = Image.open(io.BytesIO(zf.read(imgs[1]))).convert("L")
    assert im.size == (768, 552)
    arr = np.asarray(im, dtype=np.uint8)
    assert (arr[:, :26] == 255).all() and (arr[:, -38:] == 255).all() and (arr[-12:, :] == 255).all()
    assert int((arr[-28:-12, 26:-38] < 128).sum()) > 100

    # D-29: non-div8 XTCH with calibrated levels, thumbnail & CCW overlay
    im29 = Image.new("L", (800, 1100), 240)
    dr = ImageDraw.Draw(im29)
    for i in range(4):
        dr.rectangle([40, 40 + i * 250, 760, 260 + i * 250], fill=40 + i * 55, outline=10, width=4)
    buf29 = io.BytesIO()
    im29.save(buf29, format="PNG")
    cfg29 = EncoderConfig(
        width=551, height=767, bit_depth=2, dither_mode="hybrid_ostro",
        layout_mode="landscape_halves", landscape_rotation="ccw",
        xth_levels=(5.0, 45.0, 210.0, 250.0),
        embed_thumbnail=True, progress_bar=True, page_numbers=True, progress_bar_skip_cover=False,
    )
    pages29 = encode_image_bytes(buf29.getvalue(), cfg29)
    assert len(pages29) == 2
    out_xtch = tmp_path / "edge.xtch"
    build_xtc_volume(out_xtch, title="Edge", author="Test", chapters=[("Ch 1", pages29)], config=cfg29)
    meta29 = inspect_xtc(out_xtch)
    assert meta29.page_count == 2 and meta29.bit_depth == 2 and meta29.has_thumbnails
    assert decode_page_blob(pages29[0]).shape == (767, 551)


def test_eval_datasets_and_ocr_harness_smoke(tmp_path: Path) -> None:
    """Smoke-test benchmarks/eval_datasets.py (COCO, eBDtheque, category_id=0) and benchmarks/ocr_eval.py."""
    bench_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    sys.path.insert(0, str(bench_dir))
    try:
        import eval_datasets as ed
        from ocr_eval import compute_cer_wer, run_ocr_suite
    finally:
        sys.path.remove(str(bench_dir))

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    page, gt_boxes = make_grid_page(rows=2, cols=2, width=900, height=1300)
    page.save(img_dir / "p01.png")
    coco = {
        "images": [{"id": 1, "file_name": "p01.png", "width": 900, "height": 1300}],
        "categories": [{"id": 4, "name": "frame"}],
        "annotations": [
            {"id": i + 1, "image_id": 1, "category_id": 4, "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}
            for i, b in enumerate(gt_boxes)
        ],
    }
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    res_det = ed.eval_coco_detection(coco_path, img_dir)
    assert res_det["images_evaluated"] == 1 and float(res_det["f1_50"]) == 1.0 and float(res_det["mean_matched_iou"]) >= 0.85

    svg_dir = tmp_path / "svgs"
    svg_dir.mkdir()
    (svg_dir / "page01.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="1200"><g class="panel">'
        '<polygon rank="1" points="40,40 420,40 420,560 40,560"/>'
        '<polygon rank="2" points="460,40 860,40 860,560 460,560"/>'
        '<polygon rank="3" points="40,600 420,600 420,1140 40,1140"/>'
        '<polygon rank="4" points="460,600 860,600 860,1140 460,1140"/>'
        "</g></svg>",
        encoding="utf-8",
    )
    res_svg = ed.eval_ebdtheque_svg_ordering(svg_dir, rtl=False)
    assert res_svg["pages"] == 1 and float(res_svg["exact_match_pct"]) == 100.0

    # category_id=0 CLI regression guard
    coco0 = tmp_path / "zero_cat.coco.json"
    coco0.write_text(json.dumps({
        "images": [{"id": 1, "width": 1000, "height": 700, "file_name": "p1.jpg"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [520, 20, 440, 300]},
            {"id": 2, "image_id": 1, "category_id": 0, "bbox": [520, 350, 440, 300]},
        ],
    }), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(bench_dir / "eval_datasets.py"), "--mode", "manga109-ordering", "--coco", str(coco0), "--category-id", "0"],
        check=True, capture_output=True, text=True,
    )
    assert '"pages": 1' in proc.stdout

    assert compute_cer_wer("HELLO WORLD", "HELLO WORLD") == (0.0, 0.0)
    rep = run_ocr_suite(require_ocr=False)
    assert rep["backend"] == "rapidocr" and rep["status"] in ("ok", "skipped")


def test_capi_ffi_buffer_and_shape_guards() -> None:
    """M-1 permanent regression: every _capi & public komapress.audit FFI boundary rejects short/mismatched buffers."""
    from komapress.audit import measure_folio_audit, measure_rendered_screen_quality

    tiny = np.zeros(1, dtype=np.uint8)
    g64 = np.full((64, 64), 200, dtype=np.uint8)
    g4 = np.full((4, 4), 200, dtype=np.uint8)

    with pytest.raises(ValueError, match="length"):
        _capi.decode_xtg_to_u8(tiny, 480, 800)
    with pytest.raises(ValueError, match="length"):
        _capi.decode_xth_to_u8(tiny, 480, 800)
    with pytest.raises(ValueError, match="length"):
        _capi.rotate_xtg_bits_90(tiny, 480, 800, 1)
    with pytest.raises(ValueError, match="length"):
        _capi.stamp_overlay_on_payload(
            b"\x00", 480, 800, bit_depth=1, page_index=1, total_pages=10,
            chapter_starts=[0], bar_height=4, skip_cover=False, rot_mode=0,
            show_progress_bar=True, show_page_numbers=True, insets=(0, 0, 0, 0), corner_pad=0,
        )
    with pytest.raises(ValueError, match="shape"):
        measure_rendered_screen_quality(g4, g64, None, 255)
    with pytest.raises(ValueError, match="shape"):
        measure_rendered_screen_quality(g64, g64, g4, 255)
    with pytest.raises(ValueError, match="shape"):
        measure_folio_audit(g64, g4, g4)
    with pytest.raises(ValueError, match="shape"):
        _capi.trim_box_detached_edge_slivers(g64, g4, (0, 0, 64, 64))
    with pytest.raises(ValueError, match="shape"):
        _capi.cc_split_box_u8(g64, g4, (0, 0, 64, 64), 64 * 64)
    with pytest.raises(ValueError, match="shape"):
        _capi.radon_coarse_u8(g64, g4, [0], 0, 64, 10, 5, 10)
    with pytest.raises(ValueError, match="length"):
        _capi.radon_sample_strip_u8(g64, np.arange(10, dtype=np.int32), np.arange(3, dtype=np.int32), 2, True)
    with pytest.raises(ValueError, match="length"):
        _capi.maybe_absorb_gutter_footnote(g64, g64, np.zeros(4, dtype=np.int32), 10, 14, 64, 8)
    with pytest.raises(ValueError, match="length"):
        _capi.choose_noisy_gutter_seam(None, np.zeros(4, dtype=np.int32), 2, 10, 64, 0)
    with pytest.raises(ValueError, match="shape"):
        _capi.folio_cluster_bboxes(np.zeros((2, 3), dtype=np.int32), 20)
    with pytest.raises(ValueError, match="bit_depth"):
        _capi.render_canvas_to_page_c(
            g64, 64, 64, bit_depth=3, dither_mode="floyd", gamma=1.0, strength=0.9, threshold=128.0
        )
