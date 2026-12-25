"""End-to-end pipeline, archive resilience, concurrency, cache invalidation, and CLI tests."""

from __future__ import annotations

import concurrent.futures
from pathlib import Path

from PIL import Image, ImageDraw

from komapress.cli import main as cli_main
from komapress.config import EncoderConfig
from komapress.sources import iter_source_images
from komapress.xtc import (
    encode_chapter_source,
    encode_image_bytes,
    get_or_encode_chapter_cached,
    inspect_xtc,
)
from tests.conftest import (
    image_to_bytes,
    make_double_spread_page,
    make_grid_page,
    make_yonkoma_page,
    write_synthetic_cbz,
)


def test_archive_resilience_ignores_macosx_and_corrupt_entries(tmp_path: Path):
    p1, _ = make_grid_page(rows=2, cols=2)
    p2, _, _ = make_yonkoma_page()
    cbz = write_synthetic_cbz(
        tmp_path / "ch01.cbz",
        [
            ("__MACOSX/._001.png", b"not-an-image"),
            (".DS_Store", b"junk"),
            ("ComicInfo.xml", b"<ComicInfo/>"),
            ("001.png", image_to_bytes(p1, "PNG")),
            ("002_corrupt.jpg", b"\xff\xd8corrupted-garbage-bytes"),
            ("003.png", image_to_bytes(p2, "PNG")),
        ],
    )
    cfg = EncoderConfig(width=480, height=800)
    pages = encode_chapter_source(cbz, cfg)
    assert len(pages) >= 4
    assert all(len(p) == cfg.page_size for p in pages)


def test_multithreaded_determinism_and_atomic_cache_invalidation(tmp_path: Path):
    p1, _ = make_grid_page(rows=3, cols=2)
    raw = image_to_bytes(p1, "PNG")
    cfg = EncoderConfig(width=552, height=768)
    ref = encode_image_bytes(raw, cfg)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(encode_image_bytes, raw, cfg) for _ in range(12)]
        assert all(f.result() == ref for f in futs)

    cbz = write_synthetic_cbz(
        tmp_path / "ch02.cbz",
        [("001.png", raw), ("002.png", image_to_bytes(make_double_spread_page(), "PNG"))],
    )
    cache_dir = tmp_path / "cache"
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(get_or_encode_chapter_cached, cbz, cache_dir, cfg) for _ in range(6)]
        results = [f.result() for f in futs]
        assert all(r == results[0] and len(r) >= 4 for r in results)

    cfg_x4 = cfg.with_overrides(width=480, height=800)
    res_x4 = get_or_encode_chapter_cached(cbz, cache_dir, cfg_x4)
    assert len(res_x4[0]) == cfg_x4.page_size
    assert len(list(cache_dir.glob("*.xtgc"))) == 2


def test_cli_devices_convert_inspect_single_image_and_error_handling(tmp_path: Path, capsys):
    assert cli_main(["devices"]) == 0
    out_dev = capsys.readouterr().out
    assert "eego-a4" in out_dev and "xteink-x4" in out_dev and "xteink-x3" in out_dev

    p1, _ = make_grid_page(rows=3, cols=2)
    p2, _ = make_grid_page(rows=2, cols=2, gutter_tone=0, panel_fill=210)
    cbz1 = write_synthetic_cbz(tmp_path / "ch1.cbz", [("001.png", image_to_bytes(p1))])
    cbz2 = write_synthetic_cbz(tmp_path / "ch2.cbz", [("001.png", image_to_bytes(p2))])

    out_xtc = tmp_path / "out.xtc"
    prev_dir = tmp_path / "previews"
    rc = cli_main([
        "convert", str(cbz1), str(cbz2),
        "-o", str(out_xtc),
        "--device", "xteink-x4",
        "--title", "Synthetic Comic Vol 1",
        "--author", "Test Author",
        "--preview-dir", str(prev_dir),
        "--preview-limit", "2",
        "-j", "2",
    ])
    assert rc == 0 and out_xtc.exists()
    assert len(list(prev_dir.glob("*.png"))) == 2

    assert cli_main(["inspect", str(out_xtc)]) == 0
    out_ins = capsys.readouterr().out
    assert "480x800" in out_ins and "Synthetic Comic Vol 1" in out_ins and "RTL" in out_ins

    meta = inspect_xtc(out_xtc)
    assert meta.width == 480 and meta.height == 800 and len(meta.chapters) == 2

    # Direct single image file input works cleanly!
    single_png = tmp_path / "page01.png"
    p1.save(single_png, format="PNG")
    out_single = tmp_path / "single.xtc"
    assert cli_main(["convert", str(single_png), "-o", str(out_single)]) == 0
    assert inspect_xtc(out_single).page_count >= 2

    # --no-deskew CLI flag disables automatic crooked-scan deskew
    tilted_png = tmp_path / "tilted.png"
    p1.rotate(2.4, fillcolor=255).save(tilted_png, format="PNG")
    out_nodsk = tmp_path / "tilted_nodsk.xtc"
    assert cli_main(["convert", str(tilted_png), "-o", str(out_nodsk), "--no-deskew"]) == 0
    assert inspect_xtc(out_nodsk).page_count == 1

    # Landscape-halves + 2-bit XTCH + LTR CLI combo
    out_xtch = tmp_path / "out_land.xtch"
    rc2 = cli_main([
        "convert", str(cbz1),
        "-o", str(out_xtch),
        "--device", "eego-a4",
        "--bit-depth", "2",
        "--layout", "landscape_halves",
        "--ltr",
    ])
    assert rc2 == 0 and out_xtch.exists()
    meta2 = inspect_xtc(out_xtch)
    assert meta2.bit_depth == 2 and meta2.read_direction == 0 and meta2.width == 552 and meta2.height == 768

    # Clean non-zero exit codes (no uncaught tracebacks!) for bad CLI arguments
    assert cli_main(["convert", str(cbz1), "-o", str(tmp_path / "bad0.xtc"), "--width", "0"]) == 2
    assert "width must be" in capsys.readouterr().err
    assert cli_main(["convert", str(cbz1), "-o", str(tmp_path / "bad_dev.xtc"), "--device", "nonexistent"]) == 2
    assert "Unknown device preset" in capsys.readouterr().err
    assert cli_main(["convert", str(tmp_path / "missing.cbz"), "-o", str(tmp_path / "bad_miss.xtc")]) == 2
    assert "does not exist" in capsys.readouterr().err


def test_cli_formats_dither_overlay_and_skip_blank_end_to_end(tmp_path: Path, capsys):
    p_im = Image.new("L", (600, 900), 255)
    dr = ImageDraw.Draw(p_im)
    dr.rectangle([30, 30, 570, 420], fill=170, outline=10, width=4)
    dr.rectangle([30, 460, 570, 860], fill=140, outline=10, width=4)
    in_cbz = write_synthetic_cbz(
        tmp_path / "ch01.cbz",
        [
            ("001.png", image_to_bytes(p_im, "PNG")),
            ("002.png", image_to_bytes(Image.new("L", (600, 900), 255), "PNG")),
        ],
    )

    out_xtc = tmp_path / "out.xtc"
    rc = cli_main([
        "convert", str(in_cbz), "-o", str(out_xtc),
        "--dither", "hybrid_ostro",
        "--progress-bar", "--page-numbers", "--embed-thumbnail", "--skip-blank",
        "-j", "1",
    ])
    assert rc == 0
    meta = inspect_xtc(out_xtc)
    assert meta.has_thumbnails is True
    assert cli_main(["inspect", str(out_xtc)]) == 0
    assert "Thumbnail:" in capsys.readouterr().out

    out_epub = tmp_path / "out.epub"
    assert cli_main(["convert", str(in_cbz), "-o", str(out_epub), "--skip-blank", "-j", "1"]) == 0
    assert len(list(iter_source_images(out_epub))) == meta.page_count

    out_cbz = tmp_path / "out.cbz"
    assert cli_main(["convert", str(in_cbz), "-o", str(out_cbz), "--image-format", "webp", "--skip-blank", "-j", "1"]) == 0
    assert len(list(iter_source_images(out_cbz))) == meta.page_count


def test_cli_v240_flags_multichapter_cover_and_validation(tmp_path: Path, capsys):
    """Exercise all v2.4.0 CLI flags, multi-chapter keep_cover_upright, and strict config validation."""
    p1, _ = make_grid_page(rows=2, cols=2)
    p2, _ = make_grid_page(rows=2, cols=2, panel_fill=190)
    cbz1 = write_synthetic_cbz(tmp_path / "ch01.cbz", [("001.png", image_to_bytes(p1, "PNG"))])
    cbz2 = write_synthetic_cbz(tmp_path / "ch02.cbz", [("001.png", image_to_bytes(p2, "PNG"))])

    out_xtch = tmp_path / "v24_flags.xtch"
    rc = cli_main([
        "convert", str(cbz1), str(cbz2),
        "-o", str(out_xtch),
        "--device", "xteink-x4",
        "--bit-depth", "2",
        "--dither", "hybrid_ostro",
        "--layout", "landscape_halves",
        "--keep-cover-upright",
        "--spread-mode", "auto_rotate",
        "--status-bar-top", "20",
        "--status-bar-bottom", "20",
        "--xth-levels", "0,64,190,255",
        "--typography-pack",
        "--no-descreen",
        "--no-flat-field",
        "--no-contrast-color",
        "--detector", "classical",
        "--progress-bar",
        "-j", "2",
    ])
    assert rc == 0 and out_xtch.exists()
    meta = inspect_xtc(out_xtch)
    # Ch 1 cover is 1 upright page; Ch 2 page 0 is split into 2 landscape halves -> 3 total pages!
    assert meta.bit_depth == 2 and meta.page_count == 3 and len(meta.chapters) == 2
    assert meta.chapters[0].start_page == 0 and meta.chapters[0].end_page == 0
    assert meta.chapters[1].start_page == 1 and meta.chapters[1].end_page == 2

    # Invalid --xth-levels and excessive combined bezel+status-bar reserves exit cleanly with code 2
    assert cli_main(["convert", str(cbz1), "-o", str(tmp_path / "bad_xlv.xtch"), "--xth-levels", "0,200,100,255"]) == 2
    assert "xth_levels" in capsys.readouterr().err
    assert cli_main([
        "convert", str(cbz1), "-o", str(tmp_path / "bad_sb.xtc"),
        "--width", "200", "--height", "200", "--bezel-insets", "45,0,45,0", "--status-bar-top", "20",
    ]) == 2
    assert "status_bar" in capsys.readouterr().err
