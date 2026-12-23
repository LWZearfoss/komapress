"""Bit-exact tests for XTG/XTH reading progress bar and synthetic 5x7 page number overlays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from komapress.cli import main as cli_main
from komapress.config import EncoderConfig
from komapress.dither import render_canvas_to_page
from komapress.overlay import _build_visual_bar_strip, render_page_number_chip, stamp_progress_bar_on_page
from komapress.xtc import build_xtc_volume, decode_page_blob, inspect_xtc, read_xtc_page
from tests.conftest import image_to_bytes, write_synthetic_cbz


@pytest.mark.parametrize("bit_depth", [1, 2])
@pytest.mark.parametrize("dims", [(160, 240), (163, 239)])
@pytest.mark.parametrize("rot", [None, "cw", "ccw"])
def test_progress_bar_overlay_bit_exact_xtg_xth_rotations_and_non_div8(
    bit_depth: int, dims: tuple[int, int], rot: str | None
):
    """Progress bar stamped directly on XTG/XTH blobs MUST match the exact visual bottom strip
    across 1-bit & 2-bit, portrait & cw/ccw landscape rotations, and non-div-8 screen dimensions."""
    w, h = dims
    cfg = EncoderConfig(
        width=w,
        height=h,
        bit_depth=bit_depth,
        layout_mode="whole" if rot is None else "landscape_halves",
        landscape_rotation="cw" if rot is None else rot,
    )
    base_size = (w, h) if rot is None else (h, w)
    canvas = Image.new("L", base_size, 0)
    raw_blob = render_canvas_to_page(canvas, cfg)

    assert stamp_progress_bar_on_page(
        raw_blob, 0, 10, chapter_starts=[0, 5], bar_height=4, skip_cover=True, landscape_rotation=rot
    ) == raw_blob

    stamped = stamp_progress_bar_on_page(
        raw_blob, 4, 10, chapter_starts=[0, 2, 7], bar_height=4, skip_cover=True, landscape_rotation=rot
    )
    assert len(stamped) == len(raw_blob)

    dec = decode_page_blob(stamped)
    if rot == "cw":
        visual = np.rot90(dec, k=1)
    elif rot == "ccw":
        visual = np.rot90(dec, k=3)
    else:
        visual = dec

    lw = visual.shape[1]
    expected_strip = _build_visual_bar_strip(lw, 4, 10, [0, 2, 7], 4, bit_depth)
    actual_strip = visual[-5:, :]
    assert np.array_equal(actual_strip, expected_strip), (
        f"Mismatch for bit_depth={bit_depth}, dims={dims}, rot={rot}"
    )


@pytest.mark.parametrize("bit_depth", [1, 2])
@pytest.mark.parametrize("rot", [None, "cw", "ccw"])
@pytest.mark.parametrize("w,h", [(160, 240), (163, 237)])
def test_synthetic_page_numbers_and_combined_progress_bar(bit_depth: int, rot: str | None, w: int, h: int):
    cfg = EncoderConfig(
        width=w, height=h, bit_depth=bit_depth, dither_mode="floyd", landscape_rotation=rot or "cw"
    )
    cw, ch = (h, w) if rot is not None else (w, h)
    canvas = Image.new("L", (cw, ch), 85 if bit_depth == 2 else 0)
    blob = render_canvas_to_page(canvas, cfg)

    chip = render_page_number_chip(41, 635)
    ch_h, ch_w = chip.shape

    for show_bar in (False, True):
        stamped = stamp_progress_bar_on_page(
            blob,
            41,
            635,
            chapter_starts=[0, 200, 450],
            bar_height=4,
            landscape_rotation=rot,
            show_progress_bar=show_bar,
            show_page_numbers=True,
        )
        arr = decode_page_blob(stamped)
        vis = np.rot90(arr, k=1) if rot == "cw" else (np.rot90(arr, k=3) if rot == "ccw" else arr)
        lh, lw = vis.shape
        assert np.array_equal(vis[lh - ch_h :, lw - ch_w :], chip)
        if show_bar:
            assert bool((vis[lh - 5, : lw - ch_w] == 255).all())
        else:
            assert not bool((vis[lh - 5, :100] == 255).all())


def test_build_volume_and_cli_progress_bar_end_to_end(tmp_path: Path):
    cfg = EncoderConfig(width=200, height=300, bit_depth=1, layout_mode="whole", progress_bar=True, progress_bar_height=4)
    p1 = render_canvas_to_page(Image.new("L", (200, 300), 255), cfg)
    p2 = render_canvas_to_page(Image.new("L", (200, 300), 255), cfg)
    p3 = render_canvas_to_page(Image.new("L", (200, 300), 255), cfg)
    p4 = render_canvas_to_page(Image.new("L", (200, 300), 255), cfg)

    out = tmp_path / "prog.xtc"
    build_xtc_volume(
        out,
        title="Progress Test",
        author="Tester",
        chapters=[("Ch 1", [p1, p2]), ("Ch 2", [p3, p4])],
        config=cfg,
        publisher="Demo",
        language="en",
    )
    meta = inspect_xtc(out)
    assert meta.page_count == 4 and meta.publisher == "Demo" and meta.language == "en"
    assert (read_xtc_page(out, 0)[-4:, :] == 255).all()
    row_p1 = read_xtc_page(out, 1)[-2, :]
    assert (row_p1[:98] == 0).all()
    assert (row_p1[102:198] == 255).all()
    row_p3 = read_xtc_page(out, 3)[-2, :]
    assert row_p3[100] == 255 and (row_p3[:99] == 0).all() and (row_p3[101:] == 0).all()

    cbz = write_synthetic_cbz(
        tmp_path / "bars.cbz",
        [("001.png", image_to_bytes(Image.new("L", (400, 600), 255))), ("002.png", image_to_bytes(Image.new("L", (400, 600), 255)))],
    )
    prev = tmp_path / "prev"
    out_cli = tmp_path / "cli_prog.xtc"
    rc = cli_main([
        "convert", str(cbz), "-o", str(out_cli),
        "--width", "200", "--height", "300", "--layout", "whole",
        "--progress-bar", "--progress-bar-height", "5",
        "--preview-dir", str(prev),
    ])
    assert rc == 0
    p2_png = np.asarray(Image.open(prev / "page_0002.png"))
    assert float((p2_png[-5:, :] == 0).mean()) > 0.90
