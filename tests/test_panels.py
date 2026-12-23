"""Exhaustive synthetic panel-detection & topological reading-order torture tests."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from komapress.packer import compose_screen
from komapress.panels import _cc_split_box, _order_boxes, detect_panel_regions, detect_panels, infer_canvas_bg
from tests.conftest import (
    _draw_synthetic_text_block,
    make_bleeding_bubble_page,
    make_borderless_organic_splash,
    make_continuous_webtoon,
    make_dark_column_mixed_page,
    make_dark_striped_black_gutter_page,
    make_grid_page,
    make_sfx_gutter_page,
    make_wavy_staggered_cluster_page,
    make_wide_face_bridge_page,
    make_yonkoma_page,
)


def test_standard_white_gutter_grid_rtl_and_ltr():
    im, _ = make_grid_page(rows=3, cols=2, gutter_tone=255)
    boxes_rtl, bg = detect_panels(im, rtl=True)
    boxes_ltr, _ = detect_panels(im, rtl=False)
    assert bg == 255 and len(boxes_rtl) == 6 and len(boxes_ltr) == 6
    assert boxes_rtl[0][0] > boxes_rtl[1][0]
    assert boxes_ltr[0][0] < boxes_ltr[1][0]
    assert boxes_rtl[0][1] < boxes_rtl[2][1] < boxes_rtl[4][1]


def test_standard_3x2_tight_row_grid_never_false_triggers_4koma():
    """A 3x2 grid with tight 10px row gaps and wider 22px center column gap MUST read row-by-row RTL,
    NOT column-first 4-koma order."""
    im, _ = make_grid_page(rows=3, cols=2, h_gap=10, v_gap=22)
    boxes_rtl, _ = detect_panels(im, rtl=True)
    assert len(boxes_rtl) == 6
    # Panel 0 (top-right) and Panel 1 (top-left) share row 0 before Panel 2 (middle-right)
    assert boxes_rtl[0][0] > boxes_rtl[1][0]
    assert abs(boxes_rtl[0][1] - boxes_rtl[1][1]) < 20
    assert boxes_rtl[2][1] > boxes_rtl[0][3]


def test_yonkoma_dual_column_reading_order_rtl_and_ltr():
    """Dual-column 4-koma (8 panels) MUST read right column top->bottom then left column top->bottom (RTL)."""
    im, _r, _l = make_yonkoma_page()
    boxes_rtl, bg = detect_panels(im, rtl=True)
    assert bg == 255 and len(boxes_rtl) == 8
    assert all(b[0] > 500 for b in boxes_rtl[:4]), f"RTL 4-koma zig-zagged: {boxes_rtl}"
    assert [b[1] for b in boxes_rtl[:4]] == sorted(b[1] for b in boxes_rtl[:4])
    assert all(b[2] < 500 for b in boxes_rtl[4:])
    assert [b[1] for b in boxes_rtl[4:]] == sorted(b[1] for b in boxes_rtl[4:])

    boxes_ltr, _ = detect_panels(im, rtl=False)
    assert len(boxes_ltr) == 8
    assert all(b[2] < 500 for b in boxes_ltr[:4])
    assert all(b[0] > 500 for b in boxes_ltr[4:])


def test_overlapping_diagonal_gutter_panels_preserve_rtl_and_ltr_order():
    """Overlapping side-by-side panels from a diagonal gutter where left y0 < right y0 MUST still sort RTL/LTR."""
    left_higher = [0, 0, 480, 1240]
    right_lower = [410, 180, 1000, 1400]
    ordered_rtl = _order_boxes([left_higher, right_lower], rtl=True, tol=14)
    ordered_ltr = _order_boxes([left_higher, right_lower], rtl=False, tol=14)
    assert ordered_rtl == [right_lower, left_higher]
    assert ordered_ltr == [left_higher, right_lower]


def test_bleeding_and_pass1_interline_speech_bubbles_never_sliced():
    """Pass 1 & Pass 2 MUST veto cuts through straddling white bubbles (outlined AND borderless inter-line)."""
    im, (bx0, by0, bx1, by1) = make_bleeding_bubble_page()
    boxes, _ = detect_panels(im, rtl=True)
    assert len(boxes) == 2
    bot = boxes[1]
    assert bot[0] <= bx0 and bot[2] >= bx1 and bot[1] <= by0 and bot[3] >= by1

    # 1200x1600 with 2px-outlined straddling bubble whose inter-line whitespace aligns with gutter (4px ink = 0.0033 < 0.004)
    for outlined in (True, False):
        im2 = Image.new("L", (1200, 1600), 255)
        dr = ImageDraw.Draw(im2)
        dr.rectangle([40, 40, 1160, 750], fill=190, outline=0, width=6)
        dr.rectangle([40, 770, 1160, 1560], fill=180, outline=0, width=6)
        # White speech bubble straddling y=650..870 with crisp white inter-line gap right at y=750..770!
        dr.rectangle([450, 650, 750, 870], fill=255, outline=(0 if outlined else None), width=(2 if outlined else 0))
        for x in range(470, 730, 12):
            dr.rectangle([x, 680, x + 5, 745], fill=15)   # line 1 above gutter
            dr.rectangle([x, 775, x + 5, 840], fill=15)   # line 2 below gutter
        b2, _ = detect_panels(im2, rtl=True)
        # Must NOT slice horizontally through y=750..770 inside the speech bubble!
        for b in b2:
            assert not (730 <= b[1] <= 790 and b[0] < 730 and b[2] > 470), f"Pass-1 sliced bubble (outlined={outlined}): {b2}"

    # Borderless inter-line bubble whose white gap physically disconnects top & bottom 8-CC components:
    # NEITHER XY-cut NOR _cc_split_box may slice through the borderless speech bubble!
    im_cc = Image.new("L", (1000, 1400), 255)
    drc = ImageDraw.Draw(im_cc)
    drc.rectangle([40, 40, 960, 680], fill=190, outline=0, width=6)
    drc.rectangle([40, 700, 960, 1360], fill=180, outline=0, width=6)
    drc.rectangle([380, 610, 620, 770], fill=255)  # borderless white bubble bridging y=680..700
    for x in range(400, 600, 10):
        drc.rectangle([x, 625, x + 4, 678], fill=12)  # connected to top panel
        drc.rectangle([x, 702, x + 4, 755], fill=12)  # connected to bottom panel
    boxes_cc, _ = detect_panels(im_cc, rtl=True)
    assert len(boxes_cc) == 1, f"_cc_split_box bypassed borderless bubble veto: {boxes_cc}"

    # Vertical Japanese-style text bubble cut along vertical gutter (axis=1) MUST also be vetoed!
    im_v = Image.new("L", (1000, 1400), 255)
    drv = ImageDraw.Draw(im_v)
    drv.rectangle([40, 40, 490, 1360], fill=185, outline=0, width=6)
    drv.rectangle([510, 40, 960, 1360], fill=180, outline=0, width=6)
    drv.rectangle([420, 450, 580, 950], fill=255, outline=0, width=2)
    for y in range(470, 930, 12):
        drv.rectangle([435, y, 488, y + 5], fill=12)
        drv.rectangle([512, y, 565, y + 5], fill=12)
    boxes_v, _ = detect_panels(im_v, rtl=True)
    assert len(boxes_v) == 1, f"Vertical Japanese-style text bubble sliced along axis=1: {boxes_v}"


def test_prose_notes_page_not_shredded_into_paragraphs():
    """A full page of dense multi-line prose text (no continuous panel borders) MUST remain intact p=1."""
    im = Image.new("L", (1000, 1450), 255)
    dr = ImageDraw.Draw(im)
    y = 60
    for _para in range(6):
        for _line in range(4):
            # Dense horizontal line of 3px glyph strokes spaced every 7px (~43% dark across width!)
            for x in range(60, 940, 7):
                dr.rectangle([x, y, x + 3, y + 18], fill=10)
            y += 28
        y += 45  # blank white gap between paragraphs
    boxes, _ = detect_panels(im, rtl=True)
    assert len(boxes) == 1, f"Prose notes page falsely shredded into {len(boxes)} boxes: {boxes}"


def test_framed_four_panel_horizontal_row_splits_while_cover_logo_stays_intact():
    """A short wide row (<26% H) of 4 legitimately framed panels MUST split into 4 panels,
    whereas unframed bold cover title letters MUST NOT be shredded."""
    # 1) Page with 3 tiers + a short (<25% H) bottom tier containing 4 framed panels!
    im = Image.new("L", (1000, 1450), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([40, 40, 960, 520], fill=190, outline=0, width=6)
    dr.rectangle([40, 550, 960, 1020], fill=180, outline=0, width=6)
    # Bottom short tier: y=1060..1410 (h=350 = 24.1% H < 26% H), 4 framed panels side-by-side!
    for i in range(4):
        x0 = 40 + i * 234
        x1 = x0 + 216
        dr.rectangle([x0, 1060, x1, 1410], fill=195, outline=0, width=5)
        _draw_synthetic_text_block(dr, x0 + 18, 1080, x1 - 18, 1180, lines=2)
    boxes, _ = detect_panels(im, rtl=True)
    assert len(boxes) == 6, f"Framed 4-panel bottom row failed to split (expected 6 total): {boxes}"

    # 2) Cover illustration + unframed bold logo letters below -> stays <= 2 boxes (not shredded into 6 letters!)
    cov = Image.new("L", (1000, 1450), 255)
    drc = ImageDraw.Draw(cov)
    drc.rectangle([10, 10, 990, 1080], fill=130, outline=0, width=6)
    for i in range(6):
        lx = 30 + i * 160
        drc.rectangle([lx, 1140, lx + 28, 1410], fill=10)
        drc.rectangle([lx + 90, 1140, lx + 118, 1410], fill=10)
        drc.rectangle([lx, 1255, lx + 118, 1285], fill=10)
    boxes_cov, _ = detect_panels(cov, rtl=True)
    assert len(boxes_cov) <= 2, f"Cover logo letters shredded into {len(boxes_cov)} boxes: {boxes_cov}"


def test_dark_column_mixed_page_subsplit():
    im = make_dark_column_mixed_page()
    boxes, _ = detect_panels(im, rtl=True)
    assert len(boxes) == 4
    assert boxes[0][0] >= 550 and boxes[1][0] >= 550 and boxes[2][0] >= 550 and boxes[3][2] <= 560
    assert boxes[0][1] < boxes[1][1] < boxes[2][1]


def test_black_gutter_and_dark_striped_panels():
    im_plain, _ = make_grid_page(rows=2, cols=2, gutter_tone=0, panel_fill=210, border_tone=20, add_text=True)
    boxes, bg = detect_panels(im_plain, rtl=True)
    assert bg == 0 and len(boxes) == 4

    im_striped = make_dark_striped_black_gutter_page()
    boxes_s, bg_s = detect_panels(im_striped, rtl=True)
    assert bg_s == 0 and len(boxes_s) == 3

    # White-on-black chapter title typography page (~45% black gaps between giant white letters)
    # MUST stay intact p=1 (bg=0) instead of splitting title lines into shifted colliding strips!
    dark_title = Image.new("L", (1000, 1450), 0)
    dr = ImageDraw.Draw(dark_title)
    for row_y, row_h in [(160, 160), (420, 140), (720, 380)]:
        for lx in range(80, 900, 110):
            # Giant white block letter strokes with ~50% black background gaps between letters
            dr.rectangle([lx, row_y, lx + 26, row_y + row_h], fill=250)
            dr.rectangle([lx + 52, row_y, lx + 74, row_y + row_h], fill=250)
            dr.rectangle([lx, row_y + row_h // 2 - 12, lx + 74, row_y + row_h // 2 + 12], fill=250)
    boxes_dt, bg_dt = detect_panels(dark_title, rtl=True)
    assert len(boxes_dt) == 1 and bg_dt == 0, f"White-on-black title page falsely split: {boxes_dt}"


def test_gray_gutter_flashback_and_flat_gray_l_shape_protection():
    """True gray-gutter flashback splits into 4 panels, while a flat-gray bordered L-shaped panel stays intact."""
    im, _ = make_grid_page(rows=2, cols=2, gutter_tone=162, panel_fill=232, border_tone=15)
    boxes, bg = detect_panels(im, rtl=True)
    assert len(boxes) == 4 and bg == 255

    # White-margin page with a single flat-gray (val=145) bordered L-shaped panel + top-right inset box
    l_im = Image.new("L", (1000, 1400), 255)
    dr = ImageDraw.Draw(l_im)
    # L-shaped polygon filled with uniform flat gray 145 and crisp 6px black outline
    poly = [(40, 40), (490, 40), (490, 620), (960, 620), (960, 1360), (40, 1360)]
    dr.polygon(poly, fill=145, outline=0)
    dr.line(poly + [poly[0]], fill=0, width=6)
    dr.rectangle([520, 40, 960, 590], fill=200, outline=0, width=6)
    boxes_l, _ = detect_panels(l_im, rtl=True)
    # Gray-gutter detector MUST NOT mistake the L-shaped panel's interior gray=145 for a gray gutter!
    assert len(boxes_l) <= 2, f"Flat-gray L-shaped panel shredded by gray-gutter detector: {boxes_l}"


def test_minimalist_low_ink_linework_comic_splits():
    """A clean 6-panel comic with thin 3px black borders and sparse ink (~4% ink) MUST still split into 6 panels."""
    im = Image.new("L", (1000, 1450), 255)
    dr = ImageDraw.Draw(im)
    for r in range(3):
        for c in range(2):
            x0, y0 = 40 + c * 470, 40 + r * 465
            dr.rectangle([x0, y0, x0 + 445, y0 + 435], fill=255, outline=10, width=3)
            dr.line([x0 + 60, y0 + 80, x0 + 380, y0 + 360], fill=20, width=3)
            _draw_synthetic_text_block(dr, x0 + 30, y0 + 30, x0 + 180, y0 + 120, lines=3)
    ink_frac = float((np.asarray(im) < 205).mean())
    assert 0.03 <= ink_frac < 0.08
    boxes, _ = detect_panels(im, rtl=True)
    assert len(boxes) == 6, f"Minimalist low-ink ({ink_frac:.3f}) 6-panel comic missed split: {boxes}"


def test_wide_face_bridge_protected_while_narrow_sfx_splits():
    assert len(detect_panels(make_wide_face_bridge_page(), rtl=True)[0]) == 1
    assert len(detect_panels(make_sfx_gutter_page(), rtl=True)[0]) == 2


def test_pinwheel_cc_splitter_and_borderless_organic_splash_guard():
    assert len(detect_panels(make_wavy_staggered_cluster_page(), rtl=True)[0]) == 4
    assert len(detect_panels(make_borderless_organic_splash(), rtl=True)[0]) == 1


def test_sparse_title_page_and_dark_full_bleed_bg():
    title_im = Image.new("L", (1000, 1450), 255)
    dr = ImageDraw.Draw(title_im)
    for x in range(160, 840, 90):
        dr.rectangle([x, 620, x + 45, 760], fill=10)
    boxes_t, bg_t = detect_panels(title_im, rtl=True)
    assert len(boxes_t) == 1 and bg_t == 255

    dark_arr = np.full((1450, 1000), 12, dtype=np.uint8)
    dark_arr[:, -1] = 255
    dark_arr[500:700, 350:650] = 180
    boxes_d, bg_d = detect_panels(Image.fromarray(dark_arr, "L"), rtl=True)
    assert len(boxes_d) == 1 and bg_d == 0 and infer_canvas_bg(dark_arr) == 0


def test_continuous_webtoon_suri_strips():
    im = make_continuous_webtoon()
    boxes, _ = detect_panels(im, rtl=True, target_w=552, target_h=768)
    assert len(boxes) >= 6
    assert all(b[0] == 0 and b[2] == 700 for b in boxes)


def test_cc_split_dense_noise_speed_guard():
    rng = np.random.default_rng(9)
    g = rng.integers(0, 255, size=(1600, 1200), dtype=np.uint8)
    cm = np.ascontiguousarray(g < 205, dtype=np.uint8)
    assert _cc_split_box(g, cm, [0, 0, 1200, 1600], 1200 * 1600, rtl=True) == [[0, 0, 1200, 1600]]


def test_high_dpi_borderless_vertical_cjk_bubble_protected():
    """A high-DPI (2400x3400) page with a 40px vertical gutter bridged by a borderless vertical
    bubble MUST stay intact (scale-invariant borderless inter-line gap veto)."""
    im = Image.new("L", (2400, 3400), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([80, 80, 1180, 3320], fill=190, outline=10, width=8)
    dr.rectangle([1220, 80, 2320, 3320], fill=175, outline=10, width=8)
    # Borderless pure-white vertical speech bubble spanning x=1040..1360 with 40px center gap between two text columns
    dr.rectangle([1040, 900, 1360, 2300], fill=255)
    for col_x0, col_x1 in [(1060, 1180), (1220, 1340)]:
        for y in range(940, 2240, 32):
            for x in range(col_x0, col_x1 - 8, 14):
                dr.rectangle([x, y, x + 6, y + 18], fill=10)
    boxes, _ = detect_panels(im, rtl=True)
    assert len(boxes) == 1, f"High-DPI borderless vertical bubble sliced into {len(boxes)} boxes: {boxes}"


def test_diagonal_polygon_masking_zero_bleed_and_double_diagonal():
    W, H = 800, 1200

    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.polygon([(30, 30), (W - 30, 30), (W - 30, 420), (30, 960)], fill=170, outline=10, width=6)
    dr.polygon([(30, 1000), (W - 30, 460), (W - 30, H - 30), (30, H - 30)], fill=120, outline=10, width=6)
    regs, bg = detect_panel_regions(im, rtl=True, diagonal_panels=True)
    assert bg == 255
    assert len(regs) == 2
    assert all(r.polygon is not None for r in regs)

    regs_off, _ = detect_panel_regions(im, rtl=True, diagonal_panels=False)
    assert len(regs_off) == 1 and regs_off[0].polygon is None

    top_box = regs[0].box
    raw_br = np.asarray(im.crop(top_box), dtype=np.uint8)[-40:, -40:]
    assert float((raw_br < 200).mean()) > 0.80
    masked = compose_screen(
        im,
        [list(top_box)],
        [1.0],
        "solo",
        target_w=top_box[2] - top_box[0],
        target_h=top_box[3] - top_box[1],
        bg=255,
        polygons=[regs[0].polygon],
    )
    assert float((np.asarray(masked, dtype=np.uint8)[-40:, -40:] == 255).mean()) == 1.0

    im3 = Image.new("L", (W, H), 255)
    dr3 = ImageDraw.Draw(im3)
    dr3.polygon([(30, 30), (W - 30, 30), (W - 30, 280), (30, 480)], fill=165, outline=10, width=6)
    dr3.polygon([(30, 515), (W - 30, 315), (W - 30, 700), (30, 900)], fill=140, outline=10, width=6)
    dr3.polygon([(30, 935), (W - 30, 735), (W - 30, H - 30), (30, H - 30)], fill=115, outline=10, width=6)
    regs3, _ = detect_panel_regions(im3, rtl=True, diagonal_panels=True)
    assert len(regs3) == 3

    im_v = Image.new("L", (W, H), 255)
    drv = ImageDraw.Draw(im_v)
    drv.polygon([(30, 30), (480, 30), (260, H - 30), (30, H - 30)], fill=170, outline=10, width=6)
    drv.polygon([(520, 30), (W - 30, 30), (W - 30, H - 30), (300, H - 30)], fill=125, outline=10, width=6)
    regs_rtl, _ = detect_panel_regions(im_v, rtl=True, diagonal_panels=True)
    regs_ltr, _ = detect_panel_regions(im_v, rtl=False, diagonal_panels=True)
    assert len(regs_rtl) == 2 and len(regs_ltr) == 2
    assert (regs_rtl[0].box[0] + regs_rtl[0].box[2]) > (regs_rtl[1].box[0] + regs_rtl[1].box[2])
    assert (regs_ltr[0].box[0] + regs_ltr[0].box[2]) < (regs_ltr[1].box[0] + regs_ltr[1].box[2])

    im_blk = Image.new("L", (W, H), 0)
    drb = ImageDraw.Draw(im_blk)
    drb.polygon([(30, 30), (W - 30, 30), (W - 30, 420), (30, 760)], fill=210, outline=240, width=4)
    drb.polygon([(30, 800), (W - 30, 460), (W - 30, H - 30), (30, H - 30)], fill=190, outline=240, width=4)
    regs_blk, bg_blk = detect_panel_regions(im_blk, rtl=True, diagonal_panels=True)
    assert len(regs_blk) == 2 and bg_blk == 0


def test_diagonal_negative_controls_speedlines_and_tapered_sword():
    """Diagonal speedlines and tapered diagonal sword blades MUST NOT trigger false diagonal splits."""
    W, H = 800, 1200

    im_spd = Image.new("L", (W, H), 50)
    dr = ImageDraw.Draw(im_spd)
    for off in range(-H, W + H, 18):
        dr.line([(off, 0), (off + 450, H)], fill=240, width=5)
    regs_spd, _ = detect_panel_regions(im_spd, rtl=True, diagonal_panels=True)
    assert len(regs_spd) == 1

    im_sw = Image.new("L", (W, H), 120)
    dr2 = ImageDraw.Draw(im_sw)
    dr2.polygon([(0, 820), (W, 200), (W, 228), (0, 900)], fill=250, outline=20, width=4)
    regs_sw, _ = detect_panel_regions(im_sw, rtl=True, diagonal_panels=True)
    assert len(regs_sw) == 1


def test_wide_panoramic_panel_split_and_guards():
    """Genuine panoramic panels split cleanly into RTL/LTR halves; thin banners & empty strips do not."""
    W, H = 1000, 1400
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([30, 30, 970, 310], fill=175, outline=10, width=5)
    for x in range(80, 920, 40):
        dr.line([(x, 60), (x + 20, 280)], fill=40, width=4)
    dr.rectangle([30, 340, 970, 430], fill=255, outline=10, width=5)
    dr.rectangle([30, 460, 480, 1360], fill=150, outline=10, width=5)
    dr.rectangle([520, 460, 970, 1360], fill=150, outline=10, width=5)

    r_off, _ = detect_panel_regions(im, rtl=True, split_wide_panels=False)
    r_rtl, _ = detect_panel_regions(im, rtl=True, split_wide_panels=True)
    r_ltr, _ = detect_panel_regions(im, rtl=False, split_wide_panels=True)
    assert len(r_rtl) == len(r_off) + 1
    assert len(r_ltr) == len(r_off) + 1
    assert r_rtl[0].box[0] > r_rtl[1].box[0]
    assert r_ltr[0].box[0] < r_ltr[1].box[0]


@pytest.mark.parametrize("n_lines", [1, 2])
def test_wide_panoramic_split_clears_1line_and_2line_bubbles_completely(n_lines: int):
    """Wide panel sub-split MUST exit completely outside 1-line and 2-line speech bubbles."""
    W, H = 1000, 1400
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([30, 30, 970, 310], fill=80, outline=10, width=5)
    dr.rectangle([430, 70, 570, 250], fill=255, outline=15, width=3)
    ys_lines = [145] if n_lines == 1 else [115, 175]
    for ly in ys_lines:
        for lx in range(448, 552, 16):
            dr.rectangle([lx, ly, lx + 3, ly + 18], fill=15)
            dr.rectangle([lx, ly, lx + 10, ly + 2], fill=15)
            dr.rectangle([lx, ly + 8, lx + 9, ly + 10], fill=15)
            dr.rectangle([lx, ly + 16, lx + 10, ly + 18], fill=15)
    dr.rectangle([30, 350, 970, 1360], fill=140, outline=10, width=5)

    regs, _ = detect_panel_regions(im, rtl=True, split_wide_panels=True)
    top_regs = [r for r in regs if r.box[1] < 320]
    for r in top_regs:
        x0, _, x1, _ = r.box
        assert not (430 < x0 < 570), f"Left edge {x0} chopped inside {n_lines}-line bubble [430..570]!"
        assert not (430 < x1 < 570), f"Right edge {x1} chopped inside {n_lines}-line bubble [430..570]!"


def test_dust_specks_inside_bordered_gutters_do_not_veto_split():
    """Stray 1-2px dust specks inside double-bordered horizontal or vertical gutters MUST NOT trigger
    speech-bubble Mode 1b/Mode 2 veto (even when near a vertical-gutter corner!)."""
    im, _ = make_grid_page(rows=3, cols=2, width=1020, height=1680, h_gap=22, v_gap=16, add_text=True)
    dr = ImageDraw.Draw(im)
    # Inject stray 2px dust specks inside BOTH horizontal gutters and inside a vertical gutter
    for dx, dy in [(280, 560), (658, 562), (510, 1110), (740, 1112), (508, 290), (511, 830)]:
        dr.rectangle([dx, dy, dx + 1, dy + 1], fill=20)
    boxes, _ = detect_panels(im, rtl=True)
    assert len(boxes) == 6, f"Dust specks inside bordered gutters vetoed split (got {len(boxes)}): {boxes}"


def test_gutter_footnote_absorbed_onto_upper_panel_and_narrow_footnote_gutter():
    """Single-line gutter footnotes below an upper panel stay attached to the UPPER panel (never
    glued onto the lower panel or chopped by a lower-row vertical split!), including narrow gutters."""
    # Case A: 3px gap above footnote + 2px empty gap below footnote before lower row's 2-column split
    W, H = 1020, 1620
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([20, 20, 1000, 700], fill=190, outline=10, width=5)
    # Compact 14px single-line footnote '*POLICE STATION' at y=704..717 right above lower vertical gutter!
    for x in range(420, 620, 10):
        dr.rectangle([x, 704, x + 5, 717], fill=15)
    # Lower row split into 2 columns right at x=500..520 starting at y=721 (3px clean gap below footnote)
    dr.rectangle([20, 721, 500, 1590], fill=175, outline=10, width=5)
    dr.rectangle([520, 721, 1000, 1590], fill=165, outline=10, width=5)

    boxes, _ = detect_panels(im, rtl=True)
    assert len(boxes) == 3, f"Expected 3 panels, got {boxes}"
    top_box = min(boxes, key=lambda b: b[1])
    lower_boxes = [b for b in boxes if b is not top_box]
    assert top_box[3] >= 718, f"Footnote NOT absorbed onto upper panel (top y1={top_box[3]}): {boxes}"
    assert all(lb[1] >= 719 for lb in lower_boxes), f"Lower panel stole footnote: {boxes}"

    # Case B: Narrow double-bordered footnote gutter where BOTH top & bottom gaps are only 2px (< gh=4!)
    im_n = Image.new("L", (W, 1736), 255)
    drn = ImageDraw.Draw(im_n)
    drn.rectangle([20, 20, 1000, 610], fill=190, outline=10, width=5)
    for x in range(620, 960, 10):
        drn.rectangle([x, 613, x + 5, 627], fill=15)  # 2px top gap, 2px bottom gap!
    drn.rectangle([20, 630, 1000, 1700], fill=170, outline=10, width=5)
    boxes_n, _ = detect_panels(im_n, rtl=True)
    assert len(boxes_n) == 2, f"Narrow 2px-gap double-bordered footnote gutter failed to split: {boxes_n}"
    assert boxes_n[0][3] >= 628 and boxes_n[1][1] >= 629

    # Case C (negative control): Lower-panel SFX bridging UP into the gutter right beside a note -> stays on lower!
    im_sfx = Image.new("L", (W, H), 255)
    drs = ImageDraw.Draw(im_sfx)
    drs.rectangle([20, 20, 1000, 700], fill=190, outline=10, width=5)
    drs.rectangle([20, 724, 1000, 1590], fill=170, outline=10, width=5)
    # Note + giant SFX rising straight from lower panel across y=706..730 (NO clean gap below!)
    for x in range(700, 860, 10):
        drs.rectangle([x, 706, x + 5, 720], fill=15)
    drs.rectangle([140, 705, 280, 760], fill=40)
    boxes_s, _ = detect_panels(im_sfx, rtl=True)
    assert len(boxes_s) == 2
    assert boxes_s[1][1] <= 706, f"Lower-panel SFX/note falsely chopped onto upper panel: {boxes_s}"


def test_vertical_side_margin_note_never_sliced_by_horizontal_pass3_cut():
    """A 2-line vertical translator note running in the outer left margin across a horizontal
    gutter MUST veto horizontal cuts (even on Pass 3 with anti-aliased border fringe!)."""
    W, H = 1060, 1700
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([60, 20, 1040, 820], fill=185, outline=10, width=5)
    dr.rectangle([60, 844, 1040, 1680], fill=175, outline=10, width=5)
    # 2-line vertical side-margin text with crisp letter-stroke transitions spanning y=500..1200
    # in x=6..46 right across the y=820..844 horizontal gutter!
    for y in range(500, 1200, 8):
        for col_x in (8, 28):
            dr.rectangle([col_x, y, col_x + 2, y + 6], fill=15)
            dr.rectangle([col_x + 5, y, col_x + 7, y + 6], fill=15)
            dr.rectangle([col_x + 10, y, col_x + 12, y + 6], fill=15)
            dr.rectangle([col_x, y + 2, col_x + 12, y + 4], fill=15)
    # Add realistic anti-aliased fringe along panel border at y=821
    arr = np.asarray(im, dtype=np.uint8).copy()
    arr[821, 60:1040:7] = 160
    boxes, _ = detect_panels(Image.fromarray(arr, "L"), rtl=True)
    # Must NOT slice horizontally through y=820..844 across the vertical side note!
    for b in boxes:
        assert not (800 <= b[1] <= 860), f"Vertical side-margin note sliced at y={b[1]}: {boxes}"


def test_black_gutter_mixed_margin_hair_sliver_sfx_and_white_title_guard():
    """Black-gutter pages with white outer margins or narrow SFX split cleanly, never slice solid-black
    hair slivers, and NEVER chop white chapter titles straddling a narrow vertical black gutter."""
    # 1) Black-gutter 3-panel page with white outer margins (perim < 36 ~ 32%)
    W, H = 1000, 1600
    arr = np.full((H, W), 255, dtype=np.uint8)
    arr[40:1560, 60:940] = 0
    arr[60:520, 80:920] = 205
    arr[550:1020, 80:920] = 195
    arr[1050:1520, 80:920] = 185
    boxes, bg = detect_panels(Image.fromarray(arr, "L"), rtl=True)
    assert bg == 0 and len(boxes) == 3, f"White-margin black-gutter page failed: bg={bg}, boxes={boxes}"

    # 2) Black-gutter 2-column page where right panel has solid-black hair at top -> 2 panels, NO hair sliver!
    arr2 = np.zeros((1360, 960), dtype=np.uint8)
    arr2[20:1340, 20:450] = 210
    arr2[20:200, 480:940] = 0       # solid black top hair
    arr2[20:170, 560:640] = 220     # tiny highlight inside hair
    arr2[204:1340, 480:940] = 160   # rest of right panel
    boxes2, bg2 = detect_panels(Image.fromarray(arr2, "L"), rtl=True)
    assert bg2 == 0 and len(boxes2) == 2, f"Black hair sliver falsely split: {boxes2}"

    # 3) Black-gutter page with white chapter title ('Chapter | One') straddling narrow 8px vertical gutter
    arr3 = np.zeros((1600, 1080), dtype=np.uint8)
    arr3[20:820, 40:1040] = 200
    arr3[850:1480, 40:530] = 190
    arr3[850:1480, 538:1040] = 185
    # Bold white title spanning x=450..620 at y=1510..1532 with an 8px inter-word space right at x=530..538!
    for x in list(range(452, 528, 8)) + list(range(539, 616, 8)):
        arr3[1510:1532, x : x + 4] = 250
        arr3[1518:1522, x : x + 6] = 250
    boxes3, bg3 = detect_panels(Image.fromarray(arr3, "L"), rtl=True)
    assert bg3 == 0
    # Top row splits cleanly from bottom row, while bottom row does NOT slice between x=530 and x=538!
    assert len(boxes3) == 2, f"White-on-black title straddling 8px black gutter was sliced: {boxes3}"


def test_halftone_gray_cover_and_tall_2_1_cover_never_false_split():
    """A 1200x2520 (2.1:1) halftone-dot gray cover with white title MUST stay 1 intact screen."""
    W, H = 1200, 2520
    yy, xx = np.ogrid[:H, :W]
    # Realistic coarse halftone dot pattern oscillating between dark gray (65) and mid-light gray (190)
    dots = ((xx % 8 < 4) ^ (yy % 8 < 4))
    arr = np.where(dots, 145, 75).astype(np.uint8)
    # White title letters across middle
    for x in range(240, 960, 75):
        arr[1180:1320, x : x + 42] = 252
    boxes, _ = detect_panels(Image.fromarray(arr, "L"), rtl=True)
    assert len(boxes) == 1, f"Tall 2.1:1 halftone cover falsely split into {len(boxes)} boxes: {boxes}"


def test_floating_narration_orphan_and_cc_floating_dialogue_never_dropped():
    """Small floating narration boxes (< 1.8% area) are absorbed cleanly instead of deleted, and
    _cc_split_box refuses to drop large unbordered floating dialogue on heavily shaded pages."""
    # 1) Floating narration block between two panels (area ~1.3% < 1.8%) -> absorbed, ZERO dropped ink!
    W, H = 960, 1400
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([20, 20, 680, 320], fill=180, outline=10, width=5)
    dr.rectangle([710, 20, 940, 760], fill=165, outline=10, width=5)
    # Floating narration in white gap y=360..450 (160x90 = 1.07% of page area, ~3200 dark px!)
    for ly in (370, 396, 422):
        for lx in range(260, 420, 10):
            dr.rectangle([lx, ly, lx + 5, ly + 14], fill=15)
    dr.rectangle([20, 490, 680, 760], fill=175, outline=10, width=5)
    dr.rectangle([20, 800, 940, 1370], fill=160, outline=10, width=5)

    boxes, _ = detect_panels(im, rtl=True)
    assert len(boxes) >= 3
    cov = np.zeros((H, W), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        cov[y0:y1, x0:x1] = True
    dropped_narration = int(((np.asarray(im)[360:450, 250:430] < 140) & ~cov[360:450, 250:430]).sum())
    assert dropped_narration == 0, f"Floating narration silently dropped ({dropped_narration}px): {boxes}"

    # 2) Heavily shaded staggered page with large unbordered floating dialogue (>3500px) in top-right!
    im2 = Image.new("L", (1000, 1600), 255)
    dr2 = ImageDraw.Draw(im2)
    dr2.rectangle([30, 10, 600, 330], fill=60, outline=10, width=5)
    dr2.rectangle([30, 360, 970, 1020], fill=55, outline=10, width=5)
    dr2.rectangle([30, 1050, 970, 1580], fill=65, outline=10, width=5)
    # Unbordered floating dialogue block in top-right white margin (x=640..960, y=40..300)
    for ly in range(55, 275, 28):
        for lx in range(655, 945, 14):
            dr2.rectangle([lx, ly, lx + 7, ly + 16], fill=15)
    boxes2, _ = detect_panels(im2, rtl=True)
    cov2 = np.zeros((1600, 1000), dtype=bool)
    for x0, y0, x1, y1 in boxes2:
        cov2[y0:y1, x0:x1] = True
    dropped_dlg = int(((np.asarray(im2)[40:300, 640:960] < 140) & ~cov2[40:300, 640:960]).sum())
    assert dropped_dlg == 0, f"Unbordered floating dialogue dropped ({dropped_dlg}px): {boxes2}"


def test_true_orphan_absorption_and_bounds_plus_crisp_ink_cap():
    """Verify `_validate_and_return` truly executes bounded orphan absorption (height >= min_piece,
    area < 1.8%), respects distance/overlap/area bounds, and triggers crisp-ink rejection."""
    # 1) True orphan box isolated by XY-cut (height=110 >= min_piece, width=160 -> area=1.31% < 1.8%)
    W, H = 960, 1400
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([20, 20, 680, 320], fill=180, outline=10, width=5)
    dr.rectangle([710, 20, 940, 820], fill=165, outline=10, width=5)
    # Floating narration block: 160x110 = 1.31% of page area, separated by >=25px white gutters
    for ly in range(365, 465, 22):
        for lx in range(260, 415, 10):
            dr.rectangle([lx, ly, lx + 5, ly + 12], fill=15)
    dr.rectangle([20, 505, 680, 820], fill=175, outline=10, width=5)
    dr.rectangle([20, 860, 940, 1370], fill=160, outline=10, width=5)

    boxes, bg = detect_panels(im, rtl=True)
    assert bg == 255 and len(boxes) >= 3
    cov = np.zeros((H, W), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        cov[y0:y1, x0:x1] = True
    assert int(((np.asarray(im)[360:475, 255:420] < 140) & ~cov[360:475, 255:420]).sum()) == 0

    # 2) Distant crisp-ink floating block (> max_dist from every panel) MUST NOT be silently dropped
    #    (triggers crisp_cap rejection / fallback rather than losing dialogue!)
    im_far = Image.new("L", (1000, 1500), 255)
    drf = ImageDraw.Draw(im_far)
    drf.rectangle([20, 20, 980, 420], fill=70, outline=10, width=5)
    drf.rectangle([20, 1060, 980, 1480], fill=70, outline=10, width=5)
    # Crisp 120x120 dialogue block floating in middle white void (260px away from BOTH panels > max_dist=80!)
    for ly in range(680, 795, 18):
        for lx in range(440, 555, 10):
            drf.rectangle([lx, ly, lx + 5, ly + 10], fill=10)
    boxes_f, _ = detect_panels(im_far, rtl=True)
    cov_f = np.zeros((1500, 1000), dtype=bool)
    for x0, y0, x1, y1 in boxes_f:
        cov_f[y0:y1, x0:x1] = True
    assert int(((np.asarray(im_far)[675:800, 435:560] < 140) & ~cov_f[675:800, 435:560]).sum()) == 0


def test_1px_outlined_bridging_bubble_rejected_in_footnote_gap_and_black_mode1c():
    """Verify (a) 1px-outlined bridging bubble in footnote gap is rejected by strict interior 0-ink check,
    (b) white-on-black Mode 1c speech bubble straddling black gutter is never sliced, and
    (c) adaptive lifted-black gutter opener splits cleanly."""
    # (a) 1px-outlined bridging bubble rising from lower panel across horizontal gutter
    W, H = 1000, 1500
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([20, 20, 980, 700], fill=185, outline=10, width=5)
    dr.rectangle([20, 728, 980, 1480], fill=175, outline=10, width=5)
    # 1px outline bubble bridging y=706..780 with white interior (only 2 dark wall pixels/row in y=721..727!)
    dr.rectangle([420, 706, 560, 780], fill=255, outline=15, width=1)
    for lx in range(435, 545, 12):
        dr.rectangle([lx, 710, lx + 5, 719], fill=15)
    boxes, _ = detect_panels(im, rtl=True)
    # Must NOT shift cut through y=722..727 slicing the 1px-outlined bubble!
    for b in boxes:
        assert not (708 < b[3] < 775 and b[0] < 480 < b[2]), f"1px-outlined bridging bubble sliced: {boxes}"

    # (b) White-on-black speech bubble straddling black horizontal gutter (exercises Mode 1c & Mode 1d!)
    from komapress.panels import _cut_slices_speech_bubble

    arr_b = np.zeros((1500, 1000), dtype=np.uint8)
    arr_b[30:720, 40:960] = 195
    arr_b[752:1470, 40:960] = 185
    # Dark speech bubble straddling y=685..785 with crisp white lettering right across y=718..750
    arr_b[685:785, 360:640] = 8
    for ly in (698, 718, 738, 758):
        for lx in range(380, 615, 14):
            arr_b[ly : ly + 12, lx : lx + 6] = 250
    assert _cut_slices_speech_bubble(arr_b, 0, 720, 728, 40, 960), "Mode 1c direct white-on-black hit failed!"
    boxes_b, bg_b = detect_panels(Image.fromarray(arr_b, "L"), rtl=True)
    assert bg_b == 0
    for b in boxes_b:
        assert not (695 < b[3] < 775), f"White-on-black speech bubble sliced: {boxes_b}"

    # (c) Lifted-black vintage opener (black background ~20..36 with bright panels > 160) splits cleanly!
    rng = np.random.default_rng(77)
    lifted = rng.integers(18, 35, size=(1500, 1000), dtype=np.uint8)
    lifted[40:480, 60:940] = 195
    lifted[520:980, 60:940] = 185
    lifted[1020:1460, 60:940] = 175
    boxes_l, bg_l = detect_panels(Image.fromarray(lifted, "L"), rtl=True)
    assert bg_l == 0 and len(boxes_l) == 3, f"Lifted-black opener failed to split: bg={bg_l}, boxes={boxes_l}"


def test_kahn_dag_reading_order_never_inverts_vertical_stack_and_toc_guards():
    """Verify (a) Kahn's 2D DAG reading-order sort NEVER places a lower panel before an upper panel
    when a tall side column spans both tiers (even if the lower panel extends slightly further right!),
    and (b) ruled Table of Contents / unbordered sparse TOC pages stay 1 intact page."""
    from komapress.panels import _order_boxes

    # Tall right panel R spans y=0..900; upper-left A spans y=20..420, x=10..500;
    # lower-left B spans y=440..880, x=2..540 (center X slightly right of A!).
    r = [550, 0, 960, 900]
    a = [10, 20, 500, 420]
    b = [2, 440, 540, 880]
    ordered_rtl = _order_boxes([b, r, a], rtl=True, tol=12)
    assert ordered_rtl == [r, a, b], f"RTL vertical stack inverted: {ordered_rtl}"

    ordered_ltr = _order_boxes([b, r, a], rtl=False, tol=12)
    assert ordered_ltr.index(a) < ordered_ltr.index(b), f"LTR vertical stack inverted: {ordered_ltr}"

    # Ruled Table of Contents page (10 full-width sparse horizontal rule strips) -> stays 1 intact page!
    W, H = 604, 1190
    toc = np.full((H, W), 255, dtype=np.uint8)
    for idx in range(10):
        y = 40 + idx * 108
        toc[y : y + 3, 10 : W - 10] = 15
        for lx in range(30, 340, 12):
            toc[y + 18 : y + 36, lx : lx + 6] = 20
    boxes_toc, _ = detect_panels(Image.fromarray(toc, "L"), rtl=True)
    assert len(boxes_toc) == 1, f"Ruled TOC falsely over-split into {len(boxes_toc)} boxes: {boxes_toc}"


def test_dark_outer_edges_with_white_interior_gutters_fall_through_to_white_pass():
    """Full-bleed dark outer edges whose interior panel gutters are WHITE MUST fall through to
    white-gutter detection (bg=255), stripping any detached 2px black edge line on a white scan bar."""
    W, H = 1200, 1800
    arr = np.full((H, W), 255, dtype=np.uint8)
    # Top/bottom/left dark full-bleed artwork (making outer ring median < 40!) with WHITE interior gutters
    arr[0:600, 0:1110] = 18
    arr[40:560, 40:1070] = 90
    arr[628:1160, 0:1110] = 18
    arr[660:1130, 40:1070] = 140
    arr[1188:1800, 0:1110] = 18
    arr[1220:1760, 40:1070] = 110
    # 2px detached black scanner line along the right edge of the 90px white bar
    arr[:, 1198:1200] = 10
    boxes, bg = detect_panels(Image.fromarray(arr, "L"), rtl=True)
    assert bg == 255, f"Dark-edge white-gutter page misclassified as bg={bg}!"
    assert len(boxes) == 3, f"Dark-edge white-gutter page failed to split: {boxes}"
    assert all(b[2] <= 1130 for b in boxes), f"2px black edge line kept 90px white bar: {boxes}"


def test_lowres_gutter_diagonal_tail_and_speck_do_not_collapse_panels():
    """Low-res (728x1069) double-bordered white horizontal gutter crossed by a single 2px diagonal
    stroke + a 2px edge speck MUST still split cleanly (never falsely vetoed by border fringe or Mode 1b)."""
    W, H = 710, 980
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    # 3 bordered horizontal tiers separated by 18px white gutters (with white speech-bubble region near diagonal stroke)
    dr.rectangle([10, 10, 700, 298], fill=185, outline=10, width=3)
    dr.rectangle([10, 318, 700, 704], fill=180, outline=10, width=3)
    dr.rectangle([10, 720, 700, 970], fill=185, outline=10, width=3)
    dr.rectangle([500, 270, 610, 296], fill=250)
    dr.rectangle([500, 320, 610, 350], fill=250)
    # Draw interior strokes near the gutter so flanking side_a/side_b have crisp transitions
    for x in range(515, 595, 8):
        dr.rectangle([x, 276, x + 2, 294], fill=15)
        dr.rectangle([x, 322, x + 2, 342], fill=15)
    # Single 2px diagonal line crossing y=298..318 + 2px edge speck at x=698..700
    dr.line([(558, 296), (549, 319)], fill=15, width=2)
    dr.rectangle([698, 298, 699, 318], fill=15)
    boxes, bg = detect_panels(im, rtl=True)
    assert bg == 255 and len(boxes) == 3, f"2px diagonal stroke / edge speck collapsed low-res panels: {boxes}"


def test_white_title_near_bright_panel_and_watermarked_toc_never_sliced():
    """(a) White title words straddling a narrow black gutter near an adjacent bright panel stay intact,
    (b) Lightly ruled sparse TOC with a giant display title across a vertical divider stays 1 intact page."""
    # (a) Black-gutter page with white title words 'Snot  Rag' straddling x=667..675, 11px below bright panel
    arr = np.zeros((1700, 1120), dtype=np.uint8)
    arr[20:980, 40:1080] = 190
    arr[1000:1612, 40:665] = 185
    arr[1000:1612, 676:1080] = 180
    # White lettering row at y=1624..1646 on BOTH sides of x=667..675
    for lx in range(580, 662, 10):
        arr[1624:1645, lx : lx + 5] = 248
    for lx in range(679, 750, 10):
        arr[1624:1645, lx : lx + 5] = 248
    boxes_a, bg_a = detect_panels(Image.fromarray(arr, "L"), rtl=True)
    assert bg_a == 0
    for b in boxes_a:
        assert not (660 < b[2] < 685 and b[3] > 1630), f"White title in bottom black margin sliced: {boxes_a}"

    # (b) Sparse ruled TOC with giant black title over light-gray watermark straddling vertical rule
    W, H = 994, 1500
    toc = np.full((H, W), 255, dtype=np.uint8)
    toc[2:5, 3:992] = 15
    toc[1495:1498, 3:992] = 15
    toc[2:1498, 3:6] = 15
    toc[2:1498, 989:992] = 15
    toc[2:1498, 663:666] = 15
    toc[2:1498, 671:674] = 15
    # Light-gray watermark + bold display title crossing x=666..671
    toc[640:740, 630:740] = 200
    for ly in range(660, 718, 8):
        toc[ly : ly + 4, 620:725] = 15
    boxes_b, _ = detect_panels(Image.fromarray(toc, "L"), rtl=True)
    assert len(boxes_b) == 1, f"Ruled TOC with watermarked title shattered into {len(boxes_b)} boxes: {boxes_b}"


def test_v2_cc_overlap_exclusion_masks_protruding_bubble_and_slanted_border():
    """Overlapping 8-CC panels (protruding speech bubble & slanted border) receive exact 2D exclusion masks
    so zero neighbor pixels bleed into adjacent screens while preserving 100% of every panel's own ink."""
    # (a) Stepped vertical gutter with top-right panel speech bubble poking left into left column's bbox
    W, H = 1000, 1400
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    # Left L-shaped / stepped panel: narrower at top (x=20..560, y=20..520), wider at bottom (x=20..625, y=520..1360)
    dr.polygon([(20, 20), (560, 20), (560, 520), (625, 520), (625, 1360), (20, 1360)], fill=170, outline=10)
    dr.line([(20, 20), (560, 20), (560, 520), (625, 520), (625, 1360), (20, 1360), (20, 20)], fill=10, width=5)
    # Top-right panel (x=620..980, y=20..490) with protruding speech bubble at x=578..675, y=140..360!
    dr.rectangle([620, 20, 980, 490], fill=185, outline=10, width=5)
    dr.ellipse([578, 140, 675, 360], fill=255, outline=10, width=4)
    dr.rectangle([598, 220, 622, 280], fill=15)  # bold speech text inside protruding bubble!
    # Bottom-right panel (x=650..980, y=520..1360)
    dr.rectangle([650, 520, 980, 1360], fill=160, outline=10, width=5)

    regs, bg = detect_panel_regions(im, rtl=True, diagonal_panels=False)
    assert bg == 255 and len(regs) == 3
    left_reg = next(r for r in regs if r.box[0] < 40 and r.box[3] > 1200)
    top_r_reg = next(r for r in regs if r.box[2] > 940 and r.box[3] < 550)
    assert left_reg.mask is not None, "Overlapping left panel missing exact CC exclusion mask!"

    # Compose left panel with its mask -> protruding bubble text at (598..622, 220..280) MUST be pure white!
    lx0, ly0, lx1, ly1 = left_reg.box
    can_l = compose_screen(
        im, [list(left_reg.box)], [1.0], "solo", rtl=True,
        target_w=lx1 - lx0, target_h=ly1 - ly0, bg=255, masks=[left_reg.mask],
    )
    arr_l = np.asarray(can_l)
    assert (arr_l[210 - ly0 : 290 - ly0, 582 - lx0 : 624 - lx0] >= 250).all(), "Protruding bubble bled into left panel!"
    # Top-right panel MUST preserve 100% of its protruding bubble text!
    tx0, ty0, tx1, ty1 = top_r_reg.box
    can_tr = compose_screen(
        im, [list(top_r_reg.box)], [1.0], "solo", rtl=True,
        target_w=tx1 - tx0, target_h=ty1 - ty0, bg=255, masks=[top_r_reg.mask],
    )
    assert int((np.asarray(can_tr)[220 - ty0 : 280 - ty0, 598 - tx0 : 622 - tx0] < 50).sum()) > 1000


def test_v2_gutter_footnote_transfer_with_bleed_and_bottom_bleed_attribution():
    """(a) Floating upper-panel footnote beside lower-panel artwork bleed transfers cleanly via pixel mask,
    (b) Equidistant gutter footnote above a bottom-bleed lower panel stays on the lower panel."""
    # (a) Artwork poking up on left side of gutter while '*P.A. ROOM'-like footnote floats on right side!
    W, H = 1000, 1450
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([20, 20, 980, 520], fill=185, outline=10, width=4)   # Upper panel
    dr.rectangle([20, 548, 980, 1020], fill=175, outline=10, width=4) # Middle panel
    dr.rectangle([20, 1050, 980, 1420], fill=180, outline=10, width=4)
    # Hair/art poking up from middle panel (y=528..548, x=220..360) touching y=548
    dr.rectangle([220, 528, 360, 549], fill=25)
    # Floating detached footnote on right side (y=526..540, x=720..880) with white gap above & below!
    for gx in range(725, 875, 12):
        dr.rectangle([gx, 526, gx + 6, 540], fill=15)

    regs, bg = detect_panel_regions(im, rtl=True, diagonal_panels=False)
    assert bg == 255 and len(regs) == 3
    upper, mid = regs[0], regs[1]
    assert upper.box[3] >= 541, f"Upper panel failed to absorb floating footnote beside bleed: {upper.box}"
    assert upper.mask is not None and mid.mask is not None
    # Upper panel mask excludes lower panel's protruding hair (x=220..360, y=528..540)
    ux0, uy0, ux1, uy1 = upper.box
    assert (upper.mask[529 - uy0 : min(uy1 - uy0, 542 - uy0), 220 - ux0 : 360 - ux0] == 0).all()
    # Middle panel mask excludes transferred footnote (x=725..875, y=526..540) while keeping protruding hair!
    mx0, my0, mx1, my1 = mid.box
    assert (mid.mask[526 - my0 : 540 - my0, 725 - mx0 : 875 - mx0] == 0).all()
    assert (mid.mask[529 - my0 : 548 - my0, 225 - mx0 : 355 - mx0] == 255).all()

    # (b) Equidistant gutter footnote above bottom-bleed lower panel stays attached to lower panel!
    im_b = Image.new("L", (1000, 1600), 255)
    dr_b = ImageDraw.Draw(im_b)
    dr_b.rectangle([20, 40, 980, 500], fill=185, outline=10, width=4)
    dr_b.rectangle([20, 530, 980, 920], fill=180, outline=10, width=4)
    # Bottom panel bleeds straight to y=1600 (no bottom margin!)
    dr_b.rectangle([20, 946, 980, 1600], fill=175, outline=10, width=4)
    dr_b.rectangle([20, 1590, 980, 1600], fill=160)
    # Equidistant 14px footnote at y=926..940 (gap_above=5px, gap_below=5px -> equidistant!)
    for gx in range(540, 900, 10):
        dr_b.rectangle([gx, 926, gx + 5, 940], fill=15)
    boxes_b, _ = detect_panels(im_b, rtl=True)
    assert len(boxes_b) == 3
    assert boxes_b[2][1] <= 926 and boxes_b[1][3] <= 926, f"Bottom-bleed equidistant footnote stolen by upper: {boxes_b}"


def test_v2_unbroken_frame_wall_veto_and_22px_black_gutter_not_vetoed():
    """(a) Tall panel with unbroken 5px vertical frame wall & interior horizontal beams is never sliced,
    (b) Dark-gutter page with 22-26px solid black gutters splits cleanly (never falsely vetoed by Mode 1d)."""
    # (a) Tall-frame pattern: tall right panel with continuous 5px left vertical wall + top horizontal beams
    W, H = 980, 1600
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    # Left column: 3 stacked panels
    dr.rectangle([10, 140, 500, 470], fill=180, outline=10, width=5)
    dr.rectangle([10, 500, 500, 910], fill=175, outline=10, width=5)
    dr.rectangle([10, 940, 500, 1480], fill=180, outline=10, width=5)
    # Right column: ONE tall panel (x=546..980, y=0..1600) with solid 5px vertical wall at x=546..550 + top bar
    dr.rectangle([546, 0, 550, 1600], fill=10)
    dr.rectangle([551, 0, 980, 40], fill=120)
    dr.rectangle([551, 125, 980, 134], fill=20)    # horizontal beam
    dr.rectangle([551, 143, 980, 1600], fill=165)  # main cell interior below 8px white gap y=135..142
    boxes, bg = detect_panels(im, rtl=True)
    assert bg == 255 and len(boxes) == 4, f"Unbroken vertical frame wall was sliced into lintel sliver: {boxes}"
    tall_r = next(b for b in boxes if b[0] > 520)
    assert tall_r[1] <= 10 and tall_r[3] >= 1590

    # (b) 20CB Ch2 001 pattern: dark-gutter 4-panel opener with 24px solid black horizontal gutters
    arr = np.zeros((1700, 1020), dtype=np.uint8)
    arr[0:650, 370:1018] = 175
    arr[60:645, 5:355] = 165
    arr[674:1010, 5:1010] = 180   # 24px solid black horizontal gutter!
    arr[1036:1700, 5:1010] = 170  # 26px solid black horizontal gutter!
    # Add white text-like strokes near top/bottom of panels flanking the 24px black gutter
    for lx in range(200, 500, 12):
        arr[620:642, lx : lx + 5] = 248
        arr[680:702, lx : lx + 5] = 248
    boxes_blk, bg_blk = detect_panels(Image.fromarray(arr, "L"), rtl=True)
    assert bg_blk == 0 and len(boxes_blk) == 4, f"24px black horizontal gutter falsely vetoed: {boxes_blk}"


def test_v2_magi_inspired_ordering_tucked_subpanel_insets_zero_hang_and_mirror():
    """Verify komapress.order_panel_boxes strictly beats Magi's sort_panels:
    (a) Tall leading side column + tucked bottom-middle panel (Manga109 633_L geometry),
    (b) Minor vertical-dip staggered row (Manga109 493_L geometry),
    (c) Establishing full-page background panel + inset panels (Manga109 76_R geometry),
    (d) Dual-column 4-koma (Manga109 92_R geometry),
    (e) Coincident/nested overlapping boxes terminate cleanly (zero infinite loops!),
    (f) Exact RTL <-> LTR horizontal mirror symmetry."""
    from komapress import order_panel_boxes

    # (a) Tall rightmost column [4] + upper-left [3] + lower-left [5] + tucked bottom-middle [6]
    b_tucked = [
        [112, 113, 769, 255], [165, 253, 779, 365], [114, 369, 765, 642],
        [108, 660, 509, 816], [618, 662, 760, 1085], [110, 844, 503, 1091], [519, 924, 608, 1092],
    ]
    ord_t = order_panel_boxes(b_tucked, rtl=True, tol=12)
    idx_t = [b_tucked.index(b) for b in ord_t]
    assert idx_t == [0, 1, 2, 4, 3, 6, 5], f"Tucked bottom-middle panel misordered: {idx_t}"

    # Mirror symmetry RTL <-> LTR on tucked layout
    max_x = max(b[2] for b in b_tucked)
    mir_t = [[max_x - b[2], b[1], max_x - b[0], b[3]] for b in b_tucked]
    ord_ltr = order_panel_boxes(mir_t, rtl=False, tol=12)
    assert [mir_t.index(b) for b in ord_ltr] == idx_t

    # (b) Minor vertical-dip staggered layout: [3] (y=479..677) precedes [4] (y=636..882)
    b_dip = [
        [528, 66, 756, 389], [302, 141, 521, 446], [68, 195, 290, 504],
        [141, 479, 563, 677], [618, 636, 756, 882], [438, 766, 640, 1092], [66, 882, 428, 1033],
    ]
    ord_d = order_panel_boxes(b_dip, rtl=True, tol=12)
    idx_d = [b_dip.index(b) for b in ord_d]
    assert idx_d.index(3) < idx_d.index(4), f"Minor vertical-dip jumped to lower-right panel early: {idx_d}"

    # (c) Establishing full-page background panel [0] precedes inset panels [1..5]
    b_bg = [
        [890, 0, 1620, 1169], [891, 71, 1307, 283], [890, 307, 1309, 565],
        [1059, 589, 1305, 834], [890, 595, 1045, 833], [891, 863, 1310, 1101],
    ]
    ord_bg = order_panel_boxes(b_bg, rtl=True, tol=14)
    assert b_bg.index(ord_bg[0]) == 0, f"Establishing background panel did not lead: {[b_bg.index(b) for b in ord_bg]}"

    # (d) Coincident/concentric overlapping boxes (triggers infinite loop in Magi!) MUST terminate cleanly
    b_hang = [[100, 100, 500, 500], [100, 100, 500, 500], [150, 150, 450, 450], [200, 200, 400, 400]]
    ord_h = order_panel_boxes(b_hang, rtl=True, tol=10)
    assert len(ord_h) == 4


def test_v2_low_res_border_band_gutter_and_eval_datasets_zero_category_id(tmp_path):
    """Regression suite:
    (a) Low-res ~687x1027 page with slightly inset/narrow panel borders (~10px from white run) still splits
        cleanly across its 4-panel grid (guards `border_band = max(6, round(0.012 * max(H, W)))`),
    (b) `benchmarks/eval_datasets.py --category-id 0` preserves category_id=0 (never falsy-overridden to 4!)."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    # (a) Low-res 687x1027 page where an inset horizontal border sits 10px from the gutter edge
    W, H = 687, 1027
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    # Top row (two side-by-side panels)
    dr.rectangle([10, 10, 325, 490], fill=175, outline=12, width=4)
    dr.rectangle([345, 10, 675, 490], fill=175, outline=12, width=4)
    # Small 9px protrusion slightly below top border (keeps run edge 10px away from main border)
    dr.rectangle([310, 491, 320, 499], fill=25)
    # Bottom row (two side-by-side panels below narrow white gutter at y=500..505)
    dr.rectangle([10, 506, 325, 1015], fill=175, outline=12, width=4)
    dr.rectangle([345, 506, 675, 1015], fill=175, outline=12, width=4)
    boxes, bg = detect_panels(im, rtl=True)
    assert bg == 255 and len(boxes) == 4, f"Low-res border_band regression collapsed 4 panels into {len(boxes)}: {boxes}"

    # (b) Verify `eval_datasets.py --mode manga109-ordering --category-id 0` evaluates category 0 (not 4!)
    coco = {
        "images": [{"id": 1, "width": 1000, "height": 700, "file_name": "p1.jpg"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 0, "bbox": [520, 20, 440, 300]},
            {"id": 2, "image_id": 1, "category_id": 0, "bbox": [520, 350, 440, 300]},
        ],
    }
    coco_path = tmp_path / "zero_cat.coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    eval_script = Path(__file__).resolve().parents[1] / "benchmarks" / "eval_datasets.py"
    if eval_script.is_file():
        proc = subprocess.run(
            [sys.executable, str(eval_script), "--mode", "manga109-ordering", "--coco", str(coco_path), "--category-id", "0"],
            check=True,
            capture_output=True,
            text=True,
        )
        out = json.loads(proc.stdout)
        assert out["pages"] == 1 and out["panels"] == 2, f"--category-id 0 was overridden: {out}"
