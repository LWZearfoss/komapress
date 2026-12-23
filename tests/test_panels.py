"""Exhaustive synthetic panel-detection & topological reading-order torture tests."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from komapress.panels import _cc_split_box, _order_boxes, detect_panels, infer_canvas_bg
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
