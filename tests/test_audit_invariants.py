"""High-signal positive-trap, negative-control, and end-to-end invariant tests for komapress.audit."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from komapress import (
    EncoderConfig,
    PanelRegion,
    audit_image_bytes,
    decode_page_blob,
    render_canvas_to_page,
    stamp_progress_bar_on_page,
)
from komapress._audit_metrics import (
    measure_bubble_and_text_bisection,
    measure_detached_dropped_ink,
    measure_folio_audit,
    measure_overlap_and_conservation,
    measure_packing_geometry,
    measure_per_box_undersplit,
    measure_reading_order_and_symmetry,
    measure_rendered_screen_quality,
    measure_spread_seam_integrity,
)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _draw_fake_text_block(dr: ImageDraw.ImageDraw, x0: int, y0: int, cols: int = 4, rows: int = 3) -> None:
    """Draw compact dark glyph-like strokes (punctuation, stems, dots) on white background."""
    for r in range(rows):
        for c in range(cols):
            gx = x0 + c * 14
            gy = y0 + r * 18
            dr.rectangle([gx, gy, gx + 7, gy + 11], outline=15, width=2)
            # Crisp exclamation mark / dot micro-feature
            dr.rectangle([gx + 9, gy, gx + 10, gy + 7], fill=10)
            dr.rectangle([gx + 9, gy + 10, gx + 10, gy + 11], fill=10)


def _make_clean_4panel_page(w: int = 900, h: int = 1300) -> Image.Image:
    img = Image.new("L", (w, h), 255)
    dr = ImageDraw.Draw(img)
    panels = [
        (460, 40, 860, 610),
        (40, 40, 430, 610),
        (460, 650, 860, 1240),
        (40, 650, 430, 1240),
    ]
    for x0, y0, x1, y1 in panels:
        dr.rectangle([x0, y0, x1, y1], fill=215, outline=15, width=5)
        # Speech bubble with crisp dark glyphs inside
        bx0, by0 = x0 + 40, y0 + 40
        bx1, by1 = x0 + 210, y0 + 180
        dr.ellipse([bx0, by0, bx1, by1], fill=255, outline=15, width=3)
        _draw_fake_text_block(dr, bx0 + 36, by0 + 36, cols=5, rows=3)
    return img


# ---------------------------------------------------------------------------
# 1. Detached interior dropped ink (positive trap vs 1px frame hairline control)
# ---------------------------------------------------------------------------


def test_detached_dropped_ink_catches_footnote_and_ignores_1px_frame_hairline() -> None:
    img = Image.new("L", (800, 1200), 255)
    dr = ImageDraw.Draw(img)
    box = [60, 60, 740, 1100]
    dr.rectangle([box[0], box[1], box[2] - 1, box[3] - 1], outline=10, width=4)
    # 1px outer border hairline just above box top (like hand-drawn scan ink) -> MUST be ignored!
    dr.line([(65, 59), (300, 59)], fill=20, width=1)
    arr_clean = np.asarray(img, dtype=np.uint8)
    m_clean = measure_detached_dropped_ink(arr_clean, [box], bg_val=255)
    assert m_clean["raw_dropped_px"] > 50
    assert m_clean["detached_cc_count"] == 0
    assert m_clean["detached_px"] == 0

    # Now add a genuine detached footnote 30px below the panel -> MUST be caught!
    _draw_fake_text_block(dr, 120, 1130, cols=6, rows=1)
    arr_drop = np.asarray(img, dtype=np.uint8)
    m_drop = measure_detached_dropped_ink(arr_drop, [box], bg_val=255)
    assert m_drop["detached_cc_count"] >= 4
    assert m_drop["detached_px"] >= 80
    assert m_drop["detached_max_cc_px"] >= 15


# ---------------------------------------------------------------------------
# 2. Unmasked overlap / duplicate ink accounting (positive trap vs masked control)
# ---------------------------------------------------------------------------


def test_overlap_accounting_catches_unmasked_duplicate_and_passes_masked() -> None:
    img = Image.new("L", (800, 1000), 255)
    dr = ImageDraw.Draw(img)
    dr.rectangle([60, 60, 739, 939], outline=20, width=4)
    # Big dark figure inside overlapping band y=420..580
    dr.rectangle([200, 440, 600, 560], fill=30)
    arr = np.asarray(img, dtype=np.uint8)

    # Unmasked overlap -> duplicate ink MUST be caught!
    r1_unmasked = PanelRegion(box=(60, 60, 740, 580))
    r2_unmasked = PanelRegion(box=(60, 420, 740, 940))
    m_bad = measure_overlap_and_conservation(arr, [r1_unmasked, r2_unmasked], bg_val=255)
    assert m_bad["duplicate_ink_px"] > 10000
    assert m_bad["duplicate_ink_frac"] > 0.20

    # Properly masked partition -> 0 duplicate ink and ~100% ink conservation!
    mask1 = np.ones((520, 680), dtype=np.uint8) * 255
    mask1[360:, :] = 0  # exclude y >= 420 from r1
    r1_masked = PanelRegion(box=(60, 60, 740, 580), mask=mask1)
    m_good = measure_overlap_and_conservation(arr, [r1_masked, r2_unmasked], bg_val=255)
    assert m_good["duplicate_ink_px"] == 0
    assert m_good["ink_coverage_frac"] >= 0.99


# ---------------------------------------------------------------------------
# 3. Enclosed speech-bubble & text-CC bisection (positive trap vs clean diagonal)
# ---------------------------------------------------------------------------


def test_bubble_and_text_bisection_catches_sliced_bubble_and_ignores_clean_diagonal() -> None:
    # Positive trap: a single speech bubble sliced right down the middle by a bad vertical cut
    img = Image.new("L", (800, 800), 220)
    dr = ImageDraw.Draw(img)
    dr.ellipse([240, 220, 560, 520], fill=255, outline=10, width=4)
    _draw_fake_text_block(dr, 290, 290, cols=10, rows=4)
    arr = np.asarray(img, dtype=np.uint8)

    bad_regs = [PanelRegion(box=(0, 0, 400, 800)), PanelRegion(box=(400, 0, 800, 800))]
    m_bad = measure_bubble_and_text_bisection(arr, bad_regs)
    assert m_bad["bisected_bubbles"] >= 1 or m_bad["bisected_text_ccs"] >= 2

    # Clean diagonal split between two separate panels (with bubbles safely inside each half)
    img2 = Image.new("L", (800, 800), 255)
    dr2 = ImageDraw.Draw(img2)
    poly_r = [(440, 40), (760, 40), (760, 760), (360, 760)]
    poly_l = [(40, 40), (410, 40), (330, 760), (40, 760)]
    dr2.polygon(poly_r, fill=220, outline=10)
    dr2.polygon(poly_l, fill=220, outline=10)
    dr2.ellipse([520, 140, 720, 340], fill=255, outline=10, width=3)
    _draw_fake_text_block(dr2, 560, 200, cols=5, rows=3)
    dr2.ellipse([80, 400, 280, 600], fill=255, outline=10, width=3)
    _draw_fake_text_block(dr2, 120, 460, cols=5, rows=3)
    arr2 = np.asarray(img2, dtype=np.uint8)
    clean_regs = [
        PanelRegion(box=(360, 40, 760, 760), polygon=poly_r),
        PanelRegion(box=(40, 40, 410, 760), polygon=poly_l),
    ]
    m_good = measure_bubble_and_text_bisection(arr2, clean_regs)
    assert m_good["bisected_bubbles"] == 0
    assert m_good["bisected_text_ccs"] == 0


# ---------------------------------------------------------------------------
# 4. Per-box internal under-split detection (catches unsplit multi-panel strips)
# ---------------------------------------------------------------------------


def test_per_box_undersplit_catches_fused_3panel_strip() -> None:
    img = Image.new("L", (900, 1200), 255)
    dr = ImageDraw.Draw(img)
    # Top single panel
    dr.rectangle([40, 40, 860, 560], fill=180, outline=10, width=4)
    # Bottom row of 3 distinct panels separated by 20px white vertical gutters
    dr.rectangle([40, 600, 290, 1140], fill=180, outline=10, width=4)
    dr.rectangle([320, 600, 580, 1140], fill=180, outline=10, width=4)
    dr.rectangle([610, 600, 860, 1140], fill=180, outline=10, width=4)
    arr = np.asarray(img, dtype=np.uint8)

    # Fused bottom box -> MUST detect 2 unsplit vertical gutters inside that box!
    m_fused = measure_per_box_undersplit(arr, [[40, 40, 860, 560], [40, 600, 860, 1140]], bg_val=255)
    assert m_fused["box_unsplit_v_gutters"] == 2
    assert m_fused["worst_box_unsplit_gutters"] == 2

    # Properly split boxes -> 0 unsplit internal gutters!
    m_split = measure_per_box_undersplit(
        arr,
        [[40, 40, 860, 560], [610, 600, 860, 1140], [320, 600, 580, 1140], [40, 600, 290, 1140]],
        bg_val=255,
    )
    assert m_split["worst_box_unsplit_gutters"] == 0


# ---------------------------------------------------------------------------
# 5. Spread-seam integrity (false split across text vs missed clean gutter)
# ---------------------------------------------------------------------------


def test_spread_seam_integrity_catches_false_split_and_missed_gutter() -> None:
    # Case A: Double-page splash with text crossing x=800 that got falsely split
    splash = Image.new("L", (1600, 1100), 255)
    dr = ImageDraw.Draw(splash)
    dr.rectangle([40, 40, 1560, 1060], fill=210, outline=10, width=4)
    dr.ellipse([680, 350, 920, 650], fill=255, outline=10, width=3)
    # Draw dark glyphs directly straddling x=800
    for r in range(5):
        gy = 410 + r * 30
        dr.rectangle([792, gy, 809, gy + 14], outline=10, width=3)
    m_false = measure_spread_seam_integrity(np.asarray(splash, dtype=np.uint8), was_split=True, split_x=800)
    assert m_false["is_wide_spread"] is True
    assert m_false["spread_seam_bisected_text"] >= 3

    # Case B: Clean 2-page spread with wide white gutter at x=780..820 left unsplit
    spread = Image.new("L", (1600, 1100), 255)
    dr2 = ImageDraw.Draw(spread)
    dr2.rectangle([40, 40, 775, 1060], fill=180, outline=10, width=4)
    dr2.rectangle([825, 40, 1560, 1060], fill=180, outline=10, width=4)
    m_missed = measure_spread_seam_integrity(np.asarray(spread, dtype=np.uint8), was_split=False)
    assert m_missed["spread_missed_gutter"] is True


# ---------------------------------------------------------------------------
# 6. Reading-order inversion, packing scale disparity, and folio audit
# ---------------------------------------------------------------------------


def test_order_inversion_and_scale_disparity_and_folio_audit() -> None:
    # Swapped RTL row order -> caught!
    bad_order = [[40, 40, 420, 500], [460, 40, 860, 500]]
    m_ord = measure_reading_order_and_symmetry(bad_order, 900, 1200, rtl=True)
    assert m_ord["order_inversions"] == 1
    assert m_ord["mirror_symmetric"] is True

    # Packing disparity (2.5x zoom mismatch on one screen)
    screens = [([[0, 0, 500, 200], [0, 220, 200, 420]], [0.4, 1.0], "vstack")]
    m_pack = measure_packing_geometry(screens, 552, 768)
    assert m_pack["max_scale_disparity"] == pytest.approx(2.5, abs=0.01)
    assert m_pack["min_effective_scale"] == pytest.approx(0.4, abs=0.01)

    # Folio false-positive interior erasure trap vs surviving bottom folio trap
    raw = Image.new("L", (800, 1200), 255)
    dr = ImageDraw.Draw(raw)
    dr.rectangle([40, 40, 760, 1060], outline=15, width=4)
    dr.rectangle([380, 1135, 412, 1158], fill=20)  # isolated bottom folio behind moat
    raw_arr = np.asarray(raw, dtype=np.uint8)

    # If unpruned -> surviving_folio_suspect MUST be True
    m_surv = measure_folio_audit(raw_arr, raw_arr, raw_arr)
    assert m_surv["surviving_folio_suspect"] is True
    assert m_surv["folio_fp_risk"] is False

    # If something erased pixels in the middle of the page -> folio_fp_risk MUST be True
    bad_pruned = raw_arr.copy()
    bad_pruned[500:540, 300:340] = 255
    raw_with_mid = raw_arr.copy()
    raw_with_mid[500:540, 300:340] = 10
    m_fp = measure_folio_audit(raw_with_mid, bad_pruned, bad_pruned)
    assert m_fp["folio_fp_risk"] is True


# ---------------------------------------------------------------------------
# 7. Post-render 1-bit stroke survival, dither crush/washout, and footer checks
# ---------------------------------------------------------------------------


def test_rendered_screen_quality_catches_stroke_loss_washout_and_footer_collision() -> None:
    cfg = EncoderConfig(width=552, height=768, bit_depth=1, dither_mode="hybrid_ostro")
    canvas = Image.new("L", (552, 768), 255)
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([40, 40, 512, 700], fill=235, outline=10, width=4)
    dr.ellipse([100, 120, 450, 420], fill=255, outline=10, width=3)
    _draw_fake_text_block(dr, 150, 180, cols=10, rows=5)
    c_arr = np.asarray(canvas, dtype=np.uint8)

    # Real hybrid_ostro render -> high stroke survival, clean footer, zero washout/crush
    blob = render_canvas_to_page(canvas, cfg)
    rend = decode_page_blob(blob)
    stamped = decode_page_blob(
        stamp_progress_bar_on_page(blob, page_index=3, total_pages=20, chapter_starts=[0], bar_height=3, show_page_numbers=True)
    )
    m_good = measure_rendered_screen_quality(c_arr, rend, stamped, bg_val=255, footer_rows=16)
    assert m_good["stroke_survival_frac"] >= 0.90
    assert m_good["is_washed_out"] is False
    assert m_good["is_crushed"] is False
    assert m_good["footer_legible"] is True
    assert m_good["footer_collision_px"] == 0

    # Trap 1: Completely washed-out all-white output -> caught!
    washed = np.full_like(rend, 255)
    m_wash = measure_rendered_screen_quality(c_arr, washed, None, bg_val=255)
    assert m_wash["stroke_survival_frac"] == 0.0
    assert m_wash["is_washed_out"] is True

    # Trap 2: Crushed all-black output -> caught!
    crushed = np.zeros_like(rend)
    m_crush = measure_rendered_screen_quality(c_arr, crushed, None, bg_val=255)
    assert m_crush["is_crushed"] is True

    # Trap 3: High-contrast speech-bubble text colliding with bottom footer strip -> caught!
    full_bleed = Image.new("L", (552, 768), 255)
    fb_dr = ImageDraw.Draw(full_bleed)
    fb_dr.rectangle([0, 0, 551, 767], fill=255)
    _draw_fake_text_block(fb_dr, 490, 755, cols=4, rows=1)
    fb_blob = render_canvas_to_page(full_bleed, cfg)
    fb_rend = decode_page_blob(fb_blob)
    fb_stamped = decode_page_blob(
        stamp_progress_bar_on_page(fb_blob, page_index=5, total_pages=20, chapter_starts=[0], bar_height=3, show_page_numbers=True)
    )
    m_coll = measure_rendered_screen_quality(np.asarray(full_bleed, dtype=np.uint8), fb_rend, fb_stamped, bg_val=255)
    assert m_coll["footer_text_collision_px"] >= 15
    assert m_coll["footer_legible"] is True


# ---------------------------------------------------------------------------
# 8. End-to-end `audit_image_bytes` invariants across diverse synthetic manga
# ---------------------------------------------------------------------------


def test_end_to_end_audit_clean_across_diverse_synthetic_pages() -> None:
    cfg = EncoderConfig(
        width=552,
        height=768,
        bit_depth=1,
        rtl=True,
        layout_mode="smart_panels",
        dither_mode="hybrid_ostro",
        prune_page_numbers=True,
        diagonal_panels=True,
        skip_blank_pages=True,
        progress_bar=True,
        page_numbers=True,
    )

    # 1. Clean 4-panel dialogue page with crisp punctuation
    rep_4p = audit_image_bytes(_png_bytes(_make_clean_4panel_page()), cfg, label="4panel.png")
    assert len(rep_4p) == 1
    r = rep_4p[0]
    assert r.status == "ok"
    assert r.n_boxes == 4
    assert r.order_inversions == 0
    assert r.mirror_symmetric is True
    assert r.detached_px == 0
    assert r.duplicate_ink_px == 0
    assert r.bisected_bubbles == 0
    assert r.bisected_text_ccs == 0
    assert r.min_stroke_survival >= 0.88
    assert r.any_washed_out is False and r.any_crushed is False
    assert r.all_footers_legible is True
    assert r.defect_score == 0.0

    # 2. Dark-background 3-panel page
    dark = Image.new("L", (900, 1300), 10)
    dr = ImageDraw.Draw(dark)
    for y0, y1 in ((50, 420), (460, 840), (880, 1250)):
        dr.rectangle([50, y0, 850, y1], fill=200, outline=250, width=4)
        dr.ellipse([120, y0 + 40, 360, y0 + 220], fill=255, outline=15, width=3)
        _draw_fake_text_block(dr, 160, y0 + 80, cols=5, rows=3)
    rep_dark = audit_image_bytes(_png_bytes(dark), cfg, label="dark.png")
    assert len(rep_dark) == 1
    assert rep_dark[0].bg_val == 0
    assert rep_dark[0].order_inversions == 0
    assert rep_dark[0].detached_px == 0
    assert rep_dark[0].min_stroke_survival >= 0.88
    assert rep_dark[0].all_footers_legible is True

    # 3. Clean 2-page spread -> split cleanly into 2 halves with zero seam bisection
    spread = Image.new("L", (1800, 1300), 255)
    left_p = _make_clean_4panel_page(860, 1300)
    right_p = _make_clean_4panel_page(860, 1300)
    spread.paste(left_p, (0, 0))
    spread.paste(right_p, (940, 0))
    rep_sp = audit_image_bytes(_png_bytes(spread), cfg, label="spread.png")
    assert len(rep_sp) == 2
    for half in rep_sp:
        assert half.is_wide_spread is True
        assert half.spread_seam_bisected_text == 0
        assert half.spread_missed_gutter is False
        assert half.order_inversions == 0
        assert half.detached_px == 0

    # 4. Pure blank page -> skipped cleanly
    blank = Image.new("L", (900, 1300), 255)
    rep_blk = audit_image_bytes(_png_bytes(blank), cfg, label="blank.png")
    assert len(rep_blk) == 1
    assert rep_blk[0].status == "blank_pre"


def test_real_ch1_to_ch3_bug_regressions_edge_sliver_overhanging_bubble_and_footer() -> None:
    """High-signal regression tests encoding exact bugs caught during Ch 1-3 visual audit."""
    cfg = EncoderConfig(
        width=552,
        height=768,
        bit_depth=1,
        rtl=True,
        layout_mode="smart_panels",
        dither_mode="hybrid_ostro",
        prune_page_numbers=True,
        diagonal_panels=True,
        skip_blank_pages=True,
        progress_bar=True,
        page_numbers=True,
    )

    # Regression 1: 1px vertical scanner edge line at far right next to a full-bleed bottom panel
    # MUST NOT trap 100+px of empty right margin inside upper panels or shove them off-center!
    im_slv = Image.new("L", (1125, 1736), 255)
    dr = ImageDraw.Draw(im_slv)
    dr.rectangle([524, 40, 1014, 360], fill=215, outline=10, width=4)
    dr.rectangle([524, 390, 1014, 675], fill=215, outline=10, width=4)
    dr.rectangle([20, 40, 500, 675], fill=225, outline=10, width=4)
    dr.rectangle([20, 705, 1014, 1025], fill=215, outline=10, width=4)
    dr.rectangle([0, 1050, 1124, 1735], fill=140, outline=10, width=4)  # full-bleed bottom
    # 1px vertical gray scan line at x=1124 across the upper white margin
    dr.line([(1124, 0), (1124, 1040)], fill=150, width=1)
    rep_slv = audit_image_bytes(_png_bytes(im_slv), cfg, label="edge_sliver_bleed.png")
    assert len(rep_slv) == 1
    assert rep_slv[0].max_box_empty_margin_frac < 0.04
    assert rep_slv[0].max_center_offset_x < 0.04
    assert rep_slv[0].n_boxes >= 4

    # Regression 2: Overhanging speech bubble protruding into a vertical noisy gutter against
    # a solid continuous neighbor panel wall MUST stay intact (0 bisected text CCs)!
    im_ov = Image.new("L", (1100, 1600), 255)
    dr2 = ImageDraw.Draw(im_ov)
    # Panel #1 (right, solid left border at x=690..692)
    dr2.rectangle([690, 20, 1060, 640], fill=200, outline=10, width=4)
    # Panel #2 (left, right border at x=636 only in lower half; upper bubble overhangs to x=686!)
    dr2.rectangle([40, 100, 636, 640], fill=210, outline=10, width=4)
    dr2.ellipse([540, 80, 686, 250], fill=255, outline=10, width=3)
    _draw_fake_text_block(dr2, 575, 125, cols=7, rows=3)
    # Lower full-width panels
    dr2.rectangle([40, 675, 1060, 1100], fill=205, outline=10, width=4)
    dr2.rectangle([40, 1135, 1060, 1560], fill=205, outline=10, width=4)
    rep_ov = audit_image_bytes(_png_bytes(im_ov), cfg, label="overhanging_bubble.png")
    assert len(rep_ov) == 1
    assert rep_ov[0].bisected_bubbles == 0
    assert rep_ov[0].bisected_text_ccs == 0
    assert rep_ov[0].detached_px == 0

    # Regression 3: Bottom footnote text inside a full-height panel MUST NOT collide with
    # stamped progress bar or page numbers thanks to bottom footer reserve!
    im_fn = Image.new("L", (600, 900), 255)
    dr3 = ImageDraw.Draw(im_fn)
    dr3.rectangle([20, 20, 580, 840], fill=215, outline=10, width=4)
    _draw_fake_text_block(dr3, 210, 855, cols=8, rows=1)
    rep_fn = audit_image_bytes(_png_bytes(im_fn), cfg, label="bottom_footnote.png")
    assert len(rep_fn) == 1
    assert rep_fn[0].max_footer_text_collision_px == 0
    assert rep_fn[0].all_footers_legible is True


def test_worst_tail_sweep_regressions_pass3_veto_cc_orphans_and_protruding_bubble() -> None:
    """High-signal regressions from 106-chapter worst-tail corpus audit."""
    cfg = EncoderConfig(
        width=552,
        height=768,
        bit_depth=1,
        rtl=True,
        layout_mode="smart_panels",
        dither_mode="hybrid_ostro",
        prune_page_numbers=True,
        diagonal_panels=True,
        skip_blank_pages=True,
        progress_bar=True,
        page_numbers=True,
    )

    # 1) Pass-3 wide noisy gutter monotonicity: a tall speech bubble straddling a narrow horizontal
    #    gutter between two large panels MUST NOT be sliced by Pass 3 widening the gutter envelope!
    im_p3 = Image.new("L", (920, 1600), 255)
    dr = ImageDraw.Draw(im_p3)
    dr.rectangle([10, 10, 910, 950], fill=175, outline=10, width=4)
    dr.rectangle([10, 975, 910, 1590], fill=170, outline=10, width=4)
    # Tall enclosed white speech bubble bridging across y=950..975 with text lines above & below seam
    dr.ellipse([340, 880, 505, 1090], fill=255, outline=10, width=4)
    _draw_fake_text_block(dr, 378, 932, cols=6, rows=1)  # right inside wide Pass-3 envelope (y=932..944)
    _draw_fake_text_block(dr, 378, 976, cols=6, rows=2)  # directly below seam (y=976..1010)
    rep_p3 = audit_image_bytes(_png_bytes(im_p3), cfg, label="pass3_bridging_bubble.png")
    assert len(rep_p3) == 1
    assert rep_p3[0].bisected_bubbles == 0
    assert rep_p3[0].bisected_text_ccs == 0

    # 2) CC-split residual orphan absorption (even alongside slanted/overlapping panels):
    #    detached overhanging dialogue word + bottom-left footnote MUST stay attached (0 detached drop)
    im_cc = Image.new("L", (900, 1380), 255)
    dr2 = ImageDraw.Draw(im_cc)
    # Top full-width panel with overhanging speech text detached 8px past right border
    dr2.rectangle([20, 20, 810, 640], fill=190, outline=10, width=4)
    _draw_fake_text_block(dr2, 822, 160, cols=4, rows=2)
    # Interlocking lower panels (slanted seam forces 8-CC split) + bottom-left "*NOTE" footnote
    dr2.polygon([(20, 675), (305, 675), (340, 1340), (20, 1340)], fill=200, outline=10)
    dr2.polygon([(330, 675), (880, 675), (880, 995), (360, 995)], fill=195, outline=10)
    dr2.polygon([(365, 1015), (880, 1015), (880, 1340), (380, 1340)], fill=195, outline=10)
    _draw_fake_text_block(dr2, 24, 1352, cols=7, rows=1)  # detached footnote under left slanted panel
    rep_cc = audit_image_bytes(_png_bytes(im_cc), cfg, label="cc_split_orphans.png")
    assert len(rep_cc) == 1
    assert rep_cc[0].n_boxes >= 3
    assert rep_cc[0].detached_px == 0

    # 3) Protruding lower-panel speech bubble breaking L's top frame MUST NOT be stolen as an
    #    upper-panel gutter footnote by `reattribute_gutter_footnotes`!
    im_pb = Image.new("L", (800, 1140), 255)
    dr3 = ImageDraw.Draw(im_pb)
    dr3.rectangle([20, 20, 780, 440], fill=195, outline=10, width=4)
    dr3.rectangle([340, 465, 780, 752], fill=195, outline=10, width=4)
    dr3.rectangle([20, 465, 320, 752], fill=195, outline=10, width=4)
    dr3.rectangle([450, 776, 780, 1120], fill=200, outline=10, width=4)
    dr3.rectangle([20, 776, 430, 1120], fill=200, outline=10, width=4)
    # Protruding bubble from bottom-right panel opening UP across y=776 (breaking L's top border!)
    dr3.ellipse([580, 744, 772, 915], fill=255, outline=10, width=3)
    _draw_fake_text_block(dr3, 622, 756, cols=5, rows=1)  # top line inside gutter (y=756..768)
    _draw_fake_text_block(dr3, 612, 780, cols=6, rows=3)  # continuation right below y=776
    rep_pb = audit_image_bytes(_png_bytes(im_pb), cfg, label="protruding_lower_bubble.png")
    assert len(rep_pb) == 1
    assert rep_pb[0].bisected_bubbles == 0
    assert rep_pb[0].bisected_text_ccs == 0

    # 4) Prose/glossary page negative control: dense lines of text are NOT unsplit manga panels
    prose = Image.new("L", (900, 1300), 255)
    dr4 = ImageDraw.Draw(prose)
    for row_y in range(80, 1200, 38):
        dr4.rectangle([80, row_y, 820, row_y + 12], fill=30)
    m_prose = measure_per_box_undersplit(np.asarray(prose, dtype=np.uint8), [[0, 0, 900, 1300]], bg_val=255)
    assert m_prose["worst_box_unsplit_gutters"] == 0


def test_judge_v210_edge_cases_landscape_audit_dust_orphans_sliver_and_double_overhang() -> None:
    """Regressions for all Cold-Context Judge findings on v2.1.0."""
    from komapress._veto import choose_noisy_gutter_seam, trim_box_detached_edge_slivers
    from komapress.panels import detect_panels

    # 1) audit_image_bytes on landscape_halves (1-bit & 2-bit, cw & ccw) must never crash & check footer cleanly
    page_bytes = _png_bytes(_make_clean_4panel_page())
    for bd in (1, 2):
        for rot in ("cw", "ccw"):
            lcfg = EncoderConfig(
                width=552, height=768, bit_depth=bd, layout_mode="landscape_halves",
                landscape_rotation=rot, progress_bar=True, page_numbers=True,
            )
            reps = audit_image_bytes(page_bytes, lcfg, label=f"land_{bd}_{rot}.png")
            assert len(reps) == 1 and reps[0].status == "ok"
            assert reps[0].n_screens == 2
            assert reps[0].all_footers_legible is True

    # 2) trim_box_detached_edge_slivers must NOT drop interior floating punctuation OR open-top panel frames,
    #    and MUST scale continuously to 2.5x DPI (7px outer scanner hairline at 2000x3000)
    im_excl = Image.new("L", (900, 1300), 255)
    de = ImageDraw.Draw(im_excl)
    de.rectangle([40, 40, 860, 610], fill=200, outline=10, width=4)
    de.rectangle([140, 650, 860, 1240], fill=200, outline=10, width=4)
    de.rectangle([40, 740, 43, 795], fill=10)  # interior floating "!" stem
    de.rectangle([40, 805, 43, 812], fill=10)  # interior floating "!" dot
    boxes_e, _ = detect_panels(im_excl, rtl=True)
    assert any(b[0] <= 42 and b[1] <= 740 and b[3] >= 810 for b in boxes_e), f"Dropped floating '!': {boxes_e}"

    # Open-top panel with crisp dark 2px top border at y=0..2 -> MUST NOT strip its frame!
    arr_ot = np.full((600, 300), 255, dtype=np.uint8)
    arr_ot[:2, :] = 10
    arr_ot[260:, 20:280] = 100
    c_ot = (arr_ot < 212).astype(np.uint8)
    assert trim_box_detached_edge_slivers(arr_ot, c_ot, [0, 0, 300, 600]) == [0, 0, 300, 600]

    # 2.5x DPI (2000x3000) faint 7px outer scanner hairline at right edge -> MUST trim!
    arr_hi = np.full((3000, 2000), 255, dtype=np.uint8)
    arr_hi[100:2900, 100:1600] = 80
    arr_hi[100:2900, 1993:2000] = 150
    c_hi = (arr_hi < 212).astype(np.uint8)
    trimmed_hi = trim_box_detached_edge_slivers(arr_hi, c_hi, [0, 0, 2000, 3000])
    assert trimmed_hi[2] <= 1605, f"Failed 2.5x DPI sliver trim: {trimmed_hi}"

    # Ultra-tall webtoon (600x20000): slv must NOT blow up to 48px or emit empty-slice warnings!
    arr_wt = np.full((20000, 600), 255, dtype=np.uint8)
    arr_wt[100:500, 0:44] = 150  # 44px left-edge speech bubble
    arr_wt[100:500, 140:580] = 80
    c_wt = (arr_wt < 212).astype(np.uint8)
    assert trim_box_detached_edge_slivers(arr_wt, c_wt, [0, 100, 600, 500]) == [0, 100, 600, 500]
    assert trim_box_detached_edge_slivers(arr_wt, c_wt, [0, 100, 40, 600]) == [0, 100, 40, 600]

    # 3) CC-split dust specks in white margins must NOT poison orphan absorption
    im_dust = Image.new("L", (900, 1380), 255)
    dd = ImageDraw.Draw(im_dust)
    dd.rectangle([20, 20, 810, 640], fill=190, outline=10, width=4)
    _draw_fake_text_block(dd, 822, 160, cols=4, rows=2)
    dd.polygon([(20, 675), (305, 675), (340, 1340), (20, 1340)], fill=200, outline=10)
    dd.polygon([(330, 675), (880, 675), (880, 995), (360, 995)], fill=195, outline=10)
    dd.polygon([(365, 1015), (880, 1015), (880, 1340), (380, 1340)], fill=195, outline=10)
    _draw_fake_text_block(dd, 24, 1352, cols=7, rows=1)
    for k in range(12):
        dd.rectangle([380 + k * 35, 1365, 382 + k * 35, 1366], fill=20)  # 12 tiny dust specks
    rep_dust = audit_image_bytes(
        _png_bytes(im_dust),
        EncoderConfig(width=552, height=768, bit_depth=1, rtl=True, progress_bar=True, page_numbers=True),
        label="dust_cc.png",
    )
    assert rep_dust[0].detached_px == 0

    # 4) choose_noisy_gutter_seam must NOT snap to `e` when a second cluster overhangs from `e`!
    dk = np.zeros((200, 400), dtype=np.uint8)
    # Cluster 1 (heavy, x=40..120) overhangs from `s=80` (open on s, wall at e=110)
    dk[80:105, 40:120] = 1
    dk[110:115, 40:120] = 1
    # Cluster 2 (smaller, x=240..290) overhangs from `e=110` (wall at s=80, open on e)
    dk[92:110, 240:290] = 1
    dk[75:80, 240:290] = 1
    prof = dk.sum(axis=1)
    seam = choose_noisy_gutter_seam(dk, prof, 80, 110, 200, 0)
    assert 80 < seam < 110, f"Snapped onto opposing overhanging bubble at seam={seam}"


# ---------------------------------------------------------------------------
# 9. Academic dataset harness self-test (COCO panel detection + eBDtheque SVG)
# ---------------------------------------------------------------------------


def test_eval_datasets_coco_and_ebdtheque_harness(tmp_path: Path) -> None:
    bench_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    sys.path.insert(0, str(bench_dir))
    try:
        import eval_datasets as ed
    finally:
        sys.path.remove(str(bench_dir))

    # Synthetic COCO panel detection fixture (matches 4-panel ground truth with IoU >= 0.85)
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    page = _make_clean_4panel_page(900, 1300)
    page.save(img_dir / "p01.png")
    coco = {
        "images": [{"id": 1, "file_name": "p01.png", "width": 900, "height": 1300}],
        "categories": [{"id": 4, "name": "frame"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 4, "bbox": [460, 40, 400, 570]},
            {"id": 2, "image_id": 1, "category_id": 4, "bbox": [40, 40, 390, 570]},
            {"id": 3, "image_id": 1, "category_id": 4, "bbox": [460, 650, 400, 590]},
            {"id": 4, "image_id": 1, "category_id": 4, "bbox": [40, 650, 390, 590]},
        ],
    }
    coco_path = tmp_path / "coco.json"
    coco_path.write_text(json.dumps(coco), encoding="utf-8")
    res_det = ed.eval_coco_detection(coco_path, img_dir)
    assert res_det["images_evaluated"] == 1
    assert float(res_det["f1_50"]) == 1.0
    assert float(res_det["mean_matched_iou"]) >= 0.85

    # Synthetic eBDtheque SVG reading-order fixture (LTR)
    svg_dir = tmp_path / "svgs"
    svg_dir.mkdir()
    (svg_dir / "page01.svg").write_text(
        """<svg xmlns="http://www.w3.org/2000/svg" width="900" height="1200">
          <g class="panel">
            <polygon rank="1" points="40,40 420,40 420,560 40,560"/>
            <polygon rank="2" points="460,40 860,40 860,560 460,560"/>
            <polygon rank="3" points="40,600 420,600 420,1140 40,1140"/>
            <polygon rank="4" points="460,600 860,600 860,1140 460,1140"/>
          </g>
        </svg>""",
        encoding="utf-8",
    )
    res_svg = ed.eval_ebdtheque_svg_ordering(svg_dir, rtl=False)
    assert res_svg["pages"] == 1
    assert float(res_svg["exact_match_pct"]) == 100.0
    assert float(res_svg["mean_kendall_tau"]) == 1.0


# ---------------------------------------------------------------------------
# 10. v2.2.0 Hardware bezel safe insets & remaining tail-defect regressions
# ---------------------------------------------------------------------------


def test_hardware_bezel_safe_insets_and_corner_footer_clearance() -> None:
    """EEGO A4 / recessed-bezel presets must keep ALL artwork & footers clear of bezel + rounded corners."""
    import pytest

    from komapress.devices import get_device_preset
    from komapress.xtc import build_xtc_volume, encode_image_bytes, read_xtc_page

    # Config validation guards
    with pytest.raises(ValueError, match="bezel_insets"):
        EncoderConfig(width=200, height=300, bezel_insets=(-1, 0, 0, 0))
    with pytest.raises(ValueError, match="bezel_insets"):
        EncoderConfig(width=200, height=300, bezel_insets=(0, 60, 0, 60))
    with pytest.raises(ValueError, match="footer_corner_pad"):
        EncoderConfig(width=200, height=300, footer_corner_pad=80)

    preset = get_device_preset("eego-a4")
    assert preset.bezel_insets == (26, 12, 18, 12)
    assert preset.footer_corner_pad == 32
    cfg = preset.to_config(
        bit_depth=1,
        layout_mode="whole",
        dither_mode="hybrid_ostro",
        progress_bar=True,
        page_numbers=True,
        prune_page_numbers=False,
    )

    # Full-bleed dark-bordered manga page with text flush against all 4 edges (e.g. edge margin note)
    im = Image.new("L", (600, 840), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 599, 839], fill=255, outline=10, width=6)
    _draw_fake_text_block(dr, 12, 60, cols=1, rows=20)
    _draw_fake_text_block(dr, 520, 40, cols=4, rows=4)
    raw = _png_bytes(im)

    blobs = encode_image_bytes(raw, cfg)
    assert len(blobs) == 1
    pre = decode_page_blob(blobs[0])
    # Artwork MUST stay strictly inside physical bezel bounds [left=12..540), [top=26..738)
    assert (pre[:26, :] == 255).all(), "Artwork leaked under top 26px EEGO A4 bezel!"
    assert (pre[:, :12] == 255).all(), "Artwork leaked under left 12px EEGO A4 bezel!"
    assert (pre[:, 540:] == 255).all(), "Artwork leaked under right 12px EEGO A4 bezel!"
    assert (pre[738:, :] == 255).all(), "Artwork leaked into bottom bezel/footer reserve!"

    # Stamp progress bar + page number via build_xtc_volume -> MUST land in y=[738..750), x=[32..520)
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        out_xtc = Path(td) / "eego_safe.xtc"
        build_xtc_volume(out_xtc, "Test", "Author", [("Ch 1", [blobs[0], blobs[0]])], config=cfg)
        p2 = read_xtc_page(out_xtc, 1)
        assert (p2[750:, :] == 255).all(), "Footer leaked under bottom 18px EEGO A4 bezel!"
        assert (p2[738:750, :32] == 255).all(), "Footer leaked into bottom-left 32px corner clearance!"
        assert (p2[738:750, 520:] == 255).all(), "Footer leaked into bottom-right 32px corner clearance!"
        assert (p2[738:750, 32:520] == 0).any(), "Footer bar & page counter missing inside visible safe band!"

    # Landscape halves (both CW and CCW) must rotate physical portrait insets cleanly
    for rot in ("cw", "ccw"):
        lcfg = preset.to_config(layout_mode="landscape_halves", landscape_rotation=rot, progress_bar=True, page_numbers=True)
        lblobs = encode_image_bytes(raw, lcfg)
        assert len(lblobs) >= 1
        for lb in lblobs:
            dec = decode_page_blob(lb)
            assert (dec[:26, :] == 255).all(), f"landscape({rot}) leaked into physical top 26px bezel!"
            assert (dec[750:, :] == 255).all(), f"landscape({rot}) leaked into physical bottom 18px bezel!"
            assert (dec[:, :12] == 255).all(), f"landscape({rot}) leaked into physical left 12px bezel!"
            assert (dec[:, 540:] == 255).all(), f"landscape({rot}) leaked into physical right 12px bezel!"

    # End-to-end audit on EEGO A4 preset confirms zero footer collision & high legibility
    reps = audit_image_bytes(raw, cfg, label="eego_bezel.png")
    assert len(reps) == 1
    assert reps[0].max_footer_collision_px == 0
    assert reps[0].all_footers_legible is True


    # Square-screen landscape_halves with asymmetric insets MUST NOT rotate insets (dither does not rotate squares)
    sq_cfg = EncoderConfig(
        width=500, height=500, layout_mode="landscape_halves", landscape_rotation="cw",
        bezel_insets=(26, 12, 18, 12), progress_bar=True, page_numbers=True,
    )
    sq_blobs = encode_image_bytes(raw, sq_cfg)
    for b in sq_blobs:
        sq_dec = decode_page_blob(b)
        assert (sq_dec[:26, :] == 255).all(), "Square landscape_halves leaked into top 26px bezel!"
        assert (sq_dec[:, :12] == 255).all(), "Square landscape_halves leaked into left 12px bezel!"
        assert (sq_dec[:, 488:] == 255).all(), "Square landscape_halves leaked into right 12px bezel!"
        assert (sq_dec[482:, :] == 255).all(), "Square landscape_halves leaked into bottom 18px bezel!"

    # Tiny valid bezel/corner configs with <16px safe width or <8px safe height MUST NOT stamp inside hidden bezels!
    for tiny_cfg in (
        EncoderConfig(width=28, height=28, bezel_insets=(0, 6, 0, 7), progress_bar=True, page_numbers=True),
        EncoderConfig(width=39, height=39, footer_corner_pad=12, progress_bar=True, page_numbers=True),
        EncoderConfig(width=40, height=12, bezel_insets=(3, 0, 2, 0), progress_bar=True, page_numbers=True),
    ):
        tiny_blank = encode_image_bytes(_png_bytes(Image.new("L", (40, 40), 255)), tiny_cfg)[0]
        from komapress.overlay import stamp_progress_bar_on_page

        stamped_tiny = stamp_progress_bar_on_page(
            tiny_blank, 1, 4, chapter_starts=[0], show_progress_bar=True, show_page_numbers=True,
            insets=tiny_cfg.bezel_insets, corner_pad=tiny_cfg.footer_corner_pad,
        )
        assert stamped_tiny == tiny_blank, f"Tiny valid config stamped overlay into hidden bezel zone: {tiny_cfg}"

    # Tiny dimensions with zero insets & custom DevicePreset.to_config(width=..., height=...) MUST succeed cleanly
    assert EncoderConfig(width=1, height=1).bezel_insets == (0, 0, 0, 0)
    assert EncoderConfig(width=2, height=2).footer_corner_pad == 0
    custom_preset_cfg = preset.to_config(width=400, height=600)
    assert custom_preset_cfg.bezel_insets == (0, 0, 0, 0) and custom_preset_cfg.footer_corner_pad == 0
    zeroed_preset_cfg = preset.to_config(bezel_insets=(0, 0, 0, 0))
    assert zeroed_preset_cfg.footer_corner_pad == 0


def test_v220_tail_defect_regressions_veto_webtoon_stepped_footnotes_and_orphans() -> None:
    """First-principles regression suite for all v2.2.0 worst-tail engine fixes."""
    from komapress._masking import reattribute_gutter_footnotes
    from komapress._veto import cut_slices_speech_bubble
    from komapress.panels import detect_panels

    # 1) Mode 2 local border check: overhanging speech bubble across vertical gutter while a closed
    # panel border spans 75% of the rest of the column MUST still be vetoed!
    g_m2 = np.full((800, 600), 255, dtype=np.uint8)
    # Closed panel borders spanning y=240..780 (68% of height > 50% global threshold!)
    g_m2[240:780, 290:294] = 15
    g_m2[240:780, 306:310] = 15
    # Speech bubble straddling x=294..306 at y=40..200 with curved top/bottom walls & text on both sides
    g_m2[40:44, 240:360] = 15
    g_m2[196:200, 240:360] = 15
    for y in range(70, 170, 14):
        g_m2[y : y + 6, 260:288] = 15
        g_m2[y : y + 6, 312:340] = 15
    assert cut_slices_speech_bubble(g_m2, 1, 294, 306, 0, 800) is True

    # 2) Dual-edge unbroken box-frame veto: single boxed panel (2px top & bottom borders) with bright
    # white doorway / speech bubble beside dark scene MUST NOT falsely split vertically!
    im_box = Image.new("L", (900, 420), 255)
    db = ImageDraw.Draw(im_box)
    db.rectangle([40, 40, 860, 380], fill=255, outline=10, width=2)
    db.rectangle([280, 42, 858, 378], fill=50)  # dark scene on right
    db.ellipse([60, 70, 240, 340], fill=255, outline=15, width=2)
    _draw_fake_text_block(db, 90, 130, cols=5, rows=4)
    g_box = np.asarray(im_box, dtype=np.uint8)
    assert cut_slices_speech_bubble(g_box, 1, 252, 274, 40, 381) is True

    # 3) Content-aware gutter-snapping webtoon slicer -> 0 duplicate ink & clean gutter splits!
    wt = Image.new("L", (560, 2350), 255)
    dw = ImageDraw.Draw(wt)
    for idx in range(18):
        y0 = 30 + idx * 125
        _draw_fake_text_block(dw, 40, y0, cols=22, rows=3)
    wt_boxes, _ = detect_panels(wt, rtl=True, target_w=552, target_h=768)
    assert len(wt_boxes) >= 3
    for i in range(len(wt_boxes) - 1):
        assert wt_boxes[i][3] <= wt_boxes[i + 1][1], f"Guttered webtoon overlapped: {wt_boxes[i]} vs {wt_boxes[i + 1]}"

    # 4) Stepped-panel overlapping footnote transfer with 2px AA fringe on L's top border -> 0 dup ink!
    g_st = np.full((1000, 900), 255, dtype=np.uint8)
    g_st[20:444, 20:520] = 210
    g_st[441:445, 20:520] = 15  # U's bottom border (left column panel)
    # Detached footnote at y=450..463 inside overlap band under U
    for x in range(120, 420, 16):
        g_st[450:463, x : x + 8] = 15
    # L's top border on left (below footnote) with 2px AA fringe at y=467..468, and stepped-up art on right!
    g_st[467:469, 20:520] = 175
    g_st[469:473, 20:520] = 15
    g_st[473:940, 20:880] = 200
    g_st[450:940, 560:880] = 120  # stepped-up lower panel on right (y0=450!)
    regs_in = [PanelRegion(box=(20, 20, 520, 465)), PanelRegion(box=(20, 450, 880, 940))]
    regs_out = reattribute_gutter_footnotes(g_st, regs_in, 255)
    ov_m = measure_overlap_and_conservation(g_st, regs_out, 255)
    assert ov_m["duplicate_ink_px"] == 0, f"Stepped footnote still duplicated: {ov_m}"

    # 4b) Stepped-panel overlap with pre-existing mask where uy1 > y_bot MUST NOT shrink U or crash broadcast!
    u_mask_st = np.full((460, 500), 255, dtype=np.uint8)
    regs_masked = [PanelRegion(box=(20, 20, 520, 480), mask=u_mask_st), PanelRegion(box=(20, 450, 880, 940))]
    regs_masked_out = reattribute_gutter_footnotes(g_st, regs_masked, 255)
    assert regs_masked_out[0].box[3] >= 480, "Stepped panel U was truncated below original uy1!"
    assert regs_masked_out[0].mask is None or regs_masked_out[0].mask.shape == (
        regs_masked_out[0].box[3] - regs_masked_out[0].box[1],
        regs_masked_out[0].box[2] - regs_masked_out[0].box[0],
    )

    # 4b2) Protruding-bubble U over L (normal 5px gutter + open-sided narration banner) MUST NOT skip L's real
    # top border or steal L's interior narration text; plus E2E detect_panel_regions on open-sided narration L!
    g_pb = np.full((1400, 900), 255, dtype=np.uint8)
    g_pb[20:460, 20:880] = 210
    g_pb[456:460, 20:880] = 15  # U's real bottom border (5px above L!)
    g_pb[456:490, 740:840] = 15  # protruding speech bubble outline on right
    g_pb[460:486, 744:836] = 255
    g_pb[465:469, 24:735] = 15  # L's real top border broken around U's bubble
    g_pb[494:498, 20:880] = 15  # bottom divider of L's interior top narration box
    for x in range(100, 620, 14):
        g_pb[474:488, x : x + 8] = 15  # L's interior narration text!
    g_pb[498:1360, 20:880] = 205
    u_pb_mask = np.full((470, 860), 255, dtype=np.uint8)
    u_pb_mask[445:470, :715] = 0
    regs_pb = [PanelRegion(box=(20, 20, 880, 490), mask=u_pb_mask), PanelRegion(box=(20, 465, 880, 1360))]
    regs_pb_out = reattribute_gutter_footnotes(g_pb, regs_pb, 255)
    l_out = regs_pb_out[1]
    assert l_out.box[1] == 465, f"L's top narration box was stripped: {l_out.box}"
    if l_out.mask is not None:
        narr_slice = l_out.mask[474 - 465 : 488 - 465, 100 - 20 : 620 - 20]
        assert bool((narr_slice == 255).all()), "L's interior top narration text was erased!"

    # E2E detect_panel_regions on open-sided lower panel with top narration banner (8px gutter)
    from komapress.panels import detect_panel_regions

    g_narr = np.full((1400, 900), 255, dtype=np.uint8)
    g_narr[40:500, 40:860] = 210
    g_narr[40:44, 40:860] = 15
    g_narr[496:500, 40:860] = 15
    g_narr[40:500, 40:44] = 15
    g_narr[40:500, 856:860] = 15
    g_narr[508:512, 40:860] = 15  # open-sided L top border
    g_narr[538:542, 40:860] = 15  # interior narration divider
    for x in range(120, 740, 14):
        g_narr[518:532, x : x + 8] = 15
    g_narr[542:1360, 40:860] = 205
    g_narr[1356:1360, 40:860] = 15
    e2e_regs, _ = detect_panel_regions(Image.fromarray(g_narr, mode="L"), rtl=True)
    l_e2e = [r for r in e2e_regs if r.box[3] > 1000][0]
    assert l_e2e.box[1] <= 512, f"E2E detect_panel_regions stole L's top narration banner: {l_e2e.box}"

    # Stepped mid-border: ly0 clips inside U's 4px bottom border -> footnote below still transfers cleanly!
    g_mid = g_st.copy()
    regs_mid = [PanelRegion(box=(20, 20, 520, 465)), PanelRegion(box=(20, 443, 880, 940))]
    regs_mid_out = reattribute_gutter_footnotes(g_mid, regs_mid, 255)
    ov_mid = measure_overlap_and_conservation(g_mid, regs_mid_out, 255)
    assert ov_mid["duplicate_ink_px"] == 0, f"Mid-border stepped footnote duplicated: {ov_mid}"

    # 4c) Vertical-cut speech-bubble veto MUST be 100% mirror-symmetric under horizontal flip (asymmetric swa/swb)
    g_sym = np.full((300, 300), 255, dtype=np.uint8)
    g_sym[40:44, 90:210] = 15
    g_sym[180:184, 90:210] = 15
    g_sym[60:170, 120:144] = 15  # dense ink block on left flank -> lower white fraction on left
    g_sym[70:110, 160:166] = 15  # light ink stroke on right flank -> higher white fraction on right
    v_orig = cut_slices_speech_bubble(g_sym, 1, 146, 154, 0, 300)
    v_flip = cut_slices_speech_bubble(np.ascontiguousarray(g_sym[:, ::-1]), 1, 146, 154, 0, 300)
    assert v_orig == v_flip, f"Vertical speech-bubble veto broke horizontal mirror symmetry: {v_orig} != {v_flip}"

    # 5) Iterative closest-first orphan absorption -> chained floating diagram boxes absorb with 0 drops!
    im_or = Image.new("L", (1000, 1500), 255)
    dor = ImageDraw.Draw(im_or)
    dor.rectangle([60, 120, 320, 460], fill=190, outline=10, width=4)  # main left panel
    dor.rectangle([350, 240, 465, 430], fill=170, outline=10, width=3)  # orphan 1 (near left panel)
    dor.rectangle([490, 290, 595, 380], fill=150, outline=10, width=3)  # orphan 2 (chained off orphan 1!)
    dor.rectangle([650, 120, 940, 460], fill=190, outline=10, width=4)  # right panel
    dor.rectangle([60, 520, 940, 1440], fill=195, outline=10, width=4)  # bottom panel
    or_boxes, or_bg = detect_panels(im_or, rtl=True)
    drop_or = measure_detached_dropped_ink(np.asarray(im_or, dtype=np.uint8), or_boxes, or_bg)
    assert drop_or["detached_px"] == 0, f"Chained floating diagram orphan dropped: {drop_or}"
