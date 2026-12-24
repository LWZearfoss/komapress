"""Tests for closed-form Global DP upright packing, non-vacuous hstack, webtoons, multi-device, and compose."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from komapress.devices import get_device_preset, list_device_presets
from komapress.packer import compose_screen, pack_upright_dp, smart_split_landscape_halves
from komapress.panels import detect_panels
from tests.conftest import make_continuous_webtoon, make_grid_page, make_short_panel_webtoon


def test_dp_packs_grid_with_high_magnification():
    im, _ = make_grid_page(rows=3, cols=2)
    boxes, _ = detect_panels(im, rtl=True)
    screens = pack_upright_dp(im, boxes, rtl=True, target_w=552, target_h=768)
    assert 2 <= len(screens) <= 5
    base_sc = min(552.0 / im.width, 768.0 / im.height)
    max_mag = max(sc / base_sc for _, scs, _ in screens for sc in scs)
    assert max_mag >= 1.35


@pytest.mark.parametrize("rtl", [True, False])
def test_non_vacuous_hstack_trigger_and_pixel_placement(rtl: bool):
    """Side-by-side tall portrait panels MUST actually produce an 'hstack' screen AND place the
    first panel on the right (RTL) or left (LTR) in composed canvas pixels."""
    # Tall narrow panels (width=240, height=700) on 1000x1400 page -> hstack achieves 1.8x zoom + ~90% fill!
    arr = np.full((1400, 1000), 255, dtype=np.uint8)
    arr[40:740, 200:460] = 60    # Left panel: DARK (60)
    arr[40:740, 540:800] = 190   # Right panel: LIGHT (190)
    arr[780:1360, 40:960] = 130  # Bottom wide panel
    im = Image.fromarray(arr, "L")

    boxes = (
        [[540, 40, 800, 740], [200, 40, 460, 740], [40, 780, 960, 1360]]
        if rtl
        else [[200, 40, 460, 740], [540, 40, 800, 740], [40, 780, 960, 1360]]
    )
    screens = pack_upright_dp(im, boxes, rtl=rtl, target_w=552, target_h=768)
    hscreens = [s for s in screens if s[2] == "hstack"]
    assert len(hscreens) == 1, f"Expected non-vacuous hstack screen (rtl={rtl}), got {screens}"

    grp, scs, layout = hscreens[0]
    b0, b1 = grp[0], grp[1]
    assert (b0[0] + b0[2] > b1[0] + b1[2]) if rtl else (b0[0] + b0[2] < b1[0] + b1[2])

    composed = np.asarray(compose_screen(im, grp, scs, layout, rtl=rtl, target_w=552, target_h=768))
    left_half_mean = float(composed[100:650, 40:240].mean())
    right_half_mean = float(composed[100:650, 310:510].mean())
    # Original left panel (60) MUST stay on left side of canvas; original right panel (190) on right side!
    assert left_half_mean < 90.0 and right_half_mean > 160.0


def test_narrow_reaction_and_skinny_sliver_hstacks_with_wider_partner():
    """Height-aligned side-by-side vertical panels (including dramatic skinny vertical slivers up to 5.5x ratio)
    MUST hstack beside their tall neighbor instead of emitting a lonely 18%-fill sliver screen."""
    im = Image.new("L", (1000, 1400), 255)
    # 2.8x width ratio
    boxes = [[550, 40, 670, 880], [180, 40, 510, 880], [40, 920, 960, 1360]]
    screens = pack_upright_dp(im, boxes, rtl=True, target_w=552, target_h=768)
    assert any(lay == "hstack" for _, _, lay in screens), f"Expected narrow+wide hstack, got {screens}"

    # 4.2x skinny vertical divider sliver (80x700) beside tall campfire panel (340x700)
    boxes_sliv = [[540, 40, 880, 740], [440, 40, 520, 740], [40, 780, 960, 1360]]
    screens_sliv = pack_upright_dp(im, boxes_sliv, rtl=True, target_w=552, target_h=768)
    assert any(lay == "hstack" for _, _, lay in screens_sliv), f"Skinny vertical sliver failed hstack: {screens_sliv}"


def test_short_panel_webtoon_stacks_multiple_panels_per_screen():
    """Tall webtoon with 8 short 660x260 panels MUST stack 2-3 per screen with high fill (>=60%)."""
    im = make_short_panel_webtoon()
    boxes, _ = detect_panels(im, rtl=True, target_w=552, target_h=768)
    assert len(boxes) == 8
    screens = pack_upright_dp(im, boxes, rtl=True, target_w=552, target_h=768)
    assert len(screens) <= 4
    avg_fill = float(
        np.mean([
            sum((b[2] - b[0]) * s * (b[3] - b[1]) * s for b, s in zip(grp, scs, strict=True)) / (552.0 * 768.0)
            for grp, scs, _ in screens
        ])
    )
    assert avg_fill >= 0.60


def test_continuous_tall_webtoon_full_width_solo_strips():
    im = make_continuous_webtoon()
    boxes, _ = detect_panels(im, rtl=True, target_w=552, target_h=768)
    screens = pack_upright_dp(im, boxes, rtl=True, target_w=552, target_h=768)
    assert len(screens) >= 6
    for grp, scs, layout in screens:
        assert layout == "solo" and len(grp) == 1
        w = (grp[0][2] - grp[0][0]) * scs[0]
        h = (grp[0][3] - grp[0][1]) * scs[0]
        assert w >= 548 and (w * h) / (552.0 * 768.0) >= 0.90


def test_zero_zoom_and_orphan_badge_collapse():
    # 3 full-width strips on 800x1150 -> max zoom ~1.04x -> collapses to 1 whole screen
    im = Image.new("L", (800, 1150), 255)
    boxes = [[0, 0, 800, 360], [0, 380, 800, 760], [0, 780, 800, 1150]]
    screens = pack_upright_dp(im, boxes, rtl=True, target_w=552, target_h=768)
    assert len(screens) == 1 and screens[0][2] == "whole"

    # Big top panel (81% H) + thin orphan bottom strip (18% H) at low zoom -> whole
    im2 = Image.new("L", (755, 1200), 255)
    boxes2 = [[0, 0, 753, 978], [46, 982, 745, 1200]]
    screens2 = pack_upright_dp(im2, boxes2, rtl=True, target_w=552, target_h=768)
    assert len(screens2) == 1 and screens2[0][2] == "whole"

    # Tiny chapter badge (160x160 -> <20% fill even at 2.45x zoom) above full-width cover -> whole
    im3 = Image.new("L", (900, 1300), 255)
    boxes3 = [[700, 20, 860, 180], [10, 200, 890, 1290]]
    screens3 = pack_upright_dp(im3, boxes3, rtl=True, target_w=552, target_h=768)
    assert len(screens3) == 1 and screens3[0][2] == "whole"


def test_compose_screen_overflow_survival():
    arr = np.full((900, 552), 255, dtype=np.uint8)
    arr[767:770, 50:500] = 0
    g = Image.fromarray(arr, "L")
    composed = np.asarray(
        compose_screen(
            g, [[0, 0, 552, 250], [0, 260, 552, 510], [0, 520, 552, 770]], [1.0, 1.0, 1.0], "vstack",
            target_w=552, target_h=768,
        )
    )
    assert composed.shape == (768, 552)
    assert (composed[-6:, 50:500] < 128).any()

    # hstack with gap=0 and rounding overflow MUST NOT inject a spurious 2px gap
    arr_h = np.full((400, 600), 60, dtype=np.uint8)
    g_h = Image.fromarray(arr_h, "L")
    c_h = np.asarray(
        compose_screen(g_h, [[0, 0, 277, 400], [280, 0, 557, 400]], [1.0, 1.0], "hstack", target_w=552, target_h=768, gap=0)
    )
    assert c_h.shape == (768, 552)
    assert np.all(c_h[250:500, :] < 128)


@pytest.mark.parametrize("slug", ["eego-a4", "xteink-x4", "xteink-x3", "kindle-basic"])
def test_multi_device_presets_pack_and_compose_exact_resolution(slug: str):
    preset = get_device_preset(slug)
    im, _ = make_grid_page(rows=3, cols=2)
    boxes, bg = detect_panels(im, rtl=True, target_w=preset.width, target_h=preset.height)
    screens = pack_upright_dp(im, boxes, rtl=True, target_w=preset.width, target_h=preset.height)
    assert len(screens) >= 1
    for grp, scs, layout in screens:
        c = compose_screen(im, grp, scs, layout, rtl=True, target_w=preset.width, target_h=preset.height, bg=bg)
        assert c.size == (preset.width, preset.height)
    assert len(list_device_presets()) >= 4


def test_landscape_halves_slicer_normal_and_ultra_tall_webtoon():
    im, _ = make_grid_page(rows=2, cols=2)
    halves = smart_split_landscape_halves(im)
    assert len(halves) == 2 and all(h.height > 200 for h in halves)

    # Tall 3:1 page -> 3-4 slices
    tall = Image.new("L", (500, 1500), 220)
    assert len(smart_split_landscape_halves(tall)) >= 3

    # Ultra-tall 700x6000 webtoon -> scales strip count cleanly (not crushed into 3 tiny postage stamps!)
    wt = make_continuous_webtoon()
    wt_slices = smart_split_landscape_halves(wt)
    assert len(wt_slices) >= 8


def test_compose_screen_oversized_multipanel_and_non_uint8_safe():
    """Oversized multi-panel stacks and non-uint8 ndarrays must never crash or leak outside bezel safe bounds."""
    import numpy as np

    gray_im = Image.new("L", (100, 100), 60)
    # 3 oversized panels whose combined scaled height (324px) exceeds target_h (120px)
    out = compose_screen(
        gray_im,
        [[0, 0, 100, 100]] * 3,
        [1.0, 1.0, 1.0],
        "vstack",
        target_w=100,
        target_h=120,
        gap=12,
        insets=(10, 6, 10, 6),
    )
    assert out.size == (100, 120)
    arr = np.asarray(out)
    assert (arr[:10, :] == 255).all() and (arr[-10:, :] == 255).all()
    assert (arr[:, :6] == 255).all() and (arr[:, -6:] == 255).all()

    # Oversized hstack pair
    out_h = compose_screen(
        gray_im,
        [[0, 0, 100, 100], [0, 0, 100, 100]],
        [1.0, 1.0],
        "hstack",
        target_w=110,
        target_h=100,
        gap=12,
        insets=(4, 8, 4, 8),
    )
    assert out_h.size == (110, 100)
    arr_h = np.asarray(out_h)
    assert (arr_h[:, :8] == 255).all() and (arr_h[:, -8:] == 255).all()

    # Non-uint8 ndarray passed to compose_screen_u8 / compose_screen must coerce cleanly
    from komapress.packer import compose_screen_u8

    arr_i32 = np.full((100, 100), 120, dtype=np.int32)
    c_u8 = compose_screen_u8(arr_i32, [[0, 0, 100, 100]], [0.5], "solo", target_w=80, target_h=80)
    assert c_u8.dtype == np.uint8 and c_u8.shape == (80, 80)
