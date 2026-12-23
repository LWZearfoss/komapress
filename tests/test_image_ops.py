"""Exhaustive tests for image decoding, margin trimming, histogram-LUT auto-levels, and spread splitting."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from komapress.config import EncoderConfig
from komapress.dither import render_canvas_to_page
from komapress.image_ops import (
    decode_gray_image,
    estimate_skew_angle,
    is_valid_archive_image,
    natural_sort_key,
    normalize_levels,
    split_spread_smart,
    trim_margins,
)
from komapress.xtc import decode_xtg_page, encode_image_to_canvases
from tests.conftest import (
    _draw_synthetic_text_block,
    image_to_bytes,
    make_double_spread_page,
    make_grid_page,
    make_lifted_black_night_sky_page,
)


def test_decode_16bit_pngs_and_i16_trns_no_clipping():
    """16-bit PNGs (including dark 16-bit and I;16 with tRNS) must scale strictly by 255/65535."""
    g16 = np.linspace(0, 4000, 256, dtype=np.uint16)[None, :].repeat(32, axis=0)
    d1 = np.asarray(decode_gray_image(image_to_bytes(Image.fromarray(g16), fmt="PNG")))
    assert d1.max() <= 18 and d1.mean() <= 10.0

    g16_blk = np.full((32, 32), 200, dtype=np.uint16)
    d2 = np.asarray(decode_gray_image(image_to_bytes(Image.fromarray(g16_blk), fmt="PNG")))
    assert d2.max() <= 2

    # 16-bit grayscale PNG with single-color tRNS transparency (transparent=0 -> white 255, dark=4000 -> ~16)
    g16_trns = np.full((32, 32), 4000, dtype=np.uint16)
    g16_trns[:, :16] = 0
    buf = io.BytesIO()
    Image.fromarray(g16_trns).save(buf, format="PNG", transparency=0)
    d3 = np.asarray(decode_gray_image(buf.getvalue()))
    assert np.all(d3[:, :16] == 255)
    assert d3[:, 16:].max() <= 18


def test_decode_all_transparency_and_exotic_modes():
    """RGBA, LA, PA, P+tRNS, RGB+tRNS, L+tRNS, CMYK, 1-bit, I, F, animated GIF/WebP, and truncated JPEG."""
    rgb = Image.new("RGB", (48, 48), (0, 0, 0))
    rgb.putpixel((24, 24), (200, 0, 0))
    assert float(np.asarray(decode_gray_image(image_to_bytes(rgb, fmt="PNG", transparency=(0, 0, 0)))).mean()) >= 250.0

    lum = Image.new("L", (48, 48), 0)
    lum.putpixel((24, 24), 40)
    assert float(np.asarray(decode_gray_image(image_to_bytes(lum, fmt="PNG", transparency=0))).mean()) >= 250.0

    pal = Image.new("P", (48, 48), 0)
    pal.putpalette([0, 0, 0, 20, 20, 20] + [0] * (768 - 6))
    pal.putpixel((24, 24), 1)
    assert float(np.asarray(decode_gray_image(image_to_bytes(pal, fmt="PNG", transparency=0))).mean()) >= 250.0

    rgba = Image.new("RGBA", (48, 48), (0, 0, 0, 0))
    rgba.putpixel((24, 24), (0, 0, 0, 255))
    d_rgba = np.asarray(decode_gray_image(image_to_bytes(rgba, fmt="PNG")))
    assert d_rgba[0, 0] == 255 and d_rgba[24, 24] == 0

    # 1-bit monochrome PNG
    bw = Image.new("1", (32, 32), 0)
    bw.putpixel((10, 10), 1)
    d_bw = np.asarray(decode_gray_image(image_to_bytes(bw, fmt="PNG")))
    assert d_bw[0, 0] == 0 and d_bw[10, 10] == 255

    # 32-bit int ('I') and float ('F') TIFF
    i_im = Image.fromarray(np.full((32, 32), 32768, dtype=np.int32), mode="I")
    d_i = np.asarray(decode_gray_image(image_to_bytes(i_im, fmt="TIFF")))
    assert 126 <= int(d_i[0, 0]) <= 129

    f_im = Image.fromarray(np.full((32, 32), 0.5, dtype=np.float32), mode="F")
    d_f = np.asarray(decode_gray_image(image_to_bytes(f_im, fmt="TIFF")))
    assert 126 <= int(d_f[0, 0]) <= 129

    # CMYK JPEG
    cmyk = Image.new("CMYK", (48, 48), (0, 0, 0, 255))
    assert np.asarray(decode_gray_image(image_to_bytes(cmyk, fmt="JPEG"))).mean() < 20.0

    # Animated GIF & multi-frame WebP -> cleanly take frame 0
    f0 = Image.new("RGB", (48, 48), (20, 20, 20))
    f1 = Image.new("RGB", (48, 48), (240, 240, 240))
    gbuf = io.BytesIO()
    f0.save(gbuf, format="GIF", save_all=True, append_images=[f1], duration=100, loop=0)
    assert np.asarray(decode_gray_image(gbuf.getvalue())).mean() < 40.0

    wbuf = io.BytesIO()
    f0.save(wbuf, format="WEBP", save_all=True, append_images=[f1], duration=100)
    assert np.asarray(decode_gray_image(wbuf.getvalue())).mean() < 40.0

    # Truncated JPEG decodes without exception
    jbytes = image_to_bytes(Image.new("L", (200, 300), 180), fmt="JPEG", quality=90)
    assert decode_gray_image(jbytes[: int(len(jbytes) * 0.75)]).size == (200, 300)


def test_decode_exif_orientation_transpose():
    im = Image.new("L", (300, 200), 220)
    exif = im.getexif()
    exif[0x0112] = 6  # Rotate 90 CW -> upright (200, 300)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    assert decode_gray_image(buf.getvalue()).size == (200, 300)


def test_trim_margins_white_black_and_yellowed_vintage():
    arr = np.full((600, 400), 255, dtype=np.uint8)
    arr[50:550, 40:360] = 90
    assert trim_margins(Image.fromarray(arr, "L"), pad=2).size == (324, 504)

    arr_b = np.zeros((600, 400), dtype=np.uint8)
    arr_b[50:550, 40:360] = 200
    assert trim_margins(Image.fromarray(arr_b, "L"), pad=2).size == (324, 504)

    arr_y = np.full((600, 400), 212, dtype=np.uint8)
    arr_y[50:550, 40:360] = 60
    assert trim_margins(Image.fromarray(arr_y, "L"), pad=2).size == (324, 504)

    assert trim_margins(Image.new("L", (8, 8), 255)).size == (8, 8)


def test_normalize_levels_exact_percentile_parity_vintage_and_dark_cover():
    """Verify exact float32 np.percentile parity, vintage faded scan rescue, and dark-cover anti-speckle."""
    rng = np.random.default_rng(7)
    arr = rng.integers(22, 233, size=(400, 300), dtype=np.uint8)
    norm = np.asarray(normalize_levels(Image.fromarray(arr, "L")))
    lo, hi = np.percentile(arr.astype(np.float32), [0.5, 97.2])
    expected = np.clip((arr.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0.0, 255.0).astype(np.uint8)
    assert np.array_equal(norm, expected)

    # Faded vintage scans (lo=54, hi=218) AND (lo=12, hi=194) MUST stretch cleanly to crisp white paper!
    for lo_v, hi_v in [(54, 218), (12, 194)]:
        vint = rng.integers(lo_v, hi_v + 1, size=(300, 200), dtype=np.uint8)
        nv = np.asarray(normalize_levels(Image.fromarray(vint, "L")))
        assert nv.min() <= 2 and nv.max() >= 250, f"Faded scan ({lo_v}..{hi_v}) not normalized: {nv.min()}..{nv.max()}"

    # Lifted-black dark cover WITH bright white center art (hi >= 250) AND dark 1px border (lo = 2):
    # Sky/cover background (val ~24) MUST become velvet black (<1% speckle) while white art stays untouched!
    sky = make_lifted_black_night_sky_page()
    sky_arr = np.asarray(sky).copy()
    sky_arr[:, :8] = 2           # dark border pulls p0.5 to 2
    sky_arr[450:850, 300:700] = 250  # bright white cover illustration pulls p97.2 above 240!
    norm_sky = normalize_levels(Image.fromarray(sky_arr, "L"))
    ns_arr = np.asarray(norm_sky)
    assert float(np.median(ns_arr[:200, 20:])) <= 9.0
    assert np.all(ns_arr[460:840, 310:690] >= 248)

    cfg = EncoderConfig(width=256, height=256)
    dec = decode_xtg_page(render_canvas_to_page(norm_sky.resize((256, 256)), cfg))
    assert float((dec[:50, 15:140] > 0).mean()) < 0.01


def test_split_spread_smart_double_and_triple_foldout():
    sp_clean = make_double_spread_page(clean_seam=True)
    rtl_halves = split_spread_smart(sp_clean, rtl=True)
    ltr_halves = split_spread_smart(sp_clean, rtl=False)
    assert len(rtl_halves) == 2 and len(ltr_halves) == 2
    assert np.asarray(rtl_halves[0]).mean() < np.asarray(rtl_halves[1]).mean()
    assert np.asarray(ltr_halves[0]).mean() > np.asarray(ltr_halves[1]).mean()
    assert rtl_halves[0].width + rtl_halves[1].width == sp_clean.width

    sp_art = make_double_spread_page(clean_seam=False)
    halves = split_spread_smart(sp_art, rtl=True)
    assert halves[0].width + halves[1].width > sp_art.width

    # 3-page panoramic foldout (3000x1200) -> 3 ordered pages (RTL: right->mid->left; LTR: left->mid->right)
    fold = np.full((1200, 3000), 255, dtype=np.uint8)
    fold[40:1160, 40:960] = 220     # left (brightest)
    fold[40:1160, 1040:1960] = 150  # middle
    fold[40:1160, 2040:2960] = 80   # right (darkest)
    fold_im = Image.fromarray(fold, "L")
    f_rtl = split_spread_smart(fold_im, rtl=True)
    f_ltr = split_spread_smart(fold_im, rtl=False)
    assert len(f_rtl) == 3 and len(f_ltr) == 3
    assert np.asarray(f_rtl[0]).mean() < np.asarray(f_rtl[1]).mean() < np.asarray(f_rtl[2]).mean()
    assert np.asarray(f_ltr[0]).mean() > np.asarray(f_ltr[1]).mean() > np.asarray(f_ltr[2]).mean()

    assert len(split_spread_smart(Image.new("L", (4, 2), 128), rtl=True)) == 2


def test_spread_fold_shifts_off_straddling_speech_bubble():
    """Verify center-fold speech-bubble avoidance handles:
    - standard straddling bubble on continuous art,
    - white bubble straddling an otherwise clean white center gutter,
    - multi-word bubble with internal word spaces,
    - wide bubble exceeding [42%..58%] (falls back to 1.2% overlap rather than slicing with ov=0),
    - flanking adjacent bubble (chooses the clear side instead of slicing the neighbor),
    - negative controls: crosshatching, solid speedlines, and dashed horizontal speedlines."""
    from PIL import ImageDraw

    # 1. Standard straddling bubble on continuous art
    im = make_double_spread_page(clean_seam=False)
    dr = ImageDraw.Draw(im)
    _draw_synthetic_text_block(dr, 970, 220, 1180, 520, fg=10, bg=254, lines=8)
    halves = split_spread_smart(im, rtl=True)
    assert len(halves) == 2
    right_half, left_half = halves[0], halves[1]
    assert left_half.width <= 972 or right_half.width <= (2000 - 1178)
    assert left_half.width + right_half.width == im.width

    # 2. White bubble straddling an otherwise clean white center gutter
    wg = make_double_spread_page(clean_seam=True)
    wdr = ImageDraw.Draw(wg)
    _draw_synthetic_text_block(wdr, 920, 450, 1120, 680, fg=10, bg=254, lines=6)
    wg_h = split_spread_smart(wg, rtl=True)
    assert wg_h[1].width <= 922 or wg_h[0].width <= (2000 - 1118)

    # 2b. Multi-word speech bubble with internal 14px word spaces crossing mid=1000 -> MUST clear whole bubble!
    mw = make_double_spread_page(clean_seam=False)
    mdr = ImageDraw.Draw(mw)
    mdr.rectangle([875, 220, 1195, 460], fill=254, outline=10, width=3)
    for row_i in range(6):
        ry = 236 + row_i * 36
        for wx in range(890, 1170, 56):  # 42px words separated by 14px word spaces!
            for gx in range(wx, min(wx + 42, 1180), 6):
                mdr.rectangle([gx, ry, gx + 2, ry + 20], fill=10)
                if (gx // 6) % 2 == 0:
                    mdr.rectangle([gx, ry, gx + 5, ry + 3], fill=10)
    mw_h = split_spread_smart(mw, rtl=True)
    assert mw_h[1].width <= 877 or mw_h[0].width <= (2000 - 1193)

    # 3. Wide bubble spanning past [42%..58%] -> MUST keep 1.2% overlap (never slice with ov=0)
    wide = make_double_spread_page(clean_seam=False)
    _draw_synthetic_text_block(ImageDraw.Draw(wide), 820, 220, 1200, 460, fg=10, bg=254, lines=6)
    wide_h = split_spread_smart(wide, rtl=True)
    assert wide_h[0].width + wide_h[1].width > wide.width

    # 4. Flanking adjacent bubble on left -> MUST shift to the clear right side (> 1080)
    flank = make_double_spread_page(clean_seam=False)
    fdr = ImageDraw.Draw(flank)
    _draw_synthetic_text_block(fdr, 940, 220, 1080, 460, fg=10, bg=254, lines=6)
    _draw_synthetic_text_block(fdr, 780, 620, 958, 860, fg=10, bg=254, lines=6)
    flank_h = split_spread_smart(flank, rtl=True)
    assert flank_h[1].width >= 1078 and flank_h[0].width + flank_h[1].width == flank.width

    # 5. Negative controls: crosshatching, solid speedlines, and dashed horizontal speedlines MUST NOT false-shift!
    art_im = make_double_spread_page(clean_seam=False)
    adr = ImageDraw.Draw(art_im)
    adr.rectangle([820, 120, 1180, 740], fill=254)
    for y in range(125, 720, 9):
        adr.line([(825, y), (1175, y + 60)], fill=15, width=3)
        adr.line([(825, y + 60), (1175, y)], fill=15, width=3)
    for y in range(740, 1020, 8):
        adr.line([(825, y), (1175, y)], fill=20, width=3)
    art_halves = split_spread_smart(art_im, rtl=True)
    assert art_halves[0].width + art_halves[1].width > art_im.width
    assert abs(art_halves[1].width - 1000) <= 90

    dash_im = make_double_spread_page(clean_seam=False)
    ddr = ImageDraw.Draw(dash_im)
    ddr.rectangle([850, 200, 1150, 700], fill=254)
    for y in range(210, 680, 14):
        for x in range(855, 1145, 8):
            ddr.rectangle([x, y, x + 3, y + 7], fill=10)
    dash_halves = split_spread_smart(dash_im, rtl=True)
    assert dash_halves[0].width + dash_halves[1].width > dash_im.width
    assert abs(dash_halves[1].width - 1000) <= 90


def test_auto_deskew_rescues_crooked_tankobon_scans_white_black_and_guards_webtoons():
    """Crooked white-gutter AND black-gutter scans across 0.8..3.6 deg MUST be automatically deskewed
    without blind spots, while straight grids and ultra-tall continuous webtoons return 0.0."""
    im, _ = make_grid_page(rows=3, cols=2)
    assert estimate_skew_angle(im) == 0.0

    # Sweep challenging intermediate angles (including former 0.8-deg half-grid blind spots 1.4, 2.0, 2.8, 3.4)
    for tilt in (1.4, 2.0, 2.4, -2.8, 3.4):
        tilted = im.rotate(tilt, resample=Image.Resampling.BICUBIC, fillcolor=255)
        ang = estimate_skew_angle(tilted)
        assert abs(ang - (-tilt)) <= 0.45, f"Tilt {tilt} deg failed detection: got {ang}"
        canvases = encode_image_to_canvases(image_to_bytes(tilted, "PNG"), EncoderConfig(auto_deskew=True))
        assert len(canvases) >= 3, f"Tilt {tilt} deg failed end-to-end panel rescue"

    tilted_24 = im.rotate(2.4, resample=Image.Resampling.BICUBIC, fillcolor=255)
    assert len(encode_image_to_canvases(image_to_bytes(tilted_24, "PNG"), EncoderConfig(auto_deskew=False))) == 1

    # Crooked black-gutter flashback scan (including shaded panels) MUST rescue end-to-end!
    im_blk, _ = make_grid_page(rows=3, cols=2, gutter_tone=0, panel_fill=175, border_tone=220)
    tilted_blk = im_blk.rotate(2.2, resample=Image.Resampling.BICUBIC, fillcolor=0)
    ang_blk = estimate_skew_angle(tilted_blk)
    assert -2.7 <= ang_blk <= -1.7, f"Black-gutter skew detection failed: got {ang_blk}"
    canvases_blk = encode_image_to_canvases(image_to_bytes(tilted_blk, "PNG"), EncoderConfig(auto_deskew=True))
    assert len(canvases_blk) >= 3, "Black-gutter skewed scan failed end-to-end deskew rescue"

    # Ultra-tall continuous webtoon strip MUST immediately return 0.0 (never false-rotate!)
    tall_strip = Image.new("L", (240, 10800), 100)
    assert estimate_skew_angle(tall_strip) == 0.0


def test_archive_hygiene_and_natural_sort():
    assert is_valid_archive_image("ch01/001.jpg")
    assert is_valid_archive_image("page_10.WEBP")
    assert not is_valid_archive_image("__MACOSX/ch01/._001.jpg")
    assert not is_valid_archive_image("__MACOSX/001.jpg")
    assert not is_valid_archive_image(".hidden/001.png")
    assert not is_valid_archive_image("folder/.DS_Store")
    assert not is_valid_archive_image("folder/")
    assert not is_valid_archive_image("ComicInfo.xml")

    names = ["ch10.cbz", "ch2.cbz", "ch1.cbz", "ch20.cbz"]
    assert sorted(names, key=natural_sort_key) == ["ch1.cbz", "ch2.cbz", "ch10.cbz", "ch20.cbz"]
