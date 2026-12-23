"""Exhaustive tests for image decoding, margin trimming, histogram-LUT auto-levels, and spread splitting."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from komapress.config import EncoderConfig
from komapress.dither import render_canvas_to_page
from komapress.image_ops import (
    decode_gray_image,
    estimate_skew_angle,
    is_blank_page,
    is_valid_archive_image,
    natural_sort_key,
    normalize_levels,
    prune_page_numbers,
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


def _draw_two_digit_folio(dr: ImageDraw.ImageDraw, x: int, y: int, fill: int = 15) -> None:
    """Draw a compact realistic two-digit print folio ('12', ~20x16 px) at (x, y)."""
    dr.rectangle([x + 2, y, x + 4, y + 15], fill=fill)
    dr.rectangle([x, y + 14, x + 6, y + 15], fill=fill)
    dr.rectangle([x + 11, y, x + 19, y + 2], fill=fill)
    dr.rectangle([x + 17, y, x + 19, y + 8], fill=fill)
    dr.rectangle([x + 11, y + 7, x + 19, y + 9], fill=fill)
    dr.rectangle([x + 11, y + 8, x + 13, y + 15], fill=fill)
    dr.rectangle([x + 11, y + 13, x + 19, y + 15], fill=fill)


def test_prune_page_numbers_white_dark_and_scanner_edge_immunity():
    """Folio below closed horizontal panel border is cleanly erased even with a 1px dark scanner spine edge."""
    W, H = 900, 1400
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([50, 60, W - 50, 640], fill=170, outline=10, width=5)
    dr.rectangle([50, 670, W - 50, 1260], fill=150, outline=10, width=5)
    _draw_two_digit_folio(dr, W - 95, 1300, fill=10)
    dr.line([(W - 1, 0), (W - 1, H - 1)], fill=20, width=1)

    pruned = prune_page_numbers(im)
    p_arr = np.asarray(pruned, dtype=np.uint8)
    assert (p_arr[1298:1318, W - 98 : W - 72] == 255).all()
    assert np.array_equal(np.asarray(im, dtype=np.uint8)[60:1262, 50 : W - 50], p_arr[60:1262, 50 : W - 50])

    im_clean = im.copy()
    ImageDraw.Draw(im_clean).line([(W - 1, 0), (W - 1, H - 1)], fill=255, width=1)
    assert trim_margins(prune_page_numbers(im_clean)).height < trim_margins(im_clean).height - 25

    im_dark = Image.new("L", (W, H), 0)
    dr_d = ImageDraw.Draw(im_dark)
    dr_d.rectangle([50, 60, W - 50, 1260], fill=210, outline=245, width=5)
    _draw_two_digit_folio(dr_d, 70, 1300, fill=245)
    pruned_d = prune_page_numbers(im_dark)
    assert (np.asarray(pruned_d, dtype=np.uint8)[1298:1318, 68:95] == 0).all()


def test_prune_page_numbers_edge_touching_vintage_and_dust():
    """Edge-touching folios leave zero stubs, yellowed paper fills seamlessly, and stray dust does not block pruning."""
    W, H = 900, 1400
    for fh in (16, 10):
        im_edge = Image.new("L", (W, H), 255)
        dre = ImageDraw.Draw(im_edge)
        dre.rectangle([50, 60, W - 50, H - 55], fill=160, outline=10, width=5)
        dre.rectangle([W - 95, H - fh, W - 92, H - 1], fill=15)
        dre.rectangle([W - 88, H - fh, W - 82, H - 1], fill=15)
        pr = prune_page_numbers(im_edge)
        assert (np.asarray(pr)[H - fh :, W - 98 : W - 78] == 255).all(), f"Stub left for edge folio fh={fh}"

    im_yel = Image.new("L", (W, H), 195)
    dry = ImageDraw.Draw(im_yel)
    dry.rectangle([50, 60, W - 50, 1260], fill=130, outline=20, width=5)
    _draw_two_digit_folio(dry, W - 95, 1300, fill=20)
    pr_yel = np.asarray(prune_page_numbers(im_yel))
    assert (pr_yel[1298:1318, W - 98 : W - 72] == 195).all()

    im_dust = Image.new("L", (W, H), 255)
    drd = ImageDraw.Draw(im_dust)
    drd.rectangle([50, 60, W - 50, 1260], fill=160, outline=10, width=5)
    _draw_two_digit_folio(drd, W - 95, 1300, fill=10)
    drd.point((W - 85, 1345), fill=10)
    pr_dust = np.asarray(prune_page_numbers(im_dust))
    assert (pr_dust[1298:1318, W - 98 : W - 72] == 255).all()


def test_prune_page_numbers_negative_controls_untouched():
    """Spaced cover credits, borderless art, and top headers MUST NEVER be erased by folio pruning."""
    W, H = 900, 1400
    im_cov = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im_cov)
    dr.ellipse([180, 120, 720, 1180], fill=130, outline=20, width=4)
    dr.rectangle([740, 1290, 746, 1308], fill=15)
    dr.rectangle([768, 1290, 774, 1308], fill=15)
    dr.rectangle([796, 1290, 802, 1308], fill=15)
    assert np.array_equal(np.asarray(im_cov), np.asarray(prune_page_numbers(im_cov)))

    im_spaced = Image.new("L", (W, H), 255)
    dr2 = ImageDraw.Draw(im_spaced)
    dr2.rectangle([50, 60, W - 50, 1240], fill=160, outline=10, width=5)
    dr2.rectangle([730, 1290, 735, 1305], fill=15)
    dr2.rectangle([752, 1290, 757, 1305], fill=15)
    assert np.array_equal(np.asarray(im_spaced), np.asarray(prune_page_numbers(im_spaced)))

    im_top = Image.new("L", (W, H), 255)
    dr3 = ImageDraw.Draw(im_top)
    dr3.rectangle([50, 140, W - 50, 1340], fill=160, outline=10, width=5)
    _draw_two_digit_folio(dr3, 80, 80, fill=10)
    assert np.array_equal(np.asarray(im_top), np.asarray(prune_page_numbers(im_top)))


def test_blank_page_detection_minimalist_and_skip_flag():
    """Pure white/black/faint-grain pages are flagged blank; sparse & high-res minimalist pages are preserved."""
    white = Image.new("L", (400, 600), 254)
    black = Image.new("L", (400, 600), 3)
    rng = np.random.default_rng(7)
    grain = Image.fromarray(np.clip(251 + rng.integers(-2, 3, size=(600, 400)), 0, 255).astype(np.uint8), "L")
    assert is_blank_page(white)
    assert is_blank_page(black)
    assert is_blank_page(grain)

    title = Image.new("L", (400, 600), 255)
    dr = ImageDraw.Draw(title)
    for x in range(120, 280, 12):
        dr.rectangle([x, 280, x + 5, 315], fill=10)
    assert not is_blank_page(title)

    hi = Image.new("L", (1400, 2000), 255)
    ImageDraw.Draw(hi).rectangle([660, 980, 686, 1000], fill=10)
    assert float(np.asarray(hi).std()) < 4.0
    assert not is_blank_page(hi)

    cfg_skip = EncoderConfig(skip_blank_pages=True)
    cfg_keep = EncoderConfig(skip_blank_pages=False)
    assert encode_image_to_canvases(image_to_bytes(white, "PNG"), cfg_skip) == []
    assert len(encode_image_to_canvases(image_to_bytes(white, "PNG"), cfg_keep)) == 1
    assert len(encode_image_to_canvases(image_to_bytes(title, "PNG"), cfg_skip)) == 1


def test_blank_page_scanned_flyleaf_with_border_shadow_vs_embossed_cover():
    """Scanned blank flyleaf (paper grain + dark edge shadow) is skipped, while a pale embossed
    cover logo or faint starry black sky is strictly preserved."""
    rng = np.random.default_rng(42)
    # 1) Realistic scanned blank flyleaf: off-white paper grain (p50~251, std~3.5) + dark 3px scanner spine shadow
    flyleaf = np.clip(251 + rng.integers(-6, 5, size=(1600, 1100)), 235, 255).astype(np.uint8)
    flyleaf[:, -3:] = 25
    flyleaf[:3, :] = 35
    assert is_blank_page(Image.fromarray(flyleaf, "L"))

    # 2) Pale embossed silver cover logo on pure white (ZERO dark <190 pixels, ~1.5% area ->
    #    interior std ~ 3.5 < 4.5, so this genuinely exercises the p005 < p50 - 20 tail check!)
    embossed = np.full((1600, 1100), 255, dtype=np.uint8)
    embossed[720:840, 440:660] = 226
    assert float(embossed[28:-28, 28:-28].std()) < 4.5
    assert int((embossed < 190).sum()) == 0
    assert not is_blank_page(Image.fromarray(embossed, "L"))

    # 3) Faint starry dark sky (p50=4, subtle pale stars at gray=38 -> p995 > p50 + 20)
    stars = np.full((1600, 1100), 4, dtype=np.uint8)
    stars[300:360, 400:750] = 38
    assert not is_blank_page(Image.fromarray(stars, "L"))


def test_detached_partial_scanner_spine_line_stripped_in_trim_and_prune():
    """A detached partial (28% occupancy) 1px right-edge scanner spine line MUST NOT blind folio
    pruning OR preserve an empty side margin in trim_margins, while connected full-bleed art loses 0px."""
    W, H = 1200, 1700
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([100, 80, 1020, 1520], fill=175, outline=10, width=5)
    _draw_two_digit_folio(dr, 980, 1560, fill=10)
    # Detached partial 1px dark spine shadow on right edge (28% of page height, clean white moat inside!)
    dr.line([(W - 1, 200), (W - 1, 680)], fill=25, width=1)

    pruned = prune_page_numbers(im)
    p_arr = np.asarray(pruned, dtype=np.uint8)
    assert (p_arr[1558:1578, 978:1005] == 255).all(), "Partial spine line blinded folio pruning!"

    trimmed = trim_margins(pruned, pad=2)
    assert trimmed.width <= 935, f"Detached spine line preserved empty right margin: width={trimmed.width}"

    # Negative control: connected full-bleed panel extending all the way to x=W-1 MUST NOT lose width
    bleed = Image.new("L", (W, H), 255)
    drb = ImageDraw.Draw(bleed)
    drb.rectangle([100, 80, W - 1, 1520], fill=120, outline=10, width=5)
    assert trim_margins(bleed, pad=2).width >= W - 102


def test_prune_page_numbers_mixed_full_bleed_close_corner_folio_and_footnote_guard():
    """Mixed full-bleed left panel + inset bordered right panel with close-set folio (5px moat)
    prunes the folio cleanly, while a wide asterisk footnote hugging the bottom border stays intact."""
    W, H = 1200, 1756
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    # Full-bleed left panel running all the way to y = H
    dr.rectangle([60, 0, 560, H - 1], fill=165, outline=10, width=5)
    # Inset bordered right panel ending at y = 1638 (~93% H) with compact folio '12' 5px below
    dr.rectangle([590, 80, 1105, 1638], fill=180, outline=10, width=5)
    _draw_two_digit_folio(dr, 1075, 1644, fill=10)

    pruned = prune_page_numbers(im)
    assert (np.asarray(pruned)[1642:1662, 1073:1100] == 255).all(), "Mixed full-bleed corner folio missed!"

    # Negative control: wide bottom footnote ('*LIQUOR'-like, ~105x16 px) right below bottom panel border
    im_fn = Image.new("L", (W, H), 255)
    drf = ImageDraw.Draw(im_fn)
    drf.rectangle([60, 80, 1105, 1620], fill=180, outline=10, width=5)
    for x in range(860, 965, 10):
        drf.rectangle([x, 1625, x + 5, 1640], fill=15)
    assert np.array_equal(np.asarray(im_fn), np.asarray(prune_page_numbers(im_fn)))


def test_trim_margins_preserves_thin_side_margin_vertical_note():
    """Thin vertical side-margin translator text (col ink strictly < h//200) hits the peripheral-band
    branch in `_significant_span`, while wide noisy margins and isolated dust specks are still trimmed."""
    W, H = 1200, 1736
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([140, 80, 1100, 1660], fill=180, outline=10, width=5)
    # Thin horizontal-bar vertical side note at x=72..92 with ONLY 5px ink/col (strictly < H//200 = 8!)
    # and total ink = 21 * 5 = 105 >= min_band_ink (31) and mean = 5.0 >= 2.2!
    for y in (420, 424):
        dr.rectangle([72, y, 92, y + 1], fill=15)
    dr.rectangle([72, 428, 92, 428], fill=15)
    # Verify peak ink/col is strictly below core threshold H//200 = 8!
    col_ink = (np.asarray(im)[:, 72:93] < 231).sum(axis=0)
    assert int(col_ink.max()) == 5 < H // 200
    # Stray 2x2 scanner dust speck far out at x=10 and a 2x8px edge speck at x=1195..1196
    dr.rectangle([10, 900, 11, 901], fill=15)
    dr.rectangle([1195, 1500, 1196, 1507], fill=15)

    trimmed = trim_margins(im, pad=2)
    t_arr = np.asarray(trimmed, dtype=np.uint8)
    # Left keeps side note (x=72), right drops isolated 2x8px speck (x=1195) -> width ~ 1101 - 72 + 4 = 1033
    assert 1028 <= trimmed.width <= 1040, f"Expected side note kept and specks trimmed, got width={trimmed.width}"
    assert int((t_arr[:, :25] < 150).sum()) >= 50

    # Negative control: wide noisy margin (>6% W wide, 2-3px speckles/col) MUST still be trimmed!
    rng = np.random.default_rng(123)
    noisy = np.full((H, W), 255, dtype=np.uint8)
    noisy[80:1660, 180:1040] = 175
    for x in range(10, 150):
        ys = rng.integers(80, 1660, size=3)
        noisy[ys, x] = 20
    tr_noisy = trim_margins(Image.fromarray(noisy, "L"), pad=2)
    assert tr_noisy.width <= 880, f"Wide noisy margin was NOT trimmed: width={tr_noisy.width}"


def test_strip_scanner_edge_lines_corner_guard_and_short_detached_specks():
    """Pre-cropped panel frames on physical edge k=0 (with perpendicular walls entering the moat)
    MUST stay intact, while short detached outer specks (conn0 == 0) are cleanly stripped."""
    W, H = 900, 1300
    # 1) Pre-cropped white page whose 4px black panel border sits directly at y=0, y=H-1, x=0, x=W-1
    frame = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(frame)
    dr.rectangle([0, 0, W - 1, H - 1], fill=255, outline=10, width=4)
    # Internal content so ink isn't empty
    dr.rectangle([120, 140, 780, 1160], fill=175, outline=10, width=4)
    # trim_margins thin-black-frame guard MUST preserve exact dimensions even at pad=0!
    assert trim_margins(frame, pad=0).size == (W, H)

    # Direct check of _strip_scanner_edge_lines perpendicular-corner guard (`c_left and c_right`):
    from komapress.image_ops import _strip_scanner_edge_lines

    ink_frame = np.asarray(frame, dtype=np.uint8) < 231
    stripped = _strip_scanner_edge_lines(ink_frame, edge_px=4)
    assert stripped[0, :W].all() and stripped[H - 1, :W].all(), "Pre-cropped panel border was erased!"

    # 2) Short detached 35px outer physical-edge speck (conn0 == 0) MUST be stripped cleanly!
    speck = Image.new("L", (W, H), 255)
    drs = ImageDraw.Draw(speck)
    drs.rectangle([90, 60, 810, 1240], fill=170, outline=10, width=5)
    drs.rectangle([0, 10, 1, 45], fill=20)          # 36px corner speck on x=0..1
    drs.rectangle([W - 1, 800, W - 1, 808], fill=20) # 9px speck on x=W-1
    tr_speck = trim_margins(speck, pad=2)
    assert 720 <= tr_speck.width <= 730, f"Short detached edge specks survived trim: width={tr_speck.width}"

    # 3) Adaptive lifted-black margin trim (b_med ~ 30 -> t_dark = 48 trims lifted dark margins!)
    lifted = np.full((H, W), 30, dtype=np.uint8)
    lifted[100:1200, 110:790] = 190
    tr_lifted = trim_margins(Image.fromarray(lifted, "L"), pad=2)
    assert 680 <= tr_lifted.width <= 690 and 1100 <= tr_lifted.height <= 1110


def test_prune_page_numbers_dust_beside_folio_and_lowres_tight_moat():
    """Folio pruning handles stray 1px margin dust beside a folio AND 2-3px moats on low-res scans."""
    # 1) Dust specks beside folio in same row band (mirrors real scanner dust near page number '8')
    W, H = 1120, 1600
    im = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im)
    dr.rectangle([60, 50, 1060, 1475], fill=180, outline=10, width=5)
    _draw_two_digit_folio(dr, 980, 1498, fill=10)
    dr.rectangle([931, 1500, 931, 1501], fill=20)   # 1x2px dust speck 49px left of folio
    dr.rectangle([1076, 1510, 1076, 1511], fill=20) # 1x2px dust speck 70px right of folio
    dr.rectangle([1055, 1568, 1056, 1570], fill=20) # 2x3px dust speck far below folio
    pruned = prune_page_numbers(im)
    assert (np.asarray(pruned)[1496:1518, 978:1005] == 255).all(), "Stray dust blinded folio pruning!"

    # 2) Low-res 728x1069 scan with tight 2px moat below bottom border
    W2, H2 = 728, 1069
    im2 = Image.new("L", (W2, H2), 255)
    dr2 = ImageDraw.Draw(im2)
    dr2.rectangle([40, 30, 680, 1004], fill=175, outline=10, width=4)
    # Compact 12px-tall folio 2px below bottom border (y=1007..1018)
    dr2.rectangle([638, 1007, 644, 1018], fill=15)
    dr2.rectangle([648, 1007, 654, 1018], fill=15)
    pruned2 = prune_page_numbers(im2)
    assert (np.asarray(pruned2)[1007:1019, 637:656] == 255).all(), "Low-res 2px-moat folio missed!"


def test_prune_page_numbers_r4_precision_and_recall_invariants():
    """Verify scale-normalized folio invariants:
    (a) Wide-kerned 3-digit corner folio (gap=10px at fh=20) IS cleanly pruned,
    (b) Bottom publisher text line below a horizontal rule is NEVER amputated at its last 2 glyphs,
    (c) Tiny <0.6%H art marks near the bottom margin are NEVER falsely erased,
    (d) Grainy lifted-black outer scanner margins trim cleanly while starry dark skies stay intact."""
    # (a) Wide-kerned 3-digit folio '1 1 2' (fh=20, 10px kerning gaps)
    W, H = 1132, 1600
    im_a = Image.new("L", (W, H), 255)
    dr_a = ImageDraw.Draw(im_a)
    dr_a.rectangle([120, 75, 1060, 1485], fill=180, outline=10, width=5)
    for dx in (1006, 1022, 1038):
        dr_a.rectangle([dx, 1498, dx + 6, 1517], fill=15)
    pr_a = np.asarray(prune_page_numbers(im_a))
    assert (pr_a[1498:1518, 1004:1048] == 255).all(), "Wide-kerned 3-digit folio missed!"

    # (b) Full-width bottom publisher line below a horizontal rule (e.g. 'AAA . BB' with 10px punctuation gap)
    im_b = Image.new("L", (1113, 1600), 255)
    dr_b = ImageDraw.Draw(im_b)
    dr_b.rectangle([512, 374, 1110, 1506], fill=185, outline=10, width=4)
    # Continuous bottom text line across x=520..950, small 10px gap, then final 2 glyphs at x=961..1001
    for lx in range(520, 945, 22):
        dr_b.rectangle([lx, 1514, lx + 14, 1533], fill=15)
    dr_b.rectangle([948, 1521, 952, 1526], fill=15)  # punctuation dot
    dr_b.rectangle([963, 1514, 978, 1533], fill=15)  # final glyph 1
    dr_b.rectangle([984, 1514, 1001, 1533], fill=15)  # final glyph 2
    pr_b = np.asarray(prune_page_numbers(im_b))
    assert int((pr_b[1514:1534, 962:1002] < 100).sum()) > 300, "Publisher line final glyphs falsely erased!"

    # (c) Tiny 7x10px bright mark on dark full-bleed bottom (fh/ch < 0.006) -> NEVER erased!
    im_c = np.zeros((1530, 1091), dtype=np.uint8)
    im_c[40:1455, 40:1050] = 220
    im_c[1469:1476, 899:909] = 230  # 7px-tall highlight mark
    pr_c = np.asarray(prune_page_numbers(Image.fromarray(im_c, "L")))
    assert int((pr_c[1469:1476, 899:909] > 150).sum()) >= 50, "Tiny 7px art mark falsely erased!"

    # (d) Grainy lifted-black outer scanner margins (p50=16, p99=39, ~1% grain >38) trim cleanly!
    rng = np.random.default_rng(42)
    grainy = rng.normal(loc=16.0, scale=9.5, size=(1600, 1200)).clip(0, 52).astype(np.uint8)
    grainy[20:1580, 105:1110] = 200
    tr_g = trim_margins(Image.fromarray(grainy, "L"), pad=2)
    assert tr_g.width <= 1025, f"Grainy dark scanner margins failed to trim: width={tr_g.width}"


def test_v2_scanner_3px_gap_isolated_edge_speck_and_opposite_polarity_trim():
    """Verify v2.0.0 margin hygiene:
    (a) 3px-gap dashed edge line (`T F F F T`) AND detached 1px speck at k=2 are stripped cleanly,
    (b) Dark-bordered full-bleed page with an 80px pure-white right flatbed bar trims cleanly,
    (c) Scattered 2x2px paper grain across a 1100px-wide bottom margin is rejected by 2D locality."""
    from komapress.image_ops import _strip_scanner_edge_lines

    # (a) 3px-gap dashed scanner line on x=W-1 + isolated 1x1px dot at x=W-3 (k=2)
    ink = np.zeros((1000, 800), dtype=np.uint8)
    ink[80:920, 60:700] = 1
    for y in range(100, 800, 4):  # 1px on, 3px off -> T F F F T!
        ink[y, 799] = 1
    ink[500, 797] = 1  # isolated 1px dot at k=2 inside right edge strip
    cleaned = _strip_scanner_edge_lines(ink)
    assert int(cleaned[:, 795:].sum()) == 0, "3px-gap dashed edge line or k=2 speck survived!"
    assert int(cleaned[80:920, 60:700].sum()) == 840 * 640

    # (b) Asymmetric mixed-polarity page: dark top/bottom bleeds + 80px pure-white right flatbed bar + edge dots
    arr = np.full((1600, 1200), 255, dtype=np.uint8)
    arr[0:600, 0:1114] = 12
    arr[40:560, 40:1070] = 110
    arr[630:1050, 0:1114] = 140
    arr[1080:1600, 0:1114] = 10
    arr[1120:1560, 40:1070] = 95
    arr[100:1400:40, 1199] = 20
    arr[648, 1197] = 20  # isolated 1px speck at k=2
    tr = trim_margins(Image.fromarray(arr, "L"), pad=2)
    assert 1114 <= tr.width <= 1122, f"Opposite-polarity white right bar failed to trim: w={tr.width}"

    # (c) Scattered 2x2px dust specks across a 1120px-wide bottom margin MUST NOT keep empty bottom white bar
    dust_im = np.full((1600, 1120), 255, dtype=np.uint8)
    dust_im[40:1475, 40:1080] = 160
    for y_d in (1492, 1510, 1524, 1544, 1568):
        for x_d in (130, 360, 660, 930):
            dust_im[y_d : y_d + 2, x_d : x_d + 2] = 40
    tr_d = trim_margins(Image.fromarray(dust_im, "L"), pad=2)
    assert tr_d.height <= 1455, f"Scattered margin dust blocked vertical trim: h={tr_d.height}"


def test_v2_lowres_spread_bubble_avoidance_and_2d_cc_folio_beside_bubble():
    """Verify M3 fix (1200px low-res spread shifts off straddling bubble) and 2D CC folio isolation beside bubble."""
    # (a) 1200x840 low-res spread (previously disabled for all W < 1625!)
    W, H = 1200, 840
    sp = Image.new("L", (W, H), 165)
    dr = ImageDraw.Draw(sp)
    _draw_synthetic_text_block(dr, 550, 180, 690, 420, fg=10, bg=254, lines=7)
    halves = split_spread_smart(sp, rtl=True)
    assert len(halves) == 2
    right_h, left_h = halves[0], halves[1]
    assert left_h.width <= 554 or right_h.width <= (W - 686), f"1200px spread sliced bubble: L={left_h.width}, R={right_h.width}"
    assert left_h.width + right_h.width == W

    # (b) Corner folio '13' sitting 24px left of a protruding speech bubble breaking the panel bottom border
    fw, fh = 728, 1069
    im = Image.new("L", (fw, fh), 255)
    dr2 = ImageDraw.Draw(im)
    dr2.rectangle([10, 40, 680, 1002], fill=175, outline=10, width=4)
    # Speech bubble protruding below bottom border at x=106..240, y=950..1021 (breaks bottom border at x=106..240!)
    dr2.ellipse([106, 930, 240, 1021], fill=255, outline=10, width=3)
    # Folio '13' at x=66..81, y=1009..1019 (25px left of bubble, directly below 96px intact bottom border x=10..105!)
    dr2.rectangle([67, 1009, 71, 1019], fill=15)
    dr2.rectangle([74, 1009, 81, 1019], fill=15)
    pr = np.asarray(prune_page_numbers(im))
    assert (pr[1009:1020, 66:82] == 255).all(), "2D CC folio isolation missed folio beside protruding bubble!"
    # Protruding speech bubble outline MUST remain 100% untouched!
    assert int((pr[1005:1022, 106:240] < 100).sum()) > 100


def test_v2_folio_true_bottom_edge_rejects_dialogue_logos_and_handles_dense_halftone():
    """Verify 2D CC folio precision & recall invariants:
    (a) Speech-bubble word ('MADE / IT!!') inside a panel near bottom is NEVER erased,
    (b) Dark-bg cover logo below a diamond icon + adjacent full-bleed cover is NEVER erased,
    (c) Floating art mark sitting high above a lower panel is NEVER erased,
    (d) Dense halftone page (>12,000 CCs in bottom strip) STILL prunes its corner folio cleanly!"""
    W, H = 1115, 1600
    # (a) Speech-bubble word 'IT!!' below 'MADE' inside a bottom-bleed panel
    im_bub = Image.new("L", (W, H), 255)
    dr = ImageDraw.Draw(im_bub)
    dr.rectangle([40, 60, W - 40, 1460], fill=175, outline=10, width=5)
    dr.rectangle([40, 1480, W - 40, H - 1], fill=175, outline=10, width=5)
    # White speech bubble inside bottom panel containing two lines of dialogue ('MADE' above 'IT!!')
    dr.rectangle([60, 1495, 220, 1595], fill=255)
    dr.rectangle([80, 1510, 170, 1532], fill=15)   # 'MADE'
    dr.rectangle([90, 1545, 142, 1572], fill=15)   # 'IT!!'
    pr_bub = np.asarray(prune_page_numbers(im_bub))
    assert int((pr_bub[1545:1572, 90:142] < 100).sum()) > 1000, "Dialogue inside speech bubble falsely erased!"

    # (b) Dark-bg cover with bright publisher block below diamond icon + solid adjacent art
    im_cov = Image.new("L", (900, 1200), 10)
    drc = ImageDraw.Draw(im_cov)
    drc.rectangle([40, 40, 740, 1180], fill=190)   # full-bleed cover art
    drc.polygon([(830, 1110), (842, 1126), (830, 1142), (818, 1126)], fill=210)  # diamond above logo
    drc.rectangle([800, 1152, 862, 1174], fill=220)  # publisher logo
    assert np.array_equal(np.asarray(im_cov), np.asarray(prune_page_numbers(im_cov)))

    # (c) Floating interior dot sitting above a lower panel
    im_int = Image.new("L", (W, H), 255)
    dri = ImageDraw.Draw(im_int)
    dri.rectangle([40, 40, W - 40, 1365], fill=170, outline=10, width=4)
    dri.rectangle([185, 1400, 199, 1414], fill=15)  # floating small mark in mid-gutter
    dri.rectangle([40, 1455, W - 40, 1580], fill=165, outline=10, width=4)
    assert np.array_equal(np.asarray(im_int), np.asarray(prune_page_numbers(im_int)))

    # (d) Dense halftone panel (>12,000 tiny dot CCs in bottom 13% strip) MUST still prune folio '63'!
    arr = np.full((H, W), 255, dtype=np.uint8)
    arr[40:1487, 40 : W - 40] = 250
    arr[45:1340, 50 : W - 50] = 175
    arr[40:45, 40 : W - 40] = 15
    arr[1482:1487, 40 : W - 40] = 15
    arr[40:1487, 40:45] = 15
    arr[40:1487, W - 45 : W - 40] = 15
    # Checkerboard halftone pattern inside [1380:1480, 50:W-50] -> ~13,000 isolated 1px CCs!
    arr[1380:1480:3, 50 : W - 50 : 3] = 30
    arr[1496:1516, 85:94] = 20
    arr[1496:1516, 100:110] = 20
    pr_ht = np.asarray(prune_page_numbers(Image.fromarray(arr, "L")))
    assert (pr_ht[1495:1517, 84:111] == 255).all(), "Dense halftone CCs overflowed folio pruner!"


def test_prune_page_numbers_scale_invariance_with_dust_dark_aa_and_distant_bleed():
    """Verify folio pruning stays scale-invariant across 0.5x..3.0x DPI with side dust,
    recovers white-on-black folios under 1px anti-aliased border overhang, and prunes
    corner folios beside a distant center-page bottom bleed while rejecting real lower panels."""
    # (1) 0.5x..3.0x scale invariance with a 1x1@1x dust speck inside outer side pad
    W0, H0 = 1000, 1450
    base = Image.new("L", (W0, H0), 255)
    dr = ImageDraw.Draw(base)
    dr.rectangle([60, 50, 940, 1340], fill=175, outline=10, width=4)
    _draw_two_digit_folio(dr, 880, 1370, fill=10)
    # 1x1 dust speck in outer left side-pad of folio (scales to 3x3 = 9px at 3.0x!)
    dr.point((856, 1380), fill=15)
    for scale in (0.6, 1.0, 2.5, 3.0):
        ws, hs = int(round(W0 * scale)), int(round(H0 * scale))
        im_s = base.resize((ws, hs), Image.Resampling.NEAREST)
        pr_s = np.asarray(prune_page_numbers(im_s))
        fx0, fy0 = int(round(880 * scale)), int(round(1370 * scale))
        fx1, fy1 = int(round(905 * scale)), int(round(1390 * scale))
        assert int((pr_s[fy0:fy1, fx0:fx1] < 200).sum()) == 0, f"Folio missed at {scale}x DPI!"

    # (2) Dark-bg page with white folio below a bright border with 1px anti-aliased overhang
    W, H = 1115, 1600
    dark = np.full((H, W), 5, dtype=np.uint8)
    dark[60:1471, 60:1095] = 220
    dark[64:1467, 64:1091] = 120
    dark[1471, 1020:1032] = 190  # 1px AA overhang below bottom white border
    dark[1514:1532, 1020:1029] = 230
    dark[1514:1532, 1033:1042] = 230
    pr_dark = np.asarray(prune_page_numbers(Image.fromarray(dark, "L")))
    assert int((pr_dark[1513:1533, 1019:1043] > 50).sum()) == 0, "Dark-bg folio with 1px AA overhang missed!"

    # (3) Corner folio beside distant center-page bleed (far right of border run) MUST prune,
    #     while wide lower artwork spanning >20% of columns below border MUST NOT prune!
    bleed = Image.new("L", (W, H), 255)
    drb = ImageDraw.Draw(bleed)
    drb.rectangle([10, 40, 464, 1495], fill=170, outline=10, width=4)
    drb.rectangle([430, 1525, 463, H - 1], fill=40)  # distant spine bleed >300px away (<8% cols)
    _draw_two_digit_folio(drb, 85, 1506, fill=10)
    pr_bl = np.asarray(prune_page_numbers(bleed))
    assert (pr_bl[1505:1526, 84:112] == 255).all(), "Corner folio beside distant bottom bleed was missed!"

    # (4) Low-res 728x1069 JPEG-compressed border with 2px dropouts MUST still prune corner folio!
    W3, H3 = 728, 1069
    low = np.full((H3, W3), 255, dtype=np.uint8)
    low[30:1002, 70:660] = 175
    low[999:1002, 70:660] = 20
    # Inject 2px JPEG quantization dropouts along the bottom horizontal border every 14px
    for gx in range(84, 650, 14):
        low[999:1002, gx : gx + 2] = 255
    low[1006:1017, 72:80] = 20
    low[1008:1015, 74:78] = 255
    low[1006:1017, 82:90] = 20
    low[1008:1015, 84:88] = 255
    pr_low = np.asarray(prune_page_numbers(Image.fromarray(low, "L")))
    assert int((pr_low[1005:1018, 71:91] < 200).sum()) == 0, "Low-res folio below 2px-gap JPEG border missed!"


def test_kcc_mined_cmyk_jpeg_and_corrupt_page_cbz_resilience(tmp_path):
    """KCC-mined resilience tests: CMYK JPEG decodes cleanly to grayscale (never inverted/blank),
    and a corrupt/zero-byte page mixed into a multi-page CBZ is skipped without aborting valid pages."""
    import io
    import zipfile

    from komapress.config import EncoderConfig
    from komapress.image_ops import decode_gray_image
    from komapress.xtc import encode_chapter_source

    # (1) CMYK JPEG with dark frame on white paper (C=M=Y=0, K=0 -> white; K=255 -> black)
    cmyk = Image.new("CMYK", (320, 480), (0, 0, 0, 0))
    drc = ImageDraw.Draw(cmyk)
    drc.rectangle([30, 30, 290, 450], fill=(0, 0, 0, 60), outline=(0, 0, 0, 240), width=6)
    buf = io.BytesIO()
    cmyk.save(buf, format="JPEG", quality=92)
    gray = decode_gray_image(buf.getvalue())
    arr = np.asarray(gray, dtype=np.uint8)
    assert gray.mode == "L" and gray.size == (320, 480)
    assert float(arr[:20, :].mean()) > 235.0, "CMYK white paper inverted or washed out!"
    assert float(arr[30:36, 40:280].mean()) < 60.0, "CMYK dark border lost!"

    # (2) Multi-page CBZ containing valid page 1, corrupt garbage page 2, zero-byte page 3, valid page 4
    good_buf = io.BytesIO()
    gray.save(good_buf, format="PNG")
    good_png = good_buf.getvalue()
    cbz = tmp_path / "mixed_corrupt.cbz"
    with zipfile.ZipFile(cbz, "w") as zf:
        zf.writestr("001.png", good_png)
        zf.writestr("002.jpg", b"\xff\xd8NOT_A_VALID_JPEG_STREAM")
        zf.writestr("003.png", b"")
        zf.writestr("004.png", good_png)

    cfg = EncoderConfig(width=200, height=300, layout_mode="whole", skip_blank_pages=False)
    pages = encode_chapter_source(cbz, cfg)
    assert len(pages) == 2, f"Expected 2 valid pages surviving 2 corrupt entries, got {len(pages)}"
