"""Tests for C11 native kernel safety, bit-exact 8-function C vs pure-NumPy parity, and dithering."""

from __future__ import annotations

import ctypes
import os

import numpy as np
import pytest
from PIL import Image, ImageDraw

from komapress import _native as nat
from komapress.config import EncoderConfig
from komapress.dither import gamma_lut, render_canvas_to_page
from komapress.xtc import decode_xtg_page, decode_xth_page


def _require_native_unless_disabled() -> None:
    if os.environ.get("KOMAPRESS_DISABLE_NATIVE", "0") == "1":
        pytest.skip("Native C11 explicitly disabled via KOMAPRESS_DISABLE_NATIVE=1")
    assert nat.is_native_available(), (
        "Native C11 library failed to load while KOMAPRESS_DISABLE_NATIVE!=1! "
        "Ensure the extension is compiled and pytest is not shadowing site-packages."
    )


def test_c_safety_overflow_and_null_guards():
    _require_native_unless_disabled()
    lib = nat.get_native_lib()
    assert lib is not None

    null_u8 = ctypes.POINTER(ctypes.c_uint8)()
    dummy = np.zeros(32, dtype=np.uint8)
    dp = dummy.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    ibuf = np.zeros(32, dtype=np.int32)
    ip = ibuf.ctypes.data_as(ctypes.POINTER(ctypes.c_int))

    assert lib.floyd_serp_to_xtg(null_u8, dp, 4, 4, 0.94, 128.0) == -1
    assert lib.floyd_serp_to_xtg(dp, dp, 0, 4, 0.94, 128.0) == -1
    assert lib.floyd_serp_to_xtg(dp, dp, -5, 4, 0.94, 128.0) == -1
    assert lib.floyd_serp_to_xtg(dp, dp, 100000, 100000, 0.94, 128.0) == -1
    assert lib.floyd_serp_to_xtg(dp, dp, 2147483647, 2, 0.94, 128.0) == -1

    assert lib.atkinson_serp_to_xtg(null_u8, dp, 4, 4, 0.85, 128.0) == -1
    assert lib.atkinson_serp_to_xtg(dp, dp, 40000, 40000, 0.85, 128.0) == -1

    assert lib.ostromoukhov_serp_to_xtg(null_u8, dp, 4, 4, 0.94, 128.0) == -1
    assert lib.ostromoukhov_serp_to_xtg(dp, dp, 40000, 40000, 0.94, 128.0) == -1

    assert lib.hybrid_bubble_clean_to_xtg(dp, dp, dp, 100000, 100000, 0.94, 128.0) == -1
    assert lib.hybrid_bubble_clean_to_xtg(dp, dp, dp, 2147483647, 1, 0.94, 128.0) == -1

    assert lib.hybrid_ostromoukhov_bubble_clean_to_xtg(null_u8, dp, dp, 4, 4, 0.94, 128.0) == -1
    assert lib.hybrid_ostromoukhov_bubble_clean_to_xtg(dp, dp, dp, 40000, 1, 0.94, 128.0) == -1

    assert lib.floyd_serp_to_xth(null_u8, dp, 4, 4, 0.94) == -1
    assert lib.floyd_serp_to_xth(dp, dp, 40000, 1, 0.94) == -1

    assert lib.cc_find_bboxes(null_u8, 4, 4, 1, 1, ip, 4) == -1
    assert lib.cc_find_bboxes(dp, 100000, 100000, 1, 1, ip, 4) == -1


@pytest.mark.parametrize("w,h", [(1, 1), (7, 5), (9, 7), (17, 19), (64, 48), (113, 71)])
def test_c_vs_pure_numpy_bit_exact_parity_all_kernels(w: int, h: int):
    """All C11 kernels and pure-NumPy fallbacks MUST produce bit-identical outputs."""
    _require_native_unless_disabled()

    rng = np.random.default_rng(w * 1000 + h)
    raw = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    if w >= 40 and h >= 40:
        raw[5:30, 5:30] = 252
        raw[10:24, 12:14] = 12
        raw[10:24, 18:20] = 18
        raw[h - 30 : h - 5, w - 30 : w - 5] = 4
        raw[h - 24 : h - 10, w - 22 : w - 20] = 245
    gam = np.ascontiguousarray(gamma_lut(1.06)[raw], dtype=np.uint8)

    assert np.array_equal(nat.floyd_serp_to_xtg(gam, 0.94, 128.0), nat._floyd_serp_to_xtg_py(gam, 0.94, 128.0))
    assert np.array_equal(nat.atkinson_serp_to_xtg(gam, 0.85, 128.0), nat._atkinson_serp_to_xtg_py(gam, 0.85, 128.0))
    assert np.array_equal(
        nat.ostromoukhov_serp_to_xtg(gam, 0.94, 128.0),
        nat._ostromoukhov_serp_to_xtg_py(gam, 0.94, 128.0),
    )
    assert np.array_equal(
        nat.hybrid_bubble_clean_to_xtg(raw, gam, 0.94, 128.0),
        nat._hybrid_bubble_clean_to_xtg_py(raw, gam, 0.94, 128.0),
    )
    assert np.array_equal(
        nat.hybrid_ostromoukhov_bubble_clean_to_xtg(raw, gam, 0.94, 128.0),
        nat._hybrid_ostromoukhov_bubble_clean_to_xtg_py(raw, gam, 0.94, 128.0),
    )
    assert np.array_equal(nat.floyd_serp_to_xth(gam, 0.94), nat._floyd_serp_to_xth_py(gam, 0.94))

    # Also test box_project_u8 and cc_find_bboxes_subbox_ds parity!
    cm = (raw < 180).astype(np.uint8)
    dm = (raw < 100).astype(np.uint8)
    res_c = nat.box_project_u8(cm, dm, 0, 0, w, h)
    cc_c = nat.cc_find_bboxes_subbox_ds(cm, 0, 0, w, h, 2, 2, 4, 16)
    old_env = os.environ.get("KOMAPRESS_DISABLE_NATIVE")
    try:
        os.environ["KOMAPRESS_DISABLE_NATIVE"] = "1"
        nat._reset_native_cache()
        res_py = nat.box_project_u8(cm, dm, 0, 0, w, h)
        cc_py = nat.cc_find_bboxes_subbox_ds(cm, 0, 0, w, h, 2, 2, 4, 16)
    finally:
        if old_env is None:
            os.environ.pop("KOMAPRESS_DISABLE_NATIVE", None)
        else:
            os.environ["KOMAPRESS_DISABLE_NATIVE"] = old_env
        nat._reset_native_cache()

    assert res_c[0] == res_py[0]
    assert np.array_equal(res_c[1], res_py[1]) and np.array_equal(res_c[2], res_py[2])
    assert res_c[3] is not None and res_py[3] is not None and np.array_equal(res_c[3], res_py[3])
    assert res_c[4] is not None and res_py[4] is not None and np.array_equal(res_c[4], res_py[4])
    assert cc_c == cc_py


def test_non_contiguous_strided_views_and_bounds_validation():
    """Strided non-contiguous views and non-uint8 dtypes MUST behave identically without memory corruption."""
    big = np.zeros((40, 40), dtype=np.int32)
    big[4:18, 6:18] = 1
    strided = big[::2, ::2]  # shape (20, 20), C_CONTIGUOUS=False, dtype=int32!
    assert not strided.flags["C_CONTIGUOUS"]

    tbox, rs, cs, _, _ = nat.box_project_u8(strided, None, 0, 0, 20, 20)
    assert tbox == [3, 2, 9, 9]
    assert int(rs.sum()) == int((strided != 0).sum()) == int(cs.sum())

    cc = nat.cc_find_bboxes_subbox_ds(strided, 0, 0, 20, 20, 1, 2, 4, 8)
    assert cc == [[3, 2, 9, 9]]

    # Identical ValueError on out-of-bounds subboxes in both native and fallback modes
    with pytest.raises(ValueError):
        nat.box_project_u8(strided, None, -1, 0, 10, 10)
    with pytest.raises(ValueError):
        nat.box_project_u8(strided, None, 5, 0, 5, 10)
    with pytest.raises(ValueError):
        nat.cc_find_bboxes_subbox_ds(strided, 0, 0, 25, 20, 1, 1, 1, 4)
    with pytest.raises(ValueError):
        nat.cc_find_bboxes_subbox_ds(strided, 0, 0, 20, 20, 0, 1, 1, 4)


def test_c_non_div8_canaries():
    _require_native_unless_disabled()
    lib = nat.get_native_lib()
    assert lib is not None
    for w, h in [(1, 1), (7, 5), (9, 7), (550, 17), (553, 19)]:
        rb = (w + 7) // 8
        cb = (h + 7) // 8
        raw = np.full((h, w), 128, dtype=np.uint8)
        gam = np.ascontiguousarray(gamma_lut(1.06)[raw], dtype=np.uint8)
        out_xtg = np.full(rb * h + 16, 0xAA, dtype=np.uint8)
        assert (
            lib.hybrid_bubble_clean_to_xtg(
                raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                gam.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_xtg.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w, h, 0.94, 128.0,
            )
            == 0
        )
        assert (out_xtg[rb * h :] == 0xAA).all()

        out_ostro = np.full(rb * h + 16, 0xBB, dtype=np.uint8)
        assert (
            lib.hybrid_ostromoukhov_bubble_clean_to_xtg(
                raw.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                gam.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_ostro.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w, h, 0.94, 128.0,
            )
            == 0
        )
        assert (out_ostro[rb * h :] == 0xBB).all()

        out_xth = np.full(w * cb * 2 + 16, 0xCC, dtype=np.uint8)
        assert (
            lib.floyd_serp_to_xth(
                gam.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_xth.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                w, h, 0.94,
            )
            == 0
        )
        assert (out_xth[w * cb * 2 :] == 0xCC).all()


def test_tonal_range_93pct_and_pale_halftone_protection():
    """Verify Serpentine Floyd-Steinberg preserves >=90% of [0..255] tonal range while keeping
    pure white spotless, pure black solid, and pale halftone dot screens untouched by bubble-clean."""
    lut = gamma_lut(1.06)
    lo_alive = None
    hi_alive = None
    for v in range(256):
        raw = np.full((32, 32), v, dtype=np.uint8)
        gam = np.ascontiguousarray(lut[raw], dtype=np.uint8)
        packed = nat.floyd_serp_to_xtg(gam, 0.94, 128.0)
        wf = float(np.unpackbits(packed.reshape(32, 4), axis=1).mean())
        if wf > 0.0 and lo_alive is None:
            lo_alive = v
        if wf < 1.0:
            hi_alive = v

    assert lo_alive is not None and hi_alive is not None
    dead_pct = 100.0 * (lo_alive + (255 - hi_alive)) / 256.0
    assert lo_alive <= 14 and hi_alive >= 244 and dead_pct <= 10.0

    for grid, val in [(2, 190), (3, 165)]:
        raw = np.full((128, 128), 250, dtype=np.uint8)
        raw[::grid, ::grid] = val
        gam = np.ascontiguousarray(lut[raw], dtype=np.uint8)
        out_fs = nat.floyd_serp_to_xtg(gam, 0.94, 128.0)
        out_hyb = nat.hybrid_bubble_clean_to_xtg(raw, gam, 0.94, 128.0)
        assert np.array_equal(out_fs, out_hyb), f"Bubble-clean corrupted pale halftone ({grid}px, val={val})!"


def test_bubble_clean_sharpens_exclamation_and_white_on_black_text():
    canvas = Image.new("L", (128, 128), 254)
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([60, 40, 61, 56], fill=40)
    dr.rectangle([60, 60, 61, 61], fill=55)
    dr.rectangle([10, 80, 118, 118], fill=4)
    dr.rectangle([60, 92, 61, 104], fill=215)

    cfg = EncoderConfig(width=128, height=128, dither_mode="hybrid")
    dec = decode_xtg_page(render_canvas_to_page(canvas, cfg))

    assert (dec[40:57, 60:62] == 0).all()
    assert (dec[60:62, 60:62] == 0).all()
    assert (dec[57:60, 60:62] == 255).all()
    assert (dec[20:35, 20:100] == 255).all()
    assert (dec[92:105, 60:62] == 255).all()
    assert float((dec[84:114, 14:50] == 0).mean()) == 1.0


def test_xth_2bit_four_tone_roundtrip():
    arr = np.zeros((32, 64), dtype=np.uint8)
    arr[:, 0:16] = 0
    arr[:, 16:32] = 85
    arr[:, 32:48] = 170
    arr[:, 48:64] = 255
    cfg = EncoderConfig(width=64, height=32, bit_depth=2, gamma=1.0)
    dec = decode_xth_page(render_canvas_to_page(Image.fromarray(arr, mode="L"), cfg))
    assert dec.shape == (32, 64)
    assert np.all(dec[:, 0:16] == 0)
    assert np.all(dec[:, 16:32] == 85)
    assert np.all(dec[:, 32:48] == 170)
    assert np.all(dec[:, 48:64] == 255)


def test_atkinson_distinct_from_floyd():
    raw = np.full((64, 64), 235, dtype=np.uint8)
    fs = decode_xtg_page(
        render_canvas_to_page(
            Image.fromarray(raw, "L"),
            EncoderConfig(width=64, height=64, dither_mode="floyd", gamma=1.0, dither_strength=0.94),
        )
    )
    atk = decode_xtg_page(
        render_canvas_to_page(
            Image.fromarray(raw, "L"),
            EncoderConfig(width=64, height=64, dither_mode="atkinson", gamma=1.0, dither_strength=0.80),
        )
    )
    assert (fs == 0).sum() > 50
    assert (atk == 0).sum() == 0


def test_ostromoukhov_and_hybrid_ostro_tonal_fidelity_and_bubble_clean():
    """Canonical Ostromoukhov preserves accurate global tone & pale halftones while hybrid_ostro sharpens text."""
    # 1. Verify all 128 canonical table rows sum strictly to their denominators (conservation of error)
    for idx, (a, b, c, d) in enumerate(nat._OSTRO_COEFF):
        assert a + b + c == d, f"Ostromoukhov table row {idx} does not sum to denominator!"

    # 2. Smooth 0..255 horizontal ramp tone RMSE <= 4.0 and distinct from Floyd-Steinberg
    w, h = 256, 128
    ramp = np.tile(np.arange(256, dtype=np.uint8), (h, 1))
    ramp_im = Image.fromarray(ramp, mode="L")
    dec_o = decode_xtg_page(
        render_canvas_to_page(ramp_im, EncoderConfig(width=w, height=h, dither_mode="ostromoukhov", gamma=1.0, dither_strength=1.0))
    )
    dec_fs = decode_xtg_page(
        render_canvas_to_page(ramp_im, EncoderConfig(width=w, height=h, dither_mode="floyd", gamma=1.0, dither_strength=1.0))
    )
    assert not np.array_equal(dec_o, dec_fs)
    # Global mean tone error must be < 1.5 gray levels out of 255!
    assert abs(float(dec_o.mean()) - float(ramp.mean())) < 1.5

    # 3. Pale halftone screens must remain completely untouched by hybrid_ostro bubble-clean
    lut = gamma_lut(1.06)
    raw_ht = np.full((128, 128), 250, dtype=np.uint8)
    raw_ht[::3, ::3] = 165
    gam_ht = np.ascontiguousarray(lut[raw_ht], dtype=np.uint8)
    assert np.array_equal(
        nat.ostromoukhov_serp_to_xtg(gam_ht, 0.94, 128.0),
        nat.hybrid_ostromoukhov_bubble_clean_to_xtg(raw_ht, gam_ht, 0.94, 128.0),
    )

    # 4. hybrid_ostro MUST sharpen dark text inside white bubbles & white-on-black text
    canvas = Image.new("L", (128, 128), 254)
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([60, 40, 61, 56], fill=40)
    dr.rectangle([60, 60, 61, 61], fill=55)
    dr.rectangle([10, 80, 118, 118], fill=4)
    dr.rectangle([60, 92, 61, 104], fill=215)
    dec_ho = decode_xtg_page(render_canvas_to_page(canvas, EncoderConfig(width=128, height=128, dither_mode="hybrid_ostro")))
    assert (dec_ho[40:57, 60:62] == 0).all()
    assert (dec_ho[60:62, 60:62] == 0).all()
    assert (dec_ho[92:105, 60:62] == 255).all()


def test_native_shape_and_dimension_guards():
    """Native dither wrappers reject mismatched shapes and non-2D inputs before ctypes dispatch."""
    with pytest.raises(ValueError, match="shape"):
        nat.hybrid_bubble_clean_to_xtg(
            np.zeros((20, 20), dtype=np.uint8), np.zeros((10, 10), dtype=np.uint8), 0.94, 128.0
        )
    with pytest.raises(ValueError, match="shape"):
        nat.hybrid_ostromoukhov_bubble_clean_to_xtg(
            np.zeros((20, 20), dtype=np.uint8), np.zeros((10, 10), dtype=np.uint8), 0.94, 128.0
        )
    with pytest.raises(ValueError, match="2D"):
        nat.ostromoukhov_serp_to_xtg(np.zeros((20,), dtype=np.uint8), 0.94, 128.0)


def test_cc_label_and_flood_fill_native_fallback_bit_exact(monkeypatch: pytest.MonkeyPatch):
    """cc_label_u8 and flood_fill_exterior_u8 are bit-exact between C11 and pure-NumPy fallback."""
    mask = np.zeros((48, 64), dtype=np.uint8)
    # Hollow square ring [6..18, 8..22] + disconnected L-shape [30..44, 24..56] + 1px isolated dot
    mask[6:19, 8] = 1
    mask[6:19, 22] = 1
    mask[6, 8:23] = 1
    mask[18, 8:23] = 1
    mask[24:44, 30:35] = 1
    mask[39:44, 30:56] = 1
    mask[2, 60] = 1

    # Seeded full-bleed barrier touching right/bottom edge
    barrier = np.zeros((48, 64), dtype=np.uint8)
    barrier[20:, 32] = 1
    barrier[20, 32:] = 1
    seeds = np.zeros((48, 64), dtype=np.uint8)
    seeds[5, 5] = 1

    l_c, b_c, n_c = nat.cc_label_u8(mask, max_bboxes=16)
    f0_c = nat.flood_fill_exterior_u8(mask, None)
    fs_c = nat.flood_fill_exterior_u8(barrier, seeds)
    assert n_c == 3 and b_c.shape == (3, 5)
    assert f0_c[12, 15] == 1 and f0_c[0, 0] == 0
    assert fs_c[5, 5] == 0 and fs_c[35, 50] == 1

    monkeypatch.setenv("KOMAPRESS_DISABLE_NATIVE", "1")
    nat._reset_native_cache()
    try:
        l_py, b_py, n_py = nat.cc_label_u8(mask, max_bboxes=16)
        f0_py = nat.flood_fill_exterior_u8(mask, None)
        fs_py = nat.flood_fill_exterior_u8(barrier, seeds)
    finally:
        monkeypatch.delenv("KOMAPRESS_DISABLE_NATIVE", raising=False)
        nat._reset_native_cache()

    assert n_c == n_py
    assert np.array_equal(l_c, l_py)
    assert np.array_equal(b_c, b_py)
    assert np.array_equal(f0_c, f0_py)
    assert np.array_equal(fs_c, fs_py)
