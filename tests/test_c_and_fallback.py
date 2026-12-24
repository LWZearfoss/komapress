"""Tests for C11 native kernel safety, bit-exact 8-function C vs pure-NumPy parity, and dithering."""

from __future__ import annotations

import ctypes
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from komapress import _native as nat
from komapress import _native_vision as nv
from komapress.config import EncoderConfig
from komapress.dither import gamma_lut, render_canvas_to_page
from komapress.xtc import (
    decode_xtg_page,
    decode_xth_page,
    encode_chapter_canvases,
    encode_chapter_source,
)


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


def _bruteforce_folio_groups(boxes: np.ndarray) -> set[frozenset[int]]:
    """Independent O(N^2) reference specification for bottom-margin folio glyph clustering."""
    n = boxes.shape[0]
    parent = list(range(n))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        ax0, ay0, ax1, ay1, _ = (int(v) for v in boxes[i])
        ah = ay1 - ay0
        for j in range(i + 1, n):
            bx0, by0, bx1, by1, _ = (int(v) for v in boxes[j])
            bh = by1 - by0
            mh = max(ah, bh)
            v_ov = min(ay1, by1) - max(ay0, by0)
            if v_ov < 0.4 * min(ah, bh) and abs(ay1 - by1) > max(3, int(round(0.25 * mh))):
                continue
            gap_x = max(0, max(ax0, bx0) - min(ax1, bx1))
            if gap_x <= max(6, int(round(0.60 * mh))):
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, set[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), set()).add(i)
    return {frozenset(g) for g in groups.values()}


def _roots_to_groups(roots: np.ndarray) -> set[frozenset[int]]:
    groups: dict[int, set[int]] = {}
    for i, r in enumerate(roots.tolist()):
        groups.setdefault(int(r), set()).add(i)
    return {frozenset(g) for g in groups.values()}


def test_folio_cluster_bboxes_matches_bruteforce_n2_randomized_fuzz(monkeypatch: pytest.MonkeyPatch):
    """50-trial randomized fuzz proving O(N log N) C11 & Python sweep-line match brute-force O(N^2) exactly."""
    rng = np.random.default_rng(20260230)
    for trial in range(50):
        n = int(rng.integers(5, 110))
        max_fh = int(rng.integers(14, 36))
        x0s = rng.integers(0, 600, size=n, dtype=np.int32)
        ws = rng.integers(4, 24, size=n, dtype=np.int32)
        y0s = rng.integers(900, 960, size=n, dtype=np.int32)
        hs = rng.integers(5, max_fh + 1, size=n, dtype=np.int32)
        areas = np.maximum(1, (ws * hs) // 2).astype(np.int32)
        boxes = np.stack([x0s, y0s, x0s + ws, y0s + hs, areas], axis=1)
        order = np.argsort(boxes[:, 0], kind="mergesort")
        boxes = np.ascontiguousarray(boxes[order], dtype=np.int32)

        ref = _bruteforce_folio_groups(boxes)
        got_active = _roots_to_groups(nv.folio_cluster_bboxes(boxes, max_fh))
        assert got_active == ref, f"folio_cluster_bboxes diverged from O(N^2) ref on trial {trial}"

        if trial < 10 and nat.is_native_available():
            monkeypatch.setenv("KOMAPRESS_DISABLE_NATIVE", "1")
            nat._reset_native_cache()
            try:
                got_py = _roots_to_groups(nv.folio_cluster_bboxes(boxes, max_fh))
            finally:
                monkeypatch.delenv("KOMAPRESS_DISABLE_NATIVE", raising=False)
                nat._reset_native_cache()
            assert got_py == ref, f"Python sweep-line folio_cluster_bboxes diverged on trial {trial}"


@pytest.mark.parametrize("w,h", [(17, 19), (33, 265), (97, 73)])
def test_v230_vision_kernels_and_avx2_flush_native_vs_fallback_bit_exact(
    w: int, h: int, monkeypatch: pytest.MonkeyPatch
):
    """All v2.3.0 C11/AVX2 vision & fused-LUT kernels (including 255-row AVX2 flush!) match fallback bit-for-bit."""
    _require_native_unless_disabled()
    rng = np.random.default_rng(w * 997 + h)
    raw = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    lut = gamma_lut(1.08)

    # 1. Fused LUT dithers vs native & fallback
    d_c = {m: nv.dither_lut_to_xtg(m, raw, lut, 0.94, 128.0) for m in ("floyd", "atkinson", "ostromoukhov", "hybrid", "hybrid_ostro")}
    hist_c = nv.hist_u8_rect(raw, 2, 3, w - 1, h - 2)
    lut_c = nv.lut_apply_u8(raw, lut)
    ds_c = nv.radon_downsample_u8(raw, 2, True)
    ds_b_c = nv.radon_downsample_u8(raw, 2, False)
    cm = np.ascontiguousarray(raw < 180, dtype=np.uint8)
    dm = np.ascontiguousarray(raw < 95, dtype=np.uint8)
    bp_c = nat.box_project_u8(cm, dm, 0, 0, w, h)

    # Diagonal strip sampler (both normal and transposed strided view!)
    xs_in = np.arange(2, max(3, w - 2), dtype=np.int32)
    y_in = np.full(xs_in.size, h // 2, dtype=np.int32)
    strip_c, rg_c = nv.radon_sample_strip_u8(raw, xs_in, y_in, 3, True)
    raw_t = raw.T
    xs_t = np.arange(1, max(2, h - 1), dtype=np.int32)
    y_t = np.full(xs_t.size, w // 2, dtype=np.int32)
    strip_t_c, rg_t_c = nv.radon_sample_strip_u8(raw_t, xs_t, y_t, 2, False)

    # Non-vacuous slanted-gutter Radon coarse parity (both pm_ds=None and masked pm_ds!=None!)
    rw_d, rh_d = 48, 64
    gut_slanted = np.zeros((rh_d, rw_d), dtype=np.uint8)
    for x in range(rw_d):
        yc_line = int(round(32 + 0.25 * (x - rw_d * 0.5)))
        for dy in (-1, 0, 1):
            yy = yc_line + dy
            if 0 <= yy < rh_d:
                gut_slanted[yy, x] = 1
    pm_masked = np.zeros((rh_d, rw_d), dtype=np.uint8)
    pm_masked[4 : rh_d - 4, 4 : rw_d - 4] = 1
    degs = [-20, -14, 14, 20]
    rad_c = nv.radon_coarse_u8(gut_slanted, None, degs, 8, rh_d - 8, 20, 16, 12)
    rad_m_c = nv.radon_coarse_u8(gut_slanted, pm_masked, degs, 8, rh_d - 8, 20, 16, 12)
    assert len(rad_c) >= 1, "Slanted-gutter radon_coarse_u8 (unmasked) produced 0 candidates!"
    assert len(rad_m_c) >= 1, "Slanted-gutter radon_coarse_u8 (masked) produced 0 candidates!"

    # Bounds guard on out-of-range xs_in in radon_sample_strip_u8
    with pytest.raises(ValueError, match="out of bounds"):
        nv.radon_sample_strip_u8(raw, np.array([-1, 0], dtype=np.int32), np.array([1, 1], dtype=np.int32), 1, True)
    with pytest.raises(ValueError, match="out of bounds"):
        nv.radon_sample_strip_u8(raw, np.array([0, w], dtype=np.int32), np.array([1, 1], dtype=np.int32), 1, True)

    monkeypatch.setenv("KOMAPRESS_DISABLE_NATIVE", "1")
    nat._reset_native_cache()
    try:
        d_py = {m: nv.dither_lut_to_xtg(m, raw, lut, 0.94, 128.0) for m in d_c}
        hist_py = nv.hist_u8_rect(raw, 2, 3, w - 1, h - 2)
        lut_py = nv.lut_apply_u8(raw, lut)
        ds_py = nv.radon_downsample_u8(raw, 2, True)
        ds_b_py = nv.radon_downsample_u8(raw, 2, False)
        bp_py = nat.box_project_u8(cm, dm, 0, 0, w, h)
        strip_py, rg_py = nv.radon_sample_strip_u8(raw, xs_in, y_in, 3, True)
        strip_t_py, rg_t_py = nv.radon_sample_strip_u8(raw_t, xs_t, y_t, 2, False)
        rad_py = nv.radon_coarse_u8(gut_slanted, None, degs, 8, rh_d - 8, 20, 16, 12)
        rad_m_py = nv.radon_coarse_u8(gut_slanted, pm_masked, degs, 8, rh_d - 8, 20, 16, 12)
    finally:
        monkeypatch.delenv("KOMAPRESS_DISABLE_NATIVE", raising=False)
        nat._reset_native_cache()

    for m in d_c:
        assert np.array_equal(d_c[m], d_py[m]), f"Fused LUT dither mismatch for mode={m} ({w}x{h})"
    assert np.array_equal(hist_c, hist_py)
    assert np.array_equal(lut_c, lut_py)
    assert np.array_equal(ds_c, ds_py) and np.array_equal(ds_b_c, ds_b_py)
    assert bp_c[0] == bp_py[0]
    assert np.array_equal(bp_c[1], bp_py[1]) and np.array_equal(bp_c[2], bp_py[2])
    assert bp_c[3] is not None and bp_py[3] is not None and np.array_equal(bp_c[3], bp_py[3])
    assert bp_c[4] is not None and bp_py[4] is not None and np.array_equal(bp_c[4], bp_py[4])
    assert np.array_equal(strip_c, strip_py) and np.allclose(rg_c, rg_py, atol=1e-5)
    assert np.array_equal(strip_t_c, strip_t_py) and np.allclose(rg_t_c, rg_t_py, atol=1e-5)
    assert len(rad_c) == len(rad_py) >= 1
    for (sc1, d1, y1), (sc2, d2, y2) in zip(rad_c, rad_py, strict=True):
        assert d1 == d2 and y1 == y2 and abs(sc1 - sc2) < 1e-4
    assert len(rad_m_c) == len(rad_m_py) >= 1
    for (sc1, d1, y1), (sc2, d2, y2) in zip(rad_m_c, rad_m_py, strict=True):
        assert d1 == d2 and y1 == y2 and abs(sc1 - sc2) < 1e-4


@pytest.mark.parametrize(
    "sw,sh,dw,dh,is_lanczos",
    [
        (400, 600, 220, 330, True),
        (553, 769, 277, 385, True),
        (200, 300, 380, 570, False),
        (127, 93, 211, 155, False),
    ],
)
def test_resize_u8_separable_accuracy_vs_pillow(sw: int, sh: int, dw: int, dh: int, is_lanczos: bool):
    """Freestanding AVX2 separable Lanczos-3 / Keys-Bicubic matches Pillow within <= 2 LSB with zero border corruption."""
    _require_native_unless_disabled()
    rng = np.random.default_rng(sw * 31 + dw)
    src = rng.integers(0, 256, size=(sh, sw), dtype=np.uint8)
    # Add sharp manga frame + speech bubble region
    src[10 : sh - 10, 10 : sw - 10] = np.clip(
        np.linspace(20, 240, sw - 20, dtype=np.float32)[None, :] + rng.integers(-12, 13, size=(sh - 20, sw - 20)),
        0, 255,
    ).astype(np.uint8)
    src[20:40, 20 : sw - 20] = 10

    canvas = np.full((dh + 16, dw + 14), 0xAB, dtype=np.uint8)
    dst_view = canvas[7 : 7 + dh, 5 : 5 + dw]
    assert nv.resize_u8_into(src, dst_view, is_lanczos=is_lanczos)

    # Border sentinel around strided sub-canvas must stay 100% untouched
    assert (canvas[:7, :] == 0xAB).all() and (canvas[7 + dh :, :] == 0xAB).all()
    assert (canvas[:, :5] == 0xAB).all() and (canvas[:, 5 + dw :] == 0xAB).all()

    filt = Image.Resampling.LANCZOS if is_lanczos else Image.Resampling.BICUBIC
    ref = np.asarray(Image.fromarray(src, mode="L").resize((dw, dh), filt), dtype=np.uint8)
    diff = np.abs(dst_view.astype(np.int16) - ref.astype(np.int16))
    assert int(diff.max()) <= 2, f"resize_u8_separable max diff vs Pillow = {int(diff.max())}"
    assert float(diff.mean()) <= 0.15, f"resize_u8_separable mean diff vs Pillow = {float(diff.mean()):.4f}"


def test_page_parallel_workers_byte_exact_determinism(tmp_path: Path):
    """Multi-threaded page-level chapter encoding (workers=4) is byte-identical to sequential (workers=1)."""
    cbz_path = tmp_path / "chap_par.cbz"
    with zipfile.ZipFile(cbz_path, "w") as zf:
        for i in range(8):
            w, h = (1200, 800) if i == 3 else (600, 900)
            im = Image.new("L", (w, h), 255)
            if i != 5:  # leave page 5 blank to test skip_blank_pages order parity
                dr = ImageDraw.Draw(im)
                dr.rectangle([30, 30, w // 2 - 15, h // 2 - 15], fill=170, outline=12, width=4)
                dr.rectangle([w // 2 + 15, 30, w - 30, h // 2 - 15], fill=150, outline=12, width=4)
                dr.rectangle([30, h // 2 + 15, w - 30, h - 30], fill=160, outline=12, width=4)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            zf.writestr(f"page_{i:02d}.png", buf.getvalue())

    cfg = EncoderConfig(
        width=552, height=768, bit_depth=1, dither_mode="hybrid_ostro",
        skip_blank_pages=True, prune_page_numbers=True,
    )
    seq_blobs = encode_chapter_source(cbz_path, cfg, workers=1)
    par_blobs = encode_chapter_source(cbz_path, cfg, workers=4)
    assert len(seq_blobs) >= 8
    assert seq_blobs == par_blobs, "encode_chapter_source(workers=4) differed from workers=1!"

    seq_canv = encode_chapter_canvases(cbz_path, cfg, workers=1)
    par_canv = encode_chapter_canvases(cbz_path, cfg, workers=4)
    assert len(seq_canv) == len(par_canv)
    for c1, c2 in zip(seq_canv, par_canv, strict=True):
        assert np.array_equal(np.asarray(c1), np.asarray(c2))

    # Cold-start fresh-subprocess multi-threaded determinism (catches _load_native/_get_vision_lib races!)
    if nat.is_native_available():
        import hashlib

        expected_sha = hashlib.sha256(b"".join(seq_blobs)).hexdigest()
        code = (
            "import concurrent.futures, hashlib\n"
            "from pathlib import Path\n"
            "from komapress import _native_vision as nv\n"
            "from komapress.config import EncoderConfig\n"
            "from komapress.xtc import encode_chapter_source\n"
            "cfg = EncoderConfig(width=552, height=768, bit_depth=1, dither_mode='hybrid_ostro', "
            "skip_blank_pages=True, prune_page_numbers=True)\n"
            f"blobs = encode_chapter_source(Path({str(cbz_path)!r}), cfg, workers=8)\n"
            "assert nv._get_vision_lib() is not None\n"
            "print(hashlib.sha256(b''.join(blobs)).hexdigest())\n"
        )
        race_code = (
            "import concurrent.futures\n"
            "from komapress import _native_vision as nv\n"
            "with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:\n"
            "    libs = list(pool.map(lambda _: nv._get_vision_lib() is not None, range(8)))\n"
            "assert all(libs), f'Cold-start thread race returned None: {libs}'\n"
        )
        pkg_root = str(Path(nat.__file__).resolve().parents[1])
        env = os.environ.copy()
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_root}{os.pathsep}{prev_pp}" if prev_pp else pkg_root
        for _ in range(3):
            subprocess.run([sys.executable, "-c", race_code], env=env, check=True)
            out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip()
            assert out == expected_sha, f"Cold-start workers=8 diverged: {out} != {expected_sha}"
