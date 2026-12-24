"""Native C11 vision & fused-LUT accelerators with exact pure-NumPy/Pillow fallbacks."""

from __future__ import annotations

import ctypes
import math
import threading

import numpy as np

from komapress._geom import find_runs
from komapress._native import (
    _load_native,
    _validate_gray_2d,
    atkinson_serp_to_xtg,
    floyd_serp_to_xtg,
    hybrid_bubble_clean_to_xtg,
    hybrid_ostromoukhov_bubble_clean_to_xtg,
    ostromoukhov_serp_to_xtg,
)

_BOUND_VISION_LIB: int | None = None
_VISION_LOCK = threading.Lock()


def _get_vision_lib() -> ctypes.CDLL | None:
    global _BOUND_VISION_LIB
    lib = _load_native()
    if lib is None:
        return None
    lid = id(lib)
    if _BOUND_VISION_LIB == lid:
        return lib
    with _VISION_LOCK:
        if _BOUND_VISION_LIB == lid:
            return lib
        u8p = ctypes.POINTER(ctypes.c_uint8)
        i32p = ctypes.POINTER(ctypes.c_int)
        f32p = ctypes.POINTER(ctypes.c_float)
        for name in (
            "floyd_lut_to_xtg",
            "atkinson_lut_to_xtg",
            "ostromoukhov_lut_to_xtg",
            "hybrid_floyd_lut_to_xtg",
            "hybrid_ostro_lut_to_xtg",
        ):
            fn = getattr(lib, name)
            fn.argtypes = [u8p, u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
            fn.restype = ctypes.c_int

        lib.hist_u8_rect.argtypes = [
            u8p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.hist_u8_rect.restype = ctypes.c_int

        lib.lut_apply_u8.argtypes = [u8p, u8p, u8p, ctypes.c_int]
        lib.lut_apply_u8.restype = ctypes.c_int

        lib.radon_coarse_u8.argtypes = [
            u8p, u8p, ctypes.c_int, ctypes.c_int,
            f32p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f32p, i32p, i32p, ctypes.c_int,
        ]
        lib.radon_coarse_u8.restype = ctypes.c_int

        lib.skew_gutter_scores_u8.argtypes = [
            u8p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f32p, f32p, ctypes.c_int, i32p,
        ]
        lib.skew_gutter_scores_u8.restype = ctypes.c_int

        lib.radon_downsample_u8.argtypes = [
            u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, u8p,
        ]
        lib.radon_downsample_u8.restype = ctypes.c_int

        lib.folio_cluster_bboxes.argtypes = [i32p, ctypes.c_int, ctypes.c_int, i32p]
        lib.folio_cluster_bboxes.restype = ctypes.c_int

        lib.radon_sample_strip_u8.argtypes = [
            u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i32p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            u8p, f32p,
        ]
        lib.radon_sample_strip_u8.restype = ctypes.c_int

        lib.resize_u8_separable.argtypes = [
            u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int,
        ]
        lib.resize_u8_separable.restype = ctypes.c_int
        _BOUND_VISION_LIB = lid
    return lib


_LUT_FN_MAP = {
    "floyd": "floyd_lut_to_xtg",
    "atkinson": "atkinson_lut_to_xtg",
    "ostromoukhov": "ostromoukhov_lut_to_xtg",
    "hybrid": "hybrid_floyd_lut_to_xtg",
    "hybrid_ostro": "hybrid_ostro_lut_to_xtg",
}


def dither_lut_to_xtg(
    mode: str,
    raw_gray: np.ndarray,
    lut256: np.ndarray,
    strength: float,
    thr: float,
) -> np.ndarray:
    """Dither `raw_gray` using a fused 256-entry gamma LUT (zero intermediate gamma copy)."""
    raw_gray = _validate_gray_2d(raw_gray, "raw_gray")
    lut = np.ascontiguousarray(lut256, dtype=np.uint8)
    if lut.shape != (256,):
        raise ValueError(f"lut256 must have shape (256,), got {lut.shape}")
    h, w = raw_gray.shape
    lib = _get_vision_lib()
    fn_name = _LUT_FN_MAP.get(mode, "floyd_lut_to_xtg")
    if lib is not None:
        rb = (w + 7) // 8
        out = np.empty(rb * h, dtype=np.uint8)
        rc = getattr(lib, fn_name)(
            raw_gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, float(strength), float(thr),
        )
        if rc != 0:
            raise RuntimeError(f"{fn_name} failed with status {rc}")
        return out
    gam = np.ascontiguousarray(lut[raw_gray], dtype=np.uint8)
    if mode == "hybrid":
        return hybrid_bubble_clean_to_xtg(raw_gray, gam, strength, thr)
    if mode == "hybrid_ostro":
        return hybrid_ostromoukhov_bubble_clean_to_xtg(raw_gray, gam, strength, thr)
    if mode == "ostromoukhov":
        return ostromoukhov_serp_to_xtg(gam, strength, thr)
    if mode == "atkinson":
        return atkinson_serp_to_xtg(gam, strength, thr)
    return floyd_serp_to_xtg(gam, strength, thr)


def hist_u8_rect(arr: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Zero-copy 256-bin uint8 histogram over `[x0..x1) x [y0..y1)` returned as int64[256]."""
    arr = _validate_gray_2d(arr, "arr")
    h, w = arr.shape
    lib = _get_vision_lib()
    if lib is not None:
        h32 = np.empty(256, dtype=np.int32)
        rc = lib.hist_u8_rect(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, int(x0), int(y0), int(x1), int(y1),
            h32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        if rc == 0:
            return h32.astype(np.int64)
    return np.bincount(arr[y0:y1, x0:x1].ravel(), minlength=256).astype(np.int64)


def lut_apply_u8(arr: np.ndarray, lut256: np.ndarray) -> np.ndarray:
    """Fast 256-entry uint8 LUT transform preserving 2D shape."""
    arr = _validate_gray_2d(arr, "arr")
    lut = np.ascontiguousarray(lut256, dtype=np.uint8)
    if lut.shape != (256,):
        raise ValueError(f"lut256 must have shape (256,), got {lut.shape}")
    lib = _get_vision_lib()
    if lib is not None:
        out = np.empty_like(arr)
        rc = lib.lut_apply_u8(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            lut.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(arr.size),
        )
        if rc == 0:
            return out
    return np.ascontiguousarray(lut[arr], dtype=np.uint8)


def radon_coarse_u8(
    gut_ds: np.ndarray,
    pm_ds: np.ndarray | None,
    degs: list[int],
    y_lo: int,
    y_hi: int,
    min_span: int,
    min_votes: int,
    max_rw: int,
) -> list[tuple[float, int, int]]:
    """Evaluate coarse Sparse-Radon diagonal gutter candidates across `degs`."""
    gd = np.ascontiguousarray(gut_ds, dtype=np.uint8)
    h_d, w_d = gd.shape
    md = np.ascontiguousarray(pm_ds, dtype=np.uint8) if pm_ds is not None else None
    tan_arr = np.ascontiguousarray([math.tan(math.radians(d)) for d in degs], dtype=np.float32)

    lib = _get_vision_lib()
    if lib is not None:
        max_out = max(64, len(degs) * 16)
        out_sc = np.empty(max_out, dtype=np.float32)
        out_di = np.empty(max_out, dtype=np.int32)
        out_yc = np.empty(max_out, dtype=np.int32)
        u8p = ctypes.POINTER(ctypes.c_uint8)
        md_ptr = md.ctypes.data_as(u8p) if md is not None else ctypes.cast(0, u8p)
        cnt = lib.radon_coarse_u8(
            gd.ctypes.data_as(u8p),
            md_ptr,
            w_d, h_d,
            tan_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            len(degs),
            int(y_lo), int(y_hi), int(min_span), int(min_votes), int(max_rw),
            out_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_di.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            out_yc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            max_out,
        )
        if cnt < 0:
            raise RuntimeError(f"radon_coarse_u8 failed with status {cnt}")
        return [(float(out_sc[k]), degs[int(out_di[k])], int(out_yc[k])) for k in range(cnt)]

    # Exact pure-NumPy fallback
    active = (gd != 0) & (md != 0) if md is not None else (gd != 0)
    py_g, px_g = np.nonzero(active)
    if py_g.size < min_votes:
        return []
    cx_d = w_d * 0.5
    xs_d = np.arange(w_d, dtype=np.float32)
    cols_d = np.arange(w_d, dtype=np.int32)
    pad_r = w_d + h_d + 4
    n_bins = 2 * pad_r + h_d
    cands: list[tuple[float, int, int]] = []
    for deg, m in zip(degs, tan_arr.tolist(), strict=True):
        dy = np.round(m * (xs_d - cx_d)).astype(np.int32)
        votes = np.bincount(py_g - dy[px_g] + pad_r, minlength=n_bins)
        slice_v = votes[pad_r + y_lo : pad_r + y_hi + 1]
        cand_offs = np.flatnonzero(slice_v >= min_votes)
        if cand_offs.size == 0:
            continue
        cand_ycs = y_lo + cand_offs
        ys = cand_ycs[:, None] + dy[None, :]
        valid = (ys >= 0) & (ys < h_d)
        if md is not None:
            ys_c = np.clip(ys, 0, h_d - 1)
            span_cnt = (valid & (md[ys_c, cols_d[None, :]] != 0)).sum(axis=1)
        else:
            span_cnt = valid.sum(axis=1)
        ok = span_cnt >= min_span
        if not ok.any():
            continue
        frac = slice_v[cand_offs] / np.maximum(1, span_cnt)
        good_mask = np.zeros(y_hi - y_lo + 1, dtype=bool)
        good_mask[cand_offs[ok & (frac >= 0.85)]] = True
        for rs, re in find_runs(good_mask, 1):
            rw = re - rs
            if rw > max_rw:
                continue
            yc_mid = y_lo + (rs + re - 1) // 2
            c_pos = np.clip(np.searchsorted(cand_offs, np.arange(rs, re)), 0, len(frac) - 1)
            f_peak = float(frac[c_pos].max())
            cands.append((f_peak - 0.008 * max(0, rw - 6), deg, int(yc_mid)))
    return cands


def skew_gutter_scores_u8(
    sm: np.ndarray,
    y_lo: int,
    y_hi: int,
    fill_bg: int,
    angles_deg: list[float],
) -> list[int] | None:
    """Compute rotated clean-gutter row counts across `angles_deg` via C11 (returns None if fallback needed)."""
    lib = _get_vision_lib()
    if lib is None:
        return None
    sm_u8 = _validate_gray_2d(sm, "sm")
    h, w = sm_u8.shape
    n_ang = len(angles_deg)
    if n_ang == 0:
        return []
    rads = [math.radians(a) for a in angles_deg]
    cos_a = np.ascontiguousarray([math.cos(r) for r in rads], dtype=np.float32)
    sin_a = np.ascontiguousarray([math.sin(r) for r in rads], dtype=np.float32)
    out = np.empty(n_ang, dtype=np.int32)
    rc = lib.skew_gutter_scores_u8(
        sm_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        w, h, int(y_lo), int(y_hi), int(fill_bg),
        cos_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sin_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_ang,
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    if rc != 0:
        return None
    return [int(v) for v in out.tolist()]


def radon_downsample_u8(
    sub: np.ndarray,
    ds: int,
    is_white_bg: bool,
) -> np.ndarray:
    """Fast integer block-downsample for diagonal Radon (zero float64 block-mean allocation)."""
    bh, bw = sub.shape
    sw, sh = bw // ds, bh // ds
    lib = _get_vision_lib()
    if lib is not None and sub.dtype == np.uint8 and sub.strides[1] == 1:
        out = np.empty((sh, sw), dtype=np.uint8)
        rc = lib.radon_downsample_u8(
            sub.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(sub.strides[0]), bw, bh, int(ds), int(bool(is_white_bg)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        if rc == 0:
            return out
    sub_ds = sub[: sh * ds, : sw * ds].reshape(sh, ds, sw, ds)
    if is_white_bg:
        return ((sub_ds >= 215).mean(axis=(1, 3)) >= 0.62).astype(np.uint8)
    return ((sub_ds <= 28).mean(axis=(1, 3)) >= 0.65).astype(np.uint8)


def folio_cluster_bboxes(cand_sorted: np.ndarray, max_fh: int) -> np.ndarray:
    """Exact sweep-line union-find clustering on x0-sorted (N, 5) int32 glyph bboxes (C11 + Python fallback)."""
    n = cand_sorted.shape[0]
    arr = np.ascontiguousarray(cand_sorted, dtype=np.int32)
    lib = _get_vision_lib()
    if lib is not None:
        out = np.empty(n, dtype=np.int32)
        rc = lib.folio_cluster_bboxes(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            n, int(max_fh),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        if rc == 0:
            return out
    rows = arr.tolist()
    parent = list(range(n))
    max_kern_cap = max(6, int(round(0.60 * max_fh)))
    v_lim = max(3, int(round(0.25 * max_fh)))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        _, ay0, ax1, ay1, _ = rows[i]
        ah = ay1 - ay0
        x_lim = ax1 + max_kern_cap
        y_lo_lim = ay0 - v_lim
        y_hi_lim = ay1 + v_lim
        ri = _find(i)
        for j in range(i + 1, n):
            bx0, by0, _, by1, _ = rows[j]
            if bx0 > x_lim:
                break
            if by0 > y_hi_lim or by1 < y_lo_lim:
                continue
            rj = _find(j)
            if ri == rj:
                continue
            bh = by1 - by0
            mh = ah if ah >= bh else bh
            min_h = ah if ah <= bh else bh
            v_ov = (ay1 if ay1 <= by1 else by1) - (ay0 if ay0 >= by0 else by0)
            if 5 * v_ov < 2 * min_h and abs(ay1 - by1) > max(3, int(round(0.25 * mh))):
                continue
            gap_x = bx0 - ax1 if bx0 > ax1 else 0
            if gap_x <= max(6, int(round(0.60 * mh))):
                parent[rj] = ri
    return np.asarray([_find(i) for i in range(n)], dtype=np.int32)


def radon_sample_strip_u8(
    img_f: np.ndarray,
    xs_in: np.ndarray,
    y_in: np.ndarray,
    half_s: int,
    is_white_bg: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample rectified diagonal strip & row gutter fractions directly in C11 (or NumPy fallback)."""
    hf, wf = img_f.shape
    l_in = xs_in.size
    if half_s < 0 or l_in <= 0:
        raise ValueError(f"Invalid radon_sample_strip_u8 args: l_in={l_in}, half_s={half_s}")
    xs_i32 = np.ascontiguousarray(xs_in, dtype=np.int32)
    if int(xs_i32.min()) < 0 or int(xs_i32.max()) >= wf:
        raise ValueError(f"xs_in out of bounds [0, {wf})")
    n_rows = 2 * half_s + 1
    lib = _get_vision_lib()
    if lib is not None and img_f.dtype == np.uint8 and img_f.strides[0] > 0 and img_f.strides[1] > 0:
        y_i32 = np.ascontiguousarray(y_in, dtype=np.int32)
        strip = np.empty((n_rows, l_in), dtype=np.uint8)
        row_gut = np.empty(n_rows, dtype=np.float32)
        rc = lib.radon_sample_strip_u8(
            img_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(img_f.strides[0]), int(img_f.strides[1]), int(wf), int(hf),
            xs_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            y_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            int(l_in), int(half_s), int(bool(is_white_bg)),
            strip.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            row_gut.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc == 0:
            return strip, row_gut
    offs = np.arange(-half_s, half_s + 1, dtype=np.int32)
    yy_grid = np.clip(y_in[None, :] + offs[:, None], 0, hf - 1)
    strip = img_f[yy_grid, xs_i32[None, :]]
    row_gut = ((strip >= 212) if is_white_bg else (strip <= 26)).mean(axis=1)
    return strip, row_gut


def resize_u8_into(
    src_view: np.ndarray,
    dst_view: np.ndarray,
    *,
    is_lanczos: bool,
) -> bool:
    """Resize 2D uint8 `src_view` directly into `dst_view` via AVX2 C11 separable Lanczos-3/Bicubic.

    Returns True if handled natively in C11, False if caller should fall back to Pillow.
    """
    lib = _get_vision_lib()
    if lib is None:
        return False
    if src_view.dtype != np.uint8 or dst_view.dtype != np.uint8:
        return False
    if src_view.strides[1] != 1 or dst_view.strides[1] != 1:
        return False
    sh, sw = src_view.shape
    dh, dw = dst_view.shape
    if sw <= 0 or sh <= 0 or dw <= 0 or dh <= 0:
        return False
    rc = lib.resize_u8_separable(
        src_view.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(src_view.strides[0]), int(sw), int(sh),
        dst_view.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(dst_view.strides[0]), int(dw), int(dh),
        1 if is_lanczos else 0,
    )
    return rc == 0


__all__ = [
    "dither_lut_to_xtg",
    "folio_cluster_bboxes",
    "hist_u8_rect",
    "lut_apply_u8",
    "radon_coarse_u8",
    "radon_downsample_u8",
    "radon_sample_strip_u8",
    "resize_u8_into",
    "skew_gutter_scores_u8",
]
