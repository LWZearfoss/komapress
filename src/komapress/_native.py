"""Native C11 accelerator ctypes loader with transparent bit-exact pure-NumPy fallback."""

from __future__ import annotations

import ctypes
import os
import threading
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_LIB: ctypes.CDLL | None = None
_TRIED_LOAD = False
_LOAD_LOCK = threading.Lock()


def _discover_library_paths() -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    candidates: list[Path] = []
    for pattern in ("_eink_fast*.so", "_eink_fast*.dylib", "_eink_fast*.dll", "_eink_fast*.pyd", "libeink_fast.so"):
        candidates.extend(sorted(pkg_dir.glob(pattern)))
    return candidates


def _load_native() -> ctypes.CDLL | None:
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    with _LOAD_LOCK:
        if _TRIED_LOAD:
            return _LIB
        if os.environ.get("KOMAPRESS_DISABLE_NATIVE", "0") == "1":
            _LIB = None
            _TRIED_LOAD = True
            return None

        loaded: ctypes.CDLL | None = None
        for path in _discover_library_paths():
            try:
                lib = ctypes.CDLL(str(path))
                _bind_signatures(lib)
                loaded = lib
                break
            except OSError:
                continue
        _LIB = loaded
        _TRIED_LOAD = True
        return _LIB


def _bind_signatures(lib: ctypes.CDLL) -> None:
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int)

    lib.floyd_serp_to_xtg.argtypes = [u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.floyd_serp_to_xtg.restype = ctypes.c_int

    lib.atkinson_serp_to_xtg.argtypes = [u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.atkinson_serp_to_xtg.restype = ctypes.c_int

    lib.ostromoukhov_serp_to_xtg.argtypes = [u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.ostromoukhov_serp_to_xtg.restype = ctypes.c_int

    lib.hybrid_bubble_clean_to_xtg.argtypes = [
        u8p, u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float
    ]
    lib.hybrid_bubble_clean_to_xtg.restype = ctypes.c_int

    lib.hybrid_ostromoukhov_bubble_clean_to_xtg.argtypes = [
        u8p, u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float
    ]
    lib.hybrid_ostromoukhov_bubble_clean_to_xtg.restype = ctypes.c_int

    lib.floyd_serp_to_xth.argtypes = [u8p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.floyd_serp_to_xth.restype = ctypes.c_int

    lib.box_project_u8.argtypes = [
        u8p, u8p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        i32p, i32p, i32p, i32p, i32p,
    ]
    lib.box_project_u8.restype = ctypes.c_int

    lib.cc_find_bboxes.argtypes = [u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, ctypes.c_int]
    lib.cc_find_bboxes.restype = ctypes.c_int

    lib.cc_find_bboxes_subbox_ds.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, i32p, ctypes.c_int,
    ]
    lib.cc_find_bboxes_subbox_ds.restype = ctypes.c_int

    lib.cc_label_u8.argtypes = [
        u8p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), i32p, ctypes.c_int
    ]
    lib.cc_label_u8.restype = ctypes.c_int

    lib.flood_fill_exterior_u8.argtypes = [u8p, u8p, u8p, ctypes.c_int, ctypes.c_int]
    lib.flood_fill_exterior_u8.restype = ctypes.c_int


def is_native_available() -> bool:
    """Return True when the compiled C11 shared library is active."""
    return _load_native() is not None


def get_native_lib() -> ctypes.CDLL | None:
    """Return the loaded ctypes CDLL or None if running in pure-NumPy fallback mode."""
    return _load_native()


def _reset_native_cache() -> None:
    """Internal helper for tests switching KOMAPRESS_DISABLE_NATIVE at runtime."""
    global _LIB, _TRIED_LOAD
    with _LOAD_LOCK:
        _LIB = None
        _TRIED_LOAD = False


# ---------------------------------------------------------------------------
# Pure-NumPy fallback implementations (bit-exact with csrc/eink_fast.c)
# ---------------------------------------------------------------------------

def _floyd_serp_to_xtg_py(gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    h, w = gray.shape
    rb = (w + 7) // 8
    cur = np.zeros(w + 2, dtype=np.float32)
    nxt = np.zeros(w + 2, dtype=np.float32)
    bits = np.zeros((h, w), dtype=np.uint8)
    k_err = np.float32(np.float32(strength) * np.float32(1.0 / 16.0))
    thr_f = np.float32(thr)
    c7, c3, c5, c255, c0 = (
        np.float32(7.0), np.float32(3.0), np.float32(5.0), np.float32(255.0), np.float32(0.0)
    )

    for y in range(h):
        src_row = gray[y]
        carry = c0
        e_cur = c0
        e_nxt = c0
        if (y & 1) == 0:
            for x in range(w):
                old_p = np.float32(np.float32(src_row[x]) + cur[x + 1] + carry)
                if old_p >= thr_f:
                    new_p = c255
                    bits[y, x] = 1
                else:
                    new_p = c0
                err = np.float32((old_p - new_p) * k_err)
                carry = np.float32(err * c7)
                nxt[x] = np.float32(e_cur + np.float32(err * c3))
                e_cur = np.float32(e_nxt + np.float32(err * c5))
                e_nxt = err
            nxt[w] = e_cur
        else:
            for x in range(w - 1, -1, -1):
                old_p = np.float32(np.float32(src_row[x]) + cur[x + 1] + carry)
                if old_p >= thr_f:
                    new_p = c255
                    bits[y, x] = 1
                else:
                    new_p = c0
                err = np.float32((old_p - new_p) * k_err)
                carry = np.float32(err * c7)
                nxt[x + 2] = np.float32(e_cur + np.float32(err * c3))
                e_cur = np.float32(e_nxt + np.float32(err * c5))
                e_nxt = err
            nxt[1] = e_cur
        cur, nxt = nxt, cur

    out = np.packbits(bits, axis=1)
    assert out.shape == (h, rb)
    return out.ravel()


def _atkinson_serp_to_xtg_py(gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    h, w = gray.shape
    r0 = np.zeros(w + 4, dtype=np.float32)
    r1 = np.zeros(w + 4, dtype=np.float32)
    r2 = np.zeros(w + 4, dtype=np.float32)
    bits = np.zeros((h, w), dtype=np.uint8)
    k_err = np.float32(np.float32(strength) * np.float32(1.0 / 8.0))
    thr_f = np.float32(thr)
    c255 = np.float32(255.0)
    c0 = np.float32(0.0)

    for y in range(h):
        src_row = gray[y]
        r2.fill(c0)
        c1 = c0
        c2 = c0
        if (y & 1) == 0:
            for x in range(w):
                idx = x + 2
                old_p = np.float32(np.float32(src_row[x]) + r0[idx] + c1)
                if old_p >= thr_f:
                    new_p = c255
                    bits[y, x] = 1
                else:
                    new_p = c0
                err = np.float32((old_p - new_p) * k_err)
                c1 = np.float32(c2 + err)
                c2 = err
                r1[idx - 1] = np.float32(r1[idx - 1] + err)
                r1[idx] = np.float32(r1[idx] + err)
                r1[idx + 1] = np.float32(r1[idx + 1] + err)
                r2[idx] = err
        else:
            for x in range(w - 1, -1, -1):
                idx = x + 2
                old_p = np.float32(np.float32(src_row[x]) + r0[idx] + c1)
                if old_p >= thr_f:
                    new_p = c255
                    bits[y, x] = 1
                else:
                    new_p = c0
                err = np.float32((old_p - new_p) * k_err)
                c1 = np.float32(c2 + err)
                c2 = err
                r1[idx + 1] = np.float32(r1[idx + 1] + err)
                r1[idx] = np.float32(r1[idx] + err)
                r1[idx - 1] = np.float32(r1[idx - 1] + err)
                r2[idx] = err
        r0, r1, r2 = r1, r2, r0

    return np.packbits(bits, axis=1).ravel()


_OSTRO_COEFF: tuple[tuple[int, int, int, int], ...] = (
    (13, 0, 5, 18), (13, 0, 5, 18), (21, 0, 10, 31), (7, 0, 4, 11),
    (8, 0, 5, 13), (47, 3, 28, 78), (23, 3, 13, 39), (15, 3, 8, 26),
    (22, 6, 11, 39), (43, 15, 20, 78), (7, 3, 3, 13), (501, 224, 211, 936),
    (249, 116, 103, 468), (165, 80, 67, 312), (123, 62, 49, 234), (489, 256, 191, 936),
    (81, 44, 31, 156), (483, 272, 181, 936), (60, 35, 22, 117), (53, 32, 19, 104),
    (237, 148, 83, 468), (471, 304, 161, 936), (3, 2, 1, 6), (459, 304, 161, 924),
    (38, 25, 14, 77), (453, 296, 175, 924), (225, 146, 91, 462), (149, 96, 63, 308),
    (111, 71, 49, 231), (63, 40, 29, 132), (73, 46, 35, 154), (435, 272, 217, 924),
    (108, 67, 56, 231), (13, 8, 7, 28), (213, 130, 119, 462), (423, 256, 245, 924),
    (5, 3, 3, 11), (281, 173, 162, 616), (141, 89, 78, 308), (283, 183, 150, 616),
    (71, 47, 36, 154), (285, 193, 138, 616), (13, 9, 6, 28), (41, 29, 18, 88),
    (36, 26, 15, 77), (289, 213, 114, 616), (145, 109, 54, 308), (291, 223, 102, 616),
    (73, 57, 24, 154), (293, 233, 90, 616), (21, 17, 6, 44), (295, 243, 78, 616),
    (37, 31, 9, 77), (27, 23, 6, 56), (149, 129, 30, 308), (299, 263, 54, 616),
    (75, 67, 12, 154), (43, 39, 6, 88), (151, 139, 18, 308), (303, 283, 30, 616),
    (38, 36, 3, 77), (305, 293, 18, 616), (153, 149, 6, 308), (307, 303, 6, 616),
    (1, 1, 0, 2), (101, 105, 2, 208), (49, 53, 2, 104), (95, 107, 6, 208),
    (23, 27, 2, 52), (89, 109, 10, 208), (43, 55, 6, 104), (83, 111, 14, 208),
    (5, 7, 1, 13), (172, 181, 37, 390), (97, 76, 22, 195), (72, 41, 17, 130),
    (119, 47, 29, 195), (4, 1, 1, 6), (4, 1, 1, 6), (4, 1, 1, 6),
    (4, 1, 1, 6), (4, 1, 1, 6), (4, 1, 1, 6), (4, 1, 1, 6),
    (4, 1, 1, 6), (4, 1, 1, 6), (65, 18, 17, 100), (95, 29, 26, 150),
    (185, 62, 53, 300), (30, 11, 9, 50), (35, 14, 11, 60), (85, 37, 28, 150),
    (55, 26, 19, 100), (80, 41, 29, 150), (155, 86, 59, 300), (5, 3, 2, 10),
    (5, 3, 2, 10), (5, 3, 2, 10), (5, 3, 2, 10), (5, 3, 2, 10),
    (5, 3, 2, 10), (5, 3, 2, 10), (5, 3, 2, 10), (5, 3, 2, 10),
    (5, 3, 2, 10), (5, 3, 2, 10), (5, 3, 2, 10), (5, 3, 2, 10),
    (305, 176, 119, 600), (155, 86, 59, 300), (105, 56, 39, 200), (80, 41, 29, 150),
    (65, 32, 23, 120), (55, 26, 19, 100), (335, 152, 113, 600), (85, 37, 28, 150),
    (115, 48, 37, 200), (35, 14, 11, 60), (355, 136, 109, 600), (30, 11, 9, 50),
    (365, 128, 107, 600), (185, 62, 53, 300), (25, 8, 7, 40), (95, 29, 26, 150),
    (385, 112, 103, 600), (65, 18, 17, 100), (395, 104, 101, 600), (4, 1, 1, 6),
)

def _q16_trunc_div(prod: int) -> int:
    q = abs(prod) >> 16
    return -q if prod < 0 else q


def _ostromoukhov_serp_to_xtg_py(gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    h, w = gray.shape
    rb = (w + 7) // 8
    cur = [0] * (w + 2)
    nxt = [0] * (w + 2)
    bits = np.zeros((h, w), dtype=np.uint8)
    s_q16 = float(np.float32(strength)) * 65536.0
    w0 = [0] * 256
    w1 = [0] * 256
    w2 = [0] * 256
    for i in range(256):
        ti = i if i <= 127 else 255 - i
        a, b, c, d = _OSTRO_COEFF[ti]
        sc = s_q16 / float(d)
        v0, v1, v2 = a * sc, b * sc, c * sc
        w0[i] = int(v0 + 0.5) if v0 >= 0.0 else int(v0 - 0.5)
        w1[i] = int(v1 + 0.5) if v1 >= 0.0 else int(v1 - 0.5)
        w2[i] = int(v2 + 0.5) if v2 >= 0.0 else int(v2 - 0.5)
    thr_d = float(np.float32(thr)) * 65536.0
    thr_fp = int(thr_d + 0.5) if thr_d >= 0.0 else int(thr_d - 0.5)
    c255_fp = 255 * 65536

    for y in range(h):
        src_row = gray[y].tolist()
        carry = 0
        e_cur = 0
        if (y & 1) == 0:
            for x in range(w):
                iv = src_row[x]
                old_p = (iv << 16) + cur[x + 1] + carry
                if old_p >= thr_fp:
                    err = old_p - c255_fp
                    bits[y, x] = 1
                else:
                    err = old_p
                carry = _q16_trunc_div(err * w0[iv])
                nxt[x] = e_cur + _q16_trunc_div(err * w1[iv])
                e_cur = _q16_trunc_div(err * w2[iv])
            nxt[w] = e_cur
        else:
            for x in range(w - 1, -1, -1):
                iv = src_row[x]
                old_p = (iv << 16) + cur[x + 1] + carry
                if old_p >= thr_fp:
                    err = old_p - c255_fp
                    bits[y, x] = 1
                else:
                    err = old_p
                carry = _q16_trunc_div(err * w0[iv])
                nxt[x + 2] = e_cur + _q16_trunc_div(err * w1[iv])
                e_cur = _q16_trunc_div(err * w2[iv])
            nxt[1] = e_cur
        cur, nxt = nxt, cur

    out = np.packbits(bits, axis=1)
    assert out.shape == (h, rb)
    return out.ravel()


def _apply_bubble_clean_to_xtg_py(raw_gray: np.ndarray, base_packed: np.ndarray) -> np.ndarray:
    h, w = raw_gray.shape
    rb = (w + 7) // 8
    bits = np.unpackbits(base_packed.reshape(h, rb), axis=1)[:, :w].copy()

    # Separable 9x9 max & min with edge-replicate padding
    p_h = np.pad(raw_gray, ((0, 0), (4, 4)), mode="edge")
    win_h = sliding_window_view(p_h, 9, axis=1)
    hmax = win_h.max(axis=2)
    hmin = win_h.min(axis=2)
    vmax = sliding_window_view(np.pad(hmax, ((4, 4), (0, 0)), mode="edge"), 9, axis=0).max(axis=2)
    vmin = sliding_window_view(np.pad(hmin, ((4, 4), (0, 0)), mode="edge"), 9, axis=0).min(axis=2)

    # Integral images for 13x13 white (>= 244) and black (<= 14) counts
    wii = np.pad((raw_gray >= 244).astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    bii = np.pad((raw_gray <= 14).astype(np.int32), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)

    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - 6, 0, h - 1)[:, None]
    y1 = np.clip(ys + 6, 0, h - 1)[:, None]
    x0 = np.clip(xs - 6, 0, w - 1)[None, :]
    x1 = np.clip(xs + 6, 0, w - 1)[None, :]
    area = (y1 - y0 + 1) * (x1 - x0 + 1)

    wcnt = wii[y1 + 1, x1 + 1] - wii[y0, x1 + 1] - wii[y1 + 1, x0] + wii[y0, x0]
    bcnt = bii[y1 + 1, x1 + 1] - bii[y0, x1 + 1] - bii[y1 + 1, x0] + bii[y0, x0]

    white_zone = (vmax >= 248) & (vmin <= 105) & (wcnt * 100 >= 58 * area)
    black_zone = (~white_zone) & (vmin <= 10) & (vmax >= 165) & (bcnt * 100 >= 54 * area)

    if white_zone.any() or black_zone.any():
        p3 = np.pad(raw_gray.astype(np.int32), 1, mode="edge")
        s3 = sliding_window_view(p3, (3, 3)).sum(axis=(2, 3))
        fi = raw_gray.astype(np.int32)
        hp20 = 29 * fi - s3

        if white_zone.any():
            diff9 = s3 - 9 * fi
            is_black = (((hp20 < 2880) & (fi < 188)) | ((diff9 > 324) & (fi < 158))) & ~(
                (-diff9 > 180) & (fi > 112)
            )
            bits[white_zone] = np.where(is_black[white_zone], 0, 1).astype(np.uint8)

        if black_zone.any():
            diff9 = 9 * fi - s3
            is_white = (((hp20 > 2360) & (fi > 62)) | ((diff9 > 306) & (fi > 82))) & ~(
                (-diff9 > 180) & (fi < 135)
            )
            bits[black_zone] = np.where(is_white[black_zone], 1, 0).astype(np.uint8)

    return np.packbits(bits, axis=1).ravel()


def _hybrid_bubble_clean_to_xtg_py(
    raw_gray: np.ndarray, gamma_gray: np.ndarray, strength: float, thr: float
) -> np.ndarray:
    base_packed = _floyd_serp_to_xtg_py(gamma_gray, strength, thr)
    return _apply_bubble_clean_to_xtg_py(raw_gray, base_packed)


def _hybrid_ostromoukhov_bubble_clean_to_xtg_py(
    raw_gray: np.ndarray, gamma_gray: np.ndarray, strength: float, thr: float
) -> np.ndarray:
    base_packed = _ostromoukhov_serp_to_xtg_py(gamma_gray, strength, thr)
    return _apply_bubble_clean_to_xtg_py(raw_gray, base_packed)


def _floyd_serp_to_xth_py(gray: np.ndarray, strength: float) -> np.ndarray:
    h, w = gray.shape
    cb = (h + 7) // 8
    cur = np.zeros(w + 2, dtype=np.float32)
    nxt = np.zeros(w + 2, dtype=np.float32)
    pv_grid = np.zeros((h, w), dtype=np.uint8)
    k_err = np.float32(np.float32(strength) * np.float32(1.0 / 16.0))
    levels = (np.float32(0.0), np.float32(85.0), np.float32(170.0), np.float32(255.0))
    xth_lut = (3, 1, 2, 0)
    c7, c3, c5, c0 = np.float32(7.0), np.float32(3.0), np.float32(5.0), np.float32(0.0)
    t0, t1, t2 = np.float32(42.5), np.float32(127.5), np.float32(212.5)

    for y in range(h):
        src_row = gray[y]
        carry = c0
        e_cur = c0
        e_nxt = c0
        if (y & 1) == 0:
            for x in range(w):
                old_p = np.float32(np.float32(src_row[x]) + cur[x + 1] + carry)
                q = 0 if old_p < t0 else (1 if old_p < t1 else (2 if old_p < t2 else 3))
                pv_grid[y, x] = xth_lut[q]
                err = np.float32((old_p - levels[q]) * k_err)
                carry = np.float32(err * c7)
                nxt[x] = np.float32(e_cur + np.float32(err * c3))
                e_cur = np.float32(e_nxt + np.float32(err * c5))
                e_nxt = err
            nxt[w] = e_cur
        else:
            for x in range(w - 1, -1, -1):
                old_p = np.float32(np.float32(src_row[x]) + cur[x + 1] + carry)
                q = 0 if old_p < t0 else (1 if old_p < t1 else (2 if old_p < t2 else 3))
                pv_grid[y, x] = xth_lut[q]
                err = np.float32((old_p - levels[q]) * k_err)
                carry = np.float32(err * c7)
                nxt[x + 2] = np.float32(e_cur + np.float32(err * c3))
                e_cur = np.float32(e_nxt + np.float32(err * c5))
                e_nxt = err
            nxt[1] = e_cur
        cur, nxt = nxt, cur

    # Pack 2 column-major right-to-left bit planes (col = w - 1 - x)
    rtl_cols = pv_grid[:, ::-1].T  # shape (w, h)
    p1 = np.packbits(((rtl_cols >> 1) & 1).astype(np.uint8), axis=1)
    p2 = np.packbits((rtl_cols & 1).astype(np.uint8), axis=1)
    assert p1.shape == (w, cb)
    return np.concatenate([p1.ravel(), p2.ravel()])


def _cc_find_bboxes_py(mask: np.ndarray, min_side: int, min_area: int, max_boxes: int) -> list[list[int]]:
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    out: list[list[int]] = []
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or seen[sy, sx]:
                continue
            stack = [(sx, sy)]
            seen[sy, sx] = True
            mnx = mxx = sx
            mny = mxy = sy
            while stack:
                px, py = stack.pop()
                if px < mnx:
                    mnx = px
                if px > mxx:
                    mxx = px
                if py < mny:
                    mny = py
                if py > mxy:
                    mxy = py
                for ny in range(max(0, py - 1), min(h, py + 2)):
                    for nx in range(max(0, px - 1), min(w, px + 2)):
                        if mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((nx, ny))
            bw = mxx - mnx + 1
            bh = mxy - mny + 1
            if min(bw, bh) >= min_side and bw * bh >= min_area:
                if len(out) < max_boxes:
                    out.append([mnx, mny, mxx, mxy])
    return out


def _cc_label_u8_py(mask: np.ndarray, max_bboxes: int) -> tuple[np.ndarray, np.ndarray, int]:
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    bboxes_list: list[tuple[int, int, int, int, int]] = []
    cur_label = 0
    for sy in range(h):
        for sx in range(w):
            if not mask[sy, sx] or labels[sy, sx] != 0:
                continue
            cur_label += 1
            stack = [(sx, sy)]
            labels[sy, sx] = cur_label
            mnx = mxx = sx
            mny = mxy = sy
            cnt = 0
            while stack:
                px, py = stack.pop()
                cnt += 1
                if px < mnx:
                    mnx = px
                if px > mxx:
                    mxx = px
                if py < mny:
                    mny = py
                if py > mxy:
                    mxy = py
                for ny in range(max(0, py - 1), min(h, py + 2)):
                    for nx in range(max(0, px - 1), min(w, px + 2)):
                        if mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = cur_label
                            stack.append((nx, ny))
            if cur_label <= max_bboxes:
                bboxes_list.append((mnx, mny, mxx + 1, mxy + 1, cnt))
    bboxes = np.array(bboxes_list, dtype=np.int32).reshape(-1, 5) if bboxes_list else np.empty((0, 5), dtype=np.int32)
    return labels, bboxes, cur_label


def _flood_fill_exterior_u8_py(barrier: np.ndarray, seeds: np.ndarray | None) -> np.ndarray:
    from collections import deque

    h, w = barrier.shape
    out = np.ones((h, w), dtype=np.uint8)
    q: deque[tuple[int, int]] = deque()
    if seeds is not None:
        ys, xs = np.nonzero((seeds != 0) & (barrier == 0))
        out[ys, xs] = 0
        for x, y in zip(xs.tolist(), ys.tolist(), strict=True):
            q.append((x, y))
    else:
        for x in range(w):
            if barrier[0, x] == 0 and out[0, x]:
                out[0, x] = 0
                q.append((x, 0))
            if barrier[h - 1, x] == 0 and out[h - 1, x]:
                out[h - 1, x] = 0
                q.append((x, h - 1))
        for y in range(1, h - 1):
            if barrier[y, 0] == 0 and out[y, 0]:
                out[y, 0] = 0
                q.append((0, y))
            if barrier[y, w - 1] == 0 and out[y, w - 1]:
                out[y, w - 1] = 0
                q.append((w - 1, y))
    while q:
        px, py = q.popleft()
        if px > 0 and barrier[py, px - 1] == 0 and out[py, px - 1]:
            out[py, px - 1] = 0
            q.append((px - 1, py))
        if px + 1 < w and barrier[py, px + 1] == 0 and out[py, px + 1]:
            out[py, px + 1] = 0
            q.append((px + 1, py))
        if py > 0 and barrier[py - 1, px] == 0 and out[py - 1, px]:
            out[py - 1, px] = 0
            q.append((px, py - 1))
        if py + 1 < h and barrier[py + 1, px] == 0 and out[py + 1, px]:
            out[py + 1, px] = 0
            q.append((px, py + 1))
    return out


# ---------------------------------------------------------------------------
# Unified public dispatchers (C11 fast path -> pure-NumPy fallback)
# ---------------------------------------------------------------------------

def _validate_gray_2d(arr: np.ndarray, name: str = "gray") -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.uint8)
    if out.ndim != 2:
        raise ValueError(f"{name} must be a 2D array, got ndim={out.ndim}")
    if out.shape[0] <= 0 or out.shape[1] <= 0:
        raise ValueError(f"{name} must have non-zero dimensions, got shape={out.shape}")
    return out


def _call_xtg_1in(
    fn_name: str,
    py_fallback: object,
    gray: np.ndarray,
    strength: float,
    thr: float,
) -> np.ndarray:
    gray = _validate_gray_2d(gray, "gray")
    h, w = gray.shape
    lib = _load_native()
    if lib is not None:
        rb = (w + 7) // 8
        out = np.empty(rb * h, dtype=np.uint8)
        rc = getattr(lib, fn_name)(
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, float(strength), float(thr),
        )
        if rc != 0:
            raise RuntimeError(f"{fn_name} failed with status {rc}")
        return out
    return py_fallback(gray, strength, thr)  # type: ignore[operator]


def _call_xtg_2in(
    fn_name: str,
    py_fallback: object,
    raw_gray: np.ndarray,
    gamma_gray: np.ndarray,
    strength: float,
    thr: float,
) -> np.ndarray:
    raw_gray = _validate_gray_2d(raw_gray, "raw_gray")
    gamma_gray = _validate_gray_2d(gamma_gray, "gamma_gray")
    if gamma_gray.shape != raw_gray.shape:
        raise ValueError(f"gamma_gray shape {gamma_gray.shape} != raw_gray shape {raw_gray.shape}")
    h, w = raw_gray.shape
    lib = _load_native()
    if lib is not None:
        rb = (w + 7) // 8
        out = np.empty(rb * h, dtype=np.uint8)
        rc = getattr(lib, fn_name)(
            raw_gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            gamma_gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, float(strength), float(thr),
        )
        if rc != 0:
            raise RuntimeError(f"{fn_name} failed with status {rc}")
        return out
    return py_fallback(raw_gray, gamma_gray, strength, thr)  # type: ignore[operator]


def floyd_serp_to_xtg(gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    return _call_xtg_1in("floyd_serp_to_xtg", _floyd_serp_to_xtg_py, gray, strength, thr)


def atkinson_serp_to_xtg(gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    return _call_xtg_1in("atkinson_serp_to_xtg", _atkinson_serp_to_xtg_py, gray, strength, thr)


def ostromoukhov_serp_to_xtg(gray: np.ndarray, strength: float, thr: float) -> np.ndarray:
    return _call_xtg_1in("ostromoukhov_serp_to_xtg", _ostromoukhov_serp_to_xtg_py, gray, strength, thr)


def hybrid_bubble_clean_to_xtg(
    raw_gray: np.ndarray, gamma_gray: np.ndarray, strength: float, thr: float
) -> np.ndarray:
    return _call_xtg_2in(
        "hybrid_bubble_clean_to_xtg", _hybrid_bubble_clean_to_xtg_py, raw_gray, gamma_gray, strength, thr
    )


def hybrid_ostromoukhov_bubble_clean_to_xtg(
    raw_gray: np.ndarray, gamma_gray: np.ndarray, strength: float, thr: float
) -> np.ndarray:
    return _call_xtg_2in(
        "hybrid_ostromoukhov_bubble_clean_to_xtg",
        _hybrid_ostromoukhov_bubble_clean_to_xtg_py,
        raw_gray,
        gamma_gray,
        strength,
        thr,
    )


def floyd_serp_to_xth(gray: np.ndarray, strength: float) -> np.ndarray:
    gray = _validate_gray_2d(gray, "gray")
    h, w = gray.shape
    lib = _load_native()
    if lib is not None:
        cb = (h + 7) // 8
        out = np.empty(w * cb * 2, dtype=np.uint8)
        rc = lib.floyd_serp_to_xth(
            gray.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w, h, float(strength),
        )
        if rc != 0:
            raise RuntimeError(f"floyd_serp_to_xth failed with status {rc}")
        return out
    return _floyd_serp_to_xth_py(gray, strength)


def box_project_u8(
    content_u8: np.ndarray,
    dark_u8: np.ndarray | None,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> tuple[list[int] | None, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Single-pass row/col projection + tight bounding-box trim over [x0, y0, x1, y1)."""
    content_u8 = np.ascontiguousarray(content_u8, dtype=np.uint8)
    if content_u8.ndim != 2:
        raise ValueError(f"content_u8 must be 2D, got ndim={content_u8.ndim}")
    img_h, img_w = content_u8.shape
    if dark_u8 is not None:
        dark_u8 = np.ascontiguousarray(dark_u8, dtype=np.uint8)
        if dark_u8.shape != content_u8.shape:
            raise ValueError(f"dark_u8 shape {dark_u8.shape} != content_u8 shape {content_u8.shape}")
    if x0 < 0 or y0 < 0 or x1 > img_w or y1 > img_h or x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid subbox [{x0}, {y0}, {x1}, {y1}) for image {img_w}x{img_h}")

    bh, bw = y1 - y0, x1 - x0
    lib = _load_native()
    if lib is not None:
        rs = np.empty(bh, dtype=np.int32)
        cs = np.empty(bw, dtype=np.int32)
        trim = np.empty(4, dtype=np.int32)
        if dark_u8 is not None:
            drs = np.empty(bh, dtype=np.int32)
            dcs = np.empty(bw, dtype=np.int32)
            rc = lib.box_project_u8(
                content_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                dark_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                img_w, img_h, x0, y0, x1, y1,
                rs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                cs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                drs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                dcs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                trim.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            )
        else:
            drs = None
            dcs = None
            null_u8 = ctypes.POINTER(ctypes.c_uint8)()
            null_i32 = ctypes.POINTER(ctypes.c_int)()
            rc = lib.box_project_u8(
                content_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                null_u8,
                img_w, img_h, x0, y0, x1, y1,
                rs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                cs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                null_i32,
                null_i32,
                trim.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            )
        if rc < 0:
            raise RuntimeError(f"box_project_u8 failed with status {rc}")
        if rc == 0:
            return None, rs, cs, drs, dcs
        return [int(trim[0]), int(trim[1]), int(trim[2]), int(trim[3])], rs, cs, drs, dcs

    # Pure-NumPy fallback
    sub = content_u8[y0:y1, x0:x1] != 0
    rs = sub.sum(axis=1, dtype=np.int32)
    cs = sub.sum(axis=0, dtype=np.int32)
    drs = None
    dcs = None
    if dark_u8 is not None:
        dsub = dark_u8[y0:y1, x0:x1] != 0
        drs = dsub.sum(axis=1, dtype=np.int32)
        dcs = dsub.sum(axis=0, dtype=np.int32)
    nz_y = np.flatnonzero(rs)
    if nz_y.size == 0:
        return None, rs, cs, drs, dcs
    nz_x = np.flatnonzero(cs)
    tbox = [x0 + int(nz_x[0]), y0 + int(nz_y[0]), x0 + int(nz_x[-1]) + 1, y0 + int(nz_y[-1]) + 1]
    return tbox, rs, cs, drs, dcs


def cc_find_bboxes_subbox_ds(
    content_u8: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    step: int,
    min_side_ds: int,
    min_area_ds: int,
    max_boxes: int = 32,
) -> list[list[int]]:
    """Block-OR downsample [x0, y0, x1, y1) by `step` and extract 8-CC bboxes in full-page coords."""
    content_u8 = np.ascontiguousarray(content_u8, dtype=np.uint8)
    if content_u8.ndim != 2:
        raise ValueError(f"content_u8 must be 2D, got ndim={content_u8.ndim}")
    img_h, img_w = content_u8.shape
    if x0 < 0 or y0 < 0 or x1 > img_w or y1 > img_h or x1 <= x0 or y1 <= y0:
        raise ValueError(f"Invalid subbox [{x0}, {y0}, {x1}, {y1}) for image {img_w}x{img_h}")
    if not (1 <= step <= 64):
        raise ValueError(f"step must be in [1, 64], got {step}")
    if max_boxes <= 0:
        raise ValueError(f"max_boxes must be > 0, got {max_boxes}")

    lib = _load_native()
    if lib is not None:
        out_buf = np.empty(max_boxes * 4, dtype=np.int32)
        n = lib.cc_find_bboxes_subbox_ds(
            content_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            img_w, img_h, x0, y0, x1, y1, step, min_side_ds, min_area_ds,
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            max_boxes,
        )
        if n < 0:
            raise RuntimeError(f"cc_find_bboxes_subbox_ds failed with status {n}")
        return [
            [int(out_buf[k * 4]), int(out_buf[k * 4 + 1]), int(out_buf[k * 4 + 2]), int(out_buf[k * 4 + 3])]
            for k in range(n)
        ]

    # Pure-NumPy fallback
    sub = content_u8[y0:y1, x0:x1] != 0
    bh, bw = sub.shape
    sh = (bh + step - 1) // step
    sw = (bw + step - 1) // step
    padded = np.pad(sub, ((0, sh * step - bh), (0, sw * step - bw)), mode="constant", constant_values=False)
    ds = padded.reshape(sh, step, sw, step).any(axis=(1, 3))
    raw_boxes = _cc_find_bboxes_py(ds, min_side_ds, min_area_ds, max_boxes)
    return [
        [
            x0 + b[0] * step,
            y0 + b[1] * step,
            min(x1, x0 + (b[2] + 1) * step),
            min(y1, y0 + (b[3] + 1) * step),
        ]
        for b in raw_boxes
    ]


def cc_label_u8(mask: np.ndarray, max_bboxes: int = 65536) -> tuple[np.ndarray, np.ndarray, int]:
    """Full-resolution 8-connected component labeling.

    Returns `(labels_i32_2d, bboxes_i32_Nx5, total_count)` where each bbox row is
    `[x0, y0, x1_excl, y1_excl, pixel_count]` for 1-based labels `1..min(total_count, max_bboxes)`.
    """
    mask_u8 = _validate_gray_2d(mask, "mask")
    if max_bboxes < 0:
        raise ValueError(f"max_bboxes must be >= 0, got {max_bboxes}")
    h, w = mask_u8.shape
    lib = _load_native()
    if lib is not None:
        labels = np.empty((h, w), dtype=np.int32)
        if max_bboxes > 0:
            bbox_buf = np.empty((max_bboxes, 5), dtype=np.int32)
            bbox_ptr = bbox_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
        else:
            bbox_buf = np.empty((0, 5), dtype=np.int32)
            bbox_ptr = ctypes.POINTER(ctypes.c_int)()
        n = lib.cc_label_u8(
            mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
            labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bbox_ptr,
            max_bboxes,
        )
        if n < 0:
            raise RuntimeError(f"cc_label_u8 failed with status {n}")
        stored = min(n, max_bboxes)
        return labels, bbox_buf[:stored].copy(), int(n)
    return _cc_label_u8_py(mask_u8 != 0, max_bboxes)


def flood_fill_exterior_u8(barrier: np.ndarray, seeds: np.ndarray | None = None) -> np.ndarray:
    """Exact 4-connected exterior flood-fill (returns 1 for barrier + enclosed interior, 0 for exterior)."""
    bar_u8 = _validate_gray_2d(barrier, "barrier")
    h, w = bar_u8.shape
    seeds_u8: np.ndarray | None = None
    if seeds is not None:
        seeds_u8 = _validate_gray_2d(seeds, "seeds")
        if seeds_u8.shape != (h, w):
            raise ValueError(f"seeds shape {seeds_u8.shape} != barrier shape {(h, w)}")
    lib = _load_native()
    if lib is not None:
        out = np.empty((h, w), dtype=np.uint8)
        seeds_ptr = (
            seeds_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if seeds_u8 is not None
            else ctypes.POINTER(ctypes.c_uint8)()
        )
        rc = lib.flood_fill_exterior_u8(
            bar_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            seeds_ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
        )
        if rc != 0:
            raise RuntimeError(f"flood_fill_exterior_u8 failed with status {rc}")
        return out
    return _flood_fill_exterior_u8_py(bar_u8, seeds_u8)
