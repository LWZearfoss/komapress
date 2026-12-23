"""Slanted/diagonal-gutter Sparse-Radon polygon masking and bubble-safe wide panoramic panel sub-splitting."""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from komapress._geom import REF_PAGE_DIM, WHITE_GUTTER_THR, PanelRegion, find_runs, line_is_continuous_border
from komapress._veto import cut_slices_speech_bubble
from komapress.image_ops import _bubble_flank_half, _find_best_vertical_seam, _shift_seam_off_bubble


def _clip_poly_halfplane(
    poly: list[tuple[float, float]], a: float, b: float, c: float
) -> list[tuple[float, float]]:
    """Sutherland-Hodgman clip a convex polygon to the half-plane `a*x + b*y + c <= 0`."""
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = a * p1[0] + b * p1[1] + c
        d2 = a * p2[0] + b * p2[1] + c
        in1 = d1 <= 1e-6
        in2 = d2 <= 1e-6
        if in1:
            out.append(p1)
        if in1 != in2:
            denom = d1 - d2
            if abs(denom) > 1e-9:
                t = d1 / denom
                out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
    return out


def _poly_area(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * abs(s)


def _rasterize_local_poly(poly: list[tuple[float, float]], x0: int, y0: int, bw: int, bh: int) -> np.ndarray:
    m = Image.new("L", (bw, bh), 0)
    pts = [(int(round(px - x0)), int(round(py - y0))) for px, py in poly]
    if len(pts) >= 3:
        ImageDraw.Draw(m).polygon(pts, fill=255)
    return np.asarray(m, dtype=np.uint8) > 0


def _tight_bbox_in_poly(
    g: np.ndarray, poly: list[tuple[float, float]], bg_val: int, white_gutter_thr: int
) -> tuple[int, int, int, int] | None:
    """Compute tight non-gutter bounding box of pixels strictly inside `poly`."""
    H, W = g.shape
    if len(poly) < 3:
        return None
    px0 = max(0, min(W - 1, int(math.floor(min(p[0] for p in poly)))))
    py0 = max(0, min(H - 1, int(math.floor(min(p[1] for p in poly)))))
    px1 = max(px0 + 1, min(W, int(math.ceil(max(p[0] for p in poly)))))
    py1 = max(py0 + 1, min(H, int(math.ceil(max(p[1] for p in poly)))))
    bw, bh = px1 - px0, py1 - py0
    if bw < 2 or bh < 2:
        return None
    pm = _rasterize_local_poly(poly, px0, py0, bw, bh)
    sub = g[py0:py1, px0:px1]
    ink = pm & ((sub < white_gutter_thr) if bg_val == 255 else (sub > 28))
    ys = np.flatnonzero(ink.any(axis=1))
    if ys.size == 0:
        return None
    xs = np.flatnonzero(ink.any(axis=0))
    if xs.size == 0:
        return None
    return (px0 + int(xs[0]), py0 + int(ys[0]), px0 + int(xs[-1]) + 1, py0 + int(ys[-1]) + 1)


def find_best_diagonal_cut(
    g: np.ndarray,
    box: tuple[int, int, int, int],
    poly: list[tuple[float, float]],
    bg_val: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], int] | None:
    """Find a genuine slanted gutter splitting `(box, poly)` into 2 polygon regions.

    Requires:
    - Clean slanted gutter core (`>= 86%` pure gutter, perpendicular thickness `>= 4.5px`)
    - Continuous straight ruled ink panel borders + left/right width parallelism on BOTH flanks
      (rejects diagonal swords, speedlines, crosshatching, hair, and light beams)
    - Speech-bubble veto run on the rectified inner gutter strip
    - Substantial area (`>= 14%`) and real artwork (`>= 6%` ink density) on both sides
    """
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    dpi_scale = max(0.45, max(g.shape[0], g.shape[1]) / REF_PAGE_DIM)
    min_diag_dim = max(48, int(round(0.10 * max(g.shape[0], g.shape[1]))))
    if bw < min_diag_dim or bh < min_diag_dim:
        return None

    sub = g[y0:y1, x0:x1]
    is_white_bg = bg_val == 255
    gut_ratio = float((sub >= 215).mean()) if is_white_bg else float((sub <= 28).mean())
    if gut_ratio < 0.005:
        return None

    pmask = _rasterize_local_poly(poly, x0, y0, bw, bh)
    ds = max(2, min(bw, bh) // 160)
    sw, sh = bw // ds, bh // ds
    if sw < 28 or sh < 28:
        return None

    sub_ds = sub[: sh * ds, : sw * ds].reshape(sh, ds, sw, ds)
    if is_white_bg:
        gut_ds = (sub_ds >= 215).mean(axis=(1, 3)) >= 0.62
    else:
        gut_ds = (sub_ds <= 28).mean(axis=(1, 3)) >= 0.65
    pm_ds = pmask[: sh * ds, : sw * ds].reshape(sh, ds, sw, ds).any(axis=(1, 3))

    best: tuple[float, list[tuple[float, float]], list[tuple[float, float]], int] | None = None
    coarse_degs = list(range(-45, -5, 3)) + list(range(6, 46, 3))

    for fam in (0, 1):
        gd = gut_ds if fam == 0 else gut_ds.T
        md = pm_ds if fam == 0 else pm_ds.T
        H_d, W_d = gd.shape
        cx_d = W_d * 0.5
        xs_d = np.arange(W_d, dtype=np.float32)
        cols_d = np.arange(W_d, dtype=np.int32)
        y_lo = int(0.14 * H_d)
        y_hi = int(0.86 * H_d)
        if y_hi <= y_lo:
            continue
        min_span = int(0.62 * W_d)
        min_votes = int(0.84 * min_span)

        # Sparse Radon Transform: only active (gutter & inside-polygon) pixels vote via 1D bincount
        py_g, px_g = np.nonzero(gd & md)
        if py_g.size < min_votes:
            continue
        pad_r = W_d + H_d + 4
        n_bins = 2 * pad_r + H_d

        cands: list[tuple[float, int, int]] = []
        for deg in coarse_degs:
            m = math.tan(math.radians(deg))
            dy = np.round(m * (xs_d - cx_d)).astype(np.int32)
            votes = np.bincount(py_g - dy[px_g] + pad_r, minlength=n_bins)
            slice_v = votes[pad_r + y_lo : pad_r + y_hi + 1]
            cand_offs = np.flatnonzero(slice_v >= min_votes)
            if cand_offs.size == 0:
                continue
            cand_ycs = y_lo + cand_offs
            ys = cand_ycs[:, None] + dy[None, :]
            valid = (ys >= 0) & (ys < H_d)
            ys_c = np.clip(ys, 0, H_d - 1)
            span_cnt = (valid & md[ys_c, cols_d[None, :]]).sum(axis=1)
            ok = span_cnt >= min_span
            if not ok.any():
                continue
            frac = slice_v[cand_offs] / np.maximum(1, span_cnt)
            good_mask = np.zeros(y_hi - y_lo + 1, dtype=bool)
            good_mask[cand_offs[ok & (frac >= 0.85)]] = True
            for rs, re in find_runs(good_mask, 1):
                rw = re - rs
                if rw > max(18, int(0.16 * H_d)):
                    continue
                yc_mid = y_lo + (rs + re - 1) // 2
                c_pos = np.clip(np.searchsorted(cand_offs, np.arange(rs, re)), 0, len(frac) - 1)
                f_peak = float(frac[c_pos].max())
                cands.append((f_peak - 0.008 * max(0, rw - 6), deg, int(yc_mid)))

        if not cands:
            continue

        cands.sort(key=lambda t: -t[0])
        peaks: list[tuple[float, int, int]] = []
        for sc_c, deg, yc_d in cands:
            if all(abs(deg - p[1]) >= 5 or abs(yc_d - p[2]) >= 8 for p in peaks):
                peaks.append((sc_c, deg, yc_d))
            if len(peaks) >= 5:
                break

        img_f = sub if fam == 0 else sub.T
        pm_f = pmask if fam == 0 else pmask.T
        Hf, Wf = img_f.shape
        cxf = Wf * 0.5
        xsf = np.arange(Wf, dtype=np.float32)
        cols_f = np.arange(Wf, dtype=np.int32)

        for _, deg0, yc_d0 in peaks:
            yc0 = int(round((yc_d0 + 0.5) * ds))
            best_strip = None
            for d_deg in (-2.5, -1.5, -0.75, 0.0, 0.75, 1.5, 2.5):
                deg = deg0 + d_deg
                if not (5.5 <= abs(deg) <= 46.0):
                    continue
                m = math.tan(math.radians(deg))
                inv_cos = math.hypot(1.0, m)
                y_line = np.round(yc0 + m * (xsf - cxf)).astype(np.int32)
                in_b = (y_line >= 0) & (y_line < Hf)
                y_c = np.clip(y_line, 0, Hf - 1)
                in_p = in_b & pm_f[y_c, cols_f]
                L_in = int(in_p.sum())
                if L_in < int(0.65 * Wf):
                    continue
                xs_in = np.flatnonzero(in_p)
                y_in = y_line[xs_in]

                half_s = int(math.ceil(max(44.0, 3.0 * ds) * inv_cos))
                offs = np.arange(-half_s, half_s + 1, dtype=np.int32)
                yy_grid = np.clip(y_in[None, :] + offs[:, None], 0, Hf - 1)
                strip = img_f[yy_grid, xs_in[None, :]]
                row_gut = ((strip >= 212) if is_white_bg else (strip <= 26)).mean(axis=1)

                min_row_gut = 0.86 if is_white_bg else 0.90
                runs = find_runs(row_gut >= min_row_gut, 4)
                if not runs:
                    continue
                mid_r = half_s
                center_runs = [
                    (rs, re)
                    for rs, re in runs
                    if abs(0.5 * (rs + re) - mid_r) <= max(18, 3 * ds + 6) * inv_cos
                ]
                if not center_runs:
                    continue
                gs, ge = max(center_runs, key=lambda r: r[1] - r[0])
                gut_w_perp = (ge - gs) / inv_cos
                min_gut_w = max(2.5, 4.5 * min(1.0, min(bw, bh) / 800.0))
                if gut_w_perp < min_gut_w or gut_w_perp > max(36.0, 0.08 * min(bw, bh)):
                    continue

                gut_frac = float(row_gut[gs:ge].mean())
                search_b = max(8, int(round(12 * inv_cos)))
                if is_white_bg:
                    up_m = (
                        float((strip[max(0, gs - search_b) : gs, :] < 150).mean(axis=1).max())
                        if gs > 0
                        else 0.0
                    )
                    dn_m = (
                        float((strip[ge : min(strip.shape[0], ge + search_b), :] < 150).mean(axis=1).max())
                        if ge < strip.shape[0]
                        else 0.0
                    )
                    b_score = up_m + dn_m
                else:
                    b_score = 0.0

                loc_score = 0.05 * min(gut_w_perp, 40.0) + gut_frac + 0.6 * b_score
                if best_strip is None or loc_score > best_strip[0]:
                    best_strip = (loc_score, gut_frac, m, inv_cos, yc0, mid_r, gs, ge, gut_w_perp, strip, L_in)

            if best_strip is None:
                continue

            _, gut_frac, m, inv_cos, yc, mid_r, gs, ge, _gut_w_perp, strip, L_in = best_strip
            search_b = max(8, int(round(12 * inv_cos)))
            if is_white_bg:
                up_band = strip[max(0, gs - search_b) : gs, :] < 150
                dn_band = strip[ge : min(strip.shape[0], ge + search_b), :] < 150
                has_up = any(line_is_continuous_border(up_band[r], 0.45) for r in range(up_band.shape[0]))
                has_dn = any(line_is_continuous_border(dn_band[r], 0.45) for r in range(dn_band.shape[0]))
                if not (has_up and has_dn):
                    continue
                t3 = L_in // 3
                if t3 >= max(12, int(round(24 * dpi_scale))):
                    lg = (strip[:, :t3] >= 212).mean(axis=1)
                    rg = (strip[:, L_in - t3 :] >= 212).mean(axis=1)
                    l_s, l_e = gs, ge
                    while l_s > 0 and lg[l_s - 1] >= 0.80:
                        l_s -= 1
                    while l_e < strip.shape[0] and lg[l_e] >= 0.80:
                        l_e += 1
                    r_s, r_e = gs, ge
                    while r_s > 0 and rg[r_s - 1] >= 0.80:
                        r_s -= 1
                    while r_e < strip.shape[0] and rg[r_e] >= 0.80:
                        r_e += 1
                    wl = float(l_e - l_s) / inv_cos
                    wr = float(r_e - r_s) / inv_cos
                    if max(wl, wr) > max(min(wl, wr) * 1.40, min(wl, wr) + 6.0):
                        continue
            else:
                up_band = strip[max(0, gs - search_b) : gs, :]
                dn_band = strip[ge : min(strip.shape[0], ge + search_b), :]
                if up_band.size == 0 or dn_band.size == 0:
                    continue
                if float((up_band >= 95).mean()) < 0.55 or float((dn_band >= 95).mean()) < 0.55:
                    continue

            core_s = gs + 1 if (ge - gs) >= 6 else gs
            core_e = ge - 1 if (ge - gs) >= 6 else ge
            if cut_slices_speech_bubble(strip, 0, core_s, core_e, 0, L_in, veto_wide_bridge=False):
                continue

            yc_ctr = yc + 0.5 * ((gs + ge - 1) - 2 * mid_r)
            if fam == 0:
                a, b_coef, c = -m, 1.0, m * (x0 + cxf) - y0 - yc_ctr
            else:
                a, b_coef, c = 1.0, -m, m * (y0 + cxf) - x0 - yc_ctr

            pa = _clip_poly_halfplane(poly, a, b_coef, c)
            pb = _clip_poly_halfplane(poly, -a, -b_coef, -c)
            area_tot = max(1.0, _poly_area(poly))
            aa, ab = _poly_area(pa), _poly_area(pb)
            if min(aa, ab) / area_tot < 0.14:
                continue

            ma = _rasterize_local_poly(pa, x0, y0, bw, bh)
            mb = _rasterize_local_poly(pb, x0, y0, bw, bh)
            if is_white_bg:
                ink_a = float((sub[ma] < WHITE_GUTTER_THR).mean()) if ma.any() else 0.0
                ink_b = float((sub[mb] < WHITE_GUTTER_THR).mean()) if mb.any() else 0.0
            else:
                ink_a = float((sub[ma] > 40).mean()) if ma.any() else 0.0
                ink_b = float((sub[mb] > 40).mean()) if mb.any() else 0.0
            if ink_a < 0.06 or ink_b < 0.06:
                continue

            score = gut_frac + 0.25 * (L_in / float(Wf)) + 0.15 * min(aa, ab) / area_tot
            if best is None or score > best[0]:
                best = (score, pa, pb, fam)

    if best is None:
        return None
    return (best[1], best[2], best[3])


def split_diagonal_region(
    g: np.ndarray,
    box: tuple[int, int, int, int],
    poly: list[tuple[float, float]],
    bg_val: int,
    page_area: int,
    rtl: bool,
    depth: int = 0,
    max_depth: int = 2,
) -> list[PanelRegion]:
    """Recursively split a large region along genuine slanted gutters, preserving exact reading order."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    if depth >= max_depth or (bw * bh) / float(max(1, page_area)) < 0.34:
        int_poly = tuple((int(round(px)), int(round(py))) for px, py in poly) if depth > 0 else None
        return [PanelRegion(box=box, polygon=int_poly)]

    cut = find_best_diagonal_cut(g, box, poly, bg_val)
    if cut is None:
        int_poly = tuple((int(round(px)), int(round(py))) for px, py in poly) if depth > 0 else None
        return [PanelRegion(box=box, polygon=int_poly)]

    pa, pb, fam = cut
    ordered_polys = [pb, pa] if (fam == 1 and rtl) else [pa, pb]

    H, W = g.shape
    min_side = max(16, int(round(min(W, H) * 0.08)))
    children: list[tuple[tuple[int, int, int, int], list[tuple[float, float]]]] = []
    for p in ordered_polys:
        tbox = _tight_bbox_in_poly(g, p, bg_val, WHITE_GUTTER_THR)
        if tbox is None:
            int_poly = tuple((int(round(px)), int(round(py))) for px, py in poly) if depth > 0 else None
            return [PanelRegion(box=box, polygon=int_poly)]
        cw, ch = tbox[2] - tbox[0], tbox[3] - tbox[1]
        if min(cw, ch) < min_side or (cw * ch) / float(max(1, page_area)) < 0.03:
            int_poly = tuple((int(round(px)), int(round(py))) for px, py in poly) if depth > 0 else None
            return [PanelRegion(box=box, polygon=int_poly)]
        children.append((tbox, p))

    out: list[PanelRegion] = []
    for cbox, cpoly in children:
        out.extend(split_diagonal_region(g, cbox, cpoly, bg_val, page_area, rtl, depth + 1, max_depth))
    return out


def _col_hits_wide_panel_bubble(sub: np.ndarray, x: int) -> bool:
    """Detect if vertical column `x` inside a wide panoramic panel slices a 1-, 2-, or 3+-line speech bubble."""
    bh, bw = sub.shape
    dpi_scale = max(0.45, max(bh, bw) / REF_PAGE_DIM)
    edge_m = max(6, int(round(8 * dpi_scale)))
    if x < edge_m or x >= bw - edge_m or bh < max(36, int(round(60 * dpi_scale))):
        return False
    cut_r = max(2, int(round(3 * dpi_scale)))
    if cut_slices_speech_bubble(sub, 1, max(0, x - cut_r), min(bw, x + cut_r), 0, bh, veto_frame=False):
        return True

    half = max(8, int(round(14 * dpi_scale)))
    x0, x1 = max(0, x - half), min(bw, x + half + 1)
    strip = sub[:, x0:x1]
    rel = x - x0
    white_row = (strip >= 232).mean(axis=1) >= 0.90
    has_bubble_row = (strip >= 232).mean(axis=1) >= 0.42
    min_run_h = max(14, int(round(26 * dpi_scale)))
    min_flank = max(5, int(round(8 * dpi_scale)))
    min_lh = max(4, int(round(7 * dpi_scale)))
    max_lh = max(24, int(round(44 * dpi_scale)))
    for y0, y1 in find_runs(has_bubble_row, min_run_h):
        patch = strip[y0:y1, :]
        if int(white_row[y0:y1].sum()) < max(3, int(round(4 * dpi_scale))):
            continue
        if float(((patch >= 145) & (patch < 228)).mean()) > 0.14:
            continue
        dark = patch < 145
        left_d = dark[:, :rel]
        right_d = dark[:, rel + 1 :]
        if left_d.shape[1] < min_flank or right_d.shape[1] < min_flank:
            continue
        for ly0, ly1 in find_runs(~white_row[y0:y1], min_lh):
            if ly1 - ly0 > max_lh:
                continue
            lb = left_d[ly0:ly1, :]
            rb = right_d[ly0:ly1, :]
            if 0.08 <= float(lb.mean()) <= 0.65 and 0.08 <= float(rb.mean()) <= 0.65:
                tl = float((lb[:, 1:] != lb[:, :-1]).mean())
                tr = float((rb[:, 1:] != rb[:, :-1]).mean())
                if tl >= 0.04 and tr >= 0.04:
                    return True
    return False


def subsplit_wide_panoramic_region(
    g: np.ndarray,
    region: PanelRegion,
    *,
    bg_val: int,
    rtl: bool,
    target_w: int,
    target_h: int,
) -> list[PanelRegion]:
    """Sub-split a genuine ultra-wide panoramic panel (`2.2 <= w/h <= 5.0`) into 2 zoomed RTL/LTR halves."""
    if region.polygon is not None or region.mask is not None:
        return [region]
    H, W = g.shape
    x0, y0, x1, y1 = region.box
    bw, bh = x1 - x0, y1 - y0
    if bw < max(160, int(round(0.28 * W))) or bh < max(72, int(round(0.14 * H))):
        return [region]
    aspect = bw / float(bh)
    if not (2.2 <= aspect <= 5.0) or bw < 0.78 * W:
        return [region]
    if (target_w / float(bw)) >= 0.75 * (target_h / float(bh)):
        return [region]

    sub = g[y0:y1, x0:x1]
    mid, clean = _find_best_vertical_seam(sub, bw / 2.0, int(bw * 0.40), int(bw * 0.60))
    pad_clear = _bubble_flank_half(bw) + 4
    lo_s, hi_s = max(pad_clear + 4, int(bw * 0.30)), min(bw - pad_clear - 4, int(bw * 0.70))
    if hi_s <= lo_s:
        return [region]
    mid, shifted, mid_clear = _shift_seam_off_bubble(sub, mid, lo_s, hi_s)
    if not mid_clear:
        return [region]

    hit_cache: dict[int, bool] = {}
    q3, q2 = (3 * pad_clear) // 4, pad_clear // 2
    offsets = (-pad_clear, -q3, -q2, -4, 0, 4, q2, q3, pad_clear)

    def _hit_any_bubble(px: int) -> bool:
        if px < 6 or px >= bw - 6:
            return False
        res = hit_cache.get(px)
        if res is None:
            res = _col_hits_wide_panel_bubble(sub, px)
            hit_cache[px] = res
        return res

    def _seam_fully_clear(px: int) -> bool:
        if px - pad_clear < 0 or px + pad_clear >= bw:
            return False
        if any(_hit_any_bubble(px + k) for k in offsets):
            return False
        _, _, ml_clear = _shift_seam_off_bubble(sub, px, px, px)
        return ml_clear

    if not _seam_fully_clear(mid):
        found_safe = False
        max_r = max(mid - lo_s, hi_s - mid)
        for d in range(6, max_r + 1, 6):
            if mid - d >= lo_s and _seam_fully_clear(mid - d):
                mid = mid - d
                shifted = True
                found_safe = True
                break
            if mid + d <= hi_s and _seam_fully_clear(mid + d):
                mid = mid + d
                shifted = True
                found_safe = True
                break
        if not found_safe:
            return [region]

    ov = 0 if (shifted or (clean and mid_clear)) else int(round(bw * 0.015))
    lx0, lx1 = x0, min(x1, x0 + mid + ov)
    rx0, rx1 = max(x0, x0 + mid - ov), x1
    min_sub_w = max(48, int(round(0.10 * W)))
    if (lx1 - lx0) < min_sub_w or (rx1 - rx0) < min_sub_w:
        return [region]

    left_sub = g[y0:y1, lx0:lx1]
    right_sub = g[y0:y1, rx0:rx1]
    if bg_val == 255:
        d_l = float((left_sub < WHITE_GUTTER_THR).mean())
        d_r = float((right_sub < WHITE_GUTTER_THR).mean())
    else:
        d_l = float((left_sub > 40).mean())
        d_r = float((right_sub > 40).mean())
    if d_l < 0.08 or d_r < 0.08:
        return [region]

    left = PanelRegion((lx0, y0, lx1, y1))
    right = PanelRegion((rx0, y0, rx1, y1))
    return [right, left] if rtl else [left, right]
