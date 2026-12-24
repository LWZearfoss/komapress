"""Orthogonal speech-bubble / typography cut-veto predicates and gutter-footnote absorption."""

from __future__ import annotations

import numpy as np

from komapress._geom import (
    BLACK_GUTTER_THR,
    BUBBLE_INK_THR,
    DARK_BORDER_THR,
    PAPER_WHITE_THR,
    REF_PAGE_DIM,
    WHITE_GUTTER_THR,
    WHITE_TEXT_THR,
    border_col_mask,
    cluster_indices,
    find_runs,
    has_continuous_border_in_band,
    line_is_continuous_border,
)


def _veto_black_gutter_text(
    patch: np.ndarray,
    in_cut: np.ndarray,
    bs: int,
    be: int,
    depth: int,
    L: int,
    dpi_scale: float,
    flank_d: int,
) -> bool:
    """Veto cuts bisecting white-on-black speech bubbles (Mode 1c) or white titles/captions (Mode 1d)."""
    # Mode 1c: Localized bright-pixel clusters directly inside `in_cut`
    bright_cols = (in_cut > WHITE_TEXT_THR).any(axis=0)
    if bright_cols.any():
        c_gap = max(8, int(round(18 * dpi_scale)))
        pad_x = max(6, int(round(16 * dpi_scale)))
        for x0, x1 in cluster_indices(bright_cols, max_gap=c_gap):
            lx0, lx1 = max(0, x0 - pad_x), min(L, x1 + pad_x)
            sub_cut = in_cut[:, lx0:lx1]
            if sub_cut.shape[1] < 2:
                continue
            bright_tr = ((sub_cut[:, 1:] > WHITE_TEXT_THR) != (sub_cut[:, :-1] > WHITE_TEXT_THR)).sum(axis=1)
            if bright_tr.size == 0 or int(bright_tr.max()) < 4:
                continue
            side_a = patch[max(0, bs - flank_d) : max(1, bs), lx0:lx1]
            side_b = patch[min(depth - 1, be) : min(depth, be + flank_d), lx0:lx1]
            if side_a.size == 0 or side_b.size == 0:
                continue
            if (
                float((side_a <= BLACK_GUTTER_THR).mean()) >= 0.42
                and float((side_b <= BLACK_GUTTER_THR).mean()) >= 0.42
                and float((side_a >= PAPER_WHITE_THR).mean()) >= 0.03
                and float((side_b >= PAPER_WHITE_THR).mean()) >= 0.03
            ):
                return True

    # Mode 1d: Between-word / between-line white text straddling a narrow solid-black gutter
    # Bounded to narrow typographic gaps (~12*dpi_scale, never >=20px full panel gutters!).
    if (be - bs) > max(10, int(round(12 * dpi_scale))) or bs < 2 or be > depth - 2:
        return False
    sa_all = patch[max(0, bs - flank_d) : bs, :]
    sb_all = patch[be : min(depth, be + flank_d), :]
    if sa_all.shape[0] < 2 or sb_all.shape[0] < 2:
        return False
    both_w = (sa_all > WHITE_TEXT_THR).any(axis=0) & (sb_all > WHITE_TEXT_THR).any(axis=0)
    if not both_w.any():
        return False

    w_gap = max(6, int(round(9 * dpi_scale)))
    min_cw = max(6, int(round(10 * dpi_scale)))
    max_cw = max(72, int(0.45 * L))
    sep_d = max(3, int(round(4 * dpi_scale)))
    sep_w = max(3, int(round(3 * dpi_scale)))
    for cx0, cx1 in cluster_indices(both_w, max_gap=w_gap):
        cw = cx1 - cx0
        if not (min_cw <= cw <= max_cw):
            continue
        top_ok = (
            cx0 <= 1
            or float(
                (patch[max(0, bs - sep_d) : min(depth, be + sep_d), max(0, cx0 - sep_w) : cx0] <= BLACK_GUTTER_THR).mean()
            )
            >= 0.85
        )
        bot_ok = (
            cx1 >= L - 1
            or float(
                (patch[max(0, bs - sep_d) : min(depth, be + sep_d), cx1 : min(L, cx1 + sep_w)] <= BLACK_GUTTER_THR).mean()
            )
            >= 0.85
        )
        if not (top_ok and bot_ok):
            continue
        sa, sb = sa_all[:, cx0:cx1], sb_all[:, cx0:cx1]
        dba, dbb = float((sa <= BLACK_GUTTER_THR).mean()), float((sb <= BLACK_GUTTER_THR).mean())
        wa, wb = float((sa > WHITE_TEXT_THR).mean()), float((sb > WHITE_TEXT_THR).mean())
        if dba >= 0.22 and dbb >= 0.22 and 0.08 <= wa <= 0.78 and 0.08 <= wb <= 0.78:
            twa = max(
                float(((sa[:, 1:] > WHITE_TEXT_THR) != (sa[:, :-1] > WHITE_TEXT_THR)).mean()),
                float(((sa[1:, :] > WHITE_TEXT_THR) != (sa[:-1, :] > WHITE_TEXT_THR)).mean()),
            )
            twb = max(
                float(((sb[:, 1:] > WHITE_TEXT_THR) != (sb[:, :-1] > WHITE_TEXT_THR)).mean()),
                float(((sb[1:, :] > WHITE_TEXT_THR) != (sb[:-1, :] > WHITE_TEXT_THR)).mean()),
            )
            if twa >= 0.08 and twb >= 0.08:
                return True
    return False


def _veto_white_borderless_bubble(
    patch: np.ndarray,
    in_cut_core: np.ndarray,
    bs: int,
    be: int,
    depth: int,
    L: int,
    max_dim: int,
    dpi_scale: float,
    flank_d: int,
) -> bool:
    """Mode 2b: Veto cuts falling cleanly between two lines of text in a borderless white bubble.

    Masks out columns belonging to continuous flanking panel frame lines before clustering so
    bubbles sitting tightly beside a panel border never fuse with the border and bypass the veto,
    and checks clean-white gutter locality per cluster so stray gutter dust elsewhere cannot blind it.
    """
    max_gap = max(18, int(round(0.025 * max_dim)))
    if (be - bs) > max_gap or bs < 2 or be > depth - 2:
        return False
    sa_all = patch[max(0, bs - flank_d) : bs, :]
    sb_all = patch[be : min(depth, be + flank_d), :]
    if sa_all.shape[0] < 2 or sb_all.shape[0] < 2:
        return False

    edge_d = max(5, int(round(5 * dpi_scale)))
    edge_a_all = patch[max(0, bs - edge_d) : bs, :] < DARK_BORDER_THR
    edge_b_all = patch[be : min(depth, be + edge_d), :] < DARK_BORDER_THR
    border_run = max(24, int(round(48 * dpi_scale)))
    border_cols = border_col_mask(edge_a_all, border_run) | border_col_mask(edge_b_all, border_run)
    both_dark = (sa_all < BUBBLE_INK_THR).any(axis=0) & (sb_all < BUBBLE_INK_THR).any(axis=0) & ~border_cols
    if not both_dark.any():
        return False

    merge_gap = max(8, int(round(14 * dpi_scale)))
    min_t = max(0.015, min(0.06, 0.04 / dpi_scale))
    min_cw = max(12, int(round(24 * dpi_scale)))
    max_cw = max(180, int(0.60 * L))
    for cx0, cx1 in cluster_indices(both_dark, max_gap=merge_gap):
        cw = cx1 - cx0
        if not (min_cw <= cw <= max_cw):
            continue
        if float((in_cut_core[:, cx0:cx1] >= PAPER_WHITE_THR).mean()) < 0.96:
            continue
        if cw >= border_run and (
            has_continuous_border_in_band(edge_a_all[:, cx0:cx1], 0.50)
            or has_continuous_border_in_band(edge_b_all[:, cx0:cx1], 0.50)
        ):
            continue
        sa, sb = sa_all[:, cx0:cx1], sb_all[:, cx0:cx1]
        swa, swb = float((sa >= PAPER_WHITE_THR).mean()), float((sb >= PAPER_WHITE_THR).mean())
        sda, sdb = float((sa < BUBBLE_INK_THR).mean()), float((sb < BUBBLE_INK_THR).mean())
        if swa >= 0.35 and swb >= 0.35 and 0.04 <= sda <= 0.62 and 0.04 <= sdb <= 0.62:
            ta = float(((sa[:, 1:] < DARK_BORDER_THR) != (sa[:, :-1] < DARK_BORDER_THR)).mean())
            tb = float(((sb[:, 1:] < DARK_BORDER_THR) != (sb[:, :-1] < DARK_BORDER_THR)).mean())
            if ta >= min_t and tb >= min_t:
                return True
    return False


def _is_wide_foreground_bridge(
    patch: np.ndarray, bs: int, be: int, depth: int, x0: int, x1: int, L: int, dpi_scale: float
) -> bool:
    """Pass-3 foreground face/body bridge protection across a candidate cut."""
    if (x1 - x0) < max(28, int(0.085 * L)):
        return False
    br_d = max(4, int(round(8 * dpi_scale)))
    bridge_a = patch[max(0, bs - br_d) : max(1, bs), x0:x1]
    bridge_b = patch[min(depth - 1, be) : min(depth, be + br_d), x0:x1]
    return (
        bridge_a.size > 0
        and bridge_b.size > 0
        and float((bridge_a < 185).mean()) >= 0.35
        and float((bridge_b < 185).mean()) >= 0.35
    )


def _is_local_dust_sealed(
    patch: np.ndarray, bs: int, be: int, depth: int, x0: int, x1: int, L: int, edge_d: int, dpi_scale: float
) -> bool:
    """Return True if a gutter speck sits between sealed panel borders (single-side only for tiny <=4px specks)."""
    sx0, sx1 = max(0, x0 - 2), min(L, x1 + 2)
    ea_loc = patch[max(0, bs - edge_d) : max(1, bs), sx0:sx1] < DARK_BORDER_THR
    eb_loc = patch[min(depth - 1, be) : min(depth, be + edge_d), sx0:sx1] < DARK_BORDER_THR
    ea_max = max((float(ea_loc[r].mean()) for r in range(ea_loc.shape[0])), default=0.0)
    eb_max = max((float(eb_loc[r].mean()) for r in range(eb_loc.shape[0])), default=0.0)
    if ea_max >= 0.60 and eb_max >= 0.60:
        return True
    thin_speck = (x1 - x0) <= max(4, int(round(4 * dpi_scale)))
    return thin_speck and (ea_max >= 0.90 or eb_max >= 0.90)


def _veto_direct_or_vertical_note_crossing(
    patch: np.ndarray, tr_src: np.ndarray, side_a: np.ndarray, side_b: np.ndarray,
    bs: int, be: int, depth: int, L: int, x0: int, x1: int, lx0: int, lx1: int,
    pad_x: int, flank_d: int, mode1b_min_cw: int, mode1b_max_cw: int,
) -> bool:
    """Mode 1 (direct ink crossing inside white/light-toned bubble/title) & Mode 1b (vertical margin notes)."""
    sub_band = tr_src[:, lx0:lx1]
    if sub_band.shape[1] >= 2:
        dark_tr = ((sub_band[:, 1:] < 165) != (sub_band[:, :-1] < 165)).sum(axis=1)
        max_trans = int(dark_tr.max()) if dark_tr.size else 0
    else:
        max_trans = 0

    wa, wb = float((side_a >= PAPER_WHITE_THR).mean()), float((side_b >= PAPER_WHITE_THR).mean())
    da, db = float((side_a < BUBBLE_INK_THR).mean()), float((side_b < BUBBLE_INK_THR).mean())
    if (max_trans >= 4 and wa >= 0.42 and wb >= 0.42 and da >= 0.03 and db >= 0.03) or (
        max_trans >= 8
        and wa >= 0.30
        and wb >= 0.30
        and da >= 0.12
        and db >= 0.12
        and float((side_a >= 185).mean()) >= 0.55
        and float((side_b >= 185).mean()) >= 0.55
    ):
        return True

    cw = x1 - x0
    if not (mode1b_min_cw <= cw <= mode1b_max_cw):
        return False
    tx_pad = min(pad_x, max(4, cw // 3))
    tx0, tx1 = max(0, x0 - tx_pad), min(L, x1 + tx_pad)
    ta_patch = patch[max(0, bs - flank_d) : max(1, bs), tx0:tx1]
    tb_patch = patch[min(depth - 1, be) : min(depth, be + flank_d), tx0:tx1]
    if ta_patch.shape[0] < 2 or tb_patch.shape[0] < 2 or ta_patch.shape[1] < 2 or tb_patch.shape[1] < 2:
        return False
    twa, twb = float((ta_patch >= PAPER_WHITE_THR).mean()), float((tb_patch >= PAPER_WHITE_THR).mean())
    tda, tdb = float((ta_patch < BUBBLE_INK_THR).mean()), float((tb_patch < BUBBLE_INK_THR).mean())
    if not (twa >= 0.38 and twb >= 0.38 and 0.05 <= tda <= 0.58 and 0.05 <= tdb <= 0.58):
        return False
    ta = float(((ta_patch[:, 1:] < DARK_BORDER_THR) != (ta_patch[:, :-1] < DARK_BORDER_THR)).mean())
    tb = float(((tb_patch[:, 1:] < DARK_BORDER_THR) != (tb_patch[:, :-1] < DARK_BORDER_THR)).mean())
    va = float(((ta_patch[1:, :] < DARK_BORDER_THR) != (ta_patch[:-1, :] < DARK_BORDER_THR)).mean())
    vb = float(((tb_patch[1:, :] < DARK_BORDER_THR) != (tb_patch[:-1, :] < DARK_BORDER_THR)).mean())
    return ta >= 0.035 and tb >= 0.035 and va >= 0.005 and vb >= 0.005


def _veto_continuous_perpendicular_frame(
    patch: np.ndarray,
    bs: int,
    be: int,
    depth: int,
    L: int,
    dpi_scale: float,
) -> bool:
    """Veto cuts sawing perpendicularly straight through an unbroken panel frame wall (thick single or dual outer)."""
    frame_flank = max(10, int(round(16 * dpi_scale)))
    v0, v1 = max(0, bs - frame_flank), min(depth, be + frame_flank)
    if (v1 - v0) < (be - bs) + max(16, int(round(24 * dpi_scale))):
        return False
    edge_w = max(8, min(L // 4, int(round(0.03 * L))))
    min_wall = max(3, int(round(3 * dpi_scale)))
    if edge_w < min_wall:
        return False
    thick_ok = (be - bs) >= max(4, int(round(4 * dpi_scale)))
    in_s, in_e = bs - v0, max(bs + 1, be) - v0
    thin_sides = 0

    for side, (c0, c1) in enumerate(((0, edge_w), (L - edge_w, L))):
        sub_edge = patch[v0:v1, c0:c1] < DARK_BORDER_THR
        if thick_ok:
            wall_cols = sub_edge.all(axis=0)
            for ws, we in (cluster_indices(wall_cols, max_gap=1) if wall_cols.any() else ()):
                if (we - ws) < min_wall:
                    continue
                abs_s, abs_e = c0 + ws, c0 + we
                in_c0, in_c1 = (abs_e, min(L, abs_e + 4)) if side == 0 else (max(0, abs_s - 4), abs_s)
                if (patch[v0:bs, in_c0:in_c1] < WHITE_GUTTER_THR).any() and (patch[be:v1, in_c0:in_c1] < WHITE_GUTTER_THR).any():
                    return True
        sw = c1 - c0
        if any(
            (band := sub_edge[:, k : min(sw, k + 3)].any(axis=1))[in_s:in_e].all() and float(band.mean()) >= 0.92
            for k in range(max(1, sw - 2))
        ):
            thin_sides += 1
    return thin_sides >= 2 and (
        (patch[v0:bs, edge_w : L - edge_w] < WHITE_GUTTER_THR).any()
        or (patch[be:v1, edge_w : L - edge_w] < WHITE_GUTTER_THR).any()
    )


def _veto_white_gutter_ink_crossing(
    patch: np.ndarray, band: np.ndarray, in_cut: np.ndarray, in_cut_core: np.ndarray,
    dark_cols: np.ndarray, bs: int, be: int, depth: int, L: int,
    dpi_scale: float, flank_d: int, veto_wide_bridge: bool,
) -> bool:
    """Veto cuts crossing ink inside white bubbles (Mode 1/1b), enclosed bubbles (Mode 2), or Pass-3 bridges."""
    c_gap = max(8, int(round(18 * dpi_scale)))
    pad_x = max(6, int(round(16 * dpi_scale)))
    edge_d = max(5, int(round(5 * dpi_scale)))
    sealed_max_cw = max(8, int(round(16 * dpi_scale)))
    mode1b_min_cw, mode1b_max_cw = max(8, int(round(12 * dpi_scale))), max(64, int(round(140 * dpi_scale)))
    min_gap_m2, max_gap_m2 = max(11, int(round(22 * dpi_scale))), max(180, int(0.60 * L))
    tr_src = in_cut_core if (be - bs) >= 5 else band
    clusters = cluster_indices(dark_cols, max_gap=c_gap)

    def _has_spanning_border(eb: np.ndarray) -> bool:
        return any(
            line_is_continuous_border(eb[r], 0.50) and bool(eb[r, :4].any() and eb[r, -4:].any())
            for r in range(eb.shape[0])
        )

    def _span_is_straddling_bubble(a: int, b: int, min_white: float, boundary: bool = False) -> bool:
        gw = b - a
        if not (min_gap_m2 <= gw <= max_gap_m2 and float((in_cut[:, a:b] >= PAPER_WHITE_THR).mean()) >= min_white):
            return False
        ea_loc = patch[max(0, bs - edge_d) : max(1, bs), a:b] < DARK_BORDER_THR
        eb_loc = patch[min(depth - 1, be) : min(depth, be + edge_d), a:b] < DARK_BORDER_THR
        if _has_spanning_border(ea_loc) or _has_spanning_border(eb_loc):
            return False
        sa = patch[max(0, bs - flank_d) : max(1, bs), a:b]
        sb = patch[min(depth - 1, be) : min(depth, be + flank_d), a:b]
        if sa.size == 0 or sb.size == 0:
            return False
        swa, swb = float((sa >= PAPER_WHITE_THR).mean()), float((sb >= PAPER_WHITE_THR).mean())
        sda, sdb = float((sa < BUBBLE_INK_THR).mean()), float((sb < BUBBLE_INK_THR).mean())
        if boundary:
            return swa >= 0.65 and swb >= 0.65 and sda >= 0.035 and sdb >= 0.035
        if swa >= 0.45 and swb >= 0.45 and (
            (sda >= 0.025 and sdb >= 0.025)
            or (min(swa, swb) >= 0.80 and max(swa, swb) >= 0.85 and min(sda, sdb) >= 0.015 and max(sda, sdb) >= 0.08)
        ):
            return True
        # Connected double-bubble white neck: pure white channel between curved walls on BOTH flanks
        return swa >= 0.85 and swb >= 0.85 and max(sda, sdb) >= 0.012 and gw <= max(80, int(0.18 * L))

    for idx_c, (x0, x1) in enumerate(clusters):
        cw = x1 - x0
        lx0, lx1 = max(0, x0 - pad_x), min(L, x1 + pad_x)
        side_a = patch[max(0, bs - flank_d) : max(1, bs), lx0:lx1]
        side_b = patch[min(depth - 1, be) : min(depth, be + flank_d), lx0:lx1]
        if side_a.size == 0 or side_b.size == 0:
            continue
        if veto_wide_bridge and _is_wide_foreground_bridge(patch, bs, be, depth, x0, x1, L, dpi_scale):
            return True
        loc_sealed = cw <= sealed_max_cw and _is_local_dust_sealed(patch, bs, be, depth, x0, x1, L, edge_d, dpi_scale)
        if not loc_sealed and _veto_direct_or_vertical_note_crossing(
            patch, tr_src, side_a, side_b, bs, be, depth, L, x0, x1, lx0, lx1, pad_x, flank_d,
            mode1b_min_cw, mode1b_max_cw,
        ):
            return True
        for step in (1, 2):
            if idx_c + step >= len(clusters):
                break
            nx0, _nx1 = clusters[idx_c + step]
            if _span_is_straddling_bubble(x1, nx0, 0.90 if step == 1 else 0.78):
                return True

    if clusters:
        for cs, ce, a, b in ((clusters[0][0], clusters[0][1], 0, clusters[0][0]), (clusters[-1][0], clusters[-1][1], clusters[-1][1], L)):
            if (patch[max(0, bs - flank_d) : max(1, bs), cs:ce] < DARK_BORDER_THR).any() and (
                patch[min(depth - 1, be) : min(depth, be + flank_d), cs:ce] < DARK_BORDER_THR
            ).any() and _span_is_straddling_bubble(a, b, 0.92, boundary=True):
                return True
    return False


def cut_slices_speech_bubble(
    g: np.ndarray,
    axis: int,
    s: int,
    e: int,
    a0: int,
    a1: int,
    veto_wide_bridge: bool = False,
    *,
    veto_frame: bool = True,
) -> bool:
    """Localized sliding-window veto across a candidate cut band [s, e).

    Composes orthogonal geometric predicates:
    1) Dark-gutter white-text speech bubbles (Mode 1c) & display titles (Mode 1d)
    2) White-gutter direct ink crossings (Mode 1/1b), enclosed bubbles (Mode 2), & Pass-3 bridges
    3) Borderless inter-line floating white speech bubbles (Mode 2b), immune to flanking borders & dust
    """
    H, W = g.shape
    if (a1 - a0) < 20:
        return False

    max_dim = max(H, W)
    dpi_scale = max(0.45, max_dim / REF_PAGE_DIM)
    flank_d = max(10, int(round(20 * dpi_scale)))
    pad_d = flank_d + 2
    if axis == 0:
        r0, r1 = max(0, s - pad_d), min(H, e + pad_d)
        patch = g[r0:r1, a0:a1]
        bs, be = s - r0, e - r0
    else:
        c0, c1 = max(0, s - pad_d), min(W, e + pad_d)
        patch = g[a0:a1, c0:c1].T
        bs, be = s - c0, e - c0

    depth, L = patch.shape
    b0, b1 = max(0, bs - 1), min(depth, be + 1)
    if b1 <= b0:
        return False

    band = patch[b0:b1, :]
    in_cut = patch[max(0, bs) : min(depth, max(bs + 1, be)), :]
    if in_cut.size == 0:
        return False
    in_cut_core = patch[bs + 1 : be - 1, :] if (be - bs) >= 5 else in_cut
    if in_cut_core.size == 0:
        in_cut_core = in_cut

    if float((in_cut_core <= BLACK_GUTTER_THR).mean()) >= 0.70:
        return _veto_black_gutter_text(patch, in_cut, bs, be, depth, L, dpi_scale, flank_d)

    dark_cols = (in_cut_core < 175).any(axis=0)
    if dark_cols.any():
        if veto_frame and _veto_continuous_perpendicular_frame(patch, bs, be, depth, L, dpi_scale):
            return True
        if _veto_white_gutter_ink_crossing(
            patch, band, in_cut, in_cut_core, dark_cols, bs, be, depth, L, dpi_scale, flank_d, veto_wide_bridge
        ):
            return True

    return _veto_white_borderless_bubble(patch, in_cut_core, bs, be, depth, L, max_dim, dpi_scale, flank_d)


def maybe_absorb_gutter_footnote(
    gray_sub: np.ndarray,
    dark_strip: np.ndarray,
    row_dark_all: np.ndarray,
    s: int,
    e: int,
    length: int,
    min_piece: int,
    border_cache: dict[int, bool] | None = None,
    *,
    box_y0: int = 0,
    page_h: int = 0,
) -> tuple[int, int, int, int] | None:
    """If horizontal cut `[s, e)` landed right ABOVE a detached 1-line upper-panel footnote sitting
    inside a double-bordered horizontal gutter (with a strictly 0-ink interior gap below the footnote),
    return adjusted `(upper_end, lower_start, gap_y0, gap_y1)` keeping the footnote on the upper panel.

    All early rejections execute in O(1) on precomputed 1D `row_dark_all`, and continuous-border
    checks are memoized per row in `border_cache` for a strict O(H*W) worst-case complexity bound.
    """
    H, W = gray_sub.shape
    dpi_scale = max(0.45, max(H, W) / REF_PAGE_DIM)
    min_note_h = max(4, int(round(5 * dpi_scale)))
    max_note_h = max(14, int(round(0.022 * max(H, W))))
    top_search = max(4, int(round(6 * dpi_scale)))
    bot_start = max(5, min_note_h + 1)

    if s < 4 or e >= length - min_piece:
        return None
    min_border_px = 0.65 * W
    top_lo = max(0, s - top_search)
    if float(row_dark_all[top_lo:s].max()) < min_border_px:
        return None

    max_scan = min(length - min_piece, e + max(20, int(round(0.028 * max(H, W)))))
    if max_scan <= e + bot_start + 1:
        return None
    row_dark = row_dark_all[e:max_scan]

    # O(1) early reject: footnote rows immediately below `e` can NEVER be solid borders or dense stripes
    if float(row_dark[:min_note_h].max()) >= 0.38 * W:
        return None

    def _is_border_row(abs_r: int) -> bool:
        if border_cache is not None and abs_r in border_cache:
            return border_cache[abs_r]
        ok = line_is_continuous_border(dark_strip[abs_r] != 0, 0.65)
        if border_cache is not None:
            border_cache[abs_r] = ok
        return ok

    bot_border_rel = -1
    for r in range(bot_start, row_dark.size):
        if row_dark[r] >= min_border_px and _is_border_row(e + r):
            bot_border_rel = r
            break
    if bot_border_rel < bot_start + 1:
        return None

    edge_m = min(6, W // 20)
    int_dark = (dark_strip[e : e + bot_border_rel, edge_m : W - edge_m] != 0).sum(axis=1)
    gap_end = bot_border_rel
    if gap_end >= 2 and 0 < int_dark[gap_end - 1] < 0.25 * W and int_dark[gap_end - 2] == 0:
        gap_end -= 1
    gap_start = gap_end
    while gap_start > 0 and int_dark[gap_start - 1] == 0:
        gap_start -= 1
    gap_below = gap_end - gap_start
    if gap_below < 1 or not (min_note_h <= gap_start <= max_note_h):
        return None
    if float(row_dark[:gap_start].max()) >= 0.38 * W:
        return None

    gap_above = e - s
    if gap_above >= 2 * gap_below + max(3, int(round(4 * dpi_scale))):
        return None

    if not any(row_dark_all[abs_r] >= min_border_px and _is_border_row(abs_r) for abs_r in range(top_lo, s)):
        return None

    sub_g = gray_sub[e : e + gap_start, :]
    if float((sub_g >= 225).mean()) < 0.62:
        return None
    min_fn_ink = max(10, int(round(16 * dpi_scale * dpi_scale)))
    fn_ink_mask = sub_g < WHITE_GUTTER_THR
    if int(fn_ink_mask.sum()) < min_fn_ink:
        return None

    # If the footnote is vertically equidistant between upper & lower borders AND the lower panel
    # directly beneath the footnote's horizontal span bleeds straight to the page bottom with NO lower
    # gutter (so the lower panel has no bottom margin for footnotes!), split ABOVE the footnote so the
    # lower panel keeps it (never return None and drop the cut!).
    if page_h > 0 and abs(gap_above - gap_below) <= max(1, int(round(1.5 * dpi_scale))):
        bleed_eps = max(4, int(round(0.005 * page_h)))
        if (box_y0 + length) >= page_h - bleed_eps and (box_y0 + s) > bleed_eps:
            fn_xs = np.flatnonzero(fn_ink_mask.any(axis=0))
            if fn_xs.size > 0:
                fx0, fx1 = int(fn_xs[0]), int(fn_xs[-1]) + 1
                below_sub = gray_sub[e + bot_border_rel + min_piece : length, fx0:fx1]
                bot_edge_ink = float((gray_sub[max(0, length - 4) : length, fx0:fx1] < WHITE_GUTTER_THR).mean())
                if below_sub.shape[0] > 0 and bot_edge_ink >= 0.05:
                    has_lower_gutter = bool(((below_sub < WHITE_GUTTER_THR).mean(axis=1) <= 0.015).any())
                    if not has_lower_gutter:
                        return s, e, s, e

    cut_upper = e + min(bot_border_rel, gap_start + min(2, max(1, (gap_below + 1) // 2)))
    cut_lower = e + bot_border_rel
    if cut_lower > length - min_piece:
        return None
    return cut_upper, cut_lower, e + gap_start, e + gap_end


def choose_noisy_gutter_seam(
    dark_strip: np.ndarray | None,
    ink_profile: np.ndarray,
    s: int,
    e: int,
    length: int,
    axis: int,
) -> int:
    """Choose a bubble-safe split coordinate inside a noisy gutter `[s, e)`.

    When a speech bubble overhangs from one open-framed panel into `[s, e)` behind a solid
    opposite frame wall — and NO other cluster overhangs from the opposite panel — snaps the
    cut flush against the solid wall rather than slicing mid-bubble.
    """
    if dark_strip is not None and e > s + 2 and dark_strip.shape[0] == length:
        other_len = dark_strip.shape[1]
        in_band = dark_strip[s:e, :] != 0
        col_sums = in_band.sum(axis=0)
        clusters = cluster_indices(col_sums > 0, max_gap=max(6, int(round(0.015 * other_len))))
        min_span = max(8, int(round(0.012 * other_len)))
        sig_clusters = [c for c in clusters if min_span <= (c[1] - c[0]) <= int(0.65 * other_len)]
        if sig_clusters:
            wall_d = max(3, int(round(0.005 * length)))
            def _flank_walls(c0: int, c1: int) -> tuple[float, float]:
                sb = dark_strip[max(0, s - wall_d) : s, c0:c1] != 0
                eb = dark_strip[e : min(length, e + wall_d), c0:c1] != 0
                return (
                    float(sb.mean(axis=1).max()) if sb.shape[0] > 0 else 0.0,
                    float(eb.mean(axis=1).max()) if eb.shape[0] > 0 else 0.0,
                )
            p0, p1 = max(sig_clusters, key=lambda c: int(col_sums[c[0] : c[1]].sum()))
            ws, we = _flank_walls(p0, p1)
            # Only snap to `e` (or `s`) if NO other overhanging cluster is open on that opposite flank!
            if we >= 0.50 and ws <= 0.32:
                if not any(
                    in_band[-1, c0:c1].any() and _flank_walls(c0, c1)[1] <= 0.32
                    for c0, c1 in sig_clusters if (c0, c1) != (p0, p1)
                ):
                    return e
            if ws >= 0.50 and we <= 0.32:
                if not any(
                    in_band[0, c0:c1].any() and _flank_walls(c0, c1)[0] <= 0.32
                    for c0, c1 in sig_clusters if (c0, c1) != (p0, p1)
                ):
                    return s

    seg = ink_profile[s:e]
    min_val = int(seg.min())
    min_runs = find_runs(seg == min_val, 1)
    rs_m, re_m = (
        min_runs[-1]
        if (axis == 0 and min_val == 0 and len(min_runs) >= 2)
        else max(min_runs, key=lambda r: r[1] - r[0])
    )
    return s + (rs_m + re_m) // 2


def trim_box_detached_edge_slivers(
    g: np.ndarray,
    content_u8: np.ndarray,
    box: list[int],
) -> list[int]:
    """Strip thin outer page-boundary scanner slivers separated from a panel box by a wide empty moat."""
    H, W = g.shape
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    min_box = max(32, int(round(0.04 * min(H, W))))
    if bw < min_box or bh < min_box:
        return box
    sub = content_u8[y0:y1, x0:x1] != 0
    tot_ink = int(sub.sum())
    if tot_ink < max(64, int(round(0.0001 * H * W))):
        return box
    # Bound effective aspect dimension so ultra-tall webtoons never blow up sliver width
    eff_dim = min(max(H, W), int(2.5 * min(H, W)))
    dpi_scale = max(0.45, eff_dim / REF_PAGE_DIM)
    slv = max(3, int(round(3.5 * dpi_scale)))
    moat_x, moat_y = max(12, int(round(0.035 * bw))), max(12, int(round(0.035 * bh)))
    max_drop = max(200, int(0.02 * tot_ink))

    def _edge_shift(slv_m: np.ndarray, slv_g: np.ndarray, moat_m: np.ndarray, rest_fg: np.ndarray, moat: int) -> int:
        if slv_m.size == 0 or moat_m.size == 0 or not slv_m.any() or float(moat_m.mean()) >= 0.002 or int(slv_m.sum()) > max_drop:
            return 0
        # Never strip a crisp continuous black panel frame (e.g. an open-top panel's top border)
        if any(line_is_continuous_border(slv_g[r] < 90, 0.50) for r in range(slv_g.shape[0])):
            return 0
        after = np.flatnonzero(rest_fg >= 0.005)
        return (slv + int(after[0])) if (after.size > 0 and int(after[0]) >= moat) else 0

    g_sub = g[y0:y1, x0:x1]
    if bw > slv + 2 * moat_x:
        if x0 == 0:
            x0 += _edge_shift(sub[:, :slv], g_sub[:, :slv].T, sub[:, slv : slv + moat_x], sub[:, slv:].mean(axis=0), moat_x)
        if x1 == W:
            x1 -= _edge_shift(sub[:, -slv:], g_sub[:, -slv:].T, sub[:, -(slv + moat_x) : -slv], sub[:, :-slv].mean(axis=0)[::-1], moat_x)
    if bh > slv + 2 * moat_y:
        if y0 == 0:
            y0 += _edge_shift(sub[:slv, :], g_sub[:slv, :], sub[slv : slv + moat_y, :], sub[slv:, :].mean(axis=1), moat_y)
        if y1 == H:
            y1 -= _edge_shift(sub[-slv:, :], g_sub[-slv:, :], sub[-(slv + moat_y) : -slv, :], sub[:-slv, :].mean(axis=1)[::-1], moat_y)
    return [x0, y0, x1, y1] if (x1 - x0 >= 32 and y1 - y0 >= 32) else box
