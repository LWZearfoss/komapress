"""Exact 2D region ownership masking (Jordan-curve CC exclusion) and panel-scoped gutter footnotes."""

from __future__ import annotations

import numpy as np

from komapress._geom import (
    BLACK_GUTTER_THR,
    DARK_BORDER_THR,
    REF_PAGE_DIM,
    WHITE_GUTTER_THR,
    PanelRegion,
    dilate_u8,
    line_is_continuous_border,
)
from komapress._native import cc_label_u8, flood_fill_exterior_u8
from komapress.config import WEBTOON_ASPECT_RATIO


def _combine_mask(existing: np.ndarray | None, keep_u8: np.ndarray) -> np.ndarray:
    """Intersect an optional existing 0/255 mask with a new 0/255 keep mask of matching shape."""
    if existing is None:
        return keep_u8
    return np.minimum(existing, keep_u8)


def _find_overlap_clusters(regions: list[PanelRegion]) -> list[list[int]]:
    """Group non-polygon panel regions whose bounding boxes overlap into connected clusters."""
    n = len(regions)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        if regions[i].polygon is not None:
            continue
        ai = regions[i].box
        for j in range(i + 1, n):
            if regions[j].polygon is not None:
                continue
            bj = regions[j].box
            if min(ai[2], bj[2]) > max(ai[0], bj[0]) and min(ai[3], bj[3]) > max(ai[1], bj[1]):
                adj[i].append(j)
                adj[j].append(i)

    seen = [False] * n
    clusters: list[list[int]] = []
    for i in range(n):
        if seen[i] or not adj[i]:
            continue
        stack = [i]
        seen[i] = True
        comp: list[int] = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        clusters.append(sorted(comp))
    return clusters


def apply_overlap_exclusion_masks(
    g: np.ndarray,
    regions: list[PanelRegion],
    bg_val: int,
) -> list[PanelRegion]:
    """Attach exact 2D connected-component exclusion masks to overlapping non-rectangular panels.

    When stepped, L-shaped, slanted, or protruding-bubble panels have overlapping bounding boxes
    (e.g. from 8-CC splitting), every ink component uniquely contained within neighbor panel `j`
    (plus its Jordan-curve interior & enclosed speech bubbles via `flood_fill_exterior_u8`) is
    cleanly masked out of panel `i` — guaranteeing zero cross-panel bleed and zero ink loss.
    """
    H, W = g.shape
    if len(regions) < 2 or H > W * WEBTOON_ASPECT_RATIO:
        return regions

    clusters = _find_overlap_clusters(regions)
    if not clusters:
        return regions

    dpi_scale = max(0.45, max(H, W) / REF_PAGE_DIM)
    tol_px = max(2, int(round(3.0 * dpi_scale)))
    dil_r = max(1, int(round(2.0 * dpi_scale)))
    out = list(regions)

    for cluster in clusters:
        ux0 = min(out[k].box[0] for k in cluster)
        uy0 = min(out[k].box[1] for k in cluster)
        ux1 = max(out[k].box[2] for k in cluster)
        uy1 = max(out[k].box[3] for k in cluster)
        uw, uh = ux1 - ux0, uy1 - uy0
        if uw < 8 or uh < 8:
            continue

        sub = g[uy0:uy1, ux0:ux1]
        ink_u8 = np.ascontiguousarray(sub < WHITE_GUTTER_THR if bg_val == 255 else sub > BLACK_GUTTER_THR, dtype=np.uint8)
        labels, bboxes, total_cc = cc_label_u8(ink_u8, max_bboxes=65536)
        if total_cc <= 1 or bboxes.shape[0] == 0:
            continue

        n_stored = bboxes.shape[0]
        m = len(cluster)
        # Local half-open box coordinates inside union subbox U
        lboxes = [
            (out[k].box[0] - ux0, out[k].box[1] - uy0, out[k].box[2] - ux0, out[k].box[3] - uy0)
            for k in cluster
        ]

        # Vectorized unique ownership: component `c` belongs uniquely to panel `idx` iff
        # bbox(c) fits inside lboxes[idx] (within tol_px) and NOT inside any other lboxes[other].
        cx0 = bboxes[:, 0]
        cy0 = bboxes[:, 1]
        cx1 = bboxes[:, 2]
        cy1 = bboxes[:, 3]
        fits = np.zeros((m, n_stored), dtype=np.bool_)
        for idx, (lx0, ly0, lx1, ly1) in enumerate(lboxes):
            fits[idx] = (
                (cx0 >= lx0 - tol_px)
                & (cy0 >= ly0 - tol_px)
                & (cx1 <= lx1 + tol_px)
                & (cy1 <= ly1 + tol_px)
            )
        fit_counts = fits.sum(axis=0)
        # Label-ID lookup table: 0 = unowned/shared, 1..m = uniquely owned by panel (val - 1)
        owner_lut = np.zeros(total_cc + 1, dtype=np.int16)
        for idx in range(m):
            uniq_ids = np.flatnonzero(fits[idx] & (fit_counts == 1))
            if uniq_ids.size > 0:
                owner_lut[uniq_ids + 1] = idx + 1

        owner_map = owner_lut[labels]
        own_masks: list[np.ndarray] = [
            np.ascontiguousarray(owner_map == (idx + 1), dtype=np.uint8) for idx in range(m)
        ]
        # Skip panels with no uniquely owned ink (cannot safely distinguish interior from neighbor)
        valid_own = [bool(om.any()) for om in own_masks]
        if sum(valid_own) < 2:
            continue

        # Discrete Jordan-curve fill per panel: seed exterior flood from all OTHER panels' ink +
        # exterior U-border pixels strictly outside box_k (preserves full-bleed outer edges AND
        # fills closed protruding speech bubbles!).
        filled_masks: list[np.ndarray] = []
        for idx in range(m):
            if not valid_own[idx]:
                filled_masks.append(np.zeros((uh, uw), dtype=np.uint8))
                continue
            own_k = own_masks[idx]
            other_ink = np.ascontiguousarray((owner_map > 0) & (owner_map != (idx + 1)), dtype=np.uint8)
            # Seal 1px scan/JPEG pinholes in panel k's outline without ever touching another panel's ink
            bar_k = np.ascontiguousarray((dilate_u8(own_k, 1) != 0) & (other_ink == 0), dtype=np.uint8)
            seeds = other_ink.copy()
            lx0, ly0, lx1, ly1 = lboxes[idx]
            # Seed exterior strictly outside box_k (safe margin `dil_r` outside box_k) so flood always
            # enters the white gutter around panel k without ever entering k's full-bleed outer edges!
            if lx0 > 0:
                seeds[:, : max(1, lx0 - dil_r)] = 1
            if lx1 < uw:
                seeds[:, min(uw - 1, lx1 + dil_r) :] = 1
            if ly0 > 0:
                seeds[: max(1, ly0 - dil_r), :] = 1
            if ly1 < uh:
                seeds[min(uh - 1, ly1 + dil_r) :, :] = 1
            if not seeds.any():
                filled_masks.append(own_k)
            else:
                filled_k = flood_fill_exterior_u8(bar_k, seeds)
                filled_masks.append(np.ascontiguousarray((filled_k != 0) | (own_k != 0), dtype=np.uint8))

        for idx, reg_idx in enumerate(cluster):
            if not valid_own[idx]:
                continue
            lx0, ly0, lx1, ly1 = lboxes[idx]
            excl_u = np.zeros((uh, uw), dtype=np.uint8)
            for jdx in range(m):
                if jdx == idx or not valid_own[jdx]:
                    continue
                bx0, by0, bx1, by1 = lboxes[jdx]
                if min(lx1, bx1) > max(lx0, bx0) and min(ly1, by1) > max(ly0, by0):
                    excl_u |= filled_masks[jdx]
            if not excl_u.any():
                continue
            # Dilate excluded neighbor region by `dil_r` to sweep AA fringes, strictly respecting own `filled`!
            excl_dil = (dilate_u8(excl_u, dil_r) != 0) & (filled_masks[idx] == 0)
            excl_local = excl_dil[ly0:ly1, lx0:lx1]
            if not excl_local.any():
                continue

            ink_local = ink_u8[ly0:ly1, lx0:lx1] != 0
            ink_tot = int(ink_local.sum())
            ink_removed = int((ink_local & excl_local).sum())
            # Only attach mask if it actually removes cross-panel ink and passes safety guard (<= 35% of panel ink)
            if ink_removed == 0 or (ink_tot > 0 and ink_removed / float(ink_tot) > 0.35):
                continue

            keep_u8 = np.where(excl_local, np.uint8(0), np.uint8(255))
            prev = out[reg_idx]
            out[reg_idx] = PanelRegion(
                box=prev.box,
                polygon=prev.polygon,
                mask=_combine_mask(prev.mask, keep_u8),
            )

    return out


def _find_pair_footnote_boxes(
    g: np.ndarray,
    u_box: tuple[int, int, int, int],
    l_box: tuple[int, int, int, int],
    *,
    dpi_scale: float,
    min_note_h: int,
    max_note_h: int,
    max_scan: int,
    top_search: int,
    min_fn_ink: int,
    bleed_eps: int,
    u_mask: np.ndarray | None = None,
) -> tuple[int, list[tuple[int, int, int, int]]] | None:
    """Locate detached single-line upper-panel footnotes floating inside the shared gutter above `l_box`.

    Returns `(y_bot, footnote_boxes)` in page coordinates, or `None` if no valid footnote transfers to `u_box`.
    """
    H = g.shape[0]
    ux0, uy0, ux1, uy1 = u_box
    lx0, ly0, lx1, ly1 = l_box
    ox0, ox1 = max(ux0, lx0), min(ux1, lx1)
    ow = ox1 - ox0

    # 1) Verify `U` has a continuous bottom horizontal border near `min(uy1, ly0)` (also handles
    # stepped overlaps where `U` already absorbed the footnote down to `uy1 > ly0`, while ignoring
    # borders excluded from `U.mask` so `L`'s own top border is never mistaken for `U`'s bottom border)
    if ly0 < uy1:
        u_top_lo = max(uy0, ly0 - top_search)
        u_top_hi = min(uy1, ly0)
    else:
        u_top_lo = max(uy0, uy1 - top_search)
        u_top_hi = uy1
    if u_top_hi <= u_top_lo:
        return None
    u_band = g[u_top_lo:u_top_hi, ox0:ox1] < DARK_BORDER_THR
    if u_mask is not None:
        u_band = u_band & (u_mask[u_top_lo - uy0 : u_top_hi - uy0, ox0 - ux0 : ox1 - ux0] != 0)
    u_border_rows = [
        u_top_lo + r for r in range(u_band.shape[0]) if line_is_continuous_border(u_band[r], 0.55)
    ]
    if not u_border_rows:
        return None
    y_top = u_border_rows[-1]
    if ly0 < uy1 and y_top == u_top_hi - 1:
        # If `ly0` clipped mid-stroke inside `U`'s multi-pixel bottom border, finish U's contiguous border rows
        cont_hi = min(uy1, y_top + 1 + max(3, int(round(4 * dpi_scale))))
        for r_y in range(y_top + 1, cont_hi):
            row_b = g[r_y, ox0:ox1] < DARK_BORDER_THR
            if u_mask is not None:
                row_b = row_b & (u_mask[r_y - uy0, ox0 - ux0 : ox1 - ux0] != 0)
            if line_is_continuous_border(row_b, 0.55):
                y_top = r_y
            else:
                break

    # 2) Verify `L` has a continuous top horizontal border `y_bot` sitting BELOW the footnote band
    # Scan from r=0 so `L`'s real top border is never skipped into an interior narration/caption divider!
    min_bot_margin = max(6, int(round(10 * dpi_scale)))
    scan_lo = max(ly0, y_top + 1)
    scan_hi = min(ly1 - min_bot_margin, scan_lo + max_scan)
    if scan_hi <= scan_lo + min_note_h + 1:
        return None
    l_band = g[scan_lo:scan_hi, ox0:ox1] < DARK_BORDER_THR
    y_bot = -1
    for r in range(l_band.shape[0]):
        if line_is_continuous_border(l_band[r], 0.55):
            y_bot = scan_lo + r
            break
    if y_bot < 0 or (y_bot - y_top - 1) < min_note_h + 2:
        return None

    # 3) Partition 8-CCs in `(y_top + 1 .. y_bot)` into lower-panel bleeds vs. strictly floating glyphs
    gy0, gy1 = y_top + 1, y_bot
    gh = gy1 - gy0
    strip_ink = np.ascontiguousarray(g[gy0:gy1, ox0:ox1] < WHITE_GUTTER_THR, dtype=np.uint8)
    _labels, bboxes, total_cc = cc_label_u8(strip_ink, max_bboxes=4096)
    if total_cc == 0 or bboxes.shape[0] == 0:
        return None

    min_aa_h = max(3, int(round(3 * dpi_scale)))
    min_comp_area = max(2, int(round(2 * dpi_scale * dpi_scale)))
    floating: list[tuple[int, int, int, int, int]] = []
    l_attached_cols = np.zeros(ow, dtype=np.bool_)
    for k_cc in range(bboxes.shape[0]):
        cx0, cy0, cx1, cy1, area = (int(bboxes[k_cc, c]) for c in range(5))
        if cy1 >= gh - 1:
            # Require genuine vertical protrusion >= min_aa_h (ignore 1..2px wide AA fringes hugging y_bot)
            if (cy1 - cy0) >= min_aa_h:
                l_attached_cols[cx0:cx1] = True
        elif cy0 > 0 and (cy1 - cy0) <= max_note_h and area >= min_comp_area:
            floating.append((cx0, cy0, cx1, cy1, area))
    if not floating:
        return None

    # 4) Merge horizontally adjacent floating glyphs into single-line text spans
    floating.sort(key=lambda t: t[0])
    min_kern = max(6, int(round(10 * dpi_scale)))
    groups: list[list[tuple[int, int, int, int, int]]] = [[floating[0]]]
    for comp in floating[1:]:
        g_cur = groups[-1]
        gx1 = max(c[2] for c in g_cur)
        gh_cur = max(c[3] for c in g_cur) - min(c[1] for c in g_cur)
        kern = max(min_kern, int(round(1.1 * max(gh_cur, comp[3] - comp[1]))))
        if comp[0] - gx1 <= kern:
            g_cur.append(comp)
        else:
            groups.append([comp])

    # 5) Validate typography, horizontal clearance from lower-panel bleeds, and ownership
    h_sep = max(6, int(round(6 * dpi_scale)))
    min_fn_w = max(10, int(round(16 * dpi_scale)))
    own_delta = max(2, int(round(2 * dpi_scale)))
    eq_tol = max(1, int(round(1.5 * dpi_scale)))
    l_bleeds_bottom = (ly1 >= H - bleed_eps) and (uy0 > bleed_eps)
    boxes_out: list[tuple[int, int, int, int]] = []
    for grp in groups:
        fx0, fy0 = min(c[0] for c in grp), min(c[1] for c in grp)
        fx1, fy1 = max(c[2] for c in grp), max(c[3] for c in grp)
        fw, fh = fx1 - fx0, fy1 - fy0
        tot_ink = sum(c[4] for c in grp)
        if not (min_note_h <= fh <= max_note_h) or fw < max(min_fn_w, int(round(1.8 * fh))) or tot_ink < min_fn_ink:
            continue
        if l_attached_cols[max(0, fx0 - h_sep) : min(ow, fx1 + h_sep)].any():
            continue
        # A genuine upper-panel footnote sits above L's intact top border; if L's top border is
        # broken open beneath [fx0..fx1] (e.g. a speech bubble protruding up from L, even if a
        # second line of bubble lettering sits near y_bot), reject — never steal L's bubble text!
        b_pad = max(1, int(round(dpi_scale)))
        under_b = g[max(0, y_bot - b_pad) : min(H, y_bot + b_pad + 1), ox0 + fx0 : ox0 + fx1] < DARK_BORDER_THR
        if under_b.size == 0 or not any(line_is_continuous_border(under_b[r], 0.75) for r in range(under_b.shape[0])):
            continue
        gap_above, gap_below = fy0, gh - fy1
        if gap_above < 1 or gap_below < 1:
            continue
        sub_fn = g[gy0 + fy0 : gy0 + fy1, ox0 + fx0 : ox0 + fx1]
        if sub_fn.shape[1] < 4 or float((sub_fn >= 225).mean()) < 0.28:
            continue
        trans = float(((sub_fn[:, 1:] < DARK_BORDER_THR) != (sub_fn[:, :-1] < DARK_BORDER_THR)).mean())
        if trans < 0.04:
            continue
        if gap_below < gap_above - own_delta:
            continue
        if abs(gap_above - gap_below) <= eq_tol and l_bleeds_bottom:
            continue
        boxes_out.append((ox0 + fx0, gy0 + fy0, ox0 + fx1, gy0 + fy1))

    return (y_bot, boxes_out) if boxes_out else None


def _apply_pair_footnote_transfer(
    g: np.ndarray,
    u_reg: PanelRegion,
    l_reg: PanelRegion,
    y_bot: int,
    fn_boxes: list[tuple[int, int, int, int]],
    *,
    pad: int,
    dpi_scale: float,
) -> tuple[PanelRegion, PanelRegion]:
    """Transfer `fn_boxes` cleanly from `l_reg` onto `u_reg` via exact pixel masks (zero artwork bleed)."""
    ux0, uy0, ux1, uy1 = u_reg.box
    lx0, ly0, lx1, ly1 = l_reg.box

    # 1) Extend U's bottom to cover the footnote(s), masking out everything in the extension EXCEPT footnotes
    new_uy1 = max(uy1, min(y_bot, max(b[3] for b in fn_boxes) + pad))
    if new_uy1 == uy1 and u_reg.mask is None:
        new_u = u_reg
    else:
        u_bh, u_bw = new_uy1 - uy0, ux1 - ux0
        u_keep = np.full((u_bh, u_bw), 255, dtype=np.uint8)
        if u_reg.mask is not None:
            u_keep[: uy1 - uy0, :] = u_reg.mask
        if new_uy1 > uy1:
            u_keep[uy1 - uy0 :, :] = 0
        for fx0, fy0, fx1, fy1 in fn_boxes:
            u_keep[
                max(0, fy0 - pad - uy0) : min(u_bh, max(0, y_bot - uy0), fy1 + pad - uy0),
                max(0, fx0 - pad - ux0) : min(u_bw, fx1 + pad - ux0),
            ] = 255
        new_u = PanelRegion(box=(ux0, uy0, ux1, new_uy1), polygon=u_reg.polygon, mask=u_keep)

    # 2) Mask out transferred footnote boxes cleanly from L (keeping any lower-panel artwork bleeds intact!)
    l_bh, l_bw = ly1 - ly0, lx1 - lx0
    l_keep = l_reg.mask.copy() if l_reg.mask is not None else np.full((l_bh, l_bw), 255, dtype=np.uint8)
    for fx0, fy0, fx1, fy1 in fn_boxes:
        l_keep[
            max(0, fy0 - pad - ly0) : min(l_bh, max(0, y_bot - ly0), fy1 + pad - ly0),
            max(0, fx0 - pad - lx0) : min(l_bw, fx1 + pad - lx0),
        ] = 0

    min_bot_margin = max(6, int(round(10 * dpi_scale)))
    rem_above = (g[ly0:y_bot, lx0:lx1] < WHITE_GUTTER_THR) & (l_keep[: y_bot - ly0, :] != 0)
    if not rem_above.any() and y_bot < ly1 - min_bot_margin:
        trimmed_mask = l_keep[y_bot - ly0 :, :]
        new_l = PanelRegion(
            box=(lx0, y_bot, lx1, ly1),
            polygon=l_reg.polygon,
            mask=(trimmed_mask if bool((trimmed_mask == 0).any()) else None),
        )
    else:
        new_l = PanelRegion(box=(lx0, ly0, lx1, ly1), polygon=l_reg.polygon, mask=l_keep)
    return new_u, new_l


def reattribute_gutter_footnotes(
    g: np.ndarray,
    regions: list[PanelRegion],
    bg_val: int,
) -> list[PanelRegion]:
    """Post-split panel-pair attribution for detached single-line footnotes sitting in a shared gutter.

    Handles cases where artwork from a lower panel pokes up into the SAME horizontal gutter beside a
    detached upper-panel footnote (e.g. hair poking up on the left while `*P.A. ROOM` floats freely on
    the right). Transfers the footnote cleanly to its true owner panel using exact pixel masks so
    neither the footnote nor the adjacent artwork is ever clipped or duplicated.
    """
    H, W = g.shape
    if bg_val != 255 or len(regions) < 2 or H > W * WEBTOON_ASPECT_RATIO:
        return regions

    dpi_scale = max(0.45, max(H, W) / REF_PAGE_DIM)
    max_gutter_gap = max(8, int(round(12 * dpi_scale)))
    min_panel_w = max(20, int(round(40 * dpi_scale)))
    min_note_h = max(4, int(round(5 * dpi_scale)))
    max_note_h = max(14, int(round(0.022 * max(H, W))))
    max_scan = max(20, int(round(0.032 * max(H, W))))
    top_search = max(4, int(round(8 * dpi_scale)))
    min_fn_ink = max(10, int(round(16 * dpi_scale * dpi_scale)))
    bleed_eps = max(4, int(round(0.005 * H)))
    pad = max(2, int(round(2 * dpi_scale)))

    out = list(regions)
    n = len(out)
    for i in range(n):
        if out[i].polygon is not None or (out[i].box[2] - out[i].box[0]) < min_panel_w:
            continue
        for j in range(n):
            if i == j or out[j].polygon is not None:
                continue
            ux0, uy0, ux1, uy1 = out[i].box
            lx0, ly0, lx1, ly1 = out[j].box
            uw, lw = ux1 - ux0, lx1 - lx0
            if lw < min_panel_w or not (-max_scan <= ly0 - uy1 <= max_gutter_gap):
                continue
            ow = min(ux1, lx1) - max(ux0, lx0)
            if ow < max(min_panel_w, int(round(0.35 * min(uw, lw)))):
                continue
            found = _find_pair_footnote_boxes(
                g, out[i].box, out[j].box,
                dpi_scale=dpi_scale, min_note_h=min_note_h, max_note_h=max_note_h,
                max_scan=max_scan, top_search=top_search, min_fn_ink=min_fn_ink, bleed_eps=bleed_eps,
                u_mask=out[i].mask,
            )
            if found is not None:
                y_bot, fn_boxes = found
                out[i], out[j] = _apply_pair_footnote_transfer(
                    g, out[i], out[j], y_bot, fn_boxes, pad=pad, dpi_scale=dpi_scale
                )

    return out


__all__ = ["apply_overlap_exclusion_masks", "reattribute_gutter_footnotes"]
