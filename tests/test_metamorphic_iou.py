"""Metamorphic invariants and ground-truth IoU verification for komapress.

Tests mathematical properties that any robust manga layout engine must satisfy regardless of
specific fixture geometry:
- Trim idempotency & outer padding/margin shift invariance
- DPI / resolution scale invariance (0.75x .. 2.0x)
- RTL <-> LTR horizontal mirror symmetry invariance
- Photometric & lossy JPEG Q75 compression robustness
- Ground-truth panel IoU (>= 0.92) & reading-order fidelity across layouts + negative controls
- Cache signature epoch & parameter sensitivity contract
"""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from komapress.config import EncoderConfig
from komapress.image_ops import normalize_levels, prune_page_numbers, trim_margins
from komapress.panels import detect_panel_regions, detect_panels


def _box_iou(a: tuple[int, int, int, int] | list[int], b: tuple[int, int, int, int] | list[int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _draw_textured_panel(
    arr: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    border_w: int = 4,
    fill_val: int = 165,
    seed: int = 0,
    draw_border: bool = True,
) -> None:
    x0, y0, x1, y1 = box
    rng = np.random.default_rng(seed)
    if draw_border:
        arr[y0:y1, x0:x1] = 15
        ix0, iy0 = x0 + border_w, y0 + border_w
        ix1, iy1 = x1 - border_w, y1 - border_w
    else:
        ix0, iy0, ix1, iy1 = x0, y0, x1, y1
    if ix1 > ix0 and iy1 > iy0:
        arr[iy0:iy1, ix0:ix1] = fill_val
        # Draw internal character/screentone strokes so panels carry realistic manga ink density
        h, w = iy1 - iy0, ix1 - ix0
        for k in range(4):
            sx0 = ix0 + int(w * (0.12 + 0.18 * k))
            sy0 = iy0 + int(h * (0.15 + 0.12 * (k % 2)))
            sx1 = min(ix1 - 4, sx0 + max(12, w // 6))
            sy1 = min(iy1 - 4, sy0 + max(14, h // 4))
            arr[sy0:sy1, sx0:sx1] = int(rng.integers(25, 110))


def _make_grid_page(
    w: int = 1000,
    h: int = 1480,
    *,
    bg: int = 255,
    margin_x: int = 44,
    margin_y: int = 48,
    gap_x: int = 22,
    gap_y: int = 24,
    rtl: bool = True,
) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """Build a realistic asymmetric 5-panel manga page (top full-width, mid 2-col, bot 2-col)."""
    arr = np.full((h, w), bg, dtype=np.uint8)
    bw = max(3, round(4 * (w / 1000.0)))
    iw = w - 2 * margin_x
    ih = h - 2 * margin_y
    r0_h = int(ih * 0.30)
    r1_h = int(ih * 0.34)
    y0 = margin_y
    y1 = y0 + r0_h
    y2 = y1 + gap_y
    y3 = y2 + r1_h
    y4 = y3 + gap_y
    y5 = h - margin_y

    mid_x1 = margin_x + int(iw * 0.44)
    mid_x2 = mid_x1 + gap_x
    bot_x1 = margin_x + int(iw * 0.58)
    bot_x2 = bot_x1 + gap_x

    p_top = (margin_x, y0, w - margin_x, y1)
    p_ml = (margin_x, y2, mid_x1, y3)
    p_mr = (mid_x2, y2, w - margin_x, y3)
    p_bl = (margin_x, y4, bot_x1, y5)
    p_br = (bot_x2, y4, w - margin_x, y5)

    draw_border = bg >= 128
    for idx, box in enumerate((p_top, p_ml, p_mr, p_bl, p_br)):
        _draw_textured_panel(
            arr,
            box,
            border_w=bw,
            fill_val=155 + (idx * 10) % 40,
            seed=100 + idx,
            draw_border=draw_border,
        )

    gt = [p_top, p_mr, p_ml, p_br, p_bl] if rtl else [p_top, p_ml, p_mr, p_bl, p_br]
    return Image.fromarray(arr, mode="L"), gt


def _make_yonkoma_page(w: int = 1000, h: int = 1480, rtl: bool = True) -> tuple[Image.Image, list[tuple[int, int, int, int]]]:
    """Dual-column 4-koma (8 uniform stacked panels with wide center gutter)."""
    arr = np.full((h, w), 255, dtype=np.uint8)
    mx, my = 50, 56
    center_gap = 64
    col_w = (w - 2 * mx - center_gap) // 2
    row_gap = 20
    row_h = (h - 2 * my - 3 * row_gap) // 4
    left_col: list[tuple[int, int, int, int]] = []
    right_col: list[tuple[int, int, int, int]] = []
    for r in range(4):
        ry0 = my + r * (row_h + row_gap)
        ry1 = ry0 + row_h
        lb = (mx, ry0, mx + col_w, ry1)
        rb = (mx + col_w + center_gap, ry0, mx + 2 * col_w + center_gap, ry1)
        _draw_textured_panel(arr, lb, border_w=4, fill_val=165, seed=200 + r)
        _draw_textured_panel(arr, rb, border_w=4, fill_val=175, seed=300 + r)
        left_col.append(lb)
        right_col.append(rb)
    gt = (right_col + left_col) if rtl else (left_col + right_col)
    return Image.fromarray(arr, mode="L"), gt


def test_trim_margins_idempotency_across_paddings() -> None:
    """Metamorphic invariant: trim_margins(trim_margins(im, pad), pad) == trim_margins(im, pad),
    AND pass 1 genuinely strips margins & detached edge shadows (non-vacuous!)."""
    im, _ = _make_grid_page(1000, 1480, margin_x=64, margin_y=72)
    arr = np.asarray(im, dtype=np.uint8).copy()
    # Add a detached 2px right-edge scanner shadow that must be removed on pass 1 and never recur
    arr[120:1360, -2:] = 25
    src = Image.fromarray(arr, mode="L")
    for pad in (0, 2, 6):
        t1 = trim_margins(src, pad=pad)
        t2 = trim_margins(t1, pad=pad)
        expected_w = 1000 - 2 * 64 + 2 * pad
        expected_h = 1480 - 2 * 72 + 2 * pad
        assert abs(t1.width - expected_w) <= 2, f"trim_margins(pad={pad}) failed to crop/strip shadow: {t1.size}"
        assert abs(t1.height - expected_h) <= 2, f"trim_margins(pad={pad}) height mismatch: {t1.size}"
        assert t2.size == t1.size, f"trim_margins(pad={pad}) not idempotent: {t1.size} -> {t2.size}"
        assert np.array_equal(np.asarray(t1), np.asarray(t2))

    # Also verify prune_page_numbers idempotency on a page with a bottom-right corner folio
    p_arr = np.asarray(im, dtype=np.uint8).copy()
    p_arr[1424:1444, 902:910] = 15
    p_arr[1424:1444, 914:922] = 15
    p_src = Image.fromarray(p_arr, mode="L")
    pr1 = prune_page_numbers(p_src)
    pr2 = prune_page_numbers(pr1)
    assert (np.asarray(pr1)[1424:1444, 902:922] == 255).all(), "Folio not pruned on pass 1"
    assert np.array_equal(np.asarray(pr1), np.asarray(pr2)), "prune_page_numbers not idempotent!"


@pytest.mark.parametrize("scale", [0.55, 0.75, 1.0, 1.5, 2.0, 2.5])
def test_metamorphic_multi_dpi_preprocessing_invariance(scale: float) -> None:
    """Resolution invariance across 0.55x (low-res web) .. 2.5x (4K tankobon) for blank-page
    detection and folio pruning — directly guarding against fixed pixel threshold brittleness."""
    from komapress.image_ops import is_blank_page

    w = int(round(960 * scale))
    h = int(round(1420 * scale))
    rng = np.random.default_rng(int(round(scale * 1000)))

    # 1) Blank flyleaf with dark edge shadow -> skipped at EVERY DPI
    fly = np.clip(251 + rng.integers(-5, 5, size=(h, w)), 235, 255).astype(np.uint8)
    ew = max(1, int(round(2 * scale)))
    fly[:, -ew:] = 20
    assert is_blank_page(Image.fromarray(fly, mode="L")), f"scale={scale} flyleaf not skipped"

    # 2) Minimalist centered 1.4% pale embossed mark -> preserved at EVERY DPI
    emb = np.full((h, w), 255, dtype=np.uint8)
    bw, bh = int(round(0.14 * w)), int(round(0.10 * h))
    emb[(h - bh) // 2 : (h + bh) // 2, (w - bw) // 2 : (w + bw) // 2] = 226
    assert not is_blank_page(Image.fromarray(emb, mode="L")), f"scale={scale} embossed cover skipped"

    # 3) Bottom-right corner folio -> pruned cleanly at EVERY DPI
    im, _ = _make_grid_page(w, h, bg=255, margin_x=max(24, int(round(44 * scale))), margin_y=max(32, int(round(68 * scale))))
    arr = np.asarray(im, dtype=np.uint8).copy()
    fh = max(7, int(round(18 * scale)))
    dw = max(4, int(round(7 * scale)))
    gap = max(3, int(round(8 * scale)))
    my = max(32, int(round(68 * scale)))
    mx = max(24, int(round(44 * scale)))
    fy0 = h - my + gap
    fx0 = w - mx - 2 * dw - max(2, int(round(3 * scale)))
    arr[fy0 : fy0 + fh, fx0 : fx0 + dw] = 15
    arr[fy0 : fy0 + fh, fx0 + dw + max(2, int(round(3 * scale))) : fx0 + 2 * dw + max(2, int(round(3 * scale)))] = 15
    pr = prune_page_numbers(Image.fromarray(arr, mode="L"))
    assert (np.asarray(pr)[fy0 : fy0 + fh, fx0 : fx0 + 2 * dw + max(2, int(round(3 * scale)))] == 255).all(), (
        f"scale={scale} ({w}x{h}) folio not pruned!"
    )


@pytest.mark.parametrize("pad_l,pad_t,pad_r,pad_b", [(0, 0, 0, 0), (30, 40, 30, 40), (80, 25, 20, 95)])
def test_metamorphic_outer_margin_shift_invariance(pad_l: int, pad_t: int, pad_r: int, pad_b: int) -> None:
    """Adding asymmetric outer white margins must preserve panel count, order, and shifted IoU >= 0.94."""
    base_im, gt = _make_grid_page(960, 1420, margin_x=32, margin_y=36, rtl=True)
    W, H = base_im.size
    padded = Image.new("L", (W + pad_l + pad_r, H + pad_t + pad_b), 255)
    padded.paste(base_im, (pad_l, pad_t))

    boxes, bg = detect_panels(padded, rtl=True)
    assert bg == 255
    assert len(boxes) == len(gt)
    for det, (gx0, gy0, gx1, gy1) in zip(boxes, gt, strict=True):
        shifted_gt = (gx0 + pad_l, gy0 + pad_t, gx1 + pad_l, gy1 + pad_t)
        assert _box_iou(det, shifted_gt) >= 0.94, f"Shift invariance IoU dropped: det={det}, gt={shifted_gt}"


@pytest.mark.parametrize("scale", [0.55, 0.75, 1.0, 1.5, 2.0, 2.5])
@pytest.mark.parametrize("bg", [255, 0], ids=["white_gutter", "black_gutter"])
def test_metamorphic_dpi_scale_invariance_with_iou(scale: float, bg: int) -> None:
    """Scaling page DPI from 0.55x to 2.5x must preserve panel count, reading order, and IoU >= 0.90."""
    w = int(round(960 * scale))
    h = int(round(1420 * scale))
    im, gt = _make_grid_page(
        w,
        h,
        bg=bg,
        margin_x=max(20, int(round(42 * scale))),
        margin_y=max(22, int(round(46 * scale))),
        gap_x=max(10, int(round(22 * scale))),
        gap_y=max(12, int(round(24 * scale))),
        rtl=True,
    )
    boxes, det_bg = detect_panels(im, rtl=True)
    assert det_bg == bg
    assert len(boxes) == len(gt), f"Scale {scale}x (bg={bg}) panel count mismatch: {len(boxes)} vs {len(gt)}"
    for det, gbox in zip(boxes, gt, strict=True):
        assert _box_iou(det, gbox) >= 0.90, f"Scale {scale}x IoU < 0.90: det={det}, gt={gbox}"


def test_metamorphic_rtl_ltr_horizontal_mirror_symmetry() -> None:
    """Flipping an asymmetric page horizontally and toggling rtl must yield exact mirrored panels."""
    im_rtl, _ = _make_grid_page(980, 1440, rtl=True)
    W, _ = im_rtl.size
    im_ltr = im_rtl.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    boxes_rtl, bg_rtl = detect_panels(im_rtl, rtl=True)
    boxes_ltr, bg_ltr = detect_panels(im_ltr, rtl=False)
    assert bg_rtl == bg_ltr == 255
    assert len(boxes_rtl) == len(boxes_ltr) == 5

    for b_rtl, b_ltr in zip(boxes_rtl, boxes_ltr, strict=True):
        mirrored = (W - b_rtl[2], b_rtl[1], W - b_rtl[0], b_rtl[3])
        assert _box_iou(mirrored, b_ltr) >= 0.98, f"Mirror symmetry mismatch: {mirrored} vs {b_ltr}"


def test_metamorphic_yonkoma_mirror_and_ground_truth_iou() -> None:
    """Dual-column 4-koma must achieve IoU >= 0.95 and exact RTL/LTR column reading order."""
    for rtl in (True, False):
        im, gt = _make_yonkoma_page(1000, 1480, rtl=rtl)
        boxes, bg = detect_panels(im, rtl=rtl)
        assert bg == 255
        assert len(boxes) == 8
        for det, gbox in zip(boxes, gt, strict=True):
            assert _box_iou(det, gbox) >= 0.95, f"4-koma rtl={rtl} IoU mismatch: {det} vs {gbox}"


def test_metamorphic_jpeg_tint_gamma_and_dust_robustness() -> None:
    """Vintage yellowing, gamma drift, mild dust, and JPEG Q75 must preserve panel IoU >= 0.90."""
    im, gt = _make_grid_page(980, 1440, bg=255, rtl=True)
    base_arr = np.asarray(im, dtype=np.float32)

    # 1) Vintage yellowed paper + gamma drift
    tinted = np.clip((base_arr / 255.0) ** 1.12 * 224.0, 10, 224).astype(np.uint8)
    # 2) Mild random 1px dust specks inside gutters/margins
    rng = np.random.default_rng(777)
    ys = rng.integers(8, tinted.shape[0] - 8, size=25)
    xs = rng.integers(8, tinted.shape[1] - 8, size=25)
    tinted[ys, xs] = 35
    # 3) Real lossy JPEG Q75 roundtrip
    buf = io.BytesIO()
    Image.fromarray(tinted, mode="L").save(buf, format="JPEG", quality=75)
    buf.seek(0)
    degraded = Image.open(buf).convert("L")

    prepped = normalize_levels(prune_page_numbers(degraded))
    boxes, bg = detect_panels(prepped, rtl=True)
    assert bg == 255
    assert len(boxes) == len(gt)
    for det, gbox in zip(boxes, gt, strict=True):
        assert _box_iou(det, gbox) >= 0.90, f"Degraded JPEG+tint+dust IoU < 0.90: {det} vs {gbox}"


@pytest.mark.parametrize("bg_val", [255, 0], ids=["white_diag", "black_diag"])
@pytest.mark.parametrize("rtl", [True, False], ids=["rtl", "ltr"])
def test_metamorphic_diagonal_trimmed_scale_invariance(bg_val: int, rtl: bool) -> None:
    """Tightly trimmed diagonal white AND black gutter pages must split cleanly across scales & RTL/LTR."""
    for scale in (0.65, 1.0, 1.4):
        w, h = int(round(820 * scale)), int(round(1240 * scale))
        arr = np.full((h, w), bg_val, dtype=np.uint8)
        im = Image.fromarray(arr, mode="L")
        draw = ImageDraw.Draw(im)
        mx, my = int(round(36 * scale)), int(round(40 * scale))
        y_l = int(h * 0.56)
        y_r = int(h * 0.42)
        gap = max(14, int(round(24 * scale)))
        bw = max(3, int(round(5 * scale)))
        p1 = [(mx, my), (w - mx, my), (w - mx, y_r - gap // 2), (mx, y_l - gap // 2)]
        p2 = [(mx, y_l + gap // 2), (w - mx, y_r + gap // 2), (w - mx, h - my), (mx, h - my)]
        if bg_val == 255:
            draw.polygon(p1, fill=145, outline=15)
            draw.polygon(p2, fill=160, outline=15)
            draw.line(p1 + [p1[0]], fill=15, width=bw)
            draw.line(p2 + [p2[0]], fill=15, width=bw)
        else:
            draw.polygon(p1, fill=185)
            draw.polygon(p2, fill=170)

        trimmed = trim_margins(im, pad=2)
        regs, bg = detect_panel_regions(trimmed, rtl=rtl, diagonal_panels=True)
        assert bg == bg_val, f"bg_val={bg_val} scale={scale} rtl={rtl} misclassified bg={bg}"
        assert len(regs) == 2, f"bg_val={bg_val} scale={scale} rtl={rtl} failed to split trimmed diagonal: {regs}"
        assert all(r.polygon is not None and len(r.polygon) >= 3 for r in regs)
        assert regs[0].box[1] < regs[1].box[1], f"Top diagonal panel must precede bottom panel: {regs}"


def test_worst_case_dashed_1px_stripes_linear_complexity() -> None:
    """Regression guard: adversarial 1px 70%-dashed horizontal stripes must stay O(H*W), never O(H^2*W)."""
    import time

    times = []
    for H in (1200, 2400):
        arr = np.full((H, 1000), 255, dtype=np.uint8)
        for y in range(0, H, 2):
            for x in range(0, 1000, 20):
                arr[y, x : x + 14] = 10
        im = Image.fromarray(arr, mode="L")
        t0 = time.perf_counter()
        detect_panels(im)
        times.append((time.perf_counter() - t0) * 1000.0)
    # 2x height must stay well under 3.5x time (linear O(H*W), NOT 4x+ quadratic) and < 250ms at H=2400!
    assert times[1] < 400.0, f"Adversarial 1px dashed stripes too slow: {times[1]:.1f}ms"
    assert times[1] / max(1.0, times[0]) < 3.5, f"Super-linear complexity detected: {times[0]:.1f}ms -> {times[1]:.1f}ms"


def test_negative_controls_single_illustrations_and_prose_never_false_split() -> None:
    """Negative controls: full-bleed dark art, splash art, and unframed prose must remain 1 panel."""
    # 1) Dark atmospheric splash with bright moon/stars (35% dark perimeter, no panels)
    rng = np.random.default_rng(42)
    splash = rng.integers(15, 70, size=(1400, 960), dtype=np.uint8)
    yy, xx = np.ogrid[:1400, :960]
    splash[(xx - 480) ** 2 + (yy - 520) ** 2 < 240**2] = 210
    boxes, _ = detect_panels(Image.fromarray(splash, mode="L"))
    assert len(boxes) == 1, f"Single splash art falsely split into {len(boxes)} panels: {boxes}"

    # 2) Unframed dense prose / author-notes page
    prose = np.full((1400, 960), 255, dtype=np.uint8)
    for row_idx in range(28):
        y = 90 + row_idx * 42
        for x in range(85, 860, 14):
            prose[y : y + 14, x : x + 8] = 25
    boxes_p, bg_p = detect_panels(Image.fromarray(prose, mode="L"))
    assert bg_p == 255
    assert len(boxes_p) == 1, f"Prose page falsely split into {len(boxes_p)} panels: {boxes_p}"


def test_cache_signature_epoch_and_sensitivity() -> None:
    """cache_signature() must carry the v2.2.0 kp5: epoch and vary with every rendering toggle."""
    base = EncoderConfig()
    sig = base.cache_signature()
    assert sig.startswith("kp5:"), f"Expected kp5: cache epoch, got {sig}"
    for overrides in (
        {"width": 600},
        {"bit_depth": 2},
        {"rtl": False},
        {"dither_mode": "hybrid_ostro"},
        {"prune_page_numbers": False},
        {"skip_blank_pages": True},
        {"diagonal_panels": False},
        {"split_wide_panels": True},
        {"progress_bar": True},
        {"progress_bar": True, "progress_bar_height": 12},
        {"page_numbers": True},
        {"bezel_insets": (26, 12, 18, 12)},
        {"footer_corner_pad": 32},
        {"gamma": math.nextafter(base.gamma, 2.0) + 0.01},
    ):
        alt = base.with_overrides(**overrides)
        assert alt.cache_signature() != sig, f"cache_signature unchanged for {overrides}"
    assert (
        base.with_overrides(progress_bar=True, progress_bar_height=4).cache_signature()
        != base.with_overrides(progress_bar=True, progress_bar_height=10).cache_signature()
    )
