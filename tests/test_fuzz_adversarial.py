"""Deterministic combinatorial fuzzing & adversarial property-based stress tests for komapress.

Synthesizes multi-hazard manga/comic pages (100% procedural, zero copyrighted artwork) that freely
compose simultaneous layout and artifact hazards — gutter dust specks, upper-panel gutter footnotes,
detached partial scanner spine shadows, close-set corner print folios, vertical side-margin notes,
floating narration orphans, outlined/borderless straddling speech bubbles, white-on-black chapter
titles, paper grain, lifted-black haze, mild JPEG compression, and degenerate boundary dimensions —
and verifies strict mathematical, geometric, and behavioral invariants across every fuzzed case.
"""

from __future__ import annotations

import io
import math
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np
import pytest
from PIL import Image, ImageDraw

from komapress.config import EncoderConfig
from komapress.image_ops import (
    decode_gray_image,
    estimate_skew_angle,
    is_blank_page,
    normalize_levels,
    prune_page_numbers,
    split_spread_smart,
    trim_margins,
)
from komapress.packer import compose_screen, pack_upright_dp, smart_split_landscape_halves
from komapress.panels import PanelRegion, detect_panel_regions, detect_panels
from komapress.xtc import encode_image_to_canvases

# ---------------------------------------------------------------------------
# Layer 1: Strict Runtime, Geometry & Behavioral Invariant Verifiers
# ---------------------------------------------------------------------------


@contextmanager
def strict_numeric_context(ctx: str) -> Iterator[None]:
    """Fail immediately on any numpy FP error (div0/overflow/invalid) or RuntimeWarning."""
    with (
        np.errstate(divide="raise", over="raise", invalid="raise"),
        warnings.catch_warnings(record=True) as caught,
    ):
        warnings.simplefilter("always", RuntimeWarning)
        yield
    runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime_warns, (
        f"[{ctx}] Unexpected RuntimeWarning(s): "
        + "; ".join(f"{w.filename}:{w.lineno}: {w.message}" for w in runtime_warns)
    )


def assert_valid_boxes(
    boxes: list[list[int]], bg: int, width: int, height: int, ctx: str
) -> None:
    """Assert strict geometric validity of detected panel boxes and inferred background."""
    assert isinstance(boxes, list) and len(boxes) >= 1, f"[{ctx}] Empty/invalid boxes: {boxes!r}"
    assert bg in (0, 255), f"[{ctx}] Invalid canvas bg={bg!r} (must be 0 or 255)"
    for idx, b in enumerate(boxes):
        assert len(b) == 4, f"[{ctx}] Box #{idx} length != 4: {b!r}"
        x0, y0, x1, y1 = b
        for coord in (x0, y0, x1, y1):
            assert isinstance(coord, int) and not isinstance(coord, bool), (
                f"[{ctx}] Non-int coordinate in box #{idx}: {b!r}"
            )
        assert 0 <= x0 < x1 <= width, f"[{ctx}] Invalid X bounds in box #{idx}: {b!r} for W={width}"
        assert 0 <= y0 < y1 <= height, f"[{ctx}] Invalid Y bounds in box #{idx}: {b!r} for H={height}"


def assert_valid_regions(
    regions: list[PanelRegion], bg: int, width: int, height: int, ctx: str
) -> None:
    """Assert strict geometric validity of PanelRegion list including optional polygons."""
    assert isinstance(regions, list) and len(regions) >= 1, f"[{ctx}] Empty regions"
    boxes = [list(r.box) for r in regions]
    assert_valid_boxes(boxes, bg, width, height, ctx)
    for idx, reg in enumerate(regions):
        if reg.polygon is not None:
            assert len(reg.polygon) >= 3, f"[{ctx}] Degenerate polygon in region #{idx}: {reg.polygon}"
            for px, py in reg.polygon:
                assert isinstance(px, int) and isinstance(py, int), (
                    f"[{ctx}] Non-int polygon vertex in region #{idx}: {(px, py)!r}"
                )
                assert -2 <= px <= width + 2 and -2 <= py <= height + 2, (
                    f"[{ctx}] Out-of-bounds polygon vertex {(px, py)} for {width}x{height}"
                )


def assert_zero_dropped_ink(
    arr: np.ndarray,
    boxes: list[list[int]],
    rect: tuple[int, int, int, int],
    *,
    dark_on_light: bool,
    ctx: str,
) -> None:
    """Verify 100% of crisp ink pixels inside `rect` are covered by at least one detected box."""
    H, W = arr.shape
    rx0, ry0, rx1, ry1 = rect
    cov = np.zeros((H, W), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        cov[y0:y1, x0:x1] = True
    patch = arr[ry0:ry1, rx0:rx1]
    ink = (patch < 140) if dark_on_light else (patch > 170)
    total_ink = int(ink.sum())
    assert total_ink > 0, f"[{ctx}] Test bug: injected rect {rect} has 0 crisp ink pixels"
    dropped = int((ink & ~cov[ry0:ry1, rx0:rx1]).sum())
    assert dropped == 0, f"[{ctx}] Dropped {dropped}/{total_ink} ink px in {rect}; boxes={boxes}"


def assert_rect_not_sliced(
    boxes: list[list[int]],
    rect: tuple[int, int, int, int],
    ctx: str,
    *,
    edge_tol: int = 3,
    axis: int | None = None,
) -> None:
    """Verify no panel box edge cuts strictly through the interior of `rect`."""
    rx0, ry0, rx1, ry1 = rect
    for b in boxes:
        bx0, by0, bx1, by1 = b
        x_ov = min(bx1, rx1) - max(bx0, rx0)
        y_ov = min(by1, ry1) - max(by0, ry0)
        if axis in (None, 0) and x_ov > 4:
            assert not (ry0 + edge_tol < by0 < ry1 - edge_tol), (
                f"[{ctx}] Horizontal top edge y={by0} sliced {rect}; boxes={boxes}"
            )
            assert not (ry0 + edge_tol < by1 < ry1 - edge_tol), (
                f"[{ctx}] Horizontal bottom edge y={by1} sliced {rect}; boxes={boxes}"
            )
        if axis in (None, 1) and y_ov > 4:
            assert not (rx0 + edge_tol < bx0 < rx1 - edge_tol), (
                f"[{ctx}] Vertical left edge x={bx0} sliced {rect}; boxes={boxes}"
            )
            assert not (rx0 + edge_tol < bx1 < rx1 - edge_tol), (
                f"[{ctx}] Vertical right edge x={bx1} sliced {rect}; boxes={boxes}"
            )


def assert_footnote_owned_by_upper(
    arr: np.ndarray,
    boxes: list[list[int]],
    fn_rect: tuple[int, int, int, int],
    upper_y0: int,
    lower_y1: int,
    ctx: str,
) -> None:
    """Verify upper-panel gutter footnote stays 100% inside the upper panel, never stolen/chopped by lower."""
    assert_zero_dropped_ink(arr, boxes, fn_rect, dark_on_light=True, ctx=f"{ctx}:footnote_cov")
    fx0, fy0, fx1, fy1 = fn_rect
    assert_rect_not_sliced(boxes, fn_rect, f"{ctx}:footnote_slice", edge_tol=2)
    owners = [
        b for b in boxes
        if min(b[2], fx1) > max(b[0], fx0) and min(b[3], fy1) > max(b[1], fy0)
    ]
    assert len(owners) == 1, f"[{ctx}] Footnote {fn_rect} split/owned by {len(owners)} boxes: {owners}"
    owner = owners[0]
    assert owner[1] < fy0 - 40, (
        f"[{ctx}] Lower panel stole upper-panel footnote {fn_rect}: owner={owner}, all={boxes}"
    )
    assert len(boxes) >= 2, f"[{ctx}] Footnote page collapsed to 1 box (vacuous pass prevented): {boxes}"
    has_lower = any(b[1] >= fy1 - 2 and b[3] >= lower_y1 - 25 for b in boxes)
    if has_lower:
        assert owner[3] < lower_y1 - 40 and owner[1] <= upper_y0 + 30, (
            f"[{ctx}] Footnote owner {owner} invalid vs upper_y0={upper_y0}, lower_y1={lower_y1}"
        )


# ---------------------------------------------------------------------------
# Layer 2: Procedural Primitives & Combinatorial Multi-Hazard Page Generator
# ---------------------------------------------------------------------------


def _draw_compact_glyph_line(
    dr: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    fg: int = 12,
    pitch: int = 10,
    stroke_w: int = 5,
) -> None:
    """Draw a crisp 1-line synthetic text row (glyph strokes with realistic internal variation)."""
    h = max(4, y1 - y0)
    x = x0
    idx = 0
    while x + stroke_w <= x1:
        dr.rectangle([x, y0, x + max(2, stroke_w // 2), y1 - 1], fill=fg)
        if idx % 2 == 0:
            dr.rectangle([x, y0, x + stroke_w - 1, y0 + max(2, h // 5)], fill=fg)
            dr.rectangle([x, y0 + h // 2 - 1, x + stroke_w - 1, y0 + h // 2 + 1], fill=fg)
        else:
            dr.rectangle([x + stroke_w - 2, y0, x + stroke_w - 1, y1 - 1], fill=fg)
            dr.rectangle([x, y1 - max(2, h // 5) - 1, x + stroke_w - 1, y1 - 1], fill=fg)
        x += pitch
        idx += 1


def _draw_two_digit_folio(
    dr: ImageDraw.ImageDraw,
    x: int,
    y: int,
    *,
    fill: int = 12,
    h: int = 16,
    w: int = 20,
) -> tuple[int, int, int, int]:
    """Draw a compact realistic two-digit print folio ('12') and return its exact bbox."""
    half = max(5, h // 2)
    d1_w = max(4, w // 3)
    gap = max(2, min(4, w // 6))
    d2_x0 = x + d1_w + gap
    d2_x1 = x + w - 1
    # Digit '1'
    dr.rectangle([x + d1_w // 2 - 1, y, x + d1_w // 2 + 1, y + h - 1], fill=fill)
    dr.rectangle([x, y + h - 2, x + d1_w - 1, y + h - 1], fill=fill)
    # Digit '2'
    dr.rectangle([d2_x0, y, d2_x1, y + 2], fill=fill)
    dr.rectangle([d2_x1 - 2, y, d2_x1, y + half], fill=fill)
    dr.rectangle([d2_x0, y + half - 1, d2_x1, y + half + 1], fill=fill)
    dr.rectangle([d2_x0, y + half, d2_x0 + 2, y + h - 1], fill=fill)
    dr.rectangle([d2_x0, y + h - 3, d2_x1, y + h - 1], fill=fill)
    return (x, y, x + w, y + h)


def _draw_panel_art(
    dr: ImageDraw.ImageDraw,
    rng: np.random.Generator,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    fill: int,
    border_tone: int,
    border_w: int,
    draw_border: bool = True,
    bubble_fill: int = 252,
) -> None:
    """Fill a panel with synthetic comic framing, diagonal shading, and an internal dialogue block."""
    if draw_border:
        dr.rectangle([x0, y0, x1 - 1, y1 - 1], fill=fill, outline=border_tone, width=border_w)
    else:
        dr.rectangle([x0, y0, x1 - 1, y1 - 1], fill=fill)
    pw, ph = x1 - x0, y1 - y0
    if pw >= 60 and ph >= 60:
        line_tone = 35 if fill > 100 else 210
        dr.line([x0 + 14, y0 + 14, x1 - 14, y1 - 14], fill=line_tone, width=3)
        if int(rng.integers(0, 2)) == 0:
            dr.ellipse(
                [x0 + pw // 3, y0 + ph // 3, x0 + (2 * pw) // 3, y0 + (2 * ph) // 3],
                outline=line_tone,
                width=2,
            )
    if pw >= 150 and ph >= 140 and fill > 100:
        bx0 = x0 + 16
        by0 = y0 + 16
        bx1 = min(x1 - 16, bx0 + min(115, pw // 2))
        by1 = min(y1 - 16, by0 + min(80, ph // 2))
        if bx1 - bx0 >= 60 and by1 - by0 >= 44:
            dr.rectangle([bx0, by0, bx1, by1], fill=bubble_fill, outline=12, width=2)
            for li in range(3):
                ly0 = by0 + 8 + li * ((by1 - by0 - 16) // 3)
                _draw_compact_glyph_line(dr, bx0 + 8, ly0, bx1 - 8, ly0 + 10, fg=12, pitch=8, stroke_w=4)


def _draw_straddling_speech_bubble(
    dr: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    *,
    axis: int,
    gutter_start: int,
    gutter_end: int,
    outlined: bool,
    inner_pad: int = 14,
) -> None:
    """Draw an outlined or borderless white speech bubble cleanly straddling a gutter."""
    bx0, by0, bx1, by1 = rect
    dr.rectangle(
        [bx0, by0, bx1, by1],
        fill=255,
        outline=(10 if outlined else None),
        width=(2 if outlined else 0),
    )
    if axis == 0:
        top_h = gutter_start - (by0 + 10)
        bot_h = (by1 - 10) - gutter_end
        if top_h >= 24:
            _draw_compact_glyph_line(
                dr, bx0 + inner_pad, gutter_start - min(42, top_h), bx1 - inner_pad, gutter_start - 3,
                fg=12, pitch=10, stroke_w=5,
            )
        if bot_h >= 24:
            _draw_compact_glyph_line(
                dr, bx0 + inner_pad, gutter_end + 3, bx1 - inner_pad, gutter_end + min(42, bot_h),
                fg=12, pitch=10, stroke_w=5,
            )
        if top_h >= 66:
            _draw_compact_glyph_line(
                dr, bx0 + inner_pad, by0 + 10, bx1 - inner_pad, by0 + 34, fg=12, pitch=10, stroke_w=5
            )
        if bot_h >= 66:
            _draw_compact_glyph_line(
                dr, bx0 + inner_pad, by1 - 34, bx1 - inner_pad, by1 - 10, fg=12, pitch=10, stroke_w=5
            )
    else:
        left_w = gutter_start - (bx0 + 10)
        right_w = (bx1 - 10) - gutter_end
        for y in range(by0 + inner_pad, by1 - inner_pad - 4, 12):
            if left_w >= 20:
                dr.rectangle([gutter_start - min(44, left_w), y, gutter_start - 3, y + 5], fill=12)
            if right_w >= 20:
                dr.rectangle([gutter_end + 3, y, gutter_end + min(44, right_w), y + 5], fill=12)


def _draw_vertical_side_note(
    dr: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    y1: int,
    *,
    fg: int = 14,
    phase_align_y: int | None = None,
) -> tuple[int, int, int, int]:
    """Draw a realistic 2-line vertical side-margin translator note spanning [y0, y1)."""
    start_y = y0
    if phase_align_y is not None:
        # Align the 2px inter-character vertical gap right onto [phase_align_y - 2, phase_align_y)
        start_y = phase_align_y - ((phase_align_y - y0) // 8) * 8
    for y in range(start_y, y1 - 8, 8):
        for col_x in (x0, x0 + 18):
            dr.rectangle([col_x, y, col_x + 2, y + 5], fill=fg)
            dr.rectangle([col_x + 5, y, col_x + 7, y + 5], fill=fg)
            dr.rectangle([col_x + 10, y, col_x + 12, y + 5], fill=fg)
            dr.rectangle([col_x, y + 2, col_x + 12, y + 3], fill=fg)
    return (x0, start_y, x0 + 32, y1)


def _draw_floating_narration(
    dr: ImageDraw.ImageDraw,
    rect: tuple[int, int, int, int],
    *,
    bordered: bool = False,
    fg: int = 14,
) -> None:
    """Draw a small floating narration text block (< 1.8% page area) inside a white gutter."""
    nx0, ny0, nx1, ny1 = rect
    if bordered:
        dr.rectangle([nx0, ny0, nx1, ny1], fill=255, outline=fg, width=2)
    h = ny1 - ny0
    n_lines = max(2, min(4, h // 22))
    step_y = max(16, (h - 10) // n_lines)
    for i in range(n_lines):
        ly0 = ny0 + 5 + i * step_y
        ly1 = min(ny1 - 4, ly0 + 13)
        if ly1 - ly0 >= 8:
            _draw_compact_glyph_line(dr, nx0 + 6, ly0, nx1 - 6, ly1, fg=fg, pitch=9, stroke_w=5)


def _apply_noise_profile(im: Image.Image, rng: np.random.Generator, profile: str) -> Image.Image:
    """Apply deterministic paper grain, lifted-black haze, or mild JPEG compression."""
    if profile == "clean":
        return im
    arr = np.asarray(im, dtype=np.int16)
    if profile == "paper_grain":
        noise = rng.integers(-3, 4, size=arr.shape, dtype=np.int16)
        out = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="L")
    if profile == "lifted_black":
        lift = int(rng.integers(14, 23))
        noise = rng.integers(-2, 3, size=arr.shape, dtype=np.int16)
        lifted = np.where(arr < 40, arr + lift + noise, arr + (noise // 2))
        out = np.clip(lifted, 0, 255).astype(np.uint8)
        return Image.fromarray(out, mode="L")
    if profile == "jpeg_mild":
        q = int(rng.integers(85, 93))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q)
        return decode_gray_image(buf.getvalue())
    raise ValueError(f"Unknown noise profile: {profile!r}")


@dataclass
class FuzzPageSpec:
    """Declarative specification for a combinatorially composed multi-hazard manga page."""

    seed: int
    layout: str
    width: int = 960
    height: int = 1440
    h_gap: int = 22
    v_gap: int = 18
    margin_x: int = 44
    margin_y: int = 48
    paper_tone: int = 255
    noise_profile: str = "clean"
    inject_dust: bool = False
    inject_footnote: bool = False
    narrow_footnote_gap: bool = False
    inject_spine_shadows: tuple[str, ...] = ()
    inject_folio: bool = False
    folio_corner: str = "right"
    folio_gap: int = 6
    inject_side_note: bool = False
    side_note_side: str = "left"
    align_side_note_to_footnote: bool = False
    inject_floating_narration: bool = False
    inject_bubble: bool = False
    bubble_outlined: bool = True
    bubble_axis: int = 1
    bubble_inner_pad: int = 14
    inject_white_title: bool = False
    white_title_bold: bool = False
    diagonal_gutter_w: int = 28


@dataclass
class GeneratedPage:
    """Synthesized image plus exact ground-truth coordinates for every injected hazard."""

    spec: FuzzPageSpec
    image: Image.Image
    expected_bg: int
    panel_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    min_expected_panels: int = 1
    max_expected_panels: int | None = None
    footnote_rect: tuple[int, int, int, int] | None = None
    footnote_upper_y0: int = 0
    footnote_lower_y1: int = 0
    folio_rect: tuple[int, int, int, int] | None = None
    folio_bg: int = 255
    side_note_rect: tuple[int, int, int, int] | None = None
    narration_rect: tuple[int, int, int, int] | None = None
    bubble_rect: tuple[int, int, int, int] | None = None
    bubble_axis: int | None = None
    white_title_rect: tuple[int, int, int, int] | None = None
    protected_art_rect: tuple[int, int, int, int] | None = None


def synthesize_page(spec: FuzzPageSpec) -> GeneratedPage:
    """Render a multi-hazard manga page from `spec` with exact ground-truth hazard records."""
    rng = np.random.default_rng(spec.seed)
    W, H = spec.width, spec.height
    layout = spec.layout

    if layout in ("black_gutter_2col_hair", "diagonal_black"):
        base_bg = 0
        expected_bg = 0
    elif layout == "gray_gutter":
        base_bg = int(rng.integers(148, 178))
        expected_bg = 255
    else:
        base_bg = spec.paper_tone
        expected_bg = 0 if base_bg < 40 else 255

    im = Image.new("L", (W, H), base_bg)
    dr = ImageDraw.Draw(im)
    res = GeneratedPage(spec=spec, image=im, expected_bg=expected_bg)

    mx = spec.margin_x
    my = spec.margin_y
    if spec.inject_side_note:
        mx = max(mx, 64)
    bottom_reserve = max(my, 88) if spec.inject_folio else my

    h_gutters: list[tuple[int, int]] = []
    v_gutters: list[tuple[int, int]] = []
    row_y_ranges: list[tuple[int, int]] = []
    upper_row_is_full_width = False

    # ---- Layout synthesis ----
    if layout in ("grid_2x2", "grid_3x2", "grid_4x2", "yonkoma_4x2", "gray_gutter"):
        if layout in ("grid_2x2", "gray_gutter"):
            rows, cols = 2, 2
        elif layout == "grid_3x2":
            rows, cols = 3, 2
        else:
            rows, cols = 4, 2

        h_gap = 18 if (spec.inject_footnote and spec.narrow_footnote_gap) else spec.h_gap
        v_gap = 72 if layout == "yonkoma_4x2" else spec.v_gap
        if layout == "yonkoma_4x2":
            h_gap = min(h_gap, 18)

        usable_w = W - 2 * mx - (cols - 1) * v_gap
        usable_h = H - my - bottom_reserve - (rows - 1) * h_gap
        pw = usable_w // cols
        ph = usable_h // rows

        bubble_fill = 252 if layout == "gray_gutter" else min(252, base_bg)
        panel_fill_base = 236 if layout == "gray_gutter" else min(198, max(125, base_bg - 24))
        border_w = 5

        # When testing an upper-panel gutter footnote over a lower-row vertical split, make Row 0
        # a single wide establishing panel so the footnote belongs unambiguously to ONE upper panel
        # while directly straddling the lower row's vertical column gutter!
        upper_row_is_full_width = spec.inject_footnote and layout in ("grid_2x2", "grid_3x2")
        expected_count = 0

        for r in range(rows):
            ry0 = my + r * (ph + h_gap)
            ry1 = ry0 + ph
            row_y_ranges.append((ry0, ry1))
            if r + 1 < rows:
                h_gutters.append((ry1, ry1 + h_gap))
            if r == 0 and upper_row_is_full_width:
                cx1_full = mx + cols * pw + (cols - 1) * v_gap
                _draw_panel_art(
                    dr, rng, mx, ry0, cx1_full, ry1,
                    fill=panel_fill_base, border_tone=12, border_w=border_w, bubble_fill=bubble_fill,
                )
                res.panel_boxes.append((mx, ry0, cx1_full, ry1))
                expected_count += 1
            else:
                for c in range(cols):
                    cx0 = mx + c * (pw + v_gap)
                    cx1 = cx0 + pw
                    if c + 1 < cols and not v_gutters:
                        v_gutters.append((cx1, cx1 + v_gap))
                    fill = max(110, min(244, panel_fill_base - ((r * cols + c) % 4) * 10))
                    _draw_panel_art(
                        dr, rng, cx0, ry0, cx1, ry1,
                        fill=fill, border_tone=12, border_w=border_w, bubble_fill=bubble_fill,
                    )
                    res.panel_boxes.append((cx0, ry0, cx1, ry1))
                    expected_count += 1

        res.min_expected_panels = expected_count
        res.protected_art_rect = (mx + 2, my + 2, mx + cols * pw + (cols - 1) * v_gap - 2, row_y_ranges[-1][1] - 2)

    elif layout == "staggered":
        y0_top = my
        y1_top = my + int(0.24 * H)
        y0_mid = y1_top + spec.h_gap
        y1_mid = H - bottom_reserve - int(0.28 * H) - spec.h_gap
        y0_bot = y1_mid + spec.h_gap
        y1_bot = H - bottom_reserve

        h_gutters.extend([(y1_top, y0_mid), (y1_mid, y0_bot)])
        row_y_ranges.extend([(y0_top, y1_top), (y0_mid, y1_mid), (y0_bot, y1_bot)])
        upper_row_is_full_width = True

        _draw_panel_art(dr, rng, mx, y0_top, W - mx, y1_top, fill=195, border_tone=10, border_w=5)
        res.panel_boxes.append((mx, y0_top, W - mx, y1_top))

        split_x = mx + int(0.64 * (W - 2 * mx))
        v_gutters.append((split_x, split_x + spec.v_gap))
        _draw_panel_art(dr, rng, split_x + spec.v_gap, y0_mid, W - mx, y1_mid, fill=175, border_tone=10, border_w=5)
        res.panel_boxes.append((split_x + spec.v_gap, y0_mid, W - mx, y1_mid))

        mid_h = y1_mid - y0_mid
        if spec.inject_floating_narration:
            gap_n = max(124, int(0.24 * mid_h))
            lh = (mid_h - gap_n) // 2
            _draw_panel_art(dr, rng, mx, y0_mid, split_x, y0_mid + lh, fill=185, border_tone=10, border_w=5)
            _draw_panel_art(dr, rng, mx, y1_mid - lh, split_x, y1_mid, fill=170, border_tone=10, border_w=5)
            res.panel_boxes.append((mx, y0_mid, split_x, y0_mid + lh))
            res.panel_boxes.append((mx, y1_mid - lh, split_x, y1_mid))
            nw = min(170, (split_x - mx) // 2)
            nh = min(78, gap_n - 36)
            nx0 = mx + (split_x - mx - nw) // 2
            ny0 = y0_mid + lh + (gap_n - nh) // 2
            nar_rect = (nx0, ny0, nx0 + nw, ny0 + nh)
            assert (nw * nh) / float(W * H) < 0.018
            _draw_floating_narration(dr, nar_rect, bordered=bool(int(rng.integers(0, 2))))
            res.narration_rect = nar_rect
        else:
            lh = (mid_h - spec.h_gap) // 2
            _draw_panel_art(dr, rng, mx, y0_mid, split_x, y0_mid + lh, fill=185, border_tone=10, border_w=5)
            _draw_panel_art(dr, rng, mx, y0_mid + lh + spec.h_gap, split_x, y1_mid, fill=170, border_tone=10, border_w=5)
            res.panel_boxes.append((mx, y0_mid, split_x, y0_mid + lh))
            res.panel_boxes.append((mx, y0_mid + lh + spec.h_gap, split_x, y1_mid))

        bot_split = W // 2 - spec.v_gap // 2
        v_gutters.append((bot_split, bot_split + spec.v_gap))
        _draw_panel_art(dr, rng, mx, y0_bot, bot_split, y1_bot, fill=180, border_tone=10, border_w=5)
        _draw_panel_art(dr, rng, bot_split + spec.v_gap, y0_bot, W - mx, y1_bot, fill=165, border_tone=10, border_w=5)
        res.panel_boxes.append((mx, y0_bot, bot_split, y1_bot))
        res.panel_boxes.append((bot_split + spec.v_gap, y0_bot, W - mx, y1_bot))
        res.min_expected_panels = 5
        res.protected_art_rect = (mx + 2, y0_top + 2, W - mx - 2, y1_bot - 2)

    elif layout == "black_gutter_white_margin":
        res.expected_bg = 0
        bx0, by0, bx1, by1 = mx, my, W - mx, H - bottom_reserve
        dr.rectangle([bx0, by0, bx1 - 1, by1 - 1], fill=0)
        pad_in = 22
        if spec.inject_white_title:
            top_h = int(0.46 * (by1 - by0))
            _draw_panel_art(
                dr, rng, bx0 + pad_in, by0 + pad_in, bx1 - pad_in, by0 + top_h,
                fill=200, border_tone=220, border_w=2, draw_border=False,
            )
            bot_y0 = by0 + top_h + 26
            bot_y1 = by1 - 88
            vg = int(rng.integers(8, 12))
            mid_x = (bx0 + bx1) // 2
            lx1 = mid_x - vg // 2
            rx0 = lx1 + vg
            _draw_panel_art(
                dr, rng, bx0 + pad_in, bot_y0, lx1, bot_y1,
                fill=190, border_tone=220, border_w=2, draw_border=False,
            )
            _draw_panel_art(
                dr, rng, rx0, bot_y0, bx1 - pad_in, bot_y1,
                fill=180, border_tone=220, border_w=2, draw_border=False,
            )
            ty0 = bot_y1 + 22
            ty1 = ty0 + 23
            tx0 = lx1 - 82
            tx1 = rx0 + 82
            # stroke_dx = 4 (5px wide bold display lettering) vs 3 (4px standard lettering)
            stroke_dx = 4 if spec.white_title_bold else 3
            bar_dx = 6 if spec.white_title_bold else 5
            for x in list(range(tx0, lx1 - 4, 8)) + list(range(rx0 + 1, tx1 - 4, 8)):
                dr.rectangle([x, ty0, x + stroke_dx, ty1], fill=250)
                dr.rectangle([x, ty0 + 8, x + bar_dx, ty0 + 11], fill=250)
            res.white_title_rect = (tx0, ty0, tx1, ty1)
            res.min_expected_panels = 2
            res.max_expected_panels = 2
        else:
            rows = 3
            gap_b = 26
            rh = (by1 - by0 - 2 * pad_in - (rows - 1) * gap_b) // rows
            for r in range(rows):
                ry0 = by0 + pad_in + r * (rh + gap_b)
                ry1 = ry0 + rh
                _draw_panel_art(
                    dr, rng, bx0 + pad_in, ry0, bx1 - pad_in, ry1,
                    fill=205 - r * 12, border_tone=220, border_w=2, draw_border=False,
                )
                res.panel_boxes.append((bx0 + pad_in, ry0, bx1 - pad_in, ry1))
            res.min_expected_panels = 3
        res.protected_art_rect = (bx0 + 2, by0 + 2, bx1 - 2, by1 - 2)

    elif layout == "black_gutter_2col_hair":
        res.expected_bg = 0
        pad_b = 24
        y_end = H - bottom_reserve
        vg = 28
        mid_x = W // 2
        lx1 = mid_x - vg // 2
        rx0 = lx1 + vg
        _draw_panel_art(dr, rng, pad_b, pad_b, lx1, y_end, fill=205, border_tone=220, border_w=2, draw_border=False)
        hair_h = int(0.14 * (y_end - pad_b))
        dr.rectangle([rx0 + 70, pad_b + 8, rx0 + 145, pad_b + hair_h - 14], fill=220)
        _draw_panel_art(
            dr, rng, rx0, pad_b + hair_h + 4, W - pad_b, y_end,
            fill=165, border_tone=220, border_w=2, draw_border=False,
        )
        res.panel_boxes = [(pad_b, pad_b, lx1, y_end), (rx0, pad_b, W - pad_b, y_end)]
        row_y_ranges.append((pad_b, y_end))
        res.min_expected_panels = 2
        res.max_expected_panels = 2
        res.protected_art_rect = (pad_b, pad_b, W - pad_b, y_end)

    elif layout in ("diagonal_white", "diagonal_black"):
        is_black = layout == "diagonal_black"
        gw = spec.diagonal_gutter_w
        fill_a = 195 if is_black else 170
        fill_b = 180 if is_black else 135
        out_c = 235 if is_black else 10
        drop = int(rng.integers(180, 320))
        y_mid_r = H // 2 - drop // 2
        y_mid_l = H // 2 + drop // 2
        if int(rng.integers(0, 2)) == 0:
            y_mid_l, y_mid_r = y_mid_r, y_mid_l
        p_top = [(mx, my), (W - mx, my), (W - mx, y_mid_r - gw // 2), (mx, y_mid_l - gw // 2)]
        p_bot = [(mx, y_mid_l + gw // 2), (W - mx, y_mid_r + gw // 2), (W - mx, H - bottom_reserve), (mx, H - bottom_reserve)]
        dr.polygon(p_top, fill=fill_a, outline=out_c)
        dr.line(p_top + [p_top[0]], fill=out_c, width=6)
        dr.polygon(p_bot, fill=fill_b, outline=out_c)
        dr.line(p_bot + [p_bot[0]], fill=out_c, width=6)
        res.min_expected_panels = 2
        res.protected_art_rect = (mx, my, W - mx, H - bottom_reserve)

    elif layout == "full_bleed_left_inset_right":
        split_x = int(0.48 * W)
        dr.rectangle([mx, 0, split_x, H - 1], fill=168, outline=10, width=5)
        dr.line([mx + 20, 40, split_x - 20, H - 40], fill=35, width=4)
        rx0 = split_x + spec.v_gap
        rx1 = W - mx
        ry_end = H - int(round(0.08 * H))
        ry_mid = my + (ry_end - my - spec.h_gap) // 2
        _draw_panel_art(dr, rng, rx0, my, rx1, ry_mid, fill=190, border_tone=10, border_w=5)
        _draw_panel_art(dr, rng, rx0, ry_mid + spec.h_gap, rx1, ry_end, fill=178, border_tone=10, border_w=5)
        res.panel_boxes = [(mx, 0, split_x, H), (rx0, my, rx1, ry_mid), (rx0, ry_mid + spec.h_gap, rx1, ry_end)]
        row_y_ranges.append((ry_mid + spec.h_gap, ry_end))
        h_gutters.append((ry_mid, ry_mid + spec.h_gap))
        v_gutters.append((split_x, rx0))
        res.min_expected_panels = 2
        res.protected_art_rect = (rx0 + 2, my + 2, rx1 - 2, ry_end - 2)
    else:
        raise ValueError(f"Unknown layout: {layout!r}")

    # ---- Simultaneous Hazard Injection ----

    # 1) Single-line gutter footnote right under upper panel (spanning above lower vertical split!)
    if spec.inject_footnote and h_gutters and upper_row_is_full_width:
        gs, ge = h_gutters[0]
        gh_avail = ge - gs
        if gh_avail >= 16:
            if spec.narrow_footnote_gap:
                top_gap = 2
                fn_h = min(14, gh_avail - 4)
            else:
                top_gap = min(5, max(2, (gh_avail - 12) // 2))
                fn_h = min(13, gh_avail - top_gap - 2)
            if fn_h >= 8:
                fn_y0 = gs + top_gap
                fn_y1 = fn_y0 + fn_h
                fn_w = int(rng.integers(120, min(260, W // 3)))
                if v_gutters:
                    v_mid = (v_gutters[0][0] + v_gutters[0][1]) // 2
                    fn_x0 = max(mx + 20, min(W - mx - fn_w - 20, v_mid - fn_w // 2))
                else:
                    fn_x0 = mx + 60
                fn_x1 = fn_x0 + fn_w
                _draw_compact_glyph_line(dr, fn_x0, fn_y0, fn_x1, fn_y1, fg=14, pitch=10, stroke_w=5)
                res.footnote_rect = (fn_x0, fn_y0, fn_x1, fn_y1)
                res.footnote_upper_y0 = row_y_ranges[0][0] if row_y_ranges else my
                res.footnote_lower_y1 = row_y_ranges[1][1] if len(row_y_ranges) > 1 else H - bottom_reserve

    # 2) Outlined OR borderless speech bubble straddling a gutter
    if spec.inject_bubble and layout in ("grid_2x2", "grid_3x2", "grid_4x2", "staggered", "gray_gutter"):
        if spec.bubble_axis == 1 and v_gutters:
            vx0, vx1 = v_gutters[-1]
            target_row = row_y_ranges[-1] if row_y_ranges else (H // 2, H - bottom_reserve)
            ry0, ry1 = target_row
            by0 = ry0 + max(24, (ry1 - ry0 - 220) // 2)
            by1 = min(ry1 - 24, by0 + 210)
            bx0 = max(mx + 20, vx0 - 74)
            bx1 = min(W - mx - 20, vx1 + 74)
            if by1 - by0 >= 120 and bx1 - bx0 >= 120:
                _draw_straddling_speech_bubble(
                    dr, (bx0, by0, bx1, by1), axis=1, gutter_start=vx0, gutter_end=vx1,
                    outlined=spec.bubble_outlined, inner_pad=spec.bubble_inner_pad,
                )
                res.bubble_rect = (bx0, by0, bx1, by1)
                res.bubble_axis = 1
                res.min_expected_panels = max(1, res.min_expected_panels - 1)
        elif spec.bubble_axis == 0 and h_gutters:
            hy0, hy1 = h_gutters[-1]
            if not (spec.inject_footnote and len(h_gutters) == 1):
                bx0 = W // 2 - 115
                bx1 = W // 2 + 115
                by0 = max(my + 20, hy0 - 72)
                by1 = min(H - bottom_reserve - 20, hy1 + 72)
                if by1 - by0 >= 120:
                    _draw_straddling_speech_bubble(
                        dr, (bx0, by0, bx1, by1), axis=0, gutter_start=hy0, gutter_end=hy1,
                        outlined=spec.bubble_outlined, inner_pad=spec.bubble_inner_pad,
                    )
                    res.bubble_rect = (bx0, by0, bx1, by1)
                    res.bubble_axis = 0
                    res.min_expected_panels = max(1, res.min_expected_panels - 2)

    # 3) Vertical side-margin translator note running across a horizontal gutter
    if spec.inject_side_note and h_gutters and layout in ("grid_2x2", "grid_3x2", "grid_4x2", "staggered"):
        hy0, hy1 = h_gutters[-1]
        ny0 = max(my + 20, hy0 - 160)
        ny1 = min(H - bottom_reserve - 20, hy1 + 160)
        sx0 = 10 if spec.side_note_side == "left" else (W - 44)
        align_y = (res.footnote_rect[1] if (spec.align_side_note_to_footnote and res.footnote_rect) else None)
        res.side_note_rect = _draw_vertical_side_note(dr, sx0, ny0, ny1, fg=14, phase_align_y=align_y)
        arr_tmp = np.asarray(im, dtype=np.uint8).copy()
        if hy0 + 1 < H:
            arr_tmp[hy0 + 1, mx : W - mx : 7] = 162
        im = Image.fromarray(arr_tmp, mode="L")
        dr = ImageDraw.Draw(im)
        res.min_expected_panels = 1

    # 4) Stray 1-3px dust specks inside bordered gutters (mid-gutter AND near vertical-gutter corners!)
    if spec.inject_dust and layout not in ("diagonal_white", "diagonal_black"):
        dust_tone = 235 if base_bg < 40 else 18
        for gs, ge in h_gutters:
            if ge - gs >= 8:
                mid_y = (gs + ge) // 2
                if res.footnote_rect is not None and res.footnote_rect[1] - 2 <= mid_y <= res.footnote_rect[3] + 2:
                    continue
                for frac in (0.24, 0.76):
                    dx = int(mx + frac * (W - 2 * mx))
                    if res.bubble_rect is not None and res.bubble_rect[0] - 8 <= dx <= res.bubble_rect[2] + 8:
                        continue
                    sz = int(rng.integers(1, 3))
                    dr.rectangle([dx, mid_y, dx + sz - 1, mid_y + sz - 1], fill=dust_tone)
                if v_gutters:
                    vx0, vx1 = v_gutters[0]
                    for cx_d in (vx0 + 2, vx1 - 3):
                        if 0 <= cx_d < W - 2:
                            if res.bubble_rect is None or not (res.bubble_rect[0] - 8 <= cx_d <= res.bubble_rect[2] + 8):
                                dr.rectangle([cx_d, mid_y, cx_d + 1, mid_y + 1], fill=dust_tone)
        for vx0, vx1 in v_gutters:
            if vx1 - vx0 >= 8 and row_y_ranges:
                mid_x = (vx0 + vx1) // 2
                ry0, ry1 = row_y_ranges[-1]
                dy = ry0 + 28
                if res.bubble_rect is None or not (res.bubble_rect[1] - 8 <= dy <= res.bubble_rect[3] + 8):
                    dr.rectangle([mid_x, dy, mid_x + 1, dy + 1], fill=dust_tone)

    # 5) Close-set corner print folio (exact 4-10px moat below inclusive panel bottom border)
    if spec.inject_folio and row_y_ranges and layout != "gray_gutter":
        # Note: _draw_panel_art draws [x0, y0, x1-1, y1-1], so inclusive bottom border pixel is y1 - 1
        bot_border_y = row_y_ranges[-1][1] - 1
        fy = bot_border_y + 1 + spec.folio_gap
        fh = 16
        fw = 20
        if fy + fh + 6 < H:
            folio_ink = 242 if base_bg < 40 else 12
            if layout == "full_bleed_left_inset_right" or spec.folio_corner == "right":
                fx = W - mx - fw - int(rng.integers(8, 36))
            elif spec.folio_corner == "left":
                fx = mx + int(rng.integers(8, 36))
            else:
                fx = W // 2 - fw // 2
            res.folio_rect = _draw_two_digit_folio(dr, fx, fy, fill=folio_ink, h=fh, w=fw)
            res.folio_bg = base_bg

    # 6) Detached partial 1-3px scanner spine shadows on L/R/T/B edges
    if spec.inject_spine_shadows:
        shadow_tone = 235 if base_bg < 40 else 22
        for edge in spec.inject_spine_shadows:
            thick = int(rng.integers(1, 4))
            if edge == "L":
                y0_s = int(rng.integers(int(0.08 * H), int(0.30 * H)))
                y1_s = int(rng.integers(int(0.50 * H), int(0.92 * H)))
                dr.rectangle([0, y0_s, thick - 1, y1_s], fill=shadow_tone)
            elif edge == "R":
                y0_s = int(rng.integers(int(0.08 * H), int(0.30 * H)))
                y1_s = int(rng.integers(int(0.50 * H), int(0.92 * H)))
                dr.rectangle([W - thick, y0_s, W - 1, y1_s], fill=shadow_tone)
            elif edge == "T":
                x0_s = int(rng.integers(int(0.10 * W), int(0.30 * W)))
                x1_s = int(rng.integers(int(0.55 * W), int(0.90 * W)))
                dr.rectangle([x0_s, 0, x1_s, thick - 1], fill=shadow_tone)
            elif edge == "B":
                x0_s = int(rng.integers(int(0.10 * W), int(0.30 * W)))
                x1_s = int(rng.integers(int(0.55 * W), int(0.90 * W)))
                dr.rectangle([x0_s, H - thick, x1_s, H - 1], fill=shadow_tone)

    im = _apply_noise_profile(im, rng, spec.noise_profile)
    res.image = im
    return res


def _fast_png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _generate_seeded_random_specs(master_seed: int, count: int) -> list[FuzzPageSpec]:
    """Freely compose randomized multi-hazard FuzzPageSpecs from a deterministic RNG."""
    rng = np.random.default_rng(master_seed)
    layouts = (
        "grid_2x2",
        "grid_3x2",
        "grid_4x2",
        "staggered",
        "black_gutter_white_margin",
        "black_gutter_2col_hair",
        "gray_gutter",
        "diagonal_white",
        "diagonal_black",
        "full_bleed_left_inset_right",
    )
    specs: list[FuzzPageSpec] = []
    for i in range(count):
        seed = 500 + i
        layout = str(layouts[int(rng.integers(0, len(layouts)))])
        W = int(rng.integers(840, 1060))
        H = int(rng.integers(1260, 1560))
        h_gap = int(rng.integers(18, 28))
        v_gap = int(rng.integers(16, 26))
        is_dark = layout in ("black_gutter_white_margin", "black_gutter_2col_hair", "diagonal_black")
        noise = (
            ("clean", "lifted_black")[int(rng.integers(0, 2))]
            if is_dark
            else ("clean", "paper_grain", "jpeg_mild")[int(rng.integers(0, 3))]
        )
        paper_tone = 255 if (is_dark or layout == "gray_gutter" or int(rng.integers(0, 3)) != 0) else int(rng.integers(190, 224))
        edges_pool = ("L", "R", "T", "B")
        n_edges = int(rng.integers(0, 3))
        spine_edges = tuple(sorted(rng.choice(edges_pool, size=n_edges, replace=False).tolist())) if n_edges else ()

        inject_dust = bool(int(rng.integers(0, 2)))
        inject_footnote = layout in ("grid_2x2", "grid_3x2", "staggered") and bool(int(rng.integers(0, 2)))
        narrow_fn = inject_footnote and bool(int(rng.integers(0, 2)))
        inject_folio = layout not in ("gray_gutter", "diagonal_white", "diagonal_black") and bool(int(rng.integers(0, 2)))
        inject_narration = layout == "staggered" and bool(int(rng.integers(0, 2)))
        inject_bubble = layout in ("grid_3x2", "staggered", "gray_gutter") and bool(int(rng.integers(0, 2)))
        inject_side_note = (
            layout in ("grid_2x2", "grid_3x2")
            and not inject_bubble
            and not inject_footnote
            and bool(int(rng.integers(0, 3)) == 0)
        )
        inject_white_title = layout == "black_gutter_white_margin" and bool(int(rng.integers(0, 2)))

        specs.append(
            FuzzPageSpec(
                seed=seed,
                layout=layout,
                width=W,
                height=H,
                h_gap=h_gap,
                v_gap=v_gap,
                paper_tone=paper_tone,
                noise_profile=noise,
                inject_dust=inject_dust,
                inject_footnote=inject_footnote,
                narrow_footnote_gap=narrow_fn,
                inject_spine_shadows=spine_edges,
                inject_folio=inject_folio,
                folio_corner=str(("left", "right", "center")[int(rng.integers(0, 3))]),
                folio_gap=int(rng.integers(4, 10)),
                inject_side_note=inject_side_note,
                side_note_side=str(("left", "right")[int(rng.integers(0, 2))]),
                inject_floating_narration=inject_narration,
                inject_bubble=inject_bubble,
                bubble_outlined=bool(int(rng.integers(0, 2))),
                bubble_axis=1 if inject_footnote else int(rng.integers(0, 2)),
                bubble_inner_pad=int(rng.integers(14, 22)),
                inject_white_title=inject_white_title,
                white_title_bold=False,
                diagonal_gutter_w=int(rng.integers(24, 38)),
            )
        )
    return specs


# ---------------------------------------------------------------------------
# Layer 3: Combinatorial Multi-Hazard Fuzz Suites
# ---------------------------------------------------------------------------


def _build_multi_hazard_specs() -> list[FuzzPageSpec]:
    """Deterministic matrix of curated hard compositions + seeded random multi-hazard specs."""
    curated = [
        # 1. 3x2 (full-width top + 2x2 lower) + gutter dust + upper footnote over lower v-split + spine + folio + grain
        FuzzPageSpec(
            seed=101, layout="grid_3x2", width=960, height=1440, h_gap=24, v_gap=18,
            inject_dust=True, inject_footnote=True, inject_spine_shadows=("R", "T"),
            inject_folio=True, folio_corner="right", folio_gap=6, noise_profile="paper_grain",
        ),
        # 2. 2x2 (wide top + 2-col lower) + narrow 2px-gap footnote + dust + spine + yellowed vintage + folio + grain
        FuzzPageSpec(
            seed=102, layout="grid_2x2", width=940, height=1400, h_gap=18, v_gap=18,
            paper_tone=204, inject_dust=True, inject_footnote=True, narrow_footnote_gap=True,
            inject_spine_shadows=("L", "B"), inject_folio=True, folio_corner="left", folio_gap=7,
            noise_profile="paper_grain",
        ),
        # 3. 3x2 + upper footnote + lower OUTLINED vertical straddling bubble + dust + JPEG noise
        FuzzPageSpec(
            seed=103, layout="grid_3x2", width=980, height=1480, h_gap=24, v_gap=18,
            inject_dust=True, inject_footnote=True, inject_bubble=True, bubble_outlined=True,
            bubble_axis=1, noise_profile="jpeg_mild",
        ),
        # 4. 3x2 + upper footnote + lower BORDERLESS vertical straddling bubble + dust + spine shadow
        FuzzPageSpec(
            seed=104, layout="grid_3x2", width=980, height=1480, h_gap=24, v_gap=20,
            inject_dust=True, inject_footnote=True, inject_bubble=True, bubble_outlined=False,
            bubble_axis=1, bubble_inner_pad=20, inject_spine_shadows=("L", "R"), noise_profile="paper_grain",
        ),
        # 5. 3x2 + BORDERLESS horizontal straddling bubble (with dust in same gutter!) + folio + spine shadow
        FuzzPageSpec(
            seed=105, layout="grid_3x2", width=960, height=1440, h_gap=20, v_gap=18,
            inject_dust=True, inject_bubble=True, bubble_outlined=False, bubble_axis=0,
            bubble_inner_pad=20, inject_folio=True, folio_corner="center", folio_gap=8,
            inject_spine_shadows=("R",),
        ),
        # 6. 4x2 standard grid + dust + folio + spine shadows + paper grain
        FuzzPageSpec(
            seed=106, layout="grid_4x2", width=920, height=1480, h_gap=16, v_gap=20,
            inject_dust=True, inject_spine_shadows=("L", "T"), inject_folio=True,
            folio_corner="right", folio_gap=5, noise_profile="paper_grain",
        ),
        # 7. 4x2 dual-column yonkoma + dust + folio + L/R spine shadows + grain
        FuzzPageSpec(
            seed=107, layout="yonkoma_4x2", width=960, height=1460, h_gap=16, v_gap=72,
            inject_dust=True, inject_spine_shadows=("L", "R"), inject_folio=True,
            folio_corner="left", folio_gap=6, noise_profile="paper_grain",
        ),
        # 8. Staggered tiers + floating small narration (<1.8%) + dust + spine shadow + folio + grain
        FuzzPageSpec(
            seed=108, layout="staggered", width=960, height=1440, h_gap=24, v_gap=20,
            inject_dust=True, inject_floating_narration=True, inject_spine_shadows=("R",),
            inject_folio=True, folio_corner="right", folio_gap=7, noise_profile="paper_grain",
        ),
        # 9. Staggered tiers + floating narration + outlined straddling bubble on bottom v-gutter + JPEG
        FuzzPageSpec(
            seed=109, layout="staggered", width=960, height=1440, h_gap=24, v_gap=20,
            inject_dust=True, inject_floating_narration=True, inject_bubble=True,
            bubble_outlined=True, bubble_axis=1, noise_profile="jpeg_mild",
        ),
        # 10. 3x2 + vertical side-margin translator note on left + dust + spine shadow + grain
        FuzzPageSpec(
            seed=110, layout="grid_3x2", width=1020, height=1500, h_gap=22, v_gap=18,
            inject_dust=True, inject_side_note=True, side_note_side="left",
            inject_spine_shadows=("R",), noise_profile="paper_grain",
        ),
        # 11. 2x2 + vertical side-margin translator note on right + dust + JPEG
        FuzzPageSpec(
            seed=111, layout="grid_2x2", width=1020, height=1460, h_gap=22, v_gap=18,
            inject_dust=True, inject_side_note=True, side_note_side="right",
            noise_profile="jpeg_mild",
        ),
        # 12. Black-gutter with white outer margins + lifted black + spine shadows
        FuzzPageSpec(
            seed=112, layout="black_gutter_white_margin", width=960, height=1480,
            inject_spine_shadows=("L", "R"), noise_profile="lifted_black",
        ),
        # 13. Black-gutter with white margins + BOLD white-on-black chapter title straddling narrow v-gutter
        FuzzPageSpec(
            seed=113, layout="black_gutter_white_margin", width=1020, height=1520,
            inject_white_title=True, white_title_bold=True, noise_profile="lifted_black",
        ),
        # 14. 2-column black-gutter with dark hair sliver + lifted black + solid-black corner folio
        FuzzPageSpec(
            seed=114, layout="black_gutter_2col_hair", width=940, height=1360,
            inject_folio=True, folio_corner="left", folio_gap=8, noise_profile="lifted_black",
        ),
        # 15. Gray-gutter flashback + dust + paper grain
        FuzzPageSpec(
            seed=115, layout="gray_gutter", width=920, height=1380, h_gap=24, v_gap=20,
            inject_dust=True, noise_profile="paper_grain",
        ),
        # 16. Gray-gutter flashback + straddling bubble + dust + JPEG
        FuzzPageSpec(
            seed=116, layout="gray_gutter", width=940, height=1400, h_gap=24, v_gap=20,
            inject_dust=True, inject_bubble=True, bubble_outlined=True, bubble_axis=1,
            noise_profile="jpeg_mild",
        ),
        # 17. Diagonal white split + paper grain + spine shadows (exercises trim_margins -> infer_canvas_bg!)
        FuzzPageSpec(
            seed=117, layout="diagonal_white", width=820, height=1240,
            inject_spine_shadows=("L", "R"), noise_profile="paper_grain", diagonal_gutter_w=28,
        ),
        # 18. Diagonal black split (moderate gutter) + lifted black
        FuzzPageSpec(
            seed=118, layout="diagonal_black", width=820, height=1240,
            noise_profile="lifted_black", diagonal_gutter_w=28,
        ),
        # 19. Diagonal black split (wide 56px gutter)
        FuzzPageSpec(
            seed=119, layout="diagonal_black", width=820, height=1240,
            noise_profile="clean", diagonal_gutter_w=56,
        ),
        # 20. Full-bleed left + inset right corner + close-set folio (5px) + R spine shadow + yellowed + grain
        FuzzPageSpec(
            seed=120, layout="full_bleed_left_inset_right", width=1020, height=1520,
            paper_tone=206, inject_dust=True, inject_spine_shadows=("R",),
            inject_folio=True, folio_corner="right", folio_gap=5, noise_profile="paper_grain",
        ),
        # 21. Adversarial combo: narrow 2px-gap footnote gutter + vertical side-margin note with aligned 2px char gap!
        FuzzPageSpec(
            seed=121, layout="grid_2x2", width=1000, height=1460, h_gap=18, v_gap=18,
            inject_footnote=True, narrow_footnote_gap=True,
            inject_side_note=True, side_note_side="left", align_side_note_to_footnote=True,
            noise_profile="clean",
        ),
    ]
    return curated + _generate_seeded_random_specs(master_seed=202699, count=10)


@pytest.mark.parametrize("spec", _build_multi_hazard_specs(), ids=lambda s: f"s{s.seed}_{s.layout}")
def test_fuzz_combinatorial_multi_hazard_pages(spec: FuzzPageSpec) -> None:
    """Verify strict invariants across simultaneously composed multi-hazard manga pages."""
    page = synthesize_page(spec)
    im = page.image
    W, H = im.size
    arr = np.asarray(im, dtype=np.uint8)
    rtl = (spec.seed % 2) == 0
    ctx = f"seed={spec.seed},layout={spec.layout},rtl={rtl}"

    # 1) Raw detect_panels / detect_panel_regions must NEVER crash, emit warnings, or violate box invariants
    with strict_numeric_context(f"{ctx}:raw_detect"):
        raw_boxes, raw_bg = detect_panels(im, rtl=rtl)
        raw_regions, raw_r_bg = detect_panel_regions(im, rtl=rtl, diagonal_panels=True)

    assert_valid_boxes(raw_boxes, raw_bg, W, H, f"{ctx}:raw_detect_panels")
    assert_valid_regions(raw_regions, raw_r_bg, W, H, f"{ctx}:raw_detect_panel_regions")

    # 2) Preprocessed pipeline (prune_page_numbers -> trim_margins -> normalize_levels) for scans with
    # folios, detached spine shadows, yellowed paper, or lifted black — mirrors real encode_image_to_canvases!
    needs_preproc = (
        spec.inject_folio
        or bool(spec.inject_spine_shadows)
        or spec.paper_tone < 230
        or spec.noise_profile == "lifted_black"
    )
    if needs_preproc:
        with strict_numeric_context(f"{ctx}:preproc"):
            prep_im = normalize_levels(trim_margins(prune_page_numbers(im), pad=2))
            pW, pH = prep_im.size
            prep_boxes, prep_bg = detect_panels(prep_im, rtl=rtl)
            prep_regions, prep_r_bg = detect_panel_regions(prep_im, rtl=rtl, diagonal_panels=True)
        assert_valid_boxes(prep_boxes, prep_bg, pW, pH, f"{ctx}:prep_detect_panels")
        assert_valid_regions(prep_regions, prep_r_bg, pW, pH, f"{ctx}:prep_detect_panel_regions")
    else:
        prep_im, pW, pH = im, W, H
        prep_boxes, prep_bg = raw_boxes, raw_bg
        prep_regions, prep_r_bg = raw_regions, raw_r_bg

    # Check expected canvas bg polarity & splits on preprocessed page
    if spec.layout == "diagonal_white":
        assert prep_bg == 255, f"[{ctx}] Trimmed diagonal white page misclassified as bg={prep_bg}!"
        assert len(prep_regions) == 2, f"[{ctx}] Trimmed diagonal white split failed: {prep_regions}"
    elif spec.layout == "diagonal_black":
        assert prep_bg == 0, f"[{ctx}] Trimmed diagonal black page misclassified as bg={prep_bg}!"
        assert len(prep_regions) == 2, f"[{ctx}] Trimmed diagonal black split failed: {prep_regions}"
    elif not needs_preproc:
        assert raw_bg == page.expected_bg, f"[{ctx}] Expected bg={page.expected_bg}, got {raw_bg}"

    # Verify injected folio was cleanly pruned without harming protected art!
    if page.folio_rect is not None and spec.layout != "black_gutter_2col_hair":
        pruned_only = np.asarray(prune_page_numbers(im), dtype=np.uint8)
        fx0, fy0, fx1, fy1 = page.folio_rect
        patch_f = pruned_only[fy0:fy1, fx0:fx1]
        if page.folio_bg >= 128:
            assert int((patch_f < page.folio_bg - 35).sum()) == 0, f"[{ctx}] Injected folio {page.folio_rect} survived pruning!"
        else:
            assert int((patch_f > page.folio_bg + 55).sum()) == 0, f"[{ctx}] Dark-bg folio {page.folio_rect} survived pruning!"
    if page.protected_art_rect is not None:
        pruned_only = np.asarray(prune_page_numbers(im), dtype=np.uint8)
        ax0, ay0, ax1, ay1 = page.protected_art_rect
        assert np.array_equal(arr[ay0:ay1, ax0:ax1], pruned_only[ay0:ay1, ax0:ax1]), (
            f"[{ctx}] prune_page_numbers damaged protected art {page.protected_art_rect}!"
        )
    if page.max_expected_panels is not None:
        assert len(prep_boxes) <= page.max_expected_panels, (
            f"[{ctx}] Over-split: {len(prep_boxes)} > max_expected={page.max_expected_panels}"
        )

    # 3) Floating narration zero-dropped-ink invariant
    if page.narration_rect is not None:
        assert_zero_dropped_ink(arr, raw_boxes, page.narration_rect, dark_on_light=True, ctx=f"{ctx}:narration")
        assert_zero_dropped_ink(
            arr, [list(r.box) for r in raw_regions], page.narration_rect, dark_on_light=True, ctx=f"{ctx}:narration_reg"
        )

    # 4) Upper-panel gutter footnote ownership & non-chopping invariant (when paper is white and no side-note blocks)
    if page.footnote_rect is not None and page.side_note_rect is None and spec.paper_tone >= 230:
        assert_footnote_owned_by_upper(
            arr, raw_boxes, page.footnote_rect, page.footnote_upper_y0, page.footnote_lower_y1, ctx=ctx
        )

    # 5) Straddling speech bubble non-slicing & zero-dropped-ink invariant
    if page.bubble_rect is not None and spec.paper_tone >= 230:
        assert_rect_not_sliced(raw_boxes, page.bubble_rect, f"{ctx}:bubble", axis=page.bubble_axis)
        assert_rect_not_sliced(
            [list(r.box) for r in raw_regions], page.bubble_rect, f"{ctx}:bubble_reg", axis=page.bubble_axis
        )
        assert_zero_dropped_ink(arr, raw_boxes, page.bubble_rect, dark_on_light=True, ctx=f"{ctx}:bubble_cov")

    # 6) Vertical side-margin note non-slicing invariant
    if page.side_note_rect is not None and spec.paper_tone >= 230:
        assert_rect_not_sliced(raw_boxes, page.side_note_rect, f"{ctx}:side_note", axis=0)
        assert_rect_not_sliced(
            [list(r.box) for r in raw_regions], page.side_note_rect, f"{ctx}:side_note_reg", axis=0
        )

    # 7) White-on-black chapter title non-slicing invariant
    if page.white_title_rect is not None:
        assert_rect_not_sliced(raw_boxes, page.white_title_rect, f"{ctx}:white_title", axis=1)
        assert_zero_dropped_ink(arr, raw_boxes, page.white_title_rect, dark_on_light=False, ctx=f"{ctx}:white_title_cov")

    # 8) Black-gutter 2-column dark-hair sliver protection
    if spec.layout == "black_gutter_2col_hair":
        assert prep_bg == 0, f"[{ctx}] Trimmed black-gutter 2-col flipped to bg={prep_bg}!"
        assert len(prep_boxes) == 2, f"[{ctx}] Black hair sliver split into {len(prep_boxes)} boxes: {prep_boxes}"

    # 9) Yonkoma column-first reading order invariant (after folio prune + spine trim!)
    if spec.layout == "yonkoma_4x2":
        assert len(prep_boxes) == 8, f"[{ctx}] Yonkoma split into {len(prep_boxes)} boxes: {prep_boxes}"
        mid_x = pW // 2
        if rtl:
            assert all(b[0] >= mid_x - 30 for b in prep_boxes[:4]), f"[{ctx}] RTL yonkoma zig-zagged: {prep_boxes}"
            assert all(b[2] <= mid_x + 30 for b in prep_boxes[4:]), f"[{ctx}] RTL yonkoma left col wrong: {prep_boxes}"
        else:
            assert all(b[2] <= mid_x + 30 for b in prep_boxes[:4]), f"[{ctx}] LTR yonkoma zig-zagged: {prep_boxes}"
            assert all(b[0] >= mid_x - 30 for b in prep_boxes[4:]), f"[{ctx}] LTR yonkoma right col wrong: {prep_boxes}"

    # 10) Dust-inside-bordered-gutters immunity (after preprocessing removes spine shadows & folios)
    if (
        spec.inject_dust
        and spec.layout in ("grid_2x2", "grid_3x2", "grid_4x2", "gray_gutter")
        and not spec.inject_bubble
        and not spec.inject_side_note
        and spec.noise_profile in ("clean", "paper_grain")
    ):
        assert len(prep_boxes) >= page.min_expected_panels, (
            f"[{ctx}] Dust inside bordered gutters suppressed split: got {len(prep_boxes)} < {page.min_expected_panels}; boxes={prep_boxes}"
        )


def test_fuzz_footnote_ownership_and_dust_sweep() -> None:
    """Fuzz single-line gutter footnotes across widths, gaps (incl. 2px narrow), dust specks, and noise."""
    rng = np.random.default_rng(202601)
    for trial in range(16):
        W = int(rng.integers(880, 1120))
        H = int(rng.integers(1360, 1680))
        narrow = (trial % 3) == 0
        top_gap = 2 if narrow else int(rng.integers(3, 7))
        bot_gap = 2 if narrow else int(rng.integers(3, 7))
        fn_h = int(rng.integers(10, 15))
        h_gap = top_gap + fn_h + bot_gap
        v_gap = int(rng.integers(14, 24))
        mx, my = 32, 32

        im = Image.new("L", (W, H), 255)
        dr = ImageDraw.Draw(im)

        upper_y1 = int(rng.integers(int(0.38 * H), int(0.48 * H)))
        lower_y0 = upper_y1 + h_gap
        lower_y1 = H - my

        # Upper row: either 1 full-width panel OR staggered 2 panels split far from lower split
        n_lower_cols = 3 if (trial % 4 == 3) else 2
        col_w = (W - 2 * mx - (n_lower_cols - 1) * v_gap) // n_lower_cols
        split_xs: list[int] = []
        for c in range(n_lower_cols):
            cx0 = mx + c * (col_w + v_gap)
            cx1 = cx0 + col_w
            _draw_panel_art(dr, rng, cx0, lower_y0, cx1, lower_y1, fill=175 - c * 8, border_tone=10, border_w=5)
            if c + 1 < n_lower_cols:
                split_xs.append(cx1 + v_gap // 2)

        anchor_x = split_xs[0]
        if trial % 2 == 0 or n_lower_cols == 2:
            # Single wide upper panel spanning directly above the lower row's vertical split!
            _draw_panel_art(dr, rng, mx, my, W - mx, upper_y1, fill=190, border_tone=10, border_w=5)
            fn_min_x, fn_max_x = mx + 20, W - mx - 20
        else:
            # Staggered upper row: left panel spans 72% W (covering lower split_xs[0] at 33% W!),
            # right panel covers 72%..100% W -> footnote stays cleanly under upper-left panel!
            up_split = int(mx + 0.72 * (W - 2 * mx))
            _draw_panel_art(dr, rng, mx, my, up_split, upper_y1, fill=192, border_tone=10, border_w=5)
            _draw_panel_art(dr, rng, up_split + v_gap, my, W - mx, upper_y1, fill=182, border_tone=10, border_w=5)
            fn_min_x, fn_max_x = mx + 20, up_split - 20

        fn_w = int(rng.integers(95, min(230, fn_max_x - fn_min_x - 10)))
        fn_x0 = max(fn_min_x, min(fn_max_x - fn_w, anchor_x - fn_w // 2))
        fn_x1 = fn_x0 + fn_w
        fn_y0 = upper_y1 + top_gap
        fn_y1 = fn_y0 + fn_h
        _draw_compact_glyph_line(dr, fn_x0, fn_y0, fn_x1, fn_y1, fg=12, pitch=10, stroke_w=5)

        # Simultaneous 1-2px dust specks in the horizontal gutter & inside lower vertical gutter
        if trial % 2 == 1:
            dust_x = mx + 25 if fn_x0 > mx + 70 else W - mx - 25
            dr.rectangle([dust_x, upper_y1 + 1, dust_x + 1, upper_y1 + 2], fill=20)
            dr.rectangle([split_xs[0], (lower_y0 + lower_y1) // 2, split_xs[0] + 1, (lower_y0 + lower_y1) // 2 + 1], fill=20)

        profile = ("clean", "paper_grain", "jpeg_mild")[trial % 3]
        im = _apply_noise_profile(im, rng, profile)
        arr = np.asarray(im, dtype=np.uint8)
        ctx = f"footnote_trial={trial},narrow={narrow},gaps=({top_gap},{bot_gap}),fn_w={fn_w},profile={profile}"

        with strict_numeric_context(ctx):
            boxes, bg = detect_panels(im, rtl=(trial % 2 == 0))

        assert_valid_boxes(boxes, bg, W, H, ctx)
        assert len(boxes) >= 1 + n_lower_cols, f"[{ctx}] Gutter failed to split cleanly: {boxes}"
        assert_footnote_owned_by_upper(arr, boxes, (fn_x0, fn_y0, fn_x1, fn_y1), my, lower_y1, ctx)


def _run_straddling_bubble_sweep(
    seed: int, *, outlined: bool, inner_pad: int, add_gutter_dust: bool, n_trials: int = 6
) -> None:
    rng = np.random.default_rng(seed)
    for trial in range(n_trials):
        W = int(rng.integers(900, 1120))
        H = int(rng.integers(1340, 1580))
        axis = trial % 2
        gap = int(rng.integers(14, 24))
        mx, my = 36, 36

        im = Image.new("L", (W, H), 255)
        dr = ImageDraw.Draw(im)

        if axis == 0:
            gy0 = H // 2 - gap // 2
            gy1 = gy0 + gap
            _draw_panel_art(dr, rng, mx, my, W - mx, gy0, fill=190, border_tone=10, border_w=5)
            _draw_panel_art(dr, rng, mx, gy1, W - mx, H - my, fill=178, border_tone=10, border_w=5)
            bw = int(rng.integers(200, 290))
            bx0 = int(rng.integers(mx + 80, W - mx - bw - 80))
            bubble = (bx0, gy0 - 70, bx0 + bw, gy1 + 70)
            _draw_straddling_speech_bubble(
                dr, bubble, axis=0, gutter_start=gy0, gutter_end=gy1, outlined=outlined, inner_pad=inner_pad
            )
            if add_gutter_dust:
                dx = mx + 24 if bx0 > mx + 100 else W - mx - 24
                dr.rectangle([dx, (gy0 + gy1) // 2, dx + 1, (gy0 + gy1) // 2 + 1], fill=18)
        else:
            gx0 = W // 2 - gap // 2
            gx1 = gx0 + gap
            _draw_panel_art(dr, rng, mx, my, gx0, H - my, fill=190, border_tone=10, border_w=5)
            _draw_panel_art(dr, rng, gx1, my, W - mx, H - my, fill=178, border_tone=10, border_w=5)
            bh = int(rng.integers(240, 420))
            by0 = int(rng.integers(my + 80, H - my - bh - 80))
            bubble = (gx0 - 72, by0, gx1 + 72, by0 + bh)
            _draw_straddling_speech_bubble(
                dr, bubble, axis=1, gutter_start=gx0, gutter_end=gx1, outlined=outlined, inner_pad=inner_pad
            )
            if add_gutter_dust:
                dy = my + 30 if by0 > my + 100 else H - my - 30
                dr.rectangle([(gx0 + gx1) // 2, dy, (gx0 + gx1) // 2 + 1, dy + 1], fill=18)

        profile = ("clean", "paper_grain", "jpeg_mild")[trial % 3]
        im = _apply_noise_profile(im, rng, profile)
        arr = np.asarray(im, dtype=np.uint8)
        ctx = (
            f"bubble_seed={seed},trial={trial},axis={axis},outlined={outlined},"
            f"pad={inner_pad},dust={add_gutter_dust},profile={profile}"
        )

        with strict_numeric_context(ctx):
            boxes, bg = detect_panels(im, rtl=(trial % 2 == 0))
            regs, r_bg = detect_panel_regions(im, rtl=(trial % 2 == 0), diagonal_panels=True)

        assert_valid_boxes(boxes, bg, W, H, ctx)
        assert_valid_regions(regs, r_bg, W, H, ctx)
        assert_rect_not_sliced(boxes, bubble, ctx, axis=axis)
        assert_rect_not_sliced([list(r.box) for r in regs], bubble, f"{ctx}:reg", axis=axis)
        assert_zero_dropped_ink(arr, boxes, bubble, dark_on_light=True, ctx=ctx)


def test_fuzz_outlined_bubbles_never_sliced() -> None:
    """Outlined straddling speech bubbles across H/V gutters + simultaneous gutter dust + grain/JPEG."""
    _run_straddling_bubble_sweep(202602, outlined=True, inner_pad=14, add_gutter_dust=True, n_trials=6)


def test_fuzz_borderless_bubble_tight_margin_never_sliced() -> None:
    """Borderless straddling bubbles with realistic 12px inner margin (ZERO dust) must NEVER be sliced."""
    _run_straddling_bubble_sweep(202612, outlined=False, inner_pad=12, add_gutter_dust=False, n_trials=4)


def test_fuzz_borderless_bubble_with_gutter_dust_never_sliced() -> None:
    """Borderless straddling bubbles (generous 22px margin) + a stray 2x2 gutter dust speck must NEVER be sliced."""
    _run_straddling_bubble_sweep(202622, outlined=False, inner_pad=22, add_gutter_dust=True, n_trials=4)


def test_fuzz_vertical_sidenote_never_sliced() -> None:
    """Vertical 2-line side-margin translator notes on L/R margins crossing horizontal gutters + AA fringe."""
    rng = np.random.default_rng(202632)
    for trial in range(6):
        W, H = 1040, 1520
        side = "left" if trial % 2 == 0 else "right"
        h_gap = int(rng.integers(16, 28))
        mx_l = 64 if side == "left" else 30
        mx_r = 64 if side == "right" else 30
        gy0 = H // 2 - h_gap // 2
        gy1 = gy0 + h_gap

        im = Image.new("L", (W, H), 255)
        dr = ImageDraw.Draw(im)
        _draw_panel_art(dr, rng, mx_l, 28, W - mx_r, gy0, fill=186, border_tone=10, border_w=5)
        _draw_panel_art(dr, rng, mx_l, gy1, W - mx_r, H - 28, fill=174, border_tone=10, border_w=5)

        sx0 = 8 if side == "left" else (W - 44)
        note_rect = _draw_vertical_side_note(dr, sx0, gy0 - 200, gy1 + 200, fg=14)
        arr = np.asarray(im, dtype=np.uint8).copy()
        arr[gy0 + 1, mx_l : W - mx_r : 6] = 160
        im = _apply_noise_profile(Image.fromarray(arr, mode="L"), rng, ("clean", "paper_grain", "jpeg_mild")[trial % 3])
        ctx = f"sidenote_trial={trial},side={side},gap={h_gap}"

        with strict_numeric_context(ctx):
            boxes, bg = detect_panels(im, rtl=True)
        assert_valid_boxes(boxes, bg, W, H, ctx)
        assert_rect_not_sliced(boxes, note_rect, ctx, axis=0)


@pytest.mark.parametrize("bold", [False, True], ids=["standard_stroke", "bold_display"])
def test_fuzz_white_on_black_title_never_sliced(bold: bool) -> None:
    """White-on-black chapter titles straddling narrow vertical black gutters (6..12px) must NEVER be sliced."""
    rng = np.random.default_rng(202642 if not bold else 202643)
    for trial in range(4):
        W, H = 1040, 1540
        vg = int(rng.integers(6, 13))
        bg_lift = int(rng.integers(0, 16))
        arr = np.full((H, W), bg_lift, dtype=np.uint8)
        im = Image.fromarray(arr, mode="L")
        dr = ImageDraw.Draw(im)
        mid_x = W // 2
        lx1 = mid_x - vg // 2
        rx0 = lx1 + vg
        dr.rectangle([40, 28, W - 40, 760], fill=200)
        dr.rectangle([40, 792, lx1, 1410], fill=188)
        dr.rectangle([rx0, 792, W - 40, 1410], fill=182)
        ty0 = 1440
        th = int(rng.integers(18, 30))
        tx0 = lx1 - int(rng.integers(60, 100))
        tx1 = rx0 + int(rng.integers(60, 100))
        stroke_dx = 4 if bold else 3
        bar_dx = 6 if bold else 5
        for x in list(range(tx0, lx1 - 4, 8)) + list(range(rx0 + 1, tx1 - 4, 8)):
            dr.rectangle([x, ty0, x + stroke_dx, ty0 + th], fill=248)
            dr.rectangle([x, ty0 + th // 3, x + bar_dx, ty0 + th // 3 + 3], fill=248)
        title_rect = (tx0, ty0, tx1, ty0 + th)
        ctx = f"white_title_trial={trial},vg={vg},bg_lift={bg_lift},bold={bold}"

        with strict_numeric_context(ctx):
            boxes, bg = detect_panels(im, rtl=(trial % 2 == 0))
        assert_valid_boxes(boxes, bg, W, H, ctx)
        assert bg == 0, f"[{ctx}] Expected bg=0, got {bg}"
        assert len(boxes) == 2, f"[{ctx}] Expected 2 panels (top split, bottom intact), got {len(boxes)}: {boxes}"
        assert_rect_not_sliced(boxes, title_rect, ctx, axis=1)
        assert_zero_dropped_ink(np.asarray(im, dtype=np.uint8), boxes, title_rect, dark_on_light=False, ctx=ctx)


def test_fuzz_floating_narration_zero_dropped_ink() -> None:
    """Small floating narration boxes (< 1.8% area) in gutters MUST retain 100% of ink (0px dropped)."""
    rng = np.random.default_rng(202603)
    for trial in range(12):
        W = int(rng.integers(900, 1080))
        H = int(rng.integers(1360, 1560))
        im = Image.new("L", (W, H), 255)
        dr = ImageDraw.Draw(im)
        mx, my = 28, 28

        split_x = int(W * rng.uniform(0.62, 0.72))
        _draw_panel_art(dr, rng, mx, my, split_x, int(0.24 * H), fill=180, border_tone=10, border_w=5)
        _draw_panel_art(dr, rng, split_x + 26, my, W - mx, int(0.56 * H), fill=165, border_tone=10, border_w=5)
        _draw_panel_art(dr, rng, mx, int(0.38 * H), split_x, int(0.56 * H), fill=175, border_tone=10, border_w=5)
        _draw_panel_art(dr, rng, mx, int(0.59 * H), W - mx, H - my, fill=160, border_tone=10, border_w=5)

        pocket_y0 = int(0.24 * H) + 18
        pocket_y1 = int(0.38 * H) - 18
        nw = int(rng.integers(110, 190))
        nh = min(pocket_y1 - pocket_y0 - 8, int(rng.integers(48, 88)))
        assert (nw * nh) / float(W * H) < 0.018
        nx0 = int(rng.integers(mx + 30, max(mx + 31, split_x - nw - 30)))
        ny0 = pocket_y0 + (pocket_y1 - pocket_y0 - nh) // 2
        nar_rect = (nx0, ny0, nx0 + nw, ny0 + nh)
        _draw_floating_narration(dr, nar_rect, bordered=(trial % 2 == 0))

        dr.rectangle([split_x + 12, int(0.12 * H), split_x + 13, int(0.12 * H) + 1], fill=18)
        profile = ("clean", "paper_grain", "jpeg_mild")[trial % 3]
        im = _apply_noise_profile(im, rng, profile)
        arr = np.asarray(im, dtype=np.uint8)
        ctx = f"narration_trial={trial},size=({nw}x{nh}),bordered={trial % 2 == 0},profile={profile}"

        with strict_numeric_context(ctx):
            boxes, bg = detect_panels(im, rtl=(trial % 2 == 0))
            regs, r_bg = detect_panel_regions(im, rtl=(trial % 2 == 0), diagonal_panels=True)

        assert_valid_boxes(boxes, bg, W, H, ctx)
        assert_valid_regions(regs, r_bg, W, H, ctx)
        assert len(boxes) >= 3, f"[{ctx}] Expected >=3 panels (non-vacuous), got {len(boxes)}: {boxes}"
        assert_zero_dropped_ink(arr, boxes, nar_rect, dark_on_light=True, ctx=ctx)
        assert_zero_dropped_ink(arr, [list(r.box) for r in regs], nar_rect, dark_on_light=True, ctx=f"{ctx}:reg")


def test_fuzz_folio_pruning_recall() -> None:
    """Fuzz close-set folio recall (exact 4-10px moat) across white, yellowed, black, and mixed-bleed margins."""
    rng = np.random.default_rng(202604)
    bg_modes = ("white", "yellowed", "black", "full_bleed_mixed")
    for trial in range(16):
        mode = bg_modes[trial % len(bg_modes)]
        W = int(rng.integers(860, 1180))
        H = int(rng.integers(1320, 1680))
        gap = int(rng.integers(4, 11))

        if mode == "white":
            bg_val = int(rng.integers(248, 256))
            ink_val = 12
        elif mode == "yellowed":
            bg_val = int(rng.integers(178, 222))
            ink_val = 18
        elif mode == "black":
            bg_val = int(rng.integers(0, 14))
            ink_val = 242
        else:
            bg_val = int(rng.integers(246, 256))
            ink_val = 12

        im = Image.new("L", (W, H), bg_val)
        dr = ImageDraw.Draw(im)
        mx, my = 56, 60

        if mode == "full_bleed_mixed":
            split_x = int(0.47 * W)
            dr.rectangle([mx, 0, split_x, H - 1], fill=165, outline=10, width=5)
            bot_y = H - int(round(0.08 * H))
            dr.rectangle([split_x + 26, my, W - mx, bot_y], fill=178, outline=10, width=5)
            fx = W - mx - 38
            art_rect = (split_x + 26, my, W - mx, bot_y)
        else:
            bot_y = H - int(rng.integers(85, 130))
            panel_fill = 210 if mode == "black" else max(110, bg_val - 75)
            dr.rectangle([mx, my, W - mx, bot_y], fill=panel_fill, outline=ink_val, width=5)
            dr.line([mx + 20, my + 20, W - mx - 20, bot_y - 20], fill=(40 if mode == "black" else 220), width=4)
            corner = ("left", "right", "center")[trial % 3]
            if corner == "left":
                fx = mx + int(rng.integers(8, 42))
            elif corner == "right":
                fx = W - mx - 22 - int(rng.integers(8, 42))
            else:
                fx = W // 2 - 10
            art_rect = (mx, my, W - mx, bot_y)

        fy = bot_y + 1 + gap
        folio_box = _draw_two_digit_folio(dr, fx, fy, fill=ink_val, h=16, w=20)

        if trial % 2 == 0 and fy + 34 < H:
            dr.rectangle([fx + 8, fy + 28, fx + 9, fy + 29], fill=ink_val)

        if trial % 3 != 2:
            sh_w = int(rng.integers(1, 4))
            sh_y0 = int(0.15 * H)
            sh_y1 = int(0.65 * H)
            if trial % 2 == 0:
                dr.rectangle([W - sh_w, sh_y0, W - 1, sh_y1], fill=ink_val)
            else:
                dr.rectangle([0, sh_y0, sh_w - 1, sh_y1], fill=ink_val)

        if trial % 4 == 1:
            im = _apply_noise_profile(im, rng, "paper_grain")

        before = np.asarray(im, dtype=np.uint8)
        ctx = f"folio_recall_trial={trial},mode={mode},gap={gap},bg={bg_val}"

        with strict_numeric_context(ctx):
            pruned = prune_page_numbers(im)
        after = np.asarray(pruned, dtype=np.uint8)

        fx0, fy0, fx1, fy1 = folio_box
        patch_after = after[fy0:fy1, fx0:fx1]
        if mode == "black":
            assert int((patch_after > 45).sum()) == 0, f"[{ctx}] Dark-margin folio NOT erased: max={patch_after.max()}"
        else:
            assert int((patch_after < bg_val - 22).sum()) == 0, (
                f"[{ctx}] Light/vintage folio NOT erased: min={patch_after.min()} vs bg={bg_val}"
            )

        ax0, ay0, ax1, ay1 = art_rect
        assert np.array_equal(before[ay0:ay1, ax0:ax1], after[ay0:ay1, ax0:ax1]), (
            f"[{ctx}] prune_page_numbers damaged panel interior artwork!"
        )

        if mode not in ("full_bleed_mixed", "black"):
            with strict_numeric_context(f"{ctx}:trim"):
                trimmed = trim_margins(pruned, pad=2)
            expected_max_w = (W - 2 * mx) + 12
            assert trimmed.width <= expected_max_w, (
                f"[{ctx}] Detached spine shadow trapped empty margin: trimmed.width={trimmed.width} > {expected_max_w}"
            )


def test_fuzz_folio_pruning_full_bleed_with_bottom_spine_shadow() -> None:
    """Full-bleed left panel + inset right corner folio + detached 2px partial bottom spine shadow."""
    W, H = 1020, 1520
    im = Image.new("L", (W, H), 252)
    dr = ImageDraw.Draw(im)
    mx, my = 56, 60
    split_x = int(0.47 * W)
    dr.rectangle([mx, 0, split_x, H - 1], fill=165, outline=10, width=5)
    bot_y = H - int(round(0.08 * H))
    dr.rectangle([split_x + 26, my, W - mx, bot_y], fill=178, outline=10, width=5)
    fx, fy = W - mx - 38, bot_y + 1 + 8
    fx0, fy0, fx1, fy1 = _draw_two_digit_folio(dr, fx, fy, fill=12, h=16, w=20)
    # Detached partial 2px bottom scanner spine shadow under the inset right half
    dr.rectangle([int(0.55 * W), H - 2, int(0.95 * W), H - 1], fill=18)

    with strict_numeric_context("folio_full_bleed_bottom_spine"):
        pruned = prune_page_numbers(im)
    after = np.asarray(pruned, dtype=np.uint8)
    remaining = int((after[fy0:fy1, fx0:fx1] < 230).sum())
    assert remaining == 0, f"Detached bottom spine shadow opposite full-bleed panel blinded folio pruning ({remaining}px left)"


def test_fuzz_folio_pruning_precision_negative_controls() -> None:
    """Wide bottom footnotes, top headers, spaced credits, and borderless art must lose 0px."""
    rng = np.random.default_rng(20260402)
    for trial in range(12):
        W = int(rng.integers(880, 1140))
        H = int(rng.integers(1360, 1620))
        kind = ("wide_footnote", "top_header", "spaced_credits", "borderless_art")[trial % 4]
        bg_val = 255 if trial % 3 != 2 else 198
        im = Image.new("L", (W, H), bg_val)
        dr = ImageDraw.Draw(im)

        if kind == "wide_footnote":
            dr.rectangle([55, 60, W - 55, H - 110], fill=175, outline=12, width=5)
            _draw_compact_glyph_line(dr, W - 260, H - 102, W - 120, H - 86, fg=14, pitch=10, stroke_w=5)
        elif kind == "top_header":
            dr.rectangle([55, 130, W - 55, H - 55], fill=175, outline=12, width=5)
            _draw_two_digit_folio(dr, 80, 75, fill=12)
        elif kind == "spaced_credits":
            dr.rectangle([55, 60, W - 55, H - 120], fill=175, outline=12, width=5)
            dr.rectangle([W - 150, H - 96, W - 144, H - 80], fill=14)
            dr.rectangle([W - 128, H - 96, W - 122, H - 80], fill=14)
        else:
            dr.ellipse([160, 100, W - 160, H - 180], fill=135, outline=20, width=4)
            _draw_two_digit_folio(dr, W - 120, H - 100, fill=14)

        if trial % 2 == 1:
            im = _apply_noise_profile(im, rng, "paper_grain")

        ctx = f"folio_precision_trial={trial},kind={kind},bg={bg_val}"
        with strict_numeric_context(ctx):
            pruned = prune_page_numbers(im)
        assert np.array_equal(np.asarray(im), np.asarray(pruned)), (
            f"[{ctx}] False-positive erasure on negative control ({kind})!"
        )


def test_fuzz_blank_page_precision_and_recall() -> None:
    """Verify strict blank-page recall (grain + spine shadows) vs precision (embossed/minimalist/stars/mid-gray)."""
    rng = np.random.default_rng(202605)

    for trial in range(16):
        W = int(rng.integers(500, 1200))
        H = int(rng.integers(700, 1600))
        is_dark = (trial % 2) == 1
        base = int(rng.integers(2, 24)) if is_dark else int(rng.integers(205, 255))
        amp = int(rng.integers(1, 6))
        arr = np.clip(base + rng.integers(-amp, amp + 1, size=(H, W), dtype=np.int16), 0, 255).astype(np.uint8)

        shadow = 240 if is_dark else 20
        th = int(rng.integers(1, 5))
        if trial % 4 in (0, 1, 2):
            arr[:, -th:] = shadow
        if trial % 4 in (1, 2, 3):
            arr[:th, :] = shadow
        if trial % 3 == 0:
            arr[:, :th] = shadow
        if trial % 5 == 0:
            arr[-th:, :] = shadow
        if trial % 2 == 0:
            arr[H // 2 : H // 2 + 3, W // 2 : W // 2 + 3] = shadow

        ctx = f"blank_true_trial={trial},dark={is_dark},base={base},amp={amp}"
        with strict_numeric_context(ctx):
            assert is_blank_page(Image.fromarray(arr, mode="L")), f"[{ctx}] Missed blank scanned page!"

    for trial in range(16):
        W, H = 1000, 1450
        kind = ("embossed_logo", "minimalist_mark", "starry_sky", "mid_gray")[trial % 4]
        if kind == "embossed_logo":
            arr = np.full((H, W), 255, dtype=np.uint8)
            arr[540:760, 200:800] = int(rng.integers(212, 232))
        elif kind == "minimalist_mark":
            arr = np.full((H, W), int(rng.integers(235, 256)), dtype=np.uint8)
            arr[H // 2 : H // 2 + 16, W // 2 - 10 : W // 2 + 10] = 15
        elif kind == "starry_sky":
            arr = np.full((H, W), int(rng.integers(2, 10)), dtype=np.uint8)
            arr[260:340, 320:680] = int(rng.integers(36, 55))
        else:
            base = int(rng.integers(75, 165))
            arr = np.clip(base + rng.integers(-2, 3, size=(H, W), dtype=np.int16), 0, 255).astype(np.uint8)

        ctx = f"blank_false_trial={trial},kind={kind}"
        with strict_numeric_context(ctx):
            assert not is_blank_page(Image.fromarray(arr, mode="L")), (
                f"[{ctx}] False-positive blank detection on {kind}!"
            )


def _degenerate_cases() -> list[tuple[str, Image.Image]]:
    """Boundary dimensions, ultra-thin strips, solid fills, checkerboards, and 1200x2520 halftone cover."""
    rng = np.random.default_rng(202606)
    cases: list[tuple[str, Image.Image]] = []

    for w, h in ((1, 1), (7, 13), (16, 16), (64, 64), (120, 120), (300, 400)):
        cases.append((f"{w}x{h}_white", Image.new("L", (w, h), 255)))
        cases.append((f"{w}x{h}_black", Image.new("L", (w, h), 0)))
        cases.append((f"{w}x{h}_midgray", Image.new("L", (w, h), 128)))
        noise = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        cases.append((f"{w}x{h}_noise", Image.fromarray(noise, mode="L")))

    for w, h, val in (
        (1, 500, 128),
        (500, 1, 128),
        (1, 500, 255),
        (10, 1600, 140),
        (1600, 10, 140),
        (120, 1800, 180),
    ):
        cases.append((f"strip_{w}x{h}_v{val}", Image.new("L", (w, h), val)))

    for cell in (1, 2, 4, 8):
        W, H = 360, 480
        yy, xx = np.ogrid[:H, :W]
        chk = np.where(((xx // cell) ^ (yy // cell)) & 1, 255, 0).astype(np.uint8)
        cases.append((f"checker_{cell}px", Image.fromarray(chk, mode="L")))

    W, H = 1200, 2520
    yy, xx = np.ogrid[:H, :W]
    dots = (xx % 8 < 4) ^ (yy % 8 < 4)
    ht = np.where(dots, 150, 72).astype(np.uint8)
    for x in range(220, 980, 72):
        ht[1160:1310, x : x + 40] = 252
    cases.append(("1200x2520_halftone_cover", Image.fromarray(ht, mode="L")))

    return cases


@pytest.mark.parametrize("label,im", _degenerate_cases(), ids=lambda x: x if isinstance(x, str) else "")
def test_fuzz_degenerate_and_boundary_dimensions(label: str, im: Image.Image) -> None:
    """Every degenerate/boundary image MUST run through all pipeline stages with zero exceptions/warnings/NaNs."""
    W, H = im.size
    ctx = f"degen={label}({W}x{H})"

    with strict_numeric_context(ctx):
        _ = is_blank_page(im)
        pruned = prune_page_numbers(im)
        assert pruned.size == (W, H) and pruned.mode == "L"
        trimmed = trim_margins(pruned, pad=2)
        assert trimmed.width >= 1 and trimmed.height >= 1 and trimmed.mode == "L"
        normed = normalize_levels(trimmed)
        assert normed.size == trimmed.size and normed.mode == "L"
        ang = estimate_skew_angle(normed)
        assert math.isfinite(ang)

        boxes, bg = detect_panels(im, rtl=True)
        assert_valid_boxes(boxes, bg, W, H, f"{ctx}:detect_panels")

        regions, r_bg = detect_panel_regions(im, rtl=True, diagonal_panels=True, split_wide_panels=True)
        assert_valid_regions(regions, r_bg, W, H, f"{ctx}:detect_panel_regions")

        screens = pack_upright_dp(im, boxes, rtl=True)
        assert len(screens) >= 1
        for grp, scs, layout in screens:
            assert 1 <= len(grp) <= 4 and len(grp) == len(scs)
            assert layout in ("whole", "solo", "vstack", "hstack")
            assert all(math.isfinite(s) and s > 0.0 for s in scs)
            canvas = compose_screen(im, grp, scs, layout, rtl=True, bg=bg)
            assert canvas.mode == "L" and canvas.size == (552, 768)

        if W >= H:
            sp = split_spread_smart(im, rtl=True)
            assert 2 <= len(sp) <= 3 and all(p.width >= 1 and p.height == H for p in sp)
        halves = smart_split_landscape_halves(im, pad=2)
        assert len(halves) >= 1 and all(p.width >= 1 and p.height >= 1 for p in halves)

    if label == "1200x2520_halftone_cover":
        assert len(boxes) == 1, f"[{ctx}] Halftone cover falsely split into {len(boxes)} boxes: {boxes}"
        assert len(regions) == 1, f"[{ctx}] Halftone cover regions falsely split: {regions}"


def test_fuzz_end_to_end_pipeline_and_packer_sanity() -> None:
    """End-to-end encode_image_to_canvases + pack_upright_dp sanity & determinism on multi-hazard pages."""
    selected_specs = [
        FuzzPageSpec(
            seed=301, layout="grid_3x2", width=960, height=1440, h_gap=24, v_gap=18,
            inject_dust=True, inject_footnote=True, inject_spine_shadows=("R", "T"),
            inject_folio=True, folio_corner="right", folio_gap=6, noise_profile="paper_grain",
        ),
        FuzzPageSpec(
            seed=302, layout="staggered", width=960, height=1440, h_gap=24, v_gap=20,
            inject_dust=True, inject_floating_narration=True, inject_bubble=True,
            bubble_outlined=True, bubble_axis=1, noise_profile="paper_grain",
        ),
        FuzzPageSpec(
            seed=303, layout="black_gutter_white_margin", width=960, height=1480,
            inject_white_title=True, white_title_bold=False, noise_profile="lifted_black",
        ),
        FuzzPageSpec(
            seed=304, layout="diagonal_white", width=820, height=1240,
            inject_spine_shadows=("L",), noise_profile="paper_grain",
        ),
        FuzzPageSpec(
            seed=305, layout="full_bleed_left_inset_right", width=1000, height=1500,
            paper_tone=202, inject_dust=True, inject_spine_shadows=("R",),
            inject_folio=True, folio_corner="right", folio_gap=5, noise_profile="jpeg_mild",
        ),
    ]

    for idx, spec in enumerate(selected_specs):
        page = synthesize_page(spec)
        raw_bytes = _fast_png_bytes(page.image)
        rtl = (idx % 2) == 0
        ctx = f"e2e_seed={spec.seed},layout={spec.layout},rtl={rtl}"

        cfg = EncoderConfig(
            width=552,
            height=768,
            rtl=rtl,
            layout_mode="smart_panels",
            auto_deskew=True,
            prune_page_numbers=True,
            skip_blank_pages=True,
            diagonal_panels=True,
            split_wide_panels=(idx % 2 == 1),
        )
        with strict_numeric_context(f"{ctx}:smart"):
            canvases_1 = encode_image_to_canvases(raw_bytes, cfg)
            canvases_2 = encode_image_to_canvases(raw_bytes, cfg)

        assert len(canvases_1) >= 1, f"[{ctx}] Non-blank multi-hazard page produced 0 canvases!"
        assert len(canvases_1) == len(canvases_2), f"[{ctx}] Non-deterministic canvas count!"
        for ci, (c1, c2) in enumerate(zip(canvases_1, canvases_2, strict=True)):
            assert c1.mode == "L" and c1.size == (cfg.width, cfg.height), (
                f"[{ctx}] Canvas #{ci} invalid size/mode: {c1.size}, {c1.mode}"
            )
            assert np.array_equal(np.asarray(c1), np.asarray(c2)), f"[{ctx}] Non-deterministic pixels on canvas #{ci}!"

        # White-paper diagonal split page must produce >= 2 canvases with white letterbox bg (NOT black bg=0!)
        if spec.layout == "diagonal_white":
            assert canvases_1[0].getpixel((0, 0)) == 255, (
                f"[{ctx}] White diagonal page rendered with dark letterbox pixel={canvases_1[0].getpixel((0, 0))}!"
            )

        if idx < 2:
            for lmode, exp_size in (("landscape_halves", (cfg.height, cfg.width)), ("whole", (cfg.width, cfg.height))):
                lcfg = cfg.with_overrides(layout_mode=lmode)
                with strict_numeric_context(f"{ctx}:{lmode}"):
                    lcanvases = encode_image_to_canvases(raw_bytes, lcfg)
                assert len(lcanvases) >= 1
                assert all(c.mode == "L" and c.size == exp_size for c in lcanvases)

        with strict_numeric_context(f"{ctx}:dp"):
            boxes, _ = detect_panels(page.image, rtl=rtl)
            screens = pack_upright_dp(page.image, boxes, rtl=rtl, target_w=cfg.width, target_h=cfg.height)
        assert len(screens) >= 1
        is_whole = len(screens) == 1 and screens[0][2] == "whole"
        if not is_whole:
            packed_boxes = [b for grp, _, _ in screens for b in grp]
            assert packed_boxes == boxes, f"[{ctx}] pack_upright_dp dropped or reordered panels!"
        for grp, scs, layout in screens:
            assert 1 <= len(grp) <= 4 and len(grp) == len(scs)
            assert layout in ("whole", "solo", "vstack", "hstack")
            assert all(math.isfinite(s) and s > 0.0 for s in scs)
