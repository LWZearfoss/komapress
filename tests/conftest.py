"""Procedural, 100% synthetic comic & manga test page generators (zero copyrighted artwork)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _draw_synthetic_text_block(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    fg: int = 10,
    bg: int = 252,
    lines: int = 3,
) -> None:
    """Draw high-frequency synthetic glyph-like strokes inside a bubble/caption rectangle."""
    draw.rectangle([x0, y0, x1, y1], fill=bg, outline=fg if bg > 128 else 235, width=3)
    w = max(8, x1 - x0 - 16)
    h = max(8, y1 - y0 - 16)
    row_h = max(6, h // max(1, lines))
    for r in range(lines):
        ry = y0 + 8 + r * row_h
        # Draw crisp vertical/horizontal mini-glyph bars spaced every 5px
        x = x0 + 10
        while x < x0 + w:
            draw.rectangle([x, ry, min(x1 - 6, x + 2), min(y1 - 6, ry + max(4, row_h - 4))], fill=fg)
            if (x // 5) % 2 == 0:
                draw.rectangle([x, ry, min(x1 - 6, x + 5), min(y1 - 6, ry + 2)], fill=fg)
            x += 6


def make_grid_page(
    rows: int = 3,
    cols: int = 2,
    width: int = 1000,
    height: int = 1450,
    margin: int = 40,
    h_gap: int = 26,
    v_gap: int = 16,
    gutter_tone: int = 255,
    panel_fill: int = 215,
    border_w: int = 5,
    border_tone: int = 10,
    add_text: bool = True,
) -> tuple[Image.Image, list[list[int]]]:
    """Generate a synthetic multi-panel page and return `(image, expected_boxes_row_major_ltr)`."""
    arr = np.full((height, width), gutter_tone, dtype=np.uint8)
    im = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(im)

    usable_w = width - 2 * margin - (cols - 1) * v_gap
    usable_h = height - 2 * margin - (rows - 1) * h_gap
    pw = usable_w // cols
    ph = usable_h // rows

    boxes: list[list[int]] = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            x0 = margin + c * (pw + v_gap)
            y0 = margin + r * (ph + h_gap)
            x1 = x0 + pw
            y1 = y0 + ph
            # Subtle distinct tone per panel so tests can track identity
            fill = max(90, min(235, panel_fill - (idx % 5) * 14))
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=fill, outline=border_tone, width=border_w)
            # Draw distinct diagonal art motif inside panel
            draw.line([x0 + 12, y0 + 12, x1 - 12, y1 - 12], fill=40, width=3)
            if add_text and pw >= 120 and ph >= 120:
                _draw_synthetic_text_block(draw, x0 + 18, y0 + 18, x0 + min(pw - 18, 120), y0 + min(ph - 18, 95))
            boxes.append([x0, y0, x1, y1])
            idx += 1
    return im, boxes


def make_yonkoma_page(width: int = 1000, height: int = 1480) -> tuple[Image.Image, list[list[int]], list[list[int]]]:
    """Generate a classic dual-column 4-koma page (4 stacked panels per column, wide center gutter).

    Returns `(image, right_col_top_to_bottom, left_col_top_to_bottom)`.
    """
    im = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(im)
    margin_x = 55
    margin_y = 50
    center_gap = 78  # Wide gap separating the two 4-koma strips
    row_gap = 18     # Narrower gap between panels within each strip
    col_w = (width - 2 * margin_x - center_gap) // 2
    row_h = (height - 2 * margin_y - 3 * row_gap) // 4

    left_boxes: list[list[int]] = []
    right_boxes: list[list[int]] = []
    for col_idx, x0 in enumerate([margin_x, margin_x + col_w + center_gap]):
        for r in range(4):
            y0 = margin_y + r * (row_h + row_gap)
            x1 = x0 + col_w
            y1 = y0 + row_h
            tone = 180 + (r * 8) - col_idx * 15
            draw.rectangle([x0, y0, x1 - 1, y1 - 1], fill=tone, outline=0, width=5)
            draw.rectangle([x0 + 25, y0 + 25, x0 + 95, y0 + 85], fill=250, outline=0, width=2)
            draw.line([x0 + 110, y0 + 30, x1 - 20, y1 - 20], fill=35, width=4)
            if col_idx == 0:
                left_boxes.append([x0, y0, x1, y1])
            else:
                right_boxes.append([x0, y0, x1, y1])
    return im, right_boxes, left_boxes


def make_bleeding_bubble_page() -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Two bordered side-by-side panels with a white speech bubble + dense text bridging the gutter."""
    im = Image.new("L", (1000, 1400), 255)
    draw = ImageDraw.Draw(im)
    # Top full-width establishing panel
    draw.rectangle([40, 40, 960, 560], fill=200, outline=0, width=6)
    draw.line([60, 60, 940, 540], fill=40, width=4)
    # Bottom two panels separated by vertical gutter x=490..510
    draw.rectangle([40, 600, 490, 1360], fill=185, outline=0, width=6)
    draw.rectangle([510, 600, 960, 1360], fill=175, outline=0, width=6)
    # Large white speech bubble with dense black text straddling x=420..580, y=820..1080!
    bubble = (420, 820, 580, 1080)
    _draw_synthetic_text_block(draw, *bubble, fg=10, bg=254, lines=6)
    return im, bubble


def make_dark_column_mixed_page() -> Image.Image:
    """Bordered left panel + tall solid-black right column containing 3 bright stacked panels."""
    arr = np.full((1400, 1000), 255, dtype=np.uint8)
    arr[40:1360, 40:540] = 220
    arr[40:46, 40:540] = 0
    arr[1354:1360, 40:540] = 0
    arr[40:1360, 40:46] = 0
    arr[40:1360, 534:540] = 0
    arr[40:1360, 580:960] = 0
    for y0, y1 in [(70, 440), (490, 860), (910, 1320)]:
        arr[y0:y1, 600:940] = 210
    return Image.fromarray(arr, mode="L")


def make_dark_striped_black_gutter_page() -> Image.Image:
    """Black-gutter flashback page with high-contrast vertical stripes touching the exact panel border."""
    arr = np.zeros((1400, 1000), dtype=np.uint8)
    for y0, y1 in [(60, 460), (500, 900), (940, 1340)]:
        arr[y0:y1, 60:940] = 210
        # High-frequency alternating black/white vertical stripes (2px wide) touching exact top & bottom
        # edges of the black gutter so bright-text cut veto must inspect strictly inside `in_cut`.
        for x in range(100, 900, 5):
            arr[y0:y1, x : x + 2] = 12
    return Image.fromarray(arr, mode="L")


def make_wide_face_bridge_page() -> Image.Image:
    """Two bordered panels bridged by a wide shaded foreground head/torso across the gutter."""
    arr = np.full((1400, 1000), 255, dtype=np.uint8)
    im = Image.fromarray(arr, mode="L")
    draw = ImageDraw.Draw(im)
    draw.rectangle([40, 40, 960, 680], fill=215, outline=0, width=6)
    draw.rectangle([40, 704, 960, 1360], fill=205, outline=0, width=6)
    # Wide shaded foreground character head spanning x=390..570 (180px wide) across y=560..840
    draw.ellipse([390, 560, 570, 840], fill=95, outline=15, width=6)
    return im


def make_sfx_gutter_page() -> Image.Image:
    """Two strongly bordered panels separated by a white gutter crossed only by a narrow SFX stroke."""
    im = Image.new("L", (1000, 1400), 255)
    draw = ImageDraw.Draw(im)
    draw.rectangle([40, 40, 960, 680], fill=210, outline=0, width=7)
    draw.rectangle([40, 710, 960, 1360], fill=195, outline=0, width=7)
    # Narrow SFX slash (22px wide, ~2.2% of page width) crossing the gutter
    draw.line([480, 640, 515, 750], fill=15, width=16)
    return im


def make_wavy_staggered_cluster_page() -> Image.Image:
    """4 bordered panels arranged in a pinwheel so NO straight full-width/height cut exists."""
    im = Image.new("L", (1000, 1400), 255)
    draw = ImageDraw.Draw(im)
    # Classic pinwheel / interlocking layout: no straight horizontal OR vertical line misses all 4 boxes!
    panels = [
        (40, 40, 620, 560),     # top-left wide
        (650, 40, 960, 860),    # right tall (blocks horizontal cut at y=580!)
        (40, 590, 350, 1360),   # left tall (blocks horizontal cut at y=880!)
        (380, 890, 960, 1360),  # bottom-right wide (blocks vertical cut at x=365 and x=635!)
    ]
    for idx, (x0, y0, x1, y1) in enumerate(panels):
        draw.rectangle([x0, y0, x1, y1], fill=150 + idx * 12, outline=0, width=6)
        draw.line([x0 + 20, y0 + 20, x1 - 20, y1 - 20], fill=30, width=4)
    return im


def make_borderless_organic_splash() -> Image.Image:
    """Two organic borderless curved silhouettes on pure white snow (zero straight borders)."""
    splash = np.full((1500, 1000), 255, dtype=np.uint8)
    yy, xx = np.ogrid[:1500, :1000]
    fig1 = ((xx - 260) / 140.0) ** 2 + ((yy - 850) / 360.0) ** 2 <= 1.0
    fig2 = ((xx - 740) / 140.0) ** 2 + ((yy - 650) / 360.0) ** 2 <= 1.0
    splash[fig1 | fig2] = 60
    return Image.fromarray(splash, mode="L")


def make_lifted_black_night_sky_page() -> Image.Image:
    """Night sky with lifted scanner haze (val=24..28) and crisp bright moon (val=238)."""
    rng = np.random.default_rng(123)
    arr = rng.integers(22, 30, size=(1400, 1000), dtype=np.uint8)
    yy, xx = np.ogrid[:1400, :1000]
    moon = (xx - 720) ** 2 + (yy - 280) ** 2 <= 90 ** 2
    arr[moon] = 238
    # Dark hillside silhouette at bottom
    arr[1050:, :] = 16
    return Image.fromarray(arr, mode="L")


def make_short_panel_webtoon() -> Image.Image:
    """Ultra-tall 700x2800 webtoon composed of 8 short bordered 660x260 panels."""
    im = Image.new("L", (700, 2800), 255)
    draw = ImageDraw.Draw(im)
    y = 40
    for i in range(8):
        draw.rectangle([20, y, 680, y + 260], fill=185 + (i % 3) * 15, outline=0, width=5)
        _draw_synthetic_text_block(draw, 45, y + 25, 220, y + 130, lines=3)
        y += 335
    return im


def make_continuous_webtoon() -> Image.Image:
    """Ultra-tall 700x6000 continuous shaded vertical strip without white panel gutters."""
    arr = np.full((6000, 700), 185, dtype=np.uint8)
    for y in range(0, 6000, 180):
        arr[y : y + 12, :] = 35
    return Image.fromarray(arr, mode="L")


def make_double_spread_page(clean_seam: bool = True) -> Image.Image:
    """Wide 2000x1400 double-page spread with distinct right (darker) and left (lighter) halves."""
    im = Image.new("L", (2000, 1400), 255)
    draw = ImageDraw.Draw(im)
    # Left half (x=40..960): lighter panels (fill=210)
    draw.rectangle([40, 40, 960, 670], fill=210, outline=0, width=6)
    draw.rectangle([40, 710, 960, 1360], fill=210, outline=0, width=6)
    # Right half (x=1040..1960): darker panels (fill=150)
    draw.rectangle([1040, 40, 1960, 670], fill=150, outline=0, width=6)
    draw.rectangle([1040, 710, 1960, 1360], fill=150, outline=0, width=6)
    if not clean_seam:
        # Wide panoramic artwork bridging straight across the binding fold x=960..1040
        draw.rectangle([700, 200, 1300, 1200], fill=110, outline=0, width=8)
    return im


def image_to_bytes(im: Image.Image, fmt: str = "PNG", **save_kwargs: object) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def write_synthetic_cbz(path: Path, images: list[tuple[str, bytes]]) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for name, data in images:
            zf.writestr(name, data)
    return path
