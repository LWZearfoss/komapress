#!/usr/bin/env python3
"""Deterministic performance, complexity-scaling, and peak-memory CI gate for komapress.

Purely synthetic procedural fixtures (zero external or copyrighted images). Designed to catch:
- Broken native C11 dispatch or accidental Python-loop regressions
- Quadratic O(H^2 W) / O(N^2) algorithmic regressions (via multi-scale ratio checks)
- Accidental full-frame float64 upcasts or memory bloat (via tracemalloc peak-RAM checks)

Usage:
    python benchmarks/bench_ci.py --check
    python benchmarks/bench_ci.py --check --json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from komapress import (
    EncoderConfig,
    detect_panel_regions,
    encode_image_bytes,
    is_native_available,
    order_panel_boxes,
    prune_page_numbers,
    render_canvas_to_page,
    trim_margins,
)
from komapress._native import cc_label_u8, flood_fill_exterior_u8


def _bench_median_ms(fn: Callable[[], object], *, warmup: int = 1, runs: int = 5) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(samples))


def _make_manga_page(w: int = 1000, h: int = 1400) -> Image.Image:
    rng = np.random.default_rng(2026)
    arr = np.full((h, w), 252, dtype=np.uint8)
    # 2x3 panels with screentone + speech bubbles + bottom corner folio
    rows = [(40, 440), (470, 880), (910, 1300)]
    cols = [(40, 480), (520, 960)]
    for ry0, ry1 in rows:
        for cx0, cx1 in cols:
            arr[ry0:ry1, cx0:cx1] = 18
            arr[ry0 + 5 : ry1 - 5, cx0 + 5 : cx1 - 5] = 185
            # Screentone hatch
            arr[ry0 + 20 : ry1 - 20 : 2, cx0 + 20 : cx1 - 20 : 2] = 95
            # Crisp white speech bubble with dark text strokes
            bx0, by0, bx1, by1 = cx0 + 40, ry0 + 30, cx0 + 180, ry0 + 150
            arr[by0:by1, bx0:bx1] = 255
            for y in range(by0 + 16, by1 - 16, 18):
                arr[y : y + 10, bx0 + 20 : bx1 - 20 : 6] = 15
    # Corner folio
    arr[1326:1344, 60:72] = 20
    arr[1326:1344, 78:90] = 20
    # Slight realistic scan noise
    noise = rng.integers(-3, 4, size=(h, w), dtype=np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def _make_pinwheel_overlap_page(w: int = 1000, h: int = 1400) -> Image.Image:
    im = Image.new("L", (w, h), 255)
    dr = ImageDraw.Draw(im)
    # Stepped L-shaped left panel + top-right panel with protruding speech bubble + bottom-right panel
    dr.polygon([(20, 20), (560, 20), (560, 520), (625, 520), (625, 1360), (20, 1360)], fill=170, outline=10)
    dr.line([(20, 20), (560, 20), (560, 520), (625, 520), (625, 1360), (20, 1360), (20, 20)], fill=10, width=5)
    dr.rectangle([620, 20, 980, 490], fill=185, outline=10, width=5)
    dr.ellipse([578, 140, 675, 360], fill=255, outline=10, width=4)
    dr.rectangle([598, 220, 622, 280], fill=15)
    dr.rectangle([650, 520, 980, 1360], fill=160, outline=10, width=5)
    return im


def _make_diagonal_page(w: int = 1000, h: int = 1400) -> Image.Image:
    im = Image.new("L", (w, h), 255)
    dr = ImageDraw.Draw(im)
    # Slanted top/bottom polygons separated by a 24px white diagonal gutter
    dr.polygon([(40, 40), (960, 40), (960, 540), (40, 820)], fill=165, outline=12, width=5)
    dr.polygon([(40, 855), (960, 575), (960, 1360), (40, 1360)], fill=145, outline=12, width=5)
    return im


def _make_dashed_stress_page(w: int, h: int) -> Image.Image:
    arr = np.full((h, w), 255, dtype=np.uint8)
    arr[::2, w // 10 : (9 * w) // 10 : 2] = 20
    return Image.fromarray(arr, mode="L")


def _encode_png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def run_benchmarks(check: bool = True) -> tuple[list[dict[str, object]], bool]:
    if not is_native_available():
        raise RuntimeError("Native C11 accelerator is NOT loaded — cannot run native benchmark gate!")

    # Reusable test inputs
    canvas_arr = np.tile(np.linspace(0, 255, 552, dtype=np.uint8), (768, 1))
    canvas_im = Image.fromarray(canvas_arr, mode="L")
    cfg_floyd = EncoderConfig(width=552, height=768, bit_depth=1, dither_mode="floyd")
    cfg_hybrid_ostro = EncoderConfig(width=552, height=768, bit_depth=1, dither_mode="hybrid_ostro")
    cfg_xth = EncoderConfig(width=552, height=768, bit_depth=2, dither_mode="floyd")

    manga_im = _make_manga_page(1000, 1400)
    manga_png = _encode_png(manga_im)
    pinwheel_im = _make_pinwheel_overlap_page(1000, 1400)
    diagonal_im = _make_diagonal_page(1000, 1400)
    dashed_sm = _make_dashed_stress_page(500, 700)
    dashed_lg = _make_dashed_stress_page(1000, 1400)

    mask_1400 = np.ascontiguousarray(np.asarray(pinwheel_im, dtype=np.uint8) < 212, dtype=np.uint8)

    results: list[dict[str, object]] = []

    def _record(name: str, value: float, limit: float, unit: str) -> None:
        results.append(
            {
                "name": name,
                "value": round(value, 2),
                "limit": limit,
                "unit": unit,
                "ok": value <= limit,
            }
        )

    # 1. C11 Dither & Morphological Kernels
    _record(
        "dither.floyd_1bit (552x768)",
        _bench_median_ms(lambda: render_canvas_to_page(canvas_im, cfg_floyd), warmup=2, runs=9),
        18.0,
        "ms",
    )
    _record(
        "dither.hybrid_ostro_1bit (552x768)",
        _bench_median_ms(lambda: render_canvas_to_page(canvas_im, cfg_hybrid_ostro), warmup=2, runs=9),
        30.0,
        "ms",
    )
    _record(
        "dither.xth_2bit (552x768)",
        _bench_median_ms(lambda: render_canvas_to_page(canvas_im, cfg_xth), warmup=2, runs=9),
        20.0,
        "ms",
    )
    _record(
        "native.cc_label_u8 (1000x1400)",
        _bench_median_ms(lambda: cc_label_u8(mask_1400, max_bboxes=65536), warmup=1, runs=7),
        60.0,
        "ms",
    )
    _record(
        "native.flood_fill_exterior_u8 (1000x1400)",
        _bench_median_ms(lambda: flood_fill_exterior_u8(mask_1400, None), warmup=1, runs=7),
        40.0,
        "ms",
    )

    # 2. Core Vision Stages (with non-vacuous functional assertions so skipped paths cannot fake speed!)
    pin_regs, _ = detect_panel_regions(pinwheel_im, diagonal_panels=False)
    assert len(pin_regs) == 3 and any(r.mask is not None for r in pin_regs), (
        f"Expected 3 stepped overlapping regions with 2D CC overlap mask, got {len(pin_regs)}"
    )
    diag_regs, _ = detect_panel_regions(diagonal_im, diagonal_panels=True)
    assert len(diag_regs) == 2 and any(r.polygon is not None for r in diag_regs), (
        f"Expected 2 diagonal polygon regions, got {len(diag_regs)}"
    )

    _record(
        "preprocess.prune_folios+trim (1000x1400)",
        _bench_median_ms(lambda: trim_margins(prune_page_numbers(manga_im)), warmup=1, runs=5),
        80.0,
        "ms",
    )
    _record(
        "panels.overlap_pinwheel_masking (1000x1400)",
        _bench_median_ms(lambda: detect_panel_regions(pinwheel_im, diagonal_panels=False), warmup=1, runs=5),
        120.0,
        "ms",
    )
    _record(
        "panels.diagonal_radon (1000x1400)",
        _bench_median_ms(lambda: detect_panel_regions(diagonal_im, diagonal_panels=True), warmup=1, runs=5),
        180.0,
        "ms",
    )

    # 3. End-to-end Pipeline Latency + Peak Python Heap Allocation
    _record(
        "e2e.encode_image_bytes_hybrid_ostro (1000x1400)",
        _bench_median_ms(lambda: encode_image_bytes(manga_png, cfg_hybrid_ostro), warmup=1, runs=5),
        220.0,
        "ms",
    )

    tracemalloc.start()
    tracemalloc.reset_peak()
    screens = encode_image_bytes(manga_png, cfg_hybrid_ostro)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(screens) >= 2, f"Expected multi-screen smart-panel output, got {len(screens)}"
    _record("memory.e2e_peak_python_heap (1000x1400)", peak_bytes / (1024.0 * 1024.0), 24.0, "MB")

    # 4. Algorithmic Complexity Guard (O(H*W) vs O(N^2) on worst-case 1px dashed stripes) & Magi-DAG ordering speed
    t_sm = _bench_median_ms(lambda: detect_panel_regions(dashed_sm), warmup=1, runs=5)
    t_lg = _bench_median_ms(lambda: detect_panel_regions(dashed_lg), warmup=1, runs=5)
    ratio = t_lg / max(t_sm, 1.0)
    _record("stress.dashed_stripes_1000x1400", t_lg, 180.0, "ms")
    _record("complexity.dashed_4x_area_scaling_ratio", ratio, 10.0, "x")

    # Interlocking overlapping 7-panel DAG layouts (200x batch -> must stay sub-millisecond per page!)
    sample_dag_boxes = [
        [110, 110, 770, 255], [165, 253, 779, 365], [114, 369, 765, 642],
        [108, 660, 509, 816], [618, 662, 760, 1085], [110, 844, 503, 1091], [519, 924, 608, 1092],
    ]
    _record(
        "ordering.magi_dag_200_pages",
        _bench_median_ms(lambda: [order_panel_boxes(sample_dag_boxes, rtl=True) for _ in range(200)], warmup=1, runs=5),
        40.0,
        "ms",
    )

    all_ok = all(bool(r["ok"]) for r in results)
    return results, (all_ok if check else True)


def _format_table(results: list[dict[str, object]]) -> str:
    lines = [
        "| Benchmark | Measured | Budget | Status |",
        "| :--- | ---: | ---: | :---: |",
    ]
    for r in results:
        status = "PASS" if r["ok"] else "FAIL"
        lines.append(f"| `{r['name']}` | {r['value']} {r['unit']} | <= {r['limit']} {r['unit']} | {status} |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="komapress CI performance & complexity benchmark gate")
    parser.add_argument("--check", action="store_true", help="Fail with exit code 1 if any budget is exceeded")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")
    args = parser.parse_args()

    results, ok = run_benchmarks(check=args.check)
    table = _format_table(results)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as fh:
            fh.write("### komapress Performance & Complexity Benchmarks\n\n")
            fh.write(table + "\n\n")

    if args.json:
        print(json.dumps({"ok": ok, "benchmarks": results}, indent=2))
    else:
        print(table)
        print("\n[PASS] All komapress performance, complexity & memory budgets met!" if ok else "\n[FAIL] Benchmark budget exceeded!")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
