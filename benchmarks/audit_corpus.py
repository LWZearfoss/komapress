#!/usr/bin/env python3
"""Stratified multi-metric layout & rendered-screen corpus auditor with worst-tail contact sheets.

Runs all 10 orthogonal `komapress.audit` checks across any directory of comic/manga archives
(with optional stratified early/mid/late sampling per series) and renders visual triage
contact sheets for the top-K worst outliers across every defect category.

Usage:
    python benchmarks/audit_corpus.py --root /path/to/library --out /tmp/audit_out --stratified 4 --top-k 6
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from komapress.audit import audit_chapter_source
from komapress.config import EncoderConfig
from komapress.image_ops import (
    decode_gray_image,
    estimate_skew_angle,
    natural_sort_key,
    normalize_levels,
    prune_page_numbers,
    split_spread_smart,
    trim_margins,
)
from komapress.sources import ARCHIVE_EXTS, iter_source_images
from komapress.xtc import decode_page_blob, encode_image_bytes

BOX_COLORS = [
    (220, 40, 40),
    (30, 120, 230),
    (25, 165, 65),
    (225, 130, 20),
    (160, 50, 210),
    (20, 175, 185),
    (210, 45, 140),
]


def _select_chapters(root: Path, stratified: int) -> list[tuple[str, Path]]:
    """Discover chapter archives, optionally sampling early/mid/late evenly per series folder."""
    tasks: list[tuple[str, Path]] = []
    subdirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: natural_sort_key(p.name))
    if not subdirs:
        subdirs = [root]

    for sdir in subdirs:
        files = sorted(
            [p for p in sdir.iterdir() if p.is_file() and p.suffix.lower() in ARCHIVE_EXTS],
            key=lambda p: natural_sort_key(p.name),
        )
        if not files:
            continue
        if stratified <= 0 or len(files) <= stratified:
            chosen = files
        else:
            idxs = sorted({int(round(i * (len(files) - 1) / float(stratified - 1))) for i in range(stratified)})
            chosen = [files[i] for i in idxs]
        for f in chosen:
            tasks.append((sdir.name, f))
    return tasks


def _audit_one_chapter(task: tuple[str, str, dict[str, Any]]) -> dict[str, Any]:
    series, path_str, cfg_dict = task
    cfg = EncoderConfig(**cfg_dict)
    src = Path(path_str)
    t0 = time.monotonic()
    reports = audit_chapter_source(src, cfg, simulate_footer=True)
    elapsed = round(time.monotonic() - t0, 2)
    return {
        "series": series,
        "chapter": src.stem,
        "path": str(src),
        "elapsed_s": elapsed,
        "pages": [r.to_dict() for r in reports],
    }


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, size)
    return ImageFont.load_default()


def _render_outlier_sheet(
    title: str,
    items: list[dict[str, Any]],
    cfg: EncoderConfig,
    out_path: Path,
    row_h: int = 560,
) -> None:
    if not items:
        return
    font = _load_font(15)
    rows: list[Image.Image] = []

    for item in items:
        src_path = Path(item["path"])
        raw_bytes: bytes | None = None
        for lbl, data in iter_source_images(src_path, pdf_target_height=cfg.pdf_target_height):
            if lbl == item["label"]:
                raw_bytes = data
                break
        if raw_bytes is None:
            continue

        gray = decode_gray_image(raw_bytes)
        w, h = gray.size
        halves = split_spread_smart(gray, rtl=cfg.rtl) if (cfg.split_spreads and w > h * 1.15) else [gray]
        hidx = min(int(item["half_index"]), len(halves) - 1)
        bp = halves[hidx]
        if cfg.auto_deskew:
            ang = estimate_skew_angle(bp)
            if abs(ang) >= 0.45:
                bp = bp.rotate(-ang, resample=Image.Resampling.BICUBIC, fillcolor=255)
        if cfg.prune_page_numbers:
            bp = prune_page_numbers(bp)
        bp = normalize_levels(trim_margins(bp, pad=cfg.margin_pad))

        vis_src = bp.convert("RGB")
        dr = ImageDraw.Draw(vis_src)
        for bi, b in enumerate(item.get("boxes", [])):
            col = BOX_COLORS[bi % len(BOX_COLORS)]
            dr.rectangle([b[0], b[1], b[2] - 1, b[3] - 1], outline=col, width=4)
            dr.rectangle([b[0], b[1], b[0] + 34, b[1] + 24], fill=col)
            dr.text((b[0] + 4, b[1] + 3), f"#{bi + 1}", fill=(255, 255, 255), font=font)

        # Render decoded 1-bit/2-bit XTC screens for this half only
        buf = io.BytesIO()
        halves[hidx].save(buf, format="PNG")
        half_cfg = EncoderConfig(**{**asdict(cfg), "split_spreads": False})
        blobs = encode_image_bytes(buf.getvalue(), half_cfg)
        panels: list[Image.Image] = [vis_src]
        for bl in blobs[:5]:
            panels.append(Image.fromarray(decode_page_blob(bl), mode="L").convert("RGB"))

        scaled: list[Image.Image] = []
        for im in panels:
            sc = row_h / float(max(1, im.height))
            scaled.append(im.resize((max(1, int(round(im.width * sc))), row_h), Image.Resampling.LANCZOS))

        pad = 8
        head_h = 34
        row_w = sum(im.width for im in scaled) + pad * (len(scaled) + 1)
        strip = Image.new("RGB", (row_w, row_h + head_h + pad), (24, 28, 36))
        sdr = ImageDraw.Draw(strip)
        issues_txt = ", ".join(item.get("issues", [])) or "no-flag"
        header = (
            f"{item['series'][:28]} | {item['chapter'][:20]} | {item['label']} h={hidx} | "
            f"score={item['defect_score']:.1f} | {issues_txt}"
        )
        sdr.text((pad, 8), header, fill=(255, 225, 130), font=font)
        cx = pad
        for im in scaled:
            strip.paste(im, (cx, head_h))
            cx += im.width + pad
        rows.append(strip)

    if not rows:
        return
    max_w = max(r.width for r in rows)
    tot_h = sum(r.height for r in rows) + 46 + 8 * len(rows)
    sheet = Image.new("RGB", (max_w + 16, tot_h), (14, 16, 22))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 12), f"{title} ({len(rows)} pages)", fill=(255, 255, 255), font=font)
    cy = 44
    for r in rows:
        sheet.paste(r, (8, cy))
        cy += r.height + 8
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def _summarize_and_triage(
    results: list[dict[str, Any]],
    out_dir: Path,
    cfg: EncoderConfig,
    top_k: int,
) -> dict[str, Any]:
    ok_pages: list[dict[str, Any]] = []
    blanks = 0
    for ch in results:
        for p in ch["pages"]:
            if p["status"] == "ok":
                ok_pages.append({**p, "series": ch["series"], "chapter": ch["chapter"], "path": ch["path"]})
            else:
                blanks += 1

    issue_counts: dict[str, int] = {}
    for p in ok_pages:
        for iss in p["issues"]:
            key = iss.split(":", 1)[0]
            issue_counts[key] = issue_counts.get(key, 0) + 1

    flagged = sorted([p for p in ok_pages if p["defect_score"] > 0], key=lambda x: -x["defect_score"])
    sheets_dir = out_dir / "sheets"

    # Auto-render worst-tail visual triage contact sheets per orthogonal defect axis
    triage_buckets: list[tuple[str, str, list[dict[str, Any]]]] = [
        ("overall_worst", "Top Overall Defect Score Outliers", flagged[:top_k]),
        (
            "detached_dropped",
            "Worst Detached Interior Dropped Ink",
            sorted([p for p in ok_pages if p["detached_px"] >= 40], key=lambda x: -x["detached_px"])[:top_k],
        ),
        (
            "duplicate_overlap",
            "Worst Unmasked Duplicate Overlap Ink",
            sorted([p for p in ok_pages if p["duplicate_ink_px"] >= 80], key=lambda x: -x["duplicate_ink_px"])[:top_k],
        ),
        (
            "bisected_bubbles_text",
            "Worst Bisected Bubbles & Text CCs",
            sorted(
                [p for p in ok_pages if p["bisected_bubbles"] > 0 or p["bisected_text_ccs"] >= 2],
                key=lambda x: (-x["bisected_bubbles"], -x["bisected_text_ccs"]),
            )[:top_k],
        ),
        (
            "cramped_undersplit",
            "Worst Per-Box Under-Split & Tiny Scale",
            sorted(
                [p for p in ok_pages if p["worst_box_unsplit_gutters"] >= 2 and p["min_effective_scale"] < 0.65],
                key=lambda x: (-x["worst_box_unsplit_gutters"], x["min_effective_scale"]),
            )[:top_k],
        ),
        (
            "rendered_stroke_loss",
            "Worst Post-Render 1-Bit Stroke Survival / Dither",
            sorted(
                [p for p in ok_pages if p["min_stroke_survival"] < 0.88 or p["any_washed_out"] or p["any_crushed"]],
                key=lambda x: x["min_stroke_survival"],
            )[:top_k],
        ),
        (
            "spread_and_footer",
            "Worst Spread Seam / Scale Disparity / Footer Collisions",
            sorted(
                [
                    p
                    for p in ok_pages
                    if p["spread_seam_bisected_text"] >= 2
                    or p["spread_missed_gutter"]
                    or p["max_scale_disparity"] >= 1.85
                    or p["max_footer_text_collision_px"] >= 18
                ],
                key=lambda x: -x["defect_score"],
            )[:top_k],
        ),
    ]

    rendered_sheets: list[str] = []
    for slug, title, items in triage_buckets:
        if items:
            sp = sheets_dir / f"triage_{slug}.png"
            _render_outlier_sheet(title, items, cfg, sp)
            rendered_sheets.append(str(sp))

    tot_screens = sum(int(p["n_screens"]) for p in ok_pages)
    summary = {
        "series_audited": len({r["series"] for r in results}),
        "chapters_audited": len(results),
        "ok_base_pages": len(ok_pages),
        "blank_pages_skipped": blanks,
        "decoded_screens_audited": tot_screens,
        "flagged_pages": len(flagged),
        "flagged_pct": round(100.0 * len(flagged) / max(1, len(ok_pages)), 2),
        "issue_counts": dict(sorted(issue_counts.items(), key=lambda kv: -kv[1])),
        "min_stroke_survival_p01": round(
            float(np.percentile([p["min_stroke_survival"] for p in ok_pages], 1)) if ok_pages else 1.0, 4
        ),
        "rendered_sheets": rendered_sheets,
        "top_15_outliers": [
            {
                "series": p["series"],
                "chapter": p["chapter"],
                "label": p["label"],
                "half": p["half_index"],
                "score": p["defect_score"],
                "issues": p["issues"],
            }
            for p in flagged[:15]
        ],
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-metric komapress corpus auditor with worst-tail triage sheets")
    parser.add_argument("--root", type=Path, required=True, help="Root folder of series subdirectories or CBZ files")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for JSON report & triage sheets")
    parser.add_argument("--stratified", type=int, default=3, help="Chapters sampled evenly per series (0 = all)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 2), help="Worker processes")
    parser.add_argument("--top-k", type=int, default=6, help="Worst outliers rendered per triage sheet")
    parser.add_argument("--width", type=int, default=552)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--bit-depth", type=int, default=1, choices=[1, 2])
    parser.add_argument("--dither", type=str, default="hybrid_ostro")
    args = parser.parse_args()

    cfg = EncoderConfig(
        width=args.width,
        height=args.height,
        bit_depth=args.bit_depth,
        rtl=True,
        layout_mode="smart_panels",
        dither_mode=args.dither,
        prune_page_numbers=True,
        diagonal_panels=True,
        skip_blank_pages=True,
        progress_bar=True,
        page_numbers=True,
    )
    cfg_dict = asdict(cfg)
    tasks = _select_chapters(args.root, args.stratified)
    if not tasks:
        raise SystemExit(f"No supported archives found under {args.root}")

    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_audit_one_chapter, (s, str(p), cfg_dict)): (s, p) for s, p in tasks}
        for done_i, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            results.append(res)
            n_ok = sum(1 for p in res["pages"] if p["status"] == "ok")
            n_flg = sum(1 for p in res["pages"] if p.get("defect_score", 0) > 0)
            print(
                f"[{done_i:3d}/{len(tasks):3d}] {res['series'][:26]:26s} | {res['chapter'][:18]:18s} | "
                f"pages={n_ok:3d} flagged={n_flg:2d} ({res['elapsed_s']:.1f}s)",
                flush=True,
            )

    results.sort(key=lambda r: (r["series"].lower(), natural_sort_key(r["chapter"])))
    (args.out / "audit_full.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary = _summarize_and_triage(results, args.out, cfg, top_k=args.top_k)
    summary["total_elapsed_s"] = round(time.monotonic() - t0, 2)
    (args.out / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
