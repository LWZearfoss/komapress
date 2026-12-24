"""Command-line interface for komapress."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from komapress._native import is_native_available
from komapress.config import EncoderConfig
from komapress.detectors import list_detectors
from komapress.devices import get_device_preset, list_device_presets
from komapress.exporters import build_cbz_volume, build_epub_volume
from komapress.image_ops import is_valid_archive_image, natural_sort_key
from komapress.metadata import extract_comic_metadata, merge_comic_metadata
from komapress.sources import ARCHIVE_EXTS
from komapress.xtc import (
    _resolve_detector,
    build_xtc_volume,
    decode_page_blob,
    encode_chapter_canvases,
    encode_chapter_source,
    inspect_xtc,
)


def _discover_inputs(inputs: list[Path]) -> list[tuple[str, Path]]:
    """Expand CBZ/ZIP/EPUB/PDF/CBR archives, single images, and directories into ordered `(label, path)` entries."""
    out: list[tuple[str, Path]] = []
    for p in inputs:
        if p.is_file():
            if p.suffix.lower() in ARCHIVE_EXTS or is_valid_archive_image(p.name):
                out.append((p.stem, p))
            else:
                raise ValueError(f"Unsupported input file type: {p}")
        elif p.is_dir():
            archives = sorted(
                [
                    x
                    for x in p.iterdir()
                    if x.is_file() and not x.name.startswith(".") and x.suffix.lower() in ARCHIVE_EXTS
                ],
                key=lambda x: natural_sort_key(x.name),
            )
            if archives:
                for a in archives:
                    out.append((a.stem, a))
            else:
                out.append((p.name, p))
        else:
            raise FileNotFoundError(f"Input path does not exist: {p}")
    return out


def _encode_chapter_proc(args: tuple[Path, EncoderConfig, int]) -> list[bytes]:
    path, cfg, page_workers = args
    return encode_chapter_source(path, cfg, workers=page_workers)


def _encode_canvases_proc(args: tuple[Path, EncoderConfig, int]) -> list[Image.Image]:
    path, cfg, page_workers = args
    return encode_chapter_canvases(path, cfg, workers=page_workers)


def _parse_bezel_insets(raw: str) -> tuple[int, int, int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--bezel-insets must be 4 comma-separated ints 'top,right,bottom,left', got {raw!r}")
    vals = tuple(int(p) for p in parts)
    return (vals[0], vals[1], vals[2], vals[3])


def _cmd_devices(_args: argparse.Namespace) -> int:
    print(f"Native C11 accelerator: {'active' if is_native_available() else 'pure-NumPy fallback'}\n")
    print(f"{'Preset':14s} {'Resolution':11s} {'PPI':>4s}  {'Bezel TRBL':13s} {'Device'}")
    print("-" * 78)
    for d in list_device_presets():
        ins = ",".join(str(v) for v in d.bezel_insets) if any(d.bezel_insets) else "none"
        print(f"{d.slug:14s} {d.width:4d}x{d.height:<6d} {d.ppi:4d}  {ins:13s} {d.name} — {d.notes}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.file)
    meta = inspect_xtc(path)
    direction = "RTL (manga)" if meta.read_direction == 1 else "LTR (comic)"
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"File:       {path}")
    print(f"Format:     {meta.magic.decode('ascii', errors='replace').strip()} v{meta.version[0]}.{meta.version[1]} ({meta.bit_depth}-bit)")
    print(f"Resolution: {meta.width}x{meta.height}")
    print(f"Direction:  {direction}")
    print(f"Pages:      {meta.page_count} ({size_mb:.2f} MB)")
    print(f"Title:      {meta.title or '(none)'}")
    print(f"Author:     {meta.author or '(none)'}")
    if meta.publisher:
        print(f"Publisher:  {meta.publisher}")
    if meta.language:
        print(f"Language:   {meta.language}")
    if meta.has_thumbnails:
        print(f"Thumbnail:  {meta.thumb_width}x{meta.thumb_height} (1-bit XTG)")
    print(f"Chapters:   {len(meta.chapters)}")
    for idx, ch in enumerate(meta.chapters, start=1):
        print(f"  {idx:3d}. {ch.name} (pages {ch.start_page + 1}-{ch.end_page + 1})")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    custom_dims = args.width is not None or args.height is not None
    if args.device:
        preset = get_device_preset(args.device)
        width = args.width if args.width is not None else preset.width
        height = args.height if args.height is not None else preset.height
        # Only inherit hardware bezel insets when targeting the preset's native display dimensions
        default_insets = (0, 0, 0, 0) if custom_dims else preset.bezel_insets
        default_corner_pad = 0 if custom_dims else preset.footer_corner_pad
    else:
        width = args.width if args.width is not None else 552
        height = args.height if args.height is not None else 768
        default_insets = (0, 0, 0, 0)
        default_corner_pad = 0
    bezel_insets = _parse_bezel_insets(args.bezel_insets) if args.bezel_insets is not None else default_insets
    if args.footer_corner_pad is not None:
        footer_corner_pad = args.footer_corner_pad
    elif args.bezel_insets is not None and bezel_insets == (0, 0, 0, 0):
        footer_corner_pad = 0
    else:
        footer_corner_pad = default_corner_pad

    sources = _discover_inputs([Path(x) for x in args.inputs])
    if not sources:
        print("Error: no supported input images or archives found.", file=sys.stderr)
        return 2

    # Auto-read ComicInfo.xml / EPUB OPF / PDF metadata across inputs
    meta_list = [extract_comic_metadata(p) for _, p in sources]
    merged_meta = merge_comic_metadata(meta_list)

    if args.ltr:
        rtl = False
    elif args.auto_direction and merged_meta.rtl_hint is not None:
        rtl = merged_meta.rtl_hint
    else:
        rtl = True

    cfg = EncoderConfig(
        width=width,
        height=height,
        rtl=rtl,
        bit_depth=args.bit_depth,
        layout_mode=args.layout,
        dither_mode=args.dither,
        gamma=args.gamma,
        dither_strength=args.strength,
        threshold=args.threshold,
        split_spreads=not args.no_split_spreads,
        landscape_rotation=args.landscape_rot,
        auto_deskew=not args.no_deskew,
        progress_bar=args.progress_bar,
        progress_bar_height=args.progress_bar_height,
        progress_bar_skip_cover=not args.no_skip_cover_bar,
        page_numbers=args.page_numbers,
        prune_page_numbers=not args.no_prune_folios,
        skip_blank_pages=args.skip_blank,
        diagonal_panels=not args.no_diagonal_panels,
        split_wide_panels=args.split_wide_panels,
        embed_thumbnail=args.embed_thumbnail,
        detector=args.detector,
        detector_model=args.model,
        pdf_target_height=args.pdf_height,
        bezel_insets=bezel_insets,
        footer_corner_pad=footer_corner_pad,
    )

    out_path = Path(args.output)
    out_fmt = args.format
    if out_fmt == "auto":
        suf = out_path.suffix.lower()
        if suf == ".cbz":
            out_fmt = "cbz"
        elif suf == ".epub":
            out_fmt = "epub"
        else:
            out_fmt = "xtc"

    shared_detector = _resolve_detector(cfg, None)

    t0 = time.perf_counter()
    total_workers = max(1, int(args.workers))
    chap_workers = min(total_workers, len(sources))
    page_workers = max(1, total_workers // chap_workers)
    title = args.title or merged_meta.display_title(fallback=out_path.stem)
    author = args.author or merged_meta.author
    publisher = args.publisher or merged_meta.publisher
    language = args.language or merged_meta.language

    if out_fmt in ("cbz", "epub"):
        if chap_workers == 1:
            encoded_c = [
                (lbl, encode_chapter_canvases(p, cfg, detector=shared_detector, workers=page_workers))
                for lbl, p in sources
            ]
        elif shared_detector is None:
            proc_pool: ProcessPoolExecutor | None = None
            try:
                proc_pool = ProcessPoolExecutor(max_workers=chap_workers)
            except (OSError, PermissionError):
                proc_pool = None
            if proc_pool is not None:
                with proc_pool:
                    res_c = list(proc_pool.map(_encode_canvases_proc, [(p, cfg, page_workers) for _, p in sources]))
                encoded_c = [(lbl, cs) for (lbl, _), cs in zip(sources, res_c, strict=True)]
            else:
                with ThreadPoolExecutor(max_workers=chap_workers) as pool:
                    futs_c = [
                        (lbl, pool.submit(encode_chapter_canvases, p, cfg, detector=None, workers=page_workers))
                        for lbl, p in sources
                    ]
                    encoded_c = [(lbl, fut.result()) for lbl, fut in futs_c]
        else:
            with ThreadPoolExecutor(max_workers=chap_workers) as pool:
                futs_c = [
                    (
                        lbl,
                        pool.submit(
                            encode_chapter_canvases, p, cfg, detector=shared_detector, workers=page_workers
                        ),
                    )
                    for lbl, p in sources
                ]
                encoded_c = [(lbl, fut.result()) for lbl, fut in futs_c]
        encoded_c = [(lbl, cs) for lbl, cs in encoded_c if cs]
        if not encoded_c:
            print("Error: no readable pages were produced from inputs.", file=sys.stderr)
            return 1
        if out_fmt == "cbz":
            page_count, chap_count = build_cbz_volume(
                out_path,
                title=title,
                author=author,
                chapters=encoded_c,
                publisher=publisher,
                language=language,
                rtl=cfg.rtl,
                image_format=args.image_format,
            )
        else:
            page_count, chap_count = build_epub_volume(
                out_path,
                title=title,
                author=author,
                chapters=encoded_c,
                publisher=publisher,
                language=language or "en",
                rtl=cfg.rtl,
                image_format=args.image_format,
            )
        dt = time.perf_counter() - t0
        size_mb = out_path.stat().st_size / (1024 * 1024)
        vis_w, vis_h = (cfg.height, cfg.width) if cfg.layout_mode == "landscape_halves" else (cfg.width, cfg.height)
        print(
            f"Wrote {out_path} ({page_count} screens, {chap_count} chapters, "
            f"{vis_w}x{vis_h} {out_fmt.upper()}/{args.image_format} {cfg.layout_mode}, "
            f"{size_mb:.2f} MB) in {dt:.2f}s"
        )
        if args.preview_dir:
            prev_dir = Path(args.preview_dir)
            prev_dir.mkdir(parents=True, exist_ok=True)
            flat = [im for _, cs in encoded_c for im in cs]
            limit = args.preview_limit
            count = len(flat) if limit <= 0 else min(len(flat), limit)
            for idx in range(count):
                flat[idx].save(prev_dir / f"page_{idx + 1:04d}.png")
            print(f"Exported {count} preview PNGs to {prev_dir}")
        return 0

    if chap_workers == 1:
        encoded = [
            (lbl, encode_chapter_source(p, cfg, detector=shared_detector, workers=page_workers))
            for lbl, p in sources
        ]
    elif shared_detector is None:
        proc_pool_x: ProcessPoolExecutor | None = None
        try:
            proc_pool_x = ProcessPoolExecutor(max_workers=chap_workers)
        except (OSError, PermissionError):
            proc_pool_x = None
        if proc_pool_x is not None:
            with proc_pool_x:
                res_p = list(proc_pool_x.map(_encode_chapter_proc, [(p, cfg, page_workers) for _, p in sources]))
            encoded = [(lbl, pgs) for (lbl, _), pgs in zip(sources, res_p, strict=True)]
        else:
            with ThreadPoolExecutor(max_workers=chap_workers) as pool:
                futs = [
                    (lbl, pool.submit(encode_chapter_source, p, cfg, detector=None, workers=page_workers))
                    for lbl, p in sources
                ]
                encoded = [(lbl, fut.result()) for lbl, fut in futs]
    else:
        with ThreadPoolExecutor(max_workers=chap_workers) as pool:
            futs = [
                (
                    lbl,
                    pool.submit(
                        encode_chapter_source, p, cfg, detector=shared_detector, workers=page_workers
                    ),
                )
                for lbl, p in sources
            ]
            encoded = [(lbl, fut.result()) for lbl, fut in futs]

    encoded = [(lbl, pgs) for lbl, pgs in encoded if pgs]
    if not encoded:
        print("Error: no readable pages were produced from inputs.", file=sys.stderr)
        return 1

    page_count, chap_count = build_xtc_volume(
        out_path,
        title=title,
        author=author,
        chapters=encoded,
        config=cfg,
        publisher=publisher,
        language=language,
    )
    dt = time.perf_counter() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {out_path} ({page_count} screens, {chap_count} chapters, "
        f"{cfg.width}x{cfg.height} {cfg.bit_depth}-bit {cfg.layout_mode}/{cfg.dither_mode}, "
        f"{size_mb:.2f} MB) in {dt:.2f}s"
    )

    if args.preview_dir:
        prev_dir = Path(args.preview_dir)
        prev_dir.mkdir(parents=True, exist_ok=True)
        limit = args.preview_limit
        meta = inspect_xtc(out_path)
        count = meta.page_count if limit <= 0 else min(meta.page_count, limit)
        with out_path.open("rb") as fh:
            for idx in range(count):
                entry = meta.pages[idx]
                fh.seek(entry.offset)
                arr = decode_page_blob(fh.read(entry.size))
                Image.fromarray(arr, mode="L").save(prev_dir / f"page_{idx + 1:04d}.png")
        print(f"Exported {count} preview PNGs to {prev_dir}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="komapress",
        description="Upright smart-panel manga & comic encoder for CrossPoint XTC/XTCH e-ink readers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dev = sub.add_parser("devices", help="List built-in e-ink device screen presets.")
    p_dev.set_defaults(func=_cmd_devices)

    p_ins = sub.add_parser("inspect", help="Inspect and validate a CrossPoint .xtc or .xtch file.")
    p_ins.add_argument("file", help="Path to .xtc or .xtch file.")
    p_ins.set_defaults(func=_cmd_inspect)

    p_conv = sub.add_parser(
        "convert",
        help="Convert CBZ/ZIP/EPUB/PDF/CBR archives or image folders into .xtc/.xtch, .cbz, or fixed-layout .epub.",
    )
    p_conv.add_argument("inputs", nargs="+", help="One or more CBZ/ZIP/EPUB/PDF/CBR files, images, or directories.")
    p_conv.add_argument("-o", "--output", required=True, help="Output .xtc, .xtch, .cbz, or .epub file path.")
    p_conv.add_argument(
        "--format",
        choices=("auto", "xtc", "cbz", "epub"),
        default="auto",
        help="Output container format (default: auto from output file extension).",
    )
    p_conv.add_argument(
        "--image-format",
        choices=("png", "webp", "jpeg"),
        default="png",
        help="Image codec used inside CBZ/EPUB exports (default: png).",
    )
    p_conv.add_argument("--device", default="eego-a4", help="Device preset slug (default: eego-a4).")
    p_conv.add_argument("--width", type=int, default=None, help="Override screen width in pixels.")
    p_conv.add_argument("--height", type=int, default=None, help="Override screen height in pixels.")
    p_conv.add_argument(
        "--bezel-insets",
        default=None,
        help="Hardware bezel safe insets 'top,right,bottom,left' in portrait px (default from --device; '0,0,0,0' disables).",
    )
    p_conv.add_argument(
        "--footer-corner-pad",
        type=int,
        default=None,
        help="Extra horizontal corner clearance in px for bottom progress bar/page counter (default from --device).",
    )
    p_conv.add_argument("--ltr", action="store_true", help="Left-to-right Western comic reading order.")
    p_conv.add_argument(
        "--auto-direction",
        action="store_true",
        help="Auto-select RTL/LTR from ComicInfo.xml or EPUB OPF metadata (overridden by --ltr).",
    )
    p_conv.add_argument("--bit-depth", type=int, choices=(1, 2), default=1, help="1=fast XTC, 2=4-tone XTCH.")
    p_conv.add_argument(
        "--layout",
        choices=("smart_panels", "whole", "landscape_halves"),
        default="smart_panels",
        help="Layout strategy (default: smart_panels).",
    )
    p_conv.add_argument(
        "--dither",
        choices=("hybrid", "hybrid_ostro", "ostromoukhov", "floyd", "atkinson"),
        default="hybrid",
        help="1-bit dithering strategy (default: hybrid; hybrid_ostro uses Ostromoukhov 2001 + bubble-clean).",
    )
    p_conv.add_argument("--gamma", type=float, default=1.06, help="Tone gamma curve (default: 1.06).")
    p_conv.add_argument("--strength", type=float, default=0.94, help="Dither error diffusion strength (default: 0.94).")
    p_conv.add_argument("--threshold", type=float, default=128.0, help="1-bit quantization threshold (default: 128.0).")
    p_conv.add_argument("--no-split-spreads", action="store_true", help="Disable automatic double-page spread splitting.")
    p_conv.add_argument("--no-deskew", action="store_true", help="Disable automatic small-angle deskew for crooked scans.")
    p_conv.add_argument(
        "--no-prune-folios",
        action="store_true",
        help="Disable automatic removal of floating print page numbers in outer bottom margins.",
    )
    p_conv.add_argument(
        "--skip-blank",
        action="store_true",
        help="Skip pure blank white/black scanner separator pages.",
    )
    p_conv.add_argument(
        "--no-diagonal-panels",
        action="store_true",
        help="Disable slanted/diagonal-gutter polygon panel detection & masking.",
    )
    p_conv.add_argument(
        "--split-wide-panels",
        action="store_true",
        help="Sub-split ultra-wide full-width panoramic panels into zoomed RTL/LTR halves.",
    )
    p_conv.add_argument("--landscape-rot", choices=("cw", "ccw"), default="cw", help="Rotation for landscape_halves.")
    p_conv.add_argument("--title", default="", help="Volume title embedded in metadata (auto-reads ComicInfo/EPUB).")
    p_conv.add_argument("--author", default="", help="Author embedded in metadata (auto-reads ComicInfo/EPUB).")
    p_conv.add_argument("--publisher", default="", help="Publisher embedded in metadata.")
    p_conv.add_argument("--language", default="", help="Language code embedded in metadata (e.g. en, ja).")
    p_conv.add_argument(
        "--progress-bar",
        action="store_true",
        help="Stamp a sleek bottom reading progress bar with chapter tick marks onto every XTC page.",
    )
    p_conv.add_argument(
        "--page-numbers",
        action="store_true",
        help="Stamp a crisp 5x7 synthetic page counter (N/Total) in the bottom-right corner of every XTC page.",
    )
    p_conv.add_argument(
        "--progress-bar-height",
        type=int,
        default=4,
        help="Reading progress bar height in pixels (2-24, default: 4).",
    )
    p_conv.add_argument(
        "--no-skip-cover-bar",
        action="store_true",
        help="Also stamp the reading progress bar / page number on page 1 (cover).",
    )
    p_conv.add_argument(
        "--embed-thumbnail",
        action="store_true",
        help="Embed a downscaled 1-bit XTG cover thumbnail at thumbOffset (for stock Xteink firmware).",
    )
    p_conv.add_argument(
        "--detector",
        default="classical",
        help=f"Panel detector backend (built-in: {', '.join(list_detectors())}; default: classical).",
    )
    p_conv.add_argument(
        "--model",
        default="",
        help="Optional ONNX model file path when using --detector onnx.",
    )
    p_conv.add_argument(
        "--pdf-height",
        type=int,
        default=1600,
        help="Target pixel height when rendering PDF comic pages (default: 1600).",
    )
    default_workers = min(12, max(4, (os.cpu_count() or 4) // 2))
    p_conv.add_argument(
        "-j", "--workers", type=int, default=default_workers,
        help=f"Parallel worker threads across chapters and pages (default: {default_workers}).",
    )
    p_conv.add_argument("--preview-dir", default="", help="Optional directory to export decoded preview PNGs.")
    p_conv.add_argument("--preview-limit", type=int, default=0, help="Max preview PNGs to export (0=all).")
    p_conv.set_defaults(func=_cmd_convert)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        FileNotFoundError,
        KeyError,
        LookupError,
        ValueError,
        RuntimeError,
        subprocess.TimeoutExpired,
        zipfile.BadZipFile,
        OSError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
