#!/usr/bin/env python3
"""External RapidOCR legibility evaluation harness (zero fake template fallbacks).

Measures real decoded-pixel Character Error Rate (CER) and Word Error Rate (WER) on rendered
1-bit XTC (`XTG`) and 2-bit XTCH (`XTH`) manga speech bubbles (black-on-white, white-on-black,
and isoluminant color-on-color) rendered with real TrueType fonts.

Requires `rapidocr-onnxruntime` (`pip install rapidocr-onnxruntime`). When not installed, cleanly
reports `status="skipped"` rather than fabricating a synthetic template-matching score.

Usage:
    PYTHONPATH=src python benchmarks/ocr_eval.py --json
    PYTHONPATH=src python benchmarks/ocr_eval.py --require-ocr
"""

from __future__ import annotations

import argparse
import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from komapress import EncoderConfig, decode_page_blob, encode_image_bytes

_TTF_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
)


def levenshtein_distance(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    """Exact O(len(a)*len(b)) Levenshtein edit distance for CER and WER."""
    n, m = len(seq_a), len(seq_b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[m]


def compute_cer_wer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Compute normalized Character Error Rate (CER) and Word Error Rate (WER)."""
    ref_norm = re.sub(r"\s+", " ", reference.strip()).upper()
    hyp_norm = re.sub(r"\s+", " ", hypothesis.strip()).upper()
    ref_chars = ref_norm.replace(" ", "")
    hyp_chars = hyp_norm.replace(" ", "")
    cer = levenshtein_distance(ref_chars, hyp_chars) / float(max(1, len(ref_chars)))
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = levenshtein_distance(ref_words, hyp_words) / float(max(1, len(ref_words)))
    return round(min(1.0, cer), 4), round(min(1.0, wer), 4)


def _normalize_ocr_text(text: str) -> str:
    return re.sub(r"[^A-Z0-9 ]+", " ", text.upper()).strip()


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in _TTF_CANDIDATES:
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def _make_ocr_fixture_bytes(
    lines: list[str],
    *,
    bg_rgb: tuple[int, int, int] = (255, 255, 255),
    fg_rgb: tuple[int, int, int] = (15, 15, 15),
    size: tuple[int, int] = (552, 768),
    font_size: int = 28,
) -> bytes:
    im = Image.new("RGB", size, bg_rgb)
    dr = ImageDraw.Draw(im)
    dr.rectangle([12, 12, size[0] - 13, size[1] - 13], outline=fg_rgb, width=4)
    font = _load_font(font_size)
    y = 140
    for line in lines:
        dr.text((48, y), line, fill=fg_rgb, font=font)
        y += font_size + 44
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


@dataclass(frozen=True, slots=True)
class OcrCaseResult:
    name: str
    backend: str
    bit_depth: int
    dither_mode: str
    reference: str
    hypothesis: str
    cer: float
    wer: float


def run_ocr_suite(*, require_ocr: bool = False) -> dict[str, Any]:
    """Run RapidOCR legibility suite across standard, inverted, and isoluminant XTC/XTCH pages."""
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
    except ImportError as exc:
        if require_ocr:
            raise RuntimeError(
                "RapidOCR is required (--require-ocr): pip install rapidocr-onnxruntime"
            ) from exc
        return {
            "status": "skipped",
            "backend": "rapidocr",
            "reason": "rapidocr-onnxruntime not installed (install with `pip install rapidocr-onnxruntime`)",
            "mean_cer": None,
            "mean_wer": None,
            "cases": [],
        }

    engine = RapidOCR()

    def _run_rapidocr(im: Image.Image) -> str:
        res, _ = engine(np.asarray(im.convert("RGB"), dtype=np.uint8))
        if not res:
            return ""
        return " ".join(str(item[1]) for item in res if len(item) >= 2)

    cases: list[tuple[str, bytes, str, EncoderConfig]] = [
        (
            "bow_bubble_xtc_1bit",
            _make_ocr_fixture_bytes(["HELLO WORLD", "MANGA SYNC 24"]),
            "HELLO WORLD MANGA SYNC 24",
            EncoderConfig(width=552, height=768, layout_mode="whole", bit_depth=1, dither_mode="hybrid_ostro"),
        ),
        (
            "wob_caption_xtc_1bit",
            _make_ocr_fixture_bytes(["DARK CAPTION", "SHADOW PANEL"], bg_rgb=(18, 18, 18), fg_rgb=(242, 242, 242)),
            "DARK CAPTION SHADOW PANEL",
            EncoderConfig(width=552, height=768, layout_mode="whole", bit_depth=1, dither_mode="hybrid_ostro"),
        ),
        (
            "isoluminant_red_on_teal_xtch_2bit",
            _make_ocr_fixture_bytes(["CHAPTER ONE", "SPECIAL EDITION"], bg_rgb=(45, 165, 145), fg_rgb=(230, 82, 70)),
            "CHAPTER ONE SPECIAL EDITION",
            EncoderConfig(
                width=552,
                height=768,
                layout_mode="whole",
                bit_depth=2,
                dither_mode="hybrid_ostro",
                contrast_preserving_color=True,
            ),
        ),
    ]

    results: list[OcrCaseResult] = []
    for name, raw_png, ref_text, cfg in cases:
        blobs = encode_image_bytes(raw_png, cfg)
        decoded = decode_page_blob(blobs[0])
        hyp_clean = _normalize_ocr_text(_run_rapidocr(Image.fromarray(decoded, mode="L")))
        cer, wer = compute_cer_wer(ref_text, hyp_clean)
        results.append(
            OcrCaseResult(
                name=name,
                backend="rapidocr",
                bit_depth=cfg.bit_depth,
                dither_mode=cfg.dither_mode,
                reference=ref_text,
                hypothesis=hyp_clean,
                cer=cer,
                wer=wer,
            )
        )

    mean_cer = round(sum(r.cer for r in results) / float(max(1, len(results))), 4)
    mean_wer = round(sum(r.wer for r in results) / float(max(1, len(results))), 4)
    return {
        "status": "ok",
        "backend": "rapidocr",
        "mean_cer": mean_cer,
        "mean_wer": mean_wer,
        "cases": [asdict(r) for r in results],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run komapress RapidOCR legibility benchmark.")
    parser.add_argument(
        "--require-ocr",
        action="store_true",
        help="Exit non-zero if rapidocr-onnxruntime is not installed.",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON summary.")
    args = parser.parse_args(argv)
    report = run_ocr_suite(require_ocr=args.require_ocr)
    if args.json:
        print(json.dumps(report, indent=2))
    elif report["status"] == "skipped":
        print(f"OCR eval skipped: {report['reason']}")
    else:
        print(f"OCR backend: {report['backend']} | Mean CER={report['mean_cer']:.4f}, Mean WER={report['mean_wer']:.4f}")
        for c in report["cases"]:
            print(f"  {c['name']:34s} CER={c['cer']:.4f} WER={c['wer']:.4f} | hyp={c['hypothesis']!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
