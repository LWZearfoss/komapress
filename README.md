# komapress

**High-speed upright smart-panel manga & comic encoder with hybrid 1-bit/2-bit e-ink dithering for CrossPoint `.xtc` / `.xtch` readers.**

`komapress` solves the classic small-screen e-ink manga dilemma: on 3.7"–4.3" e-ink devices (EEGO A4, Xteink X4, Xteink X3), whole-page scaling shrinks dialogue below the Nyquist legibility limit, while 2-bit grayscale refreshes are ~3× slower than native 1-bit B/W page turns. `komapress` keeps your reader **100% upright** and **1-bit instant**, magnifying panels 1.5×–2.45× via closed-form Global Dynamic Programming while preserving 93% of grayscale tonal shading and print-sharp speech-bubble lettering.

---

## Key Features

- **Upright Smart-Panel DP Packing (`1–4 panels/screen`)**
  - Closed-form uniform relative magnification solver (`_solve_vstack_scales` / `_solve_hstack_scales`) with strict original-page row-affinity (`hstack` only for genuine side-by-side panels, including narrow vertical divider slivers up to 5.5× ratio beside height-aligned partners) and quadratic low-fill orphan avoidance.
  - Exact RTL manga & LTR Western comic reading order, including automatic **dual-column 4-koma (yonkoma)** column-first recognition.
  - Zero-zoom & orphan low-fill collapse (never wastes page turns when splitting gives negligible magnification).
  - Handles both continuous ultra-tall webtoons (full-width Suri strips) and multi-panel short-strip webtoons.
  - Optional `whole` and `landscape_halves` (`cw`/`ccw`) layout modes.
- **Unified Multi-Gutter Panel Detection & Scan Rescue**
  - **White gutters:** 3-pass border-validated XY-cut + C-accelerated 8-connected component splitter with straight-border verification for interlocking/pinwheel/wavy layouts (never fragments borderless organic illustrations).
  - **Black & Gray flashback gutters:** Solid black gutters (`bg=0` sleek letterboxing) with white-on-black chapter typography protection, post-validation dark-column sub-splitting, and perimeter-verified gray-gutter flashbacks.
  - **Speech-bubble, caption & foreground protection:** Localized sliding-window cut veto (across both XY-cut and 8-CC paths, including borderless inter-line bubbles and tall vertical CJK bubbles) protects straddling white bubbles, narration boxes, white-on-black text, and wide foreground faces, with a mathematical `<2.2%` zero-ink-loss invariant.
  - **Automatic crooked-scan deskew & spread bubble avoidance:** Fast small-angle skew detection (`±0.6°..±3.8°`, disable via `--no-deskew`) rescues tilted tankōbon scans (both white- and black-gutter) with zero corner clipping, while double-page and 3-page foldout spreads automatically shift seams off multi-line center-fold speech bubbles without false triggers on crosshatching or speedlines.
  - **Title & cover safety:** Sparse-page protection and title-banner anti-shredding prevent covers, TOCs, and giant chapter logos from being sliced into isolated letters.
- **Hybrid 1-bit Tone + Text Renderer (`csrc/eink_fast.c`)**
  - **93% tonal fidelity** via register-carried Serpentine Floyd-Steinberg (`strength=0.94`, `gamma=1.06`, `thr=128`), keeping pure paper `[248..255]` spotless white and pure ink `[0..9]` solid black.
  - **Dark-ink-gated Bubble-Clean:** L1-cache-streaming 9×9 shift-reduce max/min + sliding column histogram sharpens small speech-bubble text (`!`, `?`, `i` dots) and white-on-black text with **zero** corruption of pale halftone screentones.
  - Also supports pure **Serpentine Floyd-Steinberg**, true **Serpentine Bill Atkinson** (6/8 error diffusion), and native **2-bit 4-level grayscale `.xtch` (`XTH`)**.
- **Multi-Format Comic Inputs & Auto-Metadata**
  - Reads **CBZ/ZIP**, **image-based EPUB comics** (exact OPF spine reading order + SVG `<image>` support, zero extra dependencies), **image folders**, **single images**, plus optional **PDF** (`pip install 'komapress[pdf]'` or `pdftoppm`) and **CBR/RAR** (`pip install 'komapress[cbr]'` or `bsdtar`/`7z`/`unrar`; ZIP-signature `.cbr` files work with zero extra dependencies).
  - Automatically reads **`ComicInfo.xml`** and **EPUB OPF** metadata (`title`, `series`, `volume`, `author`, `publisher`, `language`, and `--auto-direction` RTL/LTR detection).
- **Strict CrossPoint v2.1.0 Binary Codec & Reading Progress Bar**
  - Byte-for-byte compliant `.xtc` (1-bit `XTG`) and `.xtch` (2-bit `XTH`) writer **and** spec-verifying reader/inspector (`komapress inspect`), including explicit RTL/LTR `readDirection`, 1-based chapter TOC records, full metadata (`title`, `author`, `publisher`, `language`), safe multi-byte UTF-8 truncation, and thread-safe atomic writes.
  - Optional **stamped reading progress bar** (`--progress-bar`) patched directly onto XTG/XTH bitplanes (zero cache invalidation!) with contrasting 1px white separator halo, chapter boundary tick marks, cover-skip, and exact orientation support for portrait and rotated `landscape_halves` (`cw`/`ccw`).
- **Fast C11 Core + Bit-Exact Pure-NumPy Fallback**
  - Compiles cleanly with `-O3 -std=c11 -Wall -Wextra -Werror` and passes AddressSanitizer + UndefinedBehaviorSanitizer with zero leaks or UB.
  - Automatically falls back to a bit-identical pure-NumPy implementation if no C compiler is present.

---

## Architecture

```mermaid
flowchart LR
    A["CBZ / EPUB / PDF / CBR / Folder"] --> B["decode_gray_image<br/>EXIF, I;16+tRNS, RGBA/P+tRNS"]
    B --> C["split_spread_smart<br/>Quietest fold + 1.2% art overlap"]
    C --> D["trim_margins &amp; normalize_levels<br/>O(256) histogram-LUT + dark-sky floor"]
    D --> E["detect_panels<br/>White/Black/Gray gutters, C 8-CC, 4-koma"]
    E --> F["pack_upright_dp<br/>Closed-form Global DP (1–4 panels)"]
    F --> G["compose_screen<br/>Overflow-proof Lanczos/Bicubic"]
    G --> H["eink_fast.c (C11)<br/>Hybrid 1-bit XTG / 2-bit XTH"]
    H --> I["CrossPoint .xtc / .xtch<br/>Metadata + 1-based Chapters"]
```

---

## Built-in Device Presets

| Preset | Resolution | PPI | Device |
| :--- | :--- | ---: | :--- |
| `eego-a4` *(default)* | `552 × 768` | 238 | EEGO A4 / A4 Lite (3.98" CrossPoint) |
| `xteink-x4` | `480 × 800` | 219 | Xteink X4 / X4 Pro (4.3" CrossPoint) |
| `xteink-x3` | `528 × 792` | 259 | Xteink X3 (3.7" CrossPoint) |
| `kindle-basic` | `1072 × 1448` | 300 | Kindle 6" 300 PPI |
| `kobo-clara` | `1072 × 1448` | 300 | Kobo Clara 6" 300 PPI |

Custom dimensions (`--width W --height H`, including non-divisible-by-8 widths) are supported directly.

---

## Performance

Benchmarked with the native C11 accelerator (`gcc -O3 -std=c11`) on a 10-chapter manga volume (`552 × 768` upright 1-bit `.xtc` with smart-panel DP + hybrid bubble-clean dithering):

| Metric | Native C11 (`_eink_fast.so`) | Notes |
| :--- | ---: | :--- |
| 10-chapter volume build (6 threads) | **~1.9 s** | 660 rendered screens (~350 screens/sec, 33.4 MB `.xtc`) |
| 1-bit Serpentine Floyd-Steinberg (`552×768`) | **~1.1 ms / screen** | Register-carried 2-row L1 sliding buffer |
| 1-bit Hybrid + Bubble-Clean (`552×768`) | **~3.9 ms / screen** | L1-streaming 20 KB arena, zero full-frame allocations |
| Full synthetic test suite (79 tests) | **~2.1 s** | Bit-exact parity verified against pure-NumPy fallback |

---

## Installation

```bash
pip install .
# Optional PDF / CBR support:
pip install ".[pdf,cbr]"
```

To require the native C11 accelerator during installation (fails if no C compiler is available):

```bash
KOMAPRESS_REQUIRE_NATIVE=1 pip install .
```

For local development and testing:

```bash
pip install -e ".[dev]"
make test-san      # Compile and run C11 ASan + UBSan suite
make test          # Run pytest with native C11 accelerator
make test-fallback # Run pytest with pure-NumPy fallback
make lint          # Run ruff linter
```

---

## CLI Usage

```bash
# List built-in device presets and accelerator status
komapress devices

# Convert CBZ/EPUB/PDF/CBR chapters (auto-reading ComicInfo.xml/OPF metadata) with reading progress bar
komapress convert ch01.cbz ch02.cbz -o volume01.xtc --auto-direction --progress-bar

# Target Xteink X4 with LTR Western comic reading order
komapress convert ./comic_folder -o issue01.xtc --device xteink-x4 --ltr

# Export 2-bit 4-level grayscale .xtch + PNG visual previews
komapress convert book.epub -o book.xtch --bit-depth 2 --preview-dir ./previews --preview-limit 10

# Inspect and validate an .xtc / .xtch container
komapress inspect volume01.xtc
```

---

## Python API

```python
from pathlib import Path
from komapress import (
    EncoderConfig,
    build_xtc_volume,
    encode_chapter_source,
    get_device_preset,
    inspect_xtc,
)

cfg = get_device_preset("eego-a4").to_config(
    rtl=True,
    bit_depth=1,
    layout_mode="smart_panels",
    dither_mode="hybrid",
)

pages = encode_chapter_source(Path("chapter_01.cbz"), cfg)
build_xtc_volume(
    Path("volume_01.xtc"),
    title="Volume 01",
    author="Author",
    chapters=[("Chapter 1", pages)],
    config=cfg,
)

meta = inspect_xtc(Path("volume_01.xtc"))
print(f"{meta.title}: {meta.page_count} screens @ {meta.width}x{meta.height}")
```

---

## License

MIT License — see [LICENSE](LICENSE).
