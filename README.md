# komapress

**High-speed upright smart-panel manga & comic encoder with Ostromoukhov / hybrid 1-bit & 2-bit e-ink dithering for CrossPoint `.xtc`/`.xtch`, `.cbz`, and Fixed-Layout `.epub` readers.**

> **Try it in your browser (100% local C11 WebAssembly — zero uploads):** **[komapress.luke.zone](https://komapress.luke.zone)**
> **Self-hosted Suwayomi + CrossPoint Wi-Fi sync server:** **[crosspoint-manga-sync](https://github.com/LWZearfoss/crosspoint-manga-sync)**

`komapress` solves the classic small-screen e-ink manga dilemma: on 3.7"–4.3" e-ink devices (EEGO A4, Xteink X4, Xteink X3), whole-page scaling shrinks dialogue below the Nyquist legibility limit, while 2-bit grayscale refreshes are ~3× slower than native 1-bit B/W page turns. `komapress` keeps your reader **100% upright** and **1-bit instant**, magnifying panels 1.5×–2.45× via closed-form Global Dynamic Programming while preserving 93% of grayscale tonal shading and print-sharp speech-bubble lettering.

![komapress before-and-after upright smart-panel e-ink rendering showcase](docs/showcase.png)

> *Sample page rendered 1:1 at native `552×768` 1-bit XTC resolution from **Give My Regards to Black Jack** (ブラックジャックによろしく) by **SHUHO SATO** (佐藤秀峰), official free secondary-use distribution via [densho810.com/free](https://densho810.com/free/).*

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
  - **Slanted / diagonal-gutter polygon masking:** Fast Sparse-Radon slanted-gutter detection with dual straight-border & parallelism verification (rejecting diagonal swords, speedlines, and splashes) + Sutherland-Hodgman polygon masking (`--no-diagonal-panels` to disable) so slanted panels zoom cleanly with **zero** neighbor triangle bleed.
  - **Wide panoramic panel sub-splitting (`--split-wide-panels`):** Optional bubble-safe sub-splitting of ultra-wide panoramic panels (`2.2:1–5:1`) into zoomed RTL/LTR halves.
  - **Black & Gray flashback gutters:** Solid black gutters (`bg=0` sleek letterboxing) with white-on-black chapter typography protection, post-validation dark-column sub-splitting, and perimeter-verified gray-gutter flashbacks.
  - **Print folio pruning & blank-page filtering:** Automatically strips floating print page numbers (`--no-prune-folios` to disable) in outer bottom margins below panel borders (immune to 1–4px scanner spine lines while preserving bleeding SFX and cover credits), plus optional `--skip-blank` filtering for empty scanner separators.
  - **Pluggable Panel Detector Architecture (`komapress.detectors`):** Clean `PanelDetector` protocol + `register_detector()` registry with `"classical"` default and optional `"onnx"` neural backend (`--detector onnx --model path.onnx`, `pip install 'komapress[onnx]'`).
- **Ostromoukhov & Hybrid 1-bit Tone + Text Renderers (`csrc/eink_fast.c`)**
  - **Hybrid Floyd-Steinberg (`--dither hybrid`, default)** & **Hybrid Ostromoukhov (`--dither hybrid_ostro`)**: Canonical Ostromoukhov (SIGGRAPH 2001 `varcoeffED.c`) variable-coefficient 2-register-carry dithering delivers smooth, worm-free blue-noise gradients while L1-cache-streaming dark-ink-gated **Bubble-Clean** sharpens small speech-bubble lettering (`!`, `?`, `i` dots) and white-on-black text with **zero** corruption of pale halftone screentones.
  - Also supports pure **Ostromoukhov** (`--dither ostromoukhov`), pure **Serpentine Floyd-Steinberg** (`--dither floyd`), true **Serpentine Bill Atkinson** (`--dither atkinson`), and native **2-bit 4-level grayscale `.xtch` (`XTH`)**.
- **Multi-Format Comic Inputs, Auto-Metadata & E-Reader Exporters**
  - **Inputs:** Reads **CBZ/ZIP**, **image-based EPUB comics** (exact OPF spine reading order + SVG `<image>` support, zero extra dependencies), **image folders**, **single images**, plus optional **PDF** (`pip install 'komapress[pdf]'` or `pdftoppm`) and **CBR/RAR** (`pip install 'komapress[cbr]'` or `bsdtar`/`7z`/`unrar`). Auto-reads **`ComicInfo.xml`**, **EPUB OPF**, and **PDF** metadata (`--auto-direction`).
  - **Outputs (`--format xtc|cbz|epub`):** Native CrossPoint **`.xtc`/`.xtch`** (with optional `--embed-thumbnail` 1-bit cover thumbnail at `thumbOffset`), **`.cbz`** (with embedded `ComicInfo.xml` & chapter bookmarks), and **Fixed-Layout Pre-Paginated EPUB 3.0** (`rendition:layout=pre-paginated`, `page-progression-direction="rtl"|"ltr"`, `nav.xhtml` + `toc.ncx` for Kindle, Kobo, Boox, KOReader, and Apple Books).
- **Strict CrossPoint v2.1.0 Binary Codec, Progress Bar & Synthetic Page Numbers**
  - Byte-for-byte compliant `.xtc`/`.xtch` writer and spec-verifying inspector (`komapress inspect`) with explicit RTL/LTR `readDirection`, 1-based chapter TOC records, full 256-byte metadata, and atomic writes.
  - Optional **stamped reading progress bar** (`--progress-bar`) and **crisp 5×7 pixel-font page numbers** (`--page-numbers`, e.g. `42/635` with white contrast halo) patched directly onto XTG/XTH bitplanes (zero cache invalidation!) across portrait and rotated `landscape_halves` (`cw`/`ccw`).
- **Fast C11 Core + Bit-Exact Pure-NumPy Fallback**
  - Compiles cleanly with `-O3 -std=c11 -Wall -Wextra -Werror` and passes AddressSanitizer + UndefinedBehaviorSanitizer with zero leaks or UB.
  - Automatically falls back to a bit-identical pure-NumPy implementation if no C compiler is present.

---

## Architecture

```mermaid
flowchart LR
    A["CBZ / EPUB / PDF / CBR / Folder"] --> B["decode_gray_image<br/>EXIF, I;16+tRNS, RGBA/P+tRNS"]
    B --> C["split_spread_smart<br/>Quietest fold + 1.2% art overlap"]
    C --> D["prune_page_numbers &amp; normalize_levels<br/>Folio pruning, O(256) LUT + dark-sky floor"]
    D --> E["detect_panel_regions<br/>White/Black/Gray/Diagonal gutters, C 8-CC, ONNX"]
    E --> F["pack_upright_dp<br/>Closed-form Global DP (1–4 panels)"]
    F --> G["compose_screen<br/>Polygon masking + Lanczos/Bicubic"]
    G --> H["eink_fast.c (C11)<br/>Ostromoukhov / Hybrid 1-bit XTG / 2-bit XTH"]
    H --> I["CrossPoint .xtc/.xtch, .cbz, EPUB 3.0<br/>Metadata + Progress Bar + 5×7 Page Numbers"]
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
| Full synthetic test suite (120 tests) | **~2.6 s** | Bit-exact parity verified against pure-NumPy fallback |

---

## Installation

```bash
pip install .
# Optional PDF / CBR / ONNX panel-detector support:
pip install ".[pdf,cbr]"
pip install ".[onnx]"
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

# Convert CBZ/EPUB/PDF/CBR chapters with Ostromoukhov hybrid dithering, progress bar & crisp page numbers
komapress convert ch01.cbz ch02.cbz -o volume01.xtc --dither hybrid_ostro --auto-direction --progress-bar --page-numbers

# Export smart-panel Fixed-Layout EPUB 3.0 (Kindle / Kobo / Boox / KOReader) or CBZ
komapress convert ch01.cbz ch02.cbz -o volume01.epub --device kobo-clara
komapress convert ch01.cbz ch02.cbz -o volume01.cbz --image-format webp --split-wide-panels

# Target Xteink X4 with LTR Western comic reading order & stock firmware cover thumbnail
komapress convert ./comic_folder -o issue01.xtc --device xteink-x4 --ltr --embed-thumbnail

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
