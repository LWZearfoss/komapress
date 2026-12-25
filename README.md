# komapress

**Upright smart-panel manga & comic encoder for small e-ink screens — outputs CrossPoint `.xtc`/`.xtch`, `.cbz`, and Fixed-Layout `.epub`.**

> **Try it in your browser (runs locally via WebAssembly — nothing is uploaded):** **[komapress.luke.zone](https://komapress.luke.zone)**
> **Self-hosted Suwayomi + CrossPoint Wi-Fi sync server:** **[crosspoint-manga-sync](https://github.com/LWZearfoss/crosspoint-manga-sync)**

Small 3.7"–4.3" e-ink readers (EEGO A4, Xteink X4, Xteink X3) shrink full manga pages until dialogue becomes illegible, while 2-bit grayscale refreshes are significantly slower than native 1-bit B/W page turns. `komapress` keeps your reader **upright** and magnifies panels **1.5×–2.45×** into clean 1-bit or 2-bit e-ink pages while suppressing screentone Moiré and keeping speech-bubble lettering sharp.

![komapress before-and-after upright smart-panel e-ink rendering showcase](docs/showcase.png)

> *Sample page rendered 1:1 at native `552×768` 1-bit XTC resolution from **Give My Regards to Black Jack** (ブラックジャックによろしく) by **SHUHO SATO** (佐藤秀峰), official free secondary-use distribution via [densho810.com/free](https://densho810.com/free/).*

---

## Features

- **Smart-Panel Upright Packing (`1–4 panels/screen`):** Segments manga and comic pages — including diagonal/slanted gutters, dark flashback gutters, overhanging speech bubbles, and double-page spreads — and packs them upright in RTL manga or LTR comic reading order (including 4-koma layouts) without splitting dialogue.
- **Double-Page Spread Handling (`--spread-mode split|auto_rotate|upright`):** Splits 2-page spreads and 3-page foldouts along quiet, bubble-safe binding seams, or automatically rotates continuous double-page splashes 90° for extra scale (`--keep-cover-upright` preserves upright covers).
- **Print-Sharp E-Ink Preprocessing:**
  - **Screentone Moiré Suppression (`--no-descreen` to disable):** Removes periodic halftone Moiré before scaling while leaving line art, cross-hatching, and speech-bubble text crisp.
  - **Spine-Shadow Flat-Fielding (`--no-flat-field` to disable):** Flattens dark binding shadows on physical scans so gutter detection stays reliable without altering clean digital pages.
  - **Contrast-Preserving Grayscale (`--no-contrast-color` to disable):** Preserves readability on isoluminant color art (such as colored titles on similarly bright backgrounds).
  - **Page Cleanup:** Automatic small-angle deskew, margin page-number/folio pruning, blank flyleaf skipping (`--skip-blank`), and optional typography-aware zoom floors (`--typography-pack`).
- **1-Bit `.xtc` & 2-Bit `.xtch` Dithering:** Five dither engines (`hybrid_ostro`, `hybrid`, `ostromoukhov`, `floyd`, `atkinson`) supporting both 1-bit and 2-bit 4-level output. Hybrid modes keep speech-bubble text clean while dithering screentones and shading smoothly, with optional 4-level panel reflectance calibration (`--xth-levels L0,L1,L2,L3`).
- **Device Presets & Bezel Safe Areas:** Built-in geometry and hardware bezel insets for EEGO A4, Xteink X4 / X4 Pro / X3, Kindle, and Kobo, plus optional top/bottom CrossPoint status-bar reserves (`--status-bar-top`, `--status-bar-bottom`).
- **Multi-Format Inputs & Outputs:**
  - **Inputs:** CBZ/ZIP, image-based EPUB comics, image folders, single images, plus optional PDF (`pip install 'komapress[pdf]'`) and CBR/RAR (`pip install 'komapress[cbr]'`). Reads `ComicInfo.xml`, EPUB OPF, and PDF metadata (`--auto-direction`).
  - **Outputs (`--format xtc|cbz|epub`):** CrossPoint `.xtc`/`.xtch` (with optional `--embed-thumbnail`, `--progress-bar`, and `--page-numbers`), `.cbz`, and Fixed-Layout EPUB 3.0.
- **Fast Native C11 & WebAssembly Core:** Core image preprocessing, panel detection, layout packing, and dithering are written in portable C11 with AVX2, ARM64 NEON, and WebAssembly SIMD128 acceleration — powering both the Python CLI/API and the browser Web Studio. Custom panel detectors can also be plugged in via `komapress.detectors` (`--detector <name>`).

---

## Pipeline Overview

```mermaid
flowchart LR
    A["CBZ / EPUB / PDF / CBR / Folder"] --> B["Decode & Grayscale<br/>EXIF + Contrast-Preserving Color"]
    B --> C["Spread Handling<br/>Bubble-Safe Split or Auto-Rotate"]
    C --> D["Page Cleanup<br/>Deskew, Folio Pruning & Spine Flat-Field"]
    D --> E["Panel Detection<br/>XY-Cut, Bubble Vetoes & Diagonal Masks"]
    E --> F["Reading Order & Packing<br/>RTL/LTR Order + Upright DP Layout"]
    F --> G["Resize & Descreen<br/>Halftone Suppression + Lanczos-3 + Safe Insets"]
    G --> H["E-Ink Dithering<br/>1-Bit XTG & 2-Bit XTH (C11 SIMD)"]
    H --> I["Export<br/>.xtc/.xtch, .cbz, or Fixed-Layout EPUB 3.0"]
```

---

## Built-in Device Presets

| Preset | Resolution | PPI | Bezel Safe Insets (T,R,B,L) | Device |
| :--- | :--- | ---: | :--- | :--- |
| `eego-a4` *(default)* | `552 × 768` | 238 | `26, 12, 18, 12` (+32px corner) | EEGO A4 / A4 Lite (3.98" CrossPoint) |
| `xteink-x4` | `480 × 800` | 219 | `none` | Xteink X4 (4.3" CrossPoint) |
| `xteink-x4-pro` | `480 × 800` | 219 | `10, 8, 4, 8` | Xteink X4 Pro / Classic (4.3" CrossPoint) |
| `xteink-x3` | `528 × 792` | 259 | `none` | Xteink X3 (3.7" CrossPoint) |
| `kindle-basic` | `1072 × 1448` | 300 | `none` | Kindle 6" 300 PPI |
| `kobo-clara` | `1072 × 1448` | 300 | `none` | Kobo Clara 6" 300 PPI |

Custom dimensions (`--width W --height H`) reset preset bezel insets to `0,0,0,0` unless explicitly provided via `--bezel-insets T,R,B,L`.

---

## Performance

Typical single-thread timings on x86-64 (AVX2) and browser WebAssembly (SIMD128), without requiring a GPU or ML models:

| Operation | Measured | Notes |
| :--- | ---: | :--- |
| 1-bit Hybrid Ostromoukhov (`552×768`) | **~1.5 ms / screen** | Native C11/AVX2 (~5.5 ms in browser WASM SIMD128) |
| 1-bit Floyd-Steinberg (`552×768`) | **~1.5 ms / screen** | Serpentine error diffusion + bit-packing |
| Lanczos-3 downscale (`1000×1400 → 552×768`) | **~1.3 ms / screen** | Native AVX2 / ARM64 NEON (~1.5 ms in WASM SIMD128) |
| End-to-end 1-bit Smart-Panel page (`1000×1400`) | **~18 ms / page** | ~7.4 MB peak Python heap |

---

## Installation

Prebuilt wheels for Linux (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), and Windows (`AMD64`) are attached to [GitHub Releases](https://github.com/LWZearfoss/komapress/releases).

To install from source (requires a C11 compiler such as `gcc`, `clang`, or MSVC):

```bash
pip install .
# Optional PDF and CBR/RAR support:
pip install ".[pdf,cbr]"
```

---

## CLI Usage

```bash
# List built-in device presets and native accelerator status
komapress devices

# Convert chapters to 1-bit XTC for EEGO A4 with hybrid Ostromoukhov dithering, progress bar & page numbers
komapress convert ch01.cbz ch02.cbz -o volume01.xtc \
  --device eego-a4 --dither hybrid_ostro --auto-direction --progress-bar --page-numbers

# Reserve bottom space for CrossPoint's native status bar and auto-rotate continuous double-page splashes
komapress convert ch01.cbz -o volume01.xtc \
  --device eego-a4 --status-bar-bottom 24 --spread-mode auto_rotate --keep-cover-upright

# Export 2-bit 4-level grayscale .xtch with custom panel reflectance levels and PNG previews
komapress convert book.epub -o book.xtch \
  --bit-depth 2 --dither hybrid_ostro --xth-levels 0,65,185,255 --preview-dir ./previews --preview-limit 10

# Export Fixed-Layout EPUB 3.0 (Kindle / Kobo / Boox / KOReader) or CBZ
komapress convert ch01.cbz ch02.cbz -o volume01.epub --device kobo-clara
komapress convert ch01.cbz ch02.cbz -o volume01.cbz --image-format webp --split-wide-panels

# Inspect an .xtc / .xtch file
komapress inspect volume01.xtc
```

---

## Python API

```python
from pathlib import Path
from komapress import (
    build_xtc_volume,
    encode_chapter_source,
    get_device_preset,
    inspect_xtc,
)

cfg = get_device_preset("eego-a4").to_config(
    rtl=True,
    bit_depth=1,
    layout_mode="smart_panels",
    dither_mode="hybrid_ostro",
    status_bar_reserve_bottom=24,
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

## Development

```bash
pip install -e ".[dev]"
make test-san   # C11 ASan + UBSan test suite & fuzzer
make test       # Python pytest suite
make wasm       # Rebuild WebAssembly SIMD128 binary (requires clang + wasm-ld)
make bench      # Performance & memory benchmark checks
make lint       # Ruff linter
```

---

## License

MIT License — see [LICENSE](LICENSE).
