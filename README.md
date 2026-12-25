# komapress

**High-speed upright smart-panel manga & comic encoder with optical screentone Moiré suppression, spine flat-fielding, contrast-preserving color rescue, and Ostromoukhov / hybrid 1-bit & 2-bit e-ink dithering for CrossPoint `.xtc`/`.xtch`, `.cbz`, and Fixed-Layout `.epub` readers.**

> **Try it in your browser (100% local C11 WebAssembly SIMD128 — zero uploads):** **[komapress.luke.zone](https://komapress.luke.zone)**
> **Self-hosted Suwayomi + CrossPoint Wi-Fi sync server:** **[crosspoint-manga-sync](https://github.com/LWZearfoss/crosspoint-manga-sync)**

`komapress` solves the classic small-screen e-ink manga dilemma: on 3.7"–4.3" e-ink devices (EEGO A4, Xteink X4, Xteink X3), whole-page scaling shrinks dialogue below the Nyquist legibility limit, while 2-bit grayscale refreshes are ~3× slower than native 1-bit B/W page turns. `komapress` keeps your reader **100% upright** and **1-bit instant**, magnifying panels 1.5×–2.45× via single-source C11/WASM Global Dynamic Programming while suppressing halftone Moiré, rescuing isoluminant color titles, and preserving print-sharp speech-bubble lettering.

![komapress before-and-after upright smart-panel e-ink rendering showcase](docs/showcase.png)

> *Sample page rendered 1:1 at native `552×768` 1-bit XTC resolution from **Give My Regards to Black Jack** (ブラックジャックによろしく) by **SHUHO SATO** (佐藤秀峰), official free secondary-use distribution via [densho810.com/free](https://densho810.com/free/).*

---

## Key Features (`v3.0.0`)

- **Optical Print-Quality Hill-Climbing Pipeline (Zero ML Weights Required)**
  - **Periodicity-Gated Screentone Pre-Descreener (`descreen_halftone_u8`, default ON, `--no-descreen`):** Rotation-invariant 16×16 percolation filter + 44-lag 2D periodic lattice verification + 8-direction 1D-stripe guard eliminates Moiré aliasing on `0°`/`30°`/`45°` Ben-Day halftone screentones while leaving 13px speech bubbles, diagonal/2D cross-hatching, stippling, and line art **0.0% untouched** (`+14.4 MB` banded peak C RSS).
  - **Margin-Gated Spine-Shadow Flat-Fielder (`flat_field_spine_u8`, default ON, `--no-flat-field`):** Automatically flattens bright-page physical scanner gutter darkening (recovering panel splits lost to dark spine ramps) while leaving clean digital pages and dark full-bleed borders untouched.
  - **Contrast-Preserving Color Decolorization (`decolorize_contrast_preserving`, default ON, `--no-contrast-color`):** Coarse `64×64` fast pre-check (`0.79 ms` / `0.12 MB` on neutral RGB) rescues isoluminant color typography (e.g., red titles on teal covers) before quantization without distorting normal covers.
  - **Typography-Aware Panel Packing (`--typography-pack`):** Optional enclosed-bubble glyph density estimator enforces a minimum legible glyph height floor per panel while leaving silent action panels untouched.
- **Single-Source Modular C11/WASM Smart-Panel DP Packing & Reading Order (`1–4 panels/screen`)**
  - Closed-form uniform relative magnification solver (`pack_upright_dp_c`) with strict original-page row-affinity (`hstack` only for genuine side-by-side panels, including narrow vertical divider slivers up to 5.5× ratio beside height-aligned partners), intra-screen scale harmony capping (`<= 1.60x`), and quadratic low-fill orphan avoidance.
  - Exact RTL manga & LTR Western comic reading order (`order_panel_boxes_c`), combining strict dual-column **4-koma (yonkoma)** recognition, mirror-symmetric leading-column peeling, establishing background + inset precedence, and a bounded zero-dependency topological DAG (**0 infinite-loop hangs** across 1,842 Manga109 test layouts, **100% RTL ↔ LTR mirror symmetry**).
  - Double-page spread strategies (`--spread-mode split|auto_rotate|upright`): split 2-page spreads and 3-page foldouts along quietest bubble-safe binding seams (horizontal English & vertical Japanese tategaki bubble guards), auto-rotate continuous double-page splashes 90° for +50% scale, or keep upright — plus `--keep-cover-upright` for `landscape_halves` and `auto_rotate` covers.
- **Hardware Bezel, Rounded Corners & CrossPoint Status-Bar Safe Areas**
  - Embeds hardware-verified safe insets directly into device presets (`eego-a4` `{26, 12, 18, 12}` + `+32px` footer corner clearance; `xteink-x4-pro` `{10, 8, 4, 8}`), rotates insets accurately across `landscape_halves` (`cw`/`ccw`), and adds `--status-bar-top` / `--status-bar-bottom` reserves so CrossPoint's native status bar never clips artwork or footers.
- **Unified Multi-Gutter Panel Detection, Jordan-Curve Masks & Pluggable Detector API**
  - 3-pass border-validated XY-cut with speech-bubble & double-bubble neck veto, dual-edge unbroken box-frame veto, full-resolution C11 `cc_label_u8` + `flood_fill_exterior_u8` discrete Jordan-curve 2D CC overlap exclusion masks, Sparse-Radon slanted/diagonal-gutter polygon masking, black/gray flashback gutters, $O(N \log N)$ 2D CC folio pruning, small-angle C11 Q16 deskew (`rotate_small_angle_u8`), and `--skip-blank`.
  - Clean `PanelDetector` protocol + `register_detector()` / `get_detector()` registry (`komapress.detectors`) so external custom or ML panel detectors plug cleanly into the pipeline (`--detector <name>`).
- **1-Bit XTC & Calibrated 5-Mode 2-Bit XTCH Dithering (`csrc/kp_dither.c`)**
  - Supports all 5 dither engines (**`hybrid`**, **`hybrid_ostro`** [Ostromoukhov SIGGRAPH 2001 + Bubble-Clean], **`ostromoukhov`**, **`floyd`**, **`atkinson`**) on **BOTH** 1-bit `.xtc` (`XTG`) and 2-bit 4-level `.xtch` (`XTH`), with multi-level sub-interval normalized Ostromoukhov error diffusion and optional 4-level panel reflectance calibration (`--xth-levels L0,L1,L2,L3`).
- **Multi-Format Comic Inputs, Auto-Metadata & E-Reader Exporters**
  - **Inputs:** **CBZ/ZIP**, **image-based EPUB comics** (exact OPF spine order + SVG `<image>`), **image folders**, **single images**, optional **PDF** (`pip install 'komapress[pdf]'` or `pdftoppm`), and **CBR/RAR** (`pip install 'komapress[cbr]'` or `bsdtar`/`7z`/`unrar`). Auto-reads **`ComicInfo.xml`**, **EPUB OPF**, and **PDF** metadata (`--auto-direction`).
  - **Outputs (`--format xtc|cbz|epub`):** Spec-compliant CrossPoint **`.xtc`/`.xtch`** (with optional `--embed-thumbnail`, `--progress-bar`, and `--page-numbers`), **`.cbz`**, and **Fixed-Layout Pre-Paginated EPUB 3.0**.
- **Single-Source 7-Layer Freestanding C11 Engine (x86-64 AVX2, ARM64 NEON, & WASM SIMD128)**
  - Complete 12-unit C11 engine (`kp_geom.c`, `kp_vision.c`, `kp_image.c`, `kp_preprocess.c`, `kp_veto.c`, `kp_masking.c`, `kp_panels.c`, `kp_pack.c`, `kp_dither.c`, `kp_xtc.c`, `kp_pipeline.c`, `kp_audit.c` — 117 `KP_API` exports in `csrc/include/komapress.h`) with zero duplicated Python or JS algorithmic runtimes, thin ctypes (`_capi.py`) & JS (`web/src/wasm.js`) bindings, prebuilt cross-platform binary wheels (`cibuildwheel` for Linux `x86_64`/`aarch64`, macOS `arm64`/`x86_64`, Windows `AMD64`), and ONE standalone WebAssembly SIMD128 binary (`web/wasm/eink_fast.wasm`) powering the multi-worker browser Web Studio.
  - Passes strict `-Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Wvla` (AVX2, forced scalar, ARM64 NEON, WASM SIMD128), 10 native C11 ASan+UBSan test suites + 17-op standalone fuzzer (`make test-san`), Lean 4 formal proofs (`formal/KomapressModel.lean`), live Playwright Chromium Web Studio E2E, and automated AST architecture & benchmark CI gates.

---

## Architecture

```mermaid
flowchart LR
    A["CBZ / EPUB / PDF / CBR / Folder"] --> B["decode_gray_image<br/>EXIF, I;16+tRNS, Contrast-Preserving Color"]
    B --> C["split_spread_smart / spread_mode<br/>Bubble-safe split or 90 deg auto_rotate"]
    C --> D["prune_page_numbers + flat_field_spine_u8<br/>2D CC Folios, Spine Flattening, Auto-Levels"]
    D --> E["detect_panel_regions / PanelDetector<br/>XY-cut, Jordan-curve 2D CC Masks, Diagonal Radon"]
    E --> F["order_panel_boxes_c + pack_upright_dp_c<br/>Single-Source C11/WASM DAG + Global DP"]
    F --> G["compose_screen_u8<br/>Descreen Halftones + SIMD Lanczos-3 + Safe Insets"]
    G --> H["kp_*.c (C11 / AVX2 / NEON / WASM SIMD128)<br/>5-Mode 1-bit XTG & Calibrated 2-bit XTH"]
    H --> I["CrossPoint .xtc/.xtch, .cbz, EPUB 3.0<br/>Metadata + Progress Bar + 5x7 Page Numbers"]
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

Custom dimensions (`--width W --height H`, including non-divisible-by-8 widths) automatically reset preset bezel insets to `0,0,0,0` unless explicitly set via `--bezel-insets T,R,B,L`.

---

## Performance & Quality Benchmarks

Enforced in CI via `make bench` (`benchmarks/bench_ci.py --check`) and reproducible against academic datasets (Manga109, PopManga, COCO, eBDtheque) via `benchmarks/eval_datasets.py` and RapidOCR via `benchmarks/ocr_eval.py`:

| Metric | Measured (`komapress v3.0.0` C11/AVX2) | Notes |
| :--- | ---: | :--- |
| 1-bit Hybrid Ostromoukhov + Bubble-Clean (`552×768`) | **~1.54 ms / screen** | Runtime AVX2 + Q16 Ostromoukhov + fused LUT; **~5.5 ms** in WASM SIMD128 (`~520 KB` complete single-source C11 engine) |
| 1-bit Serpentine Floyd-Steinberg (`552×768`) | **~1.48 ms / screen** | Fused gamma-LUT + odd-row register bit-packing |
| Freestanding C11 Lanczos-3 resizer (`1000×1400 → 552×768`) | **~1.33 ms / screen** | AVX2, ARM64 NEON & WASM SIMD128 (**~1.48 ms** in WASM SIMD128, `<= 2 LSB` vs Pillow) |
| End-to-end 1-bit Smart-Panel page encode (`1000×1400`) | **~17.7 ms / page** | **7.35 MB** peak Python heap, zero GPU / ML weights required |
| Reading-order DAG (`200` complex interlocking 7-panel pages) | **~1.09 ms total (~5.5 µs / page)** | Single-source C11/WASM `order_panel_boxes_c`; **0 hangs**, **100% RTL↔LTR mirror symmetry** |
| Optical Screentone Descreener (`descreen_halftone_u8`) | **100% halftone / 0.0% art touch** | `45°`/`0°`/`30°` Moiré eliminated; **0.0%** pixels changed on 2D cross-hatching, stippling, and 13px bubbles |

---

## Installation

```bash
pip install .
# Optional PDF / CBR archive support:
pip install ".[pdf,cbr]"
```

Building from source requires a C11 compiler (`gcc`, `clang`, or MSVC); prebuilt wheels for Linux (`x86_64`/`aarch64`), macOS (`arm64`/`x86_64`), and Windows (`AMD64`) are published on tagged releases via `cibuildwheel`.

For local development and testing:

```bash
pip install -e ".[dev]"
make test-san      # Compile and run C11 ASan + UBSan + 512-input fuzz-smoke (AVX2 + scalar)
make test-neon     # Cross-compile ARM64 NEON path (-Wconversion -Wshadow)
make wasm          # Build single standalone SIMD128 web/wasm/eink_fast.wasm
make test          # Run pytest suite
make bench         # Run deterministic performance, complexity & peak-memory gate
make arch          # Run AST architecture, acyclic DAG & hygiene gate
make lint          # Run ruff linter
```

---

## CLI Usage

```bash
# List built-in device presets and accelerator status
komapress devices

# Convert CBZ/EPUB/PDF/CBR chapters with v3.0.0 optical quality, Ostromoukhov hybrid dithering, EEGO A4 bezel safe area, progress bar & page numbers
komapress convert ch01.cbz ch02.cbz -o volume01.xtc --device eego-a4 --dither hybrid_ostro --auto-direction --progress-bar --page-numbers

# Reserve bottom space for native CrossPoint status bar + auto-rotate continuous double-page splashes
komapress convert ch01.cbz -o volume01.xtc --device eego-a4 --status-bar-bottom 24 --spread-mode auto_rotate --keep-cover-upright

# Export 2-bit calibrated 4-level grayscale .xtch with Hybrid Ostromoukhov + PNG visual previews
komapress convert book.epub -o book.xtch --bit-depth 2 --dither hybrid_ostro --xth-levels 0,65,185,255 --preview-dir ./previews --preview-limit 10

# Export smart-panel Fixed-Layout EPUB 3.0 (Kindle / Kobo / Boox / KOReader) or CBZ
komapress convert ch01.cbz ch02.cbz -o volume01.epub --device kobo-clara
komapress convert ch01.cbz ch02.cbz -o volume01.cbz --image-format webp --split-wide-panels

# Inspect and validate an .xtc / .xtch container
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

## License

MIT License — see [LICENSE](LICENSE).
