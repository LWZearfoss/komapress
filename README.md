# komapress

**Upright smart-panel manga & comic encoder for small e-ink screens — freestanding C11 library, CLI, and WebAssembly SIMD128 Web Studio outputting CrossPoint `.xtc`/`.xtch`, `.cbz`, and Fixed-Layout `.epub`.**

> **Try it in your browser (runs 100% locally via WebNN / WebGPU + WebAssembly — nothing is uploaded):** **[komapress.luke.zone](https://komapress.luke.zone)**
> **Self-hosted Suwayomi + CrossPoint Wi-Fi sync server:** **[crosspoint-manga-sync](https://github.com/LWZearfoss/crosspoint-manga-sync)**

Small 3.7"–4.3" e-ink readers (EEGO A4, Xteink X4, Xteink X3) shrink full manga pages until dialogue becomes illegible, while 2-bit grayscale refreshes are noticeably slower than native 1-bit B/W page turns. `komapress` keeps your reader **upright** and magnifies panels **1.5×–2.45×** into crisp 1-bit or 2-bit e-ink pages while suppressing screentone Moiré and keeping speech-bubble lettering sharp.

![komapress before-and-after upright smart-panel e-ink rendering showcase](docs/showcase.png)

> *Sample page rendered 1:1 at native `552×768` 1-bit XTC resolution from **Give My Regards to Black Jack** (ブラックジャックによろしく) by **SHUHO SATO** (佐藤秀峰), official free secondary-use distribution via [densho810.com/free](https://densho810.com/free/).*

---

## Quick Start

**Option 1 — Browser Web Studio (zero install, 100% local):**
Open **[komapress.luke.zone](https://komapress.luke.zone)**, drop a `.cbz`, `.epub`, or folder of page images, pick your e-reader preset, and export `.xtc`, `.xtch`, `.cbz`, or Fixed-Layout `.epub`.

**Option 2 — Native CLI (Linux & macOS):**
```bash
make                                                        # Build libkomapress + komapress CLI
./build/komapress encode ch01.cbz ch02.cbz -o vol01.xtc     # 1-bit CrossPoint XTC (eego-a4 default)
./build/komapress encode ch01.cbz -o vol01.cbz --device kindle-paperwhite  # Pre-cropped CBZ (+ComicInfo.xml)
./build/komapress encode ch01.cbz -o vol01.epub --device kobo-libra        # Fixed-Layout EPUB 3.0
```

---

## Architecture & Features

- **Neuro-Symbolic Variational Quotient-Graph Smart-Panel Engine (`1–6 panels/screen`):**
  Pairs Apache-2.0 4-class instance segmentation (`RTMDet-Ins-960`: panels, speech balloons, text lines, and SFX) with a freestanding C11 **Global Exact-$D_1$ Top-2 Geodesic + Atomic Quotient-Graph Anisotropic TV-L1 Variational Solver** (`kp_segment_ml_masks_u8`), a 10-axis symbolic safety arbiter (`kp_hybrid_arbitrate_u8`), and a multi-scale **2D Dynamic-Programming Packer** (`solo`, `vstack`, `hstack`, mask-isolated native 2D `composite` for overlapping diagonals, overhanging bubbles, and compact 2D clusters, plus 2-row `grid` layouts that scale smoothly from 3.7" pocket e-readers to 6.8" Paperwhite and 10"+ tablets). Speech balloons, dialogue clusters, frame-crossing katakana/SFX, and inter-panel horizontal/vertical gutter translator notes (with furigana/ruby) contract into indivisible atomic supernodes on an anisotropic structure-tensor quotient graph solved by diagonally preconditioned Chambolle-Pock PDHG over the foreground unit simplex — cleanly carving curved character breakouts, nested inset panels, slanted gutters, overhanging bubbles, and margin translator notes with zero dialogue/note bisection, zero erased ink, and exact $D_1$ horizontal mirror symmetry.
  - **Native Hardware Acceleration (`libkomapress_ov` + portable `libkomapress_ort`):** Automatically selects **OpenVINO Fast-120** (Intel AI Boost NPU with `NPU_TURBO` + cached blobs → Intel iGPU → CPU) or **ONNX Runtime Fast-120** (Apple CoreML ANE/Metal → NVIDIA CUDA → AVX2/ARM64 NEON CPU via in-memory C11 protobuf graph trimming), falling back seamlessly to the pure-C11 symbolic engine when weights or accelerators are absent.
  - **Browser Hardware Acceleration (`komapress.luke.zone`):** Automatically selects **WebNN (NPU) → WebNN (GPU) → WebGPU → ORT WASM** alongside single-source freestanding C11 `web/wasm/komapress.wasm` (SIMD128). Both the 41 MB ONNX model weights and pinned `onnxruntime-web` runtime modules/WASM binaries are SHA-256 verified before execution and cached in `CacheStorage` for offline reuse (with optional self-hosted base URL override).
- **Streaming Archive I/O & Multi-Format Export (`.xtc`, `.xtch`, `.cbz`, `.epub`):** Both the native CLI and Web Studio export CrossPoint 1-bit `.xtc`, 2-bit 4-level `.xtch`, `.cbz` with `ComicInfo.xml`, and Fixed-Layout Pre-Paginated `.epub` 3.0. Native CBZ/EPUB inputs stream page-by-page via concurrent `pread()` and write output archives atomically without loading entire multi-hundred-MB volumes into RAM.
- **Double-Page Spread Handling (`--spread-mode split|auto_rotate|upright`):** Splits 2-page spreads and 3-page foldouts along quiet, bubble-safe binding seams, or automatically rotates continuous double-page splashes 90° for extra scale (`--keep-cover-upright` preserves upright covers).
- **Print-Sharp E-Ink Preprocessing:**
  - **Page-Relative Photometry & Substrate Polarity:** Affine-invariant ink/paper canonicalization and Lambertian illumination flattening handle yellowed newsprint, lifted-black night pages, gray flashback gutters, and flatbed scanner shadows without hardcoded gray-level thresholds.
  - **Screentone Moiré Suppression (`--no-descreen`):** Removes periodic halftone Moiré before scaling while leaving line art, cross-hatching, and speech-bubble text sharp.
  - **Spine-Shadow Flat-Fielding (`--no-flat-field`):** Flattens dark binding shadows on physical scans without altering clean digital pages.
  - **Contrast-Preserving Grayscale (`--no-contrast-color`):** Preserves readability on isoluminant color art (such as colored titles on similarly bright backgrounds).
  - **Page Cleanup:** Automatic small-angle deskew, margin folio/page-number pruning, blank flyleaf skipping (`--skip-blank`), and optional typography-aware zoom floors (`--typography-pack`).
- **1-Bit `.xtc` & 2-Bit `.xtch` Dithering:** Five C11 SIMD dither engines (`hybrid_ostro`, `hybrid`, `ostromoukhov`, `floyd`, `atkinson`) supporting both 1-bit XTG and 2-bit 4-level XTH output, with optional 4-level panel reflectance calibration (`--xth-levels L0,L1,L2,L3`).
- **Device Presets & Bezel Safe Areas:** Built-in geometry and physical bezel safe insets for EEGO A4, Xteink X4 / X4 Pro / X3, Kindle, and Kobo, plus top/bottom CrossPoint status-bar reserves.
- **Single-Source Freestanding C11 Core:** All photometry, preprocessing, variational quotient-graph segmentation, reading order, DP packing, resizing, dithering, overlays, and XTC serialization live in 12 strictly acyclic C11 units across 5 architectural layers compiled for x86-64 AVX2, ARM64 NEON, and WebAssembly SIMD128.

---

## Pipeline Overview

```mermaid
flowchart LR
    A["CBZ / ZIP / EPUB / Folder<br/>(Streaming pread)"] --> B["Decode & Grayscale<br/>Contrast-Preserving Color"]
    B --> C["Spread Handling<br/>Bubble-Safe Split or Auto-Rotate"]
    C --> D["Page Cleanup<br/>Photometry, Deskew, Folio Pruning & Spine Flat-Field"]
    D --> E["Neuro-Symbolic Segmentation<br/>RTMDet-Ins-960 + C11 Variational TV-L1 & 10-Axis Arbiter"]
    E --> F["Reading Order & Packing<br/>RTL/LTR DAG Order + Upright DP Layout"]
    F --> G["Resize & Descreen<br/>Halftone Suppression + Lanczos-3 + Safe Insets"]
    G --> H["E-Ink Rendering<br/>1-Bit XTG / 2-Bit XTH / Grayscale PNG"]
    H --> I["Export<br/>.xtc / .xtch / .cbz / .epub (CLI & Web Studio)"]
```

---

## Built-in Device Presets

26 built-in presets (`komapress devices`) with exact FreeInk SDK hardware bezel safe insets (`T, R, B, L` in px):

| Preset | Resolution | PPI | Bezel Safe Insets (T,R,B,L) | Device |
| :--- | :--- | ---: | :--- | :--- |
| `eego-a4` *(default)* | `552 × 768` | 238 | `24, 8, 16, 8` (+40px corner) | EEGO A4 / A4 Lite (3.98" CrossPoint) |
| `xteink-x4` | `480 × 800` | 219 | `9, 3, 3, 3` | Xteink X4 (4.3" CrossPoint) |
| `xteink-x4-pro` | `480 × 800` | 219 | `9, 7, 3, 7` | Xteink X4 Pro / X4 Classic (4.3" CrossPoint) |
| `xteink-x3` | `528 × 792` | 259 | `9, 3, 3, 3` | Xteink X3 (3.7" CrossPoint) |
| `metalio-eink4-plus` | `684 × 1216` | 300 | `2, 2, 12, 2` | Metalio E-Ink4 Plus |
| `metalio-eink4` | `480 × 800` | 233 | `9, 3, 3, 3` | Metalio E-Ink4 |
| `m5stack-papermono` | `480 × 800` | 233 | `9, 7, 3, 7` | M5Stack PaperMono |
| `m5paper` | `540 × 960` | 235 | `9, 3, 3, 3` | M5Paper / M5PaperS3 |
| `lilygo-t5s3` | `540 × 960` | 235 | `9, 8, 3, 8` | LilyGo T5 E-Paper S3 Pro |
| `waveshare-397` | `480 × 800` | 233 | `9, 3, 3, 3` | Waveshare 3.97" / Sticky / Picco |
| `onepage` | `480 × 800` | 233 | `none` | OnePage |
| `kindle-basic` / `paperwhite` / `paperwhite-12` / `scribe` | `1072×1448` – `1860×2480` | 300 | `none` | Kindle 6" / 6.8" / 7" / Scribe 10.2" |
| `kobo-clara` / `libra` / `sage` / `elipsa` | `1072×1448` – `1404×1872` | 227–300 | `none` | Kobo Clara / Libra / Sage / Elipsa 2E |
| `boox-palma` / `page` / `go-103` | `824×1648` – `1860×2480` | 300 | `none` | BOOX Palma / Page / Go 10.3 |
| `pocketbook-era` / `inkpad-4` | `1264×1680` / `1404×1872` | 300 | `none` | PocketBook Era / InkPad 4 |
| `remarkable-2` / `remarkable-paper-pro` | `1404×1872` / `1620×2160` | 226–229 | `none` | reMarkable 2 / Paper Pro |

---

## Performance

Measured on x86-64 (AVX2) and browser WebAssembly (SIMD128):

| Operation | Measured | Notes |
| :--- | ---: | :--- |
| 1-bit Hybrid Ostromoukhov (`552×768`) | **~2.3 ms / screen** | Native C11 AVX2 (~5.0 ms in browser WASM SIMD128) |
| 1-bit Floyd-Steinberg (`552×768`) | **~1.5 ms / screen** | Serpentine error diffusion + bit-packing |
| Lanczos-3 downscale (`1000×1400 → 552×768`) | **~1.3 ms / screen** | Native AVX2 / ARM64 NEON (~1.25 ms in WASM SIMD128) |
| Variational TV-L1 Partition (`6-panel 1000×1400`) | **~45 ms / page** | Global Top-2 Geodesic + Atomic Quotient-Graph PDHG |
| Clean-Gutter 1-bit Smart-Panel (`1000×1400`) | **~20 ms / page** | End-to-end C11 pipeline (~85 MB peak RSS incl. HiDPI) |
| HiDPI Descreen + Smart-Panel (`2400×3600`) | **~210 ms / page** | Banded 2D-lattice descreening + Lanczos-3 + Hybrid Ostromoukhov |
| Neuro-Symbolic Hybrid (`1000×1400`, Intel NPU) | **~290 ms / page** | OpenVINO Fast-120 NPU (~165 ms) + Variational TV-L1 (~125 ms) |

---

## Building & Installing

Requires a C11 compiler (`gcc` or `clang`), `libpng`, `zlib`, and optionally `libjpeg` and `libwebp`:

```bash
# Build static core (libkomapress_core.a), shared library (libkomapress.so), and CLI (komapress)
make

# Optional: build native OpenVINO Intel NPU/iGPU/CPU backend (libkomapress_ov.so)
make openvino OV_ROOT=/opt/intel/openvino/runtime

# Optional: build portable ONNX Runtime CoreML/CUDA/CPU backend (libkomapress_ort.so/.dylib)
make ort ORT_ROOT=/usr/local   # On macOS with Homebrew: `brew install onnxruntime && make ort`

# Install headers, libraries, and CLI to /usr/local
sudo make install
```

### Neural Model Weights (Apache-2.0)

Download and SHA-256 verify the official `RTMDet-Ins-960` weights once for native hybrid acceleration (or let the Web Studio download and cache them automatically in your browser):

```bash
mkdir -p ~/.cache/komapress/models
curl -fsSL -o ~/.cache/komapress/models/rtmdet-manga-layout-960.onnx \
  https://huggingface.co/fumetodev/rtmdet-manga-layout-onnx/resolve/main/rtmdet-manga-layout-960.onnx
echo "5b3135c6b038926d7291629e4dca6fbeeec68e4710537f2a65b20d695942d60e  $HOME/.cache/komapress/models/rtmdet-manga-layout-960.onnx" | sha256sum -c -
```

---

## CLI Usage

```bash
# Show version and list built-in device presets
komapress version
komapress devices

# Encode chapters (CBZ / ZIP / EPUB / image folders) into 1-bit XTC (defaults to eego-a4 preset)
komapress encode ch01.cbz ch02.cbz -o volume01.xtc \
  --device eego-a4 --dither hybrid_ostro --progress-bar --page-numbers --cache-dir ~/.cache/komapress/ch

# Encode 2-bit 4-level grayscale .xtch with Intel NPU (OpenVINO) or Apple CoreML / CPU (ONNX Runtime)
komapress encode ./chapter_dir -o volume01.xtch --device eego-a4 --bit-depth 2 --backend auto --workers 4

# Export pre-cropped .cbz (+ ComicInfo.xml) or Fixed-Layout Pre-Paginated .epub 3.0 for Kindle / Kobo / tablets
komapress encode ch01.cbz ch02.cbz -o volume01.cbz --device kindle-paperwhite --title "Volume 1" --author "Author"
komapress encode ch01.cbz ch02.cbz -o volume01.epub --device kobo-libra --title "Volume 1" --publisher "Press" --lang ja

# Audit panel segmentation quality on a single page (symbolic, OpenVINO, or ONNX Runtime)
komapress audit page01.png --device eego-a4 --model ~/.cache/komapress/models/rtmdet-manga-layout-960.onnx

# Inspect an .xtc / .xtch volume
komapress inspect volume01.xtc
```

---

## C11 Library API

```c
#include "komapress.h"

kp_config_t cfg;
kp_config_default(&cfg);
cfg.dither_mode = 4; /* hybrid_ostro */
cfg.progress_bar = 1;
cfg.page_numbers = 1;

/* Optional OpenVINO / ONNX Runtime RTMDet-Ins-960 detector (NULL uses clean-gutter prior) */
kp_rtmdet_t *det = kp_rtmdet_create(NULL, "AUTO", NULL, 4, 1);

kp_blob_list_t blobs = {0};
kp_encode_chapter_cached("chapter_01.cbz", "./cache", &cfg, det, 4, 1, &blobs);

/* Serialize blobs to .xtc via kp_xtc_build_file(...),
 * or render upright canvases via kp_encode_chapter_canvases(...) + kp_cbz_build_file(...) / kp_epub_build_file(...) */
kp_blob_list_free(&blobs);
kp_rtmdet_destroy(det);
```

---

## Verification & Development

`komapress` uses an 8-layer verification stack with clear scope boundaries: **Layers 1–4** machine-check core mathematical, photometry, geodesic, PDHG, and container/memory-bounds kernels via Lean 4 (`0 sorry`, `0 axiom`), dual Z3/`cvc5` SMT-LIB2 proofs, 10 CBMC bit-exact C11 symbolic harnesses, and a 24,000-vector Lean↔C11 differential oracle; **Layers 5–8** verify the full end-to-end C11 segmentation, packing, host codec, and CLI pipelines with synthetic regression suites, metamorphic fuzzing, strict multi-engine static analysis (GCC `-fanalyzer` with leak & uninitialized-value checks enabled, `cppcheck`, Clang `--analyze`), ASan/UBSan, a 136-mutant 100%-kill audit, and browser WASM/Playwright E2E tests:

```bash
make test       # All 11 native C11 core, host runtime & CLI test suites
make test-san   # ASan + UBSan + float-cast-overflow (AVX2 + scalar) + CLI + fuzz smoke
make test-neon  # ARM64 NEON freestanding cross-compilation check
make wasm       # Rebuild WebAssembly SIMD128 binary (web/wasm/komapress.wasm)
make formal     # Lean 4 + Dual Z3/cvc5 SMT + 10 CBMC harnesses + 24k-vector Lean<->C11 diff + 136-mutant audit
make analyze    # Strict GCC -fanalyzer + cppcheck + Clang --analyze (core + host)
make bench      # Performance, complexity-scaling & peak-RSS benchmark budgets
make arch       # Acyclic 5-layer DAG, freestanding purity, Lean purity & hygiene gate
node tests/test_wasm_parity.mjs          # Browser WASM SIMD128, Native CLI parity & heap leak check
node tests/e2e/test_web_studio.spec.mjs  # Headless Chromium Playwright E2E
```

---

## License

MIT License — see [LICENSE](LICENSE).
