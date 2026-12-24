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
  - Handles both continuous ultra-tall webtoons (full-width Suri strips) and guttered long-form webtoons/notes via **content-aware horizontal gutter snapping** (zero duplicate overlap ink & zero sliced text lines).
  - Optional `whole` and `landscape_halves` (`cw`/`ccw`) layout modes.
- **Hardware Bezel & Rounded-Corner Safe Areas (`--bezel-insets`, `--footer-corner-pad`)**
  - Many micro e-ink panels physically recess the outer pixel rows/columns behind the plastic bezel and rounded screen corners while raw XTC viewers render 1:1 to `(0, 0)` (for example, CrossPoint/Free-Ink `BoardConfig` measures `{24, 8, 16, 8}` + `40px` bottom corner radius on the **EEGO A4** and `{9, 7, 3, 7}` on the **Xteink X4 Pro**).
  - `komapress` embeds hardware-verified safe insets directly into device presets (`eego-a4` `{26, 12, 18, 12}` + `+32px` footer corner clearance; `xteink-x4-pro` `{10, 8, 4, 8}`), rotates insets accurately across `landscape_halves` (`cw`/`ccw`), keeps the native framebuffer exact (`552×768` / `480×800`), and exposes `--bezel-insets T,R,B,L` / `--footer-corner-pad N` (plus a **Hardware bezel safe area** toggle in Web Studio).
- **Unified Multi-Gutter Panel Detection & Scan Rescue**
  - **White gutters & scale-invariant geometry:** 3-pass border-validated XY-cut with **local-span Mode 2 speech-bubble & double-bubble neck veto**, **dual-edge unbroken box-frame veto** (never splits interior white doorways or bubbles inside a single boxed panel), **stepped-panel AA-resilient gutter footnote transfer**, **iterative closest-first floating diagram/orphan absorption**, and C-accelerated 8-connected component splitting with continuous resolution-invariant geometry across 450px–4000px scans.
  - **Discrete Jordan-curve 2D CC overlap masking:** Full-resolution C11 `cc_label_u8` + `flood_fill_exterior_u8` exclusion masks cleanly separate overlapping stepped, L-shaped, slanted, and protruding-speech-bubble panels with **zero** cross-panel bleed and **zero** lost ink.
  - **Slanted / diagonal-gutter polygon masking:** Fast Sparse-Radon slanted-gutter detection with dual straight-border & parallelism verification (rejecting diagonal swords, speedlines, and splashes) + Sutherland-Hodgman polygon masking (`--no-diagonal-panels` to disable) so slanted panels zoom cleanly with **zero** neighbor triangle bleed.
  - **Wide panoramic panel sub-splitting (`--split-wide-panels`):** Optional bubble-safe sub-splitting of ultra-wide panoramic panels (`2.2:1–5:1`) into zoomed RTL/LTR halves.
  - **Black & Gray flashback gutters:** Solid black gutters (`bg=0` sleek letterboxing) with white-on-black chapter typography protection, post-validation dark-column sub-splitting, and perimeter-verified gray-gutter flashbacks.
  - **2D CC folio pruning, mixed-polarity margin trim & blank-page filtering:** Automatically strips floating print page numbers (`--no-prune-folios` to disable) via 2D connected components even beside protruding speech bubbles (immune to 1–4px scanner spine lines while preserving bleeding SFX and cover credits), trims per-edge opposite-polarity scanner bars and 2D-scattered margin dust, plus optional `--skip-blank` filtering for empty scanner separators.
  - **Magi-Inspired Zero-Dep Reading-Order Engine (`order_panel_boxes`):** Combines strict dual-column **4-koma (yonkoma)** recognition, mirror-symmetric leading-column peeling, establishing background + inset precedence, and a bounded zero-dependency topological DAG with local H/V cut resolution (zero `shapely`/`networkx` deps, exact RTL ↔ LTR mirror symmetry, and **0 infinite-loop hangs** vs 32 hangs in Magi CVPR 2024 `sort_panels` across 1,842 Manga109 test layouts).
  - **Pluggable Panel Detector Architecture (`komapress.detectors`):** Clean `PanelDetector` protocol + `register_detector()` registry with `"classical"` default and optional `"onnx"` neural backend supporting YOLOv5/v8/v11, pre-NMS `xyxy`, and **Magi / RT-DETR `(logits, pred_boxes)` multi-output ONNX models** (`--detector onnx --model path.onnx`, `pip install 'komapress[onnx]'`) — automatically enhanced with C11 Jordan-curve 2D CC overlap exclusion masks!
- **Ostromoukhov & Hybrid 1-bit Tone + Text Renderers (`csrc/eink_fast.c`)**
  - **Hybrid Floyd-Steinberg (`--dither hybrid`, default)** & **Hybrid Ostromoukhov (`--dither hybrid_ostro`)**: Canonical Ostromoukhov (SIGGRAPH 2001 `varcoeffED.c`) variable-coefficient 2-register-carry dithering delivers smooth, worm-free blue-noise gradients while L1-cache-streaming dark-ink-gated **Bubble-Clean** sharpens small speech-bubble lettering (`!`, `?`, `i` dots) and white-on-black text with **zero** corruption of pale halftone screentones.
  - Also supports pure **Ostromoukhov** (`--dither ostromoukhov`), pure **Serpentine Floyd-Steinberg** (`--dither floyd`), true **Serpentine Bill Atkinson** (`--dither atkinson`), and native **2-bit 4-level grayscale `.xtch` (`XTH`)**.
- **Multi-Format Comic Inputs, Auto-Metadata & E-Reader Exporters**
  - **Inputs:** Reads **CBZ/ZIP**, **image-based EPUB comics** (exact OPF spine reading order + SVG `<image>` support, zero extra dependencies), **image folders**, **single images**, plus optional **PDF** (`pip install 'komapress[pdf]'` or `pdftoppm`) and **CBR/RAR** (`pip install 'komapress[cbr]'` or `bsdtar`/`7z`/`unrar`). Auto-reads **`ComicInfo.xml`**, **EPUB OPF**, and **PDF** metadata (`--auto-direction`).
  - **Outputs (`--format xtc|cbz|epub`):** Native CrossPoint **`.xtc`/`.xtch`** (with optional `--embed-thumbnail` 1-bit cover thumbnail at `thumbOffset`), **`.cbz`** (with embedded `ComicInfo.xml` & chapter bookmarks), and **Fixed-Layout Pre-Paginated EPUB 3.0** (`rendition:layout=pre-paginated`, `page-progression-direction="rtl"|"ltr"`, `nav.xhtml` + `toc.ncx` for Kindle, Kobo, Boox, KOReader, and Apple Books).
- **Strict CrossPoint v2.1.0 Binary Codec, Progress Bar, Synthetic Page Numbers & Automated QA Audit (`komapress.audit`)**
  - Byte-for-byte compliant `.xtc`/`.xtch` writer and spec-verifying inspector (`komapress inspect`) with explicit RTL/LTR `readDirection`, 1-based chapter TOC records, full 256-byte metadata, and atomic writes.
  - Optional **stamped reading progress bar** (`--progress-bar`) and **crisp 5×7 pixel-font page numbers** (`--page-numbers`, e.g. `42/635` with white contrast halo) patched directly onto XTG/XTH bitplanes (zero cache invalidation!) across portrait and rotated `landscape_halves` (`cw`/`ccw`), respecting hardware bezel & rounded-corner safe areas.
  - Built-in 10-metric automated layout & decoded-XTC QA engine (`komapress.audit` + `benchmarks/audit_corpus.py`) verifying zero bisected bubbles, zero unmasked duplicate overlap, ink conservation, reading-order mirror symmetry, 1-bit stroke survival, centering, and footer clearance.
- **High-Throughput AVX2 / C11 Engine, Multi-Core Parallelism & Parallel WASM Web Studio (`v2.3.0`)**
  - Compiles cleanly with `-O3 -std=c11 -Wall -Wextra -Werror` and passes AddressSanitizer + UndefinedBehaviorSanitizer with zero leaks or UB. Runtime-dispatched **256-bit AVX2** accelerates Bubble-Clean (>10×), unified `H→V` separable Lanczos-3/Keys-Bicubic resizing (`1.29 ms`), and `box_project_u8` while staying **100% bit-exact** across x86-64 AVX2, ARM64, freestanding `wasm32` (`23.7 KB`), and pure-NumPy fallback.
  - Zero-copy `uint8` pipeline, Q16 integer Ostromoukhov error diffusion, fused gamma-LUT dithering, C11 Sparse-Radon & bilinear skew scoring, and $O(N \log N)$ sweep-line folio clustering eliminate all quadratic bottlenecks.
  - Multi-core process + page-level parallelism in CLI (`-j/--workers`, auto-scaled across chapters & pages) and `encode_chapter_source(..., workers=N)`, plus a multi-worker C11-WASM pool in the static Web Studio.

---

## Architecture

```mermaid
flowchart LR
    A["CBZ / EPUB / PDF / CBR / Folder"] --> B["decode_gray_image<br/>EXIF, I;16+tRNS, RGBA/P+tRNS"]
    B --> C["split_spread_smart<br/>Quietest fold + 1.2% art overlap"]
    C --> D["prune_page_numbers &amp; normalize_levels<br/>Folio pruning, O(256) LUT + dark-sky floor"]
    D --> E["detect_panel_regions<br/>XY-cut, 8-CC Jordan-curve masks, Diagonal Radon, ONNX"]
    E --> F["pack_upright_dp<br/>Closed-form Global DP (1–4 panels)"]
    F --> G["compose_screen<br/>Polygon + 2D CC Exclusion Masks + Lanczos"]
    G --> H["eink_fast.c (C11)<br/>Ostromoukhov / Hybrid 1-bit XTG / 2-bit XTH"]
    H --> I["CrossPoint .xtc/.xtch, .cbz, EPUB 3.0<br/>Metadata + Progress Bar + 5×7 Page Numbers"]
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

Enforced in CI via `make bench` (`benchmarks/bench_ci.py --check`) and reproducible against academic datasets (Manga109, PopManga, COCO, eBDtheque) via `benchmarks/eval_datasets.py`:

| Metric | Measured (`komapress v2.3.0` C11/AVX2) | Notes |
| :--- | ---: | :--- |
| 1-bit Hybrid Ostromoukhov + Bubble-Clean (`552×768`) | **~1.27 ms / screen** | Runtime AVX2 + Q16 Ostromoukhov + fused LUT; **5.8 ms** in browser WASM (`23.7 KB`) |
| 1-bit Serpentine Floyd-Steinberg (`552×768`) | **~1.49 ms / screen** | Fused gamma-LUT + odd-row register bit-packing |
| Freestanding C11 Lanczos-3 resizer (`1000×1400 → 552×768`) | **~1.29 ms / screen** | AVX2 unified `H→V`, bit-exact across AVX2/ARM/WASM (`<= 1 LSB` vs Pillow) |
| Full-resolution C11 `cc_label_u8` / `flood_fill_exterior_u8` (`1000×1400`) | **~10.6 ms / ~0.34 ms** | Exact discrete Jordan-curve 2D CC overlap masking |
| End-to-end 1-bit Smart-Panel page encode (`1000×1400`) | **~16.8 ms / page** | **7.35 MB** peak Python heap, zero GPU / ML weights required |
| Full 10-chapter volume CLI (`225` real manga pages, `664` screens, `33.6 MB` `.xtc`) | **~1.05 s total (~632 screens/s)** | **~7.0× faster** than `v2.2.0`; single 41-page chapter in **0.31 s** |
| Reading-order DAG (`1,842` Manga109 test layouts, `10,791` panels) | **~62 µs / page** | **0 hangs** (vs 32 infinite-loop triggers in Magi `sort_panels`), **100% RTL↔LTR mirror symmetry**, `0.98+` Kendall-τ |
| Large-scale library QA audit (`40` series, `6,225` pages, `13,027` screens) | **0 bisected bubbles · 0 dup overlaps** | `1.000` p01 stroke survival, `0` order inversions, `0` footer text collisions |
| Full synthetic, metamorphic, parity & fuzz test suite (288 tests) | **~7.0 s** | Native C11/AVX2 + bit-exact pure-NumPy + WASM + $O(N \log N)$ scaling verified |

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
make bench         # Run deterministic performance, complexity & peak-memory gate
make arch          # Run AST architecture, acyclic DAG & hygiene gate
make lint          # Run ruff linter
```

---

## CLI Usage

```bash
# List built-in device presets and accelerator status
komapress devices

# Convert CBZ/EPUB/PDF/CBR chapters with Ostromoukhov hybrid dithering, EEGO A4 bezel safe area, progress bar & page numbers
komapress convert ch01.cbz ch02.cbz -o volume01.xtc --device eego-a4 --dither hybrid_ostro --auto-direction --progress-bar --page-numbers

# Override or disable hardware bezel safe insets explicitly
komapress convert ch01.cbz -o volume01.xtc --device eego-a4 --bezel-insets 0,0,0,0 --footer-corner-pad 0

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
