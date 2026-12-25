# Engineering & Quality Standards (`komapress`)

This document encodes the engineering principles, review architecture, and testing invariants expected for every non-trivial change to `komapress`.

---

## 1. Core Architectural Philosophy

1. **First-Principles Invariants Over Heuristic Patches:**
   - Never layer ad-hoc threshold tweaks to silence one failing page or test. Always ask *what geometric, typographic, or physical invariant was violated*, and express the fix as a clean, composable predicate or structural property.
   - Examples:
     - **Conservation of Ink:** No panel split may silently drop floating dialogue, narration, or margin notes (both fractional and absolute crisp-ink caps apply).
     - **Universal Veto Invariant:** No candidate cut, rescued footnote seam, or CC boundary may bypass the speech-bubble / typography veto gate.
     - **Idempotency & Zero-Copy Fast Paths:** Preprocessing stages (`trim_margins`, `prune_page_numbers`) must be idempotent (`f(f(x)) == f(x)`) and avoid unnecessary full-frame copies on clean inputs.
     - **Scale-Invariance & Dimensionless Thresholds:** Never rely on brittle fixed pixel counts in core geometric algorithms; express clearances, border bands, and size bounds as dimensionless fractions of page/panel scale (validated via `0.55x..2.5x` multi-DPI metamorphic tests) and adaptive photometric statistics.
2. **Clean Modular Decomposition & Anti-Entropy Discipline:**
   - Keep geometric predicates orthogonal and readable (small focused helpers rather than 250-line monolithic branches).
   - Actively fight code entropy: whenever a bug fix tempts you to stack another conditional onto an existing heuristic, pause and simplify or unify the underlying model instead.
   - Maintain shared constants (e.g., `WEBTOON_ASPECT_RATIO`) and single-responsibility modules.
3. **Single-Source 7-Layer C11 Engine + Cross-Runtime Parity (Native x86-64 AVX2, ARM64 NEON, & WASM SIMD128):**
   - ALL algorithmic logic lives in ONE 12-unit, strictly acyclic 7-layer freestanding C11 library (`csrc/include/komapress.h`, 117 `KP_API` exports):
     - **L0 Foundation:** `csrc/kp_internal.h`, `csrc/wasm_runtime.c`
     - **L1 Kernels:** `csrc/kp_geom.c` (1D runs, borders, polygons), `csrc/kp_vision.c` (CCL, morphology, Radon, folio clustering), `csrc/kp_image.c` (Lanczos-3, descreen, flat-field, levels, trimming)
     - **L2 Preprocessing:** `csrc/kp_preprocess.c` (deskew, spread splitting, 2D CC folio pruning)
     - **L3 Vetoes & Masking:** `csrc/kp_veto.c` (bubble/frame/neck vetoes), `csrc/kp_masking.c` (Jordan-curve overlap exclusion, footnotes, seam-overhang rescue)
     - **L4 Detection:** `csrc/kp_panels.c` (3-pass XY-cut, 8-CC pinwheels, diagonal Radon cuts, Suri webtoon strips)
     - **L5 Packing, Rendering & Container:** `csrc/kp_pack.c` (reading-order DAG, Global DP packer, compositor, landscape slicer), `csrc/kp_dither.c` (5-mode 1-bit/2-bit dithering, overlays), `csrc/kp_xtc.c` (XTC/XTCH container codec & validator)
     - **L6 Pipeline & QA:** `csrc/kp_pipeline.c` (device presets, `kp_process_page_u8`), `csrc/kp_audit.c` (10-axis orthogonal QA auditor & scorer)
   - Compiled to mandatory native wheels (`x86-64` AVX2 + `ARM64` NEON) and ONE standalone WebAssembly SIMD128 binary (`web/wasm/eink_fast.wasm`). Python (`src/komapress/`) and Browser JS (`web/src/`) are thin I/O, CLI, archive, and UI shells over the C11 engine.
   - Whenever an algorithm change alters rendered `.xtc`/`.xtch` bytes, bump the `EncoderConfig.cache_signature()` epoch prefix (e.g., `kp5:` -> `kp6:`) so downstream caches invalidate deterministically.

---

## 2. Implementer–Critic–Judge Multi-Agent Development Loop

Every significant algorithmic or release change must pass an iterative **Implementer -> Multi-Agent Review Council -> Cold-Context Final Judge** loop until the Judge issues a clean **PASS**:

1. **Implementer:** Designs and implements first-principles changes, unit tests, and cross-runtime parity updates.
2. **Multi-Agent Review Council (run independently / in parallel):**
   - **Cold-Context Edge-Case Reviewer:** Inspects the diff with zero prior context to hunt for subtle boundary bugs, `NaN`/empty-slice crashes, scale failures, and unintended regressions.
   - **Adversarial Fuzz & Stress-Test Engine Author:** Writes deterministic, seeded combinatorial fuzz tests that simultaneously compose multiple real-world hazards (yellowed scans + dust + spine shadows + footnotes + borderless bubbles + vertical margin notes + diagonal gutters + dark flashbacks).
   - **Adversarial Test & Gap Auditor:** Audits *all* tests (including the fuzzer's tests) to verify assertions genuinely test intended behavior—eliminating tautologies, over-permissive bounds, flaky randomness, or missing negative controls.
   - **Performance & Benchmark Auditor:** Benchmarks before vs. after across synthetic worst cases and multi-page pipelines, flagging quadratic complexity traps (`O(H^2 W)`, `O(O K^2)`), avoidable `float64` upcasts, and peak-RAM regressions.
   - **Code Architecture & Entropy Auditor:** Continuously guards against codebase degradation into spaghetti—flagging heuristic creep, deeply nested conditionals, magic pixel thresholds, duplicated logic across Python/JS/C, oversized functions, leaky abstractions, dead code, typing drift, and cache-invalidation hygiene, and recommending concrete structural simplifications before merge.
   - **Independent Visual QA Auditor (local only, never committed):** Renders side-by-side source-vs-output contact sheets across diverse real manga styles and visually inspects them for clipping, off-center framing, missed/false folios, blank pages, or mis-split panels.
3. **Cold-Context Final Judge:** Runs in a fresh, zero-history context after all council findings are fixed, executes the full verification suite, audits `git status` and `git diff`, and issues a strict **PASS / FAIL** release gate.

---

## 3. Testing Doctrine

Tests combine five complementary layers — with ALL algorithmic, mathematical, and regression suites written natively in C11 (`csrc/tests/`), and Python/Node suites testing I/O boundaries and cross-runtime parity:

1. **Native C11 Unit, Regression & Metamorphic Suites (`csrc/tests/*.c` under `make test-san`):** 10 standalone ASan+UBSan suites (`test_foundation`, `test_dither_and_overlay`, `test_vision_and_image`, `test_preprocess`, `test_veto_and_mask`, `test_panels_and_diagonal`, `test_layout_and_pack`, `test_xtc_codec`, `test_audit_and_regress`, `test_metamorphic_fuzz`) + 17-op standalone fuzzer (`csrc/fuzz_eink_fast.c`), verified on BOTH AVX2 and forced scalar (`-DKP_DISABLE_AVX2`).
2. **Metamorphic & Formal Invariants (`csrc/tests/test_metamorphic_fuzz.c` & `formal/KomapressModel.lean`):**
   - Lean 4 machine-checked proofs for DAG totality/acyclicity, mirror symmetry, DP optimality, ink conservation, and bezel bounds;
   - Idempotency (`trim_margins(trim_margins(x)) == trim_margins(x)`), outer margin shift invariance, DPI scale invariance, RTL <-> LTR mirror symmetry, and 500-seed property fuzzing.
3. **Cross-Runtime WASM & Python↔JS Differential Parity (`tests/test_wasm_parity.mjs`, `tests/test_py_js_parity.py`, `tests/e2e/test_web_studio.spec.mjs`):** Exact parity between native C11 and freestanding `wasm32` SIMD128, including a 50-page sequential bounded-heap zero-leak test (`wasm_active_bytes() === 0`).
4. **Python Boundary & Archive Security (`tests/test_*.py`):** Pillow 16-bit/tRNS/EXIF/CMYK decoding, ZIP decompression bomb / percent-encoded EPUB / duplicate-entry security, streaming disk `inspect_xtc`, CLI/CBZ/EPUB exporters, custom detector plugins, and benchmark dataset loaders.
5. **Copyright & Privacy Hygiene:** **Never** commit copyrighted manga images, personal file paths, hostnames, or private identifiers into git. All tests in the repository must use purely synthetic procedural fixtures.

---

## 4. Required Verification Gate Before Commit / Tag

Every commit or release tag must pass all 9 CI checks cleanly:

1. Strict C11 compilation (`-std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow`, both AVX2 & `-DKP_DISABLE_AVX2` scalar) + ARM64 NEON cross-compile (`make test-neon`)
2. AddressSanitizer + UndefinedBehaviorSanitizer + 512-input fuzz-smoke (`make test-san`)
3. Mandatory C11 `pytest` (100% green)
4. `ruff check src tests benchmarks scripts` & `mypy src` (zero errors)
5. Wheel & sdist build + clean sdist install smoke test
6. Browser WebAssembly SIMD128 & JS parity check (`make wasm` + `node tests/test_wasm_parity.mjs` + `tests/test_py_js_parity.py`)
7. Live Playwright Chromium E2E (`node tests/e2e/test_web_studio.spec.mjs`)
8. Performance, complexity-scaling & peak-memory benchmark gate (`make bench` / `python benchmarks/bench_ci.py --check`)
9. Code architecture, acyclic DAG & hygiene gate (`make arch` / `python scripts/check_architecture.py`)
