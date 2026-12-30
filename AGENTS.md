# Engineering & Quality Standards (`komapress`)

This document encodes the permanent engineering principles, mandatory adversarial review loops, formal verification standards, visual QA stress-testing doctrine, and testing invariants enforced for every non-trivial change to `komapress`. These rules are automatically loaded by the agent harness and guarded by `tools/check_architecture.c` (`make arch`).

---

## 1. Core Architectural Philosophy

1. **First-Principles Mathematical Invariants Over Heuristic Patches:**
   - Never layer ad-hoc threshold tweaks or special-case pixel patches to silence one failing page or test. Always pause, step back from first principles, identify *what geometric, topological, typographic, or physical invariant was violated*, and formalize the fix as a clean, composable mathematical predicate.
   - Core invariants (machine-checked across an **8-layer formal & meta-verification stack**: Layer 1 pure Lean 4 `formal/KomapressModel.lean` with zero `sorry`/`admit`/`axiom`/`native_decide`/`partial`/`unsafe`/`implemented_by`/`extern`; Layer 2 Dual Z3 + `cvc5` SMT-LIB2 exhaustive audit & certified margin proofs `formal/smt/*.smt2` + `formal/smt_audit.c`; Layer 3 CBMC bit-exact C11 symbolic model checker `formal/cbmc_harnesses.c`; Layer 4 Lean 4↔C11 24,000-vector executable differential oracle `formal/LeanOracle.lean` + `formal/diff_lean_c11.c`; Layer 5 comprehensive synthetic variational & boundary regression matrix `tests/test_variational_segment.c` + `tests/test_audit_and_regress.c`; Layer 6 randomized metamorphic fuzzer `tests/test_metamorphic_fuzz.c`; Layer 7 multi-engine static symbolic path analysis `make analyze` — GCC `-fanalyzer`, `cppcheck`, Clang `--analyze`; Layer 8 automated 100%-kill mutation audit `formal/mutation_audit.c`):
     - **Global Exact-$D_1$ Top-2 Geodesic + Atomic Quotient-Graph Anisotropic TV-L1 Partitioning (`src/kp_seg_atoms.c`, `src/kp_seg_walls.c`, `src/kp_segment.c`):** `kp_segment_ml_masks_u8` contracts speech balloons, dialogue clusters, frame-crossing katakana/SFX (via exact `int32` Meijster $L_2^2$ Euclidean morphological opening + straight-border peeling), and inter-panel horizontal/vertical gutter translator notes (via exact-$D_1$ 2D character-cell consolidation, 4-neighbor continuity-cut chains, ruby absorption, and single-criterion Gestalt H-vs-V block arbitration) into indivisible atomic supernodes, snaps drawn frame borders and completes enclosed cavities with 2.5D inset precedence, computes exact commutative Top-2 anisotropic geodesics (base step strictly bounded in `[1, 1678]`, with closed-wall apron barrier `<= 3878 < 4096` for zero Dial ring aliasing), and minimizes a strictly convex anisotropic TV-L1 energy over the foreground unit simplex via incremental active-frontier diagonally preconditioned Chambolle-Pock PDHG (`tau_i * deg_i = 0.98 < 1`, exact Q20 antisymmetric dual flux, and Lean-proved strongly-convex Q20 weak-duality gap early stop). This guarantees zero dialogue/SFX/note bisection by graph construction, zero erased ink (`forbid_bg`), exact single-owner disjoint partition, transitive inset-over-host precedence, and 0-ULP $D_1$ horizontal reflection equivariance.
     - **10-Axis Hybrid Safety Arbitration & Clean-Gutter Structural Prior (`src/kp_audit.c`, `src/kp_segment.c`):** `kp_hybrid_arbitrate_u8` evaluates neural variational regions against the 10-axis symbolic quality auditor and cleanly rescues missing or corrupted neural predictions using the bubble-safe, unbroken-frame-guarded clean-gutter prior (`kp_split_clean_gutters_u8`) or lossless conservative whole-page abstention.
     - **Page-Relative Photometry & Affine-Invariant Substrate Polarity (`src/kp_photometry.c`):** All substrate polarity and illumination flattening rules are expressed purely as dimensionless ratios of page dynamic range `dyn = L1 - L0` paired with exact 256-bit integer Otsu thresholding and $D_1$-symmetric Lambertian plane fitting — guaranteeing bit-exact `x -> 2x + b` affine invariance across lifted-black pages, faded newsprint, gray flashbacks, and scanner rims.
     - **Canonical Reading-Order DAG, Rational Scale Harmony & Error-Conserving Dithering (`src/kp_photometry.c`, `src/kp_pack.c`, `src/kp_dither.c`):** Cycle-free topological reading order with exact RTL/LTR mirror symmetry, global upright DP packing with bounded intra-screen scale harmony ($\le 8/5$), and exact $2^p$ Ostromoukhov error conservation.
     - **Overflow-Free Container & WASM32 Memory Safety (`src/kp_photometry.c`, `src/kp_xtc.c`):** Formally verified ZIP64 entry bounds (`kp_zip64_entry_bounds_ok`) and strict 65535-page WASM32 linear-memory cap (`kp_wasm_grow_pages_calc`).
2. **Clean Modular Decomposition & Anti-Entropy Discipline:**
   - Keep mathematical stages orthogonal and readable; eliminate duplicated refinement/probe loops by extracting shared helpers.
   - Actively fight code entropy: whenever a fix tempts you to stack another conditional onto an existing heuristic, simplify or generalize the underlying variational or photometric model instead.
3. **Pure C11 + WebAssembly SIMD128 Architecture (Zero Python Policy):**
   - ALL algorithmic logic lives in ONE 12-unit, strictly acyclic 5-layer freestanding C11 library (`include/komapress.h`):
     - **L0 Foundation:** `src/kp_internal.h`, `src/wasm_runtime.c`, `src/wasm_shim/`
     - **L1 Photometry & Vision:** `src/kp_vision.c`, `src/kp_photometry.c`
     - **L2 Image & Preprocessing:** `src/kp_image.c`, `src/kp_preprocess.c`
     - **L3 Variational Segmentation:** `src/kp_seg_internal.h`, `src/kp_seg_atoms.c`, `src/kp_seg_walls.c`, `src/kp_segment.c`
     - **L4 Packing, Rendering & Container:** `src/kp_dither.c`, `src/kp_pack.c`, `src/kp_xtc.c`
     - **L5 Pipeline & QA:** `src/kp_pipeline.c`, `src/kp_audit.c`
   - Hosted native runtime (`src/host/kp_ov_backend.cpp`, `src/host/kp_ort_backend.c`, `src/host/kp_rtmdet.c`, `src/host/kp_codec.c`, `src/host/main.c`) builds `libkomapress.so`, optional OpenVINO `libkomapress_ov.so`, optional ONNX Runtime `libkomapress_ort.so`, and the `komapress` CLI (`.xtc`/`.xtch`/`.cbz`/`.epub`).
   - Browser Web Studio (`web/`) loads single-source freestanding SIMD128 `web/wasm/komapress.wasm` alongside `web/src/hybrid_detector.js` (`WebNN NPU -> WebNN GPU -> WebGPU -> ORT WASM`).
   - Whenever an algorithm change alters rendered `.xtc`/`.xtch` bytes, bump `kp_config_cache_signature()` in `src/kp_pipeline.c` so downstream caches invalidate deterministically.

---

## 2. Mandatory Per-Issue Synthetic Regression Test Rule

**HARD RULE — NO EXCEPTIONS:**
Whenever **any** real-world defect is discovered — whether reported by the user, caught during Visual QA auditing, or uncovered by an adversarial reviewer — you **MUST** codify it into a permanent, **purely synthetic native C11 regression test** in `tests/` before committing:
1. **Positive Reproduction:** Reconstruct the minimal faithful synthetic geometry that failed before the fix and assert exact pixel/box/mask correctness after the fix.
2. **Negative Control(s):** Include at least one adversarial near-miss fixture where the new mechanism MUST refuse to fire (e.g., unbroken framed panel interior, unbordered multi-line speech bubble, crossing bubble, solid-black step edge, nested inset vs wrapper).
3. **Symmetry & Scale Verification:** Assert exact $D_1$ horizontal mirror equivariance (`RTL(page) ↔ LTR(mirror(page))`) and verify multi-DPI scale invariance whenever geometric parameters change.
4. **Zero Copyrighted Assets:** Never commit copyrighted manga pages, series titles, personal paths, LAN IPs, or private identifiers into git.

---

## 3. Mandatory Multi-Stage Adversarial Review & Visual QA Loops

Every significant algorithmic, masking, rendering, or release change MUST pass **all five** sequential review stages — iterating until every critic returns **CLEAN**, performance benchmarks are rigorously hill-climbed, and the Judge issues **PASS**:

### Stage A — Thorough Empirical & Visual QA Auditing (Local Corpus, Never Committed)
1. Run before-vs-after automated quality audits across a diverse multi-series manga corpus AND dedicated **hard stress-test archetypes**:
   - **Frame-crossing katakana/SFX, overhanging speech bubbles, and curved character breakouts** crossing panel boundaries;
   - **Nested inset panels (including 3-level nesting), diagonal/trapezoidal panels, and flush-frame dense-hatching scans**;
   - **Lifted-black dark pages, gray flashbacks, yellowed newsprint, Lambertian illumination ramps, and flatbed scanner rims**;
   - **Gutter footnotes, sparse folio-only flyleaves, and adversarial negative controls** (unbroken framed panels, unbordered speech bubbles, borderless splashes).
2. **Mandatory Direct Visual Inspection:** Render high-resolution overlay contact sheets AND actual e-ink rendered screens for ALL newly split, changed, or defect-flagged pages and inspect them visually. Never rely solely on aggregate numeric scores (avoid Goodhart's law). Any real defect seen visually immediately triggers the **Mandatory Per-Issue Regression Test Rule (§2)**.

### Stage B — Parallel 3-Way Adversarial Review Loop (Iterate Until All 3 Return CLEAN)
Launch three independent reviewers in parallel on the full diff and test suite, fix every valid finding (adding regression tests per §2), and re-run until ALL THREE report **CLEAN**:
1. **Adversarial Geometry & Masking Critic:** Hunts from first principles for $D_1$ chirality bugs, off-by-one boundaries, DPI/scale fragility, nested inset suppression, frame-crossing SFX hole-punching, geodesic/PDHG edge cases, photometry edge cases, and missing negative controls.
   - **Physical Mask Envelope Governance:** Semantic ownership synthetic attacks MUST use realistic neural mask envelopes (stride-8 blur / bounded shifts consistent with real detector masks) rather than unphysical contradictory masks, and every permanent regression test MUST be non-tautological (killing targeted source mutants). Fixes must prefer formal/variational generalization or net simplification over stacking special-case heuristics.
2. **Adversarial Formal Verification & Systems Critic:** Audits `formal/KomapressModel.lean`, `formal/smt/*.smt2`, and `formal/cbmc_harnesses.c` line-by-line against C11 for model-to-code drift, verifies zero `sorry`/`native_decide`/`axiom`, and audits C11/C++ for integer overflow, UB, OOB reads, memory leaks, thread safety, AVX2/NEON/WASM SIMD128 parity, and $O(N^2)$ complexity traps.
3. **Adversarial Optical & Visual QA Critic:** Visually audits rendered overlays, masks, and dithered e-ink screens across real manga pages (live Intel NPU inference) for clipping, stolen borders, halo/speckle leakage, empty margins, off-center framing, and text/bubble integrity.

### Stage C — Code Architecture & Anti-Entropy Review Loop (Iterate Until CLEAN)
Launch an independent **Code Architecture & Anti-Entropy Critic** to audit cohesion, duplicated logic, oversized functions, magic pixel constants, freestanding purity, 5-layer DAG compliance, dead code, zero-Python compliance, and test assertion strength (eliminating tautologies or weak bounds). Refactor and re-run until **CLEAN**.

### Stage D — Benchmark Rigor & Performance Hill-Climbing Loop (After Quality & Verification Are CLEAN)
ONLY AFTER Stages A, B, and C are CLEAN, systematically hill-climb benchmark coverage and runtime performance from first principles without sacrificing quality or verification guarantees:
1. **Benchmark Rigor First (Anti-Goodhart):** Ensure `benchmarks/bench_ci.c` faithfully covers realistic multi-panel workloads, Variational TV-L1 partitioning (`kp_segment_ml_masks_u8`), clean-gutter structural splitting, high-DPI (`2400×3600`) pages, adversarial complexity traps (periodic stripes, dense halftones), $O(N)$ vs $O(N^2)$ scaling ratios, peak RSS, and tail percentiles (p50/p95), with non-vacuous functional assertions so skipped paths can never fake speed.
2. **Profile & Hill-Climb Runtime to Empirical Optima:** Measure per-stage hotspots directly on real-world and adversarial fixtures, then iterate on algorithmic reductions, early-rejects, SIMD vectorization (AVX2/NEON/WASM SIMD128), cache locality, and buffer reuse until latency and throughput reach clear empirical optima — tightening benchmark budgets as gains lock in.
3. **Zero-Regression Invariant:** Every performance optimization MUST re-pass the full formal verification stack (`make formal`), sanitizer & metamorphic fuzz suites (`make test-san`), cross-runtime parity (native/NEON/WASM), and Visual QA with **zero** quality regressions.

### Stage E — Cold-Context Final Judge (Release Gate)
Runs in a fresh, zero-history context ONLY AFTER Stages A, B, C, and D are CLEAN. Executes the complete verification gate suite (§4), inspects `git status` and `git diff`, checks hygiene and version sync, and issues a strict **PASS / FAIL** verdict.

---

## 4. Required Verification Gate Before Commit / Tag

Every commit or release tag must pass all **9** gates cleanly:

1. Strict C11 build (`make build`, `-std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Wvla`) + ARM64 NEON cross-compile (`make test-neon`) + OpenVINO C++17 backend (`make openvino` when OpenVINO runtime is present)
2. All 11 native C11 core, host runtime & CLI tests (`make test`)
3. AddressSanitizer + UndefinedBehaviorSanitizer + float-cast-overflow across BOTH AVX2 & forced scalar (`-DKP_DISABLE_AVX2`) + 512-seed fuzz smoke (`make test-san`)
4. 8-layer formal & meta-verification gate (`make formal` — Lean 4 `KomapressModel.lean` + Dual Z3/`cvc5` SMT-LIB2 audit & certified margins + CBMC bit-exact C11 symbolic model checking + 24,000-vector Lean 4↔C11 differential oracle + 100%-kill automated mutation audit)
5. Multi-engine static symbolic path analysis (`make analyze` — GCC `-fanalyzer`, `cppcheck`, Clang `--analyze`)
6. Browser WebAssembly SIMD128 rebuild & parity/heap-leak test (`make wasm` + `node tests/test_wasm_parity.mjs`)
7. Live Headless Chromium Playwright E2E (`node tests/e2e/test_web_studio.spec.mjs`)
8. Performance, complexity-scaling & peak-memory benchmark gate (`make bench`)
9. Architecture, acyclic 5-layer DAG, freestanding purity, Lean purity, zero-Python, rules budget & hygiene gate (`make arch`)
