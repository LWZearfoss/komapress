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
3. **Cross-Runtime Parity (C11 Native, Pure-NumPy Fallback, WebAssembly & Browser Studio):**
   - Any behavior change in `src/komapress/` must stay consistent across:
     1. Native C11 extension (`csrc/`),
     2. Pure-NumPy fallback (`KOMAPRESS_DISABLE_NATIVE=1`),
     3. Browser WebAssembly + JS pipeline (`web/src/`).
   - Whenever an algorithm change alters rendered `.xtc`/`.xtch` bytes, bump the `EncoderConfig.cache_signature()` epoch prefix (e.g., `kp1:` -> `kp2:`) so downstream caches invalidate deterministically.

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

Tests in `tests/` must combine five complementary layers:

1. **Deterministic Unit & Contract Tests:** Exact verification of XTC/XTCH binary format, C11 vs. NumPy bit-exact parity, dithering, overlays, and CLI/exporter workflows.
2. **Combinatorial Multi-Hazard Fuzzing (`tests/test_fuzz_adversarial.py`):** Seeded synthetic page generators composing simultaneous hazards under `np.errstate(all="raise")` (zero `NaN`s, zero `RuntimeWarning`s).
3. **Metamorphic Invariants (`tests/test_metamorphic_iou.py`):**
   - Idempotency (`trim_margins(trim_margins(x)) == trim_margins(x)`),
   - Outer padding/margin shift invariance,
   - DPI/resolution scale invariance (`0.75x` .. `2.0x`),
   - RTL <-> LTR horizontal mirror symmetry invariance,
   - Photometric / paper-tint / gamma / JPEG Q75 compression robustness.
4. **Ground-Truth IoU & Negative Controls:** Quantitative panel IoU (`>= 0.92`) and reading-order fidelity on structured layouts, paired with negative controls (full-bleed splashes, dark skies, unframed prose, spaced cover credits, pale embossed covers) that must *never* false-split or false-erase.
5. **Copyright & Privacy Hygiene:** **Never** commit copyrighted manga images, personal file paths, hostnames, or private identifiers into git. All tests in the repository must use purely synthetic procedural fixtures.

---

## 4. Required Verification Gate Before Commit / Tag

Every commit or release tag must pass all 9 CI checks cleanly:

1. Strict C11 compilation (`-std=c11 -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow`)
2. AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`) on C test harness
3. Native C11 `pytest` (100% green)
4. Pure-NumPy fallback `KOMAPRESS_DISABLE_NATIVE=1 pytest` (100% green)
5. `ruff check src tests benchmarks scripts` (zero warnings)
6. Wheel & sdist build + clean sdist install smoke test
7. Browser WebAssembly & JS parity check (`make wasm` + `node tests/test_wasm_parity.mjs`)
8. Performance, complexity-scaling & peak-memory benchmark gate (`make bench` / `python benchmarks/bench_ci.py --check`)
9. Code architecture, acyclic DAG & hygiene gate (`make arch` / `python scripts/check_architecture.py`)
