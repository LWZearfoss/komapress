# Komapress 8-Layer Formal & Meta-Verification Suite

Pure C11, Lean 4, SMT-LIB2, and CBMC formal verification suite (`0 sorry`, `0 axiom`, `0 native_decide`, `100.0%` mutation kill rate). Layers 1–4 machine-check core mathematical, geodesic, PDHG, photometry, and container/memory-bounds kernels; Layers 5–8 verify the full end-to-end C11 segmentation, packing, host codec, and CLI pipelines under sanitizers, static analyzers, and mutation testing:

1. **Layer 1 — Pure Lean 4 Proofs ([`KomapressModel.lean`](KomapressModel.lean)):**
   Machine-checked algebraic and geometric theorems covering $C_4$ bezel inset group actions, canonical reading-order tournament symmetry, $D_1$ horizontal reflection equivariance, unified 1D strip (`solveStrip1D_fit_and_harmony`) + native 2D spatial composite (`solveComposite_fit_and_exact_harmony`, `rect_union_and_overlap_mirrorX`) + general $R$-row repacked 2D grid (`solveGridRows_fit_and_exact_harmony`, `pairIsRow_mirror_equivariant`) containment & rational scale harmony ($\le 8/5$), Ostromoukhov error conservation, BIBO clamped error diffusion, affine-invariant page-relative photometry, exact commutative Top-2 geodesic `min2` monoid, physically monotone anisotropic geodesic step bounds (`1 <= c <= 1678`, with closed-wall apron `<= 3878 < 4096`), Meijster $L_2^2$ exact integer EDT (`meijsterFloorDiv_sound`, `edt2_kernel_d1_symmetry`, `edt2_inf1d_cap_sound`), PDHG Q20 dual flux antisymmetry, Lemma 2 contraction (`tau * deg < 1`), weak-duality gap early-stop soundness (`pdhg_weak_duality_edge_bound`, `pdhg_strong_convex_simplex_lb`), atomic quotient-graph zero-splitting, simplex non-erasure exact partition, strict-convexity $D_1$ equivariance, ZIP64 bounds, and WASM32 linear-memory page growth.
2. **Layer 2 — Dual-Solver SMT-LIB2 Proofs ([`smt/safety_proofs.smt2`](smt/safety_proofs.smt2), [`smt/nonvacuity_proofs.smt2`](smt/nonvacuity_proofs.smt2), [`smt/certified_margins.smt2`](smt/certified_margins.smt2), [`smt_audit.c`](smt_audit.c)):**
   25 non-vacuous safety & equivariance invariants independently verified `sat` (non-vacuity witness) and `unsat` (zero counterexamples) by BOTH **Z3** and **cvc5** (both required by default), plus 5 Z3 Optimize certified headroom margins (`delta_ring=218`, `delta_frame_gutter=5491`, `delta_overhang_air=340`, `delta_wrapper_nms=140`, `delta_photometry_rel=40`).
3. **Layer 3 — Bit-Exact C11 Symbolic Model Checking ([`cbmc_harnesses.c`](cbmc_harnesses.c)):**
   10 bounded model checking harnesses verifying real production functions in `src/kp_segment.c` and `src/kp_photometry.c` (including symbolic `total` overflow/guard & 2B-pixel bimodal Otsu thresholding, symbolic `kp_region_list_build` offset/dimension validation, and symbolic Stage 3D gutter-note $D_1$ scoring) with `--bounds-check --pointer-check --signed-overflow-check --div-by-zero-check --unwinding-assertions`.
4. **Layer 4 — Lean 4 ↔ C11 Executable Differential Oracle ([`LeanOracle.lean`](LeanOracle.lean), [`diff_lean_c11.c`](diff_lean_c11.c)):**
   24,000 exact randomized + boundary test vectors asserting bit-identical outputs between the proven Lean 4 specification and compiled C11 `libkomapress_core.a`.
5. **Layer 5 & 6 — Synthetic Variational Regression Matrix & Metamorphic Fuzzer (`tests/test_variational_segment.c`, `tests/test_audit_and_regress.c`, `tests/test_metamorphic_fuzz.c`):**
   Exhaustive synthetic variational edge cases (cross-gutter katakana/SFX, protruding open-neck balloons, T-junction waveguides, 3-level nested insets, dark-substrate balloons, clean-gutter negative controls, affine/Lambertian photometry, Top-2 geodesic `k2` isolation) plus randomized metamorphic fuzzing.
6. **Layer 7 — Multi-Engine Static Symbolic Path Analysis (`make analyze`):**
   GCC `-fanalyzer`, `cppcheck`, and Clang `--analyze` across all 12 freestanding C11 core units AND host runtime (`kp_codec.c`, `kp_rtmdet.c`, `main.c`).
7. **Layer 8 — Automated Mutation-Testing Meta-Verification ([`mutation_audit.c`](mutation_audit.c)):**
   Injects 136 targeted first-principles defects across Layers 1–6 in isolated parallel sandboxes and certifies a **100.0% (136/136)** kill rate using real host CBMC (exit code `10`) and native C11 tests.

## Running Verification

```bash
make formal-lean    # Layer 1: Lean 4 kernel type-check
make formal-smt     # Layer 2: Dual Z3 + cvc5 SMT-LIB2 audit (25 proofs + 5 certified margins)
make formal-cbmc    # Layer 3: 10 CBMC bit-exact C11 symbolic harnesses
make formal-diff    # Layer 4: 24,000-vector Lean 4 <-> C11 oracle
make formal-mutate  # Layer 8: 136-mutant 100%-kill meta-verification
make formal         # Run all formal verification layers
make analyze        # Layer 7: GCC -fanalyzer + cppcheck + Clang --analyze
```
