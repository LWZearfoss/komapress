# Komapress Formal Verification (`Lean 4`)

Standalone, zero-dependency Lean 4 proofs (`0 sorry`, `0 axiom`, `0 native_decide`) of the core mathematical invariants governing `komapress`:

- **[`KomapressModel.lean`](KomapressModel.lean)** (36 machine-checked theorems):
  1. **Bezel Inset $C_4$ Group Action & Zero-Bezel-Bleed Containment** (`rotInsets_ccw_cw`, `rotInsets_cw4`, `physOfVis_in_safe_viewport`, `clipRange_contained`).
  2. **Canonical Reading-Order Tournament & Group Equivariance** (`geomCmp_*`, `pairwisePrecedes_irrefl`, `pairwisePrecedes_asym`, `pairwisePrecedes_mirror`, `pairwisePrecedes_translate`, `pairwisePrecedes_scale`).
  3. **$D_1$ Horizontal Reflection Symmetry of Cuts & Footnote Clustering** (`greedyCuts_chiral_counterexample`, `symClusterCount_reverse`).
  4. **Exact Rational Intra-Screen Scale Harmony ($\le 8/5 = 1.60\times$) & Viewport Fit** (`vstack_harmony_bound`, `vstack_width_fit`).
  5. **E-Ink Quantization Conservation & Calibrated BIBO Stability** (exhaustive 128-row Ostromoukhov conservation `ostro_coeff_conservation`, pure-binary fixed-point `quantize4_endpoints_exact`, unclamped windup divergence `xth_unclamped_windup_exact`, and clamped BIBO inductive invariant `xth_clamped_bibo_invariant`).

## Running Verification

```bash
lean formal/KomapressModel.lean
# or via Makefile:
make formal
```

Runtime differential checks bridging these theorems to the compiled C11/WASM and Python implementations live in `tests/test_formal_invariants.py`.
