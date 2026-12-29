; Komapress Layer 2 Formal Verification: 25 Non-Vacuity Witnesses (MUST ALL BE SAT in Z3)
; Proves that every precondition set in `safety_proofs.smt2` is satisfiable (ZERO vacuous proofs!).

; N01_geo_min2_bounds_and_order
(set-logic QF_LIA)
(declare-const d1 Int) (declare-const k1 Int) (declare-const d2 Int) (declare-const k2 Int)
(declare-const dNew Int) (declare-const kNew Int) (declare-const maxD Int)
(assert (>= maxD 1))
(assert (and (>= d1 0) (<= d1 maxD) (>= d2 0) (<= d2 maxD)))
(assert (=> (= d1 maxD) (= d2 maxD)))
(assert (=> (< d2 maxD) (and (not (= k1 k2)) (or (< d1 d2) (and (= d1 d2) (< k1 k2))))))
(check-sat)
(reset)

; N02_geo_min2_idempotent
(set-logic QF_LIA)
(declare-const d1 Int) (declare-const k1 Int) (declare-const d2 Int) (declare-const k2 Int)
(declare-const dNew Int) (declare-const kNew Int) (declare-const maxD Int)
(assert (>= maxD 10))
(assert (and (>= d1 0) (< d1 d2) (< d2 maxD) (not (= k1 k2)) (>= dNew 0) (< dNew maxD)))
(check-sat)
(reset)

; N03_geo_min2_commutative
(set-logic QF_LIA)
(declare-const d1 Int) (declare-const k1 Int) (declare-const d2 Int) (declare-const k2 Int)
(declare-const da Int) (declare-const ka Int) (declare-const db Int) (declare-const kb Int) (declare-const maxD Int)
(assert (>= maxD 10))
(assert (and (>= d1 0) (< d1 d2) (< d2 maxD) (not (= k1 k2)) (>= da 0) (< da maxD) (>= db 0) (< db maxD)))
(check-sat)
(reset)

; N04_geo_min2_rejects_oob
(set-logic QF_LIA)
(declare-const d1 Int) (declare-const d2 Int) (declare-const dNew Int) (declare-const maxD Int)
(assert (>= maxD 1))
(assert (and (>= d1 0) (<= d1 maxD) (>= d2 0) (<= d2 maxD)))
(assert (or (< dNew 0) (>= dNew maxD)))
(check-sat)
(reset)

; N05_geo_step_metric_strict_pos_and_ring_safe
(set-logic QF_LIA)
(declare-const wall Int) (declare-const pv Int) (declare-const po Int)
(declare-const iu Int) (declare-const iv Int) (declare-const rTerm Int)
(assert (and (>= pv 0) (<= pv 255) (>= po 0) (<= po 255) (= iu 0) (= iv 1)))
(define-fun extQ8 () Int (ite (< pv 200) (div (* (- 200 pv) 256) 200) 0))
(assert (and (>= rTerm 0) (<= rTerm (div (* extQ8 80) 256))))
(check-sat)
(reset)

; N06_geo_step_metric_open_interior_unit
(set-logic QF_LIA)
(declare-const pv Int) (declare-const po Int)
(assert (and (>= pv 200) (<= pv 255) (>= po 0) (<= po pv)))
(check-sat)
(reset)

; N07_geo_step_metric_trespass_monotone
(set-logic QF_LIA)
(declare-const baseCost Int) (declare-const pv Int) (declare-const po Int)
(assert (and (>= baseCost 1) (>= pv 0) (<= pv 255) (> po pv) (<= po 255)))
(check-sat)
(reset)

; N08_geo_step_metric_thick_frame_lt_gutter
(set-logic QF_LIA)
(assert (< (* 5 420) (+ (+ 1 480) (* 13 421) (+ 420 960 257))))
(check-sat)
(reset)

; N09_geo_step_metric_overhang_lt_air
(set-logic QF_LIA)
(declare-const r1 Int) (declare-const r2 Int)
(assert (and (>= r1 0) (< r1 r2) (<= r2 80)))
(check-sat)
(reset)

; N10_pdhg_clamp_box_bounds
(set-logic QF_LIA)
(declare-const x Int) (declare-const h Int)
(assert (and (>= h 1) (> x h)))
(check-sat)
(reset)

; N11_pdhg_dual_flux_antisymmetry
(set-logic QF_LIA)
(declare-const q Int) (declare-const duv Int) (declare-const h Int)
(assert (and (>= h 1) (not (= q 0)) (not (= duv 0))))
(check-sat)
(reset)

; N12_pdhg_primal_tau_contraction
(set-logic QF_LIA)
(declare-const deg Int)
(assert (and (>= deg 0) (<= deg 100000000)))
(check-sat)
(reset)

; N13_photometry_map_endpoints
(set-logic QF_LIA)
(declare-const l0 Int) (declare-const l1 Int)
(assert (and (>= l0 0) (<= l1 255) (>= (- l1 l0) 24)))
(check-sat)
(reset)

; N14_photometry_map_strict_monotone
(set-logic QF_LIA)
(declare-const l0 Int) (declare-const l1 Int) (declare-const u Int) (declare-const v Int)
(assert (and (>= l0 0) (<= l1 255) (>= (- l1 l0) 24) (<= l0 u) (< u v) (<= v l1)))
(check-sat)
(reset)

; N15_photometry_map_affine_invariant
(set-logic QF_LIA)
(declare-const l0 Int) (declare-const l1 Int) (declare-const u Int) (declare-const b Int)
(assert (and (>= b 0) (<= b 15) (>= l0 0) (<= l1 120) (>= (- l1 l0) 24) (<= l0 u) (<= u l1)))
(check-sat)
(reset)

; N16_substrate_rel_affine_invariant
(set-logic QF_LIA)
(declare-const l0 Int) (declare-const l1 Int) (declare-const b Int)
(declare-const ot Int) (declare-const om Int) (declare-const op Int) (declare-const oq Int)
(declare-const im Int) (declare-const q9 Int) (declare-const hi Int) (declare-const bp Int) (declare-const cd Int)
(assert (and (>= b 0) (<= b 15) (>= l0 0) (<= l1 120) (>= (- l1 l0) 24)
             (>= ot 0) (<= ot 120) (>= om 0) (<= om 120) (>= op 0) (<= op 120)
             (>= oq 0) (<= oq 120) (>= im 0) (<= im 120) (>= q9 0) (<= q9 120)
             (= hi 1) (>= bp 60) (<= bp 1000) (>= cd 0) (<= cd 1000)))
(check-sat)
(reset)

; N17_substrate_lifted_black_dark_zero_fn
(set-logic QF_LIA)
(declare-const om Int) (declare-const cd Int)
(assert (and (>= om 95) (<= om 124) (>= cd 30) (<= cd 1000)))
(check-sat)
(reset)

; N18_substrate_faded_newsprint_light_zero_fn
(set-logic QF_LIA)
(declare-const om Int)
(assert (and (>= om 175) (<= om 185)))
(check-sat)
(reset)

; N19_substrate_gray_gutter_zero_fn
(set-logic QF_LIA)
(declare-const om Int) (declare-const oq Int)
(assert (and (>= om 85) (<= om 115) (>= oq 0) (<= oq 20)))
(check-sat)
(reset)

; N20_substrate_scanner_rim_recovery
(set-logic QF_LIA)
(declare-const om Int) (declare-const im Int) (declare-const bp Int) (declare-const cd Int)
(assert (and (>= om 0) (<= om 10) (>= im 230) (<= im 255) (>= bp 60) (<= bp 1000) (>= cd 0) (< cd 30)))
(check-sat)
(reset)

; N21_sym_bin_d1_involution
(set-logic QF_LIA)
(declare-const c1 Int) (declare-const c2 Int)
(assert (and (>= c1 0) (< c1 137) (>= c2 0) (< c2 16)))
(check-sat)
(reset)

; N22_zip64_bounds_no_overflow
(set-logic QF_LIA)
(declare-const zlen Int) (declare-const lfhOff Int) (declare-const ln Int) (declare-const le Int) (declare-const compSz Int)
(assert (and (>= zlen 100) (>= lfhOff 0) (<= lfhOff zlen) (>= (- zlen lfhOff) 30)
             (>= ln 0) (>= le 0) (<= (+ ln le) (- (- zlen lfhOff) 30))
             (>= compSz 1) (<= compSz (- zlen (+ lfhOff 30 ln le))) (<= compSz 4294967295)))
(check-sat)
(reset)

; N23_wasm_grow_no_32bit_wrap
(set-logic QF_LIA)
(declare-const curPages Int) (declare-const missing Int)
(assert (and (>= curPages 0) (<= curPages 65500) (>= missing 1) (<= missing 1048576)))
(check-sat)
(reset)

; N24_inset_nms_preserves_nested_panel
(set-logic QF_LIA)
(declare-const aHost Int) (declare-const aInset Int) (declare-const inter Int)
(assert (and (>= aHost 100) (>= aInset 1) (<= (* aInset 100) (* 45 aHost)) (= inter aInset)))
(check-sat)
(reset)

; N25_gutter_note_d1_and_bleed_symmetry
(set-logic QF_LIA)
(declare-const W Int) (declare-const na0 Int) (declare-const na1 Int)
(declare-const pa0 Int) (declare-const pa1 Int) (declare-const gap Int) (declare-const nh Int)
(declare-const isPrec Bool) (declare-const follBleeds Bool)
(declare-const effCov Int)
(assert (and (>= W 1) (<= W 32768)
             (>= na0 0) (< na0 na1) (<= na1 W)
             (>= pa0 0) (< pa0 pa1) (<= pa1 W)
             (>= nh 1) (<= nh 32768) (>= gap 0) (<= gap 32768)
             (>= effCov 0) (<= effCov 4096)
             isPrec follBleeds))
(check-sat)
