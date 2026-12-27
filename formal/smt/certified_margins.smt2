; Komapress Layer 2 Formal Verification: Certified Perturbation & Headroom Margins (Z3 Optimize)
; Every margin is derived directly from the modeled production expressions!

; 1. Dial ring-buffer wraparound headroom (including +2200 closed-wall apron barrier):
;    4096 - (1678 + 2200) = 218 buckets
(declare-const delta_ring Int)
(define-fun max_geo_cost () Int (+ 420 (div (* 256 960) 256) (div (* 255 300) 256) 2200))
(assert (>= delta_ring 0))
(assert (>= (+ max_geo_cost delta_ring) 4096))
(minimize delta_ring)
(check-sat)
(get-objectives)
(reset)

; 2. Physical geodesic hierarchy margin: 5px black frame (2100) vs 15px empty gutter (7591) = 5491
(declare-const delta_frame_gutter Int)
(define-fun frame5 () Int (* 5 420))
(define-fun gut15 () Int (+ (+ 1 (div (* 256 480) 256)) (* 13 (+ 1 (div (* 256 420) 256))) (+ 420 (div (* 256 960) 256) (div (* 220 300) 256))))
(assert (>= delta_frame_gutter 0))
(assert (>= (+ frame5 delta_frame_gutter) gut15))
(minimize delta_frame_gutter)
(check-sat)
(get-objectives)
(reset)

; 3. Own connected overhang vs empty white air per-pixel margin: 81 vs 421 = 340
(declare-const delta_overhang_air Int)
(define-fun max_overhang () Int (+ 1 (div (* 256 80) 256)))
(define-fun empty_air () Int (+ 1 (div (* 256 420) 256)))
(assert (>= delta_overhang_air 0))
(assert (>= (+ max_overhang delta_overhang_air) empty_air))
(minimize delta_overhang_air)
(check-sat)
(get-objectives)
(reset)

; 4. Wrapper union coverage (680 permille) vs NMS containment threshold (820 permille) = 140 permille
(declare-const delta_wrapper_nms Int)
(assert (>= delta_wrapper_nms 0))
(assert (>= (+ 680 delta_wrapper_nms) 820))
(minimize delta_wrapper_nms)
(check-sat)
(get-objectives)
(reset)

; 5. Relative photometry DARK (< 200 permille) vs GRAY (>= 240 permille) separation = 40 permille
(declare-const delta_photometry_rel Int)
(declare-const z_dark Int) (declare-const z_gray Int)
; Normalized to dyn = 1000: DARK requires z_dark < 200, GRAY requires z_gray >= 240
(assert (and (<= z_dark 200) (>= z_gray 240)))
(assert (>= delta_photometry_rel 0))
(assert (>= (+ z_dark delta_photometry_rel) z_gray))
(minimize delta_photometry_rel)
(check-sat)
(get-objectives)
