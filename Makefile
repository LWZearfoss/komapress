CC ?= gcc
CFLAGS := -O3 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Wvla -fPIC
SAN_FLAGS := -O1 -g -std=c11 -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -fno-omit-frame-pointer
LIB_OUT := src/komapress/_eink_fast.so
C_SRCS := csrc/kp_audit.c csrc/kp_dither.c csrc/kp_geom.c csrc/kp_image.c csrc/kp_masking.c csrc/kp_pack.c csrc/kp_panels.c csrc/kp_pipeline.c csrc/kp_preprocess.c csrc/kp_veto.c csrc/kp_vision.c csrc/kp_xtc.c
C_HDRS := csrc/include/komapress.h csrc/eink_fast.h csrc/kp_internal.h
C_TEST_SRCS := csrc/tests/test_foundation.c csrc/tests/test_dither_and_overlay.c csrc/tests/test_vision_and_image.c csrc/tests/test_preprocess.c csrc/tests/test_veto_and_mask.c csrc/tests/test_panels_and_diagonal.c csrc/tests/test_layout_and_pack.c csrc/tests/test_xtc_codec.c csrc/tests/test_audit_and_regress.c csrc/tests/test_metamorphic_fuzz.c

.PHONY: all build wasm test test-san test-neon lint arch formal bench clean

all: build

build: $(LIB_OUT)

$(LIB_OUT): $(C_SRCS) $(C_HDRS)
	$(CC) $(CFLAGS) -Icsrc -Icsrc/include -shared $(C_SRCS) -o $(LIB_OUT)

WASM_EXPORTS := \
	-Wl,--export=floyd_serp_to_xtg \
	-Wl,--export=atkinson_serp_to_xtg \
	-Wl,--export=ostromoukhov_serp_to_xtg \
	-Wl,--export=hybrid_bubble_clean_to_xtg \
	-Wl,--export=hybrid_ostromoukhov_bubble_clean_to_xtg \
	-Wl,--export=floyd_lut_to_xtg \
	-Wl,--export=atkinson_lut_to_xtg \
	-Wl,--export=ostromoukhov_lut_to_xtg \
	-Wl,--export=hybrid_floyd_lut_to_xtg \
	-Wl,--export=hybrid_ostro_lut_to_xtg \
	-Wl,--export=floyd_serp_to_xth \
	-Wl,--export=dither_lut_to_xth \
	-Wl,--export=decode_xtg_to_u8 \
	-Wl,--export=decode_xth_to_u8 \
	-Wl,--export=render_page_number_chip_u8 \
	-Wl,--export=stamp_overlay_c \
	-Wl,--export=kp_gamma_lut_u8 \
	-Wl,--export=kp_rotate_xtg_bits_90 \
	-Wl,--export=kp_render_canvas_to_page_u8 \
	-Wl,--export=box_project_u8 \
	-Wl,--export=cc_find_bboxes \
	-Wl,--export=cc_find_bboxes_subbox_ds \
	-Wl,--export=cc_label_u8 \
	-Wl,--export=flood_fill_exterior_u8 \
	-Wl,--export=dilate_u8_c \
	-Wl,--export=hist_u8_rect \
	-Wl,--export=lut_apply_u8 \
	-Wl,--export=folio_cluster_bboxes \
	-Wl,--export=resize_u8_separable \
	-Wl,--export=descreen_halftone_u8 \
	-Wl,--export=flat_field_spine_u8 \
	-Wl,--export=rotate_small_angle_u8 \
	-Wl,--export=decolorize_contrast_preserving_u8 \
	-Wl,--export=normalize_levels_u8 \
	-Wl,--export=is_blank_page_u8 \
	-Wl,--export=infer_canvas_bg_u8 \
	-Wl,--export=strip_scanner_edge_lines_u8 \
	-Wl,--export=trim_margins_box_u8 \
	-Wl,--export=kp_rasterize_poly_u8 \
	-Wl,--export=rotate_u8_90 \
	-Wl,--export=estimate_skew_angle_u8 \
	-Wl,--export=col_slices_bubble_u8 \
	-Wl,--export=find_best_vertical_seam_u8 \
	-Wl,--export=shift_seam_off_bubble_u8 \
	-Wl,--export=split_spread_boxes_u8 \
	-Wl,--export=prune_page_numbers_u8 \
	-Wl,--export=cut_slices_speech_bubble_u8 \
	-Wl,--export=kp_region_list_free \
	-Wl,--export=kp_region_list_size \
	-Wl,--export=kp_region_list_count \
	-Wl,--export=kp_region_list_copy_regions_i32 \
	-Wl,--export=kp_region_list_poly_len \
	-Wl,--export=kp_region_list_copy_poly_f64 \
	-Wl,--export=kp_region_list_masks_len \
	-Wl,--export=kp_region_list_copy_masks_u8 \
	-Wl,--export=kp_region_list_build \
	-Wl,--export=kp_postprocess_regions_u8 \
	-Wl,--export=kp_detect_panels_u8 \
	-Wl,--export=kp_detect_panel_regions_u8 \
	-Wl,--export=order_panel_boxes_c \
	-Wl,--export=pack_upright_dp_c \
	-Wl,--export=estimate_panel_min_scales_c \
	-Wl,--export=kp_rotate_insets_for_landscape \
	-Wl,--export=kp_footer_reserve_px \
	-Wl,--export=kp_compose_screen_u8 \
	-Wl,--export=kp_smart_split_landscape_halves_u8 \
	-Wl,--export=kp_free_buf \
	-Wl,--export=kp_xtc_build_thumbnail_u8 \
	-Wl,--export=kp_xtc_build_mem \
	-Wl,--export=kp_xtc_validate_mem \
	-Wl,--export=kp_device_preset_count \
	-Wl,--export=kp_get_device_preset_by_index \
	-Wl,--export=kp_get_device_preset \
	-Wl,--export=kp_config_default \
	-Wl,--export=kp_measure_trim_ink_lost_u8 \
	-Wl,--export=kp_process_page_u8 \
	-Wl,--export=kp_page_result_free \
	-Wl,--export=kp_audit_detached_dropped_ink_u8 \
	-Wl,--export=kp_audit_overlap_conservation_u8 \
	-Wl,--export=kp_audit_bubble_text_bisection_u8 \
	-Wl,--export=kp_audit_per_box_undersplit_u8 \
	-Wl,--export=kp_audit_spread_seam_u8 \
	-Wl,--export=kp_audit_reading_order_u8 \
	-Wl,--export=kp_audit_packing_geometry \
	-Wl,--export=kp_audit_rendered_screen_u8 \
	-Wl,--export=kp_audit_folio_u8 \
	-Wl,--export=kp_audit_box_empty_margin_u8 \
	-Wl,--export=kp_audit_score_page \
	-Wl,--export=kp_audit_page_u8

WASM_COMMON := --target=wasm32 -O3 -std=c11 -ffp-contract=off -ffreestanding -fno-builtin \
	-Wall -Wextra -Werror -Icsrc -Icsrc/include -Icsrc/wasm_shim \
	-nostdlib -Wl,--no-entry -Wl,--strip-all $(WASM_EXPORTS)

wasm: $(C_SRCS) $(C_HDRS) csrc/wasm_runtime.c
	mkdir -p web/wasm
	clang $(WASM_COMMON) -msimd128 csrc/wasm_runtime.c $(C_SRCS) -o web/wasm/eink_fast.wasm

test-neon: $(C_SRCS) $(C_HDRS)
	for f in $(C_SRCS); do \
		clang --target=aarch64-linux-gnu -O3 -std=c11 -ffp-contract=off -ffreestanding -fno-builtin \
			-Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Wvla -Icsrc -Icsrc/include -Icsrc/wasm_shim \
			-c "$$f" -o /tmp/komapress_neon.o || exit 1; \
	done
	rm -f /tmp/komapress_neon.o

test-san: $(C_SRCS) $(C_HDRS) csrc/test_c_san.c csrc/fuzz_eink_fast.c $(C_TEST_SRCS)
	mkdir -p /tmp/kp_san_avx2 /tmp/kp_san_scalar
	for f in $(C_SRCS); do \
		base=$$(basename "$$f" .c); \
		$(CC) $(SAN_FLAGS) -Icsrc -Icsrc/include -c "$$f" -o "/tmp/kp_san_avx2/$$base.o" || exit 1; \
		$(CC) $(SAN_FLAGS) -DKP_DISABLE_AVX2 -Icsrc -Icsrc/include -c "$$f" -o "/tmp/kp_san_scalar/$$base.o" || exit 1; \
	done
	$(CC) $(SAN_FLAGS) -Icsrc -Icsrc/include /tmp/kp_san_avx2/*.o csrc/test_c_san.c -o /tmp/komapress_test_c_san
	/tmp/komapress_test_c_san
	$(CC) $(SAN_FLAGS) -DKP_DISABLE_AVX2 -Icsrc -Icsrc/include /tmp/kp_san_scalar/*.o csrc/test_c_san.c -o /tmp/komapress_test_c_san
	/tmp/komapress_test_c_san
	for t in $(C_TEST_SRCS); do \
		$(CC) $(SAN_FLAGS) -Icsrc -Icsrc/include /tmp/kp_san_avx2/*.o "$$t" -lm -o /tmp/komapress_unit_san || exit 1; \
		/tmp/komapress_unit_san || exit 1; \
		$(CC) $(SAN_FLAGS) -DKP_DISABLE_AVX2 -Icsrc -Icsrc/include /tmp/kp_san_scalar/*.o "$$t" -lm -o /tmp/komapress_unit_san || exit 1; \
		/tmp/komapress_unit_san || exit 1; \
	done
	$(CC) $(SAN_FLAGS) -DSTANDALONE_FUZZ_SMOKE -Icsrc -Icsrc/include /tmp/kp_san_avx2/*.o csrc/fuzz_eink_fast.c -o /tmp/komapress_fuzz_smoke
	/tmp/komapress_fuzz_smoke
	rm -rf /tmp/kp_san_avx2 /tmp/kp_san_scalar /tmp/komapress_test_c_san /tmp/komapress_unit_san /tmp/komapress_fuzz_smoke

test: build
	PYTHONPATH=src pytest

lint:
	ruff check src tests benchmarks scripts

arch:
	python3 scripts/check_architecture.py

formal:
	lean formal/KomapressModel.lean

bench: build
	PYTHONPATH=src python benchmarks/bench_ci.py --check

clean:
	rm -f $(LIB_OUT) /tmp/komapress_test_c_san /tmp/komapress_unit_san /tmp/komapress_fuzz_smoke /tmp/komapress_neon.o
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache
