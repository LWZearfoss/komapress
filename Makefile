CC ?= gcc
CXX ?= g++
PREFIX ?= /usr/local

STRICT_CFLAGS := -O3 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Wvla -fPIC
HOST_CFLAGS   := -O3 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Wvla -fPIC
TEST_CFLAGS   := -O3 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -fPIC
SAN_FLAGS     := -O1 -g -std=c11 -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -fno-omit-frame-pointer

BUILD_DIR := build
UNAME_S   := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
SHLIB_EXT     := dylib
SHLIB_LDFLAGS := -dynamiclib -install_name @rpath/libkomapress.dylib
OV_LDFLAGS    := -dynamiclib -install_name @rpath/libkomapress_ov.dylib
ORT_LDFLAGS   := -dynamiclib -install_name @rpath/libkomapress_ort.dylib
ORT_RPATH     := -Wl,-rpath,@loader_path -Wl,-rpath,/opt/homebrew/lib -Wl,-rpath,/usr/local/lib
CLI_RPATH     := -Wl,-rpath,@loader_path -Wl,-rpath,@loader_path/../lib -Wl,-rpath,$(PREFIX)/lib
else
SHLIB_EXT     := so
SHLIB_LDFLAGS := -shared
OV_LDFLAGS    := -shared
ORT_LDFLAGS   := -shared
ORT_RPATH     := -Wl,-rpath,'$$ORIGIN' -Wl,-rpath,$(PREFIX)/lib
CLI_RPATH     := -Wl,-rpath,'$$ORIGIN' -Wl,-rpath,'$$ORIGIN/../lib' -Wl,-rpath,$(PREFIX)/lib
endif
LIB_SO    := $(BUILD_DIR)/libkomapress.$(SHLIB_EXT)
LIB_A     := $(BUILD_DIR)/libkomapress_core.a
CLI_BIN   := $(BUILD_DIR)/komapress
OV_SO     := $(BUILD_DIR)/libkomapress_ov.$(SHLIB_EXT)
ORT_SO    := $(BUILD_DIR)/libkomapress_ort.$(SHLIB_EXT)

CORE_SRCS := src/kp_audit.c src/kp_dither.c src/kp_image.c src/kp_pack.c src/kp_photometry.c src/kp_pipeline.c src/kp_preprocess.c src/kp_seg_atoms.c src/kp_seg_walls.c src/kp_segment.c src/kp_vision.c src/kp_xtc.c
HOST_SRCS := src/host/kp_rtmdet.c src/host/kp_codec.c
CORE_HDRS := include/komapress.h src/kp_internal.h src/kp_seg_internal.h

HASH := \#
HAVE_JPEG := $(shell printf '$(HASH)include <stdio.h>\n$(HASH)include <jpeglib.h>\n' | $(CC) -E - >/dev/null 2>&1 && echo 1 || echo 0)
ifeq ($(HAVE_JPEG),1)
HOST_DEFS := -DKP_HAVE_LIBJPEG
HOST_LIBS := -ljpeg -lpng -lz -lm -lpthread -ldl
else
HOST_DEFS :=
HOST_LIBS := -lpng -lz -lm -lpthread -ldl
endif

CORE_TEST_SRCS := \
	tests/test_foundation.c \
	tests/test_dither_and_overlay.c \
	tests/test_vision_and_image.c \
	tests/test_preprocess.c \
	tests/test_variational_segment.c \
	tests/test_layout_and_pack.c \
	tests/test_xtc_codec.c \
	tests/test_audit_and_regress.c \
	tests/test_metamorphic_fuzz.c \
	tests/test_memory_and_bounds.c

HOST_TEST_SRCS := tests/test_hybrid_runtime.c

OV_ROOT ?= /opt/intel/openvino/runtime
OV_LIB_DIR ?= $(firstword $(wildcard $(OV_ROOT)/lib/intel64 $(OV_ROOT)/lib/aarch64 $(OV_ROOT)/lib/arm64 $(OV_ROOT)/lib))
ifeq ($(UNAME_S),Darwin)
ORT_ROOT ?= $(firstword $(wildcard /opt/homebrew/opt/onnxruntime /usr/local/opt/onnxruntime /usr/local))
else
ORT_ROOT ?= /usr/local
endif
ORT_LIB_DIR ?= $(firstword $(wildcard $(ORT_ROOT)/lib $(ORT_ROOT)/lib64))
ORT_EXTRA_RPATH ?= -Wl,-rpath,$(ORT_LIB_DIR)

.PHONY: all build openvino ort wasm test test-san test-neon arch analyze formal formal-lean formal-smt formal-cbmc formal-diff formal-mutate bench install clean

all: build

build: $(LIB_SO) $(LIB_A) $(CLI_BIN)

$(BUILD_DIR)/core_obj $(BUILD_DIR)/host_obj:
	mkdir -p $(BUILD_DIR)/core_obj $(BUILD_DIR)/host_obj

$(LIB_A): $(CORE_SRCS) $(CORE_HDRS) | $(BUILD_DIR)/core_obj
	@for f in $(CORE_SRCS); do \
		base=$$(basename "$$f" .c); \
		$(CC) $(STRICT_CFLAGS) -Isrc -Iinclude -c "$$f" -o "$(BUILD_DIR)/core_obj/$$base.o" || exit 1; \
	done
	ar rcs $(LIB_A) $(BUILD_DIR)/core_obj/*.o

$(LIB_SO): $(LIB_A) $(HOST_SRCS) $(CORE_HDRS) | $(BUILD_DIR)/host_obj
	@for f in $(HOST_SRCS); do \
		base=$$(basename "$$f" .c); \
		$(CC) $(HOST_CFLAGS) $(HOST_DEFS) -Isrc -Iinclude -c "$$f" -o "$(BUILD_DIR)/host_obj/$$base.o" || exit 1; \
	done
	$(CC) $(SHLIB_LDFLAGS) -o $(LIB_SO) $(BUILD_DIR)/core_obj/*.o $(BUILD_DIR)/host_obj/*.o $(HOST_LIBS)

$(CLI_BIN): $(LIB_SO) src/host/main.c include/komapress.h
	$(CC) $(HOST_CFLAGS) -Iinclude src/host/main.c -L$(BUILD_DIR) $(CLI_RPATH) -lkomapress $(HOST_LIBS) -o $(CLI_BIN)

openvino: $(OV_SO)

$(OV_SO): src/host/kp_ov_backend.cpp include/komapress.h | $(BUILD_DIR)/host_obj
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Werror -fPIC $(OV_LDFLAGS) \
		-Iinclude -isystem $(OV_ROOT)/include \
		src/host/kp_ov_backend.cpp \
		-L$(OV_LIB_DIR) -Wl,-rpath,$(OV_LIB_DIR) -lopenvino \
		-o $(OV_SO)

ort: $(ORT_SO)

$(ORT_SO): src/host/kp_ort_backend.c include/komapress.h | $(BUILD_DIR)/host_obj
	$(CC) $(HOST_CFLAGS) $(ORT_LDFLAGS) \
		-Iinclude -isystem $(ORT_ROOT)/include -isystem $(ORT_ROOT)/include/onnxruntime \
		src/host/kp_ort_backend.c \
		-L$(ORT_LIB_DIR) $(ORT_RPATH) $(ORT_EXTRA_RPATH) -lonnxruntime -lpthread \
		-o $(ORT_SO)

install: build
	install -d $(DESTDIR)$(PREFIX)/lib $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/include
	install -m 0755 $(LIB_SO) $(DESTDIR)$(PREFIX)/lib/libkomapress.$(SHLIB_EXT)
	install -m 0644 $(LIB_A) $(DESTDIR)$(PREFIX)/lib/libkomapress_core.a
	install -m 0755 $(CLI_BIN) $(DESTDIR)$(PREFIX)/bin/komapress
	install -m 0644 include/komapress.h $(DESTDIR)$(PREFIX)/include/komapress.h
	@if [ -f $(OV_SO) ]; then install -m 0755 $(OV_SO) $(DESTDIR)$(PREFIX)/lib/libkomapress_ov.$(SHLIB_EXT); fi
	@if [ -f $(ORT_SO) ]; then install -m 0755 $(ORT_SO) $(DESTDIR)$(PREFIX)/lib/libkomapress_ort.$(SHLIB_EXT); fi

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
	-Wl,--export=kp_extract_margin_notes_u8 \
	-Wl,--export=kp_cut_slices_bubble_u8 \
	-Wl,--export=kp_split_clean_gutters_u8 \
	-Wl,--export=kp_region_list_free \
	-Wl,--export=kp_region_list_size \
	-Wl,--export=kp_region_list_count \
	-Wl,--export=kp_region_list_copy_regions_i32 \
	-Wl,--export=kp_region_list_poly_len \
	-Wl,--export=kp_region_list_copy_poly_f64 \
	-Wl,--export=kp_region_list_masks_len \
	-Wl,--export=kp_region_list_copy_masks_u8 \
	-Wl,--export=kp_region_list_build \
	-Wl,--export=kp_segment_ml_masks_u8 \
	-Wl,--export=kp_hybrid_arbitrate_u8 \
	-Wl,--export=order_panel_boxes_c \
	-Wl,--export=pack_upright_dp_c \
	-Wl,--export=estimate_panel_min_scales_c \
	-Wl,--export=kp_rotate_insets_for_landscape \
	-Wl,--export=kp_footer_reserve_px \
	-Wl,--export=kp_compose_screen_u8 \
	-Wl,--export=kp_compose_margin_note_screen_u8 \
	-Wl,--export=kp_smart_split_landscape_halves_u8 \
	-Wl,--export=kp_free_buf \
	-Wl,--export=kp_xtc_build_thumbnail_u8 \
	-Wl,--export=kp_xtc_build_mem \
	-Wl,--export=kp_xtc_validate_mem \
	-Wl,--export=kp_xtc_read_chapters_mem \
	-Wl,--export=kp_device_preset_count \
	-Wl,--export=kp_get_device_preset_by_index \
	-Wl,--export=kp_get_device_preset \
	-Wl,--export=kp_config_default \
	-Wl,--export=kp_config_cache_signature \
	-Wl,--export=kp_measure_trim_ink_lost_u8 \
	-Wl,--export=kp_process_page_u8 \
	-Wl,--export=kp_page_result_free \
	-Wl,--export=kp_audit_detached_dropped_ink_u8 \
	-Wl,--export=kp_audit_mask_erased_ink_u8 \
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

wasm: $(CORE_SRCS) $(CORE_HDRS) src/wasm_runtime.c
	clang --target=wasm32 -O3 -std=c11 -ffp-contract=off -ffreestanding -nostdlib \
		-Wall -Wextra -Werror -msimd128 -mbulk-memory -Isrc -Iinclude -Isrc/wasm_shim \
		-Wl,--no-entry -Wl,-z,stack-size=1048576 -Wl,--initial-memory=2097152 -Wl,--max-memory=536870912 \
		$(WASM_EXPORTS) \
		$(CORE_SRCS) src/wasm_runtime.c -o web/wasm/komapress.wasm
	chmod -x web/wasm/komapress.wasm
	@ls -lh web/wasm/komapress.wasm

test-neon: $(CORE_SRCS) $(CORE_HDRS)
	@for f in $(CORE_SRCS); do \
		clang --target=aarch64-none-elf -march=armv8-a+simd -O3 -std=c11 -ffp-contract=off -ffreestanding \
			-Wall -Wextra -Werror -Wpedantic -Wconversion -Wshadow -Wvla -Isrc -Iinclude -Isrc/wasm_shim \
			-c "$$f" -o /tmp/komapress_neon.o || exit 1; \
	done
	@rm -f /tmp/komapress_neon.o
	@echo "[PASS] ARM64 NEON freestanding C11 cross-compile clean!"

test: build
	@for t in $(CORE_TEST_SRCS); do \
		$(CC) $(TEST_CFLAGS) -Isrc -Iinclude -Itests "$$t" $(LIB_A) -lm -o /tmp/kp_test_bin || exit 1; \
		/tmp/kp_test_bin || exit 1; \
	done
	@for t in $(HOST_TEST_SRCS); do \
		$(CC) $(TEST_CFLAGS) $(HOST_DEFS) -Isrc -Iinclude -Itests "$$t" -L$(BUILD_DIR) -Wl,-rpath,$(CURDIR)/$(BUILD_DIR) -lkomapress $(HOST_LIBS) -o /tmp/kp_test_bin || exit 1; \
		/tmp/kp_test_bin || exit 1; \
	done
	@rm -f /tmp/kp_test_bin
	@$(CLI_BIN) version && $(CLI_BIN) devices >/dev/null
	@echo "[PASS] All native C11 core, host runtime & CLI tests passed!"

test-san: $(CORE_SRCS) $(HOST_SRCS) $(CORE_HDRS) src/host/main.c tests/fuzz_harness.c $(CORE_TEST_SRCS) $(HOST_TEST_SRCS)
	mkdir -p /tmp/kp_san_avx2 /tmp/kp_san_scalar /tmp/kp_san_host
	@for f in $(CORE_SRCS); do \
		base=$$(basename "$$f" .c); \
		$(CC) $(SAN_FLAGS) -Isrc -Iinclude -c "$$f" -o "/tmp/kp_san_avx2/$$base.o" || exit 1; \
		$(CC) $(SAN_FLAGS) -DKP_DISABLE_AVX2 -Isrc -Iinclude -c "$$f" -o "/tmp/kp_san_scalar/$$base.o" || exit 1; \
	done
	@for f in $(HOST_SRCS); do \
		base=$$(basename "$$f" .c); \
		$(CC) $(SAN_FLAGS) $(HOST_DEFS) -Isrc -Iinclude -c "$$f" -o "/tmp/kp_san_host/$$base.o" || exit 1; \
	done
	@for t in $(CORE_TEST_SRCS); do \
		$(CC) $(SAN_FLAGS) -Isrc -Iinclude -Itests /tmp/kp_san_avx2/*.o "$$t" -lm -o /tmp/kp_unit_san || exit 1; \
		/tmp/kp_unit_san || exit 1; \
		$(CC) $(SAN_FLAGS) -DKP_DISABLE_AVX2 -Isrc -Iinclude -Itests /tmp/kp_san_scalar/*.o "$$t" -lm -o /tmp/kp_unit_san || exit 1; \
		/tmp/kp_unit_san || exit 1; \
	done
	@for t in $(HOST_TEST_SRCS); do \
		$(CC) $(SAN_FLAGS) $(HOST_DEFS) -Isrc -Iinclude -Itests /tmp/kp_san_avx2/*.o /tmp/kp_san_host/*.o "$$t" $(HOST_LIBS) -o /tmp/kp_unit_san || exit 1; \
		/tmp/kp_unit_san || exit 1; \
	done
	$(CC) $(SAN_FLAGS) -Iinclude /tmp/kp_san_avx2/*.o /tmp/kp_san_host/*.o src/host/main.c $(HOST_LIBS) -o /tmp/kp_cli_san
	/tmp/kp_cli_san --help >/dev/null && /tmp/kp_cli_san version >/dev/null && /tmp/kp_cli_san devices >/dev/null
	$(CC) $(SAN_FLAGS) -DSTANDALONE_FUZZ_SMOKE -Isrc -Iinclude /tmp/kp_san_avx2/*.o tests/fuzz_harness.c -o /tmp/kp_fuzz_smoke
	/tmp/kp_fuzz_smoke
	rm -rf /tmp/kp_san_avx2 /tmp/kp_san_scalar /tmp/kp_san_host /tmp/kp_unit_san /tmp/kp_cli_san /tmp/kp_fuzz_smoke

arch: tools/check_architecture.c
	$(CC) $(TEST_CFLAGS) tools/check_architecture.c -o /tmp/kp_arch_check
	/tmp/kp_arch_check
	@rm -f /tmp/kp_arch_check

analyze: $(CORE_SRCS) $(HOST_SRCS) $(CORE_HDRS) src/host/main.c
	@echo "=== Layer 7 Static Analysis: GCC -fanalyzer (core + host) ==="
	@for f in $(CORE_SRCS); do \
		$(CC) -fanalyzer -O2 -std=c11 -ffp-contract=off -Wall -Wextra -Werror \
			-Isrc -Iinclude -c "$$f" -o /tmp/kp_ana.o || exit 1; \
	done
	@for f in $(HOST_SRCS) src/host/main.c; do \
		$(CC) -fanalyzer -O2 -std=c11 -ffp-contract=off -Wall -Wextra -Werror \
			$(HOST_DEFS) -Isrc -Iinclude -c "$$f" -o /tmp/kp_ana.o || exit 1; \
	done
	@rm -f /tmp/kp_ana.o
	@if command -v cppcheck >/dev/null 2>&1; then \
		echo "=== Layer 7 Static Analysis: cppcheck (core + host) ==="; \
		cppcheck -j4 --enable=warning,performance,portability --error-exitcode=1 --quiet \
			-U_MSC_VER -U_WIN32 -U__CYGWIN__ -U__wasm__ -U__wasm_simd128__ -U__aarch64__ -D__x86_64__ \
			-Isrc -Iinclude $(CORE_SRCS) $(HOST_SRCS) src/host/main.c || exit 1; \
	fi
	@if command -v clang >/dev/null 2>&1; then \
		echo "=== Layer 7 Static Analysis: clang --analyze (core + host) ==="; \
		for f in $(CORE_SRCS) $(HOST_SRCS) src/host/main.c; do \
			clang --analyze -Xanalyzer -analyzer-output=text -Xanalyzer -analyzer-werror -std=c11 $(HOST_DEFS) -Isrc -Iinclude "$$f" -o /tmp/kp_ana.plist || exit 1; \
		done; \
		rm -f /tmp/kp_ana.plist; \
	fi
	@echo "[PASS] Layer 7 static symbolic path analysis clean!"

formal-lean:
	@LEAN_BIN=$$(command -v lean || echo "$$HOME/.elan/bin/lean"); \
	"$$LEAN_BIN" formal/KomapressModel.lean

formal-smt: formal/smt_audit.c
	$(CC) $(TEST_CFLAGS) formal/smt_audit.c -o /tmp/kp_smt_audit
	/tmp/kp_smt_audit
	@rm -f /tmp/kp_smt_audit

formal-cbmc:
	@for fn in harness_seg_min2_merge_exact harness_seg_geo_step_metric_exact harness_seg_project_simplex_exact harness_seg_pdhg_flux_and_tau_exact harness_seg_gutter_note_score_exact harness_photometry_affine_and_polarity_exact harness_sym_bin_and_overflow_exact harness_zip64_and_wasm_alloc_bounds_exact harness_otsu_threshold_exact harness_region_list_build_bounds_exact; do \
		unwind=8; \
		unit="src/kp_photometry.c"; \
		case "$$fn" in harness_seg_*) unit="src/kp_segment.c" ;; esac; \
		if [ "$$fn" = "harness_otsu_threshold_exact" ]; then unwind=260; fi; \
		echo "=== CBMC: $$fn ($$unit) ==="; \
		out=$$(cbmc formal/cbmc_harnesses.c "$$unit" -Isrc -Iinclude -DKP_DISABLE_AVX2 \
			--object-bits 12 --bounds-check --pointer-check --signed-overflow-check --div-by-zero-check \
			--unwinding-assertions --unwind $$unwind --function "$$fn" 2>&1); \
		rc=$$?; \
		printf '%s\n' "$$out" | tail -n 3; \
		[ $$rc -eq 0 ] || exit $$rc; \
	done

formal-diff: $(LIB_A) formal/diff_lean_c11.c
	$(CC) $(TEST_CFLAGS) -Isrc -Iinclude formal/diff_lean_c11.c $(LIB_A) -lm -o /tmp/kp_diff_lean
	/tmp/kp_diff_lean
	@rm -f /tmp/kp_diff_lean

formal-mutate: formal/mutation_audit.c
	$(CC) $(TEST_CFLAGS) formal/mutation_audit.c -o /tmp/kp_mut_audit
	/tmp/kp_mut_audit
	@rm -f /tmp/kp_mut_audit

formal: formal-lean formal-smt formal-cbmc formal-diff formal-mutate

bench: $(LIB_A) benchmarks/bench_ci.c
	$(CC) $(TEST_CFLAGS) -Isrc -Iinclude benchmarks/bench_ci.c $(LIB_A) -lm -o /tmp/kp_bench_ci
	/tmp/kp_bench_ci --check
	@rm -f /tmp/kp_bench_ci

clean:
	rm -rf $(BUILD_DIR) /tmp/kp_test_bin /tmp/kp_unit_san /tmp/kp_fuzz_smoke /tmp/kp_san_* /tmp/komapress_neon.o /tmp/kp_arch_check /tmp/kp_smt_audit /tmp/kp_diff_lean /tmp/kp_mut_audit /tmp/kp_bench_ci /tmp/kp_ana.o /tmp/kp_ana.plist
