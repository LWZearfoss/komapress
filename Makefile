CC ?= gcc
CFLAGS := -O3 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -fPIC
SAN_FLAGS := -O1 -g -std=c11 -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer
LIB_OUT := src/komapress/_eink_fast.so

.PHONY: all build wasm test test-san test-fallback lint arch bench clean

all: build

build: $(LIB_OUT)

$(LIB_OUT): csrc/eink_fast.c csrc/eink_fast.h
	$(CC) $(CFLAGS) -shared csrc/eink_fast.c -o $(LIB_OUT)

wasm: csrc/eink_fast.c csrc/eink_fast.h csrc/wasm_runtime.c
	mkdir -p web/wasm
	clang --target=wasm32 -O3 -std=c11 -ffp-contract=off -ffreestanding -fno-builtin \
		-Wall -Wextra -Werror -Icsrc -Icsrc/wasm_shim \
		-nostdlib -Wl,--no-entry -Wl,--strip-all \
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
		-Wl,--export=box_project_u8 \
		-Wl,--export=cc_find_bboxes \
		-Wl,--export=cc_find_bboxes_subbox_ds \
		-Wl,--export=cc_label_u8 \
		-Wl,--export=flood_fill_exterior_u8 \
		-Wl,--export=hist_u8_rect \
		-Wl,--export=lut_apply_u8 \
		-Wl,--export=folio_cluster_bboxes \
		-Wl,--export=resize_u8_separable \
		csrc/wasm_runtime.c csrc/eink_fast.c \
		-o web/wasm/eink_fast.wasm

test-san: csrc/eink_fast.c csrc/eink_fast.h csrc/test_c_san.c
	$(CC) $(SAN_FLAGS) -Icsrc csrc/eink_fast.c csrc/test_c_san.c -o /tmp/komapress_test_c_san
	/tmp/komapress_test_c_san
	rm -f /tmp/komapress_test_c_san

test: build
	PYTHONPATH=src pytest

test-fallback:
	KOMAPRESS_DISABLE_NATIVE=1 PYTHONPATH=src pytest

lint:
	ruff check src tests benchmarks scripts

arch:
	python3 scripts/check_architecture.py

bench: build
	PYTHONPATH=src python benchmarks/bench_ci.py --check

clean:
	rm -f $(LIB_OUT) /tmp/komapress_test_c_san
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache
