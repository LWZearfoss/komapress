CC ?= gcc
CFLAGS := -O3 -std=c11 -ffp-contract=off -Wall -Wextra -Werror -fPIC
SAN_FLAGS := -O1 -g -std=c11 -ffp-contract=off -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer
LIB_OUT := src/komapress/_eink_fast.so

.PHONY: all build test test-san test-fallback lint clean

all: build

build: $(LIB_OUT)

$(LIB_OUT): csrc/eink_fast.c csrc/eink_fast.h
	$(CC) $(CFLAGS) -shared csrc/eink_fast.c -o $(LIB_OUT)

test-san: csrc/eink_fast.c csrc/eink_fast.h csrc/test_c_san.c
	$(CC) $(SAN_FLAGS) -Icsrc csrc/eink_fast.c csrc/test_c_san.c -o /tmp/komapress_test_c_san
	/tmp/komapress_test_c_san
	rm -f /tmp/komapress_test_c_san

test: build
	PYTHONPATH=src pytest

test-fallback:
	KOMAPRESS_DISABLE_NATIVE=1 PYTHONPATH=src pytest

lint:
	ruff check src tests

clean:
	rm -f $(LIB_OUT) /tmp/komapress_test_c_san
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache
