#ifndef KOMAPRESS_TEST_HARNESS_H
#define KOMAPRESS_TEST_HARNESS_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int kp_t_passed = 0;
static int kp_t_failed = 0;
static int kp_t_skipped = 0;
static const char *kp_t_filter = NULL;
static const char *kp_t_current = NULL;
static int kp_t_cur_failed = 0;

#define KP_CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s:%d in %s: check failed: %s\n", __FILE__, __LINE__, kp_t_current, #cond); \
        kp_t_cur_failed = 1; \
        return; \
    } \
} while (0)

#define KP_CHECK_MSG(cond, fmt, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "  [FAIL] %s:%d in %s: " fmt "\n", __FILE__, __LINE__, kp_t_current, __VA_ARGS__); \
        kp_t_cur_failed = 1; \
        return; \
    } \
} while (0)

#define KP_CHECK_EQ(a, b) do { \
    long long _va = (long long)(a); \
    long long _vb = (long long)(b); \
    if (_va != _vb) { \
        fprintf(stderr, "  [FAIL] %s:%d in %s: %s (%lld) != %s (%lld)\n", \
            __FILE__, __LINE__, kp_t_current, #a, _va, #b, _vb); \
        kp_t_cur_failed = 1; \
        return; \
    } \
} while (0)

#define KP_CHECK_NEAR(a, b, tol) do { \
    double _va = (double)(a); \
    double _vb = (double)(b); \
    double _vt = (double)(tol); \
    if (!(fabs(_va - _vb) <= _vt)) { \
        fprintf(stderr, "  [FAIL] %s:%d in %s: |%s (%.12g) - %s (%.12g)| > %.12g\n", \
            __FILE__, __LINE__, kp_t_current, #a, _va, #b, _vb, _vt); \
        kp_t_cur_failed = 1; \
        return; \
    } \
} while (0)

#define KP_RUN_TEST(fn) do { \
    if (kp_t_filter && strstr(#fn, kp_t_filter) == NULL) { \
        kp_t_skipped++; \
    } else { \
        kp_t_current = #fn; \
        kp_t_cur_failed = 0; \
        clock_t _t0 = clock(); \
        fn(); \
        double _ms = 1000.0 * (double)(clock() - _t0) / (double)CLOCKS_PER_SEC; \
        if (kp_t_cur_failed) { \
            kp_t_failed++; \
        } else { \
            kp_t_passed++; \
            if (kp_t_filter) { \
                printf("  [PASS] %s (%.2f ms)\n", #fn, _ms); \
            } \
        } \
    } \
} while (0)

static inline void kp_test_init(int argc, char **argv) {
    if (argc > 1 && argv[1][0] != '\0') {
        kp_t_filter = argv[1];
    }
}

static inline int kp_test_summary(const char *suite_name) {
    if (kp_t_failed > 0) {
        fprintf(stderr, "[%s] FAILED: %d passed, %d failed, %d skipped\n",
            suite_name, kp_t_passed, kp_t_failed, kp_t_skipped);
        return 1;
    }
    printf("[%s] PASS: %d passed, 0 failed%s\n",
        suite_name, kp_t_passed, kp_t_skipped ? " (filtered)" : "");
    return 0;
}

#endif /* KOMAPRESS_TEST_HARNESS_H */
