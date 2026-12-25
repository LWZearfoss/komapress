#ifndef KOMAPRESS_KP_INTERNAL_H
#define KOMAPRESS_KP_INTERNAL_H

#include "include/komapress.h"

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * SIMD Backend Abstraction (x86-64 AVX2 / ARM64 NEON / WASM SIMD128)
 * ========================================================================= */

#if !defined(KP_DISABLE_AVX2) && (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__wasm__)
#include <immintrin.h>
#define KP_AVX2_DISPATCH 1
#define KP_TARGET_AVX2 __attribute__((target("avx2")))
static inline int kp_has_avx2(void) {
    return __builtin_cpu_supports("avx2");
}
#else
#define KP_AVX2_DISPATCH 0
#endif

#if !defined(KP_DISABLE_NEON) && defined(__aarch64__) && !defined(_MSC_VER) && !defined(__wasm__)
#include <arm_neon.h>
#define KP_NEON_DISPATCH 1
#else
#define KP_NEON_DISPATCH 0
#endif

#if !defined(KP_DISABLE_WASM_SIMD) && defined(__wasm_simd128__)
#include <wasm_simd128.h>
#define KP_WASM_SIMD_DISPATCH 1
#else
#define KP_WASM_SIMD_DISPATCH 0
#endif

#if KP_NEON_DISPATCH || KP_WASM_SIMD_DISPATCH
#define KP_SIMD128_DISPATCH 1
#if KP_NEON_DISPATCH
typedef uint8x16_t kp_v128_u8;
typedef int16x8_t  kp_v128_i16;
typedef int32x4_t  kp_v128_i32;
static inline kp_v128_u8 kp_v_load_u8(const uint8_t *p) { return vld1q_u8(p); }
static inline void kp_v_store_u8(uint8_t *p, kp_v128_u8 v) { vst1q_u8(p, v); }
static inline kp_v128_u8 kp_v_splat_u8(uint8_t x) { return vdupq_n_u8(x); }
static inline kp_v128_u8 kp_v_add_u8(kp_v128_u8 a, kp_v128_u8 b) { return vaddq_u8(a, b); }
static inline kp_v128_u8 kp_v_nz_u8(kp_v128_u8 v, kp_v128_u8 vzero, kp_v128_u8 vones) {
    return vbicq_u8(vones, vceqq_u8(v, vzero));
}
static inline kp_v128_i32 kp_v_splat_i32(int32_t x) { return vdupq_n_s32(x); }
static inline kp_v128_i32 kp_v_acc_u8_to_i32(kp_v128_i32 acc, kp_v128_u8 v) {
    return vreinterpretq_s32_u32(vpadalq_u16(vreinterpretq_u32_s32(acc), vpaddlq_u8(v)));
}
static inline int kp_v_hsum_i32(kp_v128_i32 v) { return (int)vaddvq_s32(v); }
static inline void kp_v_flush_u8x8_to_i32(const uint8_t *acc, int *dst) {
    uint16x8_t u16 = vmovl_u8(vld1_u8(acc));
    int32x4_t i0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(u16)));
    int32x4_t i1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(u16)));
    vst1q_s32(dst,     vaddq_s32(vld1q_s32(dst),     i0));
    vst1q_s32(dst + 4, vaddq_s32(vld1q_s32(dst + 4), i1));
}
static inline kp_v128_i16 kp_v_load_i16(const int16_t *p) { return vld1q_s16(p); }
static inline int32_t kp_v_dot_u8x8_i16x8(const uint8_t *p, kp_v128_i16 w8) {
    int16x8_t u = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p)));
    return vaddvq_s32(vmlal_s16(vmull_s16(vget_low_s16(u), vget_low_s16(w8)), vget_high_s16(u), vget_high_s16(w8)));
}
static inline void kp_v_madd_u8x16_i16(
    const uint8_t *p, int16_t kw,
    kp_v128_i32 *a0, kp_v128_i32 *a1, kp_v128_i32 *a2, kp_v128_i32 *a3
) {
    int16x4_t kw4 = vdup_n_s16(kw);
    uint8x16_t p16 = vld1q_u8(p);
    int16x8_t lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p16)));
    int16x8_t hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(p16)));
    *a0 = vmlal_s16(*a0, vget_low_s16(lo), kw4);
    *a1 = vmlal_s16(*a1, vget_high_s16(lo), kw4);
    *a2 = vmlal_s16(*a2, vget_low_s16(hi), kw4);
    *a3 = vmlal_s16(*a3, vget_high_s16(hi), kw4);
}
static inline void kp_v_pack_q14_u8x16(
    uint8_t *dst, kp_v128_i32 a0, kp_v128_i32 a1, kp_v128_i32 a2, kp_v128_i32 a3
) {
    int16x8_t n0 = vcombine_s16(vqmovn_s32(vshrq_n_s32(a0, 14)), vqmovn_s32(vshrq_n_s32(a1, 14)));
    int16x8_t n1 = vcombine_s16(vqmovn_s32(vshrq_n_s32(a2, 14)), vqmovn_s32(vshrq_n_s32(a3, 14)));
    vst1q_u8(dst, vcombine_u8(vqmovun_s16(n0), vqmovun_s16(n1)));
}
#else /* KP_WASM_SIMD_DISPATCH */
typedef v128_t kp_v128_u8;
typedef v128_t kp_v128_i16;
typedef v128_t kp_v128_i32;
static inline kp_v128_u8 kp_v_load_u8(const uint8_t *p) { return wasm_v128_load(p); }
static inline void kp_v_store_u8(uint8_t *p, kp_v128_u8 v) { wasm_v128_store(p, v); }
static inline kp_v128_u8 kp_v_splat_u8(uint8_t x) { return wasm_i8x16_splat((int8_t)x); }
static inline kp_v128_u8 kp_v_add_u8(kp_v128_u8 a, kp_v128_u8 b) { return wasm_i8x16_add(a, b); }
static inline kp_v128_u8 kp_v_nz_u8(kp_v128_u8 v, kp_v128_u8 vzero, kp_v128_u8 vones) {
    return wasm_v128_andnot(vones, wasm_i8x16_eq(v, vzero));
}
static inline kp_v128_i32 kp_v_splat_i32(int32_t x) { return wasm_i32x4_splat(x); }
static inline kp_v128_i32 kp_v_acc_u8_to_i32(kp_v128_i32 acc, kp_v128_u8 v) {
    return wasm_i32x4_add(acc, wasm_u32x4_extadd_pairwise_u16x8(wasm_u16x8_extadd_pairwise_u8x16(v)));
}
static inline int kp_v_hsum_i32(kp_v128_i32 v) {
    return wasm_i32x4_extract_lane(v, 0) + wasm_i32x4_extract_lane(v, 1)
         + wasm_i32x4_extract_lane(v, 2) + wasm_i32x4_extract_lane(v, 3);
}
static inline void kp_v_flush_u8x8_to_i32(const uint8_t *acc, int *dst) {
    v128_t u16 = wasm_u16x8_load8x8(acc);
    v128_t i0 = wasm_u32x4_extend_low_u16x8(u16);
    v128_t i1 = wasm_u32x4_extend_high_u16x8(u16);
    wasm_v128_store(dst,     wasm_i32x4_add(wasm_v128_load(dst),     i0));
    wasm_v128_store(dst + 4, wasm_i32x4_add(wasm_v128_load(dst + 4), i1));
}
static inline kp_v128_i16 kp_v_load_i16(const int16_t *p) { return wasm_v128_load(p); }
static inline int32_t kp_v_dot_u8x8_i16x8(const uint8_t *p, kp_v128_i16 w8) {
    v128_t d = wasm_i32x4_dot_i16x8(wasm_u16x8_load8x8(p), w8);
    return wasm_i32x4_extract_lane(d, 0) + wasm_i32x4_extract_lane(d, 1)
         + wasm_i32x4_extract_lane(d, 2) + wasm_i32x4_extract_lane(d, 3);
}
static inline void kp_v_madd_u8x16_i16(
    const uint8_t *p, int16_t kw,
    kp_v128_i32 *a0, kp_v128_i32 *a1, kp_v128_i32 *a2, kp_v128_i32 *a3
) {
    v128_t vkw = wasm_i32x4_splat((int32_t)kw);
    v128_t p16 = wasm_v128_load(p);
    v128_t lo16 = wasm_u16x8_extend_low_u8x16(p16);
    v128_t hi16 = wasm_u16x8_extend_high_u8x16(p16);
    *a0 = wasm_i32x4_add(*a0, wasm_i32x4_mul(wasm_u32x4_extend_low_u16x8(lo16), vkw));
    *a1 = wasm_i32x4_add(*a1, wasm_i32x4_mul(wasm_u32x4_extend_high_u16x8(lo16), vkw));
    *a2 = wasm_i32x4_add(*a2, wasm_i32x4_mul(wasm_u32x4_extend_low_u16x8(hi16), vkw));
    *a3 = wasm_i32x4_add(*a3, wasm_i32x4_mul(wasm_u32x4_extend_high_u16x8(hi16), vkw));
}
static inline void kp_v_pack_q14_u8x16(
    uint8_t *dst, kp_v128_i32 a0, kp_v128_i32 a1, kp_v128_i32 a2, kp_v128_i32 a3
) {
    v128_t n0 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(a0, 14), wasm_i32x4_shr(a1, 14));
    v128_t n1 = wasm_i16x8_narrow_i32x4(wasm_i32x4_shr(a2, 14), wasm_i32x4_shr(a3, 14));
    wasm_v128_store(dst, wasm_u8x16_narrow_i16x8(n0, n1));
}
#endif
#else
#define KP_SIMD128_DISPATCH 0
#endif

/* =========================================================================
 * Shared Constants & Basic Scalar Helpers
 * ========================================================================= */

#define KP_PI       3.14159265358979323846264338327950288
#define KP_HALF_PI  1.57079632679489661923132169163975144
#define KP_TWO_PI   6.28318530717958647692528676655900577
#define KP_DEG2RAD  0.01745329251994329576923690768488613
#define KP_LN2      0.69314718055994530941723212145817657
#define KP_LN2_HI   0.69314718036912381649017333984375
#define KP_LN2_LO   1.90821492927058770002e-10
#define KP_INV_LN2  1.44269504088896340735992468100189214

/* Canonical manga ink/gutter thresholds shared across vision, veto, masking & panels */
#define KP_REF_PAGE_DIM        1450.0
#define KP_WEBTOON_ASPECT_RATIO 2.65
#define KP_WHITE_CONTENT_THR   205
#define KP_WHITE_DARK_THR       95
#define KP_BLACK_CONTENT_THR    38
#define KP_BLACK_DARK_THR       60
#define KP_DARK_BORDER_THR     155
#define KP_PAPER_WHITE_THR     232
#define KP_BUBBLE_INK_THR      150
#define KP_WHITE_TEXT_THR      195
#define KP_CRISP_INK_THR       140

static inline int kp_min_i(int a, int b) { return (a < b) ? a : b; }
static inline int kp_max_i(int a, int b) { return (a > b) ? a : b; }
static inline int64_t kp_min_i64(int64_t a, int64_t b) { return (a < b) ? a : b; }
static inline int64_t kp_max_i64(int64_t a, int64_t b) { return (a > b) ? a : b; }
static inline int kp_clamp_i(int v, int lo, int hi) { return (v < lo) ? lo : ((v > hi) ? hi : v); }
static inline int kp_clamp_i64_to_i(int64_t v, int lo, int hi) {
    if (v < (int64_t)lo) return lo;
    if (v > (int64_t)hi) return hi;
    return (int)v;
}
static inline int kp_abs_i(int v) { return (v < 0) ? -v : v; }

static inline double kp_min_d(double a, double b) { return (a < b) ? a : b; }
static inline double kp_max_d(double a, double b) { return (a > b) ? a : b; }
static inline double kp_clamp_d(double v, double lo, double hi) { return (v < lo) ? lo : ((v > hi) ? hi : v); }
static inline double kp_abs_d(double v) { return (v < 0.0) ? -v : v; }

static inline int kp_is_finite_f(float x) {
    return (x == x) && (x >= -1e30f) && (x <= 1e30f);
}

static inline int kp_is_finite_d(double x) {
    return (x == x) && (x >= -1e300) && (x <= 1e300);
}

static inline int kp_valid_dither_params(float strength, float thr) {
    return kp_is_finite_f(strength) && strength >= 0.0f && strength <= 1.0f
        && kp_is_finite_f(thr) && thr >= -1024.0f && thr <= 1024.0f;
}

static inline int round_half_even_f(float v) {
    if (!(v == v)) return 0;
    if (v >= 2147483648.0f) return INT_MAX;
    if (v <= -2147483648.0f) return INT_MIN;
    int i = (int)v;
    float d = v - (float)i;
    if (d > 0.5f) return i + 1;
    if (d < -0.5f) return i - 1;
    if (d == 0.5f) return (i & 1) ? (i + 1) : i;
    if (d == -0.5f) return (i & 1) ? (i - 1) : i;
    return i;
}

static inline int kp_round_half_even_d(double v) {
    if (!(v == v)) return 0;
    if (v >= (double)INT_MAX) return INT_MAX;
    if (v <= (double)INT_MIN) return INT_MIN;
    long long i = (long long)v;
    double d = v - (double)i;
    if (d > 0.5) return (int)(i + 1LL);
    if (d < -0.5) return (int)(i - 1LL);
    if (d == 0.5) return (int)((i & 1LL) ? (i + 1LL) : i);
    if (d == -0.5) return (int)((i & 1LL) ? (i - 1LL) : i);
    return (int)i;
}

static inline double kp_floor_d(double x) {
    if (x >= 4503599627370496.0 || x <= -4503599627370496.0 || x != x) return x;
    int64_t i = (int64_t)x;
    double d = (double)i;
    return (d > x) ? (d - 1.0) : d;
}

static inline double kp_ceil_d(double x) {
    if (x >= 4503599627370496.0 || x <= -4503599627370496.0 || x != x) return x;
    int64_t i = (int64_t)x;
    double d = (double)i;
    return (d < x) ? (d + 1.0) : d;
}

/* =========================================================================
 * Freestanding Deterministic IEEE-754 Math (Zero <math.h>, Bit-Exact)
 * ========================================================================= */

static inline double kp_sqrt_d(double x) {
    if (x <= 0.0 || x != x) return 0.0;
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    /* Fast IEEE-754 initial guess via halved exponent + 6 Newton iterations -> full 53-bit precision */
    uint64_t exp_bits = (u >> 52) & 0x7FFu;
    double g;
    if (exp_bits == 0u) {
        g = x;
        for (int i = 0; i < 32; i++) {
            double ng = 0.5 * (g + x / g);
            if (ng == g) break;
            g = ng;
        }
        return g;
    }
    int64_t e = (int64_t)exp_bits - 1023;
    uint64_t ge = (uint64_t)((e >> 1) + 1023);
    uint64_t gu = (ge << 52) | ((u & 0x000FFFFFFFFFFFFFULL) >> 1);
    memcpy(&g, &gu, sizeof(g));
    if (e & 1) g *= 1.4142135623730950488;
    for (int i = 0; i < 7; i++) {
        double ng = 0.5 * (g + x / g);
        if (ng == g) break;
        g = ng;
    }
    return g;
}

static inline double kp_hypot_d(double x, double y) {
    double ax = kp_abs_d(x);
    double ay = kp_abs_d(y);
    if (ax < ay) {
        double tmp = ax;
        ax = ay;
        ay = tmp;
    }
    if (ax == 0.0) return 0.0;
    double r = ay / ax;
    return ax * kp_sqrt_d(1.0 + r * r);
}

static inline void kp_sincos_reduced(double r, double *out_s, double *out_c) {
    double r2 = r * r;
    /* Degree-15 Taylor for sin(r) on [-pi/4, pi/4]: |err| < 5e-17 */
    double s = r * (1.0 + r2 * (
        -1.0 / 6.0 + r2 * (
         1.0 / 120.0 + r2 * (
        -1.0 / 5040.0 + r2 * (
         1.0 / 362880.0 + r2 * (
        -1.0 / 39916800.0 + r2 * (
         1.0 / 6227020800.0 + r2 * (
        -1.0 / 1307674368000.0))))))));
    /* Degree-16 Taylor for cos(r) on [-pi/4, pi/4]: |err| < 2e-18 */
    double c = 1.0 + r2 * (
        -0.5 + r2 * (
         1.0 / 24.0 + r2 * (
        -1.0 / 720.0 + r2 * (
         1.0 / 40320.0 + r2 * (
        -1.0 / 3628800.0 + r2 * (
         1.0 / 479001600.0 + r2 * (
        -1.0 / 87178291200.0 + r2 * (
         1.0 / 20922789888000.0))))))));
    *out_s = s;
    *out_c = c;
}

static inline void kp_sincos_d(double x, double *out_s, double *out_c) {
    if (!kp_is_finite_d(x) || kp_abs_d(x) > 1e15) {
        *out_s = 0.0;
        *out_c = 1.0;
        return;
    }
    /* Two-part pi/2 reduction (Cody-Waite) for accurate range reduction */
    const double half_pi_hi = 1.57079632673412561417;
    const double half_pi_lo = 6.07710050650619224932e-11;
    double kd = kp_floor_d(x * (2.0 / KP_PI) + 0.5);
    int64_t k = (int64_t)kd;
    double r = (x - kd * half_pi_hi) - kd * half_pi_lo;
    double s = 0.0, c = 1.0;
    kp_sincos_reduced(r, &s, &c);
    int q = (int)((uint64_t)k & 3u);
    if (q == 0) {
        *out_s = s;
        *out_c = c;
    } else if (q == 1) {
        *out_s = c;
        *out_c = -s;
    } else if (q == 2) {
        *out_s = -s;
        *out_c = -c;
    } else {
        *out_s = -c;
        *out_c = s;
    }
}

static inline double kp_sin_d(double x) {
    double s = 0.0, c = 1.0;
    kp_sincos_d(x, &s, &c);
    return s;
}

static inline double kp_cos_d(double x) {
    double s = 0.0, c = 1.0;
    kp_sincos_d(x, &s, &c);
    return c;
}

static inline double kp_tan_d(double x) {
    double s = 0.0, c = 1.0;
    kp_sincos_d(x, &s, &c);
    return (c == 0.0) ? 0.0 : (s / c);
}

static inline double kp_ldexp2_d(double x, int exp2) {
    if (x == 0.0 || exp2 == 0) return x;
    if (exp2 > 1023) return (x > 0.0) ? 1e308 : -1e308;
    if (exp2 < -1022) {
        /* Handle subnormal-range scaling in two safe steps */
        if (exp2 < -2000) return 0.0;
        double scale1 = 0.0;
        uint64_t b1 = (uint64_t)(1023 - 1022) << 52;
        memcpy(&scale1, &b1, sizeof(scale1));
        x *= scale1;
        exp2 += 1022;
        if (exp2 < -1022) return 0.0;
    }
    double scale = 0.0;
    uint64_t bits = (uint64_t)(exp2 + 1023) << 52;
    memcpy(&scale, &bits, sizeof(scale));
    return x * scale;
}

static inline double kp_ln_d(double x) {
    if (!(x > 0.0) || !kp_is_finite_d(x)) return -1e300;
    int e = 0;
    uint64_t u = 0;
    memcpy(&u, &x, sizeof(u));
    uint64_t raw_e = (u >> 52) & 0x7FFu;
    if (raw_e == 0u) {
        /* Normalize subnormal input */
        x *= 18014398509481984.0; /* 2^54 */
        e -= 54;
        memcpy(&u, &x, sizeof(u));
        raw_e = (u >> 52) & 0x7FFu;
    }
    e += (int)raw_e - 1023;
    u = (u & 0x000FFFFFFFFFFFFFULL) | ((uint64_t)1023u << 52);
    double m = 1.0;
    memcpy(&m, &u, sizeof(m));
    if (m > 1.4142135623730950488) {
        m *= 0.5;
        e += 1;
    }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double poly = 1.0 + t2 * (
        1.0 / 3.0 + t2 * (
        1.0 / 5.0 + t2 * (
        1.0 / 7.0 + t2 * (
        1.0 / 9.0 + t2 * (
        1.0 / 11.0 + t2 * (
        1.0 / 13.0 + t2 * (
        1.0 / 15.0 + t2 * (
        1.0 / 17.0))))))));
    return (double)e * KP_LN2 + 2.0 * t * poly;
}

static inline double kp_exp_d(double x) {
    if (x != x) return 1.0;
    if (x > 709.0) return 1e308;
    if (x < -745.0) return 0.0;
    double kd = kp_floor_d(x * KP_INV_LN2 + 0.5);
    int k = (int)kd;
    double r = (x - kd * KP_LN2_HI) - kd * KP_LN2_LO;
    /* Degree-13 Taylor on [-ln2/2, ln2/2]: |err| < 4e-18 */
    double p = 1.0 + r * (1.0 + r * (
        0.5 + r * (
        1.0 / 6.0 + r * (
        1.0 / 24.0 + r * (
        1.0 / 120.0 + r * (
        1.0 / 720.0 + r * (
        1.0 / 5040.0 + r * (
        1.0 / 40320.0 + r * (
        1.0 / 362880.0 + r * (
        1.0 / 3628800.0 + r * (
        1.0 / 39916800.0 + r * (
        1.0 / 479001600.0 + r * (
        1.0 / 6227020800.0)))))))))))));
    return kp_ldexp2_d(p, k);
}

static inline double kp_pow_d(double base, double ex) {
    if (ex == 0.0) return 1.0;
    if (base == 1.0) return 1.0;
    if (base <= 0.0) return 0.0;
    if (ex == 1.0) return base;
    if (ex == 0.5) return kp_sqrt_d(base);
    if (ex == 2.0) return base * base;
    return kp_exp_d(ex * kp_ln_d(base));
}

/* =========================================================================
 * Overflow-Safe Dimensions, Allocation & Dynamic Vector Helpers
 * ========================================================================= */

static inline int valid_dims(int w, int h) {
    if (w <= 0 || h <= 0 || w > KOMAPRESS_MAX_DIM || h > KOMAPRESS_MAX_DIM) {
        return 0;
    }
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    if (sw > (size_t)INT_MAX / sh) {
        return 0;
    }
    return 1;
}

static inline int kp_boxes4_valid(const int *boxes4, int n) {
    const int k_max = 1 << 24;
    for (int i = 0; i < n * 4; i++) {
        if (boxes4[i] < -k_max || boxes4[i] > k_max) return 0;
    }
    return 1;
}

static inline int kp_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return 0;
    *out = a * b;
    return 1;
}

static inline void *kp_malloc_n(size_t count, size_t elem_size) {
    size_t total = 0u;
    if (!kp_mul_size(count, elem_size, &total)) return NULL;
    return malloc(total == 0u ? 1u : total);
}

static inline void *kp_calloc_n(size_t count, size_t elem_size) {
    size_t total = 0u;
    if (!kp_mul_size(count, elem_size, &total)) return NULL;
    return calloc(count == 0u ? 1u : count, elem_size == 0u ? 1u : elem_size);
}

typedef struct kp_ivec_t {
    int32_t *data;
    int32_t len;
    int32_t cap;
} kp_ivec_t;

static inline void kp_ivec_free(kp_ivec_t *v) {
    free(v->data);
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static inline int kp_ivec_reserve(kp_ivec_t *v, int32_t need) {
    if (need <= v->cap) return 1;
    int32_t ncap = (v->cap > 0) ? v->cap : 16;
    while (ncap < need) {
        if (ncap > INT_MAX / 2) {
            ncap = need;
            break;
        }
        ncap *= 2;
    }
    size_t bytes = 0u;
    if (!kp_mul_size((size_t)ncap, sizeof(int32_t), &bytes)) return 0;
    int32_t *p = (int32_t *)realloc(v->data, bytes);
    if (!p) return 0;
    v->data = p;
    v->cap = ncap;
    return 1;
}

static inline int kp_ivec_push(kp_ivec_t *v, int32_t val) {
    if (v->len >= v->cap && !kp_ivec_reserve(v, v->len + 1)) return 0;
    v->data[v->len++] = val;
    return 1;
}

typedef struct kp_dvec_t {
    double *data;
    int32_t len;
    int32_t cap;
} kp_dvec_t;

static inline void kp_dvec_free(kp_dvec_t *v) {
    free(v->data);
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static inline int kp_dvec_reserve(kp_dvec_t *v, int32_t need) {
    if (need <= v->cap) return 1;
    int32_t ncap = (v->cap > 0) ? v->cap : 16;
    while (ncap < need) {
        if (ncap > INT_MAX / 2) {
            ncap = need;
            break;
        }
        ncap *= 2;
    }
    size_t bytes = 0u;
    if (!kp_mul_size((size_t)ncap, sizeof(double), &bytes)) return 0;
    double *p = (double *)realloc(v->data, bytes);
    if (!p) return 0;
    v->data = p;
    v->cap = ncap;
    return 1;
}

static inline int kp_dvec_push(kp_dvec_t *v, double val) {
    if (v->len >= v->cap && !kp_dvec_reserve(v, v->len + 1)) return 0;
    v->data[v->len++] = val;
    return 1;
}

typedef struct kp_u8vec_t {
    uint8_t *data;
    int32_t len;
    int32_t cap;
} kp_u8vec_t;

static inline void kp_u8vec_free(kp_u8vec_t *v) {
    free(v->data);
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static inline int kp_u8vec_reserve(kp_u8vec_t *v, int32_t need) {
    if (need <= v->cap) return 1;
    int32_t ncap = (v->cap > 0) ? v->cap : 64;
    while (ncap < need) {
        if (ncap > INT_MAX / 2) {
            ncap = need;
            break;
        }
        ncap *= 2;
    }
    uint8_t *p = (uint8_t *)realloc(v->data, (size_t)ncap);
    if (!p) return 0;
    v->data = p;
    v->cap = ncap;
    return 1;
}

static inline int kp_u8vec_append(kp_u8vec_t *v, const uint8_t *src, int32_t n) {
    if (n <= 0) return 1;
    if (v->len > INT_MAX - n) return 0;
    if (!kp_u8vec_reserve(v, v->len + n)) return 0;
    memcpy(v->data + v->len, src, (size_t)n);
    v->len += n;
    return 1;
}

/* =========================================================================
 * Shared Histogram & Border-Ring Utilities
 * ========================================================================= */

/* Exact linear-interpolated percentile from a 256-bin uint8 histogram (matches NumPy/Python _hist_percentile). */
static inline double kp_hist_percentile_d(const int32_t *hist256, int n_bins, int64_t total, double pct) {
    if (total <= 0) return 0.0;
    if (total == 1) {
        for (int v = 0; v < n_bins; v++) {
            if (hist256[v] > 0) return (double)v;
        }
        return 0.0;
    }
    double idx = (pct / 100.0) * (double)(total - 1);
    int64_t i_lo = (int64_t)idx;
    int64_t i_hi = (idx > (double)i_lo) ? (i_lo + 1) : i_lo;
    int64_t run = 0;
    int v_lo = 0, v_hi = 0;
    int got_lo = 0;
    for (int v = 0; v < n_bins; v++) {
        run += (int64_t)hist256[v];
        if (!got_lo && run >= i_lo + 1) {
            v_lo = v;
            got_lo = 1;
        }
        if (run >= i_hi + 1) {
            v_hi = v;
            break;
        }
    }
    if (i_lo == i_hi) return (double)v_lo;
    return (double)v_lo + (idx - (double)i_lo) * (double)(v_hi - v_lo);
}

/* Sample 4-sided rectangular border ring into hist256 (exact match to Python _geom.sample_border_ring). */
static inline int64_t kp_border_ring_hist(
    const uint8_t *arr, int w, int h, int inset, int thickness, int32_t *hist256
) {
    memset(hist256, 0, 256u * sizeof(int32_t));
    int t = (thickness < 1) ? 1 : thickness;
    int m = (inset < 0) ? 0 : inset;
    int64_t total = 0;
    if ((m == 0 && t == 1) || h <= 2 * (m + t) || w <= 2 * (m + t)) {
        const uint8_t *top = arr;
        const uint8_t *bot = arr + (size_t)(h - 1) * (size_t)w;
        for (int x = 0; x < w; x++) {
            hist256[top[x]]++;
            hist256[bot[x]]++;
        }
        for (int y = 0; y < h; y++) {
            const uint8_t *row = arr + (size_t)y * (size_t)w;
            hist256[row[0]]++;
            hist256[row[w - 1]]++;
        }
        return (int64_t)(2 * w + 2 * h);
    }
    for (int y = m; y < m + t; y++) {
        const uint8_t *row = arr + (size_t)y * (size_t)w;
        for (int x = m; x < w - m; x++) hist256[row[x]]++;
    }
    for (int y = h - m - t; y < h - m; y++) {
        const uint8_t *row = arr + (size_t)y * (size_t)w;
        for (int x = m; x < w - m; x++) hist256[row[x]]++;
    }
    for (int y = m; y < h - m; y++) {
        const uint8_t *row = arr + (size_t)y * (size_t)w;
        for (int x = m; x < m + t; x++) hist256[row[x]]++;
        for (int x = w - m - t; x < w - m; x++) hist256[row[x]]++;
    }
    total = 2LL * (int64_t)t * (int64_t)(w - 2 * m) + 2LL * (int64_t)t * (int64_t)(h - 2 * m);
    return total;
}

static inline int kp_border_ring_median(const uint8_t *bp, int w, int h) {
    int32_t hist[256];
    memset(hist, 0, sizeof(hist));
    int64_t total = 0;
    int band = (h > 8 && w > 8) ? 4 : 1;
    for (int y = 0; y < band; y++) {
        const uint8_t *r0 = bp + (size_t)y * (size_t)w;
        const uint8_t *r1 = bp + (size_t)(h - band + y) * (size_t)w;
        for (int x = 0; x < w; x++) {
            hist[r0[x]]++;
            hist[r1[x]]++;
        }
        total += (int64_t)w * 2LL;
    }
    for (int y = 0; y < h; y++) {
        const uint8_t *row = bp + (size_t)y * (size_t)w;
        for (int x = 0; x < band; x++) {
            hist[row[x]]++;
            hist[row[w - band + x]]++;
        }
        total += (int64_t)band * 2LL;
    }
    double med = kp_hist_percentile_d(hist, 256, total, 50.0);
    return kp_clamp_i(kp_round_half_even_d(med), 0, 255);
}

static inline double kp_patch_frac_le(
    const uint8_t *p, int stride, int r0, int r1, int c0, int c1, uint8_t thr
) {
    if (r1 <= r0 || c1 <= c0) return 0.0;
    int64_t cnt = 0;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = p + (size_t)r * (size_t)stride;
        for (int c = c0; c < c1; c++) cnt += (row[c] <= thr);
    }
    return (double)cnt / (double)((int64_t)(r1 - r0) * (int64_t)(c1 - c0));
}

static inline double kp_patch_frac_lt(
    const uint8_t *p, int stride, int r0, int r1, int c0, int c1, uint8_t thr
) {
    if (r1 <= r0 || c1 <= c0) return 0.0;
    int64_t cnt = 0;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = p + (size_t)r * (size_t)stride;
        for (int c = c0; c < c1; c++) cnt += (row[c] < thr);
    }
    return (double)cnt / (double)((int64_t)(r1 - r0) * (int64_t)(c1 - c0));
}

static inline double kp_patch_frac_ge(
    const uint8_t *p, int stride, int r0, int r1, int c0, int c1, uint8_t thr
) {
    if (r1 <= r0 || c1 <= c0) return 0.0;
    int64_t cnt = 0;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = p + (size_t)r * (size_t)stride;
        for (int c = c0; c < c1; c++) cnt += (row[c] >= thr);
    }
    return (double)cnt / (double)((int64_t)(r1 - r0) * (int64_t)(c1 - c0));
}

static inline double kp_patch_frac_gt(
    const uint8_t *p, int stride, int r0, int r1, int c0, int c1, uint8_t thr
) {
    if (r1 <= r0 || c1 <= c0) return 0.0;
    int64_t cnt = 0;
    for (int r = r0; r < r1; r++) {
        const uint8_t *row = p + (size_t)r * (size_t)stride;
        for (int c = c0; c < c1; c++) cnt += (row[c] > thr);
    }
    return (double)cnt / (double)((int64_t)(r1 - r0) * (int64_t)(c1 - c0));
}

#endif /* KOMAPRESS_KP_INTERNAL_H */
