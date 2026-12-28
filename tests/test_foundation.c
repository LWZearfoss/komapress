#include "kp_internal.h"
#include "kp_seg_internal.h"
#include "kp_test_harness.h"
#include "kp_test_canvas.h"

#include <float.h>
#include <limits.h>
#include <math.h>

static void test_freestanding_trig_and_sqrt(void) {
    for (int i = -720; i <= 720; i++) {
        double rad = (double)i * 0.017453292519943295;
        KP_CHECK_NEAR(kp_sin_d(rad), sin(rad), 1e-12);
        KP_CHECK_NEAR(kp_cos_d(rad), cos(rad), 1e-12);
        if (fabs(cos(rad)) > 0.05) {
            KP_CHECK_NEAR(kp_tan_d(rad), tan(rad), 1e-11);
        }
    }
    const double sq_vals[] = {0.0, 1e-12, 0.25, 0.5, 1.0, 2.0, 3.0, 12345.6789, 1e12};
    for (size_t i = 0; i < sizeof(sq_vals) / sizeof(sq_vals[0]); i++) {
        KP_CHECK_NEAR(kp_sqrt_d(sq_vals[i]), sqrt(sq_vals[i]), 1e-12 * (1.0 + sqrt(sq_vals[i])));
    }
    KP_CHECK_NEAR(kp_hypot_d(3.0, 4.0), 5.0, 1e-14);
    KP_CHECK_NEAR(kp_hypot_d(-1e150, 1e150), sqrt(2.0) * 1e150, 1e137);
}

static void test_freestanding_ln_exp_pow(void) {
    const double gammas[] = {0.5, 0.8, 1.0, 1.06, 1.15, 1.25, 1.5, 2.2};
    for (size_t g = 0; g < sizeof(gammas) / sizeof(gammas[0]); g++) {
        for (int i = 0; i < 256; i++) {
            double x = (double)i / 255.0;
            double got = kp_pow_d(x, gammas[g]);
            double ref = pow(x, gammas[g]);
            KP_CHECK_NEAR(got, ref, 1e-12);
            int lut_got = kp_clamp_i(kp_round_half_even_d(got * 255.0), 0, 255);
            int lut_ref = kp_clamp_i(kp_round_half_even_d(ref * 255.0), 0, 255);
            KP_CHECK_EQ(lut_got, lut_ref);
        }
    }
    for (int i = -40; i <= 40; i++) {
        double x = (double)i * 0.5;
        KP_CHECK_NEAR(kp_exp_d(x), exp(x), 1e-12 * (1.0 + exp(x)));
    }
    for (int i = -10; i <= 10; i++) {
        double x = pow(10.0, (double)i * 0.5);
        KP_CHECK_NEAR(kp_ln_d(x), log(x), 1e-12 * (1.0 + fabs(log(x))));
    }
}

static void test_dynamic_vectors_and_canvas(void) {
    kp_ivec_t iv = {0};
    kp_dvec_t dv = {0};
    kp_u8vec_t uv = {0};
    for (int i = 0; i < 500; i++) {
        KP_CHECK(kp_ivec_push(&iv, i * 3 - 7));
        KP_CHECK(kp_dvec_push(&dv, (double)i * 0.25));
    }
    uint8_t chunk[5] = {1, 2, 3, 4, 5};
    for (int i = 0; i < 40; i++) {
        KP_CHECK(kp_u8vec_append(&uv, chunk, 5));
    }
    KP_CHECK_EQ(iv.len, 500);
    KP_CHECK_EQ(iv.data[499], 499 * 3 - 7);
    KP_CHECK_EQ(dv.len, 500);
    KP_CHECK_NEAR(dv.data[400], 100.0, 1e-15);
    KP_CHECK_EQ(uv.len, 200);
    KP_CHECK_EQ(uv.data[199], 5);
    kp_ivec_free(&iv);
    kp_dvec_free(&dv);
    kp_u8vec_free(&uv);

    kp_canvas_t c = kp_canvas_new(100, 120, 255);
    kp_canvas_draw_panel(&c, 10, 10, 90, 110, 3, 240, 10);
    kp_canvas_draw_bubble(&c, 50, 60, 20, 25, 2, 0);
    kp_canvas_t m = kp_canvas_mirror_x(&c);
    KP_CHECK_EQ(m.px[10 * 100 + 89], c.px[10 * 100 + 10]);
    kp_canvas_free(&c);
    kp_canvas_free(&m);
}

static void test_freestanding_math_edge_cases_and_precision(void) {
    /* 1) kp_sqrt_d on +Inf, negative, subnormals (DBL_TRUE_MIN, 2e-308), and extreme normal values */
    double pinf = HUGE_VAL;
    double ninf = -HUGE_VAL;
    KP_CHECK(isinf(kp_sqrt_d(pinf)) && kp_sqrt_d(pinf) > 0.0);
    KP_CHECK(kp_sqrt_d(ninf) == 0.0);
    KP_CHECK(kp_sqrt_d(-1.0) == 0.0);
    KP_CHECK(kp_sqrt_d(0.0) == 0.0);
    const double sub_vals[] = {
        DBL_TRUE_MIN, DBL_TRUE_MIN * 17.0, 2.0e-308, DBL_MIN * 0.5, DBL_MIN, 1.0e305
    };
    for (size_t i = 0; i < sizeof(sub_vals) / sizeof(sub_vals[0]); i++) {
        double got = kp_sqrt_d(sub_vals[i]);
        double ref = sqrt(sub_vals[i]);
        KP_CHECK(isfinite(got) && got > 0.0);
        KP_CHECK(fabs(got - ref) <= 1e-12 * ref);
    }

    /* 2) kp_is_finite_d / kp_ln_d across > 1e300 finite doubles (not misclassified as Inf!) */
    KP_CHECK_EQ(kp_is_finite_d(1.0e305), 1);
    KP_CHECK_EQ(kp_is_finite_d(-1.0e305), 1);
    KP_CHECK_EQ(kp_is_finite_d(pinf), 0);
    KP_CHECK_EQ(kp_is_finite_d(NAN), 0);
    KP_CHECK_EQ(kp_is_finite_f(1.0e35f), 1);
    KP_CHECK_EQ(kp_is_finite_f((float)pinf), 0);
    KP_CHECK_EQ(kp_is_finite_f(NAN), 0);
    KP_CHECK_NEAR(kp_ln_d(1.0e305), log(1.0e305), 1e-11 * fabs(log(1.0e305)));

    /* 3) kp_abs_i(INT_MIN) saturates safely without UB */
    KP_CHECK_EQ(kp_abs_i(INT_MIN), INT_MAX);
    KP_CHECK_EQ(kp_abs_i(-42), 42);
    KP_CHECK_EQ(kp_abs_i(42), 42);

    /* 4) kp_seg_exp_neg_f precision (< 5e-6 relative error across [0, 12]) + NaN/negative/tail guards */
    for (int i = 0; i <= 1200; i++) {
        float x = (float)i * 0.01f;
        float got = kp_seg_exp_neg_f(x);
        float ref = expf(-x);
        KP_CHECK(isfinite(got));
        KP_CHECK(fabsf(got - ref) <= 5e-6f * ref + 1e-7f);
    }
    KP_CHECK(kp_seg_exp_neg_f(0.0f) == 1.0f);
    KP_CHECK(kp_seg_exp_neg_f(-1.5f) == 1.0f);
    KP_CHECK(kp_seg_exp_neg_f(NAN) == 0.0f);
    KP_CHECK(kp_seg_exp_neg_f(100.0f) == 0.0f);

    /* 5) kp_seg_llround_d eliminates 0.49999999999999994 double-rounding + guards NaN/overflow */
    KP_CHECK_EQ(kp_seg_llround_d(0.49999999999999994), 0LL);
    KP_CHECK_EQ(kp_seg_llround_d(-0.49999999999999994), 0LL);
    KP_CHECK_EQ(kp_seg_llround_d(0.5), 1LL);
    KP_CHECK_EQ(kp_seg_llround_d(-0.5), -1LL);
    KP_CHECK_EQ(kp_seg_llround_d(NAN), 0LL);
    KP_CHECK_EQ(kp_seg_llround_d(1e30), (int64_t)LLONG_MAX);
    KP_CHECK_EQ(kp_seg_llround_d(-1e30), (int64_t)LLONG_MIN);
}

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_freestanding_trig_and_sqrt);
    KP_RUN_TEST(test_freestanding_ln_exp_pow);
    KP_RUN_TEST(test_dynamic_vectors_and_canvas);
    KP_RUN_TEST(test_freestanding_math_edge_cases_and_precision);
    return kp_test_summary("test_foundation");
}
