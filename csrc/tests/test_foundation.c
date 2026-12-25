#include "kp_internal.h"
#include "tests/kp_test_harness.h"
#include "tests/kp_test_canvas.h"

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

int main(int argc, char **argv) {
    kp_test_init(argc, argv);
    KP_RUN_TEST(test_freestanding_trig_and_sqrt);
    KP_RUN_TEST(test_freestanding_ln_exp_pow);
    KP_RUN_TEST(test_dynamic_vectors_and_canvas);
    return kp_test_summary("test_foundation");
}
