#include "kp_internal.h"

static double kp_lanczos3_w(double x) {
    if (x < 0.0) x = -x;
    if (x < 1e-9) return 1.0;
    if (x >= 3.0) return 0.0;
    double px = 3.14159265358979323846 * x;
    double px3 = px / 3.0;
    return (kp_sin_d(px) / px) * (kp_sin_d(px3) / px3);
}

static double kp_bicubic_w(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((1.5 * x - 2.5) * x) * x + 1.0;
    if (x < 2.0) return (((-0.5 * x + 2.5) * x) - 4.0) * x + 2.0;
    return 0.0;
}

static int kp_build_resample_coeffs(
    int in_size,
    int out_size,
    int is_lanczos,
    int **out_bounds,
    int16_t **out_kk
) {
    double scale = (double)in_size / (double)out_size;
    double fscale = (scale > 1.0) ? scale : 1.0;
    double support = (is_lanczos ? 3.0 : 2.0) * fscale;
    int sup_ceil = (int)support;
    if ((double)sup_ceil < support) sup_ceil++;
    int ksize = sup_ceil * 2 + 1;
    int *bounds = (int *)calloc((size_t)out_size * 2u, sizeof(int));
    int16_t *kk = (int16_t *)calloc((size_t)out_size * (size_t)ksize, sizeof(int16_t));
    double *tmp = (double *)calloc((size_t)ksize, sizeof(double));
    if (!bounds || !kk || !tmp) {
        free(bounds); free(kk); free(tmp);
        return -1;
    }
    /* Exact-D1 symmetric Q14 tap quantization: build xx in [0 .. (out_size - 1) / 2] and mirror
     * xx' = out_size - 1 - xx exactly, while quantizing an odd center column in symmetric pairs.
     * Guarantees sum(k[i]) == 16384 AND k[out_size - 1 - xx][i] == k[xx][cnt - 1 - i] bit-for-bit! */
    int half = (out_size + 1) / 2;
    for (int xx = 0; xx < half; xx++) {
        int mir = out_size - 1 - xx;
        int is_mid = (xx == mir);
        double center = is_mid ? (0.5 * (double)in_size) : (((double)xx + 0.5) * scale);
        int xmin = (int)kp_floor_d(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = is_mid ? (in_size - xmin) : (int)kp_floor_d(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        if (is_mid && (xmax - xmin) > ksize) {
            int trim = ((xmax - xmin) - ksize + 1) / 2;
            xmin += trim;
            xmax -= trim;
        }
        int cnt = xmax - xmin;
        if (cnt > ksize) cnt = ksize;
        if (cnt <= 0) {
            xmin = (xmin >= in_size) ? (in_size - 1) : xmin;
            kk[(size_t)xx * (size_t)ksize] = 16384;
            bounds[xx * 2] = xmin;
            bounds[xx * 2 + 1] = 1;
            if (!is_mid) {
                kk[(size_t)mir * (size_t)ksize] = 16384;
                bounds[mir * 2] = in_size - 1 - xmin;
                bounds[mir * 2 + 1] = 1;
            }
            continue;
        }
        double ww = 0.0;
        if (is_mid) {
            int chalf = (cnt + 1) / 2;
            for (int i = 0; i < chalf; i++) {
                double dx = ((double)(xmin + i) - center + 0.5) / fscale;
                double w = is_lanczos ? kp_lanczos3_w(dx) : kp_bicubic_w(dx);
                tmp[i] = w;
                tmp[cnt - 1 - i] = w;
                ww += (i == cnt - 1 - i) ? w : (2.0 * w);
            }
        } else {
            for (int i = 0; i < cnt; i++) {
                double dx = ((double)(xmin + i) - center + 0.5) / fscale;
                double w = is_lanczos ? kp_lanczos3_w(dx) : kp_bicubic_w(dx);
                tmp[i] = w;
                ww += w;
            }
        }
        int16_t *k = kk + (size_t)xx * (size_t)ksize;
        double inv = (ww != 0.0) ? (16384.0 / ww) : 0.0;
        if (is_mid) {
            int sum = 0;
            int chalf = cnt / 2;
            double qerr = 0.0;
            for (int i = 0; i < chalf; i++) {
                double v = tmp[i] * inv + qerr;
                int q = (int)(v >= 0.0 ? (v + 0.5) : (v - 0.5));
                qerr = v - (double)q;
                k[i] = (int16_t)q;
                k[cnt - 1 - i] = (int16_t)q;
                sum += 2 * q;
            }
            if ((cnt & 1) != 0) {
                k[chalf] = (int16_t)(16384 - sum);
            } else if (sum != 16384 && chalf > 0) {
                int diff = (16384 - sum) / 2;
                k[chalf - 1] = (int16_t)((int)k[chalf - 1] + diff);
                k[chalf] = (int16_t)((int)k[chalf] + diff);
            }
        } else {
            double qerr = 0.0;
            for (int i = 0; i < cnt; i++) {
                double v = tmp[i] * inv + qerr;
                int q = (int)(v >= 0.0 ? (v + 0.5) : (v - 0.5));
                qerr = v - (double)q;
                k[i] = (int16_t)q;
            }
        }
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = cnt;
        if (!is_mid) {
            int16_t *km = kk + (size_t)mir * (size_t)ksize;
            for (int i = 0; i < cnt; i++) km[i] = k[cnt - 1 - i];
            bounds[mir * 2] = in_size - (xmin + cnt);
            bounds[mir * 2 + 1] = cnt;
        }
    }
    free(tmp);
    *out_bounds = bounds;
    *out_kk = kk;
    return ksize;
}

static uint8_t kp_clamp_q14_u8(int32_t acc) {
    if (acc <= 0) return 0u;
    int32_t v = acc >> 14;
    return (uint8_t)(v > 255 ? 255 : v);
}

static int resize_u8_separable_scalar(
    const uint8_t *src,
    int src_stride,
    int sw,
    int sh,
    uint8_t *dst,
    int dst_stride,
    int dw,
    int dh,
    int is_lanczos
) {
    int *hb = NULL, *vb = NULL;
    int16_t *hk = NULL, *vk = NULL;
    int hksize = kp_build_resample_coeffs(sw, dw, is_lanczos, &hb, &hk);
    int vksize = kp_build_resample_coeffs(sh, dh, is_lanczos, &vb, &vk);
    if (hksize <= 0 || vksize <= 0) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }
    size_t tmp_sz = 0u;
    if (!kp_mul_size((size_t)sh, (size_t)dw, &tmp_sz) || tmp_sz > (256u * 1024u * 1024u)) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }
    uint8_t *tmp = (uint8_t *)malloc(tmp_sz);
    if (!tmp) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }
    for (int y = 0; y < sh; y++) {
        const uint8_t *restrict srow = src + (size_t)y * (size_t)src_stride;
        uint8_t *restrict trow = tmp + (size_t)y * (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int xmin = hb[x * 2], cnt = hb[x * 2 + 1];
            const int16_t *k = hk + (size_t)x * (size_t)hksize;
            const uint8_t *sp = srow + xmin;
            int32_t acc = 8192;
            for (int i = 0; i < cnt; i++) acc += (int32_t)sp[i] * (int32_t)k[i];
            trow[x] = kp_clamp_q14_u8(acc);
        }
    }
    for (int y = 0; y < dh; y++) {
        int ymin = vb[y * 2], cnt = vb[y * 2 + 1];
        const int16_t *k = vk + (size_t)y * (size_t)vksize;
        uint8_t *restrict drow = dst + (size_t)y * (size_t)dst_stride;
        for (int x = 0; x < dw; x++) {
            int32_t acc = 8192;
            for (int i = 0; i < cnt; i++) {
                acc += (int32_t)tmp[(size_t)(ymin + i) * (size_t)dw + (size_t)x] * (int32_t)k[i];
            }
            drow[x] = kp_clamp_q14_u8(acc);
        }
    }
    free(tmp); free(hb); free(hk); free(vb); free(vk);
    return 0;
}

#if KP_AVX2_DISPATCH
KP_TARGET_AVX2 static int resize_u8_separable_avx2(
    const uint8_t *src,
    int src_stride,
    int sw,
    int sh,
    uint8_t *dst,
    int dst_stride,
    int dw,
    int dh,
    int is_lanczos
) {
    int *hb = NULL, *vb = NULL;
    int16_t *hk = NULL, *vk = NULL;
    int hksize = kp_build_resample_coeffs(sw, dw, is_lanczos, &hb, &hk);
    int vksize = kp_build_resample_coeffs(sh, dh, is_lanczos, &vb, &vk);
    if (hksize <= 0 || vksize <= 0) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }

    /* Unified H -> V pass order matches scalar, WASM, and Pillow bit-for-bit across all architectures! */
    const __m256i v_half = _mm256_set1_epi32(8192);
    size_t tmp_sz = 0u;
    if (!kp_mul_size((size_t)sh, (size_t)dw, &tmp_sz) || tmp_sz > (256u * 1024u * 1024u)) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }
    uint8_t *tmp = (uint8_t *)malloc(tmp_sz);
    if (!tmp) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }
    int y = 0;
    for (; y + 4 <= sh; y += 4) {
        const uint8_t *r0 = src + (size_t)y * (size_t)src_stride;
        const uint8_t *r1 = r0 + (size_t)src_stride;
        const uint8_t *r2 = r1 + (size_t)src_stride;
        const uint8_t *r3 = r2 + (size_t)src_stride;
        uint8_t *t0 = tmp + (size_t)y * (size_t)dw;
        uint8_t *t1 = t0 + (size_t)dw;
        uint8_t *t2 = t1 + (size_t)dw;
        uint8_t *t3 = t2 + (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int xmin = hb[x * 2], cnt = hb[x * 2 + 1];
            const int16_t *k = hk + (size_t)x * (size_t)hksize;
            int32_t a0 = 8192, a1 = 8192, a2 = 8192, a3 = 8192;
            int i = 0;
            for (; i + 8 <= cnt; i += 8) {
                __m128i w8 = _mm_loadu_si128((const __m128i *)(k + i));
                __m128i p0 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(r0 + xmin + i))), w8);
                __m128i p1 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(r1 + xmin + i))), w8);
                __m128i p2 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(r2 + xmin + i))), w8);
                __m128i p3 = _mm_madd_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i *)(r3 + xmin + i))), w8);
                __m128i s01 = _mm_hadd_epi32(p0, p1);
                __m128i s23 = _mm_hadd_epi32(p2, p3);
                __m128i s0123 = _mm_hadd_epi32(s01, s23);
                a0 += _mm_extract_epi32(s0123, 0);
                a1 += _mm_extract_epi32(s0123, 1);
                a2 += _mm_extract_epi32(s0123, 2);
                a3 += _mm_extract_epi32(s0123, 3);
            }
            for (; i < cnt; i++) {
                int32_t kw = (int32_t)k[i];
                a0 += (int32_t)r0[xmin + i] * kw;
                a1 += (int32_t)r1[xmin + i] * kw;
                a2 += (int32_t)r2[xmin + i] * kw;
                a3 += (int32_t)r3[xmin + i] * kw;
            }
            t0[x] = kp_clamp_q14_u8(a0);
            t1[x] = kp_clamp_q14_u8(a1);
            t2[x] = kp_clamp_q14_u8(a2);
            t3[x] = kp_clamp_q14_u8(a3);
        }
    }
    for (; y < sh; y++) {
        const uint8_t *r0 = src + (size_t)y * (size_t)src_stride;
        uint8_t *t0 = tmp + (size_t)y * (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int xmin = hb[x * 2], cnt = hb[x * 2 + 1];
            const int16_t *k = hk + (size_t)x * (size_t)hksize;
            int32_t a0 = 8192;
            for (int i = 0; i < cnt; i++) a0 += (int32_t)r0[xmin + i] * (int32_t)k[i];
            t0[x] = kp_clamp_q14_u8(a0);
        }
    }
    for (int yd = 0; yd < dh; yd++) {
        int ymin = vb[yd * 2], cnt = vb[yd * 2 + 1];
        const int16_t *k = vk + (size_t)yd * (size_t)vksize;
        uint8_t *restrict drow = dst + (size_t)yd * (size_t)dst_stride;
        int x = 0;
        for (; x + 16 <= dw; x += 16) {
            __m256i acc0 = v_half;
            __m256i acc1 = v_half;
            for (int i = 0; i < cnt; i++) {
                __m256i kw = _mm256_set1_epi32((int32_t)k[i]);
                __m128i p16 = _mm_loadu_si128((const __m128i *)(tmp + (size_t)(ymin + i) * (size_t)dw + (size_t)x));
                __m256i p0 = _mm256_cvtepu8_epi32(p16);
                __m256i p1 = _mm256_cvtepu8_epi32(_mm_srli_si128(p16, 8));
                acc0 = _mm256_add_epi32(acc0, _mm256_mullo_epi32(p0, kw));
                acc1 = _mm256_add_epi32(acc1, _mm256_mullo_epi32(p1, kw));
            }
            acc0 = _mm256_srai_epi32(acc0, 14);
            acc1 = _mm256_srai_epi32(acc1, 14);
            __m256i p16v = _mm256_permute4x64_epi64(_mm256_packs_epi32(acc0, acc1), 0xD8);
            __m128i out16 = _mm_packus_epi16(_mm256_castsi256_si128(p16v), _mm256_extracti128_si256(p16v, 1));
            _mm_storeu_si128((__m128i *)(drow + x), out16);
        }
        for (; x < dw; x++) {
            int32_t acc = 8192;
            for (int i = 0; i < cnt; i++) {
                acc += (int32_t)tmp[(size_t)(ymin + i) * (size_t)dw + (size_t)x] * (int32_t)k[i];
            }
            drow[x] = kp_clamp_q14_u8(acc);
        }
    }
    free(tmp); free(hb); free(hk); free(vb); free(vk);
    return 0;
}
#endif

#if KP_SIMD128_DISPATCH
static int resize_u8_separable_simd128(
    const uint8_t *src, int src_stride, int sw, int sh,
    uint8_t *dst, int dst_stride, int dw, int dh, int is_lanczos
) {
    int *hb = NULL, *vb = NULL;
    int16_t *hk = NULL, *vk = NULL;
    int hksize = kp_build_resample_coeffs(sw, dw, is_lanczos, &hb, &hk);
    int vksize = kp_build_resample_coeffs(sh, dh, is_lanczos, &vb, &vk);
    if (hksize <= 0 || vksize <= 0) { free(hb); free(hk); free(vb); free(vk); return -1; }
    size_t tmp_sz = 0u;
    if (!kp_mul_size((size_t)sh, (size_t)dw, &tmp_sz) || tmp_sz > (256u * 1024u * 1024u)) {
        free(hb); free(hk); free(vb); free(vk);
        return -1;
    }
    uint8_t *tmp = (uint8_t *)malloc(tmp_sz);
    if (!tmp) { free(hb); free(hk); free(vb); free(vk); return -1; }

    int y = 0;
    for (; y + 4 <= sh; y += 4) {
        const uint8_t *r0 = src + (size_t)y * (size_t)src_stride;
        const uint8_t *r1 = r0 + (size_t)src_stride;
        const uint8_t *r2 = r1 + (size_t)src_stride;
        const uint8_t *r3 = r2 + (size_t)src_stride;
        uint8_t *t0 = tmp + (size_t)y * (size_t)dw;
        uint8_t *t1 = t0 + (size_t)dw, *t2 = t1 + (size_t)dw, *t3 = t2 + (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int xmin = hb[x * 2], cnt = hb[x * 2 + 1];
            const int16_t *k = hk + (size_t)x * (size_t)hksize;
            int32_t a0 = 8192, a1 = 8192, a2 = 8192, a3 = 8192;
            int i = 0;
            for (; i + 8 <= cnt; i += 8) {
                kp_v128_i16 w8 = kp_v_load_i16(k + i);
                a0 += kp_v_dot_u8x8_i16x8(r0 + xmin + i, w8);
                a1 += kp_v_dot_u8x8_i16x8(r1 + xmin + i, w8);
                a2 += kp_v_dot_u8x8_i16x8(r2 + xmin + i, w8);
                a3 += kp_v_dot_u8x8_i16x8(r3 + xmin + i, w8);
            }
            for (; i < cnt; i++) {
                int32_t kw = (int32_t)k[i];
                a0 += (int32_t)r0[xmin + i] * kw; a1 += (int32_t)r1[xmin + i] * kw;
                a2 += (int32_t)r2[xmin + i] * kw; a3 += (int32_t)r3[xmin + i] * kw;
            }
            t0[x] = kp_clamp_q14_u8(a0); t1[x] = kp_clamp_q14_u8(a1);
            t2[x] = kp_clamp_q14_u8(a2); t3[x] = kp_clamp_q14_u8(a3);
        }
    }
    for (; y < sh; y++) {
        const uint8_t *r0 = src + (size_t)y * (size_t)src_stride;
        uint8_t *t0 = tmp + (size_t)y * (size_t)dw;
        for (int x = 0; x < dw; x++) {
            int xmin = hb[x * 2], cnt = hb[x * 2 + 1];
            const int16_t *k = hk + (size_t)x * (size_t)hksize;
            int32_t a0 = 8192;
            for (int i = 0; i < cnt; i++) a0 += (int32_t)r0[xmin + i] * (int32_t)k[i];
            t0[x] = kp_clamp_q14_u8(a0);
        }
    }
    kp_v128_i32 v_half = kp_v_splat_i32(8192);
    for (int yd = 0; yd < dh; yd++) {
        int ymin = vb[yd * 2], cnt = vb[yd * 2 + 1];
        const int16_t *k = vk + (size_t)yd * (size_t)vksize;
        uint8_t *restrict drow = dst + (size_t)yd * (size_t)dst_stride;
        int x = 0;
        for (; x + 16 <= dw; x += 16) {
            kp_v128_i32 acc0 = v_half, acc1 = v_half, acc2 = v_half, acc3 = v_half;
            for (int i = 0; i < cnt; i++) {
                kp_v_madd_u8x16_i16(
                    tmp + (size_t)(ymin + i) * (size_t)dw + (size_t)x, k[i],
                    &acc0, &acc1, &acc2, &acc3
                );
            }
            kp_v_pack_q14_u8x16(drow + x, acc0, acc1, acc2, acc3);
        }
        for (; x < dw; x++) {
            int32_t acc = 8192;
            for (int i = 0; i < cnt; i++) acc += (int32_t)tmp[(size_t)(ymin + i) * (size_t)dw + (size_t)x] * (int32_t)k[i];
            drow[x] = kp_clamp_q14_u8(acc);
        }
    }
    free(tmp); free(hb); free(hk); free(vb); free(vk);
    return 0;
}
#endif

KP_API int resize_u8_separable(
    const uint8_t *src,
    int src_stride,
    int sw,
    int sh,
    uint8_t *dst,
    int dst_stride,
    int dw,
    int dh,
    int is_lanczos
) {
    if (!src || !dst || !valid_dims(sw, sh) || !valid_dims(dw, dh)) return -1;
    if (src_stride < sw || dst_stride < dw) return -1;
    if (sw == dw && sh == dh) {
        for (int y = 0; y < sh; y++) {
            memcpy(dst + (size_t)y * (size_t)dst_stride, src + (size_t)y * (size_t)src_stride, (size_t)sw);
        }
        return 0;
    }
#if KP_AVX2_DISPATCH
    if (kp_has_avx2()) {
        return resize_u8_separable_avx2(src, src_stride, sw, sh, dst, dst_stride, dw, dh, is_lanczos);
    }
#elif KP_SIMD128_DISPATCH
    return resize_u8_separable_simd128(src, src_stride, sw, sh, dst, dst_stride, dw, dh, is_lanczos);
#endif
    return resize_u8_separable_scalar(src, src_stride, sw, sh, dst, dst_stride, dw, dh, is_lanczos);
}

int kp_resample_plan_init(kp_resample_plan_t *p, int sw, int sh, int dw, int dh, int is_lanczos) {
    if (!p || !valid_dims(sw, sh) || !valid_dims(dw, dh)) return -1;
    memset(p, 0, sizeof(*p));
    p->sw = sw; p->sh = sh; p->dw = dw; p->dh = dh;
    if (sw == dw && sh == dh) return 0;
    p->hksize = kp_build_resample_coeffs(sw, dw, is_lanczos, &p->hb, &p->hk);
    p->vksize = kp_build_resample_coeffs(sh, dh, is_lanczos, &p->vb, &p->vk);
    if (p->hksize <= 0 || p->vksize <= 0) {
        kp_resample_plan_free(p);
        return -1;
    }
    return 0;
}

void kp_resample_plan_free(kp_resample_plan_t *p) {
    if (!p) return;
    free(p->hb); free(p->hk); free(p->vb); free(p->vk); free(p->tmp);
    memset(p, 0, sizeof(*p));
}

int kp_resample_mask_roi_u8(
    kp_resample_plan_t *p, const uint8_t *src,
    int *out_x0, int *out_y0, int *out_x1, int *out_y1,
    uint8_t **io_roi_buf, size_t *io_roi_cap,
    uint8_t *dst_full
) {
    if (!p || !src || !out_x0 || !out_y0 || !out_x1 || !out_y1) return -1;
    *out_x0 = 0; *out_y0 = 0; *out_x1 = 0; *out_y1 = 0;
    int sw = p->sw, sh = p->sh, dw = p->dw, dh = p->dh;
    int sx0 = sw, sy0 = sh, sx1 = -1, sy1 = -1;
    for (int y = 0; y < sh; y++) {
        const uint8_t *sr = src + (size_t)y * (size_t)sw;
        int x = 0;
        for (; x + 8 <= sw; x += 8) {
            uint64_t w8;
            memcpy(&w8, sr + x, 8u);
            if (w8 == 0ULL) continue;
            for (int j = 0; j < 8; j++) {
                if (sr[x + j] != 0u) {
                    int gx = x + j;
                    if (gx < sx0) sx0 = gx;
                    if (gx > sx1) sx1 = gx;
                    if (y < sy0) sy0 = y;
                    if (y > sy1) sy1 = y;
                }
            }
        }
        for (; x < sw; x++) {
            if (sr[x] != 0u) {
                if (x < sx0) sx0 = x;
                if (x > sx1) sx1 = x;
                if (y < sy0) sy0 = y;
                if (y > sy1) sy1 = y;
            }
        }
    }
    if (sx1 < sx0 || sy1 < sy0) return 0;
    sx1++; sy1++;

    if (sw == dw && sh == dh) {
        int rw = sx1 - sx0, rh = sy1 - sy0;
        if (dst_full) {
            for (int y = sy0; y < sy1; y++) {
                memcpy(dst_full + (size_t)y * (size_t)dw + (size_t)sx0,
                       src + (size_t)y * (size_t)sw + (size_t)sx0, (size_t)rw);
            }
        } else if (io_roi_buf && io_roi_cap) {
            size_t need = (size_t)rw * (size_t)rh;
            if (need > *io_roi_cap) {
                uint8_t *nb = (uint8_t *)realloc(*io_roi_buf, need);
                if (!nb) return -1;
                *io_roi_buf = nb; *io_roi_cap = need;
            }
            for (int y = 0; y < rh; y++) {
                memcpy(*io_roi_buf + (size_t)y * (size_t)rw,
                       src + (size_t)(sy0 + y) * (size_t)sw + (size_t)sx0, (size_t)rw);
            }
        }
        *out_x0 = sx0; *out_y0 = sy0; *out_x1 = sx1; *out_y1 = sy1;
        return 1;
    }

    const int *hb = p->hb, *vb = p->vb;
    const int16_t *hk = p->hk, *vk = p->vk;
    int hksize = p->hksize, vksize = p->vksize;
    int dx0 = dw, dx1 = -1, dy0 = dh, dy1 = -1;
    for (int x = 0; x < dw; x++) {
        int xmin = hb[x * 2], xmax = xmin + hb[x * 2 + 1];
        if (xmin < sx1 && xmax > sx0) {
            if (x < dx0) dx0 = x;
            dx1 = x;
        }
    }
    for (int y = 0; y < dh; y++) {
        int ymin = vb[y * 2], ymax = ymin + vb[y * 2 + 1];
        if (ymin < sy1 && ymax > sy0) {
            if (y < dy0) dy0 = y;
            dy1 = y;
        }
    }
    if (dx1 < dx0 || dy1 < dy0) return 0;
    dx1++; dy1++;
    int rw = dx1 - dx0, rh = dy1 - dy0;
    int srh = sy1 - sy0;
    size_t tmp_need = (size_t)srh * (size_t)rw;
    if (tmp_need > p->tmp_cap) {
        uint8_t *nt = (uint8_t *)realloc(p->tmp, tmp_need);
        if (!nt) return -1;
        p->tmp = nt; p->tmp_cap = tmp_need;
    }
    uint8_t *tmp = p->tmp;
    for (int y = sy0; y < sy1; y++) {
        const uint8_t *restrict srow = src + (size_t)y * (size_t)sw;
        uint8_t *restrict trow = tmp + (size_t)(y - sy0) * (size_t)rw;
        for (int lx = 0; lx < rw; lx++) {
            int gx = dx0 + lx;
            int xmin = hb[gx * 2], cnt = hb[gx * 2 + 1];
            const int16_t *k = hk + (size_t)gx * (size_t)hksize;
            const uint8_t *sp = srow + xmin;
            int32_t acc = 8192;
            for (int i = 0; i < cnt; i++) acc += (int32_t)sp[i] * (int32_t)k[i];
            trow[lx] = kp_clamp_q14_u8(acc);
        }
    }
    uint8_t *dst_ptr = dst_full;
    if (!dst_ptr) {
        if (!io_roi_buf || !io_roi_cap) return -1;
        size_t rneed = (size_t)rw * (size_t)rh;
        if (rneed > *io_roi_cap) {
            uint8_t *nb = (uint8_t *)realloc(*io_roi_buf, rneed);
            if (!nb) return -1;
            *io_roi_buf = nb; *io_roi_cap = rneed;
        }
        dst_ptr = *io_roi_buf;
    }
    for (int ly = 0; ly < rh; ly++) {
        int gy = dy0 + ly;
        int ymin = vb[gy * 2], cnt = vb[gy * 2 + 1];
        const int16_t *k = vk + (size_t)gy * (size_t)vksize;
        uint8_t *restrict drow = dst_full
            ? (dst_full + (size_t)gy * (size_t)dw + (size_t)dx0)
            : (dst_ptr + (size_t)ly * (size_t)rw);
        int i_lo = (ymin < sy0) ? (sy0 - ymin) : 0;
        int i_hi = (ymin + cnt > sy1) ? (sy1 - ymin) : cnt;
        for (int lx = 0; lx < rw; lx++) {
            int32_t acc = 8192;
            for (int i = i_lo; i < i_hi; i++) {
                acc += (int32_t)tmp[(size_t)(ymin + i - sy0) * (size_t)rw + (size_t)lx] * (int32_t)k[i];
            }
            drow[lx] = kp_clamp_q14_u8(acc);
        }
    }
    *out_x0 = dx0; *out_y0 = dy0; *out_x1 = dx1; *out_y1 = dy1;
    return 1;
}


/*
 * Separable 1D sliding-window box-mean helper for integer C11 descreen kernel.
 */
static inline void kp_box_mean_u8_pass_mul16(
    const uint8_t *src, uint8_t *dst, int w, int h, int rad, uint32_t mul16,
    uint8_t *tmp, uint16_t *csum
) {
    /* Horizontal pass with sliding sum (branchless interior, exact 16-bit shift-multiply) */
    int x_fast0 = (rad < w) ? rad : w;
    int x_fast1 = (w - rad - 1 > x_fast0) ? (w - rad - 1) : x_fast0;
    uint32_t urad = (uint32_t)rad;
    for (int y = 0; y < h; y++) {
        const uint8_t *srow = src + (size_t)y * (size_t)w;
        uint8_t *trow = tmp + (size_t)y * (size_t)w;
        uint32_t sum = (uint32_t)srow[0] * (urad + 1u);
        for (int k = 1; k <= rad; k++) {
            int cx = (k < w) ? k : (w - 1);
            sum += (uint32_t)srow[cx];
        }
        int x = 0;
        for (; x < x_fast0; x++) {
            trow[x] = (uint8_t)(((sum + urad) * mul16) >> 16);
            int xl = (x - rad > 0) ? (x - rad) : 0;
            int xr = (x + rad + 1 < w) ? (x + rad + 1) : (w - 1);
            sum = sum + (uint32_t)srow[xr] - (uint32_t)srow[xl];
        }
        for (; x < x_fast1; x++) {
            trow[x] = (uint8_t)(((sum + urad) * mul16) >> 16);
            sum = sum + (uint32_t)srow[x + rad + 1] - (uint32_t)srow[x - rad];
        }
        for (; x < w; x++) {
            trow[x] = (uint8_t)(((sum + urad) * mul16) >> 16);
            int xl = (x - rad > 0) ? (x - rad) : 0;
            int xr = (x + rad + 1 < w) ? (x + rad + 1) : (w - 1);
            sum = sum + (uint32_t)srow[xr] - (uint32_t)srow[xl];
        }
    }
    /* Vertical pass with L1-resident uint16_t column sliding sum (auto-vectorizes to pmulhuw!) */
    for (int x = 0; x < w; x++) csum[x] = (uint16_t)((uint32_t)tmp[x] * (urad + 1u));
    for (int k = 1; k <= rad; k++) {
        int cy = (k < h) ? k : (h - 1);
        const uint8_t *tr = tmp + (size_t)cy * (size_t)w;
        for (int x = 0; x < w; x++) csum[x] = (uint16_t)(csum[x] + (uint16_t)tr[x]);
    }
    for (int y = 0; y < h; y++) {
        uint8_t *drow = dst + (size_t)y * (size_t)w;
        int yl = (y - rad > 0) ? (y - rad) : 0;
        int yr = (y + rad + 1 < h) ? (y + rad + 1) : (h - 1);
        const uint8_t *rl = tmp + (size_t)yl * (size_t)w;
        const uint8_t *rr = tmp + (size_t)yr * (size_t)w;
        for (int x = 0; x < w; x++) {
            uint32_t cv = (uint32_t)csum[x];
            drow[x] = (uint8_t)(((cv + urad) * mul16) >> 16);
            csum[x] = (uint16_t)(cv + (uint32_t)rr[x] - (uint32_t)rl[x]);
        }
    }
}

static void kp_box_mean_u8_pass(
    const uint8_t *src, uint8_t *dst, int w, int h, int rad,
    uint8_t *tmp_buf, uint16_t *csum_buf
) {
    if (w <= 0 || h <= 0) return;
    if (rad <= 0) {
        if (dst != src) memcpy(dst, src, (size_t)w * (size_t)h);
        return;
    }
    if (rad == 1) {
        kp_box_mean_u8_pass_mul16(src, dst, w, h, 1, 21846u, tmp_buf, csum_buf);
    } else if (rad == 2) {
        kp_box_mean_u8_pass_mul16(src, dst, w, h, 2, 13108u, tmp_buf, csum_buf);
    } else {
        /* Safe fallback clamp for rad >= 3 (never leave dst uninitialized) */
        kp_box_mean_u8_pass_mul16(src, dst, w, h, 3, 9363u, tmp_buf, csum_buf);
    }
}

/*
 * Banded O(1)-fast-path, 2D-lattice-verified (peak + half-lag trough),
 * 8-orientation stroke-guarded screentone pre-descreener.
 */
static int kp_descreen_prescan(const uint8_t *src, int w, int h) {
    int hits = 0;
    size_t sw = (size_t)w;
    int est_samples = ((h - 10 + 4) / 5) * ((w - 10 + 2) / 3);
    int min_hits = est_samples / 5000;
    if (min_hits < 12) min_hits = 12;
    if (min_hits > 64) min_hits = 64;
    int row_idx = 0;
    for (int y = 5; y < h - 5; y += 5 + (row_idx & 1), row_idx++) {
        const uint8_t *r0 = src + (size_t)y * sw;
        const uint8_t *rm1 = src + (size_t)(y - 1) * sw;
        const uint8_t *rp1 = src + (size_t)(y + 1) * sw;
        const uint8_t *rm2 = src + (size_t)(y - 2) * sw;
        const uint8_t *rp2 = src + (size_t)(y + 2) * sw;
        const uint8_t *rm3 = src + (size_t)(y - 3) * sw;
        const uint8_t *rp3 = src + (size_t)(y + 3) * sw;
        const uint8_t *rm4 = src + (size_t)(y - 4) * sw;
        const uint8_t *rp4 = src + (size_t)(y + 4) * sw;
        int x_start = 4 + (row_idx % 3);
        int x_half = (w - 1) / 2;
        for (int xl = x_start; xl <= x_half; xl += 3) {
            int xs[2] = { xl, w - 1 - xl };
            int nx = (xs[0] == xs[1]) ? 1 : 2;
            for (int xi = 0; xi < nx; xi++) {
                int x = xs[xi];
                if (x < 4 || x >= w - 4) continue;
                int v = (int)r0[x];
                int hx = ((v - (int)r0[x - 1]) * (v - (int)r0[x + 1]) > 1200) ||
                         ((v - (int)r0[x - 2]) * (v - (int)r0[x + 2]) > 1200) ||
                         ((v - (int)r0[x - 3]) * (v - (int)r0[x + 3]) > 1200) ||
                         ((v - (int)r0[x - 4]) * (v - (int)r0[x + 4]) > 1200);
                if (hx) {
                    int vy = ((v - (int)rm1[x]) * (v - (int)rp1[x]) > 1200) ||
                             ((v - (int)rm2[x]) * (v - (int)rp2[x]) > 1200) ||
                             ((v - (int)rm3[x]) * (v - (int)rp3[x]) > 1200) ||
                             ((v - (int)rm4[x]) * (v - (int)rp4[x]) > 1200);
                    if (vy) {
                        hits++;
                        if (hits >= min_hits) return 1;
                    }
                }
            }
        }
    }
    return 0;
}

static inline int kp_popcnt16(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(v & 0xFFFFu);
#else
    v &= 0xFFFFu;
    v = v - ((v >> 1) & 0x5555u);
    v = (v & 0x3333u) + ((v >> 2) & 0x3333u);
    return (int)((((v + (v >> 4)) & 0x0F0Fu) * 0x0101u) >> 8);
#endif
}

static int kp_sgn_corr_bits16(
    const uint16_t bits[16],
    int dx,
    int dy,
    int64_t *out_cov,
    int64_t *out_vab
) {
    int ys = (dy < 0) ? -dy : 0;
    int ye = (dy > 0) ? (16 - dy) : 16;
    if (ye <= ys) return 0;
    int adx = (dx < 0) ? -dx : dx;
    if (adx >= 16) return 0;
    int n = (ye - ys) * (16 - adx);
    if (n < 64) return 0;
    int a = 0, b = 0, ab = 0;
    if (dx >= 0) {
        uint32_t mask = (1u << (unsigned)(16 - dx)) - 1u;
        for (int y = ys; y < ye; y++) {
            uint32_t r1 = (uint32_t)bits[y] & mask;
            uint32_t r2 = ((uint32_t)bits[y + dy] >> (unsigned)dx) & mask;
            a += kp_popcnt16(r1);
            b += kp_popcnt16(r2);
            ab += kp_popcnt16(r1 & r2);
        }
    } else {
        uint32_t mask = (0xFFFFu << (unsigned)adx) & 0xFFFFu;
        for (int y = ys; y < ye; y++) {
            uint32_t r1 = (uint32_t)bits[y] & mask;
            uint32_t r2 = ((uint32_t)bits[y + dy] << (unsigned)adx) & mask;
            a += kp_popcnt16(r1);
            b += kp_popcnt16(r2);
            ab += kp_popcnt16(r1 & r2);
        }
    }
    int64_t va64 = (int64_t)a * (int64_t)(n - a);
    int64_t vb64 = (int64_t)b * (int64_t)(n - b);
    int64_t vab = va64 * vb64;
    if (vab <= 0) return 0;
    *out_cov = (int64_t)n * (int64_t)ab - (int64_t)a * (int64_t)b;
    *out_vab = vab;
    return 1;
}

static int kp_half_lag(int d) {
    if (d > 0) return (d + 1) / 2;
    if (d < 0) return -((-d + 1) / 2);
    return 0;
}

static inline int kp_ctz32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(v);
#else
    int c = 0;
    while ((v & 1u) == 0u) { v >>= 1; c++; }
    return c;
#endif
}

static inline int kp_clz32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_clz(v);
#else
    int c = 0;
    while ((v & 0x80000000u) == 0u) { v <<= 1; c++; }
    return c;
#endif
}

/* Rotation-invariant percolation filter via exact 16x16 bitboard flood-fill:
 * halftone dots (or white holes in dark tones) stay isolated inside a 16x16 tile,
 * whereas 1D/2D hatching & cross-hatching at ANY angle percolates (>=13px span). */
static int kp_tile_max_cc_span_bits16(const uint16_t bits[16], uint8_t target, int conn8) {
    uint16_t rem[16];
    if (target) {
        for (int y = 0; y < 16; y++) rem[y] = bits[y];
    } else {
        for (int y = 0; y < 16; y++) rem[y] = (uint16_t)(~bits[y]);
    }
    int best = 0;
    for (int y = 0; y < 16; y++) {
        while (rem[y] != 0u) {
            uint16_t seed = (uint16_t)(rem[y] & (uint16_t)(0u - (unsigned)rem[y]));
            uint16_t cc[16];
            memset(cc, 0, sizeof(cc));
            cc[y] = seed;
            rem[y] = (uint16_t)(rem[y] & (uint16_t)(~seed));
            int miny = y, maxy = y;
            int changed = 1;
            while (changed) {
                changed = 0;
                int r0 = (miny > 0) ? (miny - 1) : 0;
                int r1 = (maxy < 15) ? (maxy + 1) : 15;
                for (int r = r0; r <= r1; r++) {
                    uint32_t rm = (uint32_t)rem[r];
                    if (!rm) continue;
                    uint32_t cur = (uint32_t)cc[r];
                    uint32_t nb = ((cur << 1) | (cur >> 1)) & 0xFFFFu;
                    uint32_t vert = 0u;
                    if (r > 0) vert |= (uint32_t)cc[r - 1];
                    if (r < 15) vert |= (uint32_t)cc[r + 1];
                    nb |= vert;
                    if (conn8) nb |= ((vert << 1) | (vert >> 1)) & 0xFFFFu;
                    uint32_t grown = nb & rm;
                    if (grown) {
                        cc[r] = (uint16_t)(cur | grown);
                        rem[r] = (uint16_t)(rm & ~grown);
                        if (r < miny) miny = r;
                        if (r > maxy) maxy = r;
                        changed = 1;
                    }
                }
            }
            int sp_y = maxy - miny + 1;
            if (sp_y >= 13) return sp_y;
            uint32_t col_or = 0u;
            for (int r = miny; r <= maxy; r++) col_or |= (uint32_t)cc[r];
            int sp_x = (31 - kp_clz32(col_or)) - kp_ctz32(col_or) + 1;
            int sp = (sp_y > sp_x) ? sp_y : sp_x;
            if (sp > best) best = sp;
            if (best >= 13) return best;
        }
    }
    return best;
}

static int kp_tile_has_isolated_dots(const uint16_t bits[16], int sum1) {
    int dark_cnt = 256 - sum1;
    if (dark_cnt < 12 || dark_cnt > 244) return 0;
    if (kp_tile_max_cc_span_bits16(bits, 0u, 0) < 13) {
        if (dark_cnt > 104 || kp_tile_max_cc_span_bits16(bits, 0u, 1) < 13) {
            return 1;
        }
    }
    if (dark_cnt >= 132 && kp_tile_max_cc_span_bits16(bits, 1u, 0) < 13) {
        if (dark_cnt >= 154 || kp_tile_max_cc_span_bits16(bits, 1u, 1) < 13) {
            return 1;
        }
    }
    return 0;
}

static int kp_tile_has_2d_lattice(const uint8_t *sgn, int w, int bh, int cy, int cx) {
    int y0 = cy - 8;
    int x0 = cx - 8;
    if (y0 < 0) y0 = 0;
    if (x0 < 0) x0 = 0;
    if (y0 + 16 > bh) y0 = bh - 16;
    if (x0 + 16 > w) x0 = w - 16;
    if (y0 < 0 || x0 < 0) return 0;

    uint16_t bits[16];
    int sum1 = 0;
    for (int y = 0; y < 16; y++) {
        const uint8_t *row = sgn + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
        uint32_t m = 0u;
        for (int x = 0; x < 16; x++) m |= ((uint32_t)(row[x] & 1u) << (unsigned)x);
        bits[y] = (uint16_t)m;
        sum1 += kp_popcnt16(m);
    }
    if (sum1 < 12 || sum1 > 244) return 0;
    if (!kp_tile_has_isolated_dots(bits, sum1)) return 0;

    /* Reject 1D translationally-invariant stripes (including dashed 26.5-deg hatching like (x+2y)%7==0)
     * that repeat along a short direction s without matching orthogonal 2D symmetry at s_orth. */
    static const int8_t STRIPE_DIRS[8][2] = {
        {1, 0}, {0, 1}, {1, 1}, {-1, 1}, {2, 1}, {-2, 1}, {1, 2}, {-1, 2}
    };
    for (int si = 0; si < 8; si++) {
        int sx = (int)STRIPE_DIRS[si][0], sy = (int)STRIPE_DIRS[si][1];
        int64_t cs1 = 0, vs1 = 0, cs2 = 0, vs2 = 0;
        if (!kp_sgn_corr_bits16(bits, sx, sy, &cs1, &vs1)) continue;
        if (cs1 <= 0 || (cs1 * cs1) * 100 < 49 * vs1) continue;
        if (!kp_sgn_corr_bits16(bits, 2 * sx, 2 * sy, &cs2, &vs2)) continue;
        if (cs2 <= 0 || (cs2 * cs2) * 100 < 49 * vs2) continue;
        int64_t co = 0, vo = 0;
        if (!kp_sgn_corr_bits16(bits, -sy, sx, &co, &vo) || co <= 0 || (co * co) * 4 < vo) {
            return 0;
        }
    }

    /* Candidate 2D halftone lattice basis vectors v1=(dx,dy) (periods 2..8.5px, all angles 0..90deg) */
    static const int8_t LAGS[44][2] = {
        {2, 0}, {3, 0}, {4, 0}, {5, 0}, {6, 0}, {7, 0}, {8, 0},
        {2, 1}, {1, 2}, {2, 2}, {3, 1}, {3, 2}, {3, 3}, {4, 1}, {4, 2}, {4, 3}, {4, 4},
        {5, 1}, {5, 2}, {5, 3}, {5, 4}, {5, 5}, {6, 1}, {6, 2}, {6, 3}, {6, 4}, {6, 5}, {6, 6},
        {7, 1}, {7, 2}, {7, 3}, {7, 4},
        {1, 3}, {2, 3}, {1, 4}, {2, 4}, {3, 4}, {1, 5}, {2, 5}, {3, 5}, {4, 5}, {3, 6}, {4, 6}, {5, 6}
    };

    for (int li = 0; li < 44; li++) {
        int bdx = (int)LAGS[li][0];
        int bdy = (int)LAGS[li][1];
        int n_sign = (bdx > 0 && bdy > 0) ? 2 : 1;
        for (int sgn_x = 0; sgn_x < n_sign; sgn_x++) {
            int dx = (sgn_x == 0) ? bdx : -bdx;
            int dy = bdy;
            int64_t cov1 = 0, vab1 = 0;
            if (!kp_sgn_corr_bits16(bits, dx, dy, &cov1, &vab1)) continue;
            /* Peak at v1: r >= 0.30 (r^2 >= 9/100) */
            if (cov1 <= 0 || (cov1 * cov1) * 100 < 9 * vab1) continue;

            /* Half-lag trough along v1: r < 0.15 (r^2 < 9/400) */
            int64_t hc1 = 0, hv1 = 0;
            if (!kp_sgn_corr_bits16(bits, kp_half_lag(dx), kp_half_lag(dy), &hc1, &hv1)) continue;
            if (hc1 > 0 && (hc1 * hc1) * 400 >= 9 * hv1) continue;

            /* Orthogonal (90deg) OR hexagonal (+/-60deg, exact X-mirror symmetric!) second lattice vector */
            int odx = -dy, ody = dx;
            int64_t cov2 = 0, vab2 = 0;
            int ok2 = 0;
            if (kp_sgn_corr_bits16(bits, odx, ody, &cov2, &vab2)
                && cov2 > 0 && (cov2 * cov2) * 16 >= vab2) {
                int64_t hc2 = 0, hv2 = 0;
                if (kp_sgn_corr_bits16(bits, kp_half_lag(odx), kp_half_lag(ody), &hc2, &hv2)
                    && !(hc2 > 0 && (hc2 * hc2) * 400 >= 9 * hv2)) {
                    ok2 = 1;
                }
            }
            if (!ok2 && (dx * dx + dy * dy) >= 13) {
                for (int h_dir = -1; h_dir <= 1 && !ok2; h_dir += 2) {
                    double s60 = 0.8660254 * (double)h_dir;
                    int hdx = kp_round_half_even_d(0.5 * (double)dx - s60 * (double)dy);
                    int hdy = kp_round_half_even_d(s60 * (double)dx + 0.5 * (double)dy);
                    if ((hdx != 0 || hdy != 0) && !(hdx == dx && hdy == dy) && !(hdx == odx && hdy == ody)) {
                        int64_t ch2 = 0, vh2 = 0;
                        if (kp_sgn_corr_bits16(bits, hdx, hdy, &ch2, &vh2)
                            && ch2 > 0 && (ch2 * ch2) * 16 >= vh2) {
                            int64_t hh2 = 0, hhv2 = 0;
                            if (kp_sgn_corr_bits16(bits, kp_half_lag(hdx), kp_half_lag(hdy), &hh2, &hhv2)
                                && !(hh2 > 0 && (hh2 * hh2) * 400 >= 9 * hhv2)) {
                                ok2 = 1;
                            }
                        }
                    }
                }
            }
            if (ok2) return 1;
        }
    }
    return 0;
}

static void kp_mark_stroke_dir(
    const uint8_t *dark_m, const uint8_t *row_has, uint8_t *lmask,
    int w, int bh, int dxs, int dys, int min_run, int req_thin
) {
    size_t sw = (size_t)w;
    int adx = (dxs < 0) ? -dxs : dxs;
    int ady = (dys < 0) ? -dys : dys;
    int is_knight = (adx == 2 && ady == 1) || (adx == 1 && ady == 2);
    int is_diag45 = (adx == 1 && ady == 1);
    int is_card = (dxs == 0) || (dys == 0);
    int perp_x = (adx == 2) ? 0 : (ady == 2 ? 1 : -dys);
    int perp_y = (adx == 2) ? 1 : (ady == 2 ? 0 : dxs);
    int y_lim = (dys > 0) ? (bh - (min_run - 1) * dys) : bh;
    if (y_lim <= 0) return;
    int end_dx = (min_run - 1) * dxs;
    int end_dy = (min_run - 1) * dys;
    int mid_dx = (min_run >> 1) * dxs;
    int mid_dy = (min_run >> 1) * dys;
    int is_horiz = (dxs == 1 && dys == 0);
    for (int y = 0; y < y_lim; y++) {
        if (row_has && !row_has[y]) continue;
        const uint8_t *drow = dark_m + (size_t)y * sw;
        int x = 0;
        while (x < w) {
            if (x + 8 <= w) {
                uint64_t w8;
                memcpy(&w8, drow + x, 8u);
                if (w8 == 0u) { x += 8; continue; }
            }
            if (!drow[x]) { x++; continue; }
            int len = 0;
            if (is_horiz) {
                int xe = x + 1;
                while (xe < w && drow[xe]) xe++;
                len = xe - x;
                if (len < min_run) { x = xe; continue; }
            } else {
                /* Exact O(1) endpoint & midpoint rejection: eliminates 99%+ of 1-3px halftone dots
                 * in 1-2 probes BEFORE running per-pixel neighborhood/bridge/checkerboard checks! */
                int ex = x + end_dx;
                if (ex < 0 || ex >= w || !dark_m[(size_t)(y + end_dy) * sw + (size_t)ex]) {
                    x++;
                    continue;
                }
                int mx = x + mid_dx;
                if (!dark_m[(size_t)(y + mid_dy) * sw + (size_t)mx]) {
                    x++;
                    continue;
                }
                int px = x - dxs, py = y - dys;
                if (px >= 0 && px < w && py >= 0 && py < bh && dark_m[(size_t)py * sw + (size_t)px]) {
                    x++;
                    continue;
                }
                int cx0 = x, cy0 = y;
                while (cx0 >= 0 && cx0 < w && cy0 >= 0 && cy0 < bh && dark_m[(size_t)cy0 * sw + (size_t)cx0]) {
                    len++;
                    cx0 += dxs;
                    cy0 += dys;
                }
                if (len < min_run) { x++; continue; }
            }
            int cx = x, cy = y, chk_hits = 0, pinches = 0, blobs = 0, c_bd = 0, c_bw = 0, k_conn = 0;
            for (int step_i = 0; step_i < len; step_i++) {
                if (is_card || req_thin) {
                    int ax = cx + perp_x, ay = cy + perp_y;
                    int bx = cx - perp_x, by = cy - perp_y;
                    if (ax >= 0 && ax < w && ay >= 0 && ay < bh && bx >= 0 && bx < w && by >= 0 && by < bh) {
                        uint8_t da = dark_m[(size_t)ay * sw + (size_t)ax];
                        uint8_t db = dark_m[(size_t)by * sw + (size_t)bx];
                        if (da && db) c_bd++;
                        else if (!da && !db) c_bw++;
                    }
                }
                if (is_knight) {
                    int nx = cx + dxs, ny = cy + dys;
                    if (nx >= 0 && nx < w && ny >= 0 && ny < bh && dark_m[(size_t)ny * sw + (size_t)nx]) {
                        /* Verify 8-connected bridge pixel so isolated dots at (2,1) lag never trigger! */
                        int b1x = cx + (dxs / 2), b1y = cy + (dys / 2);
                        int b2x = cx + (dxs - dxs / 2), b2y = cy + (dys - dys / 2);
                        int m1 = (b1x >= 0 && b1x < w && b1y >= 0 && b1y < bh && dark_m[(size_t)b1y * sw + (size_t)b1x]);
                        int m2 = (b2x >= 0 && b2x < w && b2y >= 0 && b2y < bh && dark_m[(size_t)b2y * sw + (size_t)b2x]);
                        if (m1 || m2) k_conn++;
                    }
                } else if (is_diag45) {
                    if (cx + 2 * dxs >= 0 && cx + 2 * dxs < w && cy + 2 < bh &&
                        !dark_m[(size_t)cy * sw + (size_t)(cx + dxs)] &&
                        !dark_m[(size_t)(cy + 1) * sw + (size_t)cx] &&
                        dark_m[(size_t)cy * sw + (size_t)(cx + 2 * dxs)] &&
                        dark_m[(size_t)(cy + 2) * sw + (size_t)cx]) {
                        chk_hits++;
                    }
                    int n3 = 0;
                    for (int dy3 = -1; dy3 <= 1; dy3++) {
                        int yy = cy + dy3;
                        if (yy < 0 || yy >= bh) continue;
                        const uint8_t *rr = dark_m + (size_t)yy * sw;
                        for (int dx3 = -1; dx3 <= 1; dx3++) {
                            int xx = cx + dx3;
                            if (xx >= 0 && xx < w && rr[xx]) n3++;
                        }
                    }
                    if (n3 >= 5) blobs++;
                    int nx = cx + dxs, ny = cy + 1;
                    if (nx >= 0 && nx < w && ny < bh && dark_m[(size_t)ny * sw + (size_t)nx]) {
                        if (!dark_m[(size_t)cy * sw + (size_t)nx] && !dark_m[(size_t)ny * sw + (size_t)cx]) {
                            pinches++;
                        }
                    }
                }
                cx += dxs;
                cy += dys;
            }
            int x_next = is_horiz ? (x + len) : (x + 1);
            if (req_thin == 1 && c_bw * 100 < len * 50) { x = x_next; continue; }
            if (is_knight && k_conn < len - 1) { x = x_next; continue; }
            /* Reject fine inverted-dot halftone grids on cardinal runs (e.g. 0deg p=3.0) */
            if (is_card && req_thin != 1 && c_bd * 100 >= len * 25 && c_bw * 100 >= len * 35) { x = x_next; continue; }
            /* Reject checkerboards & touching-dot diagonal necklaces (e.g. 45deg p=2.8..4.45) */
            if (is_diag45 && req_thin != 1 && (chk_hits * 2 >= len || (pinches * 100 >= len * 15 && blobs * 100 >= len * 25))) { x = x_next; continue; }
            /* Parallel-Twin Rejection for white-highlight pass (req_thin == 2):
             * Any unbroken white channel inside a periodic 2D halftone lattice (0deg/45deg, p=3..8px)
             * has parallel periodic white channels on BOTH sides (+k and -k) at perpendicular lag k in 3..8.
             * An isolated white highlight/text stroke over screentone does NOT have unbroken parallel twins. */
            if (req_thin == 2) {
                int periodic_mesh = 0;
                for (int k = 3; k <= 8 && !periodic_mesh; k++) {
                    int px_o = k * perp_x, py_o = k * perp_y;
                    int hit_pos = 0, hit_neg = 0, chk_n = 0;
                    int tx = x, ty = y;
                    for (int s = 0; s < len; s++) {
                        int x1 = tx + px_o, y1 = ty + py_o;
                        int x2 = tx - px_o, y2 = ty - py_o;
                        if (x1 >= 0 && x1 < w && y1 >= 0 && y1 < bh &&
                            x2 >= 0 && x2 < w && y2 >= 0 && y2 < bh) {
                            chk_n++;
                            int p_ok = (int)dark_m[(size_t)y1 * sw + (size_t)x1];
                            int n_ok = (int)dark_m[(size_t)y2 * sw + (size_t)x2];
                            if (is_diag45) {
                                /* Allow +-1px perpendicular jitter for non-integer p/sqrt(2) diagonal periods */
                                int x1a = x1 - perp_x, y1a = y1;
                                int x1b = x1, y1b = y1 - perp_y;
                                if (!p_ok && x1a >= 0 && x1a < w) p_ok = (int)dark_m[(size_t)y1a * sw + (size_t)x1a];
                                if (!p_ok && y1b >= 0 && y1b < bh) p_ok = (int)dark_m[(size_t)y1b * sw + (size_t)x1b];
                                int x2a = x2 + perp_x, y2a = y2;
                                int x2b = x2, y2b = y2 + perp_y;
                                if (!n_ok && x2a >= 0 && x2a < w) n_ok = (int)dark_m[(size_t)y2a * sw + (size_t)x2a];
                                if (!n_ok && y2b >= 0 && y2b < bh) n_ok = (int)dark_m[(size_t)y2b * sw + (size_t)x2b];
                            }
                            if (p_ok) hit_pos++;
                            if (n_ok) hit_neg++;
                        }
                        tx += dxs;
                        ty += dys;
                    }
                    if (chk_n >= 8 && hit_pos * 100 >= chk_n * 75 && hit_neg * 100 >= chk_n * 75) {
                        periodic_mesh = 1;
                    }
                }
                if (periodic_mesh) { x = x_next; continue; }
            }
            cx = x; cy = y;
            for (int k = 0; k < len; k++) {
                lmask[(size_t)cy * sw + (size_t)cx] = 1u;
                cx += dxs;
                cy += dys;
            }
            x = x_next;
        }
    }
}

KP_API int descreen_halftone_u8(
    const uint8_t *src,
    uint8_t *dst,
    int w,
    int h,
    int strength_q8
) {
    if (!src || !dst || !valid_dims(w, h)) return -1;
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t n = sw * sh;
    if (strength_q8 <= 0 || w < 32 || h < 32) {
        if (dst != src) memcpy(dst, src, n);
        return 0;
    }
    if (strength_q8 > 256) strength_q8 = 256;

    if (!kp_descreen_prescan(src, w, h)) {
        if (dst != src) memcpy(dst, src, n);
        return 0;
    }

    const int BAND_H = 256;
    /* HALO=32 is an exact multiple of 16 (tile size) and > filter radius (16), guaranteeing exact y=256 translation invariance. */
    const int HALO = 32;
    int max_bh = (h < BAND_H + 2 * HALO) ? h : (BAND_H + 2 * HALO);
    size_t si = sw + 1u;
    size_t b_px = sw * (size_t)max_bh;
    size_t b_ii = ((size_t)max_bh + 1u) * si;
    if ((size_t)max_bh + 1u > SIZE_MAX / si / sizeof(int64_t)) return -1;

    int64_t *ii_sum = (int64_t *)malloc(b_ii * sizeof(int64_t));
    int64_t *ii_sq  = (int64_t *)malloc(b_ii * sizeof(int64_t));
    int32_t *ii_a   = (int32_t *)malloc(b_ii * sizeof(int32_t));
    int32_t *ii_b   = (int32_t *)malloc(b_ii * sizeof(int32_t));
    int32_t *ii_c   = (int32_t *)malloc(b_ii * sizeof(int32_t));
    uint8_t *sgn    = (uint8_t *)malloc(b_px);
    uint8_t *dark_m = (uint8_t *)malloc(b_px);
    uint8_t *lmask  = (uint8_t *)malloc(b_px);
    uint8_t *pmask  = (uint8_t *)malloc(b_px);
    uint8_t *sm1    = (uint8_t *)malloc(b_px);
    uint8_t *sm2    = (uint8_t *)malloc(b_px);
    int tx_n = kp_sym_bins_for_step_inline(w, 16);
    int ty_n = (max_bh + 15) >> 4;
    if (tx_n <= 0 || ty_n <= 0) {
        free(ii_sum); free(ii_sq); free(ii_a); free(ii_b); free(ii_c);
        free(sgn); free(dark_m); free(lmask); free(pmask); free(sm1); free(sm2);
        return -1;
    }
    uint8_t *tile_ok = (uint8_t *)malloc((size_t)tx_n * (size_t)ty_n);
    int *tile_x0 = (int *)malloc((size_t)tx_n * sizeof(int));
    int *bin_x0 = (int *)malloc((size_t)tx_n * sizeof(int));
    int *bin_x1 = (int *)malloc((size_t)tx_n * sizeof(int));
    int *col_tx = (int *)malloc((size_t)w * sizeof(int));
    uint16_t *box_csum = (uint16_t *)malloc((size_t)w * sizeof(uint16_t));
    uint8_t *row_has_d = (uint8_t *)malloc((size_t)max_bh);
    uint8_t *row_has_w = (uint8_t *)malloc((size_t)max_bh);
    if (!ii_sum || !ii_sq || !ii_a || !ii_b || !ii_c ||
        !sgn || !dark_m || !lmask || !pmask || !sm1 || !sm2 ||
        !tile_ok || !tile_x0 || !bin_x0 || !bin_x1 || !col_tx ||
        !box_csum || !row_has_d || !row_has_w) {
        free(ii_sum); free(ii_sq); free(ii_a); free(ii_b); free(ii_c);
        free(sgn); free(dark_m); free(lmask); free(pmask); free(sm1); free(sm2);
        free(tile_ok); free(tile_x0); free(bin_x0); free(bin_x1); free(col_tx);
        free(box_csum); free(row_has_d); free(row_has_w);
        return -1;
    }
    for (int t = 0; t < tx_n; t++) { bin_x0[t] = w; bin_x1[t] = 0; }
    for (int x = 0; x < w; x++) {
        int tx = kp_sym_bin_inline(x, w, tx_n);
        col_tx[x] = tx;
        if (x < bin_x0[tx]) bin_x0[tx] = x;
        if (x + 1 > bin_x1[tx]) bin_x1[tx] = x + 1;
    }
    for (int t = 0; t < tx_n; t++) {
        if (2 * t + 1 <= tx_n) {
            int x0_t = (bin_x0[t] < bin_x1[t]) ? ((bin_x0[t] + bin_x1[t] - 16) / 2) : 0;
            tile_x0[t] = kp_clamp_i(x0_t, 0, kp_max_i(0, w - 16));
        } else {
            tile_x0[t] = kp_max_i(0, w - 16) - tile_x0[tx_n - 1 - t];
        }
    }
    free(bin_x0);
    free(bin_x1);

    int any_global = 0;
    const int rm = 6;

    for (int yo = 0; yo < h; yo += BAND_H) {
        int yo1 = (yo + BAND_H < h) ? (yo + BAND_H) : h;
        int yi0 = (yo - HALO > 0) ? (yo - HALO) : 0;
        int yi1 = (yo1 + HALO < h) ? (yo1 + HALO) : h;
        int bh = yi1 - yi0;
        size_t cur_px = sw * (size_t)bh;
        const uint8_t *bsrc = src + (size_t)yi0 * sw;

        memset(ii_sum, 0, si * sizeof(int64_t));
        memset(ii_sq,  0, si * sizeof(int64_t));

        for (int y = 0; y < bh; y++) {
            const uint8_t *row = bsrc + (size_t)y * sw;
            size_t cr = (size_t)(y + 1) * si;
            size_t pr = (size_t)y * si;
            int64_t sa = 0, qa = 0;
            ii_sum[cr] = 0; ii_sq[cr] = 0;
            for (int x = 0; x < w; x++) {
                int64_t v = (int64_t)row[x];
                sa += v;
                qa += v * v;
                ii_sum[cr + (size_t)(x + 1)] = ii_sum[pr + (size_t)(x + 1)] + sa;
                ii_sq[cr + (size_t)(x + 1)]  = ii_sq[pr + (size_t)(x + 1)] + qa;
            }
        }

        /* Fused division-free sign + dark-stroke + white-highlight classification
         * (stores white-highlight mask in unused `pmask`, avoiding a second ii_sum pass). */
        int dark_cnt = 0, white_cnt = 0;
        for (int y = 0; y < bh; y++) {
            int y0 = (y - rm > 0) ? (y - rm) : 0;
            int y1 = (y + rm + 1 < bh) ? (y + rm + 1) : bh;
            int dy_win = y1 - y0;
            size_t r0 = (size_t)y0 * si, r1 = (size_t)y1 * si;
            const int64_t *s_r0 = ii_sum + r0;
            const int64_t *s_r1 = ii_sum + r1;
            const uint8_t *row = bsrc + (size_t)y * sw;
            uint8_t *srow = sgn + (size_t)y * sw;
            uint8_t *drow = dark_m + (size_t)y * sw;
            uint8_t *wrow = pmask + (size_t)y * sw;
            int rd = 0, rw_h = 0;
            if (dy_win == 13 && w >= 13) {
                for (int x = 0; x < rm; x++) {
                    int x1 = x + rm + 1;
                    int32_t area = 13 * x1;
                    int32_t s = (int32_t)(s_r1[x1] - s_r0[x1]);
                    int32_t v = (int32_t)row[x];
                    srow[x] = (v * area > s) ? 1u : 0u;
                    uint8_t dm = (v <= 115 && s >= 100 * area && (v + 31) * area <= s) ? 1u : 0u;
                    uint8_t wm = (v >= 250 && s < 156 * area) ? 1u : 0u;
                    drow[x] = dm; wrow[x] = wm;
                    rd += (int)dm; rw_h += (int)wm;
                }
                int x_end = w - rm;
                for (int x = rm; x < x_end; x++) {
                    int x0 = x - rm, x1 = x + rm + 1;
                    int32_t s = (int32_t)(s_r1[x1] - s_r0[x1] - s_r1[x0] + s_r0[x0]);
                    int32_t v = (int32_t)row[x];
                    srow[x] = (v * 169 > s) ? 1u : 0u;
                    uint8_t dm = (v <= 115 && s >= 100 * 169 && (v + 31) * 169 <= s) ? 1u : 0u;
                    uint8_t wm = (v >= 250 && s < 156 * 169) ? 1u : 0u;
                    drow[x] = dm; wrow[x] = wm;
                    rd += (int)dm; rw_h += (int)wm;
                }
                for (int x = x_end; x < w; x++) {
                    int x0 = x - rm;
                    int32_t area = 13 * (w - x0);
                    int32_t s = (int32_t)(s_r1[w] - s_r0[w] - s_r1[x0] + s_r0[x0]);
                    int32_t v = (int32_t)row[x];
                    srow[x] = (v * area > s) ? 1u : 0u;
                    uint8_t dm = (v <= 115 && s >= 100 * area && (v + 31) * area <= s) ? 1u : 0u;
                    uint8_t wm = (v >= 250 && s < 156 * area) ? 1u : 0u;
                    drow[x] = dm; wrow[x] = wm;
                    rd += (int)dm; rw_h += (int)wm;
                }
            } else {
                for (int x = 0; x < w; x++) {
                    int x0 = (x - rm > 0) ? (x - rm) : 0;
                    int x1 = (x + rm + 1 < w) ? (x + rm + 1) : w;
                    int32_t area = dy_win * (x1 - x0);
                    int32_t s = (int32_t)(s_r1[x1] - s_r0[x1] - s_r1[x0] + s_r0[x0]);
                    int32_t v = (int32_t)row[x];
                    srow[x] = (v * area > s) ? 1u : 0u;
                    uint8_t dm = (v <= 115 && s >= 100 * area && (v + 31) * area <= s) ? 1u : 0u;
                    uint8_t wm = (v >= 250 && s < 156 * area) ? 1u : 0u;
                    drow[x] = dm; wrow[x] = wm;
                    rd += (int)dm; rw_h += (int)wm;
                }
            }
            row_has_d[y] = (rd > 0) ? 1u : 0u;
            row_has_w[y] = (rw_h > 0) ? 1u : 0u;
            dark_cnt += rd;
            white_cnt += rw_h;
        }

        memset(lmask, 0, cur_px);
        if (dark_cnt >= 8) {
            kp_mark_stroke_dir(dark_m, row_has_d, lmask, w, bh, 1, 0, 9, 0);
            kp_mark_stroke_dir(dark_m, row_has_d, lmask, w, bh, 0, 1, 9, 0);
            kp_mark_stroke_dir(dark_m, row_has_d, lmask, w, bh, 1, 1, 9, 0);
            kp_mark_stroke_dir(dark_m, row_has_d, lmask, w, bh, -1, 1, 9, 0);
            /* Knights-move (~26.5deg / ~63.4deg) 100%-connected thin strokes protect 26.5deg 2D cross-hatching
             * without matching 30deg fine dot halftones (p=2.9) which have white gaps between dots */
            kp_mark_stroke_dir(dark_m, row_has_d, lmask, w, bh, 2, 1, 8, 1);
            kp_mark_stroke_dir(dark_m, row_has_d, lmask, w, bh, -2, 1, 8, 1);
            kp_mark_stroke_dir(dark_m, row_has_d, lmask, w, bh, 1, 2, 8, 1);
            kp_mark_stroke_dir(dark_m, row_has_d, lmask, w, bh, -1, 2, 8, 1);
        }
        /* Protect thin crisp bright white highlight strokes (>=250) overlaid on darker midtone screentones */
        if (white_cnt >= 14) {
            kp_mark_stroke_dir(pmask, row_has_w, lmask, w, bh, 1, 0, 14, 2);
            kp_mark_stroke_dir(pmask, row_has_w, lmask, w, bh, 0, 1, 14, 2);
            kp_mark_stroke_dir(pmask, row_has_w, lmask, w, bh, 1, 1, 14, 2);
            kp_mark_stroke_dir(pmask, row_has_w, lmask, w, bh, -1, 1, 14, 2);
        }

        memset(ii_a, 0, si * sizeof(int32_t));
        memset(ii_b, 0, si * sizeof(int32_t));
        memset(ii_c, 0, si * sizeof(int32_t));
        for (int y = 0; y < bh; y++) {
            const uint8_t *srow = sgn + (size_t)y * sw;
            const uint8_t *snext = (y + 1 < bh) ? (sgn + (size_t)(y + 1) * sw) : srow;
            const uint8_t *lrow = lmask + (size_t)y * sw;
            size_t cr = (size_t)(y + 1) * si;
            size_t pr = (size_t)y * si;
            int32_t xa = 0, ya = 0, la = 0;
            ii_a[cr] = 0; ii_b[cr] = 0; ii_c[cr] = 0;
            for (int x = 0; x < w; x++) {
                int zxv = (x + 1 < w) ? (int)(srow[x] ^ srow[x + 1]) : 0;
                int zyv = (y + 1 < bh) ? (int)(srow[x] ^ snext[x]) : 0;
                xa += zxv;
                ya += zyv;
                la += (lrow[x] & 1u) ? 1 : 0;
                ii_a[cr + (size_t)(x + 1)] = ii_a[pr + (size_t)(x + 1)] + xa;
                ii_b[cr + (size_t)(x + 1)] = ii_b[pr + (size_t)(x + 1)] + ya;
                ii_c[cr + (size_t)(x + 1)] = ii_c[pr + (size_t)(x + 1)] + la;
            }
        }

        memset(pmask, 0, cur_px);
        int cur_ty = (bh + 15) >> 4;
        memset(tile_ok, 0xFF, (size_t)tx_n * (size_t)cur_ty);
        int band_cand = 0;
        for (int y = 0; y < bh; y++) {
            int y0 = (y - rm > 0) ? (y - rm) : 0;
            int y1 = (y + rm + 1 < bh) ? (y + rm + 1) : bh;
            int dy_win = y1 - y0;
            size_t r0 = (size_t)y0 * si, r1 = (size_t)y1 * si;
            const int32_t *a_r0 = ii_a + r0, *a_r1 = ii_a + r1;
            const int32_t *b_r0 = ii_b + r0, *b_r1 = ii_b + r1;
            const int32_t *c_r0 = ii_c + r0, *c_r1 = ii_c + r1;
            const int64_t *s_r0 = ii_sum + r0, *s_r1 = ii_sum + r1;
            const int64_t *q_r0 = ii_sq + r0, *q_r1 = ii_sq + r1;
            uint8_t *prow = pmask + (size_t)y * sw;
            int ty = y >> 4;
            int x_int0 = (dy_win == 13 && w >= 13) ? rm : w;
            int x_int1 = (dy_win == 13 && w >= 13) ? (w - rm) : w;
            for (int x = 0; x < w; x++) {
                if (x == x_int0) {
                    for (; x < x_int1; x++) {
                        int x0 = x - rm, x1 = x + rm + 1;
                        int32_t lc = c_r1[x1] - c_r0[x1] - c_r1[x0] + c_r0[x0];
                        if (lc >= 7) continue;

                        int x1_e = x1 - 1;
                        int32_t zx = a_r1[x1_e] - a_r0[x1_e] - a_r1[x0] + a_r0[x0];
                        if (zx < 17) continue;
                        int32_t zy = b_r1[x1] - b_r0[x1] - b_r1[x0] + b_r0[x0];
                        if (zy < 17) continue;
                        int32_t min_z = (zx < zy) ? zx : zy;

                        uint32_t s = (uint32_t)(s_r1[x1] - s_r0[x1] - s_r1[x0] + s_r0[x0]);
                        if (s < 25u * 169u || s >= 241u * 169u) continue;
                        uint32_t mean = s / 169u;

                        uint32_t sq = (uint32_t)(q_r1[x1] - q_r0[x1] - q_r1[x0] + q_r0[x0]);
                        int32_t var = (int32_t)(sq / 169u) - (int32_t)(mean * mean);
                        if (var < 950) continue;

                        int tx = col_tx[x];
                        size_t tidx = (size_t)ty * (size_t)tx_n + (size_t)tx;
                        if (tile_ok[tidx] == 0xFFu) {
                            int x0_t = tile_x0[tx];
                            int x0_m = kp_max_i(0, w - 16) - tile_x0[tx_n - 1 - tx];
                            int ok_lat = kp_tile_has_2d_lattice(sgn, w, bh, (ty << 4) + 8, x0_t + 8);
                            if (!ok_lat && x0_m != x0_t) {
                                ok_lat = kp_tile_has_2d_lattice(sgn, w, bh, (ty << 4) + 8, x0_m + 8);
                            }
                            tile_ok[tidx] = (uint8_t)ok_lat;
                        }
                        if (!tile_ok[tidx]) continue;

                        int z_pct = (int)(((uint32_t)min_z * 100u) / 169u);
                        int ramp = (z_pct >= 19) ? 255 : (((z_pct - 10) * 255) / 9);
                        if (ramp <= 0) ramp = 32;
                        prow[x] = (uint8_t)ramp;
                        band_cand = 1;
                    }
                    if (x >= w) break;
                }
                int x0 = (x - rm > 0) ? (x - rm) : 0;
                int x1 = (x + rm + 1 < w) ? (x + rm + 1) : w;
                int area = dy_win * (x1 - x0);

                int32_t lc = c_r1[x1] - c_r0[x1] - c_r1[x0] + c_r0[x0];
                if (lc * 100 >= area * 4) continue;

                /* Sum horizontal transitions strictly over interior edges [x0, x1 - 1) for exact D1 X-mirror symmetry */
                int x1_e = (x1 > x0) ? (x1 - 1) : x0;
                int32_t zx = a_r1[x1_e] - a_r0[x1_e] - a_r1[x0] + a_r0[x0];
                int32_t zy = b_r1[x1] - b_r0[x1] - b_r1[x0] + b_r0[x0];
                int32_t min_z = (zx < zy) ? zx : zy;
                if (min_z * 100 < area * 10) continue;

                int64_t s = s_r1[x1] - s_r0[x1] - s_r1[x0] + s_r0[x0];
                int64_t mean = s / (int64_t)area;
                if (mean < 25 || mean > 240) continue;

                int64_t sq = q_r1[x1] - q_r0[x1] - q_r1[x0] + q_r0[x0];
                int64_t var = (sq / (int64_t)area) - mean * mean;
                if (var < 950) continue;

                int tx = col_tx[x];
                size_t tidx = (size_t)ty * (size_t)tx_n + (size_t)tx;
                if (tile_ok[tidx] == 0xFFu) {
                    int x0_t = tile_x0[tx];
                    int x0_m = kp_max_i(0, w - 16) - tile_x0[tx_n - 1 - tx];
                    int ok_lat = kp_tile_has_2d_lattice(sgn, w, bh, (ty << 4) + 8, x0_t + 8);
                    if (!ok_lat && x0_m != x0_t) {
                        ok_lat = kp_tile_has_2d_lattice(sgn, w, bh, (ty << 4) + 8, x0_m + 8);
                    }
                    tile_ok[tidx] = (uint8_t)ok_lat;
                }
                if (!tile_ok[tidx]) continue;

                int z_pct = (int)((min_z * 100) / area);
                int ramp = (z_pct >= 19) ? 255 : (((z_pct - 10) * 255) / 9);
                if (ramp <= 0) ramp = 32;
                prow[x] = (uint8_t)ramp;
                band_cand = 1;
            }
        }

        if (!band_cand) {
            if (dst != src) {
                memcpy(dst + (size_t)yo * sw, src + (size_t)yo * sw, (size_t)(yo1 - yo) * sw);
            }
            continue;
        }

        memset(ii_a, 0, si * sizeof(int32_t));
        for (int y = 0; y < bh; y++) {
            const uint8_t *prow = pmask + (size_t)y * sw;
            size_t cr = (size_t)(y + 1) * si;
            size_t pr = (size_t)y * si;
            int32_t pa = 0;
            ii_a[cr] = 0;
            for (int x = 0; x < w; x++) {
                pa += (prow[x] > 0u) ? 1 : 0;
                ii_a[cr + (size_t)(x + 1)] = ii_a[pr + (size_t)(x + 1)] + pa;
            }
        }
        const int re = 3;
        int band_active = 0;
        for (int y = 0; y < bh; y++) {
            int y0 = (y - re > 0) ? (y - re) : 0;
            int y1 = (y + re + 1 < bh) ? (y + re + 1) : bh;
            int dy_e = y1 - y0;
            size_t r0 = (size_t)y0 * si, r1 = (size_t)y1 * si;
            const int32_t *a_r0 = ii_a + r0, *a_r1 = ii_a + r1;
            const uint8_t *prow = pmask + (size_t)y * sw;
            uint8_t *arow = sgn + (size_t)y * sw;
            int x_e0 = (dy_e == 7 && w >= 7) ? re : w;
            int x_e1 = (dy_e == 7 && w >= 7) ? (w - re) : w;
            int x = 0;
            while (x < w) {
                if (x + 8 <= w) {
                    uint64_t p8;
                    memcpy(&p8, prow + x, 8u);
                    if (p8 == 0u) {
                        memset(arow + x, 0, 8u);
                        x += 8;
                        continue;
                    }
                }
                uint8_t pv = prow[x];
                if (pv == 0u) {
                    arow[x] = 0u;
                    x++;
                    continue;
                }
                if (x >= x_e0 && x < x_e1) {
                    int x0 = x - re, x1 = x + re + 1;
                    int32_t c = a_r1[x1] - a_r0[x1] - a_r1[x0] + a_r0[x0];
                    if (c >= 44) {
                        arow[x] = pv;
                        band_active = 1;
                    } else {
                        arow[x] = 0u;
                    }
                } else {
                    int x0 = (x - re > 0) ? (x - re) : 0;
                    int x1 = (x + re + 1 < w) ? (x + re + 1) : w;
                    int area = dy_e * (x1 - x0);
                    int32_t c = a_r1[x1] - a_r0[x1] - a_r1[x0] + a_r0[x0];
                    if (c * 100 >= area * 88) {
                        arow[x] = pv;
                        band_active = 1;
                    } else {
                        arow[x] = 0u;
                    }
                }
                x++;
            }
        }

        if (!band_active) {
            if (dst != src) {
                memcpy(dst + (size_t)yo * sw, src + (size_t)yo * sw, (size_t)(yo1 - yo) * sw);
            }
            continue;
        }

        any_global = 1;
        kp_box_mean_u8_pass(sgn, pmask, w, bh, 2, dark_m, box_csum);
        kp_box_mean_u8_pass(bsrc, sm1, w, bh, 3, dark_m, box_csum);
        kp_box_mean_u8_pass(sm1, sm2, w, bh, 3, dark_m, box_csum);
        kp_box_mean_u8_pass(sm2, sm1, w, bh, 1, dark_m, box_csum);

        for (int y = yo; y < yo1; y++) {
            int by = y - yi0;
            const uint8_t *srow = bsrc + (size_t)by * sw;
            const uint8_t *arow = pmask + (size_t)by * sw;
            const uint8_t *mrow = sm1 + (size_t)by * sw;
            uint8_t *drow = dst + (size_t)y * sw;
            for (int x = 0; x < w; x++) {
                int a = ((int)arow[x] * strength_q8) >> 8;
                if (a <= 0) {
                    drow[x] = srow[x];
                } else {
                    int sv = (int)mrow[x];
                    int lift = (sv * (255 - sv) * 26 + 32768) >> 16;
                    int sv_comp = sv + lift;
                    if (sv_comp > 255) sv_comp = 255;
                    if (a >= 255) {
                        drow[x] = (uint8_t)sv_comp;
                    } else {
                        drow[x] = (uint8_t)(((int)srow[x] * (255 - a) + sv_comp * a + 127) / 255);
                    }
                }
            }
        }
    }

    free(ii_sum); free(ii_sq); free(ii_a); free(ii_b); free(ii_c);
    free(sgn); free(dark_m); free(lmask); free(pmask); free(sm1); free(sm2);
    free(tile_ok); free(tile_x0); free(col_tx);
    free(box_csum); free(row_has_d); free(row_has_w);
    return any_global;
}

/*
 * Margin-gated 1D paper-white illumination flattener for book-spine shadow scans.
 * Anti-Goodhart safeguards:
 *  - Activates ONLY on gradual margin illumination falloff (rejects sharp digital mid-gray bleed panels!).
 *  - Applies gain strictly within the shadowed margin span(s) (never washes out interior gray panels!).
 *  - Smoothly feathers gain to 1.0 across pv in [55..85] (zero vertical cliff on dark bleeds!).
 */
static int kp_strip_vertically_uniform(
    const uint8_t *src, int w, int h, int sx0, int sx1, float page_hi
) {
    if (sx1 <= sx0 || h < 32) return 1;
    int half = h / 2;
    int hist_top[64] = {0}, hist_bot[64] = {0};
    int64_t n_top = 0, n_bot = 0;
    for (int y = 0; y < half; y += 2) {
        const uint8_t *row = src + (size_t)y * (size_t)w;
        for (int x = sx0; x < sx1; x++) {
            hist_top[row[x] >> 2]++;
            n_top++;
        }
    }
    for (int y = half; y < h; y += 2) {
        const uint8_t *row = src + (size_t)y * (size_t)w;
        for (int x = sx0; x < sx1; x++) {
            hist_bot[row[x] >> 2]++;
            n_bot++;
        }
    }
    if (n_top <= 0 || n_bot <= 0) return 1;
    int64_t t_top = (n_top * 95) / 100, t_bot = (n_bot * 95) / 100;
    int64_t a_top = 0, a_bot = 0;
    int b_top = 63, b_bot = 63;
    for (int b = 0; b < 64; b++) {
        a_top += hist_top[b];
        if (a_top > t_top) { b_top = b; break; }
    }
    for (int b = 0; b < 64; b++) {
        a_bot += hist_bot[b];
        if (a_bot > t_bot) { b_bot = b; break; }
    }
    float p_top = (float)(b_top * 4 + 2);
    float p_bot = (float)(b_bot * 4 + 2);
    float diff = p_top - p_bot;
    if (diff < 0.0f) diff = -diff;
    float p_max = (p_top > p_bot) ? p_top : p_bot;
    return (diff <= 45.0f && p_max < page_hi - 8.0f) ? 1 : 0;
}

static int kp_strip_has_dark_edge_border(const uint8_t *src, int w, int h, int col) {
    /* Reject crisp artwork frames right at x=0 or x=w-1 that are NOT smooth paper-spine shadows */
    int dark_cnt = 0, n_samp = 0;
    int step = (h >= 256) ? 2 : 1;
    for (int y = 0; y < h; y += step) {
        if (src[(size_t)y * (size_t)w + (size_t)col] <= 48u) dark_cnt++;
        n_samp++;
    }
    return (n_samp > 0 && dark_cnt * 100 >= n_samp * 55) ? 1 : 0;
}

KP_API int flat_field_spine_u8(
    const uint8_t *src,
    uint8_t *dst,
    int w,
    int h
) {
    if (!src || !dst || !valid_dims(w, h)) return -1;
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t n = sw * sh;
    if (w < 64 || h < 64) {
        if (dst != src) memcpy(dst, src, n);
        return 0;
    }

    /* Global D1-symmetric Lambertian illumination plane flattening (when uneven camera/window
     * lighting spans the full page interior, not just 35% spine strips!). Zero-cost on clean digital scans.
     * Never apply white-paper spine flat-fielding to dark-background pages! */
    int plane_applied = 0;
    uint8_t *plane_buf = NULL;
    const uint8_t *work_src = src;
    if (w >= 64 && h >= 64) {
        kp_photometry_t ph;
        if (kp_analyze_photometry_u8(src, w, h, &ph) == 0) {
            if (ph.substrate_kind == KP_SUBSTRATE_DARK) {
                if (dst != src) memcpy(dst, src, n);
                return 0;
            }
            if (w >= 128 && h >= 128 && ph.plane_valid) {
                plane_buf = (uint8_t *)malloc(n);
                if (!plane_buf) return -1;
                double c0 = ph.plane_c0, cx = ph.plane_cx, cy = ph.plane_cy;
                double max_p = c0 + kp_abs_d(cx) + kp_abs_d(cy);
                double target_p = kp_min_d(255.0, kp_max_d(252.0, max_p));
                double ped = (double)kp_clamp_i(ph.l_ink, 0, 32);
                double inv_w = (w > 1) ? (1.0 / (double)(w - 1)) : 0.0;
                double inv_h = (h > 1) ? (1.0 / (double)(h - 1)) : 0.0;
                for (int y = 0; y < h; y++) {
                    double ny = ((double)(2 * y - (h - 1))) * inv_h;
                    double row_b = c0 + cy * ny;
                    const uint8_t *sr = src + (size_t)y * sw;
                    uint8_t *dr = plane_buf + (size_t)y * sw;
                    for (int x = 0; x < w; x++) {
                        double nx = ((double)(2 * x - (w - 1))) * inv_w;
                        double b = row_b + cx * nx;
                        if (b < ped + 40.0) b = ped + 40.0;
                        double sv = (double)sr[x] - ped;
                        if (sv < 0.0) sv = 0.0;
                        double out_v = ped + sv * ((target_p - ped) / (b - ped));
                        int iv = kp_round_half_even_d(out_v);
                        dr[x] = (uint8_t)kp_clamp_i(iv, 0, 255);
                    }
                }
                work_src = plane_buf;
                plane_applied = 1;
            }
        }
    }

    int row_step = (h >= 256) ? 4 : 1;
    int n_samp = (h + row_step - 1) / row_step;
    int p95_target = (n_samp * 95) / 100;
    if (p95_target >= n_samp) p95_target = n_samp - 1;

    float *col_p95 = (float *)malloc(sw * sizeof(float));
    float *prof = (float *)malloc(sw * sizeof(float));
    if (!col_p95 || !prof) {
        free(col_p95); free(prof); free(plane_buf);
        return -1;
    }

    int hist[64];
    int bright_cols = 0;
    for (int x = 0; x < w; x++) {
        memset(hist, 0, sizeof(hist));
        for (int y = 0; y < h; y += row_step) {
            hist[work_src[(size_t)y * sw + (size_t)x] >> 2]++;
        }
        int acc = 0, bin = 63;
        for (int b = 0; b < 64; b++) {
            acc += hist[b];
            if (acc > p95_target) { bin = b; break; }
        }
        float v = (float)(bin * 4 + 2);
        if (v > 255.0f) v = 255.0f;
        col_p95[x] = v;
        if (v >= 205.0f) bright_cols++;
    }

    if (bright_cols * 100 < w * 55) {
        free(col_p95); free(prof);
        if (plane_applied) {
            memcpy(dst, plane_buf, n);
            free(plane_buf);
            return 1;
        }
        if (dst != src) memcpy(dst, src, n);
        return 0;
    }

    const int rad = 15;
    const int win = 2 * rad + 1;
    float sum = col_p95[0] * (float)(rad + 1);
    for (int k = 1; k <= rad; k++) sum += col_p95[(k < w) ? k : (w - 1)];
    for (int x = 0; x < w; x++) {
        prof[x] = sum / (float)win;
        int xl = (x - rad > 0) ? (x - rad) : 0;
        int xr = (x + rad + 1 < w) ? (x + rad + 1) : (w - 1);
        sum += col_p95[xr] - col_p95[xl];
    }

    memset(hist, 0, sizeof(hist));
    for (int x = 0; x < w; x++) {
        int b = (int)prof[x] >> 2;
        if (b < 0) b = 0;
        if (b > 63) b = 63;
        hist[b]++;
    }
    int p80_t = (w * 80) / 100;
    int acc = 0, p80_b = 63;
    for (int b = 0; b < 64; b++) {
        acc += hist[b];
        if (acc > p80_t) { p80_b = b; break; }
    }
    float page_hi = (float)(p80_b * 4 + 3);
    if (page_hi > 255.0f) page_hi = 255.0f;
    if (page_hi < 210.0f) {
        free(col_p95); free(prof);
        if (plane_applied) {
            memcpy(dst, plane_buf, n);
            free(plane_buf);
            return 1;
        }
        if (dst != src) memcpy(dst, src, n);
        return 0;
    }

    int edge_w = (w * 22) / 100;
    if (edge_w < 16) edge_w = 16;
    if (edge_w > w / 2) edge_w = w / 2;

    int left_end = 0, right_start = w;
    float l_min = 255.0f, r_min = 255.0f;
    for (int x = 0; x < edge_w; x++) {
        if (prof[x] < l_min) l_min = prof[x];
        if (prof[w - 1 - x] < r_min) r_min = prof[w - 1 - x];
    }

    if (l_min >= 24.0f && l_min <= page_hi - 18.0f && prof[0] <= page_hi - 14.0f) {
        int dark_edge = kp_strip_has_dark_edge_border(work_src, w, h, 0);
        float max_jump = 0.0f;
        int span = 0;
        while (span < (w * 35) / 100 && prof[span] < page_hi - 4.0f) {
            if (span > 0) {
                float d = col_p95[span] - col_p95[span - 1];
                if (d < 0.0f) d = -d;
                if (d > max_jump) max_jump = d;
            }
            span++;
        }
        float l_rise = prof[span < w ? span : w - 1] - prof[0];
        float l_jlim = (0.42f * l_rise > 14.0f) ? (0.42f * l_rise) : 14.0f;
        if (l_jlim > 28.0f) l_jlim = 28.0f;
        int chk_w = (span < 16) ? span : 16;
        /* Allow deep spine creases (prof[0] in 24..55) ONLY if col_p95 rises smoothly from x=0 (never crisp frames or flat bleeds) */
        int deep_ok = (!dark_edge && l_min >= 55.0f) ||
                      (prof[0] >= 24.0f && max_jump <= 28.0f && span >= 16 &&
                       prof[(16 < w) ? 16 : (w - 1)] >= prof[0] + 15.0f);
        if (deep_ok && span >= 12 && max_jump <= l_jlim && l_rise >= 18.0f
            && kp_strip_vertically_uniform(work_src, w, h, 0, chk_w, page_hi)) {
            left_end = span;
        }
    }
    if (r_min >= 24.0f && r_min <= page_hi - 18.0f && prof[w - 1] <= page_hi - 14.0f) {
        int dark_edge = kp_strip_has_dark_edge_border(work_src, w, h, w - 1);
        float max_jump = 0.0f;
        int span = 0;
        while (span < (w * 35) / 100 && prof[w - 1 - span] < page_hi - 4.0f) {
            if (span > 0) {
                float d = col_p95[w - 1 - span] - col_p95[w - span];
                if (d < 0.0f) d = -d;
                if (d > max_jump) max_jump = d;
            }
            span++;
        }
        float r_rise = prof[w - 1 - (span < w ? span : w - 1)] - prof[w - 1];
        float r_jlim = (0.42f * r_rise > 14.0f) ? (0.42f * r_rise) : 14.0f;
        if (r_jlim > 28.0f) r_jlim = 28.0f;
        int chk_w = (span < 16) ? span : 16;
        int deep_ok = (!dark_edge && r_min >= 55.0f) ||
                      (prof[w - 1] >= 24.0f && max_jump <= 28.0f && span >= 16 &&
                       prof[(w - 17 >= 0) ? (w - 17) : 0] >= prof[w - 1] + 15.0f);
        if (deep_ok && span >= 12 && max_jump <= r_jlim && r_rise >= 18.0f
            && kp_strip_vertically_uniform(work_src, w, h, w - chk_w, w, page_hi)) {
            right_start = w - span;
        }
    }

    /* Center binding-gutter shadow on unsplit landscape double-page spreads (w > 1.15 * h) */
    int center_lo = 0, center_hi = 0;
    if ((int64_t)w * 100 > (int64_t)h * 115) {
        int c_scan_lo = (w * 42) / 100;
        int c_scan_hi = w - c_scan_lo;
        int c_min_lo = c_scan_lo, c_min_hi = c_scan_lo;
        float c_min = 255.0f;
        for (int x = c_scan_lo; x < c_scan_hi; x++) {
            if (prof[x] < c_min) {
                c_min = prof[x];
                c_min_lo = x;
                c_min_hi = x;
            } else if (prof[x] == c_min) {
                c_min_hi = x;
            }
        }
        if (c_min >= 55.0f && (page_hi - c_min) >= 18.0f) {
            int max_half = (w * 14) / 100;
            int clo = c_min_lo, chi = c_min_hi;
            float max_jump = 0.0f;
            while (clo > 0 && (c_min_lo - clo) < max_half && prof[clo] < page_hi - 4.0f) {
                float d = col_p95[clo] - col_p95[clo - 1];
                if (d < 0.0f) d = -d;
                if (d > max_jump) max_jump = d;
                clo--;
            }
            while (chi + 1 < w && (chi - c_min_hi) < max_half && prof[chi] < page_hi - 4.0f) {
                float d = col_p95[chi + 1] - col_p95[chi];
                if (d < 0.0f) d = -d;
                if (d > max_jump) max_jump = d;
                chi++;
            }
            int cspan = chi - clo;
            int u0 = (c_min_lo - 8 > clo) ? (c_min_lo - 8) : clo;
            int u1 = (c_min_hi + 9 < chi + 1) ? (c_min_hi + 9) : (chi + 1);
            float c_rise_l = prof[clo] - c_min;
            float c_rise_r = prof[chi] - c_min;
            float c_rise = (c_rise_l < c_rise_r) ? c_rise_l : c_rise_r;
            float c_jlim = (0.42f * c_rise > 14.0f) ? (0.42f * c_rise) : 14.0f;
            if (c_jlim > 28.0f) c_jlim = 28.0f;
            if (cspan >= 12 && max_jump <= c_jlim && c_rise >= 18.0f
                && kp_strip_vertically_uniform(work_src, w, h, u0, u1, page_hi)) {
                center_lo = clo;
                center_hi = chi + 1;
            }
        }
    }

    if (left_end == 0 && right_start == w && center_hi <= center_lo) {
        free(col_p95); free(prof);
        if (plane_applied) {
            memcpy(dst, plane_buf, n);
            free(plane_buf);
            return 1;
        }
        if (dst != src) memcpy(dst, src, n);
        return 0;
    }

    /* Estimate black-level pedestal B in clean center so multiplicative flat-fielding doesn't wash out lifted black ink */
    int32_t ped_hist[256];
    int ped_q = w / 4;
    int ped_x0 = (left_end > ped_q) ? left_end : ped_q;
    int ped_x1 = (right_start < w - ped_q) ? right_start : (w - ped_q);
    int ped_b = 0;
    if (ped_x1 > ped_x0 && hist_u8_rect(work_src, w, h, ped_x0, 0, ped_x1, h, ped_hist) == 0) {
        double p05 = kp_hist_percentile_d(ped_hist, 256, (int64_t)(ped_x1 - ped_x0) * (int64_t)h, 0.5);
        int pb = kp_round_half_even_d(p05);
        if (pb > 0 && pb <= 36) ped_b = pb;
    }

    uint16_t *gain_q12 = (uint16_t *)malloc(sw * sizeof(uint16_t));
    if (!gain_q12) {
        free(col_p95); free(prof); free(plane_buf);
        return -1;
    }
    int l_fade = (left_end > 8) ? (left_end / 4) : 0;
    int r_fade = ((w - right_start) > 8) ? ((w - right_start) / 4) : 0;
    int c_fade = ((center_hi - center_lo) > 12) ? ((center_hi - center_lo) / 6) : 0;
    float eff_hi = page_hi - (float)ped_b;
    if (eff_hi < 40.0f) eff_hi = 40.0f;
    for (int x = 0; x < w; x++) {
        int in_l = (x < left_end);
        int in_r = (x >= right_start);
        int in_c = (x >= center_lo && x < center_hi);
        int in_margin = in_l || in_r || in_c;
        float pv = prof[x];
        if (!in_margin || pv < 24.0f || pv >= page_hi - 2.0f) {
            gain_q12[x] = 4096u;
        } else {
            float eff_pv = pv - (float)ped_b;
            if (eff_pv < 40.0f) eff_pv = 40.0f;
            float g = eff_hi / eff_pv;
            if (g > 2.8f) g = 2.8f;
            if (g < 1.0f) g = 1.0f;
            if (pv < 85.0f) {
                float t = (pv - 24.0f) / 61.0f;
                g = 1.0f + (g - 1.0f) * t;
            }
            /* Smoothly feather gain to 1.0 at clamped span endpoints to prevent vertical step cliffs */
            float w_edge = 1.0f;
            if (in_l && l_fade > 0 && x >= left_end - l_fade) {
                float wl = (float)(left_end - x) / (float)(l_fade + 1);
                if (wl < w_edge) w_edge = wl;
            }
            if (in_r && r_fade > 0 && x < right_start + r_fade) {
                float wr = (float)(x - right_start + 1) / (float)(r_fade + 1);
                if (wr < w_edge) w_edge = wr;
            }
            if (in_c && c_fade > 0) {
                int dl = x - center_lo + 1;
                int dr = center_hi - x;
                int dmin = (dl < dr) ? dl : dr;
                if (dmin <= c_fade) {
                    float wc = (float)dmin / (float)(c_fade + 1);
                    if (wc < w_edge) w_edge = wc;
                }
            }
            g = 1.0f + (g - 1.0f) * w_edge;
            gain_q12[x] = (uint16_t)(g * 4096.0f + 0.5f);
        }
    }

    for (int y = 0; y < h; y++) {
        const uint8_t *srow = work_src + (size_t)y * sw;
        uint8_t *drow = dst + (size_t)y * sw;
        for (int x = 0; x < w; x++) {
            uint32_t g = (uint32_t)gain_q12[x];
            if (g == 4096u) {
                drow[x] = srow[x];
            } else {
                int32_t sv = (int32_t)srow[x] - ped_b;
                if (sv <= 0) {
                    drow[x] = srow[x];
                } else {
                    uint32_t v = (uint32_t)ped_b + (((uint32_t)sv * g + 2048u) >> 12);
                    drow[x] = (v > 255u) ? 255u : (uint8_t)v;
                }
            }
        }
    }

    free(gain_q12); free(col_p95); free(prof); free(plane_buf);
    return 1;
}

/*
 * Fast 64-bit Q16 inverse-bilinear small-angle deskew rotation (freestanding, zero math.h, overflow-free to 32768).
 */
KP_API int rotate_small_angle_u8(
    const uint8_t *src,
    int sw,
    int sh,
    uint8_t *dst,
    int dw,
    int dh,
    float cos_a,
    float sin_a,
    int fill_bg
) {
    if (!src || !dst || !valid_dims(sw, sh) || !valid_dims(dw, dh)) return -1;
    if (!kp_is_finite_f(cos_a) || !kp_is_finite_f(sin_a)) return -1;
    if (cos_a < -2.0f || cos_a > 2.0f || sin_a < -2.0f || sin_a > 2.0f) return -1;
    uint8_t bg = (uint8_t)(fill_bg < 0 ? 0 : (fill_bg > 255 ? 255 : fill_bg));

    const double dcx = 0.5 * (double)dw - 0.5;
    const double dcy = 0.5 * (double)dh - 0.5;
    const double scx = 0.5 * (double)sw - 0.5;
    const double scy = 0.5 * (double)sh - 0.5;

    const int64_t dxx = (int64_t)((double)cos_a * 65536.0 + (cos_a >= 0.0f ? 0.5 : -0.5));
    const int64_t dyx = (int64_t)((double)sin_a * 65536.0 + (sin_a >= 0.0f ? 0.5 : -0.5));
    const int64_t max_sx = ((int64_t)(sw - 1)) << 16;
    const int64_t max_sy = ((int64_t)(sh - 1)) << 16;

    for (int y = 0; y < dh; y++) {
        double ry = (double)y - dcy;
        double sx0_d = (-dcx) * (double)cos_a - ry * (double)sin_a + scx;
        double sy0_d = (-dcx) * (double)sin_a + ry * (double)cos_a + scy;
        int64_t sx = (int64_t)(sx0_d * 65536.0 + (sx0_d >= 0.0 ? 0.5 : -0.5));
        int64_t sy = (int64_t)(sy0_d * 65536.0 + (sy0_d >= 0.0 ? 0.5 : -0.5));
        uint8_t *drow = dst + (size_t)y * (size_t)dw;

        for (int x = 0; x < dw; x++) {
            if (sx < 0 || sy < 0 || sx > max_sx || sy > max_sy) {
                drow[x] = bg;
            } else {
                int ix = (int)(sx >> 16);
                int iy = (int)(sy >> 16);
                uint32_t fx = (uint32_t)((sx & 0xFFFF) >> 8);
                uint32_t fy = (uint32_t)((sy & 0xFFFF) >> 8);
                int ix1 = (ix + 1 < sw) ? (ix + 1) : ix;
                int iy1 = (iy + 1 < sh) ? (iy + 1) : iy;
                const uint8_t *r0 = src + (size_t)iy * (size_t)sw;
                const uint8_t *r1 = src + (size_t)iy1 * (size_t)sw;
                uint32_t top = (uint32_t)r0[ix] * (256u - fx) + (uint32_t)r0[ix1] * fx;
                uint32_t bot = (uint32_t)r1[ix] * (256u - fx) + (uint32_t)r1[ix1] * fx;
                uint32_t val = (top * (256u - fy) + bot * fy + 32768u) >> 16;
                drow[x] = (val > 255u) ? 255u : (uint8_t)val;
            }
            sx += dxx;
            sy += dyx;
        }
    }
    return 0;
}


/* =========================================================================
 * Contrast-Preserving Decolorization, Auto-Levels, Blank-Page, Canvas BG,
 * Scanner Edge-Line Stripping & Adaptive Margin Trim (C11/WASM)
 * ========================================================================= */

static void kp_decolor_eval_pair(
    float dr, float dg, float db,
    int *strong_cnt, int *iso_cnt, int *strong_lum_cnt, int inv_cnt[7], double sums[7]
) {
    static const float W[7][3] = {
        {0.299f, 0.587f, 0.114f},
        {0.750f, 0.150f, 0.100f},
        {0.150f, 0.750f, 0.100f},
        {0.100f, 0.200f, 0.700f},
        {0.550f, 0.350f, 0.100f},
        {0.450f, 0.150f, 0.400f},
        {0.150f, 0.450f, 0.400f},
    };
    double d_col = kp_sqrt_d(((double)dr * (double)dr + (double)dg * (double)dg + (double)db * (double)db) / 3.0);
    double d_rec_s = (double)W[0][0] * (double)dr + (double)W[0][1] * (double)dg + (double)W[0][2] * (double)db;
    double d_rec = (d_rec_s < 0.0) ? -d_rec_s : d_rec_s;
    /* Accept pastel strictly-isoluminant pairs (d_col >= 24 with |d_rec| < 8) as well as saturated pairs (d_col >= 45) */
    if ((float)d_col < 24.0f || ((float)d_col < 45.0f && (float)d_rec >= 8.0f)) return;
    (*strong_cnt)++;
    double denom = (d_col > 1.0) ? d_col : 1.0;
    if ((float)d_rec < 18.0f) (*iso_cnt)++;
    if (d_rec >= 40.0) (*strong_lum_cnt)++;
    double r0 = d_rec / denom;
    sums[0] += (r0 < 1.0) ? r0 : 1.0;
    for (int k = 1; k < 7; k++) {
        double dc_s = (double)W[k][0] * (double)dr + (double)W[k][1] * (double)dg + (double)W[k][2] * (double)db;
        double dc = (dc_s < 0.0) ? -dc_s : dc_s;
        double rk = dc / denom;
        if (rk > 1.0) rk = 1.0;
        /* Enforce luminance polarity consistency on strong non-isoluminant contrast pairs */
        if (d_rec >= 40.0 && (dc_s * d_rec_s) < 0.0 && dc >= 12.0) {
            inv_cnt[k]++;
            sums[k] -= 1.5 * rk;
        } else {
            sums[k] += rk;
        }
    }
}

static inline void kp_rgba_composite_white(const uint8_t *p, int channels, int *r, int *g, int *b) {
    if (channels == 4 && p[3] < 255u) {
        int a = (int)p[3];
        int inv = 255 - a;
        *r = ((int)p[0] * a + 255 * inv + 127) / 255;
        *g = ((int)p[1] * a + 255 * inv + 127) / 255;
        *b = ((int)p[2] * a + 255 * inv + 127) / 255;
    } else {
        *r = (int)p[0];
        *g = (int)p[1];
        *b = (int)p[2];
    }
}

KP_API int decolorize_contrast_preserving_u8(
    const uint8_t *rgb,
    int w,
    int h,
    int channels,
    int write_rec601,
    uint8_t *out_gray
) {
    if (!rgb || !valid_dims(w, h) || (channels != 3 && channels != 4)) return -1;
    if (write_rec601 && !out_gray) return -1;

    static const double W[7][3] = {
        {0.299, 0.587, 0.114},
        {0.750, 0.150, 0.100},
        {0.150, 0.750, 0.100},
        {0.100, 0.200, 0.700},
        {0.550, 0.350, 0.100},
        {0.450, 0.150, 0.400},
        {0.150, 0.450, 0.400},
    };

    int sy = (h / 64 > 1) ? (h / 64) : 1;
    int sx = (w / 64 > 1) ? (w / 64) : 1;
    int ch = (h + sy - 1) / sy;
    int cw = (w + sx - 1) / sx;
    size_t cn = (size_t)cw * (size_t)ch;
    uint8_t *sub = (uint8_t *)calloc(cn * 3u, 1u);
    if (!sub) return -1;

    int hi_chroma = 0;
    for (int y = 0; y < ch; y++) {
        const uint8_t *srow = rgb + (size_t)(y * sy) * (size_t)w * (size_t)channels;
        uint8_t *drow = sub + (size_t)y * (size_t)cw * 3u;
        for (int x = 0; x < cw; x++) {
            const uint8_t *p = srow + (size_t)(x * sx) * (size_t)channels;
            int r, g, b;
            kp_rgba_composite_white(p, channels, &r, &g, &b);
            drow[x * 3] = (uint8_t)r;
            drow[x * 3 + 1] = (uint8_t)g;
            drow[x * 3 + 2] = (uint8_t)b;
            int drg = r - g; if (drg < 0) drg = -drg;
            int dgb = g - b; if (dgb < 0) dgb = -dgb;
            int drb = r - b; if (drb < 0) drb = -drb;
            int cm = (drg > dgb) ? drg : dgb;
            if (drb > cm) cm = drb;
            if (cm >= 28) hi_chroma++;
        }
    }

    int best_idx = 0;
    if ((double)hi_chroma / (double)cn >= 0.04) {
        int strong_cnt = 0;
        int iso_cnt = 0;
        int strong_lum_cnt = 0;
        int inv_cnt[7] = {0, 0, 0, 0, 0, 0, 0};
        double sums[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        if (cw >= 4) {
            for (int y = 0; y < ch; y++) {
                const uint8_t *row = sub + (size_t)y * (size_t)cw * 3u;
                for (int x = 0; x < cw - 2; x++) {
                    const uint8_t *a = row + (size_t)x * 3u;
                    const uint8_t *b = a + 6u;
                    kp_decolor_eval_pair(
                        (float)((int)a[0] - (int)b[0]),
                        (float)((int)a[1] - (int)b[1]),
                        (float)((int)a[2] - (int)b[2]),
                        &strong_cnt, &iso_cnt, &strong_lum_cnt, inv_cnt, sums
                    );
                }
            }
        }
        if (ch >= 4) {
            size_t row2 = (size_t)cw * 6u;
            for (int y = 0; y < ch - 2; y++) {
                const uint8_t *ra = sub + (size_t)y * (size_t)cw * 3u;
                const uint8_t *rb = ra + row2;
                for (int x = 0; x < cw; x++) {
                    const uint8_t *a = ra + (size_t)x * 3u;
                    const uint8_t *b = rb + (size_t)x * 3u;
                    kp_decolor_eval_pair(
                        (float)((int)a[0] - (int)b[0]),
                        (float)((int)a[1] - (int)b[1]),
                        (float)((int)a[2] - (int)b[2]),
                        &strong_cnt, &iso_cnt, &strong_lum_cnt, inv_cnt, sums
                    );
                }
            }
        }
        if (cn >= 32u) {
            size_t step = cn / 19u;
            if (step < 7u) step = 7u;
            for (size_t i = 0; i + step < cn; i++) {
                const uint8_t *a = sub + i * 3u;
                const uint8_t *b = sub + (i + step) * 3u;
                kp_decolor_eval_pair(
                    (float)((int)a[0] - (int)b[0]),
                    (float)((int)a[1] - (int)b[1]),
                    (float)((int)a[2] - (int)b[2]),
                    &strong_cnt, &iso_cnt, &strong_lum_cnt, inv_cnt, sums
                );
            }
        }
        if (strong_cnt >= 12 && ((double)iso_cnt / (double)strong_cnt) >= 0.25) {
            double inv_s = 1.0 / (double)strong_cnt;
            double rec_score = sums[0] * inv_s;
            double best_score = rec_score;
            for (int k = 1; k < 7; k++) {
                /* Disqualify projections that invert strong bright-vs-dark luminance edges */
                if (strong_lum_cnt >= 4 && inv_cnt[k] * 20 >= strong_lum_cnt) continue;
                double sc = sums[k] * inv_s;
                if (sc > best_score && sc > rec_score + 0.15) {
                    best_score = sc;
                    best_idx = k;
                }
            }
        }
    }
    free(sub);

    if (best_idx == 0) {
        if (!write_rec601) return 0;
        size_t n = (size_t)w * (size_t)h;
        for (size_t i = 0; i < n; i++) {
            const uint8_t *p = rgb + i * (size_t)channels;
            int r, g, b;
            kp_rgba_composite_white(p, channels, &r, &g, &b);
            uint32_t v = ((uint32_t)r * 19595u + (uint32_t)g * 38470u + (uint32_t)b * 7471u + 32768u) >> 16;
            out_gray[i] = (uint8_t)((v > 255u) ? 255u : v);
        }
        return 0;
    }

    if (!out_gray) return 1; /* Probe-only mode */
    uint32_t q_r = (uint32_t)kp_round_half_even_d(W[best_idx][0] * 65536.0);
    uint32_t q_g = (uint32_t)kp_round_half_even_d(W[best_idx][1] * 65536.0);
    uint32_t q_b = 65536u - q_r - q_g;
    size_t n = (size_t)w * (size_t)h;
    for (size_t i = 0; i < n; i++) {
        const uint8_t *p = rgb + i * (size_t)channels;
        int r, g, b;
        kp_rgba_composite_white(p, channels, &r, &g, &b);
        uint32_t v = ((uint32_t)r * q_r + (uint32_t)g * q_g + (uint32_t)b * q_b + 32768u) >> 16;
        out_gray[i] = (uint8_t)((v > 255u) ? 255u : v);
    }
    return 1;
}

KP_API int normalize_levels_u8(
    const uint8_t *src,
    uint8_t *dst,
    int w,
    int h
) {
    if (!src || !dst || !valid_dims(w, h)) return -1;
    int32_t hist[256];
    if (hist_u8_rect(src, w, h, 0, 0, w, h, hist) != 0) return -1;
    int64_t total = (int64_t)w * (int64_t)h;

    double lo = kp_hist_percentile_d(hist, 256, total, 0.5);
    double hi = kp_hist_percentile_d(hist, 256, total, 97.2);

    float lut_f[256];
    for (int v = 0; v < 256; v++) lut_f[v] = (float)v;
    int changed = 0;

    double lo_applied = 0.0;
    if ((hi - lo) >= 120.0 && lo <= 64.0 && hi >= 186.0) {
        double lo_c = (lo < 56.0) ? lo : 56.0;
        double hi_c = (hi > 196.0) ? hi : 196.0;
        if (hi_c - lo_c > 1.0 && (lo_c > 0.0 || hi_c < 255.0)) {
            float lo_f = (float)lo_c;
            float sc_f = (float)(255.0 / (hi_c - lo_c));
            for (int v = 0; v < 256; v++) {
                float u = (lut_f[v] - lo_f) * sc_f;
                if (u < 0.0f) u = 0.0f;
                if (u > 255.0f) u = 255.0f;
                lut_f[v] = u;
            }
            lo_applied = lo_c;
            changed = 1;
        }
    }

    /* Pale etched watermark / light-title-card gentle contrast expansion:
     * when a non-blank light-ground page has genuine low-contrast structured art (e.g. pale watermark
     * logo at luma 210..235 on 255 paper), gently map [min_v, hi] -> [95, 255] so it remains clearly
     * legible on 1-bit/2-bit e-ink instead of disappearing into blank white! */
    if (!changed && hi >= 245.0 && lo >= 180.0) {
        int min_v = 255;
        for (int v = 0; v < 256; v++) {
            if (hist[v] > 0) { min_v = v; break; }
        }
        int hi_i = kp_clamp_i(kp_round_half_even_d(hi), 0, 255);
        int low_thr = kp_max_i(0, hi_i - 14);
        int64_t low_cnt = 0;
        for (int v = 0; v <= low_thr; v++) low_cnt += (int64_t)hist[v];
        if (min_v <= 228 && (hi - (double)min_v) >= 24.0
            && low_cnt * 1000LL >= 8LL * total
            && low_cnt * 100LL <= 45LL * total) {
            float lo_f = (float)min_v;
            float sc_f = (float)((255.0 - 95.0) / (hi - (double)min_v));
            for (int v = 0; v < 256; v++) {
                float u = 95.0f + (lut_f[v] - lo_f) * sc_f;
                if (u < 95.0f) u = 95.0f;
                if (u > 255.0f) u = 255.0f;
                lut_f[v] = u;
            }
            changed = 1;
        }
    }

    double med_in = kp_hist_percentile_d(hist, 256, total, 50.0);
    double p995_in = kp_hist_percentile_d(hist, 256, total, 99.5);
    int med_i = kp_round_half_even_d(med_in);
    if (med_i < 0) med_i = 0;
    if (med_i > 255) med_i = 255;
    double med_post = (double)lut_f[med_i];
    if (med_post <= 48.0 && (!changed || lo_applied <= 6.0)) {
        double p10_in = kp_hist_percentile_d(hist, 256, total, 10.0);
        if ((hi - lo) >= 16.0 || (p995_in - p10_in) >= 20.0) {
            int p10_i = kp_round_half_even_d(p10_in);
            if (p10_i < 0) p10_i = 0;
            if (p10_i > 255) p10_i = 255;
            double p10_post = (double)lut_f[p10_i];
            if (p10_post >= 10.0 && p10_post <= 38.0) {
                double raw_shift;
                if ((med_post - p10_post) <= 10.0) {
                    double a = p10_post - 2.0;
                    double b = med_post - 6.0;
                    raw_shift = (a > b) ? a : b;
                } else {
                    raw_shift = p10_post - 2.0;
                }
                double shift = (raw_shift < 28.0) ? raw_shift : 28.0;
                if (shift > 2.0) {
                    float sf = (float)shift;
                    for (int v = 0; v < 256; v++) {
                        float taper = (90.0f - lut_f[v]) / 40.0f;
                        if (taper < 0.0f) taper = 0.0f;
                        if (taper > 1.0f) taper = 1.0f;
                        float u = lut_f[v] - sf * taper;
                        if (u < 0.0f) u = 0.0f;
                        if (u > 255.0f) u = 255.0f;
                        lut_f[v] = u;
                    }
                    changed = 1;
                }
            }
        }
    }

    /* Symmetry-dual bright-paper & paper-substrate highlight lift for cream/textured scans */
    double p01_in = kp_hist_percentile_d(hist, 256, total, 0.1);
    double p25_in = kp_hist_percentile_d(hist, 256, total, 25.0);
    double p95_in = kp_hist_percentile_d(hist, 256, total, 95.0);
    int p25_i = kp_round_half_even_d(p25_in);
    int p95_i = kp_round_half_even_d(p95_in);
    if (p25_i < 0) p25_i = 0;
    if (p25_i > 255) p25_i = 255;
    if (p95_i < 0) p95_i = 0;
    if (p95_i > 255) p95_i = 255;
    double p25_post = (double)lut_f[p25_i];
    double p95_post = (double)lut_f[p95_i];
    int bright_paper_lifted = 0;
    if (p01_in <= 160.0 && p25_post >= 228.0 && p25_post <= 248.0 && (p95_post - p25_post) <= 18.0
        && med_post >= 232.0 && med_post <= 249.0) {
        double shift = 255.0 - p25_post;
        if (shift > 22.0) shift = 22.0;
        if (shift > 2.0) {
            float sf = (float)shift;
            for (int v = 0; v < 256; v++) {
                float taper = (lut_f[v] - 195.0f) / 35.0f;
                if (taper < 0.0f) taper = 0.0f;
                if (taper > 1.0f) taper = 1.0f;
                float u = lut_f[v] + sf * taper;
                if (u > 255.0f) u = 255.0f;
                lut_f[v] = u;
            }
            changed = 1;
            bright_paper_lifted = 1;
        }
    }
    /* Paper-substrate white-balance calibration from uniform off-white/cream/textured-gray border ring */
    if (!bright_paper_lifted && p01_in <= 130.0 && w >= 64 && h >= 64) {
        int32_t bhist[256], in_hist[256];
        int64_t btot = kp_border_ring_hist(src, w, h, 0, 2, bhist);
        int64_t in_tot = kp_border_ring_hist(src, w, h, 3, 4, in_hist);
        if (btot > 0 && in_tot > 0) {
            int64_t bdark = 0;
            for (int v = 0; v < 140; v++) bdark += (int64_t)bhist[v];
            double b_dark_frac = (double)bdark / (double)btot;
            double b_p10 = kp_hist_percentile_d(bhist, 256, btot, 10.0);
            double b_med = kp_hist_percentile_d(bhist, 256, btot, 50.0);
            double b_p90 = kp_hist_percentile_d(bhist, 256, btot, 90.0);
            double in_med = kp_hist_percentile_d(in_hist, 256, in_tot, 50.0);
            double border_diff = b_med - in_med;
            if (border_diff < 0.0) border_diff = -border_diff;
            int bp10_i = kp_round_half_even_d(b_p10);
            if (bp10_i < 0) bp10_i = 0;
            if (bp10_i > 255) bp10_i = 255;
            double bp10_post = (double)lut_f[bp10_i];
            int continuous_paper = (border_diff <= 8.0);
            int no_pure_white = (p995_in <= 248.5 && hi <= 248.5 && hi <= b_med + 12.0);
            int is_cream_margin = (continuous_paper && no_pure_white && b_dark_frac < 0.025
                                   && b_p10 >= 205.0 && b_med >= 220.0 && b_med <= 246.0
                                   && (b_p90 - b_p10) <= 42.0
                                   && bp10_post < 252.0);
            int is_textured_paper = (continuous_paper && no_pure_white && b_dark_frac < 0.025
                                     && b_p10 >= 180.0 && b_med >= 190.0 && b_med < 220.0
                                     && (b_p90 - b_p10) <= 35.0 && p25_in >= b_p10 - 10.0
                                     && (p95_in - p25_in) <= 35.0 && bp10_post < 250.0);
            if (is_cream_margin || is_textured_paper) {
                double shift = 255.0 - bp10_post;
                double max_sh = is_textured_paper ? 64.0 : 48.0;
                if (shift > max_sh) shift = max_sh;
                if (shift > 3.0) {
                    float sf = (float)shift;
                    float taper_w = 2.0f * sf;
                    if (taper_w < 32.0f) taper_w = 32.0f;
                    float knee = (float)bp10_post - taper_w;
                    if (knee < 120.0f) {
                        knee = 120.0f;
                        taper_w = (float)bp10_post - knee;
                        if (taper_w < 32.0f) taper_w = 32.0f;
                    }
                    for (int v = 0; v < 256; v++) {
                        float taper = (lut_f[v] - knee) / taper_w;
                        if (taper < 0.0f) taper = 0.0f;
                        if (taper > 1.0f) taper = 1.0f;
                        float u = lut_f[v] + sf * taper;
                        if (u > 255.0f) u = 255.0f;
                        lut_f[v] = u;
                    }
                    changed = 1;
                }
            }
        }
    }

    if (!changed) return 0;
    uint8_t lut[256];
    for (int v = 0; v < 256; v++) {
        /* +1e-4f recovers exact 255.0 from float32 precision loss while preserving truncation parity */
        int r = (int)(lut_f[v] + 1e-4f);
        lut[v] = (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r));
    }
    if (lut_apply_u8(src, lut, dst, (int)total) != 0) return -1;
    return 1;
}

KP_API int is_blank_page_u8(
    const uint8_t *gray,
    int w,
    int h
) {
    if (w == 0 || h == 0) return 1;
    if (!gray || !valid_dims(w, h)) return -1;
    int min_d = (w < h) ? w : h;
    int m = (min_d >= 120) ? kp_round_half_even_d(0.025 * (double)min_d) : 0;
    if (m > 28) m = 28;
    int x0 = m, y0 = m, x1 = w - m, y1 = h - m;
    int64_t total = (int64_t)(x1 - x0) * (int64_t)(y1 - y0);
    if (total <= 0) return 1;

    int32_t hist[256];
    if (hist_u8_rect(gray, w, h, x0, y0, x1, y1, hist) != 0) return -1;

    double sum = 0.0;
    for (int v = 0; v < 256; v++) sum += (double)hist[v] * (double)v;
    double mean = sum / (double)total;
    double var_sum = 0.0;
    for (int v = 0; v < 256; v++) {
        double d = (double)v - mean;
        var_sum += (double)hist[v] * d * d;
    }
    if ((var_sum / (double)total) >= 20.25) return 0;

    double p50 = kp_hist_percentile_d(hist, 256, total, 50.0);
    int p50i = kp_round_half_even_d(p50);
    /* Universal outer-ring framed-panel guard (protects white-flash, blackout, and mid-gray framed
     * single-panel pages whose drawn border sits inside the `0..m` inset ring while keeping uniform
     * blank separator pages with 1-2px outer scan rims returning 1!). */
    if (m >= 4) {
        int r_start = 3; /* exclude outermost 0..2px scanner edge hairlines */
        int framed_sides = 0;
        /* Top & bottom bands inside [r_start .. m) */
        for (int s = 0; s < 2; s++) {
            int found_line = 0;
            for (int d = r_start; d < m && !found_line; d++) {
                int y = (s == 0) ? d : (h - 1 - d);
                const uint8_t *row = gray + (size_t)y * (size_t)w;
                int dev = 0;
                for (int x = m; x < w - m; x++) {
                    if (kp_abs_i((int)row[x] - p50i) >= 35) dev++;
                }
                if (w > 2 * m && dev * 100 >= 40 * (w - 2 * m)) found_line = 1;
            }
            if (found_line) framed_sides++;
        }
        /* Left & right bands inside [r_start .. m) */
        for (int s = 0; s < 2; s++) {
            int found_line = 0;
            for (int d = r_start; d < m && !found_line; d++) {
                int x = (s == 0) ? d : (w - 1 - d);
                int dev = 0;
                for (int y = m; y < h - m; y++) {
                    if (kp_abs_i((int)gray[(size_t)y * (size_t)w + (size_t)x] - p50i) >= 35) dev++;
                }
                if (h > 2 * m && dev * 100 >= 40 * (h - 2 * m)) found_line = 1;
            }
            if (found_line) framed_sides++;
        }
        if (framed_sides >= 3) return 0;
    }
    /* Protect sparse high-contrast dramatic pages ("...", ~100px) and subtle emblems (dY >= 40) */
    int max_ink_px = kp_round_half_even_d((double)total * 0.000015);
    if (max_ink_px < 16) max_ink_px = 16;
    if (max_ink_px > 64) max_ink_px = 64;
    int64_t max_soft_px = (int64_t)kp_round_half_even_d((double)total * 0.0008);
    if (max_soft_px < 200) max_soft_px = 200;

    if (p50 >= 185.0) {
        double p005 = kp_hist_percentile_d(hist, 256, total, 0.5);
        if (p005 < p50 - 20.0) return 0;
        int ink_thr = p50i - 65;
        if (ink_thr < 100) ink_thr = 100;
        if (ink_thr > 190) ink_thr = 190;
        int64_t dark_px = 0;
        for (int v = 0; v < ink_thr; v++) dark_px += (int64_t)hist[v];
        if (dark_px >= (int64_t)max_ink_px) return 0;
        int soft_thr = p50i - 40;
        if (soft_thr < ink_thr) soft_thr = ink_thr;
        int64_t soft_px = dark_px;
        for (int v = ink_thr; v < soft_thr; v++) soft_px += (int64_t)hist[v];
        return (soft_px < max_soft_px) ? 1 : 0;
    }
    if (p50 <= 40.0) {
        double p995 = kp_hist_percentile_d(hist, 256, total, 99.5);
        if (p995 > p50 + 20.0) return 0;
        int ink_thr = p50i + 65;
        if (ink_thr < 65) ink_thr = 65;
        if (ink_thr > 155) ink_thr = 155;
        int64_t bright_px = 0;
        for (int v = ink_thr + 1; v < 256; v++) bright_px += (int64_t)hist[v];
        if (bright_px >= (int64_t)max_ink_px) return 0;
        int soft_thr = p50i + 40;
        if (soft_thr > ink_thr) soft_thr = ink_thr;
        int64_t soft_px = bright_px;
        for (int v = soft_thr + 1; v <= ink_thr; v++) soft_px += (int64_t)hist[v];
        return (soft_px < max_soft_px) ? 1 : 0;
    }
    /* Uniform mid-gray / tinted blank separator pages (symmetric deviation around p50). */
    {
        double p005 = kp_hist_percentile_d(hist, 256, total, 0.5);
        double p995 = kp_hist_percentile_d(hist, 256, total, 99.5);
        if (p005 < p50 - 20.0 || p995 > p50 + 20.0) return 0;
        int64_t strong_px = 0, soft_px = 0;
        for (int v = 0; v < 256; v++) {
            int d = kp_abs_i(v - p50i);
            if (d >= 65) strong_px += (int64_t)hist[v];
            if (d >= 40) soft_px += (int64_t)hist[v];
        }
        if (strong_px >= (int64_t)max_ink_px) return 0;
        return (soft_px < max_soft_px) ? 1 : 0;
    }
}

KP_API int infer_canvas_bg_u8(
    const uint8_t *gray,
    int w,
    int h
) {
    if (w == 0 || h == 0) return 255;
    if (!gray || !valid_dims(w, h)) return -1;
    kp_photometry_t ph;
    if (kp_analyze_photometry_u8(gray, w, h, &ph) != 0) return -1;
    return ph.bg_val;
}

static int kp_clear_edge_side(
    const uint8_t *src, uint8_t *dst, int w, int h, int edge_px, int side
) {
    /* side: 0=top, 1=bottom, 2=left, 3=right.
     * Reads exclusively from immutable `src` and clears pixels in `dst` so all 4 sides commute (exact D4 symmetry). */
    int n = (side < 2) ? w : h;
    size_t sz = (size_t)n;
    uint8_t *buf = (uint8_t *)malloc(sz * 6u);
    if (!buf) return -1;
    uint8_t *edge0 = buf;
    uint8_t *moat_any = buf + sz;
    uint8_t *moat_all = buf + sz * 2u;
    uint8_t *moat_dil = buf + sz * 3u;
    uint8_t *cleared0 = buf + sz * 4u;
    uint8_t *prev_m = buf + sz * 5u;
    uint8_t *cur_m = (uint8_t *)malloc(sz);
    uint8_t *clr_strip = (uint8_t *)calloc((size_t)edge_px * sz, 1u);
    if (!cur_m || !clr_strip) {
        free(clr_strip);
        free(cur_m);
        free(buf);
        return -1;
    }

    int any_strip = 0;
    int edge_sum = 0;
    for (int i = 0; i < n; i++) {
        uint8_t v0;
        if (side == 0) v0 = (src[i] != 0u) ? 1u : 0u;
        else if (side == 1) v0 = (src[(size_t)(h - 1) * (size_t)w + (size_t)i] != 0u) ? 1u : 0u;
        else if (side == 2) v0 = (src[(size_t)i * (size_t)w] != 0u) ? 1u : 0u;
        else v0 = (src[(size_t)i * (size_t)w + (size_t)(w - 1)] != 0u) ? 1u : 0u;
        edge0[i] = v0;
        edge_sum += (int)v0;
        if (v0) any_strip = 1;
        if (!any_strip) {
            for (int k = 1; k < edge_px; k++) {
                uint8_t vk;
                if (side == 0) vk = src[(size_t)k * (size_t)w + (size_t)i];
                else if (side == 1) vk = src[(size_t)(h - 1 - k) * (size_t)w + (size_t)i];
                else if (side == 2) vk = src[(size_t)i * (size_t)w + (size_t)k];
                else vk = src[(size_t)i * (size_t)w + (size_t)(w - 1 - k)];
                if (vk != 0u) { any_strip = 1; break; }
            }
        }
    }
    if (!any_strip) {
        free(clr_strip);
        free(cur_m);
        free(buf);
        return 0;
    }

    for (int i = 0; i < n; i++) {
        int m0, m1, m2;
        if (side == 0) {
            m0 = src[(size_t)edge_px * (size_t)w + (size_t)i] != 0u;
            m1 = src[(size_t)(edge_px + 1) * (size_t)w + (size_t)i] != 0u;
            m2 = src[(size_t)(edge_px + 2) * (size_t)w + (size_t)i] != 0u;
        } else if (side == 1) {
            m0 = src[(size_t)(h - edge_px - 3) * (size_t)w + (size_t)i] != 0u;
            m1 = src[(size_t)(h - edge_px - 2) * (size_t)w + (size_t)i] != 0u;
            m2 = src[(size_t)(h - edge_px - 1) * (size_t)w + (size_t)i] != 0u;
        } else if (side == 2) {
            size_t roff = (size_t)i * (size_t)w;
            m0 = src[roff + (size_t)edge_px] != 0u;
            m1 = src[roff + (size_t)(edge_px + 1)] != 0u;
            m2 = src[roff + (size_t)(edge_px + 2)] != 0u;
        } else {
            size_t roff = (size_t)i * (size_t)w;
            m0 = src[roff + (size_t)(w - edge_px - 3)] != 0u;
            m1 = src[roff + (size_t)(w - edge_px - 2)] != 0u;
            m2 = src[roff + (size_t)(w - edge_px - 1)] != 0u;
        }
        moat_any[i] = (m0 || m1 || m2) ? 1u : 0u;
        moat_all[i] = (m0 && m1 && m2) ? 1u : 0u;
    }
    for (int i = 0; i < n; i++) {
        uint8_t d = moat_any[i];
        if (n >= 3) {
            if (i > 0 && moat_any[i - 1]) d = 1u;
            if (i + 1 < n && moat_any[i + 1]) d = 1u;
        }
        moat_dil[i] = d;
    }
    memset(cleared0, 0, sz);

    int min_seg = kp_round_half_even_d(0.03 * (double)n);
    if (min_seg < 24) min_seg = 24;
    int cleared0_total = 0;

    /* Cluster edge0 merging gaps <= 5 */
    if (edge_sum > 0) {
        int i = 0;
        while (i < n) {
            while (i < n && !edge0[i]) i++;
            if (i >= n) break;
            int s = i;
            int e_last = i;
            i++;
            while (i < n) {
                if (edge0[i]) {
                    if (i - e_last <= 5) {
                        e_last = i;
                        i++;
                    } else {
                        break;
                    }
                } else {
                    i++;
                }
            }
            int e = e_last + 1;
            int seg_len = e - s;
            int cnt0 = 0, conn_cnt0 = 0;
            for (int x = s; x < e; x++) {
                if (edge0[x]) {
                    cnt0++;
                    if (moat_dil[x]) conn_cnt0++;
                }
            }
            if (cnt0 == 0) continue;
            double conn0 = (double)conn_cnt0 / (double)cnt0;
            int is_long = ((double)seg_len / (double)n) >= 0.45;
            if (conn0 == 0.0) {
                /* Strictly detached outer speck */
            } else if (seg_len < min_seg || cnt0 < min_seg) {
                continue;
            } else {
                if (is_long ? (conn0 >= 0.40) : (conn0 >= 0.15)) continue;
                /* Closed-frame corner guard applies to ALL segment lengths (not just is_long >= 45%)
                 * so 3-row closed panels flush at x=0 never have their vertical borders destroyed! */
                int c_left = 0, c_right = 0;
                int l0 = (s - 2 > 0) ? (s - 2) : 0;
                int l1 = (s + 3 < n) ? (s + 3) : n;
                for (int x = l0; x < l1; x++) if (moat_all[x]) { c_left = 1; break; }
                int r0 = (e - 3 > 0) ? (e - 3) : 0;
                int r1 = (e + 2 < n) ? (e + 2) : n;
                for (int x = r0; x < r1; x++) if (moat_all[x]) { c_right = 1; break; }
                if (c_left && c_right) continue;
            }

            /* Clear row 0 and propagate inward while contiguous */
            for (int x = s; x < e; x++) {
                if (side == 0) dst[x] = 0u;
                else if (side == 1) dst[(size_t)(h - 1) * (size_t)w + (size_t)x] = 0u;
                else if (side == 2) dst[(size_t)x * (size_t)w] = 0u;
                else dst[(size_t)x * (size_t)w + (size_t)(w - 1)] = 0u;
                if (edge0[x]) cleared0_total++;
                cleared0[x] = 1u;
                clr_strip[(size_t)x] = 1u;
                prev_m[x - s] = edge0[x];
            }
            for (int k = 1; k < edge_px; k++) {
                int cnt_k = 0, conn_k_cnt = 0, touches_prev = 0;
                for (int dx = 0; dx < seg_len; dx++) {
                    int x = s + dx;
                    uint8_t vk;
                    if (side == 0) vk = src[(size_t)k * (size_t)w + (size_t)x];
                    else if (side == 1) vk = src[(size_t)(h - 1 - k) * (size_t)w + (size_t)x];
                    else if (side == 2) vk = src[(size_t)x * (size_t)w + (size_t)k];
                    else vk = src[(size_t)x * (size_t)w + (size_t)(w - 1 - k)];
                    uint8_t on = (vk != 0u && !clr_strip[(size_t)k * sz + (size_t)x]) ? 1u : 0u;
                    cur_m[dx] = on;
                    if (on) {
                        cnt_k++;
                        if (moat_dil[x]) conn_k_cnt++;
                        if (prev_m[dx]
                            || (dx > 0 && prev_m[dx - 1])
                            || (dx + 1 < seg_len && prev_m[dx + 1])) {
                            touches_prev = 1;
                        }
                    }
                }
                if (cnt_k == 0 || !touches_prev) break;
                double conn_k = (double)conn_k_cnt / (double)cnt_k;
                if (conn_k == 0.0 || (is_long && conn_k < 0.40) || conn_k < 0.15) {
                    for (int dx = 0; dx < seg_len; dx++) {
                        int x = s + dx;
                        if (side == 0) dst[(size_t)k * (size_t)w + (size_t)x] = 0u;
                        else if (side == 1) dst[(size_t)(h - 1 - k) * (size_t)w + (size_t)x] = 0u;
                        else if (side == 2) dst[(size_t)x * (size_t)w + (size_t)k] = 0u;
                        else dst[(size_t)x * (size_t)w + (size_t)(w - 1 - k)] = 0u;
                        clr_strip[(size_t)k * sz + (size_t)x] = 1u;
                        prev_m[dx] = cur_m[dx];
                    }
                } else {
                    break;
                }
            }
        }
    }

    /* Clear strictly isolated <=4px specks AND detached tilted <=3px-thick scanner edge hairlines in k=1..edge_px-1 */
    int any_inner = 0;
    int perp_dim = (side < 2) ? h : w;
    int deep_moat = kp_round_half_even_d(0.012 * (double)perp_dim);
    if (deep_moat < 10) deep_moat = 10;
    if (edge_px + deep_moat > perp_dim / 2) deep_moat = (perp_dim / 2) - edge_px;
    for (int i = 0; i < n; i++) {
        uint8_t on = 0u;
        for (int k = 1; k < edge_px; k++) {
            uint8_t vk;
            if (side == 0) vk = src[(size_t)k * (size_t)w + (size_t)i];
            else if (side == 1) vk = src[(size_t)(h - 1 - k) * (size_t)w + (size_t)i];
            else if (side == 2) vk = src[(size_t)i * (size_t)w + (size_t)k];
            else vk = src[(size_t)i * (size_t)w + (size_t)(w - 1 - k)];
            if (vk != 0u && !clr_strip[(size_t)k * sz + (size_t)i]) { on = 1u; any_inner = 1; break; }
        }
        cur_m[i] = on;
    }
    if (any_inner) {
        int i = 0;
        while (i < n) {
            while (i < n && !cur_m[i]) i++;
            if (i >= n) break;
            int s = i;
            int e_last = i;
            i++;
            while (i < n) {
                if (cur_m[i]) {
                    if (i - e_last <= 10) {
                        e_last = i;
                        i++;
                    } else {
                        break;
                    }
                } else {
                    i++;
                }
            }
            int e = e_last + 1;
            int seg_len = e - s;
            if (seg_len <= 4) {
                int tot = 0;
                for (int k = 1; k < edge_px; k++) {
                    for (int x = s; x < e; x++) {
                        uint8_t vk;
                        if (side == 0) vk = src[(size_t)k * (size_t)w + (size_t)x];
                        else if (side == 1) vk = src[(size_t)(h - 1 - k) * (size_t)w + (size_t)x];
                        else if (side == 2) vk = src[(size_t)x * (size_t)w + (size_t)k];
                        else vk = src[(size_t)x * (size_t)w + (size_t)(w - 1 - k)];
                        if (vk != 0u && !clr_strip[(size_t)k * sz + (size_t)x]) tot++;
                    }
                }
                if (tot > 0 && tot <= 6) {
                    int h0 = (s - 10 > 0) ? (s - 10) : 0;
                    int h1 = (e + 10 < n) ? (e + 10) : n;
                    int halo = 0;
                    for (int x = h0; x < h1; x++) {
                        if (moat_any[x] || (edge0[x] && !cleared0[x])) { halo = 1; break; }
                    }
                    if (!halo) {
                        for (int k = 1; k < edge_px; k++) {
                            for (int x = s; x < e; x++) {
                                if (side == 0) dst[(size_t)k * (size_t)w + (size_t)x] = 0u;
                                else if (side == 1) dst[(size_t)(h - 1 - k) * (size_t)w + (size_t)x] = 0u;
                                else if (side == 2) dst[(size_t)x * (size_t)w + (size_t)k] = 0u;
                                else dst[(size_t)x * (size_t)w + (size_t)(w - 1 - k)] = 0u;
                            }
                        }
                    }
                }
            } else if (seg_len >= 12 && deep_moat >= 8 && cleared0_total >= 12) {
                /* Slightly tilted (0.1-0.5 deg) 1-3px flatbed scanner edge hairline that dips from k=0 to k=1..3.
                 * MUST be anchored to a cleared k=0 edge line on this side (either directly adjacent to cleared0
                 * or continuing from k=1 at the physical corner x=0/n) so interior rules at k>=1 are never erased. */
                int max_k_hit = 0;
                int min_k_hit = edge_px;
                int max_col_thick = 0;
                for (int x = s; x < e; x++) {
                    int col_t = 0;
                    for (int k = 1; k < edge_px; k++) {
                        uint8_t vk;
                        if (side == 0) vk = src[(size_t)k * (size_t)w + (size_t)x];
                        else if (side == 1) vk = src[(size_t)(h - 1 - k) * (size_t)w + (size_t)x];
                        else if (side == 2) vk = src[(size_t)x * (size_t)w + (size_t)k];
                        else vk = src[(size_t)x * (size_t)w + (size_t)(w - 1 - k)];
                        if (vk != 0u && !clr_strip[(size_t)k * sz + (size_t)x]) {
                            col_t++;
                            if (k > max_k_hit) max_k_hit = k;
                            if (k < min_k_hit) min_k_hit = k;
                        }
                    }
                    if (col_t > max_col_thick) max_col_thick = col_t;
                }
                int has_anchor0 = 0;
                if (min_k_hit == 1) {
                    /* Physical-corner continuation: a tilted hairline exiting the perpendicular image boundary
                     * at k=1, x=0 or x=n-1 (on a side that already has cleared0_total>=12 and deep_moat>=8) */
                    if (s == 0) {
                        uint8_t vc0 = (side == 0) ? src[(size_t)w] :
                                      (side == 1) ? src[(size_t)(h - 2) * (size_t)w] :
                                      (side == 2) ? src[1] : src[(size_t)(w - 2)];
                        if (vc0 != 0u) has_anchor0 = 1;
                    }
                    if (!has_anchor0 && e == n) {
                        uint8_t vcn = (side == 0) ? src[(size_t)w + (size_t)(n - 1)] :
                                      (side == 1) ? src[(size_t)(h - 2) * (size_t)w + (size_t)(n - 1)] :
                                      (side == 2) ? src[(size_t)(n - 1) * (size_t)w + 1u] :
                                                    src[(size_t)(n - 1) * (size_t)w + (size_t)(w - 2)];
                        if (vcn != 0u) has_anchor0 = 1;
                    }
                    for (int x = s; x < e && !has_anchor0; x++) {
                        uint8_t v1;
                        if (side == 0) v1 = src[(size_t)1 * (size_t)w + (size_t)x];
                        else if (side == 1) v1 = src[(size_t)(h - 2) * (size_t)w + (size_t)x];
                        else if (side == 2) v1 = src[(size_t)x * (size_t)w + (size_t)1];
                        else v1 = src[(size_t)x * (size_t)w + (size_t)(w - 2)];
                        if (v1 == 0u || clr_strip[(size_t)1 * sz + (size_t)x]) continue;
                        int xx0 = (x - 2 > 0) ? (x - 2) : 0;
                        int xx1 = (x + 2 < n - 1) ? (x + 2) : (n - 1);
                        for (int xx = xx0; xx <= xx1; xx++) {
                            if (cleared0[xx]) { has_anchor0 = 1; break; }
                        }
                    }
                }
                if (has_anchor0
                    && max_col_thick >= 1 && max_col_thick <= 3
                    && (edge_px <= 3 || max_k_hit < edge_px - 1)) {
                    int h0 = (s - 6 > 0) ? (s - 6) : 0;
                    int h1 = (e + 6 < n) ? (e + 6) : n;
                    int halo = 0;
                    for (int x = h0; x < h1 && !halo; x++) {
                        if (moat_any[x] || (edge0[x] && !cleared0[x])) { halo = 1; break; }
                        for (int k = edge_px; k < edge_px + deep_moat; k++) {
                            uint8_t vk;
                            if (side == 0) vk = src[(size_t)k * (size_t)w + (size_t)x];
                            else if (side == 1) vk = src[(size_t)(h - 1 - k) * (size_t)w + (size_t)x];
                            else if (side == 2) vk = src[(size_t)x * (size_t)w + (size_t)k];
                            else vk = src[(size_t)x * (size_t)w + (size_t)(w - 1 - k)];
                            if (vk != 0u) { halo = 1; break; }
                        }
                    }
                    if (!halo) {
                        for (int k = 1; k < edge_px; k++) {
                            for (int x = s; x < e; x++) {
                                if (side == 0) dst[(size_t)k * (size_t)w + (size_t)x] = 0u;
                                else if (side == 1) dst[(size_t)(h - 1 - k) * (size_t)w + (size_t)x] = 0u;
                                else if (side == 2) dst[(size_t)x * (size_t)w + (size_t)k] = 0u;
                                else dst[(size_t)x * (size_t)w + (size_t)(w - 1 - k)] = 0u;
                            }
                        }
                    }
                }
            }
        }
    }

    free(clr_strip);
    free(cur_m);
    free(buf);
    return 0;
}

static int kp_strip_scanner_edge_lines_impl(
    uint8_t *ink,
    int w,
    int h,
    int edge_px,
    int allow_4side_frame,
    int allow_single_crease
) {
    if (!ink || !valid_dims(w, h)) return -1;
    if (edge_px <= 0) {
        int min_d = (w < h) ? w : h;
        edge_px = kp_round_half_even_d((double)min_d * 0.004);
        if (edge_px < 3) edge_px = 3;
        if (edge_px > 28) edge_px = 28;
    }
    if ((int64_t)h < 2LL * ((int64_t)edge_px + 3LL) || (int64_t)w < 2LL * ((int64_t)edge_px + 3LL)) return 0;

    /* Strip 1-2px digital-ebook full-perimeter page frames surrounding a wide pure empty margin
     * on ALL 4 sides (light pages only; NEVER strips drawn white frames on dark pages or opp_u8!). */
    if (allow_4side_frame && w >= 160 && h >= 160) {
        int moat = kp_max_i(48, kp_min_i(w, h) / 20);
        if (2 + moat < w - 2 && 2 + moat < h - 2) {
            int e_t = 0, e_b = 0, e_l = 0, e_r = 0;
            for (int x = 0; x < w; x++) {
                e_t += (ink[x] != 0u);
                e_b += (ink[(size_t)(h - 1) * (size_t)w + (size_t)x] != 0u);
            }
            for (int y = 0; y < h; y++) {
                e_l += (ink[(size_t)y * (size_t)w] != 0u);
                e_r += (ink[(size_t)y * (size_t)w + (size_t)(w - 1)] != 0u);
            }
            if (e_t * 100 >= 95 * w && e_b * 100 >= 95 * w
                && e_l * 100 >= 95 * h && e_r * 100 >= 95 * h) {
                int clean_moat = 1;
                for (int y = 2; y < 2 + moat && clean_moat; y++) {
                    const uint8_t *rt = ink + (size_t)y * (size_t)w;
                    const uint8_t *rb = ink + (size_t)(h - 1 - y) * (size_t)w;
                    for (int x = 2; x < w - 2; x++) {
                        if (rt[x] || rb[x]) { clean_moat = 0; break; }
                    }
                }
                for (int y = 2; y < h - 2 && clean_moat; y++) {
                    const uint8_t *row = ink + (size_t)y * (size_t)w;
                    for (int x = 2; x < 2 + moat; x++) {
                        if (row[x] || row[w - 1 - x]) { clean_moat = 0; break; }
                    }
                }
                if (clean_moat) {
                    memset(ink, 0, (size_t)w * 2u);
                    memset(ink + (size_t)(h - 2) * (size_t)w, 0, (size_t)w * 2u);
                    for (int y = 0; y < h; y++) {
                        uint8_t *row = ink + (size_t)y * (size_t)w;
                        row[0] = 0u; row[1] = 0u;
                        row[w - 2] = 0u; row[w - 1] = 0u;
                    }
                }
            }
        }
    }

    /* Strictly single-side vertical detached full-span book-spine crease (exact D1 symmetric!):
     * a 1..4px-thick continuous full-height vertical line (>= 98% of h) on Left or Right ONLY
     * (never top/bottom open-bleed panel borders!), starting within k in [min_k..3] (min_k=1 on
     * dark pages so flush k=0 open-bleed white borders survive!) and separated from interior
     * content by a >= max(60, w/16) pure-empty moat across the entire height. */
    if (allow_single_crease && w >= 160 && h >= 160) {
        int min_k = (allow_single_crease >= 2) ? 1 : 0;
        int m_first[4] = {-1, -1, -1, -1};
        int m_last[4] = {-1, -1, -1, -1};
        int n_match = 0;
        for (int side = 2; side < 4; side++) {
            int n_par = h;
            int n_perp = w;
            int moat_req = kp_max_i(60, n_perp / 16);
            if (n_perp < moat_req + 24) continue;
            int k_first = -1, k_last = -1;
            for (int k = 0; k < 8; k++) {
                int cnt = 0;
                for (int p = 0; p < n_par; p++) {
                    uint8_t v = (side == 2)
                        ? ink[(size_t)p * (size_t)w + (size_t)k]
                        : ink[(size_t)p * (size_t)w + (size_t)(w - 1 - k)];
                    cnt += (v != 0u);
                }
                if (cnt * 100 >= 98 * n_par) {
                    if (k_first < 0) k_first = k;
                    k_last = k;
                } else if (k_first >= 0) {
                    break;
                }
            }
            if (k_first >= min_k && k_first <= 3 && (k_last - k_first + 1) <= 4 && k_last + 1 + moat_req < n_perp) {
                int clean_m = 1;
                for (int k = k_last + 1; k <= k_last + moat_req && clean_m; k++) {
                    for (int p = 0; p < n_par; p++) {
                        uint8_t v = (side == 2)
                            ? ink[(size_t)p * (size_t)w + (size_t)k]
                            : ink[(size_t)p * (size_t)w + (size_t)(w - 1 - k)];
                        if (v != 0u) { clean_m = 0; break; }
                    }
                }
                if (clean_m) {
                    m_first[side] = k_first;
                    m_last[side] = k_last;
                    n_match++;
                }
            }
        }
        if (n_match == 1) {
            for (int side = 2; side < 4; side++) {
                if (m_first[side] < 0) continue;
                for (int k = m_first[side]; k <= m_last[side]; k++) {
                    for (int p = 0; p < h; p++) {
                        if (side == 2) ink[(size_t)p * (size_t)w + (size_t)k] = 0u;
                        else ink[(size_t)p * (size_t)w + (size_t)(w - 1 - k)] = 0u;
                    }
                }
            }
        }
    }

    size_t npix = (size_t)w * (size_t)h;
    uint8_t *orig = (uint8_t *)malloc(npix);
    if (!orig) return -1;
    memcpy(orig, ink, npix);
    int rc = 0;
    for (int side = 0; side < 4; side++) {
        if (kp_clear_edge_side(orig, ink, w, h, edge_px, side) != 0) {
            rc = -1;
            break;
        }
    }
    free(orig);
    return rc;
}

KP_API int strip_scanner_edge_lines_u8(
    uint8_t *ink,
    int w,
    int h,
    int edge_px
) {
    return kp_strip_scanner_edge_lines_impl(ink, w, h, edge_px, 1, 1);
}

static int kp_band_has_localized_ink(
    const uint8_t *mask, int w, int axis, int si, int ei, int other_dim, int min_local_ink
) {
    int max_gap = kp_round_half_even_d(0.012 * (double)other_dim);
    if (max_gap < 8) max_gap = 8;
    int cur_start = -1, cur_end = -1, cur_sum = 0;
    for (int o = 0; o < other_dim; o++) {
        int s = 0;
        if (axis == 0) {
            for (int r = si; r < ei; r++) s += (mask[(size_t)r * (size_t)w + (size_t)o] != 0u);
        } else {
            const uint8_t *row = mask + (size_t)o * (size_t)w;
            for (int c = si; c < ei; c++) s += (row[c] != 0u);
        }
        if (s == 0) continue;
        if (cur_start < 0) {
            cur_start = cur_end = o;
            cur_sum = s;
        } else if (o - cur_end <= max_gap) {
            cur_end = o;
            cur_sum += s;
        } else {
            if (cur_sum >= min_local_ink) return 1;
            cur_start = cur_end = o;
            cur_sum = s;
        }
    }
    return (cur_start >= 0 && cur_sum >= min_local_ink) ? 1 : 0;
}

static int kp_significant_span(
    const int *counts, int n, int min_peak, int other_dim,
    const uint8_t *mask, int mask_w, int axis,
    int *out_first, int *out_last
) {
    if (n <= 0) return 0;
    int any_dense = 0;
    for (int i = 0; i < n; i++) {
        if (counts[i] >= 2) { any_dense = 1; break; }
    }
    if (!any_dense) {
        int f = -1, l = -1;
        for (int i = 0; i < n; i++) {
            if (counts[i] >= min_peak) {
                if (f < 0) f = i;
                l = i;
            }
        }
        if (f < 0) return 0;
        *out_first = f;
        *out_last = l;
        return 1;
    }

    int max_band_w = kp_round_half_even_d(0.06 * (double)n);
    if (max_band_w < 36) max_band_w = 36;
    int min_band_ink = kp_round_half_even_d(0.018 * (double)other_dim);
    if (min_band_ink < 24) min_band_ink = 24;
    int high_peak = kp_round_half_even_d(0.025 * (double)other_dim);
    if (high_peak < 16) high_peak = 16;
    int min_core_w = kp_round_half_even_d(0.006 * (double)n);
    if (min_core_w < 6) min_core_w = 6;
    int req_core_local = kp_round_half_even_d(0.016 * (double)other_dim);
    if (req_core_local < 16) req_core_local = 16;

    int first = -1, last = -1;
    int i = 0;
    while (i < n) {
        int b_i = (counts[i] >= 2) || (i > 0 && i + 1 < n && counts[i - 1] >= 2 && counts[i + 1] >= 2);
        if (!b_i) { i++; continue; }
        int si = i;
        while (i < n) {
            int bi = (counts[i] >= 2) || (i > 0 && i + 1 < n && counts[i - 1] >= 2 && counts[i + 1] >= 2);
            if (!bi) break;
            i++;
        }
        int ei = i;
        int bw = ei - si;
        int64_t tot = 0;
        int peak = 0;
        for (int k = si; k < ei; k++) {
            tot += (int64_t)counts[k];
            if (counts[k] > peak) peak = counts[k];
        }
        int is_core = (peak >= min_peak) && (tot >= (int64_t)min_band_ink || bw >= min_core_w);
        int is_side_note = (bw <= max_band_w) && (tot >= (int64_t)min_band_ink) && ((double)tot / (double)bw >= 2.2);
        if (is_core || is_side_note) {
            if (mask && peak < high_peak) {
                int req_local = (is_side_note && !is_core) ? min_band_ink : req_core_local;
                if (!kp_band_has_localized_ink(mask, mask_w, axis, si, ei, other_dim, req_local)) continue;
            }
            if (first < 0) first = si;
            last = ei - 1;
        }
    }

    if (first < 0) {
        for (int k = 0; k < n; k++) {
            if (counts[k] >= min_peak) {
                if (first < 0) first = k;
                last = k;
            }
        }
        if (first < 0) return 0;
    }

    int max_walk = kp_round_half_even_d(0.01 * (double)n);
    if (max_walk < 8) max_walk = 8;
    for (int s = 0; s < max_walk && first > 0 && counts[first - 1] > 0; s++) first--;
    for (int s = 0; s < max_walk && last + 1 < n && counts[last + 1] > 0; s++) last++;
    *out_first = first;
    *out_last = last;
    return 1;
}

static double kp_pure_bar_frac_rect(
    const uint8_t *gray, int w, int rx0, int ry0, int rx1, int ry1, int main_is_dark
) {
    if (rx1 <= rx0 || ry1 <= ry0) return 1.0;
    int64_t tot = (int64_t)(rx1 - rx0) * (int64_t)(ry1 - ry0);
    int64_t pure = 0;
    for (int y = ry0; y < ry1; y++) {
        const uint8_t *row = gray + (size_t)y * (size_t)w;
        if (main_is_dark) {
            for (int x = rx0; x < rx1; x++) pure += (row[x] >= 224u);
        } else {
            for (int x = rx0; x < rx1; x++) pure += (row[x] <= 28u);
        }
    }
    return (double)pure / (double)tot;
}

static int kp_is_pure_bar_rect(
    const uint8_t *gray, int w, int rx0, int ry0, int rx1, int ry1, int main_is_dark
) {
    if (rx1 <= rx0 || ry1 <= ry0) return 0;
    return kp_pure_bar_frac_rect(gray, w, rx0, ry0, rx1, ry1, main_is_dark) >= 0.985;
}

/* Also recognize a thin black binder/spine bar on a white-margin page that leaves a small pure-white
 * top/bottom margin gap (e.g. >=92% solid black <=35 and >=98% bimodal <=48 or >=224, zero midtone art). */
static int kp_is_pure_binder_bar_rect(
    const uint8_t *gray, int w, int rx0, int ry0, int rx1, int ry1, int main_is_dark
) {
    if (kp_is_pure_bar_rect(gray, w, rx0, ry0, rx1, ry1, main_is_dark)) return 1;
    if (main_is_dark || rx1 <= rx0 || ry1 <= ry0) return 0;
    int64_t tot = (int64_t)(rx1 - rx0) * (int64_t)(ry1 - ry0);
    int64_t blk = 0, bimod = 0;
    for (int y = ry0; y < ry1; y++) {
        const uint8_t *row = gray + (size_t)y * (size_t)w;
        for (int x = rx0; x < rx1; x++) {
            uint8_t v = row[x];
            if (v <= 35u) blk++;
            if (v <= 48u || v >= 224u) bimod++;
        }
    }
    return (blk * 100LL >= 92LL * tot && bimod * 100LL >= 98LL * tot) ? 1 : 0;
}

static int kp_thin_bar_has_clean_margin_inside(
    const uint8_t *gray, int w, int x0, int y0, int x1, int y1, int side, int cut_pos, int main_is_dark,
    double light_req_frac, int reject_tjunc
) {
    /* A thin (<12px) opposite-polarity scanner bar MUST sit with clean page margin inside,
     * never clipping a 4-6px drawn black panel border directly enclosing interior artwork.
     * When `reject_tjunc` is set (physical-edge bars), also reject bars with >= 2 dark
     * orthogonal panel borders T-junctioning directly into the bar! */
    int depth = main_is_dark ? 6 : kp_max_i(20, kp_min_i(x1 - x0, y1 - y0) / 50);
    double req_frac = main_is_dark ? 0.85 : light_req_frac;
    int rx0 = x0, ry0 = y0, rx1 = x1, ry1 = y1;
    if (side == 0) { rx0 = (cut_pos + 1 < x1) ? (cut_pos + 1) : cut_pos; rx1 = (rx0 + depth < x1) ? (rx0 + depth) : x1; }
    else if (side == 1) { rx1 = (cut_pos - 1 > x0) ? (cut_pos - 1) : cut_pos; rx0 = (rx1 - depth > x0) ? (rx1 - depth) : x0; }
    else if (side == 2) { ry0 = (cut_pos + 1 < y1) ? (cut_pos + 1) : cut_pos; ry1 = (ry0 + depth < y1) ? (ry0 + depth) : y1; }
    else { ry1 = (cut_pos - 1 > y0) ? (cut_pos - 1) : cut_pos; ry0 = (ry1 - depth > y0) ? (ry1 - depth) : y0; }
    if (rx1 <= rx0 || ry1 <= ry0) return 0;
    if (!main_is_dark && ((side < 2 && (rx1 - rx0) < depth) || (side >= 2 && (ry1 - ry0) < depth))) return 0;
    int64_t tot = (int64_t)(rx1 - rx0) * (int64_t)(ry1 - ry0), clean = 0;
    for (int y = ry0; y < ry1; y++) {
        const uint8_t *row = gray + (size_t)y * (size_t)w;
        for (int x = rx0; x < rx1; x++) {
            clean += main_is_dark ? (row[x] <= 40u) : (row[x] >= 215u);
        }
    }
    if ((double)clean / (double)tot < req_frac) return 0;
    if (!main_is_dark && reject_tjunc) {
        int probe = kp_min_i(96, (side < 2 ? (x1 - x0) : (y1 - y0)) / 4);
        if (probe >= 24) {
            int tj_runs = 0, in_run = 0;
            if (side == 0 || side == 1) {
                int px0 = (side == 0) ? cut_pos : kp_max_i(x0, cut_pos - probe);
                int px1 = (side == 0) ? kp_min_i(x1, cut_pos + probe) : cut_pos;
                int pw = px1 - px0;
                for (int y = y0; y < y1; y++) {
                    const uint8_t *row = gray + (size_t)y * (size_t)w;
                    int dc = 0;
                    for (int x = px0; x < px1; x++) dc += (row[x] < 100u);
                    if (dc * 100 >= 75 * pw) {
                        if (!in_run) { tj_runs++; in_run = 1; }
                    } else {
                        in_run = 0;
                    }
                }
            } else {
                int py0 = (side == 2) ? cut_pos : kp_max_i(y0, cut_pos - probe);
                int py1 = (side == 2) ? kp_min_i(y1, cut_pos + probe) : cut_pos;
                int ph = py1 - py0;
                for (int x = x0; x < x1; x++) {
                    int dc = 0;
                    for (int y = py0; y < py1; y++) dc += (gray[(size_t)y * (size_t)w + (size_t)x] < 100u);
                    if (dc * 100 >= 75 * ph) {
                        if (!in_run) { tj_runs++; in_run = 1; }
                    } else {
                        in_run = 0;
                    }
                }
            }
            if (tj_runs >= 2) return 0;
        }
    }
    return 1;
}

static int kp_has_sharp_bar_edge(
    const uint8_t *gray, int w, int x0, int y0, int x1, int y1, int side, int cut_pos, int main_is_dark
) {
    /* Confirm a real scanner-bar boundary right inside `cut_pos` rather than a solid-black panel
     * with sparse white text or a white snow/sky horizon with thin contour lines.
     * Side: 0=left, 1=right, 2=top, 3=bottom (cut_pos is in full-image coordinates). */
    double f4 = 1.0, f12 = 1.0;
    if (side == 0) {
        int e4 = (cut_pos + 4 < x1) ? (cut_pos + 4) : x1;
        int e12 = (cut_pos + 12 < x1) ? (cut_pos + 12) : x1;
        f4 = kp_pure_bar_frac_rect(gray, w, cut_pos, y0, e4, y1, main_is_dark);
        f12 = kp_pure_bar_frac_rect(gray, w, cut_pos, y0, e12, y1, main_is_dark);
    } else if (side == 1) {
        int s4 = (cut_pos - 4 > x0) ? (cut_pos - 4) : x0;
        int s12 = (cut_pos - 12 > x0) ? (cut_pos - 12) : x0;
        f4 = kp_pure_bar_frac_rect(gray, w, s4, y0, cut_pos, y1, main_is_dark);
        f12 = kp_pure_bar_frac_rect(gray, w, s12, y0, cut_pos, y1, main_is_dark);
    } else if (side == 2) {
        int e4 = (cut_pos + 4 < y1) ? (cut_pos + 4) : y1;
        int e12 = (cut_pos + 12 < y1) ? (cut_pos + 12) : y1;
        f4 = kp_pure_bar_frac_rect(gray, w, x0, cut_pos, x1, e4, main_is_dark);
        f12 = kp_pure_bar_frac_rect(gray, w, x0, cut_pos, x1, e12, main_is_dark);
    } else {
        int s4 = (cut_pos - 4 > y0) ? (cut_pos - 4) : y0;
        int s12 = (cut_pos - 12 > y0) ? (cut_pos - 12) : y0;
        f4 = kp_pure_bar_frac_rect(gray, w, x0, s4, x1, cut_pos, main_is_dark);
        f12 = kp_pure_bar_frac_rect(gray, w, x0, s12, x1, cut_pos, main_is_dark);
    }
    return (f4 < 0.50 || f12 < 0.50) ? 1 : 0;
}

static int kp_aa_strip_stats(
    const uint8_t *gray, int w, int h,
    int bx0, int by0, int bx1, int by1,
    int side, int offset,
    double *p10, double *p15, double *p50, double *p85, double *p90
) {
    /* side: 0=left, 1=right, 2=top, 3=bottom. offset >= 0 goes inward; offset == -1 is 1px outside cut. */
    int32_t hh[256];
    int64_t n = 0;
    if (side == 0) {
        int x = bx0 + offset;
        if (x < 0 || x >= w || by1 <= by0) return 0;
        hist_u8_rect(gray, w, h, x, by0, x + 1, by1, hh);
        n = (int64_t)(by1 - by0);
    } else if (side == 1) {
        int x = bx1 - 1 - offset;
        if (x < 0 || x >= w || by1 <= by0) return 0;
        hist_u8_rect(gray, w, h, x, by0, x + 1, by1, hh);
        n = (int64_t)(by1 - by0);
    } else if (side == 2) {
        int y = by0 + offset;
        if (y < 0 || y >= h || bx1 <= bx0) return 0;
        hist_u8_rect(gray, w, h, bx0, y, bx1, y + 1, hh);
        n = (int64_t)(bx1 - bx0);
    } else {
        int y = by1 - 1 - offset;
        if (y < 0 || y >= h || bx1 <= bx0) return 0;
        hist_u8_rect(gray, w, h, bx0, y, bx1, y + 1, hh);
        n = (int64_t)(bx1 - bx0);
    }
    if (n <= 0) return 0;
    if (p10) *p10 = kp_hist_percentile_d(hh, 256, n, 10.0);
    if (p15) *p15 = kp_hist_percentile_d(hh, 256, n, 15.0);
    if (p50) *p50 = kp_hist_percentile_d(hh, 256, n, 50.0);
    if (p85) *p85 = kp_hist_percentile_d(hh, 256, n, 85.0);
    if (p90) *p90 = kp_hist_percentile_d(hh, 256, n, 90.0);
    return 1;
}

static int kp_peel_aa_ramp_side(
    const uint8_t *gray, int w, int h,
    int bx0, int by0, int bx1, int by1,
    int side, int outer_is_white
) {
    /* Evaluate 2px monotonic AA ramp first, then 1px monotonic AA seam, from an immutable box snapshot
     * (guarantees exact D1 horizontal & vertical mirror symmetry). */
    int span = (side < 2) ? (bx1 - bx0) : (by1 - by0);
    if (span <= 32) return 0;

    double om50 = 0.0;
    if (!kp_aa_strip_stats(gray, w, h, bx0, by0, bx1, by1, side, -1, NULL, NULL, &om50, NULL, NULL)) return 0;
    if (outer_is_white ? (om50 < 220.0) : (om50 > 48.0)) return 0;

    double p10_0, p15_0, p50_0, p85_0, p90_0;
    double p10_1, p15_1, p50_1, p85_1, p90_1;
    double p10_2, p15_2, p50_2, p85_2, p90_2;
    double p15_3, p50_3, p85_3;
    if (!kp_aa_strip_stats(gray, w, h, bx0, by0, bx1, by1, side, 0, &p10_0, &p15_0, &p50_0, &p85_0, &p90_0)) return 0;
    if (!kp_aa_strip_stats(gray, w, h, bx0, by0, bx1, by1, side, 1, &p10_1, &p15_1, &p50_1, &p85_1, &p90_1)) return 0;

    /* Test 3px monotonic AA ramp (handles gamma-lifted 2-3px Lanczos/bicubic seams) */
    if (span > 36
        && kp_aa_strip_stats(gray, w, h, bx0, by0, bx1, by1, side, 2, &p10_2, &p15_2, &p50_2, &p85_2, &p90_2)
        && kp_aa_strip_stats(gray, w, h, bx0, by0, bx1, by1, side, 3, NULL, &p15_3, &p50_3, &p85_3, NULL)) {
        if (outer_is_white) {
            int c0_mid = (p10_0 >= 80.0 && p90_0 <= 252.0 && (p90_0 - p10_0) <= 60.0);
            int c1_mid = (p10_1 >= 80.0 && p90_1 <= 250.0 && (p90_1 - p10_1) <= 60.0);
            int c2_mid = (p10_2 >= 80.0 && p90_2 <= 245.0 && (p90_2 - p10_2) <= 60.0);
            int settled = (p85_3 <= 48.0);
            int mono = (om50 >= p50_0 + 4.0 && p50_0 >= p50_1 + 10.0 && p50_1 >= p50_2 + 10.0 && p50_2 >= p50_3 + 10.0 && (om50 - p50_3) >= 120.0);
            if (c0_mid && c1_mid && c2_mid && settled && mono) return 3;
        } else {
            int c0_mid = (p10_0 >= 3.0 && p90_0 <= 200.0 && (p90_0 - p10_0) <= 60.0);
            int c1_mid = (p10_1 >= 5.0 && p90_1 <= 200.0 && (p90_1 - p10_1) <= 60.0);
            int c2_mid = (p10_2 >= 10.0 && p90_2 <= 215.0 && (p90_2 - p10_2) <= 60.0);
            int settled = (p15_3 >= 220.0);
            int mono = (om50 + 4.0 <= p50_0 && p50_0 + 10.0 <= p50_1 && p50_1 + 10.0 <= p50_2 && p50_2 + 10.0 <= p50_3 && (p50_3 - om50) >= 120.0);
            if (c0_mid && c1_mid && c2_mid && settled && mono) return 3;
        }
    }

    /* Test 2px strictly monotonic transition ramp: col[-1] -> col[0] -> col[1] -> col[2] */
    if (span > 34
        && kp_aa_strip_stats(gray, w, h, bx0, by0, bx1, by1, side, 2, NULL, &p15_2, &p50_2, &p85_2, NULL)) {
        if (outer_is_white) {
            int c0_mid = (p10_0 >= 80.0 && p90_0 <= 252.0 && (p90_0 - p10_0) <= 60.0);
            int c1_mid = (p10_1 >= 80.0 && p90_1 <= 248.0 && (p90_1 - p10_1) <= 60.0);
            int settled = (p85_2 <= 48.0);
            int mono = (om50 >= p50_0 + 5.0 && p50_0 >= p50_1 + 12.0 && p50_1 >= p50_2 + 12.0 && (om50 - p50_2) >= 120.0);
            if (c0_mid && c1_mid && settled && mono) return 2;
        } else {
            int c0_mid = (p10_0 >= 3.0 && p90_0 <= 200.0 && (p90_0 - p10_0) <= 60.0);
            int c1_mid = (p10_1 >= 8.0 && p90_1 <= 200.0 && (p90_1 - p10_1) <= 60.0);
            int settled = (p15_2 >= 220.0);
            int mono = (om50 + 5.0 <= p50_0 && p50_0 + 12.0 <= p50_1 && p50_1 + 12.0 <= p50_2 && (p50_2 - om50) >= 120.0);
            if (c0_mid && c1_mid && settled && mono) return 2;
        }
    }

    /* Test 1px monotonic transition seam: col[-1] -> col[0] -> col[1] */
    int is_aa1 = 0;
    if (outer_is_white) {
        is_aa1 = (p10_0 >= 80.0 && p90_0 <= 245.0 && (p90_0 - p10_0) <= 60.0
                  && p85_1 <= 48.0
                  && om50 > p50_0 + 15.0 && p50_0 > p50_1 + 15.0);
    } else {
        is_aa1 = (p10_0 >= 10.0 && p90_0 <= 200.0 && (p90_0 - p10_0) <= 60.0
                  && p15_1 >= 220.0
                  && om50 + 15.0 < p50_0 && p50_0 + 15.0 < p50_1);
    }
    if (!is_aa1) return 0;

    /* Guard against peeling a drawn 1px silver/gray decorative frame around a dark panel:
     * if perpendicular edge(s) share the same mid-gray border luma, preserve all 4 sides of the frame. */
    if (outer_is_white && p50_0 >= 135.0 && p50_0 <= 215.0) {
        int p_side_a = (side < 2) ? 2 : 0;
        int p_side_b = (side < 2) ? 3 : 1;
        double pa50 = 0.0, pb50 = 0.0;
        int has_a = kp_aa_strip_stats(gray, w, h, bx0, by0, bx1, by1, p_side_a, 0, NULL, NULL, &pa50, NULL, NULL);
        int has_b = kp_aa_strip_stats(gray, w, h, bx0, by0, bx1, by1, p_side_b, 0, NULL, NULL, &pb50, NULL, NULL);
        double da = pa50 - p50_0; if (da < 0.0) da = -da;
        double db = pb50 - p50_0; if (db < 0.0) db = -db;
        if ((has_a && pa50 >= 135.0 && pa50 <= 215.0 && da <= 25.0)
            || (has_b && pb50 >= 135.0 && pb50 <= 215.0 && db <= 25.0)) {
            return 0;
        }
    }
    return 1;
}

static int kp_trim_single_side_pure_margin(const uint8_t *gray, int w, int h, int *out_box4) {
    /* Even on full-bleed mixed-border pages (e.g. dark starfields bleeding on 3 sides with a pure
     * white/black binding margin on the 4th side), trim any clean uniform pure-white (>=245, <=22% dim)
     * or thin pure-black (<=15, <=10% dim) binding margin strip (>=12px wide, >=99.8% pure per line
     * AND <20 crisp ink pixels total) with exact D1 symmetry. Capping black at 10% ensures thick
     * dark-sky / night-ground full-bleed art (>=13%) is never trimmed while thin black binding bars are. */
    int sx0 = 0, sy0 = 0, sx1 = w, sy1 = h;
    int min_k = kp_max_i(6, kp_round_half_even_d(0.010 * (double)kp_min_i(w, h)));
    for (int pol = 0; pol < 2; pol++) {
        int is_w = (pol == 0);
        double frac_lim = is_w ? 0.22 : 0.10;
        int max_mx = kp_round_half_even_d(frac_lim * (double)w);
        int max_my = kp_round_half_even_d(frac_lim * (double)h);
        if (sx0 == 0) {
            int k = 0, ink_sum = 0;
            while (k < max_mx) {
                int okc = 0, ik = 0;
                for (int y = 0; y < h; y++) {
                    uint8_t v = gray[(size_t)y * (size_t)w + (size_t)k];
                    okc += is_w ? (v >= 245u) : (v <= 15u);
                    ik += is_w ? (v < 140u) : (v > 115u);
                }
                if (okc * 1000 >= 998 * h && ink_sum + ik < 20) { ink_sum += ik; k++; }
                else break;
            }
            if (k >= min_k && k < max_mx) sx0 = k;
        }
        if (sx1 == w) {
            int k = 0, ink_sum = 0;
            while (k < max_mx) {
                int okc = 0, ik = 0;
                for (int y = 0; y < h; y++) {
                    uint8_t v = gray[(size_t)y * (size_t)w + (size_t)(w - 1 - k)];
                    okc += is_w ? (v >= 245u) : (v <= 15u);
                    ik += is_w ? (v < 140u) : (v > 115u);
                }
                if (okc * 1000 >= 998 * h && ink_sum + ik < 20) { ink_sum += ik; k++; }
                else break;
            }
            if (k >= min_k && k < max_mx) sx1 = w - k;
        }
        if (sy0 == 0) {
            int k = 0, ink_sum = 0;
            while (k < max_my) {
                int okc = 0, ik = 0;
                const uint8_t *row = gray + (size_t)k * (size_t)w;
                for (int x = 0; x < w; x++) {
                    okc += is_w ? (row[x] >= 245u) : (row[x] <= 15u);
                    ik += is_w ? (row[x] < 140u) : (row[x] > 115u);
                }
                if (okc * 1000 >= 998 * w && ink_sum + ik < 20) { ink_sum += ik; k++; }
                else break;
            }
            if (k >= min_k && k < max_my) sy0 = k;
        }
        if (sy1 == h) {
            int k = 0, ink_sum = 0;
            while (k < max_my) {
                int okc = 0, ik = 0;
                const uint8_t *row = gray + (size_t)(h - 1 - k) * (size_t)w;
                for (int x = 0; x < w; x++) {
                    okc += is_w ? (row[x] >= 245u) : (row[x] <= 15u);
                    ik += is_w ? (row[x] < 140u) : (row[x] > 115u);
                }
                if (okc * 1000 >= 998 * w && ink_sum + ik < 20) { ink_sum += ik; k++; }
                else break;
            }
            if (k >= min_k && k < max_my) sy1 = h - k;
        }
    }
    if ((sx0 > 0 || sy0 > 0 || sx1 < w || sy1 < h)
        && (double)(sx1 - sx0) >= 0.40 * (double)w
        && (double)(sy1 - sy0) >= 0.40 * (double)h) {
        out_box4[0] = sx0; out_box4[1] = sy0; out_box4[2] = sx1; out_box4[3] = sy1;
        return 1;
    }
    return 0;
}

static int kp_trim_margins_box_work(
    const uint8_t *gray,
    int w,
    int h,
    float power,
    int pad,
    const kp_photometry_t *ph_in,
    int *out_box4
) {
    if (w < 16 || h < 16) return 0;
    double td = 255.0 - 16.0 * (double)power;
    if (td < 1.0) td = 1.0;
    if (td > 254.0) td = 254.0;
    int t_white = (int)td;

    kp_photometry_t ph = *ph_in;
    if (ph.substrate_kind == KP_SUBSTRATE_FLAT) return 0;

    int32_t hist[256];
    /* Sample border median consistently with kp_analyze_photometry_u8 (inset=1, or inset_med when
     * a thin black scanner rim was recovered as LIGHT) so 1px black scan edges never corrupt thr! */
    double b_med = ph.rim_recovered ? (double)ph.inset_med : (double)ph.outer_med;
    int main_is_dark = (ph.substrate_kind == KP_SUBSTRATE_DARK);
    int main_is_gray = (ph.substrate_kind == KP_SUBSTRATE_GRAY);

    size_t npix = (size_t)w * (size_t)h;
    uint8_t *mask = NULL;
    int thr = 0;
    int gray_tol = 0;

    if (main_is_dark) {
        /* Refuse high-variance mixed full-bleed dark+sky borders (prevents chopping full-bleed art
         * even when dark sky covers >50% of perimeter so b_med == 0, while still allowing dark pages
         * with a uniform 1-side opposite white flatbed scan bar!). */
        int iqr_lim = kp_max_i(28, (ph.dyn_range * 22) / 100);
        if (b_med >= 40.0 && ph.outer_iqr > iqr_lim) return 0;
        if (ph.outer_iqr > iqr_lim) {
            int high_iqr_sides = 0;
            int32_t sh[256];
            int bands[4][4] = {
                {0, 1, w, kp_min_i(h, 5)},
                {0, kp_max_i(0, h - 5), w, h - 1},
                {1, 0, kp_min_i(w, 5), h},
                {kp_max_i(0, w - 5), 0, w - 1, h}
            };
            for (int s = 0; s < 4; s++) {
                int bx0 = bands[s][0], by0 = bands[s][1], bx1 = bands[s][2], by1 = bands[s][3];
                if (bx1 <= bx0 || by1 <= by0) continue;
                hist_u8_rect(gray, w, h, bx0, by0, bx1, by1, sh);
                int64_t stot = (int64_t)(bx1 - bx0) * (int64_t)(by1 - by0);
                double sp25 = kp_hist_percentile_d(sh, 256, stot, 25.0);
                double sp75 = kp_hist_percentile_d(sh, 256, stot, 75.0);
                if ((sp75 - sp25) > (double)iqr_lim) high_iqr_sides++;
            }
            if (high_iqr_sides >= 2) {
                return kp_trim_single_side_pure_margin(gray, w, h, out_box4);
            }
        }
        double b_p98 = b_med;
        if (w >= 32 && h >= 32) {
            int min_d = (w < h) ? w : h;
            int m_in = min_d / 40;
            if (m_in < 8) m_in = 8;
            if (m_in > 28) m_in = 28;
            int64_t rin_tot = kp_border_ring_hist(gray, w, h, m_in, 1, hist);
            int rin_med = kp_round_half_even_d(kp_hist_percentile_d(hist, 256, rin_tot, 50.0));
            if ((rin_med - ph.l_ink) * 100 >= 48 * kp_max_i(1, ph.dyn_range)) {
                int dark_cut = ph.l_ink + kp_max_i(18, (ph.dyn_range * 16) / 100);
                int64_t dark_px = 0;
                for (size_t i = 0; i < npix; i++) dark_px += ((int)gray[i] < dark_cut);
                if (((double)dark_px / (double)npix) < 0.20) return 0;
            }
            kp_border_ring_hist(gray, w, h, 0, 4, hist);
        } else {
            kp_border_ring_hist(gray, w, h, 0, 1, hist);
        }
        int dark_hi = kp_min_i(255, kp_max_i(80, ph.otsu_thr));
        int64_t dark_ring_n = 0;
        for (int v = 0; v < dark_hi; v++) dark_ring_n += (int64_t)hist[v];
        if (dark_ring_n > 0) b_p98 = kp_hist_percentile_d(hist, dark_hi, dark_ring_n, 98.0);
        int rel_pad = kp_max_i(16, (ph.dyn_range * 8) / 100);
        int a = kp_round_half_even_d(b_med) + kp_max_i(18, rel_pad);
        int b = kp_round_half_even_d(b_p98) + rel_pad;
        thr = (a > b) ? a : b;
        int min_thr = kp_max_i(24, ph.l_ink + 18);
        int max_thr = kp_max_i(68, ph.l_ink + (ph.dyn_range * 30) / 100);
        if (max_thr > ph.otsu_thr) max_thr = kp_max_i(min_thr, ph.otsu_thr);
        if (thr < min_thr) thr = min_thr;
        if (thr > max_thr) thr = max_thr;
    } else if (main_is_gray) {
        if (ph.outer_iqr > kp_max_i(14, (ph.dyn_range * 12) / 100)) return 0;
        gray_tol = kp_max_i(12, kp_min_i(22, ph.outer_iqr + (ph.dyn_range * 7) / 100));
    } else {
        /* Relational minimum border brightness guard: refuse mid-dark full-bleed mixed borders
         * (while still trimming any clean single-side pure white/black binding margin)! */
        if ((b_med - (double)ph.l_ink) < 0.65 * (double)ph.dyn_range) {
            return kp_trim_single_side_pure_margin(gray, w, h, out_box4);
        }
        int t_rel = ph.l_ink + kp_round_half_even_d(((double)t_white / 255.0) * (double)ph.dyn_range);
        int b_m = kp_round_half_even_d(b_med) - kp_max_i(16, (ph.dyn_range * 7) / 100);
        int b_min = ph.l_ink + (ph.dyn_range * 45) / 100;
        if (b_m < b_min) b_m = b_min;
        thr = (t_rel < b_m) ? t_rel : b_m;
        /* Textured cream/yellowed paper margins (e.g. vintage scans with luma 200..245 grain):
         * require multi-side paper uniformity AND symmetric grain tails (never a 1-sided pastel sky/gradient),
         * with a gentle offset below b4_p10 so delicate pencil art is preserved. */
        if (w >= 64 && h >= 64) {
            int32_t bh4[256];
            int64_t b4_tot = kp_border_ring_hist(gray, w, h, 0, 4, bh4);
            if (b4_tot > 0) {
                int dark_ref = ph.l_ink + (ph.dyn_range * 55) / 100;
                int64_t b4_dark = 0;
                for (int v = 0; v < dark_ref; v++) b4_dark += (int64_t)bh4[v];
                double b4_p10 = kp_hist_percentile_d(bh4, 256, b4_tot, 10.0);
                double b4_p50 = kp_hist_percentile_d(bh4, 256, b4_tot, 50.0);
                double b4_p90 = kp_hist_percentile_d(bh4, 256, b4_tot, 90.0);
                int grain_sym = ((b4_p90 - b4_p50) >= 0.25 * (b4_p50 - b4_p10));
                if (grain_sym && ((double)b4_dark / (double)b4_tot) < 0.03
                    && b4_p10 >= (double)(ph.l_ink + (ph.dyn_range * 68) / 100)
                    && b4_p50 >= (double)(ph.l_ink + (ph.dyn_range * 72) / 100)
                    && b4_p50 <= 246.0
                    && (b4_p90 - b4_p10) <= 48.0 && (b4_p50 - b4_p10) >= 6.0) {
                    int32_t sh4[256];
                    int sides_ok = 1;
                    int n_cream_sides = 0;
                    double min_sp10 = 256.0, max_sp10 = -1.0;
                    double min_sp50 = 256.0, max_sp50 = -1.0;
                    int rects[4][4] = {
                        {0, 0, w, 4},
                        {0, h - 4, w, h},
                        {0, 0, 4, h},
                        {w - 4, 0, w, h}
                    };
                    for (int s = 0; s < 4; s++) {
                        int64_t stot = (int64_t)(rects[s][2] - rects[s][0]) * (int64_t)(rects[s][3] - rects[s][1]);
                        hist_u8_rect(gray, w, h, rects[s][0], rects[s][1], rects[s][2], rects[s][3], sh4);
                        int64_t sdark = 0;
                        for (int v = 0; v < dark_ref; v++) sdark += (int64_t)sh4[v];
                        if (((double)sdark / (double)stot) >= 0.03) { sides_ok = 0; break; }
                        double sp10 = kp_hist_percentile_d(sh4, 256, stot, 10.0);
                        double sp50 = kp_hist_percentile_d(sh4, 256, stot, 50.0);
                        double sp90 = kp_hist_percentile_d(sh4, 256, stot, 90.0);
                        if ((sp90 - sp50) < 0.25 * (sp50 - sp10)) { sides_ok = 0; break; }
                        if (sp10 <= 238.0) n_cream_sides++;
                        if (sp10 < min_sp10) min_sp10 = sp10;
                        if (sp10 > max_sp10) max_sp10 = sp10;
                        if (sp50 < min_sp50) min_sp50 = sp50;
                        if (sp50 > max_sp50) max_sp50 = sp50;
                    }
                    if (sides_ok && n_cream_sides >= 3
                        && min_sp10 >= (double)(ph.l_ink + (ph.dyn_range * 68) / 100)
                        && (max_sp50 - min_sp50) <= 10.0 && (max_sp10 - min_sp10) <= 12.0) {
                        int delta = kp_round_half_even_d(0.50 * (b4_p50 - b4_p10));
                        if (delta < 5) delta = 5;
                        if (delta > 10) delta = 10;
                        int b_grain = kp_round_half_even_d(b4_p10) - delta;
                        int b_floor = ph.l_ink + (ph.dyn_range * 54) / 100;
                        if (b_grain < b_floor) b_grain = b_floor;
                        if (b_grain < thr) thr = b_grain;
                    }
                }
            }
        }
    }

    mask = (uint8_t *)calloc(npix, 1u);
    int *row_counts = (int *)malloc((size_t)h * sizeof(int));
    int *col_counts = (int *)malloc((size_t)w * sizeof(int));
    if (!mask || !row_counts || !col_counts) {
        free(mask); free(row_counts); free(col_counts);
        return -1;
    }

    if (main_is_dark) {
        for (size_t i = 0; i < npix; i++) mask[i] = ((int)gray[i] > thr) ? 1u : 0u;
    } else if (main_is_gray) {
        int b_m_i = kp_round_half_even_d(b_med);
        for (size_t i = 0; i < npix; i++) mask[i] = (kp_abs_i((int)gray[i] - b_m_i) > gray_tol) ? 1u : 0u;
    } else {
        for (size_t i = 0; i < npix; i++) mask[i] = ((int)gray[i] < thr) ? 1u : 0u;
    }

    if (kp_strip_scanner_edge_lines_impl(mask, w, h, 0, (!main_is_dark && !main_is_gray), main_is_dark ? 2 : 1) != 0) {
        free(mask); free(row_counts); free(col_counts);
        return -1;
    }
    /* Strip completely detached 1-3px full-width running-header/footer divider hairlines floating in
     * the outer <= 6% page margin (backed by >= 12px of 100% zero-ink white across the entire page width). */
    if (!main_is_dark && !main_is_gray && w >= 200 && h >= 200) {
        int max_m = (h * 6) / 100;
        /* Top margin running hairline */
        int first_r = -1;
        for (int y = 0; y < max_m; y++) {
            const uint8_t *row = mask + (size_t)y * (size_t)w;
            int cnt = 0;
            for (int x = 0; x < w; x++) cnt += (row[x] != 0u);
            if (cnt > 0) { first_r = y; break; }
        }
        if (first_r >= 10 && first_r + 16 < h) {
            int run_e = first_r;
            while (run_e < h && (run_e - first_r) <= 4) {
                const uint8_t *row = mask + (size_t)run_e * (size_t)w;
                int cnt = 0;
                for (int x = 0; x < w; x++) cnt += (row[x] != 0u);
                if (cnt == 0) break;
                run_e++;
            }
            int run_h = run_e - first_r;
            if (run_h >= 1 && run_h <= 3) {
                int rule_ok = 1;
                for (int y = first_r; y < run_e; y++) {
                    const uint8_t *row = mask + (size_t)y * (size_t)w;
                    int cnt = 0;
                    for (int x = 0; x < w; x++) cnt += (row[x] != 0u);
                    if (cnt * 100 < 80 * w) { rule_ok = 0; break; }
                }
                int moat_ok = rule_ok;
                for (int y = run_e; y < run_e + 12 && moat_ok; y++) {
                    const uint8_t *row = mask + (size_t)y * (size_t)w;
                    for (int x = 0; x < w; x++) if (row[x]) { moat_ok = 0; break; }
                }
                if (moat_ok) {
                    for (int y = first_r; y < run_e; y++) memset(mask + (size_t)y * (size_t)w, 0, (size_t)w);
                }
            }
        }
        /* Bottom margin running hairline (exact vertical mirror) */
        int last_r = -1;
        for (int y = h - 1; y >= h - max_m; y--) {
            const uint8_t *row = mask + (size_t)y * (size_t)w;
            int cnt = 0;
            for (int x = 0; x < w; x++) cnt += (row[x] != 0u);
            if (cnt > 0) { last_r = y; break; }
        }
        if (last_r >= 0 && (h - 1 - last_r) >= 10 && last_r - 16 >= 0) {
            int run_s = last_r;
            while (run_s >= 0 && (last_r - run_s) <= 4) {
                const uint8_t *row = mask + (size_t)run_s * (size_t)w;
                int cnt = 0;
                for (int x = 0; x < w; x++) cnt += (row[x] != 0u);
                if (cnt == 0) break;
                run_s--;
            }
            int run_h = last_r - run_s;
            if (run_h >= 1 && run_h <= 3) {
                int rule_ok = 1;
                for (int y = run_s + 1; y <= last_r; y++) {
                    const uint8_t *row = mask + (size_t)y * (size_t)w;
                    int cnt = 0;
                    for (int x = 0; x < w; x++) cnt += (row[x] != 0u);
                    if (cnt * 100 < 80 * w) { rule_ok = 0; break; }
                }
                int moat_ok = rule_ok;
                for (int y = run_s; y > run_s - 12 && moat_ok; y--) {
                    const uint8_t *row = mask + (size_t)y * (size_t)w;
                    for (int x = 0; x < w; x++) if (row[x]) { moat_ok = 0; break; }
                }
                if (moat_ok) {
                    for (int y = run_s + 1; y <= last_r; y++) memset(mask + (size_t)y * (size_t)w, 0, (size_t)w);
                }
            }
        }
    }
    /* Peel confirmed thin dark flatbed scanner rims on LIGHT pages (both 4-sided rim_recovered AND
     * asymmetric 2-3-sided scanner shadows backed by clean white paper!) directly from `mask`,
     * and track peeled bounds so margin_pad NEVER steps back into a stripped scanner rim! */
    int peel_t = 0, peel_b = 0, peel_l = 0, peel_r = 0;
    if (!main_is_dark && !main_is_gray && w >= 64 && h >= 64
        && (ph.rim_recovered || ph.rim_px[0] > 0 || ph.rim_px[1] > 0 || ph.rim_px[2] > 0 || ph.rim_px[3] > 0)) {
        peel_t = kp_clamp_i(ph.rim_px[0], 0, h / 4);
        peel_b = kp_clamp_i(ph.rim_px[1], 0, h / 4);
        peel_l = kp_clamp_i(ph.rim_px[2], 0, w / 4);
        peel_r = kp_clamp_i(ph.rim_px[3], 0, w / 4);
        for (int y = 0; y < peel_t; y++) memset(mask + (size_t)y * (size_t)w, 0, (size_t)w);
        for (int y = h - peel_b; y < h; y++) memset(mask + (size_t)y * (size_t)w, 0, (size_t)w);
        for (int y = 0; y < h; y++) {
            uint8_t *r = mask + (size_t)y * (size_t)w;
            for (int x = 0; x < peel_l; x++) r[x] = 0u;
            for (int x = w - peel_r; x < w; x++) r[x] = 0u;
        }
    }
    int trim_box[4] = {0, 0, 0, 0};
    int prc = box_project_u8(mask, NULL, w, h, 0, 0, w, h, row_counts, col_counts, NULL, NULL, trim_box);
    if (prc <= 0) {
        free(mask); free(row_counts); free(col_counts);
        return (prc < 0) ? -1 : 0;
    }

    int min_c = (h / 200 > 2) ? (h / 200) : 2;
    int min_r = (w / 200 > 2) ? (w / 200) : 2;
    int xs0 = 0, xs1 = 0, ys0 = 0, ys1 = 0;
    int ok_x = kp_significant_span(col_counts, w, min_c, h, mask, w, 1, &xs0, &xs1);
    int ok_y = kp_significant_span(row_counts, h, min_r, w, mask, w, 0, &ys0, &ys1);
    if (!ok_x || !ok_y) {
        free(mask); free(row_counts); free(col_counts);
        return 0;
    }

    int max_dim = (w > h) ? w : h;
    int pad_c = (pad > max_dim) ? max_dim : pad;
    int min_x = peel_l, max_x = w - peel_r;
    int min_y = peel_t, max_y = h - peel_b;
    int x0 = (xs0 - pad_c > min_x) ? (xs0 - pad_c) : min_x;
    int x1 = (xs1 + 1 + pad_c < max_x) ? (xs1 + 1 + pad_c) : max_x;
    int y0 = (ys0 - pad_c > min_y) ? (ys0 - pad_c) : min_y;
    int y1 = (ys1 + 1 + pad_c < max_y) ? (ys1 + 1 + pad_c) : max_y;

    /* Never pad opposite-polarity pure margin pixels onto a full-bleed edge (at least one
     * side reaches the physical page edge). Evaluate all 4 sides from an immutable snapshot
     * `(bx0, by0, bx1, by1)` so left/right and top/bottom peels preserve exact D1 mirror symmetry. */
    if (!main_is_gray && pad_c > 0 && (x0 == 0 || x1 == w || y0 == 0 || y1 == h)) {
        int bx0 = x0, by0 = y0, bx1 = x1, by1 = y1;
        int nx0 = x0, ny0 = y0, nx1 = x1, ny1 = y1;
        int opp_pol = main_is_dark ? 0 : 1;
        int outer_is_white = main_is_dark ? 0 : 1;
        int side_dark_thr = main_is_dark ? 220 : 48;
        int span_x = xs1 - xs0 + 1;
        int span_y = ys1 - ys0 + 1;

        if (bx0 < xs0 && span_x >= 10
            && kp_pure_bar_frac_rect(gray, w, bx0, by0, xs0, by1, opp_pol) >= 0.85) {
            int64_t ok = 0, tot = (int64_t)(by1 - by0) * 8;
            for (int y = by0; y < by1; y++) {
                const uint8_t *r = gray + (size_t)y * (size_t)w;
                for (int x = xs0 + 1; x < xs0 + 9; x++) ok += main_is_dark ? (r[x] >= (uint8_t)side_dark_thr) : (r[x] <= (uint8_t)side_dark_thr);
            }
            if ((double)ok / (double)tot >= 0.70) {
                nx0 = xs0 + kp_peel_aa_ramp_side(gray, w, h, xs0, ys0, xs1 + 1, ys1 + 1, 0, outer_is_white);
            }
        }
        if (bx1 > xs1 + 1 && span_x >= 10
            && kp_pure_bar_frac_rect(gray, w, xs1 + 1, by0, bx1, by1, opp_pol) >= 0.85) {
            int64_t ok = 0, tot = (int64_t)(by1 - by0) * 8;
            for (int y = by0; y < by1; y++) {
                const uint8_t *r = gray + (size_t)y * (size_t)w;
                for (int x = xs1 - 8; x < xs1; x++) ok += main_is_dark ? (r[x] >= (uint8_t)side_dark_thr) : (r[x] <= (uint8_t)side_dark_thr);
            }
            if ((double)ok / (double)tot >= 0.70) {
                nx1 = (xs1 + 1) - kp_peel_aa_ramp_side(gray, w, h, xs0, ys0, xs1 + 1, ys1 + 1, 1, outer_is_white);
            }
        }
        if (by0 < ys0 && span_y >= 10
            && kp_pure_bar_frac_rect(gray, w, bx0, by0, bx1, ys0, opp_pol) >= 0.85) {
            int64_t ok = 0, tot = (int64_t)(bx1 - bx0) * 8;
            for (int y = ys0 + 1; y < ys0 + 9; y++) {
                const uint8_t *r = gray + (size_t)y * (size_t)w;
                for (int x = bx0; x < bx1; x++) ok += main_is_dark ? (r[x] >= (uint8_t)side_dark_thr) : (r[x] <= (uint8_t)side_dark_thr);
            }
            if ((double)ok / (double)tot >= 0.70) {
                ny0 = ys0 + kp_peel_aa_ramp_side(gray, w, h, xs0, ys0, xs1 + 1, ys1 + 1, 2, outer_is_white);
            }
        }
        if (by1 > ys1 + 1 && span_y >= 10
            && kp_pure_bar_frac_rect(gray, w, bx0, ys1 + 1, bx1, by1, opp_pol) >= 0.85) {
            int64_t ok = 0, tot = (int64_t)(bx1 - bx0) * 8;
            for (int y = ys1 - 8; y < ys1; y++) {
                const uint8_t *r = gray + (size_t)y * (size_t)w;
                for (int x = bx0; x < bx1; x++) ok += main_is_dark ? (r[x] >= (uint8_t)side_dark_thr) : (r[x] <= (uint8_t)side_dark_thr);
            }
            if ((double)ok / (double)tot >= 0.70) {
                ny1 = (ys1 + 1) - kp_peel_aa_ramp_side(gray, w, h, xs0, ys0, xs1 + 1, ys1 + 1, 3, outer_is_white);
            }
        }
        if (nx1 > nx0) { x0 = nx0; x1 = nx1; }
        if (ny1 > ny0) { y0 = ny0; y1 = ny1; }
    }

    /* Opposite-polarity scanner bar trim (e.g. clean white flatbed bar on dark bleed) */
    int sw = x1 - x0;
    int sh = y1 - y0;
    if (!main_is_gray && sw >= 64 && sh >= 64) {
        double edge_meds[4];
        int32_t eh[256];
        hist_u8_rect(gray, w, h, x0, y0, x0 + 4, y1, eh);
        edge_meds[0] = kp_hist_percentile_d(eh, 256, (int64_t)4 * (int64_t)sh, 50.0);
        hist_u8_rect(gray, w, h, x1 - 4, y0, x1, y1, eh);
        edge_meds[1] = kp_hist_percentile_d(eh, 256, (int64_t)4 * (int64_t)sh, 50.0);
        hist_u8_rect(gray, w, h, x0, y0, x1, y0 + 4, eh);
        edge_meds[2] = kp_hist_percentile_d(eh, 256, (int64_t)4 * (int64_t)sw, 50.0);
        hist_u8_rect(gray, w, h, x0, y1 - 4, x1, y1, eh);
        edge_meds[3] = kp_hist_percentile_d(eh, 256, (int64_t)4 * (int64_t)sw, 50.0);

        int trig[4];
        int any_trig = 0;
        for (int s = 0; s < 4; s++) {
            trig[s] = main_is_dark ? (edge_meds[s] >= 200.0) : (edge_meds[s] < 35.0);
            if (trig[s]) any_trig = 1;
        }
        if (any_trig) {
            int opp_thr;
            if (main_is_dark) {
                double opp_med = -1.0;
                for (int s = 0; s < 4; s++) if (trig[s] && edge_meds[s] > opp_med) opp_med = edge_meds[s];
                int om = kp_round_half_even_d(opp_med) - 24;
                int cap_w = (t_white < 224) ? t_white : 224;
                opp_thr = kp_clamp_i(om, 160, cap_w);
            } else {
                double opp_med = 256.0;
                for (int s = 0; s < 4; s++) if (trig[s] && edge_meds[s] < opp_med) opp_med = edge_meds[s];
                int om = kp_round_half_even_d(opp_med) + 20;
                if (om < 48) om = 48;
                if (om > 68) om = 68;
                opp_thr = om;
            }
            /* Reuse `mask` buffer for opp_u8 (sw * sh <= npix) */
            for (int y = 0; y < sh; y++) {
                const uint8_t *srow = gray + (size_t)(y0 + y) * (size_t)w + (size_t)x0;
                uint8_t *drow = mask + (size_t)y * (size_t)sw;
                if (main_is_dark) {
                    for (int x = 0; x < sw; x++) drow[x] = (srow[x] < (uint8_t)opp_thr) ? 1u : 0u;
                } else {
                    for (int x = 0; x < sw; x++) drow[x] = (srow[x] > (uint8_t)opp_thr) ? 1u : 0u;
                }
            }
            /* On opp_u8 NEVER strip detached creases or 4-sided frames (dark panels can be 150px wide!). */
            if (kp_strip_scanner_edge_lines_impl(mask, sw, sh, 0, 0, 0) == 0) {
                int ot[4] = {0, 0, 0, 0};
                if (box_project_u8(mask, NULL, sw, sh, 0, 0, sw, sh, row_counts, col_counts, NULL, NULL, ot) > 0) {
                    int nx0 = x0, ny0 = y0, nx1 = x1, ny1 = y1;
                    int min_bx = 4;
                    int max_bx = kp_round_half_even_d(0.22 * (double)sw);
                    int min_by = 4;
                    int max_by = kp_round_half_even_d(0.22 * (double)sh);
                    int allow_thin_binder = (!main_is_dark);
                    int thin_nx0 = x0, thin_nx1 = x1, thin_ny0 = y0, thin_ny1 = y1;
                    int thin_inset[4] = {0, 0, 0, 0};
                    int n_thin_bar_sides = 0;
                    int n_thin_cand = 0;

                    if (trig[0] || trig[1]) {
                        int ox0 = 0, ox1 = 0;
                        int mpx = (sh / 200 > 2) ? (sh / 200) : 2;
                        if (kp_significant_span(col_counts, sw, mpx, sh, mask, sw, 1, &ox0, &ox1)) {
                            int bar_max_non = (sh * 15) / 100;
                            if (allow_thin_binder && y0 < 6 && y1 > h - 6) {
                                if (trig[0] && ox0 < min_bx) {
                                    int k = 0;
                                    while (k < 12 && k < sw && col_counts[k] <= bar_max_non) k++;
                                    if (k >= min_bx && k < 12 && col_counts[k] > bar_max_non) ox0 = k;
                                }
                                if (trig[1] && (sw - (ox1 + 1)) < min_bx) {
                                    int k = 0;
                                    while (k < 12 && k < sw && col_counts[sw - 1 - k] <= bar_max_non) k++;
                                    if (k >= min_bx && k < 12 && col_counts[sw - 1 - k] > bar_max_non) ox1 = sw - 1 - k;
                                }
                            }
                            if (trig[0] && ox0 >= min_bx && ox0 <= max_bx) {
                                int cut_x = x0 + ox0;
                                int is_thin_bar = (ox0 < 12 && allow_thin_binder
                                    && kp_is_pure_binder_bar_rect(gray, w, x0, y0, cut_x, y1, main_is_dark));
                                if (is_thin_bar) n_thin_bar_sides++;
                                int at_edge = (x0 < 6);
                                int sp_x1 = (cut_x - x0 >= 4) ? (cut_x - 1) : cut_x;
                                int inset_spine_edge = (!at_edge && x0 >= 40 && x1 > w - 6 && y0 == 0 && y1 == h
                                    && kp_pure_bar_frac_rect(gray, w, x0, 0, sp_x1, kp_min_i(16, h), 0) >= 0.85
                                    && kp_pure_bar_frac_rect(gray, w, x0, kp_max_i(0, h - 16), sp_x1, h, 0) >= 0.85);
                                int inset_spine_det = (!at_edge && !inset_spine_edge && x0 >= 40 && y0 < 6 && y1 > h - 6
                                    && kp_thin_bar_has_clean_margin_inside(gray, w, x0, y0, x1, y1, 0, cut_x, main_is_dark, 0.96, 1));
                                int is_thin_binder = (is_thin_bar && y0 < 6 && y1 > h - 6
                                    && (inset_spine_det
                                        || ((at_edge || inset_spine_edge)
                                            && kp_thin_bar_has_clean_margin_inside(
                                                gray, w, x0, y0, x1, y1, 0, cut_x, main_is_dark,
                                                at_edge ? 0.94 : 0.84, at_edge ? 1 : 0))));
                                int thin_ok = (ox0 >= 12) || is_thin_binder
                                    || (x0 == 0 && main_is_dark && kp_thin_bar_has_clean_margin_inside(gray, w, x0, y0, x1, y1, 0, cut_x, main_is_dark, 0.85, 0));
                                int bar_ok = is_thin_binder ? 1 : kp_is_pure_bar_rect(gray, w, x0, y0, cut_x, y1, main_is_dark);
                                if (thin_ok && bar_ok
                                    && kp_has_sharp_bar_edge(gray, w, x0, y0, x1, y1, 0, cut_x, main_is_dark)) {
                                    if (is_thin_binder) { thin_nx0 = cut_x; thin_inset[0] = !at_edge; n_thin_cand++; }
                                    else nx0 = cut_x;
                                }
                            }
                            if (trig[1]) {
                                int r_bar = sw - (ox1 + 1);
                                if (r_bar >= min_bx && r_bar <= max_bx) {
                                    int cut_x = x0 + ox1 + 1;
                                    int is_thin_bar = (r_bar < 12 && allow_thin_binder
                                        && kp_is_pure_binder_bar_rect(gray, w, cut_x, y0, x1, y1, main_is_dark));
                                    if (is_thin_bar) n_thin_bar_sides++;
                                    int at_edge = (x1 > w - 6);
                                    int sp_x0 = (x1 - cut_x >= 4) ? (cut_x + 1) : cut_x;
                                    int inset_spine_edge = (!at_edge && (w - x1) >= 40 && x0 < 6 && y0 == 0 && y1 == h
                                        && kp_pure_bar_frac_rect(gray, w, sp_x0, 0, x1, kp_min_i(16, h), 0) >= 0.85
                                        && kp_pure_bar_frac_rect(gray, w, sp_x0, kp_max_i(0, h - 16), x1, h, 0) >= 0.85);
                                    int inset_spine_det = (!at_edge && !inset_spine_edge && (w - x1) >= 40 && y0 < 6 && y1 > h - 6
                                        && kp_thin_bar_has_clean_margin_inside(gray, w, x0, y0, x1, y1, 1, cut_x, main_is_dark, 0.96, 1));
                                    int is_thin_binder = (is_thin_bar && y0 < 6 && y1 > h - 6
                                        && (inset_spine_det
                                            || ((at_edge || inset_spine_edge)
                                                && kp_thin_bar_has_clean_margin_inside(
                                                    gray, w, x0, y0, x1, y1, 1, cut_x, main_is_dark,
                                                    at_edge ? 0.94 : 0.84, at_edge ? 1 : 0))));
                                    int thin_ok = (r_bar >= 12) || is_thin_binder
                                        || (x1 == w && main_is_dark && kp_thin_bar_has_clean_margin_inside(gray, w, x0, y0, x1, y1, 1, cut_x, main_is_dark, 0.85, 0));
                                    int bar_ok = is_thin_binder ? 1 : kp_is_pure_bar_rect(gray, w, cut_x, y0, x1, y1, main_is_dark);
                                    if (thin_ok && bar_ok
                                        && kp_has_sharp_bar_edge(gray, w, x0, y0, x1, y1, 1, cut_x, main_is_dark)) {
                                        if (is_thin_binder) { thin_nx1 = cut_x; thin_inset[1] = !at_edge; n_thin_cand++; }
                                        else nx1 = cut_x;
                                    }
                                }
                            }
                        }
                    }
                    if (trig[2] || trig[3]) {
                        int oy0 = 0, oy1 = 0;
                        int mpy = (sw / 200 > 2) ? (sw / 200) : 2;
                        if (kp_significant_span(row_counts, sh, mpy, sw, mask, sw, 0, &oy0, &oy1)) {
                            int bar_max_non = (sw * 15) / 100;
                            if (allow_thin_binder && x0 < 6 && x1 > w - 6) {
                                if (trig[2] && oy0 < min_by) {
                                    int k = 0;
                                    while (k < 12 && k < sh && row_counts[k] <= bar_max_non) k++;
                                    if (k >= min_by && k < 12 && row_counts[k] > bar_max_non) oy0 = k;
                                }
                                if (trig[3] && (sh - (oy1 + 1)) < min_by) {
                                    int k = 0;
                                    while (k < 12 && k < sh && row_counts[sh - 1 - k] <= bar_max_non) k++;
                                    if (k >= min_by && k < 12 && row_counts[sh - 1 - k] > bar_max_non) oy1 = sh - 1 - k;
                                }
                            }
                            if (trig[2] && oy0 >= min_by && oy0 <= max_by) {
                                int cut_y = y0 + oy0;
                                int is_thin_bar = (oy0 < 12 && allow_thin_binder
                                    && kp_is_pure_binder_bar_rect(gray, w, x0, y0, x1, cut_y, main_is_dark));
                                if (is_thin_bar) n_thin_bar_sides++;
                                /* Top/bottom thin bars are ONLY ever trimmed when flush at physical edge (y0 < 6)! */
                                int is_thin_binder = (is_thin_bar && y0 < 6 && x0 < 6 && x1 > w - 6
                                    && kp_thin_bar_has_clean_margin_inside(gray, w, x0, y0, x1, y1, 2, cut_y, main_is_dark, 0.94, 1));
                                int thin_ok = (oy0 >= 12) || is_thin_binder
                                    || (y0 == 0 && main_is_dark && kp_thin_bar_has_clean_margin_inside(gray, w, x0, y0, x1, y1, 2, cut_y, main_is_dark, 0.85, 0));
                                int bar_ok = is_thin_binder ? 1 : kp_is_pure_bar_rect(gray, w, x0, y0, x1, cut_y, main_is_dark);
                                if (thin_ok && bar_ok
                                    && kp_has_sharp_bar_edge(gray, w, x0, y0, x1, y1, 2, cut_y, main_is_dark)) {
                                    if (is_thin_binder) { thin_ny0 = cut_y; n_thin_cand++; }
                                    else ny0 = cut_y;
                                }
                            }
                            if (trig[3]) {
                                int b_bar = sh - (oy1 + 1);
                                if (b_bar >= min_by && b_bar <= max_by) {
                                    int cut_y = y0 + oy1 + 1;
                                    int is_thin_bar = (b_bar < 12 && allow_thin_binder
                                        && kp_is_pure_binder_bar_rect(gray, w, x0, cut_y, x1, y1, main_is_dark));
                                    if (is_thin_bar) n_thin_bar_sides++;
                                    int is_thin_binder = (is_thin_bar && y1 > h - 6 && x0 < 6 && x1 > w - 6
                                        && kp_thin_bar_has_clean_margin_inside(gray, w, x0, y0, x1, y1, 3, cut_y, main_is_dark, 0.94, 1));
                                    int thin_ok = (b_bar >= 12) || is_thin_binder
                                        || (y1 == h && main_is_dark && kp_thin_bar_has_clean_margin_inside(gray, w, x0, y0, x1, y1, 3, cut_y, main_is_dark, 0.85, 0));
                                    int bar_ok = is_thin_binder ? 1 : kp_is_pure_bar_rect(gray, w, x0, cut_y, x1, y1, main_is_dark);
                                    if (thin_ok && bar_ok
                                        && kp_has_sharp_bar_edge(gray, w, x0, y0, x1, y1, 3, cut_y, main_is_dark)) {
                                        if (is_thin_binder) { thin_ny1 = cut_y; n_thin_cand++; }
                                        else ny1 = cut_y;
                                    }
                                }
                            }
                        }
                    }
                    /* Count total thin-bar sides BEFORE clean-margin filtering: NEVER trim 3/4-sided drawn frames,
                     * and NEVER trim inset vertical spine bars unless EXACTLY 1 side has a thin bar! */
                    if (n_thin_cand > 0 && n_thin_bar_sides <= 2) {
                        if (thin_nx0 > nx0 && (!thin_inset[0] || n_thin_bar_sides == 1)) nx0 = thin_nx0;
                        if (thin_nx1 < nx1 && (!thin_inset[1] || n_thin_bar_sides == 1)) nx1 = thin_nx1;
                        if (thin_ny0 > ny0) ny0 = thin_ny0;
                        if (thin_ny1 < ny1) ny1 = thin_ny1;
                    }
                    /* Peel up to 2px of uniform monotonic anti-aliased transition ramp left at an opposite-polarity trim cut
                     * using an immutable snapshot `(ax0, ay0, ax1, ay1)` for exact D1 horizontal/vertical symmetry. */
                    int ax0 = nx0, ay0 = ny0, ax1 = nx1, ay1 = ny1;
                    int opp_outer_white = main_is_dark ? 1 : 0;
                    int pl = (ax0 > x0) ? kp_peel_aa_ramp_side(gray, w, h, ax0, ay0, ax1, ay1, 0, opp_outer_white) : 0;
                    int pr = (ax1 < x1) ? kp_peel_aa_ramp_side(gray, w, h, ax0, ay0, ax1, ay1, 1, opp_outer_white) : 0;
                    int pt = (ay0 > y0) ? kp_peel_aa_ramp_side(gray, w, h, ax0, ay0, ax1, ay1, 2, opp_outer_white) : 0;
                    int pb = (ay1 < y1) ? kp_peel_aa_ramp_side(gray, w, h, ax0, ay0, ax1, ay1, 3, opp_outer_white) : 0;
                    if (ax1 - ax0 - pl - pr > 16) { nx0 = ax0 + pl; nx1 = ax1 - pr; }
                    if (ay1 - ay0 - pt - pb > 16) { ny0 = ay0 + pt; ny1 = ay1 - pb; }
                    x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
                }
            }
        }
    }

    free(mask);
    free(row_counts);
    free(col_counts);

    if ((double)(x1 - x0) < (double)w * 0.40 || (double)(y1 - y0) < (double)h * 0.40) return 0;
    if (x0 == 0 && y0 == 0 && x1 == w && y1 == h) return 0;
    out_box4[0] = x0;
    out_box4[1] = y0;
    out_box4[2] = x1;
    out_box4[3] = y1;
    return 1;
}

KP_API int trim_margins_box_u8(
    const uint8_t *gray,
    int w,
    int h,
    float power,
    int pad,
    int *out_box4
) {
    if (!gray || !out_box4 || !valid_dims(w, h) || !kp_is_finite_f(power) || pad < 0) return -1;
    out_box4[0] = 0; out_box4[1] = 0; out_box4[2] = w; out_box4[3] = h;
    if (w < 16 || h < 16) return 0;

    kp_photometry_t ph;
    if (kp_analyze_photometry_u8(gray, w, h, &ph) != 0) return -1;
    if (ph.substrate_kind == KP_SUBSTRATE_FLAT) return 0;

    /* Photometric canonicalization for exact affine + Lambertian margin-trim & opposite-bar invariance
     * (zero-copy fast path on already-clean digital scans!). */
    if (ph.plane_valid || ph.needs_lut) {
        uint8_t *canon = (uint8_t *)malloc((size_t)w * (size_t)h);
        if (!canon) return -1;
        int crc = kp_canonicalize_photometry_u8(gray, w, h, &ph, canon);
        if (crc == 1) {
            kp_photometry_t ph_c;
            int rc_sub = -1;
            if (kp_analyze_photometry_u8(canon, w, h, &ph_c) == 0) {
                rc_sub = kp_trim_margins_box_work(canon, w, h, power, pad, &ph_c, out_box4);
            }
            free(canon);
            return rc_sub;
        }
        free(canon);
        if (crc < 0) return -1;
    }
    return kp_trim_margins_box_work(gray, w, h, power, pad, &ph, out_box4);
}
