#include "kp_internal.h"

/*
 * Single-pass row-major projection & tight bbox trim over [x0, y0, x1, y1).
 * Replaces 6 separate NumPy reductions (any/sum axis 0/1) with one L1-friendly linear scan.
 */
#if KP_AVX2_DISPATCH
static KP_TARGET_AVX2 void box_project_flush_u8_to_i32_avx2(const uint8_t *acc, int *dst, int bw) {
    int c = 0;
    for (; c <= bw - 8; c += 8) {
        __m128i b8 = _mm_loadl_epi64((const __m128i *)(acc + c));
        __m256i i8 = _mm256_cvtepu8_epi32(b8);
        __m256i cur = _mm256_loadu_si256((const __m256i *)(dst + c));
        _mm256_storeu_si256((__m256i *)(dst + c), _mm256_add_epi32(cur, i8));
    }
    for (; c < bw; c++) dst[c] += (int)acc[c];
}

static KP_TARGET_AVX2 int box_project_u8_avx2(
    const uint8_t *content_mask,
    const uint8_t *dark_mask,
    int img_w,
    int x0,
    int y0,
    int bw,
    int bh,
    int do_dark,
    int *row_sums,
    int *col_sums,
    int *dark_row_sums,
    int *dark_col_sums,
    int *out_ty0,
    int *out_ty1
) {
    uint8_t stack_c[2048];
    uint8_t stack_d[2048];
    uint8_t *acc_c = (bw <= 2048) ? stack_c : (uint8_t *)malloc((size_t)bw);
    uint8_t *acc_d = (!do_dark) ? NULL : ((bw <= 2048) ? stack_d : (uint8_t *)malloc((size_t)bw));
    if (!acc_c || (do_dark && !acc_d)) {
        if (acc_c && acc_c != stack_c) free(acc_c);
        if (acc_d && acc_d != stack_d) free(acc_d);
        return -1;
    }

    size_t sw = (size_t)img_w;
    __m256i vzero = _mm256_setzero_si256();
    __m256i vones = _mm256_set1_epi8(1);
    int ty0 = -1, ty1 = -1;

    for (int r0 = 0; r0 < bh; r0 += 255) {
        int r_end = r0 + 255;
        if (r_end > bh) r_end = bh;
        memset(acc_c, 0, (size_t)bw);
        if (do_dark) memset(acc_d, 0, (size_t)bw);

        if (do_dark) {
            for (int r = r0; r < r_end; r++) {
                const uint8_t *crow = content_mask + (size_t)(y0 + r) * sw + (size_t)x0;
                const uint8_t *drow = dark_mask    + (size_t)(y0 + r) * sw + (size_t)x0;
                __m256i vrsum = _mm256_setzero_si256();
                __m256i vdsum = _mm256_setzero_si256();
                int c = 0;
                for (; c <= bw - 32; c += 32) {
                    __m256i vc = _mm256_loadu_si256((const __m256i *)(crow + c));
                    __m256i vd = _mm256_loadu_si256((const __m256i *)(drow + c));
                    __m256i vcnz = _mm256_andnot_si256(_mm256_cmpeq_epi8(vc, vzero), vones);
                    __m256i vdnz = _mm256_andnot_si256(_mm256_cmpeq_epi8(vd, vzero), vones);
                    __m256i vac = _mm256_loadu_si256((const __m256i *)(acc_c + c));
                    __m256i vad = _mm256_loadu_si256((const __m256i *)(acc_d + c));
                    _mm256_storeu_si256((__m256i *)(acc_c + c), _mm256_add_epi8(vac, vcnz));
                    _mm256_storeu_si256((__m256i *)(acc_d + c), _mm256_add_epi8(vad, vdnz));
                    vrsum = _mm256_add_epi64(vrsum, _mm256_sad_epu8(vcnz, vzero));
                    vdsum = _mm256_add_epi64(vdsum, _mm256_sad_epu8(vdnz, vzero));
                }
                __m128i sr = _mm_add_epi64(_mm256_castsi256_si128(vrsum), _mm256_extracti128_si256(vrsum, 1));
                __m128i sd = _mm_add_epi64(_mm256_castsi256_si128(vdsum), _mm256_extracti128_si256(vdsum, 1));
                int rsum = (int)(_mm_cvtsi128_si64(sr) + _mm_cvtsi128_si64(_mm_srli_si128(sr, 8)));
                int dsum = (int)(_mm_cvtsi128_si64(sd) + _mm_cvtsi128_si64(_mm_srli_si128(sd, 8)));
                for (; c < bw; c++) {
                    uint8_t cv = (uint8_t)(crow[c] != 0);
                    uint8_t dv = (uint8_t)(drow[c] != 0);
                    rsum += (int)cv;
                    dsum += (int)dv;
                    acc_c[c] = (uint8_t)(acc_c[c] + cv);
                    acc_d[c] = (uint8_t)(acc_d[c] + dv);
                }
                row_sums[r] = rsum;
                dark_row_sums[r] = dsum;
                if (rsum > 0) {
                    if (ty0 < 0) ty0 = r;
                    ty1 = r;
                }
            }
            box_project_flush_u8_to_i32_avx2(acc_c, col_sums, bw);
            box_project_flush_u8_to_i32_avx2(acc_d, dark_col_sums, bw);
        } else {
            for (int r = r0; r < r_end; r++) {
                const uint8_t *crow = content_mask + (size_t)(y0 + r) * sw + (size_t)x0;
                __m256i vrsum = _mm256_setzero_si256();
                int c = 0;
                for (; c <= bw - 32; c += 32) {
                    __m256i vc = _mm256_loadu_si256((const __m256i *)(crow + c));
                    __m256i vcnz = _mm256_andnot_si256(_mm256_cmpeq_epi8(vc, vzero), vones);
                    __m256i vac = _mm256_loadu_si256((const __m256i *)(acc_c + c));
                    _mm256_storeu_si256((__m256i *)(acc_c + c), _mm256_add_epi8(vac, vcnz));
                    vrsum = _mm256_add_epi64(vrsum, _mm256_sad_epu8(vcnz, vzero));
                }
                __m128i sr = _mm_add_epi64(_mm256_castsi256_si128(vrsum), _mm256_extracti128_si256(vrsum, 1));
                int rsum = (int)(_mm_cvtsi128_si64(sr) + _mm_cvtsi128_si64(_mm_srli_si128(sr, 8)));
                for (; c < bw; c++) {
                    uint8_t cv = (uint8_t)(crow[c] != 0);
                    rsum += (int)cv;
                    acc_c[c] = (uint8_t)(acc_c[c] + cv);
                }
                row_sums[r] = rsum;
                if (rsum > 0) {
                    if (ty0 < 0) ty0 = r;
                    ty1 = r;
                }
            }
            box_project_flush_u8_to_i32_avx2(acc_c, col_sums, bw);
        }
    }

    if (acc_c != stack_c) free(acc_c);
    if (acc_d && acc_d != stack_d) free(acc_d);
    *out_ty0 = ty0;
    *out_ty1 = ty1;
    return 0;
}
#endif

#if KP_SIMD128_DISPATCH
static void box_project_flush_u8_to_i32_simd128(const uint8_t *acc, int *dst, int bw) {
    int c = 0;
    for (; c <= bw - 8; c += 8) kp_v_flush_u8x8_to_i32(acc + c, dst + c);
    for (; c < bw; c++) dst[c] += (int)acc[c];
}

static int box_project_u8_simd128(
    const uint8_t *content_mask, const uint8_t *dark_mask,
    int img_w, int x0, int y0, int bw, int bh, int do_dark,
    int *row_sums, int *col_sums, int *dark_row_sums, int *dark_col_sums,
    int *out_ty0, int *out_ty1
) {
    uint8_t stack_c[2048], stack_d[2048];
    uint8_t *acc_c = (bw <= 2048) ? stack_c : (uint8_t *)malloc((size_t)bw);
    uint8_t *acc_d = (!do_dark) ? NULL : ((bw <= 2048) ? stack_d : (uint8_t *)malloc((size_t)bw));
    if (!acc_c || (do_dark && !acc_d)) {
        if (acc_c && acc_c != stack_c) free(acc_c);
        if (acc_d && acc_d != stack_d) free(acc_d);
        return -1;
    }
    size_t sw = (size_t)img_w;
    kp_v128_u8 vzero = kp_v_splat_u8(0);
    kp_v128_u8 vones = kp_v_splat_u8(1);
    int ty0 = -1, ty1 = -1;
    for (int r0 = 0; r0 < bh; r0 += 255) {
        int r_end = (r0 + 255 < bh) ? (r0 + 255) : bh;
        memset(acc_c, 0, (size_t)bw);
        if (do_dark) memset(acc_d, 0, (size_t)bw);
        for (int r = r0; r < r_end; r++) {
            const uint8_t *crow = content_mask + (size_t)(y0 + r) * sw + (size_t)x0;
            const uint8_t *drow = do_dark ? (dark_mask + (size_t)(y0 + r) * sw + (size_t)x0) : NULL;
            kp_v128_i32 vrsum = kp_v_splat_i32(0), vdsum = kp_v_splat_i32(0);
            int c = 0;
            for (; c <= bw - 16; c += 16) {
                kp_v128_u8 vcnz = kp_v_nz_u8(kp_v_load_u8(crow + c), vzero, vones);
                kp_v_store_u8(acc_c + c, kp_v_add_u8(kp_v_load_u8(acc_c + c), vcnz));
                vrsum = kp_v_acc_u8_to_i32(vrsum, vcnz);
                if (do_dark) {
                    kp_v128_u8 vdnz = kp_v_nz_u8(kp_v_load_u8(drow + c), vzero, vones);
                    kp_v_store_u8(acc_d + c, kp_v_add_u8(kp_v_load_u8(acc_d + c), vdnz));
                    vdsum = kp_v_acc_u8_to_i32(vdsum, vdnz);
                }
            }
            int rsum = kp_v_hsum_i32(vrsum);
            int dsum = do_dark ? kp_v_hsum_i32(vdsum) : 0;
            for (; c < bw; c++) {
                uint8_t cv = (uint8_t)(crow[c] != 0);
                rsum += (int)cv;
                acc_c[c] = (uint8_t)(acc_c[c] + cv);
                if (do_dark) {
                    uint8_t dv = (uint8_t)(drow[c] != 0);
                    dsum += (int)dv;
                    acc_d[c] = (uint8_t)(acc_d[c] + dv);
                }
            }
            row_sums[r] = rsum;
            if (do_dark) dark_row_sums[r] = dsum;
            if (rsum > 0) { if (ty0 < 0) ty0 = r; ty1 = r; }
        }
        box_project_flush_u8_to_i32_simd128(acc_c, col_sums, bw);
        if (do_dark) box_project_flush_u8_to_i32_simd128(acc_d, dark_col_sums, bw);
    }
    if (acc_c != stack_c) free(acc_c);
    if (acc_d && acc_d != stack_d) free(acc_d);
    *out_ty0 = ty0; *out_ty1 = ty1;
    return 0;
}
#endif

KP_API int box_project_u8(
    const uint8_t *content_mask,
    const uint8_t *dark_mask,
    int img_w,
    int img_h,
    int x0,
    int y0,
    int x1,
    int y1,
    int *row_sums,
    int *col_sums,
    int *dark_row_sums,
    int *dark_col_sums,
    int *out_trim
) {
    if (!content_mask || !row_sums || !col_sums || !out_trim) return -1;
    if (!valid_dims(img_w, img_h)) return -1;
    if (x0 < 0 || y0 < 0 || x1 > img_w || y1 > img_h || x1 <= x0 || y1 <= y0) return -1;

    int bw = x1 - x0;
    int bh = y1 - y0;
    size_t sw = (size_t)img_w;

    memset(col_sums, 0, (size_t)bw * sizeof(int));
    int do_dark = (dark_mask != NULL && dark_row_sums != NULL && dark_col_sums != NULL);
    if (do_dark) {
        memset(dark_col_sums, 0, (size_t)bw * sizeof(int));
    }

    int ty0 = -1, ty1 = -1;
#if KP_AVX2_DISPATCH
    if (bw >= 32 && kp_has_avx2()) {
        if (box_project_u8_avx2(
                content_mask, dark_mask, img_w, x0, y0, bw, bh, do_dark,
                row_sums, col_sums, dark_row_sums, dark_col_sums, &ty0, &ty1
            ) == 0) {
            goto done_project;
        }
        memset(col_sums, 0, (size_t)bw * sizeof(int));
        if (do_dark) memset(dark_col_sums, 0, (size_t)bw * sizeof(int));
    }
#elif KP_SIMD128_DISPATCH
    if (bw >= 16) {
        if (box_project_u8_simd128(
                content_mask, dark_mask, img_w, x0, y0, bw, bh, do_dark,
                row_sums, col_sums, dark_row_sums, dark_col_sums, &ty0, &ty1
            ) == 0) {
            goto done_project;
        }
        memset(col_sums, 0, (size_t)bw * sizeof(int));
        if (do_dark) memset(dark_col_sums, 0, (size_t)bw * sizeof(int));
    }
#endif
    if (do_dark) {
        for (int r = 0; r < bh; r++) {
            const uint8_t *crow = content_mask + (size_t)(y0 + r) * sw + (size_t)x0;
            const uint8_t *drow = dark_mask    + (size_t)(y0 + r) * sw + (size_t)x0;
            int rsum = 0;
            int dsum = 0;
            for (int c = 0; c < bw; c++) {
                int cv = (crow[c] != 0);
                int dv = (drow[c] != 0);
                rsum += cv;
                dsum += dv;
                col_sums[c] += cv;
                dark_col_sums[c] += dv;
            }
            row_sums[r] = rsum;
            dark_row_sums[r] = dsum;
            if (rsum > 0) {
                if (ty0 < 0) ty0 = r;
                ty1 = r;
            }
        }
    } else {
        for (int r = 0; r < bh; r++) {
            const uint8_t *crow = content_mask + (size_t)(y0 + r) * sw + (size_t)x0;
            int rsum = 0;
            for (int c = 0; c < bw; c++) {
                int cv = (crow[c] != 0);
                rsum += cv;
                col_sums[c] += cv;
            }
            row_sums[r] = rsum;
            if (rsum > 0) {
                if (ty0 < 0) ty0 = r;
                ty1 = r;
            }
        }
    }

#if KP_AVX2_DISPATCH || KP_SIMD128_DISPATCH
done_project:
#endif
    if (ty0 < 0) {
        out_trim[0] = out_trim[1] = out_trim[2] = out_trim[3] = 0;
        return 0;
    }

    int tx0 = 0;
    while (tx0 < bw && col_sums[tx0] == 0) tx0++;
    int tx1 = bw - 1;
    while (tx1 > tx0 && col_sums[tx1] == 0) tx1--;

    out_trim[0] = x0 + tx0;
    out_trim[1] = y0 + ty0;
    out_trim[2] = x0 + tx1 + 1;
    out_trim[3] = y0 + ty1 + 1;
    return 1;
}

/*
 * Fast 8-connected component bounding-box extractor.
 * Writes [minx, miny, maxx_incl, maxy_incl] into out_boxes. Returns count or -1 on error.
 */
KP_API int cc_find_bboxes(
    const uint8_t *mask,
    int w,
    int h,
    int min_side,
    int min_area,
    int *out_boxes,
    int max_boxes
) {
    if (!mask || !out_boxes || !valid_dims(w, h) || max_boxes <= 0) return -1;
    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t n = sw * sh;
    if (n > SIZE_MAX / sizeof(int)) return -1;

    uint8_t *seen = (uint8_t *)calloc(n, 1);
    int *stack = (int *)malloc(n * sizeof(int));
    if (!seen || !stack) {
        free(seen);
        free(stack);
        return -1;
    }

    int count = 0;
    for (int sy = 0; sy < h; sy++) {
        size_t row = (size_t)sy * sw;
        for (int sx = 0; sx < w; sx++) {
            size_t start = row + (size_t)sx;
            if (!mask[start] || seen[start]) continue;

            int top = 0;
            stack[top++] = (int)start;
            seen[start] = 1;
            int mnx = sx, mxx = sx, mny = sy, mxy = sy;

            while (top > 0) {
                int p = stack[--top];
                int py = p / w;
                int px = p - py * w;
                if (px < mnx) mnx = px;
                if (px > mxx) mxx = px;
                if (py < mny) mny = py;
                if (py > mxy) mxy = py;

                int y0 = (py > 0) ? py - 1 : 0;
                int y1 = (py + 1 < h) ? py + 1 : h - 1;
                int x0 = (px > 0) ? px - 1 : 0;
                int x1 = (px + 1 < w) ? px + 1 : w - 1;
                for (int ny = y0; ny <= y1; ny++) {
                    size_t nrow = (size_t)ny * sw;
                    for (int nx = x0; nx <= x1; nx++) {
                        size_t q = nrow + (size_t)nx;
                        if (mask[q] && !seen[q]) {
                            seen[q] = 1;
                            stack[top++] = (int)q;
                        }
                    }
                }
            }

            int bw = mxx - mnx + 1;
            int bh = mxy - mny + 1;
            int mside = (bw < bh) ? bw : bh;
            if (mside >= min_side && (long long)bw * (long long)bh >= (long long)min_area) {
                if (count < max_boxes) {
                    out_boxes[count * 4 + 0] = mnx;
                    out_boxes[count * 4 + 1] = mny;
                    out_boxes[count * 4 + 2] = mxx;
                    out_boxes[count * 4 + 3] = mxy;
                    count++;
                }
            }
        }
    }

    free(seen);
    free(stack);
    return count;
}

/*
 * Downsample sub-box [x0, y0, x1, y1) by integer `step` (block-OR) in C and extract 8-CC bboxes
 * directly in full-page half-open coordinates [bx0, by0, bx1, by1).
 */
KP_API int cc_find_bboxes_subbox_ds(
    const uint8_t *mask,
    int img_w,
    int img_h,
    int x0,
    int y0,
    int x1,
    int y1,
    int step,
    int min_side_ds,
    int min_area_ds,
    int *out_boxes,
    int max_boxes
) {
    if (!mask || !out_boxes || !valid_dims(img_w, img_h) || step <= 0 || step > 64 || max_boxes <= 0) {
        return -1;
    }
    if (x0 < 0 || y0 < 0 || x1 > img_w || y1 > img_h || x1 <= x0 || y1 <= y0) {
        return -1;
    }
    int bw = x1 - x0;
    int bh = y1 - y0;
    int sw_ds = (bw + step - 1) / step;
    int sh_ds = (bh + step - 1) / step;
    if (!valid_dims(sw_ds, sh_ds)) return -1;

    size_t ds_n = (size_t)sw_ds * (size_t)sh_ds;
    uint8_t *ds = (uint8_t *)calloc(ds_n, 1);
    if (!ds) return -1;

    size_t stride = (size_t)img_w;
    for (int r = 0; r < bh; r++) {
        const uint8_t *src = mask + (size_t)(y0 + r) * stride + (size_t)x0;
        uint8_t *dst = ds + (size_t)(r / step) * (size_t)sw_ds;
        for (int c = 0; c < bw; c++) {
            if (src[c]) {
                dst[c / step] = 1;
            }
        }
    }

    int n_found = cc_find_bboxes(ds, sw_ds, sh_ds, min_side_ds, min_area_ds, out_boxes, max_boxes);
    free(ds);
    if (n_found < 0) return -1;

    for (int k = 0; k < n_found; k++) {
        int mnx = out_boxes[k * 4 + 0];
        int mny = out_boxes[k * 4 + 1];
        int mxx = out_boxes[k * 4 + 2];
        int mxy = out_boxes[k * 4 + 3];
        int bx0 = x0 + mnx * step;
        int by0 = y0 + mny * step;
        int bx1 = x0 + (mxx + 1) * step;
        int by1 = y0 + (mxy + 1) * step;
        if (bx1 > x1) bx1 = x1;
        if (by1 > y1) by1 = y1;
        out_boxes[k * 4 + 0] = bx0;
        out_boxes[k * 4 + 1] = by0;
        out_boxes[k * 4 + 2] = bx1;
        out_boxes[k * 4 + 3] = by1;
    }
    return n_found;
}

/*
 * Fast 2-pass scanline run-based Union-Find 8-connected component labeling.
 * Eliminates per-pixel integer division (`p / w`), preserves exact canonical top-to-bottom
 * left-to-right 1-based component numbering, and handles arbitrary high-count 300-DPI halftones.
 */
static int kp_ccl_find(int *parent, int x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

static void kp_ccl_union(int *parent, int a, int b) {
    int ra = kp_ccl_find(parent, a);
    int rb = kp_ccl_find(parent, b);
    if (ra < rb) {
        parent[rb] = ra;
    } else if (rb < ra) {
        parent[ra] = rb;
    }
}

KP_API int cc_label_u8(
    const uint8_t *mask,
    int w,
    int h,
    int32_t *out_labels,
    int *out_bboxes,
    int max_bboxes
) {
    if (!mask || !out_labels || !valid_dims(w, h) || max_bboxes < 0) return -1;
    if (max_bboxes > 0 && !out_bboxes) return -1;

    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t n = sw * sh;
    if (n > SIZE_MAX / sizeof(int32_t)) return -1;

    memset(out_labels, 0, n * sizeof(int32_t));

    /* Pass 0: count exact horizontal foreground runs so allocation is tight (zero realloc in WASM). */
    size_t n_runs = 0;
    for (int y = 0; y < h; y++) {
        const uint8_t *row = mask + (size_t)y * sw;
        int x = 0;
        while (x < w) {
            if (!row[x]) {
                x++;
                continue;
            }
            n_runs++;
            x++;
            while (x < w && row[x]) x++;
        }
    }
    if (n_runs == 0) return 0;
    if (n_runs > (size_t)INT_MAX || n_runs > SIZE_MAX / (5u * sizeof(int))) return -1;

    int *run_y = (int *)malloc(n_runs * sizeof(int));
    int *run_x0 = (int *)malloc(n_runs * sizeof(int));
    int *run_x1 = (int *)malloc(n_runs * sizeof(int));
    int *parent = (int *)malloc(n_runs * sizeof(int));
    int *canon = (int *)malloc(n_runs * sizeof(int));
    if (!run_y || !run_x0 || !run_x1 || !parent || !canon) {
        free(run_y); free(run_x0); free(run_x1); free(parent); free(canon);
        return -1;
    }

    /* Pass 1: extract runs and sweep-merge against previous row for exact 8-connectivity. */
    int r_idx = 0;
    int prev_start = 0;
    int prev_end = 0;
    for (int y = 0; y < h; y++) {
        const uint8_t *row = mask + (size_t)y * sw;
        int cur_start = r_idx;
        int p = prev_start;
        int x = 0;
        while (x < w) {
            if (!row[x]) {
                x++;
                continue;
            }
            int x0 = x;
            x++;
            while (x < w && row[x]) x++;
            int x1 = x;

            int cur = r_idx++;
            run_y[cur] = y;
            run_x0[cur] = x0;
            run_x1[cur] = x1;
            parent[cur] = cur;

            /* Advance previous-row pointer past runs ending strictly before x0 - 1. */
            while (p < prev_end && run_x1[p] < x0) p++;
            int q = p;
            /* 8-connected overlap: [px0, px1) touches [x0, x1) iff px0 <= x1 and px1 >= x0. */
            while (q < prev_end && run_x0[q] <= x1) {
                kp_ccl_union(parent, cur, q);
                q++;
            }
            /* Back up one run in case the last overlapping prev run also touches the next cur run. */
            if (q > p) p = q - 1;
        }
        prev_start = cur_start;
        prev_end = r_idx;
    }

    /* Flatten roots, assign sequential 1-based canonical IDs, and accumulate tight bounding boxes. */
    int total_cc = 0;
    for (int i = 0; i < r_idx; i++) {
        int rt = kp_ccl_find(parent, i);
        parent[i] = rt;
        if (rt == i) {
            total_cc++;
            canon[i] = total_cc;
            if (total_cc <= max_bboxes) {
                size_t bi = (size_t)(total_cc - 1) * 5u;
                out_bboxes[bi + 0u] = run_x0[i];
                out_bboxes[bi + 1u] = run_y[i];
                out_bboxes[bi + 2u] = run_x1[i];
                out_bboxes[bi + 3u] = run_y[i] + 1;
                out_bboxes[bi + 4u] = run_x1[i] - run_x0[i];
            }
        } else {
            int lbl = canon[rt];
            canon[i] = lbl;
            if (lbl <= max_bboxes) {
                size_t bi = (size_t)(lbl - 1) * 5u;
                if (run_x0[i] < out_bboxes[bi + 0u]) out_bboxes[bi + 0u] = run_x0[i];
                if (run_y[i] < out_bboxes[bi + 1u]) out_bboxes[bi + 1u] = run_y[i];
                if (run_x1[i] > out_bboxes[bi + 2u]) out_bboxes[bi + 2u] = run_x1[i];
                if (run_y[i] + 1 > out_bboxes[bi + 3u]) out_bboxes[bi + 3u] = run_y[i] + 1;
                out_bboxes[bi + 4u] += (run_x1[i] - run_x0[i]);
            }
        }
    }

    /* Pass 2: paint sequential run segments into out_labels (pure linear writes). */
    for (int i = 0; i < r_idx; i++) {
        int32_t lbl = (int32_t)canon[i];
        int32_t *dst = out_labels + (size_t)run_y[i] * sw;
        int x0 = run_x0[i], x1 = run_x1[i];
        for (int x = x0; x < x1; x++) dst[x] = lbl;
    }

    free(run_y); free(run_x0); free(run_x1); free(parent); free(canon);
    return total_cc;
}

/*
 * Exact 4-connected exterior flood-fill (discrete Jordan-curve interior/hole fill).
 * Writes out_interior[i] = 1 for barrier pixels and enclosed interior, 0 for reachable exterior.
 */
KP_API int flood_fill_exterior_u8(
    const uint8_t *barrier,
    const uint8_t *seeds,
    uint8_t *out_interior,
    int w,
    int h
) {
    if (!barrier || !out_interior || !valid_dims(w, h)) return -1;

    size_t sw = (size_t)w;
    size_t sh = (size_t)h;
    size_t n = sw * sh;
    if (n > SIZE_MAX / sizeof(int)) return -1;

    int *queue = (int *)malloc(n * sizeof(int));
    if (!queue) return -1;

    memset(out_interior, 1, n);
    int head = 0;
    int tail = 0;

    if (seeds != NULL) {
        for (size_t i = 0; i < n; i++) {
            if (seeds[i] && !barrier[i]) {
                out_interior[i] = 0;
                queue[tail++] = (int)i;
            }
        }
    } else {
        for (int x = 0; x < w; x++) {
            size_t top_i = (size_t)x;
            if (!barrier[top_i] && out_interior[top_i]) {
                out_interior[top_i] = 0;
                queue[tail++] = (int)top_i;
            }
            size_t bot_i = (size_t)(h - 1) * sw + (size_t)x;
            if (!barrier[bot_i] && out_interior[bot_i]) {
                out_interior[bot_i] = 0;
                queue[tail++] = (int)bot_i;
            }
        }
        for (int y = 1; y < h - 1; y++) {
            size_t l_i = (size_t)y * sw;
            if (!barrier[l_i] && out_interior[l_i]) {
                out_interior[l_i] = 0;
                queue[tail++] = (int)l_i;
            }
            size_t r_i = (size_t)y * sw + (size_t)(w - 1);
            if (!barrier[r_i] && out_interior[r_i]) {
                out_interior[r_i] = 0;
                queue[tail++] = (int)r_i;
            }
        }
    }

    while (head < tail) {
        int p = queue[head++];
        int py = p / w;
        int px = p - py * w;
        if (px > 0) {
            int q = p - 1;
            if (!barrier[q] && out_interior[q]) {
                out_interior[q] = 0;
                queue[tail++] = q;
            }
        }
        if (px + 1 < w) {
            int q = p + 1;
            if (!barrier[q] && out_interior[q]) {
                out_interior[q] = 0;
                queue[tail++] = q;
            }
        }
        if (py > 0) {
            int q = p - w;
            if (!barrier[q] && out_interior[q]) {
                out_interior[q] = 0;
                queue[tail++] = q;
            }
        }
        if (py + 1 < h) {
            int q = p + w;
            if (!barrier[q] && out_interior[q]) {
                out_interior[q] = 0;
                queue[tail++] = q;
            }
        }
    }

    free(queue);
    return 0;
}

/* Zero-copy 4-way unrolled 256-bin histogram over sub-rectangle [x0..x1) x [y0..y1). */
KP_API int hist_u8_rect(
    const uint8_t *gray,
    int w,
    int h,
    int x0,
    int y0,
    int x1,
    int y1,
    int32_t *hist256
) {
    if (!gray || !hist256 || !valid_dims(w, h)) return -1;
    if (x0 < 0 || y0 < 0 || x1 > w || y1 > h || x0 >= x1 || y0 >= y1) return -1;

    int32_t h0[256], h1[256], h2[256], h3[256];
    memset(h0, 0, sizeof(h0));
    memset(h1, 0, sizeof(h1));
    memset(h2, 0, sizeof(h2));
    memset(h3, 0, sizeof(h3));

    size_t sw = (size_t)w;
    int bw = x1 - x0;
    int bw4 = bw & ~3;
    for (int y = y0; y < y1; y++) {
        const uint8_t *restrict row = gray + (size_t)y * sw + (size_t)x0;
        int x = 0;
        for (; x < bw4; x += 4) {
            h0[row[x]]++;
            h1[row[x + 1]]++;
            h2[row[x + 2]]++;
            h3[row[x + 3]]++;
        }
        for (; x < bw; x++) {
            h0[row[x]]++;
        }
    }
    for (int i = 0; i < 256; i++) {
        hist256[i] = h0[i] + h1[i] + h2[i] + h3[i];
    }
    return 0;
}

KP_API int lut_apply_u8(
    const uint8_t *src,
    const uint8_t *lut256,
    uint8_t *dst,
    int n
) {
    if (!src || !lut256 || !dst || n < 0) return -1;
    int n4 = n & ~3;
    int i = 0;
    for (; i < n4; i += 4) {
        dst[i]     = lut256[src[i]];
        dst[i + 1] = lut256[src[i + 1]];
        dst[i + 2] = lut256[src[i + 2]];
        dst[i + 3] = lut256[src[i + 3]];
    }
    for (; i < n; i++) {
        dst[i] = lut256[src[i]];
    }
    return 0;
}

/*
 * Coarse Sparse-Radon slanted-gutter detector across n_degs slopes:
 * - Collects active (gut_ds & pm_ds) coordinates once into compact int16 pairs
 * - Evaluates all angles in L1 cache with zero per-angle allocations
 * - Exact match with Python `_diagonal.py` coarse Radon candidate ranking!
 */
KP_API int radon_coarse_u8(
    const uint8_t *gut_ds,
    const uint8_t *pm_ds,
    int w_d,
    int h_d,
    const float *tan_degs,
    int n_degs,
    int y_lo,
    int y_hi,
    int min_span,
    int min_votes,
    int max_rw,
    float *out_scores,
    int *out_deg_idx,
    int *out_yc,
    int max_out
) {
    if (!gut_ds || !tan_degs || !out_scores || !out_deg_idx || !out_yc) return -1;
    if (!valid_dims(w_d, h_d) || n_degs <= 0 || max_out <= 0) return -1;
    if (y_lo < 0 || y_hi < y_lo || y_hi >= h_d || min_span <= 0 || min_votes <= 0) return -1;

    size_t sw = (size_t)w_d;
    size_t sh = (size_t)h_d;
    size_t n_pix = sw * sh;
    float max_abs_slope = 0.0f;
    for (int di = 0; di < n_degs; di++) {
        float s = tan_degs[di];
        if (!kp_is_finite_f(s)) return -1;
        float as = (s < 0.0f) ? -s : s;
        if (as > 64.0f) return -1;
        if (as > max_abs_slope) max_abs_slope = as;
    }
    int64_t pad_r64 = (int64_t)((double)max_abs_slope * (double)w_d * 0.5) + (int64_t)h_d + 8;
    if (pad_r64 < (int64_t)w_d + (int64_t)h_d + 4) pad_r64 = (int64_t)w_d + (int64_t)h_d + 4;
    if (pad_r64 > (int64_t)(INT_MAX / 4)) return -1;
    int pad_r = (int)pad_r64;
    int n_bins = 2 * pad_r + h_d;
    int y_len = y_hi - y_lo + 1;

    /* Count active pixels first so buffer fits tight in L1/L2 */
    size_t n_act = 0;
    if (pm_ds) {
        for (size_t i = 0; i < n_pix; i++) {
            if (gut_ds[i] && pm_ds[i]) n_act++;
        }
    } else {
        for (size_t i = 0; i < n_pix; i++) {
            if (gut_ds[i]) n_act++;
        }
    }
    if ((int)n_act < min_votes) return 0;

    int *py_g = (int *)malloc(n_act * sizeof(int));
    int *px_g = (int *)malloc(n_act * sizeof(int));
    int *dy = (int *)malloc((size_t)w_d * sizeof(int));
    int *votes = (int *)malloc((size_t)n_bins * sizeof(int));
    float *frac_buf = (float *)malloc((size_t)y_len * sizeof(float));
    uint8_t *good_mask = (uint8_t *)malloc((size_t)y_len);
    if (!py_g || !px_g || !dy || !votes || !frac_buf || !good_mask) {
        free(py_g); free(px_g); free(dy); free(votes); free(frac_buf); free(good_mask);
        return -1;
    }

    size_t pos = 0;
    for (int y = 0; y < h_d; y++) {
        size_t off = (size_t)y * sw;
        const uint8_t *gr = gut_ds + off;
        if (pm_ds) {
            const uint8_t *mr = pm_ds + off;
            for (int x = 0; x < w_d; x++) {
                if (gr[x] && mr[x]) {
                    py_g[pos] = y;
                    px_g[pos] = x;
                    pos++;
                }
            }
        } else {
            for (int x = 0; x < w_d; x++) {
                if (gr[x]) {
                    py_g[pos] = y;
                    px_g[pos] = x;
                    pos++;
                }
            }
        }
    }

    float cx_d = (float)(w_d - 1) * 0.5f;
    int out_n = 0;

    for (int di = 0; di < n_degs; di++) {
        float slope = tan_degs[di];
        int dy_min = 0, dy_max = 0;
        for (int x = 0; x < w_d; x++) {
            int d = round_half_even_f(slope * ((float)x - cx_d));
            dy[x] = d;
            if (d < dy_min) dy_min = d;
            if (d > dy_max) dy_max = d;
        }
        int b_lo = pad_r - dy_max;
        int b_hi = pad_r + (h_d - 1) - dy_min;
        if (b_lo < 0) b_lo = 0;
        if (b_hi >= n_bins) b_hi = n_bins - 1;
        memset(votes + b_lo, 0, (size_t)(b_hi - b_lo + 1) * sizeof(int));

        for (size_t k = 0; k < n_act; k++) {
            int bin = py_g[k] - dy[px_g[k]] + pad_r;
            if (bin >= 0 && bin < n_bins) votes[bin]++;
        }

        int any_good = 0;
        for (int o = 0; o < y_len; o++) {
            int v = votes[pad_r + y_lo + o];
            if (v < min_votes) {
                good_mask[o] = 0;
                frac_buf[o] = 0.0f;
                continue;
            }
            int yc = y_lo + o;
            int span_cnt = 0;
            if (pm_ds) {
                for (int x = 0; x < w_d; x++) {
                    int yy = yc + dy[x];
                    if (yy >= 0 && yy < h_d && pm_ds[(size_t)yy * sw + (size_t)x]) span_cnt++;
                }
            } else {
                for (int x = 0; x < w_d; x++) {
                    int yy = yc + dy[x];
                    if (yy >= 0 && yy < h_d) span_cnt++;
                }
            }
            if (span_cnt >= min_span) {
                float fr = (float)v / (float)span_cnt;
                frac_buf[o] = fr;
                if (fr >= 0.85f) {
                    good_mask[o] = 1;
                    any_good = 1;
                } else {
                    good_mask[o] = 0;
                }
            } else {
                good_mask[o] = 0;
                frac_buf[o] = 0.0f;
            }
        }
        if (!any_good) continue;

        int o = 0;
        while (o < y_len) {
            if (!good_mask[o]) {
                o++;
                continue;
            }
            int rs = o;
            float f_peak = frac_buf[o];
            o++;
            while (o < y_len && good_mask[o]) {
                if (frac_buf[o] > f_peak) f_peak = frac_buf[o];
                o++;
            }
            int re = o;
            int rw = re - rs;
            if (rw <= max_rw) {
                int yc_mid = y_lo + (rs + re - 1) / 2;
                /* H-GEO-06: Wide clean diagonal gutters (rw > 6) are stronger evidence than thin streaks — do not penalize! */
                float sc = f_peak;
                if (out_n < max_out) {
                    out_scores[out_n] = sc;
                    out_deg_idx[out_n] = di;
                    out_yc[out_n] = yc_mid;
                    out_n++;
                } else {
                    int min_i = 0;
                    for (int k = 1; k < max_out; k++) {
                        if (out_scores[k] < out_scores[min_i]) min_i = k;
                    }
                    if (sc > out_scores[min_i]) {
                        out_scores[min_i] = sc;
                        out_deg_idx[min_i] = di;
                        out_yc[min_i] = yc_mid;
                    }
                }
            }
        }
    }

    free(py_g);
    free(px_g);
    free(dy);
    free(votes);
    free(frac_buf);
    free(good_mask);
    return out_n;
}

/*
 * Early-aborting bilinear rotated row-gutter scorer for small-angle skew detection:
 * - Matches Pillow's centered `Image.rotate(ang, BILINEAR, fillcolor=fill_bg)` coordinate mapping
 * - Early-breaks each row as soon as non-gutter pixel count exceeds floor(0.015 * w) (~4px at w=320!)
 */
static int64_t kp_floor_div65536_i64(int64_t v) {
    if (v >= 0) return v >> 16;
    return -(((-v) + 65535) >> 16);
}

KP_API int skew_gutter_scores_u8(
    const uint8_t *sm,
    int w,
    int h,
    int y_lo,
    int y_hi,
    int fill_bg,
    const float *cos_a,
    const float *sin_a,
    int n_angles,
    int *out_scores
) {
    if (!sm || !cos_a || !sin_a || !out_scores || !valid_dims(w, h)) return -1;
    if (y_lo < 0 || y_hi < y_lo || y_hi > h || n_angles <= 0) return -1;

    /* Pillow rotate(ang_ccw) inverse maps dst (x+0.5, y+0.5) -> src by rotating by +ang_ccw:
     *   dx = x + 0.5 - cx, dy = y + 0.5 - cy
     *   sx = cx + cos*dx - sin*dy - 0.5
     *   sy = cy + sin*dx + cos*dy - 0.5
     * Uses 64-bit Q16 fixed-point so valid_dims up to 32768x32768 never overflow signed int32! */
    const double cx = (double)w * 0.5;
    const double cy = (double)h * 0.5;
    const int max_bad = (int)((double)w * 0.015 + 1e-12);
    const int dark_mode = (fill_bg == 0);
    const size_t sw = (size_t)w;

    for (int ai = 0; ai < n_angles; ai++) {
        if (!kp_is_finite_f(cos_a[ai]) || !kp_is_finite_f(sin_a[ai])) return -1;
        if (cos_a[ai] < -2.0f || cos_a[ai] > 2.0f || sin_a[ai] < -2.0f || sin_a[ai] > 2.0f) return -1;
    }

    for (int ai = 0; ai < n_angles; ai++) {
        const double ca = (double)cos_a[ai];
        const double sa = (double)sin_a[ai];
        const int64_t dxx = (int64_t)(ca * 65536.0);
        const int64_t dyx = (int64_t)(sa * 65536.0);
        int score = 0;

        for (int y = y_lo; y < y_hi; y++) {
            double ry = (double)y + 0.5 - cy;
            double sx0 = cx + ca * (0.5 - cx) - sa * ry - 0.5;
            double sy0 = cy + sa * (0.5 - cx) + ca * ry - 0.5;
            int64_t sx_fp = (int64_t)(sx0 * 65536.0);
            int64_t sy_fp = (int64_t)(sy0 * 65536.0);
            int bad = 0;

            for (int x = 0; x < w; x++) {
                int64_t ix64 = kp_floor_div65536_i64(sx_fp);
                int64_t iy64 = kp_floor_div65536_i64(sy_fp);
                int val;
                if (ix64 >= 0 && ix64 < (int64_t)(w - 1) && iy64 >= 0 && iy64 < (int64_t)(h - 1)) {
                    int ix = (int)ix64;
                    int iy = (int)iy64;
                    int fx = (int)((sx_fp - (ix64 * 65536)) >> 8);
                    int fy = (int)((sy_fp - (iy64 * 65536)) >> 8);
                    int ifx = 256 - fx;
                    int ify = 256 - fy;
                    const uint8_t *r0 = sm + (size_t)iy * sw + (size_t)ix;
                    const uint8_t *r1 = r0 + sw;
                    int top = r0[0] * ifx + r0[1] * fx;
                    int bot = r1[0] * ifx + r1[1] * fx;
                    val = (top * ify + bot * fy + 32768) >> 16;
                } else if (ix64 >= -1 && ix64 < (int64_t)w && iy64 >= -1 && iy64 < (int64_t)h) {
                    int ix = (int)ix64;
                    int iy = (int)iy64;
                    /* Edge pixels clamped to valid neighbor or fill_bg (matches Pillow edge border) */
                    int cx_i = (ix < 0) ? 0 : ((ix >= w) ? (w - 1) : ix);
                    int cy_i = (iy < 0) ? 0 : ((iy >= h) ? (h - 1) : iy);
                    val = (int)sm[(size_t)cy_i * sw + (size_t)cx_i];
                } else {
                    val = fill_bg;
                }
                if (dark_mode ? (val > 32) : (val < 205)) {
                    bad++;
                    if (bad > max_bad) break;
                }
                sx_fp += dxx;
                sy_fp += dyx;
            }
            if (bad <= max_bad) score++;
        }
        out_scores[ai] = score;
    }
    return 0;
}

KP_API int radon_downsample_u8(
    const uint8_t *sub,
    int stride,
    int bw,
    int bh,
    int ds,
    int is_white_bg,
    uint8_t *out_gut_ds
) {
    if (!sub || !out_gut_ds || !valid_dims(bw, bh) || stride < bw) return -1;
    if (ds <= 0 || ds > KOMAPRESS_MAX_DIM) return -1;
    int sw = bw / ds;
    int sh = bh / ds;
    if (sw <= 0 || sh <= 0) return -1;
    int64_t block_area = (int64_t)ds * (int64_t)ds;
    /* Exact integer equivalence to mean >= 0.62 (white) or >= 0.65 (dark): count * 100 >= pct * area */
    int64_t pct = is_white_bg ? 62 : 65;
    int64_t req = (pct * block_area + 99) / 100;
    size_t st = (size_t)stride;
    for (int gy = 0; gy < sh; gy++) {
        int y0 = gy * ds;
        uint8_t *out_row = out_gut_ds + (size_t)gy * (size_t)sw;
        for (int gx = 0; gx < sw; gx++) {
            int x0 = gx * ds;
            int64_t cnt = 0;
            for (int dy = 0; dy < ds; dy++) {
                const uint8_t *r = sub + (size_t)(y0 + dy) * st + (size_t)x0;
                if (is_white_bg) {
                    for (int dx = 0; dx < ds; dx++) cnt += (r[dx] >= 215);
                } else {
                    for (int dx = 0; dx < ds; dx++) cnt += (r[dx] <= 28);
                }
            }
            out_row[gx] = (uint8_t)(cnt >= req);
        }
    }
    return 0;
}

static int uf_find_int(int *parent, int i) {
    while (parent[i] != i) {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    return i;
}

KP_API int folio_cluster_bboxes(
    const int *bboxes5,
    int n,
    int max_fh,
    int *out_parent
) {
    if (!bboxes5 || !out_parent || n < 0 || max_fh < 0 || max_fh > KOMAPRESS_MAX_DIM) return -1;
    for (int i = 0; i < n; i++) out_parent[i] = i;
    if (n <= 1) return 0;

    int64_t mfh64 = (max_fh > 0) ? (int64_t)max_fh : 0LL;
    int64_t k_cap = (3LL * mfh64 + 2LL) / 5LL;
    if (k_cap < 6LL) k_cap = 6LL;
    int64_t v_q0 = mfh64 / 4LL, v_r0 = mfh64 % 4LL;
    int64_t v_lim = v_q0 + ((v_r0 > 2LL || (v_r0 == 2LL && (v_q0 & 1LL))) ? 1LL : 0LL);
    if (v_lim < 3LL) v_lim = 3LL;

    for (int i = 0; i < n; i++) {
        const int *a = bboxes5 + (size_t)i * 5u;
        int64_t ay0 = (int64_t)a[1], ax1 = (int64_t)a[2], ay1 = (int64_t)a[3];
        int64_t ah = ay1 - ay0;
        int64_t x_lim = ax1 + k_cap;
        int64_t y_lo_lim = ay0 - v_lim;
        int64_t y_hi_lim = ay1 + v_lim;
        int ri = uf_find_int(out_parent, i);
        for (int j = i + 1; j < n; j++) {
            const int *b = bboxes5 + (size_t)j * 5u;
            int64_t bx0 = (int64_t)b[0];
            if (bx0 > x_lim) break;
            int64_t by0 = (int64_t)b[1], by1 = (int64_t)b[3];
            if (by0 > y_hi_lim || by1 < y_lo_lim) continue;
            int rj = uf_find_int(out_parent, j);
            if (ri == rj) continue;
            int64_t bh = by1 - by0;
            int64_t mh = (ah >= bh) ? ah : bh;
            int64_t min_h = (ah <= bh) ? ah : bh;
            int64_t v_ov = ((ay1 <= by1) ? ay1 : by1) - ((ay0 >= by0) ? ay0 : by0);
            int64_t d_bot = ay1 - by1;
            if (d_bot < 0LL) d_bot = -d_bot;
            int64_t mh_pos = (mh > 0LL) ? mh : 0LL;
            int64_t vq = mh_pos / 4LL, vr = mh_pos % 4LL;
            int64_t v_tol = vq + ((vr > 2LL || (vr == 2LL && (vq & 1LL))) ? 1LL : 0LL);
            if (v_tol < 3LL) v_tol = 3LL;
            /* Exact 64-bit integer check for v_ov < 0.40 * min_h: 5 * v_ov < 2 * min_h */
            if (5LL * v_ov < 2LL * min_h && d_bot > v_tol) continue;
            int64_t gap_x = (bx0 > ax1) ? (bx0 - ax1) : 0LL;
            int64_t max_kern = (3LL * mh_pos + 2LL) / 5LL;
            if (max_kern < 6LL) max_kern = 6LL;
            if (gap_x <= max_kern) {
                out_parent[rj] = ri;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        out_parent[i] = uf_find_int(out_parent, i);
    }
    return 0;
}

KP_API int radon_sample_strip_u8(
    const uint8_t *img,
    int row_stride,
    int col_stride,
    int wf,
    int hf,
    const int *xs_in,
    const int *y_in,
    int l_in,
    int half_s,
    int is_white_bg,
    uint8_t *out_strip,
    float *out_row_gut
) {
    if (!img || !xs_in || !y_in || !out_strip || !out_row_gut) return -1;
    if (!valid_dims(wf, hf) || l_in <= 0 || l_in > KOMAPRESS_MAX_DIM) return -1;
    if (half_s < 0 || half_s > KOMAPRESS_MAX_DIM || row_stride <= 0 || col_stride <= 0) return -1;
    for (int c = 0; c < l_in; c++) {
        if (xs_in[c] < 0 || xs_in[c] >= wf) return -1;
    }

    int n_rows = 2 * half_s + 1;
    float inv_l = 1.0f / (float)l_in;
    int hf_m1 = hf - 1;
    ptrdiff_t rs = (ptrdiff_t)row_stride;
    ptrdiff_t cs = (ptrdiff_t)col_stride;

    for (int r = 0; r < n_rows; r++) {
        int off = r - half_s;
        uint8_t *restrict dst = out_strip + (size_t)r * (size_t)l_in;
        int gut_cnt = 0;
        if (is_white_bg) {
            for (int c = 0; c < l_in; c++) {
                int64_t yy64 = (int64_t)y_in[c] + (int64_t)off;
                int yy = (yy64 < 0) ? 0 : ((yy64 > hf_m1) ? hf_m1 : (int)yy64);
                uint8_t v = img[(ptrdiff_t)yy * rs + (ptrdiff_t)xs_in[c] * cs];
                dst[c] = v;
                gut_cnt += (v >= 212);
            }
        } else {
            for (int c = 0; c < l_in; c++) {
                int64_t yy64 = (int64_t)y_in[c] + (int64_t)off;
                int yy = (yy64 < 0) ? 0 : ((yy64 > hf_m1) ? hf_m1 : (int)yy64);
                uint8_t v = img[(ptrdiff_t)yy * rs + (ptrdiff_t)xs_in[c] * cs];
                dst[c] = v;
                gut_cnt += (v <= 26);
            }
        }
        out_row_gut[r] = (float)gut_cnt * inv_l;
    }
    return 0;
}


/* =========================================================================
 * O(W*H) Sliding-Window Separable Binary Square Morphological Dilation
 * ========================================================================= */

KP_API int dilate_u8_c(
    const uint8_t *src,
    uint8_t *dst,
    int w,
    int h,
    int radius
) {
    if (!src || !dst || !valid_dims(w, h) || radius < 0) return -1;
    size_t n = (size_t)w * (size_t)h;
    if (radius == 0) {
        if (dst != src) memcpy(dst, src, n);
        return 0;
    }

    uint8_t *tmp = (uint8_t *)malloc(n);
    int *col_cnt = (int *)calloc((size_t)w, sizeof(int));
    if (!tmp || !col_cnt) {
        free(tmp);
        free(col_cnt);
        return -1;
    }

    int r_x = (radius < w) ? radius : (w - 1);
    int r_y = (radius < h) ? radius : (h - 1);

    /* Horizontal sliding-window count pass (use clamped r_x to prevent signed overflow when radius ~ INT_MAX) */
    for (int y = 0; y < h; y++) {
        const uint8_t *srow = src + (size_t)y * (size_t)w;
        uint8_t *trow = tmp + (size_t)y * (size_t)w;
        int cnt = 0;
        for (int k = 0; k <= r_x; k++) cnt += (srow[k] != 0u);
        for (int x = 0; x < w; x++) {
            trow[x] = (cnt > 0) ? 1u : 0u;
            int add_x = x + r_x + 1;
            if (add_x < w) cnt += (srow[add_x] != 0u);
            int sub_x = x - r_x;
            if (sub_x >= 0) cnt -= (srow[sub_x] != 0u);
        }
    }

    /* Vertical row-major sliding-window pass (use clamped r_y to prevent signed overflow) */
    for (int k = 0; k <= r_y; k++) {
        const uint8_t *trow = tmp + (size_t)k * (size_t)w;
        for (int x = 0; x < w; x++) col_cnt[x] += (int)trow[x];
    }
    for (int y = 0; y < h; y++) {
        uint8_t *drow = dst + (size_t)y * (size_t)w;
        for (int x = 0; x < w; x++) drow[x] = (col_cnt[x] > 0) ? 1u : 0u;
        int add_y = y + r_y + 1;
        if (add_y < h) {
            const uint8_t *arow = tmp + (size_t)add_y * (size_t)w;
            for (int x = 0; x < w; x++) col_cnt[x] += (int)arow[x];
        }
        int sub_y = y - r_y;
        if (sub_y >= 0) {
            const uint8_t *srow = tmp + (size_t)sub_y * (size_t)w;
            for (int x = 0; x < w; x++) col_cnt[x] -= (int)srow[x];
        }
    }

    free(tmp);
    free(col_cnt);
    return 0;
}
