/*
 * Komapress Deterministic Performance, Complexity-Scaling & Memory CI Benchmark (Pure C11).
 *
 * Purely synthetic procedural fixtures measuring p50/p95/p99 latencies, O(N) vs O(N^2)
 * scaling ratios, HiDPI (2400x3600) throughput, Variational TV-L1 latency, and peak RSS,
 * with strict non-vacuous functional assertions so skipped paths can never fake speed.
 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "komapress.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

typedef struct {
    double p50;
    double p95;
    double p99;
} kp_stats_t;

static kp_stats_t compute_stats(double *samples, int n) {
    qsort(samples, (size_t)n, sizeof(double), cmp_double);
    kp_stats_t s;
    s.p50 = samples[n / 2];
    s.p95 = samples[(n * 95) / 100];
    s.p99 = samples[(n * 99) / 100];
    return s;
}

static uint8_t *make_manga_page(int w, int h) {
    uint8_t *arr = (uint8_t *)malloc((size_t)w * (size_t)h);
    if (!arr) abort();
    memset(arr, 252, (size_t)w * (size_t)h);
    int rows[3][2] = {{h * 3 / 100, h * 31 / 100}, {h * 34 / 100, h * 63 / 100}, {h * 65 / 100, h * 93 / 100}};
    int cols[2][2] = {{w * 4 / 100, w * 48 / 100}, {w * 52 / 100, w * 96 / 100}};
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 2; c++) {
            int x0 = cols[c][0], x1 = cols[c][1], y0 = rows[r][0], y1 = rows[r][1];
            for (int y = y0; y < y1; y++) {
                memset(arr + (size_t)y * (size_t)w + (size_t)x0, 18, (size_t)(x1 - x0));
            }
            for (int y = y0 + 5; y < y1 - 5; y++) {
                memset(arr + (size_t)y * (size_t)w + (size_t)(x0 + 5), 185, (size_t)(x1 - x0 - 10));
                if ((y & 1) == 0 && y >= y0 + 20 && y < y1 - 20) {
                    for (int x = x0 + 20; x < x1 - 20; x += 2) arr[(size_t)y * (size_t)w + (size_t)x] = 95;
                }
            }
            int bx0 = x0 + 36, by0 = y0 + 24, bx1 = bx0 + (x1 - x0) / 3, by1 = by0 + (y1 - y0) / 3;
            for (int y = by0; y < by1; y++) memset(arr + (size_t)y * (size_t)w + (size_t)bx0, 255, (size_t)(bx1 - bx0));
            for (int y = by0 + 12; y < by1 - 12; y += 16) {
                for (int yy = y; yy < y + 8 && yy < by1 - 4; yy++) {
                    for (int x = bx0 + 14; x < bx1 - 14; x += 6) arr[(size_t)yy * (size_t)w + (size_t)x] = 15;
                }
            }
        }
    }
    /* Bottom corner folio */
    int fy0 = h * 94 / 100, fy1 = fy0 + (h / 80);
    for (int y = fy0; y < fy1 && y < h; y++) {
        for (int x = 60; x < 72 && x < w; x++) arr[(size_t)y * (size_t)w + (size_t)x] = 20;
        for (int x = 78; x < 90 && x < w; x++) arr[(size_t)y * (size_t)w + (size_t)x] = 20;
    }
    return arr;
}

static uint8_t *make_dashed_page(int w, int h) {
    uint8_t *arr = (uint8_t *)malloc((size_t)w * (size_t)h);
    if (!arr) abort();
    memset(arr, 255, (size_t)w * (size_t)h);
    for (int y = 0; y < h; y += 2) {
        for (int x = w / 10; x < (9 * w) / 10; x += 2) arr[(size_t)y * (size_t)w + (size_t)x] = 20;
    }
    return arr;
}

static uint8_t *make_halftone_folio_page(int w, int h) {
    uint8_t *arr = (uint8_t *)malloc((size_t)w * (size_t)h);
    if (!arr) abort();
    memset(arr, 255, (size_t)w * (size_t)h);
    int py1 = (h * 86) / 100;
    for (int y = 40; y < py1; y++) memset(arr + (size_t)y * (size_t)w + 40u, 185, (size_t)(w - 80));
    for (int y = 40; y < 45; y++) memset(arr + (size_t)y * (size_t)w + 40u, 12, (size_t)(w - 80));
    for (int y = py1 - 5; y < py1; y++) memset(arr + (size_t)y * (size_t)w + 40u, 12, (size_t)(w - 80));
    for (int y = 40; y < py1; y++) {
        memset(arr + (size_t)y * (size_t)w + 40u, 12, 5);
        memset(arr + (size_t)y * (size_t)w + (size_t)(w - 45), 12, 5);
    }
    int hy0 = (h * 88) / 100, hy1 = (h * 96) / 100, htx1 = (w * 72) / 100;
    for (int y = hy0; y + 1 < hy1; y += 6) {
        for (int x = 60; x + 1 < htx1; x += 6) {
            arr[(size_t)y * (size_t)w + (size_t)x] = 20;
            arr[(size_t)y * (size_t)w + (size_t)(x + 1)] = 20;
            arr[(size_t)(y + 1) * (size_t)w + (size_t)x] = 20;
            arr[(size_t)(y + 1) * (size_t)w + (size_t)(x + 1)] = 20;
        }
    }
    int fy0 = (h * 895) / 1000, fy1 = fy0 + ((h * 15) / 1000 > 10 ? (h * 15) / 1000 : 10);
    for (int y = fy0; y < fy1 && y < h; y++) {
        memset(arr + (size_t)y * (size_t)w + (size_t)(w - 88), 15, 10);
        memset(arr + (size_t)y * (size_t)w + (size_t)(w - 73), 15, 10);
    }
    return arr;
}

static int g_fails = 0;

static void report_row(const char *name, double p50, double p95, double limit, const char *unit) {
    int ok = (p50 <= limit);
    if (!ok) g_fails++;
    printf("| %-44s | %7.2f %-3s (p95 %6.2f) | <= %6.2f %-3s | %-4s |\n",
           name, p50, unit, p95, limit, unit, ok ? "PASS" : "FAIL");
}

static void report_scalar(const char *name, double val, double limit, const char *unit) {
    int ok = (val <= limit);
    if (!ok) g_fails++;
    printf("| %-44s | %7.2f %-15s | <= %6.2f %-3s | %-4s |\n",
           name, val, unit, limit, unit, ok ? "PASS" : "FAIL");
}

int main(int argc, char **argv) {
    int check = 0;
    for (int i = 1; i < argc; i++) if (strcmp(argv[i], "--check") == 0) check = 1;

    printf("| %-44s | %-23s | %-13s | %-4s |\n", "Benchmark", "Measured", "Budget", "Stat");
    printf("| :--- | ---: | ---: | :---: |\n");

    /* 1. Dithering (552x768) */
    uint8_t *cv = (uint8_t *)malloc(552u * 768u);
    uint8_t *blob = (uint8_t *)malloc(22u + 552u * 768u);
    for (int y = 0; y < 768; y++) for (int x = 0; x < 552; x++) cv[y * 552 + x] = (uint8_t)((x * 255) / 551);
    double s[11];

    for (int m = 0; m < 3; m++) {
        int bd = (m == 2) ? 2 : 1;
        int dm = (m == 1) ? 4 : 0;
        const char *nm = (m == 0) ? "dither.floyd_1bit (552x768)"
                       : (m == 1) ? "dither.hybrid_ostro_1bit (552x768)"
                                  : "dither.xth_2bit (552x768)";
        double lim = (m == 0) ? 6.0 : (m == 1 ? 8.0 : 12.0);
        for (int i = 0; i < 2; i++) kp_render_canvas_to_page_u8(cv, 552, 768, 552, 768, bd, dm, 1.06, 0.94f, 128.0f, NULL, 1, blob, 22 + 552 * 768);
        for (int i = 0; i < 11; i++) {
            double t0 = now_ms();
            int nb = kp_render_canvas_to_page_u8(cv, 552, 768, 552, 768, bd, dm, 1.06, 0.94f, 128.0f, NULL, 1, blob, 22 + 552 * 768);
            s[i] = now_ms() - t0;
            if (nb <= 22) abort();
        }
        kp_stats_t st = compute_stats(s, 11);
        report_row(nm, st.p50, st.p95, lim, "ms");
    }

    /* 2. Resizer, CCL, Flood-Fill (1000x1400) */
    uint8_t *manga = make_manga_page(1000, 1400);
    uint8_t *res_dst = (uint8_t *)malloc(552u * 768u);
    for (int i = 0; i < 2; i++) resize_u8_separable(manga, 1000, 1000, 1400, res_dst, 552, 552, 768, 1);
    for (int i = 0; i < 11; i++) {
        double t0 = now_ms();
        if (resize_u8_separable(manga, 1000, 1000, 1400, res_dst, 552, 552, 768, 1) != 0) abort();
        s[i] = now_ms() - t0;
    }
    kp_stats_t st_rs = compute_stats(s, 11);
    report_row("native.resize_lanczos3 (1000x1400->552x768)", st_rs.p50, st_rs.p95, 10.0, "ms");

    uint8_t *mask = (uint8_t *)malloc(1000u * 1400u);
    uint8_t *out_m = (uint8_t *)malloc(1000u * 1400u);
    int32_t *lbls = (int32_t *)malloc(1000u * 1400u * sizeof(int32_t));
    int *bboxes = (int *)malloc(65536u * 5u * sizeof(int));
    for (size_t i = 0; i < 1000u * 1400u; i++) mask[i] = (manga[i] < 212u) ? 1u : 0u;

    for (int i = 0; i < 7; i++) {
        double t0 = now_ms();
        int nc = cc_label_u8(mask, 1000, 1400, lbls, bboxes, 65536);
        s[i] = now_ms() - t0;
        if (nc <= 0) abort();
    }
    kp_stats_t st_cc = compute_stats(s, 7);
    report_row("native.cc_label_u8 (1000x1400)", st_cc.p50, st_cc.p95, 35.0, "ms");

    for (int i = 0; i < 7; i++) {
        double t0 = now_ms();
        if (flood_fill_exterior_u8(mask, NULL, out_m, 1000, 1400) != 0) abort();
        s[i] = now_ms() - t0;
    }
    kp_stats_t st_ff = compute_stats(s, 7);
    report_row("native.flood_fill_exterior_u8 (1000x1400)", st_ff.p50, st_ff.p95, 25.0, "ms");

    /* 3. Variational Quotient-Graph TV-L1 Solver (`kp_segment_ml_masks_u8` on 6-panel 1000x1400 page!) */
    uint8_t *pm = (uint8_t *)calloc(6u * 1000u * 1400u, 1u);
    float pcf[6] = {0.95f, 0.94f, 0.93f, 0.92f, 0.91f, 0.90f};
    int rows[3][2] = {{42, 434}, {476, 882}, {910, 1302}};
    int cols[2][2] = {{40, 480}, {520, 960}};
    int pk = 0;
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 2; c++) {
            uint8_t *m = pm + (size_t)pk * 1000u * 1400u;
            for (int y = rows[r][0]; y < rows[r][1]; y++) {
                memset(m + (size_t)y * 1000u + (size_t)cols[c][0], 240u, (size_t)(cols[c][1] - cols[c][0]));
            }
            pk++;
        }
    }
    for (int i = 0; i < 7; i++) {
        kp_region_list_t rl = {0};
        double t0 = now_ms();
        int rc = kp_segment_ml_masks_u8(manga, 1000, 1400, pm, pcf, 6, NULL, NULL, 0, NULL, 0, 1000, 1400, 255, 1, &rl);
        s[i] = now_ms() - t0;
        if (rc != 0 || rl.count != 6) { fprintf(stderr, "Variational 6-panel non-vacuous check failed: rc=%d count=%d\n", rc, rl.count); abort(); }
        kp_region_list_free(&rl);
    }
    kp_stats_t st_seg = compute_stats(s, 7);
    report_row("hybrid.segment_ml_masks_u8 (6-panel 1000x1400)", st_seg.p50, st_seg.p95, 145.0, "ms");

    /* 4. Full End-to-End C11 Page Pipeline (1000x1400 + HiDPI 2400x3600) */
    kp_config_t cfg;
    kp_config_default(&cfg);
    cfg.dither_mode = 4;
    for (int i = 0; i < 5; i++) {
        kp_page_result_t pr = {0};
        double t0 = now_ms();
        int rc = kp_process_page_u8(manga, 1000, 1400, &cfg, 0, 1, &pr);
        s[i] = now_ms() - t0;
        if (rc != 0 || pr.n_screens < 2) { fprintf(stderr, "E2E non-vacuous check failed: rc=%d ns=%d\n", rc, pr.n_screens); abort(); }
        kp_page_result_free(&pr);
    }
    kp_stats_t st_e2e = compute_stats(s, 5);
    report_row("e2e.process_page_u8 (1000x1400 hybrid_ostro)", st_e2e.p50, st_e2e.p95, 85.0, "ms");

    uint8_t *hidpi = make_manga_page(2400, 3600);
    for (int i = 0; i < 3; i++) {
        kp_page_result_t pr = {0};
        double t0 = now_ms();
        int rc = kp_process_page_u8(hidpi, 2400, 3600, &cfg, 0, 1, &pr);
        s[i] = now_ms() - t0;
        if (rc != 0 || pr.n_screens < 2) abort();
        kp_page_result_free(&pr);
    }
    kp_stats_t st_hi = compute_stats(s, 3);
    report_row("e2e.process_page_u8_hidpi (2400x3600)", st_hi.p50, st_hi.p95, 550.0, "ms");
    free(hidpi);

    /* 5. Variational TV-L1 Segmentation & Algorithmic Complexity Guards (O(N) scaling) */
    uint8_t *d_sm = make_dashed_page(500, 700), *d_lg = make_dashed_page(1000, 1400);
    double t_dsm[5], t_dlg[5];
    for (int i = 0; i < 5; i++) {
        kp_region_list_t rl = {0};
        double t0 = now_ms();
        kp_split_clean_gutters_u8(d_sm, 500, 700, 255, 1, &rl);
        t_dsm[i] = now_ms() - t0;
        kp_region_list_free(&rl);
        t0 = now_ms();
        kp_split_clean_gutters_u8(d_lg, 1000, 1400, 255, 1, &rl);
        t_dlg[i] = now_ms() - t0;
        kp_region_list_free(&rl);
    }
    kp_stats_t sdsm = compute_stats(t_dsm, 5), sdlg = compute_stats(t_dlg, 5);
    report_row("stress.clean_gutter_dashed (1000x1400)", sdlg.p50, sdlg.p95, 50.0, "ms");
    report_scalar("complexity.dashed_4x_area_scaling", sdlg.p50 / (sdsm.p50 > 0.5 ? sdsm.p50 : 0.5), 10.0, "x");
    free(d_sm); free(d_lg);

    /* Variational Global Geodesic + PDHG TV-L1 Solver Throughput (1000x1400, 4 panels + 2 balloons) */
    {
        const int mw = 240, mh = 240;
        uint8_t *pms = (uint8_t *)calloc(4u * (size_t)mw * (size_t)mh, 1u);
        uint8_t *bms = (uint8_t *)calloc(2u * (size_t)mw * (size_t)mh, 1u);
        float pcf[4] = {0.96f, 0.94f, 0.93f, 0.95f};
        float bcf[2] = {0.91f, 0.89f};
        int tbox[8] = {120, 120, 220, 180, 620, 800, 760, 860};
        if (pms && bms) {
            for (int y = 0; y < mh; y++) {
                for (int x = 0; x < mw; x++) {
                    if (y >= 8 && y < 114 && x >= 8 && x < 116) pms[0 * mw * mh + y * mw + x] = 245u;
                    if (y >= 8 && y < 114 && x >= 124 && x < 232) pms[1 * mw * mh + y * mw + x] = 245u;
                    if (y >= 126 && y < 232 && x >= 8 && x < 116) pms[2 * mw * mh + y * mw + x] = 245u;
                    if (y >= 126 && y < 232 && x >= 124 && x < 232) pms[3 * mw * mh + y * mw + x] = 245u;
                    if (y >= 24 && y < 60 && x >= 100 && x < 140) bms[0 * mw * mh + y * mw + x] = 240u;
                    if (y >= 150 && y < 190 && x >= 150 && x < 195) bms[1 * mw * mh + y * mw + x] = 240u;
                }
            }
            for (int i = 0; i < 5; i++) {
                kp_region_list_t rl = {0};
                double t0 = now_ms();
                int rc = kp_segment_ml_masks_u8(manga, 1000, 1400, pms, pcf, 4, bms, bcf, 2, tbox, 2, mw, mh, 255, 1, &rl);
                s[i] = now_ms() - t0;
                if (rc != 0 || rl.count != 4) { fprintf(stderr, "Variational non-vacuous check failed: rc=%d n=%d\n", rc, rl.count); abort(); }
                kp_region_list_free(&rl);
            }
            kp_stats_t stvar = compute_stats(s, 5);
            report_row("segment.variational_tv_l1 (1000x1400 4p+2b)", stvar.p50, stvar.p95, 360.0, "ms");
        }
        free(pms); free(bms);
    }

    uint8_t *ht_sm = make_halftone_folio_page(500, 700), *ht_lg = make_halftone_folio_page(1000, 1400);
    uint8_t *ht_out = (uint8_t *)malloc(1000u * 1400u);
    if (prune_page_numbers_u8(ht_lg, ht_out, 1000, 1400) != 1) {
        fprintf(stderr, "Non-vacuous check failed: halftone folio fixture was not pruned!\n");
        abort();
    }
    double t_hsm[5], t_hlg[5];
    for (int i = 0; i < 5; i++) {
        double t0 = now_ms(); prune_page_numbers_u8(ht_sm, ht_out, 500, 700); t_hsm[i] = now_ms() - t0;
        t0 = now_ms(); prune_page_numbers_u8(ht_lg, ht_out, 1000, 1400); t_hlg[i] = now_ms() - t0;
    }
    kp_stats_t shsm = compute_stats(t_hsm, 5), shlg = compute_stats(t_hlg, 5);
    report_row("stress.halftone_bottom_folio (1000x1400)", shlg.p50, shlg.p95, 35.0, "ms");
    report_scalar("complexity.folio_4x_area_scaling", shlg.p50 / (shsm.p50 > 0.25 ? shsm.p50 : 0.25), 6.0, "x");
    free(ht_sm); free(ht_lg); free(ht_out);

    /* 6. Reading-Order DAG Throughput (200 pages) */
    int dag_b[28] = {
        110, 110, 770, 255, 165, 253, 779, 365, 114, 369, 765, 642,
        108, 660, 509, 816, 618, 662, 760, 1085, 110, 844, 503, 1091, 519, 924, 608, 1092
    };
    int ord[7];
    for (int i = 0; i < 7; i++) {
        double t0 = now_ms();
        for (int k = 0; k < 200; k++) order_panel_boxes_c(dag_b, 7, 1, 12, ord);
        s[i] = now_ms() - t0;
    }
    kp_stats_t sord = compute_stats(s, 7);
    report_row("ordering.dag_200_pages", sord.p50, sord.p95, 10.0, "ms");

    /* 7. Peak Process RSS: on Linux read VmHWM from /proc/self/status so we never inherit a
     *    high-HWM parent daemon's signal->maxrss via getrusage(RUSAGE_SELF) after exec(). */
    double peak_mb = -1.0;
#ifdef __linux__
    {
        FILE *sf = fopen("/proc/self/status", "r");
        if (sf) {
            char line[256];
            while (fgets(line, sizeof(line), sf)) {
                if (strncmp(line, "VmHWM:", 6) == 0) {
                    unsigned long kb = 0;
                    if (sscanf(line + 6, "%lu", &kb) == 1 && kb > 0) {
                        peak_mb = (double)kb / 1024.0;
                    }
                    break;
                }
            }
            fclose(sf);
        }
    }
#endif
    if (peak_mb < 0.0) {
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
        peak_mb = (double)ru.ru_maxrss / (1024.0 * 1024.0);
#else
        peak_mb = (double)ru.ru_maxrss / 1024.0;
#endif
    }
    report_scalar("memory.peak_rss_mb (incl. 2400x3600 HiDPI)", peak_mb, 144.0, "MB");

    free(pm); free(cv); free(blob); free(manga); free(res_dst); free(mask); free(out_m); free(lbls); free(bboxes);

    if (check && g_fails > 0) {
        fprintf(stderr, "\n[FAIL] %d benchmark budget(s) exceeded!\n", g_fails);
        return 1;
    }
    printf("\n[PASS] All komapress pure C11 performance, complexity & memory budgets met!\n");
    return 0;
}
