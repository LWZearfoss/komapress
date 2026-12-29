/*
 * Komapress Layer 4 Formal Verification: Executable Lean 4 <-> Compiled C11 Differential Oracle.
 *
 * Pure C11 driver that compiles `formal/KomapressModel.lean` into a temporary directory,
 * generates 24,000 deterministic randomized & boundary vectors across all 10 formal specifications,
 * evaluates every vector directly in-process via compiled `libkomapress_core.a` (`src/kp_segment.c`,
 * `src/kp_photometry.c`, `src/kp_pack.c`) AND via `lean --run formal/LeanOracle.lean`,
 * and asserts 0/24,000 disagreements.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "komapress.h"
#include "kp_internal.h"

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t g_rng = 0x20261226ULL;
static uint64_t rng_u64(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x;
    return x;
}
static int rng_int(int lo, int hi) {
    if (hi <= lo) return lo;
    return lo + (int)(rng_u64() % (uint64_t)(hi - lo + 1));
}
static int rng_pick(const int *arr, int n) {
    return arr[rng_u64() % (uint64_t)n];
}

typedef struct {
    char **lines;
    size_t len;
    size_t cap;
} strvec_t;

static void sv_push(strvec_t *v, const char *s) {
    if (v->len >= v->cap) {
        size_t nc = v->cap ? v->cap * 2u : 4096u;
        char **p = (char **)realloc(v->lines, nc * sizeof(char *));
        if (!p) abort();
        v->lines = p;
        v->cap = nc;
    }
    size_t n = strlen(s);
    char *copy = (char *)malloc(n + 1u);
    if (!copy) abort();
    memcpy(copy, s, n + 1u);
    v->lines[v->len++] = copy;
}

static void sv_free(strvec_t *v) {
    for (size_t i = 0; i < v->len; i++) free(v->lines[i]);
    free(v->lines);
    v->lines = NULL; v->len = 0; v->cap = 0;
}

static void eval_c11_cmd(const char *buf, char *out, size_t out_cap) {
    char cmd[16];
    if (sscanf(buf, "%15s", cmd) != 1) { out[0] = '\0'; return; }
    if (strcmp(cmd, "MIN2") == 0) {
        int d1, k1, d2, k2, dn, kn, md;
        sscanf(buf, "%*s %d %d %d %d %d %d %d", &d1, &k1, &d2, &k2, &dn, &kn, &md);
        int32_t io_d1 = (int32_t)d1, io_d2 = (int32_t)d2;
        int8_t io_k1 = (int8_t)k1, io_k2 = (int8_t)k2;
        (void)kp_seg_min2_merge_c(&io_d1, &io_k1, &io_d2, &io_k2, (int32_t)dn, (int8_t)kn, (int32_t)md);
        snprintf(out, out_cap, "%d %d %d %d", (int)io_d1, (int)io_k1, (int)io_d2, (int)io_k2);
    } else if (strcmp(cmd, "GEOMET") == 0) {
        int wc, pv, po, iu, iv, rc;
        sscanf(buf, "%*s %d %d %d %d %d %d", &wc, &pv, &po, &iu, &iv, &rc);
        int32_t c = kp_seg_geo_step_metric_c((int32_t)wc, (uint8_t)pv, (uint8_t)po, (uint8_t)iu, (uint8_t)iv, (int32_t)rc);
        snprintf(out, out_cap, "%d", (int)c);
    } else if (strcmp(cmd, "PHOTMAP") == 0) {
        int v, l0, l1;
        sscanf(buf, "%*s %d %d %d", &v, &l0, &l1);
        snprintf(out, out_cap, "%u", (unsigned)kp_photometry_map_u8_c(v, l0, l1));
    } else if (strcmp(cmd, "SUBSTR") == 0) {
        int l0, l1, ot, om, op, oq, im, q9, hi, bp, cd;
        sscanf(buf, "%*s %d %d %d %d %d %d %d %d %d %d %d",
               &l0, &l1, &ot, &om, &op, &oq, &im, &q9, &hi, &bp, &cd);
        snprintf(out, out_cap, "%d", kp_classify_substrate_rel_c(l0, l1, ot, om, op, oq, im, q9, hi, bp, cd));
    } else if (strcmp(cmd, "SYMBIN") == 0) {
        int ln, st, c;
        sscanf(buf, "%*s %d %d %d", &ln, &st, &c);
        int nb = kp_sym_bins_for_step_inline(ln, st);
        snprintf(out, out_cap, "%d %d", nb, kp_sym_bin_inline(c, ln, nb));
    } else if (strcmp(cmd, "ZIP64") == 0) {
        unsigned long long zl, lo, cs;
        unsigned ln, le;
        sscanf(buf, "%*s %llu %llu %u %u %llu", &zl, &lo, &ln, &le, &cs);
        uint64_t doff = 0;
        int ok = kp_zip64_entry_bounds_ok((uint64_t)zl, (uint64_t)lo, (uint16_t)ln, (uint16_t)le, (uint64_t)cs, &doff);
        snprintf(out, out_cap, "%d", ok);
    } else if (strcmp(cmd, "WASMGROW") == 0) {
        unsigned cp, ms;
        sscanf(buf, "%*s %u %u", &cp, &ms);
        uint32_t ex = 0;
        int pg = kp_wasm_grow_pages_calc((uint32_t)cp, (uint32_t)ms, &ex);
        snprintf(out, out_cap, "%d %u", pg, (pg > 0) ? (unsigned)ex : 0u);
    } else if (strcmp(cmd, "ROTINS") == 0) {
        int rm, ins[4], out_ins[4] = {0, 0, 0, 0};
        sscanf(buf, "%*s %d %d %d %d %d", &rm, &ins[0], &ins[1], &ins[2], &ins[3]);
        (void)kp_rotate_insets_for_landscape(ins, rm, out_ins);
        snprintf(out, out_cap, "%d %d %d %d", out_ins[0], out_ins[1], out_ins[2], out_ins[3]);
    } else if (strcmp(cmd, "PDHGC") == 0) {
        int qn, wn, un, vn;
        sscanf(buf, "%*s %d %d %d %d", &qn, &wn, &un, &vn);
        float q_out = 0.0f;
        int64_t fq = kp_seg_pdhg_dual_flux_q20_c(
            (float)qn / 1024.0f, (float)un / 64.0f, (float)vn / 64.0f, (float)wn / 16.0f, &q_out
        );
        snprintf(out, out_cap, "%lld", (long long)fq);
    } else if (strcmp(cmd, "GNOTE") == 0) {
        int na0, na1, nh, pa0, pa1, gap, pr, bl;
        sscanf(buf, "%*s %d %d %d %d %d %d %d %d", &na0, &na1, &nh, &pa0, &pa1, &gap, &pr, &bl);
        int64_t sc = kp_seg_gutter_note_score_q12_c(na0, na1, nh, pa0, pa1, gap, pr, bl);
        snprintf(out, out_cap, "%lld", (long long)sc);
    } else {
        out[0] = '\0';
    }
}

static void generate_vectors(strvec_t *cmds) {
    char buf[512];
    static const int lns[] = {1, 2, 3, 7, 15, 16, 17, 137, 251, 960, 961, 4095, 8191};

    /* 1. MIN2 (3000) */
    for (int i = 0; i < 3000; i++) {
        int md = 16384;
        int mode = i % 5;
        int d1 = (mode == 0) ? md : rng_int(0, 5000);
        int k1 = (mode == 0) ? 127 : rng_int(0, 15);
        int d2 = (mode <= 1) ? md : rng_int(d1, kp_min_i(md, d1 + 3000));
        int k2 = (d2 == md) ? 127 : ((d2 == d1) ? (k1 + rng_int(1, 5)) : rng_int(0, 15));
        if (d2 < md && k2 == k1) k2 = (k1 + 1) % 16;
        int dn = (i % 7 == 0) ? rng_int(-5, 0) : ((i % 11 == 0) ? (md + rng_int(0, 20)) : rng_int(0, 6000));
        int kn = rng_int(0, 15);
        snprintf(buf, sizeof(buf), "MIN2 %d %d %d %d %d %d %d", d1, k1, d2, k2, dn, kn, md);
        sv_push(cmds, buf);
    }
    /* 2. GEOMET (4000) */
    for (int i = 0; i < 4000; i++) {
        int wc = (i % 9 == 0) ? rng_int(-20, 5) : ((i % 9 == 1) ? rng_int(400, 900) : rng_int(1, 420));
        int pv = (i % 5 == 0) ? 0 : ((i % 5 == 1) ? 255 : rng_int(0, 255));
        int po = (i % 4 == 0) ? 0 : rng_int(0, 255);
        int iu = rng_int(0, 1), iv = rng_int(0, 1);
        int rc = (i % 8 == 0) ? rng_int(-10, 0) : ((i % 8 == 1) ? rng_int(450, 900) : rng_int(0, 480));
        snprintf(buf, sizeof(buf), "GEOMET %d %d %d %d %d %d", wc, pv, po, iu, iv, rc);
        sv_push(cmds, buf);
    }
    /* 3. PHOTMAP (3000) */
    for (int i = 0; i < 1500; i++) {
        int l0 = rng_int(0, 180), l1 = rng_int(l0, 255), v = rng_int(0, 255);
        snprintf(buf, sizeof(buf), "PHOTMAP %d %d %d", v, l0, l1); sv_push(cmds, buf);
        if (l1 - l0 >= 10 && l1 <= 120) {
            int b = rng_int(0, 255 - 2 * l1);
            snprintf(buf, sizeof(buf), "PHOTMAP %d %d %d", kp_min_i(255, 2 * v + b), 2 * l0 + b, 2 * l1 + b);
        } else {
            snprintf(buf, sizeof(buf), "PHOTMAP %d %d %d", (l0 + l1) / 2, l0, l1);
        }
        sv_push(cmds, buf);
    }
    /* 4. SUBSTR (3000) */
    for (int i = 0; i < 1500; i++) {
        int l0 = rng_int(0, 140);
        int l1 = (i % 10 == 0) ? rng_int(l0, 255) : rng_int(kp_min_i(255, l0 + 24), 255);
        int dyn = kp_max_i(1, l1 - l0);
        int ot = l0 + rng_int(dyn / 4, kp_max_i(dyn / 4, (3 * dyn) / 4));
        int om = rng_int(l0, l1), oq = rng_int(0, dyn / 3);
        int op = kp_min_i(l1, om + oq / 2), im = rng_int(l0, l1);
        int q9 = rng_int(kp_min_i(l1, op), l1);
        int hi = rng_int(0, 1), bp = rng_int(0, 1000), cd = rng_int(0, 240);
        snprintf(buf, sizeof(buf), "SUBSTR %d %d %d %d %d %d %d %d %d %d %d", l0, l1, ot, om, op, oq, im, q9, hi, bp, cd);
        sv_push(cmds, buf);
        if (l1 <= 125 && l1 - l0 >= 24) {
            int b = rng_int(0, 255 - 2 * l1);
            snprintf(buf, sizeof(buf), "SUBSTR %d %d %d %d %d %d %d %d %d %d %d",
                     2 * l0 + b, 2 * l1 + b, 2 * ot + b, 2 * om + b, 2 * op + b, 2 * oq, 2 * im + b, 2 * q9 + b, hi, bp, cd);
        } else {
            snprintf(buf, sizeof(buf), "SUBSTR %d %d %d %d %d 0 %d %d 1 500 5", l0, l1, ot, l0, l0, l1, l1);
        }
        sv_push(cmds, buf);
    }
    /* 5. SYMBIN (2000) */
    for (int i = 0; i < 1000; i++) {
        int ln = rng_pick(lns, 13), st = rng_int(1, 32), c = rng_int(0, ln - 1);
        snprintf(buf, sizeof(buf), "SYMBIN %d %d %d", ln, st, c); sv_push(cmds, buf);
        snprintf(buf, sizeof(buf), "SYMBIN %d %d %d", ln, st, ln - 1 - c); sv_push(cmds, buf);
    }
    /* 6. ZIP64 (2000) */
    for (int i = 0; i < 2000; i++) {
        uint64_t zl = (i % 5 == 0) ? (uint64_t)rng_int(0, 200) : (1000ULL + (rng_u64() % 100000000ULL));
        uint64_t lo = (i % 7 == 0) ? (zl + (uint64_t)rng_int(0, 50)) : (rng_u64() % (zl + 1ULL));
        unsigned ln = (unsigned)rng_int(0, 128);
        unsigned le = (unsigned)rng_int(0, 128);
        uint64_t cs = (i % 9 == 0) ? (0xFFFFFFFFULL + (uint64_t)rng_int(1, 100)) : (rng_u64() % (zl + 64ULL));
        snprintf(buf, sizeof(buf), "ZIP64 %llu %llu %u %u %llu",
                 (unsigned long long)zl, (unsigned long long)lo, ln, le, (unsigned long long)cs);
        sv_push(cmds, buf);
    }
    /* 7. WASMGROW (2000) */
    for (int i = 0; i < 2000; i++) {
        unsigned cp = (i % 6 == 0) ? (unsigned)rng_int(65500, 65540) : (unsigned)rng_int(0, 65535);
        unsigned ms = (i % 8 == 0) ? 0u : ((i % 8 == 1) ? (0xFFFFFFFFu - (unsigned)rng_int(0, 70000))
                                                        : (unsigned)(rng_u64() % 20000000u));
        snprintf(buf, sizeof(buf), "WASMGROW %u %u", cp, ms);
        sv_push(cmds, buf);
    }
    /* 8. ROTINS (1500) */
    for (int i = 0; i < 1500; i++) {
        int rm = rng_int(0, 2);
        snprintf(buf, sizeof(buf), "ROTINS %d %d %d %d %d",
                 rm, rng_int(0, 64), rng_int(0, 64), rng_int(0, 64), rng_int(0, 64));
        sv_push(cmds, buf);
    }
    /* 9. PDHGC (1500): calls compiled `kp_seg_pdhg_dual_flux_q20_c` directly on exact dyadic grid */
    for (int i = 0; i < 750; i++) {
        int wn = rng_int(1, 16);
        int qn = rng_int(-wn * 32, wn * 32);
        int un = rng_int(0, 64), vn = rng_int(0, 64);
        snprintf(buf, sizeof(buf), "PDHGC %d %d %d %d", qn, wn, un, vn); sv_push(cmds, buf);
        snprintf(buf, sizeof(buf), "PDHGC %d %d %d %d", -qn, wn, vn, un); sv_push(cmds, buf);
    }
    /* 10. GNOTE (2000): exact D1 mirror pairs, 2x scale pairs & OOB guards */
    for (int i = 0; i < 1000; i++) {
        if (i % 10 == 0) {
            /* OOB & disjoint guards (straddling KOMAPRESS_MAX_DIM = 32768) */
            int na0 = rng_int(-50, 34000), na1 = na0 + rng_int(-10, 400);
            int pa0 = rng_int(-50, 34000), pa1 = pa0 + rng_int(-10, 600);
            int nh = rng_int(-5, 40), gap = rng_int(-5, 60);
            snprintf(buf, sizeof(buf), "GNOTE %d %d %d %d %d %d %d %d",
                     na0, na1, nh, pa0, pa1, gap, rng_int(0, 1), rng_int(0, 1));
            sv_push(cmds, buf);
            if (i == 0) {
                snprintf(buf, sizeof(buf), "GNOTE %d %d %d %d %d %d %d %d",
                         0, 32768, 1, 0, 32768, 32768, 1, 0);
            } else if (i == 10) {
                snprintf(buf, sizeof(buf), "GNOTE %d %d %d %d %d %d %d %d",
                         0, 32769, 1, 0, 32768, 0, 1, 0);
            } else {
                snprintf(buf, sizeof(buf), "GNOTE %d %d %d %d %d %d %d %d",
                         100, 200, 14, 300, 500, 4, 1, 0);
            }
            sv_push(cmds, buf);
        } else {
            int W = rng_int(400, 4000);
            int na0 = rng_int(0, W - 40), na1 = rng_int(na0 + 16, kp_min_i(W, na0 + 600));
            int pa0 = rng_int(0, W - 80), pa1 = rng_int(pa0 + 60, kp_min_i(W, pa0 + 1200));
            int nh = rng_int(8, 32), gap = rng_int(0, 40);
            int pr = rng_int(0, 1), bl = rng_int(0, 1);
            snprintf(buf, sizeof(buf), "GNOTE %d %d %d %d %d %d %d %d", na0, na1, nh, pa0, pa1, gap, pr, bl);
            sv_push(cmds, buf);
            if (i & 1) {
                snprintf(buf, sizeof(buf), "GNOTE %d %d %d %d %d %d %d %d",
                         W - na1, W - na0, nh, W - pa1, W - pa0, gap, pr, bl);
            } else {
                snprintf(buf, sizeof(buf), "GNOTE %d %d %d %d %d %d %d %d",
                         2 * na0, 2 * na1, 2 * nh, 2 * pa0, 2 * pa1, 2 * gap, pr, bl);
            }
            sv_push(cmds, buf);
        }
    }
}

static int find_lean(char *out, size_t cap) {
    const char *env = getenv("LEAN_BIN");
    if (env && env[0] && access(env, X_OK) == 0) { snprintf(out, cap, "%s", env); return 0; }
    FILE *pp = popen("command -v lean 2>/dev/null", "r");
    if (pp) {
        if (fgets(out, (int)cap, pp)) {
            size_t n = strlen(out);
            while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r')) out[--n] = '\0';
            if (n > 0 && access(out, X_OK) == 0) { pclose(pp); return 0; }
        }
        pclose(pp);
    }
    const char *home = getenv("HOME");
    if (home) {
        snprintf(out, cap, "%s/.elan/bin/lean", home);
        if (access(out, X_OK) == 0) return 0;
    }
    return -1;
}

int main(void) {
    double t0 = now_sec();
    char lean_bin[512];
    if (find_lean(lean_bin, sizeof(lean_bin)) != 0) {
        fprintf(stderr, "[FAIL] Lean 4 binary not found (set LEAN_BIN or install elan/lean)\n");
        return 1;
    }

    char tmp_dir[] = "/tmp/kp_lean_diff_XXXXXX";
    if (!mkdtemp(tmp_dir)) {
        fprintf(stderr, "[FAIL] mkdtemp failed\n");
        return 1;
    }

    strvec_t cmds = {0};
    generate_vectors(&cmds);

    char in_path[512], out_path[512], cmd_buf[1536];
    snprintf(in_path, sizeof(in_path), "%s/vectors.txt", tmp_dir);
    snprintf(out_path, sizeof(out_path), "%s/lean_out.txt", tmp_dir);

    FILE *fin = fopen(in_path, "w");
    if (!fin) { fprintf(stderr, "[FAIL] Cannot write %s\n", in_path); return 1; }
    for (size_t i = 0; i < cmds.len; i++) fprintf(fin, "%s\n", cmds.lines[i]);
    fclose(fin);

    snprintf(cmd_buf, sizeof(cmd_buf), "cd formal && '%s' -o '%s/KomapressModel.olean' KomapressModel.lean", lean_bin, tmp_dir);
    if (system(cmd_buf) != 0) {
        fprintf(stderr, "[FAIL] Failed to compile formal/KomapressModel.lean\n");
        sv_free(&cmds);
        return 1;
    }

    snprintf(cmd_buf, sizeof(cmd_buf), "LEAN_PATH='%s' '%s' --run formal/LeanOracle.lean < '%s' > '%s'",
             tmp_dir, lean_bin, in_path, out_path);
    if (system(cmd_buf) != 0) {
        fprintf(stderr, "[FAIL] LeanOracle.lean execution failed\n");
        sv_free(&cmds);
        return 1;
    }

    FILE *fle = fopen(out_path, "r");
    if (!fle) { fprintf(stderr, "[FAIL] Cannot read %s\n", out_path); sv_free(&cmds); return 1; }
    size_t idx = 0, mismatches = 0;
    char lline[512], cline[512];
    while (fgets(lline, sizeof(lline), fle) && idx < cmds.len) {
        size_t n = strlen(lline);
        while (n > 0 && (lline[n - 1] == '\n' || lline[n - 1] == '\r')) lline[--n] = '\0';
        eval_c11_cmd(cmds.lines[idx], cline, sizeof(cline));
        if (strcmp(lline, cline) != 0) {
            if (mismatches < 10) {
                fprintf(stderr, "  [MISMATCH] #%zu `%s`: Lean='%s' vs C11='%s'\n",
                        idx, cmds.lines[idx], lline, cline);
            }
            mismatches++;
        }
        idx++;
    }
    fclose(fle);

    snprintf(cmd_buf, sizeof(cmd_buf), "rm -rf '%s'", tmp_dir);
    if (system(cmd_buf) != 0) {}

    int rc = 0;
    if (idx != cmds.len || mismatches > 0) {
        fprintf(stderr, "[FAIL] Layer 4 Lean 4 <-> C11 oracle: matched %zu/%zu, mismatches=%zu\n",
                idx, cmds.len, mismatches);
        rc = 1;
    } else {
        printf("[PASS] Layer 4 Lean 4 <-> C11 differential oracle: %zu/%zu EXACT matches (0 disagreements, %.2fs)\n",
               cmds.len, cmds.len, now_sec() - t0);
    }
    sv_free(&cmds);
    return rc;
}
