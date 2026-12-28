/*
 * Komapress Layer 2 Formal Verification: Dual-Solver (Z3 + cvc5) SMT-LIB2 Audit.
 *
 * Pure C11 runner that verifies:
 *   1. Non-vacuity (`formal/smt/nonvacuity_proofs.smt2`): every precondition set is SAT in Z3.
 *   2. Safety (`formal/smt/safety_proofs.smt2`): every negated safety property is independently
 *      UNSAT in BOTH Z3 and cvc5.
 *   3. Certified perturbation & headroom margins (`formal/smt/certified_margins.smt2`): Z3 Optimize
 *      returns exact optimal radii (delta_ring=218, delta_frame_gutter=5491, delta_overhang_air=340,
 *      delta_wrapper_nms=140, delta_photometry_rel=40).
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int count_checks(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "[FAIL] Cannot open %s\n", path);
        return -1;
    }
    int count = 0;
    char line[4096];
    while (fgets(line, sizeof(line), fp)) {
        if (strstr(line, "(check-sat)")) count++;
    }
    fclose(fp);
    return count;
}

static int run_solver_expect_all(
    const char *solver_cmd, const char *smt_path, const char *expected_word, int expected_n
) {
    char cmd[1024];
    int n = snprintf(cmd, sizeof(cmd), "%s < '%s' 2>&1", solver_cmd, smt_path);
    if (n <= 0 || (size_t)n >= sizeof(cmd)) return -1;

    FILE *pp = popen(cmd, "r");
    if (!pp) {
        fprintf(stderr, "[FAIL] popen failed for %s\n", solver_cmd);
        return -1;
    }
    int matched = 0, total = 0, bad = 0;
    char line[1024];
    while (fgets(line, sizeof(line), pp)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r' || line[len - 1] == ' ')) {
            line[--len] = '\0';
        }
        if (len == 0) continue;
        total++;
        if (strcmp(line, expected_word) == 0) {
            matched++;
        } else {
            if (bad < 5) fprintf(stderr, "  [MISMATCH] %s line %d: got '%s', expected '%s'\n", solver_cmd, total, line, expected_word);
            bad++;
        }
    }
    int st = pclose(pp);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        fprintf(stderr, "[FAIL] %s exited abnormally (status=%d)\n", solver_cmd, st);
        return -1;
    }
    if (bad > 0 || matched != expected_n || total != expected_n) {
        fprintf(stderr, "[FAIL] %s on %s: matched %d/%d (total=%d, bad=%d)\n",
                solver_cmd, smt_path, matched, expected_n, total, bad);
        return -1;
    }
    return 0;
}

static int run_certified_margins(const char *smt_path) {
    char cmd[1024];
    snprintf(cmd, sizeof(cmd), "z3 '%s' 2>&1", smt_path);
    FILE *pp = popen(cmd, "r");
    if (!pp) return -1;
    char buf[8192];
    size_t len = fread(buf, 1, sizeof(buf) - 1, pp);
    buf[len] = '\0';
    int st = pclose(pp);
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) {
        fprintf(stderr, "[FAIL] z3 optimize failed:\n%s\n", buf);
        return -1;
    }
    if (!strstr(buf, "(delta_ring 218)")
        || !strstr(buf, "(delta_frame_gutter 5491)")
        || !strstr(buf, "(delta_overhang_air 340)")
        || !strstr(buf, "(delta_wrapper_nms 140)")
        || !strstr(buf, "(delta_photometry_rel 40)")) {
        fprintf(stderr, "[FAIL] Certified margin mismatch:\n%s\n", buf);
        return -1;
    }
    return 0;
}

static int command_exists(const char *name) {
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "command -v %s >/dev/null 2>&1", name);
    return system(cmd) == 0;
}

int main(void) {
    double t0 = now_sec();
    const char *nonvac = "formal/smt/nonvacuity_proofs.smt2";
    const char *safety = "formal/smt/safety_proofs.smt2";
    const char *margins = "formal/smt/certified_margins.smt2";

    if (!command_exists("z3")) {
        fprintf(stderr, "[FAIL] z3 binary not found in PATH\n");
        return 1;
    }
    int has_cvc5 = command_exists("cvc5");
    const char *allow_no_cvc5 = getenv("KP_ALLOW_NO_CVC5");
    if (!has_cvc5 && !(allow_no_cvc5 && strcmp(allow_no_cvc5, "1") == 0)) {
        fprintf(stderr, "[FAIL] cvc5 binary not found in PATH (set KP_ALLOW_NO_CVC5=1 to override dual-solver check)\n");
        return 1;
    }
    int n_nonvac = count_checks(nonvac);
    int n_safety = count_checks(safety);
    if (n_nonvac <= 0 || n_safety <= 0 || n_nonvac != n_safety) {
        fprintf(stderr, "[FAIL] Invalid SMT proof counts: nonvac=%d safety=%d\n", n_nonvac, n_safety);
        return 1;
    }

    printf("=== Komapress Layer 2 Formal Verification (%s, %d proofs) ===\n",
           has_cvc5 ? "Z3 + cvc5 Dual-Solver" : "Z3", n_safety);

    if (run_solver_expect_all("z3 -in", nonvac, "sat", n_nonvac) != 0) return 1;
    printf("  [Z3 SAT]       Non-vacuity witnesses: %d/%d satisfiable\n", n_nonvac, n_nonvac);

    if (run_solver_expect_all("z3 -in", safety, "unsat", n_safety) != 0) return 1;
    printf("  [Z3 UNSAT]     Safety invariants:     %d/%d proven\n", n_safety, n_safety);

    if (has_cvc5) {
        if (run_solver_expect_all("cvc5 --lang=smt2", safety, "unsat", n_safety) != 0) return 1;
        printf("  [cvc5 UNSAT]   Dual cross-check:      %d/%d proven\n", n_safety, n_safety);
    }

    if (run_certified_margins(margins) != 0) return 1;
    printf("  [CERTIFIED]    Margins: ring=218 buckets | frame_vs_gutter=5491 | overhang_vs_air=340 | wrapper_vs_nms=140‰ | dark_vs_gray=40‰\n");

    printf("[PASS] Layer 2 SMT-LIB2 formal verification passed in %.2fs!\n", now_sec() - t0);
    return 0;
}
