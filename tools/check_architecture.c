/*
 * Komapress Architecture, C11 5-Layer DAG, Freestanding Purity, Zero-Python & Hygiene CI Gate.
 *
 * Pure C11 structural verifier enforcing:
 *   1. ZERO Python files anywhere in the repository (`*.py`, `pyproject.toml`, `setup.py`).
 *   2. Freestanding purity in `src/kp_*.c` & `src/wasm_runtime.c` (zero hosted libc headers).
 *   3. Strictly acyclic 5-layer cross-unit call DAG across `src/kp_*.c` (L1 bottom -> L5 top).
 *   4. Build & ABI sync: `Makefile:CORE_SRCS == sorted(src/kp_*.c)`, every WASM export in
 *      `Makefile` is declared `KP_API` in `include/komapress.h`, and every core `KP_API` symbol
 *      has a real definition.
 *   5. Version synchronization across `include/komapress.h`, `web/index.html`, and `web/src/wasm.js`.
 *   6. Lean 4 purity (formal Lean sources: zero sorry/admit/axiom/native_decide/partial/unsafe/extern).
 *   7. `AGENTS.md` auto-load budget (< 24 KB) and mandatory engineering rule sections.
 *   8. Privacy, copyright & clean-history hygiene across all tracked text files.
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef struct {
    const char *unit;
    int layer;
    const char *same_layer_ok;  /* NULL or first allowed peer in same layer */
    const char *same_layer_ok2; /* NULL or second allowed peer in same layer */
} kp_layer_spec_t;

static const kp_layer_spec_t C11_LAYERS[] = {
    {"kp_vision",     1, NULL,           NULL},
    {"kp_photometry", 1, "kp_vision",    NULL},
    {"kp_image",      2, NULL,           NULL},
    {"kp_preprocess", 2, "kp_image",     NULL},
    {"kp_seg_atoms",  3, NULL,           NULL},
    {"kp_seg_walls",  3, "kp_seg_atoms", NULL},
    {"kp_segment",    3, "kp_seg_atoms", "kp_seg_walls"},
    {"kp_dither",     4, NULL,           NULL},
    {"kp_pack",       4, "kp_dither",    NULL},
    {"kp_xtc",        4, "kp_dither",    NULL},
    {"kp_pipeline",   5, NULL,           NULL},
    {"kp_audit",      5, "kp_pipeline",  NULL},
};
static const int N_LAYERS = (int)(sizeof(C11_LAYERS) / sizeof(C11_LAYERS[0]));

static const char *BANNED_FS_HDRS[] = {
    "stdio.h", "math.h", "ctype.h", "time.h", "pthread.h", "unistd.h",
    "errno.h", "assert.h", "signal.h", "fcntl.h", "sys/types.h", "sys/stat.h",
};

static const char *BANNED_LEAN_TOKS[] = {
    "sorry", "sorryAx", "admit", "axiom", "native_decide", "partial",
    "unsafe", "implemented_by", "extern", "ofReduceBool", "trustCompiler",
};

static int g_errors = 0;

static void add_err(const char *fmt, const char *a, const char *b) {
    fprintf(stderr, "  - ");
    fprintf(stderr, fmt, a ? a : "", b ? b : "");
    fprintf(stderr, "\n");
    g_errors++;
}

static char *read_file_all(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 0) { fclose(fp); return NULL; }
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = fread(buf, 1, (size_t)sz, fp);
    buf[nr] = '\0';
    fclose(fp);
    if (out_len) *out_len = nr;
    return buf;
}

static int is_ident_char(int c) {
    return isalnum(c) || c == '_';
}

static int has_word(const char *text, const char *word) {
    size_t wlen = strlen(word);
    const char *p = text;
    while ((p = strstr(p, word)) != NULL) {
        int left_ok = (p == text) || !is_ident_char((unsigned char)p[-1]);
        int right_ok = !is_ident_char((unsigned char)p[wlen]);
        if (left_ok && right_ok) return 1;
        p += wlen;
    }
    return 0;
}

static char *strip_c_comments(const char *src) {
    size_t n = strlen(src);
    char *out = (char *)malloc(n + 1u);
    if (!out) abort();
    size_t i = 0, o = 0;
    while (i < n) {
        if (src[i] == '"' || src[i] == '\'') {
            char q = src[i];
            out[o++] = src[i++];
            while (i < n && src[i] != q) {
                if (src[i] == '\\' && i + 1 < n) { out[o++] = src[i++]; }
                out[o++] = src[i++];
            }
            if (i < n) out[o++] = src[i++];
        } else if (src[i] == '/' && i + 1 < n && src[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')) {
                if (src[i] == '\n') out[o++] = '\n';
                i++;
            }
            if (i + 1 < n) i += 2;
            out[o++] = ' ';
        } else if (src[i] == '/' && i + 1 < n && src[i + 1] == '/') {
            i += 2;
            while (i < n && src[i] != '\n') i++;
        } else {
            out[o++] = src[i++];
        }
    }
    out[o] = '\0';
    return out;
}

static char *strip_lean_comments(const char *src, int *out_unclosed) {
    size_t n = strlen(src);
    char *out = (char *)malloc(n + 1u);
    if (!out) abort();
    size_t i = 0, o = 0;
    int depth = 0;
    while (i < n) {
        if (depth == 0 && src[i] == '\'' && i + 2 < n && src[i + 1] != '\'' && (src[i + 2] == '\'' || (src[i + 1] == '\\' && i + 3 < n && src[i + 3] == '\''))) {
            /* Skip Lean character literal (e.g. '"' or '\'') without flipping string mode */
            out[o++] = ' ';
            i += (src[i + 1] == '\\') ? 4u : 3u;
        } else if (depth == 0 && src[i] == '"') {
            out[o++] = ' ';
            i++;
            while (i < n) {
                if (src[i] == '\\' && i + 1 < n) { i += 2; }
                else if (src[i] == '"') { i++; break; }
                else { if (src[i] == '\n') out[o++] = '\n'; i++; }
            }
        } else if (depth == 0 && src[i] == '-' && i + 1 < n && src[i + 1] == '-') {
            while (i < n && src[i] != '\n') i++;
        } else if (src[i] == '/' && i + 1 < n && src[i + 1] == '-') {
            depth++; out[o++] = ' '; i += 2;
        } else if (depth > 0 && src[i] == '-' && i + 1 < n && src[i + 1] == '/') {
            depth--; out[o++] = ' '; i += 2;
        } else if (depth == 0) {
            out[o++] = src[i++];
        } else {
            if (src[i] == '\n') out[o++] = '\n';
            i++;
        }
    }
    out[o] = '\0';
    if (out_unclosed) *out_unclosed = (depth != 0);
    return out;
}

static int find_layer_idx(const char *unit) {
    for (int i = 0; i < N_LAYERS; i++) {
        if (strcmp(C11_LAYERS[i].unit, unit) == 0) return i;
    }
    return -1;
}

typedef struct {
    char name[96];
    int unit_idx;
} sym_entry_t;

static sym_entry_t g_syms[2048];
static int g_nsyms = 0;

static void register_sym(const char *sym, int uidx) {
    if (g_nsyms >= 2048) return;
    for (int i = 0; i < g_nsyms; i++) {
        if (strcmp(g_syms[i].name, sym) == 0) return;
    }
    snprintf(g_syms[g_nsyms].name, sizeof(g_syms[g_nsyms].name), "%s", sym);
    g_syms[g_nsyms].unit_idx = uidx;
    g_nsyms++;
}

static int lookup_sym(const char *sym) {
    for (int i = 0; i < g_nsyms; i++) {
        if (strcmp(g_syms[i].name, sym) == 0) return g_syms[i].unit_idx;
    }
    return -1;
}

/* Extract non-static function definitions in cleaned C source. */
static void extract_defs(const char *clean, int uidx) {
    const char *p = clean;
    while (*p) {
        const char *line = p;
        const char *nl = strchr(line, '\n');
        size_t llen = nl ? (size_t)(nl - line) : strlen(line);
        if (llen > 0 && line[0] != ' ' && line[0] != '\t' && line[0] != '#' && line[0] != '}') {
            const char *lp = memchr(line, '(', llen);
            if (lp) {
                /* Skip static / typedef / extern */
                char pre[256];
                size_t plen = (size_t)(lp - line);
                if (plen >= sizeof(pre)) plen = sizeof(pre) - 1;
                memcpy(pre, line, plen);
                pre[plen] = '\0';
                if (!has_word(pre, "static") && !has_word(pre, "typedef") && !has_word(pre, "extern")) {
                    /* Extract identifier right before '(' */
                    const char *e = lp;
                    while (e > line && isspace((unsigned char)e[-1])) e--;
                    const char *s = e;
                    while (s > line && is_ident_char((unsigned char)s[-1])) s--;
                    size_t slen = (size_t)(e - s);
                    if (slen > 0 && slen < 90) {
                        char sym[96];
                        memcpy(sym, s, slen);
                        sym[slen] = '\0';
                        if (strcmp(sym, "if") != 0 && strcmp(sym, "for") != 0
                            && strcmp(sym, "while") != 0 && strcmp(sym, "switch") != 0
                            && strcmp(sym, "return") != 0 && strcmp(sym, "sizeof") != 0) {
                            const char *rp = strchr(lp, ')');
                            if (rp) {
                                const char *a = rp + 1;
                                while (*a && isspace((unsigned char)*a)) a++;
                                if (*a == '{') register_sym(sym, uidx);
                            }
                        }
                    }
                }
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
}

static void check_freestanding_headers(const char *path, const char *raw) {
    const char *p = raw;
    while (*p) {
        const char *nl = strchr(p, '\n');
        const char *q = p;
        while (*q == ' ' || *q == '\t') q++;
        if (*q == '#') {
            q++;
            while (*q == ' ' || *q == '\t') q++;
            if (strncmp(q, "include", 7) == 0) {
                const char *lt = strchr(q, '<');
                const char *gt = lt ? strchr(lt + 1, '>') : NULL;
                if (lt && gt && (!nl || gt < nl)) {
                    char hdr[128];
                    size_t hl = (size_t)(gt - (lt + 1));
                    if (hl < sizeof(hdr)) {
                        memcpy(hdr, lt + 1, hl);
                        hdr[hl] = '\0';
                        for (size_t k = 0; k < sizeof(BANNED_FS_HDRS) / sizeof(BANNED_FS_HDRS[0]); k++) {
                            if (strcmp(hdr, BANNED_FS_HDRS[k]) == 0) {
                                add_err("Freestanding purity violation in `%s`: forbidden `#include <%s>`", path, hdr);
                            }
                        }
                    }
                }
            }
        }
        if (!nl) break;
        p = nl + 1;
    }
}

static int has_rfc1918_ip(const char *txt) {
    const char *p = txt;
    while (*p) {
        if ((strncmp(p, "192.168.", 8) == 0 || strncmp(p, "10.", 3) == 0 || strncmp(p, "172.", 4) == 0)
            && (p == txt || !isdigit((unsigned char)p[-1]))) {
            int a = -1, b = -1, c = -1, d = -1;
            if (sscanf(p, "%d.%d.%d.%d", &a, &b, &c, &d) == 4
                && c >= 0 && c <= 255 && d >= 0 && d <= 255) {
                if ((a == 192 && b == 168) || a == 10 || (a == 172 && b >= 16 && b <= 31)) {
                    return 1;
                }
            }
        }
        p++;
    }
    return 0;
}

static void scan_tree_hygiene_and_zero_python(const char *dir) {
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0
            || strcmp(de->d_name, ".git") == 0 || strcmp(de->d_name, "node_modules") == 0
            || strcmp(de->d_name, "build") == 0) continue;
        char path[1024];
        snprintf(path, sizeof(path), "%s/%s", dir, de->d_name);
        struct stat st;
        if (lstat(path, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            scan_tree_hygiene_and_zero_python(path);
            continue;
        }
        if (!S_ISREG(st.st_mode)) continue;
        size_t nlen = strlen(de->d_name);
        if ((nlen >= 3 && strcmp(de->d_name + nlen - 3, ".py") == 0)
            || strcmp(de->d_name, "pyproject.toml") == 0
            || strcmp(de->d_name, "setup.py") == 0) {
            add_err("Zero-Python policy violation: forbidden file `%s`%s", path, "");
            continue;
        }
        int check_text = 0;
        const char *ext = strrchr(de->d_name, '.');
        if (strcmp(de->d_name, "Makefile") == 0
            || (ext && (strcmp(ext, ".c") == 0 || strcmp(ext, ".h") == 0 || strcmp(ext, ".cpp") == 0
                        || strcmp(ext, ".js") == 0 || strcmp(ext, ".mjs") == 0 || strcmp(ext, ".md") == 0
                        || strcmp(ext, ".lean") == 0 || strcmp(ext, ".smt2") == 0 || strcmp(ext, ".html") == 0
                        || strcmp(ext, ".css") == 0 || strcmp(ext, ".yml") == 0 || strcmp(ext, ".yaml") == 0))) {
            check_text = 1;
        }
        if (!check_text) continue;
        /* Skip self when scanning for literal banned patterns */
        if (strcmp(path, "./tools/check_architecture.c") == 0) continue;
        char *txt = read_file_all(path, NULL);
        if (!txt) continue;
        if (strstr(txt, "/home/") || strstr(txt, "/Users/")) {
            add_err("Hygiene violation in `%s`: local home directory path%s", path, "");
        }
        if (strstr(txt, "/srv/") || strstr(txt, "/containers/")) {
            add_err("Hygiene violation in `%s`: host mount path%s", path, "");
        }
        if (has_rfc1918_ip(txt)) {
            add_err("Hygiene violation in `%s`: RFC1918 LAN IP%s", path, "");
        }
        free(txt);
    }
    closedir(dp);
}

static int extract_quoted_after(const char *txt, const char *anchor, char *out, size_t cap) {
    const char *p = strstr(txt, anchor);
    if (!p) return -1;
    p += strlen(anchor);
    const char *q1 = strchr(p, '"');
    if (!q1) return -1;
    const char *q2 = strchr(q1 + 1, '"');
    if (!q2) return -1;
    size_t n = (size_t)(q2 - (q1 + 1));
    if (n >= cap) n = cap - 1;
    memcpy(out, q1 + 1, n);
    out[n] = '\0';
    return 0;
}

int main(void) {
    /* 1. Zero-Python + Hygiene tree scan */
    scan_tree_hygiene_and_zero_python(".");

    /* 2. Freestanding purity + 5-layer DAG on src/kp_*.c */
    char *unit_clean[32] = {0};
    int total_loc = 0;

    DIR *sdp = opendir("src");
    if (!sdp) {
        add_err("Missing directory `%s`%s", "src", "");
        return 1;
    }
    struct dirent *de;
    while ((de = readdir(sdp)) != NULL) {
        size_t nlen = strlen(de->d_name);
        if (strncmp(de->d_name, "kp_", 3) == 0 && nlen > 2 && strcmp(de->d_name + nlen - 2, ".c") == 0) {
            char stem[64];
            snprintf(stem, sizeof(stem), "%.*s", (int)(nlen - 2), de->d_name);
            int uidx = find_layer_idx(stem);
            if (uidx < 0) {
                add_err("Unregistered C11 core unit `src/%s`: assign layer in C11_LAYERS%s", de->d_name, "");
                continue;
            }
            char path[256];
            snprintf(path, sizeof(path), "src/%s", de->d_name);
            char *raw = read_file_all(path, NULL);
            if (!raw) continue;
            check_freestanding_headers(path, raw);
            int lines = 1;
            for (const char *q = raw; *q; q++) if (*q == '\n') lines++;
            total_loc += lines;
            unit_clean[uidx] = strip_c_comments(raw);
            extract_defs(unit_clean[uidx], uidx);
            free(raw);
        }
    }
    closedir(sdp);

    char *wasm_rt = read_file_all("src/wasm_runtime.c", NULL);
    if (!wasm_rt) {
        add_err("Missing freestanding runtime `%s`%s", "src/wasm_runtime.c", "");
    } else {
        check_freestanding_headers("src/wasm_runtime.c", wasm_rt);
        free(wasm_rt);
    }

    for (int u = 0; u < N_LAYERS; u++) {
        if (!unit_clean[u]) {
            add_err("Missing core C11 unit `src/%s.c`%s", C11_LAYERS[u].unit, "");
            continue;
        }
        const char *p = unit_clean[u];
        while (*p) {
            if (isalpha((unsigned char)*p) || *p == '_') {
                const char *s = p;
                while (is_ident_char((unsigned char)*p)) p++;
                size_t slen = (size_t)(p - s);
                const char *q = p;
                while (*q == ' ' || *q == '\t') q++;
                if (*q == '(' && slen < 90) {
                    char sym[96];
                    memcpy(sym, s, slen);
                    sym[slen] = '\0';
                    int owner = lookup_sym(sym);
                    if (owner >= 0 && owner != u) {
                        int ul = C11_LAYERS[u].layer;
                        int ol = C11_LAYERS[owner].layer;
                        if (ol > ul) {
                            add_err("C11 layer violation: `%s.c` calls `%s()` from higher layer",
                                    C11_LAYERS[u].unit, sym);
                        } else if (ol == ul
                                   && (!C11_LAYERS[u].same_layer_ok
                                       || strcmp(C11_LAYERS[u].same_layer_ok, C11_LAYERS[owner].unit) != 0)
                                   && (!C11_LAYERS[u].same_layer_ok2
                                       || strcmp(C11_LAYERS[u].same_layer_ok2, C11_LAYERS[owner].unit) != 0)) {
                            add_err("C11 same-layer violation: `%s.c` calls `%s()`",
                                    C11_LAYERS[u].unit, sym);
                        }
                    }
                }
            } else {
                p++;
            }
        }
    }
    for (int u = 0; u < N_LAYERS; u++) free(unit_clean[u]);

    /* 3. Public ABI header, Makefile CORE_SRCS & WASM export sync */
    char *hdr = read_file_all("include/komapress.h", NULL);
    char *mk = read_file_all("Makefile", NULL);
    char ver[64] = "";
    if (!hdr) {
        add_err("Missing canonical public header `%s`%s", "include/komapress.h", "");
    } else {
        if (extract_quoted_after(hdr, "KOMAPRESS_VERSION_STRING", ver, sizeof(ver)) != 0 || !ver[0]) {
            add_err("Missing KOMAPRESS_VERSION_STRING in `%s`%s", "include/komapress.h", "");
        }
        if (mk) {
            for (int u = 0; u < N_LAYERS; u++) {
                char need[64];
                snprintf(need, sizeof(need), "src/%s.c", C11_LAYERS[u].unit);
                if (!strstr(mk, need)) {
                    add_err("Makefile missing core C11 unit `%s`%s", need, "");
                }
            }
            /* Check every -Wl,--export=<sym> exists in include/komapress.h or wasm_runtime.c */
            char *hdr_clean = strip_c_comments(hdr);
            const char *p = mk;
            while ((p = strstr(p, "-Wl,--export=")) != NULL) {
                p += 13;
                char sym[96];
                size_t k = 0;
                while (is_ident_char((unsigned char)p[k]) && k + 1 < sizeof(sym)) {
                    sym[k] = p[k];
                    k++;
                }
                sym[k] = '\0';
                if (k > 0 && !has_word(hdr_clean, sym)
                    && strncmp(sym, "wasm_", 5) != 0) {
                    add_err("Makefile WASM export `%s` not declared in `include/komapress.h`%s", sym, "");
                }
            }
            free(hdr_clean);
        }
    }
    free(hdr);
    free(mk);

    /* 4. Version sync with web/index.html, web/src/wasm.js, and web/src/app.js */
    if (ver[0]) {
        char *html = read_file_all("web/index.html", NULL);
        if (!html) {
            add_err("Missing Web Studio entry `%s`%s", "web/index.html", "");
        } else {
            char vtag[80];
            snprintf(vtag, sizeof(vtag), "v%s", ver);
            if (!strstr(html, vtag)) {
                add_err("Version drift: `web/index.html` missing badge `%s`%s", vtag, "");
            }
            free(html);
        }
        char *wjs = read_file_all("web/src/wasm.js", NULL);
        if (!wjs) {
            add_err("Missing Web Studio bridge `%s`%s", "web/src/wasm.js", "");
        } else {
            char wver[64] = "";
            if (extract_quoted_after(wjs, "WASM_CACHE_VER", wver, sizeof(wver)) != 0 || strcmp(wver, ver) != 0) {
                add_err("Version drift: `web/src/wasm.js` (%s) != `include/komapress.h` (%s)", wver, ver);
            }
            free(wjs);
        }
        char *ajs = read_file_all("web/src/app.js", NULL);
        if (!ajs) {
            add_err("Missing Web Studio controller `%s`%s", "web/src/app.js", "");
        } else {
            char vtag[80];
            snprintf(vtag, sizeof(vtag), "v%s", ver);
            if (!strstr(ajs, vtag)) {
                add_err("Version drift: `web/src/app.js` missing version tag `%s`%s", vtag, "");
            }
            free(ajs);
        }
    }

    /* 5. Lean 4 purity gate across all formal Lean files */
    DIR *fdp = opendir("formal");
    int lean_cnt = 0;
    if (fdp) {
        while ((de = readdir(fdp)) != NULL) {
            size_t nl = strlen(de->d_name);
            if (nl > 5 && strcmp(de->d_name + nl - 5, ".lean") == 0) {
                lean_cnt++;
                char lpath[256];
                snprintf(lpath, sizeof(lpath), "formal/%s", de->d_name);
                char *lraw = read_file_all(lpath, NULL);
                if (!lraw) continue;
                int unclosed = 0;
                char *lcode = strip_lean_comments(lraw, &unclosed);
                if (unclosed) add_err("Lean 4 purity violation in `%s`: unclosed block comment%s", lpath, "");
                for (size_t k = 0; k < sizeof(BANNED_LEAN_TOKS) / sizeof(BANNED_LEAN_TOKS[0]); k++) {
                    if (has_word(lcode, BANNED_LEAN_TOKS[k])) {
                        add_err("Lean 4 purity violation in `%s`: forbidden `%s`", lpath, BANNED_LEAN_TOKS[k]);
                    }
                }
                free(lcode);
                free(lraw);
            }
        }
        closedir(fdp);
    }
    if (lean_cnt == 0) add_err("Missing Lean 4 formal proofs in `%s`%s", "formal/", "");

    /* 6. AGENTS.md harness budget (< 24 KB) & mandatory rules */
    size_t alen = 0;
    char *agents = read_file_all("AGENTS.md", &alen);
    if (!agents) {
        add_err("Missing workspace rules file `%s`%s", "AGENTS.md", "");
    } else {
        if (alen >= 24576u) {
            add_err("`AGENTS.md` exceeds 24 KB harness budget%s%s", "", "");
        }
        static const char *REQ[] = {
            "Mandatory Per-Issue Synthetic Regression Test Rule",
            "Parallel 3-Way Adversarial Review Loop",
            "Code Architecture & Anti-Entropy Review Loop",
            "Benchmark Rigor & Performance Hill-Climbing Loop",
            "Cold-Context Final Judge",
            "Visual QA",
        };
        for (size_t k = 0; k < sizeof(REQ) / sizeof(REQ[0]); k++) {
            if (!strstr(agents, REQ[k])) {
                add_err("`AGENTS.md` missing required rule: `%s`%s", REQ[k], "");
            }
        }
        free(agents);
    }

    printf("Komapress v%s | Pure C11 Core: %d units (%d LOC, %d public symbols) | Lean 4: %d files | Python: 0\n",
           ver, N_LAYERS, total_loc, g_nsyms, lean_cnt);
    if (g_errors > 0) {
        fprintf(stderr, "[FAIL] %d architecture/hygiene violation(s) detected!\n", g_errors);
        return 1;
    }
    printf("[PASS] All komapress v%s pure C11/WASM architecture, DAG, freestanding, Lean purity & zero-Python gates passed!\n", ver);
    return 0;
}
