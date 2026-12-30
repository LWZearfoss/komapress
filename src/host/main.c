/*
 * Komapress Standalone Pure C11 CLI.
 *
 * Commands:
 *   komapress encode <input.cbz|epub|dir|image> -o <out.xtc|xtch|cbz|epub> [options]
 *   komapress inspect <volume.xtc|xtch> [--json]
 *   komapress audit <image> [--device eego-a4] [--rtl|--ltr] [--json]
 *   komapress devices
 *   komapress version
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "komapress.h"

static void print_usage(FILE *fp) {
    fprintf(fp,
        "komapress %s — Hybrid Neural-Symbolic Manga-to-E-Ink Engine (C11)\n\n"
        "Usage:\n"
        "  komapress encode <input1> [<input2> ...] -o <output.xtc|xtch|cbz|epub> [options]\n"
        "  komapress inspect <volume.xtc|xtch> [--json]\n"
        "  komapress audit <image> [--device SLUG] [--model PATH] [--backend AUTO|OV|ORT] [--device-ml DEV] [--rtl|--ltr] [--json]\n"
        "  komapress devices\n"
        "  komapress version\n\n"
        "Encode Options:\n"
        "  -o, --output PATH          Output .xtc, .xtch, .cbz, or .epub volume path\n"
        "  --format FMT               Explicit output format: xtc|xtch|cbz|epub (default: inferred from -o)\n"
        "  --device SLUG              Device preset (default: eego-a4; see `komapress devices`)\n"
        "  --width N --height N       Explicit viewport pixels (clears preset bezel insets)\n"
        "  --bit-depth 1|2            1-bit XTG (default) or 2-bit XTH\n"
        "  --dither MODE              floyd|ostro|atkinson|hybrid|hybrid_ostro\n"
        "  --layout MODE              smart_panels|landscape_halves|whole\n"
        "  --spread-mode MODE         split|upright|auto_rotate (default: split)\n"
        "  --keep-cover-upright       Keep page 0 upright without splitting/rotation\n"
        "  --no-descreen              Disable halftone Moire suppression\n"
        "  --no-flat-field            Disable spine-shadow illumination flat-fielding\n"
        "  --no-contrast-color        Disable contrast-preserving color decolorization\n"
        "  --typography-pack          Enable typography-aware zoom floors\n"
        "  --xth-levels L0,L1,L2,L3   Custom 4-level panel reflectance calibration\n"
        "  --rtl | --ltr              Reading direction (default: --rtl)\n"
        "  --title STR --author STR   Volume title and author metadata\n"
        "  --publisher STR --lang STR Volume publisher and ISO language code (default: en)\n"
        "  --workers N                Parallel page worker threads (1..16, default: 4)\n"
        "  --cache-dir DIR            Persistent chapter cache directory (.xtc/.xtch)\n"
        "  --model PATH               RTMDet-Ins-960 ONNX model path\n"
        "  --backend auto|openvino|ort Native ML runtime backend selection\n"
        "  --device-ml DEV            Accelerator: AUTO|NPU|GPU|CPU|COREML|CUDA\n"
        "  --progress-bar             Stamp reading progress bar\n"
        "  --page-numbers             Stamp synthetic page numbers\n"
        "  --skip-blank               Drop blank separator pages\n"
        "  --                         End of options\n",
        KOMAPRESS_VERSION_STRING);
}

static int parse_dither_mode(const char *s) {
    if (strcmp(s, "floyd") == 0) return 0;
    if (strcmp(s, "ostromoukhov") == 0 || strcmp(s, "ostro") == 0) return 1;
    if (strcmp(s, "atkinson") == 0) return 2;
    if (strcmp(s, "hybrid") == 0 || strcmp(s, "hybrid_floyd") == 0) return 3;
    if (strcmp(s, "hybrid_ostro") == 0) return 4;
    return -1;
}

static int parse_layout_mode(const char *s) {
    if (strcmp(s, "smart_panels") == 0) return 0;
    if (strcmp(s, "landscape_halves") == 0) return 1;
    if (strcmp(s, "whole") == 0) return 2;
    return -1;
}

static int parse_spread_mode(const char *s) {
    if (strcmp(s, "split") == 0) return 0;
    if (strcmp(s, "upright") == 0) return 1;
    if (strcmp(s, "auto_rotate") == 0 || strcmp(s, "auto-rotate") == 0) return 2;
    return -1;
}

static int parse_output_format(const char *s) {
    if (!s || !s[0]) return -1;
    char lo[16];
    size_t n = strlen(s);
    if (n >= sizeof(lo)) return -1;
    for (size_t i = 0; i < n; i++) lo[i] = (char)tolower((unsigned char)s[i]);
    lo[n] = '\0';
    if (strcmp(lo, "xtc") == 0) return 0;
    if (strcmp(lo, "xtch") == 0) return 1;
    if (strcmp(lo, "cbz") == 0) return 2;
    if (strcmp(lo, "epub") == 0) return 3;
    return -1;
}

static int infer_output_format_from_path(const char *path) {
    if (!path) return -1;
    const char *dot = strrchr(path, '.');
    if (!dot || !dot[1]) return -1;
    return parse_output_format(dot + 1);
}

static int valid_ml_backend_pref(const char *s) {
    if (!s || !s[0]) return 0;
    char lo[32];
    size_t n = strlen(s);
    if (n >= sizeof(lo)) return 0;
    for (size_t i = 0; i < n; i++) lo[i] = (char)tolower((unsigned char)s[i]);
    lo[n] = '\0';
    return strcmp(lo, "auto") == 0 || strcmp(lo, "openvino") == 0
        || strcmp(lo, "ov") == 0 || strcmp(lo, "ort") == 0
        || strcmp(lo, "onnxruntime") == 0;
}

static int parse_strict_int(const char *s, int lo, int hi, int *out) {
    if (!s || !s[0]) return -1;
    if (isspace((unsigned char)s[0])) return -1;
    errno = 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -1;
    if (v < (long)lo || v > (long)hi) return -1;
    *out = (int)v;
    return 0;
}

static int parse_xth_levels(const char *s, float out4[4]) {
    if (!s || !s[0]) return -1;
    char *end = NULL;
    const char *p = s;
    for (int i = 0; i < 4; i++) {
        if (!*p || isspace((unsigned char)*p)) return -1;
        errno = 0;
        double dv = strtod(p, &end);
        if (errno != 0 || end == p) return -1;
        if (i < 3) {
            if (*end != ',') return -1;
            p = end + 1;
        } else if (*end != '\0') {
            return -1;
        }
        if (!(dv >= 0.0 && dv <= 255.0)) return -1;
        float f = (float)dv;
        if (!(f >= 0.0f && f <= 255.0f)) return -1;
        if (i > 0 && !(f > out4[i - 1])) return -1;
        out4[i] = f;
    }
    return 0;
}

static void path_chapter_title_c(const char *path, char *out, size_t cap) {
    if (!path || !out || cap == 0u) return;
    size_t len = strlen(path);
    /* Strip trailing slashes/backslashes (e.g. "./ch01/" -> "ch01") */
    while (len > 1u && (path[len - 1u] == '/' || path[len - 1u] == '\\')) len--;
    size_t start = len;
    while (start > 0u && path[start - 1u] != '/' && path[start - 1u] != '\\') start--;
    size_t blen = len - start;
    /* Strip known archive extensions (.cbz/.zip/.epub) cleanly for chapter titles */
    if (blen > 4u) {
        const char *tail4 = path + start + blen - 4u;
        if ((tail4[0] == '.') && ((tolower((unsigned char)tail4[1]) == 'c' && tolower((unsigned char)tail4[2]) == 'b' && tolower((unsigned char)tail4[3]) == 'z')
                                  || (tolower((unsigned char)tail4[1]) == 'z' && tolower((unsigned char)tail4[2]) == 'i' && tolower((unsigned char)tail4[3]) == 'p'))) {
            blen -= 4u;
        }
    }
    if (blen > 5u) {
        const char *tail5 = path + start + blen - 5u;
        if (tail5[0] == '.' && tolower((unsigned char)tail5[1]) == 'e' && tolower((unsigned char)tail5[2]) == 'p'
            && tolower((unsigned char)tail5[3]) == 'u' && tolower((unsigned char)tail5[4]) == 'b') {
            blen -= 5u;
        }
    }
    if (blen == 0u) {
        snprintf(out, cap, "%s", path);
        return;
    }
    if (blen >= cap) blen = cap - 1u;
    memcpy(out, path + start, blen);
    out[blen] = '\0';
}

static int valid_ml_device_pref(const char *s) {
    if (!s || !s[0]) return 0;
    char up[32];
    size_t n = strlen(s);
    if (n >= sizeof(up)) return 0;
    for (size_t i = 0; i < n; i++) up[i] = (char)toupper((unsigned char)s[i]);
    up[n] = '\0';
    return strcmp(up, "AUTO") == 0 || strcmp(up, "NPU") == 0
        || strcmp(up, "GPU") == 0 || strcmp(up, "CPU") == 0
        || strcmp(up, "COREML") == 0 || strcmp(up, "CUDA") == 0
        || strncmp(up, "GPU.", 4) == 0;
}

static int apply_device_preset(const char *slug, kp_config_t *cfg) {
    kp_device_preset_t p;
    if (kp_get_device_preset(slug, &p) != 0) {
        fprintf(stderr, "Error: unknown device preset '%s' (run `komapress devices`)\n", slug);
        return -1;
    }
    cfg->width = p.width;
    cfg->height = p.height;
    for (int i = 0; i < 4; i++) cfg->bezel_insets[i] = p.bezel_insets[i];
    cfg->footer_corner_pad = p.footer_corner_pad;
    /* Align packing zoom tier with physical display width (inches), matching Web Studio presets:
     * <3.2" pocket/phone (CrossPoint, BOOX Palma), 3.2"-4.6" mid e-readers (Paperwhite/Libra),
     * >=4.6" tankobon+ tablets (Kobo Sage, Kindle Scribe, reMarkable). */
    double width_in = (p.ppi > 0) ? ((double)p.width / (double)p.ppi) : 2.3;
    if (width_in >= 4.6) {
        cfg->target_zoom = 1.18f;
        cfg->max_zoom = 1.75f;
        cfg->min_solo_ratio = 0.52f;
        cfg->panel_gap = 10;
        cfg->gamma = 1.04;
    } else if (width_in >= 3.2) {
        cfg->target_zoom = 1.32f;
        cfg->max_zoom = 2.15f;
        cfg->min_solo_ratio = 0.56f;
        cfg->panel_gap = 10;
        cfg->gamma = 1.04;
    } else {
        cfg->target_zoom = 1.48f;
        cfg->max_zoom = 2.45f;
        cfg->min_solo_ratio = 0.61f;
        cfg->panel_gap = 12;
        cfg->gamma = 1.06;
    }
    return 0;
}

static int cmd_devices(void) {
    int n = kp_device_preset_count();
    printf("%-16s %-28s %9s %5s  %s\n", "SLUG", "NAME", "SIZE", "PPI", "BEZEL INSETS");
    for (int i = 0; i < n; i++) {
        kp_device_preset_t p;
        if (kp_get_device_preset_by_index(i, &p) == 0) {
            printf("%-16s %-28s %4dx%-4d %5d  %d,%d,%d,%d (corner=%d)\n",
                   p.slug, p.name, p.width, p.height, p.ppi,
                   p.bezel_insets[0], p.bezel_insets[1], p.bezel_insets[2], p.bezel_insets[3],
                   p.footer_corner_pad);
        }
    }
    return 0;
}

static void print_json_escaped(const char *s) {
    putchar('"');
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            if (c == '"') fputs("\\\"", stdout);
            else if (c == '\\') fputs("\\\\", stdout);
            else if (c == '\b') fputs("\\b", stdout);
            else if (c == '\f') fputs("\\f", stdout);
            else if (c == '\n') fputs("\\n", stdout);
            else if (c == '\r') fputs("\\r", stdout);
            else if (c == '\t') fputs("\\t", stdout);
            else if (c < 0x20u) printf("\\u%04x", (unsigned)c);
            else putchar((int)c);
        }
    }
    putchar('"');
}

static int cmd_inspect(int argc, char **argv) {
    const char *path = NULL;
    int as_json = 0;
    int end_opts = 0;
    for (int i = 2; i < argc; i++) {
        if (!end_opts && (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0)) {
            printf("Usage: komapress inspect <volume.xtc|xtch> [--json]\n");
            return 0;
        } else if (!end_opts && strcmp(argv[i], "--") == 0) end_opts = 1;
        else if (!end_opts && strcmp(argv[i], "--json") == 0) as_json = 1;
        else if (!end_opts && argv[i][0] == '-') {
            fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
            return 1;
        } else if (!path) {
            path = argv[i];
        } else {
            fprintf(stderr, "Error: unexpected argument '%s'\n", argv[i]);
            return 1;
        }
    }
    if (!path) { fprintf(stderr, "Usage: komapress inspect <volume.xtc|xtch> [--json]\n"); return 1; }
    kp_xtc_info_t info;
    kp_xtc_chapter_t *chaps = NULL;
    int n_chaps = 0;
    if (kp_xtc_inspect_file(path, &info, &chaps, &n_chaps) != 0) {
        fprintf(stderr, "Error: invalid or unreadable XTC/XTCH file '%s'\n", path);
        return 1;
    }
    if (as_json) {
        printf("{\"bit_depth\":%d,\"rtl\":%s,\"width\":%d,\"height\":%d,\"pages\":%d,\"title\":",
               info.bit_depth, info.read_direction ? "true" : "false", info.width, info.height, info.page_count);
        print_json_escaped(info.title);
        fputs(",\"author\":", stdout);
        print_json_escaped(info.author);
        fputs(",\"publisher\":", stdout);
        print_json_escaped(info.publisher);
        fputs(",\"language\":", stdout);
        print_json_escaped(info.language);
        fputs(",\"chapters\":[", stdout);
        for (int i = 0; i < n_chaps; i++) {
            if (i) putchar(',');
            fputs("{\"name\":", stdout);
            print_json_escaped(chaps[i].name);
            printf(",\"start_page\":%d,\"end_page\":%d}", chaps[i].start_page, chaps[i].end_page);
        }
        printf("]}\n");
    } else {
        printf("File:       %s\n", path);
        printf("Format:     %d-bit %s (%s)\n", info.bit_depth, info.bit_depth == 1 ? "XTC" : "XTCH", info.read_direction ? "RTL" : "LTR");
        printf("Dimensions: %dx%d\n", info.width, info.height);
        printf("Pages:      %d\n", info.page_count);
        printf("Title:      %s\n", info.title);
        if (info.author[0]) printf("Author:     %s\n", info.author);
        printf("Chapters:   %d\n", n_chaps);
        for (int i = 0; i < n_chaps; i++) {
            printf("  %2d. %-40s pages %d..%d\n", i + 1, chaps[i].name, chaps[i].start_page, chaps[i].end_page);
        }
    }
    free(chaps);
    return 0;
}

static int cmd_encode(int argc, char **argv) {
    kp_config_t cfg;
    kp_config_default(&cfg);
    (void)apply_device_preset("eego-a4", &cfg);
    cfg.dither_mode = 4; /* hybrid_ostro */

    const char **inputs = (const char **)calloc((size_t)(argc > 0 ? argc : 1), sizeof(const char *));
    if (!inputs) return 1;
    int n_inputs = 0;
    const char *output = NULL, *title = "Untitled", *author = "", *publisher = "komapress", *lang = "en";
    const char *model_path = NULL, *ml_dev = NULL, *ml_backend = NULL, *cache_dir = NULL;
    int out_fmt = -1; /* -1=auto, 0=xtc, 1=xtch, 2=cbz, 3=epub */
    int explicit_bit_depth = 0;
    int workers = 4;
    int custom_dims = 0;
    int end_opts = 0;

    for (int i = 2; i < argc; i++) {
        if (!end_opts && (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0)) {
            print_usage(stdout);
            free(inputs);
            return 0;
        } else if (!end_opts && strcmp(argv[i], "--") == 0) {
            end_opts = 1;
        } else if (!end_opts && (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0)) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '%s' requires a value\n", argv[i]); free(inputs); return 1; }
            output = argv[++i];
        } else if (!end_opts && strcmp(argv[i], "--format") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--format' requires a value\n"); free(inputs); return 1; }
            out_fmt = parse_output_format(argv[++i]);
            if (out_fmt < 0) {
                fprintf(stderr, "Error: invalid --format (expected xtc|xtch|cbz|epub)\n");
                free(inputs);
                return 1;
            }
        } else if (!end_opts && strcmp(argv[i], "--device") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--device' requires a value\n"); free(inputs); return 1; }
            if (apply_device_preset(argv[++i], &cfg) != 0) { free(inputs); return 1; }
            custom_dims = 0;
        } else if (!end_opts && strcmp(argv[i], "--width") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--width' requires a value\n"); free(inputs); return 1; }
            if (parse_strict_int(argv[++i], 64, 8192, &cfg.width) != 0) {
                fprintf(stderr, "Error: invalid --width (expected integer in 64..8192)\n"); free(inputs); return 1;
            }
            custom_dims = 1;
        } else if (!end_opts && strcmp(argv[i], "--height") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--height' requires a value\n"); free(inputs); return 1; }
            if (parse_strict_int(argv[++i], 64, 8192, &cfg.height) != 0) {
                fprintf(stderr, "Error: invalid --height (expected integer in 64..8192)\n"); free(inputs); return 1;
            }
            custom_dims = 1;
        } else if (!end_opts && strcmp(argv[i], "--bit-depth") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--bit-depth' requires a value\n"); free(inputs); return 1; }
            if (parse_strict_int(argv[++i], 1, 2, &cfg.bit_depth) != 0) {
                fprintf(stderr, "Error: invalid --bit-depth (expected 1 or 2)\n"); free(inputs); return 1;
            }
            explicit_bit_depth = 1;
        } else if (!end_opts && strcmp(argv[i], "--dither") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--dither' requires a value\n"); free(inputs); return 1; }
            int dm = parse_dither_mode(argv[++i]);
            if (dm < 0) { fprintf(stderr, "Error: invalid dither mode\n"); free(inputs); return 1; }
            cfg.dither_mode = dm;
        } else if (!end_opts && strcmp(argv[i], "--layout") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--layout' requires a value\n"); free(inputs); return 1; }
            int lm = parse_layout_mode(argv[++i]);
            if (lm < 0) { fprintf(stderr, "Error: invalid layout mode\n"); free(inputs); return 1; }
            cfg.layout_mode = lm;
        } else if (!end_opts && strcmp(argv[i], "--spread-mode") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--spread-mode' requires a value\n"); free(inputs); return 1; }
            int sm = parse_spread_mode(argv[++i]);
            if (sm < 0) { fprintf(stderr, "Error: invalid spread mode\n"); free(inputs); return 1; }
            cfg.spread_mode = sm;
            cfg.split_spreads = (sm != 1) ? 1 : 0;
        } else if (!end_opts && strcmp(argv[i], "--keep-cover-upright") == 0) cfg.keep_cover_upright = 1;
        else if (!end_opts && strcmp(argv[i], "--no-descreen") == 0) cfg.descreen_halftones = 0;
        else if (!end_opts && strcmp(argv[i], "--no-flat-field") == 0) cfg.flat_field_illumination = 0;
        else if (!end_opts && strcmp(argv[i], "--no-contrast-color") == 0) cfg.contrast_preserving_color = 0;
        else if (!end_opts && strcmp(argv[i], "--typography-pack") == 0) cfg.typography_aware_pack = 1;
        else if (!end_opts && strcmp(argv[i], "--xth-levels") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--xth-levels' requires a value\n"); free(inputs); return 1; }
            if (parse_xth_levels(argv[++i], cfg.xth_levels) != 0) {
                fprintf(stderr, "Error: invalid --xth-levels (expected strictly increasing L0<L1<L2<L3 in 0..255)\n");
                free(inputs);
                return 1;
            }
            cfg.has_xth_levels = 1;
        } else if (!end_opts && strcmp(argv[i], "--rtl") == 0) cfg.rtl = 1;
        else if (!end_opts && strcmp(argv[i], "--ltr") == 0) cfg.rtl = 0;
        else if (!end_opts && strcmp(argv[i], "--title") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--title' requires a value\n"); free(inputs); return 1; }
            title = argv[++i];
        } else if (!end_opts && strcmp(argv[i], "--author") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--author' requires a value\n"); free(inputs); return 1; }
            author = argv[++i];
        } else if (!end_opts && strcmp(argv[i], "--publisher") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--publisher' requires a value\n"); free(inputs); return 1; }
            publisher = argv[++i];
        } else if (!end_opts && strcmp(argv[i], "--lang") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--lang' requires a value\n"); free(inputs); return 1; }
            lang = argv[++i];
        } else if (!end_opts && strcmp(argv[i], "--workers") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--workers' requires a value\n"); free(inputs); return 1; }
            if (parse_strict_int(argv[++i], 1, 16, &workers) != 0) {
                fprintf(stderr, "Error: invalid --workers (expected integer in 1..16)\n"); free(inputs); return 1;
            }
        } else if (!end_opts && strcmp(argv[i], "--model") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--model' requires a value\n"); free(inputs); return 1; }
            model_path = argv[++i];
        } else if (!end_opts && strcmp(argv[i], "--backend") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--backend' requires a value\n"); free(inputs); return 1; }
            ml_backend = argv[++i];
            if (!valid_ml_backend_pref(ml_backend)) {
                fprintf(stderr, "Error: invalid --backend '%s' (expected auto|openvino|ort)\n", ml_backend);
                free(inputs);
                return 1;
            }
        } else if (!end_opts && strcmp(argv[i], "--device-ml") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--device-ml' requires a value\n"); free(inputs); return 1; }
            ml_dev = argv[++i];
            if (!valid_ml_device_pref(ml_dev)) {
                fprintf(stderr, "Error: invalid --device-ml '%s' (expected AUTO|NPU|GPU|CPU|COREML|CUDA)\n", ml_dev);
                free(inputs);
                return 1;
            }
        } else if (!end_opts && strcmp(argv[i], "--cache-dir") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--cache-dir' requires a value\n"); free(inputs); return 1; }
            cache_dir = argv[++i];
        } else if (!end_opts && strcmp(argv[i], "--progress-bar") == 0) cfg.progress_bar = 1;
        else if (!end_opts && strcmp(argv[i], "--page-numbers") == 0) cfg.page_numbers = 1;
        else if (!end_opts && strcmp(argv[i], "--skip-blank") == 0) cfg.skip_blank_pages = 1;
        else if (end_opts || argv[i][0] != '-') inputs[n_inputs++] = argv[i];
        else { fprintf(stderr, "Error: unknown option '%s'\n", argv[i]); free(inputs); return 1; }
    }
    if (custom_dims) {
        for (int k = 0; k < 4; k++) cfg.bezel_insets[k] = 0;
        cfg.footer_corner_pad = 0;
    }
    if (n_inputs <= 0 || !output) {
        fprintf(stderr, "Error: `komapress encode` requires <input> [...] and -o <output>\n");
        free(inputs);
        return 1;
    }
    if (out_fmt < 0) {
        out_fmt = infer_output_format_from_path(output);
        if (out_fmt < 0) out_fmt = (cfg.bit_depth == 2) ? 1 : 0;
    }
    if (out_fmt == 1 && !explicit_bit_depth) {
        cfg.bit_depth = 2;
    } else if (out_fmt == 0 && !explicit_bit_depth) {
        cfg.bit_depth = 1;
    }
    if (out_fmt == 0 && cfg.has_xth_levels && cfg.bit_depth == 1) {
        fprintf(stderr, "[komapress] Warning: --xth-levels only applies to --bit-depth 2 (.xtch); ignored for 1-bit .xtc\n");
    }
    if (out_fmt == 1 && cfg.bit_depth == 1) {
        fprintf(stderr, "[komapress] Warning: writing 1-bit XTC to '.xtch' output (pass --bit-depth 2 for 2-bit XTCH)\n");
    }
    if (ml_backend) setenv("KOMAPRESS_BACKEND", ml_backend, 1);

    kp_rtmdet_t *det = kp_rtmdet_create(model_path, ml_dev, NULL, workers, 1);
    if (det) {
        fprintf(stderr, "[komapress] Hybrid engine active (%s)\n", kp_rtmdet_device_name(det));
    } else if (model_path) {
        fprintf(stderr, "Error: explicitly requested --model '%s' failed to load or verify\n", model_path);
        free(inputs);
        return 1;
    } else {
        fprintf(stderr, "[komapress] Neural weights/runtime unavailable; running symbolic C11 engine\n");
    }

    char (*ch_name_bufs)[128] = (char (*)[128])calloc((size_t)n_inputs, 128u);
    const char **ch_names = (const char **)calloc((size_t)n_inputs, sizeof(const char *));
    int *ch_counts = (int *)calloc((size_t)n_inputs, sizeof(int));
    if (!ch_name_bufs || !ch_names || !ch_counts) {
        kp_rtmdet_destroy(det);
        free(ch_name_bufs); free(ch_names); free(ch_counts); free(inputs);
        return 1;
    }

    if (out_fmt == 2 || out_fmt == 3) {
        kp_canvas_list_t *ch_canvases = (kp_canvas_list_t *)calloc((size_t)n_inputs, sizeof(kp_canvas_list_t));
        if (!ch_canvases) {
            kp_rtmdet_destroy(det);
            free(ch_name_bufs); free(ch_names); free(ch_counts); free(inputs);
            return 1;
        }
        int total_pages = 0;
        int enc_ok = 1;
        for (int ci = 0; ci < n_inputs; ci++) {
            int rc_c = kp_encode_chapter_canvases(inputs[ci], &cfg, det, workers, (ci == 0) ? 1 : 0, &ch_canvases[ci]);
            if (rc_c != 0 || ch_canvases[ci].count <= 0) {
                fprintf(stderr, "Error: failed to encode '%s'\n", inputs[ci]);
                enc_ok = 0;
                break;
            }
            if (n_inputs == 1) {
                ch_names[ci] = title;
            } else {
                path_chapter_title_c(inputs[ci], ch_name_bufs[ci], 128u);
                ch_names[ci] = ch_name_bufs[ci];
            }
            ch_counts[ci] = ch_canvases[ci].count;
            total_pages += ch_canvases[ci].count;
        }
        kp_rtmdet_destroy(det);

        if (!enc_ok || total_pages <= 0) {
            for (int ci = 0; ci < n_inputs; ci++) kp_canvas_list_free(&ch_canvases[ci]);
            free(ch_canvases); free(ch_name_bufs); free(ch_names); free(ch_counts); free(inputs);
            return 1;
        }

        const uint8_t **grays = (const uint8_t **)malloc((size_t)total_pages * sizeof(const uint8_t *));
        int *ws = (int *)malloc((size_t)total_pages * sizeof(int));
        int *hs = (int *)malloc((size_t)total_pages * sizeof(int));
        int *rots = (int *)malloc((size_t)total_pages * sizeof(int));
        if (!grays || !ws || !hs || !rots) {
            free(grays); free(ws); free(hs); free(rots);
            for (int ci = 0; ci < n_inputs; ci++) kp_canvas_list_free(&ch_canvases[ci]);
            free(ch_canvases); free(ch_name_bufs); free(ch_names); free(ch_counts); free(inputs);
            return 1;
        }
        int pos = 0;
        for (int ci = 0; ci < n_inputs; ci++) {
            for (int i = 0; i < ch_canvases[ci].count; i++) {
                grays[pos] = ch_canvases[ci].data + ch_canvases[ci].offsets[i];
                ws[pos] = ch_canvases[ci].widths[i];
                hs[pos] = ch_canvases[ci].heights[i];
                rots[pos] = ch_canvases[ci].rots[i];
                pos++;
            }
        }

        int tot_pages = 0;
        int64_t tot_bytes = 0;
        errno = 0;
        int rc = (out_fmt == 2)
            ? kp_cbz_build_file(output, title, author, publisher, lang,
                                ch_names, ch_counts, n_inputs, grays, ws, hs, rots, total_pages,
                                &cfg, &tot_pages, &tot_bytes)
            : kp_epub_build_file(output, title, author, publisher, lang,
                                 ch_names, ch_counts, n_inputs, grays, ws, hs, rots, total_pages,
                                 &cfg, &tot_pages, &tot_bytes);
        int save_errno = errno;
        free(grays); free(ws); free(hs); free(rots);
        for (int ci = 0; ci < n_inputs; ci++) kp_canvas_list_free(&ch_canvases[ci]);
        free(ch_canvases); free(ch_name_bufs); free(ch_names); free(ch_counts); free(inputs);
        if (rc != 0) {
            if (save_errno != 0) fprintf(stderr, "Error: failed to write '%s': %s\n", output, strerror(save_errno));
            else fprintf(stderr, "Error: failed to write '%s'\n", output);
            return 1;
        }
        printf("Wrote %s (%d pages, %.1f KiB)\n", output, tot_pages, (double)tot_bytes / 1024.0);
        return 0;
    }

    kp_blob_list_t *ch_blobs = (kp_blob_list_t *)calloc((size_t)n_inputs, sizeof(kp_blob_list_t));
    if (!ch_blobs) {
        kp_rtmdet_destroy(det);
        free(ch_name_bufs); free(ch_names); free(ch_counts); free(inputs);
        return 1;
    }

    int total_blobs = 0;
    int enc_ok = 1;
    for (int ci = 0; ci < n_inputs; ci++) {
        int rc_c = kp_encode_chapter_cached(inputs[ci], cache_dir, &cfg, det, workers, (ci == 0) ? 1 : 0, &ch_blobs[ci]);
        if (rc_c != 0 || ch_blobs[ci].count <= 0) {
            fprintf(stderr, "Error: failed to encode '%s'\n", inputs[ci]);
            enc_ok = 0;
            break;
        }
        if (n_inputs == 1) {
            ch_names[ci] = title;
        } else {
            path_chapter_title_c(inputs[ci], ch_name_bufs[ci], 128u);
            ch_names[ci] = ch_name_bufs[ci];
        }
        ch_counts[ci] = ch_blobs[ci].count;
        total_blobs += ch_blobs[ci].count;
    }
    kp_rtmdet_destroy(det);

    if (!enc_ok || total_blobs <= 0) {
        for (int ci = 0; ci < n_inputs; ci++) kp_blob_list_free(&ch_blobs[ci]);
        free(ch_blobs); free(ch_name_bufs); free(ch_names); free(ch_counts); free(inputs);
        return 1;
    }

    const uint8_t **ptrs = (const uint8_t **)malloc((size_t)total_blobs * sizeof(const uint8_t *));
    int *sizes = (int *)malloc((size_t)total_blobs * sizeof(int));
    int *rots = (int *)malloc((size_t)total_blobs * sizeof(int));
    if (!ptrs || !sizes || !rots) {
        free(ptrs); free(sizes); free(rots);
        for (int ci = 0; ci < n_inputs; ci++) kp_blob_list_free(&ch_blobs[ci]);
        free(ch_blobs); free(ch_name_bufs); free(ch_names); free(ch_counts); free(inputs);
        return 1;
    }
    int pos = 0;
    for (int ci = 0; ci < n_inputs; ci++) {
        for (int i = 0; i < ch_blobs[ci].count; i++) {
            ptrs[pos] = ch_blobs[ci].data + ch_blobs[ci].offsets[i];
            sizes[pos] = ch_blobs[ci].sizes[i];
            rots[pos] = ch_blobs[ci].rots[i];
            pos++;
        }
    }

    int tot_pages = 0;
    int64_t tot_bytes = 0;
    errno = 0;
    int rc = kp_xtc_build_file(output, title, author, publisher, lang,
                               ch_names, ch_counts, n_inputs, ptrs, sizes, rots, total_blobs,
                               &cfg, &tot_pages, &tot_bytes);
    int save_errno = errno;
    free(ptrs); free(sizes); free(rots);
    for (int ci = 0; ci < n_inputs; ci++) kp_blob_list_free(&ch_blobs[ci]);
    free(ch_blobs); free(ch_name_bufs); free(ch_names); free(ch_counts); free(inputs);
    if (rc != 0) {
        if (save_errno != 0) fprintf(stderr, "Error: failed to write '%s': %s\n", output, strerror(save_errno));
        else fprintf(stderr, "Error: failed to write '%s'\n", output);
        return 1;
    }
    printf("Wrote %s (%d pages, %.1f KiB)\n", output, tot_pages, (double)tot_bytes / 1024.0);
    return 0;
}

static int cli_rtmdet_detect_cb(
    const uint8_t *gray, int w, int h, int rtl, int target_w, int target_h,
    int diagonal_panels, int split_wide_panels, void *user_ctx,
    kp_region_list_t *out_regions, int *out_bg
) {
    return kp_rtmdet_detect_u8((kp_rtmdet_t *)user_ctx, gray, w, h, rtl,
                               target_w, target_h, diagonal_panels, split_wide_panels,
                               out_regions, out_bg);
}

static int cmd_audit(int argc, char **argv) {
    kp_config_t cfg;
    kp_config_default(&cfg);
    (void)apply_device_preset("eego-a4", &cfg);
    cfg.dither_mode = 4;
    const char *path = NULL, *model_path = NULL, *ml_dev = NULL, *ml_backend = NULL;
    int as_json = 0;
    int end_opts = 0;
    for (int i = 2; i < argc; i++) {
        if (!end_opts && (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0)) {
            printf("Usage: komapress audit <image> [--device SLUG] [--model PATH] [--backend AUTO|OV|ORT] [--device-ml DEV] [--rtl|--ltr] [--json]\n");
            return 0;
        } else if (!end_opts && strcmp(argv[i], "--") == 0) end_opts = 1;
        else if (!end_opts && strcmp(argv[i], "--json") == 0) as_json = 1;
        else if (!end_opts && strcmp(argv[i], "--device") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --device requires an argument\n"); return 1; }
            if (apply_device_preset(argv[++i], &cfg) != 0) return 1;
        } else if (!end_opts && strcmp(argv[i], "--model") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --model requires an argument\n"); return 1; }
            model_path = argv[++i];
        } else if (!end_opts && strcmp(argv[i], "--backend") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --backend requires an argument\n"); return 1; }
            ml_backend = argv[++i];
            if (!valid_ml_backend_pref(ml_backend)) {
                fprintf(stderr, "Error: invalid --backend '%s' (expected auto|openvino|ort)\n", ml_backend);
                return 1;
            }
        } else if (!end_opts && strcmp(argv[i], "--device-ml") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --device-ml requires an argument\n"); return 1; }
            ml_dev = argv[++i];
            if (!valid_ml_device_pref(ml_dev)) {
                fprintf(stderr, "Error: invalid --device-ml '%s' (expected AUTO|NPU|GPU|CPU|COREML|CUDA)\n", ml_dev);
                return 1;
            }
        } else if (!end_opts && strcmp(argv[i], "--rtl") == 0) cfg.rtl = 1;
        else if (!end_opts && strcmp(argv[i], "--ltr") == 0) cfg.rtl = 0;
        else if (!end_opts && argv[i][0] == '-') {
            fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
            return 1;
        } else if (!path) {
            path = argv[i];
        } else {
            fprintf(stderr, "Error: unexpected argument '%s'\n", argv[i]);
            return 1;
        }
    }
    if (!path) { fprintf(stderr, "Usage: komapress audit <image> [--device SLUG] [--model PATH] [--backend AUTO|OV|ORT] [--device-ml DEV] [--rtl|--ltr] [--json]\n"); return 1; }
    if (ml_backend) setenv("KOMAPRESS_BACKEND", ml_backend, 1);

    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "Error: cannot open '%s'\n", path); return 1; }
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0
        || (uint64_t)st.st_size > 128ULL * 1024ULL * 1024ULL) {
        fclose(fp);
        fprintf(stderr, "Error: '%s' is not a readable regular image file (max 128 MiB)\n", path);
        return 1;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *raw = (uint8_t *)malloc(sz);
    if (!raw || fread(raw, 1u, sz, fp) != sz) {
        fprintf(stderr, "Error: failed to read '%s'\n", path);
        free(raw); fclose(fp); return 1;
    }
    fclose(fp);

    uint8_t *gray = NULL;
    int w = 0, h = 0;
    int drc = kp_decode_image_mem_to_gray(raw, sz, cfg.contrast_preserving_color, &gray, &w, &h);
    free(raw);
    if (drc != 0) { fprintf(stderr, "Error: failed to decode '%s'\n", path); return 1; }

    kp_rtmdet_t *det = kp_rtmdet_create(model_path, ml_dev, NULL, 4, 1);
    if (!det && model_path) {
        fprintf(stderr, "Error: explicitly requested --model '%s' failed to load or verify\n", model_path);
        free(gray);
        return 1;
    }
    kp_page_audit_t reps[4];
    int n = kp_audit_page_with_detector_u8(
        gray, w, h, &cfg, 0, 0,
        det ? cli_rtmdet_detect_cb : NULL, det,
        reps, 4
    );
    kp_rtmdet_destroy(det);
    free(gray);
    if (n <= 0) { fprintf(stderr, "Error: audit failed\n"); return 1; }
    for (int i = 0; i < n; i++) {
        if (as_json) {
            printf("{\"half\":%d,\"boxes\":%d,\"screens\":%d,\"defect_score\":%.3f,\"flags\":%u}\n",
                   reps[i].half_index, reps[i].n_boxes, reps[i].n_screens, reps[i].defect_score, reps[i].issue_flags);
        } else {
            printf("Half %d: boxes=%d screens=%d defect_score=%.3f flags=0x%x\n",
                   reps[i].half_index, reps[i].n_boxes, reps[i].n_screens, reps[i].defect_score, reps[i].issue_flags);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { print_usage(stderr); return 1; }
    if (strcmp(argv[1], "-h") == 0 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "help") == 0) {
        print_usage(stdout);
        return 0;
    }
    if (strcmp(argv[1], "version") == 0 || strcmp(argv[1], "--version") == 0) {
        if (argc > 2) { fprintf(stderr, "Error: unexpected argument '%s'\n", argv[2]); return 1; }
        printf("komapress %s\n", KOMAPRESS_VERSION_STRING);
        return 0;
    }
    if (strcmp(argv[1], "devices") == 0) {
        if (argc > 2) { fprintf(stderr, "Error: unexpected argument '%s'\n", argv[2]); return 1; }
        return cmd_devices();
    }
    if (strcmp(argv[1], "inspect") == 0) return cmd_inspect(argc, argv);
    if (strcmp(argv[1], "encode") == 0) return cmd_encode(argc, argv);
    if (strcmp(argv[1], "audit") == 0) return cmd_audit(argc, argv);
    print_usage(stderr);
    return 1;
}
