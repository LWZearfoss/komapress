/*
 * Komapress Standalone Pure C11 CLI.
 *
 * Commands:
 *   komapress encode <input.cbz|dir|image> -o <out.xtc|xtch> [options]
 *   komapress inspect <volume.xtc|xtch> [--json]
 *   komapress audit <image> [--device eego-a4] [--rtl|--ltr] [--json]
 *   komapress devices
 *   komapress version
 */
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "komapress.h"

static void print_usage(void) {
    fprintf(stderr,
        "komapress %s — Hybrid Neural-Symbolic Manga-to-E-Ink Engine (C11)\n\n"
        "Usage:\n"
        "  komapress encode <input1> [<input2> ...] -o <output.xtc> [options]\n"
        "  komapress inspect <volume.xtc|xtch> [--json]\n"
        "  komapress audit <image> [--device SLUG] [--rtl|--ltr] [--json]\n"
        "  komapress devices\n"
        "  komapress version\n\n"
        "Encode Options:\n"
        "  -o, --output PATH          Output .xtc or .xtch volume path\n"
        "  --device SLUG              Device preset (see `komapress devices`)\n"
        "  --width N --height N       Explicit viewport pixels\n"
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
        "  --title STR --author STR   Volume metadata\n"
        "  --workers N                Parallel page worker threads (default: 4)\n"
        "  --model PATH               RTMDet-Ins-960 ONNX model path\n"
        "  --device-ml AUTO|NPU|GPU|CPU  Hardware accelerator preference\n"
        "  --progress-bar             Stamp reading progress bar\n"
        "  --page-numbers             Stamp synthetic page numbers\n"
        "  --skip-blank               Drop blank separator pages\n",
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

#include <ctype.h>
#include <errno.h>
#include <limits.h>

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

static const char *path_basename_c(const char *path) {
    const char *s1 = strrchr(path, '/');
    const char *s2 = strrchr(path, '\\');
    const char *s = (s1 && s2) ? ((s1 > s2) ? s1 : s2) : (s1 ? s1 : s2);
    return (s && s[1]) ? (s + 1) : path;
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
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) as_json = 1;
        else if (argv[i][0] == '-') {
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
    cfg.dither_mode = 4; /* hybrid_ostro */

    const char **inputs = (const char **)calloc((size_t)(argc > 0 ? argc : 1), sizeof(const char *));
    if (!inputs) return 1;
    int n_inputs = 0;
    const char *output = NULL, *title = "Untitled", *author = "";
    const char *model_path = NULL, *ml_dev = NULL, *cache_dir = NULL;
    int workers = 4;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--output") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '%s' requires a value\n", argv[i]); free(inputs); return 1; }
            output = argv[++i];
        } else if (strcmp(argv[i], "--device") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--device' requires a value\n"); free(inputs); return 1; }
            if (apply_device_preset(argv[++i], &cfg) != 0) { free(inputs); return 1; }
        } else if (strcmp(argv[i], "--width") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--width' requires a value\n"); free(inputs); return 1; }
            if (parse_strict_int(argv[++i], 64, 8192, &cfg.width) != 0) {
                fprintf(stderr, "Error: invalid --width (expected integer in 64..8192)\n"); free(inputs); return 1;
            }
        } else if (strcmp(argv[i], "--height") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--height' requires a value\n"); free(inputs); return 1; }
            if (parse_strict_int(argv[++i], 64, 8192, &cfg.height) != 0) {
                fprintf(stderr, "Error: invalid --height (expected integer in 64..8192)\n"); free(inputs); return 1;
            }
        } else if (strcmp(argv[i], "--bit-depth") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--bit-depth' requires a value\n"); free(inputs); return 1; }
            if (parse_strict_int(argv[++i], 1, 2, &cfg.bit_depth) != 0) {
                fprintf(stderr, "Error: invalid --bit-depth (expected 1 or 2)\n"); free(inputs); return 1;
            }
        } else if (strcmp(argv[i], "--dither") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--dither' requires a value\n"); free(inputs); return 1; }
            int dm = parse_dither_mode(argv[++i]);
            if (dm < 0) { fprintf(stderr, "Error: invalid dither mode\n"); free(inputs); return 1; }
            cfg.dither_mode = dm;
        } else if (strcmp(argv[i], "--layout") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--layout' requires a value\n"); free(inputs); return 1; }
            int lm = parse_layout_mode(argv[++i]);
            if (lm < 0) { fprintf(stderr, "Error: invalid layout mode\n"); free(inputs); return 1; }
            cfg.layout_mode = lm;
        } else if (strcmp(argv[i], "--spread-mode") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--spread-mode' requires a value\n"); free(inputs); return 1; }
            int sm = parse_spread_mode(argv[++i]);
            if (sm < 0) { fprintf(stderr, "Error: invalid spread mode\n"); free(inputs); return 1; }
            cfg.spread_mode = sm;
            cfg.split_spreads = (sm != 1) ? 1 : 0;
        } else if (strcmp(argv[i], "--keep-cover-upright") == 0) cfg.keep_cover_upright = 1;
        else if (strcmp(argv[i], "--no-descreen") == 0) cfg.descreen_halftones = 0;
        else if (strcmp(argv[i], "--no-flat-field") == 0) cfg.flat_field_illumination = 0;
        else if (strcmp(argv[i], "--no-contrast-color") == 0) cfg.contrast_preserving_color = 0;
        else if (strcmp(argv[i], "--typography-pack") == 0) cfg.typography_aware_pack = 1;
        else if (strcmp(argv[i], "--xth-levels") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--xth-levels' requires a value\n"); free(inputs); return 1; }
            if (parse_xth_levels(argv[++i], cfg.xth_levels) != 0) {
                fprintf(stderr, "Error: invalid --xth-levels (expected strictly increasing L0<L1<L2<L3 in 0..255)\n");
                free(inputs);
                return 1;
            }
            cfg.has_xth_levels = 1;
        } else if (strcmp(argv[i], "--rtl") == 0) cfg.rtl = 1;
        else if (strcmp(argv[i], "--ltr") == 0) cfg.rtl = 0;
        else if (strcmp(argv[i], "--title") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--title' requires a value\n"); free(inputs); return 1; }
            title = argv[++i];
        } else if (strcmp(argv[i], "--author") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--author' requires a value\n"); free(inputs); return 1; }
            author = argv[++i];
        } else if (strcmp(argv[i], "--workers") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--workers' requires a value\n"); free(inputs); return 1; }
            if (parse_strict_int(argv[++i], 1, 64, &workers) != 0) {
                fprintf(stderr, "Error: invalid --workers (expected integer in 1..64)\n"); free(inputs); return 1;
            }
        } else if (strcmp(argv[i], "--model") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--model' requires a value\n"); free(inputs); return 1; }
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--device-ml") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--device-ml' requires a value\n"); free(inputs); return 1; }
            ml_dev = argv[++i];
        } else if (strcmp(argv[i], "--cache-dir") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: option '--cache-dir' requires a value\n"); free(inputs); return 1; }
            cache_dir = argv[++i];
        } else if (strcmp(argv[i], "--progress-bar") == 0) cfg.progress_bar = 1;
        else if (strcmp(argv[i], "--page-numbers") == 0) cfg.page_numbers = 1;
        else if (strcmp(argv[i], "--skip-blank") == 0) cfg.skip_blank_pages = 1;
        else if (argv[i][0] != '-') inputs[n_inputs++] = argv[i];
        else { fprintf(stderr, "Error: unknown option '%s'\n", argv[i]); free(inputs); return 1; }
    }
    if (n_inputs <= 0 || !output) {
        fprintf(stderr, "Error: `komapress encode` requires <input> [...] and -o <output>\n");
        free(inputs);
        return 1;
    }

    kp_rtmdet_t *det = kp_rtmdet_create(model_path, ml_dev, NULL, workers, 1);
    if (det) {
        fprintf(stderr, "[komapress] Hybrid engine active (%s)\n", kp_rtmdet_device_name(det));
    } else {
        fprintf(stderr, "[komapress] Neural weights/OpenVINO unavailable; running symbolic C11 engine\n");
    }

    kp_blob_list_t *ch_blobs = (kp_blob_list_t *)calloc((size_t)n_inputs, sizeof(kp_blob_list_t));
    const char **ch_names = (const char **)calloc((size_t)n_inputs, sizeof(const char *));
    int *ch_counts = (int *)calloc((size_t)n_inputs, sizeof(int));
    if (!ch_blobs || !ch_names || !ch_counts) {
        kp_rtmdet_destroy(det);
        free(ch_blobs); free(ch_names); free(ch_counts); free(inputs);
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
        ch_names[ci] = (n_inputs == 1) ? title : path_basename_c(inputs[ci]);
        ch_counts[ci] = ch_blobs[ci].count;
        total_blobs += ch_blobs[ci].count;
    }
    kp_rtmdet_destroy(det);

    if (!enc_ok || total_blobs <= 0) {
        for (int ci = 0; ci < n_inputs; ci++) kp_blob_list_free(&ch_blobs[ci]);
        free(ch_blobs); free(ch_names); free(ch_counts); free(inputs);
        return 1;
    }

    const uint8_t **ptrs = (const uint8_t **)malloc((size_t)total_blobs * sizeof(const uint8_t *));
    int *sizes = (int *)malloc((size_t)total_blobs * sizeof(int));
    int *rots = (int *)malloc((size_t)total_blobs * sizeof(int));
    if (!ptrs || !sizes || !rots) {
        free(ptrs); free(sizes); free(rots);
        for (int ci = 0; ci < n_inputs; ci++) kp_blob_list_free(&ch_blobs[ci]);
        free(ch_blobs); free(ch_names); free(ch_counts); free(inputs);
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
    int rc = kp_xtc_build_file(output, title, author, "komapress", "en",
                               ch_names, ch_counts, n_inputs, ptrs, sizes, rots, total_blobs,
                               &cfg, &tot_pages, &tot_bytes);
    free(ptrs); free(sizes); free(rots);
    for (int ci = 0; ci < n_inputs; ci++) kp_blob_list_free(&ch_blobs[ci]);
    free(ch_blobs); free(ch_names); free(ch_counts); free(inputs);
    if (rc != 0) {
        fprintf(stderr, "Error: failed to write '%s'\n", output);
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
    cfg.dither_mode = 4;
    const char *path = NULL, *model_path = NULL, *ml_dev = NULL;
    int as_json = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) as_json = 1;
        else if (strcmp(argv[i], "--device") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --device requires an argument\n"); return 1; }
            if (apply_device_preset(argv[++i], &cfg) != 0) return 1;
        } else if (strcmp(argv[i], "--model") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --model requires an argument\n"); return 1; }
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--device-ml") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --device-ml requires an argument\n"); return 1; }
            ml_dev = argv[++i];
        } else if (strcmp(argv[i], "--rtl") == 0) cfg.rtl = 1;
        else if (strcmp(argv[i], "--ltr") == 0) cfg.rtl = 0;
        else if (argv[i][0] == '-') {
            fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
            return 1;
        } else if (!path) {
            path = argv[i];
        } else {
            fprintf(stderr, "Error: unexpected argument '%s'\n", argv[i]);
            return 1;
        }
    }
    if (!path) { fprintf(stderr, "Usage: komapress audit <image> [--device SLUG] [--model PATH] [--json]\n"); return 1; }

    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "Error: cannot open '%s'\n", path); return 1; }
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0
        || (uint64_t)st.st_size > 256ULL * 1024ULL * 1024ULL) {
        fclose(fp);
        fprintf(stderr, "Error: '%s' is not a readable regular image file\n", path);
        return 1;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *raw = (uint8_t *)malloc(sz);
    if (!raw || fread(raw, 1u, sz, fp) != sz) { free(raw); fclose(fp); return 1; }
    fclose(fp);

    uint8_t *gray = NULL;
    int w = 0, h = 0;
    int drc = kp_decode_image_mem_to_gray(raw, sz, cfg.contrast_preserving_color, &gray, &w, &h);
    free(raw);
    if (drc != 0) { fprintf(stderr, "Error: failed to decode '%s'\n", path); return 1; }

    kp_rtmdet_t *det = kp_rtmdet_create(model_path, ml_dev, NULL, 4, 1);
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
    if (argc < 2) { print_usage(); return 1; }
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
    print_usage();
    return 1;
}
