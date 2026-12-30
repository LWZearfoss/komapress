/*
 * Komapress Native Host Codec, CBZ/ZIP Reader, Parallel Chapter Encoder,
 * Atomic Chapter Cache & XTC/XTCH Volume I/O (Pure C11).
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <png.h>
#include <zlib.h>
#ifdef KP_HAVE_LIBJPEG
#include <jpeglib.h>
#endif

#include "komapress.h"
#include "kp_internal.h"

#define KP_MAX_IMAGE_FILE_BYTES (128ULL * 1024ULL * 1024ULL)
#define KP_MAX_DECODE_PIXELS    (64ULL * 1024ULL * 1024ULL)
#define KP_CACHE_MAGIC          "KP10"

extern const char *kp_rtmdet_cache_id(const kp_rtmdet_t *det);

/* =========================================================================
 * Natural Sort Comparator (Zero Allocation)
 * ========================================================================= */

KP_API int kp_natural_compare(const char *a, const char *b) {
    if (!a && !b) return 0;
    if (!a) return -1;
    if (!b) return 1;
    while (*a && *b) {
        if (isdigit((unsigned char)*a) && isdigit((unsigned char)*b)) {
            const char *za = a, *zb = b;
            while (*a == '0') a++;
            while (*b == '0') b++;
            const char *da = a, *db = b;
            while (isdigit((unsigned char)*a)) a++;
            while (isdigit((unsigned char)*b)) b++;
            size_t la = (size_t)(a - da), lb = (size_t)(b - db);
            if (la != lb) return (la < lb) ? -1 : 1;
            int cmp = memcmp(da, db, la);
            if (cmp != 0) return cmp;
            size_t lza = (size_t)(da - za), lzb = (size_t)(db - zb);
            if (lza != lzb) return (lza < lzb) ? -1 : 1;
        } else {
            int ca = tolower((unsigned char)*a);
            int cb = tolower((unsigned char)*b);
            if (ca != cb) return (ca < cb) ? -1 : 1;
            a++; b++;
        }
    }
    if (*a) return 1;
    if (*b) return -1;
    return 0;
}

static int has_image_ext(const char *name) {
    const char *dot = strrchr(name, '.');
    if (!dot) return 0;
    char ext[16];
    size_t i = 0;
    while (dot[i] && i + 1 < sizeof(ext)) {
        ext[i] = (char)tolower((unsigned char)dot[i]);
        i++;
    }
    ext[i] = '\0';
    return strcmp(ext, ".jpg") == 0 || strcmp(ext, ".jpeg") == 0
        || strcmp(ext, ".png") == 0 || strcmp(ext, ".webp") == 0
        || strcmp(ext, ".pgm") == 0 || strcmp(ext, ".ppm") == 0;
}

static int is_cbz_ext(const char *path) {
    const char *dot = strrchr(path, '.');
    if (!dot) return 0;
    char ext[16];
    size_t i = 0;
    while (dot[i] && i + 1 < sizeof(ext)) {
        ext[i] = (char)tolower((unsigned char)dot[i]);
        i++;
    }
    ext[i] = '\0';
    return strcmp(ext, ".cbz") == 0 || strcmp(ext, ".zip") == 0 || strcmp(ext, ".epub") == 0;
}

/* =========================================================================
 * Image Decoders (PNG, JPEG, WebP, PGM/PPM) -> 8-bit Grayscale
 * ========================================================================= */

static uint8_t *rgb_to_gray(const uint8_t *rgb, int w, int h, int channels, int contrast_color) {
    size_t np = (size_t)w * (size_t)h;
    uint8_t *gray = (uint8_t *)malloc(np);
    if (!gray) return NULL;
    if (channels == 1) {
        memcpy(gray, rgb, np);
        return gray;
    }
    if (contrast_color && (channels == 3 || channels == 4)) {
        if (decolorize_contrast_preserving_u8(rgb, w, h, channels, 1, gray) >= 0) {
            return gray;
        }
    }
    for (size_t i = 0; i < np; i++) {
        const uint8_t *p = rgb + i * (size_t)channels;
        gray[i] = (uint8_t)((77u * p[0] + 150u * p[1] + 29u * p[2] + 128u) >> 8);
    }
    return gray;
}

typedef struct {
    const uint8_t *data;
    size_t len;
    size_t pos;
} kp_png_mem_t;

static void kp_png_warn_noop(png_structp png_ptr, png_const_charp msg) {
    (void)png_ptr; (void)msg;
}

static void kp_png_read_cb(png_structp png_ptr, png_bytep out, png_size_t count) {
    kp_png_mem_t *st = (kp_png_mem_t *)png_get_io_ptr(png_ptr);
    if (!st || count > st->len - st->pos) png_error(png_ptr, "PNG truncated");
    memcpy(out, st->data + st->pos, count);
    st->pos += count;
}

static int decode_png_mem(
    const uint8_t *data, size_t len, int contrast_color, uint8_t **out_gray, int *out_w, int *out_h
) {
    png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, kp_png_warn_noop);
    if (!png) return -1;
    png_infop info = png_create_info_struct(png);
    if (!info) { png_destroy_read_struct(&png, NULL, NULL); return -1; }
#ifdef PNG_SET_CHUNK_MALLOC_LIMIT_SUPPORTED
    png_set_chunk_malloc_max(png, 8u * 1024u * 1024u);
#endif
#ifdef PNG_SET_CHUNK_CACHE_LIMIT_SUPPORTED
    png_set_chunk_cache_max(png, 64u);
#endif

    uint8_t *volatile img_buf = NULL;
    png_bytep *volatile rows = NULL;
    if (setjmp(png_jmpbuf(png))) {
        free(rows);
        free(img_buf);
        png_destroy_read_struct(&png, &info, NULL);
        return -1;
    }

    kp_png_mem_t st = { data, len, 0u };
    png_set_read_fn(png, &st, kp_png_read_cb);
    png_read_info(png, info);

    png_uint_32 pw = png_get_image_width(png, info);
    png_uint_32 ph = png_get_image_height(png, info);
    int ctype = png_get_color_type(png, info);
    int bdepth = png_get_bit_depth(png, info);
    if (!valid_dims((int)pw, (int)ph) || (uint64_t)pw * (uint64_t)ph > KP_MAX_DECODE_PIXELS) {
        png_destroy_read_struct(&png, &info, NULL);
        return -1;
    }

    if (bdepth == 16) png_set_strip_16(png);
    if (ctype == PNG_COLOR_TYPE_PALETTE) png_set_palette_to_rgb(png);
    if (ctype == PNG_COLOR_TYPE_GRAY && bdepth < 8) png_set_expand_gray_1_2_4_to_8(png);
    int has_trns = png_get_valid(png, info, PNG_INFO_tRNS) ? 1 : 0;
    if (has_trns) png_set_tRNS_to_alpha(png);
    if ((ctype & PNG_COLOR_MASK_ALPHA) || has_trns) {
        png_color_16 bg = {0, 255, 255, 255, 255};
        png_set_background(png, &bg, PNG_BACKGROUND_GAMMA_SCREEN, 0, 1.0);
    }
    png_read_update_info(png, info);

    int ch = (int)png_get_channels(png, info);
    size_t rowbytes = png_get_rowbytes(png, info);
    if ((ch != 1 && ch != 3 && ch != 4) || rowbytes != (size_t)pw * (size_t)ch) {
        png_destroy_read_struct(&png, &info, NULL);
        return -1;
    }

    img_buf = (uint8_t *)malloc((size_t)ph * rowbytes);
    rows = (png_bytep *)malloc((size_t)ph * sizeof(png_bytep));
    if (!img_buf || !rows) {
        free(rows); free(img_buf);
        png_destroy_read_struct(&png, &info, NULL);
        return -1;
    }
    for (png_uint_32 y = 0; y < ph; y++) rows[y] = img_buf + (size_t)y * rowbytes;
    png_read_image(png, rows);
    png_destroy_read_struct(&png, &info, NULL);
    free(rows);

    uint8_t *gray = rgb_to_gray(img_buf, (int)pw, (int)ph, ch, contrast_color);
    free(img_buf);
    if (!gray) return -1;
    *out_gray = gray; *out_w = (int)pw; *out_h = (int)ph;
    return 0;
}

#ifdef KP_HAVE_LIBJPEG
struct kp_jpeg_err_t {
    struct jpeg_error_mgr pub;
    jmp_buf jbuf;
};
static void kp_jpeg_error_exit(j_common_ptr cinfo) {
    struct kp_jpeg_err_t *err = (struct kp_jpeg_err_t *)cinfo->err;
    longjmp(err->jbuf, 1);
}
static int decode_jpeg_mem(
    const uint8_t *data, size_t len, int contrast_color, uint8_t **out_gray, int *out_w, int *out_h
) {
    struct jpeg_decompress_struct cinfo;
    memset(&cinfo, 0, sizeof(cinfo));
    struct kp_jpeg_err_t jerr;
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = kp_jpeg_error_exit;
    uint8_t *volatile rgb = NULL;
    int volatile cinfo_ready = 0;
    if (setjmp(jerr.jbuf)) {
        free(rgb);
        if (cinfo_ready) jpeg_destroy_decompress(&cinfo);
        return -1;
    }
    jpeg_create_decompress(&cinfo);
    cinfo_ready = 1;
    jpeg_mem_src(&cinfo, (const unsigned char *)data, (unsigned long)len);
    if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
        jpeg_destroy_decompress(&cinfo);
        return -1;
    }
    if (!valid_dims((int)cinfo.image_width, (int)cinfo.image_height)
        || (uint64_t)cinfo.image_width * (uint64_t)cinfo.image_height > KP_MAX_DECODE_PIXELS) {
        jpeg_destroy_decompress(&cinfo);
        return -1;
    }
    int is_cmyk = (cinfo.jpeg_color_space == JCS_CMYK || cinfo.jpeg_color_space == JCS_YCCK
                   || cinfo.num_components == 4);
    int adobe_inverted = (cinfo.saw_Adobe_marker || cinfo.jpeg_color_space == JCS_YCCK) ? 1 : 0;
    if (cinfo.num_components == 1) cinfo.out_color_space = JCS_GRAYSCALE;
    else if (is_cmyk) cinfo.out_color_space = JCS_CMYK;
    else cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    int w = (int)cinfo.output_width;
    int h = (int)cinfo.output_height;
    int ch = (int)cinfo.output_components;
    if (!valid_dims(w, h) || (uint64_t)w * (uint64_t)h > KP_MAX_DECODE_PIXELS
        || (ch != 1 && ch != 3 && ch != 4)) {
        jpeg_destroy_decompress(&cinfo);
        return -1;
    }
    size_t stride = (size_t)w * (size_t)ch;
    rgb = (uint8_t *)calloc((size_t)h, stride);
    if (!rgb) { jpeg_destroy_decompress(&cinfo); return -1; }
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = rgb + (size_t)cinfo.output_scanline * stride;
        if (jpeg_read_scanlines(&cinfo, &row, 1) != 1u) break;
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);

    uint8_t *gray = NULL;
    if (ch == 4) {
        /* Handle BOTH Adobe-inverted CMYK/YCCK (0=ink, 255=white) and standard non-Adobe CMYK (0=white, 255=ink) */
        size_t np = (size_t)w * (size_t)h;
        uint8_t *conv = (uint8_t *)malloc(np * 3u);
        if (conv) {
            for (size_t i = 0; i < np; i++) {
                uint32_t c = rgb[i * 4u + 0u], m = rgb[i * 4u + 1u];
                uint32_t y = rgb[i * 4u + 2u], k = rgb[i * 4u + 3u];
                if (!adobe_inverted) {
                    c = 255u - c; m = 255u - m; y = 255u - y; k = 255u - k;
                }
                conv[i * 3u + 0u] = (uint8_t)((c * k + 127u) / 255u);
                conv[i * 3u + 1u] = (uint8_t)((m * k + 127u) / 255u);
                conv[i * 3u + 2u] = (uint8_t)((y * k + 127u) / 255u);
            }
            gray = rgb_to_gray(conv, w, h, 3, contrast_color);
            free(conv);
        }
    } else {
        gray = rgb_to_gray(rgb, w, h, ch, contrast_color);
    }
    free(rgb);
    if (!gray) return -1;
    *out_gray = gray; *out_w = w; *out_h = h;
    return 0;
}
#endif

typedef int (*kp_webp_get_info_fn)(const uint8_t *, size_t, int *, int *);
typedef uint8_t *(*kp_webp_decode_rgba_fn)(const uint8_t *, size_t, int *, int *);
typedef void (*kp_webp_free_fn)(void *);

static pthread_once_t g_webp_once = PTHREAD_ONCE_INIT;
static kp_webp_get_info_fn g_webp_get_info = NULL;
static kp_webp_decode_rgba_fn g_webp_decode_rgba = NULL;
static kp_webp_free_fn g_webp_free = NULL;

static void init_webp_dl(void) {
#ifdef __APPLE__
    static const char *LIBS[] = {
        "/opt/homebrew/lib/libwebp.dylib",
        "/usr/local/lib/libwebp.dylib",
        "libwebp.dylib",
    };
#else
    static const char *LIBS[] = {"libwebp.so.7", "libwebp.so.6", "libwebp.so"};
#endif
    for (size_t i = 0; i < sizeof(LIBS) / sizeof(LIBS[0]); i++) {
        void *h = dlopen(LIBS[i], RTLD_NOW | RTLD_LOCAL);
        if (!h) continue;
        kp_webp_get_info_fn gi = (kp_webp_get_info_fn)(uintptr_t)dlsym(h, "WebPGetInfo");
        kp_webp_decode_rgba_fn d = (kp_webp_decode_rgba_fn)(uintptr_t)dlsym(h, "WebPDecodeRGBA");
        kp_webp_free_fn f = (kp_webp_free_fn)(uintptr_t)dlsym(h, "WebPFree");
        if (gi && d && f) {
            g_webp_get_info = gi;
            g_webp_decode_rgba = d;
            g_webp_free = f;
            return;
        }
        dlclose(h);
    }
}

static int decode_webp_mem(
    const uint8_t *data, size_t len, int contrast_color, uint8_t **out_gray, int *out_w, int *out_h
) {
    pthread_once(&g_webp_once, init_webp_dl);
    if (!g_webp_get_info || !g_webp_decode_rgba) return -1;
    int w = 0, h = 0;
    if (!g_webp_get_info(data, len, &w, &h)) return -1;
    if (!valid_dims(w, h) || (uint64_t)w * (uint64_t)h > KP_MAX_DECODE_PIXELS) return -1;
    int dw = 0, dh = 0;
    uint8_t *rgba = g_webp_decode_rgba(data, len, &dw, &dh);
    if (!rgba) return -1;
    if (dw != w || dh != h) {
        g_webp_free(rgba);
        return -1;
    }
    /* Composite alpha over white paper before decolorization */
    size_t np = (size_t)w * (size_t)h;
    uint8_t *rgb = (uint8_t *)malloc(np * 3u);
    if (!rgb) { g_webp_free(rgba); return -1; }
    for (size_t i = 0; i < np; i++) {
        uint32_t a = rgba[i * 4u + 3u];
        uint32_t inv = 255u - a;
        rgb[i * 3u + 0u] = (uint8_t)((rgba[i * 4u + 0u] * a + 255u * inv + 127u) / 255u);
        rgb[i * 3u + 1u] = (uint8_t)((rgba[i * 4u + 1u] * a + 255u * inv + 127u) / 255u);
        rgb[i * 3u + 2u] = (uint8_t)((rgba[i * 4u + 2u] * a + 255u * inv + 127u) / 255u);
    }
    g_webp_free(rgba);
    uint8_t *gray = rgb_to_gray(rgb, w, h, 3, contrast_color);
    free(rgb);
    if (!gray) return -1;
    *out_gray = gray; *out_w = w; *out_h = h;
    return 0;
}

static int decode_pnm_mem(
    const uint8_t *data, size_t len, int contrast_color, uint8_t **out_gray, int *out_w, int *out_h
) {
    if (len < 10 || data[0] != 'P' || (data[1] != '5' && data[1] != '6')) return -1;
    int ch = (data[1] == '5') ? 1 : 3;
    size_t p = 2u;
    int vals[3] = {0, 0, 0};
    for (int k = 0; k < 3; k++) {
        while (p < len) {
            if (data[p] == '#') { while (p < len && data[p] != '\n') p++; }
            else if (isspace(data[p])) p++;
            else break;
        }
        if (p >= len || !isdigit(data[p])) return -1;
        int v = 0;
        while (p < len && isdigit(data[p])) { v = v * 10 + (data[p] - '0'); p++; if (v > 65535) return -1; }
        vals[k] = v;
    }
    if (p >= len || !isspace(data[p])) return -1;
    if (data[p] == '\r' && p + 1u < len && data[p + 1u] == '\n') p += 2u;
    else p++;
    int w = vals[0], h = vals[1], maxv = vals[2];
    if (!valid_dims(w, h) || maxv != 255 || (uint64_t)w * (uint64_t)h > KP_MAX_DECODE_PIXELS) return -1;
    size_t need = (size_t)w * (size_t)h * (size_t)ch;
    if (len - p < need) return -1;
    uint8_t *gray = rgb_to_gray(data + p, w, h, ch, contrast_color);
    if (!gray) return -1;
    *out_gray = gray; *out_w = w; *out_h = h;
    return 0;
}

KP_API int kp_decode_image_mem_to_gray(
    const uint8_t *data,
    size_t len,
    int contrast_preserving_color,
    uint8_t **out_gray,
    int *out_w,
    int *out_h
) {
    if (!data || len < 8 || !out_gray || !out_w || !out_h) return -1;
    *out_gray = NULL; *out_w = 0; *out_h = 0;
    if (len > KP_MAX_IMAGE_FILE_BYTES) return -1;

    if (len >= 8 && data[0] == 0x89u && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        return decode_png_mem(data, len, contrast_preserving_color, out_gray, out_w, out_h);
    }
#ifdef KP_HAVE_LIBJPEG
    if (data[0] == 0xFFu && data[1] == 0xD8u && data[2] == 0xFFu) {
        return decode_jpeg_mem(data, len, contrast_preserving_color, out_gray, out_w, out_h);
    }
#endif
    if (len >= 12 && memcmp(data, "RIFF", 4) == 0 && memcmp(data + 8, "WEBP", 4) == 0) {
        return decode_webp_mem(data, len, contrast_preserving_color, out_gray, out_w, out_h);
    }
    if (data[0] == 'P' && (data[1] == '5' || data[1] == '6')) {
        return decode_pnm_mem(data, len, contrast_preserving_color, out_gray, out_w, out_h);
    }
    return -1;
}

/* =========================================================================
 * Page Encoding Wrapper (Hybrid Neural-Symbolic or Symbolic-Only)
 * ========================================================================= */

static int rtmdet_detector_adapter(
    const uint8_t *gray, int w, int h, int rtl, int target_w, int target_h,
    int diagonal_panels, int split_wide_panels, void *user_ctx,
    kp_region_list_t *out_regions, int *out_bg
) {
    return kp_rtmdet_detect_u8((kp_rtmdet_t *)user_ctx, gray, w, h, rtl, target_w, target_h,
                               diagonal_panels, split_wide_panels, out_regions, out_bg);
}

KP_API int kp_encode_image_mem(
    const uint8_t *data,
    size_t len,
    const kp_config_t *cfg,
    kp_rtmdet_t *det,
    int is_cover,
    kp_page_result_t *out_res
) {
    if (!data || !cfg || !out_res) return -1;
    uint8_t *gray = NULL;
    int w = 0, h = 0;
    if (kp_decode_image_mem_to_gray(data, len, cfg->contrast_preserving_color, &gray, &w, &h) != 0) {
        return -1;
    }
    int rc = kp_process_page_with_detector_u8(
        gray, w, h, cfg, is_cover, 1,
        det ? rtmdet_detector_adapter : NULL, det, out_res
    );
    free(gray);
    return rc;
}

/* =========================================================================
 * Streaming Indexed PKZIP/CBZ/EPUB Reader & Lazy Directory Collector
 * ========================================================================= */

typedef enum {
    KP_SRC_DIR = 0,
    KP_SRC_SINGLE = 1,
    KP_SRC_ZIP = 2
} kp_src_kind_t;

typedef struct {
    char *name;
    char *file_path; /* non-NULL for directory / single-image sources */
    uint16_t method;
    uint32_t crc;
    uint64_t comp_sz;
    uint64_t uncomp_sz;
    uint64_t lfh_off;
} kp_src_entry_t;

typedef struct {
    kp_src_kind_t kind;
    int zip_fd; /* O_RDONLY fd for concurrent lock-free pread(); -1 when unused */
    uint64_t zip_size;
    kp_src_entry_t *items;
    int count;
    int cap;
} kp_chapter_src_t;

static void chapter_src_init(kp_chapter_src_t *s) {
    memset(s, 0, sizeof(*s));
    s->zip_fd = -1;
}

static void chapter_src_free(kp_chapter_src_t *s) {
    if (!s) return;
    if (s->zip_fd >= 0) close(s->zip_fd);
    for (int i = 0; i < s->count; i++) {
        free(s->items[i].name);
        free(s->items[i].file_path);
    }
    free(s->items);
    memset(s, 0, sizeof(*s));
    s->zip_fd = -1;
}

static char *kp_host_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *d = (char *)malloc(n + 1u);
    if (!d) return NULL;
    memcpy(d, s, n + 1u);
    return d;
}

static int chapter_src_push_file(kp_chapter_src_t *s, const char *name, const char *file_path) {
    if (s->count >= s->cap) {
        int nc = s->cap ? s->cap * 2 : 32;
        kp_src_entry_t *p = (kp_src_entry_t *)realloc(s->items, (size_t)nc * sizeof(kp_src_entry_t));
        if (!p) return -1;
        s->items = p; s->cap = nc;
    }
    char *nm = kp_host_strdup(name);
    char *fp = kp_host_strdup(file_path);
    if (!nm || !fp) { free(nm); free(fp); return -1; }
    memset(&s->items[s->count], 0, sizeof(kp_src_entry_t));
    s->items[s->count].name = nm;
    s->items[s->count].file_path = fp;
    s->count++;
    return 0;
}

static int chapter_src_push_zip(
    kp_chapter_src_t *s, const char *name,
    uint16_t method, uint32_t crc, uint64_t comp_sz, uint64_t uncomp_sz, uint64_t lfh_off
) {
    if (s->count >= s->cap) {
        int nc = s->cap ? s->cap * 2 : 32;
        kp_src_entry_t *p = (kp_src_entry_t *)realloc(s->items, (size_t)nc * sizeof(kp_src_entry_t));
        if (!p) return -1;
        s->items = p; s->cap = nc;
    }
    char *nm = kp_host_strdup(name);
    if (!nm) return -1;
    memset(&s->items[s->count], 0, sizeof(kp_src_entry_t));
    s->items[s->count].name = nm;
    s->items[s->count].method = method;
    s->items[s->count].crc = crc;
    s->items[s->count].comp_sz = comp_sz;
    s->items[s->count].uncomp_sz = uncomp_sz;
    s->items[s->count].lfh_off = lfh_off;
    s->count++;
    return 0;
}

static int cmp_src_entry(const void *a, const void *b) {
    return kp_natural_compare(((const kp_src_entry_t *)a)->name, ((const kp_src_entry_t *)b)->name);
}

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd_u64(const uint8_t *p) { return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32); }

static int pread_full(int fd, uint8_t *buf, size_t len, uint64_t off) {
    if (fd < 0 || (len > 0u && !buf)) return -1;
    if (off > (uint64_t)INT64_MAX) return -1;
    size_t got = 0u;
    while (got < len) {
        if ((uint64_t)got > (uint64_t)INT64_MAX - off) return -1;
        ssize_t n = pread(fd, buf + got, len - got, (off_t)(off + (uint64_t)got));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) { fclose(fp); return NULL; }
    size_t sz = (size_t)st.st_size;
    if (sz > 1024ULL * 1024ULL * 1024ULL) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)calloc(sz ? sz : 1u, 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t nr = sz ? fread(buf, 1u, sz, fp) : 0u;
    fclose(fp);
    if (nr != sz) { free(buf); return NULL; }
    *out_len = sz;
    return buf;
}

static int is_safe_zip_path_only(const char *name) {
    if (!name[0] || name[0] == '/' || name[0] == '\\') return 0;
    /* Reject path traversal segments (".."), __MACOSX metadata dirs, and hidden dotfiles
     * while preserving legitimate filenames containing ".." (e.g. "012..013.jpg")! */
    const char *seg = name;
    for (;;) {
        const char *sep = seg;
        while (*sep && *sep != '/' && *sep != '\\') sep++;
        size_t slen = (size_t)(sep - seg);
        if (slen == 2u && seg[0] == '.' && seg[1] == '.') return 0;
        if (slen == 8u && memcmp(seg, "__MACOSX", 8u) == 0) return 0;
        if (*sep == '\0') {
            if (slen == 0u || seg[0] == '.') return 0;
            break;
        }
        seg = sep + 1;
    }
    return 1;
}

static int is_safe_zip_member(const char *name) {
    return is_safe_zip_path_only(name) && has_image_ext(name);
}

static int is_epub_ext(const char *path) {
    const char *dot = strrchr(path, '.');
    if (!dot) return 0;
    char ext[16];
    size_t i = 0;
    while (dot[i] && i + 1 < sizeof(ext)) {
        ext[i] = (char)tolower((unsigned char)dot[i]);
        i++;
    }
    ext[i] = '\0';
    return strcmp(ext, ".epub") == 0;
}

static int zip_extract_entry_fd(
    int fd, uint64_t zlen,
    uint64_t lfh_off, uint16_t method, uint64_t comp_sz, uint64_t uncomp_sz,
    uint32_t expected_crc, int check_crc,
    uint8_t **out_raw
) {
    *out_raw = NULL;
    if (fd < 0 || uncomp_sz == 0u || uncomp_sz > KP_MAX_IMAGE_FILE_BYTES) return -1;
    if (lfh_off > zlen || zlen - lfh_off < 30u) return -1;
    uint8_t lfh[30];
    if (pread_full(fd, lfh, 30u, lfh_off) != 0) return -1;
    if (rd_u32(lfh) != 0x04034b50u) return -1;
    uint16_t ln = rd_u16(lfh + 26);
    uint16_t le = rd_u16(lfh + 28);
    uint64_t data_off = 0u;
    if (!kp_zip64_entry_bounds_ok(zlen, lfh_off, ln, le, comp_sz, &data_off)) return -1;

    uint8_t *raw = (uint8_t *)calloc((size_t)uncomp_sz, 1u);
    if (!raw) return -2;
    if (method == 0u) {
        if (comp_sz != uncomp_sz || pread_full(fd, raw, (size_t)uncomp_sz, data_off) != 0) {
            free(raw);
            return -1;
        }
    } else if (method == 8u) {
        if (comp_sz > KP_MAX_IMAGE_FILE_BYTES || comp_sz > (uint64_t)UINT32_MAX) {
            free(raw);
            return -1;
        }
        uint8_t *comp = (uint8_t *)calloc(comp_sz ? (size_t)comp_sz : 1u, 1u);
        if (!comp) { free(raw); return -2; }
        if (comp_sz > 0u && pread_full(fd, comp, (size_t)comp_sz, data_off) != 0) {
            free(comp); free(raw); return -1;
        }
        z_stream zs;
        memset(&zs, 0, sizeof(zs));
        zs.next_in = (Bytef *)comp;
        zs.avail_in = (uInt)comp_sz;
        zs.next_out = raw;
        zs.avail_out = (uInt)uncomp_sz;
        if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) { free(comp); free(raw); return -1; }
        int zrc = inflate(&zs, Z_FINISH);
        inflateEnd(&zs);
        free(comp);
        if (zrc != Z_STREAM_END || zs.total_out != uncomp_sz) { free(raw); return -1; }
    } else {
        free(raw);
        return -1;
    }
    if (check_crc) {
        uint32_t got_crc = (uint32_t)crc32(0UL, raw, (uInt)uncomp_sz);
        if (got_crc != expected_crc) { free(raw); return -1; }
    }
    *out_raw = raw;
    return 0;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void epub_normalize_join(const char *base_dir, const char *href, char *out, size_t cap) {
    char dec_href[1024];
    char raw[2048];
    size_t hlen = strlen(href);
    const char *q = strchr(href, '#');
    if (q) hlen = (size_t)(q - href);
    const char *qm = strchr(href, '?');
    if (qm && (size_t)(qm - href) < hlen) hlen = (size_t)(qm - href);
    size_t dlen = 0;
    for (size_t i = 0; i < hlen && dlen + 1u < sizeof(dec_href); ) {
        if (href[i] == '%' && i + 2u < hlen) {
            int h1 = hex_nibble(href[i + 1u]);
            int h2 = hex_nibble(href[i + 2u]);
            if (h1 >= 0 && h2 >= 0) {
                unsigned char ch = (unsigned char)((h1 << 4) | h2);
                if (ch != 0u) dec_href[dlen++] = (char)ch;
                i += 3u;
                continue;
            }
        }
        dec_href[dlen++] = href[i++];
    }
    dec_href[dlen] = '\0';
    if (base_dir && base_dir[0] && dec_href[0] != '/') {
        snprintf(raw, sizeof(raw), "%s/%s", base_dir, dec_href);
    } else {
        const char *p = (dec_href[0] == '/') ? (dec_href + 1) : dec_href;
        snprintf(raw, sizeof(raw), "%s", p);
    }
    /* Collapse "." and ".." segments safely */
    char segs[32][128];
    int ns = 0;
    char *s = raw;
    while (*s) {
        while (*s == '/') s++;
        if (!*s) break;
        char *e = s;
        while (*e && *e != '/') e++;
        size_t sl = (size_t)(e - s);
        if (sl == 1 && s[0] == '.') {
            /* skip */
        } else if (sl == 2 && s[0] == '.' && s[1] == '.') {
            if (ns > 0) ns--;
        } else if (ns < 32) {
            size_t cp = (sl < sizeof(segs[0]) - 1u) ? sl : (sizeof(segs[0]) - 1u);
            memcpy(segs[ns], s, cp);
            segs[ns][cp] = '\0';
            ns++;
        }
        s = e;
    }
    out[0] = '\0';
    size_t pos = 0;
    for (int i = 0; i < ns && pos + 2 < cap; i++) {
        int n = snprintf(out + pos, cap - pos, "%s%s", i ? "/" : "", segs[i]);
        if (n <= 0 || (size_t)n >= cap - pos) break;
        pos += (size_t)n;
    }
}

static const char *xml_next_tag(const char *p) {
    while (p && *p) {
        const char *lt = strchr(p, '<');
        if (!lt) return NULL;
        if (strncmp(lt, "<!--", 4) == 0) {
            const char *ce = strstr(lt + 4, "-->");
            if (!ce) return NULL;
            p = ce + 3;
            continue;
        }
        return lt;
    }
    return NULL;
}

static int strcasecmp_ascii(const char *a, const char *b) {
    while (*a && *b) {
        int ca = tolower((unsigned char)*a++);
        int cb = tolower((unsigned char)*b++);
        if (ca != cb) return ca - cb;
    }
    return tolower((unsigned char)*a) - tolower((unsigned char)*b);
}

static int xml_tag_match(const char *tag, const char *name) {
    size_t nlen = strlen(name);
    for (size_t i = 0; i < nlen; i++) {
        if (!tag[i] || tolower((unsigned char)tag[i]) != tolower((unsigned char)name[i])) return 0;
    }
    char c = tag[nlen];
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '/' || c == '>';
}

static const char *xml_tag_end(const char *tag) {
    if (!tag || *tag != '<') return NULL;
    const char *p = tag + 1;
    char quote = '\0';
    while (*p) {
        if (quote) {
            if (*p == quote) quote = '\0';
        } else if (*p == '"' || *p == '\'') {
            quote = *p;
        } else if (*p == '>') {
            return p;
        }
        p++;
    }
    return NULL;
}

static void xml_unescape_into(const char *vs, const char *ve, char *out, size_t cap) {
    if (!out || cap == 0u) return;
    size_t o = 0u;
    const char *p = vs;
    while (p < ve && o + 1u < cap) {
        if (*p == '&') {
            const char *semi = p + 1;
            while (semi < ve && semi - p <= 10 && *semi != ';' && *semi != '&') semi++;
            if (semi < ve && *semi == ';') {
                size_t elen = (size_t)(semi - (p + 1));
                if (elen == 3u && memcmp(p + 1, "amp", 3u) == 0) { out[o++] = '&'; p = semi + 1; continue; }
                if (elen == 2u && memcmp(p + 1, "lt", 2u) == 0) { out[o++] = '<'; p = semi + 1; continue; }
                if (elen == 2u && memcmp(p + 1, "gt", 2u) == 0) { out[o++] = '>'; p = semi + 1; continue; }
                if (elen == 4u && memcmp(p + 1, "quot", 4u) == 0) { out[o++] = '"'; p = semi + 1; continue; }
                if (elen == 4u && memcmp(p + 1, "apos", 4u) == 0) { out[o++] = '\''; p = semi + 1; continue; }
                if (elen >= 2u && p[1] == '#') {
                    uint32_t cp = 0u;
                    int ok = 1;
                    if (p[2] == 'x' || p[2] == 'X') {
                        if (elen < 3u) ok = 0;
                        for (size_t k = 3u; k < elen + 1u && ok; k++) {
                            int h = hex_nibble(p[k]);
                            if (h < 0 || cp > 0x10FFFFu) ok = 0;
                            else cp = (cp << 4) | (uint32_t)h;
                        }
                    } else {
                        for (size_t k = 2u; k < elen + 1u && ok; k++) {
                            if (p[k] < '0' || p[k] > '9' || cp > 0x10FFFFu) ok = 0;
                            else cp = cp * 10u + (uint32_t)(p[k] - '0');
                        }
                    }
                    if (ok && cp > 0u && cp < 0x80u) {
                        out[o++] = (char)cp;
                        p = semi + 1;
                        continue;
                    }
                }
            }
        }
        out[o++] = *p++;
    }
    out[o] = '\0';
}

static const char *find_xml_attr(const char *tag, const char *tag_end, const char *attr, char *out, size_t cap) {
    if (!tag || !tag_end || !attr || !out || cap == 0u) return NULL;
    size_t alen = strlen(attr);
    const char *p = tag;
    if (p < tag_end && *p == '<') p++;
    /* Skip tag name */
    while (p < tag_end && !isspace((unsigned char)*p) && *p != '/' && *p != '>') p++;
    while (p < tag_end) {
        while (p < tag_end && (isspace((unsigned char)*p) || *p == '/')) p++;
        if (p >= tag_end || *p == '>') break;
        const char *ns = p;
        while (p < tag_end && !isspace((unsigned char)*p) && *p != '=' && *p != '/' && *p != '>') p++;
        const char *ne = p;
        while (p < tag_end && isspace((unsigned char)*p)) p++;
        if (p >= tag_end || *p != '=') {
            if (p == ns) p++;
            continue;
        }
        p++; /* skip '=' */
        while (p < tag_end && isspace((unsigned char)*p)) p++;
        if (p >= tag_end) break;
        const char *vs, *ve;
        if (*p == '"' || *p == '\'') {
            char quote = *p++;
            vs = p;
            while (p < tag_end && *p != quote) p++;
            if (p >= tag_end) return NULL;
            ve = p;
            p++; /* skip closing quote */
        } else {
            vs = p;
            while (p < tag_end && !isspace((unsigned char)*p) && *p != '/' && *p != '>') p++;
            ve = p;
        }
        if ((size_t)(ne - ns) == alen) {
            int match = 1;
            for (size_t k = 0; k < alen; k++) {
                if (tolower((unsigned char)ns[k]) != tolower((unsigned char)attr[k])) { match = 0; break; }
            }
            if (match) {
                xml_unescape_into(vs, ve, out, cap);
                return out;
            }
        }
    }
    return NULL;
}

typedef struct {
    char name[1024];
    uint16_t method;
    uint32_t crc;
    uint64_t comp_sz;
    uint64_t uncomp_sz;
    uint64_t lfh_off;
} kp_zip_meta_t;

static uint8_t *zip_find_text_member_fd(
    int fd, uint64_t zlen, const kp_zip_meta_t *metas, int n_meta, const char *target, size_t *out_len
) {
    for (int i = 0; i < n_meta; i++) {
        const char *mn = metas[i].name;
        if (mn[0] == '.' && mn[1] == '/') mn += 2;
        if (strcasecmp_ascii(mn, target) == 0 && metas[i].uncomp_sz > 0 && metas[i].uncomp_sz <= 2u * 1024u * 1024u) {
            uint8_t *raw = NULL;
            if (zip_extract_entry_fd(fd, zlen, metas[i].lfh_off, metas[i].method,
                                     metas[i].comp_sz, metas[i].uncomp_sz, metas[i].crc, 1, &raw) == 0) {
                uint8_t *txt = (uint8_t *)realloc(raw, (size_t)metas[i].uncomp_sz + 1u);
                if (!txt) { free(raw); return NULL; }
                txt[metas[i].uncomp_sz] = '\0';
                if (out_len) *out_len = (size_t)metas[i].uncomp_sz;
                return txt;
            }
        }
    }
    return NULL;
}

static void reorder_epub_entries_by_spine(
    int fd, uint64_t zlen, const kp_zip_meta_t *metas, int n_meta, kp_chapter_src_t *out
) {
    if (out->count <= 1) return;
    uint8_t *cont = zip_find_text_member_fd(fd, zlen, metas, n_meta, "META-INF/container.xml", NULL);
    if (!cont) return;
    char opf_path[512] = "";
    const char *cp = (const char *)cont;
    while ((cp = xml_next_tag(cp)) != NULL) {
        const char *ce = xml_tag_end(cp);
        if (!ce) break;
        if (xml_tag_match(cp, "<rootfile") && find_xml_attr(cp, ce, "full-path", opf_path, sizeof(opf_path))) {
            char norm_opf[512];
            epub_normalize_join("", opf_path, norm_opf, sizeof(norm_opf));
            snprintf(opf_path, sizeof(opf_path), "%s", norm_opf);
            break;
        }
        cp = ce + 1;
    }
    free(cont);
    if (!opf_path[0]) return;

    uint8_t *opf = zip_find_text_member_fd(fd, zlen, metas, n_meta, opf_path, NULL);
    if (!opf) return;

    char opf_dir[512] = "";
    const char *sl = strrchr(opf_path, '/');
    if (sl) {
        size_t dl = (size_t)(sl - opf_path);
        if (dl >= sizeof(opf_dir)) dl = sizeof(opf_dir) - 1u;
        memcpy(opf_dir, opf_path, dl);
        opf_dir[dl] = '\0';
    }

    typedef struct { char id[128]; char href[512]; } kp_opf_item_t;
    kp_opf_item_t *mitems = (kp_opf_item_t *)calloc(2048u, sizeof(kp_opf_item_t));
    int n_mi = 0;
    if (!mitems) { free(opf); return; }

    const char *p = (const char *)opf;
    while ((p = xml_next_tag(p)) != NULL && n_mi < 2048) {
        const char *pe = xml_tag_end(p);
        if (!pe) break;
        if (xml_tag_match(p, "<item")) {
            char id[128] = "", href[512] = "";
            if (find_xml_attr(p, pe, "id", id, sizeof(id)) && find_xml_attr(p, pe, "href", href, sizeof(href))) {
                snprintf(mitems[n_mi].id, sizeof(mitems[n_mi].id), "%s", id);
                epub_normalize_join(opf_dir, href, mitems[n_mi].href, sizeof(mitems[n_mi].href));
                n_mi++;
            }
        }
        p = pe + 1;
    }

    int *rank = (int *)malloc((size_t)out->count * sizeof(int));
    uint8_t *visited_mi = (uint8_t *)calloc((size_t)kp_max_i(1, n_mi), 1u);
    if (rank && visited_mi) {
        for (int i = 0; i < out->count; i++) rank[i] = 1000000000;
        int cur_rank = 0;
        int n_itemrefs = 0;
        p = (const char *)opf;
        /* Cap itemref count and deduplicate manifest items to prevent quadratic XHTML re-inflation DoS */
        while ((p = xml_next_tag(p)) != NULL && n_itemrefs < 4096) {
            const char *pe = xml_tag_end(p);
            if (!pe) break;
            if (!xml_tag_match(p, "<itemref")) { p = pe + 1; continue; }
            n_itemrefs++;
            char idref[128] = "";
            if (find_xml_attr(p, pe, "idref", idref, sizeof(idref))) {
                int midx = -1;
                for (int m = 0; m < n_mi; m++) {
                    if (strcmp(mitems[m].id, idref) == 0) { midx = m; break; }
                }
                if (midx >= 0 && !visited_mi[midx]) {
                    visited_mi[midx] = 1u;
                    const char *href = mitems[midx].href;
                    if (has_image_ext(href)) {
                        for (int k = 0; k < out->count; k++) {
                            if (rank[k] == 1000000000 && strcmp(out->items[k].name, href) == 0) {
                                rank[k] = cur_rank++;
                                break;
                            }
                        }
                    } else {
                        uint8_t *xhtml = zip_find_text_member_fd(fd, zlen, metas, n_meta, href, NULL);
                        if (xhtml) {
                            char xdir[512] = "";
                            const char *xsl = strrchr(href, '/');
                            if (xsl) {
                                size_t dl = (size_t)(xsl - href);
                                if (dl >= sizeof(xdir)) dl = sizeof(xdir) - 1u;
                                memcpy(xdir, href, dl);
                                xdir[dl] = '\0';
                            }
                            const char *xp = (const char *)xhtml;
                            while ((xp = xml_next_tag(xp)) != NULL) {
                                const char *xe = xml_tag_end(xp);
                                if (!xe) break;
                                if (xml_tag_match(xp, "<img") || xml_tag_match(xp, "<image")) {
                                    char src[512] = "";
                                    if (!find_xml_attr(xp, xe, "src", src, sizeof(src))
                                        && !find_xml_attr(xp, xe, "xlink:href", src, sizeof(src))) {
                                        find_xml_attr(xp, xe, "href", src, sizeof(src));
                                    }
                                    if (src[0]) {
                                        char norm[512];
                                        epub_normalize_join(xdir, src, norm, sizeof(norm));
                                        for (int k = 0; k < out->count; k++) {
                                            if (rank[k] == 1000000000 && strcmp(out->items[k].name, norm) == 0) {
                                                rank[k] = cur_rank++;
                                                break;
                                            }
                                        }
                                    }
                                }
                                xp = xe + 1;
                            }
                            free(xhtml);
                        }
                    }
                }
            }
            p = pe + 1;
        }
        if (cur_rank > 0) {
            /* Stable insertion sort: spine-ordered items first, unreferenced items retain natural order */
            for (int i = 1; i < out->count; i++) {
                kp_src_entry_t ki = out->items[i];
                int kr = rank[i];
                int j = i - 1;
                while (j >= 0 && rank[j] > kr) {
                    out->items[j + 1] = out->items[j];
                    rank[j + 1] = rank[j];
                    j--;
                }
                out->items[j + 1] = ki;
                rank[j + 1] = kr;
            }
        }
    }
    free(visited_mi);
    free(rank);
    free(mitems);
    free(opf);
}

static int open_zip_chapter_src(const char *path, kp_chapter_src_t *out) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 22) {
        close(fd);
        return -1;
    }
    uint64_t zlen = (uint64_t)st.st_size;
    size_t tail_len = (zlen > 65557ULL) ? 65557u : (size_t)zlen;
    uint64_t tail_off = zlen - (uint64_t)tail_len;
    uint8_t *tail = (uint8_t *)calloc(tail_len, 1u);
    if (!tail || pread_full(fd, tail, tail_len, tail_off) != 0) {
        free(tail);
        close(fd);
        return -1;
    }

    /* Locate End of Central Directory (EOCD) validating exact comment length */
    size_t eocd_rel = SIZE_MAX;
    for (size_t p = tail_len - 22u; ; p--) {
        if (rd_u32(tail + p) == 0x06054b50u && p + 22u + (size_t)rd_u16(tail + p + 20) == tail_len) {
            eocd_rel = p;
            break;
        }
        if (p == 0u) break;
    }
    if (eocd_rel == SIZE_MAX) {
        free(tail);
        close(fd);
        return -1;
    }

    uint64_t eocd_off = tail_off + (uint64_t)eocd_rel;
    uint64_t n_entries = rd_u16(tail + eocd_rel + 10);
    uint64_t cd_size = rd_u32(tail + eocd_rel + 12);
    uint64_t cd_off = rd_u32(tail + eocd_rel + 16);
    free(tail);

    /* Optional ZIP64 EOCD locator (20 bytes immediately preceding EOCD) */
    if ((n_entries == 0xFFFFu || cd_size == 0xFFFFFFFFu || cd_off == 0xFFFFFFFFu) && eocd_off >= 20u) {
        uint8_t loc[20];
        if (pread_full(fd, loc, 20u, eocd_off - 20u) == 0 && rd_u32(loc) == 0x07064b50u) {
            uint64_t z64_off = rd_u64(loc + 8u);
            if (z64_off <= zlen && zlen - z64_off >= 56u) {
                uint8_t z64[56];
                if (pread_full(fd, z64, 56u, z64_off) == 0 && rd_u32(z64) == 0x06064b50u) {
                    n_entries = rd_u64(z64 + 32u);
                    cd_size = rd_u64(z64 + 40u);
                    cd_off = rd_u64(z64 + 48u);
                }
            }
        }
    }
    if (cd_off > zlen || cd_size > zlen - cd_off || cd_size > 64ULL * 1024ULL * 1024ULL) {
        close(fd);
        return -1;
    }

    uint8_t *cd_buf = (uint8_t *)calloc(cd_size ? (size_t)cd_size : 1u, 1u);
    if (!cd_buf || (cd_size > 0u && pread_full(fd, cd_buf, (size_t)cd_size, cd_off) != 0)) {
        free(cd_buf);
        close(fd);
        return -1;
    }
    size_t cd_len = (size_t)cd_size;

    int is_epub = is_epub_ext(path);
    kp_zip_meta_t *metas = NULL;
    int n_meta = 0, cap_meta = 0;

    uint64_t total_uncomp = 0u;
    size_t pos = 0u;
    for (uint64_t ei = 0; ei < n_entries && cd_len - pos >= 46u; ei++) {
        if (rd_u32(cd_buf + pos) != 0x02014b50u) break;
        uint16_t flags = rd_u16(cd_buf + pos + 8);
        uint16_t method = rd_u16(cd_buf + pos + 10);
        uint32_t cd_crc = rd_u32(cd_buf + pos + 16);
        uint64_t comp_sz = rd_u32(cd_buf + pos + 20);
        uint64_t uncomp_sz = rd_u32(cd_buf + pos + 24);
        uint16_t nlen = rd_u16(cd_buf + pos + 28);
        uint16_t elen = rd_u16(cd_buf + pos + 30);
        uint16_t clen = rd_u16(cd_buf + pos + 32);
        uint64_t lfh_off = rd_u32(cd_buf + pos + 42);
        size_t hdr_extra = 46u + (size_t)nlen + (size_t)elen + (size_t)clen;
        if (hdr_extra > cd_len - pos) break;
        size_t next_pos = pos + hdr_extra;

        /* ZIP64 extra field support */
        if (comp_sz == 0xFFFFFFFFu || uncomp_sz == 0xFFFFFFFFu || lfh_off == 0xFFFFFFFFu) {
            size_t ep = pos + 46u + (size_t)nlen, eend = ep + (size_t)elen;
            while (eend - ep >= 4u) {
                uint16_t tag = rd_u16(cd_buf + ep), sz = rd_u16(cd_buf + ep + 2);
                ep += 4u;
                if ((size_t)sz > eend - ep) break;
                if (tag == 0x0001u) {
                    size_t q = ep, fend = ep + (size_t)sz;
                    if (uncomp_sz == 0xFFFFFFFFu && fend - q >= 8u) { uncomp_sz = rd_u64(cd_buf + q); q += 8u; }
                    if (comp_sz == 0xFFFFFFFFu && fend - q >= 8u) { comp_sz = rd_u64(cd_buf + q); q += 8u; }
                    if (lfh_off == 0xFFFFFFFFu && fend - q >= 8u) { lfh_off = rd_u64(cd_buf + q); }
                }
                ep += (size_t)sz;
            }
        }

        const uint8_t *raw_name = cd_buf + pos + 46u;
        pos = next_pos;
        if (nlen == 0u || nlen >= 1024u || memchr(raw_name, '\0', (size_t)nlen) != NULL) continue;
        char name[1024];
        memcpy(name, raw_name, (size_t)nlen);
        name[nlen] = '\0';

        if (flags & 1u) continue;
        if (is_epub && is_safe_zip_path_only(name) && !has_image_ext(name)) {
            if (n_meta >= cap_meta && cap_meta < 4096) {
                int nc = cap_meta ? cap_meta * 2 : 64;
                kp_zip_meta_t *nm = (kp_zip_meta_t *)realloc(metas, (size_t)nc * sizeof(kp_zip_meta_t));
                if (nm) { metas = nm; cap_meta = nc; }
            }
            if (n_meta < cap_meta) {
                snprintf(metas[n_meta].name, sizeof(metas[n_meta].name), "%s", name);
                metas[n_meta].method = method;
                metas[n_meta].crc = cd_crc;
                metas[n_meta].comp_sz = comp_sz;
                metas[n_meta].uncomp_sz = uncomp_sz;
                metas[n_meta].lfh_off = lfh_off;
                n_meta++;
            }
            continue;
        }
        if (!is_safe_zip_member(name)) continue;
        if (uncomp_sz == 0u || uncomp_sz > KP_MAX_IMAGE_FILE_BYTES) continue;
        if (uncomp_sz > (2ULL * 1024ULL * 1024ULL * 1024ULL) - total_uncomp) {
            free(metas); free(cd_buf); close(fd); chapter_src_free(out); return -1;
        }
        total_uncomp += uncomp_sz;
        if (chapter_src_push_zip(out, name, method, cd_crc, comp_sz, uncomp_sz, lfh_off) != 0) {
            free(metas); free(cd_buf); close(fd); chapter_src_free(out); return -1;
        }
    }
    free(cd_buf);

    if (out->count > 1) qsort(out->items, (size_t)out->count, sizeof(kp_src_entry_t), cmp_src_entry);
    if (is_epub && metas && n_meta > 0) {
        reorder_epub_entries_by_spine(fd, zlen, metas, n_meta, out);
    }
    free(metas);
    out->kind = KP_SRC_ZIP;
    out->zip_fd = fd;
    out->zip_size = zlen;
    return 0;
}

typedef struct {
    dev_t dev;
    ino_t ino;
} kp_devino_t;

static int walk_dir_entries(
    const char *root, const char *rel, kp_chapter_src_t *out, kp_devino_t **seen, int *n_seen, int *cap_seen, int depth
) {
    if (depth >= 64) return 0;
    char cur[2048];
    if (rel && rel[0]) snprintf(cur, sizeof(cur), "%s/%s", root, rel);
    else snprintf(cur, sizeof(cur), "%s", root);

    struct stat dst;
    if (stat(cur, &dst) != 0 || !S_ISDIR(dst.st_mode)) return 0;
    for (int i = 0; i < *n_seen; i++) {
        if ((*seen)[i].dev == dst.st_dev && (*seen)[i].ino == dst.st_ino) return 0;
    }
    if (*n_seen >= *cap_seen) {
        int nc = (*cap_seen) ? (*cap_seen) * 2 : 32;
        kp_devino_t *p = (kp_devino_t *)realloc(*seen, (size_t)nc * sizeof(kp_devino_t));
        if (!p) return -1;
        *seen = p; *cap_seen = nc;
    }
    (*seen)[(*n_seen)++] = (kp_devino_t){ dst.st_dev, dst.st_ino };

    DIR *dp = opendir(cur);
    if (!dp) return 0;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char child_rel[2048], child_full[4096];
        int nr;
        if (rel && rel[0]) nr = snprintf(child_rel, sizeof(child_rel), "%s/%s", rel, de->d_name);
        else nr = snprintf(child_rel, sizeof(child_rel), "%s", de->d_name);
        if (nr <= 0 || (size_t)nr >= sizeof(child_rel)) continue;
        int nf = snprintf(child_full, sizeof(child_full), "%s/%s", root, child_rel);
        if (nf <= 0 || (size_t)nf >= sizeof(child_full)) continue;
        struct stat cst;
        if (stat(child_full, &cst) != 0) continue;
        if (S_ISDIR(cst.st_mode)) {
            if (walk_dir_entries(root, child_rel, out, seen, n_seen, cap_seen, depth + 1) != 0) {
                closedir(dp);
                return -1;
            }
        } else if (S_ISREG(cst.st_mode) && has_image_ext(de->d_name)) {
            if (chapter_src_push_file(out, child_rel, child_full) != 0) {
                closedir(dp);
                return -1;
            }
        }
    }
    closedir(dp);
    return 0;
}

static int open_chapter_src(const char *source_path, kp_chapter_src_t *out) {
    chapter_src_init(out);
    struct stat st;
    if (stat(source_path, &st) != 0) return -1;
    if (S_ISDIR(st.st_mode)) {
        kp_devino_t *seen = NULL;
        int ns = 0, cs = 0;
        int rc = walk_dir_entries(source_path, "", out, &seen, &ns, &cs, 0);
        free(seen);
        if (rc != 0) { chapter_src_free(out); return -1; }
        if (out->count > 1) qsort(out->items, (size_t)out->count, sizeof(kp_src_entry_t), cmp_src_entry);
        out->kind = KP_SRC_DIR;
        return 0;
    }
    if (S_ISREG(st.st_mode)) {
        if (is_cbz_ext(source_path)) return open_zip_chapter_src(source_path, out);
        if (has_image_ext(source_path)) {
            out->kind = KP_SRC_SINGLE;
            return chapter_src_push_file(out, source_path, source_path);
        }
    }
    return -1;
}

static int chapter_src_read_item(
    const kp_chapter_src_t *src, int idx, uint8_t **out_data, size_t *out_len
) {
    *out_data = NULL;
    *out_len = 0u;
    if (!src || idx < 0 || idx >= src->count) return -1;
    const kp_src_entry_t *it = &src->items[idx];
    if (src->kind == KP_SRC_ZIP) {
        uint8_t *raw = NULL;
        if (zip_extract_entry_fd(src->zip_fd, src->zip_size, it->lfh_off, it->method,
                                 it->comp_sz, it->uncomp_sz, it->crc, 1, &raw) != 0) {
            return -1;
        }
        *out_data = raw;
        *out_len = (size_t)it->uncomp_sz;
        return 0;
    }
    if (!it->file_path) return -1;
    size_t flen = 0u;
    uint8_t *fdata = read_entire_file(it->file_path, &flen);
    if (!fdata) return -1;
    *out_data = fdata;
    *out_len = flen;
    return 0;
}

/* =========================================================================
 * Parallel Chapter Encoder + Atomic Binary Cache
 * ========================================================================= */

KP_API void kp_blob_list_free(kp_blob_list_t *list) {
    if (!list) return;
    free(list->offsets);
    free(list->sizes);
    free(list->rots);
    free(list->data);
    memset(list, 0, sizeof(*list));
}

KP_API void kp_canvas_list_free(kp_canvas_list_t *list) {
    if (!list) return;
    free(list->widths);
    free(list->heights);
    free(list->rots);
    free(list->offsets);
    free(list->data);
    memset(list, 0, sizeof(*list));
}

static uint64_t fnv1a_update(uint64_t h, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

typedef struct {
    char *rel;
    off_t sz;
    struct timespec mtim;
} kp_dir_sig_entry_t;

typedef struct {
    kp_dir_sig_entry_t *items;
    int len;
    int cap;
} kp_dir_sig_list_t;

static int cmp_dir_sig_entry(const void *a, const void *b) {
    const kp_dir_sig_entry_t *da = (const kp_dir_sig_entry_t *)a;
    const kp_dir_sig_entry_t *db = (const kp_dir_sig_entry_t *)b;
    return strcmp(da->rel, db->rel);
}

#ifdef __APPLE__
#define KP_STAT_MTIM(st) ((st).st_mtimespec)
#else
#define KP_STAT_MTIM(st) ((st).st_mtim)
#endif

static void walk_dir_sig(
    const char *root, const char *rel, kp_dir_sig_list_t *list, kp_devino_t **seen, int *n_seen, int *cap_seen, int depth
) {
    if (depth >= 64) return;
    char cur[2048];
    if (rel && rel[0]) snprintf(cur, sizeof(cur), "%s/%s", root, rel);
    else snprintf(cur, sizeof(cur), "%s", root);
    struct stat dst;
    if (stat(cur, &dst) != 0 || !S_ISDIR(dst.st_mode)) return;
    for (int i = 0; i < *n_seen; i++) {
        if ((*seen)[i].dev == dst.st_dev && (*seen)[i].ino == dst.st_ino) return;
    }
    if (*n_seen >= *cap_seen) {
        int nc = (*cap_seen) ? (*cap_seen) * 2 : 32;
        kp_devino_t *p = (kp_devino_t *)realloc(*seen, (size_t)nc * sizeof(kp_devino_t));
        if (!p) return;
        *seen = p; *cap_seen = nc;
    }
    (*seen)[(*n_seen)++] = (kp_devino_t){ dst.st_dev, dst.st_ino };

    DIR *dp = opendir(cur);
    if (!dp) return;
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        if (de->d_name[0] == '.') continue;
        char child_rel[2048], child_full[4096];
        int nr = (rel && rel[0])
            ? snprintf(child_rel, sizeof(child_rel), "%s/%s", rel, de->d_name)
            : snprintf(child_rel, sizeof(child_rel), "%s", de->d_name);
        if (nr <= 0 || (size_t)nr >= sizeof(child_rel)) continue;
        int nf = snprintf(child_full, sizeof(child_full), "%s/%s", root, child_rel);
        if (nf <= 0 || (size_t)nf >= sizeof(child_full)) continue;
        struct stat cst;
        if (stat(child_full, &cst) != 0) continue;
        if (S_ISDIR(cst.st_mode)) {
            walk_dir_sig(root, child_rel, list, seen, n_seen, cap_seen, depth + 1);
        } else if (S_ISREG(cst.st_mode) && has_image_ext(de->d_name)) {
            if (list->len >= list->cap) {
                int nc = list->cap ? list->cap * 2 : 32;
                kp_dir_sig_entry_t *ni = (kp_dir_sig_entry_t *)realloc(list->items, (size_t)nc * sizeof(kp_dir_sig_entry_t));
                if (!ni) continue;
                list->items = ni; list->cap = nc;
            }
            char *rdup = strdup(child_rel);
            if (!rdup) continue;
            list->items[list->len++] = (kp_dir_sig_entry_t){ rdup, cst.st_size, KP_STAT_MTIM(cst) };
        }
    }
    closedir(dp);
}

static int compute_chapter_cache_key(
    const char *source_path, const kp_config_t *cfg, const kp_rtmdet_t *det, int is_first_chapter, char out_key[33]
) {
    char sig[512];
    if (kp_config_cache_signature(cfg, sig, (int)sizeof(sig)) < 0) return -1;
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    h1 = fnv1a_update(h1, sig, strlen(sig));
    h2 = fnv1a_update(h2, sig, strlen(sig));
    const char *det_id = det ? kp_rtmdet_cache_id(det) : "Symbolic";
    uint8_t has_det = det ? 1u : 0u;
    h1 = fnv1a_update(h1, &has_det, 1u);
    h2 = fnv1a_update(h2, det_id, strlen(det_id));
    h1 = fnv1a_update(h1, source_path, strlen(source_path));
    h2 = fnv1a_update(h2, &is_first_chapter, sizeof(is_first_chapter));
    struct stat st;
    if (stat(source_path, &st) == 0) {
        if (S_ISDIR(st.st_mode)) {
            kp_dir_sig_list_t dlist = {0};
            kp_devino_t *seen = NULL;
            int ns = 0, cs = 0;
            walk_dir_sig(source_path, "", &dlist, &seen, &ns, &cs, 0);
            free(seen);
            if (dlist.len > 1) qsort(dlist.items, (size_t)dlist.len, sizeof(kp_dir_sig_entry_t), cmp_dir_sig_entry);
            for (int i = 0; i < dlist.len; i++) {
                h1 = fnv1a_update(h1, dlist.items[i].rel, strlen(dlist.items[i].rel) + 1u);
                h1 = fnv1a_update(h1, &dlist.items[i].sz, sizeof(dlist.items[i].sz));
                h2 = fnv1a_update(h2, &dlist.items[i].mtim, sizeof(dlist.items[i].mtim));
                free(dlist.items[i].rel);
            }
            free(dlist.items);
        } else {
            h1 = fnv1a_update(h1, &st.st_size, sizeof(st.st_size));
            h1 = fnv1a_update(h1, &KP_STAT_MTIM(st), sizeof(KP_STAT_MTIM(st)));
            h2 = fnv1a_update(h2, &st.st_ino, sizeof(st.st_ino));
        }
    }
    snprintf(out_key, 33u, "%016llx%016llx", (unsigned long long)h1, (unsigned long long)h2);
    return 0;
}

static int read_cache_file(const char *path, kp_blob_list_t *out) {
    size_t len = 0;
    uint8_t *buf = read_entire_file(path, &len);
    /* Layout: [4B magic "KP10"][4B count][8B data_len][cnt*12B entries][data_len B data][4B CRC-32] */
    if (!buf || len < 20u || memcmp(buf, KP_CACHE_MAGIC, 4) != 0) { free(buf); return -1; }
    uint32_t stored_crc = rd_u32(buf + len - 4u);
    uint32_t calc_crc = (uint32_t)crc32(0UL, buf, (uInt)(len - 4u));
    if (stored_crc != calc_crc) { free(buf); return -1; }
    int32_t cnt = (int32_t)rd_u32(buf + 4);
    int64_t dlen = (int64_t)rd_u64(buf + 8);
    if (cnt < 0 || cnt > 65535 || dlen < 0) { free(buf); return -1; }
    size_t hdr = 16u + (size_t)cnt * 12u;
    if (hdr > len - 4u || (uint64_t)((len - 4u) - hdr) != (uint64_t)dlen) { free(buf); return -1; }

    memset(out, 0, sizeof(*out));
    out->count = cnt;
    out->data_len = dlen;
    if (cnt > 0) {
        out->offsets = (int32_t *)malloc((size_t)cnt * sizeof(int32_t));
        out->sizes = (int32_t *)malloc((size_t)cnt * sizeof(int32_t));
        out->rots = (int32_t *)malloc((size_t)cnt * sizeof(int32_t));
        out->data = (uint8_t *)malloc(dlen ? (size_t)dlen : 1u);
        if (!out->offsets || !out->sizes || !out->rots || !out->data) {
            kp_blob_list_free(out); free(buf); return -1;
        }
        for (int i = 0; i < cnt; i++) {
            const uint8_t *e = buf + 16u + (size_t)i * 12u;
            out->offsets[i] = (int32_t)rd_u32(e + 0);
            out->sizes[i] = (int32_t)rd_u32(e + 4);
            out->rots[i] = (int32_t)rd_u32(e + 8);
            if (out->offsets[i] < 0 || out->sizes[i] < 0 || (int64_t)out->offsets[i] + out->sizes[i] > dlen) {
                kp_blob_list_free(out); free(buf); return -1;
            }
        }
        if (dlen > 0) memcpy(out->data, buf + hdr, (size_t)dlen);
    }
    free(buf);
    return 0;
}

static void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
static void wr_u64(uint8_t *p, uint64_t v) {
    wr_u32(p, (uint32_t)(v & 0xFFFFFFFFu)); wr_u32(p + 4, (uint32_t)(v >> 32));
}

static void mkdir_p(const char *dir) {
    char tmp[1024];
    int n = snprintf(tmp, sizeof(tmp), "%s", dir);
    if (n <= 0 || (size_t)n >= sizeof(tmp)) return;
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0755);
            *p = '/';
        }
    }
    (void)mkdir(tmp, 0755);
}

/* Read process umask without mutating global state (avoids POSIX umask(0) multithreaded race). */
static mode_t kp_read_process_umask(void) {
    mode_t um = (mode_t)0022;
#ifdef __linux__
    FILE *fp = fopen("/proc/self/status", "r");
    if (fp) {
        char line[128];
        while (fgets(line, sizeof(line), fp)) {
            if (strncmp(line, "Umask:", 6) == 0) {
                unsigned int parsed = 0u;
                if (sscanf(line + 6, "%o", &parsed) == 1) {
                    um = (mode_t)(parsed & 0777u);
                }
                break;
            }
        }
        fclose(fp);
    }
#endif
    return um;
}

static int atomic_write_file(const char *path, const uint8_t *buf, size_t len) {
    char tmp[1152];
    int tn = snprintf(tmp, sizeof(tmp), "%s.tmp.XXXXXX", path);
    if (tn <= 0 || (size_t)tn >= sizeof(tmp)) return -1;
    int fd = mkstemp(tmp);
    if (fd < 0) return -1;
    mode_t um = kp_read_process_umask();
    (void)fchmod(fd, (mode_t)(0666 & ~um));
    size_t written = 0;
    while (written < len) {
        ssize_t n = write(fd, buf + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            unlink(tmp);
            return -1;
        }
        if (n == 0) { close(fd); unlink(tmp); return -1; }
        written += (size_t)n;
    }
    int frc = fsync(fd);
    int crc = close(fd);
    if (frc != 0 || crc != 0) { unlink(tmp); return -1; }
    if (rename(tmp, path) != 0) { unlink(tmp); return -1; }
    return 0;
}

static void write_cache_file(const char *path, const kp_blob_list_t *bl) {
    size_t hdr = 16u + (size_t)bl->count * 12u;
    size_t tot = hdr + (size_t)bl->data_len + 4u;
    uint8_t *buf = (uint8_t *)malloc(tot);
    if (!buf) return;
    memcpy(buf, KP_CACHE_MAGIC, 4);
    wr_u32(buf + 4, (uint32_t)bl->count);
    wr_u64(buf + 8, (uint64_t)bl->data_len);
    for (int i = 0; i < bl->count; i++) {
        uint8_t *e = buf + 16u + (size_t)i * 12u;
        wr_u32(e + 0, (uint32_t)bl->offsets[i]);
        wr_u32(e + 4, (uint32_t)bl->sizes[i]);
        wr_u32(e + 8, (uint32_t)bl->rots[i]);
    }
    if (bl->data_len > 0) memcpy(buf + hdr, bl->data, (size_t)bl->data_len);
    uint32_t crc = (uint32_t)crc32(0UL, buf, (uInt)(tot - 4u));
    wr_u32(buf + tot - 4u, crc);
    (void)atomic_write_file(path, buf, tot);
    free(buf);
}

typedef struct {
    const kp_chapter_src_t *src;
    const kp_config_t *cfg;
    kp_rtmdet_t *det;
    int is_first_chapter;
    int render_blobs;
    kp_page_result_t *results;
    int *rc_arr;
    pthread_mutex_t mu;
    int next_idx;
} kp_pool_ctx_t;

static int encode_single_src_item(
    const kp_chapter_src_t *src, int idx, const kp_config_t *cfg,
    kp_rtmdet_t *det, int is_cov, int render_blobs, kp_page_result_t *out_res
) {
    uint8_t *raw = NULL;
    size_t raw_len = 0u;
    if (chapter_src_read_item(src, idx, &raw, &raw_len) != 0) return -1;
    uint8_t *gray = NULL;
    int w = 0, h = 0;
    int drc = kp_decode_image_mem_to_gray(raw, raw_len, cfg->contrast_preserving_color, &gray, &w, &h);
    free(raw);
    if (drc != 0) return -1;
    int rc = kp_process_page_with_detector_u8(
        gray, w, h, cfg, is_cov, render_blobs,
        det ? rtmdet_detector_adapter : NULL, det, out_res
    );
    free(gray);
    return rc;
}

static void *pool_worker(void *arg) {
    kp_pool_ctx_t *ctx = (kp_pool_ctx_t *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        int idx = ctx->next_idx++;
        pthread_mutex_unlock(&ctx->mu);
        if (idx >= ctx->src->count) break;
        int is_cov = (ctx->is_first_chapter && idx == 0) ? 1 : 0;
        ctx->rc_arr[idx] = encode_single_src_item(
            ctx->src, idx, ctx->cfg, ctx->det, is_cov, ctx->render_blobs, &ctx->results[idx]
        );
    }
    return NULL;
}

static int encode_chapter_pages_internal(
    const char *source_path,
    const kp_config_t *cfg,
    kp_rtmdet_t *det,
    int workers,
    int is_first_chapter,
    int render_blobs,
    kp_page_result_t **out_res,
    int *out_count
) {
    *out_res = NULL;
    *out_count = 0;
    kp_chapter_src_t src;
    if (open_chapter_src(source_path, &src) != 0) { chapter_src_free(&src); return -1; }
    if (src.count == 0) { chapter_src_free(&src); return 0; }

    kp_page_result_t *res = (kp_page_result_t *)calloc((size_t)src.count, sizeof(kp_page_result_t));
    int *rcs = (int *)calloc((size_t)src.count, sizeof(int));
    if (!res || !rcs) { free(res); free(rcs); chapter_src_free(&src); return -1; }

    int n_thr = kp_clamp_i(workers, 1, kp_min_i(16, src.count));
    if (n_thr == 1) {
        for (int i = 0; i < src.count; i++) {
            int is_cov = (is_first_chapter && i == 0) ? 1 : 0;
            rcs[i] = encode_single_src_item(&src, i, cfg, det, is_cov, render_blobs, &res[i]);
        }
    } else {
        kp_pool_ctx_t ctx = { &src, cfg, det, is_first_chapter, render_blobs, res, rcs, PTHREAD_MUTEX_INITIALIZER, 0 };
        pthread_t thrs[16];
        int created = 0;
        for (int t = 0; t < n_thr; t++) {
            if (pthread_create(&thrs[created], NULL, pool_worker, &ctx) == 0) {
                created++;
            }
        }
        if (created == 0) {
            pool_worker(&ctx);
        } else {
            for (int t = 0; t < created; t++) pthread_join(thrs[t], NULL);
        }
        pthread_mutex_destroy(&ctx.mu);
    }

    int failed = 0;
    for (int i = 0; i < src.count; i++) {
        if (rcs[i] != 0) {
            fprintf(stderr, "[komapress] Error: failed to decode/encode page '%s' in '%s'\n",
                    src.items[i].name ? src.items[i].name : "<unnamed>", source_path);
            failed = 1;
            break;
        }
    }
    int n_pages = src.count;
    free(rcs);
    chapter_src_free(&src);
    if (failed) {
        for (int i = 0; i < n_pages; i++) kp_page_result_free(&res[i]);
        free(res);
        return -1;
    }
    *out_res = res;
    *out_count = n_pages;
    return 0;
}

KP_API int kp_encode_chapter_cached(
    const char *source_path,
    const char *cache_dir,
    const kp_config_t *cfg,
    kp_rtmdet_t *det,
    int workers,
    int is_first_chapter,
    kp_blob_list_t *out_blobs
) {
    if (!source_path || !cfg || !out_blobs) return -1;
    memset(out_blobs, 0, sizeof(*out_blobs));

    char cache_path[1088] = "";
    if (cache_dir && cache_dir[0]) {
        mkdir_p(cache_dir);
        char key[33];
        if (compute_chapter_cache_key(source_path, cfg, det, is_first_chapter, key) == 0) {
            int cn = snprintf(cache_path, sizeof(cache_path), "%s/%s.kp10", cache_dir, key);
            if (cn > 0 && (size_t)cn < sizeof(cache_path)) {
                if (read_cache_file(cache_path, out_blobs) == 0) return 0;
            } else {
                cache_path[0] = '\0';
            }
        }
    }

    kp_page_result_t *res = NULL;
    int n_pages = 0;
    if (encode_chapter_pages_internal(source_path, cfg, det, workers, is_first_chapter, 1, &res, &n_pages) != 0) {
        return -1;
    }
    if (n_pages == 0) return 0;

    int32_t total_screens = 0;
    int64_t total_bytes = 0;
    for (int i = 0; i < n_pages; i++) {
        if (total_screens > INT32_MAX - res[i].n_screens || total_bytes > (int64_t)INT32_MAX - res[i].blobs_len) {
            for (int j = 0; j < n_pages; j++) kp_page_result_free(&res[j]);
            free(res);
            return -1;
        }
        total_screens += res[i].n_screens;
        total_bytes += res[i].blobs_len;
    }

    if (total_screens > 0) {
        out_blobs->offsets = (int32_t *)malloc((size_t)total_screens * sizeof(int32_t));
        out_blobs->sizes = (int32_t *)malloc((size_t)total_screens * sizeof(int32_t));
        out_blobs->rots = (int32_t *)malloc((size_t)total_screens * sizeof(int32_t));
        out_blobs->data = (uint8_t *)malloc((size_t)total_bytes);
        if (!out_blobs->offsets || !out_blobs->sizes || !out_blobs->rots || !out_blobs->data) {
            for (int i = 0; i < n_pages; i++) kp_page_result_free(&res[i]);
            free(res);
            kp_blob_list_free(out_blobs);
            return -1;
        }
        int32_t si = 0;
        int64_t off = 0;
        for (int i = 0; i < n_pages; i++) {
            for (int s = 0; s < res[i].n_screens; s++) {
                int32_t bsz = res[i].blob_sizes[s];
                out_blobs->offsets[si] = (int32_t)off;
                out_blobs->sizes[si] = bsz;
                out_blobs->rots[si] = res[i].screen_rot[s];
                memcpy(out_blobs->data + off, res[i].blobs_u8 + res[i].blob_offsets[s], (size_t)bsz);
                off += bsz;
                si++;
            }
        }
        out_blobs->count = total_screens;
        out_blobs->data_len = total_bytes;
    }

    for (int i = 0; i < n_pages; i++) kp_page_result_free(&res[i]);
    free(res);

    if (cache_path[0] && out_blobs->count > 0) write_cache_file(cache_path, out_blobs);
    return 0;
}

KP_API int kp_encode_chapter_canvases(
    const char *source_path,
    const kp_config_t *cfg,
    kp_rtmdet_t *det,
    int workers,
    int is_first_chapter,
    kp_canvas_list_t *out_canvases
) {
    if (!source_path || !cfg || !out_canvases) return -1;
    memset(out_canvases, 0, sizeof(*out_canvases));

    kp_page_result_t *res = NULL;
    int n_pages = 0;
    if (encode_chapter_pages_internal(source_path, cfg, det, workers, is_first_chapter, 0, &res, &n_pages) != 0) {
        return -1;
    }
    if (n_pages == 0) return 0;

    int32_t total_screens = 0;
    int64_t total_bytes = 0;
    for (int i = 0; i < n_pages; i++) {
        if (total_screens > INT32_MAX - res[i].n_screens || total_bytes > INT64_MAX - res[i].canvases_len) {
            for (int j = 0; j < n_pages; j++) kp_page_result_free(&res[j]);
            free(res);
            return -1;
        }
        total_screens += res[i].n_screens;
        total_bytes += res[i].canvases_len;
    }

    if (total_screens > 0) {
        out_canvases->widths = (int32_t *)malloc((size_t)total_screens * sizeof(int32_t));
        out_canvases->heights = (int32_t *)malloc((size_t)total_screens * sizeof(int32_t));
        out_canvases->rots = (int32_t *)malloc((size_t)total_screens * sizeof(int32_t));
        out_canvases->offsets = (int64_t *)malloc((size_t)total_screens * sizeof(int64_t));
        out_canvases->data = (uint8_t *)malloc(total_bytes ? (size_t)total_bytes : 1u);
        if (!out_canvases->widths || !out_canvases->heights || !out_canvases->rots
            || !out_canvases->offsets || !out_canvases->data) {
            for (int i = 0; i < n_pages; i++) kp_page_result_free(&res[i]);
            free(res);
            kp_canvas_list_free(out_canvases);
            return -1;
        }
        int32_t si = 0;
        int64_t off = 0;
        for (int i = 0; i < n_pages; i++) {
            for (int s = 0; s < res[i].n_screens; s++) {
                int32_t sw = res[i].screen_w[s];
                int32_t sh = res[i].screen_h[s];
                int64_t csz = (int64_t)sw * (int64_t)sh;
                out_canvases->widths[si] = sw;
                out_canvases->heights[si] = sh;
                out_canvases->rots[si] = res[i].screen_rot[s];
                out_canvases->offsets[si] = off;
                memcpy(out_canvases->data + off, res[i].canvases_u8 + res[i].canvas_offsets[s], (size_t)csz);
                off += csz;
                si++;
            }
        }
        out_canvases->count = total_screens;
        out_canvases->data_len = total_bytes;
    }

    for (int i = 0; i < n_pages; i++) kp_page_result_free(&res[i]);
    free(res);
    return 0;
}

/* =========================================================================
 * XTC / XTCH File Writer & Inspector
 * ========================================================================= */

KP_API int kp_xtc_build_file(
    const char *output_path,
    const char *title,
    const char *author,
    const char *publisher,
    const char *language,
    const char *const *chapter_names,
    const int *chapter_page_counts,
    int n_chapters,
    const uint8_t *const *page_blobs,
    const int *page_sizes,
    const int *page_rots,
    int n_pages,
    const kp_config_t *cfg,
    int *out_total_pages,
    int64_t *out_bytes
) {
    if (!output_path || !cfg || n_pages <= 0 || !page_blobs || !page_sizes) return -1;
    int *starts1 = NULL, *ends1 = NULL;
    if (n_chapters > 0 && chapter_page_counts) {
        starts1 = (int *)malloc((size_t)n_chapters * sizeof(int));
        ends1 = (int *)malloc((size_t)n_chapters * sizeof(int));
        if (!starts1 || !ends1) { free(starts1); free(ends1); return -1; }
        int64_t cur = 1;
        for (int c = 0; c < n_chapters; c++) {
            int cnt = chapter_page_counts[c];
            if (cnt <= 0 || cur > (int64_t)n_pages || (int64_t)cnt > (int64_t)n_pages - cur + 1) {
                free(starts1);
                free(ends1);
                return -1;
            }
            starts1[c] = (int)cur;
            ends1[c] = (int)(cur + (int64_t)cnt - 1);
            cur += (int64_t)cnt;
        }
    }

    int eff_ins[4] = {
        kp_clamp_i64_to_i((int64_t)cfg->bezel_insets[0] + (int64_t)cfg->status_bar_reserve_top, 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i(cfg->bezel_insets[1], 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i64_to_i((int64_t)cfg->bezel_insets[2] + (int64_t)cfg->status_bar_reserve_bottom, 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i(cfg->bezel_insets[3], 0, KOMAPRESS_MAX_DIM),
    };
    uint8_t *buf = NULL;
    uint64_t sz = 0;
    int rc = kp_xtc_build_mem(
        cfg->bit_depth, cfg->width, cfg->height, cfg->rtl,
        title ? title : "", author ? author : "", publisher ? publisher : "",
        (language && language[0]) ? language : "en",
        (uint32_t)time(NULL),
        chapter_names, starts1, ends1, n_chapters,
        page_blobs, page_sizes, page_rots, n_pages,
        cfg->progress_bar, cfg->progress_bar_height, cfg->progress_bar_skip_cover,
        cfg->page_numbers, eff_ins, cfg->footer_corner_pad,
        cfg->embed_thumbnail, &buf, &sz
    );
    free(starts1); free(ends1);
    if (rc != 0 || !buf) { kp_free_buf(buf); return -1; }

    rc = atomic_write_file(output_path, buf, (size_t)sz);
    kp_free_buf(buf);
    if (rc != 0) return -1;
    if (out_total_pages) *out_total_pages = n_pages;
    if (out_bytes) *out_bytes = (int64_t)sz;
    return 0;
}

KP_API int kp_xtc_inspect_file(
    const char *xtc_path,
    kp_xtc_info_t *out_info,
    kp_xtc_chapter_t **out_chapters,
    int *out_n_chapters
) {
    if (!xtc_path || !out_info) return -1;
    if (out_chapters) *out_chapters = NULL;
    if (out_n_chapters) *out_n_chapters = 0;
    size_t len = 0;
    uint8_t *buf = read_entire_file(xtc_path, &len);
    if (!buf) return -1;
    int rc = kp_xtc_validate_mem(buf, (uint64_t)len, out_info);
    if (rc == 0 && out_chapters && out_n_chapters && out_info->chapter_count > 0) {
        kp_xtc_chapter_t *ch = (kp_xtc_chapter_t *)calloc((size_t)out_info->chapter_count, sizeof(kp_xtc_chapter_t));
        if (!ch) { free(buf); return -1; }
        int got = kp_xtc_read_chapters_mem(buf, (uint64_t)len, ch, out_info->chapter_count);
        if (got < 0) { free(ch); free(buf); return -1; }
        *out_chapters = ch;
        *out_n_chapters = got;
    }
    free(buf);
    return rc;
}

/* =========================================================================
 * Streaming Atomic PKZIP Writer, Grayscale PNG Encoder, CBZ & EPUB 3.0
 * ========================================================================= */

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} kp_mem_vec_t;

static void kp_png_write_vec_cb(png_structp ps, png_bytep data, png_size_t len) {
    kp_mem_vec_t *v = (kp_mem_vec_t *)png_get_io_ptr(ps);
    if (!v) png_error(ps, "null io ptr");
    if (len > SIZE_MAX - v->len) png_error(ps, "png overflow");
    if (v->len + len > v->cap) {
        size_t nc = v->cap ? v->cap : 8192u;
        while (nc < v->len + len) {
            if (nc > SIZE_MAX / 2u) png_error(ps, "png cap overflow");
            nc *= 2u;
        }
        uint8_t *nb = (uint8_t *)realloc(v->buf, nc);
        if (!nb) png_error(ps, "png oom");
        v->buf = nb;
        v->cap = nc;
    }
    memcpy(v->buf + v->len, data, len);
    v->len += len;
}

static void kp_png_flush_noop(png_structp ps) { (void)ps; }

static int encode_gray_to_png_mem(
    const uint8_t *gray, int w, int h, uint8_t **out_buf, size_t *out_len
) {
    *out_buf = NULL;
    *out_len = 0u;
    if (!gray || !valid_dims(w, h)) return -1;
    png_structp ps = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, kp_png_warn_noop);
    if (!ps) return -1;
    png_infop pi = png_create_info_struct(ps);
    if (!pi) { png_destroy_write_struct(&ps, NULL); return -1; }

    kp_mem_vec_t vec = { NULL, 0u, 0u };
    if (setjmp(png_jmpbuf(ps))) {
        png_destroy_write_struct(&ps, &pi);
        free(vec.buf);
        return -1;
    }
    png_set_write_fn(ps, &vec, kp_png_write_vec_cb, kp_png_flush_noop);
    png_set_compression_level(ps, 6);
    png_set_IHDR(ps, pi, (png_uint_32)w, (png_uint_32)h, 8, PNG_COLOR_TYPE_GRAY,
                 PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(ps, pi);
    for (int y = 0; y < h; y++) {
        png_write_row(ps, (png_const_bytep)(gray + (size_t)y * (size_t)w));
    }
    png_write_end(ps, NULL);
    png_destroy_write_struct(&ps, &pi);
    *out_buf = vec.buf;
    *out_len = vec.len;
    return 0;
}

static void wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static int write_all_fd(int fd, const uint8_t *buf, size_t len) {
    size_t written = 0u;
    while (written < len) {
        ssize_t n = write(fd, buf + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        written += (size_t)n;
    }
    return 0;
}

typedef struct {
    char *name;
    uint16_t name_len;
    uint16_t method;
    uint32_t crc;
    uint32_t comp_sz;
    uint32_t uncomp_sz;
    uint32_t lfh_off;
} kp_zw_entry_t;

typedef struct {
    int fd;
    char tmp_path[1152];
    char dest_path[1024];
    uint64_t cur_off;
    kp_zw_entry_t *entries;
    int count;
    int cap;
} kp_zip_writer_t;

static int zip_writer_open(kp_zip_writer_t *zw, const char *dest_path) {
    memset(zw, 0, sizeof(*zw));
    zw->fd = -1;
    if (!dest_path || !dest_path[0]) return -1;
    int dn = snprintf(zw->dest_path, sizeof(zw->dest_path), "%s", dest_path);
    int tn = snprintf(zw->tmp_path, sizeof(zw->tmp_path), "%s.tmp.XXXXXX", dest_path);
    if (dn <= 0 || (size_t)dn >= sizeof(zw->dest_path) || tn <= 0 || (size_t)tn >= sizeof(zw->tmp_path)) {
        return -1;
    }
    int fd = mkstemp(zw->tmp_path);
    if (fd < 0) return -1;
    mode_t um = kp_read_process_umask();
    (void)fchmod(fd, (mode_t)(0666 & ~um));
    zw->fd = fd;
    return 0;
}

static void zip_writer_abort(kp_zip_writer_t *zw) {
    if (!zw) return;
    if (zw->fd >= 0) {
        close(zw->fd);
        zw->fd = -1;
        if (zw->tmp_path[0]) unlink(zw->tmp_path);
    }
    for (int i = 0; i < zw->count; i++) free(zw->entries[i].name);
    free(zw->entries);
    memset(zw, 0, sizeof(*zw));
    zw->fd = -1;
}

static int zip_writer_add(
    kp_zip_writer_t *zw, const char *name, const uint8_t *data, size_t len, int store
) {
    if (!zw || zw->fd < 0 || !name || !name[0] || (len > 0u && !data)) return -1;
    if (zw->count >= 65535 || len > 0xFFFFFFFFULL) return -1;
    size_t nlen = strlen(name);
    if (nlen == 0u || nlen > 1024u) return -1;

    uint32_t crc = (len > 0u) ? (uint32_t)crc32(0UL, data, (uInt)len) : 0u;
    uint16_t method = 0u;
    const uint8_t *payload = data;
    size_t payload_len = len;
    uint8_t *comp_buf = NULL;

    if (!store && len > 0u) {
        z_stream zs;
        memset(&zs, 0, sizeof(zs));
        if (deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) == Z_OK) {
            uLong bound = deflateBound(&zs, (uLong)len);
            if (bound <= 0xFFFFFF00UL) {
                comp_buf = (uint8_t *)malloc((size_t)bound + 64u);
                if (comp_buf) {
                    zs.next_in = (Bytef *)(uintptr_t)data;
                    zs.avail_in = (uInt)len;
                    zs.next_out = comp_buf;
                    zs.avail_out = (uInt)(bound + 64u);
                    int zrc = deflate(&zs, Z_FINISH);
                    if (zrc == Z_STREAM_END && zs.total_out < len) {
                        method = 8u;
                        payload = comp_buf;
                        payload_len = (size_t)zs.total_out;
                    }
                }
            }
            deflateEnd(&zs);
        }
    }

    if (zw->cur_off > 0xFFFFFFFFULL || 30ULL + nlen + payload_len > 0xFFFFFFFFULL - zw->cur_off) {
        free(comp_buf);
        return -1;
    }

    if (zw->count >= zw->cap) {
        int nc = zw->cap ? zw->cap * 2 : 64;
        kp_zw_entry_t *ne = (kp_zw_entry_t *)realloc(zw->entries, (size_t)nc * sizeof(kp_zw_entry_t));
        if (!ne) { free(comp_buf); return -1; }
        zw->entries = ne;
        zw->cap = nc;
    }
    char *ndup = kp_host_strdup(name);
    if (!ndup) { free(comp_buf); return -1; }

    uint8_t lfh[30];
    memset(lfh, 0, sizeof(lfh));
    wr_u32(lfh + 0, 0x04034b50u);
    wr_u16(lfh + 4, 20u);
    wr_u16(lfh + 6, 0x0800u); /* UTF-8 filename flag */
    wr_u16(lfh + 8, method);
    wr_u32(lfh + 14, crc);
    wr_u32(lfh + 18, (uint32_t)payload_len);
    wr_u32(lfh + 22, (uint32_t)len);
    wr_u16(lfh + 26, (uint16_t)nlen);

    int wrc = write_all_fd(zw->fd, lfh, 30u);
    if (wrc == 0) wrc = write_all_fd(zw->fd, (const uint8_t *)name, nlen);
    if (wrc == 0 && payload_len > 0u) wrc = write_all_fd(zw->fd, payload, payload_len);
    free(comp_buf);
    if (wrc != 0) { free(ndup); return -1; }

    kp_zw_entry_t *e = &zw->entries[zw->count++];
    e->name = ndup;
    e->name_len = (uint16_t)nlen;
    e->method = method;
    e->crc = crc;
    e->comp_sz = (uint32_t)payload_len;
    e->uncomp_sz = (uint32_t)len;
    e->lfh_off = (uint32_t)zw->cur_off;
    zw->cur_off += 30ULL + nlen + payload_len;
    return 0;
}

static int zip_writer_finish(kp_zip_writer_t *zw, int64_t *out_bytes) {
    if (!zw || zw->fd < 0) return -1;
    uint64_t cd_start = zw->cur_off;
    if (cd_start > 0xFFFFFFFFULL) { zip_writer_abort(zw); return -1; }

    for (int i = 0; i < zw->count; i++) {
        const kp_zw_entry_t *e = &zw->entries[i];
        uint8_t cdh[46];
        memset(cdh, 0, sizeof(cdh));
        wr_u32(cdh + 0, 0x02014b50u);
        wr_u16(cdh + 4, 20u);
        wr_u16(cdh + 6, 20u);
        wr_u16(cdh + 8, 0x0800u);
        wr_u16(cdh + 10, e->method);
        wr_u32(cdh + 16, e->crc);
        wr_u32(cdh + 20, e->comp_sz);
        wr_u32(cdh + 24, e->uncomp_sz);
        wr_u16(cdh + 28, e->name_len);
        wr_u32(cdh + 42, e->lfh_off);
        if (write_all_fd(zw->fd, cdh, 46u) != 0
            || write_all_fd(zw->fd, (const uint8_t *)e->name, e->name_len) != 0) {
            zip_writer_abort(zw);
            return -1;
        }
        zw->cur_off += 46ULL + e->name_len;
    }

    uint64_t cd_size = zw->cur_off - cd_start;
    if (cd_size > 0xFFFFFFFFULL) { zip_writer_abort(zw); return -1; }

    uint8_t eocd[22];
    memset(eocd, 0, sizeof(eocd));
    wr_u32(eocd + 0, 0x06054b50u);
    wr_u16(eocd + 8, (uint16_t)zw->count);
    wr_u16(eocd + 10, (uint16_t)zw->count);
    wr_u32(eocd + 12, (uint32_t)cd_size);
    wr_u32(eocd + 16, (uint32_t)cd_start);
    if (write_all_fd(zw->fd, eocd, 22u) != 0) {
        zip_writer_abort(zw);
        return -1;
    }
    zw->cur_off += 22ULL;

    int frc = fsync(zw->fd);
    int crc = close(zw->fd);
    zw->fd = -1;
    if (frc != 0 || crc != 0 || rename(zw->tmp_path, zw->dest_path) != 0) {
        unlink(zw->tmp_path);
        zip_writer_abort(zw);
        return -1;
    }
    if (out_bytes) *out_bytes = (int64_t)zw->cur_off;
    for (int i = 0; i < zw->count; i++) free(zw->entries[i].name);
    free(zw->entries);
    memset(zw, 0, sizeof(*zw));
    zw->fd = -1;
    return 0;
}

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
    int err;
} kp_strbuf_t;

static void sb_reserve(kp_strbuf_t *sb, size_t add) {
    if (sb->err) return;
    if (add > SIZE_MAX - sb->len - 1u) { sb->err = 1; return; }
    size_t need = sb->len + add + 1u;
    if (need <= sb->cap) return;
    size_t nc = sb->cap ? sb->cap : 1024u;
    while (nc < need) {
        if (nc > SIZE_MAX / 2u) { sb->err = 1; return; }
        nc *= 2u;
    }
    char *nb = (char *)realloc(sb->buf, nc);
    if (!nb) { sb->err = 1; return; }
    sb->buf = nb;
    sb->cap = nc;
}

static void sb_puts(kp_strbuf_t *sb, const char *s) {
    if (!s || sb->err) return;
    size_t n = strlen(s);
    sb_reserve(sb, n);
    if (sb->err) return;
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = '\0';
}

static void sb_put_xml_escaped(kp_strbuf_t *sb, const char *s) {
    if (!s || sb->err) return;
    for (const unsigned char *p = (const unsigned char *)s; *p && !sb->err; p++) {
        unsigned char c = *p;
        if (c < 0x20u && c != '\t' && c != '\n' && c != '\r') continue;
        if (c == '&') sb_puts(sb, "&amp;");
        else if (c == '<') sb_puts(sb, "&lt;");
        else if (c == '>') sb_puts(sb, "&gt;");
        else if (c == '"') sb_puts(sb, "&quot;");
        else if (c == '\'') sb_puts(sb, "&apos;");
        else {
            sb_reserve(sb, 1u);
            if (!sb->err) {
                sb->buf[sb->len++] = (char)c;
                sb->buf[sb->len] = '\0';
            }
        }
    }
}

static int validate_chapter_starts(
    const int *chapter_page_counts, int n_chapters, int n_pages, int **out_starts0
) {
    *out_starts0 = NULL;
    if (n_chapters <= 0 || !chapter_page_counts) return 0;
    int *starts = (int *)malloc((size_t)n_chapters * sizeof(int));
    if (!starts) return -1;
    int64_t cur = 0;
    for (int c = 0; c < n_chapters; c++) {
        int cnt = chapter_page_counts[c];
        if (cnt <= 0 || cur >= (int64_t)n_pages || (int64_t)cnt > (int64_t)n_pages - cur) {
            free(starts);
            return -1;
        }
        starts[c] = (int)cur;
        cur += (int64_t)cnt;
    }
    *out_starts0 = starts;
    return 0;
}

static int encode_stamped_canvas_png(
    const uint8_t *gray, int sw, int sh, int rot,
    int page_idx, int total_pages, const int *chap_starts0, int n_chaps,
    const kp_config_t *cfg, const int eff_ins[4],
    uint8_t **out_png, size_t *out_len
) {
    *out_png = NULL;
    *out_len = 0u;
    if (!gray || !valid_dims(sw, sh)) return -1;
    if (!cfg->progress_bar && !cfg->page_numbers) {
        return encode_gray_to_png_mem(gray, sw, sh, out_png, out_len);
    }
    size_t np = (size_t)sw * (size_t)sh;
    uint8_t *tmp = (uint8_t *)malloc(np);
    if (!tmp) return -1;
    memcpy(tmp, gray, np);

    int ins[4] = { eff_ins[0], eff_ins[1], eff_ins[2], eff_ins[3] };
    if (rot == 1 || rot == 2) {
        kp_rotate_insets_for_landscape(eff_ins, rot, ins);
    }
    (void)stamp_overlay_c(
        tmp, sw, sh, 0, cfg->bit_depth, page_idx, total_pages,
        chap_starts0, n_chaps, cfg->progress_bar_height, cfg->progress_bar_skip_cover,
        0, cfg->progress_bar, cfg->page_numbers,
        ins[0], ins[1], ins[2], ins[3], cfg->footer_corner_pad
    );
    int rc = encode_gray_to_png_mem(tmp, sw, sh, out_png, out_len);
    free(tmp);
    return rc;
}

KP_API int kp_cbz_build_file(
    const char *output_path,
    const char *title,
    const char *author,
    const char *publisher,
    const char *language,
    const char *const *chapter_names,
    const int *chapter_page_counts,
    int n_chapters,
    const uint8_t *const *page_grays,
    const int *page_widths,
    const int *page_heights,
    const int *page_rots,
    int n_pages,
    const kp_config_t *cfg,
    int *out_total_pages,
    int64_t *out_bytes
) {
    if (!output_path || !cfg || n_pages <= 0 || n_pages > 65530
        || !page_grays || !page_widths || !page_heights) {
        return -1;
    }
    for (int i = 0; i < n_pages; i++) {
        if (!page_grays[i] || !valid_dims(page_widths[i], page_heights[i])) return -1;
    }
    int *chap_starts0 = NULL;
    if (validate_chapter_starts(chapter_page_counts, n_chapters, n_pages, &chap_starts0) != 0) {
        return -1;
    }
    int eff_chaps = chap_starts0 ? n_chapters : 0;

    int eff_ins[4] = {
        kp_clamp_i64_to_i((int64_t)cfg->bezel_insets[0] + (int64_t)cfg->status_bar_reserve_top, 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i(cfg->bezel_insets[1], 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i64_to_i((int64_t)cfg->bezel_insets[2] + (int64_t)cfg->status_bar_reserve_bottom, 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i(cfg->bezel_insets[3], 0, KOMAPRESS_MAX_DIM),
    };

    kp_strbuf_t ci = { NULL, 0u, 0u, 0 };
    sb_puts(&ci, "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<ComicInfo>\n  <Title>");
    sb_put_xml_escaped(&ci, (title && title[0]) ? title : "Untitled");
    sb_puts(&ci, "</Title>\n  <Writer>");
    sb_put_xml_escaped(&ci, author ? author : "");
    sb_puts(&ci, "</Writer>\n  <Publisher>");
    sb_put_xml_escaped(&ci, publisher ? publisher : "");
    sb_puts(&ci, "</Publisher>\n  <LanguageISO>");
    sb_put_xml_escaped(&ci, (language && language[0]) ? language : "en");
    sb_puts(&ci, "</LanguageISO>\n  <PageCount>");
    char numbuf[64];
    snprintf(numbuf, sizeof(numbuf), "%d", n_pages);
    sb_puts(&ci, numbuf);
    sb_puts(&ci, "</PageCount>\n  <Manga>");
    sb_puts(&ci, cfg->rtl ? "YesAndRightToLeft" : "No");
    sb_puts(&ci, "</Manga>\n  <Pages>\n");
    for (int i = 0; i < n_pages && !ci.err; i++) {
        snprintf(numbuf, sizeof(numbuf), "    <Page Image=\"%d\"", i);
        sb_puts(&ci, numbuf);
        if (i == 0) sb_puts(&ci, " Type=\"FrontCover\"");
        for (int c = 0; c < eff_chaps; c++) {
            if (chap_starts0[c] == i) {
                const char *cname = (chapter_names && chapter_names[c] && chapter_names[c][0])
                    ? chapter_names[c] : "Chapter";
                sb_puts(&ci, " Bookmark=\"");
                sb_put_xml_escaped(&ci, cname);
                sb_puts(&ci, "\"");
                break;
            }
        }
        snprintf(numbuf, sizeof(numbuf), " ImageWidth=\"%d\" ImageHeight=\"%d\" />\n", page_widths[i], page_heights[i]);
        sb_puts(&ci, numbuf);
    }
    sb_puts(&ci, "  </Pages>\n</ComicInfo>\n");
    if (ci.err || !ci.buf) { free(ci.buf); free(chap_starts0); return -1; }

    kp_zip_writer_t zw;
    if (zip_writer_open(&zw, output_path) != 0) {
        free(ci.buf);
        free(chap_starts0);
        return -1;
    }
    int rc = zip_writer_add(&zw, "ComicInfo.xml", (const uint8_t *)ci.buf, ci.len, 0);
    free(ci.buf);

    for (int i = 0; i < n_pages && rc == 0; i++) {
        uint8_t *png = NULL;
        size_t png_len = 0u;
        int rot = page_rots ? page_rots[i] : 0;
        rc = encode_stamped_canvas_png(
            page_grays[i], page_widths[i], page_heights[i], rot,
            i, n_pages, chap_starts0, eff_chaps, cfg, eff_ins,
            &png, &png_len
        );
        if (rc == 0) {
            char pname[32];
            snprintf(pname, sizeof(pname), "page_%04d.png", i + 1);
            rc = zip_writer_add(&zw, pname, png, png_len, 1);
        }
        free(png);
    }
    free(chap_starts0);

    if (rc != 0) {
        zip_writer_abort(&zw);
        return -1;
    }
    if (zip_writer_finish(&zw, out_bytes) != 0) return -1;
    if (out_total_pages) *out_total_pages = n_pages;
    return 0;
}

KP_API int kp_epub_build_file(
    const char *output_path,
    const char *title,
    const char *author,
    const char *publisher,
    const char *language,
    const char *const *chapter_names,
    const int *chapter_page_counts,
    int n_chapters,
    const uint8_t *const *page_grays,
    const int *page_widths,
    const int *page_heights,
    const int *page_rots,
    int n_pages,
    const kp_config_t *cfg,
    int *out_total_pages,
    int64_t *out_bytes
) {
    if (!output_path || !cfg || n_pages <= 0 || n_pages > 32700
        || !page_grays || !page_widths || !page_heights) {
        return -1;
    }
    for (int i = 0; i < n_pages; i++) {
        if (!page_grays[i] || !valid_dims(page_widths[i], page_heights[i])) return -1;
    }
    int *chap_starts0 = NULL;
    if (validate_chapter_starts(chapter_page_counts, n_chapters, n_pages, &chap_starts0) != 0) {
        return -1;
    }
    int eff_chaps = chap_starts0 ? n_chapters : 0;

    int eff_ins[4] = {
        kp_clamp_i64_to_i((int64_t)cfg->bezel_insets[0] + (int64_t)cfg->status_bar_reserve_top, 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i(cfg->bezel_insets[1], 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i64_to_i((int64_t)cfg->bezel_insets[2] + (int64_t)cfg->status_bar_reserve_bottom, 0, KOMAPRESS_MAX_DIM),
        kp_clamp_i(cfg->bezel_insets[3], 0, KOMAPRESS_MAX_DIM),
    };

    const char *clean_title = (title && title[0]) ? title : "Untitled";
    const char *clean_author = (author && author[0]) ? author : "Unknown";
    const char *clean_lang = (language && language[0]) ? language : "en";

    time_t now = time(NULL);
    struct tm utc_tm;
    memset(&utc_tm, 0, sizeof(utc_tm));
    gmtime_r(&now, &utc_tm);
    char mod_iso[80];
    snprintf(mod_iso, sizeof(mod_iso), "%04d-%02d-%02dT%02d:%02d:%02dZ",
             utc_tm.tm_year + 1900, utc_tm.tm_mon + 1, utc_tm.tm_mday,
             utc_tm.tm_hour, utc_tm.tm_min, utc_tm.tm_sec);
    char uid[64];
    snprintf(uid, sizeof(uid), "urn:komapress:%llx", (unsigned long long)now);

    kp_zip_writer_t zw;
    if (zip_writer_open(&zw, output_path) != 0) {
        free(chap_starts0);
        return -1;
    }

    /* EPUB OCF requirement: `mimetype` MUST be the first entry, stored uncompressed with zero extra fields */
    static const char MIMETYPE_STR[] = "application/epub+zip";
    static const char CONTAINER_XML[] =
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
        "<container version=\"1.0\" xmlns=\"urn:oasis:names:tc:opendocument:xmlns:container\">\n"
        "  <rootfiles><rootfile full-path=\"OEBPS/content.opf\" media-type=\"application/oebps-package+xml\"/></rootfiles>\n"
        "</container>\n";

    int rc = zip_writer_add(&zw, "mimetype", (const uint8_t *)MIMETYPE_STR, sizeof(MIMETYPE_STR) - 1u, 1);
    if (rc == 0) {
        rc = zip_writer_add(&zw, "META-INF/container.xml", (const uint8_t *)CONTAINER_XML, sizeof(CONTAINER_XML) - 1u, 0);
    }

    kp_strbuf_t manifest = { NULL, 0u, 0u, 0 };
    kp_strbuf_t spine = { NULL, 0u, 0u, 0 };
    sb_puts(&manifest,
            "    <item id=\"nav\" href=\"nav.xhtml\" media-type=\"application/xhtml+xml\" properties=\"nav\"/>\n"
            "    <item id=\"ncx\" href=\"toc.ncx\" media-type=\"application/x-dtbncx+xml\"/>\n");

    for (int i = 0; i < n_pages && rc == 0 && !manifest.err && !spine.err; i++) {
        uint8_t *png = NULL;
        size_t png_len = 0u;
        int rot = page_rots ? page_rots[i] : 0;
        rc = encode_stamped_canvas_png(
            page_grays[i], page_widths[i], page_heights[i], rot,
            i, n_pages, chap_starts0, eff_chaps, cfg, eff_ins,
            &png, &png_len
        );
        if (rc == 0) {
            char ipath[64];
            snprintf(ipath, sizeof(ipath), "OEBPS/images/page_%04d.png", i + 1);
            rc = zip_writer_add(&zw, ipath, png, png_len, 1);
        }
        free(png);
        if (rc != 0) break;

        kp_strbuf_t xhtml = { NULL, 0u, 0u, 0 };
        char xline[512];
        sb_puts(&xhtml, "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<!DOCTYPE html>\n<html xmlns=\"http://www.w3.org/1999/xhtml\" xml:lang=\"");
        sb_put_xml_escaped(&xhtml, clean_lang);
        snprintf(xline, sizeof(xline),
                 "\">\n<head>\n  <meta charset=\"utf-8\"/>\n"
                 "  <meta name=\"viewport\" content=\"width=%d, height=%d\"/>\n"
                 "  <title>Page %d</title>\n"
                 "  <style>html,body{margin:0;padding:0;width:100%%;height:100%%;background:#fff;}"
                 "img{display:block;width:100%%;height:100%%;object-fit:contain;}</style>\n"
                 "</head>\n<body><img src=\"../images/page_%04d.png\" alt=\"Page %d\"/></body>\n</html>\n",
                 page_widths[i], page_heights[i], i + 1, i + 1, i + 1);
        sb_puts(&xhtml, xline);
        if (xhtml.err || !xhtml.buf) {
            free(xhtml.buf);
            rc = -1;
            break;
        }
        char xpath[64];
        snprintf(xpath, sizeof(xpath), "OEBPS/text/page_%04d.xhtml", i + 1);
        rc = zip_writer_add(&zw, xpath, (const uint8_t *)xhtml.buf, xhtml.len, 0);
        free(xhtml.buf);
        if (rc != 0) break;

        snprintf(xline, sizeof(xline),
                 "    <item id=\"img_%04d\" href=\"images/page_%04d.png\" media-type=\"image/png\"%s/>\n"
                 "    <item id=\"page_%04d\" href=\"text/page_%04d.xhtml\" media-type=\"application/xhtml+xml\"/>\n",
                 i + 1, i + 1, (i == 0) ? " properties=\"cover-image\"" : "", i + 1, i + 1);
        sb_puts(&manifest, xline);
        snprintf(xline, sizeof(xline), "    <itemref idref=\"page_%04d\"/>\n", i + 1);
        sb_puts(&spine, xline);
    }

    kp_strbuf_t nav = { NULL, 0u, 0u, 0 };
    kp_strbuf_t ncx = { NULL, 0u, 0u, 0 };
    kp_strbuf_t opf = { NULL, 0u, 0u, 0 };
    if (rc == 0 && !manifest.err && !spine.err) {
        sb_puts(&nav, "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<!DOCTYPE html>\n"
                      "<html xmlns=\"http://www.w3.org/1999/xhtml\" xmlns:epub=\"http://www.idpf.org/2007/ops\">\n"
                      "<head><meta charset=\"utf-8\"/><title>");
        sb_put_xml_escaped(&nav, clean_title);
        sb_puts(&nav, "</title></head>\n<body>\n  <nav epub:type=\"toc\" id=\"toc\">\n    <h1>Contents</h1>\n    <ol>\n");

        sb_puts(&ncx, "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
                      "<ncx xmlns=\"http://www.daisy.org/z3986/2005/ncx/\" version=\"2005-1\">\n"
                      "  <head><meta name=\"dtb:uid\" content=\"");
        sb_put_xml_escaped(&ncx, uid);
        sb_puts(&ncx, "\"/></head>\n  <docTitle><text>");
        sb_put_xml_escaped(&ncx, clean_title);
        sb_puts(&ncx, "</text></docTitle>\n  <navMap>\n");

        int toc_n = (eff_chaps > 0) ? eff_chaps : 1;
        for (int c = 0; c < toc_n; c++) {
            int p1 = (eff_chaps > 0) ? (chap_starts0[c] + 1) : 1;
            char def_ch[32];
            snprintf(def_ch, sizeof(def_ch), "Chapter %d", c + 1);
            const char *cname = (eff_chaps > 0 && chapter_names && chapter_names[c] && chapter_names[c][0])
                ? chapter_names[c] : (eff_chaps > 0 ? def_ch : clean_title);
            char href[64];
            snprintf(href, sizeof(href), "text/page_%04d.xhtml", p1);

            sb_puts(&nav, "      <li><a href=\"");
            sb_puts(&nav, href);
            sb_puts(&nav, "\">");
            sb_put_xml_escaped(&nav, cname);
            sb_puts(&nav, "</a></li>\n");

            char np_open[96];
            snprintf(np_open, sizeof(np_open),
                     "    <navPoint id=\"np-%d\" playOrder=\"%d\">\n      <navLabel><text>", c + 1, c + 1);
            sb_puts(&ncx, np_open);
            sb_put_xml_escaped(&ncx, cname);
            sb_puts(&ncx, "</text></navLabel>\n      <content src=\"");
            sb_puts(&ncx, href);
            sb_puts(&ncx, "\"/>\n    </navPoint>\n");
        }
        sb_puts(&nav, "    </ol>\n  </nav>\n</body>\n</html>\n");
        sb_puts(&ncx, "  </navMap>\n</ncx>\n");

        sb_puts(&opf,
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
                "<package xmlns=\"http://www.idpf.org/2007/opf\" version=\"3.0\" unique-identifier=\"bookid\" "
                "prefix=\"rendition: http://www.idpf.org/vocab/rendition/#\">\n"
                "  <metadata xmlns:dc=\"http://purl.org/dc/elements/1.1/\">\n"
                "    <dc:identifier id=\"bookid\">");
        sb_put_xml_escaped(&opf, uid);
        sb_puts(&opf, "</dc:identifier>\n    <dc:title>");
        sb_put_xml_escaped(&opf, clean_title);
        sb_puts(&opf, "</dc:title>\n    <dc:creator>");
        sb_put_xml_escaped(&opf, clean_author);
        sb_puts(&opf, "</dc:creator>\n");
        if (publisher && publisher[0]) {
            sb_puts(&opf, "    <dc:publisher>");
            sb_put_xml_escaped(&opf, publisher);
            sb_puts(&opf, "</dc:publisher>\n");
        }
        sb_puts(&opf, "    <dc:language>");
        sb_put_xml_escaped(&opf, clean_lang);
        sb_puts(&opf, "</dc:language>\n    <meta property=\"dcterms:modified\">");
        sb_puts(&opf, mod_iso);
        sb_puts(&opf, "</meta>\n"
                      "    <meta property=\"rendition:layout\">pre-paginated</meta>\n"
                      "    <meta property=\"rendition:orientation\">auto</meta>\n"
                      "    <meta property=\"rendition:spread\">none</meta>\n"
                      "  </metadata>\n  <manifest>\n");
        if (manifest.buf) sb_puts(&opf, manifest.buf);
        sb_puts(&opf, "  </manifest>\n  <spine toc=\"ncx\" page-progression-direction=\"");
        sb_puts(&opf, cfg->rtl ? "rtl" : "ltr");
        sb_puts(&opf, "\">\n");
        if (spine.buf) sb_puts(&opf, spine.buf);
        sb_puts(&opf, "  </spine>\n</package>\n");

        if (nav.err || ncx.err || opf.err || !nav.buf || !ncx.buf || !opf.buf) {
            rc = -1;
        } else {
            rc = zip_writer_add(&zw, "OEBPS/content.opf", (const uint8_t *)opf.buf, opf.len, 0);
            if (rc == 0) rc = zip_writer_add(&zw, "OEBPS/nav.xhtml", (const uint8_t *)nav.buf, nav.len, 0);
            if (rc == 0) rc = zip_writer_add(&zw, "OEBPS/toc.ncx", (const uint8_t *)ncx.buf, ncx.len, 0);
        }
    } else {
        rc = -1;
    }

    free(manifest.buf);
    free(spine.buf);
    free(nav.buf);
    free(ncx.buf);
    free(opf.buf);
    free(chap_starts0);

    if (rc != 0) {
        zip_writer_abort(&zw);
        return -1;
    }
    if (zip_writer_finish(&zw, out_bytes) != 0) return -1;
    if (out_total_pages) *out_total_pages = n_pages;
    return 0;
}
