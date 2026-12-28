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
 * Strict PKZIP/CBZ Reader & Recursive Directory Image Collector
 * ========================================================================= */

typedef struct {
    char *name;
    uint8_t *data;
    size_t len;
} kp_img_item_t;

typedef struct {
    kp_img_item_t *items;
    int count;
    int cap;
} kp_img_list_t;

static void img_list_free(kp_img_list_t *l) {
    for (int i = 0; i < l->count; i++) { free(l->items[i].name); free(l->items[i].data); }
    free(l->items);
    memset(l, 0, sizeof(*l));
}

static int img_list_push(kp_img_list_t *l, const char *name, uint8_t *data, size_t len) {
    if (l->count >= l->cap) {
        int nc = l->cap ? l->cap * 2 : 32;
        kp_img_item_t *p = (kp_img_item_t *)realloc(l->items, (size_t)nc * sizeof(kp_img_item_t));
        if (!p) { free(data); return -1; }
        l->items = p; l->cap = nc;
    }
    size_t nl = strlen(name);
    char *nm = (char *)malloc(nl + 1u);
    if (!nm) { free(data); return -1; }
    memcpy(nm, name, nl + 1u);
    l->items[l->count].name = nm;
    l->items[l->count].data = data;
    l->items[l->count].len = len;
    l->count++;
    return 0;
}

static int cmp_img_item(const void *a, const void *b) {
    return kp_natural_compare(((const kp_img_item_t *)a)->name, ((const kp_img_item_t *)b)->name);
}

static uint16_t rd_u16(const uint8_t *p) { return (uint16_t)(p[0] | ((uint16_t)p[1] << 8)); }
static uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd_u64(const uint8_t *p) { return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32); }

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) { fclose(fp); return NULL; }
    size_t sz = (size_t)st.st_size;
    if (sz > 1024ULL * 1024ULL * 1024ULL) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc(sz ? sz : 1u);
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

static int zip_extract_entry(
    const uint8_t *zbuf, size_t zlen,
    uint64_t lfh_off, uint16_t method, uint64_t comp_sz, uint64_t uncomp_sz,
    uint32_t expected_crc, int check_crc,
    uint8_t **out_raw
) {
    *out_raw = NULL;
    if (uncomp_sz == 0u || uncomp_sz > KP_MAX_IMAGE_FILE_BYTES) return -1;
    if (lfh_off > (uint64_t)zlen || (uint64_t)zlen - lfh_off < 30u) return -1;
    if (rd_u32(zbuf + lfh_off) != 0x04034b50u) return -1;
    uint16_t ln = rd_u16(zbuf + lfh_off + 26);
    uint16_t le = rd_u16(zbuf + lfh_off + 28);
    uint64_t data_off = 0u;
    if (!kp_zip64_entry_bounds_ok((uint64_t)zlen, lfh_off, ln, le, comp_sz, &data_off)) return -1;

    uint8_t *raw = (uint8_t *)malloc((size_t)uncomp_sz);
    if (!raw) return -2;
    if (method == 0u) {
        if (comp_sz != uncomp_sz) { free(raw); return -1; }
        memcpy(raw, zbuf + data_off, (size_t)uncomp_sz);
    } else if (method == 8u) {
        z_stream zs;
        memset(&zs, 0, sizeof(zs));
        zs.next_in = (Bytef *)(uintptr_t)(zbuf + data_off);
        zs.avail_in = (uInt)comp_sz;
        zs.next_out = raw;
        zs.avail_out = (uInt)uncomp_sz;
        if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) { free(raw); return -1; }
        int zrc = inflate(&zs, Z_FINISH);
        inflateEnd(&zs);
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

static uint8_t *zip_find_text_member(
    const uint8_t *zbuf, size_t zlen, const kp_zip_meta_t *metas, int n_meta, const char *target, size_t *out_len
) {
    for (int i = 0; i < n_meta; i++) {
        const char *mn = metas[i].name;
        if (mn[0] == '.' && mn[1] == '/') mn += 2;
        if (strcasecmp_ascii(mn, target) == 0 && metas[i].uncomp_sz > 0 && metas[i].uncomp_sz <= 2u * 1024u * 1024u) {
            uint8_t *raw = NULL;
            if (zip_extract_entry(zbuf, zlen, metas[i].lfh_off, metas[i].method,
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

static void reorder_epub_images_by_spine(
    const uint8_t *zbuf, size_t zlen, const kp_zip_meta_t *metas, int n_meta, kp_img_list_t *out
) {
    if (out->count <= 1) return;
    uint8_t *cont = zip_find_text_member(zbuf, zlen, metas, n_meta, "META-INF/container.xml", NULL);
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

    uint8_t *opf = zip_find_text_member(zbuf, zlen, metas, n_meta, opf_path, NULL);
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
                        uint8_t *xhtml = zip_find_text_member(zbuf, zlen, metas, n_meta, href, NULL);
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
                kp_img_item_t ki = out->items[i];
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

static int read_cbz_images(const char *path, kp_img_list_t *out) {
    size_t zlen = 0;
    uint8_t *zbuf = read_entire_file(path, &zlen);
    if (!zbuf || zlen < 22u) { free(zbuf); return -1; }

    /* Locate End of Central Directory (EOCD) validating exact comment length */
    size_t min_pos = (zlen > 65557u) ? (zlen - 65557u) : 0u;
    size_t eocd = SIZE_MAX;
    for (size_t p = zlen - 22u; ; p--) {
        if (rd_u32(zbuf + p) == 0x06054b50u && p + 22u + (size_t)rd_u16(zbuf + p + 20) == zlen) {
            eocd = p;
            break;
        }
        if (p == min_pos) break;
    }
    if (eocd == SIZE_MAX) { free(zbuf); return -1; }

    uint64_t n_entries = rd_u16(zbuf + eocd + 10);
    uint64_t cd_size = rd_u32(zbuf + eocd + 12);
    uint64_t cd_off = rd_u32(zbuf + eocd + 16);
    /* Optional ZIP64 EOCD locator (20 bytes immediately preceding EOCD) */
    if ((n_entries == 0xFFFFu || cd_size == 0xFFFFFFFFu || cd_off == 0xFFFFFFFFu)
        && eocd >= 20u && rd_u32(zbuf + eocd - 20u) == 0x07064b50u) {
        uint64_t z64_off = rd_u64(zbuf + eocd - 12u);
        if (z64_off <= (uint64_t)zlen && (uint64_t)zlen - z64_off >= 56u
            && rd_u32(zbuf + z64_off) == 0x06064b50u) {
            n_entries = rd_u64(zbuf + z64_off + 32u);
            cd_size = rd_u64(zbuf + z64_off + 40u);
            cd_off = rd_u64(zbuf + z64_off + 48u);
        }
    }
    if (cd_off > (uint64_t)zlen || cd_size > (uint64_t)zlen - cd_off) { free(zbuf); return -1; }
    size_t cd_end = (size_t)(cd_off + cd_size);

    int is_epub = is_epub_ext(path);
    kp_zip_meta_t *metas = NULL;
    int n_meta = 0, cap_meta = 0;

    uint64_t total_uncomp = 0;
    size_t pos = (size_t)cd_off;
    for (uint64_t ei = 0; ei < n_entries && cd_end - pos >= 46u; ei++) {
        if (rd_u32(zbuf + pos) != 0x02014b50u) break;
        uint16_t flags = rd_u16(zbuf + pos + 8);
        uint16_t method = rd_u16(zbuf + pos + 10);
        uint32_t cd_crc = rd_u32(zbuf + pos + 16);
        uint64_t comp_sz = rd_u32(zbuf + pos + 20);
        uint64_t uncomp_sz = rd_u32(zbuf + pos + 24);
        uint16_t nlen = rd_u16(zbuf + pos + 28);
        uint16_t elen = rd_u16(zbuf + pos + 30);
        uint16_t clen = rd_u16(zbuf + pos + 32);
        uint64_t lfh_off = rd_u32(zbuf + pos + 42);
        size_t hdr_extra = 46u + (size_t)nlen + (size_t)elen + (size_t)clen;
        if (hdr_extra > cd_end - pos) break;
        size_t next_pos = pos + hdr_extra;

        /* ZIP64 extra field support */
        if (comp_sz == 0xFFFFFFFFu || uncomp_sz == 0xFFFFFFFFu || lfh_off == 0xFFFFFFFFu) {
            size_t ep = pos + 46u + (size_t)nlen, eend = ep + (size_t)elen;
            while (eend - ep >= 4u) {
                uint16_t tag = rd_u16(zbuf + ep), sz = rd_u16(zbuf + ep + 2);
                ep += 4u;
                if ((size_t)sz > eend - ep) break;
                if (tag == 0x0001u) {
                    size_t q = ep, fend = ep + (size_t)sz;
                    if (uncomp_sz == 0xFFFFFFFFu && fend - q >= 8u) { uncomp_sz = rd_u64(zbuf + q); q += 8u; }
                    if (comp_sz == 0xFFFFFFFFu && fend - q >= 8u) { comp_sz = rd_u64(zbuf + q); q += 8u; }
                    if (lfh_off == 0xFFFFFFFFu && fend - q >= 8u) { lfh_off = rd_u64(zbuf + q); }
                }
                ep += (size_t)sz;
            }
        }

        const uint8_t *raw_name = zbuf + pos + 46u;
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
            free(metas); free(zbuf); img_list_free(out); return -1;
        }
        uint8_t *raw = NULL;
        int erc = zip_extract_entry(zbuf, zlen, lfh_off, method, comp_sz, uncomp_sz, cd_crc, 1, &raw);
        if (erc != 0) {
            free(metas); free(zbuf); img_list_free(out); return -1;
        }

        total_uncomp += uncomp_sz;
        if (img_list_push(out, name, raw, (size_t)uncomp_sz) != 0) {
            free(metas); free(zbuf); img_list_free(out); return -1;
        }
    }
    if (out->count > 1) qsort(out->items, (size_t)out->count, sizeof(kp_img_item_t), cmp_img_item);
    if (is_epub && metas && n_meta > 0) {
        reorder_epub_images_by_spine(zbuf, zlen, metas, n_meta, out);
    }
    free(metas);
    free(zbuf);
    return 0;
}

typedef struct {
    dev_t dev;
    ino_t ino;
} kp_devino_t;

static int walk_dir_images(
    const char *root, const char *rel, kp_img_list_t *out, kp_devino_t **seen, int *n_seen, int *cap_seen, int depth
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
            if (walk_dir_images(root, child_rel, out, seen, n_seen, cap_seen, depth + 1) != 0) {
                closedir(dp);
                return -1;
            }
        } else if (S_ISREG(cst.st_mode) && has_image_ext(de->d_name)) {
            size_t flen = 0;
            uint8_t *fdata = read_entire_file(child_full, &flen);
            if (!fdata) continue;
            if (img_list_push(out, child_rel, fdata, flen) != 0) {
                closedir(dp);
                return -1;
            }
        }
    }
    closedir(dp);
    return 0;
}

static int load_chapter_images(const char *source_path, kp_img_list_t *out) {
    memset(out, 0, sizeof(*out));
    struct stat st;
    if (stat(source_path, &st) != 0) return -1;
    if (S_ISDIR(st.st_mode)) {
        kp_devino_t *seen = NULL;
        int ns = 0, cs = 0;
        int rc = walk_dir_images(source_path, "", out, &seen, &ns, &cs, 0);
        free(seen);
        if (rc != 0) { img_list_free(out); return -1; }
        if (out->count > 1) qsort(out->items, (size_t)out->count, sizeof(kp_img_item_t), cmp_img_item);
        return 0;
    }
    if (S_ISREG(st.st_mode)) {
        if (is_cbz_ext(source_path)) return read_cbz_images(source_path, out);
        if (has_image_ext(source_path)) {
            size_t flen = 0;
            uint8_t *fdata = read_entire_file(source_path, &flen);
            if (!fdata) return -1;
            return img_list_push(out, source_path, fdata, flen);
        }
    }
    return -1;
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
    const kp_img_list_t *imgs;
    const kp_config_t *cfg;
    kp_rtmdet_t *det;
    int is_first_chapter;
    kp_page_result_t *results;
    int *rc_arr;
    pthread_mutex_t mu;
    int next_idx;
} kp_pool_ctx_t;

static void *pool_worker(void *arg) {
    kp_pool_ctx_t *ctx = (kp_pool_ctx_t *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        int idx = ctx->next_idx++;
        pthread_mutex_unlock(&ctx->mu);
        if (idx >= ctx->imgs->count) break;
        int is_cov = (ctx->is_first_chapter && idx == 0) ? 1 : 0;
        ctx->rc_arr[idx] = kp_encode_image_mem(
            ctx->imgs->items[idx].data, ctx->imgs->items[idx].len,
            ctx->cfg, ctx->det, is_cov, &ctx->results[idx]
        );
    }
    return NULL;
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

    kp_img_list_t imgs = {0};
    if (load_chapter_images(source_path, &imgs) != 0) { img_list_free(&imgs); return -1; }
    if (imgs.count == 0) { img_list_free(&imgs); return 0; }

    kp_page_result_t *res = (kp_page_result_t *)calloc((size_t)imgs.count, sizeof(kp_page_result_t));
    int *rcs = (int *)calloc((size_t)imgs.count, sizeof(int));
    if (!res || !rcs) { free(res); free(rcs); img_list_free(&imgs); return -1; }

    int n_thr = kp_clamp_i(workers, 1, kp_min_i(16, imgs.count));
    if (n_thr == 1) {
        for (int i = 0; i < imgs.count; i++) {
            int is_cov = (is_first_chapter && i == 0) ? 1 : 0;
            rcs[i] = kp_encode_image_mem(imgs.items[i].data, imgs.items[i].len, cfg, det, is_cov, &res[i]);
        }
    } else {
        kp_pool_ctx_t ctx = { &imgs, cfg, det, is_first_chapter, res, rcs, PTHREAD_MUTEX_INITIALIZER, 0 };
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

    int32_t total_screens = 0;
    int64_t total_bytes = 0;
    for (int i = 0; i < imgs.count; i++) {
        if (rcs[i] != 0) {
            fprintf(stderr, "[komapress] Error: failed to decode/encode page '%s' in '%s'\n",
                    imgs.items[i].name ? imgs.items[i].name : "<unnamed>", source_path);
            for (int j = 0; j < imgs.count; j++) kp_page_result_free(&res[j]);
            free(res); free(rcs); img_list_free(&imgs);
            return -1;
        }
        if (total_screens > INT32_MAX - res[i].n_screens || total_bytes > (int64_t)INT32_MAX - res[i].blobs_len) {
            for (int j = 0; j < imgs.count; j++) kp_page_result_free(&res[j]);
            free(res); free(rcs); img_list_free(&imgs);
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
            for (int i = 0; i < imgs.count; i++) kp_page_result_free(&res[i]);
            free(res); free(rcs); img_list_free(&imgs);
            kp_blob_list_free(out_blobs);
            return -1;
        }
        int32_t si = 0;
        int64_t off = 0;
        for (int i = 0; i < imgs.count; i++) {
            if (rcs[i] != 0) continue;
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

    for (int i = 0; i < imgs.count; i++) kp_page_result_free(&res[i]);
    free(res); free(rcs); img_list_free(&imgs);

    if (cache_path[0] && out_blobs->count > 0) write_cache_file(cache_path, out_blobs);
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
