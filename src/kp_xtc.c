#include "kp_internal.h"

/* =========================================================================
 * L4 CrossPoint v2.1.0 XTC/XTCH Binary Container Codec & Strict Validator
 * ========================================================================= */

#define KP_XTC_HEADER_SIZE     56u
#define KP_XTC_METADATA_SIZE   256u
#define KP_XTC_CHAPTER_SIZE    96u
#define KP_XTC_PAGE_ENTRY_SIZE 16u
#define KP_XTC_PAGE_HDR_SIZE   22u

static inline uint16_t kp_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t kp_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

static inline uint64_t kp_rd_u64_le(const uint8_t *p) {
    return (uint64_t)kp_rd_u32_le(p) | ((uint64_t)kp_rd_u32_le(p + 4) << 32);
}

static inline void kp_wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void kp_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static inline void kp_wr_u64_le(uint8_t *p, uint64_t v) {
    kp_wr_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    kp_wr_u32_le(p + 4, (uint32_t)(v >> 32));
}

/* Strict RFC-3629 UTF-8 byte-sequence validator (rejects overlongs, surrogates, > U+10FFFF). */
static int kp_utf8_is_valid(const uint8_t *s, size_t n) {
    size_t i = 0;
    while (i < n) {
        uint8_t c = s[i];
        if (c <= 0x7Fu) {
            i++;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1u >= n || (s[i + 1u] & 0xC0u) != 0x80u) return 0;
            i += 2u;
        } else if (c == 0xE0u) {
            if (i + 2u >= n || s[i + 1u] < 0xA0u || s[i + 1u] > 0xBFu || (s[i + 2u] & 0xC0u) != 0x80u) return 0;
            i += 3u;
        } else if ((c >= 0xE1u && c <= 0xECu) || (c >= 0xEEu && c <= 0xEFu)) {
            if (i + 2u >= n || (s[i + 1u] & 0xC0u) != 0x80u || (s[i + 2u] & 0xC0u) != 0x80u) return 0;
            i += 3u;
        } else if (c == 0xEDu) {
            if (i + 2u >= n || s[i + 1u] < 0x80u || s[i + 1u] > 0x9Fu || (s[i + 2u] & 0xC0u) != 0x80u) return 0;
            i += 3u;
        } else if (c == 0xF0u) {
            if (i + 3u >= n || s[i + 1u] < 0x90u || s[i + 1u] > 0xBFu
                || (s[i + 2u] & 0xC0u) != 0x80u || (s[i + 3u] & 0xC0u) != 0x80u) return 0;
            i += 4u;
        } else if (c >= 0xF1u && c <= 0xF3u) {
            if (i + 3u >= n || (s[i + 1u] & 0xC0u) != 0x80u
                || (s[i + 2u] & 0xC0u) != 0x80u || (s[i + 3u] & 0xC0u) != 0x80u) return 0;
            i += 4u;
        } else if (c == 0xF4u) {
            if (i + 3u >= n || s[i + 1u] < 0x80u || s[i + 1u] > 0x8Fu
                || (s[i + 2u] & 0xC0u) != 0x80u || (s[i + 3u] & 0xC0u) != 0x80u) return 0;
            i += 4u;
        } else {
            return 0;
        }
    }
    return 1;
}

/* Copy a UTF-8 NUL-terminated string into a fixed `field_size` byte slot without splitting codepoints. */
static void kp_utf8_copy_padded(const char *src, uint8_t *dst, size_t field_size) {
    memset(dst, 0, field_size);
    if (!src || field_size <= 1u) return;
    size_t max_len = field_size - 1u;
    size_t slen = 0;
    while (slen < max_len + 4u && src[slen] != '\0') slen++;
    size_t len = (slen < max_len) ? slen : max_len;
    /* Trim trailing incomplete UTF-8 multi-byte codepoint if truncated mid-character */
    if (len < slen) {
        while (len > 0u && ((uint8_t)src[len] & 0xC0u) == 0x80u) len--;
    }
    /* Ensure copied prefix is valid UTF-8 */
    while (len > 0u && !kp_utf8_is_valid((const uint8_t *)src, len)) len--;
    if (len > 0u) memcpy(dst, src, len);
}

static size_t kp_cstr_field_len(const uint8_t *field, size_t max_len) {
    size_t n = 0;
    while (n < max_len && field[n] != 0u) n++;
    return n;
}

KP_API void kp_free_buf(void *ptr) {
    free(ptr);
}

KP_API int kp_xtc_build_thumbnail_u8(
    const uint8_t *page0_blob,
    int page0_len,
    int max_side,
    int landscape_rot, /* 0=none, 1=cw (unrotate ccw), 2=ccw (unrotate cw) */
    uint8_t *out_blob,
    int max_out,
    int *out_tw,
    int *out_th
) {
    if (!page0_blob || page0_len < (int)KP_XTC_PAGE_HDR_SIZE || max_side < 8
        || max_out < (int)KP_XTC_PAGE_HDR_SIZE || !out_blob || !out_tw || !out_th) {
        return -1;
    }
    int is_xtg = (page0_blob[0] == 'X' && page0_blob[1] == 'T' && page0_blob[2] == 'G' && page0_blob[3] == 0);
    int is_xth = (page0_blob[0] == 'X' && page0_blob[1] == 'T' && page0_blob[2] == 'H' && page0_blob[3] == 0);
    if (!is_xtg && !is_xth) return -1;

    int pw = (int)kp_rd_u16_le(page0_blob + 4);
    int ph = (int)kp_rd_u16_le(page0_blob + 6);
    uint32_t dsz = kp_rd_u32_le(page0_blob + 10);
    if (!valid_dims(pw, ph)) return -1;
    size_t exp_dsz = is_xtg
        ? (((size_t)pw + 7u) / 8u) * (size_t)ph
        : (size_t)pw * (((size_t)ph + 7u) / 8u) * 2u;
    if ((size_t)dsz != exp_dsz || (size_t)page0_len != KP_XTC_PAGE_HDR_SIZE + exp_dsz) return -1;

    uint8_t *gray = (uint8_t *)malloc((size_t)pw * (size_t)ph);
    if (!gray) return -1;
    int drc = is_xtg
        ? decode_xtg_to_u8(page0_blob + KP_XTC_PAGE_HDR_SIZE, gray, pw, ph)
        : decode_xth_to_u8(page0_blob + KP_XTC_PAGE_HDR_SIZE, gray, pw, ph);
    if (drc != 0) { free(gray); return -1; }

    int sw = pw, sh = ph;
    uint8_t *src = gray;
    if (landscape_rot == 1 || landscape_rot == 2) {
        /* Un-rotate physical buffer back to upright visual orientation */
        int unrot = (landscape_rot == 1) ? 2 : 1;
        uint8_t *rot = (uint8_t *)malloc((size_t)pw * (size_t)ph);
        if (!rot) { free(gray); return -1; }
        if (rotate_u8_90(gray, pw, ph, unrot, rot) != 0) {
            free(rot); free(gray);
            return -1;
        }
        free(gray);
        src = rot;
        sw = ph;
        sh = pw;
    }

    int max_dim = kp_max_i(1, kp_max_i(sw, sh));
    double scale = kp_min_d(1.0, (double)max_side / (double)max_dim);
    int tw = kp_max_i(8, kp_round_half_even_d((double)sw * scale));
    int th = kp_max_i(8, kp_round_half_even_d((double)sh * scale));

    size_t t_dsz = (((size_t)tw + 7u) / 8u) * (size_t)th;
    size_t t_total = KP_XTC_PAGE_HDR_SIZE + t_dsz;
    if (t_total > (size_t)max_out || t_total > (size_t)INT_MAX) {
        free(src);
        return -1;
    }

    uint8_t *small = (uint8_t *)malloc((size_t)tw * (size_t)th);
    if (!small) { free(src); return -1; }
    int rrc = resize_u8_separable(src, sw, sw, sh, small, tw, tw, th, 1);
    free(src);
    if (rrc != 0) { free(small); return -1; }

    out_blob[0] = 'X'; out_blob[1] = 'T'; out_blob[2] = 'G'; out_blob[3] = 0;
    kp_wr_u16_le(out_blob + 4, (uint16_t)tw);
    kp_wr_u16_le(out_blob + 6, (uint16_t)th);
    out_blob[8] = 0; out_blob[9] = 0;
    kp_wr_u32_le(out_blob + 10, (uint32_t)t_dsz);
    memset(out_blob + 14, 0, 8u);

    uint8_t *norm = (uint8_t *)malloc((size_t)tw * (size_t)th);
    if (!norm) { free(small); return -1; }
    int nrc = normalize_levels_u8(small, norm, tw, th);
    const uint8_t *d_in = (nrc == 1) ? norm : small;
    int frc = floyd_serp_to_xtg(d_in, out_blob + KP_XTC_PAGE_HDR_SIZE, tw, th, 0.94f, 128.0f);
    free(norm);
    free(small);
    if (frc != 0) return -1;

    *out_tw = tw;
    *out_th = th;
    return (int)t_total;
}

KP_API int kp_xtc_build_mem(
    int bit_depth,
    int width,
    int height,
    int rtl,
    const char *title,
    const char *author,
    const char *publisher,
    const char *language,
    uint32_t created_ts,
    const char *const *chapter_names,
    const int *chapter_starts_1,
    const int *chapter_ends_1,
    int n_chapters,
    const uint8_t *const *page_blobs,
    const int *page_sizes,
    const int *page_rots, /* length n_pages, or NULL (all 0) */
    int n_pages,
    int show_progress_bar,
    int bar_height,
    int skip_cover,
    int show_page_numbers,
    const int *insets4,
    int corner_pad,
    int embed_thumbnail,
    uint8_t **out_buf,
    uint64_t *out_size
) {
    if (!out_buf || !out_size) return -1;
    *out_buf = NULL;
    *out_size = 0;
    if ((bit_depth != 1 && bit_depth != 2) || !valid_dims(width, height)) return -1;
    if (n_pages <= 0 || n_pages > 65535 || !page_blobs || !page_sizes) return -1;
    if (n_chapters < 0 || n_chapters > 65535) return -1;
    if (n_chapters > 0 && (!chapter_names || !chapter_starts_1 || !chapter_ends_1)) return -1;
    if (show_progress_bar && (bar_height < 2 || bar_height > 24)) return -1;
    for (int i = 0; i < n_chapters; i++) {
        if (chapter_starts_1[i] < 1 || chapter_starts_1[i] > n_pages
            || chapter_ends_1[i] < chapter_starts_1[i] || chapter_ends_1[i] > n_pages) {
            return -1;
        }
    }

    size_t exp_dsz = (bit_depth == 1)
        ? (((size_t)width + 7u) / 8u) * (size_t)height
        : (size_t)width * (((size_t)height + 7u) / 8u) * 2u;
    size_t exp_psz = KP_XTC_PAGE_HDR_SIZE + exp_dsz;
    uint8_t exp_m2 = (bit_depth == 1) ? (uint8_t)'G' : (uint8_t)'H';

    uint64_t total_pages_bytes = 0;
    for (int i = 0; i < n_pages; i++) {
        const uint8_t *b = page_blobs[i];
        int sz = page_sizes[i];
        if (!b || sz < 0 || (size_t)sz != exp_psz) return -1;
        if (b[0] != 'X' || b[1] != 'T' || b[2] != exp_m2 || b[3] != 0) return -1;
        int pw = (int)kp_rd_u16_le(b + 4);
        int ph = (int)kp_rd_u16_le(b + 6);
        uint32_t dsz = kp_rd_u32_le(b + 10);
        if (pw != width || ph != height || b[8] != 0 || b[9] != 0 || (size_t)dsz != exp_dsz) return -1;
        total_pages_bytes += (uint64_t)sz;
    }

    uint8_t thumb_buf[KP_XTC_PAGE_HDR_SIZE + 26u * 200u + 64u];
    int thumb_len = 0, thumb_w = 0, thumb_h = 0;
    if (embed_thumbnail) {
        int rot0 = page_rots ? page_rots[0] : 0;
        thumb_len = kp_xtc_build_thumbnail_u8(
            page_blobs[0], page_sizes[0], 200, rot0,
            thumb_buf, (int)sizeof(thumb_buf), &thumb_w, &thumb_h
        );
        if (thumb_len <= 0) return -1;
    }

    uint64_t meta_off = KP_XTC_HEADER_SIZE;
    uint64_t chap_off = meta_off + KP_XTC_METADATA_SIZE;
    uint64_t chaps_sz = (uint64_t)n_chapters * KP_XTC_CHAPTER_SIZE;
    uint64_t pt_off = chap_off + chaps_sz;
    uint64_t pt_sz = (uint64_t)n_pages * KP_XTC_PAGE_ENTRY_SIZE;
    uint64_t data_off = pt_off + pt_sz;
    uint64_t thumb_off = embed_thumbnail ? (data_off + total_pages_bytes) : 0ULL;
    uint64_t thumb_data_off = embed_thumbnail ? (thumb_off + KP_XTC_PAGE_ENTRY_SIZE) : 0ULL;
    uint64_t total_sz = embed_thumbnail ? (thumb_data_off + (uint64_t)thumb_len) : (data_off + total_pages_bytes);

    if (total_sz > (uint64_t)SIZE_MAX) return -1;
    uint8_t *buf = (uint8_t *)calloc((size_t)total_sz, 1u);
    if (!buf) return -1;

    /* 56-byte XTC/XTCH header */
    buf[0] = 'X'; buf[1] = 'T'; buf[2] = 'C'; buf[3] = (bit_depth == 2) ? (uint8_t)'H' : 0u;
    buf[4] = 1u; buf[5] = 0u;
    kp_wr_u16_le(buf + 6, (uint16_t)n_pages);
    buf[8] = rtl ? 1u : 0u;
    buf[9] = 1u; /* hasMetadata */
    buf[10] = embed_thumbnail ? 1u : 0u;
    buf[11] = (n_chapters > 0) ? 1u : 0u;
    kp_wr_u32_le(buf + 12, 0u);
    kp_wr_u64_le(buf + 16, meta_off);
    kp_wr_u64_le(buf + 24, pt_off);
    kp_wr_u64_le(buf + 32, data_off);
    kp_wr_u64_le(buf + 40, thumb_off);
    kp_wr_u64_le(buf + 48, (n_chapters > 0) ? chap_off : 0ULL);

    /* 256-byte metadata block */
    uint8_t *meta = buf + meta_off;
    kp_utf8_copy_padded(title ? title : "", meta + 0, 128u);
    kp_utf8_copy_padded(author ? author : "", meta + 128, 64u);
    kp_utf8_copy_padded(publisher ? publisher : "", meta + 192, 32u);
    kp_utf8_copy_padded(language ? language : "", meta + 224, 16u);
    kp_wr_u32_le(meta + 240, created_ts);
    kp_wr_u16_le(meta + 244, 0u);
    kp_wr_u16_le(meta + 246, (uint16_t)n_chapters);

    /* Chapter table (96 bytes/entry) */
    int *chap_starts_0 = NULL;
    if (n_chapters > 0) {
        chap_starts_0 = (int *)malloc((size_t)n_chapters * sizeof(int));
        if (!chap_starts_0) { free(buf); return -1; }
        for (int i = 0; i < n_chapters; i++) {
            uint8_t *ce = buf + chap_off + (size_t)i * KP_XTC_CHAPTER_SIZE;
            kp_utf8_copy_padded(chapter_names[i] ? chapter_names[i] : "", ce, 80u);
            kp_wr_u16_le(ce + 80, (uint16_t)chapter_starts_1[i]);
            kp_wr_u16_le(ce + 82, (uint16_t)chapter_ends_1[i]);
            chap_starts_0[i] = chapter_starts_1[i] - 1;
        }
    }

    int it = insets4 ? kp_max_i(0, insets4[0]) : 0;
    int ir = insets4 ? kp_max_i(0, insets4[1]) : 0;
    int ib = insets4 ? kp_max_i(0, insets4[2]) : 0;
    int il = insets4 ? kp_max_i(0, insets4[3]) : 0;
    int cpad = kp_max_i(0, corner_pad);

    uint64_t cur_off = data_off;
    for (int i = 0; i < n_pages; i++) {
        uint8_t *pe = buf + pt_off + (size_t)i * KP_XTC_PAGE_ENTRY_SIZE;
        uint32_t psz = (uint32_t)page_sizes[i];
        kp_wr_u64_le(pe, cur_off);
        kp_wr_u32_le(pe + 8, psz);
        kp_wr_u16_le(pe + 12, (uint16_t)width);
        kp_wr_u16_le(pe + 14, (uint16_t)height);

        uint8_t *dst_page = buf + cur_off;
        memcpy(dst_page, page_blobs[i], (size_t)psz);
        if (show_progress_bar || show_page_numbers) {
            int rmode = page_rots ? page_rots[i] : 0;
            int src_rc = stamp_overlay_c(
                dst_page + KP_XTC_PAGE_HDR_SIZE, width, height,
                bit_depth, bit_depth, i, n_pages,
                chap_starts_0, n_chapters, bar_height, skip_cover ? 1 : 0, rmode,
                show_progress_bar ? 1 : 0, show_page_numbers ? 1 : 0,
                it, ir, ib, il, cpad
            );
            if (src_rc < 0) {
                free(chap_starts_0);
                free(buf);
                return -1;
            }
        }
        cur_off += (uint64_t)psz;
    }
    free(chap_starts_0);

    if (embed_thumbnail) {
        uint8_t *te = buf + thumb_off;
        kp_wr_u64_le(te, thumb_data_off);
        kp_wr_u32_le(te + 8, (uint32_t)thumb_len);
        kp_wr_u16_le(te + 12, (uint16_t)thumb_w);
        kp_wr_u16_le(te + 14, (uint16_t)thumb_h);
        memcpy(buf + thumb_data_off, thumb_buf, (size_t)thumb_len);
    }

    *out_buf = buf;
    *out_size = total_sz;
    return 0;
}

KP_API int kp_xtc_validate_mem(
    const uint8_t *buf,
    uint64_t size,
    kp_xtc_info_t *out_info
) {
    if (!buf || size < KP_XTC_HEADER_SIZE) return -1;
    int is_xtc = (buf[0] == 'X' && buf[1] == 'T' && buf[2] == 'C' && buf[3] == 0);
    int is_xtch = (buf[0] == 'X' && buf[1] == 'T' && buf[2] == 'C' && buf[3] == 'H');
    if (!is_xtc && !is_xtch) return -2;

    int ver_maj = (int)buf[4], ver_min = (int)buf[5];
    if (!((ver_maj == 1 && ver_min == 0) || (ver_maj == 0 && ver_min == 1))) return -3;
    int page_count = (int)kp_rd_u16_le(buf + 6);
    if (page_count <= 0) return -4;

    int bit_depth = is_xtch ? 2 : 1;
    int read_dir = (int)buf[8];
    int has_meta = (int)buf[9];
    int has_thumbs = (int)buf[10];
    int has_chapters = (int)buf[11];
    if (read_dir > 1 || has_meta > 1 || has_thumbs > 1 || has_chapters > 1) return -3;

    uint64_t meta_off = kp_rd_u64_le(buf + 16);
    uint64_t pt_off = kp_rd_u64_le(buf + 24);
    uint64_t data_off = kp_rd_u64_le(buf + 32);
    uint64_t thumb_off = kp_rd_u64_le(buf + 40);
    uint64_t chap_off = kp_rd_u64_le(buf + 48);
    if (data_off != 0ULL && (data_off < KP_XTC_HEADER_SIZE || data_off > size)) return -7;

    kp_xtc_info_t info;
    memset(&info, 0, sizeof(info));
    info.bit_depth = bit_depth;
    info.version_major = ver_maj;
    info.version_minor = ver_min;
    info.page_count = page_count;
    info.read_direction = read_dir;

    int meta_chap_count = 0;
    if (has_meta) {
        if (meta_off < KP_XTC_HEADER_SIZE || meta_off > size || size - meta_off < KP_XTC_METADATA_SIZE) return -5;
        const uint8_t *mb = buf + meta_off;
        size_t tl = kp_cstr_field_len(mb + 0, 128u);
        size_t al = kp_cstr_field_len(mb + 128, 64u);
        size_t pl = kp_cstr_field_len(mb + 192, 32u);
        size_t ll = kp_cstr_field_len(mb + 224, 16u);
        if (!kp_utf8_is_valid(mb + 0, tl) || !kp_utf8_is_valid(mb + 128, al)
            || !kp_utf8_is_valid(mb + 192, pl) || !kp_utf8_is_valid(mb + 224, ll)) {
            return -6;
        }
        memcpy(info.title, mb + 0, (tl <= 128u) ? tl : 128u);
        memcpy(info.author, mb + 128, (al <= 64u) ? al : 64u);
        memcpy(info.publisher, mb + 192, (pl <= 32u) ? pl : 32u);
        memcpy(info.language, mb + 224, (ll <= 16u) ? ll : 16u);
        meta_chap_count = (int)kp_rd_u16_le(mb + 246);
    }

    uint64_t pt_sz = (uint64_t)page_count * KP_XTC_PAGE_ENTRY_SIZE;
    if (pt_off < KP_XTC_HEADER_SIZE || pt_off > size || size - pt_off < pt_sz) return -7;
    if (has_meta && !(pt_off + pt_sz <= meta_off || meta_off + KP_XTC_METADATA_SIZE <= pt_off)) return -7;

    uint8_t exp_m2 = (bit_depth == 1) ? (uint8_t)'G' : (uint8_t)'H';
    for (int i = 0; i < page_count; i++) {
        const uint8_t *pe = buf + pt_off + (uint64_t)i * KP_XTC_PAGE_ENTRY_SIZE;
        uint64_t p_off = kp_rd_u64_le(pe);
        uint32_t p_sz = kp_rd_u32_le(pe + 8);
        int p_w = (int)kp_rd_u16_le(pe + 12);
        int p_h = (int)kp_rd_u16_le(pe + 14);
        if (!valid_dims(p_w, p_h)) return -8;
        if (p_off < KP_XTC_HEADER_SIZE || p_sz < KP_XTC_PAGE_HDR_SIZE || p_off > size || size - p_off < (uint64_t)p_sz) {
            return -9;
        }
        /* Reject page blobs overlapping metadata or page table */
        if (!(p_off + (uint64_t)p_sz <= pt_off || pt_off + pt_sz <= p_off)) return -9;
        if (has_meta && !(p_off + (uint64_t)p_sz <= meta_off || meta_off + KP_XTC_METADATA_SIZE <= p_off)) return -9;
        const uint8_t *phdr = buf + p_off;
        if (phdr[0] != 'X' || phdr[1] != 'T' || phdr[2] != exp_m2 || phdr[3] != 0) return -10;
        uint64_t hw64 = (uint64_t)kp_rd_u16_le(phdr + 4);
        uint64_t hh64 = (uint64_t)kp_rd_u16_le(phdr + 6);
        int hw = (int)hw64;
        int hh = (int)hh64;
        uint32_t dsz = kp_rd_u32_le(phdr + 10);
        uint64_t exp_dsz = (bit_depth == 1)
            ? ((hw64 + 7u) / 8u) * hh64
            : hw64 * ((hh64 + 7u) / 8u) * 2u;
        if (!valid_dims(hw, hh) || hw != p_w || hh != p_h || phdr[8] != 0 || phdr[9] != 0
            || (uint64_t)dsz != exp_dsz || (uint64_t)p_sz != KP_XTC_PAGE_HDR_SIZE + exp_dsz) {
            return -10;
        }
        if (i == 0) {
            info.width = p_w;
            info.height = p_h;
        }
    }

    int valid_chaps = 0;
    if (has_chapters == 1) {
        if (chap_off < KP_XTC_HEADER_SIZE || chap_off >= size) return -11;
        uint64_t max_off = (pt_off > chap_off) ? pt_off : ((data_off > chap_off) ? data_off : size);
        uint64_t raw_cc = (max_off > chap_off) ? ((max_off - chap_off) / KP_XTC_CHAPTER_SIZE) : 0ULL;
        int chap_cnt = (raw_cc > 65535ULL) ? 65535 : (int)raw_cc;
        if (meta_chap_count > 0) {
            if (chap_cnt < meta_chap_count) return -11;
            chap_cnt = meta_chap_count;
        }
        for (int i = 0; i < chap_cnt; i++) {
            uint64_t coff = chap_off + (uint64_t)i * KP_XTC_CHAPTER_SIZE;
            if (size - coff < KP_XTC_CHAPTER_SIZE) {
                if (meta_chap_count > 0) return -11;
                break;
            }
            const uint8_t *ce = buf + coff;
            size_t nl = kp_cstr_field_len(ce, 80u);
            if (!kp_utf8_is_valid(ce, nl)) return -12;
            int s1 = (int)kp_rd_u16_le(ce + 80);
            int e1 = (int)kp_rd_u16_le(ce + 82);
            if (nl == 0u && s1 == 0 && e1 == 0) {
                if (meta_chap_count > 0) return -12;
                break;
            }
            if (s1 == 0 || e1 == 0 || s1 > e1 || e1 > page_count) return -12;
            valid_chaps++;
        }
    }
    info.chapter_count = valid_chaps;

    if (has_thumbs) {
        uint64_t min_data_off = (pt_off + pt_sz > KP_XTC_HEADER_SIZE) ? (pt_off + pt_sz) : KP_XTC_HEADER_SIZE;
        if (thumb_off < min_data_off || thumb_off > size || size - thumb_off < KP_XTC_PAGE_ENTRY_SIZE) return -13;
        const uint8_t *te = buf + thumb_off;
        uint64_t t_off = kp_rd_u64_le(te);
        uint32_t t_sz = kp_rd_u32_le(te + 8);
        int tw = (int)kp_rd_u16_le(te + 12);
        int th = (int)kp_rd_u16_le(te + 14);
        if (!valid_dims(tw, th)) return -14;
        if (t_off < min_data_off || t_sz < KP_XTC_PAGE_HDR_SIZE || t_off > size || size - t_off < (uint64_t)t_sz) {
            return -15;
        }
        const uint8_t *thdr = buf + t_off;
        if (thdr[0] != 'X' || thdr[1] != 'T' || thdr[2] != 'G' || thdr[3] != 0) return -16;
        uint64_t thw64 = (uint64_t)kp_rd_u16_le(thdr + 4);
        uint64_t thh64 = (uint64_t)kp_rd_u16_le(thdr + 6);
        int thw = (int)thw64;
        int thh = (int)thh64;
        uint32_t tdsz = kp_rd_u32_le(thdr + 10);
        uint64_t t_exp = ((thw64 + 7u) / 8u) * thh64;
        if (!valid_dims(thw, thh) || thw != tw || thh != th || thdr[8] != 0 || thdr[9] != 0
            || (uint64_t)tdsz != t_exp || (uint64_t)t_sz != KP_XTC_PAGE_HDR_SIZE + t_exp) {
            return -16;
        }
        info.has_thumbnails = 1;
        info.thumb_width = tw;
        info.thumb_height = th;
        info.thumb_offset = thumb_off;
    }

    if (out_info) *out_info = info;
    return 0;
}

KP_API int kp_xtc_read_chapters_mem(
    const uint8_t *buf,
    uint64_t size,
    kp_xtc_chapter_t *out_chapters,
    int max_chapters
) {
    if (!buf || size < KP_XTC_HEADER_SIZE) return -1;
    kp_xtc_info_t info;
    if (kp_xtc_validate_mem(buf, size, &info) != 0) return -1;
    if (info.chapter_count <= 0) return 0;

    uint64_t meta_off = kp_rd_u64_le(buf + 16);
    uint64_t pt_off = kp_rd_u64_le(buf + 24);
    uint64_t chap_off = kp_rd_u64_le(buf + 48);
    int meta_chap_count = 0;
    if (buf[9] == 1 && meta_off >= KP_XTC_HEADER_SIZE && size - meta_off >= KP_XTC_METADATA_SIZE) {
        meta_chap_count = (int)kp_rd_u16_le(buf + meta_off + 246);
    }
    int n_emit = 0;
    int limit = info.chapter_count;
    if (meta_chap_count > 0 && meta_chap_count < limit) limit = meta_chap_count;
    for (int i = 0; i < limit; i++) {
        uint64_t coff = chap_off + (uint64_t)i * KP_XTC_CHAPTER_SIZE;
        if (coff >= size || size - coff < KP_XTC_CHAPTER_SIZE || (pt_off > chap_off && coff + KP_XTC_CHAPTER_SIZE > pt_off)) break;
        const uint8_t *ce = buf + coff;
        size_t nl = kp_cstr_field_len(ce, 80u);
        int s1 = (int)kp_rd_u16_le(ce + 80);
        int e1 = (int)kp_rd_u16_le(ce + 82);
        if (nl == 0u && s1 == 0 && e1 == 0) break;
        if (out_chapters && n_emit < max_chapters) {
            memset(&out_chapters[n_emit], 0, sizeof(kp_xtc_chapter_t));
            if (nl > 0u) memcpy(out_chapters[n_emit].name, ce, nl);
            out_chapters[n_emit].start_page = (s1 > 0) ? (s1 - 1) : 0;
            out_chapters[n_emit].end_page = (e1 > 0) ? (e1 - 1) : 0;
        }
        n_emit++;
    }
    return n_emit;
}
