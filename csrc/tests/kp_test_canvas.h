#ifndef KOMAPRESS_TEST_CANVAS_H
#define KOMAPRESS_TEST_CANVAS_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct kp_rng_t {
    uint64_t state;
} kp_rng_t;

static inline kp_rng_t kp_rng_seed(uint64_t seed) {
    kp_rng_t r;
    r.state = (seed == 0u) ? 0x9E3779B97F4A7C15ULL : seed;
    return r;
}

static inline uint64_t kp_rng_u64(kp_rng_t *r) {
    uint64_t x = r->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->state = x;
    return x * 2685821657736338717ULL;
}

static inline int kp_rng_range(kp_rng_t *r, int lo, int hi_excl) {
    if (hi_excl <= lo) return lo;
    return lo + (int)(kp_rng_u64(r) % (uint64_t)(hi_excl - lo));
}

typedef struct kp_canvas_t {
    uint8_t *px;
    int w;
    int h;
} kp_canvas_t;

static inline kp_canvas_t kp_canvas_new(int w, int h, uint8_t bg) {
    kp_canvas_t c;
    c.w = w;
    c.h = h;
    c.px = (uint8_t *)malloc((size_t)w * (size_t)h);
    if (c.px) memset(c.px, bg, (size_t)w * (size_t)h);
    return c;
}

static inline void kp_canvas_free(kp_canvas_t *c) {
    free(c->px);
    c->px = NULL;
    c->w = 0;
    c->h = 0;
}

static inline kp_canvas_t kp_canvas_clone(const kp_canvas_t *src) {
    kp_canvas_t dst = kp_canvas_new(src->w, src->h, 255);
    if (dst.px && src->px) {
        memcpy(dst.px, src->px, (size_t)src->w * (size_t)src->h);
    }
    return dst;
}

static inline void kp_canvas_set(kp_canvas_t *c, int x, int y, uint8_t v) {
    if (x >= 0 && x < c->w && y >= 0 && y < c->h) {
        c->px[(size_t)y * (size_t)c->w + (size_t)x] = v;
    }
}

static inline void kp_canvas_fill_rect(kp_canvas_t *c, int x0, int y0, int x1, int y1, uint8_t v) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > c->w) x1 = c->w;
    if (y1 > c->h) y1 = c->h;
    if (x1 <= x0 || y1 <= y0) return;
    for (int y = y0; y < y1; y++) {
        memset(c->px + (size_t)y * (size_t)c->w + (size_t)x0, v, (size_t)(x1 - x0));
    }
}

static inline void kp_canvas_draw_rect_border(
    kp_canvas_t *c, int x0, int y0, int x1, int y1, int thick, uint8_t v
) {
    if (thick < 1) thick = 1;
    kp_canvas_fill_rect(c, x0, y0, x1, y0 + thick, v);
    kp_canvas_fill_rect(c, x0, y1 - thick, x1, y1, v);
    kp_canvas_fill_rect(c, x0, y0, x0 + thick, y1, v);
    kp_canvas_fill_rect(c, x1 - thick, y0, x1, y1, v);
}

static inline void kp_canvas_fill_ellipse(
    kp_canvas_t *c, int cx, int cy, int rx, int ry, uint8_t v
) {
    if (rx <= 0 || ry <= 0) return;
    int y0 = cy - ry, y1 = cy + ry;
    int x0 = cx - rx, x1 = cx + rx;
    if (y0 < 0) y0 = 0;
    if (y1 >= c->h) y1 = c->h - 1;
    if (x0 < 0) x0 = 0;
    if (x1 >= c->w) x1 = c->w - 1;
    double irx2 = 1.0 / ((double)rx * (double)rx);
    double iry2 = 1.0 / ((double)ry * (double)ry);
    for (int y = y0; y <= y1; y++) {
        double dy = (double)(y - cy);
        double dy2 = dy * dy * iry2;
        uint8_t *row = c->px + (size_t)y * (size_t)c->w;
        for (int x = x0; x <= x1; x++) {
            double dx = (double)(x - cx);
            if (dx * dx * irx2 + dy2 <= 1.0) row[x] = v;
        }
    }
}

static inline void kp_canvas_draw_bubble(
    kp_canvas_t *c, int cx, int cy, int rx, int ry, int border_px, int inverted
) {
    uint8_t rim = inverted ? 245 : 15;
    uint8_t interior = inverted ? 15 : 250;
    uint8_t text_v = inverted ? 245 : 20;
    kp_canvas_fill_ellipse(c, cx, cy, rx, ry, rim);
    if (rx > border_px && ry > border_px) {
        kp_canvas_fill_ellipse(c, cx, cy, rx - border_px, ry - border_px, interior);
    }
    /* Synthetic glyph strokes inside the bubble */
    int gx0 = cx - rx / 2;
    int gx1 = cx + rx / 2;
    int gy0 = cy - ry / 2;
    int gy1 = cy + ry / 2;
    for (int x = gx0 + 4; x < gx1 - 4; x += 10) {
        for (int y = gy0 + 4; y < gy1 - 6; y += 12) {
            kp_canvas_fill_rect(c, x, y, x + 5, y + 7, text_v);
        }
    }
}

static inline void kp_canvas_draw_panel(
    kp_canvas_t *c, int x0, int y0, int x1, int y1, int border_px, uint8_t fill_v, uint8_t border_v
) {
    kp_canvas_fill_rect(c, x0, y0, x1, y1, fill_v);
    kp_canvas_draw_rect_border(c, x0, y0, x1, y1, border_px, border_v);
}

static inline void kp_canvas_draw_halftone(
    kp_canvas_t *c, int x0, int y0, int x1, int y1, int pitch, uint8_t dot_v, uint8_t bg_v
) {
    if (pitch < 2) pitch = 2;
    kp_canvas_fill_rect(c, x0, y0, x1, y1, bg_v);
    for (int y = y0; y < y1; y++) {
        for (int x = x0; x < x1; x++) {
            int ox = (x - x0) % pitch;
            int oy = (y - y0) % pitch;
            if (ox < pitch / 2 && oy < pitch / 2) {
                kp_canvas_set(c, x, y, dot_v);
            }
        }
    }
}

static inline kp_canvas_t kp_canvas_mirror_x(const kp_canvas_t *src) {
    kp_canvas_t dst = kp_canvas_new(src->w, src->h, 255);
    if (!dst.px || !src->px) return dst;
    for (int y = 0; y < src->h; y++) {
        const uint8_t *srow = src->px + (size_t)y * (size_t)src->w;
        uint8_t *drow = dst.px + (size_t)y * (size_t)dst.w;
        for (int x = 0; x < src->w; x++) {
            drow[src->w - 1 - x] = srow[x];
        }
    }
    return dst;
}

static inline double kp_box_iou_i(const int a[4], const int b[4]) {
    int ix0 = (a[0] > b[0]) ? a[0] : b[0];
    int iy0 = (a[1] > b[1]) ? a[1] : b[1];
    int ix1 = (a[2] < b[2]) ? a[2] : b[2];
    int iy1 = (a[3] < b[3]) ? a[3] : b[3];
    if (ix1 <= ix0 || iy1 <= iy0) return 0.0;
    double inter = (double)(ix1 - ix0) * (double)(iy1 - iy0);
    double aa = (double)(a[2] - a[0]) * (double)(a[3] - a[1]);
    double ba = (double)(b[2] - b[0]) * (double)(b[3] - b[1]);
    double uni = aa + ba - inter;
    return (uni > 0.0) ? (inter / uni) : 0.0;
}

#endif /* KOMAPRESS_TEST_CANVAS_H */
