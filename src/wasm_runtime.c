/*
 * Minimal freestanding C11 runtime + coalescing allocator for komapress WebAssembly.
 * Compiled alongside src/kp_*.c via `clang --target=wasm32 -O3 -nostdlib`
 * to produce a zero-dependency standalone SIMD128 `komapress.wasm`.
 */

#include <stddef.h>
#include <stdint.h>

#include "komapress.h"
#include "kp_internal.h"

extern unsigned char __heap_base;

#define WASM_PAGE_SIZE 65536u
#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)
#define MAX_ALLOC_BYTES ((size_t)0x20000000u)
#define BLOCK_MAGIC_LIVE 0x4B504C56u /* 'KPLV' */
#define BLOCK_MAGIC_FREE 0x4B504652u /* 'KPFR' */

typedef struct Block {
    uint32_t size;     /* usable payload bytes (always 16-byte aligned) */
    uint32_t state;    /* BLOCK_MAGIC_LIVE or BLOCK_MAGIC_FREE */
    struct Block *next;
    struct Block *prev;
} Block;

_Static_assert(sizeof(Block) % 16u == 0u, "WASM Block header must be 16-byte aligned for SIMD128");

static Block *g_head = NULL;
static Block *g_tail = NULL;
static uintptr_t g_brk = 0;
static uintptr_t g_end = 0;

static void heap_init(void) {
    if (g_brk != 0) return;
    g_brk = ALIGN16((uintptr_t)&__heap_base);
    g_end = (uintptr_t)__builtin_wasm_memory_size(0) * (uintptr_t)WASM_PAGE_SIZE;
}

static int heap_ensure(size_t bytes) {
    heap_init();
    if (g_end < g_brk || bytes > (size_t)0xFFFFFFFFu - (size_t)g_brk) return 0;
    if (bytes > (size_t)(g_end - g_brk)) {
        size_t missing = bytes - (size_t)(g_end - g_brk);
        if (missing > (size_t)0xFFFFFFFFu) return 0;
        uint32_t cur_pages = (uint32_t)__builtin_wasm_memory_size(0);
        uint32_t exact_pages = 0u;
        int pages_i = kp_wasm_grow_pages_calc(cur_pages, (uint32_t)missing, &exact_pages);
        if (pages_i <= 0) return 0;
        size_t pages = (size_t)pages_i;
        if (__builtin_wasm_memory_grow(0, pages) == (size_t)-1) {
            if (pages == (size_t)exact_pages || __builtin_wasm_memory_grow(0, (size_t)exact_pages) == (size_t)-1) {
                return 0;
            }
        }
        size_t new_pages = __builtin_wasm_memory_size(0);
        if (new_pages > 65535u) return 0;
        g_end = (uintptr_t)new_pages * (uintptr_t)WASM_PAGE_SIZE;
    }
    return 1;
}

void *memset(void *dst, int c, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    uint8_t v = (uint8_t)c;
    for (size_t i = 0; i < n; i++) {
        p[i] = v;
    }
    return dst;
}

void *memcpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) {
        d[i] = s[i];
    }
    return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    uintptr_t ud = (uintptr_t)d;
    uintptr_t us = (uintptr_t)s;
    if (ud < us) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
    } else if (ud > us) {
        for (size_t i = n; i > 0; i--) d[i - 1u] = s[i - 1u];
    }
    return dst;
}

int memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    for (size_t i = 0; i < n; i++) {
        if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    }
    return 0;
}

static void block_split_if_excess(Block *b, size_t req) {
    if ((size_t)b->size >= req + sizeof(Block) + 16u) {
        Block *rem = (Block *)((uint8_t *)(b + 1) + req);
        rem->size = (uint32_t)((size_t)b->size - req - sizeof(Block));
        rem->state = BLOCK_MAGIC_FREE;
        rem->next = b->next;
        rem->prev = b;
        if (b->next) {
            b->next->prev = rem;
        } else {
            g_tail = rem;
        }
        b->next = rem;
        b->size = (uint32_t)req;
    }
}

__attribute__((export_name("wasm_alloc")))
void *malloc(size_t size) {
    if (size > MAX_ALLOC_BYTES) return NULL;
    size_t req = ALIGN16(size == 0 ? 16u : size);
    heap_init();

    /* First-fit search */
    for (Block *b = g_head; b != NULL; b = b->next) {
        if (b->state == BLOCK_MAGIC_FREE && b->size >= req) {
            block_split_if_excess(b, req);
            b->state = BLOCK_MAGIC_LIVE;
            return (void *)(b + 1);
        }
    }

    /* Reuse free tail block in-place by extending it to `req` instead of leaking it behind a new block */
    if (g_tail && g_tail->state == BLOCK_MAGIC_FREE &&
        (uintptr_t)((uint8_t *)(g_tail + 1) + g_tail->size) == g_brk &&
        req > (size_t)g_tail->size) {
        size_t extra = req - (size_t)g_tail->size;
        if (!heap_ensure(extra)) return NULL;
        g_brk += extra;
        g_tail->size = (uint32_t)req;
        g_tail->state = BLOCK_MAGIC_LIVE;
        return (void *)(g_tail + 1);
    }

    size_t total = sizeof(Block) + req;
    if (!heap_ensure(total)) return NULL;

    Block *b = (Block *)g_brk;
    g_brk += total;
    b->size = (uint32_t)req;
    b->state = BLOCK_MAGIC_LIVE;
    b->next = NULL;
    b->prev = g_tail;
    if (g_tail) {
        g_tail->next = b;
    } else {
        g_head = b;
    }
    g_tail = b;
    return (void *)(b + 1);
}

__attribute__((export_name("wasm_free")))
void free(void *ptr) {
    if (!ptr) return;
    uintptr_t up = (uintptr_t)ptr;
    if (g_brk == 0 || up < ALIGN16((uintptr_t)&__heap_base) + sizeof(Block) || up > g_brk) return;
    Block *b = ((Block *)ptr) - 1;
    /* Guard against double-free or corrupt header */
    if (b->state != BLOCK_MAGIC_LIVE) return;
    b->state = BLOCK_MAGIC_FREE;

    /* Coalesce with next free block if adjacent */
    if (b->next && b->next->state == BLOCK_MAGIC_FREE &&
        (uint8_t *)(b + 1) + b->size == (uint8_t *)b->next) {
        Block *nxt = b->next;
        b->size += (uint32_t)sizeof(Block) + nxt->size;
        b->next = nxt->next;
        nxt->state = 0u;
        if (b->next) {
            b->next->prev = b;
        } else {
            g_tail = b;
        }
    }

    /* Coalesce with previous free block if adjacent */
    if (b->prev && b->prev->state == BLOCK_MAGIC_FREE &&
        (uint8_t *)(b->prev + 1) + b->prev->size == (uint8_t *)b) {
        Block *prv = b->prev;
        prv->size += (uint32_t)sizeof(Block) + b->size;
        prv->next = b->next;
        b->state = 0u;
        if (prv->next) {
            prv->next->prev = prv;
        } else {
            g_tail = prv;
        }
    }
}

__attribute__((export_name("wasm_realloc")))
void *realloc(void *ptr, size_t size) {
    if (!ptr) return malloc(size);
    if (size == 0) {
        free(ptr);
        return NULL;
    }
    if (size > MAX_ALLOC_BYTES) return NULL;
    uintptr_t up = (uintptr_t)ptr;
    if (g_brk == 0 || up < ALIGN16((uintptr_t)&__heap_base) + sizeof(Block) || up > g_brk) return NULL;
    size_t req = ALIGN16(size);
    Block *b = ((Block *)ptr) - 1;
    if (b->state != BLOCK_MAGIC_LIVE) return NULL;

    /* Already large enough: shrink in-place if substantial slack exists */
    if ((size_t)b->size >= req) {
        block_split_if_excess(b, req);
        /* Coalesce newly created remainder with a following free block if present */
        if (b->next && b->next->state == BLOCK_MAGIC_FREE && b->next->next && b->next->next->state == BLOCK_MAGIC_FREE &&
            (uint8_t *)(b->next + 1) + b->next->size == (uint8_t *)b->next->next) {
            Block *rem = b->next;
            Block *nxt = rem->next;
            rem->size += (uint32_t)sizeof(Block) + nxt->size;
            rem->next = nxt->next;
            nxt->state = 0u;
            if (rem->next) {
                rem->next->prev = rem;
            } else {
                g_tail = rem;
            }
        }
        return ptr;
    }

    /* Absorb adjacent free next block in-place (and extend g_brk if it is the tail!) */
    if (b->next && b->next->state == BLOCK_MAGIC_FREE &&
        (uint8_t *)(b + 1) + b->size == (uint8_t *)b->next) {
        size_t combined = (size_t)b->size + sizeof(Block) + (size_t)b->next->size;
        if (combined >= req) {
            Block *nxt = b->next;
            b->size = (uint32_t)combined;
            b->next = nxt->next;
            nxt->state = 0u;
            if (b->next) {
                b->next->prev = b;
            } else {
                g_tail = b;
            }
            block_split_if_excess(b, req);
            return ptr;
        } else if (b->next == g_tail &&
                   (uintptr_t)((uint8_t *)(b->next + 1) + b->next->size) == g_brk) {
            size_t extra = req - combined;
            if (heap_ensure(extra)) {
                Block *nxt = b->next;
                g_brk += extra;
                b->size = (uint32_t)req;
                b->next = NULL;
                nxt->state = 0u;
                g_tail = b;
                return ptr;
            }
        }
    }

    /* Extend live tail block directly into unallocated heap space */
    if (b == g_tail && (uintptr_t)((uint8_t *)(b + 1) + b->size) == g_brk) {
        size_t extra = req - (size_t)b->size;
        if (!heap_ensure(extra)) return NULL;
        g_brk += extra;
        b->size = (uint32_t)req;
        return ptr;
    }

    /* Allocate fresh block, copy old payload, and release old block */
    void *new_ptr = malloc(req);
    if (!new_ptr) return NULL;
    memcpy(new_ptr, ptr, (size_t)b->size);
    free(ptr);
    return new_ptr;
}

void *calloc(size_t nmemb, size_t size) {
    if (nmemb != 0 && size > SIZE_MAX / nmemb) return NULL;
    size_t total = nmemb * size;
    void *p = malloc(total);
    if (p) memset(p, 0, total);
    return p;
}

/* Explicit WebAssembly runtime heap size helper (committed linear memory past __heap_base). */
__attribute__((export_name("wasm_heap_bytes")))
uint32_t wasm_heap_bytes(void) {
    heap_init();
    g_end = (uintptr_t)__builtin_wasm_memory_size(0) * (uintptr_t)WASM_PAGE_SIZE;
    return (uint32_t)(g_end - (uintptr_t)&__heap_base);
}

/* Active allocated payload bytes (must return to 0 when all allocations are freed). */
__attribute__((export_name("wasm_active_bytes")))
uint32_t wasm_active_bytes(void) {
    uint32_t active = 0u;
    for (Block *b = g_head; b != NULL; b = b->next) {
        if (b->state == BLOCK_MAGIC_LIVE) active += b->size;
    }
    return active;
}
