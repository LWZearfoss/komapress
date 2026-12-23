/*
 * Minimal freestanding C11 runtime + coalescing allocator for komapress WebAssembly.
 * Compiled alongside csrc/eink_fast.c via `clang --target=wasm32 -O3 -nostdlib`
 * to produce a zero-dependency ~20 KB standalone `eink_fast.wasm`.
 */

#include <stddef.h>
#include <stdint.h>

#include "eink_fast.h"

extern unsigned char __heap_base;

#define WASM_PAGE_SIZE 65536u
#define ALIGN16(x) (((x) + 15u) & ~(size_t)15u)
#define MAX_ALLOC_BYTES ((size_t)0x30000000u)

typedef struct Block {
    uint32_t size;     /* usable payload bytes (always 16-byte aligned) */
    uint32_t is_free;  /* 1 = free, 0 = allocated */
    struct Block *next;
    struct Block *prev;
} Block;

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
    if (bytes > g_end - g_brk) {
        size_t missing = bytes - (size_t)(g_end - g_brk);
        size_t pages = (missing + WASM_PAGE_SIZE - 1u) / WASM_PAGE_SIZE;
        if (pages < 16u) pages = 16u; /* grow at least 1 MiB per bump */
        if (__builtin_wasm_memory_grow(0, pages) == (size_t)-1) {
            return 0;
        }
        g_end = (uintptr_t)__builtin_wasm_memory_size(0) * (uintptr_t)WASM_PAGE_SIZE;
    }
    return 1;
}

__attribute__((export_name("wasm_alloc")))
void *malloc(size_t size) {
    if (size > MAX_ALLOC_BYTES) return NULL;
    size_t req = ALIGN16(size == 0 ? 16u : size);
    heap_init();

    /* First-fit search in free list */
    for (Block *b = g_head; b != NULL; b = b->next) {
        if (b->is_free && b->size >= req) {
            if (b->size >= req + sizeof(Block) + 16u) {
                Block *rem = (Block *)((uint8_t *)(b + 1) + req);
                rem->size = (uint32_t)(b->size - req - sizeof(Block));
                rem->is_free = 1u;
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
            b->is_free = 0u;
            return (void *)(b + 1);
        }
    }

    size_t total = sizeof(Block) + req;
    if (!heap_ensure(total)) return NULL;

    Block *b = (Block *)g_brk;
    g_brk += total;
    b->size = (uint32_t)req;
    b->is_free = 0u;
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
    Block *b = ((Block *)ptr) - 1;
    b->is_free = 1u;

    /* Coalesce with next free block if adjacent */
    if (b->next && b->next->is_free &&
        (uint8_t *)(b + 1) + b->size == (uint8_t *)b->next) {
        Block *nxt = b->next;
        b->size += (uint32_t)sizeof(Block) + nxt->size;
        b->next = nxt->next;
        if (b->next) {
            b->next->prev = b;
        } else {
            g_tail = b;
        }
    }

    /* Coalesce with previous free block if adjacent */
    if (b->prev && b->prev->is_free &&
        (uint8_t *)(b->prev + 1) + b->prev->size == (uint8_t *)b) {
        Block *prv = b->prev;
        prv->size += (uint32_t)sizeof(Block) + b->size;
        prv->next = b->next;
        if (prv->next) {
            prv->next->prev = prv;
        } else {
            g_tail = prv;
        }
    }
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
    if (d < s) {
        for (size_t i = 0; i < n; i++) d[i] = s[i];
    } else if (d > s) {
        for (size_t i = n; i > 0; i--) d[i - 1u] = s[i - 1u];
    }
    return dst;
}

void *calloc(size_t nmemb, size_t size) {
    if (nmemb != 0 && size > SIZE_MAX / nmemb) return NULL;
    size_t total = nmemb * size;
    void *p = malloc(total);
    if (p) memset(p, 0, total);
    return p;
}

/* Explicit WebAssembly exports for all C11 kernels in eink_fast.c */
__attribute__((export_name("wasm_heap_bytes")))
uint32_t wasm_heap_bytes(void) {
    heap_init();
    return (uint32_t)(g_end - (uintptr_t)&__heap_base);
}
