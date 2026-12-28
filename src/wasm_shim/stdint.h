#ifndef KOMAPRESS_WASM_STDINT_H
#define KOMAPRESS_WASM_STDINT_H

typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef short              int16_t;
typedef unsigned short     uint16_t;
typedef int                int32_t;
typedef unsigned int       uint32_t;
#ifdef __INT64_TYPE__
typedef __INT64_TYPE__     int64_t;
typedef __UINT64_TYPE__    uint64_t;
#else
typedef long long          int64_t;
typedef unsigned long long uint64_t;
#endif
typedef int64_t            intmax_t;
typedef uint64_t           uintmax_t;
#ifdef __UINTPTR_TYPE__
typedef __UINTPTR_TYPE__   uintptr_t;
typedef __INTPTR_TYPE__    intptr_t;
#else
typedef unsigned long      uintptr_t;
typedef long               intptr_t;
#endif

#ifndef INT8_MIN
#define INT8_MIN (-128)
#endif
#ifndef INT8_MAX
#define INT8_MAX 127
#endif
#ifndef UINT8_MAX
#define UINT8_MAX 255u
#endif
#ifndef INT16_MIN
#define INT16_MIN (-32767 - 1)
#endif
#ifndef INT16_MAX
#define INT16_MAX 32767
#endif
#ifndef UINT16_MAX
#define UINT16_MAX 65535u
#endif
#ifndef INT32_MIN
#define INT32_MIN (-2147483647 - 1)
#endif
#ifndef INT32_MAX
#define INT32_MAX 2147483647
#endif
#ifndef UINT32_MAX
#define UINT32_MAX 4294967295u
#endif
#ifndef INT64_MIN
#define INT64_MIN (-9223372036854775807LL - 1)
#endif
#ifndef INT64_MAX
#define INT64_MAX 9223372036854775807LL
#endif
#ifndef UINT64_MAX
#define UINT64_MAX 18446744073709551615ULL
#endif
#ifndef INTMAX_MIN
#define INTMAX_MIN INT64_MIN
#endif
#ifndef INTMAX_MAX
#define INTMAX_MAX INT64_MAX
#endif
#ifndef UINTMAX_MAX
#define UINTMAX_MAX UINT64_MAX
#endif
#ifndef INTPTR_MIN
#ifdef __INTPTR_MAX__
#define INTPTR_MIN (-__INTPTR_MAX__ - 1)
#elif defined(__wasm__) || defined(__wasm32__)
#define INTPTR_MIN (-2147483647L - 1)
#else
#define INTPTR_MIN (-9223372036854775807L - 1)
#endif
#endif
#ifndef INTPTR_MAX
#ifdef __INTPTR_MAX__
#define INTPTR_MAX __INTPTR_MAX__
#elif defined(__wasm__) || defined(__wasm32__)
#define INTPTR_MAX 2147483647L
#else
#define INTPTR_MAX 9223372036854775807L
#endif
#endif
#ifndef UINTPTR_MAX
#ifdef __UINTPTR_MAX__
#define UINTPTR_MAX __UINTPTR_MAX__
#elif defined(__wasm__) || defined(__wasm32__)
#define UINTPTR_MAX 4294967295UL
#else
#define UINTPTR_MAX 18446744073709551615UL
#endif
#endif
#ifndef SIZE_MAX
#ifdef __SIZE_MAX__
#define SIZE_MAX __SIZE_MAX__
#elif defined(__wasm__) || defined(__wasm32__)
#define SIZE_MAX 4294967295u
#else
#define SIZE_MAX 18446744073709551615ULL
#endif
#endif

#endif
