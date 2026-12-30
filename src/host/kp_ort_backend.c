/*
 * Komapress Native ONNX Runtime Backend (Portable Fast-120 C API).
 *
 * Cross-platform neural inference backend (`libkomapress_ort.so` / `.dylib`)
 * powered by Microsoft ONNX Runtime's C API (`onnxruntime_c_api.h`):
 *   - Consumes Fast-120 protobuf-trimmed RTMDet-Ins-960 weights in memory
 *     (`CreateSessionFromArray`), emitting 120x120 mask logits directly (`mask_stride=8`).
 *   - Execution provider priority on `AUTO`: CoreML (Apple Silicon ANE/Metal) ->
 *     CUDA (NVIDIA GPU) -> CPU (AVX2 / ARM64 NEON everywhere).
 *   - Exports the same C ABI contract as `kp_ov_backend.cpp` (`kp_ort_create_mem`,
 *     `kp_ort_create`, `kp_ort_infer_one`, `kp_ort_infer_pair`, `kp_ort_destroy`).
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <onnxruntime_c_api.h>

#include "komapress.h"

#if defined(ORT_API_VERSION) && (ORT_API_VERSION > 16)
#define KP_ORT_REQ_API_VERSION 16u
#elif defined(ORT_API_VERSION)
#define KP_ORT_REQ_API_VERSION ((uint32_t)ORT_API_VERSION)
#else
#define KP_ORT_REQ_API_VERSION 16u
#endif

typedef struct {
    const OrtApi *api;
    OrtEnv *env;
    OrtSession *session;
    OrtMemoryInfo *mem_info;
    char *input_name;
    char *output_names[3];
    int mask_stride;
    char device_label[64];
    pthread_mutex_t run_mu;
} kp_ort_handle_t;

static void kp_ort_release_status(const OrtApi *api, OrtStatus *st) {
    if (st && api) api->ReleaseStatus(st);
}

static char *kp_ort_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *d = (char *)malloc(n + 1u);
    if (!d) return NULL;
    memcpy(d, s, n + 1u);
    return d;
}

static int kp_ort_has_provider(char *const *provs, int n_provs, const char *name) {
    if (!provs || n_provs <= 0 || !name) return 0;
    for (int i = 0; i < n_provs; i++) {
        if (provs[i] && strcmp(provs[i], name) == 0) return 1;
    }
    return 0;
}

static void kp_ort_handle_free(kp_ort_handle_t *h) {
    if (!h) return;
    if (h->api) {
        if (h->mem_info) h->api->ReleaseMemoryInfo(h->mem_info);
        if (h->session) h->api->ReleaseSession(h->session);
        if (h->env) h->api->ReleaseEnv(h->env);
    }
    free(h->input_name);
    for (int i = 0; i < 3; i++) free(h->output_names[i]);
    pthread_mutex_destroy(&h->run_mu);
    free(h);
}

static int kp_ort_try_create_session(
    const OrtApi *api,
    OrtEnv *env,
    const uint8_t *model_bytes,
    size_t model_len,
    const char *ep_name,
    int threads,
    OrtSession **out_session
) {
    *out_session = NULL;
    OrtSessionOptions *opts = NULL;
    OrtStatus *st = api->CreateSessionOptions(&opts);
    if (st || !opts) { kp_ort_release_status(api, st); return -1; }

    int n_thr = (threads > 0) ? ((threads > 16) ? 16 : threads) : 4;
    st = api->SetIntraOpNumThreads(opts, n_thr);
    if (st) { kp_ort_release_status(api, st); api->ReleaseSessionOptions(opts); return -1; }
    st = api->SetInterOpNumThreads(opts, 1);
    if (st) { kp_ort_release_status(api, st); api->ReleaseSessionOptions(opts); return -1; }
    st = api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
    if (st) { kp_ort_release_status(api, st); api->ReleaseSessionOptions(opts); return -1; }

    if (ep_name && strcmp(ep_name, "CPU") != 0) {
        st = api->SessionOptionsAppendExecutionProvider(opts, ep_name, NULL, NULL, 0u);
        if (st) {
            kp_ort_release_status(api, st);
            api->ReleaseSessionOptions(opts);
            return -1;
        }
    }

    OrtSession *sess = NULL;
    st = api->CreateSessionFromArray(env, model_bytes, model_len, opts, &sess);
    api->ReleaseSessionOptions(opts);
    if (st || !sess) {
        kp_ort_release_status(api, st);
        return -1;
    }
    *out_session = sess;
    return 0;
}

static int kp_ort_extract_outputs(
    const OrtApi *api,
    OrtValue *outs[3],
    int mask_stride,
    kp_rtmdet_raw_t *out
) {
    memset(out, 0, sizeof(*out));
    OrtTensorTypeAndShapeInfo *d_info = NULL;
    OrtTensorTypeAndShapeInfo *l_info = NULL;
    OrtTensorTypeAndShapeInfo *m_info = NULL;
    int rc = -1;

    if (!outs[0] || !outs[1] || !outs[2]) goto done;

    OrtStatus *st = api->GetTensorTypeAndShape(outs[0], &d_info);
    if (st || !d_info) { kp_ort_release_status(api, st); goto done; }
    st = api->GetTensorTypeAndShape(outs[1], &l_info);
    if (st || !l_info) { kp_ort_release_status(api, st); goto done; }
    st = api->GetTensorTypeAndShape(outs[2], &m_info);
    if (st || !m_info) { kp_ort_release_status(api, st); goto done; }

    ONNXTensorElementDataType d_ty = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    ONNXTensorElementDataType l_ty = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    ONNXTensorElementDataType m_ty = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
    if ((st = api->GetTensorElementType(d_info, &d_ty)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetTensorElementType(l_info, &l_ty)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetTensorElementType(m_info, &m_ty)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if (d_ty != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || m_ty != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) goto done;
    if (l_ty != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 && l_ty != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) goto done;

    size_t d_rank = 0u, l_rank = 0u, m_rank = 0u;
    if ((st = api->GetDimensionsCount(d_info, &d_rank)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetDimensionsCount(l_info, &l_rank)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetDimensionsCount(m_info, &m_rank)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if (d_rank < 3u || d_rank > 8u || l_rank < 2u || l_rank > 8u || m_rank < 4u || m_rank > 8u) goto done;

    int64_t d_sh[8] = {0}, l_sh[8] = {0}, m_sh[8] = {0};
    if ((st = api->GetDimensions(d_info, d_sh, d_rank)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetDimensions(l_info, l_sh, l_rank)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetDimensions(m_info, m_sh, m_rank)) != NULL) { kp_ort_release_status(api, st); goto done; }

    if (d_sh[1] < 0 || d_sh[1] > 4096 || d_sh[2] < 5) goto done;
    if (l_sh[1] < d_sh[1] || m_sh[1] < d_sh[1]) goto done;
    int64_t mh = m_sh[m_rank - 2u];
    int64_t mw = m_sh[m_rank - 1u];
    if (mh <= 0 || mh > 4096 || mh != mw) goto done;

    int n_dets = (int)d_sh[1];
    int mask_dim = (int)mw;
    size_t d_stride = (size_t)d_sh[2];
    size_t d_cnt = (size_t)n_dets * 5u;
    size_t d_src_need = (size_t)n_dets * d_stride;
    size_t m_plane = (size_t)mask_dim * (size_t)mask_dim;
    size_t m_cnt = (size_t)n_dets * m_plane;

    size_t d_elems = 0u, l_elems = 0u, m_elems = 0u;
    if ((st = api->GetTensorShapeElementCount(d_info, &d_elems)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetTensorShapeElementCount(l_info, &l_elems)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetTensorShapeElementCount(m_info, &m_elems)) != NULL) { kp_ort_release_status(api, st); goto done; }
    if (d_elems < d_src_need || l_elems < (size_t)n_dets || m_elems < m_cnt) goto done;

    out->n_dets = n_dets;
    out->mask_dim = mask_dim;
    out->mask_stride = mask_stride;
    if (n_dets == 0) {
        rc = 0;
        goto done;
    }

    void *d_ptr = NULL, *l_ptr = NULL, *m_ptr = NULL;
    if ((st = api->GetTensorMutableData(outs[0], &d_ptr)) != NULL || !d_ptr) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetTensorMutableData(outs[1], &l_ptr)) != NULL || !l_ptr) { kp_ort_release_status(api, st); goto done; }
    if ((st = api->GetTensorMutableData(outs[2], &m_ptr)) != NULL || !m_ptr) { kp_ort_release_status(api, st); goto done; }

    out->dets = (float *)malloc(d_cnt * sizeof(float));
    out->labels = (int64_t *)malloc((size_t)n_dets * sizeof(int64_t));
    out->masks = (float *)malloc(m_cnt * sizeof(float));
    if (!out->dets || !out->labels || !out->masks) {
        free(out->dets); free(out->labels); free(out->masks);
        memset(out, 0, sizeof(*out));
        goto done;
    }

    const float *src_d = (const float *)d_ptr;
    if (d_stride == 5u) {
        memcpy(out->dets, src_d, d_cnt * sizeof(float));
    } else {
        for (int i = 0; i < n_dets; i++) {
            memcpy(out->dets + (size_t)i * 5u, src_d + (size_t)i * d_stride, 5u * sizeof(float));
        }
    }
    if (l_ty == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) {
        memcpy(out->labels, l_ptr, (size_t)n_dets * sizeof(int64_t));
    } else {
        const int32_t *src_l = (const int32_t *)l_ptr;
        for (int i = 0; i < n_dets; i++) out->labels[i] = (int64_t)src_l[i];
    }
    memcpy(out->masks, m_ptr, m_cnt * sizeof(float));
    rc = 0;

done:
    if (d_info) api->ReleaseTensorTypeAndShapeInfo(d_info);
    if (l_info) api->ReleaseTensorTypeAndShapeInfo(l_info);
    if (m_info) api->ReleaseTensorTypeAndShapeInfo(m_info);
    return rc;
}

KP_API void *kp_ort_create_mem(
    const uint8_t *model_bytes,
    size_t model_len,
    int mask_stride,
    const char *device_pref,
    int threads,
    char *out_dev,
    size_t dev_cap
) {
    if (!model_bytes || model_len < 16u) return NULL;
    const OrtApiBase *base = OrtGetApiBase();
    if (!base) return NULL;
    const OrtApi *api = base->GetApi(KP_ORT_REQ_API_VERSION);
    if (!api) return NULL;

    kp_ort_handle_t *h = (kp_ort_handle_t *)calloc(1u, sizeof(kp_ort_handle_t));
    if (!h) return NULL;
    h->api = api;
    h->mask_stride = (mask_stride > 0) ? mask_stride : 1;
    pthread_mutex_init(&h->run_mu, NULL);

    OrtStatus *st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "komapress", &h->env);
    if (st || !h->env) {
        kp_ort_release_status(api, st);
        kp_ort_handle_free(h);
        return NULL;
    }

    char pref[32] = "AUTO";
    if (device_pref && device_pref[0]) {
        size_t n = strlen(device_pref);
        if (n >= sizeof(pref)) n = sizeof(pref) - 1u;
        for (size_t i = 0; i < n; i++) pref[i] = (char)toupper((unsigned char)device_pref[i]);
        pref[n] = '\0';
    }

    char **provs = NULL;
    int n_provs = 0;
    st = api->GetAvailableProviders(&provs, &n_provs);
    if (st) {
        kp_ort_release_status(api, st);
        provs = NULL;
        n_provs = 0;
    }

    const char *candidates[4] = {NULL, NULL, NULL, NULL};
    int n_cand = 0;
    if (strcmp(pref, "AUTO") == 0) {
        if (kp_ort_has_provider(provs, n_provs, "CoreMLExecutionProvider")) candidates[n_cand++] = "CoreML";
        if (kp_ort_has_provider(provs, n_provs, "CUDAExecutionProvider")) candidates[n_cand++] = "CUDA";
        candidates[n_cand++] = "CPU";
    } else if (strcmp(pref, "COREML") == 0 || strcmp(pref, "NPU") == 0) {
        if (kp_ort_has_provider(provs, n_provs, "CoreMLExecutionProvider")) candidates[n_cand++] = "CoreML";
    } else if (strcmp(pref, "CUDA") == 0 || strcmp(pref, "GPU") == 0 || strncmp(pref, "GPU.", 4) == 0) {
        if (kp_ort_has_provider(provs, n_provs, "CUDAExecutionProvider")) candidates[n_cand++] = "CUDA";
        if (kp_ort_has_provider(provs, n_provs, "CoreMLExecutionProvider")) candidates[n_cand++] = "CoreML";
    } else if (strcmp(pref, "CPU") == 0) {
        candidates[n_cand++] = "CPU";
    }

    if (provs) {
        kp_ort_release_status(api, api->ReleaseAvailableProviders(provs, n_provs));
    }

    const char *chosen = NULL;
    for (int i = 0; i < n_cand; i++) {
        if (kp_ort_try_create_session(api, h->env, model_bytes, model_len, candidates[i], threads, &h->session) == 0) {
            chosen = candidates[i];
            break;
        }
    }
    if (!h->session || !chosen) {
        kp_ort_handle_free(h);
        return NULL;
    }

    st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &h->mem_info);
    if (st || !h->mem_info) {
        kp_ort_release_status(api, st);
        kp_ort_handle_free(h);
        return NULL;
    }

    OrtAllocator *alloc = NULL;
    st = api->GetAllocatorWithDefaultOptions(&alloc);
    if (st || !alloc) {
        kp_ort_release_status(api, st);
        kp_ort_handle_free(h);
        return NULL;
    }

    size_t n_in = 0u, n_out = 0u;
    if ((st = api->SessionGetInputCount(h->session, &n_in)) != NULL || n_in < 1u) {
        kp_ort_release_status(api, st);
        kp_ort_handle_free(h);
        return NULL;
    }
    if ((st = api->SessionGetOutputCount(h->session, &n_out)) != NULL || n_out < 3u) {
        kp_ort_release_status(api, st);
        kp_ort_handle_free(h);
        return NULL;
    }

    char *in_nm = NULL;
    if ((st = api->SessionGetInputName(h->session, 0u, alloc, &in_nm)) != NULL || !in_nm) {
        kp_ort_release_status(api, st);
        kp_ort_handle_free(h);
        return NULL;
    }
    h->input_name = kp_ort_strdup(in_nm);
    kp_ort_release_status(api, api->AllocatorFree(alloc, in_nm));
    if (!h->input_name) {
        kp_ort_handle_free(h);
        return NULL;
    }

    /* Map outputs by canonical names (`dets`, `labels`, `masks`), falling back to positional 0,1,2 */
    char **all_outs = (char **)calloc(n_out, sizeof(char *));
    if (!all_outs) { kp_ort_handle_free(h); return NULL; }
    int ok_names = 1;
    for (size_t i = 0; i < n_out; i++) {
        char *onm = NULL;
        if ((st = api->SessionGetOutputName(h->session, i, alloc, &onm)) != NULL || !onm) {
            kp_ort_release_status(api, st);
            ok_names = 0;
            break;
        }
        all_outs[i] = kp_ort_strdup(onm);
        kp_ort_release_status(api, api->AllocatorFree(alloc, onm));
        if (!all_outs[i]) { ok_names = 0; break; }
    }
    if (!ok_names) {
        for (size_t i = 0; i < n_out; i++) free(all_outs[i]);
        free(all_outs);
        kp_ort_handle_free(h);
        return NULL;
    }

    int idx_d = -1, idx_l = -1, idx_m = -1;
    for (size_t i = 0; i < n_out; i++) {
        if (idx_d < 0 && strstr(all_outs[i], "det") != NULL) idx_d = (int)i;
        else if (idx_l < 0 && strstr(all_outs[i], "label") != NULL) idx_l = (int)i;
        else if (idx_m < 0 && strstr(all_outs[i], "mask") != NULL) idx_m = (int)i;
    }
    if (idx_d < 0 || idx_l < 0 || idx_m < 0) {
        idx_d = 0; idx_l = 1; idx_m = 2;
    }
    h->output_names[0] = all_outs[idx_d]; all_outs[idx_d] = NULL;
    h->output_names[1] = all_outs[idx_l]; all_outs[idx_l] = NULL;
    h->output_names[2] = all_outs[idx_m]; all_outs[idx_m] = NULL;
    for (size_t i = 0; i < n_out; i++) free(all_outs[i]);
    free(all_outs);

    snprintf(h->device_label, sizeof(h->device_label), "ONNXRuntime:%s", chosen);
    if (out_dev && dev_cap > 0u) {
        snprintf(out_dev, dev_cap, "%s", h->device_label);
    }
    return h;
}

KP_API void *kp_ort_create(
    const char *onnx_path,
    const char *device_pref,
    const char *cache_dir,
    int threads,
    char *out_dev,
    size_t dev_cap
) {
    (void)cache_dir;
    if (!onnx_path || !onnx_path[0]) return NULL;
    FILE *fp = fopen(onnx_path, "rb");
    if (!fp) return NULL;
    struct stat st;
    if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0
        || (uint64_t)st.st_size > 512ULL * 1024ULL * 1024ULL) {
        fclose(fp);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(sz);
    if (!buf || fread(buf, 1u, sz, fp) != sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    fclose(fp);
    void *h = kp_ort_create_mem(buf, sz, 1, device_pref, threads, out_dev, dev_cap);
    free(buf);
    return h;
}

KP_API int kp_ort_infer_one(void *handle, const float *t1, kp_rtmdet_raw_t *out1) {
    if (!handle || !t1 || !out1) return -1;
    kp_ort_handle_t *h = (kp_ort_handle_t *)handle;
    const OrtApi *api = h->api;

    int64_t in_shape[4] = { 1, 3, 960, 960 };
    size_t in_bytes = 3u * 960u * 960u * sizeof(float);
    OrtValue *in_val = NULL;
    OrtValue *out_vals[3] = { NULL, NULL, NULL };

    pthread_mutex_lock(&h->run_mu);
    OrtStatus *st = api->CreateTensorWithDataAsOrtValue(
        h->mem_info, (void *)(uintptr_t)t1, in_bytes,
        in_shape, 4u, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &in_val
    );
    if (st || !in_val) {
        kp_ort_release_status(api, st);
        pthread_mutex_unlock(&h->run_mu);
        return -1;
    }

    const char *in_names[1] = { h->input_name };
    const char *out_names[3] = { h->output_names[0], h->output_names[1], h->output_names[2] };
    st = api->Run(h->session, NULL, in_names, (const OrtValue *const *)&in_val, 1u, out_names, 3u, out_vals);
    api->ReleaseValue(in_val);
    if (st) {
        kp_ort_release_status(api, st);
        for (int i = 0; i < 3; i++) if (out_vals[i]) api->ReleaseValue(out_vals[i]);
        pthread_mutex_unlock(&h->run_mu);
        return -1;
    }

    int rc = kp_ort_extract_outputs(api, out_vals, h->mask_stride, out1);
    for (int i = 0; i < 3; i++) if (out_vals[i]) api->ReleaseValue(out_vals[i]);
    pthread_mutex_unlock(&h->run_mu);
    return rc;
}

KP_API int kp_ort_infer_pair(
    void *handle,
    const float *t1,
    const float *t2,
    kp_rtmdet_raw_t *out1,
    kp_rtmdet_raw_t *out2
) {
    if (!handle || !t1 || !t2 || !out1 || !out2) return -1;
    memset(out1, 0, sizeof(*out1));
    memset(out2, 0, sizeof(*out2));
    if (kp_ort_infer_one(handle, t1, out1) != 0) return -1;
    if (kp_ort_infer_one(handle, t2, out2) != 0) {
        free(out1->dets); free(out1->labels); free(out1->masks);
        memset(out1, 0, sizeof(*out1));
        return -1;
    }
    return 0;
}

KP_API void kp_ort_destroy(void *handle) {
    kp_ort_handle_free((kp_ort_handle_t *)handle);
}
