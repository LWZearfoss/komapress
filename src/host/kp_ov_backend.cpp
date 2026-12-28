/*
 * Komapress Native OpenVINO Backend (Fast-120 Static/Dynamic IR Split).
 *
 * Splits Apache-2.0 RTMDet-Ins-960 ONNX graphs at the static/dynamic NMS frontier:
 *   - Static subgraph ([1,3,960,960] -> pre-NMS tensors) compiles onto Intel NPU
 *     (with NPU_TURBO + persistent CACHE_DIR blob caching) -> Intel iGPU -> CPU.
 *   - Dynamic NMS tail runs on CPU and outputs raw 120x120 mask logits directly from
 *     `/Reshape_33`, avoiding ~368 MB/pass of wasted 8x upsampling before thresholding.
 *   - Pipelined `kp_ov_infer_pair` overlaps NPU pass #2 (`start_async`) with CPU tail #1.
 */
#include <algorithm>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <openvino/op/parameter.hpp>
#include <openvino/openvino.hpp>

#include "komapress.h"

namespace {

struct SplitGraph {
    std::shared_ptr<ov::Model> static_m;
    std::shared_ptr<ov::Model> dyn_m;
    int mask_stride = 1;
};

struct PairKeyHash {
    size_t operator()(const std::pair<std::string, size_t> &p) const noexcept {
        return std::hash<std::string>{}(p.first) ^ (std::hash<size_t>{}(p.second) << 1);
    }
};

static bool split_rtmdet_fast120(const std::shared_ptr<ov::Model> &orig_model, SplitGraph &out) {
    /* Clone before any graph mutation so a failed split NEVER corrupts the caller's fallback model! */
    auto model = orig_model->clone();
    int mask_stride = 1;
    std::unordered_map<std::string, std::shared_ptr<ov::Node>> ops_map;
    for (const auto &op : model->get_ordered_ops()) {
        ops_map[op->get_friendly_name()] = op;
    }

    auto it_r33 = ops_map.find("/Reshape_33");
    auto it_res = ops_map.find("/Resize");
    if (it_r33 != ops_map.end() && it_res != ops_map.end()) {
        ov::ResultVector new_res;
        for (const auto &r : model->get_results()) {
            if (r->get_friendly_name().find("masks") != std::string::npos) {
                r->input(0).replace_source_output(it_r33->second->output(0));
                mask_stride = 8;
            }
            new_res.push_back(r);
        }
        model = std::make_shared<ov::Model>(new_res, model->get_parameters(), "rtmdet_120_logits");
    }

    std::unordered_set<std::string> dep_inp;
    for (const auto &p : model->get_parameters()) dep_inp.insert(p->get_friendly_name());
    std::unordered_set<std::string> dyn_ops;

    for (const auto &op : model->get_ordered_ops()) {
        std::string name = op->get_friendly_name();
        for (const auto &ip : op->inputs()) {
            if (dep_inp.count(ip.get_source_output().get_node()->get_friendly_name())) {
                dep_inp.insert(name);
                break;
            }
        }
        bool is_d = false;
        for (const auto &o : op->outputs()) {
            if (o.get_partial_shape().is_dynamic()) { is_d = true; break; }
        }
        if (!is_d) {
            for (const auto &ip : op->inputs()) {
                if (dyn_ops.count(ip.get_source_output().get_node()->get_friendly_name())) {
                    is_d = true;
                    break;
                }
            }
        }
        if (is_d) dyn_ops.insert(name);
    }
    if (dyn_ops.empty()) return false;

    std::vector<std::pair<std::string, size_t>> frontier_keys;
    std::unordered_map<std::pair<std::string, size_t>, size_t, PairKeyHash> seen;
    for (const auto &op : model->get_ordered_ops()) {
        if (!dyn_ops.count(op->get_friendly_name())) continue;
        for (const auto &ip : op->inputs()) {
            auto src = ip.get_source_output();
            std::string sname = src.get_node()->get_friendly_name();
            if (!dyn_ops.count(sname) && dep_inp.count(sname)) {
                auto key = std::make_pair(sname, src.get_index());
                if (!seen.count(key)) {
                    seen[key] = frontier_keys.size();
                    frontier_keys.push_back(key);
                }
            }
        }
    }
    if (frontier_keys.empty()) return false;

    auto m_clone = model->clone();
    std::unordered_map<std::string, std::shared_ptr<ov::Node>> cmap;
    for (const auto &op : m_clone->get_ordered_ops()) cmap[op->get_friendly_name()] = op;

    ov::OutputVector frontier_outs;
    frontier_outs.reserve(frontier_keys.size());
    for (const auto &k : frontier_keys) {
        auto cit = cmap.find(k.first);
        if (cit == cmap.end() || k.second >= cit->second->get_output_size()) return false;
        frontier_outs.push_back(cit->second->output(k.second));
    }
    out.static_m = std::make_shared<ov::Model>(frontier_outs, m_clone->get_parameters(), "rtmdet_static");

    ov::ParameterVector tail_params;
    tail_params.reserve(frontier_outs.size());
    for (size_t i = 0; i < frontier_outs.size(); i++) {
        auto p = std::make_shared<ov::op::v0::Parameter>(
            frontier_outs[i].get_element_type(), frontier_outs[i].get_partial_shape()
        );
        p->set_friendly_name("bridge_" + std::to_string(i));
        tail_params.push_back(p);
    }

    for (const auto &op : model->get_ordered_ops()) {
        if (!dyn_ops.count(op->get_friendly_name())) continue;
        for (size_t i = 0; i < op->get_input_size(); i++) {
            auto src = op->input(i).get_source_output();
            auto key = std::make_pair(src.get_node()->get_friendly_name(), src.get_index());
            auto it = seen.find(key);
            if (it != seen.end()) {
                op->input(i).replace_source_output(tail_params[it->second]->output(0));
            }
        }
    }
    out.dyn_m = std::make_shared<ov::Model>(model->get_results(), tail_params, "rtmdet_dynamic_tail");
    out.mask_stride = mask_stride;
    return true;
}

static int extract_ov_outputs(
    ov::InferRequest &req, int mask_stride, kp_rtmdet_raw_t *out
) {
    memset(out, 0, sizeof(*out));
    try {
        ov::Tensor t_dets = req.get_output_tensor(0);
        ov::Tensor t_lbls = req.get_output_tensor(1);
        ov::Tensor t_msks = req.get_output_tensor(2);

        auto d_sh = t_dets.get_shape();
        auto l_sh = t_lbls.get_shape();
        auto m_sh = t_msks.get_shape();
        if (d_sh.size() < 3 || l_sh.size() < 2 || m_sh.size() < 4) return -1;
        if (d_sh[2] < 5u) return -1;
        if (d_sh[1] > 4096u || m_sh[m_sh.size() - 1] == 0u || m_sh[m_sh.size() - 1] > 4096u) return -1;
        if (m_sh[m_sh.size() - 2] != m_sh[m_sh.size() - 1]) return -1;
        if (m_sh[1] < d_sh[1] || l_sh[1] < d_sh[1]) return -1;

        int n_dets = static_cast<int>(d_sh[1]);
        int mask_dim = static_cast<int>(m_sh[m_sh.size() - 1]);
        if (n_dets < 0 || mask_dim <= 0) return -1;
        if (t_dets.get_element_type() != ov::element::f32 || t_msks.get_element_type() != ov::element::f32) {
            return -1;
        }

        size_t d_stride = static_cast<size_t>(d_sh[2]);
        size_t d_cnt = static_cast<size_t>(n_dets) * 5u;
        size_t d_src_need = static_cast<size_t>(n_dets) * d_stride;
        size_t m_plane = static_cast<size_t>(mask_dim) * static_cast<size_t>(mask_dim);
        size_t m_cnt = static_cast<size_t>(n_dets) * m_plane;
        if (t_dets.get_size() < d_src_need || t_lbls.get_size() < static_cast<size_t>(n_dets)
            || t_msks.get_size() < m_cnt) {
            return -1;
        }

        out->n_dets = n_dets;
        out->mask_dim = mask_dim;
        out->mask_stride = mask_stride;
        if (n_dets == 0) return 0;

        out->dets = static_cast<float *>(std::malloc(d_cnt * sizeof(float)));
        out->labels = static_cast<int64_t *>(std::malloc(static_cast<size_t>(n_dets) * sizeof(int64_t)));
        out->masks = static_cast<float *>(std::malloc(m_cnt * sizeof(float)));
        if (!out->dets || !out->labels || !out->masks) {
            std::free(out->dets); std::free(out->labels); std::free(out->masks);
            memset(out, 0, sizeof(*out));
            return -1;
        }

        const float *src_d = t_dets.data<float>();
        if (d_stride == 5u) {
            std::memcpy(out->dets, src_d, d_cnt * sizeof(float));
        } else {
            for (int i = 0; i < n_dets; i++) {
                std::memcpy(out->dets + static_cast<size_t>(i) * 5u,
                            src_d + static_cast<size_t>(i) * d_stride, 5u * sizeof(float));
            }
        }
        if (t_lbls.get_element_type() == ov::element::i64) {
            std::memcpy(out->labels, t_lbls.data<int64_t>(), static_cast<size_t>(n_dets) * sizeof(int64_t));
        } else if (t_lbls.get_element_type() == ov::element::i32) {
            const int32_t *src = t_lbls.data<int32_t>();
            for (int i = 0; i < n_dets; i++) out->labels[i] = static_cast<int64_t>(src[i]);
        } else {
            std::free(out->dets); std::free(out->labels); std::free(out->masks);
            memset(out, 0, sizeof(*out));
            return -1;
        }
        std::memcpy(out->masks, t_msks.data<float>(), m_cnt * sizeof(float));
        return 0;
    } catch (...) {
        std::free(out->dets); std::free(out->labels); std::free(out->masks);
        memset(out, 0, sizeof(*out));
        return -1;
    }
}

struct ReqSlot {
    ov::InferRequest req_s;
    ov::InferRequest req_d;
};

struct KpOvHandle {
    ov::Core core;
    ov::CompiledModel cm_static;
    ov::CompiledModel cm_tail;
    bool has_split = false;
    int mask_stride = 1;
    std::string device_label;
    std::mutex pool_mu;
    std::condition_variable pool_cv;
    std::vector<std::unique_ptr<ReqSlot>> free_slots;
};

struct SlotLease {
    KpOvHandle *h;
    std::unique_ptr<ReqSlot> slot;
    explicit SlotLease(KpOvHandle *handle) : h(handle) {
        std::unique_lock<std::mutex> lk(h->pool_mu);
        h->pool_cv.wait(lk, [&]() { return !h->free_slots.empty(); });
        slot = std::move(h->free_slots.back());
        h->free_slots.pop_back();
    }
    ~SlotLease() {
        if (slot) {
            std::lock_guard<std::mutex> lk(h->pool_mu);
            h->free_slots.push_back(std::move(slot));
            h->pool_cv.notify_one();
        }
    }
};

} // namespace

extern "C" {

void *kp_ov_create(
    const char *onnx_path,
    const char *device_pref,
    const char *cache_dir,
    int threads,
    char *out_dev,
    size_t dev_cap
) {
    if (!onnx_path || !onnx_path[0]) return nullptr;
    try {
        auto h = std::make_unique<KpOvHandle>();
        if (cache_dir && cache_dir[0]) {
            std::error_code ec;
            std::filesystem::create_directories(cache_dir, ec);
            if (!ec) h->core.set_property(ov::cache_dir(cache_dir));
        }
        std::string pref = (device_pref && device_pref[0]) ? std::string(device_pref) : "AUTO";
        for (char &c : pref) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));

        std::vector<std::string> targets;
        if (pref == "AUTO") {
            auto devs = h->core.get_available_devices();
            bool has_npu = false, has_gpu = false;
            for (const auto &d : devs) {
                if (d == "NPU") has_npu = true;
                else if (d == "GPU" || d.rfind("GPU.", 0) == 0) has_gpu = true;
            }
            if (has_npu) targets.push_back("NPU");
            if (has_gpu) targets.push_back("GPU");
            targets.push_back("CPU");
        } else {
            targets.push_back(pref);
        }

        auto model = h->core.read_model(onnx_path);
        SplitGraph sp;
        bool did_split = split_rtmdet_fast120(model, sp);

        bool compiled = false;
        std::string chosen = "CPU";
        for (const auto &target : targets) {
            try {
                ov::AnyMap cfg;
                if (target == "NPU") {
                    cfg["NPU_TURBO"] = "YES";
                } else if (target == "GPU") {
                    cfg[ov::hint::inference_precision.name()] = ov::element::f16;
                    cfg[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::THROUGHPUT;
                } else if (target == "CPU") {
                    cfg[ov::hint::inference_precision.name()] = ov::element::f32;
                    cfg[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::THROUGHPUT;
                    cfg[ov::inference_num_threads.name()] = (threads > 2) ? threads : 2;
                }
                if (did_split) {
                    h->cm_static = h->core.compile_model(sp.static_m, target, cfg);
                    ov::AnyMap cpu_cfg;
                    cpu_cfg[ov::hint::inference_precision.name()] = ov::element::f32;
                    h->cm_tail = h->core.compile_model(sp.dyn_m, "CPU", cpu_cfg);
                    h->has_split = true;
                    h->mask_stride = sp.mask_stride;
                } else {
                    h->cm_static = h->core.compile_model(model, target, cfg);
                    h->has_split = false;
                    h->mask_stride = 1;
                }
                size_t pool_n = (target == "NPU") ? 1u : static_cast<size_t>(std::clamp(threads, 1, 4));
                h->free_slots.clear();
                h->free_slots.reserve(pool_n);
                for (size_t i = 0; i < pool_n; i++) {
                    auto s = std::make_unique<ReqSlot>();
                    s->req_s = h->cm_static.create_infer_request();
                    if (h->has_split) s->req_d = h->cm_tail.create_infer_request();
                    h->free_slots.push_back(std::move(s));
                }
                chosen = target;
                compiled = true;
                break;
            } catch (...) {
                continue;
            }
        }
        if (!compiled) return nullptr;

        h->device_label = "OpenVINO:" + chosen;
        if (out_dev && dev_cap > 0) {
            std::snprintf(out_dev, dev_cap, "%s", h->device_label.c_str());
        }
        return h.release();
    } catch (...) {
        return nullptr;
    }
}

int kp_ov_infer_one(void *handle, const float *t1, kp_rtmdet_raw_t *out1) {
    if (!handle || !t1 || !out1) return -1;
    auto *h = static_cast<KpOvHandle *>(handle);
    try {
        SlotLease lease(h);
        ov::Tensor in_t(ov::element::f32, {1, 3, 960, 960}, const_cast<float *>(t1));
        lease.slot->req_s.set_input_tensor(0, in_t);
        lease.slot->req_s.infer();
        if (!h->has_split) {
            return extract_ov_outputs(lease.slot->req_s, h->mask_stride, out1);
        }
        size_t n_br = h->cm_static.outputs().size();
        for (size_t i = 0; i < n_br; i++) {
            lease.slot->req_d.set_input_tensor(i, lease.slot->req_s.get_output_tensor(i));
        }
        lease.slot->req_d.infer();
        return extract_ov_outputs(lease.slot->req_d, h->mask_stride, out1);
    } catch (...) {
        return -1;
    }
}

int kp_ov_infer_pair(
    void *handle,
    const float *t1,
    const float *t2,
    kp_rtmdet_raw_t *out1,
    kp_rtmdet_raw_t *out2
) {
    if (!handle || !t1 || !t2 || !out1 || !out2) return -1;
    memset(out1, 0, sizeof(*out1));
    memset(out2, 0, sizeof(*out2));
    auto *h = static_cast<KpOvHandle *>(handle);
    if (!h->has_split) {
        if (kp_ov_infer_one(handle, t1, out1) != 0) return -1;
        if (kp_ov_infer_one(handle, t2, out2) != 0) {
            std::free(out1->dets); std::free(out1->labels); std::free(out1->masks);
            memset(out1, 0, sizeof(*out1));
            return -1;
        }
        return 0;
    }
    try {
        SlotLease lease(h);
        ov::Tensor in1(ov::element::f32, {1, 3, 960, 960}, const_cast<float *>(t1));
        lease.slot->req_s.set_input_tensor(0, in1);
        lease.slot->req_s.infer();

        size_t n_br = h->cm_static.outputs().size();
        std::vector<ov::Tensor> br1;
        br1.reserve(n_br);
        for (size_t i = 0; i < n_br; i++) {
            ov::Tensor src = lease.slot->req_s.get_output_tensor(i);
            ov::Tensor dst(src.get_element_type(), src.get_shape());
            src.copy_to(dst);
            br1.push_back(std::move(dst));
        }

        /* Overlap NPU/GPU static pass #2 with CPU dynamic tail #1 (exception-safe wait)! */
        ov::Tensor in2(ov::element::f32, {1, 3, 960, 960}, const_cast<float *>(t2));
        lease.slot->req_s.set_input_tensor(0, in2);
        lease.slot->req_s.start_async();
        int rc1 = -1;
        try {
            for (size_t i = 0; i < n_br; i++) lease.slot->req_d.set_input_tensor(i, br1[i]);
            lease.slot->req_d.infer();
            rc1 = extract_ov_outputs(lease.slot->req_d, h->mask_stride, out1);
        } catch (...) {
            lease.slot->req_s.wait();
            throw;
        }
        lease.slot->req_s.wait();
        if (rc1 != 0) return -1;

        for (size_t i = 0; i < n_br; i++) {
            lease.slot->req_d.set_input_tensor(i, lease.slot->req_s.get_output_tensor(i));
        }
        lease.slot->req_d.infer();
        if (extract_ov_outputs(lease.slot->req_d, h->mask_stride, out2) == 0) return 0;
    } catch (...) {
    }
    std::free(out1->dets); std::free(out1->labels); std::free(out1->masks);
    memset(out1, 0, sizeof(*out1));
    std::free(out2->dets); std::free(out2->labels); std::free(out2->masks);
    memset(out2, 0, sizeof(*out2));
    return -1;
}

void kp_ov_destroy(void *handle) {
    delete static_cast<KpOvHandle *>(handle);
}

} // extern "C"
