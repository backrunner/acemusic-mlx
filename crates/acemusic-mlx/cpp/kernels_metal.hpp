#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mlx/mlx.h"

namespace acemusic {

namespace mx = mlx::core;

// ---- Common Compiled Elementwise & Fusion Primitives -----------------------

inline mx::array silu(const mx::array& x) {
    return mx::multiply(x, mx::sigmoid(x));
}

inline mx::array swiglu_fused(const mx::array& gate, const mx::array& up) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        auto g = mx::multiply(in[0], mx::sigmoid(in[0]));
        return std::vector<mx::array>{mx::multiply(g, in[1])};
    }, true);
    return fn({gate, up})[0];
}

inline mx::array gated_out_fused(const mx::array& out, const mx::array& gate) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        return std::vector<mx::array>{mx::multiply(in[0], mx::sigmoid(in[1]))};
    }, true);
    return fn({out, gate})[0];
}

inline mx::array compute_g_fused(const mx::array& a_log, const mx::array& a, const mx::array& dt_bias) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        auto sum = mx::add(mx::astype(in[1], mx::float32), mx::astype(in[2], mx::float32));
        auto sp = mx::logaddexp(sum, mx::array(0.0f, mx::float32));
        auto g = mx::exp(mx::multiply(mx::negative(mx::exp(mx::astype(in[0], mx::float32))), sp));
        return std::vector<mx::array>{g};
    }, true);
    return fn({a_log, a, dt_bias})[0];
}

inline mx::array gdn_conv_s1_fused(const mx::array& conv_input, const mx::array& w_s1) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        auto acc = mx::sum(mx::multiply(in[0], in[1]), 1, true);
        return std::vector<mx::array>{mx::multiply(acc, mx::sigmoid(acc))};
    }, false);
    return fn({conv_input, w_s1})[0];
}

inline std::pair<mx::array, mx::array> gdn_qk_norm_fused(const mx::array& q, const mx::array& k) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        constexpr float inv_scale = 0.08838834764831845f; // 128^-0.5
        constexpr float inv_scale_sq = 1.0f / 128.0f;
        constexpr float rms_eps = 1e-6f * inv_scale_sq;
        auto qn = mx::multiply(mx::array(inv_scale_sq, in[0].dtype()),
                               mx::fast::rms_norm(in[0], std::nullopt, rms_eps));
        auto kn = mx::multiply(mx::array(inv_scale, in[1].dtype()),
                               mx::fast::rms_norm(in[1], std::nullopt, rms_eps));
        return std::vector<mx::array>{qn, kn};
    }, true);
    auto r = fn({q, k});
    return {r[0], r[1]};
}

inline mx::array fp32_rms_norm(const mx::array& x, const mx::array& w, float eps = 1e-6f) {
    static auto fn_1e6 = mx::compile([](const std::vector<mx::array>& in) {
        auto y = mx::fast::rms_norm(mx::astype(in[0], mx::float32), in[1], 1e-6f);
        return std::vector<mx::array>{mx::astype(y, in[0].dtype())};
    }, true);
    if (std::abs(eps - 1e-6f) < 1e-9f) {
        return fn_1e6({x, w})[0];
    }
    auto y = mx::fast::rms_norm(mx::astype(x, mx::float32), w, eps);
    return mx::astype(y, x.dtype());
}

inline mx::array rms_norm_gated_precise(const mx::array& x, const mx::array& w, const mx::array& gate) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) {
        auto xn = mx::fast::rms_norm(in[0], in[1], 1e-6f);
        auto gf = mx::astype(in[2], mx::float32);
        auto g = mx::multiply(gf, mx::sigmoid(gf));
        return std::vector<mx::array>{mx::astype(mx::multiply(g, mx::astype(xn, mx::float32)), in[0].dtype())};
    }, true);
    return fn({x, w, gate})[0];
}

// ---- LinearWeight & Load-Time Fusion ---------------------------------------

struct LinearWeight {
    bool quantized = false;
    mx::array weight{0.0f};
    std::optional<mx::array> scales;
    std::optional<mx::array> biases;
    std::optional<mx::array> bias;
    int group_size = 64;
    int bits = 4;

    mx::array forward(const mx::array& x) const {
        mx::array y = quantized
            ? mx::quantized_matmul(x, weight, *scales, biases, true, group_size, bits, "affine")
            : mx::matmul(x, mx::swapaxes(weight, -1, -2));
        if (bias.has_value()) {
            y = mx::add(y, *bias);
        }
        return y;
    }

    void collect_eval(std::vector<mx::array>& out) const {
        out.push_back(weight);
        if (scales.has_value()) out.push_back(*scales);
        if (biases.has_value()) out.push_back(*biases);
        if (bias.has_value()) out.push_back(*bias);
    }
};

inline const mx::array& must_get(const std::unordered_map<std::string, mx::array>& map, const std::string& key) {
    auto it = map.find(key);
    if (it == map.end()) {
        throw std::runtime_error("Missing tensor weight: " + key);
    }
    return it->second;
}

inline LinearWeight load_linear(
    const std::unordered_map<std::string, mx::array>& map,
    const std::string& prefix,
    int quantize_bits_if_dense = 0) {
    LinearWeight lw;
    lw.weight = must_get(map, prefix + ".weight");
    auto it_s = map.find(prefix + ".scales");
    if (it_s != map.end()) {
        lw.quantized = true;
        lw.scales = it_s->second;
        auto it_b = map.find(prefix + ".biases");
        if (it_b != map.end()) lw.biases = it_b->second;
        lw.group_size = 64;
        int num_groups = lw.scales->shape(-1);
        int packed_in = lw.weight.shape(-1);
        int in_dim = num_groups * lw.group_size;
        lw.bits = (packed_in * 32) / in_dim;
    } else if (quantize_bits_if_dense == 4 || quantize_bits_if_dense == 8) {
        if (lw.weight.ndim() == 2 && (lw.weight.shape(-1) % 64 == 0)) {
            auto qres = mx::quantize(lw.weight, 64, quantize_bits_if_dense, "affine");
            lw.quantized = true;
            lw.weight = qres[0];
            lw.scales = qres[1];
            lw.biases = qres[2];
            lw.group_size = 64;
            lw.bits = quantize_bits_if_dense;
        }
    }
    auto it_bias = map.find(prefix + ".bias");
    if (it_bias != map.end()) {
        lw.bias = it_bias->second;
    }
    return lw;
}

inline LinearWeight fuse_linears(const std::vector<LinearWeight>& parts) {
    LinearWeight out;
    out.quantized = parts[0].quantized;
    out.group_size = parts[0].group_size;
    out.bits = parts[0].bits;
    std::vector<mx::array> ws;
    ws.reserve(parts.size());
    for (const auto& p : parts) ws.push_back(p.weight);
    out.weight = mx::concatenate(ws, 0);
    if (out.quantized) {
        std::vector<mx::array> ss;
        ss.reserve(parts.size());
        for (const auto& p : parts) ss.push_back(*p.scales);
        out.scales = mx::concatenate(ss, 0);
        if (parts[0].biases.has_value()) {
            std::vector<mx::array> bs;
            bs.reserve(parts.size());
            for (const auto& p : parts) bs.push_back(*p.biases);
            out.biases = mx::concatenate(bs, 0);
        }
    }
    if (parts[0].bias.has_value()) {
        std::vector<mx::array> bi;
        bi.reserve(parts.size());
        for (const auto& p : parts) bi.push_back(*p.bias);
        out.bias = mx::concatenate(bi, 0);
    }
    return out;
}

inline LinearWeight slice_linear_rows(const LinearWeight& src, const mx::array& row_indices) {
    LinearWeight out;
    out.quantized = src.quantized;
    out.group_size = src.group_size;
    out.bits = src.bits;
    out.weight = mx::contiguous(mx::take(src.weight, row_indices, 0));
    if (src.quantized) {
        out.scales = mx::contiguous(mx::take(*src.scales, row_indices, 0));
        if (src.biases.has_value()) {
            out.biases = mx::contiguous(mx::take(*src.biases, row_indices, 0));
        }
    }
    if (src.bias.has_value()) {
        out.bias = mx::contiguous(mx::take(*src.bias, row_indices, 0));
    }
    return out;
}

inline LinearWeight slice_linear_range(const LinearWeight& src, int start_row, int end_row) {
    LinearWeight out;
    out.quantized = src.quantized;
    out.group_size = src.group_size;
    out.bits = src.bits;
    int w_cols = src.weight.shape(-1);
    auto w_sl = mx::slice(src.weight, {start_row, 0}, {end_row, w_cols});
    out.weight = (start_row == 0 && src.weight.flags().row_contiguous) ? w_sl : mx::contiguous(w_sl);
    if (src.quantized) {
        int s_cols = src.scales->shape(-1);
        auto s_sl = mx::slice(*src.scales, {start_row, 0}, {end_row, s_cols});
        out.scales = (start_row == 0 && src.scales->flags().row_contiguous) ? s_sl : mx::contiguous(s_sl);
        if (src.biases.has_value()) {
            auto b_sl = mx::slice(*src.biases, {start_row, 0}, {end_row, s_cols});
            out.biases = (start_row == 0 && src.biases->flags().row_contiguous) ? b_sl : mx::contiguous(b_sl);
        }
    }
    if (src.bias.has_value()) {
        auto bi_sl = mx::slice(*src.bias, {start_row}, {end_row});
        out.bias = (start_row == 0 && src.bias->flags().row_contiguous) ? bi_sl : mx::contiguous(bi_sl);
    }
    return out;
}

inline void erase_linear_keys(std::unordered_map<std::string, mx::array>& map, const std::string& prefix) {
    map.erase(prefix + ".weight");
    map.erase(prefix + ".scales");
    map.erase(prefix + ".biases");
    map.erase(prefix + ".bias");
}

struct QuantizedEmbedding {
    bool quantized = false;
    mx::array weight{0.0f};
    std::optional<mx::array> scales;
    std::optional<mx::array> biases;
    int group_size = 64;
    int bits = 4;

    mx::array lookup(const mx::array& ids) const {
        if (quantized) {
            return mx::dequantize(
                mx::take(weight, ids, 0),
                mx::take(*scales, ids, 0),
                biases.has_value() ? std::make_optional(mx::take(*biases, ids, 0)) : std::nullopt,
                group_size,
                bits,
                "affine");
        }
        return mx::take(weight, ids, 0);
    }

    LinearWeight as_tied_linear() const {
        LinearWeight lw;
        lw.quantized = quantized;
        lw.weight = weight;
        lw.scales = scales;
        lw.biases = biases;
        lw.group_size = group_size;
        lw.bits = bits;
        return lw;
    }

    void collect_eval(std::vector<mx::array>& out) const {
        out.push_back(weight);
        if (scales.has_value()) out.push_back(*scales);
        if (biases.has_value()) out.push_back(*biases);
    }
};

inline QuantizedEmbedding load_embedding(
    const std::unordered_map<std::string, mx::array>& map,
    const std::string& prefix,
    int quantize_bits_if_dense = 0) {
    QuantizedEmbedding emb;
    emb.weight = must_get(map, prefix + ".weight");
    auto it_s = map.find(prefix + ".scales");
    if (it_s != map.end()) {
        emb.quantized = true;
        emb.scales = it_s->second;
        auto it_b = map.find(prefix + ".biases");
        if (it_b != map.end()) emb.biases = it_b->second;
        emb.group_size = 64;
        int num_groups = emb.scales->shape(-1);
        int packed_in = emb.weight.shape(-1);
        int in_dim = num_groups * emb.group_size;
        emb.bits = (packed_in * 32) / in_dim;
    } else if (quantize_bits_if_dense == 4 || quantize_bits_if_dense == 8) {
        auto qres = mx::quantize(emb.weight, 64, quantize_bits_if_dense, "affine");
        emb.quantized = true;
        emb.weight = qres[0];
        emb.scales = qres[1];
        emb.biases = qres[2];
        emb.group_size = 64;
        emb.bits = quantize_bits_if_dense;
    }
    return emb;
}

// ---- Custom Metal Kernels --------------------------------------------------

namespace metal_ops {

inline const std::string& simd_header() {
    static const std::string h = R"(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
)";
    return h;
}

// 1. Looped Qwen3.5 Boundary Orthogonal Injection (`orthoinj`)
inline mx::array fused_loop_ortho_inject(
    const mx::array& state,
    const mx::array& write_vec,
    const mx::array& decay) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_loop_ortho_inject",
        {"state", "write_vec", "decay"},
        {"out"},
        R"(
            const uint row = threadgroup_position_in_grid.x;
            const uint num_rows = uint(state_shape[0]);
            const uint tid = thread_index_in_threadgroup;
            const uint sg_id = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (row >= num_rows) return;

            threadgroup float sg_va[8];
            threadgroup float sg_aa[8];

            const size_t base = size_t(row) * size_t(DIM);
            float dot_va = 0.0f;
            float dot_aa = 0.0f;

            for (uint d = tid; d < uint(DIM); d += 256) {
                float ret = float(T(float(state[base + d]) * float(decay[d])));
                float anc = float(write_vec[base + d]);
                dot_va = metal::fma(ret, anc, dot_va);
                dot_aa = metal::fma(anc, anc, dot_aa);
            }
            dot_va = simd_sum(dot_va);
            dot_aa = simd_sum(dot_aa);
            if (lane == 0) {
                sg_va[sg_id] = dot_va;
                sg_aa[sg_id] = dot_aa;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0) {
                float p_va = (lane < 8) ? sg_va[lane] : 0.0f;
                float p_aa = (lane < 8) ? sg_aa[lane] : 0.0f;
                float s_va = simd_sum(p_va);
                float s_aa = simd_sum(p_aa);
                if (lane == 0) {
                    sg_va[0] = s_va / (s_aa + 1.0e-6f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float coeff = sg_va[0];
            for (uint d = tid; d < uint(DIM); d += 256) {
                float ret = float(T(float(state[base + d]) * float(decay[d])));
                float anc = float(write_vec[base + d]);
                float projected = float(T(ret - coeff * anc));
                out[base + d] = T(projected + anc);
            }
        )",
        simd_header(),
        true,
        false);

    auto target_shape = write_vec.shape();
    mx::array st = (state.shape() == target_shape) ? state : mx::broadcast_to(state, target_shape);
    int dim = target_shape.back();
    int rows = static_cast<int>(write_vec.size() / dim);

    auto outs = kernel(
        {
            mx::reshape(mx::contiguous(st), {rows, dim}),
            mx::reshape(mx::contiguous(write_vec), {rows, dim}),
            mx::reshape(mx::contiguous(decay), {dim}),
        },
        {{rows, dim}},
        {write_vec.dtype()},
        {rows * 256, 1, 1},
        {256, 1, 1},
        {{"DIM", dim}, {"T", write_vec.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return mx::reshape(outs[0], target_shape);
}

// 2. Device-side Windowed Repetition Penalty across [rows, vocab] (accepts on-device `draft` array — zero host sync!)
inline mx::array fused_penalize_rows_device(
    const mx::array& logits_2d,
    const std::vector<int32_t>& history_stage_indices,
    const std::optional<mx::array>& draft_stage_arr,
    int draft_avail,
    float penalty,
    int window,
    int first_offset = 0) {
    int rows = logits_2d.shape(0);
    int vocab = logits_2d.shape(1);
    int drafted = std::max(0, std::min(first_offset + rows - 1, draft_avail));
    if (penalty == 1.0f || window <= 0) {
        return mx::astype(logits_2d, mx::float32);
    }

    int hist_take = std::min(window, static_cast<int>(history_stage_indices.size()));
    if (hist_take == 0 && (!draft_stage_arr.has_value() || drafted == 0)) {
        return mx::astype(logits_2d, mx::float32);
    }

    static auto kernel = mx::fast::metal_kernel(
        "ace_window_penalty_apply",
        {"logits_base", "tokens", "meta", "penalty_buf"},
        {"logits_penalized"},
        R"(
            const uint gid = thread_position_in_grid.x;
            const int rows = int(meta[0]);
            const int vocab = int(meta[1]);
            const int hist_len = int(meta[2]);
            const int first_offset = int(meta[3]);
            const int window_sz = int(meta[4]);
            const int token_len = int(meta[5]);
            if (gid >= uint(rows * vocab)) return;

            const int row = int(gid / uint(vocab));
            const int tok = int(gid % uint(vocab));
            float val = float(logits_base[gid]);

            const int end_pos = hist_len + first_offset + row;
            const int start_pos = max(0, end_pos - window_sz);
            int count = 0;
            for (int p = start_pos; p < end_pos && p < token_len; ++p) {
                count += (int(tokens[p]) == tok) ? 1 : 0;
            }
            if (count > 0) {
                float mult = metal::pow(penalty_buf[0], float(count));
                val = (val < 0.0f) ? (val * mult) : (val / mult);
            }
            logits_penalized[gid] = val;
        )",
        simd_header(),
        true,
        false);

    std::vector<mx::array> parts;
    if (hist_take > 0) {
        parts.emplace_back(
            history_stage_indices.data() + (history_stage_indices.size() - hist_take),
            mx::Shape{hist_take},
            mx::int32);
    }
    if (draft_stage_arr.has_value() && drafted > 0) {
        parts.push_back(mx::astype(mx::slice(*draft_stage_arr, {0}, {drafted}), mx::int32));
    }
    mx::array tokens_arr = (parts.size() == 1) ? mx::contiguous(parts[0]) : mx::contiguous(mx::concatenate(parts, 0));
    int token_len = tokens_arr.shape(0);
    int32_t meta_vals[6] = {rows, vocab, hist_take, first_offset, window, token_len};
    mx::array meta_arr(meta_vals, {6}, mx::int32);
    mx::array pen_arr(&penalty, {1}, mx::float32);
    int total = rows * vocab;

    auto outs = kernel(
        {mx::contiguous(logits_2d), tokens_arr, meta_arr, pen_arr},
        {{rows, vocab}},
        {mx::float32},
        {total, 1, 1},
        {std::min(256, total), 1, 1},
        {{"T", logits_2d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return outs[0];
}

// 2b. Zero-JIT 2-Stage Multi-TG Parallel Sparse Top-K (<=256) + Bloom-Filtered Window Penalty + Exact Top-P + Sample
// Stage 1 fans out across G=16..64 threadgroups per row (1 coalesced DRAM pass, register-cached radix).
// Stage 2 merges G*K candidates in 1 threadgroup per row with exact ascending-ID tie-breaking & bitonic sort.
inline std::tuple<mx::array, mx::array, mx::array> fused_sparse_topk_sample_device(
    const mx::array& logits_2d,
    const std::optional<mx::array>& add_bias_1d,
    const mx::array& hist_tokens_arr,
    int hist_take,
    const mx::array& draft_tokens_arr,
    int drafted,
    int top_k,
    int window,                       // 0 disables the repetition penalty
    int first_offset,
    const mx::array& u_rand_1d,
    const mx::array& fmeta_arr) {     // [inv_temperature, top_p, repetition_penalty]
    static const std::string header = simd_header() + R"(
inline uint ace_float_to_ord(float x) {
    if (metal::isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f;
    uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}
inline float ace_apply_pen_bloom(
    float val, int tok, int win_n, float penalty,
    const threadgroup atomic_uint* bloom, const threadgroup int* tg_win) {
    if (win_n > 0) {
        uint h = uint(tok) & 4095u;
        uint mask = atomic_load_explicit(&bloom[h >> 5], memory_order_relaxed);
        if ((mask >> (h & 31u)) & 1u) {
            int cnt = 0;
            const int lim = min(win_n, 128);
            for (int p = 0; p < lim; ++p) cnt += (tg_win[p] == tok) ? 1 : 0;
            if (cnt > 0) {
                float mult = metal::pow(penalty, float(cnt));
                val = (val < 0.0f) ? (val * mult) : (val / mult);
            }
        }
    }
    return (val == 0.0f) ? 0.0f : val;
}
)";

    auto get_stage1 = [](bool has_bias) -> mx::fast::CustomKernelFunction {
        auto make_fn = [](bool with_bias) -> mx::fast::CustomKernelFunction {
            std::string load_expr = with_bias
                ? "float(T(float(logits_in[row_base + size_t(tok)]) + float(add_bias[size_t(tok)])))"
                : "float(logits_in[row_base + size_t(tok)])";
            std::string body = R"(
                const uint row = threadgroup_position_in_grid.y;
                const uint g_id = threadgroup_position_in_grid.x;
                const uint tid = thread_index_in_threadgroup;
                const uint sg_id = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;

                const int rows = meta[0];
                const int V = meta[1];
                const int K = meta[2];
                const int hist_len = meta[3];
                const int first_offset = meta[4];
                const int window_sz = meta[5];
                const int token_len = meta[6];
                const int has_penalty = meta[7];
                const int G = meta[8];
                if (int(row) >= rows || int(g_id) >= G) return;

                const float penalty = fmeta[2];
                const int end_pos = min(token_len, hist_len + first_offset + int(row));
                const int start_pos = max(0, end_pos - window_sz);
                const int win_n = (has_penalty != 0 && end_pos > start_pos) ? (end_pos - start_pos) : 0;

                threadgroup atomic_uint bloom[128];
                threadgroup int tg_win[128];
                if (tid < 128) atomic_store_explicit(&bloom[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (win_n > 0) {
                    for (int p = int(tid); p < win_n && p < 128; p += 256) {
                        const int idx = start_pos + p;
                        int tok = (idx < hist_len) ? hist_tokens[idx] : draft_tokens[idx - hist_len];
                        tg_win[p] = tok;
                        uint h = uint(tok) & 4095u;
                        atomic_fetch_or_explicit(&bloom[h >> 5], 1u << (h & 31u), memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int g_chunk = (V + G - 1) / G;
                const int g_start = int(g_id) * g_chunk;
                const int g_end = min(V, g_start + g_chunk);
                const int g_len = max(0, g_end - g_start);
                const size_t row_base = size_t(row) * size_t(V);

                const int t_chunk = (g_len + 255) / 256;
                const int t_start = g_start + int(tid) * t_chunk;
                const int t_end = min(g_end, t_start + t_chunk);
                const int t_cnt = max(0, t_end - t_start);

                float r_val[16];
                uint r_key[16];
                const bool use_regs = (t_cnt <= 16);
                if (use_regs) {
                    for (int i = 0; i < t_cnt; ++i) {
                        int tok = t_start + i;
                        float val = ace_apply_pen_bloom(__LOAD_EXPR__, tok, win_n, penalty, bloom, tg_win);
                        r_val[i] = val;
                        r_key[i] = ace_float_to_ord(val);
                    }
                }

                const int local_K = min(K, g_len);
                const size_t dst_base = (size_t(row) * size_t(G) + size_t(g_id)) * size_t(K);
                if (local_K <= 0) {
                    if (int(tid) < K) {
                        part_ids[dst_base + tid] = -1;
                        part_vals[dst_base + tid] = -INFINITY;
                    }
                    return;
                }

                threadgroup atomic_uint hist[256];
                threadgroup uint tg_state[3];
                if (tid == 0) {
                    tg_state[0] = 0u;
                    tg_state[1] = 0u;
                    tg_state[2] = uint(local_K);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int num_passes = (IS_BF16 != 0 && win_n == 0) ? 2 : 4;
                for (int pass = 0; pass < num_passes; ++pass) {
                    const uint shift = uint(24 - pass * 8);
                    const uint pfx = tg_state[0];
                    const uint pmask = tg_state[1];
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (use_regs) {
                        for (int i = 0; i < t_cnt; ++i) {
                            uint key = r_key[i];
                            if ((key & pmask) == pfx) {
                                atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                            }
                        }
                    } else {
                        for (int tok = t_start; tok < t_end; ++tok) {
                            float val = ace_apply_pen_bloom(__LOAD_EXPR__, tok, win_n, penalty, bloom, tg_win);
                            uint key = ace_float_to_ord(val);
                            if ((key & pmask) == pfx) {
                                atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (tid == 0) {
                        uint rem = tg_state[2];
                        uint acc = 0u;
                        for (int b = 255; b >= 0; --b) {
                            uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                            if (acc + c >= rem) {
                                tg_state[0] = pfx | (uint(b) << shift);
                                tg_state[1] = pmask | (0xFFu << shift);
                                tg_state[2] = rem - acc;
                                break;
                            }
                            acc += c;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                const uint cutoff = (num_passes == 2 && (tg_state[0] & 0x80000000u) == 0u)
                    ? (tg_state[0] | 0x0000FFFFu)
                    : tg_state[0];

                uint local_gt = 0u, local_eq = 0u;
                if (use_regs) {
                    for (int i = 0; i < t_cnt; ++i) {
                        if (r_key[i] > cutoff) local_gt++;
                        else if (r_key[i] == cutoff) local_eq++;
                    }
                } else {
                    for (int tok = t_start; tok < t_end; ++tok) {
                        float val = ace_apply_pen_bloom(__LOAD_EXPR__, tok, win_n, penalty, bloom, tg_win);
                        uint key = ace_float_to_ord(val);
                        if (key > cutoff) local_gt++;
                        else if (key == cutoff) local_eq++;
                    }
                }

                threadgroup uint sg_gt[8], sg_eq[8];
                uint lane_off_gt = simd_prefix_exclusive_sum(local_gt);
                uint lane_off_eq = simd_prefix_exclusive_sum(local_eq);
                if (lane == 31) {
                    sg_gt[sg_id] = lane_off_gt + local_gt;
                    sg_eq[sg_id] = lane_off_eq + local_eq;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                threadgroup uint tg_total_gt;
                if (sg_id == 0) {
                    uint g_val = (lane < 8) ? sg_gt[lane] : 0u;
                    uint e_val = (lane < 8) ? sg_eq[lane] : 0u;
                    uint g_off = simd_prefix_exclusive_sum(g_val);
                    uint e_off = simd_prefix_exclusive_sum(e_val);
                    if (lane < 8) { sg_gt[lane] = g_off; sg_eq[lane] = e_off; }
                    if (lane == 7) tg_total_gt = g_off + g_val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint total_gt = tg_total_gt;
                const uint budget = (uint(local_K) > total_gt) ? (uint(local_K) - total_gt) : 0u;
                uint off_gt = sg_gt[sg_id] + lane_off_gt;
                uint off_eq = sg_eq[sg_id] + lane_off_eq;

                if (int(tid) >= local_K && int(tid) < K) {
                    part_ids[dst_base + tid] = -1;
                    part_vals[dst_base + tid] = -INFINITY;
                }

                if (use_regs) {
                    for (int i = 0; i < t_cnt; ++i) {
                        uint key = r_key[i];
                        if (key > cutoff) {
                            if (off_gt < uint(local_K)) {
                                part_ids[dst_base + off_gt] = t_start + i;
                                part_vals[dst_base + off_gt] = r_val[i];
                            }
                            off_gt++;
                        } else if (key == cutoff) {
                            if (off_eq < budget) {
                                uint slot = total_gt + off_eq;
                                part_ids[dst_base + slot] = t_start + i;
                                part_vals[dst_base + slot] = r_val[i];
                            }
                            off_eq++;
                        }
                    }
                } else {
                    for (int tok = t_start; tok < t_end; ++tok) {
                        float val = ace_apply_pen_bloom(__LOAD_EXPR__, tok, win_n, penalty, bloom, tg_win);
                        uint key = ace_float_to_ord(val);
                        if (key > cutoff) {
                            if (off_gt < uint(local_K)) {
                                part_ids[dst_base + off_gt] = tok;
                                part_vals[dst_base + off_gt] = val;
                            }
                            off_gt++;
                        } else if (key == cutoff) {
                            if (off_eq < budget) {
                                uint slot = total_gt + off_eq;
                                part_ids[dst_base + slot] = tok;
                                part_vals[dst_base + slot] = val;
                            }
                            off_eq++;
                        }
                    }
                }
            )";
            size_t pos = 0;
            while ((pos = body.find("__LOAD_EXPR__", pos)) != std::string::npos) {
                body.replace(pos, 13, load_expr);
                pos += load_expr.size();
            }
            std::vector<std::string> in_names = with_bias
                ? std::vector<std::string>{"logits_in", "add_bias", "hist_tokens", "draft_tokens", "meta", "fmeta"}
                : std::vector<std::string>{"logits_in", "hist_tokens", "draft_tokens", "meta", "fmeta"};
            return mx::fast::metal_kernel(
                with_bias ? "ace_topk_s1_bias_2b" : "ace_topk_s1_nb_2b",
                in_names,
                {"part_ids", "part_vals"},
                body,
                header,
                true,
                false);
        };
        static auto k_nobias = make_fn(false);
        static auto k_bias = make_fn(true);
        return has_bias ? k_bias : k_nobias;
    };

    static auto k_stage2 = mx::fast::metal_kernel(
        "ace_topk_s2_merge",
        {"part_ids", "part_vals", "u_rand", "meta", "fmeta"},
        {"out_ids", "out_probs", "out_choice"},
        R"(
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg_id = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;

            const int rows = meta[0];
            const int K = meta[2];
            const int G = meta[8];
            const int M = G * K;
            if (int(row) >= rows) return;

            const float inv_temp = fmeta[0];
            const float top_p = fmeta[1];
            const size_t base = size_t(row) * size_t(M);

            const int t_chunk = (M + 255) / 256;
            const int t_start = int(tid) * t_chunk;
            const int t_end = min(M, t_start + t_chunk);
            const int t_cnt = max(0, t_end - t_start);

            int r_id[16];
            float r_val[16];
            uint r_key[16];
            for (int i = 0; i < t_cnt; ++i) {
                int idx = t_start + i;
                int id = part_ids[base + size_t(idx)];
                float v = (id >= 0) ? part_vals[base + size_t(idx)] : -INFINITY;
                r_id[i] = id;
                r_val[i] = v;
                r_key[i] = (id >= 0) ? ace_float_to_ord(v) : 0u;
            }

            threadgroup atomic_uint hist[256];
            threadgroup uint tg_state[3];
            if (tid == 0) { tg_state[0] = 0u; tg_state[1] = 0u; tg_state[2] = uint(K); }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int num_passes = (meta[7] == 0 && IS_BF16 != 0) ? 2 : 4;
            for (int pass = 0; pass < num_passes; ++pass) {
                const uint shift = uint(24 - pass * 8);
                const uint pfx = tg_state[0];
                const uint pmask = tg_state[1];
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int i = 0; i < t_cnt; ++i) {
                    if (r_id[i] >= 0) {
                        uint key = r_key[i];
                        if ((key & pmask) == pfx) {
                            atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0) {
                    uint rem = tg_state[2];
                    uint acc = 0u;
                    for (int b = 255; b >= 0; --b) {
                        uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                        if (acc + c >= rem) {
                            tg_state[0] = pfx | (uint(b) << shift);
                            tg_state[1] = pmask | (0xFFu << shift);
                            tg_state[2] = rem - acc;
                            break;
                        }
                        acc += c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint cutoff = (num_passes == 2 && (tg_state[0] & 0x80000000u) == 0u)
                ? (tg_state[0] | 0x0000FFFFu)
                : tg_state[0];

            uint local_gt = 0u, local_eq = 0u;
            for (int i = 0; i < t_cnt; ++i) {
                if (r_id[i] >= 0) {
                    if (r_key[i] > cutoff) local_gt++;
                    else if (r_key[i] == cutoff) local_eq++;
                }
            }

            threadgroup uint sg_gt[8], sg_eq[8];
            uint lane_off_gt = simd_prefix_exclusive_sum(local_gt);
            uint lane_off_eq = simd_prefix_exclusive_sum(local_eq);
            if (lane == 31) {
                sg_gt[sg_id] = lane_off_gt + local_gt;
                sg_eq[sg_id] = lane_off_eq + local_eq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup uint tg_total_gt;
            if (sg_id == 0) {
                uint g_val = (lane < 8) ? sg_gt[lane] : 0u;
                uint e_val = (lane < 8) ? sg_eq[lane] : 0u;
                uint g_off = simd_prefix_exclusive_sum(g_val);
                uint e_off = simd_prefix_exclusive_sum(e_val);
                if (lane < 8) { sg_gt[lane] = g_off; sg_eq[lane] = e_off; }
                if (lane == 7) tg_total_gt = g_off + g_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint total_gt = tg_total_gt;
            const uint budget = (uint(K) > total_gt) ? (uint(K) - total_gt) : 0u;
            uint off_gt = sg_gt[sg_id] + lane_off_gt;
            uint off_eq = sg_eq[sg_id] + lane_off_eq;

            threadgroup uint cand_key[256];
            threadgroup float cand_val[256];
            threadgroup int cand_id[256];
            cand_key[tid] = 0u;
            cand_val[tid] = -INFINITY;
            cand_id[tid] = 0x7FFFFFFF;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int i = 0; i < t_cnt; ++i) {
                if (r_id[i] >= 0) {
                    uint key = r_key[i];
                    if (key > cutoff) {
                        if (off_gt < uint(K)) {
                            cand_key[off_gt] = key;
                            cand_val[off_gt] = r_val[i];
                            cand_id[off_gt] = r_id[i];
                        }
                        off_gt++;
                    } else if (key == cutoff) {
                        if (off_eq < budget) {
                            uint slot = total_gt + off_eq;
                            cand_key[slot] = key;
                            cand_val[slot] = r_val[i];
                            cand_id[slot] = r_id[i];
                        }
                        off_eq++;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k_sz = 2u; k_sz <= 256u; k_sz <<= 1u) {
                for (uint j = k_sz >> 1u; j > 0u; j >>= 1u) {
                    uint ixj = tid ^ j;
                    if (ixj > tid) {
                        bool dir_desc = ((tid & k_sz) == 0u);
                        uint ka = cand_key[tid], kb = cand_key[ixj];
                        int ia = cand_id[tid], ib = cand_id[ixj];
                        bool a_better = (ka > kb) || (ka == kb && ia < ib);
                        bool do_swap = dir_desc ? (!a_better) : a_better;
                        if (do_swap) {
                            float va = cand_val[tid], vb = cand_val[ixj];
                            cand_key[tid] = kb; cand_key[ixj] = ka;
                            cand_val[tid] = vb; cand_val[ixj] = va;
                            cand_id[tid] = ib;  cand_id[ixj] = ia;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            const float max_v = cand_val[0];
            float my_ex = (int(tid) < K) ? metal::exp((cand_val[tid] - max_v) * inv_temp) : 0.0f;

            threadgroup float sg_ex[8];
            float lane_inc = simd_prefix_inclusive_sum(my_ex);
            if (lane == 31) sg_ex[sg_id] = lane_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float tg_total_ex;
            if (sg_id == 0) {
                float v = (lane < 8) ? sg_ex[lane] : 0.0f;
                float ex_off = simd_prefix_exclusive_sum(v);
                if (lane < 8) sg_ex[lane] = ex_off;
                if (lane == 7) tg_total_ex = ex_off + v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float total_ex = max(tg_total_ex, 1e-20f);
            const float inc_ex = sg_ex[sg_id] + lane_inc;
            const float before_ex = inc_ex - my_ex;
            bool inside = (int(tid) < K) && ((top_p >= 1.0f) || (before_ex < top_p * total_ex) || (tid == 0));

            float kept_ex = inside ? my_ex : 0.0f;
            float kept_inc = simd_prefix_inclusive_sum(kept_ex);
            if (lane == 31) sg_ex[sg_id] = kept_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float tg_mass;
            if (sg_id == 0) {
                float v = (lane < 8) ? sg_ex[lane] : 0.0f;
                float ex_off = simd_prefix_exclusive_sum(v);
                if (lane < 8) sg_ex[lane] = ex_off;
                if (lane == 7) tg_mass = max(ex_off + v, 1e-12f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_mass = 1.0f / tg_mass;
            const float my_prob = kept_ex * inv_mass;
            const float my_cdf = (sg_ex[sg_id] + kept_inc) * inv_mass;

            const size_t out_base = size_t(row) * size_t(K);
            if (int(tid) < K) {
                out_ids[out_base + tid] = inside ? cand_id[tid] : -1;
                out_probs[out_base + tid] = my_prob;
            }

            cand_val[tid] = inside ? my_cdf : 2.0f;
            cand_key[tid] = inside ? 1u : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                const float u = u_rand[row];
                int chosen = cand_id[0];
                for (int i = 0; i < K; ++i) {
                    if (cand_key[i] == 0u) break;
                    chosen = cand_id[i];
                    if (cand_val[i] >= u) break;
                }
                out_choice[row] = chosen;
            }
        )",
        header,
        true,
        false);

    int rows = logits_2d.shape(0);
    int vocab = logits_2d.shape(1);
    int G = 16;
    if (vocab <= 65536 && top_k <= 128) G = 16;
    else if (vocab > 65536 && top_k <= 64) G = 64;
    else G = std::clamp(4096 / std::max(1, top_k), 1, 64);

    int token_len = window > 0 ? hist_take + drafted : 0;
    int has_pen_flag = token_len > 0 ? 1 : 0;

    int32_t meta_vals[9] = {rows, vocab, top_k, hist_take, first_offset, window, token_len, has_pen_flag, G};
    mx::array meta_arr(meta_vals, {9}, mx::int32);

    int is_bf16 = (logits_2d.dtype() == mx::bfloat16) ? 1 : 0;
    bool has_bias = add_bias_1d.has_value();
    auto fn1 = get_stage1(has_bias);
    auto lg_c = logits_2d.flags().row_contiguous ? logits_2d : mx::contiguous(logits_2d);
    std::vector<mx::array> in1 = has_bias
        ? std::vector<mx::array>{lg_c, add_bias_1d->flags().row_contiguous ? *add_bias_1d : mx::contiguous(*add_bias_1d), hist_tokens_arr, draft_tokens_arr, meta_arr, fmeta_arr}
        : std::vector<mx::array>{lg_c, hist_tokens_arr, draft_tokens_arr, meta_arr, fmeta_arr};

    auto s1 = fn1(
        in1,
        {{rows, G * top_k}, {rows, G * top_k}},
        {mx::int32, mx::float32},
        {G * 256, rows, 1},
        {256, 1, 1},
        {{"T", logits_2d.dtype()}, {"IS_BF16", is_bf16}},
        std::nullopt,
        false,
        mx::Device::gpu);

    auto u_c = u_rand_1d.flags().row_contiguous ? u_rand_1d : mx::contiguous(u_rand_1d);
    auto s2 = k_stage2(
        {s1[0], s1[1], u_c, meta_arr, fmeta_arr},
        {{rows, top_k}, {rows, top_k}, {rows}},
        {mx::int32, mx::float32, mx::int32},
        {rows * 256, 1, 1},
        {256, 1, 1},
        {{"IS_BF16", is_bf16}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return {s2[0], s2[1], s2[2]};
}

// 2c. Zero-JIT Sparse Leviathan/Chen Speculative Acceptance + Exact Residual Replacement Sampling
// Operates strictly on sparse top-K support (K <= 256) — zero 248k tensors ever allocated!
inline std::pair<mx::array, mx::array> fused_sparse_spec_accept(
    const mx::array& p_ids,
    const mx::array& p_probs,
    const mx::array& q_ids,
    const mx::array& q_probs,
    const mx::array& draft_choices,
    const mx::array& u_accept,
    const mx::array& u_repl) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_sparse_spec_accept_nmeta",
        {"p_ids", "p_probs", "q_ids", "q_probs", "draft_choices", "u_accept", "u_repl"},
        {"out_n_acc", "out_repl_choice"},
        R"(
            const uint tid = thread_index_in_threadgroup;
            const uint sg_id = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const int cap = draft_choices_shape[0];
            const int K = p_ids_shape[1];

            threadgroup int tg_n_acc;
            if (tid == 0) {
                int n_acc = 0;
                for (int i = 0; i < cap; ++i) {
                    const int tok = draft_choices[i];
                    const int base = i * K;
                    float pv = 0.0f;
                    float qv = 0.0f;
                    for (int j = 0; j < K; ++j) {
                        if (p_ids[base + j] == tok) { pv = p_probs[base + j]; break; }
                        if (p_ids[base + j] < 0) break;
                    }
                    for (int j = 0; j < K; ++j) {
                        if (q_ids[base + j] == tok) { qv = q_probs[base + j]; break; }
                        if (q_ids[base + j] < 0) break;
                    }
                    float ratio = min(1.0f, pv / max(qv, 1e-9f));
                    if (u_accept[i] < ratio) {
                        n_acc++;
                    } else {
                        break;
                    }
                }
                tg_n_acc = n_acc;
                out_n_acc[0] = n_acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int n_acc = tg_n_acc;
            const int p_base = n_acc * K;
            float my_w = 0.0f;
            int my_tok = -1;
            if (int(tid) < K) {
                my_tok = p_ids[p_base + int(tid)];
                if (my_tok >= 0) {
                    float pv = p_probs[p_base + int(tid)];
                    if (n_acc == cap) {
                        my_w = pv;
                    } else {
                        const int q_base = n_acc * K;
                        float qv = 0.0f;
                        for (int j = 0; j < K; ++j) {
                            int qt = q_ids[q_base + j];
                            if (qt == my_tok) { qv = q_probs[q_base + j]; break; }
                            if (qt < 0) break;
                        }
                        my_w = max(0.0f, pv - qv);
                    }
                }
            }

            threadgroup float sg_sum[8];
            float lane_inc = simd_prefix_inclusive_sum(my_w);
            if (lane == 31) sg_sum[sg_id] = lane_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float tg_total;
            if (sg_id == 0) {
                float v = (lane < 8) ? sg_sum[lane] : 0.0f;
                float off = simd_prefix_exclusive_sum(v);
                if (lane < 8) sg_sum[lane] = off;
                if (lane == 7) tg_total = off + v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float tg_cdf[256];
            threadgroup int tg_tok[256];
            const float tot = max(tg_total, 1e-12f);
            tg_cdf[tid] = (sg_sum[sg_id] + lane_inc) / tot;
            tg_tok[tid] = my_tok;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                const float u = u_repl[0];
                int chosen = p_ids[p_base];
                if (tg_total > 1e-12f) {
                    for (int i = 0; i < K; ++i) {
                        if (tg_tok[i] < 0) break;
                        chosen = tg_tok[i];
                        if (tg_cdf[i] >= u) break;
                    }
                }
                out_repl_choice[0] = chosen;
            }
        )",
        simd_header(),
        true,
        false);

    auto outs = kernel(
        {p_ids, p_probs, q_ids, q_probs, draft_choices, u_accept, u_repl},
        {{1}, {1}},
        {mx::int32, mx::int32},
        {256, 1, 1},
        {256, 1, 1},
        {},
        std::nullopt,
        false,
        mx::Device::gpu);
    return {mx::squeeze(outs[0], 0), outs[1]};
}

// Each thread holds up to 16 projections in stage 1 and 28 candidates in
// stage 2. Very large K on the plan/ABC heads requires the generic sampler.
inline int markov_q8_groups(int vocab, int top_k) {
    const int min_groups = (vocab + 4095) / 4096;
    const int max_groups = 7168 / std::max(1, top_k);
    if (min_groups > max_groups) return 0;
    return std::clamp(vocab <= 65536 ? 65 : 140, min_groups, max_groups);
}

// 2d. Zero-JIT Fused Markov-W1 Lookup + Affine-Q8 Markov-W2 Dot + Base Logits Add + Bloom Penalty + 2-Stage Sparse Top-K!
// Collapses 6-7 serial dependent launches per speculative draft token (take + qmm + add + pen + s1 + s2 + target_map)
// into ONLY 2 launches (s1_markov_q8 + s2_merge_target) with ZERO intermediate [V] DRAM allocation!
inline std::tuple<mx::array, mx::array, mx::array, mx::array> fused_markov_q8_topk_sample_device(
    const mx::array& base_logits_2d,   // [cap, V] BF16
    int row_idx,
    const mx::array& prev_target_1d,   // [1] int32
    const mx::array& markov_w1,        // [280845, 256] BF16
    const mx::array& mw2_w,            // [V, 64] uint32 (affine Q8, group_size=64)
    const mx::array& mw2_s,            // [V, 4] BF16
    const mx::array& mw2_b,            // [V, 4] BF16
    const mx::array& hist_tokens_arr,  // [hist_take] int32 (uploaded once per round!)
    int hist_take,
    const mx::array& draft_tokens_arr, // [>= drafted] int32 (zero concat with hist!)
    int drafted,
    int top_k,
    int window,                       // 0 disables the repetition penalty
    int stage_is_music,
    const mx::array& u_rand_1d,
    const mx::array& fmeta_arr) {     // [inv_temperature, top_p, repetition_penalty]
    static const std::string header = simd_header() + R"(
inline uint ace_mq_float_to_ord(float x) {
    if (metal::isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f;
    uint u = as_type<uint>(x);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}
inline float ace_mq_apply_pen_bloom(
    float val, int tok, int win_n, float penalty,
    const threadgroup atomic_uint* bloom, const threadgroup int* tg_win) {
    if (win_n > 0) {
        uint h = uint(tok) & 4095u;
        uint mask = atomic_load_explicit(&bloom[h >> 5], memory_order_relaxed);
        if ((mask >> (h & 31u)) & 1u) {
            int cnt = 0;
            const int lim = min(win_n, 128);
            for (int p = 0; p < lim; ++p) cnt += (tg_win[p] == tok) ? 1 : 0;
            if (cnt > 0) {
                float mult = metal::pow(penalty, float(cnt));
                val = (val < 0.0f) ? (val * mult) : (val / mult);
            }
        }
    }
    return (val == 0.0f) ? 0.0f : val;
}
)";

    static auto k_s1 = mx::fast::metal_kernel(
        "ace_markov_q8_topk_s1_2b",
        {"base_logits", "prev_target", "markov_w1", "mw2_w", "mw2_s", "mw2_b", "hist_tokens", "draft_tokens", "meta", "fmeta"},
        {"part_ids", "part_vals"},
        R"(
            const uint g_id = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;      // 0..255
            const uint sg_id = simdgroup_index_in_threadgroup; // 0..7
            const uint lane = thread_index_in_simdgroup;       // 0..31

            const int row_idx = meta[0];
            const int V = meta[1];
            const int K = meta[2];
            const int hist_len = meta[3];
            const int window_sz = meta[4];
            const int token_len = meta[5];
            const int has_penalty = meta[6];
            const int G = meta[7];
            if (int(g_id) >= G) return;

            const float penalty = fmeta[2];
            const int end_pos = min(token_len, hist_len + row_idx);
            const int start_pos = max(0, end_pos - window_sz);
            const int win_n = (has_penalty != 0 && end_pos > start_pos) ? (end_pos - start_pos) : 0;

            // Load m_hidden[256] = markov_w1[prev_target[0], 0..255] into TG RAM ONCE!
            threadgroup float tg_m[256];
            const int prev_tok = prev_target[0];
            tg_m[tid] = float(markov_w1[size_t(prev_tok) * 256u + size_t(tid)]);

            threadgroup atomic_uint bloom[128];
            threadgroup int tg_win[128];
            if (tid < 128) atomic_store_explicit(&bloom[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (win_n > 0) {
                for (int p = int(tid); p < win_n && p < 128; p += 256) {
                    const int idx = start_pos + p;
                    int tok = (idx < hist_len) ? hist_tokens[idx] : draft_tokens[idx - hist_len];
                    tg_win[p] = tok;
                    uint h = uint(tok) & 4095u;
                    atomic_fetch_or_explicit(&bloom[h >> 5], 1u << (h & 31u), memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Cache this lane's 8 m_hidden values in registers (8 elems = 1/8 of group 64!)
            const uint m_base = lane * 8u;
            const uint grp = lane >> 3; // 0..3
            const float m0 = tg_m[m_base + 0u], m1 = tg_m[m_base + 1u];
            const float m2 = tg_m[m_base + 2u], m3 = tg_m[m_base + 3u];
            const float m4 = tg_m[m_base + 4u], m5 = tg_m[m_base + 5u];
            const float m6 = tg_m[m_base + 6u], m7 = tg_m[m_base + 7u];
            const float m_sum = (m0 + m1 + m2 + m3) + (m4 + m5 + m6 + m7);

            const int g_chunk = (V + G - 1) / G;
            const int g_start = int(g_id) * g_chunk;
            const int g_end = min(V, g_start + g_chunk);
            const int g_len = max(0, g_end - g_start);
            const size_t row_off = size_t(row_idx) * size_t(V);

            const int local_K = min(K, g_len);
            const size_t dst_base = size_t(g_id) * size_t(K);
            if (local_K <= 0) {
                if (int(tid) < K) {
                    part_ids[dst_base + tid] = -1;
                    part_vals[dst_base + tid] = -INFINITY;
                }
                return;
            }

            // Compute g_len tokens in batches of 256 using all 8 SGs (32 tokens/SG/batch),
            // storing into threadgroup scratch (1 KB) then into each thread's r_val[16]/r_key[16]!
            threadgroup float tg_batch[256];
            float r_val[16];
            uint r_key[16];
            const int n_batches = (g_len + 255) / 256;
            const device uint2* mw2_w2 = reinterpret_cast<const device uint2*>(mw2_w);

            for (int b = 0; b < n_batches; ++b) {
                const int b_start = g_start + b * 256;
                const int sg_base = int(sg_id) * 32;
                for (int k = 0; k < 32; k += 2) {
                    const int tok0 = b_start + sg_base + k;
                    const int tok1 = tok0 + 1;
                    if (tok1 < g_end) {
                        uint2 p0 = mw2_w2[size_t(tok0) * 32u + size_t(lane)];
                        uint2 p1 = mw2_w2[size_t(tok1) * 32u + size_t(lane)];
                        const size_t sb0 = size_t(tok0) * 4u + size_t(grp);
                        const size_t sb1 = size_t(tok1) * 4u + size_t(grp);
                        float sq0 = metal::fma(float(p0.x & 0xFFu), m0,
                                    metal::fma(float((p0.x >> 8) & 0xFFu), m1,
                                    metal::fma(float((p0.x >> 16) & 0xFFu), m2,
                                    metal::fma(float(p0.x >> 24), m3,
                                    metal::fma(float(p0.y & 0xFFu), m4,
                                    metal::fma(float((p0.y >> 8) & 0xFFu), m5,
                                    metal::fma(float((p0.y >> 16) & 0xFFu), m6,
                                               float(p0.y >> 24) * m7)))))));
                        float sq1 = metal::fma(float(p1.x & 0xFFu), m0,
                                    metal::fma(float((p1.x >> 8) & 0xFFu), m1,
                                    metal::fma(float((p1.x >> 16) & 0xFFu), m2,
                                    metal::fma(float(p1.x >> 24), m3,
                                    metal::fma(float(p1.y & 0xFFu), m4,
                                    metal::fma(float((p1.y >> 8) & 0xFFu), m5,
                                    metal::fma(float((p1.y >> 16) & 0xFFu), m6,
                                               float(p1.y >> 24) * m7)))))));
                        float dot0 = simd_sum(metal::fma(float(mw2_s[sb0]), sq0, float(mw2_b[sb0]) * m_sum));
                        float dot1 = simd_sum(metal::fma(float(mw2_s[sb1]), sq1, float(mw2_b[sb1]) * m_sum));
                        if (lane == 0) {
                            tg_batch[sg_base + k]     = float(T(float(base_logits[row_off + size_t(tok0)]) + float(T(dot0))));
                            tg_batch[sg_base + k + 1] = float(T(float(base_logits[row_off + size_t(tok1)]) + float(T(dot1))));
                        }
                    } else if (tok0 < g_end) {
                        uint2 p0 = mw2_w2[size_t(tok0) * 32u + size_t(lane)];
                        const size_t sb0 = size_t(tok0) * 4u + size_t(grp);
                        float sq0 = metal::fma(float(p0.x & 0xFFu), m0,
                                    metal::fma(float((p0.x >> 8) & 0xFFu), m1,
                                    metal::fma(float((p0.x >> 16) & 0xFFu), m2,
                                    metal::fma(float(p0.x >> 24), m3,
                                    metal::fma(float(p0.y & 0xFFu), m4,
                                    metal::fma(float((p0.y >> 8) & 0xFFu), m5,
                                    metal::fma(float((p0.y >> 16) & 0xFFu), m6,
                                               float(p0.y >> 24) * m7)))))));
                        float dot0 = simd_sum(metal::fma(float(mw2_s[sb0]), sq0, float(mw2_b[sb0]) * m_sum));
                        if (lane == 0) {
                            tg_batch[sg_base + k] = float(T(float(base_logits[row_off + size_t(tok0)]) + float(T(dot0))));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int my_tok = b_start + int(tid);
                if (my_tok < g_end) {
                    float v = ace_mq_apply_pen_bloom(tg_batch[tid], my_tok, win_n, penalty, bloom, tg_win);
                    r_val[b] = v;
                    r_key[b] = ace_mq_float_to_ord(v);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            threadgroup atomic_uint hist[256];
            threadgroup uint tg_state[3];
            if (tid == 0) { tg_state[0] = 0u; tg_state[1] = 0u; tg_state[2] = uint(local_K); }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int num_passes = (win_n == 0) ? 2 : 4;
            for (int pass = 0; pass < num_passes; ++pass) {
                const uint shift = uint(24 - pass * 8);
                const uint pfx = tg_state[0];
                const uint pmask = tg_state[1];
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int b = 0; b < n_batches; ++b) {
                    if (g_start + b * 256 + int(tid) < g_end) {
                        uint key = r_key[b];
                        if ((key & pmask) == pfx) {
                            atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0) {
                    uint rem = tg_state[2];
                    uint acc = 0u;
                    for (int bk = 255; bk >= 0; --bk) {
                        uint c = atomic_load_explicit(&hist[bk], memory_order_relaxed);
                        if (acc + c >= rem) {
                            tg_state[0] = pfx | (uint(bk) << shift);
                            tg_state[1] = pmask | (0xFFu << shift);
                            tg_state[2] = rem - acc;
                            break;
                        }
                        acc += c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint cutoff = (num_passes == 2 && (tg_state[0] & 0x80000000u) == 0u)
                ? (tg_state[0] | 0x0000FFFFu)
                : tg_state[0];

            uint local_gt = 0u, local_eq = 0u;
            for (int b = 0; b < n_batches; ++b) {
                if (g_start + b * 256 + int(tid) < g_end) {
                    if (r_key[b] > cutoff) local_gt++;
                    else if (r_key[b] == cutoff) local_eq++;
                }
            }

            threadgroup uint sg_gt[8], sg_eq[8];
            uint lane_off_gt = simd_prefix_exclusive_sum(local_gt);
            uint lane_off_eq = simd_prefix_exclusive_sum(local_eq);
            if (lane == 31) {
                sg_gt[sg_id] = lane_off_gt + local_gt;
                sg_eq[sg_id] = lane_off_eq + local_eq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup uint tg_total_gt;
            if (sg_id == 0) {
                uint g_val = (lane < 8) ? sg_gt[lane] : 0u;
                uint e_val = (lane < 8) ? sg_eq[lane] : 0u;
                uint g_off = simd_prefix_exclusive_sum(g_val);
                uint e_off = simd_prefix_exclusive_sum(e_val);
                if (lane < 8) { sg_gt[lane] = g_off; sg_eq[lane] = e_off; }
                if (lane == 7) tg_total_gt = g_off + g_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint total_gt = tg_total_gt;
            const uint budget = (uint(local_K) > total_gt) ? (uint(local_K) - total_gt) : 0u;
            uint off_gt = sg_gt[sg_id] + lane_off_gt;
            uint off_eq = sg_eq[sg_id] + lane_off_eq;

            if (int(tid) >= local_K && int(tid) < K) {
                part_ids[dst_base + tid] = -1;
                part_vals[dst_base + tid] = -INFINITY;
            }

            for (int b = 0; b < n_batches; ++b) {
                const int tok = g_start + b * 256 + int(tid);
                if (tok < g_end) {
                    uint key = r_key[b];
                    if (key > cutoff) {
                        if (off_gt < uint(local_K)) {
                            part_ids[dst_base + off_gt] = tok;
                            part_vals[dst_base + off_gt] = r_val[b];
                        }
                        off_gt++;
                    } else if (key == cutoff) {
                        if (off_eq < budget) {
                            uint slot = total_gt + off_eq;
                            part_ids[dst_base + slot] = tok;
                            part_vals[dst_base + slot] = r_val[b];
                        }
                        off_eq++;
                    }
                }
            }
        )",
        header,
        true,
        false);

    static auto k_s2 = mx::fast::metal_kernel(
        "ace_markov_q8_topk_s2",
        {"part_ids", "part_vals", "u_rand", "meta", "fmeta"},
        {"out_ids", "out_probs", "out_choice", "out_target"},
        R"(
            const uint tid = thread_index_in_threadgroup;
            const uint sg_id = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;

            const int K = meta[2];
            const int has_penalty = meta[6];
            const int G = meta[7];
            const int is_music = meta[8];
            const int M = G * K;

            const float inv_temp = fmeta[0];
            const float top_p = fmeta[1];

            const int t_chunk = (M + 255) / 256;
            const int t_start = int(tid) * t_chunk;
            const int t_end = min(M, t_start + t_chunk);
            const int t_cnt = max(0, t_end - t_start);

            int r_id[28];
            float r_val[28];
            uint r_key[28];
            for (int i = 0; i < t_cnt; ++i) {
                int idx = t_start + i;
                int id = part_ids[idx];
                float v = (id >= 0) ? part_vals[idx] : -INFINITY;
                r_id[i] = id;
                r_val[i] = v;
                r_key[i] = (id >= 0) ? ace_mq_float_to_ord(v) : 0u;
            }

            threadgroup atomic_uint hist[256];
            threadgroup uint tg_state[3];
            if (tid == 0) { tg_state[0] = 0u; tg_state[1] = 0u; tg_state[2] = uint(K); }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int num_passes = (has_penalty == 0) ? 2 : 4;
            for (int pass = 0; pass < num_passes; ++pass) {
                const uint shift = uint(24 - pass * 8);
                const uint pfx = tg_state[0];
                const uint pmask = tg_state[1];
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int i = 0; i < t_cnt; ++i) {
                    if (r_id[i] >= 0) {
                        uint key = r_key[i];
                        if ((key & pmask) == pfx) {
                            atomic_fetch_add_explicit(&hist[(key >> shift) & 0xFFu], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0) {
                    uint rem = tg_state[2];
                    uint acc = 0u;
                    for (int bk = 255; bk >= 0; --bk) {
                        uint c = atomic_load_explicit(&hist[bk], memory_order_relaxed);
                        if (acc + c >= rem) {
                            tg_state[0] = pfx | (uint(bk) << shift);
                            tg_state[1] = pmask | (0xFFu << shift);
                            tg_state[2] = rem - acc;
                            break;
                        }
                        acc += c;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint cutoff = (num_passes == 2 && (tg_state[0] & 0x80000000u) == 0u)
                ? (tg_state[0] | 0x0000FFFFu)
                : tg_state[0];

            uint local_gt = 0u, local_eq = 0u;
            for (int i = 0; i < t_cnt; ++i) {
                if (r_id[i] >= 0) {
                    if (r_key[i] > cutoff) local_gt++;
                    else if (r_key[i] == cutoff) local_eq++;
                }
            }

            threadgroup uint sg_gt[8], sg_eq[8];
            uint lane_off_gt = simd_prefix_exclusive_sum(local_gt);
            uint lane_off_eq = simd_prefix_exclusive_sum(local_eq);
            if (lane == 31) {
                sg_gt[sg_id] = lane_off_gt + local_gt;
                sg_eq[sg_id] = lane_off_eq + local_eq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup uint tg_total_gt;
            if (sg_id == 0) {
                uint g_val = (lane < 8) ? sg_gt[lane] : 0u;
                uint e_val = (lane < 8) ? sg_eq[lane] : 0u;
                uint g_off = simd_prefix_exclusive_sum(g_val);
                uint e_off = simd_prefix_exclusive_sum(e_val);
                if (lane < 8) { sg_gt[lane] = g_off; sg_eq[lane] = e_off; }
                if (lane == 7) tg_total_gt = g_off + g_val;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint total_gt = tg_total_gt;
            const uint budget = (uint(K) > total_gt) ? (uint(K) - total_gt) : 0u;
            uint off_gt = sg_gt[sg_id] + lane_off_gt;
            uint off_eq = sg_eq[sg_id] + lane_off_eq;

            threadgroup uint cand_key[256];
            threadgroup float cand_val[256];
            threadgroup int cand_id[256];
            cand_key[tid] = 0u;
            cand_val[tid] = -INFINITY;
            cand_id[tid] = 0x7FFFFFFF;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int i = 0; i < t_cnt; ++i) {
                if (r_id[i] >= 0) {
                    uint key = r_key[i];
                    if (key > cutoff) {
                        if (off_gt < uint(K)) {
                            cand_key[off_gt] = key;
                            cand_val[off_gt] = r_val[i];
                            cand_id[off_gt] = r_id[i];
                        }
                        off_gt++;
                    } else if (key == cutoff) {
                        if (off_eq < budget) {
                            uint slot = total_gt + off_eq;
                            cand_key[slot] = key;
                            cand_val[slot] = r_val[i];
                            cand_id[slot] = r_id[i];
                        }
                        off_eq++;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k_sz = 2u; k_sz <= 256u; k_sz <<= 1u) {
                for (uint j = k_sz >> 1u; j > 0u; j >>= 1u) {
                    uint ixj = tid ^ j;
                    if (ixj > tid) {
                        bool dir_desc = ((tid & k_sz) == 0u);
                        uint ka = cand_key[tid], kb = cand_key[ixj];
                        int ia = cand_id[tid], ib = cand_id[ixj];
                        bool a_better = (ka > kb) || (ka == kb && ia < ib);
                        bool do_swap = dir_desc ? (!a_better) : a_better;
                        if (do_swap) {
                            float va = cand_val[tid], vb = cand_val[ixj];
                            cand_key[tid] = kb; cand_key[ixj] = ka;
                            cand_val[tid] = vb; cand_val[ixj] = va;
                            cand_id[tid] = ib;  cand_id[ixj] = ia;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            const float max_v = cand_val[0];
            float my_ex = (int(tid) < K) ? metal::exp((cand_val[tid] - max_v) * inv_temp) : 0.0f;

            threadgroup float sg_ex[8];
            float lane_inc = simd_prefix_inclusive_sum(my_ex);
            if (lane == 31) sg_ex[sg_id] = lane_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float tg_total_ex;
            if (sg_id == 0) {
                float v = (lane < 8) ? sg_ex[lane] : 0.0f;
                float ex_off = simd_prefix_exclusive_sum(v);
                if (lane < 8) sg_ex[lane] = ex_off;
                if (lane == 7) tg_total_ex = ex_off + v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float total_ex = max(tg_total_ex, 1e-20f);
            const float inc_ex = sg_ex[sg_id] + lane_inc;
            const float before_ex = inc_ex - my_ex;
            bool inside = (int(tid) < K) && ((top_p >= 1.0f) || (before_ex < top_p * total_ex) || (tid == 0));

            float kept_ex = inside ? my_ex : 0.0f;
            float kept_inc = simd_prefix_inclusive_sum(kept_ex);
            if (lane == 31) sg_ex[sg_id] = kept_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup float tg_mass;
            if (sg_id == 0) {
                float v = (lane < 8) ? sg_ex[lane] : 0.0f;
                float ex_off = simd_prefix_exclusive_sum(v);
                if (lane < 8) sg_ex[lane] = ex_off;
                if (lane == 7) tg_mass = max(ex_off + v, 1e-12f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_mass = 1.0f / tg_mass;
            const float my_prob = kept_ex * inv_mass;
            const float my_cdf = (sg_ex[sg_id] + kept_inc) * inv_mass;

            if (int(tid) < K) {
                out_ids[tid] = inside ? cand_id[tid] : -1;
                out_probs[tid] = my_prob;
            }

            cand_val[tid] = inside ? my_cdf : 2.0f;
            cand_key[tid] = inside ? 1u : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                const float u = u_rand[0];
                int chosen = cand_id[0];
                for (int i = 0; i < K; ++i) {
                    if (cand_key[i] == 0u) break;
                    chosen = cand_id[i];
                    if (cand_val[i] >= u) break;
                }
                out_choice[0] = chosen;
                if (is_music != 0) {
                    out_target[0] = (chosen == 0) ? 248044 : ((chosen == 1) ? 248046 : (248077 + chosen - 2));
                } else {
                    out_target[0] = chosen;
                }
            }
        )",
        header,
        true,
        false);

    int vocab = base_logits_2d.shape(1);
    // Ensure (vocab + G - 1) / G <= 4096 (so n_batches <= 16 in S1) AND G * top_k <= 7168 (so t_cnt <= 28 in S2)!
    // For Music (32770): G=65 gives g_chunk=505 <= 512 -> EXACTLY 2 batches instead of 3!
    // For Plan (248077, K=50): G=140 gives g_chunk=1772 -> 7 batches instead of 8!
    int G = markov_q8_groups(vocab, top_k);

    int token_len = window > 0 ? hist_take + drafted : 0;
    int has_pen_flag = token_len > 0 ? 1 : 0;

    int32_t meta_vals[9] = {row_idx, vocab, top_k, hist_take, window, token_len, has_pen_flag, G, stage_is_music};
    mx::array meta_arr(meta_vals, {9}, mx::int32);

    auto s1 = k_s1(
        {base_logits_2d, prev_target_1d, markov_w1, mw2_w, mw2_s, mw2_b, hist_tokens_arr, draft_tokens_arr, meta_arr, fmeta_arr},
        {{G * top_k}, {G * top_k}},
        {mx::int32, mx::float32},
        {G * 256, 1, 1},
        {256, 1, 1},
        {{"T", base_logits_2d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);

    auto s2 = k_s2(
        {s1[0], s1[1], u_rand_1d, meta_arr, fmeta_arr},
        {{1, top_k}, {1, top_k}, {1}, {1}},
        {mx::int32, mx::float32, mx::int32, mx::int32},
        {256, 1, 1},
        {256, 1, 1},
        {},
        std::nullopt,
        false,
        mx::Device::gpu);
    return {s2[0], s2[1], s2[2], s2[3]};
}

// 2e. Zero-JIT 4-Layer Batched State-Only GDN Commit-Verify Advance (`commit_verify` for `keep < verify_width`)!
// Advances 4 GDN layers' FP32 `[1, 16, 128, 128]` ssm_state in ONE Metal launch (24 buffers <= 31 Metal limit),
// templated on `KEEP` (`1..8` unrolled, ZERO `meta_arr` host->GPU allocation, bit-exact FP32 recurrence)!
inline std::vector<mx::array> fused_gdn_state_advance_4x(
    const mx::array& k0, const mx::array& v0, const mx::array& g0, const mx::array& b0, const mx::array& s0,
    const mx::array& k1, const mx::array& v1, const mx::array& g1, const mx::array& b1, const mx::array& s1,
    const mx::array& k2, const mx::array& v2, const mx::array& g2, const mx::array& b2, const mx::array& s2,
    const mx::array& k3, const mx::array& v3, const mx::array& g3, const mx::array& b3, const mx::array& s3,
    int keep) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_gdn_state_advance_4x_tk",
        {
            "k0", "v0", "g0", "b0", "s0",
            "k1", "v1", "g1", "b1", "s1",
            "k2", "v2", "g2", "b2", "s2",
            "k3", "v3", "g3", "b3", "s3"
        },
        {"o0", "o1", "o2", "o3"},
        R"(
            const uint global_sg = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (global_sg >= 8192u) return; // 4 layers * 16 heads * 128 v_rows

            const uint lyr = global_sg >> 11;       // 0..3
            const uint h = (global_sg >> 7) & 15u;  // 0..15
            const uint vr = global_sg & 127u;       // 0..127

            const device T* kp = (lyr == 0u) ? k0 : ((lyr == 1u) ? k1 : ((lyr == 2u) ? k2 : k3));
            const device T* vp = (lyr == 0u) ? v0 : ((lyr == 1u) ? v1 : ((lyr == 2u) ? v2 : v3));
            const device float* gp = (lyr == 0u) ? g0 : ((lyr == 1u) ? g1 : ((lyr == 2u) ? g2 : g3));
            const device T* bp = (lyr == 0u) ? b0 : ((lyr == 1u) ? b1 : ((lyr == 2u) ? b2 : b3));
            const device float* sinp = (lyr == 0u) ? s0 : ((lyr == 1u) ? s1 : ((lyr == 2u) ? s2 : s3));
            device float* soutp = (lyr == 0u) ? o0 : ((lyr == 1u) ? o1 : ((lyr == 2u) ? o2 : o3));

            const size_t st_row_off = (size_t(h) * 128u + size_t(vr)) * 128u;
            float4 s = reinterpret_cast<const device float4*>(sinp + st_row_off)[lane];

            #pragma clang loop unroll(full)
            for (int t = 0; t < KEEP; ++t) {
                const size_t th_off = size_t(t) * 16u + size_t(h);
                const size_t kv_off = th_off * 128u;
                vec<T, 4> k_raw = reinterpret_cast<const device vec<T, 4>*>(kp + kv_off)[lane];
                float4 kf = float4(float(k_raw[0]), float(k_raw[1]), float(k_raw[2]), float(k_raw[3]));
                const float gv = gp[th_off];
                const float bv = float(bp[th_off]);
                const float vv = float(vp[kv_off + size_t(vr)]);

                s *= gv;
                const float sk = simd_sum(metal::fma(s.x, kf.x, metal::fma(s.y, kf.y, metal::fma(s.z, kf.z, s.w * kf.w))));
                const float delta = (vv - sk) * bv;
                s = metal::fma(float4(delta), kf, s);
            }
            reinterpret_cast<device float4*>(soutp + st_row_off)[lane] = s;
        )",
        simd_header(),
        true,
        false);

    auto c = [](const mx::array& a) -> mx::array { return a.flags().row_contiguous ? a : mx::contiguous(a); };
    mx::Shape st_shape = {1, 16, 128, 128};
    return kernel(
        {
            c(k0), c(v0), c(g0), c(b0), c(s0),
            c(k1), c(v1), c(g1), c(b1), c(s1),
            c(k2), c(v2), c(g2), c(b2), c(s2),
            c(k3), c(v3), c(g3), c(b3), c(s3)
        },
        {st_shape, st_shape, st_shape, st_shape},
        {mx::float32, mx::float32, mx::float32, mx::float32},
        {2048 * 128, 1, 1},
        {128, 1, 1},
        {{"T", k0.dtype()}, {"KEEP", keep}},
        std::nullopt,
        false,
        mx::Device::gpu);
}

// 2f. Zero-JIT Split-K GQA FlashAttention (H_q=8, H_kv=2, D=256) reading `ctx_cache[layer] + blk` with ZERO cache mutation!
// Outputs `[Q_LEN, 2048]` directly (eliminates `with_block` slice_update AND post-SDPA transpose + reshape)!
inline mx::array fused_gqa_sdpa_d256_with_block(
    const mx::array& q_4d,    // [1, 8, Q_LEN, 256] BF16
    const mx::array& k_ctx,   // [N_L, 2, CAP, 256] BF16
    const mx::array& v_ctx,   // [N_L, 2, CAP, 256] BF16
    const mx::array& k_blk,   // [1, 2, Q_LEN, 256] BF16
    const mx::array& v_blk,   // [1, 2, Q_LEN, 256] BF16
    int layer_idx,
    int ctx_len,
    int is_causal) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_gqa_sdpa_d256_blk",
        {"q", "k_ctx", "v_ctx", "k_blk", "v_blk", "meta"},
        {"out"},
        R"(
            const uint q_pos = threadgroup_position_in_grid.x;
            const uint h = threadgroup_position_in_grid.y;      // 0..7
            const uint sg_id = simdgroup_index_in_threadgroup;  // 0..3
            const uint lane = thread_index_in_simdgroup;        // 0..31

            const int layer_idx = meta[0];
            const int ctx_len = meta[1];
            const int cap = meta[2];
            const int q_len = meta[3];
            const int is_causal = meta[4];
            if (int(q_pos) >= q_len || h >= 8u) return;

            const uint kvh = h >> 2; // 4:1 GQA (0 or 1)
            const int total_kv = (is_causal != 0) ? (ctx_len + int(q_pos) + 1) : (ctx_len + q_len);

            const size_t q_off = (size_t(h) * size_t(q_len) + size_t(q_pos)) * 256u;
            const device vec<T, 4>* q4 = reinterpret_cast<const device vec<T, 4>*>(q + q_off);
            vec<T, 4> vq0 = q4[lane];
            vec<T, 4> vq1 = q4[32u + lane];
            const float4 q0 = float4(float(vq0[0]), float(vq0[1]), float(vq0[2]), float(vq0[3])) * 0.0625f;
            const float4 q1 = float4(float(vq1[0]), float(vq1[1]), float(vq1[2]), float(vq1[3])) * 0.0625f;

            const size_t ctx_head_off = (size_t(layer_idx) * 2u + size_t(kvh)) * size_t(cap) * 256u;
            const size_t blk_head_off = size_t(kvh) * size_t(q_len) * 256u;
            const device vec<T, 4>* kc4 = reinterpret_cast<const device vec<T, 4>*>(k_ctx + ctx_head_off);
            const device vec<T, 4>* vc4 = reinterpret_cast<const device vec<T, 4>*>(v_ctx + ctx_head_off);
            const device vec<T, 4>* kb4 = reinterpret_cast<const device vec<T, 4>*>(k_blk + blk_head_off);
            const device vec<T, 4>* vb4 = reinterpret_cast<const device vec<T, 4>*>(v_blk + blk_head_off);

            float m = -INFINITY;
            float l = 0.0f;
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);

            for (int t = int(sg_id); t < total_kv; t += 4) {
                vec<T, 4> vk0, vk1, vv0, vv1;
                if (t < ctx_len) {
                    const size_t tok_v = size_t(t) * 64u;
                    vk0 = kc4[tok_v + lane];
                    vk1 = kc4[tok_v + 32u + lane];
                    vv0 = vc4[tok_v + lane];
                    vv1 = vc4[tok_v + 32u + lane];
                } else {
                    const size_t tok_v = size_t(t - ctx_len) * 64u;
                    vk0 = kb4[tok_v + lane];
                    vk1 = kb4[tok_v + 32u + lane];
                    vv0 = vb4[tok_v + lane];
                    vv1 = vb4[tok_v + 32u + lane];
                }
                float part = metal::fma(q0.x, float(vk0[0]),
                             metal::fma(q0.y, float(vk0[1]),
                             metal::fma(q0.z, float(vk0[2]),
                             metal::fma(q0.w, float(vk0[3]),
                             metal::fma(q1.x, float(vk1[0]),
                             metal::fma(q1.y, float(vk1[1]),
                             metal::fma(q1.z, float(vk1[2]), q1.w * float(vk1[3]))))))));
                float sc = simd_sum(part);
                float m_new = max(m, sc);
                float alpha = (l > 0.0f) ? metal::exp(m - m_new) : 0.0f;
                float p = metal::exp(sc - m_new);
                l = l * alpha + p;
                acc0 = acc0 * alpha + p * float4(float(vv0[0]), float(vv0[1]), float(vv0[2]), float(vv0[3]));
                acc1 = acc1 * alpha + p * float4(float(vv1[0]), float(vv1[1]), float(vv1[2]), float(vv1[3]));
                m = m_new;
            }

            threadgroup float tg_m[4];
            threadgroup float tg_l[4];
            threadgroup float4 tg_a0[4][32];
            threadgroup float4 tg_a1[4][32];
            if (lane == 0) {
                tg_m[sg_id] = m;
                tg_l[sg_id] = l;
            }
            tg_a0[sg_id][lane] = acc0;
            tg_a1[sg_id][lane] = acc1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0) {
                float M = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
                float L = 0.0f;
                float4 out0 = float4(0.0f);
                float4 out1 = float4(0.0f);
                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                    if (tg_l[s] > 0.0f) {
                        float w = metal::exp(tg_m[s] - M);
                        L += tg_l[s] * w;
                        out0 += tg_a0[s][lane] * w;
                        out1 += tg_a1[s][lane] * w;
                    }
                }
                const float inv_L = 1.0f / max(L, 1e-20f);
                out0 *= inv_L;
                out1 *= inv_L;
                const size_t out_off = size_t(q_pos) * 2048u + size_t(h) * 256u;
                device vec<T, 4>* o4 = reinterpret_cast<device vec<T, 4>*>(out + out_off);
                o4[lane] = vec<T, 4>(T(out0.x), T(out0.y), T(out0.z), T(out0.w));
                o4[32u + lane] = vec<T, 4>(T(out1.x), T(out1.y), T(out1.z), T(out1.w));
            }
        )",
        simd_header(),
        true,
        false);

    int q_len = q_4d.shape(2);
    int cap = k_ctx.shape(2);
    int32_t meta_vals[5] = {layer_idx, ctx_len, cap, q_len, is_causal};
    mx::array meta_arr(meta_vals, {5}, mx::int32);
    auto c = [](const mx::array& a) -> mx::array { return a.flags().row_contiguous ? a : mx::contiguous(a); };
    return kernel(
        {c(q_4d), k_ctx, v_ctx, c(k_blk), c(v_blk), meta_arr},
        {{q_len, 2048}},
        {q_4d.dtype()},
        {q_len * 128, 8, 1},
        {128, 1, 1},
        {{"T", q_4d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu)[0];
}

// 2g. Zero-JIT Register-Resident Target LM GDN Scan (`S <= 16`): 2.07x faster than gated_delta_update, exact FP32 state!
inline std::pair<mx::array, mx::array> fused_lm_gdn_scan_small(
    const mx::array& q,     // [1, S, 16, 128] BF16
    const mx::array& k,     // [1, S, 16, 128] BF16
    const mx::array& v,     // [1, S, 16, 128] BF16
    const mx::array& g,     // [1, S, 16] FP32
    const mx::array& b,     // [1, S, 16] BF16
    const mx::array& s_in)  // [1, 16, 128, 128] FP32
{
    static auto kernel = mx::fast::metal_kernel(
        "ace_lm_gdn_scan_small",
        {"q", "k", "v", "g", "b", "s_in"},
        {"y_out", "s_out"},
        R"(
            const uint global_sg = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (global_sg >= 2048u) return; // 16 heads * 128 v_rows

            const uint h = global_sg >> 7;    // 0..15
            const uint vr = global_sg & 127u; // 0..127
            const int S = q_shape[1];

            const size_t st_row = (size_t(h) * 128u + size_t(vr)) * 128u;
            float4 s = reinterpret_cast<const device float4*>(s_in + st_row)[lane];

            for (int t = 0; t < S; ++t) {
                const size_t th = size_t(t) * 16u + size_t(h);
                const size_t qkv_off = th * 128u;
                vec<T, 4> kr = reinterpret_cast<const device vec<T, 4>*>(k + qkv_off)[lane];
                vec<T, 4> qr = reinterpret_cast<const device vec<T, 4>*>(q + qkv_off)[lane];
                float4 kf = float4(float(kr[0]), float(kr[1]), float(kr[2]), float(kr[3]));
                float4 qf = float4(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3]));
                const float gv = g[th];
                const float bv = float(b[th]);
                const float vv = float(v[qkv_off + size_t(vr)]);

                s *= gv;
                const float sk = simd_sum(metal::fma(s.x, kf.x, metal::fma(s.y, kf.y, metal::fma(s.z, kf.z, s.w * kf.w))));
                const float delta = (vv - sk) * bv;
                s = metal::fma(float4(delta), kf, s);
                const float yv = simd_sum(metal::fma(s.x, qf.x, metal::fma(s.y, qf.y, metal::fma(s.z, qf.z, s.w * qf.w))));
                if (lane == 0) y_out[qkv_off + size_t(vr)] = T(yv);
            }
            reinterpret_cast<device float4*>(s_out + st_row)[lane] = s;
        )",
        simd_header(),
        true,
        false);

    int S = q.shape(1);
    auto r = kernel(
        {q, k, v, g, b, s_in},
        {{1, S, 16, 128}, {1, 16, 128, 128}},
        {q.dtype(), mx::float32},
        {512 * 128, 1, 1},
        {128, 1, 1},
        {{"T", q.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return {r[0], r[1]};
}

// 2h. Zero-JIT Fused Target LM GDN Conv4 + SiLU + Q/K L2 Norm + G/Beta + ConvState Prep (`S <= 16`)!
// Replaces 6 separate kernels per Target LM GDN layer (concat + conv4 + silu + q_rms + k_rms + g/beta)!
inline std::vector<mx::array> fused_lm_gdn_conv4_prep(
    const mx::array& qkvzba_2d, // [S, 8224] BF16
    const mx::array& c_state,   // [1, 3, 6144] BF16
    const mx::array& conv_w,    // [4, 6144] BF16 (tap-major coalesced)
    const mx::array& a_log,     // [16] BF16
    const mx::array& dt_bias,   // [16] BF16
    bool verify_mode) {
    auto get_kernel = [](bool is_ver) -> mx::fast::CustomKernelFunction {
        auto make_src = [](bool write_full_conv) {
            std::string body = R"(
                const uint pair_id = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const int S = qkvzba_shape[0];
                if (pair_id >= uint(S * 16)) return;

                const int t = int(pair_id >> 4);
                const int h = int(pair_id & 15u);
                const uint ch_q4 = uint(h) * 32u + lane;
                const uint ch_k4 = 512u + ch_q4;
                const uint ch_v4 = 1024u + ch_q4;

                const device vec<T, 4>* qkv4 = reinterpret_cast<const device vec<T, 4>*>(qkvzba);
                const device vec<T, 4>* cst4 = reinterpret_cast<const device vec<T, 4>*>(c_state);
                const device vec<T, 4>* cw4 = reinterpret_cast<const device vec<T, 4>*>(conv_w);
                device vec<T, 4>* cout4 = reinterpret_cast<device vec<T, 4>*>(conv_out_state);

                float4 aq = float4(0.0f), ak = float4(0.0f), av = float4(0.0f);
                #pragma clang loop unroll(full)
                for (int k = 0; k < 4; ++k) {
                    int st = t - (3 - k);
                    vec<T, 4> xq, xk, xv;
                    if (st < 0) {
                        const size_t c_off = size_t(3 + st) * 1536u; // 6144 / 4
                        xq = cst4[c_off + ch_q4];
                        xk = cst4[c_off + ch_k4];
                        xv = cst4[c_off + ch_v4];
                    } else {
                        const size_t r_off = size_t(st) * 2056u;     // 8224 / 4
                        xq = qkv4[r_off + ch_q4];
                        xk = qkv4[r_off + ch_k4];
                        xv = qkv4[r_off + ch_v4];
                    }
                    const size_t w_off = size_t(k) * 1536u;
                    vec<T, 4> wq = cw4[w_off + ch_q4], wk = cw4[w_off + ch_k4], wv = cw4[w_off + ch_v4];
                    aq = metal::fma(float4(float(xq[0]), float(xq[1]), float(xq[2]), float(xq[3])),
                                    float4(float(wq[0]), float(wq[1]), float(wq[2]), float(wq[3])), aq);
                    ak = metal::fma(float4(float(xk[0]), float(xk[1]), float(xk[2]), float(xk[3])),
                                    float4(float(wk[0]), float(wk[1]), float(wk[2]), float(wk[3])), ak);
                    av = metal::fma(float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3])),
                                    float4(float(wv[0]), float(wv[1]), float(wv[2]), float(wv[3])), av);
                }

                // Write conv_state / verify_conv_input (row-contiguous [1, S+3 or 3, 6144])
                __CONV_STATE_WRITE__

                float4 cq = float4(float(T(aq.x)), float(T(aq.y)), float(T(aq.z)), float(T(aq.w)));
                float4 ck = float4(float(T(ak.x)), float(T(ak.y)), float(T(ak.z)), float(T(ak.w)));
                float4 cv = float4(float(T(av.x)), float(T(av.y)), float(T(av.z)), float(T(av.w)));
                float4 qv = float4(
                    float(T(cq.x / (1.0f + metal::exp(-cq.x)))), float(T(cq.y / (1.0f + metal::exp(-cq.y)))),
                    float(T(cq.z / (1.0f + metal::exp(-cq.z)))), float(T(cq.w / (1.0f + metal::exp(-cq.w)))));
                float4 kv = float4(
                    float(T(ck.x / (1.0f + metal::exp(-ck.x)))), float(T(ck.y / (1.0f + metal::exp(-ck.y)))),
                    float(T(ck.z / (1.0f + metal::exp(-ck.z)))), float(T(ck.w / (1.0f + metal::exp(-ck.w)))));
                float4 vv = float4(
                    float(T(cv.x / (1.0f + metal::exp(-cv.x)))), float(T(cv.y / (1.0f + metal::exp(-cv.y)))),
                    float(T(cv.z / (1.0f + metal::exp(-cv.z)))), float(T(cv.w / (1.0f + metal::exp(-cv.w)))));

                float q_sq = metal::fma(qv.x, qv.x, metal::fma(qv.y, qv.y, metal::fma(qv.z, qv.z, qv.w * qv.w)));
                float k_sq = metal::fma(kv.x, kv.x, metal::fma(kv.y, kv.y, metal::fma(kv.z, kv.z, kv.w * kv.w)));
                const float q_inv = metal::rsqrt(simd_sum(q_sq) + 1e-6f) * 0.08838834764831845f; // 128^-0.5
                const float k_inv = metal::rsqrt(simd_sum(k_sq) + 1e-6f);

                const size_t dst_base = (size_t(t) * 16u + size_t(h)) * 128u;
                float4 qf = qv * q_inv;
                float4 kf = kv * k_inv;
                reinterpret_cast<device vec<T, 4>*>(q_out + dst_base)[lane] = vec<T, 4>(T(qf.x), T(qf.y), T(qf.z), T(qf.w));
                reinterpret_cast<device vec<T, 4>*>(k_out + dst_base)[lane] = vec<T, 4>(T(kf.x), T(kf.y), T(kf.z), T(kf.w));
                reinterpret_cast<device vec<T, 4>*>(v_out + dst_base)[lane] = vec<T, 4>(T(vv.x), T(vv.y), T(vv.z), T(vv.w));

                if (lane == 0) {
                    const size_t row_off = size_t(t) * 8224u;
                    const float bv = float(qkvzba[row_off + 8192u + size_t(h)]);
                    const float av_g = float(qkvzba[row_off + 8208u + size_t(h)]) + float(dt_bias[h]);
                    const float sp = (av_g > 20.0f) ? av_g : metal::log(1.0f + metal::exp(av_g));
                    const float g_val = metal::exp(-metal::exp(float(a_log[h])) * sp);
                    const float b_val = 1.0f / (1.0f + metal::exp(-bv));
                    const size_t gb_dst = size_t(t) * 16u + size_t(h);
                    g_out[gb_dst] = g_val;
                    beta_out[gb_dst] = T(b_val);
                }
            )";
            std::string write_code = write_full_conv
                ? R"(
                    if (t == 0) {
                        #pragma clang loop unroll(full)
                        for (int c = 0; c < 3; ++c) {
                            const size_t c_off = size_t(c) * 1536u;
                            cout4[c_off + ch_q4] = cst4[c_off + ch_q4];
                            cout4[c_off + ch_k4] = cst4[c_off + ch_k4];
                            cout4[c_off + ch_v4] = cst4[c_off + ch_v4];
                        }
                    }
                    {
                        const size_t r_off = size_t(t) * 2056u;
                        const size_t d_off = size_t(t + 3) * 1536u;
                        cout4[d_off + ch_q4] = qkv4[r_off + ch_q4];
                        cout4[d_off + ch_k4] = qkv4[r_off + ch_k4];
                        cout4[d_off + ch_v4] = qkv4[r_off + ch_v4];
                    }
                )"
                : R"(
                    if (t == 0) {
                        #pragma clang loop unroll(full)
                        for (int c = 0; c < 3; ++c) {
                            int src = S - 3 + c;
                            const size_t d_off = size_t(c) * 1536u;
                            if (src < 0) {
                                const size_t c_off = size_t(3 + src) * 1536u;
                                cout4[d_off + ch_q4] = cst4[c_off + ch_q4];
                                cout4[d_off + ch_k4] = cst4[c_off + ch_k4];
                                cout4[d_off + ch_v4] = cst4[c_off + ch_v4];
                            } else {
                                const size_t r_off = size_t(src) * 2056u;
                                cout4[d_off + ch_q4] = qkv4[r_off + ch_q4];
                                cout4[d_off + ch_k4] = qkv4[r_off + ch_k4];
                                cout4[d_off + ch_v4] = qkv4[r_off + ch_v4];
                            }
                        }
                    }
                )";
            size_t pos = body.find("__CONV_STATE_WRITE__");
            if (pos != std::string::npos) body.replace(pos, 20, write_code);
            return body;
        };
        static auto k_ver = mx::fast::metal_kernel(
            "ace_lm_gdn_conv4_prep_ver",
            {"qkvzba", "c_state", "conv_w", "a_log", "dt_bias"},
            {"conv_out_state", "q_out", "k_out", "v_out", "g_out", "beta_out"},
            make_src(true),
            simd_header(),
            true,
            false);
        static auto k_dec = mx::fast::metal_kernel(
            "ace_lm_gdn_conv4_prep_dec",
            {"qkvzba", "c_state", "conv_w", "a_log", "dt_bias"},
            {"conv_out_state", "q_out", "k_out", "v_out", "g_out", "beta_out"},
            make_src(false),
            simd_header(),
            true,
            false);
        return is_ver ? k_ver : k_dec;
    };

    int S = qkvzba_2d.shape(0);
    int num_tgs = (S * 16 + 3) / 4;
    mx::Shape c_shape = verify_mode ? mx::Shape{1, S + 3, 6144} : mx::Shape{1, 3, 6144};
    auto fn = get_kernel(verify_mode);
    return fn(
        {qkvzba_2d, c_state, conv_w, a_log, dt_bias},
        {c_shape, {1, S, 16, 128}, {1, S, 16, 128}, {1, S, 16, 128}, {1, S, 16}, {1, S, 16}},
        {qkvzba_2d.dtype(), qkvzba_2d.dtype(), qkvzba_2d.dtype(), qkvzba_2d.dtype(), mx::float32, qkvzba_2d.dtype()},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {{"T", qkvzba_2d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
}

// 2i. Zero-JIT Vectorized Gated RMSNorm * SiLU for Target LM BF16 GDN (`y [1, S, 16, 128] BF16`, `z` at `qkvzba[6144:]`)
inline mx::array fused_lm_gated_rmsnorm_silu(
    const mx::array& gdu_y,     // [1, S, 16, 128] BF16
    const mx::array& weight,    // [128] BF16
    const mx::array& qkvzba_2d) // [S, 8224] BF16
{
    static auto kernel = mx::fast::metal_kernel(
        "ace_lm_gated_rmsnorm_silu_v4",
        {"gdu_y", "weight", "qkvzba"},
        {"y"},
        R"(
            const uint vec_id = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const int S = qkvzba_shape[0];
            if (vec_id >= uint(S * 16)) return;

            const int t = int(vec_id >> 4);
            const int h = int(vec_id & 15u);
            const size_t src_base = (size_t(t) * 16u + size_t(h)) * 128u;
            const size_t z_base = size_t(t) * 8224u + 6144u + size_t(h) * 128u;
            const size_t out_base = size_t(t) * 2048u + size_t(h) * 128u;

            vec<T, 4> raw = reinterpret_cast<const device vec<T, 4>*>(gdu_y + src_base)[lane];
            float4 vals = float4(float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]));
            float sq_sum = metal::fma(vals.x, vals.x, metal::fma(vals.y, vals.y, metal::fma(vals.z, vals.z, vals.w * vals.w)));
            const float inv_rms = metal::rsqrt(simd_sum(sq_sum) / 128.0f + 1.0e-6f);

            vec<T, 4> vw = reinterpret_cast<const device vec<T, 4>*>(weight)[lane];
            vec<T, 4> vz = reinterpret_cast<const device vec<T, 4>*>(qkvzba + z_base)[lane];
            float4 fz = float4(float(vz[0]), float(vz[1]), float(vz[2]), float(vz[3]));
            vec<T, 4> vo = vec<T, 4>(
                T(float(T(vals.x * inv_rms * float(vw[0]))) * (fz.x / (1.0f + metal::exp(-fz.x)))),
                T(float(T(vals.y * inv_rms * float(vw[1]))) * (fz.y / (1.0f + metal::exp(-fz.y)))),
                T(float(T(vals.z * inv_rms * float(vw[2]))) * (fz.z / (1.0f + metal::exp(-fz.z)))),
                T(float(T(vals.w * inv_rms * float(vw[3]))) * (fz.w / (1.0f + metal::exp(-fz.w)))));
            reinterpret_cast<device vec<T, 4>*>(y + out_base)[lane] = vo;
        )",
        simd_header(),
        true,
        false);

    int S = qkvzba_2d.shape(0);
    int num_tgs = (S * 16 + 3) / 4;
    return kernel(
        {gdu_y, weight, qkvzba_2d},
        {{S, 2048}},
        {qkvzba_2d.dtype()},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {{"T", qkvzba_2d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu)[0];
}

// 3. Zero-JIT Vectorized DiT OffsetRMSNorm (`(x / rms(x)) * (1 + weight)`)
inline mx::array fused_offset_rms_norm(const mx::array& x, const mx::array& weight) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_offset_rms_norm_vec4",
        {"x", "weight"},
        {"y"},
        R"(
            const uint row = threadgroup_position_in_grid.x;
            const uint num_rows = uint(x_shape[0]);
            const uint tid = thread_index_in_threadgroup;
            const uint sg_id = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (row >= num_rows) return;

            threadgroup float sg_sums[8];
            const size_t base = size_t(row) * size_t(DIM);
            const uint vec_dim = uint(DIM) >> 2;
            const device vec<T, 4>* x4 = reinterpret_cast<const device vec<T, 4>*>(x + base);
            const device vec<T, 4>* w4 = reinterpret_cast<const device vec<T, 4>*>(weight);
            device vec<T, 4>* y4 = reinterpret_cast<device vec<T, 4>*>(y + base);

            float local_sq = 0.0f;
            float4 cached[2]; // covers DIM <= 2048 (8 elems = 2 vec4 per thread!)
            const bool fit_regs = (vec_dim <= 512u);
            if (fit_regs) {
                if (tid < vec_dim) {
                    vec<T, 4> vx = x4[tid];
                    float4 f = float4(float(vx[0]), float(vx[1]), float(vx[2]), float(vx[3]));
                    cached[0] = f;
                    local_sq = metal::fma(f.x, f.x, metal::fma(f.y, f.y, metal::fma(f.z, f.z, f.w * f.w)));
                }
                if (tid + 256u < vec_dim) {
                    vec<T, 4> vx = x4[tid + 256u];
                    float4 f = float4(float(vx[0]), float(vx[1]), float(vx[2]), float(vx[3]));
                    cached[1] = f;
                    local_sq = metal::fma(f.x, f.x, metal::fma(f.y, f.y, metal::fma(f.z, f.z, metal::fma(f.w, f.w, local_sq))));
                }
            } else {
                for (uint d = tid; d < vec_dim; d += 256u) {
                    vec<T, 4> vx = x4[d];
                    float4 f = float4(float(vx[0]), float(vx[1]), float(vx[2]), float(vx[3]));
                    local_sq = metal::fma(f.x, f.x, metal::fma(f.y, f.y, metal::fma(f.z, f.z, metal::fma(f.w, f.w, local_sq))));
                }
            }
            float sg_sq = simd_sum(local_sq);
            if (lane == 0) sg_sums[sg_id] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0) {
                float partial = (lane < 8) ? sg_sums[lane] : 0.0f;
                float total_sq = simd_sum(partial);
                if (lane == 0) sg_sums[0] = metal::rsqrt(total_sq / float(DIM) + 1.0e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_rms = sg_sums[0];
            if (fit_regs) {
                if (tid < vec_dim) {
                    vec<T, 4> vw = w4[tid];
                    float4 f = cached[0] * inv_rms;
                    y4[tid] = vec<T, 4>(
                        T(f.x * (1.0f + float(vw[0]))), T(f.y * (1.0f + float(vw[1]))),
                        T(f.z * (1.0f + float(vw[2]))), T(f.w * (1.0f + float(vw[3]))));
                }
                if (tid + 256u < vec_dim) {
                    vec<T, 4> vw = w4[tid + 256u];
                    float4 f = cached[1] * inv_rms;
                    y4[tid + 256u] = vec<T, 4>(
                        T(f.x * (1.0f + float(vw[0]))), T(f.y * (1.0f + float(vw[1]))),
                        T(f.z * (1.0f + float(vw[2]))), T(f.w * (1.0f + float(vw[3]))));
                }
            } else {
                for (uint d = tid; d < vec_dim; d += 256u) {
                    vec<T, 4> vx = x4[d];
                    vec<T, 4> vw = w4[d];
                    y4[d] = vec<T, 4>(
                        T(float(vx[0]) * inv_rms * (1.0f + float(vw[0]))),
                        T(float(vx[1]) * inv_rms * (1.0f + float(vw[1]))),
                        T(float(vx[2]) * inv_rms * (1.0f + float(vw[2]))),
                        T(float(vx[3]) * inv_rms * (1.0f + float(vw[3]))));
                }
            }
        )",
        simd_header(),
        true,
        false);

    auto orig_shape = x.shape();
    int dim = orig_shape.back();
    int rows = static_cast<int>(x.size() / dim);
    mx::array flat = (x.ndim() == 2 && x.flags().row_contiguous)
        ? x
        : mx::reshape(mx::contiguous(x), {rows, dim});
    auto outs = kernel(
        {flat, weight},
        {{rows, dim}},
        {x.dtype()},
        {rows * 256, 1, 1},
        {256, 1, 1},
        {{"DIM", dim}, {"T", x.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return (x.ndim() == 2) ? outs[0] : mx::reshape(outs[0], orig_shape);
}

// 3b. Zero-JIT Fused ResidualAdd + OffsetRMSNorm: returns `{h = x + upd, h_norm = OffsetRMSNorm(h, weight)}`!
// Eliminates 47 kernel launches & 47 full `[L, 2048]` round-trips per DiT NFE (bit-exact BF16!).
inline std::pair<mx::array, mx::array> fused_add_offset_rmsnorm(
    const mx::array& x_2d,
    const mx::array& upd_2d,
    const mx::array& weight) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_add_offset_rms_norm_vec4",
        {"x", "upd", "weight"},
        {"h_out", "norm_out"},
        R"(
            const uint row = threadgroup_position_in_grid.x;
            const uint num_rows = uint(x_shape[0]);
            const uint tid = thread_index_in_threadgroup;
            const uint sg_id = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (row >= num_rows) return;

            threadgroup float sg_sums[8];
            const size_t base = size_t(row) * size_t(DIM);
            const uint vec_dim = uint(DIM) >> 2;
            const device vec<T, 4>* x4 = reinterpret_cast<const device vec<T, 4>*>(x + base);
            const device vec<T, 4>* u4 = reinterpret_cast<const device vec<T, 4>*>(upd + base);
            const device vec<T, 4>* w4 = reinterpret_cast<const device vec<T, 4>*>(weight);
            device vec<T, 4>* h4 = reinterpret_cast<device vec<T, 4>*>(h_out + base);
            device vec<T, 4>* n4 = reinterpret_cast<device vec<T, 4>*>(norm_out + base);

            float local_sq = 0.0f;
            float4 cached[2];
            if (tid < vec_dim) {
                vec<T, 4> vx = x4[tid];
                vec<T, 4> vu = u4[tid];
                vec<T, 4> vh = vec<T, 4>(
                    T(float(vx[0]) + float(vu[0])), T(float(vx[1]) + float(vu[1])),
                    T(float(vx[2]) + float(vu[2])), T(float(vx[3]) + float(vu[3])));
                h4[tid] = vh;
                float4 f = float4(float(vh[0]), float(vh[1]), float(vh[2]), float(vh[3]));
                cached[0] = f;
                local_sq = metal::fma(f.x, f.x, metal::fma(f.y, f.y, metal::fma(f.z, f.z, f.w * f.w)));
            }
            if (tid + 256u < vec_dim) {
                vec<T, 4> vx = x4[tid + 256u];
                vec<T, 4> vu = u4[tid + 256u];
                vec<T, 4> vh = vec<T, 4>(
                    T(float(vx[0]) + float(vu[0])), T(float(vx[1]) + float(vu[1])),
                    T(float(vx[2]) + float(vu[2])), T(float(vx[3]) + float(vu[3])));
                h4[tid + 256u] = vh;
                float4 f = float4(float(vh[0]), float(vh[1]), float(vh[2]), float(vh[3]));
                cached[1] = f;
                local_sq = metal::fma(f.x, f.x, metal::fma(f.y, f.y, metal::fma(f.z, f.z, metal::fma(f.w, f.w, local_sq))));
            }

            float sg_sq = simd_sum(local_sq);
            if (lane == 0) sg_sums[sg_id] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0) {
                float partial = (lane < 8) ? sg_sums[lane] : 0.0f;
                float total_sq = simd_sum(partial);
                if (lane == 0) sg_sums[0] = metal::rsqrt(total_sq / float(DIM) + 1.0e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_rms = sg_sums[0];
            if (tid < vec_dim) {
                vec<T, 4> vw = w4[tid];
                float4 f = cached[0] * inv_rms;
                n4[tid] = vec<T, 4>(
                    T(f.x * (1.0f + float(vw[0]))), T(f.y * (1.0f + float(vw[1]))),
                    T(f.z * (1.0f + float(vw[2]))), T(f.w * (1.0f + float(vw[3]))));
            }
            if (tid + 256u < vec_dim) {
                vec<T, 4> vw = w4[tid + 256u];
                float4 f = cached[1] * inv_rms;
                n4[tid + 256u] = vec<T, 4>(
                    T(f.x * (1.0f + float(vw[0]))), T(f.y * (1.0f + float(vw[1]))),
                    T(f.z * (1.0f + float(vw[2]))), T(f.w * (1.0f + float(vw[3]))));
            }
        )",
        simd_header(),
        true,
        false);

    int rows = x_2d.shape(0);
    int dim = x_2d.shape(1);
    auto x_c = x_2d.flags().row_contiguous ? x_2d : mx::contiguous(x_2d);
    auto u_c = upd_2d.flags().row_contiguous ? upd_2d : mx::contiguous(upd_2d);
    auto outs = kernel(
        {x_c, u_c, weight},
        {{rows, dim}, {rows, dim}},
        {x_2d.dtype(), x_2d.dtype()},
        {rows * 256, 1, 1},
        {256, 1, 1},
        {{"DIM", dim}, {"T", x_2d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return {outs[0], outs[1]};
}

// 3c. Zero-JIT Fused Split + SwiGLU (`[L, 2*D] -> [L, D]`, vectorized vec4, eliminates strided split copies!)
inline mx::array fused_split_swiglu(const mx::array& gu_2d) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_fused_split_swiglu_vec4",
        {"gu"},
        {"y"},
        R"(
            const uint gid = thread_position_in_grid.x;
            const uint row = thread_position_in_grid.y;
            const uint rows = uint(gu_shape[0]);
            const uint half_dim = uint(gu_shape[1]) >> 1;
            const uint vec_half = half_dim >> 2;
            if (row >= rows || gid >= vec_half) return;

            const size_t in_base = size_t(row) * size_t(half_dim * 2u);
            const size_t out_base = size_t(row) * size_t(half_dim);
            const device vec<T, 4>* g4 = reinterpret_cast<const device vec<T, 4>*>(gu + in_base);
            const device vec<T, 4>* u4 = reinterpret_cast<const device vec<T, 4>*>(gu + in_base + half_dim);
            device vec<T, 4>* y4 = reinterpret_cast<device vec<T, 4>*>(y + out_base);

            vec<T, 4> vg = g4[gid];
            vec<T, 4> vu = u4[gid];
            vec<T, 4> vo;
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                float gf = float(vg[c]);
                float silu_g = gf / (1.0f + metal::exp(-gf));
                vo[c] = T(silu_g * float(vu[c]));
            }
            y4[gid] = vo;
        )",
        simd_header(),
        true,
        false);

    int rows = gu_2d.shape(0);
    int half_dim = gu_2d.shape(1) / 2;
    int vec_half = half_dim / 4;
    auto gu_c = gu_2d.flags().row_contiguous ? gu_2d : mx::contiguous(gu_2d);
    auto outs = kernel(
        {gu_c},
        {{rows, half_dim}},
        {gu_2d.dtype()},
        {vec_half, rows, 1},
        {std::min(256, vec_half), 1, 1},
        {{"T", gu_2d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return outs[0];
}

// 3d. Zero-JIT Fused DiT 16-KV Refiner Cross-Attention + ResidualAdd + OffsetRMSNorm!
// Supports B_cfg = 1 or 2 (`x_2d` has shape `[B_cfg * L_per, 2048]`) for batched Classifier-Free Guidance!
inline std::pair<mx::array, mx::array> fused_dit_refiner_add_rmsnorm(
    const mx::array& x_2d,      // [B_cfg * L_per, 2048] BF16
    const mx::array& upd_2d,    // [B_cfg * L_per, 2048] BF16
    const mx::array& query,     // GDN: [B_cfg, L_per, 16, 128] BF16 | FullAttn: [B_cfg, 8, L_per, 256] BF16
    const mx::array& rf_key,    // [1, H, 16, D] BF16
    const mx::array& rf_value,  // [1, H, 16, D] BF16
    const mx::array& post_ln,   // [2048] BF16
    float rf_scale,
    int audio_start,
    int valid_end,
    bool is_linear,
    int b_cfg = 1) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_dit_refiner_add_rmsnorm",
        {"x", "upd", "query", "rf_key", "rf_value", "post_ln", "meta", "fmeta"},
        {"h_out", "norm_out"},
        R"(
            const uint row = threadgroup_position_in_grid.x;
            const uint sg_id = simdgroup_index_in_threadgroup;  // 0..7
            const uint lane = thread_index_in_simdgroup;        // 0..31

            const int L_per = meta[0];
            const int audio_start = meta[1];
            const int valid_end = meta[2];
            const int total_rows = x_shape[0];
            if (int(row) >= total_rows) return;

            const int b = (B_CFG == 1) ? 0 : (int(row) >= L_per ? 1 : 0);
            const int local_row = (B_CFG == 1) ? int(row) : (int(row) - b * L_per);
            const float ref_scale = fmeta[0];
            const bool do_ref = (local_row >= audio_start && local_row < valid_end);
            const size_t row_base = size_t(row) * 2048u;

            float4 h_f[2];
            const uint col_v0 = sg_id * 64u + lane;
            const uint col_v1 = sg_id * 64u + 32u + lane;

            const device vec<T, 4>* x4 = reinterpret_cast<const device vec<T, 4>*>(x + row_base);
            const device vec<T, 4>* u4 = reinterpret_cast<const device vec<T, 4>*>(upd + row_base);
            const device vec<T, 4>* w4 = reinterpret_cast<const device vec<T, 4>*>(post_ln);
            device vec<T, 4>* h4 = reinterpret_cast<device vec<T, 4>*>(h_out + row_base);
            device vec<T, 4>* n4 = reinterpret_cast<device vec<T, 4>*>(norm_out + row_base);

            vec<T, 4> vx0 = x4[col_v0], vx1 = x4[col_v1];
            vec<T, 4> vu0 = u4[col_v0], vu1 = u4[col_v1];
            float4 d0(0.0f), d1(0.0f);

            if (do_ref) {
                if (IS_LINEAR != 0) {
                    constexpr float inv_sqrt_d = 0.08838834764831845f; // 128^-0.5
                    #pragma clang loop unroll(full)
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint h = sg_id * 2u + uint(sub);
                        const uint q_v = row * 512u + h * 32u + lane;
                        vec<T, 4> vq = reinterpret_cast<const device vec<T, 4>*>(query)[q_v];
                        float4 qf = float4(float(vq[0]), float(vq[1]), float(vq[2]), float(vq[3]));

                        float scores[16];
                        float max_s = -INFINITY;
                        const device vec<T, 4>* k4 = reinterpret_cast<const device vec<T, 4>*>(rf_key + size_t(h) * 16u * 128u);
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 16; ++s) {
                            vec<T, 4> vk = k4[s * 32 + int(lane)];
                            float part = metal::fma(qf.x, float(vk[0]),
                                         metal::fma(qf.y, float(vk[1]),
                                         metal::fma(qf.z, float(vk[2]), qf.w * float(vk[3]))));
                            float sc = simd_sum(part) * inv_sqrt_d;
                            scores[s] = sc;
                            max_s = max(max_s, sc);
                        }
                        float sum_e = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 16; ++s) {
                            scores[s] = metal::exp(scores[s] - max_s);
                            sum_e += scores[s];
                        }
                        const float inv_e = 1.0f / sum_e;
                        float4 acc(0.0f);
                        const device vec<T, 4>* v4 = reinterpret_cast<const device vec<T, 4>*>(rf_value + size_t(h) * 16u * 128u);
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 16; ++s) {
                            float p = scores[s] * inv_e;
                            vec<T, 4> vv = v4[s * 32 + int(lane)];
                            acc.x = metal::fma(p, float(vv[0]), acc.x);
                            acc.y = metal::fma(p, float(vv[1]), acc.y);
                            acc.z = metal::fma(p, float(vv[2]), acc.z);
                            acc.w = metal::fma(p, float(vv[3]), acc.w);
                        }
                        float4 sd = float4(
                            float(T(float(T(acc.x)) * ref_scale)),
                            float(T(float(T(acc.y)) * ref_scale)),
                            float(T(float(T(acc.z)) * ref_scale)),
                            float(T(float(T(acc.w)) * ref_scale)));
                        if (sub == 0) d0 = sd; else d1 = sd;
                    }
                } else {
                    constexpr float inv_sqrt_d = 0.0625f; // 256^-0.5
                    const uint h = sg_id;
                    const size_t q_off = ((size_t(b) * 8u + size_t(h)) * size_t(L_per) + size_t(local_row)) * 256u;
                    const device vec<T, 4>* q4 = reinterpret_cast<const device vec<T, 4>*>(query + q_off);
                    vec<T, 4> vq0 = q4[lane];
                    vec<T, 4> vq1 = q4[32u + lane];
                    float4 qf0 = float4(float(vq0[0]), float(vq0[1]), float(vq0[2]), float(vq0[3]));
                    float4 qf1 = float4(float(vq1[0]), float(vq1[1]), float(vq1[2]), float(vq1[3]));

                    float scores[16];
                    float max_s = -INFINITY;
                    const device vec<T, 4>* k4 = reinterpret_cast<const device vec<T, 4>*>(rf_key + size_t(h) * 16u * 256u);
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 16; ++s) {
                        vec<T, 4> vk0 = k4[s * 64 + int(lane)];
                        vec<T, 4> vk1 = k4[s * 64 + 32 + int(lane)];
                        float part = metal::fma(qf0.x, float(vk0[0]),
                                     metal::fma(qf0.y, float(vk0[1]),
                                     metal::fma(qf0.z, float(vk0[2]),
                                     metal::fma(qf0.w, float(vk0[3]),
                                     metal::fma(qf1.x, float(vk1[0]),
                                     metal::fma(qf1.y, float(vk1[1]),
                                     metal::fma(qf1.z, float(vk1[2]), qf1.w * float(vk1[3]))))))));
                        float sc = simd_sum(part) * inv_sqrt_d;
                        scores[s] = sc;
                        max_s = max(max_s, sc);
                    }
                    float sum_e = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 16; ++s) {
                        scores[s] = metal::exp(scores[s] - max_s);
                        sum_e += scores[s];
                    }
                    const float inv_e = 1.0f / sum_e;
                    float4 acc0(0.0f), acc1(0.0f);
                    const device vec<T, 4>* v4 = reinterpret_cast<const device vec<T, 4>*>(rf_value + size_t(h) * 16u * 256u);
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 16; ++s) {
                        float p = scores[s] * inv_e;
                        vec<T, 4> vv0 = v4[s * 64 + int(lane)];
                        vec<T, 4> vv1 = v4[s * 64 + 32 + int(lane)];
                        acc0.x = metal::fma(p, float(vv0[0]), acc0.x);
                        acc0.y = metal::fma(p, float(vv0[1]), acc0.y);
                        acc0.z = metal::fma(p, float(vv0[2]), acc0.z);
                        acc0.w = metal::fma(p, float(vv0[3]), acc0.w);
                        acc1.x = metal::fma(p, float(vv1[0]), acc1.x);
                        acc1.y = metal::fma(p, float(vv1[1]), acc1.y);
                        acc1.z = metal::fma(p, float(vv1[2]), acc1.z);
                        acc1.w = metal::fma(p, float(vv1[3]), acc1.w);
                    }
                    d0 = float4(
                        float(T(float(T(acc0.x)) * ref_scale)), float(T(float(T(acc0.y)) * ref_scale)),
                        float(T(float(T(acc0.z)) * ref_scale)), float(T(float(T(acc0.w)) * ref_scale)));
                    d1 = float4(
                        float(T(float(T(acc1.x)) * ref_scale)), float(T(float(T(acc1.y)) * ref_scale)),
                        float(T(float(T(acc1.z)) * ref_scale)), float(T(float(T(acc1.w)) * ref_scale)));
                }
            }

            vec<T, 4> vh0 = vec<T, 4>(
                T(float(vx0[0]) + float(T(float(vu0[0]) + d0.x))),
                T(float(vx0[1]) + float(T(float(vu0[1]) + d0.y))),
                T(float(vx0[2]) + float(T(float(vu0[2]) + d0.z))),
                T(float(vx0[3]) + float(T(float(vu0[3]) + d0.w))));
            vec<T, 4> vh1 = vec<T, 4>(
                T(float(vx1[0]) + float(T(float(vu1[0]) + d1.x))),
                T(float(vx1[1]) + float(T(float(vu1[1]) + d1.y))),
                T(float(vx1[2]) + float(T(float(vu1[2]) + d1.z))),
                T(float(vx1[3]) + float(T(float(vu1[3]) + d1.w))));
            h4[col_v0] = vh0;
            h4[col_v1] = vh1;

            h_f[0] = float4(float(vh0[0]), float(vh0[1]), float(vh0[2]), float(vh0[3]));
            h_f[1] = float4(float(vh1[0]), float(vh1[1]), float(vh1[2]), float(vh1[3]));
            float local_sq =
                metal::fma(h_f[0].x, h_f[0].x, metal::fma(h_f[0].y, h_f[0].y, metal::fma(h_f[0].z, h_f[0].z, h_f[0].w * h_f[0].w))) +
                metal::fma(h_f[1].x, h_f[1].x, metal::fma(h_f[1].y, h_f[1].y, metal::fma(h_f[1].z, h_f[1].z, h_f[1].w * h_f[1].w)));

            threadgroup float sg_sums[8];
            float sg_sq = simd_sum(local_sq);
            if (lane == 0) sg_sums[sg_id] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0) {
                float partial = (lane < 8) ? sg_sums[lane] : 0.0f;
                float total_sq = simd_sum(partial);
                if (lane == 0) sg_sums[0] = metal::rsqrt(total_sq / 2048.0f + 1.0e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_rms = sg_sums[0];
            vec<T, 4> vw0 = w4[col_v0], vw1 = w4[col_v1];
            float4 f0 = h_f[0] * inv_rms;
            float4 f1 = h_f[1] * inv_rms;
            n4[col_v0] = vec<T, 4>(
                T(f0.x * (1.0f + float(vw0[0]))), T(f0.y * (1.0f + float(vw0[1]))),
                T(f0.z * (1.0f + float(vw0[2]))), T(f0.w * (1.0f + float(vw0[3]))));
            n4[col_v1] = vec<T, 4>(
                T(f1.x * (1.0f + float(vw1[0]))), T(f1.y * (1.0f + float(vw1[1]))),
                T(f1.z * (1.0f + float(vw1[2]))), T(f1.w * (1.0f + float(vw1[3]))));
        )",
        simd_header(),
        true,
        false);

    int total_rows = x_2d.shape(0);
    int L_per = total_rows / std::max(1, b_cfg);
    int32_t meta_vals[3] = {L_per, audio_start, valid_end};
    float fmeta_vals[1] = {rf_scale};
    mx::array meta_arr(meta_vals, {3}, mx::int32);
    mx::array fmeta_arr(fmeta_vals, {1}, mx::float32);
    auto outs = kernel(
        {x_2d, upd_2d, query, rf_key, rf_value, post_ln, meta_arr, fmeta_arr},
        {{total_rows, 2048}, {total_rows, 2048}},
        {x_2d.dtype(), x_2d.dtype()},
        {total_rows * 256, 1, 1},
        {256, 1, 1},
        {{"T", x_2d.dtype()}, {"IS_LINEAR", is_linear ? 1 : 0}, {"B_CFG", std::max(1, b_cfg)}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return {outs[0], outs[1]};
}

// 4. Zero-JIT Vectorized Fused DiT/TextTower Depthwise Conv1d(k=4) + SiLU + Q/K L2 Norm + G/Beta Prep + Optional Reverse & Refiner Query!
// Keeps exact FP32 `q, k, v, g, beta` for lossless 35+ dB SNR in MLX's chunked `gated_delta_update` (B_cfg = 1 or 2, zero GPU integer divisions!).
inline std::vector<mx::array> fused_dit_conv4_gdn_prep(
    const mx::array& qkvzba_2d, // [B_cfg * S_per, 8224] BF16
    const mx::array& conv_w,    // [4, 6144] BF16 (tap-major coalesced)
    const mx::array& a_log,     // [16] BF16
    const mx::array& dt_bias,   // [16] BF16
    bool reverse_dir,
    int valid_end,
    bool need_refiner,
    int b_cfg = 1) {
    auto get_kernel = [](bool with_ref) -> mx::fast::CustomKernelFunction {
        auto make_src = [](bool write_ref) {
            std::string ref_line = write_ref
                ? "reinterpret_cast<device vec<T, 4>*>(q_ref + fwd_base)[lane] = vec<T, 4>(T(qv.x), T(qv.y), T(qv.z), T(qv.w));"
                : "";
            std::string body = R"(
                const uint pair_id = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                const int S = meta[0];
                const int valid_end = meta[1];
                const int rev = meta[2];
                if (pair_id >= uint(B_CFG * S * 16)) return;

                const int bt = int(pair_id >> 4);
                const int h = int(pair_id & 15u);
                const int b = (B_CFG == 1) ? 0 : (bt >= S ? 1 : 0);
                const int t = (B_CFG == 1) ? bt : (bt - b * S);
                const int dst_t = (rev != 0 && t < valid_end) ? (valid_end - 1 - t) : t;
                const bool in_valid = (t < valid_end);
                const size_t b_row_base = size_t(b) * size_t(S);

                const uint ch_q4 = uint(h) * 32u + lane;
                const uint ch_k4 = 512u + ch_q4;
                const uint ch_v4 = 1024u + ch_q4;
                const device vec<T, 4>* qkv4 = reinterpret_cast<const device vec<T, 4>*>(qkvzba);
                const device vec<T, 4>* cw4 = reinterpret_cast<const device vec<T, 4>*>(conv_w);

                float4 aq(0.0f), ak(0.0f), av(0.0f);
                if (rev == 0) {
                    #pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        int st = t - (3 - k);
                        if (st >= 0) {
                            const size_t row_off = (b_row_base + size_t(st)) * 2056u;
                            const size_t w_off = size_t(k) * 1536u;
                            vec<T, 4> xq = qkv4[row_off + ch_q4], wq = cw4[w_off + ch_q4];
                            vec<T, 4> xk = qkv4[row_off + ch_k4], wk = cw4[w_off + ch_k4];
                            vec<T, 4> xv = qkv4[row_off + ch_v4], wv = cw4[w_off + ch_v4];
                            aq = metal::fma(float4(float(xq[0]), float(xq[1]), float(xq[2]), float(xq[3])),
                                            float4(float(wq[0]), float(wq[1]), float(wq[2]), float(wq[3])), aq);
                            ak = metal::fma(float4(float(xk[0]), float(xk[1]), float(xk[2]), float(xk[3])),
                                            float4(float(wk[0]), float(wk[1]), float(wk[2]), float(wk[3])), ak);
                            av = metal::fma(float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3])),
                                            float4(float(wv[0]), float(wv[1]), float(wv[2]), float(wv[3])), av);
                        }
                    }
                } else if (in_valid) {
                    #pragma clang loop unroll(full)
                    for (int k = 0; k < 4; ++k) {
                        int st = t + k;
                        if (st < valid_end) {
                            const size_t row_off = (b_row_base + size_t(st)) * 2056u;
                            const size_t w_off = size_t(3 - k) * 1536u;
                            vec<T, 4> xq = qkv4[row_off + ch_q4], wq = cw4[w_off + ch_q4];
                            vec<T, 4> xk = qkv4[row_off + ch_k4], wk = cw4[w_off + ch_k4];
                            vec<T, 4> xv = qkv4[row_off + ch_v4], wv = cw4[w_off + ch_v4];
                            aq = metal::fma(float4(float(xq[0]), float(xq[1]), float(xq[2]), float(xq[3])),
                                            float4(float(wq[0]), float(wq[1]), float(wq[2]), float(wq[3])), aq);
                            ak = metal::fma(float4(float(xk[0]), float(xk[1]), float(xk[2]), float(xk[3])),
                                            float4(float(wk[0]), float(wk[1]), float(wk[2]), float(wk[3])), ak);
                            av = metal::fma(float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3])),
                                            float4(float(wv[0]), float(wv[1]), float(wv[2]), float(wv[3])), av);
                        }
                    }
                }

                float4 cq = float4(float(T(aq.x)), float(T(aq.y)), float(T(aq.z)), float(T(aq.w)));
                float4 ck = float4(float(T(ak.x)), float(T(ak.y)), float(T(ak.z)), float(T(ak.w)));
                float4 cv = float4(float(T(av.x)), float(T(av.y)), float(T(av.z)), float(T(av.w)));
                float4 qv = float4(
                    float(T(cq.x / (1.0f + metal::exp(-cq.x)))), float(T(cq.y / (1.0f + metal::exp(-cq.y)))),
                    float(T(cq.z / (1.0f + metal::exp(-cq.z)))), float(T(cq.w / (1.0f + metal::exp(-cq.w)))));
                float4 kv = float4(
                    float(T(ck.x / (1.0f + metal::exp(-ck.x)))), float(T(ck.y / (1.0f + metal::exp(-ck.y)))),
                    float(T(ck.z / (1.0f + metal::exp(-ck.z)))), float(T(ck.w / (1.0f + metal::exp(-ck.w)))));
                float4 vv = float4(
                    float(T(cv.x / (1.0f + metal::exp(-cv.x)))), float(T(cv.y / (1.0f + metal::exp(-cv.y)))),
                    float(T(cv.z / (1.0f + metal::exp(-cv.z)))), float(T(cv.w / (1.0f + metal::exp(-cv.w)))));

                float q_sq = metal::fma(qv.x, qv.x, metal::fma(qv.y, qv.y, metal::fma(qv.z, qv.z, qv.w * qv.w)));
                float k_sq = metal::fma(kv.x, kv.x, metal::fma(kv.y, kv.y, metal::fma(kv.z, kv.z, kv.w * kv.w)));
                const float q_inv = metal::rsqrt(simd_sum(q_sq) + 1e-6f) * 0.08838834764831845f;
                const float k_inv = metal::rsqrt(simd_sum(k_sq) + 1e-6f);

                const size_t dst_base = ((b_row_base + size_t(dst_t)) * 16u + size_t(h)) * 128u;
                const size_t fwd_base = (size_t(bt) * 16u + size_t(h)) * 128u;
                reinterpret_cast<device float4*>(q_out + dst_base)[lane] = qv * q_inv;
                reinterpret_cast<device float4*>(k_out + dst_base)[lane] = kv * k_inv;
                reinterpret_cast<device float4*>(v_out + dst_base)[lane] = vv;
                __REF_STORE__

                if (lane == 0) {
                    const size_t row_off = size_t(bt) * 8224u;
                    const float bv = float(qkvzba[row_off + 8192u + size_t(h)]);
                    const float av_g = float(qkvzba[row_off + 8208u + size_t(h)]) + float(dt_bias[h]);
                    const float sp = (av_g > 20.0f) ? av_g : metal::log(1.0f + metal::exp(av_g));
                    const float g_val = metal::exp(-metal::exp(float(a_log[h])) * sp);
                    const float b_val = 1.0f / (1.0f + metal::exp(-bv));
                    const size_t gb_dst = (b_row_base + size_t(dst_t)) * 16u + size_t(h);
                    g_out[gb_dst] = g_val;
                    beta_out[gb_dst] = b_val;
                }
            )";
            size_t pos = body.find("__REF_STORE__");
            if (pos != std::string::npos) body.replace(pos, 13, ref_line);
            return body;
        };
        static auto k_noref = mx::fast::metal_kernel(
            "ace_dit_conv4_gdn_prep_nr_v6",
            {"qkvzba", "conv_w", "a_log", "dt_bias", "meta"},
            {"q_out", "k_out", "v_out", "g_out", "beta_out"},
            make_src(false),
            simd_header(),
            true,
            false);
        static auto k_ref = mx::fast::metal_kernel(
            "ace_dit_conv4_gdn_prep_ref_v6",
            {"qkvzba", "conv_w", "a_log", "dt_bias", "meta"},
            {"q_out", "k_out", "v_out", "g_out", "beta_out", "q_ref"},
            make_src(true),
            simd_header(),
            true,
            false);
        return with_ref ? k_ref : k_noref;
    };

    int B = std::max(1, b_cfg);
    int S = qkvzba_2d.shape(0) / B;
    int v_end = (valid_end > 0 && valid_end <= S) ? valid_end : S;
    int32_t meta_vals[3] = {S, v_end, reverse_dir ? 1 : 0};
    mx::array meta_arr(meta_vals, {3}, mx::int32);
    int num_tgs = (B * S * 16 + 3) / 4;

    std::vector<mx::Shape> out_shapes = {
        {B, S, 16, 128}, {B, S, 16, 128}, {B, S, 16, 128}, {B, S, 16}, {B, S, 16}};
    std::vector<mx::Dtype> out_dtypes = {
        mx::float32, mx::float32, mx::float32, mx::float32, mx::float32};
    if (need_refiner) {
        out_shapes.push_back({B, S, 16, 128});
        out_dtypes.push_back(qkvzba_2d.dtype());
    }

    auto fn = get_kernel(need_refiner);
    return fn(
        {qkvzba_2d, conv_w, a_log, dt_bias, meta_arr},
        out_shapes,
        out_dtypes,
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {{"T", qkvzba_2d.dtype()}, {"B_CFG", B}},
        std::nullopt,
        false,
        mx::Device::gpu);
}

// 4b. Zero-JIT Vectorized Fused Gated RMSNorm * SiLU reading FP16/FP32 `gdu_out` from `gated_delta_update` + on-the-fly un-reverse!
inline mx::array fused_gated_rmsnorm_silu_strided(
    const mx::array& gdu_out,   // [B_cfg, S_per, 16, 128] FP16 or FP32
    const mx::array& weight,    // [128] BF16
    const mx::array& qkvzba_2d, // [B_cfg * S_per, 8224] BF16
    bool reverse_dir,
    int valid_end,
    int b_cfg = 1) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_fused_gated_rmsnorm_silu_strided_v6",
        {"gdu_out", "weight", "qkvzba", "meta"},
        {"y"},
        R"(
            const uint vec_id = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const int S = meta[0];
            const int valid_end = meta[1];
            const int rev = meta[2];
            if (vec_id >= uint(B_CFG * S * 16)) return;

            const int bt = int(vec_id >> 4);
            const int h = int(vec_id & 15u);
            const int b = (B_CFG == 1) ? 0 : (bt >= S ? 1 : 0);
            const int t = (B_CFG == 1) ? bt : (bt - b * S);
            const int src_t = (rev != 0 && t < valid_end) ? (valid_end - 1 - t) : t;
            const size_t src_base = ((size_t(b) * size_t(S) + size_t(src_t)) * 16u + size_t(h)) * 128u;
            const size_t z_base = size_t(bt) * 8224u + 6144u + size_t(h) * 128u;
            const size_t out_base = size_t(bt) * 2048u + size_t(h) * 128u;

            vec<TG, 4> raw = reinterpret_cast<const device vec<TG, 4>*>(gdu_out + src_base)[lane];
            float4 vals = float4(float(T(float(raw[0]))), float(T(float(raw[1]))), float(T(float(raw[2]))), float(T(float(raw[3]))));
            float sq_sum = metal::fma(vals.x, vals.x, metal::fma(vals.y, vals.y, metal::fma(vals.z, vals.z, vals.w * vals.w)));
            const float inv_rms = metal::rsqrt(simd_sum(sq_sum) / 128.0f + 1.0e-6f);

            vec<T, 4> vw = reinterpret_cast<const device vec<T, 4>*>(weight)[lane];
            vec<T, 4> vz = reinterpret_cast<const device vec<T, 4>*>(qkvzba + z_base)[lane];
            float4 fz = float4(float(vz[0]), float(vz[1]), float(vz[2]), float(vz[3]));
            vec<T, 4> vo = vec<T, 4>(
                T(float(T(vals.x * inv_rms)) * float(vw[0]) * (fz.x / (1.0f + metal::exp(-fz.x)))),
                T(float(T(vals.y * inv_rms)) * float(vw[1]) * (fz.y / (1.0f + metal::exp(-fz.y)))),
                T(float(T(vals.z * inv_rms)) * float(vw[2]) * (fz.z / (1.0f + metal::exp(-fz.z)))),
                T(float(T(vals.w * inv_rms)) * float(vw[3]) * (fz.w / (1.0f + metal::exp(-fz.w)))));
            reinterpret_cast<device vec<T, 4>*>(y + out_base)[lane] = vo;
        )",
        simd_header(),
        true,
        false);

    int B = std::max(1, b_cfg);
    int S = qkvzba_2d.shape(0) / B;
    int v_end = (valid_end > 0 && valid_end <= S) ? valid_end : S;
    int32_t meta_vals[3] = {S, v_end, reverse_dir ? 1 : 0};
    mx::array meta_arr(meta_vals, {3}, mx::int32);
    int num_tgs = (B * S * 16 + 3) / 4;
    auto outs = kernel(
        {gdu_out, weight, qkvzba_2d, meta_arr},
        {{B * S, 2048}},
        {qkvzba_2d.dtype()},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {{"T", qkvzba_2d.dtype()}, {"TG", gdu_out.dtype()}, {"B_CFG", B}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return outs[0];
}

// 4c. Zero-JIT Fused Full-Attention QKV Split + OffsetRMSNorm + RoPE(64, base=1e7) + Transpose (`[B_cfg * L, 5120] -> q, k, v`)
inline std::tuple<mx::array, mx::array, mx::array> fused_full_attn_qkv_prep_rope(
    const mx::array& qkv_2d,  // [B_cfg * L, 5120] BF16
    const mx::array& q_norm,  // [256] BF16 (OffsetRMSNorm)
    const mx::array& k_norm,  // [256] BF16 (OffsetRMSNorm)
    int b_cfg = 1)
{
    static auto kernel = mx::fast::metal_kernel(
        "ace_full_attn_qkv_prep_rope64_v2",
        {"qkv", "q_norm", "k_norm"},
        {"q_out", "k_out", "v_out"},
        R"(
            const uint unit = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint B = uint(B_CFG);
            const uint L = (B_CFG == 1) ? uint(qkv_shape[0]) : (uint(qkv_shape[0]) >> 1);
            if (unit >= B * L * 10u) return;

            const uint bt = unit / 10u;
            const uint b = (B_CFG == 1) ? 0u : (bt >= L ? 1u : 0u);
            const uint t = (B_CFG == 1) ? bt : (bt - b * L);
            const uint kind = unit % 10u; // 0..7 => Q head h=kind; 8..9 => K+V head h=kind-8
            const size_t row_off = size_t(bt) * 5120u;

            const float inv_freq = metal::exp2(-23.253496664211536f * (float(lane) * 0.03125f));
            const float angle = float(t) * inv_freq;
            const float cs = metal::cos(angle);
            const float sn = metal::sin(angle);

            if (kind < 8u) {
                const uint h = kind;
                const size_t q_src = row_off + size_t(h) * 512u;
                float qv[8];
                float sq = 0.0f;
                #pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    const uint d = lane + uint(r * 32);
                    float v = float(qkv[q_src + d]);
                    qv[r] = v;
                    sq = metal::fma(v, v, sq);
                }
                const float inv_rms = metal::rsqrt(simd_sum(sq) / 256.0f + 1.0e-6f);
                const size_t q_dst = ((size_t(b) * 8u + size_t(h)) * size_t(L) + size_t(t)) * 256u;
                float x0 = float(T(qv[0] * inv_rms * (1.0f + float(q_norm[lane]))));
                float x1 = float(T(qv[1] * inv_rms * (1.0f + float(q_norm[lane + 32u]))));
                q_out[q_dst + lane]       = T(x0 * cs - x1 * sn);
                q_out[q_dst + lane + 32u] = T(x1 * cs + x0 * sn);
                #pragma clang loop unroll(full)
                for (int r = 2; r < 8; ++r) {
                    const uint d = lane + uint(r * 32);
                    q_out[q_dst + d] = T(qv[r] * inv_rms * (1.0f + float(q_norm[d])));
                }
            } else {
                const uint h = kind - 8u;
                const size_t k_src = row_off + 4096u + size_t(h) * 256u;
                const size_t v_src = row_off + 4608u + size_t(h) * 256u;
                float kv[8];
                float sq = 0.0f;
                #pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    const uint d = lane + uint(r * 32);
                    float v = float(qkv[k_src + d]);
                    kv[r] = v;
                    sq = metal::fma(v, v, sq);
                }
                const float inv_rms = metal::rsqrt(simd_sum(sq) / 256.0f + 1.0e-6f);
                const size_t kv_dst = ((size_t(b) * 2u + size_t(h)) * size_t(L) + size_t(t)) * 256u;
                float x0 = float(T(kv[0] * inv_rms * (1.0f + float(k_norm[lane]))));
                float x1 = float(T(kv[1] * inv_rms * (1.0f + float(k_norm[lane + 32u]))));
                k_out[kv_dst + lane]       = T(x0 * cs - x1 * sn);
                k_out[kv_dst + lane + 32u] = T(x1 * cs + x0 * sn);
                v_out[kv_dst + lane]       = qkv[v_src + lane];
                v_out[kv_dst + lane + 32u] = qkv[v_src + lane + 32u];
                #pragma clang loop unroll(full)
                for (int r = 2; r < 8; ++r) {
                    const uint d = lane + uint(r * 32);
                    k_out[kv_dst + d] = T(kv[r] * inv_rms * (1.0f + float(k_norm[d])));
                    v_out[kv_dst + d] = qkv[v_src + d];
                }
            }
        )",
        simd_header(),
        true,
        false);

    int B = std::max(1, b_cfg);
    int L = qkv_2d.shape(0) / B;
    int num_tgs = (B * L * 10 + 3) / 4;
    auto outs = kernel(
        {qkv_2d, q_norm, k_norm},
        {{B, 8, L, 256}, {B, 2, L, 256}, {B, 2, L, 256}},
        {qkv_2d.dtype(), qkv_2d.dtype(), qkv_2d.dtype()},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {{"T", qkv_2d.dtype()}, {"B_CFG", B}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return {outs[0], outs[1], outs[2]};
}

// 4d. Zero-JIT Fused Full-Attention Transpose + Gate (`attn [B_cfg, 8, L, 256] * sigmoid(qkv[B_cfg*L, h*512+256..]) -> [B_cfg*L, 2048]`)
inline mx::array fused_full_attn_transpose_gate(
    const mx::array& attn_4d, // [B_cfg, 8, L, 256] BF16
    const mx::array& qkv_2d)  // [B_cfg * L, 5120] BF16
{
    static auto kernel = mx::fast::metal_kernel(
        "ace_full_attn_transpose_gate_v5",
        {"attn", "qkv"},
        {"y"},
        R"(
            const uint gid = thread_position_in_grid.x; // 0..511 (vec4 across 2048)
            const uint bt = thread_position_in_grid.y;  // 0..B*L-1
            const uint total_rows = uint(qkv_shape[0]);
            const uint L = uint(attn_shape[2]);
            if (bt >= total_rows || gid >= 512u) return;

            const uint b = (bt >= L) ? 1u : 0u;
            const uint t = bt - b * L;
            const uint h = gid >> 6;         // 0..7 (64 vec4s = 256 elems per head)
            const uint d4 = gid & 63u;       // 0..63
            const size_t a_off = ((size_t(b) * 8u + size_t(h)) * size_t(L) + size_t(t)) * 256u;
            const size_t g_off = size_t(bt) * 5120u + size_t(h) * 512u + 256u;
            const size_t y_off = size_t(bt) * 2048u;

            vec<T, 4> va = reinterpret_cast<const device vec<T, 4>*>(attn + a_off)[d4];
            vec<T, 4> vg = reinterpret_cast<const device vec<T, 4>*>(qkv + g_off)[d4];
            vec<T, 4> vo;
            #pragma clang loop unroll(full)
            for (int c = 0; c < 4; ++c) {
                float s = 1.0f / (1.0f + metal::exp(-float(vg[c])));
                vo[c] = T(float(va[c]) * s);
            }
            reinterpret_cast<device vec<T, 4>*>(y + y_off)[gid] = vo;
        )",
        simd_header(),
        true,
        false);

    int total_rows = qkv_2d.shape(0);
    auto a_c = attn_4d.flags().row_contiguous ? attn_4d : mx::contiguous(attn_4d);
    return kernel(
        {a_c, qkv_2d},
        {{total_rows, 2048}},
        {qkv_2d.dtype()},
        {512, total_rows, 1},
        {256, 1, 1},
        {{"T", qkv_2d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu)[0];
}

// 5. Legacy zero-JIT Fused Gated RMSNorm * SiLU (retained for compatibility if needed)
inline mx::array fused_gated_rmsnorm_silu(
    const mx::array& out_fp32,
    const mx::array& weight,
    const mx::array& z_raw,
    mx::Dtype out_dtype) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_fused_gated_rmsnorm_silu_dyn",
        {"out_fp32", "weight", "z_raw"},
        {"y"},
        R"(
            const uint vec_id = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint total_vecs = uint(out_fp32_shape[0]);
            if (vec_id >= total_vecs) return;

            const size_t base = size_t(vec_id) * size_t(HEAD_DIM);
            float sq_sum = 0.0f;
            for (uint d = lane; d < uint(HEAD_DIM); d += 32) {
                float rounded = float(T(out_fp32[base + d]));
                sq_sum = metal::fma(rounded, rounded, sq_sum);
            }
            const float inv_rms = metal::rsqrt(simd_sum(sq_sum) / float(HEAD_DIM) + 1.0e-6f);

            for (uint d = lane; d < uint(HEAD_DIM); d += 32) {
                float rounded = float(T(out_fp32[base + d]));
                float normed = float(T(rounded * inv_rms)) * float(weight[d]);
                float z = float(z_raw[base + d]);
                float silu_z = z / (1.0f + metal::exp(-z));
                y[base + d] = T(normed * silu_z);
            }
        )",
        simd_header(),
        true,
        false);

    auto shape = out_fp32.shape();
    int head_dim = shape.back();
    int total_vecs = static_cast<int>(out_fp32.size() / head_dim);
    int num_tgs = (total_vecs + 3) / 4;
    auto outs = kernel(
        {
            mx::reshape(mx::contiguous(mx::astype(out_fp32, mx::float32)), {total_vecs, head_dim}),
            weight,
            mx::reshape(mx::contiguous(z_raw), {total_vecs, head_dim}),
        },
        {{total_vecs, head_dim}},
        {out_dtype},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {{"HEAD_DIM", head_dim}, {"T", out_dtype}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return mx::reshape(outs[0], shape);
}

// 6. Zero-JIT Fused Gated DeltaNet Q/K L2 Norm + Decay/Beta Prep (runtime shape)
inline std::tuple<mx::array, mx::array, mx::array, mx::array> fused_gdn_prep(
    const mx::array& q,
    const mx::array& k,
    const mx::array& a,
    const mx::array& b,
    const mx::array& a_log,
    const mx::array& dt_bias) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_fused_gdn_prep_dyn",
        {"q_in", "k_in", "a_in", "b_in", "a_log", "dt_bias"},
        {"q_out", "k_out", "g_out", "beta_out"},
        R"(
            const uint pair_id = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint bt_total = uint(q_in_shape[0]) * uint(q_in_shape[1]);
            if (pair_id >= bt_total * uint(NUM_K_HEADS)) return;

            const uint bt = pair_id / uint(NUM_K_HEADS);
            const uint kh = pair_id % uint(NUM_K_HEADS);
            const size_t qk_base = size_t(pair_id) * size_t(HEAD_K_DIM);

            float q_sq = 0.0f;
            float k_sq = 0.0f;
            for (uint d = lane; d < uint(HEAD_K_DIM); d += 32) {
                float qv = float(q_in[qk_base + d]);
                float kv = float(k_in[qk_base + d]);
                q_sq = metal::fma(qv, qv, q_sq);
                k_sq = metal::fma(kv, kv, k_sq);
            }
            const float q_inv = metal::rsqrt(simd_sum(q_sq) + 1e-6f) * metal::rsqrt(float(HEAD_K_DIM));
            const float k_inv = metal::rsqrt(simd_sum(k_sq) + 1e-6f);

            for (uint d = lane; d < uint(HEAD_K_DIM); d += 32) {
                q_out[qk_base + d] = float(q_in[qk_base + d]) * q_inv;
                k_out[qk_base + d] = float(k_in[qk_base + d]) * k_inv;
            }

            if (lane < uint(V_PER_K)) {
                const uint vh = kh * uint(V_PER_K) + lane;
                const size_t vb = size_t(bt) * size_t(NUM_V_HEADS) + size_t(vh);
                const float av = float(a_in[vb]) + float(dt_bias[vh]);
                const float sp = (av > 20.0f) ? av : metal::log(1.0f + metal::exp(av));
                const float log_decay = -metal::exp(float(a_log[vh])) * sp;
                g_out[vb] = metal::exp(log_decay);
                const float bv = float(b_in[vb]);
                beta_out[vb] = 1.0f / (1.0f + metal::exp(-bv));
            }
        )",
        simd_header(),
        true,
        false);

    int batch = q.shape(0);
    int time = q.shape(1);
    int num_k_heads = q.shape(2);
    int head_k_dim = q.shape(3);
    int num_v_heads = a.shape(-1);
    int v_per_k = num_v_heads / num_k_heads;
    int bt = batch * time;
    int num_tgs = (bt * num_k_heads + 3) / 4;

    auto outs = kernel(
        {
            mx::contiguous(q),
            mx::contiguous(k),
            mx::contiguous(a),
            mx::contiguous(b),
            a_log,
            dt_bias,
        },
        {q.shape(), k.shape(), {batch, time, num_v_heads}, {batch, time, num_v_heads}},
        {mx::float32, mx::float32, mx::float32, mx::float32},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {
            {"NUM_K_HEADS", num_k_heads},
            {"NUM_V_HEADS", num_v_heads},
            {"V_PER_K", v_per_k},
            {"HEAD_K_DIM", head_k_dim},
        },
        std::nullopt,
        false,
        mx::Device::gpu);
    return {outs[0], outs[1], outs[2], outs[3]};
}

// 6b. Zero-JIT Bidirectional Gated DeltaNet Register Scan (runtime TIME & VALID_END)
inline mx::array bidir_gated_delta_scan(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v_in,
    const mx::array& g,
    const mx::array& beta,
    bool reverse,
    int valid_end = -1) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_bidir_gdn_scan_dyn",
        {"q", "k", "v", "g", "beta", "meta"},
        {"out"},
        R"(
            const uint global_sg = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const int batch = meta[0];
            const int time = meta[1];
            const int v_end = meta[2];
            const int rev = meta[3];
            if (global_sg >= uint(batch * NUM_V_HEADS * DV)) return;

            const uint vr = global_sg % uint(DV);
            const uint bh = global_sg / uint(DV);
            const uint vh = bh % uint(NUM_V_HEADS);
            const uint b = bh / uint(NUM_V_HEADS);
            const uint kh = vh / uint(V_PER_K);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const uint c0 = lane * 4;

            for (int step = 0; step < time; ++step) {
                const int t = (rev != 0 && step < v_end) ? (v_end - 1 - step) : step;
                const size_t qk_at = ((size_t(b) * size_t(time) + size_t(t)) * NUM_K_HEADS + size_t(kh)) * DK + size_t(c0);
                const size_t v_at = ((size_t(b) * size_t(time) + size_t(t)) * NUM_V_HEADS + size_t(vh)) * DV + size_t(vr);
                const size_t gb_at = (size_t(b) * size_t(time) + size_t(t)) * NUM_V_HEADS + size_t(vh);

                const float4 qv = *reinterpret_cast<const device float4*>(&q[qk_at]);
                const float4 kv = *reinterpret_cast<const device float4*>(&k[qk_at]);
                const float decay = g[gb_at];
                const float bt_gate = beta[gb_at];
                const float vv = v[v_at];

                s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
                const float sk_part = metal::fma(s0, kv.x, metal::fma(s1, kv.y, metal::fma(s2, kv.z, s3 * kv.w)));
                const float delta = (vv - simd_sum(sk_part)) * bt_gate;

                s0 = metal::fma(delta, kv.x, s0);
                s1 = metal::fma(delta, kv.y, s1);
                s2 = metal::fma(delta, kv.z, s2);
                s3 = metal::fma(delta, kv.w, s3);

                const float y_part = metal::fma(s0, qv.x, metal::fma(s1, qv.y, metal::fma(s2, qv.z, s3 * qv.w)));
                const float y_val = simd_sum(y_part);
                if (lane == 0) out[v_at] = y_val;
            }
        )",
        simd_header(),
        true,
        false);

    int batch = q.shape(0);
    int time = q.shape(1);
    int num_k_heads = q.shape(2);
    int dk = q.shape(3);
    int num_v_heads = v_in.shape(2);
    int dv = v_in.shape(3);
    int v_per_k = num_v_heads / num_k_heads;
    int num_tgs = (batch * num_v_heads * dv + 3) / 4;
    int v_end = (valid_end > 0 && valid_end <= time) ? valid_end : time;
    int32_t meta_vals[4] = {batch, time, v_end, reverse ? 1 : 0};
    mx::array meta_arr(meta_vals, {4}, mx::int32);
    auto vf = mx::contiguous(mx::astype(v_in, mx::float32));

    auto outs = kernel(
        {mx::contiguous(q), mx::contiguous(k), vf, mx::contiguous(g), mx::contiguous(beta), meta_arr},
        {v_in.shape()},
        {mx::float32},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {
            {"NUM_K_HEADS", num_k_heads},
            {"NUM_V_HEADS", num_v_heads},
            {"V_PER_K", v_per_k},
            {"DK", dk},
            {"DV", dv},
        },
        std::nullopt,
        false,
        mx::Device::gpu);
    return outs[0];
}

// 7. High-Occupancy (6.6 KB TG RAM -> 4 TGs/core!) Portable M1-M5 `simdgroup_half8x8` PhaseConv2d
inline mx::fast::CustomKernelFunction get_simd_phase_conv_kernel(
    bool has_shortcut,
    bool has_snake,
    bool has_snake_next) {
    static std::mutex mu;
    static std::map<int, mx::fast::CustomKernelFunction> cache;
    int key = (has_shortcut ? 1 : 0) | (has_snake ? 2 : 0) | (has_snake_next ? 4 : 0);
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    std::vector<std::string> inputs = {"x", "w", "bias"};
    std::string epilogue_pre;
    std::string epilogue_post;
    if (has_shortcut) {
        inputs.push_back("shortcut");
        epilogue_pre +=
            "val += float(shortcut[size_t(pos) * SHORTCUT_CHANNELS + size_t(oc % SHORTCUT_CHANNELS)]);\n";
    }
    if (has_snake) {
        inputs.push_back("alpha");
        inputs.push_back("inv_beta");
        epilogue_pre +=
            "val = float(half(val));\n"
            "const float wave = metal::sin(val * float(alpha[col_idx]));\n"
            "val = metal::fma(float(inv_beta[col_idx]) * wave, wave, val);\n";
    }
    if (has_snake_next) {
        inputs.push_back("next_alpha");
        inputs.push_back("next_inv_beta");
        epilogue_post +=
            "const float stored = float(h_val);\n"
            "const int bin = col_idx * PHASES + (oc / SHORTCUT_CHANNELS);\n"
            "const float nw = metal::sin(stored * float(next_alpha[bin]));\n"
            "z[out_at] = half(metal::fma(float(next_inv_beta[bin]) * nw, nw, stored));\n";
    }
    std::vector<std::string> outputs = has_snake_next
        ? std::vector<std::string>{"y", "z"}
        : std::vector<std::string>{"y"};

    std::string header = R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
)";

    std::string src = R"(
        const uint sg_id = simdgroup_index_in_threadgroup;   // 0..3
        const uint lane = thread_index_in_simdgroup;         // 0..31
        const uint tid = thread_index_in_threadgroup;        // 0..127
        const uint sg_row = (sg_id >> 1) * 32;               // 0 or 32
        const uint sg_col = (sg_id & 1) * 32;                // 0 or 32

        const int base_pos = int(threadgroup_position_in_grid.y) * 64;
        const int base_col = int(threadgroup_position_in_grid.x) * 64;
        if (base_pos >= POSITIONS || base_col >= OUT_CHANNELS) return;

        threadgroup int row_b[64];
        threadgroup int row_h[64];
        threadgroup int row_w[64];
        threadgroup int col_low_w[64];

        if (tid < 64) {
            const int pos = base_pos + int(tid);
            if (pos < POSITIONS) {
                row_w[tid] = pos % WIDTH;
                const int tmp = pos / WIDTH;
                row_h[tid] = tmp % HEIGHT;
                row_b[tid] = tmp / HEIGHT;
            } else {
                row_w[tid] = -999999;
                row_h[tid] = -999999;
                row_b[tid] = 0;
            }
            const int oc = base_col + int(tid);
            col_low_w[tid] = (oc >= GROUP_OUT) ? LOW_W1 : LOW_W0;
        }

        threadgroup half tg_a[64][20];
        threadgroup half tg_b[16][68];
        threadgroup float tg_out[4][8][8];

        simdgroup_float8x8 acc[4][4];
        #pragma clang loop unroll(full)
        for (int m = 0; m < 4; ++m)
            #pragma clang loop unroll(full)
            for (int n = 0; n < 4; ++n)
                acc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool uniform_low_w = (col_low_w[0] == col_low_w[63]);
        const bool vec4_aligned = ((IN_CHANNELS & 3) == 0) && ((OUT_CHANNELS & 3) == 0);
        const int low_w_tile = col_low_w[0];

        for (int kh = 0; kh < KH; ++kh) {
            const int step_h = kh - LOW_H;
            for (int kw = 0; kw < KW; ++kw) {
                const int tap = kh * KW + kw;
                const int num_phases = uniform_low_w ? 1 : 2;

                for (int phase_grp = 0; phase_grp < num_phases; ++phase_grp) {
                    const int active_low_w = uniform_low_w ? low_w_tile : ((phase_grp == 0) ? LOW_W0 : LOW_W1);
                    const int step_w = kw - active_low_w;

                    for (int k0 = 0; k0 < IN_CHANNELS; k0 += 16) {
                        if (uniform_low_w && vec4_aligned && (k0 + 16 <= IN_CHANNELS)) {
                            #pragma clang loop unroll(full)
                            for (uint rep = 0; rep < 2; ++rep) {
                                const uint vec_idx = tid + rep * 128;
                                const uint r = vec_idx >> 2;
                                const uint c4 = (vec_idx & 3) << 2;
                                const int nh = row_h[r] + step_h;
                                const int nw = row_w[r] + step_w;
                                half4 v = half4(0.0h);
                                if (uint(nh) < uint(HEIGHT) && uint(nw) < uint(WIDTH)) {
                                    const size_t sp = (size_t(row_b[r]) * HEIGHT + size_t(nh)) * WIDTH + size_t(nw);
                                    v = *reinterpret_cast<const device half4*>(&x[sp * IN_CHANNELS + size_t(k0 + c4)]);
                                }
                                *reinterpret_cast<threadgroup half4*>(&tg_a[r][c4]) = v;
                            }
                        } else {
                            for (uint idx = tid; idx < 1024; idx += 128) {
                                const uint r = idx >> 4;
                                const uint c = idx & 15;
                                const int ch = k0 + int(c);
                                const int nh = row_h[r] + step_h;
                                const int nw = row_w[r] + step_w;
                                half v = half(0.0f);
                                if (ch < IN_CHANNELS && uint(nh) < uint(HEIGHT) && uint(nw) < uint(WIDTH)) {
                                    const size_t sp = (size_t(row_b[r]) * HEIGHT + size_t(nh)) * WIDTH + size_t(nw);
                                    v = x[sp * IN_CHANNELS + size_t(ch)];
                                }
                                tg_a[r][c] = v;
                            }
                        }

                        if (uniform_low_w && vec4_aligned && (base_col + 64 <= OUT_CHANNELS) && (k0 + 16 <= IN_CHANNELS)) {
                            #pragma clang loop unroll(full)
                            for (uint rep = 0; rep < 2; ++rep) {
                                const uint vec_idx = tid + rep * 128;
                                const uint r = vec_idx >> 4;
                                const uint c4 = (vec_idx & 15) << 2;
                                const size_t w_row = size_t(tap) * IN_CHANNELS + size_t(k0 + r);
                                const half4 v = *reinterpret_cast<const device half4*>(&w[w_row * OUT_CHANNELS + size_t(base_col + c4)]);
                                *reinterpret_cast<threadgroup half4*>(&tg_b[r][c4]) = v;
                            }
                        } else {
                            for (uint idx = tid; idx < 1024; idx += 128) {
                                const uint r = idx >> 6;
                                const uint c = idx & 63;
                                const int ch = k0 + int(r);
                                const int oc = base_col + int(c);
                                const bool ok_grp = uniform_low_w || ((phase_grp == 0) ? (oc < GROUP_OUT) : (oc >= GROUP_OUT));
                                half v = half(0.0f);
                                if (ok_grp && ch < IN_CHANNELS && oc < OUT_CHANNELS) {
                                    const size_t w_row = size_t(tap) * IN_CHANNELS + size_t(ch);
                                    v = w[w_row * OUT_CHANNELS + size_t(oc)];
                                }
                                tg_b[r][c] = v;
                            }
                        }

                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        simdgroup_half8x8 a_frag[4], b_frag[4];
                        #pragma clang loop unroll(full)
                        for (uint ks = 0; ks < 16; ks += 8) {
                            #pragma clang loop unroll(full)
                            for (int m = 0; m < 4; ++m) simdgroup_load(a_frag[m], &tg_a[sg_row + m * 8][ks], 20);
                            #pragma clang loop unroll(full)
                            for (int n = 0; n < 4; ++n) simdgroup_load(b_frag[n], &tg_b[ks][sg_col + n * 8], 68);
                            #pragma clang loop unroll(full)
                            for (int m = 0; m < 4; ++m)
                                #pragma clang loop unroll(full)
                                for (int n = 0; n < 4; ++n)
                                    simdgroup_multiply_accumulate(acc[m][n], a_frag[m], b_frag[n], acc[m][n]);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        for (int m = 0; m < 4; ++m) {
            for (int n = 0; n < 4; ++n) {
                simdgroup_store(acc[m][n], &tg_out[sg_id][0][0], 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint sub = 0; sub < 2; ++sub) {
                    const uint e = lane + sub * 32;
                    const uint dr = e >> 3;
                    const uint dc = e & 7;
                    const uint r = sg_row + uint(m * 8) + dr;
                    const uint c = sg_col + uint(n * 8) + dc;
                    const int pos = base_pos + int(r);
                    const int oc = base_col + int(c);
                    if (pos < POSITIONS && oc < OUT_CHANNELS) {
                        const int col_idx = row_w[r];
                        (void)col_idx;
                        float val = tg_out[sg_id][dr][dc] + float(bias[oc]);
                        __EPILOGUE_PRE__
                        const size_t out_at = size_t(pos) * OUT_CHANNELS + size_t(oc);
                        const half h_val = half(val);
                        y[out_at] = h_val;
                        __EPILOGUE_POST__
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    )";

    auto replace_one = [](std::string& s, const std::string& from, const std::string& to) {
        size_t pos = s.find(from);
        if (pos != std::string::npos) s.replace(pos, from.size(), to);
    };
    replace_one(src, "__EPILOGUE_PRE__", epilogue_pre);
    replace_one(src, "__EPILOGUE_POST__", epilogue_post);

    auto fn = mx::fast::metal_kernel(
        "ace_simd_phase_conv64_" + std::to_string(key),
        inputs,
        outputs,
        src,
        header,
        true,
        false);
    cache.emplace(key, fn);
    return fn;
}

// ---- Round 3: Zero-TG-SRAM Metal 4 DiT AddMM + Compiled LM/Drafter Fusions ----

// 5a. Zero-TG-SRAM Metal 4 `mpp::tensor_ops::matmul2d` fused `C = bfloat(float(A @ B^T) + float(Res))`!
// Skips threadgroup SRAM & barriers completely: loads Residual directly into a matching cooperative tensor
// and performs single-round FP32 accumulation + ResidualAdd -> BF16 (strictly higher accuracy than two BF16 ops!).
// ONLY dispatch when `has_metal4_tensor_ops` is true (M5+ / macOS 26.2+).
template <int BM, int BN, int NSG>
inline mx::array m4_bf16_addmm_notg_tile(
    const mx::array& a_2d,   // [M, K] BF16
    const mx::array& b_nk,   // [N, K] BF16 (untransposed LinearWeight::weight)
    const mx::array& res_2d) // [M, N] BF16
{
    static const std::string hdr = R"(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
)";
    static auto kernel = []() {
        std::string kname = "ace_m4_bf16_addmm_notg_" + std::to_string(BM) + "x" +
                            std::to_string(BN) + "_sg" + std::to_string(NSG);
        std::string src = R"(
            const int M = A_shape[0];
            const int K = A_shape[1];
            const int N = B_shape[0];
            const int tile_m = int(threadgroup_position_in_grid.y) * BM_V;
            const int tile_n = int(threadgroup_position_in_grid.x) * BN_V;
            if (tile_m >= M || tile_n >= N) return;

            constexpr auto desc = matmul2d_descriptor(
                BM_V, BN_V, dynamic_length_v<int>,
                false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroups<NSG_V>> op;

            auto cT = op.get_destination_cooperative_tensor<
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                float>();
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(
                const_cast<device bfloat*>(A), dextents<int, 2>(K, M));
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tB(
                const_cast<device bfloat*>(B), dextents<int, 2>(K, N));
            auto sA = tA.slice(0, tile_m);
            auto sB = tB.slice(0, tile_n);
            op.run(sA, sB, cT);

            // Load Residual directly into matching cooperative tensor (ZERO TG SRAM, ZERO barrier!)
            auto cRes = op.get_destination_cooperative_tensor<
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                bfloat>();
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tRes(
                const_cast<device bfloat*>(Res), dextents<int, 2>(N, M));
            auto sRes = tRes.slice(tile_n, tile_m);
            cRes.load(sRes);

            #pragma clang loop unroll(full)
            for (int i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    cRes[i] = bfloat(cT[i] + float(cRes[i]));
                }
            }
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(
                C, dextents<int, 2>(N, M));
            auto sC = tC.slice(tile_n, tile_m);
            cRes.store(sC);
        )";
        auto rep = [&](const std::string& from, const std::string& to) {
            size_t p = 0;
            while ((p = src.find(from, p)) != std::string::npos) {
                src.replace(p, from.size(), to);
                p += to.size();
            }
        };
        rep("BM_V", std::to_string(BM));
        rep("BN_V", std::to_string(BN));
        rep("NSG_V", std::to_string(NSG));
        return mx::fast::metal_kernel(kname, {"A", "B", "Res"}, {"C"}, src, hdr, true, false);
    }();

    int M = a_2d.shape(0);
    int N = b_nk.shape(0);
    auto a_c = a_2d.flags().row_contiguous ? a_2d : mx::contiguous(a_2d);
    auto b_c = b_nk.flags().row_contiguous ? b_nk : mx::contiguous(b_nk);
    auto r_c = res_2d.flags().row_contiguous ? res_2d : mx::contiguous(res_2d);
    return kernel(
        {a_c, b_c, r_c},
        {{M, N}},
        {mx::bfloat16},
        {((N + BN - 1) / BN) * NSG * 32, (M + BM - 1) / BM, 1},
        {NSG * 32, 1, 1},
        {},
        std::nullopt,
        false,
        mx::Device::gpu)[0];
}

inline mx::array m4_bf16_addmm_notg(
    const mx::array& a_2d,
    const mx::array& b_nk,
    const mx::array& res_2d) {
    if (a_2d.shape(0) <= 512) {
        return m4_bf16_addmm_notg_tile<64, 128, 4>(a_2d, b_nk, res_2d);
    }
    return m4_bf16_addmm_notg_tile<64, 64, 4>(a_2d, b_nk, res_2d);
}

// 5a-2. Bit-exact DiT `proj_in` Metal 4 fusion: `bfloat(float(bfloat(float(A @ B^T) + StaticF32) + BiasBF16) + float(MusicBF16))`!
// Preserves the EXACT single-GEMM FP32 dot-product accumulation before BF16 rounding + bias + music_emb!
template <int BM, int BN, int NSG>
inline mx::array m4_bf16_proj_in_fused_tile(
    const mx::array& target_bf16,      // [M, 2048] BF16
    const mx::array& w_target_bf16,    // [2048, 2048] BF16
    const mx::array& static_dot_f32,   // [M, 2048] FP32 (exact FP32 `static_feat @ W_static^T`)
    const mx::array& bias_plus_music,  // [M, 2048] BF16? No: pass `proj_in_bias` [2048] BF16 and `music_emb` [M, 2048] BF16!
    const mx::array& music_bf16)
{
    static const std::string hdr = R"(
#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
)";
    static auto kernel = []() {
        std::string kname = "ace_m4_bf16_proj_in_exact_" + std::to_string(BM) + "x" +
                            std::to_string(BN) + "_sg" + std::to_string(NSG);
        std::string src = R"(
            const int M = A_shape[0];
            const int K = A_shape[1];
            const int N = B_shape[0];
            const int tile_m = int(threadgroup_position_in_grid.y) * BM_V;
            const int tile_n = int(threadgroup_position_in_grid.x) * BN_V;
            if (tile_m >= M || tile_n >= N) return;

            constexpr auto desc = matmul2d_descriptor(
                BM_V, BN_V, dynamic_length_v<int>,
                false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroups<NSG_V>> op;

            auto cT = op.get_destination_cooperative_tensor<
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                float>();
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(
                const_cast<device bfloat*>(A), dextents<int, 2>(K, M));
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tB(
                const_cast<device bfloat*>(B), dextents<int, 2>(K, N));
            auto sA = tA.slice(0, tile_m);
            auto sB = tB.slice(0, tile_n);
            op.run(sA, sB, cT);

            auto cStat = op.get_destination_cooperative_tensor<
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                float>();
            tensor<device float, dextents<int, 2>, tensor_inline> tStat(
                const_cast<device float*>(StatF32), dextents<int, 2>(N, M));
            auto sStat = tStat.slice(tile_n, tile_m);
            cStat.load(sStat);

            auto cBias = op.get_destination_cooperative_tensor<
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                bfloat>();
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tBias2d(
                const_cast<device bfloat*>(Bias2d), dextents<int, 2>(N, M));
            auto sBias = tBias2d.slice(tile_n, tile_m);
            cBias.load(sBias);

            auto cMus = op.get_destination_cooperative_tensor<
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                tensor<device bfloat, dextents<int, 2>, tensor_inline>,
                bfloat>();
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tMus(
                const_cast<device bfloat*>(Music), dextents<int, 2>(N, M));
            auto sMus = tMus.slice(tile_n, tile_m);
            cMus.load(sMus);

            #pragma clang loop unroll(full)
            for (int i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    bfloat proj = bfloat(float(bfloat(cT[i] + cStat[i])) + float(cBias[i]));
                    cMus[i] = bfloat(float(proj) + float(cMus[i]));
                }
            }
            tensor<device bfloat, dextents<int, 2>, tensor_inline> tC(C, dextents<int, 2>(N, M));
            auto sC = tC.slice(tile_n, tile_m);
            cMus.store(sC);
        )";
        auto rep = [&](const std::string& from, const std::string& to) {
            size_t p = 0;
            while ((p = src.find(from, p)) != std::string::npos) {
                src.replace(p, from.size(), to);
                p += to.size();
            }
        };
        rep("BM_V", std::to_string(BM));
        rep("BN_V", std::to_string(BN));
        rep("NSG_V", std::to_string(NSG));
        return mx::fast::metal_kernel(
            kname, {"A", "B", "StatF32", "Bias2d", "Music"}, {"C"}, src, hdr, true, false);
    }();

    int M = target_bf16.shape(0);
    int N = w_target_bf16.shape(0);
    return kernel(
        {target_bf16, w_target_bf16, static_dot_f32, bias_plus_music, music_bf16},
        {{M, N}},
        {mx::bfloat16},
        {((N + BN - 1) / BN) * NSG * 32, (M + BM - 1) / BM, 1},
        {NSG * 32, 1, 1},
        {},
        std::nullopt,
        false,
        mx::Device::gpu)[0];
}

inline mx::array m4_bf16_proj_in_fused(
    const mx::array& target_bf16,
    const mx::array& w_target_bf16,
    const mx::array& static_dot_f32,
    const mx::array& bias_2d_bf16,
    const mx::array& music_bf16) {
    if (target_bf16.shape(0) <= 512) {
        return m4_bf16_proj_in_fused_tile<64, 128, 4>(
            target_bf16, w_target_bf16, static_dot_f32, bias_2d_bf16, music_bf16);
    }
    return m4_bf16_proj_in_fused_tile<64, 64, 4>(
        target_bf16, w_target_bf16, static_dot_f32, bias_2d_bf16, music_bf16);
}

// 5b. Single-input DiT Refiner + OffsetRMSNorm (consumes pre-added `h0 = x + attn_out`, supports B_cfg = 1 or 2!)
inline std::pair<mx::array, mx::array> fused_dit_refiner_h0_rmsnorm(
    const mx::array& h0_2d,     // [B_cfg * L_per, 2048] BF16
    const mx::array& query,     // GDN: [B_cfg, L_per, 16, 128] | FullAttn: [B_cfg, 8, L_per, 256]
    const mx::array& rf_key,    // [1, H, 16, D]
    const mx::array& rf_value,  // [1, H, 16, D]
    const mx::array& post_ln,   // [2048]
    float rf_scale,
    int audio_start,
    int valid_end,
    bool is_linear,
    int b_cfg = 1) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_dit_refiner_h0_rmsnorm_v2",
        {"h0", "query", "rf_key", "rf_value", "post_ln", "meta", "fmeta"},
        {"h_out", "norm_out"},
        R"(
            const uint row = threadgroup_position_in_grid.x;
            const uint sg_id = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;

            const int L_per = meta[0];
            const int audio_start = meta[1];
            const int valid_end = meta[2];
            const int total_rows = h0_shape[0];
            if (int(row) >= total_rows) return;

            const int b = (B_CFG == 1) ? 0 : (int(row) >= L_per ? 1 : 0);
            const int local_row = (B_CFG == 1) ? int(row) : (int(row) - b * L_per);
            const float ref_scale = fmeta[0];
            const bool do_ref = (local_row >= audio_start && local_row < valid_end);
            const size_t row_base = size_t(row) * 2048u;

            const uint col_v0 = sg_id * 64u + lane;
            const uint col_v1 = sg_id * 64u + 32u + lane;

            const device vec<T, 4>* h0_4 = reinterpret_cast<const device vec<T, 4>*>(h0 + row_base);
            const device vec<T, 4>* w4 = reinterpret_cast<const device vec<T, 4>*>(post_ln);
            device vec<T, 4>* h4 = reinterpret_cast<device vec<T, 4>*>(h_out + row_base);
            device vec<T, 4>* n4 = reinterpret_cast<device vec<T, 4>*>(norm_out + row_base);

            vec<T, 4> vx0 = h0_4[col_v0], vx1 = h0_4[col_v1];
            float4 d0(0.0f), d1(0.0f);

            if (do_ref) {
                if (IS_LINEAR != 0) {
                    constexpr float inv_sqrt_d = 0.08838834764831845f;
                    #pragma clang loop unroll(full)
                    for (int sub = 0; sub < 2; ++sub) {
                        const uint h = sg_id * 2u + uint(sub);
                        const uint q_v = row * 512u + h * 32u + lane;
                        vec<T, 4> vq = reinterpret_cast<const device vec<T, 4>*>(query)[q_v];
                        float4 qf = float4(float(vq[0]), float(vq[1]), float(vq[2]), float(vq[3]));

                        float scores[16];
                        float max_s = -INFINITY;
                        const device vec<T, 4>* k4 = reinterpret_cast<const device vec<T, 4>*>(rf_key + size_t(h) * 16u * 128u);
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 16; ++s) {
                            vec<T, 4> vk = k4[s * 32 + int(lane)];
                            float part = metal::fma(qf.x, float(vk[0]),
                                         metal::fma(qf.y, float(vk[1]),
                                         metal::fma(qf.z, float(vk[2]), qf.w * float(vk[3]))));
                            float sc = simd_sum(part) * inv_sqrt_d;
                            scores[s] = sc;
                            max_s = max(max_s, sc);
                        }
                        float sum_e = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 16; ++s) {
                            scores[s] = metal::exp(scores[s] - max_s);
                            sum_e += scores[s];
                        }
                        const float inv_e = 1.0f / sum_e;
                        float4 acc(0.0f);
                        const device vec<T, 4>* v4 = reinterpret_cast<const device vec<T, 4>*>(rf_value + size_t(h) * 16u * 128u);
                        #pragma clang loop unroll(full)
                        for (int s = 0; s < 16; ++s) {
                            float p = scores[s] * inv_e;
                            vec<T, 4> vv = v4[s * 32 + int(lane)];
                            acc.x = metal::fma(p, float(vv[0]), acc.x);
                            acc.y = metal::fma(p, float(vv[1]), acc.y);
                            acc.z = metal::fma(p, float(vv[2]), acc.z);
                            acc.w = metal::fma(p, float(vv[3]), acc.w);
                        }
                        float4 sd = float4(
                            float(T(float(T(acc.x)) * ref_scale)),
                            float(T(float(T(acc.y)) * ref_scale)),
                            float(T(float(T(acc.z)) * ref_scale)),
                            float(T(float(T(acc.w)) * ref_scale)));
                        if (sub == 0) d0 = sd; else d1 = sd;
                    }
                } else {
                    constexpr float inv_sqrt_d = 0.0625f;
                    const uint h = sg_id;
                    const size_t q_off = ((size_t(b) * 8u + size_t(h)) * size_t(L_per) + size_t(local_row)) * 256u;
                    const device vec<T, 4>* q4 = reinterpret_cast<const device vec<T, 4>*>(query + q_off);
                    vec<T, 4> vq0 = q4[lane];
                    vec<T, 4> vq1 = q4[32u + lane];
                    float4 qf0 = float4(float(vq0[0]), float(vq0[1]), float(vq0[2]), float(vq0[3]));
                    float4 qf1 = float4(float(vq1[0]), float(vq1[1]), float(vq1[2]), float(vq1[3]));

                    float scores[16];
                    float max_s = -INFINITY;
                    const device vec<T, 4>* k4 = reinterpret_cast<const device vec<T, 4>*>(rf_key + size_t(h) * 16u * 256u);
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 16; ++s) {
                        vec<T, 4> vk0 = k4[s * 64 + int(lane)];
                        vec<T, 4> vk1 = k4[s * 64 + 32 + int(lane)];
                        float part = metal::fma(qf0.x, float(vk0[0]),
                                     metal::fma(qf0.y, float(vk0[1]),
                                     metal::fma(qf0.z, float(vk0[2]),
                                     metal::fma(qf0.w, float(vk0[3]),
                                     metal::fma(qf1.x, float(vk1[0]),
                                     metal::fma(qf1.y, float(vk1[1]),
                                     metal::fma(qf1.z, float(vk1[2]), qf1.w * float(vk1[3]))))))));
                        float sc = simd_sum(part) * inv_sqrt_d;
                        scores[s] = sc;
                        max_s = max(max_s, sc);
                    }
                    float sum_e = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 16; ++s) {
                        scores[s] = metal::exp(scores[s] - max_s);
                        sum_e += scores[s];
                    }
                    const float inv_e = 1.0f / sum_e;
                    float4 acc0(0.0f), acc1(0.0f);
                    const device vec<T, 4>* v4 = reinterpret_cast<const device vec<T, 4>*>(rf_value + size_t(h) * 16u * 256u);
                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 16; ++s) {
                        float p = scores[s] * inv_e;
                        vec<T, 4> vv0 = v4[s * 64 + int(lane)];
                        vec<T, 4> vv1 = v4[s * 64 + 32 + int(lane)];
                        acc0.x = metal::fma(p, float(vv0[0]), acc0.x);
                        acc0.y = metal::fma(p, float(vv0[1]), acc0.y);
                        acc0.z = metal::fma(p, float(vv0[2]), acc0.z);
                        acc0.w = metal::fma(p, float(vv0[3]), acc0.w);
                        acc1.x = metal::fma(p, float(vv1[0]), acc1.x);
                        acc1.y = metal::fma(p, float(vv1[1]), acc1.y);
                        acc1.z = metal::fma(p, float(vv1[2]), acc1.z);
                        acc1.w = metal::fma(p, float(vv1[3]), acc1.w);
                    }
                    d0 = float4(
                        float(T(float(T(acc0.x)) * ref_scale)), float(T(float(T(acc0.y)) * ref_scale)),
                        float(T(float(T(acc0.z)) * ref_scale)), float(T(float(T(acc0.w)) * ref_scale)));
                    d1 = float4(
                        float(T(float(T(acc1.x)) * ref_scale)), float(T(float(T(acc1.y)) * ref_scale)),
                        float(T(float(T(acc1.z)) * ref_scale)), float(T(float(T(acc1.w)) * ref_scale)));
                }
            }

            vec<T, 4> vh0 = vec<T, 4>(
                T(float(vx0[0]) + d0.x), T(float(vx0[1]) + d0.y),
                T(float(vx0[2]) + d0.z), T(float(vx0[3]) + d0.w));
            vec<T, 4> vh1 = vec<T, 4>(
                T(float(vx1[0]) + d1.x), T(float(vx1[1]) + d1.y),
                T(float(vx1[2]) + d1.z), T(float(vx1[3]) + d1.w));
            h4[col_v0] = vh0;
            h4[col_v1] = vh1;

            float4 hf0 = float4(float(vh0[0]), float(vh0[1]), float(vh0[2]), float(vh0[3]));
            float4 hf1 = float4(float(vh1[0]), float(vh1[1]), float(vh1[2]), float(vh1[3]));
            float local_sq =
                metal::fma(hf0.x, hf0.x, metal::fma(hf0.y, hf0.y, metal::fma(hf0.z, hf0.z, hf0.w * hf0.w))) +
                metal::fma(hf1.x, hf1.x, metal::fma(hf1.y, hf1.y, metal::fma(hf1.z, hf1.z, hf1.w * hf1.w)));

            threadgroup float sg_sums[8];
            float sg_sq = simd_sum(local_sq);
            if (lane == 0) sg_sums[sg_id] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0) {
                float partial = (lane < 8) ? sg_sums[lane] : 0.0f;
                float total_sq = simd_sum(partial);
                if (lane == 0) sg_sums[0] = metal::rsqrt(total_sq / 2048.0f + 1.0e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_rms = sg_sums[0];
            vec<T, 4> vw0 = w4[col_v0], vw1 = w4[col_v1];
            float4 f0 = hf0 * inv_rms;
            float4 f1 = hf1 * inv_rms;
            n4[col_v0] = vec<T, 4>(
                T(f0.x * (1.0f + float(vw0[0]))), T(f0.y * (1.0f + float(vw0[1]))),
                T(f0.z * (1.0f + float(vw0[2]))), T(f0.w * (1.0f + float(vw0[3]))));
            n4[col_v1] = vec<T, 4>(
                T(f1.x * (1.0f + float(vw1[0]))), T(f1.y * (1.0f + float(vw1[1]))),
                T(f1.z * (1.0f + float(vw1[2]))), T(f1.w * (1.0f + float(vw1[3]))));
        )",
        simd_header(),
        true,
        false);

    int total_rows = h0_2d.shape(0);
    int L_per = total_rows / std::max(1, b_cfg);
    int32_t meta_vals[3] = {L_per, audio_start, valid_end};
    float fmeta_vals[1] = {rf_scale};
    mx::array meta_arr(meta_vals, {3}, mx::int32);
    mx::array fmeta_arr(fmeta_vals, {1}, mx::float32);
    auto outs = kernel(
        {h0_2d, query, rf_key, rf_value, post_ln, meta_arr, fmeta_arr},
        {{total_rows, 2048}, {total_rows, 2048}},
        {h0_2d.dtype(), h0_2d.dtype()},
        {total_rows * 256, 1, 1},
        {256, 1, 1},
        {{"T", h0_2d.dtype()}, {"IS_LINEAR", is_linear ? 1 : 0}, {"B_CFG", std::max(1, b_cfg)}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return {outs[0], outs[1]};
}

// Pack the drafter [Q,K,V] or target [(Q,gate) x 8,K,V] projection directly
// into attention layout. The target SDPA kernel reads gates from the original
// projection. Q and K share one RoPE call after rounding back to the LM dtype.
inline std::tuple<mx::array, mx::array, mx::array> fused_lm_qkv_norm_rope(
    const mx::array& projection,
    const mx::array& q_norm,
    const mx::array& k_norm,
    const mx::array& offset,
    bool gated) {
    if (projection.ndim() != 2 || projection.shape(1) != (gated ? 5120 : 3072) ||
        q_norm.size() != 256 || k_norm.size() != 256) {
        throw std::invalid_argument("Invalid LM QKV projection or norm shape");
    }
    static auto kernel = mx::fast::metal_kernel(
        "ace_lm_qkv_norm_pack",
        {"src", "q_scale", "k_scale"},
        {"heads", "values"},
        R"(
            const uint group = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint col = tid * 4;
            const uint seq = src_shape[0];
            const uint head = group / seq;
            const uint row = group % seq;
            const uint q_width = GATED ? 4096 : 2048;
            const bool is_q = head < 8;
            const uint start = is_q ? head * (q_width / 8) : q_width + (head - 8) * 256;
            const uint base = row * (q_width + 1024) + start + col;

            // One threadgroup per head and token. Preserve the FP32 reduction
            // order of RMSNorm with four consecutive components per lane.
            float4 x = float4(src[base], src[base + 1], src[base + 2], src[base + 3]);
            float power = 0.0f;
            for (uint j = 0; j < 4; ++j) power += x[j] * x[j];
            const float partial = simd_sum(power);
            threadgroup float sums[2];
            if ((tid & 31) == 0) sums[tid / 32] = partial;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float gain = metal::precise::rsqrt((sums[0] + sums[1]) * (1.0f / 256.0f) + 1e-6f);
            const uint dst = group * 256 + col;
            for (uint j = 0; j < 4; ++j) {
                const float scale = is_q ? float(q_scale[col + j]) : float(k_scale[col + j]);
                heads[dst + j] = T((x[j] * gain) * scale);
                if (!is_q) values[dst + j - 8 * seq * 256] = src[base + 512 + j];
            }
        )",
        simd_header(),
        true,
        false);

    const int seq = projection.shape(0);
    auto packed = kernel(
        {projection, q_norm, k_norm},
        {{1, 10, seq, 256}, {1, 2, seq, 256}},
        {projection.dtype(), projection.dtype()},
        {seq * 10 * 64, 1, 1},
        {64, 1, 1},
        {{"GATED", static_cast<int>(gated)}, {"T", projection.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
    auto qk = mx::fast::rope(packed[0], gated ? 64 : 256, false, 1e7f, 1.0f, offset);
    auto heads = mx::split(qk, mx::Shape{8}, 1);
    return {heads[0], heads[1], packed[1]};
}

// 5c. Zero-JIT Single-Dispatch LM/Drafter FP32-Accumulated RMSNorm (hidden=2048, direct `w`, bit-exact 0.000000!)
inline mx::array fused_rms_norm_lm_2048(const mx::array& x_2d, const mx::array& w_1d) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_lm_rmsnorm_2048",
        {"x", "w"},
        {"norm_out"},
        R"(
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;       // 0..127
            const uint sg_id = simdgroup_index_in_threadgroup;  // 0..3
            const uint lane = thread_index_in_simdgroup;        // 0..31

            const size_t base = size_t(row) * 2048u;
            const device vec<T, 4>* x4 = reinterpret_cast<const device vec<T, 4>*>(x + base);
            const device vec<TW, 4>* w4 = reinterpret_cast<const device vec<TW, 4>*>(w);
            device vec<T, 4>* n4 = reinterpret_cast<device vec<T, 4>*>(norm_out + base);

            float4 hf[4];
            float local_sq = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint idx = tid + uint(k) * 128u;
                vec<T, 4> vx = x4[idx];
                float4 f = float4(float(vx[0]), float(vx[1]), float(vx[2]), float(vx[3]));
                hf[k] = f;
                local_sq = metal::fma(f.x, f.x, metal::fma(f.y, f.y, metal::fma(f.z, f.z, metal::fma(f.w, f.w, local_sq))));
            }
            threadgroup float sg_sums[4];
            float sg_sq = simd_sum(local_sq);
            if (lane == 0) sg_sums[sg_id] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0) {
                float p = (lane < 4) ? sg_sums[lane] : 0.0f;
                float tot = simd_sum(p);
                if (lane == 0) sg_sums[0] = metal::rsqrt(tot / 2048.0f + 1.0e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_rms = sg_sums[0];
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint idx = tid + uint(k) * 128u;
                vec<TW, 4> vw = w4[idx];
                float4 f = hf[k] * inv_rms;
                n4[idx] = vec<T, 4>(
                    T(f.x * float(vw[0])), T(f.y * float(vw[1])),
                    T(f.z * float(vw[2])), T(f.w * float(vw[3])));
            }
        )",
        simd_header(),
        true,
        false);
    int S = x_2d.shape(0);
    return kernel(
        {mx::contiguous(x_2d), w_1d},
        {{S, 2048}},
        {x_2d.dtype()},
        {S * 128, 1, 1},
        {128, 1, 1},
        {{"T", x_2d.dtype()}, {"TW", w_1d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu)[0];
}

// 5d. Zero-JIT Single-Dispatch LM/Drafter ResidualAdd + FP32-Accumulated RMSNorm (hidden=2048, bit-exact 0.000000!)
inline std::pair<mx::array, mx::array> fused_add_rms_norm_lm_2048(
    const mx::array& x_2d,
    const mx::array& upd_2d,
    const mx::array& w_1d) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_lm_add_rmsnorm_2048",
        {"x", "upd", "w"},
        {"h_out", "norm_out"},
        R"(
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;       // 0..127
            const uint sg_id = simdgroup_index_in_threadgroup;  // 0..3
            const uint lane = thread_index_in_simdgroup;        // 0..31

            const size_t base = size_t(row) * 2048u;
            const device vec<T, 4>* x4 = reinterpret_cast<const device vec<T, 4>*>(x + base);
            const device vec<T, 4>* u4 = reinterpret_cast<const device vec<T, 4>*>(upd + base);
            const device vec<TW, 4>* w4 = reinterpret_cast<const device vec<TW, 4>*>(w);
            device vec<T, 4>* h4 = reinterpret_cast<device vec<T, 4>*>(h_out + base);
            device vec<T, 4>* n4 = reinterpret_cast<device vec<T, 4>*>(norm_out + base);

            float4 hf[4];
            float local_sq = 0.0f;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint idx = tid + uint(k) * 128u;
                vec<T, 4> vx = x4[idx];
                vec<T, 4> vu = u4[idx];
                vec<T, 4> vh = vec<T, 4>(
                    T(float(vx[0]) + float(vu[0])), T(float(vx[1]) + float(vu[1])),
                    T(float(vx[2]) + float(vu[2])), T(float(vx[3]) + float(vu[3])));
                h4[idx] = vh;
                float4 f = float4(float(vh[0]), float(vh[1]), float(vh[2]), float(vh[3]));
                hf[k] = f;
                local_sq = metal::fma(f.x, f.x, metal::fma(f.y, f.y, metal::fma(f.z, f.z, metal::fma(f.w, f.w, local_sq))));
            }

            threadgroup float sg_sums[4];
            float sg_sq = simd_sum(local_sq);
            if (lane == 0) sg_sums[sg_id] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_id == 0) {
                float p = (lane < 4) ? sg_sums[lane] : 0.0f;
                float tot = simd_sum(p);
                if (lane == 0) sg_sums[0] = metal::rsqrt(tot / 2048.0f + 1.0e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float inv_rms = sg_sums[0];
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint idx = tid + uint(k) * 128u;
                vec<TW, 4> vw = w4[idx];
                float4 f = hf[k] * inv_rms;
                n4[idx] = vec<T, 4>(
                    T(f.x * float(vw[0])), T(f.y * float(vw[1])),
                    T(f.z * float(vw[2])), T(f.w * float(vw[3])));
            }
        )",
        simd_header(),
        true,
        false);
    int S = x_2d.shape(0);
    auto outs = kernel(
        {mx::contiguous(x_2d), mx::contiguous(upd_2d), w_1d},
        {{S, 2048}, {S, 2048}},
        {x_2d.dtype(), x_2d.dtype()},
        {S * 128, 1, 1},
        {128, 1, 1},
        {{"T", x_2d.dtype()}, {"TW", w_1d.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return {outs[0], outs[1]};
}

// 5e. Pure-functional `mx::compile`-compatible Full-Core GQA Split-K FlashAttention (`Q_LEN * 8` TGs saturating all 40 M5 Max cores)!
inline mx::array fused_gqa_sdpa_d256_compiled(
    const mx::array& q_4d,        // [1, 8, Q_LEN, 256]
    const mx::array& k_ctx,       // [N_L, 2, CAP, 256]
    const mx::array& v_ctx,       // [N_L, 2, CAP, 256]
    const mx::array& k_blk,       // [1, 2, Q_LEN, 256]
    const mx::array& v_blk,       // [1, 2, Q_LEN, 256]
    const mx::array& ctx_len_arr, // [1] int32
    int layer_idx,
    int is_causal) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_gqa_sdpa_d256_blk_compiled",
        {"q", "k_ctx", "v_ctx", "k_blk", "v_blk", "ctx_len_arr"},
        {"out"},
        R"(
            const uint q_pos = threadgroup_position_in_grid.x;
            const uint h = threadgroup_position_in_grid.y;      // 0..7 (48..64 TGs -> all 40 M5 Max cores active!)
            const uint sg_id = simdgroup_index_in_threadgroup;  // 0..3
            const uint lane = thread_index_in_simdgroup;        // 0..31

            const int ctx_len = ctx_len_arr[0];
            const int cap = k_ctx_shape[2];
            const int q_len = q_shape[2];
            if (int(q_pos) >= q_len || h >= 8u) return;

            const uint kvh = h >> 2;
            const int total_kv = (IS_CAUSAL != 0) ? (ctx_len + int(q_pos) + 1) : (ctx_len + q_len);

            const size_t q_off = (size_t(h) * size_t(q_len) + size_t(q_pos)) * 256u;
            const device vec<T, 4>* q4 = reinterpret_cast<const device vec<T, 4>*>(q + q_off);
            vec<T, 4> vq0 = q4[lane];
            vec<T, 4> vq1 = q4[32u + lane];
            const float4 q0 = float4(float(vq0[0]), float(vq0[1]), float(vq0[2]), float(vq0[3])) * 0.0625f;
            const float4 q1 = float4(float(vq1[0]), float(vq1[1]), float(vq1[2]), float(vq1[3])) * 0.0625f;

            const size_t ctx_head_off = (size_t(LAYER_IDX) * 2u + size_t(kvh)) * size_t(cap) * 256u;
            const size_t blk_head_off = size_t(kvh) * size_t(q_len) * 256u;
            const device vec<T, 4>* kc4 = reinterpret_cast<const device vec<T, 4>*>(k_ctx + ctx_head_off);
            const device vec<T, 4>* vc4 = reinterpret_cast<const device vec<T, 4>*>(v_ctx + ctx_head_off);
            const device vec<T, 4>* kb4 = reinterpret_cast<const device vec<T, 4>*>(k_blk + blk_head_off);
            const device vec<T, 4>* vb4 = reinterpret_cast<const device vec<T, 4>*>(v_blk + blk_head_off);

            float m = -INFINITY;
            float l = 0.0f;
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);

            for (int t = int(sg_id); t < total_kv; t += 4) {
                vec<T, 4> vk0, vk1, vv0, vv1;
                if (t < ctx_len) {
                    const size_t tok_v = size_t(t) * 64u;
                    vk0 = kc4[tok_v + lane];
                    vk1 = kc4[tok_v + 32u + lane];
                    vv0 = vc4[tok_v + lane];
                    vv1 = vc4[tok_v + 32u + lane];
                } else {
                    const size_t tok_v = size_t(t - ctx_len) * 64u;
                    vk0 = kb4[tok_v + lane];
                    vk1 = kb4[tok_v + 32u + lane];
                    vv0 = vb4[tok_v + lane];
                    vv1 = vb4[tok_v + 32u + lane];
                }
                float part = metal::fma(q0.x, float(vk0[0]),
                             metal::fma(q0.y, float(vk0[1]),
                             metal::fma(q0.z, float(vk0[2]),
                             metal::fma(q0.w, float(vk0[3]),
                             metal::fma(q1.x, float(vk1[0]),
                             metal::fma(q1.y, float(vk1[1]),
                             metal::fma(q1.z, float(vk1[2]), q1.w * float(vk1[3]))))))));
                float sc = simd_sum(part);
                float m_new = max(m, sc);
                float alpha = (l > 0.0f) ? metal::exp(m - m_new) : 0.0f;
                float p = metal::exp(sc - m_new);
                l = l * alpha + p;
                acc0 = acc0 * alpha + p * float4(float(vv0[0]), float(vv0[1]), float(vv0[2]), float(vv0[3]));
                acc1 = acc1 * alpha + p * float4(float(vv1[0]), float(vv1[1]), float(vv1[2]), float(vv1[3]));
                m = m_new;
            }

            threadgroup float tg_m[4];
            threadgroup float tg_l[4];
            threadgroup float4 tg_a0[4][32];
            threadgroup float4 tg_a1[4][32];
            if (lane == 0) {
                tg_m[sg_id] = m;
                tg_l[sg_id] = l;
            }
            tg_a0[sg_id][lane] = acc0;
            tg_a1[sg_id][lane] = acc1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0) {
                float M = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
                float L = 0.0f;
                float4 out0 = float4(0.0f);
                float4 out1 = float4(0.0f);
                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                    if (tg_l[s] > 0.0f) {
                        float w = metal::exp(tg_m[s] - M);
                        L += tg_l[s] * w;
                        out0 += tg_a0[s][lane] * w;
                        out1 += tg_a1[s][lane] * w;
                    }
                }
                const float inv_L = 1.0f / max(L, 1e-20f);
                out0 *= inv_L;
                out1 *= inv_L;
                const size_t out_off = size_t(q_pos) * 2048u + size_t(h) * 256u;
                device vec<T, 4>* o4 = reinterpret_cast<device vec<T, 4>*>(out + out_off);
                o4[lane] = vec<T, 4>(T(out0.x), T(out0.y), T(out0.z), T(out0.w));
                o4[32u + lane] = vec<T, 4>(T(out1.x), T(out1.y), T(out1.z), T(out1.w));
            }
        )",
        simd_header(),
        true,
        false);
    int q_len = q_4d.shape(2);
    auto qc = q_4d.flags().row_contiguous ? q_4d : mx::contiguous(q_4d);
    auto kb = k_blk.flags().row_contiguous ? k_blk : mx::contiguous(k_blk);
    auto vb = v_blk.flags().row_contiguous ? v_blk : mx::contiguous(v_blk);
    return kernel(
        {qc, k_ctx, v_ctx, kb, vb, ctx_len_arr},
        {{q_len, 2048}},
        {q_4d.dtype()},
        {q_len * 128, 8, 1},
        {128, 1, 1},
        {{"T", q_4d.dtype()}, {"LAYER_IDX", layer_idx}, {"IS_CAUSAL", is_causal}},
        std::nullopt,
        false,
        mx::Device::gpu)[0];
}

// 5f. Pure-functional `mx::compile`-compatible Full-Core Causal GQA Split-K FlashAttention + Strided `qkv_2d` Gate!
// Saturates all 40 M5 Max cores (`Q_LEN * 8 = 48` TGs, SLC-cached KV) while eliminating `gate_2d` slice & copy!
inline mx::array fused_gqa_sdpa_d256_gated_qkv_compiled(
    const mx::array& q_4d,
    const mx::array& k_ctx,
    const mx::array& v_ctx,
    const mx::array& k_blk,
    const mx::array& v_blk,
    const mx::array& qkv_2d,      // [Q_LEN, 5120] BF16
    const mx::array& ctx_len_arr, // [1] int32
    int layer_idx) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_gqa_sdpa_d256_blk_gated_qkv_compiled",
        {"q", "k_ctx", "v_ctx", "k_blk", "v_blk", "qkv", "ctx_len_arr"},
        {"out"},
        R"(
            const uint q_pos = threadgroup_position_in_grid.x;
            const uint h = threadgroup_position_in_grid.y;      // 0..7 (48 TGs -> all 40 M5 Max cores active!)
            const uint sg_id = simdgroup_index_in_threadgroup;  // 0..3
            const uint lane = thread_index_in_simdgroup;        // 0..31

            const int ctx_len = ctx_len_arr[0];
            const int cap = k_ctx_shape[2];
            const int q_len = q_shape[2];
            if (int(q_pos) >= q_len || h >= 8u) return;

            const uint kvh = h >> 2;
            const int total_kv = ctx_len + int(q_pos) + 1;

            const size_t q_off = (size_t(h) * size_t(q_len) + size_t(q_pos)) * 256u;
            const device vec<T, 4>* q4 = reinterpret_cast<const device vec<T, 4>*>(q + q_off);
            vec<T, 4> vq0 = q4[lane];
            vec<T, 4> vq1 = q4[32u + lane];
            const float4 q0 = float4(float(vq0[0]), float(vq0[1]), float(vq0[2]), float(vq0[3])) * 0.0625f;
            const float4 q1 = float4(float(vq1[0]), float(vq1[1]), float(vq1[2]), float(vq1[3])) * 0.0625f;

            const size_t ctx_head_off = (size_t(LAYER_IDX) * 2u + size_t(kvh)) * size_t(cap) * 256u;
            const size_t blk_head_off = size_t(kvh) * size_t(q_len) * 256u;
            const device vec<T, 4>* kc4 = reinterpret_cast<const device vec<T, 4>*>(k_ctx + ctx_head_off);
            const device vec<T, 4>* vc4 = reinterpret_cast<const device vec<T, 4>*>(v_ctx + ctx_head_off);
            const device vec<T, 4>* kb4 = reinterpret_cast<const device vec<T, 4>*>(k_blk + blk_head_off);
            const device vec<T, 4>* vb4 = reinterpret_cast<const device vec<T, 4>*>(v_blk + blk_head_off);

            float m = -INFINITY;
            float l = 0.0f;
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);

            for (int t = int(sg_id); t < total_kv; t += 4) {
                vec<T, 4> vk0, vk1, vv0, vv1;
                if (t < ctx_len) {
                    const size_t tok_v = size_t(t) * 64u;
                    vk0 = kc4[tok_v + lane];
                    vk1 = kc4[tok_v + 32u + lane];
                    vv0 = vc4[tok_v + lane];
                    vv1 = vc4[tok_v + 32u + lane];
                } else {
                    const size_t tok_v = size_t(t - ctx_len) * 64u;
                    vk0 = kb4[tok_v + lane];
                    vk1 = kb4[tok_v + 32u + lane];
                    vv0 = vb4[tok_v + lane];
                    vv1 = vb4[tok_v + 32u + lane];
                }
                float part = metal::fma(q0.x, float(vk0[0]),
                             metal::fma(q0.y, float(vk0[1]),
                             metal::fma(q0.z, float(vk0[2]),
                             metal::fma(q0.w, float(vk0[3]),
                             metal::fma(q1.x, float(vk1[0]),
                             metal::fma(q1.y, float(vk1[1]),
                             metal::fma(q1.z, float(vk1[2]), q1.w * float(vk1[3]))))))));
                float sc = simd_sum(part);
                float m_new = max(m, sc);
                float alpha = (l > 0.0f) ? metal::exp(m - m_new) : 0.0f;
                float p = metal::exp(sc - m_new);
                l = l * alpha + p;
                acc0 = acc0 * alpha + p * float4(float(vv0[0]), float(vv0[1]), float(vv0[2]), float(vv0[3]));
                acc1 = acc1 * alpha + p * float4(float(vv1[0]), float(vv1[1]), float(vv1[2]), float(vv1[3]));
                m = m_new;
            }

            threadgroup float tg_m[4];
            threadgroup float tg_l[4];
            threadgroup float4 tg_a0[4][32];
            threadgroup float4 tg_a1[4][32];
            if (lane == 0) {
                tg_m[sg_id] = m;
                tg_l[sg_id] = l;
            }
            tg_a0[sg_id][lane] = acc0;
            tg_a1[sg_id][lane] = acc1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_id == 0) {
                float M = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
                float L = 0.0f;
                float4 out0 = float4(0.0f);
                float4 out1 = float4(0.0f);
                #pragma clang loop unroll(full)
                for (int s = 0; s < 4; ++s) {
                    if (tg_l[s] > 0.0f) {
                        float w = metal::exp(tg_m[s] - M);
                        L += tg_l[s] * w;
                        out0 += tg_a0[s][lane] * w;
                        out1 += tg_a1[s][lane] * w;
                    }
                }
                const float inv_L = 1.0f / max(L, 1e-20f);
                out0 *= inv_L;
                out1 *= inv_L;
                const size_t g_off = size_t(q_pos) * 5120u + size_t(h) * 512u + 256u;
                const device vec<T, 4>* g4 = reinterpret_cast<const device vec<T, 4>*>(qkv + g_off);
                vec<T, 4> vg0 = g4[lane];
                vec<T, 4> vg1 = g4[32u + lane];
                const size_t out_off = size_t(q_pos) * 2048u + size_t(h) * 256u;
                device vec<T, 4>* o4 = reinterpret_cast<device vec<T, 4>*>(out + out_off);
                o4[lane] = vec<T, 4>(
                    T(out0.x / (1.0f + metal::exp(-float(vg0[0])))),
                    T(out0.y / (1.0f + metal::exp(-float(vg0[1])))),
                    T(out0.z / (1.0f + metal::exp(-float(vg0[2])))),
                    T(out0.w / (1.0f + metal::exp(-float(vg0[3])))));
                o4[32u + lane] = vec<T, 4>(
                    T(out1.x / (1.0f + metal::exp(-float(vg1[0])))),
                    T(out1.y / (1.0f + metal::exp(-float(vg1[1])))),
                    T(out1.z / (1.0f + metal::exp(-float(vg1[2])))),
                    T(out1.w / (1.0f + metal::exp(-float(vg1[3])))));
            }
        )",
        simd_header(),
        true,
        false);
    int q_len = q_4d.shape(2);
    auto qc = q_4d.flags().row_contiguous ? q_4d : mx::contiguous(q_4d);
    auto kb = k_blk.flags().row_contiguous ? k_blk : mx::contiguous(k_blk);
    auto vb = v_blk.flags().row_contiguous ? v_blk : mx::contiguous(v_blk);
    return kernel(
        {qc, k_ctx, v_ctx, kb, vb, qkv_2d, ctx_len_arr},
        {{q_len, 2048}},
        {q_4d.dtype()},
        {q_len * 128, 8, 1},
        {128, 1, 1},
        {{"T", q_4d.dtype()}, {"LAYER_IDX", layer_idx}},
        std::nullopt,
        false,
        mx::Device::gpu)[0];
}

} // namespace metal_ops

} // namespace acemusic
