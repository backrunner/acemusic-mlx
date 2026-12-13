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
    out.weight = mx::contiguous(mx::slice(src.weight, {start_row, 0}, {end_row, w_cols}));
    if (src.quantized) {
        int s_cols = src.scales->shape(-1);
        out.scales = mx::contiguous(mx::slice(*src.scales, {start_row, 0}, {end_row, s_cols}));
        if (src.biases.has_value()) {
            out.biases = mx::contiguous(mx::slice(*src.biases, {start_row, 0}, {end_row, s_cols}));
        }
    }
    if (src.bias.has_value()) {
        out.bias = mx::contiguous(mx::slice(*src.bias, {start_row}, {end_row}));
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

// 3. DiT OffsetRMSNorm (`(x / rms(x)) * (1 + weight)` without FP32 tensor copies)
inline mx::array fused_offset_rms_norm(const mx::array& x, const mx::array& weight) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_offset_rms_norm",
        {"x", "weight"},
        {"y"},
        R"(
            const uint row = threadgroup_position_in_grid.x;
            const uint tid = thread_index_in_threadgroup;
            const uint sg_id = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (row >= uint(ROWS)) return;

            threadgroup float sg_sums[8];
            const size_t base = size_t(row) * size_t(DIM);
            float local_sq = 0.0f;
            for (uint d = tid; d < uint(DIM); d += 256) {
                float v = float(x[base + d]);
                local_sq = metal::fma(v, v, local_sq);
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
            for (uint d = tid; d < uint(DIM); d += 256) {
                float v = float(x[base + d]) * inv_rms * (1.0f + float(weight[d]));
                y[base + d] = T(v);
            }
        )",
        simd_header(),
        true,
        false);

    auto orig_shape = x.shape();
    int dim = orig_shape.back();
    int rows = static_cast<int>(x.size() / dim);
    auto flat = mx::reshape(mx::contiguous(x), {rows, dim});
    auto outs = kernel(
        {flat, mx::contiguous(weight)},
        {{rows, dim}},
        {x.dtype()},
        {rows * 256, 1, 1},
        {256, 1, 1},
        {{"ROWS", rows}, {"DIM", dim}, {"T", x.dtype()}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return mx::reshape(outs[0], orig_shape);
}

// 4. DiT Fused Gated RMSNorm * SiLU (BF16-rounded scan output + direct `w` scale)
inline mx::array fused_gated_rmsnorm_silu(
    const mx::array& out_fp32,
    const mx::array& weight,
    const mx::array& z_raw,
    mx::Dtype out_dtype) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_fused_gated_rmsnorm_silu",
        {"out_fp32", "weight", "z_raw"},
        {"y"},
        R"(
            const uint vec_id = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (vec_id >= uint(TOTAL_VECS)) return;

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
            mx::contiguous(mx::astype(out_fp32, mx::float32)),
            mx::contiguous(weight),
            mx::contiguous(z_raw),
        },
        {shape},
        {out_dtype},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {{"TOTAL_VECS", total_vecs}, {"HEAD_DIM", head_dim}, {"T", out_dtype}},
        std::nullopt,
        false,
        mx::Device::gpu);
    return outs[0];
}

// 5. Fused Gated DeltaNet Q/K L2 Norm + Decay/Beta Prep
inline std::tuple<mx::array, mx::array, mx::array, mx::array> fused_gdn_prep(
    const mx::array& q,
    const mx::array& k,
    const mx::array& a,
    const mx::array& b,
    const mx::array& a_log,
    const mx::array& dt_bias) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_fused_gdn_prep",
        {"q_in", "k_in", "a_in", "b_in", "a_log", "dt_bias"},
        {"q_out", "k_out", "g_out", "beta_out"},
        R"(
            const uint pair_id = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (pair_id >= uint(BT * NUM_K_HEADS)) return;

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
            mx::contiguous(a_log),
            mx::contiguous(dt_bias),
        },
        {q.shape(), k.shape(), {batch, time, num_v_heads}, {batch, time, num_v_heads}},
        {mx::float32, mx::float32, mx::float32, mx::float32},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {
            {"BT", bt},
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

// 6. True Zero-Copy Bidirectional Gated DeltaNet Register Scan (`REVERSE = 0` or `1`)
// Supports `valid_end <= TIME` so trailing padded tokens stay isolated without full-tensor gather copies!
inline mx::array bidir_gated_delta_scan(
    const mx::array& q,
    const mx::array& k,
    const mx::array& v_in,
    const mx::array& g,
    const mx::array& beta,
    bool reverse,
    int valid_end = -1) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_bidir_gdn_scan",
        {"q", "k", "v", "g", "beta"},
        {"out"},
        R"(
            const uint global_sg = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (global_sg >= uint(BATCH * NUM_V_HEADS * DV)) return;

            const uint vr = global_sg % uint(DV);
            const uint bh = global_sg / uint(DV);
            const uint vh = bh % uint(NUM_V_HEADS);
            const uint b = bh / uint(NUM_V_HEADS);
            const uint kh = vh / uint(V_PER_K);

            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const uint c0 = lane * 4;

            for (int step = 0; step < TIME; ++step) {
                const int t = (REVERSE && step < VALID_END) ? (VALID_END - 1 - step) : step;
                const size_t qk_at = ((size_t(b) * TIME + size_t(t)) * NUM_K_HEADS + size_t(kh)) * DK + size_t(c0);
                const size_t v_at = ((size_t(b) * TIME + size_t(t)) * NUM_V_HEADS + size_t(vh)) * DV + size_t(vr);
                const size_t gb_at = (size_t(b) * TIME + size_t(t)) * NUM_V_HEADS + size_t(vh);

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
    auto vf = mx::contiguous(mx::astype(v_in, mx::float32));

    auto outs = kernel(
        {mx::contiguous(q), mx::contiguous(k), vf, mx::contiguous(g), mx::contiguous(beta)},
        {v_in.shape()},
        {mx::float32},
        {num_tgs * 128, 1, 1},
        {128, 1, 1},
        {
            {"BATCH", batch},
            {"TIME", time},
            {"VALID_END", v_end},
            {"NUM_K_HEADS", num_k_heads},
            {"NUM_V_HEADS", num_v_heads},
            {"V_PER_K", v_per_k},
            {"DK", dk},
            {"DV", dv},
            {"REVERSE", reverse ? 1 : 0},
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

} // namespace metal_ops

} // namespace acemusic
