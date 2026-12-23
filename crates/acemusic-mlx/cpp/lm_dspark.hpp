#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "acemusic_mlx.h"
#include "kernels_metal.hpp"

namespace acemusic {

namespace fs = std::filesystem;

constexpr int LM_VOCAB_SIZE = 280845;
constexpr int LM_PLAN_VOCAB = 248077;
constexpr int LM_ABC_VOCAB = 248044;
constexpr int LM_MUSIC_VOCAB = 32770; // [248044, 248046, 248077..280844]
constexpr int LM_MUSIC_OFFSET = 248077;
constexpr int DRAFTER_BLOCK_SIZE = 8;
constexpr int DRAFTER_MASK_TOKEN_ID = 248077;
constexpr int LOOP_MAX_CONTEXT = 24576;

// ---- KV & Recurrent GDN Caches (with O(1) Verify Rollback) -----------------

struct LmKVCache {
    static constexpr int STEP = 512;
    std::optional<mx::array> keys;
    std::optional<mx::array> values;
    int offset = 0;

    void reset() {
        keys.reset();
        values.reset();
        offset = 0;
    }

    std::pair<mx::array, mx::array> update_and_fetch(const mx::array& k, const mx::array& v) {
        int prev = offset;
        int B = k.shape(0);
        int H = k.shape(1);
        int T = k.shape(2);
        int Dk = k.shape(3);
        int Dv = v.shape(3);

        if (!keys.has_value() || (prev + T) > keys->shape(2)) {
            int n_steps = (STEP + T - 1) / STEP;
            int alloc = n_steps * STEP;
            auto new_k = mx::zeros({B, H, alloc, Dk}, k.dtype());
            auto new_v = mx::zeros({B, H, alloc, Dv}, v.dtype());
            if (keys.has_value()) {
                if (prev % STEP != 0) {
                    keys = mx::slice(*keys, {0, 0, 0, 0}, {B, H, prev, Dk});
                    values = mx::slice(*values, {0, 0, 0, 0}, {B, H, prev, Dv});
                }
                keys = mx::concatenate({*keys, new_k}, 2);
                values = mx::concatenate({*values, new_v}, 2);
            } else {
                keys = new_k;
                values = new_v;
            }
        }
        offset += T;
        mx::array k_buf = std::move(*keys);
        mx::array v_buf = std::move(*values);
        keys.reset();
        values.reset();
        k_buf = mx::slice_update(std::move(k_buf), k, {0, 0, prev, 0}, {B, H, offset, Dk});
        v_buf = mx::slice_update(std::move(v_buf), v, {0, 0, prev, 0}, {B, H, offset, Dv});
        keys = std::move(k_buf);
        values = std::move(v_buf);
        return {
            mx::slice(*keys, {0, 0, 0, 0}, {B, H, offset, Dk}),
            mx::slice(*values, {0, 0, 0, 0}, {B, H, offset, Dv})
        };
    }

    void rollback_to(int target_offset) {
        offset = target_offset;
    }
};

struct LmLogicalCache {
    bool is_linear = false;
    LmKVCache kv;
    std::optional<mx::array> conv_state; // [1, 3, 6144] BF16
    std::optional<mx::array> ssm_state;  // [1, 16, 128, 128] FP32

    // Stashed verify intermediates for zero-recompute GDN partial rollback
    std::optional<mx::array> verify_conv_input;
    std::optional<mx::array> verify_q;
    std::optional<mx::array> verify_k;
    std::optional<mx::array> verify_v;
    std::optional<mx::array> verify_g;
    std::optional<mx::array> verify_beta;
    std::optional<mx::array> verify_full_ssm;
    int verify_width = 0;

    void reset() {
        kv.reset();
        conv_state.reset();
        ssm_state.reset();
        clear_verify_stash();
    }

    void clear_verify_stash() {
        verify_conv_input.reset();
        verify_q.reset();
        verify_k.reset();
        verify_v.reset();
        verify_g.reset();
        verify_beta.reset();
        verify_full_ssm.reset();
        verify_width = 0;
    }

    void commit_verify(int keep, int prev_kv_offset) {
        if (!is_linear) {
            kv.rollback_to(prev_kv_offset + keep);
            return;
        }
        int B = verify_conv_input->shape(0);
        int conv_dim = verify_conv_input->shape(2);
        // For B=1, slicing axis 1 is already row-contiguous — zero copy!
        conv_state = mx::slice(*verify_conv_input, {0, keep, 0}, {B, keep + 3, conv_dim});
        if (keep == verify_width) {
            // 100% block acceptance: O(1) pointer move, zero extra GDN launches!
            ssm_state = verify_full_ssm;
        } else {
            int hk = verify_q->shape(2);
            int dk = verify_q->shape(3);
            int hv = verify_v->shape(2);
            int dv = verify_v->shape(3);
            auto q_s = mx::slice(*verify_q, {0, 0, 0, 0}, {B, keep, hk, dk});
            auto k_s = mx::slice(*verify_k, {0, 0, 0, 0}, {B, keep, hk, dk});
            auto v_s = mx::slice(*verify_v, {0, 0, 0, 0}, {B, keep, hv, dv});
            auto g_s = mx::slice(*verify_g, {0, 0, 0}, {B, keep, hv});
            auto b_s = mx::slice(*verify_beta, {0, 0, 0}, {B, keep, hv});
            auto res = mx::fast::gated_delta_update(q_s, k_s, v_s, g_s, b_s, ssm_state);
            ssm_state = res[1];
        }
        clear_verify_stash();
    }

    void collect_eval(std::vector<mx::array>& out) const {
        if (is_linear) {
            if (conv_state.has_value()) out.push_back(*conv_state);
            if (ssm_state.has_value()) out.push_back(*ssm_state);
        } else {
            if (kv.keys.has_value()) out.push_back(*kv.keys);
            if (kv.values.has_value()) out.push_back(*kv.values);
        }
    }
};

// Unified N-Layer Full-Attention KV Cache (`[N_FA, 2, CAP, 256]`) — 1 K+V slice_update per round on `keep` tokens ONLY!
struct LmFullKVCacheN {
    static constexpr int STEP = 512;
    int num_layers = 8;
    std::optional<mx::array> keys;   // [num_layers, 2, CAP, 256] BF16
    std::optional<mx::array> values; // [num_layers, 2, CAP, 256] BF16
    int offset = 0;

    void reset(int nl) {
        num_layers = nl;
        keys.reset();
        values.reset();
        offset = 0;
    }

    void ensure_capacity(int needed_total, mx::Dtype dt) {
        if (!keys.has_value() || needed_total > keys->shape(2)) {
            int cur = keys.has_value() ? keys->shape(2) : 0;
            int grow = std::max(STEP, ((needed_total - cur + STEP - 1) / STEP) * STEP);
            auto nk = mx::zeros({num_layers, 2, grow, 256}, dt);
            auto nv = mx::zeros({num_layers, 2, grow, 256}, dt);
            if (keys.has_value()) {
                keys = mx::concatenate({*keys, nk}, 2);
                values = mx::concatenate({*values, nv}, 2);
            } else {
                keys = nk;
                values = nv;
            }
        }
    }

    void append_committed(const mx::array& kN, const mx::array& vN) {
        // kN, vN: [num_layers, 2, S, 256]
        int S = kN.shape(2);
        ensure_capacity(offset + S + 16, kN.dtype());
        mx::array k_buf = std::move(*keys);
        mx::array v_buf = std::move(*values);
        keys.reset();
        values.reset();
        k_buf = mx::slice_update(std::move(k_buf), kN, {0, 0, offset, 0}, {num_layers, 2, offset + S, 256});
        v_buf = mx::slice_update(std::move(v_buf), vN, {0, 0, offset, 0}, {num_layers, 2, offset + S, 256});
        keys = std::move(k_buf);
        values = std::move(v_buf);
        offset += S;
    }

    void collect_eval(std::vector<mx::array>& out) const {
        if (keys.has_value()) out.push_back(*keys);
        if (values.has_value()) out.push_back(*values);
    }
};

// Unified 5-Layer Drafter Context Cache (`[5, 2, CAP, 256]`) — 1 K+V slice_update per round, read-only during draft!
struct DrafterCtxCache5 {
    static constexpr int STEP = 1024;
    static constexpr int NUM_LAYERS = 5;
    std::optional<mx::array> keys;   // [5, 2, CAP, 256] BF16
    std::optional<mx::array> values; // [5, 2, CAP, 256] BF16
    int offset = 0;

    void reset() {
        keys.reset();
        values.reset();
        offset = 0;
    }

    void ensure_capacity(int needed_total, mx::Dtype dt) {
        if (!keys.has_value() || needed_total > keys->shape(2)) {
            int cur = keys.has_value() ? keys->shape(2) : 0;
            int grow = std::max(STEP, ((needed_total - cur + STEP - 1) / STEP) * STEP);
            auto nk = mx::zeros({NUM_LAYERS, 2, grow, 256}, dt);
            auto nv = mx::zeros({NUM_LAYERS, 2, grow, 256}, dt);
            if (keys.has_value()) {
                keys = mx::concatenate({*keys, nk}, 2);
                values = mx::concatenate({*values, nv}, 2);
            } else {
                keys = nk;
                values = nv;
            }
        }
    }

    void append_committed(const mx::array& k5, const mx::array& v5) {
        // k5, v5: [5, 2, S, 256]
        int S = k5.shape(2);
        ensure_capacity(offset + S + 16, k5.dtype());
        mx::array k_buf = std::move(*keys);
        mx::array v_buf = std::move(*values);
        keys.reset();
        values.reset();
        k_buf = mx::slice_update(std::move(k_buf), k5, {0, 0, offset, 0}, {NUM_LAYERS, 2, offset + S, 256});
        v_buf = mx::slice_update(std::move(v_buf), v5, {0, 0, offset, 0}, {NUM_LAYERS, 2, offset + S, 256});
        keys = std::move(k_buf);
        values = std::move(v_buf);
        offset += S;
    }

    void collect_eval(std::vector<mx::array>& out) const {
        if (keys.has_value()) out.push_back(*keys);
        if (values.has_value()) out.push_back(*values);
    }
};

// ---- Exact GPU Top-K -> Renormalize -> Top-P & Speculative Accept ----------

inline mx::array truncate_probs_exact(const mx::array& probs, float top_p, int top_k) {
    int size = probs.shape(-1);
    bool limited = (top_k > 0 && top_k < size);
    if (top_p >= 1.0f && !limited) {
        return probs;
    }

    mx::array top = limited ? mx::topk(probs, top_k, -1) : probs;
    // Sort descending: -sort(-top)
    mx::array ordered = mx::negative(mx::sort(mx::negative(top), -1));

    mx::array inside = (top_p < 1.0f)
        ? mx::less(
              mx::subtract(mx::cumsum(ordered, -1), ordered),
              mx::multiply(mx::array(top_p, mx::float32), mx::sum(ordered, -1, true)))
        : mx::ones(ordered.shape(), mx::bool_);

    mx::array inside_f = mx::astype(inside, mx::float32);
    mx::array taken = mx::sum(inside_f, -1, true);
    mx::array inf_arr(std::numeric_limits<float>::infinity(), mx::float32);
    mx::array cutoff = mx::min(mx::where(inside, ordered, inf_arr), -1, true);
    mx::array strictly_above = mx::sum(mx::astype(mx::greater(ordered, cutoff), mx::float32), -1, true);
    mx::array budget = mx::subtract(taken, strictly_above);
    mx::array mass = mx::sum(mx::where(inside, ordered, mx::array(0.0f, mx::float32)), -1, true);

    mx::array tied = mx::equal(probs, cutoff);
    mx::array rank = mx::cumsum(mx::astype(tied, mx::float32), -1);
    mx::array keep = mx::logical_or(
        mx::greater(probs, cutoff),
        mx::logical_and(tied, mx::less_equal(rank, budget)));

    return mx::divide(
        mx::where(keep, probs, mx::array(0.0f, mx::float32)),
        mx::maximum(mass, mx::array(1e-12f, mx::float32)));
}

inline mx::array sample_from_probs(const mx::array& probs_1d, const mx::array& rng_key) {
    auto log_p = mx::log(mx::add(probs_1d, mx::array(1e-20f, mx::float32)));
    return mx::reshape(mx::random::categorical(log_p, -1, rng_key), {1});
}

// ---- Compiled Quantized Transformer & GDN Helpers --------------------------

namespace lm_compiled {

inline mx::array qmm_affine(
    const mx::array& x, const mx::array& w, const mx::array& s, const mx::array& b, int bits) {
    // 2D [S, K] input hits MLX's fastest aligned affine_qmm/qmv dispatch on Apple Silicon!
    if (x.ndim() == 3 && x.shape(0) == 1) {
        auto x2 = mx::reshape(x, {x.shape(1), x.shape(2)});
        auto y2 = mx::quantized_matmul(x2, w, s, b, true, 64, bits, "affine");
        return mx::reshape(y2, {1, x.shape(1), y2.shape(1)});
    }
    return mx::quantized_matmul(x, w, s, b, true, 64, bits, "affine");
}

inline mx::array qmm_affine_2d(
    const mx::array& x2, const mx::array& w, const mx::array& s, const mx::array& b, int bits) {
    return mx::quantized_matmul(x2, w, s, b, true, 64, bits, "affine");
}

inline mx::array rms_fp32_inline(const mx::array& x, const mx::array& w) {
    return mx::astype(mx::fast::rms_norm(mx::astype(x, mx::float32), w, 1e-6f), x.dtype());
}

// Complete Fused GDN + MLP layer for small decode/verify sequences (`S <= 16`)
// Uses fused Metal `conv4_prep` + `gdn_scan_small` (2.07x faster!) + `gated_rmsnorm_silu` + 2D QMMs!
template <int BITS, bool VERIFY>
inline std::vector<mx::array> run_gdn_mlp_small(const std::vector<mx::array>& inputs) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        // in: [0]x [1,S,2048], [1]c_state [1,3,6144], [2]ssm_state [1,16,128,128], [3]ln1,
        //     [4..6]qkvzba(w,s,b), [7]conv_w_4x [4,6144], [8]A_log, [9]dt_bias, [10]norm_w,
        //     [11..13]out(w,s,b), [14]ln2, [15..17]gu(w,s,b), [18..20]dn(w,s,b)
        const int S = in[0].shape(1);
        auto x2 = mx::reshape(in[0], {S, 2048});
        auto h_in = rms_fp32_inline(x2, in[3]);
        auto qkvzba = qmm_affine_2d(h_in, in[4], in[5], in[6], BITS); // [S, 8224]

        auto prep = metal_ops::fused_lm_gdn_conv4_prep(qkvzba, in[1], in[7], in[8], in[9], VERIFY);
        auto [gdu_y, ssm_out] = metal_ops::fused_lm_gdn_scan_small(
            prep[1], prep[2], prep[3], prep[4], prep[5], in[2]);
        auto gated = metal_ops::fused_lm_gated_rmsnorm_silu(gdu_y, in[10], qkvzba); // [S, 2048]
        auto attn_out = qmm_affine_2d(gated, in[11], in[12], in[13], BITS);

        auto h = mx::add(x2, attn_out);
        auto h_post = rms_fp32_inline(h, in[14]);
        auto gu = mx::split(qmm_affine_2d(h_post, in[15], in[16], in[17], BITS), 2, -1);
        auto act = mx::multiply(mx::multiply(gu[0], mx::sigmoid(gu[0])), gu[1]);
        auto h_out = mx::reshape(mx::add(h, qmm_affine_2d(act, in[18], in[19], in[20], BITS)), {1, S, 2048});

        if constexpr (VERIFY) {
            return {h_out, prep[0], prep[1], prep[2], prep[3], prep[4], prep[5], ssm_out};
        } else {
            return {h_out, prep[0], ssm_out};
        }
    }, false);
    return fn(inputs);
}

// Compiled Full-Attention pre-SDPA (2D QMMs, works for any S <= 16 and RoPE offset!)
template <int BITS>
inline std::vector<mx::array> run_full_pre(const std::vector<mx::array>& inputs) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        // in: [0]x [1,S,2048], [1]ln1, [2..4]qkv(w,s,b), [5]q_norm, [6]k_norm, [7]offset_arr
        const int S = in[0].shape(1);
        auto h_in = rms_fp32_inline(mx::reshape(in[0], {S, 2048}), in[1]);
        auto qkv = mx::split(qmm_affine_2d(h_in, in[2], in[3], in[4], BITS), mx::Shape{4096, 4608}, -1);
        auto q_out = mx::reshape(qkv[0], {1, S, 8, 512});
        auto qg = mx::split(q_out, 2, -1);
        auto q = mx::transpose(rms_fp32_inline(qg[0], in[5]), {0, 2, 1, 3});
        auto gate = mx::reshape(qg[1], {S, 2048});
        auto k = mx::transpose(rms_fp32_inline(mx::reshape(qkv[1], {1, S, 2, 256}), in[6]), {0, 2, 1, 3});
        auto v = mx::transpose(mx::reshape(qkv[2], {1, S, 2, 256}), {0, 2, 1, 3});
        q = mx::fast::rope(q, 64, false, 1e7f, 1.0f, in[7]);
        k = mx::fast::rope(k, 64, false, 1e7f, 1.0f, in[7]);
        return {q, k, v, gate};
    }, false);
    return fn(inputs);
}

// Compiled Full-Attention post-SDPA + MLP (takes 2D `[S, 2048]` attn directly!)
template <int BITS>
inline mx::array run_full_post_mlp_2d(const std::vector<mx::array>& inputs) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        // in: [0]x [1,S,2048], [1]attn_2d [S,2048], [2]gate_2d [S,2048], [3..5]o(w,s,b), [6]ln2, [7..9]gu, [10..12]dn
        const int S = in[0].shape(1);
        auto x2 = mx::reshape(in[0], {S, 2048});
        auto gated = mx::multiply(in[1], mx::sigmoid(in[2]));
        auto h = mx::add(x2, qmm_affine_2d(gated, in[3], in[4], in[5], BITS));
        auto h_post = rms_fp32_inline(h, in[6]);
        auto gu = mx::split(qmm_affine_2d(h_post, in[7], in[8], in[9], BITS), 2, -1);
        auto act = mx::multiply(mx::multiply(gu[0], mx::sigmoid(gu[0])), gu[1]);
        return {mx::reshape(mx::add(h, qmm_affine_2d(act, in[10], in[11], in[12], BITS)), {1, S, 2048})};
    }, false);
    return fn(inputs)[0];
}

// Compiled Drafter pre-SDPA (2D `[8, 2048]` fixed shape!)
template <int BITS>
inline std::vector<mx::array> run_drafter_pre_2d(const std::vector<mx::array>& inputs) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        // in: [0]h_2d [8,2048], [1]ln1, [2..4]qkv(w,s,b), [5]q_norm, [6]k_norm, [7]offset_arr
        auto h_in = rms_fp32_inline(in[0], in[1]);
        auto qkv = mx::split(qmm_affine_2d(h_in, in[2], in[3], in[4], BITS), mx::Shape{2048, 2560}, -1);
        auto q = mx::transpose(rms_fp32_inline(mx::reshape(qkv[0], {1, DRAFTER_BLOCK_SIZE, 8, 256}), in[5]), {0, 2, 1, 3});
        auto k = mx::transpose(rms_fp32_inline(mx::reshape(qkv[1], {1, DRAFTER_BLOCK_SIZE, 2, 256}), in[6]), {0, 2, 1, 3});
        auto v = mx::transpose(mx::reshape(qkv[2], {1, DRAFTER_BLOCK_SIZE, 2, 256}), {0, 2, 1, 3});
        q = mx::fast::rope(q, 256, false, 1e7f, 1.0f, in[7]);
        k = mx::fast::rope(k, 256, false, 1e7f, 1.0f, in[7]);
        return {q, k, v};
    }, false);
    return fn(inputs);
}

// Compiled Drafter post-SDPA + MLP (2D `[8, 2048]` direct from fused GQA SDPA — zero transpose!)
template <int BITS>
inline mx::array run_drafter_post_mlp_2d(const std::vector<mx::array>& inputs) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        // in: [0]h_2d [8,2048], [1]attn_2d [8,2048], [2..4]o(w,s,b), [5]ln2, [6..8]gu(w,s,b), [9..11]dn(w,s,b)
        auto h = mx::add(in[0], qmm_affine_2d(in[1], in[2], in[3], in[4], BITS));
        auto h_post = rms_fp32_inline(h, in[5]);
        auto gu = mx::split(qmm_affine_2d(h_post, in[6], in[7], in[8], BITS), 2, -1);
        auto act = mx::multiply(mx::multiply(gu[0], mx::sigmoid(gu[0])), gu[1]);
        return {mx::add(h, qmm_affine_2d(act, in[9], in[10], in[11], BITS))};
    }, false);
    return fn(inputs)[0];
}

// Compiled Fused 5-Layer Drafter update_context (`fc + hidden_norm + kv_proj_all[5120,2048] + 5x k_norm + 1x RoPE`)!
template <int BITS>
inline std::pair<mx::array, mx::array> run_drafter_ctx_all5(const std::vector<mx::array>& inputs) {
    static auto fn = mx::compile([](const std::vector<mx::array>& in) -> std::vector<mx::array> {
        // in: [0]taps_2d [S,10240], [1..3]fc(w,s,b), [4]hidden_norm,
        //     [5..7]kv_all(w,s,b), [8]k_norm_all_f32 [1,5,1,256], [9]offset_arr
        int S = in[0].shape(0);
        auto fused = rms_fp32_inline(qmm_affine_2d(in[0], in[1], in[2], in[3], BITS), in[4]); // [S, 2048]
        auto kv = mx::split(qmm_affine_2d(fused, in[5], in[6], in[7], BITS), 2, -1); // [S, 2560], [S, 2560]
        auto k_raw = mx::reshape(kv[0], {S, 5, 2, 256});
        auto k_normed = mx::astype(
            mx::multiply(mx::fast::rms_norm(mx::astype(k_raw, mx::float32), std::nullopt, 1e-6f), in[8]),
            in[0].dtype());
        auto k5 = mx::fast::rope(mx::transpose(k_normed, {1, 2, 0, 3}), 256, false, 1e7f, 1.0f, in[9]); // [5, 2, S, 256]
        auto v5 = mx::transpose(mx::reshape(kv[1], {S, 5, 2, 256}), {1, 2, 0, 3});                      // [5, 2, S, 256]
        return {k5, v5};
    }, false);
    auto r = fn(inputs);
    return {r[0], r[1]};
}

} // namespace lm_compiled

// ---- Target Qwen3.5 Physical Layers ----------------------------------------

struct LmGdnLayer {
    LinearWeight in_proj_qkvzba; // fused [qkv(6144); z(2048); b(16); a(16)] -> [8224, 2048]
    LinearWeight out_proj;
    mx::array conv1d_weight{0.0f}; // [6144, 4, 1] (for long prefill eager conv1d)
    mx::array conv_w_4x{0.0f};     // [4, 6144] tap-major coalesced (for fused decode/verify)
    mx::array dt_bias{0.0f};       // [16]
    mx::array A_log{0.0f};         // [16]
    mx::array norm_weight{0.0f};   // [128]

    mx::array forward_eager(const mx::array& x, LmLogicalCache& cache, bool speculative_verify) const {
        int B = x.shape(0);
        int S = x.shape(1);
        constexpr int H = 16;
        constexpr int D = 128;
        constexpr int key_dim = H * D; // 2048
        constexpr int conv_dim = 6144;

        auto parts_in = mx::split(in_proj_qkvzba.forward(x), mx::Shape{conv_dim, conv_dim + key_dim, conv_dim + key_dim + H}, -1);
        const auto& qkv = parts_in[0];
        auto z = mx::reshape(parts_in[1], {B, S, H, D});
        const auto& b = parts_in[2];
        const auto& a = parts_in[3];

        mx::array c_state = cache.conv_state.has_value()
            ? *cache.conv_state
            : mx::zeros({B, 3, conv_dim}, x.dtype());
        auto conv_input = mx::concatenate({c_state, qkv}, 1);

        mx::array conv_out = silu(mx::conv1d(conv_input, conv1d_weight, 1, 0, 1, conv_dim));

        auto parts = mx::split(conv_out, mx::Shape{key_dim, 2 * key_dim}, -1);
        auto q_raw = mx::reshape(parts[0], {B, S, H, D});
        auto k_raw = mx::reshape(parts[1], {B, S, H, D});
        auto v = mx::reshape(parts[2], {B, S, H, D});

        auto [q, k] = gdn_qk_norm_fused(q_raw, k_raw);
        auto beta = mx::sigmoid(b);
        auto g = compute_g_fused(A_log, a, dt_bias);

        auto res = mx::fast::gated_delta_update(q, k, v, g, beta, cache.ssm_state);

        if (speculative_verify) {
            cache.verify_conv_input = conv_input;
            cache.verify_q = q;
            cache.verify_k = k;
            cache.verify_v = v;
            cache.verify_g = g;
            cache.verify_beta = beta;
            cache.verify_full_ssm = res[1];
            cache.verify_width = S;
        } else {
            int total_c = conv_input.shape(1);
            cache.conv_state = mx::slice(conv_input, {0, total_c - 3, 0}, {B, total_c, conv_dim});
            cache.ssm_state = res[1];
        }

        auto out = rms_norm_gated_precise(res[0], norm_weight, z);
        return out_proj.forward(mx::reshape(out, {B, S, key_dim}));
    }
};

struct LmFullAttnLayer {
    LinearWeight qkv_proj; // fused [q_proj (4096); k_proj (512); v_proj (512)]
    LinearWeight o_proj;
    mx::array q_norm{0.0f};
    mx::array k_norm{0.0f};

    mx::array forward_eager(const mx::array& x, LmKVCache& cache) const {
        int B = x.shape(0);
        int L = x.shape(1);
        constexpr int n_head = 8;
        constexpr int n_kv = 2;
        constexpr int head_dim = 256;
        constexpr int q_total = n_head * head_dim * 2; // 4096
        constexpr int kv_dim = n_kv * head_dim;        // 512

        int prev_offset = cache.offset;
        auto qkv = mx::split(qkv_proj.forward(x), mx::Shape{q_total, q_total + kv_dim}, -1);
        auto q_out = mx::reshape(qkv[0], {B, L, n_head, head_dim * 2});
        auto qg = mx::split(q_out, 2, -1);
        auto q = qg[0];
        auto gate = mx::reshape(qg[1], {B, L, n_head * head_dim});

        auto k = mx::reshape(qkv[1], {B, L, n_kv, head_dim});
        auto v = mx::reshape(qkv[2], {B, L, n_kv, head_dim});

        q = mx::transpose(fp32_rms_norm(q, q_norm), {0, 2, 1, 3});
        k = mx::transpose(fp32_rms_norm(k, k_norm), {0, 2, 1, 3});
        v = mx::transpose(v, {0, 2, 1, 3});

        q = mx::fast::rope(q, 64, false, 1e7f, 1.0f, prev_offset);
        k = mx::fast::rope(k, 64, false, 1e7f, 1.0f, prev_offset);

        auto [k_all, v_all] = cache.update_and_fetch(k, v);
        mx::array out = mx::fast::scaled_dot_product_attention(
            q, k_all, v_all, 0.0625f, -1, L > 1 ? "causal" : "");
        out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {B, L, n_head * head_dim});
        return o_proj.forward(gated_out_fused(out, gate));
    }

    // Forward full-attention eager path reading unified `LmFullKVCacheN` at `fa_idx` (read-only!),
    // returning `{out [B, L, 2048], k_new [B, 2, L, 256], v_new [B, 2, L, 256]}` for single batched commit!
    std::tuple<mx::array, mx::array, mx::array> forward_eager_unified(
        const mx::array& x,
        const LmFullKVCacheN& kv_cache,
        int fa_idx) const {
        int B = x.shape(0);
        int L = x.shape(1);
        constexpr int n_head = 8;
        constexpr int n_kv = 2;
        constexpr int head_dim = 256;
        constexpr int q_total = n_head * head_dim * 2; // 4096
        constexpr int kv_dim = n_kv * head_dim;        // 512

        int prev_offset = kv_cache.offset;
        auto qkv = mx::split(qkv_proj.forward(x), mx::Shape{q_total, q_total + kv_dim}, -1);
        auto q_out = mx::reshape(qkv[0], {B, L, n_head, head_dim * 2});
        auto qg = mx::split(q_out, 2, -1);
        auto q = qg[0];
        auto gate = mx::reshape(qg[1], {B, L, n_head * head_dim});

        auto k = mx::reshape(qkv[1], {B, L, n_kv, head_dim});
        auto v = mx::reshape(qkv[2], {B, L, n_kv, head_dim});

        q = mx::transpose(fp32_rms_norm(q, q_norm), {0, 2, 1, 3});
        k = mx::transpose(fp32_rms_norm(k, k_norm), {0, 2, 1, 3});
        v = mx::transpose(v, {0, 2, 1, 3});

        q = mx::fast::rope(q, 64, false, 1e7f, 1.0f, prev_offset);
        k = mx::fast::rope(k, 64, false, 1e7f, 1.0f, prev_offset);

        mx::array k_all = k;
        mx::array v_all = v;
        if (prev_offset > 0 && kv_cache.keys.has_value()) {
            auto k_prev = mx::slice(*kv_cache.keys, {fa_idx, 0, 0, 0}, {fa_idx + 1, n_kv, prev_offset, head_dim});
            auto v_prev = mx::slice(*kv_cache.values, {fa_idx, 0, 0, 0}, {fa_idx + 1, n_kv, prev_offset, head_dim});
            k_all = mx::concatenate({k_prev, k}, 2);
            v_all = mx::concatenate({v_prev, v}, 2);
        }

        mx::array out = mx::fast::scaled_dot_product_attention(
            q, k_all, v_all, 0.0625f, -1, L > 1 ? "causal" : "");
        out = mx::reshape(mx::transpose(out, {0, 2, 1, 3}), {B, L, n_head * head_dim});
        return {o_proj.forward(gated_out_fused(out, gate)), k, v};
    }
};

struct LmPhysicalLayer {
    bool is_linear = false;
    mx::array input_layernorm{0.0f};
    mx::array post_attention_layernorm{0.0f};
    std::optional<LmGdnLayer> linear_attn;
    std::optional<LmFullAttnLayer> self_attn;
    LinearWeight gate_up_proj; // fused [gate_proj (6144); up_proj (6144)]
    LinearWeight down_proj;

    mx::array forward(
        const mx::array& x,
        LmLogicalCache& cache,
        bool speculative_verify,
        const mx::array& zero_conv_state,
        const mx::array& zero_ssm_state) const {
        int S = x.shape(1);
        if (is_linear) {
            const auto& gdn = *linear_attn;
            if (S <= 16 && gdn.in_proj_qkvzba.quantized && gdn.in_proj_qkvzba.biases.has_value() &&
                gdn.out_proj.quantized && gate_up_proj.quantized && down_proj.quantized &&
                gdn.in_proj_qkvzba.group_size == 64 &&
                (gdn.in_proj_qkvzba.bits == 4 || gdn.in_proj_qkvzba.bits == 8)) {
                const mx::array& c_st = cache.conv_state.has_value() ? *cache.conv_state : zero_conv_state;
                const mx::array& s_st = cache.ssm_state.has_value() ? *cache.ssm_state : zero_ssm_state;
                std::vector<mx::array> in = {
                    x, c_st, s_st, input_layernorm,
                    gdn.in_proj_qkvzba.weight, *gdn.in_proj_qkvzba.scales, *gdn.in_proj_qkvzba.biases,
                    gdn.conv_w_4x, gdn.A_log, gdn.dt_bias, gdn.norm_weight,
                    gdn.out_proj.weight, *gdn.out_proj.scales, *gdn.out_proj.biases,
                    post_attention_layernorm,
                    gate_up_proj.weight, *gate_up_proj.scales, *gate_up_proj.biases,
                    down_proj.weight, *down_proj.scales, *down_proj.biases,
                };
                int bits = gdn.in_proj_qkvzba.bits;
                std::vector<mx::array> res = (bits == 4)
                    ? (speculative_verify
                           ? lm_compiled::run_gdn_mlp_small<4, true>(in)
                           : lm_compiled::run_gdn_mlp_small<4, false>(in))
                    : (speculative_verify
                           ? lm_compiled::run_gdn_mlp_small<8, true>(in)
                           : lm_compiled::run_gdn_mlp_small<8, false>(in));
                if (speculative_verify) {
                    cache.verify_conv_input = res[1];
                    cache.verify_q = res[2];
                    cache.verify_k = res[3];
                    cache.verify_v = res[4];
                    cache.verify_g = res[5];
                    cache.verify_beta = res[6];
                    cache.verify_full_ssm = res[7];
                    cache.verify_width = S;
                } else {
                    cache.conv_state = res[1];
                    cache.ssm_state = res[2];
                }
                return res[0];
            }
            auto h_in = fp32_rms_norm(x, input_layernorm);
            auto r = gdn.forward_eager(h_in, cache, speculative_verify);
            auto h = mx::add(x, r);
            auto h_post = fp32_rms_norm(h, post_attention_layernorm);
            auto gu = mx::split(gate_up_proj.forward(h_post), 2, -1);
            return mx::add(h, down_proj.forward(swiglu_fused(gu[0], gu[1])));
        } else {
            const auto& fa = *self_attn;
            if (S <= 16 && fa.qkv_proj.quantized && fa.qkv_proj.biases.has_value() &&
                fa.o_proj.quantized && gate_up_proj.quantized && down_proj.quantized &&
                fa.qkv_proj.group_size == 64 &&
                (fa.qkv_proj.bits == 4 || fa.qkv_proj.bits == 8)) {
                int bits = fa.qkv_proj.bits;
                int prev_off = cache.kv.offset;
                mx::array off_arr(prev_off, mx::int32);
                std::vector<mx::array> pre_in = {
                    x, input_layernorm,
                    fa.qkv_proj.weight, *fa.qkv_proj.scales, *fa.qkv_proj.biases,
                    fa.q_norm, fa.k_norm, off_arr,
                };
                auto pre = (bits == 4)
                    ? lm_compiled::run_full_pre<4>(pre_in)
                    : lm_compiled::run_full_pre<8>(pre_in);
                mx::array attn_2d{0.0f};
                if (S > 1 && prev_off > 0 && cache.kv.keys.has_value()) {
                    // Read-only Split-K causal GQA SDPA outputs `[S, 2048]` directly & runs before KV donation!
                    attn_2d = metal_ops::fused_gqa_sdpa_d256_with_block(
                        pre[0], *cache.kv.keys, *cache.kv.values, pre[1], pre[2], 0, prev_off, /*is_causal=*/1);
                    (void)cache.kv.update_and_fetch(pre[1], pre[2]);
                } else {
                    auto [k_all, v_all] = cache.kv.update_and_fetch(pre[1], pre[2]);
                    mx::array attn = mx::fast::scaled_dot_product_attention(
                        pre[0], k_all, v_all, 0.0625f, -1, S > 1 ? "causal" : "");
                    attn_2d = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {S, 2048});
                }
                std::vector<mx::array> post_in = {
                    x, attn_2d, pre[3],
                    fa.o_proj.weight, *fa.o_proj.scales, *fa.o_proj.biases,
                    post_attention_layernorm,
                    gate_up_proj.weight, *gate_up_proj.scales, *gate_up_proj.biases,
                    down_proj.weight, *down_proj.scales, *down_proj.biases,
                };
                return (bits == 4)
                    ? lm_compiled::run_full_post_mlp_2d<4>(post_in)
                    : lm_compiled::run_full_post_mlp_2d<8>(post_in);
            }
            auto h_in = fp32_rms_norm(x, input_layernorm);
            auto r = fa.forward_eager(h_in, cache.kv);
            auto h = mx::add(x, r);
            auto h_post = fp32_rms_norm(h, post_attention_layernorm);
            auto gu = mx::split(gate_up_proj.forward(h_post), 2, -1);
            return mx::add(h, down_proj.forward(swiglu_fused(gu[0], gu[1])));
        }
    }

    // Full-Attention layer step reading unified `LmFullKVCacheN` (read-only!) and returning `{h_out, k_new, v_new}`!
    std::tuple<mx::array, mx::array, mx::array> forward_full_unified(
        const mx::array& x,
        const LmFullKVCacheN& kv_cache,
        int fa_idx) const {
        const auto& fa = *self_attn;
        int S = x.shape(1);
        int prev_off = kv_cache.offset;
        if (S <= 16 && prev_off > 0 && kv_cache.keys.has_value() &&
            fa.qkv_proj.quantized && fa.qkv_proj.biases.has_value() &&
            fa.o_proj.quantized && gate_up_proj.quantized && down_proj.quantized &&
            fa.qkv_proj.group_size == 64 &&
            (fa.qkv_proj.bits == 4 || fa.qkv_proj.bits == 8)) {
            int bits = fa.qkv_proj.bits;
            mx::array off_arr(prev_off, mx::int32);
            std::vector<mx::array> pre_in = {
                x, input_layernorm,
                fa.qkv_proj.weight, *fa.qkv_proj.scales, *fa.qkv_proj.biases,
                fa.q_norm, fa.k_norm, off_arr,
            };
            auto pre = (bits == 4)
                ? lm_compiled::run_full_pre<4>(pre_in)
                : lm_compiled::run_full_pre<8>(pre_in);
            auto attn_2d = metal_ops::fused_gqa_sdpa_d256_with_block(
                pre[0], *kv_cache.keys, *kv_cache.values, pre[1], pre[2],
                fa_idx, prev_off, /*is_causal=*/1);
            std::vector<mx::array> post_in = {
                x, attn_2d, pre[3],
                fa.o_proj.weight, *fa.o_proj.scales, *fa.o_proj.biases,
                post_attention_layernorm,
                gate_up_proj.weight, *gate_up_proj.scales, *gate_up_proj.biases,
                down_proj.weight, *down_proj.scales, *down_proj.biases,
            };
            mx::array h_out = (bits == 4)
                ? lm_compiled::run_full_post_mlp_2d<4>(post_in)
                : lm_compiled::run_full_post_mlp_2d<8>(post_in);
            return {std::move(h_out), std::move(pre[1]), std::move(pre[2])};
        }
        auto h_in = fp32_rms_norm(x, input_layernorm);
        auto [r, k_new, v_new] = fa.forward_eager_unified(h_in, kv_cache, fa_idx);
        auto h = mx::add(x, r);
        auto h_post = fp32_rms_norm(h, post_attention_layernorm);
        auto gu = mx::split(gate_up_proj.forward(h_post), 2, -1);
        return {mx::add(h, down_proj.forward(swiglu_fused(gu[0], gu[1]))), std::move(k_new), std::move(v_new)};
    }
};

// ---- DSpark 5-Layer Compiled Drafter ---------------------------------------

struct DrafterLayer {
    mx::array input_layernorm{0.0f};
    mx::array post_attention_layernorm{0.0f};
    LinearWeight qkv_proj;     // fused [q_proj (2048); k_proj (512); v_proj (512)] for draft_block
    LinearWeight o_proj;
    mx::array q_norm{0.0f};
    mx::array k_norm{0.0f};
    LinearWeight gate_up_proj; // fused [gate_proj (6144); up_proj (6144)]
    LinearWeight down_proj;
};

struct DSparkDrafterModel {
    QuantizedEmbedding embed_tokens;
    LinearWeight fc; // [2048, 10240]
    mx::array hidden_norm{0.0f};
    LinearWeight kv_proj_all;       // fused across ALL 5 layers: [k0..k4(2560); v0..v4(2560)] -> [5120, 2048]
    mx::array k_norm_all_f32{0.0f}; // [1, 5, 1, 256] FP32
    std::vector<DrafterLayer> layers; // 5 layers
    mx::array norm{0.0f};

    // Stage-sliced heads (0=plan, 1=abc, 2=music)
    LinearWeight head_plan;
    LinearWeight head_abc;
    LinearWeight head_music;

    QuantizedEmbedding markov_w1; // [280845, 256] BF16
    LinearWeight markov_w2_plan;
    LinearWeight markov_w2_abc;
    LinearWeight markov_w2_music;

    void update_context(
        const mx::array& taps_cat,
        int ctx_offset,
        DrafterCtxCache5& ctx_cache) const {
        int S_ctx = taps_cat.shape(1);
        auto taps_2d = mx::reshape(taps_cat, {S_ctx, 10240});
        if (S_ctx <= 16 && fc.quantized && fc.biases.has_value() &&
            kv_proj_all.quantized && kv_proj_all.biases.has_value() &&
            fc.group_size == 64 && kv_proj_all.group_size == 64 &&
            fc.bits == kv_proj_all.bits && (fc.bits == 4 || fc.bits == 8)) {
            mx::array off_arr(ctx_offset, mx::int32);
            std::vector<mx::array> in = {
                taps_2d, fc.weight, *fc.scales, *fc.biases, hidden_norm,
                kv_proj_all.weight, *kv_proj_all.scales, *kv_proj_all.biases,
                k_norm_all_f32, off_arr,
            };
            auto [k5, v5] = (fc.bits == 4)
                ? lm_compiled::run_drafter_ctx_all5<4>(in)
                : lm_compiled::run_drafter_ctx_all5<8>(in);
            ctx_cache.append_committed(k5, v5);
        } else {
            auto fused = fp32_rms_norm(fc.forward(taps_2d), hidden_norm);
            auto kv = mx::split(kv_proj_all.forward(fused), 2, -1);
            auto k_raw = mx::reshape(kv[0], {S_ctx, 5, 2, 256});
            auto k_normed = mx::astype(
                mx::multiply(mx::fast::rms_norm(mx::astype(k_raw, mx::float32), std::nullopt, 1e-6f), k_norm_all_f32),
                taps_2d.dtype());
            auto k5 = mx::fast::rope(mx::transpose(k_normed, {1, 2, 0, 3}), 256, false, 1e7f, 1.0f, ctx_offset);
            auto v5 = mx::transpose(mx::reshape(kv[1], {S_ctx, 5, 2, 256}), {1, 2, 0, 3});
            ctx_cache.append_committed(k5, v5);
        }
    }

    mx::array forward_block_hidden(
        int32_t pending_token_id,
        int n_cached,
        const DrafterCtxCache5& ctx_cache) const {
        int32_t blk[DRAFTER_BLOCK_SIZE] = {
            pending_token_id,
            DRAFTER_MASK_TOKEN_ID,
            DRAFTER_MASK_TOKEN_ID,
            DRAFTER_MASK_TOKEN_ID,
            DRAFTER_MASK_TOKEN_ID,
            DRAFTER_MASK_TOKEN_ID,
            DRAFTER_MASK_TOKEN_ID,
            DRAFTER_MASK_TOKEN_ID,
        };
        mx::array block_ids(blk, {DRAFTER_BLOCK_SIZE}, mx::int32);
        mx::array h_2d = embed_tokens.lookup(block_ids); // [8, 2048] 2D!
        mx::array off_arr(n_cached, mx::int32);

        for (size_t l = 0; l < layers.size(); ++l) {
            const auto& lyr = layers[l];
            if (lyr.qkv_proj.quantized && lyr.qkv_proj.biases.has_value() &&
                lyr.o_proj.quantized && lyr.gate_up_proj.quantized && lyr.down_proj.quantized &&
                lyr.qkv_proj.group_size == 64 && ctx_cache.keys.has_value() &&
                (lyr.qkv_proj.bits == 4 || lyr.qkv_proj.bits == 8)) {
                int bits = lyr.qkv_proj.bits;
                std::vector<mx::array> pre_in = {
                    h_2d, lyr.input_layernorm,
                    lyr.qkv_proj.weight, *lyr.qkv_proj.scales, *lyr.qkv_proj.biases,
                    lyr.q_norm, lyr.k_norm, off_arr,
                };
                auto pre = (bits == 4)
                    ? lm_compiled::run_drafter_pre_2d<4>(pre_in)
                    : lm_compiled::run_drafter_pre_2d<8>(pre_in);
                // Read-only fused Split-K GQA FlashAttention over ctx_cache[l] + block -> [8, 2048] directly!
                auto attn_2d = metal_ops::fused_gqa_sdpa_d256_with_block(
                    pre[0], *ctx_cache.keys, *ctx_cache.values, pre[1], pre[2],
                    static_cast<int>(l), n_cached, /*is_causal=*/0);
                std::vector<mx::array> post_in = {
                    h_2d, attn_2d,
                    lyr.o_proj.weight, *lyr.o_proj.scales, *lyr.o_proj.biases,
                    lyr.post_attention_layernorm,
                    lyr.gate_up_proj.weight, *lyr.gate_up_proj.scales, *lyr.gate_up_proj.biases,
                    lyr.down_proj.weight, *lyr.down_proj.scales, *lyr.down_proj.biases,
                };
                h_2d = (bits == 4)
                    ? lm_compiled::run_drafter_post_mlp_2d<4>(post_in)
                    : lm_compiled::run_drafter_post_mlp_2d<8>(post_in);
            } else {
                auto h_in = fp32_rms_norm(h_2d, lyr.input_layernorm);
                auto qkv = mx::split(lyr.qkv_proj.forward(h_in), mx::Shape{2048, 2560}, -1);
                auto q = mx::transpose(fp32_rms_norm(mx::reshape(qkv[0], {1, DRAFTER_BLOCK_SIZE, 8, 256}), lyr.q_norm), {0, 2, 1, 3});
                auto k_blk = mx::transpose(fp32_rms_norm(mx::reshape(qkv[1], {1, DRAFTER_BLOCK_SIZE, 2, 256}), lyr.k_norm), {0, 2, 1, 3});
                auto v_blk = mx::transpose(mx::reshape(qkv[2], {1, DRAFTER_BLOCK_SIZE, 2, 256}), {0, 2, 1, 3});
                q = mx::fast::rope(q, 256, false, 1e7f, 1.0f, n_cached);
                k_blk = mx::fast::rope(k_blk, 256, false, 1e7f, 1.0f, n_cached);
                auto attn_2d = metal_ops::fused_gqa_sdpa_d256_with_block(
                    q, *ctx_cache.keys, *ctx_cache.values, k_blk, v_blk,
                    static_cast<int>(l), n_cached, /*is_causal=*/0);
                h_2d = mx::add(h_2d, lyr.o_proj.forward(attn_2d));
                auto h_post = fp32_rms_norm(h_2d, lyr.post_attention_layernorm);
                auto gu = mx::split(lyr.gate_up_proj.forward(h_post), 2, -1);
                h_2d = mx::add(h_2d, lyr.down_proj.forward(swiglu_fused(gu[0], gu[1])));
            }
        }
        return fp32_rms_norm(h_2d, norm); // [8, 2048] 2D!
    }
};

// ---- Complete Looped Qwen3.5 + DSpark Engine -------------------------------

class AceLoopedLmEngine {
public:
    AceLoopedLmEngine(const AceLoopedLmEngine&) = delete;
    AceLoopedLmEngine& operator=(const AceLoopedLmEngine&) = delete;
    AceLoopedLmEngine(AceLoopedLmEngine&&) = delete;
    AceLoopedLmEngine& operator=(AceLoopedLmEngine&&) = delete;

    AceLoopedLmEngine(
        const fs::path& flash_dir,
        int weight_bits,
        int loop_depth,
        int drafter_bits = 8,
        int drafter_head_bits = 8)
        : loop_depth_(std::clamp(loop_depth, 1, 3)) {
        zero_conv_state_ = mx::zeros({1, 3, 6144}, mx::bfloat16);
        zero_ssm_state_ = mx::zeros({1, 16, 128, 128}, mx::float32);
        zero_int_1d_ = mx::zeros({1}, mx::int32);
        mx::eval(std::vector<mx::array>{zero_conv_state_, zero_ssm_state_, zero_int_1d_});
        load_music_vocab_tables();
        load_target_lm(flash_dir / "lm", weight_bits);
        fs::path drafter_dir = flash_dir / "drafter";
        if (fs::is_directory(drafter_dir) && fs::is_regular_file(drafter_dir / "model.safetensors")) {
            load_drafter(drafter_dir, drafter_bits, drafter_head_bits);
        }
        init_compiled_graphs();
        init_session_caches();
    }

    void begin_session(const int32_t* prompt_ids, size_t num_prompt_ids) {
        if (num_prompt_ids < 2) {
            throw std::runtime_error("LM begin_session requires at least 2 prompt tokens");
        }
        reset_session_state();

        // Prefill prompt_ids[0 .. num_prompt_ids - 1] in chunks of 512, keeping final token as `pending_`
        size_t prefill_len = num_prompt_ids - 1;
        constexpr size_t CHUNK = 512;
        for (size_t off = 0; off < prefill_len; off += CHUNK) {
            size_t take = std::min(CHUNK, prefill_len - off);
            mx::array ids(prompt_ids + off, {1, static_cast<int>(take)}, mx::int32);
            auto [_, taps] = forward_target(ids, /*speculative_verify=*/false, /*score_head=*/std::nullopt);
            if (drafter_.has_value()) {
                drafter_->update_context(taps, n_cached_, drafter_cache_);
            }
            n_cached_ += static_cast<int>(take);
            eval_all_caches();
        }
        pending_token_ = prompt_ids[num_prompt_ids - 1];
        has_active_session_ = true;
    }

    void append_tokens(const int32_t* token_ids, size_t num_tokens, bool record_in_stage_history, int32_t stage) {
        if (!has_active_session_) {
            throw std::runtime_error("LM append_tokens called before begin_session");
        }
        if (num_tokens == 0) return;

        // Forward `[pending_, token_ids[0 .. num_tokens - 1)]` (num_tokens items), new pending = token_ids.back()
        std::vector<int32_t> to_forward;
        to_forward.reserve(num_tokens);
        to_forward.push_back(pending_token_);
        for (size_t i = 0; i + 1 < num_tokens; ++i) {
            to_forward.push_back(token_ids[i]);
        }

        constexpr size_t CHUNK = 512;
        for (size_t off = 0; off < to_forward.size(); off += CHUNK) {
            size_t take = std::min(CHUNK, to_forward.size() - off);
            mx::array ids(to_forward.data() + off, {1, static_cast<int>(take)}, mx::int32);
            auto [_, taps] = forward_target(ids, /*speculative_verify=*/false, /*score_head=*/std::nullopt);
            if (drafter_.has_value()) {
                drafter_->update_context(taps, n_cached_, drafter_cache_);
            }
            n_cached_ += static_cast<int>(take);
            eval_all_caches();
        }
        pending_token_ = token_ids[num_tokens - 1];

        if (record_in_stage_history) {
            for (size_t i = 0; i < num_tokens; ++i) {
                int32_t st_idx = target_id_to_stage_index(stage, token_ids[i]);
                if (st_idx >= 0) stage_history_.push_back(st_idx);
            }
        }
    }

    void sample_stage(
        const AceLmSampleParams& params,
        AceCancelCallback cancel_cb,
        void* cancel_user_data,
        AceLmSampleResult& out_res) {
        if (!has_active_session_) {
            throw std::runtime_error("LM sample_stage called before begin_session");
        }
        auto t0 = std::chrono::steady_clock::now();
        if (params.reset_stage_history) {
            stage_history_.clear();
        }

        const int32_t stage = params.stage;
        const int max_new = std::max(0, params.max_new_tokens);
        const float temp = std::max(params.temperature, 1e-4f);
        const int top_k = params.top_k;
        const float top_p = params.top_p;
        const float penalty = params.repetition_penalty;
        const int window = params.repetition_window;
        int cap = params.draft_cap;
        if (cap <= 0) {
            // Interleaved 3-trial sweep: cap=5 maximizes Music tok/s (cap=7 for Plan/ABC), 100% lossless!
            cap = (stage == ACE_LM_STAGE_MUSIC) ? 5 : 7;
        }
        cap = std::clamp(cap, 1, 7);

        std::unordered_set<int32_t> stop_set;
        for (size_t i = 0; i < params.num_stop_token_ids; ++i) {
            stop_set.insert(params.stop_token_ids[i]);
        }

        mx::random::KeySequence rng(params.seed);
        std::vector<int32_t> emitted;
        emitted.reserve(std::min(max_new, 4096));

        size_t rounds = 0;
        size_t total_drafted = 0;
        size_t total_accepted = 0;
        bool hit_stop = false;
        int32_t hit_stop_id = -1;

        float stage_fmeta_vals[3] = {1.0f / temp, top_p, penalty};
        mx::array stage_fmeta_arr(stage_fmeta_vals, {3}, mx::float32);
        mx::array verify_u_dummy = mx::zeros({1 + cap}, mx::float32);
        mx::eval(std::vector<mx::array>{stage_fmeta_arr, verify_u_dummy});

        while (static_cast<int>(emitted.size()) < max_new) {
            if (cancel_cb && cancel_cb(cancel_user_data) != 0) {
                throw std::runtime_error("Generation cancelled");
            }
            if (n_cached_ + cap + 2 >= LOOP_MAX_CONTEXT) {
                break;
            }
            rounds++;

            const bool use_sparse = (top_k >= 1 && top_k <= 256);

            if (!drafter_.has_value()) {
                // Fallback single-token AR step if drafter weights are absent
                mx::array id_arr(&pending_token_, {1, 1}, mx::int32);
                auto [logits_opt, _] = forward_target(id_arr, /*speculative_verify=*/false, stage);
                auto logits_2d = mx::reshape(*logits_opt, {1, target_head_vocab(stage)});
                mx::array choice_arr{0};
                if (use_sparse) {
                    mx::array u_arr = mx::random::uniform({1}, mx::float32, rng.next());
                    auto [s_ids, s_probs, ch] = metal_ops::fused_sparse_topk_sample(
                        logits_2d, std::nullopt, stage_history_, std::nullopt, 0,
                        1.0f / temp, top_k, top_p, penalty, window, 0, u_arr);
                    (void)s_ids; (void)s_probs;
                    choice_arr = ch;
                } else {
                    auto pen_logits = metal_ops::fused_penalize_rows_device(
                        logits_2d, stage_history_, std::nullopt, 0, penalty, window, 0);
                    auto probs = truncate_probs_exact(
                        mx::softmax(mx::multiply(pen_logits, mx::array(1.0f / temp, mx::float32)), -1, true),
                        top_p, top_k);
                    choice_arr = sample_from_probs(mx::squeeze(probs, 0), rng.next());
                }
                auto next_id_arr = stage_indices_to_target_ids_gpu(stage, choice_arr);
                mx::eval(std::vector<mx::array>{choice_arr, next_id_arr});

                int32_t choice = choice_arr.item<int32_t>();
                int32_t tok_id = next_id_arr.item<int32_t>();
                n_cached_ += 1;
                pending_token_ = tok_id;
                if (window > 0 && penalty != 1.0f) {
                    stage_history_.push_back(choice);
                    if (static_cast<int>(stage_history_.size()) > window) {
                        stage_history_.erase(stage_history_.begin(), stage_history_.end() - window);
                    }
                }
                emitted.push_back(tok_id);
                if (stop_set.count(tok_id)) {
                    hit_stop = true;
                    hit_stop_id = tok_id;
                    break;
                }
                continue;
            }

            // ---- Single-Submission Speculative Round (1-call Drafter5L + 1-call Target32L + Leviathan/Chen Accept) ----
            const int V_stage = target_head_vocab(stage);
            const LinearWeight& draft_head = get_drafter_head(stage);
            const LinearWeight& draft_markov_w2 = get_drafter_markov_w2(stage);

            // 1. Parallel 8-slot Drafter backbone (1-call compiled 5-layer graph + fused read-only GQA SDPA!)
            mx::array blk_hidden = run_drafter_block_hidden(pending_token_, n_cached_);
            mx::array head_hidden = mx::slice(blk_hidden, {0, 0}, {cap, 2048}); // zero-copy [cap, 2048]
            mx::array base_logits = draft_head.forward(head_hidden);            // [cap, V_stage]

            mx::array draft_choices{0};
            mx::array draft_targets{0};
            mx::array n_acc_arr{0};
            mx::array repl_choice_arr{0};
            mx::array repl_target_arr{0};
            mx::array v_taps{0.0f};

            if (use_sparse) {
                // Fast zero-alloc sparse radix Top-K/Top-P + Bloom penalty + single-TG Spec Accept!
                mx::array u_draft = mx::random::uniform({cap}, mx::float32, rng.next());
                std::vector<mx::array> draft_choices_vec;
                std::vector<mx::array> draft_target_vec;
                std::vector<mx::array> q_ids_vec;
                std::vector<mx::array> q_probs_vec;
                draft_choices_vec.reserve(cap);
                draft_target_vec.reserve(cap);
                q_ids_vec.reserve(cap);
                q_probs_vec.reserve(cap);

                const bool use_fused_mq8 =
                    draft_markov_w2.quantized && draft_markov_w2.bits == 8 &&
                    draft_markov_w2.group_size == 64 && draft_markov_w2.biases.has_value() &&
                    !drafter_->markov_w1.quantized;
                const int is_music_flag = (stage == ACE_LM_STAGE_MUSIC) ? 1 : 0;

                const bool do_pen = (penalty != 1.0f && window > 0);
                const int hist_take = do_pen ? std::min(window, static_cast<int>(stage_history_.size())) : 0;
                // Upload stage_history_ window ONCE per round (reused across all cap draft steps + target verify!)
                mx::array hist_arr = (do_pen && hist_take > 0)
                    ? mx::array(stage_history_.data() + (stage_history_.size() - hist_take), {hist_take}, mx::int32)
                    : zero_int_1d_;

                mx::array prev_target(&pending_token_, {1}, mx::int32);
                for (int i = 0; i < cap; ++i) {
                    mx::array u_i = mx::slice(u_draft, {i}, {i + 1});
                    mx::array draft_so_far = (do_pen && !draft_choices_vec.empty())
                        ? (draft_choices_vec.size() == 1
                              ? draft_choices_vec[0]
                              : mx::concatenate(draft_choices_vec, 0))
                        : zero_int_1d_;
                    int drafted_cnt = do_pen ? i : 0;

                    if (use_fused_mq8) {
                        auto [q_ids_i, q_probs_i, choice_i, target_i] = metal_ops::fused_markov_q8_topk_sample_device(
                            base_logits, i, prev_target, drafter_->markov_w1.weight,
                            draft_markov_w2.weight, *draft_markov_w2.scales, *draft_markov_w2.biases,
                            hist_arr, hist_take, draft_so_far, drafted_cnt,
                            1.0f / temp, top_k, top_p, penalty, window, is_music_flag, u_i, stage_fmeta_arr);
                        q_ids_vec.push_back(std::move(q_ids_i));
                        q_probs_vec.push_back(std::move(q_probs_i));
                        draft_choices_vec.push_back(std::move(choice_i));
                        draft_target_vec.push_back(target_i);
                        prev_target = std::move(target_i);
                    } else {
                        mx::array row_base = mx::slice(base_logits, {i, 0}, {i + 1, V_stage}); // [1, V_stage]
                        mx::array m_hidden = drafter_->markov_w1.lookup(prev_target);          // [1, 256]
                        mx::array m_bias = mx::squeeze(draft_markov_w2.forward(m_hidden), 0);  // [V_stage]
                        auto [q_ids_i, q_probs_i, choice_i] = metal_ops::fused_sparse_topk_sample_device(
                            row_base, m_bias, hist_arr, hist_take, draft_so_far, drafted_cnt,
                            1.0f / temp, top_k, top_p, penalty, window, i, u_i, stage_fmeta_arr);
                        mx::array target_i = stage_indices_to_target_ids_gpu(stage, choice_i);
                        q_ids_vec.push_back(std::move(q_ids_i));
                        q_probs_vec.push_back(std::move(q_probs_i));
                        draft_choices_vec.push_back(std::move(choice_i));
                        draft_target_vec.push_back(target_i);
                        prev_target = std::move(target_i);
                    }
                }

                draft_choices = (cap == 1) ? draft_choices_vec[0] : mx::concatenate(draft_choices_vec, 0);
                draft_targets = (cap == 1) ? draft_target_vec[0] : mx::concatenate(draft_target_vec, 0);
                mx::array q_ids = (cap == 1) ? q_ids_vec[0] : mx::concatenate(q_ids_vec, 0);       // [cap, K]
                mx::array q_probs = (cap == 1) ? q_probs_vec[0] : mx::concatenate(q_probs_vec, 0); // [cap, K]

                mx::array pending_arr(&pending_token_, {1}, mx::int32);
                mx::array verify_ids = mx::reshape(mx::concatenate({pending_arr, draft_targets}, 0), {1, 1 + cap});
                // Kick off previous-round commit_verify + drafter + markov_q8_topk on GPU immediately
                // while CPU builds the 32-layer target_verify graph!
                mx::async_eval(std::vector<mx::array>{verify_ids, q_ids, q_probs});
                auto [v_logits_opt, vt] = forward_target(verify_ids, /*speculative_verify=*/true, stage);
                v_taps = std::move(vt);
                mx::array v_logits = mx::squeeze(*v_logits_opt, 0); // [1 + cap, V_stage]

                auto [p_ids, p_probs, _unused_ch] = metal_ops::fused_sparse_topk_sample_device(
                    v_logits, std::nullopt, hist_arr, hist_take,
                    do_pen ? draft_choices : zero_int_1d_, do_pen ? cap : 0,
                    1.0f / temp, top_k, top_p, penalty, window, 0, verify_u_dummy, stage_fmeta_arr);
                (void)_unused_ch;

                mx::array u_acc = mx::random::uniform({cap}, mx::float32, rng.next());
                mx::array u_repl = mx::random::uniform({1}, mx::float32, rng.next());
                auto [na, rc] = metal_ops::fused_sparse_spec_accept(
                    p_ids, p_probs, q_ids, q_probs, draft_choices, u_acc, u_repl);
                n_acc_arr = std::move(na);
                repl_choice_arr = std::move(rc);
                repl_target_arr = stage_indices_to_target_ids_gpu(stage, repl_choice_arr);
            } else {
                // Exact full-vocab fallback for top_k <= 0 or top_k > 256
                std::vector<mx::array> draft_choices_vec;
                std::vector<mx::array> draft_target_vec;
                std::vector<mx::array> q_rows;
                draft_choices_vec.reserve(cap);
                draft_target_vec.reserve(cap);
                q_rows.reserve(cap);

                mx::array prev_target(&pending_token_, {1}, mx::int32);
                for (int i = 0; i < cap; ++i) {
                    mx::array row_base = mx::slice(base_logits, {i, 0}, {i + 1, V_stage});
                    mx::array m_hidden = drafter_->markov_w1.lookup(prev_target);
                    mx::array m_bias = draft_markov_w2.forward(m_hidden);
                    mx::array logits_i = mx::add(row_base, m_bias);

                    if (penalty != 1.0f && window > 0) {
                        std::optional<mx::array> so_far = draft_choices_vec.empty()
                            ? std::nullopt
                            : std::make_optional(
                                  draft_choices_vec.size() == 1
                                      ? draft_choices_vec[0]
                                      : mx::concatenate(draft_choices_vec, 0));
                        logits_i = metal_ops::fused_penalize_rows_device(
                            logits_i, stage_history_, so_far, i, penalty, window, i);
                    } else {
                        logits_i = mx::astype(logits_i, mx::float32);
                    }

                    mx::array q_i = truncate_probs_exact(
                        mx::softmax(mx::multiply(logits_i, mx::array(1.0f / temp, mx::float32)), -1, true),
                        top_p, top_k);
                    mx::array q_1d = mx::squeeze(q_i, 0);
                    mx::array choice_i = sample_from_probs(q_1d, rng.next());
                    mx::array target_i = stage_indices_to_target_ids_gpu(stage, choice_i);

                    draft_choices_vec.push_back(choice_i);
                    draft_target_vec.push_back(target_i);
                    q_rows.push_back(q_1d);
                    prev_target = target_i;
                }

                draft_choices = (cap == 1) ? draft_choices_vec[0] : mx::concatenate(draft_choices_vec, 0);
                draft_targets = (cap == 1) ? draft_target_vec[0] : mx::concatenate(draft_target_vec, 0);
                mx::array q_probs = mx::stack(q_rows, 0);

                mx::array pending_arr(&pending_token_, {1}, mx::int32);
                mx::array verify_ids = mx::reshape(mx::concatenate({pending_arr, draft_targets}, 0), {1, 1 + cap});
                mx::async_eval(std::vector<mx::array>{verify_ids, q_probs});
                auto [v_logits_opt, vt] = forward_target(verify_ids, /*speculative_verify=*/true, stage);
                v_taps = std::move(vt);
                mx::array v_logits = mx::squeeze(*v_logits_opt, 0);

                mx::array v_pen = metal_ops::fused_penalize_rows_device(
                    v_logits, stage_history_, draft_choices, cap, penalty, window, 0);
                mx::array p_probs = truncate_probs_exact(
                    mx::softmax(mx::multiply(v_pen, mx::array(1.0f / temp, mx::float32)), -1, true),
                    top_p, top_k);

                mx::array p_draft = mx::slice(p_probs, {0, 0}, {cap, V_stage});
                mx::array idx_col = mx::expand_dims(draft_choices, -1);
                mx::array p_sel = mx::squeeze(mx::take_along_axis(p_draft, idx_col, -1), -1);
                mx::array q_sel = mx::squeeze(mx::take_along_axis(q_probs, idx_col, -1), -1);

                mx::array ratios = mx::minimum(
                    mx::array(1.0f, mx::float32),
                    mx::divide(p_sel, mx::maximum(q_sel, mx::array(1e-9f, mx::float32))));
                mx::array u_rand = mx::random::uniform({cap}, mx::float32, rng.next());
                mx::array accepted_mask = mx::astype(mx::less(u_rand, ratios), mx::int32);
                mx::array prefix_ok = mx::cumprod(accepted_mask, 0);
                n_acc_arr = mx::sum(prefix_ok);

                mx::array n_acc_1d = mx::reshape(n_acc_arr, {1});
                mx::array p_at_n = mx::squeeze(mx::take(p_probs, n_acc_1d, 0), 0);
                mx::array q_idx_1d = mx::minimum(n_acc_1d, mx::array(cap - 1, mx::int32));
                mx::array q_at_n = mx::squeeze(mx::take(q_probs, q_idx_1d, 0), 0);
                mx::array resid = mx::maximum(mx::subtract(p_at_n, q_at_n), mx::array(0.0f, mx::float32));
                mx::array resid_norm = mx::divide(resid, mx::maximum(mx::sum(resid), mx::array(1e-9f, mx::float32)));
                mx::array all_accepted = mx::equal(n_acc_arr, mx::array(cap, mx::int32));
                mx::array repl_dist = mx::where(all_accepted, p_at_n, resid_norm);

                repl_choice_arr = sample_from_probs(repl_dist, rng.next());
                repl_target_arr = stage_indices_to_target_ids_gpu(stage, repl_choice_arr);
            }

            // Single GPU-to-CPU sync for the entire speculative round! (`v_taps` stays GPU-async)
            mx::eval(std::vector<mx::array>{
                n_acc_arr, draft_choices, draft_targets, repl_choice_arr, repl_target_arr});

            int n_acc = n_acc_arr.item<int32_t>();
            total_drafted += static_cast<size_t>(cap);
            total_accepted += static_cast<size_t>(n_acc);
            int32_t repl_choice = repl_choice_arr.item<int32_t>();
            int32_t repl_target = repl_target_arr.item<int32_t>();

            const int32_t* d_choices_ptr = draft_choices.data<int32_t>();
            const int32_t* d_targets_ptr = draft_targets.data<int32_t>();

            // Build candidate committed list `[d_0 .. d_{n_acc-1}, repl_target]` and check stop/budget
            std::vector<int32_t> cand_targets;
            std::vector<int32_t> cand_choices;
            cand_targets.reserve(n_acc + 1);
            cand_choices.reserve(n_acc + 1);
            for (int i = 0; i < n_acc; ++i) {
                cand_targets.push_back(d_targets_ptr[i]);
                cand_choices.push_back(d_choices_ptr[i]);
            }
            cand_targets.push_back(repl_target);
            cand_choices.push_back(repl_choice);

            int emit_count = 0; // how many tokens from cand_targets to emit (>= 1)
            for (size_t j = 0; j < cand_targets.size(); ++j) {
                emit_count++;
                int32_t tid = cand_targets[j];
                if (stop_set.count(tid)) {
                    hit_stop = true;
                    hit_stop_id = tid;
                    break;
                }
                if (static_cast<int>(emitted.size()) + emit_count >= max_new) {
                    break;
                }
            }

            // `keep` tokens from `verify_ids = [pending_old, d_0, ..., d_{cap-1}]` stay in cache,
            // while `cand_targets[emit_count - 1]` becomes the new `pending_token_`!
            int keep = emit_count; // 1 <= keep <= n_acc + 1 <= 1 + cap
            commit_verify_all(keep);
            auto kept_taps = mx::slice(v_taps, {0, 0, 0}, {1, keep, 10240});
            drafter_->update_context(kept_taps, n_cached_, drafter_cache_);
            n_cached_ += keep;
            pending_token_ = cand_targets[emit_count - 1];

            for (int j = 0; j < emit_count; ++j) {
                emitted.push_back(cand_targets[j]);
                if (window > 0 && penalty != 1.0f) {
                    stage_history_.push_back(cand_choices[j]);
                }
            }
            if (window > 0 && static_cast<int>(stage_history_.size()) > window) {
                stage_history_.erase(stage_history_.begin(), stage_history_.end() - window);
            }

            // Keep commit_verify + drafter update_context lazy so they fuse into the next round's
            // single GPU submission (`eval_all_caches()` runs right after the loop)!
            if (hit_stop) break;
        }

        eval_all_caches();
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        out_res.num_tokens = emitted.size();
        if (!emitted.empty()) {
            out_res.token_ids = static_cast<int32_t*>(std::malloc(emitted.size() * sizeof(int32_t)));
            std::memcpy(out_res.token_ids, emitted.data(), emitted.size() * sizeof(int32_t));
        } else {
            out_res.token_ids = nullptr;
        }
        out_res.hit_stop_token = hit_stop ? 1 : 0;
        out_res.stop_token_id = hit_stop_id;
        out_res.rounds = rounds;
        out_res.drafted_tokens = total_drafted;
        out_res.accepted_tokens = total_accepted;
        out_res.elapsed_sec = elapsed;
    }

private:
    int loop_depth_ = 2;
    mx::array zero_conv_state_{0.0f};
    mx::array zero_ssm_state_{0.0f};
    mx::array zero_int_1d_{0};
    QuantizedEmbedding embed_tokens_;
    mx::array final_norm_{0.0f};
    std::vector<LmPhysicalLayer> phys_layers_; // 24 layers

    // Loop Boundary (`lm/loop/weights.safetensors`)
    mx::array loop_proj_t_{0.0f}; // pre-transposed [2048, 2048]
    mx::array loop_scale_{0.0f};  // [2048] BF16
    mx::array loop_decay_{0.0f};  // [2048] BF16
    mx::array loop_initial_{0.0f}; // [24576, 2048] BF16

    // Stage-sliced target heads
    LinearWeight head_plan_;
    LinearWeight head_abc_;
    LinearWeight head_music_;

    // Music stage ID mapping
    mx::array music_stage_to_target_{0}; // [32770] int32
    std::vector<int32_t> music_stage_ids_host_;

    std::optional<DSparkDrafterModel> drafter_;

    // Session state
    std::vector<LmLogicalCache> logical_caches_;
    LmFullKVCacheN full_kv_cache_;
    std::optional<mx::array> pending_kv_k_; // [N_FA, 2, S, 256] stashed during verify
    std::optional<mx::array> pending_kv_v_; // [N_FA, 2, S, 256] stashed during verify
    DrafterCtxCache5 drafter_cache_;
    std::vector<int32_t> stage_history_;
    int n_cached_ = 0;
    int32_t pending_token_ = 0;
    bool has_active_session_ = false;

    // Unified 1-call compiled graphs (eliminate 45+ C++ mx::compile calls & 150+ small RMSNorm/Add dispatches/round!)
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> drafter_all5_fn_;
    std::function<std::vector<mx::array>(const std::vector<mx::array>&)> target_verify_fn_;

    void load_music_vocab_tables() {
        music_stage_ids_host_.reserve(LM_MUSIC_VOCAB);
        music_stage_ids_host_.push_back(248044);
        music_stage_ids_host_.push_back(248046);
        for (int c = 0; c < 32768; ++c) {
            music_stage_ids_host_.push_back(LM_MUSIC_OFFSET + c);
        }
        music_stage_to_target_ = mx::array(
            music_stage_ids_host_.data(), {LM_MUSIC_VOCAB}, mx::int32);
        mx::eval(music_stage_to_target_);
    }

    int target_head_vocab(int32_t stage) const {
        if (stage == ACE_LM_STAGE_MUSIC) return LM_MUSIC_VOCAB;
        if (stage == ACE_LM_STAGE_ABC) return LM_ABC_VOCAB;
        return LM_PLAN_VOCAB;
    }

    const LinearWeight& get_target_head(int32_t stage) const {
        if (stage == ACE_LM_STAGE_MUSIC) return head_music_;
        if (stage == ACE_LM_STAGE_ABC) return head_abc_;
        return head_plan_;
    }

    const LinearWeight& get_drafter_head(int32_t stage) const {
        if (stage == ACE_LM_STAGE_MUSIC) return drafter_->head_music;
        if (stage == ACE_LM_STAGE_ABC) return drafter_->head_abc;
        return drafter_->head_plan;
    }

    const LinearWeight& get_drafter_markov_w2(int32_t stage) const {
        if (stage == ACE_LM_STAGE_MUSIC) return drafter_->markov_w2_music;
        if (stage == ACE_LM_STAGE_ABC) return drafter_->markov_w2_abc;
        return drafter_->markov_w2_plan;
    }

    mx::array stage_indices_to_target_ids_gpu(int32_t stage, const mx::array& stage_indices) const {
        if (stage == ACE_LM_STAGE_MUSIC) {
            return mx::take(music_stage_to_target_, stage_indices, 0);
        }
        return stage_indices; // Identity for plan (0..248076) and abc (0..248043)!
    }

    int32_t target_id_to_stage_index(int32_t stage, int32_t target_id) const {
        if (stage == ACE_LM_STAGE_MUSIC) {
            if (target_id == 248044) return 0;
            if (target_id == 248046) return 1;
            if (target_id >= LM_MUSIC_OFFSET && target_id < LM_VOCAB_SIZE) {
                return 2 + (target_id - LM_MUSIC_OFFSET);
            }
            return -1;
        }
        if (stage == ACE_LM_STAGE_ABC) {
            return (target_id >= 0 && target_id < LM_ABC_VOCAB) ? target_id : -1;
        }
        return (target_id >= 0 && target_id < LM_PLAN_VOCAB) ? target_id : -1;
    }

    std::vector<int> tap_indices_for_depth() const {
        if (loop_depth_ == 1) return {1, 6, 15, 18, 21};
        if (loop_depth_ == 3) return {1, 6, 31, 34, 37};
        return {1, 6, 23, 26, 29};
    }

    void load_target_lm(const fs::path& lm_dir, int weight_bits) {
        auto [wmap, meta] = mx::load_safetensors((lm_dir / "model.safetensors").string());
        bool is_mlx_format = (meta.find("format") != meta.end() && meta.at("format") == "mlx");
        int qbits_if_dense = (weight_bits == 8) ? 8 : 4;

        auto norm_fix = [&](const mx::array& w) -> mx::array {
            if (is_mlx_format) return w;
            return mx::astype(mx::add(mx::astype(w, mx::float32), mx::array(1.0f, mx::float32)), w.dtype());
        };

        embed_tokens_ = load_embedding(wmap, "language_model.model.embed_tokens", qbits_if_dense);
        final_norm_ = norm_fix(must_get(wmap, "language_model.model.norm.weight"));

        // Build stage-sliced tied output heads once at load!
        LinearWeight full_head = embed_tokens_.as_tied_linear();
        head_plan_ = slice_linear_range(full_head, 0, LM_PLAN_VOCAB);
        head_abc_ = slice_linear_range(full_head, 0, LM_ABC_VOCAB);
        head_music_ = slice_linear_rows(full_head, music_stage_to_target_);
        erase_linear_keys(wmap, "language_model.model.embed_tokens");

        phys_layers_.resize(24);
        std::vector<mx::array> to_eval;
        embed_tokens_.collect_eval(to_eval);
        head_plan_.collect_eval(to_eval);
        head_abc_.collect_eval(to_eval);
        head_music_.collect_eval(to_eval);
        to_eval.push_back(final_norm_);

        for (int i = 0; i < 24; ++i) {
            std::string p = "language_model.model.layers." + std::to_string(i);
            auto& lyr = phys_layers_[i];
            lyr.is_linear = ((i % 4) != 3);
            lyr.input_layernorm = norm_fix(must_get(wmap, p + ".input_layernorm.weight"));
            lyr.post_attention_layernorm = norm_fix(must_get(wmap, p + ".post_attention_layernorm.weight"));

            auto gate = load_linear(wmap, p + ".mlp.gate_proj", qbits_if_dense);
            auto up = load_linear(wmap, p + ".mlp.up_proj", qbits_if_dense);
            lyr.gate_up_proj = fuse_linears({gate, up});
            lyr.down_proj = load_linear(wmap, p + ".mlp.down_proj", qbits_if_dense);
            erase_linear_keys(wmap, p + ".mlp.gate_proj");
            erase_linear_keys(wmap, p + ".mlp.up_proj");
            erase_linear_keys(wmap, p + ".mlp.down_proj");

            if (lyr.is_linear) {
                LmGdnLayer gdn;
                auto qkv = load_linear(wmap, p + ".linear_attn.in_proj_qkv", qbits_if_dense);
                auto z = load_linear(wmap, p + ".linear_attn.in_proj_z", qbits_if_dense);
                auto b = load_linear(wmap, p + ".linear_attn.in_proj_b", qbits_if_dense);
                auto a = load_linear(wmap, p + ".linear_attn.in_proj_a", qbits_if_dense);
                gdn.in_proj_qkvzba = fuse_linears({qkv, z, b, a});

                gdn.out_proj = load_linear(wmap, p + ".linear_attn.out_proj", qbits_if_dense);
                mx::array cw = must_get(wmap, p + ".linear_attn.conv1d.weight");
                if (cw.shape(1) == 1 && cw.shape(2) == 4) {
                    cw = mx::contiguous(mx::swapaxes(cw, 1, 2)); // [6144, 4, 1]
                }
                gdn.conv1d_weight = cw;
                gdn.conv_w_4x = mx::contiguous(mx::squeeze(mx::transpose(cw, {2, 1, 0}), 0)); // [4, 6144] tap-major
                gdn.dt_bias = must_get(wmap, p + ".linear_attn.dt_bias");
                gdn.A_log = must_get(wmap, p + ".linear_attn.A_log");
                gdn.norm_weight = must_get(wmap, p + ".linear_attn.norm.weight"); // direct w!

                erase_linear_keys(wmap, p + ".linear_attn.in_proj_qkv");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_z");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_b");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_a");
                erase_linear_keys(wmap, p + ".linear_attn.out_proj");

                gdn.in_proj_qkvzba.collect_eval(to_eval);
                gdn.out_proj.collect_eval(to_eval);
                to_eval.push_back(gdn.conv1d_weight);
                to_eval.push_back(gdn.conv_w_4x);
                to_eval.push_back(gdn.dt_bias);
                to_eval.push_back(gdn.A_log);
                to_eval.push_back(gdn.norm_weight);
                lyr.linear_attn = std::move(gdn);
            } else {
                LmFullAttnLayer fa;
                auto qp = load_linear(wmap, p + ".self_attn.q_proj", qbits_if_dense);
                auto kp = load_linear(wmap, p + ".self_attn.k_proj", qbits_if_dense);
                auto vp = load_linear(wmap, p + ".self_attn.v_proj", qbits_if_dense);
                fa.qkv_proj = fuse_linears({qp, kp, vp});
                fa.o_proj = load_linear(wmap, p + ".self_attn.o_proj", qbits_if_dense);
                fa.q_norm = norm_fix(must_get(wmap, p + ".self_attn.q_norm.weight"));
                fa.k_norm = norm_fix(must_get(wmap, p + ".self_attn.k_norm.weight"));

                erase_linear_keys(wmap, p + ".self_attn.q_proj");
                erase_linear_keys(wmap, p + ".self_attn.k_proj");
                erase_linear_keys(wmap, p + ".self_attn.v_proj");
                erase_linear_keys(wmap, p + ".self_attn.o_proj");

                fa.qkv_proj.collect_eval(to_eval);
                fa.o_proj.collect_eval(to_eval);
                to_eval.push_back(fa.q_norm);
                to_eval.push_back(fa.k_norm);
                lyr.self_attn = std::move(fa);
            }

            lyr.gate_up_proj.collect_eval(to_eval);
            lyr.down_proj.collect_eval(to_eval);
            to_eval.push_back(lyr.input_layernorm);
            to_eval.push_back(lyr.post_attention_layernorm);

            if ((i & 3) == 3) {
                mx::eval(to_eval);
                to_eval.clear();
            }
        }
        wmap.clear();

        // Loop boundary tensors
        auto [lmap, _lmeta] = mx::load_safetensors((lm_dir / "loop" / "weights.safetensors").string());
        auto proj_w = must_get(lmap, "projection.weight");
        loop_proj_t_ = mx::contiguous(mx::swapaxes(proj_w, -1, -2));
        auto dt_b = mx::astype(must_get(lmap, "dt_bias"), mx::float32);
        auto log_a = mx::astype(must_get(lmap, "log_a"), mx::float32);
        auto step = mx::logaddexp(dt_b, mx::array(0.0f, mx::float32));
        loop_scale_ = mx::astype(step, mx::bfloat16);
        loop_decay_ = mx::astype(mx::exp(mx::multiply(mx::negative(step), mx::exp(log_a))), mx::bfloat16);

        fs::path init_path = lm_dir / "loop" / "initial_state.safetensors";
        if (fs::is_regular_file(init_path)) {
            auto [imap, _imeta] = mx::load_safetensors(init_path.string());
            loop_initial_ = imap.begin()->second;
        } else {
            loop_initial_ = mx::divide(
                mx::random::normal({LOOP_MAX_CONTEXT, 2048}, mx::bfloat16, 0.0f, 1.0f, mx::random::key(42)),
                mx::array(std::sqrt(2048.0f), mx::bfloat16));
        }

        mx::eval(std::vector<mx::array>{loop_proj_t_, loop_scale_, loop_decay_, loop_initial_});
        mx::clear_cache();
    }

    void load_drafter(const fs::path& drafter_dir, int draft_bits = 8, int head_bits = 8) {
        auto [dmap, _dmeta] = mx::load_safetensors((drafter_dir / "model.safetensors").string());
        const int DRAFT_BITS = (draft_bits == 4) ? 4 : 8;
        const int HEAD_BITS = (head_bits == 4) ? 4 : 8;

        DSparkDrafterModel dm;
        dm.embed_tokens = load_embedding(dmap, "embed_tokens", DRAFT_BITS);
        dm.fc = load_linear(dmap, "fc", DRAFT_BITS);
        dm.hidden_norm = must_get(dmap, "hidden_norm.weight");
        dm.norm = must_get(dmap, "norm.weight");
        erase_linear_keys(dmap, "embed_tokens");
        erase_linear_keys(dmap, "fc");

        LinearWeight full_lm_head = load_linear(dmap, "lm_head", HEAD_BITS);
        erase_linear_keys(dmap, "lm_head");
        dm.head_plan = slice_linear_range(full_lm_head, 0, LM_PLAN_VOCAB);
        dm.head_abc = slice_linear_range(full_lm_head, 0, LM_ABC_VOCAB);
        dm.head_music = slice_linear_rows(full_lm_head, music_stage_to_target_);

        // Keep markov_w1 in pure BF16 (only 143 MB, eliminates 3x take + dequantize per draft token!)
        dm.markov_w1 = load_embedding(dmap, "markov_head.markov_w1", 0);
        LinearWeight full_mw2 = load_linear(dmap, "markov_head.markov_w2", HEAD_BITS);
        erase_linear_keys(dmap, "markov_head.markov_w1");
        erase_linear_keys(dmap, "markov_head.markov_w2");
        dm.markov_w2_plan = slice_linear_range(full_mw2, 0, LM_PLAN_VOCAB);
        dm.markov_w2_abc = slice_linear_range(full_mw2, 0, LM_ABC_VOCAB);
        dm.markov_w2_music = slice_linear_rows(full_mw2, music_stage_to_target_);

        std::vector<mx::array> to_eval;
        dm.embed_tokens.collect_eval(to_eval);
        dm.fc.collect_eval(to_eval);
        dm.head_plan.collect_eval(to_eval);
        dm.head_abc.collect_eval(to_eval);
        dm.head_music.collect_eval(to_eval);
        dm.markov_w1.collect_eval(to_eval);
        dm.markov_w2_plan.collect_eval(to_eval);
        dm.markov_w2_abc.collect_eval(to_eval);
        dm.markov_w2_music.collect_eval(to_eval);
        to_eval.push_back(dm.hidden_norm);
        to_eval.push_back(dm.norm);
        mx::eval(to_eval);
        to_eval.clear();

        dm.layers.resize(5);
        std::vector<LinearWeight> all_k_projs;
        std::vector<LinearWeight> all_v_projs;
        std::vector<mx::array> all_k_norms;
        all_k_projs.reserve(5);
        all_v_projs.reserve(5);
        all_k_norms.reserve(5);
        for (int i = 0; i < 5; ++i) {
            std::string p = "layers." + std::to_string(i);
            auto& lyr = dm.layers[i];
            lyr.input_layernorm = must_get(dmap, p + ".input_layernorm.weight");
            lyr.post_attention_layernorm = must_get(dmap, p + ".post_attention_layernorm.weight");

            auto qp = load_linear(dmap, p + ".self_attn.q_proj", DRAFT_BITS);
            auto kp = load_linear(dmap, p + ".self_attn.k_proj", DRAFT_BITS);
            auto vp = load_linear(dmap, p + ".self_attn.v_proj", DRAFT_BITS);
            lyr.qkv_proj = fuse_linears({qp, kp, vp});
            all_k_projs.push_back(std::move(kp));
            all_v_projs.push_back(std::move(vp));
            lyr.o_proj = load_linear(dmap, p + ".self_attn.o_proj", DRAFT_BITS);
            lyr.q_norm = must_get(dmap, p + ".self_attn.q_norm.weight");
            lyr.k_norm = must_get(dmap, p + ".self_attn.k_norm.weight");
            all_k_norms.push_back(mx::astype(lyr.k_norm, mx::float32));

            auto gate = load_linear(dmap, p + ".mlp.gate_proj", DRAFT_BITS);
            auto up = load_linear(dmap, p + ".mlp.up_proj", DRAFT_BITS);
            lyr.gate_up_proj = fuse_linears({gate, up});
            lyr.down_proj = load_linear(dmap, p + ".mlp.down_proj", DRAFT_BITS);

            erase_linear_keys(dmap, p + ".self_attn.q_proj");
            erase_linear_keys(dmap, p + ".self_attn.k_proj");
            erase_linear_keys(dmap, p + ".self_attn.v_proj");
            erase_linear_keys(dmap, p + ".self_attn.o_proj");
            erase_linear_keys(dmap, p + ".mlp.gate_proj");
            erase_linear_keys(dmap, p + ".mlp.up_proj");
            erase_linear_keys(dmap, p + ".mlp.down_proj");

            lyr.qkv_proj.collect_eval(to_eval);
            lyr.o_proj.collect_eval(to_eval);
            lyr.gate_up_proj.collect_eval(to_eval);
            lyr.down_proj.collect_eval(to_eval);
            to_eval.push_back(lyr.input_layernorm);
            to_eval.push_back(lyr.post_attention_layernorm);
            to_eval.push_back(lyr.q_norm);
            to_eval.push_back(lyr.k_norm);
        }
        std::vector<LinearWeight> kv_all_parts;
        kv_all_parts.reserve(10);
        for (auto& kp : all_k_projs) kv_all_parts.push_back(std::move(kp));
        for (auto& vp : all_v_projs) kv_all_parts.push_back(std::move(vp));
        dm.kv_proj_all = fuse_linears(kv_all_parts);
        dm.k_norm_all_f32 = mx::contiguous(mx::reshape(mx::stack(all_k_norms, 0), {1, 5, 1, 256}));
        dm.kv_proj_all.collect_eval(to_eval);
        to_eval.push_back(dm.k_norm_all_f32);
        dmap.clear();
        mx::eval(to_eval);
        mx::clear_cache();
        drafter_ = std::move(dm);
    }

    int logical_to_physical(int v) const {
        if (v < 8) return v;
        int core_end = 8 + 8 * loop_depth_;
        if (v < core_end) return 8 + ((v - 8) % 8);
        return 16 + (v - core_end);
    }

    void init_compiled_graphs() {
        // 1. Unified 1-call compiled 5-layer Drafter (`forward_block_hidden` + final norm)
        if (drafter_.has_value() && drafter_->layers.size() == 5) {
            bool all_q = true;
            for (const auto& lyr : drafter_->layers) {
                if (!(lyr.qkv_proj.quantized && lyr.qkv_proj.biases.has_value() &&
                      lyr.o_proj.quantized && lyr.gate_up_proj.quantized && lyr.down_proj.quantized &&
                      lyr.qkv_proj.group_size == 64 &&
                      (lyr.qkv_proj.bits == 4 || lyr.qkv_proj.bits == 8))) {
                    all_q = false;
                    break;
                }
            }
            if (all_q) {
                const DSparkDrafterModel* dm = &*drafter_;
                drafter_all5_fn_ = mx::compile([dm](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                    mx::array h = in[0];       // [8, 2048]
                    const auto& k_ctx = in[1]; // [5, 2, CAP, 256]
                    const auto& v_ctx = in[2]; // [5, 2, CAP, 256]
                    const auto& off = in[3];   // [1] int32
                    mx::array off_s = mx::reshape(off, {});
                    mx::array norm_in = metal_ops::fused_rms_norm_lm_2048(h, dm->layers[0].input_layernorm);
                    (void)off_s;

                    for (int l = 0; l < 5; ++l) {
                        const auto& lyr = dm->layers[l];
                        int bits = lyr.qkv_proj.bits;
                        auto qkv = mx::split(
                            lm_compiled::qmm_affine_2d(
                                norm_in, lyr.qkv_proj.weight, *lyr.qkv_proj.scales, *lyr.qkv_proj.biases, bits),
                            mx::Shape{2048, 2560}, -1);
                        auto q = mx::fast::rope(
                            mx::transpose(lm_compiled::rms_fp32_inline(mx::reshape(qkv[0], {1, DRAFTER_BLOCK_SIZE, 8, 256}), lyr.q_norm), {0, 2, 1, 3}),
                            256, false, 1e7f, 1.0f, off_s);
                        auto k = mx::fast::rope(
                            mx::transpose(lm_compiled::rms_fp32_inline(mx::reshape(qkv[1], {1, DRAFTER_BLOCK_SIZE, 2, 256}), lyr.k_norm), {0, 2, 1, 3}),
                            256, false, 1e7f, 1.0f, off_s);
                        auto v = mx::transpose(mx::reshape(qkv[2], {1, DRAFTER_BLOCK_SIZE, 2, 256}), {0, 2, 1, 3});

                        auto attn_2d = metal_ops::fused_gqa_sdpa_d256_compiled(q, k_ctx, v_ctx, k, v, off, l, /*is_causal=*/0);
                        auto o_out = lm_compiled::qmm_affine_2d(
                            attn_2d, lyr.o_proj.weight, *lyr.o_proj.scales, *lyr.o_proj.biases, bits);
                        auto [h_mid, h_post] = metal_ops::fused_add_rms_norm_lm_2048(h, o_out, lyr.post_attention_layernorm);
                        auto gu = lm_compiled::qmm_affine_2d(
                            h_post, lyr.gate_up_proj.weight, *lyr.gate_up_proj.scales, *lyr.gate_up_proj.biases, bits);
                        auto act = metal_ops::fused_split_swiglu(gu);
                        auto dn_out = lm_compiled::qmm_affine_2d(
                            act, lyr.down_proj.weight, *lyr.down_proj.scales, *lyr.down_proj.biases, bits);
                        const mx::array& next_w = (l + 1 < 5) ? dm->layers[l + 1].input_layernorm : dm->norm;
                        auto [h_next, next_norm] = metal_ops::fused_add_rms_norm_lm_2048(h_mid, dn_out, next_w);
                        h = std::move(h_next);
                        norm_in = std::move(next_norm);
                    }
                    return {norm_in}; // [8, 2048] already final-normed!
                }, false);
            }
        }

        // 2. Unified 1-call compiled Full Target LM Verify (all 24/32/40 logical layers + 2x loop_ortho + 5x taps + final_norm!)
        bool target_q = true;
        for (const auto& lyr : phys_layers_) {
            if (!(lyr.gate_up_proj.quantized && lyr.down_proj.quantized &&
                  lyr.gate_up_proj.group_size == 64 &&
                  (lyr.gate_up_proj.bits == 4 || lyr.gate_up_proj.bits == 8))) {
                target_q = false;
                break;
            }
            if (lyr.is_linear) {
                const auto& gdn = *lyr.linear_attn;
                if (!(gdn.in_proj_qkvzba.quantized && gdn.in_proj_qkvzba.biases.has_value() &&
                      gdn.out_proj.quantized && gdn.in_proj_qkvzba.group_size == 64 &&
                      (gdn.in_proj_qkvzba.bits == 4 || gdn.in_proj_qkvzba.bits == 8))) {
                    target_q = false;
                    break;
                }
            } else {
                const auto& fa = *lyr.self_attn;
                if (!(fa.qkv_proj.quantized && fa.qkv_proj.biases.has_value() &&
                      fa.o_proj.quantized && fa.qkv_proj.group_size == 64 &&
                      (fa.qkv_proj.bits == 4 || fa.qkv_proj.bits == 8))) {
                    target_q = false;
                    break;
                }
            }
        }
        if (target_q) {
            const AceLoopedLmEngine* self = this;
            target_verify_fn_ = mx::compile([self](const std::vector<mx::array>& in) -> std::vector<mx::array> {
                // in: [0]x_emb [1,S,2048], [1]loop_init_slice [1,S,2048], [2]kv_keys [N_FA,2,CAP,256],
                //     [3]kv_vals [N_FA,2,CAP,256], [4]ctx_len_arr [1] int32,
                //     [5..5+N_GDN-1] conv_states, [5+N_GDN..5+2*N_GDN-1] ssm_states
                const int S = in[0].shape(1);
                const int n_logical = 16 + 8 * self->loop_depth_;
                const int core_end = 8 + 8 * self->loop_depth_;
                const int n_fa = n_logical / 4;
                const int n_gdn = n_logical - n_fa;

                mx::array h = mx::reshape(in[0], {S, 2048});
                const auto& loop_init_s = in[1];
                const auto& k_ctx = in[2];
                const auto& v_ctx = in[3];
                const auto& off = in[4];
                mx::array off_s = mx::reshape(off, {});

                auto tap_list = self->tap_indices_for_depth();
                std::vector<mx::array> taps;
                taps.reserve(tap_list.size());
                size_t next_tap = 0;

                std::vector<mx::array> new_ks;
                std::vector<mx::array> new_vs;
                new_ks.reserve(n_fa);
                new_vs.reserve(n_fa);

                std::vector<mx::array> gdn_stashes;
                gdn_stashes.reserve(n_gdn * 6);

                std::optional<mx::array> loop_write;
                mx::array norm_in = metal_ops::fused_rms_norm_lm_2048(h, self->phys_layers_[0].input_layernorm);
                (void)off_s;
                int gdn_idx = 0;
                int fa_idx = 0;

                for (int v = 0; v < n_logical; ++v) {
                    int phys = self->logical_to_physical(v);
                    if (v >= 8 && v < core_end && ((v - 8) % 8 == 0)) {
                        mx::array h3 = mx::reshape(h, {1, S, 2048});
                        if (v == 8) {
                            loop_write = mx::astype(
                                mx::multiply(mx::matmul(h3, self->loop_proj_t_), self->loop_scale_),
                                mx::bfloat16);
                            h3 = metal_ops::fused_loop_ortho_inject(loop_init_s, *loop_write, self->loop_decay_);
                        } else {
                            h3 = metal_ops::fused_loop_ortho_inject(h3, *loop_write, self->loop_decay_);
                        }
                        h = mx::reshape(h3, {S, 2048});
                        norm_in = metal_ops::fused_rms_norm_lm_2048(h, self->phys_layers_[phys].input_layernorm);
                    }

                    const auto& lyr = self->phys_layers_[phys];
                    mx::array attn_out{0.0f};
                    if (lyr.is_linear) {
                        const auto& gdn = *lyr.linear_attn;
                        int bits = gdn.in_proj_qkvzba.bits;
                        const auto& c_st = in[5 + gdn_idx];
                        const auto& s_st = in[5 + n_gdn + gdn_idx];
                        gdn_idx++;

                        auto qkvzba = lm_compiled::qmm_affine_2d(
                            norm_in, gdn.in_proj_qkvzba.weight, *gdn.in_proj_qkvzba.scales, *gdn.in_proj_qkvzba.biases, bits);
                        auto prep = metal_ops::fused_lm_gdn_conv4_prep(
                            qkvzba, c_st, gdn.conv_w_4x, gdn.A_log, gdn.dt_bias, /*verify=*/true);
                        auto [gdu_y, ssm_out] = metal_ops::fused_lm_gdn_scan_small(
                            prep[1], prep[2], prep[3], prep[4], prep[5], s_st);
                        auto gated = metal_ops::fused_lm_gated_rmsnorm_silu(gdu_y, gdn.norm_weight, qkvzba);
                        attn_out = lm_compiled::qmm_affine_2d(
                            gated, gdn.out_proj.weight, *gdn.out_proj.scales, *gdn.out_proj.biases, bits);

                        // Skip prep[1] (`verify_q`), which is never needed by `commit_verify_all` (-24 outputs/round!)
                        gdn_stashes.push_back(std::move(prep[0]));
                        for (int j = 2; j < 6; ++j) gdn_stashes.push_back(std::move(prep[j]));
                        gdn_stashes.push_back(std::move(ssm_out));
                    } else {
                        const auto& fa = *lyr.self_attn;
                        int bits = fa.qkv_proj.bits;
                        auto qkv_raw = lm_compiled::qmm_affine_2d(
                            norm_in, fa.qkv_proj.weight, *fa.qkv_proj.scales, *fa.qkv_proj.biases, bits);
                        auto qkv = mx::split(qkv_raw, mx::Shape{4096, 4608}, -1);
                        auto qg = mx::split(mx::reshape(qkv[0], {1, S, 8, 512}), 2, -1);
                        auto q = mx::fast::rope(
                            mx::transpose(lm_compiled::rms_fp32_inline(qg[0], fa.q_norm), {0, 2, 1, 3}),
                            64, false, 1e7f, 1.0f, off_s);
                        auto k = mx::fast::rope(
                            mx::transpose(lm_compiled::rms_fp32_inline(mx::reshape(qkv[1], {1, S, 2, 256}), fa.k_norm), {0, 2, 1, 3}),
                            64, false, 1e7f, 1.0f, off_s);
                        auto v_t = mx::transpose(mx::reshape(qkv[2], {1, S, 2, 256}), {0, 2, 1, 3});
                        auto gated_attn = metal_ops::fused_gqa_sdpa_d256_gated_qkv_compiled(
                            q, k_ctx, v_ctx, k, v_t, qkv_raw, off, fa_idx++);
                        new_ks.push_back(std::move(k));
                        new_vs.push_back(std::move(v_t));
                        attn_out = lm_compiled::qmm_affine_2d(
                            gated_attn, fa.o_proj.weight, *fa.o_proj.scales, *fa.o_proj.biases, bits);
                    }

                    auto [h_mid, h_post] = metal_ops::fused_add_rms_norm_lm_2048(h, attn_out, lyr.post_attention_layernorm);
                    int bits = lyr.gate_up_proj.bits;
                    auto gu = lm_compiled::qmm_affine_2d(
                        h_post, lyr.gate_up_proj.weight, *lyr.gate_up_proj.scales, *lyr.gate_up_proj.biases, bits);
                    auto act = metal_ops::fused_split_swiglu(gu);
                    auto dn_out = lm_compiled::qmm_affine_2d(
                        act, lyr.down_proj.weight, *lyr.down_proj.scales, *lyr.down_proj.biases, bits);

                    bool next_is_loop_boundary = (v + 1 >= 8 && v + 1 < core_end && (((v + 1) - 8) % 8 == 0));
                    if (next_is_loop_boundary) {
                        h = mx::add(h_mid, dn_out);
                    } else {
                        const mx::array& next_w = (v + 1 < n_logical)
                            ? self->phys_layers_[self->logical_to_physical(v + 1)].input_layernorm
                            : self->final_norm_;
                        auto [h_next, next_norm] = metal_ops::fused_add_rms_norm_lm_2048(h_mid, dn_out, next_w);
                        h = std::move(h_next);
                        norm_in = std::move(next_norm);
                    }

                    if (next_tap < tap_list.size() && v == tap_list[next_tap]) {
                        taps.push_back(mx::reshape(h, {1, S, 2048}));
                        next_tap++;
                    }
                }

                std::vector<mx::array> outs;
                outs.reserve(4 + gdn_stashes.size());
                outs.push_back(std::move(norm_in));         // [S, 2048] already final-normed!
                outs.push_back(mx::concatenate(taps, -1));  // [1, S, 10240]
                outs.push_back(mx::concatenate(new_ks, 0)); // [N_FA, 2, S, 256]
                outs.push_back(mx::concatenate(new_vs, 0)); // [N_FA, 2, S, 256]
                for (auto& g : gdn_stashes) outs.push_back(std::move(g));
                return outs;
            }, false);
        }
    }

    mx::array run_drafter_block_hidden(int32_t pending_token_id, int n_cached) const {
        if (drafter_all5_fn_ && drafter_cache_.keys.has_value()) {
            int32_t blk[DRAFTER_BLOCK_SIZE] = {
                pending_token_id,
                DRAFTER_MASK_TOKEN_ID,
                DRAFTER_MASK_TOKEN_ID,
                DRAFTER_MASK_TOKEN_ID,
                DRAFTER_MASK_TOKEN_ID,
                DRAFTER_MASK_TOKEN_ID,
                DRAFTER_MASK_TOKEN_ID,
                DRAFTER_MASK_TOKEN_ID,
            };
            mx::array block_ids(blk, {DRAFTER_BLOCK_SIZE}, mx::int32);
            mx::array h_emb = drafter_->embed_tokens.lookup(block_ids); // [8, 2048]
            mx::array off_arr(&n_cached, {1}, mx::int32);
            return drafter_all5_fn_({h_emb, *drafter_cache_.keys, *drafter_cache_.values, off_arr})[0];
        }
        return drafter_->forward_block_hidden(pending_token_id, n_cached, drafter_cache_);
    }

    void init_session_caches() {
        int n_logical = 16 + 8 * loop_depth_;
        logical_caches_.resize(n_logical);
        for (int v = 0; v < n_logical; ++v) {
            int phys = logical_to_physical(v);
            logical_caches_[v].is_linear = phys_layers_[phys].is_linear;
        }
        full_kv_cache_.reset(n_logical / 4);
        pending_kv_k_.reset();
        pending_kv_v_.reset();
        drafter_cache_.reset();
    }

    void reset_session_state() {
        for (auto& c : logical_caches_) c.reset();
        full_kv_cache_.reset((16 + 8 * loop_depth_) / 4);
        pending_kv_k_.reset();
        pending_kv_v_.reset();
        drafter_cache_.reset();
        stage_history_.clear();
        n_cached_ = 0;
        pending_token_ = 0;
        has_active_session_ = false;
    }

    // Batched commit_verify: 1 unified slice_update for ALL FullAttn KV caches + 4-layer batched GDN state advance!
    void commit_verify_all(int keep) {
        if (pending_kv_k_.has_value() && pending_kv_v_.has_value()) {
            int n_fa = full_kv_cache_.num_layers;
            full_kv_cache_.append_committed(
                mx::slice(*pending_kv_k_, {0, 0, 0, 0}, {n_fa, 2, keep, 256}),
                mx::slice(*pending_kv_v_, {0, 0, 0, 0}, {n_fa, 2, keep, 256}));
            pending_kv_k_.reset();
            pending_kv_v_.reset();
        }
        std::vector<size_t> partial_gdn;
        partial_gdn.reserve(logical_caches_.size());
        for (size_t v = 0; v < logical_caches_.size(); ++v) {
            auto& c = logical_caches_[v];
            if (!c.is_linear) continue;
            if (keep == c.verify_width) {
                int B = c.verify_conv_input->shape(0);
                int conv_dim = c.verify_conv_input->shape(2);
                c.conv_state = mx::slice(*c.verify_conv_input, {0, keep, 0}, {B, keep + 3, conv_dim});
                c.ssm_state = c.verify_full_ssm;
                c.clear_verify_stash();
            } else if (c.ssm_state.has_value() && c.verify_k->shape(0) == 1 && c.verify_k->shape(2) == 16 &&
                       c.verify_k->shape(3) == 128 && c.verify_k->dtype() == c.verify_beta->dtype()) {
                int conv_dim = c.verify_conv_input->shape(2);
                c.conv_state = mx::slice(*c.verify_conv_input, {0, keep, 0}, {1, keep + 3, conv_dim});
                partial_gdn.push_back(v);
            } else {
                c.commit_verify(keep, 0);
            }
        }
        size_t idx = 0;
        for (; idx + 4 <= partial_gdn.size(); idx += 4) {
            auto& c0 = logical_caches_[partial_gdn[idx]];
            auto& c1 = logical_caches_[partial_gdn[idx + 1]];
            auto& c2 = logical_caches_[partial_gdn[idx + 2]];
            auto& c3 = logical_caches_[partial_gdn[idx + 3]];
            auto outs = metal_ops::fused_gdn_state_advance_4x(
                *c0.verify_k, *c0.verify_v, *c0.verify_g, *c0.verify_beta, *c0.ssm_state,
                *c1.verify_k, *c1.verify_v, *c1.verify_g, *c1.verify_beta, *c1.ssm_state,
                *c2.verify_k, *c2.verify_v, *c2.verify_g, *c2.verify_beta, *c2.ssm_state,
                *c3.verify_k, *c3.verify_v, *c3.verify_g, *c3.verify_beta, *c3.ssm_state,
                keep);
            c0.ssm_state = std::move(outs[0]);
            c1.ssm_state = std::move(outs[1]);
            c2.ssm_state = std::move(outs[2]);
            c3.ssm_state = std::move(outs[3]);
            c0.clear_verify_stash();
            c1.clear_verify_stash();
            c2.clear_verify_stash();
            c3.clear_verify_stash();
        }
        for (; idx < partial_gdn.size(); ++idx) {
            size_t v = partial_gdn[idx];
            logical_caches_[v].commit_verify(keep, 0);
        }
    }

    void eval_all_caches() {
        std::vector<mx::array> arrs;
        arrs.reserve(logical_caches_.size() * 2 + 6);
        for (const auto& c : logical_caches_) {
            if (c.is_linear) c.collect_eval(arrs);
        }
        full_kv_cache_.collect_eval(arrs);
        drafter_cache_.collect_eval(arrs);
        if (!arrs.empty()) mx::eval(arrs);
    }

    std::pair<std::optional<mx::array>, mx::array> forward_target(
        const mx::array& token_ids,
        bool speculative_verify,
        std::optional<int32_t> score_stage) {
        int B = token_ids.shape(0);
        int S = token_ids.shape(1);
        mx::array h = embed_tokens_.lookup(token_ids);

        // Fast 1-call compiled full-model speculative verify (`S <= 16`, `B == 1`, unified read-only `LmFullKVCacheN`!)
        if (speculative_verify && B == 1 && S <= 16 && target_verify_fn_ &&
            full_kv_cache_.offset > 0 && full_kv_cache_.keys.has_value()) {
            const int n_logical = 16 + 8 * loop_depth_;
            const int n_fa = n_logical / 4;
            const int n_gdn = n_logical - n_fa;
            const int prev_off = full_kv_cache_.offset;

            mx::array li = mx::expand_dims(
                mx::slice(loop_initial_, {prev_off, 0}, {prev_off + S, 2048}), 0);
            mx::array off_arr(&prev_off, {1}, mx::int32);

            std::vector<mx::array> in;
            in.reserve(5 + 2 * n_gdn);
            in.push_back(h);
            in.push_back(std::move(li));
            in.push_back(*full_kv_cache_.keys);
            in.push_back(*full_kv_cache_.values);
            in.push_back(std::move(off_arr));
            for (const auto& c : logical_caches_) {
                if (c.is_linear) in.push_back(c.conv_state.has_value() ? *c.conv_state : zero_conv_state_);
            }
            for (const auto& c : logical_caches_) {
                if (c.is_linear) in.push_back(c.ssm_state.has_value() ? *c.ssm_state : zero_ssm_state_);
            }

            auto outs = target_verify_fn_(in);
            pending_kv_k_ = std::move(outs[2]);
            pending_kv_v_ = std::move(outs[3]);

            int g = 0;
            for (auto& c : logical_caches_) {
                if (!c.is_linear) continue;
                int base = 4 + g * 6;
                c.verify_conv_input = std::move(outs[base]);
                c.verify_k = std::move(outs[base + 1]);
                c.verify_v = std::move(outs[base + 2]);
                c.verify_g = std::move(outs[base + 3]);
                c.verify_beta = std::move(outs[base + 4]);
                c.verify_full_ssm = std::move(outs[base + 5]);
                c.verify_width = S;
                g++;
            }

            std::optional<mx::array> logits_out;
            if (score_stage.has_value()) {
                // 2D `[S, 2048]` head QMM hits MLX's fastest aligned NAX path!
                mx::array lg_2d = get_target_head(*score_stage).forward(outs[0]);
                logits_out = mx::expand_dims(lg_2d, 0);
            }
            return {logits_out, std::move(outs[1])};
        }

        // Prefill (`S > 16`), `append_tokens`, AR fallback, or unquantized path
        int n_logical = 16 + 8 * loop_depth_;
        int core_end = 8 + 8 * loop_depth_;
        int loop_start_pos = full_kv_cache_.offset;
        std::optional<mx::array> loop_write;

        auto tap_list = tap_indices_for_depth();
        std::vector<mx::array> captured_taps;
        captured_taps.reserve(tap_list.size());
        size_t next_tap_ptr = 0;

        std::vector<mx::array> new_ks;
        std::vector<mx::array> new_vs;
        new_ks.reserve(n_logical / 4);
        new_vs.reserve(n_logical / 4);
        int fa_idx = 0;

        for (int v = 0; v < n_logical; ++v) {
            int phys = logical_to_physical(v);
            if (v >= 8 && v < core_end && ((v - 8) % 8 == 0)) {
                bool is_first = (v == 8);
                if (is_first) {
                    loop_write = mx::astype(
                        mx::multiply(mx::matmul(h, loop_proj_t_), loop_scale_),
                        mx::bfloat16);
                    auto state_slice = mx::slice(
                        loop_initial_,
                        {loop_start_pos, 0},
                        {loop_start_pos + S, 2048});
                    auto state = mx::broadcast_to(
                        mx::expand_dims(state_slice, 0),
                        {B, S, 2048});
                    h = metal_ops::fused_loop_ortho_inject(state, *loop_write, loop_decay_);
                } else {
                    h = metal_ops::fused_loop_ortho_inject(h, *loop_write, loop_decay_);
                }
            }

            if (phys_layers_[phys].is_linear) {
                h = phys_layers_[phys].forward(
                    h, logical_caches_[v], speculative_verify, zero_conv_state_, zero_ssm_state_);
            } else {
                auto [h_next, k_new, v_new] = phys_layers_[phys].forward_full_unified(
                    h, full_kv_cache_, fa_idx++);
                h = std::move(h_next);
                new_ks.push_back(std::move(k_new));
                new_vs.push_back(std::move(v_new));
            }

            if (next_tap_ptr < tap_list.size() && v == tap_list[next_tap_ptr]) {
                captured_taps.push_back(h);
                next_tap_ptr++;
            }
        }

        if (!new_ks.empty()) {
            mx::array kN = mx::concatenate(new_ks, 0);
            mx::array vN = mx::concatenate(new_vs, 0);
            if (speculative_verify) {
                pending_kv_k_ = std::move(kN);
                pending_kv_v_ = std::move(vN);
            } else {
                full_kv_cache_.append_committed(kN, vN);
            }
        }

        mx::array taps_cat = mx::concatenate(captured_taps, -1); // [B, S, 10240]
        std::optional<mx::array> logits_out;
        if (score_stage.has_value()) {
            mx::array h_norm = fp32_rms_norm(h, final_norm_);
            logits_out = get_target_head(*score_stage).forward(h_norm);
        }
        return {logits_out, taps_cat};
    }
};

} // namespace acemusic
