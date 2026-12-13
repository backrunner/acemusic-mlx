#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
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
        keys = mx::slice_update(*keys, k, {0, 0, prev, 0}, {B, H, offset, Dk});
        values = mx::slice_update(*values, v, {0, 0, prev, 0}, {B, H, offset, Dv});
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
        conv_state = mx::contiguous(
            mx::slice(*verify_conv_input, {0, keep, 0}, {B, keep + 3, conv_dim}));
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

// Drafter append-only Context Cache with in-place 8-slot block scratch room
struct DrafterCtxCache {
    static constexpr int STEP = 1024;
    static constexpr int BLOCK_ROOM = 16;
    std::optional<mx::array> keys;
    std::optional<mx::array> values;
    int offset = 0;

    void reset() {
        keys.reset();
        values.reset();
        offset = 0;
    }

    void ensure_capacity(int B, int H, int needed_total, int D, mx::Dtype dt) {
        if (!keys.has_value() || needed_total > keys->shape(2)) {
            int cur = keys.has_value() ? keys->shape(2) : 0;
            int grow = std::max(STEP, ((needed_total - cur + STEP - 1) / STEP) * STEP);
            auto nk = mx::zeros({B, H, grow, D}, dt);
            auto nv = mx::zeros({B, H, grow, D}, dt);
            if (keys.has_value()) {
                keys = mx::concatenate({*keys, nk}, 2);
                values = mx::concatenate({*values, nv}, 2);
            } else {
                keys = nk;
                values = nv;
            }
        }
    }

    void append_committed(const mx::array& k, const mx::array& v) {
        int B = k.shape(0);
        int H = k.shape(1);
        int S = k.shape(2);
        int D = k.shape(3);
        ensure_capacity(B, H, offset + S + BLOCK_ROOM, D, k.dtype());
        keys = mx::slice_update(*keys, k, {0, 0, offset, 0}, {B, H, offset + S, D});
        values = mx::slice_update(*values, v, {0, 0, offset, 0}, {B, H, offset + S, D});
        offset += S;
    }

    std::pair<mx::array, mx::array> with_block(const mx::array& k_blk, const mx::array& v_blk) {
        int B = k_blk.shape(0);
        int H = k_blk.shape(1);
        int W = k_blk.shape(2);
        int D = k_blk.shape(3);
        ensure_capacity(B, H, offset + W + BLOCK_ROOM, D, k_blk.dtype());
        auto k_tmp = mx::slice_update(*keys, k_blk, {0, 0, offset, 0}, {B, H, offset + W, D});
        auto v_tmp = mx::slice_update(*values, v_blk, {0, 0, offset, 0}, {B, H, offset + W, D});
        return {
            mx::slice(k_tmp, {0, 0, 0, 0}, {B, H, offset + W, D}),
            mx::slice(v_tmp, {0, 0, 0, 0}, {B, H, offset + W, D})
        };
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

// ---- Target Qwen3.5 Physical Layers ----------------------------------------

struct LmGdnLayer {
    LinearWeight in_proj_qkvz; // fused [in_proj_qkv (6144); in_proj_z (2048)]
    LinearWeight in_proj_ba;   // fused [in_proj_b (16); in_proj_a (16)]
    LinearWeight out_proj;
    mx::array conv1d_weight{0.0f}; // [6144, 4, 1]
    mx::array conv1d_w_s1{0.0f};   // [1, 4, 6144]
    mx::array dt_bias{0.0f};       // [16]
    mx::array A_log{0.0f};         // [16]
    mx::array norm_weight{0.0f};   // [128]

    mx::array forward(const mx::array& x, LmLogicalCache& cache, bool speculative_verify) const {
        int B = x.shape(0);
        int S = x.shape(1);
        constexpr int H = 16;
        constexpr int D = 128;
        constexpr int key_dim = H * D; // 2048
        constexpr int conv_dim = 6144;

        auto qkvz = mx::split(in_proj_qkvz.forward(x), mx::Shape{conv_dim}, -1);
        const auto& qkv = qkvz[0];
        auto z = mx::reshape(qkvz[1], {B, S, H, D});
        auto ba = mx::split(in_proj_ba.forward(x), 2, -1);
        const auto& b = ba[0];
        const auto& a = ba[1];

        mx::array c_state = cache.conv_state.has_value()
            ? *cache.conv_state
            : mx::zeros({B, 3, conv_dim}, x.dtype());
        auto conv_input = mx::concatenate({c_state, qkv}, 1);

        mx::array conv_out = (S == 1)
            ? gdn_conv_s1_fused(conv_input, conv1d_w_s1)
            : silu(mx::conv1d(conv_input, conv1d_weight, 1, 0, 1, conv_dim));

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

    mx::array forward(const mx::array& x, LmKVCache& cache) const {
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
};

struct LmPhysicalLayer {
    bool is_linear = false;
    mx::array input_layernorm{0.0f};
    mx::array post_attention_layernorm{0.0f};
    std::optional<LmGdnLayer> linear_attn;
    std::optional<LmFullAttnLayer> self_attn;
    LinearWeight gate_up_proj; // fused [gate_proj (6144); up_proj (6144)]
    LinearWeight down_proj;

    mx::array forward(const mx::array& x, LmLogicalCache& cache, bool speculative_verify) const {
        auto h_in = fp32_rms_norm(x, input_layernorm);
        auto r = is_linear
            ? linear_attn->forward(h_in, cache, speculative_verify)
            : self_attn->forward(h_in, cache.kv);
        auto h = mx::add(x, r);
        auto h_post = fp32_rms_norm(h, post_attention_layernorm);
        auto gu = mx::split(gate_up_proj.forward(h_post), 2, -1);
        auto m = down_proj.forward(swiglu_fused(gu[0], gu[1]));
        return mx::add(h, m);
    }
};

// ---- DSpark 5-Layer 8-Bit Drafter ------------------------------------------

struct DrafterLayer {
    mx::array input_layernorm{0.0f};
    mx::array post_attention_layernorm{0.0f};
    LinearWeight kv_proj;      // fused [k_proj (512); v_proj (512)] for update_context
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
    std::vector<DrafterLayer> layers; // 5 layers
    mx::array norm{0.0f};

    // Stage-sliced heads (0=plan, 1=abc, 2=music)
    LinearWeight head_plan;
    LinearWeight head_abc;
    LinearWeight head_music;

    QuantizedEmbedding markov_w1; // [280845, 256]
    LinearWeight markov_w2_plan;
    LinearWeight markov_w2_abc;
    LinearWeight markov_w2_music;

    void update_context(
        const mx::array& taps_cat,
        int ctx_offset,
        std::vector<DrafterCtxCache>& ctx_caches) const {
        int B = taps_cat.shape(0);
        int S = taps_cat.shape(1);
        auto fused = fp32_rms_norm(fc.forward(taps_cat), hidden_norm);
        for (size_t l = 0; l < layers.size(); ++l) {
            const auto& lyr = layers[l];
            auto kv = mx::split(lyr.kv_proj.forward(fused), 2, -1);
            auto k = mx::reshape(kv[0], {B, S, 2, 256});
            auto v = mx::reshape(kv[1], {B, S, 2, 256});
            k = mx::transpose(fp32_rms_norm(k, lyr.k_norm), {0, 2, 1, 3});
            v = mx::transpose(v, {0, 2, 1, 3});
            k = mx::fast::rope(k, 256, false, 1e7f, 1.0f, ctx_offset);
            ctx_caches[l].append_committed(k, v);
        }
    }

    mx::array forward_block_hidden(
        int32_t pending_token_id,
        int n_cached,
        std::vector<DrafterCtxCache>& ctx_caches) const {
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
        mx::array block_ids(blk, {1, DRAFTER_BLOCK_SIZE}, mx::int32);
        mx::array h = embed_tokens.lookup(block_ids);

        for (size_t l = 0; l < layers.size(); ++l) {
            const auto& lyr = layers[l];
            auto h_in = fp32_rms_norm(h, lyr.input_layernorm);
            auto qkv = mx::split(lyr.qkv_proj.forward(h_in), mx::Shape{2048, 2560}, -1);
            auto q = mx::reshape(qkv[0], {1, DRAFTER_BLOCK_SIZE, 8, 256});
            auto k_blk = mx::reshape(qkv[1], {1, DRAFTER_BLOCK_SIZE, 2, 256});
            auto v_blk = mx::reshape(qkv[2], {1, DRAFTER_BLOCK_SIZE, 2, 256});

            q = mx::transpose(fp32_rms_norm(q, lyr.q_norm), {0, 2, 1, 3});
            k_blk = mx::transpose(fp32_rms_norm(k_blk, lyr.k_norm), {0, 2, 1, 3});
            v_blk = mx::transpose(v_blk, {0, 2, 1, 3});

            q = mx::fast::rope(q, 256, false, 1e7f, 1.0f, n_cached);
            k_blk = mx::fast::rope(k_blk, 256, false, 1e7f, 1.0f, n_cached);

            auto [K, V] = ctx_caches[l].with_block(k_blk, v_blk);
            // Bidirectional over the 8-token block + all committed context tokens!
            auto attn = mx::fast::scaled_dot_product_attention(q, K, V, 0.0625f, -1, "");
            attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {1, DRAFTER_BLOCK_SIZE, 2048});
            h = mx::add(h, lyr.o_proj.forward(attn));

            auto h_post = fp32_rms_norm(h, lyr.post_attention_layernorm);
            auto gu = mx::split(lyr.gate_up_proj.forward(h_post), 2, -1);
            h = mx::add(h, lyr.down_proj.forward(swiglu_fused(gu[0], gu[1])));
        }
        return fp32_rms_norm(h, norm); // [1, 8, 2048]
    }
};

// ---- Complete Looped Qwen3.5 + DSpark Engine -------------------------------

class AceLoopedLmEngine {
public:
    AceLoopedLmEngine(const fs::path& flash_dir, int weight_bits, int loop_depth)
        : loop_depth_(std::clamp(loop_depth, 1, 3)) {
        load_music_vocab_tables();
        load_target_lm(flash_dir / "lm", weight_bits);
        fs::path drafter_dir = flash_dir / "drafter";
        if (fs::is_directory(drafter_dir) && fs::is_regular_file(drafter_dir / "model.safetensors")) {
            load_drafter(drafter_dir);
        }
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
                drafter_->update_context(taps, n_cached_, drafter_caches_);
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
                drafter_->update_context(taps, n_cached_, drafter_caches_);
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
            cap = (stage == ACE_LM_STAGE_MUSIC) ? 4 : 7;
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

        while (static_cast<int>(emitted.size()) < max_new) {
            if (cancel_cb && cancel_cb(cancel_user_data) != 0) {
                throw std::runtime_error("Generation cancelled");
            }
            if (n_cached_ + cap + 2 >= LOOP_MAX_CONTEXT) {
                break;
            }
            rounds++;

            if (!drafter_.has_value()) {
                // Fallback single-token AR step if drafter weights are absent
                mx::array id_arr(&pending_token_, {1, 1}, mx::int32);
                auto [logits_opt, _] = forward_target(id_arr, /*speculative_verify=*/false, stage);
                auto logits_2d = mx::reshape(*logits_opt, {1, target_head_vocab(stage)});
                auto pen_logits = metal_ops::fused_penalize_rows_device(
                    logits_2d, stage_history_, std::nullopt, 0, penalty, window, 0);
                auto probs = truncate_probs_exact(
                    mx::softmax(mx::multiply(pen_logits, mx::array(1.0f / temp, mx::float32)), -1, true),
                    top_p, top_k);
                auto choice_arr = sample_from_probs(mx::squeeze(probs, 0), rng.next());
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

            // ---- Single-Sync Speculative Round (Drafter Block + Target Verify + Leviathan/Chen Accept) ----
            int prev_kv_offsets[64];
            for (size_t v = 0; v < logical_caches_.size(); ++v) {
                prev_kv_offsets[v] = logical_caches_[v].kv.offset;
            }

            const int V_stage = target_head_vocab(stage);
            const LinearWeight& draft_head = get_drafter_head(stage);
            const LinearWeight& draft_markov_w2 = get_drafter_markov_w2(stage);

            // 1. Parallel 8-slot Drafter backbone
            mx::array blk_hidden = drafter_->forward_block_hidden(pending_token_, n_cached_, drafter_caches_);
            mx::array head_hidden = mx::squeeze(mx::slice(blk_hidden, {0, 0, 0}, {1, cap, 2048}), 0); // [cap, 2048]
            mx::array base_logits = draft_head.forward(head_hidden); // [cap, V_stage]

            // 2. Sequential Rank-256 Markov + Window Penalty + Exact Top-K/Top-P entirely in the GPU graph!
            std::vector<mx::array> draft_choices_vec;
            std::vector<mx::array> draft_target_vec;
            std::vector<mx::array> q_rows;
            draft_choices_vec.reserve(cap);
            draft_target_vec.reserve(cap);
            q_rows.reserve(cap);

            mx::array prev_target(&pending_token_, {1}, mx::int32);
            for (int i = 0; i < cap; ++i) {
                mx::array row_base = mx::slice(base_logits, {i, 0}, {i + 1, V_stage}); // [1, V_stage]
                mx::array m_hidden = drafter_->markov_w1.lookup(prev_target);          // [1, 256]
                mx::array m_bias = draft_markov_w2.forward(m_hidden);                  // [1, V_stage]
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
                    top_p, top_k); // [1, V_stage]
                mx::array q_1d = mx::squeeze(q_i, 0);
                mx::array choice_i = sample_from_probs(q_1d, rng.next()); // [1] stage index
                mx::array target_i = stage_indices_to_target_ids_gpu(stage, choice_i); // [1] target id

                draft_choices_vec.push_back(choice_i);
                draft_target_vec.push_back(target_i);
                q_rows.push_back(q_1d);
                prev_target = target_i;
            }

            mx::array draft_choices = (cap == 1) ? draft_choices_vec[0] : mx::concatenate(draft_choices_vec, 0); // [cap]
            mx::array draft_targets = (cap == 1) ? draft_target_vec[0] : mx::concatenate(draft_target_vec, 0);   // [cap]
            mx::array q_probs = mx::stack(q_rows, 0); // [cap, V_stage]

            // 3. Target Verify Forward on `[pending, d_0, ..., d_{cap-1}]` (`width = 1 + cap`)
            mx::array pending_arr(&pending_token_, {1}, mx::int32);
            mx::array verify_ids = mx::reshape(mx::concatenate({pending_arr, draft_targets}, 0), {1, 1 + cap});
            auto [v_logits_opt, v_taps] = forward_target(verify_ids, /*speculative_verify=*/true, stage);
            mx::array v_logits = mx::squeeze(*v_logits_opt, 0); // [1 + cap, V_stage]

            mx::array v_pen = metal_ops::fused_penalize_rows_device(
                v_logits, stage_history_, draft_choices, cap, penalty, window, 0);
            mx::array p_probs = truncate_probs_exact(
                mx::softmax(mx::multiply(v_pen, mx::array(1.0f / temp, mx::float32)), -1, true),
                top_p, top_k); // [1 + cap, V_stage]

            // 4. Leviathan/Chen Speculative Acceptance + Replacement Sampling in ONE Single Device Sync!
            mx::array p_draft = mx::slice(p_probs, {0, 0}, {cap, V_stage});
            mx::array idx_col = mx::expand_dims(draft_choices, -1); // [cap, 1]
            mx::array p_sel = mx::squeeze(mx::take_along_axis(p_draft, idx_col, -1), -1); // [cap]
            mx::array q_sel = mx::squeeze(mx::take_along_axis(q_probs, idx_col, -1), -1); // [cap]

            mx::array ratios = mx::minimum(
                mx::array(1.0f, mx::float32),
                mx::divide(p_sel, mx::maximum(q_sel, mx::array(1e-9f, mx::float32))));
            mx::array u_rand = mx::random::uniform({cap}, mx::float32, rng.next());
            mx::array accepted_mask = mx::astype(mx::less(u_rand, ratios), mx::int32); // [cap]
            mx::array prefix_ok = mx::cumprod(accepted_mask, 0);
            mx::array n_acc_arr = mx::sum(prefix_ok); // scalar int32 in [0 .. cap]

            // Gather p[n_acc] on device and subtract q[min(n_acc, cap-1)] when n_acc < cap
            mx::array n_acc_1d = mx::reshape(n_acc_arr, {1});
            mx::array p_at_n = mx::squeeze(mx::take(p_probs, n_acc_1d, 0), 0); // [V_stage]
            mx::array q_idx_1d = mx::minimum(n_acc_1d, mx::array(cap - 1, mx::int32));
            mx::array q_at_n = mx::squeeze(mx::take(q_probs, q_idx_1d, 0), 0); // [V_stage]
            mx::array resid = mx::maximum(mx::subtract(p_at_n, q_at_n), mx::array(0.0f, mx::float32));
            mx::array resid_norm = mx::divide(resid, mx::maximum(mx::sum(resid), mx::array(1e-9f, mx::float32)));
            mx::array all_accepted = mx::equal(n_acc_arr, mx::array(cap, mx::int32));
            mx::array repl_dist = mx::where(all_accepted, p_at_n, resid_norm);

            mx::array repl_choice_arr = sample_from_probs(repl_dist, rng.next());
            mx::array repl_target_arr = stage_indices_to_target_ids_gpu(stage, repl_choice_arr);

            // Single GPU-to-CPU sync for the entire speculative round!
            mx::eval(std::vector<mx::array>{
                n_acc_arr, draft_choices, draft_targets, repl_choice_arr, repl_target_arr, v_taps});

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
            for (size_t v = 0; v < logical_caches_.size(); ++v) {
                logical_caches_[v].commit_verify(keep, prev_kv_offsets[v]);
            }
            auto kept_taps = mx::slice(v_taps, {0, 0, 0}, {1, keep, 10240});
            drafter_->update_context(kept_taps, n_cached_, drafter_caches_);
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

            // Periodically materialize cache slices to bound lazy MLX graph depth
            if ((rounds & 7) == 0) {
                eval_all_caches();
            }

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
    std::vector<DrafterCtxCache> drafter_caches_;
    std::vector<int32_t> stage_history_;
    int n_cached_ = 0;
    int32_t pending_token_ = 0;
    bool has_active_session_ = false;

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
                gdn.in_proj_qkvz = fuse_linears({qkv, z});

                auto b = load_linear(wmap, p + ".linear_attn.in_proj_b", qbits_if_dense);
                auto a = load_linear(wmap, p + ".linear_attn.in_proj_a", qbits_if_dense);
                gdn.in_proj_ba = fuse_linears({b, a});

                gdn.out_proj = load_linear(wmap, p + ".linear_attn.out_proj", qbits_if_dense);
                mx::array cw = must_get(wmap, p + ".linear_attn.conv1d.weight");
                if (cw.shape(1) == 1 && cw.shape(2) == 4) {
                    cw = mx::contiguous(mx::swapaxes(cw, 1, 2));
                }
                gdn.conv1d_weight = cw;
                gdn.conv1d_w_s1 = mx::contiguous(mx::transpose(cw, {2, 1, 0})); // [1, 4, 6144]
                gdn.dt_bias = must_get(wmap, p + ".linear_attn.dt_bias");
                gdn.A_log = must_get(wmap, p + ".linear_attn.A_log");
                gdn.norm_weight = must_get(wmap, p + ".linear_attn.norm.weight"); // direct w!

                erase_linear_keys(wmap, p + ".linear_attn.in_proj_qkv");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_z");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_b");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_a");
                erase_linear_keys(wmap, p + ".linear_attn.out_proj");

                gdn.in_proj_qkvz.collect_eval(to_eval);
                gdn.in_proj_ba.collect_eval(to_eval);
                gdn.out_proj.collect_eval(to_eval);
                to_eval.push_back(gdn.conv1d_weight);
                to_eval.push_back(gdn.conv1d_w_s1);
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

    void load_drafter(const fs::path& drafter_dir) {
        auto [dmap, _dmeta] = mx::load_safetensors((drafter_dir / "model.safetensors").string());
        // Enforce 8-bit quantization floor on DSpark drafter!
        constexpr int DRAFT_BITS = 8;

        DSparkDrafterModel dm;
        dm.embed_tokens = load_embedding(dmap, "embed_tokens", DRAFT_BITS);
        dm.fc = load_linear(dmap, "fc", DRAFT_BITS);
        dm.hidden_norm = must_get(dmap, "hidden_norm.weight");
        dm.norm = must_get(dmap, "norm.weight");
        erase_linear_keys(dmap, "embed_tokens");
        erase_linear_keys(dmap, "fc");

        LinearWeight full_lm_head = load_linear(dmap, "lm_head", DRAFT_BITS);
        erase_linear_keys(dmap, "lm_head");
        dm.head_plan = slice_linear_range(full_lm_head, 0, LM_PLAN_VOCAB);
        dm.head_abc = slice_linear_range(full_lm_head, 0, LM_ABC_VOCAB);
        dm.head_music = slice_linear_rows(full_lm_head, music_stage_to_target_);

        dm.markov_w1 = load_embedding(dmap, "markov_head.markov_w1", DRAFT_BITS);
        LinearWeight full_mw2 = load_linear(dmap, "markov_head.markov_w2", DRAFT_BITS);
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
        for (int i = 0; i < 5; ++i) {
            std::string p = "layers." + std::to_string(i);
            auto& lyr = dm.layers[i];
            lyr.input_layernorm = must_get(dmap, p + ".input_layernorm.weight");
            lyr.post_attention_layernorm = must_get(dmap, p + ".post_attention_layernorm.weight");

            auto qp = load_linear(dmap, p + ".self_attn.q_proj", DRAFT_BITS);
            auto kp = load_linear(dmap, p + ".self_attn.k_proj", DRAFT_BITS);
            auto vp = load_linear(dmap, p + ".self_attn.v_proj", DRAFT_BITS);
            lyr.kv_proj = fuse_linears({kp, vp});
            lyr.qkv_proj = fuse_linears({qp, kp, vp});
            lyr.o_proj = load_linear(dmap, p + ".self_attn.o_proj", DRAFT_BITS);
            lyr.q_norm = must_get(dmap, p + ".self_attn.q_norm.weight");
            lyr.k_norm = must_get(dmap, p + ".self_attn.k_norm.weight");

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

            lyr.kv_proj.collect_eval(to_eval);
            lyr.qkv_proj.collect_eval(to_eval);
            lyr.o_proj.collect_eval(to_eval);
            lyr.gate_up_proj.collect_eval(to_eval);
            lyr.down_proj.collect_eval(to_eval);
            to_eval.push_back(lyr.input_layernorm);
            to_eval.push_back(lyr.post_attention_layernorm);
            to_eval.push_back(lyr.q_norm);
            to_eval.push_back(lyr.k_norm);
        }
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

    void init_session_caches() {
        int n_logical = 16 + 8 * loop_depth_;
        logical_caches_.resize(n_logical);
        for (int v = 0; v < n_logical; ++v) {
            int phys = logical_to_physical(v);
            logical_caches_[v].is_linear = phys_layers_[phys].is_linear;
        }
        if (drafter_.has_value()) {
            drafter_caches_.resize(5);
        }
    }

    void reset_session_state() {
        for (auto& c : logical_caches_) c.reset();
        for (auto& dc : drafter_caches_) dc.reset();
        stage_history_.clear();
        n_cached_ = 0;
        pending_token_ = 0;
        has_active_session_ = false;
    }

    void eval_all_caches() {
        std::vector<mx::array> arrs;
        arrs.reserve(logical_caches_.size() * 2 + 10);
        for (const auto& c : logical_caches_) c.collect_eval(arrs);
        for (const auto& dc : drafter_caches_) dc.collect_eval(arrs);
        if (!arrs.empty()) mx::eval(arrs);
    }

    std::pair<std::optional<mx::array>, mx::array> forward_target(
        const mx::array& token_ids,
        bool speculative_verify,
        std::optional<int32_t> score_stage) {
        int B = token_ids.shape(0);
        int S = token_ids.shape(1);
        mx::array h = embed_tokens_.lookup(token_ids);

        int n_logical = 16 + 8 * loop_depth_;
        int core_end = 8 + 8 * loop_depth_;
        int loop_start_pos = 0;
        std::optional<mx::array> loop_write;

        auto tap_list = tap_indices_for_depth();
        std::vector<mx::array> captured_taps;
        captured_taps.reserve(tap_list.size());
        size_t next_tap_ptr = 0;

        for (int v = 0; v < n_logical; ++v) {
            int phys = logical_to_physical(v);
            if (v == 3) {
                // PositionTap before logical 3!
                loop_start_pos = logical_caches_[3].kv.offset;
            }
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

            h = phys_layers_[phys].forward(h, logical_caches_[v], speculative_verify);

            if (next_tap_ptr < tap_list.size() && v == tap_list[next_tap_ptr]) {
                captured_taps.push_back(h);
                next_tap_ptr++;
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
