#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <list>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "acemusic_mlx.h"
#include "kernels_metal.hpp"

namespace acemusic {

namespace fs = std::filesystem;

constexpr int DIT_WINDOW_FRAMES = 768;
constexpr int DIT_LATENT_DIM = 128;

// ---- Causal BF16 Text Tower (`prompt_encoder` & `lyrics_encoder`, hidden=1024) ---

struct TextTowerGdnLayer {
    LinearWeight in_proj_qkvzba;   // fused [qkv(6144); z(2048); b(16); a(16)] -> [8224, 1024] BF16
    LinearWeight out_proj;         // [1024, 2048] BF16
    mx::array conv1d_weight_2d{0.0f}; // [6144, 4] BF16
    mx::array A_log{0.0f};            // [16] BF16
    mx::array dt_bias{0.0f};          // [16] BF16
    mx::array norm_weight{0.0f};      // [128] BF16

    mx::array forward(const mx::array& x_2d, const mx::array& zero_state) const {
        int S = x_2d.shape(0);
        auto qkvzba = in_proj_qkvzba.forward(x_2d); // [S, 8224] BF16
        auto prep = metal_ops::fused_dit_conv4_gdn_prep(
            qkvzba, conv1d_weight_2d, A_log, dt_bias, /*reverse_dir=*/false, S, /*need_refiner=*/false, 1);
        auto gdu = mx::fast::gated_delta_update(prep[0], prep[1], prep[2], prep[3], prep[4], zero_state);
        auto gated = metal_ops::fused_gated_rmsnorm_silu_strided(
            gdu[0], norm_weight, qkvzba, /*reverse_dir=*/false, S, 1); // [S, 2048] BF16
        return out_proj.forward(gated); // [S, 1024] BF16
    }
};

struct TextTowerFullAttnLayer {
    LinearWeight qkv_proj; // [4096 + 512 + 512 = 5120, 1024] BF16
    LinearWeight o_proj;   // [1024, 2048] BF16
    mx::array q_norm{0.0f}; // OffsetRMSNorm [256] BF16
    mx::array k_norm{0.0f}; // OffsetRMSNorm [256] BF16

    mx::array forward(const mx::array& x_2d) const {
        int L = x_2d.shape(0);
        auto qkv = qkv_proj.forward(x_2d); // [L, 5120] BF16
        auto [q, k, v] = metal_ops::fused_full_attn_qkv_prep_rope(qkv, q_norm, k_norm);
        auto attn = mx::fast::scaled_dot_product_attention(q, k, v, 0.0625f, -1, L > 1 ? "causal" : "");
        return o_proj.forward(metal_ops::fused_full_attn_transpose_gate(attn, qkv));
    }
};

struct TextTowerLayer {
    bool is_linear = false;
    mx::array input_layernorm{0.0f};
    mx::array post_attention_layernorm{0.0f};
    std::optional<TextTowerGdnLayer> linear_attn;
    std::optional<TextTowerFullAttnLayer> self_attn;
    LinearWeight gate_up_proj; // [3584 * 2 = 7168, 1024] BF16
    LinearWeight down_proj;    // [1024, 3584] BF16

    std::pair<mx::array, mx::array> forward_fused(
        const mx::array& x_2d,
        const mx::array& norm_in,
        const mx::array& next_norm_w,
        const mx::array& zero_state) const {
        auto r = is_linear ? linear_attn->forward(norm_in, zero_state) : self_attn->forward(norm_in);
        auto [h, h_post] = metal_ops::fused_add_offset_rmsnorm(x_2d, r, post_attention_layernorm);
        auto act = metal_ops::fused_split_swiglu(gate_up_proj.forward(h_post));
        auto mlp_out = down_proj.forward(act);
        return metal_ops::fused_add_offset_rmsnorm(h, mlp_out, next_norm_w);
    }
};

struct CausalTextTower {
    QuantizedEmbedding embed_tokens;
    std::vector<TextTowerLayer> layers; // 24 layers (100% lossless BF16!)
    mx::array final_norm{0.0f};

    mx::array encode(const std::vector<int32_t>& token_ids, const mx::array& zero_state) const {
        int L = static_cast<int>(token_ids.size());
        mx::array ids(token_ids.data(), {L}, mx::int32);
        mx::array h = embed_tokens.lookup(ids); // [L, 1024] BF16
        mx::array norm_in = metal_ops::fused_offset_rms_norm(h, layers[0].input_layernorm);
        const size_t n = layers.size();
        for (size_t i = 0; i < n; ++i) {
            const mx::array& next_w = (i + 1 < n) ? layers[i + 1].input_layernorm : final_norm;
            auto [next_h, next_norm] = layers[i].forward_fused(h, norm_in, next_w, zero_state);
            h = std::move(next_h);
            norm_in = std::move(next_norm);
        }
        return norm_in; // [L, 1024] BF16 (already final_norm'd!)
    }
};

// ---- 2B Bidirectional DiT Backbone (`model.transformer`, hidden=2048) -------

struct DitRefinerConstants {
    mx::array key{0.0f};   // [1, heads, 16, head_dim] BF16
    mx::array value{0.0f}; // [1, heads, 16, head_dim] BF16
    float scale = 0.0f;
    int heads = 16;
    int head_dim = 128;
};

struct DitBidirGdnLayer {
    LinearWeight in_proj_qkvzba;      // fused [qkv(6144); z(2048); b(16); a(16)] -> [8224, 2048] BF16
    LinearWeight out_proj;            // [2048, 2048] BF16
    mx::array conv1d_weight_2d{0.0f}; // [6144, 4] BF16 (forward tap order)
    mx::array A_log{0.0f};            // [16] BF16
    mx::array dt_bias{0.0f};          // [16] BF16
    mx::array norm_weight{0.0f};      // [128] BF16

    std::pair<mx::array, mx::array> forward(
        const mx::array& x_2d,
        bool reverse_dir,
        int valid_end,
        bool need_refiner,
        const mx::array& zero_state,
        int b_cfg = 1) const {
        auto qkvzba = in_proj_qkvzba.forward(x_2d); // [B_cfg * L, 8224] BF16
        auto prep = metal_ops::fused_dit_conv4_gdn_prep(
            qkvzba, conv1d_weight_2d, A_log, dt_bias, reverse_dir, valid_end, need_refiner, b_cfg);
        auto gdu = mx::fast::gated_delta_update(prep[0], prep[1], prep[2], prep[3], prep[4], zero_state);
        auto gated = metal_ops::fused_gated_rmsnorm_silu_strided(
            gdu[0], norm_weight, qkvzba, reverse_dir, valid_end, b_cfg); // [B_cfg * L, 2048] BF16
        mx::array out = out_proj.forward(gated); // [B_cfg * L, 2048] BF16
        mx::array q_ref = need_refiner ? prep[5] : mx::array(0.0f);
        return {out, q_ref};
    }

    std::pair<mx::array, mx::array> forward_fused_addmm(
        const mx::array& x_2d,
        const mx::array& norm_in,
        bool reverse_dir,
        int valid_end,
        bool need_refiner,
        const mx::array& zero_state,
        int b_cfg = 1) const {
        auto qkvzba = in_proj_qkvzba.forward(norm_in); // [B_cfg * L, 8224] BF16
        auto prep = metal_ops::fused_dit_conv4_gdn_prep(
            qkvzba, conv1d_weight_2d, A_log, dt_bias, reverse_dir, valid_end, need_refiner, b_cfg);
        auto gdu = mx::fast::gated_delta_update(prep[0], prep[1], prep[2], prep[3], prep[4], zero_state);
        auto gated = metal_ops::fused_gated_rmsnorm_silu_strided(
            gdu[0], norm_weight, qkvzba, reverse_dir, valid_end, b_cfg); // [B_cfg * L, 2048] BF16
        mx::array h0 = metal_ops::m4_bf16_addmm_notg(gated, out_proj.weight, x_2d);
        mx::array q_ref = need_refiner ? prep[5] : mx::array(0.0f);
        return {h0, q_ref};
    }
};

struct DitFullAttnLayer {
    LinearWeight qkv_proj; // [4096 + 512 + 512 = 5120, 2048] BF16
    LinearWeight o_proj;   // [2048, 2048] BF16
    mx::array q_norm{0.0f};
    mx::array k_norm{0.0f};

    std::pair<mx::array, mx::array> forward(
        const mx::array& x_2d,
        const std::optional<mx::array>& attn_mask,
        bool need_query,
        int b_cfg = 1) const {
        auto qkv = qkv_proj.forward(x_2d); // [B_cfg * L, 5120] BF16
        auto [q, k, v] = metal_ops::fused_full_attn_qkv_prep_rope(qkv, q_norm, k_norm, b_cfg);

        mx::array attn = attn_mask.has_value()
            ? mx::fast::scaled_dot_product_attention(q, k, v, 0.0625f, -1, "", *attn_mask)
            : mx::fast::scaled_dot_product_attention(q, k, v, 0.0625f, -1, "");
        mx::array out = o_proj.forward(metal_ops::fused_full_attn_transpose_gate(attn, qkv)); // [B_cfg * L, 2048] BF16
        mx::array rq = need_query ? q : mx::array(0.0f);
        return {out, rq};
    }

    std::pair<mx::array, mx::array> forward_fused_addmm(
        const mx::array& x_2d,
        const mx::array& norm_in,
        const std::optional<mx::array>& attn_mask,
        bool need_query,
        int b_cfg = 1) const {
        auto qkv = qkv_proj.forward(norm_in); // [B_cfg * L, 5120] BF16
        auto [q, k, v] = metal_ops::fused_full_attn_qkv_prep_rope(qkv, q_norm, k_norm, b_cfg);
        mx::array attn = attn_mask.has_value()
            ? mx::fast::scaled_dot_product_attention(q, k, v, 0.0625f, -1, "", *attn_mask)
            : mx::fast::scaled_dot_product_attention(q, k, v, 0.0625f, -1, "");
        auto gated = metal_ops::fused_full_attn_transpose_gate(attn, qkv);
        mx::array h0 = metal_ops::m4_bf16_addmm_notg(gated, o_proj.weight, x_2d);
        mx::array rq = need_query ? q : mx::array(0.0f);
        return {h0, rq};
    }
};

struct DitBackboneLayer {
    bool is_linear = false;
    int index = 0;
    mx::array input_layernorm{0.0f};
    mx::array post_attention_layernorm{0.0f};
    std::optional<DitBidirGdnLayer> linear_attn;
    std::optional<DitFullAttnLayer> self_attn;
    std::optional<DitRefinerConstants> refiner;
    LinearWeight gate_up_proj; // [12288, 2048] BF16
    LinearWeight down_proj;    // [2048, 6144] BF16

    // Pipelined layer step: consumes pre-normalized `norm_in` and fuses trailing ResidualAdd with
    // `next_norm_w` (returning `{next_seq, next_norm_in}`). Supports B_cfg = 1 or 2!
    std::pair<mx::array, mx::array> forward_fused(
        const mx::array& x_2d,
        const mx::array& norm_in,
        const mx::array& next_norm_w,
        const std::optional<mx::array>& attn_mask,
        int audio_start,
        int valid_end,
        const mx::array& zero_state,
        bool use_metal4,
        int tail_audio_frames = 0,
        int b_cfg = 1) const {
        bool has_ref = refiner.has_value();
        mx::array h{0.0f};
        mx::array h_post{0.0f};

        auto slice_tail = [&](mx::array& a, mx::array& b) {
            if (tail_audio_frames <= 0) return;
            int L_per = a.shape(0) / b_cfg;
            if (b_cfg == 1) {
                a = mx::slice(a, {L_per - tail_audio_frames, 0}, {L_per, 2048});
                b = mx::slice(b, {L_per - tail_audio_frames, 0}, {L_per, 2048});
            } else {
                a = mx::reshape(
                    mx::slice(mx::reshape(a, {b_cfg, L_per, 2048}), {0, L_per - tail_audio_frames, 0}, {b_cfg, L_per, 2048}),
                    {b_cfg * tail_audio_frames, 2048});
                b = mx::reshape(
                    mx::slice(mx::reshape(b, {b_cfg, L_per, 2048}), {0, L_per - tail_audio_frames, 0}, {b_cfg, L_per, 2048}),
                    {b_cfg * tail_audio_frames, 2048});
            }
        };

        if (use_metal4 && !down_proj.quantized) {
            mx::array h0{0.0f};
            mx::array query{0.0f};
            if (!is_linear) {
                auto res = self_attn->forward_fused_addmm(x_2d, norm_in, attn_mask, has_ref, b_cfg);
                h0 = std::move(res.first);
                query = std::move(res.second);
            } else {
                bool is_odd = ((index % 2) == 1);
                auto res = linear_attn->forward_fused_addmm(x_2d, norm_in, is_odd, valid_end, has_ref, zero_state, b_cfg);
                h0 = std::move(res.first);
                query = std::move(res.second);
            }
            if (has_ref) {
                auto p = metal_ops::fused_dit_refiner_h0_rmsnorm(
                    h0, query, refiner->key, refiner->value,
                    post_attention_layernorm, refiner->scale, audio_start, valid_end, is_linear, b_cfg);
                h = std::move(p.first);
                h_post = std::move(p.second);
            } else {
                h = std::move(h0);
                h_post = metal_ops::fused_offset_rms_norm(h, post_attention_layernorm);
            }

            slice_tail(h, h_post);
            auto act = metal_ops::fused_split_swiglu(gate_up_proj.forward(h_post));
            mx::array next_seq = metal_ops::m4_bf16_addmm_notg(act, down_proj.weight, h);
            mx::array next_norm = metal_ops::fused_offset_rms_norm(next_seq, next_norm_w);
            return {std::move(next_seq), std::move(next_norm)};
        }

        // Portable M1-M4 path (or custom Metal disabled)
        mx::array update{0.0f};
        mx::array query{0.0f};
        if (!is_linear) {
            auto res = self_attn->forward(norm_in, attn_mask, has_ref, b_cfg);
            update = std::move(res.first);
            query = std::move(res.second);
        } else {
            bool is_odd = ((index % 2) == 1);
            auto res = linear_attn->forward(norm_in, is_odd, valid_end, has_ref, zero_state, b_cfg);
            update = std::move(res.first);
            query = std::move(res.second);
        }

        auto p = has_ref
            ? metal_ops::fused_dit_refiner_add_rmsnorm(
                  x_2d, update, query, refiner->key, refiner->value,
                  post_attention_layernorm, refiner->scale, audio_start, valid_end, is_linear, b_cfg)
            : metal_ops::fused_add_offset_rmsnorm(x_2d, update, post_attention_layernorm);
        h = std::move(p.first);
        h_post = std::move(p.second);

        slice_tail(h, h_post);
        auto act = metal_ops::fused_split_swiglu(gate_up_proj.forward(h_post));
        auto mlp_out = down_proj.forward(act);
        return metal_ops::fused_add_offset_rmsnorm(h, mlp_out, next_norm_w);
    }
};

struct DitPreparedCondition {
    mx::array text{0.0f}; // [L_text, 2048] BF16
    mx::array null{0.0f}; // [L_text, 2048] BF16
};

// ---- Complete AceMusicFlashDiT Flow-Matching Engine ------------------------

class AceDitEngine {
public:
    // Compiled backbone functions capture this engine's immutable weights.
    AceDitEngine(const AceDitEngine&) = delete;
    AceDitEngine& operator=(const AceDitEngine&) = delete;
    AceDitEngine(AceDitEngine&&) = delete;
    AceDitEngine& operator=(AceDitEngine&&) = delete;

    AceDitEngine(
        const fs::path& dit_dir,
        bool text_encoders_on_demand = false,
        bool has_metal4_tensor_ops = false)
        : weights_path_(dit_dir / "weights.safetensors"),
          on_demand_text_(text_encoders_on_demand),
          use_metal4_(has_metal4_tensor_ops) {
        auto [wmap, _meta] = mx::load_safetensors(weights_path_.string());

        zero_gdn_state_ = mx::zeros({1, 16, 128, 128}, mx::float32);
        zero_gdn_state_2x_ = mx::zeros({2, 16, 128, 128}, mx::float32);

        if (!on_demand_text_) {
            // Lossless BF16 resident text encoders (faster than 4-bit AND eliminates 11.7 dB SNR loss!)
            prompt_encoder_.emplace();
            lyrics_encoder_.emplace();
            load_text_tower(wmap, "prompt_encoder", *prompt_encoder_);
            load_text_tower(wmap, "lyrics_encoder", *lyrics_encoder_);
        } else {
            // Drop lazy handles so low-RAM Macs load BF16 text encoders on-demand & release immediately
            for (auto it = wmap.begin(); it != wmap.end(); ) {
                if (it->first.rfind("prompt_encoder.", 0) == 0 ||
                    it->first.rfind("lyrics_encoder.", 0) == 0) {
                    it = wmap.erase(it);
                } else {
                    ++it;
                }
            }
        }

        prompt_null_emb_ = must_get(wmap, "prompt_null_emb"); // [1, 1024] BF16
        lyrics_null_emb_ = must_get(wmap, "lyrics_null_emb"); // [1, 1024] BF16
        silence_latents_ = mx::squeeze(must_get(wmap, "silence_latents"), 0); // [10000, 128] F32
        vocal_null_token_ = mx::reshape(must_get(wmap, "model.vocal_ref_encoder.null_token"), {1, 2048});

        music_token_embed_ = must_get(wmap, "model.embeddings.ace_music_token_embed.weight"); // [32768, 512]
        music_token_proj_t_ = mx::contiguous(
            mx::swapaxes(must_get(wmap, "model.embeddings.ace_music_token_proj.weight"), -1, -2)); // [512, 2048]
        mask_embed_ = must_get(wmap, "model.embeddings.mask_embed.weight"); // [2, 2048]
        time_embed_ = must_get(wmap, "model.embeddings.time_embed.weight"); // [4096, 2048]

        prompt_proj_ = load_linear(wmap, "model.prompt_proj", 0);
        lyric_proj_ = load_linear(wmap, "model.lyric_proj", 0);
        target_proj_ = load_linear(wmap, "model.target_proj", 0);
        src_proj_ = load_linear(wmap, "model.src_proj", 0);

        // proj_in.weight is [2048, 8192, 1] -> squeeze axis 2 to [2048, 8192]
        // Split into dynamic target [2048, 2048] and window-invariant static [2048, 6144] (skips 75% GEMM + 12.6MB concat/NFE!)
        proj_in_.weight = mx::contiguous(mx::squeeze(must_get(wmap, "model.proj_in.weight"), -1));
        proj_in_.bias = must_get(wmap, "model.proj_in.bias");
        proj_in_target_w_ = mx::contiguous(mx::slice(proj_in_.weight, {0, 0}, {2048, 2048}));
        proj_in_target_w_t_ = mx::contiguous(mx::swapaxes(proj_in_target_w_, -1, -2));
        proj_in_static_w_f32_t_ = mx::contiguous(
            mx::astype(mx::swapaxes(mx::slice(proj_in_.weight, {0, 2048}, {2048, 8192}), -1, -2), mx::float32));
        prompt_null_proj_ = mx::contiguous(prompt_proj_.forward(prompt_null_emb_));
        lyrics_null_proj_ = mx::contiguous(lyric_proj_.forward(lyrics_null_emb_));

        t_mlp_0_ = load_linear(wmap, "model.t_embed.mlp.0", 0);
        t_mlp_2_ = load_linear(wmap, "model.t_embed.mlp.2", 0);
        final_norm_ = must_get(wmap, "model.final_norm.weight");

        // CRITICAL: proj_out.weight is ConvTranspose1d [in=2048, out=2048, patch=1] -> multiplied WITHOUT .T!
        proj_out_weight_ = mx::contiguous(mx::squeeze(must_get(wmap, "model.proj_out.weight"), -1));
        proj_out_bias_ = must_get(wmap, "model.proj_out.bias");
        flow_head_ = load_linear(wmap, "model.flow_head", 0);

        // Precompute sinusoidal frequencies `exp(-ln(10000) * k / 128)` for k in 0..127
        std::vector<float> freqs(128);
        for (int k = 0; k < 128; ++k) {
            freqs[k] = std::exp(-std::log(10000.0f) * static_cast<float>(k) / 128.0f);
        }
        sin_freqs_ = mx::array(freqs.data(), {128}, mx::float32);

        // Load 24 unquantized BF16 2B DiT backbone layers (fused qkvzba & gate_up!)
        backbone_layers_.resize(24);
        std::vector<mx::array> to_eval = {
            zero_gdn_state_, zero_gdn_state_2x_, prompt_null_emb_, lyrics_null_emb_,
            prompt_null_proj_, lyrics_null_proj_, silence_latents_, vocal_null_token_,
            music_token_embed_, music_token_proj_t_, mask_embed_, time_embed_,
            proj_in_.weight, *proj_in_.bias, proj_in_target_w_, proj_in_target_w_t_, proj_in_static_w_f32_t_,
            final_norm_, proj_out_weight_, proj_out_bias_, sin_freqs_
        };
        prompt_proj_.collect_eval(to_eval);
        lyric_proj_.collect_eval(to_eval);
        target_proj_.collect_eval(to_eval);
        src_proj_.collect_eval(to_eval);
        t_mlp_0_.collect_eval(to_eval);
        t_mlp_2_.collect_eval(to_eval);
        flow_head_.collect_eval(to_eval);

        for (int i = 0; i < 24; ++i) {
            std::string p = "model.transformer.layers." + std::to_string(i);
            auto& lyr = backbone_layers_[i];
            lyr.index = i;
            lyr.is_linear = ((i % 4) != 3);
            lyr.input_layernorm = must_get(wmap, p + ".input_layernorm.weight");
            lyr.post_attention_layernorm = must_get(wmap, p + ".post_attention_layernorm.weight");

            auto gate = load_linear(wmap, p + ".mlp.gate_proj", 0);
            auto up = load_linear(wmap, p + ".mlp.up_proj", 0);
            lyr.gate_up_proj = fuse_linears({gate, up});
            lyr.down_proj = load_linear(wmap, p + ".mlp.down_proj", 0);
            erase_linear_keys(wmap, p + ".mlp.gate_proj");
            erase_linear_keys(wmap, p + ".mlp.up_proj");
            erase_linear_keys(wmap, p + ".mlp.down_proj");

            if (lyr.is_linear) {
                DitBidirGdnLayer gdn;
                auto qkv = load_linear(wmap, p + ".linear_attn.in_proj_qkv", 0);
                auto z = load_linear(wmap, p + ".linear_attn.in_proj_z", 0);
                auto b = load_linear(wmap, p + ".linear_attn.in_proj_b", 0);
                auto a = load_linear(wmap, p + ".linear_attn.in_proj_a", 0);
                gdn.in_proj_qkvzba = fuse_linears({qkv, z, b, a});
                gdn.out_proj = load_linear(wmap, p + ".linear_attn.out_proj", 0);

                mx::array cw = must_get(wmap, p + ".linear_attn.conv1d.weight"); // [6144, 1, 4] or [6144, 4, 1]
                if (cw.shape(1) == 1 && cw.shape(2) == 4) {
                    cw = mx::squeeze(cw, 1); // [6144, 4]
                } else {
                    cw = mx::squeeze(cw, -1); // [6144, 4]
                }
                gdn.conv1d_weight_2d = mx::contiguous(mx::transpose(cw)); // [4, 6144] tap-major coalesced!
                gdn.A_log = must_get(wmap, p + ".linear_attn.A_log");
                gdn.dt_bias = must_get(wmap, p + ".linear_attn.dt_bias");
                gdn.norm_weight = must_get(wmap, p + ".linear_attn.norm.weight");

                erase_linear_keys(wmap, p + ".linear_attn.in_proj_qkv");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_z");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_b");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_a");
                erase_linear_keys(wmap, p + ".linear_attn.out_proj");

                gdn.in_proj_qkvzba.collect_eval(to_eval);
                gdn.out_proj.collect_eval(to_eval);
                to_eval.push_back(gdn.conv1d_weight_2d);
                to_eval.push_back(gdn.A_log);
                to_eval.push_back(gdn.dt_bias);
                to_eval.push_back(gdn.norm_weight);
                lyr.linear_attn = std::move(gdn);
            } else {
                DitFullAttnLayer fa;
                auto qp = load_linear(wmap, p + ".self_attn.q_proj", 0);
                auto kp = load_linear(wmap, p + ".self_attn.k_proj", 0);
                auto vp = load_linear(wmap, p + ".self_attn.v_proj", 0);
                fa.qkv_proj = fuse_linears({qp, kp, vp});
                fa.o_proj = load_linear(wmap, p + ".self_attn.o_proj", 0);
                fa.q_norm = must_get(wmap, p + ".self_attn.q_norm.weight");
                fa.k_norm = must_get(wmap, p + ".self_attn.k_norm.weight");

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

            if (wmap.find(p + ".refiner_key") != wmap.end()) {
                DitRefinerConstants rf;
                rf.heads = lyr.is_linear ? 16 : 8;
                rf.head_dim = lyr.is_linear ? 128 : 256;
                auto rk = must_get(wmap, p + ".refiner_key");   // [16, 2048]
                auto rv = must_get(wmap, p + ".refiner_value"); // [16, 2048]
                auto rs = must_get(wmap, p + ".refiner_scale"); // scalar F32
                mx::eval(rs);
                rf.scale = rs.item<float>();
                rf.key = mx::contiguous(mx::expand_dims(
                    mx::transpose(mx::reshape(rk, {16, rf.heads, rf.head_dim}), {1, 0, 2}), 0));
                rf.value = mx::contiguous(mx::expand_dims(
                    mx::transpose(mx::reshape(rv, {16, rf.heads, rf.head_dim}), {1, 0, 2}), 0));
                to_eval.push_back(rf.key);
                to_eval.push_back(rf.value);
                lyr.refiner = std::move(rf);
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
        if (!to_eval.empty()) mx::eval(to_eval);
        mx::clear_cache();
    }

    int32_t prepare_condition(
        const int32_t* prompt_ids_ptr,
        size_t num_prompt_ids,
        const int32_t* lyric_ids_ptr,
        size_t num_lyric_ids) {
        if (num_prompt_ids == 0 || num_lyric_ids == 0) {
            throw std::runtime_error("DiT prepare_condition requires non-empty prompt and lyric token lists");
        }
        std::vector<int32_t> p_ids(prompt_ids_ptr, prompt_ids_ptr + std::min<size_t>(num_prompt_ids, 512));
        std::vector<int32_t> l_ids(lyric_ids_ptr, lyric_ids_ptr + std::min<size_t>(num_lyric_ids, 2048));

        mx::array p_enc = lookup_or_encode_text("prompt_encoder", prompt_encoder_, prompt_lru_, p_ids);
        mx::array l_enc = lookup_or_encode_text("lyrics_encoder", lyrics_encoder_, lyrics_lru_, l_ids);

        int Lp = p_enc.shape(0);
        int Ll = l_enc.shape(0);

        mx::array text = mx::contiguous(mx::concatenate(
            {prompt_proj_.forward(p_enc), lyric_proj_.forward(l_enc), vocal_null_token_}, 0));
        mx::array null_cond = mx::contiguous(mx::concatenate(
            {
                mx::broadcast_to(prompt_null_proj_, {Lp, 2048}),
                mx::broadcast_to(lyrics_null_proj_, {Ll, 2048}),
                vocal_null_token_,
            },
            0));
        mx::eval(std::vector<mx::array>{text, null_cond});

        int32_t cid = next_cond_id_++;
        if (cond_store_.size() >= 8) {
            cond_store_.erase(cond_order_.front());
            cond_order_.pop_front();
        }
        cond_store_[cid] = DitPreparedCondition{std::move(text), std::move(null_cond)};
        cond_order_.push_back(cid);
        return cid;
    }

    // Returns generated latents `[frames, 128]` in float32.
    mx::array generate_window(
        int32_t condition_id,
        const int32_t* music_codes_ptr,
        int frames,
        const float* ref_latents_ptr,
        int overlap_frames,
        int redo_frames,
        uint64_t seed,
        int32_t sampler,
        int steps,
        float cfg_scale,
        bool dynamic_unpadded,
        bool full_context,
        AceCancelCallback cancel_cb,
        void* cancel_user_data,
        const std::optional<mx::array>& gpu_ref_overlap = std::nullopt) {
        auto it = cond_store_.find(condition_id);
        if (it == cond_store_.end()) {
            throw std::runtime_error("Unknown or evicted DiT condition_id");
        }
        const auto& cond = it->second;
        if (frames <= 0) {
            throw std::runtime_error("DiT window frames must be positive");
        }
        if (!full_context && frames > DIT_WINDOW_FRAMES) {
            throw std::runtime_error("Streaming DiT window frames must be in [1, 768]");
        }

        int model_frames = full_context
            ? (frames + (frames & 1))
            : (dynamic_unpadded ? frames : DIT_WINDOW_FRAMES);
        if (steps <= 0) {
            if (sampler == ACE_DIT_SAMPLER_AB3) steps = 15;
            else if (sampler == ACE_DIT_SAMPLER_EULER) steps = 50;
            else steps = 16; // Official Midpoint default (32 NFE)
        }
        steps = std::max(1, steps);

        // 1. Precompute static features `[model_frames, 6144]` & music token embeddings `[model_frames, 2048]`
        mx::array source = tile_silence(model_frames); // [model_frames, 128] F32
        mx::array src_emb = src_proj_.forward(mx::astype(source, mx::bfloat16)); // [model_frames, 2048]

        mx::array mask_emb{0.0f};
        if (full_context && model_frames > frames) {
            std::vector<int32_t> mask_ids(model_frames, 1);
            for (int pos = frames; pos < model_frames; ++pos) mask_ids[pos] = 0;
            mask_emb = mx::take(mask_embed_, mx::array(mask_ids.data(), {model_frames}, mx::int32), 0);
        } else {
            mx::array active_row = mx::slice(mask_embed_, {1, 0}, {2, 2048}); // [1, 2048]
            mask_emb = mx::broadcast_to(active_row, {model_frames, 2048});
        }

        std::vector<int32_t> marks(model_frames);
        for (int pos = 0; pos < model_frames; ++pos) {
            marks[pos] = ((pos % 5) == 0) ? ((pos / 5) + 1) : 0;
        }
        mx::array time_emb = mx::take(time_embed_, mx::array(marks.data(), {model_frames}, mx::int32), 0);
        mx::array static_feat = mx::contiguous(mx::concatenate({src_emb, mask_emb, time_emb}, 1)); // [model_frames, 6144]

        std::vector<int32_t> padded_codes(model_frames);
        for (int i = 0; i < model_frames; ++i) {
            int c = (i < frames) ? music_codes_ptr[i] : music_codes_ptr[frames - 1];
            padded_codes[i] = std::clamp(c, 0, 32767);
        }
        mx::array codes_arr(padded_codes.data(), {model_frames}, mx::int32);
        mx::array music_emb = mx::contiguous(
            mx::matmul(mx::take(music_token_embed_, codes_arr, 0), music_token_proj_t_));
        // Precompute window-invariant exact FP32 `static_feat @ W_static^T` ONCE per window (preserves single-BF16 rounding!)
        mx::array static_dot_f32 = mx::contiguous(
            mx::matmul(mx::astype(static_feat, mx::float32), proj_in_static_w_f32_t_));
        mx::array proj_bias_2d = mx::contiguous(
            mx::broadcast_to(mx::reshape(*proj_in_.bias, {1, 2048}), {model_frames, 2048}));

        // 2. Attention mask & valid frame mask
        int L_text = cond.text.shape(0);
        int audio_start = L_text + 1;
        int L_total = audio_start + model_frames;
        // Official full_context: odd padding row participates in attention, masked only in velocity output!
        int valid_end = full_context ? L_total : (audio_start + frames);

        std::optional<mx::array> attn_mask;
        std::optional<mx::array> audio_valid_mask_2d;
        mx::array valid_f32 = mx::ones({model_frames, 1}, mx::float32);
        if (frames < model_frames) {
            std::vector<float> vf(model_frames, 0.0f);
            for (int i = 0; i < frames; ++i) vf[i] = 1.0f;
            valid_f32 = mx::array(vf.data(), {model_frames, 1}, mx::float32);
            if (!full_context) {
                std::vector<float> m_vals(L_total, 0.0f);
                for (int idx = valid_end; idx < L_total; ++idx) {
                    m_vals[idx] = -std::numeric_limits<float>::infinity();
                }
                attn_mask = mx::astype(mx::array(m_vals.data(), {1, 1, 1, L_total}, mx::float32), mx::bfloat16);
                audio_valid_mask_2d = mx::greater(valid_f32, mx::array(0.5f, mx::float32));
            }
        }

        // 3. Seeded noise matching official ACE-Music-V1-Flash
        mx::array noise{0.0f};
        if (full_context) {
            mx::array song_noise = mx::random::normal(
                {frames, DIT_LATENT_DIM}, mx::float32, mx::random::key(seed));
            if (model_frames > frames) {
                auto pad_sil = mx::slice(source, {frames, 0}, {model_frames, DIT_LATENT_DIM});
                noise = mx::contiguous(mx::concatenate({song_noise, pad_sil}, 0));
            } else {
                noise = song_noise;
            }
        } else {
            // Streaming: draw [768, 128] noise with song `seed` and slice [0:model_frames] so
            // Window 0 [0, 256) and Window 1 [0, 768) share bit-identical noise on locked prefix!
            mx::array full_noise = mx::random::normal(
                {DIT_WINDOW_FRAMES, DIT_LATENT_DIM}, mx::float32, mx::random::key(seed));
            noise = (model_frames == DIT_WINDOW_FRAMES)
                ? full_noise
                : mx::contiguous(mx::slice(full_noise, {0, 0}, {model_frames, DIT_LATENT_DIM}));
        }

        overlap_frames = std::clamp(overlap_frames, 0, frames);
        redo_frames = std::clamp(redo_frames, 0, overlap_frames);
        int locked = overlap_frames - redo_frames;

        std::optional<mx::array> ref_arr;
        std::optional<mx::array> ref_locked;
        std::optional<mx::array> noise_locked;
        if (overlap_frames > 0 && gpu_ref_overlap.has_value()) {
            ref_arr = *gpu_ref_overlap;
        } else if (overlap_frames > 0 && ref_latents_ptr != nullptr) {
            ref_arr = mx::array(ref_latents_ptr, {overlap_frames, DIT_LATENT_DIM}, mx::float32);
        }
        if (ref_arr.has_value() && locked > 0) {
            ref_locked = mx::slice(*ref_arr, {0, 0}, {locked, DIT_LATENT_DIM});
            noise_locked = mx::slice(noise, {0, 0}, {locked, DIT_LATENT_DIM});
        }

        // 4. Timestep grid (`u = linspace(1, 0, steps + 1)`, shift = 1.0) & batched `t_emb_all` precompute!
        std::vector<float> grid(steps + 1);
        for (int i = 0; i <= steps; ++i) {
            grid[i] = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        }
        std::vector<float> eval_ts;
        if (sampler == ACE_DIT_SAMPLER_MIDPOINT) {
            eval_ts.reserve(steps * 2);
            for (int step = 0; step < steps; ++step) {
                float h = grid[step] - grid[step + 1];
                eval_ts.push_back(grid[step]);
                eval_ts.push_back(grid[step] - 0.5f * h);
            }
        } else if (sampler == ACE_DIT_SAMPLER_EULER) {
            eval_ts.reserve(steps);
            for (int step = 0; step < steps; ++step) eval_ts.push_back(grid[step]);
        } else {
            eval_ts.reserve(steps + 1);
            float h0 = grid[0] - grid[1];
            eval_ts.push_back(grid[0]);
            eval_ts.push_back(grid[0] - 0.5f * h0);
            for (int step = 1; step < steps; ++step) eval_ts.push_back(grid[step]);
        }
        int n_evals = static_cast<int>(eval_ts.size());
        mx::array t_col(eval_ts.data(), {n_evals, 1}, mx::float32);
        mx::array thetas = mx::multiply(t_col, mx::reshape(sin_freqs_, {1, 128}));
        mx::array t_sin_all = mx::astype(mx::concatenate({mx::cos(thetas), mx::sin(thetas)}, 1), mx::bfloat16);
        mx::array t_emb_all = mx::contiguous(t_mlp_2_.forward(silu(t_mlp_0_.forward(t_sin_all)))); // [n_evals, 2048]

        mx::async_eval(std::vector<mx::array>{static_dot_f32, proj_bias_2d, music_emb, t_emb_all, noise});

        std::optional<mx::array> apg_momentum_buf;
        int eval_cursor = 0;
        const bool guided = cfg_scale > 1.0f;
        auto backbone = backbone_for_window({audio_start, model_frames, valid_end, guided}, attn_mask, n_evals);

        auto eval_velocity = [&](mx::array x_state, bool is_midpoint) -> mx::array {
            float t_val = eval_ts[eval_cursor];
            mx::array t_emb = mx::slice(t_emb_all, {eval_cursor, 0}, {eval_cursor + 1, 2048});
            eval_cursor++;

            if (locked > 0 && ref_locked.has_value()) {
                auto interp = mx::add(
                    mx::multiply(mx::array(1.0f - t_val, mx::float32), *ref_locked),
                    mx::multiply(mx::array(t_val, mx::float32), *noise_locked));
                auto tail = mx::slice(x_state, {locked, 0}, {model_frames, DIT_LATENT_DIM});
                x_state = mx::concatenate({interp, tail}, 0);
            }

            BackboneArrays inputs{x_state, static_dot_f32, proj_bias_2d, music_emb, cond.text, t_emb};
            if (guided) inputs.push_back(cond.null);
            auto prediction = backbone(inputs);
            auto pred = mx::astype(prediction[0], mx::float32);
            if (guided) {
                auto uncond = mx::astype(prediction[1], mx::float32);
                mx::array diff = mx::subtract(pred, uncond);
                if (apg_momentum_buf.has_value()) {
                    diff = mx::add(diff, mx::multiply(mx::array(-0.75f, mx::float32), *apg_momentum_buf));
                }
                diff = mx::multiply(diff, valid_f32);
                if (!is_midpoint) {
                    apg_momentum_buf = diff;
                }
                auto diff_norm = mx::sqrt(mx::add(mx::sum(mx::square(diff), 0, true), mx::array(1e-12f, mx::float32)));
                auto clip_scale = mx::minimum(mx::array(1.0f, mx::float32), mx::divide(mx::array(2.5f, mx::float32), diff_norm));
                auto clipped = mx::multiply(diff, clip_scale);
                auto pred_norm = mx::sqrt(mx::add(mx::sum(mx::square(pred), 0, true), mx::array(1e-12f, mx::float32)));
                auto unit = mx::divide(pred, pred_norm);
                auto parallel = mx::multiply(mx::sum(mx::multiply(clipped, unit), 0, true), unit);
                auto ortho = mx::subtract(clipped, parallel);
                pred = mx::add(pred, mx::multiply(mx::array(cfg_scale - 1.0f, mx::float32), ortho));
            }

            return (frames < model_frames) ? mx::multiply(pred, valid_f32) : pred;
        };

        // 5. ODE Integration with 1-in-flight double-buffered GPU pipelining (saturates GPU without OOM/allocator churn!)
        mx::array x = noise;
        std::optional<mx::array> prev_in_flight;
        auto pipeline_step = [&](const mx::array& cur) {
            mx::async_eval(std::vector<mx::array>{cur});
            if (prev_in_flight.has_value()) {
                mx::eval(*prev_in_flight);
            }
            prev_in_flight = cur;
        };

        if (sampler == ACE_DIT_SAMPLER_MIDPOINT) {
            // Official ACE-Music-V1-Flash default: Explicit 2nd-order Midpoint (`2 * steps` NFE)
            // 1-NFE double-buffered GPU pipelining minimizes TTFA AND saves ~500 MiB peak MLX memory!
            for (int step = 0; step < steps; ++step) {
                if (cancel_cb && cancel_cb(cancel_user_data) != 0) {
                    throw std::runtime_error("Generation cancelled during DiT Flow-Matching");
                }
                float t_cur = grid[step];
                float t_next = grid[step + 1];
                float h = t_cur - t_next;

                mx::array v0 = eval_velocity(x, /*is_midpoint=*/false);
                mx::array x_mid = mx::subtract(x, mx::multiply(mx::array(0.5f * h, mx::float32), v0));
                if (cfg_scale > 1.0f && apg_momentum_buf.has_value()) {
                    mx::async_eval(std::vector<mx::array>{x_mid, *apg_momentum_buf});
                    if (prev_in_flight.has_value()) mx::eval(*prev_in_flight);
                    prev_in_flight = x_mid;
                } else {
                    pipeline_step(x_mid);
                }

                mx::array v_mid = eval_velocity(x_mid, /*is_midpoint=*/true);
                x = mx::subtract(x, mx::multiply(mx::array(h, mx::float32), v_mid));
                pipeline_step(x);
            }
        } else if (sampler == ACE_DIT_SAMPLER_EULER) {
            for (int step = 0; step < steps; ++step) {
                if (cancel_cb && cancel_cb(cancel_user_data) != 0) {
                    throw std::runtime_error("Generation cancelled during DiT Flow-Matching");
                }
                float t_cur = grid[step];
                float t_next = grid[step + 1];
                float h = t_cur - t_next;
                mx::array vi = eval_velocity(x, /*is_midpoint=*/false);
                x = mx::subtract(x, mx::multiply(mx::array(h, mx::float32), vi));
                pipeline_step(x);
            }
        } else {
            // Variable-step AB3 (Midpoint startup + exact 2-pt Gauss-Legendre AB2/AB3 weights)
            std::vector<std::pair<float, mx::array>> history;
            history.reserve(3);
            for (int step = 0; step < steps; ++step) {
                if (cancel_cb && cancel_cb(cancel_user_data) != 0) {
                    throw std::runtime_error("Generation cancelled during DiT Flow-Matching");
                }
                float t_cur = grid[step];
                float t_next = grid[step + 1];
                float h = t_cur - t_next;

                if (step == 0) {
                    mx::array v0 = eval_velocity(x, /*is_midpoint=*/false);
                    history.push_back({t_cur, v0});
                    mx::array x_mid = mx::subtract(x, mx::multiply(mx::array(0.5f * h, mx::float32), v0));
                    mx::async_eval(std::vector<mx::array>{x_mid, history[0].second});
                    prev_in_flight = x_mid;
                    mx::array v_mid = eval_velocity(x_mid, /*is_midpoint=*/true);
                    x = mx::subtract(x, mx::multiply(mx::array(h, mx::float32), v_mid));
                    pipeline_step(x);
                } else {
                    mx::array vi = eval_velocity(x, /*is_midpoint=*/false);
                    history.insert(history.begin(), {t_cur, vi});
                    if (history.size() > 3) history.pop_back();

                    const int m = static_cast<int>(history.size());
                    const float mid = 0.5f * (t_cur + t_next);
                    const float half_span = 0.5f * (t_cur - t_next) / std::sqrt(3.0f);
                    const float q_pts[2] = {mid - half_span, mid + half_span};

                    mx::array weighted_v = mx::zeros_like(x);
                    for (int k = 0; k < m; ++k) {
                        float wk = 0.0f;
                        for (float q : q_pts) {
                            float lk = 1.0f;
                            for (int j = 0; j < m; ++j) {
                                if (j != k) {
                                    lk *= (q - history[j].first) / (history[k].first - history[j].first);
                                }
                            }
                            wk += 0.5f * lk;
                        }
                        weighted_v = mx::add(
                            weighted_v,
                            mx::multiply(mx::array(wk, mx::float32), history[k].second));
                    }
                    x = mx::subtract(x, mx::multiply(mx::array(h, mx::float32), weighted_v));
                    std::vector<mx::array> step_eval = {x};
                    for (const auto& hv : history) step_eval.push_back(hv.second);
                    mx::async_eval(step_eval);
                    if (prev_in_flight.has_value()) mx::eval(*prev_in_flight);
                    prev_in_flight = x;
                }
            }
        }

        // 6. Slice to valid `frames` and restore locked overlap + redo seam blend (fixing redo==0 bug!)
        mx::array out = (frames == model_frames)
            ? x
            : mx::slice(x, {0, 0}, {frames, DIT_LATENT_DIM});

        if (overlap_frames > 0 && ref_arr.has_value()) {
            std::vector<mx::array> pieces;
            if (locked > 0 && ref_locked.has_value()) {
                pieces.push_back(*ref_locked);
            }
            if (redo_frames > 0) {
                std::vector<float> b_vals(redo_frames);
                for (int i = 0; i < redo_frames; ++i) {
                    b_vals[i] = (redo_frames == 1)
                        ? 0.5f
                        : (static_cast<float>(i) / static_cast<float>(redo_frames - 1));
                }
                mx::array blend(b_vals.data(), {redo_frames, 1}, mx::float32);
                mx::array ref_seam = mx::slice(*ref_arr, {locked, 0}, {overlap_frames, DIT_LATENT_DIM});
                mx::array gen_seam = mx::slice(out, {locked, 0}, {overlap_frames, DIT_LATENT_DIM});
                mx::array mixed_seam = mx::add(
                    mx::multiply(mx::subtract(mx::array(1.0f, mx::float32), blend), ref_seam),
                    mx::multiply(blend, gen_seam));
                pieces.push_back(mixed_seam);
            }
            if (overlap_frames < frames) {
                pieces.push_back(mx::slice(out, {overlap_frames, 0}, {frames, DIT_LATENT_DIM}));
            }
            out = (pieces.size() == 1) ? pieces[0] : mx::concatenate(pieces, 0);
        }

        out = mx::contiguous(out);
        mx::eval(out);
        return out;
    }

private:
    fs::path weights_path_;
    bool on_demand_text_ = false;
    bool use_metal4_ = false;
    mx::array zero_gdn_state_{0.0f};
    mx::array zero_gdn_state_2x_{0.0f};
    std::optional<CausalTextTower> prompt_encoder_;
    std::optional<CausalTextTower> lyrics_encoder_;
    mx::array prompt_null_emb_{0.0f};
    mx::array lyrics_null_emb_{0.0f};
    mx::array prompt_null_proj_{0.0f};
    mx::array lyrics_null_proj_{0.0f};
    mx::array silence_latents_{0.0f};
    mx::array vocal_null_token_{0.0f};

    mx::array music_token_embed_{0.0f};
    mx::array music_token_proj_t_{0.0f};
    mx::array mask_embed_{0.0f};
    mx::array time_embed_{0.0f};

    LinearWeight prompt_proj_;
    LinearWeight lyric_proj_;
    LinearWeight target_proj_;
    LinearWeight src_proj_;
    LinearWeight proj_in_;
    mx::array proj_in_target_w_{0.0f};
    mx::array proj_in_target_w_t_{0.0f};
    mx::array proj_in_static_w_f32_t_{0.0f};
    LinearWeight t_mlp_0_;
    LinearWeight t_mlp_2_;
    mx::array final_norm_{0.0f};
    mx::array proj_out_weight_{0.0f};
    mx::array proj_out_bias_{0.0f};
    LinearWeight flow_head_;
    mx::array sin_freqs_{0.0f};

    std::vector<DitBackboneLayer> backbone_layers_;

    using BackboneArrays = std::vector<mx::array>;
    using BackboneFn = std::function<BackboneArrays(const BackboneArrays&)>;
    struct BackboneLayout {
        int audio_start;
        int model_frames;
        int valid_end;
        bool guided;
        bool operator==(const BackboneLayout&) const = default;
    };
    std::list<std::pair<BackboneLayout, BackboneFn>> backbone_lru_;

    BackboneFn backbone_for_window(
        BackboneLayout layout, const std::optional<mx::array>& mask, int n_evals) {
        // Only the backbone repeats. Pass all conditions, music, timestep and
        // latent data explicitly, keeping APG and overlap state in the solver.
        // Inputs are x, static projection, bias, music, text, timestep and optional null text.
        auto forward = [this, layout, mask](const BackboneArrays& in) -> BackboneArrays {
            const auto [start, frames, end, guided] = layout;
            if (guided) {
                auto [pred, uncond] = forward_backbone_guided2x(
                    in[0], in[1], in[2], in[3], in[4], in[6], in[5], mask, start, frames, end);
                return {std::move(pred), std::move(uncond)};
            }
            return {forward_backbone_single(
                in[0], in[1], in[2], in[3], in[4], in[5], mask, start, frames, end)};
        };

        // Padded windows have a request-specific mask. A single evaluation
        // cannot amortize tracing, so both cases use the eager path.
        if (mask || n_evals == 1) return forward;
        for (auto it = backbone_lru_.begin(); it != backbone_lru_.end(); ++it) {
            if (it->first == layout) {
                backbone_lru_.splice(backbone_lru_.begin(), backbone_lru_, it);
                return it->second;
            }
        }
        // Cover the first, full and final windows without accumulating a
        // specialization for every text length and duration in a long-lived engine.
        if (backbone_lru_.size() >= 3) backbone_lru_.pop_back();
        backbone_lru_.emplace_front(layout, mx::compile(forward));
        return backbone_lru_.front().second;
    }

    using TokenVec = std::vector<int32_t>;
    std::list<std::pair<TokenVec, mx::array>> prompt_lru_;
    std::list<std::pair<TokenVec, mx::array>> lyrics_lru_;
    std::unordered_map<int32_t, DitPreparedCondition> cond_store_;
    std::list<int32_t> cond_order_;
    int32_t next_cond_id_ = 1;

    static void load_text_tower(
        std::unordered_map<std::string, mx::array>& wmap,
        const std::string& enc_name,
        CausalTextTower& out) {
        // Pure BF16 — 0 quantization loss and faster than 4-bit on Apple Silicon!
        out.embed_tokens = load_embedding(wmap, enc_name + ".embed_tokens", 0);
        out.final_norm = must_get(wmap, enc_name + ".norm.weight");
        erase_linear_keys(wmap, enc_name + ".embed_tokens");

        std::vector<mx::array> to_eval;
        out.embed_tokens.collect_eval(to_eval);
        to_eval.push_back(out.final_norm);

        out.layers.resize(24);
        for (int i = 0; i < 24; ++i) {
            std::string p = enc_name + ".transformer.layers." + std::to_string(i);
            auto& lyr = out.layers[i];
            lyr.is_linear = ((i % 4) != 3);
            lyr.input_layernorm = must_get(wmap, p + ".input_layernorm.weight");
            lyr.post_attention_layernorm = must_get(wmap, p + ".post_attention_layernorm.weight");

            auto gate = load_linear(wmap, p + ".mlp.gate_proj", 0);
            auto up = load_linear(wmap, p + ".mlp.up_proj", 0);
            lyr.gate_up_proj = fuse_linears({gate, up});
            lyr.down_proj = load_linear(wmap, p + ".mlp.down_proj", 0);
            erase_linear_keys(wmap, p + ".mlp.gate_proj");
            erase_linear_keys(wmap, p + ".mlp.up_proj");
            erase_linear_keys(wmap, p + ".mlp.down_proj");

            if (lyr.is_linear) {
                TextTowerGdnLayer gdn;
                auto qkv = load_linear(wmap, p + ".linear_attn.in_proj_qkv", 0);
                auto z = load_linear(wmap, p + ".linear_attn.in_proj_z", 0);
                auto b = load_linear(wmap, p + ".linear_attn.in_proj_b", 0);
                auto a = load_linear(wmap, p + ".linear_attn.in_proj_a", 0);
                gdn.in_proj_qkvzba = fuse_linears({qkv, z, b, a});
                gdn.out_proj = load_linear(wmap, p + ".linear_attn.out_proj", 0);

                mx::array cw = must_get(wmap, p + ".linear_attn.conv1d.weight");
                if (cw.shape(1) == 1 && cw.shape(2) == 4) {
                    cw = mx::squeeze(cw, 1);
                } else {
                    cw = mx::squeeze(cw, -1);
                }
                gdn.conv1d_weight_2d = mx::contiguous(mx::transpose(cw)); // [4, 6144] tap-major coalesced!
                gdn.A_log = must_get(wmap, p + ".linear_attn.A_log");
                gdn.dt_bias = must_get(wmap, p + ".linear_attn.dt_bias");
                gdn.norm_weight = must_get(wmap, p + ".linear_attn.norm.weight");

                erase_linear_keys(wmap, p + ".linear_attn.in_proj_qkv");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_z");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_b");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_a");
                erase_linear_keys(wmap, p + ".linear_attn.out_proj");

                gdn.in_proj_qkvzba.collect_eval(to_eval);
                gdn.out_proj.collect_eval(to_eval);
                to_eval.push_back(gdn.conv1d_weight_2d);
                to_eval.push_back(gdn.A_log);
                to_eval.push_back(gdn.dt_bias);
                to_eval.push_back(gdn.norm_weight);
                lyr.linear_attn = std::move(gdn);
            } else {
                TextTowerFullAttnLayer fa;
                auto qp = load_linear(wmap, p + ".self_attn.q_proj", 0);
                auto kp = load_linear(wmap, p + ".self_attn.k_proj", 0);
                auto vp = load_linear(wmap, p + ".self_attn.v_proj", 0);
                fa.qkv_proj = fuse_linears({qp, kp, vp});
                fa.o_proj = load_linear(wmap, p + ".self_attn.o_proj", 0);
                fa.q_norm = must_get(wmap, p + ".self_attn.q_norm.weight");
                fa.k_norm = must_get(wmap, p + ".self_attn.k_norm.weight");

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
        }
        mx::eval(to_eval);
    }

    mx::array lookup_or_encode_text(
        const std::string& enc_name,
        const std::optional<CausalTextTower>& resident_tower,
        std::list<std::pair<TokenVec, mx::array>>& lru,
        const TokenVec& ids) {
        for (auto it = lru.begin(); it != lru.end(); ++it) {
            if (it->first == ids) {
                mx::array hit = it->second;
                lru.splice(lru.begin(), lru, it);
                return hit;
            }
        }
        mx::array encoded{0.0f};
        if (resident_tower.has_value()) {
            encoded = mx::contiguous(resident_tower->encode(ids, zero_gdn_state_));
            mx::eval(encoded);
        } else {
            // Low-RAM on-demand BF16 encode -> release immediately!
            auto [wmap, _m] = mx::load_safetensors(weights_path_.string());
            CausalTextTower tmp;
            load_text_tower(wmap, enc_name, tmp);
            wmap.clear();
            encoded = mx::contiguous(tmp.encode(ids, zero_gdn_state_));
            mx::eval(encoded);
            mx::clear_cache();
        }
        if (lru.size() >= 8) lru.pop_back();
        lru.emplace_front(ids, encoded);
        return encoded;
    }

    mx::array tile_silence(int model_frames) const {
        int avail = silence_latents_.shape(0);
        if (model_frames <= avail) {
            return mx::slice(silence_latents_, {0, 0}, {model_frames, DIT_LATENT_DIM});
        }
        int reps = (model_frames + avail - 1) / avail;
        auto tiled = mx::tile(silence_latents_, {reps, 1});
        return mx::slice(tiled, {0, 0}, {model_frames, DIT_LATENT_DIM});
    }

    mx::array compute_audio_tokens(
        const mx::array& latent_f32,
        const mx::array& static_dot_f32,
        const mx::array& proj_bias_2d,
        const mx::array& music_emb) const {
        mx::array target = target_proj_.forward(mx::astype(latent_f32, mx::bfloat16)); // [model_frames, 2048]
        if (use_metal4_) {
            return metal_ops::m4_bf16_proj_in_fused(
                target, proj_in_target_w_, static_dot_f32, proj_bias_2d, music_emb);
        }
        mx::array t_dot_f32 = mx::matmul(mx::astype(target, mx::float32), mx::astype(proj_in_target_w_t_, mx::float32));
        mx::array proj = mx::add(mx::astype(mx::add(t_dot_f32, static_dot_f32), mx::bfloat16), proj_bias_2d);
        return mx::add(proj, music_emb);
    }

    mx::array forward_backbone_single(
        const mx::array& latent_f32,
        const mx::array& static_dot_f32,
        const mx::array& proj_bias_2d,
        const mx::array& music_emb,
        const mx::array& text_prefix,
        const mx::array& t_emb,
        const std::optional<mx::array>& attn_mask,
        int audio_start,
        int model_frames,
        int valid_end_override = -1) const {
        int L_total = audio_start + model_frames;
        int valid_end = (valid_end_override > 0) ? valid_end_override : L_total;
        mx::array audio = compute_audio_tokens(latent_f32, static_dot_f32, proj_bias_2d, music_emb);
        mx::array seq = mx::concatenate({text_prefix, t_emb, audio}, 0); // [L_total, 2048] BF16
        mx::array norm_in = metal_ops::fused_offset_rms_norm(seq, backbone_layers_[0].input_layernorm);
        const size_t n_layers = backbone_layers_.size();
        for (size_t i = 0; i + 1 < n_layers; ++i) {
            auto [next_seq, next_norm] = backbone_layers_[i].forward_fused(
                seq, norm_in, backbone_layers_[i + 1].input_layernorm,
                attn_mask, audio_start, valid_end, zero_gdn_state_, use_metal4_, 0, /*b_cfg=*/1);
            seq = std::move(next_seq);
            norm_in = std::move(next_norm);
        }
        auto [_unused_aud, audio_hidden] = backbone_layers_.back().forward_fused(
            seq, norm_in, final_norm_, attn_mask, audio_start, valid_end,
            zero_gdn_state_, use_metal4_, model_frames, /*b_cfg=*/1);
        (void)_unused_aud;

        mx::array expanded = mx::add(mx::matmul(audio_hidden, proj_out_weight_), proj_out_bias_);
        return flow_head_.forward(expanded); // [model_frames, 128] BF16
    }

    std::pair<mx::array, mx::array> forward_backbone_guided2x(
        const mx::array& latent_f32,
        const mx::array& static_dot_f32,
        const mx::array& proj_bias_2d,
        const mx::array& music_emb,
        const mx::array& text_cond,
        const mx::array& text_null,
        const mx::array& t_emb,
        const std::optional<mx::array>& attn_mask,
        int audio_start,
        int model_frames,
        int valid_end_override = -1) const {
        int L_total = audio_start + model_frames;
        int valid_end = (valid_end_override > 0) ? valid_end_override : L_total;
        mx::array audio = compute_audio_tokens(latent_f32, static_dot_f32, proj_bias_2d, music_emb);
        mx::array seq = mx::concatenate({text_cond, t_emb, audio, text_null, t_emb, audio}, 0); // [2 * L_total, 2048]
        mx::array norm_in = metal_ops::fused_offset_rms_norm(seq, backbone_layers_[0].input_layernorm);
        const size_t n_layers = backbone_layers_.size();
        for (size_t i = 0; i + 1 < n_layers; ++i) {
            auto [next_seq, next_norm] = backbone_layers_[i].forward_fused(
                seq, norm_in, backbone_layers_[i + 1].input_layernorm,
                attn_mask, audio_start, valid_end, zero_gdn_state_2x_, use_metal4_, 0, /*b_cfg=*/2);
            seq = std::move(next_seq);
            norm_in = std::move(next_norm);
        }
        auto [_unused_aud, audio_hidden_2x] = backbone_layers_.back().forward_fused(
            seq, norm_in, final_norm_, attn_mask, audio_start, valid_end,
            zero_gdn_state_2x_, use_metal4_, model_frames, /*b_cfg=*/2);
        (void)_unused_aud;

        mx::array expanded_2x = mx::add(mx::matmul(audio_hidden_2x, proj_out_weight_), proj_out_bias_);
        mx::array out_2x = flow_head_.forward(expanded_2x); // [2 * model_frames, 128] BF16
        return {
            mx::slice(out_2x, {0, 0}, {model_frames, DIT_LATENT_DIM}),
            mx::slice(out_2x, {model_frames, 0}, {2 * model_frames, DIT_LATENT_DIM})
        };
    }
};

} // namespace acemusic
