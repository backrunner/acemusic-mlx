#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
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

// ---- Causal Text Tower (`prompt_encoder` & `lyrics_encoder`, hidden=1024) ---

struct TextTowerGdnLayer {
    LinearWeight in_proj_qkvz; // [6144 + 2048 = 8192, 1024]
    LinearWeight in_proj_ba;   // [16 + 16 = 32, 1024]
    LinearWeight out_proj;     // [1024, 2048]
    mx::array conv1d_weight{0.0f}; // [6144, 4, 1]
    mx::array A_log{0.0f};         // [16]
    mx::array dt_bias{0.0f};       // [16]
    mx::array norm_weight{0.0f};   // [128] (direct scale w)

    mx::array forward(const mx::array& x) const {
        int B = x.shape(0);
        int S = x.shape(1);
        auto qkvz = mx::split(in_proj_qkvz.forward(x), mx::Shape{6144}, -1);
        auto qkv = qkvz[0];
        auto z = mx::reshape(qkvz[1], {B, S, 16, 128});
        auto ba = mx::split(in_proj_ba.forward(x), 2, -1);
        const auto& b = ba[0];
        const auto& a = ba[1];

        auto padded = mx::pad(qkv, {{0, 0}, {3, 0}, {0, 0}});
        auto conv_out = silu(mx::conv1d(padded, conv1d_weight, 1, 0, 1, 6144));
        auto parts = mx::split(conv_out, mx::Shape{2048, 4096}, -1);
        auto q_raw = mx::reshape(parts[0], {B, S, 16, 128});
        auto k_raw = mx::reshape(parts[1], {B, S, 16, 128});
        auto v = mx::reshape(parts[2], {B, S, 16, 128});

        auto [q_norm, k_norm, decay_g, beta] =
            metal_ops::fused_gdn_prep(q_raw, k_raw, a, b, A_log, dt_bias);
        auto out_fp32 = metal_ops::bidir_gated_delta_scan(q_norm, k_norm, v, decay_g, beta, /*reverse=*/false);
        auto gated = metal_ops::fused_gated_rmsnorm_silu(out_fp32, norm_weight, z, x.dtype());
        return out_proj.forward(mx::reshape(gated, {B, S, 2048}));
    }
};

struct TextTowerFullAttnLayer {
    LinearWeight qkv_proj; // [4096 + 512 + 512 = 5120, 1024]
    LinearWeight o_proj;   // [1024, 2048]
    mx::array q_norm{0.0f}; // OffsetRMSNorm [256]
    mx::array k_norm{0.0f}; // OffsetRMSNorm [256]

    mx::array forward(const mx::array& x) const {
        int B = x.shape(0);
        int L = x.shape(1);
        auto qkv = mx::split(qkv_proj.forward(x), mx::Shape{4096, 4608}, -1);
        auto qg = mx::split(mx::reshape(qkv[0], {B, L, 8, 512}), 2, -1);
        auto q = metal_ops::fused_offset_rms_norm(qg[0], q_norm);
        auto gate = mx::reshape(qg[1], {B, L, 2048});
        auto k = metal_ops::fused_offset_rms_norm(mx::reshape(qkv[1], {B, L, 2, 256}), k_norm);
        auto v = mx::reshape(qkv[2], {B, L, 2, 256});

        q = mx::fast::rope(mx::transpose(q, {0, 2, 1, 3}), 64, false, 1e7f, 1.0f, 0);
        k = mx::fast::rope(mx::transpose(k, {0, 2, 1, 3}), 64, false, 1e7f, 1.0f, 0);
        v = mx::transpose(v, {0, 2, 1, 3});

        auto attn = mx::fast::scaled_dot_product_attention(q, k, v, 0.0625f, -1, L > 1 ? "causal" : "");
        attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {B, L, 2048});
        return o_proj.forward(gated_out_fused(attn, gate));
    }
};

struct TextTowerLayer {
    bool is_linear = false;
    mx::array input_layernorm{0.0f};
    mx::array post_attention_layernorm{0.0f};
    std::optional<TextTowerGdnLayer> linear_attn;
    std::optional<TextTowerFullAttnLayer> self_attn;
    LinearWeight gate_up_proj; // [3584 * 2 = 7168, 1024]
    LinearWeight down_proj;    // [1024, 3584]

    mx::array forward(const mx::array& x) const {
        auto h_in = metal_ops::fused_offset_rms_norm(x, input_layernorm);
        auto r = is_linear ? linear_attn->forward(h_in) : self_attn->forward(h_in);
        auto h = mx::add(x, r);
        auto h_post = metal_ops::fused_offset_rms_norm(h, post_attention_layernorm);
        auto gu = mx::split(gate_up_proj.forward(h_post), 2, -1);
        return mx::add(h, down_proj.forward(swiglu_fused(gu[0], gu[1])));
    }
};

struct CausalTextTower {
    QuantizedEmbedding embed_tokens;
    std::vector<TextTowerLayer> layers; // 24 layers
    mx::array final_norm{0.0f};

    mx::array encode(const std::vector<int32_t>& token_ids) const {
        int L = static_cast<int>(token_ids.size());
        mx::array ids(token_ids.data(), {1, L}, mx::int32);
        mx::array h = embed_tokens.lookup(ids);
        for (const auto& lyr : layers) {
            h = lyr.forward(h);
        }
        h = metal_ops::fused_offset_rms_norm(h, final_norm);
        return mx::squeeze(h, 0); // [L, 1024] BF16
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
    LinearWeight in_proj_qkvz; // [6144 + 2048 = 8192, 2048]
    LinearWeight in_proj_ba;   // [16 + 16 = 32, 2048]
    LinearWeight out_proj;     // [2048, 2048]
    mx::array conv1d_weight_fwd{0.0f}; // [6144, 4, 1]
    mx::array conv1d_weight_rev{0.0f}; // time-flipped [6144, 4, 1] for zero-copy odd-layer reverse!
    mx::array A_log{0.0f};             // [16]
    mx::array dt_bias{0.0f};           // [16]
    mx::array norm_weight{0.0f};       // [128]

    std::pair<mx::array, mx::array> forward(
        const mx::array& x,
        bool reverse_dir,
        int valid_end) const {
        int B = x.shape(0);
        int S = x.shape(1);
        auto qkvz = mx::split(in_proj_qkvz.forward(x), mx::Shape{6144}, -1);
        mx::array qkv = qkvz[0];
        auto z = mx::reshape(qkvz[1], {B, S, 16, 128});
        auto ba = mx::split(in_proj_ba.forward(x), 2, -1);
        const auto& b = ba[0];
        const auto& a = ba[1];

        mx::array conv_out{0.0f};
        if (!reverse_dir) {
            auto padded = mx::pad(qkv, {{0, 0}, {3, 0}, {0, 0}});
            conv_out = silu(mx::conv1d(padded, conv1d_weight_fwd, 1, 0, 1, 6144));
        } else {
            // Zero-copy anti-causal conv1d matching `causal_conv1d(x[:, reverse])[:, reverse]` bit-for-bit!
            if (valid_end < S) {
                auto valid_part = mx::slice(qkv, {0, 0, 0}, {B, valid_end, 6144});
                auto tail_part = mx::slice(qkv, {0, valid_end, 0}, {B, S, 6144});
                auto rev_padded = mx::pad(valid_part, {{0, 0}, {0, 3}, {0, 0}});
                auto rev_conv = silu(mx::conv1d(rev_padded, conv1d_weight_rev, 1, 0, 1, 6144));
                // Tail padded positions in dit.py `reverse` sit at indices [valid_end..S) with left-context from valid
                auto tail_ctx = mx::concatenate(
                    {mx::slice(qkv, {0, std::max(0, valid_end - 3), 0}, {B, valid_end, 6144}), tail_part}, 1);
                if (tail_ctx.shape(1) < (S - valid_end) + 3) {
                    tail_ctx = mx::pad(tail_ctx, {{0, 0}, {(S - valid_end) + 3 - tail_ctx.shape(1), 0}, {0, 0}});
                }
                auto tail_conv = silu(mx::conv1d(tail_ctx, conv1d_weight_fwd, 1, 0, 1, 6144));
                conv_out = mx::concatenate({rev_conv, tail_conv}, 1);
            } else {
                auto padded = mx::pad(qkv, {{0, 0}, {0, 3}, {0, 0}});
                conv_out = silu(mx::conv1d(padded, conv1d_weight_rev, 1, 0, 1, 6144));
            }
        }

        auto parts = mx::split(conv_out, mx::Shape{2048, 4096}, -1);
        auto q_raw = mx::reshape(parts[0], {B, S, 16, 128}); // Refiner query (pre-L2-norm, forward order!)
        auto k_raw = mx::reshape(parts[1], {B, S, 16, 128});
        auto v = mx::reshape(parts[2], {B, S, 16, 128});

        auto [q_norm, k_norm, decay_g, beta] =
            metal_ops::fused_gdn_prep(q_raw, k_raw, a, b, A_log, dt_bias);
        auto out_fp32 = metal_ops::bidir_gated_delta_scan(
            q_norm, k_norm, v, decay_g, beta, reverse_dir, valid_end);
        auto gated = metal_ops::fused_gated_rmsnorm_silu(out_fp32, norm_weight, z, x.dtype());
        return {out_proj.forward(mx::reshape(gated, {B, S, 2048})), q_raw};
    }
};

struct DitFullAttnLayer {
    LinearWeight qkv_proj; // [4096 + 512 + 512 = 5120, 2048]
    LinearWeight o_proj;   // [2048, 2048]
    mx::array q_norm{0.0f};
    mx::array k_norm{0.0f};

    std::pair<mx::array, mx::array> forward(
        const mx::array& x,
        const std::optional<mx::array>& attn_mask,
        bool need_query) const {
        int B = x.shape(0);
        int L = x.shape(1);
        auto qkv = mx::split(qkv_proj.forward(x), mx::Shape{4096, 4608}, -1);
        auto qg = mx::split(mx::reshape(qkv[0], {B, L, 8, 512}), 2, -1);
        auto q = metal_ops::fused_offset_rms_norm(qg[0], q_norm);
        auto gate = mx::reshape(qg[1], {B, L, 2048});
        auto k = metal_ops::fused_offset_rms_norm(mx::reshape(qkv[1], {B, L, 2, 256}), k_norm);
        auto v = mx::reshape(qkv[2], {B, L, 2, 256});

        q = mx::fast::rope(mx::transpose(q, {0, 2, 1, 3}), 64, false, 1e7f, 1.0f, 0);
        k = mx::fast::rope(mx::transpose(k, {0, 2, 1, 3}), 64, false, 1e7f, 1.0f, 0);
        v = mx::transpose(v, {0, 2, 1, 3});

        // Non-causal bidirectional attention across valid text + time + audio tokens
        mx::array attn = attn_mask.has_value()
            ? mx::fast::scaled_dot_product_attention(q, k, v, 0.0625f, -1, "", *attn_mask)
            : mx::fast::scaled_dot_product_attention(q, k, v, 0.0625f, -1, "");
        attn = mx::reshape(mx::transpose(attn, {0, 2, 1, 3}), {B, L, 2048});
        mx::array out = o_proj.forward(gated_out_fused(attn, gate));
        mx::array rq = need_query ? mx::transpose(q, {0, 2, 1, 3}) : mx::array(0.0f);
        return {out, rq};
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
    LinearWeight gate_up_proj; // [12288, 2048]
    LinearWeight down_proj;    // [2048, 6144]

    mx::array forward(
        const mx::array& x,
        const std::optional<mx::array>& attn_mask,
        int audio_start,
        int valid_end,
        const std::optional<mx::array>& audio_valid_mask) const {
        int L_total = x.shape(1);
        int model_frames = L_total - audio_start;
        auto norm_in = metal_ops::fused_offset_rms_norm(x, input_layernorm);

        mx::array update{0.0f};
        mx::array query{0.0f};
        if (!is_linear) {
            auto res = self_attn->forward(norm_in, attn_mask, refiner.has_value());
            update = res.first;
            query = res.second;
        } else {
            bool is_odd = ((index % 2) == 1);
            auto res = linear_attn->forward(norm_in, is_odd, valid_end);
            update = res.first;
            query = res.second;
        }

        if (refiner.has_value()) {
            const auto& rf = *refiner;
            auto q_aud = mx::transpose(
                mx::slice(query, {0, audio_start, 0, 0}, {1, L_total, rf.heads, rf.head_dim}),
                {0, 2, 1, 3}); // [1, heads, model_frames, head_dim]
            float scale = 1.0f / std::sqrt(static_cast<float>(rf.head_dim));
            auto delta = mx::fast::scaled_dot_product_attention(q_aud, rf.key, rf.value, scale, -1, "");
            delta = mx::reshape(mx::transpose(delta, {0, 2, 1, 3}), {1, model_frames, 2048});
            auto scaled_delta = mx::astype(
                mx::multiply(mx::astype(delta, mx::float32), mx::array(rf.scale, mx::float32)),
                x.dtype());
            if (audio_valid_mask.has_value()) {
                scaled_delta = mx::where(*audio_valid_mask, scaled_delta, mx::array(0.0f, x.dtype()));
            }
            auto prefix_upd = mx::slice(update, {0, 0, 0}, {1, audio_start, 2048});
            auto audio_upd = mx::add(
                mx::slice(update, {0, audio_start, 0}, {1, L_total, 2048}),
                scaled_delta);
            update = mx::concatenate({prefix_upd, audio_upd}, 1);
        }

        auto h = mx::add(x, update);
        auto h_post = metal_ops::fused_offset_rms_norm(h, post_attention_layernorm);
        auto gu = mx::split(gate_up_proj.forward(h_post), 2, -1);
        return mx::add(h, down_proj.forward(swiglu_fused(gu[0], gu[1])));
    }
};

struct DitPreparedCondition {
    mx::array text{0.0f}; // [L_text, 2048] BF16
    mx::array null{0.0f}; // [L_text, 2048] BF16
};

// ---- Complete AceMusicFlashDiT Flow-Matching Engine ------------------------

class AceDitEngine {
public:
    AceDitEngine(const fs::path& dit_dir, int text_tower_bits) {
        auto [wmap, _meta] = mx::load_safetensors((dit_dir / "weights.safetensors").string());
        int qbits = (text_tower_bits == 8) ? 8 : 4;

        load_text_tower(wmap, "prompt_encoder", qbits, prompt_encoder_);
        load_text_tower(wmap, "lyrics_encoder", qbits, lyrics_encoder_);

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
        proj_in_.weight = mx::contiguous(mx::squeeze(must_get(wmap, "model.proj_in.weight"), -1));
        proj_in_.bias = must_get(wmap, "model.proj_in.bias");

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

        // Load 24 unquantized BF16 2B DiT backbone layers (with load-time QKVZ / BA / GateUp fusion!)
        backbone_layers_.resize(24);
        std::vector<mx::array> to_eval = {
            prompt_null_emb_, lyrics_null_emb_, silence_latents_, vocal_null_token_,
            music_token_embed_, music_token_proj_t_, mask_embed_, time_embed_,
            proj_in_.weight, *proj_in_.bias, final_norm_, proj_out_weight_, proj_out_bias_, sin_freqs_
        };
        prompt_proj_.collect_eval(to_eval);
        lyric_proj_.collect_eval(to_eval);
        target_proj_.collect_eval(to_eval);
        src_proj_.collect_eval(to_eval);
        t_mlp_0_.collect_eval(to_eval);
        t_mlp_2_.collect_eval(to_eval);
        flow_head_.collect_eval(to_eval);

        mx::array rev_k_idx = mx::array({3, 2, 1, 0}, {4}, mx::int32);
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
                gdn.in_proj_qkvz = fuse_linears({qkv, z});
                auto b = load_linear(wmap, p + ".linear_attn.in_proj_b", 0);
                auto a = load_linear(wmap, p + ".linear_attn.in_proj_a", 0);
                gdn.in_proj_ba = fuse_linears({b, a});
                gdn.out_proj = load_linear(wmap, p + ".linear_attn.out_proj", 0);

                mx::array cw = must_get(wmap, p + ".linear_attn.conv1d.weight"); // [6144, 1, 4]
                if (cw.shape(1) == 1 && cw.shape(2) == 4) {
                    cw = mx::contiguous(mx::swapaxes(cw, 1, 2)); // [6144, 4, 1]
                }
                gdn.conv1d_weight_fwd = cw;
                gdn.conv1d_weight_rev = mx::contiguous(mx::take(cw, rev_k_idx, 1));
                gdn.A_log = must_get(wmap, p + ".linear_attn.A_log");
                gdn.dt_bias = must_get(wmap, p + ".linear_attn.dt_bias");
                gdn.norm_weight = must_get(wmap, p + ".linear_attn.norm.weight");

                erase_linear_keys(wmap, p + ".linear_attn.in_proj_qkv");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_z");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_b");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_a");
                erase_linear_keys(wmap, p + ".linear_attn.out_proj");

                gdn.in_proj_qkvz.collect_eval(to_eval);
                gdn.in_proj_ba.collect_eval(to_eval);
                gdn.out_proj.collect_eval(to_eval);
                to_eval.push_back(gdn.conv1d_weight_fwd);
                to_eval.push_back(gdn.conv1d_weight_rev);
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

        mx::array p_enc = lookup_or_encode_text(prompt_encoder_, prompt_lru_, p_ids); // [Lp, 1024]
        mx::array l_enc = lookup_or_encode_text(lyrics_encoder_, lyrics_lru_, l_ids); // [Ll, 1024]

        int Lp = p_enc.shape(0);
        int Ll = l_enc.shape(0);

        mx::array text = mx::contiguous(mx::concatenate(
            {prompt_proj_.forward(p_enc), lyric_proj_.forward(l_enc), vocal_null_token_}, 0));
        mx::array null_cond = mx::contiguous(mx::concatenate(
            {
                prompt_proj_.forward(mx::broadcast_to(prompt_null_emb_, {Lp, 1024})),
                lyric_proj_.forward(mx::broadcast_to(lyrics_null_emb_, {Ll, 1024})),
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
        int steps,
        float cfg_scale,
        bool dynamic_unpadded,
        AceCancelCallback cancel_cb,
        void* cancel_user_data) {
        auto it = cond_store_.find(condition_id);
        if (it == cond_store_.end()) {
            throw std::runtime_error("Unknown or evicted DiT condition_id");
        }
        const auto& cond = it->second;
        if (frames <= 0 || frames > DIT_WINDOW_FRAMES) {
            throw std::runtime_error("DiT window frames must be in [1, 768]");
        }

        int model_frames = dynamic_unpadded ? frames : DIT_WINDOW_FRAMES;
        steps = std::max(2, steps);

        // 1. Precompute static features `[model_frames, 6144]` & music token embeddings `[model_frames, 2048]`
        mx::array source = tile_silence(model_frames); // [model_frames, 128] F32
        mx::array src_emb = src_proj_.forward(mx::astype(source, mx::bfloat16)); // [model_frames, 2048]

        mx::array active_row = mx::slice(mask_embed_, {1, 0}, {2, 2048}); // [1, 2048]
        mx::array mask_emb = mx::broadcast_to(active_row, {model_frames, 2048});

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
        mx::array music_emb = mx::matmul(mx::take(music_token_embed_, codes_arr, 0), music_token_proj_t_);

        // 2. Attention mask & valid frame mask when `frames < model_frames`
        int L_text = cond.text.shape(0);
        int audio_start = L_text + 1;
        int L_total = audio_start + model_frames;
        int valid_end = audio_start + frames;

        std::optional<mx::array> attn_mask;
        std::optional<mx::array> audio_valid_mask;
        mx::array valid_f32 = mx::ones({model_frames, 1}, mx::float32);
        if (frames < model_frames) {
            std::vector<float> m_vals(L_total, 0.0f);
            for (int idx = valid_end; idx < L_total; ++idx) {
                m_vals[idx] = -std::numeric_limits<float>::infinity();
            }
            attn_mask = mx::astype(mx::array(m_vals.data(), {1, 1, 1, L_total}, mx::float32), mx::bfloat16);

            std::vector<float> vf(model_frames, 0.0f);
            for (int i = 0; i < frames; ++i) vf[i] = 1.0f;
            valid_f32 = mx::array(vf.data(), {model_frames, 1}, mx::float32);
            audio_valid_mask = mx::greater(mx::reshape(valid_f32, {1, model_frames, 1}), mx::array(0.5f, mx::float32));
        }

        // 3. Always draw [768, 128] noise with song `seed` and slice [0:model_frames] so micro-window
        //    [0, 128) and bridge window [0, 512) share bit-identical noise on locked prefix frames!
        mx::array full_noise = mx::random::normal(
            {DIT_WINDOW_FRAMES, DIT_LATENT_DIM}, mx::float32, mx::random::key(seed));
        mx::array noise = (model_frames == DIT_WINDOW_FRAMES)
            ? full_noise
            : mx::contiguous(mx::slice(full_noise, {0, 0}, {model_frames, DIT_LATENT_DIM}));

        overlap_frames = std::clamp(overlap_frames, 0, frames);
        redo_frames = std::clamp(redo_frames, 0, overlap_frames);
        int locked = overlap_frames - redo_frames;

        std::optional<mx::array> ref_arr;
        std::optional<mx::array> ref_locked;
        std::optional<mx::array> noise_locked;
        if (overlap_frames > 0 && ref_latents_ptr != nullptr) {
            ref_arr = mx::array(ref_latents_ptr, {overlap_frames, DIT_LATENT_DIM}, mx::float32);
            if (locked > 0) {
                ref_locked = mx::slice(*ref_arr, {0, 0}, {locked, DIT_LATENT_DIM});
                noise_locked = mx::slice(noise, {0, 0}, {locked, DIT_LATENT_DIM});
            }
        }

        mx::eval(std::vector<mx::array>{static_feat, music_emb, noise});

        // 4. Timestep grid (`u = linspace(1, 0, steps + 1)`, shift = 1.0)
        std::vector<float> grid(steps + 1);
        for (int i = 0; i <= steps; ++i) {
            grid[i] = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        }

        std::optional<mx::array> apg_momentum_buf;

        auto eval_velocity = [&](mx::array x_state, float t_val, bool is_midpoint) -> mx::array {
            if (locked > 0 && ref_locked.has_value()) {
                auto interp = mx::add(
                    mx::multiply(mx::array(1.0f - t_val, mx::float32), *ref_locked),
                    mx::multiply(mx::array(t_val, mx::float32), *noise_locked));
                auto tail = mx::slice(x_state, {locked, 0}, {model_frames, DIT_LATENT_DIM});
                x_state = mx::concatenate({interp, tail}, 0);
            }

            mx::array pred = mx::astype(
                forward_backbone(
                    x_state, static_feat, music_emb, cond.text, t_val,
                    attn_mask, audio_start, valid_end, audio_valid_mask),
                mx::float32);

            if (cfg_scale > 1.0f) {
                mx::array uncond = mx::astype(
                    forward_backbone(
                        x_state, static_feat, music_emb, cond.null, t_val,
                        attn_mask, audio_start, valid_end, audio_valid_mask),
                    mx::float32);
                mx::array diff = mx::subtract(pred, uncond);
                if (apg_momentum_buf.has_value()) {
                    diff = mx::add(diff, mx::multiply(mx::array(-0.75f, mx::float32), *apg_momentum_buf));
                }
                diff = mx::multiply(diff, valid_f32);
                if (!is_midpoint) {
                    apg_momentum_buf = diff;
                }
                // APG norm threshold (2.5) + orthogonal projection
                auto diff_norm = mx::sqrt(mx::add(mx::sum(mx::square(diff), 0, true), mx::array(1e-12f, mx::float32)));
                auto clip_scale = mx::minimum(mx::array(1.0f, mx::float32), mx::divide(mx::array(2.5f, mx::float32), diff_norm));
                auto clipped = mx::multiply(diff, clip_scale);
                auto pred_norm = mx::sqrt(mx::add(mx::sum(mx::square(pred), 0, true), mx::array(1e-12f, mx::float32)));
                auto unit = mx::divide(pred, pred_norm);
                auto parallel = mx::multiply(mx::sum(mx::multiply(clipped, unit), 0, true), unit);
                auto ortho = mx::subtract(clipped, parallel);
                pred = mx::add(pred, mx::multiply(mx::array(cfg_scale - 1.0f, mx::float32), ortho));
            }

            return mx::multiply(pred, valid_f32);
        };

        // 5. Variable-Step AB3 Integrator (RK2 midpoint startup + exact 2-pt Gauss-Legendre AB2/AB3 weights)
        mx::array x = noise;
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
                mx::array v0 = eval_velocity(x, t_cur, /*is_midpoint=*/false);
                history.push_back({t_cur, v0});
                mx::array x_mid = mx::subtract(x, mx::multiply(mx::array(0.5f * h, mx::float32), v0));
                mx::array v_mid = eval_velocity(x_mid, t_cur - 0.5f * h, /*is_midpoint=*/true);
                x = mx::subtract(x, mx::multiply(mx::array(h, mx::float32), v_mid));
                mx::eval(std::vector<mx::array>{x, history[0].second});
            } else {
                mx::array vi = eval_velocity(x, t_cur, /*is_midpoint=*/false);
                history.insert(history.begin(), {t_cur, vi});
                if (history.size() > 3) history.pop_back();

                // 2-point Gauss-Legendre Lagrange integral weights over [t_next, t_cur]
                const int m = static_cast<int>(history.size()); // 2 (AB2) or 3 (AB3)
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
                mx::eval(step_eval);
            }
        }

        // 6. Slice to valid `frames` and apply post-ODE latent seam blend (`redo_frames`)
        mx::array out = (frames == model_frames)
            ? x
            : mx::slice(x, {0, 0}, {frames, DIT_LATENT_DIM});

        if (redo_frames > 0 && ref_arr.has_value()) {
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

            std::vector<mx::array> pieces;
            if (locked > 0) pieces.push_back(*ref_locked);
            pieces.push_back(mixed_seam);
            if (overlap_frames < frames) {
                pieces.push_back(mx::slice(out, {overlap_frames, 0}, {frames, DIT_LATENT_DIM}));
            }
            out = mx::concatenate(pieces, 0);
        }

        out = mx::contiguous(out);
        mx::eval(out);
        return out;
    }

private:
    CausalTextTower prompt_encoder_;
    CausalTextTower lyrics_encoder_;
    mx::array prompt_null_emb_{0.0f};
    mx::array lyrics_null_emb_{0.0f};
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
    LinearWeight t_mlp_0_;
    LinearWeight t_mlp_2_;
    mx::array final_norm_{0.0f};
    mx::array proj_out_weight_{0.0f};
    mx::array proj_out_bias_{0.0f};
    LinearWeight flow_head_;
    mx::array sin_freqs_{0.0f};

    std::vector<DitBackboneLayer> backbone_layers_;

    // 8-entry condition LRU caches
    using TokenVec = std::vector<int32_t>;
    std::list< std::pair<TokenVec, mx::array> > prompt_lru_;
    std::list< std::pair<TokenVec, mx::array> > lyrics_lru_;
    std::unordered_map<int32_t, DitPreparedCondition> cond_store_;
    std::list<int32_t> cond_order_;
    int32_t next_cond_id_ = 1;

    static void load_text_tower(
        std::unordered_map<std::string, mx::array>& wmap,
        const std::string& enc_name,
        int qbits,
        CausalTextTower& out) {
        out.embed_tokens = load_embedding(wmap, enc_name + ".embed_tokens", qbits);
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

            auto gate = load_linear(wmap, p + ".mlp.gate_proj", qbits);
            auto up = load_linear(wmap, p + ".mlp.up_proj", qbits);
            lyr.gate_up_proj = fuse_linears({gate, up});
            lyr.down_proj = load_linear(wmap, p + ".mlp.down_proj", qbits);
            erase_linear_keys(wmap, p + ".mlp.gate_proj");
            erase_linear_keys(wmap, p + ".mlp.up_proj");
            erase_linear_keys(wmap, p + ".mlp.down_proj");

            if (lyr.is_linear) {
                TextTowerGdnLayer gdn;
                auto qkv = load_linear(wmap, p + ".linear_attn.in_proj_qkv", qbits);
                auto z = load_linear(wmap, p + ".linear_attn.in_proj_z", qbits);
                gdn.in_proj_qkvz = fuse_linears({qkv, z});
                auto b = load_linear(wmap, p + ".linear_attn.in_proj_b", qbits);
                auto a = load_linear(wmap, p + ".linear_attn.in_proj_a", qbits);
                gdn.in_proj_ba = fuse_linears({b, a});
                gdn.out_proj = load_linear(wmap, p + ".linear_attn.out_proj", qbits);

                mx::array cw = must_get(wmap, p + ".linear_attn.conv1d.weight");
                if (cw.shape(1) == 1 && cw.shape(2) == 4) {
                    cw = mx::contiguous(mx::swapaxes(cw, 1, 2));
                }
                gdn.conv1d_weight = cw;
                gdn.A_log = must_get(wmap, p + ".linear_attn.A_log");
                gdn.dt_bias = must_get(wmap, p + ".linear_attn.dt_bias");
                gdn.norm_weight = must_get(wmap, p + ".linear_attn.norm.weight");

                erase_linear_keys(wmap, p + ".linear_attn.in_proj_qkv");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_z");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_b");
                erase_linear_keys(wmap, p + ".linear_attn.in_proj_a");
                erase_linear_keys(wmap, p + ".linear_attn.out_proj");

                gdn.in_proj_qkvz.collect_eval(to_eval);
                gdn.in_proj_ba.collect_eval(to_eval);
                gdn.out_proj.collect_eval(to_eval);
                to_eval.push_back(gdn.conv1d_weight);
                to_eval.push_back(gdn.A_log);
                to_eval.push_back(gdn.dt_bias);
                to_eval.push_back(gdn.norm_weight);
                lyr.linear_attn = std::move(gdn);
            } else {
                TextTowerFullAttnLayer fa;
                auto qp = load_linear(wmap, p + ".self_attn.q_proj", qbits);
                auto kp = load_linear(wmap, p + ".self_attn.k_proj", qbits);
                auto vp = load_linear(wmap, p + ".self_attn.v_proj", qbits);
                fa.qkv_proj = fuse_linears({qp, kp, vp});
                fa.o_proj = load_linear(wmap, p + ".self_attn.o_proj", qbits);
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

    static mx::array lookup_or_encode_text(
        const CausalTextTower& tower,
        std::list< std::pair<TokenVec, mx::array> >& lru,
        const TokenVec& ids) {
        for (auto it = lru.begin(); it != lru.end(); ++it) {
            if (it->first == ids) {
                mx::array hit = it->second;
                lru.splice(lru.begin(), lru, it);
                return hit;
            }
        }
        mx::array encoded = mx::contiguous(tower.encode(ids));
        mx::eval(encoded);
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

    mx::array forward_backbone(
        const mx::array& latent_f32,
        const mx::array& static_feat,
        const mx::array& music_emb,
        const mx::array& text_prefix,
        float t_val,
        const std::optional<mx::array>& attn_mask,
        int audio_start,
        int valid_end,
        const std::optional<mx::array>& audio_valid_mask) const {
        int model_frames = latent_f32.shape(0);
        mx::array target = target_proj_.forward(mx::astype(latent_f32, mx::bfloat16)); // [model_frames, 2048]
        mx::array patches = mx::concatenate({target, static_feat}, 1);                 // [model_frames, 8192]
        mx::array audio = mx::add(proj_in_.forward(patches), music_emb);               // [model_frames, 2048]

        mx::array theta = mx::multiply(mx::array(t_val, mx::float32), sin_freqs_);
        mx::array t_sin = mx::astype(
            mx::expand_dims(mx::concatenate({mx::cos(theta), mx::sin(theta)}, 0), 0),
            mx::bfloat16); // [1, 256]
        mx::array t_emb = t_mlp_2_.forward(silu(t_mlp_0_.forward(t_sin))); // [1, 2048]

        mx::array seq = mx::expand_dims(mx::concatenate({text_prefix, t_emb, audio}, 0), 0); // [1, L_total, 2048]
        for (const auto& lyr : backbone_layers_) {
            seq = lyr.forward(seq, attn_mask, audio_start, valid_end, audio_valid_mask);
        }

        int L_total = seq.shape(1);
        mx::array norm_out = metal_ops::fused_offset_rms_norm(seq, final_norm_);
        mx::array audio_hidden = mx::squeeze(
            mx::slice(norm_out, {0, L_total - model_frames, 0}, {1, L_total, 2048}), 0);

        // Remember: proj_out.weight is [in=2048, out=2048] (NO transpose!)
        mx::array expanded = mx::add(mx::matmul(audio_hidden, proj_out_weight_), proj_out_bias_);
        return flow_head_.forward(expanded); // [model_frames, 128] BF16
    }
};

} // namespace acemusic
