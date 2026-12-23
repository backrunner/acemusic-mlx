#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kernels_metal.hpp"

namespace acemusic {

namespace fs = std::filesystem;

constexpr int DEC_FFT_SIZE = 4096;
constexpr int DEC_HOP_SIZE = 480;
constexpr int DEC_SAMPLES_PER_LATENT = 1920;
constexpr int DEC_CHUNK_FRAMES = 128;
constexpr int DEC_CHUNK_OVERLAP = 32;

inline bool is_power_of_two(int v) {
    return v > 0 && (v & (v - 1)) == 0;
}

inline int int_log2(int v) {
    int r = 0;
    while ((1 << (r + 1)) <= v) ++r;
    return r;
}

// ---- M5+ / macOS 26.2+ Metal 4 `mpp::tensor_ops::matmul2d` Implicit-GEMM Kernels ----

namespace metal4_tensor_ops {

inline const std::string& mpp_header() {
    static const std::string h = R"(
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

inline void tensor_mma(thread float* c0, thread float* c1, const thread half* a, const thread half* b0, const thread half* b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) {
        ta[i] = a[i];
        tb[i] = b0[i]; tb[8 + i] = b1[i];
        tc[i] = c0[i]; tc[8 + i] = c1[i];
    }
    op.run(ta, tb, tc);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; i++) { c0[i] = tc[i]; c1[i] = tc[8 + i]; }
}
)";
    return h;
}

inline void replace_all_str(std::string& s, const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

inline mx::fast::CustomKernelFunction get_tensor_conv_kernel(
    int out_ch,
    int group_out,
    int in_ch,
    int kh,
    int kw,
    int low_h,
    int low_w0,
    int low_w1,
    int width,
    int shortcut_ch,
    bool has_shortcut,
    bool has_snake,
    bool has_snake_next) {
    static std::mutex mu;
    static std::unordered_map<std::string, mx::fast::CustomKernelFunction> cache;

    // Height & positions are passed dynamically in `meta` — ZERO JIT across arbitrary chunk lengths!
    std::string key = "ace_m4_tconv_" + std::to_string(kh) + "x" + std::to_string(kw) + "_" +
                      std::to_string(in_ch) + "_" + std::to_string(out_ch) + "_" +
                      std::to_string(group_out) + "_" + std::to_string(shortcut_ch) + "_" +
                      std::to_string(width) + "_" +
                      std::to_string(has_shortcut ? 1 : 0) + std::to_string(has_snake ? 1 : 0) +
                      std::to_string(has_snake_next ? 1 : 0) + "_" +
                      std::to_string(low_h) + "_" + std::to_string(low_w0) + "_" + std::to_string(low_w1);

    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;

    std::string epilogue;
    if (has_shortcut) {
        epilogue += "value += float(shortcut[size_t(position[r]) * SHORTCUT_CHANNELS + ((first + j) & (SHORTCUT_CHANNELS - 1))]);\n";
    }
    if (has_snake) {
        epilogue += "value = float(half(value));\n"
                    "const float wave = metal::sin(value * float(alpha[column[r]]));\n"
                    "value = metal::fma(float(inverse_beta[column[r]]) * wave, wave, value);\n";
    }
    if (has_snake_next) {
        epilogue += "{\n"
                    "    const float stored = float(half(value));\n"
                    "    const int bin = column[r] * PHASES + ((first + j) / SHORTCUT_CHANNELS);\n"
                    "    const float wave = metal::sin(stored * float(next_alpha[bin]));\n"
                    "    z[at + j] = half(metal::fma(float(next_inverse_beta[bin]) * wave, wave, stored));\n"
                    "}\n";
    }

    std::string src = R"(
        const int height_val = x_shape[1];
        const int positions_val = x_shape[0] * height_val * x_shape[2];
        const uint3 block = threadgroup_position_in_grid;
        const uint group = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const int block_row = (int(block.y) << 1) + (int(block.x) & 1);
        const int block_column = int(block.x) >> 1;
        const int row0 = block_row * 64 + 32 * int(group / 4);
        const int col0 = block_column * 128 + 32 * int(group % 4);
        if (row0 >= positions_val || col0 >= OUT_CH) return;

        const int quad = int(lane >> 2);
        const int fm = (quad & 4) | int((lane >> 1) & 3);
        const int fn = ((quad & 2) | int(lane & 1)) * 4;

        int position[4];
        int height[4];
        int column[4];
        const device half* origin[4];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; r++) {
            position[r] = row0 + (r >> 1) * 16 + fm + (r & 1) * 8;
            column[r] = position[r] & (WIDTH_VAL - 1);
            const int th = position[r] >> LOG_WIDTH_VAL;
            height[r] = (th >= height_val) ? (th - height_val) : th;
            origin[r] = (const device half*)x + size_t(position[r]) * IN_CH + fn;
        }
        const int low_width = col0 >= GROUP_OUT_CH ? LOW_WIDTH_1 : LOW_WIDTH_0;

        float sum[2][2][8];
        #pragma clang loop unroll(full)
        for (int m = 0; m < 2; m++)
        #pragma clang loop unroll(full)
        for (int n = 0; n < 2; n++)
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; i++) sum[m][n][i] = 0.0f;

        for (int tap_height = 0; tap_height < KERNEL_HEIGHT; tap_height++)
        for (int tap_width = 0; tap_width < KERNEL_WIDTH; tap_width++) {
            const int tap = tap_height * KERNEL_WIDTH + tap_width;
            const int step_height = tap_height - LOW_HEIGHT;
            const int step_width = tap_width - low_width;
            const int shift = (step_height * WIDTH_VAL + step_width) * IN_CH;
            const device half* row[4];
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; r++) {
                const bool inside = (position[r] < positions_val) && uint(height[r] + step_height) < uint(height_val) && uint(column[r] + step_width) < uint(WIDTH_VAL);
                row[r] = inside ? origin[r] + shift : (const device half*)zeros + fn;
            }
            const device half* weight = (const device half*)w + (size_t(tap) * IN_CH + fm) * OUT_CH + col0 + fn;
            for (int channel = 0; channel < IN_CH; channel += 32) {
                half a[2][2][8];
                half b[2][2][8];
                #pragma clang loop unroll(full)
                for (int m = 0; m < 2; m++)
                #pragma clang loop unroll(full)
                for (int k = 0; k < 2; k++)
                #pragma clang loop unroll(full)
                for (int i = 0; i < 2; i++) {
                    const device half* source = row[m * 2 + i] + (channel + k * 16);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; j++) a[m][k][i * 4 + j] = source[j];
                }
                #pragma clang loop unroll(full)
                for (int k = 0; k < 2; k++)
                #pragma clang loop unroll(full)
                for (int n = 0; n < 2; n++)
                #pragma clang loop unroll(full)
                for (int i = 0; i < 2; i++) {
                    const device half* source = weight + ((channel + k * 16 + i * 8) * OUT_CH + n * 16);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; j++) b[k][n][i * 4 + j] = source[j];
                }
                #pragma clang loop unroll(full)
                for (int m = 0; m < 2; m++)
                #pragma clang loop unroll(full)
                for (int k = 0; k < 2; k++)
                    tensor_mma(sum[m][0], sum[m][1], a[m][k], b[k][0], b[k][1]);
            }
        }

        #pragma clang loop unroll(full)
        for (int m = 0; m < 2; m++)
        #pragma clang loop unroll(full)
        for (int n = 0; n < 2; n++)
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; i++) {
            const int r = m * 2 + i;
            if (position[r] < positions_val) {
                const int first = col0 + n * 16 + fn;
                const size_t at = size_t(position[r]) * OUT_CH + first;
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; j++) {
                    float value = sum[m][n][i * 4 + j] + float(bias[first + j]);
                    __EPILOGUE__
                    y[at + j] = half(value);
                }
            }
        }
    )";

    replace_all_str(src, "__EPILOGUE__", epilogue);
    replace_all_str(src, "SHORTCUT_CHANNELS", std::to_string(shortcut_ch));
    replace_all_str(src, "LOG_WIDTH_VAL", std::to_string(int_log2(width)));
    replace_all_str(src, "KERNEL_HEIGHT", std::to_string(kh));
    replace_all_str(src, "KERNEL_WIDTH", std::to_string(kw));
    replace_all_str(src, "GROUP_OUT_CH", std::to_string(group_out));
    replace_all_str(src, "LOW_WIDTH_0", std::to_string(low_w0));
    replace_all_str(src, "LOW_WIDTH_1", std::to_string(low_w1));
    replace_all_str(src, "LOW_HEIGHT", std::to_string(low_h));
    replace_all_str(src, "WIDTH_VAL", std::to_string(width));
    replace_all_str(src, "PHASES", std::to_string(std::max(1, out_ch / std::max(1, shortcut_ch))));
    replace_all_str(src, "OUT_CH", std::to_string(out_ch));
    replace_all_str(src, "IN_CH", std::to_string(in_ch));

    std::vector<std::string> inputs = {"x", "w", "bias", "zeros"};
    if (has_shortcut) inputs.push_back("shortcut");
    if (has_snake) {
        inputs.push_back("alpha");
        inputs.push_back("inverse_beta");
    }
    if (has_snake_next) {
        inputs.push_back("next_alpha");
        inputs.push_back("next_inverse_beta");
    }
    std::vector<std::string> outputs = has_snake_next
        ? std::vector<std::string>{"y", "z"}
        : std::vector<std::string>{"y"};

    auto fn = mx::fast::metal_kernel(key, inputs, outputs, src, mpp_header(), true, false);
    cache.emplace(key, fn);
    return fn;
}

// Folded-KW Metal 4 Tensor-Ops 7x7 Output Conv (128 -> 2):
// Packs (out_ch=2 x kw=7) = 14 rows into ONE 16x32x16 tensor_mma tile, processing 26 output cols per SG!
// 6.5x-9x faster than NarrowTensorConv (5.35 ms vs 35-48 ms), SNR = 95.55 dB (1 FP16 ULP), zero JIT, direct FP32 output!
inline mx::array run_folded_output_conv7x7_f32(
    const mx::array& x,
    const mx::array& w_fold,
    const mx::array& bias,
    const mx::array& zeros) {
    static auto kernel = mx::fast::metal_kernel(
        "ace_m4_outconv7x7_folded_f32",
        {"x", "w", "bias", "zeros"},
        {"y"},
        R"(
            const uint sg = simdgroup_index_in_threadgroup; // 0..3
            const uint lane = thread_index_in_simdgroup;    // 0..31
            const int B = x_shape[0];
            const int H = x_shape[1];
            const int W = x_shape[2];

            const int b = int(threadgroup_position_in_grid.z);
            const int h = int(threadgroup_position_in_grid.y) * 4 + int(sg);
            const int w0 = int(threadgroup_position_in_grid.x) * 26;
            if (b >= B || h >= H || w0 >= W) return;

            const int quad = int(lane >> 2);
            const int fm = (quad & 4) | int((lane >> 1) & 3);
            const int fn = ((quad & 2) | int(lane & 1)) * 4;

            threadgroup float tg_c[4][16][32];

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            const size_t batch_off = size_t(b) * size_t(H) * size_t(W);

            for (int kh = 0; kh < 7; ++kh) {
                const int ih = h + kh - 3;
                if (uint(ih) >= uint(H)) continue;

                const size_t row_pix = batch_off + size_t(ih) * size_t(W);
                const device half* source[8];
                #pragma clang loop unroll(full)
                for (int f = 0; f < 2; ++f) {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) {
                        const int p = f * 16 + fn + j;
                        const int cw = w0 - 3 + p;
                        const bool inside = uint(cw) < uint(W);
                        source[f * 4 + j] = inside
                            ? ((const device half*)x + (row_pix + size_t(cw)) * 128u + fm)
                            : (const device half*)zeros;
                    }
                }

                float sum[2][8];
                #pragma clang loop unroll(full)
                for (int f = 0; f < 2; ++f)
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 8; ++i) sum[f][i] = 0.0f;

                const size_t w_kh_base = size_t(kh) * 16u * 128u;
                for (int ch = 0; ch < 128; ch += 16) {
                    half a[8];
                    half b_mat[2][8];
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 2; ++i) {
                        const int m_row = fm + i * 8;
                        const size_t w_off = w_kh_base + size_t(m_row) * 128u + size_t(ch + fn);
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) a[i * 4 + j] = w[w_off + size_t(j)];
                    }
                    #pragma clang loop unroll(full)
                    for (int f = 0; f < 2; ++f)
                        #pragma clang loop unroll(full)
                        for (int i = 0; i < 2; ++i)
                            #pragma clang loop unroll(full)
                            for (int j = 0; j < 4; ++j)
                                b_mat[f][i * 4 + j] = source[f * 4 + j][ch + i * 8];
                    tensor_mma(sum[0], sum[1], a, b_mat[0], b_mat[1]);
                }

                #pragma clang loop unroll(full)
                for (int f = 0; f < 2; ++f) {
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 2; ++i) {
                        const int m_row = fm + i * 8;
                        const int p_base = f * 16 + fn;
                        #pragma clang loop unroll(full)
                        for (int j = 0; j < 4; ++j) {
                            tg_c[sg][m_row][p_base + j] = sum[f][i * 4 + j];
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (lane < 26u) {
                    #pragma clang loop unroll(full)
                    for (int kw = 0; kw < 7; ++kw) {
                        acc0 += tg_c[sg][kw][lane + uint(kw)];
                        acc1 += tg_c[sg][7 + kw][lane + uint(kw)];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (lane < 26u && (w0 + int(lane)) < W) {
                const size_t out_off = (batch_off + size_t(h) * size_t(W) + size_t(w0 + int(lane))) * 2u;
                y[out_off] = float(half(acc0 + float(bias[0])));
                y[out_off + 1u] = float(half(acc1 + float(bias[1])));
            }
        )",
        mpp_header(),
        true,
        false);

    int B = x.shape(0), H = x.shape(1), W = x.shape(2);
    int gx = (W + 25) / 26;
    int gy = (H + 3) / 4;
    return kernel(
        {mx::contiguous(x), w_fold, bias, zeros},
        {{B, H, W, 2}},
        {mx::float32},
        {gx * 128, gy, B},
        {128, 1, 1},
        {},
        std::nullopt,
        false,
        mx::Device::gpu)[0];
}

} // namespace metal4_tensor_ops

// Hybrid Phase-Fused 2D Convolution:
// Automatically dispatches M5+ Metal 4 `mpp::tensor_ops::matmul2d` when available & pow2-aligned,
// and falls back seamlessly to high-occupancy portable M1-M5 `simdgroup_half8x8`!
struct SimdPhaseConv2d {
    int group_out = 0;
    int kernel_h = 0;
    int kernel_w = 0;
    int in_channels = 0;
    int out_channels = 0;
    std::vector<std::pair<int, int>> lows;
    mx::array weight{0.0f}; // [KH * KW * C_in, out_channels] FP16
    mx::array bias{0.0f};   // [out_channels] FP16
    mx::array zeros{0.0f};  // [in_channels + 32] FP16
    bool has_shortcut = false;
    bool has_snake = false;
    bool has_snake_next = false;

    static SimdPhaseConv2d build(
        const std::vector<std::pair<mx::array, std::pair<int, int>>>& groups,
        std::optional<mx::array> bias_opt,
        bool shortcut = false,
        bool snake = false,
        bool snake_next = false) {
        SimdPhaseConv2d op;
        const auto& w0 = groups[0].first;
        op.group_out = w0.shape(0);
        op.kernel_h = w0.shape(1);
        op.kernel_w = w0.shape(2);
        op.in_channels = w0.shape(3);
        op.out_channels = op.group_out * static_cast<int>(groups.size());
        op.has_shortcut = shortcut;
        op.has_snake = snake;
        op.has_snake_next = snake_next;

        std::vector<mx::array> w_cols;
        w_cols.reserve(groups.size());
        int k_rows = op.kernel_h * op.kernel_w * op.in_channels;
        for (const auto& [gw, low] : groups) {
            op.lows.push_back(low);
            auto fp16_w = mx::astype(gw, mx::float16);
            auto perm = mx::transpose(fp16_w, {1, 2, 3, 0});
            w_cols.push_back(mx::reshape(mx::contiguous(perm), {k_rows, op.group_out}));
        }
        op.weight = mx::contiguous((w_cols.size() == 1) ? w_cols[0] : mx::concatenate(w_cols, 1));
        op.bias = bias_opt.has_value()
            ? mx::contiguous(mx::astype(*bias_opt, mx::float16))
            : mx::zeros({op.out_channels}, mx::float16);
        op.zeros = mx::zeros({op.in_channels + 32}, mx::float16);
        return op;
    }

    std::pair<mx::array, std::optional<mx::array>> forward(
        const mx::array& x_in,
        bool use_metal4_tensor,
        const std::optional<mx::array>& shortcut = std::nullopt,
        const std::optional<mx::array>& alpha = std::nullopt,
        const std::optional<mx::array>& inv_beta = std::nullopt,
        const std::optional<mx::array>& next_alpha = std::nullopt,
        const std::optional<mx::array>& next_inv_beta = std::nullopt) const {
        int B = x_in.shape(0);
        int H = x_in.shape(1);
        int W = x_in.shape(2);
        int positions = B * H * W;

        auto as_fp16_c = [](const mx::array& a) -> mx::array {
            return (a.dtype() == mx::float16 && a.flags().row_contiguous)
                ? a
                : mx::contiguous(mx::astype(a, mx::float16));
        };
        mx::array x = as_fp16_c(x_in);
        int sc_ch = has_shortcut ? shortcut->shape(-1) : out_channels;
        mx::Shape out_shape = {B, H, W, out_channels};
        std::vector<mx::Shape> out_shapes = has_snake_next
            ? std::vector<mx::Shape>{out_shape, out_shape}
            : std::vector<mx::Shape>{out_shape};
        std::vector<mx::Dtype> out_dtypes = has_snake_next
            ? std::vector<mx::Dtype>{mx::float16, mx::float16}
            : std::vector<mx::Dtype>{mx::float16};

        if (use_metal4_tensor && is_power_of_two(W) && (B <= 2) &&
            (in_channels % 32 == 0) && (out_channels % 32 == 0)) {
            std::vector<mx::array> inputs = {x, weight, bias, zeros};
            if (has_shortcut) inputs.push_back(as_fp16_c(*shortcut));
            if (has_snake) {
                inputs.push_back(as_fp16_c(*alpha));
                inputs.push_back(as_fp16_c(*inv_beta));
            }
            if (has_snake_next) {
                inputs.push_back(as_fp16_c(*next_alpha));
                inputs.push_back(as_fp16_c(*next_inv_beta));
            }
            auto m4_fn = metal4_tensor_ops::get_tensor_conv_kernel(
                out_channels, group_out, in_channels, kernel_h, kernel_w,
                lows[0].first, lows[0].second, lows.back().second,
                W, sc_ch, has_shortcut, has_snake, has_snake_next);
            int row_tiles = (positions + 63) / 64;
            int gx = 256 * 2 * ((out_channels + 127) / 128);
            int gy = (row_tiles + 1) / 2;
            auto outs = m4_fn(
                inputs, out_shapes, out_dtypes, {gx, gy, 1}, {256, 1, 1},
                {}, std::nullopt, false, mx::Device::gpu);
            if (has_snake_next) return {outs[0], outs[1]};
            return {outs[0], std::nullopt};
        }

        // Portable M1-M5 `simdgroup_half8x8` path (supports arbitrary H & W)
        std::vector<mx::array> inputs = {x, weight, bias};
        if (has_shortcut) inputs.push_back(as_fp16_c(*shortcut));
        if (has_snake) {
            inputs.push_back(as_fp16_c(*alpha));
            inputs.push_back(as_fp16_c(*inv_beta));
        }
        if (has_snake_next) {
            inputs.push_back(as_fp16_c(*next_alpha));
            inputs.push_back(as_fp16_c(*next_inv_beta));
        }
        int phases = std::max(1, out_channels / std::max(1, sc_ch));
        auto kernel = metal_ops::get_simd_phase_conv_kernel(has_shortcut, has_snake, has_snake_next);
        int grid_x = ((out_channels + 63) / 64) * 128;
        int grid_y = (positions + 63) / 64;

        auto outs = kernel(
            inputs,
            out_shapes,
            out_dtypes,
            {grid_x, grid_y, 1},
            {128, 1, 1},
            {
                {"POSITIONS", positions},
                {"HEIGHT", H},
                {"WIDTH", W},
                {"IN_CHANNELS", in_channels},
                {"OUT_CHANNELS", out_channels},
                {"GROUP_OUT", group_out},
                {"KH", kernel_h},
                {"KW", kernel_w},
                {"LOW_H", lows[0].first},
                {"LOW_W0", lows[0].second},
                {"LOW_W1", lows.back().second},
                {"SHORTCUT_CHANNELS", sc_ch},
                {"PHASES", phases},
            },
            std::nullopt,
            false,
            mx::Device::gpu);

        if (has_snake_next) return {outs[0], outs[1]};
        return {outs[0], std::nullopt};
    }

    void collect_eval(std::vector<mx::array>& out) const {
        out.push_back(weight);
        out.push_back(bias);
        out.push_back(zeros);
    }
};

struct PhaseGroupSpec {
    int low = 0;
    int high = 0;
    std::vector< std::pair<int, std::vector<int>> > phase_taps;
};

inline std::vector<PhaseGroupSpec> split_1d_phases(int kernel, int stride) {
    int padding = (kernel - stride) / 2;
    int count = kernel / stride;
    std::vector<PhaseGroupSpec> groups;

    for (int phase = 0; phase < stride; ++phase) {
        int shift = (phase + padding) / stride;
        int first = (phase + padding) % stride;
        std::vector<int> taps(count);
        for (int idx = 0; idx < count; ++idx) {
            taps[idx] = stride * (count - 1 - idx) + first;
        }
        int low = count - 1 - shift;
        int high = shift;
        auto it = std::find_if(groups.begin(), groups.end(), [&](const PhaseGroupSpec& g) {
            return g.low == low && g.high == high;
        });
        if (it == groups.end()) {
            groups.push_back(PhaseGroupSpec{low, high, {{phase, std::move(taps)}}});
        } else {
            it->phase_taps.push_back({phase, std::move(taps)});
        }
    }
    return groups;
}

struct UpsampleSubConv {
    SimdPhaseConv2d conv;
    std::vector<int> time_phases;
    std::vector<int> freq_phases;
};

struct SpectralDecoderBlock {
    std::string name;
    int stride_t = 1;
    int stride_f = 1;
    mx::array act_alpha{0.0f};
    mx::array act_inv_beta{0.0f};
    SimdPhaseConv2d projection;
    SimdPhaseConv2d conv1;
    bool is_merged = false;
    std::optional<SimdPhaseConv2d> merged;
    std::optional<int> next_block_idx;
    std::vector<UpsampleSubConv> sub_convs;
};

class AceSpectralDecoder {
public:
    AceSpectralDecoder(const fs::path& dec_dir, bool has_metal4_tensor_ops)
        : use_metal4_(has_metal4_tensor_ops) {
        auto [wmap, _meta] = mx::load_safetensors((dec_dir / "weights.safetensors").string());

        auto get_fp16 = [&](const std::string& key) -> mx::array {
            return mx::contiguous(mx::astype(must_get(wmap, key), mx::float16));
        };

        bn_act_alpha_ = get_fp16("bottleneck_block.act.alpha");
        bn_act_inv_beta_ = get_fp16("bottleneck_block.act.inverse_beta");
        bn_conv1_w_t_ = mx::contiguous(mx::swapaxes(get_fp16("bottleneck_block.conv1.weight"), -1, -2));
        bn_conv1_b_ = get_fp16("bottleneck_block.conv1.bias");
        bn_act2_alpha_ = get_fp16("bottleneck_block.act2.alpha");
        bn_act2_inv_beta_ = get_fp16("bottleneck_block.act2.inverse_beta");
        bn_conv2_w_t_ = mx::contiguous(mx::swapaxes(get_fp16("bottleneck_block.conv2.weight"), -1, -2));
        bn_conv2_b_ = get_fp16("bottleneck_block.conv2.bias");
        bn_sc_w_t_ = mx::contiguous(mx::swapaxes(get_fp16("bottleneck_block.shortcut.weight"), -1, -2));
        bn_sc_b_ = get_fp16("bottleneck_block.shortcut.bias");

        const std::vector< std::pair<std::string, std::pair<int, int>> > block_specs = {
            {"pre_split_block", {1, 1}},
            {"decoder_stream.0", {2, 2}},
            {"decoder_stream.1", {2, 2}},
            {"decoder_stream.2", {1, 2}},
            {"decoder_stream.3", {1, 2}},
            {"decoder_stream.4", {1, 4}},
            {"decoder_stream.5", {1, 2}},
            {"decoder_stream.6", {1, 2}},
        };

        blocks_.resize(block_specs.size());
        std::vector<mx::array> to_eval = {
            bn_act_alpha_, bn_act_inv_beta_, bn_conv1_w_t_, bn_conv1_b_,
            bn_act2_alpha_, bn_act2_inv_beta_, bn_conv2_w_t_, bn_conv2_b_,
            bn_sc_w_t_, bn_sc_b_
        };

        for (size_t idx = 0; idx < block_specs.size(); ++idx) {
            const auto& [bname, st] = block_specs[idx];
            auto& blk = blocks_[idx];
            blk.name = bname;
            blk.stride_t = st.first;
            blk.stride_f = st.second;
            blk.act_alpha = get_fp16(bname + ".act.alpha");
            blk.act_inv_beta = get_fp16(bname + ".act.inverse_beta");

            mx::array proj_w = get_fp16(bname + ".projection.weight");
            mx::array proj_w_4d = mx::reshape(proj_w, {proj_w.shape(0), 1, 1, proj_w.shape(1)});
            mx::array proj_b = mx::add(
                get_fp16(bname + ".projection.bias"),
                get_fp16(bname + ".transposed_conv.bias"));
            blk.projection = SimdPhaseConv2d::build({{proj_w_4d, {0, 0}}}, proj_b);

            mx::array c1_w = get_fp16(bname + ".conv1.weight");
            mx::array c1_b = get_fp16(bname + ".conv1.bias");
            blk.conv1 = SimdPhaseConv2d::build({{c1_w, {1, 1}}}, c1_b, /*shortcut=*/false, /*snake=*/true);

            mx::array t_w = get_fp16(bname + ".transposed_conv.weight");
            auto t_groups = split_1d_phases(t_w.shape(1), blk.stride_t);
            auto f_groups = split_1d_phases(t_w.shape(2), blk.stride_f);

            std::vector< std::pair<mx::array, std::pair<int, int>> > merged_groups;
            for (const auto& tg : t_groups) {
                for (const auto& fg : f_groups) {
                    std::vector<mx::array> kernels;
                    std::vector<int> t_phases;
                    std::vector<int> f_phases;
                    for (const auto& [tp, _] : tg.phase_taps) t_phases.push_back(tp);
                    for (const auto& [fp, _] : fg.phase_taps) f_phases.push_back(fp);

                    for (const auto& [tp, t_taps] : tg.phase_taps) {
                        (void)tp;
                        mx::array t_idx(t_taps.data(), {static_cast<int>(t_taps.size())}, mx::int32);
                        mx::array w_t = mx::take(t_w, t_idx, 1);
                        for (const auto& [fp, f_taps] : fg.phase_taps) {
                            (void)fp;
                            mx::array f_idx(f_taps.data(), {static_cast<int>(f_taps.size())}, mx::int32);
                            kernels.push_back(mx::take(w_t, f_idx, 2));
                        }
                    }
                    mx::array cat_w = mx::contiguous(
                        (kernels.size() == 1) ? kernels[0] : mx::concatenate(kernels, 0));

                    if (blk.stride_t == 1) {
                        merged_groups.push_back({cat_w, {tg.low, fg.low}});
                    } else {
                        UpsampleSubConv sub;
                        sub.conv = SimdPhaseConv2d::build({{cat_w, {tg.low, fg.low}}}, std::nullopt);
                        sub.time_phases = std::move(t_phases);
                        sub.freq_phases = std::move(f_phases);
                        sub.conv.collect_eval(to_eval);
                        blk.sub_convs.push_back(std::move(sub));
                    }
                }
            }

            if (blk.stride_t == 1) {
                blk.is_merged = true;
                bool has_next = (idx + 1 < block_specs.size());
                if (has_next) blk.next_block_idx = static_cast<int>(idx + 1);
                blk.merged = SimdPhaseConv2d::build(
                    merged_groups,
                    std::nullopt,
                    /*shortcut=*/true,
                    /*snake=*/false,
                    /*snake_next=*/has_next);
                blk.merged->collect_eval(to_eval);
            }

            to_eval.push_back(blk.act_alpha);
            to_eval.push_back(blk.act_inv_beta);
            blk.projection.collect_eval(to_eval);
            blk.conv1.collect_eval(to_eval);
        }

        output_conv_w_ = get_fp16("output_conv.weight"); // [2, 7, 7, 128]
        output_conv_b_ = get_fp16("output_conv.bias");   // [2]
        output_zeros_ = mx::zeros({128 + 16}, mx::float16);
        // Pre-pack [2, 7, 7, 128] -> [7, 16, 128] (kh, out*7+kw padded to 16, in_ch) for 6.5x faster M4 Folded-KW!
        auto w_t = mx::reshape(mx::contiguous(mx::transpose(output_conv_w_, {1, 0, 2, 3})), {7, 14, 128});
        output_conv_w_fold_ = mx::contiguous(mx::concatenate({w_t, mx::zeros({7, 2, 128}, mx::float16)}, 1));
        to_eval.push_back(output_conv_w_);
        to_eval.push_back(output_conv_w_fold_);
        to_eval.push_back(output_conv_b_);
        to_eval.push_back(output_zeros_);

        std::vector<float> win(DEC_FFT_SIZE);
        constexpr double TWO_PI = 6.28318530717958647692;
        for (int k = 0; k < DEC_FFT_SIZE; ++k) {
            win[k] = static_cast<float>(0.5 - 0.5 * std::cos(TWO_PI * static_cast<double>(k) / DEC_FFT_SIZE));
        }
        hann_window_ = mx::array(win.data(), {DEC_FFT_SIZE}, mx::float32);
        to_eval.push_back(hann_window_);

        wmap.clear();
        mx::eval(to_eval);
        mx::clear_cache();
    }

    std::vector<mx::array> decode_pieces(
        const mx::array& latent_in,
        size_t start_sample = 0,
        size_t end_sample = 0,
        bool first_piece_only = false) const {
        mx::array latent = (latent_in.dtype() == mx::float32) ? latent_in : mx::astype(latent_in, mx::float32);
        int total = latent.shape(0);
        size_t total_samples = static_cast<size_t>(total) * DEC_SAMPLES_PER_LATENT;
        size_t target_end = (end_sample == 0 || end_sample > total_samples) ? total_samples : end_sample;
        if (start_sample >= target_end || total <= 0) {
            return {};
        }

        const int hop = DEC_CHUNK_FRAMES - DEC_CHUNK_OVERLAP; // 96
        std::vector<int> starts;
        for (int s = 0; s <= total - DEC_CHUNK_FRAMES; s += hop) {
            starts.push_back(s);
        }
        if (starts.empty() || starts.back() + DEC_CHUNK_FRAMES != total) {
            starts.push_back(std::max(0, total - DEC_CHUNK_FRAMES));
        }

        const size_t margin = static_cast<size_t>(DEC_CHUNK_OVERLAP / 2) * DEC_SAMPLES_PER_LATENT;
        size_t position = start_sample;
        std::vector<mx::array> pieces;

        for (size_t idx = 0; idx < starts.size(); ++idx) {
            if (position >= target_end) {
                break;
            }
            int st = starts[idx];
            int chunk_len = std::min(DEC_CHUNK_FRAMES, total - st);
            bool is_last = (idx + 1 == starts.size());

            size_t chunk_abs_end = static_cast<size_t>(st + chunk_len) * DEC_SAMPLES_PER_LATENT;
            if (!is_last && chunk_abs_end > margin) {
                chunk_abs_end -= margin;
            }
            if (chunk_abs_end <= position) {
                continue;
            }

            int chunk_samples = chunk_len * DEC_SAMPLES_PER_LATENT;
            int local_end = chunk_samples - (is_last ? 0 : static_cast<int>(margin));
            size_t abs_end = static_cast<size_t>(st) * DEC_SAMPLES_PER_LATENT + static_cast<size_t>(local_end);
            if (abs_end > target_end) {
                abs_end = target_end;
                local_end = static_cast<int>(abs_end - static_cast<size_t>(st) * DEC_SAMPLES_PER_LATENT);
            }
            if (abs_end <= position) {
                continue;
            }
            int local_start = static_cast<int>(position - static_cast<size_t>(st) * DEC_SAMPLES_PER_LATENT);

            mx::array chunk_lat = mx::slice(latent, {st, 0}, {st + chunk_len, 128});
            mx::array interleaved = decode_single_chunk(chunk_lat, local_start, local_end);
            // Evaluate once per chunk (down from 8x/chunk!) so two 536MB block-7 buffers never overlap (+1.6 GiB saved!)
            mx::eval(interleaved);
            pieces.push_back(std::move(interleaved));
            position = abs_end;

            if (first_piece_only) {
                break;
            }
        }
        return pieces;
    }

    mx::array decode(
        const mx::array& latent_in,
        size_t start_sample = 0,
        size_t end_sample = 0,
        bool first_piece_only = false) const {
        auto pieces = decode_pieces(latent_in, start_sample, end_sample, first_piece_only);
        if (pieces.empty()) return mx::zeros({0, 2}, mx::float32);
        if (pieces.size() == 1) return pieces[0];
        mx::array full = mx::contiguous(mx::concatenate(pieces, 0));
        mx::eval(full);
        return full;
    }

private:
    bool use_metal4_ = false;
    mx::array bn_act_alpha_{0.0f};
    mx::array bn_act_inv_beta_{0.0f};
    mx::array bn_conv1_w_t_{0.0f};
    mx::array bn_conv1_b_{0.0f};
    mx::array bn_act2_alpha_{0.0f};
    mx::array bn_act2_inv_beta_{0.0f};
    mx::array bn_conv2_w_t_{0.0f};
    mx::array bn_conv2_b_{0.0f};
    mx::array bn_sc_w_t_{0.0f};
    mx::array bn_sc_b_{0.0f};

    std::vector<SpectralDecoderBlock> blocks_;
    mx::array output_conv_w_{0.0f};
    mx::array output_conv_w_fold_{0.0f};
    mx::array output_conv_b_{0.0f};
    mx::array output_zeros_{0.0f};
    mx::array hann_window_{0.0f};

    static mx::array snake_1d(const mx::array& x, const mx::array& alpha, const mx::array& inv_beta) {
        auto wave = mx::sin(mx::multiply(x, alpha));
        return mx::add(x, mx::multiply(inv_beta, mx::square(wave)));
    }

    static mx::array snake_2d_gpu(const mx::array& x, const mx::array& alpha, const mx::array& inv_beta) {
        static auto kernel = mx::fast::metal_kernel(
            "ace_snake_per_frequency_nmeta",
            {"x", "alpha", "inverse_beta"},
            {"y"},
            R"(
                uint index = thread_position_in_grid.x;
                const uint ch = uint(x_shape[3]);
                const uint bins = uint(x_shape[2]);
                const uint sz = uint(x_shape[0]) * uint(x_shape[1]) * bins * ch;
                if (index >= sz) return;
                uint bin = (index / ch) % bins;
                float value = float(x[index]);
                float wave = metal::sin(value * float(alpha[bin]));
                y[index] = T(metal::fma(float(inverse_beta[bin]) * wave, wave, value));
            )",
            metal_ops::simd_header(),
            true,
            false);

        int size = static_cast<int>(x.size());
        auto x_c = x.flags().row_contiguous ? x : mx::contiguous(x);
        auto outs = kernel(
            {x_c, alpha, inv_beta},
            {x.shape()},
            {x.dtype()},
            {size, 1, 1},
            {std::min(256, std::max(1, size)), 1, 1},
            {{"T", x.dtype()}},
            std::nullopt,
            false,
            mx::Device::gpu);
        return outs[0];
    }

    // Direct interleaved stereo `[out_len, 2]` iSTFT overlap-add strictly over `[local_start .. local_end)`!
    // Skips discarded overlap margins AND eliminates channel-first -> interleaved transpose/copy!
    mx::array overlap_add_istft_interleaved(
        const mx::array& irfft_frames,
        int local_start,
        int local_end) const {
        static auto kernel = mx::fast::metal_kernel(
            "ace_decoder_istft_overlap_add_stereo_dyn",
            {"frames", "window", "meta"},
            {"audio"},
            R"(
                uint s_idx = thread_position_in_grid.x;
                const uint out_len = uint(meta[0]);
                const int start_samp = meta[1];
                const int frames_cnt = meta[2];
                if (s_idx >= out_len) return;

                const int sample = start_samp + int(s_idx) + FFT_SIZE / 2;
                const int first = max(0, (sample - FFT_SIZE + HOP_SIZE) / HOP_SIZE);
                const int last = min(frames_cnt - 1, sample / HOP_SIZE);
                const size_t ch1_off = size_t(frames_cnt) * size_t(FFT_SIZE);

                float sig0 = 0.0f;
                float sig1 = 0.0f;
                float norm = 0.0f;
                for (int frame = first; frame <= last; ++frame) {
                    const int offset = sample - frame * HOP_SIZE;
                    const float w = window[offset];
                    const size_t f_off = size_t(frame) * size_t(FFT_SIZE) + size_t(offset);
                    sig0 = metal::fma(frames[f_off], w, sig0);
                    sig1 = metal::fma(frames[ch1_off + f_off], w, sig1);
                    norm = metal::fma(w, w, norm);
                }
                const float inv_norm = 1.0f / norm;
                audio[size_t(s_idx) * 2u] = sig0 * inv_norm;
                audio[size_t(s_idx) * 2u + 1u] = sig1 * inv_norm;
            )",
            metal_ops::simd_header(),
            true,
            false);

        int time_frames = irfft_frames.shape(1);
        int out_len = std::max(0, local_end - local_start);
        if (out_len == 0) return mx::zeros({0, 2}, mx::float32);
        int32_t meta_vals[3] = {out_len, local_start, time_frames};
        mx::array meta_arr(meta_vals, {3}, mx::int32);
        auto outs = kernel(
            {mx::contiguous(irfft_frames), hann_window_, meta_arr},
            {{out_len, 2}},
            {mx::float32},
            {out_len, 1, 1},
            {std::min(256, std::max(1, out_len)), 1, 1},
            {
                {"FFT_SIZE", DEC_FFT_SIZE},
                {"HOP_SIZE", DEC_HOP_SIZE},
            },
            std::nullopt,
            false,
            mx::Device::gpu);
        return outs[0];
    }

    std::pair<mx::array, std::optional<mx::array>> run_block(
        const mx::array& x,
        std::optional<mx::array> activated,
        size_t block_idx) const {
        const auto& blk = blocks_[block_idx];
        int B = x.shape(0);
        int T = x.shape(1);
        int F = x.shape(2);

        mx::array shortcut = blk.projection.forward(x, use_metal4_).first;
        int C_out = shortcut.shape(-1);

        if (!activated.has_value()) {
            activated = snake_2d_gpu(x, blk.act_alpha, blk.act_inv_beta);
        }
        mx::array conv1_out = blk.conv1.forward(
            *activated, use_metal4_, std::nullopt, blk.act_alpha, blk.act_inv_beta).first;

        if (blk.is_merged) {
            mx::Shape out_shape = {B, T, F * blk.stride_f, C_out};
            if (!blk.next_block_idx.has_value()) {
                auto y = blk.merged->forward(conv1_out, use_metal4_, shortcut).first;
                return {mx::reshape(y, out_shape), std::nullopt};
            }
            const auto& next_blk = blocks_[*blk.next_block_idx];
            auto [y, z_opt] = blk.merged->forward(
                conv1_out,
                use_metal4_,
                shortcut,
                std::nullopt,
                std::nullopt,
                next_blk.act_alpha,
                next_blk.act_inv_beta);
            return {mx::reshape(y, out_shape), mx::reshape(*z_opt, out_shape)};
        }

        std::map<std::pair<int, int>, mx::array> phases;
        for (const auto& sub : blk.sub_convs) {
            int nt = static_cast<int>(sub.time_phases.size());
            int nf = static_cast<int>(sub.freq_phases.size());
            mx::array y = mx::reshape(
                sub.conv.forward(conv1_out, use_metal4_).first,
                {B, T, F, nt, nf, C_out});
            for (int ti = 0; ti < nt; ++ti) {
                for (int fi = 0; fi < nf; ++fi) {
                    mx::array slice_tf = mx::squeeze(
                        mx::slice(y, {0, 0, 0, ti, fi, 0}, {B, T, F, ti + 1, fi + 1, C_out}),
                        {3, 4});
                    phases.insert_or_assign({sub.time_phases[ti], sub.freq_phases[fi]}, slice_tf);
                }
            }
        }

        std::vector<mx::array> rows;
        rows.reserve(blk.stride_t);
        for (int tp = 0; tp < blk.stride_t; ++tp) {
            std::vector<mx::array> cols;
            cols.reserve(blk.stride_f);
            for (int fp = 0; fp < blk.stride_f; ++fp) {
                cols.push_back(phases.at({tp, fp}));
            }
            rows.push_back(mx::stack(cols, 3));
        }
        mx::array grid = mx::stack(rows, 2);
        mx::array sc_exp = mx::expand_dims(shortcut, {2, 4});
        mx::array out = mx::reshape(
            mx::add(grid, sc_exp),
            {B, T * blk.stride_t, F * blk.stride_f, C_out});
        return {out, std::nullopt};
    }

    mx::array decode_single_chunk(const mx::array& chunk_f32, int local_start, int local_end) const {
        int frames = chunk_f32.shape(0);
        mx::array x = mx::expand_dims(mx::astype(chunk_f32, mx::float16), 0);

        mx::array h = mx::add(mx::matmul(snake_1d(x, bn_act_alpha_, bn_act_inv_beta_), bn_conv1_w_t_), bn_conv1_b_);
        mx::array sc = mx::add(mx::matmul(x, bn_sc_w_t_), bn_sc_b_);
        x = mx::add(mx::add(mx::matmul(snake_1d(h, bn_act2_alpha_, bn_act2_inv_beta_), bn_conv2_w_t_), bn_conv2_b_), sc);
        x = mx::transpose(mx::reshape(x, {1, frames, 1024, 8}), {0, 1, 3, 2});

        auto [x0, act0] = run_block(x, std::nullopt, 0);
        mx::async_eval(act0.has_value() ? std::vector<mx::array>{x0, *act0} : std::vector<mx::array>{x0});
        auto x_halves = mx::split(x0, 2, -1);
        x = mx::concatenate(x_halves, 0);
        std::optional<mx::array> act;
        if (act0.has_value()) {
            auto a_halves = mx::split(*act0, 2, -1);
            act = mx::concatenate(a_halves, 0);
        }

        // Evaluate per block so intermediate feature maps stay resident in Apple Silicon SLC & recycle immediately!
        for (size_t idx = 1; idx < blocks_.size(); ++idx) {
            auto [nx, nact] = run_block(x, act, idx);
            mx::eval(nact.has_value() ? std::vector<mx::array>{nx, *nact} : std::vector<mx::array>{nx});
            x = std::move(nx);
            act = std::move(nact);
        }

        mx::array spec_f32{0.0f};
        if (use_metal4_) {
            spec_f32 = metal4_tensor_ops::run_folded_output_conv7x7_f32(
                x, output_conv_w_fold_, output_conv_b_, output_zeros_);
        } else {
            mx::array spec_fp16 = mx::add(mx::conv2d(x, output_conv_w_, {1, 1}, {3, 3}), output_conv_b_);
            spec_f32 = mx::contiguous(mx::astype(spec_fp16, mx::float32));
        }

        mx::array c_bins = mx::squeeze(mx::view(spec_f32, mx::complex64), -1);
        mx::array bins_2049 = mx::pad(c_bins, {{0, 0}, {0, 0}, {0, 1}});
        mx::array irfft_frames = mx::fft::irfft(
            bins_2049, DEC_FFT_SIZE, -1, mx::fft::FFTNorm::Backward, mx::Device::gpu);
        return overlap_add_istft_interleaved(irfft_frames, local_start, local_end);
    }
};

} // namespace acemusic
