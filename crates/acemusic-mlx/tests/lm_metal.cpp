// Native parity checks on Apple Silicon. No model files required.
#include "lm_dspark.hpp"

#include <cstring>
#include <iostream>
#include <random>

namespace mx = mlx::core;
using Arrays = std::vector<mx::array>;

static void check_equal(mx::array actual, mx::array expected, const char* what) {
    actual = mx::contiguous(actual);
    expected = mx::contiguous(expected);
    mx::eval(Arrays{actual, expected});
    if (actual.shape() != expected.shape() || actual.dtype() != expected.dtype() ||
        std::memcmp(actual.data<char>(), expected.data<char>(), expected.nbytes()) != 0) {
        throw std::runtime_error(std::string("Mismatch in ") + what);
    }
}

static void check_qkv(bool gated) {
    std::mt19937 engine(13219);
    std::normal_distribution<float> normal;
    auto make = [&](mx::Shape shape, float scale, float bias) {
        size_t n = 1;
        for (int d : shape) n *= d;
        std::vector<float> values(n);
        for (auto& x : values) x = normal(engine) * scale + bias;
        return mx::astype(mx::array(values.data(), shape, mx::float32), mx::bfloat16);
    };
    auto compiled = mx::compile([gated](const Arrays& in) {
        auto [q, k, v] = acemusic::metal_ops::fused_lm_qkv_norm_rope(in[0], in[1], in[2], in[3], gated);
        return Arrays{q, k, v};
    });

    const int width = gated ? 4096 : 2048;
    for (int seq : {1, 2, 3, 4, 5, 6, 7, 8, 13}) {
        // Reuse the compiled shape at different positions, including near
        // the context limit. Small activations exercise the RMS epsilon.
        for (int pos : {0, 517, 24560}) {
            auto raw = make({seq, width + 1024}, pos == 0 ? 0.001f : 2.0f, 0.0f);
            auto qw = make({256}, 0.05f, 1.0f);
            auto kw = make({256}, 0.05f, 1.0f);
            auto offset = mx::array(pos, mx::int32);
            auto actual = compiled({raw, qw, kw, offset});

            auto reference = [&](const mx::array& x, const mx::array& weight) {
                auto norm = acemusic::lm_compiled::rms_fp32_inline(x, weight);
                return mx::fast::rope(mx::transpose(norm, {0, 2, 1, 3}), gated ? 64 : 256,
                                      false, 1e7f, 1.0f, offset);
            };
            auto parts = mx::split(raw, mx::Shape{width, width + 512}, -1);
            auto q = mx::reshape(parts[0], {1, seq, 8, width / 8});
            if (gated) q = mx::split(q, 2, -1)[0];
            check_equal(actual[0], reference(q, qw), "Q");
            check_equal(actual[1], reference(mx::reshape(parts[1], {1, seq, 2, 256}), kw), "K");
            check_equal(actual[2], mx::transpose(mx::reshape(parts[2], {1, seq, 2, 256}), {0, 2, 1, 3}), "V");
        }
    }
}

static void check_randoms() {
    for (int cap : {1, 5, 7}) {
        for (uint64_t seed : {0ULL, 42ULL, 0xfedcba9876543210ULL}) {
            mx::random::KeySequence batched(seed), serial(seed);
            acemusic::SparseRoundRandoms batch;
            for (int left = 19; left > 0; --left) {
                auto [draft, accept, replace] = batch.next(batched, cap, left);
                check_equal(draft, mx::random::uniform({cap}, mx::float32, serial.next()), "draft RNG");
                check_equal(accept, mx::random::uniform({cap}, mx::float32, serial.next()), "accept RNG");
                check_equal(replace, mx::random::uniform({1}, mx::float32, serial.next()), "replacement RNG");
            }
        }
    }
}

// At loop depths 1 and 3, two layers remain after four-layer GDN commits.
// Compare a partial commit without a saved Q against the complete MLX call.
static void check_partial_commit() {
    mx::random::KeySequence rng(17);
    auto values = [&](mx::Shape shape) {
        return mx::random::uniform(shape, mx::bfloat16, rng.next());
    };
    auto q = values({1, 8, 16, 128});
    auto k = values(q.shape());
    auto v = values(q.shape());
    auto gates = mx::random::uniform({1, 8, 16}, mx::float32, rng.next());
    auto beta = values(gates.shape());
    auto state = mx::random::uniform({1, 16, 128, 128}, mx::float32, rng.next());
    auto conv = values({1, 11, 6144});
    for (int keep = 1; keep < 8; ++keep) {
        acemusic::LmLogicalCache cache;
        cache.is_linear = true;
        cache.ssm_state = state;
        cache.verify_width = 8;
        cache.verify_conv_input = conv;
        cache.verify_k = k;
        cache.verify_v = v;
        cache.verify_g = gates;
        cache.verify_beta = beta;
        cache.commit_verify(keep, 0);

        auto prefix = [keep](const mx::array& x) {
            return mx::split(x, mx::Shape{keep}, 1)[0];
        };
        auto reference = mx::fast::gated_delta_update(
            prefix(q), prefix(k), prefix(v), prefix(gates), prefix(beta), state);
        check_equal(cache.ssm_state.value(), reference[1], "partial recurrent state");
        check_equal(cache.conv_state.value(), mx::slice(conv, {0, keep, 0}, {1, keep + 3, 6144}), "conv state");
    }
}

int main() {
    check_qkv(false);
    check_qkv(true);
    check_randoms();
    check_partial_commit();
    using acemusic::metal_ops::markov_q8_groups;
    if (markov_q8_groups(acemusic::LM_PLAN_VOCAB, 117) == 0 ||
        markov_q8_groups(acemusic::LM_ABC_VOCAB, 118) != 0 ||
        markov_q8_groups(acemusic::LM_MUSIC_VOCAB, 256) == 0) {
        throw std::runtime_error("Invalid Q8 top-K group bounds");
    }
    std::cout << "LM Metal checks passed\n";
}
