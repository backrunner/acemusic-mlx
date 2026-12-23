#include "acemusic_mlx.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <pthread/qos.h>
#include <stdexcept>
#include <string>
#include <sys/sysctl.h>
#include <variant>

#include "dit_flow.hpp"
#include "kernels_metal.hpp"
#include "lm_dspark.hpp"
#include "spectral_dec.hpp"

namespace fs = std::filesystem;
namespace mx = mlx::core;

namespace {

void write_err(char* buf, size_t len, const std::string& msg) {
    if (!buf || len == 0) return;
    size_t n = std::min(len - 1, msg.size());
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

void copy_cstr(char* dst, size_t cap, const std::string& src) {
    if (!dst || cap == 0) return;
    size_t n = std::min(cap - 1, src.size());
    std::memcpy(dst, src.data(), n);
    dst[n] = '\0';
}

uint64_t query_hw_memsize() {
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) {
        return mem;
    }
    return 16ULL << 30;
}

std::pair<int32_t, int32_t> query_macos_version() {
    char buf[64] = {0};
    size_t len = sizeof(buf) - 1;
    if (sysctlbyname("kern.osproductversion", buf, &len, nullptr, 0) == 0) {
        int maj = 0, min = 0;
        if (std::sscanf(buf, "%d.%d", &maj, &min) >= 1) {
            return {maj, min};
        }
    }
    return {26, 0};
}

void apply_worker_qos() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
}

AceHardwareInfo detect_hardware_impl() {
    AceHardwareInfo info{};
    uint64_t mem_bytes = query_hw_memsize();
    std::string dev_name = "Apple Silicon";
    std::string arch_str = "";

    try {
        const auto& dinfo = mx::device_info(mx::Device::gpu);
        auto it_name = dinfo.find("device_name");
        if (it_name != dinfo.end() && std::holds_alternative<std::string>(it_name->second)) {
            dev_name = std::get<std::string>(it_name->second);
        }
        auto it_arch = dinfo.find("architecture");
        if (it_arch != dinfo.end() && std::holds_alternative<std::string>(it_arch->second)) {
            arch_str = std::get<std::string>(it_arch->second);
        }
        auto it_mem = dinfo.find("memory_size");
        if (it_mem != dinfo.end() && std::holds_alternative<size_t>(it_mem->second)) {
            size_t m = std::get<size_t>(it_mem->second);
            if (m > 0) mem_bytes = static_cast<uint64_t>(m);
        }
    } catch (...) {
    }

    int32_t gpu_gen = 0;
    auto pos_g = arch_str.find("_g");
    if (pos_g != std::string::npos) {
        std::string digits;
        for (size_t i = pos_g + 2; i < arch_str.size(); ++i) {
            if (arch_str[i] >= '0' && arch_str[i] <= '9') digits.push_back(arch_str[i]);
        }
        if (!digits.empty()) gpu_gen = std::stoi(digits);
    }

    auto [maj, min] = query_macos_version();
    double gib = static_cast<double>(mem_bytes) / static_cast<double>(1ULL << 30);

    uint64_t cache_limit = 768ULL << 20;
    int32_t resident = 0;
    if (gib >= 45.0) {
        cache_limit = 8ULL << 30;
        resident = 1;
    } else if (gib >= 23.0) {
        cache_limit = 4ULL << 30;
        resident = 1;
    } else if (gib >= 14.0) {
        cache_limit = 1536ULL << 20;
        resident = 0;
    }

    int32_t min_tensor_gen = (!arch_str.empty() && arch_str.back() == 'p') ? 18 : 17;
    bool has_metal4 = (maj > 26 || (maj == 26 && min >= 2)) && (gpu_gen >= min_tensor_gen);
    bool has_simd = (gpu_gen >= 13);

    copy_cstr(info.device_name, sizeof(info.device_name), dev_name);
    copy_cstr(info.architecture, sizeof(info.architecture), arch_str);
    info.gpu_generation = gpu_gen;
    info.macos_major = maj;
    info.macos_minor = min;
    info.total_ram_gib = gib;
    info.has_metal4_tensor_ops = has_metal4 ? 1 : 0;
    info.has_simdgroup_matrix = has_simd ? 1 : 0;
    info.keep_all_models_resident = resident;
    info.cache_limit_bytes = cache_limit;
    return info;
}

} // namespace

struct AceMusicMlxHandle {
    std::mutex mu;
    fs::path flash_dir;
    AceEngineConfig cfg{};
    AceHardwareInfo hw{};
    bool keep_resident = true;

    std::unique_ptr<acemusic::AceLoopedLmEngine> lm;
    std::unique_ptr<acemusic::AceDitEngine> dit;
    std::unique_ptr<acemusic::AceSpectralDecoder> decoder;
    std::optional<mx::array> last_latents;

    void ensure_lm() {
        if (!lm) {
            int bits = (cfg.weight_bits == 8) ? 8 : 4;
            int depth = (cfg.loop_depth >= 1 && cfg.loop_depth <= 3) ? cfg.loop_depth : 2;
            lm = std::make_unique<acemusic::AceLoopedLmEngine>(flash_dir, bits, depth);
        }
    }

    void ensure_audio_models() {
        bool m4 = (cfg.use_custom_metal != 0) && (hw.has_metal4_tensor_ops != 0);
        if (!dit) {
            // Lossless BF16 text encoders: resident when RAM allows, on-demand BF16 on low-RAM Macs
            dit = std::make_unique<acemusic::AceDitEngine>(flash_dir / "dit", !keep_resident, m4);
        }
        if (!decoder) {
            decoder = std::make_unique<acemusic::AceSpectralDecoder>(flash_dir / "decoder", m4);
        }
    }
};

extern "C" {

int32_t acemusic_mlx_probe_hardware(AceHardwareInfo* out_info) {
    if (!out_info) return -1;
    try {
        *out_info = detect_hardware_impl();
        return 0;
    } catch (...) {
        return -1;
    }
}

AceMusicMlxHandle* acemusic_mlx_create(
    const char* flash_dir,
    const AceEngineConfig* cfg,
    char* err_buf,
    size_t err_buf_len) {
    try {
        if (!flash_dir || std::strlen(flash_dir) == 0) {
            throw std::runtime_error("flash_dir path is empty");
        }
        setenv("MLX_CONV_WINOGRAD", "0", 0);
        apply_worker_qos();

        auto handle = std::make_unique<AceMusicMlxHandle>();
        handle->flash_dir = fs::path(flash_dir);
        if (!fs::is_directory(handle->flash_dir)) {
            throw std::runtime_error("ACE-Music-V1-Flash directory does not exist: " + handle->flash_dir.string());
        }
        if (cfg) {
            handle->cfg = *cfg;
        } else {
            handle->cfg.weight_bits = 4;
            handle->cfg.loop_depth = 2;
            handle->cfg.use_custom_metal = 1;
            handle->cfg.keep_models_resident = -1;
        }
        handle->hw = detect_hardware_impl();
        if (handle->cfg.keep_models_resident < 0) {
            handle->keep_resident = (handle->hw.keep_all_models_resident != 0);
        } else {
            handle->keep_resident = (handle->cfg.keep_models_resident != 0);
        }

        mx::set_cache_limit(static_cast<size_t>(handle->hw.cache_limit_bytes));
        uint64_t total_mem = query_hw_memsize();
        if (handle->hw.total_ram_gib >= 23.0) {
            size_t wired = std::min<size_t>(
                static_cast<size_t>(static_cast<double>(total_mem) * 0.62),
                38ULL << 30);
            mx::set_wired_limit(wired);
        }

        return handle.release();
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return nullptr;
    } catch (...) {
        write_err(err_buf, err_buf_len, "Unknown C++ exception in acemusic_mlx_create");
        return nullptr;
    }
}

void acemusic_mlx_destroy(AceMusicMlxHandle* handle) {
    if (!handle) return;
    {
        std::lock_guard<std::mutex> lock(handle->mu);
        handle->last_latents.reset();
        handle->lm.reset();
        handle->dit.reset();
        handle->decoder.reset();
        mx::clear_cache();
    }
    delete handle;
}

void acemusic_mlx_unload_lm(AceMusicMlxHandle* handle) {
    if (!handle) return;
    std::lock_guard<std::mutex> lock(handle->mu);
    handle->lm.reset();
    mx::clear_cache();
}

void acemusic_mlx_unload_all(AceMusicMlxHandle* handle) {
    if (!handle) return;
    std::lock_guard<std::mutex> lock(handle->mu);
    handle->last_latents.reset();
    handle->lm.reset();
    handle->dit.reset();
    handle->decoder.reset();
    mx::clear_cache();
}

int32_t acemusic_mlx_lm_begin_session(
    AceMusicMlxHandle* handle,
    const int32_t* prompt_ids,
    size_t num_prompt_ids,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle) {
        write_err(err_buf, err_buf_len, "Null AceMusicMlxHandle");
        return -1;
    }
    try {
        apply_worker_qos();
        std::lock_guard<std::mutex> lock(handle->mu);
        mx::reset_peak_memory();
        handle->ensure_lm();
        handle->lm->begin_session(prompt_ids, num_prompt_ids);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

int32_t acemusic_mlx_lm_append_tokens(
    AceMusicMlxHandle* handle,
    const int32_t* token_ids,
    size_t num_token_ids,
    int32_t record_in_stage_history,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle) {
        write_err(err_buf, err_buf_len, "Null AceMusicMlxHandle");
        return -1;
    }
    try {
        apply_worker_qos();
        std::lock_guard<std::mutex> lock(handle->mu);
        handle->ensure_lm();
        handle->lm->append_tokens(
            token_ids,
            num_token_ids,
            record_in_stage_history != 0,
            ACE_LM_STAGE_PLAN);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

int32_t acemusic_mlx_lm_sample(
    AceMusicMlxHandle* handle,
    const AceLmSampleParams* params,
    AceCancelCallback cancel_cb,
    void* cancel_user_data,
    AceLmSampleResult* out_result,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle || !params || !out_result) {
        write_err(err_buf, err_buf_len, "Null pointer in acemusic_mlx_lm_sample");
        return -1;
    }
    try {
        apply_worker_qos();
        std::lock_guard<std::mutex> lock(handle->mu);
        handle->ensure_lm();
        std::memset(out_result, 0, sizeof(AceLmSampleResult));
        handle->lm->sample_stage(*params, cancel_cb, cancel_user_data, *out_result);
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

void acemusic_mlx_free_lm_result(AceLmSampleResult* res) {
    if (!res) return;
    if (res->token_ids) {
        std::free(res->token_ids);
        res->token_ids = nullptr;
    }
    res->num_tokens = 0;
}

int32_t acemusic_mlx_dit_prepare_condition(
    AceMusicMlxHandle* handle,
    const int32_t* prompt_ids,
    size_t num_prompt_ids,
    const int32_t* lyric_ids,
    size_t num_lyric_ids,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle) {
        write_err(err_buf, err_buf_len, "Null AceMusicMlxHandle");
        return -1;
    }
    try {
        apply_worker_qos();
        std::lock_guard<std::mutex> lock(handle->mu);
        handle->ensure_audio_models();
        return handle->dit->prepare_condition(prompt_ids, num_prompt_ids, lyric_ids, num_lyric_ids);
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

int32_t acemusic_mlx_render_window(
    AceMusicMlxHandle* handle,
    int32_t condition_id,
    const int32_t* music_codes,
    size_t num_frames,
    const float* ref_latents,
    size_t overlap_frames,
    size_t redo_frames,
    uint64_t seed,
    int32_t steps,
    float cfg_scale,
    int32_t dynamic_unpadded,
    size_t decode_start_sample,
    AceCancelCallback cancel_cb,
    void* cancel_user_data,
    float** out_latents_f32,
    float** out_pcm_interleaved_f32,
    size_t* out_pcm_frames,
    double* out_dit_sec,
    double* out_decoder_sec,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle || !music_codes || !out_latents_f32 || !out_pcm_interleaved_f32 || !out_pcm_frames) {
        write_err(err_buf, err_buf_len, "Null pointer in acemusic_mlx_render_window");
        return -1;
    }
    try {
        apply_worker_qos();
        std::lock_guard<std::mutex> lock(handle->mu);
        handle->ensure_audio_models();

        auto t_dit0 = std::chrono::steady_clock::now();
        mx::array latents = handle->dit->generate_window(
            condition_id,
            music_codes,
            static_cast<int>(num_frames),
            ref_latents,
            static_cast<int>(overlap_frames),
            static_cast<int>(redo_frames),
            seed,
            ACE_DIT_SAMPLER_MIDPOINT,
            steps,
            cfg_scale,
            dynamic_unpadded != 0,
            /*full_context=*/false,
            cancel_cb,
            cancel_user_data);
        double dit_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dit0).count();
        handle->last_latents = latents;

        if (cancel_cb && cancel_cb(cancel_user_data) != 0) {
            throw std::runtime_error("Generation cancelled before Spectral Audio Decoder");
        }

        auto t_dec0 = std::chrono::steady_clock::now();
        mx::array pcm = handle->decoder->decode(latents, decode_start_sample, 0, false);
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();

        size_t lat_elems = latents.size();
        float* lat_buf = static_cast<float*>(std::malloc(lat_elems * sizeof(float)));
        if (!lat_buf) throw std::bad_alloc();
        std::memcpy(lat_buf, latents.data<float>(), lat_elems * sizeof(float));

        size_t pcm_frames = static_cast<size_t>(pcm.shape(0));
        size_t pcm_elems = pcm_frames * 2;
        float* pcm_buf = nullptr;
        if (pcm_elems > 0) {
            pcm_buf = static_cast<float*>(std::malloc(pcm_elems * sizeof(float)));
            if (!pcm_buf) {
                std::free(lat_buf);
                throw std::bad_alloc();
            }
            std::memcpy(pcm_buf, pcm.data<float>(), pcm_elems * sizeof(float));
        }

        *out_latents_f32 = lat_buf;
        *out_pcm_interleaved_f32 = pcm_buf;
        *out_pcm_frames = pcm_frames;
        if (out_dit_sec) *out_dit_sec = dit_s;
        if (out_decoder_sec) *out_decoder_sec = dec_s;

        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

int32_t acemusic_mlx_dit_generate_window(
    AceMusicMlxHandle* handle,
    int32_t condition_id,
    const int32_t* music_codes,
    size_t num_frames,
    const float* ref_latents,
    size_t overlap_frames,
    size_t redo_frames,
    uint64_t seed,
    int32_t sampler,
    int32_t steps,
    float cfg_scale,
    int32_t dynamic_unpadded,
    int32_t full_context,
    AceCancelCallback cancel_cb,
    void* cancel_user_data,
    float** out_latents_f32,
    double* out_dit_sec,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle || !music_codes) {
        write_err(err_buf, err_buf_len, "Null pointer in acemusic_mlx_dit_generate_window");
        return -1;
    }
    try {
        apply_worker_qos();
        std::lock_guard<std::mutex> lock(handle->mu);
        handle->ensure_audio_models();

        std::optional<mx::array> gpu_ref;
        int ov = static_cast<int>(overlap_frames);
        if (ov > 0 && ref_latents == nullptr && handle->last_latents.has_value()) {
            int prev_frames = handle->last_latents->shape(0);
            if (ov <= prev_frames) {
                gpu_ref = mx::slice(*handle->last_latents, {prev_frames - ov, 0}, {prev_frames, acemusic::DIT_LATENT_DIM});
            }
        }

        auto t_dit0 = std::chrono::steady_clock::now();
        mx::array latents = handle->dit->generate_window(
            condition_id,
            music_codes,
            static_cast<int>(num_frames),
            ref_latents,
            ov,
            static_cast<int>(redo_frames),
            seed,
            sampler,
            steps,
            cfg_scale,
            dynamic_unpadded != 0,
            full_context != 0,
            cancel_cb,
            cancel_user_data,
            gpu_ref);
        double dit_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dit0).count();
        handle->last_latents = latents;

        if (out_latents_f32) {
            size_t lat_elems = latents.size();
            float* lat_buf = static_cast<float*>(std::malloc(lat_elems * sizeof(float)));
            if (!lat_buf) throw std::bad_alloc();
            std::memcpy(lat_buf, latents.data<float>(), lat_elems * sizeof(float));
            *out_latents_f32 = lat_buf;
        }
        if (out_dit_sec) *out_dit_sec = dit_s;
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

int32_t acemusic_mlx_decode_last_latents(
    AceMusicMlxHandle* handle,
    size_t decode_start_sample,
    size_t decode_end_sample,
    int32_t first_piece_only,
    float** out_pcm_interleaved_f32,
    size_t* out_pcm_frames,
    double* out_decoder_sec,
    char* err_buf,
    size_t err_buf_len) {
    if (!handle || !out_pcm_interleaved_f32 || !out_pcm_frames) {
        write_err(err_buf, err_buf_len, "Null pointer in acemusic_mlx_decode_last_latents");
        return -1;
    }
    try {
        apply_worker_qos();
        std::lock_guard<std::mutex> lock(handle->mu);
        handle->ensure_audio_models();
        if (!handle->last_latents.has_value()) {
            throw std::runtime_error("No cached DiT latents available for decoding");
        }

        auto t_dec0 = std::chrono::steady_clock::now();
        auto pieces = handle->decoder->decode_pieces(
            *handle->last_latents,
            decode_start_sample,
            decode_end_sample,
            first_piece_only != 0);
        double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();

        size_t pcm_frames = 0;
        for (const auto& p : pieces) {
            pcm_frames += static_cast<size_t>(p.shape(0));
        }
        size_t pcm_elems = pcm_frames * 2;
        float* pcm_buf = nullptr;
        if (pcm_elems > 0) {
            pcm_buf = static_cast<float*>(std::malloc(pcm_elems * sizeof(float)));
            if (!pcm_buf) throw std::bad_alloc();
            float* dst = pcm_buf;
            for (const auto& p : pieces) {
                mx::array pc = p.flags().row_contiguous ? p : mx::contiguous(p);
                if (!p.flags().row_contiguous) mx::eval(pc);
                size_t n = static_cast<size_t>(pc.shape(0)) * 2;
                std::memcpy(dst, pc.data<float>(), n * sizeof(float));
                dst += n;
            }
        }

        *out_pcm_interleaved_f32 = pcm_buf;
        *out_pcm_frames = pcm_frames;
        if (out_decoder_sec) *out_decoder_sec = dec_s;
        return 0;
    } catch (const std::exception& e) {
        write_err(err_buf, err_buf_len, e.what());
        return -1;
    }
}

void acemusic_mlx_free_f32(float* ptr) {
    if (ptr) std::free(ptr);
}

void acemusic_mlx_memory_stats(double* out_peak_mib) {
    if (out_peak_mib) {
        *out_peak_mib = static_cast<double>(mx::get_peak_memory()) / (1024.0 * 1024.0);
    }
}

} // extern "C"
