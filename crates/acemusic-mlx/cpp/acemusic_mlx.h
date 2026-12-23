#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AceMusicMlxHandle AceMusicMlxHandle;

enum AceLmStage : int32_t {
    ACE_LM_STAGE_PLAN  = 0,
    ACE_LM_STAGE_ABC   = 1,
    ACE_LM_STAGE_MUSIC = 2,
};

enum AceDitSampler : int32_t {
    ACE_DIT_SAMPLER_MIDPOINT = 0, // Official ACE-Music-V1-Flash default (16 steps = 32 NFE)
    ACE_DIT_SAMPLER_AB3      = 1, // Variable-step 3rd-order Adams-Bashforth (15 steps = 16 NFE)
    ACE_DIT_SAMPLER_EULER    = 2, // Reference Euler (50 steps = 50 NFE)
};

typedef struct {
    char device_name[128];
    char architecture[64];
    int32_t gpu_generation;
    int32_t macos_major;
    int32_t macos_minor;
    double total_ram_gib;
    int32_t has_metal4_tensor_ops;
    int32_t has_simdgroup_matrix;
    int32_t keep_all_models_resident;
    uint64_t cache_limit_bytes;
} AceHardwareInfo;

typedef struct {
    int32_t weight_bits;          // 4 or 8 (drafter always enforces >= 8-bit floor)
    int32_t loop_depth;           // 1, 2, or 3 (default 2)
    int32_t use_custom_metal;     // 1 = enable custom Metal operators
    int32_t keep_models_resident; // -1 = auto from hardware RAM tier, 0 = false, 1 = true
} AceEngineConfig;

typedef struct {
    int32_t stage;                // AceLmStage
    int32_t max_new_tokens;
    float temperature;
    int32_t top_k;
    float top_p;
    float repetition_penalty;
    int32_t repetition_window;
    uint64_t seed;
    int32_t draft_cap;            // <= 0 uses optimal stage default (7 for plan/abc, 4 for music)
    int32_t reset_stage_history;  // 1 when entering a new stage, 0 when continuing chunked music sampling
    const int32_t* stop_token_ids;
    size_t num_stop_token_ids;
} AceLmSampleParams;

typedef struct {
    int32_t* token_ids;
    size_t num_tokens;
    int32_t hit_stop_token;
    int32_t stop_token_id;
    size_t rounds;
    size_t drafted_tokens;
    size_t accepted_tokens;
    double elapsed_sec;
} AceLmSampleResult;

// Callback allowing instant job cancellation from Rust / Swift / Oxitone DAW.
// Return non-zero to abort immediately.
typedef int32_t (*AceCancelCallback)(void* user_data);

int32_t acemusic_mlx_probe_hardware(AceHardwareInfo* out_info);

AceMusicMlxHandle* acemusic_mlx_create(
    const char* flash_dir,
    const AceEngineConfig* cfg,
    char* err_buf,
    size_t err_buf_len);

void acemusic_mlx_destroy(AceMusicMlxHandle* handle);

void acemusic_mlx_unload_lm(AceMusicMlxHandle* handle);
void acemusic_mlx_unload_all(AceMusicMlxHandle* handle);

// Reset LM + DSpark caches and prefill initial chat prompt tokens (must have num_prompt_ids >= 2).
int32_t acemusic_mlx_lm_begin_session(
    AceMusicMlxHandle* handle,
    const int32_t* prompt_ids,
    size_t num_prompt_ids,
    char* err_buf,
    size_t err_buf_len);

// Append teacher-forced / separator tokens (e.g. "\n\n" [271] or forced YAML fields) without re-prefilling.
int32_t acemusic_mlx_lm_append_tokens(
    AceMusicMlxHandle* handle,
    const int32_t* token_ids,
    size_t num_token_ids,
    int32_t record_in_stage_history,
    char* err_buf,
    size_t err_buf_len);

// Speculatively sample tokens for the given stage using Looped Qwen3.5 + 8-bit DSpark Drafter.
int32_t acemusic_mlx_lm_sample(
    AceMusicMlxHandle* handle,
    const AceLmSampleParams* params,
    AceCancelCallback cancel_cb,
    void* cancel_user_data,
    AceLmSampleResult* out_result,
    char* err_buf,
    size_t err_buf_len);

void acemusic_mlx_free_lm_result(AceLmSampleResult* res);

// Encode DiT text & lyric token sequences into the DiT conditioning cache (with 8-entry internal LRU).
// Returns a positive condition_handle_id (>= 1), or <= 0 on error.
int32_t acemusic_mlx_dit_prepare_condition(
    AceMusicMlxHandle* handle,
    const int32_t* prompt_ids,
    size_t num_prompt_ids,
    const int32_t* lyric_ids,
    size_t num_lyric_ids,
    char* err_buf,
    size_t err_buf_len);

// Render one DiT Flow-Matching window + 48 kHz Spectral Audio Decoder in one GPU-resident call!
// - `music_codes`: [num_frames] raw music token codes in [0, 32767] (1 <= num_frames <= 768).
// - `ref_latents`: optional [overlap_frames * 128] row-major float32 reference latents (NULL if overlap_frames == 0).
// - `overlap_frames`: number of reference frames at the start of this window (0 for first window).
// - `redo_frames`: number of seam frames to blend at the end of overlap (e.g. 16; 0 for first window).
// - `steps`: ODE steps (default 15 -> 16 NFE AB3).
// - `cfg_scale`: guidance scale (default 1.0 for Flash).
// - `dynamic_unpadded`: 1 to run DiT at exact `num_frames` (fast micro-window / short window!), 0 to pad to 768.
// - `decode_start_sample`: sample offset into this window [0 .. num_frames * 1920) to start decoding from.
// Outputs:
// - `out_latents_f32`: newly allocated [num_frames * 128] float32 latents (caller frees via acemusic_mlx_free_f32).
// - `out_pcm_interleaved_f32`: newly allocated [(num_frames * 1920 - decode_start_sample) * 2] stereo interleaved float32 PCM.
// - `out_pcm_frames`: number of stereo sample frames emitted (`num_frames * 1920 - decode_start_sample`).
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
    size_t err_buf_len);

// Run DiT Flow-Matching and retain the generated latents GPU-resident in `handle` for zero-copy decoding.
// - `ref_latents`: optional [overlap_frames * 128] float32 buffer; if NULL while `overlap_frames > 0`,
//   automatically slices the trailing `overlap_frames` directly on GPU from `handle`'s previous window latents!
// - `out_latents_f32`: optional output pointer; pass NULL to keep latents strictly GPU-resident with zero host copy!
// - `sampler`: AceDitSampler (0=midpoint [default], 1=ab3, 2=euler)
// - `full_context`: 1 for official non-streaming whole-song DiT (arbitrary frame length, even-padded with mask_id=0);
//                   0 for streaming window (1 <= num_frames <= 768).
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
    size_t err_buf_len);

// Decode a sample range [decode_start_sample .. decode_end_sample) from the last GPU-resident DiT latents.
// - `decode_end_sample`: 0 means decode through the end of the latent window.
// - `first_piece_only`: 1 decodes ONLY the single first 128-frame chunk covering `decode_start_sample`
//   (for immediate <200ms first-audio emission while keeping exact zero-margin quality!).
int32_t acemusic_mlx_decode_last_latents(
    AceMusicMlxHandle* handle,
    size_t decode_start_sample,
    size_t decode_end_sample,
    int32_t first_piece_only,
    float** out_pcm_interleaved_f32,
    size_t* out_pcm_frames,
    double* out_decoder_sec,
    char* err_buf,
    size_t err_buf_len);

void acemusic_mlx_free_f32(float* ptr);

void acemusic_mlx_memory_stats(
    double* out_peak_mib);

#ifdef __cplusplus
}
#endif
