//! # `acemusic-mlx`
//!
//! Pure Rust + C++20/Metal (`libmlx`) native Apple Silicon inference and streaming engine
//! for **ACE-Music-V1-Flash** (Looped Qwen3.5-2B + 8-bit DSpark speculative drafter +
//! 2B Flow-Matching DiT + 48 kHz Spectral Audio Decoder), shared between **EndlessLo** and **Oxitone**.

pub mod ffi;
pub mod mastering;
pub mod model_store;
pub mod stages;
pub mod tokenizer;

pub use ffi::{
    peak_mlx_memory_mib, probe_hardware, AceError, AceResult, DitSampler, EngineConfig,
    HardwareProfile, LmStageStats,
};
pub use mastering::{
    apply_tail_micro_fade, master_stereo_48k_in_place, measure_integrated_lufs_48k,
    write_wav_24bit_atomic, MasteringStats, DEFAULT_CEILING_DBTP, DEFAULT_TARGET_LUFS, SAMPLE_RATE,
};
pub use model_store::{
    default_models_root, download_url_fast, ensure_flash_weights, is_valid_flash_dir,
    resolve_flash_dir,
};
pub use stages::{
    build_chat_prompt, enrich_prompt_with_context, format_dit_conditions, AudioStreamChunk,
    GenerationMetrics, GenerationOutput, GenerationRequest, ParsedPlanMetadata,
};

use ffi::NativeMlxHandle;
use stages::run_generation_pipeline;
use std::path::{Path, PathBuf};
use tokenizer::AceTokenizers;

/// Thread-safe resident `ACE-Music-V1-Flash` Apple Silicon MLX generator.
pub struct AceMusicEngine {
    flash_dir: PathBuf,
    config: EngineConfig,
    hardware: HardwareProfile,
    keep_resident: bool,
    tokenizers: AceTokenizers,
    mlx: NativeMlxHandle,
}

impl AceMusicEngine {
    /// Load and initialize `AceMusicEngine` from `models_dir` (or auto-discovered cache if `None`).
    pub fn new(models_dir: Option<&Path>, config: EngineConfig) -> AceResult<Self> {
        let flash_dir = resolve_flash_dir(models_dir, config.weight_bits)?;
        let hardware = probe_hardware()?;
        let keep_resident = config
            .keep_models_resident
            .unwrap_or(hardware.keep_all_models_resident);
        let tokenizers = AceTokenizers::load(&flash_dir)?;
        let mlx = NativeMlxHandle::new(&flash_dir, config)?;

        Ok(Self {
            flash_dir,
            config,
            hardware,
            keep_resident,
            tokenizers,
            mlx,
        })
    }

    pub fn flash_dir(&self) -> &Path {
        &self.flash_dir
    }

    pub fn config(&self) -> EngineConfig {
        self.config
    }

    pub fn hardware(&self) -> &HardwareProfile {
        &self.hardware
    }

    /// Release only the Looped LM + DSpark weights from GPU memory while keeping DiT + Decoder warm.
    pub fn unload_lm(&self) {
        self.mlx.unload_lm();
    }

    /// Release all loaded MLX weights and clear the Metal buffer allocator cache.
    pub fn unload_all(&self) {
        self.mlx.unload_all();
    }

    /// Generate a full song synchronously without streaming callbacks.
    pub fn generate(&self, req: &GenerationRequest) -> AceResult<GenerationOutput> {
        run_generation_pipeline(
            &self.mlx,
            &self.tokenizers,
            self.keep_resident,
            req,
            None,
            None,
            None,
        )
    }

    /// Stream full DiT windows from the start, without a short bootstrap.
    /// The plan still asks for the original duration. Allow the LM to produce
    /// an end token up to `tail_room_seconds` later (600 s total maximum).
    /// On memory-constrained devices sample the entire LM sequence first.
    pub fn generate_windowed(
        &self,
        req: &GenerationRequest,
        tail_room_seconds: f32,
        on_chunk: &mut dyn FnMut(AudioStreamChunk),
        is_cancelled: &dyn Fn() -> bool,
    ) -> AceResult<GenerationOutput> {
        stages::run_pipeline(
            &self.mlx,
            &self.tokenizers,
            self.keep_resident,
            req,
            Some(tail_room_seconds),
            None,
            Some(on_chunk),
            Some(is_cancelled),
        )
    }

    /// Generate a song with live progress strings, `<1s` streaming first-window PCM chunks,
    /// and instant cancellation support.
    pub fn generate_with_callbacks(
        &self,
        req: &GenerationRequest,
        on_progress: Option<&mut dyn FnMut(&str)>,
        on_chunk: Option<&mut dyn FnMut(AudioStreamChunk)>,
        is_cancelled: Option<&dyn Fn() -> bool>,
    ) -> AceResult<GenerationOutput> {
        run_generation_pipeline(
            &self.mlx,
            &self.tokenizers,
            self.keep_resident,
            req,
            on_progress,
            on_chunk,
            is_cancelled,
        )
    }
}
