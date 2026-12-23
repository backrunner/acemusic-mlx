use serde::{Deserialize, Serialize};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_float, c_void};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AceError {
    #[error("MLX native backend unavailable on this platform/build")]
    NativeUnavailable,
    #[error("Model files missing or invalid: {0}")]
    ModelNotFound(String),
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),
    #[error("Prompt / plan parsing error: {0}")]
    PlanParse(String),
    #[error("MLX inference failed: {0}")]
    Inference(String),
    #[error("Generation cancelled")]
    Cancelled,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub type AceResult<T> = Result<T, AceError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub device_name: String,
    pub architecture: String,
    pub gpu_generation: i32,
    pub macos_version: (i32, i32),
    pub total_ram_gib: f64,
    pub memory_tier: String,
    pub has_metal4_tensor_ops: bool,
    pub has_simdgroup_matrix: bool,
    pub keep_all_models_resident: bool,
    pub cache_limit_bytes: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct EngineConfig {
    pub weight_bits: u8,
    pub loop_depth: u8,
    pub use_custom_metal: bool,
    pub keep_models_resident: Option<bool>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            weight_bits: 4,
            loop_depth: 2,
            use_custom_metal: true,
            keep_models_resident: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum LmStage {
    Plan = 0,
    Abc = 1,
    Music = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(i32)]
pub enum DitSampler {
    /// Official ACE-Music-V1-Flash default: 2nd-order explicit Midpoint (16 steps = 32 NFE).
    #[default]
    Midpoint = 0,
    /// Variable-step 3rd-order Adams-Bashforth (15 steps = 16 NFE).
    Ab3 = 1,
    /// Reference 1st-order Euler (50 steps = 50 NFE).
    Euler = 2,
}

impl DitSampler {
    pub fn default_steps(self) -> u32 {
        match self {
            DitSampler::Midpoint => 16,
            DitSampler::Ab3 => 15,
            DitSampler::Euler => 50,
        }
    }

    pub fn from_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "midpoint" | "mid" => Some(DitSampler::Midpoint),
            "ab3" => Some(DitSampler::Ab3),
            "euler" => Some(DitSampler::Euler),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DitWindowOutput {
    pub latents_f32: Vec<f32>, // [num_frames * 128]
    pub dit_sec: f64,
}

#[derive(Debug, Clone)]
pub struct DecodeOutput {
    pub pcm_interleaved_f32: Vec<f32>, // [pcm_frames * 2]
    pub pcm_frames: usize,
    pub decoder_sec: f64,
}

#[derive(Debug, Clone)]
pub struct LmSampleOptions<'a> {
    pub stage: LmStage,
    pub max_new_tokens: usize,
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub repetition_window: i32,
    pub seed: u64,
    pub draft_cap: i32,
    pub reset_stage_history: bool,
    pub stop_token_ids: &'a [i32],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LmStageStats {
    pub tokens: usize,
    pub rounds: usize,
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub acceptance_rate: f64,
    pub elapsed_sec: f64,
    pub tokens_per_sec: f64,
}

#[derive(Debug, Clone)]
pub struct LmSampleOutput {
    pub token_ids: Vec<i32>,
    pub hit_stop_token: bool,
    pub stop_token_id: i32,
    pub stats: LmStageStats,
}

#[derive(Debug, Clone)]
pub struct WindowRenderOutput {
    pub latents_f32: Vec<f32>,         // [num_frames * 128]
    pub pcm_interleaved_f32: Vec<f32>, // [pcm_frames * 2]
    pub pcm_frames: usize,
    pub dit_sec: f64,
    pub decoder_sec: f64,
}

#[cfg(has_mlx_native)]
mod raw {
    use super::*;

    #[repr(C)]
    pub struct AceMusicMlxHandle {
        _private: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct AceHardwareInfo {
        pub device_name: [c_char; 128],
        pub architecture: [c_char; 64],
        pub gpu_generation: i32,
        pub macos_major: i32,
        pub macos_minor: i32,
        pub total_ram_gib: f64,
        pub has_metal4_tensor_ops: i32,
        pub has_simdgroup_matrix: i32,
        pub keep_all_models_resident: i32,
        pub cache_limit_bytes: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct AceEngineConfig {
        pub weight_bits: i32,
        pub loop_depth: i32,
        pub use_custom_metal: i32,
        pub keep_models_resident: i32,
    }

    #[repr(C)]
    pub struct AceLmSampleParams {
        pub stage: i32,
        pub max_new_tokens: i32,
        pub temperature: c_float,
        pub top_k: i32,
        pub top_p: c_float,
        pub repetition_penalty: c_float,
        pub repetition_window: i32,
        pub seed: u64,
        pub draft_cap: i32,
        pub reset_stage_history: i32,
        pub stop_token_ids: *const i32,
        pub num_stop_token_ids: usize,
    }

    #[repr(C)]
    pub struct AceLmSampleResult {
        pub token_ids: *mut i32,
        pub num_tokens: usize,
        pub hit_stop_token: i32,
        pub stop_token_id: i32,
        pub rounds: usize,
        pub drafted_tokens: usize,
        pub accepted_tokens: usize,
        pub elapsed_sec: f64,
    }

    pub type AceCancelCallback = Option<unsafe extern "C" fn(*mut c_void) -> i32>;

    extern "C" {
        pub fn acemusic_mlx_probe_hardware(out_info: *mut AceHardwareInfo) -> i32;

        pub fn acemusic_mlx_create(
            flash_dir: *const c_char,
            cfg: *const AceEngineConfig,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> *mut AceMusicMlxHandle;

        pub fn acemusic_mlx_destroy(handle: *mut AceMusicMlxHandle);
        pub fn acemusic_mlx_unload_lm(handle: *mut AceMusicMlxHandle);
        pub fn acemusic_mlx_unload_all(handle: *mut AceMusicMlxHandle);

        pub fn acemusic_mlx_lm_begin_session(
            handle: *mut AceMusicMlxHandle,
            prompt_ids: *const i32,
            num_prompt_ids: usize,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;

        pub fn acemusic_mlx_lm_append_tokens(
            handle: *mut AceMusicMlxHandle,
            token_ids: *const i32,
            num_token_ids: usize,
            record_in_stage_history: i32,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;

        pub fn acemusic_mlx_lm_sample(
            handle: *mut AceMusicMlxHandle,
            params: *const AceLmSampleParams,
            cancel_cb: AceCancelCallback,
            cancel_user_data: *mut c_void,
            out_result: *mut AceLmSampleResult,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;

        pub fn acemusic_mlx_free_lm_result(res: *mut AceLmSampleResult);

        pub fn acemusic_mlx_dit_prepare_condition(
            handle: *mut AceMusicMlxHandle,
            prompt_ids: *const i32,
            num_prompt_ids: usize,
            lyric_ids: *const i32,
            num_lyric_ids: usize,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;

        pub fn acemusic_mlx_render_window(
            handle: *mut AceMusicMlxHandle,
            condition_id: i32,
            music_codes: *const i32,
            num_frames: usize,
            ref_latents: *const c_float,
            overlap_frames: usize,
            redo_frames: usize,
            seed: u64,
            steps: i32,
            cfg_scale: c_float,
            dynamic_unpadded: i32,
            decode_start_sample: usize,
            cancel_cb: AceCancelCallback,
            cancel_user_data: *mut c_void,
            out_latents_f32: *mut *mut c_float,
            out_pcm_interleaved_f32: *mut *mut c_float,
            out_pcm_frames: *mut usize,
            out_dit_sec: *mut f64,
            out_decoder_sec: *mut f64,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;

        pub fn acemusic_mlx_dit_generate_window(
            handle: *mut AceMusicMlxHandle,
            condition_id: i32,
            music_codes: *const i32,
            num_frames: usize,
            ref_latents: *const c_float,
            overlap_frames: usize,
            redo_frames: usize,
            seed: u64,
            sampler: i32,
            steps: i32,
            cfg_scale: c_float,
            dynamic_unpadded: i32,
            full_context: i32,
            cancel_cb: AceCancelCallback,
            cancel_user_data: *mut c_void,
            out_latents_f32: *mut *mut c_float,
            out_dit_sec: *mut f64,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;

        pub fn acemusic_mlx_decode_last_latents(
            handle: *mut AceMusicMlxHandle,
            decode_start_sample: usize,
            decode_end_sample: usize,
            first_piece_only: i32,
            out_pcm_interleaved_f32: *mut *mut c_float,
            out_pcm_frames: *mut usize,
            out_decoder_sec: *mut f64,
            err_buf: *mut c_char,
            err_buf_len: usize,
        ) -> i32;

        pub fn acemusic_mlx_free_f32(ptr: *mut c_float);
        pub fn acemusic_mlx_memory_stats(out_peak_mib: *mut f64);
    }
}

#[cfg(has_mlx_native)]
unsafe extern "C" fn trampoline_cancel(user_data: *mut c_void) -> i32 {
    if user_data.is_null() {
        return 0;
    }
    let cb = &*(user_data as *const &dyn Fn() -> bool);
    if cb() {
        1
    } else {
        0
    }
}

fn c_buf_to_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub fn probe_hardware() -> AceResult<HardwareProfile> {
    #[cfg(has_mlx_native)]
    {
        let mut info = raw::AceHardwareInfo {
            device_name: [0; 128],
            architecture: [0; 64],
            gpu_generation: 0,
            macos_major: 0,
            macos_minor: 0,
            total_ram_gib: 0.0,
            has_metal4_tensor_ops: 0,
            has_simdgroup_matrix: 0,
            keep_all_models_resident: 0,
            cache_limit_bytes: 0,
        };
        let rc = unsafe { raw::acemusic_mlx_probe_hardware(&mut info) };
        if rc != 0 {
            return Err(AceError::Inference(
                "Failed to probe Apple Silicon MLX device".into(),
            ));
        }
        let tier = if info.total_ram_gib >= 23.0 {
            "studio"
        } else if info.total_ram_gib >= 14.0 {
            "standard"
        } else {
            "compact"
        };
        Ok(HardwareProfile {
            device_name: c_buf_to_string(&info.device_name),
            architecture: c_buf_to_string(&info.architecture),
            gpu_generation: info.gpu_generation,
            macos_version: (info.macos_major, info.macos_minor),
            total_ram_gib: (info.total_ram_gib * 100.0).round() / 100.0,
            memory_tier: tier.to_string(),
            has_metal4_tensor_ops: info.has_metal4_tensor_ops != 0,
            has_simdgroup_matrix: info.has_simdgroup_matrix != 0,
            keep_all_models_resident: info.keep_all_models_resident != 0,
            cache_limit_bytes: info.cache_limit_bytes,
        })
    }
    #[cfg(not(has_mlx_native))]
    {
        Err(AceError::NativeUnavailable)
    }
}

pub fn peak_mlx_memory_mib() -> f64 {
    #[cfg(has_mlx_native)]
    {
        let mut mib = 0.0f64;
        unsafe { raw::acemusic_mlx_memory_stats(&mut mib) };
        (mib * 10.0).round() / 10.0
    }
    #[cfg(not(has_mlx_native))]
    {
        0.0
    }
}

pub struct NativeMlxHandle {
    #[cfg(has_mlx_native)]
    ptr: *mut raw::AceMusicMlxHandle,
}

unsafe impl Send for NativeMlxHandle {}
unsafe impl Sync for NativeMlxHandle {}

impl NativeMlxHandle {
    pub fn new(flash_dir: &Path, cfg: EngineConfig) -> AceResult<Self> {
        #[cfg(has_mlx_native)]
        {
            let c_path = CString::new(flash_dir.to_string_lossy().as_bytes())
                .map_err(|_| AceError::ModelNotFound("Invalid NUL byte in path".into()))?;
            let raw_cfg = raw::AceEngineConfig {
                weight_bits: cfg.weight_bits as i32,
                loop_depth: cfg.loop_depth as i32,
                use_custom_metal: if cfg.use_custom_metal { 1 } else { 0 },
                keep_models_resident: match cfg.keep_models_resident {
                    None => -1,
                    Some(false) => 0,
                    Some(true) => 1,
                },
            };
            let mut err = [0 as c_char; 1024];
            let ptr = unsafe {
                raw::acemusic_mlx_create(c_path.as_ptr(), &raw_cfg, err.as_mut_ptr(), err.len())
            };
            if ptr.is_null() {
                return Err(AceError::Inference(c_buf_to_string(&err)));
            }
            Ok(Self { ptr })
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = (flash_dir, cfg);
            Err(AceError::NativeUnavailable)
        }
    }

    pub fn unload_lm(&self) {
        #[cfg(has_mlx_native)]
        unsafe {
            raw::acemusic_mlx_unload_lm(self.ptr);
        }
    }

    pub fn unload_all(&self) {
        #[cfg(has_mlx_native)]
        unsafe {
            raw::acemusic_mlx_unload_all(self.ptr);
        }
    }

    pub fn lm_begin_session(&self, prompt_ids: &[i32]) -> AceResult<()> {
        #[cfg(has_mlx_native)]
        {
            let mut err = [0 as c_char; 1024];
            let rc = unsafe {
                raw::acemusic_mlx_lm_begin_session(
                    self.ptr,
                    prompt_ids.as_ptr(),
                    prompt_ids.len(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if rc != 0 {
                return Err(AceError::Inference(c_buf_to_string(&err)));
            }
            Ok(())
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = prompt_ids;
            Err(AceError::NativeUnavailable)
        }
    }

    pub fn lm_append_tokens(&self, token_ids: &[i32], record_in_history: bool) -> AceResult<()> {
        #[cfg(has_mlx_native)]
        {
            if token_ids.is_empty() {
                return Ok(());
            }
            let mut err = [0 as c_char; 1024];
            let rc = unsafe {
                raw::acemusic_mlx_lm_append_tokens(
                    self.ptr,
                    token_ids.as_ptr(),
                    token_ids.len(),
                    if record_in_history { 1 } else { 0 },
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if rc != 0 {
                return Err(AceError::Inference(c_buf_to_string(&err)));
            }
            Ok(())
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = (token_ids, record_in_history);
            Err(AceError::NativeUnavailable)
        }
    }

    pub fn lm_sample(
        &self,
        opts: &LmSampleOptions<'_>,
        is_cancelled: Option<&dyn Fn() -> bool>,
    ) -> AceResult<LmSampleOutput> {
        #[cfg(has_mlx_native)]
        {
            let params = raw::AceLmSampleParams {
                stage: opts.stage as i32,
                max_new_tokens: opts.max_new_tokens as i32,
                temperature: opts.temperature,
                top_k: opts.top_k,
                top_p: opts.top_p,
                repetition_penalty: opts.repetition_penalty,
                repetition_window: opts.repetition_window,
                seed: opts.seed,
                draft_cap: opts.draft_cap,
                reset_stage_history: if opts.reset_stage_history { 1 } else { 0 },
                stop_token_ids: if opts.stop_token_ids.is_empty() {
                    std::ptr::null()
                } else {
                    opts.stop_token_ids.as_ptr()
                },
                num_stop_token_ids: opts.stop_token_ids.len(),
            };

            let mut res = raw::AceLmSampleResult {
                token_ids: std::ptr::null_mut(),
                num_tokens: 0,
                hit_stop_token: 0,
                stop_token_id: -1,
                rounds: 0,
                drafted_tokens: 0,
                accepted_tokens: 0,
                elapsed_sec: 0.0,
            };
            let mut err = [0 as c_char; 1024];
            let mut cb_box: Option<&dyn Fn() -> bool> = is_cancelled;
            let (cb_fn, cb_ud): (raw::AceCancelCallback, *mut c_void) = match cb_box.as_mut() {
                Some(f) => (
                    Some(trampoline_cancel),
                    (f as *mut &dyn Fn() -> bool).cast(),
                ),
                None => (None, std::ptr::null_mut()),
            };

            let rc = unsafe {
                raw::acemusic_mlx_lm_sample(
                    self.ptr,
                    &params,
                    cb_fn,
                    cb_ud,
                    &mut res,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if rc != 0 {
                let msg = c_buf_to_string(&err);
                if msg.contains("cancelled") {
                    return Err(AceError::Cancelled);
                }
                return Err(AceError::Inference(msg));
            }

            let num_emitted = res.num_tokens;
            let tokens = if !res.token_ids.is_null() && num_emitted > 0 {
                unsafe { std::slice::from_raw_parts(res.token_ids, num_emitted) }.to_vec()
            } else {
                Vec::new()
            };
            unsafe { raw::acemusic_mlx_free_lm_result(&mut res) };

            let acc_rate = if res.drafted_tokens > 0 {
                res.accepted_tokens as f64 / res.drafted_tokens as f64
            } else {
                0.0
            };
            let tps = if res.elapsed_sec > 1e-6 {
                tokens.len() as f64 / res.elapsed_sec
            } else {
                0.0
            };

            Ok(LmSampleOutput {
                token_ids: tokens,
                hit_stop_token: res.hit_stop_token != 0,
                stop_token_id: res.stop_token_id,
                stats: LmStageStats {
                    tokens: num_emitted,
                    rounds: res.rounds,
                    drafted_tokens: res.drafted_tokens,
                    accepted_tokens: res.accepted_tokens,
                    acceptance_rate: (acc_rate * 1000.0).round() / 1000.0,
                    elapsed_sec: (res.elapsed_sec * 1000.0).round() / 1000.0,
                    tokens_per_sec: (tps * 10.0).round() / 10.0,
                },
            })
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = (opts, is_cancelled);
            Err(AceError::NativeUnavailable)
        }
    }

    pub fn dit_prepare_condition(&self, prompt_ids: &[i32], lyric_ids: &[i32]) -> AceResult<i32> {
        #[cfg(has_mlx_native)]
        {
            let mut err = [0 as c_char; 1024];
            let cid = unsafe {
                raw::acemusic_mlx_dit_prepare_condition(
                    self.ptr,
                    prompt_ids.as_ptr(),
                    prompt_ids.len(),
                    lyric_ids.as_ptr(),
                    lyric_ids.len(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if cid <= 0 {
                return Err(AceError::Inference(c_buf_to_string(&err)));
            }
            Ok(cid)
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = (prompt_ids, lyric_ids);
            Err(AceError::NativeUnavailable)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_window(
        &self,
        condition_id: i32,
        music_codes: &[i32],
        ref_latents: Option<&[f32]>,
        overlap_frames: usize,
        redo_frames: usize,
        seed: u64,
        steps: i32,
        cfg_scale: f32,
        dynamic_unpadded: bool,
        decode_start_sample: usize,
        is_cancelled: Option<&dyn Fn() -> bool>,
    ) -> AceResult<WindowRenderOutput> {
        #[cfg(has_mlx_native)]
        {
            let mut out_lat: *mut c_float = std::ptr::null_mut();
            let mut out_pcm: *mut c_float = std::ptr::null_mut();
            let mut out_frames: usize = 0;
            let mut dit_sec: f64 = 0.0;
            let mut dec_sec: f64 = 0.0;
            let mut err = [0 as c_char; 1024];

            let mut cb_box: Option<&dyn Fn() -> bool> = is_cancelled;
            let (cb_fn, cb_ud): (raw::AceCancelCallback, *mut c_void) = match cb_box.as_mut() {
                Some(f) => (
                    Some(trampoline_cancel),
                    (f as *mut &dyn Fn() -> bool).cast(),
                ),
                None => (None, std::ptr::null_mut()),
            };

            let ref_ptr = match ref_latents {
                Some(s) if !s.is_empty() && overlap_frames > 0 => s.as_ptr(),
                _ => std::ptr::null(),
            };

            let rc = unsafe {
                raw::acemusic_mlx_render_window(
                    self.ptr,
                    condition_id,
                    music_codes.as_ptr(),
                    music_codes.len(),
                    ref_ptr,
                    overlap_frames,
                    redo_frames,
                    seed,
                    steps,
                    cfg_scale,
                    if dynamic_unpadded { 1 } else { 0 },
                    decode_start_sample,
                    cb_fn,
                    cb_ud,
                    &mut out_lat,
                    &mut out_pcm,
                    &mut out_frames,
                    &mut dit_sec,
                    &mut dec_sec,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };

            if rc != 0 {
                let msg = c_buf_to_string(&err);
                if msg.contains("cancelled") {
                    return Err(AceError::Cancelled);
                }
                return Err(AceError::Inference(msg));
            }

            let lat_len = music_codes.len() * 128;
            let lat_vec = if !out_lat.is_null() && lat_len > 0 {
                unsafe { std::slice::from_raw_parts(out_lat, lat_len) }.to_vec()
            } else {
                Vec::new()
            };
            let pcm_len = out_frames * 2;
            let pcm_vec = if !out_pcm.is_null() && pcm_len > 0 {
                unsafe { std::slice::from_raw_parts(out_pcm, pcm_len) }.to_vec()
            } else {
                Vec::new()
            };

            unsafe {
                raw::acemusic_mlx_free_f32(out_lat);
                raw::acemusic_mlx_free_f32(out_pcm);
            }

            Ok(WindowRenderOutput {
                latents_f32: lat_vec,
                pcm_interleaved_f32: pcm_vec,
                pcm_frames: out_frames,
                dit_sec,
                decoder_sec: dec_sec,
            })
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = (
                condition_id,
                music_codes,
                ref_latents,
                overlap_frames,
                redo_frames,
                seed,
                steps,
                cfg_scale,
                dynamic_unpadded,
                decode_start_sample,
                is_cancelled,
            );
            Err(AceError::NativeUnavailable)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dit_generate_window_gpu(
        &self,
        condition_id: i32,
        music_codes: &[i32],
        ref_latents: Option<&[f32]>,
        overlap_frames: usize,
        redo_frames: usize,
        seed: u64,
        sampler: DitSampler,
        steps: i32,
        cfg_scale: f32,
        dynamic_unpadded: bool,
        full_context: bool,
        return_latents: bool,
        is_cancelled: Option<&dyn Fn() -> bool>,
    ) -> AceResult<DitWindowOutput> {
        #[cfg(has_mlx_native)]
        {
            let mut out_lat: *mut c_float = std::ptr::null_mut();
            let mut dit_sec: f64 = 0.0;
            let mut err = [0 as c_char; 1024];

            let mut cb_box: Option<&dyn Fn() -> bool> = is_cancelled;
            let (cb_fn, cb_ud): (raw::AceCancelCallback, *mut c_void) = match cb_box.as_mut() {
                Some(f) => (
                    Some(trampoline_cancel),
                    (f as *mut &dyn Fn() -> bool).cast(),
                ),
                None => (None, std::ptr::null_mut()),
            };

            let ref_ptr = match ref_latents {
                Some(s) if !s.is_empty() && overlap_frames > 0 => s.as_ptr(),
                _ => std::ptr::null(),
            };
            let out_lat_ptr: *mut *mut c_float = if return_latents {
                &mut out_lat
            } else {
                std::ptr::null_mut()
            };

            let rc = unsafe {
                raw::acemusic_mlx_dit_generate_window(
                    self.ptr,
                    condition_id,
                    music_codes.as_ptr(),
                    music_codes.len(),
                    ref_ptr,
                    overlap_frames,
                    redo_frames,
                    seed,
                    sampler as i32,
                    steps,
                    cfg_scale,
                    if dynamic_unpadded { 1 } else { 0 },
                    if full_context { 1 } else { 0 },
                    cb_fn,
                    cb_ud,
                    out_lat_ptr,
                    &mut dit_sec,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };

            if rc != 0 {
                let msg = c_buf_to_string(&err);
                if msg.contains("cancelled") {
                    return Err(AceError::Cancelled);
                }
                return Err(AceError::Inference(msg));
            }

            let lat_len = music_codes.len() * 128;
            let lat_vec = if return_latents && !out_lat.is_null() && lat_len > 0 {
                unsafe { std::slice::from_raw_parts(out_lat, lat_len) }.to_vec()
            } else {
                Vec::new()
            };
            if !out_lat.is_null() {
                unsafe { raw::acemusic_mlx_free_f32(out_lat) };
            }

            Ok(DitWindowOutput {
                latents_f32: lat_vec,
                dit_sec,
            })
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = (
                condition_id,
                music_codes,
                ref_latents,
                overlap_frames,
                redo_frames,
                seed,
                sampler,
                steps,
                cfg_scale,
                dynamic_unpadded,
                full_context,
                return_latents,
                is_cancelled,
            );
            Err(AceError::NativeUnavailable)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn dit_generate_window(
        &self,
        condition_id: i32,
        music_codes: &[i32],
        ref_latents: Option<&[f32]>,
        overlap_frames: usize,
        redo_frames: usize,
        seed: u64,
        sampler: DitSampler,
        steps: i32,
        cfg_scale: f32,
        dynamic_unpadded: bool,
        full_context: bool,
        is_cancelled: Option<&dyn Fn() -> bool>,
    ) -> AceResult<DitWindowOutput> {
        self.dit_generate_window_gpu(
            condition_id,
            music_codes,
            ref_latents,
            overlap_frames,
            redo_frames,
            seed,
            sampler,
            steps,
            cfg_scale,
            dynamic_unpadded,
            full_context,
            true,
            is_cancelled,
        )
    }

    pub fn decode_last_latents(
        &self,
        decode_start_sample: usize,
        decode_end_sample: usize,
        first_piece_only: bool,
    ) -> AceResult<DecodeOutput> {
        #[cfg(has_mlx_native)]
        {
            let mut out_pcm: *mut c_float = std::ptr::null_mut();
            let mut out_frames: usize = 0;
            let mut dec_sec: f64 = 0.0;
            let mut err = [0 as c_char; 1024];

            let rc = unsafe {
                raw::acemusic_mlx_decode_last_latents(
                    self.ptr,
                    decode_start_sample,
                    decode_end_sample,
                    if first_piece_only { 1 } else { 0 },
                    &mut out_pcm,
                    &mut out_frames,
                    &mut dec_sec,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };

            if rc != 0 {
                return Err(AceError::Inference(c_buf_to_string(&err)));
            }

            let pcm_len = out_frames * 2;
            let pcm_vec = if !out_pcm.is_null() && pcm_len > 0 {
                unsafe { std::slice::from_raw_parts(out_pcm, pcm_len) }.to_vec()
            } else {
                Vec::new()
            };
            unsafe { raw::acemusic_mlx_free_f32(out_pcm) };

            Ok(DecodeOutput {
                pcm_interleaved_f32: pcm_vec,
                pcm_frames: out_frames,
                decoder_sec: dec_sec,
            })
        }
        #[cfg(not(has_mlx_native))]
        {
            let _ = (decode_start_sample, decode_end_sample, first_piece_only);
            Err(AceError::NativeUnavailable)
        }
    }
}

impl Drop for NativeMlxHandle {
    fn drop(&mut self) {
        #[cfg(has_mlx_native)]
        if !self.ptr.is_null() {
            unsafe { raw::acemusic_mlx_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}
