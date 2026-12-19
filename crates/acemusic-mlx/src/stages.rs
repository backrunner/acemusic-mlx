use crate::ffi::{
    peak_mlx_memory_mib, AceError, AceResult, DitSampler, LmSampleOptions, LmStage, LmStageStats,
    NativeMlxHandle,
};
use crate::mastering::{
    apply_tail_micro_fade, master_stereo_48k_in_place, MasteringStats, DEFAULT_CEILING_DBTP,
    DEFAULT_TARGET_LUFS, SAMPLE_RATE,
};
use crate::tokenizer::AceTokenizers;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::Instant;

pub const FRAMES_PER_SECOND: usize = 25;
pub const SAMPLES_PER_FRAME: usize = 1_920;
pub const CONTEXT_FRAMES: usize = 256;
pub const HOP_FRAMES: usize = 512;
pub const WINDOW_FRAMES: usize = 768;
pub const DEFAULT_REDO_FRAMES: usize = 16;

const TOK_ENDOFTEXT: i32 = 248044;
const TOK_IM_END: i32 = 248046;
const TOK_THINK_END: i32 = 248069;
const TOK_MUSIC_OFFSET: i32 = 248077;
const TOK_MUSIC_MAX: i32 = 280844;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationRequest {
    pub prompt: String,
    pub lyrics: String,
    pub abc_score: Option<String>,
    pub instrumental: bool,
    pub duration_seconds: f32,
    pub bpm: Option<f32>,
    pub time_signature: Option<(u32, u32)>,
    pub keyscale: Option<String>,
    pub seed: Option<u64>,
    /// DiT ODE solver (`Midpoint` = official 16-step / 32-NFE default; `Ab3` = 15-step / 16-NFE; `Euler` = 50-step).
    #[serde(default)]
    pub dit_sampler: DitSampler,
    /// DiT ODE step count (`0` uses the official default for `dit_sampler`: 16 for Midpoint, 15 for AB3, 50 for Euler).
    pub steps: u32,
    pub cfg_scale: f32,
    pub use_abc_planning: bool,
    /// Enable lossless official 256-frame first-window + instant 128-frame `first_piece` (4.48s) streaming playback!
    pub streaming_first_chunk: bool,
    /// Teacher-force `<think>...</think>` YAML directly from curated station metadata (opt-in only; skips CoT).
    pub fast_plan: bool,
    /// Master integrated loudness target (e.g. `Some(-16.0)` LUFS; `None` skips mastering).
    pub master_target_lufs: Option<f32>,
}

impl Default for GenerationRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            lyrics: String::new(),
            abc_score: None,
            instrumental: true,
            duration_seconds: 36.0,
            bpm: None,
            time_signature: None,
            keyscale: None,
            seed: None,
            dit_sampler: DitSampler::Midpoint,
            steps: 16,
            cfg_scale: 1.0,
            use_abc_planning: false,
            streaming_first_chunk: false,
            fast_plan: false,
            master_target_lufs: Some(DEFAULT_TARGET_LUFS),
        }
    }
}

#[derive(Debug, Clone)]
pub struct AudioStreamChunk {
    /// Stereo 48 kHz interleaved `f32` samples (`len == frames * 2`).
    pub pcm_interleaved_f32: Vec<f32>,
    pub sample_rate: u32,
    pub chunk_index: usize,
    pub is_final: bool,
    /// Elapsed wall-clock seconds since `generate` began.
    pub elapsed_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParsedPlanMetadata {
    pub bpm: Option<f32>,
    pub caption: Option<String>,
    pub duration_seconds: f32,
    pub keyscale: Option<String>,
    pub language: Option<String>,
    pub timesignature: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationMetrics {
    pub wall_seconds: f64,
    pub time_to_first_audio_sec: f64,
    pub rtf: f64,
    pub speed_x_realtime: f64,
    pub dit_seconds: f64,
    pub decoder_seconds: f64,
    pub windows: usize,
    pub music_frames: usize,
    pub plan_stage: LmStageStats,
    pub abc_stage: Option<LmStageStats>,
    pub music_stage: LmStageStats,
    pub peak_mlx_memory_mib: f64,
    pub mastering: Option<MasteringStats>,
}

#[derive(Debug, Clone)]
pub struct GenerationOutput {
    /// Stereo 48 kHz interleaved `f32` PCM (`len == sample_frames * 2`).
    pub pcm_interleaved_f32: Vec<f32>,
    pub sample_frames: usize,
    pub sample_rate: u32,
    pub seed: u64,
    pub duration_seconds: f32,
    pub plan_text: String,
    pub abc_score: Option<String>,
    pub metadata: ParsedPlanMetadata,
    pub metrics: GenerationMetrics,
}

pub fn enrich_prompt_with_context(
    prompt: &str,
    bpm: Option<f32>,
    time_sig: Option<(u32, u32)>,
    instrumental: bool,
) -> String {
    let base = prompt.trim();
    let lower = base.to_ascii_lowercase();
    let mut parts = vec![base.to_string()];

    if let Some(b) = bpm.filter(|&v| v > 0.0) {
        if !lower.contains("bpm") {
            parts.push(format!("{} BPM", b.round() as u32));
        }
    }
    if let Some((num, den)) = time_sig.filter(|&(n, d)| n > 0 && d > 0) {
        let tag = format!("{num}/{den}");
        if !lower.contains(&tag) {
            parts.push(format!("{tag} time signature"));
        }
    }
    if instrumental && !lower.contains("instrumental") {
        parts.push("instrumental, no vocals".to_string());
    }
    parts.join(", ")
}

fn is_instrumental_lyric(lyrics: &str) -> bool {
    let trimmed = lyrics.trim();
    if trimmed.is_empty() {
        return true;
    }
    for line in trimmed.lines() {
        let mut s = line.trim();
        while let Some(rest) = s.strip_prefix('[') {
            if let Some(end) = rest.find(']') {
                s = rest[end + 1..].trim();
            } else {
                break;
            }
        }
        if !s.is_empty() {
            return false;
        }
    }
    true
}

pub fn build_chat_prompt(caption: &str, lyrics: &str, instrumental: bool, use_abc: bool) -> String {
    let norm_lyrics = if instrumental || is_instrumental_lyric(lyrics) {
        "[Instrumental]".to_string()
    } else {
        lyrics.lines().map(str::trim).collect::<Vec<_>>().join("\n")
    };
    let user_block = format!(
        "# Caption\n{}\n\n# Lyric\n{}\n",
        caption.trim(),
        norm_lyrics
    );
    let user_clipped: String = user_block.chars().take(4096).collect();
    format!(
        "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n{}\n\n# Reference\nnone\nuse_abc: {}<|im_end|>\n<|im_start|>assistant\n",
        user_clipped,
        if use_abc { "true" } else { "false" }
    )
}

fn strip_yaml_quotes(val: &str) -> String {
    let t = val.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].trim().to_string()
    } else {
        t.to_string()
    }
}

const PLAN_FIELDS: [&str; 6] = [
    "bpm",
    "caption",
    "duration",
    "keyscale",
    "language",
    "timesignature",
];

/// Official ACE-Music-V1-Flash CoT enforcement:
/// Checks whether the LM's written `<think>...</think>` plan matches every user-specified
/// metadata field in `given`. Returns `Some(prefix)` cut at the first missing or mismatched
/// field with the exact given value inserted (so the LM KV cache and DiT agree 100%), or
/// `None` when every given field already matches!
fn given_plan_prefix(text: &str, given: &BTreeMap<&str, String>) -> Option<String> {
    if given.is_empty() {
        return None;
    }
    let mut fields: Vec<(usize, String, String)> = Vec::new();
    let mut offset = 0usize;
    for line in text.split_inclusive('\n') {
        if !line.starts_with(|c: char| c == ' ' || c == '\t') {
            let trimmed = line.trim();
            if let Some((k, v)) = trimmed.split_once(':') {
                let key = k.trim();
                if !key.is_empty()
                    && key
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b == b'_')
                {
                    fields.push((offset, key.to_string(), strip_yaml_quotes(v)));
                }
            }
        }
        offset += line.len();
    }
    // Also handle a final line without trailing newline
    if offset < text.len() && !text[offset..].starts_with(|c: char| c == ' ' || c == '\t') {
        let trimmed = text[offset..].trim();
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim();
            if !key.is_empty()
                && key
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b == b'_')
            {
                fields.push((offset, key.to_string(), strip_yaml_quotes(v)));
            }
        }
    }

    let think_end_pos = text.find("</think>").unwrap_or(text.len());
    for &key in &PLAN_FIELDS {
        let Some(expected) = given.get(key) else {
            continue;
        };
        let written = fields.iter().find(|(_, k, _)| k == key);
        if let Some((_, _, val)) = written {
            if val == expected {
                continue;
            }
        }
        let cut = if let Some((pos, _, _)) = written {
            *pos
        } else {
            let key_idx = PLAN_FIELDS.iter().position(|&f| f == key).unwrap_or(0);
            fields
                .iter()
                .filter_map(|(pos, k, _)| {
                    PLAN_FIELDS
                        .iter()
                        .position(|&f| f == k.as_str())
                        .filter(|&idx| idx > key_idx)
                        .map(|_| *pos)
                })
                .min()
                .unwrap_or(think_end_pos)
        };
        let prefix_part = &text[..cut.min(text.len())];
        let sep = if prefix_part.is_empty() || prefix_part.ends_with('\n') {
            ""
        } else {
            "\n"
        };
        return Some(format!("{prefix_part}{sep}{key}: {expected}\n"));
    }
    None
}

fn parse_cot_plan(
    raw_text: &str,
    fallback_caption: &str,
    target_dur: f32,
    given_bpm: Option<f32>,
    given_timesig: Option<(u32, u32)>,
    given_keyscale: Option<&str>,
    instrumental: bool,
) -> Option<(String, ParsedPlanMetadata)> {
    let before_end = raw_text.split("</think>").next()?;
    let body = before_end
        .strip_prefix("<think>")
        .unwrap_or(before_end)
        .trim();

    let mut kv: BTreeMap<String, String> = BTreeMap::new();
    let mut current_key: Option<String> = None;
    for line in body.lines() {
        let is_indented = line.starts_with(|c: char| c == ' ' || c == '\t');
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if !is_indented {
            if let Some((k, v)) = trimmed.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                if !key.is_empty()
                    && key
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b == b'_')
                {
                    let val = v.trim().to_string();
                    kv.insert(key.clone(), val);
                    current_key = Some(key);
                    continue;
                }
            }
        }
        if let Some(ref k) = current_key {
            if let Some(existing) = kv.get_mut(k) {
                if !existing.is_empty() {
                    existing.push(' ');
                }
                existing.push_str(trimmed);
            }
        }
    }
    for val in kv.values_mut() {
        *val = strip_yaml_quotes(val);
    }
    kv.retain(|_, v| !v.is_empty());
    if kv.is_empty() {
        return None;
    }

    let parsed_bpm = given_bpm.or_else(|| kv.get("bpm").and_then(|s| s.parse::<f32>().ok()));
    let parsed_caption = kv
        .get("caption")
        .filter(|s| s.len() >= 4 && !s.eq_ignore_ascii_case("none"))
        .cloned()
        .or_else(|| Some(fallback_caption.to_string()));
    let parsed_keyscale = given_keyscale
        .map(str::to_string)
        .or_else(|| kv.get("keyscale").cloned());
    let parsed_timesig = given_timesig
        .map(|(n, _)| n.to_string())
        .or_else(|| kv.get("timesignature").cloned());
    let parsed_lang = if instrumental {
        Some("zxx".to_string())
    } else {
        kv.get("language").cloned()
    };

    let clean_plan = format!("<think>\n{body}\n</think>");
    Some((
        clean_plan,
        ParsedPlanMetadata {
            bpm: parsed_bpm,
            caption: parsed_caption,
            duration_seconds: target_dur,
            keyscale: parsed_keyscale,
            language: parsed_lang,
            timesignature: parsed_timesig,
        },
    ))
}

fn meta_or_na(opt: Option<&str>) -> String {
    match opt.map(str::trim) {
        None | Some("") | Some("-1") | Some("None") | Some("none") | Some("null") | Some("N/A") => {
            "N/A".to_string()
        }
        Some(v) => v.to_string(),
    }
}

pub fn format_dit_conditions(
    meta: &ParsedPlanMetadata,
    fallback_caption: &str,
    clean_lyrics: &str,
    instrumental: bool,
) -> (String, String) {
    let caption = meta.caption.as_deref().unwrap_or(fallback_caption).trim();
    let bpm_str = meta.bpm.filter(|&b| b > 0.0).map(|b| {
        if (b - b.round()).abs() < 1e-3 {
            format!("{}", b.round() as i32)
        } else {
            format!("{b:.1}")
        }
    });
    let ts_clean = meta
        .timesignature
        .as_deref()
        .map(|s| s.replace("time signature", "").trim().to_string());
    let dur_ceil = (meta.duration_seconds.ceil() as u32).max(1);

    let prompt_text = format!(
        "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n{}\n\n# Metas\n- bpm: {}\n- timesignature: {}\n- keyscale: {}\n- duration: {} seconds\n<|endoftext|>\n",
        caption,
        meta_or_na(bpm_str.as_deref()),
        meta_or_na(ts_clean.as_deref()),
        meta_or_na(meta.keyscale.as_deref()),
        dur_ceil,
    );

    let lang = if instrumental || is_instrumental_lyric(clean_lyrics) {
        "zxx".to_string()
    } else {
        let candidate = meta
            .language
            .as_deref()
            .and_then(|l| l.split(',').next())
            .map(str::trim)
            .unwrap_or("");
        if candidate.is_empty()
            || matches!(
                candidate,
                "unknown" | "und" | "zxx" | "None" | "none" | "null" | "N/A"
            )
        {
            "en".to_string()
        } else {
            candidate.to_string()
        }
    };

    let lyric_body = if instrumental { "" } else { clean_lyrics };
    let lyric_text = format!("# Languages\n{lang}\n\n# Lyric\n{lyric_body}<|endoftext|>\n");
    (prompt_text, lyric_text)
}

fn crossfade_overlap_in_place(pending: &[f32], continuation: &mut [f32]) {
    let fade_samples = (pending.len() / 2).min(continuation.len() / 2);
    if fade_samples == 0 {
        return;
    }
    let denom = if fade_samples > 1 {
        (fade_samples - 1) as f32
    } else {
        1.0
    };
    for i in 0..fade_samples {
        let w = (i as f32) / denom;
        let inv = 1.0 - w;
        let idx = i * 2;
        continuation[idx] = inv * pending[idx] + w * continuation[idx];
        continuation[idx + 1] = inv * pending[idx + 1] + w * continuation[idx + 1];
    }
}

fn merge_lm_stats(a: &mut LmStageStats, b: &LmStageStats) {
    a.tokens += b.tokens;
    a.rounds += b.rounds;
    a.drafted_tokens += b.drafted_tokens;
    a.accepted_tokens += b.accepted_tokens;
    a.elapsed_sec = ((a.elapsed_sec + b.elapsed_sec) * 1000.0).round() / 1000.0;
    a.acceptance_rate = if a.drafted_tokens > 0 {
        ((a.accepted_tokens as f64 / a.drafted_tokens as f64) * 1000.0).round() / 1000.0
    } else {
        0.0
    };
    a.tokens_per_sec = if a.elapsed_sec > 1e-6 {
        ((a.tokens as f64 / a.elapsed_sec) * 10.0).round() / 10.0
    } else {
        0.0
    };
}

struct MusicSampler {
    all_codes: Vec<i32>,
    lm_finished: bool,
    round_seed: u64,
    first_call: bool,
    target_frames: usize,
}

impl MusicSampler {
    fn sample_until(
        &mut self,
        needed_total: usize,
        mlx: &NativeMlxHandle,
        music_stats: &mut LmStageStats,
        is_cancelled: Option<&dyn Fn() -> bool>,
    ) -> AceResult<()> {
        while !self.lm_finished && self.all_codes.len() < needed_total {
            let ask = needed_total - self.all_codes.len();
            let out = mlx.lm_sample(
                &LmSampleOptions {
                    stage: LmStage::Music,
                    max_new_tokens: ask,
                    temperature: 1.0,
                    top_k: 100,
                    top_p: 0.95,
                    repetition_penalty: 1.2,
                    repetition_window: 50,
                    seed: self.round_seed,
                    // Fused Markov-Q8 TopK + 2D verify: cap=5 is empirically optimal for Music (100% lossless)!
                    draft_cap: 5,
                    reset_stage_history: self.first_call,
                    stop_token_ids: &[TOK_ENDOFTEXT, TOK_IM_END],
                },
                is_cancelled,
            )?;
            self.first_call = false;
            self.round_seed = self.round_seed.wrapping_add(104_729);
            merge_lm_stats(music_stats, &out.stats);

            for &tid in &out.token_ids {
                if (TOK_MUSIC_OFFSET..=TOK_MUSIC_MAX).contains(&tid) {
                    self.all_codes.push(tid - TOK_MUSIC_OFFSET);
                }
            }
            if out.hit_stop_token
                || out.token_ids.is_empty()
                || self.all_codes.len() >= self.target_frames
            {
                self.lm_finished = true;
            }
        }
        Ok(())
    }
}

struct AudioEmitter<'a> {
    full_pcm: Vec<f32>,
    emitted_chunks: usize,
    ttfa_sec: Option<f64>,
    t0: Instant,
    on_chunk: Option<&'a mut dyn FnMut(AudioStreamChunk)>,
}

impl<'a> AudioEmitter<'a> {
    fn emit(&mut self, piece: &[f32], is_final: bool) {
        if piece.is_empty() && !is_final {
            return;
        }
        if self.ttfa_sec.is_none() && !piece.is_empty() {
            self.ttfa_sec = Some(self.t0.elapsed().as_secs_f64());
        }
        self.full_pcm.extend_from_slice(piece);
        if let Some(cb) = self.on_chunk.as_deref_mut() {
            cb(AudioStreamChunk {
                pcm_interleaved_f32: piece.to_vec(),
                sample_rate: SAMPLE_RATE,
                chunk_index: self.emitted_chunks,
                is_final,
                elapsed_sec: self.t0.elapsed().as_secs_f64(),
            });
        }
        self.emitted_chunks += 1;
    }
}

pub fn run_generation_pipeline(
    mlx: &NativeMlxHandle,
    tokenizers: &AceTokenizers,
    keep_models_resident: bool,
    req: &GenerationRequest,
    on_progress: Option<&mut dyn FnMut(&str)>,
    on_chunk: Option<&mut dyn FnMut(AudioStreamChunk)>,
    is_cancelled: Option<&dyn Fn() -> bool>,
) -> AceResult<GenerationOutput> {
    run_pipeline(
        mlx,
        tokenizers,
        keep_models_resident,
        req,
        None,
        on_progress,
        on_chunk,
        is_cancelled,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_pipeline(
    mlx: &NativeMlxHandle,
    tokenizers: &AceTokenizers,
    keep_models_resident: bool,
    req: &GenerationRequest,
    windowed_tail_room: Option<f32>,
    mut on_progress: Option<&mut dyn FnMut(&str)>,
    on_chunk: Option<&mut dyn FnMut(AudioStreamChunk)>,
    is_cancelled: Option<&dyn Fn() -> bool>,
) -> AceResult<GenerationOutput> {
    let t0 = Instant::now();
    let actual_seed = req
        .seed
        .filter(|&s| s > 0)
        .unwrap_or_else(|| rand::thread_rng().gen_range(1..2_000_000_000));
    let target_dur = req.duration_seconds.clamp(4.0, 600.0);
    // Keep the composition target separate from the safety limit. Raising
    // the duration in the plan itself simply moves the unfinished phrase.
    let max_dur = (target_dur + windowed_tail_room.unwrap_or_default().max(0.0)).min(600.0);
    let target_frames = ((max_dur * (FRAMES_PER_SECOND as f32)).floor() as usize).max(100);
    let effective_steps = if req.steps == 0 {
        req.dit_sampler.default_steps()
    } else {
        req.steps.max(2)
    };
    let steps = effective_steps as i32;

    let clean_score = req
        .abc_score
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let use_abc = req.use_abc_planning || clean_score.is_some();
    let clean_lyrics = if req.instrumental {
        ""
    } else {
        req.lyrics.trim()
    };

    let enriched_caption =
        enrich_prompt_with_context(&req.prompt, req.bpm, req.time_signature, req.instrumental);
    let chat_prompt = build_chat_prompt(&enriched_caption, clean_lyrics, req.instrumental, use_abc);

    // Build exact user-specified CoT fields so LM KV cache and DiT always agree 100%
    let mut given_fields: BTreeMap<&str, String> = BTreeMap::new();
    if let Some(b) = req.bpm.filter(|&v| v > 0.0) {
        given_fields.insert("bpm", format!("{}", b.round() as u32));
    }
    given_fields.insert("duration", format!("{}", target_dur.round() as u32));
    if let Some(ks) = req.keyscale.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        given_fields.insert("keyscale", ks.to_string());
    }
    if req.instrumental || is_instrumental_lyric(clean_lyrics) {
        given_fields.insert("language", "zxx".to_string());
    }
    if let Some((num, _)) = req.time_signature.filter(|&(n, d)| n > 0 && d > 0) {
        given_fields.insert("timesignature", format!("{num}"));
    }

    let initial_plan_prefix = match given_fields.get("bpm") {
        Some(b) => format!("<think>\nbpm: {b}\n"),
        None => "<think>\n".to_string(),
    };

    if let Some(p) = on_progress.as_deref_mut() {
        p("Planning musical structure & harmony (Looped LM + 8-bit DSpark)...");
    }

    let mut plan_text = String::new();
    let mut parsed_meta: Option<ParsedPlanMetadata> = None;
    let mut plan_stats = LmStageStats {
        tokens: 0,
        rounds: 0,
        drafted_tokens: 0,
        accepted_tokens: 0,
        acceptance_rate: 0.0,
        elapsed_sec: 0.0,
        tokens_per_sec: 0.0,
    };

    if req.fast_plan && !req.use_abc_planning {
        let t_fp = Instant::now();
        let bpm_v = req.bpm.unwrap_or(72.0).round() as u32;
        let dur_v = target_dur.round() as u32;
        let key_v = req.keyscale.as_deref().unwrap_or("F major");
        let lang_v = if req.instrumental { "zxx" } else { "en" };
        let ts_v = req.time_signature.map(|(n, _)| n).unwrap_or(4);
        plan_text = format!(
            "<think>\nbpm: {bpm_v}\ncaption: {enriched_caption}\nduration: {dur_v}\nkeyscale: {key_v}\nlanguage: {lang_v}\ntimesignature: {ts_v}\n</think>"
        );
        let prefill_str = match clean_score {
            Some(sc) => format!("{chat_prompt}{plan_text}\n<abc>\n{sc}\n</abc>\n\n"),
            None => format!("{chat_prompt}{plan_text}\n\n"),
        };
        let prefill_ids = tokenizers.encode_lm(&prefill_str)?;
        mlx.lm_begin_session(&prefill_ids)?;
        plan_stats.elapsed_sec = (t_fp.elapsed().as_secs_f64() * 1000.0).round() / 1000.0;
        parsed_meta = Some(ParsedPlanMetadata {
            bpm: Some(bpm_v as f32),
            caption: Some(enriched_caption.clone()),
            duration_seconds: target_dur,
            keyscale: Some(key_v.to_string()),
            language: Some(lang_v.to_string()),
            timesignature: Some(ts_v.to_string()),
        });
    } else {
        let mut current_prefix = initial_plan_prefix.clone();
        for attempt in 0..7u64 {
            if is_cancelled.is_some_and(|f| f()) {
                return Err(AceError::Cancelled);
            }
            let full_prompt = format!("{chat_prompt}{current_prefix}");
            let prompt_ids = tokenizers.encode_lm(&full_prompt)?;
            mlx.lm_begin_session(&prompt_ids)?;
            let out = mlx.lm_sample(
                &LmSampleOptions {
                    stage: LmStage::Plan,
                    max_new_tokens: 512,
                    temperature: 1.0,
                    top_k: 30,
                    top_p: 0.9,
                    repetition_penalty: 1.0,
                    repetition_window: 0,
                    seed: actual_seed.wrapping_add(attempt.wrapping_mul(1_000_003)),
                    draft_cap: 7,
                    reset_stage_history: true,
                    stop_token_ids: &[TOK_ENDOFTEXT, TOK_IM_END, TOK_THINK_END],
                },
                is_cancelled,
            )?;
            merge_lm_stats(&mut plan_stats, &out.stats);

            let mut decoded = tokenizers.decode_lm(&out.token_ids, false)?;
            if out.stop_token_id != TOK_THINK_END {
                mlx.lm_append_tokens(&[TOK_THINK_END], false)?;
                if !decoded.contains("</think>") {
                    decoded.push_str("\n</think>");
                }
            }

            let candidate_raw = format!("{current_prefix}{decoded}");
            if let Some(fixed_prefix) = given_plan_prefix(&candidate_raw, &given_fields) {
                if attempt < 6 {
                    current_prefix = fixed_prefix;
                    continue;
                }
            }

            if let Some((clean_p, meta)) = parse_cot_plan(
                &candidate_raw,
                &enriched_caption,
                target_dur,
                req.bpm,
                req.time_signature,
                req.keyscale.as_deref(),
                req.instrumental,
            ) {
                plan_text = clean_p;
                parsed_meta = Some(meta);
                break;
            }
            current_prefix = initial_plan_prefix.clone();
        }
    }

    let meta = parsed_meta.unwrap_or(ParsedPlanMetadata {
        bpm: req.bpm,
        caption: Some(enriched_caption.clone()),
        duration_seconds: target_dur,
        keyscale: req.keyscale.clone(),
        language: Some(if req.instrumental { "zxx" } else { "en" }.to_string()),
        timesignature: req.time_signature.map(|(n, _)| n.to_string()),
    });
    if plan_text.is_empty() {
        plan_text = format!(
            "<think>\ncaption: {}\nduration: {}\n</think>",
            enriched_caption,
            target_dur.round() as u32
        );
    }

    let mut abc_out_score: Option<String> = None;
    let mut abc_stats: Option<LmStageStats> = None;

    if req.fast_plan && !req.use_abc_planning {
        abc_out_score = clean_score.map(str::to_string);
    } else if let Some(given_abc) = clean_score {
        let block = format!("\n<abc>\n{given_abc}\n</abc>\n\n");
        let ids = tokenizers.encode_lm(&block)?;
        mlx.lm_append_tokens(&ids, false)?;
        abc_out_score = Some(given_abc.to_string());
    } else if req.use_abc_planning {
        if let Some(p) = on_progress.as_deref_mut() {
            p("Composing ABC notation score...");
        }
        let open_ids = tokenizers.encode_lm("\n<abc>\n")?;
        mlx.lm_append_tokens(&open_ids, false)?;

        let mut abc_tokens: Vec<i32> = Vec::new();
        let mut agg = LmStageStats {
            tokens: 0,
            rounds: 0,
            drafted_tokens: 0,
            accepted_tokens: 0,
            acceptance_rate: 0.0,
            elapsed_sec: 0.0,
            tokens_per_sec: 0.0,
        };
        for chunk_idx in 0..32 {
            let sub = mlx.lm_sample(
                &LmSampleOptions {
                    stage: LmStage::Abc,
                    max_new_tokens: 128,
                    temperature: 0.7,
                    top_k: 30,
                    top_p: 0.9,
                    repetition_penalty: 1.005,
                    repetition_window: 100,
                    seed: actual_seed.wrapping_add(chunk_idx as u64 * 7919),
                    draft_cap: 7,
                    reset_stage_history: chunk_idx == 0,
                    stop_token_ids: &[],
                },
                is_cancelled,
            )?;
            merge_lm_stats(&mut agg, &sub.stats);
            abc_tokens.extend_from_slice(&sub.token_ids);
            let txt = tokenizers.decode_lm(&abc_tokens, false)?;
            if let Some((score_body, _)) = txt.split_once("</abc>") {
                abc_out_score = Some(score_body.trim().to_string());
                break;
            }
            if sub.token_ids.is_empty() {
                break;
            }
        }
        let sep_ids = tokenizers.encode_lm("\n\n")?;
        mlx.lm_append_tokens(&sep_ids, false)?;
        abc_stats = Some(agg);
    } else {
        let sep_ids = tokenizers.encode_lm("\n\n")?;
        mlx.lm_append_tokens(&sep_ids, false)?;
    }

    let (dit_prompt_str, dit_lyric_str) =
        format_dit_conditions(&meta, &enriched_caption, clean_lyrics, req.instrumental);
    let dit_prompt_ids = tokenizers.encode_dit(&dit_prompt_str, 512)?;
    let dit_lyric_ids = tokenizers.encode_dit(&dit_lyric_str, 2048)?;

    let mut music_stats = LmStageStats {
        tokens: 0,
        rounds: 0,
        drafted_tokens: 0,
        accepted_tokens: 0,
        acceptance_rate: 0.0,
        elapsed_sec: 0.0,
        tokens_per_sec: 0.0,
    };

    let mut ms = MusicSampler {
        all_codes: Vec::with_capacity(target_frames),
        lm_finished: false,
        round_seed: actual_seed.wrapping_add(1),
        first_call: true,
        target_frames,
    };

    let do_windowed = windowed_tail_room.is_some();
    let do_fast_stream = !do_windowed && req.streaming_first_chunk;
    let interleave = do_windowed && keep_models_resident;

    if !do_fast_stream {
        if let Some(p) = on_progress.as_deref_mut() {
            p(&format!(
                "Generating {} music semantic frames (25 Hz)...",
                target_frames
            ));
        }
        let first_goal = if interleave {
            target_frames.min(WINDOW_FRAMES)
        } else {
            target_frames
        };
        ms.sample_until(first_goal, mlx, &mut music_stats, is_cancelled)?;
        if ms.all_codes.is_empty() {
            return Err(AceError::Inference(
                "ACE-Music-V1 LM emitted zero music tokens".into(),
            ));
        }
        if !keep_models_resident {
            mlx.unload_lm();
        }
    } else {
        // Official lossless first window = CONTEXT_FRAMES (256 frames = 10.24s)
        let first_win_goal = CONTEXT_FRAMES.min(target_frames);
        if let Some(p) = on_progress.as_deref_mut() {
            p(&format!(
                "Generating first {} music tokens (lossless official first window)...",
                first_win_goal
            ));
        }
        ms.sample_until(first_win_goal, mlx, &mut music_stats, is_cancelled)?;
        if ms.all_codes.is_empty() {
            return Err(AceError::Inference(
                "ACE-Music-V1 LM emitted zero music tokens".into(),
            ));
        }
    }

    if let Some(p) = on_progress.as_deref_mut() {
        p("Encoding DiT text & harmonic conditions (lossless BF16)...");
    }
    let cond_id = mlx.dit_prepare_condition(&dit_prompt_ids, &dit_lyric_ids)?;

    let mut emitter = AudioEmitter {
        full_pcm: Vec::with_capacity(target_frames * SAMPLES_PER_FRAME * 2),
        emitted_chunks: 0,
        ttfa_sec: None,
        t0,
        on_chunk,
    };

    let mut dit_total_sec = 0.0f64;
    let mut dec_total_sec = 0.0f64;
    let mut windows_rendered = 0usize;

    if !do_fast_stream && !do_windowed {
        // Official non-streaming Full-Context Single-Pass DiT:
        // Arbitrary whole-song length in ONE pass (even-padded with mask_id=0 + silence latent),
        // zero sliding-window overlap recompute and zero window boundary seams!
        let total_f = ms.all_codes.len();
        if let Some(p) = on_progress.as_deref_mut() {
            p(&format!(
                "Rendering Full-Context DiT ({:.1}s, {:?} {} steps) + 48 kHz Spectral Decoder...",
                (total_f as f32) / 25.0,
                req.dit_sampler,
                steps
            ));
        }
        let dit_out = mlx.dit_generate_window(
            cond_id,
            &ms.all_codes,
            None,
            0,
            0,
            actual_seed,
            req.dit_sampler,
            steps,
            req.cfg_scale,
            /*dynamic_unpadded=*/ true,
            /*full_context=*/ true,
            is_cancelled,
        )?;
        dit_total_sec += dit_out.dit_sec;
        windows_rendered += 1;

        if is_cancelled.is_some_and(|f| f()) {
            return Err(AceError::Cancelled);
        }

        let dec_out = mlx.decode_last_latents(0, 0, /*first_piece_only=*/ false)?;
        dec_total_sec += dec_out.decoder_sec;
        emitter.emit(&dec_out.pcm_interleaved_f32, true);
    } else {
        // Streaming Pipeline (`do_fast_stream` starts at 256f + first_piece TTFA; `do_windowed` starts at full 768f window):
        let mut known_latents: Vec<f32> = Vec::with_capacity(target_frames * 128);
        let mut pending_pcm: Vec<f32> = Vec::new();

        // ---- Window 0 ----
        let w0_cap = if do_windowed { WINDOW_FRAMES } else { CONTEXT_FRAMES };
        let w0_end = ms.all_codes.len().min(w0_cap);
        let w0_is_last = ms.lm_finished && w0_end == ms.all_codes.len();
        if let Some(p) = on_progress.as_deref_mut() {
            p(&format!(
                "Rendering DiT Window 1 ({:.1}s, {:?} {} steps)...",
                (w0_end as f32) / 25.0,
                req.dit_sampler,
                steps
            ));
        }
        let w0_dit = mlx.dit_generate_window(
            cond_id,
            &ms.all_codes[0..w0_end],
            None,
            0,
            0,
            actual_seed,
            req.dit_sampler,
            steps,
            req.cfg_scale,
            /*dynamic_unpadded=*/ w0_end < WINDOW_FRAMES,
            /*full_context=*/ false,
            is_cancelled,
        )?;
        dit_total_sec += w0_dit.dit_sec;
        windows_rendered += 1;
        known_latents.extend_from_slice(&w0_dit.latents_f32);
        let mut known_frames: usize = w0_end;
        let mut last_win_start: usize = 0;

        if is_cancelled.is_some_and(|f| f()) {
            return Err(AceError::Cancelled);
        }

        let mut committed_frames: usize;
        if do_windowed {
            // Full-window streaming (`generate_windowed`): emit up to `next_win_start + 112` (skips trailing boundary chunk)
            // and retain 16 locked frames for seamless crossfade into Window 2!
            let (decode_end_sample, next_committed) = if w0_is_last {
                (0usize, w0_end)
            } else {
                let next_win_start = w0_end.saturating_sub(CONTEXT_FRAMES);
                let nc = (next_win_start + 112)
                    .min(w0_end.saturating_sub(DEFAULT_REDO_FRAMES + 16));
                let hold_end = (nc + 16).min(w0_end.saturating_sub(DEFAULT_REDO_FRAMES));
                (hold_end * SAMPLES_PER_FRAME, nc)
            };
            let w0_dec = mlx.decode_last_latents(0, decode_end_sample, false)?;
            dec_total_sec += w0_dec.decoder_sec;
            if w0_is_last {
                emitter.emit(&w0_dec.pcm_interleaved_f32, true);
            } else {
                let split_idx = (next_committed * SAMPLES_PER_FRAME * 2).min(w0_dec.pcm_interleaved_f32.len());
                emitter.emit(&w0_dec.pcm_interleaved_f32[..split_idx], false);
                pending_pcm.extend_from_slice(&w0_dec.pcm_interleaved_f32[split_idx..]);
            }
            committed_frames = next_committed;
        } else {
            // Immediate single-chunk `first_piece` decode & emit (Chunk 0: [0, 112) = 4.48s in ~100ms!)
            let fp_dec = mlx.decode_last_latents(0, 0, /*first_piece_only=*/ true)?;
            dec_total_sec += fp_dec.decoder_sec;
            let fp_frames = fp_dec.pcm_frames / SAMPLES_PER_FRAME;

            if w0_is_last {
                if fp_frames >= w0_end {
                    emitter.emit(&fp_dec.pcm_interleaved_f32, true);
                } else {
                    emitter.emit(&fp_dec.pcm_interleaved_f32, false);
                    let rem = mlx.decode_last_latents(fp_dec.pcm_frames, 0, false)?;
                    dec_total_sec += rem.decoder_sec;
                    emitter.emit(&rem.pcm_interleaved_f32, true);
                }
                committed_frames = w0_end;
            } else {
                emitter.emit(&fp_dec.pcm_interleaved_f32, false);
                committed_frames = fp_frames;
                // Decode Chunk 1 [112, 208) while W0 latents are still GPU-resident (100% inside W1's locked [0, 240) prefix!)
                // Completely skips Chunk 2 [128, 256) so W0->W1 has ZERO redundant chunks and ZERO crossfade seam!
                let safe_w0_commit = 208.min(w0_end.saturating_sub(DEFAULT_REDO_FRAMES + 16));
                if safe_w0_commit > committed_frames {
                    let c1 = mlx.decode_last_latents(
                        committed_frames * SAMPLES_PER_FRAME,
                        safe_w0_commit * SAMPLES_PER_FRAME,
                        false,
                    )?;
                    dec_total_sec += c1.decoder_sec;
                    emitter.emit(&c1.pcm_interleaved_f32, false);
                    committed_frames = safe_w0_commit;
                }
            }
        }

        // ---- Subsequent Windows: W1 [0, 768), W2 [512, 1280), ... ----
        while !ms.lm_finished || committed_frames < ms.all_codes.len() {
            let win_start = known_frames.saturating_sub(CONTEXT_FRAMES);
            let next_goal = (win_start + WINDOW_FRAMES).min(target_frames);
            if !ms.lm_finished && ms.all_codes.len() < next_goal {
                ms.sample_until(next_goal, mlx, &mut music_stats, is_cancelled)?;
            }
            if ms.all_codes.len() <= known_frames {
                // LM hit EOS right at the previous window's end: decode any uncommitted tail
                // directly from the GPU-resident latents so zero frames are dropped!
                pending_pcm.clear();
                if committed_frames < known_frames {
                    let tail_start = committed_frames.saturating_sub(last_win_start) * SAMPLES_PER_FRAME;
                    let tail = mlx.decode_last_latents(tail_start, 0, false)?;
                    dec_total_sec += tail.decoder_sec;
                    emitter.emit(&tail.pcm_interleaved_f32, true);
                } else {
                    emitter.emit(&[], true);
                }
                break;
            }

            let win_end = ms.all_codes.len().min(win_start + WINDOW_FRAMES);
            let win_len = win_end - win_start;
            let overlap = known_frames - win_start;
            let redo = DEFAULT_REDO_FRAMES.min(overlap);
            let is_last = ms.lm_finished && win_end == ms.all_codes.len();

            if let Some(p) = on_progress.as_deref_mut() {
                p(&format!(
                    "Rendering DiT + Spectral Window {} ({:.1}s / {:.1}s)...",
                    windows_rendered + 1,
                    (win_end as f32) / 25.0,
                    target_dur
                ));
            }

            let ref_slice = &known_latents[win_start * 128..known_frames * 128];
            let w_dit = mlx.dit_generate_window(
                cond_id,
                &ms.all_codes[win_start..win_end],
                Some(ref_slice),
                overlap,
                redo,
                actual_seed,
                req.dit_sampler,
                steps,
                req.cfg_scale,
                /*dynamic_unpadded=*/ win_len < WINDOW_FRAMES,
                /*full_context=*/ false,
                is_cancelled,
            )?;
            dit_total_sec += w_dit.dit_sec;
            windows_rendered += 1;

            known_latents.truncate(win_start * 128);
            known_latents.extend_from_slice(&w_dit.latents_f32);
            known_frames = win_end;
            last_win_start = win_start;

            if is_cancelled.is_some_and(|f| f()) {
                return Err(AceError::Cancelled);
            }

            let decode_start_sample = committed_frames.saturating_sub(win_start) * SAMPLES_PER_FRAME;
            // For non-final windows, stop decoding at `next_win_start + 112 + 16`:
            // - Emits cleanly up to `next_win_start + 112` (so next window skips its Chunk 0!)
            // - Retains 16 locked frames (`0.64s`) as `pending_pcm` for seamless locked crossfade
            // - Completely skips this window's trailing boundary chunk!
            let (decode_end_sample, next_committed) = if is_last {
                (0usize, win_end)
            } else {
                let next_win_start = win_end.saturating_sub(CONTEXT_FRAMES);
                let nc = (next_win_start + 112)
                    .max(committed_frames)
                    .min(win_end.saturating_sub(DEFAULT_REDO_FRAMES + 16));
                let hold_end = (nc + 16).min(win_end.saturating_sub(DEFAULT_REDO_FRAMES));
                ((hold_end - win_start) * SAMPLES_PER_FRAME, nc)
            };

            let dec = mlx.decode_last_latents(decode_start_sample, decode_end_sample, false)?;
            dec_total_sec += dec.decoder_sec;

            let mut cont = dec.pcm_interleaved_f32;
            crossfade_overlap_in_place(&pending_pcm, &mut cont);
            pending_pcm.clear();

            if is_last {
                emitter.emit(&cont, true);
                break;
            } else {
                let emit_f = next_committed.saturating_sub(committed_frames);
                let split_idx = (emit_f * SAMPLES_PER_FRAME * 2).min(cont.len());
                emitter.emit(&cont[..split_idx], false);
                pending_pcm.extend_from_slice(&cont[split_idx..]);
                committed_frames = next_committed;
            }
        }
    }

    let mut full_pcm = emitter.full_pcm;
    let ttfa_sec = emitter.ttfa_sec;
    let total_music_frames = ms.all_codes.len();

    let max_sample_frames = (max_dur * (SAMPLE_RATE as f32)).round() as usize;
    if full_pcm.len() > max_sample_frames * 2 {
        full_pcm.truncate(max_sample_frames * 2);
    }
    apply_tail_micro_fade(&mut full_pcm, SAMPLE_RATE);

    let mastering_stats = req.master_target_lufs.map(|target_lufs| {
        master_stereo_48k_in_place(&mut full_pcm, target_lufs, DEFAULT_CEILING_DBTP)
    });

    let sample_frames = full_pcm.len() / 2;
    let actual_dur = (sample_frames as f32) / (SAMPLE_RATE as f32);
    let wall_sec = t0.elapsed().as_secs_f64();
    let ttfa = ttfa_sec.unwrap_or(wall_sec);
    let dur_f64 = (actual_dur as f64).max(1e-3);

    Ok(GenerationOutput {
        pcm_interleaved_f32: full_pcm,
        sample_frames,
        sample_rate: SAMPLE_RATE,
        seed: actual_seed,
        duration_seconds: (actual_dur * 1000.0).round() / 1000.0,
        plan_text,
        abc_score: abc_out_score,
        metadata: meta,
        metrics: GenerationMetrics {
            wall_seconds: (wall_sec * 1000.0).round() / 1000.0,
            time_to_first_audio_sec: (ttfa * 1000.0).round() / 1000.0,
            rtf: ((wall_sec / dur_f64) * 1000.0).round() / 1000.0,
            speed_x_realtime: ((dur_f64 / wall_sec.max(1e-4)) * 100.0).round() / 100.0,
            dit_seconds: (dit_total_sec * 1000.0).round() / 1000.0,
            decoder_seconds: (dec_total_sec * 1000.0).round() / 1000.0,
            windows: windows_rendered,
            music_frames: total_music_frames,
            plan_stage: plan_stats,
            abc_stage: abc_stats,
            music_stage: music_stats,
            peak_mlx_memory_mib: peak_mlx_memory_mib(),
            mastering: mastering_stats,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_multiline_yaml_caption_and_given_plan_prefix() {
        let raw = "<think>\nbpm: 74\ncaption: A gentle piano melody opens this piece, set\n  against warm vinyl crackle and brushed drums.\nduration: 120\nkeyscale: C minor\nlanguage: zxx\ntimesignature: 4\n</think>";
        let mut given = BTreeMap::new();
        given.insert("bpm", "74".to_string());
        given.insert("duration", "36".to_string());
        given.insert("language", "zxx".to_string());

        let fixed = given_plan_prefix(raw, &given).expect("duration mismatch should trigger prefix");
        assert!(fixed.contains("against warm vinyl crackle"));
        assert!(fixed.ends_with("duration: 36\n"));

        let aligned = "<think>\nbpm: 74\ncaption: A gentle piano melody opens this piece, set\n  against warm vinyl crackle and brushed drums.\nduration: 36\nkeyscale: C minor\nlanguage: zxx\ntimesignature: 4\n</think>";
        assert!(given_plan_prefix(aligned, &given).is_none());

        let (_, meta) = parse_cot_plan(aligned, "fallback", 36.0, Some(74.0), None, None, true)
            .expect("valid plan");
        assert_eq!(
            meta.caption.as_deref(),
            Some("A gentle piano melody opens this piece, set against warm vinyl crackle and brushed drums.")
        );
        assert_eq!(meta.bpm, Some(74.0));
        assert_eq!(meta.keyscale.as_deref(), Some("C minor"));
    }
}
