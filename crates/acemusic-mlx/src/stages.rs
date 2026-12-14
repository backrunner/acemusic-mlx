use crate::ffi::{
    peak_mlx_memory_mib, AceError, AceResult, LmSampleOptions, LmStage, LmStageStats,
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
    pub steps: u32,
    pub cfg_scale: f32,
    pub use_abc_planning: bool,
    /// Enable `<1s` Bootstrap Micro-Window (`[0, 64) -> [0, 256) -> [0, 768)`) streaming first-chunk emission!
    pub streaming_first_chunk: bool,
    /// Teacher-force `<think>...</think>` YAML directly from curated station metadata (`18 ms` vs `550 ms` CoT!).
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
            steps: 15,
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
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = strip_yaml_quotes(v);
            if !val.is_empty() {
                kv.insert(key, val);
            }
        }
    }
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
                    draft_cap: 4,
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
    let steps = (req.steps.max(2)) as i32;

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

    let seeded_prefix = match req.bpm.filter(|&b| b > 0.0) {
        Some(b) => format!("<think>\nbpm: {}\n", b.round() as u32),
        None => "<think>\n".to_string(),
    };
    let full_initial_prompt = format!("{chat_prompt}{seeded_prefix}");
    let initial_prompt_ids = tokenizers.encode_lm(&full_initial_prompt)?;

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
        for attempt in 0..3u64 {
            if is_cancelled.is_some_and(|f| f()) {
                return Err(AceError::Cancelled);
            }
            mlx.lm_begin_session(&initial_prompt_ids)?;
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

            if out.stop_token_id != TOK_THINK_END {
                mlx.lm_append_tokens(&[TOK_THINK_END], false)?;
            }

            let decoded = tokenizers.decode_lm(&out.token_ids, false)?;
            let candidate_raw = format!("{seeded_prefix}{decoded}");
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

    let do_fast_stream = windowed_tail_room.is_none()
        && req.streaming_first_chunk
        && (keep_models_resident || target_frames >= 64);
    let interleave = windowed_tail_room.is_some() && keep_models_resident;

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
        let boot_target = 64.min(target_frames);
        if let Some(p) = on_progress.as_deref_mut() {
            p("Streaming first 64 music tokens for <1s instant playback...");
        }
        ms.sample_until(boot_target, mlx, &mut music_stats, is_cancelled)?;
        if ms.all_codes.is_empty() {
            return Err(AceError::Inference(
                "ACE-Music-V1 LM emitted zero music tokens".into(),
            ));
        }
    }

    if let Some(p) = on_progress.as_deref_mut() {
        p("Encoding DiT text & harmonic conditions...");
    }
    let cond_id = mlx.dit_prepare_condition(&dit_prompt_ids, &dit_lyric_ids)?;

    let mut emitter = AudioEmitter {
        full_pcm: Vec::with_capacity(target_frames * SAMPLES_PER_FRAME * 2),
        emitted_chunks: 0,
        ttfa_sec: None,
        t0,
        on_chunk,
    };

    let mut known_latents: Vec<f32> = Vec::with_capacity(target_frames * 128);
    let mut known_frames: usize = 0;
    let mut committed_frames: usize = 0;
    let mut pending_pcm: Vec<f32> = Vec::new();

    let mut dit_total_sec = 0.0f64;
    let mut dec_total_sec = 0.0f64;
    let mut windows_rendered = 0usize;

    if do_fast_stream {
        let w0_end = ms.all_codes.len();
        let w0 = mlx.render_window(
            cond_id,
            &ms.all_codes[0..w0_end],
            None,
            0,
            0,
            actual_seed,
            steps,
            req.cfg_scale,
            true,
            0,
            is_cancelled,
        )?;
        dit_total_sec += w0.dit_sec;
        dec_total_sec += w0.decoder_sec;
        windows_rendered += 1;

        if ms.lm_finished && w0_end == ms.all_codes.len() {
            emitter.emit(&w0.pcm_interleaved_f32, true);
            known_frames = w0_end;
            committed_frames = w0_end;
        } else {
            let stable_frames = (w0_end / 2).max(1);
            let split_idx = stable_frames * SAMPLES_PER_FRAME * 2;
            emitter.emit(&w0.pcm_interleaved_f32[..split_idx], false);
            pending_pcm.extend_from_slice(&w0.pcm_interleaved_f32[split_idx..]);
            known_latents.extend_from_slice(&w0.latents_f32);
            known_frames = w0_end;
            committed_frames = stable_frames;

            let w1_goal = 256.min(target_frames);
            ms.sample_until(w1_goal, mlx, &mut music_stats, is_cancelled)?;
            if ms.all_codes.len() <= known_frames {
                let tail = std::mem::take(&mut pending_pcm);
                emitter.emit(&tail, true);
                committed_frames = known_frames;
            } else {
                let w1_end = ms.all_codes.len().min(256);
                let overlap = known_frames;
                let redo = 12.min(overlap);
                let decode_off = committed_frames * SAMPLES_PER_FRAME;

                if let Some(p) = on_progress.as_deref_mut() {
                    p("Streaming Bridge Window (seamless latent + acoustic overlap)...");
                }
                let w1 = mlx.render_window(
                    cond_id,
                    &ms.all_codes[0..w1_end],
                    Some(&known_latents[0..overlap * 128]),
                    overlap,
                    redo,
                    actual_seed,
                    steps,
                    req.cfg_scale,
                    true,
                    decode_off,
                    is_cancelled,
                )?;
                dit_total_sec += w1.dit_sec;
                dec_total_sec += w1.decoder_sec;
                windows_rendered += 1;

                let mut cont = w1.pcm_interleaved_f32;
                crossfade_overlap_in_place(&pending_pcm, &mut cont);
                pending_pcm.clear();

                known_latents.clear();
                known_latents.extend_from_slice(&w1.latents_f32);
                known_frames = w1_end;

                if ms.lm_finished && w1_end == ms.all_codes.len() {
                    emitter.emit(&cont, true);
                    committed_frames = w1_end;
                } else {
                    // Keep 128 frames (`5.12s`) in pending_pcm; emit `[32..128)` (`3.84s` buffered cushion)!
                    let new_committed = (w1_end / 2).max(committed_frames);
                    let emit_f = new_committed.saturating_sub(committed_frames);
                    let split_idx = emit_f * SAMPLES_PER_FRAME * 2;
                    emitter.emit(&cont[..split_idx], false);
                    pending_pcm.extend_from_slice(&cont[split_idx..]);
                    committed_frames = new_committed;
                }
            }
        }
    }

    while !ms.lm_finished || committed_frames < ms.all_codes.len() {
        if known_frames > 0 {
            let win_start = known_frames.saturating_sub(CONTEXT_FRAMES);
            let next_goal = (win_start + WINDOW_FRAMES).min(target_frames);
            if !ms.lm_finished && ms.all_codes.len() < next_goal {
                ms.sample_until(next_goal, mlx, &mut music_stats, is_cancelled)?;
            }
            if ms.all_codes.len() <= known_frames {
                let tail = std::mem::take(&mut pending_pcm);
                emitter.emit(&tail, true);
                break;
            }

            let win_end = ms.all_codes.len().min(win_start + WINDOW_FRAMES);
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
            let decode_off = committed_frames.saturating_sub(win_start) * SAMPLES_PER_FRAME;
            let w = mlx.render_window(
                cond_id,
                &ms.all_codes[win_start..win_end],
                Some(ref_slice),
                overlap,
                redo,
                actual_seed,
                steps,
                req.cfg_scale,
                (win_end - win_start) < WINDOW_FRAMES,
                decode_off,
                is_cancelled,
            )?;
            dit_total_sec += w.dit_sec;
            dec_total_sec += w.decoder_sec;
            windows_rendered += 1;

            let mut cont = w.pcm_interleaved_f32;
            crossfade_overlap_in_place(&pending_pcm, &mut cont);
            pending_pcm.clear();

            known_latents.truncate(win_start * 128);
            known_latents.extend_from_slice(&w.latents_f32);
            known_frames = win_end;

            if is_last {
                emitter.emit(&cont, true);
                break;
            } else {
                let new_committed = win_end.saturating_sub(CONTEXT_FRAMES);
                let emit_f = new_committed.saturating_sub(committed_frames);
                let split_idx = emit_f * SAMPLES_PER_FRAME * 2;
                emitter.emit(&cont[..split_idx], false);
                pending_pcm.extend_from_slice(&cont[split_idx..]);
                committed_frames = new_committed;
            }
        } else {
            let win_end = ms.all_codes.len().min(WINDOW_FRAMES);
            let is_last = ms.lm_finished && win_end == ms.all_codes.len();

            if let Some(p) = on_progress.as_deref_mut() {
                p(&format!(
                    "Rendering DiT + Spectral Window 1 ({:.1}s / {:.1}s)...",
                    (win_end as f32) / 25.0,
                    target_dur
                ));
            }

            let w0 = mlx.render_window(
                cond_id,
                &ms.all_codes[0..win_end],
                None,
                0,
                0,
                actual_seed,
                steps,
                req.cfg_scale,
                win_end < WINDOW_FRAMES,
                0,
                is_cancelled,
            )?;
            dit_total_sec += w0.dit_sec;
            dec_total_sec += w0.decoder_sec;
            windows_rendered += 1;

            known_latents.extend_from_slice(&w0.latents_f32);
            known_frames = win_end;

            if is_last {
                emitter.emit(&w0.pcm_interleaved_f32, true);
                break;
            } else {
                let emit_f = win_end.saturating_sub(CONTEXT_FRAMES);
                let split_idx = emit_f * SAMPLES_PER_FRAME * 2;
                emitter.emit(&w0.pcm_interleaved_f32[..split_idx], false);
                pending_pcm.extend_from_slice(&w0.pcm_interleaved_f32[split_idx..]);
                committed_frames = emit_f;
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
