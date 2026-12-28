//! Regression checks for resident sampling. Requires a local Flash bundle with DSpark.
#![cfg(has_mlx_native)]

use acemusic_mlx::ffi::{LmSampleOptions, LmSampleOutput, LmStage, NativeMlxHandle};
use acemusic_mlx::tokenizer::AceTokenizers;
use acemusic_mlx::{build_chat_prompt, resolve_flash_dir, AceError, AceResult, EngineConfig};
use std::cell::Cell;

fn assert_same(a: &LmSampleOutput, b: &LmSampleOutput) {
    assert_eq!(a.token_ids, b.token_ids);
    assert_eq!(a.stats.rounds, b.stats.rounds);
    assert_eq!(a.stats.accepted_tokens, b.stats.accepted_tokens);
    assert_eq!(a.stats.drafted_tokens, b.stats.drafted_tokens);
    assert_eq!(a.stop_token_id, b.stop_token_id);
    assert_eq!(a.hit_stop_token, b.hit_stop_token);
}

#[test]
#[ignore = "requires Apple Silicon, MLX and local ACE-Music-V1-Flash weights with DSpark"]
fn resident_sampling_preserves_request_and_commit_boundaries() -> AceResult<()> {
    let config = EngineConfig::default();
    let flash = resolve_flash_dir(None, config.weight_bits)?;
    let prompt = AceTokenizers::load(&flash)?.encode_lm(&build_chat_prompt(
        "Instrumental with soft piano and hand percussion",
        "",
        true,
        false,
    ))?;
    let opts = LmSampleOptions {
        stage: LmStage::Music,
        max_new_tokens: 64,
        temperature: 1.0,
        top_k: 100,
        top_p: 0.95,
        repetition_penalty: 1.2,
        repetition_window: 8,
        seed: 0xfedc_ba98_7654_3210,
        draft_cap: 5,
        reset_stage_history: true,
        stop_token_ids: &[],
    };
    // Force a partial commit, including the two remaining GDN layers at
    // depths 1 and 3, even if the drafter's entire block was accepted.
    for loop_depth in [1, 2, 3] {
        let engine = NativeMlxHandle::new(
            &flash,
            EngineConfig {
                loop_depth,
                ..config
            },
        )?;
        let sample = |params: &LmSampleOptions<'_>| {
            engine.lm_begin_session(&prompt)?;
            engine.lm_sample(params, None)
        };
        let original = sample(&opts)?;
        assert_eq!(original.token_ids.len(), opts.max_new_tokens);
        assert!(
            original.stats.drafted_tokens > 0,
            "DSpark weights are required"
        );
        let stop = [original.token_ids[0]];
        let stopped = sample(&LmSampleOptions {
            stop_token_ids: &stop,
            ..opts
        })?;
        assert!(stopped.hit_stop_token);
        assert_eq!(stopped.token_ids, stop);
        let next = LmSampleOptions {
            max_new_tokens: 16,
            reset_stage_history: false,
            seed: 17,
            ..opts
        };
        let after_stop = engine.lm_sample(&next, None)?;
        let limited = sample(&LmSampleOptions {
            max_new_tokens: 1,
            ..opts
        })?;
        assert!(!limited.hit_stop_token);
        assert_eq!(limited.token_ids, stop);
        assert_same(&after_stop, &engine.lm_sample(&next, None)?);

        if loop_depth == config.loop_depth {
            // Float parameters and seeds vary without changing the graph shape.
            let changed = LmSampleOptions {
                temperature: 0.65,
                top_p: 0.78,
                repetition_penalty: 1.4,
                seed: 912,
                ..opts
            };
            let warm = sample(&changed)?;
            let calls = Cell::new(0);
            let cancel = || {
                calls.set(calls.get() + 1);
                calls.get() == 3
            };
            engine.lm_begin_session(&prompt)?;
            assert!(matches!(
                engine.lm_sample(&opts, Some(&cancel)),
                Err(AceError::Cancelled)
            ));
            assert_same(&original, &sample(&opts)?);
            engine.unload_lm();
            assert_same(&warm, &sample(&changed)?);
            sample(&LmSampleOptions {
                top_k: 30,
                draft_cap: 1,
                repetition_window: 0,
                ..opts
            })?;
            assert_same(&original, &sample(&opts)?);
        }
    }
    Ok(())
}
