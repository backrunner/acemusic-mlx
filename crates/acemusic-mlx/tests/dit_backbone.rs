//! Cache isolation checks on real Flash weights. No PCM is decoded or saved.
#![cfg(has_mlx_native)]

use acemusic_mlx::ffi::NativeMlxHandle;
use acemusic_mlx::{resolve_flash_dir, AceResult, DitSampler, EngineConfig};

#[test]
#[ignore = "requires Apple Silicon, MLX and local ACE-Music-V1-Flash weights"]
fn dit_reuses_layouts_without_reusing_conditioning() -> AceResult<()> {
    let config = EngineConfig::default();
    let flash = resolve_flash_dir(None, config.weight_bits)?;
    let engine = NativeMlxHandle::new(&flash, config)?;
    let a = engine.dit_prepare_condition(&[17, 25, 81], &[1, 7])?;
    let b = engine.dit_prepare_condition(&[17, 82, 81], &[1, 7])?;
    let codes: Vec<_> = (0..128).map(|i| i * 137).collect();
    let render = |condition, tokens: &[i32], seed, cfg, sampler| -> AceResult<Vec<u32>> {
        let out = engine.dit_generate_window(
            condition, tokens, None, 0, 0, seed, sampler, 3, cfg, true, false, None,
        )?;
        assert_eq!(out.latents_f32.len(), tokens.len() * 128);
        assert!(out.latents_f32.iter().all(|x| x.is_finite()));
        Ok(out.latents_f32.into_iter().map(f32::to_bits).collect())
    };
    let initial = render(a, &codes[..64], 45, 1.0, DitSampler::Midpoint)?;
    assert_ne!(
        initial,
        render(b, &codes[..64], 45, 1.0, DitSampler::Midpoint)?
    );
    assert_ne!(
        initial,
        render(a, &codes[1..65], 45, 1.0, DitSampler::Midpoint)?
    );
    assert_ne!(
        initial,
        render(a, &codes[..64], 46, 1.0, DitSampler::Midpoint)?
    );

    // Revisit the first shape after guided and differently sized windows
    // have evicted the original specialization.
    let guided = render(a, &codes[..64], 45, 1.25, DitSampler::Midpoint)?;
    assert_ne!(initial, guided);
    render(b, &codes[..96], 7, 1.0, DitSampler::Euler)?;
    render(b, &codes, 7, 1.0, DitSampler::Ab3)?;
    assert_eq!(
        initial,
        render(a, &codes[..64], 45, 1.0, DitSampler::Midpoint)?
    );
    Ok(())
}
