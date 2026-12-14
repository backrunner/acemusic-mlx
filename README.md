# `acemusic-mlx`

Native **Rust + C++20/Metal (`libmlx`)** inference and streaming engine for **ACE-Music-V1-Flash** on Apple Silicon (`aarch64-apple-darwin`), shared across **EndlessLo** and **[Oxitone](https://github.com/backrunner/oxitone)**.

## Key Optimizations

- **Zero Python Runtime or Build Venv**: Links the C++ `libmlx.dylib` SDK directly via C++20 FFI with `QOS_CLASS_USER_INITIATED` thread governance so CoreAudio real-time I/O threads are never preempted, and downloads HuggingFace safetensors bundles in pure Rust.
- **Looped Qwen3.5-2B + 8-bit DSpark Speculative Decoding**:
  - Load-time QMM projection fusion (`in_proj_qkv+z`, `in_proj_b+a`, `q+k+v`, `gate+up`) across all 24 physical target layers and 5 drafter layers.
  - Zero-re-prefill KV + GatedDeltaNet + Drafter `CtxCache` continuity across `plan -> abc -> music` stages (`1`-token separator transition).
  - Stage-sliced output heads (`V_music = 32,770` — `8.57×` smaller than `280,845`), 8-bit DSpark precision floor with Rank-256 Markov head, single-sync GPU speculative verification, and `O(1)` full-block GDN commit.
  - Custom `ace_loop_ortho_inject` & `ace_window_penalty_apply` SIMDgroup Metal kernels.
- **2B Flow-Matching DiT + 48 kHz Spectral Audio Decoder**:
  - True zero-copy bidirectional Gated DeltaNet scan (anti-causal time-flipped `conv1d` + `REVERSE=1` register scan with zero `[1, L, 2048]` gather copies), `ace_offset_rms_norm`, single-pass Refiner layers `18..23`, and dynamic unpadded sequence execution.
  - High-occupancy (`6.6 KB` threadgroup RAM -> `4×` core occupancy) portable M1–M5 `simdgroup_half8x8` 2D phase-fused transposed convolution + shortcut + `SnakeBeta` + zero-copy `complex64` GPU `irfft` + centered Hann overlap-add.
- **Streaming options**
  - `generate_with_callbacks` with `streaming_first_chunk` enabled opens with 64 music frames and publishes the first 1.28 seconds of audio before expanding to 256 and then 768 frames.
  - `generate_windowed` starts with a full 768-frame window, normally publishing 20.48 seconds and retaining 10.24 seconds for overlap. It interleaves language model sampling and rendering when both models can stay resident. Otherwise it samples the full sequence first.
  - Pass `tail_room_seconds` to allow a natural ending beyond the planned duration, up to 600 seconds total. These are audio durations. Wall-clock latency depends on the model and hardware.
- **ITU-R BS.1770-4 Loudness Mastering**:
  - Built-in 48 kHz K-weighted 400 ms gated integrated loudness normalization (`-16.0 LUFS` default) + exponential soft-knee true-peak limiting (`<= -1.0 dBTP`).

## Prerequisites

- macOS on Apple Silicon (`arm64`, M1–M5)
- Rust stable toolchain (`cargo`) + Xcode Command Line Tools (`clang++` with C++20 & Metal support)
- Native MLX C++ library (`brew install mlx`, or point `ACEMUSIC_MLX_DIR` to an MLX SDK directory containing `include/mlx/mlx.h`, `lib/libmlx.dylib`, and `lib/mlx.metallib`)

## Quick Start

```bash
cargo build --release

# Download ACE-Music-V1-Flash MLX weights in pure Rust (zero Python)
./target/release/acemusic-mlx setup

# Check Apple Silicon Metal capabilities & resolved ACE-Music-V1-Flash weights
./target/release/acemusic-mlx doctor

# Generate a mastered 48 kHz 24-bit stereo WAV
./target/release/acemusic-mlx generate --prompt "warm late-night lofi Rhodes piano, brushed drums, upright bass" --duration 16 --bpm 74 --out lofi.wav

# Run 12s batch & 24s <1s streaming benchmarks
./target/release/acemusic-mlx benchmark

# Start the resident HTTP + Streamable MCP JSON-RPC 2.0 daemon (or stdio MCP server)
./target/release/acemusic-mlx daemon --host 127.0.0.1 --port 23767
./target/release/acemusic-mlx mcp-stdio
```

## Workspace Crates

- `crates/acemusic-mlx`: Embeddable Rust library crate (`AceMusicEngine`) + C++20/Metal `libmlx` FFI, stage planner, ITU-R BS.1770-4 loudness mastering, and pure-Rust model downloader.
- `crates/acemusic-daemon`: Native CLI (`acemusic-mlx`), single-GPU async job queue with idle TTL weight unloading, resident HTTP `/mcp` server, and `mcp-stdio` JSON-RPC 2.0 server.

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (`SPDX-License-Identifier: Apache-2.0`).

Third-party model weights (such as `ACE-Music-V1-Flash` checkpoints) are downloaded separately at runtime and remain subject to their respective upstream model licenses; see [NOTICE](NOTICE) for details.
