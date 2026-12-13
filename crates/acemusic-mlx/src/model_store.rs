use crate::ffi::{AceError, AceResult};
use serde::Deserialize;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

const REQUIRED_FLASH_REL_PATHS: &[&str] = &[
    "lm/model.safetensors",
    "lm/loop/weights.safetensors",
    "lm/tokenizer.json",
    "dit/weights.safetensors",
    "dit/tokenizer/tokenizer.json",
    "decoder/weights.safetensors",
];

const FLASH_REPO_4BIT: &str = "mlx-community/ACE-Music-V1-Flash-4bit";
const FLASH_REPO_8BIT: &str = "mlx-community/ACE-Music-V1-Flash-8bit";
const PARALLEL_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024;
const PARALLEL_WORKERS: u64 = 8;

#[derive(Deserialize)]
struct HfModelManifest {
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Deserialize)]
struct HfSibling {
    rfilename: String,
}

pub fn is_valid_flash_dir(dir: &Path) -> bool {
    REQUIRED_FLASH_REL_PATHS
        .iter()
        .all(|rel| dir.join(rel).is_file())
}

/// Resolve an installed `ACE-Music-V1-Flash` weight bundle directory across shared locations
/// (`ACEMUSIC_MODELS_DIR`, `OXITONE_ACE_MODELS_DIR`, `~/Library/Caches/AceMusicMLX/Models/ace-music-v1`,
/// `~/Library/Caches/Oxitone/Models/ace-music-v1`, or HuggingFace Hub cache).
pub fn resolve_flash_dir(explicit: Option<&Path>, weight_bits: u8) -> AceResult<PathBuf> {
    let sub = if weight_bits == 8 {
        "flash-8bit"
    } else {
        "flash"
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit {
        candidates.push(p.to_path_buf());
        candidates.push(p.join(sub));
        candidates.push(p.join("flash"));
    }

    for env_key in ["ACEMUSIC_MODELS_DIR", "OXITONE_ACE_MODELS_DIR"] {
        if let Ok(val) = std::env::var(env_key) {
            let p = PathBuf::from(val.trim());
            if !p.as_os_str().is_empty() {
                candidates.push(p.clone());
                candidates.push(p.join(sub));
                candidates.push(p.join("flash"));
            }
        }
    }

    if let Some(home) = dirs::home_dir() {
        for base in [
            home.join("Library/Caches/AceMusicMLX/Models/ace-music-v1"),
            home.join("Library/Caches/Oxitone/Models/ace-music-v1"),
        ] {
            candidates.push(base.join(sub));
            candidates.push(base.join("flash"));
            candidates.push(base);
        }

        let hf_root = std::env::var("HF_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|_| home.join(".cache/huggingface"));
        let repo_folder = if weight_bits == 8 {
            "models--mlx-community--ACE-Music-V1-Flash-8bit"
        } else {
            "models--mlx-community--ACE-Music-V1-Flash-4bit"
        };
        let snaps = hf_root.join("hub").join(repo_folder).join("snapshots");
        if let Ok(entries) = std::fs::read_dir(snaps) {
            for entry in entries.flatten() {
                candidates.push(entry.path());
            }
        }
    }

    for cand in candidates {
        if is_valid_flash_dir(&cand) {
            return Ok(cand.canonicalize().unwrap_or(cand));
        }
    }

    Err(AceError::ModelNotFound(
        "ACE-Music-V1-Flash MLX weights not found in ~/Library/Caches/{AceMusicMLX,Oxitone}/Models/ace-music-v1 or HF_HOME".into(),
    ))
}

pub fn default_models_root() -> PathBuf {
    if let Ok(val) = std::env::var("ACEMUSIC_MODELS_DIR") {
        let p = PathBuf::from(val.trim());
        if !p.as_os_str().is_empty() {
            return p;
        }
    }
    if let Some(home) = dirs::home_dir() {
        let oxi = home.join("Library/Caches/Oxitone/Models/ace-music-v1");
        if oxi.join("flash/lm/model.safetensors").is_file() {
            return oxi;
        }
        return home.join("Library/Caches/AceMusicMLX/Models/ace-music-v1");
    }
    PathBuf::from("models/ace-music-v1")
}

fn probe_range_support(url: &str, bearer: Option<&str>) -> Option<(String, u64)> {
    let mut cmd = Command::new("/usr/bin/curl");
    cmd.args([
        "-sSL",
        "--range",
        "0-0",
        "-o",
        "/dev/null",
        "-D",
        "-",
        "-w",
        "\n__FINAL_URL__:%{url_effective}\n",
        "-A",
        "acemusic-mlx/0.1",
    ]);
    if let Some(token) = bearer {
        cmd.arg("-H").arg(format!("Authorization: Bearer {token}"));
    }
    cmd.arg(url);

    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut final_url = url.to_string();
    let mut total_bytes: Option<u64> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(u) = trimmed.strip_prefix("__FINAL_URL__:") {
            if !u.is_empty() {
                final_url = u.to_string();
            }
        } else if trimmed.to_ascii_lowercase().starts_with("content-range:") {
            if let Some((_, total_str)) = trimmed.rsplit_once('/') {
                if let Ok(parsed) = total_str.trim().parse::<u64>() {
                    if parsed > 0 {
                        total_bytes = Some(parsed);
                    }
                }
            }
        }
    }
    total_bytes.map(|total| (final_url, total))
}

fn run_curl_to_file(
    url: &str,
    dest: &Path,
    range: Option<(u64, u64)>,
    bearer: Option<&str>,
) -> AceResult<()> {
    let mut cmd = Command::new("/usr/bin/curl");
    cmd.args([
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--retry",
        "3",
        "-A",
        "acemusic-mlx/0.1",
    ]);
    if let Some((start, end)) = range {
        cmd.arg("--range").arg(format!("{start}-{end}"));
    }
    if let Some(token) = bearer {
        cmd.arg("-H").arg(format!("Authorization: Bearer {token}"));
    }
    cmd.arg("-o").arg(dest).arg(url);

    let out = cmd
        .output()
        .map_err(|e| std::io::Error::other(format!("Failed to invoke curl for {url}: {e}")))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(AceError::Io(std::io::Error::other(format!(
            "Download failed for {url}: {}",
            stderr.trim()
        ))));
    }
    Ok(())
}

/// Download a URL atomically to `dest`, automatically accelerating large files via parallel HTTP Range streams.
pub fn download_url_fast(url: &str, dest: &Path, bearer: Option<&str>) -> AceResult<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension(format!("part-{}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);

    if let Some((final_url, total)) = probe_range_support(url, bearer) {
        if total >= PARALLEL_THRESHOLD_BYTES {
            let chunk = total.div_ceil(PARALLEL_WORKERS);
            let mut spans = Vec::new();
            let mut off = 0u64;
            while off < total {
                let end = (off + chunk - 1).min(total - 1);
                spans.push((off, end));
                off = end + 1;
            }
            let part_paths: Vec<PathBuf> = (0..spans.len())
                .map(|i| dest.with_extension(format!("part-{}-{i}", std::process::id())))
                .collect();

            let res: Result<(), AceError> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(spans.len());
                for ((start, end), part_path) in spans.iter().copied().zip(part_paths.iter()) {
                    let u = final_url.as_str();
                    handles.push(
                        s.spawn(move || run_curl_to_file(u, part_path, Some((start, end)), bearer)),
                    );
                }
                for h in handles {
                    h.join().map_err(|_| {
                        std::io::Error::other("Parallel download worker panicked")
                    })??;
                }
                Ok(())
            });

            if let Err(err) = res {
                for p in &part_paths {
                    let _ = std::fs::remove_file(p);
                }
                return Err(err);
            }

            let mut out_file = std::fs::File::create(&tmp)?;
            let mut buf = vec![0u8; 512 * 1024];
            for p in &part_paths {
                let mut pf = std::fs::File::open(p)?;
                loop {
                    let n = pf.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    out_file.write_all(&buf[..n])?;
                }
                let _ = std::fs::remove_file(p);
            }
            out_file.sync_all()?;
            std::fs::rename(&tmp, dest)?;
            return Ok(());
        }
    }

    run_curl_to_file(url, &tmp, None, bearer)?;
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

/// Ensure `ACE-Music-V1-Flash` MLX safetensors & tokenizers are present locally, downloading missing files from HuggingFace Hub in pure Rust.
pub fn ensure_flash_weights(
    explicit_models_dir: Option<&Path>,
    weight_bits: u8,
) -> AceResult<PathBuf> {
    if let Ok(found) = resolve_flash_dir(explicit_models_dir, weight_bits) {
        return Ok(found);
    }

    let root = explicit_models_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(default_models_root);
    let sub = if weight_bits == 8 {
        "flash-8bit"
    } else {
        "flash"
    };
    let target = root.join(sub);
    std::fs::create_dir_all(&target)?;

    let repo_id = if weight_bits == 8 {
        FLASH_REPO_8BIT
    } else {
        FLASH_REPO_4BIT
    };
    let endpoint = std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
        .trim_end_matches('/')
        .to_string();
    let hf_token = std::env::var("HF_TOKEN")
        .ok()
        .filter(|s| !s.trim().is_empty());

    let api_url = format!("{endpoint}/api/models/{repo_id}");
    let manifest_tmp = target.join(format!(".hf-manifest-{}.json", std::process::id()));
    run_curl_to_file(&api_url, &manifest_tmp, None, hf_token.as_deref())?;
    let manifest_raw = std::fs::read_to_string(&manifest_tmp)?;
    let _ = std::fs::remove_file(&manifest_tmp);

    let manifest: HfModelManifest = serde_json::from_str(&manifest_raw)
        .map_err(|e| std::io::Error::other(format!("parse HF manifest JSON: {e}")))?;
    if manifest.siblings.is_empty() {
        return Err(AceError::ModelNotFound(format!(
            "HuggingFace manifest for {repo_id} returned zero files"
        )));
    }

    for sibling in &manifest.siblings {
        let rel = sibling.rfilename.trim_start_matches('/');
        if rel.is_empty() || rel.contains("..") {
            continue;
        }
        let dest = target.join(rel);
        if dest.is_file() {
            continue;
        }
        eprintln!("[acemusic-mlx] Downloading {repo_id}/{rel} ...");
        let file_url = format!("{endpoint}/{repo_id}/resolve/main/{rel}");
        download_url_fast(&file_url, &dest, hf_token.as_deref())?;
    }

    if !is_valid_flash_dir(&target) {
        return Err(AceError::ModelNotFound(format!(
            "Downloaded bundle at {} is incomplete",
            target.display()
        )));
    }
    Ok(target.canonicalize().unwrap_or(target))
}
