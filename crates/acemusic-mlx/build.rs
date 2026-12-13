use std::path::{Path, PathBuf};

fn has_mlx_files(p: &Path) -> bool {
    p.join("include/mlx/mlx.h").exists() && p.join("lib/libmlx.dylib").exists()
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path)?;
        } else if ty.is_file() || ty.is_symlink() {
            std::fs::copy(entry.path(), &dst_path)?;
        }
    }
    Ok(())
}

fn stage_native_sdk(source_mlx_root: &Path, target_sdk: &Path) -> Option<PathBuf> {
    if has_mlx_files(target_sdk) {
        return Some(
            target_sdk
                .canonicalize()
                .unwrap_or_else(|_| target_sdk.to_path_buf()),
        );
    }
    let tmp_sdk = target_sdk.with_extension(format!("staging-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_sdk);
    let copied = copy_dir_recursive(&source_mlx_root.join("include"), &tmp_sdk.join("include"))
        .and_then(|()| copy_dir_recursive(&source_mlx_root.join("lib"), &tmp_sdk.join("lib")));
    if copied.is_err() {
        let _ = std::fs::remove_dir_all(&tmp_sdk);
        return None;
    }
    if let Some(parent) = target_sdk.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if std::fs::rename(&tmp_sdk, target_sdk).is_err() {
        let _ = std::fs::remove_dir_all(&tmp_sdk);
    }
    if has_mlx_files(target_sdk) {
        Some(
            target_sdk
                .canonicalize()
                .unwrap_or_else(|_| target_sdk.to_path_buf()),
        )
    } else {
        None
    }
}

fn scan_legacy_wheel_mlx(root: &Path) -> Option<PathBuf> {
    for py_ver in ["python3.14", "python3.13", "python3.12", "python3.11"] {
        let candidate = root.join(format!("lib/{py_ver}/site-packages/mlx"));
        if has_mlx_files(&candidate) {
            return Some(candidate.canonicalize().unwrap_or(candidate));
        }
    }
    None
}

fn find_mlx_root() -> Option<PathBuf> {
    // 1. Explicit C++ MLX SDK environment overrides
    for env_key in ["ACEMUSIC_MLX_DIR", "MLX_DIR"] {
        if let Ok(custom) = std::env::var(env_key) {
            let p = PathBuf::from(custom);
            if has_mlx_files(&p) {
                return Some(p.canonicalize().unwrap_or(p));
            }
        }
    }

    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.join("../..");
    let home_sdk = std::env::var("HOME")
        .ok()
        .map(|h| PathBuf::from(h).join("Library/Caches/AceMusicMLX/mlx-sdk"));

    // 2. Pure native C++ SDK locations (Homebrew `brew install mlx`, /usr/local, vendored, or staged native SDK)
    let mut native_candidates = vec![
        PathBuf::from("/opt/homebrew"),
        PathBuf::from("/usr/local"),
        repo_root.join("vendor/mlx-sdk"),
    ];
    if let Some(ref sdk) = home_sdk {
        native_candidates.push(sdk.clone());
    }
    for cand in native_candidates {
        if has_mlx_files(&cand) {
            return Some(cand.canonicalize().unwrap_or(cand));
        }
    }

    // 3. One-time bootstrap migration: stage pure C++ headers + libmlx.dylib + mlx.metallib
    //    into ~/Library/Caches/AceMusicMLX/mlx-sdk so compiled binaries never link into any Python venv.
    let mut legacy_roots = vec![repo_root.join(".venvs/mlx")];
    for rel_up in ["..", "../..", "../../.."] {
        let base = repo_root.join(rel_up);
        legacy_roots.push(base.join("acemusic-mlx/.venvs/mlx"));
        legacy_roots.push(base.join("quatts/.venvs/mlx"));
    }
    if let Ok(home) = std::env::var("HOME") {
        let hp = PathBuf::from(home);
        legacy_roots.push(hp.join("Library/Caches/AceMusicMLX/venv"));
        legacy_roots.push(hp.join("Library/Caches/Oxitone/Plugins/ace-music-v1/venv"));
    }
    for root in legacy_roots {
        if let Some(found) = scan_legacy_wheel_mlx(&root) {
            if let Some(ref sdk) = home_sdk {
                if let Some(staged) = stage_native_sdk(&found, sdk) {
                    return Some(staged);
                }
            }
            return Some(found);
        }
    }

    None
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_mlx_native)");
    println!("cargo:rerun-if-env-changed=ACEMUSIC_MLX_DIR");
    println!("cargo:rerun-if-env-changed=MLX_DIR");
    println!("cargo:rerun-if-changed=cpp/acemusic_mlx.h");
    println!("cargo:rerun-if-changed=cpp/kernels_metal.hpp");
    println!("cargo:rerun-if-changed=cpp/lm_dspark.hpp");
    println!("cargo:rerun-if-changed=cpp/dit_flow.hpp");
    println!("cargo:rerun-if-changed=cpp/spectral_dec.hpp");
    println!("cargo:rerun-if-changed=cpp/acemusic_mlx.cpp");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    if target_os == "macos" && target_arch == "aarch64" {
        if let Some(mlx_root) = find_mlx_root() {
            let include_dir = mlx_root.join("include");
            let lib_dir = mlx_root.join("lib");

            cc::Build::new()
                .cpp(true)
                .file("cpp/acemusic_mlx.cpp")
                .include(&include_dir)
                .include("cpp")
                .flag("-std=c++20")
                .flag("-O3")
                .flag("-fPIC")
                .flag("-Wno-unused-parameter")
                .flag("-Wno-sign-compare")
                .flag("-Wno-deprecated-copy")
                .flag("-Wno-unused-const-variable")
                .compile("acemusic_mlx_cpp");

            println!("cargo:rustc-link-search=native={}", lib_dir.display());
            println!("cargo:rustc-link-lib=dylib=mlx");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
            println!("cargo:lib_dir={}", lib_dir.display());
            println!("cargo:rustc-cfg=has_mlx_native");
        } else {
            println!(
                "cargo:warning=MLX C++ headers/libmlx.dylib not found; building acemusic-mlx without native MLX FFI"
            );
        }
    }
}
