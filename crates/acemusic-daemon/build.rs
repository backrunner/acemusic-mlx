fn main() {
    println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path");
    if let Ok(lib_dir) = std::env::var("DEP_ACEMUSIC_MLX_NATIVE_LIB_DIR") {
        if !lib_dir.is_empty() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        }
    }
}
