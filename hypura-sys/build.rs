use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Canonicalize a path without the Windows extended-length (`\\?\`) prefix.
///
/// CMake's ExternalProject (used by ggml-vulkan for vulkan-shaders-gen) and
/// several CMake directory checks misbehave with `\\?\`-prefixed paths, so we
/// hand CMake plain absolute paths instead.
fn canonicalize_plain(p: &Path) -> PathBuf {
    let c = p
        .canonicalize()
        .expect("vendor/llama.cpp not found — run: git submodule update --init --recursive");
    let s = c.to_str().expect("non-UTF-8 path");
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{}", rest));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    c
}

fn run_or_fail(cmd: &mut Command) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {:?}: {}", cmd, e));
    if !status.success() {
        panic!("command failed with {}: {:?}", status, cmd);
    }
}

/// Check whether an executable is available on PATH.
fn on_path(exe: &str) -> bool {
    let path = match env::var_os("PATH") {
        Some(p) => p,
        None => return false,
    };
    let exts: Vec<String> = if cfg!(target_os = "windows") {
        env::var("PATHEXT")
            .unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".to_string())
            .split(';')
            .map(|e| e.to_ascii_lowercase())
            .collect()
    } else {
        vec![String::new()]
    };
    for dir in env::split_paths(&path) {
        for ext in &exts {
            if dir.join(format!("{}{}", exe, ext)).is_file() {
                return true;
            }
        }
    }
    false
}

/// Recursively collect directories containing llama.cpp/ggml static libraries.
fn collect_lib_dirs(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > 6 {
        return;
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_lib_dirs(&path, depth + 1, out);
        } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            let lower = name.to_ascii_lowercase();
            let stem = lower
                .strip_suffix(".lib")
                .map(|s| s.to_string())
                .or_else(|| {
                    lower
                        .strip_suffix(".a")
                        .map(|s| s.trim_start_matches("lib").to_string())
                });
            if let Some(stem) = stem {
                if matches!(
                    stem.as_str(),
                    "llama"
                        | "ggml"
                        | "ggml-base"
                        | "ggml-cpu"
                        | "ggml-vulkan"
                        | "ggml-cuda"
                        | "shaderc_combined"
                ) {
                    if let Some(parent) = path.parent() {
                        if !out.contains(&parent.to_path_buf()) {
                            out.push(parent.to_path_buf());
                        }
                    }
                }
            }
        }
    }
}

/// GPU backend compiled into llama.cpp, from `HYPURA_GPU_BACKEND`
/// (`vulkan`, the default, or `cuda`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuBackend {
    Vulkan,
    Cuda,
}

fn gpu_backend() -> GpuBackend {
    match env::var("HYPURA_GPU_BACKEND")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "" | "vulkan" => GpuBackend::Vulkan,
        "cuda" => GpuBackend::Cuda,
        other => panic!("HYPURA_GPU_BACKEND={other:?}: expected \"vulkan\" or \"cuda\""),
    }
}

/// CUDA toolkit root: `CUDA_PATH` (set by the Windows installer), else the
/// Linux default `/usr/local/cuda`.
fn cuda_root() -> Option<PathBuf> {
    env::var_os("CUDA_PATH")
        .map(PathBuf::from)
        .or_else(|| Some(PathBuf::from("/usr/local/cuda")))
        .filter(|p| p.is_dir())
}

fn main() {
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    println!("cargo:rerun-if-env-changed=HYPURA_GPU_BACKEND");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CMAKE_CUDA_ARCHITECTURES");
    let backend = gpu_backend();
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let llama_dir = canonicalize_plain(&Path::new(&manifest_dir).join("../vendor/llama.cpp"));

    // Build llama.cpp via cmake. We invoke cmake directly (rather than through
    // the cmake-rs wrapper) so that plain absolute paths and an explicit
    // generator reach the configure step — required for ggml-vulkan's
    // ExternalProject-based shader compiler on MSVC.
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let build_dir = out_dir.join("llama-build");

    let mut configure = Command::new("cmake");
    configure
        .arg("-S")
        .arg(&llama_dir)
        .arg("-B")
        .arg(&build_dir)
        .arg("-DCMAKE_BUILD_TYPE=Release")
        .arg("-DBUILD_SHARED_LIBS=OFF")
        .arg("-DLLAMA_BUILD_TESTS=OFF")
        .arg("-DLLAMA_BUILD_EXAMPLES=OFF")
        .arg("-DLLAMA_BUILD_SERVER=OFF")
        .arg("-DLLAMA_BUILD_TOOLS=OFF")
        .arg("-DLLAMA_BUILD_COMMON=OFF")
        .arg("-DLLAMA_BUILD_APP=OFF")
        .arg("-DLLAMA_OPENSSL=OFF")
        .arg("-DLLAMA_CURL=OFF")
        .arg(format!(
            "-DGGML_VULKAN={}",
            if backend == GpuBackend::Vulkan {
                "ON"
            } else {
                "OFF"
            }
        ))
        .arg(format!(
            "-DGGML_CUDA={}",
            if backend == GpuBackend::Cuda {
                "ON"
            } else {
                "OFF"
            }
        ))
        .arg("-DGGML_CPU=ON")
        .arg("-DGGML_NATIVE=OFF")
        .arg("-DGGML_BLAS=OFF")
        .arg("-DGGML_OPENMP=OFF")
        // Repacked (interleaved) Q4_0/IQ4_NL/Q8_0 kernels for RAM-resident layers.
        .arg("-DGGML_CPU_REPACK=ON");

    // Ninja is the proven-good generator for the MSVC + Vulkan toolchain
    // (single-config, no Visual Studio generator path quirks). On Unix we use
    // Ninja when available and otherwise fall back to the platform default.
    if cfg!(target_os = "windows") || on_path("ninja") {
        configure.arg("-G").arg("Ninja");
    }

    // Match the MSVC CRT flavor to the one Rust will use at link time so the
    // static llama.cpp libraries don't conflict with the Rust runtime.
    if cfg!(target_env = "msvc") {
        let crt_static = env::var("CARGO_CFG_TARGET_FEATURE")
            .map(|f| f.split(',').any(|f| f == "crt-static"))
            .unwrap_or(false);
        configure.arg("-DCMAKE_POLICY_DEFAULT_CMP0091=NEW");
        configure.arg(format!(
            "-DCMAKE_MSVC_RUNTIME_LIBRARY={}",
            if crt_static {
                "MultiThreaded"
            } else {
                "MultiThreadedDLL"
            }
        ));
    }

    if cfg!(target_arch = "aarch64") {
        // Enable hardware ARMv8.6 NEON dotprod (`vdotq_s32`), fp16 vector arithmetic,
        // and int8 matrix multiply (`vmmlaq_s32`) for quantized CPU layers without enabling SME.
        configure.arg("-DGGML_CPU_ARM_ARCH=armv8.6-a+dotprod+fp16+i8mm");
    }

    if backend == GpuBackend::Cuda {
        // Default to the GPU present at build time; llama.cpp's own default with
        // GGML_NATIVE=OFF compiles ~10 architectures (very slow). Override with
        // e.g. CMAKE_CUDA_ARCHITECTURES=86 to build on a machine without a GPU.
        let archs = env::var("CMAKE_CUDA_ARCHITECTURES").unwrap_or_else(|_| "native".into());
        configure.arg(format!("-DCMAKE_CUDA_ARCHITECTURES={archs}"));
        if let Some(root) = cuda_root() {
            let nvcc = root.join("bin").join(if target_os == "windows" {
                "nvcc.exe"
            } else {
                "nvcc"
            });
            if nvcc.is_file() {
                configure.arg(format!("-DCMAKE_CUDA_COMPILER={}", nvcc.display()));
            }
        }
    }

    run_or_fail(&mut configure);

    // A bare `--parallel` overrides CMAKE_BUILD_PARALLEL_LEVEL with ninja's default
    // (CPUs + 2). In containers that is the host's CPU count: a 31 GB RunPod pod
    // ran ~100 nvcc jobs and got OOM-killed. Pass an explicit count instead:
    // CMAKE_BUILD_PARALLEL_LEVEL if set, else cargo's `-j` (NUM_JOBS), which
    // already honours container CPU quotas.
    println!("cargo:rerun-if-env-changed=CMAKE_BUILD_PARALLEL_LEVEL");
    let jobs = env::var("CMAKE_BUILD_PARALLEL_LEVEL")
        .ok()
        .or_else(|| env::var("NUM_JOBS").ok())
        .filter(|j| j.parse::<u32>().is_ok_and(|n| n > 0))
        .unwrap_or_else(|| "4".into());
    let mut build = Command::new("cmake");
    build
        .arg("--build")
        .arg(&build_dir)
        .arg("--parallel")
        .arg(&jobs);
    run_or_fail(&mut build);

    let mut lib_dirs: Vec<PathBuf> = Vec::new();
    collect_lib_dirs(&build_dir, 0, &mut lib_dirs);
    if lib_dirs.is_empty() {
        panic!(
            "no llama/ggml static libraries found under {} — did the cmake build succeed?",
            build_dir.display()
        );
    }
    for dir in &lib_dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }

    // Link the static libraries produced by cmake
    println!("cargo:rustc-link-lib=static=llama");
    println!("cargo:rustc-link-lib=static=ggml");
    println!("cargo:rustc-link-lib=static=ggml-base");
    println!("cargo:rustc-link-lib=static=ggml-cpu");

    match backend {
        GpuBackend::Vulkan => {
            println!("cargo:rustc-link-lib=static=ggml-vulkan");
            // Newer ggml-vulkan compiles some shaders at runtime with shaderc, built
            // in-tree (vk-shaderc/) as shaderc_combined (shaderc + glslang +
            // SPIRV-Tools). Older llama.cpp versions don't produce it.
            let has_shaderc = lib_dirs.iter().any(|d| {
                d.join("shaderc_combined.lib").is_file()
                    || d.join("libshaderc_combined.a").is_file()
            });
            if has_shaderc {
                println!("cargo:rustc-link-lib=static=shaderc_combined");
            }
            if target_os == "windows" {
                // vulkan-1.lib (import lib for vulkan-1.dll) from the Windows Vulkan SDK
                if let Some(sdk) = env::var_os("VULKAN_SDK") {
                    let lib = PathBuf::from(sdk).join("Lib");
                    if lib.is_dir() {
                        println!("cargo:rustc-link-search=native={}", lib.display());
                    }
                }
                println!("cargo:rustc-link-lib=dylib=vulkan-1");
            } else {
                // libvulkan.so.1 from distro packages or the Linux Vulkan SDK
                println!("cargo:rustc-link-lib=dylib=vulkan");
            }
        }
        GpuBackend::Cuda => {
            println!("cargo:rustc-link-lib=static=ggml-cuda");
            if let Some(root) = cuda_root() {
                let lib = if target_os == "windows" {
                    root.join("lib").join("x64")
                } else {
                    root.join("lib64")
                };
                println!("cargo:rustc-link-search=native={}", lib.display());
                // Link-time stub for libcuda; the driver's real libcuda.so.1 is
                // loaded at runtime (containers often lack the unversioned .so).
                let stubs = lib.join("stubs");
                if stubs.is_dir() {
                    println!("cargo:rustc-link-search=native={}", stubs.display());
                }
            }
            for lib in ["cudart", "cublas", "cublasLt", "cuda"] {
                println!("cargo:rustc-link-lib=dylib={lib}");
            }
        }
    }
    if target_os == "windows" {
        // ggml-cpu probes the Windows registry (RegOpenKeyExA & friends) for
        // CPU brand strings; advapi32.lib is not linked by rustc by default.
        println!("cargo:rustc-link-lib=dylib=advapi32");
    }

    // C++ standard library: MSVC links its runtime automatically; macOS clang
    // builds against libc++; Linux gcc/clang default to libstdc++.
    match target_os.as_str() {
        "windows" => {}
        "macos" | "ios" => println!("cargo:rustc-link-lib=c++"),
        _ => println!("cargo:rustc-link-lib=stdc++"),
    }

    // Compile our custom buffer type C shim
    let src_dir = PathBuf::from(&manifest_dir).join("src");
    let include_ggml_internal = llama_dir.join("ggml/src");
    let mut cc_build = cc::Build::new();
    cc_build
        .file(src_dir.join("hypura_buft.c"))
        .include(llama_dir.join("include"))
        .include(llama_dir.join("ggml/include"))
        .include(&include_ggml_internal)
        .include(&src_dir);
    // `-std=c11` is not understood by MSVC (D9002 warning); MSVC targets
    // C11 by default in recent versions and cl.exe rejects GNU-style flags.
    if !cfg!(target_os = "windows") {
        cc_build.flag("-std=c11");
    }
    cc_build.compile("hypura_buft");
    println!("cargo:rerun-if-changed=src/hypura_buft.c");
    println!("cargo:rerun-if-changed=src/hypura_buft.h");

    // Generate Rust bindings via bindgen
    let include_llama = llama_dir.join("include");
    let include_ggml = llama_dir.join("ggml/include");

    let bindings = bindgen::Builder::default()
        .header(
            PathBuf::from(&manifest_dir)
                .join("wrapper.h")
                .to_str()
                .unwrap()
                .to_string(),
        )
        .clang_arg(format!("-I{}", include_llama.display()))
        .clang_arg(format!("-I{}", include_ggml.display()))
        .clang_arg(format!("-I{}", src_dir.display()))
        .allowlist_function("llama_.*")
        .allowlist_function("ggml_.*")
        .allowlist_function("gguf_.*")
        .allowlist_function("hypura_.*")
        .allowlist_type("llama_.*")
        .allowlist_type("ggml_.*")
        .allowlist_type("gguf_.*")
        .allowlist_type("hypura_.*")
        .allowlist_var("LLAMA_.*")
        .allowlist_var("GGML_.*")
        .allowlist_var("GGUF_.*")
        .derive_debug(true)
        .derive_default(true)
        // The sampler chain API is used only through opaque pointers (Rust
        // never dereferences llama_sampler), so mark it opaque: the type
        // name stays usable for `*mut llama_sampler` while bindgen drops
        // all layout assumptions (the struct is opaque in C++ but declared
        // in C, which previously produced a bogus 1-byte layout assert).
        .opaque_type("llama_sampler")
        .generate()
        .expect("Failed to generate bindings");

    let out_path = PathBuf::from(env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out_path.join("bindings.rs"))
        .expect("Failed to write bindings");

    // Rebuild if llama.cpp sources change
    println!("cargo:rerun-if-changed=wrapper.h");
    println!(
        "cargo:rerun-if-changed={}",
        llama_dir.join("include").display()
    );
    println!("cargo:rerun-if-changed={}", llama_dir.join("src").display());
    println!(
        "cargo:rerun-if-changed={}",
        llama_dir.join("ggml").display()
    );
}
