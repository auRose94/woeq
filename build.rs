//! Builds the HIP kernels for the `hip` feature: ROCm's `hipcc` compiles them into one
//! object, which goes into a static archive the crate links. Nothing runs when the feature
//! is off.
//!
//! `ROCM_PATH` says where ROCm is (else `/opt/rocm`), `HIPCC` names the compiler (else
//! `$ROCM_PATH/bin/hipcc`), and `WOEQ_HIP_ARCH` lists the GPUs to compile for, apart on
//! commas (else the one this machine has).

use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for name in ["WOEQ_HIP_ARCH", "ROCM_PATH", "HIPCC"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if env::var_os("CARGO_FEATURE_HIP").is_none() {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR"));
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let rocm = env::var_os("ROCM_PATH").map_or_else(|| PathBuf::from("/opt/rocm"), PathBuf::from);
    let hipcc = env::var_os("HIPCC").map_or_else(|| rocm.join("bin/hipcc"), PathBuf::from);
    let arches = env::var("WOEQ_HIP_ARCH").unwrap_or_else(|_| "native".to_string());
    let source = root.join("src/hip/kernels.hip");
    println!("cargo:rerun-if-changed={}", source.display());

    let object = out.join("kernels.o");
    let mut compile = Command::new(&hipcc);
    // Position-independent: the object goes into executables and shared libraries that are,
    // and ROCm's own compiler does not make it so unless told, unlike a distribution's.
    compile
        .args(["-c", "-O3", "-ffp-contract=off", "-std=c++17", "-fPIC"])
        .arg(&source)
        .arg("-o")
        .arg(&object);
    for arch in arches
        .split([',', ';'])
        .map(str::trim)
        .filter(|arch| !arch.is_empty())
    {
        compile.arg(format!("--offload-arch={arch}"));
    }
    run(
        &mut compile,
        "compiling the HIP kernels; the hip feature needs ROCm's hipcc (set ROCM_PATH or HIPCC)",
    );

    let archive = out.join("libwoeq_hip.a");
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let mut pack = Command::new(ar);
    pack.arg("crs").arg(&archive).arg(&object);
    run(&mut pack, "archiving the HIP kernels");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=woeq_hip");
    println!(
        "cargo:rustc-link-search=native={}",
        rocm.join("lib").display()
    );
    println!("cargo:rustc-link-lib=dylib=amdhip64");
}

fn run(command: &mut Command, what: &str) {
    let program = command.get_program().to_string_lossy().into_owned();
    let status = command.status().unwrap_or_else(|error| {
        panic!("{what}: could not run {program}: {error}");
    });
    assert!(status.success(), "{what}: {program} exited with {status}");
}
