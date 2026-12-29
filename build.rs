//! Compiles cuda/model.cu with nvcc into a static library and links the CUDA runtime.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let cuda = PathBuf::from(env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into()));
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    for f in ["cuda/model.cu", "cuda/model.h", "build.rs"] {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let obj = out.join("model.o");
    let run = |c: &mut Command| {
        let status = c.status().unwrap_or_else(|e| panic!("{c:?}: {e}"));
        assert!(status.success(), "{c:?} failed");
    };
    run(Command::new(cuda.join("bin/nvcc")).args(["-O3", "-std=c++17", "-arch=sm_75", "-Xcompiler", "-fPIC", "-c", "cuda/model.cu", "-o"]).arg(&obj));
    run(Command::new("ar").arg("crs").arg(out.join("libcme.a")).arg(&obj));
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", cuda.join("lib64").display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda.join("lib64").display());
    println!("cargo:rustc-link-lib=static=cme");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
