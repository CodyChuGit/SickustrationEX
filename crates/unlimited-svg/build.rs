//! With the `cuda` feature, compiles our CUDA kernels in `kernels/` to PTX with the CUDA
//! toolkit's nvcc, as Candle does for its own (`CUDA_COMPUTE_CAP` picks the GPU generation).

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=kernels");
    #[cfg(feature = "cuda")]
    cuda();
}

#[cfg(feature = "cuda")]
fn cuda() {
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap_or_default());
    let built = bindgen_cuda::Builder::default()
        .kernel_paths(vec![
            "kernels/moe_decode.cu",
            "kernels/attn_decode.cu",
            "kernels/ops_decode.cu",
            "kernels/sam_softmax.cu",
            "kernels/sam_flash.cu",
            "kernels/decode_step.cu",
        ])
        .arg("-std=c++17")
        .arg("-O3")
        .build_ptx()
        .and_then(|bindings| bindings.write(out.join("ptx.rs")));
    if let Err(error) = built {
        println!("cargo::error=could not compile the CUDA kernels in kernels/: {error:?}");
    }
}
