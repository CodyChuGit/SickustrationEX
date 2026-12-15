# Unlimited-SVG redraw samples

The first full runs of `baidu/Unlimited-SVG` (snapshot `cc45db73`) in the `unlimited-svg` crate on a GPU, made with
`cargo test --release -p unlimited-svg --features cuda -- --nocapture the_model_redraws`, with
`UNLIMITED_SVG_DIR`, `UNLIMITED_SVG_IMAGE` and `UNLIMITED_SVG_OUT` set for each picture. Each SVG here is the model's
answer as it came out, unedited.

| Picture | Input | Answer | Load | Tokens | Generation | Tokens/s | Peak VRAM |
|---|---|---|---|---|---|---|---|
| `assets/app-icon/si/si-1024.png` | 1024×1024 | [si-logo.svg](si-logo.svg) | 3.6 s | 362 | 13.6 s | 26.7 | 21.5 GB |
| `docs/images/art-still-life.png` | 1200×771 | [still-life.svg](still-life.svg) | 2.8 s | 2 725 | 417.9 s | 6.5 | 21.3 GB |
| `docs/images/dusk-poster.png` | 600×800 | [dusk-poster.svg](dusk-poster.svg) | 2.9 s | 1 719 | 179.9 s | 9.6 | 21.7 GB |

"Load" is the weights loaded to the GPU (the file was already in the OS cache after the first run). "Generation" is the
time from loading to the last token, including the image encoder. Peak VRAM is the card's whole memory use, sampled every
0.5 s with `nvidia-smi` (202 MiB before each run).

## Machine

- GPU: NVIDIA GeForce RTX 5090, 32 GB (compute capability 12.0, `CUDA_COMPUTE_CAP=120`)
- Driver 621.24; CUDA toolkit 13.4 (V13.4.92); MSVC 2022 Build Tools; Windows 10 Pro
- Source: `main` at `c930fc7`, plus the attention fix on this branch

## Problems found

1. **Out of GPU memory in the image encoder (fixed on this branch).** All three runs first failed with
   `sam forward (global)` → `CUDA_ERROR_OUT_OF_MEMORY` at 31.9 GB. SAM's four global-attention layers see
   128 × 128 = 16 384 tokens on the 2048 px canvas, and the code held the whole f32 score matrix, the relative-position
   bias (built on the CPU, then uploaded) and the softmax, about 12.9 GB each across 12 heads. `vision/sam.rs` now
   computes attention a block of rows at a time (at most 256 MB of scores) with the bias built on the device, and a test
   checks that the blocked result matches the whole-matrix one.
2. **Build on CUDA 13 + MSVC.** `candle-kernels` fails to compile unless nvcc passes MSVC the standard preprocessor:
   `set NVCC_PREPEND_FLAGS=-Xcompiler /Zc:preprocessor`. This is a toolchain setting, not a code change.
3. **Generation slows as the answer grows** (26.7 tokens/s at 362 tokens, 6.5 at 2 725), which suggests each new
   token costs more than the last. Not investigated here.
4. **The test stretches non-square pictures.** It uses `resize_exact` to the 2048 canvas, where the model card pads the
   picture on a grey square, so `still-life.svg` and `dusk-poster.svg` are squashed versions of their pictures.
