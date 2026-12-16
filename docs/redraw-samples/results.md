# Unlimited-SVG redraw samples

The first full runs of `baidu/Unlimited-SVG` (snapshot `cc45db73`) in the `unlimited-svg` crate on a GPU, made with
`cargo test --release -p unlimited-svg --features cuda -- --nocapture the_model_redraws`, with
`UNLIMITED_SVG_DIR`, `UNLIMITED_SVG_IMAGE` and `UNLIMITED_SVG_OUT` set for each picture. Each SVG here is the model's
answer as it came out, unedited. The test scales a picture to fit the 2048 canvas and pads it on gray, as the app
and the model card do.

| Picture | Input | Answer | Load | Tokens | Generation | Tokens/s | Peak VRAM |
|---|---|---|---|---|---|---|---|
| `assets/app-icon/si/si-1024.png` | 1024×1024 | [si-logo.svg](si-logo.svg) | 3.6 s | 362 | 13.6 s | 26.7 | 21.5 GB |
| `docs/images/art-still-life.png` | 1200×771 | [still-life.svg](still-life.svg) | 3.2 s | 1 780 | 220.2 s | 8.1 | 21.9 GB |
| `docs/images/dusk-poster.png` | 600×800 | [dusk-poster.svg](dusk-poster.svg) | 3.6 s | 1 699 | 257.3 s | 6.6 | 22.1 GB |
| `docs/images/art-neon-drive.png` | 720×900 | [neon-drive.svg](neon-drive.svg) | 4.2 s | 2 055 | 392.6 s | 5.2 | 21.0 GB |
| `docs/redraw-samples/inputs/perspective-city.png` | 1600×1000 | [perspective-city.svg](perspective-city.svg) | 2.9 s | 2 784 | 464.7 s | 6.0 | 21.0 GB |

"Load" is the weights loaded to the GPU (the file was already in the OS cache after the first run). "Generation" is the
time from loading to the last token, including the image encoder. Peak VRAM is the card's whole memory use, sampled every
0.5 s with `nvidia-smi` (202 MiB before each of the first three runs, 224 MiB before the neon drive and the city).

## Machine

- GPU: NVIDIA GeForce RTX 5090, 32 GB (compute capability 12.0, `CUDA_COMPUTE_CAP=120`)
- Driver 621.24; CUDA toolkit 13.4 (V13.4.92); MSVC 2022 Build Tools; Windows 10 Pro
- Source: `main` at `c930fc7`, plus the attention fix and the padded test picture on this branch (first three rows);
  `main` at `f051d39` (neon drive and city)

## Problems found

1. **Out of GPU memory in the image encoder (fixed on this branch).** All three runs first failed with
   `sam forward (global)` → `CUDA_ERROR_OUT_OF_MEMORY` at 31.9 GB. SAM's four global-attention layers see
   128 × 128 = 16 384 tokens on the 2048 px canvas, and the code held the whole f32 score matrix, the relative-position
   bias (built on the CPU, then uploaded) and the softmax, about 12.9 GB each across 12 heads. `vision/sam.rs` now
   computes attention a block of rows at a time (at most 256 MB of scores) with the bias built on the device, and a test
   checks that the blocked result matches the whole-matrix one.
2. **Build on CUDA 13 + MSVC.** `candle-kernels` fails to compile unless nvcc passes MSVC the standard preprocessor:
   `set NVCC_PREPEND_FLAGS=-Xcompiler /Zc:preprocessor`. This is a toolchain setting, not a code change.
3. **Generation is slow on longer answers**: 26.7 tokens/s for the logo's 362 tokens, 6.6 to 8.1 tokens/s for the
   two pictures' 1 700 to 1 800 tokens. Length alone does not set the speed (the poster's slightly shorter answer
   was the slower one), so the cause is not known yet. Not investigated here.
   **Fixed later (branch `claude/decode-speed`):** the KV cache kept one tensor per generated token and joined them
   all on every read, in every layer, so each token cost more than the last. It is now one preallocated buffer per
   layer. Then `UNLIMITED_SVG_PROFILE=1` showed the mixture-of-experts and attention steps as dozens of tiny GPU
   launches each, which our own kernels in `crates/unlimited-svg/kernels/` now do in three or four. After that the
   RMSNorms and residual adds were the largest stage, then the shared experts and the vocabulary projection; one
   kernel now does each norm with its residual add, the shared experts run inside the MoE kernels, the vocabulary
   projection reads the bf16 weight, and the greedy pick runs on the GPU. Last, each weight is kept once (the f32
   copies of the decoder, the head and the bf16 vision copy are gone), the SAM encoder's attention softmax is one
   bit-exact kernel, the MoE routing runs across a block, the greedy pick takes two passes and the weights file is
   read by several threads. Same machine, same pictures, every SVG byte-identical to the ones here up to that
   point. The last column allows rounding changes: every decoder layer of a token runs in one cooperative GPU
   launch (`kernels/decode_step.cu`) instead of about 110 small ones, and SAM's attention is one TF32 pass
   (`kernels/sam_flash.cu`). The Neon Drive SVG is still byte-identical; in the city, 7 of 111 elements moved by
   one unit (no shape or colour changed). `UNLIMITED_SVG_EXACT=1` gives the previous column's bits:

   | Picture | Tokens | Here | Cache fix | + MoE kernel | + attention kernel | + norm, shared expert, head kernels | + one copy of each weight, SAM softmax, routing |
   |---|---|---|---|---|---|---|---|
   | Neon Drive | 2 055 | 392.6 s, 5.2/s | 30.1 s, 68/s | 19.5 s, 105/s | 10.2–11.4 s, 180–202/s | 5.2 s, 396/s | 4.1 s, 497/s | 3.5 s, 584/s |
   | Perspective city | 2 784 | 464.7 s, 6.0/s | 48.4 s, 58/s | 30.8 s, 90/s | 19.0 s, 146/s | 6.6 s, 421/s | 5.4 s, 514/s | 4.6 s, 605/s |

   Peak VRAM was about 21.3 GB until the last step and is now 10.2 GB; loading went from about 2.4 s to 1.7 s.
