//! Unlimited-SVG run in pure Rust.
//!
//! [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT) redraws a picture as
//! SVG. It is a fine-tune of DeepSeek-OCR: a SAM ViT-B and CLIP-L vision encoder whose features a
//! projector maps into a DeepSeek-V2 mixture-of-experts decoder. This crate runs that network on
//! Candle. The model code is adapted from deepseek-ocr.rs (Apache-2.0, see `NOTICE.md`), cut down
//! to the one architecture Unlimited-SVG uses. With the `cuda` feature, CUDA kernels (Candle's and our
//! own in `kernels/`) are the only code that is not Rust; the tokenizer uses a pure-Rust regex engine.
#![doc(test(attr(deny(unsafe_code))))]

pub mod config;
pub mod core;
mod engine;
mod fused_attention;
mod fused_moe;
mod fused_ops;
mod fused_step;
pub mod model;
pub mod transformer;
pub mod vision;

pub use crate::core::inference::{DecodeOutcome, DecodeParameters, VisionSettings};
pub use engine::{Accel, CANVAS, MAX_TOKENS, PROMPT, Redrawn, UnlimitedSvg, find_model_dir, weights_file};
pub use model::DeepseekOcrModel;
