# Notice

The model code in this crate (`src/config.rs`, `src/model.rs`, `src/core/`, `src/transformer/`
and `src/vision/`) is adapted from [deepseek-ocr.rs](https://github.com/TimmyOVO/deepseek-ocr.rs)
by TimmyOVO and contributors, at revision 02b933df24f5658d10b37dd48c9c354d95c530c3, under the
Apache License 2.0 (`LICENSE-deepseek-ocr-rs`). Changes from that revision, made for
SickustrationEX in 2026:

- Cut down to the first-generation DeepSeek-OCR network that Unlimited-SVG uses: the Qwen2
  (OCR 2) vision encoder, the other OCR model families, the DSQ quantized-snapshot format and
  runtime quantization, flash attention, and the debug and memory-logging hooks are removed.
- Weights load through Candle's safe buffered safetensors reader instead of a memory map.
- The decode loop's progress callback can stop generation.
- Panicking calls are replaced by errors, and the code follows this workspace's lints.

`src/engine.rs` and `src/lib.rs` are new. The model weights are not part of this crate: they are
[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT), downloaded by the user.
