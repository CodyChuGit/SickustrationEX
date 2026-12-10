//! The built-in engine (feature `native`): Unlimited-SVG run in this process with Candle, on an
//! NVIDIA GPU (`native-cuda`), an Apple Silicon GPU (`native-metal`) or the CPU, with no Python
//! and no server.
//!
//! Unlimited-SVG is a fine-tune of DeepSeek-OCR: the same DeepEncoder (SAM ViT-B and CLIP-L) and
//! DeepSeek-V2 mixture-of-experts decoder, with the same weight names (its `config.json` names
//! `DeepseekOCRForCausalLM` among its architectures). It runs on the DeepSeek-OCR inference stack
//! of [deepseek-ocr.rs](https://github.com/TimmyOVO/deepseek-ocr.rs) (Apache-2.0), at the model
//! card's settings: one 2048 × 2048 global view, no tiles, prompt [`PROMPT`], up to
//! [`MAX_TOKENS`] new tokens.
//!
//! The model folder is a Hugging Face snapshot of `baidu/Unlimited-SVG` (`config.json`,
//! `tokenizer.json` and the safetensors weights), such as the one `hf download baidu/Unlimited-SVG`
//! or the model card's scripts leave in the Hugging Face cache ([`find_model_dir`]).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use candle_core::{DType, Device};
use deepseek_ocr_core::{DecodeParameters, ModelKind, ModelLoadArgs, OcrEngine, VisionSettings};
use tokenizers::Tokenizer;

use crate::{CANVAS, Error, MAX_TOKENS, PROMPT, Result};

/// Where the built-in engine computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accel {
    /// The first NVIDIA GPU (BF16), when built with `native-cuda`.
    Cuda,
    /// The Apple Silicon GPU (F16), when built with `native-metal`.
    Metal,
    /// The CPU (F32): works anywhere, but a redraw takes a long time.
    Cpu,
}

impl Accel {
    /// The fastest this build can use: CUDA, then Metal, then the CPU.
    pub fn best() -> Self {
        if cfg!(feature = "native-cuda") {
            Accel::Cuda
        } else if cfg!(feature = "native-metal") {
            Accel::Metal
        } else {
            Accel::Cpu
        }
    }

    fn device(self) -> Result<(Device, DType)> {
        let fail = |e: candle_core::Error| Error::Native(format!("can't use the {self:?} device: {e}"));
        match self {
            Accel::Cuda => Ok((Device::new_cuda(0).map_err(fail)?, DType::BF16)),
            Accel::Metal => Ok((Device::new_metal(0).map_err(fail)?, DType::F16)),
            Accel::Cpu => Ok((Device::Cpu, DType::F32)),
        }
    }
}

/// The model folder `setting` names, else the newest Hugging Face cache snapshot of
/// `baidu/Unlimited-SVG` (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `.cache/huggingface/hub` in the home
/// folder, `%USERPROFILE%` on Windows). Only a
/// folder that holds a `config.json`, a `tokenizer.json` and weights counts.
pub fn find_model_dir(setting: &str) -> Option<PathBuf> {
    let complete = |d: &Path| d.join("config.json").is_file() && d.join("tokenizer.json").is_file() && weights(d).is_some();
    let setting = setting.trim();
    if !setting.is_empty() {
        let d = PathBuf::from(setting);
        return complete(&d).then_some(d);
    }
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .or_else(|| std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(|h| PathBuf::from(h).join(".cache/huggingface/hub")))?;
    let snapshots = hub.join("models--baidu--Unlimited-SVG").join("snapshots");
    let mut found: Vec<(std::time::SystemTime, PathBuf)> = std::fs::read_dir(snapshots)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|d| complete(d))
        .map(|d| (std::fs::metadata(&d).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), d))
        .collect();
    found.sort();
    found.pop().map(|(_, d)| d)
}

/// The model's one safetensors file in `dir`.
fn weights(dir: &Path) -> Option<PathBuf> {
    let mut files: Vec<PathBuf> =
        std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
    files.sort();
    (files.len() == 1).then(|| files.remove(0))
}

/// The model, loaded.
pub struct Native {
    engine: Box<dyn OcrEngine>,
    tokenizer: Tokenizer,
    dir: PathBuf,
    accel: Accel,
}

impl Native {
    /// Load the model in `dir` for `accel`: seconds from a fast disk, and about 7 GB of memory
    /// (more on the CPU, which computes in F32).
    pub fn load(dir: &Path, accel: Accel) -> Result<Self> {
        let weights = weights(dir).ok_or_else(|| Error::Native(format!("no single safetensors weights file in {}", dir.display())))?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| Error::Native(format!("tokenizer: {e}")))?;
        let (device, dtype) = accel.device()?;
        let config = dir.join("config.json");
        let engine = deepseek_ocr_infer_deepseek::load_model(ModelLoadArgs {
            kind: ModelKind::Deepseek,
            config_path: Some(&config),
            weights_path: Some(&weights),
            snapshot_path: None,
            device,
            dtype,
        })
        .map_err(|e| Error::Native(format!("loading {}: {e:#}", dir.display())))?;
        Ok(Self { engine, tokenizer, dir: dir.to_path_buf(), accel })
    }

    /// Redraw `png` ([`crate::Prepared::png`]) → the model's whole answer. `progress` is told the
    /// tokens made so far; the answer it gets once the model stops is dropped if it answered
    /// `false` (the model can't be stopped mid-answer: Cancel only discards it).
    pub fn redraw(&self, png: &[u8], creativity: f64, progress: &dyn Fn(usize) -> bool) -> Result<String> {
        let image = image::load_from_memory(png).map_err(|e| Error::Image(e.to_string()))?;
        let creativity = creativity.clamp(0.0, 1.0);
        let params = DecodeParameters {
            max_new_tokens: MAX_TOKENS as usize,
            do_sample: creativity > 0.0,
            temperature: creativity,
            top_p: Some(1.0),
            top_k: None,
            repetition_penalty: 1.0,
            no_repeat_ngram_size: None,
            seed: None,
            use_cache: true,
        };
        let vision = VisionSettings { base_size: CANVAS, image_size: CANVAS, crop_mode: false };
        let cancelled = std::sync::atomic::AtomicBool::new(!progress(0));
        let stream = |n: usize, _: &[i64]| {
            if !progress(n) {
                cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        };
        let out =
            self.engine.decode(&self.tokenizer, PROMPT, &[image], vision, &params, Some(&stream)).map_err(|e| Error::Native(format!("{e:#}")))?;
        if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(Error::Cancelled);
        }
        Ok(out.text)
    }
}

/// The model loaded last, kept for the next redraw: loading it takes far longer than a small redraw.
static LOADED: OnceLock<Mutex<Option<Native>>> = OnceLock::new();

/// Redraw `png` with the model in `dir` on `accel`, loading it first unless it is loaded already.
/// One redraw runs at a time; the next waits for it.
pub fn redraw_with(dir: &Path, accel: Accel, png: &[u8], creativity: f64, progress: &dyn Fn(usize) -> bool) -> Result<String> {
    let slot = LOADED.get_or_init(|| Mutex::new(None));
    let mut held = slot.lock().map_err(|_| Error::Native("an earlier redraw stopped with an internal error".into()))?;
    if held.as_ref().is_none_or(|n| n.dir != dir || n.accel != accel) {
        // Free the old model before the new one takes its memory.
        *held = None;
        *held = Some(Native::load(dir, accel)?);
    }
    match held.as_ref() {
        Some(native) => native.redraw(png, creativity, progress),
        None => Err(Error::Native("the model isn't loaded".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unlimited-SVG's own config reads as a DeepSeek-OCR (first generation) model: the 32k context
    /// it needs for long SVGs, and the MoE decoder the weights fill.
    #[test]
    fn the_model_config_reads_as_deepseek_ocr() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/unlimited-svg-config.json");
        let cfg = deepseek_ocr_infer_deepseek::config::load_ocr_config(Some(&path)).unwrap();
        let lang = cfg.resolved_language_config().unwrap();
        assert!(lang.max_position_embeddings >= MAX_TOKENS as usize + 1024, "room for the image tokens and the longest answer");
        assert_eq!(lang.vocab_size, 129280);
    }

    #[test]
    fn a_folder_without_the_model_is_not_found() {
        let dir = std::env::temp_dir().join(format!("airedraw-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(find_model_dir(&dir.to_string_lossy()).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The whole model on a real picture, when `UNLIMITED_SVG_DIR` names a downloaded snapshot
    /// (`hf download baidu/Unlimited-SVG`); without it there is nothing to run and it returns.
    /// `UNLIMITED_SVG_IMAGE` picks the picture (default: a red disc drawn here).
    #[test]
    fn the_model_redraws_a_picture_when_it_is_downloaded() {
        let Some(dir) = std::env::var_os("UNLIMITED_SVG_DIR").map(PathBuf::from) else { return };
        let bytes = match std::env::var_os("UNLIMITED_SVG_IMAGE") {
            Some(p) => std::fs::read(p).unwrap(),
            None => {
                let img = image::RgbaImage::from_fn(256, 256, |x, y| {
                    let (dx, dy) = (x as f64 - 128.0, y as f64 - 128.0);
                    if dx * dx + dy * dy < 90.0 * 90.0 { image::Rgba([220, 30, 30, 255]) } else { image::Rgba([255, 255, 255, 255]) }
                });
                let mut png = Vec::new();
                img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
                png
            }
        };
        let prepared = crate::prepare(&bytes).unwrap();
        let raw = redraw_with(&dir, Accel::best(), &prepared.png, 0.0, &|_| true).unwrap();
        let svg = crate::extract_svg(&raw).unwrap_or_else(|| panic!("no SVG in: {raw}"));
        assert!(crate::frame_svg(svg, prepared.size).is_ok(), "{svg}");
        if let Some(out) = std::env::var_os("UNLIMITED_SVG_OUT") {
            std::fs::write(out, svg).unwrap();
        }
    }
}
