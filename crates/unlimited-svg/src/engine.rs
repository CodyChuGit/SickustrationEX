//! The model as a whole: found on disk, loaded once, and asked to redraw a picture.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use candle_core::{DType, Device};
use image::DynamicImage;
use tokenizers::Tokenizer;

use crate::{DecodeParameters, DeepseekOcrModel, VisionSettings};

/// The side of the square canvas the model reads, in pixels.
pub const CANVAS: u32 = 2048;
/// The prompt the model was trained on.
pub const PROMPT: &str = "<image> SVG:";
/// The most tokens a redraw may write: the model card's limit. Complex art can take over 10,000.
pub const MAX_TOKENS: usize = 30_000;

/// Where the model computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accel {
    /// The first NVIDIA GPU, in BF16. Needs a build with the `cuda` feature.
    Cuda,
    /// The CPU, in F32: works anywhere, but a redraw takes a long time.
    Cpu,
}

impl Accel {
    /// The fastest this build can use: CUDA when built with it, else the CPU.
    pub fn best() -> Self {
        if cfg!(feature = "cuda") { Accel::Cuda } else { Accel::Cpu }
    }

    fn device(self) -> Result<(Device, DType)> {
        match self {
            Accel::Cuda => Ok((Device::new_cuda(0).context("can't use the NVIDIA GPU")?, DType::BF16)),
            Accel::Cpu => Ok((Device::Cpu, DType::F32)),
        }
    }
}

/// The model folder `setting` names, else the newest Hugging Face cache snapshot of
/// `baidu/Unlimited-SVG` (`$HF_HUB_CACHE`, `$HF_HOME/hub`, or `.cache/huggingface/hub` in the home
/// folder, `%USERPROFILE%` on Windows). Only a folder that holds a `config.json`, a
/// `tokenizer.json` and one safetensors weights file counts.
pub fn find_model_dir(setting: &str) -> Option<PathBuf> {
    let setting = setting.trim();
    if !setting.is_empty() {
        let d = PathBuf::from(setting);
        return is_model_dir(&d).then_some(d);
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
        .filter(|d| is_model_dir(d))
        .map(|d| (std::fs::metadata(&d).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH), d))
        .collect();
    found.sort();
    found.pop().map(|(_, d)| d)
}

fn is_model_dir(d: &Path) -> bool {
    d.join("config.json").is_file() && d.join("tokenizer.json").is_file() && weights_file(d).is_some()
}

/// The model's one safetensors file in `dir`.
pub fn weights_file(dir: &Path) -> Option<PathBuf> {
    let mut files: Vec<PathBuf> =
        std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
    files.sort();
    (files.len() == 1).then(|| files.remove(0))
}

/// What a redraw wrote.
#[derive(Clone, Debug)]
pub struct Redrawn {
    /// The model's whole answer: SVG source, possibly cut off if it hit the token limit.
    pub text: String,
    /// Tokens written.
    pub tokens: usize,
    /// Whether `progress` stopped it before the model finished.
    pub stopped: bool,
}

/// Unlimited-SVG, loaded.
pub struct UnlimitedSvg {
    model: DeepseekOcrModel,
    tokenizer: Tokenizer,
    dir: PathBuf,
    accel: Accel,
}

impl UnlimitedSvg {
    /// Load the model in `dir` ([`find_model_dir`]) for `accel`. Takes seconds from a fast disk;
    /// the weights file is held in memory while it loads.
    pub fn load(dir: &Path, accel: Accel) -> Result<Self> {
        let weights = weights_file(dir).ok_or_else(|| anyhow!("no single safetensors weights file in {}", dir.display()))?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer: {e}"))?;
        let (device, dtype) = accel.device()?;
        let model = DeepseekOcrModel::load(&dir.join("config.json"), &weights, device, dtype)?;
        Ok(Self { model, tokenizer, dir: dir.to_path_buf(), accel })
    }

    /// The model `model` and its tokenizer, as loaded from `dir` for `accel`.
    pub fn from_parts(model: DeepseekOcrModel, tokenizer: Tokenizer, dir: PathBuf, accel: Accel) -> Self {
        Self { model, tokenizer, dir, accel }
    }

    /// The folder the model was loaded from.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Where the model computes.
    pub fn accel(&self) -> Accel {
        self.accel
    }

    /// Redraw `image`, already on the model's [`CANVAS`]-square canvas, as SVG. `creativity`
    /// (0–1) is the sampling temperature: 0 for logos, diagrams and charts, 0.5–0.8 for photos.
    /// `progress` is told the tokens written so far after each one; answering `false` stops the
    /// model there.
    pub fn redraw(&self, image: DynamicImage, creativity: f64, progress: &dyn Fn(usize) -> bool) -> Result<Redrawn> {
        self.redraw_at(image, CANVAS, creativity, progress)
    }

    /// [`UnlimitedSvg::redraw`] with the picture read at `size` pixels square.
    fn redraw_at(&self, image: DynamicImage, size: u32, creativity: f64, progress: &dyn Fn(usize) -> bool) -> Result<Redrawn> {
        let creativity = if creativity.is_finite() { creativity.clamp(0.0, 1.0) } else { 0.0 };
        let params = DecodeParameters {
            max_new_tokens: MAX_TOKENS,
            do_sample: creativity > 0.0,
            temperature: creativity,
            top_p: None,
            top_k: None,
            repetition_penalty: 1.0,
            no_repeat_ngram_size: None,
            seed: None,
            use_cache: true,
        };
        let vision = VisionSettings { base_size: size, image_size: size, crop_mode: false };
        let stopped = std::cell::Cell::new(false);
        let stream = |n: usize, _: &[i64]| {
            let go = progress(n);
            stopped.set(!go);
            go
        };
        let device = self.model.device().clone();
        let out = crate::core::profile::stage("run.redraw (whole)", &device, || {
            self.model.decode(&self.tokenizer, PROMPT, &[image], vision, &params, Some(&stream))
        })?;
        Ok(Redrawn { text: out.text, tokens: out.response_tokens, stopped: stopped.get() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unlimited-SVG's own config reads as the DeepSeek-OCR architecture this crate runs, with the
    /// 32k context a long SVG needs.
    #[test]
    fn the_real_model_config_is_read() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/unlimited-svg-config.json");
        let cfg = crate::config::load_ocr_config(Some(&path)).unwrap();
        let lang = cfg.resolved_language_config().unwrap();
        assert!(lang.max_position_embeddings >= MAX_TOKENS + 1024, "room for the image tokens and the longest answer");
        assert!(lang.n_routed_experts.unwrap_or(0) > 0, "the decoder is a mixture of experts");
        assert!(cfg.resolved_projector_config().is_ok());
    }

    #[test]
    fn a_folder_without_the_model_is_not_found() {
        let dir = std::env::temp_dir().join(format!("unlimited-svg-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert!(find_model_dir(&dir.to_string_lossy()).is_none(), "no tokenizer or weights");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The whole model on a picture, when `UNLIMITED_SVG_DIR` names a downloaded snapshot
    /// (`hf download baidu/Unlimited-SVG`); without it there is nothing to run and it returns.
    /// `UNLIMITED_SVG_IMAGE` picks the picture (default: a red disc on white, drawn here) and
    /// `UNLIMITED_SVG_OUT` saves the answer, and `UNLIMITED_SVG_PROFILE=1` prints where decoding spent
    /// its time. Run it with `--release`.
    #[test]
    fn the_model_redraws_a_picture_when_it_is_downloaded() {
        let Some(dir) = std::env::var_os("UNLIMITED_SVG_DIR").map(PathBuf::from) else { return };
        let picture = match std::env::var_os("UNLIMITED_SVG_IMAGE") {
            Some(p) => image::open(p).unwrap(),
            None => DynamicImage::ImageRgb8(image::RgbImage::from_fn(CANVAS, CANVAS, |x, y| {
                let (dx, dy) = (f64::from(x) - 1024.0, f64::from(y) - 1024.0);
                if dx * dx + dy * dy < 600.0 * 600.0 { image::Rgb([220, 30, 30]) } else { image::Rgb([255, 255, 255]) }
            })),
        };
        // As the app and the model card prepare it: onto white, scaled to fit with its aspect kept,
        // centred on a gray square (a stretched picture comes back as a squashed drawing).
        let rgba = picture.to_rgba8();
        let flat = image::RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
            let p = rgba.get_pixel(x, y).0;
            let a = u32::from(p[3]);
            let over = |c: u8| ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8;
            image::Rgb([over(p[0]), over(p[1]), over(p[2])])
        });
        let (w, h) = (f64::from(flat.width().max(1)), f64::from(flat.height().max(1)));
        let side = f64::from(CANVAS);
        let (nw, nh) = if w > h { (side, (h / w * side).round().max(1.0)) } else { ((w / h * side).round().max(1.0), side) };
        let scaled = image::imageops::resize(&flat, nw as u32, nh as u32, image::imageops::FilterType::CatmullRom);
        let mut canvas = image::RgbImage::from_pixel(CANVAS, CANVAS, image::Rgb([127; 3]));
        image::imageops::replace(&mut canvas, &scaled, ((side - nw) * 0.5).round() as i64, ((side - nh) * 0.5).round() as i64);
        let picture = DynamicImage::ImageRgb8(canvas);
        let started = std::time::Instant::now();
        let model = UnlimitedSvg::load(&dir, Accel::best()).unwrap();
        let loaded = started.elapsed();
        let out = model.redraw(picture, 0.0, &|_| true).unwrap();
        let took = started.elapsed() - loaded;
        eprintln!("loaded in {loaded:?}; {} tokens in {took:?} ({:.1}/s)", out.tokens, out.tokens as f64 / took.as_secs_f64());
        eprint!("{}", crate::core::profile::take_report());
        if let Some(path) = std::env::var_os("UNLIMITED_SVG_OUT") {
            std::fs::write(path, &out.text).unwrap();
        }
        assert!(!out.stopped);
        assert!(out.text.contains("<svg") && out.text.contains("</svg>"), "an SVG: {}", out.text);
    }

    /// Answering `false` from `progress` stops the model at once (needs the model, as above).
    #[test]
    fn progress_can_stop_a_redraw_when_the_model_is_downloaded() {
        let Some(dir) = std::env::var_os("UNLIMITED_SVG_DIR").map(PathBuf::from) else { return };
        let model = UnlimitedSvg::load(&dir, Accel::best()).unwrap();
        let picture = DynamicImage::ImageRgb8(image::RgbImage::from_pixel(CANVAS, CANVAS, image::Rgb([255, 255, 255])));
        let out = model.redraw(picture, 0.0, &|n| n < 5).unwrap();
        assert!(out.stopped);
        assert!(out.tokens <= 5);
    }

    /// Small random weights of any shape asked for, with the tensor names of a DeepSeek-OCR
    /// checkpoint: SAM's MLPs are `lin1`/`lin2`, and the MoE gate has no score-correction bias.
    struct RandomWeights;

    impl candle_nn::var_builder::SimpleBackend for RandomWeights {
        fn get(&self, s: candle_core::Shape, _: &str, _: candle_nn::Init, dtype: DType, dev: &Device) -> candle_core::Result<candle_core::Tensor> {
            candle_core::Tensor::randn(0f32, 0.05, s, dev)?.to_dtype(dtype)
        }

        fn get_unchecked(&self, name: &str, _: DType, _: &Device) -> candle_core::Result<candle_core::Tensor> {
            candle_core::bail!("`{name}` needs a shape")
        }

        fn contains_tensor(&self, name: &str) -> bool {
            !(name.ends_with("fc1.weight") || name.ends_with("fc2.weight") || name.ends_with("e_score_correction_bias"))
        }
    }

    /// A model of Unlimited-SVG's architecture shrunk to a few small layers, with random weights
    /// and an end token it can never write, and a tokenizer that knows the prompt's words.
    fn tiny_model(dtype: DType) -> UnlimitedSvg {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/unlimited-svg-config.json");
        let mut cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        cfg["vision_config"]["width"]["sam_vit_b"] =
            serde_json::json!({"downsample_channels": [32, 64], "global_attn_indexes": [1], "heads": 2, "layers": 2, "width": 32});
        cfg["vision_config"]["width"]["clip-l-14-224"] =
            serde_json::json!({"heads": 2, "image_size": 224, "layers": 2, "patch_size": 14, "width": 64});
        cfg["projector_config"]["input_dim"] = serde_json::json!(128);
        cfg["projector_config"]["n_embed"] = serde_json::json!(64);
        let small = serde_json::json!({"hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 32, "n_routed_experts": 4,
            "num_experts_per_tok": 2, "n_shared_experts": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "num_hidden_layers": 2,
            "vocab_size": 16, "eos_token_id": 999});
        for (k, v) in small.as_object().unwrap() {
            cfg[k] = v.clone();
            cfg["language_config"][k] = v.clone();
        }
        let cfg: crate::config::DeepseekOcrConfig = serde_json::from_value(cfg).unwrap();
        let vb = candle_nn::VarBuilder::from_backend(Box::new(RandomWeights), dtype, Device::Cpu);
        let model = DeepseekOcrModel::from_var_builder(cfg, &vb, Device::Cpu, dtype, PathBuf::new()).unwrap();
        let vocab: std::collections::HashMap<String, u32> =
            ["<bos>", "<eos>", "<image>", "SVG", ":", "[UNK]"].iter().enumerate().map(|(i, w)| (w.to_string(), i as u32)).collect();
        let wl = tokenizers::models::wordlevel::WordLevel::builder().vocab(vocab.into_iter().collect()).unk_token("[UNK]".into()).build().unwrap();
        let mut tokenizer = Tokenizer::new(wl);
        tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::bert::BertPreTokenizer));
        tokenizer.add_special_tokens(&[tokenizers::AddedToken::from("<image>", true)]);
        UnlimitedSvg::from_parts(model, tokenizer, PathBuf::new(), Accel::Cpu)
    }

    /// The whole pipeline (image → SAM and CLIP → projector → image tokens in the prompt →
    /// mixture-of-experts decoder with its KV cache → tokens) runs, and `progress` stops it.
    #[test]
    fn a_tiny_model_runs_the_whole_pipeline_and_stops_when_asked() {
        // BF16 is what the GPU computes in: it also takes the F32 copies some layers keep.
        for dtype in [DType::F32, DType::BF16] {
            run_tiny(tiny_model(dtype));
        }
    }

    fn run_tiny(model: UnlimitedSvg) {
        let picture = DynamicImage::ImageRgb8(image::RgbImage::from_fn(64, 64, |x, _| image::Rgb([(x * 4) as u8, 30, 200])));
        let seen = std::cell::Cell::new(0);
        let out = model
            .redraw_at(picture, 128, 0.0, &|n| {
                seen.set(n);
                n < 12
            })
            .unwrap();
        assert!(out.stopped);
        assert_eq!(out.tokens, seen.get(), "progress saw every token");
        assert!((1..=12).contains(&out.tokens), "it stopped where progress said: {}", out.tokens);
    }
}
