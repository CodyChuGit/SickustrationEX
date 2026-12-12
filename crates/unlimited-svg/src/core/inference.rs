// Adapted from deepseek-ocr.rs (Apache-2.0); changed for SickustrationEX, see NOTICE.md.
use serde::{Deserialize, Serialize};

use crate::core::sampling::TokenSelectionParams;

/// Callback used to stream decoded token pieces.
pub type StreamCallback<'a> = Option<&'a dyn Fn(usize, &[i64])>;

/// Vision pre-processing knobs shared across OCR backends.
#[derive(Debug, Clone, Copy)]
pub struct VisionSettings {
    pub base_size: u32,
    pub image_size: u32,
    pub crop_mode: bool,
}

/// Decoding parameters that map directly onto generation options.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeParameters {
    pub max_new_tokens: usize,
    pub do_sample: bool,
    pub temperature: f64,
    pub top_p: Option<f64>,
    pub top_k: Option<usize>,
    pub repetition_penalty: f32,
    pub no_repeat_ngram_size: Option<usize>,
    pub seed: Option<u64>,
    pub use_cache: bool,
}

impl DecodeParameters {
    pub fn with_sampling_defaults(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            do_sample: false,
            temperature: 0.0,
            top_p: None,
            top_k: None,
            repetition_penalty: 1.0,
            no_repeat_ngram_size: None,
            seed: None,
            use_cache: true,
        }
    }
}

impl Default for DecodeParameters {
    fn default() -> Self {
        Self {
            max_new_tokens: 512,
            do_sample: false,
            temperature: 0.0,
            top_p: Some(1.0),
            top_k: None,
            repetition_penalty: 1.0,
            no_repeat_ngram_size: Some(20),
            seed: None,
            use_cache: true,
        }
    }
}

impl TokenSelectionParams for DecodeParameters {
    fn do_sample(&self) -> bool {
        self.do_sample
    }

    fn temperature(&self) -> f64 {
        self.temperature
    }

    fn top_p(&self) -> Option<f64> {
        self.top_p
    }

    fn top_k(&self) -> Option<usize> {
        self.top_k
    }

    fn repetition_penalty(&self) -> f32 {
        self.repetition_penalty
    }

    fn no_repeat_ngram_size(&self) -> Option<usize> {
        self.no_repeat_ngram_size
    }
}

/// Collected results from a decode call.
#[derive(Debug)]
pub struct DecodeOutcome {
    pub text: String,
    pub prompt_tokens: usize,
    pub response_tokens: usize,
    pub generated_tokens: Vec<i64>,
}

/// Normalise decoder output by stripping sentinel tokens and Windows line-endings.
pub fn normalize_text(s: &str) -> String {
    s.replace("\r\n", "\n").replace("<｜end▁of▁sentence｜>", "").trim().to_string()
}
