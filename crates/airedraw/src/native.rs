//! The built-in engine (feature `native`): Unlimited-SVG run in this process by the pure-Rust
//! `unlimited-svg` crate, on an NVIDIA GPU (`native-cuda`) or the CPU, at the model card's
//! settings: one 2048 × 2048 view, no tiles, up to 30,000 new tokens.
//!
//! The model folder is a Hugging Face snapshot of `baidu/Unlimited-SVG` (`config.json`,
//! `tokenizer.json` and the safetensors weights), such as the one `hf download baidu/Unlimited-SVG`
//! leaves in the Hugging Face cache ([`find_model_dir`]).

use std::path::Path;
use std::sync::{Mutex, OnceLock};

use unlimited_svg::UnlimitedSvg;
pub use unlimited_svg::{Accel, find_model_dir};

use crate::{Error, Result};

/// The model loaded last, kept for the next redraw: loading it takes far longer than a small redraw.
static LOADED: OnceLock<Mutex<Option<UnlimitedSvg>>> = OnceLock::new();

/// Redraw `png` ([`crate::Prepared::png`]) with the model in `dir` on `accel`, loading it first
/// unless it is loaded already → the model's whole answer. `progress` is told the tokens written
/// so far and answers `false` to stop the model ([`Error::Cancelled`]). One redraw runs at a time;
/// the next waits for it.
pub fn redraw_with(dir: &Path, accel: Accel, png: &[u8], creativity: f64, progress: &dyn Fn(usize) -> bool) -> Result<String> {
    if !progress(0) {
        return Err(Error::Cancelled);
    }
    let image = image::load_from_memory(png).map_err(|e| Error::Image(e.to_string()))?;
    let slot = LOADED.get_or_init(|| Mutex::new(None));
    let mut held = slot.lock().map_err(|_| Error::Native("an earlier redraw stopped with an internal error".into()))?;
    if held.as_ref().is_none_or(|m| m.dir() != dir || m.accel() != accel) {
        // Free the old model before the new one takes its memory.
        *held = None;
        *held = Some(UnlimitedSvg::load(dir, accel).map_err(|e| Error::Native(format!("loading {}: {e:#}", dir.display())))?);
    }
    let model = held.as_ref().ok_or_else(|| Error::Native("the model isn't loaded".into()))?;
    let out = model.redraw(image, creativity, progress).map_err(|e| Error::Native(format!("{e:#}")))?;
    if out.stopped {
        return Err(Error::Cancelled);
    }
    Ok(out.text)
}
