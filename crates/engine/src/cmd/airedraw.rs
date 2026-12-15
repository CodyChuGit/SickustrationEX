//! Object › Image Trace › AI Redraw: an image redrawn as editable vector art by an image-to-SVG
//! model ([`vectorcraft_airedraw`]: Baidu's Unlimited-SVG, run in this process in Rust).
//!
//! Where Image Trace follows the image's colour edges, the model *redraws* it: it writes the SVG a
//! designer might have drawn, with real shapes, strokes, gradients and text, which then lands in
//! the document as one group of ordinary editable objects, lined up with the image.
//!
//! The command runs the model itself and waits (the control channel, MCP and scripts), or takes
//! the model's answer as `svg`: the app runs it on a thread of its own ([`AiRedrawJob`]) so editing
//! goes on, then hands the answer in. With `svg`, the model does not run, so the command also works
//! on the web, in builds without the model, and in tests.

#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use craft_geom::{Affine, Rect};
use serde_json::{Value, json};
use vectorcraft_airedraw as ai;
use vectorcraft_doc::NodeId;

use super::{CommandSpec, EngineError, Result, Session, bad, cmd, has_doc, str_param, switch_or};

const AI_REDRAW: &str = "imageTrace.aiRedraw";

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "imageTrace.aiRedraw",
        "AI Redraw",
        ["Object", "Image Trace"],
        None,
        "{id?: image or Image Trace group (default: selection), svg?: text (the model's answer or any SVG; the model does not run: the app passes the answer it got on a thread of its own), keepImage?: false (true: the redraw is placed above the image, which stays; false: it takes the image's place), creativity?: 0-1 sampling temperature (default: Preferences › AI Redraw › Creativity; 0 for logos, diagrams and charts, about 0.6 for photos)} redraw the image as editable vector art with the image-to-SVG model (Unlimited-SVG, run in this process on an NVIDIA GPU or the CPU, from Preferences › AI Redraw › Model Folder or the Hugging Face cache): its SVG lands as one group named AI Redraw, clipped to the image's box and lined up with it, in one undo step. Without svg the command waits for the model (minutes for complex art) → {id, framing: \"canvas\" (the model drew on its padded square canvas, cut to the image's part) | \"picture\" (in the image's proportions) | \"fitted\" (neither: fitted into the image's box, aspect kept), characters (the length of the SVG), warnings}",
        has_doc,
        ai_redraw
    )]
}

/// The creativity `p` sets, else the preferences'.
fn creativity(s: &Session, p: &Value) -> Result<f64> {
    match p.get("creativity") {
        None => Ok(s.prefs.ai_redraw_creativity.clamp(0.0, 1.0)),
        Some(v) => v.as_f64().filter(|c| (0.0..=1.0).contains(c)).ok_or_else(|| bad(AI_REDRAW, "creativity must be a number from 0 to 1")),
    }
}

/// The model folder: the preferences', else the Hugging Face cache's.
#[cfg(all(feature = "ai-native", not(target_arch = "wasm32")))]
fn model_dir(s: &Session) -> Result<std::path::PathBuf> {
    let folder = &s.prefs.ai_redraw_model_folder;
    ai::native::find_model_dir(folder).ok_or_else(|| {
        bad(
            AI_REDRAW,
            if folder.trim().is_empty() {
                "no Unlimited-SVG model in the Hugging Face cache: download it (hf download baidu/Unlimited-SVG) or set Preferences › AI Redraw › Model Folder".to_string()
            } else {
                format!("`{}` holds no Unlimited-SVG model (config.json, tokenizer.json and one .safetensors file)", folder.trim())
            },
        )
    })
}

#[cfg(not(all(feature = "ai-native", not(target_arch = "wasm32"))))]
fn model_dir(_: &Session) -> Result<std::path::PathBuf> {
    Err(bad(
        AI_REDRAW,
        "this build doesn't include the AI Redraw model (build with the ai-native or ai-native-cuda feature); pass the model's answer as svg",
    ))
}

/// An AI Redraw made ready to run the model without the session, on any thread: the image's
/// bytes, the model folder and the creativity ([`Session::prepare_ai_redraw`]).
pub struct AiRedrawJob {
    doc: u64,
    target: NodeId,
    /// Read only by [`AiRedrawJob::run`], which the web build doesn't have.
    #[cfg(not(target_arch = "wasm32"))]
    bytes: Arc<Vec<u8>>,
    #[cfg_attr(not(feature = "ai-native"), allow(dead_code))]
    model: std::path::PathBuf,
    #[cfg_attr(not(feature = "ai-native"), allow(dead_code))]
    creativity: f64,
    params: Value,
}

impl AiRedrawJob {
    /// The object it redraws.
    pub fn target(&self) -> NodeId {
        self.target
    }

    /// The document it redraws in ([`crate::DocState::uid`]).
    pub fn doc(&self) -> u64 {
        self.doc
    }

    /// Run the model → the SVG of its answer. `progress` is told the tokens written so far and
    /// answers `false` to cancel ([`EngineError::Cancelled`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run(&self, progress: &dyn Fn(usize) -> bool) -> Result<String> {
        let prepared = ai::prepare(&self.bytes).map_err(|e| bad(AI_REDRAW, e.to_string()))?;
        #[cfg(feature = "ai-native")]
        let raw = ai::native::redraw_with(&self.model, ai::native::Accel::best(), &prepared.png, self.creativity, progress);
        #[cfg(not(feature = "ai-native"))]
        let raw: ai::Result<String> = {
            let _ = (prepared, progress);
            Err(ai::Error::Native("this build doesn't include the model".into()))
        };
        let raw = raw.map_err(|e| match e {
            ai::Error::Cancelled => EngineError::Cancelled,
            e => bad(AI_REDRAW, e.to_string()),
        })?;
        ai::extract_svg(&raw).map(str::to_string).ok_or_else(|| bad(AI_REDRAW, ai::Error::NoSvg.to_string()))
    }

    /// The command's params that place `svg`, the answer [`AiRedrawJob::run`] got, on the same object.
    pub fn params_with(&self, svg: String) -> Value {
        let mut p = self.params.clone();
        p["id"] = json!(self.target.0);
        p["svg"] = json!(svg);
        p
    }
}

impl Session {
    /// What `imageTrace.aiRedraw` with `p` redraws, ready to run the model off this thread; bad
    /// params, nothing to redraw and a missing model fail here.
    pub fn prepare_ai_redraw(&self, p: &Value) -> Result<AiRedrawJob> {
        let (target, image) = super::buildcmds::target_image(self, AI_REDRAW, p)?;
        refuse_distorted(self, target)?;
        let creativity = creativity(self, p)?;
        let model = model_dir(self)?;
        let st = self.doc()?;
        let blob = st.doc.images.get(&image.key).ok_or_else(|| EngineError::Other(format!("image data `{}` is missing", image.key)))?;
        let params = if p.is_object() { p.clone() } else { json!({}) };
        // The web build checks the image is there but never runs the model on it.
        #[cfg(target_arch = "wasm32")]
        let _ = blob;
        Ok(AiRedrawJob {
            doc: st.uid,
            target,
            #[cfg(not(target_arch = "wasm32"))]
            bytes: Arc::clone(&blob.bytes),
            model,
            creativity,
            params,
        })
    }
}

/// The redraw is lined up by the image's transform, which a distortion overrides.
fn refuse_distorted(s: &Session, target: NodeId) -> Result<()> {
    let n = s.doc()?.doc.node(target);
    let distorted = n.is_some_and(|n| {
        n.is_distorted_image()
            || (super::buildcmds::is_trace_group(n) && n.children().and_then(|c| c.first()).is_some_and(|i| i.is_distorted_image()))
    });
    if distorted { Err(super::xform::distorted_image_error(AI_REDRAW, target)) } else { Ok(()) }
}

/// The map from the SVG's frame `natural` onto a `w × h` pixel box: exact when the frame has the
/// picture's proportions, else fitted, aspect kept, and centred.
fn frame_to_pixels(natural: Rect, (w, h): (u32, u32), exact: bool) -> Affine {
    let (w, h) = (f64::from(w.max(1)), f64::from(h.max(1)));
    let (nw, nh) = (natural.width().max(1e-9), natural.height().max(1e-9));
    let to_origin = Affine::translate(-natural.origin().to_vec2());
    if exact {
        return Affine::scale_non_uniform(w / nw, h / nh) * to_origin;
    }
    let k = (w / nw).min(h / nh);
    Affine::translate(((w - nw * k) / 2.0, (h - nh * k) / 2.0)) * Affine::scale(k) * to_origin
}

fn ai_redraw(s: &mut Session, p: &Value) -> Result<Value> {
    let keep = switch_or(p, "keepImage", false, AI_REDRAW)?;
    let (target, image) = super::buildcmds::target_image(s, AI_REDRAW, p)?;
    refuse_distorted(s, target)?;
    let answer = match str_param(p, "svg") {
        Some(svg) => svg.to_string(),
        None => ask_now(s, p)?,
    };
    let svg = ai::extract_svg(&answer).ok_or_else(|| bad(AI_REDRAW, ai::Error::NoSvg.to_string()))?;
    let size = (image.width, image.height);
    let (framed, framing) = ai::frame_svg(svg, size).map_err(|e| bad(AI_REDRAW, e.to_string()))?;
    let characters = svg.chars().count();
    let mut warnings: Vec<String> = vec![];
    if framing == ai::Framing::Fitted {
        warnings.push("the model's SVG has neither the image's proportions nor its square canvas: it was fitted into the image's box".into());
    }
    let id = s.edit("AI Redraw", |d, sel| {
        let (art, natural, read) = super::place::svg_art(d, &framed, AI_REDRAW)?;
        warnings.extend(read);
        let xf = image.xf * frame_to_pixels(natural, size, framing != ai::Framing::Fitted);
        let mut art = super::place::transformed(art, xf);
        art.name = Some("AI Redraw".into());
        let id = art.id;
        let (parent, index, _) = d.position(target).ok_or(EngineError::NoNode(target))?;
        if keep {
            d.insert(parent, index + 1, art)?;
        } else {
            d.remove(target)?;
            d.insert(parent, index, art)?;
        }
        sel.set([id]);
        Ok(id)
    })?;
    let framing = match framing {
        ai::Framing::Canvas => "canvas",
        ai::Framing::Picture => "picture",
        ai::Framing::Fitted => "fitted",
    };
    Ok(json!({ "id": id.0, "framing": framing, "characters": characters, "warnings": warnings }))
}

/// Run the model now and wait for its answer; a script's redraw stops when the script is asked to stop.
#[cfg(not(target_arch = "wasm32"))]
fn ask_now(s: &Session, p: &Value) -> Result<String> {
    let job = s.prepare_ai_redraw(p)?;
    let stop = s.script_in_run.then(|| s.script_interrupt());
    job.run(&|_| stop.as_ref().is_none_or(|i| !i.is_set()))
}

#[cfg(target_arch = "wasm32")]
fn ask_now(_: &Session, _: &Value) -> Result<String> {
    Err(bad(AI_REDRAW, "the web version can't run the model: pass the model's answer as svg"))
}

#[cfg(test)]
mod tests;
