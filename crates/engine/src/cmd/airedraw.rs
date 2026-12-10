//! Object › Image Trace › AI Redraw: an image redrawn as editable vector art by an image-to-SVG
//! model ([`vectorcraft_airedraw`], Baidu's Unlimited-SVG served over an OpenAI-compatible API).
//!
//! Where Image Trace follows the image's colour edges, the model *redraws* it: it writes the SVG a
//! designer might have drawn, with real shapes, strokes, gradients and text, which then lands in
//! the document as one group of ordinary editable objects, lined up with the image.
//!
//! The command asks the server itself and waits (the control channel, MCP and scripts), or takes
//! the model's answer as `svg`: the app asks on a thread of its own ([`AiRedrawJob`]) so editing
//! goes on, then hands the answer in. With `svg`, nothing is asked, so the command also works on
//! the web and in tests.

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
        "{id?: image or Image Trace group (default: selection), svg?: text (the model's answer or any SVG; skips the server: the app passes the answer it asked for on a thread of its own), keepImage?: false (true: the redraw is placed above the image, which stays; false: it takes the image's place), engine?: \"server\" (ask the model server) | \"builtIn\" (run the model in this process, in a build with the ai-native features, from Preferences › AI Redraw › Model Folder or the Hugging Face cache; default: Preferences › AI Redraw › Engine), server?: the OpenAI-compatible API up to /v1 (default: Preferences › AI Redraw › Model Server), model?: served model name (default: Model Name), creativity?: 0-1 sampling temperature (default: Creativity; 0 for logos, diagrams and charts, about 0.6 for photos)} redraw the image as editable vector art with the image-to-SVG model (Unlimited-SVG): its SVG lands as one group named AI Redraw, clipped to the image's box and lined up with it, in one undo step. The server's bearer token, if it needs one, is read from the VECTORCRAFT_AI_REDRAW_KEY environment variable, never from params. Without svg the command waits for the model (minutes for complex art) → {id, framing: \"canvas\" (the model drew on its padded square canvas, cut to the image's part) | \"picture\" (in the image's proportions) | \"fitted\" (neither: fitted into the image's box, aspect kept), characters (the length of the SVG), warnings}",
        has_doc,
        ai_redraw
    )]
}

/// Where the model runs for one redraw.
enum Engine {
    Server(ai::Server),
    /// In this process, from the model folder, at a creativity.
    #[cfg_attr(not(feature = "ai-native"), allow(dead_code))]
    BuiltIn(std::path::PathBuf, f64),
}

/// The engine `p` names, else the preferences': a model server, or the built-in engine with the
/// model it finds.
fn engine(s: &Session, p: &Value) -> Result<Engine> {
    let creativity = match p.get("creativity") {
        None => s.prefs.ai_redraw_creativity,
        Some(v) => v.as_f64().filter(|c| (0.0..=1.0).contains(c)).ok_or_else(|| bad(AI_REDRAW, "creativity must be a number from 0 to 1"))?,
    };
    match str_param(p, "engine").unwrap_or(&s.prefs.ai_redraw_engine) {
        "server" => server(s, p, creativity).map(Engine::Server),
        "builtIn" => built_in(s, creativity),
        other => Err(bad(AI_REDRAW, format!("engine must be \"server\" or \"builtIn\", not `{other}`"))),
    }
}

#[cfg(all(feature = "ai-native", not(target_arch = "wasm32")))]
fn built_in(s: &Session, creativity: f64) -> Result<Engine> {
    let folder = &s.prefs.ai_redraw_model_folder;
    let dir = ai::native::find_model_dir(folder).ok_or_else(|| {
        bad(
            AI_REDRAW,
            if folder.trim().is_empty() {
                "the built-in engine found no Unlimited-SVG model in the Hugging Face cache: download it (hf download baidu/Unlimited-SVG) or set Preferences › AI Redraw › Model Folder".to_string()
            } else {
                format!("`{}` holds no Unlimited-SVG model (config.json, tokenizer.json and one .safetensors file)", folder.trim())
            },
        )
    })?;
    Ok(Engine::BuiltIn(dir, creativity))
}

#[cfg(not(all(feature = "ai-native", not(target_arch = "wasm32"))))]
fn built_in(_: &Session, _: f64) -> Result<Engine> {
    Err(bad(
        AI_REDRAW,
        "this build has no built-in AI Redraw engine (build with the ai-native, ai-native-cuda or ai-native-metal feature): use engine \"server\"",
    ))
}

/// The model server `p` names, else the preferences'.
fn server(s: &Session, p: &Value, creativity: f64) -> Result<ai::Server> {
    let url = str_param(p, "server").unwrap_or(&s.prefs.ai_redraw_server).trim().to_string();
    if url.is_empty() {
        return Err(bad(AI_REDRAW, "no model server: set Preferences › AI Redraw › Model Server"));
    }
    let model = str_param(p, "model").unwrap_or(&s.prefs.ai_redraw_model).trim().to_string();
    let api_key = std::env::var("VECTORCRAFT_AI_REDRAW_KEY").ok().filter(|k| !k.trim().is_empty());
    Ok(ai::Server { url, model, creativity: creativity.clamp(0.0, 1.0), api_key })
}

/// An AI Redraw made ready to ask the model server without the session, on any thread: the
/// image's bytes, its size and the server ([`Session::prepare_ai_redraw`]).
pub struct AiRedrawJob {
    doc: u64,
    target: NodeId,
    bytes: Arc<Vec<u8>>,
    engine: Engine,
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

    /// Ask the model → the SVG of its answer. `progress` is told how far the answer has got
    /// (characters from a server, tokens from the built-in engine) and answers `false` to cancel
    /// ([`EngineError::Cancelled`]).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run(&self, progress: &dyn Fn(usize) -> bool) -> Result<String> {
        let prepared = ai::prepare(&self.bytes).map_err(|e| bad(AI_REDRAW, e.to_string()))?;
        let raw = match &self.engine {
            Engine::Server(server) => ai::ask(server, &prepared.png, progress),
            #[cfg(feature = "ai-native")]
            Engine::BuiltIn(dir, creativity) => ai::native::redraw_with(dir, ai::native::Accel::best(), &prepared.png, *creativity, progress),
            #[cfg(not(feature = "ai-native"))]
            Engine::BuiltIn(..) => Err(ai::Error::Native("this build has no built-in engine".into())),
        }
        .map_err(|e| match e {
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
    /// What `imageTrace.aiRedraw` with `p` redraws, ready to ask the server off this thread; bad
    /// params and nothing to redraw fail here.
    pub fn prepare_ai_redraw(&self, p: &Value) -> Result<AiRedrawJob> {
        let (target, image) = super::buildcmds::target_image(self, AI_REDRAW, p)?;
        refuse_distorted(self, target)?;
        let engine = engine(self, p)?;
        let st = self.doc()?;
        let blob = st.doc.images.get(&image.key).ok_or_else(|| EngineError::Other(format!("image data `{}` is missing", image.key)))?;
        let params = if p.is_object() { p.clone() } else { json!({}) };
        Ok(AiRedrawJob { doc: st.uid, target, bytes: Arc::clone(&blob.bytes), engine, params })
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

/// Ask the server now and wait for its answer; a script's redraw stops when the script is asked to stop.
#[cfg(not(target_arch = "wasm32"))]
fn ask_now(s: &Session, p: &Value) -> Result<String> {
    let job = s.prepare_ai_redraw(p)?;
    let stop = s.script_in_run.then(|| s.script_interrupt());
    job.run(&|_| stop.as_ref().is_none_or(|i| !i.is_set()))
}

#[cfg(target_arch = "wasm32")]
fn ask_now(_: &Session, _: &Value) -> Result<String> {
    Err(bad(AI_REDRAW, "the web version can't reach a model server: pass the model's answer as svg"))
}

#[cfg(test)]
mod tests;
