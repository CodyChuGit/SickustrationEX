//! Object › AI Redraw off the UI thread. The model takes from seconds to several
//! minutes to write a complex SVG, so the menu command runs it on a thread of its own ([`start`])
//! while editing goes on: the status bar shows it, and after the progress window's delay it shows
//! how many tokens of SVG the model has written, with Cancel (also Esc, `imageTrace.cancelRuns`)
//! and Continue in Background (`imageTrace.hideRuns`), which act on Image Trace runs as well. A new
//! redraw of the same object cancels the one before it.
//!
//! When the answer is in, it is handed to `imageTrace.aiRedraw` as its `svg`, so landing it is one
//! undo step like the command run at once. The control channel, MCP and scripts run the command
//! at once, and so does the web build, which has no thread to ask on ([`crate::trace_runs::available`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};

use craft::host::PickRequest;
use serde_json::{Value, json};
use vectorcraft_doc::NodeId;
use vectorcraft_doc::cancel::CancelToken;
use vectorcraft_engine::cmd::AiRedrawJob;

use crate::{VectorcraftApp, export_progress};

/// The command it runs.
pub const COMMAND: &str = "imageTrace.aiRedraw";
/// What the status bar and the progress window say.
const LABEL: &str = "Redrawing with AI";

type Done = (AiRedrawJob, Result<String, String>);

/// A redraw waiting for the model.
pub struct Running {
    pub(crate) started: f64,
    doc: u64,
    target: NodeId,
    token: CancelToken,
    superseded: bool,
    /// The characters of the answer received so far.
    received: Arc<AtomicU64>,
    pub hidden: bool,
    done: Receiver<Done>,
}

impl Running {
    fn shown(&self) -> bool {
        !self.hidden && !self.token.is_cancelled()
    }
}

/// The redraws running.
#[derive(Default)]
pub struct AiRedrawRuns {
    pub running: Vec<Running>,
}

/// Runs the model for a redraw of what `p` names (default: the selection) on a thread of its
/// own → `{background: true, status}`; where no thread can run it, the command at once.
pub fn start(app: &mut VectorcraftApp, p: Value) -> Result<Value, String> {
    if !crate::trace_runs::available(app) || cfg!(target_arch = "wasm32") {
        return app.run(COMMAND, p);
    }
    // Bad params and nothing to redraw fail here, before anything is asked.
    let job = app.session.prepare_ai_redraw(&p).map_err(|e| e.to_string())?;
    let (doc, target) = (job.doc(), job.target());
    for r in app.ai_redraw_runs.running.iter_mut().filter(|r| r.doc == doc && r.target == target) {
        r.token.cancel();
        r.superseded = true;
    }
    let (tx, done) = channel();
    let token = CancelToken::new();
    let stop = token.clone();
    let received = Arc::new(AtomicU64::new(0));
    let count = Arc::clone(&received);
    std::thread::Builder::new()
        .name("vectorcraft-ai-redraw".into())
        .spawn(move || {
            let answer = ask(&job, &|n| {
                count.store(n as u64, Ordering::Relaxed);
                !stop.is_cancelled()
            });
            // The app may have quit meanwhile: nothing to hand it to.
            let _ = tx.send((job, answer));
        })
        .map_err(|e| e.to_string())?;
    let started = export_progress::now(app);
    app.ai_redraw_runs.running.push(Running { started, doc, target, token, superseded: false, received, hidden: false, done });
    if let Some(ctx) = &app.ui_ctx {
        ctx.request_repaint();
    }
    let status = format!("{}…", crate::i18n::msg(LABEL));
    app.status(status.clone());
    Ok(json!({ "background": true, "status": status }))
}

#[cfg(not(target_arch = "wasm32"))]
fn ask(job: &AiRedrawJob, progress: &dyn Fn(usize) -> bool) -> Result<String, String> {
    vectorcraft_engine::guard::catch_panic(|| job.run(progress))
        .map_err(|msg| format!("internal error: {msg} (please report this bug)"))
        .and_then(|r| r.map_err(|e| e.to_string()))
}

#[cfg(target_arch = "wasm32")]
fn ask(_: &AiRedrawJob, _: &dyn Fn(usize) -> bool) -> Result<String, String> {
    Err("the web version can't run the model".into())
}

/// Lands the redraws whose answers are in (each frame), as [`crate::trace_runs::poll`] does.
pub fn poll(app: &mut VectorcraftApp) {
    if app.asking_dialog_open() || app.session.in_interaction() || (app.session.tool_busy() && app.session.pointer_held()) {
        return;
    }
    let mut i = 0;
    while let Some(r) = app.ai_redraw_runs.running.get(i) {
        let done = match r.done.try_recv() {
            Ok(done) => Some(done),
            Err(TryRecvError::Empty) => {
                i += 1;
                continue;
            }
            Err(TryRecvError::Disconnected) => None,
        };
        let r = app.ai_redraw_runs.running.remove(i);
        if app.ui.status == format!("{}…", crate::i18n::msg(LABEL)) {
            app.ui.status.clear();
        }
        finish(app, r, done);
    }
}

fn finish(app: &mut VectorcraftApp, r: Running, done: Option<Done>) {
    if r.token.is_cancelled() {
        if !r.superseded {
            app.status(vectorcraft_engine::EngineError::Cancelled.to_string());
        }
        return;
    }
    let (job, svg) = match done {
        Some((job, Ok(svg))) => (job, svg),
        Some((_, Err(e))) => return app.status(format!("AI Redraw failed: {e}")),
        None => return app.status("AI Redraw failed: internal error: its thread stopped (please report this bug)"),
    };
    let Some(i) = app.session.documents().iter().position(|st| st.uid == r.doc) else {
        return app.status("AI Redraw finished, but its document was closed");
    };
    app.session.set_active(i);
    match app.run(COMMAND, job.params_with(svg)) {
        Ok(v) => {
            let warnings = v["warnings"].as_array().map_or(0, Vec::len);
            app.status(if warnings == 0 {
                "Redrawn with AI".to_string()
            } else {
                format!("Redrawn with AI: {}", v["warnings"][0].as_str().unwrap_or(""))
            });
        }
        Err(e) => app.status(format!("AI Redraw failed: {e}")),
    }
}

/// Cancel: every redraw waiting stops and changes nothing → how many.
pub fn cancel_all(app: &mut VectorcraftApp) -> usize {
    let mut n = 0;
    for r in app.ai_redraw_runs.running.iter().filter(|r| !r.token.is_cancelled()) {
        r.token.cancel();
        n += 1;
    }
    n
}

/// Continue in Background → how many.
pub fn hide_all(app: &mut VectorcraftApp) -> usize {
    let mut n = 0;
    for r in app.ai_redraw_runs.running.iter_mut().filter(|r| r.shown()) {
        r.hidden = true;
        n += 1;
    }
    n
}

pub fn any_running(app: &VectorcraftApp) -> bool {
    app.ai_redraw_runs.running.iter().any(|r| !r.token.is_cancelled())
}

pub fn any_shown(app: &VectorcraftApp) -> bool {
    app.ai_redraw_runs.running.iter().any(Running::shown)
}

/// The progress window of the first redraw it shows.
pub(crate) fn shown(app: &VectorcraftApp) -> Option<export_progress::Shown> {
    let first = app.ai_redraw_runs.running.iter().find(|r| r.shown())?;
    let n = first.received.load(Ordering::Relaxed);
    let step = if n == 0 {
        tl!("Loading the model…").to_string()
    } else {
        crate::i18n::msg_n(n, "Writing the SVG ({n} so far)", "Writing the SVG ({n} so far)", &[])
    };
    Some(export_progress::Shown {
        title: format!("{}…", crate::i18n::msg(LABEL)),
        step,
        fraction: None,
        counts: None,
        queued: None,
        started: first.started,
        cancel: "imageTrace.cancelRuns",
        hide: Some("imageTrace.hideRuns"),
    })
}

/// File › AI Redraw a Picture… (also the Home screen's and the empty canvas's button): a picture
/// placed and redrawn in one step, for the user who starts from a file rather than a selection.
pub const REDRAW_PICTURE: &str = "ui.aiRedrawPicture";

/// The raster formats [`REDRAW_PICTURE`] offers: the model reads pixels, so vector and page
/// formats are left out.
const PICTURE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "gif", "bmp", "tif", "tiff"];

/// [`REDRAW_PICTURE`]: with a file (`path`, or `name` and `dataBase64`), place it embedded,
/// centred in the view of the active document (a new one sized to the picture when none is open),
/// select it and start its redraw ([`start`], with `keepImage` and `creativity` when given; with
/// `svg`, the command at once with that answer); without one, ask for the file first
/// (`{pending: "fileDialog"}`, or null when no file dialog can be shown).
pub fn redraw_picture(app: &mut VectorcraftApp, p: &Value) -> Result<Value, String> {
    let given = |k: &str| p.get(k).is_some_and(|v| !v.is_null());
    if !given("path") && !given("dataBase64") {
        let request = PickRequest::open("aiRedrawPicture").filter("Pictures", PICTURE_EXTENSIONS);
        return Ok(crate::file_asks::ask(app, request, crate::file_asks::Owner::Free, |app, picked| {
            let Some(file) = crate::file_asks::open_params(&picked) else { return Ok(Value::Null) };
            redraw_picture(app, &Value::Object(file))
        }));
    }
    let mut place = json!({ "link": false, "showImportOptions": false });
    for k in ["path", "name", "dataBase64"] {
        if let Some(v) = p.get(k).filter(|v| !v.is_null()) {
            place[k] = v.clone();
        }
    }
    let new_doc = app.session.active().is_none();
    if new_doc {
        app.run("file.new", json!({}))?;
    }
    let placed = crate::place::run(app, &place)?;
    let id = placed["ids"].as_array().and_then(|ids| ids.first()).and_then(Value::as_u64).ok_or("the picture could not be placed")?;
    // A new document takes the picture's size, so the redraw fills its artboard.
    if new_doc {
        app.run("select.set", json!({ "ids": [id] }))?;
        app.run("artboard.fitToArt", json!({}))?;
        let _ = app.run("view.fitArtboard", json!({}));
    }
    app.run("select.set", json!({ "ids": [id] }))?;
    // imageTrace.aiRedraw's own options go with it; an answer given as `svg` needs no model.
    let mut redraw = json!({ "id": id });
    for k in ["svg", "keepImage", "creativity"] {
        if let Some(v) = p.get(k).filter(|v| !v.is_null()) {
            redraw[k] = v.clone();
        }
    }
    if redraw.get("svg").is_some() { app.run(COMMAND, redraw) } else { start(app, redraw) }
}

/// The AI Redraw button the Control bar and the Properties panel show for a selected image or
/// Image Trace object: the primary button, with the wand icon, so the app's headline feature is
/// one click away. It runs [`COMMAND`] on the selection as the menu item does.
pub(crate) fn button(app: &mut VectorcraftApp, ui: &mut egui::Ui) {
    use craft::behavior::IconId;
    use craft::theme::Variant;
    use craft::ui::buttons::Button;
    use craft::ui::contract::{Props as _, Show as _};
    use craft::ui::primitives::IconSpec;
    let shown = Button::new(tl!("AI Redraw"))
        .variant(Variant::PRIMARY)
        .icon(IconSpec::svg(IconId::new("wand-sparkles")))
        .tooltip(tl!("Redraw the image as editable vector art with AI"))
        .show(ui);
    if shown.clicked() {
        crate::menus::invoke(app, COMMAND, json!({}));
    }
}

/// Whether the selection holds something AI Redraw can redraw: an image, or an Image Trace object
/// (its source image is redrawn). The menus, the task bar and the right-click menu offer AI Redraw
/// only then; the command itself still says why when it refuses.
pub(crate) fn has_target(app: &VectorcraftApp) -> bool {
    let Some(st) = app.session.active() else { return false };
    st.selection
        .objects
        .iter()
        .filter_map(|id| st.doc.node(*id))
        .any(|n| matches!(n.kind, vectorcraft_doc::NodeKind::Image(_)) || crate::panels::image_trace::is_trace(n))
}
