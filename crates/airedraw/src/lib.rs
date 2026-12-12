//! AI Redraw: an image redrawn as structured, editable SVG by an image-to-SVG model.
//!
//! The model is Baidu's [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT), a 3B
//! mixture-of-experts vision-language model that reads a 2048 × 2048 picture and writes the SVG
//! source that draws it. It runs in this process, in Rust, on the `unlimited-svg` crate (feature
//! `native`): on an NVIDIA GPU with `native-cuda`, whose CUDA kernels are the only code that is not
//! Rust, else on the CPU. No Python, no server (see `docs/ai-redraw.md`).
//!
//! The steps, each usable on its own:
//!
//! 1. [`prepare`]: the image decoded, flattened onto white and centred on the model's gray
//!    2048 × 2048 canvas, as a PNG, with where on the canvas the picture landed ([`Prepared`]).
//! 2. `native::redraw_with` (feature `native`): the model run on that canvas, with progress and
//!    Cancel.
//! 3. [`extract_svg`]: the `<svg>…</svg>` element out of the model's raw answer.
//! 4. [`frame_svg`]: the SVG's frame (`viewBox`, `width`, `height`) set to the part of the canvas the
//!    picture filled, so that placing the SVG into the image's box lines its art up with the image.
#![doc(test(attr(forbid(unsafe_code))))]
#![forbid(unsafe_code)]

use std::io::Cursor;

/// The side of the square canvas the model reads, in pixels.
pub const CANVAS: u32 = 2048;
/// The gray the model's canvas is padded with around a picture that is not square.
pub const PAD_GRAY: u8 = 127;

/// What can go wrong.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("the image can't be read: {0}")]
    Image(String),
    #[error("the model's answer holds no complete <svg> element (it may have been cut off at the token limit)")]
    NoSvg,
    #[error("the SVG has no size: it needs a viewBox or a width and height")]
    NoFrame,
    #[error("cancelled")]
    Cancelled,
    #[error("built-in AI Redraw engine: {0}")]
    Native(String),
}

pub type Result<T> = std::result::Result<T, Error>;

/// A box `[x, y, width, height]`.
pub type Frame = [f64; 4];

/// An image made ready for the model.
#[derive(Clone, Debug)]
pub struct Prepared {
    /// The PNG the model reads: [`CANVAS`] pixels square.
    pub png: Vec<u8>,
    /// Where on the canvas the picture is, in canvas pixels.
    pub content: Frame,
    /// The size of the picture as decoded, in pixels.
    pub size: (u32, u32),
}

/// Where a `w × h` picture lands when scaled to fit the canvas, aspect kept, and centred: the
/// rounding of PIL's `ImageOps.pad`, which the model was trained with.
pub fn content_box(w: u32, h: u32) -> (u32, u32, u32, u32) {
    let (w, h) = (w.max(1) as f64, h.max(1) as f64);
    let side = CANVAS as f64;
    let (nw, nh) = if w / h > 1.0 { (side, (h / w * side).round().max(1.0)) } else { ((w / h * side).round().max(1.0), side) };
    let (nw, nh) = (nw as u32, nh as u32);
    let x = ((CANVAS - nw) as f64 * 0.5).round() as u32;
    let y = ((CANVAS - nh) as f64 * 0.5).round() as u32;
    (x, y, nw, nh)
}

/// The image in `bytes` (any format VectorCraft's Image Trace reads) as the model reads it:
/// transparent pixels composited onto white, scaled to fit the canvas, centred on [`PAD_GRAY`].
pub fn prepare(bytes: &[u8]) -> Result<Prepared> {
    let raster = vectorcraft_trace::Raster::decode_to_fit(bytes).map_err(|e| Error::Image(e.to_string()))?;
    prepare_rgba(raster.width, raster.height, &raster.rgba)
}

/// [`prepare`] for `w × h` straight-alpha RGBA8 pixels.
pub fn prepare_rgba(w: u32, h: u32, rgba: &[u8]) -> Result<Prepared> {
    if w == 0 || h == 0 || rgba.len() < (w as usize) * (h as usize) * 4 {
        return Err(Error::Image("the image has no pixels".into()));
    }
    // Onto white, so transparent pixels do not turn black.
    let rgb: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .take((w as usize) * (h as usize))
        .flat_map(|p| {
            let a = u32::from(p[3]);
            let over = |c: u8| ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8;
            [over(p[0]), over(p[1]), over(p[2])]
        })
        .collect();
    let src = image::RgbImage::from_raw(w, h, rgb).ok_or_else(|| Error::Image("the image has no pixels".into()))?;
    let (x, y, nw, nh) = content_box(w, h);
    let scaled = image::imageops::resize(&src, nw, nh, image::imageops::FilterType::CatmullRom);
    let mut canvas = image::RgbImage::from_pixel(CANVAS, CANVAS, image::Rgb([PAD_GRAY; 3]));
    image::imageops::replace(&mut canvas, &scaled, i64::from(x), i64::from(y));
    let mut png = Vec::new();
    canvas.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png).map_err(|e| Error::Image(e.to_string()))?;
    Ok(Prepared { png, content: [x as f64, y as f64, nw as f64, nh as f64], size: (w, h) })
}

/// The `<svg …>…</svg>` element in the model's raw answer: from the first `<svg` tag to the last
/// `</svg>`, so nested `<svg>` elements stay inside it.
pub fn extract_svg(raw: &str) -> Option<&str> {
    let start = find_tag(raw, "<svg")?;
    let end = raw[start..].rfind("</svg>")? + start + "</svg>".len();
    // The element must open before it closes.
    (end > start + 4).then(|| &raw[start..end])
}

/// Where `<name` starts as a tag (followed by a space, `>` or `/`), not as the start of a longer name.
fn find_tag(s: &str, name: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(i) = s[from..].find(name).map(|i| i + from) {
        let next = s[i + name.len()..].chars().next();
        if matches!(next, Some(c) if c.is_whitespace() || c == '>' || c == '/') {
            return Some(i);
        }
        from = i + name.len();
    }
    None
}

/// The root `<svg …>` start tag of `svg`: its byte range and its attributes in order.
struct RootTag {
    range: std::ops::Range<usize>,
    attrs: Vec<(String, String)>,
    self_closing: bool,
}

fn root_tag(svg: &str) -> Option<RootTag> {
    let start = find_tag(svg, "<svg")?;
    let bytes = svg.as_bytes();
    let mut i = start + 4;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        match (quote, bytes[i]) {
            (Some(q), b) if b == q => quote = None,
            (None, b'"' | b'\'') => quote = Some(bytes[i]),
            (None, b'>') => break,
            _ => {}
        }
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let inner = svg[start + 4..i].trim_end();
    let self_closing = inner.ends_with('/');
    let inner = inner.trim_end_matches('/');
    Some(RootTag { range: start..i + 1, attrs: attributes(inner), self_closing })
}

/// `name="value"` pairs of a start tag's inside.
fn attributes(s: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut rest = s.trim_start();
    while !rest.is_empty() {
        let Some(eq) = rest.find('=') else { break };
        let name = rest[..eq].trim().to_string();
        let after = rest[eq + 1..].trim_start();
        let Some(q) = after.chars().next().filter(|c| *c == '"' || *c == '\'') else { break };
        let Some(close) = after[1..].find(q) else { break };
        out.push((name, after[1..1 + close].to_string()));
        rest = after[close + 2..].trim_start();
    }
    out
}

fn numbers(s: &str) -> Vec<f64> {
    s.split(|c: char| c.is_whitespace() || c == ',').filter(|t| !t.is_empty()).filter_map(|t| t.parse().ok()).collect()
}

/// A length attribute in user units: a plain number or one in `px`. Percentages and other units
/// can't frame the art and read as missing.
fn length(s: &str) -> Option<f64> {
    let t = s.trim();
    let t = t.strip_suffix("px").unwrap_or(t);
    t.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0)
}

/// The SVG's own frame: its `viewBox`, else `0 0 width height`.
pub fn svg_frame(svg: &str) -> Option<Frame> {
    let tag = root_tag(svg)?;
    let get = |n: &str| tag.attrs.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str());
    if let Some([x, y, w, h]) = get("viewBox").map(numbers).and_then(|v| <[f64; 4]>::try_from(v).ok())
        && w > 0.0
        && h > 0.0
        && [x, y, w, h].iter().all(|v| v.is_finite())
    {
        return Some([x, y, w, h]);
    }
    Some([0.0, 0.0, length(get("width")?)?, length(get("height")?)?])
}

/// How [`frame_svg`] read the model's frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Framing {
    /// The SVG is drawn on the model's square canvas: its frame is cut to where the picture was.
    Canvas,
    /// The SVG is drawn in the picture's own proportions: its frame is kept.
    Picture,
    /// Neither: the frame is kept, and the art is fitted into the image's box as it is.
    Fitted,
}

/// `svg` with its frame set to the picture's part of the model's canvas, for a `size` picture
/// ([`Prepared::size`]): the model draws on the padded square canvas, so on a picture that isn't
/// square its art sits within gray bands. Its `viewBox`, `width` and `height` are replaced, and
/// every other attribute is kept.
pub fn frame_svg(svg: &str, size: (u32, u32)) -> Result<(String, Framing)> {
    let tag = root_tag(svg).ok_or(Error::NoSvg)?;
    let [fx, fy, fw, fh] = svg_frame(svg).ok_or(Error::NoFrame)?;
    let aspect = size.0.max(1) as f64 / size.1.max(1) as f64;
    let close = |a: f64, b: f64| (a / b - 1.0).abs() < 0.02;
    let (frame, framing) = if close(fw / fh, aspect) {
        ([fx, fy, fw, fh], Framing::Picture)
    } else if close(fw / fh, 1.0) {
        let (x, y, w, h) = content_box(size.0, size.1);
        let (sx, sy) = (fw / CANVAS as f64, fh / CANVAS as f64);
        ([fx + x as f64 * sx, fy + y as f64 * sy, w as f64 * sx, h as f64 * sy], Framing::Canvas)
    } else {
        ([fx, fy, fw, fh], Framing::Fitted)
    };
    let fmt = |v: f64| {
        let s = format!("{:.4}", v);
        let s = s.trim_end_matches('0').trim_end_matches('.');
        if s.is_empty() || s == "-0" { "0".to_string() } else { s.to_string() }
    };
    let mut open = String::from("<svg");
    for (k, v) in tag.attrs.iter().filter(|(k, _)| !matches!(k.as_str(), "viewBox" | "width" | "height")) {
        open.push_str(&format!(" {k}=\"{v}\""));
    }
    open.push_str(&format!(
        " viewBox=\"{} {} {} {}\" width=\"{}\" height=\"{}\"",
        fmt(frame[0]),
        fmt(frame[1]),
        fmt(frame[2]),
        fmt(frame[3]),
        fmt(frame[2]),
        fmt(frame[3])
    ));
    open.push_str(if tag.self_closing { "/>" } else { ">" });
    let mut out = String::with_capacity(svg.len() + 64);
    out.push_str(&svg[..tag.range.start]);
    out.push_str(&open);
    out.push_str(&svg[tag.range.end..]);
    Ok((out, framing))
}

/// Base64 (standard alphabet, padded), for placing an SVG as a data URL.
pub fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
        let ch = |i: u32| char::from(T[((n >> i) & 63) as usize]);
        out.push(ch(18));
        out.push(ch(12));
        out.push(if c.len() > 1 { ch(6) } else { '=' });
        out.push(if c.len() > 2 { ch(0) } else { '=' });
    }
    out
}

#[cfg(feature = "native")]
pub mod native;

#[cfg(test)]
mod tests;
