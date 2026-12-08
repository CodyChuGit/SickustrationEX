use super::*;

#[test]
fn a_wide_picture_is_centred_between_gray_bands() {
    let (w, h) = (400u32, 100u32);
    let rgba: Vec<u8> = std::iter::repeat_n([200u8, 10, 10, 255], (w * h) as usize).flatten().collect();
    let p = prepare_rgba(w, h, &rgba).unwrap();
    let img = image::load_from_memory(&p.png).unwrap().to_rgb8();
    assert_eq!((img.width(), img.height()), (CANVAS, CANVAS));
    let [x, y, cw, ch] = p.content;
    assert_eq!(x, 0.0, "a wide picture spans the canvas");
    assert!(y > 0.0 && ch < CANVAS as f64 && (cw / ch - 4.0).abs() < 0.01, "kept its aspect, banded top and bottom");
    // Above the picture is the pad gray, inside it the picture's colour.
    assert_eq!(img.get_pixel(CANVAS / 2, 1).0, [PAD_GRAY; 3]);
    assert!(img.get_pixel(CANVAS / 2, CANVAS / 2).0[0] > 150);
}

#[test]
fn transparent_pixels_turn_white_not_black() {
    let p = prepare_rgba(2, 2, &[0u8; 16]).unwrap();
    let img = image::load_from_memory(&p.png).unwrap().to_rgb8();
    assert!(img.get_pixel(CANVAS / 2, CANVAS / 2).0.iter().all(|c| *c > 250));
}

#[test]
fn the_svg_is_found_inside_chatter_and_nested_svgs_stay_inside() {
    let raw = "Sure!\n<svg viewBox=\"0 0 10 10\"><svg x=\"1\"><rect/></svg></svg>\ntrailing";
    let svg = extract_svg(raw).unwrap();
    assert!(svg.starts_with("<svg ") && svg.ends_with("</svg></svg>"));
    assert!(extract_svg("<svgfoo>").is_none());
    assert!(extract_svg("<svg viewBox=\"0 0 1 1\"><path d=\"M0 0").is_none(), "a cut-off answer has no SVG");
}

#[test]
fn a_canvas_frame_is_cut_to_the_picture() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2048 2048" width="2048" height="2048"><rect/></svg>"#;
    let (out, framing) = frame_svg(svg, (400, 100)).unwrap();
    assert_eq!(framing, Framing::Canvas);
    let [x, y, w, h] = svg_frame(&out).unwrap();
    assert_eq!((x, w), (0.0, 2048.0));
    assert!(y > 0.0 && h < 2048.0 && (w / h - 4.0).abs() < 0.01, "framed to the picture's band");
    assert!(out.contains("xmlns=\"http://www.w3.org/2000/svg\"") && out.ends_with("<rect/></svg>"), "the rest is kept");
}

#[test]
fn a_frame_in_the_pictures_proportions_is_kept_and_an_odd_one_is_only_fitted() {
    let svg = r#"<svg width="800px" height="200"><g/></svg>"#;
    let (out, framing) = frame_svg(svg, (400, 100)).unwrap();
    assert_eq!(framing, Framing::Picture);
    assert_eq!(svg_frame(&out), Some([0.0, 0.0, 800.0, 200.0]));
    let (_, odd) = frame_svg(r#"<svg viewBox="0 0 300 100"/>"#, (400, 100)).unwrap();
    assert_eq!(odd, Framing::Fitted);
    assert!(matches!(frame_svg("<svg><g/></svg>", (4, 1)), Err(Error::NoFrame)));
}

#[test]
fn stream_lines_give_their_text() {
    assert_eq!(sse_delta(r#"data: {"choices":[{"delta":{"content":"<svg"}}]}"#).as_deref(), Some("<svg"));
    assert_eq!(sse_delta("data: [DONE]"), None);
    assert_eq!(sse_delta(": keep-alive"), None);
    assert_eq!(sse_delta(r#"data: {"choices":[{"delta":{"role":"assistant"}}]}"#), None);
}

#[test]
fn base64_matches_the_standard_alphabet() {
    assert_eq!(base64(b"Man"), "TWFu");
    assert_eq!(base64(b"Ma"), "TWE=");
    assert_eq!(base64(b"M"), "TQ==");
}

#[test]
fn the_endpoint_is_added_once() {
    let s = |url: &str| Server { url: url.into(), ..Server::default() }.endpoint();
    assert_eq!(s("http://gpu:10000/v1/"), "http://gpu:10000/v1/chat/completions");
    assert_eq!(s("http://gpu:10000/v1/chat/completions"), "http://gpu:10000/v1/chat/completions");
}

/// A stand-in model server on a free local port that streams `chunks` as chat-completion deltas
/// and hands back the request it read.
#[cfg(feature = "net")]
fn fake_server(chunks: &'static [&'static str]) -> (String, std::thread::JoinHandle<String>) {
    use std::io::{BufRead as _, BufReader, Read as _, Write as _};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut head = String::new();
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                length = v.trim().parse().unwrap();
            }
            head.push_str(&line);
            if line == "\r\n" {
                break;
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).unwrap();
        let mut out = stream;
        out.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n").unwrap();
        for c in chunks {
            let delta = serde_json::json!({"choices": [{"delta": {"content": c}}]});
            out.write_all(format!("data: {delta}\n\n").as_bytes()).unwrap();
        }
        out.write_all(b"data: [DONE]\n\n").unwrap();
        head + &String::from_utf8(body).unwrap()
    });
    (url, handle)
}

#[cfg(feature = "net")]
#[test]
fn the_streamed_answer_is_put_together_and_the_request_carries_the_image_and_prompt() {
    let (url, server) = fake_server(&["<svg viewBox=\"0 0 2048 2048\">", "<rect/>", "</svg>"]);
    let p = prepare_rgba(1, 1, &[1, 2, 3, 255]).unwrap();
    let got = std::cell::Cell::new(0);
    let raw = ask(&Server { url, ..Server::default() }, &p.png, &|n| {
        got.set(n);
        true
    })
    .unwrap();
    assert_eq!(extract_svg(&raw), Some("<svg viewBox=\"0 0 2048 2048\"><rect/></svg>"));
    assert_eq!(got.get(), raw.len(), "progress counted every character");
    let request = server.join().unwrap();
    assert!(request.starts_with("POST /v1/chat/completions"), "{request}");
    assert!(request.contains("data:image/png;base64,") && request.contains(PROMPT) && request.contains("\"stream\":true"));
}

#[cfg(feature = "net")]
#[test]
fn a_cancel_stops_the_answer() {
    let (url, _server) = fake_server(&["<svg>", "<g/>", "</svg>"]);
    let p = prepare_rgba(1, 1, &[1, 2, 3, 255]).unwrap();
    assert!(matches!(ask(&Server { url, ..Server::default() }, &p.png, &|n| n == 0), Err(Error::Cancelled)));
}
