use serde_json::json;

use crate::Session;
use vectorcraft_doc::NodeId;

/// A session with a 200 × 100 px red image placed with its corner at (100, 100), selected → its id.
fn with_image() -> (Session, NodeId) {
    let mut s = Session::new();
    s.execute("file.new", &json!({"width": 800, "height": 800})).unwrap();
    let img = image::RgbImage::from_pixel(200, 100, image::Rgb([220, 20, 20]));
    let mut png = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
    let placed =
        s.execute("file.place", &json!({"name": "red.png", "dataBase64": vectorcraft_airedraw::base64(&png), "rect": [100, 100, 200, 100]})).unwrap();
    let id = NodeId(placed["ids"][0].as_u64().unwrap());
    s.execute("select.set", &json!({"ids": [id.0]})).unwrap();
    (s, id)
}

fn bounds(s: &Session, id: NodeId) -> craft_geom::Rect {
    s.doc().unwrap().doc.node(id).and_then(|n| n.geometric_bounds()).unwrap()
}

/// The model draws on its padded square canvas: the gray bands are cut away, and the art inside
/// the picture's band lands on the image.
#[test]
fn a_canvas_answer_lines_up_with_the_image_and_takes_its_place() {
    let (mut s, image) = with_image();
    let before = bounds(&s, image);
    // The 2:1 picture fills the canvas's middle band, rows 512 to 1536: a rectangle over the
    // band's right half.
    let answer = "Here you go:\n<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 2048 2048\">\
        <rect x=\"0\" y=\"0\" width=\"2048\" height=\"2048\" fill=\"#7f7f7f\"/>\
        <rect x=\"1024\" y=\"512\" width=\"1024\" height=\"1024\" fill=\"#d01414\"/></svg>";
    let r = s.execute("imageTrace.aiRedraw", &json!({"svg": answer})).unwrap();
    assert_eq!(r["framing"], "canvas", "{r}");
    let id = NodeId(r["id"].as_u64().unwrap());
    assert!(s.doc().unwrap().doc.node(image).is_none(), "the redraw took the image's place");
    let after = bounds(&s, id);
    // Clipped to the image's box, so the gray bands don't show outside it.
    assert!((after.width() - before.width()).abs() < 0.5 && (after.height() - before.height()).abs() < 0.5, "{after:?} vs {before:?}");
    assert!((after.x0 - before.x0).abs() < 0.5 && (after.y0 - before.y0).abs() < 0.5, "{after:?} vs {before:?}");
    // One undo step brings the image back.
    s.execute("edit.undo", &json!({})).unwrap();
    assert!(s.doc().unwrap().doc.node(image).is_some());
}

#[test]
fn keep_image_places_the_redraw_above_the_image() {
    let (mut s, image) = with_image();
    let svg = "<svg viewBox=\"0 0 400 200\"><circle cx=\"200\" cy=\"100\" r=\"50\"/></svg>";
    let r = s.execute("imageTrace.aiRedraw", &json!({"svg": svg, "keepImage": true})).unwrap();
    assert_eq!(r["framing"], "picture", "{r}");
    let d = &s.doc().unwrap().doc;
    let (parent, below, _) = d.position(image).unwrap();
    let (over, above, _) = d.position(NodeId(r["id"].as_u64().unwrap())).unwrap();
    assert!(over == parent && above > below, "the redraw is stacked above the image it keeps");
}

#[test]
fn an_answer_without_a_whole_svg_changes_nothing() {
    let (mut s, image) = with_image();
    let cut_off = "<svg viewBox=\"0 0 2048 2048\"><path d=\"M0 0 L10";
    assert!(s.execute("imageTrace.aiRedraw", &json!({"svg": cut_off})).is_err());
    assert!(s.doc().unwrap().doc.node(image).is_some());
    s.execute("select.none", &json!({})).unwrap();
    assert!(s.execute("imageTrace.aiRedraw", &json!({"svg": "<svg viewBox=\"0 0 1 1\"/>"})).is_err(), "nothing selected to redraw");
}
