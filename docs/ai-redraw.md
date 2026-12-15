# AI Redraw

**AI Redraw** redraws a placed image as editable vector art with an
image-to-SVG model: [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) by Baidu's ERNIE
multimodal team (MIT), a 3B-parameter mixture-of-experts model built on DeepSeek-OCR that reads a
2048 × 2048 picture and writes the SVG source that draws it, often more than 10,000 tokens of it.

Image Trace follows the image's colour edges. AI Redraw *redraws* it: shapes, strokes, gradients
and text the way a designer might have drawn them. Use both: Image Trace is instant, AI Redraw is
slower and wants an NVIDIA GPU but gives cleaner, more structured art for logos, icons, diagrams,
charts, UI and illustrations.

## Where to find it

AI Redraw is the app's headline feature, so it is never more than one click away:

- **No document open:** the Home screen's first card, **AI Redraw a Picture…** (also **File › AI Redraw a
  Picture…**, and the empty canvas's task bar) picks a picture, places it in a new document sized to
  it and starts the redraw (`ui.aiRedrawPicture`).
- **A picture or Image Trace object selected:** **AI Redraw** is the first, highlighted button of the
  Contextual Task Bar, the Control bar and the Properties panel's Quick Actions, and it is in the
  right-click menu and in **Object › AI Redraw** (Ctrl+Alt+Shift+R; Cmd+Option+Shift+R on a Mac).

## What it does

1. The selected image (or an unexpanded Image Trace object's image) is flattened onto white,
   scaled to fit and centred on the model's gray 2048 × 2048 canvas, exactly as the model card
   prepares it.
2. The model runs in this process and writes the SVG. In the app this runs off the UI thread: the
   status bar and the progress window show the tokens written so far, with Cancel (Esc), which
   stops the model at once, and Continue in Background.
3. The SVG is framed to the part of the canvas the picture filled, imported like a placed SVG, and
   lined up with the image (its transform, rotation and scale included). It lands as one group named
   **AI Redraw**, clipped to the image's box, in place of the image: one undo step brings it back.
   With `keepImage: true` the redraw goes above the image instead.

## The engine: Unlimited-SVG in Rust

The model runs inside SickustrationEX, in Rust, with no Python and no server: the
`crates/unlimited-svg` crate runs it on [Candle](https://github.com/huggingface/candle). Unlimited-SVG
is a fine-tune of DeepSeek-OCR, so the crate is the DeepSeek-OCR network (a SAM ViT-B and CLIP-L
vision encoder, a projector, and a DeepSeek-V2 mixture-of-experts decoder with its KV cache and
sampling), adapted from [deepseek-ocr.rs](https://github.com/TimmyOVO/deepseek-ocr.rs) (Apache-2.0)
and cut down to this one model. Its tokenizer uses a pure-Rust regex engine, so the only code that
is not Rust is Candle's CUDA kernels, and only in a CUDA build:

| Build | Computes on | Non-Rust code |
|---|---|---|
| default (`ai-native`) | the CPU, in F32: works anywhere, slowly | none |
| `--features ai-native-cuda` | the first NVIDIA GPU, in BF16 | Candle's CUDA kernels, built with the CUDA toolkit |

```sh
hf download baidu/Unlimited-SVG                                   # about 6.7 GB, into the Hugging Face cache
cargo run --release -p vectorcraft --features ai-native-cuda      # NVIDIA GPU (CUDA toolkit installed)
cargo run --release -p vectorcraft                                # CPU
```

It runs at the model card's settings: one 2048 × 2048 view, no tiles, up to 30,000 tokens. It
finds the newest snapshot in the Hugging Face cache, or the folder in **Model Folder**. The model
loads on the first redraw and stays loaded for the next. On a GPU it takes about 7 GB of memory for
the BF16 weights plus F32 copies of the layers the port keeps in F32 for accuracy, so a card with
24 GB or more is best.

To check a downloaded model end to end (prints the load time and tokens per second):

```sh
UNLIMITED_SVG_DIR=~/.cache/huggingface/hub/models--baidu--Unlimited-SVG/snapshots/<rev> \
UNLIMITED_SVG_IMAGE=logo.png UNLIMITED_SVG_OUT=logo.svg \
cargo test --release -p unlimited-svg --features cuda -- --nocapture the_model_redraws
```

## Settings

**Edit › Preferences › AI Redraw** (also `prefs.set`):

| Key | Setting | Default |
|---|---|---|
| `aiRedrawModelFolder` | Model Folder: the downloaded model; empty: the Hugging Face cache | empty |
| `aiRedrawCreativity` | Creativity: the sampling temperature, 0–1 | `0` |

Keep Creativity at 0–0.3 for logos, CAD, diagrams and charts, and use 0.5–0.8 for photos and
painted scenes, as the model card advises.

## From agents and scripts

`imageTrace.aiRedraw` is a registered command, so MCP, the control channel, scripts and the CLI
reach all of it:

```json
{"command": "imageTrace.aiRedraw", "params": {"id": 42, "creativity": 0.6, "keepImage": true}}
```

Without `svg` the command runs the model and waits for the answer (minutes for complex art). With
`svg` (the model's answer, or any SVG) it only frames and places it, which also works on the web
build and in builds without the model. The reply is `{id, framing, characters, warnings}`: `framing` says
whether the model drew on its padded square canvas (`canvas`), in the picture's proportions
(`picture`), or neither (`fitted`, the art fitted into the image's box with a warning).

## Limits

- One image at a time; a distorted image (Perspective or Free Distort) is refused, as Image Trace
  refuses it.
- Very complex pictures can need more than the 30,000-token limit: the answer is then cut off and
  the command fails without changing anything (`no complete <svg> element`).
- The model card warns that output varies; check redraws of text and fine detail.
