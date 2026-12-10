# AI Redraw

**Object › Image Trace › AI Redraw** redraws a placed image as editable vector art with an
image-to-SVG model: [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) by Baidu's ERNIE
multimodal team (MIT), a 3B-parameter mixture-of-experts model built on DeepSeek-OCR that reads a
2048 × 2048 picture and writes the SVG source that draws it, often more than 10,000 tokens of it.

Image Trace follows the image's colour edges. AI Redraw *redraws* it: shapes, strokes, gradients
and text the way a designer might have drawn them. Use both: Image Trace is instant and runs
anywhere, AI Redraw is slower and needs a GPU server but gives cleaner, more structured art for
logos, icons, diagrams, charts, UI and illustrations.

## What it does

1. The selected image (or an unexpanded Image Trace object's image) is flattened onto white,
   scaled to fit and centred on the model's gray 2048 × 2048 canvas, exactly as the model card
   prepares it.
2. The picture is sent to the model server, and the SVG streams back. In the app this runs off the
   UI thread: the status bar and the progress window show the characters written so far, with
   Cancel (Esc) and Continue in Background.
3. The SVG is framed to the part of the canvas the picture filled, imported like a placed SVG, and
   lined up with the image (its transform, rotation and scale included). It lands as one group named
   **AI Redraw**, clipped to the image's box, in place of the image: one undo step brings it back.
   With `keepImage: true` the redraw goes above the image instead.

## Two engines

| Engine | Where the model runs | Needs |
|---|---|---|
| **Model Server** (default) | A vLLM or SGLang server, on this computer or another | An NVIDIA GPU on the server; `scripts/ai-redraw-server.sh` sets it up |
| **Built In** | Inside SickustrationEX, in Rust (Candle), no Python | A build with `ai-native-cuda` (NVIDIA), `ai-native-metal` (Apple Silicon) or `ai-native` (CPU, slow), and the model downloaded |

Pick one in **Preferences › AI Redraw › Engine**, or per call with `engine`.

### The built-in engine

Unlimited-SVG is a fine-tune of DeepSeek-OCR with the same architecture and weight names, so the
built-in engine runs it on the DeepSeek-OCR Candle port of
[deepseek-ocr.rs](https://github.com/TimmyOVO/deepseek-ocr.rs) (Apache-2.0, pinned), at the model
card's settings: one 2048 × 2048 view, no tiles, up to 30,000 tokens.

```sh
hf download baidu/Unlimited-SVG                                   # about 6.7 GB, into the Hugging Face cache
cargo run --release -p vectorcraft --features ai-native-metal     # Apple Silicon Mac
cargo run --release -p vectorcraft --features ai-native-cuda      # NVIDIA GPU (CUDA toolkit installed)
```

It finds the newest snapshot in the Hugging Face cache, or the folder in **Model Folder**. The
model loads on the first redraw (it stays loaded for the next) and takes about 7 GB of GPU memory,
plus room for its answer; on a Mac it shares the unified memory, so 16 GB or more is best. It
computes in BF16 on CUDA, F16 on Metal and F32 on the CPU. Cancel discards the answer, but the
model finishes it first: the engine can't stop mid-answer yet.

To check a downloaded model end to end:

```sh
UNLIMITED_SVG_DIR=~/.cache/huggingface/hub/models--baidu--Unlimited-SVG/snapshots/<rev> \
UNLIMITED_SVG_IMAGE=logo.png UNLIMITED_SVG_OUT=logo.svg \
cargo test --release -p vectorcraft-airedraw --features native-metal,net -- the_model_redraws
```

## Run the model server

Unlimited-SVG needs an NVIDIA GPU that does BF16 (RTX 30-series or newer) on x86-64 Linux; it does
not run on a Mac. On the GPU computer, with [`uv`](https://docs.astral.sh/uv/) installed:

```sh
scripts/ai-redraw-server.sh                  # http://127.0.0.1:10000/v1, GPU 0
HOST=0.0.0.0 scripts/ai-redraw-server.sh     # reachable from other computers on a network you trust
GPU=1 PORT=10001 scripts/ai-redraw-server.sh # the second card of a two-GPU box
```

The script installs vLLM with the model card's pinned versions into `~/.venvs/unlimited-svg-vllm`,
sets the image processor to 2048 × 2048 without tiling, and serves the model with the model card's
settings. Any other server that speaks the OpenAI chat-completions API with image input (SGLang,
`docker model run hf.co/baidu/Unlimited-SVG`, a hosted endpoint) works too.

vLLM's server has no authentication: expose it only on a network you trust, or put it behind a
proxy that checks a token and set `VECTORCRAFT_AI_REDRAW_KEY` on the computer running
SickustrationEX (sent as a bearer token; never stored in documents, preferences or logs).

## Settings

**Edit › Preferences › AI Redraw** (also `prefs.set`):

| Key | Setting | Default |
|---|---|---|
| `aiRedrawEngine` | Engine: `server` or `builtIn` | `server` |
| `aiRedrawServer` | Model Server: the API up to `/v1` | `http://127.0.0.1:10000/v1` |
| `aiRedrawModelFolder` | Model Folder for the built-in engine; empty: the Hugging Face cache | empty |
| `aiRedrawModel` | Model Name: the server's `--served-model-name` | `Unlimited-SVG` |
| `aiRedrawCreativity` | Creativity: the sampling temperature, 0–1 | `0` |

Keep Creativity at 0–0.3 for logos, CAD, diagrams and charts, and use 0.5–0.8 for photos and
painted scenes, as the model card advises.

## From agents and scripts

`imageTrace.aiRedraw` is a registered command, so MCP, the control channel, scripts and the CLI
reach all of it:

```json
{"command": "imageTrace.aiRedraw", "params": {"id": 42, "creativity": 0.6, "keepImage": true}}
```

Without `svg` the command asks the server and waits for the answer (minutes for complex art). With
`svg` (the model's answer, or any SVG) it only frames and places it, which also works on the web
build, which has no sockets. The reply is `{id, framing, characters, warnings}`: `framing` says
whether the model drew on its padded square canvas (`canvas`), in the picture's proportions
(`picture`), or neither (`fitted`, the art fitted into the image's box with a warning).

## Limits

- One image at a time; a distorted image (Perspective or Free Distort) is refused, as Image Trace
  refuses it.
- Very complex pictures can need more than the 30,000-token limit: the answer is then cut off and
  the command fails without changing anything (`no complete <svg> element`).
- The model card warns that output varies; check redraws of text and fine detail.
