<p align="center">
  <img alt="SickustrationEX" src="docs/images/si-logo.png" width="120" height="120">
</p>

<h1 align="center">SickustrationEX</h1>

<p align="center">
  <b>The vector illustration app with an AI that redraws your pictures as real, editable vector art.</b><br>
  A full vector editor plus Baidu's Unlimited-SVG image-to-SVG model, run in Rust inside the app,<br>
  on your own NVIDIA GPU. No cloud, no account, no credits, no Python, no model server.
</p>

<p align="center">
  <img alt="Rust and CUDA" src="https://img.shields.io/badge/Rust-%2B%20CUDA%20kernels-b7410e?style=flat-square&logo=rust">
  <img alt="Runs locally on NVIDIA RTX" src="https://img.shields.io/badge/runs%20on-NVIDIA%20RTX-76b900?style=flat-square&logo=nvidia&logoColor=white">
  <img alt="CPU fallback" src="https://img.shields.io/badge/no%20GPU%3F-CPU%20fallback-555555?style=flat-square">
  <img alt="AI: Unlimited-SVG 3B" src="https://img.shields.io/badge/AI-Unlimited--SVG%203B-2f7bf5?style=flat-square">
  <img alt="No Python" src="https://img.shields.io/badge/Python-none-3a3a3a?style=flat-square&logo=python&logoColor=white">
  <img alt="MCP server for agents" src="https://img.shields.io/badge/agents-MCP%20server-555555?style=flat-square">
  <img alt="License: MIT OR Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-3a3a3a?style=flat-square">
  <img alt="Status: alpha, no release yet" src="https://img.shields.io/badge/status-alpha%2C%20build%20from%20source-d69e2e?style=flat-square">
  <a href="https://github.com/CodyChuGit/SickustrationEX/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/CodyChuGit/SickustrationEX?style=flat-square&logo=github"></a>
</p>

<p align="center">
  <a href="#-at-a-glance">At a glance</a> ·
  <a href="#-install">Install</a> ·
  <a href="#-install-with-an-agent">Agent install</a> ·
  <a href="#-features">Features</a> ·
  <a href="#-will-it-run-on-my-computer">Your computer</a> ·
  <a href="#-the-model">The model</a> ·
  <a href="#%EF%B8%8F-how-it-works">How it works</a> ·
  <a href="#-faq">FAQ</a>
</p>

<p align="center">
  💿 <a href="https://elasticstage.com/soundcloud/releases/whorehaus-ketamine-album"><b>Support me by buying my album</b></a>
  · or <a href="https://music.apple.com/us/artist/whorehaus/6817717768">listen to my album on Apple Music</a>
  · or on <a href="https://open.spotify.com/album/2ONFHybxfXt6XBqiMP5YQB">Spotify</a>
</p>

<br>

<p align="center">
  <img src="docs/images/sx/hero.gif" alt="The Neon Drive poster as a picture on the left. On the right, Unlimited-SVG draws it as SVG in the order it wrote it: the gradient sky and stars, the striped sun, the mountains, the perspective grid, then the glowing NEON DRIVE title and the small lettering, while the SVG source streams underneath" width="100%">
  <br>
  <sub><b>AI Redraw</b>: Baidu's Unlimited-SVG, run in Rust inside the app, reads a picture and writes it out as SVG, one shape at a time: sky, stars, sun, mountains, grid, then the glowing title. This is the model's real, unedited answer from an RTX 5090 (2,055 tokens in 393 s), replayed in the order it wrote it and sped up. The result is editable vector art: gradients, a clip-path, a pattern of stars and live text.</sub>
</p>

<br>

## ⚡ At a glance

SickustrationEX is a full vector illustration editor (Pen and Bézier editing, shape booleans,
live effects, gradients, type, artboards, SVG, PDF and more) with one AI tool built in: **AI
Redraw**. Select a placed picture, and the model *redraws* it. Rather than tracing colour edges,
it writes the SVG a designer might have drawn, with real shapes, strokes, gradients and text. That
SVG lands as ordinary editable objects, lined up with the picture, in one undo step.

| | |
|---|---|
| **What you get** | **AI Redraw**: a picture becomes clean, structured vector art. Classic Image Trace is still there beside it |
| **Where it runs** | In the app, on your own NVIDIA RTX card (CUDA build); any computer can run it on the CPU, slowly |
| **What it doesn't need** | No cloud, no account, no credits, no Python, no vLLM, no model server |
| **The model** | [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG): 3B mixture of experts, MIT, downloaded once by you (6.7 GB) |
| **The engine** | Our own Rust port of the model on [Candle](https://github.com/huggingface/candle). Candle's CUDA kernels are the only code that isn't Rust |
| **Status** | Alpha. No release yet: build from source ([install](#-install)). Tested on an RTX 5090 |
| **Licence** | MIT or Apache-2.0 (the `unlimited-svg` engine crate is Apache-2.0 only). The model keeps its own licence (MIT) |

- 🎨 **Real vector art, not a trace.** Shapes, strokes, gradients and text the way a person would draw them, ready to edit.
- 🦀 **All Rust.** Vision encoders, mixture-of-experts decoder, KV cache, sampling and tokenizer in Rust; C and C++ are gone from the AI's dependencies.
- 🔒 **Local.** The picture never leaves your computer: the model reads it from memory and writes the SVG in the same process.
- 🤖 **Agent-ready.** AI Redraw is a command (`imageTrace.aiRedraw`), so the menu, scripts, the CLI and the MCP server all drive the same thing.

## 🚀 Install

There is no packaged release yet, so you build it from source. It takes a few minutes the first time.

### What you need

| | **PC with an NVIDIA RTX card** (recommended) | **Any computer** (CPU) |
|---|---|---|
| **Chip** | NVIDIA RTX 30, 40 or 50 series (BF16); 24 GB or more is best ([why](#-will-it-run-on-my-computer)) | Any 64-bit CPU, 32 GB of RAM or more |
| **System** | Windows 10 or 11 x64, or Linux x86_64 | Windows, Linux or macOS |
| **Toolchain** | [Rust](https://rustup.rs), Git, and the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) 12.8 or newer (`nvcc`; 12.8+ is needed for RTX 50 cards). On Windows, the Visual Studio C++ build tools, which `nvcc` uses | [Rust](https://rustup.rs) and Git |
| **Disk** | About 7 GB for the model, plus the build | The same |

### 1. Get the model (once)

```sh
pip install -U "huggingface_hub[cli]"   # or any other way to get the hf tool
hf download baidu/Unlimited-SVG         # about 6.7 GB, into the Hugging Face cache
```

The app finds the newest copy in the Hugging Face cache by itself. To keep it somewhere else, use
`hf download baidu/Unlimited-SVG --local-dir D:\models\Unlimited-SVG` and set that folder in
**Edit › Preferences › AI Redraw › Model Folder**.

### 2. Build and run

```sh
git clone https://github.com/CodyChuGit/SickustrationEX
cd SickustrationEX

cargo run --release -p vectorcraft --features ai-native-cuda   # NVIDIA GPU
cargo run --release -p vectorcraft                             # CPU only
```

On Windows, run the GPU build from an **x64 Native Tools Command Prompt for VS** so that `nvcc`
finds the C++ compiler. On an RTX 50-series card, `set CUDA_COMPUTE_CAP=120` first if the build
picks the wrong GPU architecture. With CUDA 13 on Windows, also `set NVCC_PREPEND_FLAGS=-Xcompiler /Zc:preprocessor`, or the CUDA kernels fail to compile.

### 3. Redraw something

1. Click the **AI Redraw a Picture…** card on the Home screen (or **File › AI Redraw a Picture…**) and
   pick a logo, icon, chart, diagram or illustration. That's it: the picture is placed and the
   redraw starts.
2. Already have a picture in the document? Select it and click **AI Redraw**: it leads the
   Contextual Task Bar, the Control bar and the Properties panel's Quick Actions, and it's in the
   right-click menu, in **Object › AI Redraw** and on **Ctrl+Alt+Shift+R** (**Cmd+Option+Shift+R** on a Mac).
3. The model loads on the first redraw (it stays loaded for the next) and writes the SVG off the
   UI thread. The status bar counts the tokens as it goes, and **Esc** cancels.
4. The redraw replaces the picture as one group named **AI Redraw**. **Edit › Undo** brings the picture back.

<details>
<summary><b>Check the model end to end without the app</b> (prints the load time and tokens per second)</summary>

```sh
# Windows: set NAME=value instead of NAME=value before the command
UNLIMITED_SVG_DIR=~/.cache/huggingface/hub/models--baidu--Unlimited-SVG/snapshots/<rev> \
UNLIMITED_SVG_IMAGE=logo.png UNLIMITED_SVG_OUT=logo.svg \
cargo test --release -p unlimited-svg --features cuda -- --nocapture the_model_redraws
```

</details>

## 🤖 Install with an agent

Open a coding agent (Claude Code, Codex, or any agent with a terminal) and paste this:

```text
Build SickustrationEX from https://github.com/CodyChuGit/SickustrationEX, following the README's
Install section. Run nvidia-smi first: with an NVIDIA RTX card, check that the CUDA Toolkit 12.8
or newer and (on Windows) the Visual Studio C++ build tools are installed, and build with
--features ai-native-cuda; without one, build for the CPU. Download baidu/Unlimited-SVG with
hf download, run the end-to-end model check from the README, and tell me the tokens per second.
```

The agent can drive the app afterwards too, because AI Redraw is a command:

```sh
vectorcraft-cli run --in poster.vectorcraft \
  --cmd imageTrace.aiRedraw --params '{"id": 42, "creativity": 0}' \
  --export poster-redrawn.svg

vectorcraft-cli mcp --automation-read-root ~/art --automation-write-root ~/art   # every command, AI Redraw included, for an MCP agent
```

## ✨ Features

Every clip was recorded in the real app, driven through its control channel, and plays back at
about real speed. The redraws are the model's real, unedited answers from an RTX 5090
([samples and timings](docs/redraw-samples/results.md)); the model's own wait (minutes for a
detailed picture) is not in the clips.

### AI Redraw

<p align="center">
  <img src="docs/images/sx/redraw-city.gif" alt="A perspective city picture on the left; on the right Unlimited-SVG draws the sky, the sun, the ground, then the building's two faces and its rows of lit and dark windows one group at a time" width="100%">
</p>

A building in two-point perspective, redrawn window by window: 2,784 tokens in 465 s on an RTX 5090,
replayed in the order the model wrote it ([how the replay is made](docs/redraw-samples/animate.py)).
In the app, the answer lands as one group you can edit. Here it is next to the classic Image Trace
on the same picture:

<p align="center">
  <img src="docs/images/sx/redraw-vs-trace.gif" alt="The same still-life picture twice, side by side in the app. The left copy goes through Image Trace (High Fidelity Photo); the right one through Object, Image Trace, AI Redraw. In Outline view the trace is hundreds of stacked colour bands, while the redraw is a few clean shapes: a vase, a bowl, a sphere, a bottle, the table and the wall" width="100%">
</p>

Image Trace cuts the still life into 207 paths and 2,952 anchors of colour bands. Unlimited-SVG
redraws it as about 15 shapes with 12 gradients. This clip was recorded on a machine without the
model, so the app was handed the 5090's answer through `imageTrace.aiRedraw {svg}`, the same
command that places what the model writes.

**AI Redraw** sends the selected picture through the model and places what it draws:

1. **Prepared like the model was trained.** The picture is flattened onto white, scaled to fit
   and centred on a gray 2048 × 2048 canvas, the same way the model card prepares it.
2. **Redrawn in the app.** Unlimited-SVG reads the canvas and writes SVG source, often more than
   10,000 tokens of it, on a background thread. The progress window counts the tokens and offers
   **Cancel**, which stops the model at once, and **Continue in Background**.
3. **Lined up and editable.** The SVG is cut to the part of the canvas the picture filled,
   imported like a placed SVG, and transformed to sit exactly where the picture was (rotation and
   scale included). It lands as one group named **AI Redraw**, clipped to the picture's box. Use
   `keepImage` to keep the picture underneath for comparison.

| | Image Trace | AI Redraw |
|---|---|---|
| **How** | Follows the picture's colour edges | A 3B vision-language model writes the SVG |
| **Speed** | Instant, on any computer | Seconds to minutes on an NVIDIA GPU; much slower on the CPU |
| **Best for** | Photos, posterized looks, exact edges | Logos, icons, diagrams, charts, UI and flat illustrations |
| **Output** | Paths per colour | Structured art: shapes, strokes, gradients, text |

<details>
<summary><b>How it feels in the app</b></summary>

- **One click away.** The Home screen's first card, **AI Redraw a Picture…**, picks, places and redraws a
  picture in one go. With a picture or Image Trace object selected, **AI Redraw** is the first,
  highlighted button of the Contextual Task Bar, the Control bar and Properties › Quick Actions,
  and it's in the right-click menu, **Object › AI Redraw** and **Ctrl+Alt+Shift+R**.
- **The progress window** counts the tokens as the model writes them, with **Cancel** (stops the
  model between tokens) and **Continue in Background**.
- **The result** is one group named **AI Redraw**, clipped to the picture's box, in one undo step;
  ungroup it and every shape is yours to edit.
- **Edit › Preferences › AI Redraw** holds the two settings: the model folder and Creativity.
- **No model yet?** The app says where to get it and leaves the document as it was.

</details>

### Settings

<p align="center">
  <img src="docs/images/sx/ai-redraw.gif" alt="The Si logo is placed as a picture, then Object, Image Trace and AI Redraw are opened in the menu, and Edit, Preferences shows the AI Redraw page with Model Folder and Creativity" width="100%">
</p>

**Edit › Preferences › AI Redraw** (also `prefs.set`):

| Setting | Key | What it does | Default |
|---|---|---|---|
| **Model Folder** | `aiRedrawModelFolder` | The downloaded model; empty uses the newest copy in the Hugging Face cache | empty |
| **Creativity** | `aiRedrawCreativity` | The sampling temperature, 0 to 1. Use 0 to 0.3 for logos, diagrams and charts, and 0.5 to 0.8 for photos and painted scenes | `0` |

### For agents and scripts

```json
{"command": "imageTrace.aiRedraw", "params": {"id": 42, "creativity": 0.6, "keepImage": true}}
```

Without `svg`, the command runs the model and waits for the answer. With `svg`, which can be the
model's answer or any SVG, it only frames and places it. That works in the web build too. It
replies `{id, framing, characters, warnings}`. Full details: [`docs/ai-redraw.md`](docs/ai-redraw.md).

## 💻 Will it run on my computer?

The engine computes in **BF16 on an NVIDIA GPU** and **F32 on the CPU**. To stay close to the
reference model, it keeps F32 copies of some layers next to the BF16 weights, so it needs more
memory than the 6.7 GB download.

| Setup | What to expect | Status |
|---|---|---|
| **RTX 5090** (32 GB) | The reference card: peaks at about 22 GB | 🟢 tested: logo in 14 s, a detailed poster in 4–8 minutes |
| **RTX 3090 / 4090** (24 GB) | Should fit, with little room to spare (the 5090 peaked at about 22 GB) | ⚪ not tested yet |
| **12–16 GB cards** | Probably too small with the F32 copies; a lean mode without them is on the roadmap | ⚪ not tested yet |
| **CPU** (32 GB+ RAM) | Works anywhere, F32; a complex redraw can take a long time | 🟢 runs; the whole pipeline is tested on a small random-weight model in the test suite |
| **Mac** | CPU only for now (the GPU path is CUDA) | 🟡 CPU build |

Measured on an RTX 5090 (driver 621.24, CUDA 13.4), the model's whole answer, unedited:

| Picture | Tokens | Time | Tokens/s | Peak VRAM |
|---|---|---|---|---|
| Si logo, 1024 × 1024 | 362 | 13.6 s | 26.7 | 21.5 GB |
| Still life, 1200 × 771 | 1,780 | 220 s | 8.1 | 21.9 GB |
| Dusk poster, 600 × 800 | 1,699 | 257 s | 6.6 | 22.1 GB |
| Neon Drive poster, 720 × 900 | 2,055 | 393 s | 5.2 | 21.5 GB |
| Perspective city, 1600 × 1000 | 2,784 | 465 s | 6.0 | 21.5 GB |

Loading takes about 3 seconds once the file is cached. The token rate on detailed pictures is lower
than it should be, and finding out why is next on the roadmap. Full notes:
[`docs/redraw-samples/results.md`](docs/redraw-samples/results.md). On Windows with CUDA 13, build
with `set NVCC_PREPEND_FLAGS=-Xcompiler /Zc:preprocessor`.

## 🧠 The model

| | |
|---|---|
| **Model** | [baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG), by Baidu's ERNIE multimodal team |
| **What it is** | A fine-tune of [DeepSeek-OCR](https://huggingface.co/deepseek-ai/DeepSeek-OCR): a SAM ViT-B and CLIP-L vision encoder, a projector, and a DeepSeek-V2 mixture-of-experts decoder (64 experts, 6 per token) |
| **Size** | 3B parameters, one 6.7 GB safetensors file, BF16 |
| **Input** | One 2048 × 2048 view, prompt `<image> SVG:` |
| **Output** | SVG source, up to 30,000 tokens |
| **Licence** | MIT |
| **Files the app reads** | `config.json`, `tokenizer.json` and the one `.safetensors` file |

## 🏗️ How it works

```mermaid
flowchart LR
    A["Editor · CLI · MCP"] --> B["imageTrace.aiRedraw"]
    B --> C["Prepare<br/>2048² canvas"]
    C --> D["unlimited-svg<br/>Rust + Candle (CUDA or CPU)"]
    M[("Model folder")] -.-> D
    D --> E["SVG"]
    E --> F["Framed, placed,<br/>one undo step"]
```

- **The engine is ours, in Rust.** [`crates/unlimited-svg`](crates/unlimited-svg) is the
  DeepSeek-OCR network that Unlimited-SVG uses, adapted from
  [deepseek-ocr.rs](https://github.com/TimmyOVO/deepseek-ocr.rs) and cut down to this one model:
  SAM and CLIP vision encoders, projector, MoE decoder, KV cache and sampling. The weights are
  read safely without a memory map. Generation can stop between tokens, so Cancel is instant.
- **No C or C++ in the AI path.** The tokenizer is built without its default features, so neither
  Oniguruma (C) nor esaxx (C++) is compiled, and it uses a pure-Rust regex engine instead. The only
  non-Rust code is Candle's CUDA kernels, in a CUDA build.
- **Everything is a command.** `imageTrace.aiRedraw` has parameter docs, tests and undo, like every
  other command in the editor, and the menu runs it on a background thread.
- **Never block, never crash.** A missing model, a cut-off answer or a picture under a distortion
  becomes a sentence in the app, and the document stays as it was.

Start with [`docs/ai-redraw.md`](docs/ai-redraw.md) for the details, and see
[`crates/unlimited-svg/NOTICE.md`](crates/unlimited-svg/NOTICE.md) for what changed from the upstream port.

## 🖌️ The editor underneath

Everything [VectorCraft](https://github.com/storytold/vectorcraft) does is still here: the Pen,
Direct Selection and Bézier editing, exact shape booleans and Shape Builder, live effects and
Appearance, gradients and meshes, type, artboards, symbols, 3D Revolve, SVG, PDF and PDF-compatible
`.ai` import and export, and a JSON control channel and MCP server for agents.

<p align="center">
  <img src="docs/images/sx/editor.gif" alt="The Neon Drive poster: the title, the sun, a mountain and the grid are selected one after another while the Properties panel follows each one, then the view zooms in and back out" width="100%">
</p>

### Live Blends

<p align="center">
  <img src="docs/images/sx/blends.gif" alt="Three live blend ribbons: one ribbon's key paths are moved up and down and its 70 steps follow at once, then the edit is undone" width="100%">
</p>

Move a key path and every step of the blend follows live, in smooth colour.

### Pen and Direct Selection

<p align="center">
  <img src="docs/images/sx/bezier.gif" alt="Direct Selection on a crescent moon built with shape booleans: a Bézier handle is dragged out and around, and the curve reshapes as it moves" width="100%">
</p>

Every anchor and handle is there to grab; the curve redraws as you drag.

### 3D Revolve

<p align="center">
  <img src="docs/images/sx/revolve.gif" alt="A still life made with 3D Revolve: the vase's Revolve dialog is open, its revolve angle is swept from 360 to 150 degrees and back, then its X rotation tilts the vase and returns" width="100%">
</p>

A path becomes a shaded 3D object; the angle and the view update the preview as you change them.

### Dimension tool

<p align="center">
  <img src="docs/images/sx/dimensions.gif" alt="A bracket drawing: the Dimension tool measures the slot from end to end, the new 49.4 mm dimension is placed above it, and the Properties panel shows its settings" width="100%">
</p>

Two clicks and a third to place it: a live measurement, in the drawing's own units and style.

The full feature list, file formats and platform notes are in upstream's
[README](https://github.com/storytold/vectorcraft#readme).

## 🗺️ Roadmap

- [x] AI Redraw: picture in, editable vector art out, lined up, in one undo step
- [x] The model in Rust in the app: no Python, no vLLM, no server
- [x] No C or C++ in the AI's dependencies; CUDA kernels are the only non-Rust code
- [x] Cancel that stops the model between tokens
- [x] The whole pipeline tested on a small random-weight model, in F32 and BF16
- [x] First full-weights run on an RTX 5090, with measured speed and memory
- [ ] **Faster generation on detailed pictures** (6–8 tokens/s today)
- [ ] A lean memory mode without the F32 copies, for 12–16 GB cards
- [ ] Live preview: draw the SVG on the canvas as the model writes it
- [ ] Packaged releases for Windows and Linux, under SickustrationEX's own name
- [ ] A one-click model download in the Help menu

## ❓ FAQ

<details>
<summary><b>Does anything go to the cloud?</b></summary>

Your pictures don't. AI Redraw runs in the app's own process: the model is read from your own
folder, the picture is handed to it in memory, and the SVG comes back the same way. There is no
account, no telemetry and no credit counter. The only download is the model itself, which you
fetch from Hugging Face once with `hf download`.

</details>

<details>
<summary><b>Do I need Python, vLLM or a server?</b></summary>

No. The model runs in Rust inside the app. (An early version asked a vLLM server; that path is gone.)

</details>

<details>
<summary><b>I don't have an NVIDIA card. Can I still use it?</b></summary>

Yes. Build without `--features ai-native-cuda` and the model runs on the CPU in F32. It gives the
same kind of result, only much more slowly. Classic Image Trace stays instant on any computer.

</details>

<details>
<summary><b>Why did a redraw fail with "no complete &lt;svg&gt; element"?</b></summary>

Very complex pictures can need more than the model's 30,000-token limit, so the answer is cut off.
Nothing in the document changes. Crop the picture to the part you need, or simplify it, and try again.

</details>

<details>
<summary><b>Which pictures work best?</b></summary>

Logos, icons, diagrams, charts, UI mock-ups and flat illustrations, with Creativity at 0. For
photos and painted scenes, raise Creativity to about 0.6, or use Image Trace. The model card warns
that output varies, so check text and fine detail.

</details>

<details>
<summary><b>Is it an Illustrator replacement?</b></summary>

No. SickustrationEX is a fork of [VectorCraft](https://github.com/storytold/vectorcraft), the
open-source vector editor by the [ArtCraft](https://github.com/storytold) team. The editor is their
project, and responsibility for it lies with the original repository. This fork makes no claim of
ownership of, or association with, Adobe Illustrator; the name is only used to describe the kind of
workflow it follows.

The additions in this fork are AI Redraw and its Rust engine. They are open source, and the model
they run keeps its own licence (MIT).

</details>

## 🤝 Contributing

Issues and pull requests are welcome on
[CodyChuGit/SickustrationEX](https://github.com/CodyChuGit/SickustrationEX). New contributors and
agents: start with [`AGENTS.md`](AGENTS.md), then [`docs/ai-redraw.md`](docs/ai-redraw.md). If
SickustrationEX saves you a subscription, a ⭐ helps other people find it.

## 🙏 Credits

- **[ArtCraft](https://github.com/storytold) and the VectorCraft contributors**, full credit. The
  whole editor is theirs; SickustrationEX adds AI Redraw on top.
- **Baidu's ERNIE multimodal team** for [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG),
  the model that does the redrawing.
- **[DeepSeek](https://huggingface.co/deepseek-ai)** for DeepSeek-OCR, the architecture Unlimited-SVG is built on.
- **[TimmyOVO](https://github.com/TimmyOVO) and the [deepseek-ocr.rs](https://github.com/TimmyOVO/deepseek-ocr.rs)
  contributors** for the Rust port of DeepSeek-OCR that our engine is adapted from.
- **[Hugging Face](https://github.com/huggingface)** for [Candle](https://github.com/huggingface/candle)
  and [tokenizers](https://github.com/huggingface/tokenizers), and the
  [fancy-regex](https://github.com/fancy-regex/fancy-regex) authors for the pure-Rust regex engine.
- **Meta** for SAM, and **OpenAI** for CLIP, the vision encoders inside the model.
- **Our lord and savior Jensen Huang**, for CUDA. 🙏

## License

SickustrationEX is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your
option, like upstream (the `unlimited-svg` engine crate is Apache-2.0 only, as an adaptation of
deepseek-ocr.rs). The VectorCraft code is Copyright (c) 2026 ArtCraft Team and the VectorCraft
contributors; this fork's additions are Copyright (c) 2026 [Cody Chu](https://github.com/CodyChuGit)
and the other SickustrationEX contributors, each in their own contributions. Required notices are
in [NOTICE](NOTICE). Bundled fonts, icons and images keep their own licences, listed in
[ASSETS.md](ASSETS.md).

**Forking or reusing this code?** You're welcome to, commercially or not, under either licence.
Under MIT, keep the copyright and permission notice; under Apache-2.0, keep the licence, mark the
files you change, and carry over the notices in [NOTICE](NOTICE) that apply to what you distribute.
The model weights have their own terms. Public attribution to SickustrationEX by Cody Chu, with a
link to <https://github.com/CodyChuGit/SickustrationEX>, is appreciated but is not an additional
licence requirement.

Built on [VectorCraft](https://github.com/storytold/vectorcraft) by the ArtCraft team.
SickustrationEX is an independent fork, not an official VectorCraft release, and is not made or
endorsed by them. As upstream's [brand licence](docs/brand/LICENSE-brand.txt) asks of forks, this
README does not use the ArtCraft name, wordmark or logos as its own. The app shows its own "Si" tile;
it still carries VectorCraft's name in places, which will be replaced before any release.

Model weights are not part of this repository and keep their own licences.

<sub>Adobe and Illustrator are trademarks or registered trademarks of Adobe Inc. in the United States and/or other countries. SickustrationEX is an independent, open-source project and is not affiliated with, sponsored by or endorsed by Adobe Inc.; these names are used only to describe the kind of workflow it follows. NVIDIA, RTX and CUDA are trademarks of NVIDIA Corporation.</sub>
