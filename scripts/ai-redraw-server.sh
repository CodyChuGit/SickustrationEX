#!/usr/bin/env bash
# Serve Baidu's Unlimited-SVG image-to-SVG model for SickustrationEX's AI Redraw
# (Object › Image Trace › AI Redraw), with vLLM's OpenAI-compatible API.
#
# Runs on x86-64 Linux with an NVIDIA GPU that does BF16 (RTX 30-series or newer) and `uv`.
# The steps and pinned versions are the model card's: https://huggingface.co/baidu/Unlimited-SVG
#
#   scripts/ai-redraw-server.sh                 # this computer only, port 10000, GPU 0
#   HOST=0.0.0.0 scripts/ai-redraw-server.sh    # also other computers on a network you trust
#   GPU=1 PORT=10001 scripts/ai-redraw-server.sh
#
# Then set Preferences › AI Redraw › Model Server to http://<this computer>:<port>/v1.
# The first start downloads the weights (about 6 GB) to the Hugging Face cache.
set -euo pipefail

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-10000}"
GPU="${GPU:-0}"
VENV="${VENV:-$HOME/.venvs/unlimited-svg-vllm}"

command -v uv >/dev/null || { echo "uv is needed: https://docs.astral.sh/uv/" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo "no NVIDIA driver found: Unlimited-SVG needs an NVIDIA GPU" >&2; exit 1; }

if [[ ! -x "$VENV/bin/vllm" ]]; then
  uv venv "$VENV" --python 3.12
  uv pip install --python "$VENV/bin/python" \
    vllm==0.33.0 torch==2.14.0 nvidia-cudnn-cu13==9.24.0.43 pillow==13.0.0
  # The model reads one 2048 × 2048 image without tiling.
  "$VENV/bin/python" - <<'PY'
import re
import sysconfig
from pathlib import Path

path = Path(sysconfig.get_path("purelib")) / "vllm/transformers_utils/processors/deepseek_ocr.py"
source = path.read_text()
for name, value in {"BASE_SIZE": 2048, "IMAGE_SIZE": 2048, "CROP_MODE": False}.items():
    source, count = re.subn(rf"^{name} = .+$", f"{name} = {value}", source, flags=re.M)
    if count != 1:
        raise RuntimeError(f"Cannot configure {name}")
temporary = path.with_suffix(".py.tmp")
temporary.write_text(source)
temporary.replace(path)
PY
fi

CUDNN_LIB="$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cudnn/lib"
export LD_LIBRARY_PATH="$CUDNN_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="$GPU" VLLM_USE_V2_MODEL_RUNNER=0 TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1

echo "AI Redraw server: http://$HOST:$PORT/v1 (model Unlimited-SVG)"
exec "$VENV/bin/vllm" serve baidu/Unlimited-SVG \
  --served-model-name Unlimited-SVG --trust-remote-code \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"image":1}' --max-model-len 32768 --max-num-seqs 1 \
  --gpu-memory-utilization "${GPU_MEMORY:-0.8}" \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}' \
  --host "$HOST" --port "$PORT"
