#!/usr/bin/env bash
# Starts vLLM on a Radeon RX 9000 card inside WSL2. Usage: serve.sh /folder/with/models Qwen3-4B
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec docker run --rm --name vllm -p 127.0.0.1:8000:8000 --ipc=host \
  --device=/dev/dxg \
  -v /usr/lib/wsl/lib/libdxcore.so:/usr/lib/libdxcore.so \
  -v /opt/rocm/lib/librocdxg.so:/usr/lib/librocdxg.so \
  -v /opt/rocm/share/rocdxg/dids.conf:/usr/share/rocdxg/dids.conf \
  -v "$here":/shim:ro -e PYTHONPATH=/shim \
  -e HSA_ENABLE_DXG_DETECTION=1 -e VLLM_USE_V2_MODEL_RUNNER=0 -e HF_HUB_OFFLINE=1 \
  -v "$1":/models:ro \
  rocm/vllm:rocm7.13.0_gfx120X-all_ubuntu24.04_py3.13_pytorch_2.10.0_vllm_0.19.1 \
  vllm serve "/models/$2" --served-model-name "$2" --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}'
