#!/bin/bash
# One head swap. Edit the paths below (or export VIDEO / HEAD_IMAGE / LORA), then: bash example.sh
set -euo pipefail

REPO=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$REPO/.venv/bin/python}

# Defaults are the smoke-test pair that runs on this machine out of the box.
VIDEO=${VIDEO:-/afs-mt/shanhai-ai/zhouyang/test/faceswap/examples/case1/input/input.mp4}
HEAD_IMAGE=${HEAD_IMAGE:-/afs-mt/shanhai-ai/zhouyang/test/faceswap/examples/case1/input/1.png}
LORA=${LORA:-$REPO/weights/pytorch_lora_weights.safetensors}

"$PY" "$REPO/infer_headswap.py" \
  --video "$VIDEO" \
  --head-image "$HEAD_IMAGE" \
  --lora "$LORA" \
  --strength 2.0 \
  --steps 29 \
  --seed 42 \
  --gpu "${GPU:-0}" \
  --offload block \
  --out "${OUT:-/tmp/h3_headswap_standalone}"
