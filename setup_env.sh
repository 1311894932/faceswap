#!/bin/bash
# Prepare the runtime for this checkout: a venv layered on an existing torch env.
#
# The stack needs torch (CUDA build), flash-attn, av, cv2 and transformers>=4.57
# (for Qwen3VLForConditionalGeneration in the prepare step).  Pick an existing env
# that already has them and only add the pieces it is missing:
#
#   BASE_PYTHON=/opt/conda/envs/causvid/bin/python bash setup_env.sh
#
# `loguru` is the one package the vendored tree needs that is not usually present.
# gguf and prometheus_client are optional: GGUF checkpoints and the metrics server
# are the only users, and both import paths degrade cleanly without them.
set -euo pipefail

REPO=$(cd "$(dirname "$0")" && pwd)
BASE_PYTHON=${BASE_PYTHON:-python3}
VENV=${VENV:-$REPO/.venv}

if [ ! -x "$VENV/bin/python" ]; then
  "$BASE_PYTHON" -m venv --system-site-packages "$VENV"
fi
"$VENV/bin/pip" install --quiet loguru

echo "--- checking the runtime under $VENV ---"
"$VENV/bin/python" - <<'EOF'
import importlib
import sys

required = {
    "torch": "torch (CUDA build)",
    "flash_attn": "flash-attn 2.x (sm80-class GPUs; the config uses attn_type=flash_attn2)",
    "av": "PyAV (video I/O)",
    "cv2": "opencv (post step)",
    "transformers": "transformers >= 4.57 (Qwen3-VL prepare step)",
    "loguru": "loguru (the whole LightX2V stack imports it)",
}
missing = []
for name, why in required.items():
    try:
        module = importlib.import_module(name)
    except Exception as error:  # noqa: BLE001 - report every gap at once
        missing.append(f"  {name}: {why} ({type(error).__name__})")
        continue
    version = getattr(module, "__version__", "?")
    print(f"  {name} {version}")

if missing:
    print("\nmissing packages:")
    print("\n".join(missing))
    sys.exit(1)

import torch
if not torch.cuda.is_available():
    sys.exit("torch has no CUDA device; this port targets an NVIDIA GPU")
print(f"\n  cuda device: {torch.cuda.get_device_name(0)} "
      f"(sm{''.join(map(str, torch.cuda.get_device_capability(0)))})")
EOF
