#!/bin/bash
# One head swap. Edit the three paths below, then: bash example.sh
set -euo pipefail

VIDEO=/mnt/shanhai-ai/zhouyang/zy_projects/MiniMax-H3/examples/liu_xing_yu_inputs/videos/easy_0/scene_002.mp4
HEAD_IMAGE=/mnt/shanhai-ai/zhouyang/zy_projects/MiniMax-H3/examples/liu_xing_yu_inputs/cases_comfyui/_prep/head_refs/easy0_scene002__easy_0.png
LORA=/mnt/shanhai-ai/zhouyang/zy_projects/MiniMax-H3/h3_faceswap/output_train/headswap_guide_inv_headw_a0/checkpoint-000001000/pytorch_lora_weights.safetensors

export PATH=/mnt/shanhai-ai/conda/miniforge3/envs/zy/bin:$PATH

python "$(dirname "$0")/infer_headswap.py" \
  --video "$VIDEO" \
  --head-image "$HEAD_IMAGE" \
  --lora "$LORA" \
  --strength 2.0 \
  --steps 29 \
  --seed 42 \
  --gpu 0 \
  --out "${OUT:-/tmp/h3_headswap_standalone}"
