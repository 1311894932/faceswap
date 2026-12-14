#!/bin/bash
# MiniMax-H3 ref2va face-swap LoRA training, 8x S5000 per node (FSDP2 over mccl).
#   CONFIG=... NPROC=8 bash scripts/run_train.sh                                  # one node (standalone rendezvous)
#   CONFIG=... NPROC=8 NNODES=2 NODE_RANK=0 MASTER_ADDR=<node0 ip> bash scripts/run_train.sh   # node 0 of 2
#   CONFIG=... NPROC=8 NNODES=2 NODE_RANK=1 MASTER_ADDR=<node0 ip> bash scripts/run_train.sh   # node 1 of 2
# The config is copied to <training.output_dir>/config.yaml at launch and training runs from that copy, so the file
# next to the checkpoints is exactly what was trained (editing configs/*.yaml afterwards does not touch the run, and
# the config.yaml the trainer puts into every checkpoint-*/ is this same copy). Launching again into the same
# output_dir with different settings keeps the previous copy as config_<its launch time>.yaml.
#   diff output_train/<run_a>/config.yaml output_train/<run_b>/config.yaml
# With NNODES>1 only node 0 snapshots; node 1 waits for that file on the shared disk and then joins the rendezvous.
set -eo pipefail
F=/mnt/shanhai-ai/zhouyang/zy_projects/MiniMax-H3/h3_faceswap
TRAIN_ROOT=/mnt/shanhai-ai/zhouyang/zy_projects/MiniMax-H3/LightX2V/lightx2v_train
CONFIG=${CONFIG:-${F}/configs/h3_ref2va_faceswap_lora_musa.yaml}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_PORT=${MASTER_PORT:-29500}

export PATH=/mnt/shanhai-ai/conda/miniforge3/envs/zy/bin:$PATH
export PLATFORM=musa
export MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export TOKENIZERS_PARALLELISM=false
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True
if [ "${NNODES}" -gt 1 ]; then
  # eth0 is the interface that routes to the other node (the 100.109.x net* NICs are RDMA rails); MCCL uses it for
  # bootstrap/socket and still picks the RDMA devices for the data path.
  export MCCL_SOCKET_IFNAME=${MCCL_SOCKET_IFNAME:-eth0}
fi

OUTPUT_DIR=$(python -c "import sys; from omegaconf import OmegaConf; print(OmegaConf.load(sys.argv[1]).training.output_dir)" "${CONFIG}")
SNAPSHOT=${OUTPUT_DIR}/config.yaml

if [ "${NODE_RANK}" = "0" ]; then
  mkdir -p "${OUTPUT_DIR}"
  if [ ! "${CONFIG}" -ef "${SNAPSHOT}" ]; then   # CONFIG may be the snapshot itself (relaunching a run from its own copy)
    if [ -f "${SNAPSHOT}" ] && ! cmp -s "${CONFIG}" "${SNAPSHOT}"; then
      mv "${SNAPSHOT}" "${OUTPUT_DIR}/config_$(date -r "${SNAPSHOT}" +%Y%m%d_%H%M%S).yaml"
    fi
    cmp -s "${CONFIG}" "${SNAPSHOT}" || cp "${CONFIG}" "${SNAPSHOT}"
  fi
  echo "[run_train] config ${CONFIG} -> ${SNAPSHOT}"
else
  # Two nodes mv/cp-ing the same snapshot race each other (a half-written yaml, or the snapshot renamed under node 0).
  # Up to 30 min, so node 1 can be started first while node 0 is still booting.
  for _ in $(seq 1 900); do [ -f "${SNAPSHOT}" ] && break; sleep 2; done
  if [ ! -f "${SNAPSHOT}" ]; then
    echo "[run_train] ${SNAPSHOT} did not appear; start node 0 first" >&2
    exit 1
  fi
  echo "[run_train] node ${NODE_RANK} using node 0's snapshot ${SNAPSHOT}"
fi

cd ${TRAIN_ROOT}
if [ "${NNODES}" -gt 1 ]; then
  torchrun --nnodes=${NNODES} --node_rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR:?MASTER_ADDR must be set when NNODES>1} --master_port=${MASTER_PORT} \
    --nproc_per_node=${NPROC:-8} train.py --config "${SNAPSHOT}"
else
  torchrun --standalone --nproc_per_node=${NPROC:-8} train.py --config "${SNAPSHOT}"
fi
