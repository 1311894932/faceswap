#!/usr/bin/env python3
"""Head swap with MiniMax-H3 + a trained LoRA — standalone.

    python infer_headswap.py --video in.mp4 --head-image head.png \
        --lora ckpt-000001000/pytorch_lora_weights.safetensors --out runs/example

Everything runs from this directory: `lightx2v/` and `lightx2v_platform/` are vendored here, and the
three steps of the pipeline live in `headswap/`. Nothing is imported from another checkout.

    prepare  crop/resize the source video, pad the head reference, write the conditioning prompt
    infer    29-step rectified-flow sampling with the H3 transformer + the LoRA merged in
    post     mux to 24 fps, write result.mp4 / headswap_24fps.mp4

`--strength` multiplies the LoRA delta. For the guide_inv head-swap LoRA use 2.0: at 1.0 the output is
a near pixel-copy of the source (face unchanged), at 2.0 the identity changes, at >= 3.0 it degrades.
See README.md.

One GPU per run, selected with --gpu (maps to CUDA_VISIBLE_DEVICES). The released BF16 DiT is ~62 GB
and the Qwen3-VL conditioner ~63 GB, so neither fits a 48 GB card: both are streamed block by block
from pinned host memory (--offload block, the default). See README.md.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE / "headswap"

# Checkpoint locations are pinned to absolute paths on purpose: the run must not depend on MODEL_PATH /
# QWEN_PATH / FFMPEG_BIN left over in the shell from another machine. Change them here if the
# checkpoints move.
MODEL_PATH = "/afs-mt/shanhai-ai/zhouyang/model_weights/MiniMax-H3"
QWEN_PATH = "/afs-mt/shanhai-ai/zhouyang/model_weights/Qwen3-VL-4B-Instruct"
FFMPEG_DIR = "/opt/conda/bin"

DEFAULT_MODEL_PATH = MODEL_PATH
DEFAULT_QWEN_PATH = QWEN_PATH
DEFAULT_FFMPEG_DIR = FFMPEG_DIR

# The sampling recipe this LoRA was evaluated with. Only infer_steps / lora_configs usually change.
# Residency (cpu_offload / offload_granularity) is overwritten from --offload below.
CONFIG_TEMPLATE = {
    "infer_steps": 29,
    "num_frames": 243,
    "size": [544, 960],
    "fps": 24,
    "enable_cfg": False,
    # 62 GB of DiT weights do not fit a 48 GB card, so blocks are streamed from pinned host memory
    # and only two are resident on the device at a time (see --offload).
    "cpu_offload": True,
    "offload_granularity": "block",
    # AdaLN is computed online from each block's own adaln_proj. The offline cache would need
    # tools/cache_minimax_h3_adaln (not vendored here) plus a 1.9 GB directory keyed by the exact
    # config; with block offload the online path costs a few percent and needs no extra state.
    "use_adaln_cache": False,
    "allow_online_adaln_offload": True,
    # The 63 GB Qwen3-VL conditioner is streamed the same way and returns to host memory afterwards.
    "text_encoder_cpu_offload": True,
    "text_encoder_offload_granularity": "block",
    # Keep the conditioner's host copy as a read-only mapping of the checkpoint instead of re-pinning
    # 63 GB. Per-tensor cudaHostRegister on this box runs at ~170 MB/s, i.e. ~6 minutes per 63 GB, and
    # the pinned pages can never be returned to the OS. Pageable tensors load in seconds and stay
    # reclaimable; the cost is a slower H2D feed for the one encode pass per run, not for sampling.
    "text_encoder_host_pinned": False,
    "text_encoder_tensor_parallel": False,
    # The 9.8 GB VAE fits next to two DiT blocks; keeping it resident avoids a reload per request.
    "vae_cpu_offload": False,
    "vae_decode_parallel": False,
    # L40S is sm89: FlashAttention-3 is Hopper-only, flash-attn 2.7.x is the sm80-class backend.
    "attn_type": "flash_attn2",
    # sgl-kernel is not installed here; torch.native rms_norm is the F.rms_norm path it falls back to.
    "rms_type": "torch_native",
    "rope_type": "torch_real_rope",
    "feature_caching": "NoCaching",
    "use_compile": False,
    "warmup": False,
    "vae_use_compile": False,
    "video_flow_shift": 12.0,
    "audio_flow_shift": 3.0,
    "vae_spatial_scale_factor": 16,
    "lora_configs": [],
    "reference_image_resize_mode": "match",
}


def apply_offload(config, mode):
    """Select DiT residency for the accelerator this run is pinned to."""
    if mode == "block":
        config.update(cpu_offload=True, offload_granularity="block", allow_online_adaln_offload=True)
    elif mode == "model":
        # Whole transformer on the device during sampling: needs >62 GB free, so only on 80 GB+ cards.
        config.update(cpu_offload=True, offload_granularity="model", allow_online_adaln_offload=True)
    elif mode == "none":
        config.update(cpu_offload=False, offload_granularity="block")
        config.pop("allow_online_adaln_offload", None)
    else:
        sys.exit(f"unknown --offload {mode!r}; expected block, model or none")


def slug(text, limit=48):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")[:limit] or "pair"


def probe_frames(path, ffmpeg_dir):
    """Frame count, used to pick a legal H3 length (17k+5) when --num-frames auto."""
    out = subprocess.run(
        [os.path.join(ffmpeg_dir, "ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    ).stdout.strip().splitlines()
    try:
        return int(out[0].split(",")[0])
    except (IndexError, ValueError):
        sys.exit(f"could not read the frame count of {path}; pass --num-frames explicitly")


def legal_frames(requested, available):
    """H3 takes 17k+5 frames (>= 22). 'auto' = the largest legal length the clip actually has."""
    if requested != "auto":
        n = int(requested)
        if n < 22 or (n - 5) % 17:
            sys.exit(f"--num-frames must be 17k+5 (>= 22) or 'auto', got {n}")
        return n
    n = ((available - 5) // 17) * 17 + 5
    if n < 22:
        sys.exit(f"{available} frames is too short; H3 needs at least 22 (17k+5)")
    return n


def check_lora(path):
    """Fail before the 62 GB checkpoint load if the LoRA is truncated or still uploading."""
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) < 8:
            sys.exit(f"{path} is not a safetensors file")
        header_len = int.from_bytes(prefix, "little")
        header = json.loads(f.read(header_len))
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    if not tensors:
        sys.exit(f"{path} has no tensors")
    # Offsets are relative to the end of the header, so the file must be at least this long.
    needed = 8 + header_len + max(v["data_offsets"][1] for v in tensors.values())
    actual = path.stat().st_size
    if actual < needed:
        sys.exit(
            f"LoRA is incomplete: {path} is {needed - actual} bytes shorter than its "
            f"{len(tensors)}-tensor header says ({actual} of {needed}); the upload is probably still running"
        )
    pairs = sum(1 for key in tensors if key.endswith((".lora.down.weight", ".lora_down.weight")))
    if pairs != sum(1 for key in tensors if key.endswith((".lora.up.weight", ".lora_up.weight"))):
        sys.exit(f"LoRA has unpaired down/up factors in {path}")
    print(f"[lora] {pairs} low-rank pairs, {len(tensors)} tensors, {actual / 2**30:.2f} GiB", flush=True)


def run_step(name, script, cmd, log_path, env):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        log.write("$ " + " ".join([str(script)] + cmd) + "\n\n")
        log.flush()
        proc = subprocess.run([sys.executable, str(script)] + cmd, stdout=log,
                              stderr=subprocess.STDOUT, env=env, cwd=str(HERE))
    if proc.returncode != 0:
        tail = "".join(open(log_path, encoding="utf-8").readlines()[-30:])
        sys.exit(f"[{name}] failed (exit {proc.returncode}); log: {log_path}\n{tail}")
    print(f"[{name}] ok", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="source video (the body/motion to keep)")
    p.add_argument("--head-image", required=True, help="head crop of the identity to put on that video")
    p.add_argument("--lora", required=True, help="pytorch_lora_weights.safetensors of the head-swap LoRA")
    p.add_argument("--out", required=True, help="output directory (created if missing)")
    p.add_argument("--ref-image", default=None, help="optional full reference frame (recorded only)")
    p.add_argument("--strength", type=float, default=2.0, help="LoRA delta multiplier; 2.0 for this LoRA")
    p.add_argument("--lora-alpha", type=float, default=128.0, help="LoRA alpha written into the config (training used 128)")
    p.add_argument("--steps", type=int, default=29, help="denoising steps")
    p.add_argument("--num-frames", default="auto", help="'auto' = the clip's frame count, or 17k+5 frames from the start")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, default=0, help="one CUDA device index (CUDA_VISIBLE_DEVICES)")
    p.add_argument(
        "--offload",
        choices=["block", "model", "none"],
        default="block",
        help="DiT residency: block streams the 62 GB transformer from host memory (default, fits 48 GB); "
        "model keeps it whole on the device during sampling (>62 GB free needed); none for a fully resident run",
    )
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--qwen-path", default=DEFAULT_QWEN_PATH)
    p.add_argument("--ffmpeg-dir", default=DEFAULT_FFMPEG_DIR, help="directory holding ffmpeg/ffprobe")
    p.add_argument("--config-json", default=None, help="use this inference config instead of the built-in template")
    args = p.parse_args()

    for name in ("batch_headswap_prepare.py", "batch_headswap_infer.py", "batch_headswap_post.py"):
        if not (TOOLS / name).is_file():
            sys.exit(f"missing {TOOLS / name}; the vendored tree is incomplete")
    lora = Path(args.lora).resolve()
    if not lora.is_file():
        sys.exit(f"missing LoRA: {lora}")
    check_lora(lora)
    for path in (args.video, args.head_image):
        if not Path(path).is_file():
            sys.exit(f"missing input: {path}")

    out = Path(args.out).resolve()
    work = out / "_work"
    logs = out / "logs"
    work.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)

    pair_id = slug(Path(args.video).stem) + "__" + slug(Path(args.head_image).stem, 24)
    frames = legal_frames(args.num_frames, probe_frames(args.video, args.ffmpeg_dir))
    pair = {
        "pair_id": pair_id,
        "type": "cross",
        "video": str(Path(args.video).resolve()),
        "head_ref_image": str(Path(args.head_image).resolve()),
        "num_frames": frames,
    }
    if args.ref_image:
        pair["ref_image"] = str(Path(args.ref_image).resolve())
    pairs_json = work / "pairs.json"
    pairs_json.write_text(json.dumps([pair], indent=2), encoding="utf-8")

    if args.config_json:
        config = json.loads(Path(args.config_json).read_text(encoding="utf-8"))
    else:
        config = json.loads(json.dumps(CONFIG_TEMPLATE))
    config["infer_steps"] = args.steps
    apply_offload(config, args.offload)
    config["lora_configs"] = [
        {"path": str(lora), "strength": float(args.strength), "alpha": float(args.lora_alpha)}
    ]
    config_json = work / "config.json"
    config_json.write_text(json.dumps(config, indent=2), encoding="utf-8")

    env = dict(os.environ)
    env["PATH"] = f"{args.ffmpeg_dir}:{env.get('PATH', '')}"
    env["PLATFORM"] = "cuda"
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    env["TOKENIZERS_PARALLELISM"] = "false"
    # Leftovers from the MUSA training machine would only confuse the CUDA build.
    env.pop("MUSA_VISIBLE_DEVICES", None)
    env.pop("PYTORCH_MUSA_ALLOC_CONF", None)
    # `lightx2v`, `lightx2v_platform` and the step modules all resolve from this directory.
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(TOOLS), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    print(f"[run] pair={pair_id} strength={args.strength} steps={args.steps} gpu={args.gpu}", flush=True)
    run_step(
        "prepare", TOOLS / "batch_headswap_prepare.py",
        ["--pairs_json", str(pairs_json), "--out_dir", str(out), "--head_field", "head_ref_image",
         "--num_frames", args.num_frames, "--qwen_path", args.qwen_path, "--device", "cuda:0",
         "--seed", str(args.seed)],
        logs / "prepare.log", env,
    )
    run_step(
        "infer", TOOLS / "batch_headswap_infer.py",
        ["--manifest", str(out / "manifest.jsonl"), "--config_json", str(config_json),
         "--model_path", args.model_path, "--seed", str(args.seed)],
        logs / "infer.log", env,
    )
    run_step(
        "post", TOOLS / "batch_headswap_post.py",
        ["--out_dir", str(out), "--config_json", str(config_json), "--seed", str(args.seed)],
        logs / "post.log", env,
    )

    pair_dir = out / pair_id
    print(
        "\n".join(
            [
                "[done]",
                f"  swapped video : {pair_dir / 'headswap_24fps.mp4'}",
                f"  muxed result  : {pair_dir / 'result.mp4'}",
                f"  inputs        : {pair_dir / 'input.mp4'} (source), {pair_dir / 'guide.mp4'} (24 fps source)",
                f"  per-step logs : {logs}/",
            ]
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
