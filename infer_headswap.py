#!/usr/bin/env python3
"""Head swap with MiniMax-H3 + a trained LoRA — standalone.

    python infer_headswap.py --video in.mp4 --head-image head.png \
        --lora ckpt-000001000/pytorch_lora_weights.safetensors --out runs/example

Everything runs from this directory: `lightx2v/` and `lightx2v_platform/` are vendored here, and the
three steps of the pipeline live in `tools/minimax_h3_guide/` (the same path and file names as in the
upstream LightX2v-Comfyui tree). Nothing is imported from another checkout.

    prepare  crop/resize the source video, pad the head reference, write the conditioning prompt
    infer    29-step rectified-flow sampling with the H3 transformer + the LoRA merged in
    post     mux to 24 fps, write result.mp4 / headswap_24fps.mp4

`--strength` multiplies the LoRA delta. For the guide_inv head-swap LoRA use 2.0: at 1.0 the output is
a near pixel-copy of the source (face unchanged), at 2.0 the identity changes, at >= 3.0 it degrades.
See README.md.

One GPU per run, selected with --gpu (maps to MUSA_VISIBLE_DEVICES).
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE / "tools" / "minimax_h3_guide"

DEFAULT_MODEL_PATH = os.environ.get("MODEL_PATH", "/mnt/shanhai-ai/zhouyang/model_weights/MiniMax-H3")
DEFAULT_QWEN_PATH = os.environ.get(
    "QWEN_PATH", "/mnt/shanhai-ai/zhouyang/model_weights/Qwen3-VL-4B-Instruct"
)
DEFAULT_FFMPEG_DIR = os.environ.get("FFMPEG_BIN", "/mnt/shanhai-ai/conda/miniforge3/envs/qwen4/bin")

# The sampling recipe this LoRA was evaluated with. Only infer_steps / lora_configs usually change.
CONFIG_TEMPLATE = {
    "infer_steps": 29,
    "num_frames": 243,
    "size": [544, 960],
    "fps": 24,
    "enable_cfg": False,
    "cpu_offload": False,
    # AdaLN is computed per step (no offline cache): the cache is a bulk-render optimisation, and it
    # needs a 1.9 GB directory that has to match the config exactly. Online costs a few percent.
    "use_adaln_cache": False,
    "offload_granularity": "model",
    "text_encoder_cpu_offload": True,
    "text_encoder_offload_granularity": "block",
    "text_encoder_tensor_parallel": False,
    "vae_cpu_offload": False,
    "vae_decode_parallel": False,
    "attn_type": "flash_attn3",
    "rms_type": "sgl-kernel",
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
    p.add_argument("--gpu", type=int, default=0, help="one MUSA card index")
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
    config["lora_configs"] = [
        {"path": str(lora), "strength": float(args.strength), "alpha": float(args.lora_alpha)}
    ]
    config_json = work / "config.json"
    config_json.write_text(json.dumps(config, indent=2), encoding="utf-8")

    env = dict(os.environ)
    env["PATH"] = f"{args.ffmpeg_dir}:{env.get('PATH', '')}"
    env["PLATFORM"] = "musa"
    env["MUSA_VISIBLE_DEVICES"] = str(args.gpu)
    env["TOKENIZERS_PARALLELISM"] = "false"
    # `lightx2v`, `lightx2v_platform` and the step modules all resolve from this directory.
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), str(TOOLS), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("PYTORCH_MUSA_ALLOC_CONF", "expandable_segments:True")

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
