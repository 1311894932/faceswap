"""Batch step 2/3 of the head-swap data run: H3 ref2av + guide + head-swap LoRA over manifest(s), model loaded once.

Each manifest line (from batch_headswap_prepare.py) becomes the same request run_minimax_h3_headswap.sh builds:
    --prompt "$(cat prompt.txt)" --image_path head_ref_padded.png --guide_video_path guide.mp4 --guide_audio silence
    --size H W --num_frames N --save_result_path headswap_24fps.mp4 --seed SEED
Requests are parsed with lightx2v.infer's own argument parser, so they match the CLI path exactly.
Pairs whose save_result_path exists are skipped; results are written to a temp name and renamed when complete.
Failures are appended to <manifest dir>/infer_failed.jsonl.

    CUDA_VISIBLE_DEVICES=4,5,6,7 NCCL_P2P_LEVEL=SYS torchrun --standalone --nproc_per_node=4 \
        tools/minimax_h3_guide/batch_headswap_infer.py --manifest OUT/manifest.jsonl \
        --config_json configs/minimax_h3/minimax_h3_tp4_headswap.json
"""

import argparse
import json
import os
import sys
import time
import traceback

import torch.distributed as dist
from loguru import logger

from lightx2v.infer import build_parser
from lightx2v.models.runners.runner_factory import build_runner
from lightx2v.utils.set_config import build_cli_inputs, init_parallel
from lightx2v_platform.registry_factory import PLATFORM_DEVICE_REGISTER


def request_argv(row, seed):
    with open(row["prompt_path"]) as f:
        prompt = f.read()
    height, width = row["size"]
    return [
        "--prompt", prompt,
        "--image_path", row["image_path"],
        "--guide_video_path", row["guide_video_path"],
        "--guide_audio", "silence",
        "--size", str(height), str(width),
        "--num_frames", str(row["num_frames"]),
        "--save_result_path", tmp_path(row["save_result_path"]),
        "--seed", str(seed),
    ]  # fmt: skip


def tmp_path(path):
    root, ext = os.path.splitext(path)
    return f"{root}.partial{ext}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", nargs="+", required=True)
    parser.add_argument("--config_json", required=True)
    parser.add_argument("--model_path", default="/afs-mt/shanhai-ai/zhouyang/model_weights/MiniMax-H3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video_crf", type=int, default=12, help="x264 crf of the saved result (PyAV default is 23)")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    rows = []
    for manifest in args.manifest:
        with open(manifest) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    row["_failed_log"] = os.path.join(os.path.dirname(os.path.abspath(manifest)), "infer_failed.jsonl")
                    rows.append(row)
    if not rows:
        raise SystemExit("empty manifest")

    base_argv = ["--model_cls", "minimax_h3", "--model-variant", "ref2av", "--task", "ref2av",
                 "--model_path", args.model_path, "--config_json", args.config_json]  # fmt: skip
    cli = build_parser()
    startup_config, _ = build_cli_inputs(cli.parse_args(base_argv + request_argv(rows[0], args.seed)))
    startup_config["video_codec_options"] = {"crf": str(args.video_crf)}
    if startup_config["parallel"]:
        PLATFORM_DEVICE_REGISTER.get(os.getenv("PLATFORM", "cuda"), None).init_parallel_env()
        init_parallel(startup_config)
    rank = dist.get_rank() if dist.is_initialized() else 0

    # Rank 0 decides what is left to do so all ranks run the same request sequence.
    todo = [r for r in rows if not os.path.exists(r["save_result_path"])]
    if args.limit is not None:
        todo = todo[: args.limit]
    if dist.is_initialized():
        box = [todo]
        dist.broadcast_object_list(box, src=0)
        todo = box[0]
    if rank == 0:
        logger.info(f"[batch] {len(rows)} requests, {len(rows) - len(todo)} done, {len(todo)} to run")
    if not todo:
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    runner = None
    num_ok = num_failed = 0
    t_start = time.time()
    try:
        t0 = time.time()
        runner = build_runner(startup_config)
        if rank == 0:
            logger.info(f"[batch] runner ready in {time.time() - t0:.0f}s")
        for i, row in enumerate(todo):
            t0 = time.time()
            if rank == 0:
                logger.info(f"[batch] [{i + 1}/{len(todo)}] {row['pair_id']} -> {row['save_result_path']}")
            try:
                _, request_data = build_cli_inputs(cli.parse_args(base_argv + request_argv(row, args.seed)))
                input_info = runner.prepare_request(request_data)
                runner.run_request(input_info)
                if rank == 0:
                    os.replace(tmp_path(row["save_result_path"]), row["save_result_path"])
                    num_ok += 1
                    logger.info(f"[batch] [{i + 1}/{len(todo)}] {row['pair_id']} done in {time.time() - t0:.0f}s")
            except Exception as e:
                num_failed += 1
                logger.error(f"[batch] [{i + 1}/{len(todo)}] {row['pair_id']} failed on rank {rank}: {e!r}")
                if rank == 0:
                    with open(row["_failed_log"], "a") as f:
                        f.write(json.dumps({"pair_id": row["pair_id"], "error": repr(e), "traceback": traceback.format_exc()}, ensure_ascii=False) + "\n")
        if rank == 0:
            logger.info(f"[batch] finished: {num_ok} ok, {num_failed} failed, {time.time() - t_start:.0f}s total")
    finally:
        try:
            if runner is not None:
                runner.close()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
