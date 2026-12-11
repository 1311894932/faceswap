"""Batch step 1/3 of the head-swap data run: per-pair inputs + Qwen3-VL-4B prompts (Qwen loaded once).

Head swap on a pairs json from DataProcess (faceswap_data_pipe_scripts): S = H3 head swap(A's video, B's head image).
Same preprocessing as prepare_headswap_inputs.py / run_minimax_h3_headswap.sh (canvas = A fit into 1024x1024 and
floored to a multiple of 32, head image padded to the canvas, Qwen face details + BFS head_swap prompt), with these
differences for training data:

  * Resized before H3, once.  The first --num_frames frames of A are decoded and resized to the canvas with H3's own
    prepare_guide_frames (center crop to the canvas aspect, then PIL lanczos -- what the runner would do to the
    guide).  The SAME frames are encoded twice:
        input.mp4  at A's frame rate  -> the GT side of a training sample
        guide.mp4  at 24 fps          -> H3 --guide_video_path
    H3 then does no resize (guide already at the canvas) and no resampling (guide already at 24 fps), so S, the GT
    and the guide are pixel- and frame-aligned by construction.  The guide is re-timed, not re-sampled: frame i of the
    H3 output is frame i of A whatever A's fps is (H3 would drop frames of a 25 / 50 fps guide).
    batch_headswap_post.py re-times the output back to A's fps.
  * A clips pre-cut on the data machine (pretrim_a_videos.py: canvas size, exactly num_frames frames) are copied as
    input.mp4 instead of re-encoded (inputs.json gt_passthrough = true); the guide is still encoded from their frames.
  * --num_frames 73 = 17*4+5 (H3 needs 17k+5) stays inside the 81 frames the pairs were checked on, and is also 4n+1.
    --num_frames auto: each pair's own "num_frames" (must be 17k+5; pre-cut batches such as
    faceswap_train_same_gender_short_s4 carry 73 / 90 / 107-frame A clips, pretrim.frames = [0, num_frames]).
  * The head image comes from a pairs-json field (--head_field): head_ref_image (head crop from DataProcess
    extract_head_refs.py, default) or ref_image (B's 512 face crop; it leaked clothing in tests).

Per pair (<out_dir>/<pair_id>/):
  input.mp4         A's first num_frames frames at the canvas size, A's fps, no audio (GT)
  guide.mp4         the same frames at 24 fps (H3 --guide_video_path)
  head.png          the head image used (copy);  ref.png: B's original 512 ref_image (copy, only if that file exists)
  pair.json         the pairs-json entry
  inputs/           head_ref_padded.png, face_details.txt, prompt.txt, inputs.json
<out_dir>/manifest.jsonl   one line per prepared pair (= its inputs.json), read by batch_headswap_infer.py
Re-running skips pairs whose inputs/inputs.json exists; failures go to <out_dir>/prepare_failed.jsonl.

    CUDA_VISIBLE_DEVICES=4 python tools/minimax_h3_guide/batch_headswap_prepare.py \
        --pairs_json OUT/head_ref/pairs_head_ref.json --out_dir OUT [--pair_ids cross_00020,cross_00155 | --limit N]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction

import numpy as np
import torch
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))  # LightX2V repo root
from headswap_prompt import FACE_DETAILS_INSTRUCTION, FACE_DETAILS_SAMPLING, FACE_DETAILS_SEED, build_headswap_prompt  # noqa: E402
from prepare_headswap_inputs import CANVAS_MULTIPLE, fit_canvas, pad_to_canvas, qwen_smart_resize  # noqa: E402

from lightx2v.models.networks.minimax_h3.packing_ref2av import FPS, prepare_guide_frames  # noqa: E402
from lightx2v.utils.pyav_compat import frame_rotation  # noqa: E402


class FaceDescriber:
    """describe_face() of prepare_headswap_inputs.py with the model loaded once."""

    def __init__(self, qwen_path, device):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(qwen_path, dtype=torch.bfloat16, device_map=device).eval()
        self.processor = AutoProcessor.from_pretrained(qwen_path)
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": FACE_DETAILS_INSTRUCTION}]}]
        self.text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        expected = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" + FACE_DETAILS_INSTRUCTION + "<|im_end|>\n<|im_start|>assistant\n"
        if self.text != expected:
            raise RuntimeError(f"Qwen chat template differs from ComfyUI's:\n{self.text!r}\nvs\n{expected!r}")

    @torch.no_grad()
    def __call__(self, image, seed):
        inputs = self.processor(text=[self.text], images=[qwen_smart_resize(image)], do_resize=False, return_tensors="pt").to(self.model.device)
        torch.manual_seed(seed)
        output = self.model.generate(**inputs, **FACE_DETAILS_SAMPLING)
        return self.processor.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()


def decode_first_frames(path, num_frames):
    """First num_frames RGB frames + the stream's exact frame rate (Fraction).  Decoding and rotation handling as in
    H3's decode_reference_video (PyAV rgb24), but stops after num_frames instead of decoding the whole clip."""
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = stream.average_rate or stream.guessed_rate
        frames, rotation = [], 0.0
        for frame in container.decode(stream):
            rotation = frame_rotation(frame)
            frames.append(frame.to_ndarray(format="rgb24"))
            if len(frames) == num_frames:
                break
    if len(frames) < num_frames:
        raise RuntimeError(f"{path}: only {len(frames)} frames, need {num_frames}")
    frames = np.stack(frames)
    turns = round(rotation / 90.0) % 4
    if turns:
        frames = np.ascontiguousarray(np.rot90(frames, k=-turns, axes=(1, 2)))
    return frames, rate


def guide_crop_box(src_w, src_h, width, height):
    """The center-crop box prepare_guide_frames uses (recorded in inputs.json; the resize itself calls H3's code)."""
    src_ratio, dst_ratio = src_w / src_h, width / height
    x = y = 0
    if src_ratio > dst_ratio:
        x = round((src_w - src_w * (dst_ratio / src_ratio)) / 2)
    elif src_ratio < dst_ratio:
        y = round((src_h - src_h * (src_ratio / dst_ratio)) / 2)
    return [x, y, src_w - x, src_h - y]


def encode_frames(frames, path, rate):
    """RGB uint8 frames -> H.264 at a constant `rate`.  Raw frames get consecutive timestamps, so nothing is dropped
    or duplicated.  rgb24 -> yuv420p untagged, the same conversion as H3's encode_video (checked: identical
    round-trip error), so the GT and the H3 output are decoded consistently."""
    h, w = frames.shape[1:3]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(rate),
           "-i", "-", "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p", path]  # fmt: skip
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)


def probe_frames(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=avg_frame_rate,nb_read_frames,width,height", "-of", "json", path],
                         check=True, capture_output=True, text=True).stdout  # fmt: skip
    s = json.loads(out)["streams"][0]
    return int(s["nb_read_frames"]), s["avg_frame_rate"], int(s["width"]), int(s["height"])


def select_pairs(args):
    with open(args.pairs_json) as f:
        pairs = json.load(f)
    pairs = [p for p in pairs if p["type"] in set(args.types.split(","))]
    if args.pair_ids:
        wanted = set(args.pair_ids.split(","))
        missing = wanted - {p["pair_id"] for p in pairs}
        if missing:
            raise SystemExit(f"--pair_ids not in {args.pairs_json} (types {args.types}): {sorted(missing)}")
        pairs = [p for p in pairs if p["pair_id"] in wanted]
    pairs = sorted(pairs, key=lambda p: p["pair_id"])
    if args.limit:
        pairs = pairs[: args.limit]
    if args.shard:  # "i/n": every n-th pair starting at i, so n GPU groups (each its own OUT_DIR) split one pairs json
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard must be i/n with 0 <= i < n, got {args.shard}")
        pairs = pairs[i::n]
    return pairs


def pair_num_frames(p, args):
    """Frames taken from the start of A: --num_frames, or with --num_frames auto the pair's own num_frames."""
    if args.num_frames != "auto":
        return int(args.num_frames)
    n = int(p["num_frames"])
    trimmed = p.get("pretrim", {}).get("frames")
    if trimmed is not None and list(trimmed) != [0, n]:
        raise RuntimeError(f"num_frames {n} disagrees with pretrim frames {trimmed}")
    if n < 22 or (n - 5) % 17:
        raise RuntimeError(f"num_frames {n} is not 17k+5 (>= 22)")
    return n


def prepare_pair(p, args, describer):
    pair_dir = os.path.join(args.out_dir, p["pair_id"])
    num_frames = pair_num_frames(p, args)
    in_dir = os.path.join(pair_dir, "inputs")
    os.makedirs(in_dir, exist_ok=True)
    head_src = p.get(args.head_field)
    if not head_src:
        raise RuntimeError(f"pair has no {args.head_field}")

    frames, rate = decode_first_frames(p["video"], num_frames)
    src_h, src_w = frames.shape[1:3]
    width, height = fit_canvas(src_w, src_h, *args.box)
    assert width % CANVAS_MULTIPLE == 0 and height % CANVAS_MULTIPLE == 0
    input_path, guide_path = os.path.join(pair_dir, "input.mp4"), os.path.join(pair_dir, "guide.mp4")
    # A pre-cut on the data machine (pretrim_a_videos.py: already the canvas size and exactly num_frames frames) is
    # copied as the GT instead of re-encoded, so the GT has one encode like the direct path (39.9 dB vs 37.3 dB).
    passthrough = (src_w, src_h) == (width, height) and probe_frames(p["video"])[0] == num_frames
    frames = prepare_guide_frames(frames, height, width)  # no-op when passthrough
    if passthrough:
        shutil.copyfile(p["video"], input_path)
    else:
        encode_frames(frames, input_path, rate)
    encode_frames(frames, guide_path, FPS)
    for path, want_rate in ((input_path, rate), (guide_path, FPS)):
        n, avg, w, h = probe_frames(path)
        if n != num_frames or (w, h) != (width, height) or Fraction(avg) != Fraction(want_rate):
            raise RuntimeError(f"{path}: {n} frames {w}x{h} @ {avg}, wanted {num_frames} {width}x{height} @ {want_rate}")

    if p.get("ref_image") and os.path.exists(p["ref_image"]):  # B's 512 face crop, only for previews; optional
        shutil.copyfile(p["ref_image"], os.path.join(pair_dir, "ref.png"))
    head = ImageOps.exif_transpose(Image.open(head_src)).convert("RGB")
    head.save(os.path.join(pair_dir, "head.png"))
    padded = pad_to_canvas(head, width, height)
    padded_path = os.path.join(in_dir, "head_ref_padded.png")
    padded.save(padded_path)

    face_details = describer(padded, args.seed)
    prompt_path = os.path.join(in_dir, "prompt.txt")
    with open(os.path.join(in_dir, "face_details.txt"), "w") as f:
        f.write(face_details)
    with open(prompt_path, "w") as f:
        f.write(build_headswap_prompt(face_details))
    info = {
        "pair_id": p["pair_id"],
        "head_field": args.head_field,
        "head_image": os.path.abspath(head_src),
        "image_path": os.path.abspath(padded_path),
        "guide_video_path": os.path.abspath(guide_path),
        "input_video_path": os.path.abspath(input_path),
        "prompt_path": os.path.abspath(prompt_path),
        "size": [height, width],
        "num_frames": num_frames,
        "fps": str(rate),
        "gt_passthrough": passthrough,
        "source": {"video": p["video"], "width": src_w, "height": src_h, "fps": str(rate), "frames": [0, num_frames],
                   "crop_box_xyxy": guide_crop_box(src_w, src_h, width, height)},  # fmt: skip
        "face_details": face_details,
        "save_result_path": os.path.abspath(os.path.join(pair_dir, "headswap_24fps.mp4")),
    }
    with open(os.path.join(in_dir, "inputs.json"), "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    with open(os.path.join(pair_dir, "pair.json"), "w") as f:
        json.dump(p, f, indent=2, ensure_ascii=False)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs_json", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--head_field", default="head_ref_image", help="pairs-json field with the head image (head_ref_image / ref_image)")
    parser.add_argument("--types", default="cross", help="comma-separated pair types (self pairs are not run by default)")
    parser.add_argument("--pair_ids", default=None, help="comma-separated pair_ids (for tests)")
    parser.add_argument("--limit", type=int, default=None, help="first N pairs after sorting by pair_id")
    parser.add_argument("--shard", default=None, help="i/n: keep every n-th pair starting at i (after --limit)")
    parser.add_argument("--num_frames", default="73", help="17k+5 frames taken from the start of A, or 'auto' = each pair's num_frames")
    parser.add_argument("--box", type=int, nargs=2, default=[1024, 1024], metavar=("W", "H"), help="canvas box (workflow: 1:1, 1 MP)")
    parser.add_argument("--qwen_path", default="/afs-mt/shanhai-ai/zhouyang/model_weights/Qwen3-VL-4B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=FACE_DETAILS_SEED)
    args = parser.parse_args()
    if args.num_frames != "auto" and (not args.num_frames.isdigit() or int(args.num_frames) < 22 or (int(args.num_frames) - 5) % 17):
        raise SystemExit(f"--num_frames must be 17k+5 (>= 22) or 'auto', got {args.num_frames}")
    args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)

    pairs = select_pairs(args)
    todo = [p for p in pairs if not os.path.exists(os.path.join(args.out_dir, p["pair_id"], "inputs", "inputs.json"))]
    print(f"{len(pairs)} pairs, {len(pairs) - len(todo)} already prepared, {len(todo)} to prepare", flush=True)
    describer = FaceDescriber(args.qwen_path, args.device) if todo else None
    failed = []
    for i, p in enumerate(todo):
        try:
            info = prepare_pair(p, args, describer)
            print(f"[{i + 1}/{len(todo)}] {p['pair_id']}: {info['size'][1]}x{info['size'][0]}, {info['num_frames']} frames "
                  f"@ {info['fps']} fps | {info['face_details']}", flush=True)  # fmt: skip
        except Exception as e:
            failed.append({"pair_id": p["pair_id"], "error": f"{type(e).__name__}: {e}"})
            print(f"[{i + 1}/{len(todo)}] {p['pair_id']} failed: {failed[-1]['error']}", flush=True)

    # The manifest lists every prepared pair of this selection, so it is rebuilt correctly on every run.
    rows = []
    for p in pairs:
        path = os.path.join(args.out_dir, p["pair_id"], "inputs", "inputs.json")
        if os.path.exists(path):
            with open(path) as f:
                rows.append(json.load(f))
    with open(os.path.join(args.out_dir, "manifest.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if failed:
        with open(os.path.join(args.out_dir, "prepare_failed.jsonl"), "a") as f:
            for r in failed:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"manifest: {len(rows)} pairs -> {os.path.join(args.out_dir, 'manifest.jsonl')}" + (f"; {len(failed)} failed" if failed else ""))


if __name__ == "__main__":
    main()
