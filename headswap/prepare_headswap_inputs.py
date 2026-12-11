"""Prepare LightX2V ref2av head-swap inputs the way the BFS MiniMax-H3 ComfyUI workflow does.

Workflow steps reproduced (node ids from minimax_h3_head_swap_workflow.json):
  1. Body video (320 VHS_LoadVideoFFmpeg, force_rate 24, frame_load_cap = 17k+5 from the duration)
     -> 8 ImageResizeKJv2 "resize" into the ResolutionSelector box (4: 1:1, 1 MP -> 1024x1024, multiple 32)
     -> target canvas W x H (= the guide clip size) and frame count.
  2. Head reference (349 LoadImage) -> 362 ImageResizeKJv2 "pad" (black, centered) to the canvas -> <Picture 1>.
  3. 826 TextGenerate: Qwen3-VL-4B describes the padded head image (no system turn, image before text,
     temperature 0.7 / top_k 64 / top_p 0.95 / min_p 0.05 / repetition_penalty 1.05, max 512 tokens, seed 0).
  4. 829 + 830 StringConcatenate: final prompt = HEAD + face details + TAIL.

Outputs in --out_dir: head_ref_padded.png, face_details.txt, prompt.txt, inputs.json (size / num_frames / paths).
The body video itself is passed unchanged as --guide_video_path; the LightX2V runner center-crops/resizes it.

    python tools/minimax_h3_guide/prepare_headswap_inputs.py --head_image head.png --guide_video body.mp4 --out_dir out/
"""

import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from headswap_prompt import FACE_DETAILS_INSTRUCTION, FACE_DETAILS_SAMPLING, FACE_DETAILS_SEED, build_headswap_prompt  # noqa: E402

FPS = 24
CANVAS_MULTIPLE = 32
# ComfyUI comfy/text_encoders/qwen_vl.process_qwen2vl_images (Qwen3-VL: patch 16, merge 2)
QWEN_FACTOR = 32
QWEN_MIN_PIXELS = 3136
QWEN_MAX_PIXELS = 12845056


def probe_video(path):
    import av

    from lightx2v.utils.pyav_compat import frame_rotation

    with av.open(path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate or stream.guessed_rate)
        frames = stream.frames
        if not frames:
            frames = sum(1 for _ in container.decode(stream))
        width, height = stream.codec_context.width, stream.codec_context.height
        rotation = 0
        for frame in container.decode(stream):
            rotation = frame_rotation(frame)
            break
    if round(rotation / 90.0) % 2:
        width, height = height, width
    return width, height, fps, frames


def workflow_frame_cap(duration):
    """Node 6: max(5, round(a*24)) + (5 - (max(5, round(a*24)) % 17)) % 17  (aligns up to 17k+5)."""
    n = max(5, round(duration * FPS))
    return n + (5 - n % 17) % 17


def trim_17k5(n):
    return (n - 5) // 17 * 17 + 5


def fit_canvas(width, height, box_w, box_h, multiple=CANVAS_MULTIPLE):
    """KJ ImageResizeKJv2 keep_proportion='resize': fit inside the box, keep aspect, floor to the multiple."""
    ratio = min(box_w / width, box_h / height)
    w, h = round(width * ratio), round(height * ratio)
    return max(multiple, w - w % multiple), max(multiple, h - h % multiple)


def pad_to_canvas(image, width, height):
    """KJ ImageResizeKJv2 keep_proportion='pad', pad color 0,0,0, centered."""
    ratio = min(width / image.width, height / image.height)
    w, h = max(1, round(image.width * ratio)), max(1, round(image.height * ratio))
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(image.resize((w, h), Image.Resampling.LANCZOS), ((width - w) // 2, (height - h) // 2))
    return canvas


def qwen_smart_resize(image):
    """Resize like ComfyUI's Qwen-VL preprocessing (smart_resize, factor 32, torch bilinear, no antialias)."""
    height, width = image.height, image.width
    h_bar = max(QWEN_FACTOR, round(height / QWEN_FACTOR) * QWEN_FACTOR)
    w_bar = max(QWEN_FACTOR, round(width / QWEN_FACTOR) * QWEN_FACTOR)
    if h_bar * w_bar > QWEN_MAX_PIXELS:
        beta = math.sqrt((height * width) / QWEN_MAX_PIXELS)
        h_bar = math.floor(height / beta / QWEN_FACTOR) * QWEN_FACTOR
        w_bar = math.floor(width / beta / QWEN_FACTOR) * QWEN_FACTOR
    elif h_bar * w_bar < QWEN_MIN_PIXELS:
        beta = math.sqrt(QWEN_MIN_PIXELS / (height * width))
        h_bar = math.ceil(height * beta / QWEN_FACTOR) * QWEN_FACTOR
        w_bar = math.ceil(width * beta / QWEN_FACTOR) * QWEN_FACTOR
    if (h_bar, w_bar) == (height, width):
        return image
    x = torch.from_numpy(__import__("numpy").asarray(image).copy()).permute(2, 0, 1)[None].float() / 255.0
    x = F.interpolate(x, size=(h_bar, w_bar), mode="bilinear", align_corners=False)
    return Image.fromarray((x[0].permute(1, 2, 0).clamp(0, 1) * 255.0).round().byte().numpy())


@torch.no_grad()
def describe_face(qwen_path, image, device, seed):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    model = Qwen3VLForConditionalGeneration.from_pretrained(qwen_path, dtype=torch.bfloat16, device_map=device).eval()
    processor = AutoProcessor.from_pretrained(qwen_path)
    image = qwen_smart_resize(image)
    # ComfyUI qwen3vl template: "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{prompt}<|im_end|>\n<|im_start|>assistant\n"
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": FACE_DETAILS_INSTRUCTION}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    expected = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" + FACE_DETAILS_INSTRUCTION + "<|im_end|>\n<|im_start|>assistant\n"
    if text != expected:
        raise RuntimeError(f"Qwen chat template differs from ComfyUI's:\n{text!r}\nvs\n{expected!r}")
    inputs = processor(text=[text], images=[image], do_resize=False, return_tensors="pt").to(model.device)
    torch.manual_seed(seed)
    output = model.generate(**inputs, **FACE_DETAILS_SAMPLING)
    generated = output[0, inputs["input_ids"].shape[1] :]
    return processor.decode(generated, skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--head_image", required=True)
    parser.add_argument("--guide_video", required=True, help="body video, later passed as --guide_video_path")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--qwen_path", default="/afs-mt/shanhai-ai/zhouyang/model_weights/Qwen3-VL-4B-Instruct")
    parser.add_argument("--duration", type=float, default=10.0, help="workflow 'Float (Duration)', seconds")
    parser.add_argument("--box", type=int, nargs=2, default=[1024, 1024], metavar=("W", "H"), help="ResolutionSelector box (workflow: 1:1, 1 MP)")
    parser.add_argument("--size", type=int, nargs=2, default=None, metavar=("H", "W"), help="override the target canvas")
    parser.add_argument("--face_details", default=None, help="skip Qwen and use this description")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=FACE_DETAILS_SEED)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    src_w, src_h, fps, src_frames = probe_video(args.guide_video)
    if args.size:
        height, width = args.size
    else:
        width, height = fit_canvas(src_w, src_h, *args.box)
    if width % CANVAS_MULTIPLE or height % CANVAS_MULTIPLE:
        raise ValueError(f"canvas must be a multiple of {CANVAS_MULTIPLE}, got {width}x{height}")
    available = int(src_frames * FPS / fps)  # frames after resampling to 24 fps
    cap = workflow_frame_cap(args.duration)
    # The workflow loads min(cap, available) frames.  For clips shorter than the cap ComfyUI would snap the
    # target length up while the guide crops down (leaving an unguided tail); keep the target fully guided instead.
    num_frames = cap if available >= cap else trim_17k5(available)
    if num_frames < 22:
        raise ValueError(f"guide video too short: {available} frames at 24 fps")

    head = ImageOps.exif_transpose(Image.open(args.head_image)).convert("RGB")
    padded = pad_to_canvas(head, width, height)
    padded_path = os.path.join(args.out_dir, "head_ref_padded.png")
    padded.save(padded_path)

    if args.face_details is None:
        face_details = describe_face(args.qwen_path, padded, args.device, args.seed)
    else:
        face_details = args.face_details
    prompt = build_headswap_prompt(face_details)
    with open(os.path.join(args.out_dir, "face_details.txt"), "w") as f:
        f.write(face_details)
    prompt_path = os.path.join(args.out_dir, "prompt.txt")
    with open(prompt_path, "w") as f:
        f.write(prompt)
    info = {
        "head_image": os.path.abspath(args.head_image),
        "image_path": os.path.abspath(padded_path),
        "guide_video_path": os.path.abspath(args.guide_video),
        "prompt_path": os.path.abspath(prompt_path),
        "size": [height, width],
        "num_frames": num_frames,
        "guide_source": {"width": src_w, "height": src_h, "fps": fps, "frames": src_frames, "frames_at_24fps": available},
        "face_details": face_details,
    }
    with open(os.path.join(args.out_dir, "inputs.json"), "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"\n--image_path {padded_path} --guide_video_path {args.guide_video} --size {height} {width} --num_frames {num_frames} --prompt \"$(cat {prompt_path})\"")


if __name__ == "__main__":
    main()
