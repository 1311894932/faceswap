"""Batch step 3/3 of the head-swap data run: write results back at A's frame rate + previews.

For every pair in <out_dir>/manifest.jsonl that has headswap_24fps.mp4:
  result.mp4    S: the H3 frames re-timed to A's fps (no re-sampling, no audio).  Same size, fps and frame count as
                input.mp4 (the GT, resized to the canvas by batch_headswap_prepare.py): frame i / pixel (x, y) of
                result.mp4 corresponds to frame i / pixel (x, y) of input.mp4.  A training sample is
                (cond = result.mp4, target = input.mp4); A's audio: the source clip's wav over [0, num_frames / fps).
  preview.jpg   row 1: head image | A frames (first / middle / last); row 2: B ref.png | S frames at the same indices
  compare.mp4   (--compare_video) A | S side by side at A's fps
  meta.json     pair entry + inputs.json + run info

    python tools/minimax_h3_guide/batch_headswap_post.py --out_dir OUT [--compare_video]
"""

import argparse
import json
import os
import subprocess

import cv2
import numpy as np


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                          "stream=r_frame_rate,nb_read_frames,width,height", "-of", "json", path],
                         check=True, capture_output=True, text=True).stdout  # fmt: skip
    s = json.loads(out)["streams"][0]
    return s["r_frame_rate"], int(s["nb_read_frames"]), int(s["width"]), int(s["height"])


def read_frames(path, indices):
    cap, out, i = cv2.VideoCapture(path), {}, 0
    want = set(indices)
    while len(out) < len(want):
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = frame
        i += 1
    cap.release()
    return [out[k] for k in indices]


def fit(img, w, h):
    """Letterbox img into w x h (black)."""
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w, 3), np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    canvas[y : y + r.shape[0], x : x + r.shape[1]] = r
    return canvas


def make_preview(pair_dir, info, n, path, tile_w=384):
    tile_h = round(tile_w * info["size"][0] / info["size"][1])
    idx = [0, n // 2, n - 1]
    a = read_frames(os.path.join(pair_dir, "input.mp4"), idx)
    s = read_frames(os.path.join(pair_dir, "result.mp4"), idx)
    head = fit(cv2.imread(os.path.join(pair_dir, "head.png")), tile_h, tile_h)
    ref_path = os.path.join(pair_dir, "ref.png")  # optional (B's 512 crop)
    ref = fit(cv2.imread(ref_path), tile_h, tile_h) if os.path.exists(ref_path) else np.zeros((tile_h, tile_h, 3), np.uint8)
    row1 = np.hstack([head] + [fit(f, tile_w, tile_h) for f in a])
    row2 = np.hstack([ref] + [fit(f, tile_w, tile_h) for f in s])
    for img, text in ((row1, "head image | A"), (row2, "B ref | S = head swap")):
        cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imwrite(path, np.vstack([row1, row2]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--config_json", default=None, help="recorded in meta.json")
    parser.add_argument("--seed", type=int, default=42, help="recorded in meta.json")
    parser.add_argument("--compare_video", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    with open(os.path.join(args.out_dir, "manifest.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    num_done = num_missing = 0
    for info in rows:
        pair_dir = os.path.dirname(info["save_result_path"])
        raw, result = info["save_result_path"], os.path.join(pair_dir, "result.mp4")
        if not os.path.exists(raw):
            num_missing += 1
            continue
        if os.path.exists(result) and not args.overwrite:
            num_done += 1
            continue
        rate, n_in, w_in, h_in = probe(info["input_video_path"])
        _, n_raw, w_raw, h_raw = probe(raw)
        if n_raw != info["num_frames"] or n_in != info["num_frames"] or (w_raw, h_raw) != (w_in, h_in):
            print(f"{info['pair_id']}: mismatch (input {n_in} frames {w_in}x{h_in}, H3 {n_raw} frames {w_raw}x{h_raw}, "
                  f"expected {info['num_frames']}), skipped")
            continue
        # Re-time, not re-sample: an input-side -r ignores the stored timestamps and assigns one 1/fps slot per decoded
        # frame, so frame i of result.mp4 is frame i of the H3 output.  (Output-side setpts / -r tricks dup/drop frames
        # at 50 fps: timestamp rounding on the 1/12288 time base and the AAC start offset.)
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-r", rate, "-i", raw, "-map", "0:v:0", "-frames:v", str(n_raw),
                        "-an", "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p", result], check=True)  # fmt: skip
        if probe(result)[1] != info["num_frames"]:
            raise RuntimeError(f"{result}: frame count changed while re-timing")
        make_preview(pair_dir, info, info["num_frames"], os.path.join(pair_dir, "preview.jpg"))
        if args.compare_video:
            subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", info["input_video_path"], "-i", result, "-filter_complex",
                            "[0:v][1:v]hstack=inputs=2", "-an",
                            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", os.path.join(pair_dir, "compare.mp4")],
                           check=True)  # fmt: skip
        with open(os.path.join(pair_dir, "pair.json")) as f:
            meta = json.load(f)
        meta["headswap"] = {
            **{k: v for k, v in info.items() if k not in ("pair_id",)},
            "result": os.path.abspath(result),
            "result_wh": [w_raw, h_raw],
            "fps": rate,
            "config_json": args.config_json,
            "seed": args.seed,
        }
        with open(os.path.join(pair_dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        num_done += 1
        print(f"{info['pair_id']}: result.mp4 {w_raw}x{h_raw} @ {rate}, {n_raw} frames")
    print(f"{num_done} pairs post-processed, {num_missing} without an H3 result yet")


if __name__ == "__main__":
    main()
