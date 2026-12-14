# H3 head swap — standalone inference

Put a chosen identity's head on a source video. One command in, one video out, **no dependency on any
other checkout**: the LightX2V inference stack is vendored under `lightx2v/`, the three pipeline steps
under `tools/minimax_h3_guide/`.

```bash
python infer_headswap.py \
  --video clip.mp4 \
  --head-image head.png \
  --lora ckpt-000001000/pytorch_lora_weights.safetensors \
  --out runs/demo
```

`runs/demo/<pair_id>/headswap_24fps.mp4` is the result.

## Layout

```
infer_headswap.py        CLI entry point: builds a one-pair manifest + config, runs the three steps
                         (stands in for scripts/minimax_h3/batch_headswap_musa.sh upstream)
tools/minimax_h3_guide/  the pipeline steps — same path, same file names as upstream, so `diff -r` works
  batch_headswap_prepare.py   crop/resize source, pad the head reference, write the prompt
  batch_headswap_infer.py     29-step rectified-flow sampling with H3 + the LoRA merged in
  batch_headswap_post.py      mux to 24 fps, write result.mp4 / headswap_24fps.mp4
  headswap_prompt.py          prompt template + the Qwen3-VL face-description instruction
  prepare_headswap_inputs.py  canvas fitting / padding helpers imported by the runner
lightx2v/                vendored inference stack (models, samplers, ops)
lightx2v_platform/       vendored platform layer (musa)
LICENSE                  Apache License 2.0, from the upstream LightX2V project
```

## The one setting that decides whether anything happens: `--strength`

Measured on a checkpoint trained at `alpha 128 / rank 256`, 8 test cases, mean absolute difference
inside the head box vs the source video (0–255 scale):

| `--strength` | head-box diff | what you get |
|---|---|---|
| 1.0 | 2.2 – 4.9 | pixel copy of the source, face unchanged |
| **2.0** | **12 – 48** | identity changes, background and motion intact |
| 3.0 | — | ghosting starts |
| ≥ 4.0 | — | frames degrade into noise |

**Use 2.0.** The trained adapter is too weak at 1.0 to override the base model's habit of reproducing
the conditioning video; past ~3.0 it breaks rather than swaps. Re-check the window with
`--strength 1.5 / 2.0 / 2.5` when you change checkpoints, rank or alpha — it moves with them.
`strength` is applied when the weights are merged, so it is a load-time setting, not a sampling one.

## Requirements

- MUSA machine and the Python env used for training: `torch 2.9.1`, `torch_musa 2.9.1`, driver 5.2.0
  (`/mnt/shanhai-ai/conda/miniforge3/envs/zy`).
- H3 weights (`MODEL_PATH`, default `/mnt/shanhai-ai/zhouyang/model_weights/MiniMax-H3`) and
  Qwen3-VL-4B-Instruct for the face description that goes into the prompt (`QWEN_PATH`).
- `ffmpeg` and `ffprobe` on `PATH` — the prepare step calls them by bare name. Many cluster images do
  not ship them in `/usr/bin`; `--ffmpeg-dir` / `FFMPEG_BIN` points at a directory that has them.

No offline AdaLN cache is needed. The sampler computes AdaLN per step (`use_adaln_cache: false` in the
generated config); the 1.9 GB persistent cache under the training tree is a bulk-render optimisation
for the data pipeline, not something single-shot inference should depend on. If you ever want it, the
builder is `tools/cache_minimax_h3_adaln/` in the upstream tree — it is not vendored here — and the
cache is keyed by model variant, `infer_steps` and the flow shifts, so it has to match the config.

One GPU per run (`--gpu` sets `MUSA_VISIBLE_DEVICES`); two runs can share a node on different cards.

## Outputs

```
<out>/
  <pair_id>/
    headswap_24fps.mp4   the swapped video
    result.mp4           same, muxed
    input.mp4            source video at canvas size
    guide.mp4            the same frames at 24 fps — what the model was conditioned on
    head.png             the padded head reference actually used
    meta.json            every path and setting of the run (LoRA path, strength, seed, config)
  manifest.jsonl         one line per pair, consumed by the infer step
  logs/{prepare,infer,post}.log
  _work/{pairs.json,config.json}
```

A run is reproducible from its own `meta.json`.

## Notes

- A tight, front-facing head crop works best for `--head-image`; the prepare step pads it to the
  canvas and asks Qwen3-VL for the description used in the prompt.
- `--num-frames auto` probes the clip and takes the largest legal H3 length (17k+5) that fits;
  a long clip costs time linearly (~1–2 min for 56 frames on one S5000).
- `--config-json` swaps in a different sampling recipe (steps, flow shifts, attn backend).
- There is no identity metric in this script: verify a new checkpoint by eye or with an embedding
  comparison before trusting it in a pipeline.

## Provenance

`lightx2v/`, `lightx2v_platform/` and `tools/minimax_h3_guide/` are copied verbatim from the
LightX2V-Comfyui tree (Apache License 2.0, see `LICENSE`); the vendored files can be checked with a
plain `diff -r` against that tree. Keep the license and a note of the upstream commit when publishing
this repository.
