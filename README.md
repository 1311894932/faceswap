# H3 head swap — standalone inference

Put a chosen identity's head on a source video. One command in, one video out, **no dependency on any
other checkout**: the LightX2V inference stack is vendored under `lightx2v/`, the three pipeline steps
under `headswap/`.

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
setup_env.sh             lays a venv over an existing torch env and checks every runtime requirement
example.sh               one ready-to-run invocation (smoke pair on this machine)
headswap/                the pipeline steps (unchanged from the training-side tools)
  batch_headswap_prepare.py   crop/resize source, pad the head reference, write the prompt
  batch_headswap_infer.py     29-step rectified-flow sampling with H3 + the LoRA merged in
  batch_headswap_post.py      mux to 24 fps, write result.mp4 / headswap_24fps.mp4
lightx2v/                vendored inference stack (models, samplers, ops)
  utils/pyav_compat.py        reads frame rotation on PyAV both before and after 13
lightx2v_platform/       vendored platform layer (cuda; musa/rocm/npu backends kept for registry parity)
tests/                   unittest suite for the port's compatibility shims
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

- **One** NVIDIA GPU with 48 GB. This port was set up against an L40S (48 GB, sm89) in a node with
  1 TB host RAM; the larger the host the better, since both big models live there between blocks.
- A torch env that already has: a CUDA build of `torch`, `flash-attn 2.x`, `av` (PyAV), `cv2`, and
  `transformers >= 4.57` (the prepare step calls `Qwen3VLForConditionalGeneration`; older releases
  predate Qwen3-VL). `setup_env.sh` layers a venv on such an env and adds the one package the stack
  still needs, `loguru`:

  ```bash
  BASE_PYTHON=/opt/conda/envs/causvid/bin/python bash setup_env.sh
  ```

  It also checks every requirement above and reports what the base env is missing.
  `gguf` and `prometheus_client` are **not** needed: only GGUF-quantized checkpoints and the metrics
  server use them, and both import paths now degrade cleanly when they are absent.
- H3 weights and the Qwen3-VL-4B face describer are **hardcoded absolute paths** at the top of
  `infer_headswap.py` (`MODEL_PATH`, `QWEN_PATH`, `FFMPEG_DIR`); the same absolute defaults are
  literals in the three step scripts. They no longer read `MODEL_PATH` / `QWEN_PATH` / `FFMPEG_BIN`
  from the environment, so a stale shell variable from another machine cannot redirect them.
  Current values: `/afs-mt/shanhai-ai/zhouyang/model_weights/MiniMax-H3` and
  `/afs-mt/shanhai-ai/zhouyang/model_weights/Qwen3-VL-4B-Instruct`.
- `ffmpeg` and `ffprobe` on `PATH` — the prepare step calls them by bare name. `--ffmpeg-dir`
  points at a directory that has them (default `/opt/conda/bin`).
- PyAV 13 removed `VideoFrame.rotation` (rotation moved into `DISPLAYMATRIX` side data).
  `lightx2v/utils/pyav_compat.py` reads either form, so both old and new PyAV work; see
  `tests/test_pyav_compat.py`.

## GPU memory: both big models are bigger than the card

| component | BF16 size | 48 GB card |
|---|---|---|
| H3 DiT (`transformer_ref`, ref2av) | 62 GB | does not fit |
| Qwen3-VL conditioner (H3 `text_encoder`) | 63 GB | does not fit |
| video VAE + audio VAE | 9.8 GB | fits |
| face-description Qwen3-VL-4B (prepare step only) | 8 GB | fits |

`--offload block` (default) streams both big models from pinned host memory, one **block** at a time:
two device slots are allocated, the next block is prefetched on a side stream while the current one
computes, and the slots are then swapped. Peak device residency is therefore two DiT blocks (~2.4 GB)
plus the VAE — not 62 GB. The conditioner streams the same way through two ping-pong layer buffers
(one layer ≈ 1.3 GB), keeping its math on the caller stream so its numerics match the resident path.

The price is H2D traffic: every sampling step pushes the whole 62 GB transformer across PCIe again.
Measured on one L40S with a 22-frame clip: ~4.2–4.6 s per DiT step (transfer overlapped with compute),
2.2 s for the VAE decode. A 29-step clip therefore costs minutes rather than the ~1–2 min the S5000 took.

Load time is separate. Two things dominate it on this box, both from pinned-memory allocation running
at ~170 MB/s rather than from disk:

- The conditioner keeps its host copy as a read-only **mapping** of the checkpoint
  (`text_encoder_host_pinned: false`, the default here) instead of re-pinning 63 GB. Pinned it took
  ~7 minutes; mapped the 11 shards load in about a second, and the pages stay reclaimable by the OS.
- The DiT still re-pins its 62 GB after the LoRA merge (`_apply_weights` walks the generic per-tensor
  loader), which is ~2.5–5.5 minutes. That is why "Load models" reports ~257 s rather than the ~40 s
  the raw shard reads take.


`--offload model` keeps the whole transformer on the device during sampling — only for 80 GB+ cards;
`--offload none` runs fully resident. Both are for benchmarking the offload cost, not for a 48 GB card.
The conditioner is always block-offloaded so it can hand its memory back to the VAE.

The VAE (9.8 GB) stays resident because it fits next to the two DiT block slots. If a long clip OOMs in
the decode rather than in sampling, move it too (`"vae_cpu_offload": true`) or set
`"vae_decode_tile_shape"` in `--config-json`.

`cpu_offload=true` requires either the offline AdaLN cache or `allow_online_adaln_offload=true`; the
grid uses the online path (AdaLN is recomputed from each block's own `adaln_proj`, a few percent
slower). The offline cache builder (`tools/cache_minimax_h3_adaln/`) is not part of this checkout, and
its cache is keyed by model variant, `infer_steps` and the flow shifts, so it would have to match the
config exactly.

Attention: the recipe was evaluated with `flash_attn3`, which is Hopper-only. On sm89 the config
template uses `flash_attn2` (`flash-attn 2.7.x`); `rms_type` is `torch_native` because `sgl-kernel`
is not installed.

One GPU per run (`--gpu` sets `CUDA_VISIBLE_DEVICES`); two runs can share a node on different cards.

## Verified run on one L40S

`bash example.sh` with `GPU=3`, one L40S (sm89, 46 GB), per-block offload on both models. This is the
reference run for the timings quoted above.

Inputs (committed under `examples/case1/`):

| | |
|---|---|
| source video | `examples/case1/input/input.mp4` — 1280×720, 25 fps, 36 frames |
| head reference | `examples/case1/input/1.png` |
| LoRA | `weights/pytorch_lora_weights.safetensors`, `--strength 2.0`, alpha 128 |
| sampling | 29 steps, seed 42, `--num-frames auto` |

`auto` takes 22 frames (17k+5) from a 36-frame clip; the prepare step center-crops to 1024×576 and the
guide is re-timed to 24 fps.

Timing (wall clock, `EXIT=0`):

| stage | time |
|---|---|
| **total** | **941 s (15 min 41 s)** |
| prepare: Qwen3-VL-4B load + face description | ~180 s |
| infer step, total | 724 s |
| ├ load models: LoRA merge (312 layers) + DiT re-fill | 431.5 s |
| └ request pipeline | 287.1 s |
| &nbsp;&nbsp;&nbsp;├ text encode (conditioner streamed layer by layer) | ~159 s |
| &nbsp;&nbsp;&nbsp;├ **DiT sampling, 29 steps** | **126.0 s → 4.35 s/step** |
| &nbsp;&nbsp;&nbsp;└ VAE decode | ~2 s |
| post: 24 fps mux + preview | ~5 s |

Outputs of that run:

| file | content |
|---|---|
| `headswap_24fps.mp4` | the swap, 1024×576, 22 frames, 24 fps |
| `result.mp4` | same frames re-timed to the source's 25 fps |
| `preview.jpg` | source frames (top) against swapped frames (bottom) |
| `meta.json` | every path and setting, including the prompt |

Quality check on that run, mean absolute pixel difference against the source (0–255 scale):

| region | diff |
|---|---|
| whole frame | 9.39 |
| head box (upper-middle 60% × 60%) | 13.34 |
| background | 7.44 |

The head changes about twice as much as the background, which is what a successful swap at strength
2.0 looks like; `preview.jpg` confirms the identity changed while pose, lighting and background hold.

Two caveats about the numbers: the load stage is the noisy one. The same command took 394 s end to end
on a quiet node (load 257 s) and 941 s here, where the host was carrying load average 28–46 from other
tenants — the 62 GB re-pin is host-memory bound. Sampling itself held at 4.19–4.37 s per step across
runs. Only 22-frame / 29-step clips have been measured; longer clips cost proportionally more per step
and have not been timed.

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
- `--num-frames auto` probes the clip and takes the largest legal H3 length (17k+5) that fits.
  Sampling costs ~4.2–4.4 s per step for a 22-frame clip on one L40S — the 62 GB transformer is
  re-streamed every step — and grows with the token count; the VAE decode adds ~2 s.
- `--config-json` swaps in a different sampling recipe (steps, flow shifts, attn backend).
- There is no identity metric in this script: verify a new checkpoint by eye or with an embedding
  comparison before trusting it in a pipeline.

## Provenance

`lightx2v/` and `lightx2v_platform/` are copied verbatim from the LightX2V-Comfyui tree (Apache
License 2.0, see `LICENSE`); they are the same vendored code that ran on the MUSA machine — only the
CLI/platform env and the config template were retargeted. `headswap/` is the head-swap pipeline from
the same tree. Keep the license and a note of the upstream commit when publishing this repository.
