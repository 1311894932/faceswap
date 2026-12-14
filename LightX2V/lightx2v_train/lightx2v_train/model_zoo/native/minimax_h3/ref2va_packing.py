"""Ref2VA packed-sequence geometry for training the MiniMax-H3 ``transformer_ref`` partition.

Training has to hand the transformer exactly what the Diffusers ``ref2va`` inference blocks hand it, so the layout and
the per-row timesteps are produced by *calling* those blocks' own static builders rather than re-deriving them:

* ``MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence``: ``[text | reference blocks | target audio |
  target video]`` plus the fp64 rotary grid; the reference order advances the shared audio/video rotary clock.
* ``MiniMaxH3SetTimestepsStep.build_row_timesteps``: generated rows on their own schedule, visual conditioning rows
  pinned at ``max(t, 0.999)``, reference soundtracks at ``t = 1`` (clean).

What is reproduced by hand is the arithmetic of ``MiniMaxH3Ref2VAPrepareConditionLatentsStep`` /
``MiniMaxH3Ref2VAPrepareLatentsStep``: each visual condition is mixed with its own noise at ``t = 0.999``
(``MiniMaxH3Scheduler.scale_noise``), patchified per condition (references are encoded at their own resolutions), and
the conditioning rows are packed *in front of* the generated rows on both streams.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from .packing import (
    AUDIO_CHANNELS,
    AUDIO_TAG,
    TEXT_TAG,
    VIDEO_TAG,
    _ROPE_FRAME_RESCALE,
    _ROPE_FRAMES_PER_LATENT,
    _spatial_grid,
    _temporal_grid,
)

# MiniMaxH3ModularPipeline.keyframe_noise_aug: the `t` a visual conditioning anchor is held at.
KEYFRAME_NOISE_AUG = 0.999
# MiniMaxH3ModularPipeline: reference soundtracks condition clean.
CONDITION_AUDIO_TIMESTEP = 1.0


@dataclass(frozen=True)
class MiniMaxH3Guide:
    """One guide clip's packed geometry (ComfyUI ``MiniMaxH3AddGuide``).

    A guide is a clean clip anchored on the *target* timeline: it gets no span of its own on the rotary clock and is
    not shown to the text encoder. Its rows reuse the target video/audio positions starting at ``frame_index`` (pixel
    frames at 24 fps) with the target's spatial grid, so a frame-0 guide covering the whole clip has exactly the
    target's position ids. Geometry comes from the encoded latents, like a reference's.
    """

    num_latent_frames: int
    latent_height: int
    latent_width: int
    num_audio_latents: int
    frame_index: int = 0

    @classmethod
    def from_latents(cls, video, audio, frame_index=0):
        """From a cached guide: ``video`` ``(1, C, F, H, W)`` and ``audio`` ``(2 * n_latents, audio_channels)``."""
        return cls(
            int(video.shape[2]),
            int(video.shape[3]),
            int(video.shape[4]),
            int(audio.shape[0]) // AUDIO_CHANNELS,
            int(frame_index),
        )


def _frame_position_grid(latent_height: int, latent_width: int, patch_h: int, patch_w: int):
    """The reference implementation's spatial grid: ``np.linspace(..., endpoint=False) * 32`` per axis."""
    sqrt_area = float(np.sqrt(latent_height * latent_width))
    height_grid = _spatial_grid(latent_height, patch_h, sqrt_area)
    width_grid = _spatial_grid(latent_width, patch_w, sqrt_area)
    grids = torch.meshgrid(height_grid, width_grid, indexing="ij")
    return torch.stack([grid.reshape(-1) for grid in grids], dim=-1), width_grid


def _fill_audio_positions(position_ids, rows, num_audio_latents, rotary_time, width_grid):
    """One channel-major audio block: no height coordinate, pinned to the width grid's two extremes."""
    time = rotary_time + torch.arange(num_audio_latents, dtype=torch.float64)
    position_ids[rows, 0] = time.repeat(AUDIO_CHANNELS)
    position_ids[rows, 2] = torch.cat(
        (
            torch.full((num_audio_latents,), float(width_grid[0]), dtype=torch.float64),
            torch.full((num_audio_latents,), float(width_grid[-1]), dtype=torch.float64),
        )
    )


def _temporal_span(num_latent_frames: int) -> float:
    """Sequential fp64 sum, as the reference advances the clock (not the numpy pairwise sum)."""
    return sum(_ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)] for index in range(num_latent_frames))


def _diffusers_ref2va():
    try:
        from diffusers.modular_pipelines.minimax_h3.before_denoise import (
            MiniMaxH3Ref2VAPrepareLayoutStep,
            MiniMaxH3SetTimestepsStep,
            patchify_video_latents,
        )
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
            MINIMAX_H3_AUDIO_CHANNELS,
            MINIMAX_H3_AUDIO_TAG,
            MINIMAX_H3_VIDEO_TAG,
        )
    except ImportError as exc:
        raise ImportError("MiniMax-H3 ref2va training requires a Diffusers build with the minimax_h3 modular pipeline.") from exc
    return SimpleNamespace(
        layout_step=MiniMaxH3Ref2VAPrepareLayoutStep,
        timesteps_step=MiniMaxH3SetTimestepsStep,
        patchify=patchify_video_latents,
        audio_channels=MINIMAX_H3_AUDIO_CHANNELS,
        audio_tag=MINIMAX_H3_AUDIO_TAG,
        video_tag=MINIMAX_H3_VIDEO_TAG,
    )


@dataclass(frozen=True)
class MiniMaxH3Ref2VALayout:
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor
    num_condition_video_rows: int
    num_condition_audio_rows: int

    def to(self, device):
        return MiniMaxH3Ref2VALayout(
            position_ids=self.position_ids.to(device),
            token_tags=self.token_tags.to(device),
            video_indices=self.video_indices.to(device),
            audio_indices=self.audio_indices.to(device),
            text_indices=self.text_indices.to(device),
            num_condition_video_rows=self.num_condition_video_rows,
            num_condition_audio_rows=self.num_condition_audio_rows,
        )


def reference_stubs(kinds, has_audio):
    """The packing only reads each reference's modality and whether it carries a soundtrack."""
    if len(kinds) != len(has_audio):
        raise ValueError(f"ref2va kinds and has_audio must align, got {len(kinds)} and {len(has_audio)}.")
    for kind in kinds:
        if kind not in {"image", "video", "audio"}:
            raise ValueError(f"A ref2va reference must be 'image', 'video' or 'audio', got {kind!r}.")
    return [SimpleNamespace(kind=str(kind), has_audio=bool(audio)) for kind, audio in zip(kinds, has_audio)]


def build_ref2va_layout(
    text_token_tags,
    kinds,
    has_audio,
    condition_latents,
    audio_condition_latents,
    num_latent_frames,
    latent_height,
    latent_width,
    num_audio_latents,
    patch_size,
    guides=(),
) -> MiniMaxH3Ref2VALayout:
    """Build the ref2va layout; only the latents' shapes are read, so meta tensors do.

    Without ``guides`` this is Diffusers' own builder (``MiniMaxH3Ref2VAPrepareLayoutStep.build_ref2va_packed_sequence``),
    i.e. ``[text | references | target audio | target video]``. With guides it is a port of LightX2v-Comfyui's
    ``build_ref2av_packed_sequence`` -- Diffusers' ref2va blocks have no guide concept -- laid out as
    ``[text | guides | references | target audio | target video]``; ``check_guide_layout.py`` compares the two.
    """
    if guides:
        return build_guide_layout(
            text_token_tags,
            kinds,
            has_audio,
            condition_latents,
            audio_condition_latents,
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            patch_size,
            guides,
        )
    d = _diffusers_ref2va()
    shape_only = lambda tensors: [torch.empty(tuple(t.shape), device="meta") for t in tensors]  # noqa: E731
    (
        position_ids,
        token_tags,
        video_indices,
        audio_indices,
        text_indices,
        num_condition_video_rows,
        num_condition_audio_rows,
    ) = d.layout_step.build_ref2va_packed_sequence(
        text_token_tags.detach().to("cpu", torch.long).flatten(),
        reference_stubs(kinds, has_audio),
        shape_only(condition_latents),
        shape_only(audio_condition_latents),
        int(num_latent_frames),
        int(latent_height),
        int(latent_width),
        int(num_audio_latents),
        tuple(int(p) for p in patch_size),
        d.audio_channels,
        d.audio_tag,
        d.video_tag,
    )
    return MiniMaxH3Ref2VALayout(
        position_ids, token_tags, video_indices, audio_indices, text_indices, int(num_condition_video_rows), int(num_condition_audio_rows)
    )


def build_guide_layout(
    text_token_tags,
    kinds,
    has_audio,
    condition_latents,
    audio_condition_latents,
    num_latent_frames,
    latent_height,
    latent_width,
    num_audio_latents,
    patch_size,
    guides,
) -> MiniMaxH3Ref2VALayout:
    """``[text | guides | references | target audio | target video]`` with every guide on the target timeline.

    Port of LightX2v-Comfyui ``packing_ref2av.build_ref2av_packed_sequence``: the target origin is set by the
    references alone, a guide is anchored at ``target_origin + 5/3 * frame_index`` and reuses the target's spatial
    grid, and the guides come first in both index lists. Only latents' shapes are read.
    """
    _, patch_h, patch_w = (int(p) for p in patch_size)
    num_text_tokens = int(text_token_tags.shape[0])
    num_target_video_rows = num_latent_frames * (latent_height // patch_h) * (latent_width // patch_w)
    num_target_audio_rows = num_audio_latents * AUDIO_CHANNELS

    visual = [tuple(int(v) for v in tensor.shape[2:5]) for tensor in condition_latents]
    reference_audio_rows = [int(tensor.shape[0]) for tensor in audio_condition_latents]

    # One entry per reference, in packed order: (kind, (latent frames, h, w) or None, audio rows).
    specs = []
    visual_index = audio_index = 0
    for kind, with_audio in zip(kinds, has_audio):
        if kind == "image":
            specs.append(("image", visual[visual_index], 0))
            visual_index += 1
        elif kind == "audio":
            specs.append(("audio", None, reference_audio_rows[audio_index]))
            audio_index += 1
        elif kind == "video":
            rows = reference_audio_rows[audio_index] if with_audio else 0
            audio_index += int(bool(with_audio))
            specs.append(("video", visual[visual_index], rows))
            visual_index += 1
        else:
            raise ValueError(f"A ref2va reference must be 'image', 'video' or 'audio', got {kind!r}.")

    reference_video_rows = sum(frames * (height // patch_h) * (width // patch_w) for kind, geometry, _ in specs if kind != "audio" for frames, height, width in (geometry,))
    reference_audio_total = sum(rows for _, _, rows in specs)
    guide_video_rows = [guide.num_latent_frames * (guide.latent_height // patch_h) * (guide.latent_width // patch_w) for guide in guides]
    guide_audio_rows = [guide.num_audio_latents * AUDIO_CHANNELS for guide in guides]
    sequence_length = (
        num_text_tokens
        + sum(guide_video_rows)
        + sum(guide_audio_rows)
        + reference_video_rows
        + reference_audio_total
        + num_target_audio_rows
        + num_target_video_rows
    )

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)
    target_frame_grid, target_width_grid = _frame_position_grid(latent_height, latent_width, patch_h, patch_w)

    # Where the target timeline starts. A guide does not move it; the reference loop below advances to the same value.
    target_origin = float(num_text_tokens)
    for kind, geometry, rows in specs:
        if kind == "image":
            target_origin += 1.0
        elif kind == "audio":
            target_origin += float(rows) / AUDIO_CHANNELS
        else:
            target_origin += max(float(rows) / AUDIO_CHANNELS, _temporal_span(geometry[0]))

    video_indices, audio_indices = [], []
    cursor = num_text_tokens

    target_video_frames = sum(_ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)] for index in range(num_latent_frames))
    for guide, num_video_rows, num_guide_audio_rows in zip(guides, guide_video_rows, guide_audio_rows):
        if (guide.latent_height, guide.latent_width) != (latent_height, latent_width):
            raise ValueError(
                f"A MiniMax-H3 guide latent must match the target grid {latent_height}x{latent_width}, "
                f"got {guide.latent_height}x{guide.latent_width}"
            )
        guide_frames = sum(_ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)] for index in range(guide.num_latent_frames))
        if guide.frame_index < 0 or guide.frame_index + guide_frames > target_video_frames:
            raise ValueError(
                f"A {guide_frames}-frame MiniMax-H3 guide at frame {guide.frame_index} does not fit in the "
                f"{target_video_frames}-frame target"
            )
        anchor_time = target_origin + _ROPE_FRAME_RESCALE * guide.frame_index
        if num_video_rows:
            rows = slice(cursor, cursor + num_video_rows)
            cursor = rows.stop
            video_indices.append(torch.arange(rows.start, rows.stop))
            frame_time = _temporal_grid(guide.num_latent_frames, anchor_time)
            position_ids[rows, 0] = frame_time.repeat_interleave(target_frame_grid.shape[0])
            position_ids[rows, 1:] = target_frame_grid.repeat(guide.num_latent_frames, 1)
        if num_guide_audio_rows:
            rows = slice(cursor, cursor + num_guide_audio_rows)
            cursor = rows.stop
            audio_indices.append(torch.arange(rows.start, rows.stop))
            _fill_audio_positions(position_ids, rows, guide.num_audio_latents, anchor_time, target_width_grid)

    rotary_time = float(num_text_tokens)
    for kind, geometry, num_audio_rows in specs:
        if kind == "image":
            num_latent_frames_, height, width = geometry
            rows = slice(cursor, cursor + num_latent_frames_ * (height // patch_h) * (width // patch_w))
            cursor = rows.stop
            video_indices.append(torch.arange(rows.start, rows.stop))
            frame_grid, _ = _frame_position_grid(height, width, patch_h, patch_w)
            position_ids[rows, 0] = rotary_time
            position_ids[rows, 1:] = frame_grid
            # An image is one frame and takes one integer rotary slot, not a latent frame's 5/3 units.
            rotary_time += 1.0
        elif kind == "audio":
            rows = slice(cursor, cursor + num_audio_rows)
            cursor = rows.stop
            audio_indices.append(torch.arange(rows.start, rows.stop))
            _fill_audio_positions(position_ids, rows, num_audio_rows // AUDIO_CHANNELS, rotary_time, target_width_grid)
            rotary_time += float(num_audio_rows // AUDIO_CHANNELS)
        else:
            num_latent_frames_, height, width = geometry
            audio_rows = slice(cursor, cursor + num_audio_rows)
            video_rows = slice(audio_rows.stop, audio_rows.stop + num_latent_frames_ * (height // patch_h) * (width // patch_w))
            cursor = video_rows.stop
            audio_indices.append(torch.arange(audio_rows.start, audio_rows.stop))
            video_indices.append(torch.arange(video_rows.start, video_rows.stop))
            frame_grid, width_grid = _frame_position_grid(height, width, patch_h, patch_w)
            _fill_audio_positions(position_ids, audio_rows, num_audio_rows // AUDIO_CHANNELS, rotary_time, width_grid)
            frame_time = _temporal_grid(num_latent_frames_, rotary_time)
            position_ids[video_rows, 0] = frame_time.repeat_interleave(frame_grid.shape[0])
            position_ids[video_rows, 1:] = frame_grid.repeat(num_latent_frames_, 1)
            rotary_time += max(float(num_audio_rows // AUDIO_CHANNELS), _temporal_span(num_latent_frames_))

    if rotary_time != target_origin:
        raise AssertionError(f"MiniMax-H3 target origin mismatch: {rotary_time} != {target_origin}")
    audio_start = cursor
    video_start = audio_start + num_target_audio_rows
    _fill_audio_positions(position_ids, slice(audio_start, video_start), num_audio_latents, rotary_time, target_width_grid)
    frame_time = _temporal_grid(num_latent_frames, rotary_time)
    position_ids[video_start:, 0] = frame_time.repeat_interleave(target_frame_grid.shape[0])
    position_ids[video_start:, 1:] = target_frame_grid.repeat(num_latent_frames, 1)

    video_indices = torch.cat(video_indices + [torch.arange(video_start, sequence_length)])
    audio_indices = torch.cat(audio_indices + [torch.arange(audio_start, video_start)])
    text_indices = torch.arange(num_text_tokens)
    token_tags = torch.empty(sequence_length, dtype=torch.long)
    # Built on CPU (position_ids above is CPU too) and moved to the model device by MiniMaxH3Ref2VALayout.to;
    # text_token_tags arrives on the model device (prepare_text_condition), so convert like build_ref2va_layout does.
    token_tags[text_indices] = text_token_tags.detach().to("cpu", torch.long).flatten()
    token_tags[audio_indices] = AUDIO_TAG
    token_tags[video_indices] = VIDEO_TAG
    return MiniMaxH3Ref2VALayout(
        position_ids,
        token_tags,
        video_indices,
        audio_indices,
        text_indices,
        int(sum(guide_video_rows) + reference_video_rows),
        int(sum(guide_audio_rows) + reference_audio_total),
    )


def sigma_to_timestep(sigma) -> float:
    """H3's clean-ward ``t = 1 - sigma``, subtracted in float32 like the published scheduler."""
    return float((1.0 - torch.as_tensor(sigma, dtype=torch.float32)).item())


def build_ref2va_row_timesteps(layout: MiniMaxH3Ref2VALayout, video_timestep: float, audio_timestep: float):
    """Per-row timesteps exactly as ``MiniMaxH3SetTimestepsStep`` builds them for one denoising step."""
    d = _diffusers_ref2va()
    return d.timesteps_step.build_row_timesteps(
        layout.video_indices.cpu(),
        layout.audio_indices.cpu(),
        layout.num_condition_video_rows,
        layout.num_condition_audio_rows,
        int(layout.text_indices.numel()),
        float(video_timestep),
        float(audio_timestep),
        max(float(video_timestep), KEYFRAME_NOISE_AUG),
        CONDITION_AUDIO_TIMESTEP,
    )


def noise_condition_rows(condition_latents, noises, patch_size, noise_aug: float = KEYFRAME_NOISE_AUG) -> torch.Tensor:
    """Noise every visual condition to ``t = noise_aug`` and patchify it, in packed order -> ``(rows, C * prod(patch))``.

    Same arithmetic as ``MiniMaxH3Scheduler.scale_noise(sample, t, noise) = t * sample + (1 - t) * noise`` with ``t``
    materialized in the sample's dtype.
    """
    d = _diffusers_ref2va()
    if len(condition_latents) != len(noises):
        raise ValueError(f"Got {len(condition_latents)} visual conditions but {len(noises)} noise tensors.")
    rows = []
    for condition, noise in zip(condition_latents, noises):
        t = torch.tensor(noise_aug, dtype=condition.dtype, device=condition.device)
        noised = t * condition + (1.0 - t) * noise.to(condition.dtype)
        rows.append(d.patchify(noised, tuple(int(p) for p in patch_size)))
    return torch.cat(rows)


__all__ = [
    "CONDITION_AUDIO_TIMESTEP",
    "KEYFRAME_NOISE_AUG",
    "MiniMaxH3Ref2VALayout",
    "build_ref2va_layout",
    "build_ref2va_row_timesteps",
    "noise_condition_rows",
    "reference_stubs",
    "sigma_to_timestep",
]
