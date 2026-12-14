"""Flow-matching SFT for the MiniMax-H3 ``ref2va`` (omni-reference) task on ``transformer_ref``.

Per step, mirroring one denoising iteration of the Diffusers ``ref2va`` pipeline:

* target video/audio latents are noised at the shifted modality sigmas (same as T2AV SFT);
* every visual reference (image / video) is noised to ``t = 0.999`` with its own noise and packed, per condition,
  in front of the target video rows; reference soundtracks ride along clean in front of the target audio rows;
* the layout and the per-row timesteps come from the Diffusers ref2va builders (see ``native.minimax_h3.ref2va_packing``);
* the loss covers the generated rows only: conditioning rows are anchors, never targets.

The cache (``inputs.ref2va``) is produced by running the Diffusers ref2va setup / text-encoder / reference-encoder
blocks themselves, so references are normalized and encoded exactly as at inference.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn.functional as F

from lightx2v_train.model_capabilities import LossResult, SFTStepContext
from lightx2v_train.model_zoo.native.minimax_h3.ref2va_packing import (
    MiniMaxH3Guide,
    build_ref2va_layout,
    build_ref2va_row_timesteps,
    noise_condition_rows,
    sigma_to_timestep,
)

from .common import MiniMaxH3JointLatents
from .minimax_h3_flow_matching_capability import MiniMaxH3FlowMatchingCapability


def head_token_weight(window, latent_frames, latent_height, latent_width, patch_size, spatial_scale, weight):
    """Weight map over the supervised target-video tokens: ``weight`` inside the head window, 1 outside.

    ``window`` is ``(x0, y0, x1, y1)`` in condition-video pixels (canvas of ``<Picture 1>``); one video token covers
    ``spatial_scale * patch_h`` pixels vertically and ``spatial_scale * patch_w`` horizontally, and the target rows are
    patched frame-major, then height, then width (``MiniMaxH3FlowMatchingCapability._patchify_video``), so a static
    window is the same token rectangle on every frame.

    Returns ``(mask, weights)`` of shape ``(1, rows, 1)``, or ``(None, None)`` when the window maps to no token.
    """
    _, patch_h, patch_w = patch_size
    token_h = latent_height // patch_h
    token_w = latent_width // patch_w
    rows = latent_frames * token_h * token_w
    step_y = spatial_scale * patch_h
    step_x = spatial_scale * patch_w
    x0, y0, x1, y1 = (int(v) for v in window)
    tx0 = max(0, min(token_w, x0 // step_x))
    ty0 = max(0, min(token_h, y0 // step_y))
    tx1 = max(0, min(token_w, -(-x1 // step_x)))
    ty1 = max(0, min(token_h, -(-y1 // step_y)))
    if tx1 <= tx0 or ty1 <= ty0:
        return None, None
    mask = torch.zeros((latent_frames, token_h, token_w), dtype=torch.float32)
    mask[:, ty0:ty1, tx0:tx1] = 1.0
    mask = mask.reshape(1, rows, 1)
    return mask, 1.0 + (weight - 1.0) * mask


class MiniMaxH3Ref2VAFlowMatchingCapability(MiniMaxH3FlowMatchingCapability):
    """SFT objective for ``transformer_ref`` with packed reference conditioning."""

    def __init__(self, model, options: Mapping | None = None) -> None:
        super().__init__(model, options)
        self._head_windows = {}
        self._head_windows_reported = set()
        if self.head_windows_path:
            path = Path(self.head_windows_path)
            if not path.is_file():
                raise FileNotFoundError(f"MiniMax-H3 head_windows index not found: {path}")
            self._head_windows = json.loads(path.read_text(encoding="utf-8"))

    def encode_training_cache(self, batch):
        raise NotImplementedError(
            "MiniMax-H3 ref2va caches are built by running the Diffusers ref2va encoder blocks "
            "(see h3_faceswap/build_ref2va_cache.py), not by the generic cache_build trainer."
        )

    def compute_loss(self, batch: Mapping, context: SFTStepContext) -> LossResult:
        scheduler = context.noise_scheduler
        if getattr(scheduler, "do_time_shift", False):
            raise ValueError("MiniMax-H3 SFT applies separate modality flow shifts; set scheduler.time_shift_settings.do_time_shift=false.")

        with torch.no_grad():
            latents = self._joint_latents(batch)
            latents = MiniMaxH3JointLatents(context.broadcast(latents.video), context.broadcast(latents.audio), latents.shape)
            condition = context.broadcast(self._condition(batch))
            references = self._references(batch)
            guides = references["guides"]
            guide_latents = [context.broadcast(guide["video"]) for guide in guides]
            reference_latents = [context.broadcast(t) for t in references["condition_latents"]]
            reference_audio_latents = [context.broadcast(t) for t in references["audio_condition_latents"]]
            # Packed row order is guides first, then references (see ref2va_packing.build_guide_layout).
            condition_latents = guide_latents + reference_latents
            audio_condition_latents = [context.broadcast(guide["audio"]) for guide in guides] + reference_audio_latents

            sigma = context.broadcast(scheduler.sample_timestep_or_sigma())
            sigma = torch.as_tensor(sigma, device=self.model.device, dtype=torch.float32).reshape(-1)
            if sigma.numel() != 1:
                raise ValueError(f"MiniMax-H3 SFT requires one shared base sigma, got shape {tuple(sigma.shape)}.")
            video_sigma, audio_sigma = self._modality_sigmas(sigma)

            noise = MiniMaxH3JointLatents(
                context.broadcast(torch.randn_like(latents.video, dtype=self._latent_dtype)),
                context.broadcast(torch.randn_like(latents.audio, dtype=self._latent_dtype)),
                latents.shape,
            )
            condition_noise = [context.broadcast(torch.randn_like(t, dtype=torch.float32)) for t in condition_latents]
            noisy = MiniMaxH3JointLatents(
                self._mix_noise(latents.video, noise.video, video_sigma),
                self._mix_noise(latents.audio, noise.audio, audio_sigma),
                latents.shape,
            )
            target = MiniMaxH3JointLatents(
                latents.video.float() - noise.video.float(),
                latents.audio.float() - noise.audio.float(),
                latents.shape,
            )
            condition_rows = noise_condition_rows(condition_latents, condition_noise, self.model.patch_size)
            audio_condition_rows = (
                torch.cat(audio_condition_latents) if audio_condition_latents else latents.audio.new_zeros((0, latents.audio.shape[-1]))
            )

        layout = build_ref2va_layout(
            condition["text_token_tags"],
            references["kinds"],
            references["has_audio"],
            reference_latents,
            reference_audio_latents,
            latents.shape.latent_frames,
            latents.shape.latent_height,
            latents.shape.latent_width,
            latents.shape.audio_latents,
            self.model.patch_size,
            guides=[MiniMaxH3Guide.from_latents(guide["video"], guide["audio"], guide["frame_index"]) for guide in guides],
        )
        ncv, nca = layout.num_condition_video_rows, layout.num_condition_audio_rows
        if condition_rows.shape[0] != ncv or audio_condition_rows.shape[0] != nca:
            raise ValueError(
                f"ref2va layout reserved {ncv} video / {nca} audio conditioning rows, but the cache packs into "
                f"{condition_rows.shape[0]} / {audio_condition_rows.shape[0]}."
            )
        timesteps, timestep_indices = build_ref2va_row_timesteps(layout, sigma_to_timestep(video_sigma), sigma_to_timestep(audio_sigma))
        layout = layout.to(self.model.device)

        hidden_states = torch.cat([condition_rows.to(noisy.video.dtype)[None], noisy.video], dim=1)
        audio_hidden_states = torch.cat([audio_condition_rows.to(noisy.audio.dtype)[None], noisy.audio], dim=1)
        with self.model.transformer_forward_context():
            output = self.model.denoiser_module()(
                hidden_states=hidden_states,
                audio_hidden_states=audio_hidden_states,
                encoder_hidden_states=condition["prompt_embeds"],
                timestep=timesteps.to(self.model.device),
                timestep_indices=timestep_indices.to(self.model.device),
                token_tags=layout.token_tags,
                position_ids=layout.position_ids,
                video_indices=layout.video_indices,
                audio_indices=layout.audio_indices,
                text_indices=layout.text_indices,
                return_dict=False,
            )
        if not isinstance(output, (tuple, list)) or len(output) < 2:
            raise TypeError("MiniMax-H3 transformer must return (video_velocity, audio_velocity) when return_dict=False.")
        if output[0].shape != hidden_states.shape or output[1].shape != audio_hidden_states.shape:
            raise ValueError(
                f"MiniMax-H3 transformer output shapes {tuple(output[0].shape)} / {tuple(output[1].shape)} do not match "
                f"the packed inputs {tuple(hidden_states.shape)} / {tuple(audio_hidden_states.shape)}."
            )

        # Only the generated rows are supervised; the leading conditioning rows are anchors.
        video_error = (output[0][:, ncv:].float() - target.video) ** 2
        head_mask, weight = self._head_weights(batch, latents.shape)
        if weight is None:
            video_loss = video_error.mean()
            head_loss = video_loss.detach()
            head_fraction = video_loss.detach() * 0.0
        else:
            weight = weight.to(video_error.device)
            head_mask = head_mask.to(video_error.device)
            channels = video_error.shape[-1]
            video_loss = (video_error * weight).sum() / (weight.sum() * channels)
            head_loss = (video_error * head_mask).sum() / (head_mask.sum() * channels)
            head_fraction = head_mask.sum() / head_mask.shape[1]
        audio_loss = F.mse_loss(output[1][:, nca:].float(), target.audio)
        loss = self.video_weight * video_loss + self.audio_weight * audio_loss
        return LossResult(
            loss=loss,
            metrics={
                "video_loss": video_loss.detach(),
                "audio_loss": audio_loss.detach(),
                "head_video_loss": head_loss.detach() if torch.is_tensor(head_loss) else torch.tensor(head_loss),
                "head_token_fraction": head_fraction.detach() if torch.is_tensor(head_fraction) else torch.tensor(head_fraction),
                "condition_video_rows": torch.tensor(float(ncv), device=self.model.device),
                "sequence_rows": torch.tensor(float(layout.position_ids.shape[0]), device=self.model.device),
            },
        )

    def _head_weights(self, batch, shape):
        """Token mask / weight map for the head window of this sample (``None`` when the weighting is off)."""
        if self.head_loss_weight <= 1.0 or not self._head_windows:
            return None, None
        cache_path = (batch.get("meta") or {}).get("training_cache_path")
        key = os.path.normpath(str(cache_path)) if cache_path else None
        window = self._head_windows.get(key) if key else None
        if window is None:
            if key not in self._head_windows_reported and len(self._head_windows_reported) < 5:
                self._head_windows_reported.add(key)
                print(f"[head_loss] no head window for training cache {key!r}; plain video loss for this sample.", flush=True)
            return None, None
        mask, weight = head_token_weight(
            window,
            shape.latent_frames,
            shape.latent_height,
            shape.latent_width,
            self.model.patch_size,
            self.model.vae_spatial_scale_factor,
            self.head_loss_weight,
        )
        return mask, weight

    def _condition(self, batch):
        # ref2va presentations carry vision rows (tag 0) inside the text sequence, so the T2AV text-only check is lifted.
        conditioning = batch.get("conditioning", {})
        cached = conditioning.get(conditioning.get("active", "positive"))
        if cached is None:
            raise KeyError("MiniMax-H3 ref2va training requires cached conditioning (prompt_embeds + text_token_tags).")
        return self.model.prepare_text_condition(cached)

    def _references(self, batch):
        refs = batch.get("inputs", {}).get("ref2va")
        if not isinstance(refs, Mapping):
            raise KeyError("MiniMax-H3 ref2va training requires inputs.ref2va in the training cache.")
        missing = {"kinds", "has_audio", "condition_latents", "audio_condition_latents"} - set(refs)
        if missing:
            raise KeyError(f"inputs.ref2va is missing: {', '.join(sorted(missing))}.")
        device = self.model.device
        condition_latents = [t.to(device=device, dtype=torch.float32) for t in refs["condition_latents"]]
        audio_condition_latents = [t.to(device=device, dtype=self._latent_dtype) for t in refs["audio_condition_latents"]]
        guides = []
        for guide in refs.get("guides") or ():
            video = guide["video"].to(device=device, dtype=torch.float32)
            audio = guide["audio"].to(device=device, dtype=self._latent_dtype)
            if video.ndim != 5 or video.shape[0] != 1 or video.shape[1] != self.model.video_latent_channels:
                raise ValueError(f"ref2va guide video latents must be [1,{self.model.video_latent_channels},F,H,W], got {tuple(video.shape)}.")
            if audio.ndim != 2 or audio.shape[-1] != self.model.audio_latent_channels:
                raise ValueError(f"ref2va guide audio latents must be [rows,{self.model.audio_latent_channels}], got {tuple(audio.shape)}.")
            guides.append({"video": video, "audio": audio, "frame_index": int(guide.get("frame_index", 0))})
        for t in condition_latents:
            if t.ndim != 5 or t.shape[0] != 1 or t.shape[1] != self.model.video_latent_channels:
                raise ValueError(f"ref2va visual condition latents must be [1,{self.model.video_latent_channels},F,H,W], got {tuple(t.shape)}.")
        for t in audio_condition_latents:
            if t.ndim != 2 or t.shape[-1] != self.model.audio_latent_channels:
                raise ValueError(f"ref2va audio condition latents must be [rows,{self.model.audio_latent_channels}], got {tuple(t.shape)}.")
        return {
            "kinds": [str(k) for k in refs["kinds"]],
            "has_audio": [bool(h) for h in refs["has_audio"]],
            "condition_latents": condition_latents,
            "audio_condition_latents": audio_condition_latents,
            "guides": guides,
        }

