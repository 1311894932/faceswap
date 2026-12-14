"""LightX2V-Train wrapper for the MiniMax-H3 ref2va (omni-reference) DiT, the ``transformer_ref`` partition.

Everything trainable (LoRA injection incl. ``lora_dtype``, FSDP2 shard plan, gradient checkpointing, condition
preparation) is inherited from the T2AV wrapper; only the checkpoint partition and the SFT objective differ.
Training reads ref2va caches only: references are normalized and encoded by the Diffusers ref2va blocks when the
cache is built, so neither the VAEs nor the Qwen3-VL conditioner are loaded here.
"""

from collections.abc import Mapping

from lightx2v_train.model_capabilities import FlowMatchingSFTCapability
from lightx2v_train.utils.registry import MODEL_REGISTER

from ..base import BaseModel
from .capability_adapters.minimax_h3_ref2va_flow_matching_capability import MiniMaxH3Ref2VAFlowMatchingCapability
from .minimax_h3_t2av import MiniMaxH3T2AVModel


@MODEL_REGISTER("minimax_h3_ref2va")
class MiniMaxH3Ref2VAModel(MiniMaxH3T2AVModel):
    """Trainable wrapper around Diffusers' MiniMax-H3 module loaded from ``transformer_ref``."""

    def register_capabilities(self):
        BaseModel.register_capabilities(self)
        capability_config = self.config["model"].get("capabilities", {})
        if not isinstance(capability_config, Mapping):
            raise ValueError("model.capabilities must be a mapping.")
        unsupported = set(capability_config) - {"flow_matching"}
        if unsupported:
            raise ValueError(f"MiniMax-H3 ref2va currently supports only SFT (flow_matching); unsupported model capabilities: {', '.join(sorted(unsupported))}.")
        self.capabilities.register(
            FlowMatchingSFTCapability,
            MiniMaxH3Ref2VAFlowMatchingCapability(self, capability_config.get("flow_matching")),
        )

    def load_components(self, *, load_transformer, load_vae, load_condition_encoder):
        if load_vae or load_condition_encoder:
            raise ValueError(
                "MiniMax-H3 ref2va trains from a ref2va training cache (data.train.name: cache_dataset, no online "
                "validation); build the cache with the Diffusers ref2va encoder blocks."
            )
        model_config = self.config["model"]
        if model_config.get("transformer_subfolder") is None:
            model_config["transformer_subfolder"] = "transformer_ref"
        super().load_components(load_transformer=load_transformer, load_vae=False, load_condition_encoder=False)
