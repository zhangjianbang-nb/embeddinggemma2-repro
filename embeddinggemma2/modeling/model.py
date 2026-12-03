"""Top-level EmbeddingGemma 2 model.

The model combines a 271M-parameter text backbone with a 167M-parameter
vision tower and a 305M-parameter audio tower (744M total).  Modality towers
are optional, so the same class can run text-only (271M), text+vision (439M)
or full multimodal (744M), as described in Section 2.1.

Module names mirror the public checkpoint:

``language_model.*``, ``vision_tower.*``, ``audio_tower.*``,
``embed_vision.*``, ``embed_audio.*``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import EmbeddingGemma2Config
from .audio import AudioModel
from .multimodal import MultimodalEmbedder
from .text import TextModel
from .vision import VisionModel


class EmbeddingGemma2Model(nn.Module):
    def __init__(self, config: EmbeddingGemma2Config):
        super().__init__()
        self.config = config

        self.language_model = TextModel(config.text_config)

        self.vision_tower: Optional[VisionModel] = None
        self.embed_vision: Optional[MultimodalEmbedder] = None
        if config.vision_config is not None:
            self.vision_tower = VisionModel(config.vision_config)
            self.embed_vision = MultimodalEmbedder(
                config.vision_config.output_dim, config.text_config
            )

        self.audio_tower: Optional[AudioModel] = None
        self.embed_audio: Optional[MultimodalEmbedder] = None
        if config.audio_config is not None:
            self.audio_tower = AudioModel(config.audio_config)
            self.embed_audio = MultimodalEmbedder(
                config.audio_config.output_dim, config.text_config
            )

    # ------------------------------------------------------------------
    # Modality towers
    # ------------------------------------------------------------------

    def _vision_features(
        self,
        pixel_values: torch.Tensor,
        position_ids: torch.Tensor,
        num_items: Optional[Sequence[int]] = None,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        """Return projected vision soft tokens, concatenated over items.

        ``chunk_size`` bounds the number of images encoded in one vision-tower
        call.  The tower is row-wise (images do not attend to each other), so
        chunking is numerically identical and avoids the quadratic attention
        matrix for large batches.
        """

        if self.vision_tower is None:
            raise ValueError("model was built without a vision tower")
        if chunk_size is None or chunk_size <= 0 or pixel_values.shape[0] <= chunk_size:
            features, mask = self.vision_tower(pixel_values, position_ids)
            features = self.embed_vision(features)
            valid = features.reshape(-1, features.shape[-1])[mask.reshape(-1).bool()]
        else:
            pieces = []
            for start in range(0, pixel_values.shape[0], chunk_size):
                stop = min(start + chunk_size, pixel_values.shape[0])
                features, mask = self.vision_tower(
                    pixel_values[start:stop], position_ids[start:stop]
                )
                features = self.embed_vision(features)
                pieces.append(
                    features.reshape(-1, features.shape[-1])[mask.reshape(-1).bool()]
                )
            valid = torch.cat(pieces, dim=0)
        if num_items is not None:
            expected = sum(num_items)
            if valid.shape[0] != expected:
                raise ValueError(
                    f"vision tokens ({valid.shape[0]}) != expected ({expected})"
                )
        return valid

    def _audio_features(
        self,
        input_features: torch.Tensor,
        input_features_mask: Optional[torch.Tensor] = None,
        num_items: Optional[Sequence[int]] = None,
        chunk_size: Optional[int] = None,
    ) -> torch.Tensor:
        if self.audio_tower is None:
            raise ValueError("model was built without an audio tower")
        if chunk_size is None or chunk_size <= 0 or input_features.shape[0] <= chunk_size:
            features, mask = self.audio_tower(input_features, input_features_mask)
            features = self.embed_audio(features)
            if mask is None:
                valid = features.reshape(-1, features.shape[-1])
            else:
                valid = features.reshape(-1, features.shape[-1])[mask.reshape(-1).bool()]
        else:
            pieces = []
            for start in range(0, input_features.shape[0], chunk_size):
                stop = min(start + chunk_size, input_features.shape[0])
                chunk_mask = (
                    input_features_mask[start:stop]
                    if input_features_mask is not None
                    else None
                )
                features, mask = self.audio_tower(
                    input_features[start:stop], chunk_mask
                )
                features = self.embed_audio(features)
                if mask is None:
                    pieces.append(features.reshape(-1, features.shape[-1]))
                else:
                    pieces.append(
                        features.reshape(-1, features.shape[-1])[mask.reshape(-1).bool()]
                    )
            valid = torch.cat(pieces, dim=0)
        if num_items is not None and valid.shape[0] != sum(num_items):
            raise ValueError(
                f"audio tokens ({valid.shape[0]}) != expected ({sum(num_items)})"
            )
        return valid

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_position_ids: Optional[torch.Tensor] = None,
        num_soft_tokens_per_image: Optional[Sequence[int]] = None,
        input_features: Optional[torch.Tensor] = None,
        input_features_mask: Optional[torch.Tensor] = None,
        num_soft_tokens_per_audio: Optional[Sequence[int]] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_position_ids: Optional[torch.Tensor] = None,
        num_frames_per_video: Optional[Sequence[int]] = None,
        num_soft_tokens_per_video_frame: Optional[Sequence[int]] = None,
        truncate_dim: Optional[int] = None,
        normalize: bool = True,
        return_dict: bool = True,
        return_last_hidden_state: bool = True,
        vision_chunk_size: Optional[int] = None,
        audio_chunk_size: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Encode a batch and return pooled, optionally truncated embeddings.

        Media tensors are concatenated across the batch, matching the
        reference processor: ``pixel_values`` has one row per image,
        ``pixel_values_videos`` one row per frame, ``input_features`` one row
        per audio clip.  Placeholder masks are derived from ``input_ids``.
        """

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")

        image_mask = audio_mask = video_mask = None
        if input_ids is not None:
            image_mask = input_ids == self.config.image_token_id
            audio_mask = input_ids == self.config.audio_token_id
            video_mask = input_ids == self.config.video_token_id
            multimodal_mask = image_mask | audio_mask | video_mask
            # Placeholder ids are replaced by pad so the embedding lookup is
            # well-defined; their slots are overwritten by masked_scatter.
            llm_input_ids = torch.where(
                multimodal_mask, self.config.text_config.pad_token_id, input_ids
            )
            inputs_embeds = self.language_model.embed_tokens(llm_input_ids)

        if pixel_values is not None:
            image_features = self._vision_features(
                pixel_values,
                image_position_ids,
                num_soft_tokens_per_image,
                chunk_size=vision_chunk_size,
            )
            mask = image_mask.unsqueeze(-1).expand_as(inputs_embeds)
            if image_features.numel() != inputs_embeds[mask].numel():
                raise ValueError(
                    f"image features ({image_features.numel()}) and image slots "
                    f"({inputs_embeds[mask].numel()}) do not match"
                )
            inputs_embeds = inputs_embeds.masked_scatter(
                mask, image_features.to(inputs_embeds.dtype)
            )

        if pixel_values_videos is not None:
            if num_frames_per_video is None:
                raise ValueError("num_frames_per_video is required for videos")
            video_features = self._vision_features(
                pixel_values_videos,
                video_position_ids,
                chunk_size=vision_chunk_size,
            )
            mask = video_mask.unsqueeze(-1).expand_as(inputs_embeds)
            if video_features.numel() != inputs_embeds[mask].numel():
                raise ValueError(
                    f"video features ({video_features.numel()}) and video slots "
                    f"({inputs_embeds[mask].numel()}) do not match"
                )
            inputs_embeds = inputs_embeds.masked_scatter(
                mask, video_features.to(inputs_embeds.dtype)
            )

        if input_features is not None:
            audio_features = self._audio_features(
                input_features,
                input_features_mask,
                num_soft_tokens_per_audio,
                chunk_size=audio_chunk_size,
            )
            mask = audio_mask.unsqueeze(-1).expand_as(inputs_embeds)
            if audio_features.numel() != inputs_embeds[mask].numel():
                raise ValueError(
                    f"audio features ({audio_features.numel()}) and audio slots "
                    f"({inputs_embeds[mask].numel()}) do not match"
                )
            inputs_embeds = inputs_embeds.masked_scatter(
                mask, audio_features.to(inputs_embeds.dtype)
            )

        outputs = self.language_model(
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            return_dict=True,
        )
        pooled = self.language_model.pool(
            outputs["last_hidden_state"], attention_mask, normalize=False
        )
        if truncate_dim is not None:
            if truncate_dim > pooled.shape[-1]:
                raise ValueError("truncate_dim exceeds the native embedding dimension")
            pooled = pooled[..., :truncate_dim]
        if normalize:
            pooled = F.normalize(pooled, p=2, dim=-1)

        if not return_dict:
            return (pooled,)
        result = {"embeddings": pooled}
        if return_last_hidden_state:
            result["last_hidden_state"] = outputs["last_hidden_state"]
        return result

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Inference helper returning normalized embeddings only."""

        self.eval()
        return self.forward(
            input_ids=input_ids, attention_mask=attention_mask, **kwargs
        )["embeddings"]

    def set_attn_implementation(self, implementation: str) -> None:
        """Switch text and vision attention between ``sdpa`` and ``eager``."""

        for module in self.modules():
            if hasattr(module, "attn_implementation"):
                module.attn_implementation = implementation
        self.config.text_config.attn_implementation = implementation
        if self.config.vision_config is not None:
            self.config.vision_config.attn_implementation = implementation

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Enable activation checkpointing in the text backbone."""

        if hasattr(self.language_model, "gradient_checkpointing"):
            self.language_model.gradient_checkpointing = enabled

    def enable_inference_fusion(self, enabled: bool = True) -> None:
        """Fuse Q/K/V and gate/up projections in the text backbone (eval only)."""

        if hasattr(self.language_model, "enable_inference_fusion"):
            self.language_model.enable_inference_fusion(enabled)

    def num_parameters(self, only_trainable: bool = False) -> int:
        params = self.parameters()
        if only_trainable:
            params = (p for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------

    def load_checkpoint(
        self,
        path: str,
        strict: bool = True,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device | str] = None,
    ) -> Dict[str, List[str]]:
        """Load a ``model.safetensors`` checkpoint.

        Accepts both the raw public checkpoint (``language_model.*``) and
        wrapper-saved state dicts that add a ``model.`` prefix.  Returns the
        missing/unexpected key lists so callers can report partial loads.
        """

        from safetensors.torch import load_file

        # ``dtype``/``device`` describe the destination module, not just the
        # checkpoint file: cast/move the module before copying the weights so
        # callers get a bf16 model on the requested device.
        if device is not None:
            self.to(device=device)
        if dtype is not None:
            self.to(dtype=dtype)

        state_dict = load_file(path, device=str(device) if device is not None else "cpu")
        # Strip an optional wrapper prefix.
        if state_dict and all(k.startswith("model.") for k in state_dict):
            state_dict = {k[len("model."):]: v for k, v in state_dict.items()}
        if dtype is not None:
            state_dict = {
                k: (v.to(dtype) if v.is_floating_point() else v)
                for k, v in state_dict.items()
            }
        result = self.load_state_dict(state_dict, strict=strict)
        return {
            "missing_keys": list(result.missing_keys),
            "unexpected_keys": list(result.unexpected_keys),
        }

    def save_checkpoint(self, path: str, metadata: Optional[Dict[str, str]] = None) -> None:
        from safetensors.torch import save_file

        state_dict = {k: v.contiguous() for k, v in self.state_dict().items()}
        save_file(state_dict, path, metadata=metadata or {})

    def parameter_breakdown(self) -> Dict[str, int]:
        """Parameter counts per component (useful for the paper's 271/167/305M split)."""

        def count(module):
            if module is None:
                return 0
            return sum(p.numel() for p in module.parameters())

        return {
            "text_backbone": count(self.language_model),
            "vision_tower": count(self.vision_tower),
            "audio_tower": count(self.audio_tower),
            "vision_adapter": count(self.embed_vision),
            "audio_adapter": count(self.embed_audio),
        }


__all__ = ["EmbeddingGemma2Model"]
