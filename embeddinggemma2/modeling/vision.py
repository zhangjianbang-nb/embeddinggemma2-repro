"""Gemma 4 vision tower (ViT, patch 16, 2-D axial RoPE, spatial pooling).

The tower converts an image into at most ``N_vis`` soft tokens.  Images are
patchified into 16x16 patches, encoded by a 16-layer bidirectional ViT, then
spatially average-pooled by a factor of ``pooling_kernel_size`` (3), which is
why the supported soft-token budgets are multiples of 70: 70, 140, 280, 560,
1120 (Section 2.2 and Section 3.4).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import VisionConfig
from .attention import attention_forward, resolve_attention_backend
from .norm import (
    ACT2FN,
    AxialRotaryEmbedding,
    ClippableLinear,
    RMSNorm,
    apply_multidimensional_rope,
)


class VisionPatchEmbedder(nn.Module):
    """Patch projection plus additive 2-D position embeddings."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.patch_size = config.patch_size
        self.input_proj = nn.Linear(3 * config.patch_size**2, config.hidden_size, bias=False)
        self.position_embedding_table = nn.Parameter(
            torch.ones(2, config.position_embedding_size, config.hidden_size)
        )

    def _position_embeddings(
        self, pixel_position_ids: torch.Tensor, padding_positions: torch.Tensor
    ) -> torch.Tensor:
        clamped = pixel_position_ids.clamp(min=0)
        x_emb = F.embedding(clamped[..., 0], self.position_embedding_table[0])
        y_emb = F.embedding(clamped[..., 1], self.position_embedding_table[1])
        positions = x_emb + y_emb
        return torch.where(padding_positions.unsqueeze(-1), 0.0, positions)

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        padding_positions: torch.Tensor,
    ) -> torch.Tensor:
        # Gemma 4 rescales [0, 1] pixels to [-1, 1] inside the model.
        pixel_values = 2 * (pixel_values - 0.5)
        if (target_dtype := self.input_proj.weight.dtype).is_floating_point:
            pixel_values = pixel_values.to(target_dtype)
        hidden_states = self.input_proj(pixel_values)
        return hidden_states + self._position_embeddings(pixel_position_ids, padding_positions)


class VisionAttention(nn.Module):
    """Bidirectional ViT attention with QK/V RMS norms and axial RoPE."""

    def __init__(self, config: VisionConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = 1.0
        self.attention_dropout = config.attention_dropout
        self.attn_implementation = config.attn_implementation

        self.q_proj = ClippableLinear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.k_proj = ClippableLinear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.v_proj = ClippableLinear(
            config.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.o_proj = ClippableLinear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
            use_clipped_linears=config.use_clipped_linears,
        )

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.v_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, with_scale=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        hidden_shape = (batch, seq_len, -1, self.head_dim)

        query = self.q_proj(hidden_states).view(hidden_shape)
        query = self.q_norm(query)
        query = apply_multidimensional_rope(query, cos, sin, position_ids)
        query = query.transpose(1, 2)

        key = self.k_proj(hidden_states).view(hidden_shape)
        key = self.k_norm(key)
        key = apply_multidimensional_rope(key, cos, sin, position_ids)
        key = key.transpose(1, 2)

        value = self.v_proj(hidden_states).view(hidden_shape)
        value = self.v_norm(value).transpose(1, 2)

        backend = resolve_attention_backend(self.attn_implementation, hidden_states.device)
        attn_output = attention_forward(
            query,
            key,
            value,
            attention_mask=attention_mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=False,
            scale=self.scaling,
            num_key_value_groups=self.num_key_value_groups,
            backend=backend,
            training=self.training,
        )
        attn_output = attn_output.transpose(1, 2).reshape(batch, seq_len, -1).contiguous()
        return self.o_proj(attn_output)


class VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig):
        super().__init__()
        self.gate_proj = ClippableLinear(
            config.hidden_size,
            config.intermediate_size,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.up_proj = ClippableLinear(
            config.hidden_size,
            config.intermediate_size,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.down_proj = ClippableLinear(
            config.intermediate_size,
            config.hidden_size,
            use_clipped_linears=config.use_clipped_linears,
        )
        self.act_fn = ACT2FN[config.hidden_activation]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class VisionEncoderLayer(nn.Module):
    def __init__(self, config: VisionConfig, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = VisionAttention(config, layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = VisionMLP(config)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, cos, sin, position_ids, attention_mask=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cos, sin, position_ids, attention_mask)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class VisionPooler(nn.Module):
    """Spatial average pooling to ``output_length`` soft tokens."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.root_hidden_size = config.hidden_size**0.5

    def _avg_pool_by_positions(
        self, hidden_states: torch.Tensor, pixel_position_ids: torch.Tensor, length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_seq_len = hidden_states.shape[1]
        k = int((input_seq_len // length) ** 0.5)
        k_squared = k**2
        if k_squared * length != input_seq_len:
            raise ValueError(
                f"cannot pool {tuple(hidden_states.shape)} to {length}: "
                f"k^2 * length must equal input length (k={k})"
            )

        clamped = pixel_position_ids.clamp(min=0)
        max_x = clamped[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kernel_idxs = torch.div(clamped, k, rounding_mode="floor")
        kernel_idxs = kernel_idxs[..., 0] + (max_x // k) * kernel_idxs[..., 1]
        weights = F.one_hot(kernel_idxs.long(), length).float() / k_squared
        output = weights.transpose(1, 2) @ hidden_states.float()
        mask = torch.logical_not((weights == 0).all(dim=1))
        return output.to(hidden_states.dtype), mask

    def forward(
        self,
        hidden_states: torch.Tensor,
        pixel_position_ids: torch.Tensor,
        padding_positions: torch.Tensor,
        output_length: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if output_length > hidden_states.shape[1]:
            raise ValueError(
                f"cannot output more soft tokens ({output_length}) than patches "
                f"({hidden_states.shape[1]})"
            )
        hidden_states = hidden_states.masked_fill(padding_positions.unsqueeze(-1), 0.0)
        if hidden_states.shape[1] != output_length:
            hidden_states, valid_mask = self._avg_pool_by_positions(
                hidden_states, pixel_position_ids, output_length
            )
        else:
            valid_mask = ~padding_positions
        hidden_states = hidden_states.float() * self.root_hidden_size
        return hidden_states, valid_mask


class _EncoderStack(nn.Module):
    """Named container so checkpoints see ``encoder.layers.N``."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)


class VisionModel(nn.Module):
    """The vision tower.  Returns padded pooled features and a validity mask."""

    def __init__(self, config: VisionConfig):
        super().__init__()
        self.config = config
        self.patch_embedder = VisionPatchEmbedder(config)
        self.encoder = _EncoderStack(
            [VisionEncoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.pooler = VisionPooler(config)
        self.rotary_emb = AxialRotaryEmbedding(config.head_dim, config.rope_theta)
        if config.standardize:
            self.register_buffer("std_bias", torch.zeros(config.hidden_size))
            self.register_buffer("std_scale", torch.ones(config.hidden_size))

    def forward(
        self,
        pixel_values: torch.Tensor,
        pixel_position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of images.

        Args:
            pixel_values: ``[B, max_patches, 3 * patch_size**2]`` in ``[0, 1]``.
            pixel_position_ids: ``[B, max_patches, 2]`` with ``(-1, -1)`` padding.

        Returns:
            ``(features, mask)`` where ``features`` is
            ``[B, output_length, hidden_size]`` and ``mask`` is
            ``[B, output_length]`` (True = valid soft token).
        """

        pooling = self.config.pooling_kernel_size
        output_length = pixel_values.shape[-2] // (pooling**2)
        padding_positions = (pixel_position_ids == -1).all(dim=-1)

        inputs_embeds = self.patch_embedder(pixel_values, pixel_position_ids, padding_positions)

        # Additive mask over patch keys: True = valid.  Keep it ``None`` when
        # every patch is valid so SDPA can take its no-mask fast path (this is
        # also what the reference vision tower does).
        valid = ~padding_positions
        if valid.all():
            attn_mask = None
        else:
            attn_mask = torch.zeros(
                (pixel_values.shape[0], 1, pixel_values.shape[1], pixel_values.shape[1]),
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )
            attn_mask = attn_mask.masked_fill(
                ~valid[:, None, None, :], torch.finfo(inputs_embeds.dtype).min
            )

        cos, sin = self.rotary_emb(inputs_embeds, pixel_position_ids)

        hidden_states = inputs_embeds
        for layer in self.encoder.layers:
            hidden_states = layer(hidden_states, cos, sin, pixel_position_ids, attn_mask)

        hidden_states, pooler_mask = self.pooler(
            hidden_states, pixel_position_ids, padding_positions, output_length
        )

        if self.config.standardize:
            hidden_states = (hidden_states - self.std_bias.float()) * self.std_scale.float()
        hidden_states = hidden_states.to(inputs_embeds.dtype)
        return hidden_states, pooler_mask


def patchify_image(image: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert ``[C, H, W]`` pixels in ``[0, 1]`` to ``[num_patches, C*P*P]``.

    Patches are ordered row-major over the patch grid, matching the reference
    image processor.
    """

    channels, height, width = image.shape
    if height % patch_size or width % patch_size:
        raise ValueError("image height/width must be divisible by patch_size")
    patches_h = height // patch_size
    patches_w = width // patch_size
    image = image.reshape(channels, patches_h, patch_size, patches_w, patch_size)
    image = image.permute(1, 3, 0, 2, 4).reshape(patches_h * patches_w, -1)
    return image


def patch_position_ids(num_patches_h: int, num_patches_w: int, device=None) -> torch.Tensor:
    """Return row-major ``(x, y)`` patch coordinates ``[num_patches, 2]``."""

    yy, xx = torch.meshgrid(
        torch.arange(num_patches_h, device=device),
        torch.arange(num_patches_w, device=device),
        indexing="ij",
    )
    return torch.stack([xx, yy], dim=-1).reshape(-1, 2)


def resize_for_patch_budget(
    image: torch.Tensor,
    patch_size: int,
    max_patches: int,
    pooling_kernel_size: int,
) -> torch.Tensor:
    """Aspect-ratio-preserving resize to the largest patch budget.

    Mirrors ``get_aspect_ratio_preserving_size`` from the Gemma 4 image
    processor.  The image is expected to be a float tensor ``[C, H, W]``.
    """

    height, width = image.shape[-2], image.shape[-1]
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / (height * width))
    side_mult = pooling_kernel_size * patch_size
    target_h = int(math.floor(factor * height / side_mult)) * side_mult
    target_w = int(math.floor(factor * width / side_mult)) * side_mult

    max_side = (max_patches // pooling_kernel_size**2) * side_mult
    if target_h == 0 and target_w == 0:
        raise ValueError("resize would produce a 0x0 image")
    if target_h == 0:
        target_h = side_mult
        target_w = min(int(math.floor(width / height)) * side_mult, max_side)
    elif target_w == 0:
        target_w = side_mult
        target_h = min(int(math.floor(height / width)) * side_mult, max_side)

    if target_h * target_w > target_px:
        raise ValueError("resized image exceeds patch budget")

    if target_h == height and target_w == width:
        return image
    image = image.unsqueeze(0)
    image = F.interpolate(image, size=(target_h, target_w), mode="bilinear", align_corners=False)
    return image.squeeze(0)


def preprocess_image(
    image: torch.Tensor,
    config: VisionConfig,
    max_soft_tokens: int = 280,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Preprocess one image into patches and 2-D position ids.

    ``image`` must be ``[C, H, W]`` with values in ``[0, 1]`` (use
    ``rescale_factor=1/255`` on uint8 input first).  Returns
    ``(pixel_values [max_patches, patch_pixels], position_ids [max_patches, 2],
    num_soft_tokens)``.
    """

    if max_soft_tokens not in (70, 140, 280, 560, 1120):
        raise ValueError("max_soft_tokens must be one of 70, 140, 280, 560, 1120")
    max_patches = max_soft_tokens * config.pooling_kernel_size**2

    image = resize_for_patch_budget(
        image, config.patch_size, max_patches, config.pooling_kernel_size
    )
    patches = patchify_image(image, config.patch_size)
    num_soft = patches.shape[0] // (config.pooling_kernel_size**2)

    patch_h = image.shape[-2] // config.patch_size
    patch_w = image.shape[-1] // config.patch_size
    positions = patch_position_ids(patch_h, patch_w, device=image.device)

    pad = max_patches - patches.shape[0]
    if pad > 0:
        patches = torch.cat([patches, patches.new_zeros(pad, patches.shape[1])], dim=0)
        positions = torch.cat([positions, positions.new_full((pad, 2), -1)], dim=0)
    return patches, positions, num_soft
