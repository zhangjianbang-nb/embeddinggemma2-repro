"""Bidirectional text backbone with projection-only per-layer embeddings.

Reference: EmbeddingGemma 2, Section 2.1 ("Architecture").  The module names
and tensor shapes intentionally match the public ``google/embeddinggemma-2``
checkpoint so that ``load_state_dict`` works without a conversion script.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TextConfig
from .attention import attention_forward, resolve_attention_backend
from .norm import (
    ACT2FN,
    RMSNorm,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    build_bidirectional_mask,
)


class TextScaledEmbedding(nn.Module):
    """Token embedding scaled by ``sqrt(hidden_size)`` (Gemma convention)."""

    def __init__(self, vocab_size: int, hidden_size: int, padding_idx: Optional[int] = None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_size))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        if padding_idx is not None:
            with torch.no_grad():
                self.weight[padding_idx].zero_()
        self.register_buffer("embed_scale", torch.tensor(hidden_size**0.5), persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.weight) * self.embed_scale.to(self.weight.dtype)


class TextPLE(nn.Module):
    """Projection-only per-layer embeddings (no token lookup table).

    ``per_layer_model_projection`` maps the shared 512-d input embedding to
    ``num_hidden_layers * hidden_size_per_layer_input`` values, which are
    reshaped to one 512-d vector per layer and RMS-normalised.  This is the
    ablation winner of Section 3.1 (Table 2).
    """

    def __init__(self, config: TextConfig):
        super().__init__()
        self.num_hidden_layers = config.num_hidden_layers
        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        self.per_layer_model_projection = nn.Linear(
            config.hidden_size,
            config.num_hidden_layers * config.hidden_size_per_layer_input,
            bias=False,
        )
        self.per_layer_model_projection_scale = config.hidden_size**-0.5
        self.per_layer_projection_norm = RMSNorm(
            config.hidden_size_per_layer_input, eps=config.rms_norm_eps
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        projected = self.per_layer_model_projection(inputs_embeds) * self.per_layer_model_projection_scale
        projected = projected.reshape(
            *inputs_embeds.shape[:-1],
            self.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )
        return self.per_layer_projection_norm(projected)


class PLEBlock(nn.Module):
    """Third residual sub-block: gate the layer's PLE slice into the stream."""

    def __init__(self, config: TextConfig):
        super().__init__()
        self.act_fn = ACT2FN[config.hidden_activation]
        self.per_layer_input_gate = nn.Linear(
            config.hidden_size, config.hidden_size_per_layer_input, bias=False
        )
        self.per_layer_projection = nn.Linear(
            config.hidden_size_per_layer_input, config.hidden_size, bias=False
        )
        self.post_per_layer_input_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, per_layer_input: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.per_layer_input_gate(hidden_states)
        hidden_states = self.act_fn(hidden_states)
        hidden_states = hidden_states * per_layer_input
        hidden_states = self.per_layer_projection(hidden_states)
        hidden_states = self.post_per_layer_input_norm(hidden_states)
        return residual + hidden_states


def _effective_weight(module: nn.Module) -> Optional[torch.Tensor]:
    """Return the weight a module would use in a forward pass.

    Quantized modules expose a dequantized (or fake-quantized) weight; plain
    ``nn.Linear`` exposes ``.weight``.  Fusion falls back to separate matmuls
    when a weight cannot be materialised.
    """

    if hasattr(module, "quantized_weight"):
        return module.quantized_weight().detach()
    if hasattr(module, "dequantized_weight"):
        return module.dequantized_weight().detach()
    return getattr(module, "weight", None)


class TextMLP(nn.Module):
    """Gated FFN with GELU (Gemma 4 style).

    Inference can fuse ``gate_proj`` and ``up_proj`` into one GEMM: the two
    matrices share the same input, so concatenating their weights halves the
    launch count and improves arithmetic intensity.  Fusion is disabled while
    training (it caches a detached weight copy) and is numerically equivalent
    up to GEMM reduction order.
    """

    def __init__(self, config: TextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_activation]
        self.fuse_gate_up = False
        self._gate_up_cache: Optional[torch.Tensor] = None

    def _apply(self, fn, recurse=True):
        self._gate_up_cache = None
        return super()._apply(fn, recurse)

    def _gate_up_weight(self) -> Optional[torch.Tensor]:
        if self._gate_up_cache is None:
            gate = _effective_weight(self.gate_proj)
            up = _effective_weight(self.up_proj)
            if gate is None or up is None:
                return None
            self._gate_up_cache = torch.cat([gate, up], dim=0)
        return self._gate_up_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fuse_gate_up and not self.training:
            weight = self._gate_up_weight()
            if weight is not None:
                fused = F.linear(x, weight.to(x.dtype))
                gate, up = fused.chunk(2, dim=-1)
                return self.down_proj(self.act_fn(gate) * up)
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class TextAttention(nn.Module):
    """Bidirectional attention with per-layer head geometry.

    Sliding layers use ``head_dim=256`` / 2 KV heads; full-attention layers
    use ``head_dim=512`` / 1 KV head.  Attention logits are not scaled by
    ``1/sqrt(d)`` because the reference model uses ``scaling=1.0`` after the
    QK RMS norms.
    """

    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        layer_cfg = config.per_layer_config()[layer_idx]
        self.head_dim = layer_cfg["head_dim"]
        self.num_key_value_heads = layer_cfg["num_key_value_heads"]
        self.num_key_value_groups = config.num_attention_heads // self.num_key_value_heads
        self.scaling = 1.0
        self.attention_dropout = config.attention_dropout
        self.attn_implementation = config.attn_implementation

        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # No learnable scale: matches the checkpoint (no v_norm.weight entry).
        self.v_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, with_scale=False)
        # Inference fusion of Q/K/V into a single GEMM (opt-in, eval only).
        self.fuse_qkv = False
        self._qkv_cache: Optional[tuple] = None

    def _apply(self, fn, recurse=True):
        self._qkv_cache = None
        return super()._apply(fn, recurse)

    def _project_qkv(self, hidden_states: torch.Tensor):
        if not (self.fuse_qkv and not self.training):
            return (
                self.q_proj(hidden_states),
                self.k_proj(hidden_states),
                self.v_proj(hidden_states),
            )
        if self._qkv_cache is None:
            weights = [
                _effective_weight(module)
                for module in (self.q_proj, self.k_proj, self.v_proj)
            ]
            if any(weight is None for weight in weights):
                return (
                    self.q_proj(hidden_states),
                    self.k_proj(hidden_states),
                    self.v_proj(hidden_states),
                )
            weight = torch.cat(weights, dim=0)
            biases = [getattr(module, "bias", None) for module in (self.q_proj, self.k_proj, self.v_proj)]
            bias = None
            if any(b is not None for b in biases):
                bias = torch.cat(
                    [b if b is not None else torch.zeros_like(weights[0][0]) for b in biases]
                )
            self._qkv_cache = (weight, bias)
        weight, bias = self._qkv_cache
        fused = F.linear(hidden_states, weight.to(hidden_states.dtype),
                         bias.to(hidden_states.dtype) if bias is not None else None)
        q_out = self.config.num_attention_heads * self.head_dim
        kv_out = self.num_key_value_heads * self.head_dim
        return fused.split([q_out, kv_out, kv_out], dim=-1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, seq_len, _ = hidden_states.shape
        hidden_shape = (batch, seq_len, -1, self.head_dim)

        query, key, value = self._project_qkv(hidden_states)
        query = query.view(hidden_shape).transpose(1, 2)
        key = key.view(hidden_shape).transpose(1, 2)
        value = value.view(hidden_shape).transpose(1, 2)

        query = self.q_norm(query)
        key = self.k_norm(key)
        value = self.v_norm(value)

        if cos is not None and sin is not None:
            query, key = apply_rotary_pos_emb(query, key, cos, sin)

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


class TextEncoderLayer(nn.Module):
    """One bidirectional transformer block (attention + MLP + PLE)."""

    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = TextAttention(config, layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = TextMLP(config)
        self.post_feedforward_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ple_block = PLEBlock(config)
        # Learned residual scalar; stored as a buffer in the public checkpoint.
        self.register_buffer("layer_scalar", torch.ones(1))

    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask, cos, sin)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        hidden_states = self.ple_block(hidden_states, per_layer_input)
        hidden_states = hidden_states * self.layer_scalar
        return hidden_states


class TextModel(nn.Module):
    """The 24-layer text backbone plus projection to the 768-d embedding space."""

    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = TextScaledEmbedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [TextEncoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ple = TextPLE(config)
        # The reference applies this projection per token before mean pooling;
        # because it is linear the result equals projecting after pooling.
        self.embedding_projection = nn.Linear(config.hidden_size, config.embedding_dim, bias=False)

        self.rotary_local = RotaryEmbedding(config.head_dim, config.rope_theta_local)
        self.rotary_global = RotaryEmbedding(config.global_head_dim, config.rope_theta_global)
        # Set by ``EmbeddingGemma2Model.enable_gradient_checkpointing``.  The
        # checkpointed path trades compute for activation memory and is only
        # active while training.
        self.gradient_checkpointing = False

    def _position_embeddings(self, dtype: torch.dtype, position_ids: torch.Tensor):
        # RotaryEmbedding.forward takes (x, position_ids) and uses x.dtype for
        # the output; a scalar dummy of the right dtype is sufficient.
        dummy = torch.zeros((), dtype=dtype, device=position_ids.device)
        local_cos, local_sin = self.rotary_local(dummy, position_ids)
        global_cos, global_sin = self.rotary_global(dummy, position_ids)
        return local_cos, local_sin, global_cos, global_sin

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        batch, seq_len, _ = inputs_embeds.shape
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=inputs_embeds.device).unsqueeze(0)

        per_layer_inputs = self.ple(inputs_embeds)

        local_cos, local_sin, global_cos, global_sin = self._position_embeddings(
            inputs_embeds.dtype, position_ids
        )

        # Two mask flavours: full attention and sliding attention.
        full_mask = build_bidirectional_mask(
            attention_mask, seq_len, inputs_embeds.device, inputs_embeds.dtype, None
        )
        sliding_mask = build_bidirectional_mask(
            attention_mask, seq_len, inputs_embeds.device, inputs_embeds.dtype, self.config.sliding_window
        )

        hidden_states = inputs_embeds
        use_checkpoint = self.gradient_checkpointing and self.training
        for i, layer in enumerate(self.layers):
            if self.config.layer_types[i] == "full_attention":
                mask, cos, sin = full_mask, global_cos, global_sin
            else:
                mask, cos, sin = sliding_mask, local_cos, local_sin
            per_layer_input = per_layer_inputs[:, :, i, :]
            if use_checkpoint:
                from torch.utils.checkpoint import checkpoint

                hidden_states = checkpoint(
                    layer,
                    hidden_states,
                    per_layer_input,
                    mask,
                    cos,
                    sin,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(
                    hidden_states,
                    per_layer_input,
                    attention_mask=mask,
                    cos=cos,
                    sin=sin,
                )

        hidden_states = self.norm(hidden_states)
        hidden_states = self.embedding_projection(hidden_states)

        if not return_dict:
            return (hidden_states,)
        return {"last_hidden_state": hidden_states}

    def pool(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        """Mean-pool token embeddings and optionally L2-normalise."""

        if attention_mask is None:
            pooled = hidden_states.mean(dim=1)
        else:
            mask = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        if normalize:
            pooled = F.normalize(pooled, p=2, dim=-1)
        return pooled

    def enable_inference_fusion(self, enabled: bool = True) -> None:
        """Fuse Q/K/V and gate/up GEMMs for eval-mode inference."""

        for layer in self.layers:
            layer.self_attn.fuse_qkv = enabled
            layer.self_attn._qkv_cache = None
            layer.mlp.fuse_gate_up = enabled
            layer.mlp._gate_up_cache = None
