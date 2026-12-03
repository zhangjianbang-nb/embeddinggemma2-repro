"""Configuration objects for the EmbeddingGemma 2 reproduction.

The defaults mirror the public ``google/embeddinggemma-2`` checkpoint
(``config.json``) and the architecture description in
"EmbeddingGemma 2: Unified and Efficient Multimodal Representations"
(arXiv:2610.37364), Sections 2.1-2.2.

The paper describes a 24-layer, 512-dimensional bidirectional transformer
backbone with 4 query heads, a 5:1 local:global attention pattern (sliding
window radius 512), projection-only per-layer embeddings (PLE), a 16-layer
ViT vision tower and a 12-layer USM/Conformer audio tower.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Text backbone
# ---------------------------------------------------------------------------


@dataclass
class TextConfig:
    """Configuration of the bidirectional text backbone."""

    vocab_size: int = 262_144
    hidden_size: int = 512
    intermediate_size: int = 2_048
    num_hidden_layers: int = 24
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 256
    global_head_dim: int = 512
    num_global_key_value_heads: int = 1
    sliding_window: int = 512
    sliding_window_pattern: int = 6
    hidden_activation: str = "gelu_pytorch_tanh"
    rms_norm_eps: float = 1e-6
    embedding_dim: int = 768
    hidden_size_per_layer_input: int = 512
    rope_theta_local: float = 10_000.0
    rope_theta_global: float = 1_000_000.0
    max_position_embeddings: int = 8_192
    attention_dropout: float = 0.0
    attention_bias: bool = False
    # ``sdpa`` matches the reference checkpoint's kernel choice; ``eager`` is
    # the portable reference path used by the unit tests on unusual backends.
    attn_implementation: str = "sdpa"
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 1
    # Optional explicit layer types; when omitted they are derived from
    # ``sliding_window_pattern`` exactly like the reference implementation.
    layer_types: Optional[List[str]] = None

    def __post_init__(self) -> None:
        if self.layer_types is None:
            self.layer_types = [
                "sliding_attention" if (i + 1) % self.sliding_window_pattern else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
        if self.layer_types[-1] != "full_attention":
            # The reference implementation forces the last layer to full attention.
            self.layer_types[-1] = "full_attention"
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must have num_hidden_layers entries")

    def per_layer_config(self) -> Dict[int, Dict[str, int]]:
        """Return the per-layer head geometry used by the reference model.

        Local (sliding) layers use ``head_dim`` and ``num_key_value_heads``.
        Full-attention layers are wider: ``global_head_dim`` and
        ``num_global_key_value_heads``.  This is why the public checkpoint has
        ``q_proj`` of shape ``[2048, 512]`` on layers 5/11/17/23 but
        ``[1024, 512]`` on the other layers.
        """

        cfg: Dict[int, Dict[str, int]] = {}
        for i, layer_type in enumerate(self.layer_types):
            if layer_type == "full_attention":
                cfg[i] = {
                    "head_dim": self.global_head_dim,
                    "num_key_value_heads": self.num_global_key_value_heads,
                }
            else:
                cfg[i] = {
                    "head_dim": self.head_dim,
                    "num_key_value_heads": self.num_key_value_heads,
                }
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TextConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known}
        if "_attn_implementation" in data and "attn_implementation" not in data:
            kwargs["attn_implementation"] = data["_attn_implementation"]
        # The public config stores RoPE parameters as a nested dict.
        rope = data.get("rope_parameters") or {}
        if "sliding_attention" in rope:
            kwargs.setdefault("rope_theta_local", rope["sliding_attention"].get("rope_theta", 10_000.0))
        if "full_attention" in rope:
            kwargs.setdefault("rope_theta_global", rope["full_attention"].get("rope_theta", 1_000_000.0))
        # Full-attention layers may carry their own head geometry, keyed by
        # zero-padded layer index ("05", "11", ...).
        per_layer = data.get("per_layer_config") or {}
        for idx, layer_cfg in per_layer.items():
            head_dim = layer_cfg.get("head_dim")
            kv_heads = layer_cfg.get("num_key_value_heads")
            if head_dim:
                kwargs.setdefault("global_head_dim", head_dim)
            if kv_heads:
                kwargs.setdefault("num_global_key_value_heads", kv_heads)
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Vision tower (Gemma 4 ViT)
# ---------------------------------------------------------------------------


@dataclass
class VisionConfig:
    hidden_size: int = 768
    intermediate_size: int = 3_072
    num_hidden_layers: int = 16
    num_attention_heads: int = 12
    num_key_value_heads: int = 12
    head_dim: int = 64
    global_head_dim: int = 64
    patch_size: int = 16
    pooling_kernel_size: int = 3
    default_output_length: int = 280
    position_embedding_size: int = 10_240
    rms_norm_eps: float = 1e-6
    hidden_activation: str = "gelu_pytorch_tanh"
    rope_theta: float = 100.0
    attention_dropout: float = 0.0
    attention_bias: bool = False
    attn_implementation: str = "sdpa"
    standardize: bool = False
    use_clipped_linears: bool = False
    max_position_embeddings: int = 131_072

    @property
    def output_dim(self) -> int:
        return self.hidden_size

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VisionConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known}
        if "_attn_implementation" in data and "attn_implementation" not in data:
            kwargs["attn_implementation"] = data["_attn_implementation"]
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Audio tower (USM / Conformer)
# ---------------------------------------------------------------------------


@dataclass
class AudioConfig:
    hidden_size: int = 1_024
    num_hidden_layers: int = 12
    num_attention_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 4_096  # 4x hidden, used by the conformer FFN
    conv_kernel_size: int = 5
    subsampling_conv_channels: List[int] = field(default_factory=lambda: [128, 32])
    output_proj_dims: int = 1_536
    attention_chunk_size: int = 12
    attention_context_left: int = 13
    attention_context_right: int = 0
    attention_logit_cap: float = 50.0
    attention_invalid_logits_value: float = -1e9
    residual_weight: float = 0.5
    gradient_clipping: float = 1e10
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    use_clipped_linears: bool = True
    # Audio front-end defaults (16 kHz mono, 20 ms window / 10 ms hop,
    # 128 mel bins, 25 output tokens per second after 2x2 conv downsampling).
    sampling_rate: int = 16_000
    feature_size: int = 128
    frame_length: int = 320
    hop_length: int = 160
    fft_length: int = 512
    mel_floor: float = 1e-3
    min_frequency: float = 0.0
    max_frequency: float = 8_000.0
    preemphasis: float = 0.0
    audio_ms_per_token: int = 40
    audio_seq_length: int = 280

    @property
    def output_dim(self) -> int:
        return self.output_proj_dims

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AudioConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known}
        if "subsampling_conv_channels" in kwargs:
            kwargs["subsampling_conv_channels"] = list(kwargs["subsampling_conv_channels"])
        return cls(**kwargs)


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


@dataclass
class EmbeddingGemma2Config:
    text_config: TextConfig = field(default_factory=TextConfig)
    vision_config: Optional[VisionConfig] = field(default_factory=VisionConfig)
    audio_config: Optional[AudioConfig] = field(default_factory=AudioConfig)

    # Special token ids from the public checkpoint.  The processor expands a
    # single ``<|image|>`` / ``<|video|>`` / ``<|audio|>`` placeholder into
    # N repeated *soft-token placeholder* ids, wrapped by begin/end delimiters.
    boi_token_id: int = 255_999   # <|image>
    eoi_token_id: int = 258_882   # <image|>
    image_token_id: int = 258_880  # <|image|>
    video_token_id: int = 258_884  # <|video|>
    boa_token_id: int = 256_000    # <|audio>
    eoa_token_id: int = 258_883    # <audio|>
    audio_token_id: int = 258_881  # <|audio|>
    vision_soft_tokens_per_image: int = 280

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text_config": self.text_config.to_dict(),
            "vision_config": self.vision_config.to_dict() if self.vision_config else None,
            "audio_config": self.audio_config.to_dict() if self.audio_config else None,
            "boi_token_id": self.boi_token_id,
            "eoi_token_id": self.eoi_token_id,
            "image_token_id": self.image_token_id,
            "video_token_id": self.video_token_id,
            "boa_token_id": self.boa_token_id,
            "eoa_token_id": self.eoa_token_id,
            "audio_token_id": self.audio_token_id,
            "vision_soft_tokens_per_image": self.vision_soft_tokens_per_image,
        }

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmbeddingGemma2Config":
        text = data.get("text_config") or {}
        vision = data.get("vision_config")
        audio = data.get("audio_config")
        return cls(
            text_config=TextConfig.from_dict(text),
            vision_config=VisionConfig.from_dict(vision) if vision else None,
            audio_config=AudioConfig.from_dict(audio) if audio else None,
            boi_token_id=data.get("boi_token_id", 255_999),
            eoi_token_id=data.get("eoi_token_id", 258_882),
            image_token_id=data.get("image_token_id", 258_880),
            video_token_id=data.get("video_token_id", 258_884),
            boa_token_id=data.get("boa_token_id", 256_000),
            eoa_token_id=data.get("eoa_token_id", data.get("eoa_token_index", 258_883)),
            audio_token_id=data.get("audio_token_id", 258_881),
            vision_soft_tokens_per_image=data.get("vision_soft_tokens_per_image", 280),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "EmbeddingGemma2Config":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def tiny(
        cls,
        vocab_size: int = 256,
        text_layers: int = 2,
        vision_layers: int = 1,
        audio_layers: int = 1,
    ) -> "EmbeddingGemma2Config":
        """A small config used by the unit tests (fast CPU forward passes)."""

        text = TextConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=text_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            global_head_dim=16,
            num_global_key_value_heads=1,
            sliding_window=4,
            sliding_window_pattern=2,
            embedding_dim=24,
            hidden_size_per_layer_input=32,
            max_position_embeddings=64,
        )
        vision = VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=vision_layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            global_head_dim=8,
            patch_size=4,
            pooling_kernel_size=1,
            default_output_length=4,
            position_embedding_size=64,
        )
        audio = AudioConfig(
            hidden_size=32,
            num_hidden_layers=audio_layers,
            num_attention_heads=4,
            head_dim=8,
            intermediate_size=64,
            output_proj_dims=48,
            attention_chunk_size=2,
            attention_context_left=3,
            attention_context_right=0,
            subsampling_conv_channels=[128, 4],
        )
        return cls(
            text_config=text,
            vision_config=vision,
            audio_config=audio,
            vision_soft_tokens_per_image=4,
            # Keep the special ids inside the tiny vocabulary so the embedding
            # lookup is well-defined during unit tests.
            boi_token_id=248,
            eoi_token_id=249,
            boa_token_id=250,
            eoa_token_id=251,
            image_token_id=252,
            audio_token_id=253,
            video_token_id=254,
        )


__all__ = ["TextConfig", "VisionConfig", "AudioConfig", "EmbeddingGemma2Config"]
