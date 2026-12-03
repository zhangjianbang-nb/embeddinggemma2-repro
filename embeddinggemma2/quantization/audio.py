"""Audio tower mixed-precision policy.

The paper follows Gemma 4: 8-bit activations and 2/4/8-bit weights that vary
by layer cluster.  The exact cluster assignment is not published, so the
default here is a symmetric three-cluster schedule (first third 8-bit, middle
third 4-bit, last third 2-bit).  Override it with ``audio_bits`` in the
quantization APIs if you have a calibrated per-layer recipe.
"""

from __future__ import annotations

from typing import Dict, Optional

from ..config import AudioConfig


def audio_layer_bits(
    config: AudioConfig,
    clusters: Optional[Dict[str, int]] = None,
) -> Dict[int, int]:
    """Return ``layer_index -> weight_bits`` for the audio tower.

    ``clusters`` may contain ``early``, ``middle`` and ``late`` bit widths.
    """

    clusters = clusters or {"early": 8, "middle": 4, "late": 2}
    n = config.num_hidden_layers
    third = max(1, n // 3)
    mapping: Dict[int, int] = {}
    for i in range(n):
        if i < third:
            mapping[i] = clusters["early"]
        elif i < 2 * third:
            mapping[i] = clusters["middle"]
        else:
            mapping[i] = clusters["late"]
    return mapping


def activation_bits(config: AudioConfig) -> int:
    """Audio activations are 8-bit in the paper."""

    return 8


__all__ = ["activation_bits", "audio_layer_bits"]
