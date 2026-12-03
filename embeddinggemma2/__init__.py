"""EmbeddingGemma 2: unified multimodal embeddings (reproduction).

Public API::

    from embeddinggemma2 import EmbeddingGemma2Config, EmbeddingGemma2Model

    config = EmbeddingGemma2Config.from_json("config.json")
    model = EmbeddingGemma2Model(config)
    model.load_checkpoint("model.safetensors")
"""

from .config import AudioConfig, EmbeddingGemma2Config, TextConfig, VisionConfig
from .modeling.model import EmbeddingGemma2Model

__version__ = "1.0.0"

__all__ = [
    "AudioConfig",
    "EmbeddingGemma2Config",
    "EmbeddingGemma2Model",
    "TextConfig",
    "VisionConfig",
]
