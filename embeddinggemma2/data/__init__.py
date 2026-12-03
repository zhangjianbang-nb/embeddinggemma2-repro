"""Dataset types, synthetic smoke data, JSONL loading and collators."""

from .collator import MultimodalCollator, TextCollator
from .jsonl import JsonlDataset
from .pairs import PairedTextDataset, load_pairs
from .samples import AudioItem, ImageItem, MultimodalSample, TextSample, VideoItem
from .synthetic import SyntheticMultimodalDataset, SyntheticTextDataset, TOPICS

__all__ = [
    "AudioItem",
    "ImageItem",
    "JsonlDataset",
    "MultimodalCollator",
    "MultimodalSample",
    "PairedTextDataset",
    "SyntheticMultimodalDataset",
    "SyntheticTextDataset",
    "TOPICS",
    "TextCollator",
    "TextSample",
    "VideoItem",
    "load_pairs",
]
