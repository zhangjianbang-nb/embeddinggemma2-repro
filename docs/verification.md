# Verification log

This file records the checks performed before publishing the reproduction. The
commands below were run from the repository root on macOS arm64 with an
existing Python 3.12.16 environment (torch 2.15.0, numpy 2.5.5, Pillow 13.0.0,
safetensors 0.8.0). No packages were installed for verification.

## 1. Unit tests

```bash
python -m unittest discover -s . -p 'test_*.py' -t . -v
```

Result:

```text
Ran 51 tests in 2.084s

OK
```

The 51 cases cover configuration round-trips, bidirectional attention, MRL
truncation, image/audio preprocessing, placeholder expansion, text and
multimodal collators, all losses, retrieval metrics, the HTTP server, QAT/PTQ
packing and save/load, the trainer, checkpoint merging and the QAT tail stage.
Real-checkpoint tests are skipped automatically when
`$EG2_MODEL_DIR/model.safetensors` is absent.

## 2. Strict load of the official checkpoint

```python
import torch
from embeddinggemma2 import EmbeddingGemma2Config, EmbeddingGemma2Model

model_dir = "/path/to/embeddinggemma-2"
config = EmbeddingGemma2Config.from_json(f"{model_dir}/config.json")
model = EmbeddingGemma2Model(config)
report = model.load_checkpoint(
    f"{model_dir}/model.safetensors",
    strict=True,
    dtype=torch.bfloat16,
    device="cpu",
)
print(report)
print(model.parameter_breakdown())
print(model.num_parameters())
```

Result:

```text
{'missing_keys': [], 'unexpected_keys': []}
{'text_backbone': 271002624, 'vision_tower': 167364608,
 'audio_tower': 304824608, 'vision_adapter': 393216,
 'audio_adapter': 786432}
744371488
```

The module dtype after loading is `torch.bfloat16`, and the text forward pass
returns a finite unit-norm embedding:

```text
embedding_shape (1, 768)
norm [0.9999999403953552]
finite True
```

## 3. Real image + audio interleaved smoke test

A 96×64 RGB image was resized to a 6×6 patch grid (4 soft tokens after 3×3
pooling), and a 0.5-second 16 kHz waveform produced 48 mel frames (12 soft
tokens after 4× downsampling). The placeholders were expanded with
`expand_placeholders`, and the model encoded the interleaved sequence:

```text
image_patches (36, 768) image_tokens 4
audio_frames (48, 128) audio_tokens 12
expanded_len 23 image_slots 4 audio_slots 12
forward_seconds 0.15
embedding (1, 768) [0.9999997615814209]
```

This is a shape/numerical smoke test, not a semantic quality evaluation.

## 4. End-to-end `EmbeddingEncoder` check

The public inference API was exercised with the official checkpoint and
tokenizer (`transformers` 5.23.0) on CPU in bfloat16:

```python
from embeddinggemma2.inference import EmbeddingEncoder

encoder = EmbeddingEncoder.from_pretrained(
    "/path/to/embeddinggemma-2", dtype=torch.bfloat16, device="cpu"
)
query = encoder.encode_texts(["What causes the northern lights?"], task="search result")
document = encoder.encode_texts(
    ["The northern lights are caused by charged particles from the Sun."],
    task="search result",
    as_query=False,
)
image = encoder.encode_images([Image.new("RGB", (96, 64))], soft_tokens=4)
audio = encoder.encode_audio([torch.randn(8000)], sampling_rate=16000)
mixed = encoder.encode_interleaved(
    "photo <|image|> and sound <|audio|>",
    images=[Image.new("RGB", (96, 64))],
    audio=[torch.randn(8000)],
)
```

Result:

```text
load_seconds 5.2 dtype torch.bfloat16
text_seconds 0.16 torch.Size([1, 768]) torch.Size([1, 768])
cosine 0.875
media_seconds 57.69 torch.Size([1, 768]) torch.Size([1, 768]) torch.Size([1, 768])
media_norms [1.0] [1.0] [1.0]
finite True
```

The cosine value is a sanity check on a single query/document pair, not a
retrieval benchmark. Media encoding is CPU-bound in this environment; GPU/MPS
latency was not measured.

## 5. Scope caveats

- No pretraining at the paper's token budgets was performed.
- No MTEB/MIEB/MMEB/MSEB/MAEB benchmark numbers were reproduced.
- The official Gemini Embedding 2 distillation teacher is not public; the
  repository provides substitute teachers.
- Quantization correctness is tested on tiny models; on-device latency and
  post-quantization accuracy are not benchmarked.
