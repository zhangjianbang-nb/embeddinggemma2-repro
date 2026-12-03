# EmbeddingGemma 2 — Reproduction

An independent, from-scratch PyTorch reproduction of **EmbeddingGemma 2: Unified and Efficient Multimodal Representations** (arXiv:[2610.37364](https://arxiv.org/abs/2610.37364)), the open multimodal embedding model released by Google DeepMind.

This repository is **not** the official implementation. It re-implements the architecture, multimodal input pipeline, training objectives, distillation utilities, quantization schemes, inference API and HTTP server described in the paper and the public [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) checkpoint.

> **中文简介**：本仓库是对 EmbeddingGemma 2 论文与公开 checkpoint 的独立 PyTorch 复现，包含文本/图像/音频/视频统一嵌入、24 层双向文本骨干、ViT 视觉塔、USM/Conformer 音频塔、MRL 维度截断、三阶段训练课程、蒸馏、QAT/PTQ 量化、检索评估和一个零依赖 HTTP 服务。代码严格加载官方 `model.safetensors`（missing/unexpected 均为 0），51 个单元测试通过，并在真实 checkpoint 上完成了文本与图文音混合前向冒烟验证。仓库**不是**官方代码，也未复现论文的大规模预训练与 benchmark 数字。

---

## Verification at a glance

| Check | Result |
|---|---|
| Strict load of official `model.safetensors` | `missing_keys: []`, `unexpected_keys: []` |
| Unit tests | **51 passed** (`unittest`, 2.1 s) |
| Text forward (real checkpoint) | `(1, 768)`, L2 norm `1.0`, finite |
| Image + audio interleaved forward (real checkpoint) | `(1, 768)`, L2 norm `1.0`, finite |
| Parameter count | **744,371,488** (text 271.0M / vision 167.4M / audio 304.8M / adapters 1.18M) |
| Benchmark numbers reproduced | **No** — see [Known gaps](#known-gaps) |

Detailed commands and outputs are in [`docs/verification.md`](docs/verification.md).

---

## Architecture

The implementation mirrors the released `config.json` and the paper's Sections 2.1–2.2.

| Component | Configuration | Parameters |
|---|---|---:|
| **Text backbone** | 24 layers, 512 hidden, 2048 FFN, 4 query heads, GQA 2 local / 1 global KV heads, 5:1 local:global attention, sliding window 512, 262,144 vocab, 8,192-token context, projection-only per-layer embeddings (PLE), mean pooling, 512→768 projection | 271,002,624 |
| **Vision tower** | 16-layer ViT, 768 hidden, patch 16, 12 heads, 3×3 spatial pooling, 280 soft tokens per image by default | 167,364,608 |
| **Audio tower** | 12-layer USM/Conformer, 1024 hidden, 8 heads, 16 kHz log-mel frontend, 25 soft tokens per second | 304,824,608 |
| **Modality adapters** | RMSNorm (no scale) + linear projection into the 512-d text space | 1,179,648 |
| **Total** | | **744,371,488** |

Notes:

- The released config uses **full attention on layers 5, 11, 17 and 23** (0-based), with `head_dim=512` and 1 KV head on those layers; the other layers use `head_dim=256` and 2 KV heads.
- The model card's summary table lists a 1024-token sliding window; the released `config.json` and this implementation use **512**. The code follows the config.
- The text backbone is bidirectional (no causal mask), uses QK RMSNorm, no attention scaling after the norms, and a learned `layer_scalar` residual multiplier.
- PLE is **projection-only**: a shared 512-d token embedding is projected to `24 × 512` per-layer vectors, RMS-normalized, and gated into each layer. There is no per-layer token lookup table.
- Video is represented as one image block per sampled frame (default 1 fps, at most 32 frames), optionally interleaved with 1-second audio chunks.

---

## Repository layout

```text
embeddinggemma2/
  config.py                  # TextConfig / VisionConfig / AudioConfig / top-level config
  modeling/
    text.py                  # bidirectional backbone, PLE, per-layer head geometry
    vision.py                # ViT tower, patchify, 2-D position ids, spatial pooling
    audio.py                 # USM/Conformer tower + log-mel frontend
    multimodal.py            # adapters, placeholder expansion, video token assembly
    norm.py                  # RMSNorm, RoPE, bidirectional mask
    model.py                 # EmbeddingGemma2Model, checkpoint I/O
  data/
    samples.py               # TextSample / ImageItem / AudioItem / VideoItem
    collator.py              # text and multimodal collators
    jsonl.py                 # JSONL dataset
    synthetic.py             # deterministic smoke datasets
  losses.py                  # NCE, listwise, hinge, spread-out, distillation, MRL
  distill.py                 # HF / OpenAI-compatible / mock / local-model teachers
  prompts.py                 # task instruction prefixes (Appendix A)
  inference/
    preprocess.py            # image grid, log-mel audio, WAV reader, video sampling
    encoder.py               # EmbeddingEncoder API
    server.py                # stdlib HTTP server
  train/
    config.py                # three-stage curriculum and token budgets
    trainer.py               # training loop
    optim.py                 # AdamW groups, cosine schedule with warmup
    qat.py                   # QAT tail-patch stage
    checkpoint.py            # resumable checkpoints
    merge.py                 # checkpoint averaging / weighted merging
  quantization/
    core.py                  # Q4_0 / Q4_C packing, fake quantization
    modules.py               # QATLinear / QuantizedLinear
    audio.py                 # mixed-bit audio assignment
    api.py                   # QAT prepare, PTQ convert, export, memory estimate
  eval/
    retrieval.py             # Recall@k, MRR, NDCG, mAP
tests/                       # 51 unittest cases (tiny models + real-config checks)
docs/verification.md         # exact verification commands and outputs
```

---

## Quick start

### Requirements

- Python **3.10+**
- PyTorch **2.0+**
- NumPy, Pillow, safetensors
- Optional: `transformers` for `AutoTokenizer` and the Hugging Face teacher

```bash
pip install -r requirements.txt
# optional Hugging Face tokenizer / teacher support
pip install "transformers>=4.50"
```

The verification in this repository used an existing Python 3.12.16 environment with torch 2.15.0, numpy 2.5.5, Pillow 13.0.0 and safetensors 0.8.0. No packages were installed for the verification.

### 1. Load the official checkpoint

```python
import torch
from embeddinggemma2 import EmbeddingGemma2Config, EmbeddingGemma2Model

model_dir = "/path/to/embeddinggemma-2"

config = EmbeddingGemma2Config.from_json(f"{model_dir}/config.json")
model = EmbeddingGemma2Model(config)
report = model.load_checkpoint(
    f"{model_dir}/model.safetensors",
    strict=True,
    dtype=torch.bfloat16,   # casts the module, not just the checkpoint
    device="cpu",           # or "cuda" / "mps"
)
print(report)               # {'missing_keys': [], 'unexpected_keys': []}
print(model.num_parameters())  # 744371488
```

`load_checkpoint` accepts both the raw public checkpoint (`language_model.*`) and wrapper checkpoints with an extra `model.` prefix. It returns the missing/unexpected key lists so partial loads are visible.

### 2. Text embeddings

```python
import torch
from embeddinggemma2.inference import EmbeddingEncoder

encoder = EmbeddingEncoder.from_pretrained(
    "/path/to/embeddinggemma-2",
    dtype=torch.bfloat16,
    device="cpu",
)

query = encoder.encode_texts(
    ["What causes the northern lights?"],
    task="search result",
    as_query=True,
)
document = encoder.encode_texts(
    ["The northern lights are caused by charged particles from the Sun."],
    task="search result",
    as_query=False,          # applies "title: none | text: ..."
)
print(query.shape, document.shape)  # (1, 768) (1, 768)
print(torch.nn.functional.cosine_similarity(query, document))
```

Task prefixes follow Appendix A of the paper. Asymmetric tasks (`search result`, `question answering`, `fact checking`, `code retrieval`) use different query/document templates; symmetric tasks (`classification`, `clustering`, `sentence similarity`) use the same prefix on both sides.

MRL truncation is supported directly:

```python
small = encoder.encode_texts(["..."], truncate_dim=256)  # re-normalized to unit length
```

### 3. Images, audio and interleaved input

```python
import torch
from PIL import Image

image = Image.open("photo.jpg")
audio = torch.randn(16_000)  # 1 second, mono, 16 kHz

image_emb = encoder.encode_images([image], soft_tokens=280)
audio_emb = encoder.encode_audio([audio])
mixed_emb = encoder.encode_interleaved(
    "photo <|image|> and sound <|audio|>",
    images=[image],
    audio=[audio],
)
print(image_emb.shape, audio_emb.shape, mixed_emb.shape)  # all (1, 768)
```

The media placeholders are expanded to begin/end delimiters plus repeated soft-token slots:

```text
<|image|>  ->  <|image> [IMG] × N_vis <image|>
<|audio|>  ->  <|audio> [AUD] × N_aud <audio|>
<|video|>  ->  one image block per sampled frame, optional 1-second audio chunks
```

`expand_placeholders` and `build_video_token_ids` in `embeddinggemma2.modeling.multimodal` expose this logic directly.

### 4. HTTP embedding server

```python
from embeddinggemma2.inference import EmbeddingEncoder, serve

encoder = EmbeddingEncoder.from_pretrained(
    "/path/to/embeddinggemma-2",
    dtype=torch.bfloat16,
    device="cpu",
)
serve(encoder, host="127.0.0.1", port=8091)
```

Endpoints:

| Endpoint | Payload |
|---|---|
| `GET /health` | — |
| `POST /embed` | `{"texts": [...], "task": "search result", "dim": 768, "as_query": true}` |
| `POST /embed_image` | `{"images": [base64 PNG/JPEG, ...], "text": optional, "task": ..., "dim": ...}` |
| `POST /embed_audio` | `{"audio": [base64 16-bit PCM WAV, ...], "task": ..., "dim": ...}` |
| `POST /embed_video` | `{"frames": [base64, ...], "timestamps": [0, 1, ...], "task": ..., "dim": ...}` |
| `POST /embed_interleaved` | `{"text": "...", "images": [base64, ...], "audio": [base64 WAV, ...]}` |

The server is intentionally dependency-free (stdlib `http.server`) and single-process; use a production ASGI server for high-throughput deployments.

### 5. Training smoke test

```python
from embeddinggemma2.data import SyntheticTextDataset, TextCollator
from embeddinggemma2.train import EmbeddingTrainer, TrainingConfig

config = TrainingConfig(
    batch_size=2,
    max_steps=2,
    dims=(24,),
    weights={"nce": 1.0},
    save_every=0,
)
trainer = EmbeddingTrainer(
    model, tokenizer, config, TextCollator(tokenizer, max_length=64)
)
trainer.train(
    SyntheticTextDataset(size=4, num_hard_negatives=2),
    max_steps=2,
    output_dir="runs/smoke",
)
```

The paper's three-stage curriculum is encoded in `embeddinggemma2.train.STAGES`:

| Stage | Token budget | Objective |
|---|---:|---|
| `text_pretrain` | 300B | distillation + small NCE term |
| `multimodal_pretrain` | 2T | distillation on interleaved text/image/audio/video |
| `multimodal_finetune` | 600B | NCE + hinge calibration + spread-out, with MRL |

`stage_config("text_pretrain", ...)` returns a preset. The token budgets are metadata from the paper; this repository does not include the paper's training data or compute.

### 6. Quantization

```python
from embeddinggemma2.quantization import ptq_convert, estimate_memory, save_quantized

stats = ptq_convert(model, backbone_scheme="q4_0", vision_w8a8=True)
print(stats)
print(estimate_memory(model, backbone_scheme="q4_0"))
save_quantized(model, "quantized.safetensors")
```

Implemented schemes:

- **Q4_0** — 4-bit weights with one FP16 scale per 32-weight block (llama.cpp style).
- **Q4_C** — 4-bit weights with one FP16 scale per output channel.
- **W8A8** — INT8 vision-tower weights and activations.
- **Mixed-bit audio** — 8/4/2-bit weights for the early/middle/late thirds by default; override with `audio_bits`.
- **QAT tail** — fake-quantization wrappers plus a short distillation tail before conversion.

---

## Tests

The tests use `unittest` (no pytest dependency) and a deterministic character tokenizer with tiny models. Real-checkpoint tests are skipped automatically when the checkpoint is absent.

```bash
# from the repository root
python -m unittest discover -s . -p 'test_*.py' -t . -v
```

Expected result with the official checkpoint available:

```text
Ran 51 tests in 2.084s

OK
```

`tests/helpers.py` reads `EG2_MODEL_DIR` and defaults to `/Users/whu/workspace/models/embeddinggemma-2`. Point it at your local checkpoint for the real-config tests:

```bash
EG2_MODEL_DIR=/path/to/embeddinggemma-2 \
  python -m unittest discover -s . -p 'test_*.py' -t . -v
```

The `-t .` flag is required because the tests use package-relative imports (`from .helpers import ...`).

---

## Reproduction choices and known gaps

This is an architecture/algorithm reproduction, not a claim of paper-level results.

- **No large-scale pretraining.** The repository contains the training loop, losses and curriculum metadata, but not the paper's data mixture, compute budget or trained-from-scratch weights. The released checkpoint is used for inference verification.
- **No benchmark reproduction.** MTEB, MIEB, MMEB, MSEB and MAEB numbers in the model card are **not** reproduced here.
- **Teacher substitution.** The paper distills from Gemini Embedding 2. That teacher is not public. The code provides `HFTextTeacher`, `OpenAICompatibleTeacher`, `LocalModelTeacher` and `MockTeacher` as substitutes; the paper's exact teacher targets cannot be recreated from the public release alone.
- **Undisclosed hyper-parameters.** The paper does not publish every optimizer detail, temperature or hinge margin. Defaults in `TrainingConfig` and `losses.py` are documented reproduction choices, not official values.
- **Simplified media frontends.** Audio accepts 16-bit PCM WAV at 16 kHz (resampled linearly if needed); video sampling defaults to 1 fps and at most 32 frames. The official processor may use additional normalization, clipping and codec paths.
- **Quantization is a reference implementation.** The packing and fake-quantization code is tested numerically on tiny models, but on-device latency, kernel support and accuracy after quantization are not benchmarked.
- **HTTP server is a demo.** It uses `ThreadingHTTPServer` and JSON/base64 payloads; it is not intended for production throughput or security.
- **License.** No license file is declared for this independent reproduction. The official model weights and paper are released under Apache-2.0; review the official model card before redistributing weights or using the code commercially.

---

## Citation

If you use the paper or the official checkpoint, cite the original work:

```bibtex
@article{embeddinggemma2,
  title   = {EmbeddingGemma 2: Unified and Efficient Multimodal Representations},
  author  = {Google DeepMind},
  journal = {arXiv preprint arXiv:2610.37364},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.37364}
}
```

If you reference this reproduction, link to the repository rather than citing it as the original paper.

---

## Acknowledgements

- Google DeepMind for the paper and the public `google/embeddinggemma-2` checkpoint.
- The Gemma 4 architecture, USM/Conformer audio tower and Matryoshka representation learning line of work that the paper builds on.
- The open-source PyTorch, safetensors and Pillow ecosystems used by this reproduction.
