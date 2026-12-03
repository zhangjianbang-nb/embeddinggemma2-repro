# Verification log

This file records the checks performed before publishing the reproduction. The
commands below were run from the repository root on macOS arm64 with an
existing Python 3.12.16 environment (torch 2.15.0, numpy 2.5.5, Pillow 13.0.0,
safetensors 0.8.0, transformers 5.23.0). No packages were installed for
verification.

## 1. Unit tests

```bash
python -m unittest discover -s . -p 'test_*.py' -t . -v
```

Result:

```text
Ran 54 tests in 1.656s

OK
```

The 54 cases cover configuration round-trips, bidirectional attention, MRL
truncation, image/audio preprocessing, placeholder expansion, text and
multimodal collators, all losses, retrieval metrics, the HTTP server, QAT/PTQ
packing, chunked dequantization, int8 GEMM parity, fused inference GEMMs,
save/load, the trainer, checkpoint merging and the QAT tail stage.
Real-checkpoint tests are skipped automatically when
`$EG2_MODEL_DIR/model.safetensors` is absent.

## 2. Strict load of the official checkpoint

```python
import torch
from embeddinggemma2 import EmbeddingGemma2Config, EmbeddingGemma2Model

model_dir = "/Users/whu/workspace/models/embeddinggemma-2"
config = EmbeddingGemma2Config.from_json(f"{model_dir}/config.json")
model = EmbeddingGemma2Model(config)
report = model.load_checkpoint(
    f"{model_dir}/model.safetensors",
    strict=True,
    dtype=torch.float32,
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

The text forward pass returns a finite unit-norm embedding:

```text
embedding_shape (1, 768)
norm [0.9999999403953552]
finite True
```

## 3. Numerical parity with the official `transformers` implementation

`scripts/align_hf.py` loads the same checkpoint through
`transformers.AutoModel` and through this repository, then compares final
outputs and every transformer layer.

```bash
python scripts/align_hf.py --device cpu
```

Result: **11/11 cases passed**.

| case | shape | max abs | mean abs | cosine |
|---|---|---:|---:|---:|
| `text_last_hidden_state` (24 layers) | 3×12×768 | 0.0 | 0.0 | 1.0 |
| `text_mean_pooled` | 3×768 | 0.0 | 0.0 | 1.0 |
| `text_normalized_embedding` | 3×768 | 0.0 | 0.0 | 1.0 |
| `text_top_level_hidden_state` | 3×12×768 | 0.0 | 0.0 | 1.0 |
| `vision_soft_tokens` (16 layers) | 256×512 | 0.0 | 0.0 | 1.0 |
| `image_in_text_hidden_state` (24 layers) | 1×264×768 | 0.0 | 0.0 | 1.0 |
| `image_in_text_mean_pooled` | 1×768 | 0.0 | 0.0 | 1.0 |
| `audio_last_hidden_state` (12 layers) | 1×25×1536 | 0.0 | 0.0 | 1.0 |
| `audio_output_mask` | 1×25 | 0.0 | 0.0 | 1.0 |
| `audio_projected_soft_tokens` | 25×512 | 0.0 | 0.0 | 1.0 |
| `audio_log_mel_frontend` | 99×128 | 4.77e-7 | 1.41e-8 | 1.0 |

The per-layer max-abs curves are in `docs/hf_parity.json`; the human-readable
table is `docs/hf_parity.md`.

## 4. Small-data behavioural validation

```bash
python validation/run_validation.py
```

Result: **PASS (23/23 checks)**.

| suite | metric | value |
|---|---|---:|
| text retrieval (128 real all-nli pairs) | Recall@1 / MRR@10 | 0.835938 / 0.912109 |
| MRL | Recall@1 768/512/256/128 | 0.835938 / 0.835938 / 0.859375 / 0.820312 |
| image↔text | Recall@1 both directions | 0.875 / 0.875 |
| audio↔text (macOS `say` spoken digits) | Recall@1 | 1.0 |
| video order | forward−reverse distance / correct−swapped | 0.053853 / 0.000223 |
| interleaved | match-vs-mismatch cosine | 0.938570 |
| batch invariance | max abs diff | 0.0 |
| chunked media | max abs diff | 0.0 |
| quantization | q4_0 / q4_c / int8 / w8a8 cosine | 0.992913 / 0.978539 / 0.999934 / 0.999598 |
| quantization | Recall@1 drop q4_0 / q4_c / int8 / w8a8 | 0.0 / 0.03125 / 0.0 / 0.0 |
| training pipeline | finite loss + checkpoint written | PASS |

The full report is `validation/report.md` / `validation/report.json`. The
video-order margin is positive but small; this is a smoke-level ordering
check, not a video retrieval benchmark.

## 5. Real-data training smoke test

```bash
python scripts/train_allnli.py \
  --model-dir /Users/whu/workspace/models/embeddinggemma-2 \
  --steps 12 --device cpu
```

Result:

```text
before: Recall@1 0.835938, MRR@10 0.912109
step 1 loss 0.526510
step 2 loss 0.526082
step 3 loss 0.201455
step 4 loss 0.049924
step 5 loss 0.015391
step 6 loss 0.051058
step 7 loss 0.039379
step 8 loss 0.011641
step 9 loss 1.712283   # batch-level spike
step 10 loss 0.006672
step 11 loss 0.004134
step 12 loss 0.013737
after: Recall@1 0.812500, MRR@10 0.890560
```

The loss decreases by ~38×, but Recall@1 drops slightly because the base
checkpoint is already strong and 12 steps overfit the 512 training pairs.
This is a pipeline smoke test, not a quality claim.

## 6. Two-process DDP smoke test

```bash
MASTER_ADDR=127.0.0.1 GLOO_SOCKET_IFNAME=lo0 \
python -m torch.distributed.run --nproc_per_node=2 --master_port=29517 \
  scripts/ddp_smoke.py
```

Result:

```text
{"rank": 1, "world": 2, "step": 2, "loss": 3.9333384037017822, "files": []}
{"rank": 0, "world": 2, "step": 2, "loss": 3.9333384037017822,
 "files": ["model.safetensors", "training_state.pt"]}
```

Both ranks see the same global loss (global negatives are gathered with
gradients); only rank 0 writes the checkpoint.

## 7. Quantization operator benchmark

```bash
python scripts/quant_benchmark.py --device mps
```

Result (batch 32/512, 2048×512 projection):

| scheme | rel err | max err | ms | packed MB | compression |
|---|---:|---:|---:|---:|---:|
| q4_0 | 0.0650 | 0.1547 | 0.74 | 0.57 | 7.01× |
| q4_c | 0.0713 | 0.2175 | 0.27 | 1.01 | 3.95× |
| int8 | 0.0039 | 0.0105 | 0.18 | 1.01 | 3.95× |
| w8a8 | 0.0083 | 0.0219 | 0.07 | 1.01 | 3.95× |
| float32 | 0.0 | 0.0 | 0.06 | 4.00 | 1.00× |

On this Mac's MPS, float32 GEMM is faster than the chunked quantized path for
these small projection shapes; the quantized path's benefit is memory
compression, not latency. Int8 `torch._int_mm` is the fast path where
available.

## 8. Encoder benchmark

```bash
python scripts/bench_encoder.py \
  --model-dir /Users/whu/workspace/models/embeddinggemma-2 --device mps
```

Result:

```text
float32: 0.421 s, Recall@1 0.828125
fused:   0.227 s, 1.853× speedup, cosine 1.0, Recall@1 0.828125
q4_0:    0.592 s, 0.711× speedup, cosine 0.990034, Recall@1 0.8125
```

Fusion is a clear win. The chunked q4_0 path is slower on this MPS setup but
reduces memory; CUDA's int8 `torch._int_mm` path is the intended fast path.

## 9. Scope caveats

- No pretraining at the paper's token budgets was performed.
- No MTEB/MIEB/MMEB/MSEB/MAEB benchmark numbers were reproduced.
- The official Gemini Embedding 2 distillation teacher is not public; the
  repository provides substitute teachers.
- DDP was validated on CPU/gloo with two processes, not multi-GPU NCCL.
- Quantization latency/error is measured on this Mac's MPS, not on a Pixel
  device or a production CUDA server.
- The small-data validation is behavioural, not a benchmark: text/image/audio
  suites use 128 pairs or a handful of synthetic items, and the video-order
  margin is small (`0.000223`).
