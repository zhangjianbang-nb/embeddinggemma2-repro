# Paper → code → test → evidence traceability

This table maps every load-bearing claim in **EmbeddingGemma 2: Unified and
Efficient Multimodal Representations** (arXiv 2610.37364) to the code that
implements it, the test that exercises it, and the numerical evidence that
supports the mapping.

Alignment levels:

| Level | Meaning |
| --- | --- |
| **exact** | Bit-identical (max abs difference `0.0`) to the official `transformers` implementation on the same checkpoint and inputs. |
| **equivalent** | Same equations and semantics; implementation details (data layout, chunking, fused GEMMs) differ but are numerically checked. |
| **approximate** | The paper's data, teacher or compute budget is substituted with a smaller public proxy. |
| **not reproduced** | The paper reports a benchmark or ablation number that this repository does not claim to reproduce. |

The exact-parity evidence is produced by `scripts/align_hf.py` and stored in
`docs/hf_parity.md` / `docs/hf_parity.json`. The small-data behavioural
evidence is produced by `validation/run_validation.py` and stored in
`validation/report.md`.

---

## 1. Architecture and input pipeline

| Paper location | Claim | Code | Tests / evidence | Alignment |
| --- | --- | --- | --- | --- |
| §2.1 Backbone | 24-layer bidirectional transformer, `d_M=512`, `d=768`; mean pool, linear projection, L2 normalize. | `embeddinggemma2/modeling/text.py:317` (`TextModel`), `:417` (`pool`), `:350` (`forward`); `embeddinggemma2/config.py:28` (`TextConfig`). | `tests/test_model_tiny.py:18`, `tests/test_config.py:36`; HF parity `text_last_hidden_state` / `text_mean_pooled` = `0.0`. | **exact** |
| §2.1 PLE | `P_l = RMSNorm(p_l(T_in))`, `G_l = GELU(g_l(H'_l))`, `U_l = RMSNorm(u_l(G_l ⊙ P_l))`, `H_l = H'_l + U_l`; projection-only, no PLE lookup table. | `embeddinggemma2/modeling/text.py:43` (`TextPLE`), `:76` (`PLEBlock`), `:100` (`_effective_weight`). | `tests/test_model_tiny.py:18`; HF parity all 24 text layers = `0.0`; Table 2 ablation numbers not reproduced. | **exact** (math) / **not reproduced** (Table 2 numbers) |
| §2.1 Modality encoders | ViT patch 16; two stride-2 convs + 12 Conformer layers; `d_V=768`, `d_A=1536`; adapters `φ_vis`, `φ_aud` project to `d_M`. | `embeddinggemma2/modeling/vision.py:257` (`VisionModel`); `embeddinggemma2/modeling/audio.py:330` (`AudioModel`); `embeddinggemma2/modeling/multimodal.py:27` (`MultimodalEmbedder`). | `tests/test_model_tiny.py:71`, `:87`; HF parity `vision_soft_tokens`, `audio_last_hidden_state`, `audio_projected_soft_tokens` = `0.0`. | **exact** |
| §2.2 Text input | Tokenize, embed, wrap with BOS/EOS; sequence length up to 8192. | `embeddinggemma2/data/collator.py:24` (`TextCollator`), `:170` (`MultimodalCollator`); `embeddinggemma2/prompts.py:74`. | `tests/test_model_tiny.py:135`, `:147`; `tests/test_inference.py:24`; validation text recall@1 `0.835938`. | **equivalent** |
| §2.2 Images | 280 soft tokens default (configurable 70/140/280/560/1120); delimiter tokens `<|SOI|>` / `<|EOI|>`; spatial 3×3 pooling. | `embeddinggemma2/modeling/vision.py:395` (`preprocess_image`), `:356` (`resize_for_patch_budget`); `embeddinggemma2/inference/preprocess.py:38` (`image_grid`); `embeddinggemma2/data/collator.py:99`. | `tests/test_model_tiny.py:65`, `tests/test_inference.py:60`; validation image↔text recall@1 `0.875/0.875`; HF parity `image_in_text_*` = `0.0`. | **exact** (tower) / **equivalent** (preprocessing) |
| §2.2 Audio | 40 ms chunks, 128-bin log-mel, 25 soft tokens/s, `<|SOA|>` / `<|EOA|>`. | `embeddinggemma2/modeling/audio.py:414` (`log_mel_spectrogram`), `:480` (`mel_filter_bank`); `embeddinggemma2/inference/preprocess.py:101` (`prepare_audio`); `embeddinggemma2/data/collator.py:144`. | `tests/test_model_tiny.py:81`, `:87`; validation spoken-digit audio→text recall@1 `1.0`; HF parity `audio_log_mel_frontend` max abs `4.77e-7`. | **exact** (tower) / **equivalent** (front-end, `4.77e-7`) |
| §2.2 Video | 1 fps sampling, at most 32 frames, optional 1-second audio interleaving, `MM:SS` timestamps, 140 tokens/frame during training. | `embeddinggemma2/modeling/multimodal.py:155` (`format_timestamp`), `:162` (`sample_video_timestamps`), `:194` (`build_video_token_ids`); `embeddinggemma2/inference/preprocess.py:145` (`prepare_video`), `:168` (`sample_video`). | `tests/test_model_tiny.py:118`; validation video forward/reverse distance `0.053853`, correct−swapped margin `0.000223` (small but positive). | **equivalent** |
| §2.2 Interleaving | Ordered segments `T(x) = <|BOS|> ⊕ T_1 ⊕ … ⊕ T_M ⊕ <|EOS|>`; placeholders replaced by projected soft tokens. | `embeddinggemma2/modeling/multimodal.py:48` (`expand_placeholders`); `embeddinggemma2/modeling/model.py:143` (`forward` masked-scatter path). | `tests/test_model_tiny.py:102`, `:147`; validation match-vs-mismatch cosine `0.938570`; HF parity `image_in_text_hidden_state` = `0.0`. | **exact** (text+image path) |
| Eq. (1) | `q_i = f(P(M_n(T(t_q ⊕ q_i))))`, `p±_i = f(P(M_n(T(t_p ⊕ p±_i))))`. | `embeddinggemma2/prompts.py:74` (`format_query`), `:81` (`format_target`), `:93` (`format_symmetric`); `embeddinggemma2/inference/encoder.py:97` (`encode_texts`). | `tests/test_inference.py:24`, `:47`; validation uses `task: search result` and `task: sentence similarity`. | **equivalent** |

---

## 2. Training objectives

| Paper location | Claim | Code | Tests / evidence | Alignment |
| --- | --- | --- | --- | --- |
| Eq. (2) NCE | In-batch, hard-negative and same-tower negatives; temperature `τ`; duplicate masking. | `embeddinggemma2/losses.py:87` (`nce_loss`), `:36` (`_masked_logits`), `:32` (`_normalize`). | `tests/test_losses.py:40`, `:44`; validation text retrieval recall@1 `0.835938`, MRR@10 `0.912109`. | **equivalent** |
| Eq. (3) `1_TN` | Mask false negatives when `q_i=q_j` or `p+_i=p+_j`. | `embeddinggemma2/losses.py:50` (`duplicate_mask`), `:64` (`duplicate_mask_from_pairs`); used by `embeddinggemma2/train/trainer.py:256` (`compute_loss`). | `tests/test_losses.py:22`, `:29`; DDP smoke deduplicates repeated tail samples. | **equivalent** |
| Eq. (4) Listwise | Plackett–Luce over `P` ordered positives; contrast each rank against lower ranks plus hard/in-batch negatives. | `embeddinggemma2/losses.py:139` (`listwise_loss`). | `tests/test_losses.py:49`, `:56`; no real listwise dataset in the small-data validation. | **equivalent** (unit-tested) / **approximate** (data) |
| Eq. (5) Spread-out | Second-moment GOR term over query and positive pairs. | `embeddinggemma2/losses.py:241` (`spread_out_loss`); weight `0.01` in `embeddinggemma2/train/config.py:72`. | `tests/test_losses.py:73`; `tests/test_training.py:21`. | **equivalent** |
| Eq. (6) Distillation | Match truncated, L2-normalized teacher embeddings for query, positive and hard negatives. | `embeddinggemma2/losses.py:262` (`distillation_loss`); `embeddinggemma2/distill.py:32` (`Teacher`), `:57` (`HFTextTeacher`), `:110` (`OpenAICompatibleTeacher`), `:142` (`MockTeacher`), `:174` (`LocalModelTeacher`). | `tests/test_losses.py:77`; `tests/test_training.py:21`. | **equivalent** (loss) / **approximate** (Gemini Embedding 2 teacher is not public; substitutes are provided) |
| §2.3 MRL | 768/512/256/128 nested dimensions; each loss applied to overlapping sub-dimensions. | `embeddinggemma2/losses.py:74` (`truncate_and_normalize`), `:313` (`MRLWrapper`); `embeddinggemma2/train/config.py:31` (`dims`). | `tests/test_losses.py:84`, `:90`; `tests/test_model_tiny.py:37`; validation MRL recall@1 768/512/256/128 = `0.835938/0.835938/0.859375/0.820312`. | **equivalent** |
| §2.3 Squared hinge | Calibrate absolute positive/hard-negative scores. | `embeddinggemma2/losses.py:207` (`squared_hinge_loss`); margins `0.9/0.1` in `embeddinggemma2/train/config.py:33-34`. | `tests/test_losses.py:64`; `tests/test_training.py:21`. | **equivalent** |

---

## 3. Recipe, curriculum and quantization

| Paper location | Claim | Code | Tests / evidence | Alignment |
| --- | --- | --- | --- | --- |
| §2.4 Initialization | Start from Gemma 4; switch causal to bidirectional; remove PLE lookup; add pooling/projection/normalization; vision trainable, audio frozen. | `embeddinggemma2/modeling/norm.py:214` (`build_bidirectional_mask`); `embeddinggemma2/train/config.py:40-41` (`freeze_vision`, `freeze_audio`); `embeddinggemma2/train/trainer.py:94` (freezing). | `tests/test_model_tiny.py:26` (bidirectional attention); `tests/test_config.py:36`; HF parity text layers = `0.0`. | **equivalent** |
| §2.4 Curriculum | ~300B text pre-finetuning, ~2T multimodal pre-finetuning, ~600B multimodal finetuning. | `embeddinggemma2/train/config.py:44` (`STAGES`), `:80` (`stage_config`), `:100` (`estimate_steps`); `embeddinggemma2/train/trainer.py:458` (`train`). | `tests/test_training.py:21`; `scripts/train_allnli.py` (real 512/128 pairs, 12 steps); validation `training_pipeline` finite loss (latest `1.712342`). | **approximate** (token budgets are metadata; no 2.9T-token run) |
| §2.4 Model merging | Average the final and an earlier checkpoint from one finetuning trajectory. | `embeddinggemma2/train/merge.py:11` (`merge_state_dicts`), `:47` (`merge_checkpoints`). | `tests/test_training.py:58`, `:65`. | **equivalent** |
| §2.4 QAT / Table 1 | Backbone Q4_0 (per-block int4) or Q4_C (per-channel int4); vision W8A8; audio 8-bit activations with 2/4/8-bit weights by layer cluster; audio frozen; post-merging tail-patch QAT. | `embeddinggemma2/quantization/core.py:112` (`Q4_0Tensor`), `:162` (`Q4_CTensor`), `:191` (`Int8Tensor`); `embeddinggemma2/quantization/modules.py:26` (`QATLinear`), `:63` (`QuantizedLinear`), `:271` (`prepare_qat`), `:337` (`convert_to_quantized`); `embeddinggemma2/quantization/audio.py:17` (`audio_layer_bits`); `embeddinggemma2/train/qat.py:20` (`run_qat_tail`). | `tests/test_quantization.py:28-129`; `tests/test_training.py:73`; validation quantization: q4_0 cosine `0.992913` / recall drop `0.0`, q4_c `0.978539` / `0.03125`, int8 `0.999934` / `0.0`, w8a8 `0.999598` / `0.0`; `scripts/quant_benchmark.py` latency/memory. | **equivalent** (schemes) / **not reproduced** (Table 1 benchmark numbers) |
| §3.1 PLE ablation | Projection-only beats a dedicated PLE lookup table (Table 2). | Same `TextPLE` / `PLEBlock` as §2.1; no lookup table is instantiated. | HF parity text layers = `0.0`; Table 2 numbers not reproduced. | **exact** (implementation) / **not reproduced** (Table 2 numbers) |
| §3.2 Finetuning stage | Replace distillation with contrastive + spread-out; add MRL; smaller LR/batch; higher-quality data. | `embeddinggemma2/train/config.py:68-76` (`multimodal_finetune` weights); `embeddinggemma2/train/trainer.py:256` (`compute_loss`). | `tests/test_training.py:21`; validation training pipeline; Table 3 numbers not reproduced. | **equivalent** (recipe) / **not reproduced** (Table 3 numbers) |
| §3.3 Vision encoder training | Trainable vision encoder beats frozen (Table 4). | `embeddinggemma2/train/config.py:40` (`freeze_vision`); `embeddinggemma2/train/trainer.py:94`. | `tests/test_training.py:21`; Table 4 numbers not reproduced. | **equivalent** (switch) / **not reproduced** (Table 4 numbers) |
| §3.4 Vision budgets | 70/140/280/560/1120 soft tokens; 280 image / 140 video training; inference-time scaling. | `embeddinggemma2/modeling/vision.py:395` (`preprocess_image`), `:408` (budget validation); `embeddinggemma2/inference/preprocess.py:38` (`image_grid`); `embeddinggemma2/inference/encoder.py:198` (`encode_images` `soft_tokens` argument). | `tests/test_inference.py:60`; validation image path uses default 280; Table 5 numbers not reproduced. | **equivalent** (support) / **not reproduced** (Table 5 numbers) |
| §4 Evaluation | Recall@k, MRR, NDCG, mAP retrieval metrics. | `embeddinggemma2/eval/retrieval.py:36` (`recall_at_k`), `:51` (`mrr_at_k`), `:68` (`ndcg_at_k`), `:87` (`mean_average_precision`), `:108` (`evaluate_retrieval`). | `tests/test_inference.py:72`, `:80`; validation text/image/audio/MRL metrics. | **equivalent** |
| Appendix A | Task instruction prefixes for search, QA, fact checking, code, classification, clustering, similarity. | `embeddinggemma2/prompts.py:74-93`; task table in `embeddinggemma2/prompts.py` constants. | `tests/test_inference.py:47`; validation uses search and sentence-similarity prefixes. | **exact** (strings) |

---

## 4. Engineering additions beyond the paper

These are not paper claims, but they make the reproduction usable and are
covered by tests/benchmarks:

| Feature | Code | Evidence |
| --- | --- | --- |
| DDP with global in-batch negatives and gradient-preserving all-gather | `embeddinggemma2/train/distributed.py:68` (`wrap_ddp`), `:89` (`_AllGatherWithGrad`), `:151` (`gather_contrastive_batch`) | `scripts/ddp_smoke.py`: 2-process gloo, both ranks loss `3.9333`, only rank 0 writes files. |
| Gradient accumulation with partial-window rescale and non-finite skip | `embeddinggemma2/train/trainer.py:338` (`train_step`), `:366` (`optimizer_step`), `:397` (`flush_gradients`) | `tests/test_training.py:21`; DDP smoke uses `grad_accum=2`. |
| Atomic checkpoints with optimizer/scheduler/scaler/RNG | `embeddinggemma2/train/checkpoint.py:36` (`save_training_state`), `:72` (`load_training_state`), `:96` (`save_weights`) | `tests/test_training.py:21`. |
| Chunked dequantize + int8 integer GEMM | `embeddinggemma2/quantization/modules.py:162` (`_dequantize_rows`), `:182` (`_forward_chunked`), `:202` (`_forward_int8`) | `tests/test_quantization.py:71`, `:83`; `scripts/quant_benchmark.py` (MPS, batch 32/512): q4_0 rel err ~`0.065`, q4_c ~`0.071`, int8 ~`0.0039`, w8a8 ~`0.0083–0.0092`; packed memory 4–7× smaller. |
| Fused QKV and gate/up inference GEMMs | `embeddinggemma2/modeling/text.py:157` (`TextAttention`), `:115` (`TextMLP`), `:434` (`enable_inference_fusion`) | `tests/test_model_tiny.py:44` (fused vs unfused atol `2e-5`); `scripts/bench_encoder.py`: fused `1.853×` faster, cosine `1.0`; Q4_0 `0.711×` (slower on MPS), cosine `0.990034`, Recall@1 `0.8125` vs float `0.828125`. |
| Batch invariance and chunked media | `embeddinggemma2/inference/encoder.py:156` (`_encode_media`); `embeddinggemma2/modeling/model.py:56` (`_vision_features`), `:97` (`_audio_features`) | Validation `batch_invariance` max abs `0.0`; `chunked_media` max abs `0.0`. |
| HTTP embedding server | `embeddinggemma2/inference/server.py:39` (`EmbeddingRequestHandler`), `:155` (`serve`) | `tests/test_inference.py:112`, `:117`. |
| Real-data training | `embeddinggemma2/data/pairs.py:50` (`PairedTextDataset`); `scripts/train_allnli.py`; `data/allnli/pairs.jsonl` (512 train / 128 test real NLI pairs). | 12 steps in 27 s on the official checkpoint: loss `0.5265 → 0.0137`; Recall@1 `0.8359 → 0.8125` (base model already strong; this is a smoke test, not a quality claim). |

---

## 5. Known deviations and non-claims

1. **No 2.9T-token pretraining.** The repository implements the curriculum
   metadata and a working trainer, but does not train from scratch. The
   released checkpoint is used for inference and small-data fine-tuning.
2. **No benchmark reproduction.** MTEB, MIEB, MMEB, MSEB and MAEB numbers in
   the paper/model card are not reproduced.
3. **Teacher substitution.** Gemini Embedding 2 is not public. The repository
   provides HF, OpenAI-compatible, local-model and mock teachers; the exact
   paper targets cannot be recreated from the public release.
4. **Ablation tables are not reproduced.** Tables 1–5 are mapped to the code
   switches that implement the corresponding design, but their reported
   scores are not claimed.
5. **Video semantics are weak in the synthetic validation.** The forward vs
   reversed-shape test produces a positive but small margin (`0.000223`) and a
   distance of `0.053853`; this is a smoke-level ordering check, not a video
   retrieval benchmark.
6. **DDP was validated on CPU/gloo with two processes.** NCCL multi-GPU
   behaviour is implemented but was not exercised on this machine.
7. **Quantization speed is hardware-dependent.** On this Mac's MPS, float32
   GEMM is faster than the chunked quantized path for the small projection
   shapes tested; the quantized path's benefit here is memory compression
   (4–7×), not latency. Int8 `torch._int_mm` is the fast path where available.

---

## 6. How to regenerate the evidence

```bash
# 1. Exact parity with the official transformers implementation
python scripts/align_hf.py --device cpu
# -> docs/hf_parity.md, docs/hf_parity.json

# 2. Unit tests
python -m unittest discover -s . -p 'test_*.py' -t . -v

# 3. Small-data behavioural validation
python validation/run_validation.py
# -> validation/report.md, validation/report.json

# 4. Real-data training smoke test (official checkpoint)
python scripts/train_allnli.py --model-dir /path/to/embeddinggemma-2 --steps 12

# 5. Quantization / encoder benchmarks
python scripts/quant_benchmark.py --device mps
python scripts/bench_encoder.py --model-dir /path/to/embeddinggemma-2 --device mps
```
