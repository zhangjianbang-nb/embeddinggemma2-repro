# Numerical alignment with the official `transformers` implementation

- Model: `/Users/whu/workspace/models/embeddinggemma-2`
- Device / dtype: `cpu` / float32
- Created: 2026-12-03T11:54:51.935441+00:00
- Cases: **11/11 passed**

Both models are loaded from the same `model.safetensors`. The reference
column is `transformers.AutoModel`; the candidate column is this
repository's implementation. `max abs` is the largest element-wise
difference; `layers` reports the worst layer of the stack.

| case | shape | max abs | mean abs | cosine | worst layer | status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `text_last_hidden_state` | 3x12x768 | 0.000e+00 | 0.000e+00 | 1.000000477 | 0.000e+00 | PASS |
| `text_mean_pooled` | 3x768 | 0.000e+00 | 0.000e+00 | 1.000000000 | — | PASS |
| `text_normalized_embedding` | 3x768 | 0.000e+00 | 0.000e+00 | 1.000000238 | — | PASS |
| `text_top_level_hidden_state` | 3x12x768 | 0.000e+00 | 0.000e+00 | 1.000000477 | — | PASS |
| `vision_soft_tokens` | 256x512 | 0.000e+00 | 0.000e+00 | 1.000000477 | 0.000e+00 | PASS |
| `image_in_text_hidden_state` | 1x264x768 | 0.000e+00 | 0.000e+00 | 1.000004530 | 0.000e+00 | PASS |
| `image_in_text_mean_pooled` | 1x768 | 0.000e+00 | 0.000e+00 | 0.999999881 | — | PASS |
| `audio_last_hidden_state` | 1x25x1536 | 0.000e+00 | 0.000e+00 | 1.000000477 | 0.000e+00 | PASS |
| `audio_output_mask` | 1x25 | 0.000e+00 | 0.000e+00 | 1.000000000 | — | PASS |
| `audio_projected_soft_tokens` | 25x512 | 0.000e+00 | 0.000e+00 | 1.000000000 | — | PASS |
| `audio_log_mel_frontend` | 99x128 | 4.768e-07 | 1.412e-08 | 1.000000000 | — | PASS |

Layer-by-layer details (including the per-layer max-abs curves) are in
`docs/hf_parity.json`.
