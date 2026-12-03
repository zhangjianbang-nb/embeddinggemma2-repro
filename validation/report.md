# EmbeddingGemma 2 small-data validation report

Result: **PASS** (23/23 checks)

## text_retrieval

| metric | value |
| --- | --- |
| pairs | 128 |
| recall@1 | 0.835938 |
| mrr@10 | 0.912109 |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| recall@1 | 0.835938 | >= 0.75 | ✅ |
| mrr@10 | 0.912109 | >= 0.85 | ✅ |

## mrl

| metric | value |
| --- | --- |
| recall@1_768 | 0.835938 |
| recall@1_512 | 0.835938 |
| recall@1_256 | 0.859375 |
| recall@1_128 | 0.820312 |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| recall@1_768 | 0.835938 | >= 0.75 | ✅ |
| recall@1_128 | 0.820312 | >= 0.55 | ✅ |
| 768_minus_128 | 0.015625 | <= 0.25 | ✅ |

## image_text

| metric | value |
| --- | --- |
| image_to_text_recall@1 | 0.875000 |
| text_to_image_recall@1 | 0.875000 |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| image_to_text_recall@1 | 0.875000 | >= 0.75 | ✅ |
| text_to_image_recall@1 | 0.875000 | >= 0.75 | ✅ |

## audio_text

| metric | value |
| --- | --- |
| source | macOS say speech |
| audio_to_text_recall@1 | 1.000000 |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| audio_to_text_recall@1 | 1.000000 | >= 0.5 | ✅ |

## video_order

| metric | value |
| --- | --- |
| correct_caption_similarity | 0.805444 |
| swapped_caption_similarity | 0.805221 |
| forward_reverse_embedding_distance | 0.053853 |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| correct_minus_swapped | 0.000223 | > 0.0 | ✅ |
| embedding_distance | 0.053853 | > 0.01 | ✅ |

## interleaved

| metric | value |
| --- | --- |
| match_vs_mismatch_cosine | 0.938570 |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| match_vs_mismatch_cosine | 0.938570 | < 0.995 | ✅ |

## batch_invariance

| metric | value |
| --- | --- |
| max_abs_diff | 0.000000 |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| max_abs_diff | 0.000000 | <= 0.0001 | ✅ |

## chunked_media

| metric | value |
| --- | --- |
| max_abs_diff | 0.000000 |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| max_abs_diff | 0.000000 | <= 1e-05 | ✅ |

## quantization

| metric | value |
| --- | --- |
| q4_0_cosine | 0.992913 |
| q4_0_recall@1 | 0.875000 |
| q4_c_cosine | 0.978539 |
| q4_c_recall@1 | 0.843750 |
| int8_cosine | 0.999934 |
| int8_recall@1 | 0.875000 |
| w8a8_cosine | 0.999598 |
| w8a8_recall@1 | 0.875000 |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| q4_0_cosine | 0.992913 | >= 0.95 | ✅ |
| q4_0_recall_drop | 0.000000 | <= 0.05 | ✅ |
| q4_c_cosine | 0.978539 | >= 0.95 | ✅ |
| q4_c_recall_drop | 0.031250 | <= 0.05 | ✅ |
| int8_cosine | 0.999934 | >= 0.99 | ✅ |
| int8_recall_drop | 0.000000 | <= 0.05 | ✅ |
| w8a8_cosine | 0.999598 | >= 0.99 | ✅ |
| w8a8_recall_drop | 0.000000 | <= 0.05 | ✅ |

## training_pipeline

| metric | value |
| --- | --- |
| final_loss | 3.205150 |
| checkpoint_files | model.safetensors,training_state.pt |

| check | value | criterion | pass |
| --- | --- | --- | --- |
| finite_loss | 1.000000 | >= 1.0 | ✅ |
| checkpoint_written | 2.000000 | >= 2.0 | ✅ |
