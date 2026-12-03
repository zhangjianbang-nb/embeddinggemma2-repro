import unittest

import torch
from PIL import Image

from embeddinggemma2.data import MultimodalCollator, SyntheticMultimodalDataset, TextCollator, TextSample
from embeddinggemma2.inference.preprocess import prepare_audio, prepare_image
from embeddinggemma2.modeling.multimodal import build_video_token_ids, expand_placeholders

from .helpers import tiny_model


class TestTextModel(unittest.TestCase):
    def setUp(self):
        self.model, _, self.config = tiny_model()
        self.model.eval()

    def test_forward_shapes_and_normalization(self):
        ids = torch.randint(0, 200, (2, 8))
        mask = torch.ones_like(ids)
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=mask)
        self.assertEqual(out["embeddings"].shape, (2, 24))
        self.assertTrue(torch.allclose(out["embeddings"].norm(dim=-1), torch.ones(2), atol=1e-5))

    def test_bidirectional_attention(self):
        first = torch.tensor([[2, 5, 6, 7, 1]])
        second = torch.tensor([[2, 5, 6, 9, 1]])
        mask = torch.ones_like(first)
        with torch.no_grad():
            a = self.model(input_ids=first, attention_mask=mask)["last_hidden_state"]
            b = self.model(input_ids=second, attention_mask=mask)["last_hidden_state"]
        # A change at position 3 must influence position 1 if attention is
        # bidirectional.
        self.assertGreater((a[0, 1] - b[0, 1]).abs().max().item(), 1e-5)

    def test_mrl_truncation(self):
        ids = torch.randint(0, 200, (1, 6))
        mask = torch.ones_like(ids)
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=mask, truncate_dim=8)
        self.assertEqual(out["embeddings"].shape, (1, 8))

    def test_inference_fusion_matches_unfused(self):
        ids = torch.randint(0, 200, (2, 7))
        mask = torch.ones_like(ids)
        with torch.no_grad():
            plain = self.model(input_ids=ids, attention_mask=mask)["embeddings"]
            self.model.enable_inference_fusion(True)
            fused = self.model(input_ids=ids, attention_mask=mask)["embeddings"]
        self.assertTrue(torch.allclose(plain, fused, atol=2e-5))
        # Fusion caches weights, so a dtype move must invalidate the cache.
        self.model.to(torch.float64)
        self.model.enable_inference_fusion(True)
        with torch.no_grad():
            wide = self.model(input_ids=ids, attention_mask=mask)["embeddings"]
        self.assertEqual(wide.dtype, torch.float64)


class TestVisionAndAudio(unittest.TestCase):
    def setUp(self):
        self.model, _, self.config = tiny_model()
        self.model.eval()

    def test_prepare_image_grid(self):
        image = Image.new("RGB", (80, 60), (10, 20, 30))
        item = prepare_image(image, self.config.vision_config, soft_tokens=4)
        self.assertEqual(item.pixel_values.shape, (4, 3 * 4 * 4))
        self.assertEqual(item.position_ids.shape, (4, 2))

    def test_vision_forward(self):
        image = Image.new("RGB", (80, 60), (10, 20, 30))
        item = prepare_image(image, self.config.vision_config, soft_tokens=4)
        with torch.no_grad():
            features, mask = self.model.vision_tower(
                item.pixel_values.unsqueeze(0), item.position_ids.unsqueeze(0)
            )
        self.assertEqual(features.shape, (1, 4, 32))
        self.assertEqual(int(mask.sum()), 4)

    def test_prepare_audio_tokens(self):
        waveform = torch.randn(16_000)
        item = prepare_audio(waveform, 16_000, self.config.audio_config)
        self.assertEqual(item.input_features.shape[1], 128)
        self.assertEqual(item.num_soft_tokens, item.input_features.shape[0] // 4)

    def test_audio_forward(self):
        waveform = torch.randn(16_000)
        item = prepare_audio(waveform, 16_000, self.config.audio_config)
        with torch.no_grad():
            features, mask = self.model.audio_tower(
                item.input_features.unsqueeze(0), item.attention_mask.unsqueeze(0)
            )
        self.assertEqual(features.shape[0], 1)
        self.assertEqual(int(mask.sum()), item.num_soft_tokens)


class TestPlaceholders(unittest.TestCase):
    def setUp(self):
        _, _, self.config = tiny_model()

    def test_expand_image_audio_video(self):
        ids = torch.tensor(
            [self.config.image_token_id, self.config.audio_token_id, self.config.video_token_id]
        )
        expanded = expand_placeholders(
            ids,
            self.config,
            image_token_counts=[4],
            audio_token_counts=[2],
            video_token_counts=[3],
        )
        self.assertEqual(int(expanded.image_mask.sum()), 4)
        self.assertEqual(int(expanded.audio_mask.sum()), 2)
        self.assertEqual(int(expanded.video_mask.sum()), 3)
        self.assertEqual(expanded.input_ids[0].item(), self.config.boi_token_id)

    def test_build_video_tokens(self):
        ids = build_video_token_ids(
            [0, 1],
            4,
            self.config,
            audio_token_counts=[2, 2],
        )
        self.assertEqual(ids.count(self.config.boi_token_id), 2)
        self.assertEqual(ids.count(self.config.video_token_id), 8)
        self.assertEqual(ids.count(self.config.boa_token_id), 2)


class TestCollatorAndForward(unittest.TestCase):
    def setUp(self):
        self.model, self.tokenizer, self.config = tiny_model()
        self.model.eval()

    def test_text_collator(self):
        collator = TextCollator(self.tokenizer, max_length=64)
        batch = collator(
            [
                TextSample("a query", "a passage", hard_negatives=["n1", "n2"]),
                TextSample("another query", "another passage", hard_negatives=["n3"]),
            ]
        )
        self.assertEqual(batch["query_input_ids"].shape[0], 2)
        self.assertEqual(batch["hard_negative_input_ids"].shape[:2], (2, 2))
        self.assertEqual(batch["hard_negative_counts"].tolist(), [2, 1])

    def test_multimodal_collator_and_forward(self):
        dataset = SyntheticMultimodalDataset(self.config, size=2, num_hard_negatives=1)
        collator = MultimodalCollator(self.tokenizer, self.config, max_length=256)
        batch = collator([dataset[0], dataset[1]])
        self.assertIn("query_pixel_values", batch)
        self.assertIn("query_input_features", batch)
        self.assertEqual(batch["hard_negative_input_ids"].shape[0], 2)

        with torch.no_grad():
            q = self.model(
                input_ids=batch["query_input_ids"],
                attention_mask=batch["query_attention_mask"],
                pixel_values=batch["query_pixel_values"],
                image_position_ids=batch["query_image_position_ids"],
                num_soft_tokens_per_image=batch["query_num_soft_tokens_per_image"],
                input_features=batch["query_input_features"],
                input_features_mask=batch["query_input_features_mask"],
                num_soft_tokens_per_audio=batch["query_num_soft_tokens_per_audio"],
            )["embeddings"]
            p = self.model(
                input_ids=batch["positive_input_ids"],
                attention_mask=batch["positive_attention_mask"],
                pixel_values=batch["positive_pixel_values"],
                image_position_ids=batch["positive_image_position_ids"],
                num_soft_tokens_per_image=batch["positive_num_soft_tokens_per_image"],
                input_features=batch["positive_input_features"],
                input_features_mask=batch["positive_input_features_mask"],
                num_soft_tokens_per_audio=batch["positive_num_soft_tokens_per_audio"],
            )["embeddings"]
        self.assertEqual(q.shape, (2, 24))
        self.assertEqual(p.shape, (2, 24))
        self.assertTrue(torch.isfinite(q).all())


if __name__ == "__main__":
    unittest.main()
