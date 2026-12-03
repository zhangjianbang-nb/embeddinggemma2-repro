import unittest

from embeddinggemma2.config import EmbeddingGemma2Config

from .helpers import MODEL_DIR, real_checkpoint_available


class TestTinyConfig(unittest.TestCase):
    def test_special_ids_fit_vocabulary(self):
        config = EmbeddingGemma2Config.tiny(vocab_size=256)
        for token_id in (
            config.boi_token_id,
            config.eoi_token_id,
            config.boa_token_id,
            config.eoa_token_id,
            config.image_token_id,
            config.audio_token_id,
            config.video_token_id,
        ):
            self.assertLess(token_id, config.text_config.vocab_size)

    def test_roundtrip(self):
        config = EmbeddingGemma2Config.tiny()
        restored = EmbeddingGemma2Config.from_dict(config.to_dict())
        self.assertEqual(restored.text_config.hidden_size, 32)
        self.assertEqual(restored.vision_config.pooling_kernel_size, 1)
        self.assertEqual(restored.audio_config.feature_size, 128)


@unittest.skipUnless(real_checkpoint_available(), f"checkpoint missing at {MODEL_DIR}")
class TestRealConfig(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = EmbeddingGemma2Config.from_json(MODEL_DIR / "config.json")

    def test_text_architecture(self):
        text = self.config.text_config
        self.assertEqual(text.num_hidden_layers, 24)
        self.assertEqual(text.hidden_size, 512)
        self.assertEqual(text.head_dim, 256)
        self.assertEqual(text.global_head_dim, 512)
        self.assertEqual(text.num_global_key_value_heads, 1)
        self.assertEqual(text.sliding_window, 512)
        self.assertEqual(text.vocab_size, 262144)
        global_layers = [
            i for i, kind in enumerate(text.layer_types) if kind == "full_attention"
        ]
        self.assertEqual(global_layers, [5, 11, 17, 23])

    def test_tower_dimensions(self):
        vision = self.config.vision_config
        audio = self.config.audio_config
        self.assertEqual(vision.hidden_size, 768)
        self.assertEqual(vision.num_hidden_layers, 16)
        self.assertEqual(vision.patch_size, 16)
        self.assertEqual(vision.pooling_kernel_size, 3)
        self.assertEqual(audio.hidden_size, 1024)
        self.assertEqual(audio.num_hidden_layers, 12)
        self.assertEqual(audio.subsampling_conv_channels, [128, 32])
        self.assertEqual(audio.attention_context_left, 13)
        self.assertEqual(audio.attention_chunk_size, 12)

    def test_special_tokens(self):
        self.assertEqual(self.config.boi_token_id, 255999)
        self.assertEqual(self.config.eoi_token_id, 258882)
        self.assertEqual(self.config.image_token_id, 258880)
        self.assertEqual(self.config.audio_token_id, 258881)
        self.assertEqual(self.config.video_token_id, 258884)
        self.assertEqual(self.config.boa_token_id, 256000)
        self.assertEqual(self.config.eoa_token_id, 258883)


if __name__ == "__main__":
    unittest.main()
