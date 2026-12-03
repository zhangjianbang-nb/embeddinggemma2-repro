import json
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

import torch
from PIL import Image

from embeddinggemma2.eval import evaluate_retrieval, retrieve
from embeddinggemma2.inference import EmbeddingEncoder
from embeddinggemma2.inference.preprocess import image_grid
from embeddinggemma2.inference.server import EmbeddingRequestHandler

from .helpers import MODEL_DIR, real_checkpoint_available, tiny_model


class TestEncoder(unittest.TestCase):
    def setUp(self):
        model, tokenizer, config = tiny_model()
        self.encoder = EmbeddingEncoder(model, tokenizer, config, device="cpu")
        self.image = Image.new("RGB", (64, 48), (20, 120, 200))

    def test_text(self):
        out = self.encoder.encode_texts(["hello", "world"], task="search result")
        self.assertEqual(out.shape, (2, 24))
        self.assertTrue(torch.allclose(out.norm(dim=-1), torch.ones(2), atol=1e-5))

    def test_image(self):
        out = self.encoder.encode_images([self.image])
        self.assertEqual(out.shape, (1, 24))
        self.assertAlmostEqual(out.norm().item(), 1.0, places=5)

    def test_audio(self):
        out = self.encoder.encode_audio([torch.randn(16_000)])
        self.assertEqual(out.shape, (1, 24))

    def test_interleaved(self):
        out = self.encoder.encode_interleaved(
            "photo <|image|> and sound <|audio|>",
            images=[self.image],
            audio=[torch.randn(8_000)],
        )
        self.assertEqual(out.shape, (1, 24))
        self.assertAlmostEqual(out.norm().item(), 1.0, places=5)

    def test_target_side(self):
        out = self.encoder.encode_interleaved(
            "<|image|>",
            images=[self.image],
            task="search result",
            as_query=False,
            title="a title",
        )
        self.assertEqual(out.shape, (1, 24))


@unittest.skipUnless(real_checkpoint_available(), f"checkpoint missing at {MODEL_DIR}")
class TestImageGrids(unittest.TestCase):
    def test_budgets(self):
        from embeddinggemma2.config import EmbeddingGemma2Config

        config = EmbeddingGemma2Config.from_json(MODEL_DIR / "config.json").vision_config
        for budget in (70, 140, 280, 560, 1120):
            height, width = image_grid(config, budget, aspect=1.0)
            self.assertEqual(height * width, budget * config.pooling_kernel_size**2)
            self.assertEqual(height % config.pooling_kernel_size, 0)
            self.assertEqual(width % config.pooling_kernel_size, 0)


class TestMetrics(unittest.TestCase):
    def test_perfect_retrieval(self):
        embeddings = torch.eye(8)
        metrics = evaluate_retrieval(embeddings, embeddings, list(range(8)), ks=(1, 5))
        self.assertEqual(metrics["recall@1"], 1.0)
        self.assertEqual(metrics["mrr@10"], 1.0)
        self.assertEqual(metrics["ndcg@10"], 1.0)
        self.assertEqual(metrics["map"], 1.0)

    def test_retrieve(self):
        embeddings = torch.eye(4)
        result = retrieve(embeddings, embeddings, k=2)
        self.assertEqual(result["indices"].shape, (4, 2))
        self.assertEqual(result["indices"][0, 0].item(), 0)


class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model, tokenizer, config = tiny_model()
        encoder = EmbeddingEncoder(model, tokenizer, config, device="cpu")
        handler = EmbeddingRequestHandler.factory(encoder)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _post(self, path, payload):
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode())

    def test_health(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health") as response:
            payload = json.loads(response.read().decode())
        self.assertEqual(payload["status"], "ok")

    def test_embed(self):
        payload = self._post("/embed", {"texts": ["hello", "world"], "task": "search result"})
        self.assertEqual(payload["count"], 2)
        self.assertEqual(payload["dim"], 24)


if __name__ == "__main__":
    unittest.main()
