import tempfile
import unittest
from pathlib import Path

import torch

from embeddinggemma2.data import SyntheticTextDataset, TextCollator
from embeddinggemma2.train import (
    EmbeddingTrainer,
    TrainingConfig,
    load_training_state,
    merge_state_dicts,
    run_qat_tail,
)
from embeddinggemma2.train.optim import create_optimizer

from .helpers import tiny_model


class TestTrainer(unittest.TestCase):
    def test_two_steps_and_checkpoint(self):
        model, tokenizer, _ = tiny_model()
        config = TrainingConfig(
            batch_size=2,
            grad_accum=1,
            max_steps=2,
            warmup_steps=1,
            dims=(24, 16),
            weights={"nce": 1.0, "hinge": 0.1, "spread": 0.01},
            save_every=0,
            log_every=1,
        )
        trainer = EmbeddingTrainer(
            model, tokenizer, config, TextCollator(tokenizer, max_length=64)
        )
        with tempfile.TemporaryDirectory() as directory:
            losses = trainer.train(
                SyntheticTextDataset(size=4, num_hard_negatives=2),
                max_steps=2,
                output_dir=directory,
                verbose=False,
            )
            self.assertTrue(torch.isfinite(torch.tensor(losses["total"])))
            self.assertTrue((Path(directory) / "model.safetensors").exists())
            self.assertTrue((Path(directory) / "training_state.pt").exists())
            payload = load_training_state(str(Path(directory) / "training_state.pt"))
            self.assertEqual(payload["step"], 2)

    def test_optimizer_groups(self):
        model, _, _ = tiny_model()
        optimizer = create_optimizer(model, lr=1e-4, weight_decay=0.01)
        self.assertEqual(len(optimizer.param_groups), 2)
        self.assertGreater(len(optimizer.param_groups[0]["params"]), 0)
        self.assertGreater(len(optimizer.param_groups[1]["params"]), 0)


class TestMerge(unittest.TestCase):
    def test_average(self):
        a = {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor([3], dtype=torch.long)}
        b = {"w": torch.tensor([3.0, 4.0]), "n": torch.tensor([9], dtype=torch.long)}
        merged = merge_state_dicts([a, b])
        self.assertTrue(torch.allclose(merged["w"], torch.tensor([2.0, 3.0])))
        self.assertEqual(merged["n"].item(), 3)

    def test_weighted(self):
        a = {"w": torch.tensor([0.0])}
        b = {"w": torch.tensor([10.0])}
        merged = merge_state_dicts([a, b], weights=[3, 1])
        self.assertAlmostEqual(merged["w"].item(), 2.5)


class TestQAT(unittest.TestCase):
    def test_qat_tail_and_convert(self):
        model, tokenizer, _ = tiny_model()
        config = TrainingConfig(
            batch_size=2,
            max_steps=1,
            warmup_steps=0,
            dims=(24,),
            weights={"distill": 1.0, "nce": 0.1},
            save_every=0,
            log_every=1,
        )
        with tempfile.TemporaryDirectory() as directory:
            stats = run_qat_tail(
                model,
                tokenizer,
                SyntheticTextDataset(size=2, num_hard_negatives=1),
                TextCollator(tokenizer, max_length=64),
                config,
                steps=1,
                output_dir=directory,
            )
        self.assertEqual(stats["steps"], 1)
        self.assertGreater(stats["qat"]["backbone"], 0)
        device = next(model.parameters()).device
        ids = torch.randint(0, 200, (1, 8), device=device)
        mask = torch.ones_like(ids)
        out = model(input_ids=ids, attention_mask=mask)
        self.assertEqual(out["embeddings"].shape, (1, 24))


if __name__ == "__main__":
    unittest.main()
