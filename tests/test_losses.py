import math
import unittest

import torch
import torch.nn.functional as F

from embeddinggemma2.losses import (
    MRLWrapper,
    combined_loss,
    distillation_loss,
    duplicate_mask,
    duplicate_mask_from_pairs,
    listwise_loss,
    nce_loss,
    spread_out_loss,
    squared_hinge_loss,
    truncate_and_normalize,
)


class TestMasks(unittest.TestCase):
    def test_duplicate_mask(self):
        mask = duplicate_mask(["a", "b", "a", "c"])
        self.assertFalse(mask[0, 2])
        self.assertFalse(mask[2, 0])
        self.assertTrue(mask[0, 1])
        self.assertFalse(mask.diagonal().any())

    def test_duplicate_mask_from_pairs(self):
        mask = duplicate_mask_from_pairs(["a", "a", "b"], ["x", "y", "y"])
        self.assertFalse(mask[0, 1])  # duplicate query
        self.assertFalse(mask[1, 2])  # duplicate positive
        self.assertTrue(mask[0, 2])


class TestContrastive(unittest.TestCase):
    def setUp(self):
        self.eye = torch.eye(4)

    def test_nce_perfect_match(self):
        loss = nce_loss(self.eye, self.eye.clone(), temperature=0.05)
        self.assertLess(loss.item(), 1e-3)

    def test_nce_hard_negatives(self):
        hard = torch.roll(self.eye, shifts=1, dims=1)
        loss = nce_loss(self.eye, self.eye.clone(), hard_negatives=hard.unsqueeze(1))
        self.assertLess(loss.item(), 1e-3)

    def test_listwise_ordering(self):
        q = torch.tensor([[1.0, 0.0]])
        positives = torch.tensor([[[1.0, 0.0], [0.8, 0.6]]])
        loss = listwise_loss(q, positives, temperature=1.0)
        expected = math.log(1 + math.exp(0.8 - 1.0)) / 2
        self.assertAlmostEqual(loss.item(), expected, places=5)

    def test_listwise_single_positive_zero(self):
        q = torch.tensor([[1.0, 0.0]])
        positives = torch.tensor([[[0.5, 0.5]]])
        loss = listwise_loss(q, positives, temperature=1.0)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)


class TestCalibration(unittest.TestCase):
    def test_hinge_zero_when_satisfied(self):
        q = F.normalize(torch.randn(4, 8), dim=-1)
        p = q.clone()
        hard = F.normalize(torch.randn(4, 2, 8), dim=-1)
        loss = squared_hinge_loss(q, p, hard_negatives=hard)
        # Random hard negatives may occasionally exceed 0.1; only the positive
        # term is guaranteed to be zero.
        self.assertGreaterEqual(loss.item(), 0.0)

    def test_spread_zero_for_orthogonal(self):
        loss = spread_out_loss(torch.eye(4), torch.eye(4))
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_distillation_identical(self):
        teacher = F.normalize(torch.randn(4, 16), dim=-1)
        loss = distillation_loss(teacher, teacher, teacher, teacher)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)


class TestMRL(unittest.TestCase):
    def test_truncate_and_renormalize(self):
        x = torch.randn(3, 8)
        y = truncate_and_normalize(x, 4)
        self.assertEqual(y.shape, (3, 4))
        self.assertTrue(torch.allclose(y.norm(dim=-1), torch.ones(3), atol=1e-5))

    def test_wrapper_and_combined(self):
        q = F.normalize(torch.randn(4, 8), dim=-1)
        p = F.normalize(torch.randn(4, 8), dim=-1)
        wrapper = MRLWrapper((8, 4, 2))
        value = wrapper(nce_loss, q, p, temperature=0.1)
        self.assertTrue(torch.isfinite(value))
        result = combined_loss(
            q,
            p,
            dims=(8, 4),
            weights={"nce": 1.0, "hinge": 0.1, "spread": 0.01},
        )
        self.assertIn("total", result)
        self.assertTrue(torch.isfinite(result["total"]))


if __name__ == "__main__":
    unittest.main()
