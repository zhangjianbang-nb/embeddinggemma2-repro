import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from embeddinggemma2.quantization import (
    QATLinear,
    QuantizedLinear,
    convert_to_quantized,
    estimate_memory,
    fake_quant_symmetric,
    load_quantized,
    pack_int4,
    prepare_qat,
    q4_0_quantize,
    q4_c_quantize,
    save_quantized,
    unpack_int4,
)

from .helpers import tiny_model


class TestCore(unittest.TestCase):
    def test_pack_roundtrip(self):
        values = torch.randint(-8, 8, (4, 16), dtype=torch.int8)
        packed = pack_int4(values)
        restored = unpack_int4(packed, dtype=torch.int8)
        self.assertTrue(torch.equal(values, restored))

    def test_q4_0_error_bound(self):
        weight = torch.randn(64, 128)
        quantized = q4_0_quantize(weight, block_size=32)
        restored = quantized.dequantize()
        self.assertEqual(restored.shape, weight.shape)
        # llama.cpp Q4_0 maps the signed extreme exactly onto -8; the opposite
        # extreme can clip at 7, so the worst-case error is one full step.
        bound = quantized.scales.abs().max().item() + 1e-6
        self.assertLessEqual((weight - restored).abs().max().item(), bound)

    def test_q4_c_error_bound(self):
        weight = torch.randn(32, 64)
        quantized = q4_c_quantize(weight)
        restored = quantized.dequantize()
        bound = quantized.scales.max().item() / 2 + 1e-6
        self.assertLessEqual((weight - restored).abs().max().item(), bound)

    def test_fake_quant_straight_through(self):
        x = torch.randn(8, 16, requires_grad=True)
        y = fake_quant_symmetric(x, bits=4, dim=0)
        y.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.allclose(x.grad, torch.ones_like(x)))


class TestModules(unittest.TestCase):
    def test_quantized_linear_matches_float(self):
        linear = nn.Linear(64, 32)
        for scheme in ("int8", "q4_0", "q4_c"):
            quantized = QuantizedLinear(linear, scheme=scheme)
            x = torch.randn(4, 64)
            with torch.no_grad():
                expected = linear(x)
                actual = quantized(x)
            relative = (expected - actual).norm() / expected.norm()
            self.assertLess(relative.item(), 0.25, scheme)

    def test_chunked_dequant_matches_full(self):
        linear = nn.Linear(64, 32)
        x = torch.randn(3, 64)
        for scheme in ("int8", "q4_0", "q4_c"):
            quantized = QuantizedLinear(linear, scheme=scheme)
            with torch.no_grad():
                full = F.linear(x, quantized.dequantized_weight(), quantized.bias)
                # One row per chunk forces the chunked path.
                quantized.chunk_bytes = 64 * 4
                chunked = quantized(x)
            self.assertTrue(torch.allclose(full, chunked, atol=1e-6), scheme)

    def test_int8_fastpath_matches_dequantized(self):
        linear = nn.Linear(64, 32)
        quantized = QuantizedLinear(linear, scheme="w8a8", act_bits=8)
        x = torch.randn(5, 64)
        from embeddinggemma2.quantization.core import fake_quant_activation_int8

        with torch.no_grad():
            # The fast path must match fake-quantized activations times the
            # dequantized weight; integer accumulation differs only by float
            # rounding of the two scales.
            expected = F.linear(
                fake_quant_activation_int8(x), quantized.dequantized_weight(), quantized.bias
            )
            actual = quantized(x)
        self.assertLess(((expected - actual).norm() / expected.norm()).item(), 1e-5)

    def test_qat_linear_forward_and_grad(self):
        linear = nn.Linear(32, 16)
        qat = QATLinear(linear, weight_mode="q4_0")
        x = torch.randn(2, 32, requires_grad=True)
        out = qat(x)
        out.sum().backward()
        self.assertIsNotNone(linear.weight.grad)
        self.assertEqual(out.shape, (2, 16))

    def test_prepare_and_convert_tiny(self):
        model, _, _ = tiny_model()
        stats = prepare_qat(model, backbone_scheme="q4_0", vision_w8a8=True, freeze_audio=True)
        self.assertGreater(stats["backbone"], 0)
        ids = torch.randint(0, 200, (2, 8))
        mask = torch.ones_like(ids)
        model(input_ids=ids, attention_mask=mask)
        convert_to_quantized(model, backbone_scheme="q4_0", vision_w8a8=True)
        out = model(input_ids=ids, attention_mask=mask)
        self.assertEqual(out["embeddings"].shape, (2, 24))
        # A silently-zero dequantizer would normalise to a zero vector.
        self.assertGreater(out["embeddings"].norm(dim=-1).min().item(), 0.5)

    def test_memory_estimator(self):
        model, _, config = tiny_model()
        estimate = estimate_memory(model, backbone_scheme="q4_0")
        self.assertIn("text_backbone", estimate)
        self.assertIn("total", estimate)
        self.assertGreater(estimate["text_backbone"], 0)
        self.assertLessEqual(estimate["text_backbone"], estimate["total"])

    def test_save_load_quantized(self):
        model, _, _ = tiny_model()
        convert_to_quantized(model, backbone_scheme="q4_0")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quantized.safetensors"
            save_quantized(model, str(path))
            other, _, _ = tiny_model()
            convert_to_quantized(other, backbone_scheme="q4_0")
            result = load_quantized(other, str(path))
            self.assertEqual(result["missing_keys"], [])
            self.assertEqual(result["unexpected_keys"], [])


if __name__ == "__main__":
    unittest.main()
