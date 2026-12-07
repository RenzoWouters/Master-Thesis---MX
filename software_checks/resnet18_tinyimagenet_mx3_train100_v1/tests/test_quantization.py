"""Numerical regression against the included, unchanged legacy adapters.

These tests use synthetic tensors, never research data or trained checkpoints.
The reference code lives in provenance/legacy_mx3, so no local absolute path is
needed. STE tests check the intended surrogate derivative, not finite differences
of the discontinuous forward quantizer.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

from mxpilot import quantization as q
from mxpilot.codecs import LEGACY_SHA256


PROJECT = Path(__file__).resolve().parents[1]


@contextmanager
def legacy_adapter():
    """Import the archived source in an isolated temporary module namespace."""
    aliases = {"mx_e4m3": q.high, "mx_format": q.middle, "mx_e2m1": q.low}
    with mock.patch.dict(sys.modules, aliases):
        for name in ("mx_adapter", "joint_adapter", "posthoc_truncation", "trunc_adapter"):
            path = PROJECT / "provenance" / "legacy_mx3" / (name + ".py")
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        yield sys.modules["trunc_adapter"]


class NumericalRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_numerical_codecs_are_byte_identical_to_validated_bundle(self):
        for filename, expected in LEGACY_SHA256.items():
            with self.subTest(codec=filename):
                actual = hashlib.sha256((PROJECT / "mxpilot" / "codecs" / filename).read_bytes()).hexdigest()
                self.assertEqual(actual, expected)

    def test_G_codes_scales_decoded_bits_and_gradients_match_legacy(self):
        generator = torch.Generator().manual_seed(20261009)
        samples = [
            torch.randn(3, 5, 3, 3, generator=generator) * 0.17,
            torch.randn(4, 9, 1, 1, generator=generator) * 1.7,
            torch.zeros(2, 35),
            torch.tensor([[0., -0., 1e-40, -1e-40, 1e-20, -1e-20,
                           0.001, -0.03, 0.125, -0.75, 4., -9.]], dtype=torch.float32),
        ]
        with legacy_adapter() as old:
            for sample in samples:
                with self.subTest(shape=tuple(sample.shape), magnitude=float(sample.abs().max())):
                    w_new = sample.clone().requires_grad_()
                    w_old = sample.clone().requires_grad_()
                    g_new = q.effective_reference_weight(w_new)
                    g_old = old.effective_reference_weight(w_old)
                    self.assertTrue(torch.equal(g_new.view(torch.int32), g_old.view(torch.int32)))
                    chain_new, chain_old = q.encode_chain(g_new), old.encode_chain(g_old)
                    upstream = torch.randn(sample.shape, generator=generator)
                    for precision, bit in zip(q.MX_PRECISIONS, (8, 6, 4)):
                        new, ref = chain_new[precision], chain_old[bit]
                        self.assertTrue(torch.equal(new.codes, ref.codes), precision)
                        self.assertTrue(torch.equal(new.scale_codes, ref.scale_codes), precision)
                        self.assertFalse(new.codes.requires_grad)
                        self.assertFalse(new.scale_codes.requires_grad)
                        self.assertTrue(torch.equal(new.decode().view(torch.int32), ref.decode().view(torch.int32)))
                        # Each mode must build a fresh G graph after the previous backward.
                        w_new.grad = w_old.grad = None
                        out_new = q.decode_with_identity_ste(q.effective_reference_weight(w_new), new, precision)
                        out_old = old._CachedCodeSTE.apply(old.effective_reference_weight(w_old),
                                                          ref.codes, ref.scale_codes, bit)
                        out_new.backward(upstream)
                        out_old.backward(upstream)
                        self.assertTrue(torch.equal(w_new.grad, w_old.grad), precision)
                        self.assertTrue(bool(torch.isfinite(w_new.grad).all()))

    def test_exhaustive_finite_source_codes_and_signed_zero(self):
        codes = [c for c in range(256) if c not in (127, 255)] + [0, 128]
        source = q.high.MXTensor(torch.tensor(codes, dtype=torch.uint8).reshape(1, 8, 32),
                                 torch.full((1, 8), 127, dtype=torch.uint8), (1, 256))
        before = source.codes.clone(), source.scale_codes.clone()
        with legacy_adapter() as old:
            new, ref = q.code_chain(source), old.code_chain(source)
            for precision, bit in zip(q.MX_PRECISIONS, (8, 6, 4)):
                self.assertTrue(torch.equal(new[precision].codes, ref[bit].codes))
                self.assertTrue(torch.equal(new[precision].scale_codes, ref[bit].scale_codes))
                self.assertTrue(torch.equal(new[precision].decode().view(torch.int32), ref[bit].decode().view(torch.int32)))
        for precision in ("E2M3", "E2M1"):
            self.assertTrue(bool((new[precision].scale_codes == 133).all()))
            self.assertFalse(bool(torch.signbit(new[precision].decode()[0, -2])))
            self.assertTrue(bool(torch.signbit(new[precision].decode()[0, -1])))
        self.assertTrue(torch.equal(source.codes, before[0]))
        self.assertTrue(torch.equal(source.scale_codes, before[1]))

    def test_scale_plus_six_fails_instead_of_clamping_or_wrapping(self):
        def source(scale):
            return q.high.MXTensor(torch.zeros(1, 1, 32, dtype=torch.uint8),
                                   torch.tensor([[scale]], dtype=torch.uint8), (1, 32))
        chain = q.code_chain(source(248))
        self.assertEqual(chain["E4M3"].scale_codes.item(), 248)
        self.assertEqual(chain["E2M3"].scale_codes.item(), 254)
        self.assertEqual(chain["E2M1"].scale_codes.item(), 254)
        for scale in range(249, 255):
            with self.subTest(scale=scale), self.assertRaisesRegex(ValueError, "geen clipping"):
                q.code_chain(source(scale))
        with self.assertRaises(ValueError):
            q.code_chain(source(255))

    def test_padding_rounding_ties_and_subnormals(self):
        # Adjacent E4 codes 56/57/58 are 1, 1.125, 1.25: ties choose even code.
        values = torch.tensor([1.0625, 1.1875, -1.0625, -1.1875], dtype=torch.float64)
        self.assertEqual(q.high.encode_elements(values).tolist(), [56, 58, 184, 186])
        weight = torch.zeros(2, 35)
        weight[0, 0], weight[0, 1] = 1e-40, -1e-40
        weight[1, 0], weight[1, 1] = 1., -1.
        for mx in q.encode_chain(weight).values():
            self.assertTrue(bool((mx.codes[:, -1, 3:] == 0).all()))
            decoded = mx.decode()
            self.assertEqual(decoded[0, 0].item(), 0.)
            self.assertTrue(bool(torch.signbit(decoded[0, 1])))

    def test_STE_is_identity_to_G_without_scale64_gradient(self):
        generator = torch.Generator().manual_seed(31)
        effective = (torch.randn(2, 35, generator=generator) * .2).requires_grad_()
        upstream = torch.randn(2, 35, generator=generator)
        chain = q.encode_chain(effective)
        for precision in q.MX_PRECISIONS:
            effective.grad = None
            decoded = q.decode_with_identity_ste(effective, chain[precision], precision)
            self.assertTrue(torch.equal(decoded.view(torch.int32), chain[precision].decode().view(torch.int32)))
            decoded.backward(upstream)
            self.assertTrue(torch.equal(effective.grad, upstream))

    def test_detached_mean_in_G_and_zero_guard(self):
        value = torch.tensor([[.01, -.13, .25, -.6]], requires_grad=True)
        g = q.effective_reference_weight(value)
        g.sum().backward()
        actual = value.grad.clone()
        reference = value.detach().clone().requires_grad_()
        bounded = reference.tanh()
        expected = bounded / bounded.abs().max() * reference.detach().abs().mean()
        expected.sum().backward()
        self.assertTrue(torch.equal(actual, reference.grad))
        wrong = value.detach().clone().requires_grad_()
        (wrong.tanh() / wrong.tanh().abs().max() * wrong.abs().mean()).sum().backward()
        self.assertFalse(torch.equal(actual, wrong.grad))
        zero = torch.zeros(2, 35, requires_grad=True)
        q.effective_reference_weight(zero).sum().backward()
        self.assertTrue(torch.equal(zero.grad, torch.zeros_like(zero)))

    def test_nonfinite_or_non_FP32_master_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                q.effective_reference_weight(torch.full((1, 32), value))
        with self.assertRaises(ValueError):
            q.effective_reference_weight(torch.zeros(1, 32, dtype=torch.float64))


class SourceCacheTests(unittest.TestCase):
    def test_one_source_three_independent_backward_graphs_no_lower_encoder(self):
        quantizer = q.MXWeightQuantizer()
        weight = torch.tensor([[.03, -.11, .2, -.5]], requires_grad=True)
        masters = weight.detach().clone()
        quantizer._begin_source_cycle()
        try:
            with (mock.patch.object(q.high, "encode_tensor", wraps=q.high.encode_tensor) as encode,
                  mock.patch.object(q.middle, "encode_tensor", side_effect=AssertionError("direct E2M3")),
                  mock.patch.object(q.low, "encode_tensor", side_effect=AssertionError("direct E2M1"))):
                for precision in q.MX_PRECISIONS:
                    quantizer(weight, precision).sum().backward()
                self.assertEqual(encode.call_count, 1)
                quantizer._assert_codes_unchanged()
            self.assertTrue(bool(torch.isfinite(weight.grad).all()))
            self.assertTrue(torch.equal(weight.detach(), masters))
        finally:
            quantizer._reset_cache()
        self.assertTrue(quantizer.cache_is_empty)

    def test_master_and_source_code_mutation_are_detected(self):
        for mutate_codes in (False, True):
            with self.subTest(mutate_codes=mutate_codes):
                quantizer = q.MXWeightQuantizer()
                weight = torch.ones(1, 32, requires_grad=True)
                quantizer._begin_source_cycle()
                try:
                    quantizer(weight, "E4M3")
                    with torch.no_grad():
                        if mutate_codes:
                            quantizer._chain["E4M3"].codes[0, 0, 0] = 0
                        else:
                            weight.add_(.01)
                    with self.assertRaisesRegex(ValueError, "gewijzigd"):
                        quantizer(weight, "E2M3")
                finally:
                    quantizer._reset_cache()

    def test_FP32_is_raw_master_evaluation_only(self):
        quantizer = q.MXWeightQuantizer()
        weight = torch.tensor([[.03, -.11, .2, -.5]], requires_grad=True)
        with self.assertRaisesRegex(ValueError, "uitsluitend evaluatie"):
            quantizer(weight, "FP32")
        quantizer.eval()
        with (mock.patch.object(q, "effective_reference_weight", side_effect=AssertionError("G must be bypassed")),
              mock.patch.object(q.high, "encode_tensor", side_effect=AssertionError("encoding must be bypassed"))):
            self.assertIs(quantizer(weight, "fp32"), weight)
        self.assertEqual(quantizer.high_encodings, 0)


if __name__ == "__main__":
    unittest.main()
