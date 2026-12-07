"""Architecture, BN isolation, raw-FP32 evaluation and source-cycle integration."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest
from unittest import mock

import torch
from torch import nn
import torch.nn.functional as F

from mxpilot.model import MXConv2d, PrecisionBatchNorm2d, ResNet18MX
from mxpilot import quantization as q


def upstream_resnet():
    path = Path(__file__).resolve().parents[1] / "provenance" / "DER_neurips2020" / "ResNet18.py"
    spec = importlib.util.spec_from_file_location("_mammoth_resnet18_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.resnet18(200)


class BatchNormTests(unittest.TestCase):
    def test_three_banks_are_independent_FP32_reuses_E4M3_without_mutation(self):
        bn = PrecisionBatchNorm2d(4)
        original = {key: value.clone() for key, value in bn.state_dict().items()}
        inputs = torch.arange(2 * 4 * 3 * 3, dtype=torch.float32).reshape(2, 4, 3, 3) / 11.
        bn(inputs).square().mean().backward()
        self.assertEqual(set(bn.banks), set(q.MX_PRECISIONS))
        self.assertEqual(bn.banks["E4M3"].num_batches_tracked.item(), 1)
        self.assertIsNotNone(bn.banks["E4M3"].weight.grad)
        for precision in ("E2M3", "E2M1"):
            self.assertIsNone(bn.banks[precision].weight.grad)
            self.assertIsNone(bn.banks[precision].bias.grad)
            for name, value in bn.banks[precision].state_dict().items():
                self.assertTrue(torch.equal(value, original[f"banks.{precision}.{name}"]))
        bn.eval()
        bn.precision = "FP32"
        before = {key: value.clone() for key, value in bn.state_dict().items()}
        self.assertTrue(torch.equal(bn(inputs), bn.banks["E4M3"](inputs)))
        for key, value in bn.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))


class ResNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_architecture_and_raw_FP32_forward_match_archived_Mammoth(self):
        torch.manual_seed(20261009)
        model = ResNet18MX().eval().set_precision("FP32")
        torch.manual_seed(20261009)
        reference = upstream_resnet().eval()
        info = model.manifest()
        json.dumps(info)
        self.assertEqual(model.num_classes, 200)
        self.assertEqual(info["mx_layer_count"], 19)
        self.assertEqual(info["bn_layer_count"], 20)
        self.assertEqual(info["stage_blocks"], [2, 2, 2, 2])
        self.assertEqual(info["raw_fp32_layers"], ["conv1", "linear"])
        self.assertEqual([entry["name"] for entry in info["mx_layers"] if entry["kernel_size"] == [1, 1]],
                         ["layer2.0.shortcut.0", "layer3.0.shortcut.0", "layer4.0.shortcut.0"])
        self.assertIs(type(model.conv1), nn.Conv2d)
        self.assertIs(type(model.linear), nn.Linear)
        self.assertFalse(any(isinstance(module, nn.MaxPool2d) for module in model.modules()))
        self.assertEqual(len(list(model.parameters())), 142)
        # Model initialization must match the original topology, including FP32 exceptions.
        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self.assertTrue(torch.equal(module.weight, reference.get_submodule(name).weight), name)
        # Distinct E4 affine/statistical state makes accidental lower-bank selection visible.
        for index, (name, module) in enumerate(model.named_modules()):
            if isinstance(module, PrecisionBatchNorm2d):
                bank = module.banks["E4M3"]
                with torch.no_grad():
                    bank.running_mean.fill_(.02)
                    bank.running_var.fill_(1.25)
                    bank.weight.fill_(.95)
                    bank.bias.fill_(.01)
                reference.get_submodule(name).load_state_dict(bank.state_dict())
        inputs = torch.randn(2, 3, 64, 64)
        before = {key: value.clone() for key, value in model.state_dict().items()}
        with (torch.no_grad(), mock.patch.object(q, "effective_reference_weight", side_effect=AssertionError("FP32 G")),
              mock.patch.object(q.high, "encode_tensor", side_effect=AssertionError("FP32 encoder"))):
            output, expected = model(inputs), reference(inputs)
        self.assertEqual(output.shape, (2, 200))
        self.assertTrue(torch.equal(output, expected))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)
        self.assertTrue(model.cache_is_empty)

    def test_actual_ResNet_three_serial_backwards_reach_every_parameter(self):
        torch.manual_seed(20261009)
        model = ResNet18MX().train()
        inputs, labels = torch.randn(2, 3, 16, 16), torch.tensor([3, 151])
        versions = tuple(p._version for p in model.parameters())
        bn_layers = [module for module in model.modules() if isinstance(module, PrecisionBatchNorm2d)]
        with (mock.patch.object(q.high, "encode_tensor", wraps=q.high.encode_tensor) as encode,
              mock.patch.object(q.middle, "encode_tensor", side_effect=AssertionError("direct E2M3")),
              mock.patch.object(q.low, "encode_tensor", side_effect=AssertionError("direct E2M1"))):
            with model.shared_source_triplet() as audit:
                for index, precision in enumerate(q.MX_PRECISIONS):
                    model.set_precision(precision)
                    output = model(inputs)
                    self.assertTrue(bool(torch.isfinite(output).all()))
                    F.cross_entropy(output, labels).backward()
                    del output
                    for bn in bn_layers:
                        for j, mode in enumerate(q.MX_PRECISIONS):
                            self.assertEqual(bn.banks[mode].num_batches_tracked.item(), int(j <= index))
                            self.assertEqual(bn.banks[mode].weight.grad is not None, j <= index)
            self.assertEqual(encode.call_count, 19)
        self.assertEqual(audit["passes"], 3)
        self.assertEqual(audit["high_encodings"], 19)
        self.assertTrue(audit["source_cache_cleared"])
        self.assertTrue(model.cache_is_empty)
        self.assertEqual(tuple(p._version for p in model.parameters()), versions)
        self.assertEqual(len(list(model.parameters())), 142)
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
        # The serialization boundary excludes every temporary code/source tensor.
        self.assertFalse(any("quantizer" in name for name in model.state_dict()))

    def test_invalid_contexts_always_clear_cache(self):
        model = ResNet18MX().eval()
        with self.assertRaisesRegex(ValueError, "Onvolledige"):
            with model.shared_source_triplet() as incomplete:
                pass
        self.assertTrue(model.cache_is_empty)
        self.assertTrue(incomplete["source_cache_cleared"])
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            with model.shared_source_triplet() as failed:
                raise RuntimeError("synthetic failure")
        self.assertTrue(model.cache_is_empty)
        self.assertTrue(failed["source_cache_cleared"])
        with self.assertRaisesRegex(ValueError, "geneste"):
            with model.shared_source_triplet():
                with model.shared_source_triplet():
                    pass
        self.assertTrue(model.cache_is_empty)
        with self.assertRaisesRegex(ValueError, "passvolgorde"):
            with model.shared_source_triplet():
                model.set_precision("E2M1")
                model(torch.zeros(2, 3, 8, 8))
        self.assertTrue(model.cache_is_empty)
        with self.assertRaisesRegex(ValueError, "buiten"):
            with model.shared_source_triplet():
                model.set_precision("FP32")
        self.assertTrue(model.cache_is_empty)
        # Failure after a real source is allocated must release all code tensors.
        def fail_after_first_source(module, inputs, output):
            self.assertIsNotNone(module.quantizer._chain)
            raise RuntimeError("failure after cached layer")
        handle = model.layer1[0].conv1.register_forward_hook(fail_after_first_source)
        try:
            with self.assertRaisesRegex(RuntimeError, "after cached layer"):
                with model.shared_source_triplet() as partial:
                    model.set_precision("E4M3")
                    model(torch.zeros(2, 3, 8, 8))
        finally:
            handle.remove()
        self.assertTrue(partial["source_cache_cleared"])
        self.assertTrue(model.cache_is_empty)
        # Detect changes to raw exceptions/BN too, not only cached interior masters.
        with self.assertRaisesRegex(ValueError, "optimizer.step"):
            with model.shared_source_triplet():
                with torch.no_grad():
                    model.conv1.weight.add_(.001)
                model(torch.zeros(2, 3, 8, 8))
        self.assertTrue(model.cache_is_empty)

    def test_FP32_training_and_AMP_fail_before_BN_mutation(self):
        model = ResNet18MX().train().set_precision("FP32")
        counts = [b.num_batches_tracked.clone() for m in model.modules()
                  if isinstance(m, PrecisionBatchNorm2d) for b in m.banks.values()]
        with self.assertRaisesRegex(ValueError, "uitsluitend evaluatie"):
            model(torch.zeros(2, 3, 8, 8))
        after = [b.num_batches_tracked for m in model.modules()
                 if isinstance(m, PrecisionBatchNorm2d) for b in m.banks.values()]
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(counts, after)))
        model.set_precision("E4M3")
        with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaisesRegex(ValueError, "AMP"):
            model(torch.zeros(2, 3, 8, 8))
        self.assertEqual(sum(quantizer.high_encodings for quantizer in model._quantizers()), 0)


if __name__ == "__main__":
    unittest.main()
