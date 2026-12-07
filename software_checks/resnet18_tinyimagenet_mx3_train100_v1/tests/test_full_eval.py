"""CPU checks for isolated FP32 evaluation; no real training or dataset needed."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import unittest
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import diagnostic_core as diagnostic
from mxpilot import artifacts, engine, full_eval
from mxpilot.model import MXConv2d, PrecisionBatchNorm2d, ResNet18MX


class MiniMX(ResNet18MX):
    """Use actual pilot forward/source-cycle logic with one small MX layer."""

    def __init__(self):
        nn.Module.__init__(self)
        self.num_classes = 3
        self.nf = self.in_planes = 32
        self.conv1 = nn.Conv2d(3, 32, 1, bias=False)
        self.bn1 = PrecisionBatchNorm2d(32)
        self.layer1 = nn.Sequential(MXConv2d(32, 8, 1, bias=False), PrecisionBatchNorm2d(8), nn.ReLU())
        self.layer2 = nn.Identity()
        self.layer3 = nn.Identity()
        self.layer4 = nn.Identity()
        self.linear = nn.Linear(8, 3)
        self._precision = "E4M3"
        self._triplet = None


class BrokenValidationDataset(TensorDataset):
    def __getitem__(self, index):
        if index >= 2:
            raise OSError("fixture validation read failed")
        return super().__getitem__(index)


class IndexDataset:
    """Index-only fixture; deliberately preserves nonlexical class order."""

    def __init__(self, root):
        self.root = Path(root)
        self.split = "train"
        self.augment = False
        self.classes = ["n00000002", "n00000001", "n00000003"]
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.targets = [index for index in range(3) for _ in range(6)]
        self.samples = [
            (self.root / "train" / self.classes[label] / "images" / f"{index}.JPEG", label)
            for index, label in enumerate(self.targets)
        ]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return torch.zeros(3, 4, 4), self.targets[index]


class FullEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        random.seed(91)
        np.random.seed(92)
        torch.manual_seed(93)
        self.model = MiniMX().train().set_precision("E2M1")
        # A mixed child-mode setting must be restored exactly, not flattened
        # by a recursive model.train(previous_top_level_flag).
        self.model.bn1.banks["E2M3"].eval()
        for index, parameter in enumerate(self.model.parameters()):
            parameter.grad = torch.randn_like(parameter) if index % 2 else None
        self.images = torch.randn(5, 3, 4, 4)
        self.labels = torch.tensor([0, 1, 2, 0, 1])
        self.val_generator = torch.Generator().manual_seed(101)
        self.cal_generator = torch.Generator().manual_seed(102)
        self.val_loader = DataLoader(TensorDataset(self.images, self.labels), batch_size=2,
                                     generator=self.val_generator, shuffle=False)
        self.factory_calls = 0

    def calibration_factory(self):
        self.factory_calls += 1
        # Make leakage of all three process-global RNGs visible in the test.
        random.random()
        np.random.random()
        torch.rand(3)
        return DataLoader(TensorDataset(self.images + 0.4, self.labels), batch_size=2,
                          generator=self.cal_generator, shuffle=False)

    def capture_source(self):
        return {
            "state": diagnostic.snapshot_state(self.model),
            "gradients": {name: (p.grad, None if p.grad is None else p.grad.clone())
                          for name, p in self.model.named_parameters()},
            "requires_grad": {name: p.requires_grad for name, p in self.model.named_parameters()},
            "modes": [(name, module.training) for name, module in self.model.named_modules()],
            "precision": self.model.precision,
            "rng": artifacts.capture_rng(),
            "val_generator": self.val_generator.get_state().clone(),
            "cal_generator": self.cal_generator.get_state().clone(),
        }

    def assert_source_unchanged(self, before):
        diagnostic.check_state_unchanged(before["state"], self.model)
        for name, parameter in self.model.named_parameters():
            original, values = before["gradients"][name]
            self.assertIs(parameter.grad, original, name)
            if values is not None:
                self.assertTrue(torch.equal(parameter.grad, values), name)
            self.assertEqual(parameter.requires_grad, before["requires_grad"][name])
        self.assertEqual([(name, module.training) for name, module in self.model.named_modules()], before["modes"])
        self.assertEqual(self.model.precision, before["precision"])
        self.assertTrue(self.model.cache_is_empty)
        after = artifacts.capture_rng()
        self.assertEqual(before["rng"]["python"], after["python"])
        self.assertEqual(before["rng"]["numpy"], after["numpy"])
        self.assertTrue(torch.equal(before["rng"]["torch_cpu"], after["torch_cpu"]))
        self.assertEqual(len(before["rng"]["torch_cuda"]), len(after["torch_cuda"]))
        for first, second in zip(before["rng"]["torch_cuda"], after["torch_cuda"]):
            self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(self.val_generator.get_state(), before["val_generator"]))
        self.assertTrue(torch.equal(self.cal_generator.get_state(), before["cal_generator"]))

    def evaluate(self, **kwargs):
        return full_eval.evaluate_epoch(
            self.model, kwargs.pop("val_loader", self.val_loader), "cpu", epoch=7,
            calibration_loader_factory=kwargs.pop("factory", self.calibration_factory),
            log=lambda _: None, model_factory=MiniMX, **kwargs,
        )

    def test_success_preserves_training_state_gradients_modes_and_all_rngs(self):
        before = self.capture_source()
        rows, seconds, predictions, audit, bn_state = self.evaluate()
        self.assert_source_unchanged(before)
        self.assertEqual(self.factory_calls, 1)
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["precision"] for row in rows}, {"E4M3", "E2M3", "E2M1", "FP32"})
        self.assertEqual(len(predictions), 12)
        for field in ("training_model_state_unchanged", "training_gradients_unchanged",
                      "training_mode_restored", "rng_restored", "loader_generators_restored",
                      "calibration_factory_inside_rng_guard"):
            self.assertIs(audit[field], True, field)
        self.assertEqual(audit["calibration"]["num_examples"], 5)
        self.assertEqual(audit["calibration"]["num_batches"], 3)
        self.assertEqual(seconds, audit["validation_seconds"])
        self.assertEqual(audit["calibration_seconds"], audit["calibration"]["seconds"])
        self.assertEqual(audit["fp32_eval_label"], "G(W)+BN_calibration")
        self.assertEqual(audit["fp32_bn_bank_count"], 2)
        self.assertEqual(len(bn_state), 10)
        self.assertTrue(all(".banks.E4M3." in name for name in bn_state))
        self.assertTrue(all(value.device.type == "cpu" and not value.requires_grad for value in bn_state.values()))
        self.assertEqual(int(bn_state["bn1.banks.E4M3.num_batches_tracked"]), 3)
        self.assertEqual(int(self.model.bn1.banks["E4M3"].num_batches_tracked), 0)
        for name in bn_state:
            if name.endswith((".weight", ".bias")):
                self.assertTrue(torch.equal(bn_state[name], before["state"][name]))

    def test_mx_metrics_and_predictions_equal_original_raw_eval_route(self):
        old_rows, _, old_predictions = engine.evaluate(self.model, self.val_loader, "cpu", 7, log=lambda _: None)
        rows, _, predictions, _, _ = self.evaluate()
        self.assertEqual([r for r in rows if r["precision"] != "FP32"],
                         [r for r in old_rows if r["precision"] != "FP32"])
        self.assertEqual([r for r in predictions if r["precision"] != "FP32"],
                         [r for r in old_predictions if r["precision"] != "FP32"])

    def test_fp32_route_and_bn_state_match_validated_diagnostic_pipeline(self):
        reference = diagnostic.build_variant(diagnostic.snapshot_state(self.model), "effective", "cpu", model_factory=MiniMX)
        diagnostic.calibrate_bn(reference, self.calibration_factory(), "cpu")
        metric, expected_predictions, _ = diagnostic.evaluate_variant(reference, self.val_loader, "cpu", "FP32_G_calibrated")
        rows, _, predictions, _, bn_state = self.evaluate()
        fp32 = next(row for row in rows if row["precision"] == "FP32")
        self.assertEqual(fp32["accuracy_pct"], metric["accuracy_pct"])
        self.assertAlmostEqual(fp32["loss"], metric["ce_loss"], places=6)
        observed = [(r["class_id"], r["predicted_count"], r["correct_count"], r["support"])
                    for r in predictions if r["precision"] == "FP32"]
        expected = [(r["class_id"], r["predicted_count"], r["correct_count"], r["support"])
                    for r in expected_predictions]
        self.assertEqual(observed, expected)
        reference_state = reference.state_dict()
        for name, value in bn_state.items():
            self.assertTrue(torch.equal(value, reference_state[name]), name)

    def test_factory_exception_restores_rng_and_source(self):
        before = self.capture_source()

        def broken_factory():
            self.calibration_factory()
            raise OSError("fixture factory failed")

        with self.assertRaisesRegex(OSError, "fixture factory failed") as caught:
            self.evaluate(factory=broken_factory)
        self.assert_source_unchanged(before)
        self.assertIs(caught.exception.full_eval_audit["rng_restored"], True)

    def test_mid_validation_exception_restores_rng_modes_and_source(self):
        broken = DataLoader(BrokenValidationDataset(self.images, self.labels), batch_size=2,
                            generator=self.val_generator, shuffle=False)
        before = self.capture_source()
        with self.assertRaisesRegex(OSError, "validation read failed") as caught:
            self.evaluate(val_loader=broken)
        self.assert_source_unchanged(before)
        self.assertIs(caught.exception.full_eval_audit["loader_generators_restored"], True)

    def test_calibration_nan_exception_does_not_modify_training_banks(self):
        before = self.capture_source()

        def nan_factory():
            images = self.images.clone()
            images[0].fill_(float("nan"))
            return DataLoader(TensorDataset(images, self.labels), batch_size=2,
                              generator=self.cal_generator, shuffle=False)

        with self.assertRaises(FloatingPointError):
            self.evaluate(factory=nan_factory)
        self.assert_source_unchanged(before)

    def test_unintended_source_and_gradient_changes_are_reported_and_rolled_back(self):
        before = self.capture_source()

        def contaminating_factory():
            with torch.no_grad():
                self.model.linear.bias.add_(1)
                next(p.grad for p in self.model.parameters() if p.grad is not None).add_(2)
            return self.calibration_factory()

        with self.assertRaisesRegex(RuntimeError, "Evaluatie-isolatie geschonden") as caught:
            self.evaluate(factory=contaminating_factory)
        self.assert_source_unchanged(before)
        self.assertIs(caught.exception.full_eval_audit["training_model_state_unchanged"], False)
        self.assertIs(caught.exception.full_eval_audit["training_gradients_unchanged"], False)

    def test_aliased_loader_generator_is_restored_once_to_original_state(self):
        self.cal_generator = self.val_generator
        before = self.capture_source()
        self.evaluate()
        self.assert_source_unchanged(before)

    def test_repeated_epochs_keep_calibration_order_and_fp32_bn_state_identical(self):
        first = self.evaluate()
        second = self.evaluate()
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[2], second[2])
        for name, tensor in first[4].items():
            self.assertTrue(torch.equal(tensor, second[4][name]), name)


class CalibrationSubsetTests(unittest.TestCase):
    def test_selection_is_fixed_balanced_train_only_and_root_independent(self):
        with mock.patch.object(full_eval, "TinyImageNet", side_effect=lambda root, split, augment, strict: IndexDataset(root)) as constructor:
            subset, first = full_eval.make_calibration_dataset("/fixture/one", per_class=2, seed=71)
            another, second = full_eval.make_calibration_dataset("/fixture/two", per_class=2, seed=71)
        self.assertEqual(constructor.call_count, 2)
        for call in constructor.call_args_list:
            self.assertEqual(call.args[1], "train")
            self.assertIs(call.kwargs["augment"], False)
            self.assertIs(call.kwargs["strict"], True)
        self.assertEqual(subset.indices, another.indices)
        self.assertEqual(first["selection_digest"], second["selection_digest"])
        self.assertEqual(Counter(subset.dataset.targets[index] for index in subset.indices), {0: 2, 1: 2, 2: 2})
        self.assertEqual(len(set(subset.indices)), 6)
        self.assertEqual(first["num_examples"], 6)
        self.assertEqual(first["class_to_idx"], subset.dataset.class_to_idx)
        self.assertEqual(first["indices"], subset.indices)
        self.assertTrue(all(row["relative_path"].startswith("train/") for row in first["selection"]))
        self.assertEqual([row["train_index"] for row in first["selection"]], subset.indices)


if __name__ == "__main__":
    unittest.main()
