"""CPU fixture tests for posthoc routes, BN isolation and source provenance.

No training, real checkpoint, dataset download or scientific result is needed.
The tiny network uses the actual pilot convolution and BatchNorm components.
"""

from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import diagnostic_core as diagnostic
from mxpilot import artifacts
from mxpilot.model import MXConv2d, PrecisionBatchNorm2d
from mxpilot.quantization import MXWeightQuantizer, effective_reference_weight


class TinyDiagnosticModel(nn.Module):
    """One raw stem, one MX layer, two three-bank BNs and a raw classifier."""

    def __init__(self):
        super().__init__()
        self.num_classes = 3
        self.conv1 = nn.Conv2d(3, 32, 1, bias=False)
        self.bn1 = PrecisionBatchNorm2d(32)
        self.inner = MXConv2d(32, 4, 1, bias=False)
        self.bn2 = PrecisionBatchNorm2d(4)
        self.linear = nn.Linear(4, self.num_classes)
        self.precision = "E4M3"
        self.forward_observations = []
        with torch.no_grad():
            self.conv1.weight.fill_(0.25)
            self.inner.weight.copy_(torch.linspace(-0.2, 0.3, self.inner.weight.numel()).reshape_as(self.inner.weight))
            for layer in (self.bn1, self.bn2):
                for bank_index, bank in enumerate(layer.banks.values()):
                    bank.running_mean.fill_(7 + bank_index)
                    bank.running_var.fill_(4 + bank_index)
                    bank.num_batches_tracked.fill_(11 + bank_index)
                layer.banks["E4M3"].momentum = 0.37

    def set_precision(self, precision):
        self.precision = precision
        for module in self.modules():
            if isinstance(module, (MXConv2d, PrecisionBatchNorm2d)):
                module.precision = precision
        return self

    def forward(self, inputs):
        layers = (self.bn1, self.bn2)
        self.forward_observations.append({
            "model_training": self.training,
            "grad_enabled": torch.is_grad_enabled(),
            "wrapper_training": [layer.training for layer in layers],
            "active_training": [layer.active_bank.training for layer in layers],
            "inactive_training": [bank.training for layer in layers for name, bank in layer.banks.items() if name != "E4M3"],
        })
        output = torch.relu(self.bn1(self.conv1(inputs)))
        output = torch.relu(self.bn2(self.inner(output)))
        return self.linear(output.mean(dim=(2, 3)))


class CalibrationIndexFixture:
    def __init__(self, targets=None, split="train", augment=False):
        self.classes = ["n00000002", "n00000001", "n00000003"]
        self.targets = list(targets if targets is not None else [0] * 5 + [1] * 6 + [2] * 7)
        self.split = split
        self.augment = augment

    def __len__(self):
        return len(self.targets)


def calibration_loader():
    values = torch.tensor([1.0, 3.0, 7.0, 9.0, 15.0])
    images = values[:, None, None, None].expand(-1, 3, 4, 4).clone()
    labels = torch.tensor([0, 1, 2, 0, 1])
    return DataLoader(TensorDataset(images, labels), batch_size=2, shuffle=False)


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(17)

    def assert_state_equal(self, first, second):
        self.assertEqual(set(first), set(second))
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]), name)

    def test_raw_and_effective_routes_return_exact_weights_without_encoding(self):
        for mode in ("raw", "effective"):
            with self.subTest(mode=mode):
                model = TinyDiagnosticModel()
                before = diagnostic.snapshot_state(model)
                configured = diagnostic.configure_weight_mode(model, mode)
                self.assertIs(configured, model)
                self.assertEqual(model.precision, "FP32")
                self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
                self.assertTrue(all(not module.training for module in model.modules()))
                self.assertIs(type(model.conv1), nn.Conv2d)
                self.assertIs(type(model.linear), nn.Linear)
                if mode == "effective":
                    self.assertIsInstance(model.inner.quantizer, diagnostic.EffectiveFP32Quantizer)
                    expected = effective_reference_weight(model.inner.weight)
                else:
                    self.assertIs(type(model.inner.quantizer), MXWeightQuantizer)
                    expected = model.inner.weight
                with mock.patch.object(model.inner.quantizer, "_encode", side_effect=AssertionError("FP32 route invoked MX encoding")):
                    actual = model.inner.quantizer(model.inner.weight, "FP32")
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(model.inner.quantizer.high_encodings, 0)
                self.assert_state_equal(before, diagnostic.snapshot_state(model))

    def test_e4_mode_preserves_original_numerics_and_selects_e4_banks(self):
        model = TinyDiagnosticModel()
        with torch.no_grad():
            expected = model.inner.quantizer(model.inner.weight, "E4M3")
        diagnostic.configure_weight_mode(model, "e4m3")
        self.assertEqual(model.precision, "E4M3")
        self.assertIs(type(model.inner.quantizer), MXWeightQuantizer)
        with torch.no_grad():
            actual = model.inner.quantizer(model.inner.weight, "E4M3")
        self.assertTrue(torch.equal(actual, expected))
        self.assertIs(model.bn1.active_bank, model.bn1.banks["E4M3"])
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
        self.assertTrue(all(not module.training for module in model.modules()))

    def test_saved_bn_evaluation_preserves_complete_state(self):
        for mode in ("raw", "effective"):
            with self.subTest(mode=mode):
                model = diagnostic.configure_weight_mode(TinyDiagnosticModel(), mode)
                before = diagnostic.snapshot_state(model)
                variant = "FP32_raw_saved" if mode == "raw" else "FP32_G_saved"
                metric, predictions, probes = diagnostic.evaluate_variant(model, calibration_loader(), "cpu", variant)
                self.assertEqual(metric["num_examples"], 5)
                self.assertEqual(sum(row["predicted_count"] for row in predictions), 5)
                self.assertEqual(sum(row["support"] for row in predictions), 5)
                self.assertTrue(probes)
                diagnostic.check_state_unchanged(before, model)
                self.assert_state_equal(before, diagnostic.snapshot_state(model))
                observation = model.forward_observations[-1]
                self.assertEqual(observation["active_training"], [False, False])
                self.assertFalse(observation["grad_enabled"])

    def test_snapshot_is_independent_and_state_guard_detects_changes(self):
        model = TinyDiagnosticModel()
        before = diagnostic.snapshot_state(model)
        original = before["conv1.weight"].clone()
        with torch.no_grad():
            model.conv1.weight.add_(1)
        self.assertTrue(torch.equal(before["conv1.weight"], original))
        self.assertEqual(before["conv1.weight"].device.type, "cpu")
        self.assertFalse(before["conv1.weight"].requires_grad)
        with self.assertRaises(RuntimeError):
            diagnostic.check_state_unchanged(before, model)

    def test_calibration_changes_only_active_running_stats_and_weights_short_batch(self):
        for mode in ("raw", "effective"):
            with self.subTest(mode=mode):
                model = diagnostic.configure_weight_mode(TinyDiagnosticModel(), mode)
                before = diagnostic.snapshot_state(model)
                loader = calibration_loader()
                with torch.no_grad():
                    expected_first_mean = model.conv1(loader.dataset.tensors[0]).mean(dim=(0, 2, 3))
                report = diagnostic.calibrate_bn(model, loader, torch.device("cpu"))
                after = diagnostic.snapshot_state(model)
                allowed = {name for name in before if ".banks.E4M3." in name and name.endswith(("running_mean", "running_var", "num_batches_tracked"))}
                changed = {name for name in before if not torch.equal(before[name], after[name])}
                self.assertTrue(changed)
                self.assertLessEqual(changed, allowed)
                self.assertEqual(set(report["changed_buffers"]), changed)
                self.assertEqual(report["num_examples"], 5)
                self.assertEqual(report["num_batches"], 3)
                for name in before.keys() - allowed:
                    self.assertTrue(torch.equal(before[name], after[name]), name)
                for layer in (model.bn1, model.bn2):
                    self.assertEqual(int(layer.banks["E4M3"].num_batches_tracked), 3)
                    self.assertEqual(layer.banks["E4M3"].momentum, 0.37)
                # This checks sample-weighted batch means, not an assertion that
                # averaged batch variances equal a global population variance.
                torch.testing.assert_close(model.bn1.banks["E4M3"].running_mean, expected_first_mean, rtol=1e-6, atol=1e-6)
                self.assertTrue(all(not module.training for module in model.modules()))
                self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
                self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))
                for observation in model.forward_observations:
                    self.assertFalse(observation["model_training"])
                    self.assertFalse(observation["grad_enabled"])
                    self.assertEqual(observation["wrapper_training"], [False, False])
                    self.assertEqual(observation["active_training"], [True, True])
                    self.assertFalse(any(observation["inactive_training"]))

    def test_each_variant_starts_from_fresh_checkpoint_state(self):
        source = diagnostic.snapshot_state(TinyDiagnosticModel())
        preserved_source = {name: tensor.clone() for name, tensor in source.items()}
        first = diagnostic.build_variant(source, "raw", "cpu", model_factory=TinyDiagnosticModel)
        diagnostic.calibrate_bn(first, calibration_loader(), "cpu")
        second = diagnostic.build_variant(source, "effective", "cpu", model_factory=TinyDiagnosticModel)
        self.assert_state_equal(source, preserved_source)
        self.assert_state_equal(diagnostic.snapshot_state(second), preserved_source)
        self.assertNotEqual(first.conv1.weight.data_ptr(), second.conv1.weight.data_ptr())
        self.assertNotEqual(second.conv1.weight.data_ptr(), source["conv1.weight"].data_ptr())
        self.assertFalse(torch.equal(first.bn1.banks["E4M3"].running_mean, second.bn1.banks["E4M3"].running_mean))
        self.assertTrue(all(not parameter.requires_grad for parameter in second.parameters()))


class CalibrationSelectionTests(unittest.TestCase):
    def test_selection_is_balanced_unique_and_repeatable(self):
        dataset = CalibrationIndexFixture()
        first = diagnostic.select_calibration_indices(dataset, per_class=3, seed=91)
        second = diagnostic.select_calibration_indices(dataset, per_class=3, seed=91)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 9)
        self.assertEqual(len(set(first)), 9)
        self.assertEqual(Counter(dataset.targets[index] for index in first), {0: 3, 1: 3, 2: 3})

    def test_validation_or_augmented_data_are_rejected(self):
        for dataset in (CalibrationIndexFixture(split="val"), CalibrationIndexFixture(augment=True)):
            with self.subTest(split=dataset.split, augment=dataset.augment):
                with self.assertRaises((ValueError, RuntimeError)):
                    diagnostic.select_calibration_indices(dataset, per_class=2, seed=91)

    def test_invalid_labels_or_insufficient_examples_are_rejected(self):
        for targets in ([0, 1, -1], [0, 1, 3], [0, 0, 1, 1, 2]):
            with self.subTest(targets=targets):
                dataset = CalibrationIndexFixture(targets=targets)
                with self.assertRaises((ValueError, RuntimeError)):
                    diagnostic.select_calibration_indices(dataset, per_class=2, seed=91)
        with self.assertRaises((ValueError, TypeError)):
            diagnostic.select_calibration_indices(CalibrationIndexFixture(), per_class=0, seed=91)


class CheckpointProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "epoch_005.pt"
        self.marker = self.path.with_suffix(".pt.sha256")

    def save_fixture(self, extra=None):
        state = {"schema": artifacts.SCHEMA, "epoch": 5, "model": diagnostic.snapshot_state(TinyDiagnosticModel())}
        if extra:
            state.update(extra)
        artifacts.save_checkpoint(self.path, state)

    def test_safe_load_and_diagnosis_leave_source_checkpoint_and_sidecar_unchanged(self):
        self.save_fixture()
        before = {path: file_digest(path) for path in (self.path, self.marker)}
        with mock.patch.object(torch, "load", wraps=torch.load) as load:
            state = artifacts.load_checkpoint(self.path)
        self.assertTrue(load.call_args.kwargs["weights_only"])
        self.assertEqual(load.call_args.kwargs["map_location"], "cpu")
        model = diagnostic.build_variant(state["model"], "effective", "cpu", model_factory=TinyDiagnosticModel)
        diagnostic.calibrate_bn(model, calibration_loader(), "cpu")
        self.assertEqual(before, {path: file_digest(path) for path in before})

    def test_bad_checksum_fails_before_deserialization(self):
        self.save_fixture()
        self.marker.write_text("0" * 64 + "\n", encoding="ascii")
        with mock.patch.object(torch, "load") as load:
            with self.assertRaises(ValueError):
                artifacts.load_checkpoint(self.path)
            load.assert_not_called()

    def test_restricted_loader_rejects_nonallowlisted_objects_without_unsafe_retry(self):
        # A harmless object that requires an unallowlisted Python constructor.
        # No executable payload or custom pickle reduction is used.
        self.save_fixture({"unsupported_object": SimpleNamespace(value=1)})
        before = {path: file_digest(path) for path in (self.path, self.marker)}
        with mock.patch.object(torch, "load", wraps=torch.load) as load:
            with self.assertRaises(pickle.UnpicklingError):
                artifacts.load_checkpoint(self.path)
        self.assertEqual(load.call_count, 1)
        self.assertTrue(load.call_args.kwargs["weights_only"])
        self.assertEqual(before, {path: file_digest(path) for path in before})


if __name__ == "__main__":
    unittest.main()
