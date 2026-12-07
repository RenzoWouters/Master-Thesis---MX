"""Small CPU checks of the isolated BN intervention; no training or real data."""
from __future__ import annotations

import unittest
from unittest import mock

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import bn_dip_core as core
import diagnostic_core as diagnostic
from mxpilot.model import MXConv2d, PrecisionBatchNorm2d, ResNet18MX
from mxpilot.quantization import MX_PRECISIONS, MXWeightQuantizer


class MiniMX(ResNet18MX):
    """The actual ResNet forward and triplet logic with one small MX layer."""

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


class OneBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = PrecisionBatchNorm2d(1)
        self.precision = "E4M3"

    def set_precision(self, precision):
        self.precision = precision
        self.bn.precision = precision
        return self

    def forward(self, inputs):
        return self.bn(inputs)


class BrokenDataset(TensorDataset):
    def __getitem__(self, index):
        if index >= 2:
            raise OSError("fixture read failure")
        return super().__getitem__(index)


class BNDipCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(321)
        self.source = MiniMX().train()
        with torch.no_grad():
            for module in self.source.modules():
                if isinstance(module, PrecisionBatchNorm2d):
                    for index, precision in enumerate(MX_PRECISIONS):
                        bank = module.banks[precision]
                        bank.weight.fill_(1.5 + index)
                        bank.bias.fill_(-0.2 * (index + 1))
                        bank.running_mean.fill_(0.4 * (index + 1))
                        bank.running_var.fill_(1.8 + index)
                        bank.num_batches_tracked.fill_(17 + index)
                        bank.momentum = 0.21 + 0.1 * index
        self.state = diagnostic.snapshot_state(self.source)
        self.images = torch.randn(5, 3, 4, 4) + 0.7
        self.labels = torch.tensor([0, 1, 2, 0, 1])
        self.loader = DataLoader(TensorDataset(self.images, self.labels), batch_size=2, shuffle=False)

    def model(self, precision="E2M1"):
        return core.build_model(self.state, precision, "cpu", model_factory=MiniMX)

    def assert_state_equal(self, before, model):
        diagnostic.check_state_unchanged(before, model)

    def test_build_is_fresh_strict_frozen_original_route_and_does_not_alias_source(self):
        live_state = self.source.state_dict()
        first = core.build_model(live_state, "e2m3", "cpu", model_factory=MiniMX)
        second = core.build_model(live_state, "E2M3", "cpu", model_factory=MiniMX)
        self.assertIsNot(first, second)
        self.assertEqual(first.precision, "E2M3")
        self.assertEqual(first._diagnostic_weight_mode, "e2m3")
        self.assertTrue(all(not module.training for module in first.modules()))
        self.assertTrue(all(not parameter.requires_grad and parameter.grad is None for parameter in first.parameters()))
        self.assertTrue(first.cache_is_empty)
        self.assertTrue(all(type(q) is MXWeightQuantizer for q in first._quantizers()))
        for name, value in first.state_dict().items():
            self.assertNotEqual(value.data_ptr(), live_state[name].data_ptr(), name)
            self.assertNotEqual(value.data_ptr(), second.state_dict()[name].data_ptr(), name)
            self.assertTrue(torch.equal(value, live_state[name]), name)
        with torch.no_grad():
            first.bn1.active_bank.running_mean.add_(3)
        self.assert_state_equal(self.state, self.source)
        self.assert_state_equal(self.state, second)
        broken = dict(self.state)
        broken.pop("linear.bias")
        with self.assertRaises(RuntimeError):
            core.build_model(broken, "E4M3", "cpu", model_factory=MiniMX)
        with self.assertRaises(ValueError):
            core.build_model(self.state, "FP32", "cpu", model_factory=MiniMX)

    def test_only_selected_bank_stats_change_affine_and_other_banks_unchanged(self):
        for precision in MX_PRECISIONS:
            with self.subTest(precision=precision):
                model = self.model(precision)
                before = diagnostic.snapshot_state(model)
                momenta = [(m, m.momentum) for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
                observations = []

                def observe(module, inputs, output):
                    active = {id(m.active_bank) for m in model.modules() if isinstance(m, PrecisionBatchNorm2d)}
                    observations.append((torch.is_grad_enabled(), output.requires_grad,
                                         all(m.training == (id(m) in active) for m in model.modules())))

                handle = model.register_forward_hook(observe)
                try:
                    with mock.patch.object(torch.optim, "SGD", side_effect=AssertionError("no optimizer")), \
                         mock.patch.object(torch.optim, "Adam", side_effect=AssertionError("no optimizer")):
                        audit = core.calibrate_mx_bn(model, self.loader, "cpu")
                finally:
                    handle.remove()
                after = model.state_dict()
                changed = {name for name in before if not torch.equal(before[name], after[name])}
                expected = {f"{name}.banks.{precision}.{field}"
                            for name in ("bn1", "layer1.1")
                            for field in ("running_mean", "running_var", "num_batches_tracked")}
                self.assertEqual(changed, expected)
                self.assertEqual(set(audit["changed_buffers"]), expected)
                self.assertEqual(set(audit["allowed_buffers"]), expected)
                self.assertEqual(audit["bn_bank_count"], 2)
                self.assertEqual((audit["num_examples"], audit["num_batches"]), (5, 3))
                self.assertTrue(audit["parameters_and_other_banks_unchanged"])
                self.assertEqual(audit["optimizer_steps"], 0)
                self.assertEqual(audit["gradient_updates"], 0)
                self.assertEqual(observations, [(False, False, True)] * 3)
                self.assertTrue(all(not module.training for module in model.modules()))
                self.assertTrue(all(bank.momentum == momentum for bank, momentum in momenta))
                self.assertTrue(all(p.grad is None and not p.requires_grad for p in model.parameters()))
                self.assertTrue(model.cache_is_empty)
                self.assert_state_equal(self.state, self.source)
                self.assert_state_equal(self.state, self.model(precision))

    def test_partial_batch_uses_sample_weights_and_unbiased_minibatch_variance(self):
        source = OneBN()
        source.bn.banks["E2M3"].momentum = 0.73
        with torch.no_grad():
            source.bn.banks["E2M3"].weight.fill_(2.5)
            source.bn.banks["E2M3"].bias.fill_(-0.4)
        model = core.build_model(source.state_dict(), "E2M3", "cpu", model_factory=OneBN)
        model.bn.active_bank.momentum = 0.73
        # Batch sizes 2 then 1; each image has two spatial observations.
        images = torch.tensor([0., 2., 4., 6., 10., 14.]).reshape(3, 1, 1, 2)
        loader = DataLoader(TensorDataset(images, torch.zeros(3, dtype=torch.long)), batch_size=2)
        before = diagnostic.snapshot_state(model)
        audit = core.calibrate_mx_bn(model, loader, "cpu")
        bank = model.bn.active_bank
        expected_mean = (2 * images[:2].mean() + images[2:].mean()) / 3
        expected_var = (2 * images[:2].var(unbiased=True) + images[2:].var(unbiased=True)) / 3
        self.assertAlmostEqual(float(bank.running_mean), float(expected_mean), places=6)
        self.assertAlmostEqual(float(bank.running_var), float(expected_var), places=6)
        self.assertNotAlmostEqual(float(bank.running_mean), float((images[:2].mean() + images[2:].mean()) / 2))
        self.assertNotAlmostEqual(float(bank.running_var), float(images.var(unbiased=True)))
        self.assertEqual(int(bank.num_batches_tracked), 2)
        self.assertEqual(bank.momentum, 0.73)
        self.assertEqual(audit["num_examples"], 3)
        for name, value in model.state_dict().items():
            if name not in audit["allowed_buffers"]:
                self.assertTrue(torch.equal(value, before[name]), name)

    def test_exception_restores_tensor_state_mixed_modes_momenta_and_empty_cache(self):
        model = self.model("E2M1")
        model.bn1.banks["E4M3"].train(True)
        model.layer1[0].quantizer.train(True)
        before = diagnostic.snapshot_state(model)
        modes = [(m, m.training) for m in model.modules()]
        momenta = [(m, m.momentum) for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
        broken = DataLoader(BrokenDataset(self.images, self.labels), batch_size=2)
        with self.assertRaisesRegex(OSError, "fixture read failure") as caught:
            core.calibrate_mx_bn(model, broken, "cpu")
        self.assert_state_equal(before, model)
        self.assertTrue(all(m.training == mode for m, mode in modes))
        self.assertTrue(all(m.momentum == momentum for m, momentum in momenta))
        self.assertTrue(model.cache_is_empty)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertTrue(caught.exception.bn_calibration_audit["tensor_state_rolled_back"])
        self.assertEqual(caught.exception.bn_calibration_audit["num_batches"], 1)

    def test_unintended_parameter_change_is_detected_and_rolled_back(self):
        model = self.model()
        before = diagnostic.snapshot_state(model)

        def mutate(module, inputs, output):
            model.linear.bias.add_(1)

        handle = model.register_forward_hook(mutate)
        try:
            with self.assertRaisesRegex(RuntimeError, "meer dan de actieve BN-statistieken") as caught:
                core.calibrate_mx_bn(model, self.loader, "cpu")
        finally:
            handle.remove()
        self.assertTrue(caught.exception.bn_calibration_audit["tensor_state_rolled_back"])
        self.assert_state_equal(before, model)
        self.assert_state_equal(self.state, self.source)

    def test_nonfinite_input_and_incomplete_loader_roll_back_all_stats(self):
        for bad_kind in ("nan", "drop_last"):
            with self.subTest(bad_kind=bad_kind):
                model = self.model()
                before = diagnostic.snapshot_state(model)
                images = self.images.clone()
                if bad_kind == "nan":
                    images[2].fill_(float("nan"))
                loader = DataLoader(TensorDataset(images, self.labels), batch_size=2,
                                    drop_last=bad_kind == "drop_last")
                with self.assertRaises((FloatingPointError, RuntimeError)):
                    core.calibrate_mx_bn(model, loader, "cpu")
                self.assert_state_equal(before, model)
                self.assertTrue(all(not m.training for m in model.modules()))
                self.assertTrue(model.cache_is_empty)

    def test_existing_gradients_and_source_cycle_are_rejected_without_changes(self):
        model = self.model()
        before = diagnostic.snapshot_state(model)
        first = next(model.parameters())
        first.grad = torch.ones_like(first)
        with self.assertRaisesRegex(RuntimeError, "gradiënten"):
            core.calibrate_mx_bn(model, self.loader, "cpu")
        self.assertTrue(torch.equal(first.grad, torch.ones_like(first)))
        first.grad = None
        quantizer = model.layer1[0].quantizer
        quantizer._begin_source_cycle()
        try:
            with self.assertRaisesRegex(RuntimeError, "lege MX-broncaches"):
                core.calibrate_mx_bn(model, self.loader, "cpu")
            self.assertTrue(quantizer._cycle_active)
        finally:
            quantizer._reset_cache()
        self.assert_state_equal(before, model)

    def test_direct_single_mx_logits_equal_original_shared_triplet_exactly(self):
        model = self.model("E4M3")
        before = diagnostic.snapshot_state(model)
        direct, shared = {}, {}
        with torch.no_grad():
            for precision in MX_PRECISIONS:
                model.set_precision(precision)
                direct[precision] = model(self.images).clone()
                self.assertTrue(model.cache_is_empty)
            with model.shared_source_triplet() as audit:
                for precision in MX_PRECISIONS:
                    model.set_precision(precision)
                    shared[precision] = model(self.images).clone()
        for precision in MX_PRECISIONS:
            self.assertTrue(torch.equal(direct[precision], shared[precision]), precision)
        self.assertEqual(audit["passes"], 3)
        self.assertEqual(audit["high_encodings"], 1)
        self.assertTrue(audit["source_cache_cleared"])
        self.assertTrue(model.cache_is_empty)
        self.assert_state_equal(before, model)

    def test_evaluator_reuses_validated_metrics_histograms_and_first_batch_probes(self):
        for precision in MX_PRECISIONS:
            with self.subTest(precision=precision):
                model = self.model(precision)
                reference = self.model(precision)
                before = diagnostic.snapshot_state(model)
                variant = f"{precision}_saved"
                actual = core.evaluate_mx(model, self.loader, "cpu", variant)
                expected = diagnostic.evaluate_variant(reference, self.loader, "cpu", variant)
                self.assertEqual({k: v for k, v in actual[0].items() if k != "eval_seconds"},
                                 {k: v for k, v in expected[0].items() if k != "eval_seconds"})
                self.assertEqual(actual[1:], expected[1:])
                self.assertEqual(actual[0]["weight_mode"], precision.lower())
                self.assertEqual(len(actual[2]), 2)
                self.assertEqual(sum(row["support"] for row in actual[1]), 5)
                self.assert_state_equal(before, model)
                self.assertTrue(all(not m.training for m in model.modules()))
                self.assertTrue(model.cache_is_empty)

    def test_evaluation_failure_restores_state_and_removes_probe_hooks(self):
        model = self.model("E4M3")
        before = diagnostic.snapshot_state(model)
        broken = DataLoader(BrokenDataset(self.images, self.labels), batch_size=2)
        with self.assertRaisesRegex(OSError, "fixture read failure") as caught:
            core.evaluate_mx(model, broken, "cpu", "E4M3_saved")
        self.assertTrue(caught.exception.bn_evaluation_audit["tensor_state_rolled_back"])
        self.assert_state_equal(before, model)
        self.assertTrue(all(not m._forward_hooks for m in model.modules()))
        self.assertTrue(all(not m.training for m in model.modules()))
        self.assertTrue(model.cache_is_empty)


if __name__ == "__main__":
    unittest.main()
