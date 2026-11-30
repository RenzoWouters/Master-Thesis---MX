"""Small synthetic tests of the training contract and durable run artifacts.

These fixtures test software behavior; they are not Tiny ImageNet results.
Run from the package directory: python -m unittest discover -s tests -v
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import csv
import json
import logging
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from mxpilot import artifacts as a
from mxpilot.engine import TRAIN_PRECISIONS, evaluate, train_step
from mxpilot.model import PrecisionBatchNorm2d


class CountingSGD(torch.optim.SGD):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.steps = 0

    def step(self, closure=None):
        self.steps += 1
        return super().step(closure=closure)


class TinyProtocolNet(nn.Module):
    """A small distinct-logit fixture using the production precision BN class."""

    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        self.conv = nn.Conv2d(3, 4, 3, padding=1, bias=False)
        self.bn = PrecisionBatchNorm2d(4)
        self.classifier = nn.Linear(4, num_classes)
        self.precision = "E4M3"
        self.calls = []
        self.fail_fp32 = False

    def set_precision(self, precision):
        self.precision = precision
        self.bn.precision = precision
        return self

    @contextmanager
    def shared_source_triplet(self):
        audit = {"fixture_only": True, "source_cache_cleared": False}
        try:
            yield audit
        finally:
            audit["source_cache_cleared"] = True

    def forward(self, images):
        self.calls.append(self.precision)
        hidden = self.bn(self.conv(images)).mean(dim=(-1, -2))
        factor = {"E4M3": 1.0, "E2M3": 0.3, "E2M1": -0.7, "FP32": 1.2}[self.precision]
        output = self.classifier(hidden * factor)
        if self.precision == "FP32" and self.fail_fp32:
            return output * float("nan")
        return output


def fixed_batch(n=6):
    generator = torch.Generator().manual_seed(514)
    images = torch.randn(n, 3, 4, 4, generator=generator)
    targets = torch.arange(n) % 3
    return images, targets


def seed_all(seed=114):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class EngineContractTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        seed_all()

    def assert_same_state(self, first, second, *, exact=True):
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            if exact:
                self.assertTrue(torch.equal(first[name], second[name]), name)
            else:
                torch.testing.assert_close(first[name], second[name], rtol=2e-6, atol=2e-7, msg=name)

    def test_recursive_losses_are_summed_with_exactly_one_sgd_step(self):
        actual = TinyProtocolNet().train()
        expected = copy.deepcopy(actual)
        actual_optimizer = CountingSGD(actual.parameters(), lr=0.03)
        expected_optimizer = CountingSGD(expected.parameters(), lr=0.03)
        images, targets = fixed_batch()
        expected_losses = []
        teacher = None
        first_teacher = None
        last_output = None
        for precision in TRAIN_PRECISIONS:
            expected.set_precision(precision)
            output = expected(images)
            loss = F.cross_entropy(output, targets) if teacher is None else -(teacher * F.log_softmax(output, dim=1)).sum(dim=1).mean()
            expected_losses.append(loss)
            teacher = F.softmax(output.detach(), dim=1)
            if first_teacher is None:
                first_teacher = teacher
            last_output = output
        alternative_direct_teacher_loss = -(first_teacher * F.log_softmax(last_output.detach(), dim=1)).sum(dim=1).mean()
        self.assertGreater(abs(float(expected_losses[2].detach() - alternative_direct_teacher_loss)), 1e-7)
        expected_optimizer.zero_grad(set_to_none=True)
        sum(expected_losses).backward()
        expected_optimizer.step()

        rows, checks = train_step(actual, actual_optimizer, images, targets)
        self.assertEqual(actual_optimizer.steps, 1)
        self.assertEqual(checks["optimizer_steps"], 1)
        self.assertEqual(actual.calls, list(TRAIN_PRECISIONS))
        self.assertEqual([r["loss_kind"] for r in rows], ["ce", "soft_ce_teacher_E4M3", "soft_ce_teacher_E2M3"])
        for row, expected_loss in zip(rows, expected_losses):
            self.assertAlmostEqual(row["loss_sum"] / row["num_examples"], float(expected_loss.detach()), places=6)
        # This fails for averaging by three, a shared teacher, attached teachers,
        # or stepping once per precision instead of once per minibatch.
        self.assert_same_state(actual.state_dict(), expected.state_dict(), exact=False)

    def test_four_mode_evaluation_preserves_weights_bn_gradients_and_selection(self):
        model = TinyProtocolNet().train()
        optimizer = CountingSGD(model.parameters(), lr=0.03)
        images, targets = fixed_batch()
        train_step(model, optimizer, images, targets)
        before = {n: t.clone() for n, t in model.state_dict().items()}
        gradients = {n: p.grad.clone() for n, p in model.named_parameters()}
        model.calls.clear()
        loader = DataLoader(TensorDataset(images, targets), batch_size=4)
        rows, elapsed, predictions = evaluate(model, loader, "cpu", epoch=1, log=lambda _: None)
        self.assertTrue(model.training)
        self.assertEqual(model.precision, "E2M1")
        self.assertEqual(optimizer.steps, 1)
        self.assert_same_state(before, model.state_dict())
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.equal(parameter.grad, gradients[name]), name)
        self.assertEqual(model.calls, ["E4M3", "E2M3", "E2M1", "FP32"] * 2)
        self.assertGreaterEqual(elapsed, 0)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r["num_examples"] == 6 and r["loss_kind"] == "ce" for r in rows))
        for precision in ["E4M3", "E2M3", "E2M1", "FP32"]:
            group = [r for r in predictions if r["precision"] == precision]
            self.assertEqual(sum(r["support"] for r in group), 6)
            self.assertEqual(sum(r["predicted_count"] for r in group), 6)

    def test_eval_failure_still_restores_mode_and_bn_state(self):
        model = TinyProtocolNet().train().set_precision("E2M3")
        model.fail_fp32 = True
        before = {n: t.clone() for n, t in model.state_dict().items()}
        images, targets = fixed_batch()
        with self.assertRaises(FloatingPointError):
            evaluate(model, DataLoader(TensorDataset(images, targets), batch_size=6), "cpu", 1, log=lambda _: None)
        self.assertTrue(model.training)
        self.assertEqual(model.precision, "E2M3")
        self.assert_same_state(before, model.state_dict())

    def test_nonfinite_gradient_prevents_optimizer_update(self):
        model = TinyProtocolNet().train()
        optimizer = CountingSGD(model.parameters(), lr=0.03)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        handle = model.classifier.weight.register_hook(lambda grad: grad * float("nan"))
        try:
            with self.assertRaises(FloatingPointError):
                train_step(model, optimizer, *fixed_batch())
        finally:
            handle.remove()
        self.assertEqual(optimizer.steps, 0)
        for name, parameter in model.named_parameters():
            self.assertTrue(torch.equal(before[name], parameter), name)


class ArtifactContractTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        seed_all()

    def test_resume_rejects_changed_worker_count_before_data_or_model_updates(self):
        import run_train

        config = json.loads((run_train.PACKAGE / "config_pilot5.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            checkpoint = base / "source.pt"
            a.save_checkpoint(checkpoint, {
                "schema": a.SCHEMA, "config": config, "code_hashes": {"fixture": "same"},
                "runtime": {"workers": 2, "device_type": "cpu"}, "epoch": 1,
            })
            model = TinyProtocolNet()
            before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
            optimizer = CountingSGD(model.parameters(), lr=0.03)
            args = SimpleNamespace(command="resume", checkpoint=checkpoint, workers=0,
                                   stop_after_epoch=5, data_root=base / "unused", download=False)
            with patch("mxpilot.artifacts.package_code_hashes", return_value={"fixture": "same"}), \
                    patch("mxpilot.data.prepare_dataset") as dataset:
                with self.assertRaisesRegex(ValueError, "workers"):
                    run_train.training_run(args, config, torch.device("cpu"), model, optimizer,
                                           base, logging.getLogger("synthetic_worker_rejection"), {})
                dataset.assert_not_called()
            self.assertEqual(optimizer.steps, 0)
            for name, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, before[name]), name)

    def test_runtime_rejects_metadata_that_disagrees_with_fixed_training_contract(self):
        import run_train

        config = json.loads((run_train.PACKAGE / "config_pilot5.json").read_text(encoding="utf-8"))
        config["exponent_scale_code_offset"] = 5
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            (package / "config_pilot5.json").write_text(json.dumps(config), encoding="utf-8")
            args = SimpleNamespace(cpu_threads=2, workers=0, print_every=50, device="cpu")
            with patch.object(run_train, "PACKAGE", package):
                with self.assertRaisesRegex(ValueError, "pilotprotocol"):
                    run_train.setup_runtime(args)

    def test_checkpoint_is_weights_only_safe_and_restores_all_rngs(self):
        with tempfile.TemporaryDirectory(prefix="mx pilot checkpoint ") as directory:
            path = Path(directory) / "epoch_00001.pt"
            state = {"schema": a.SCHEMA, "model": TinyProtocolNet().state_dict(), "rng": a.capture_rng()}
            expected = (random.random(), np.random.random(3), torch.rand(3))
            a.save_checkpoint(path, state)
            loaded = a.load_checkpoint(path)
            self.assertEqual(torch.load(path, weights_only=True)["schema"], a.SCHEMA)
            a.restore_rng(loaded["rng"])
            self.assertEqual(random.random(), expected[0])
            np.testing.assert_array_equal(np.random.random(3), expected[1])
            torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)
            digest = a.sha256(path)
            with self.assertRaises(FileExistsError):
                a.save_checkpoint(path, state)
            self.assertEqual(a.sha256(path), digest)
            path.with_suffix(".pt.sha256").write_text("0" * 64 + "\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "checksum"):
                a.load_checkpoint(path)

    def test_rng_and_optimizer_restore_match_the_next_training_step(self):
        with tempfile.TemporaryDirectory() as directory:
            model = TinyProtocolNet().train()
            optimizer = CountingSGD(model.parameters(), lr=0.03)
            train_step(model, optimizer, *fixed_batch())
            path = Path(directory) / "epoch.pt"
            a.save_checkpoint(path, {"schema": a.SCHEMA, "model": model.state_dict(),
                                     "optimizer": optimizer.state_dict(), "rng": a.capture_rng()})
            next_images = torch.randn(6, 3, 4, 4) * np.random.uniform(0.5, 1.0) + random.random()
            targets = torch.arange(6) % 3
            uninterrupted_rows, _ = train_step(model, optimizer, next_images, targets)
            expected = {n: t.clone() for n, t in model.state_dict().items()}

            resumed = TinyProtocolNet().train()
            resumed_optimizer = CountingSGD(resumed.parameters(), lr=0.03)
            state = a.load_checkpoint(path)
            resumed.load_state_dict(state["model"])
            resumed_optimizer.load_state_dict(state["optimizer"])
            a.restore_rng(state["rng"])
            resumed_images = torch.randn(6, 3, 4, 4) * np.random.uniform(0.5, 1.0) + random.random()
            torch.testing.assert_close(next_images, resumed_images, rtol=0, atol=0)
            resumed_rows, _ = train_step(resumed, resumed_optimizer, resumed_images, targets)
            self.assertEqual(uninterrupted_rows, resumed_rows)
            for name, tensor in resumed.state_dict().items():
                self.assertTrue(torch.equal(tensor, expected[name]), name)

    def test_csv_schema_and_feedback_exclude_checkpoints_and_leave_logs_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory) / "fixture_run"
            run_dir.mkdir()
            metric = dict(epoch=1, split="val", precision="E4M3", loss=1.0, loss_kind="ce", accuracy_pct=25.0, num_examples=4)
            epoch = dict(epoch=1, lr=0.03, train_seconds=1.0, val_seconds=0.5, epoch_seconds=1.6,
                         peak_cuda_allocated_mib=None, peak_cuda_reserved_mib=None)
            prediction = dict(epoch=1, precision="E4M3", class_id=0, predicted_count=2, correct_count=1, support=2)
            a.write_history(run_dir, [metric], [epoch], [prediction])
            a.atomic_json(run_dir / "run_report.json", {"status": "synthetic_fixture"})
            (run_dir / "last_checkpoint.pt").write_bytes(b"not a real model")
            (run_dir / "checkpoints").mkdir()
            (run_dir / "checkpoints" / "must_not_bundle.csv").write_text("fixture")
            (run_dir / ".ipynb_checkpoints").mkdir()
            (run_dir / ".ipynb_checkpoints" / "temporary.ipynb").write_text("{}")
            original = (run_dir / "metrics.csv").read_bytes()
            with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as handle:
                self.assertEqual(tuple(csv.DictReader(handle).fieldnames), a.METRIC_FIELDS)
            bundle = a.feedback_bundle(run_dir)
            a.feedback_bundle(run_dir)  # Updating a bundle must not include itself.
            with ZipFile(bundle) as archive:
                names = archive.namelist()
                self.assertIn("fixture_run/metrics.csv", names)
                self.assertIn("fixture_run/run_report.json", names)
                self.assertFalse(any(name.endswith((".pt", ".zip")) for name in names))
                self.assertFalse(any("checkpoints/" in name for name in names))
                self.assertEqual(archive.read("fixture_run/metrics.csv"), original)
            self.assertEqual((run_dir / "metrics.csv").read_bytes(), original)

    def test_epoch_resume_preserves_source_and_matches_uninterrupted_history(self):
        import run_train

        config = json.loads((run_train.PACKAGE / "config_pilot5.json").read_text(encoding="utf-8"))
        logger = logging.getLogger("mxpilot_test_synthetic")
        logger.handlers = [logging.NullHandler()]

        def fixture_loaders(data_dir, batch_size, num_workers, seed, device, epoch):
            generator = torch.Generator().manual_seed(seed + epoch)
            images = torch.randn(6, 3, 4, 4, generator=generator)
            targets = torch.arange(6) % 3
            dataset = TensorDataset(images, targets)
            return DataLoader(dataset, batch_size=3), DataLoader(dataset, batch_size=3)

        def execute(directory, model, stop_epoch, checkpoint=None):
            directory.mkdir()
            args = SimpleNamespace(command="resume" if checkpoint else "run", checkpoint=checkpoint,
                                   data_root=directory / "fixture_data", download=False, workers=0,
                                   print_every=100, stop_after_epoch=stop_epoch)
            report = {"last_completed_epoch": 0}
            optimizer = CountingSGD(model.parameters(), lr=config["learning_rate"])
            run_train.training_run(args, config, torch.device("cpu"), model, optimizer,
                                   directory, logger, report)
            return report

        with tempfile.TemporaryDirectory() as directory, \
                patch("mxpilot.data.prepare_dataset", return_value={"index_digest": "synthetic_fixture_only"}), \
                patch("mxpilot.data.make_loaders", side_effect=fixture_loaders), \
                patch("mxpilot.artifacts.package_code_hashes", return_value={"fixture": "stable_code"}):
            base = Path(directory)
            initial = TinyProtocolNet(num_classes=200)
            first = copy.deepcopy(initial)
            execute(base / "first", first, 2)
            source_log = (base / "first" / "metrics.csv").read_bytes()
            source_checkpoint = base / "first" / "last_checkpoint.pt"
            resumed = TinyProtocolNet(num_classes=200)
            report = execute(base / "resumed", resumed, 3, source_checkpoint)
            uninterrupted = copy.deepcopy(initial)
            execute(base / "uninterrupted", uninterrupted, 3)
            self.assertEqual(report["last_completed_epoch"], 3)
            self.assertEqual(report["optimizer_steps_total"], 6)
            self.assertEqual((base / "first" / "metrics.csv").read_bytes(), source_log)
            self.assertEqual((base / "resumed" / "metrics.csv").read_bytes(),
                             (base / "uninterrupted" / "metrics.csv").read_bytes())
            for name, tensor in resumed.state_dict().items():
                self.assertTrue(torch.equal(tensor, uninterrupted.state_dict()[name]), name)
            checkpoint = a.load_checkpoint(base / "resumed" / "last_checkpoint.pt")
            self.assertEqual(len(checkpoint["metrics"]), 3 * 7)
            self.assertEqual([e["epoch"] for e in checkpoint["epochs"]], [1, 2, 3])
            self.assertEqual(len({(r["epoch"], r["split"], r["precision"]) for r in checkpoint["metrics"]}), 21)


if __name__ == "__main__":
    unittest.main()
