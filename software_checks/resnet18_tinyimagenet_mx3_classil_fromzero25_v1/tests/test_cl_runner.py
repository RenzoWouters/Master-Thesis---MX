"""Fresh 25-epoch start, isolated continuation and Class-IL output checks."""
from __future__ import annotations

from contextlib import ExitStack, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
from zipfile import ZipFile

import torch

import run_train
from mxpilot import artifacts as a, cl_checkpoint as cp
from mxpilot.engine import EVAL_PRECISIONS, TRAIN_PRECISIONS


def predictions(task=1):
    # All mistakes predict an unseen output (199). This must remain a Class-IL
    # error, not be removed by a seen-class or true-task logit mask.
    result = []
    for precision in EVAL_PRECISIONS:
        for label in range(200):
            support = 50 if label < task * 20 else 0
            correct = 25 if support else 0
            predicted = correct + (task * 500 if label == 199 else 0)
            result.append({"epoch": 1, "precision": precision, "class_id": label,
                           "support": support, "correct_count": correct, "predicted_count": predicted})
    return result


class RunnerTests(unittest.TestCase):
    def test_01_start_is_new_and_next_uses_only_the_new_run_root(self):
        started = run_train.arguments(["start"])
        self.assertEqual(started.command, "start")
        self.assertEqual(started.epochs_per_run, 25)
        self.assertEqual(started.device, "cuda:0")
        self.assertIn("fromzero25", started.run_root.name)
        self.assertNotEqual(started.run_root.name, "resnet18_tinyimagenet_mx3_classil_noreplay")
        resumed = run_train.arguments(["next"])
        self.assertEqual(resumed.command, "resume")
        self.assertEqual(resumed.epochs_per_run, 25)
        self.assertTrue(resumed.latest)
        self.assertEqual(resumed.run_root, started.run_root)
        explicit = run_train.arguments(["next", "--run-dir", "another-run"])
        self.assertFalse(explicit.latest)
        for argv in (["start", "--epochs-per-run", "100"],
                     ["next", "--epochs-per-run", "5"],
                     ["start", "--checkpoint", "old_pilot.pt"],
                     ["start", "--run-dir", "old_pilot"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_train.arguments(argv)

    def test_02_unseen_predictions_count_as_errors_but_unseen_images_are_rejected(self):
        rows = run_train.per_task_metrics(predictions(1), 5, 1, 5)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["accuracy_pct"] == 50.0 for row in rows))
        self.assertTrue(all(row["num_examples"] == 1000 for row in rows))
        self.assertTrue(all(row["evaluated_task"] == 1 for row in rows))
        rows2 = run_train.per_task_metrics(predictions(2), 101, 2, 1)
        self.assertEqual(len(rows2), 8)
        self.assertEqual({row["evaluated_task"] for row in rows2}, {1, 2})
        leaked = predictions(1)
        leaked[199]["support"] = 1
        with self.assertRaisesRegex(ValueError, "Toekomstige validatiebeelden"):
            run_train.per_task_metrics(leaked, 1, 1, 1)
        with self.assertRaisesRegex(ValueError, "alle 200"):
            run_train.per_task_metrics(predictions(1)[:-1], 1, 1, 1)

    def test_03_feedback_excludes_weights_images_and_hidden_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "run"
            root.mkdir()
            a.atomic_json(root / "run_metadata.json", {"schema": cp.SCHEMA, "kind": "training"})
            (root / "metrics.csv").write_text("precision,accuracy_pct\nE4M3,12.5\n")
            (root / "console.log").write_text("Synthetic test fixture, not research results.\n")
            (root / "weights.pt").write_bytes(b"not-in-feedback")
            (root / "data").mkdir()
            (root / "data" / "image.JPEG").write_bytes(b"not-in-feedback")
            (root / ".secret.json").write_text("{}")
            (root / "checkpoints").mkdir()
            (root / "checkpoints" / "rolling_1.pt").write_bytes(b"not-in-feedback")
            (root / "checkpoints" / "internal.json").write_text("{}")
            archive = a.feedback_bundle(root)
            with ZipFile(archive) as zipped:
                names = zipped.namelist()
            self.assertEqual(set(names), {"run/run_metadata.json", "run/metrics.csv", "run/console.log"})
            self.assertEqual((root / "weights.pt").read_bytes(), b"not-in-feedback")

    def test_04_fresh_runner_starts_at_zero_then_preserves_its_new_state(self):
        """Exercise checkpoint and record flow while replacing only heavy ML/data.

        Numbers below are synthetic protocol fixtures; this does not assert
        any real ResNet accuracy, runtime or actual 25-epoch training result.
        """
        config = json.loads((run_train.PACKAGE / "config_classil.json").read_text())
        events = []
        instances = []

        class Toy(torch.nn.Module):
            def __init__(self, num_classes):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([0.0]))
                self.num_classes = num_classes
                instances.append(self)

            def manifest(self):
                return {"fp32_eval": "synthetic-test", "num_classes": self.num_classes}

        def fake_train(model, optimizer, loader, device, epoch, **kwargs):
            if not events:
                self.assertEqual(epoch, 1)
                self.assertEqual(float(model.weight.detach()), 0.0)
            events.append(epoch)
            optimizer.zero_grad()
            model.weight.sum().backward()
            optimizer.step()
            rows = [{"epoch": epoch, "split": "train", "precision": p,
                     "loss": 1.0, "loss_kind": "synthetic", "accuracy_pct": 10.0,
                     "num_examples": 10000} for p in TRAIN_PRECISIONS]
            return rows, 0.1, {"optimizer_steps": 313}

        def fake_eval(model, loader, device, epoch, **kwargs):
            rows = [{"epoch": epoch, "split": "val", "precision": p,
                     "loss": 1.0, "loss_kind": "ce", "accuracy_pct": 50.0,
                     "num_examples": 1000} for p in EVAL_PRECISIONS]
            return rows, 0.1, predictions(), {"calibration_seconds": 0.01, "total_seconds": 0.12}, {"bn": torch.tensor([1.0])}

        task = SimpleNamespace(train=range(10000), val=range(1000), calibration=range(1000),
                               manifest={"class_order_sha256": config["class_order_sha256"],
                                         "train_index_digest": "task1-train"},
                               calibration_manifest={"selection_digest": "task1-calibration"})
        logger = SimpleNamespace(info=lambda *x: None, warning=lambda *x: None, handlers=[])
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            run = Path(temp) / "synthetic_runner"
            run.mkdir()
            old_run = Path(temp) / "old_user_pilot"
            old_run.mkdir()
            (old_run / "old_weights.pt").write_bytes(b"old-pilot-weights-must-never-be-read-or-overwritten")
            (old_run / "old_metrics.json").write_text('{"research_value": 57.3}')
            preserved = {p.name: p.read_bytes() for p in old_run.iterdir()}
            args = SimpleNamespace(command="start", data_root=Path(temp), download=False,
                                   workers=0, device="cpu", cpu_threads=1, print_every=50,
                                   epochs_per_run=25)
            patches = {
                "mxpilot.model.ResNet18MX": Toy,
                "mxpilot.data.prepare_dataset": mock.Mock(return_value={"index_digest": "data-sha"}),
                "mxpilot.cl_data.make_base_datasets": mock.Mock(return_value=object()),
                "mxpilot.cl_data.build_task_data": mock.Mock(return_value=task),
                "mxpilot.cl_data.make_task_loaders": mock.Mock(return_value=(object(), object())),
                "mxpilot.engine.train_epoch": fake_train,
                "mxpilot.full_eval.evaluate_epoch": fake_eval,
                "mxpilot.artifacts.package_code_hashes": mock.Mock(return_value={"run_train.py": "same-code"}),
                "run_train.runtime_contract": mock.Mock(return_value={"device": "cpu", "workers": 0}),
            }
            for name, value in patches.items():
                stack.enter_context(mock.patch(name, value))
            with mock.patch.object(cp, "load_checkpoint", side_effect=AssertionError("Fresh start must not load a checkpoint")):
                run_train.training_run(args, config, torch.device("cpu"), run, logger)
            self.assertEqual(events, list(range(1, 26)))
            self.assertEqual(json.loads((run / "status.json").read_text())["completed_global_epochs"], 25)
            latest, saved, warnings = cp.find_checkpoint(run)
            self.assertEqual(saved["completed_global_epochs"], 25)
            self.assertAlmostEqual(float(saved["model"]["weight"]), -0.75, places=5)
            self.assertFalse(warnings)
            self.assertTrue((run / "checkpoints" / "archive" / "epoch_00025.pt").exists())
            original_records = {p.name: p.read_bytes() for p in (run / "epochs").glob("*.json")}
            args.command = "resume"
            args.epochs_per_run = 25
            run_train.training_run(args, config, torch.device("cpu"), run, logger)
            self.assertEqual(events, list(range(1, 51)))
            _, resumed, _ = cp.find_checkpoint(run)
            self.assertEqual(resumed["completed_global_epochs"], 50)
            self.assertEqual(resumed["optimizer_steps_total"], 15650)
            self.assertEqual(resumed["calibration_digests"], {"1": "task1-calibration"})
            self.assertAlmostEqual(float(resumed["model"]["weight"]), -1.5, places=5)
            self.assertEqual(len(instances), 2)
            self.assertEqual(len(list((run / "epochs").glob("*.json"))), 50)
            for name, contents in original_records.items():
                self.assertEqual((run / "epochs" / name).read_bytes(), contents)
            self.assertEqual({p.name: p.read_bytes() for p in old_run.iterdir()}, preserved)


if __name__ == "__main__":
    unittest.main()
