"""Final-epoch runner tests; every metric here is a synthetic test fixture.

Model mathematics and checkpoint provenance have separate tests. These tests
exercise phase ordering, the anchor gate, persisted failure feedback and source
file verification without running a research evaluation or changing real data.
"""
from __future__ import annotations

from contextlib import contextmanager, redirect_stdout
import copy
import csv
import io
import json
import logging
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import torch

import run_diagnose as runner


def historical_anchor(epoch=100, precision="E4M3"):
    return {"epoch": epoch, "split": "val", "precision": precision,
            "accuracy_pct": 50.0, "loss": 1.0, "loss_kind": "ce", "num_examples": 10000}


class AnchorTests(unittest.TestCase):
    def test_exact_and_both_tolerance_boundaries(self):
        state = {"metrics": [historical_anchor()]}
        for difference, status in [(0, "exact"), (5, "within_tolerance"),
                                   (-5, "within_tolerance"), (6, "failed"), (-6, "failed")]:
            with self.subTest(difference=difference):
                correct = 5000 + difference
                row = {"epoch": 100, "precision": "E4M3", "num_examples": 10000,
                       "correct": correct, "accuracy_pct": correct / 100}
                actual = runner.check_anchor(row, state)
                self.assertEqual(actual["status"], status)
                self.assertEqual(actual["correct_difference"], difference)

    def test_duplicate_or_incomplete_anchor_is_rejected(self):
        row = {"epoch": 100, "precision": "E4M3", "num_examples": 10000,
               "correct": 5000, "accuracy_pct": 50.0}
        for metrics in [[], [historical_anchor(), historical_anchor()],
                        [{**historical_anchor(), "num_examples": 9999}]]:
            with self.subTest(metrics=metrics), self.assertRaises(ValueError):
                runner.check_anchor(row, {"metrics": metrics})


class ExperimentFlowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.destination = Path(self.temporary.name)
        self.args = SimpleNamespace(workers=0, cpu_threads=1)
        self.device = torch.device("cpu")
        self.logger = logging.getLogger("synthetic_bn_runner_flow")
        self.logger.handlers.clear()
        self.logger.addHandler(logging.NullHandler())
        self.logger.propagate = False
        self.report = {"training_id": "synthetic-test-lineage"}
        self.paths = {epoch: Path(f"synthetic_epoch_{epoch}.pt") for epoch in runner.EPOCHS}
        self.calibration = object()
        self.validation = object()
        self.prepared = (self.paths, self.calibration, self.validation)
        self.events = []
        self.models = []
        self.deviations = {}
        self.states = {
            epoch: {"model": {"synthetic.epoch": torch.tensor(float(epoch))},
                    "metrics": [historical_anchor(epoch, precision) for precision in runner.PRECISIONS]}
            for epoch in runner.EPOCHS
        }

    @contextmanager
    def mocked_computation(self):
        def load(path, epoch, reference, training_id):
            self.assertEqual(path, self.paths[epoch])
            self.assertEqual(training_id, self.report["training_id"])
            self.events.append(("load", epoch))
            return copy.deepcopy(self.states[epoch])

        def build(model_state, precision, device):
            model = SimpleNamespace(epoch=int(model_state["synthetic.epoch"]),
                                    precision=precision, calibrated=False)
            self.models.append(model)  # Keep identities alive to test fresh copies.
            return model

        def calibrate(model, loader, device, log):
            self.assertIs(loader, self.calibration)
            self.assertFalse(model.calibrated)
            self.events.append(("calibrate", model.epoch, model.precision))
            model.calibrated = True
            return {"num_examples": 10000, "num_batches": 313,
                    "parameters_and_other_banks_unchanged": True, "gradient_updates": 0}

        def evaluate(model, loader, device, variant, log):
            self.assertIs(loader, self.validation)
            self.assertEqual(model.calibrated, variant.endswith("_calibrated"))
            self.events.append(("evaluate", model.epoch, variant))
            difference = self.deviations.get((model.epoch, model.precision), 0) if not model.calibrated else 0
            correct = 5000 + difference
            row = {"variant": variant, "weight_mode": model.precision.lower(),
                   "bn_mode": "calibrated" if model.calibrated else "saved",
                   "num_examples": 10000, "correct": correct, "accuracy_pct": correct / 100,
                   "ce_loss": 1.0, "classes_predicted": 200, "dominant_class_id": 0,
                   "dominant_share_pct": 0.5, "mean_top1_probability": 0.5,
                   "max_abs_logit": 1.0, "eval_seconds": 0.0}
            predictions = [{"variant": variant, "class_id": index, "predicted_count": 50,
                            "correct_count": 25 + (difference if index == 0 else 0), "support": 50}
                           for index in range(200)]
            return row, predictions, []

        with patch("checkpoint_io.load_verified_checkpoint", side_effect=load), \
             patch("bn_dip_core.build_model", side_effect=build), \
             patch("bn_dip_core.calibrate_mx_bn", side_effect=calibrate) as calibration, \
             patch("bn_dip_core.evaluate_mx", side_effect=evaluate), \
             patch.object(runner, "make_loader", side_effect=lambda dataset, *_: dataset):
            yield calibration

    def test_all_three_saved_pass_before_any_calibration_and_each_variant_is_fresh(self):
        # Both allowed boundary deviations must still permit the intervention.
        self.assertEqual(runner.EPOCHS, (100,))
        self.deviations = {(100, "E4M3"): 5, (100, "E2M3"): -5}
        with self.mocked_computation() as calibration:
            runner.run_experiment(self.args, self.destination, self.device, self.logger,
                                  self.report, self.prepared)
        expected = [("evaluate", epoch, precision + "_" + mode)
                    for mode in ("saved", "calibrated")
                    for epoch in runner.EPOCHS for precision in runner.PRECISIONS]
        self.assertEqual([event for event in self.events if event[0] == "evaluate"], expected)
        first_calibration = next(i for i, event in enumerate(self.events) if event[0] == "calibrate")
        self.assertEqual(sum(event[0] == "evaluate" for event in self.events[:first_calibration]), 3)
        self.assertEqual(calibration.call_count, 3)
        self.assertEqual(len({id(model) for model in self.models}), 6)
        self.assertEqual(self.report["status"], "completed")
        self.assertEqual(self.report["completed_evaluations"], 6)
        self.assertEqual(len(self.report["anchors"]), 3)
        with (self.destination / "metrics.csv").open(newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 6)
        for epoch, state in self.states.items():
            self.assertEqual(float(state["model"]["synthetic.epoch"]), epoch)

    def test_six_image_anchor_failure_stops_and_persists_before_any_calibration(self):
        self.deviations = {(100, "E2M3"): 6}
        with self.mocked_computation() as calibration:
            with self.assertRaisesRegex(RuntimeError, "BN-diagnose gestopt"):
                runner.run_experiment(self.args, self.destination, self.device, self.logger,
                                      self.report, self.prepared)
        calibration.assert_not_called()
        self.assertEqual(sum(event[0] == "evaluate" for event in self.events), 2)
        with (self.destination / "anchor_checks.csv").open(newline="") as handle:
            anchors = list(csv.DictReader(handle))
        self.assertEqual(len(anchors), 2)
        self.assertEqual(anchors[-1]["status"], "failed")
        self.assertEqual(anchors[-1]["correct_difference"], "6")
        saved_report = json.loads((self.destination / "run_report.json").read_text())
        self.assertEqual(len(saved_report["metrics"]), 2)
        self.assertEqual(json.loads((self.destination / "calibration_reports.json").read_text()), [])
        self.assertNotIn("all_evaluations_state_unchanged", self.report)
        self.assertTrue(self.report["source_model_state_unchanged"])


class FailureFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source" / "checkpoints" / "epoch_00100.pt"
        self.source.parent.mkdir(parents=True)
        self.source.write_bytes(b"synthetic test source; never a model checkpoint")
        self.sidecar = self.source.with_suffix(".pt.sha256")
        self.sidecar.write_text(runner.sha256(self.source) + "\n", encoding="ascii")
        self.output = self.root / "output"
        self.addCleanup(self.close_logger)

    @staticmethod
    def close_logger():
        logger = logging.getLogger("mx3_bn_epoch100")
        for handler in logger.handlers[:]:
            handler.close()
            logger.removeHandler(handler)

    def test_preflight_rejects_different_source_sha_before_loading_checkpoint(self):
        report = {}
        with patch("checkpoint_io.discover_checkpoints", return_value={100: self.source}), \
             patch("checkpoint_io.load_verified_checkpoint") as loader:
            with self.assertRaisesRegex(ValueError, "SHA256 in de oorspronkelijke feedback"):
                runner.prepare_inputs(SimpleNamespace(source_root=self.source.parent.parent),
                                      self.root, report, logging.getLogger("synthetic_sha_preflight"))
        loader.assert_not_called()
        self.assertEqual(len(report["source_signatures"]), 1)
        self.assertEqual(report["source_signatures"][0]["sha256"], runner.sha256(self.source))
        self.assertEqual(report["source_checkpoints"], [])

    def call_main(self, action):
        def prepare(args, destination, report, logger):
            report["source_signatures"] = [runner.source_signature(self.source)]
            report["training_id"] = "synthetic-test-lineage"
            return (None, None, None)

        with patch.object(runner, "verify_package", return_value={"synthetic_fixture": True}), \
             patch.object(runner, "copy_materials"), \
             patch.object(runner, "configure_runtime", return_value=torch.device("cpu")), \
             patch("mxpilot.artifacts.environment", return_value={"device": "cpu"}), \
             patch.object(runner, "prepare_inputs", side_effect=prepare), \
             patch.object(runner, "run_control", side_effect=action), \
             redirect_stdout(io.StringIO()):
            code = runner.main(["check", "--source-root", str(self.source.parent.parent),
                                "--data-root", str(self.root / "data"), "--output-root", str(self.output),
                                "--device", "cpu", "--workers", "0"])
        folders = list(self.output.iterdir())
        self.assertEqual(len(folders), 1)
        destination = folders[0]
        report = json.loads((destination / "run_report.json").read_text())
        bundle = destination / "feedback_bundle.zip"
        self.assertTrue(bundle.is_file())
        with ZipFile(bundle) as archive:
            bundled_report = json.loads(archive.read(destination.name + "/run_report.json"))
            self.assertEqual(bundled_report, report)
            self.assertFalse(any(name.endswith(".pt") for name in archive.namelist()))
        return code, report

    def test_runtime_failure_still_saves_feedback_and_verifies_unchanged_sources(self):
        before = (self.source.read_bytes(), self.sidecar.read_bytes())
        failure_audit = {"failed": True, "tensor_state_rolled_back": True, "gradient_updates": 0}

        def fail(*args):
            error = RuntimeError("synthetic controlled failure")
            error.bn_calibration_audit = failure_audit
            raise error

        code, report = self.call_main(fail)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["error"], "synthetic controlled failure")
        self.assertIn("traceback", report)
        self.assertEqual(report["bn_calibration_audit"], failure_audit)
        self.assertTrue(report["source_files_unchanged"])
        self.assertEqual((self.source.read_bytes(), self.sidecar.read_bytes()), before)

    def test_source_change_turns_successful_control_into_failed_feedback(self):
        # Only mutate the disposable fixture, never a project checkpoint.
        def mutate_fixture(args, destination, device, logger, report, prepared):
            self.sidecar.write_text("f" * 64 + "\n", encoding="ascii")
            report["status"] = "checked"

        code, report = self.call_main(mutate_fixture)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["source_files_unchanged"])
        self.assertIn("source_integrity_error", report)
        self.assertEqual(report["source_file_checks"], [{"path": str(self.source), "unchanged": False}])


if __name__ == "__main__":
    unittest.main()
