"""Meaningful restart/recovery checks, with small CPU states instead of training."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from mxpilot import artifacts as a, cl_checkpoint as cp


CONFIG = {"total_epochs": 1000, "steps_per_epoch": 313, "learning_rate": 0.03}
CODE = {"run_train.py": "code-sha"}
RUNTIME = {"torch": "test-cpu-runtime", "workers": 0, "device": "cpu"}


def record(epoch):
    task, within = cp.coordinates(epoch)
    return {"global_epoch": epoch, "task_id": task, "epoch_in_task": within,
            "metrics": [{"accuracy_pct": 12.5}], "timing": {"train_seconds": 1.25,
            "checkpoint_seconds": None, "total_seconds": None}}


def state(run_dir, epoch):
    task, within = cp.coordinates(epoch)
    return {"schema": cp.SCHEMA, "run_id": run_dir.name,
            "config": copy.deepcopy(CONFIG), "code_hashes": CODE.copy(),
            "runtime": RUNTIME.copy(), "dataset_index_digest": "dataset-sha",
            "class_order_sha256": "order-sha", "completed_global_epochs": epoch,
            "optimizer_steps_total": epoch * 313, "task_id": task, "epoch_in_task": within,
            "epoch_record": record(epoch), "model": {"weight": torch.tensor([float(epoch)])}}


def save_epoch(run_dir, epoch, *, publish=True):
    saved = state(run_dir, epoch)
    path = run_dir / "checkpoints" / f"rolling_{epoch % 2}.pt"
    cp.save_checkpoint(path, saved)
    if publish:
        measured = copy.deepcopy(saved["epoch_record"])
        measured["timing"].update(checkpoint_seconds=0.1, total_seconds=1.35)
        cp.write_epoch_record(run_dir, measured)
        cp.publish_progress(run_dir, path, saved)
    return path, saved


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run = self.root / "training_run"
        self.run.mkdir()

    def validate(self, saved, **overrides):
        parameters = {"config": CONFIG, "code_hashes": CODE, "runtime": RUNTIME,
                      "dataset_digest": "dataset-sha", "order_digest": "order-sha"}
        parameters.update(overrides)
        cp.validate_resume(saved, **parameters)

    def test_01_epoch_coordinates_and_no_silent_task_crossing(self):
        self.assertEqual(cp.coordinates(99), (1, 99))
        self.assertEqual(cp.coordinates(100), (1, 100))
        self.assertEqual(cp.coordinates(101), (2, 1))
        self.assertEqual(cp.coordinates(1000), (10, 100))
        self.assertEqual(cp.block_end(0), 25)
        self.assertEqual(cp.block_end(5), 25)
        self.assertEqual(cp.block_end(17), 25)
        self.assertEqual(cp.block_end(25), 50)
        self.assertEqual(cp.block_end(99), 100)
        self.assertEqual(cp.block_end(100), 125)
        self.assertEqual(cp.block_end(999), 1000)
        self.assertEqual(cp.block_end(0, 100), 25)
        for invalid in [0, -1, True, 101]:
            with self.assertRaises(ValueError):
                cp.block_end(0, invalid)
        for epoch in [99, 100, 101]:
            self.validate(state(self.run, epoch))

    def test_02_resume_rejects_all_contract_drift_and_offline_schema(self):
        saved = state(self.run, 100)
        self.validate(saved)
        changes = [
            {"config": {**CONFIG, "learning_rate": 0.1}},
            {"code_hashes": {"run_train.py": "changed"}},
            {"runtime": {**RUNTIME, "workers": 2}},
            {"dataset_digest": "different-data"},
            {"order_digest": "different-class-order"},
        ]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.validate(saved, **change)
        for patch in [
            {"schema": "offline-all-classes"},
            {"schema": "resnet18-tinyimagenet-mx3-classil-noreplay-v1"},
            {"completed_global_epochs": 1000},
            {"optimizer_steps_total": 100}, {"task_id": 2}, {"epoch_in_task": 99},
            {"epoch_record": record(99)},
        ]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                self.validate({**saved, **patch})
        checkpoint = self.run / "offline.pt"
        cp.save_checkpoint(checkpoint, {**saved, "schema": "offline-all-classes"})
        with self.assertRaises(ValueError):
            cp.load_checkpoint(checkpoint)
        pilot = self.run / "old_pilot_or_full.pt"
        cp.save_checkpoint(pilot, {**saved, "schema": "resnet18-tinyimagenet-mx3-classil-noreplay-v1"})
        with self.assertRaises(ValueError):
            cp.load_checkpoint(pilot)

    def test_03_immutable_measurement_never_replaces_research_values(self):
        first = record(1)
        first["timing"].update(checkpoint_seconds=0.1, total_seconds=1.35)
        cp.write_epoch_record(self.run, first)
        path = self.run / "epochs" / "epoch_00001.json"
        original_bytes = path.read_bytes()
        # A recovered checkpoint cannot invent unavailable I/O timing or
        # replace measurements already committed before the interruption.
        cp.write_epoch_record(self.run, record(1))
        self.assertEqual(path.read_bytes(), original_bytes)
        changed = record(1)
        changed["metrics"][0]["accuracy_pct"] = 13.0
        with self.assertRaisesRegex(ValueError, "niets overschreven"):
            cp.write_epoch_record(self.run, changed)
        self.assertEqual(path.read_bytes(), original_bytes)

    def test_04_orphan_complete_checkpoint_recovers_record_then_progress(self):
        save_epoch(self.run, 1)
        old_record = (self.run / "epochs" / "epoch_00001.json").read_bytes()
        newest, _ = save_epoch(self.run, 2, publish=False)
        self.assertEqual(json.loads((self.run / "progress.json").read_text())["completed_global_epochs"], 1)
        found, saved, warnings = cp.find_checkpoint(self.run)
        self.assertEqual(found, newest)
        self.assertEqual(saved["completed_global_epochs"], 2)
        self.assertFalse(warnings)
        cp.recover_measurements(self.run, found, saved)
        recovered = json.loads((self.run / "epochs" / "epoch_00002.json").read_text())
        self.assertIn("recovery_note", recovered)
        self.assertIsNone(recovered["timing"]["checkpoint_seconds"])
        self.assertEqual(json.loads((self.run / "progress.json").read_text())["completed_global_epochs"], 2)
        self.assertEqual((self.run / "epochs" / "epoch_00001.json").read_bytes(), old_record)

    def test_05_active_corruption_blocks_rollback_and_inactive_partial_is_retained(self):
        active, _ = save_epoch(self.run, 1)
        inactive = self.run / "checkpoints" / "rolling_0.pt"
        inactive.write_bytes(b"interrupted-checkpoint-write")
        found, saved, warnings = cp.find_checkpoint(self.run)
        self.assertEqual(found, active)
        self.assertEqual(saved["completed_global_epochs"], 1)
        self.assertEqual(len(warnings), 1)
        self.assertEqual(inactive.read_bytes(), b"interrupted-checkpoint-write")
        # Make epoch2 valid and active. Corruption may not fall back to epoch1.
        active2, _ = save_epoch(self.run, 2)
        active2.write_bytes(b"corrupt-active")
        with self.assertRaisesRegex(ValueError, "checksum"):
            cp.find_checkpoint(self.run)

    def test_06_recovery_blocks_missing_history_and_newer_raw_measurements(self):
        path, saved = save_epoch(self.run, 3, publish=False)
        cp.write_epoch_record(self.run, record(1))
        with self.assertRaisesRegex(ValueError, "ontbrekende eerdere"):
            cp.recover_measurements(self.run, path, saved)
        cp.write_epoch_record(self.run, record(2))
        cp.write_epoch_record(self.run, record(4))
        with self.assertRaisesRegex(ValueError, "rollback geblokkeerd"):
            cp.recover_measurements(self.run, path, saved)
        self.assertFalse((self.run / "progress.json").exists())

    def test_07_archives_first_block_and_task_ends_and_preserves_old_weights(self):
        for epoch in [5, 24, 25, 26, 99, 100, 101, 1000]:
            path, _ = save_epoch(self.run, epoch, publish=False)
            cp.archive_if_needed(self.run, path, epoch)
        archived = sorted((self.run / "checkpoints" / "archive").glob("*.pt"))
        self.assertEqual([x.name for x in archived], ["epoch_00025.pt", "epoch_00100.pt", "epoch_01000.pt"])
        self.assertEqual(cp.load_checkpoint(archived[0])["completed_global_epochs"], 25)
        with self.assertRaises(FileExistsError):
            cp.save_checkpoint(archived[0], state(self.run, 6), immutable=True)

    def test_08_latest_requires_a_unique_unfinished_training(self):
        a.atomic_json(self.run / "run_metadata.json", {"schema": cp.SCHEMA, "kind": "training"})
        save_epoch(self.run, 1)
        old = self.root / "old_pilot"
        old.mkdir()
        a.atomic_json(old / "run_metadata.json", {
            "schema": "resnet18-tinyimagenet-mx3-classil-noreplay-v1", "kind": "training"})
        (old / "checkpoints").mkdir()
        (old / "checkpoints" / "rolling_1.pt").write_bytes(b"old-user-pilot-sentinel")
        self.assertEqual(cp.latest_run(self.root), self.run)
        second = self.root / "other_training"
        second.mkdir()
        a.atomic_json(second / "run_metadata.json", {"schema": cp.SCHEMA, "kind": "training"})
        save_epoch(second, 1)
        with self.assertRaisesRegex(ValueError, "precies één"):
            cp.latest_run(self.root)
        a.atomic_json(second / "progress.json", {"completed_global_epochs": 1000})
        self.assertEqual(cp.latest_run(self.root), self.run)

    def test_09_restored_rng_and_optimizer_match_continuous_toy_trajectory(self):
        def initialize():
            random.seed(71)
            np.random.seed(71)
            torch.manual_seed(71)
            model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.25), torch.nn.Linear(8, 2))
            optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9)
            return model, optimizer

        def step(model, optimizer):
            images = torch.randn(6, 4) + random.random() + float(np.random.random())
            targets = torch.randn(6, 2)
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(images), targets)
            loss.backward()
            optimizer.step()
            return loss.detach().clone()

        continuous, continuous_opt = initialize()
        losses = [step(continuous, continuous_opt) for _ in range(6)]
        split, split_opt = initialize()
        for _ in range(3):
            step(split, split_opt)
        saved = state(self.run, 100)  # Restart at the task1/task2 boundary.
        saved.update(model=split.state_dict(), optimizer=split_opt.state_dict(), rng=a.capture_rng())
        path = self.run / "checkpoints" / "rolling_0.pt"
        cp.save_checkpoint(path, saved)
        restored, restored_opt = initialize()  # consumes RNG before restoration
        loaded = cp.load_checkpoint(path)
        self.validate(loaded)
        restored.load_state_dict(loaded["model"])
        restored_opt.load_state_dict(loaded["optimizer"])
        a.restore_rng(loaded["rng"])
        replayed_losses = [step(restored, restored_opt) for _ in range(3)]
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(losses[3:], replayed_losses)))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(continuous.parameters(), restored.parameters())))
        self.assertEqual(cp.coordinates(loaded["completed_global_epochs"] + 1), (2, 1))

    def test_10_existing_identical_archive_repairs_missing_checksum_after_crash(self):
        path, _ = save_epoch(self.run, 25, publish=False)
        cp.archive_if_needed(self.run, path, 25)
        archive = self.run / "checkpoints" / "archive" / "epoch_00025.pt"
        raw = archive.read_bytes()
        archive.with_suffix(".pt.sha256").unlink()
        cp.archive_if_needed(self.run, path, 25)
        self.assertEqual(archive.read_bytes(), raw)
        self.assertEqual(cp.load_checkpoint(archive)["completed_global_epochs"], 25)


if __name__ == "__main__":
    unittest.main()
