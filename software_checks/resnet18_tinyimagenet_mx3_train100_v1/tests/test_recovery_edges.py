"""Focused regressions for interrupted mutable aliases and optional best copies."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

import run_train
from mxpilot import artifacts
from mxpilot.continuation import find_latest_checkpoint
import test_engine_and_artifacts as fixtures


class RecoveryEdgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        fixtures.seed_all()
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.args = SimpleNamespace(run_root=self.root, data_root=self.root / "fixture_data",
                                    device="cpu", workers=0, cpu_threads=2, epochs_per_run=5)

    def save_checkpoint(self, path, epoch, **extra):
        artifacts.save_checkpoint(path, {"schema": artifacts.SCHEMA, "epoch": epoch, **extra})
        return path

    def test_recovery_command_uses_verified_immutable_epoch_despite_broken_last_alias(self):
        run = self.root / "interrupted"
        checkpoint = self.save_checkpoint(run / "checkpoints" / "epoch_00007.pt", 7)
        original_digest = artifacts.sha256(checkpoint)
        alias = run / "last_checkpoint.pt"
        alias.write_bytes(b"new alias with missing or stale checksum")
        alias.with_suffix(".pt.sha256").write_text("0" * 64 + "\n", encoding="ascii")
        report = {"last_completed_epoch": 7, "status": "interrupted"}

        run_train.write_next_step(self.args, run, report)

        command = report["next_command_powershell"]
        self.assertIn(str(checkpoint), command)
        self.assertNotIn("last_checkpoint.pt", command)
        self.assertIn(command, (run / "VOLGENDE_STAP.txt").read_text(encoding="utf-8"))
        self.assertEqual(artifacts.sha256(checkpoint), original_digest)
        self.assertEqual(alias.read_bytes(), b"new alias with missing or stale checksum")

    def best_fixture(self):
        source_run = self.root / "source"
        destination = self.root / "resume"
        destination.mkdir()
        config, hashes, digest, training_id = {"fixture": True}, {"fixture.py": "f" * 64}, "d" * 64, "lineage"
        metrics = [{"epoch": epoch, "accuracy_pct": float(epoch)} for epoch in range(1, 6)]
        state = {"config": config, "code_hashes": hashes, "dataset_index_digest": digest,
                 "training_id": training_id, "metrics": metrics}
        source = self.save_checkpoint(source_run / "checkpoints" / "epoch_00005.pt", 5, **state)
        return source, destination, config, hashes, digest, training_id, metrics, state

    def test_immutable_best_epoch_is_preferred_over_corrupt_optional_alias(self):
        source, destination, config, hashes, digest, training_id, metrics, state = self.best_fixture()
        best_state = dict(state, metrics=metrics[:3])
        immutable = self.save_checkpoint(source.parent / "epoch_00003.pt", 3, **best_state)
        alias = source.parent.parent / "best_E4M3_checkpoint.pt"
        alias.write_bytes(b"damaged optional alias")
        logger, report = mock.Mock(), {}
        before = artifacts.sha256(source), artifacts.sha256(immutable)

        with mock.patch.object(artifacts, "load_checkpoint", wraps=artifacts.load_checkpoint) as load:
            restored = run_train.restore_previous_best(
                source, destination, 3, config, hashes, digest, training_id, metrics, logger, report)

        self.assertTrue(restored)
        self.assertEqual(load.call_count, 1)
        self.assertEqual(load.call_args.args[0], immutable)
        self.assertEqual(artifacts.load_checkpoint(destination / "best_E4M3_checkpoint.pt")["epoch"], 3)
        self.assertEqual(before, (artifacts.sha256(source), artifacts.sha256(immutable)))
        self.assertEqual(alias.read_bytes(), b"damaged optional alias")
        logger.warning.assert_not_called()

    def test_missing_immutable_and_corrupt_best_alias_warn_without_blocking_source(self):
        source, destination, config, hashes, digest, training_id, metrics, _ = self.best_fixture()
        alias = source.parent.parent / "best_E4M3_checkpoint.pt"
        alias.write_bytes(b"alias interrupted before its checksum was copied")
        logger, report = mock.Mock(), {}
        original_digest = artifacts.sha256(source)

        restored = run_train.restore_previous_best(
            source, destination, 3, config, hashes, digest, training_id, metrics, logger, report)

        self.assertFalse(restored)
        self.assertTrue(report["warnings"])
        logger.warning.assert_called()
        self.assertFalse((destination / "best_E4M3_checkpoint.pt").exists())
        self.assertEqual(artifacts.load_checkpoint(source)["epoch"], 5)
        self.assertEqual(artifacts.sha256(source), original_digest)

    def test_completed_epoch_is_published_before_last_alias_sidecar_failure(self):
        helper = fixtures.ArtifactContractTests()
        run = self.root / "first"
        real_copy = artifacts.copy_checkpoint

        def interrupted_alias_copy(source, destination):
            if destination.name == "last_checkpoint.pt":
                # Reproduce the actual vulnerable interval: .pt has been
                # replaced but the new .pt.sha256 has not been installed.
                destination.write_bytes(source.read_bytes())
                raise OSError("fixture alias sidecar copy failed")
            return real_copy(source, destination)

        with helper.fixture_runner_context(), mock.patch.object(
            artifacts, "copy_checkpoint", side_effect=interrupted_alias_copy
        ):
            with self.assertRaisesRegex(OSError, "alias sidecar copy failed"):
                helper.execute_fixture_block(run, fixtures.TinyProtocolNet(num_classes=200), 1)

        config = json.loads((run_train.PACKAGE / "config_train100.json").read_text(encoding="utf-8"))
        immutable = run / "checkpoints" / "epoch_00001.pt"
        self.assertEqual(find_latest_checkpoint(self.root, config["experiment_id"]), immutable.resolve())
        self.assertEqual(artifacts.load_checkpoint(immutable)["epoch"], 1)
        progress = json.loads((run / "progress.json").read_text(encoding="utf-8"))
        report = json.loads((run / "run_report.json").read_text(encoding="utf-8"))
        self.assertEqual(progress["checkpoint"], "checkpoints/epoch_00001.pt")
        self.assertEqual(progress["epoch"], 1)
        self.assertEqual(report["last_completed_epoch"], 1)
        self.assertTrue((run / "last_checkpoint.pt").is_file())
        self.assertFalse((run / "last_checkpoint.pt.sha256").exists())
        self.assertTrue((run / "metrics.csv").is_file())

        # This is the recovery-advice step performed by main's finally block.
        report["status"] = "failed"
        run_train.write_next_step(self.args, run, report)
        self.assertIn(str(immutable), report["next_command_powershell"])
        self.assertNotIn("last_checkpoint.pt", report["next_command_powershell"])


if __name__ == "__main__":
    unittest.main()
