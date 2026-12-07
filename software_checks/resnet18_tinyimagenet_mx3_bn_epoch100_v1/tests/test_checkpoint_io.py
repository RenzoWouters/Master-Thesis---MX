"""Final-epoch selection, immutable-source and provenance regression tests."""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from checkpoint_io import (DEFAULT_EPOCHS, DEFAULT_TRAINING_ID, EXPERIMENT_ID,
                           MX_PRECISIONS, PROGRESS_SCHEMA, discover_checkpoints,
                           load_verified_checkpoint)


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
PACKAGE = Path(__file__).resolve().parents[1]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    return {p.relative_to(root).as_posix(): (digest(p), p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file()}


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def run_folder(self, name="run_a", epochs=DEFAULT_EPOCHS, training_id=DEFAULT_TRAINING_ID,
                   data_suffix=b"", report_only=False):
        run = self.root / name
        paths = {}
        for epoch in epochs:
            path = run / "checkpoints" / f"epoch_{epoch:05d}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"synthetic checkpoint {epoch}".encode() + data_suffix)
            path.with_suffix(".pt.sha256").write_text(digest(path) + "\n", encoding="ascii")
            paths[epoch] = path
        latest = max(epochs)
        if not report_only:
            dump(run / "progress.json", {"schema": PROGRESS_SCHEMA, "training_id": training_id,
                 "experiment_id": EXPERIMENT_ID, "epoch": latest,
                 "checkpoint": f"checkpoints/epoch_{latest:05d}.pt",
                 "checkpoint_sha256": digest(paths[latest])})
        dump(run / "run_report.json", {"training_id": training_id, "experiment_id": EXPERIMENT_ID,
                                      "last_completed_epoch": latest})
        return run, paths

    def test_import_and_discovery_do_not_import_torch(self):
        _, expected = self.run_folder()
        result = subprocess.run([sys.executable, "-c",
            "import sys; import checkpoint_io; "
            "checkpoint_io.discover_checkpoints(sys.argv[1]); "
            "assert 'torch' not in sys.modules", str(self.root)],
            cwd=PACKAGE, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(discover_checkpoints(self.root), expected)

    def test_selects_across_folders_and_preserves_every_source_byte(self):
        _, first = self.run_folder("run_a", (98,))
        _, second = self.run_folder("run_b", (99, 100))
        before = snapshot(self.root)
        self.assertEqual(discover_checkpoints(self.root, epochs=(98, 99, 100)), first | second)
        self.assertEqual(snapshot(self.root), before)

    def test_concrete_run_and_report_only_supported(self):
        run, expected = self.run_folder(report_only=True)
        self.assertEqual(discover_checkpoints(run), expected)

    def test_other_lineage_ignored_but_never_selected(self):
        _, expected = self.run_folder()
        self.run_folder("other", training_id="independent", data_suffix=b"different")
        self.assertEqual(discover_checkpoints(self.root), expected)
        with self.assertRaises(FileNotFoundError):
            discover_checkpoints(self.root, training_id="absent")

    def test_irrelevant_check_and_failed_folders_need_no_lineage_metadata(self):
        _, expected = self.run_folder()
        dump(self.root / "old_check" / "run_report.json",
             {"kind": "check", "status": "check_passed", "last_completed_epoch": 0, "training_id": None})
        failed = self.root / "old_failed"
        failed.mkdir()
        (failed / "run_report.json").write_text("{incomplete", encoding="utf-8")
        self.assertEqual(discover_checkpoints(self.root), expected)

    def test_requested_checkpoint_without_metadata_is_rejected(self):
        run, _ = self.run_folder()
        (run / "progress.json").unlink()
        (run / "run_report.json").unlink()
        with self.assertRaisesRegex(ValueError, "Geen progress.json of run_report.json"):
            discover_checkpoints(self.root)

    def test_identical_recovery_copies_are_deterministic(self):
        _, expected = self.run_folder("a_original")
        self.run_folder("z_copy")
        self.assertEqual(discover_checkpoints(self.root), expected)

    def test_conflicting_copy_is_rejected(self):
        self.run_folder("a_original")
        self.run_folder("z_conflict", data_suffix=b"changed")
        with self.assertRaisesRegex(ValueError, "verschillende checkpointbytes"):
            discover_checkpoints(self.root)

    def test_missing_epoch_and_aliases_do_not_substitute(self):
        run, paths = self.run_folder(epochs=(99,))
        shutil.copyfile(paths[99], run / "last_checkpoint.pt")
        with self.assertRaisesRegex(FileNotFoundError, "100"):
            discover_checkpoints(self.root)

    def test_missing_or_corrupt_sidecar_rejected(self):
        _, paths = self.run_folder()
        marker = paths[100].with_suffix(".pt.sha256")
        marker.unlink()
        with self.assertRaises(FileNotFoundError):
            discover_checkpoints(self.root)
        marker.write_text("f" * 64, encoding="ascii")
        with self.assertRaisesRegex(ValueError, "checksum"):
            discover_checkpoints(self.root)

    def test_progress_digest_mismatch_rejected(self):
        run, _ = self.run_folder()
        progress = json.loads((run / "progress.json").read_text())
        progress["checkpoint_sha256"] = "0" * 64
        dump(run / "progress.json", progress)
        with self.assertRaisesRegex(ValueError, "Progress-SHA256"):
            discover_checkpoints(self.root)

    def test_metadata_unreadable_or_contradictory_rejected(self):
        run, _ = self.run_folder()
        (run / "progress.json").write_text("{broken", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "bronmetadata"):
            discover_checkpoints(self.root)
        (run / "progress.json").unlink()
        dump(run / "progress.json", {"training_id": "other", "experiment_id": EXPERIMENT_ID})
        with self.assertRaisesRegex(ValueError, "Ambigue bronrun"):
            discover_checkpoints(self.root)

    def test_duplicate_json_keys_rejected(self):
        run, _ = self.run_folder()
        (run / "run_report.json").write_text('{"training_id":"a","training_id":"b"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Dubbele JSON-key"):
            discover_checkpoints(self.root)

    def test_checkpoint_symlink_rejected_and_linked_runs_not_followed(self):
        run, paths = self.run_folder()
        external = self.root / "external.pt"
        paths[100].rename(external)
        try:
            paths[100].symlink_to(external)
        except OSError as exc:
            self.skipTest(f"Symlinks niet beschikbaar: {exc}")
        with self.assertRaisesRegex(ValueError, "symlink"):
            discover_checkpoints(self.root)
        paths[100].unlink()
        external.rename(paths[100])
        link = self.root / "linked_root"
        link.mkdir()
        (link / "linked_run").symlink_to(run, target_is_directory=True)
        with self.assertRaises(FileNotFoundError):
            discover_checkpoints(link)
        with self.assertRaisesRegex(ValueError, "symlink"):
            discover_checkpoints(link / "linked_run")

    def test_invalid_epoch_requests_rejected(self):
        for epochs in [(), (100, 100), (True,), (0,), (101,), (100.0,)]:
            with self.subTest(epochs=epochs), self.assertRaises(ValueError):
                discover_checkpoints(self.root, epochs=epochs)


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch vereist voor echte weights_only-checkpointtests")
class LoadedCheckpointTests(unittest.TestCase):
    def setUp(self):
        import torch
        from mxpilot import artifacts
        self.torch = torch
        self.artifacts = artifacts
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "source_run"
        self.path = self.run / "checkpoints" / "epoch_00100.pt"
        self.reference = PACKAGE / "reference"
        read = lambda name: json.loads((self.reference / name).read_text(encoding="utf-8"))
        with (self.reference / "metrics.csv").open(newline="", encoding="utf-8") as handle:
            reference_metrics = list(csv.DictReader(handle))
        metrics = [{"epoch": 100, "split": "val", "precision": r["precision"],
                    "loss": float(r["loss"]), "loss_kind": r["loss_kind"],
                    "accuracy_pct": float(r["accuracy_pct"]), "num_examples": int(r["num_examples"])}
                   for r in reference_metrics if r["epoch"] == "100" and r["split"] == "val"
                   and r["precision"] in MX_PRECISIONS]
        self.state = {"schema": artifacts.SCHEMA, "epoch": 100, "training_id": DEFAULT_TRAINING_ID,
                      "config": read("config_train100.json"), "code_hashes": read("code_hashes.json"),
                      "dataset_index_digest": read("dataset_manifest.json")["index_digest"],
                      "calibration_manifest_digest": read("source_run.json")["calibration_manifest_digest"],
                      "model": {"example.weight": torch.tensor([1.0, -2.0]),
                                "example.num_batches_tracked": torch.tensor(5)},
                      "metrics": metrics, "runtime": {"device_type": "cuda", "gpu_name": "historical GPU"}}
        dump(self.run / "run_report.json", {"training_id": DEFAULT_TRAINING_ID,
             "experiment_id": EXPERIMENT_ID, "last_completed_epoch": 100})

    def save(self):
        self.artifacts.save_checkpoint(self.path, self.state)

    def load(self):
        return load_verified_checkpoint(self.path, 100, self.reference)

    def test_final_epoch100_checkpoint_loaded_once_read_only_without_current_runtime_match(self):
        self.save()
        before = snapshot(self.run)
        with patch.object(self.torch, "load", wraps=self.torch.load) as loader:
            loaded = self.load()
        self.assertEqual(loader.call_count, 1)
        self.assertTrue(loader.call_args.kwargs["weights_only"])
        self.assertEqual(loader.call_args.kwargs["map_location"], "cpu")
        self.assertEqual(loaded["epoch"], 100)
        self.assertEqual(loaded["runtime"], self.state["runtime"])
        self.assertTrue(self.torch.equal(loaded["model"]["example.weight"], self.state["model"]["example.weight"]))
        self.assertEqual(snapshot(self.run), before)

    def test_wrong_epoch_training_config_code_or_digests_rejected(self):
        mutations = [
            ("epoch", lambda s: s.update(epoch=99)),
            ("training", lambda s: s.update(training_id="other")),
            ("config", lambda s: s["config"].update(learning_rate=0.01)),
            ("code", lambda s: s["code_hashes"].update({"mxpilot/model.py": "f" * 64})),
            ("dataset", lambda s: s.update(dataset_index_digest="f" * 64)),
            ("calibration", lambda s: s.update(calibration_manifest_digest="f" * 64)),
        ]
        original = copy.deepcopy(self.state)
        for name, change in mutations:
            with self.subTest(name=name):
                self.state = copy.deepcopy(original)
                change(self.state)
                self.save()
                with self.assertRaises(ValueError):
                    self.load()
                self.path.unlink()
                self.path.with_suffix(".pt.sha256").unlink()

    def test_nonfinite_model_rejected(self):
        self.state["model"]["example.weight"][0] = float("nan")
        self.save()
        with self.assertRaisesRegex(ValueError, "Niet-eindige modeltensor"):
            self.load()

    def test_direct_load_also_checks_progress_digest(self):
        self.save()
        dump(self.run / "progress.json", {"schema": PROGRESS_SCHEMA,
             "training_id": DEFAULT_TRAINING_ID, "experiment_id": EXPERIMENT_ID,
             "epoch": 100, "checkpoint": "checkpoints/epoch_00100.pt", "checkpoint_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "Progress-SHA256"):
            self.load()

    def test_invalid_or_mismatched_anchors_rejected(self):
        mutations = [
            lambda rows: rows.append(copy.deepcopy(rows[0])),
            lambda rows: rows.pop(),
            lambda rows: rows[0].update(num_examples=9999),
            lambda rows: rows[0].update(loss_kind="soft_ce"),
            lambda rows: rows[0].update(loss=float("inf")),
            lambda rows: rows[0].update(accuracy_pct=101),
            lambda rows: rows[0].update(accuracy_pct=56.625),
            lambda rows: rows[0].update(accuracy_pct=rows[0]["accuracy_pct"] + 0.01),
            lambda rows: rows[0].update(loss=rows[0]["loss"] + 0.01),
        ]
        original = copy.deepcopy(self.state)
        for number, change in enumerate(mutations):
            with self.subTest(case=number):
                self.state = copy.deepcopy(original)
                change(self.state["metrics"])
                self.save()
                with self.assertRaises(ValueError):
                    self.load()
                self.path.unlink()
                self.path.with_suffix(".pt.sha256").unlink()

    def test_old_schema_and_checksum_fail_in_inherited_loader(self):
        self.state["schema"] = "old-pilot-schema"
        self.save()
        with self.assertRaisesRegex(ValueError, "geen checkpoint"):
            self.load()
        self.path.write_bytes(self.path.read_bytes() + b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.load()

    def test_last_alias_rejected_before_torch_load(self):
        self.save()
        alias = self.run / "last_checkpoint.pt"
        shutil.copyfile(self.path, alias)
        with patch.object(self.torch, "load") as loader, self.assertRaisesRegex(ValueError, "geen best/last"):
            load_verified_checkpoint(alias, 100, self.reference)
        loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
