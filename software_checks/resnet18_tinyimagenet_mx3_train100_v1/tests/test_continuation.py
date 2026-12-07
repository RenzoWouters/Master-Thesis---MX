"""Continuation tests using small metadata fixtures, never training data.

File fixtures are arbitrary bytes plus checksums: progress discovery must not
unpickle them. The real artifact loader owns checkpoint schema/deserialization.
History fixtures describe production coverage without allocating image tensors.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from mxpilot import continuation as c


PACKAGE = Path(__file__).resolve().parents[1]
EXPERIMENT = "resnet18_tinyimagenet_mx3_scale64_train100_v1"


def fixture_state(epoch=5):
    config = json.loads((PACKAGE / "config_train100.json").read_text(encoding="utf-8"))
    hashes = {"run_train.py": "a" * 64, "mxpilot/continuation.py": "b" * 64}
    runtime = {"workers": 0, "device_type": "cpu", "cpu_threads": 2,
               "torch": "fixture-torch", "torchvision": "fixture-torchvision",
               "cuda_runtime": None, "gpu_name": None}
    state = {
        "epoch": epoch, "training_id": "training-A", "run_id": "segment-B",
        "config": copy.deepcopy(config), "code_hashes": dict(hashes), "runtime": dict(runtime),
        "dataset_index_digest": "e" * 64, "model": {"fixture.weight": [0.125]},
        "optimizer": {"state": {}, "param_groups": [{"lr": 0.03}]},
        "rng": {"python": (3, (), None), "numpy": {"keys": [1]},
                "torch_cpu": b"metadata-placeholder", "torch_cuda": []},
        "epochs": [], "metrics": [], "epoch_checks": [], "optimizer_steps_total": 3125 * epoch,
        "calibration_manifest_digest": "c" * 64,
        "fp32_eval_state": {
            "policy": config["fp32_eval_policy"], "calibration_manifest_digest": "c" * 64,
            "bn_state": {f"bn.banks.E4M3.{field}": [1]
                         for field in ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")},
        },
        "fp32_evaluation_audits": [],
    }
    kinds = {"E4M3": "ce", "E2M3": "soft_ce_teacher_E4M3", "E2M1": "soft_ce_teacher_E2M3"}
    for number in range(1, epoch + 1):
        state["epochs"].append({"epoch": number, "lr": 0.03,
                                "train_seconds": 1., "val_seconds": 1., "epoch_seconds": 2.})
        state["epoch_checks"].append({"epoch": number, "optimizer_steps": 3125,
                                      "min_gradient_l2_norm": 1., "max_gradient_l2_norm": 2.})
        for split, modes, count in (("train", c.TRAIN_PRECISIONS, 100000), ("val", c.EVAL_PRECISIONS, 10000)):
            for mode in modes:
                state["metrics"].append({"epoch": number, "split": split, "precision": mode,
                                         "num_examples": count, "loss": 2., "accuracy_pct": 10.,
                                         "loss_kind": kinds[mode] if split == "train" else "ce"})
        state["fp32_evaluation_audits"].append({
            "epoch": number, "training_model_state_unchanged": True,
            "training_gradients_unchanged": True, "training_mode_restored": True,
            "loader_generators_restored": True, "rng_restored": True,
            "calibration_factory_inside_rng_guard": True, "gradient_updates": 0,
            "fp32_bn_loaded_into_training_model": False, "fp32_bn_state_digest": "d" * 64,
        })
    return state, config, hashes, runtime


class BlockTests(unittest.TestCase):
    def test_partial_epoch_boundary_and_100_epoch_cap(self):
        for completed, expected in ((0, 5), (1, 6), (5, 10), (95, 100), (98, 100), (99, 100)):
            with self.subTest(completed=completed):
                self.assertEqual(c.block_end(completed), expected)
        self.assertEqual(c.block_end(10, epochs_per_run=8, total_epochs=12), 12)

    def test_completed_training_and_invalid_integers_are_rejected(self):
        for value in (100, 101, -1, True, False, 1.0, "1", None):
            with self.subTest(completed=value), self.assertRaises(ValueError):
                c.block_end(value)
        for name in ("epochs_per_run", "total_epochs"):
            for value in (0, -1, True, 5.0, "5", None):
                with self.subTest(field=name, value=value), self.assertRaises(ValueError):
                    c.block_end(0, **{name: value})


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def checkpoint(self, folder, epoch, payload=None):
        run = self.root / folder
        path = run / "checkpoints" / f"epoch_{epoch:05d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        value = payload if payload is not None else f"synthetic-checkpoint-{epoch}".encode()
        path.write_bytes(value)
        path.with_suffix(".pt.sha256").write_text(hashlib.sha256(value).hexdigest() + "\n", encoding="ascii")
        return run, path

    def publish(self, folder, epoch, lineage="training-A", payload=None):
        run, path = self.checkpoint(folder, epoch, payload)
        c.write_progress(run, path, lineage, epoch, EXPERIMENT)
        return run, path

    def test_progress_uses_relative_path_and_preserves_checkpoint_files(self):
        run, path = self.checkpoint("segment-1", 5)
        marker = path.with_suffix(".pt.sha256")
        before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (path, marker)}
        value = c.write_progress(run, path, "training-A", 5, EXPERIMENT)
        self.assertEqual(value["checkpoint"], "checkpoints/epoch_00005.pt")
        self.assertEqual(value["checkpoint_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(json.loads((run / "progress.json").read_text()), value)
        self.assertEqual(c.find_latest_checkpoint(self.root, EXPERIMENT), path.resolve())
        for p, expected in before.items():
            self.assertEqual((p.read_bytes(), p.stat().st_mtime_ns), expected)

    def test_latest_uses_epoch_in_one_lineage_not_folder_order(self):
        old_run, _ = self.publish("zzz-older-epoch", 5)
        old_files = {p: p.read_bytes() for p in old_run.rglob("*") if p.is_file()}
        _, target = self.publish("aaa-newer-epoch", 10)
        self.publish("middle", 7)
        self.assertEqual(c.find_latest_checkpoint(self.root, EXPERIMENT), target.resolve())
        for path, content in old_files.items():
            self.assertEqual(path.read_bytes(), content)

    def test_identical_highest_epoch_copies_are_allowed(self):
        self.publish("first", 5)
        self.publish("copy-a", 10, payload=b"identical-checkpoint")
        _, latest = self.publish("copy-z", 10, payload=b"identical-checkpoint")
        self.assertEqual(c.find_latest_checkpoint(self.root, EXPERIMENT), latest.resolve())

    def test_different_highest_epoch_bytes_are_ambiguous(self):
        self.publish("copy-a", 10, payload=b"first-checkpoint")
        self.publish("copy-b", 10, payload=b"different-checkpoint")
        with self.assertRaisesRegex(ValueError, "Ambigue"):
            c.find_latest_checkpoint(self.root, EXPERIMENT)

    def test_independent_training_ids_require_an_explicit_choice(self):
        self.publish("first", 5, lineage="training-A")
        self.publish("second", 10, lineage="training-B")
        with self.assertRaisesRegex(ValueError, "Meerdere onafhankelijke"):
            c.find_latest_checkpoint(self.root, EXPERIMENT)

    def test_missing_progress_is_not_an_inferred_completed_run(self):
        self.checkpoint("not-yet-published", 5)
        with self.assertRaises(FileNotFoundError):
            c.find_latest_checkpoint(self.root, EXPERIMENT)

    def test_corrupt_older_progress_is_never_silently_skipped(self):
        run, _ = self.publish("older", 5)
        self.publish("newer", 10)
        progress = run / "progress.json"
        original = json.loads(progress.read_text())
        mutations = {
            "wrong experiment": lambda d: d.update(experiment_id="old-pilot5"),
            "wrong schema": lambda d: d.update(schema="old-pilot5-schema"),
            "float epoch": lambda d: d.update(epoch=5.0),
            "bool epoch": lambda d: d.update(epoch=True),
            "epoch beyond100": lambda d: d.update(epoch=101),
            "empty lineage": lambda d: d.update(training_id=""),
            "wrong checksum": lambda d: d.update(checkpoint_sha256="0" * 64),
            "escaping path": lambda d: d.update(checkpoint="../newer/checkpoints/epoch_00010.pt"),
            "absolute path": lambda d: d.update(checkpoint="/tmp/checkpoint.pt"),
            "Windows absolute path": lambda d: d.update(checkpoint="C:\\outside\\checkpoint.pt"),
            "missing field": lambda d: d.pop("checkpoint_sha256"),
        }
        for name, mutate in mutations.items():
            with self.subTest(case=name):
                changed = copy.deepcopy(original)
                mutate(changed)
                progress.write_text(json.dumps(changed), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "zichtbare voortgang"):
                    c.find_latest_checkpoint(self.root, EXPERIMENT)
        for text in ("{broken json", '{"epoch":5,"epoch":10}'):
            progress.write_text(text, encoding="utf-8")
            with self.assertRaises(ValueError):
                c.find_latest_checkpoint(self.root, EXPERIMENT)

    def test_corrupt_or_missing_checkpoint_is_not_replaced_by_older_candidate(self):
        self.publish("older", 5)
        run, path = self.publish("newer", 10)
        original = path.read_bytes()
        path.write_bytes(original + b"corruption")
        with self.assertRaisesRegex(ValueError, "checksum"):
            c.find_latest_checkpoint(self.root, EXPERIMENT)
        path.write_bytes(original)
        path.with_suffix(".pt.sha256").unlink()
        with self.assertRaisesRegex(ValueError, "sha256"):
            c.find_latest_checkpoint(self.root, EXPERIMENT)

    def test_failed_publication_preserves_previous_progress(self):
        run, _ = self.publish("segment", 5)
        previous = (run / "progress.json").read_bytes()
        _, next_path = self.checkpoint("segment", 6)
        marker = next_path.with_suffix(".pt.sha256")
        marker.unlink()
        with self.assertRaises(FileNotFoundError):
            c.write_progress(run, next_path, "training-A", 6, EXPERIMENT)
        self.assertEqual((run / "progress.json").read_bytes(), previous)
        marker.write_text("0" * 64 + "\n", encoding="ascii")
        with self.assertRaises(ValueError):
            c.write_progress(run, next_path, "training-A", 6, EXPERIMENT)
        self.assertEqual((run / "progress.json").read_bytes(), previous)
        marker.write_text(hashlib.sha256(next_path.read_bytes()).hexdigest() + "\n", encoding="ascii")
        with mock.patch.object(c.os, "replace", side_effect=OSError("synthetic interrupted publication")):
            with self.assertRaises(OSError):
                c.write_progress(run, next_path, "training-A", 6, EXPERIMENT)
        self.assertEqual((run / "progress.json").read_bytes(), previous)
        self.assertFalse(list(run.glob("progress-*.tmp")))

    def test_publication_cannot_move_backwards_or_change_lineage(self):
        run, _ = self.publish("segment", 5)
        _, older = self.checkpoint("segment", 4)
        with self.assertRaisesRegex(ValueError, "teruggaan"):
            c.write_progress(run, older, "training-A", 4, EXPERIMENT)
        _, newer = self.checkpoint("segment", 6)
        with self.assertRaisesRegex(ValueError, "training_id"):
            c.write_progress(run, newer, "training-B", 6, EXPERIMENT)
        _, outside = self.checkpoint("other-segment", 6)
        with self.assertRaisesRegex(ValueError, "binnen de runmap"):
            c.write_progress(run, outside, "training-A", 6, EXPERIMENT)


class ResumeValidationTests(unittest.TestCase):
    def validate(self, state, config, hashes, runtime):
        return c.validate_resume(state, config, hashes, runtime, "e" * 64)

    def test_full_histories_1_5_and_99_are_valid_and_read_only(self):
        for epoch in (1, 5, 99):
            with self.subTest(epoch=epoch):
                args = fixture_state(epoch)
                before = copy.deepcopy(args)
                self.assertIsNone(self.validate(*args))
                self.assertEqual(args, before)

    def test_checkpoint_epoch_and_missing_state_are_rejected(self):
        for value in (0, 100, -1, True, 5.0):
            with self.subTest(epoch=value):
                args = fixture_state()
                args[0]["epoch"] = value
                with self.assertRaises(ValueError): self.validate(*args)
        for key in ("training_id", "model", "optimizer", "rng", "fp32_eval_state",
                    "fp32_evaluation_audits", "calibration_manifest_digest"):
            with self.subTest(missing=key):
                args = fixture_state()
                args[0].pop(key)
                with self.assertRaises(ValueError): self.validate(*args)

    def test_config_code_runtime_and_dataset_must_match(self):
        args = fixture_state()
        args[0]["config"]["epochs"] = 5
        with self.assertRaises(ValueError): self.validate(*args)
        args = fixture_state()
        args[0]["code_hashes"]["run_train.py"] = "f" * 64
        with self.assertRaises(ValueError): self.validate(*args)
        changes = {"workers": 1, "device_type": "cuda", "cpu_threads": 4,
                   "torch": "other-version", "torchvision": "other-version",
                   "cuda_runtime": "12.8", "gpu_name": "other-gpu"}
        for key, value in changes.items():
            with self.subTest(runtime=key):
                args = fixture_state()
                args[0]["runtime"][key] = value
                with self.assertRaises(ValueError): self.validate(*args)
        args = fixture_state()
        args[0]["runtime"]["unexpected_field"] = True
        with self.assertRaises(ValueError): self.validate(*args)
        args = fixture_state()
        args[0]["dataset_index_digest"] = "f" * 64
        with self.assertRaises(ValueError): self.validate(*args)
        # A first pre-dataset validation is supported; the caller checks again after indexing.
        self.assertIsNone(c.validate_resume(*args))

    def test_missing_duplicate_or_incomplete_metrics_are_rejected(self):
        mutations = {
            "missing": lambda d: d["metrics"].pop(),
            "duplicate": lambda d: d["metrics"].__setitem__(-1, copy.deepcopy(d["metrics"][0])),
            "partial train coverage": lambda d: d["metrics"][0].update(num_examples=99999),
            "partial val coverage": lambda d: d["metrics"][3].update(num_examples=9999),
            "noninteger coverage": lambda d: d["metrics"][0].update(num_examples=100000.0),
            "wrong teacher": lambda d: d["metrics"][2].update(loss_kind="soft_ce_teacher_E4M3"),
            "extra FP32 train route": lambda d: d["metrics"][0].update(precision="FP32"),
            "nonfinite loss": lambda d: d["metrics"][0].update(loss=float("nan")),
            "invalid accuracy": lambda d: d["metrics"][0].update(accuracy_pct=101.),
        }
        for name, mutate in mutations.items():
            with self.subTest(case=name):
                args = fixture_state()
                mutate(args[0])
                with self.assertRaises(ValueError): self.validate(*args)

    def test_epochs_and_optimizer_update_history_are_complete(self):
        mutations = {
            "missing epoch": lambda d: d["epochs"].pop(),
            "duplicate epoch": lambda d: d["epochs"][-1].update(epoch=4),
            "changed learning rate": lambda d: d["epochs"][-1].update(lr=.003),
            "missing checks": lambda d: d["epoch_checks"].pop(),
            "partial updates": lambda d: d["epoch_checks"][-1].update(optimizer_steps=3124),
            "multiple updates per batch": lambda d: d["epoch_checks"][-1].update(optimizer_steps=9375),
            "incorrect total": lambda d: d.update(optimizer_steps_total=1),
        }
        for name, mutate in mutations.items():
            with self.subTest(case=name):
                args = fixture_state()
                mutate(args[0])
                with self.assertRaises(ValueError): self.validate(*args)
        args = fixture_state()
        args[0].pop("optimizer_steps_total")
        self.assertIsNone(self.validate(*args))

    def test_rng_presence_and_CUDA_state_are_required(self):
        for key in ("python", "numpy", "torch_cpu", "torch_cuda"):
            with self.subTest(missing=key):
                args = fixture_state()
                args[0]["rng"].pop(key)
                with self.assertRaises(ValueError): self.validate(*args)
        state, config, hashes, runtime = fixture_state()
        runtime.update(device_type="cuda", cuda_runtime="12.8", gpu_name="fixture GPU")
        state["runtime"] = dict(runtime)
        with self.assertRaisesRegex(ValueError, "CUDA-RNG"):
            self.validate(state, config, hashes, runtime)
        state["rng"]["torch_cuda"] = [b"metadata-placeholder"]
        self.assertIsNone(self.validate(state, config, hashes, runtime))

    def test_FP32_state_and_evaluation_isolation_history_are_required(self):
        mutations = {
            "wrong policy": lambda d: d["fp32_eval_state"].update(policy="old_raw_pilot_policy"),
            "different calibration": lambda d: d["fp32_eval_state"].update(calibration_manifest_digest="f" * 64),
            "incomplete BN bank": lambda d: d["fp32_eval_state"]["bn_state"].pop("bn.banks.E4M3.running_var"),
            "missing audit epoch": lambda d: d["fp32_evaluation_audits"].pop(),
            "model changed": lambda d: d["fp32_evaluation_audits"][0].update(training_model_state_unchanged=False),
            "RNG not restored": lambda d: d["fp32_evaluation_audits"][0].update(rng_restored=False),
            "FP32 weight update": lambda d: d["fp32_evaluation_audits"][0].update(gradient_updates=1),
            "BN leaked to training": lambda d: d["fp32_evaluation_audits"][0].update(fp32_bn_loaded_into_training_model=True),
        }
        for name, mutate in mutations.items():
            with self.subTest(case=name):
                args = fixture_state()
                mutate(args[0])
                with self.assertRaises(ValueError): self.validate(*args)


if __name__ == "__main__":
    unittest.main()
