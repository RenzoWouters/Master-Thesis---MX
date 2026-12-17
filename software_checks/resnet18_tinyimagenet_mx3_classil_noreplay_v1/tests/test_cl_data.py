"""Task leakage, global-label mapping and replay-free calibration regressions."""
from __future__ import annotations

import json
from pathlib import Path
import pickle
import random
import tempfile
import unittest

from PIL import Image

from mxpilot import cl_data, data


def fixture(parent):
    root = Path(parent) / "tiny-imagenet-200"
    root.mkdir()
    order, _ = cl_data.load_order()
    # Deliberately different native labels: mapping must use WNIDs, not a
    # numeric identity or the source export's historical old-label column.
    classes = list(reversed(order["class_order_wnids"]))
    (root / "wnids.txt").write_text("\n".join(classes) + "\n")
    val = root / "val" / "images"
    val.mkdir(parents=True)
    annotations = []
    for label, wnid in enumerate(classes):
        train = root / "train" / wnid / "images"
        train.mkdir(parents=True)
        for sample in range(3):
            Image.new("RGB", (64, 64), (label, sample * 50, 20)).save(train / f"{wnid}_{sample}.JPEG")
        filename = f"val_{label:03}.JPEG"
        Image.new("RGB", (64, 64), (label, 25, 30)).save(val / filename)
        annotations.append(f"{filename}\t{wnid}\t0\t0\t63\t63")
    (root / "val" / "val_annotations.txt").write_text("\n".join(annotations) + "\n")
    return root


class TaskSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = fixture(cls.temp.name)
        cls.bases = cl_data.make_base_datasets(cls.root, strict=False)

    def task(self, task_id, **kwargs):
        return cl_data.build_task_data(self.root, task_id, base_datasets=self.bases,
                                       per_class=2, strict=False, **kwargs)

    def test_01_full_partition_no_old_or_future_train_or_calibration(self):
        train_paths = set()
        for task_id in range(1, 11):
            task = self.task(task_id)
            allowed = set(range((task_id - 1) * 20, task_id * 20))
            self.assertEqual(set(task.train.targets), allowed)
            self.assertEqual(set(task.calibration.targets), allowed)
            self.assertEqual(set(task.val.targets), set(range(task_id * 20)))
            self.assertEqual(len(task.train), 60)
            self.assertEqual(len(task.calibration), 40)
            self.assertEqual(len(task.val), task_id * 20)
            current_paths = {path for path, _ in task.train.samples}
            self.assertFalse(train_paths & current_paths)
            train_paths |= current_paths
            self.assertTrue({path for path, _ in task.calibration.samples} <= current_paths)
            self.assertFalse(current_paths & {path for path, _ in task.val.samples})
            self.assertTrue(task.train.augment)
            self.assertFalse(task.val.augment)
            self.assertFalse(task.calibration.augment)
        self.assertEqual(len(train_paths), len(self.bases.train_plain))

    def test_02_global_labels_survive_nonidentity_native_order(self):
        task = self.task(4)
        self.assertEqual(set(task.train.targets), set(range(60, 80)))
        self.assertEqual(task.train.original_to_mammoth, tuple(reversed(range(200))))
        before = self.bases.train_aug._transform
        try:
            self.bases.train_aug._transform = lambda image: image.size
            size, target = task.train[0]
        finally:
            self.bases.train_aug._transform = before
        self.assertEqual(size, (64, 64))
        self.assertEqual(target, task.train.targets[0])
        self.assertGreaterEqual(target, 60)
        self.assertEqual(len(task.train.classes), 200)
        self.assertEqual(task.manifest["classifier_output_count"], 200)
        self.assertFalse(task.manifest["logit_masking"])

    def test_03_fixed_balanced_calibration_and_no_rng_consumption(self):
        random.seed(123)
        before = random.getstate()
        first = self.task(3)
        second = self.task(3)
        self.assertEqual(random.getstate(), before)
        self.assertEqual(first.calibration.indices, second.calibration.indices)
        self.assertEqual(first.calibration_manifest, second.calibration_manifest)
        self.assertEqual(set(first.calibration_manifest["counts_per_class"].values()), {2})
        self.assertEqual(first.calibration_manifest["global_class_ids"], list(range(40, 60)))
        self.assertEqual(len(set(first.calibration.indices)), 40)
        self.assertNotEqual(first.calibration.indices, sorted(first.calibration.indices))
        other_seed = self.task(3, calibration_seed=20261010)
        self.assertNotEqual(first.calibration.indices, other_seed.calibration.indices)

    def test_04_dataset_hash_matches_existing_native_index_contract(self):
        reference = data._dataset_manifest(self.root, strict=False)
        self.assertEqual(self.bases.manifest, reference)
        first, second = self.task(1), self.task(2)
        self.assertEqual(first.manifest["dataset_index_digest"], reference["index_digest"])
        self.assertEqual(first.manifest["dataset_manifest_sha"], second.manifest["dataset_manifest_sha"])
        self.assertNotEqual(first.manifest["train_index_digest"], second.manifest["train_index_digest"])
        self.assertNotEqual(first.manifest["val_index_digest"], second.manifest["val_index_digest"])
        self.assertNotEqual(first.manifest["calibration_selection_digest"], second.manifest["calibration_selection_digest"])
        json.dumps(first.manifest)
        json.dumps(first.calibration_manifest)

    def test_05_wrong_order_and_unsafe_parameters_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            altered = Path(temp) / "order.json"
            altered.write_bytes(cl_data.DEFAULT_ORDER_PATH.read_bytes() + b"\n")
            with self.assertRaisesRegex(data.DatasetError, "wijkt af"):
                self.task(1, order_path=altered)
        for invalid in [0, 11, -1, True, 1.5]:
            with self.assertRaises(ValueError):
                self.task(invalid)
        with self.assertRaisesRegex(data.DatasetError, "strikt gecontroleerde"):
            cl_data.build_task_data(self.root, 1, base_datasets=self.bases)
        with self.assertRaisesRegex(data.DatasetError, "Onvoldoende"):
            cl_data.build_task_data(self.root, 1, base_datasets=self.bases, per_class=4, strict=False)

    def test_06_subsets_can_be_pickled_for_windows_spawn(self):
        task = self.task(1)
        restored = pickle.loads(pickle.dumps(task))
        self.assertEqual(restored.train.indices, task.train.indices)
        self.assertEqual(restored.calibration_manifest, task.calibration_manifest)
        self.assertEqual(restored.val.targets, task.val.targets)

    def test_07_original_dataset_and_shared_native_labels_unchanged(self):
        before = tuple(self.bases.train_plain.targets)
        raw_labels = (self.root / "wnids.txt").read_bytes()
        self.task(10)
        self.assertEqual(before, tuple(self.bases.train_plain.targets))
        self.assertEqual(raw_labels, (self.root / "wnids.txt").read_bytes())
        self.assertTrue(self.bases.train_aug.augment)
        self.assertFalse(self.bases.train_plain.augment)

    def test_08_loaders_repeat_epoch_boundary_and_include_final_partial_batch(self):
        import torch
        task = self.task(2)
        train1, val1 = cl_data.make_task_loaders(task, batch_size=7, workers=0, global_epoch=101)
        first_images, first_targets = next(iter(train1))
        train2, val2 = cl_data.make_task_loaders(task, batch_size=7, workers=0, global_epoch=101)
        repeat_images, repeat_targets = next(iter(train2))
        self.assertTrue(torch.equal(first_images, repeat_images))
        self.assertTrue(torch.equal(first_targets, repeat_targets))
        train3, _ = cl_data.make_task_loaders(task, batch_size=7, workers=0, global_epoch=102)
        _, different_targets = next(iter(train3))
        self.assertFalse(torch.equal(first_targets, different_targets))
        self.assertEqual(len(train1), 9)  # 60/7: partial batch is retained.
        self.assertEqual(sum(len(y) for _, y in val1), 40)
        self.assertFalse(train1.drop_last)
        self.assertFalse(train1.persistent_workers)
        self.assertFalse(val2.persistent_workers)

    def test_09_calibration_loader_factory_keeps_global_rng_and_fixed_order(self):
        import numpy as np
        import torch
        task = self.task(5)
        random.seed(11)
        np.random.seed(11)
        torch.manual_seed(11)
        python_before = random.getstate()
        numpy_before = np.random.get_state()
        torch_before = torch.get_rng_state()
        loader = cl_data.make_calibration_loader(task, batch_size=7, workers=0)
        self.assertEqual(random.getstate(), python_before)
        self.assertTrue(np.array_equal(np.random.get_state()[1], numpy_before[1]))
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_before))
        observed = [int(x) for _, labels in loader for x in labels]
        self.assertEqual(observed, task.calibration.targets)
        self.assertEqual(len(observed), 40)
        self.assertFalse(loader.persistent_workers)
        self.assertFalse(loader.drop_last)


if __name__ == "__main__":
    unittest.main()
