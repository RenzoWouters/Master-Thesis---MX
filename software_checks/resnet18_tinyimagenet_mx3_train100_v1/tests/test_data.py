"""Small, offline tests for labels, archive safety, integrity and transforms."""

from __future__ import annotations

from contextlib import redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import pickle
import stat
import tempfile
import unittest
from unittest import mock
import zipfile

from PIL import Image

from mxpilot import data


def _fixture(parent: Path) -> Path:
    root = parent / data.DATASET_NAME
    root.mkdir()
    # File order is deliberately not lexical: it is the class-index contract.
    classes = ["n00000002", "n00000001"]
    (root / "wnids.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    for index, name in enumerate(classes):
        images = root / "train" / name / "images"
        images.mkdir(parents=True)
        for number in range(2):
            Image.new("RGB", (64, 64), (index * 100, number * 80, 20)).save(images / f"{name}_{number}.JPEG")
    val = root / "val"
    (val / "images").mkdir(parents=True)
    for index in range(2):
        Image.new("RGB", (64, 64), (index * 90, 10, 30)).save(val / "images" / f"val_{index}.JPEG")
    (val / "val_annotations.txt").write_text(
        "val_1.JPEG\tn00000002\t0\t0\t63\t63\n"
        "val_0.JPEG\tn00000001\t0\t0\t63\t63\n", encoding="utf-8"
    )
    return root


class DatasetIndexTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.root = _fixture(self.parent)

    def test_train_and_val_share_wnids_file_order(self):
        train = data.TinyImageNet(self.root, "train", strict=False)
        val = data.TinyImageNet(self.parent, "val", strict=False)
        self.assertEqual(train.classes, ["n00000002", "n00000001"])
        self.assertEqual(train.class_to_idx, val.class_to_idx)
        self.assertEqual(train.targets, [0, 0, 1, 1])
        self.assertEqual([(path.name, label) for path, label in val.samples], [("val_0.JPEG", 1), ("val_1.JPEG", 0)])
        self.assertFalse(val.augment)

    def test_strict_mode_rejects_fixture_class_count(self):
        with self.assertRaisesRegex(data.DatasetError, "Expected 200 classes"):
            data.TinyImageNet(self.root, "train")

    def test_strict_mode_checks_each_class_not_only_total(self):
        with mock.patch.object(data, "NUM_CLASSES", 2), mock.patch.object(data, "TRAIN_PER_CLASS", 2):
            data.TinyImageNet(self.root, "train")
            source = self.root / "train" / "n00000002" / "images" / "n00000002_0.JPEG"
            source.rename(self.root / "train" / "n00000001" / "images" / source.name)
            with self.assertRaisesRegex(data.DatasetError, "2 train images per class"):
                data.TinyImageNet(self.root, "train")

    def test_duplicate_or_unknown_val_labels_are_rejected(self):
        annotations = self.root / "val" / "val_annotations.txt"
        original = annotations.read_text()
        annotations.write_text(original + original.splitlines()[0] + "\n")
        with self.assertRaisesRegex(data.DatasetError, "Duplicate validation"):
            data.TinyImageNet(self.root, "val", strict=False)
        annotations.write_text(original.replace("n00000002", "n99999999"))
        with self.assertRaisesRegex(data.DatasetError, "Unknown validation class"):
            data.TinyImageNet(self.root, "val", strict=False)

    def test_missing_and_unlabelled_val_images_are_rejected(self):
        annotations = self.root / "val" / "val_annotations.txt"
        original = annotations.read_text()
        annotations.write_text(original.replace("val_0.JPEG", "missing.JPEG"))
        with self.assertRaisesRegex(data.DatasetError, "image is missing"):
            data.TinyImageNet(self.root, "val", strict=False)
        annotations.write_text(original.splitlines()[0] + "\n")
        with self.assertRaisesRegex(data.DatasetError, "without annotations"):
            data.TinyImageNet(self.root, "val", strict=False)

    def test_manifest_digest_is_root_independent_and_label_sensitive(self):
        first = data._dataset_manifest(self.root, strict=False)
        self.assertEqual(first["counts"]["train"], 4)
        self.assertEqual(first["counts"]["val"], 2)
        json.dumps(first)
        relocated = self.parent / "relocated"
        self.root.rename(relocated)
        second = data._dataset_manifest(relocated, strict=False)
        self.assertEqual(first["index_digest"], second["index_digest"])
        (relocated / "wnids.txt").write_text("n00000001\nn00000002\n")
        third = data._dataset_manifest(relocated, strict=False)
        self.assertNotEqual(second["index_digest"], third["index_digest"])

    def test_existing_invalid_data_is_not_repaired_or_downloaded(self):
        before = (self.root / "wnids.txt").read_bytes()
        with mock.patch.object(data.request, "urlopen") as network:
            with self.assertRaises(data.DatasetError):
                data.prepare_dataset(self.parent, download=True)
            network.assert_not_called()
        self.assertEqual((self.root / "wnids.txt").read_bytes(), before)

    def test_worker_initializer_can_be_pickled_for_spawn(self):
        self.assertIs(pickle.loads(pickle.dumps(data._seed_worker)), data._seed_worker)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.archive = self.parent / data.ARCHIVE_NAME
        self.stage = self.parent / "stage"
        self.stage.mkdir()

    def _write(self, entries):
        with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_STORED) as zipped:
            for name, content in entries:
                zipped.writestr(name, content)

    def test_extracts_regular_members_without_changing_archive(self):
        self._write([(data.DATASET_NAME + "/wnids.txt", "n00000001\n")])
        original = self.archive.read_bytes()
        root = data._safe_extract(self.archive, self.stage)
        self.assertEqual((root / "wnids.txt").read_text(), "n00000001\n")
        self.assertEqual(self.archive.read_bytes(), original)

    def test_traversal_absolute_and_windows_paths_are_rejected_before_writes(self):
        names = ["../outside.txt", "/absolute.txt", data.DATASET_NAME + "/../outside.txt", "C:\\outside.txt", data.DATASET_NAME + "/.. /outside.txt"]
        for name in names:
            with self.subTest(name=name):
                self._write([(data.DATASET_NAME + "/safe.txt", "safe"), (name, "unsafe")])
                with self.assertRaisesRegex(data.DatasetError, "Unsafe ZIP member"):
                    data._safe_extract(self.archive, self.stage)
                self.assertEqual(list(self.stage.iterdir()), [])
                self.assertFalse((self.parent / "outside.txt").exists())

    def test_symlink_and_duplicates_are_rejected(self):
        link = zipfile.ZipInfo(data.DATASET_NAME + "/link")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        self._write([(link, "../../outside")])
        with self.assertRaisesRegex(data.DatasetError, "links/devices"):
            data._safe_extract(self.archive, self.stage)
        self._write([(data.DATASET_NAME + "/same", "a"), (data.DATASET_NAME + "/SAME", "b")])
        with self.assertRaisesRegex(data.DatasetError, "Duplicate/case-colliding"):
            data._safe_extract(self.archive, self.stage)

    def test_corrupt_crc_and_nonzip_are_reported(self):
        self._write([(data.DATASET_NAME + "/payload.txt", "unique-payload-123")])
        payload = self.archive.read_bytes().replace(b"unique-payload-123", b"unique-payload-124", 1)
        self.archive.write_bytes(payload)
        with self.assertRaisesRegex(data.DatasetError, "CRC"):
            data._safe_extract(self.archive, self.stage)
        self.archive.write_bytes(b"<html>Not a ZIP</html>")
        other_stage = self.parent / "empty"
        other_stage.mkdir()
        with self.assertRaisesRegex(data.DatasetError, "Cannot safely extract ZIP"):
            data._safe_extract(self.archive, other_stage)

    def test_local_bad_archive_does_not_publish_dataset(self):
        self.archive.write_bytes(b"not a zip")
        with mock.patch.object(data.request, "urlopen") as network:
            with self.assertRaises(data.DatasetError):
                data.prepare_dataset(self.parent, download=False)
            network.assert_not_called()
        self.assertFalse((self.parent / data.DATASET_NAME).exists())
        self.assertEqual(self.archive.read_bytes(), b"not a zip")

    def test_valid_local_archive_is_published_and_reused_without_network(self):
        source_parent = self.parent / "source"
        source_parent.mkdir()
        source = _fixture(source_parent)
        with zipfile.ZipFile(self.archive, "w") as zipped:
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    zipped.write(path, path.relative_to(source_parent).as_posix())
        with mock.patch.object(data, "NUM_CLASSES", 2), mock.patch.object(data, "TRAIN_PER_CLASS", 2), mock.patch.object(data, "VAL_PER_CLASS", 1), mock.patch.object(data.request, "urlopen") as network:
            first = data.prepare_dataset(self.parent)
            second = data.prepare_dataset(self.parent, download=True)
            network.assert_not_called()
        self.assertEqual(first["root"], str(self.parent / data.DATASET_NAME))
        self.assertEqual(first["counts"]["train"], 4)
        self.assertTrue(first["zip_crc_verified_this_call"])
        self.assertFalse(second["zip_crc_verified_this_call"])
        self.assertEqual(first["index_digest"], second["index_digest"])
        self.assertEqual((self.parent / data.DATASET_NAME / "wnids.txt").read_bytes(), (source / "wnids.txt").read_bytes())

    def test_complete_download_publishes_bytes_and_reports_hash(self):
        response = io.BytesIO(b"abc")
        response.status = 200
        response.headers = {"Content-Length": "3"}
        with mock.patch.object(data.request, "urlopen", return_value=response), redirect_stderr(io.StringIO()):
            manifest = data._download_archive(self.archive)
        self.assertEqual(self.archive.read_bytes(), b"abc")
        self.assertEqual(manifest["sha256"], "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        self.assertTrue(manifest["http_length_verified"])
        self.assertFalse(manifest["publisher_checksum_verified"])
        self.assertFalse(self.archive.with_name(self.archive.name + ".part").exists())

    def test_incomplete_download_is_removed_and_never_published(self):
        response = io.BytesIO(b"abc")
        response.status = 200
        response.headers = {"Content-Length": "100"}
        with mock.patch.object(data.request, "urlopen", return_value=response), redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(data.DatasetError, "Incomplete download"):
                data._download_archive(self.archive)
        self.assertFalse(self.archive.exists())
        self.assertFalse(self.archive.with_name(self.archive.name + ".part").exists())

    def test_existing_archive_and_part_are_preserved(self):
        self.archive.write_bytes(b"existing")
        with self.assertRaisesRegex(data.DatasetError, "Refusing to overwrite"):
            data._download_archive(self.archive)
        self.assertEqual(self.archive.read_bytes(), b"existing")
        self.archive.unlink()
        part = self.archive.with_name(self.archive.name + ".part")
        part.write_bytes(b"previous partial")
        with self.assertRaisesRegex(data.DatasetError, "left untouched"):
            data._download_archive(self.archive)
        self.assertEqual(part.read_bytes(), b"previous partial")


_HAS_TORCHVISION = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("torchvision") is not None


@unittest.skipUnless(_HAS_TORCHVISION, "torch and torchvision required for tensor/loader tests")
class TensorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.parent = Path(self.temp.name)
        self.root = _fixture(self.parent)

    def test_validation_is_deterministic_float_rgb_64(self):
        import torch

        dataset = data.TinyImageNet(self.root, "val", strict=False)
        image, label = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 64, 64))
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(label, 1)
        self.assertTrue(torch.equal(image, dataset[0][0]))

    def test_loader_epoch_seed_reproduces_shuffle_and_augmentation(self):
        import torch

        with mock.patch.object(data, "NUM_CLASSES", 2), mock.patch.object(data, "TRAIN_PER_CLASS", 2), mock.patch.object(data, "VAL_PER_CLASS", 1):
            first, val = data.make_loaders(self.parent, batch_size=2, seed=19, epoch=3, device=torch.device("cpu"))
            images_a, labels_a = next(iter(first))
            second, _ = data.make_loaders(self.parent, batch_size=2, seed=19, epoch=3)
            images_b, labels_b = next(iter(second))
            self.assertTrue(torch.equal(images_a, images_b))
            self.assertTrue(torch.equal(labels_a, labels_b))
            self.assertFalse(first.pin_memory)
            self.assertFalse(first.persistent_workers)
            self.assertEqual(val.dataset.targets, [1, 0])


if __name__ == "__main__":
    unittest.main()
