"""Verified Mammoth task labels over the existing native Tiny ImageNet JPEGs.

No images are copied or rewritten.  Class filtering happens before a loader
can read images.  Training and FP32 calibration use only the current task;
validation uses only tasks seen so far.  Labels remain global (0..199), so
the original 200-output network and unmasked Class-IL evaluation are retained.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from . import data


DEFAULT_ORDER_PATH = Path(__file__).resolve().parents[1] / "class_order" / "tinyimagenet_class_order.json"
ORDER_SHA256 = "1e409a5f1b31a6ed24cdad9dcb88d6b5d692b3b88ad30527689cbe5c9bb305e7"
N_TASKS = 10
CLASSES_PER_TASK = 20
N_CLASSES = N_TASKS * CLASSES_PER_TASK


def _digest_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_order(order_path=DEFAULT_ORDER_PATH) -> tuple[dict, str]:
    """Load only the independently verified, immutable 200-class order export."""
    path = Path(order_path).expanduser().resolve()
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != ORDER_SHA256:
        raise data.DatasetError(
            "Class-order bestand wijkt af van de gecontroleerde Mammoth-export "
            f"(verwacht {ORDER_SHA256}; gevonden {sha})."
        )
    payload = json.loads(raw)
    classes = payload["class_order_wnids"]
    if len(classes) != N_CLASSES or len(set(classes)) != N_CLASSES:
        raise data.DatasetError("De gecontroleerde volgorde bevat niet precies 200 unieke klassen.")
    if not payload.get("mapping_verified_for_official_mirror"):
        raise data.DatasetError("De klassenmapping is niet als gecontroleerd gemarkeerd.")
    return payload, sha


def _manifest_from_bases(train, val, strict: bool) -> dict:
    """Same canonical index digest as data._dataset_manifest, without rescanning."""
    if train.classes != val.classes or train.root != val.root:
        raise data.DatasetError("Trainings- en validatie-index horen niet bij dezelfde dataset.")
    digest = hashlib.sha256()
    digest.update(json.dumps(train.classes, separators=(",", ":")).encode("utf-8") + b"\n")
    counts = {"classes": len(train.classes), "train": len(train), "val": len(val), "per_class": {}}
    for split, dataset in (("train", train), ("val", val)):
        frequency = Counter(dataset.targets)
        counts["per_class"][split] = {name: frequency[index] for index, name in enumerate(dataset.classes)}
        for path, label in dataset.samples:
            digest.update(f"{split}\t{path.relative_to(train.root).as_posix()}\t{label}\n".encode("utf-8"))
    return {
        "root": str(train.root),
        "source_url": data.SOURCE_URL,
        "classes": list(train.classes),
        "class_to_idx": dict(train.class_to_idx),
        "class_order": "wnids.txt file order",
        "counts": counts,
        "image_size": list(data.IMAGE_SIZE),
        "evaluation_split": "labelled validation set",
        "index_digest": digest.hexdigest(),
        "index_digest_algorithm": "sha256",
        "index_digest_scope": "ordered classes and indexed relative image paths with numeric labels; not image bytes",
        "strict_counts_verified": bool(strict),
        "publisher_checksum_verified": False,
    }


@dataclass
class BaseDatasets:
    train_aug: Any
    train_plain: Any
    val: Any
    manifest: dict


def make_base_datasets(data_root, strict=True) -> BaseDatasets:
    """Index all JPEG paths once; image access is still deferred to task subsets."""
    train_aug = data.TinyImageNet(data_root, "train", augment=True, strict=strict)
    # Share immutable path/label lists, but never the lazy transform object.
    train_plain = copy.copy(train_aug)
    train_plain.augment = False
    train_plain._transform = None
    val = data.TinyImageNet(data_root, "val", augment=False, strict=strict)
    return BaseDatasets(train_aug, train_plain, val, _manifest_from_bases(train_plain, val, strict))


class MammothSubset:
    """Picklable Windows-compatible subset returning verified global labels."""

    def __init__(self, dataset, indices, classes, included_class_ids):
        self.dataset = dataset
        self.indices = [int(index) for index in indices]
        self.root = dataset.root
        self.split = dataset.split
        self.augment = dataset.augment
        self.classes = list(classes)
        self.class_to_idx = {name: index for index, name in enumerate(classes)}
        self.included_class_ids = tuple(included_class_ids)
        self.original_to_mammoth = tuple(self.class_to_idx[name] for name in dataset.classes)
        self.samples = [
            (dataset.samples[index][0], self.original_to_mammoth[dataset.targets[index]])
            for index in self.indices
        ]
        self.targets = [label for _, label in self.samples]
        if len(set(self.indices)) != len(self.indices):
            raise data.DatasetError("Dubbele beelden in de taakselectie.")
        if not set(self.targets).issubset(self.included_class_ids):
            raise data.DatasetError("Taakselectie bevat labels buiten de toegestane klassen.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, old_target = self.dataset[self.indices[index]]
        target = self.original_to_mammoth[old_target]
        if target != self.targets[index]:
            raise data.DatasetError("De bronlabels zijn gewijzigd sinds de taakselectie.")
        return image, target


def _subset_index_digest(dataset) -> str:
    digest = hashlib.sha256()
    for path, target in dataset.samples:
        digest.update(f"{dataset.split}\t{path.relative_to(dataset.root).as_posix()}\t{target}\n".encode())
    return digest.hexdigest()


@dataclass
class TaskData:
    task_id: int
    class_ids: tuple[int, ...]
    seen_class_ids: tuple[int, ...]
    train: MammothSubset
    val: MammothSubset
    calibration: MammothSubset
    manifest: dict
    calibration_manifest: dict


def build_task_data(
    data_root,
    task_id,
    order_path=DEFAULT_ORDER_PATH,
    calibration_seed=20261009,
    per_class=50,
    base_datasets=None,
    strict=True,
) -> TaskData:
    """Build the exact current train/calibration and seen-task validation sets.

    ``strict=False`` is only for compact fixtures in the regression tests.
    Production callers leave it enabled, which requires the full native data
    counts and exactly 50 FP32-calibration images per current class.
    """
    if type(task_id) is not int or not 1 <= task_id <= N_TASKS:
        raise ValueError("task_id moet een geheel getal van 1 tot en met 10 zijn.")
    if type(calibration_seed) is not int or not 0 <= calibration_seed < 2**63:
        raise ValueError("Ongeldige kalibratieseed.")
    if type(per_class) is not int or per_class < 1:
        raise ValueError("per_class moet een positief geheel getal zijn.")
    if strict and per_class != 50:
        raise ValueError("Deze proef vereist 50 FP32-kalibratiebeelden per huidige klasse.")
    order, order_sha = load_order(order_path)
    classes = order["class_order_wnids"]
    bases = base_datasets or make_base_datasets(data_root, strict=strict)
    if not isinstance(bases, BaseDatasets):
        # A plain three-dataset tuple is convenient for independent callers.
        train_aug, train_plain, val_plain = bases
        bases = BaseDatasets(train_aug, train_plain, val_plain,
                            _manifest_from_bases(train_plain, val_plain, strict=False))
    if bases.train_aug.root != data._resolve_root(data_root):
        raise data.DatasetError("De gecachte dataset hoort niet bij het gevraagde data-root.")
    if strict and not bases.manifest["strict_counts_verified"]:
        raise data.DatasetError("Productietraining vereist een strikt gecontroleerde volledige dataset.")
    if set(bases.train_aug.classes) != set(classes):
        raise data.DatasetError("wnids.txt bevat andere klassen dan de gecontroleerde Mammoth-volgorde.")
    if (bases.train_aug.classes != bases.train_plain.classes
            or bases.train_plain.classes != bases.val.classes
            or bases.train_aug.samples != bases.train_plain.samples
            or not bases.train_aug.augment or bases.train_plain.augment or bases.val.augment):
        raise data.DatasetError("Ongeldige gecachte train-/kalibratie-/validatiebasis.")
    mammoth_by_wnid = {name: index for index, name in enumerate(classes)}
    old_to_new = [mammoth_by_wnid[name] for name in bases.train_plain.classes]
    current_ids = tuple(range((task_id - 1) * CLASSES_PER_TASK, task_id * CLASSES_PER_TASK))
    seen_ids = tuple(range(task_id * CLASSES_PER_TASK))
    current_set, seen_set = set(current_ids), set(seen_ids)
    train_indices = [i for i, label in enumerate(bases.train_aug.targets) if old_to_new[label] in current_set]
    val_indices = [i for i, label in enumerate(bases.val.targets) if old_to_new[label] in seen_set]
    train = MammothSubset(bases.train_aug, train_indices, classes, current_ids)
    val = MammothSubset(bases.val, val_indices, classes, seen_ids)
    groups = {label: [] for label in current_ids}
    for index in train_indices:
        groups[old_to_new[bases.train_plain.targets[index]]].append(index)
    rng = random.Random(calibration_seed)
    cal_indices = []
    for label in current_ids:
        if len(groups[label]) < per_class:
            raise data.DatasetError(f"Onvoldoende huidige trainingsbeelden voor kalibratie van klasse {label}.")
        cal_indices.extend(rng.sample(groups[label], per_class))
    rng.shuffle(cal_indices)
    calibration = MammothSubset(bases.train_plain, cal_indices, classes, current_ids)
    counts_train, counts_val = Counter(train.targets), Counter(val.targets)
    if strict and (any(counts_train[x] != 500 for x in current_ids)
                   or any(counts_val[x] != 50 for x in seen_ids)
                   or len(train) != 10000 or len(val) != task_id * 1000
                   or len(calibration) != 1000):
        raise data.DatasetError("Taak bevat niet exact 10.000 train / 1.000 kalibratie / 1.000-per-geziene-taak validatiebeelden.")
    if not set(cal_indices).issubset(train_indices):
        raise data.DatasetError("Kalibratie bevat beelden buiten de huidige trainingsselectie.")
    if {path for path, _ in train.samples}.intersection(path for path, _ in val.samples):
        raise data.DatasetError("Trainings- en validatiepaden overlappen.")
    records = [
        {
            "order": position,
            "train_index": index,
            "relative_path": bases.train_plain.samples[index][0].relative_to(calibration.root).as_posix(),
            "class_id": old_to_new[bases.train_plain.targets[index]],
            "original_class_id": bases.train_plain.targets[index],
            "wnid": bases.train_plain.classes[bases.train_plain.targets[index]],
        }
        for position, index in enumerate(cal_indices)
    ]
    selection_payload = {"classes": classes, "task_id": task_id, "selection": records}
    selection_sha = _digest_json(selection_payload)
    calibration_manifest = {
        "root": str(calibration.root), "split": "train", "augment": False,
        "task_id": task_id, "per_class": per_class, "seed": calibration_seed,
        "num_examples": len(calibration), "num_classes": len(current_ids),
        "classes": [classes[x] for x in current_ids],
        "global_class_ids": list(current_ids),
        "class_to_idx": {classes[x]: x for x in current_ids},
        "counts_per_class": {classes[x]: per_class for x in current_ids},
        "indices": cal_indices, "selection": records,
        "selection_digest": selection_sha, "selection_digest_algorithm": "sha256",
        "selection_digest_scope": "global class order, task ID, ordered native train index/path/global+original label records; not image bytes",
        "batch_order": "fixed selection order; shuffle=False; persistent_workers=False",
        "selection_algorithm": "random.Random(seed).sample per current global class, then shuffle the selected indices",
        "only_current_task": True, "previous_task_images": 0,
        "future_task_images": 0, "validation_images": 0,
        "class_order_sha256": order_sha,
    }
    native_manifest = dict(bases.manifest)
    stable_native_manifest = {key: value for key, value in native_manifest.items() if key != "root"}
    manifest = {
        "task_id": task_id, "class_ids": list(current_ids), "seen_class_ids": list(seen_ids),
        "current_wnids": [classes[x] for x in current_ids],
        "seen_wnids": [classes[x] for x in seen_ids],
        "num_train": len(train), "num_val": len(val), "num_calibration": len(calibration),
        "train_class_counts": {str(x): counts_train[x] for x in current_ids},
        "val_class_counts": {str(x): counts_val[x] for x in seen_ids},
        "train_split": "train", "validation_split": "labelled validation set",
        "train_current_task_only": True, "validation_seen_tasks_only": True,
        "calibration_current_task_only": True, "calibration_augment": False,
        "target_labels": "global verified Mammoth labels 0..199",
        "classifier_output_count": 200, "logit_masking": False,
        "class_order_sha256": order_sha,
        "dataset_manifest": native_manifest,
        "dataset_index_digest": native_manifest["index_digest"],
        "dataset_manifest_sha": _digest_json(stable_native_manifest),
        "dataset_digest_scope": "root-independent full native dataset class/path/label/count metadata; not image bytes",
        "train_index_digest": _subset_index_digest(train),
        "val_index_digest": _subset_index_digest(val),
        "calibration_selection_digest": selection_sha,
        "strict_counts_verified": bool(strict),
    }
    return TaskData(task_id, current_ids, seen_ids, train, val, calibration, manifest, calibration_manifest)


def make_task_loaders(
    task_data, batch_size=32, workers=2, global_epoch=1, seed=20261009, pin_memory=False,
):
    """Create new nonpersistent loaders at each reproducible epoch boundary.

    As in the preceding offline runner, CPU augmentation RNGs are seeded by
    seed + global_epoch.  CUDA RNG is deliberately not reseeded.  Distinct task
    epochs therefore cannot accidentally repeat an identical shuffle seed.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size moet positief zijn.")
    if type(workers) is not int or workers < 0:
        raise ValueError("workers moet niet-negatief zijn.")
    if type(global_epoch) is not int or global_epoch < 1:
        raise ValueError("global_epoch begint bij 1.")
    if type(seed) is not int or not 0 <= seed + global_epoch < 2**63:
        raise ValueError("seed + global_epoch buiten bereik.")
    epoch_seed = seed + global_epoch
    random.seed(epoch_seed)
    np.random.seed(epoch_seed % 2**32)
    torch.random.default_generator.manual_seed(epoch_seed)
    common = dict(batch_size=batch_size, num_workers=workers, pin_memory=bool(pin_memory),
                  drop_last=False, persistent_workers=False, worker_init_fn=data._seed_worker)
    train_loader = DataLoader(task_data.train, shuffle=True,
                              generator=torch.Generator().manual_seed(epoch_seed), **common)
    val_loader = DataLoader(task_data.val, shuffle=False,
                            generator=torch.Generator().manual_seed(epoch_seed), **common)
    return train_loader, val_loader


def make_calibration_loader(task_data, batch_size=32, workers=2, pin_memory=False):
    """Fresh fixed-order FP32 loader; call inside full_eval's RNG guard."""
    import torch
    from torch.utils.data import DataLoader

    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size moet positief zijn.")
    if type(workers) is not int or workers < 0:
        raise ValueError("workers moet niet-negatief zijn.")
    return DataLoader(task_data.calibration, batch_size=batch_size, shuffle=False,
                      num_workers=workers, pin_memory=bool(pin_memory), drop_last=False,
                      persistent_workers=False, worker_init_fn=data._seed_worker,
                      generator=torch.Generator().manual_seed(task_data.calibration_manifest["seed"]))
