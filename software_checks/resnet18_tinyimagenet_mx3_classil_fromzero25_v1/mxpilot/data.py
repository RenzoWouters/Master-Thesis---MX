"""Native Tiny ImageNet JPEG loading and conservative dataset preparation.

The canonical class order is the order in ``wnids.txt``.  Evaluation uses the
10,000 labelled validation images, not the unlabelled challenge test set.
``prepare_dataset`` returns a JSON-serializable manifest for the caller to save
with its run.  It does not write a manifest into an existing dataset.

The download is length-checked when HTTP supplies Content-Length, hashed with
SHA-256, and extracted with ZIP CRC checks and path/type/size checks.  A locally
computed hash is provenance, not authentication: no publisher-supplied checksum
is pinned.  ``index_digest`` covers class order, relative paths and labels; it
does not hash image contents.  Image decoding/64x64 checks happen on access.

Torch/torchvision are imported lazily so indexing and archive checks can run
without a GPU runtime.  TinyImageNet implements the map-style Dataset protocol
accepted by torch.utils.data.DataLoader.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import shutil
import stat
import sys
import tempfile
import time
from typing import Any, TYPE_CHECKING
from urllib import error, request
import zipfile
import zlib

from PIL import Image

if TYPE_CHECKING:
    from torch.utils.data import DataLoader


SOURCE_URL = "https://cs231n.stanford.edu/tiny-imagenet-200.zip"
DATASET_NAME = "tiny-imagenet-200"
ARCHIVE_NAME = DATASET_NAME + ".zip"
NUM_CLASSES = 200
TRAIN_PER_CLASS = 500
VAL_PER_CLASS = 50
IMAGE_SIZE = (64, 64)
MEAN = (0.4802, 0.4480, 0.3975)
STD = (0.2770, 0.2691, 0.2821)
_CHUNK_BYTES = 1024 * 1024
_MAX_ZIP_MEMBERS = 250_000
_MAX_ZIP_TOTAL_BYTES = 2 * 1024**3
_MAX_ZIP_FILE_BYTES = 16 * 1024**2
_WNID = re.compile(r"n[0-9]{8}\Z")
_WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)
}


class DatasetError(RuntimeError):
    """Invalid/incomplete Tiny ImageNet data or failed preparation."""


def _resolve_root(data_dir: Path | str) -> Path:
    path = Path(data_dir).expanduser().resolve()
    if (path / "wnids.txt").is_file() or path.name == DATASET_NAME:
        return path
    return path / DATASET_NAME


def _read_classes(root: Path, strict: bool) -> list[str]:
    path = root / "wnids.txt"
    if not path.is_file():
        raise DatasetError(f"Missing class list: {path}")
    classes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not classes or any(_WNID.fullmatch(name) is None for name in classes):
        raise DatasetError(f"Invalid WordNet class identifiers in {path}")
    if len(set(classes)) != len(classes):
        raise DatasetError(f"Duplicate class identifiers in {path}")
    if strict and len(classes) != NUM_CLASSES:
        raise DatasetError(f"Expected {NUM_CLASSES} classes; found {len(classes)} in {path}")
    return classes


def _image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise DatasetError(f"Missing image directory: {directory}")
    return sorted(
        (path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in {".jpeg", ".jpg"}),
        key=lambda path: path.name,
    )


def _train_samples(root: Path, classes: list[str], mapping: dict[str, int]) -> list[tuple[Path, int]]:
    train_dir = root / "train"
    if not train_dir.is_dir():
        raise DatasetError(f"Missing training directory: {train_dir}")
    unknown = sorted(path.name for path in train_dir.iterdir() if path.is_dir() and path.name not in mapping)
    if unknown:
        raise DatasetError(f"Training directories are absent from wnids.txt: {unknown[:5]}")
    samples = []
    for name in classes:
        samples.extend((path, mapping[name]) for path in _image_files(train_dir / name / "images"))
    return samples


def _val_samples(root: Path, mapping: dict[str, int]) -> list[tuple[Path, int]]:
    annotation_path = root / "val" / "val_annotations.txt"
    if not annotation_path.is_file():
        raise DatasetError(f"Missing labelled validation annotations: {annotation_path}")
    images = {path.name: path for path in _image_files(root / "val" / "images")}
    labels: dict[str, int] = {}
    for line_number, line in enumerate(annotation_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 6:
            raise DatasetError(f"Expected six annotation fields at {annotation_path}:{line_number}")
        filename, wnid, *box = fields
        if filename != PurePosixPath(filename).name or "\\" in filename or ":" in filename:
            raise DatasetError(f"Unsafe validation filename at {annotation_path}:{line_number}")
        if wnid not in mapping:
            raise DatasetError(f"Unknown validation class {wnid!r} at {annotation_path}:{line_number}")
        if filename in labels:
            raise DatasetError(f"Duplicate validation annotation for {filename!r}")
        if filename not in images:
            raise DatasetError(f"Annotated validation image is missing: {filename}")
        try:
            [int(value) for value in box]
        except ValueError as exc:
            raise DatasetError(f"Invalid bounding box at {annotation_path}:{line_number}") from exc
        labels[filename] = mapping[wnid]
    unlabelled = sorted(images.keys() - labels.keys())
    if unlabelled:
        raise DatasetError(f"Validation images without annotations: {unlabelled[:5]}")
    return [(images[name], labels[name]) for name in sorted(labels)]


class TinyImageNet:
    """PyTorch map-style dataset for Stanford's native JPEG directory layout.

    ``strict=False`` permits small test fixtures; label/path consistency checks
    remain enabled.  Validation never uses random augmentation, even when the
    default ``augment=True`` is supplied.
    """

    def __init__(self, root: Path | str, split: str, augment: bool = True, strict: bool = True):
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'; challenge test labels are not public")
        self.root = _resolve_root(root)
        self.split = split
        self.augment = bool(augment and split == "train")
        self.classes = _read_classes(self.root, strict)
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.samples = (
            _train_samples(self.root, self.classes, self.class_to_idx)
            if split == "train" else _val_samples(self.root, self.class_to_idx)
        )
        self.targets = [label for _, label in self.samples]
        self._transform = None
        if not self.samples:
            raise DatasetError(f"No {split} images in {self.root}")
        if strict:
            expected_per_class = TRAIN_PER_CLASS if split == "train" else VAL_PER_CLASS
            counts = Counter(self.targets)
            invalid = {name: counts[index] for index, name in enumerate(self.classes) if counts[index] != expected_per_class}
            if invalid:
                examples = dict(list(invalid.items())[:5])
                raise DatasetError(
                    f"Expected {expected_per_class} {split} images per class "
                    f"({NUM_CLASSES * expected_per_class} total); mismatches: {examples}"
                )

    @property
    def transform(self):
        if self._transform is None:
            from torchvision import transforms

            steps = []
            if self.augment:
                steps.extend([transforms.RandomCrop(64, padding=4), transforms.RandomHorizontalFlip(p=0.5)])
            steps.extend([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
            self._transform = transforms.Compose(steps)
        return self._transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, target = self.samples[index]
        try:
            with Image.open(path) as image:
                if image.size != IMAGE_SIZE:
                    raise DatasetError(f"Expected a 64x64 image, found {image.size}: {path}")
                rgb = image.convert("RGB")
        except (OSError, ValueError) as exc:
            raise DatasetError(f"Cannot decode image {path}: {exc}") from exc
        return self.transform(rgb), target


def _dataset_manifest(root: Path, strict: bool = True) -> dict[str, Any]:
    train = TinyImageNet(root, "train", augment=False, strict=strict)
    val = TinyImageNet(root, "val", augment=False, strict=strict)
    if train.classes != val.classes:
        raise DatasetError("wnids.txt changed while indexing the dataset")
    digest = hashlib.sha256()
    digest.update(json.dumps(train.classes, separators=(",", ":")).encode("utf-8") + b"\n")
    counts: dict[str, Any] = {"classes": len(train.classes), "train": len(train), "val": len(val)}
    counts["per_class"] = {}
    for split, dataset in (("train", train), ("val", val)):
        frequency = Counter(dataset.targets)
        counts["per_class"][split] = {name: frequency[index] for index, name in enumerate(dataset.classes)}
        for path, label in dataset.samples:
            digest.update(f"{split}\t{path.relative_to(root).as_posix()}\t{label}\n".encode("utf-8"))
    return {
        "root": str(root),
        "source_url": SOURCE_URL,
        "classes": train.classes,
        "class_to_idx": train.class_to_idx,
        "class_order": "wnids.txt file order",
        "counts": counts,
        "image_size": list(IMAGE_SIZE),
        "evaluation_split": "labelled validation set",
        "index_digest": digest.hexdigest(),
        "index_digest_algorithm": "sha256",
        "index_digest_scope": "ordered classes and indexed relative image paths with numeric labels; not image bytes",
        "strict_counts_verified": strict,
        "publisher_checksum_verified": False,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_archive(destination: Path) -> dict[str, Any]:
    """Stream into an exclusive .part, then publish without replacing a file."""
    part = destination.with_name(destination.name + ".part")
    if destination.exists():
        raise DatasetError(f"Refusing to overwrite an existing archive: {destination}")
    if part.exists():
        raise DatasetError(f"Existing partial download left untouched: {part}. Inspect or rename it before retrying.")
    owned_part = False
    owned_destination = False
    total = 0
    expected = None
    digest = hashlib.sha256()
    try:
        with part.open("xb") as output:
            owned_part = True
            req = request.Request(SOURCE_URL, headers={"User-Agent": "mxpilot-tinyimagenet/1.0"})
            with request.urlopen(req, timeout=60) as response:
                if response.status != 200:
                    raise DatasetError(f"Dataset server returned HTTP {response.status}, expected HTTP 200")
                header = response.headers.get("Content-Length")
                if header is not None:
                    try:
                        expected = int(header)
                    except ValueError as exc:
                        raise DatasetError(f"Invalid HTTP Content-Length: {header!r}") from exc
                    if expected <= 0:
                        raise DatasetError(f"Invalid HTTP Content-Length: {expected}")
                    if expected > _MAX_ZIP_TOTAL_BYTES:
                        raise DatasetError("HTTP Content-Length exceeds the 2 GiB download safety limit")
                print(f"Downloading {SOURCE_URL}", file=sys.stderr, flush=True)
                last_report = 0.0
                while chunk := response.read(_CHUNK_BYTES):
                    output.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
                    if total > _MAX_ZIP_TOTAL_BYTES:
                        raise DatasetError("Download exceeded the 2 GiB safety limit")
                    now = time.monotonic()
                    if now - last_report >= 1:
                        suffix = f" / {expected / 1024**2:.1f} MiB" if expected else " MiB"
                        print(f"\rDownloaded {total / 1024**2:.1f}{suffix}", end="", file=sys.stderr, flush=True)
                        last_report = now
            output.flush()
            os.fsync(output.fileno())
        if total == 0 or (expected is not None and total != expected):
            raise DatasetError(f"Incomplete download: received {total} bytes; Content-Length={expected}")
        # Exclusive creation is portable to Windows and cannot replace a file
        # that appeared during the download.  The completed .part stays intact
        # until publication has finished.
        with destination.open("xb") as output:
            owned_destination = True
            with part.open("rb") as source:
                shutil.copyfileobj(source, output, length=_CHUNK_BYTES)
            output.flush()
            os.fsync(output.fileno())
        return {
            "path": str(destination), "bytes": total, "sha256": digest.hexdigest(),
            "http_content_length": expected, "http_length_verified": expected is not None,
            "publisher_checksum_verified": False,
        }
    except (error.URLError, TimeoutError, OSError) as exc:
        if owned_destination:
            destination.unlink(missing_ok=True)
        raise DatasetError(f"Dataset download failed for {SOURCE_URL}: {exc}") from exc
    except BaseException:
        if owned_destination:
            destination.unlink(missing_ok=True)
        raise
    finally:
        if owned_part:
            part.unlink(missing_ok=True)
            print(file=sys.stderr, flush=True)


def _safe_extract(archive: Path, destination: Path) -> Path:
    """Extract a Stanford-layout ZIP into an empty staging directory.

    ZipFile checks each member's CRC while it is read.  Absolute/traversing
    paths, links/devices, encrypted files, duplicates and oversized archives
    are rejected before extraction; nothing is extracted over existing files.
    """
    if any(destination.iterdir()):
        raise DatasetError(f"Extraction staging directory is not empty: {destination}")
    try:
        with zipfile.ZipFile(archive) as zipped:
            members = zipped.infolist()
            if not members or len(members) > _MAX_ZIP_MEMBERS:
                raise DatasetError("ZIP has no members or exceeds the member-count safety limit")
            seen: set[str] = set()
            file_paths: set[PurePosixPath] = set()
            total = 0
            for info in members:
                name = info.orig_filename
                parts = name.rstrip("/").split("/")
                path = PurePosixPath(name)
                if (
                    not name or "\\" in name or "\x00" in name or ":" in name or path.is_absolute()
                    or any(part in {"", ".", ".."} or part != part.strip() or part.endswith(".") for part in parts)
                    or parts[0] != DATASET_NAME
                    or any(part.split(".", 1)[0].upper() in _WINDOWS_RESERVED for part in parts)
                ):
                    raise DatasetError(f"Unsafe ZIP member path: {name!r}")
                canonical = path.as_posix().casefold()
                if canonical in seen:
                    raise DatasetError(f"Duplicate/case-colliding ZIP member: {name!r}")
                seen.add(canonical)
                kind = stat.S_IFMT(info.external_attr >> 16)
                if kind not in {0, stat.S_IFREG, stat.S_IFDIR} or (kind == stat.S_IFDIR and not info.is_dir()):
                    raise DatasetError(f"ZIP links/devices or inconsistent member types are not allowed: {name!r}")
                if info.flag_bits & 1:
                    raise DatasetError(f"Encrypted ZIP member is not supported: {name!r}")
                total += info.file_size
                if info.file_size > _MAX_ZIP_FILE_BYTES or total > _MAX_ZIP_TOTAL_BYTES:
                    raise DatasetError("ZIP exceeds the decompressed-size safety limit")
                if not info.is_dir():
                    file_paths.add(path)
            for info in members:
                if any(parent in file_paths for parent in PurePosixPath(info.filename).parents):
                    raise DatasetError(f"ZIP file/directory collision: {info.filename!r}")
            for info in members:
                target = destination.joinpath(*PurePosixPath(info.filename).parts)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zipped.open(info) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output, length=_CHUNK_BYTES)
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, OSError) as exc:
        raise DatasetError(f"Cannot safely extract ZIP {archive}: {exc}") from exc
    root = destination / DATASET_NAME
    if not root.is_dir():
        raise DatasetError(f"ZIP does not contain the expected {DATASET_NAME} directory")
    return root


def prepare_dataset(data_dir: Path | str, download: bool = False) -> dict[str, Any]:
    """Validate existing data, or safely prepare a local/downloaded archive.

    Accepts either the dataset root or its parent directory.  Existing dataset
    directories are validated in place and never repaired/replaced.  A local
    ``tiny-imagenet-200.zip`` can be extracted with ``download=False``.  Network
    access happens only if the archive is absent and ``download=True``.
    """
    root = _resolve_root(data_dir)
    if root.exists():
        if not root.is_dir():
            raise DatasetError(f"Dataset root exists but is not a directory: {root}")
        manifest = _dataset_manifest(root)
        manifest["archive"] = None
        manifest["zip_crc_verified_this_call"] = False
        return manifest
    archive = root.parent / ARCHIVE_NAME
    if not archive.exists() and not download:
        raise DatasetError(
            f"Dataset not found at {root}. Place the official archive at {archive}, "
            "provide an existing dataset directory, or enable download."
        )
    root.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        if not archive.is_file():
            raise DatasetError(f"Archive path is not a file: {archive}")
        archive_info = {
            "path": str(archive), "bytes": archive.stat().st_size,
            "sha256": _sha256_file(archive), "http_content_length": None,
            "http_length_verified": False, "publisher_checksum_verified": False,
        }
    else:
        archive_info = _download_archive(archive)
    with tempfile.TemporaryDirectory(prefix=".tiny-imagenet-extract-", dir=root.parent) as staging:
        staged_root = _safe_extract(archive, Path(staging))
        manifest = _dataset_manifest(staged_root)
        # mkdir is exclusive: an existing target is never replaced, even when
        # another process creates it while download/extraction is in progress.
        try:
            root.mkdir()
        except FileExistsError as exc:
            raise DatasetError(f"Dataset appeared during preparation and was left untouched: {root}") from exc
        try:
            for child in staged_root.iterdir():
                child.rename(root / child.name)
        except BaseException:
            shutil.rmtree(root)
            raise
    manifest["root"] = str(root)
    manifest["archive"] = archive_info
    manifest["zip_crc_verified_this_call"] = True
    return manifest


def _seed_worker(worker_id: int) -> None:
    """Top-level worker initializer, including Windows spawn compatibility."""
    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loaders(
    data_dir: Path | str,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
    device: Any = "cpu",
    epoch: int = 1,
) -> tuple[DataLoader, DataLoader]:
    """Return (train_loader, val_loader) with epoch-boundary reproducibility.

    Both generators are independent and seeded with ``seed + epoch``.  This
    function also reseeds Python/NumPy/CPU-Torch randomness for main-process
    augmentation (num_workers=0).  It does not reseed the CUDA model RNG.
    Call once per epoch; workers are not persistent.  Strict counts are always
    enabled here; construct TinyImageNet(strict=False) directly for fixtures.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(num_workers, int) or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if not isinstance(epoch, int) or epoch < 1:
        raise ValueError("epoch is one-based and must be a positive integer")
    if not isinstance(seed, int) or not 0 <= seed + epoch < 2**63:
        raise ValueError("seed + epoch must be an integer in [0, 2**63)")
    epoch_seed = seed + epoch
    random.seed(epoch_seed)
    np.random.seed(epoch_seed % 2**32)
    torch.random.default_generator.manual_seed(epoch_seed)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.device(device).type == "cuda",
        "persistent_workers": False,
        "worker_init_fn": _seed_worker,
        "drop_last": False,
    }
    train = TinyImageNet(data_dir, "train", augment=True)
    val = TinyImageNet(data_dir, "val", augment=False)
    train_loader = DataLoader(
        train, shuffle=True, generator=torch.Generator().manual_seed(epoch_seed), **common
    )
    val_loader = DataLoader(
        val, shuffle=False, generator=torch.Generator().manual_seed(epoch_seed), **common
    )
    return train_loader, val_loader
