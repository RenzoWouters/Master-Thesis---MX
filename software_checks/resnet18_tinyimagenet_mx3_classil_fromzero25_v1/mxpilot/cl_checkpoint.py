"""Epoch-boundary restart with immutable measurements and bounded weight storage.

Two rolling slots alternate, so the active checkpoint is not overwritten while
the next epoch is committed. Epoch 25 and all task ends are also archived.
Measurements in epochs/*.json are immutable; CSV files are derived views.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch

from . import artifacts as a

SCHEMA = "resnet18-tinyimagenet-mx3-classil-fromzero25-v1"


def coordinates(global_epoch, epochs_per_task=100):
    if type(global_epoch) is not int or global_epoch < 1:
        raise ValueError("Global epoch moet een positief geheel getal zijn.")
    return (global_epoch - 1) // epochs_per_task + 1, (global_epoch - 1) % epochs_per_task + 1


def block_end(completed, count=25, total=1000, epochs_per_task=100):
    if type(count) is not int or not 1 <= count <= epochs_per_task:
        raise ValueError("Een blok bevat 1 tot 100 extra epochs.")
    if type(completed) is not int or not 0 <= completed < total:
        raise ValueError("Geen hervatbare epoch in dit protocol.")
    # A command never silently starts another task in the middle of a block.
    task_end = ((completed // epochs_per_task) + 1) * epochs_per_task
    quarter_end = ((completed // 25) + 1) * 25
    return min(completed + count, quarter_end, task_end, total)


class RunLock:
    """OS lock, automatically released on crash; works on Windows and POSIX."""
    def __init__(self, run_dir):
        self.path = Path(run_dir) / ".training.lock"
        self.handle = None

    def __enter__(self):
        self.handle = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, IOError) as exc:
            self.handle.close()
            raise RuntimeError("Deze run wordt al door een ander proces gebruikt.") from exc
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            import msvcrt
            self.handle.seek(0)
            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


def _atomic_text(path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="ascii") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def save_checkpoint(path, state, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        raise FileExistsError(f"Archiefcheckpoint wordt niet overschreven: {path}")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    digest = a.sha256(path)
    _atomic_text(path.with_suffix(".pt.sha256"), digest + "\n")
    return digest


def load_checkpoint(path):
    path = Path(path).resolve()
    marker = path.with_suffix(".pt.sha256")
    if not path.is_file() or not marker.is_file():
        raise FileNotFoundError(f"Volledig checkpoint met checksum ontbreekt: {path}")
    if a.sha256(path) != marker.read_text(encoding="ascii").strip():
        raise ValueError(f"Checkpoint-checksum klopt niet: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        raise ValueError("Geen checkpoint van deze nieuwe proef vanaf nul; eerdere pilot-, vervolg- en offline checkpoints zijn niet toegestaan.")
    return state


def _archive_copy(source, destination):
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        digest = a.sha256(destination)
        if digest != a.sha256(source):
            raise FileExistsError(f"Verschillend archiefcheckpoint bestaat al: {destination}")
        marker = destination.with_suffix(".pt.sha256")
        if marker.exists() and marker.read_text(encoding="ascii").strip() != digest:
            raise ValueError(f"Archiefchecksum spreekt de checkpointbytes tegen: {destination}")
        if not marker.exists():
            _atomic_text(marker, digest + "\n")
        return
    tmp = destination.with_suffix(".pt.tmp")
    shutil.copyfile(source, tmp)
    with tmp.open("rb+") as handle:
        os.fsync(handle.fileno())
    os.replace(tmp, destination)
    _atomic_text(destination.with_suffix(".pt.sha256"), a.sha256(destination) + "\n")


def archive_if_needed(run_dir, checkpoint, global_epoch):
    if global_epoch == 25 or global_epoch % 100 == 0:
        _archive_copy(checkpoint, Path(run_dir) / "checkpoints" / "archive" / f"epoch_{global_epoch:05d}.pt")


def publish_progress(run_dir, checkpoint, state):
    a.atomic_json(Path(run_dir) / "progress.json", {
        "schema": SCHEMA, "run_id": state["run_id"],
        "completed_global_epochs": state["completed_global_epochs"],
        "checkpoint": Path(checkpoint).relative_to(run_dir).as_posix(),
        "checkpoint_sha256": a.sha256(checkpoint),
    })


def find_checkpoint(run_dir):
    """Select latest complete checkpoint; never silently roll back active progress."""
    run_dir = Path(run_dir).resolve()
    progress_path = run_dir / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else None
    required = None
    if progress:
        if progress.get("schema") != SCHEMA:
            raise ValueError("Voortgang hoort niet bij deze proef.")
        required = (run_dir / progress["checkpoint"]).resolve()
        if not required.is_relative_to(run_dir):
            raise ValueError("Ongeldig checkpointpad in progress.json.")
        active = load_checkpoint(required)
        if (a.sha256(required) != progress["checkpoint_sha256"] or
                active["completed_global_epochs"] != progress["completed_global_epochs"] or
                active["run_id"] != progress["run_id"]):
            raise ValueError("Actief checkpoint en voortgang spreken elkaar tegen.")
    paths = sorted((run_dir / "checkpoints").glob("rolling_*.pt"))
    paths += sorted((run_dir / "checkpoints" / "archive").glob("epoch_*.pt"))
    candidates, incomplete = [], []
    for path in paths:
        try:
            state = load_checkpoint(path)
        except (OSError, ValueError, RuntimeError) as exc:
            if required == path.resolve():
                raise
            incomplete.append({"path": path.relative_to(run_dir).as_posix(), "reason": str(exc)})
            continue
        if state.get("run_id") != run_dir.name:
            raise ValueError(f"Vreemde trainingslijn in {path}.")
        candidates.append((state["completed_global_epochs"], path, state))
    if not candidates:
        raise FileNotFoundError("Nog geen volledig epochcheckpoint. Gebruik start voor een nieuwe training; eerdere bestanden blijven bewaard.")
    candidates.sort(key=lambda x: x[0])
    epoch, path, state = candidates[-1]
    equal = [p for e, p, _ in candidates if e == epoch]
    if len({a.sha256(p) for p in equal}) > 1:
        raise ValueError("Twee verschillende checkpoints voor dezelfde epoch; kies niet automatisch.")
    if progress and epoch < progress["completed_global_epochs"]:
        raise ValueError("Nieuwste checkpoint ligt achter de gepubliceerde voortgang.")
    return path, state, incomplete


def validate_resume(state, config, code_hashes, runtime, dataset_digest, order_digest):
    if state.get("schema") != SCHEMA or state.get("config") != config:
        raise ValueError("Checkpoint/configuratie past niet bij deze class-incrementalproef.")
    for key, expected in (("code_hashes", code_hashes), ("runtime", runtime),
                          ("dataset_index_digest", dataset_digest), ("class_order_sha256", order_digest)):
        if state.get(key) != expected:
            raise ValueError(f"Hervatten gestopt: {key} verschilt van het checkpoint.")
    epoch = state.get("completed_global_epochs")
    if type(epoch) is not int or not 1 <= epoch < config["total_epochs"]:
        raise ValueError("Deze training is voltooid of het epochnummer is ongeldig.")
    if state.get("optimizer_steps_total") != epoch * config["steps_per_epoch"]:
        raise ValueError("Aantal optimizerstappen klopt niet.")
    if (state.get("task_id"), state.get("epoch_in_task")) != coordinates(epoch):
        raise ValueError("Taak en epochnummer spreken elkaar tegen.")
    if state.get("epoch_record", {}).get("global_epoch") != epoch:
        raise ValueError("Checkpoint mist zijn laatste meetrecord.")


def _measurement_payload(record):
    """Checkpoint serialization time is measured only after the save completes."""
    copy = json.loads(json.dumps(record))
    for key in ("checkpoint_seconds", "total_seconds"):
        copy["timing"].pop(key, None)
    copy.pop("recovery_note", None)
    return copy


def write_epoch_record(run_dir, record):
    destination = Path(run_dir) / "epochs" / f"epoch_{record['global_epoch']:05d}.json"
    if destination.exists():
        old = json.loads(destination.read_text(encoding="utf-8"))
        if _measurement_payload(old) != _measurement_payload(record):
            raise ValueError(f"Bestaande ruwe epochmeting verschilt; niets overschreven: {destination}")
        return old
    a.atomic_json(destination, record)
    return record


def recover_measurements(run_dir, checkpoint, state):
    """Repair only a missing last record after a crash, from checkpoint evidence."""
    completed = state["completed_global_epochs"]
    existing = sorted((Path(run_dir) / "epochs").glob("epoch_*.json"))
    epochs = [int(p.stem.split("_")[-1]) for p in existing]
    if any(e > completed for e in epochs):
        raise ValueError("Er zijn nieuwere metingen dan het checkpoint; rollback geblokkeerd.")
    if any(e not in epochs for e in range(1, completed)):
        raise ValueError("De onveranderlijke meetreeks bevat een ontbrekende eerdere epoch.")
    record = state["epoch_record"]
    if completed not in epochs:
        record["recovery_note"] = "Hersteld uit volledig checkpoint; checkpoint-/totaaltijd niet meer meetbaar."
    write_epoch_record(run_dir, record)
    archive_if_needed(run_dir, checkpoint, completed)
    publish_progress(run_dir, checkpoint, state)


def latest_run(run_root):
    candidates = []
    for path in sorted(Path(run_root).glob("*/run_metadata.json")):
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("schema") != SCHEMA or meta.get("kind") != "training":
            continue
        progress = path.parent / "progress.json"
        if progress.exists():
            p = json.loads(progress.read_text())
            if p.get("completed_global_epochs", 0) >= 1000:
                continue
        if any((path.parent / "checkpoints").glob("rolling_*.pt")):
            candidates.append(path.parent)
    if len(candidates) != 1:
        names = "\n".join(str(p) for p in candidates) or "geen"
        raise ValueError("Er is niet precies één hervatbare training van deze nieuwe proef. Gebruik start als er nog geen is, of next --run-dir bij meerdere. Kandidaten:\n" + names)
    return candidates[0]
