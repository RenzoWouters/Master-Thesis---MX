"""Publish completed epochs and validate continuation of one training lineage.

This module uses only the standard library. Progress discovery verifies file
integrity without unpickling checkpoints; artifacts.load_checkpoint checks the
checkpoint schema and validate_resume checks the loaded training state next.
Only progress.json is written here. Checkpoints, checksum sidecars and previous
run directories are never modified by discovery or resume validation.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import tempfile


PROGRESS_SCHEMA = "resnet18-tinyimagenet-mx3-train100-progress-v1"
PROGRESS_FIELDS = {
    "schema", "checkpoint", "checkpoint_sha256", "training_id", "epoch", "experiment_id",
}
RUNTIME_FIELDS = {
    "workers", "device_type", "cpu_threads", "torch", "torchvision", "cuda_runtime", "gpu_name",
}
TRAIN_PRECISIONS = ("E4M3", "E2M3", "E2M1")
EVAL_PRECISIONS = TRAIN_PRECISIONS + ("FP32",)
TRAIN_EXAMPLES = 100_000
VAL_EXAMPLES = 10_000
STEPS_PER_EPOCH = 3_125


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum, maximum=None):
    _require(type(value) is int and value >= minimum
             and (maximum is None or value <= maximum), f"Ongeldige integer voor {name}: {value!r}.")
    return value


def _text(value, name):
    _require(type(value) is str and bool(value.strip()), f"Ontbrekende/ongeldige {name}.")
    return value


def _digest_text(value):
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "Ongeldige SHA256 in voortgang of checksum-sidecar.")
    return value


def _sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def block_end(completed_epoch, epochs_per_run=5, total_epochs=100):
    """Return the next block endpoint, counting from the last completed epoch."""
    _integer(total_epochs, "total_epochs", 1)
    _integer(epochs_per_run, "epochs_per_run", 1)
    _integer(completed_epoch, "completed_epoch", 0)
    _require(completed_epoch < total_epochs,
             f"Training is al voltooid: epoch {completed_epoch}, eindpunt {total_epochs}.")
    return min(completed_epoch + epochs_per_run, total_epochs)


def _contained_checkpoint(run_dir, relative):
    _text(relative, "relatief checkpointpad")
    path = PurePosixPath(relative)
    _require(not path.is_absolute() and ".." not in path.parts
             and "\\" not in relative and ":" not in relative
             and str(path) == relative and path.suffix == ".pt",
             "Checkpointpad moet een genormaliseerd relatief .pt-pad binnen de runmap zijn.")
    candidate = (run_dir / relative).resolve()
    _require(candidate.is_relative_to(run_dir), "Checkpointpad verlaat de runmap.")
    return candidate


def _checkpoint_digest(checkpoint, run_dir):
    checkpoint = Path(checkpoint).resolve()
    _require(checkpoint.is_relative_to(run_dir) and checkpoint.suffix == ".pt",
             "Checkpoint moet een .pt-bestand binnen de runmap zijn.")
    marker = checkpoint.with_suffix(checkpoint.suffix + ".sha256")
    _require(marker.resolve().is_relative_to(run_dir), "Checksum-sidecar verlaat de runmap.")
    if not checkpoint.is_file() or not marker.is_file():
        raise FileNotFoundError("Volledig opgeslagen .pt-checkpoint en .pt.sha256 zijn vereist.")
    expected = _digest_text(marker.read_text(encoding="ascii").strip())
    actual = _sha256(checkpoint)
    _require(actual == expected, f"Checkpoint-checksum klopt niet: {checkpoint}.")
    return actual


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"Dubbele JSON-key in voortgang: {key}.")
        result[key] = value
    return result


def _read_progress(path, experiment_id):
    path = Path(path)
    try:
        _require(not path.is_symlink() and not path.parent.is_symlink(),
                 "Voortgangsbestand en runmap mogen geen symlink zijn.")
        _require(path.is_file(), "progress.json is geen leesbaar bestand.")
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_object)
        _require(type(value) is dict and set(value) == PROGRESS_FIELDS,
                 "Ontbrekende of onverwachte voortgangsvelden.")
        _require(value["schema"] == PROGRESS_SCHEMA, "Onbekend voortgangsschema; geen train100-run.")
        _require(value["experiment_id"] == experiment_id, "Voortgang hoort bij een ander experiment.")
        _text(value["training_id"], "training_id")
        _integer(value["epoch"], "voortgangsepoch", 1, 100)
        expected = _digest_text(value["checkpoint_sha256"])
        run_dir = path.parent.resolve()
        checkpoint = _contained_checkpoint(run_dir, value["checkpoint"])
        actual = _checkpoint_digest(checkpoint, run_dir)
        _require(actual == expected, "Voortgangs-SHA256 verschilt van checkpoint en sidecar.")
        return value, checkpoint
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise ValueError(f"Ongeldige zichtbare voortgang {path}: {exc}") from exc


def write_progress(run_dir, checkpoint, training_id, epoch, experiment_id):
    """Atomically publish a verified complete checkpoint in the current run.

    Prefer the immutable checkpoints/epoch_NNNNN.pt path over the mutable
    last_checkpoint.pt convenience copy. Returns the published metadata.
    """
    run_dir = Path(run_dir).expanduser().resolve()
    _require(run_dir.is_dir(), "De huidige runmap bestaat niet.")
    _text(training_id, "training_id")
    _text(experiment_id, "experiment_id")
    _integer(epoch, "voortgangsepoch", 1, 100)
    checkpoint = Path(checkpoint).expanduser().resolve()
    digest = _checkpoint_digest(checkpoint, run_dir)
    value = {
        "schema": PROGRESS_SCHEMA,
        "checkpoint": checkpoint.relative_to(run_dir).as_posix(),
        "checkpoint_sha256": digest,
        "training_id": training_id,
        "epoch": epoch,
        "experiment_id": experiment_id,
    }
    destination = run_dir / "progress.json"
    if destination.exists() or destination.is_symlink():
        previous, _ = _read_progress(destination, experiment_id)
        _require(previous["training_id"] == training_id, "training_id van een runmap mag niet veranderen.")
        _require(epoch >= previous["epoch"], "Voortgang mag niet teruggaan naar een oudere epoch.")
        if epoch == previous["epoch"]:
            _require(previous["checkpoint_sha256"] == digest,
                     "Dezelfde voltooide epoch mag niet door een ander checkpoint worden vervangen.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=run_dir, prefix="progress-", suffix=".tmp",
                                         delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return value


def find_latest_checkpoint(run_root, experiment_id):
    """Select the highest completed epoch in exactly one training lineage.

    All visible progress files are validated, including older ones. A corrupt
    entry is an error, never a reason to silently fall back to an older run.
    Equal highest epochs are acceptable only for byte-identical checkpoints.
    """
    run_root = Path(run_root).expanduser().resolve()
    _text(experiment_id, "experiment_id")
    if not run_root.is_dir():
        raise FileNotFoundError(f"Geen bestaande runroot: {run_root}.")
    files = sorted(run_root.glob("*/progress.json"))
    if not files:
        raise FileNotFoundError("Geen progress.json gevonden; gebruik een bestaand checkpoint of start een nieuwe run.")
    candidates = [_read_progress(path, experiment_id) for path in files]
    lineages = {metadata["training_id"] for metadata, _ in candidates}
    _require(len(lineages) == 1,
             "Meerdere onafhankelijke training_id's gevonden; kies expliciet --checkpoint: "
             + ", ".join(sorted(lineages)))
    highest = max(metadata["epoch"] for metadata, _ in candidates)
    latest = [(metadata, path) for metadata, path in candidates if metadata["epoch"] == highest]
    _require(len({metadata["checkpoint_sha256"] for metadata, _ in latest}) == 1,
             f"Ambigue voortgang: verschillende checkpoints voor hoogste epoch {highest}; kies expliciet --checkpoint.")
    # A stable choice between identical copies; modification time is irrelevant.
    return max(path for _, path in latest)


def _json_equal(first, second):
    try:
        return json.dumps(first, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(
            second, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError) as exc:
        raise ValueError("Configuratie, codehashes en runtime moeten geldige JSON-metadata zijn.") from exc


def _finite_number(value, name, minimum=0, maximum=None):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= minimum
             and (maximum is None or value <= maximum), f"Ongeldige numerieke waarde voor {name}.")


def _epoch_rows(rows, name, epoch):
    _require(type(rows) is list and all(isinstance(row, Mapping) for row in rows),
             f"Ontbrekende/ongeldige {name}-historie.")
    numbers = [_integer(row.get("epoch"), f"{name}.epoch", 1, epoch) for row in rows]
    _require(numbers == list(range(1, epoch + 1)),
             f"{name} moet exact de volledige, unieke epochs 1..{epoch} in volgorde bevatten.")


def _validate_runtime(runtime):
    _require(type(runtime) is dict and set(runtime) == RUNTIME_FIELDS,
             "Runtime moet exact workers/device_type/cpu_threads/torch/torchvision/cuda_runtime/gpu_name bevatten.")
    _integer(runtime["workers"], "runtime.workers", 0)
    _integer(runtime["cpu_threads"], "runtime.cpu_threads", 1)
    _require(type(runtime["device_type"]) is str and runtime["device_type"] in {"cpu", "cuda"},
             "Ongeldig runtime-device-type.")
    _text(runtime["torch"], "runtime.torch")
    _text(runtime["torchvision"], "runtime.torchvision")
    for field in ("cuda_runtime", "gpu_name"):
        _require(runtime[field] is None or (type(runtime[field]) is str and bool(runtime[field])),
                 f"Ongeldige runtime.{field}.")
    if runtime["device_type"] == "cuda":
        _text(runtime["cuda_runtime"], "runtime.cuda_runtime")
        _text(runtime["gpu_name"], "runtime.gpu_name")


def validate_resume(state, config, code_hashes, runtime, dataset_index_digest=None):
    """Validate complete train100 history before loading optimizer/model state.

    Precondition: artifacts.load_checkpoint already validated schema and the
    checkpoint sidecar. Production coverage is 100,000 train / 10,000 val
    examples; unit fixtures can provide those counts without training images.
    This function is read-only and does not restore RNGs or modify any state.
    """
    _require(isinstance(state, Mapping), "Checkpointtoestand moet een mapping zijn.")
    _require(type(config) is dict and config.get("epochs") == 100
             and type(config.get("epochs")) is int, "Hervatten vereist de nieuwe 100-epochconfiguratie.")
    _text(config.get("experiment_id"), "config.experiment_id")
    _require(config.get("batch_size") == 32 and type(config.get("batch_size")) is int,
             "De train100-proef vereist batch_size=32.")
    _require(config.get("train_precisions") == list(TRAIN_PRECISIONS)
             and config.get("eval_precisions") == list(EVAL_PRECISIONS), "Onjuiste train/evaluatieprecisies.")
    _require(_json_equal(state.get("config"), config), "Checkpointconfiguratie verschilt van de huidige proef.")
    _require(type(code_hashes) is dict and bool(code_hashes)
             and _json_equal(state.get("code_hashes"), code_hashes), "Trainingscodehashes verschillen of ontbreken.")
    _validate_runtime(runtime)
    _validate_runtime(state.get("runtime"))
    _require(_json_equal(state["runtime"], runtime), "Runtime verschilt van het checkpoint.")
    epoch = _integer(state.get("epoch"), "checkpointepoch", 1, 99)
    _text(state.get("training_id"), "training_id")
    _require(isinstance(state.get("model"), Mapping) and bool(state["model"]),
             "Checkpoint mist de volledige modeltoestand.")
    _require(isinstance(state.get("optimizer"), Mapping) and bool(state["optimizer"]),
             "Checkpoint mist de optimizertoestand.")
    if dataset_index_digest is not None:
        _require(type(dataset_index_digest) is str and bool(dataset_index_digest)
                 and state.get("dataset_index_digest") == dataset_index_digest,
                 "Dataset-index of classmapping verschilt van het checkpoint.")

    epochs = state.get("epochs")
    _epoch_rows(epochs, "epochs", epoch)
    for row in epochs:
        _finite_number(row.get("lr"), "epochs.lr")
        _require(row["lr"] == config.get("learning_rate"), "Historische learning rate wijkt af van het vaste protocol.")
        for field in ("train_seconds", "val_seconds", "epoch_seconds"):
            if field in row:
                _finite_number(row[field], "epochs." + field)

    metrics = state.get("metrics")
    _require(type(metrics) is list and len(metrics) == 7 * epoch,
             "Metrics moeten zeven volledige train/val-metingen per epoch bevatten.")
    expected = {(i, "train", p) for i in range(1, epoch + 1) for p in TRAIN_PRECISIONS}
    expected |= {(i, "val", p) for i in range(1, epoch + 1) for p in EVAL_PRECISIONS}
    found = set()
    kinds = {"E4M3": "ce", "E2M3": "soft_ce_teacher_E4M3", "E2M1": "soft_ce_teacher_E2M3"}
    for row in metrics:
        _require(isinstance(row, Mapping), "Ongeldige metricsrij.")
        number = _integer(row.get("epoch"), "metrics.epoch", 1, epoch)
        split = _text(row.get("split"), "metrics.split")
        precision = _text(row.get("precision"), "metrics.precision")
        key = (number, split, precision)
        _require(key in expected and key not in found, "Ontbrekende, dubbele of onverwachte metricscombinatie.")
        found.add(key)
        examples = _integer(row.get("num_examples"), "metrics.num_examples", 1)
        _require(examples == (TRAIN_EXAMPLES if key[1] == "train" else VAL_EXAMPLES),
                 "Onvolledige train/val-dekking in de checkpointmetrics.")
        _require(row.get("loss_kind") == (kinds[key[2]] if key[1] == "train" else "ce"),
                 "Lossroute in de historie wijkt af van het vaste protocol.")
        _finite_number(row.get("loss"), "metrics.loss")
        _finite_number(row.get("accuracy_pct"), "metrics.accuracy_pct", maximum=100)
    _require(found == expected, "Niet alle zeven metricscombinaties per epoch zijn aanwezig.")

    checks = state.get("epoch_checks")
    _epoch_rows(checks, "epoch_checks", epoch)
    for row in checks:
        _require(_integer(row.get("optimizer_steps"), "optimizer_steps", 0) == STEPS_PER_EPOCH,
                 "Niet exact 3125 optimizerupdates per volledige epoch.")
        for field in ("min_gradient_l2_norm", "max_gradient_l2_norm"):
            if field in row:
                _finite_number(row[field], field)
        if {"min_gradient_l2_norm", "max_gradient_l2_norm"} <= row.keys():
            _require(row["min_gradient_l2_norm"] <= row["max_gradient_l2_norm"], "Ongeldige gradientnormgrenzen.")
    if "optimizer_steps_total" in state:
        _require(_integer(state["optimizer_steps_total"], "optimizer_steps_total", 0) == epoch * STEPS_PER_EPOCH,
                 "Totaal aantal optimizerupdates klopt niet met de volledige historie.")

    calibration_digest = _digest_text(state.get("calibration_manifest_digest"))
    fp32 = state.get("fp32_eval_state")
    _require(isinstance(fp32, Mapping) and fp32.get("policy") == config.get("fp32_eval_policy")
             and isinstance(fp32.get("policy"), str) and bool(fp32["policy"]),
             "Checkpoint mist de afgesproken FP32-evaluatietoestand/policy.")
    _require(fp32.get("calibration_manifest_digest") == calibration_digest,
             "FP32-evaluatietoestand verwijst naar een andere kalibratieselectie.")
    bn_state = fp32.get("bn_state")
    _require(isinstance(bn_state, Mapping) and bool(bn_state), "Checkpoint mist de aparte FP32-BN-toestand.")
    fields = {"weight", "bias", "running_mean", "running_var", "num_batches_tracked"}
    banks = {}
    for name, value in bn_state.items():
        _require(type(name) is str and ".banks.E4M3." in name and value is not None,
                 "Onjuiste veldstructuur in de aparte FP32-BN-toestand.")
        bank, field = name.rsplit(".", 1)
        _require(field in fields, "Onbekend veld in de aparte FP32-BN-toestand.")
        banks.setdefault(bank, set()).add(field)
    _require(all(found_fields == fields for found_fields in banks.values()),
             "Onvolledige aparte FP32-BN-bank in checkpoint.")
    audits = state.get("fp32_evaluation_audits")
    _epoch_rows(audits, "fp32_evaluation_audits", epoch)
    for audit in audits:
        for field in ("training_model_state_unchanged", "training_gradients_unchanged",
                      "training_mode_restored", "loader_generators_restored", "rng_restored",
                      "calibration_factory_inside_rng_guard"):
            _require(audit.get(field) is True, f"FP32-evaluatie-isolatie ontbreekt of faalde: {field}.")
        _require(type(audit.get("gradient_updates")) is int and audit["gradient_updates"] == 0
                 and audit.get("fp32_bn_loaded_into_training_model") is False,
                 "FP32-evaluatie mag geen trainingsgewichten of trainings-BN aanpassen.")
        _digest_text(audit.get("fp32_bn_state_digest"))

    rng = state.get("rng")
    keys = {"python", "numpy", "torch_cpu", "torch_cuda"}
    _require(isinstance(rng, Mapping) and keys <= rng.keys()
             and all(rng[key] is not None for key in keys), "Checkpoint mist de vereiste RNG-toestanden.")
    _require(type(rng["torch_cuda"]) is list, "Ongeldige CUDA-RNG-toestanden.")
    if runtime["device_type"] == "cuda":
        _require(bool(rng["torch_cuda"]), "CUDA-checkpoint mist CUDA-RNG-toestanden.")
