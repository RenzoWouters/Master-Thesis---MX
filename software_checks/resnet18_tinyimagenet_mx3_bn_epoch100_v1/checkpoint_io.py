"""Read-only selection and verification of the final train100 checkpoint.

Discovery uses only the standard library and never unpickles a checkpoint.
The diagnosis selects epoch 100 by default. Only immutable
``checkpoints/epoch_NNNNN.pt`` files from the pinned training
lineage are eligible. Identical recovery copies are allowed; different bytes
for the same epoch are an error. Historical metrics are checked against the
bundled feedback, not against a new evaluation on potentially different hardware.
"""
from __future__ import annotations

from collections.abc import Mapping
import csv
import hashlib
import json
import math
from pathlib import Path
import re


DEFAULT_EPOCHS = (100,)
DEFAULT_TRAINING_ID = "20261202-133918_run"
EXPERIMENT_ID = "resnet18_tinyimagenet_mx3_scale64_train100_v1"
PROGRESS_SCHEMA = "resnet18-tinyimagenet-mx3-train100-progress-v1"
MX_PRECISIONS = ("E4M3", "E2M3", "E2M1")
VAL_EXAMPLES = 10_000


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, name, minimum=1, maximum=100):
    _require(type(value) is int and minimum <= value <= maximum,
             f"Ongeldige {name}: {value!r}.")
    return value


def _text(value, name):
    _require(type(value) is str and bool(value.strip()), f"Ontbrekende/ongeldige {name}.")
    return value


def _digest(value):
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "Ongeldige SHA256 in bronmetadata of checkpoint-sidecar.")
    return value


def _no_links(path):
    """Reject symlinks/junctions before resolving, including parent components."""
    path = Path(path).expanduser().absolute()
    for part in (path, *path.parents):
        _require(not part.is_symlink() and not getattr(part, "is_junction", lambda: False)(),
                 f"Bronpaden mogen geen symlink of junction bevatten: {part}.")
    return path.resolve()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, f"Dubbele JSON-key in bronmetadata: {key}.")
        result[key] = value
    return result


def _read_json(path):
    path = _no_links(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object,
                           parse_constant=lambda value: (_ for _ in ()).throw(
                               ValueError(f"Niet-eindige JSON-waarde: {value}.")))
        _require(type(value) is dict, "JSON-bronmetadata moet een object zijn.")
        return value
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise ValueError(f"Onleesbare of ongeldige bronmetadata {path}: {exc}") from exc


def _present(path):
    return path.exists() or path.is_symlink()


def _run_metadata(run_dir):
    """Read all available identity metadata; disagreement is never ignored."""
    run_dir = _no_links(run_dir)
    records = {}
    for name in ("progress.json", "run_report.json"):
        path = run_dir / name
        if _present(path):
            value = _read_json(path)
            _text(value.get("training_id"), f"{name}.training_id")
            _text(value.get("experiment_id"), f"{name}.experiment_id")
            records[name] = value
    _require(bool(records), f"Geen progress.json of run_report.json bij bronrun {run_dir}.")
    _require(len({v["training_id"] for v in records.values()}) == 1
             and len({v["experiment_id"] for v in records.values()}) == 1,
             f"Ambigue bronrun: progress.json en run_report.json spreken elkaar tegen in {run_dir}.")
    return records


def _published_epoch(records):
    completed = []
    if "progress.json" in records:
        progress = records["progress.json"]
        _require(progress.get("schema") == PROGRESS_SCHEMA, "Onbekend bron-progressschema.")
        epoch = _integer(progress.get("epoch"), "progress.epoch")
        _require(progress.get("checkpoint") == f"checkpoints/epoch_{epoch:05d}.pt",
                 "Bron-progress verwijst niet naar een immutable epochcheckpoint.")
        _digest(progress.get("checkpoint_sha256"))
        completed.append(epoch)
    if "run_report.json" in records:
        completed.append(_integer(records["run_report.json"].get("last_completed_epoch"),
                                  "run_report.last_completed_epoch", minimum=0))
    # A report may lag the atomically published progress after an interruption.
    return max(completed)


def _checkpoint_digest(path):
    path = _no_links(path)
    sidecar = _no_links(path.with_suffix(path.suffix + ".sha256"))
    if not path.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"Volledig .pt-checkpoint met .pt.sha256 vereist: {path}.")
    try:
        expected = _digest(sidecar.read_text(encoding="ascii").strip())
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Checkpoint of sidecar is onleesbaar: {path}.") from exc
    _require(actual == expected, f"Checkpoint-checksum klopt niet: {path}.")
    return actual


def discover_checkpoints(run_root, epochs=DEFAULT_EPOCHS, training_id=DEFAULT_TRAINING_ID):
    """Return ``{epoch: absolute Path}`` without loading PyTorch or writing files.

    ``run_root`` can be the experiment root or one concrete source-run folder.
    Unrelated valid training lineages are ignored because the desired lineage
    is explicit. Unreadable identity metadata and conflicting copies are errors.
    Selection among byte-identical copies is lexicographic, never timestamp-based.
    """
    _text(training_id, "training_id")
    _require(isinstance(epochs, (tuple, list)) and bool(epochs), "epochs moet een niet-lege lijst/tuple zijn.")
    for epoch in epochs:
        _integer(epoch, "gevraagde epoch")
    _require(len(set(epochs)) == len(epochs), "Gevraagde epochs moeten uniek zijn.")
    root = _no_links(run_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Geen bestaande bronrunmap: {root}.")
    def contains_requested_checkpoint(directory):
        return any(_present(directory / "checkpoints" / f"epoch_{epoch:05d}.pt")
                   or _present(directory / "checkpoints" / f"epoch_{epoch:05d}.pt.sha256")
                   for epoch in epochs)

    # Older check/failed run folders may legitimately have no training_id.
    # They are irrelevant unless they contain a requested immutable checkpoint
    # (or its sidecar). Candidate folders must still pass every metadata check.
    if contains_requested_checkpoint(root):
        run_dirs = [root]
    else:
        run_dirs = []
        for candidate in sorted(root.iterdir()):
            # Do not follow linked entries, even to inspect their metadata.
            if candidate.is_symlink() or getattr(candidate, "is_junction", lambda: False)():
                continue
            if candidate.is_dir() and contains_requested_checkpoint(candidate):
                run_dirs.append(candidate)
    found = {epoch: [] for epoch in epochs}
    for run_dir in run_dirs:
        records = _run_metadata(run_dir)
        identity = next(iter(records.values()))
        if identity["training_id"] != training_id:
            continue
        _require(identity["experiment_id"] == EXPERIMENT_ID,
                 f"Bronrun hoort bij een ander experiment: {run_dir}.")
        completed = _published_epoch(records)
        for epoch in epochs:
            candidate = run_dir / "checkpoints" / f"epoch_{epoch:05d}.pt"
            marker = candidate.with_suffix(".pt.sha256")
            if not _present(candidate) and not _present(marker):
                continue
            _require(epoch <= completed,
                     f"Checkpoint epoch {epoch} is niet als voltooid gepubliceerd in {run_dir}.")
            digest = _checkpoint_digest(candidate)
            progress = records.get("progress.json", {})
            if progress.get("epoch") == epoch:
                _require(progress["checkpoint_sha256"] == digest,
                         f"Progress-SHA256 verschilt van checkpoint: {candidate}.")
            found[epoch].append((digest, candidate.resolve()))
    missing = [epoch for epoch, copies in found.items() if not copies]
    if missing:
        raise FileNotFoundError(f"Geen immutable checkpoints voor epochs {missing} met training_id={training_id} in {root}.")
    result = {}
    for epoch, copies in found.items():
        _require(len({digest for digest, _ in copies}) == 1,
                 f"Ambigue bron: verschillende checkpointbytes voor epoch {epoch}; bronmappen: "
                 + ", ".join(str(path.parent.parent) for _, path in copies))
        result[epoch] = min(path for _, path in copies)
    return result


def _json_equal(first, second):
    try:
        return json.dumps(first, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(
            second, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Checkpointconfiguratie/codehashes zijn geen geldige JSON-metadata.") from exc


def _finite(value, name, maximum=None):
    _require(type(value) in (float, int) and math.isfinite(value) and value >= 0
             and (maximum is None or value <= maximum), f"Ongeldige {name}.")
    return value


def _anchors(rows, epoch, source, from_csv=False):
    _require(isinstance(rows, list) and all(isinstance(row, Mapping) for row in rows),
             f"Ongeldige metricshistorie in {source}.")
    selected = {}
    for row in rows:
        try:
            number = int(row.get("epoch")) if from_csv else row.get("epoch")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Ongeldige metricepoch in {source}.") from exc
        if number != epoch or row.get("split") != "val" or row.get("precision") not in MX_PRECISIONS:
            continue
        precision = row["precision"]
        _require(type(number) is int and precision not in selected,
                 f"Dubbel of ongeldig {precision}-validatieanker voor epoch {epoch} in {source}.")
        try:
            count = int(row.get("num_examples")) if from_csv else row.get("num_examples")
            loss = float(row.get("loss")) if from_csv else row.get("loss")
            accuracy = float(row.get("accuracy_pct")) if from_csv else row.get("accuracy_pct")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Onleesbaar validatieanker in {source}.") from exc
        _require(type(count) is int and count == VAL_EXAMPLES and row.get("loss_kind") == "ce",
                 f"Validatieanker vereist 10.000 beelden en CE in {source}.")
        _finite(loss, f"CE in {source}")
        _finite(accuracy, f"accuracy in {source}", maximum=100)
        correct = accuracy * VAL_EXAMPLES / 100
        _require(math.isclose(correct, round(correct), rel_tol=0, abs_tol=1e-7),
                 f"Validatieaccuracy correspondeert niet met een geheel aantal juiste beelden in {source}.")
        selected[precision] = {"loss": loss, "accuracy_pct": accuracy}
    _require(set(selected) == set(MX_PRECISIONS),
             f"Niet exact drie unieke MX-validatieankers voor epoch {epoch} in {source}.")
    return selected


def load_verified_checkpoint(path, expected_epoch, reference_dir,
                             expected_training_id=DEFAULT_TRAINING_ID):
    """Load exactly once with ``weights_only=True`` and verify pinned provenance.

    The inherited artifact loader verifies the .pt SHA256 and train100 schema.
    This function adds lineage, config, 15 code hashes, dataset/calibration
    digests, finite model tensors and historical three-MX validation anchors.
    It intentionally does not require the current evaluation hardware/runtime
    to match the historical training runtime. No state or source file is changed.
    """
    _integer(expected_epoch, "verwachte epoch")
    _text(expected_training_id, "verwachte training_id")
    path = _no_links(path)
    _require(path.name == f"epoch_{expected_epoch:05d}.pt" and path.parent.name == "checkpoints",
             "Alleen het exact gevraagde immutable epochcheckpoint is toegestaan; geen best/last-alias.")
    _no_links(path.with_suffix(".pt.sha256"))
    records = _run_metadata(path.parent.parent)
    identity = next(iter(records.values()))
    _require(identity["training_id"] == expected_training_id and identity["experiment_id"] == EXPERIMENT_ID,
             "Bronrun hoort niet bij de verwachte training_id/experiment_id.")
    _require(expected_epoch <= _published_epoch(records), "Bronmetadata publiceert de gevraagde epoch nog niet.")

    reference_dir = _no_links(reference_dir)
    source = _read_json(reference_dir / "source_run.json")
    config = _read_json(reference_dir / "config_train100.json")
    code_hashes = _read_json(reference_dir / "code_hashes.json")
    dataset = _read_json(reference_dir / "dataset_manifest.json")
    calibration = _read_json(reference_dir / "fp32_calibration_manifest.json")
    _require(source.get("training_id") == expected_training_id and source.get("experiment_id") == EXPERIMENT_ID
             and config.get("experiment_id") == EXPERIMENT_ID,
             "Gebundelde referentie hoort niet bij de verwachte training_id/experiment_id.")
    _require(isinstance(source.get("epochs"), list) and expected_epoch in source["epochs"],
             "Gevraagde epoch valt buiten de gebundelde diagnosereferentie.")
    _require(len(code_hashes) == 15, "Referentie moet exact de 15 oorspronkelijke trainingscodehashes bevatten.")
    for name, digest in code_hashes.items():
        _text(name, "codebestandsnaam")
        _digest(digest)
    dataset_digest = _digest(dataset.get("index_digest"))
    calibration_digest = _digest(calibration.get("selection_digest"))
    _require(source.get("calibration_manifest_digest") == calibration_digest,
             "Kalibratiereferenties spreken elkaar tegen.")
    metrics_path = _no_links(reference_dir / "metrics.csv")
    with metrics_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reference_anchors = _anchors(list(csv.DictReader(handle)), expected_epoch, "reference/metrics.csv", True)

    # Lazy imports keep discovery usable on a machine without PyTorch installed.
    import torch
    from mxpilot.artifacts import load_checkpoint

    state = load_checkpoint(path)
    progress = records.get("progress.json", {})
    if progress.get("epoch") == expected_epoch:
        # load_checkpoint already verified the sidecar against the file bytes.
        sidecar_digest = _digest(path.with_suffix(".pt.sha256").read_text(encoding="ascii").strip())
        _require(progress["checkpoint_sha256"] == sidecar_digest,
                 "Progress-SHA256 verschilt van het geladen epochcheckpoint.")
    _require(type(state.get("epoch")) is int and state["epoch"] == expected_epoch,
             "Checkpointepoch verschilt van de gevraagde epoch.")
    _require(state.get("training_id") == expected_training_id, "Checkpoint-training_id verschilt van de bronreferentie.")
    _require(_json_equal(state.get("config"), config), "Checkpointconfiguratie verschilt van de oorspronkelijke train100-proef.")
    _require(_json_equal(state.get("code_hashes"), code_hashes), "Checkpointcodehashes verschillen van de 15 bronreferenties.")
    _require(state.get("dataset_index_digest") == dataset_digest, "Checkpoint-datasetindex/classmapping wijkt af.")
    _require(state.get("calibration_manifest_digest") == calibration_digest, "Checkpoint-kalibratieselectie wijkt af.")
    model = state.get("model")
    _require(isinstance(model, Mapping) and bool(model), "Checkpoint mist de volledige modeltoestand.")
    for name, tensor in model.items():
        _require(type(name) is str and isinstance(tensor, torch.Tensor), f"Ongeldige modeltensor: {name!r}.")
        _require(bool(torch.isfinite(tensor).all().item()), f"Niet-eindige modeltensor: {name}.")
    actual_anchors = _anchors(state.get("metrics"), expected_epoch, "checkpoint.metrics")
    for precision in MX_PRECISIONS:
        for field in ("loss", "accuracy_pct"):
            _require(math.isclose(actual_anchors[precision][field], reference_anchors[precision][field],
                                  rel_tol=0, abs_tol=1e-12),
                     f"Historisch {precision}-validatieanker ({field}) verschilt van de bronfeedback.")
    return state
