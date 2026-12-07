"""Run folders, epoch checkpoints and small feedback bundles.

Every run gets a fresh directory. Resume imports the selected checkpoint's
committed history into another fresh directory; earlier results stay intact.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

SCHEMA = "resnet18-tinyimagenet-mx3-train100-checkpoint-v1"
METRIC_FIELDS = ("epoch", "split", "precision", "loss", "loss_kind", "accuracy_pct", "num_examples")
EPOCH_FIELDS = ("epoch", "lr", "train_seconds", "val_seconds", "fp32_calibration_seconds", "epoch_seconds",
                "peak_cuda_allocated_mib", "peak_cuda_reserved_mib")
PREDICTION_FIELDS = ("epoch", "precision", "class_id", "predicted_count", "correct_count", "support")


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def atomic_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: list[dict], fieldnames):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def new_run_directory(run_root: Path, kind: str) -> Path:
    run_root = Path(run_root).expanduser().resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for suffix in range(1000):
        name = f"{stamp}_{kind}" + (f"_{suffix:02d}" if suffix else "")
        destination = run_root / name
        try:
            destination.mkdir()
            return destination
        except FileExistsError:
            continue
    raise RuntimeError("Geen unieke resultaatmap kunnen aanmaken.")


def package_code_hashes(package: Path) -> dict:
    files = [package / "run_train.py", package / "config_train100.json", package / "diagnostic_core.py"]
    files += sorted((package / "mxpilot").rglob("*.py"))
    return {str(path.relative_to(package)).replace("\\", "/"): sha256(path) for path in files}


def copy_run_materials(package: Path, run_dir: Path):
    # The notebook beside metrics.csv can run without code, dataset or GPU.
    for pattern in ("*.ipynb", "README.md", "PROTOCOL.md", "CODEWIJZIGINGEN.md"):
        for path in package.glob(pattern):
            if path.suffix == ".ipynb":
                notebook = json.loads(path.read_text(encoding="utf-8"))
                replacements = 0
                for cell in notebook["cells"]:
                    source_text = "".join(cell.get("source", []))
                    marker = "RECORDED_RUN_DIR = None"
                    if marker in source_text:
                        replacements += source_text.count(marker)
                        source_text = source_text.replace(
                            marker, "RECORDED_RUN_DIR = Path(" + json.dumps(str(run_dir)) + ")")
                        cell["source"] = source_text.splitlines(keepends=True)
                if replacements != 1:
                    raise ValueError("Notebooktemplate mist de unieke runmap-instelling.")
                atomic_json(run_dir / path.name, notebook)
            else:
                shutil.copy2(path, run_dir / path.name)
    source = run_dir / "source"
    source.mkdir()
    for name in ("run_train.py", "config_train100.json", "diagnostic_core.py", "requirements.txt", "requirements_notebook.txt"):
        path = package / name
        if path.exists():
            shutil.copy2(path, source / name)
    for name in ("mxpilot", "provenance", "licenses"):
        path = package / name
        if path.exists():
            shutil.copytree(path, source / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def capture_rng() -> dict:
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {"name": state[0], "keys": state[1].tolist(), "position": state[2],
                  "has_gauss": state[3], "cached_gaussian": state[4]},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n["name"], np.array(n["keys"], dtype=np.uint32),
                         n["position"], n["has_gauss"], n["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"] and torch.cuda.is_available():
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("Aantal CUDA-devices verschilt van het resumecheckpoint.")
        torch.cuda.set_rng_state_all([v.cpu() for v in state["torch_cuda"]])


def environment(device: torch.device) -> dict:
    import torchvision
    result = {
        "python": sys.version, "python_executable": sys.executable,
        "platform": platform.platform(), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "numpy": str(np.__version__),
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "device": str(device), "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result.update(gpu_name=props.name, gpu_total_memory_mib=props.total_memory / 2**20,
                      gpu_compute_capability=list(torch.cuda.get_device_capability(device)))
    return result


def save_checkpoint(path: Path, state: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Een epochcheckpoint wordt nooit overschreven: {path}")
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    path.with_suffix(path.suffix + ".sha256").write_text(sha256(path) + "\n", encoding="ascii")


def copy_checkpoint(source: Path, destination: Path):
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)
    shutil.copyfile(source.with_suffix(source.suffix + ".sha256"),
                    destination.with_suffix(destination.suffix + ".sha256"))


def load_checkpoint(path: Path) -> dict:
    path = Path(path).expanduser().resolve()
    marker = path.with_suffix(path.suffix + ".sha256")
    if not path.is_file() or not marker.is_file():
        raise FileNotFoundError("Een volledig .pt-checkpoint met bijbehorende .pt.sha256 is vereist.")
    if sha256(path) != marker.read_text(encoding="ascii").strip():
        raise ValueError("Checkpoint-checksum klopt niet; hervatten afgebroken.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("schema") != SCHEMA:
        raise ValueError("Dit is geen checkpoint van deze ResNet/Tiny ImageNet-proef van 100 epochs; pilotcheckpoints zijn niet hervatbaar in dit protocol.")
    return state


def write_history(run_dir, metrics, epochs, predictions):
    atomic_csv(run_dir / "metrics.csv", metrics, METRIC_FIELDS)
    atomic_csv(run_dir / "epochs.csv", epochs, EPOCH_FIELDS)
    atomic_csv(run_dir / "prediction_counts.csv", predictions, PREDICTION_FIELDS)


def feedback_bundle(run_dir: Path) -> Path:
    run_dir = Path(run_dir).expanduser().resolve()
    if not (run_dir / "run_report.json").is_file():
        raise FileNotFoundError("Geen run_report.json in deze resultaatmap.")
    destination = run_dir / "feedback_bundle.zip"
    temporary = run_dir / "feedback_bundle.zip.tmp"
    allowed = {".json", ".csv", ".log", ".txt", ".md", ".ipynb", ".py", ".png", ".pdf"}
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(run_dir.rglob("*")):
            relative = path.relative_to(run_dir)
            if (not path.is_file() or path.is_symlink() or path.suffix.lower() not in allowed
                    or any(x in {"checkpoints", "__pycache__", ".ipynb_checkpoints"} for x in relative.parts)):
                continue
            archive.write(path, arcname=str(Path(run_dir.name) / relative))
    os.replace(temporary, destination)
    return destination
