"""Artifact primitives. RNG helpers are unchanged from the verified offline run."""
from __future__ import annotations
import csv, hashlib, json, os, platform, random, shutil, sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import numpy as np
import torch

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
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)

def atomic_csv(path: Path, rows: list[dict], fieldnames):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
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


METRIC_FIELDS = ("global_epoch", "task_id", "epoch_in_task", "split", "precision", "loss", "loss_kind", "accuracy_pct", "num_examples")
TASK_FIELDS = ("global_epoch", "after_task", "epoch_in_task", "evaluated_task", "precision", "accuracy_pct", "correct", "num_examples")
TIMING_FIELDS = ("global_epoch", "task_id", "epoch_in_task", "train_seconds", "fp32_calibration_seconds", "evaluation_seconds", "evaluation_overhead_seconds", "checkpoint_seconds", "total_seconds", "num_train", "num_val", "num_calibration", "peak_cuda_allocated_mib", "peak_cuda_reserved_mib")
PREDICTION_FIELDS = ("global_epoch", "task_id", "epoch_in_task", "precision", "class_id", "predicted_count", "correct_count", "support")


def package_code_hashes(package):
    package = Path(package)
    files = [package / "run_train.py", package / "config_classil.json", package / "diagnostic_core.py",
             package / "class_order" / "tinyimagenet_class_order.json"]
    files += sorted((package / "mxpilot").rglob("*.py"))
    return {p.relative_to(package).as_posix(): sha256(p) for p in files}


def copy_run_materials(package, run_dir):
    package, run_dir = Path(package), Path(run_dir)
    shutil.copy2(package / "config_classil.json", run_dir / "config.json")
    for pattern in ("*.ipynb", "README.md", "PROTOCOL.md", "VALIDATIE.md"):
        for path in package.glob(pattern):
            shutil.copy2(path, run_dir / path.name)
    for name in ("class_order",):
        shutil.copytree(package / name, run_dir / name)
    source = run_dir / "source"
    source.mkdir()
    for name in ("run_train.py", "diagnostic_core.py", "config_classil.json", "requirements.txt", "requirements_notebook.txt"):
        shutil.copy2(package / name, source / name)
    for name in ("mxpilot", "provenance", "licenses", "class_order"):
        shutil.copytree(package / name, source / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def read_records(run_dir):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(run_dir) / "epochs").glob("epoch_*.json"))]


def write_views(run_dir):
    run_dir = Path(run_dir)
    records = read_records(run_dir)
    atomic_csv(run_dir / "metrics.csv", [row for r in records for row in r["metrics"]], METRIC_FIELDS)
    atomic_csv(run_dir / "task_metrics.csv", [row for r in records for row in r["task_metrics"]], TASK_FIELDS)
    atomic_csv(run_dir / "timing.csv", [r["timing"] for r in records], TIMING_FIELDS)
    # Full per-class counts stay in immutable epoch JSON; avoid duplicating a
    # growing 800,000-row file in every feedback package.
    return records


def feedback_bundle(run_dir):
    run_dir = Path(run_dir).expanduser().resolve()
    if not (run_dir / "run_metadata.json").exists():
        raise FileNotFoundError("Geen resultaatmap van deze proef.")
    target = run_dir / "feedback_bundle.zip"
    temporary = run_dir / "feedback_bundle.zip.tmp"
    included = []
    # An allowlist deliberately excludes checkpoints, datasets and hidden files.
    for path in sorted(run_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(run_dir)
        if any(part.startswith(".") or part in {"__pycache__", "checkpoints"} for part in rel.parts):
            continue
        if path.suffix.lower() not in {".json", ".csv", ".log", ".txt", ".md", ".py", ".ipynb"}:
            continue
        if path.stat().st_size > 32 * 2**20:
            raise ValueError(f"Onverwacht groot feedbackbestand; niets stilzwijgend uitgesloten: {rel}")
        included.append(path)
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in included:
            archive.write(path, (Path(run_dir.name) / path.relative_to(run_dir)).as_posix())
    os.replace(temporary, target)
    return target
