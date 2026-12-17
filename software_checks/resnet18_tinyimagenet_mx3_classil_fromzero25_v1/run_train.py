#!/usr/bin/env python3
"""Fresh class-incremental experiment: start at zero, then aligned 25-epoch blocks."""
from __future__ import annotations
import argparse, hashlib, json, logging, os, random, signal, sys, time, traceback
from pathlib import Path
PACKAGE = Path(__file__).resolve().parent
CONFIG_DIGEST = "1ba150292b7077c3d4cf6281c8f0661cba818d4539ff1c0a6316da290f0b2e8c"

def project_root():
    if PACKAGE.parent.name.lower() == "software_checks":
        return PACKAGE.parent.parent
    return Path.cwd()

def resolve_device(requested: str):
    """Resolve auto/bare cuda to an indexed device before calling set_device.

    torch.device('cuda') has index=None. torch.cuda.set_device requires an
    explicit index, even when only one GPU is available. Keep the current
    CUDA device for auto/bare cuda; preserve an explicitly selected cuda:N.
    """
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Deze proef ondersteunt CPU en CUDA.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is niet beschikbaar in deze Pythonomgeving. Gebruik de bestaande .venv-train met CUDA-PyTorch.")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    return device

def make_logger(run_dir):
    logger = logging.getLogger("mxpilot")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(run_dir / "console.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

def optimizer_for(model, config):
    import torch
    return torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                           momentum=config["momentum"], weight_decay=config["weight_decay"],
                           nesterov=config["nesterov"])

def reported_model_manifest(model):
    """Keep the retained base class distinct from this experiment's FP32 route."""
    manifest = model.manifest()
    manifest["base_model_fp32_route"] = manifest["fp32_eval"]
    manifest["fp32_eval"] = "G(W)_without_MX_with_isolated_posthoc_BN_calibration_E4M3_affine"
    manifest["fp32_eval_runner"] = "mxpilot.full_eval.evaluate_epoch"
    return manifest

def memory_stats(device):
    import torch
    if device.type != "cuda":
        return {"peak_cuda_allocated_mib": None, "peak_cuda_reserved_mib": None}
    return {"peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20}

def quick_check(model, optimizer, device, batch_size):
    """One real-model update and all four evaluation routes on synthetic data."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from mxpilot.engine import train_step
    from mxpilot.full_eval import evaluate_epoch
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    images = torch.randn(batch_size, 3, 64, 64, device=device)
    targets = torch.arange(batch_size, device=device) % 200
    initial = {name: value.detach().clone() for name, value in model.named_parameters()}
    model.set_precision("E4M3")
    model.train()
    rows, checks = train_step(model, optimizer, images, targets)
    changed = [name for name, value in model.named_parameters() if not torch.equal(initial[name], value)]
    del initial
    if not changed:
        raise RuntimeError("Geen parameterwijziging in de synthetische SGD-controle.")
    bn_counts = {n: int(v) for n, v in model.state_dict().items() if n.endswith("num_batches_tracked")}
    if not bn_counts or any(v != 1 for v in bn_counts.values()):
        raise RuntimeError("Iedere actieve BN-bank moet precies eenmaal bijgewerkt zijn.")
    # Full snapshot only in this short check. Epoch evaluation also guards tensor versions.
    before_eval = {n: t.detach().clone() for n, t in model.state_dict().items()}
    # Distinct synthetic calibration and validation batches; neither is research data.
    validation = TensorDataset(images.detach().cpu(), targets.detach().cpu())
    calibration = TensorDataset(torch.randn(batch_size, 3, 64, 64), torch.arange(batch_size) % 200)
    loader = DataLoader(validation, batch_size=batch_size, shuffle=False)
    def calibration_factory():
        return DataLoader(calibration, batch_size=batch_size, shuffle=False)
    eval_rows, _, _, eval_audit, _ = evaluate_epoch(
        model, loader, device, epoch=0, calibration_loader_factory=calibration_factory, log=lambda _: None)
    if any(not torch.equal(t, model.state_dict()[n]) for n, t in before_eval.items()):
        raise RuntimeError("De vier evaluaties hebben modeltoestand gewijzigd.")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {"status": "PASS", "input": "synthetic_random_images_not_research_data",
            "batch_size": batch_size, "model": reported_model_manifest(model),
            "elapsed_seconds": time.perf_counter() - started, "training": rows,
            "evaluation": eval_rows, "checks": checks, "changed_parameter_tensors": len(changed),
            "bn_banks_updated_once": True, "evaluation_state_unchanged": True,
            "fp32_evaluation_audit": eval_audit,
            "fp32_no_training_pass": True, "memory": memory_stats(device),
            "accuracy_threshold_for_PASS": None}

class StopAfterEpoch:
    def __init__(self, log):
        self.requested = False
        self.previous = None
        self.log = log

    def handler(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        self.log("Stop gevraagd: deze epoch wordt afgewerkt en opgeslagen. Nogmaals Ctrl+C stopt onmiddellijk.")

    def __enter__(self):
        self.previous = signal.signal(signal.SIGINT, self.handler)
        return self

    def __exit__(self, *args):
        signal.signal(signal.SIGINT, self.previous)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="MX3 Class-IL vanaf nul: start met epochs 1–25 en vervolg tot elke volgende 25-epochgrens.")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--data-root", type=Path, default=project_root() / "data" / "tiny-imagenet-200")
    common.add_argument("--run-root", type=Path, default=project_root() / "mx_runs" / "resnet18_tinyimagenet_mx3_classil_fromzero25")
    common.add_argument("--workers", type=int, default=2)
    common.add_argument("--cpu-threads", type=int, default=4)
    common.add_argument("--print-every", type=int, default=50)
    common.add_argument("--download", action="store_true", help="Alleen indien de bestaande dataset ontbreekt.")
    check = commands.add_parser("check", parents=[common], help="Datasplits en één synthetische technische modelstap controleren.")
    check.add_argument("--check-batch-size", type=int, choices=(2, 32), default=32)
    commands.add_parser("start", parents=[common], help="Nieuw model en nieuwe resultaatmap: epochs 1–25 van taak 1.")
    resume = commands.add_parser("next", aliases=["resume"], parents=[common], help="Hervat deze nieuwe trainingslijn tot de eerstvolgende grens van 25.")
    choice = resume.add_mutually_exclusive_group(required=False)
    choice.add_argument("--latest", action="store_true")
    choice.add_argument("--run-dir", type=Path, help="Bestaande resultaatmap van deze proef.")
    status = commands.add_parser("status", help="Toon opgeslagen voortgang; start geen training.")
    status.add_argument("--run-root", type=Path, default=project_root() / "mx_runs" / "resnet18_tinyimagenet_mx3_classil_fromzero25")
    status.add_argument("--run-dir", type=Path)
    feedback = commands.add_parser("feedback", help="Compacte feedback zonder dataset of gewichten opnieuw bundelen.")
    feedback.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.epochs_per_run = 25
    if args.command in {"next", "resume"}:
        args.command = "resume"
        args.latest = args.run_dir is None
    return args


def setup_runtime(args):
    import numpy as np
    import torch
    from mxpilot import artifacts as a
    config = json.loads((PACKAGE / "config_classil.json").read_text(encoding="utf-8"))
    if a.canonical_digest(config) != CONFIG_DIGEST:
        raise ValueError("Configuratie wijkt af van het afgesproken Class-IL-protocol.")
    if args.workers < 0 or args.cpu_threads < 1 or args.print_every < 1:
        raise ValueError("Ongeldig aantal workers, CPU-threads of printinterval.")
    if getattr(args, "epochs_per_run", 25) != 25:
        raise ValueError("Deze proef gebruikt vaste grenzen van 25 epochs.")
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = config["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(False)
    return config, device


def runtime_contract(args, device):
    from mxpilot import artifacts as a
    env = a.environment(device)
    keys = ("torch", "torchvision", "numpy", "cuda_runtime", "cudnn", "gpu_name", "gpu_compute_capability")
    return {"workers": args.workers, "device": str(device), "cpu_threads": args.cpu_threads,
            "python_version": list(sys.version_info[:3]), **{k: env.get(k) for k in keys}}


def add_coordinates(rows, global_epoch, task_id, epoch_in_task):
    return [{"global_epoch": global_epoch, "task_id": task_id, "epoch_in_task": epoch_in_task,
             **{k: v for k, v in row.items() if k != "epoch"}} for row in rows]


def per_task_metrics(predictions, global_epoch, task_id, epoch_in_task):
    from mxpilot.engine import EVAL_PRECISIONS
    result = []
    for precision in EVAL_PRECISIONS:
        selected = [r for r in predictions if r["precision"] == precision]
        if len(selected) != 200 or {r["class_id"] for r in selected} != set(range(200)):
            raise ValueError("Evaluatie moet alle 200 outputklassen rapporteren.")
        if any(r["support"] for r in selected if r["class_id"] >= task_id * 20):
            raise ValueError("Toekomstige validatiebeelden in de evaluatie.")
        for seen in range(1, task_id + 1):
            subset = [r for r in selected if (seen - 1) * 20 <= r["class_id"] < seen * 20]
            support = sum(r["support"] for r in subset)
            correct = sum(r["correct_count"] for r in subset)
            if support != 1000:
                raise ValueError("Iedere geleerde taak moet precies 1.000 validatiebeelden bevatten.")
            result.append({"global_epoch": global_epoch, "after_task": task_id,
                           "epoch_in_task": epoch_in_task, "evaluated_task": seen,
                           "precision": precision, "accuracy_pct": 100.0 * correct / support,
                           "correct": correct, "num_examples": support})
    return result


def update_status(run_dir, config, completed, status, *, planned_stop=None, error=None):
    from mxpilot import artifacts as a
    from mxpilot.cl_checkpoint import coordinates
    current_task, current_epoch = coordinates(completed) if completed else (1, 0)
    next_task, next_epoch = coordinates(completed + 1) if completed < 1000 else (None, None)
    report = {"run_id": run_dir.name, "status": status, "updated_utc": a.utc_now(),
              "completed_global_epochs": completed, "current_task": current_task,
              "epoch_in_task": current_epoch, "next_task": next_task, "next_epoch_in_task": next_epoch,
              "target_tasks": config["num_tasks"], "target_epochs_per_task": config["epochs_per_task"],
              "planned_stop_global_epoch": planned_stop, "error": error,
              "class_il_output_policy": config["classifier_policy"],
              "fp32_label": "G(W) + eigen BN-kalibratie op alleen huidige taak"}
    a.atomic_json(run_dir / "status.json", report)
    a.atomic_json(run_dir / "run_report.json", report)
    return report


def next_instructions(args, run_dir, completed):
    from mxpilot.cl_checkpoint import block_end, coordinates
    quote = lambda value: "'" + str(value).replace("'", "''") + "'"
    if completed == 1000:
        text = "VOLLEDIGE TRAINING KLAAR: 1.000/1.000 epochs.\n"
    else:
        target = block_end(completed)
        task, first = coordinates(completed + 1)
        _, last = coordinates(target)
        text = (f"Opgeslagen: {completed}/1.000 epochs. De computer mag nu worden uitgezet.\n"
                f"Volgend blok: taak {task}, epochs {first}–{last} ({target - completed} extra).\n"
                f"& {quote(sys.executable)} {quote(PACKAGE / 'run_train.py')} next "
                f"--run-dir {quote(run_dir)} --data-root {quote(args.data_root.resolve())} --device {args.device} "
                f"--workers {args.workers} --cpu-threads {args.cpu_threads}\n")
    (run_dir / "VOLGENDE_STAP.txt").write_text(text, encoding="utf-8")


def check_run(args, config, device, run_dir, logger):
    from mxpilot import artifacts as a, cl_data
    from mxpilot.data import prepare_dataset
    from mxpilot.model import ResNet18MX
    logger.info("Bestaande dataset, klassevolgorde en kalibratieselectie controleren.")
    dataset = prepare_dataset(args.data_root, download=args.download)
    task = cl_data.build_task_data(args.data_root, 1)
    model = ResNet18MX(num_classes=200).to(device)
    optimizer = optimizer_for(model, config)
    logger.info("Synthetische controle met batch %d; start maakt daarna een nieuw model aan.", args.check_batch_size)
    check = quick_check(model, optimizer, device, args.check_batch_size)
    check.update(dataset=dataset, task=task.manifest,
                 class_order_sha256=task.manifest["class_order_sha256"],
                 research_dataset_training_performed=False, synthetic_optimizer_updates=1,
                 start_uses_fresh_initialization=True)
    a.atomic_json(run_dir / "check_report.json", check)
    a.atomic_json(run_dir / "fp32_calibration_task_01.json", task.calibration_manifest)
    logger.info("CHECK GESLAAGD. Dit zijn technische controles, geen gemeten onderzoeksaccuracies.")
    return check


def training_run(args, config, device, run_dir, logger):
    import torch
    from mxpilot import artifacts as a, cl_data, cl_checkpoint as cp
    from mxpilot.data import prepare_dataset
    from mxpilot.model import ResNet18MX
    from mxpilot.engine import train_epoch
    from mxpilot.full_eval import evaluate_epoch
    from functools import partial

    code_hashes = a.package_code_hashes(PACKAGE)
    runtime = runtime_contract(args, device)
    logger.info("Datasetmetadata controleren; vaste Mammoth-volgorde en 200 uitgangen.")
    dataset = prepare_dataset(args.data_root, download=args.download)
    bases = cl_data.make_base_datasets(args.data_root)
    completed, calibration_digests = 0, {}
    checkpoint = state = None
    if args.command == "resume":
        checkpoint, state, incomplete = cp.find_checkpoint(run_dir)
        cp.validate_resume(state, config, code_hashes, runtime,
                           dataset["index_digest"], config["class_order_sha256"])
        completed = state["completed_global_epochs"]
        calibration_digests = state["calibration_digests"].copy()
        if incomplete:
            a.atomic_json(run_dir / f"recovery_{a.utc_now().replace(':', '-')}.json", incomplete)
            logger.warning("Onvolledige inactieve checkpointbestanden gevonden; actief checkpoint is volledig gecontroleerd.")
        cp.recover_measurements(run_dir, checkpoint, state)

    # Preserve the original dataset/provenance record, also after a rejected
    # resume. New path locations can be recorded separately after validation.
    if not (run_dir / "dataset_manifest.json").exists():
        a.atomic_json(run_dir / "dataset_manifest.json", dataset)
    elif json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))["index_digest"] != dataset["index_digest"]:
        raise ValueError("Bestaand datasetmanifest spreekt de actuele dataset tegen.")

    # Never bootstrap from the offline all-class experiment or a check run.
    model = ResNet18MX(num_classes=200).to(device)
    optimizer = optimizer_for(model, config)
    if state is not None:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        a.restore_rng(state["rng"])
        logger.info("Hervat dezelfde trainingslijn na globale epoch %d.", completed)
    a.atomic_json(run_dir / "model_manifest.json", reported_model_manifest(model))
    del state
    count = config["block_epochs"] if args.command == "resume" else config["initial_block_epochs"]
    stop_epoch = cp.block_end(completed, count)
    if args.command != "resume" and (completed, stop_epoch) != (0, 25):
        raise RuntimeError("De eerste opdracht moet vanaf nul uitsluitend epochs 1–25 uitvoeren.")
    update_status(run_dir, config, completed, "running", planned_stop=stop_epoch)
    task_id, _ = cp.coordinates(completed + 1)
    task = cl_data.build_task_data(args.data_root, task_id, base_datasets=bases)
    cal_digest = task.calibration_manifest["selection_digest"]
    if str(task_id) in calibration_digests and calibration_digests[str(task_id)] != cal_digest:
        raise ValueError("Kalibratieselectie verschilt van het checkpoint.")
    calibration_digests[str(task_id)] = cal_digest
    # Per-task selections are immutable, including on resume.
    for name, value in ((f"task_{task_id:02d}_manifest.json", task.manifest),
                        (f"fp32_calibration_task_{task_id:02d}.json", task.calibration_manifest)):
        target = run_dir / name
        if target.exists():
            old = json.loads(target.read_text(encoding="utf-8"))
            # Absolute root relocation is allowed only if index/selection digests
            # stay unchanged; the original manifest remains untouched.
            key = "selection_digest" if "calibration" in name else "train_index_digest"
            if old[key] != value[key]:
                raise ValueError(f"Bestaande selectie verschilt: {name}")
        else:
            a.atomic_json(target, value)
    calibration_factory = partial(cl_data.make_calibration_loader, task,
                                  batch_size=32, workers=args.workers, pin_memory=device.type == "cuda")
    logger.info("Taak %d/10: labels %d–%d; 10.000 train, %d val, 1.000 FP32-kalibratiebeelden.",
                task_id, (task_id - 1) * 20, task_id * 20 - 1, len(task.val))
    logger.info("Dit blok: globale epochs %d–%d. SGD lr=0.03; MX3/distillatie ongewijzigd.", completed + 1, stop_epoch)
    requested_stop = False
    with StopAfterEpoch(logger.info) as stop:
        for global_epoch in range(completed + 1, stop_epoch + 1):
            this_task, epoch_in_task = cp.coordinates(global_epoch)
            if this_task != task_id:
                raise RuntimeError("Een blok mag niet over een taakgrens lopen.")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            train_loader, val_loader = cl_data.make_task_loaders(
                task, batch_size=32, workers=args.workers, global_epoch=global_epoch,
                seed=config["seed"], pin_memory=device.type == "cuda")
            logger.info("Taak %d, epoch %d/100 (globaal %d/1000).", task_id, epoch_in_task, global_epoch)
            train_rows, train_seconds, checks = train_epoch(
                model, optimizer, train_loader, device, global_epoch,
                log=logger.info, print_every=args.print_every)
            if checks["optimizer_steps"] != 313:
                raise RuntimeError("Huidige taak moet 313 optimizerstappen per epoch opleveren.")
            val_rows, val_seconds, predictions, audit, fp32_bn = evaluate_epoch(
                model, val_loader, device, global_epoch,
                calibration_loader_factory=calibration_factory, log=logger.info)
            task_rows = per_task_metrics(predictions, global_epoch, task_id, epoch_in_task)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            record = {
                "schema": cp.SCHEMA, "run_id": run_dir.name, "global_epoch": global_epoch,
                "task_id": task_id, "epoch_in_task": epoch_in_task,
                "metrics": add_coordinates(train_rows + val_rows, global_epoch, task_id, epoch_in_task),
                "task_metrics": task_rows,
                "predictions": add_coordinates(predictions, global_epoch, task_id, epoch_in_task),
                "training_checks": checks, "fp32_evaluation_audit": audit,
                "calibration_manifest_digest": cal_digest,
                "timing": {"global_epoch": global_epoch, "task_id": task_id, "epoch_in_task": epoch_in_task,
                           "train_seconds": train_seconds,
                           "fp32_calibration_seconds": audit["calibration_seconds"],
                           "evaluation_seconds": val_seconds,
                           "evaluation_overhead_seconds": max(0.0, audit["total_seconds"] - audit["calibration_seconds"] - val_seconds),
                           "checkpoint_seconds": None, "total_seconds": None,
                           "num_train": len(task.train), "num_val": len(task.val),
                           "num_calibration": len(task.calibration), **memory_stats(device)},
            }
            state = {"schema": cp.SCHEMA, "config": config, "code_hashes": code_hashes,
                     "runtime": runtime, "dataset_index_digest": dataset["index_digest"],
                     "class_order_sha256": config["class_order_sha256"], "run_id": run_dir.name,
                     "completed_global_epochs": global_epoch, "task_id": task_id,
                     "epoch_in_task": epoch_in_task, "optimizer_steps_total": global_epoch * 313,
                     "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": a.capture_rng(),
                     "calibration_digests": calibration_digests,
                     "fp32_eval_state": {"policy": config["fp32_eval_policy"], "bn_state": fp32_bn,
                                         "calibration_manifest_digest": cal_digest},
                     "epoch_record": record}
            checkpoint_started = time.perf_counter()
            checkpoint = run_dir / "checkpoints" / f"rolling_{global_epoch % 2}.pt"
            cp.save_checkpoint(checkpoint, state)
            cp.archive_if_needed(run_dir, checkpoint, global_epoch)
            record["timing"]["checkpoint_seconds"] = time.perf_counter() - checkpoint_started
            record["timing"]["total_seconds"] = time.perf_counter() - started
            cp.write_epoch_record(run_dir, record)
            cp.publish_progress(run_dir, checkpoint, state)
            completed = global_epoch
            del state
            update_status(run_dir, config, completed, "running", planned_stop=stop_epoch)
            a.write_views(run_dir)
            logger.info("Epoch opgeslagen. Val over %d geleerde klassen: %s", 20 * task_id,
                        "; ".join(f"{r['precision']}={r['accuracy_pct']:.2f}%" for r in val_rows))
            for handler in logger.handlers:
                handler.flush()
            if stop.requested or (run_dir / "STOP_AFTER_EPOCH").exists():
                requested_stop = True
                break
    status = "completed" if completed == 1000 else "stopped_after_epoch" if requested_stop else "stopped_after_block"
    update_status(run_dir, config, completed, status, planned_stop=stop_epoch)
    next_instructions(args, run_dir, completed)
    a.write_views(run_dir)
    logger.info("BLOK KLAAR: %d/1000 epochs. Zie VOLGENDE_STAP.txt en de notebook in deze runmap.", completed)


def main(argv=None):
    args = arguments(argv)
    from mxpilot import artifacts as a, cl_checkpoint as cp
    if args.command == "feedback":
        with cp.RunLock(args.run_dir):
            print(a.feedback_bundle(args.run_dir))
        return 0
    if args.command == "status":
        run_dir = args.run_dir.resolve() if args.run_dir else cp.latest_run(args.run_root)
        metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
        if metadata.get("schema") != cp.SCHEMA or metadata.get("kind") != "training":
            raise ValueError("Deze map hoort niet bij de nieuwe proef vanaf nul.")
        path = run_dir / "progress.json"
        completed = json.loads(path.read_text(encoding="utf-8"))["completed_global_epochs"] if path.exists() else 0
        print(f"Trainingsmap: {run_dir}\nGepubliceerd: {completed}/1000 epochs.")
        if completed == 1000:
            print("VOLLEDIGE TRAINING KLAAR.")
        else:
            target = cp.block_end(completed)
            task, first = cp.coordinates(completed + 1)
            _, last = cp.coordinates(target)
            print(f"Volgend blok: taak {task}, epochs {first}–{last}; {target - completed} extra.")
        return 0
    run_dir, logger = None, None
    config, device = setup_runtime(args)
    if args.command == "resume":
        run_dir = cp.latest_run(args.run_root) if args.latest else args.run_dir.resolve()
        metadata = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
        if metadata.get("schema") != cp.SCHEMA or metadata.get("kind") != "training":
            raise ValueError("Hervat uitsluitend een training van deze nieuwe proef vanaf nul; oudere runs blijven afzonderlijk.")
    else:
        kind = "check" if args.command == "check" else "training"
        run_dir = a.new_run_directory(args.run_root, kind)
        a.copy_run_materials(PACKAGE, run_dir)
        a.atomic_json(run_dir / "run_metadata.json", {"schema": cp.SCHEMA, "kind": kind,
            "run_id": run_dir.name, "created_utc": a.utc_now(), "initialization": "fresh_random_no_pretraining",
            "initialization_seed": config["seed"], "starting_global_epoch": 0,
            "initial_checkpoint": None, "history_imported": False})
    with cp.RunLock(run_dir):
        logger = make_logger(run_dir)
        a.atomic_json(run_dir / "environment_latest.json", a.environment(device))
        if not (run_dir / "environment_initial.json").exists():
            a.atomic_json(run_dir / "environment_initial.json", a.environment(device))
        logger.info("Resultaatmap: %s", run_dir)
        try:
            if args.command == "check":
                check_run(args, config, device, run_dir, logger)
            else:
                training_run(args, config, device, run_dir, logger)
        except BaseException as exc:
            failure = {"time": a.utc_now(), "type": type(exc).__name__, "message": str(exc),
                       "traceback": traceback.format_exc(), "fp32_evaluation_audit": getattr(exc, "full_eval_audit", None)}
            a.atomic_json(run_dir / f"error_{a.utc_now().replace(':', '-')}.json", failure)
            logger.error("Run gestopt: %s. Voltooide epochmetingen blijven behouden.", exc)
            progress = run_dir / "progress.json"
            completed = json.loads(progress.read_text()).get("completed_global_epochs", 0) if progress.exists() else 0
            if args.command != "check":
                update_status(run_dir, config, completed, "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
            try:
                if (run_dir / "epochs").exists():
                    a.write_views(run_dir)
                a.feedback_bundle(run_dir)
            except Exception as bundle_error:
                logger.error("Feedback kon niet worden gemaakt: %s", bundle_error)
            return 130 if isinstance(exc, KeyboardInterrupt) else 1
        bundle = a.feedback_bundle(run_dir)
        logger.info("Feedbackbundel: %s", bundle)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FOUT: {exc}", file=sys.stderr)
        raise SystemExit(1)
