#!/usr/bin/env python3
"""Windows-friendly entry point: check, run, resume, feedback."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import signal
import sys
import time
import traceback
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
NOTEBOOK = "ResNet18_TinyImageNet_MX3_train100_analyse.ipynb"
# Canonical JSON digest of the complete, agreed fixed training contract. Reject a
# descriptive field edit that would otherwise not alter hard-coded behavior.
CONFIG_DIGEST = "5cc895590976ae87b8d687fcc60d232fcb9793b38b78035d1401a34d3fcb0c1e"


def project_root():
    if PACKAGE.parent.name.lower() == "software_checks":
        return PACKAGE.parent.parent
    return Path.cwd()


def arguments():
    parser = argparse.ArgumentParser(description="100 epochs in blokken van vijf: ResNet-18, Tiny ImageNet, MX3 x64.")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="cuda:0", help="cuda:0 (standaard), cuda:N, cpu of auto")
    common.add_argument("--run-root", type=Path,
                        default=project_root() / "mx_runs" / "resnet18_tinyimagenet_mx3_train100")
    common.add_argument("--cpu-threads", type=int, default=4)
    check = commands.add_parser("check", parents=[common], help="Korte synthetische technische controle.")
    check.add_argument("--check-batch-size", type=int, choices=(2, 32), default=32,
                       help="32 voor de laptopcontrole; 2 uitsluitend voor een kleine CPU-codecontrole.")
    for name in ("run", "resume"):
        sub = commands.add_parser(name, parents=[common], help="Start vanaf nul; eerste vijf epochs" if name == "run" else "Hervat voor vijf extra epochs in een nieuwe map")
        sub.add_argument("--data-root", type=Path, default=project_root() / "data" / "tiny-imagenet-200")
        sub.add_argument("--download", action="store_true", help="Download ontbrekende officiële dataset.")
        sub.add_argument("--workers", type=int, default=2)
        sub.add_argument("--print-every", type=int, default=50)
        sub.add_argument("--epochs-per-run", type=int, default=5,
                         help="Aantal extra epochs in dit blok (standaard 5); totaal maximaal 100.")
        if name == "resume":
            selection = sub.add_mutually_exclusive_group(required=True)
            selection.add_argument("--checkpoint", type=Path, help="Expliciet volledig train100-checkpoint.")
            selection.add_argument("--latest", action="store_true", help="Zoek de hoogste veilige epoch in deze run-root.")
    feedback = commands.add_parser("feedback", help="Maak feedback_bundle.zip opnieuw, bv. na notebookuitvoering.")
    feedback.add_argument("--run-dir", type=Path, required=True)
    return parser.parse_args()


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


def setup_runtime(args):
    import numpy as np
    import torch
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads moet positief zijn.")
    if getattr(args, "workers", 0) < 0 or getattr(args, "print_every", 1) < 1:
        raise ValueError("Ongeldig aantal workers of printinterval.")
    if not 1 <= getattr(args, "epochs_per_run", 5) <= 100:
        raise ValueError("--epochs-per-run moet tussen 1 en 100 liggen.")
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    config = json.loads((PACKAGE / "config_train100.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    if digest != CONFIG_DIGEST:
        raise ValueError("Het configuratiebestand wijkt af van het vaste train100-protocol.")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = config["cudnn_benchmark"]
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(False)
    return config, device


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


def resume_runtime(args, device):
    """Record numerical/augmentation settings whose change prevents resume."""
    from mxpilot import artifacts as a
    environment = a.environment(device)
    return {"workers": args.workers, "device_type": device.type,
            "cpu_threads": args.cpu_threads, "torch": environment["torch"],
            "torchvision": environment["torchvision"],
            "cuda_runtime": environment["cuda_runtime"], "gpu_name": environment.get("gpu_name")}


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


def write_next_step(args, run_dir, report):
    """Record an explicit, reusable PowerShell recovery command."""
    from mxpilot import artifacts as a
    def quoted(value):
        return "'" + str(value).replace("'", "''") + "'"
    completed = report.get("last_completed_epoch", 0)
    checkpoint = run_dir / "checkpoints" / f"epoch_{completed:05d}.pt"
    marker = checkpoint.with_suffix(".pt.sha256")
    if report.get("status") == "completed":
        text = "Training voltooid: epoch 100. Open de analysenotebook in deze resultaatmap.\n"
    elif completed >= 100:
        text = "Epoch 100 is opgeslagen; controleer de foutmelding voor de aanvullende uitvoerbestanden. Er zijn geen extra trainingsepochs nodig.\n"
    elif checkpoint.is_file() and marker.is_file() and a.sha256(checkpoint) == marker.read_text(encoding="ascii").strip():
        command = " ".join([
            "&", quoted(sys.executable), quoted(PACKAGE / "run_train.py"), "resume",
            "--checkpoint", quoted(checkpoint),
            "--run-root", quoted(Path(args.run_root).resolve()),
            "--data-root", quoted(Path(args.data_root).resolve()),
            "--device", quoted(args.device), "--workers", str(args.workers),
            "--cpu-threads", str(args.cpu_threads), "--epochs-per-run", str(args.epochs_per_run),
        ])
        text = (f"Proces gestopt; laatste complete epoch: {report.get('last_completed_epoch', 0)}/100.\n"
                "De pc mag uit zodra de terminalprompt terug is.\n"
                "Hervat later met deze PowerShell-opdracht:\n\n" + command + "\n")
        report["next_command_powershell"] = command
    else:
        return
    (run_dir / "VOLGENDE_STAP.txt").write_text(text, encoding="utf-8")


def restore_previous_best(source_checkpoint, run_dir, best_epoch, config, code_hashes,
                          dataset_digest, training_id, metrics, logger, report):
    """An optional damaged best alias must not block a healthy continuation."""
    from mxpilot import artifacts as a
    previous_dir = source_checkpoint.parent
    if previous_dir.name == "checkpoints":
        previous_dir = previous_dir.parent
    candidates = [previous_dir / "checkpoints" / f"epoch_{best_epoch:05d}.pt",
                  previous_dir / "best_E4M3_checkpoint.pt"]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            candidate = a.load_checkpoint(path)
            compatible = (candidate["epoch"] == best_epoch and candidate["config"] == config
                          and candidate["code_hashes"] == code_hashes
                          and candidate.get("training_id") == training_id
                          and candidate["dataset_index_digest"] == dataset_digest
                          and candidate["metrics"] == [r for r in metrics if r["epoch"] <= best_epoch])
        except Exception as exc:
            message = f"Optioneel best-checkpoint niet bruikbaar: {path}: {type(exc).__name__}: {exc}"
            logger.warning(message)
            report.setdefault("warnings", []).append(message)
            continue
        if compatible:
            a.copy_checkpoint(path, run_dir / "best_E4M3_checkpoint.pt")
            return True
    message = "Het historische beste E4M3-checkpoint is niet beschikbaar; zijn metrics blijven behouden en de training hervat vanuit het geldige geselecteerde checkpoint."
    logger.warning(message)
    report.setdefault("warnings", []).append(message)
    return False


def training_run(args, config, device, model, optimizer, run_dir, logger, report):
    import torch
    from torch.utils.data import DataLoader
    from mxpilot.data import prepare_dataset, make_loaders, _seed_worker
    from mxpilot.engine import train_epoch
    from mxpilot.full_eval import make_calibration_dataset, evaluate_epoch
    from mxpilot.continuation import block_end, write_progress, validate_resume
    from mxpilot import artifacts as a

    source = a.load_checkpoint(args.checkpoint) if args.command == "resume" else None
    code_hashes = a.package_code_hashes(PACKAGE)
    runtime = resume_runtime(args, device)
    if source is not None:
        validate_resume(source, config, code_hashes, runtime)
    logger.info("Dataset controleren%s.", " en zo nodig downloaden" if args.download else "")
    dataset = prepare_dataset(args.data_root, download=args.download)
    if source is not None:
        validate_resume(source, config, code_hashes, runtime, dataset["index_digest"])
    a.atomic_json(run_dir / "dataset_manifest.json", dataset)
    report["data"] = dataset
    calibration_config = config["fp32_calibration"]
    calibration_dataset, calibration_manifest = make_calibration_dataset(
        args.data_root, per_class=calibration_config["per_class"], seed=calibration_config["seed"])
    calibration_digest = calibration_manifest["selection_digest"]
    if source is not None and source.get("calibration_manifest_digest") != calibration_digest:
        raise ValueError("FP32-kalibratieselectie verschilt van het checkpoint.")
    a.atomic_json(run_dir / "fp32_calibration_manifest.json", calibration_manifest)
    report["fp32_calibration_manifest_digest"] = calibration_digest

    def calibration_factory():
        # Creation/iteration occurs inside full_eval's RNG isolation.
        return DataLoader(calibration_dataset, batch_size=calibration_config["batch_size"],
                          num_workers=args.workers, shuffle=False, drop_last=False,
                          pin_memory=device.type == "cuda", persistent_workers=False,
                          worker_init_fn=_seed_worker,
                          generator=torch.Generator().manual_seed(calibration_config["seed"]))

    metrics, epochs, predictions, epoch_checks, fp32_audits = [], [], [], [], []
    completed, best_e4, best_epoch = 0, -math.inf, None
    training_id = run_dir.name
    if source is not None:
        model.load_state_dict(source["model"], strict=True)
        optimizer.load_state_dict(source["optimizer"])
        a.restore_rng(source["rng"])
        completed = int(source["epoch"])
        training_id = source["training_id"]
        metrics, epochs, predictions = source["metrics"], source["epochs"], source["predictions"]
        epoch_checks, fp32_audits = source["epoch_checks"], source["fp32_evaluation_audits"]
        best_e4, best_epoch = source["best_e4_accuracy_pct"], source["best_e4_epoch"]
        report["resumed_from"] = {"checkpoint": str(args.checkpoint.resolve()),
                                  "sha256": a.sha256(args.checkpoint), "epoch": completed}
        report["last_completed_epoch"] = completed
        # A fresh directory receives a recovery copy; the source remains immutable.
        recovery_checkpoint = run_dir / "checkpoints" / f"epoch_{completed:05d}.pt"
        recovery_checkpoint.parent.mkdir(parents=True, exist_ok=True)
        a.copy_checkpoint(args.checkpoint, recovery_checkpoint)
        a.copy_checkpoint(recovery_checkpoint, run_dir / "last_checkpoint.pt")
        if completed == best_epoch:
            a.copy_checkpoint(args.checkpoint, run_dir / "best_E4M3_checkpoint.pt")
        else:
            restore_previous_best(args.checkpoint, run_dir, best_epoch, config, code_hashes,
                                  dataset["index_digest"], training_id, metrics, logger, report)
        a.write_history(run_dir, metrics, epochs, predictions)
        a.atomic_json(run_dir / "fp32_evaluation_audit.json", fp32_audits)
        write_progress(run_dir, recovery_checkpoint, training_id, completed, config["experiment_id"])
        logger.info("Hervat na epoch %s; eerdere runmap blijft intact.", completed)
    del source
    stop_epoch = block_end(completed, args.epochs_per_run, config["epochs"])
    report.update(status="running", training_id=training_id, planned_stop_epoch=stop_epoch,
                  best_e4_epoch=best_epoch, best_e4_accuracy_pct=None if best_epoch is None else best_e4,
                  runtime=runtime)
    a.atomic_json(run_dir / "run_report.json", report)
    logger.info("200 klassen samen; epoch %s t/m %s van 100; SGD lr=0.03 constant.", completed + 1, stop_epoch)
    requested_stop = False
    with StopAfterEpoch(logger.info) as stop:
        for epoch in range(completed + 1, stop_epoch + 1):
            report["current_epoch"] = epoch
            a.atomic_json(run_dir / "run_report.json", report)
            train_loader, val_loader = make_loaders(args.data_root, batch_size=config["batch_size"],
                                                   num_workers=args.workers, seed=config["seed"],
                                                   device=device, epoch=epoch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            technical_records = []

            def technical_callback(record):
                technical_records.append(record)
                a.atomic_json(run_dir / "early_minibatch_checks.json", {
                    "status": "PASS_so_far", "epoch": epoch, "records": technical_records,
                    "memory": memory_stats(device), "note": "Onderdeel van de gewone training, geen extra updates."})

            train_rows, train_seconds, checks = train_epoch(
                model, optimizer, train_loader, device, epoch, log=logger.info,
                print_every=args.print_every, check_callback=technical_callback)
            val_rows, val_seconds, prediction_rows, fp32_audit, fp32_bn_state = evaluate_epoch(
                model, val_loader, device, epoch,
                calibration_loader_factory=calibration_factory, log=logger.info)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            epoch_seconds = time.perf_counter() - started
            epochs.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                           "train_seconds": train_seconds, "val_seconds": val_seconds,
                           "fp32_calibration_seconds": fp32_audit["calibration_seconds"],
                           "epoch_seconds": epoch_seconds, **memory_stats(device)})
            metrics.extend(train_rows + val_rows)
            predictions.extend(prediction_rows)
            epoch_checks.append({"epoch": epoch, **checks})
            fp32_audits.append({"epoch": epoch, **fp32_audit})
            accuracy_e4 = next(r["accuracy_pct"] for r in val_rows if r["precision"] == "E4M3")
            is_best = accuracy_e4 > best_e4
            if is_best:
                best_e4, best_epoch = accuracy_e4, epoch
            checkpoint = run_dir / "checkpoints" / f"epoch_{epoch:05d}.pt"
            state = {
                "schema": a.SCHEMA, "epoch": epoch, "config": config, "code_hashes": code_hashes,
                "runtime": runtime, "dataset_index_digest": dataset["index_digest"],
                "calibration_manifest_digest": calibration_digest,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": a.capture_rng(),
                "fp32_eval_state": {"policy": config["fp32_eval_policy"], "bn_state": fp32_bn_state,
                                    "calibration_manifest_digest": calibration_digest},
                "metrics": metrics, "epochs": epochs, "predictions": predictions,
                "epoch_checks": epoch_checks, "fp32_evaluation_audits": fp32_audits,
                "best_e4_accuracy_pct": best_e4, "best_e4_epoch": best_epoch,
                "optimizer_steps_total": sum(e["optimizer_steps"] for e in epoch_checks),
                "training_id": training_id, "run_id": run_dir.name,
            }
            a.save_checkpoint(checkpoint, state)
            del state
            # Publish progress only once the immutable epoch checkpoint is complete.
            write_progress(run_dir, checkpoint, training_id, epoch, config["experiment_id"])
            report.update(last_completed_epoch=epoch, best_e4_epoch=best_epoch,
                          best_e4_accuracy_pct=best_e4, optimizer_steps_total=sum(e["optimizer_steps"] for e in epoch_checks),
                          last_validation=val_rows, checks=epoch_checks,
                          best_checkpoint_available=(run_dir / "best_E4M3_checkpoint.pt").is_file())
            a.write_history(run_dir, metrics, epochs, predictions)
            a.atomic_json(run_dir / "fp32_evaluation_audit.json", fp32_audits)
            a.atomic_json(run_dir / "run_report.json", report)
            a.copy_checkpoint(checkpoint, run_dir / "last_checkpoint.pt")
            if is_best:
                a.copy_checkpoint(checkpoint, run_dir / "best_E4M3_checkpoint.pt")
            report["best_checkpoint_available"] = (run_dir / "best_E4M3_checkpoint.pt").is_file()
            a.atomic_json(run_dir / "run_report.json", report)
            logger.info("Epoch %s opgeslagen. Val: %s", epoch,
                        "; ".join(f"{r['precision']}={r['accuracy_pct']:.2f}%" for r in val_rows))
            for handler in logger.handlers:
                handler.flush()
            a.feedback_bundle(run_dir)
            if stop.requested or (run_dir / "STOP_AFTER_EPOCH").exists():
                requested_stop = True
                break
    report["status"] = ("completed" if report["last_completed_epoch"] == config["epochs"] else
                        "stopped_after_epoch" if requested_stop else "stopped_after_block")
    write_next_step(args, run_dir, report)
    if report["status"] == "completed":
        logger.info("TRAINING VOLTOOID: 100/100 epochs. Open de notebook in deze resultaatmap.")
    else:
        logger.info("BLOK KLAAR: %s/100 epochs. Hervat later met resume --latest; zie VOLGENDE_STAP.txt.",
                    report["last_completed_epoch"])


def main():
    args = arguments()
    try:
        import torch
        from mxpilot import artifacts as a
        from mxpilot.model import ResNet18MX
    except ImportError as exc:
        print(f"Benodigde Pythonmodule ontbreekt: {exc}\nGebruik de bestaande .venv-train; zie README.md. Er is niets geinstalleerd.", file=sys.stderr)
        return 2
    if args.command == "feedback":
        try:
            print(a.feedback_bundle(args.run_dir))
            return 0
        except Exception as exc:
            print(f"Feedbackbundel mislukt: {exc}", file=sys.stderr)
            return 1
    try:
        config, device = setup_runtime(args)
        if args.command == "resume":
            from mxpilot.continuation import find_latest_checkpoint
            args.checkpoint = (find_latest_checkpoint(args.run_root, config["experiment_id"])
                               if args.latest else args.checkpoint.expanduser().resolve())
        if args.command == "run" and any(args.run_root.glob("*/progress.json")):
            raise ValueError("In deze run-root bestaat al trainingsvoortgang. Gebruik resume --latest om verder te gaan, of een andere --run-root voor een onafhankelijke nieuwe proef.")
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2
    run_dir = a.new_run_directory(args.run_root, args.command)
    logger = make_logger(run_dir)
    report = {"schema_version": 1, "experiment_id": config["experiment_id"],
              "kind": args.command, "status": "initializing", "started_utc": a.utc_now(),
              "last_completed_epoch": 0, "config": config, "device": str(device),
              "runtime": {"workers": getattr(args, "workers", None), "cpu_threads": args.cpu_threads},
              "interpretation": {
                  "pilot_only": False, "continual_learning_test": False,
                  "fp32": "G(W), no MX quantization; isolated copy with E4M3 affine parameters and train-only BN calibration; no FP32 training loss.",
                  "primary_comparison": "All four precisions at epoch 100; best-E4 checkpoint is secondary.",
                  "timing": "FP32 software emulation; not native MX energy or latency.",
                  "resume": "Epoch boundary; complete model, optimizer and RNG; GPU bitwise equivalence not guaranteed with cuDNN benchmark enabled.",
              }}
    code = 0
    try:
        a.copy_run_materials(PACKAGE, run_dir)
        a.atomic_json(run_dir / "config.json", config)
        a.atomic_json(run_dir / "environment.json", a.environment(device))
        a.atomic_json(run_dir / "code_hashes.json", a.package_code_hashes(PACKAGE))
        a.atomic_json(run_dir / "run_report.json", report)
        logger.info("Resultaatmap: %s", run_dir)
        logger.info("Device: %s; FP32-convoluties, zonder AMP of TF32.", device)
        model = ResNet18MX(num_classes=config["num_classes"]).to(device)
        optimizer = optimizer_for(model, config)
        report["model"] = reported_model_manifest(model)
        a.atomic_json(run_dir / "model_manifest.json", report["model"])
        if args.command == "check":
            logger.info("Technische controle: echte ResNet-18, synthetische batchgrootte %s.", args.check_batch_size)
            checks = quick_check(model, optimizer, device, args.check_batch_size)
            a.atomic_json(run_dir / "check_report.json", checks)
            report.update(status="check_passed", checks=checks)
            logger.info("CHECK PASS. Dit is een codecontrole; er zijn geen Tiny ImageNet-resultaten gemeten.")
        else:
            training_run(args, config, device, model, optimizer, run_dir, logger, report)
    except KeyboardInterrupt:
        code = 130
        report["status"] = "interrupted"
        logger.warning("Onmiddellijk onderbroken; alleen volledige epochcheckpoints zijn hervatbaar.")
    except Exception as exc:
        code = 1
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        error_record = {"error": report["error"], "traceback": traceback.format_exc()}
        if hasattr(exc, "full_eval_audit"):
            error_record["fp32_evaluation_audit"] = exc.full_eval_audit
        a.atomic_json(run_dir / "error.json", error_record)
        logger.exception("Proef gestopt door een technische fout; instellingen zijn niet aangepast.")
    finally:
        report["finished_utc"] = a.utc_now()
        if args.command in {"run", "resume"}:
            write_next_step(args, run_dir, report)
        a.atomic_json(run_dir / "run_report.json", report)
        for handler in logger.handlers:
            handler.flush()
        try:
            bundle = a.feedback_bundle(run_dir)
            logger.info("Feedback: %s", bundle)
        except Exception:
            logger.exception("Feedbackbundel kon niet gemaakt worden; bewaar de resultaatmap.")
            code = code or 1
        for handler in logger.handlers:
            handler.close()
        logger.handlers.clear()
    return code


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    raise SystemExit(main())
