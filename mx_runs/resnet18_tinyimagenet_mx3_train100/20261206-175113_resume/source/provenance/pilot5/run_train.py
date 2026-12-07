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
NOTEBOOK = "ResNet18_TinyImageNet_MX3_pilot5_analyse.ipynb"
# Canonical JSON digest of the complete, agreed fixed pilot contract. Reject a
# descriptive field edit that would otherwise not alter hard-coded behavior.
CONFIG_DIGEST = "551c74030377811ef1b86938dbaa134a551c147e3da53c3beb651b1bdcfabef3"


def project_root():
    if PACKAGE.parent.name.lower() == "software_checks":
        return PACKAGE.parent.parent
    return Path.cwd()


def arguments():
    parser = argparse.ArgumentParser(description="Vijf-epochpilot: ResNet-18, Tiny ImageNet, MX3 x64.")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="auto", help="auto, cpu, cuda of cuda:0")
    common.add_argument("--run-root", type=Path,
                        default=project_root() / "mx_runs" / "resnet18_tinyimagenet_mx3_pilot5")
    common.add_argument("--cpu-threads", type=int, default=4)
    check = commands.add_parser("check", parents=[common], help="Korte synthetische technische controle.")
    check.add_argument("--check-batch-size", type=int, choices=(2, 32), default=32,
                       help="32 voor de laptopcontrole; 2 uitsluitend voor een kleine CPU-codecontrole.")
    for name in ("run", "resume"):
        sub = commands.add_parser(name, parents=[common], help="Nieuwe pilot" if name == "run" else "Hervat op epochgrens in een nieuwe map")
        sub.add_argument("--data-root", type=Path, default=project_root() / "data" / "tiny-imagenet-200")
        sub.add_argument("--download", action="store_true", help="Download ontbrekende officiële dataset.")
        sub.add_argument("--workers", type=int, default=2)
        sub.add_argument("--print-every", type=int, default=50)
        sub.add_argument("--stop-after-epoch", type=int, default=5, choices=range(1, 6))
        if name == "resume":
            sub.add_argument("--checkpoint", type=Path, required=True)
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
        raise ValueError("Deze pilot ondersteunt CPU en CUDA.")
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
    torch.set_num_threads(args.cpu_threads)
    device = resolve_device(args.device)
    config = json.loads((PACKAGE / "config_pilot5.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    if digest != CONFIG_DIGEST:
        raise ValueError("Het configuratiebestand wijkt af van het vaste pilotprotocol.")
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
    from mxpilot.engine import train_step, evaluate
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
    loader = DataLoader(TensorDataset(images, targets), batch_size=batch_size, shuffle=False)
    eval_rows, _, _ = evaluate(model, loader, device, epoch=0, log=lambda _: None)
    if any(not torch.equal(t, model.state_dict()[n]) for n, t in before_eval.items()):
        raise RuntimeError("De vier evaluaties hebben modeltoestand gewijzigd.")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {"status": "PASS", "input": "synthetic_random_images_not_research_data",
            "batch_size": batch_size, "model": model.manifest(),
            "elapsed_seconds": time.perf_counter() - started, "training": rows,
            "evaluation": eval_rows, "checks": checks, "changed_parameter_tensors": len(changed),
            "bn_banks_updated_once": True, "evaluation_state_unchanged": True,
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


def training_run(args, config, device, model, optimizer, run_dir, logger, report):
    import torch
    from mxpilot.data import prepare_dataset, make_loaders
    from mxpilot.engine import train_epoch, evaluate
    from mxpilot import artifacts as a
    source = a.load_checkpoint(args.checkpoint) if args.command == "resume" else None
    code_hashes = a.package_code_hashes(PACKAGE)
    if source is not None:
        if source["config"] != config or source["code_hashes"] != code_hashes:
            raise ValueError("Resume vereist exact dezelfde pilotconfiguratie en trainingscode.")
        if source["runtime"]["workers"] != args.workers:
            raise ValueError("Resume vereist hetzelfde aantal --workers vanwege de augmentatie-RNG.")
        if source["runtime"]["device_type"] != device.type:
            raise ValueError("Resume vereist hetzelfde device-type (CPU/CUDA) als de oorspronkelijke run.")
        if source["epoch"] >= args.stop_after_epoch:
            raise ValueError("Het checkpoint heeft de gevraagde stopepoch al bereikt.")
    logger.info("Dataset controleren%s.", " en zo nodig downloaden" if args.download else "")
    dataset = prepare_dataset(args.data_root, download=args.download)
    if source is not None and source["dataset_index_digest"] != dataset["index_digest"]:
        raise ValueError("Dataset-index of class mapping verschilt van het checkpoint.")
    a.atomic_json(run_dir / "dataset_manifest.json", dataset)
    report["data"] = dataset
    metrics, epochs, predictions, epoch_checks = [], [], [], []
    start_epoch, best_e4, best_epoch = 1, -math.inf, None
    if source is not None:
        model.load_state_dict(source["model"], strict=True)
        optimizer.load_state_dict(source["optimizer"])
        a.restore_rng(source["rng"])
        start_epoch = int(source["epoch"]) + 1
        metrics, epochs, predictions = source["metrics"], source["epochs"], source["predictions"]
        epoch_checks = source["epoch_checks"]
        best_e4, best_epoch = source["best_e4_accuracy_pct"], source["best_e4_epoch"]
        report["resumed_from"] = {"checkpoint": str(args.checkpoint.resolve()),
                                  "sha256": a.sha256(args.checkpoint), "epoch": source["epoch"]}
        report["last_completed_epoch"] = source["epoch"]
        # Record the source as a recovery checkpoint even if the first resumed epoch fails.
        a.copy_checkpoint(args.checkpoint, run_dir / "last_checkpoint.pt")
        if source["epoch"] == best_epoch:
            a.copy_checkpoint(args.checkpoint, run_dir / "best_E4M3_checkpoint.pt")
        else:
            previous_best = args.checkpoint.parent / "best_E4M3_checkpoint.pt"
            if args.checkpoint.parent.name == "checkpoints":
                previous_best = args.checkpoint.parent.parent / "best_E4M3_checkpoint.pt"
            if previous_best.is_file():
                candidate = a.load_checkpoint(previous_best)
                if (candidate["epoch"] == best_epoch and candidate["config"] == config
                        and candidate["code_hashes"] == code_hashes
                        and candidate["dataset_index_digest"] == dataset["index_digest"]
                        and candidate["metrics"] == [r for r in metrics if r["epoch"] <= best_epoch]):
                    a.copy_checkpoint(previous_best, run_dir / "best_E4M3_checkpoint.pt")
                del candidate
        a.write_history(run_dir, metrics, epochs, predictions)
        logger.info("Hervat na epoch %s; eerdere runmap blijft intact.", source["epoch"])
    del source
    report["status"] = "running"
    a.atomic_json(run_dir / "run_report.json", report)
    logger.info("Volledige trainingsset: 200 klassen samen; maximaal vijf epochs; SGD lr=0.03.")
    with StopAfterEpoch(logger.info) as stop:
        for epoch in range(start_epoch, args.stop_after_epoch + 1):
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
            val_rows, val_seconds, prediction_rows = evaluate(model, val_loader, device, epoch, log=logger.info)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            epoch_seconds = time.perf_counter() - started
            epochs.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                           "train_seconds": train_seconds, "val_seconds": val_seconds,
                           "epoch_seconds": epoch_seconds, **memory_stats(device)})
            metrics.extend(train_rows + val_rows)
            predictions.extend(prediction_rows)
            epoch_checks.append({"epoch": epoch, **checks})
            accuracy_e4 = next(r["accuracy_pct"] for r in val_rows if r["precision"] == "E4M3")
            is_best = accuracy_e4 > best_e4
            if is_best:
                best_e4, best_epoch = accuracy_e4, epoch
            checkpoint = run_dir / "checkpoints" / f"epoch_{epoch:05d}.pt"
            state = {
                "schema": a.SCHEMA, "epoch": epoch, "config": config, "code_hashes": code_hashes,
                "runtime": {"workers": args.workers, "device_type": device.type},
                "dataset_index_digest": dataset["index_digest"], "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "rng": a.capture_rng(),
                "metrics": metrics, "epochs": epochs, "predictions": predictions,
                "epoch_checks": epoch_checks, "best_e4_accuracy_pct": best_e4, "best_e4_epoch": best_epoch,
                "run_id": run_dir.name,
            }
            a.save_checkpoint(checkpoint, state)
            a.copy_checkpoint(checkpoint, run_dir / "last_checkpoint.pt")
            if is_best:
                a.copy_checkpoint(checkpoint, run_dir / "best_E4M3_checkpoint.pt")
            del state
            a.write_history(run_dir, metrics, epochs, predictions)
            report.update(last_completed_epoch=epoch, best_e4_epoch=best_epoch,
                          best_e4_accuracy_pct=best_e4, optimizer_steps_total=sum(e["optimizer_steps"] for e in epoch_checks),
                          last_validation=val_rows, checks=epoch_checks,
                          best_checkpoint_available=(run_dir / "best_E4M3_checkpoint.pt").is_file())
            a.atomic_json(run_dir / "run_report.json", report)
            logger.info("Epoch %s opgeslagen. Val: %s", epoch,
                        "; ".join(f"{r['precision']}={r['accuracy_pct']:.2f}%" for r in val_rows))
            # A small bundle already exists after each complete epoch, including on a later crash.
            for handler in logger.handlers:
                handler.flush()
            a.feedback_bundle(run_dir)
            if stop.requested or (run_dir / "STOP_AFTER_EPOCH").exists():
                break
    report["status"] = "completed" if report["last_completed_epoch"] == config["epochs"] else "stopped_after_epoch"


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
                  "pilot_only": True, "continual_learning_test": False,
                  "fp32": "Raw masters; G(W) and MX bypassed; E4M3 BatchNorm; no recalibration; evaluation only.",
                  "timing": "FP32 software emulation; not native MX energy or latency.",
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
        report["model"] = model.manifest()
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
        a.atomic_json(run_dir / "error.json", {"error": report["error"], "traceback": traceback.format_exc()})
        logger.exception("Proef gestopt door een technische fout; instellingen zijn niet aangepast.")
    finally:
        report["finished_utc"] = a.utc_now()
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
