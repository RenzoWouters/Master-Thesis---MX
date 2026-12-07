#!/usr/bin/env python3
"""Evaluate five routes from one existing pilot checkpoint, with no SGD steps."""
from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

PACKAGE = Path(__file__).resolve().parent
NOTEBOOK = "FP32_diagnose_analyse.ipynb"


def project_root():
    return PACKAGE.parent.parent if PACKAGE.parent.name.lower() == "software_checks" else Path.cwd()


def arguments():
    parser = argparse.ArgumentParser(description="FP32-diagnose op het bestaande ResNet-18-pilotcheckpoint.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Bestaande pilotresultaatmap met last_checkpoint.pt.")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data" / "tiny-imagenet-200")
    parser.add_argument("--output-root", type=Path,
                        default=project_root() / "mx_runs" / "resnet18_tinyimagenet_fp32_diagnose")
    parser.add_argument("--device", default="cuda:0", help="cuda:0 of cpu; geen stille CPU-fallback.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--calibration-per-class", type=int, default=50, choices=range(1, 501), metavar="1..500")
    return parser.parse_args()


def validate_checkpoint(path):
    import torch
    from mxpilot import artifacts as a
    state = a.load_checkpoint(path)
    expected_config = json.loads((PACKAGE / "reference/pilot_config.json").read_text(encoding="utf-8"))
    expected_hashes = json.loads((PACKAGE / "reference/pilot_code_hashes.json").read_text(encoding="utf-8"))
    if state.get("config") != expected_config or state.get("code_hashes") != expected_hashes:
        raise ValueError("Checkpoint hoort niet bij de gecontroleerde MX3-pilotcode/configuratie.")
    if state.get("epoch") != 5:
        raise ValueError("Deze diagnose verwacht het voltooide epoch-5-checkpoint.")
    if not isinstance(state.get("model"), dict) or not state["model"]:
        raise ValueError("Checkpoint bevat geen modeltoestand.")
    for name, value in state["model"].items():
        if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"Ongeldige opgeslagen modeltensor: {name}")
    for relative, expected in expected_hashes.items():
        if relative.startswith("mxpilot/") and a.sha256(PACKAGE / relative) != expected:
            raise ValueError(f"De gekopieerde pilotbron is gewijzigd: {relative}")
    return state


def configure_runtime(args):
    import numpy as np
    import torch
    if args.workers < 0 or args.cpu_threads < 1:
        raise ValueError("Ongeldig aantal workers of CPU-threads.")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Alleen CPU en CUDA worden ondersteund.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA ontbreekt. Gebruik de bestaande .venv-train; er wordt niets geïnstalleerd.")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    torch.set_num_threads(args.cpu_threads)
    random.seed(20261009)
    np.random.seed(20261009)
    torch.manual_seed(20261009)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(False)
    return device


def make_logger(destination):
    logger = logging.getLogger("fp32_diagnose")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(destination / "console.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def copy_materials(destination):
    from mxpilot import artifacts as a
    source = destination / "source"
    source.mkdir()
    for filename in ("run_diagnose.py", "diagnostic_core.py", "requirements.txt", "requirements_notebook.txt", "PACKAGE_SHA256.json"):
        if (PACKAGE / filename).is_file():
            shutil.copy2(PACKAGE / filename, source / filename)
    for name in ("mxpilot", "reference", "licenses"):
        shutil.copytree(PACKAGE / name, source / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for filename in ("README.md", "PROTOCOL.md", "VALIDATIE.md"):
        if (PACKAGE / filename).is_file():
            shutil.copy2(PACKAGE / filename, destination / filename)
    template = PACKAGE / NOTEBOOK
    if template.is_file():
        notebook = json.loads(template.read_text(encoding="utf-8"))
        replacements = 0
        for cell in notebook["cells"]:
            text = "".join(cell.get("source", []))
            marker = "RECORDED_RUN_DIR = None"
            replacements += text.count(marker)
            cell["source"] = text.replace(marker, "RECORDED_RUN_DIR = Path(" + json.dumps(str(destination)) + ")").splitlines(keepends=True)
        if replacements != 1:
            raise ValueError("Notebook mist de unieke runmap-instelling.")
        a.atomic_json(destination / NOTEBOOK, notebook)
    hashes = {p.relative_to(source).as_posix(): a.sha256(p) for p in sorted(source.rglob("*")) if p.is_file()}
    a.atomic_json(destination / "diagnostic_code_hashes.json", hashes)


def check_anchor(row, state):
    precision = {"E4M3_saved": "E4M3", "FP32_raw_saved": "FP32"}[row["variant"]]
    matches = [r for r in state["metrics"] if r["epoch"] == state["epoch"]
               and r["split"] == "val" and r["precision"] == precision]
    if len(matches) != 1:
        raise ValueError("Checkpoint mist een uniek referentieresultaat voor " + precision)
    previous = matches[0]
    if int(previous["num_examples"]) != row["num_examples"]:
        raise ValueError("Anker en referentie gebruiken een ander aantal validatiebeelden.")
    expected_correct = round(previous["accuracy_pct"] * row["num_examples"] / 100.0)
    difference = row["correct"] - expected_correct
    # Predeclared small allowance for GPU kernel differences, never silent.
    tolerance = 5  # 0.05 percentage points on the fixed 10,000-image split.
    return {
        "variant": row["variant"], "precision": precision,
        "expected_accuracy_pct": previous["accuracy_pct"],
        "measured_accuracy_pct": row["accuracy_pct"],
        "correct_difference": difference, "tolerance_correct": tolerance,
        "status": "exact" if difference == 0 else ("within_tolerance" if abs(difference) <= tolerance else "failed"),
    }


def run_diagnostic(args, destination, device, logger, report):
    import torch
    from torch.utils.data import DataLoader, Subset
    from mxpilot import artifacts as a, data
    import diagnostic_core as d

    source_dir = args.run_dir.expanduser().resolve()
    checkpoint = source_dir / "last_checkpoint.pt"
    state = validate_checkpoint(checkpoint)
    checksum_before = a.sha256(checkpoint)
    sidecar = checkpoint.with_suffix(checkpoint.suffix + ".sha256")
    sidecar_before = sidecar.read_bytes()
    # These are the only source-run files read. No output is written there.
    report["source_checkpoint"] = {
        "path": str(checkpoint), "sha256": checksum_before,
        "epoch": state["epoch"], "run_id": state["run_id"],
        "model_state_sha256": d.state_digest(state["model"]),
    }
    report["source_training_config"] = state["config"]
    a.atomic_json(destination / "run_report.json", report)
    if not args.data_root.is_dir():
        raise FileNotFoundError("Bestaande Tiny ImageNet-map ontbreekt; geef het juiste pad via --data-root.")
    manifest = data._dataset_manifest(args.data_root.resolve(), strict=True)
    if manifest["index_digest"] != state["dataset_index_digest"]:
        raise ValueError("Datasetklassevolgorde of beeldindex verschilt van het checkpoint.")
    a.atomic_json(destination / "dataset_manifest.json", manifest)
    train = data.TinyImageNet(manifest["root"], "train", augment=False)
    validation = data.TinyImageNet(manifest["root"], "val", augment=False)
    seed = report["config"]["calibration_seed"]
    indices = d.select_calibration_indices(train, args.calibration_per_class, seed)
    selected = [{"order": order, "train_index": index,
                 "relative_path": train.samples[index][0].relative_to(train.root).as_posix(),
                 "class_id": train.targets[index]}
                for order, index in enumerate(indices)]
    calibration_set = {train.samples[index][0].resolve() for index in indices}
    if calibration_set.intersection(path.resolve() for path, _ in validation.samples):
        raise RuntimeError("Kalibratie en validatie overlappen.")
    a.atomic_csv(destination / "calibration_subset.csv", selected, ("order", "train_index", "relative_path", "class_id"))
    report["config"]["calibration_examples"] = len(indices)
    report["config"]["calibration_subset_sha256"] = a.canonical_digest(selected)
    report["config"]["batch_size"] = state["config"]["batch_size"]
    report["config"]["expected_val_examples"] = len(validation)
    report["dataset_index_matches_checkpoint"] = True
    logger.info("Checkpoint: epoch %s; %s", state["epoch"], checkpoint)
    logger.info("Kalibratie: %s trainingsbeelden (%s per klasse); evaluatie: %s validatiebeelden.",
                len(indices), args.calibration_per_class, len(validation))
    common = {"batch_size": 32, "num_workers": args.workers, "shuffle": False,
              "drop_last": False, "pin_memory": device.type == "cuda", "persistent_workers": False,
              "worker_init_fn": data._seed_worker}

    def calibration_loader():
        return DataLoader(Subset(train, indices), generator=torch.Generator().manual_seed(seed), **common)

    def validation_loader():
        return DataLoader(validation, generator=torch.Generator().manual_seed(seed + 1), **common)

    rows, prediction_rows, probes, calibration_reports = [], [], [], {}
    try:
        for variant, weight_mode, bn_mode in d.VARIANTS:
            logger.info("Start %s: gewichten=%s, BatchNorm=%s.", variant, weight_mode, bn_mode)
            model = d.build_variant(state["model"], weight_mode, device)
            # Explicitly verify that every fresh variant starts at the same weights/buffers.
            d.check_state_unchanged(state["model"], model)
            if variant == "E4M3_saved":
                weight_rows = d.weight_diagnostics(model)
                a.atomic_csv(destination / "weight_diagnostics.csv", weight_rows, tuple(weight_rows[0]))
            if bn_mode == "calibrated":
                calibration_reports[variant] = d.calibrate_bn(model, calibration_loader(), device, logger.info)
                a.atomic_json(destination / "calibration_reports.json", calibration_reports)
            row, predictions, layer_probes = d.evaluate_variant(model, validation_loader(), device, variant, logger.info)
            if any(r["support"] != 50 for r in predictions):
                raise RuntimeError("Validatiedekking is niet exact 50 beelden per klasse.")
            rows.append(row)
            prediction_rows.extend(predictions)
            probes.extend(layer_probes)
            a.atomic_csv(destination / "metrics.csv", rows, d.METRIC_FIELDS)
            a.atomic_csv(destination / "prediction_counts.csv", prediction_rows, d.PREDICTION_FIELDS)
            a.atomic_csv(destination / "bn_first_batch_diagnostics.csv", probes, d.PROBE_FIELDS)
            report["completed_variants"] = [r["variant"] for r in rows]
            report["metrics"] = rows
            logger.info("%s: accuracy %.2f%%; CE %.5g; %s voorspelde klassen; dominante klasse %.2f%%.",
                        variant, row["accuracy_pct"], row["ce_loss"], row["classes_predicted"], row["dominant_share_pct"])
            if variant in {"E4M3_saved", "FP32_raw_saved"}:
                anchor = check_anchor(row, state)
                report["anchors"].append(anchor)
                a.atomic_json(destination / "run_report.json", report)
                if anchor["status"] == "failed":
                    raise RuntimeError("Referentie wijkt meer dan 0,05 procentpunt af; diagnose gestopt. Deel de feedbackbundel.")
                if anchor["status"] != "exact":
                    logger.warning("Anker wijkt %s correcte beelden af, binnen de vooraf vastgelegde tolerantie van 5.", anchor["correct_difference"])
                else:
                    logger.info("Referentieaccuracy exact gereproduceerd.")
            a.atomic_json(destination / "run_report.json", report)
            a.feedback_bundle(destination)
            del model
            gc.collect()
        report["calibration"] = calibration_reports
        report["all_evaluations_state_unchanged"] = True
        report["gradient_updates"] = 0
        report["source_model_state_unchanged"] = d.state_digest(state["model"]) == report["source_checkpoint"]["model_state_sha256"]
        if not report["source_model_state_unchanged"]:
            raise RuntimeError("De geladen checkpointtoestand is onverwacht veranderd.")
        report["status"] = "completed"
    finally:
        unchanged = a.sha256(checkpoint) == checksum_before and sidecar.read_bytes() == sidecar_before
        report["source_checkpoint_file_unchanged"] = unchanged
        if not unchanged:
            raise RuntimeError("Het broncheckpoint of zijn checksum veranderde tijdens de diagnose.")


def main():
    args = arguments()
    try:
        from mxpilot import artifacts as a
        device = configure_runtime(args)
        source = args.run_dir.expanduser().resolve()
        output = args.output_root.expanduser().resolve()
        if not source.is_dir():
            raise FileNotFoundError(f"De eerdere resultaatmap bestaat niet: {source}")
        if output.is_relative_to(source) or output.is_relative_to(args.data_root.expanduser().resolve()):
            raise ValueError("Kies een aparte uitvoermap buiten de oorspronkelijke run en dataset.")
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2
    destination = a.new_run_directory(output, "diagnose")
    logger = make_logger(destination)
    started = time.perf_counter()
    report = {
        "schema_version": 1, "experiment_id": "resnet18_tinyimagenet_fp32_diagnose_v1",
        "status": "running", "started_utc": a.utc_now(), "device": str(device),
        "config": {"calibration_per_class": args.calibration_per_class, "calibration_seed": 20261009,
                   "batch_size": 32, "workers": args.workers, "cpu_threads": args.cpu_threads,
                   "expected_val_examples": 10000, "augmentation": False, "amp": False, "tf32": False},
        "completed_variants": [], "anchors": [], "gradient_updates": 0,
        "interpretation": {
            "purpose": "post-hoc 2x2 diagnosis of raw/G weights and stored/recalibrated BN",
            "not_independently_trained_fp32_baseline": True,
            "BN_affine_parameters_from_MX_training": True,
            "calibration_data": "fixed balanced training subset only; no validation calibration or tuning",
            "BN_method_limitation": "weighted batch moments; deeper layers see upstream batch-normalized activations",
        },
    }
    result = 0
    try:
        a.atomic_json(destination / "run_report.json", report)
        copy_materials(destination)
        a.atomic_json(destination / "environment.json", a.environment(device))
        logger.info("Resultaatmap: %s", destination)
        logger.info("Device: %s; alleen evaluatie en BN-statistieken, geen gewichtsupdates.", device)
        run_diagnostic(args, destination, device, logger, report)
        logger.info("DIAGNOSE VOLTOOID. Open de notebook in deze nieuwe resultaatmap.")
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        logger.warning("Diagnose onderbroken; reeds voltooide varianten blijven opgeslagen.")
        result = 130
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        (destination / "error_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        logger.exception("Diagnose gestopt: %s", exc)
        result = 1
    finally:
        report["finished_utc"] = a.utc_now()
        report["elapsed_seconds"] = time.perf_counter() - started
        a.atomic_json(destination / "run_report.json", report)
        for handler in logger.handlers:
            handler.flush()
        bundle = a.feedback_bundle(destination)
        logger.info("Deel achteraf deze feedbackbundel: %s", bundle)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
