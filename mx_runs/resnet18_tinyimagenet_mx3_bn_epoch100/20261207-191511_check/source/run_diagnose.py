"""Read-only MX BatchNorm evaluation of the original epoch-100 checkpoint."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
from pathlib import Path
import random
import shutil
import sys
import time
import traceback


PACKAGE = Path(__file__).resolve().parent
REFERENCE = PACKAGE / "reference"
NOTEBOOK = "MX3_BN_epoch100_analyse.ipynb"
EPOCHS = (100,)
PRECISIONS = ("E4M3", "E2M3", "E2M1")
EXPECTED_ANCHORS = len(EPOCHS) * len(PRECISIONS)
EXPECTED_EVALUATIONS = 2 * EXPECTED_ANCHORS
ANCHOR_TOLERANCE_CORRECT = 5
ANCHOR_FIELDS = (
    "epoch", "precision", "expected_accuracy_pct", "measured_accuracy_pct",
    "correct_difference", "tolerance_correct", "status",
)


def project_root():
    return PACKAGE.parent.parent


def arguments(argv=None):
    parser = argparse.ArgumentParser(
        description="MX-evaluatie van epoch 100: oorspronkelijke versus gekalibreerde BN; geen training.")
    parser.add_argument("command", choices=("check", "run"))
    parser.add_argument("--source-root", type=Path,
                        default=project_root() / "mx_runs" / "resnet18_tinyimagenet_mx3_train100",
                        help="Bestaande train100-resultaatroot of concrete map met checkpoint epoch 100.")
    parser.add_argument("--data-root", type=Path,
                        default=project_root() / "data" / "tiny-imagenet-200")
    parser.add_argument("--output-root", type=Path,
                        default=project_root() / "mx_runs" / "resnet18_tinyimagenet_mx3_bn_epoch100")
    parser.add_argument("--device", default="cuda:0", help="cuda:0 (standaard) of expliciet cpu.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=4)
    return parser.parse_args(argv)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_package():
    """Check both the new package and the unchanged inherited computation."""
    manifest_path = PACKAGE / "PACKAGE_SHA256.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not manifest:
        raise ValueError("Het pakketmanifest ontbreekt of is leeg.")
    for relative, expected in manifest.items():
        path = (PACKAGE / relative).resolve()
        if not path.is_relative_to(PACKAGE) or not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Pakketbestand ontbreekt of is gewijzigd: {relative}. Gebruik de oorspronkelijke ZIP.")
    original = json.loads((REFERENCE / "code_hashes.json").read_text(encoding="utf-8"))
    for relative, expected in original.items():
        if relative == "run_train.py":
            path = REFERENCE / "original_run_train.py"
        elif relative == "config_train100.json":
            path = REFERENCE / relative
        else:
            path = PACKAGE / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"De oorspronkelijke trainingsbron is gewijzigd: {relative}")
    return {"package_manifest_sha256": sha256(manifest_path),
            "package_files_verified": len(manifest),
            "original_source_files_verified": len(original)}


def validate_output_location(args):
    output = args.output_root.expanduser().resolve()
    for protected in (args.source_root, args.data_root, PACKAGE):
        protected = protected.expanduser().resolve()
        if output == protected or output.is_relative_to(protected):
            raise ValueError("De uitvoermap moet buiten het bronpakket, de trainingresultaten en de dataset liggen.")
    return output


def configure_runtime(args):
    import numpy as np
    import torch
    if args.workers < 0 or args.cpu_threads < 1:
        raise ValueError("workers moet minstens 0 zijn en cpu-threads minstens 1.")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Gebruik cuda:0 of cpu.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is niet beschikbaar. Gebruik de bestaande .venv-train; geen stille CPU-fallback.")
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"CUDA-device {index} bestaat niet.")
        device = torch.device("cuda", index)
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
    logger = logging.getLogger("mx3_bn_epoch100")
    logger.setLevel(logging.INFO)
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(destination / "console.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def copy_materials(destination):
    from mxpilot import artifacts as a
    source = destination / "source"
    source.mkdir()
    for relative in json.loads((PACKAGE / "PACKAGE_SHA256.json").read_text(encoding="utf-8")):
        src = PACKAGE / relative
        target = source / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    shutil.copyfile(PACKAGE / "PACKAGE_SHA256.json", source / "PACKAGE_SHA256.json")
    for name in ("README.md", "PROTOCOL.md", "VALIDATIE.md", "WIJZIGINGEN.md"):
        shutil.copyfile(PACKAGE / name, destination / name)
    # Historical context is kept separate from the six newly measured rows.
    shutil.copyfile(REFERENCE / "historical_fp32_epoch100.json",
                    destination / "historical_fp32_epoch100.json")
    notebook = json.loads((PACKAGE / NOTEBOOK).read_text(encoding="utf-8"))
    marker = "RECORDED_RUN_DIR = None"
    count = 0
    for cell in notebook["cells"]:
        text = "".join(cell.get("source", []))
        count += text.count(marker)
        cell["source"] = text.replace(marker, "RECORDED_RUN_DIR = Path(" +
                                       json.dumps(str(destination)) + ")").splitlines(keepends=True)
    if count != 1:
        raise ValueError("Het notebook moet precies één resultaatmapmarker bevatten.")
    a.atomic_json(destination / NOTEBOOK, notebook)
    hashes = {p.relative_to(source).as_posix(): sha256(p)
              for p in sorted(source.rglob("*")) if p.is_file()}
    a.atomic_json(destination / "diagnostic_code_hashes.json", hashes)


def source_signature(path):
    marker = path.with_suffix(path.suffix + ".sha256")
    return {"path": str(path), "sha256": sha256(path), "sidecar_hex": marker.read_bytes().hex()}


def verify_source_files(signatures):
    results = []
    for signature in signatures:
        path = Path(signature["path"])
        try:
            after = source_signature(path)
            unchanged = after == signature
        except OSError:
            unchanged = False
        results.append({"path": str(path), "unchanged": unchanged})
    return results


def prepare_inputs(args, destination, report, logger):
    """Validate the selected original checkpoint before research evaluation."""
    from mxpilot import artifacts as a, data
    from mxpilot.full_eval import make_calibration_dataset
    import diagnostic_core as d
    import checkpoint_io as checkpoint

    reference = json.loads((REFERENCE / "source_run.json").read_text(encoding="utf-8"))
    paths = checkpoint.discover_checkpoints(args.source_root, EPOCHS, reference["training_id"])
    signatures = []
    report["source_signatures"] = signatures
    report["source_checkpoints"] = []
    for epoch in EPOCHS:
        path = paths[epoch]
        signature = source_signature(path)
        signatures.append(signature)
        expected_digest = reference.get("checkpoint_sha256_by_epoch", {}).get(str(epoch))
        if expected_digest is None or signature["sha256"] != expected_digest:
            raise ValueError(f"Checkpoint epoch {epoch} verschilt van de SHA256 in de oorspronkelijke feedback.")
        state = checkpoint.load_verified_checkpoint(path, epoch, REFERENCE, reference["training_id"])
        report["source_checkpoints"].append({
            "epoch": epoch, "path": str(path), "sha256": signature["sha256"],
            "training_id": state["training_id"], "model_state_sha256": d.state_digest(state["model"]),
            "source_runtime": state["runtime"],
        })
        logger.info("Bron gecontroleerd: epoch %s — %s", epoch, path)
        del state
    report["training_id"] = reference["training_id"]
    a.atomic_json(destination / "source_checkpoints.json", report["source_checkpoints"])
    a.atomic_json(destination / "run_report.json", report)

    data_root = data._resolve_root(args.data_root.expanduser().resolve())
    dataset_manifest = data._dataset_manifest(data_root, strict=True)
    expected_dataset = json.loads((REFERENCE / "dataset_manifest.json").read_text(encoding="utf-8"))
    if dataset_manifest["index_digest"] != expected_dataset["index_digest"]:
        raise ValueError("Datasetindex of klassevolgorde verschilt van de oorspronkelijke training.")
    validation = data.TinyImageNet(data_root, "val", augment=False, strict=True)
    calibration, manifest = make_calibration_dataset(data_root, per_class=50, seed=20261009)
    if manifest["selection_digest"] != reference["calibration_manifest_digest"]:
        raise ValueError("De kalibratieselectie verschilt van de oorspronkelijke FP32-selectie.")
    calibration_paths = {calibration.dataset.samples[index][0].resolve() for index in calibration.indices}
    validation_paths = {path.resolve() for path, _ in validation.samples}
    if calibration_paths & validation_paths:
        raise ValueError("Trainingsbeelden voor kalibratie overlappen met validatiebeelden.")
    if len(calibration) != 10000 or len(validation) != 10000:
        raise ValueError("Deze proef vereist 10.000 kalibratiebeelden en 10.000 validatiebeelden.")
    report["dataset_index_matches_training"] = True
    report["calibration_matches_original_fp32_selection"] = True
    report["calibration_validation_disjoint"] = True
    report["calibration_manifest_digest"] = manifest["selection_digest"]
    a.atomic_json(destination / "dataset_manifest.json", dataset_manifest)
    a.atomic_json(destination / "calibration_manifest.json", manifest)
    a.atomic_json(destination / "run_report.json", report)
    logger.info("Dataset gecontroleerd; 10.000 vaste trainingsbeelden voor kalibratie, 10.000 validatiebeelden.")
    return paths, calibration, validation


def make_loader(dataset, args, device, seed):
    import torch
    from torch.utils.data import DataLoader
    from mxpilot.data import _seed_worker
    return DataLoader(dataset, batch_size=32, num_workers=args.workers,
                      shuffle=False, drop_last=False, pin_memory=device.type == "cuda",
                      persistent_workers=False, worker_init_fn=_seed_worker,
                      generator=torch.Generator().manual_seed(seed))


def check_anchor(row, state):
    expected = [r for r in state["metrics"] if r["epoch"] == row["epoch"]
                and r["split"] == "val" and r["precision"] == row["precision"]]
    if len(expected) != 1 or expected[0]["num_examples"] != row["num_examples"]:
        raise ValueError("Ongeldig of onvolledig oorspronkelijk validatieanker.")
    accuracy = expected[0]["accuracy_pct"]
    expected_correct = round(accuracy * row["num_examples"] / 100.0)
    difference = row["correct"] - expected_correct
    return {
        "epoch": row["epoch"], "precision": row["precision"],
        "expected_accuracy_pct": accuracy, "measured_accuracy_pct": row["accuracy_pct"],
        "correct_difference": difference, "tolerance_correct": ANCHOR_TOLERANCE_CORRECT,
        "status": ("exact" if difference == 0 else
                   "within_tolerance" if abs(difference) <= ANCHOR_TOLERANCE_CORRECT else "failed"),
    }


def validate_coverage(row, predictions):
    if (row["num_examples"] != 10000 or len(predictions) != 200
            or {r["class_id"] for r in predictions} != set(range(200))
            or any(r["support"] != 50 for r in predictions)
            or sum(r["predicted_count"] for r in predictions) != 10000
            or sum(r["correct_count"] for r in predictions) != row["correct"]):
        raise RuntimeError("De validatietellingen zijn onvolledig of inconsistent.")


def run_control(args, destination, device, logger, report, prepared):
    from torch.utils.data import Subset
    from mxpilot import artifacts as a
    import bn_dip_core as core
    import checkpoint_io as checkpoint
    import diagnostic_core as d

    paths, calibration, validation = prepared
    state = checkpoint.load_verified_checkpoint(paths[EPOCHS[0]], EPOCHS[0], REFERENCE, report["training_id"])
    before = d.state_digest(state["model"])
    checks = []
    # Two calibration batches (32 + 16) check the partial-batch handling.
    short_calibration = Subset(calibration, list(range(48)))
    short_validation = Subset(validation, list(range(32)))
    for precision in PRECISIONS:
        model = core.build_model(state["model"], precision, device)
        audit = core.calibrate_mx_bn(model, make_loader(short_calibration, args, device, 20261009),
                                     device, logger.info)
        row, _, _ = core.evaluate_mx(model, make_loader(short_validation, args, device, 20261010),
                                     device, precision + "_calibrated", logger.info)
        checks.append({"precision": precision, "calibration": audit,
                       "finite_validation_forward": True, "validation_examples": row["num_examples"],
                       "scope": "technical smoke check only; not a full accuracy measurement"})
        del model
        gc.collect()
    if d.state_digest(state["model"]) != before:
        raise RuntimeError("De geladen bronstate is gewijzigd tijdens de controle.")
    report["control_checks"] = checks
    report["source_model_state_unchanged"] = True
    report["status"] = "checked"
    a.atomic_json(destination / "control_checks.json", checks)
    logger.info("CONTROLE GESLAAGD: drie precisies, geen gewichtsupdates. Start nu het commando run.")


def run_experiment(args, destination, device, logger, report, prepared):
    from mxpilot import artifacts as a
    import bn_dip_core as core
    import checkpoint_io as checkpoint
    import diagnostic_core as d

    paths, calibration, validation = prepared
    metric_fields = ("epoch", "precision") + d.METRIC_FIELDS
    prediction_fields = ("epoch", "precision") + d.PREDICTION_FIELDS
    probe_fields = ("epoch", "precision") + d.PROBE_FIELDS
    metrics, predictions, probes, anchors, audits = [], [], [], [], []
    report["status"] = "running"
    report["source_model_state_unchanged"] = None

    def persist():
        a.atomic_csv(destination / "metrics.csv", metrics, metric_fields)
        a.atomic_csv(destination / "prediction_counts.csv", predictions, prediction_fields)
        a.atomic_csv(destination / "bn_first_batch_diagnostics.csv", probes, probe_fields)
        a.atomic_csv(destination / "anchor_checks.csv", anchors, ANCHOR_FIELDS)
        a.atomic_json(destination / "calibration_reports.json", audits)
        report["metrics"] = metrics
        report["anchors"] = anchors
        report["completed_variants"] = [{"epoch": r["epoch"], "variant": r["variant"]} for r in metrics]
        a.atomic_json(destination / "run_report.json", report)

    persist()
    # Complete every original MX evaluation before intervening in BN.
    for mode in ("saved", "calibrated"):
        if mode == "calibrated":
            if len(anchors) != EXPECTED_ANCHORS or any(r["status"] == "failed" for r in anchors):
                raise RuntimeError(f"BN-interventie vereist {EXPECTED_ANCHORS} geslaagde oorspronkelijke evaluaties.")
            logger.info("Alle %s oorspronkelijke accuracies gereproduceerd; start diagnostische BN-kalibratie.", EXPECTED_ANCHORS)
        for epoch in EPOCHS:
            state = checkpoint.load_verified_checkpoint(paths[epoch], epoch, REFERENCE, report["training_id"])
            source_before = d.state_digest(state["model"])
            for precision in PRECISIONS:
                variant = precision + "_" + mode
                logger.info("Start epoch %s / %s (%s/%s).", epoch, variant, len(metrics) + 1, EXPECTED_EVALUATIONS)
                model = core.build_model(state["model"], precision, device)
                try:
                    if mode == "calibrated":
                        audit = core.calibrate_mx_bn(
                            model, make_loader(calibration, args, device, 20261009), device, logger.info)
                        if audit["num_examples"] != 10000 or audit["num_batches"] != 313:
                            raise RuntimeError("De volledige BN-kalibratie is niet uitgevoerd.")
                        audits.append({"epoch": epoch, "precision": precision, "variant": variant, **audit})
                        a.atomic_json(destination / "calibration_reports.json", audits)
                    row, class_rows, layer_rows = core.evaluate_mx(
                        model, make_loader(validation, args, device, 20261010), device, variant, logger.info)
                    row = {"epoch": epoch, "precision": precision, **row}
                    validate_coverage(row, class_rows)
                    metrics.append(row)
                    predictions.extend({"epoch": epoch, "precision": precision, **r} for r in class_rows)
                    probes.extend({"epoch": epoch, "precision": precision, **r} for r in layer_rows)
                    if mode == "saved":
                        anchor = check_anchor(row, state)
                        anchors.append(anchor)
                        persist()
                        if anchor["status"] == "failed":
                            raise RuntimeError(
                                f"Epoch {epoch} {precision}: oorspronkelijk resultaat wijkt meer dan 0,05 procentpunt af. "
                                "BN-diagnose gestopt; deel de feedbackbundel.")
                        if anchor["status"] != "exact":
                            logger.warning("Ankerafwijking: %+d correcte beelden (toegestaan: maximaal 5).",
                                           anchor["correct_difference"])
                    persist()
                    logger.info("Epoch %s / %s: %.2f%%; CE %.5f; %s klassen voorspeld.",
                                epoch, variant, row["accuracy_pct"], row["ce_loss"], row["classes_predicted"])
                finally:
                    try:
                        if d.state_digest(state["model"]) != source_before:
                            report["source_model_state_unchanged"] = False
                            raise RuntimeError("De geladen modelstate is gewijzigd tijdens de diagnose.")
                        if report["source_model_state_unchanged"] is not False:
                            report["source_model_state_unchanged"] = True
                    finally:
                        del model
                        gc.collect()
            del state
    if len(metrics) != EXPECTED_EVALUATIONS or len(audits) != EXPECTED_ANCHORS:
        raise RuntimeError(f"Niet alle {EXPECTED_EVALUATIONS} evaluaties en {EXPECTED_ANCHORS} kalibraties zijn voltooid.")
    report["status"] = "completed"
    report["completed_evaluations"] = EXPECTED_EVALUATIONS
    report["all_evaluations_state_unchanged"] = True
    persist()


def main(argv=None):
    args = arguments(argv)
    try:
        import torch
        from mxpilot import artifacts as a
    except ImportError as exc:
        print("Gebruik de bestaande .venv-train met torch/torchvision. Er wordt niets automatisch geïnstalleerd.",
              file=sys.stderr)
        print(str(exc), file=sys.stderr)
        return 2
    try:
        output = validate_output_location(args)
        destination = a.new_run_directory(output, args.command)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2
    logger = make_logger(destination)
    report = {
        "schema_version": 1, "experiment_id": "resnet18_tinyimagenet_mx3_bn_epoch100_v1",
        "kind": args.command, "status": "starting", "started_utc": a.utc_now(),
        "epochs": list(EPOCHS), "precisions": list(PRECISIONS),
        "completed_variants": [], "gradient_updates": 0,
        "config": {"batch_size": 32, "calibration_per_class": 50, "calibration_seed": 20261009,
                   "calibration_examples": 10000, "validation_examples": 10000,
                   "calibration_augment": False, "calibration_split": "train",
                   "calibration_method": "reset_running_stats_sample_weighted_batch_moments",
                   "anchor_tolerance_correct": ANCHOR_TOLERANCE_CORRECT,
                   "workers": args.workers, "cpu_threads": args.cpu_threads,
                   "amp": False, "tf32": False, "cudnn_benchmark": True,
                   "deterministic_algorithms": False,
                   "fp32_reevaluated": False, "quantization_intervention": False},
        "scope": "post-hoc BN comparison on the predetermined final epoch 100; no optimizer or parameter updates",
    }
    started = time.perf_counter()
    exit_code = 0
    try:
        a.atomic_json(destination / "run_report.json", report)
        report["package_integrity"] = verify_package()
        copy_materials(destination)
        report["historical_fp32_reference"] = json.loads(
            (REFERENCE / "historical_fp32_epoch100.json").read_text(encoding="utf-8"))
        device = configure_runtime(args)
        report["device"] = str(device)
        report["environment"] = a.environment(device)
        a.atomic_json(destination / "environment.json", report["environment"])
        logger.info("Proef %s; device %s; resultaatmap %s", args.command, device, destination)
        prepared = prepare_inputs(args, destination, report, logger)
        if args.command == "check":
            run_control(args, destination, device, logger, report, prepared)
        else:
            run_experiment(args, destination, device, logger, report, prepared)
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["error"] = "Onderbroken door de gebruiker. Voltooide resultaten blijven in deze diagnosemap."
        logger.warning(report["error"])
        exit_code = 130
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        for field in ("bn_calibration_audit", "bn_evaluation_audit"):
            if hasattr(exc, field):
                report[field] = getattr(exc, field)
        logger.error("PROEF GESTOPT: %s", exc)
        exit_code = 1
    finally:
        signatures = report.get("source_signatures", [])
        if signatures:
            checks = verify_source_files(signatures)
            report["source_file_checks"] = checks
            report["source_files_unchanged"] = all(r["unchanged"] for r in checks)
            if not report["source_files_unchanged"]:
                report["status"] = "failed"
                report["source_integrity_error"] = "Een broncheckpoint of checksum is tijdens de proef gewijzigd."
                logger.error(report["source_integrity_error"])
                exit_code = 1
        report["finished_utc"] = a.utc_now()
        report["elapsed_seconds"] = time.perf_counter() - started
        a.atomic_json(destination / "run_report.json", report)
        for handler in logger.handlers:
            handler.flush()
        bundle = a.feedback_bundle(destination)
        print(f"\nStatus: {report['status']}\nResultaten: {destination}\nFeedbackbundel: {bundle}")
        if report["status"] == "completed":
            print(f"Notebook: {destination / NOTEBOOK}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
