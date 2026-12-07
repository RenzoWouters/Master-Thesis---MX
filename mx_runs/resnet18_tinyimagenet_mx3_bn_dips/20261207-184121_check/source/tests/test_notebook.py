"""Offline notebook QA using clearly synthetic data, never research results.

No model/GPU, notebook kernel or nbformat dependency is needed. Tests execute the
original code cells in order and write artifacts only to temporary fixture runs.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


NOTEBOOK = Path(__file__).resolve().parents[1] / "MX3_BN_dips_analyse.ipynb"
EPOCHS = (96, 97, 98)
PRECISIONS = ("E4M3", "E2M3", "E2M1")


def make_fixture(path: Path) -> Path:
    """Artificial values chosen for exact, checkable local-dip arithmetic."""
    path.mkdir(parents=True, exist_ok=True)
    saved = {"E4M3": (60.0, 55.0, 60.0), "E2M3": (56.0, 40.0, 56.0), "E2M1": (55.0, 38.0, 55.0)}
    calibrated = {"E4M3": (60.0, 59.0, 60.0), "E2M3": (57.0, 56.0, 57.0), "E2M1": (56.0, 55.0, 56.0)}
    rows, anchors = [], []
    for i, epoch in enumerate(EPOCHS):
        for precision in PRECISIONS:
            for mode, accuracies in (("saved", saved), ("calibrated", calibrated)):
                value = accuracies[precision][i]
                rows.append({
                    "epoch": epoch, "precision": precision,
                    "variant": f"{precision}_{mode}", "weight_mode": precision.lower(), "bn_mode": mode,
                    "num_examples": 10000, "correct": round(value * 100), "accuracy_pct": value,
                    "ce_loss": 2.0, "classes_predicted": 200, "dominant_class_id": 0,
                    "dominant_share_pct": 1.0, "mean_top1_probability": 0.5,
                    "max_abs_logit": 9.0, "eval_seconds": 1.0,
                })
            anchors.append({
                "epoch": epoch, "precision": precision,
                "expected_accuracy_pct": saved[precision][i], "measured_accuracy_pct": saved[precision][i],
                "correct_difference": 0, "tolerance_correct": 5, "status": "exact",
            })
    pd.DataFrame(rows).to_csv(path / "metrics.csv", index=False)
    pd.DataFrame(anchors).to_csv(path / "anchor_checks.csv", index=False)
    report = {
        "status": "completed", "gradient_updates": 0, "source_files_unchanged": True,
        "completed_variants": [{"epoch": r["epoch"], "variant": r["variant"]} for r in rows],
        "data_kind": "SYNTHETIC_TEST_FIXTURE_NOT_RESEARCH_RESULTS",
    }
    (path / "run_report.json").write_text(json.dumps(report), encoding="utf-8")
    audits = []
    for epoch in EPOCHS:
        for precision in PRECISIONS:
            allowed = [f"synthetic_bn_{bank}.banks.{precision}.{field}"
                       for bank in range(20)
                       for field in ("running_mean", "running_var", "num_batches_tracked")]
            audits.append({
                "epoch": epoch, "precision": precision, "variant": f"{precision}_calibrated",
                "weight_mode": precision.lower(), "bn_bank": precision,
                "bn_bank_count": 20, "num_examples": 10000, "num_batches": 313,
                "allowed_buffers": allowed, "changed_buffers": allowed,
                "parameters_and_other_banks_unchanged": True,
                "affine_parameters_updated": False, "gradient_updates": 0, "optimizer_steps": 0,
                "quantizers_eval": True, "parent_modules_eval": True, "source_cache_empty": True,
                "synthetic_test_fixture": True,
            })
    (path / "calibration_reports.json").write_text(json.dumps(audits), encoding="utf-8")
    return path


def input_hashes(path: Path) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.is_file()}


def run_notebook(cwd: Path, notebook=NOTEBOOK, manual=None, notebook_location=None, checks_only=False):
    obj = json.loads(Path(notebook).read_text(encoding="utf-8"))
    ns = {"display": lambda frame: None}
    if notebook_location is not None:
        ns["__vsc_ipynb_file__"] = str(notebook_location)
    old_cwd = Path.cwd()
    output = io.StringIO()
    try:
        os.chdir(cwd)
        with contextlib.redirect_stdout(output), warnings.catch_warnings(record=True) as caught, mock.patch.object(plt, "show", side_effect=lambda: None):
            warnings.simplefilter("always")
            executed = 0
            for i, cell in enumerate(obj["cells"]):
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                if manual is not None:
                    source = source.replace("RUN_DIR = None  #", f"RUN_DIR = {str(manual)!r}  #", 1)
                exec(compile(source, f"notebook_cell_{i}", "exec"), ns)
                executed += 1
                if checks_only and executed == 2:
                    break
        return ns, output.getvalue(), [str(w.message) for w in caught]
    finally:
        plt.close("all")
        os.chdir(old_cwd)


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic_bn_notebook_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_blank_portable_source_and_no_model_imports(self):
        obj = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        code = [c for c in obj["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 5)
        self.assertEqual(NOTEBOOK.read_text().count("RECORDED_RUN_DIR = None"), 1)
        for cell in code:
            self.assertIsNone(cell["execution_count"])
            self.assertEqual(cell["outputs"], [])
            source = "".join(cell["source"])
            self.assertNotIn("import torch", source)
            self.assertNotIn("from mxpilot", source)
            self.assertNotIn(".style", source)

    def test_full_eighteen_rows_dip_arithmetic_figures_and_immutable_inputs(self):
        run = make_fixture(self.root / "volledige synthetische run")
        before = input_hashes(run)
        ns, output, caught = run_notebook(run)
        self.assertEqual(before, input_hashes(run))
        self.assertTrue(ns["comparison_ready"])
        self.assertTrue(ns["calibration_audits_pass"])
        self.assertFalse(ns["attention"])
        self.assertFalse(caught)
        comparison = pd.read_csv(run / "analysis" / "accuracy_per_checkpoint.csv")
        self.assertEqual(len(comparison), 9)
        dips = pd.read_csv(run / "analysis" / "dipdiepte.csv").set_index("precision")
        self.assertEqual(dips.loc["E4M3", "saved_dip_depth_pp"], 5.0)
        self.assertEqual(dips.loc["E4M3", "calibrated_dip_depth_pp"], 1.0)
        self.assertEqual(dips.loc["E4M3", "dip_depth_reduction_pp"], 4.0)
        self.assertEqual(dips.loc["E2M3", "dip_depth_reduction_pp"], 15.0)
        self.assertEqual(dips.loc["E2M1", "dip_depth_reduction_pp"], 16.0)
        summary = json.loads((run / "analysis" / "analyse_samenvatting.json").read_text())
        self.assertTrue(summary["raw_inputs_unchanged"])
        self.assertEqual(summary["expected_metric_rows"], 18)
        self.assertEqual(summary["num_metric_rows"], 18)
        for stem in ("01_accuracy_per_precisie", "02_accuracy_per_precisie_detail"):
            self.assertGreater((run / "analysis" / f"{stem}.png").stat().st_size, 1000)
            self.assertTrue((run / "analysis" / f"{stem}.pdf").read_bytes().startswith(b"%PDF"))

    def test_partial_run_keeps_available_table_but_blocks_dip_conclusions(self):
        run = make_fixture(self.root / "partial")
        metrics = pd.read_csv(run / "metrics.csv").iloc[:-1]
        metrics.to_csv(run / "metrics.csv", index=False)
        report = json.loads((run / "run_report.json").read_text())
        report.update(status="interrupted", completed_variants=report["completed_variants"][:-1])
        (run / "run_report.json").write_text(json.dumps(report))
        ns, output, caught = run_notebook(run)
        self.assertFalse(ns["comparison_ready"])
        self.assertTrue(any("Onvolledige meettabel" in w for w in caught))
        self.assertEqual(ns["comparison"].saved_accuracy_pct.notna().sum(), 9)
        self.assertTrue(ns["dips"].saved_dip_depth_pp.isna().all())
        self.assertTrue(ns["dips"].dip_depth_reduction_pp.isna().all())
        self.assertIn("Geen dipconclusie", output)

    def test_nineteenth_duplicate_row_is_rejected(self):
        run = make_fixture(self.root / "duplicate")
        data = pd.read_csv(run / "metrics.csv")
        pd.concat([data, data.iloc[:1]], ignore_index=True).to_csv(run / "metrics.csv", index=False)
        with self.assertRaisesRegex(ValueError, "Dubbele meetrijen"):
            run_notebook(run)

    def test_failed_anchor_blocks_dip_conclusions(self):
        run = make_fixture(self.root / "bad_anchor")
        anchors = pd.read_csv(run / "anchor_checks.csv")
        anchors.loc[0, "expected_accuracy_pct"] -= 0.1
        anchors.loc[0, "correct_difference"] = 10
        anchors.loc[0, "status"] = "failed"
        anchors.to_csv(run / "anchor_checks.csv", index=False)
        ns, _, caught = run_notebook(run)
        self.assertFalse(ns["comparison_ready"])
        self.assertFalse(ns["anchors_pass"])
        self.assertTrue(ns["dips"].saved_dip_depth_pp.isna().all())
        self.assertTrue(any("ankercontroles" in w for w in caught))

    def test_actual_runner_anchor_statuses_and_signed_tolerance(self):
        # Importing the runner itself uses only the standard library. The
        # notebook remains standalone and never imports this module.
        spec = importlib.util.spec_from_file_location("bn_dips_runner_anchor_integration", NOTEBOOK.parent / "run_diagnose.py")
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        run = make_fixture(self.root / "real_runner_anchor_schema")
        rows = pd.read_csv(run / "metrics.csv").query("bn_mode == 'saved'").to_dict(orient="records")
        anchors = []
        for i, row in enumerate(rows):
            difference = (0, 5, -5)[i % 3]
            historical = {"epoch": row["epoch"], "precision": row["precision"], "split": "val",
                          "num_examples": row["num_examples"],
                          "accuracy_pct": (row["correct"] - difference) / 100}
            anchors.append(runner.check_anchor(row, {"metrics": [historical]}))
        self.assertEqual({a["status"] for a in anchors}, {"exact", "within_tolerance"})
        self.assertEqual({a["correct_difference"] for a in anchors}, {0, 5, -5})
        self.assertEqual({a["tolerance_correct"] for a in anchors}, {5})
        pd.DataFrame(anchors).to_csv(run / "anchor_checks.csv", index=False)
        ns, _, caught = run_notebook(run)
        self.assertTrue(ns["anchors_pass"])
        self.assertTrue(ns["comparison_ready"])
        self.assertFalse(caught)

    def test_inconsistent_anchor_status_or_protocol_tolerance_is_rejected(self):
        cases = (("status", "pass"), ("status", "within_tolerance"), ("tolerance_correct", 6))
        for i, (field, value) in enumerate(cases):
            with self.subTest(field=field, value=value):
                run = make_fixture(self.root / f"inconsistent_anchor_{i}")
                anchors = pd.read_csv(run / "anchor_checks.csv")
                anchors.loc[0, field] = value
                anchors.to_csv(run / "anchor_checks.csv", index=False)
                with self.assertRaisesRegex(ValueError, "Ankerstatus|Ankertolerantie"):
                    run_notebook(run, checks_only=True)

    def test_missing_calibration_audit_blocks_exported_dip_values(self):
        run = make_fixture(self.root / "no_calibration_audit")
        (run / "calibration_reports.json").unlink()
        ns, output, caught = run_notebook(run)
        self.assertFalse(ns["calibration_audits_pass"])
        self.assertFalse(ns["comparison_ready"])
        self.assertTrue(ns["dips"].dip_depth_reduction_pp.isna().all())
        self.assertIn("Geen dipconclusie", output)
        self.assertTrue(any("kalibratie-audits" in w for w in caught))

    def test_incomplete_duplicate_failed_or_nonisolated_calibration_audits_are_blocked(self):
        mutations = {
            "missing_row": lambda rows: rows.pop(),
            "duplicate_row": lambda rows: rows.__setitem__(1, dict(rows[0])),
            "failed": lambda rows: rows[0].update(failed=True),
            "parameters_changed": lambda rows: rows[0].update(parameters_and_other_banks_unchanged=False),
            "partial_coverage": lambda rows: rows[0].update(num_examples=9984, num_batches=312),
            "other_bank_changed": lambda rows: rows[0]["changed_buffers"].append("synthetic_bn_0.banks.E2M1.running_mean"),
            "missing_flag": lambda rows: rows[0].pop("source_cache_empty"),
        }
        for name, mutate in mutations.items():
            with self.subTest(case=name):
                run = make_fixture(self.root / f"audit_{name}")
                path = run / "calibration_reports.json"
                rows = json.loads(path.read_text())
                mutate(rows)
                path.write_text(json.dumps(rows))
                ns, _, caught = run_notebook(run, checks_only=True)
                self.assertFalse(ns["calibration_audits_pass"])
                self.assertFalse(ns["comparison_ready"])
                self.assertTrue(any("kalibratie-audits" in w for w in caught))

    def test_wrong_accuracy_count_relation_is_rejected(self):
        run = make_fixture(self.root / "bad_count")
        metrics = pd.read_csv(run / "metrics.csv")
        metrics.loc[0, "correct"] += 1
        metrics.to_csv(run / "metrics.csv", index=False)
        with self.assertRaisesRegex(ValueError, "correct/num_examples"):
            run_notebook(run)

    def test_moved_notebook_local_data_win_when_original_path_is_missing(self):
        original = make_fixture(self.root / "old_run")
        moved = self.root / "verplaatste feedback met spaties"
        shutil.copytree(original, moved)
        copied_notebook = moved / NOTEBOOK.name
        obj = json.loads(NOTEBOOK.read_text())
        for cell in obj["cells"]:
            if cell["cell_type"] == "code":
                cell["source"] = "".join(cell["source"]).replace("RECORDED_RUN_DIR = None", f"RECORDED_RUN_DIR = {str(original)!r}")
        copied_notebook.write_text(json.dumps(obj))
        shutil.rmtree(original)
        outside = self.root / "andere werkmap"
        outside.mkdir()
        ns, _, _ = run_notebook(outside, notebook=copied_notebook, notebook_location=copied_notebook)
        self.assertEqual(ns["run_dir"], moved.resolve())
        self.assertTrue(ns["comparison_ready"])

    def test_ambiguous_output_scan_stops_until_manual_override(self):
        output = self.root / "mx_runs" / "resnet18_tinyimagenet_mx3_bn_dips"
        first = make_fixture(output / "first")
        make_fixture(output / "second")
        with self.assertRaisesRegex(ValueError, "Meerdere runmappen"):
            run_notebook(self.root)
        ns, _, _ = run_notebook(self.root, manual=first)
        self.assertEqual(ns["run_dir"], first.resolve())

    def test_check_only_run_cannot_produce_a_measurement_conclusion(self):
        check = self.root / "check"
        check.mkdir()
        (check / "run_report.json").write_text(json.dumps({"status": "checked", "gradient_updates": 0}))
        with self.assertRaisesRegex(FileNotFoundError, "controle-run"):
            run_notebook(check)


if __name__ == "__main__":
    unittest.main()
