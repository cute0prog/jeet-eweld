"""Pure text-fixture reporting tests; no model/data-array runtime."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from jeet_forecast_v1.common import MODELS, OUTPUTS, dump_json, write_csv
from jeet_forecast_v1.protocol import default_settings
from jeet_forecast_v1.reporting import budget_report, export_result


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="eweld_report_fixture_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.area = self.root / "eweld/results/forecast_k3_8model_v1"
        self.run = self.area / "runs/main_fixture"
        self.run.mkdir(parents=True)
        self.tech = self.area / "technical/main_fixture"
        self.tech.mkdir(parents=True)
        dump_json(self.run / "EXECUTION_CONTRACT.json", {
            "execution_fingerprint": "fixture_identity",
            "technical_evidence_relative_path": self.tech.relative_to(self.root).as_posix(),
        })
        dump_json(self.tech / "SHAPE.json", {"status": "SYNTHETIC_FIXTURE"})
        # Dummy binary artifacts must be excluded without interpretation.
        for path in (self.run / "jobs/x/best_state.pt", self.run / "predictions/x/U1.npz",
                     self.root / "eweld/inputs/RAW.csv", self.root / "eweld/.venv_paper310/pyvenv.cfg"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"DUMMY_DO_NOT_INTERPRET")
        self.module = self.root / "eweld/code/jeet_forecast_v1"
        self.module.mkdir(parents=True)
        (self.module / "__init__.py").write_text("VERSION='synthetic'\n")

    def test_partial_export_contains_64_null_rows_and_referenced_technical_evidence(self):
        result = export_result(self.root, self.area, self.run, failure={"error": "synthetic prior failure"})
        self.assertEqual(result["status"], "EXPORTED")
        self.assertEqual(result["scientific_status"], "FAILED")
        self.assertEqual(result["scientific_audit_status"], "NOT_PERFORMED_BY_EXPORT")
        self.assertEqual(result["artifact_integrity_status"], "PASS")
        path = Path(result["zip_path"])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), result["sha256"])
        self.assertTrue(Path(result["receipt_path"]).is_file())
        with zipfile.ZipFile(path) as archive:
            self.assertIsNone(archive.testzip())
            rows = json.loads(archive.read("SUMMARY_64.json"))["rows"]
            self.assertEqual(len(rows), 64)
            self.assertEqual(len({(r["model"], r["method"]) for r in rows}), 64)
            self.assertTrue(all(r["status"] == "NOT_EVALUATED" for r in rows))
            self.assertTrue(all(r["mean_customer_mae"] is None for r in rows))
            names = archive.namelist()
            self.assertTrue(any(name.endswith("technical/main_fixture/SHAPE.json") for name in names))
            self.assertFalse(any(name.endswith((".pt", ".npz", ".ckpt")) for name in names))
            self.assertFalse(any("/inputs/" in name or ".venv" in name for name in names))
            manifest = json.loads(archive.read("EXPORT_MANIFEST.json"))
            self.assertEqual(set(manifest["files"]), set(names)-{"EXPORT_MANIFEST.json"})
            for name, row in manifest["files"].items():
                payload = archive.read(name)
                self.assertEqual(hashlib.sha256(payload).hexdigest(), row["sha256"])
                self.assertEqual(len(payload), row["bytes"])

    def test_repeated_export_creates_unique_archives_without_changing_execution_evidence(self):
        before = (self.run / "EXECUTION_CONTRACT.json").read_bytes()
        first = export_result(self.root, self.area, self.run)
        second = export_result(self.root, self.area, self.run)
        self.assertNotEqual(first["zip_path"], second["zip_path"])
        self.assertEqual((self.run / "EXECUTION_CONTRACT.json").read_bytes(), before)

    def test_completed_rows_preserved_but_no_scientific_audit_pass_inferred(self):
        rows = [{"model": model, "method": method, "status": "COMPLETE",
                 "primary_three_seed_eligible": True, "mean_customer_mae": 2.,
                 "mean_customer_rmse": 3., "mean_customer_smape": 4.}
                for model in MODELS for method in OUTPUTS]
        dump_json(self.run / "evaluation/METRICS.json", {"summary": rows, "primary_complete": True})
        dump_json(self.run / "EXECUTION_AUDIT.json", {"status":"PASS","scope":"synthetic_fixture_only"})
        result = export_result(self.root, self.area, self.run)
        self.assertEqual(result["scientific_status"], "EVALUATION_REPORTED_COMPLETE")
        self.assertEqual(result["scientific_audit_status"], "NOT_PERFORMED_BY_EXPORT")
        self.assertEqual(result["source_execution_audit_status"], "PASS")
        self.assertEqual(result["source_execution_audit_sha256"], hashlib.sha256((self.run/"EXECUTION_AUDIT.json").read_bytes()).hexdigest())
        with zipfile.ZipFile(result["zip_path"]) as archive:
            summary = json.loads(archive.read("SUMMARY_64.json"))["rows"]
            self.assertTrue(all(row["mean_customer_mae"] == 2 for row in summary))

    def test_complete_metrics_without_source_audit_remain_incomplete(self):
        rows = [{"model":model,"method":method,"status":"COMPLETE",
                 "primary_three_seed_eligible":True,"mean_customer_mae":2.}
                for model in MODELS for method in OUTPUTS]
        dump_json(self.run/"evaluation/METRICS.json", {"summary":rows,"primary_complete":True})
        result=export_result(self.root,self.area,self.run)
        self.assertEqual(result["scientific_status"],"INCOMPLETE")
        self.assertEqual(result["source_execution_audit_status"],"NOT_RECORDED")

    def test_constructor_failure_diagnostics_directory_can_be_exported(self):
        diagnostic=self.area/"diagnostics/bootstrap_fixture"
        dump_json(diagnostic/"FAILURE.json",{"error":"synthetic preflight failure"})
        result=export_result(self.root,self.area,diagnostic,failure={"error":"synthetic preflight failure"})
        self.assertEqual(result["scientific_status"],"FAILED")
        with zipfile.ZipFile(result["zip_path"]) as archive:
            self.assertIn("repository/"+diagnostic.relative_to(self.root).as_posix()+"/FAILURE.json",archive.namelist())

    def test_duplicate_metrics_fail_closed_to_null_but_keep_raw_evidence(self):
        row = {"model": "dlinear", "method": "global", "status": "COMPLETE",
               "primary_three_seed_eligible": True, "mean_customer_mae": 2.}
        dump_json(self.run / "evaluation/METRICS.json", {"summary": [row, row]})
        result = export_result(self.root, self.area, self.run)
        self.assertEqual(result["scientific_status"], "INCOMPLETE")
        with zipfile.ZipFile(result["zip_path"]) as archive:
            summary = json.loads(archive.read("SUMMARY_64.json"))["rows"]
            self.assertEqual(summary[0]["status"], "INVALID_SUMMARY_DUPLICATE")
            self.assertIsNone(summary[0]["mean_customer_mae"])
            self.assertTrue(any(name.endswith("evaluation/METRICS.json") for name in archive.namelist()))

    def test_technical_path_never_exports_primary_complete_even_if_text_claims_it(self):
        rows = [{"model": model, "method": method, "status": "COMPLETE",
                 "primary_three_seed_eligible": True, "mean_customer_mae": 2.}
                for model in MODELS for method in OUTPUTS]
        dump_json(self.tech / "evaluation/METRICS.json", {"summary": rows, "primary_complete": True})
        result = export_result(self.root, self.area, self.tech)
        self.assertEqual(result["scientific_status"], "TECHNICAL_ONLY")
        with zipfile.ZipFile(result["zip_path"]) as archive:
            summary = json.loads(archive.read("SUMMARY_64.json"))["rows"]
            self.assertTrue(all(row["status"] == "TECHNICAL_ONLY" for row in summary))
            self.assertTrue(all(row["mean_customer_mae"] is None for row in summary))

    def test_budget_cap_hit_is_descriptive_and_smoke_projection_is_explicitly_rough(self):
        settings = default_settings()
        jobs = {}
        for model in MODELS:
            for method in ("global", "scratch", "full_ft", "l2sp"):
                key = model + "_" + method
                directory = self.run / "jobs" / key
                directory.mkdir(parents=True)
                write_csv(directory / "validation_timing.csv", [
                    {"global_step": 10, "monitor_loss": 4, "wall_seconds": 2},
                    {"global_step": 20, "monitor_loss": 3, "wall_seconds": 2},
                ])
                jobs[key] = {
                    "job_dir": str(directory), "status": "COMPLETE",
                    "spec": {"model": model, "method": method, "seed": 42,
                             "cluster": None if method == "global" else 0,
                             "fingerprint": key, "max_steps": 20, "technical_only": True},
                    "summary": {"status": "COMPLETE", "fingerprint": key,
                                "end_step": 20, "best_step": 20, "stop_reason": "max_steps",
                                "step_seconds_mean": .1, "validation_seconds_mean": 2,
                                "cumulative_wall_seconds": 7, "cumulative_fit_seconds": 6},
                }
        result = budget_report(self.run, jobs, settings, technical=True)
        self.assertEqual(result["planned_neural_states_before_reuse"], 240)
        self.assertEqual(result["projection_measured_model_method_cells"], 32)
        self.assertGreater(result["projected_full_plan_seconds_at_caps_excluding_overhead"], 0)
        self.assertFalse(result["cap_hit_is_evidence_of_nonconvergence"])
        self.assertFalse(result["budget_automatically_increased"])
        self.assertFalse(result["projection_is_remaining_work_estimate"])
        self.assertTrue(all(row["cap_hit"] for row in result["costs"]))
        self.assertTrue(all(row["contains_smoke_calendar_extrapolation"] for row in result["projections"]))
        self.assertAlmostEqual(result["projections"][0]["monitor_check_seconds_estimate"], 2*182/7)
        self.assertEqual(result["curves"][0]["last_window_direction"], "decreasing")
        self.assertTrue((self.run / "TRAINING_COST.csv").is_file())
        self.assertEqual(result["deadline_plan"][2]["target_date_kst"], "2026-12-11")

    def test_missing_timing_never_turns_into_zero_full_plan_estimate(self):
        result = budget_report(self.run, {}, default_settings(), technical=True)
        self.assertEqual(result["status"], "NO_JOB_TIMING_YET")
        self.assertIsNone(result["projected_full_plan_seconds_at_caps_excluding_overhead"])
        self.assertIsNone(result["optimistic_full_plan_finish_if_started_now_kst_excluding_overhead"])
        self.assertEqual(len(result["projections"]), 32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
