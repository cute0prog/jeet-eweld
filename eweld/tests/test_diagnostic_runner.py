"""Synthetic NOFIT orchestration tests; no production arrays or model imports.

The four customers have unequal origin counts and deliberately different signed
target patterns. Stored fixture predictions are algebraic arrays, never forecasts
produced by a model. Reference metrics are calculated independently with NumPy;
the main end-to-end assertion also uses hand-computable MAE/sMAPE values.
"""
from __future__ import annotations

from collections import defaultdict
from argparse import Namespace
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
import sys
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from jeet_diagnostic_v1 import runner
from jeet_diagnostic_v1.io_utils import (
    DiagnosticError, csv_rows, file_record, hash_file, load_json,
    verify_file, write_csv, write_json,
)


MODELS = ["dlinear", "nlinear", "tide", "tsmixer", "itransformer", "patchtst", "nbeats", "nhits"]
METHODS = ["global", "scratch", "full_ft_raw", "full_ft_fixed", "full_ft_hierarchical",
           "l2sp_raw", "l2sp_fixed", "l2sp_hierarchical"]
NAIVE = ["seasonal_naive_24h", "seasonal_naive_168h"]
SEEDS = [42, 123, 777]
CUSTOMERS = ["U89", "U117", "U121", "U209"]


def independent_metrics(target, prediction):
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    err = np.abs(target - prediction)
    denom = np.abs(target) + np.abs(prediction)
    smape = np.zeros_like(err)
    np.divide(200.0 * err, denom, out=smape, where=denom != 0)
    return {"mae": float(err.mean()), "rmse": float(np.sqrt(np.mean(err * err))),
            "smape": float(smape.mean())}


class Fixture:
    def __init__(self, root):
        self.root = Path(root)
        self.source = self.root / "eweld/results/source_fixture"
        self.run = self.root / "eweld/results/diagnostic_fixture"
        self.cache = self.root / "eweld/cache/diagnostic_test_fixture"
        self.source.mkdir(parents=True)
        self.cache.mkdir(parents=True)
        self.shared_windows = self.cache / "windows_test.csv"
        self.shared_windows.write_text("customer,origin\nU89,fixture_origin\n", encoding="utf-8")
        self.shared_windows_identity = file_record(self.shared_windows)
        self.clusters = {"U89": 0, "U117": 1, "U121": 2, "U209": 2}
        self.origin_counts = {"U89": 1, "U117": 2, "U121": 4, "U209": 3}
        self.banks = {}
        self.input_records = {}
        neural, seasonal = [], []
        for ci, uid in enumerate(CUSTOMERS):
            n = self.origin_counts[uid]
            if uid == "U89":
                y = np.zeros((n, 24), dtype=np.float64)
                train_y = np.array([-2., 0., 0.])
                train_mask = np.array([1, 1, 0], dtype=np.uint8)
            else:
                pattern = {"U117": [2.], "U121": [-2.], "U209": [0., -1., 1., 4.]}[uid]
                y = np.tile(np.resize(pattern, 24), (n, 1)).astype(np.float64)
                train_y = np.array([-2., 0., 1., 2., 3., 4., 0.])
                train_mask = np.array([1, 1, 1, 1, 1, 1, 0], dtype=np.uint8)
            bank = {"y": y, "train_y": train_y, "train_mask": train_mask,
                    "naive24": y.copy(), "naive168": y - 1.}
            raw_arrays = {}
            for mi, model in enumerate(MODELS):
                for si, seed in enumerate(SEEDS):
                    delta = float((ci + 1) * (si + 1) * (mi + 1))
                    raw = {"global": y + delta, "scratch": y - delta / 2.,
                           "full_ft": y - delta, "l2sp": y + 2. * delta}
                    for kind, value in raw.items():
                        raw_arrays[f"{model}_{seed}_{kind}"] = value
                    fixed = 0. if model == "tsmixer" else .5
                    hier = 0. if model == "tsmixer" else .25
                    outputs = {"global": raw["global"], "scratch": raw["scratch"],
                               "seasonal_naive_24h": bank["naive24"], "seasonal_naive_168h": bank["naive168"]}
                    for family in ("full_ft", "l2sp"):
                        outputs[family + "_raw"] = raw[family]
                        outputs[family + "_fixed"] = raw["global"] + fixed * (raw[family] - raw["global"])
                        outputs[family + "_hierarchical"] = raw["global"] + hier * (raw[family] - raw["global"])
                    for method in METHODS + NAIVE:
                        row = {"model": model, "method": method, "customer": uid,
                               "cluster": self.clusters[uid], "seed": seed, "status": "COMPLETE",
                               "target_count": y.size, "key_target_digest": "fixture_keys_" + uid,
                               **independent_metrics(y, outputs[method])}
                        if method in NAIVE:
                            row.update(missing_donor_target_count=0, available_target_count=y.size)
                            seasonal.append(row)
                        else:
                            neural.append(row)
            values_path = self.cache / (uid + "_values.npz")
            raw_path = self.cache / (uid + "_raw.npz")
            np.savez(values_path, **bank)
            np.savez(raw_path, **raw_arrays)
            self.input_records[uid] = [{"relative_path": p.relative_to(self.root).as_posix(), **file_record(p)}
                                       for p in (values_path, raw_path)]
            self.banks[uid] = (values_path, raw_path)
        write_csv(self.source / "evaluation/CUSTOMER_SEED.csv", neural)
        write_csv(self.source / "evaluation/SEASONAL_CUSTOMER_SEED.csv", seasonal)
        grouped = defaultdict(list)
        for row in neural + seasonal:
            grouped[(row["model"], row["method"])].append(row)
        summaries, seasonal_summaries = [], []
        for (model, method), rows in grouped.items():
            prefix = "mean_eligible_customer_" if method in NAIVE else "mean_customer_"
            # Each customer contributes the same number of seeds, even though
            # their original target counts are unequal.
            values = {prefix + m: float(np.mean([r[m] for r in rows])) for m in ("mae", "rmse", "smape")}
            row = {"model": model, "method": method,
                   "status": "COMPLETE_ORIGINAL_SUPPORT" if method in NAIVE else "COMPLETE",
                   "expected_customers": len(CUSTOMERS), **values}
            (seasonal_summaries if method in NAIVE else summaries).append(row)
        write_csv(self.source / "evaluation/SUMMARY_64.csv", summaries)
        write_csv(self.source / "evaluation/SEASONAL_SUMMARY.csv", seasonal_summaries)
        cells = []
        for model in MODELS:
            for family in ("full_ft", "l2sp"):
                for cluster in (0, 1, 2):
                    cells.append({"model": model, "method": family, "cluster": cluster,
                                  "actual_local_train_n": sum(c == cluster for c in self.clusters.values()),
                                  "lambda_fixed": 0. if model == "tsmixer" else .5,
                                  "lambda_hierarchical": 0. if model == "tsmixer" else .25})
        write_json(self.source / "calibration/CALIBRATION.json", {"cells": cells})
        for seed in SEEDS:
            for family in ("full_ft", "l2sp"):
                for cluster in (0, 1, 2):
                    write_json(self.source / f"jobs/tsmixer_seed{seed}_{family}_c{cluster}/training_summary.json",
                               {"neural_fit_completed": True,
                                "transfer": {"transferred_parameter_numel": 25, "total_parameter_numel": 100,
                                             "transferred_parameter_fraction": .25, "allow_partial": True}})
        for name in ("MONTH_SUMMARY.csv", "SEED_SUMMARY.csv", "CLUSTER_SUMMARY.csv"):
            write_csv(self.source / "evaluation" / name, [{"fixture": name, "unchanged_source": True}])
        self.pins = {"execution_fingerprint": "f" * 64, "accepted_archive_sha256": "a" * 64,
                     "models": MODELS, "methods": METHODS, "naive_methods": NAIVE,
                     "seeds": SEEDS, "test_customer_ids": CUSTOMERS,
                     "ordered_ids": CUSTOMERS, "fixed_membership": self.clusters,
                     "policy": {"reconcile_relative_tolerance": 1e-10, "reconcile_absolute_tolerance": 1e-9},
                     "controls": {p.relative_to(self.source).as_posix(): file_record(p)
                                  for p in self.source.rglob("*") if p.is_file()}}
        self.spec = runner.diagnostic_identity(self.pins)
        self.cells = {(c["model"], c["method"], c["cluster"]): c for c in cells}

    def source_hashes(self):
        return {p.relative_to(self.root).as_posix(): hash_file(p)
                for base in (self.source, self.cache) for p in base.rglob("*") if p.is_file()}


class FakeReader:
    """Checked file-backed test adapter; never imports forecasting modules."""
    def __init__(self, fixture, unavailable=None):
        self.f = fixture
        self.unavailable = unavailable
        self.customer_calls = 0
        self.prediction_calls = 0
        self.shared_validation_calls = 0

    def inspect(self):
        for relative, identity in self.f.pins["controls"].items():
            verify_file(self.f.source / relative, identity)
        return {"status": "SYNTHETIC_FIXTURE", "missing_arrays": [], "model_calls": 0}

    def validate_shared_inputs(self):
        self.shared_validation_calls += 1
        verify_file(self.f.shared_windows, self.f.shared_windows_identity)
        return {"shared_fixture_windows_verified": True}

    def customer(self, uid):
        self.customer_calls += 1
        if uid == self.unavailable:
            raise DiagnosticError("fixture customer unavailable: " + uid)
        for record in self.f.input_records[uid]:
            verify_file(self.f.root / record["relative_path"], record)
        values_path, raw_path = self.f.banks[uid]
        with np.load(values_path, allow_pickle=False) as data:
            block = {k: data[k].copy() for k in data.files}
        with np.load(raw_path, allow_pickle=False) as data:
            block["_raw"] = {k: data[k].copy() for k in data.files}
        block.update(customer_id=uid, cluster=self.f.clusters[uid], key_target_digest="fixture_keys_" + uid,
                     input_files=copy.deepcopy(self.f.input_records[uid]))
        return block

    def predictions(self, model, seed, kind, uid, customer_record):
        self.prediction_calls += 1
        return customer_record["_raw"][f"{model}_{seed}_{kind}"].copy()


def quiet_run(fixture, reader=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return runner.run_diagnostic(fixture.root, fixture.source, fixture.run, fixture.pins,
                                     fixture.spec, reader or FakeReader(fixture), chunk_origins=2)


class RunnerHelperTests(unittest.TestCase):
    def test_frozen_coefficients_preserve_arrays_and_exact_algebra(self):
        raw = {"global": np.array([[0., -2., 4.]]), "scratch": np.array([[1., 2., 3.]]),
               "full_ft": np.array([[4., 2., -4.]]), "l2sp": np.array([[-4., -6., 8.]])}
        before = {k: v.copy() for k, v in raw.items()}
        cells = {("m", family, 0): {"lambda_fixed": 0., "lambda_hierarchical": .25}
                 for family in ("full_ft", "l2sp")}
        outputs = runner.frozen_outputs(raw, cells, "m", 0)
        np.testing.assert_array_equal(outputs["full_ft_fixed"], [before["global"][0]])
        np.testing.assert_array_equal(outputs["full_ft_hierarchical"], [[1., -1., 2.]])
        np.testing.assert_array_equal(outputs["l2sp_hierarchical"], [[-1., -3., 5.]])
        for kind in raw:
            np.testing.assert_array_equal(raw[kind], before[kind])

    def test_invalid_frozen_coefficient_is_rejected(self):
        raw = {k: np.ones((1, 24)) for k in runner.RAW_METHODS}
        for coefficient in (-.01, 1.01, float("nan"), float("inf")):
            with self.subTest(coefficient=coefficient):
                cells = {("m", family, 0): {"lambda_fixed": coefficient, "lambda_hierarchical": .25}
                         for family in ("full_ft", "l2sp")}
                with self.assertRaises(DiagnosticError):
                    runner.frozen_outputs(raw, cells, "m", 0)

    def test_reconciliation_rejects_metric_key_and_target_count_mismatch(self):
        actual = {"model": "m", "method": "global", "customer": "U1", "seed": 42, "cluster": 0,
                  "target_count": 24, "key_target_digest": "abc", "mae": 1., "rmse": 2., "smape": 3.}
        self.assertEqual(runner.metric_reconciliation(actual, actual)["status"], "PASS")
        for name, value in (("key_target_digest", "changed"), ("target_count", 23), ("mae", 1.1),
                            ("rmse", float("nan")), ("smape", 3.1)):
            with self.subTest(name=name):
                reference = {**actual, name: value}
                self.assertEqual(runner.metric_reconciliation(actual, reference)["status"], "MISMATCH")

    def test_reconciliation_rejects_cluster_identity_mismatch(self):
        actual = {"model": "m", "method": "global", "customer": "U1", "seed": 42, "cluster": 0,
                  "target_count": 24, "key_target_digest": "abc", "mae": 1., "rmse": 2., "smape": 3.}
        self.assertEqual(runner.metric_reconciliation(actual, {**actual, "cluster": 1})["status"], "MISMATCH")


class RunnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="jeet_diagnostic_runner_fixture_")
        self.f = Fixture(Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def test_full_matrix_hand_metrics_no_source_writes_and_verified_resume(self):
        before = self.f.source_hashes()
        reader = FakeReader(self.f)
        status = quiet_run(self.f, reader)
        self.assertEqual(status["status"], "DIAGNOSTIC_COMPLETE")
        self.assertEqual(status["computed_customers_this_pass"], 4)
        self.assertEqual(reader.prediction_calls, 4 * 8 * 3 * 4)
        self.assertEqual(reader.shared_validation_calls, 1)
        snapshot = self.f.run / status["snapshot_relative_path"]
        metrics = {(r["model"], r["method"]): r for r in csv_rows(snapshot / "DIAGNOSTIC_METRICS.csv")}
        self.assertEqual(len(metrics), 80)
        g = metrics[("dlinear", "global")]
        self.assertAlmostEqual(float(g["mean_customer_mae"]), 5.)
        self.assertAlmostEqual(float(g["mean_customer_rmse"]), 5.)
        # U89=200%; U117 averages 200*d/(4+d) for d=2,4,6;
        # U121 has opposite prediction/target signs for every seed; U209
        # averages the four signed pattern positions at d=4,8,12.
        u117 = (200*2/6 + 200*4/8 + 200*6/10) / 3
        u209 = sum((200 + 200 + 200*d/(2+d) + 200*d/(8+d))/4 for d in (4, 8, 12)) / 3
        self.assertAlmostEqual(float(g["mean_customer_smape"]), (200 + u117 + 200 + u209) / 4)
        self.assertAlmostEqual(float(metrics[("dlinear", "full_ft_fixed")]["mean_customer_mae"]), 0.)
        self.assertAlmostEqual(float(metrics[("dlinear", "l2sp_fixed")]["mean_customer_mae"]), 7.5)
        self.assertAlmostEqual(float(metrics[("dlinear", "seasonal_naive_24h")]["mean_customer_smape"]), 0.)
        bins = [r for r in csv_rows(snapshot / "SMAPE_MAE_CONTRIBUTION.csv")
                if r["model"] == "dlinear" and r["method"] == "global"]
        self.assertAlmostEqual(sum(float(r["mae_contribution"]) for r in bins), 5.)
        self.assertAlmostEqual(sum(float(r["target_fraction"]) for r in bins if r["target_bin"] == "ZERO"), .3125)
        self.assertNotAlmostEqual(float(g["mean_customer_mae"]), 5.8)  # unequal-target pooled result
        self.assertEqual(sum(1 for _ in csv_rows(snapshot / "DIAGNOSTIC_TARGET_PREDICTION_BINS.csv")), 4*8*3*10*12)
        facts = list(csv_rows(snapshot / "NAIVE_PERFECT_CUSTOMER_FACTS.csv"))
        self.assertEqual({r["customer"] for r in facts}, set(CUSTOMERS))
        self.assertTrue(all(r["naive24_exactly_matches_all_targets"] == "True" for r in facts))
        tsmixer = list(csv_rows(snapshot / "TSMIXER_TRANSFER_AND_SHRINKAGE.csv"))
        self.assertEqual(len(tsmixer), 18)
        self.assertTrue(all(r["hierarchical_all_values_equal_global"] == "True" for r in tsmixer))
        self.assertEqual(self.f.source_hashes(), before)
        resumed_reader = FakeReader(self.f)
        resumed = quiet_run(self.f, resumed_reader)
        self.assertEqual(resumed["status"], "DIAGNOSTIC_COMPLETE")
        self.assertEqual(resumed["reused_customers_this_pass"], 4)
        self.assertEqual(resumed["computed_customers_this_pass"], 0)
        self.assertEqual(resumed_reader.customer_calls, 0)
        self.assertEqual(resumed_reader.prediction_calls, 0)
        self.assertEqual(resumed_reader.shared_validation_calls, 1)
        self.assertEqual(self.f.source_hashes(), before)

    def test_changed_consumed_input_rejects_resume_without_recompute(self):
        self.assertEqual(quiet_run(self.f)["status"], "DIAGNOSTIC_COMPLETE")
        pointer = self.f.run / "customers/U89/COMPLETE.json"
        before_pointer = pointer.read_bytes()
        snapshot_count = len(list((self.f.run / "snapshots").iterdir()))
        changed = self.f.banks["U89"][1]
        changed.write_bytes(changed.read_bytes() + b"changed after completed diagnostic")
        reader = FakeReader(self.f)
        result = quiet_run(self.f, reader)
        self.assertEqual(result["status"], "DIAGNOSTIC_PARTIAL")
        self.assertEqual(result["completed_customers_this_pass"], 0)
        self.assertIn("Input identity mismatch", result["failures"][0]["error"])
        self.assertEqual(reader.customer_calls, 0)
        self.assertEqual(reader.prediction_calls, 0)
        self.assertEqual(pointer.read_bytes(), before_pointer)
        self.assertEqual(len(list((self.f.run / "snapshots").iterdir())), snapshot_count)

    def test_corrupt_completed_output_rejects_reuse(self):
        refs = runner.load_references(self.f.source, self.f.pins)
        reader = FakeReader(self.f)
        complete = runner.calculate_customer(reader, self.f.root, self.f.run, "U89", self.f.pins,
                                             self.f.spec, refs, self.f.cells, 2)
        path = self.f.run / complete["attempt_relative_path"] / "BINS.csv"
        path.write_bytes(path.read_bytes() + b"unexpected row\n")
        with self.assertRaisesRegex(DiagnosticError, "Input identity mismatch"):
            runner.reusable_customer(self.f.root, self.f.run, "U89", self.f.spec["diagnostic_fingerprint"])

    def test_shared_window_change_blocks_all_completed_resume(self):
        self.assertEqual(quiet_run(self.f)["status"], "DIAGNOSTIC_COMPLETE")
        self.f.shared_windows.write_text("changed window ledger\n", encoding="utf-8")
        reader = FakeReader(self.f)
        with self.assertRaisesRegex(DiagnosticError, "Input identity mismatch"):
            quiet_run(self.f, reader)
        self.assertEqual(reader.shared_validation_calls, 1)
        self.assertEqual(reader.customer_calls, 0)
        self.assertEqual(reader.prediction_calls, 0)

    def test_collect_integrity_refuses_changed_saved_output(self):
        status = quiet_run(self.f)
        verified = runner.verify_saved_completion(self.f.run, status, self.f.spec["diagnostic_fingerprint"])
        self.assertEqual(verified["status"], "PASS")
        self.assertIs(verified["source_arrays_replayed"], False)
        snapshot = self.f.run / status["snapshot_relative_path"]
        output = snapshot / "SMAPE_MAE_CONTRIBUTION.csv"
        output.write_bytes(output.read_bytes() + b"changed after completion\n")
        with self.assertRaisesRegex(DiagnosticError, "Input identity mismatch"):
            runner.verify_saved_completion(self.f.run, status, self.f.spec["diagnostic_fingerprint"])

    def test_inspect_ready_or_missing_preserves_prior_completion_status(self):
        from jeet_diagnostic_v1 import cli
        base = self.f.root / "eweld/results/nofit_diagnostic_v1"
        run_dir = base / "runs" / self.f.spec["diagnostic_fingerprint"][:24]
        status_path = run_dir / "RUN_STATUS.json"
        write_json(status_path, {"status": "DIAGNOSTIC_COMPLETE", "fixture_prior_evidence": True})
        before = status_path.read_bytes()
        for index, inspection in enumerate(({"status": "PASS"}, {"status": "INPUTS_MISSING", "missing_input_paths": ["fixture/missing.npz"]})):
            with self.subTest(inspection=inspection["status"]):
                event = base / "commands" / ("inspect_fixture_" + str(index))
                event.mkdir(parents=True)
                stub = mock.Mock()
                stub.inspect.return_value = inspection
                args = Namespace(action="inspect", chunk_origins=2, membership=None, source_run=None)
                with mock.patch.object(runner, "diagnostic_identity", return_value=self.f.spec), \
                     mock.patch("jeet_diagnostic_v1.reader.SourceReader", return_value=stub), \
                     contextlib.redirect_stdout(io.StringIO()):
                    result, code = cli.execute(args, self.f.root, self.f.source, self.f.pins, event)
                self.assertEqual(code, 0 if inspection["status"] == "PASS" else 2)
                self.assertEqual(result["status"], "INPUTS_READY" if inspection["status"] == "PASS" else "INPUTS_MISSING")
                self.assertEqual(status_path.read_bytes(), before)
                stub.customer.assert_not_called()
                stub.predictions.assert_not_called()

    def test_metric_mismatch_preserves_evidence_without_complete_pointer(self):
        refs = runner.load_references(self.f.source, self.f.pins)
        refs[("dlinear", "global", "U89", 42)]["smape"] = 199.
        before = self.f.source_hashes()
        with self.assertRaisesRegex(DiagnosticError, "Frozen customer metric mismatch"):
            runner.calculate_customer(FakeReader(self.f), self.f.root, self.f.run, "U89", self.f.pins,
                                      self.f.spec, refs, self.f.cells, 2)
        self.assertFalse((self.f.run / "customers/U89/COMPLETE.json").exists())
        files = list((self.f.run / "customers/U89/attempts").glob("*/RECONCILIATION.csv"))
        self.assertEqual(len(files), 1)
        self.assertEqual(list(csv_rows(files[0]))[0]["status"], "MISMATCH")
        self.assertEqual(self.f.source_hashes(), before)

    def test_missing_customer_withholds_population_and_keeps_prior_completions(self):
        result = quiet_run(self.f, FakeReader(self.f, unavailable="U121"))
        self.assertEqual(result["status"], "DIAGNOSTIC_PARTIAL")
        self.assertEqual(result["completed_customers_this_pass"], 2)
        self.assertEqual(result["failures"][0]["customer"], "U121")
        self.assertTrue((self.f.run / "customers/U89/COMPLETE.json").is_file())
        self.assertTrue((self.f.run / "customers/U117/COMPLETE.json").is_file())
        self.assertFalse((self.f.run / "customers/U121/COMPLETE.json").exists())
        self.assertFalse((self.f.run / "snapshots").exists())
        with self.assertRaisesRegex(DiagnosticError, "Incomplete original customer support"):
            runner.aggregate_completed(self.f.root, self.f.source, self.f.run, self.f.pins, self.f.spec, {})

    def test_missing_or_duplicate_reference_row_is_rejected(self):
        path = self.f.source / "evaluation/CUSTOMER_SEED.csv"
        rows = list(csv_rows(path))
        path.unlink()
        write_csv(path, rows[:-1])
        with self.assertRaisesRegex(DiagnosticError, "reference matrix"):
            runner.load_references(self.f.source, self.f.pins)
        path.unlink()
        write_csv(path, rows + [rows[0]])
        with self.assertRaisesRegex(DiagnosticError, "Duplicate customer metric reference"):
            runner.load_references(self.f.source, self.f.pins)

    def test_duplicate_or_incomplete_population_reference_is_rejected(self):
        path = self.f.source / "evaluation/SUMMARY_64.csv"
        rows = list(csv_rows(path))
        path.unlink()
        write_csv(path, rows + [rows[0]])
        with self.assertRaisesRegex(DiagnosticError, "Duplicate frozen population summary"):
            runner.compare_population(self.f.source, {"metrics": []}, self.f.pins)
        path.unlink()
        rows[0]["status"] = "INCOMPLETE"
        write_csv(path, rows)
        with self.assertRaisesRegex(DiagnosticError, "not complete on original support"):
            runner.compare_population(self.f.source, {"metrics": []}, self.f.pins)

    def test_reference_input_change_stops_before_customer_reads(self):
        path = self.f.source / "calibration/CALIBRATION.json"
        original = load_json(path)
        original["cells"][0]["lambda_fixed"] = .99
        write_json(path, original)
        reader = FakeReader(self.f)
        with self.assertRaisesRegex(DiagnosticError, "Input identity mismatch"):
            quiet_run(self.f, reader)
        self.assertEqual(reader.customer_calls, 0)
        self.assertEqual(reader.prediction_calls, 0)

    def test_completion_from_different_spec_is_not_reused(self):
        refs = runner.load_references(self.f.source, self.f.pins)
        runner.calculate_customer(FakeReader(self.f), self.f.root, self.f.run, "U89", self.f.pins,
                                  self.f.spec, refs, self.f.cells, 2)
        with self.assertRaisesRegex(DiagnosticError, "another identity"):
            runner.reusable_customer(self.f.root, self.f.run, "U89", "different diagnostic fingerprint")


if __name__ == "__main__":
    unittest.main(verbosity=2)
