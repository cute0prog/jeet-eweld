"""Small, exact-key calibration/evaluation orchestration over already-created banks.

There are no training/prediction workers, raw readers, configuration searches or
clustering calls here. A missing/corrupt model bank becomes explicit unavailable
output on the original quality support; it never changes the customer/seed matrix.
Only evaluate_run requests TEST banks. Structural Global fallback is an explicit
same-model/seed relationship, not a response to failed model execution.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re
import time
from typing import Mapping

import numpy as np

from .common import (dump_json, elapsed, file_identity, fingerprint, load_json, log,
                     require, safe_relative, write_csv)
from .predictions import bank_status, load_prediction
from .statistics import (CalibrationAccumulator, MODELS, SEEDS, score_customer_block,
                         summarize)


FITTED = {"COMPLETE", "REUSED_VERIFIED", "IMPORTED_VERIFIED"}
STRUCTURAL = "STRUCTURAL_GLOBAL_FALLBACK"


def _job_id(model, seed, method, cluster=None):
    return f"{model}_seed{int(seed)}_{method}_" + ("all" if method == "global" else "c" + str(int(cluster)))


def _coordinates(name):
    match = re.fullmatch(r"([a-z]+)_seed(42|123|777)_(global|scratch|full_ft|l2sp)_(all|c[01234])", name)
    require(match is not None, "Unrecognized planned job identity: " + str(name))
    model, seed, method, cluster = match.groups()
    require(model in MODELS and ((method == "global") == (cluster == "all")), "Inconsistent job coordinates")
    return model, int(seed), method, None if cluster == "all" else int(cluster[1:])


def _entry_state(entry):
    if not isinstance(entry, Mapping):
        return "MISSING"
    summary = entry.get("summary") or {}
    return str(entry.get("status") or summary.get("status") or "MISSING")


def _path(run_dir, value):
    require(isinstance(value, (str, Path)) and bool(str(value)), "Prediction directory is absent")
    path = Path(value)
    return path if path.is_absolute() else safe_relative(Path(run_dir), str(value))


def _selection_scope(prepared, cluster_subset, technical_only):
    if technical_only:
        chosen = (0,) if cluster_subset is None else tuple(int(c) for c in cluster_subset)
        require(chosen == (0,), "Technical calibration uses only prespecified cluster0")
    else:
        chosen = (0, 1, 2, 3, 4) if cluster_subset is None else tuple(int(c) for c in cluster_subset)
        require(chosen == (0, 1, 2, 3, 4), "Primary calibration retains all five stored Spectral K5 clusters")
    return [u for u in prepared.ids if prepared.clusters[u] in chosen]


def _validate_request(models, seeds, technical_only):
    models, seeds = tuple(models), tuple(int(s) for s in seeds)
    require(bool(models) and len(set(models)) == len(models) and set(models).issubset(MODELS),
            "Requested models must belong to the fixed eight-model matrix")
    require(seeds == tuple(SEEDS) or (technical_only and seeds == (42,)),
            "Primary comparison requires the same42/123/777; one seed is technical only")
    return models, seeds


class _Reader:
    """Cache bank validation once; verify each customer's bytes at actual consumption."""
    def __init__(self, prepared, run_dir, job_index, role, technical_only=False):
        self.prepared = prepared
        self.run_dir = Path(run_dir)
        self.jobs = job_index
        self.role = role
        self.technical = bool(technical_only)
        self.first_days = 7 if technical_only else None
        self.banks = {}
        self.checked = {}
        self.audit = {}
        self.failures = {}
        self.verified_ids = {}
        self.last_customer = None
        self.customer_cache = {}

    def bank(self, cluster=None):
        if cluster not in self.banks:
            ids = self.prepared.ids if cluster is None else self.prepared.ids_by_cluster[cluster]
            self.banks[cluster] = self.prepared.bank(ids, self.role, first_days=self.first_days)
        return self.banks[cluster]

    def _validate_bank(self, name):
        if name in self.checked:
            return self.checked[name]
        entry = self.jobs.get(name) or {}
        state = _entry_state(entry)
        result = {"status": state, "reason": None, "name": name, "directory": None, "spec": None}
        try:
            require(state in FITTED, "A completed neural state is required for a physical prediction bank")
            model, seed, method, cluster = _coordinates(name)
            spec = entry.get("spec")
            require(isinstance(spec, Mapping) and spec.get("fingerprint"), "Completed fit has no concrete job spec")
            require((spec.get("model"), int(spec.get("seed", -1)), spec.get("method"), spec.get("cluster")) ==
                    (model, seed, method, cluster), "Job index/spec coordinates disagree")
            bank = self.bank(cluster)
            require(list(spec.get("ids", [])) == list(bank.ids), "Job specification membership/order differs")
            require(bool(spec.get("technical_only", False)) == self.technical,
                    "Technical and primary fit identities cannot be interchanged")
            directory = _path(self.run_dir, (entry.get("predictions") or {}).get(self.role))
            manifest = bank_status(directory, spec, bank, check_files=False)
            require(manifest is not None, "Prediction bank completion manifest is missing")
            require(manifest.get("unit") == "kWh" and manifest.get("role") == self.role,
                    "Prediction bank role/unit differs")
            require(bool(manifest.get("technical_only", False)) == self.technical,
                    "Technical prediction bank cannot satisfy primary results")
            summary = entry.get("summary") or {}
            require(bool(summary.get("best_state_sha256")) and
                    summary["best_state_sha256"] == manifest.get("best_state_sha256"),
                    "Prediction bank belongs to another best model state")
            binding = {"job_id": name, "role": self.role, "job_fingerprint": spec["fingerprint"],
                       "best_state_sha256": summary["best_state_sha256"],
                       "input_digest": bank.digest, "original_key_digest": bank.keys_digest,
                       "prediction_manifest_sha256": file_identity(directory / "PREDICTION_BANK.json")["sha256"],
                       "technical_only": self.technical, "customers": len(manifest["files"]),
                       "origins": bank.n_univariate, "status": "VERIFIED_MANIFEST",
                       "exact_customer_files_verified": 0}
            result.update(directory=directory, spec=spec, status=state, manifest=manifest)
            self.audit[name] = binding
        except Exception as exc:
            result.update(status="PREDICTION_BANK_UNAVAILABLE", reason=f"{type(exc).__name__}: {exc}")
            self.audit[name] = {"job_id": name, "role": self.role, "status": result["status"],
                                "fit_status": state, "reason": result["reason"]}
        self.checked[name] = result
        return result

    def read(self, name, uid, original):
        if self.last_customer != uid:
            self.last_customer = uid
            self.customer_cache.clear()
        if name in self.customer_cache:
            return self.customer_cache[name]
        entry = self.jobs.get(name) or {}
        state = _entry_state(entry)
        if state == STRUCTURAL:
            model, seed, method, _ = _coordinates(name)
            global_name = _job_id(model, seed, "global")
            if method not in ("full_ft", "l2sp") or entry.get("virtual_global_job_id") != global_name:
                return None, {"status": "INVALID_STRUCTURAL_FALLBACK", "reason": "Same-model/seed Global link absent"}
            prediction, status = self.read(global_name, uid, original)
            if prediction is None:
                return None, {"status": "GLOBAL_FALLBACK_PREDICTION_UNAVAILABLE", "reason": status.get("reason") or status["status"]}
            return prediction, {"status": STRUCTURAL, "reason":
                (entry.get("summary") or {}).get("reason") or "Explicit structural transfer fallback",
                "neural_fit_completed": False, "actual_local_train_n": 0,
                "virtual_global_job_id": global_name}
        if state not in FITTED:
            return None, {"status": state, "reason": (entry.get("summary") or {}).get("reason") or
                          "Planned neural state is not complete; original quality support retained"}
        record = self._validate_bank(name)
        if record["directory"] is None:
            return None, {"status": record["status"], "reason": record["reason"]}
        if not len(original["origins_ns"]):
            return np.empty_like(original["y"], dtype=float), {"status": state, "reason": "No original quality-approved role windows"}
        try:
            prediction = load_prediction(record["directory"], uid, original["origins_ns"], original["y"],
                                         expected_job_fingerprint=record["spec"]["fingerprint"])
            self.verified_ids.setdefault(name, set()).add(uid)
            self.audit[name]["exact_customer_files_verified"] = len(self.verified_ids[name])
            result = prediction, {"status": state, "reason": None}
            self.customer_cache[name] = result
            return result
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            self.failures[(name, uid)] = {"job_id": name, "role": self.role, "customer": uid,
                                         "status": "INVALID_OR_MISSING_CUSTOMER_PREDICTION", "reason": reason}
            return None, {"status": "INVALID_OR_MISSING_CUSTOMER_PREDICTION", "reason": reason}

    def bindings(self):
        return [dict(row) for _, row in sorted(self.audit.items())]


def _fit_lineage(job_index, models, seeds, clusters):
    rows = []
    for model in models:
        for seed in seeds:
            for method, cluster in [("global", None)] + [(m, c) for c in clusters for m in ("scratch", "full_ft", "l2sp")]:
                name = _job_id(model, seed, method, cluster)
                entry = job_index.get(name) or {}
                summary, spec = entry.get("summary") or {}, entry.get("spec") or {}
                state = _entry_state(entry)
                rows.append({"job_id": name, "model": model, "seed": seed, "method": method, "cluster": cluster,
                    "status": state, "job_fingerprint": spec.get("fingerprint"),
                    "best_state_sha256": summary.get("best_state_sha256"),
                    "actual_local_train_n": 0 if state == STRUCTURAL else summary.get("actual_local_train_customers"),
                    "neural_fit_completed": state in FITTED,
                    "virtual_global_job_id": entry.get("virtual_global_job_id")})
    return rows


def calibrate_run(prepared, run_dir, job_index, models=MODELS, technical_only=False,
                  expected_seeds=SEEDS, cluster_subset=None):
    """Fit separate FT/L2 coefficients using DEV only; incomplete rows remain explicit."""
    started = time.monotonic()
    requested, seeds = _validate_request(models, expected_seeds, technical_only)
    require(not getattr(prepared, "allow_test", False), "Calibration requires a pretest-only reader")
    ids = _selection_scope(prepared, cluster_subset, technical_only)
    clusters = sorted({prepared.clusters[u] for u in ids})
    reader = _Reader(prepared, run_dir, job_index, "selection", technical_only)
    global_bank = reader.bank()
    originals = {uid: global_bank.customer(uid) for uid in ids}
    expected = {uid: prepared.clusters[uid] for uid in ids}
    accumulator = CalibrationAccumulator(expected, models=MODELS)
    sizes = {}
    for model in MODELS:
        for seed in seeds:
            for cluster in clusters:
                for method in ("full_ft", "l2sp"):
                    entry = job_index.get(_job_id(model, seed, method, cluster)) or {}
                    summary = entry.get("summary") or {}
                    sizes[(model, method, cluster, seed)] = 0 if _entry_state(entry) == STRUCTURAL else summary.get("actual_local_train_customers")
            for uid in ids:
                cluster, original = expected[uid], originals[uid]
                predictions, statuses = {}, {}
                for method in ("global", "full_ft", "l2sp"):
                    if model in requested:
                        name = _job_id(model, seed, method, None if method == "global" else cluster)
                        predictions[method], statuses[method] = reader.read(name, uid, original)
                    else:
                        predictions[method], statuses[method] = None, {"status": "NOT_REQUESTED_IN_THIS_INVOCATION"}
                accumulator.add(model, uid, cluster, seed, original["origins_ns"], original["y"], predictions, statuses)
        log(f"CALIBRATE DEV {model}: declared seeds={','.join(map(str,seeds))}; original customers={len(ids)}")
    result = accumulator.finalize(sizes, expected_seeds=seeds, technical_only=technical_only)
    result["statistical_completion_status"] = result["status"]
    result["status"] = "COMPLETE" if result["status"] in ("COMPLETE", "TECHNICAL_ONLY") else "PARTIAL"
    result.update({"analysis_partition": "STORED_SPECTRAL_K5_SEED42", "expected_calibration_cells": 16 if technical_only else 80,
                   "requested_models": list(requested), "declared_matrix_models": list(MODELS),
                   "fit_lineage": _fit_lineage(job_index, MODELS, seeds, clusters),
                   "prediction_bank_bindings": reader.bindings(),
                   "prediction_failures": list(reader.failures.values()),
                   "original_quality_customer_count": len(ids),
                   "original_scoreable_dev_customers": sum(bool(len(x["origins_ns"])) for x in originals.values()),
                   "quality_zero_dev_windows": [u for u, x in originals.items() if not len(x["origins_ns"])],
                   "original_role_bank_summary": global_bank.summary,
                   "consumed_role": "selection", "test_values_opened_by_this_operation": False,
                   "cohort_members_removed_for_model_failure": False,
                   "wall_seconds": elapsed(started)})
    require(len(result["cells"]) == (16 if technical_only else 80), "K5 calibration cell count differs")
    result["coefficient_fingerprint"] = fingerprint({key: result[key] for key in (
        "schema", "analysis_partition", "expected_seeds", "technical_only", "cells", "customer_key_target_digests",
        "fit_lineage", "prediction_bank_bindings")})
    directory = Path(run_dir) / "calibration"
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "COEFFICIENTS.csv", result["cells"])
    write_csv(directory / "LAMBDA_GRID.csv", result["grid_rows"])
    write_csv(directory / "SUPPORT.csv", result["support_rows"])
    write_csv(directory / "PREDICTION_BANK_AUDIT.csv", result["prediction_bank_bindings"])
    write_csv(directory / "FIT_LINEAGE.csv", result["fit_lineage"])
    dump_json(directory / "CALIBRATION.json", result)
    return result


def _current_calibration(calibration, job_index, run_dir, seeds, technical_only=False):
    """Bind coefficients to the original DEV banks and fits; do not silently transplant."""
    require(isinstance(calibration, Mapping) and calibration.get("schema") == "JEET_EWELD_8MODEL_DEV_CALIBRATION_V1",
            "A recorded DEV calibration object is required")
    require(calibration.get("analysis_partition") == "STORED_SPECTRAL_K5_SEED42", "K3 coefficients cannot satisfy K5 calibration")
    require(bool(calibration.get("technical_only", False)) == bool(technical_only) and
            tuple(calibration.get("expected_seeds", [])) == seeds,
            "Technical/primary or differing-seed coefficients cannot be interchanged")
    calculated = fingerprint({key: calibration[key] for key in (
        "schema", "analysis_partition", "expected_seeds", "technical_only", "cells", "customer_key_target_digests",
        "fit_lineage", "prediction_bank_bindings")})
    require(calculated == calibration.get("coefficient_fingerprint"), "Calibration record contents changed")
    result = copy.deepcopy(dict(calibration))
    old = {r["job_id"]: r for r in result["fit_lineage"]}
    banks = {r["job_id"]: r for r in result["prediction_bank_bindings"] if r.get("status") == "VERIFIED_MANIFEST"}
    bad = {}
    for name, row in old.items():
        if row["method"] == "scratch":
            continue
        current = job_index.get(name) or {}
        spec, summary = current.get("spec") or {}, current.get("summary") or {}
        current_n = 0 if _entry_state(current) == STRUCTURAL else summary.get("actual_local_train_customers")
        if (row["status"] != _entry_state(current) or row["job_fingerprint"] != spec.get("fingerprint") or
            row["best_state_sha256"] != summary.get("best_state_sha256") or
            row["actual_local_train_n"] != current_n or
            row["virtual_global_job_id"] != current.get("virtual_global_job_id")):
            # COMPLETE and REUSED_VERIFIED are the same completed bytes when all identities agree.
            equivalent_completed = (row["status"] in FITTED and _entry_state(current) in FITTED and
                row["job_fingerprint"] == spec.get("fingerprint") and row["best_state_sha256"] == summary.get("best_state_sha256") and
                row["actual_local_train_n"] == current_n)
            if not equivalent_completed:
                bad[name] = "DEV calibration fit/state lineage no longer matches the current job"
    for name, row in banks.items():
        try:
            path = _path(run_dir, ((job_index.get(name) or {}).get("predictions") or {}).get("selection"))
            require(file_identity(path / "PREDICTION_BANK.json")["sha256"] == row["prediction_manifest_sha256"],
                    "DEV prediction completion manifest changed")
        except Exception as exc:
            bad[name] = f"{type(exc).__name__}: {exc}"
    for cell in result["cells"]:
        needed = [_job_id(cell["model"], seed, method, None if method == "global" else cell["cluster"])
                  for seed in seeds for method in ("global", cell["method"])]
        broken = {name: bad[name] for name in needed if name in bad}
        if broken:
            cell.update(status="CALIBRATION_LINEAGE_MISMATCH", reason=broken,
                        lambda_fixed=None, lambda_hierarchical=None)
    result["current_lineage_mismatches"] = bad
    return result


def _evaluate(prepared, run_dir, job_index, calibration, models, expected_seeds, technical_only):
    started = time.monotonic()
    requested, seeds = _validate_request(models, expected_seeds, technical_only)
    role = "selection" if technical_only else "test"
    require(bool(getattr(prepared, "allow_test", False)) == (not technical_only),
            "Technical DEV evaluation is pretest-only; final Evaluate needs explicit allow_test")
    calibration = _current_calibration(calibration, job_index, run_dir, seeds, technical_only)
    reader = _Reader(prepared, run_dir, job_index, role, technical_only)
    bank = reader.bank()
    cohort_ids = _selection_scope(prepared, (0,), True) if technical_only else list(prepared.ids)
    originals = {uid: bank.customer(uid) for uid in cohort_ids}
    expected = {uid: prepared.clusters[uid] for uid, x in originals.items() if len(x["origins_ns"])}
    require(bool(expected), "Original quality support contains no evaluation customers")
    support_proof = None
    diagnostic = None
    if not technical_only:
        from .comparison_k3 import require_current_support_proof
        from .diagnostic_k5 import TargetContributionDiagnostic
        support_proof = require_current_support_proof(prepared, run_dir, bank, originals)
        require(len(expected) == 153 and set(expected.values()) == {0, 1, 2, 3, 4},
                "Production K5 evaluation retains the approved153 customers across all five clusters")
        diagnostic = TargetContributionDiagnostic(prepared, list(expected), calibration)
    # Months with zero original quality windows remain visible as zero support.
    month_support = ({"2020-07": []} if technical_only else
                     {f"2021-{month:02d}": [] for month in range(1, 13)})
    for uid in expected:
        months = originals[uid]["origins_ns"].astype("datetime64[ns]").astype("datetime64[M]").astype(str)
        for month in sorted(set(months)):
            month_support.setdefault(month, []).append(uid)
    rows = {key: [] for key in ("customer_seed", "monthly", "coverage", "seasonal", "paired_seasonal")}
    for model in MODELS:
        for seed in seeds:
            for uid in expected:
                cluster, original = expected[uid], originals[uid]
                predictions, statuses = {}, {}
                for method in ("global", "scratch", "full_ft", "l2sp"):
                    if model in requested:
                        name = _job_id(model, seed, method, None if method == "global" else cluster)
                        predictions[method], statuses[method] = reader.read(name, uid, original)
                    else:
                        predictions[method], statuses[method] = None, {"status": "NOT_REQUESTED_IN_THIS_INVOCATION"}
                seasonal = {f"seasonal_naive_{lag}h": {"prediction": original[f"seasonal_{lag}"],
                             "available_mask": np.isfinite(original[f"seasonal_{lag}"]), "lag_hours": lag}
                            for lag in (24, 168)}
                part = score_customer_block(model, uid, cluster, seed, original["origins_ns"], original["y"],
                                            predictions, calibration, statuses, seasonal,
                                            technical_only=technical_only)
                for key in rows:
                    rows[key].extend(part[key])
                if diagnostic is not None:
                    diagnostic.add(model, uid, cluster, seed, original, predictions, statuses, part["customer_seed"])
        log(f"EVALUATE {role} {model}: declared seeds={','.join(map(str,seeds))}, frozen quality support customers={len(expected)}")
    tables = summarize(rows["customer_seed"], expected, expected_seeds=seeds, models=MODELS,
                       month_rows=rows["monthly"], expected_month_customers=month_support,
                       seasonal_rows=rows["seasonal"], paired_seasonal_rows=rows["paired_seasonal"],
                       technical_only=technical_only)
    directory = Path(run_dir) / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    require(len(tables["cluster_summary"]) == (64 if technical_only else 320), "K5 cluster summary row count differs")
    require(len(tables["seed_summary"]) == (64 if technical_only else 192), "K5 seed summary row count differs")
    csv_tables = {
        "SUMMARY_64.csv": tables["summary"], "CUSTOMER_SEED.csv": rows["customer_seed"],
        "CUSTOMER.csv": tables["customer"], "SEED_SUMMARY.csv": tables["seed_summary"],
        "CLUSTER_SUMMARY.csv": tables["cluster_summary"], "MONTH_SUMMARY.csv": tables["month_summary"],
        "CUSTOMER_MONTH.csv": tables["customer_month"], "CUSTOMER_MONTH_SEED.csv": rows["monthly"],
        "COVERAGE.csv": rows["coverage"], "SEASONAL_SUMMARY.csv": tables["seasonal_summary"],
        "SEASONAL_CUSTOMER_SEED.csv": rows["seasonal"], "PAIRED_SEASONAL.csv": rows["paired_seasonal"],
        "PREDICTION_BANK_AUDIT.csv": reader.bindings(),
        "PREDICTION_FAILURES.csv": list(reader.failures.values())}
    files = {}
    for name, records in csv_tables.items():
        write_csv(directory / name, records)
        files[name] = {"rows": len(records), **file_identity(directory / name)}
    support = {"schema": "JEET_EWELD_K5_EVALUATION_SUPPORT_V1", "role": role, "unit": "kWh",
        "fixed_pretest_cohort_n": len(prepared.ids), "scoreable_role_customer_n": len(expected),
        "evaluation_scope_cohort_n": len(cohort_ids), "technical_only": technical_only,
        "original_quality_zero_role_window_customers": [u for u in cohort_ids if u not in expected],
        "quality_exclusions_are_not_model_failure_exclusions": True,
        "expected_customer_clusters": expected, "expected_month_customers": month_support,
        "expected_seeds": list(seeds), "original_role_bank_summary": bank.summary,
        "original_key_digest": bank.keys_digest,
        "customer_key_target_digests": {row["customer"]: row["key_target_digest"] for row in rows["customer_seed"]},
        "prediction_bank_bindings": reader.bindings(), "prediction_failures": list(reader.failures.values()),
        "calibration_fingerprint": calibration["coefficient_fingerprint"],
        "calibration_lineage_mismatches": calibration["current_lineage_mismatches"],
        "cohort_members_removed_for_model_failure": False,
        "primary_support_reduced_for_seasonal_missing_donors": False,
        "k3_k5_exact_support_audit_sha256": None if support_proof is None else support_proof["file_sha256"]}
    dump_json(directory / "SUPPORT.json", support)
    files["SUPPORT.json"] = file_identity(directory / "SUPPORT.json")
    diagnostic_report = None
    if diagnostic is not None:
        diagnostic_report = diagnostic.finish(directory, tables)
        files.update(diagnostic_report["files"])
        files["NOFIT_DIAGNOSTIC.json"] = file_identity(directory / "NOFIT_DIAGNOSTIC.json")
    complete = bool(tables["summary"]) and all(r["status"] in
        (("TECHNICAL_ONLY",) if technical_only else ("COMPLETE",)) for r in tables["summary"])
    result = {"schema": "JEET_EWELD_K5_EVALUATION_REPORT_V1",
        "status": "COMPLETE" if complete else "PARTIAL", "role": role,
        "primary_complete": tables["primary_complete"], "summary": tables["summary"],
        "analysis_partition": "STORED_SPECTRAL_K5_SEED42", "cluster_expected_rows": 64 if technical_only else 320,
        "cluster_actual_rows": len(tables["cluster_summary"]), "seed_expected_rows": 64 if technical_only else 192,
        "seed_actual_rows": len(tables["seed_summary"]),
        "k3_k5_exact_support_audit_sha256": None if support_proof is None else support_proof["file_sha256"],
        "no_fit_contribution_status": None if diagnostic_report is None else diagnostic_report["status"],
        "summary_expected_rows": 64, "summary_actual_rows": len(tables["summary"]),
        "requested_models": list(requested), "declared_matrix_models": list(MODELS),
        "expected_seeds": list(seeds), "technical_only": technical_only,
        "test_status": "NOT_OPENED_TECHNICAL_DEV_ONLY" if technical_only else "POST_HOC_SPECTRAL_K3_K5_PARTITION_SENSITIVITY_2021_ALREADY_OBSERVED",
        "calibration_fingerprint": calibration["coefficient_fingerprint"],
        "calibration_lineage_mismatches": calibration["current_lineage_mismatches"],
        "original_quality_customer_n": len(expected), "original_origin_count": sum(len(x["origins_ns"]) for x in originals.values()),
        "original_key_digest": bank.keys_digest, "files": files,
        "predictions_ensembled_before_metrics": False, "inferential_tests_performed": False,
        "neural_fit_performed_by_evaluation": False, "new_prediction_performed_by_evaluation": False,
        "wall_seconds": elapsed(started)}
    result["evaluation_fingerprint"] = fingerprint({key: result[key] for key in (
        "summary", "expected_seeds", "calibration_fingerprint", "original_key_digest", "files")})
    dump_json(directory / "METRICS.json", result)
    return result


def evaluate_run(prepared_allow_test_true, run_dir, job_index, calibration, models=MODELS, expected_seeds=SEEDS):
    """Evaluate already-created 2021 banks on all original keys, including partial matrices."""
    return _evaluate(prepared_allow_test_true, run_dir, job_index, calibration, models, expected_seeds, False)


def evaluate_development_smoke(prepared, run_dir, job_index, calibration):
    """Technical seed42/cluster0/DEV first7days only; never a final three-seed claim."""
    return _evaluate(prepared, run_dir, job_index, calibration, MODELS, (42,), True)
