"""Read the two accepted executions without loading a model or changing inputs.

The trust chain is: pinned Master manifest -> original contract/coefficient
records and accepted audit SHA -> evaluation fingerprint -> support bindings ->
prediction manifest SHA -> actual NPZ SHA -> exact customer/time/target bytes.
The raw prediction values are read only when a model/seed unit is evaluated.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import time

import numpy as np

from .common import NofitError, require, safe_under
from .source_statistics import StatisticsError, canonical_block, hierarchical_components, require_aligned

MODELS = ("dlinear", "nlinear", "tide", "tsmixer", "itransformer", "patchtst", "nbeats", "nhits")
SEEDS = (42, 123, 777)
PARTITIONS = ("K3", "K5")
METHODS = ("full_ft", "l2sp")
MONTH_COUNTS = dict(zip((f"2021-{m:02d}" for m in range(1, 13)),
                       (153, 153, 152, 151, 149, 145, 141, 137, 135, 133, 126, 126)))
SIZES = {"K3": [66, 48, 42], "K5": [41, 41, 36, 18, 20]}
RUNS = {
    "K3": {"relative_path": "eweld/results/forecast_k3_8model_v1/runs/main_v1_826ed2c65a037a1f92bd7021",
           "fingerprint": "826ed2c65a037a1f92bd70211f02b73f17e9a20931861410b53132cb3414fd94",
           "audit_sha256": "56f7b05b26d4df551a74b8a40112cafa0426afb38109c4615e92e7230d0c3b9d",
           "module": "jeet_forecast_v1", "config": "forecast_k3_8model_v1"},
    "K5": {"relative_path": "eweld/results/forecast_spectral_k5_v1/runs/main_v1_0afc08a3ce69144de1669435",
           "fingerprint": "0afc08a3ce69144de16694357dc78f89e4d88151c7a84fa4bd129beea39e00bb",
           "audit_sha256": "9eaf85a6a3d0ea72f0237790fc3f9038707bc96d9010078204c5262eef0d921c",
           "module": "jeet_forecast_k5_v1", "config": "forecast_spectral_k5_v1"},
}
MASTER_MANIFEST_SHA256 = "3d0eebbb250acc5088a074047c72aa8bc616e53797c6d650eb7c5c4a9fcba8cb"
STATISTICS_SHA256 = "e55a5600ea20e02c31d03678911ce5aaea6b28753279a5c777324a0b8a573f37"
GOOD = {"COMPLETE", "IMPORTED_VERIFIED", "REUSED_VERIFIED"}


def _digest(value):
    """Exactly the original scientific JSON identity, including UTF-8 handling."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _read(path):
    path = Path(path)
    for attempt in range(5):
        try:
            return path.read_bytes()
        except FileNotFoundError as exc:
            raise NofitError("Required original input/cache is missing: " + str(path) +
                             "; no training, forward inference, or regeneration is permitted.") from exc
        except OSError as exc:
            if attempt == 4 or not (isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32, 33)):
                raise NofitError("Cannot read original input: " + str(path) + "; " + str(exc)) from exc
            time.sleep(.1 * (attempt + 1))


def _json_bytes(payload, path):
    try:
        return json.loads(payload.decode("utf-8-sig"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError, UnicodeError) as exc:
        raise NofitError("Invalid finite JSON input: " + str(path)) from exc


def _file(path, base, records, expected=None):
    path = Path(path)
    payload = _read(path)
    identity = {"relative_path": path.relative_to(base).as_posix(),
                "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
    if expected is not None:
        require(identity["sha256"] == expected["sha256"] and
                ("bytes" not in expected or identity["bytes"] == expected["bytes"]),
                "Original input identity differs from accepted evidence: " + str(path))
    records[identity["relative_path"]] = identity
    return payload, identity


def _csv(payload, path):
    try:
        return list(csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline="")))
    except (UnicodeError, csv.Error) as exc:
        raise NofitError("Invalid coefficient/summary CSV: " + str(path)) from exc


def _near(actual, expected, label):
    if expected is None:
        require(actual in (None, "", "None", "null"), "Expected an undefined source value: " + label)
        return
    try:
        left, right = float(actual), float(expected)
    except (ValueError, TypeError) as exc:
        raise NofitError("Expected a numeric source value: " + label) from exc
    require(math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12),
            "Source coefficient/precision differs: " + label + f"; actual={actual!r}; expected={expected!r}")


def _json_field(row, key):
    value = row[key]
    return json.loads(value) if isinstance(value, str) else value


def _bool(value):
    require(value in (True, False, "True", "False", "true", "false"), "Invalid explicit boolean")
    return value in (True, "True", "true")


def _derive_coefficient(partition, row, expected, membership):
    model, method, cluster = row["model"], row["method"], int(row["cluster"])
    label = f"{partition}/{model}/{method}/c{cluster}"
    require(model in MODELS and method in METHODS and cluster in range(len(SIZES[partition])),
            "Undeclared calibration cell: " + label)
    require(row["status"] == "COMPLETE" and not _bool(row["technical_only"]), "Incomplete/technical coefficient: " + label)
    require(_json_field(row, "expected_seeds") == list(SEEDS) and int(row["completed_seed_count"]) == 3,
            "Coefficient seed support differs: " + label)
    require(not _json_field(row, "missing") and not _json_field(row, "structural_fallback_blocks"),
            "Missing or fallback calibration cannot be used: " + label)
    n = sum(c == cluster for c in membership.values())
    require(int(row["actual_local_train_n"]) == int(row["pretest_n"]) == n == SIZES[partition][cluster],
            "Calibration n is not the actual fixed local TRAIN membership: " + label)
    fixed = _json_field(row, "fixed")
    require(fixed["expected_seeds"] == list(SEEDS) and fixed["primary_three_seed_eligible"] is True
            and fixed["technical_only"] is False, "Fixed lambda is not accepted three-seed production: " + label)
    _near(row["lambda_fixed"], fixed["lambda_fixed"], label + "/fixed")
    gains = _json_field(row, "seed_gains")
    require([r["seed"] for r in gains] == list(SEEDS), "DEV gain seed slots/order differ: " + label)
    components = hierarchical_components(float(row["lambda_fixed"]), [g["gain_pct"] for g in gains], n)
    for key, value in components.items():
        require(key in row, "Missing source hierarchical component: " + label + "/" + key)
        if isinstance(value, bool):
            require(_bool(row[key]) == value, "Source boolean differs: " + label + "/" + key)
        elif value is None or isinstance(value, (int, float)):
            _near(row[key], value, label + "/" + key)
        else:
            require(row[key] == value, "Source definition differs: " + label + "/" + key)
    # Exact original multiplication order; no re-selection and no division by size.
    unrounded = components["lambda_fixed"] * components["f_seed"] * 1.0 * components["stability_factor"]
    size1 = float(min(1., max(0., round(unrounded / .05) * .05)))
    zero_reason = None if size1 else ("NO_VALID_GAIN" if components["finite_gain_seed_count"] == 0 else
                    "FIXED_SELECTED_ZERO" if components["lambda_fixed"] == 0 else
                    "NO_POSITIVE_SEED_GAIN" if components["f_seed"] == 0 else "ATTENUATION_OR_ROUNDING_ZERO")
    for key in ("actual_local_train_n", "lambda_fixed", "f_seed", "effective_size_factor", "stability_factor", "lambda_hierarchical"):
        _near(components[key], expected[key], label + "/Master_expected/" + key)
    _near(unrounded, expected["size1_unrounded_metadata_derivation"], label + "/Master_size1_unrounded")
    _near(size1, expected["size1_lambda_metadata_derivation"], label + "/Master_size1_lambda")
    changed = components["lambda_hierarchical"] != size1
    require(changed == _bool(expected["lambda_changed"]), "Master coefficient-change flag differs: " + label)
    return {"partition": partition, "model": model, "method": method, "cluster": cluster,
            **components, "analysis_variant": "size_factor_one",
            "official_effective_size_factor": components["effective_size_factor"],
            "official_zero_reason": components["zero_reason"],
            "effective_size_factor": 1.0, "size1_effective_size_factor": 1.0,
            "lambda_size1_unrounded": unrounded, "lambda_size1": size1,
            "lambda_changed": changed, "size1_zero_reason": zero_reason,
            "expected_seeds": list(SEEDS), "seed_gains": gains,
            "source_hierarchical_components": components,
            "official_reconstruction_pass": True, "master_expected_coefficient_pass": True,
            "new_fixed_lambda_selection": False, "new_training_or_forward": False}


def coefficient_records(context):
    """Reconstruct 128 official cells, then change only their size multiplier."""
    expected = context["expected_coefficients"]
    expected_index = {}
    for row in expected:
        key = (row["partition"], row["model"], row["method"], int(row["cluster"]))
        require(key not in expected_index, "Duplicate Master expected coefficient")
        expected_index[key] = row
    planned = {(p, m, how, c) for p in PARTITIONS for m in MODELS for how in METHODS for c in range(len(SIZES[p]))}
    require(set(expected_index) == planned, "Master coefficient matrix must contain exactly the declared 128 cells")
    result = []
    for partition in PARTITIONS:
        data = context["partitions"][partition]
        observed = set()
        for row in data["coefficient_source_rows"]:
            key = (partition, row["model"], row["method"], int(row["cluster"]))
            require(key in planned and key not in observed, "Unexpected or duplicate source coefficient")
            observed.add(key)
            result.append(_derive_coefficient(partition, row, expected_index[key], data["membership"]))
        require(observed == {k for k in planned if k[0] == partition}, "Original coefficient matrix is incomplete")
        selected = [r for r in result if r["partition"] == partition]
        require(sum(r["lambda_changed"] for r in selected) == {"K3": 44, "K5": 78}[partition],
                "Reconstructed coefficient-change count differs from Master")
        _near(min(r["lambda_size1"] for r in selected), 0, "size1 minimum")
        _near(max(r["lambda_size1"] for r in selected), {"K3": .85, "K5": .9}[partition], "size1 maximum")
    require(len(result) == 128, "Coefficient reconstruction did not produce 128 cells")
    return result


def _job_name(model, seed, method, cluster):
    return f"{model}_seed{seed}_{method}_" + ("all" if cluster is None else f"c{cluster}")


def _validate_contract(partition, contract):
    fixed = RUNS[partition]
    require(contract["status"] == "FROZEN_BEFORE_TEST" and contract["execution_fingerprint"] == fixed["fingerprint"]
            and contract["run_relative_path"] == fixed["relative_path"], "Wrong production execution contract: " + partition)
    s = contract["settings"]
    require(s["seeds"] == list(SEEDS) and set(s["models"]) == set(MODELS), "Declared model/seed matrix differs")
    require((s["history"], s["horizon"], s["origin_stride_hours"], s["unit"]) == (504, 24, 24, "kWh"),
            "Accepted window/unit contract differs")
    require(s["splits"] == {"train": ["2018-01-01", "2020-01-01"], "monitor": ["2020-01-01", "2020-07-01"],
                            "selection": ["2020-07-01", "2021-01-01"], "test": ["2021-01-01", "2022-01-01"]},
            "Accepted split contract differs")
    require(s["prediction_clipping"] is None and s["target_presence_fraction"] == 1.0, "Target/clipping contract differs")
    require(s["cluster_sizes"] == SIZES[partition] and len(contract["ordered_ids"]) == 156
            and len(set(contract["ordered_ids"])) == 156, "Accepted TRAIN cohort/order differs")
    membership = {u: int(v) for u, v in contract["fixed_membership"].items()}
    require(set(membership) == set(contract["ordered_ids"]) and
            [sum(v == c for v in membership.values()) for c in range(len(SIZES[partition]))] == SIZES[partition],
            "Accepted partition membership differs")
    require(s["calibration"]["n0"] == 75 and s["calibration"]["round_step"] == .05 and
            s["calibration"]["stability_floor_gain_percentage_points"] == .1, "Accepted hierarchical definition differs")
    return membership


def inspect_sources(root: Path, authority_dir: Path) -> dict:
    """Check accepted metadata and required cache existence; do not read NPZ yet.

    File identities in the returned context are relative to the workspace, so
    the scientific source identity remains portable between computers.
    """
    root, authority_dir = Path(root).resolve(), Path(authority_dir).resolve()
    source_files, authority_files = {}, {}
    manifest_payload, _ = _file(safe_under(authority_dir, "FILE_MANIFEST.json"), authority_dir, authority_files,
                                {"sha256": MASTER_MANIFEST_SHA256})
    master_manifest = _json_bytes(manifest_payload, "Master FILE_MANIFEST.json")
    anchors = {r["path"]: r for r in master_manifest["files"]}
    require(len(anchors) == len(master_manifest["files"]), "Duplicate Master manifest paths")

    def authority(relative):
        require(relative in anchors, "Missing authoritative input identity: " + relative)
        return _file(safe_under(authority_dir, relative), authority_dir, authority_files, anchors[relative])[0]

    def current(relative, expected=None):
        return _file(safe_under(root, relative), root, source_files, expected)

    trusted = _json_bytes(authority("source_records/K5/K3_K5_TEST_SUPPORT_AUDIT.json"), "accepted exact support")
    require(trusted["status"] == "PASS" and trusted["expected_customers"] == trusted["verified_customers"] == 153
            and trusted["actual_npz_bytes_rehashed"] is True and trusted["actual_origins_and_targets_compared"] is True
            and trusted["support_intersection_or_customer_removal"] is False,
            "Master exact K3/K5 support evidence is not accepted")
    require(trusted["source_execution_fingerprint"] == RUNS["K3"]["fingerprint"] and
            trusted["consumer_execution_fingerprint"] == RUNS["K5"]["fingerprint"], "Exact support run identities differ")
    trusted_ids = trusted["ordered_test_customers"]
    require(len(trusted_ids) == len(set(trusted_ids)) == 153 and
            set(trusted["customer_key_target_digests"]) == set(trusted_ids), "Trusted exact TEST cohort differs")
    context = {"schema": "JEET_EWELD_NOFIT_INPUT_CONTEXT_V1", "root": str(root), "authority_dir": str(authority_dir),
               "partitions": {}, "expected_coefficients": _csv(authority("evidence/K3_K5_SIZE_FACTOR_ONE_EXPECTED_COEFFICIENTS128.csv"), "Master coefficients")}
    statistics_payload = authority("source_code_reference/K5/eweld/code/jeet_forecast_k5_v1/statistics.py")
    require(hashlib.sha256(statistics_payload).hexdigest() == STATISTICS_SHA256, "Accepted statistics source identity differs")
    require(hashlib.sha256(_read(Path(__file__).with_name("source_statistics.py"))).hexdigest() == STATISTICS_SHA256,
            "Vendored original statistics source is not byte-identical to accepted source")

    for partition in PARTITIONS:
        fixed, prefix = RUNS[partition], "source_records/" + partition + "/"
        run_rel = fixed["relative_path"]
        contract_payload = authority(prefix + "EXECUTION_CONTRACT.json")
        current(run_rel + "/EXECUTION_CONTRACT.json", anchors[prefix + "EXECUTION_CONTRACT.json"])
        contract = _json_bytes(contract_payload, partition + " contract")
        membership = _validate_contract(partition, contract)
        for name in ("SOURCE_MANIFEST.json", "RUN_STATUS.json", "TRAIN_DEV_STATUS.json", "TEST_SUPPORT.json", "calibration/COEFFICIENTS.csv"):
            authority(prefix + name)
            current(run_rel + "/" + name, anchors[prefix + name])
        require(_json_bytes(authority(prefix + "SOURCE_MANIFEST.json"), "source manifest") == contract["source"],
                "Accepted contract/source manifest mismatch")
        run_status = _json_bytes(authority(prefix + "RUN_STATUS.json"), "run status")
        expected_paths = 8 * 3 * (1 + 3 * len(SIZES[partition]))
        require(run_status["status"] == run_status["calibration_status"] == run_status["evaluation_status"] == "COMPLETE"
                and run_status["train_dev"]["completed_paths"] == expected_paths
                and run_status["train_dev"]["structural_global_fallback"] == 0, "Accepted execution is not complete")
        # Verify original source files as ordinary bytes, without importing their model modules.
        require(_digest({k: v for k, v in contract["source"].items() if k != "fingerprint"}) == contract["source"]["fingerprint"],
                "Frozen source fingerprint differs")
        module_rel = "eweld/code/" + fixed["module"] + "/"
        for row in contract["source"]["files"]:
            current(module_rel + row["path"], row)
        for name, identity in contract["source"].get("shared_operational_source", {}).items():
            current("eweld/code/" + name, identity)
        current("eweld/configs/" + fixed["config"] + "/ORIGINAL_SOURCE_MANIFEST.json",
                {"sha256": contract["source"]["original_source_manifest_sha256"]})
        for name, sha in contract["source"]["authority_sha256"].items():
            current("eweld/configs/" + fixed["config"] + "/authority/" + name, {"sha256": sha})
        audit_payload, audit_identity = current(run_rel + "/EXECUTION_AUDIT.json", {"sha256": fixed["audit_sha256"]})
        audit = _json_bytes(audit_payload, partition + " execution audit")
        require(audit["status"] == "PASS" and audit["execution_fingerprint"] == fixed["fingerprint"], "Accepted execution audit differs")
        metrics_payload, _ = current(run_rel + "/evaluation/METRICS.json")
        metrics = _json_bytes(metrics_payload, partition + " original metrics")
        evaluation_fp = _digest({key: metrics[key] for key in ("summary", "expected_seeds", "calibration_fingerprint", "original_key_digest", "files")})
        require(evaluation_fp == metrics["evaluation_fingerprint"] == audit["evaluation_fingerprint"],
                "Accepted evaluation fingerprint differs: " + partition)
        require(metrics["status"] == "COMPLETE" and metrics["primary_complete"] is True and
                metrics["expected_seeds"] == list(SEEDS) and metrics["technical_only"] is False,
                "Original evaluation is incomplete/technical")
        support_payload, _ = current(run_rel + "/evaluation/SUPPORT.json", metrics["files"]["SUPPORT.json"])
        support = _json_bytes(support_payload, partition + " original evaluation support")
        require(support["role"] == "test" and support["unit"] == "kWh" and support["technical_only"] is False
                and support["expected_seeds"] == list(SEEDS) and not support["prediction_failures"]
                and not support["calibration_lineage_mismatches"] and support["cohort_members_removed_for_model_failure"] is False,
                "Original TEST support/lineage is not complete")
        expected = {u: membership[u] for u in trusted_ids}
        require(support["expected_customer_clusters"] == expected and
                support["customer_key_target_digests"] == trusted["customer_key_target_digests"],
                "Exact accepted customer/target support changed; same-count substitutes are not allowed")
        month_support = support["expected_month_customers"]
        require(set(month_support) == set(MONTH_COUNTS), "Original monthly support keys differ")
        for month, ids in month_support.items():
            require(len(ids) == len(set(ids)) == MONTH_COUNTS[month] and set(ids).issubset(trusted_ids),
                    "Original monthly cohort differs: " + month)
        test_support = _json_bytes(authority(prefix + "TEST_SUPPORT.json"), partition + " TEST support")
        counts = test_support["actual"]["window_counts_per_customer"]
        require(test_support["actual_customer_ids"] == trusted_ids and
                test_support["zero_window_customer_ids"] == ["U123", "U134", "U245"] and
                sum(counts.values()) == 51360 and
                {u: counts[u] * 24 for u in trusted_ids} == trusted["target_counts"], "Original TEST window support differs")
        data = {"run_dir": str(safe_under(root, run_rel)), "run_relative_path": run_rel,
                "execution_fingerprint": fixed["fingerprint"], "source_manifest_fingerprint": contract["source"]["fingerprint"],
                "membership": membership, "ordered_ids": contract["ordered_ids"], "expected_customers": trusted_ids,
                "expected_customer_clusters": expected, "expected_month_customers": month_support,
                "expected_month_counts": dict(MONTH_COUNTS), "key_target_digests": trusted["customer_key_target_digests"],
                "test_window_counts": {u: counts[u] for u in trusted_ids}, "official": {}, "jobs": {},
                "coefficient_source_rows": _csv(authority(prefix + "calibration/COEFFICIENTS.csv"), "original coefficients"),
                "calibration_fingerprint": audit["calibration_fingerprint"], "evaluation_fingerprint": evaluation_fp,
                "execution_audit_identity": audit_identity}
        for name in ("SUMMARY_64", "SEED_SUMMARY", "CLUSTER_SUMMARY", "SEASONAL_SUMMARY"):
            authority(prefix + "evaluation/" + name + ".csv")
            relative = run_rel + "/evaluation/" + name + ".csv"
            current(relative, anchors[prefix + "evaluation/" + name + ".csv"])
            if name + ".csv" in metrics["files"]:
                current(relative, metrics["files"][name + ".csv"])
            data["official"][name] = str(safe_under(root, relative))
        monthly_ref = "source_records/monthly/" + partition + "_MONTH_SUMMARY.csv"
        authority(monthly_ref)
        current(run_rel + "/evaluation/MONTH_SUMMARY.csv", anchors[monthly_ref])
        data["official"]["MONTH_SUMMARY"] = str(safe_under(root, run_rel + "/evaluation/MONTH_SUMMARY.csv"))
        # Customer tables are fingerprint-bound and allow meaningful official-score rechecks.
        for name in ("CUSTOMER", "CUSTOMER_SEED"):
            relative = run_rel + "/evaluation/" + name + ".csv"
            current(relative, metrics["files"][name + ".csv"])
            data["official"][name] = str(safe_under(root, relative))
        calibration_payload, _ = current(run_rel + "/calibration/CALIBRATION.json")
        calibration = _json_bytes(calibration_payload, partition + " calibration")
        calibration_keys = ["schema", "expected_seeds", "technical_only", "cells", "customer_key_target_digests", "fit_lineage", "prediction_bank_bindings"]
        if partition == "K5":
            calibration_keys.append("analysis_partition")
        require(_digest({key: calibration[key] for key in calibration_keys}) == calibration["coefficient_fingerprint"] == audit["calibration_fingerprint"],
                "Accepted calibration fingerprint differs")
        require(calibration["status"] == "COMPLETE" and calibration["technical_only"] is False and
                len(calibration["cells"]) == 16 * len(SIZES[partition]), "Original calibration matrix differs")
        # CSV and fingerprinted JSON cells must encode the same coefficient values.
        json_cells = {(r["model"], r["method"], int(r["cluster"])): r for r in calibration["cells"]}
        require(len(json_cells) == len(calibration["cells"]), "Duplicate original calibration JSON cells")
        for row in data["coefficient_source_rows"]:
            cell = json_cells[(row["model"], row["method"], int(row["cluster"]))]
            for key in ("lambda_fixed", "lambda_hierarchical", "f_seed", "stability_factor", "effective_size_factor"):
                _near(row[key], cell[key], partition + "/calibration CSV-JSON/" + key)
            require(_json_field(row, "seed_gains") == cell["seed_gains"], "DEV seed gain CSV/JSON evidence differs")
        registry_payload, _ = current(run_rel + "/JOB_REGISTER.json")
        registry = _json_bytes(registry_payload, partition + " JOB_REGISTER")
        registry_rows = {r["job_id"]: r for r in registry["rows"]}
        audited_jobs = {r["job_id"]: r for r in audit["job_evidence"]}
        planned = {_job_name(m, s, how, c) for m in MODELS for s in SEEDS
                   for how in ("global", "scratch", "full_ft", "l2sp")
                   for c in ([None] if how == "global" else range(len(SIZES[partition])))}
        require(registry["expected_paths"] == expected_paths and set(registry_rows) == set(audited_jobs) == planned
                and len(registry["rows"]) == len(registry_rows), "Recorded production job matrix differs")
        bindings = {b["job_id"]: b for b in support["prediction_bank_bindings"]}
        require(set(bindings) == planned and len(bindings) == len(support["prediction_bank_bindings"]),
                "Original evaluation prediction bindings are incomplete")
        for name, registry_row in registry_rows.items():
            proof = audited_jobs[name]
            require(registry_row["status"] in GOOD and proof["verified"] is True and
                    registry_row["fingerprint"] == proof["fingerprint"] and
                    registry_row["best_state_sha256"] == proof["best_state_sha256"] and
                    registry_row["global_fallback"] is False and registry_row["technical_only"] is False,
                    "Job is not an accepted completed neural state: " + name)
            if registry_row["method"] == "scratch":
                continue
            job = _inspect_job(root, partition, contract, data, registry_row, bindings[name], current)
            data["jobs"][name] = job
        context["partitions"][partition] = data
    left, right = (context["partitions"][p] for p in PARTITIONS)
    require(left["ordered_ids"] == right["ordered_ids"] and left["expected_month_customers"] == right["expected_month_customers"],
            "K3/K5 exact cohort or monthly support differs")
    for model in MODELS:
        for seed in SEEDS:
            name = _job_name(model, seed, "global", None)
            a, b = left["jobs"][name], right["jobs"][name]
            require(a["spec"]["fingerprint"] == b["spec"]["fingerprint"] and
                    a["summary"]["best_state_sha256"] == b["summary"]["best_state_sha256"],
                    "K5 Global is not the accepted same-model/seed K3 dependency")
            require({u: (v["key_target_digest"], v["key_digest"]) for u, v in a["manifest"]["files"].items()} ==
                    {u: (v["key_target_digest"], v["key_digest"]) for u, v in b["manifest"]["files"].items()},
                    "K3/K5 shared Global exact prediction support differs")
    context["coefficients"] = coefficient_records(context)
    context["source_files"] = sorted(source_files.values(), key=lambda r: r["relative_path"])
    context["authority_files"] = sorted(authority_files.values(), key=lambda r: r["relative_path"])
    context["source_identity_fingerprint"] = _digest({"source_files": context["source_files"],
         "authority_files": context["authority_files"], "test_key_target_digests": trusted["customer_key_target_digests"],
         "test_target_counts": trusted["target_counts"], "coefficient_identity": _digest(context["coefficients"])})
    context["declared_prediction_file_count"] = sum(len(j["manifest"]["files"]) for p in context["partitions"].values() for j in p["jobs"].values())
    context["prediction_payloads_read_by_inspection"] = False
    context["new_training_or_forward"] = False
    return context


def _inspect_job(root, partition, contract, data, registry_row, binding, current):
    name = registry_row["job_id"]
    job_rel = data["run_relative_path"] + "/jobs/" + name
    identities = []
    docs = []
    for file in ("FORECAST_JOB.json", "training_summary.json", "predictions/test/PREDICTION_BANK.json"):
        expectation = {"sha256": binding["prediction_manifest_sha256"]} if file.endswith("PREDICTION_BANK.json") else None
        payload, identity = current(job_rel + "/" + file, expectation)
        docs.append(_json_bytes(payload, job_rel + "/" + file))
        identities.append(identity)
    spec, summary, bank = docs
    model, seed, method, cluster = registry_row["model"], registry_row["seed"], registry_row["method"], registry_row["cluster"]
    require(name == _job_name(model, seed, method, cluster) and model in MODELS and seed in SEEDS and
            method in ("global", "full_ft", "l2sp"), "Unexpected raw prediction generation coordinates")
    expected_ids = data["ordered_ids"] if method == "global" else [u for u in data["ordered_ids"] if data["membership"][u] == cluster]
    require(spec["job_id"] == name and (spec["model"], spec["seed"], spec["method"], spec["cluster"]) == (model, seed, method, cluster)
            and spec["ids"] == expected_ids and spec["technical_only"] is False, "Prediction spec/customer/channel order differs: " + name)
    scientific = {k: v for k, v in spec.items() if k not in ("fingerprint", "scientific_spec_sha256", "anchor_state_path", "identity_policy")}
    require(_digest(scientific) == spec["fingerprint"] == spec["scientific_spec_sha256"] == registry_row["fingerprint"],
            "Original job scientific identity differs: " + name)
    require((spec["history"], spec["horizon"]) == (504, 24) and
            spec["data_semantic_identity"]["ordered_ids"] == expected_ids and spec["data_semantic_identity"]["unit"] == "kWh",
            "Stored raw prediction data contract differs")
    if not (partition == "K5" and method == "global"):
        require(spec["source_semantic_identity"] == contract["source"] and spec["runtime_version_identity"] == contract["runtime_version_identity"],
                "Job source/runtime is not bound to accepted production contract: " + name)
        role = "all" if cluster is None else str(cluster)
        for split in ("train", "monitor"):
            require(spec["data_semantic_identity"][split] == contract["role_identities"][role][split] and
                    spec["data_semantic_identity"][split + "_keys"] == contract["role_support"][role][split]["keys_digest"],
                    "Job role data/keys differ from accepted contract: " + name)
    require(summary["status"] in GOOD and summary["fingerprint"] == spec["fingerprint"] and
            (summary["model"], summary["seed"], summary["method"]) == (model, seed, method) and
            summary["ids"] == expected_ids and summary["best_state_sha256"] == registry_row["best_state_sha256"] and
            summary["fit_contract"]["technical_only"] is False, "Training summary generation identity differs: " + name)
    require(bank["schema"] == "JEET_EWELD8_PREDICTION_BANK_V1" and bank["status"] == "COMPLETE" and
            bank["role"] == "test" and bank["unit"] == "kWh" and bank["technical_only"] is False and
            bank["forecast_clipping"] is False and bank["target_values_used_in_forward"] is False and
            bank["role_customer_support_preserved"] is True, "Raw TEST prediction bank policy differs: " + name)
    require(bank["job_fingerprint"] == summary["fingerprint"] == binding["job_fingerprint"] and
            bank["best_state_sha256"] == summary["best_state_sha256"] == binding["best_state_sha256"] and
            bank["input_digest"] == binding["input_digest"] and bank["key_digest"] == binding["original_key_digest"] and
            binding["status"] == "VERIFIED_MANIFEST" and bank["ordered_ids"] == expected_ids,
            "Raw prediction bank lineage differs: " + name)
    expected_files = {u for u in expected_ids if u in data["expected_customer_clusters"]}
    require(set(bank["files"]) == expected_files and bank["customers"] == len(expected_files) == binding["customers"] and
            bank["origins"] == sum(data["test_window_counts"][u] for u in expected_files),
            "Raw prediction customer/origin support differs: " + name)
    bank_dir = safe_under(root, job_rel + "/predictions/test")
    for uid, row in bank["files"].items():
        require(row["relative_path"] == uid + ".npz" and row["origins"] == data["test_window_counts"][uid],
                "Unexpected original NPZ path/origin count: " + name + "/" + uid)
        path = safe_under(bank_dir, row["relative_path"])
        require(path.is_file(), "Required original pointwise prediction cache is missing: " + str(path) +
                "; summaries cannot substitute for raw arrays; no training or forward inference will run.")
        require(path.stat().st_size == row["bytes"], "Original prediction cache byte length differs: " + str(path))
    return {"spec": {key: spec[key] for key in ("job_id", "model", "method", "seed", "cluster", "ids", "fingerprint")},
            "summary": {"best_state_sha256": summary["best_state_sha256"], "fingerprint": summary["fingerprint"]},
            "manifest": bank, "manifest_path": str(bank_dir / "PREDICTION_BANK.json"),
            "bank_dir": str(bank_dir), "identities": identities}


def _array_hash(*arrays):
    # Copied literally in meaning from the accepted data.array_hash, without importing model code.
    digest = hashlib.sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(json.dumps(list(array.shape)).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _load_customer(root, partition_context, job, uid):
    bank = job["manifest"]
    require(uid in bank["files"], "No raw prediction for exact required customer: " + uid)
    row = bank["files"][uid]
    path = safe_under(Path(job["bank_dir"]), row["relative_path"])
    payload = _read(path)
    sha = hashlib.sha256(payload).hexdigest()
    require(len(payload) == row["bytes"] and sha == row["sha256"], "Original raw prediction SHA/length mismatch: " + str(path))
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            required = {"origins_ns", "y", "prediction", "customer_id", "role", "unit", "job_fingerprint"}
            require(set(z.files) == required, "Original raw NPZ fields differ: " + str(path))
            for key, expected in (("customer_id", uid), ("role", "test"), ("unit", "kWh"), ("job_fingerprint", job["spec"]["fingerprint"])):
                require(z[key].shape == () and z[key].dtype.kind in "US" and z[key].item() == expected,
                        "Raw NPZ customer/role/unit/generation identity mismatch: " + str(path) + "/" + key)
            raw_t, raw_y, raw_p = z["origins_ns"], z["y"], z["prediction"]
            require(raw_t.dtype == np.dtype("int64") and raw_y.dtype == np.dtype("float64") and raw_p.dtype == np.dtype("float64"),
                    "Original prediction dtype changed; no silent downcast is permitted: " + str(path))
            t, y, canonical = canonical_block(uid, raw_t, raw_y)
            require(canonical == partition_context["key_target_digests"][uid],
                    "Exact original time/target keys differ (same-count substitution rejected): " + str(path))
            require(len(t) == row["origins"] == partition_context["test_window_counts"][uid], "Original origin count differs")
            require(_array_hash(t.astype("<i8"), y.astype("<f8")) == row["key_target_digest"], "Raw NPZ target digest differs")
            require(_digest({"uid": uid, "origins_ns": t.tolist(), "horizon": 24, "unit": "kWh"}) == row["key_digest"],
                    "Raw NPZ time/channel key digest differs")
            months = set(t.astype("datetime64[ns]").astype("datetime64[M]").astype(str).tolist())
            expected_months = {month for month, ids in partition_context["expected_month_customers"].items() if uid in ids}
            require(months == expected_months and months.issubset(MONTH_COUNTS), "Exact customer/month support differs: " + uid)
            require(raw_p.shape == y.shape and np.isfinite(raw_p).all(), "Raw prediction shape/nonfinite values differ: " + str(path))
            t, y, prediction = t.copy(), y.copy(), raw_p.copy()
            evidence = {"relative_path": path.relative_to(root).as_posix(), "sha256": sha, "bytes": len(payload),
                        "customer": uid, "job_id": job["spec"]["job_id"], "job_fingerprint": job["spec"]["fingerprint"],
                        "origins_dtype": str(raw_t.dtype), "y_dtype": str(raw_y.dtype), "prediction_dtype": str(raw_p.dtype),
                        "origins": len(t), "target_count": int(y.size), "customer_key_target_digest": canonical,
                        "actual_bytes_hashed": True, "exact_original_keys_targets_verified": True}
    except NofitError:
        raise
    except (ValueError, KeyError, OSError, TypeError, StatisticsError) as exc:
        raise NofitError("Invalid stored prediction payload: " + str(path) + "; " + str(exc)) from exc
    return t, y, prediction, evidence


def iter_blocks(context, partition, model, seed):
    """Yield one exact customer block at a time, retaining no full prediction bank."""
    require(partition in PARTITIONS and model in MODELS and seed in SEEDS, "Undeclared no-fit unit")
    root = Path(context["root"])
    data = context["partitions"][partition]
    relevant = [j for j in data["jobs"].values() if j["spec"]["model"] == model and j["spec"]["seed"] == seed]
    require(len(relevant) == 1 + 2 * len(SIZES[partition]), "Required Global/local raw bank matrix is incomplete")
    for job in relevant:
        for expected in job["identities"]:
            payload = _read(safe_under(root, expected["relative_path"]))
            require(len(payload) == expected["bytes"] and hashlib.sha256(payload).hexdigest() == expected["sha256"],
                    "Original generation metadata changed after Check: " + expected["relative_path"])
    global_job = data["jobs"][_job_name(model, seed, "global", None)]
    for uid in data["expected_customers"]:
        cluster = data["expected_customer_clusters"][uid]
        origins, target, global_pred, ge = _load_customer(root, data, global_job, uid)
        predictions, identities = [], [ge]
        for method in METHODS:
            job = data["jobs"][_job_name(model, seed, method, cluster)]
            local_t, local_y, local_p, evidence = _load_customer(root, data, job, uid)
            require_aligned(uid, origins, target, local_t, local_y)
            predictions.append(local_p)
            identities.append(evidence)
        yield (uid, cluster, origins, target, global_pred, predictions[0], predictions[1],
               {"partition": partition, "model": model, "seed": seed, "customer": uid, "cluster": cluster,
                "customer_key_target_digest": ge["customer_key_target_digest"], "files": identities,
                "same_customer_origin_horizon_target": True, "source_execution_fingerprint": data["execution_fingerprint"]})


def transfer_files(context):
    """Declare exactly the inputs needed to repeat this analysis on another PC.

    These are expected identities; the packer must hash the bytes it writes.
    This list deliberately excludes checkpoints, DEV arrays, scratch-model
    arrays, raw/hourly caches, and the virtual environment.
    """
    root = Path(context["root"])
    result = {row["relative_path"]: dict(row) for row in context["source_files"]}
    for data in context["partitions"].values():
        for job in data["jobs"].values():
            for entry in job["manifest"]["files"].values():
                path = safe_under(Path(job["bank_dir"]), entry["relative_path"])
                relative = path.relative_to(root).as_posix()
                identity = {"relative_path": relative, "bytes": entry["bytes"], "sha256": entry["sha256"]}
                require(relative not in result or result[relative] == identity, "Conflicting transfer input identity: " + relative)
                result[relative] = identity
    return [result[key] for key in sorted(result)]
