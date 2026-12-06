"""NOFIT diagnostic orchestration; consumes stored arrays, never models."""
from __future__ import annotations

from collections import defaultdict
import csv
import math
from pathlib import Path
import traceback

import numpy as np

from .compute import (ContributionAccumulator, TargetFactsAccumulator,
                      train_positive_p10, aggregate_contributions, TARGET_BINS)
from .io_utils import (CSVStream, DiagnosticError, csv_rows, file_record, fingerprint,
                       hash_file, load_json, say, stamp, utc_now, verify_file,
                       within, write_csv, write_json, write_text, atomic_bytes)

PERFECT_CUSTOMERS = ("U89", "U117", "U121", "U209")
RAW_METHODS = ("global", "scratch", "full_ft", "l2sp")


def require(condition, message):
    if not condition:
        raise DiagnosticError(message)


def key(row):
    return (str(row["model"]), str(row["method"]), str(row["customer"]), int(row["seed"]))


def metric_reconciliation(actual, reference, relative_tolerance=1e-10, absolute_tolerance=1e-9):
    """Compare the frozen metric definition and exact original denominator."""
    identity = {k: actual[k] for k in ("model", "method", "customer", "seed", "cluster") if k in actual}
    match_count = int(actual["target_count"]) == int(reference["target_count"])
    match_key = actual.get("key_target_digest") == reference.get("key_target_digest")
    match_cluster = int(actual.get("cluster", -1)) == int(reference.get("cluster", -1))
    result = {**identity, "target_count": int(actual["target_count"]),
              "reference_target_count": int(reference["target_count"]),
              "exact_key_target_digest_match": match_key, "exact_target_count_match": match_count,
              "exact_cluster_identity_match": match_cluster}
    complete = match_count and match_key and match_cluster
    for metric in ("mae", "rmse", "smape"):
        a, b = float(actual[metric]), float(reference[metric])
        passed = math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=relative_tolerance, abs_tol=absolute_tolerance)
        complete = complete and passed
        result.update({metric: a, "reference_" + metric: b, "difference_" + metric: a - b,
                       metric + "_match": passed})
    result["status"] = "PASS" if complete else "MISMATCH"
    return result


def frozen_outputs(raw, cells, model, cluster):
    """Reconstruct frozen linear shrinkage algebra, with no prediction call."""
    g = raw["global"]
    outputs = {"global": g, "scratch": raw["scratch"]}
    for method in ("full_ft", "l2sp"):
        cell = cells[(model, method, int(cluster))]
        a = raw[method]
        outputs[method + "_raw"] = a
        for variant in ("fixed", "hierarchical"):
            coefficient = float(cell["lambda_" + variant])
            require(math.isfinite(coefficient) and 0 <= coefficient <= 1, "Invalid frozen coefficient")
            # Preserve the exact operation order used in the accepted evaluator.
            outputs[method + "_" + variant] = g + coefficient * (a - g)
    return outputs


def load_references(source_run, pins):
    records = {}
    for filename in ("CUSTOMER_SEED.csv", "SEASONAL_CUSTOMER_SEED.csv"):
        for row in csv_rows(Path(source_run) / "evaluation" / filename):
            require(row["status"] == "COMPLETE", "Frozen customer reference is not COMPLETE")
            k = key(row)
            require(k not in records, "Duplicate customer metric reference: " + str(k))
            if "missing_donor_target_count" in row:
                require(int(row["missing_donor_target_count"]) == 0 and int(row["available_target_count"]) == int(row["target_count"]),
                        "Frozen naive reference does not have full original target support")
            records[k] = {name: row[name] for name in ("model", "method", "customer", "cluster", "seed", "target_count", "key_target_digest", "mae", "rmse", "smape")}
    expected = {(m, method, uid, int(seed)) for m in pins["models"]
                for method in pins["methods"] + pins["naive_methods"]
                for uid in pins["test_customer_ids"] for seed in pins["seeds"]}
    require(set(records) == expected, "Frozen customer/seed/output reference matrix differs from declared 8 x 10 x 153 x 3")
    return records


def diagnostic_identity(pins):
    module = Path(__file__).resolve().parent
    code = {p.name: hash_file(p) for p in sorted(module.glob("*.py"))}
    identity = {"schema": "JEET_NOFIT_DIAGNOSTIC_SPEC_V1", "accepted_execution_fingerprint": pins["execution_fingerprint"],
                "accepted_archive_sha256": pins["accepted_archive_sha256"], "code": code,
                "pins_fingerprint": fingerprint(pins), "threshold_policy": pins["policy"],
                "models": pins["models"], "methods": pins["methods"] + pins["naive_methods"],
                "seeds": pins["seeds"], "test_customers": pins["test_customer_ids"],
                "fit_count": 0, "model_predict_count": 0, "K5_training_implemented": False}
    return {**identity, "diagnostic_fingerprint": fingerprint(identity)}


def verify_saved_completion(run_dir, status, expected_fingerprint):
    """Verify a saved diagnostic's outputs for Status/Collect; no source replay."""
    require(status.get("status") == "DIAGNOSTIC_COMPLETE", "No completed diagnostic record")
    require(status.get("diagnostic_fingerprint") == expected_fingerprint, "Saved diagnostic identity differs")
    snapshot = within(run_dir, status["snapshot_relative_path"])
    audit_path = snapshot / "DIAGNOSTIC_AUDIT.json"
    require(hash_file(audit_path) == status["diagnostic_audit_sha256"], "Saved diagnostic audit hash differs")
    audit = load_json(audit_path)
    require(audit.get("status") == "PASS" and audit.get("diagnostic_fingerprint") == expected_fingerprint,
            "Saved diagnostic audit status or identity differs")
    require(bool(audit.get("outputs")), "Saved diagnostic output manifest is empty")
    for name, expected in audit["outputs"].items():
        verify_file(within(snapshot, name), expected)
    return {"status": "PASS", "verified_output_files": len(audit["outputs"]),
            "source_arrays_replayed": False, "fit_count": 0, "model_predict_count": 0}


def normalize_inputs(root, inputs):
    """Accept reader evidence as list or mapping; store portable root paths."""
    root = Path(root).resolve()
    if isinstance(inputs, dict):
        inputs = [{"path": p, **record} for p, record in inputs.items()]
    unique = {}
    for record in inputs:
        p = record.get("relative_path", record.get("path", record.get("absolute_path")))
        require(p is not None, "Reader did not record a consumed input path")
        path = Path(p)
        path = path.resolve() if path.is_absolute() else within(root, p)
        require(root in path.parents, "Input evidence escaped workspace")
        rel = path.relative_to(root).as_posix()
        value = {"relative_path": rel, "sha256": record["sha256"], "bytes": int(record["bytes"])}
        require(rel not in unique or unique[rel] == value, "Input hash changed during customer diagnostic")
        unique[rel] = value
    return [unique[k] for k in sorted(unique)]


def reusable_customer(root, run_dir, uid, diagnostic_fp):
    pointer = Path(run_dir) / "customers" / uid / "COMPLETE.json"
    if not pointer.is_file():
        return None
    record = load_json(pointer)
    require(record.get("diagnostic_fingerprint") == diagnostic_fp and record.get("customer") == uid,
            "Completed diagnostic belongs to another identity: " + str(pointer))
    require(record.get("status") == "COMPLETE", "Invalid customer completion record")
    attempt = within(run_dir, record["attempt_relative_path"])
    for name, expected in record["files"].items():
        verify_file(within(attempt, name), expected)
    # Reuse only if all consumed source arrays still match their recorded bytes.
    for item in record["inputs"]:
        verify_file(within(root, item["relative_path"]), item)
    return record


def calculate_customer(reader, root, run_dir, uid, pins, spec, refs, cells, chunk_origins):
    block = reader.customer(uid)
    y = np.asarray(block["y"], dtype=np.float64)
    require(y.ndim == 2 and y.shape[1] == 24 and len(y) > 0, "Invalid fixed customer target shape")
    threshold = train_positive_p10(block["train_y"], block["train_mask"])
    attempt = Path(run_dir) / "customers" / uid / "attempts" / stamp()
    attempt.mkdir(parents=True, exist_ok=False)
    write_json(attempt / "TRAIN_THRESHOLD.json", {"customer": uid, **threshold})
    facts = TargetFactsAccumulator(uid)
    for start in range(0, len(y), chunk_origins):
        facts.update(y[start:start + chunk_origins], block["naive24"][start:start + chunk_origins])
    literal = facts.finalize()
    if uid in PERFECT_CUSTOMERS:
        require(literal["naive24_exactly_matches_all_targets"], "Previously perfect naive24 customer does not exactly match: " + uid)
    write_json(attempt / "TARGET_FACTS.json", literal)
    checked = 0
    tsmixer_equalities = []
    with CSVStream(attempt / "BINS.csv") as bins_sink, CSVStream(attempt / "SEED_METRICS.csv") as metric_sink, CSVStream(attempt / "RECONCILIATION.csv") as rec_sink:
        for model in pins["models"]:
            for seed in pins["seeds"]:
                raw = {kind: reader.predictions(model, seed, kind, uid, block) for kind in RAW_METHODS}
                outputs = frozen_outputs(raw, cells, model, block["cluster"])
                outputs.update({"seasonal_naive_24h": block["naive24"], "seasonal_naive_168h": block["naive168"]})
                require(set(outputs) == set(pins["methods"] + pins["naive_methods"]), "Unexpected diagnostic output matrix")
                if model == "tsmixer":
                    for family in ("full_ft", "l2sp"):
                        for variant in ("fixed", "hierarchical"):
                            a, b = raw["global"], outputs[family + "_" + variant]
                            tsmixer_equalities.append({"model": model, "customer": uid, "cluster": int(block["cluster"]),
                                "seed": int(seed), "family": family, "variant": variant,
                                "lambda": float(cells[(model, family, int(block["cluster"]))]["lambda_" + variant]),
                                "target_count": int(y.size), "differing_values": int(np.count_nonzero(a != b)),
                                "max_absolute_prediction_difference": float(np.max(np.abs(a - b))),
                                "exact_global_equality": bool(np.array_equal(a, b)),
                                "comparison_scope": "all_frozen_customer_TEST_keys; stored_raw_predictions_and_frozen_lambda_algebra"})
                for method in pins["methods"] + pins["naive_methods"]:
                    context = {"model": model, "method": method, "customer": uid,
                               "cluster": int(block["cluster"]), "seed": int(seed),
                               "key_target_digest": block["key_target_digest"]}
                    acc = ContributionAccumulator(threshold, y.size)
                    for start in range(0, len(y), chunk_origins):
                        acc.update(y[start:start + chunk_origins], outputs[method][start:start + chunk_origins])
                    result = acc.finalize(context)
                    comparison = metric_reconciliation(result["metrics"], refs[key(context)],
                        pins["policy"]["reconcile_relative_tolerance"], pins["policy"]["reconcile_absolute_tolerance"])
                    rec_sink.write(comparison)
                    require(comparison["status"] == "PASS", "Frozen customer metric mismatch: " + str(key(context)) + "; evidence=" + str(attempt))
                    metric_sink.write(result["metrics"])
                    for row in result["bins"]:
                        bins_sink.write(row)
                    checked += 1
                del outputs, raw
    require(checked == len(pins["models"]) * 10 * len(pins["seeds"]), "Customer output completeness mismatch")
    write_json(attempt / "TSMIXER_EQUALITY.json", tsmixer_equalities)
    input_files = normalize_inputs(root, block["input_files"])
    # All files below are new diagnostic outputs. No source completion record is edited.
    names = ("TRAIN_THRESHOLD.json", "TARGET_FACTS.json", "BINS.csv", "SEED_METRICS.csv", "RECONCILIATION.csv", "TSMIXER_EQUALITY.json")
    record = {"schema": "JEET_EWELD_NOFIT_CUSTOMER_COMPLETE_V1", "status": "COMPLETE", "customer": uid,
              "diagnostic_fingerprint": spec["diagnostic_fingerprint"], "at": utc_now(),
              "attempt_relative_path": attempt.relative_to(run_dir).as_posix(),
              "files": {name: file_record(attempt / name) for name in names}, "inputs": input_files,
              "checked_customer_seed_output_blocks": checked, "cross_bin_rows": checked * 12,
              "origin_count": int(len(y)), "target_count_per_seed": int(y.size),
              "fit_count": 0, "model_predict_count": 0, "source_values_modified": False}
    write_json(Path(run_dir) / "customers" / uid / "COMPLETE.json", record)
    return record


def headline_gaps(population, neural_methods):
    grouped = defaultdict(lambda: {"mae": 0.0, "mse": 0.0, "smape": 0.0})
    for row in population["bins"]:
        group = grouped[(row["model"], row["method"], row["target_bin"])]
        for metric in ("mae", "mse", "smape"):
            group[metric] += row[metric + "_contribution"]
    rows = []
    for model in sorted({r["model"] for r in population["metrics"]}):
        for method in neural_methods:
            for naive in ("seasonal_naive_24h", "seasonal_naive_168h"):
                for target_bin in TARGET_BINS:
                    a, b = grouped[(model, method, target_bin)], grouped[(model, naive, target_bin)]
                    rows.append({"model": model, "method": method, "baseline": naive, "target_bin": target_bin,
                                 **{metric + "_gap_contribution": a[metric] - b[metric] for metric in ("mae", "mse", "smape")},
                                 "sign": "positive means more error than baseline",
                                 "weighting": "same_original_customer_seed_target_denominators; then equal seeds and customers",
                                 "cross_sign_interpretation": "prediction signs summed within each method before comparison",
                                 "rmse": "not_decomposed_as_sum_of_roots"})
    return rows


def compare_population(source_run, population, pins):
    references = {}
    for name in ("SUMMARY_64.csv", "SEASONAL_SUMMARY.csv"):
        for row in csv_rows(Path(source_run) / "evaluation" / name):
            k = (row["model"], row["method"])
            require(k not in references, "Duplicate frozen population summary: " + str(k))
            required_status = "COMPLETE_ORIGINAL_SUPPORT" if name == "SEASONAL_SUMMARY.csv" else "COMPLETE"
            require(row["status"] == required_status, "Frozen population summary is not complete on original support")
            references[k] = row
    expected = {(m, method) for m in pins["models"] for method in pins["methods"] + pins["naive_methods"]}
    require(set(references) == expected, "Incomplete frozen summary reference matrix")
    require({(r["model"], r["method"]) for r in population["metrics"]} == expected, "Incomplete diagnostic model/method matrix")
    result = []
    for row in population["metrics"]:
        k = (row["model"], row["method"])
        reference = references[k]
        prefix = "mean_eligible_customer_" if row["method"].startswith("seasonal_naive_") else "mean_customer_"
        output = {"model": k[0], "method": k[1], "customers": row["customers"], "seeds": 3}
        okay = int(reference["expected_customers"]) == int(row["customers"])
        for metric in ("mae", "rmse", "smape"):
            a, b = float(row["mean_customer_" + metric]), float(reference[prefix + metric])
            match = math.isclose(a, b, rel_tol=pins["policy"]["reconcile_relative_tolerance"], abs_tol=pins["policy"]["reconcile_absolute_tolerance"])
            okay = okay and match
            output.update({metric: a, "reference_" + metric: b, "difference_" + metric: a - b, metric + "_match": match})
        output["status"] = "PASS" if okay else "MISMATCH"
        result.append(output)
    return result


def tsmixer_summary(source_run, equality_rows, cells):
    grouped = defaultdict(list)
    for row in equality_rows:
        grouped[(row["family"], int(row["cluster"]), int(row["seed"]))].append(row)
    output = []
    for (method, cluster, seed), rows in sorted(grouped.items()):
        job = "tsmixer_seed" + str(seed) + "_" + method + "_c" + str(cluster)
        training = load_json(Path(source_run) / "jobs" / job / "training_summary.json")
        transfer = training.get("transfer", {})
        cell = cells[("tsmixer", method, cluster)]
        row = {"model": "tsmixer", "job_id": job, "method": method, "cluster": cluster, "seed": seed,
               "actual_local_train_n": cell["actual_local_train_n"],
               "lambda_fixed": cell["lambda_fixed"], "lambda_hierarchical": cell["lambda_hierarchical"],
               "transferred_parameter_numel": transfer.get("transferred_parameter_numel"),
               "total_parameter_numel": transfer.get("total_parameter_numel"),
               "transferred_parameter_fraction": transfer.get("transferred_parameter_fraction"),
               "partial_transfer_allowed": transfer.get("allow_partial"),
               "training_summary_status": training.get("status"),
               "neural_fit_completed": training.get("status") == "COMPLETE",
               "end_global_step": training.get("end_global_step", training.get("end_step")),
               "best_global_step": training.get("best_global_step", training.get("best_step")),
               "stop_reason": training.get("stop_reason"),
               "cause_claim": "descriptive evidence only; partial transfer is not proved to be the sole cause"}
        for variant in ("fixed", "hierarchical"):
            sub = [r for r in rows if r["variant"] == variant]
            require(bool(sub), "Missing TSMixer array comparison")
            row.update({variant + "_test_customers": len(sub), variant + "_all_values_equal_global": all(r["exact_global_equality"] for r in sub),
                        variant + "_differing_values": sum(r["differing_values"] for r in sub),
                        variant + "_max_absolute_difference": max(r["max_absolute_prediction_difference"] for r in sub)})
        output.append(row)
    return output


def report_korean(snapshot, population, facts, reconciliation, tsmixer, spec):
    metric_lookup = {(r["model"], r["method"]): r for r in population["metrics"]}
    zero_share = sum(r["target_fraction"] for r in population["bins"] if r["model"] == "dlinear" and r["method"] == "global" and r["target_bin"] == "ZERO")
    lines = ["# EWELD K3 sMAPE 무학습 진단", "", "## 상태와 해석 범위", "",
        "이 보고서는 저장된 예측 배열과 승인된 target/seasonal donor를 읽어 작성했다. 모델 fit 0회, model.predict 0회, 원자료·K3 결과 변경 0회다. Fixed/Hierarchical은 기존 DEV 계수를 사용한 동일 산식으로 복원했다.", "",
        "기존 64개 신경망 출력과 모델별로 반복 표기한 16개 seasonal 기준선, 전체 153개 고객·3 seed의 원 지표를 검산했다. 중복 표기한 naive 16행은 새로운 16개 학습 모델이 아니다.", "",
        "진단 fingerprint: `" + spec["diagnostic_fingerprint"] + "`", "",
        "## 지표 검산", "",
        "전체 80개 요약 검산 상태: **" + ("PASS" if all(r["status"] == "PASS" for r in reconciliation) else "MISMATCH") + "**. 수치 허용오차는 rtol=1e-10, atol=1e-9이며 키·target·고객 수는 정확 일치를 요구한다.", "",
        "| 모델 | L2-SP Fixed MAE (kWh) | L2-SP Fixed sMAPE (%) | 24h naive sMAPE (%) |", "|---|---:|---:|---:|"]
    for model in spec["models"]:
        a, b = metric_lookup[(model, "l2sp_fixed")], metric_lookup[(model, "seasonal_naive_24h")]
        lines.append("| %s | %.6f | %.6f | %.6f |" % (model, a["mean_customer_mae"], a["mean_customer_smape"], b["mean_customer_smape"]))
    lines += ["", "## target 구간과 기여", "",
        "작은 양수는 고객별 released TRAIN 2018–2019 양수값의 linear P10 이하로 고정했다. TRAIN 양수가 없으면 threshold=null, 작은 양수 구간=N/A이며 TEST의 양수 target은 그 외 양수로 유지했다. TEST로 기준을 추정하거나 0·음수·불리한 고객을 제거하지 않았다.", "",
        "원 고객·seed 전체 target 수를 분모로 bin별 오차합을 나누고, seed를 동일 가중한 뒤 고객을 동일 가중했다. 따라서 MAE/sMAPE 기여 합은 원 전체 지표로 돌아온다. bin 안의 평균은 별도 설명용 열이다. RMSE는 고객·seed별 제곱근을 먼저 취하는 원 순서를 유지하며 bin RMSE를 더하지 않는다.", "",
        "고객 동일 가중 기준 정확한 0 target 비율은 %.6f%%다. 이 수치는 업체별 관측 수가 다른 전체 행 pooling 비율과 구별한다." % (100 * zero_share), "",
        "`TARGET_BIN_GAP_VS_NAIVE.csv`에서 양수 기여는 naive보다 큰 오차를 뜻한다. prediction sign별 행은 모델마다 다른 예측 부호로 나뉘므로 서로 같은 행의 조건부 비교로 해석하지 않는다. headline gap은 target bin별로 세 예측 부호를 먼저 합했다.", "",
        "## 24h naive가 정확했던 네 고객의 원 target 사실", "",
        "| 고객 | 사실 분류 | target 수 | 정확한 0 | 음수 | 최솟값 | 최댓값 |", "|---|---|---:|---:|---:|---:|---:|"]
    for f in facts:
        if f["customer"] in PERFECT_CUSTOMERS:
            lines.append("| %s | %s | %d | %d | %d | %.8g | %.8g |" % (f["customer"], f["target_characterization"], f["target_count"], f["target_zero_count"], f["target_negative_count"], f["target_min"], f["target_max"]))
    lines += ["", "분류는 원 승인 TEST target의 수치적 사실이다. 정확한 계측, 휴업, 결손 또는 원인의 증명으로 확대하지 않는다. 단순히 naive MAE=0이라는 이유로 모든 target이 0이라고 판정하지 않았다.", "",
        "## TSMixer와 시기·seed 정보", "",
        "`TSMIXER_TRANSFER_AND_SHRINKAGE.csv`는 18개 전이 학습의 numel 전이 비율·λ와 실제 TEST 예측의 Global 동일성을 연결한다. 계수와 동일 예측이라는 관측 사실은 확인하지만 부분 전이가 성능 차이의 유일 원인이라고 단정하지 않는다.", "",
        "`SOURCE_MONTH_SUMMARY.csv`, `SOURCE_SEED_SUMMARY.csv`, `SOURCE_CLUSTER_SUMMARY.csv`는 승인된 기존 표를 byte 단위로 재사용했다. 월별 유효 고객 수와 seed별 예외는 그 표를 함께 검토한다. 이번 진단이 월별 전체 배열을 새로 재평가한 것은 아니다.", "",
        "## 다음 작업", "",
        "현재 결과는 이미 관측한 2021 TEST의 사후 외부 검증이다. 오차 설명만으로 수용된 K3 결과를 취소하거나 K5 결과로 교체하지 않는다. 실제 키·target·지표 불일치는 별도 오류로 기록하고 그 범위를 먼저 확인한다.", "",
        "다음 Spectral K5는 별도 Plan 명령으로 준비한다. 저장 seed42의 41/41/36/18/20 배정을 사용하고, Global 24개의 호환성을 확인한 뒤 새 Local 360 fit을 계획한다. 이 도구는 K5 학습을 실행하지 않는다.", ""]
    write_text(Path(snapshot) / "DIAGNOSTIC_REPORT_KO.md", "\n".join(lines))


def aggregate_completed(root, source_run, run_dir, pins, spec, completions):
    require(set(completions) == set(pins["test_customer_ids"]), "Incomplete original customer support; aggregate withheld")
    snapshot = Path(run_dir) / "snapshots" / stamp()
    snapshot.mkdir(parents=True, exist_ok=False)
    thresholds, facts, equalities = [], [], []
    with CSVStream(snapshot / "DIAGNOSTIC_TARGET_PREDICTION_BINS.csv") as sink, CSVStream(snapshot / "CUSTOMER_SEED_METRIC_RECONCILIATION.csv") as rec_sink:
        for uid in pins["test_customer_ids"]:
            attempt = within(run_dir, completions[uid]["attempt_relative_path"])
            thresholds.append(load_json(attempt / "TRAIN_THRESHOLD.json"))
            facts.append(load_json(attempt / "TARGET_FACTS.json"))
            equalities.extend(load_json(attempt / "TSMIXER_EQUALITY.json"))
            for row in csv_rows(attempt / "BINS.csv"):
                sink.write(row)
            for row in csv_rows(attempt / "RECONCILIATION.csv"):
                require(row["status"] == "PASS", "Customer reconciliation not PASS")
                rec_sink.write(row)
        require(sink.rows == len(pins["models"]) * 10 * len(pins["seeds"]) * len(pins["test_customer_ids"]) * 12, "Incomplete aggregate cross-bin rows")
    say("Aggregating fixed-support contributions; no inference or calibration")
    population = aggregate_contributions(csv_rows(snapshot / "DIAGNOSTIC_TARGET_PREDICTION_BINS.csv"), pins["test_customer_ids"], pins["seeds"])
    rec = compare_population(source_run, population, pins)
    write_csv(snapshot / "METRIC_RECONCILIATION.csv", rec)
    require(all(r["status"] == "PASS" for r in rec), "Population metric reconciliation mismatch; see " + str(snapshot))
    write_csv(snapshot / "SMAPE_MAE_CONTRIBUTION.csv", population["bins"])
    write_csv(snapshot / "DIAGNOSTIC_METRICS.csv", population["metrics"])
    write_csv(snapshot / "TARGET_BIN_GAP_VS_NAIVE.csv", headline_gaps(population, pins["methods"]))
    write_csv(snapshot / "TRAIN_P10_THRESHOLDS.csv", thresholds)
    write_csv(snapshot / "ALL_CUSTOMER_TARGET_FACTS.csv", facts)
    write_csv(snapshot / "NAIVE_PERFECT_CUSTOMER_FACTS.csv", [f for f in facts if f["customer"] in PERFECT_CUSTOMERS])
    require({f["customer"] for f in facts if f["customer"] in PERFECT_CUSTOMERS} == set(PERFECT_CUSTOMERS), "Perfect-customer facts incomplete")
    cells = {(c["model"], c["method"], int(c["cluster"])): c for c in load_json(Path(source_run) / "calibration/CALIBRATION.json")["cells"]}
    tsmixer = tsmixer_summary(source_run, equalities, cells)
    require(len(tsmixer) == 18, "TSMixer transfer/array evidence incomplete")
    write_csv(snapshot / "TSMIXER_TRANSFER_AND_SHRINKAGE.csv", tsmixer)
    write_csv(snapshot / "TSMIXER_CUSTOMER_ARRAY_EQUALITY.csv", equalities)
    for name in ("MONTH_SUMMARY.csv", "SEED_SUMMARY.csv", "CLUSTER_SUMMARY.csv"):
        atomic_bytes(snapshot / ("SOURCE_" + name), (Path(source_run) / "evaluation" / name).read_bytes())
    report_korean(snapshot, population, facts, rec, tsmixer, spec)
    return snapshot


def run_diagnostic(root, source_run, run_dir, pins, spec, reader, chunk_origins=32):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    require(1 <= chunk_origins <= 4096, "ChunkOrigins must be 1..4096")
    write_json(run_dir / "DIAGNOSTIC_SPEC.json", spec)
    write_json(run_dir / "SOURCE_INSPECTION.json", reader.inspect())
    write_json(run_dir / "SHARED_INPUTS.json", {"files": reader.validate_shared_inputs(),
        "at": utc_now(), "purpose": "Verify frozen protocol/window bytes even when all customer diagnostics are reused"})
    refs = load_references(source_run, pins)
    cells = {(c["model"], c["method"], int(c["cluster"])): c for c in load_json(Path(source_run) / "calibration/CALIBRATION.json")["cells"]}
    require(len(cells) == len(pins["models"]) * 2 * 3, "Frozen calibration cells incomplete")
    completions, failures = {}, []
    reused, computed = 0, 0
    for index, uid in enumerate(pins["test_customer_ids"], 1):
        try:
            complete = reusable_customer(root, run_dir, uid, spec["diagnostic_fingerprint"])
            was_reused = complete is not None
            if complete is None:
                complete = calculate_customer(reader, root, run_dir, uid, pins, spec, refs, cells, chunk_origins)
                computed += 1
            else:
                reused += 1
            completions[uid] = complete
            say("NOFIT customer %s %d/%d | source keys/targets + 240 metrics PASS | %s" %
                (uid, index, len(pins["test_customer_ids"]), "reused verified diagnostic" if was_reused else "computed from stored arrays"))
        except Exception as exc:
            failure = {"customer": uid, "type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(), "at": utc_now()}
            failures.append(failure)
            write_json(run_dir / "failures" / (uid + "_" + stamp() + ".json"), failure)
            say("NOFIT INCOMPLETE " + uid + ": " + str(exc))
            # A damaged common file is not repaired by consuming more customers.
            # Completed customers remain reusable. Never drop this customer.
            break
    status = {"schema": "JEET_EWELD_NOFIT_STATUS_V1", "status": "DIAGNOSTIC_PARTIAL", "at": utc_now(),
              "diagnostic_fingerprint": spec["diagnostic_fingerprint"], "expected_customers": len(pins["test_customer_ids"]),
              "completed_customers_this_pass": len(completions), "computed_customers_this_pass": computed,
              "reused_customers_this_pass": reused, "failures": failures,
              "fit_count": 0, "model_predict_count": 0, "source_values_modified": False,
              "same_workspace_lock_used": True, "other_GPU_process_check_performed": False,
              "cross_project_GPU_mutex_used": False, "K5_training_performed": False}
    write_json(run_dir / "RUN_STATUS.json", status)
    if failures:
        return status
    snapshot = aggregate_completed(root, source_run, run_dir, pins, spec, completions)
    # Recheck only consumed frozen text controls, not an unrelated whole-cache audit.
    for relative, expected in pins["controls"].items():
        verify_file(within(source_run, relative), expected)
    audit = {"schema": "JEET_EWELD_NOFIT_DIAGNOSTIC_AUDIT_V1", "status": "PASS", "at": utc_now(),
             "scope": "existing K3 prediction/cache identity, exact target keys, 80-output error decomposition reconciliation",
             "diagnostic_fingerprint": spec["diagnostic_fingerprint"], "source_execution_fingerprint": pins["execution_fingerprint"],
             "customers": len(completions), "seeds": pins["seeds"], "models": pins["models"], "neural_summary_rows": 64,
             "model_annotated_naive_summary_rows": 16, "customer_seed_output_blocks": len(completions) * 8 * 10 * 3,
             "cross_bin_rows": len(completions) * 8 * 10 * 3 * 12, "source_controls_unchanged": True,
             "source_npz_hashes_verified_on_read_or_resume": True, "actual_key_target_values_equal": True,
             "TRAIN_only_thresholds": True, "full_original_denominators_preserved": True,
             "fit_count": 0, "model_predict_count": 0, "source_values_modified": False,
             "not_a_new_full_model_scientific_audit": True, "monthly_and_seed_tables": "copied_existing_verified_tables",
             "outputs": {p.name: file_record(p) for p in sorted(snapshot.iterdir()) if p.is_file()}}
    write_json(snapshot / "DIAGNOSTIC_AUDIT.json", audit)
    status.update({"status": "DIAGNOSTIC_COMPLETE", "snapshot_relative_path": snapshot.relative_to(run_dir).as_posix(),
                   "diagnostic_audit_sha256": hash_file(snapshot / "DIAGNOSTIC_AUDIT.json"), "audit": "PASS"})
    write_json(run_dir / "RUN_STATUS.json", status)
    say("NOFIT DIAGNOSTIC COMPLETE | %d customers x %d seeds | fit=0 predict=0" % (len(pins["test_customer_ids"]), len(pins["seeds"])))
    return status
