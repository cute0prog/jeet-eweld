"""Compact audit evidence export and measured budget diagnostics.

This module reads only small existing text records. It never loads a checkpoint,
prediction array, raw series or 2021 cache. Packaging integrity is distinct from
scientific validity, coverage and completion. The caller owns the workspace lock.
"""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import time
import uuid
import zipfile

from .common import (MODELS, OUTPUTS, SEEDS, assert_no_reparse, dump_json,
                     fingerprint, json_ready, load_json, read_csv, require,
                     safe_relative, sha256_file, utc_now, write_csv)
from .transfer import _absolute, _path_collisions, _relative


KST = timezone(timedelta(hours=9), name="Asia/Seoul")
AREA_RELATIVE = "eweld/results/forecast_k3_8model_v1"
TEXT_SUFFIXES = frozenset({".json", ".csv", ".txt", ".log", ".md", ".py", ".ps1", ".toml", ".yaml", ".yml"})
MAX_TEXT_FILE_BYTES = 64 * 1024 * 1024
MAX_COMPACT_TOTAL_BYTES = 512 * 1024 * 1024
CHUNK = 1024 * 1024
GOOD = frozenset({"COMPLETE", "REUSED_VERIFIED", "IMPORTED_VERIFIED"})
METRICS = ("mean_customer_mae", "mean_customer_rmse", "mean_customer_smape")


def _finite(value, default=None):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _integer(value, default=None):
    value = _finite(value)
    return int(value) if value is not None and value.is_integer() else default


def _small_json(path):
    path = Path(path)
    require(path.stat().st_size <= MAX_TEXT_FILE_BYTES, "Report JSON exceeds compact evidence limit: " + str(path))
    value = load_json(path)
    require(isinstance(value, dict), "Report metadata must be a JSON object: " + str(path))
    return value


def _small_csv(path):
    path = Path(path)
    require(path.stat().st_size <= MAX_TEXT_FILE_BYTES, "Report CSV exceeds compact evidence limit: " + str(path))
    return read_csv(path)


def _json_bytes(value):
    return (json.dumps(json_ready(value), ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False, default=str) + "\n").encode("utf-8")


def _csv_bytes(records):
    records = list(records)
    fields = list(dict.fromkeys(key for row in records for key in row)) or ["status"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in records:
        safe = json_ready(row)
        writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                         for key, value in safe.items()})
    return stream.getvalue().encode("utf-8-sig")


def _read_curve(path):
    if not Path(path).is_file():
        return []
    result = []
    for row in _small_csv(path):
        step, loss = _integer(row.get("global_step")), _finite(row.get("monitor_loss"))
        if step is not None and loss is not None:
            result.append({"step": step, "loss": loss, "seconds": _finite(row.get("wall_seconds"))})
    return sorted(result, key=lambda row: row["step"])


def _curve_diagnostic(job_id, curve, cap, best_step, stop_reason):
    last = curve[-5:]
    delta = last[-1]["loss"] - last[0]["loss"] if len(last) > 1 else None
    first, final = (curve[0]["loss"], curve[-1]["loss"]) if curve else (None, None)
    best = min(curve, key=lambda row: (row["loss"], row["step"])) if curve else None
    return {
        "job_id": job_id, "observed_checks": len(curve), "first_monitor_loss": first,
        "last_monitor_loss": final, "minimum_observed_monitor_loss": best["loss"] if best else None,
        "minimum_observed_step": best["step"] if best else None,
        "last_minus_observed_minimum": final-best["loss"] if best else None,
        "last_up_to_five_checks": len(last), "last_window_loss_change": delta,
        "last_window_direction": "decreasing" if delta is not None and delta < 0 else
                                 "increasing" if delta is not None and delta > 0 else
                                 "flat" if delta == 0 else "unavailable",
        "best_step_fraction_of_cap": best_step / cap if best_step is not None and cap else None,
        "best_in_final_tenth_of_cap": best_step >= .9 * cap if best_step is not None and cap else None,
        "stop_reason": stop_reason,
        "convergence_judgement": "NOT_INFERRED_FROM_CAP_OR_SHORT_CURVE",
        "automatic_budget_change": False,
    }


def budget_report(run_dir, job_index, settings, technical=False):
    """Write measured costs and explicit rough full-cap projections; never tune.

    Technical smoke measures one seed/cluster and the first seven MONITOR days.
    Its monitor duration is scaled by the calendar ratio 182/7 only as a rough
    planning approximation, not as an observed full-validation measurement.
    """
    run_dir = _absolute(run_dir)
    require(run_dir.is_dir(), "Budget output must be an existing execution directory")
    assert_no_reparse(run_dir)
    require(isinstance(job_index, dict), "Budget job_index must be a mapping")
    costs, curves, issues = [], [], []
    samples = {}
    status_counts = {}
    for job_id, entry in sorted(job_index.items()):
        spec = dict(entry.get("spec") or {})
        summary = dict(entry.get("summary") or {})
        job_dir = Path(entry.get("job_dir") or run_dir / "jobs" / job_id)
        if not summary and (job_dir / "training_summary.json").is_file():
            summary = _small_json(job_dir / "training_summary.json")
        heartbeat = {}
        if (job_dir / "training_audit.json").is_file():
            heartbeat = _small_json(job_dir / "training_audit.json")
        state = str(entry.get("status") or summary.get("status") or heartbeat.get("status") or "MISSING")
        status_counts[state] = status_counts.get(state, 0) + 1
        model, method = spec.get("model", summary.get("model")), spec.get("method", summary.get("method"))
        model_settings = settings.get("models", {}).get(model, {})
        phase = "global" if method == "global" else "local"
        final_cap = _integer(model_settings.get(phase + "_cap"))
        fit = summary.get("fit_contract") or {}
        cap = _integer(fit.get("max_steps", spec.get("max_steps", heartbeat.get("configured_max_steps", final_cap))))
        end = _integer(summary.get("end_step", heartbeat.get("global_step")))
        best = _integer(summary.get("best_step", heartbeat.get("best_step")))
        stop_reason = summary.get("stop_reason", summary.get("termination_reason"))
        timing = summary.get("timing") or summary
        attempts = timing.get("attempt_time_totals") or heartbeat.get("attempt_time_totals") or {}
        wall = _finite(timing.get("cumulative_wall_seconds", attempts.get("cumulative_wall_seconds",
                      timing.get("wall_seconds", heartbeat.get("wall_seconds_this_attempt")))))
        fit_seconds = _finite(timing.get("cumulative_fit_seconds", attempts.get("cumulative_fit_seconds",
                             timing.get("fit_seconds", heartbeat.get("fit_seconds_this_attempt")))))
        step_mean = _finite(summary.get("step_seconds_mean", (timing.get("train_step_seconds") or {}).get("mean")))
        validation_mean = _finite(summary.get("validation_seconds_mean", (timing.get("validation_seconds") or {}).get("mean")))
        try:
            curve = _read_curve(job_dir / "validation_timing.csv")
        except Exception as exc:
            curve = []
            issues.append({"job_id": job_id, "kind": "CURVE_UNREADABLE", "error": str(exc)})
        if validation_mean is None:
            durations = [row["seconds"] for row in curve if row["seconds"] is not None]
            validation_mean = statistics.mean(durations) if durations else None
        identity_ok = not (summary.get("fingerprint") and spec.get("fingerprint") and
                           summary["fingerprint"] != spec["fingerprint"])
        if not identity_ok:
            issues.append({"job_id": job_id, "kind": "SUMMARY_JOB_FINGERPRINT_MISMATCH"})
        is_technical = bool(technical or spec.get("technical_only") or summary.get("technical_only"))
        row = {
            "job_id": job_id, "model": model, "method": method,
            "seed": spec.get("seed", summary.get("seed")), "cluster": spec.get("cluster", summary.get("cluster")),
            "status": state, "technical_only": is_technical,
            "job_summary_identity_matches": identity_ok,
            "configured_cap": cap, "production_cap_reference": final_cap,
            "end_step": end, "best_step": best, "stop_reason": stop_reason,
            "cap_hit": end >= cap if end is not None and cap is not None else None,
            "cap_hit_interpretation": "budget endpoint; not proof of non-convergence",
            "best_monitor_loss": _finite(summary.get("best_monitor_loss", heartbeat.get("best_monitor_loss"))),
            "measured_cumulative_wall_seconds": wall, "measured_cumulative_fit_seconds": fit_seconds,
            "duration_is_lower_bound": bool(attempts.get("cumulative_duration_is_lower_bound", False)),
            "unmeasured_tail_attempts": attempts.get("unmeasured_tail_attempts", []),
            "step_seconds_mean": step_mean, "step_seconds_p50": _finite(summary.get("step_seconds_p50")),
            "step_seconds_p90": _finite(summary.get("step_seconds_p90")),
            "monitor_check_seconds_mean": validation_mean,
            "observed_monitor_checks": len(curve) or _integer(summary.get("validation_checks"), 0),
            "actual_train_customers": summary.get("actual_local_train_customers", summary.get("actual_local_train_n")),
            "cpu_peak_rss_sampled_bytes": summary.get("cpu_peak_rss_sampled_bytes"),
            "gpu_peak_allocated_bytes": summary.get("gpu_peak_allocated_bytes"),
            "gpu_peak_reserved_bytes": summary.get("gpu_peak_reserved_bytes"),
            "reused_verified": state in {"REUSED_VERIFIED", "IMPORTED_VERIFIED"} or bool(summary.get("reused")),
            "timing_origin": "historical_imported_fit_not_new_local_work" if state == "IMPORTED_VERIFIED" else "current_run_committed_attempts",
            "resumed_from_full_checkpoint": bool(summary.get("resumed_from_full_checkpoint", False)),
        }
        costs.append(row)
        curves.append(_curve_diagnostic(job_id, curve, cap, best, stop_reason))
        if identity_ok and model in MODELS and method in ("global", "scratch", "full_ft", "l2sp") and step_mean is not None and step_mean >= 0:
            samples.setdefault((model, method), []).append(row)
    projections = []
    for model in MODELS:
        entry = settings.get("models", {}).get(model, {})
        for method in ("global", "scratch", "full_ft", "l2sp"):
            phase = "global" if method == "global" else "local"
            cap = _integer(entry.get(phase + "_cap"))
            check_every = _integer((entry.get(phase + "_training") or {}).get("val_check_steps"))
            measured = samples.get((model, method), [])
            per_step = statistics.mean(row["step_seconds_mean"] for row in measured) if measured else None
            validation = []
            for row in measured:
                if row["monitor_check_seconds_mean"] is not None:
                    scale = 182 / 7 if row["technical_only"] else 1.0
                    validation.append(row["monitor_check_seconds_mean"] * scale)
            per_check = statistics.mean(validation) if validation else None
            checks = math.ceil(cap / check_every) if cap and check_every else None
            train_seconds = per_step * cap if per_step is not None and cap else None
            monitor_seconds = per_check * checks if per_check is not None and checks else None
            total = train_seconds + monitor_seconds if train_seconds is not None and monitor_seconds is not None else None
            multiplicity = len(SEEDS) * (1 if method == "global" else 3)
            projections.append({
                "model": model, "method": method, "planned_states": multiplicity,
                "production_cap": cap, "production_monitor_interval": check_every,
                "observed_timing_jobs": len(measured), "source_job_ids": [r["job_id"] for r in measured],
                "status": "ROUGH_MEASURED_CAP_PROJECTION" if total is not None else "TIMING_NOT_AVAILABLE",
                "step_seconds_estimate": per_step, "monitor_check_seconds_estimate": per_check,
                "monitor_scaling": "182/7 calendar-days for smoke; 1 for full-monitor measurements",
                "contains_smoke_calendar_extrapolation": any(r["technical_only"] for r in measured),
                "training_seconds_per_state_at_cap": train_seconds,
                "monitor_seconds_per_state_at_cap": monitor_seconds,
                "seconds_per_state_at_cap_excluding_overhead": total,
                "all_seed_cluster_seconds_at_cap_excluding_overhead": total * multiplicity if total is not None else None,
                "cluster_and_seed_generalization": "same model/method measured throughput; differing channel counts, data availability and hardware can change duration",
                "uncounted_costs": "startup, checkpoint I/O, DEV/TEST prediction, calibration, evaluation, audit, transfer and pauses",
            })
    known = [row["all_seed_cluster_seconds_at_cap_excluding_overhead"] for row in projections
             if row["all_seed_cluster_seconds_at_cap_excluding_overhead"] is not None]
    complete_estimate = len(known) == len(projections)
    total_estimate = sum(known) if complete_estimate else None
    now = datetime.now(KST)
    eta = now + timedelta(seconds=total_estimate) if total_estimate is not None else None
    calendar = [
        {"stage": "extended_computation", "window_start_kst": "2026-12-07T00:00:00+09:00", "target_end_kst": "2026-12-09T23:59:59+09:00"},
        {"stage": "master_review", "target_date_kst": "2026-12-10"},
        {"stage": "primary_submission", "target_date_kst": "2026-12-11"},
        {"stage": "fallback_extended_computation", "target_end_kst": "2026-12-13T23:59:59+09:00"},
        {"stage": "fallback_submission", "target_date_kst": "2026-12-14"},
    ]
    report = {
        "schema": "JEET_EWELD8_BUDGET_DIAGNOSTIC_V1", "status": "MEASURED_DIAGNOSTIC_AVAILABLE" if costs else "NO_JOB_TIMING_YET",
        "generated_at": utc_now(), "technical_only": bool(technical),
        "observed_jobs": len(costs), "job_status_counts": status_counts,
        "observed_wall_seconds_sum": sum(r["measured_cumulative_wall_seconds"] or 0 for r in costs),
        "observed_wall_seconds_missing_jobs": sum(r["measured_cumulative_wall_seconds"] is None for r in costs),
        "planned_neural_states_before_reuse": 240,
        "projection_measured_model_method_cells": len(known), "projection_required_model_method_cells": len(projections),
        "projected_full_plan_seconds_at_caps_excluding_overhead": total_estimate,
        "partial_projection_known_cells_seconds": sum(known) if known else None,
        "projection_is_rough_planning_estimate": True,
        "projection_is_remaining_work_estimate": False,
        "projection_assumes_sequential_jobs_and_full_caps": True,
        "optimistic_full_plan_finish_if_started_now_kst_excluding_overhead": eta.isoformat() if eta else None,
        "deadline_plan": calendar,
        "cap_hit_is_evidence_of_nonconvergence": False,
        "budget_automatically_increased": False,
        "recommendation": "Review MONITOR curves and DEV evidence before any recorded pre-freeze revision; retain current cap unless a bounded revision is justified.",
        "test_cache_or_predictions_read": False, "scientific_audit_performed": False,
        "issues": issues, "costs": costs, "curves": curves, "projections": projections,
    }
    write_csv(run_dir / "TRAINING_COST.csv", costs)
    write_csv(run_dir / "VALIDATION_CURVE_DIAGNOSTIC.csv", curves)
    write_csv(run_dir / "TIMING_PROJECTION.csv", projections)
    dump_json(run_dir / "BUDGET_DIAGNOSTIC.json", report)
    return report


def _fixed_summary(execution_dir):
    original, evaluation_metadata, source, issues = [], {}, None, []
    if execution_dir is not None:
        for rel in ("evaluation/METRICS.json", "METRICS.json"):
            path = execution_dir / rel
            if path.is_file():
                try:
                    evaluation_metadata = _small_json(path)
                    original = evaluation_metadata.get("summary", [])
                    require(isinstance(original, list), "Evaluation summary must be a list")
                    source = rel
                except Exception as exc:
                    issues.append({"source": rel, "error": str(exc)})
                    original = []
                break
        if source is None:
            for rel in ("evaluation/SUMMARY_64.csv", "SUMMARY_64.csv"):
                path = execution_dir / rel
                if path.is_file():
                    try:
                        original, source = _small_csv(path), rel
                    except Exception as exc:
                        issues.append({"source": rel, "error": str(exc)})
                    break
    indexed, duplicate = {}, set()
    for row in original:
        if not isinstance(row, dict):
            issues.append({"kind": "NON_OBJECT_SUMMARY_ROW"})
            continue
        key = (row.get("model"), row.get("method", row.get("output")))
        if key[0] not in MODELS or key[1] not in OUTPUTS:
            issues.append({"kind": "UNRECOGNIZED_SUMMARY_ROW", "model": key[0], "method": key[1]})
            continue
        if key in indexed:
            duplicate.add(key)
            issues.append({"kind": "DUPLICATE_SUMMARY_ROW", "model": key[0], "method": key[1]})
        indexed[key] = row
    result = []
    for model in MODELS:
        for method in OUTPUTS:
            key = model, method
            row = {
                "model": model, "method": method, "scope": "overall", "status": "NOT_EVALUATED",
                "primary_three_seed_eligible": False,
                "expected_customers": None, "complete_customers": 0,
                "missing_or_failed_customers": None,
                "mean_customer_mae": None, "mean_customer_rmse": None, "mean_customer_smape": None,
                "mean_gain_pct": None, "median_gain_pct": None, "worst_gain_pct": None,
                "negative_transfer_rate": None, "severe_negative_transfer_rate": None,
                "gain_defined_customers": None, "gain_undefined_customers": None,
                "global_zero_customers": None, "improved_count": None,
                "negative_transfer_count": None, "severe_negative_transfer_count": None,
                "absolute_metric_units": "kWh", "smape_units": "percent",
                "reason": "No completed evaluation row available for this planned model/output",
            }
            if key in indexed and key not in duplicate:
                row.update(indexed[key])
                for metric in METRICS:
                    row[metric] = _finite(row.get(metric))
                if isinstance(row.get("primary_three_seed_eligible"), str):
                    row["primary_three_seed_eligible"] = row["primary_three_seed_eligible"].lower() == "true"
                if not row.get("primary_three_seed_eligible"):
                    for metric in METRICS:
                        row[metric] = None
                row["reason"] = indexed[key].get("reason")
            elif key in duplicate:
                row.update(status="INVALID_SUMMARY_DUPLICATE", reason="Duplicate source rows; metrics withheld")
            result.append(row)
    return result, evaluation_metadata, source, issues


def _gather(root, selected, omitted):
    paths = {}
    total = 0
    for tree in selected:
        if not tree.exists():
            omitted.append({"path": tree.relative_to(root).as_posix(), "reason": "NOT_PRESENT"})
            continue
        candidates = sorted(tree.rglob("*")) if tree.is_dir() else [tree]
        for path in candidates:
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if "__pycache__" in path.parts or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if path.name.startswith(".") or path.name.lower().endswith((".tmp", ".partial", ".lock")):
                continue
            assert_no_reparse(path)
            name = _relative("repository/" + rel)
            size = path.stat().st_size
            if size > MAX_TEXT_FILE_BYTES or total + size > MAX_COMPACT_TOTAL_BYTES:
                omitted.append({"path": rel, "bytes": size, "reason": "COMPACT_TEXT_SIZE_LIMIT"})
                continue
            if name not in paths:
                paths[name] = path
                total += size
    _path_collisions(paths)
    return paths


def export_result(root, area_dir, execution_dir=None, failure=None):
    """Write one immutable compact result ZIP and sidecar; no scientific PASS.

    Full predictions/checkpoints remain in the workspace or PackTransfer bundle.
    SHA/CRC verification of this compact archive says nothing about their validity.
    """
    started = time.monotonic()
    root, area_dir = _absolute(root), _absolute(area_dir)
    require(area_dir == root / AREA_RELATIVE, "Unexpected result area")
    area_dir.mkdir(parents=True, exist_ok=True)
    selected, omitted = [], []
    contract, execution_relative, scientific_record, source_audit = {}, None, {}, {}
    source_audit_sha = None
    execution = _absolute(execution_dir) if execution_dir is not None else None
    if execution is not None:
        rel = execution.relative_to(area_dir).as_posix()
        require(rel.startswith(("runs/", "technical/", "diagnostics/")) and len(rel.split("/")) == 2,
                "Select exactly one forecast run, technical evidence, or diagnostic directory")
        require(execution.is_dir(), "Selected execution directory is missing")
        execution_relative = execution.relative_to(root).as_posix()
        selected.append(execution)
        if (execution / "EXECUTION_CONTRACT.json").is_file():
            try:
                contract = _small_json(execution / "EXECUTION_CONTRACT.json")
                technical_rel = contract.get("technical_evidence_relative_path")
                if technical_rel:
                    require(str(technical_rel).startswith(AREA_RELATIVE + "/technical/") and
                            len(str(technical_rel).split("/")) == 5,
                            "Unexpected referenced technical evidence path")
                    technical_dir = safe_relative(root, technical_rel)
                    if technical_dir != execution:
                        selected.append(technical_dir)
            except Exception as exc:
                omitted.append({"path": execution_relative + "/EXECUTION_CONTRACT.json", "reason": "CONTRACT_METADATA_UNREADABLE", "error": str(exc)})
        for name in ("STATUS.json", "RUN_STATUS.json", "EXECUTION_STATUS.json"):
            if (execution / name).is_file():
                try:
                    scientific_record = _small_json(execution / name)
                except Exception as exc:
                    omitted.append({"path": execution_relative + "/" + name, "reason": "STATUS_UNREADABLE", "error": str(exc)})
                break
        audit_path = execution / "EXECUTION_AUDIT.json"
        if audit_path.is_file():
            try:
                source_audit = _small_json(audit_path)
                source_audit_sha = sha256_file(audit_path)
            except Exception as exc:
                source_audit = {"status":"UNREADABLE"}
                omitted.append({"path":execution_relative+"/EXECUTION_AUDIT.json", "reason":"SOURCE_AUDIT_UNREADABLE", "error":str(exc)})
    else:
        # Bootstrap/inspection failures can still export small area-level metadata.
        selected.extend(p for p in area_dir.iterdir() if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES)
    selected.extend([
        root / "eweld/code/jeet_forecast_v1",
        root / "eweld/configs/forecast_k3_8model_v1",
        root / "eweld/tests/forecast_k3_8model_v1",
        root / "eweld/scripts/15_FORECAST_K3_8MODEL.ps1",
        root / "eweld/docs/operations/FORECAST_K3_8MODEL_V1_KO.md",
    ])
    summary, evaluation, source, summary_issues = _fixed_summary(execution)
    is_technical = bool(execution_relative and "/technical/" in execution_relative)
    if is_technical:
        for row in summary:
            if row["status"] == "COMPLETE":
                row["status"] = "TECHNICAL_ONLY"
            row["primary_three_seed_eligible"] = False
            for metric in METRICS:
                row[metric] = None
    statuses = {}
    for row in summary:
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
    if failure is not None:
        state = "FAILED"
    elif source is None:
        state = "NOT_EVALUATED"
    elif is_technical:
        state = "TECHNICAL_ONLY"
    elif source_audit.get("status") == "PASS" and all(row["status"] == "COMPLETE" and row.get("primary_three_seed_eligible") for row in summary):
        state = "EVALUATION_REPORTED_COMPLETE"
    else:
        state = "INCOMPLETE"
    paths = _gather(root, selected, omitted)
    report = {
        "schema": "JEET_EWELD8_COMPACT_RETURN_V1", "generated_at": utc_now(),
        "scientific_status": state, "source_execution_status": scientific_record.get("status"),
        "artifact_integrity_status": "VERIFY_USING_MANIFEST_AND_ZIP_SIDECAR",
        "scientific_audit_status": "NOT_PERFORMED_BY_EXPORT",
        "source_execution_audit_status": source_audit.get("status", "NOT_RECORDED"),
        "source_execution_audit_sha256": source_audit_sha,
        "source_execution_audit_relative_path": execution_relative+"/EXECUTION_AUDIT.json" if source_audit_sha else None,
        "selected_execution_relative_path": execution_relative,
        "execution_fingerprint": contract.get("execution_fingerprint", contract.get("fingerprint")),
        "summary_rows": 64, "summary_status_counts": statuses,
        "evaluation_source": source, "evaluation_primary_complete_recorded": evaluation.get("primary_complete"),
        "summary_issues": summary_issues, "failure": str(failure) if isinstance(failure, BaseException) else failure,
        "omitted_text_evidence": omitted,
        "compact_text_scope_complete": not any(r["reason"] not in {"NOT_PRESENT"} for r in omitted),
        "full_prediction_arrays_included": False, "full_checkpoints_included": False,
        "raw_or_hourly_cache_included": False, "virtual_environment_included": False,
        "test_cache_or_prediction_arrays_opened": False,
        "full_resume_bundle_action": "PackTransfer",
        "limitations": [
            "Artifact SHA/CRC integrity is separate from scientific audit and experiment completion.",
            "Metrics are copied from existing evaluation text; no forecasts or scores are computed by export.",
            "Missing planned rows remain present with null primary metrics; technical smoke is not production completion.",
        ],
    }
    returns = area_dir / "returns"
    returns.mkdir(exist_ok=True)
    identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:10]
    path = returns / ("JEET_R1_EWELD_K3_8MODEL_RESULT_" + identifier + ".zip")
    virtual = {
        "RETURN_SUMMARY.json": _json_bytes(report),
        "SUMMARY_64.json": _json_bytes({"schema": "JEET_EWELD8_RETURN_SUMMARY64_V1", "rows": summary}),
        "SUMMARY_64.csv": _csv_bytes(summary),
    }
    entries = {}
    try:
        with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
            for name, source_path in sorted(paths.items()):
                before = source_path.stat()
                digest, count = hashlib.sha256(), 0
                with source_path.open("rb") as source_stream, archive.open(name, "w", force_zip64=True) as destination:
                    while True:
                        block = source_stream.read(CHUNK)
                        if not block:
                            break
                        destination.write(block)
                        digest.update(block)
                        count += len(block)
                after = source_path.stat()
                require(before.st_size == after.st_size == count and before.st_mtime_ns == after.st_mtime_ns,
                        "Evidence changed while export was reading it: " + name)
                entries[name] = {"sha256": digest.hexdigest(), "bytes": count}
            for name, content in virtual.items():
                archive.writestr(name, content)
                entries[name] = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
            manifest = {
                "schema": "JEET_EWELD8_COMPACT_EXPORT_MANIFEST_V1", "files": entries,
                "files_count": len(entries), "uncompressed_bytes": sum(row["bytes"] for row in entries.values()),
                "manifest_self_digest": "covered by complete ZIP SHA256 sidecar",
                "scientific_audit_status": "NOT_PERFORMED_BY_EXPORT",
            }
            archive.writestr("EXPORT_MANIFEST.json", _json_bytes(manifest))
        with zipfile.ZipFile(path, "r") as archive:
            expected = set(entries) | {"EXPORT_MANIFEST.json"}
            require(set(archive.namelist()) == expected and len(archive.namelist()) == len(expected), "Export file set differs")
            require(archive.testzip() is None, "Export CRC verification failed")
            for name, row in entries.items():
                digest, count = hashlib.sha256(), 0
                with archive.open(name, "r") as stream:
                    while True:
                        block = stream.read(CHUNK)
                        if not block:
                            break
                        digest.update(block)
                        count += len(block)
                require(digest.hexdigest() == row["sha256"] and count == row["bytes"], "Export SHA256 verification failed: " + name)
        zip_sha = sha256_file(path)
        sidecar = path.with_suffix(path.suffix + ".sha256")
        with sidecar.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(zip_sha + "  " + path.name + "\n")
        completed = {**report, "artifact_integrity_status": "PASS", "status": "EXPORTED",
                     "zip_path": str(path), "sha256": zip_sha, "sha256_path": str(sidecar),
                     "file_count": len(entries) + 1, "compressed_bytes": path.stat().st_size,
                     "export_wall_seconds": round(time.monotonic() - started, 6)}
        # Immutable sibling receipt records post-write verification, avoiding a
        # recursive self-hash or a false pre-verification PASS inside the archive.
        receipt = path.with_suffix(".receipt.json")
        with receipt.open("xb") as stream:
            stream.write(_json_bytes(completed))
        completed["receipt_path"] = str(receipt)
        return completed
    except BaseException as exc:
        # Preserve partial ZIP as evidence; never label it verified or erase it.
        try:
            error_path = path.with_suffix(".export_failure.json")
            with error_path.open("xb") as stream:
                stream.write(_json_bytes({"status": "EXPORT_FAILED", "error": str(exc),
                    "partial_zip": str(path), "artifact_integrity_status": "NOT_VERIFIED", "original_failure": report["failure"]}))
        except Exception:
            pass
        raise
