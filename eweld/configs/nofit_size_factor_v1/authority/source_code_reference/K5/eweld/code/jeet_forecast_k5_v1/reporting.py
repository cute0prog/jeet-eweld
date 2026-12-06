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
AREA_RELATIVE = "eweld/results/forecast_spectral_k5_v1"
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
    """Separate historical Global, current local work and nonoverlapping stages.

    Worker and command envelopes are retained as contextual measurements; they
    are never added on top of the fit ledger or their enclosed evaluation steps.
    No projected duration changes a model cap, batch, alpha or stopping rule.
    """
    run_dir = _absolute(run_dir)
    require(run_dir.is_dir(), 'Budget output must be an existing execution directory')
    assert_no_reparse(run_dir)
    costs, curves, issues, imports = [], [], [], []
    status_counts, samples = {}, {}
    calibration = {}
    cal_path = run_dir / 'calibration/CALIBRATION.json'
    if cal_path.is_file():
        try:
            calibration = _small_json(cal_path)
        except Exception as exc:
            issues.append({'kind': 'CALIBRATION_TIMING_UNREADABLE', 'error': str(exc)})
    cells = {(c.get('model'), c.get('method'), c.get('cluster')): c for c in calibration.get('cells', [])}
    for job_id, entry in sorted(job_index.items()):
        spec, summary = dict(entry.get('spec') or {}), dict(entry.get('summary') or {})
        job_dir = Path(entry.get('job_dir') or run_dir / 'jobs' / job_id)
        if not summary and (job_dir / 'training_summary.json').is_file():
            summary = _small_json(job_dir / 'training_summary.json')
        heartbeat = _small_json(job_dir / 'training_audit.json') if (job_dir / 'training_audit.json').is_file() else {}
        state = str(entry.get('status') or summary.get('status') or heartbeat.get('status') or 'MISSING')
        status_counts[state] = status_counts.get(state, 0) + 1
        model, method = spec.get('model', entry.get('model')), spec.get('method', entry.get('method'))
        cluster = spec.get('cluster', entry.get('cluster'))
        is_technical = bool(technical or spec.get('technical_only') or summary.get('technical_only'))
        historical = method == 'global' and not is_technical
        timing = summary.get('timing') or summary
        attempts = timing.get('attempt_time_totals') or heartbeat.get('attempt_time_totals') or {}
        wall = _finite(timing.get('cumulative_wall_seconds', attempts.get('cumulative_wall_seconds',
                       timing.get('wall_seconds', heartbeat.get('wall_seconds_this_attempt')))))
        fit_seconds = _finite(timing.get('cumulative_fit_seconds', attempts.get('cumulative_fit_seconds',
                              timing.get('fit_seconds', heartbeat.get('fit_seconds_this_attempt')))))
        cfg = settings.get('models', {}).get(model, {})
        phase = 'global' if method == 'global' else 'local'
        final_cap = _integer(cfg.get(phase + '_cap'))
        cap = _integer((summary.get('fit_contract') or {}).get('max_steps', spec.get('max_steps', final_cap)))
        best, end = _integer(summary.get('best_step')), _integer(summary.get('end_step', heartbeat.get('global_step')))
        try:
            curve = _read_curve(job_dir / 'validation_timing.csv')
        except Exception as exc:
            curve = []
            issues.append({'job_id': job_id, 'kind': 'CURVE_UNREADABLE', 'error': str(exc)})
        transfer = summary.get('transfer') or {}
        cell = cells.get((model, method, cluster), {})
        row = {'job_id': job_id, 'model': model, 'method': method, 'seed': spec.get('seed', entry.get('seed')),
               'cluster': cluster, 'status': state, 'technical_only': is_technical,
               'configured_cap': cap, 'production_cap_reference': final_cap, 'best_step': best, 'end_step': end,
               'stop_reason': summary.get('stop_reason'), 'cap_hit': end >= cap if end is not None and cap else None,
               'cap_hit_interpretation': 'budget endpoint; not proof of nonconvergence',
               'best_monitor_loss': _finite(summary.get('best_monitor_loss')),
               'historical_global_generation_wall_seconds': wall if historical else None,
               'historical_global_generation_fit_seconds': fit_seconds if historical else None,
               'current_K5_fit_ledger_wall_seconds': None if historical else wall,
               'current_K5_fit_ledger_fit_seconds': None if historical else fit_seconds,
               'timing_category': 'HISTORICAL_GLOBAL_DEPENDENCY' if historical else
                                  'TECHNICAL_SMOKE_SEPARATE' if is_technical else 'CURRENT_K5_LOCAL_FIT',
               'duration_is_lower_bound': bool(attempts.get('cumulative_duration_is_lower_bound', False)),
               'unmeasured_tail_attempts': attempts.get('unmeasured_tail_attempts', []),
               'actual_local_train_n': summary.get('actual_local_train_customers'),
               'transferred_parameter_numel': transfer.get('transferred_parameter_numel'),
               'total_parameter_numel': transfer.get('total_parameter_numel'),
               'transferred_parameter_fraction': transfer.get('transferred_parameter_fraction'),
               'lambda_fixed': cell.get('lambda_fixed'), 'lambda_hierarchical': cell.get('lambda_hierarchical'),
               'n0': cell.get('n0'), 'nominal_size_factor': cell.get('nominal_size_factor'),
               'effective_size_factor': cell.get('effective_size_factor'), 'f_seed': cell.get('f_seed'),
               'stability_factor': cell.get('stability_factor'), 'lambda_zero_reason': cell.get('zero_reason'),
               'resumed_from_full_checkpoint': bool(summary.get('resumed_from_full_checkpoint', False)),
               'completed_state_reused_without_new_fit': state == 'REUSED_VERIFIED',
               'historical_import_is_not_new_K5_training': historical}
        costs.append(row)
        curves.append(_curve_diagnostic(job_id, curve, cap, best, summary.get('stop_reason')))
        if not is_technical and not historical and state in GOOD and wall is not None:
            samples.setdefault((model, method), []).append(wall)
        if historical and (job_dir / 'REUSE_AUDIT.json').is_file():
            r = _small_json(job_dir / 'REUSE_AUDIT.json')
            imports.append({'job_id': job_id, 'status': r.get('status'), 'reuse_kind': r.get('reuse_kind'),
                'reuse_verification_wall_seconds': _finite(r.get('reuse_verification_wall_seconds')),
                'historical_training_wall_seconds': _finite(r.get('historical_training_wall_seconds')),
                'new_fit_performed': r.get('new_fit_performed'), 'dependency_proof_sha256': r.get('dependency_proof_sha256')})
    worker_events, command_events = [], []
    for prefix, destination in (('WORKER_TIMING', worker_events), ('COMMAND_PHASE_TIMING', command_events)):
        for path in sorted(run_dir.rglob(prefix + '*.json')):
            try:
                event = _small_json(path)
                # immutable_record may wrap the domain event in a payload object.
                record = event.get('payload', event)
                destination.append({'record_relative_path': path.relative_to(run_dir).as_posix(),
                                    **record, 'evidence_sha256': sha256_file(path)})
            except Exception as exc:
                issues.append({'kind': 'TIMING_RECORD_UNREADABLE', 'path': str(path), 'error': str(exc)})
    prediction_events = [r for r in worker_events if str(r.get('kind', '')).startswith('predict') and
                         bool(r.get('technical_only', False)) == bool(technical)]
    def measured(rows, key):
        values = [_finite(r.get(key)) for r in rows]
        valid = [v for v in values if v is not None]
        return {'status': 'RECORDED' if valid else 'NOT_RECORDED', 'seconds_sum': sum(valid) if valid else None,
                'records': len(rows), 'records_with_duration': len(valid)}
    local = [r for r in costs if r['timing_category'] == ('TECHNICAL_SMOKE_SEPARATE' if technical else 'CURRENT_K5_LOCAL_FIT')]
    historical = [r for r in costs if r['timing_category'] == 'HISTORICAL_GLOBAL_DEPENDENCY']
    evaluation = {}
    if (run_dir / 'evaluation/METRICS.json').is_file():
        evaluation = _small_json(run_dir / 'evaluation/METRICS.json')
    comparison = {}
    if (run_dir / 'comparison_k3/COMPARISON.json').is_file():
        comparison = _small_json(run_dir / 'comparison_k3/COMPARISON.json')
    support = {}
    if (run_dir / 'K3_K5_TEST_SUPPORT_AUDIT.json').is_file():
        support = _small_json(run_dir / 'K3_K5_TEST_SUPPORT_AUDIT.json')
    phase_costs = {
        'historical_Global_generation_not_incurred_by_K5': measured(historical, 'historical_global_generation_wall_seconds'),
        'current_Global_dependency_import_validation': measured(imports, 'reuse_verification_wall_seconds'),
        'current_technical_smoke_fit' if technical else 'current_new_local_fit_ledger': measured(local, 'current_K5_fit_ledger_wall_seconds'),
        'current_prediction_worker_envelopes': measured(prediction_events, 'elapsed_wall_seconds'),
        'current_DEV_calibration_last_call': measured([calibration] if calibration else [], 'wall_seconds'),
        'current_TEST_exact_K3_K5_support_check_last_call': measured([support] if support else [], 'wall_seconds'),
        'current_evaluation_including_no_fit_diagnostic_last_call': measured([evaluation] if evaluation else [], 'wall_seconds'),
        'current_paired_K3_K5_comparison_last_call': measured([comparison] if comparison else [], 'wall_seconds'),
        'current_export': {'status': 'RECORDED_IN_EACH_IMMUTABLE_EXPORT_RECEIPT', 'seconds_sum': None,
                           'reason': 'Current export has not finished when its evidence archive is constructed.'}}
    projections = []
    for model in MODELS:
        for method in ('scratch', 'full_ft', 'l2sp'):
            measured_values = samples.get((model, method), [])
            mean = statistics.mean(measured_values) if measured_values else None
            completed = len(measured_values)
            projections.append({'model': model, 'method': method, 'planned_local_states': 15,
                'completed_measured_states': completed, 'mean_observed_wall_seconds': mean,
                'projected_full_local_group_seconds': mean * 15 if mean is not None else None,
                'projected_remaining_local_group_seconds': mean * max(0, 15-completed) if mean is not None else None,
                'projection_basis': 'current_K5_completed_local_fit_ledger_mean', 'changes_training_settings': False,
                'omitted_costs': 'inference, calibration, evaluation, audit, export, validation, startup outside ledger and retry tails'})
    all_measured = all(r['projected_full_local_group_seconds'] is not None for r in projections)
    report = {'schema': 'JEET_EWELD_K5_BUDGET_DIAGNOSTIC_V1', 'status': 'MEASURED_DIAGNOSTIC_AVAILABLE' if costs else 'NO_JOB_TIMING_YET',
        'generated_at': utc_now(), 'technical_only': bool(technical), 'observed_jobs': len(costs),
        'job_status_counts': status_counts, 'planned_logical_states': 32 if technical else 384,
        'planned_production_Global_imports': 24, 'planned_production_new_local_states': 360,
        'cost_categories': phase_costs, 'cost_categories_are_not_a_total_elapsed_time': True,
        'worker_and_command_envelopes_overlap_fit_and_stage_costs_and_are_not_additive': True,
        'all_command_invocation_timings_preserved_separately': True,
        'phase_last_call_timings_are_not_all_retry_cumulative_costs': True,
        'historical_Global_is_excluded_from_current_K5_cost': True,
        'original_K3_local_training_only_planning_hours': 4.863055,
        'prior_K5_local_training_only_planning_hours': 8.105092,
        'prior_plan_is_not_measured_K5_time_or_total_completion_guarantee': True,
        'updated_full_local_training_only_projection_seconds': sum(r['projected_full_local_group_seconds'] for r in projections) if all_measured else None,
        'updated_remaining_local_training_only_projection_seconds': sum(r['projected_remaining_local_group_seconds'] for r in projections) if all_measured else None,
        'projection_complete_model_method_cells': sum(r['projected_full_local_group_seconds'] is not None for r in projections),
        'projection_required_model_method_cells': 24,
        'cap_hit_is_evidence_of_nonconvergence': False, 'budget_automatically_increased': False,
        'concurrent_GPU_processes_measured': False, 'exclusive_GPU_benchmark_claim': False,
        'test_cache_or_predictions_read': False, 'scientific_audit_performed': False,
        'issues': issues, 'costs': costs, 'curves': curves, 'projections': projections}
    write_csv(run_dir / 'TRAINING_COST.csv', costs)
    write_csv(run_dir / 'GLOBAL_IMPORT_COST.csv', imports)
    write_csv(run_dir / 'VALIDATION_CURVE_DIAGNOSTIC.csv', curves)
    write_csv(run_dir / 'TIMING_PROJECTION.csv', projections)
    write_csv(run_dir / 'WORKER_COST_ENVELOPES.csv', worker_events)
    write_csv(run_dir / 'COMMAND_COST_ENVELOPES.csv', command_events)
    dump_json(run_dir / 'BUDGET_DIAGNOSTIC.json', report)
    return report


def refresh_budget_from_metadata(root, execution, contract=None):
    """Refresh cost evidence at Collect/Export using text metadata only.

    Never instantiate the coordinator, deserialize a weight, open an NPZ, score
    predictions, or alter a fit/coefficients/contract while collecting evidence.
    """
    root, execution = _absolute(root), _absolute(execution)
    contract = dict(contract or {})
    technical = execution.parent.name == 'technical'
    settings = contract.get('settings') or {}
    runtime_path = execution / 'RUNTIME_AND_SETTINGS.json'
    if not settings and runtime_path.is_file():
        settings = _small_json(runtime_path).get('settings') or {}
    template = root / 'eweld/configs/forecast_spectral_k5_v1/EXECUTION_CONTRACT_TEMPLATE.json'
    if not settings and template.is_file():
        settings = _small_json(template)
    register_json = execution / 'JOB_REGISTER.json'
    register_csv = execution / 'JOB_REGISTER.csv'
    if register_json.is_file():
        rows = _small_json(register_json).get('rows', [])
    elif register_csv.is_file():
        rows = _small_csv(register_csv)
    else:
        rows = []
    require(isinstance(rows, list), 'Cost-refresh job register must contain a row list')
    jobs, issues = {}, []
    for row in rows:
        name = row.get('job_id')
        require(isinstance(name, str) and bool(name), 'Cost-refresh job row lacks an identity')
        require(name not in jobs, 'Duplicate cost-refresh job identity')
        directory = safe_relative(execution, 'jobs/' + name)
        entry = {**row, 'job_dir': str(directory), 'spec': None, 'summary': None}
        for filename, field in (('FORECAST_JOB.json', 'spec'), ('training_summary.json', 'summary')):
            path = directory / filename
            if path.is_file():
                try:
                    entry[field] = _small_json(path)
                except Exception as exc:
                    issues.append({'job_id': name, 'metadata': filename, 'error': str(exc)})
        if entry['summary'] is None and (directory / 'STRUCTURAL_FALLBACK.json').is_file():
            entry['summary'] = _small_json(directory / 'STRUCTURAL_FALLBACK.json')
        jobs[name] = entry
    result = budget_report(execution, jobs, settings, technical=technical)
    result.update(refreshed_at_collection_from_existing_text_metadata=True,
                  metadata_read_issues=issues, refresh_training_or_prediction_calls=0,
                  current_export_duration_recorded_after_completion_in_receipt=True)
    dump_json(execution / 'BUDGET_DIAGNOSTIC.json', result)
    return result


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
        root / "eweld/code/jeet_forecast_k5_v1",
        root / "eweld/configs/forecast_spectral_k5_v1",
        root / "eweld/tests/forecast_spectral_k5_v1",
        root / "eweld/scripts/K5_FORECAST.ps1",
        root / "eweld/scripts/K5_LAUNCHER_COMMON.ps1",
        root / "eweld/docs/operations/SPECTRAL_K5_README_KO.md",
        root / "eweld/docs/operations/SPECTRAL_K5_SOURCE_REVIEW_KO.md",
    ])
    budget_refresh_status = 'NO_EXECUTION_SELECTED'
    if execution is not None:
        try:
            refresh_budget_from_metadata(root, execution, contract)
            budget_refresh_status = 'REFRESHED_FROM_EXISTING_TEXT_METADATA'
        except Exception as exc:
            budget_refresh_status = 'FAILED_EXPLICIT_COST_METADATA_WARNING'
            dump_json(execution / 'COST_REFRESH_WARNING.json', {
                'status': 'COST_REFRESH_FAILED', 'error_type': type(exc).__name__, 'error': str(exc),
                'scientific_evaluation_not_recomputed': True, 'at': utc_now()})
            omitted.append({'path': execution_relative + '/BUDGET_DIAGNOSTIC.json',
                            'reason': 'COST_METADATA_REFRESH_FAILED', 'error': str(exc)})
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
        "schema": "JEET_EWELD_K5_COMPACT_RETURN_V1", "generated_at": utc_now(),
        "scientific_status": state, "source_execution_status": scientific_record.get("status"),
        "artifact_integrity_status": "VERIFY_USING_MANIFEST_AND_ZIP_SIDECAR",
        "scientific_audit_status": "NOT_PERFORMED_BY_EXPORT",
        "source_execution_audit_status": source_audit.get("status", "NOT_RECORDED"),
        "source_execution_audit_sha256": source_audit_sha,
        "source_execution_audit_relative_path": execution_relative+"/EXECUTION_AUDIT.json" if source_audit_sha else None,
        "selected_execution_relative_path": execution_relative,
        "execution_fingerprint": contract.get("execution_fingerprint", contract.get("fingerprint")),
        "summary_rows": 64, "expected_seed_rows": 192, "expected_cluster_rows": 320,
        "expected_logical_states": 384, "expected_new_local_fits": 360, "expected_Global_imports": 24,
        "summary_status_counts": statuses,
        "evaluation_source": source, "evaluation_primary_complete_recorded": evaluation.get("primary_complete"),
        "budget_refresh_status": budget_refresh_status,
        "summary_issues": summary_issues, "failure": str(failure) if isinstance(failure, BaseException) else failure,
        "omitted_text_evidence": omitted,
        "compact_text_scope_complete": not any(r["reason"] not in {"NOT_PRESENT"} for r in omitted),
        "full_prediction_arrays_included": False, "full_checkpoints_included": False,
        "raw_or_hourly_cache_included": False, "virtual_environment_included": False,
        "test_cache_or_prediction_arrays_opened": False,
        "full_resume_bundle_action": "PackTransfer",
        "scope": "Post-hoc stored Spectral K5 sensitivity; K3 results preserved; 2021 previously observed",
        "pure_K_causal_effect_claim": False, "three_clustering_algorithms_robustness_claim": False,
        "new_CI_or_p_values": False,
        "limitations": [
            "Artifact SHA/CRC integrity is separate from scientific audit and experiment completion.",
            "Metrics are copied from existing evaluation text; no forecasts or scores are computed by export.",
            "Missing planned rows remain present with null primary metrics; technical smoke is not production completion.",
        ],
    }
    returns = area_dir / "returns"
    returns.mkdir(exist_ok=True)
    identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:10]
    path = returns / ("JEET_R1_EWELD_SPECTRAL_K5_RESULT_" + identifier + ".zip")
    virtual = {
        "RETURN_SUMMARY.json": _json_bytes(report),
        "SUMMARY_64.json": _json_bytes({"schema": "JEET_EWELD_K5_RETURN_SUMMARY64_V1", "rows": summary}),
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
                "schema": "JEET_EWELD_K5_COMPACT_EXPORT_MANIFEST_V1", "files": entries,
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
