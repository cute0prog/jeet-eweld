"""Stored-prediction size-factor-one arithmetic and descriptive summaries.

Only the accepted numpy/pandas statistics module is imported. This module has
no model loader, fit, forward, device, clustering, or source-writing operation.
The original seven Global/FT/L2 outputs are reconstructed with the unchanged
source scorer before the additional size-factor-one mixtures are scored.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

from . import source_statistics as original

MODELS = original.MODELS
SEEDS = original.SEEDS
METHODS = ("full_ft", "l2sp")
PARTITIONS = ("K3", "K5")
METRICS = original.METRIC_KEYS
REFERENCES = ("global", "raw", "fixed", "official_hierarchical")
ANALYSIS_VARIANT = "size_factor_one"
StatisticsError = original.StatisticsError


def _require(condition, message):
    if not condition:
        raise StatisticsError(message)


def _number(value, *, nullable=False):
    if value is None or value == "":
        if nullable:
            return None
        raise StatisticsError("Required numerical value is missing")
    value = float(value)
    _require(math.isfinite(value), "Nonfinite metric or coefficient is forbidden")
    return value


def _boolean(value):
    if value in (True, 1, "True", "true", "1"):
        return True
    if value in (False, 0, "False", "false", "0", None, ""):
        return False
    raise StatisticsError("Invalid boolean field")


def _coefficient_index(coefficients):
    if isinstance(coefficients, Mapping):
        if "cells" in coefficients:
            source = coefficients["cells"]
        elif all(isinstance(k, tuple) and len(k) == 4 for k in coefficients):
            source = list(coefficients.values())
        else:
            raise StatisticsError("Coefficient map needs four-coordinate keys or cells")
    else:
        source = coefficients
    result = {}
    for row in source:
        key = (str(row["partition"]), str(row["model"]), str(row["method"]), int(row["cluster"]))
        _require(key not in result, "Duplicate coefficient cell")
        result[key] = row
    return result


def score_block(partition: str, model: str, seed: int, customer: str, cluster: int,
                origins: Any, y: Any, global_pred: Any, full_ft_raw: Any,
                l2sp_raw: Any, coefficients) -> dict:
    """Score one customer's saved pointwise arrays, keeping all approved targets.

    ``method`` in the two new outputs remains full_ft/l2sp and is paired with
    ``analysis_variant=size_factor_one``. Original reconstruction rows retain
    original method names (global, full_ft_raw/fixed/hierarchical, l2sp_*).
    Returned tables contain only scalar metrics/identity fields, never arrays.
    """
    partition, model = str(partition), str(model)
    seed, customer, cluster = int(seed), str(customer), int(cluster)
    _require(partition in PARTITIONS, "Unknown analysis partition")
    _require(model in MODELS and seed in SEEDS, "Unexpected declared model or seed")
    t, targets, digest = original.canonical_block(customer, origins, y)
    months = t.astype("datetime64[ns]").astype("datetime64[M]").astype(str)
    _require(all(str(m).startswith("2021-") for m in months), "Production no-fit evaluation requires approved 2021 TEST origins")
    pred = {"global": np.asarray(global_pred), "full_ft": np.asarray(full_ft_raw),
            "l2sp": np.asarray(l2sp_raw)}
    for method, value in pred.items():
        _require(value.shape == targets.shape and np.isfinite(value).all(),
                 f"{method}: nonfinite or mis-shaped raw predictions; no target removal")

    lookup = _coefficient_index(coefficients)
    selected = {}
    calibration = []
    for method in METHODS:
        key = (partition, model, method, cluster)
        _require(key in lookup, f"Missing frozen coefficient {key}")
        c = dict(lookup[key])
        for field in ("lambda_fixed", "lambda_hierarchical", "lambda_size1"):
            c[field] = _number(c.get(field))
            _require(0 <= c[field] <= 1, "Shrinkage coefficient is outside [0,1]")
        selected[method] = c
        calibration.append({"model": model, "method": method, "cluster": cluster,
                            "lambda_fixed": c["lambda_fixed"],
                            "lambda_hierarchical": c["lambda_hierarchical"],
                            "status": "COMPLETE", "technical_only": False})

    # This call is the accepted implementation, not a reimplementation of its
    # original mixture order, monthly slicing, or metric definitions.
    reconstructed = original.score_customer_block(
        model, customer, cluster, seed, t, targets,
        {**pred, "scratch": None}, calibration,
        statuses={m: "COMPLETE" for m in pred}, technical_only=False)
    annual_original = [{"partition": partition, **r} for r in reconstructed["customer_seed"] if r["method"] != "scratch"]
    monthly_original = [{"partition": partition, **r} for r in reconstructed["monthly"] if r["method"] != "scratch"]
    for r in annual_original + monthly_original:
        _require(r["status"] == "COMPLETE", "Official reconstruction is not complete")
    originals = {(r["period"], r["method"]): r for r in annual_original + monthly_original}
    period_masks = [("ALL", np.ones(len(t), dtype=bool))]
    period_masks += [(period, months == period) for period in sorted(set(months))]
    result = {"customer_seed": [], "customer_month_seed": [],
              "official_reconstruction": annual_original,
              "official_month_reconstruction": monthly_original}

    for method in METHODS:
        c = selected[method]
        new_prediction = original.blend_predictions(pred["global"], pred[method], c["lambda_size1"])
        official_prediction = original.blend_predictions(pred["global"], pred[method], c["lambda_hierarchical"])
        for period, mask in period_masks:
            part_y = targets[mask]
            ref_names = {"global": "global", "raw": method + "_raw", "fixed": method + "_fixed",
                         "official_hierarchical": method + "_hierarchical"}
            refs = {name: originals[period, source] for name, source in ref_names.items()}
            g = refs["global"]
            row = {
                "partition": partition, "model": model, "method": method,
                "analysis_variant": ANALYSIS_VARIANT, "customer": customer,
                "cluster": cluster, "seed": seed, "period": period,
                "status": "COMPLETE", "technical_only": False,
                "key_target_digest": g["key_target_digest"],
                "origin_count": g["origin_count"], "target_count": g["target_count"],
                "error_units": "kWh", "smape_units": "percent",
                "lambda_fixed": c["lambda_fixed"],
                "lambda_hierarchical": c["lambda_hierarchical"],
                "lambda_size1": c["lambda_size1"],
                "size1_effective_size_factor": 1.0,
                "active_coefficient_size1": c["lambda_size1"] > 0,
                "active_coefficient_official_hierarchical": c["lambda_hierarchical"] > 0,
                "active_coefficient_fixed": c["lambda_fixed"] > 0,
                "size1_lambda_changed": not math.isclose(c["lambda_size1"], c["lambda_hierarchical"], abs_tol=1e-12, rel_tol=0),
                "size1_prediction_equals_global": bool(np.array_equal(new_prediction[mask], np.asarray(pred["global"], dtype=np.float64)[mask])),
                "size1_prediction_equals_official_hierarchical": bool(np.array_equal(new_prediction[mask], official_prediction[mask])),
                "structural_fallback": False,
            }
            row.update(original.prediction_metrics(part_y, new_prediction[mask]))
            row.update(original.gain_fields(g["mae"], row["mae"]))
            for reference, values in refs.items():
                for metric in METRICS:
                    row[reference + "_" + metric] = values[metric]
                row[reference + "_gain_pct"] = values["gain_pct"]
                row[reference + "_absolute_mae_difference_vs_global"] = values["absolute_mae_difference_method_minus_global"]
            for baseline in ("fixed", "official_hierarchical"):
                relative = original.gain_fields(refs[baseline]["mae"], row["mae"])
                row["gain_vs_" + baseline + "_pct"] = relative["gain_pct"]
                row["absolute_mae_difference_vs_" + baseline] = relative["absolute_mae_difference_method_minus_global"]
            destination = "customer_seed" if period == "ALL" else "customer_month_seed"
            result[destination].append(row)
    return result


def _normalise_row(source):
    """Accept JSON records or round-tripped CSV strings without truthiness bugs."""
    r = dict(source)
    for field in ("partition", "model", "method", "customer", "period", "status"):
        r[field] = str(r.get(field, "ALL" if field == "period" else ""))
    for field in ("cluster", "seed"):
        r[field] = int(r[field])
    _require(r.get("analysis_variant") == ANALYSIS_VARIANT, "Unexpected analysis variant in numerical records")
    complete = r["status"] == "COMPLETE"
    if complete:
        for field in ("target_count", "origin_count"):
            r[field] = int(r[field])
        _require(r["target_count"] == 24 * r["origin_count"] and r["origin_count"] > 0,
                 "Customer metric support is not a complete 24h approved block")
        _require(bool(r.get("key_target_digest")), "Missing exact key/target digest")
        for metric in METRICS:
            r[metric] = _number(r.get(metric))
            for reference in REFERENCES:
                r[reference + "_" + metric] = _number(r.get(reference + "_" + metric))
        for field in ("lambda_fixed", "lambda_hierarchical", "lambda_size1"):
            r[field] = _number(r.get(field))
        for field in ("active_coefficient_size1", "active_coefficient_official_hierarchical", "active_coefficient_fixed",
                      "size1_lambda_changed", "size1_prediction_equals_global", "size1_prediction_equals_official_hierarchical"):
            r[field] = _boolean(r.get(field))
        r.update(original.gain_fields(r["global_mae"], r["mae"]))
        for reference in REFERENCES:
            r[reference + "_gain_pct"] = original.gain_fields(r["global_mae"], r[reference + "_mae"])["gain_pct"]
    return r


def _average_customer(entries, *, partition, model, method, customer, cluster, seeds, period):
    valid = [r for r in entries if r is not None and r["status"] == "COMPLETE"]
    complete = len(valid) == len(seeds)
    if valid:
        for field in ("key_target_digest", "origin_count", "target_count"):
            _require(len({r[field] for r in valid}) == 1, "Customer support differs across declared seeds")
        for field in ("lambda_fixed", "lambda_hierarchical", "lambda_size1"):
            _require(len({r[field] for r in valid}) == 1, "Frozen cluster coefficient differs across seeds")
    row = {
        "partition": partition, "model": model, "method": method,
        "analysis_variant": ANALYSIS_VARIANT, "customer": customer, "cluster": cluster,
        "period": period, "status": "COMPLETE" if complete else "INCOMPLETE",
        "expected_seeds": ",".join(map(str, seeds)), "seeds_complete": len(valid),
        "missing_or_failed_seeds": ",".join(str(s) for s, r in zip(seeds, entries) if r is None or r["status"] != "COMPLETE"),
        "key_target_digest": valid[0]["key_target_digest"] if complete else None,
        "target_count_per_seed": valid[0]["target_count"] if complete else None,
        "origin_count_per_seed": valid[0]["origin_count"] if complete else None,
        "aggregation": "metric_within_customer_seed_then_equal_declared_seed_mean",
        "statistical_sampling_unit": "customer_not_customer_times_seed",
        "error_units": "kWh", "smape_units": "percent", "structural_fallback_seed_count": 0,
    }
    for metric in METRICS:
        row[metric] = float(np.mean([r[metric] for r in valid])) if complete else None
        row["diagnostic_available_seed_mean_" + metric] = float(np.mean([r[metric] for r in valid])) if valid else None
        for reference in REFERENCES:
            field = reference + "_" + metric
            row[field] = float(np.mean([r[field] for r in valid])) if complete else None
    row.update(original.gain_fields(row["global_mae"], row["mae"]))
    for reference in REFERENCES:
        reference_gain = original.gain_fields(row["global_mae"], row[reference + "_mae"])
        row[reference + "_gain_pct"] = reference_gain["gain_pct"]
        row[reference + "_absolute_mae_difference_vs_global"] = reference_gain["absolute_mae_difference_method_minus_global"]
    for field in ("lambda_fixed", "lambda_hierarchical", "lambda_size1"):
        row[field] = valid[0][field] if complete else None
    for field in ("active_coefficient_size1", "active_coefficient_official_hierarchical", "active_coefficient_fixed", "size1_lambda_changed"):
        row[field] = valid[0][field] if complete else None
    row["size1_prediction_equals_global"] = all(r["size1_prediction_equals_global"] for r in valid) if complete else None
    row["size1_prediction_equals_official_hierarchical"] = all(r["size1_prediction_equals_official_hierarchical"] for r in valid) if complete else None
    for baseline in ("fixed", "official_hierarchical"):
        comparison = original.gain_fields(row[baseline + "_mae"], row["mae"])
        row["gain_vs_" + baseline + "_pct"] = comparison["gain_pct"]
        row["absolute_mae_difference_vs_" + baseline] = comparison["absolute_mae_difference_method_minus_global"]
    return row


def _reference_risk(rows, reference):
    values = []
    for r in rows:
        values.append({"mae": r[reference + "_mae"], **original.gain_fields(r["global_mae"], r[reference + "_mae"])})
    return original._risk(values)


def _summarize_group(rows, expected_n, *, partition, model, method, scope, seeds, period="ALL", cluster=None):
    valid = [r for r in rows if r["status"] == "COMPLETE"]
    complete = len(valid) == expected_n and expected_n > 0
    result = {
        "partition": partition, "model": model, "method": method,
        "analysis_variant": ANALYSIS_VARIANT, "scope": scope, "period": period, "cluster": cluster,
        "status": "COMPLETE" if complete else "NO_SCOREABLE_SUPPORT" if not expected_n else "INCOMPLETE",
        "expected_customers": expected_n, "complete_customers": len(valid),
        "missing_or_failed_customers": expected_n - len(valid),
        "expected_seeds": ",".join(map(str, seeds)),
        "primary_three_seed_eligible": complete and tuple(seeds) == SEEDS,
        "primary_weighting": "equal_customers_after_equal_seed_metric_mean" if len(seeds) > 1 else "equal_customers_within_single_seed",
        "absolute_metric_units": "kWh", "smape_units": "percent",
        "statistical_sampling_unit": "customer_not_customer_times_seed",
        "inferential_tests_performed": False, "support_reduced": False,
    }
    for metric in METRICS:
        result["mean_customer_" + metric] = float(np.mean([r[metric] for r in valid])) if complete else None
        result["diagnostic_available_customer_mean_" + metric] = float(np.mean([r[metric] for r in valid])) if valid else None
        for reference in REFERENCES:
            result["mean_customer_" + reference + "_" + metric] = float(np.mean([r[reference + "_" + metric] for r in valid])) if complete else None
    risks = original._risk(valid)
    for key, value in risks.items():
        result[key] = value if complete else None
        result["diagnostic_available_" + key] = value
    for reference in ("raw", "fixed", "official_hierarchical"):
        for key, value in _reference_risk(valid, reference).items():
            result[reference + "_" + key] = value if complete else None
    mean_global = result["mean_customer_global_mae"]
    mean_method = result["mean_customer_mae"]
    result["aggregate_mae_reduction_vs_Global_pct"] = (100 * (mean_global - mean_method) / mean_global) if complete and mean_global > 0 else None
    result["absolute_mean_mae_difference_vs_Global_kwh"] = mean_method - mean_global if complete else None
    for variant, flag in (("size1", "active_coefficient_size1"), ("official_hierarchical", "active_coefficient_official_hierarchical"), ("fixed", "active_coefficient_fixed")):
        active = [r for r in valid if r[flag]]
        result[variant + "_active_coefficient_customers"] = len(active) if complete else None
        result[variant + "_zero_coefficient_customers"] = expected_n - len(active) if complete else None
        result[variant + "_active_coefficient_coverage"] = len(active) / expected_n if complete else None
    active = [r for r in valid if r["active_coefficient_size1"]]
    active_risk = original._risk(active)
    for field in ("negative_transfer_count", "negative_transfer_rate", "severe_negative_transfer_count", "severe_negative_transfer_rate", "gain_defined_customers"):
        result["size1_active_" + field] = active_risk[field] if complete else None
    result["size1_predictions_equal_Global_customers"] = sum(r["size1_prediction_equals_global"] for r in valid) if complete else None
    result["size1_predictions_equal_official_hierarchical_customers"] = sum(r["size1_prediction_equals_official_hierarchical"] for r in valid) if complete else None
    result["size1_lambda_changed_customers"] = sum(r["size1_lambda_changed"] for r in valid) if complete else None
    for field in ("lambda_size1", "lambda_hierarchical", "lambda_fixed"):
        result[field + "_min"] = min(r[field] for r in valid) if complete else None
        result[field + "_max"] = max(r[field] for r in valid) if complete else None
    return result


def _comparison_rows(rows, summary):
    valid = [r for r in rows if r["status"] == "COMPLETE"]
    complete = summary["status"] == "COMPLETE"
    result = []
    for baseline in ("official_hierarchical", "fixed"):
        row = {key: summary[key] for key in ("partition", "model", "method", "scope", "period", "cluster", "status", "expected_customers", "complete_customers", "missing_or_failed_customers", "expected_seeds")}
        row.update({"baseline_variant": baseline, "candidate_variant": ANALYSIS_VARIANT,
                    "statistical_sampling_unit": "customer_not_customer_times_seed", "support_reduced": False,
                    "inferential_tests_performed": False})
        for metric in METRICS:
            a = summary["mean_customer_" + metric]
            b = summary["mean_customer_" + baseline + "_" + metric]
            row["baseline_mean_customer_" + metric] = b
            row["size1_mean_customer_" + metric] = a
            row["difference_size1_minus_baseline_" + metric] = a - b if complete else None
        row["relative_reduction_of_aggregate_mean_mae_pct"] = (100 * (row["baseline_mean_customer_mae"] - row["size1_mean_customer_mae"]) / row["baseline_mean_customer_mae"]) if complete and row["baseline_mean_customer_mae"] > 0 else None
        for field in ("negative_transfer_rate", "severe_negative_transfer_rate", "negative_transfer_count", "severe_negative_transfer_count", "mean_gain_pct"):
            row["baseline_vs_Global_" + field] = summary[baseline + "_" + field]
            row["size1_vs_Global_" + field] = summary[field]
        for field in ("negative_transfer_rate", "severe_negative_transfer_rate"):
            candidate_rate, baseline_rate = summary[field], summary[baseline + "_" + field]
            row["change_size1_minus_baseline_" + field + "_percentage_points"] = 100 * (candidate_rate - baseline_rate) if complete and candidate_rate is not None and baseline_rate is not None else None
        paired = [{"mae": r["mae"], **original.gain_fields(r[baseline + "_mae"], r["mae"])} for r in valid]
        for key, value in original._risk(paired).items():
            row["paired_vs_baseline_" + key] = value if complete else None
        row["paired_relative_gain_denominator"] = "each_customer_baseline_variant_MAE_no_epsilon"
        result.append(row)
    return result


def _severe_case(row):
    result = dict(row)
    selected = []
    for name, field in (("size1", "gain_pct"), ("official_hierarchical", "official_hierarchical_gain_pct"), ("fixed", "fixed_gain_pct")):
        value = row.get(field)
        flagged = value is not None and float(value) <= -5
        result[name + "_severe"] = flagged
        if flagged:
            selected.append(name)
    result["severe_variants"] = ";".join(selected)
    result["case_selection"] = "union_of_all_size1_officialH_fixed_severe_cases_no_topN_limit"
    return result if selected else None


def aggregate_records(customer_seed_rows: Sequence[Mapping], monthly_rows: Sequence[Mapping],
                      expected_ids: Mapping, monthly_support: Mapping,
                      *, models: Sequence[str] = MODELS) -> dict:
    """Aggregate declared partitions/models while retaining incomplete matrix rows.

    ``expected_ids`` maps partition -> {customer: cluster}. ``monthly_support``
    maps partition -> {YYYY-MM: [customer,...]}. These must be frozen source
    support, not the union of successful rows. Subsets of models/partitions are
    allowed so the coordinator can stream sixteen small partition/model units.
    Production matrix completeness is checked by the coordinator afterwards.
    """
    models = tuple(map(str, models))
    _require(bool(models) and len(set(models)) == len(models) and all(m in MODELS for m in models), "Unexpected/duplicate requested models")
    expected = {str(p): {str(u): int(c) for u, c in ids.items()} for p, ids in expected_ids.items()}
    _require(expected and all(p in PARTITIONS for p in expected), "Unknown expected partitions")
    _require(set(monthly_support) == set(expected), "Monthly support partitions differ")
    months = {}
    for partition in expected:
        months[partition] = {}
        for period, ids in monthly_support[partition].items():
            ids = list(map(str, ids))
            _require(len(ids) == len(set(ids)), "Duplicate frozen month customer")
            _require(set(ids) <= set(expected[partition]), "Month contains unexpected customer")
            _require(str(period).startswith("2021-") and len(str(period)) == 7, "Invalid frozen TEST month")
            months[partition][str(period)] = ids

    annual = [_normalise_row(r) for r in customer_seed_rows]
    monthly = [_normalise_row(r) for r in monthly_rows]
    index, month_index = {}, {}
    shared_identity = {}
    shared_global = {}
    for source, destination, is_monthly in ((annual, index, False), (monthly, month_index, True)):
        for r in source:
            p, model, method, uid, seed, period = (r[k] for k in ("partition", "model", "method", "customer", "seed", "period"))
            _require(p in expected and model in models and method in METHODS and uid in expected[p] and seed in SEEDS,
                     "Unexpected partition/model/method/customer/seed in metric records")
            _require(r["cluster"] == expected[p][uid], "Metric cluster differs from frozen membership")
            if is_monthly:
                _require(period in months[p] and uid in months[p][period], "Metric month/customer differs from frozen support")
            else:
                _require(period == "ALL", "Annual metric has a month period")
            key = (p, model, method, uid, seed, period)
            _require(key not in destination, "Duplicate customer/seed/period metric")
            destination[key] = r
            if r["status"] == "COMPLETE":
                identity = (r["key_target_digest"], r["origin_count"], r["target_count"])
                # K3 and K5 retain the same pointwise support. Cluster labels may differ.
                identity_key = (uid, period)
                previous = shared_identity.setdefault(identity_key, identity)
                _require(previous == identity, "Exact metric support differs across methods/seeds/models/partitions")
                global_key = (model, uid, seed, period)
                global_values = tuple(r["global_" + metric] for metric in METRICS)
                _require(shared_global.setdefault(global_key, global_values) == global_values,
                         "Same Global has inconsistent reconstructed metrics")

    tables = {key: [] for key in ("summary", "seed_summary", "customer", "customer_seed", "cluster_summary",
              "month_summary", "customer_month", "customer_month_seed", "comparisons", "monthly_comparisons",
              "severe_cases", "monthly_severe_cases", "seed_month_severe_cases", "activation")}
    tables["customer_seed"] = annual
    tables["customer_month_seed"] = monthly
    for partition, members in expected.items():
        for model in models:
            for method in METHODS:
                averaged = []
                for uid, cluster in members.items():
                    entries = [index.get((partition, model, method, uid, seed, "ALL")) for seed in SEEDS]
                    averaged.append(_average_customer(entries, partition=partition, model=model, method=method,
                                                      customer=uid, cluster=cluster, seeds=SEEDS, period="ALL"))
                tables["customer"].extend(averaged)
                summary = _summarize_group(averaged, len(members), partition=partition, model=model, method=method,
                                           scope="overall", seeds=SEEDS)
                tables["summary"].append(summary)
                tables["comparisons"].extend(_comparison_rows(averaged, summary))
                activation = {k: v for k, v in summary.items() if k in ("partition", "model", "method", "analysis_variant", "status", "expected_customers", "complete_customers", "missing_or_failed_customers", "absolute_tie_count_all_customers", "negative_transfer_count", "negative_transfer_rate") or k.startswith(("size1_", "fixed_active", "fixed_zero", "official_hierarchical_active", "official_hierarchical_zero", "lambda_"))}
                tables["activation"].append(activation)
                for cluster in sorted(set(members.values())):
                    part = [r for r in averaged if r["cluster"] == cluster]
                    tables["cluster_summary"].append(_summarize_group(part, len(part), partition=partition, model=model, method=method,
                                                                     scope="cluster", seeds=SEEDS, cluster=cluster))
                for seed in SEEDS:
                    single = []
                    for uid, cluster in members.items():
                        entries = [index.get((partition, model, method, uid, seed, "ALL"))]
                        single.append(_average_customer(entries, partition=partition, model=model, method=method,
                                                        customer=uid, cluster=cluster, seeds=(seed,), period="ALL"))
                    sr = _summarize_group(single, len(members), partition=partition, model=model, method=method,
                                          scope="single_seed_descriptive", seeds=(seed,))
                    sr["seed"] = seed
                    tables["seed_summary"].append(sr)
                for period, ids in sorted(months[partition].items()):
                    month_averaged = []
                    for uid in ids:
                        entries = [month_index.get((partition, model, method, uid, seed, period)) for seed in SEEDS]
                        month_averaged.append(_average_customer(entries, partition=partition, model=model, method=method,
                                                               customer=uid, cluster=members[uid], seeds=SEEDS, period=period))
                    tables["customer_month"].extend(month_averaged)
                    ms = _summarize_group(month_averaged, len(ids), partition=partition, model=model, method=method,
                                          scope="month", seeds=SEEDS, period=period)
                    ms["expected_support_source"] = "accepted_source_exact_month_customer_keys"
                    tables["month_summary"].append(ms)
                    tables["monthly_comparisons"].extend(_comparison_rows(month_averaged, ms))

    for source, name in ((tables["customer"], "severe_cases"),
                         (tables["customer_month"], "monthly_severe_cases"),
                         (tables["customer_month_seed"], "seed_month_severe_cases")):
        for r in source:
            if r["status"] == "COMPLETE":
                case = _severe_case(r)
                if case is not None:
                    tables[name].append(case)
    primary_complete = all(r["status"] == "COMPLETE" for r in tables["summary"])
    required_tables_complete = all(r["status"] == "COMPLETE" for name in ("summary", "seed_summary", "cluster_summary", "month_summary") for r in tables[name])
    tables["metadata"] = {
        "schema": "JEET_EWELD_SIZE_FACTOR_ONE_DESCRIPTIVE_SUMMARY_V1",
        "status": "COMPLETE" if required_tables_complete else "PARTIAL",
        "primary_complete": primary_complete, "all_required_summaries_complete": required_tables_complete,
        "analysis_variant": ANALYSIS_VARIANT, "partitions": list(expected), "models": list(models),
        "methods": list(METHODS), "seeds": list(SEEDS), "expected_summary_rows": len(expected) * len(models) * 2,
        "expected_seed_rows": len(expected) * len(models) * 2 * 3,
        "expected_customer_rows": sum(len(ids) for ids in expected.values()) * len(models) * 2,
        "expected_customer_seed_rows": sum(len(ids) for ids in expected.values()) * len(models) * 2 * 3,
        "expected_cluster_rows": sum(len(set(ids.values())) for ids in expected.values()) * len(models) * 2,
        "expected_month_summary_rows": sum(len(ms) for ms in months.values()) * len(models) * 2,
        "expected_customer_month_rows": sum(len(ids) for ms in months.values() for ids in ms.values()) * len(models) * 2,
        "monthly_support_customers": {p: {m: len(ids) for m, ids in ms.items()} for p, ms in months.items()},
        "metric_weighting": "within_customer_seed_then_equal_same_three_seeds_then_equal_customers",
        "new_training_or_forward_inference": False, "predictions_ensembled_before_metrics": False,
        "inferential_tests_performed": False, "support_reduced": False,
        "severe_case_policy": "all_size1_or_officialH_or_fixed_severe_cases_without_topN_filter",
        "scope": "Post-hoc fixed-prediction size-factor-one ablation; not a new primary method or fresh holdout."
    }
    return tables
