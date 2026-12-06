"""Auditable EWELD calibration and descriptive evaluation; no fitting or I/O.

Public workflow
---------------
``CalibrationAccumulator(expected_customers={uid: cluster}).add(...)`` accepts
one customer's saved raw prediction banks for a model/seed. ``finalize`` returns
JSON-safe ``cells``, ``grid_rows`` and ``support_rows``. Default calibration
requires exactly seeds 42, 123 and 777. ``expected_seeds=(42,)`` is permitted only
with ``technical_only=True`` and is never a final reliability result.

``score_customer_block`` accepts origins (integer nanoseconds or datetime64),
finite ``y`` shaped (origins,24), and raw predictions with keys global, scratch,
full_ft, l2sp. It returns customer_seed/monthly/coverage/seasonal/paired_seasonal
rows. Calibration may be the full result or its list of cells. Every complete
neural output uses every supplied target. Failed predictions are status rows,
never silently reduced support. Structural fallback must be explicit and equal
to Global. Seasonal donor masks never change the primary neural population.

``summarize`` returns the fixed model x 8-output summary plus customer, seed,
cluster, month, seasonal and paired-seasonal descriptive tables. Incomplete
3-seed or customer coverage leaves primary summary values null; available-only
values, where useful, have explicitly diagnostic field names.

Scientific source: approved Stage08 hierarchical_lambda/select_fixed_lambda;
accepted EWELD B3 calibration.py and evaluation.py; B4 mathops.py exact blend
operation order. DEV O1 pools target rows inside cluster/seed, then averages
seeds equally. Final metrics average each customer's seed metrics, then average
customers equally. O2 and inferential CI/p testing are not performed here.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

MODELS = ("dlinear", "nlinear", "tide", "tsmixer", "itransformer", "patchtst", "nbeats", "nhits")
SEEDS = (42, 123, 777)
RAW_METHODS = ("global", "scratch", "full_ft", "l2sp")
OUTPUTS = ("global", "scratch", "full_ft_raw", "full_ft_fixed", "full_ft_hierarchical",
           "l2sp_raw", "l2sp_fixed", "l2sp_hierarchical")
GRID = tuple(i / 20.0 for i in range(21))
HOUR_NS = 3_600_000_000_000
GOOD = {"COMPLETE", "IMPORTED_VERIFIED", "REUSED_VERIFIED", "STRUCTURAL_GLOBAL_FALLBACK"}
METRIC_KEYS = ("mae", "rmse", "smape")


class StatisticsError(RuntimeError):
    pass


def _json(value):
    if isinstance(value, Mapping):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def canonical_block(customer: str, origins: Any, y: Any, *, allow_empty: bool = False) -> tuple[np.ndarray, np.ndarray, str]:
    """Canonical scientific identity includes exact ordered times and targets."""
    customer = str(customer)
    if not customer or customer.strip() != customer:
        raise StatisticsError("Invalid customer ID")
    raw = np.asarray(origins)
    if raw.ndim != 1:
        raise StatisticsError("Origins must be a one-dimensional vector")
    if np.issubdtype(raw.dtype, np.integer):
        t = np.asarray(raw, dtype=np.int64)
    elif np.issubdtype(raw.dtype, np.datetime64):
        if np.isnat(raw).any():
            raise StatisticsError("NaT origin")
        t = raw.astype("datetime64[ns]").astype(np.int64)
    else:
        raise StatisticsError("Origins must be integer nanoseconds or datetime64, not inferred strings/floats")
    a = np.asarray(y, dtype=np.float64)
    if a.shape != (len(t), 24) or (not len(t) and not allow_empty):
        raise StatisticsError("Targets must have exact shape (nonempty origins,24)")
    if not np.isfinite(a).all():
        raise StatisticsError("Nonfinite approved target; do not drop target rows")
    if np.any(t % (24 * HOUR_NS)) or (len(t) > 1 and np.any(np.diff(t) <= 0)):
        raise StatisticsError("Origins must be strictly increasing unique dataset-naive midnights")
    digest = hashlib.sha256()
    digest.update(b"JEET_EWELD_EXACT_TARGET_KEYS_V1\0")
    digest.update(customer.encode("utf-8") + b"\0")
    digest.update(np.asarray(t, dtype="<i8").tobytes())
    digest.update(np.asarray(a, dtype="<f8").tobytes())
    digest.update(b"horizon=24;target=origin+(h-1)hour;all_target_mask=1")
    return t, a, digest.hexdigest()


def require_aligned(customer: str, reference_origins: Any, reference_y: Any,
                    other_origins: Any, other_y: Any) -> str:
    a = canonical_block(customer, reference_origins, reference_y, allow_empty=True)
    b = canonical_block(customer, other_origins, other_y, allow_empty=True)
    if a[2] != b[2]:
        raise StatisticsError("Prediction keys/targets differ; intersection support reduction is forbidden")
    return a[2]


def prediction_metrics(y: Any, prediction: Any) -> dict:
    targets = np.asarray(y, dtype=np.float64)
    pred = np.asarray(prediction, dtype=np.float64)
    if pred.shape != targets.shape or not targets.size:
        raise StatisticsError("Metrics need equally sized nonempty target/prediction arrays")
    targets = targets.reshape(-1)
    pred = pred.reshape(-1)
    if not np.isfinite(targets).all() or not np.isfinite(pred).all():
        raise StatisticsError("Nonfinite prediction/target; silent row removal is forbidden")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        error = pred - targets
        absolute = np.abs(error)
        squared = error * error
        denom = np.abs(targets) + np.abs(pred)
        smape = np.zeros_like(absolute)
        np.divide(200.0 * absolute, denom, out=smape, where=denom > 0)
        result = {"target_count": int(targets.size), "absolute_error_sum": float(absolute.sum()),
                  "squared_error_sum": float(squared.sum()), "smape_sum": float(smape.sum()),
                  "mae": float(absolute.mean()), "rmse": float(np.sqrt(squared.mean())),
                  "smape": float(smape.mean())}
    if not all(math.isfinite(float(v)) for v in result.values()):
        raise StatisticsError("Metric overflow; no finite-row substitution is allowed")
    return result


def gain_fields(global_mae: Any, method_mae: Any) -> dict:
    if method_mae is None or global_mae is None:
        return {"global_mae": global_mae, "gain_pct": None, "gain_defined": False,
                "gain_undefined_reason": "GLOBAL_OR_METHOD_INCOMPLETE",
                "absolute_mae_difference_method_minus_global": None, "absolute_harm": None}
    g, a = float(global_mae), float(method_mae)
    if not math.isfinite(g) or not math.isfinite(a) or min(g, a) < 0:
        raise StatisticsError("Invalid absolute MAE")
    value = 100.0 * (g - a) / g if g > 0 else None
    if value is not None and not math.isfinite(value):
        raise StatisticsError("Relative gain overflow")
    return {"global_mae": g, "gain_pct": value, "gain_defined": value is not None,
            "gain_undefined_reason": None if value is not None else "GLOBAL_MAE_ZERO",
            "absolute_mae_difference_method_minus_global": a - g, "absolute_harm": a > g}


def blend_predictions(global_prediction: Any, adapted_prediction: Any, lam: float) -> np.ndarray:
    g, a = np.asarray(global_prediction, dtype=np.float64), np.asarray(adapted_prediction, dtype=np.float64)
    if g.shape != a.shape or not np.isfinite(g).all() or not np.isfinite(a).all():
        raise StatisticsError("Invalid aligned blend inputs")
    if not math.isfinite(float(lam)) or not 0 <= float(lam) <= 1:
        raise StatisticsError("Invalid shrinkage coefficient")
    with np.errstate(over="ignore", invalid="ignore"):
        value = g + float(lam) * (a - g)
    if not np.isfinite(value).all():
        raise StatisticsError("Blend overflow")
    return value


def select_fixed_lambda(seed_mae: Any, *, expected_seeds: Sequence[int] = SEEDS,
                        technical_only: bool = False) -> dict:
    seeds = tuple(int(s) for s in expected_seeds)
    if len(seeds) != len(set(seeds)) or not seeds:
        raise StatisticsError("Duplicate or empty calibration seeds")
    if seeds != SEEDS and not (technical_only and seeds == (42,)):
        raise StatisticsError("Primary calibration requires seeds42/123/777; smoke alone uses42")
    scores = np.asarray(seed_mae, dtype=np.float64)
    if scores.shape != (len(seeds), 21) or not np.isfinite(scores).all() or (scores < 0).any():
        raise StatisticsError("Incomplete/nonfinite seed x 21 grid scores")
    mean = scores.mean(axis=0)
    best = float(mean.min())
    threshold = best * (1.0 + 0.1 / 100.0)
    candidates = np.flatnonzero(mean <= threshold)
    if not candidates.size or not math.isfinite(threshold):
        raise StatisticsError("Invalid lambda tolerance selection")
    i = int(candidates[0])
    return {"index": i, "lambda_fixed": GRID[i], "best_mae": best,
            "selected_mae": float(mean[i]), "threshold": threshold, "mean_grid_mae": mean.tolist(),
            "lambda_grid_min": GRID[int(np.argmin(mean))], "expected_seeds": list(seeds),
            "technical_only": bool(technical_only), "primary_three_seed_eligible": seeds == SEEDS and not technical_only}


def hierarchical_components(lambda_fixed: float, seed_gains: Sequence[float | None],
                            n_customers: int, *, expected_seed_count: int = 3,
                            technical_only: bool = False) -> dict:
    lam = float(lambda_fixed)
    if not math.isfinite(lam) or not 0 <= lam <= 1:
        raise StatisticsError("Invalid fixed lambda")
    if isinstance(n_customers, bool) or int(n_customers) != n_customers or n_customers <= 0:
        raise StatisticsError("Reliability n must be positive actual local TRAIN participants")
    if len(seed_gains) != expected_seed_count or (expected_seed_count != 3 and not technical_only):
        raise StatisticsError("Missing seed gain slots; undefined slots must remain explicit")
    values = np.asarray([np.nan if v is None else float(v) for v in seed_gains], dtype=np.float64)
    finite = values[np.isfinite(values)]
    n = int(n_customers)
    nominal = n / (n + 75.0)
    base = {"lambda_fixed": lam, "actual_local_train_n": n, "pretest_n": n,
            "n_definition": "actual_distinct_local_TRAIN_participants",
            "n0": 75, "nominal_size_factor": nominal, "finite_gain_seed_count": int(len(finite)),
            "gain_seed_slots": int(len(values)), "finite_gain_frequency_denominator": int(len(finite)),
            "positive_count": int((finite > 0).sum()), "stability_floor_gain_percentage_points": .10,
            "round_step": .05, "rounding": "Python_round_nearest_ties_to_even",
            "technical_only": bool(technical_only), "sd_ddof": 1 if len(finite) > 1 else None,
            "single_finite_sd_policy": "0_as_original_definition"}
    if not finite.size:
        return {**base, "f_seed": 0., "effective_size_factor": 0., "mean_gain_pct": None,
                "sd_gain_pct": None, "stability_factor": 0., "lambda_unrounded": 0.,
                "lambda_hierarchical": 0., "zero_reason": "NO_VALID_GAIN",
                "gain_evidence_limit": "NO_FINITE_DEV_GAIN"}
    frequency = float(np.mean(finite > 0))
    mean = float(finite.mean())
    sd = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.
    if not math.isfinite(mean) or not math.isfinite(sd):
        raise StatisticsError("Reliability summary overflow")
    stability = 1.0 / (1.0 + sd / (abs(mean) + .10))
    raw = lam * frequency * nominal * stability
    rounded = float(min(1., max(0., round(raw / .05) * .05)))
    reason = None if rounded else ("FIXED_SELECTED_ZERO" if lam == 0 else
             "NO_POSITIVE_SEED_GAIN" if frequency == 0 else "ATTENUATION_OR_ROUNDING_ZERO")
    return {**base, "f_seed": frequency, "effective_size_factor": nominal, "mean_gain_pct": mean,
            "sd_gain_pct": sd, "stability_factor": stability, "lambda_unrounded": raw,
            "lambda_hierarchical": rounded, "zero_reason": reason,
            "gain_evidence_limit": None if finite.size == 3 and not technical_only else
            f"ONLY_{finite.size}_FINITE_DEV_GAINS"}


def _prediction(value: Any, y: np.ndarray, status: Any) -> tuple[np.ndarray | None, str, str | None]:
    info = dict(status) if isinstance(status, Mapping) else {"status": status or "COMPLETE"}
    state = str(info.get("status", "COMPLETE"))
    reason = info.get("reason")
    if state not in GOOD:
        return None, state, reason
    if value is None:
        return None, "MISSING_PREDICTION", reason
    a = np.asarray(value, dtype=np.float64)
    if a.shape != y.shape:
        return None, "PREDICTION_SHAPE_MISMATCH", f"{a.shape} != {y.shape}"
    if not np.isfinite(a).all():
        return None, "NONFINITE_PREDICTION", "No target rows were dropped"
    return a, state, reason


class CalibrationAccumulator:
    """Small sufficient statistics; prediction arrays are not retained."""
    def __init__(self, expected_customers: Mapping[str, int], *, models: Sequence[str] = MODELS):
        self.expected = {str(k): int(v) for k, v in expected_customers.items()}
        self.models = tuple(str(m) for m in models)
        if (not self.expected or not self.models or len(self.models) != len(set(self.models))
                or not set(self.models).issubset(MODELS)):
            raise StatisticsError("Invalid calibration cohort/model declaration")
        self.records: dict[tuple[str, str, int], dict] = {}
        self.key_digests: dict[str, str] = {}

    def add(self, model: str, customer: str, cluster: int, seed: int, origins: Any, y: Any,
            predictions: Mapping[str, Any], statuses: Mapping[str, Any] | None = None) -> None:
        model, customer, cluster, seed = str(model), str(customer), int(cluster), int(seed)
        if model not in self.models or self.expected.get(customer) != cluster or seed not in SEEDS:
            raise StatisticsError("Unexpected model/customer/cluster/seed in DEV calibration")
        key = (model, customer, seed)
        if key in self.records:
            raise StatisticsError("Duplicate DEV model/customer/seed block")
        t, a, digest = canonical_block(customer, origins, y, allow_empty=True)
        old = self.key_digests.setdefault(customer, digest)
        if old != digest:
            raise StatisticsError("DEV keys or targets differ across model/seed; no intersection reduction")
        statuses = statuses or {}
        values = {m: _prediction(predictions.get(m), a, statuses.get(m)) for m in ("global", "full_ft", "l2sp")}
        g, gs, gr = values["global"]
        record = {"model": model, "customer": customer, "cluster": cluster, "seed": seed,
                  "key_target_digest": digest, "origin_count": len(t), "target_count": int(a.size), "methods": {}}
        for method in ("full_ft", "l2sp"):
            p, ps, pr = values[method]
            state, reason, totals = ps, pr, None
            if not a.size:
                state, reason, totals = "NO_DEV_WINDOWS", "Frozen original support has no DEV windows", [0.] * 21
            elif g is None:
                state, reason = "GLOBAL_PREDICTION_UNAVAILABLE", gr or gs
            elif p is not None:
                if ps == "STRUCTURAL_GLOBAL_FALLBACK" and not np.array_equal(p, g):
                    raise StatisticsError("Structural Global fallback prediction is not exactly Global")
                totals = [float(np.abs(blend_predictions(g, p, lam) - a).sum()) for lam in GRID]
                if not np.isfinite(totals).all():
                    raise StatisticsError("DEV grid error sum overflow")
            record["methods"][method] = {"status": state, "reason": reason, "absolute_sums": totals,
                                         "declared_prediction_status": ps}
        self.records[key] = record

    def finalize(self, train_sizes: Mapping, *, expected_seeds: Sequence[int] = SEEDS,
                 technical_only: bool = False) -> dict:
        seeds = tuple(int(s) for s in expected_seeds)
        select_fixed_lambda(np.zeros((len(seeds), 21)), expected_seeds=seeds, technical_only=technical_only)
        cells, grid_rows, support_rows = [], [], []
        clusters = sorted(set(self.expected.values()))
        def actual_n(model, method, cluster):
            values = []
            for seed in seeds:
                keys = ((model, method, cluster, seed), (model, cluster, method, seed),
                        (model, method, cluster), (model, cluster, method), (model, cluster), cluster, str(cluster))
                found = next((train_sizes[k] for k in keys if k in train_sizes), None)
                if isinstance(found, bool) or found is None or int(found) != found or int(found) < 0:
                    return None, "MISSING_ACTUAL_LOCAL_TRAIN_N"
                values.append(int(found))
            if len(set(values)) != 1:
                return None, "LOCAL_TRAIN_N_DIFFERS_ACROSS_SEEDS"
            if values[0] <= 0:
                return None, "NO_LOCAL_TRAIN_PARTICIPANTS"
            if values[0] > sum(c == cluster for c in self.expected.values()):
                raise StatisticsError("Actual TRAIN n exceeds declared fixed cluster membership")
            return values[0], None
        for model in self.models:
            for method in ("full_ft", "l2sp"):
                for cluster in clusters:
                    wanted = sorted(uid for uid, c in self.expected.items() if c == cluster)
                    n, n_error = actual_n(model, method, cluster)
                    scores, missing, fallbacks = [], [], []
                    counts = []
                    for seed in seeds:
                        total, count = np.zeros(21), 0
                        for uid in wanted:
                            r = self.records.get((model, uid, seed))
                            item = None if r is None else r["methods"][method]
                            state = "MISSING_BLOCK" if item is None else item["status"]
                            support_rows.append({"model": model, "method": method, "cluster": cluster,
                                "customer": uid, "seed": seed, "status": state,
                                "target_count": None if r is None else r["target_count"],
                                "key_target_digest": None if r is None else r["key_target_digest"],
                                "reason": None if item is None else item["reason"],
                                "declared_prediction_status": None if item is None else item.get("declared_prediction_status")})
                            if item is None or item["absolute_sums"] is None:
                                missing.append({"customer": uid, "seed": seed, "status": state})
                            else:
                                total += np.asarray(item["absolute_sums"])
                                count += r["target_count"]
                                if state == "STRUCTURAL_GLOBAL_FALLBACK" or (state == "NO_DEV_WINDOWS" and
                                        item.get("declared_prediction_status") == "STRUCTURAL_GLOBAL_FALLBACK"):
                                    fallbacks.append({"customer": uid, "seed": seed, "reason": item["reason"]})
                        counts.append(count)
                        scores.append(total / count if count else np.full(21, np.nan))
                    base = {"model": model, "method": method, "cluster": cluster,
                            "expected_seeds": list(seeds), "completed_seed_count": sum(
                                not any(x["seed"] == s for x in missing) and counts[i] > 0 for i, s in enumerate(seeds)),
                            "completed_seed_count_definition": "complete_DEV_prediction_support_not_neural_fit_count",
                            "actual_local_train_n": n, "expected_dev_customers": len(wanted),
                            "target_count_per_seed": counts, "missing": missing,
                            "structural_fallback_blocks": fallbacks, "technical_only": technical_only,
                            "objective": "O1_all_DEV_target_rows_per_cluster_seed_then_equal_seed_mean",
                            "lambda_fixed": None, "lambda_hierarchical": None}
                    full_structural = len(fallbacks) == len(wanted) * len(seeds) and not missing and all(counts)
                    if full_structural:
                        # An acknowledged transfer fallback is not a local fit.
                        # It needs no estimated coefficient: all outputs are G.
                        cells.append({**base, "status": "STRUCTURAL_GLOBAL_FALLBACK",
                            "reason": "ALL_LOCAL_BLOCKS_EXPLICIT_STRUCTURAL_GLOBAL_FALLBACK",
                            "actual_local_train_n": 0, "neural_fit_completed": False,
                            "lambda_fixed": 0., "lambda_hierarchical": 0.,
                            "effective_size_factor": 0., "nominal_size_factor": 0.,
                            "finite_gain_seed_count": 0, "f_seed": 0., "stability_factor": 0.,
                            "coefficient_policy": "structural_Global_fallback_not_DEV_fit",
                            "zero_reason": "STRUCTURAL_GLOBAL_FALLBACK"})
                        continue
                    if n_error or missing or not all(counts) or len(set(counts)) != 1:
                        cells.append({**base, "status": "INCOMPLETE", "reason": n_error or
                            ("INCOMPLETE_DEV_PREDICTIONS" if missing else "NO_OR_INCONSISTENT_DEV_SUPPORT")})
                        continue
                    fixed = select_fixed_lambda(scores, expected_seeds=seeds, technical_only=technical_only)
                    gains = []
                    for i, seed in enumerate(seeds):
                        g, a = float(scores[i][0]), float(scores[i][fixed["index"]])
                        gain = 100. * (g - a) / g if g > 0 else None
                        gains.append({"seed": seed, "global_mae": g, "fixed_mae": a, "gain_pct": gain,
                                      "reason": None if gain is not None else "GLOBAL_DEV_MAE_ZERO"})
                        for j, lam in enumerate(GRID):
                            grid_rows.append({"model": model, "method": method, "cluster": cluster, "seed": seed,
                                "lambda": lam, "mae": float(scores[i][j]), "target_count": counts[i],
                                "mean_mae_over_declared_seeds": fixed["mean_grid_mae"][j],
                                "within_tolerance": fixed["mean_grid_mae"][j] <= fixed["threshold"],
                                "selected_lambda": j == fixed["index"], "technical_only": technical_only,
                                "objective": base["objective"]})
                    hier = hierarchical_components(fixed["lambda_fixed"], [r["gain_pct"] for r in gains], n,
                        expected_seed_count=len(seeds), technical_only=technical_only)
                    cells.append({**base, **hier, "status": "TECHNICAL_ONLY" if technical_only else "COMPLETE",
                                  "fixed": fixed, "seed_gains": gains,
                                  "lambda_fixed": fixed["lambda_fixed"], "lambda_hierarchical": hier["lambda_hierarchical"]})
        complete = all(c["status"] in ("COMPLETE", "TECHNICAL_ONLY", "STRUCTURAL_GLOBAL_FALLBACK") for c in cells)
        return _json({"schema": "JEET_EWELD_8MODEL_DEV_CALIBRATION_V1", "status":
            ("TECHNICAL_ONLY" if technical_only else "COMPLETE") if complete else "INCOMPLETE",
            "split": "DEV", "expected_seeds": seeds, "technical_only": technical_only,
            "primary_three_seed_eligible": complete and not technical_only and seeds == SEEDS,
            "cells": cells, "grid_rows": grid_rows, "support_rows": support_rows,
            "structural_fallback_cell_count": sum(c["status"] == "STRUCTURAL_GLOBAL_FALLBACK" for c in cells),
            "customer_key_target_digests": self.key_digests,
            "objective": "O1_all_DEV_target_rows_per_cluster_seed_then_equal_seed_mean",
            "test_values_used": False, "test_performance_used_for_selection": False})


def seasonal_naive(history: Any, released_mask: Any, lag_hours: int) -> dict:
    """Use origin-before donors only; unreleased donors remain unavailable."""
    x, m = np.asarray(history, dtype=np.float64), np.asarray(released_mask)
    if lag_hours not in (24, 168) or x.ndim != 2 or m.shape != x.shape or x.shape[1] < lag_hours:
        raise StatisticsError("Invalid seasonal lag/history shape")
    if not np.isin(m, [0, 1]).all() or not np.isfinite(x[m.astype(bool)]).all():
        raise StatisticsError("Invalid released donor mask/value")
    start = x.shape[1] - lag_hours
    values, valid = x[:, start:start + 24].copy(), m[:, start:start + 24].astype(bool)
    if values.shape != (x.shape[0], 24):
        raise StatisticsError("Seasonal donor is not fully before origin")
    values[~valid] = np.nan
    return {"prediction": values, "available_mask": valid, "lag_hours": lag_hours,
            "support_policy": "original_target_keys_with_explicit_released_donor_availability"}


def _cells(calibration: Mapping | Sequence | None) -> dict:
    if calibration is None:
        return {}
    source = calibration.get("cells", []) if isinstance(calibration, Mapping) else calibration
    result = {}
    for c in source:
        key = (str(c["model"]), str(c["method"]), int(c["cluster"]))
        if key in result:
            raise StatisticsError("Duplicate calibration cell")
        result[key] = c
    return result


def score_customer_block(model: str, customer: str, cluster: int, seed: int, origins: Any, y: Any,
                         predictions: Mapping[str, Any], calibration: Mapping | Sequence | None,
                         statuses: Mapping[str, Any] | None = None,
                         seasonal: Mapping[str, Mapping] | None = None,
                         *, technical_only: bool = False, include_daily: bool = False) -> dict:
    model, customer, cluster, seed = str(model), str(customer), int(cluster), int(seed)
    t, targets, digest = canonical_block(customer, origins, y, allow_empty=True)
    statuses, seasonal = statuses or {}, seasonal or {}
    values = {m: _prediction(predictions.get(m), targets, statuses.get(m)) for m in RAW_METHODS}
    g, gs, gr = values["global"]
    output = {"global": (g, gs, gr), "scratch": values["scratch"]}
    cells = _cells(calibration)
    for method in ("full_ft", "l2sp"):
        p, state, reason = values[method]
        if state == "STRUCTURAL_GLOBAL_FALLBACK" and p is not None:
            if g is None or not np.array_equal(p, g):
                raise StatisticsError("Declared structural fallback differs from Global")
        output[method + "_raw"] = (p, state, reason)
        c = cells.get((model, method, cluster))
        for suffix in ("fixed", "hierarchical"):
            key = method + "_" + suffix
            if g is None or p is None:
                output[key] = (None, "RAW_PREDICTION_UNAVAILABLE", reason or gr or state)
            elif c is None or c.get("status") not in ("COMPLETE", "TECHNICAL_ONLY", "STRUCTURAL_GLOBAL_FALLBACK"):
                output[key] = (None, "CALIBRATION_INCOMPLETE", None)
            elif c.get("technical_only", False) and not technical_only:
                output[key] = (None, "TECHNICAL_CALIBRATION_NOT_PRIMARY", None)
            else:
                output[key] = (blend_predictions(g, p, c["lambda_" + suffix]), state, reason)
    base = {"model": model, "customer": customer, "cluster": cluster, "seed": seed,
            "key_target_digest": digest, "origin_count": len(t), "target_count": int(targets.size),
            "technical_only": technical_only, "error_units": "kWh", "smape_units": "percent"}
    result = {"customer_seed": [], "monthly": [], "daily": [], "coverage": [],
              "seasonal": [], "paired_seasonal": []}
    months = t.astype("datetime64[ns]").astype("datetime64[M]").astype(str)
    period_masks = [("ALL", np.ones(len(t), dtype=bool))] + [(p, months == p) for p in sorted(set(months))]
    if include_daily:
        period_masks += [(str(v.astype("datetime64[ns]").astype("datetime64[D]")), t == v) for v in t]
    for period, origin_mask in period_masks:
        count = int(origin_mask.sum())
        part = targets[origin_mask]
        part_origins = t[origin_mask]
        period_digest = canonical_block(customer, part_origins, part, allow_empty=True)[2]
        global_metric = prediction_metrics(part, g[origin_mask]) if g is not None and part.size else None
        dest = "customer_seed" if period == "ALL" else "monthly" if len(period) == 7 else "daily"
        for method in OUTPUTS:
            prediction, state, reason = output[method]
            row = {**base, "method": method, "period": period, "origin_count": count,
                   "target_count": int(part.size), "key_target_digest": period_digest,
                   "status": "NO_SCOREABLE_WINDOWS" if not part.size else state, "reason": reason,
                   "structural_fallback": state == "STRUCTURAL_GLOBAL_FALLBACK"}
            if prediction is not None and part.size:
                row.update(prediction_metrics(part, prediction[origin_mask]))
                row.update(gain_fields(None if global_metric is None else global_metric["mae"], row["mae"]))
            else:
                row.update({k: None for k in (*METRIC_KEYS, "absolute_error_sum", "squared_error_sum", "smape_sum")})
                row.update(gain_fields(None if global_metric is None else global_metric["mae"], None))
            result[dest].append(row)
    for method in OUTPUTS:
        prediction, state, reason = output[method]
        result["coverage"].append({**base, "method": method, "status": state, "reason": reason,
            "predicted_target_count": int(targets.size) if prediction is not None else 0,
            "original_quality_support_target_count": int(targets.size),
            "model_failure_target_count": int(targets.size) if prediction is None else 0,
            "structural_fallback": state == "STRUCTURAL_GLOBAL_FALLBACK"})
    for name, item in seasonal.items():
        if name not in ("seasonal_naive_24h", "seasonal_naive_168h"):
            raise StatisticsError("Undeclared seasonal baseline")
        lag = 24 if name.endswith("_24h") else 168
        pred, valid = np.asarray(item["prediction"], dtype=float), np.asarray(item["available_mask"])
        if pred.shape != targets.shape or valid.shape != targets.shape or not np.isin(valid, [0, 1]).all():
            raise StatisticsError("Seasonal prediction/mask shape mismatch")
        valid = valid.astype(bool)
        if not np.isfinite(pred[valid]).all():
            raise StatisticsError("Nonfinite available seasonal prediction")
        mask_digest = hashlib.sha256(digest.encode() + valid.astype(np.uint8).tobytes()).hexdigest()
        info = {**base, "method": name, "lag_hours": lag, "available_target_count": int(valid.sum()),
                "missing_donor_target_count": int((~valid).sum()),
                "complete_donor_origins": int(valid.all(axis=1).sum()), "paired_key_digest": mask_digest,
                "support_policy": "explicit_available_donor_subset_of_frozen_original_target_keys",
                "status": "COMPLETE" if valid.all() and valid.size else
                          "PARTIAL_DONOR_SUPPORT" if valid.any() else "NO_DONOR_SUPPORT"}
        metrics = prediction_metrics(targets[valid], pred[valid]) if valid.any() else {k: None for k in METRIC_KEYS}
        # Do not replace original target_count with the seasonal donor subset count.
        result["seasonal"].append({**info, **{k: v for k, v in metrics.items() if k != "target_count"}})
        for method, (prediction, state, reason) in output.items():
            paired = {**info, "method": method, "baseline": name, "neural_status": state,
                      "neural_reason": reason, "neural_mae_paired": None, "naive_mae_paired": metrics.get("mae"),
                      "absolute_mae_difference_neural_minus_naive": None, "gain_vs_naive_pct": None}
            if prediction is not None and valid.any():
                pm = prediction_metrics(targets[valid], prediction[valid])
                paired.update({"neural_mae_paired": pm["mae"],
                    "neural_rmse_paired": pm["rmse"], "neural_smape_paired": pm["smape"],
                    "absolute_mae_difference_neural_minus_naive": pm["mae"] - metrics["mae"],
                    "gain_vs_naive_pct": gain_fields(metrics["mae"], pm["mae"])["gain_pct"]})
            result["paired_seasonal"].append(paired)
    return _json(result)


def _risk(rows: Sequence[Mapping]) -> dict:
    usable = [r for r in rows if r.get("mae") is not None]
    gains = [float(r["gain_pct"]) for r in usable if r.get("gain_pct") is not None]
    zero = [r for r in usable if r.get("global_mae") == 0]
    difference = [float(r["absolute_mae_difference_method_minus_global"]) for r in usable
                  if r.get("absolute_mae_difference_method_minus_global") is not None]
    negative = sum(x < 0 for x in gains)
    severe = sum(x <= -5 for x in gains)
    return {"risk_customer_count": len(usable), "gain_defined_customers": len(gains),
            "gain_undefined_customers": len(usable) - len(gains), "global_zero_customers": len(zero),
            "improved_count": sum(x > 0 for x in gains), "negative_transfer_count": negative,
            "severe_negative_transfer_count": severe,
            "negative_transfer_rate": negative / len(gains) if gains else None,
            "severe_negative_transfer_rate": severe / len(gains) if gains else None,
            "mean_gain_pct": float(np.mean(gains)) if gains else None,
            "median_gain_pct": float(np.median(gains)) if gains else None,
            "worst_gain_pct": min(gains) if gains else None,
            "absolute_harm_count_all_customers": sum(x > 0 for x in difference),
            "absolute_tie_count_all_customers": sum(x == 0 for x in difference),
            "global_zero_absolute_harm_count": sum(r.get("absolute_mae_difference_method_minus_global", 0) > 0 for r in zero),
            "gain_rate_denominator": "customers_with_finite_global_relative_gain",
            "statistical_sampling_unit": "customer_not_customer_times_seed"}


def _normalise_expected(expected_customers, clusters=None):
    if isinstance(expected_customers, Mapping):
        return {str(k): int(v) for k, v in expected_customers.items()}
    clusters = clusters or {}
    ids = list(expected_customers)
    result = {str(k): int(clusters[str(k)]) if str(k) in clusters else None for k in ids}
    if len(result) != len(ids):
        raise StatisticsError("Duplicate expected customer")
    return result


def _average_rows(rows, expected, seeds, models, methods=OUTPUTS, technical_only=False):
    index = {}
    shared_keys = {}
    for r in rows:
        key = (str(r["model"]), str(r["method"]), str(r["customer"]), int(r["seed"]))
        if key in index:
            raise StatisticsError("Duplicate customer/seed metric row")
        if key[0] not in models or key[1] not in methods or key[2] not in expected or key[3] not in seeds:
            raise StatisticsError("Unexpected model/output/customer/seed in metrics")
        if expected[key[2]] is not None and int(r["cluster"]) != expected[key[2]]:
            raise StatisticsError("Metric cluster changed from fixed membership")
        identity = (r.get("key_target_digest"), r.get("target_count"), r.get("origin_count"))
        if shared_keys.setdefault(key[2], identity) != identity:
            raise StatisticsError("Metric target/key support differs across model/method/seed")
        index[key] = r
    averaged = []
    for model in models:
        for method in methods:
            for uid, cluster in expected.items():
                entries = [index.get((model, method, uid, seed)) for seed in seeds]
                valid = [r for r in entries if r is not None and r.get("status") in GOOD and
                         all(r.get(k) is not None and math.isfinite(float(r[k])) for k in METRIC_KEYS)]
                complete = len(valid) == len(seeds)
                if complete:
                    for field in ("target_count", "origin_count", "key_target_digest"):
                        if len({r[field] for r in valid}) != 1:
                            raise StatisticsError("Metric support differs across seeds")
                    if any(bool(r.get("technical_only", False)) for r in valid) and not technical_only:
                        complete = False
                row = {"model": model, "method": method, "customer": uid, "cluster": cluster,
                       "expected_seeds": ",".join(map(str, seeds)), "seeds_complete": len(valid),
                       "status": ("COMPLETE_WITH_STRUCTURAL_FALLBACK" if any(r.get("structural_fallback") for r in valid)
                                  else "COMPLETE") if complete else "INCOMPLETE",
                       "structural_fallback_seed_count": sum(bool(r.get("structural_fallback")) for r in valid),
                       "target_count_per_seed": valid[0]["target_count"] if complete else None,
                       "origin_count_per_seed": valid[0]["origin_count"] if complete else None,
                       "key_target_digest": valid[0]["key_target_digest"] if complete else None,
                       "aggregation": "metric_within_customer_seed_then_equal_declared_seed_mean",
                       "technical_only": technical_only,
                       "missing_or_failed_seeds": ",".join(str(s) for s, r in zip(seeds, entries) if r not in valid)}
                for k in METRIC_KEYS:
                    row[k] = float(np.mean([r[k] for r in valid])) if complete else None
                    row["diagnostic_available_seed_mean_" + k] = float(np.mean([r[k] for r in valid])) if valid else None
                averaged.append(row)
    globals_ = {(r["model"], r["customer"]): r for r in averaged if r["method"] == "global"}
    for row in averaged:
        g = globals_.get((row["model"], row["customer"]))
        if g is not None and row["mae"] is not None and g["mae"] is not None and row["key_target_digest"] != g["key_target_digest"]:
            raise StatisticsError("Method and Global metric keys differ")
        row.update(gain_fields(None if g is None else g["mae"], row["mae"]))
    return averaged


def _summary(rows, models, methods, expected_n, *, primary=True, scope="overall"):
    result = []
    for model in models:
        for method in methods:
            group = [r for r in rows if r["model"] == model and r["method"] == method]
            valid = [r for r in group if r.get("mae") is not None]
            complete = len(valid) == expected_n and expected_n > 0
            row = {"model": model, "method": method, "scope": scope,
                   "status": "COMPLETE" if complete and primary else "TECHNICAL_ONLY" if complete else
                             "NO_SCOREABLE_SUPPORT" if not expected_n else "INCOMPLETE",
                   "expected_customers": expected_n, "complete_customers": len(valid),
                   "missing_or_failed_customers": expected_n - len(valid),
                   "primary_three_seed_eligible": complete and primary,
                   "primary_weighting": "equal_customers_after_equal_seed_metric_mean",
                   "structural_fallback_customers": sum(r.get("structural_fallback_seed_count", 0) > 0 for r in valid),
                   "absolute_metric_units": "kWh", "smape_units": "percent"}
            for k in METRIC_KEYS:
                mean = float(np.mean([r[k] for r in valid])) if valid else None
                row["mean_customer_" + k] = mean if complete and primary else None
                row["diagnostic_available_customer_mean_" + k] = mean
            risks = _risk(valid)
            if complete and primary:
                row.update(risks)
            else:
                row.update({"diagnostic_available_" + k: v for k, v in risks.items()})
            result.append(row)
    return result


def summarize(metric_rows: Sequence[Mapping], expected_customers, *, expected_seeds: Sequence[int] = SEEDS,
              models: Sequence[str] = MODELS, clusters: Mapping[str, int] | None = None,
              month_rows: Sequence[Mapping] = (), expected_month_customers: Mapping | None = None,
              seasonal_rows: Sequence[Mapping] = (), paired_seasonal_rows: Sequence[Mapping] = (),
              technical_only: bool = False) -> dict:
    seeds, models = tuple(int(s) for s in expected_seeds), tuple(str(m) for m in models)
    if len(seeds) != len(set(seeds)) or not seeds or (seeds != SEEDS and not (technical_only and seeds == (42,))):
        raise StatisticsError("Primary summary requires all three declared seeds; one seed is technical only")
    expected = _normalise_expected(expected_customers, clusters)
    avg = _average_rows(metric_rows, expected, seeds, models, technical_only=technical_only)
    summary = _summary(avg, models, OUTPUTS, len(expected), primary=not technical_only)
    cluster_summary, seed_summary, monthly_summary, customer_month = [], [], [], []
    for c in sorted({v for v in expected.values() if v is not None}):
        chosen = [r for r in avg if r["cluster"] == c]
        cs = _summary(chosen, models, OUTPUTS, sum(v == c for v in expected.values()), primary=not technical_only, scope="cluster")
        cluster_summary.extend({**r, "cluster": c} for r in cs)
    for seed in seeds:
        single = _average_rows([r for r in metric_rows if int(r["seed"]) == seed], expected, (seed,), models, technical_only=technical_only)
        ss = _summary(single, models, OUTPUTS, len(expected), primary=True, scope="single_seed_descriptive")
        seed_summary.extend({**r, "seed": seed, "primary_three_seed_eligible": False,
                             "primary_weighting": "equal_customers_within_single_seed"} for r in ss)
    periods = sorted({str(r["period"]) for r in month_rows} | set(expected_month_customers or {}))
    for period in periods:
        part = [r for r in month_rows if str(r["period"]) == period]
        explicit = expected_month_customers is not None and period in expected_month_customers
        ids = expected_month_customers[period] if explicit else sorted({str(r["customer"]) for r in part})
        wanted = {uid: expected[uid] for uid in map(str, ids)}
        mm = _average_rows(part, wanted, seeds, models, technical_only=technical_only)
        customer_month.extend({**r, "period": period} for r in mm)
        ms = _summary(mm, models, OUTPUTS, len(wanted), primary=not technical_only and explicit, scope="month")
        monthly_summary.extend({**r, "period": period, "expected_support_source":
            "frozen_month_customer_keys" if explicit else "observed_rows_union_descriptive_only"} for r in ms)
    # Seasonal summaries preserve the donor-availability subset explicitly. They
    # do not enter the 64-row neural comparison and never alter its expected IDs.
    seasonal_summary = []
    for model in models:
        for method in ("seasonal_naive_24h", "seasonal_naive_168h"):
            part = [r for r in seasonal_rows if r["model"] == model and r["method"] == method]
            seen = {}
            for r in part:
                key = (str(r["customer"]), int(r["seed"]))
                if key in seen or key[0] not in expected or key[1] not in seeds:
                    raise StatisticsError("Duplicate/unexpected seasonal support")
                seen[key] = r
            means, eligible_ids, full_ids, availability = [], [], [], []
            for uid in expected:
                items = [seen.get((uid, s)) for s in seeds]
                if all(r is not None and r.get("mae") is not None for r in items):
                    if len({r["paired_key_digest"] for r in items}) != 1:
                        raise StatisticsError("Seasonal paired support differs across seeds")
                    means.append({k: float(np.mean([r[k] for r in items])) for k in METRIC_KEYS})
                    eligible_ids.append(uid)
                    availability.append(int(items[0]["available_target_count"]))
                    if all(r["status"] == "COMPLETE" for r in items): full_ids.append(uid)
            seasonal_summary.append({"model": model, "method": method,
                "status": "COMPLETE_ORIGINAL_SUPPORT" if len(full_ids) == len(expected) and expected else "EXPLICIT_PARTIAL_DONOR_SUPPORT",
                "expected_customers": len(expected), "complete_declared_seed_customers_with_donors": len(eligible_ids),
                "full_original_support_customers": len(full_ids), "available_targets_per_seed": sum(availability),
                "support_policy": "available_donor_targets_then_equal_seed_metric_then_equal_eligible_customers",
                **{"mean_eligible_customer_" + k: float(np.mean([r[k] for r in means])) if means else None for k in METRIC_KEYS},
                "does_not_change_neural_primary_support": True, "technical_only": technical_only})
    return _json({"schema": "JEET_EWELD_8MODEL_DESCRIPTIVE_METRICS_V1", "summary": summary,
        "customer": avg, "seed_summary": seed_summary, "cluster_summary": cluster_summary,
        "month_summary": monthly_summary, "customer_month": customer_month,
        "seasonal_summary": seasonal_summary, "paired_seasonal": list(paired_seasonal_rows),
        "expected_seeds": seeds, "technical_only": technical_only,
        "primary_complete": not technical_only and bool(summary) and all(r["status"] == "COMPLETE" for r in summary),
        "summary_expected_rows": len(models) * len(OUTPUTS), "inferential_tests_performed": False,
        "predictions_ensembled_before_metrics": False,
        "source_definition": "Stage08/B3 O1 calibration; customer-equal 3-seed evaluation; no O2/CI/p family"})
