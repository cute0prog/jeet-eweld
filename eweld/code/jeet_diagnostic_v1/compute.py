"""Read-only EWELD error decomposition on the frozen original support.

No model/GPU/forecast imports occur here. A caller supplies existing arrays.
Each finalized seed block contributes sum(error within bin)/all original
customer-seed targets. Seed contributions are averaged within each customer;
customers are then weighted equally. Bin-internal pooled means are descriptive
and deliberately named separately from those official-metric contributions.

Typical streaming use::

    threshold = train_positive_p10(train_values, train_released_mask)
    total = PopulationAccumulator(expected_customer_ids)
    acc = ContributionAccumulator(threshold, len(y.reshape(-1)))
    acc.update(y_chunk, existing_prediction_chunk)
    result = acc.finalize(dict(model='dlinear', method='global',
                               customer='U1', cluster=0, seed=42))
    # Write result['bins']; add_seed buffers at most the missing seed results.
    total.add_seed(result)
    report = total.finalize()  # strict 3-seed/complete-customer requirement

The absent TRAIN-positive threshold never comes from TEST. In that case
SMALL_POSITIVE is explicitly N/A and all positive targets are in OTHER_POSITIVE
with an explicit threshold-unavailable policy. Nothing is dropped.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

TARGET_BINS = ("ZERO", "NEGATIVE", "SMALL_POSITIVE", "OTHER_POSITIVE")
PREDICTION_SIGNS = ("NEGATIVE", "ZERO", "POSITIVE")
BIN_KEYS = tuple((b, s) for b in TARGET_BINS for s in PREDICTION_SIGNS)
SEEDS = (42, 123, 777)


class DiagnosticMathError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise DiagnosticMathError(message)


def _finite(values, name):
    array = np.asarray(values, dtype=np.float64)
    require(np.isfinite(array).all(), name + " contains a nonfinite value; no row removal is allowed")
    return array


def train_positive_p10(values, released_mask):
    """P10 of released, strictly positive hourly TRAIN values (linear quantile).

    The caller must slice exactly TRAIN 2018--2019 before this function. Role
    bounds, source hash and cache mask identity belong to the checked reader.
    Missing mask0 values cannot become threshold observations.
    """
    y = np.asarray(values, dtype=np.float64)
    mask = np.asarray(released_mask)
    require(y.ndim == 1 and mask.shape == y.shape, "TRAIN arrays must have equal one-dimensional shapes")
    require(np.isin(mask, [0, 1]).all(), "TRAIN released mask must be binary")
    valid = mask.astype(bool)
    require(np.isfinite(y[valid]).all(), "Released TRAIN values must be finite")
    positive = y[valid & (y > 0)]
    threshold = float(np.quantile(positive, 0.10, method="linear")) if len(positive) else None
    return {
        "threshold": threshold,
        "threshold_status": "TRAIN_POSITIVE_P10_DEFINED" if threshold is not None else "NO_RELEASED_TRAIN_POSITIVE_VALUES",
        "threshold_source": "TRAIN_2018_2019_RELEASED_STRICTLY_POSITIVE_HOURLY_VALUES",
        "quantile_probability": 0.10,
        "quantile_method": "linear",
        "train_hour_count": int(y.size),
        "train_released_hour_count": int(valid.sum()),
        "train_positive_hour_count": int(len(positive)),
        "train_zero_hour_count": int((valid & (y == 0)).sum()),
        "train_negative_hour_count": int((valid & (y < 0)).sum()),
        "small_positive_definition": "0 < target <= TRAIN_positive_P10",
        "other_positive_definition": "target > TRAIN_positive_P10" if threshold is not None else "all target > 0; TRAIN threshold unavailable",
        "null_threshold_policy": "SMALL_POSITIVE_NA_OTHER_POSITIVE_RETAINS_ALL_POSITIVE_TARGETS",
        "test_values_used_for_threshold": False,
    }


def _threshold_record(value):
    if isinstance(value, Mapping):
        result = dict(value)
        threshold = result.get("threshold")
    else:
        threshold = value
        result = {"threshold": value}
    if threshold is not None:
        threshold = float(threshold)
        require(math.isfinite(threshold) and threshold > 0, "P10 threshold must be positive finite or null")
    result["threshold"] = threshold
    result.setdefault("threshold_status", "TRAIN_POSITIVE_P10_DEFINED" if threshold is not None else "NO_RELEASED_TRAIN_POSITIVE_VALUES")
    result.setdefault("null_threshold_policy", "SMALL_POSITIVE_NA_OTHER_POSITIVE_RETAINS_ALL_POSITIVE_TARGETS")
    return result


def target_bin_indices(target, threshold):
    y = _finite(target, "target")
    threshold = _threshold_record(threshold)["threshold"]
    code = np.full(y.shape, 3, dtype=np.int8)
    code[y == 0] = 0
    code[y < 0] = 1
    if threshold is not None:
        code[(y > 0) & (y <= threshold)] = 2
    return code


def prediction_sign_indices(prediction):
    p = _finite(prediction, "prediction")
    code = np.ones(p.shape, dtype=np.int8)
    code[p < 0] = 0
    code[p > 0] = 2
    return code


def _context(context):
    context = dict(context or {})
    required = ("model", "method", "customer", "seed")
    require(all(k in context for k in required), "Block context needs model/method/customer/seed")
    require(all(str(context[k]) for k in ("model", "method", "customer")), "Empty block identity")
    result = {k: context[k] for k in ("model", "method", "customer", "cluster", "seed", "key_target_digest") if k in context}
    result["seed"] = int(result["seed"])
    return result


class ContributionAccumulator:
    """Constant-memory sufficient statistics for one customer/seed/output."""
    def __init__(self, threshold, total_targets: int):
        self.threshold_record = _threshold_record(threshold)
        require(not isinstance(total_targets, bool) and int(total_targets) == total_targets and total_targets > 0,
                "Original customer-seed target denominator must be positive integer")
        self.total_targets = int(total_targets)
        self.observed = 0
        self.counts = np.zeros(12, dtype=np.int64)
        self.abs_sums = np.zeros(12, dtype=np.float64)
        self.squared_sums = np.zeros(12, dtype=np.float64)
        self.smape_sums = np.zeros(12, dtype=np.float64)

    def update(self, target, prediction):
        y = _finite(target, "target")
        p = _finite(prediction, "prediction")
        require(y.shape == p.shape, "Target/prediction chunk shape mismatch")
        require(y.size > 0, "Empty chunk is not a scored block")
        require(self.observed + y.size <= self.total_targets, "Chunk count exceeds original support denominator")
        y, p = y.reshape(-1), p.reshape(-1)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            error = np.abs(y - p)
            squared = (y - p) ** 2
            denominator = np.abs(y) + np.abs(p)
            smape = np.zeros_like(error)
            np.divide(200.0 * error, denominator, out=smape, where=denominator > 0)
        require(np.isfinite(error).all() and np.isfinite(squared).all() and np.isfinite(smape).all(),
                "Metric arithmetic overflow; no finite-row substitution is allowed")
        indices = 3 * target_bin_indices(y, self.threshold_record) + prediction_sign_indices(p)
        self.counts += np.bincount(indices, minlength=12)
        self.abs_sums += np.bincount(indices, weights=error, minlength=12)
        self.squared_sums += np.bincount(indices, weights=squared, minlength=12)
        self.smape_sums += np.bincount(indices, weights=smape, minlength=12)
        self.observed += y.size

    def finalize(self, context):
        identity = _context(context)
        require(self.observed == self.total_targets, "Missing original targets; partial support is not a complete diagnostic")
        require(int(self.counts.sum()) == self.total_targets, "Target/prediction bins do not partition original support")
        require(np.isfinite(self.abs_sums).all() and np.isfinite(self.squared_sums).all() and np.isfinite(self.smape_sums).all(),
                "Accumulated metric overflow")
        n = self.total_targets
        a, q, s = float(self.abs_sums.sum()), float(self.squared_sums.sum()), float(self.smape_sums.sum())
        threshold = self.threshold_record["threshold"]
        metrics = {
            **identity, "status": "COMPLETE", "target_count": n,
            "absolute_error_sum": a, "squared_error_sum": q, "smape_sum": s,
            "mae": a / n, "mse": q / n, "rmse": math.sqrt(q / n), "smape": s / n,
            "threshold": threshold, "threshold_status": self.threshold_record["threshold_status"],
            "aggregation_level": "CUSTOMER_SEED", "unit": "kWh", "smape_unit": "percent",
        }
        rows = []
        for i, (target_bin, sign) in enumerate(BIN_KEYS):
            count = int(self.counts[i])
            na = target_bin == "SMALL_POSITIVE" and threshold is None
            rows.append({
                **identity, "target_bin": target_bin, "prediction_sign": sign,
                "threshold": threshold, "threshold_status": self.threshold_record["threshold_status"],
                "bin_status": "N_A_NO_TRAIN_POSITIVE_THRESHOLD" if na else "OBSERVED" if count else "EMPTY_ON_FIXED_SUPPORT",
                "positive_policy_if_threshold_null": self.threshold_record["null_threshold_policy"],
                "bin_count": count, "original_target_count": n,
                "target_fraction": count / n,
                "absolute_error_sum": float(self.abs_sums[i]),
                "squared_error_sum": float(self.squared_sums[i]),
                "smape_sum": float(self.smape_sums[i]),
                "within_bin_mae": float(self.abs_sums[i] / count) if count else None,
                "within_bin_mse": float(self.squared_sums[i] / count) if count else None,
                "within_bin_rmse_descriptive": math.sqrt(float(self.squared_sums[i] / count)) if count else None,
                "within_bin_smape": float(self.smape_sums[i] / count) if count else None,
                "within_bin_weighting": "targets_inside_this_customer_seed_bin_only",
                "mae_contribution": float(self.abs_sums[i] / n),
                "mse_contribution": float(self.squared_sums[i] / n),
                "smape_contribution": float(self.smape_sums[i] / n),
                "contribution_denominator": "all_original_targets_of_this_customer_seed",
                "rmse_additivity": "MSE_contributions_sum_then_sqrt_inside_customer_seed; do_not_sum_bin_RMSE",
                "aggregation_level": "CUSTOMER_SEED",
            })
        return {"metrics": metrics, "bins": rows}


def aggregate_seed_results(results: Sequence[Mapping], expected_seeds=SEEDS):
    """Combine precisely the declared seeds for a single customer/output."""
    seeds = tuple(int(x) for x in expected_seeds)
    require(len(seeds) == len(set(seeds)) and len(seeds) > 0, "Invalid declared seed set")
    require(len(results) == len(seeds), "Missing seed blocks; available-only aggregation is forbidden")
    by_seed = {int(r["metrics"]["seed"]): r for r in results}
    require(len(by_seed) == len(results) and set(by_seed) == set(seeds), "Duplicate/missing/unexpected seed")
    ordered = [by_seed[s] for s in seeds]
    first = ordered[0]["metrics"]
    keys = ("model", "method", "customer", "cluster", "key_target_digest")
    identity = {k: first[k] for k in keys if k in first}
    n = int(first["target_count"])
    for r in ordered:
        m = r["metrics"]
        require({k:m.get(k) for k in keys} == {k:first.get(k) for k in keys}, "Customer/metric/target identity differs across seeds")
        require(m["status"] == "COMPLETE" and int(m["target_count"]) == n, "Original target support differs across seeds")
        require(m["threshold"] == first["threshold"], "TRAIN threshold changed across seeds")
        require([(b["target_bin"],b["prediction_sign"]) for b in r["bins"]] == list(BIN_KEYS), "Incomplete or reordered bin partition")
    metrics = {
        **identity, "status": "COMPLETE", "expected_seeds": list(seeds), "seeds_complete": len(seeds),
        "target_count_per_seed": n, "threshold": first["threshold"], "threshold_status": first["threshold_status"],
        "aggregation_level": "CUSTOMER_EQUAL_SEED_MEAN", "unit": "kWh", "smape_unit": "percent",
        **{k: float(np.mean([r["metrics"][k] for r in ordered])) for k in ("mae","mse","rmse","smape")},
    }
    bins=[]
    for i,(target_bin,sign) in enumerate(BIN_KEYS):
        source=[r["bins"][i] for r in ordered]
        count=sum(int(b["bin_count"]) for b in source)
        abs_sum=sum(float(b["absolute_error_sum"]) for b in source)
        sq_sum=sum(float(b["squared_error_sum"]) for b in source)
        smape_sum=sum(float(b["smape_sum"]) for b in source)
        bins.append({
            **identity,"target_bin":target_bin,"prediction_sign":sign,
            "expected_seeds":list(seeds),"seeds_complete":len(seeds),
            "threshold":first["threshold"],"threshold_status":first["threshold_status"],
            "bin_status":source[0]["bin_status"] if target_bin=="SMALL_POSITIVE" and first["threshold"] is None else "OBSERVED" if count else "EMPTY_ON_FIXED_SUPPORT",
            "bin_count_all_seeds":count,"original_targets_all_seeds":n*len(seeds),
            "absolute_error_sum":abs_sum,"squared_error_sum":sq_sum,"smape_sum":smape_sum,
            "within_bin_mae":abs_sum/count if count else None,
            "within_bin_mse":sq_sum/count if count else None,
            "within_bin_smape":smape_sum/count if count else None,
            "within_bin_weighting":"pooled_target_occurrences_across_declared_seeds_descriptive_only",
            **{k:float(np.mean([b[k] for b in source])) for k in ("target_fraction","mae_contribution","mse_contribution","smape_contribution")},
            "contribution_denominator":"equal_declared_seed_mean_of_original_customer_seed_denominators",
            "aggregation_level":"CUSTOMER_EQUAL_SEED_MEAN",
        })
    require(math.isclose(sum(b["mae_contribution"] for b in bins),metrics["mae"],rel_tol=1e-12,abs_tol=1e-10),"Customer MAE contribution mismatch")
    require(math.isclose(sum(b["smape_contribution"] for b in bins),metrics["smape"],rel_tol=1e-12,abs_tol=1e-10),"Customer sMAPE contribution mismatch")
    return {"metrics":metrics,"bins":bins}


class PopulationAccumulator:
    """Streaming customer-equal aggregation, with no absent-customer reduction."""
    def __init__(self, expected_customers: Sequence[str], expected_seeds=SEEDS):
        self.expected_customers=tuple(str(x) for x in expected_customers)
        require(self.expected_customers and len(set(self.expected_customers))==len(self.expected_customers),"Duplicate/empty expected customers")
        self.expected_set=set(self.expected_customers)
        self.expected_seeds=tuple(int(x) for x in expected_seeds)
        require(self.expected_seeds and len(set(self.expected_seeds))==len(self.expected_seeds),"Duplicate/empty expected seeds")
        self.pending={}
        self.groups={}

    def add_seed(self,result):
        m=result["metrics"]
        require(m["customer"] in self.expected_set,"Unexpected diagnostic customer")
        require(int(m["seed"]) in self.expected_seeds,"Unexpected diagnostic seed")
        key=(str(m["model"]),str(m["method"]),str(m["customer"]))
        group=self.groups.get(key[:2])
        require(group is None or key[2] not in group["seen"],"Duplicate completed customer seed block")
        pending=self.pending.setdefault(key,{})
        require(int(m["seed"]) not in pending,"Duplicate customer/seed block")
        pending[int(m["seed"])]=result
        if len(pending)==len(self.expected_seeds):
            combined=aggregate_seed_results(list(pending.values()),self.expected_seeds)
            self.add_customer(combined)
            del self.pending[key]
            return combined
        return None

    def add_customer(self,result):
        m=result["metrics"]
        require(m["aggregation_level"]=="CUSTOMER_EQUAL_SEED_MEAN", "Population expects customer seed means, not one seed")
        require(m["customer"] in self.expected_set,"Unexpected diagnostic customer")
        require(tuple(m["expected_seeds"])==self.expected_seeds,"Customer used a different seed set")
        key=(str(m["model"]),str(m["method"]))
        g=self.groups.setdefault(key,{"seen":set(),"metric_sums":defaultdict(float),"target_count_per_seed_sum":0,"bins":[defaultdict(float) for _ in BIN_KEYS]})
        require(m["customer"] not in g["seen"],"Duplicate customer in population")
        require([(b["target_bin"],b["prediction_sign"]) for b in result["bins"]]==list(BIN_KEYS),"Missing/reordered customer bins")
        g["seen"].add(m["customer"])
        g["target_count_per_seed_sum"]+=int(m["target_count_per_seed"])
        for k in ("mae","mse","rmse","smape"):g["metric_sums"][k]+=float(m[k])
        for i,b in enumerate(result["bins"]):
            acc=g["bins"][i]
            for k in ("bin_count_all_seeds","original_targets_all_seeds","absolute_error_sum","squared_error_sum","smape_sum","target_fraction","mae_contribution","mse_contribution","smape_contribution"):
                acc[k]+=float(b[k])
            acc["customers_with_bin"]+=int(b["bin_count_all_seeds"]>0)
            acc["customers_threshold_na"]+=int(b["threshold"] is None)

    def finalize(self):
        require(not self.pending,"Missing declared seed blocks; incomplete diagnostics cannot report primary metrics")
        require(bool(self.groups),"No complete customer diagnostics")
        metrics=[];bins=[];n=len(self.expected_customers)
        for (model,method),g in sorted(self.groups.items()):
            require(g["seen"]==self.expected_set,"Customer population incomplete for "+model+"/"+method)
            m={"model":model,"method":method,"status":"COMPLETE","customers":n,"expected_customers":n,
               "expected_seeds":list(self.expected_seeds),"target_count_per_seed_sum":g["target_count_per_seed_sum"],
               "aggregation":"equal_declared_seed_metric_within_customer_then_equal_original_customers",
               **{"mean_customer_"+k:g["metric_sums"][k]/n for k in ("mae","mse","rmse","smape")},
               "rmse_policy":"average_of_customer_seed_RMSE; not_sqrt_of_population_MSE; do_not_sum_bin_RMSE"}
            group_bins=[]
            for i,(target_bin,sign) in enumerate(BIN_KEYS):
                a=g["bins"][i];count=int(a["bin_count_all_seeds"])
                row={"model":model,"method":method,"target_bin":target_bin,"prediction_sign":sign,
                     "expected_customers":n,"contribution_customer_denominator":n,"declared_seed_count":len(self.expected_seeds),
                     "customers_with_bin":int(a["customers_with_bin"]),"customers_threshold_na":int(a["customers_threshold_na"]),
                     "bin_target_occurrences_all_seeds":count,"original_target_occurrences_all_seeds":int(a["original_targets_all_seeds"]),
                     "pooled_bin_absolute_error_sum":a["absolute_error_sum"],"pooled_bin_squared_error_sum":a["squared_error_sum"],"pooled_bin_smape_sum":a["smape_sum"],
                     "within_bin_mae":a["absolute_error_sum"]/count if count else None,
                     "within_bin_mse":a["squared_error_sum"]/count if count else None,
                     "within_bin_smape":a["smape_sum"]/count if count else None,
                     "within_bin_weighting":"pooled_targets_in_bin_descriptive_only_not_official_customer_weighting",
                     **{k:a[k]/n for k in ("target_fraction","mae_contribution","mse_contribution","smape_contribution")},
                     "contribution_weighting":"original_customer_seed_target_denominator_then_equal_seeds_then_equal_original_customers",
                     "bin_status":"N_A_FOR_ALL_CUSTOMERS" if target_bin=="SMALL_POSITIVE" and a["customers_threshold_na"]==n else "MIXED_THRESHOLD_AVAILABILITY" if target_bin=="SMALL_POSITIVE" and a["customers_threshold_na"] else "OBSERVED" if count else "EMPTY_ON_FIXED_SUPPORT",
                     "rmse_additivity":"MSE_contributions_add; population_RMSE_retains_original_customer_seed_root_order"}
                group_bins.append(row)
            for contribution,metric in [("mae_contribution","mae"),("mse_contribution","mse"),("smape_contribution","smape")]:
                require(math.isclose(sum(x[contribution] for x in group_bins),m["mean_customer_"+metric],rel_tol=1e-11,abs_tol=1e-9),"Population contribution sum mismatch: "+contribution)
            require(math.isclose(sum(x["target_fraction"] for x in group_bins),1.,rel_tol=1e-12,abs_tol=1e-10),"Population target fractions do not sum to one")
            metrics.append(m);bins.extend(group_bins)
        return {"metrics":metrics,"bins":bins,"status":"COMPLETE","customer_denominator":n,
                "seed_denominator":len(self.expected_seeds),"fit_count":0,"predict_count":0}


def aggregate_contributions(rows: Iterable[Mapping], expected_customers, expected_seeds=SEEDS):
    """Convenience for 12-bin CUSTOMER_SEED rows; prefer streaming add_seed.

    This function accepts a CSV iterator and only retains uncompleted 12-bin
    blocks plus missing seeds. All blocks must include every zero-count bin.
    """
    pop=PopulationAccumulator(expected_customers,expected_seeds)
    pending={}
    for raw in rows:
        r=dict(raw);key=(str(r["model"]),str(r["method"]),str(r["customer"]),int(r["seed"]))
        bucket=pending.setdefault(key,{})
        bk=(r["target_bin"],r["prediction_sign"])
        require(bk in BIN_KEYS and bk not in bucket,"Duplicate or unknown bin row")
        bucket[bk]=r
        if len(bucket)==12:
            ordered=[bucket[k] for k in BIN_KEYS];first=ordered[0]
            n=int(first["original_target_count"])
            require(all(int(b["original_target_count"])==n for b in ordered),"Bin denominators differ")
            for b in ordered:
                for k in ("bin_count","original_target_count"):b[k]=int(b[k])
                for k in ("absolute_error_sum","squared_error_sum","smape_sum","target_fraction","mae_contribution","mse_contribution","smape_contribution"):b[k]=float(b[k])
                if b.get("threshold") in (None,""):b["threshold"]=None
                else:b["threshold"]=float(b["threshold"])
            require(sum(b["bin_count"] for b in ordered)==n,"Bin counts do not recover original targets")
            a=sum(b["absolute_error_sum"] for b in ordered);q=sum(b["squared_error_sum"] for b in ordered);s=sum(b["smape_sum"] for b in ordered)
            identity={k:first[k] for k in ("model","method","customer","cluster","key_target_digest") if k in first}
            m={**identity,"seed":key[-1],"status":"COMPLETE","target_count":n,"mae":a/n,"mse":q/n,"rmse":math.sqrt(q/n),"smape":s/n,"threshold":first["threshold"],"threshold_status":first["threshold_status"],"aggregation_level":"CUSTOMER_SEED"}
            pop.add_seed({"metrics":m,"bins":ordered});del pending[key]
    require(not pending,"Incomplete target/prediction cross-bin block")
    return pop.finalize()


class TargetFactsAccumulator:
    """Literal target facts on approved TEST targets, without causal labels."""
    def __init__(self, customer):
        self.customer=str(customer);self.n=0;self.zero=0;self.negative=0;self.positive=0
        self.minimum=None;self.maximum=None;self.naive_abs=0.;self.naive_different=0

    def update(self, target, naive24):
        y=_finite(target,"target");p=_finite(naive24,"naive24")
        require(y.shape==p.shape and y.size>0,"Target/naive shape or empty support mismatch")
        self.n+=int(y.size);self.zero+=int((y==0).sum());self.negative+=int((y<0).sum());self.positive+=int((y>0).sum())
        self.minimum=float(y.min()) if self.minimum is None else min(self.minimum,float(y.min()))
        self.maximum=float(y.max()) if self.maximum is None else max(self.maximum,float(y.max()))
        absolute=np.abs(y-p);require(np.isfinite(absolute).all(),"Target fact difference overflow")
        self.naive_abs+=float(absolute.sum());self.naive_different+=int((y!=p).sum())

    def finalize(self):
        require(self.n>0,"No approved TEST target facts")
        require(math.isfinite(self.naive_abs),"Target fact sum overflow")
        constant=self.minimum==self.maximum
        return {"customer":self.customer,"target_count":self.n,"target_zero_count":self.zero,
                "target_negative_count":self.negative,"target_positive_count":self.positive,
                "target_min":self.minimum,"target_max":self.maximum,"target_is_exact_constant":constant,
                "constant_target_value":self.minimum if constant else None,
                "target_characterization":"ALL_ZERO" if self.zero==self.n else "CONSTANT_NONZERO" if constant else "VARYING",
                "contains_negative_and_positive":bool(self.negative and self.positive),
                "naive24_mae":self.naive_abs/self.n,"naive24_exact_equal_target_count":self.n-self.naive_different,
                "naive24_exactly_matches_all_targets":self.naive_different==0,
                "fact_scope":"frozen_eligible_TEST_target_values_only_not_all_calendar_hours",
                "cause_of_values":"NOT_INFERRED","zero_or_negative_values_removed":False}
