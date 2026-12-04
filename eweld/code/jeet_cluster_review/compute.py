"""Train-only EWELD clustering comparison using the unmodified Stage06E core.

This module never loads forecast values, fits forecasting models, selects a
partition for downstream experiments, changes customer membership, or accesses
CUDA. The three diagnostic seeds and the fixed seed-42 representative are an
explicit external-study adaptation of the original five-seed ARI-medoid rule.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time
import traceback
from typing import Any, Callable
import uuid
import warnings

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, pairwise_distances, silhouette_score
from sklearn.neighbors import kneighbors_graph

from vendor.jeet_stage06e import k5_partition_bank as source_core
from jeet_portable.common import retry_io

SOURCE_CORE_SHA256 = "408a1572ade3a3909f169e8b08e6959ca429f2ce14b5b4d6e0dc9925ce3b2987"
SOURCE_CONFIG_SHA256 = "c9fb13fb67c9a69d49082b96a32b1e50a326db8c81778ef23ab857556a2c5479"
METHODS = ("spectral_nn", "z_kmeans", "kmedoids_correlation")
SEEDS = (42, 123, 777)
REPRESENTATIVE_SEED = 42


def _finite(value: Any) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return _finite(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _atomic_file(path: Path, writer: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp_" + uuid.uuid4().hex + path.suffix)
    try:
        retry_io(lambda: writer(temp))
        retry_io(lambda: os.replace(temp, path))
    finally:
        if temp.exists():
            try:
                retry_io(temp.unlink)
            except OSError:
                warnings.warn(f"Temporary result retained after bounded I/O retries: {temp}")


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    frame = pd.DataFrame(rows, columns=columns) if columns is not None else pd.DataFrame(rows)
    _atomic_file(path, lambda p: frame.to_csv(p, index=False, encoding="utf-8-sig", float_format="%.17g"))


def _write_json(path: Path, value: Any) -> None:
    def write(p: Path) -> None:
        p.write_text(json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _atomic_file(path, write)


def _silhouette(x: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> tuple[float | None, str | None]:
    n_labels = len(np.unique(labels))
    if not 2 <= n_labels < len(labels):
        return None, "Silhouette requires 2 <= actual clusters < customers."
    try:
        value = float(silhouette_score(x, labels, metric=metric))
        if not math.isfinite(value):
            return None, "Silhouette is nonfinite; it is not replaced by a favorable score."
        return value, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _cluster_summary(x: np.ndarray, labels: np.ndarray, k: int, minimum: int, method: str) -> dict[str, Any]:
    counts = np.bincount(labels, minlength=k)
    actual = int(len(np.unique(labels)))
    p = counts.astype(np.float64) / len(labels)
    positive = p[p > 0]
    entropy = float(-(positive * np.log(positive)).sum() / math.log(k)) if k > 1 else 0.0
    raw_score, raw_error = _silhouette(x, labels)
    if method == "z_kmeans":
        aligned_score, aligned_error = _silhouette(source_core.row_z_normalize(x), labels)
        metric_name = "euclidean_row_z"
    elif method == "kmedoids_correlation":
        # Match original finalizer's raw correlation metric. Do not hide
        # undefined silhouette by substituting the repaired fitting distance.
        aligned_score, aligned_error = _silhouette(x, labels, metric="correlation")
        metric_name = "correlation_w168"
    else:
        aligned_score, aligned_error = raw_score, raw_error
        metric_name = "euclidean_w168"
    min_count = int(counts.min())
    max_count = int(counts.max())
    return {
        "customer_count": int(len(labels)),
        "requested_k": int(k),
        "actual_k": actual,
        "cluster_sizes": {str(i): int(counts[i]) for i in range(k)},
        "minimum_cluster_size": min_count,
        "maximum_cluster_size": max_count,
        "maximum_cluster_fraction": float(max_count / len(labels)),
        "max_min_size_ratio": float(max_count / min_count) if min_count > 0 else None,
        "cluster_size_cv": float(counts.std(ddof=0) / counts.mean()),
        "normalized_cluster_entropy": entropy,
        "minimum_required_customers": int(minimum),
        "minimum_size_passed": bool(actual == k and min_count >= minimum),
        "clusters_below_minimum": int((counts < minimum).sum()),
        "customers_in_clusters_below_minimum": int(counts[counts < minimum].sum()),
        "shortfall_to_required": int(max(0, minimum - min_count)),
        "minimum_size_exception_status": "NOT_REQUIRED" if actual == k and min_count >= minimum else "NOT_APPROVED",
        "borderline_18_or_19": bool(min_count in (18, 19)),
        "common_w168_euclidean_silhouette": raw_score,
        "method_aligned_silhouette": aligned_score,
        "method_aligned_metric": metric_name,
        "common_silhouette_error": raw_error,
        "method_aligned_silhouette_error": aligned_error,
        "partition_complete": bool(actual == k),
    }


def _flat_summary(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["cluster_sizes"] = json.dumps(row.get("cluster_sizes", {}), sort_keys=True)
    if "extras" in out:
        out["extras"] = json.dumps(_json_safe(out["extras"]), sort_keys=True)
    return out


def _geometry(x: np.ndarray, ids: list[str], original_config: dict[str, Any]) -> dict[str, Any]:
    row_std = x.std(axis=1, ddof=0)
    flat = row_std < 1e-12
    result: dict[str, Any] = {
        "matrix_shape": [int(x.shape[0]), int(x.shape[1])],
        "input_is_w168_mean_ratio": True,
        "source_feature_transform": "none; row-z transform is internal to z_kmeans only",
        "row_std_ddof": 0,
        "flat_row_threshold": 1e-12,
        "flat_or_near_flat_row_count": int(flat.sum()),
        "flat_or_near_flat_customer_ids": [ids[i] for i in np.flatnonzero(flat)],
        "minimum_row_std": float(row_std.min()),
        "distance_repair_policy": {"nan": 0.0, "positive_infinity": 2.0, "negative_infinity": 0.0},
        "distance_repair_policy_source": "unmodified original custom K-medoids implementation",
        "warnings": [],
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        distance = pairwise_distances(x, metric="correlation")
    nonfinite = ~np.isfinite(distance)
    result.update({
        "correlation_distance_total_entries": int(distance.size),
        "correlation_distance_nonfinite_entries": int(nonfinite.sum()),
        "correlation_distance_nonfinite_unordered_pairs": int(np.triu(nonfinite, 1).sum()),
        "correlation_distance_nan_entries": int(np.isnan(distance).sum()),
        "correlation_distance_positive_infinity_entries": int(np.isposinf(distance).sum()),
        "correlation_distance_negative_infinity_entries": int(np.isneginf(distance).sum()),
        "correlation_distance_affected_customer_ids": [ids[i] for i in np.flatnonzero(nonfinite.any(axis=1))],
    })
    result["warnings"].extend(f"{type(w.message).__name__}: {w.message}" for w in caught)
    if nonfinite.any():
        result["warnings"].append("Original K-medoids repairs nonfinite correlation distances. Affected rows/pairs remain visible for main review; no customers are removed.")
    neighbors = int(original_config["methods"]["spectral_nn"]["n_neighbors"])
    try:
        # Match the sklearn nearest-neighbor affinity construction used by
        # SpectralClustering, including self, then symmetrize the graph.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            graph = kneighbors_graph(x, n_neighbors=neighbors, mode="connectivity", include_self=True)
            graph = 0.5 * (graph + graph.T)
        n_components, component_labels = connected_components(graph, directed=False, return_labels=True)
        component_sizes = np.bincount(component_labels)
        result["spectral_graph"] = {
            "n_neighbors": neighbors,
            "include_self": True,
            "symmetrization": "0.5 * (connectivity + connectivity.T)",
            "component_count": int(n_components),
            "component_sizes": sorted(map(int, component_sizes), reverse=True),
            "connected": bool(n_components == 1),
            "customer_component_labels": {ids[i]: int(component_labels[i]) for i in range(len(ids))},
            "warnings": [f"{type(w.message).__name__}: {w.message}" for w in caught],
        }
        if n_components > 1:
            result["warnings"].append(f"Nearest-neighbor graph has {int(n_components)} connected components; retain the original NN=20 and review connectivity.")
    except Exception as exc:
        result["spectral_graph"] = {"n_neighbors": neighbors, "component_count": None, "connected": None, "error": f"{type(exc).__name__}: {exc}"}
    return result


def _plot_means(path: Path, x: np.ndarray, baseline: np.ndarray, primary: dict[str, np.ndarray]) -> None:
    panels: list[tuple[str, np.ndarray]] = [("Current K3 reference (unchanged labels)", baseline)]
    panels.extend((f"{method}, K5, fixed seed 42", labels) for method, labels in primary.items())
    fig, axes = plt.subplots(len(panels), 1, figsize=(13.2, 3.0 * len(panels)), squeeze=False)
    try:
        for axis, (title, labels) in zip(axes[:, 0], panels):
            for cluster in sorted(np.unique(labels), key=lambda value: str(value)):
                mask = labels == cluster
                axis.plot(np.arange(168), x[mask].mean(axis=0), linewidth=1.35, label=f"Cluster {cluster}: n={int(mask.sum())}")
            axis.set_title(title, fontsize=11)
            axis.set_ylabel("Mean-ratio W168")
            axis.set_xticks(np.arange(0, 168, 24), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
            axis.set_xlim(0, 167)
            axis.grid(axis="x", alpha=0.25)
            axis.legend(loc="upper right", fontsize=8, ncol=3)
        axes[-1, 0].set_xlabel("Hour of week; means are calculated in the original W168 input space")
        fig.suptitle("EWELD train-only cluster mean profiles\nCluster numbers identify groups only within each partition", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.965))
        _atomic_file(path, lambda p: fig.savefig(p, dpi=160, format="png"))
    finally:
        plt.close(fig)


def _plot_sizes(path: Path, primary_rows: list[dict[str, Any]], minimum: int) -> None:
    fig, axes = plt.subplots(1, max(1, len(primary_rows)), figsize=(4.6 * max(1, len(primary_rows)), 4.2), squeeze=False)
    try:
        for axis, row in zip(axes[0], primary_rows):
            sizes = row.get("cluster_sizes", {})
            labels = list(sizes)
            counts = [sizes[label] for label in labels]
            colors = ["#267b9e" if count >= minimum else "#b65046" for count in counts]
            bars = axis.bar(labels, counts, color=colors)
            axis.axhline(minimum, color="#b65046", linestyle="--", linewidth=1.2, label=f"Minimum {minimum}")
            axis.bar_label(bars, padding=2, fontsize=8)
            axis.set_title(str(row["method"]), fontsize=10)
            axis.set_xlabel("Cluster ID")
            axis.set_ylabel("Customers")
            axis.set_ylim(0, max([minimum] + counts) * 1.2)
            axis.legend(fontsize=8)
        fig.suptitle("Fixed seed 42, K5: customer counts for main review")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        _atomic_file(path, lambda p: fig.savefig(p, dpi=160, format="png"))
    finally:
        plt.close(fig)


def compare(inputs: dict[str, Any], config: dict[str, Any], outdir: Path, progress: Callable[[str], None]) -> dict[str, Any]:
    """Run all nine original-core fits and write review artifacts, not a lock.

    ``valid_all_primary`` means all three fixed-seed partitions completed with
    K5 and complete customer membership. It is independent of the minimum-size
    scientific gate; e.g. n=18 remains a failed size gate in a valid report.
    Every fit failure is recorded and the remaining fits are attempted.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    ids = [str(v) for v in inputs["ids"]]
    x = np.asarray(inputs["x"], dtype=np.float64)
    baseline = np.asarray(inputs["baseline_labels"])
    methods = list(config["methods"])
    seeds = list(map(int, config["seeds"]))
    k = int(config["k"])
    rep_seed = int(config["representative_seed"])
    minimum = int(config["minimum_cluster_customers"])
    if methods != list(METHODS) or seeds != list(SEEDS) or k != 5 or rep_seed != REPRESENTATIVE_SEED:
        raise ValueError("This comparison requires the declared three original methods, K5, seeds [42,123,777], and fixed representative seed 42.")
    if minimum != 20:
        raise ValueError("The main minimum customer criterion is fixed at 20; this tool does not relax it.")
    if x.ndim != 2 or x.shape != (len(ids), 168) or len(ids) <= k or not np.isfinite(x).all():
        raise ValueError("Inputs must be a finite customer-by-168 matrix with more than five customers.")
    if len(set(ids)) != len(ids) or baseline.shape != (len(ids),) or pd.isna(baseline).any():
        raise ValueError("Customer IDs must be unique and baseline labels must cover every customer.")
    core_path = Path(source_core.__file__).resolve()
    if hashlib.sha256(core_path.read_bytes()).hexdigest() != SOURCE_CORE_SHA256:
        raise ValueError("Original Stage06E source hash mismatch; no fit was started.")
    original_path = Path(config["original_config_path"])
    original_bytes = original_path.read_bytes()
    if hashlib.sha256(original_bytes).hexdigest() != SOURCE_CONFIG_SHA256:
        raise ValueError("Original Stage06E configuration hash mismatch; no fit was started.")
    original = json.loads(original_bytes)
    metadata = {
        "scope": "TRAIN_ONLY_CLUSTERING_REVIEW",
        "downstream_partition_selected": False,
        "cohort_modified": False,
        "forecast_model_training_performed": False,
        "test_forecasts_or_errors_used": False,
        "k": k,
        "minimum_cluster_customers": minimum,
        "seeds": seeds,
        "representative_seed": rep_seed,
        "representative_rule": "Fixed seed 42, not selected from size, silhouette, forecast errors, or diagnostic seeds.",
        "original_seed_rule": "Five seeds [42,123,777,2024,2025]; highest mean pairwise ARI, exact ties prefer smaller seed.",
        "seed_policy_differs_from_original": True,
        "diagnostic_seed_rule": "Seeds 123 and 777 diagnose membership stability; no automatic replacement of fixed seed 42.",
        "source_core_sha256": SOURCE_CORE_SHA256,
        "source_config_sha256": SOURCE_CONFIG_SHA256,
        "profile_plot_space": "Mean of the original W168 mean-ratio inputs within each cluster, without row-z or inverse scaling.",
    }
    progress("Computing shared W168 geometry diagnostics; no customers are reassigned or removed.")
    geometry = _geometry(x, ids, original)
    errors: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    primary_rows: list[dict[str, Any]] = []
    membership_rows: list[dict[str, Any]] = []
    centroid_rows: list[dict[str, Any]] = []
    cluster_rows: list[dict[str, Any]] = []
    warning_rows: list[dict[str, Any]] = []
    assignments: dict[tuple[str, int], np.ndarray] = {}
    complete: dict[tuple[str, int], bool] = {}
    produced: list[str] = []

    for method in methods:
        for seed in seeds:
            partition_id = f"{method}_k{k:02d}"
            progress(f"CLUSTER FIT {partition_id} seed={seed} ({'fixed representative' if seed == rep_seed else 'diagnostic only'})")
            row: dict[str, Any] = {"partition_id": partition_id, "method": method, "seed": seed, "fixed_representative": seed == rep_seed, "status": "FAILED", "partition_complete": False}
            start = time.perf_counter()
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = source_core.fit_method(method=method, k=k, seed=seed, x=x, cfg=original)
                for warning in caught:
                    warning_rows.append({"partition_id": partition_id, "seed": seed, "category": type(warning.message).__name__, "message": str(warning.message)})
                raw_labels = np.asarray(result["labels"])
                if raw_labels.shape != (len(ids),) or not np.isfinite(raw_labels).all() or not np.equal(raw_labels, np.floor(raw_labels)).all():
                    raise ValueError("Original core returned invalid or incomplete labels.")
                labels = raw_labels.astype(np.int64)
                if (labels < 0).any() or (labels >= k).any():
                    raise ValueError("Original core returned cluster IDs outside the canonical range 0..4.")
                assignments[(method, seed)] = labels.copy()
                summary = _cluster_summary(x, labels, k, minimum, method)
                row.update(summary)
                row.update({"status": "COMPLETE" if summary["partition_complete"] else "INVALID_ACTUAL_K", "fit_seconds": float(result["fit_seconds"]), "extras": _json_safe(result.get("extras", {}))})
                complete[(method, seed)] = bool(summary["partition_complete"])
                if not summary["partition_complete"]:
                    errors.append({"stage": "fit", "method": method, "seed": seed, "exception_type": "ActualClusterCountMismatch", "message": f"Requested K5, obtained {summary['actual_k']}. The original labels are preserved and not repaired."})
                confidence = np.asarray(result["confidence"], dtype=float)
                membership_rows.extend({"partition_id": partition_id, "method": method, "seed": seed, "fixed_representative": seed == rep_seed, "customer_id": uid, "cluster_id": int(label), "euclidean_centroid_margin_confidence": _finite(conf)} for uid, label, conf in zip(ids, labels, confidence))
                for cluster in range(k):
                    mask = labels == cluster
                    count = int(mask.sum())
                    cluster_rows.append({"partition_id": partition_id, "method": method, "seed": seed, "fixed_representative": seed == rep_seed, "cluster_id": cluster, "customer_count": count, "customer_fraction": float(count / len(ids)), "minimum_size_passed": count >= minimum, "borderline_18_or_19": count in (18, 19)})
                    center = x[mask].mean(axis=0) if count else None
                    centroid = {"partition_id": partition_id, "method": method, "seed": seed, "fixed_representative": seed == rep_seed, "cluster_id": cluster, "customer_count": count}
                    centroid.update({f"h{h:03d}": float(center[h]) if center is not None else None for h in range(168)})
                    centroid_rows.append(centroid)
                progress(f"CLUSTER COMPLETE {partition_id} seed={seed} sizes={list(summary['cluster_sizes'].values())} minimum20={summary['minimum_size_passed']}")
            except Exception as exc:
                complete[(method, seed)] = False
                row.update({"status": "FAILED", "fit_seconds": float(time.perf_counter() - start), "error": f"{type(exc).__name__}: {exc}"})
                errors.append({"stage": "fit", "method": method, "seed": seed, "exception_type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
                progress(f"CLUSTER FAILED {partition_id} seed={seed}: {type(exc).__name__}: {exc}; remaining fits will continue.")
            seed_rows.append(row)
            if seed == rep_seed:
                primary_rows.append(dict(row))

    primary = {method: assignments[(method, rep_seed)] for method in methods if (method, rep_seed) in assignments}
    customer_rows = []
    for i, uid in enumerate(ids):
        record = {"customer_id": uid, "baseline_k3_cluster": _json_safe(baseline[i])}
        record.update({f"{method}_k05": int(primary[method][i]) if method in primary else None for method in methods})
        customer_rows.append(record)

    stability_rows: list[dict[str, Any]] = []
    seed_pair_rows: list[dict[str, Any]] = []
    for method in methods:
        available = {seed: assignments[(method, seed)] for seed in seeds if (method, seed) in assignments}
        aris = []
        for seed_a, seed_b in itertools.combinations(sorted(available), 2):
            ari = float(adjusted_rand_score(available[seed_a], available[seed_b]))
            aris.append(ari)
            seed_pair_rows.append({"partition_id": f"{method}_k05", "method": method, "seed_a": seed_a, "seed_b": seed_b, "ari": ari, "nmi": float(normalized_mutual_info_score(available[seed_a], available[seed_b]))})
        stability_rows.append({"partition_id": f"{method}_k05", "method": method, "planned_seeds": len(seeds), "available_seeds": len(available), "complete_k5_seeds": sum(bool(complete.get((method, s), False)) for s in seeds), "pair_count": len(aris), "mean_seed_ari": float(np.mean(aris)) if aris else None, "minimum_seed_ari": float(np.min(aris)) if aris else None, "fixed_representative_seed": rep_seed, "automatic_seed_selection": False})

    pairwise_rows: list[dict[str, Any]] = []
    crosstab_rows: list[dict[str, Any]] = []
    named = {"current_k3_reference": baseline}
    named.update({f"{method}_k05": labels for method, labels in primary.items()})
    for (name_a, labels_a), (name_b, labels_b) in itertools.combinations(named.items(), 2):
        pairwise_rows.append({"partition_a": name_a, "partition_b": name_b, "customer_count": len(ids), "ari": float(adjusted_rand_score(labels_a, labels_b)), "nmi": float(normalized_mutual_info_score(labels_a, labels_b)), "contains_k3_reference": "current_k3_reference" in (name_a, name_b)})
        for label_a in sorted(np.unique(labels_a), key=lambda value: str(value)):
            for label_b in sorted(np.unique(labels_b), key=lambda value: str(value)):
                n = int(((labels_a == label_a) & (labels_b == label_b)).sum())
                crosstab_rows.append({"partition_a": name_a, "partition_b": name_b, "cluster_a": _json_safe(label_a), "cluster_b": _json_safe(label_b), "customer_count": n})

    prior_attempts = (inputs.get("baseline_summary") or {}).get("attempts", [])
    previous_k5 = next((a for a in prior_attempts if int(a.get("k", -1)) == 5), None)
    prior_sizes = None
    if previous_k5 is not None and isinstance(previous_k5.get("cluster_sizes"), dict):
        prior_sizes = sorted(int(n) for n in previous_k5["cluster_sizes"].values())
    spectral_primary = next((r for r in primary_rows if r["method"] == "spectral_nn"), None)
    current_sizes = sorted(spectral_primary["cluster_sizes"].values()) if spectral_primary and "cluster_sizes" in spectral_primary else None
    previous_comparison = {
        "previous_k5_attempt": previous_k5,
        "previous_k5_cluster_size_multiset": prior_sizes,
        "current_spectral_seed42_cluster_size_multiset": current_sizes,
        "spectral_seed42_size_multiset_matches_previous_attempt": (prior_sizes == current_sizes) if prior_sizes is not None and current_sizes is not None else None,
        "comparison_limit": "Size multisets only: labels may be canonically renumbered. Matching sizes do not prove identical company memberships.",
    }
    geometry["previous_k5_comparison"] = previous_comparison

    tables = {
        "tables/primary_summary.csv": [_flat_summary(row) for row in primary_rows],
        "tables/all_seed_summary.csv": [_flat_summary(row) for row in seed_rows],
        "tables/customer_memberships_seed42.csv": customer_rows,
        "tables/memberships_all_seeds.csv": membership_rows,
        "tables/cluster_sizes_all_seeds.csv": cluster_rows,
        "tables/centroids_w168_all_seeds.csv": centroid_rows,
        "tables/seed_stability.csv": stability_rows,
        "tables/seed_pairwise_ari.csv": seed_pair_rows,
        "tables/primary_pairwise_comparison.csv": pairwise_rows,
        "tables/pairwise_crosstabs.csv": crosstab_rows,
        "diagnostics/fit_warnings.csv": warning_rows,
    }
    empty_columns = {
        "diagnostics/fit_warnings.csv": ["partition_id", "seed", "category", "message"],
        "tables/memberships_all_seeds.csv": ["partition_id", "method", "seed", "fixed_representative", "customer_id", "cluster_id", "euclidean_centroid_margin_confidence"],
        "tables/cluster_sizes_all_seeds.csv": ["partition_id", "method", "seed", "fixed_representative", "cluster_id", "customer_count", "customer_fraction", "minimum_size_passed", "borderline_18_or_19"],
        "tables/centroids_w168_all_seeds.csv": ["partition_id", "method", "seed", "fixed_representative", "cluster_id", "customer_count"] + [f"h{h:03d}" for h in range(168)],
        "tables/seed_pairwise_ari.csv": ["partition_id", "method", "seed_a", "seed_b", "ari", "nmi"],
        "tables/primary_pairwise_comparison.csv": ["partition_a", "partition_b", "customer_count", "ari", "nmi", "contains_k3_reference"],
        "tables/pairwise_crosstabs.csv": ["partition_a", "partition_b", "cluster_a", "cluster_b", "customer_count"],
    }
    progress("Writing all seed assignments, comparison tables, and original-space mean profiles.")
    for rel, rows in tables.items():
        _write_csv(outdir / rel, rows, empty_columns.get(rel) if not rows else None)
        produced.append(rel)
    for rel, value in (("diagnostics/geometry.json", geometry), ("diagnostics/fit_errors.json", errors), ("COMPARISON_POLICY.json", metadata)):
        _write_json(outdir / rel, value)
        produced.append(rel)
    _plot_means(outdir / "figures/w168_cluster_mean_profiles.png", x, baseline, primary)
    produced.append("figures/w168_cluster_mean_profiles.png")
    _plot_sizes(outdir / "figures/primary_cluster_sizes.png", primary_rows, minimum)
    produced.append("figures/primary_cluster_sizes.png")
    return _json_safe({
        "primary_rows": primary_rows,
        "seed_rows": seed_rows,
        "pairwise_rows": pairwise_rows,
        "stability_rows": stability_rows,
        "geometry_diagnostics": geometry,
        "valid_all_primary": all(complete.get((method, rep_seed), False) for method in methods),
        "valid_all_seeds": all(complete.get((method, seed), False) for method in methods for seed in seeds),
        "all_primary_meet_minimum_size": all(row.get("minimum_size_passed", False) for row in primary_rows),
        "errors": errors,
        "fit_warning_count": len(warning_rows),
        "produced_files": produced,
        "policy": metadata,
        "previous_k5_attempt": previous_k5,
        "spectral_seed42_size_multiset_matches_previous_attempt": previous_comparison["spectral_seed42_size_multiset_matches_previous_attempt"],
    })
