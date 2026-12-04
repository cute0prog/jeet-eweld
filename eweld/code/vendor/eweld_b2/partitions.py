"""Training-only spectral partitions and small-panel stability diagnostics."""
from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .preparation import atomic_csv, atomic_json, fingerprint, sha256_file, uid_key, _prep_dir

DEFAULT_PARTITION_PROTOCOL = {
    "feature_space": "training_mean_ratio_W168_direct_no_row_z",
    "candidate_k_order": [5, 3, 2],
    "minimum_cluster_customers": 20,
    "n_neighbors": 20,
    "n_init": 20,
    "assign_labels": "kmeans",
    "affinity": "nearest_neighbors",
    "random_state": 42,
    "seed_diagnostic_repeats": [123, 777],
    "subsample_fraction": 0.8,
    "subsample_size_rounding": "floor",
    "subsample_seeds": [42, 123, 777, 2024, 2025],
    "subsample_generator": "numpy_default_rng_PCG64",
    "stability_used_for_selection": False,
    "minimum_common_overlap_for_pairwise_diagnostic": 2,
    "silhouette_metric": "euclidean",
    "label_canonicalization": "ascending_minimum_numeric_customer_id",
    "original_stage06_size_gates_passed": False,
}


def partition_protocol(protocol: Mapping[str, Any] | None = None) -> dict:
    updates = protocol.get("clustering", {}) if protocol and "clustering" in protocol else (protocol or {})
    result = dict(DEFAULT_PARTITION_PROTOCOL)
    unknown = set(updates) - set(result)
    if unknown:
        raise ValueError(f"Unknown clustering protocol keys: {sorted(unknown)}")
    result.update(updates)
    if result["candidate_k_order"] != [5, 3, 2] or result["minimum_cluster_customers"] != 20:
        raise ValueError("B2 structure rule is K5 -> K3 -> K2, each customer count >=20.")
    for key in ("n_neighbors", "n_init", "assign_labels", "affinity", "random_state", "feature_space"):
        if result[key] != DEFAULT_PARTITION_PROTOCOL[key]:
            raise ValueError(f"B2 fixed clustering parameter changed: {key}")
    if result["stability_used_for_selection"]:
        raise ValueError("Stability is diagnostic only and cannot alter the structural selection.")
    return result


def canonical_labels(labels: np.ndarray, ids: list[str]) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    order = sorted(np.unique(labels), key=lambda label: min(uid_key(ids[i]) for i in np.flatnonzero(labels == label)))
    mapping = {int(old): new for new, old in enumerate(order)}
    return np.array([mapping[int(value)] for value in labels], dtype=np.int64)


def _fit(x: np.ndarray, ids: list[str], k: int, seed: int, cfg: dict) -> tuple[np.ndarray, dict]:
    if len(x) < int(cfg["n_neighbors"]) or len(x) < k:
        raise ValueError("Insufficient customers for the declared neighbor count or K; no silent neighbor reduction.")
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = SpectralClustering(
            n_clusters=int(k), affinity=cfg["affinity"],
            n_neighbors=int(cfg["n_neighbors"]), n_init=int(cfg["n_init"]),
            assign_labels=cfg["assign_labels"], random_state=int(seed),
        )
        labels = canonical_labels(model.fit_predict(x), ids)
    sizes = {str(label): int((labels == label).sum()) for label in sorted(np.unique(labels))}
    graph = model.affinity_matrix_
    n_components, component_labels = connected_components(graph, directed=False, return_labels=True)
    components = {str(component): int((component_labels == component).sum()) for component in range(n_components)}
    silhouette = float(silhouette_score(x, labels, metric="euclidean")) if 1 < len(sizes) < len(x) else None
    return labels, {
        "k": int(k), "random_state": int(seed),
        "cluster_sizes": sizes,
        "minimum_cluster_size": min(sizes.values()),
        "maximum_cluster_size": max(sizes.values()),
        "maximum_cluster_fraction": max(sizes.values()) / len(x),
        "max_to_min_cluster_size_ratio": max(sizes.values()) / min(sizes.values()),
        "min_size_passed": bool(min(sizes.values()) >= cfg["minimum_cluster_customers"]),
        "euclidean_W168_silhouette": silhouette,
        "graph_component_count": int(n_components),
        "graph_component_sizes": components,
        "graph_is_connected": bool(n_components == 1),
        "warnings": [str(w.message) for w in caught],
        "wall_seconds": time.perf_counter() - start,
    }


def prepare_partitions(prepare_dir: str | Path, protocol: Mapping[str, Any] | None = None, progress=None) -> dict:
    """Fit a common training-only structure. Never consumes 2020/2021 values."""
    started = time.perf_counter()
    prep = _prep_dir(prepare_dir)
    prepared = json.loads((prep / "preparation_summary.json").read_text(encoding="utf-8"))
    if prepared.get("status") != "COMPLETE":
        raise RuntimeError("Data preparation must complete before training-only clustering.")
    cfg = partition_protocol(protocol)
    feature_path = prep / "W168.csv"
    frame = pd.read_csv(feature_path, dtype={"unique_id": str})
    ids = frame["unique_id"].tolist()
    if len(ids) != len(set(ids)) or ids != sorted(ids, key=uid_key):
        raise ValueError("W168 customer order/uniqueness is invalid.")
    if ids != prepared["cohort_ids"]:
        raise ValueError("W168 customers differ from the pretest cohort.")
    expected = ["unique_id"] + [f"w{i:03d}" for i in range(168)]
    if frame.columns.tolist() != expected:
        raise ValueError("W168 schema mismatch.")
    x = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all() or not np.allclose(x.mean(axis=1), 1.0, atol=1e-9, rtol=1e-9):
        raise ValueError("Invalid mean-ratio W168 features.")
    runtime = {"numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}
    identity = {
        "preparation_fingerprint": prepared["preparation_fingerprint"],
        "cohort_fingerprint": prepared["cohort_fingerprint"],
        "W168_csv_sha256": sha256_file(feature_path),
        "clustering_protocol": cfg,
        "implementation_sha256": sha256_file(__file__),
        "runtime": runtime,
    }
    partition_fp = fingerprint(identity)
    folder = prep / "partition"
    summary_path = folder / "partition_summary.json"
    if summary_path.exists():
        old = json.loads(summary_path.read_text(encoding="utf-8"))
        if old.get("partition_fingerprint") != partition_fp:
            raise RuntimeError("A different clustering/code/environment identity occupies this run. Use a new output run.")
        artifacts = old.get("artifacts_sha256", {})
        if old.get("status") in ("READY", "STRUCTURE_BLOCKED") and all((folder / name).is_file() and sha256_file(folder / name) == sha for name, sha in artifacts.items()):
            checked = verify_partition(prep, protocol)
            return {**checked, "reused_complete_partition": True, "current_call_seconds": time.perf_counter() - started}
    folder.mkdir(parents=True, exist_ok=True)
    attempts = []
    chosen = None
    labels = None
    for k in cfg["candidate_k_order"]:
        try:
            candidate_labels, result = _fit(x, ids, k, cfg["random_state"], cfg)
            attempts.append(result)
            if progress:
                progress({"stage": "partition_candidate", **result})
            if result["min_size_passed"]:
                chosen, labels = result, candidate_labels
                break
        except ValueError as exc:
            attempts.append({"k": int(k), "min_size_passed": False, "error": str(exc)})
    summary = {
        "status": "READY" if chosen is not None else "STRUCTURE_BLOCKED",
        **identity, "partition_fingerprint": partition_fp,
        "selected_k": chosen["k"] if chosen else None,
        "min_size_passed": bool(chosen),
        "cluster_sizes": chosen["cluster_sizes"] if chosen else {},
        "assignments": {uid: int(label) for uid, label in zip(ids, labels)} if labels is not None else {},
        "attempts": attempts, "selected_structure": chosen,
        "original_stage06_size_gates_passed": False,
        "uses_2020_or_2021_load_values": False,
        "common_to_final_neural_seeds": [42, 123, 777],
        "runtime": runtime,
        "reused_complete_partition": False,
    }
    artifacts = {}
    if chosen is not None:
        membership = [{"unique_id": uid, "cluster_label": int(label), "pretest_cohort_size": len(ids)} for uid, label in zip(ids, labels)]
        atomic_csv(folder / "membership.csv", membership, ["unique_id", "cluster_label", "pretest_cohort_size"])
        artifacts["membership.csv"] = sha256_file(folder / "membership.csv")
        seed_results = []
        for seed in cfg["seed_diagnostic_repeats"]:
            repeated, detail = _fit(x, ids, chosen["k"], seed, cfg)
            seed_results.append({"seed": seed, "common_customers": len(ids), "ari_against_seed42": float(adjusted_rand_score(labels, repeated)), **detail})
            if progress:
                progress({"stage": "partition_seed_diagnostic", "seed": seed, "ari": seed_results[-1]["ari_against_seed42"]})
        subset_results = []
        subset_assignments = []
        subset_size = int(math.floor(float(cfg["subsample_fraction"]) * len(ids)))
        for seed in cfg["subsample_seeds"]:
            take = np.sort(np.random.default_rng(int(seed)).choice(len(ids), size=subset_size, replace=False))
            subset_ids = [ids[i] for i in take]
            try:
                subset_labels, detail = _fit(x[take], subset_ids, chosen["k"], seed, cfg)
                assignment = {uid: int(label) for uid, label in zip(subset_ids, subset_labels)}
                subset_assignments.append((seed, assignment))
                subset_results.append({
                    "seed": seed, "subsample_size": subset_size, "common_with_base": subset_size,
                    "ari_against_full_data_partition": float(adjusted_rand_score(labels[take], subset_labels)),
                    "diagnostic_min_size_only_not_gate": detail["min_size_passed"], **detail,
                })
            except ValueError as exc:
                subset_results.append({"seed": seed, "subsample_size": subset_size, "error": str(exc)})
        pairwise = []
        for i, (seed_a, assignment_a) in enumerate(subset_assignments):
            for seed_b, assignment_b in subset_assignments[i + 1:]:
                common = sorted(set(assignment_a) & set(assignment_b), key=uid_key)
                enough = len(common) >= int(cfg["minimum_common_overlap_for_pairwise_diagnostic"])
                ari = float(adjusted_rand_score([assignment_a[uid] for uid in common], [assignment_b[uid] for uid in common])) if enough else None
                pairwise.append({"seed_a": seed_a, "seed_b": seed_b, "common_customers": len(common), "ari_common_customers": ari})
        finite_pairwise = [r["ari_common_customers"] for r in pairwise if r["ari_common_customers"] is not None]
        summary["diagnostics"] = {
            "definitions": {
                "seed": "ARI(full training W168 labels seed42, full training W168 labels alternate seed)",
                "subsample_vs_base": "ARI on the selected 80%-floor customer subset, comparing base full-panel labels with a new fit on that subset",
                "subsample_pairwise": "ARI between two subset fits restricted to their customer-ID intersection",
                "subsampling_overlap_rule": "at least 2 common customers; overlap100 is not imposed",
                "selection_role": "descriptive only; does not change chosen K or membership",
            },
            "seed_repeats": seed_results,
            "subsample_repeats": subset_results,
            "subsample_pairwise": pairwise,
            "subsample_pairwise_ari_mean": float(np.mean(finite_pairwise)) if finite_pairwise else None,
            "subsample_pairwise_ari_min": float(np.min(finite_pairwise)) if finite_pairwise else None,
        }
        atomic_json(folder / "stability_diagnostics.json", summary["diagnostics"])
        artifacts["stability_diagnostics.json"] = sha256_file(folder / "stability_diagnostics.json")
    else:
        summary["diagnostics"] = {"status": "NOT_RUN_NO_ACCEPTABLE_STRUCTURE", "no_threshold_lowering": True}
    summary["partition_wall_seconds"] = time.perf_counter() - started
    summary["artifacts_sha256"] = artifacts
    summary["partition_result_fingerprint"] = _partition_result_digest(summary)
    atomic_json(summary_path, summary)
    return summary


def _partition_result_digest(summary: Mapping[str, Any]) -> str:
    fields = (
        "status", "partition_fingerprint", "selected_k", "min_size_passed",
        "cluster_sizes", "assignments", "attempts", "selected_structure",
        "diagnostics", "artifacts_sha256", "original_stage06_size_gates_passed",
        "uses_2020_or_2021_load_values", "common_to_final_neural_seeds",
    )
    return fingerprint({key: summary[key] for key in fields})


def verify_partition(prepare_dir: str | Path, protocol: Mapping[str, Any] | None = None) -> dict:
    """Read-only integrity check before model construction or checkpoint reuse."""
    from .preparation import load_cohort_ids, verify_preparation

    prep = _prep_dir(prepare_dir)
    prepared_manifest = verify_preparation(prep)
    prepared = json.loads((prep / "preparation_summary.json").read_text(encoding="utf-8"))
    folder = prep / "partition"
    path = folder / "partition_summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"Partition summary not found: {path}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    cfg = partition_protocol(protocol)
    if summary.get("clustering_protocol") != cfg:
        raise RuntimeError("Partition protocol differs from the requested B2 protocol.")
    runtime = {"numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}
    identity = {
        "preparation_fingerprint": prepared["preparation_fingerprint"],
        "cohort_fingerprint": prepared["cohort_fingerprint"],
        "W168_csv_sha256": sha256_file(prep / "W168.csv"),
        "clustering_protocol": cfg,
        "implementation_sha256": sha256_file(__file__),
        "runtime": runtime,
    }
    if any(summary.get(key) != value for key, value in identity.items()):
        raise RuntimeError("Partition source/data/cohort/code/environment identity no longer matches.")
    if fingerprint(identity) != summary.get("partition_fingerprint"):
        raise RuntimeError("Partition identity fingerprint mismatch.")
    if prepared_manifest["preparation_fingerprint"] != summary["preparation_fingerprint"]:
        raise RuntimeError("Partition points to a different verified preparation.")
    if summary.get("partition_result_fingerprint") != _partition_result_digest(summary):
        raise RuntimeError("Partition summary result fingerprint mismatch.")
    artifacts = summary.get("artifacts_sha256", {})
    if not all((folder / name).is_file() and sha256_file(folder / name) == digest for name, digest in artifacts.items()):
        raise RuntimeError("Partition membership/stability artifact missing or modified.")
    if summary.get("status") == "STRUCTURE_BLOCKED":
        if summary.get("selected_k") is not None or summary.get("assignments") or summary.get("min_size_passed"):
            raise RuntimeError("Blocked partition contains contradictory selected assignments.")
        if any(attempt.get("min_size_passed") for attempt in summary.get("attempts", [])):
            raise RuntimeError("Blocked partition contradicts an acceptable candidate.")
        return summary
    if summary.get("status") != "READY" or not summary.get("min_size_passed"):
        raise RuntimeError("No ready B2 partition.")
    if set(artifacts) != {"membership.csv", "stability_diagnostics.json"}:
        raise RuntimeError("Ready partition artifact manifest is incomplete.")
    membership = pd.read_csv(folder / "membership.csv", dtype={"unique_id": str})
    if membership.columns.tolist() != ["unique_id", "cluster_label", "pretest_cohort_size"]:
        raise RuntimeError("Partition membership schema mismatch.")
    ids = load_cohort_ids(prep)
    if membership["unique_id"].tolist() != ids or membership["unique_id"].duplicated().any():
        raise RuntimeError("Partition membership is not exactly the prospective cohort.")
    if not (membership["pretest_cohort_size"] == len(ids)).all():
        raise RuntimeError("Membership carries an incorrect prospective cohort size.")
    labels = membership["cluster_label"].to_numpy()
    if not np.isfinite(labels).all() or not np.equal(labels, labels.astype(int)).all():
        raise RuntimeError("Invalid partition label type.")
    labels = labels.astype(int)
    assignments = {uid: int(label) for uid, label in zip(ids, labels)}
    sizes = {str(label): int((labels == label).sum()) for label in sorted(np.unique(labels))}
    k = summary["selected_k"]
    if k not in cfg["candidate_k_order"] or sorted(np.unique(labels).tolist()) != list(range(k)):
        raise RuntimeError("Selected K and canonical labels are inconsistent.")
    if assignments != summary["assignments"] or sizes != summary["cluster_sizes"]:
        raise RuntimeError("Partition JSON assignments/sizes differ from membership CSV.")
    if not np.array_equal(labels, canonical_labels(labels, ids)):
        raise RuntimeError("Partition labels do not follow the declared canonicalization.")
    if min(sizes.values()) < cfg["minimum_cluster_customers"]:
        raise RuntimeError("Selected partition violates the external minimum size20.")
    chosen_attempts = [attempt for attempt in summary["attempts"] if attempt.get("min_size_passed")]
    if not chosen_attempts or chosen_attempts[0]["k"] != k:
        raise RuntimeError("Selected K is not the first acceptable candidate.")
    attempted_k = [attempt["k"] for attempt in summary["attempts"]]
    if attempted_k != cfg["candidate_k_order"][: cfg["candidate_k_order"].index(k) + 1]:
        raise RuntimeError("Candidate order differs from K5 -> K3 -> K2.")
    if summary["selected_structure"]["cluster_sizes"] != sizes:
        raise RuntimeError("Selected structure diagnostics do not match membership.")
    saved_diagnostics = json.loads((folder / "stability_diagnostics.json").read_text(encoding="utf-8"))
    if saved_diagnostics != summary["diagnostics"]:
        raise RuntimeError("Stability diagnostics differ between file and summary.")
    return summary


