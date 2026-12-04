from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_json(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path: Path | str, payload: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
    tmp.replace(target)


def atomic_csv(path: Path | str, frame: pd.DataFrame) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(target)


def atomic_parquet(path: Path | str, frame: pd.DataFrame) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    frame.to_parquet(tmp, index=False)
    tmp.replace(target)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def normalize_company_code(series: pd.Series) -> pd.Series:
    out = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    bad = out.isna() | out.eq("") | out.str.lower().isin({"nan", "none", "<na>"})
    if bad.any():
        raise ValueError(f"company_code contains {int(bad.sum())} invalid values")
    return out


def success_path(cfg: dict[str, Any], stage: str) -> Path:
    return Path(cfg["audit_root"]) / "_success" / f"stage_{stage}.json"


def should_skip(cfg: dict[str, Any], stage: str, outputs: Iterable[Path | str]) -> bool:
    return bool(cfg.get("resume", True)) and success_path(cfg, stage).exists() and all(Path(x).exists() for x in outputs)


def mark_success(
    cfg: dict[str, Any],
    stage: str,
    outputs: Iterable[Path | str],
    extra: dict[str, Any] | None = None,
) -> None:
    rows = []
    for item in outputs:
        p = Path(item)
        rows.append({
            "path": str(p),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() and p.is_file() else None,
            "sha256": sha256_file(p) if p.exists() and p.is_file() else None,
        })
    payload = {"status": "success", "stage": stage, "created_at": now_text(), "outputs": rows}
    if extra:
        payload.update(extra)
    atomic_json(success_path(cfg, stage), payload)


def load_config(
    path: Path | str,
    no_resume: bool = False,
    include_kshape: bool = False,
    include_softdtw: bool = False,
    no_k6: bool = False,
) -> dict[str, Any]:
    cfg = read_json(path)
    if no_resume:
        cfg["resume"] = False
    if include_kshape:
        cfg["methods"]["kshape"]["enabled"] = True
    if include_softdtw:
        cfg["methods"]["softdtw"]["enabled"] = True
    if no_k6:
        cfg["run_k6_sensitivity"] = False
    return cfg


def verify_inputs(cfg: dict[str, Any]) -> dict[str, Any]:
    a06b_path = Path(cfg["stage06b_approval"])
    a06c_path = Path(cfg["stage06c_approval"])
    p06d_path = Path(cfg["stage06d_proposal"])
    for label, path in (
        ("Stage 06B approval", a06b_path),
        ("Stage 06C approval", a06c_path),
        ("Stage 06D proposal", p06d_path),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} missing: {path}")

    a06b = read_json(a06b_path)
    a06c = read_json(a06c_path)
    p06d = read_json(p06d_path)
    if a06b.get("status") != "approved":
        raise RuntimeError("Stage 06B is not approved")
    if a06c.get("status") != "approved":
        raise RuntimeError("Stage 06C is not approved")
    if p06d.get("stage") != "06D":
        raise RuntimeError("Stage 06D proposal contract mismatch")

    checks = {
        "profile_year": int(a06c.get("profile_year", -1)) == int(cfg["expected_profile_year"]),
        "profile_kind": str(a06c.get("profile_kind")) == str(cfg["expected_profile_kind"]),
        "profile_dimension": int(a06c.get("profile_dimension", -1)) == int(cfg["expected_profile_dimension"]),
        "population_count": int(a06c.get("profile_ready_count", -1)) == int(cfg["expected_population_count"]),
        "excluded_count": int(a06c.get("excluded_count", -1)) == 0,
        "2024_unused": not bool(a06c.get("2024_values_used")),
        "2025_unused": not bool(a06c.get("2025_values_used")),
        "2025_errors_unused": not bool(a06c.get("2025_forecast_errors_used")),
        "06d_not_final_locked": not bool(p06d.get("final_clustering_locked")),
        "06d_2024_unused": not bool(p06d.get("2024_values_used")),
        "06d_2025_unused": not bool(p06d.get("2025_values_used")),
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError("Input contract failed: " + ", ".join(failed))

    matrix_path = Path(a06c["clustering_matrix_path"])
    catalog_path = Path(a06c["feature_catalog_path"])
    membership_path = Path(a06b["locked_membership_path"])
    for label, path in (
        ("W168 matrix", matrix_path),
        ("feature catalog", catalog_path),
        ("locked membership", membership_path),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} missing: {path}")

    if sha256_file(matrix_path).lower() != str(a06c["clustering_matrix_sha256"]).lower():
        raise RuntimeError("W168 matrix SHA-256 mismatch")
    if sha256_file(catalog_path).lower() != str(a06c["feature_catalog_sha256"]).lower():
        raise RuntimeError("feature catalog SHA-256 mismatch")
    if sha256_file(membership_path).lower() != str(a06b["locked_membership_sha256"]).lower():
        raise RuntimeError("locked membership SHA-256 mismatch")

    return {
        "stage06b": a06b,
        "stage06c": a06c,
        "stage06d": p06d,
        "matrix_path": matrix_path,
        "catalog_path": catalog_path,
        "membership_path": membership_path,
    }


def feature_columns(frame: pd.DataFrame, cfg: dict[str, Any]) -> list[str]:
    cols = sorted(c for c in frame.columns if str(c).startswith(str(cfg["feature_prefix"])))
    if len(cols) != int(cfg["expected_profile_dimension"]):
        raise ValueError(f"Expected {cfg['expected_profile_dimension']} features, found {len(cols)}")
    return cols


def load_data(cfg: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray, list[str], np.ndarray, dict[str, Any]]:
    verified = verify_inputs(cfg)
    frame = pd.read_parquet(verified["matrix_path"])
    if "company_code" not in frame.columns:
        raise ValueError("W168 matrix has no company_code")
    frame = frame.copy()
    frame["company_code"] = normalize_company_code(frame["company_code"])
    if frame["company_code"].duplicated().any():
        raise ValueError("W168 matrix contains duplicate company_code")
    features = feature_columns(frame, cfg)
    x = frame[features].to_numpy(dtype=np.float64, copy=True)
    expected_shape = (int(cfg["expected_population_count"]), int(cfg["expected_profile_dimension"]))
    if x.shape != expected_shape:
        raise ValueError(f"Unexpected matrix shape {x.shape}; expected {expected_shape}")
    if not np.isfinite(x).all():
        raise ValueError("W168 matrix contains non-finite values")

    membership = pd.read_parquet(verified["membership_path"])
    if "company_code" not in membership.columns:
        raise ValueError("locked membership has no company_code")
    membership = membership.copy()
    membership["company_code"] = normalize_company_code(membership["company_code"])
    group_col = (
        "locked_primary_forecast_population"
        if "locked_primary_forecast_population" in membership.columns
        else "prospective_history_valid"
    )
    if group_col not in membership.columns:
        raise ValueError("primary forecast population flag not found")
    flag = membership[group_col]
    if not pd.api.types.is_bool_dtype(flag):
        flag = flag.astype("string").str.strip().str.lower().isin({"true", "1", "yes", "y"})
    forecast_ids = membership.loc[flag, "company_code"].astype(str)
    if forecast_ids.nunique() != int(cfg["expected_forecast_group_count"]):
        raise ValueError(
            f"Expected {cfg['expected_forecast_group_count']} forecast companies, "
            f"found {forecast_ids.nunique()}"
        )
    matrix_ids = set(frame["company_code"].astype(str))
    missing = sorted(set(forecast_ids) - matrix_ids)
    if missing:
        raise RuntimeError(
            f"{len(missing)} primary forecast companies have no locked W168 profile; "
            f"examples={missing[:20]}"
        )
    forecast_mask = frame["company_code"].isin(set(forecast_ids)).to_numpy(bool)
    return frame[["company_code", *features]], x, features, forecast_mask, verified


def row_z_normalize(x: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return (x - mean) / np.where(std < 1e-12, 1.0, std)


def pc1_vector(x: np.ndarray) -> np.ndarray:
    return PCA(n_components=1, random_state=0).fit(x).components_[0]


def canonicalize_labels(labels: np.ndarray, x: np.ndarray, vector: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    labels = np.asarray(labels, dtype=int)
    records = []
    for old in np.unique(labels):
        mask = labels == old
        center = x[mask].mean(axis=0)
        records.append({
            "old_label": int(old),
            "size": int(mask.sum()),
            "score": float(center @ vector),
        })
    records.sort(key=lambda r: (r["score"], -r["size"], r["old_label"]))
    mapping = {row["old_label"]: new for new, row in enumerate(records)}
    out = np.asarray([mapping[int(v)] for v in labels], dtype=int)
    return out, pd.DataFrame([
        {
            "old_label": row["old_label"],
            "cluster_id": mapping[row["old_label"]],
            "size": row["size"],
            "pc1_centroid_score": row["score"],
        }
        for row in records
    ])


def centroid_margin_confidence(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    unique = np.unique(labels)
    centers = np.vstack([x[labels == c].mean(axis=0) for c in unique])
    d = cdist(x, centers, metric="euclidean")
    ordered = np.sort(d, axis=1)
    if ordered.shape[1] < 2:
        return np.ones(len(x))
    return np.clip((ordered[:, 1] - ordered[:, 0]) / (ordered[:, 1] + 1e-12), 0.0, 1.0)


def cluster_summary(x: np.ndarray, labels: np.ndarray, forecast_mask: np.ndarray) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=int)
    counts = pd.Series(labels).value_counts().sort_index()
    fcounts = pd.Series(labels[forecast_mask]).value_counts().reindex(counts.index, fill_value=0)
    p = counts.to_numpy(float) / counts.sum()
    entropy = float(-(p * np.log(np.clip(p, 1e-15, None))).sum() / np.log(len(p))) if len(p) > 1 else 0.0
    return {
        "actual_k": int(len(counts)),
        "silhouette": float(silhouette_score(x, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(x, labels)),
        "davies_bouldin": float(davies_bouldin_score(x, labels)),
        "minimum_cluster_size": int(counts.min()),
        "maximum_cluster_size": int(counts.max()),
        "minimum_cluster_fraction": float(counts.min() / counts.sum()),
        "maximum_cluster_fraction": float(counts.max() / counts.sum()),
        "normalized_cluster_entropy": entropy,
        "singleton_cluster_count": int((counts == 1).sum()),
        "minimum_forecast_cluster_size": int(fcounts.min()),
        "maximum_forecast_cluster_size": int(fcounts.max()),
        "maximum_forecast_cluster_fraction": float(fcounts.max() / max(1, fcounts.sum())),
    }


def _kmeans2(x: np.ndarray, seed: int, n_init: int, max_iter: int) -> tuple[np.ndarray, float]:
    model = KMeans(
        n_clusters=2,
        random_state=seed,
        n_init=n_init,
        max_iter=max_iter,
        algorithm="lloyd",
    )
    labels = model.fit_predict(x)
    return labels, float(model.inertia_)


def refined_bisect(
    x: np.ndarray,
    target_k: int,
    seed: int,
    split_rule: str,
    n_init: int,
    max_iter: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    labels = np.zeros(len(x), dtype=int)
    history = []
    next_label = 1
    while len(np.unique(labels)) < target_k:
        candidates = []
        for cluster in np.unique(labels):
            idx = np.flatnonzero(labels == cluster)
            if len(idx) < 2:
                continue
            center = x[idx].mean(axis=0)
            sse = float(((x[idx] - center) ** 2).sum())
            candidates.append((int(cluster), len(idx), sse))
        if not candidates:
            raise RuntimeError("No splittable cluster remains before reaching target K")
        if split_rule == "largest_size":
            chosen, _, _ = max(candidates, key=lambda t: (t[1], t[2], -t[0]))
        elif split_rule == "largest_sse":
            chosen, _, _ = max(candidates, key=lambda t: (t[2], t[1], -t[0]))
        else:
            raise ValueError(f"Unknown split rule: {split_rule}")
        idx = np.flatnonzero(labels == chosen)
        split_labels, local_inertia = _kmeans2(
            x[idx],
            seed=seed + 1009 * len(history),
            n_init=n_init,
            max_iter=max_iter,
        )
        size0 = int((split_labels == 0).sum())
        size1 = int((split_labels == 1).sum())
        if size0 == 0 or size1 == 0:
            raise RuntimeError("Bisecting split produced an empty child")
        labels[idx[split_labels == 1]] = next_label
        history.append({
            "step": len(history) + 1,
            "parent_label": int(chosen),
            "child_new_label": int(next_label),
            "parent_size": int(len(idx)),
            "child0_size": size0,
            "child1_size": size1,
            "local_inertia": local_inertia,
            "split_rule": split_rule,
        })
        next_label += 1
    return labels, {"split_history": history}


def _kmedoids_plus_plus(distance: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = distance.shape[0]
    medoids = [int(rng.integers(0, n))]
    while len(medoids) < k:
        nearest = distance[:, medoids].min(axis=1)
        nearest[medoids] = 0.0
        weights = nearest ** 2
        total = weights.sum()
        if total <= 0:
            candidates = [i for i in range(n) if i not in medoids]
            medoids.append(int(rng.choice(candidates)))
        else:
            medoids.append(int(rng.choice(n, p=weights / total)))
        medoids = list(dict.fromkeys(medoids))
    return np.asarray(medoids, dtype=int)


def kmedoids_alternate(
    x: np.ndarray,
    k: int,
    seed: int,
    n_init: int,
    max_iter: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    distance = pairwise_distances(x, metric="correlation")
    distance = np.nan_to_num(distance, nan=0.0, posinf=2.0, neginf=0.0)
    best = None
    for init in range(n_init):
        rng = np.random.default_rng(seed + init * 7919)
        medoids = _kmedoids_plus_plus(distance, k, rng)
        for iteration in range(max_iter):
            labels = np.argmin(distance[:, medoids], axis=1)
            new_medoids = medoids.copy()
            for cluster in range(k):
                members = np.flatnonzero(labels == cluster)
                if len(members) == 0:
                    nearest = distance[:, medoids].min(axis=1)
                    replacement = int(np.argmax(nearest))
                    new_medoids[cluster] = replacement
                else:
                    intra = distance[np.ix_(members, members)]
                    new_medoids[cluster] = int(members[np.argmin(intra.sum(axis=1))])
            new_medoids = np.asarray(new_medoids, dtype=int)
            if np.array_equal(new_medoids, medoids):
                break
            medoids = new_medoids
        labels = np.argmin(distance[:, medoids], axis=1)
        objective = float(distance[np.arange(len(x)), medoids[labels]].sum())
        candidate = {
            "labels": labels,
            "medoids": medoids,
            "objective": objective,
            "n_iter": iteration + 1,
        }
        if best is None or objective < best["objective"]:
            best = candidate
    assert best is not None
    return np.asarray(best["labels"], dtype=int), {
        "objective_name": "correlation_medoid_distance_sum",
        "objective_value": float(best["objective"]),
        "medoid_indices": np.asarray(best["medoids"], dtype=int).tolist(),
        "n_iter": int(best["n_iter"]),
    }


def fit_method(
    method: str,
    k: int,
    seed: int,
    x: np.ndarray,
    cfg: dict[str, Any],
    softdtw_gamma: float | None = None,
    softdtw_screen: bool = False,
) -> dict[str, Any]:
    spec = cfg["methods"][method]
    start = time.perf_counter()
    extras: dict[str, Any] = {}

    if method.startswith("refined_bisect"):
        labels, extras = refined_bisect(
            x,
            target_k=k,
            seed=seed,
            split_rule=str(spec["split_rule"]),
            n_init=int(spec["n_init"]),
            max_iter=int(spec["max_iter"]),
        )
        fit_space = x
    elif method.startswith("pca") and method.endswith("kmeans"):
        pca = PCA(n_components=int(spec["n_components"]), random_state=seed)
        fit_space = pca.fit_transform(x)
        model = KMeans(
            n_clusters=k,
            random_state=seed,
            n_init=int(spec["n_init"]),
            max_iter=int(spec["max_iter"]),
            algorithm="lloyd",
        )
        labels = model.fit_predict(fit_space)
        extras = {
            "objective_name": "pca_kmeans_inertia",
            "objective_value": float(model.inertia_),
            "n_iter": int(model.n_iter_),
            "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        }
    elif method == "pca16_gmm_tied":
        pca = PCA(n_components=int(spec["n_components"]), random_state=seed)
        fit_space = pca.fit_transform(x)
        model = GaussianMixture(
            n_components=k,
            covariance_type=str(spec["covariance_type"]),
            random_state=seed,
            n_init=int(spec["n_init"]),
            max_iter=int(spec["max_iter"]),
            reg_covar=float(spec["reg_covar"]),
        )
        labels = model.fit_predict(fit_space)
        posterior = model.predict_proba(fit_space)
        extras = {
            "objective_name": "lower_bound",
            "objective_value": float(model.lower_bound_),
            "bic": float(model.bic(fit_space)),
            "aic": float(model.aic(fit_space)),
            "converged": bool(model.converged_),
            "n_iter": int(model.n_iter_),
            "native_confidence": posterior.max(axis=1),
            "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        }
    elif method == "kmedoids_correlation":
        fit_space = x
        labels, extras = kmedoids_alternate(
            x,
            k=k,
            seed=seed,
            n_init=int(spec["n_init"]),
            max_iter=int(spec["max_iter"]),
        )
    elif method == "z_kmeans":
        fit_space = row_z_normalize(x)
        model = KMeans(
            n_clusters=k,
            random_state=seed,
            n_init=int(spec["n_init"]),
            max_iter=int(spec["max_iter"]),
            algorithm="lloyd",
        )
        labels = model.fit_predict(fit_space)
        extras = {
            "objective_name": "z_kmeans_inertia",
            "objective_value": float(model.inertia_),
            "n_iter": int(model.n_iter_),
        }
    elif method == "spectral_nn":
        fit_space = x
        model = SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            n_neighbors=int(spec["n_neighbors"]),
            assign_labels=str(spec["assign_labels"]),
            n_init=int(spec["n_init"]),
            random_state=seed,
        )
        labels = model.fit_predict(fit_space)
    elif method == "kshape":
        try:
            from tslearn.clustering import KShape
        except Exception as exc:
            raise RuntimeError(
                "K-Shape requires tslearn. Install with: "
                "python -m pip install tslearn"
            ) from exc
        fit_space = row_z_normalize(x)
        model = KShape(
            n_clusters=k,
            n_init=int(spec["n_init"]),
            max_iter=int(spec["max_iter"]),
            random_state=seed,
            verbose=False,
        )
        labels = model.fit_predict(fit_space[:, :, None])
    elif method == "softdtw":
        try:
            from tslearn.clustering import TimeSeriesKMeans
        except Exception as exc:
            raise RuntimeError(
                "Soft-DTW requires tslearn. Install with: "
                "python -m pip install tslearn"
            ) from exc
        if softdtw_gamma is None:
            raise ValueError("softdtw_gamma is required")
        fit_space = x
        max_iter = int(spec["screen_max_iter"] if softdtw_screen else spec["full_max_iter"])
        model = TimeSeriesKMeans(
            n_clusters=k,
            metric="softdtw",
            metric_params={"gamma": float(softdtw_gamma)},
            n_init=int(spec["n_init"]),
            max_iter=max_iter,
            random_state=seed,
            verbose=False,
        )
        labels = model.fit_predict(x[:, :, None])
        extras = {
            "objective_name": "softdtw_inertia",
            "objective_value": float(getattr(model, "inertia_", np.nan)),
            "gamma": float(softdtw_gamma),
            "max_iter": max_iter,
        }
    else:
        raise ValueError(f"Unknown method: {method}")

    vector = pc1_vector(x)
    canonical, mapping = canonicalize_labels(labels, x, vector)
    confidence = (
        np.asarray(extras.pop("native_confidence"), dtype=float)
        if "native_confidence" in extras
        else centroid_margin_confidence(fit_space, canonical)
    )
    return {
        "labels": canonical,
        "confidence": confidence,
        "mapping": mapping,
        "fit_seconds": float(time.perf_counter() - start),
        "extras": extras,
    }


def run_id(method: str, k: int, seed: int, suffix: str | None = None) -> str:
    text = f"{method}_k{k:02d}_s{seed}"
    return text if not suffix else f"{text}_{suffix}"


def method_family(method: str, cfg: dict[str, Any]) -> str:
    return str(cfg["methods"][method]["family"])


def seed_pairwise_stability(assignments: dict[int, np.ndarray]) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = []
    seeds = sorted(assignments)
    for a, b in combinations(seeds, 2):
        rows.append({"seed_a": a, "seed_b": b, "ari": adjusted_rand_score(assignments[a], assignments[b])})
    frame = pd.DataFrame(rows)
    means = {
        seed: float(np.mean([
            adjusted_rand_score(assignments[seed], assignments[other])
            for other in seeds if other != seed
        ])) if len(seeds) > 1 else 1.0
        for seed in seeds
    }
    representative = max(seeds, key=lambda s: (means[s], -s))
    return frame, {
        "representative_seed": int(representative),
        "mean_seed_ari": float(frame["ari"].mean()) if not frame.empty else 1.0,
        "minimum_seed_ari": float(frame["ari"].min()) if not frame.empty else 1.0,
        "representative_mean_ari": float(means[representative]),
    }


def enabled_methods(cfg: dict[str, Any]) -> list[str]:
    return [
        name for name, spec in cfg["methods"].items()
        if bool(spec.get("enabled")) and name != "softdtw"
    ]


def target_ks(cfg: dict[str, Any]) -> list[int]:
    values = [int(cfg["primary_k"])]
    if bool(cfg.get("run_k6_sensitivity", True)):
        values.append(int(cfg["sensitivity_k"]))
    return values


def stage00(cfg: dict[str, Any]) -> dict[str, Any]:
    output = Path(cfg["audit_root"]) / "00_prerequisites" / "prerequisite_manifest.json"
    if should_skip(cfg, "00", [output]):
        return read_json(output)
    verified = verify_inputs(cfg)
    payload = {
        "status": "success",
        "created_at": now_text(),
        "stage": "06E-00",
        "purpose": "verify approved W168 data and prior exploratory clustering before fixed-K partition expansion",
        "stage06b_approval": {
            "path": cfg["stage06b_approval"],
            "sha256": sha256_file(cfg["stage06b_approval"]),
            "selected_forecast_group": verified["stage06b"].get("selected_forecast_group"),
            "selected_forecast_group_count": verified["stage06b"].get("selected_forecast_group_count"),
        },
        "stage06c_approval": {
            "path": cfg["stage06c_approval"],
            "sha256": sha256_file(cfg["stage06c_approval"]),
            "matrix_path": str(verified["matrix_path"]),
            "matrix_sha256": sha256_file(verified["matrix_path"]),
            "profile_ready_count": verified["stage06c"].get("profile_ready_count"),
        },
        "stage06d_proposal": {
            "path": cfg["stage06d_proposal"],
            "sha256": sha256_file(cfg["stage06d_proposal"]),
            "candidate_run_count": verified["stage06d"].get("candidate_run_count"),
            "final_clustering_locked": verified["stage06d"].get("final_clustering_locked"),
        },
        "primary_k": int(cfg["primary_k"]),
        "sensitivity_k": int(cfg["sensitivity_k"]),
        "outlier_policy": cfg["outlier_policy"],
        "2024_values_used": False,
        "2025_values_used": False,
        "2025_forecast_errors_used": False,
    }
    atomic_json(output, payload)
    mark_success(cfg, "00", [output])
    return payload


def stage01(cfg: dict[str, Any]) -> dict[str, Any]:
    results_dir = Path(cfg["results_root"]) / "01_candidate_runs"
    processed_dir = Path(cfg["processed_root"]) / "01_candidate_runs"
    audit_dir = Path(cfg["audit_root"]) / "01_candidate_runs"
    metrics_path = results_dir / "candidate_run_metrics.csv"
    seed_stability_path = audit_dir / "seed_stability_summary.csv"
    assignments_path = processed_dir / "all_run_assignments.parquet"
    representatives_path = results_dir / "representative_runs.csv"
    representative_assignments_path = processed_dir / "representative_assignments.parquet"
    centroids_path = processed_dir / "representative_centroids.parquet"
    manifest_path = audit_dir / "candidate_runs_manifest.json"
    outputs = [
        metrics_path, seed_stability_path, assignments_path, representatives_path,
        representative_assignments_path, centroids_path, manifest_path,
    ]
    if should_skip(cfg, "01", outputs):
        return read_json(manifest_path)

    frame, x, features, forecast_mask, _ = load_data(cfg)
    ids = frame["company_code"].astype(str).to_numpy()
    metric_rows = []
    assignment_rows = []
    stability_rows = []
    representative_rows = []
    representative_assignment_rows = []
    centroid_rows = []

    for method in enabled_methods(cfg):
        for k in target_ks(cfg):
            assignments: dict[int, np.ndarray] = {}
            run_cache: dict[int, dict[str, Any]] = {}
            for seed in map(int, cfg["random_seeds"]):
                result = fit_method(method, k, seed, x, cfg)
                labels = np.asarray(result["labels"], dtype=int)
                assignments[seed] = labels
                run_cache[seed] = result
                rid = run_id(method, k, seed)
                metrics = cluster_summary(x, labels, forecast_mask)
                extras = result["extras"]
                metric_rows.append({
                    "partition_id": f"{method}_k{k:02d}",
                    "run_id": rid,
                    "method": method,
                    "family": method_family(method, cfg),
                    "requested_k": k,
                    "seed": seed,
                    "fit_seconds": result["fit_seconds"],
                    "mean_assignment_confidence": float(np.mean(result["confidence"])),
                    "minimum_assignment_confidence": float(np.min(result["confidence"])),
                    **metrics,
                    **{key: value for key, value in extras.items() if key != "split_history"},
                })
                assignment_rows.extend({
                    "run_id": rid,
                    "partition_id": f"{method}_k{k:02d}",
                    "method": method,
                    "family": method_family(method, cfg),
                    "requested_k": k,
                    "seed": seed,
                    "company_code": uid,
                    "cluster_id": int(label),
                    "cluster_label": f"C{int(label)}",
                    "assignment_confidence": float(conf),
                } for uid, label, conf in zip(ids, labels, result["confidence"]))
                if "split_history" in extras:
                    atomic_json(
                        audit_dir / "split_history" / f"{rid}.json",
                        {"run_id": rid, "history": extras["split_history"]},
                    )

            pair_frame, stab = seed_pairwise_stability(assignments)
            pair_frame.insert(0, "requested_k", k)
            pair_frame.insert(0, "method", method)
            atomic_csv(audit_dir / "seed_pairs" / f"{method}_k{k:02d}.csv", pair_frame)
            stability_rows.append({
                "partition_id": f"{method}_k{k:02d}",
                "method": method,
                "family": method_family(method, cfg),
                "requested_k": k,
                **stab,
            })
            rep_seed = int(stab["representative_seed"])
            rep = run_cache[rep_seed]
            rep_labels = np.asarray(rep["labels"], dtype=int)
            rep_metrics = cluster_summary(x, rep_labels, forecast_mask)
            representative_rows.append({
                "partition_id": f"{method}_k{k:02d}",
                "representative_run_id": run_id(method, k, rep_seed),
                "representative_seed": rep_seed,
                "method": method,
                "family": method_family(method, cfg),
                "requested_k": k,
                **stab,
                **rep_metrics,
            })
            representative_assignment_rows.extend({
                "partition_id": f"{method}_k{k:02d}",
                "method": method,
                "family": method_family(method, cfg),
                "requested_k": k,
                "representative_seed": rep_seed,
                "company_code": uid,
                "cluster_id": int(label),
                "cluster_label": f"C{int(label)}",
                "assignment_confidence": float(conf),
                "is_primary_forecast_company": bool(is_forecast),
            } for uid, label, conf, is_forecast in zip(
                ids, rep_labels, rep["confidence"], forecast_mask
            ))
            for cluster in sorted(np.unique(rep_labels)):
                center = x[rep_labels == cluster].mean(axis=0)
                for feature, value in zip(features, center):
                    centroid_rows.append({
                        "partition_id": f"{method}_k{k:02d}",
                        "method": method,
                        "family": method_family(method, cfg),
                        "requested_k": k,
                        "representative_seed": rep_seed,
                        "cluster_id": int(cluster),
                        "cluster_label": f"C{int(cluster)}",
                        "feature": feature,
                        "centroid_value": float(value),
                    })

    metrics_frame = pd.DataFrame(metric_rows)
    stability_frame = pd.DataFrame(stability_rows)
    representatives_frame = pd.DataFrame(representative_rows)
    atomic_csv(metrics_path, metrics_frame)
    atomic_csv(seed_stability_path, stability_frame)
    atomic_parquet(assignments_path, pd.DataFrame(assignment_rows))
    atomic_csv(representatives_path, representatives_frame)
    atomic_parquet(representative_assignments_path, pd.DataFrame(representative_assignment_rows))
    atomic_parquet(centroids_path, pd.DataFrame(centroid_rows))
    manifest = {
        "status": "success",
        "created_at": now_text(),
        "stage": "06E-01",
        "methods": enabled_methods(cfg),
        "target_k": target_ks(cfg),
        "seeds": list(map(int, cfg["random_seeds"])),
        "run_count": int(len(metrics_frame)),
        "representative_partition_count": int(len(representatives_frame)),
        "population_count": int(len(frame)),
        "forecast_group_count": int(forecast_mask.sum()),
        "outliers_removed": False,
    }
    atomic_json(manifest_path, manifest)
    mark_success(cfg, "01", outputs)
    return manifest


def _softdtw_screen(cfg: dict[str, Any], x: np.ndarray, forecast_mask: np.ndarray) -> tuple[float, pd.DataFrame]:
    spec = cfg["methods"]["softdtw"]
    rows = []
    for gamma in map(float, spec["gammas"]):
        assignments = {}
        scores = []
        for seed in map(int, spec["screen_seeds"]):
            result = fit_method(
                "softdtw", int(spec["screen_k"]), seed, x, cfg,
                softdtw_gamma=gamma, softdtw_screen=True,
            )
            assignments[seed] = result["labels"]
            summary = cluster_summary(x, result["labels"], forecast_mask)
            scores.append(summary)
        pair, stab = seed_pairwise_stability(assignments)
        minimum_size = min(row["minimum_cluster_size"] for row in scores)
        maximum_fraction = max(row["maximum_cluster_fraction"] for row in scores)
        silhouette = float(np.mean([row["silhouette"] for row in scores]))
        screen_score = float(
            stab["mean_seed_ari"]
            + 0.25 * silhouette
            - 0.5 * max(0.0, maximum_fraction - 0.5)
            - 0.5 * max(0.0, (40 - minimum_size) / 40)
        )
        rows.append({
            "gamma": gamma,
            "mean_seed_ari": stab["mean_seed_ari"],
            "minimum_seed_ari": stab["minimum_seed_ari"],
            "minimum_cluster_size": minimum_size,
            "maximum_cluster_fraction": maximum_fraction,
            "mean_euclidean_silhouette": silhouette,
            "screen_score": screen_score,
        })
    frame = pd.DataFrame(rows).sort_values(
        ["screen_score", "mean_seed_ari", "gamma"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    return float(frame.iloc[0]["gamma"]), frame


def stage02(cfg: dict[str, Any]) -> dict[str, Any]:
    audit_dir = Path(cfg["audit_root"]) / "02_optional_shape"
    results_dir = Path(cfg["results_root"]) / "02_optional_shape"
    processed_dir = Path(cfg["processed_root"]) / "02_optional_shape"
    manifest_path = audit_dir / "optional_shape_manifest.json"
    outputs = [manifest_path]
    if should_skip(cfg, "02", outputs):
        return read_json(manifest_path)

    enabled = [
        name for name in ("kshape", "softdtw")
        if bool(cfg["methods"][name].get("enabled"))
    ]
    if not enabled:
        manifest = {
            "status": "skipped",
            "created_at": now_text(),
            "stage": "06E-02",
            "reason": "K-Shape and Soft-DTW were not enabled",
            "methods": [],
        }
        atomic_json(manifest_path, manifest)
        mark_success(cfg, "02", outputs)
        return manifest

    frame, x, features, forecast_mask, _ = load_data(cfg)
    ids = frame["company_code"].astype(str).to_numpy()
    metric_rows = []
    representative_rows = []
    assignment_rows = []
    centroid_rows = []

    if "kshape" in enabled:
        for k in target_ks(cfg):
            assignments = {}
            cache = {}
            for seed in map(int, cfg["random_seeds"]):
                result = fit_method("kshape", k, seed, x, cfg)
                assignments[seed] = result["labels"]
                cache[seed] = result
                metric_rows.append({
                    "partition_id": f"kshape_k{k:02d}",
                    "run_id": run_id("kshape", k, seed),
                    "method": "kshape",
                    "family": method_family("kshape", cfg),
                    "requested_k": k,
                    "seed": seed,
                    "fit_seconds": result["fit_seconds"],
                    **cluster_summary(x, result["labels"], forecast_mask),
                })
            _, stab = seed_pairwise_stability(assignments)
            rep_seed = int(stab["representative_seed"])
            rep = cache[rep_seed]
            representative_rows.append({
                "partition_id": f"kshape_k{k:02d}",
                "representative_run_id": run_id("kshape", k, rep_seed),
                "representative_seed": rep_seed,
                "method": "kshape",
                "family": method_family("kshape", cfg),
                "requested_k": k,
                **stab,
                **cluster_summary(x, rep["labels"], forecast_mask),
                "stability_mode": "seed_and_limited_perturbation",
            })
            assignment_rows.extend({
                "partition_id": f"kshape_k{k:02d}",
                "method": "kshape",
                "family": method_family("kshape", cfg),
                "requested_k": k,
                "representative_seed": rep_seed,
                "company_code": uid,
                "cluster_id": int(label),
                "cluster_label": f"C{int(label)}",
                "assignment_confidence": float(conf),
                "is_primary_forecast_company": bool(is_forecast),
            } for uid, label, conf, is_forecast in zip(
                ids, rep["labels"], rep["confidence"], forecast_mask
            ))
            for cluster in sorted(np.unique(rep["labels"])):
                center = x[rep["labels"] == cluster].mean(axis=0)
                for feature, value in zip(features, center):
                    centroid_rows.append({
                        "partition_id": f"kshape_k{k:02d}",
                        "method": "kshape",
                        "family": method_family("kshape", cfg),
                        "requested_k": k,
                        "representative_seed": rep_seed,
                        "cluster_id": int(cluster),
                        "cluster_label": f"C{int(cluster)}",
                        "feature": feature,
                        "centroid_value": float(value),
                    })

    selected_gamma = None
    if "softdtw" in enabled:
        selected_gamma, screen = _softdtw_screen(cfg, x, forecast_mask)
        atomic_csv(audit_dir / "softdtw_gamma_screening.csv", screen)
        spec = cfg["methods"]["softdtw"]
        k = int(spec["screen_k"])
        assignments = {}
        cache = {}
        for seed in map(int, spec["full_seeds"]):
            result = fit_method(
                "softdtw", k, seed, x, cfg,
                softdtw_gamma=selected_gamma, softdtw_screen=False,
            )
            assignments[seed] = result["labels"]
            cache[seed] = result
            metric_rows.append({
                "partition_id": f"softdtw_k{k:02d}",
                "run_id": run_id("softdtw", k, seed, f"g{selected_gamma:g}"),
                "method": "softdtw",
                "family": method_family("softdtw", cfg),
                "requested_k": k,
                "seed": seed,
                "fit_seconds": result["fit_seconds"],
                "gamma": selected_gamma,
                **cluster_summary(x, result["labels"], forecast_mask),
            })
        _, stab = seed_pairwise_stability(assignments)
        rep_seed = int(stab["representative_seed"])
        rep = cache[rep_seed]
        representative_rows.append({
            "partition_id": f"softdtw_k{k:02d}",
            "representative_run_id": run_id("softdtw", k, rep_seed, f"g{selected_gamma:g}"),
            "representative_seed": rep_seed,
            "method": "softdtw",
            "family": method_family("softdtw", cfg),
            "requested_k": k,
            "gamma": selected_gamma,
            **stab,
            **cluster_summary(x, rep["labels"], forecast_mask),
            "stability_mode": "seed_only_due_cost",
        })
        assignment_rows.extend({
            "partition_id": f"softdtw_k{k:02d}",
            "method": "softdtw",
            "family": method_family("softdtw", cfg),
            "requested_k": k,
            "representative_seed": rep_seed,
            "company_code": uid,
            "cluster_id": int(label),
            "cluster_label": f"C{int(label)}",
            "assignment_confidence": float(conf),
            "is_primary_forecast_company": bool(is_forecast),
        } for uid, label, conf, is_forecast in zip(
            ids, rep["labels"], rep["confidence"], forecast_mask
        ))
        for cluster in sorted(np.unique(rep["labels"])):
            center = x[rep["labels"] == cluster].mean(axis=0)
            for feature, value in zip(features, center):
                centroid_rows.append({
                    "partition_id": f"softdtw_k{k:02d}",
                    "method": "softdtw",
                    "family": method_family("softdtw", cfg),
                    "requested_k": k,
                    "representative_seed": rep_seed,
                    "cluster_id": int(cluster),
                    "cluster_label": f"C{int(cluster)}",
                    "feature": feature,
                    "centroid_value": float(value),
                })

    if metric_rows:
        atomic_csv(results_dir / "optional_run_metrics.csv", pd.DataFrame(metric_rows))
        atomic_csv(results_dir / "optional_representative_runs.csv", pd.DataFrame(representative_rows))
        atomic_parquet(processed_dir / "optional_representative_assignments.parquet", pd.DataFrame(assignment_rows))
        atomic_parquet(processed_dir / "optional_representative_centroids.parquet", pd.DataFrame(centroid_rows))
        outputs.extend([
            results_dir / "optional_run_metrics.csv",
            results_dir / "optional_representative_runs.csv",
            processed_dir / "optional_representative_assignments.parquet",
            processed_dir / "optional_representative_centroids.parquet",
        ])

    manifest = {
        "status": "success",
        "created_at": now_text(),
        "stage": "06E-02",
        "methods": enabled,
        "selected_softdtw_gamma": selected_gamma,
        "softdtw_interpretation": (
            "limited K=5 sensitivity only; not eligible as primary without perturbation audit"
            if "softdtw" in enabled else None
        ),
    }
    atomic_json(manifest_path, manifest)
    mark_success(cfg, "02", outputs)
    return manifest


def _load_all_representatives(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    core_runs = pd.read_csv(Path(cfg["results_root"]) / "01_candidate_runs" / "representative_runs.csv")
    core_assign = pd.read_parquet(Path(cfg["processed_root"]) / "01_candidate_runs" / "representative_assignments.parquet")
    core_cent = pd.read_parquet(Path(cfg["processed_root"]) / "01_candidate_runs" / "representative_centroids.parquet")
    optional_runs_path = Path(cfg["results_root"]) / "02_optional_shape" / "optional_representative_runs.csv"
    if optional_runs_path.exists():
        optional_runs = pd.read_csv(optional_runs_path)
        optional_assign = pd.read_parquet(Path(cfg["processed_root"]) / "02_optional_shape" / "optional_representative_assignments.parquet")
        optional_cent = pd.read_parquet(Path(cfg["processed_root"]) / "02_optional_shape" / "optional_representative_centroids.parquet")
        runs = pd.concat([core_runs, optional_runs], ignore_index=True, sort=False)
        assignments = pd.concat([core_assign, optional_assign], ignore_index=True, sort=False)
        centroids = pd.concat([core_cent, optional_cent], ignore_index=True, sort=False)
    else:
        runs, assignments, centroids = core_runs, core_assign, core_cent
    return runs, assignments, centroids


def _perturb_repeats_for(method: str, cfg: dict[str, Any]) -> int:
    if method == "softdtw":
        return 0
    if method == "kshape":
        return int(cfg["stability"]["shape_method_repeats"])
    return int(cfg["stability"]["repeats"])


def stage03(cfg: dict[str, Any]) -> dict[str, Any]:
    audit_dir = Path(cfg["audit_root"]) / "03_stability"
    pairs_path = audit_dir / "perturbation_pairs.csv"
    summary_path = audit_dir / "perturbation_summary.csv"
    manifest_path = audit_dir / "stability_manifest.json"
    outputs = [pairs_path, summary_path, manifest_path]
    if should_skip(cfg, "03", outputs):
        return read_json(manifest_path)

    _, x, _, _, _ = load_data(cfg)
    runs, _, _ = _load_all_representatives(cfg)
    pair_rows = []
    summary_rows = []
    fraction = float(cfg["stability"]["subsample_fraction"])
    seeds = list(map(int, cfg["stability"]["seeds"]))

    for row in runs.itertuples(index=False):
        method = str(row.method)
        k = int(row.requested_k)
        partition_id = str(row.partition_id)
        repeats = _perturb_repeats_for(method, cfg)
        if repeats == 0:
            summary_rows.append({
                "partition_id": partition_id,
                "method": method,
                "requested_k": k,
                "repeat_count": 0,
                "pair_count": 0,
                "mean_perturbation_ari": np.nan,
                "minimum_perturbation_ari": np.nan,
                "stability_mode": "seed_only_due_cost",
            })
            continue

        subsets = []
        labels_list = []
        for repeat, seed in enumerate(seeds[:repeats]):
            rng = np.random.default_rng(seed)
            subset = np.sort(rng.choice(len(x), size=int(round(len(x) * fraction)), replace=False))
            kwargs = {}
            if method == "softdtw" and hasattr(row, "gamma"):
                kwargs["softdtw_gamma"] = float(row.gamma)
            result = fit_method(method, k, seed, x[subset], cfg, **kwargs)
            subsets.append(subset)
            labels_list.append(np.asarray(result["labels"], dtype=int))
        local_pairs = []
        for a, b in combinations(range(repeats), 2):
            common, ia, ib = np.intersect1d(subsets[a], subsets[b], return_indices=True)
            if len(common) < int(cfg["stability"]["minimum_overlap"]):
                continue
            ari = float(adjusted_rand_score(labels_list[a][ia], labels_list[b][ib]))
            local_pairs.append(ari)
            pair_rows.append({
                "partition_id": partition_id,
                "method": method,
                "requested_k": k,
                "repeat_a": a,
                "repeat_b": b,
                "overlap_count": int(len(common)),
                "ari": ari,
            })
        summary_rows.append({
            "partition_id": partition_id,
            "method": method,
            "requested_k": k,
            "repeat_count": repeats,
            "pair_count": len(local_pairs),
            "mean_perturbation_ari": float(np.mean(local_pairs)) if local_pairs else np.nan,
            "minimum_perturbation_ari": float(np.min(local_pairs)) if local_pairs else np.nan,
            "stability_mode": "perturbation",
        })

    atomic_csv(pairs_path, pd.DataFrame(pair_rows))
    summary = pd.DataFrame(summary_rows)
    atomic_csv(summary_path, summary)
    manifest = {
        "status": "success",
        "created_at": now_text(),
        "stage": "06E-03",
        "candidate_count": int(len(summary)),
        "subsample_fraction": fraction,
        "softdtw_stability_mode": cfg["stability"]["softdtw_mode"],
    }
    atomic_json(manifest_path, manifest)
    mark_success(cfg, "03", outputs)
    return manifest


def _gate_row(row: pd.Series, cfg: dict[str, Any]) -> dict[str, Any]:
    gate_key = "k5" if int(row["requested_k"]) == int(cfg["primary_k"]) else "k6"
    gate = cfg["hard_gates"][gate_key]
    stability = (
        row["mean_perturbation_ari"]
        if pd.notna(row.get("mean_perturbation_ari"))
        else row["mean_seed_ari"]
    )
    limited = str(row.get("stability_mode", "")).startswith("seed_only")
    checks = {
        "actual_k_ok": int(row["actual_k"]) == int(row["requested_k"]),
        "population_min_ok": int(row["minimum_cluster_size"]) >= int(gate["minimum_population_cluster_size"]),
        "population_max_ok": float(row["maximum_cluster_fraction"]) <= float(gate["maximum_population_cluster_fraction"]),
        "forecast_min_ok": int(row["minimum_forecast_cluster_size"]) >= int(gate["minimum_forecast_cluster_size"]),
        "forecast_max_ok": float(row["maximum_forecast_cluster_fraction"]) <= float(gate["maximum_forecast_cluster_fraction"]),
        "stability_ok": float(stability) >= float(gate["minimum_stability_ari"]),
        "silhouette_ok": float(row["silhouette"]) > float(gate["minimum_silhouette"]),
        "no_singleton": int(row["singleton_cluster_count"]) == 0,
    }
    structural_valid = all(checks.values())
    primary_eligible = (
        structural_valid
        and int(row["requested_k"]) == int(cfg["primary_k"])
        and not limited
    )
    sensitivity_eligible = structural_valid
    return {
        **checks,
        "stability_value_for_gate": float(stability),
        "limited_stability_audit": limited,
        "structural_valid": structural_valid,
        "primary_eligible": primary_eligible,
        "sensitivity_eligible": sensitivity_eligible,
        "gate_failure_count": int(sum(not v for v in checks.values())),
    }


def _rank_within_k(frame: pd.DataFrame) -> pd.Series:
    if frame.empty:
        return pd.Series(dtype=float)
    sil = frame["silhouette"].rank(pct=True)
    stability_source = frame["stability_value_for_gate"].rank(pct=True)
    entropy = frame["normalized_cluster_entropy"].rank(pct=True)
    minfrac = frame["minimum_cluster_fraction"].rank(pct=True)
    return 0.35 * sil + 0.35 * stability_source + 0.20 * entropy + 0.10 * minfrac


def _pairwise_partition_diversity(assignments: pd.DataFrame, partition_ids: list[str]) -> pd.DataFrame:
    rows = []
    pivot = assignments[assignments["partition_id"].isin(partition_ids)].pivot(
        index="company_code", columns="partition_id", values="cluster_id"
    )
    for a, b in combinations(partition_ids, 2):
        common = pivot[[a, b]].dropna()
        rows.append({
            "partition_a": a,
            "partition_b": b,
            "company_count": int(len(common)),
            "ari": float(adjusted_rand_score(common[a], common[b])),
            "nmi": float(normalized_mutual_info_score(common[a], common[b])),
        })
    return pd.DataFrame(rows)


def _recommend(ranked: pd.DataFrame, diversity: pd.DataFrame, cfg: dict[str, Any]) -> tuple[str | None, list[str]]:
    valid = ranked[ranked["primary_eligible"]].copy()
    if valid.empty:
        return None, []
    primary = None
    for candidate in cfg["primary_priority"]:
        if candidate in set(valid["partition_id"]):
            primary = candidate
            break
    if primary is None:
        primary = str(valid.sort_values("review_score", ascending=False).iloc[0]["partition_id"])

    alternatives = []
    used_families = {str(valid.loc[valid["partition_id"].eq(primary), "family"].iloc[0])}
    for family in cfg["alternative_family_priority"]:
        family_rows = valid[
            valid["family"].eq(family)
            & ~valid["partition_id"].eq(primary)
        ].sort_values("review_score", ascending=False)
        for row in family_rows.itertuples(index=False):
            pid = str(row.partition_id)
            pair = diversity[
                ((diversity["partition_a"] == primary) & (diversity["partition_b"] == pid))
                | ((diversity["partition_b"] == primary) & (diversity["partition_a"] == pid))
            ]
            ari = float(pair.iloc[0]["ari"]) if not pair.empty else 1.0
            if ari <= float(cfg["maximum_pairwise_ari_for_distinct_alternative"]):
                alternatives.append(pid)
                used_families.add(family)
                break
        if len(alternatives) >= int(cfg["maximum_recommended_alternatives"]):
            break
    return primary, alternatives


def _plot_k5_summary(frame: pd.DataFrame, path: Path) -> None:
    work = frame[frame["requested_k"].eq(5)].sort_values("review_score", ascending=False)
    plt.figure(figsize=(11, 6))
    bars = plt.bar(work["partition_id"], work["review_score"])
    for bar, valid in zip(bars, work["primary_eligible"]):
        if not bool(valid):
            bar.set_alpha(0.35)
    plt.ylabel("Fixed-K structural review score")
    plt.xlabel("Partition")
    plt.title("Stage 06E — K=5 partition candidates")
    plt.xticks(rotation=55, ha="right")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=170)
    plt.close()


def stage04(cfg: dict[str, Any]) -> dict[str, Any]:
    audit_dir = Path(cfg["audit_root"]) / "04_selection"
    results_dir = Path(cfg["results_root"]) / "04_selection"
    processed_dir = Path(cfg["processed_root"]) / "04_partition_bank"
    summary_path = results_dir / "fixed_k_candidate_summary.csv"
    diversity_path = audit_dir / "partition_pairwise_diversity.csv"
    bank_path = processed_dir / "candidate_partition_bank.parquet"
    centroid_bank_path = processed_dir / "candidate_centroid_bank.parquet"
    proposal_path = Path(cfg["audit_root"]) / "k5_partition_bank_proposal.json"
    plot_path = audit_dir / "k5_candidate_review_score.png"
    outputs = [summary_path, diversity_path, bank_path, centroid_bank_path, proposal_path, plot_path]
    if should_skip(cfg, "04", outputs):
        return read_json(proposal_path)

    runs, assignments, centroids = _load_all_representatives(cfg)
    stability = pd.read_csv(Path(cfg["audit_root"]) / "03_stability" / "perturbation_summary.csv")
    merged = runs.merge(
        stability[[
            "partition_id", "mean_perturbation_ari", "minimum_perturbation_ari", "stability_mode"
        ]],
        on="partition_id",
        how="left",
    )
    gates = pd.DataFrame([_gate_row(row, cfg) for _, row in merged.iterrows()])
    merged = pd.concat([merged.reset_index(drop=True), gates], axis=1)
    merged["review_score"] = np.nan
    for k, idx in merged.groupby("requested_k").groups.items():
        merged.loc[idx, "review_score"] = _rank_within_k(merged.loc[idx])
    merged = merged.sort_values(
        ["requested_k", "primary_eligible", "sensitivity_eligible", "review_score"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)
    atomic_csv(summary_path, merged)

    valid_k5 = merged.loc[merged["primary_eligible"], "partition_id"].astype(str).tolist()
    diversity = _pairwise_partition_diversity(assignments, valid_k5) if len(valid_k5) >= 2 else pd.DataFrame(
        columns=["partition_a", "partition_b", "company_count", "ari", "nmi"]
    )
    atomic_csv(diversity_path, diversity)
    primary, alternatives = _recommend(merged, diversity, cfg)

    eligible_ids = set(merged.loc[merged["sensitivity_eligible"], "partition_id"].astype(str))
    bank = assignments[assignments["partition_id"].isin(eligible_ids)].copy()
    centroid_bank = centroids[centroids["partition_id"].isin(eligible_ids)].copy()
    atomic_parquet(bank_path, bank)
    atomic_parquet(centroid_bank_path, centroid_bank)
    _plot_k5_summary(merged, plot_path)

    k6_recommended = (
        merged[
            merged["requested_k"].eq(int(cfg["sensitivity_k"]))
            & merged["sensitivity_eligible"]
        ]
        .sort_values("review_score", ascending=False)
        .head(3)["partition_id"]
        .astype(str)
        .tolist()
    )
    proposal = {
        "status": "manual_review_required",
        "created_at": now_text(),
        "stage": "06E",
        "purpose": (
            "lock one primary K=5 partition and multiple structurally valid alternative "
            "K=5 partitions for cross-clustering adaptation/shrinkage experiments"
        ),
        "primary_k": int(cfg["primary_k"]),
        "sensitivity_k": int(cfg["sensitivity_k"]),
        "population_count": int(cfg["expected_population_count"]),
        "forecast_group_count": int(cfg["expected_forecast_group_count"]),
        "candidate_count": int(len(merged)),
        "k5_candidate_count": int(merged["requested_k"].eq(int(cfg["primary_k"])).sum()),
        "k5_primary_eligible_count": int(merged["primary_eligible"].sum()),
        "sensitivity_eligible_count": int(merged["sensitivity_eligible"].sum()),
        "recommended_primary_partition": primary,
        "recommended_alternative_partitions": alternatives,
        "recommended_k6_sensitivity_partitions": k6_recommended,
        "recommendation_is_final": False,
        "hard_gate_definition": cfg["hard_gates"],
        "primary_selection_policy": (
            "prefer refined/bisecting K-Means if it passes all predeclared K=5 gates; "
            "otherwise use the next valid structural candidate"
        ),
        "alternative_selection_policy": (
            "retain different algorithm families and avoid near-duplicate partitions "
            "using pairwise ARI"
        ),
        "softdtw_policy": (
            "optional K=5 sensitivity; seed-only stability due runtime; "
            "not primary-eligible without a perturbation audit"
        ),
        "candidate_summary_path": str(summary_path),
        "candidate_summary_sha256": sha256_file(summary_path),
        "partition_diversity_path": str(diversity_path),
        "partition_diversity_sha256": sha256_file(diversity_path),
        "candidate_partition_bank_path": str(bank_path),
        "candidate_partition_bank_sha256": sha256_file(bank_path),
        "candidate_centroid_bank_path": str(centroid_bank_path),
        "candidate_centroid_bank_sha256": sha256_file(centroid_bank_path),
        "2024_values_used": False,
        "2025_values_used": False,
        "2025_forecast_errors_used": False,
        "forecasting_not_yet_run": True,
        "not_yet_locked": [
            "primary K=5 partition",
            "alternative K=5 partition set",
            "K=6 sensitivity set",
            "forecasting/adaptation/shrinkage methods",
        ],
        "review_outputs": [
            str(summary_path),
            str(diversity_path),
            str(plot_path),
            str(Path(cfg["audit_root"]) / "03_stability" / "perturbation_summary.csv"),
        ],
    }
    atomic_json(proposal_path, proposal)
    mark_success(cfg, "04", outputs)
    return proposal


STAGES = {
    "00": stage00,
    "01": stage01,
    "02": stage02,
    "03": stage03,
    "04": stage04,
}


def run(cfg: dict[str, Any], stage: str) -> None:
    order = ["00", "01", "02", "03", "04"] if stage == "all" else [stage]
    for item in order:
        if item not in STAGES:
            raise ValueError(f"Unknown stage: {item}")
        print("=" * 100)
        print(f"Stage 06E-{item}")
        print("=" * 100)
        result = STAGES[item](cfg)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", choices=["all", *STAGES.keys()], default="all")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--include-kshape", action="store_true")
    parser.add_argument("--include-softdtw", action="store_true")
    parser.add_argument("--no-k6", action="store_true")
    args = parser.parse_args()
    cfg = load_config(
        args.config,
        no_resume=args.no_resume,
        include_kshape=args.include_kshape,
        include_softdtw=args.include_softdtw,
        no_k6=args.no_k6,
    )
    run(cfg, args.stage)


if __name__ == "__main__":
    main()
