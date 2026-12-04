"""EWELD B2 preparation: released-value masks, no target imputation.

The primary source policy is masked_no_imputation. Causal short-gap repair is
calculated only as a diagnostic and never changes the primary cohort or bank.
No function in this module evaluates predictions or fits a neural network.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

PREPARATION_VERSION = "1.0.0"
HOUR_NS = 3_600_000_000_000
QUARTER_NS = 900_000_000_000
DEFAULT_DATA_PROTOCOL = {
    "expected_zip_sha256": "4fbbfcd48dc308829bcfb348eb3896b71be0749f4a5e5ef3a2d9b79e91948dda",
    "expected_zip_bytes": 218516238,
    "manufacturing_section": "C",
    "grid_start": "2018-01-01",
    "grid_end_exclusive": "2022-01-01",
    "splits": {
        "train": ["2018-01-01", "2020-01-01"],
        "monitor": ["2020-01-01", "2020-07-01"],
        "selection": ["2020-07-01", "2021-01-01"],
        "test": ["2021-01-01", "2022-01-01"],
    },
    "cohort_train": ["2018-01-01", "2020-01-01"],
    "cohort_dev": ["2020-01-01", "2021-01-01"],
    "minimum_hourly_presence_fraction": 0.95,
    "maximum_absent_gap_hours": 168,
    "history_hours": 504,
    "horizon_hours": 24,
    "origin_step_hours": 24,
    "cutoff_hour": 0,
    "minimum_history_presence_fraction": 0.95,
    "primary_window_policy": "masked_no_imputation",
    "time_basis": "dataset_naive",
    "interval_label_assumption": "interval_start",
    "sensitivity_timestamp_shift_minutes": -15,
    "quarter_hour_quantity": "interval_electric_energy_kWh",
    "hourly_aggregation": "sum_exactly_four_unique_aligned_finite_quarters",
    "mask_meaning": "published_released_value_exists_not_original_observation",
    "history_before_grid": "not_used_no_2017_context_no_left_padding",
    "negative_value_policy": "retain_finite_and_report_requires_review",
    "causal_repair_diagnostic": {
        "maximum_gap_hours": 4,
        "donor_lags_hours": [168, 24, 1],
        "donors": "original_released_values_only",
        "changes_primary_window_bank": False,
    },
}
EXPECTED_B1 = {
    "manufacturing_csv_count": 245,
    "presence_cohort_count": 157,
    "w168_cohort_count": 156,
    "w168_invalid_presence_ids": ["U41"],
    "dev_all_zero_cohort_count": 16,
    "test_target_evaluable_count": 153,
    "test_no_target_ids": ["U123", "U134", "U245"],
    "test_full_daily24_count": 51360,
    "test_primary_window_count": 51360,
    "test_all_zero_of_released_ids": ["U89", "U117", "U121", "U209"],
}


def json_canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json_canonical(value).encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: str | Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields), extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def atomic_npz(path: str | Path, **arrays: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def _deep_merge(base: dict, updates: Mapping[str, Any]) -> dict:
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if key not in result:
            raise ValueError(f"Unknown data protocol key: {key}")
        if isinstance(value, Mapping) and isinstance(result[key], dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def data_protocol(protocol: Mapping[str, Any] | None = None) -> dict:
    updates = protocol.get("data", {}) if protocol and "data" in protocol else (protocol or {})
    result = _deep_merge(DEFAULT_DATA_PROTOCOL, updates)
    if result["primary_window_policy"] != "masked_no_imputation":
        raise ValueError("B2 primary window policy must remain masked_no_imputation.")
    if result["history_hours"] != 504 or result["horizon_hours"] != 24:
        raise ValueError("This B2 contract supports H=504 and horizon=24 only.")
    if result["origin_step_hours"] != 24 or result["cutoff_hour"] != 0:
        raise ValueError("This B2 contract uses daily midnight origins.")
    if result["time_basis"] != "dataset_naive" or result["interval_label_assumption"] != "interval_start":
        raise ValueError("A changed clock convention requires a separately documented protocol.")
    return result


def uid_key(uid: str) -> int:
    if not re.fullmatch(r"U[0-9]+", str(uid)):
        raise ValueError(f"Unexpected EWELD customer ID: {uid!r}")
    return int(uid[1:])


def longest_true_run(mask: np.ndarray) -> int:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return int(np.max(np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)))


def hourly_from_quarters(
    timestamps: pd.DatetimeIndex,
    values: np.ndarray,
    grid: pd.DatetimeIndex,
    shift_minutes: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sum four distinct, aligned, finite quarter-hour energies.

    Unsorted input is supported without changing labels. A duplicate or extra
    row invalidates its hour instead of being silently dropped or averaged.
    Missing hours have NaN energy here; storage zero-fill occurs separately.
    """
    ts = pd.DatetimeIndex(timestamps)
    if ts.tz is not None:
        raise ValueError("Timezone-aware source is incompatible with the declared dataset-naive convention.")
    values = np.asarray(values, dtype=np.float64)
    if len(ts) != len(values):
        raise ValueError("Timestamp/value length mismatch.")
    raw = ts.asi8
    valid_time = raw != np.iinfo(np.int64).min
    shifted = np.full(len(raw), np.iinfo(np.int64).min, dtype=np.int64)
    shifted[valid_time] = raw[valid_time] + int(shift_minutes) * 60_000_000_000
    offset = np.full(len(raw), -1, dtype=np.int64)
    offset[valid_time] = (shifted[valid_time] - grid[0].value) // HOUR_NS
    inside = valid_time & (offset >= 0) & (offset < len(grid))
    aligned = valid_time & (shifted % QUARTER_NS == 0)
    finite = np.isfinite(values)
    good = inside & aligned & finite
    duplicates = np.zeros(len(raw), dtype=bool)
    duplicates[valid_time] = pd.Index(shifted[valid_time]).duplicated(keep=False)
    count = np.bincount(offset[inside], minlength=len(grid))
    good_count = np.bincount(offset[good], minlength=len(grid))
    dup_count = np.bincount(offset[inside & duplicates], minlength=len(grid))
    complete = (count == 4) & (good_count == 4) & (dup_count == 0)
    energy = np.bincount(offset[good], weights=values[good], minlength=len(grid)).astype(np.float64)
    energy[~complete] = np.nan
    diagnostic = {
        "complete_hour_count": int(complete.sum()),
        "hours_without_rows": int((count == 0).sum()),
        "hours_with_partial_or_invalid_rows": int(((count > 0) & ~complete).sum()),
        "hours_with_duplicate_labels": int((dup_count > 0).sum()),
        "rows_outside_grid": int((valid_time & ~inside).sum()),
        "invalid_timestamp_rows": int((~valid_time).sum()),
        "off_grid_timestamp_rows": int((valid_time & ~aligned).sum()),
    }
    return energy, complete, diagnostic


def period_quality(values: np.ndarray, released: np.ndarray, grid: pd.DatetimeIndex, bounds: Sequence[str]) -> dict:
    selected = (grid >= pd.Timestamp(bounds[0])) & (grid < pd.Timestamp(bounds[1]))
    mask = np.asarray(released[selected], dtype=bool)
    observed_values = values[selected][mask]
    return {
        "expected_hours": int(mask.size),
        "complete_hours": int(mask.sum()),
        "presence_fraction": float(mask.mean()) if mask.size else 0.0,
        "longest_absent_gap_hours": longest_true_run(~mask),
        "zero_complete_hours": int(np.sum(observed_values == 0)),
        "all_released_complete_hours_zero": bool(observed_values.size > 0 and np.all(observed_values == 0)),
    }


def quarter_period_quality(timestamps: pd.DatetimeIndex, values: np.ndarray, bounds: Sequence[str]) -> dict:
    selected = (timestamps >= pd.Timestamp(bounds[0])) & (timestamps < pd.Timestamp(bounds[1]))
    x = np.asarray(values[selected], dtype=np.float64)
    finite = np.isfinite(x)
    return {
        "provided_quarter_rows": int(len(x)),
        "finite_quarter_rows": int(finite.sum()),
        "zero_provided_quarter_rows": int((x == 0).sum()),
        "all_provided_rows_zero": bool(len(x) > 0 and finite.all() and (x == 0).all()),
    }


def training_w168(
    values: np.ndarray, released: np.ndarray, grid: pd.DatetimeIndex, train_bounds: Sequence[str],
) -> tuple[np.ndarray | None, dict]:
    selected = (grid >= pd.Timestamp(train_bounds[0])) & (grid < pd.Timestamp(train_bounds[1]))
    slots = (grid.dayofweek * 24 + grid.hour).to_numpy()
    good = selected & released & np.isfinite(values)
    totals = np.bincount(slots[good], weights=values[good], minlength=168)
    counts = np.bincount(slots[good], minlength=168)
    means = np.full(168, np.nan, dtype=np.float64)
    np.divide(totals, counts, out=means, where=counts > 0)
    finite_count = int(np.isfinite(means).sum())
    denominator = float(np.mean(means)) if finite_count == 168 else None
    valid = finite_count == 168 and denominator is not None and denominator > 0
    profile = means / denominator if valid else None
    reason = "valid" if valid else ("missing_weekday_hour_slots" if finite_count < 168 else "nonpositive_slot_mean_denominator")
    return profile, {
        "finite_slots": finite_count,
        "normalization_denominator_kWh": denominator,
        "valid_mean_ratio": bool(valid),
        "reason": reason,
        "normalized_mean": float(profile.mean()) if valid else None,
        "normalized_variance_ddof0": float(profile.var()) if valid else None,
        "minimum_slot_observations": int(counts.min()),
        "source_period": list(train_bounds),
        "only_released_training_values": True,
    }


def causal_short_gap_possible(released: np.ndarray, start: int, stop: int, max_gap: int = 4, donor_lags: Sequence[int] = (168, 24, 1)) -> bool:
    """Diagnostic only: donors must be original released values, never fills."""
    if start < 0 or stop > len(released):
        return False
    mask = np.asarray(released, dtype=bool)
    missing = ~mask[start:stop]
    if longest_true_run(missing) > max_gap:
        return False
    for target in np.flatnonzero(missing) + start:
        if not any(target - lag >= 0 and mask[target - lag] for lag in donor_lags):
            return False
    return True


WINDOW_FIELDS = [
    "unique_id", "origin", "split", "origin_index", "history_start",
    "target_end_exclusive", "original_history_hours", "missing_history_hours",
    "target_complete_hours", "history_grid_complete", "target_complete",
    "history95", "primary_eligible", "causal_short_gap_diagnostic_eligible",
    "longest_history_absent_gap_hours", "rejection_reason",
]


def window_diagnostics(uid: str, released: np.ndarray, grid: pd.DatetimeIndex, split: str, cfg: Mapping[str, Any]) -> list[dict]:
    history, horizon = int(cfg["history_hours"]), int(cfg["horizon_hours"])
    threshold = int(math.ceil(float(cfg["minimum_history_presence_fraction"]) * history))
    bounds = cfg["splits"][split]
    origins = pd.date_range(bounds[0], bounds[1], freq="D", inclusive="left")
    prefix = np.r_[0, np.cumsum(released, dtype=np.int64)]
    result = []
    for origin in origins:
        index = int((origin.value - grid[0].value) // HOUR_NS)
        start, end = index - history, index + horizon
        valid_history_grid = start >= 0 and index <= len(grid)
        valid_target_grid = index >= 0 and end <= len(grid) and (origin + pd.Timedelta(hours=horizon)) <= pd.Timestamp(bounds[1])
        history_count = int(prefix[index] - prefix[start]) if valid_history_grid else 0
        target_count = int(prefix[end] - prefix[index]) if valid_target_grid else 0
        target_complete = valid_target_grid and target_count == horizon
        enough = valid_history_grid and history_count >= threshold
        primary = bool(target_complete and enough)
        longest = longest_true_run(~released[start:index]) if valid_history_grid else None
        diagnostic = cfg["causal_repair_diagnostic"]
        repaired = bool(primary and causal_short_gap_possible(
            released, start, index, int(diagnostic["maximum_gap_hours"]), diagnostic["donor_lags_hours"],
        ))
        reasons = []
        if not valid_history_grid:
            reasons.append("history_outside_declared_grid")
        elif not enough:
            reasons.append("history_presence_below_95pct")
        if not target_complete:
            reasons.append("target_not_24_complete_hours")
        result.append({
            "unique_id": uid, "origin": origin.strftime("%Y-%m-%d %H:%M:%S"), "split": split,
            "origin_index": index, "history_start": (origin - pd.Timedelta(hours=history)).strftime("%Y-%m-%d %H:%M:%S"),
            "target_end_exclusive": (origin + pd.Timedelta(hours=horizon)).strftime("%Y-%m-%d %H:%M:%S"),
            "original_history_hours": history_count,
            "missing_history_hours": history - history_count if valid_history_grid else history,
            "target_complete_hours": target_count, "history_grid_complete": int(valid_history_grid),
            "target_complete": int(target_complete), "history95": int(enough),
            "primary_eligible": int(primary), "causal_short_gap_diagnostic_eligible": int(repaired),
            "longest_history_absent_gap_hours": longest, "rejection_reason": ";".join(reasons),
        })
    return result


def _summarize_windows(rows: Sequence[dict]) -> dict:
    return {
        "candidate_daily_origins": len(rows),
        "target_complete_daily24": sum(int(r["target_complete"]) for r in rows),
        "primary_masked_no_imputation_windows": sum(int(r["primary_eligible"]) for r in rows),
        "causal_short_gap_diagnostic_windows": sum(int(r["causal_short_gap_diagnostic_eligible"]) for r in rows),
        "primary_with_missing_history_hours": sum(bool(r["primary_eligible"]) and r["missing_history_hours"] > 0 for r in rows),
        "rejection_reason_counts": dict(sorted(Counter(r["rejection_reason"] for r in rows if not r["primary_eligible"]).items())),
    }


def _prep_dir(run_dir: str | Path) -> Path:
    path = Path(run_dir).resolve()
    return path if path.name == "preparation" else path / "preparation"


def _artifacts_ok(root: Path, artifacts: Mapping[str, str]) -> bool:
    return all((root / relative).is_file() and sha256_file(root / relative) == expected for relative, expected in artifacts.items())


def verify_preparation(prepare_dir: str | Path, required_status: bool = True) -> dict:
    root = _prep_dir(prepare_dir)
    manifest_path = root / "preparation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Preparation manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if required_status and manifest.get("status") != "COMPLETE":
        raise RuntimeError("Preparation has not completed.")
    if not _artifacts_ok(root, manifest["artifacts_sha256"]):
        raise RuntimeError("Prepared artifact missing or checksum changed. Re-run prepare in the same controlled run directory.")
    return manifest


def load_cohort_ids(prepare_dir: str | Path) -> list[str]:
    with (_prep_dir(prepare_dir) / "cohort.csv").open(encoding="utf-8", newline="") as stream:
        return sorted([row["unique_id"] for row in csv.DictReader(stream)], key=uid_key)


def iter_windows(prepare_dir: str | Path, ids: Sequence[str] | None, split: str) -> Iterator[dict]:
    """Yield primary train/monitor/selection windows. 2021 model access is blocked."""
    if split not in ("train", "monitor", "selection"):
        raise ValueError("B2 model-facing loader permits train/monitor/selection only; 2021 test values are sealed.")
    root = _prep_dir(prepare_dir)
    summary = json.loads((root / "preparation_summary.json").read_text(encoding="utf-8"))
    cfg = summary["data_protocol"]
    history, horizon = int(cfg["history_hours"]), int(cfg["horizon_hours"])
    permitted = set(load_cohort_ids(root))
    wanted = permitted if ids is None else set(map(str, ids))
    if not wanted.issubset(permitted):
        raise ValueError(f"Requested IDs outside pretest cohort: {sorted(wanted - permitted)}")
    with (root / f"windows_{split}.csv").open(encoding="utf-8", newline="") as stream:
        current_uid = None
        values = released = None
        for row in csv.DictReader(stream):
            uid = row["unique_id"]
            if uid not in wanted:
                continue
            if uid != current_uid:
                # This path cannot touch the separate 2021 cache.
                with np.load(root / "hourly_pretest" / f"{uid}.npz", allow_pickle=False) as data:
                    values = data["y"].astype(np.float64, copy=True)
                    released = data["released_mask"].astype(bool, copy=True)
                    if str(data["grid_end_exclusive"].item()) != cfg["splits"]["test"][0]:
                        raise RuntimeError("Pretest cache boundary mismatch.")
                current_uid = uid
            index = int(row["origin_index"])
            lo, hi = index - history, index + horizon
            if lo < 0 or hi > len(values):
                raise RuntimeError(f"Approved window exceeds pretest cache: {uid}/{row['origin']}")
            hm, tm = released[lo:index], released[index:hi]
            if hm.sum() < math.ceil(float(cfg["minimum_history_presence_fraction"]) * history) or not tm.all():
                raise RuntimeError("Prepared window no longer satisfies the primary released-value contract.")
            y_in = np.where(hm, values[lo:index], 0).astype(np.float32)
            y_out = values[index:hi].astype(np.float32)
            if not np.isfinite(y_in).all() or not np.isfinite(y_out).all():
                raise RuntimeError("Non-finite model input or target in prepared window.")
            yield {
                "unique_id": uid, "origin": row["origin"], "split": split,
                "insample_y": y_in,
                "insample_available_mask": hm.astype(np.float32),
                "original_insample_mask": hm.astype(np.float32),
                "outsample_y": y_out,
                "outsample_mask": np.ones(horizon, dtype=np.float32),
                "history_repaired_hours": 0,
                "primary_window_policy": "masked_no_imputation",
            }


def load_window_inputs(prepare_dir: str | Path, ids: Sequence[str] | None, split: str, max_windows: int | None = None) -> dict:
    """Convenience materializer; iterator is preferred for large window banks."""
    rows = []
    for item in iter_windows(prepare_dir, ids, split):
        rows.append(item)
        if max_windows is not None and len(rows) >= max_windows:
            break
    if not rows:
        return {"unique_id": [], "origin": [], "insample_y": np.empty((0, 504), np.float32),
                "insample_available_mask": np.empty((0, 504), np.float32), "outsample_y": np.empty((0, 24), np.float32),
                "outsample_mask": np.empty((0, 24), np.float32)}
    return {
        "unique_id": [r["unique_id"] for r in rows], "origin": [r["origin"] for r in rows],
        **{key: np.stack([r[key] for r in rows]) for key in
           ("insample_y", "insample_available_mask", "outsample_y", "outsample_mask")},
    }


def prepare_data(zip_path: str | Path, run_dir: str | Path, protocol: Mapping[str, Any] | None = None, progress=None) -> dict:
    """Prepare the declared EWELD panel without fitting or evaluating a model.

    Existing complete output is reused only after identity and every artifact
    checksum agree. Interrupted preparation reuses independently verified
    customer shards and regenerates incomplete/corrupt shards.
    """
    started = time.perf_counter()
    source = Path(zip_path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"EWELD ZIP not found: {source}")
    cfg = data_protocol(protocol)
    source_hash = sha256_file(source)
    if source_hash != cfg["expected_zip_sha256"] or source.stat().st_size != int(cfg["expected_zip_bytes"]):
        raise RuntimeError(f"EWELD source identity mismatch: bytes={source.stat().st_size}, sha256={source_hash}")
    root = _prep_dir(run_dir)
    # Root CLI provides stronger protection for source/package trees. Also
    # reject the direct source directory and ancestors here for standalone use.
    if root == source.parent or root in source.parents:
        raise ValueError("Output preparation directory must not be the source directory or its ancestor.")
    root.mkdir(parents=True, exist_ok=True)
    identity = {
        "version": PREPARATION_VERSION,
        "data_protocol": cfg,
        "zip_sha256": source_hash,
        "zip_bytes": source.stat().st_size,
        "implementation_sha256": sha256_file(__file__),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    prep_fp = fingerprint(identity)
    identity_file = root / "preparation_identity.json"
    if identity_file.exists():
        old = json.loads(identity_file.read_text(encoding="utf-8"))
        if old.get("preparation_fingerprint") != prep_fp:
            raise RuntimeError("Different data/protocol/code/environment identity already occupies this preparation directory. Use a separate output run.")
    else:
        atomic_json(identity_file, {"preparation_fingerprint": prep_fp, **identity})
    completed = root / "preparation_manifest.json"
    if completed.exists():
        old = json.loads(completed.read_text(encoding="utf-8"))
        if old.get("preparation_fingerprint") == prep_fp and old.get("status") == "COMPLETE" and _artifacts_ok(root, old["artifacts_sha256"]):
            summary = json.loads((root / "preparation_summary.json").read_text(encoding="utf-8"))
            return {**summary, "reused_complete_preparation": True, "current_call_seconds": time.perf_counter() - started}

    grid = pd.date_range(cfg["grid_start"], cfg["grid_end_exclusive"], freq="h", inclusive="left")
    test_start_index = int((pd.Timestamp(cfg["splits"]["test"][0]).value - grid[0].value) // HOUR_NS)
    if test_start_index <= 0 or test_start_index >= len(grid):
        raise ValueError("The test boundary must split the canonical grid.")
    bounds = {
        "train": cfg["cohort_train"], "dev": cfg["cohort_dev"],
        "monitor": cfg["splits"]["monitor"], "selection": cfg["splits"]["selection"], "test": cfg["splits"]["test"],
    }
    records = []
    primary_banks = {name: [] for name in cfg["splits"]}
    diagnostics_banks = {name: [] for name in cfg["splits"]}
    endpoint_banks = {name: [] for name in cfg["splits"]}
    resumed_members = regenerated_members = 0

    with zipfile.ZipFile(source) as archive:
        members = [entry for entry in archive.infolist() if not entry.is_dir() and entry.filename.lower().endswith(".csv")]
        selected = []
        for entry in members:
            pieces = Path(entry.filename).parts
            if len(pieces) >= 3 and pieces[0] == cfg["manufacturing_section"]:
                if ".." in pieces or Path(entry.filename).is_absolute():
                    raise ValueError("Unsafe ZIP member path.")
                uid_key(Path(entry.filename).stem)
                selected.append(entry)
        selected.sort(key=lambda entry: uid_key(Path(entry.filename).stem))
        ids = [Path(entry.filename).stem for entry in selected]
        if len(ids) != len(set(ids)):
            raise RuntimeError("Duplicate manufacturing customer IDs across ZIP members.")
        for count, entry in enumerate(selected, 1):
            uid = Path(entry.filename).stem
            shard_path = root / "members" / f"{uid}.json"
            cached = None
            if shard_path.exists():
                candidate = json.loads(shard_path.read_text(encoding="utf-8"))
                if candidate.get("preparation_fingerprint") == prep_fp and candidate.get("source_member") == entry.filename and _artifacts_ok(root, candidate.get("artifacts_sha256", {})):
                    cached = candidate
            if cached is not None:
                record = cached["record"]
                resumed_members += 1
            else:
                with archive.open(entry) as stream:
                    raw = stream.read()
                frame = pd.read_csv(io.BytesIO(raw), usecols=["Time", "Value"])
                ts = pd.DatetimeIndex(pd.to_datetime(frame["Time"], format="%Y-%m-%d %H:%M:%S", errors="coerce"))
                values = pd.to_numeric(frame["Value"], errors="coerce").to_numpy(dtype=np.float64)
                y, mask, aggregation = hourly_from_quarters(ts, values, grid)
                ys, masks, aggregation_s = hourly_from_quarters(ts, values, grid, cfg["sensitivity_timestamp_shift_minutes"])
                period = {name: period_quality(y, mask, grid, span) for name, span in bounds.items()}
                period_s = {name: period_quality(ys, masks, grid, span) for name, span in bounds.items()}
                quarter = {name: quarter_period_quality(ts, values, span) for name, span in bounds.items()}
                def presence(p):
                    return all(p[name]["presence_fraction"] >= float(cfg["minimum_hourly_presence_fraction"]) and p[name]["longest_absent_gap_hours"] <= int(cfg["maximum_absent_gap_hours"]) for name in ("train", "dev"))
                present = presence(period)
                present_s = presence(period_s)
                w168, feature = training_w168(y, mask, grid, cfg["cohort_train"])
                _, feature_s = training_w168(ys, masks, grid, cfg["cohort_train"])
                eligible = bool(present and feature["valid_mean_ratio"])
                valid_time = ~ts.isna()
                finite = np.isfinite(values)
                sorted_ns = np.sort(ts.asi8[valid_time])
                raw_quality = {
                    "rows": len(frame),
                    "timestamp_min": str(ts.min()) if valid_time.any() else None,
                    "timestamp_max": str(ts.max()) if valid_time.any() else None,
                    "invalid_timestamps": int((~valid_time).sum()),
                    "timestamp_duplicates_after_first": int(pd.Index(ts[valid_time]).duplicated().sum()),
                    "source_timestamp_monotonic": bool(ts.is_monotonic_increasing),
                    "internal_unique_gap_gt15min_count": int((np.diff(np.unique(sorted_ns)) > QUARTER_NS).sum()),
                    "off_grid_timestamp_rows": int((valid_time & (ts.asi8 % QUARTER_NS != 0)).sum()),
                    "nonfinite_values": int((~finite).sum()),
                    "negative_values": int((finite & (values < 0)).sum()),
                    "zero_values": int((values == 0).sum()),
                }
                record = {
                    "unique_id": uid, "section": cfg["manufacturing_section"], "division": Path(entry.filename).parts[1],
                    "source_member": entry.filename, "source_member_bytes": entry.file_size,
                    "source_member_sha256": hashlib.sha256(raw).hexdigest(), "source_member_zip_crc32": f"{entry.CRC:08x}",
                    "raw_quality": raw_quality, "aggregation_start": aggregation, "aggregation_shift_minus15": aggregation_s,
                    "period_start": period, "period_shift_minus15": period_s, "quarter_period_quality": quarter,
                    "presence_eligible": bool(present), "w168_eligible": eligible,
                    "w168_diagnostic": feature, "w168_profile": w168.tolist() if eligible else None,
                    "endpoint_presence_eligible": bool(present_s),
                    "endpoint_w168_eligible": bool(present_s and feature_s["valid_mean_ratio"]),
                    "dev_all_zero_of_released": quarter["dev"]["all_provided_rows_zero"],
                    "test_all_zero_of_released_diagnostic_only": quarter["test"]["all_provided_rows_zero"],
                    "window_counts": {}, "endpoint_window_counts": {},
                }
                shard_artifacts = {}
                if present:
                    primary_rows = []
                    shift_rows = []
                    for split in cfg["splits"]:
                        rows = window_diagnostics(uid, mask, grid, split, cfg)
                        shifted_rows = window_diagnostics(uid, masks, grid, split, cfg)
                        record["window_counts"][split] = _summarize_windows(rows)
                        record["endpoint_window_counts"][split] = _summarize_windows(shifted_rows)
                        primary_rows.extend(rows)
                        shift_rows.extend(shifted_rows)
                    for suffix, rows in [("windows", primary_rows), ("endpoint_windows", shift_rows)]:
                        relative = f"members/{uid}_{suffix}.csv"
                        atomic_csv(root / relative, rows, WINDOW_FIELDS)
                        shard_artifacts[relative] = sha256_file(root / relative)
                if eligible:
                    for relative, sl, start, end in [
                        (f"hourly_pretest/{uid}.npz", slice(0, test_start_index), cfg["grid_start"], cfg["splits"]["test"][0]),
                        (f"hourly_test2021/{uid}.npz", slice(test_start_index, len(grid)), cfg["splits"]["test"][0], cfg["grid_end_exclusive"]),
                    ]:
                        atomic_npz(
                            root / relative,
                            y=np.where(mask[sl], y[sl], 0.0),
                            released_mask=mask[sl].astype(np.uint8),
                            grid_start=np.array(start), grid_end_exclusive=np.array(end),
                            frequency=np.array("1h"), unique_id=np.array(uid),
                            mask_meaning=np.array(cfg["mask_meaning"]),
                            preparation_fingerprint=np.array(prep_fp),
                        )
                        shard_artifacts[relative] = sha256_file(root / relative)
                atomic_json(shard_path, {
                    "preparation_fingerprint": prep_fp, "source_member": entry.filename,
                    "record": record, "artifacts_sha256": shard_artifacts,
                })
                regenerated_members += 1
            records.append(record)
            if record["w168_eligible"]:
                with (root / "members" / f"{uid}_windows.csv").open(encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        # Convert only numeric diagnostic fields; preserve precise ISO strings.
                        for field in ("origin_index", "original_history_hours", "missing_history_hours", "target_complete_hours", "history_grid_complete", "target_complete", "history95", "primary_eligible", "causal_short_gap_diagnostic_eligible"):
                            row[field] = int(row[field])
                        row["longest_history_absent_gap_hours"] = int(row["longest_history_absent_gap_hours"]) if row["longest_history_absent_gap_hours"] else None
                        diagnostics_banks[row["split"]].append(row)
                        if row["primary_eligible"]:
                            primary_banks[row["split"]].append(row)
                with (root / "members" / f"{uid}_endpoint_windows.csv").open(encoding="utf-8", newline="") as stream:
                    for row in csv.DictReader(stream):
                        for field in ("origin_index", "original_history_hours", "missing_history_hours", "target_complete_hours", "history_grid_complete", "target_complete", "history95", "primary_eligible", "causal_short_gap_diagnostic_eligible"):
                            row[field] = int(row[field])
                        row["longest_history_absent_gap_hours"] = int(row["longest_history_absent_gap_hours"]) if row["longest_history_absent_gap_hours"] else None
                        endpoint_banks[row["split"]].append(row)
            if progress is not None and (count % 25 == 0 or count == len(selected)):
                progress({"stage": "preparation", "processed_manufacturing_files": count, "total_manufacturing_files": len(selected), "elapsed_seconds": time.perf_counter() - started, "customer": uid})

    selected_records = [r for r in records if r["w168_eligible"]]
    presence_records = [r for r in records if r["presence_eligible"]]
    selected_ids = [r["unique_id"] for r in selected_records]
    if not selected_ids:
        raise RuntimeError("No training W168-eligible manufacturing cohort. See per-member diagnostics.")
    candidate_rows = []
    for r in records:
        row = {
            "unique_id": r["unique_id"], "division": r["division"],
            "presence_eligible": int(r["presence_eligible"]), "w168_eligible": int(r["w168_eligible"]),
            "train_presence_fraction": r["period_start"]["train"]["presence_fraction"],
            "train_max_absent_gap_hours": r["period_start"]["train"]["longest_absent_gap_hours"],
            "dev_presence_fraction": r["period_start"]["dev"]["presence_fraction"],
            "dev_max_absent_gap_hours": r["period_start"]["dev"]["longest_absent_gap_hours"],
            "w168_reason": r["w168_diagnostic"]["reason"],
            "dev_all_zero_of_released": int(r["dev_all_zero_of_released"]),
            "test_all_zero_of_released_diagnostic_only": int(r["test_all_zero_of_released_diagnostic_only"]),
            "test_primary_windows_diagnostic_only": r.get("window_counts", {}).get("test", {}).get("primary_masked_no_imputation_windows", 0),
            "source_member": r["source_member"],
        }
        candidate_rows.append(row)
    fields = list(candidate_rows[0])
    atomic_csv(root / "cohort_candidates.csv", candidate_rows, fields)
    atomic_csv(root / "cohort.csv", [r for r in candidate_rows if r["w168_eligible"]], fields)
    w168_rows = [{"unique_id": r["unique_id"], **{f"w{slot:03d}": value for slot, value in enumerate(r["w168_profile"])}} for r in selected_records]
    atomic_csv(root / "W168.csv", w168_rows, ["unique_id"] + [f"w{i:03d}" for i in range(168)])
    member_rows = [{
        "unique_id": r["unique_id"], "division": r["division"], "source_member": r["source_member"],
        "bytes": r["source_member_bytes"], "sha256": r["source_member_sha256"], "zip_crc32": r["source_member_zip_crc32"],
        **r["raw_quality"],
    } for r in records]
    atomic_csv(root / "source_members.csv", member_rows, list(member_rows[0]))
    for split in cfg["splits"]:
        atomic_csv(root / f"windows_{split}.csv", primary_banks[split], WINDOW_FIELDS)
        atomic_csv(root / f"window_diagnostics_{split}.csv", diagnostics_banks[split], WINDOW_FIELDS)
        # Sensitivity has quality/count purposes only; never feeds model loaders.
        atomic_csv(root / f"endpoint_window_diagnostics_{split}.csv", endpoint_banks[split], WINDOW_FIELDS)
    actual = {
        "manufacturing_csv_count": len(records),
        "presence_cohort_count": len(presence_records),
        "w168_cohort_count": len(selected_records),
        "w168_invalid_presence_ids": [r["unique_id"] for r in presence_records if not r["w168_eligible"]],
        "dev_all_zero_cohort_count": sum(r["dev_all_zero_of_released"] for r in selected_records),
        "test_target_evaluable_count": sum(r["window_counts"]["test"]["target_complete_daily24"] > 0 for r in selected_records),
        "test_no_target_ids": [r["unique_id"] for r in selected_records if r["window_counts"]["test"]["target_complete_daily24"] == 0],
        "test_full_daily24_count": sum(r["window_counts"]["test"]["target_complete_daily24"] for r in selected_records),
        "test_primary_window_count": len(primary_banks["test"]),
        "test_all_zero_of_released_ids": [r["unique_id"] for r in selected_records if r["test_all_zero_of_released_diagnostic_only"]],
    }
    reconciliation = {key: {"expected": expected, "actual": actual[key], "matches": actual[key] == expected} for key, expected in EXPECTED_B1.items()}
    deviations = [key for key, result in reconciliation.items() if not result["matches"]]
    summary = {
        "status": "COMPLETE", "scope": "ACTUAL_RELEASED_DATA_PREPARATION_NO_NEURAL_FIT_NO_PREDICTION_NO_TEST_ERROR",
        "preparation_fingerprint": prep_fp,
        "cohort_fingerprint": fingerprint({"ids": selected_ids, "preparation_fingerprint": prep_fp}),
        "source_zip": str(source), "source_zip_bytes": source.stat().st_size, "source_zip_sha256": source_hash,
        "data_protocol": cfg, "runtime": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
        "actual": actual, "b1_reconciliation": reconciliation, "b1_mismatches": deviations,
        "cohort_ids": selected_ids, "cohort_division_counts": dict(sorted(Counter(r["division"] for r in selected_records).items())),
        "dev_all_zero_ids": [r["unique_id"] for r in selected_records if r["dev_all_zero_of_released"]],
        "dev_not_all_zero_ids": [r["unique_id"] for r in selected_records if not r["dev_all_zero_of_released"]],
        "window_summary": {split: _summarize_windows(rows) for split, rows in diagnostics_banks.items()},
        "endpoint_sensitivity_same_primary_cohort": {split: _summarize_windows(rows) for split, rows in endpoint_banks.items()},
        "endpoint_presence_cohort_count": sum(r["endpoint_presence_eligible"] for r in records),
        "endpoint_w168_cohort_count": sum(r["endpoint_w168_eligible"] for r in records),
        "quality_totals_manufacturing": {key: sum(r["raw_quality"][key] for r in records) for key in ("rows", "invalid_timestamps", "timestamp_duplicates_after_first", "off_grid_timestamp_rows", "nonfinite_values", "negative_values", "zero_values")},
        "observed_target_only": "NOT_ESTABLISHED_PROVIDER_ORIGINAL_OBSERVATION_MASK_UNAVAILABLE",
        "supply_preprocessing_temporal_boundary": "NOT_CERTIFIED",
        "dataset_license_status": "SEE_SEPARATE_SOURCE_EVIDENCE_NO_DATA_REDISTRIBUTION",
        "time_assumption_is_physical_timezone_verification": False,
        "preparation_wall_seconds": time.perf_counter() - started,
        "reused_customer_shards": resumed_members, "computed_customer_shards": regenerated_members,
        "reused_complete_preparation": False,
    }
    atomic_json(root / "preparation_summary.json", summary)
    artifacts = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in ("preparation_manifest.json",) and not path.name.endswith(".tmp"):
            artifacts[str(path.relative_to(root)).replace(os.sep, "/")] = sha256_file(path)
    atomic_json(root / "preparation_manifest.json", {
        "status": "COMPLETE", "preparation_fingerprint": prep_fp,
        "cohort_fingerprint": summary["cohort_fingerprint"],
        "artifacts_sha256": artifacts,
        "contains_private_local_hourly_cache": True,
        "return_zip_must_exclude_hourly_and_full_window_files": True,
    })
    return summary


