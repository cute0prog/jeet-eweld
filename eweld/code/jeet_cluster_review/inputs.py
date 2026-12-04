"""Read the frozen EWELD W168 boundary without reopening raw or hourly data.

The nine permitted input files are read as bytes, hashed, and parsed from those
same bytes.  This module never calls preparation/partition builders or their
whole-cache verifiers, and never writes into the workspace.  The caller must
hold the shared EWELD workspace lock while loading and running the comparison.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from jeet_portable.common import assert_no_reparse, retry_io


class InputValidationError(RuntimeError):
    """The frozen preparation boundary is missing, inconsistent, or changed."""


POINTER_RELATIVE = ".local/CURRENT_PREPARATION.json"
PREPARATION_FILES = (
    "preparation_identity.json",
    "preparation_summary.json",
    "preparation_manifest.json",
    "cohort.csv",
    "W168.csv",
    "partition/partition_summary.json",
    "partition/membership.csv",
    "partition/stability_diagnostics.json",
)
PARTITION_IDENTITY_FIELDS = (
    "preparation_fingerprint", "cohort_fingerprint", "W168_csv_sha256",
    "clustering_protocol", "implementation_sha256", "runtime",
)
PARTITION_RESULT_FIELDS = (
    "status", "partition_fingerprint", "selected_k", "min_size_passed",
    "cluster_sizes", "assignments", "attempts", "selected_structure",
    "diagnostics", "artifacts_sha256", "original_stage06_size_gates_passed",
    "uses_2020_or_2021_load_values", "common_to_final_neural_seeds",
)
ANCHOR_FIELDS = (
    "preparation_fingerprint", "cohort_fingerprint", "partition_fingerprint",
    "portable_preparation_fingerprint", "expected_n", "selected_k",
    "cluster_sizes",
)
BASELINE_FIXED_PROTOCOL = {
    "feature_space": "training_mean_ratio_W168_direct_no_row_z",
    "candidate_k_order": [5, 3, 2],
    "minimum_cluster_customers": 20,
    "n_neighbors": 20,
    "n_init": 20,
    "assign_labels": "kmeans",
    "affinity": "nearest_neighbors",
    "random_state": 42,
    "stability_used_for_selection": False,
    "label_canonicalization": "ascending_minimum_numeric_customer_id",
}
TRAIN_BOUNDS = ["2018-01-01", "2020-01-01"]
COHORT_DEV_BOUNDS = ["2020-01-01", "2021-01-01"]
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_UID = re.compile(r"U[0-9]+\Z")
_INTEGER = re.compile(r"(?:0|[1-9][0-9]*)\Z")
_MAX_INPUT_BYTES = 64 * 1024 * 1024


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise InputValidationError(message)


def _fingerprint(value: Any) -> str:
    try:
        encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise InputValidationError("Cannot fingerprint invalid input metadata.") from exc
    return hashlib.sha256(encoded).hexdigest()


def _sha(value: Any, name: str) -> str:
    _require(isinstance(value, str) and bool(_SHA256.fullmatch(value)),
             f"Invalid or missing SHA256/fingerprint: {name}")
    return value


def _positive_int(value: Any, name: str) -> int:
    _require(type(value) is int and value > 0, f"Invalid positive integer: {name}")
    return value


def _required_fields(obj: Any, fields: tuple[str, ...], name: str) -> None:
    _require(isinstance(obj, dict), f"Expected object: {name}")
    missing = [field for field in fields if field not in obj]
    _require(not missing, f"Missing required fields in {name}: {', '.join(missing)}")


def _uid_key(value: str) -> int:
    _require(isinstance(value, str) and bool(_UID.fullmatch(value)),
             f"Invalid EWELD customer ID: {value!r}")
    return int(value[1:])


def _relative_parts(relative: str) -> list[str]:
    _require(isinstance(relative, str), "Input path must be a relative string.")
    _require(not any(char in relative for char in ("\\", ":", "\0")),
             f"Invalid relative input path: {relative!r}")
    parts = relative.split("/")
    _require(not any(part in ("", ".", "..") for part in parts),
             f"Invalid relative input path: {relative!r}")
    return parts


def _preparation_relative(value: Any) -> str:
    parts = _relative_parts(value)
    _require(len(parts) == 5 and parts[:3] == ["eweld", "cache", "preparation"]
             and parts[-1] == "preparation",
             "Preparation pointer must refer to eweld/cache/preparation/<run>/preparation.")
    return value


def _allowlisted(relative: str) -> bool:
    if relative == POINTER_RELATIVE:
        return True
    parts = _relative_parts(relative)
    if len(parts) < 6:
        return False
    if parts[:3] != ["eweld", "cache", "preparation"] or parts[4] != "preparation":
        return False
    return "/".join(parts[5:]) in PREPARATION_FILES


def _safe_path(root: Path, relative: str) -> Path:
    _require(_allowlisted(relative), f"Read is outside the frozen input allowlist: {relative}")
    parts = _relative_parts(relative)
    try:
        path = assert_no_reparse(root.joinpath(*parts))
        path.relative_to(root)
    except (OSError, ValueError, RuntimeError) as exc:
        raise InputValidationError(f"Unsafe frozen input path: {relative}: {exc}") from exc
    return path


def _stat_signature(value: os.stat_result) -> tuple[int, int, int, int]:
    return value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_ino


def _read_bytes(root: Path, relative: str) -> bytes:
    path = _safe_path(root, relative)

    def operation() -> bytes:
        # Recheck ancestry on every retry, before opening this specific file.
        assert_no_reparse(path)
        before = path.stat()
        _require(path.is_file(), f"Frozen input is not a regular file: {relative}")
        _require(before.st_size <= _MAX_INPUT_BYTES,
                 f"Frozen metadata/feature file exceeds the size limit: {relative}")
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            payload = stream.read(_MAX_INPUT_BYTES + 1)
            closed = os.fstat(stream.fileno())
        after = path.stat()
        _require(len(payload) <= _MAX_INPUT_BYTES,
                 f"Frozen input grew past the size limit: {relative}")
        # Compare each stat API against itself, matching the established
        # portable hash guard; do not assume path-stat and handle-stat expose
        # identical platform-specific identity fields on every Windows build.
        _require(_stat_signature(before) == _stat_signature(after)
                 and _stat_signature(opened) == _stat_signature(closed)
                 and len(payload) == after.st_size == opened.st_size,
                 f"Frozen input changed while being read: {relative}")
        return payload

    try:
        return retry_io(operation)
    except InputValidationError:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        raise InputValidationError(f"Cannot read frozen input: {relative}: {exc}") from exc


def _json(payload: bytes, name: str) -> dict:
    def pairs(items: list[tuple[str, Any]]) -> dict:
        obj: dict[str, Any] = {}
        for key, value in items:
            _require(key not in obj, f"Duplicate JSON key in {name}: {key}")
            obj[key] = value
        return obj

    def invalid_constant(value: str) -> None:
        raise InputValidationError(f"Non-finite JSON number in {name}: {value}")

    try:
        obj = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=pairs,
                         parse_constant=invalid_constant)
    except (UnicodeError, ValueError) as exc:
        raise InputValidationError(f"Invalid JSON in {name}: {exc}") from exc
    _require(isinstance(obj, dict), f"Expected a JSON object in {name}.")
    return obj


def _csv(payload: bytes, name: str) -> tuple[list[str], list[list[str]]]:
    try:
        rows = list(csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True))
    except (UnicodeError, csv.Error) as exc:
        raise InputValidationError(f"Invalid CSV in {name}: {exc}") from exc
    _require(bool(rows), f"Empty CSV: {name}")
    header = rows[0]
    _require(bool(header) and len(header) == len(set(header)),
             f"Empty or duplicate CSV header: {name}")
    _require(all(len(row) == len(header) for row in rows[1:]),
             f"CSV row width differs from its header: {name}")
    return header, rows[1:]


def _sizes(value: Any, k: int, name: str) -> dict[str, int]:
    _require(isinstance(value, dict) and set(value) == {str(i) for i in range(k)},
             f"Cluster size labels are not exactly 0..K-1: {name}")
    for key, item in value.items():
        _positive_int(item, f"{name}.{key}")
    return value


def _equal_metadata(left: Any, right: Any) -> bool:
    # Canonical bytes also distinguish JSON booleans from integer values.
    return _fingerprint(left) == _fingerprint(right)


def _validate_anchor(contract: dict) -> dict:
    _required_fields(contract, ("anchor",), "comparison contract")
    anchor = contract["anchor"]
    _required_fields(anchor, ANCHOR_FIELDS, "contract.anchor")
    for field in ANCHOR_FIELDS[:4]:
        _sha(anchor[field], f"contract.anchor.{field}")
    n = _positive_int(anchor["expected_n"], "contract.anchor.expected_n")
    k = _positive_int(anchor["selected_k"], "contract.anchor.selected_k")
    _require(k in BASELINE_FIXED_PROTOCOL["candidate_k_order"], "Anchored selected K is not a B2 candidate.")
    sizes = _sizes(anchor["cluster_sizes"], k, "contract.anchor.cluster_sizes")
    _require(sum(sizes.values()) == n, "Anchored cluster sizes do not sum to the anchored cohort size.")
    _require(min(sizes.values()) >= BASELINE_FIXED_PROTOCOL["minimum_cluster_customers"],
             "Anchored baseline violates the unchanged minimum20 rule.")
    return anchor


def load_frozen_inputs(root: Path, contract: dict) -> dict:
    """Load and validate exactly the frozen W168/cohort/baseline input boundary.

    The production CLI supplies immutable expected anchors.  Unit fixtures can
    supply their own internally consistent anchors; no numerical fingerprint
    or customer ID is hardcoded in this function.  The B2 feature/protocol and
    minimum20 rules are unchanged for both production and synthetic fixtures.
    """
    anchor = _validate_anchor(contract)
    try:
        root = assert_no_reparse(Path(os.path.abspath(os.fspath(root))))
        _require(root.is_dir(), "Workspace root does not exist.")
    except (OSError, ValueError, RuntimeError) as exc:
        raise InputValidationError(f"Unsafe workspace root: {exc}") from exc

    documents: dict[str, bytes] = {}
    snapshots: dict[str, dict[str, Any]] = {}

    def read(relative: str) -> bytes:
        _require(relative not in documents, f"Input was unexpectedly loaded twice: {relative}")
        data = _read_bytes(root, relative)
        documents[relative] = data
        snapshots[relative] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
        return data

    pointer = _json(read(POINTER_RELATIVE), POINTER_RELATIVE)
    _require(pointer.get("status") == "PREPARATION_READY", "Current preparation is not PREPARATION_READY.")
    _require(pointer.get("partition_status") == "READY", "Current partition is not READY.")
    for key in ANCHOR_FIELDS[:4]:
        _require(pointer.get(key) == anchor[key], f"Current preparation does not match anchored {key}.")
    _require(_equal_metadata(pointer.get("selected_k"), anchor["selected_k"]), "Anchored selected K differs from pointer.")
    _require(_equal_metadata(pointer.get("cluster_sizes"), anchor["cluster_sizes"]), "Anchored cluster sizes differ from pointer.")
    prep_relative = _preparation_relative(pointer.get("preparation_relative_path"))
    _require(pointer.get("partition_relative_path") == prep_relative + "/partition",
             "Partition pointer is not inside the anchored preparation.")
    actual = pointer.get("actual_counts")
    _require(isinstance(actual, dict) and _equal_metadata(actual.get("w168_cohort_count"), anchor["expected_n"]),
             "Pointer cohort count differs from the anchored cohort size.")

    for name in PREPARATION_FILES:
        read(prep_relative + "/" + name)

    def data(name: str) -> bytes:
        return documents[prep_relative + "/" + name]

    def parsed(name: str) -> dict:
        return _json(data(name), name)

    identity = parsed("preparation_identity.json")
    summary = parsed("preparation_summary.json")
    manifest = parsed("preparation_manifest.json")
    baseline = parsed("partition/partition_summary.json")
    diagnostics = parsed("partition/stability_diagnostics.json")
    prep_fp = anchor["preparation_fingerprint"]
    cohort_fp = anchor["cohort_fingerprint"]

    for name, obj in (("identity", identity), ("summary", summary), ("manifest", manifest), ("partition", baseline)):
        _require(obj.get("preparation_fingerprint") == prep_fp, f"Preparation fingerprint differs in {name}.")
    _require(_fingerprint({key: value for key, value in identity.items() if key != "preparation_fingerprint"}) == prep_fp,
             "Preparation identity does not reproduce its fingerprint.")
    for name, obj in (("summary", summary), ("manifest", manifest), ("partition", baseline)):
        _require(obj.get("cohort_fingerprint") == cohort_fp, f"Cohort fingerprint differs in {name}.")
    _require(summary.get("status") == "COMPLETE" and manifest.get("status") == "COMPLETE",
             "Preparation summary/manifest is not COMPLETE.")
    _required_fields(manifest, ("artifacts_sha256",), "preparation manifest")
    artifacts = manifest["artifacts_sha256"]
    _require(isinstance(artifacts, dict), "Invalid preparation artifact manifest.")
    verified_prep_artifacts = ("preparation_identity.json", "preparation_summary.json", "cohort.csv", "W168.csv")
    for name in verified_prep_artifacts:
        expected = _sha(artifacts.get(name), f"preparation_manifest.{name}")
        _require(snapshots[prep_relative + "/" + name]["sha256"] == expected,
                 f"Frozen preparation artifact hash mismatch: {name}")

    protocol = identity.get("data_protocol")
    _require(isinstance(protocol, dict) and _equal_metadata(protocol, summary.get("data_protocol")),
             "Preparation identity and summary data protocols differ.")
    _require(protocol.get("cohort_train") == TRAIN_BOUNDS
             and isinstance(protocol.get("splits"), dict)
             and protocol["splits"].get("train") == TRAIN_BOUNDS,
             "W168 provenance is not the fixed 2018-2019 training interval.")
    _require(protocol.get("cohort_dev") == COHORT_DEV_BOUNDS,
             "Fixed pretest cohort development interval differs from the preparation contract.")

    ids = summary.get("cohort_ids")
    _require(isinstance(ids, list), "Preparation summary is missing cohort IDs.")
    for uid in ids:
        _uid_key(uid)
    _require(len(ids) == anchor["expected_n"] and len(set(ids)) == len(ids),
             "Cohort IDs are duplicated or the cohort size changed.")
    _require(ids == sorted(ids, key=_uid_key), "Cohort ID order is not the original numeric UID order.")
    _require(_fingerprint({"ids": ids, "preparation_fingerprint": prep_fp}) == cohort_fp,
             "Cohort IDs do not reproduce their anchored fingerprint.")
    summary_actual = summary.get("actual")
    _require(isinstance(summary_actual, dict) and _equal_metadata(summary_actual.get("w168_cohort_count"), len(ids)),
             "Summary W168 cohort count is inconsistent.")

    header, cohort_rows = _csv(data("cohort.csv"), "cohort.csv")
    _require("unique_id" in header, "cohort.csv has no unique_id column.")
    cohort_ids = [row[header.index("unique_id")] for row in cohort_rows]
    _require(cohort_ids == ids, "cohort.csv IDs/order differ from the fixed cohort.")

    header, feature_rows = _csv(data("W168.csv"), "W168.csv")
    _require(header == ["unique_id"] + [f"w{i:03d}" for i in range(168)], "W168.csv schema differs from unique_id,w000..w167.")
    _require([row[0] for row in feature_rows] == ids, "W168.csv IDs/order differ from the fixed cohort.")
    try:
        # Use the original B2 default pandas CSV parser, from the exact bytes
        # already hashed above.  Python's float(csv_value) can differ by one
        # ULP from this parser and change nearest-neighbor tie behavior.
        frame = pd.read_csv(io.BytesIO(data("W168.csv")), dtype={"unique_id": str})
        _require(frame.columns.tolist() == header and frame["unique_id"].tolist() == ids,
                 "Original B2 CSV parser produced different W168 columns or customer IDs.")
        x = frame.iloc[:, 1:].to_numpy(dtype=np.float64)
    except (ValueError, TypeError, OverflowError, UnicodeError) as exc:
        raise InputValidationError("W168.csv contains a non-numeric feature.") from exc
    _require(x.shape == (len(ids), 168) and bool(np.isfinite(x).all()), "W168 matrix has invalid shape or non-finite features.")
    _require(bool(np.allclose(x.mean(axis=1), 1.0, atol=1e-9, rtol=1e-9)),
             "W168 features no longer satisfy the original mean-ratio normalization.")

    _required_fields(baseline, PARTITION_IDENTITY_FIELDS + PARTITION_RESULT_FIELDS, "baseline partition summary")
    _require(baseline.get("status") == "READY" and baseline.get("min_size_passed") is True,
             "Baseline partition is not READY with a satisfied minimum size.")
    partition_identity = {key: baseline[key] for key in PARTITION_IDENTITY_FIELDS}
    _require(baseline.get("partition_fingerprint") == anchor["partition_fingerprint"]
             and _fingerprint(partition_identity) == anchor["partition_fingerprint"],
             "Baseline partition identity does not reproduce the anchored fingerprint.")
    _require(baseline["W168_csv_sha256"] == snapshots[prep_relative + "/W168.csv"]["sha256"],
             "Baseline partition points to different W168 feature bytes.")
    _sha(baseline["implementation_sha256"], "baseline implementation_sha256")
    runtime = baseline["runtime"]
    _require(isinstance(runtime, dict) and all(isinstance(runtime.get(key), str) and runtime[key]
             for key in ("numpy", "scipy", "scikit_learn")), "Baseline runtime provenance is incomplete.")
    _require(baseline.get("partition_result_fingerprint") == _fingerprint({key: baseline[key] for key in PARTITION_RESULT_FIELDS}),
             "Baseline partition result fingerprint is invalid.")
    clustering = baseline["clustering_protocol"]
    _require(isinstance(clustering, dict), "Invalid baseline clustering protocol.")
    for key, value in BASELINE_FIXED_PROTOCOL.items():
        _require(key in clustering and _equal_metadata(clustering[key], value), f"Baseline fixed clustering protocol differs: {key}")
    _require(baseline["uses_2020_or_2021_load_values"] is False,
             "Baseline provenance does not declare training-only clustering load values.")
    _require(baseline["original_stage06_size_gates_passed"] is False,
             "Baseline incorrectly claims original Stage06 size gate equivalence.")
    part_artifacts = baseline["artifacts_sha256"]
    _require(isinstance(part_artifacts, dict) and set(part_artifacts) == {"membership.csv", "stability_diagnostics.json"},
             "Baseline partition artifact list differs from its original two files.")
    for name, expected in part_artifacts.items():
        _sha(expected, f"partition.artifacts_sha256.{name}")
        _require(expected == snapshots[prep_relative + "/partition/" + name]["sha256"],
                 f"Baseline partition artifact hash mismatch: {name}")
    _require(_equal_metadata(diagnostics, baseline["diagnostics"]), "Baseline stability metadata differs between files.")

    header, membership_rows = _csv(data("partition/membership.csv"), "partition/membership.csv")
    _require(header == ["unique_id", "cluster_label", "pretest_cohort_size"], "Baseline membership CSV schema changed.")
    _require([row[0] for row in membership_rows] == ids, "Baseline membership IDs/order differ from fixed cohort.")
    _require(all(_INTEGER.fullmatch(row[1]) and _INTEGER.fullmatch(row[2]) for row in membership_rows),
             "Baseline membership has invalid integer labels/counts.")
    labels = np.asarray([int(row[1]) for row in membership_rows], dtype=np.int64)
    _require(all(int(row[2]) == len(ids) for row in membership_rows), "Baseline membership pretest cohort size is inconsistent.")
    k = anchor["selected_k"]
    _require(_equal_metadata(baseline["selected_k"], k) and np.unique(labels).tolist() == list(range(k)),
             "Baseline selected K and membership labels differ.")
    sizes = {str(label): int((labels == label).sum()) for label in range(k)}
    assignments = {uid: int(label) for uid, label in zip(ids, labels)}
    _require(_equal_metadata(sizes, anchor["cluster_sizes"])
             and _equal_metadata(sizes, baseline["cluster_sizes"])
             and _equal_metadata(assignments, baseline["assignments"]),
             "Baseline membership assignments/sizes differ from their anchored summary.")
    canonical_order = sorted(range(k), key=lambda label: min(_uid_key(ids[i]) for i in np.flatnonzero(labels == label)))
    _require(canonical_order == list(range(k)), "Baseline labels are not canonical by minimum numeric customer ID.")
    _require(min(sizes.values()) >= 20, "Baseline partition violates the unchanged minimum20 rule.")
    chosen = baseline["selected_structure"]
    _require(isinstance(chosen, dict) and _equal_metadata(chosen.get("k"), k)
             and _equal_metadata(chosen.get("cluster_sizes"), sizes)
             and chosen.get("min_size_passed") is True,
             "Baseline selected_structure differs from the selected membership.")
    attempts = baseline["attempts"]
    _require(isinstance(attempts, list) and all(isinstance(row, dict) for row in attempts), "Invalid baseline candidate attempts.")
    expected_order = BASELINE_FIXED_PROTOCOL["candidate_k_order"][:BASELINE_FIXED_PROTOCOL["candidate_k_order"].index(k) + 1]
    _require([row.get("k") for row in attempts] == expected_order, "Baseline candidate order is not the original K5 -> K3 -> K2 prefix.")
    _require(all(row.get("min_size_passed") is False for row in attempts[:-1])
             and attempts[-1].get("min_size_passed") is True
             and _equal_metadata(attempts[-1], chosen),
             "Baseline did not select the first valid candidate or its selected attempt changed.")

    # No current runtime is substituted into the stored baseline identity.  If
    # the caller has independently fixed a source digest, it may bind that too
    # without opening a code file or importing the preparation backend here.
    expected_source = contract.get("expected_baseline_implementation_sha256")
    if expected_source is not None:
        _sha(expected_source, "expected_baseline_implementation_sha256")
        _require(baseline["implementation_sha256"] == expected_source,
                 "Baseline implementation digest differs from the optional independent source anchor.")

    recheck = verify_unchanged(root, snapshots)
    constant_ids = [ids[i] for i in np.flatnonzero(np.std(x, axis=1, ddof=0) == 0.0)]
    validation = {
        "status": "PASS",
        "scope": "FROZEN_W168_COHORT_BASELINE_SUBSET_ONLY",
        "verified_input_files": len(snapshots),
        "source_read_paths": list(documents),
        "preparation_artifact_subset_verified": list(verified_prep_artifacts),
        "whole_preparation_cache_rehashed": False,
        "raw_or_hourly_payload_files_opened": 0,
        "development_or_test_load_payload_files_opened": 0,
        "w168_source_period": TRAIN_BOUNDS[:],
        "cohort_eligibility_uses_pretest_presence": True,
        "cohort_development_period": COHORT_DEV_BOUNDS[:],
        "fixed_customer_count": len(ids),
        "feature_columns": 168,
        "feature_dtype": str(x.dtype),
        "parser": "pandas.read_csv_default_same_as_B2",
        "maximum_absolute_row_mean_error": float(np.max(np.abs(x.mean(axis=1) - 1.0))),
        "constant_w168_ids": constant_ids,
        "constant_w168_customer_count": len(constant_ids),
        "baseline_selected_k": k,
        "baseline_cluster_sizes": sizes,
        "baseline_implementation_sha256_recorded": baseline["implementation_sha256"],
        "baseline_source_file_opened": False,
        "independent_baseline_implementation_anchor_checked": expected_source is not None,
        "baseline_runtime_recorded": runtime,
        "threshold_changed": False,
        "cohort_filtered_or_reordered": False,
        "baseline_modified": False,
        "initial_stability_recheck": recheck,
    }
    return {
        "ids": ids[:], "x": x, "baseline_labels": labels,
        "baseline_summary": baseline, "pointer": pointer,
        "input_snapshots": snapshots, "validation": validation,
        "input_documents": documents,
    }


def verify_unchanged(root: Path, snapshots: dict) -> dict:
    """Rehash only the original nine allowed files; raise on any difference."""
    _require(isinstance(snapshots, dict) and len(snapshots) == len(PREPARATION_FILES) + 1
             and POINTER_RELATIVE in snapshots, "Expected all nine frozen input snapshots.")
    try:
        root = assert_no_reparse(Path(os.path.abspath(os.fspath(root))))
    except (OSError, ValueError, RuntimeError) as exc:
        raise InputValidationError(f"Unsafe workspace root: {exc}") from exc
    non_pointer = [relative for relative in snapshots if relative != POINTER_RELATIVE]
    for relative in snapshots:
        _require(_allowlisted(relative), f"Snapshot path is outside the frozen input allowlist: {relative}")
    prep_roots = {"/".join(_relative_parts(relative)[:5]) for relative in non_pointer}
    _require(len(prep_roots) == 1, "Snapshots span more than one preparation root.")
    prep_relative = _preparation_relative(next(iter(prep_roots)))
    _require(set(non_pointer) == {prep_relative + "/" + name for name in PREPARATION_FILES},
             "Snapshots do not contain the exact frozen input file set.")
    changed: list[str] = []
    for relative, expected in snapshots.items():
        _required_fields(expected, ("sha256", "size"), f"snapshot {relative}")
        _sha(expected["sha256"], f"snapshot {relative}")
        _require(type(expected["size"]) is int and expected["size"] >= 0,
                 f"Invalid snapshot size: {relative}")
        payload = _read_bytes(root, relative)
        if len(payload) != expected["size"] or hashlib.sha256(payload).hexdigest() != expected["sha256"]:
            changed.append(relative)
    _require(not changed, "Frozen input changed after the original read: " + ", ".join(changed))
    return {"status": "PASS", "checked_files": len(snapshots), "changed_files": [],
            "checked_paths": list(snapshots), "raw_or_hourly_payload_files_opened": 0}
