"""Run an isolated, auditable clustering review against frozen EWELD features."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback
import uuid
import zipfile

from jeet_portable.common import (
    assert_no_reparse, assert_repository, atomic_bytes, atomic_json, fingerprint,
    owned_environment, retry_io, safe_relative, sha256_file, stamp, utc_now,
    workspace_lock,
)

VERSION = "JEET_EWELD_CLUSTER_COMPARE_V1"
METHODS = ["spectral_nn", "z_kmeans", "kmedoids_correlation"]
PREPARATION_FILES = [
    "preparation_identity.json", "preparation_summary.json", "preparation_manifest.json",
    "cohort.csv", "W168.csv", "partition/partition_summary.json",
    "partition/membership.csv", "partition/stability_diagnostics.json",
]


class ReviewError(RuntimeError):
    pass


def validate_protocol(config):
    fixed = {
        "schema": VERSION, "scope": "GROUPING_REVIEW_ONLY", "methods": METHODS,
        "k": 5, "seeds": [42, 123, 777], "representative_seed": 42,
        "minimum_cluster_customers": 20,
        "representative_selection_policy": "fixed_seed42_predeclared",
        "diagnostic_results_change_membership": False,
        "subsample_stability": "NOT_RUN", "automatic_method_selection": False,
        "automatic_partition_activation": False,
    }
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ReviewError(f"Comparison protocol changed: {key}. Preserve V1 and create a separately reviewed revision.")
    if config.get("anchor", {}).get("expected_n") != 156:
        raise ReviewError("V1 is anchored to the verified 156-company preparation.")
    return fixed


class DataReadBoundary:
    """Enforce Python file I/O for the frozen preparation subset, not all cache."""

    def __init__(self, root, preparation_relative_path):
        self.root = Path(root).absolute()
        prep = safe_relative(self.root, preparation_relative_path)
        self.allowed = {self.root / ".local/CURRENT_PREPARATION.json"}
        self.allowed.update(prep / name for name in PREPARATION_FILES)
        self.protected = [self.root / "inputs", self.root / "eweld/inputs", self.root / "eweld/cache"]
        self.reads = []
        self.denied = []
        self.active = False

    def _path(self, value):
        if isinstance(value, int) or value is None:
            return None
        try:
            return Path(os.path.abspath(os.fsdecode(value)))
        except (ValueError, TypeError):
            return None

    def _protected(self, path):
        if path == self.root / ".local/CURRENT_PREPARATION.json":
            return True
        return any(path == folder or folder in path.parents for folder in self.protected)

    def _reject(self, event, path):
        self.denied.append({"event": event, "path": str(path)})
        raise ReviewError(f"Frozen-data I/O boundary rejected {event}: {path}")

    def _hook(self, event, args):
        if not self.active:
            return
        if event == "open":
            path = self._path(args[0])
            if path is None or not self._protected(path):
                return
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            writing = (isinstance(mode, str) and any(x in mode for x in "wax+"))
            writing = writing or bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing or path not in self.allowed:
                self._reject("write" if writing else "read_outside_allowlist", path)
            self.reads.append(path.relative_to(self.root).as_posix())
        elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.rename", "os.chmod", "os.truncate"}:
            values = args[:2] if event == "os.rename" else args[:1]
            for value in values:
                path = self._path(value)
                if path is not None and self._protected(path):
                    self._reject(event, path)

    def __enter__(self):
        sys.addaudithook(self._hook)
        self.active = True
        return self

    def __exit__(self, *unused):
        self.active = False

    def evidence(self):
        return {
            "enforcement": "Python audit hook for open and protected-path mutations during review",
            "allowed_data_files": sorted(p.relative_to(self.root).as_posix() for p in self.allowed),
            "observed_unique_data_reads": sorted(set(self.reads)),
            "data_read_event_count": len(self.reads), "denied_events": self.denied,
            "raw_value_files_read": False, "hourly_or_window_cache_files_read": False,
            "load_value_payloads_2020_2021_read": False,
            "existing_metadata_contains_pretest_presence_and_test_quality_counts": True,
            "full_raw_cache_audit_performed": False,
        }


def runtime_inventory(config, enforce=True):
    packages = {}
    for name in ["numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "threadpoolctl"]:
        packages[name] = importlib.metadata.version(name)
    result = {"python": sys.version, "python_executable": sys.executable,
              "platform": platform.platform(), "packages": packages,
              "cpu_only": True, "thread_limit": 1,
              "torch_imported": "torch" in sys.modules,
              "expected_runtime": config["expected_runtime"]}
    differences = {name: {"expected": value, "actual": packages.get(name)}
                   for name, value in config["expected_runtime"].items()
                   if packages.get(name) != value}
    result["runtime_differences"] = differences
    if enforce and (differences or sys.version_info[:2] != (3, 10)):
        raise ReviewError(f"Runtime differs from the validated EWELD Python 3.10 baseline: {differences}")
    return result


def verify_sources(root, config):
    manifest_path = root / "eweld/configs/CLUSTER_COMPARE_V1_SOURCE_MANIFEST.json"
    manifest_bytes = retry_io(manifest_path.read_bytes)
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    if manifest.get("schema") != "JEET_EWELD_CLUSTER_COMPARE_SOURCE_MANIFEST_V1":
        raise ReviewError("Missing or invalid installed comparison source manifest.")
    snapshots = {}
    source_bytes = {}
    for relative, expected in manifest["files"].items():
        path = safe_relative(root, relative)
        content = retry_io(path.read_bytes)
        actual = {"sha256": hashlib.sha256(content).hexdigest(), "size": len(content)}
        if actual != expected:
            raise ReviewError(f"Comparison source differs from its manifest: {relative}")
        snapshots[relative] = actual
        source_bytes[relative] = content
    for relative, digest in config["expected_supporting_sources"].items():
        content = retry_io(safe_relative(root, relative).read_bytes)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ReviewError(f"Supporting source differs from the verified baseline: {relative}")
        snapshots[relative] = {"sha256": digest, "size": len(content)}
        source_bytes[relative] = content
    for relative_key, hash_key in [("module_relative_path", "module_sha256"), ("config_relative_path", "config_sha256")]:
        relative = config["original_source"][relative_key]
        if snapshots.get(relative, {}).get("sha256") != config["original_source"][hash_key]:
            raise ReviewError(f"Original Stage06E provenance mismatch: {relative}")
    relative = manifest_path.relative_to(root).as_posix()
    snapshots[relative] = {"sha256": hashlib.sha256(manifest_bytes).hexdigest(), "size": len(manifest_bytes)}
    source_bytes[relative] = manifest_bytes
    return snapshots, source_bytes


def git_snapshot(root):
    environment = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    def read(*args):
        process = subprocess.run(["git", "-C", str(root), *args], capture_output=True,
                                 encoding="utf-8", errors="replace", timeout=30, env=environment)
        if process.returncode:
            raise ReviewError(f"Git evidence command failed: {args}: {process.stderr.strip()}")
        return process.stdout.strip()
    return {"head": read("rev-parse", "HEAD"), "branch": read("branch", "--show-current"),
            "status_porcelain": read("status", "--porcelain=v1", "--untracked-files=all"),
            "origin": read("remote", "get-url", "origin"), "save_performed": False, "push_performed": False}


def perform_review(root, config, run_dir, progress=print):
    """Input validation, nine fits and frozen-file checks; no OS/env bypass in CLI."""
    from .inputs import load_frozen_inputs, verify_unchanged
    from .compute import compare
    from .reporting import write_master_report

    report = {"schema": VERSION, "started_utc": utc_now(), "scope": "GROUPING_REVIEW_ONLY",
              "status": "RUNNING", "selection_status": "MAIN_SELECTION_PENDING",
              "forecasting_model_fit_performed": False, "prediction_performed": False,
              "test_error_calculated": False, "existing_partition_activated_or_modified": False,
              "selected_method": None, "protocol": config}
    audit = {"schema": "JEET_EWELD_CLUSTER_COMPARE_AUDIT_V1", "status": "INCOMPLETE"}
    boundary = DataReadBoundary(root, config["expected_preparation_relative_path"])
    inputs = None
    try:
        with workspace_lock(root, action="cluster_comparison_only"), boundary:
            try:
                progress("INPUT CHECK: fixed cohort, training W168 and baseline K3 only")
                inputs = load_frozen_inputs(root, config)
                report["input_validation"] = inputs["validation"]
                report["input_fingerprints"] = {
                    key: inputs["pointer"].get(key) for key in [
                        "preparation_fingerprint", "cohort_fingerprint", "partition_fingerprint",
                        "portable_preparation_fingerprint"]}
                report["current_baseline"] = {"k": 3, "cluster_sizes": inputs["baseline_summary"]["cluster_sizes"],
                                              "n": len(inputs["ids"]), "membership_unchanged": None}
                atomic_json(run_dir / "INPUT_SNAPSHOTS.json", inputs["input_snapshots"])
                for relative, content in inputs["input_documents"].items():
                    atomic_bytes(run_dir / "input_evidence" / relative, content)
                progress(f"INPUT PASS: N={len(inputs['ids'])}; K5 comparison; original methods; seeds=42,123,777")
                effective = dict(config)
                effective["original_config_path"] = str(root / config["original_source"]["config_relative_path"])
                result = compare(inputs, effective, run_dir, progress)
                report["comparison"] = result
                if result.get("errors") or not result.get("valid_all_primary") or len(result.get("seed_rows", [])) != 9:
                    raise ReviewError("One or more of the nine planned clustering fits was incomplete; see comparison errors.")
                report["status"] = "COMPARISON_COMPLETE_PENDING_MASTER_REVIEW"
                audit["planned_clustering_fits"] = 9
                audit["completed_clustering_fits"] = len(result["seed_rows"])
                audit["candidate_minimum_size_pass_is_not_technical_audit_pass"] = True
            finally:
                if inputs is not None:
                    audit["frozen_input_check_after"] = verify_unchanged(root, inputs["input_snapshots"])
                    report["current_baseline"]["membership_unchanged"] = True
    except Exception as exc:
        report["status"] = "FAILED"
        report["error"] = f"{type(exc).__name__}: {exc}"
        atomic_bytes(run_dir / "ERROR_TRACEBACK.txt", traceback.format_exc().encode("utf-8"))
        progress(f"COMPARISON FAILED: {report['error']}")
    report["finished_utc"] = utc_now()
    audit["data_access_boundary"] = boundary.evidence()
    audit["forecasting_model_fit_performed"] = False
    audit["prediction_performed"] = False
    audit["test_error_calculated"] = False
    audit["automatic_method_selection"] = False
    audit["selected_partition_pointer_changed"] = False if inputs and audit.get("frozen_input_check_after") else None
    audit["status"] = "PASS" if report["status"] == "COMPARISON_COMPLETE_PENDING_MASTER_REVIEW" else "INCOMPLETE"
    if audit["data_access_boundary"]["denied_events"]:
        audit["status"] = "INCOMPLETE"
        report["status"] = "FAILED"
    write_master_report(run_dir, report, audit)
    atomic_json(run_dir / "RESULT.json", report)
    atomic_json(run_dir / "AUDIT.json", audit)
    return report, audit


def verify_output_memberships(run_dir, report):
    """Read back exported group assignments, so output corruption cannot pass."""
    import csv
    from collections import Counter, defaultdict
    files = report.get("comparison", {}).get("produced_files", [])
    if not files:
        raise ReviewError("No comparison artifacts were produced.")
    for relative in files:
        path = safe_relative(run_dir, relative)
        if not path.is_file() or path.stat().st_size == 0:
            raise ReviewError(f"Missing/empty result artifact: {relative}")
    config = report["protocol"]
    input_copy = run_dir / "input_evidence" / config["expected_preparation_relative_path"]
    expected_ids = json.loads((input_copy / "preparation_summary.json").read_text(encoding="utf-8"))["cohort_ids"]
    baseline = json.loads((input_copy / "partition/partition_summary.json").read_text(encoding="utf-8"))
    def rows(relative):
        with (run_dir / relative).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    primary = rows("tables/customer_memberships_seed42.csv")
    if [r["customer_id"] for r in primary] != expected_ids:
        raise ReviewError("Exported representative membership IDs/order differ from the frozen cohort.")
    if any(int(r["baseline_k3_cluster"]) != baseline["assignments"][r["customer_id"]] for r in primary):
        raise ReviewError("Exported K3 reference differs from the preserved baseline.")
    all_rows = rows("tables/memberships_all_seeds.csv")
    grouped = defaultdict(list)
    for row in all_rows:
        grouped[(row["method"], int(row["seed"]))].append(row)
    planned = {(method, seed) for method in METHODS for seed in [42, 123, 777]}
    if set(grouped) != planned or len(all_rows) != len(expected_ids) * 9:
        raise ReviewError("Exported nine-fit membership bank is incomplete or contains extra fits.")
    summaries = {(r["method"], r["seed"]): r for r in report["comparison"]["seed_rows"]}
    counts_by_fit = {}
    for key, members in grouped.items():
        if [r["customer_id"] for r in members] != expected_ids:
            raise ReviewError(f"Exported fit membership IDs/order differ: {key}")
        counts = Counter(int(r["cluster_id"]) for r in members)
        if sorted(counts) != list(range(5)):
            raise ReviewError(f"Exported fit does not contain exactly K5: {key}")
        if {str(k): v for k, v in counts.items()} != summaries[key]["cluster_sizes"]:
            raise ReviewError(f"Exported fit counts differ from the computed summary: {key}")
        if summaries[key]["minimum_size_passed"] != (min(counts.values()) >= 20):
            raise ReviewError(f"Minimum20 gate is inconsistent with exported assignments: {key}")
        counts_by_fit[key] = counts
        if key[1] == 42:
            column = key[0] + "_k05"
            if any(int(a[column]) != int(b["cluster_id"]) for a, b in zip(primary, members)):
                raise ReviewError(f"Representative and all-seed membership files disagree: {key}")
    size_rows = rows("tables/cluster_sizes_all_seeds.csv")
    size_keys = [(r["method"], int(r["seed"]), int(r["cluster_id"])) for r in size_rows]
    expected_size_keys = {(m, s, k) for m, s in planned for k in range(5)}
    if len(size_keys) != 45 or set(size_keys) != expected_size_keys:
        raise ReviewError("Exported per-cluster counts do not cover all 45 groups.")
    for row in size_rows:
        key = (row["method"], int(row["seed"]))
        if int(row["customer_count"]) != counts_by_fit[key][int(row["cluster_id"])]:
            raise ReviewError("Exported per-cluster count differs from the actual membership.")
    return {"declared_artifact_count": len(files), "all_declared_artifacts_nonempty": True,
            "fixed_customer_count": len(expected_ids), "verified_fit_memberships": 9,
            "verified_membership_rows": len(all_rows), "verified_cluster_count_rows": 45,
            "representative_rows_equal_seed42_bank": True, "baseline_export_equal_original": True,
            "minimum20_gate_recalculated_from_exported_assignments": True}


def verify_source_unchanged(root, snapshots):
    for relative, expected in snapshots.items():
        content = retry_io(safe_relative(root, relative).read_bytes)
        if len(content) != expected["size"] or hashlib.sha256(content).hexdigest() != expected["sha256"]:
            raise ReviewError(f"Tool source changed during review: {relative}")
    return {"status": "PASS", "checked_files": len(snapshots), "changed_files": []}


def seal_return_zip(run_dir, returns_dir, zip_name):
    entries = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "EVIDENCE_MANIFEST.json":
            assert_no_reparse(path)
            entries[path.relative_to(run_dir).as_posix()] = {"sha256": sha256_file(path), "size": path.stat().st_size}
    manifest = {"schema": "JEET_EWELD_CLUSTER_COMPARE_RETURN_MANIFEST_V1", "files": entries,
                "contains_training_W168_and_company_membership": True,
                "contains_raw_hourly_or_window_values": False}
    atomic_json(run_dir / "EVIDENCE_MANIFEST.json", manifest)
    returns_dir = assert_no_reparse(returns_dir)
    returns_dir.mkdir(parents=True, exist_ok=True)
    destination = returns_dir / zip_name
    if destination.exists():
        raise ReviewError(f"Return path already exists: {destination}")
    temporary = destination.with_suffix(".partial." + uuid.uuid4().hex)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for relative in sorted([*entries, "EVIDENCE_MANIFEST.json"]):
                archive.write(run_dir / relative, relative)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ReviewError("Return ZIP CRC verification failed.")
            if set(archive.namelist()) != set(entries) | {"EVIDENCE_MANIFEST.json"}:
                raise ReviewError("Return ZIP membership differs from its manifest.")
            for relative, expected in entries.items():
                content = archive.read(relative)
                if len(content) != expected["size"] or hashlib.sha256(content).hexdigest() != expected["sha256"]:
                    raise ReviewError(f"Return ZIP exact-byte verification failed: {relative}")
        retry_io(lambda: os.replace(temporary, destination))
    finally:
        if temporary.exists():
            retry_io(temporary.unlink)
    digest = sha256_file(destination)
    atomic_bytes(destination.with_suffix(".zip.sha256"), (digest + "  " + destination.name + "\n").encode("ascii"))
    return destination, digest


def main(argv=None):
    parser = argparse.ArgumentParser(description=VERSION)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    root = assert_no_reparse(args.root.absolute())
    run_dir = None
    try:
        assert_repository(root)
        environment = owned_environment(root)
        run_id = stamp() + "_" + uuid.uuid4().hex[:8]
        run_dir = assert_no_reparse(root / "eweld/results/clustering_compare" / run_id)
        run_dir.mkdir(parents=True, exist_ok=False)
        def progress(message):
            line = f"[{utc_now()}] {message}"
            print(line, flush=True)
            with (run_dir / "RUN_CONSOLE.txt").open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(line + "\n")
        progress(f"START {VERSION} | Root={root} | GROUPING_REVIEW_ONLY")
        config = json.loads(retry_io((root / "eweld/configs/CLUSTER_COMPARE_V1.json").read_bytes).decode("utf-8-sig"))
        validate_protocol(config)
        snapshots, source_bytes = verify_sources(root, config)
        runtime = runtime_inventory(config)
        git = git_snapshot(root)
        atomic_json(run_dir / "RUNTIME.json", {**runtime, "environment_ownership": environment})
        atomic_json(run_dir / "GIT_CONTEXT.json", git)
        atomic_json(run_dir / "SOURCE_SNAPSHOTS.json", snapshots)
        for relative, content in source_bytes.items():
            atomic_bytes(run_dir / "tool_source" / relative, content)
        from threadpoolctl import threadpool_limits, threadpool_info
        with threadpool_limits(limits=1):
            atomic_json(run_dir / "CPU_THREADPOOLS.json", threadpool_info())
            report, audit = perform_review(root, config, run_dir, progress)
        if audit["status"] == "PASS":
            audit["output_check"] = verify_output_memberships(run_dir, report)
        audit["tool_source_check_after"] = verify_source_unchanged(root, snapshots)
        audit["git_head_unchanged"] = git_snapshot(root)["head"] == git["head"]
        if not audit["git_head_unchanged"]:
            raise ReviewError("Git HEAD changed during the comparison.")
        atomic_json(run_dir / "AUDIT.json", audit)
        from .reporting import write_master_report
        write_master_report(run_dir, report, audit)
        progress(f"END comparison | status={report['status']} | audit={audit['status']} | MAIN_SELECTION_PENDING")
        archive, digest = seal_return_zip(run_dir, root / "eweld/results/returns", f"JEET_EWELD_CLUSTER_COMPARE_RESULT_{run_id}.zip")
        print(f"RETURN ZIP: {archive}\nSHA256: {digest}", flush=True)
        return 0 if audit["status"] == "PASS" else 1
    except Exception as exc:
        print(f"{VERSION} FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if run_dir is not None:
            try:
                prior_report_path = run_dir / "RESULT.json"
                prior_audit_path = run_dir / "AUDIT.json"
                failure_report = json.loads(prior_report_path.read_text(encoding="utf-8")) if prior_report_path.exists() else {}
                failure_audit = json.loads(prior_audit_path.read_text(encoding="utf-8")) if prior_audit_path.exists() else {}
                failure_report.update({"schema": VERSION, "status": "FAILED",
                            "selection_status": "MAIN_SELECTION_PENDING", "error": f"{type(exc).__name__}: {exc}",
                            "finished_utc": utc_now(), "existing_partition_activated_or_modified": False})
                failure_audit.update({"schema": "JEET_EWELD_CLUSTER_COMPARE_AUDIT_V1", "status": "INCOMPLETE",
                                      "finalization_error": failure_report["error"]})
                atomic_json(run_dir / "RESULT.json", failure_report)
                atomic_json(run_dir / "AUDIT.json", failure_audit)
                from .reporting import write_master_report
                write_master_report(run_dir, failure_report, failure_audit)
                atomic_bytes(run_dir / "ERROR_TRACEBACK.txt", traceback.format_exc().encode("utf-8"))
                archive, digest = seal_return_zip(run_dir, root / "eweld/results/returns", f"JEET_EWELD_CLUSTER_COMPARE_RESULT_{run_dir.name}.zip")
                print(f"PARTIAL RETURN ZIP: {archive}\nSHA256: {digest}", flush=True)
            except Exception as export_error:
                print(f"Failure evidence remains at {run_dir}; ZIP failed: {export_error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
