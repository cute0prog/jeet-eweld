"""User-authorized concurrent GPU entry point for the unchanged EWELD8 runner.

This is an operational adapter, deliberately outside jeet_forecast_v1. It keeps
the frozen scientific source bytes and all ordinary workspace/source/data guards
intact. It changes just the CLI's invocation-local GPU lease provider. It neither
enumerates other GPU users nor acquires the common cross-project GPU mutex.

Invoke through the sibling 16_FORECAST_CONCURRENT.ps1 PowerShell launcher.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timezone


ADAPTER_VERSION = "JEET_EWELD_GPU_CONCURRENT_V1"
EXPECTED_ORIGINAL_CLI_SHA256 = "5f0bfe63d32e8409de551248c5b81a84188c58d706f50693bf38d692803b1638"
LAUNCHER_NAME = "16_FORECAST_CONCURRENT.ps1"
GPU_POLICY = "NO_EXCLUSIVE_GPU_LEASE"


class ConcurrentPolicyError(RuntimeError):
    """An operational adapter identity or installation mismatch."""


def _read_bytes(path: Path) -> bytes:
    """Bounded reads tolerate transient Windows scanner sharing denials."""
    for attempt in range(8):
        try:
            return path.read_bytes()
        except OSError as exc:
            sharing_denial = isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32, 33)
            if not sharing_denial or attempt == 7:
                raise
            time.sleep(min(0.1 * (2 ** attempt), 1.0))
    raise AssertionError("Unreachable read retry boundary")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_record(path: Path, root: Path) -> dict:
    content = _read_bytes(path)
    return {
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": _sha(content),
        "bytes": len(content),
        "encoding": "utf-8",
        # Retain any BOM as U+FEFF, so re-encoding reproduces the exact bytes.
        "source_text": content.decode("utf-8"),
    }


def _load_original_cli(root: Path):
    """Verify before import and verify the imported origin before dispatch."""
    expected = root / "eweld/code/jeet_forecast_v1/cli.py"
    actual_sha = _sha(_read_bytes(expected))
    if actual_sha != EXPECTED_ORIGINAL_CLI_SHA256:
        raise ConcurrentPolicyError(
            "The original forecast CLI differs from the reviewed V1 source. "
            "No GPU policy override or forecast action was started. "
            f"Expected {EXPECTED_ORIGINAL_CLI_SHA256}; observed {actual_sha}."
        )
    cli = importlib.import_module("jeet_forecast_v1.cli")
    module_file = getattr(cli, "__file__", None)
    if not module_file or Path(module_file).resolve() != expected.resolve():
        raise ConcurrentPolicyError("The imported forecast CLI came from a different workspace.")
    if _sha(_read_bytes(expected)) != actual_sha:
        raise ConcurrentPolicyError("The original forecast CLI changed during adapter initialization.")
    return cli


def _policy_record(root: Path, purpose: str, argv: list[str]) -> dict:
    own_path = Path(__file__).resolve()
    sibling = own_path.with_name(LAUNCHER_NAME)
    return {
        "schema": "JEET_EWELD_GPU_OPERATIONAL_POLICY_V1",
        "adapter_version": ADAPTER_VERSION,
        "gpu_use_policy": GPU_POLICY,
        "purpose": purpose,
        "pid": os.getpid(),
        "recorded_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "authorization_source": (
            "User instruction on 2026-12-05: remove GPU process/exclusivity "
            "checks to permit concurrent EWELD and VEA work."
        ),
        "external_gpu_process_inspection_performed": False,
        "common_cross_project_gpu_mutex_acquired": False,
        "gpu_lease_marker_written": False,
        "processes_stopped_or_signalled_by_policy_adapter": False,
        "workspace_lock_retained": True,
        "frozen_source_and_data_checks_retained": True,
        "scientific_source_bytes_modified": False,
        "model_training_or_prediction_implementation_modified": False,
        "original_cli_sha256": EXPECTED_ORIGINAL_CLI_SHA256,
        "original_command_arguments": list(argv),
        "external_gpu_workload_observation": "NOT_MEASURED",
        "concurrent_vea_execution_confirmed": None,
        "concurrent_timing_may_include_contention": True,
        "timing_comparability": "CONCURRENCY_ALLOWED_NOT_AN_EXCLUSIVE_GPU_BENCHMARK",
        "scope": (
            "Only this invocation's jeet_forecast_v1.cli.gpu_lease binding is "
            "replaced. The original binding is restored before the adapter returns."
        ),
        "evidence_note": (
            "This policy record is stored by the unchanged CLI under gpu_leases "
            "for its existing export path; it records no acquired GPU lease. "
            "Earlier lease and training records retain their original meaning."
        ),
        "operational_sources": [
            _source_record(own_path, root),
            _source_record(sibling, root),
        ],
    }


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    root = Path(__file__).resolve().parents[2]
    cli = _load_original_cli(root)
    original_lease = cli.gpu_lease

    @contextlib.contextmanager
    def nonexclusive_gpu_policy(invocation_root, purpose):
        if Path(invocation_root).resolve() != root:
            raise ConcurrentPolicyError("The adapter and requested EWELD root differ.")
        # Truthy record: unchanged cli.main persists it before GPU work and export.
        # There is intentionally no GPU mutex, process query, marker write or wait.
        yield _policy_record(root, str(purpose), args)

    try:
        cli.gpu_lease = nonexclusive_gpu_policy
        return cli.main(args)
    finally:
        cli.gpu_lease = original_lease


if __name__ == "__main__":
    raise SystemExit(main())
