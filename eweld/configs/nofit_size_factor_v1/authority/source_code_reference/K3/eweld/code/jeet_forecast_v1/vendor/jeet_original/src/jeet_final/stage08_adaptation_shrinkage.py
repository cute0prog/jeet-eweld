from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


class Stage08Error(RuntimeError):
    pass


def now_text() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def to_json_native(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): to_json_native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_json_native(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if value is pd.NA:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _tmp(path: Path) -> Path:
    return path.parent / f".{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex}"


def replace_with_retry(
    source: Path,
    destination: Path,
    *,
    attempts: int = 12,
    initial_delay_seconds: float = 0.05,
    maximum_delay_seconds: float = 0.75,
) -> None:
    """Atomically replace a file, retrying transient Windows locks.

    Windows Defender, indexing and another short-lived reader can temporarily
    deny replacement of a freshly written JSON/CSV file. Only WinError 5
    (access denied) and WinError 32 (sharing violation) are retried. All other
    errors remain immediately fatal.
    """
    source = Path(source)
    destination = Path(destination)
    delay = float(initial_delay_seconds)
    last_error: OSError | None = None

    for attempt in range(1, int(attempts) + 1):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            retryable = (
                isinstance(exc, PermissionError)
                or winerror in {5, 32}
            )
            if not retryable:
                raise
            last_error = exc
            if attempt >= int(attempts):
                break
            time.sleep(delay)
            delay = min(
                float(maximum_delay_seconds),
                max(delay * 1.8, 0.01),
            )

    assert last_error is not None
    raise last_error


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_text(
        path,
        json.dumps(
            to_json_native(dict(payload)),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
    )


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        frame.to_csv(tmp, index=False, encoding="utf-8-sig")
        replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp(path)
    try:
        frame.to_parquet(tmp, index=False, compression="zstd")
        replace_with_retry(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")


def normalize_id_value(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"-?\d+\.0", text):
        text = text[:-2]
    return text


def normalize_id_series(series: pd.Series) -> pd.Series:
    return series.map(normalize_id_value).astype("string")


def bool_mask(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return (
        series.astype("string").str.strip().str.lower()
        .isin({"true", "1", "yes", "y", "approved"})
    )


def detect_column(
    columns: Iterable[str], candidates: Sequence[str], context: str
) -> str:
    lookup = {str(c).lower(): str(c) for c in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise Stage08Error(
        f"Could not detect {context}; candidates={list(candidates)}, "
        f"columns={list(columns)}"
    )


@dataclass(frozen=True)
class Paths:
    project_root: Path
    processed_root: Path
    results_root: Path
    audit_root: Path
    preflight_root: Path
    smoke_root: Path
    alpha_root: Path
    screening_root: Path
    lock_root: Path
    confirmatory_root: Path
    bank_root: Path
    queue_pending: Path
    queue_running: Path
    queue_done: Path
    protocol_proposal: Path
    protocol_approval: Path
    result_proposal: Path
    result_approval: Path
    progress_path: Path
    stop_path: Path
    cpu_stop_path: Path


def resolve_paths(cfg: Mapping[str, Any]) -> Paths:
    project = Path(str(cfg["project_root"]))
    processed = Path(str(cfg["outputs"]["processed_root"]))
    results = Path(str(cfg["outputs"]["results_root"]))
    audit = Path(str(cfg["outputs"]["audit_root"]))
    return Paths(
        project_root=project,
        processed_root=processed,
        results_root=results,
        audit_root=audit,
        preflight_root=processed / "00_preflight",
        smoke_root=processed / "05_smoke",
        alpha_root=processed / "20_l2sp_alpha_pilot",
        screening_root=processed / "30_screening",
        lock_root=processed / "40_method_shrinkage_lock",
        confirmatory_root=processed / "50_confirmatory",
        bank_root=processed / "60_prediction_bank",
        queue_pending=processed / "_postprocess_queue" / "pending",
        queue_running=processed / "_postprocess_queue" / "running",
        queue_done=processed / "_postprocess_queue" / "done",
        protocol_proposal=audit / "00_protocol" / "stage08_protocol_proposal.json",
        protocol_approval=audit / "00_protocol" / "stage08_protocol_approved.json",
        result_proposal=audit / "80_review" / "stage08_result_proposal.json",
        result_approval=audit / "80_review" / "stage08_result_approved.json",
        progress_path=processed / "PROGRESS.json",
        stop_path=processed / "STOP_REQUESTED",
        cpu_stop_path=processed / "_postprocess_queue" / "STOP",
    )


def validate_temporal_split(cfg: Mapping[str, Any]) -> dict[str, str]:
    split = cfg["temporal_split"]
    names = [
        "monitor_start", "monitor_end_exclusive",
        "selection_start", "selection_end_exclusive",
        "confirmatory_start", "confirmatory_end_exclusive",
    ]
    times = {
        name: pd.Timestamp(str(split[name])).tz_localize(None)
        for name in names
    }
    if not (
        times["monitor_start"] < times["monitor_end_exclusive"]
        == times["selection_start"] < times["selection_end_exclusive"]
        == times["confirmatory_start"] < times["confirmatory_end_exclusive"]
    ):
        raise Stage08Error(f"Temporal split is not contiguous/disjoint: {times}")
    if times["confirmatory_end_exclusive"] != pd.Timestamp("2025-01-01"):
        raise Stage08Error("Confirmatory end must be exclusive 2025-01-01")
    return {k: str(v) for k, v in times.items()}


def load_cluster_map(cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    bank_path = Path(str(cfg["sources"]["stage06e_partition_bank"]))
    member_path = Path(str(cfg["sources"]["stage06b_membership"]))
    require_file(bank_path, "Stage 06E partition bank")
    require_file(member_path, "Stage 06B membership")
    bank = pd.read_parquet(bank_path)
    partition_col = detect_column(
        bank.columns,
        ["partition_id", "partition", "partition_name", "candidate_id", "algorithm_id"],
        "partition id",
    )
    id_col = detect_column(
        bank.columns,
        ["company_code", "unique_id", "company_id", "company"],
        "company id",
    )
    cluster_col = detect_column(
        bank.columns,
        ["cluster", "cluster_id", "cluster_label", "label", "assignment"],
        "cluster label",
    )
    primary = str(cfg["contract"]["primary_partition"])
    selected = bank[
        bank[partition_col].astype("string").str.strip().eq(primary)
    ][[id_col, cluster_col]].copy()
    selected.columns = ["unique_id", "cluster"]
    selected["unique_id"] = normalize_id_series(selected["unique_id"])
    selected["cluster"] = selected["cluster"].astype("string").str.strip()

    membership = pd.read_parquet(member_path)
    member_id = detect_column(
        membership.columns,
        ["company_code", "unique_id", "company_id", "company"],
        "membership company id",
    )
    flag = detect_column(
        membership.columns,
        [
            "locked_primary_forecast_population",
            "prospective_history_valid",
            "forecast_population",
            "is_forecast_company",
        ],
        "forecast population flag",
    )
    members = membership.loc[bool_mask(membership[flag]), [member_id]].copy()
    members.columns = ["unique_id"]
    members["unique_id"] = normalize_id_series(members["unique_id"])
    members = members.drop_duplicates()
    out = members.merge(selected, on="unique_id", how="left", validate="one_to_one")
    if out["cluster"].isna().any():
        raise Stage08Error("Forecast companies are missing primary K5 assignments")
    if len(out) != int(cfg["contract"]["expected_companies"]):
        raise Stage08Error(f"Expected 666 companies, found {len(out)}")
    if out["cluster"].nunique() != int(cfg["contract"]["expected_clusters"]):
        raise Stage08Error("Primary partition does not have exactly five clusters")
    counts = (
        out.groupby("cluster", observed=True).size()
        .rename("company_count").reset_index()
        .sort_values("cluster", kind="mergesort")
    )
    return out.sort_values(["cluster", "unique_id"]).reset_index(drop=True), counts


def determine_sentinel_clusters(
    cfg: Mapping[str, Any], counts: pd.DataFrame
) -> dict[str, str]:
    metrics_path = Path(str(cfg["sources"]["stage07_cluster_metrics"]))
    require_file(metrics_path, "Stage 07 cluster metrics")
    metrics = pd.read_csv(metrics_path)
    metrics["cluster"] = metrics["cluster"].astype("string")
    hardest = str(metrics.groupby("cluster", observed=True)["mae"].mean().idxmax())
    largest = str(counts.loc[counts["company_count"].idxmax(), "cluster"])
    smallest = str(counts.loc[counts["company_count"].idxmin(), "cluster"])
    return {"hardest": hardest, "largest": largest, "smallest": smallest}


def auto_resource_profile(cfg: Mapping[str, Any]) -> dict[str, Any]:
    logical = os.cpu_count() or 8
    physical = max(1, logical // 2)
    memory_gb = None
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or physical
        memory_gb = psutil.virtual_memory().total / (1024 ** 3)
    except Exception:
        pass
    reserved = int(cfg["resource_utilization"]["cpu_threads_reserved_for_os"])
    max_threads = int(cfg["resource_utilization"]["cpu_threads_auto_max"])
    cpu_threads = max(4, min(max_threads, int(physical) - reserved))
    if memory_gb is not None:
        limit = min(
            float(cfg["resource_utilization"]["duckdb_memory_cap_gb"]),
            max(4.0, memory_gb * float(cfg["resource_utilization"]["duckdb_memory_fraction"])),
        )
    else:
        limit = 12.0
    try:
        disk_free_gb = shutil.disk_usage(Path(str(cfg["data_root"]))).free / (1024 ** 3)
    except Exception:
        disk_free_gb = None
    minimum_disk = float(cfg["resource_utilization"].get("minimum_free_disk_gb", 0))
    if disk_free_gb is not None and disk_free_gb < minimum_disk:
        raise Stage08Error(
            f"Insufficient free disk for Stage 08: {disk_free_gb:.1f}GB < {minimum_disk:.1f}GB"
        )
    return {
        "logical_cpus": logical,
        "physical_cpus": physical,
        "memory_gb": memory_gb,
        "cpu_threads": cpu_threads,
        "gpu_training_workers": 1,
        "cpu_postprocess_workers": int(cfg["resource_utilization"]["cpu_postprocess_workers"]),
        "duckdb_memory_limit": f"{int(limit)}GB",
        "dataloader_workers": 0,
        "disk_free_gb": disk_free_gb,
        "minimum_free_disk_gb": minimum_disk,
    }


def validate_stage07_contract(cfg: Mapping[str, Any]) -> dict[str, Any]:
    approval_path = Path(str(cfg["sources"]["stage07_unified_approval"]))
    require_file(approval_path, "Stage 07 unified approval")
    approval = read_json(approval_path)
    checks = {
        "approved": approval.get("status") == "approved",
        "models_8": int(approval["global_bank_contract"]["models"]) == 8,
        "seeds_10": int(approval["global_bank_contract"]["seeds"]) == 10,
        "partitions_80": int(approval["global_bank_contract"]["partitions"]) == 80,
        "companies_666": int(approval["global_bank_contract"]["companies"]) == 666,
        "primary_partition": approval["global_bank_contract"]["primary_partition"] == cfg["contract"]["primary_partition"],
        "stage07_bank_locked": bool(approval["stage07_global_bank_locked"]),
        "patchtst_10000": int(approval["patchtst_sensitivity_conclusion"]["selected_ceiling"]) == 10000,
        "stage07d_not_required": not bool(approval["patchtst_sensitivity_conclusion"]["stage07d_amendment_required"]),
        "2025_sealed": not bool(approval.get("2025_used", True)),
    }
    failed = [k for k, v in checks.items() if not bool(v)]
    if failed:
        raise Stage08Error(f"Stage 07 contract checks failed: {failed}")
    return {
        "path": str(approval_path),
        "sha256": sha256_file(approval_path),
        "checks": {k: bool(v) for k, v in checks.items()},
        "approval": approval,
    }


def tensor_state_sha256(path: Path) -> str:
    """Stable digest over state-dict keys, dtypes, shapes and tensor bytes."""
    try:
        import torch
    except ImportError as exc:
        raise Stage08Error(
            "PyTorch is required for Stage 08 anchor-state verification"
        ) from exc

    require_file(path, "tensor state")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping) and "state_dict" in payload:
        payload = payload["state_dict"]
    if not isinstance(payload, Mapping):
        raise Stage08Error(
            f"Unsupported tensor-state payload type: {type(payload).__name__}"
        )

    digest = hashlib.sha256()
    tensor_count = 0
    for key in sorted(payload):
        value = payload[key]
        if not torch.is_tensor(value):
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(str(key).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(b"\0")
        digest.update(
            ",".join(str(int(v)) for v in tensor.shape).encode("ascii")
        )
        digest.update(b"\0")
        # torch.view(dtype) cannot reinterpret a 0-D scalar tensor when
        # the element sizes differ (for example int64 -> uint8). Flatten
        # first so both scalar and non-scalar tensors are handled uniformly.
        byte_view = tensor.reshape(-1).view(torch.uint8)
        digest.update(byte_view.numpy().tobytes(order="C"))
        digest.update(b"\0")
        tensor_count += 1

    if tensor_count == 0:
        raise Stage08Error(f"No tensors found in state file: {path}")
    return digest.hexdigest()


def materialize_stage08_anchor(
    source_path: Path,
    vault_path: Path,
    expected_tensor_sha256: str,
) -> dict[str, Any]:
    """Copy a verified source into the Stage 08-owned immutable anchor vault."""
    vault_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = vault_path.with_suffix(".anchor.json")

    if vault_path.exists() and metadata_path.exists():
        try:
            metadata = read_json(metadata_path)
            actual_byte_sha = sha256_file(vault_path)
            actual_tensor_sha = tensor_state_sha256(vault_path)
            if (
                metadata.get("status") == "verified"
                and metadata.get("source_path") == str(source_path)
                and metadata.get("tensor_state_sha256")
                == expected_tensor_sha256
                and actual_byte_sha == metadata.get("vault_sha256")
                and actual_tensor_sha == expected_tensor_sha256
            ):
                return metadata
        except Exception:
            pass

    tmp = _tmp(vault_path)
    try:
        shutil.copy2(source_path, tmp)
        copied_tensor_sha = tensor_state_sha256(tmp)
        if copied_tensor_sha != expected_tensor_sha256:
            raise Stage08Error(
                "Anchor-vault copy changed tensor content: "
                f"source={source_path}, vault={vault_path}"
            )
        replace_with_retry(tmp, vault_path)
    finally:
        tmp.unlink(missing_ok=True)

    metadata = {
        "status": "verified",
        "created_at": now_text(),
        "source_path": str(source_path),
        "source_sha256": sha256_file(source_path),
        "vault_path": str(vault_path),
        "vault_sha256": sha256_file(vault_path),
        "tensor_state_sha256": expected_tensor_sha256,
        "size_bytes": int(vault_path.stat().st_size),
        "mtime_ns": int(vault_path.stat().st_mtime_ns),
    }
    atomic_json(metadata_path, metadata)
    return metadata


def build_anchor_manifest(cfg: Mapping[str, Any]) -> pd.DataFrame:
    metrics_path = Path(str(cfg["sources"]["stage07_final_10seed_metrics"]))
    partition_path = Path(str(cfg["sources"]["stage07_partition_index"]))
    require_file(metrics_path, "Stage 07 final metrics")
    require_file(partition_path, "Stage 07 partition index")

    metrics = pd.read_csv(metrics_path)
    index = pd.read_csv(partition_path)
    metrics["model"] = metrics["model"].astype("string").str.lower()
    index["model"] = index["model"].astype("string").str.lower()
    metrics["seed"] = pd.to_numeric(
        metrics["seed"], errors="raise"
    ).astype(int)
    index["seed"] = pd.to_numeric(
        index["seed"], errors="raise"
    ).astype(int)

    keep = [
        "model",
        "seed",
        "history",
        "train_scheme",
        "configured_ceiling",
        "evaluation_weight_source",
        "model_state_path",
        "model_state_sha256",
        "last_checkpoint_path",
        "last_checkpoint_sha256",
        "actual_global_step",
        "best_global_step",
        "2025_used",
    ]
    merged = metrics[keep].merge(
        index[
            [
                "model",
                "seed",
                "partition_path",
                "partition_sha256",
                "rows",
            ]
        ],
        on=["model", "seed"],
        how="inner",
        validate="one_to_one",
    )

    expected = {
        (str(model), int(seed))
        for model in cfg["contract"]["models"]
        for seed in cfg["contract"]["confirmatory_seeds"]
    }
    actual = set(
        zip(
            merged["model"].astype(str),
            merged["seed"].astype(int),
        )
    )
    if actual != expected:
        raise Stage08Error(
            "Anchor coverage mismatch: "
            f"missing={sorted(expected-actual)}, "
            f"extra={sorted(actual-expected)}"
        )
    if bool(merged["2025_used"].fillna(False).astype(bool).any()):
        raise Stage08Error("Anchor manifest contains 2025_used=True")

    processed_root = Path(str(cfg["outputs"]["processed_root"]))
    audit_root = processed_root / "00_preflight"
    vault_root = audit_root / "anchor_vault"
    audit_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []

    for row in merged.to_dict("records"):
        model = str(row["model"])
        seed = int(row["seed"])
        current_state = Path(str(row["model_state_path"]))
        prediction = Path(str(row["partition_path"]))
        require_file(
            current_state,
            f"global model state {model}/seed={seed}",
        )
        require_file(
            prediction,
            f"global prediction {model}/seed={seed}",
        )

        expected_state_sha = str(row["model_state_sha256"])
        current_state_sha = sha256_file(current_state)
        prediction_sha = sha256_file(prediction)
        if prediction_sha != str(row["partition_sha256"]):
            raise Stage08Error(
                f"Prediction SHA mismatch: {prediction}"
            )

        evaluation_source = str(
            row.get("evaluation_weight_source", "")
        )
        best_state = current_state.parent / "best_validation_state.pt"
        current_tensor_sha = tensor_state_sha256(current_state)
        best_exists = best_state.exists()
        best_byte_sha = (
            sha256_file(best_state) if best_exists else None
        )
        best_tensor_sha = (
            tensor_state_sha256(best_state) if best_exists else None
        )
        tensor_equal_to_best = bool(
            best_exists and current_tensor_sha == best_tensor_sha
        )

        byte_sha_match = current_state_sha == expected_state_sha
        accepted_source: Path | None = None
        acceptance_status = ""

        if byte_sha_match:
            accepted_source = current_state
            acceptance_status = "exact_stage07_byte_sha"
        elif (
            evaluation_source == "best_validation_checkpoint"
            and best_exists
            and tensor_equal_to_best
        ):
            # Byte serialization can differ while tensors remain identical.
            # Use the designated Stage 07 evaluation-weight source and copy it
            # into a Stage 08-owned immutable vault.
            accepted_source = best_state
            acceptance_status = (
                "byte_sha_mismatch_but_tensor_equal_to_"
                "best_validation_checkpoint"
            )
        else:
            acceptance_status = "unresolved_state_provenance"

        audit = {
            "model": model,
            "seed": seed,
            "evaluation_weight_source": evaluation_source,
            "recorded_model_state_path": str(current_state),
            "expected_stage07_model_state_sha256": expected_state_sha,
            "current_model_state_sha256": current_state_sha,
            "byte_sha_match": bool(byte_sha_match),
            "current_tensor_state_sha256": current_tensor_sha,
            "best_validation_state_path": (
                str(best_state) if best_exists else None
            ),
            "best_validation_state_sha256": best_byte_sha,
            "best_validation_tensor_state_sha256": best_tensor_sha,
            "tensor_equal_to_best_validation_state": tensor_equal_to_best,
            "prediction_path": str(prediction),
            "prediction_sha256_verified": prediction_sha,
            "acceptance_status": acceptance_status,
            "accepted_source_path": (
                str(accepted_source)
                if accepted_source is not None else None
            ),
        }

        if accepted_source is None:
            unresolved.append(audit)
            audit_rows.append(audit)
            continue

        vault_path = (
            vault_root
            / model
            / f"seed_{seed}"
            / "model_state.pt"
        )
        vault = materialize_stage08_anchor(
            accepted_source,
            vault_path,
            (
                best_tensor_sha
                if accepted_source == best_state
                else current_tensor_sha
            ),
        )
        audit.update(
            {
                "vault_model_state_path": vault["vault_path"],
                "vault_model_state_sha256": vault["vault_sha256"],
                "vault_tensor_state_sha256": vault[
                    "tensor_state_sha256"
                ],
            }
        )
        audit_rows.append(audit)

        output = dict(row)
        output["stage07_recorded_model_state_path"] = str(
            current_state
        )
        output["stage07_expected_model_state_sha256"] = (
            expected_state_sha
        )
        output["anchor_acceptance_status"] = acceptance_status
        output["anchor_tensor_state_sha256"] = vault[
            "tensor_state_sha256"
        ]
        output["model_state_path"] = vault["vault_path"]
        output["model_state_sha256"] = vault["vault_sha256"]
        output["model_state_size"] = int(vault["size_bytes"])
        output["model_state_mtime_ns"] = int(vault["mtime_ns"])
        prediction_stat = prediction.stat()
        output["partition_size"] = int(prediction_stat.st_size)
        output["partition_mtime_ns"] = int(
            prediction_stat.st_mtime_ns
        )
        manifest_rows.append(output)

    audit_frame = pd.DataFrame(audit_rows).sort_values(
        ["model", "seed"],
        kind="mergesort",
    )
    atomic_csv(
        audit_root / "anchor_state_provenance_audit.csv",
        audit_frame,
    )
    atomic_json(
        audit_root / "anchor_state_provenance_summary.json",
        {
            "status": (
                "failed" if unresolved else "success"
            ),
            "created_at": now_text(),
            "rows": len(audit_frame),
            "exact_byte_sha_count": int(
                audit_frame["byte_sha_match"].sum()
            ),
            "tensor_equivalent_recovery_count": int(
                audit_frame["acceptance_status"]
                .eq(
                    "byte_sha_mismatch_but_tensor_equal_to_"
                    "best_validation_checkpoint"
                )
                .sum()
            ),
            "unresolved_count": len(unresolved),
            "unresolved": unresolved,
            "stage07_files_modified": False,
            "stage08_anchor_vault": str(vault_root),
        },
    )

    if unresolved:
        examples = [
            {
                "model": item["model"],
                "seed": item["seed"],
                "evaluation_weight_source": item[
                    "evaluation_weight_source"
                ],
                "byte_sha_match": item["byte_sha_match"],
                "best_state_exists": (
                    item["best_validation_state_path"] is not None
                ),
                "tensor_equal_to_best": item[
                    "tensor_equal_to_best_validation_state"
                ],
            }
            for item in unresolved[:10]
        ]
        raise Stage08Error(
            "One or more Stage 07 model states have unresolved "
            "provenance. See anchor_state_provenance_audit.csv. "
            f"Examples={examples}"
        )

    output_frame = pd.DataFrame(manifest_rows)
    return output_frame.sort_values(
        ["model", "seed"],
        kind="mergesort",
    ).reset_index(drop=True)


def select_smallest_within_tolerance(
    frame: pd.DataFrame, value_col: str, score_col: str, tolerance_pct: float
) -> Any:
    best = float(frame[score_col].min())
    eligible = frame[
        frame[score_col] <= best * (1.0 + float(tolerance_pct) / 100.0)
    ].copy()
    return eligible.sort_values(value_col, kind="mergesort").iloc[0][value_col]


def select_l2sp_alpha(metrics: pd.DataFrame, tolerance_pct: float) -> pd.DataFrame:
    grouped = (
        metrics.groupby(["model", "alpha"], observed=True)["adapted_mae"]
        .mean().rename("mean_adapted_mae").reset_index()
    )
    rows = []
    for model, group in grouped.groupby("model", observed=True):
        alpha = float(select_smallest_within_tolerance(
            group, "alpha", "mean_adapted_mae", tolerance_pct
        ))
        chosen = group[group["alpha"].eq(alpha)].iloc[0]
        rows.append({
            "model": model,
            "selected_alpha": alpha,
            "mean_adapted_mae": float(chosen["mean_adapted_mae"]),
            "best_observed_mean_adapted_mae": float(group["mean_adapted_mae"].min()),
            "tie_tolerance_pct": float(tolerance_pct),
        })
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def select_fixed_lambda(lambda_metrics: pd.DataFrame, tolerance_pct: float) -> pd.DataFrame:
    grouped = (
        lambda_metrics.groupby(
            ["model", "method", "cluster", "lambda"], observed=True
        )["mae"].mean().rename("mean_mae").reset_index()
    )
    rows = []
    for keys, group in grouped.groupby(
        ["model", "method", "cluster"], observed=True
    ):
        model, method, cluster = keys
        value = float(select_smallest_within_tolerance(
            group, "lambda", "mean_mae", tolerance_pct
        ))
        chosen = group[group["lambda"].eq(value)].iloc[0]
        rows.append({
            "model": model,
            "method": method,
            "cluster": str(cluster),
            "lambda_fixed": value,
            "selection_mae": float(chosen["mean_mae"]),
            "best_observed_mae": float(group["mean_mae"].min()),
        })
    return pd.DataFrame(rows)


def hierarchical_lambda(
    lambda_fixed: float,
    seed_gain_pct: Sequence[float],
    n_companies: int,
    prior_companies: float,
    stability_floor_gain_pct: float,
    round_step: float,
) -> dict[str, float]:
    gains = np.asarray(seed_gain_pct, dtype=float)
    gains = gains[np.isfinite(gains)]
    if gains.size == 0:
        return {
            "lambda_hierarchical": 0.0,
            "seed_improvement_frequency": 0.0,
            "size_reliability": 0.0,
            "stability_reliability": 0.0,
            "mean_gain_pct": math.nan,
            "sd_gain_pct": math.nan,
        }
    frequency = float(np.mean(gains > 0.0))
    size = float(n_companies / (n_companies + float(prior_companies)))
    mean_gain = float(np.mean(gains))
    sd_gain = float(np.std(gains, ddof=1)) if gains.size > 1 else 0.0
    stability = float(
        1.0 / (1.0 + sd_gain / (abs(mean_gain) + float(stability_floor_gain_pct)))
    )
    raw = float(lambda_fixed) * frequency * size * stability
    rounded = round(raw / float(round_step)) * float(round_step)
    rounded = float(min(1.0, max(0.0, rounded)))
    return {
        "lambda_hierarchical": rounded,
        "seed_improvement_frequency": frequency,
        "size_reliability": size,
        "stability_reliability": stability,
        "mean_gain_pct": mean_gain,
        "sd_gain_pct": sd_gain,
    }


def select_adaptation_method(
    method_summary: pd.DataFrame,
    tolerance_pct: float,
    prefer_l2sp: bool,
) -> pd.DataFrame:
    rows = []
    preference = {"l2sp": 0, "full_ft": 1}
    for model, group in method_summary.groupby("model", observed=True):
        best = float(group["cluster_macro_mae"].min())
        eligible = group[
            group["cluster_macro_mae"]
            <= best * (1.0 + float(tolerance_pct) / 100.0)
        ].copy()
        min_worst = float(eligible["worst_cluster_mae"].min())
        eligible = eligible[
            eligible["worst_cluster_mae"]
            <= min_worst * (1.0 + float(tolerance_pct) / 100.0)
        ].copy()
        if prefer_l2sp:
            eligible["_pref"] = eligible["method"].map(preference).fillna(9)
            chosen = eligible.sort_values(
                ["_pref", "cluster_macro_mae", "worst_cluster_mae"],
                kind="mergesort",
            ).iloc[0]
        else:
            chosen = eligible.sort_values(
                ["cluster_macro_mae", "worst_cluster_mae"], kind="mergesort"
            ).iloc[0]
        rows.append({
            "model": model,
            "selected_method": str(chosen["method"]),
            "cluster_macro_mae": float(chosen["cluster_macro_mae"]),
            "worst_cluster_mae": float(chosen["worst_cluster_mae"]),
            "tie_tolerance_pct": float(tolerance_pct),
        })
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def alpha_tag(alpha: float) -> str:
    return f"{float(alpha):.6g}".replace(".", "p").replace("-", "m")


def job_id(model: str, cluster: str, method: str, alpha: float, seed: int) -> str:
    cluster_tag = re.sub(r"[^A-Za-z0-9_-]+", "_", str(cluster))
    return (
        f"{model}__cluster_{cluster_tag}__{method}"
        f"__alpha_{alpha_tag(alpha)}__seed_{int(seed)}"
    )


def job_dir_for(paths: Paths, phase: str, jid: str) -> Path:
    roots = {
        "smoke": paths.smoke_root / "jobs",
        "alpha_pilot": paths.alpha_root / "jobs",
        "screening": paths.screening_root / "jobs",
        "confirmatory": paths.confirmatory_root / "jobs",
    }
    return roots[phase] / jid


def make_job_spec(
    cfg: Mapping[str, Any],
    paths: Paths,
    anchor_row: Mapping[str, Any],
    cluster: str,
    companies_path: Path,
    phase: str,
    method: str,
    alpha: float,
    *,
    smoke: bool = False,
    export_only_from: Path | None = None,
    locked_lambdas: Mapping[str, float] | None = None,
    intentional_interrupt_once: bool = False,
) -> dict[str, Any]:
    model = str(anchor_row["model"])
    seed = int(anchor_row["seed"])
    jid = job_id(model, cluster, method, alpha, seed)
    max_steps = int(cfg["smoke"]["max_steps"] if smoke else cfg["training"]["max_steps_by_model"][model])
    spec = {
        "schema_version": 1,
        "job_id": jid,
        "queue_id": f"{phase}__{jid}",
        "phase": phase,
        "smoke": bool(smoke),
        "model": model,
        "cluster": str(cluster),
        "method": method,
        "alpha": float(alpha),
        "seed": seed,
        "history": int(anchor_row["history"]),
        "train_scheme": str(anchor_row["train_scheme"]),
        "global_ceiling": int(anchor_row["configured_ceiling"]),
        "global_model_state_path": str(anchor_row["model_state_path"]),
        "global_model_state_sha256": str(anchor_row["model_state_sha256"]),
        "global_prediction_path": str(anchor_row["partition_path"]),
        "global_prediction_sha256": str(anchor_row["partition_sha256"]),
        "cluster_companies_path": str(companies_path),
        "job_dir": str(job_dir_for(paths, phase, jid)),
        "adaptation_max_steps": max_steps,
        "learning_rate_multiplier": float(cfg["training"]["learning_rate_multiplier"][method]),
        "batch_profile": dict(cfg["training"]["batch_profile_initial"][model]),
        "monitor_start": cfg["temporal_split"]["monitor_start"],
        "monitor_end_exclusive": cfg["temporal_split"]["monitor_end_exclusive"],
        "selection_start": cfg["temporal_split"]["selection_start"],
        "selection_end_exclusive": cfg["temporal_split"]["selection_end_exclusive"],
        "confirmatory_start": cfg["temporal_split"]["confirmatory_start"],
        "confirmatory_end_exclusive": cfg["temporal_split"]["confirmatory_end_exclusive"],
        "save_confirmatory_bank": phase == "confirmatory",
        "delete_prediction_after_postprocess": (
            bool(cfg["retention"]["delete_screening_prediction_parquet_after_postprocess"])
            and phase in {"alpha_pilot", "screening", "smoke"}
        ),
        "export_only_from_model_state": str(export_only_from) if export_only_from else None,
        "intentional_interrupt_once": bool(intentional_interrupt_once),
        "intentional_interrupt_step": (
            int(cfg["smoke"]["intentional_interrupt_step"])
            if intentional_interrupt_once else None
        ),
        "checkpoint_interval_steps": (
            int(cfg["smoke"]["checkpoint_interval_steps"])
            if intentional_interrupt_once else int(cfg["training"]["checkpoint_interval_steps"])
        ),
        "2025_used": False,
    }
    if locked_lambdas:
        spec["lambda_fixed"] = float(locked_lambdas["lambda_fixed"])
        spec["lambda_hierarchical"] = float(locked_lambdas["lambda_hierarchical"])
    return spec


def enqueue_postprocess(paths: Paths, spec: Mapping[str, Any]) -> Path:
    paths.queue_pending.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "pending",
        "created_at": now_text(),
        "job_spec": dict(spec),
        "training_done_path": str(Path(spec["job_dir"]) / "TRAIN_DONE.json"),
        "adapted_prediction_path": str(Path(spec["job_dir"]) / "adapted_predictions.parquet"),
    }
    path = paths.queue_pending / f"{spec['queue_id']}.json"
    atomic_json(path, payload)
    return path


def deadline_reached(cfg: Mapping[str, Any]) -> bool:
    cutoff = pd.Timestamp(cfg["unattended"]["launch_cutoff_local"])
    return pd.Timestamp.now(tz=cutoff.tz) >= cutoff


def expected_job_counts(cfg: Mapping[str, Any]) -> dict[str, int]:
    models = len(cfg["contract"]["models"])
    clusters = int(cfg["contract"]["expected_clusters"])
    screening_seeds = len(cfg["contract"]["screening_seeds"])
    confirmatory_seeds = len(cfg["contract"]["confirmatory_seeds"])
    sentinels = len(set(cfg["l2sp"]["sentinel_cluster_roles"]))
    alphas = len(cfg["l2sp"]["alpha_grid"])
    return {
        "alpha_pilot": models * sentinels * alphas,
        "screening": models * clusters * screening_seeds * 3,
        "confirmatory": models * clusters * confirmatory_seeds,
    }


def build_protocol_payload(
    cfg: Mapping[str, Any],
    preflight_manifest: Mapping[str, Any],
    smoke_report: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "status": "manual_review_required",
        "created_at": now_text(),
        "stage": cfg["stage"],
        "purpose": cfg["purpose"],
        "stage07_contract": preflight_manifest["stage07_contract"],
        "primary_partition": cfg["contract"]["primary_partition"],
        "cluster_contract": preflight_manifest["cluster_contract"],
        "temporal_split": cfg["temporal_split"],
        "methods": cfg["methods"],
        "l2sp": cfg["l2sp"],
        "prediction_shrinkage": cfg["prediction_shrinkage"],
        "method_selection": cfg["method_selection"],
        "training": {
            "max_steps_by_model": cfg["training"]["max_steps_by_model"],
            "learning_rate_multiplier": cfg["training"]["learning_rate_multiplier"],
            "val_check_steps": cfg["training"]["val_check_steps"],
            "early_stop_patience_steps": cfg["training"]["early_stop_patience_steps"],
            "checkpoint_interval_steps": cfg["training"]["checkpoint_interval_steps"],
            "precision": cfg["training"]["precision"],
            "tf32": cfg["training"]["tf32"],
        },
        "resource_utilization": preflight_manifest["resource_profile"],
        "smoke_report": dict(smoke_report),
        "expected_job_counts": expected_job_counts(cfg),
        "unattended": cfg["unattended"],
        "selection_split": "2024_validation",
        "2025_loaded": False,
        "2025_predictions_created": False,
        "2025_forecast_errors_used": False,
        "automatic_next_stage": None,
        "next_after_result_approval": "09_alternative_k5_generalization",
    }
