from __future__ import annotations

import gc
import hashlib
import inspect
import json
import math
import os
import platform
import random
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


class Stage07Error(RuntimeError):
    """Raised when a locked Stage 07 contract is violated."""


def now_text() -> str:
    return datetime.now().isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise Stage07Error(f"JSON root is not an object: {path}")
    return value


def _unique_atomic_tmp(path: Path) -> Path:
    """Return a same-directory, process-unique temporary path."""
    token = uuid.uuid4().hex
    return path.parent / f".{path.name}.tmp.{os.getpid()}.{token}"


def _is_retryable_windows_file_error(exc: OSError) -> bool:
    winerror = getattr(exc, "winerror", None)
    # 5: access denied, 32: sharing violation, 33: lock violation.
    return isinstance(exc, PermissionError) or winerror in {5, 32, 33}


def _replace_with_retry(
    tmp: Path,
    path: Path,
    *,
    attempts: int = 16,
    initial_delay_seconds: float = 0.25,
    maximum_delay_seconds: float = 5.0,
) -> None:
    """Atomically replace *path*, tolerating transient Windows file locks."""
    if attempts < 1:
        raise ValueError("attempts must be at least one")

    delay = float(initial_delay_seconds)
    last_error: OSError | None = None
    for attempt in range(1, attempts + 1):
        try:
            os.replace(tmp, path)
            return
        except OSError as exc:
            if not _is_retryable_windows_file_error(exc):
                raise
            last_error = exc
            if attempt >= attempts:
                break
            print(
                f"[atomic-write] transient file lock for {path}; "
                f"retry {attempt}/{attempts - 1} in {delay:.2f}s "
                f"(winerror={getattr(exc, 'winerror', None)})",
                file=sys.stderr,
                flush=True,
            )
            gc.collect()
            time.sleep(delay)
            delay = min(maximum_delay_seconds, delay * 2.0)

    assert last_error is not None
    raise PermissionError(
        "Atomic replacement remained blocked after "
        f"{attempts} attempts: tmp={tmp}, target={path}, "
        f"last_error={last_error}"
    ) from last_error


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_atomic_tmp(path)
    try:
        with tmp.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp, path)
    except Exception:
        # Preserve a fully written temp file after a final sharing violation so
        # a retry or forensic inspection can recover it. Remove only empty or
        # partially written files when possible.
        if tmp.exists() and tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
        raise


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_text(
        path,
        json.dumps(
            dict(payload),
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
    )


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_atomic_tmp(path)
    try:
        frame.to_csv(tmp, index=False, encoding="utf-8-sig")
        # pandas closes the file before returning. Explicit GC is useful on
        # Windows when an engine briefly retains a file wrapper.
        gc.collect()
        _replace_with_retry(tmp, path)
    except Exception:
        if tmp.exists() and tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
        raise


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_atomic_tmp(path)
    try:
        frame.to_parquet(
            tmp,
            index=False,
            compression="snappy",
            engine="pyarrow",
        )
        # Force collection of transient PyArrow/Pandas wrappers before the
        # Windows rename. The writer itself has already been closed.
        gc.collect()
        _replace_with_retry(tmp, path)
    except Exception:
        if tmp.exists() and tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
        raise

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_id(series: pd.Series) -> pd.Series:
    if pd.api.types.is_integer_dtype(series.dtype):
        out = series.astype("Int64").astype("string")
    elif pd.api.types.is_float_dtype(series.dtype):
        non_null = series.dropna()
        if not ((non_null % 1) == 0).all():
            raise Stage07Error("Company identifiers contain non-integer float values")
        out = series.astype("Int64").astype("string")
    else:
        out = series.astype("string").str.strip()
    bad = out.isna() | out.eq("") | out.str.lower().isin({"nan", "none", "<na>"})
    if bad.any():
        raise Stage07Error(f"Invalid company identifiers: {int(bad.sum())}")
    # The locked JEET company key is six digits. Preserve nonnumeric identifiers
    # unchanged for defensive compatibility, but restore leading zeroes whenever
    # the source reader inferred a numeric dtype.
    numeric = out.str.fullmatch(r"\d+")
    out = out.copy()
    out.loc[numeric] = out.loc[numeric].str.zfill(6)
    return out


def detect_column(columns: Iterable[str], candidates: Sequence[str], context: str) -> str:
    available = set(columns)
    for candidate in candidates:
        if candidate in available:
            return candidate
    raise Stage07Error(
        f"Cannot find {context} column. candidates={list(candidates)} available={sorted(available)}"
    )


def coerce_bool(series: pd.Series, name: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series.dtype):
        if series.isna().any():
            raise Stage07Error(f"{name} contains null")
        return series.astype(bool)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and numeric.isin([0, 1]).all():
        return numeric.astype("int8").astype(bool)
    mapping = {
        "true": True,
        "false": False,
        "t": True,
        "f": False,
        "yes": True,
        "no": False,
        "y": True,
        "n": False,
        "1": True,
        "0": False,
    }
    text = series.astype("string").str.strip().str.lower()
    mapped = text.map(mapping)
    if mapped.isna().any():
        examples = sorted(text[mapped.isna()].dropna().unique().tolist())[:10]
        raise Stage07Error(f"Cannot coerce {name} to bool. examples={examples}")
    return mapped.astype(bool)


@dataclass(frozen=True)
class Paths:
    project_root: Path
    data_root: Path
    python_exe: Path
    output_root: Path
    audit_root: Path
    results_root: Path
    stage06f_approval: Path
    membership: Path
    protocol_proposal: Path
    protocol_approval: Path
    final_proposal: Path
    final_approval: Path

    @property
    def panel_root(self) -> Path:
        return self.output_root / "10_panels"

    @property
    def job_root(self) -> Path:
        return self.output_root / "jobs"

    @property
    def stage_state_root(self) -> Path:
        return self.output_root / "_stage_state"

    @property
    def job_spec_root(self) -> Path:
        return self.output_root / "_job_specs"

    @property
    def attempt_root(self) -> Path:
        return self.output_root / "_attempts"

    @property
    def selected_root(self) -> Path:
        return self.output_root / "60_selection"

    @property
    def bank_root(self) -> Path:
        return self.output_root / "90_validation_bank"


def resolve_paths(cfg: Mapping[str, Any], smoke: bool = False) -> Paths:
    suffix = "_smoke" if smoke else ""
    output_root = Path(str(cfg["output_root"]) + suffix)
    audit_root = Path(str(cfg["audit_root"]) + suffix)
    results_root = Path(str(cfg["results_root"]) + suffix)
    return Paths(
        project_root=Path(cfg["project_root"]),
        data_root=Path(cfg["data_root"]),
        python_exe=Path(cfg["python_exe"]),
        output_root=output_root,
        audit_root=audit_root,
        results_root=results_root,
        stage06f_approval=Path(cfg["stage06f_approval"]),
        membership=Path(cfg["stage06b_membership"]),
        protocol_proposal=audit_root / "00_protocol" / "stage07a_adaptive_protocol_proposal.json",
        protocol_approval=audit_root / "00_protocol" / "stage07a_adaptive_protocol_approved.json",
        final_proposal=audit_root / "80_review" / "stage07_adaptive_global_proposal.json",
        final_approval=audit_root / "80_review" / "stage07_adaptive_global_approved.json",
    )


def selected_runtime(cfg: Mapping[str, Any], smoke: bool) -> dict[str, Any]:
    """Compatibility view used by panel construction.

    Adaptive v2 no longer has one global ``seeds`` or ``max_steps`` field.
    Keep this compact view so the panel cache can select the smoke cohort
    without accidentally referring to the retired v1 configuration.
    """
    if not smoke:
        groups = adaptive_seed_groups(cfg)
        return {
            "models": list(cfg["models"]),
            "histories": [int(x) for x in cfg["histories"]],
            "seeds": list(groups["all"]),
            "max_steps": int(cfg["adaptive_ceiling"]["screening_cap"]),
            "series_count": None,
            "validation_days": None,
        }
    s = cfg["smoke"]
    return {
        "models": list(s["models"]),
        "histories": [int(x) for x in s["histories"]],
        "seeds": [int(x) for x in s["seeds"]],
        "max_steps": int(s["screening_cap"]),
        "series_count": int(s["series_count"]),
        "validation_days": int(s["validation_days"]),
    }


def validate_test_seal(cfg: Mapping[str, Any]) -> None:
    seal = cfg.get("test_seal", {})
    forbidden = {
        key: seal.get(key)
        for key in (
            "load_2025_hourly_data",
            "generate_2025_predictions",
            "use_2025_forecast_errors",
            "use_2025_for_history_selection",
            "use_2025_for_train_scheme_selection",
        )
        if bool(seal.get(key))
    }
    if forbidden:
        raise Stage07Error(f"Stage 07 test seal violation: {forbidden}")
    hourly_years = {int(x) for x in cfg.get("hourly_files", {}).keys()}
    if 2025 in hourly_years:
        raise Stage07Error("Stage 07 config must not contain a 2025 hourly file")


def verify_sha(path: Path, expected: str | None, label: str) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    actual = sha256_file(path)
    if expected and actual.lower() != str(expected).lower():
        raise Stage07Error(
            f"{label} SHA mismatch\nexpected={expected}\nactual={actual}\npath={path}"
        )
    return {"path": str(path), "sha256": actual, "sha256_match": True}


def validate_stage06f_approval(cfg: Mapping[str, Any], paths: Paths) -> dict[str, Any]:
    approval = read_json(paths.stage06f_approval)
    if approval.get("status") != "approved":
        raise Stage07Error("Stage 06F approval status is not approved")
    if approval.get("primary_window_policy") != cfg["primary_window_policy"]:
        raise Stage07Error("Primary window policy differs from Stage 06F approval")
    expected_histories = [int(x) for x in approval.get("eligible_histories_for_stage07", [])]
    if expected_histories != [int(x) for x in cfg["histories"]]:
        raise Stage07Error(
            f"History candidates differ from Stage 06F approval: {expected_histories}"
        )
    approved_schemes = set(approval.get("development_train_scheme_candidates", []))
    configured_schemes = set(cfg["train_schemes"])
    if configured_schemes != approved_schemes:
        raise Stage07Error(
            f"Train schemes differ from Stage 06F approval: approved={approved_schemes} configured={configured_schemes}"
        )
    if approval.get("window_bank_contains_targets") is not False:
        raise Stage07Error("Stage 06F window-bank target seal is not confirmed")
    if bool(approval.get("2025_forecast_errors_used")):
        raise Stage07Error("Stage 06F approval reports 2025 forecast errors were used")
    validation_path = Path(approval["validation_window_bank_path"])
    development_path = Path(approval["development_window_bank_path"])
    validation_hash = verify_sha(
        validation_path,
        approval.get("validation_window_bank_sha256"),
        "Stage 06F validation window bank",
    )
    development_hash = verify_sha(
        development_path,
        approval.get("development_window_bank_sha256"),
        "Stage 06F development window bank",
    )
    return {
        "approval_path": str(paths.stage06f_approval),
        "approval_sha256": sha256_file(paths.stage06f_approval),
        "primary_partition": approval.get("primary_partition"),
        "primary_window_policy": approval.get("primary_window_policy"),
        "validation_window_bank": validation_hash,
        "development_window_bank": development_hash,
        "forecast_group_count": 666,
    }


def load_forecast_companies(membership_path: Path) -> list[str]:
    if not membership_path.exists():
        raise FileNotFoundError(membership_path)
    frame = pd.read_parquet(membership_path)
    id_col = detect_column(
        frame.columns,
        ("company_code", "unique_id", "company_id", "company_cd"),
        "company id",
    )
    flag_col = detect_column(
        frame.columns,
        (
            "locked_primary_forecast_population",
            "prospective_history_valid",
            "is_primary_forecast_company",
        ),
        "primary forecast membership flag",
    )
    ids = normalize_id(frame[id_col])
    flags = coerce_bool(frame[flag_col], flag_col)
    selected = sorted(ids[flags].unique().tolist())
    if len(selected) != 666:
        raise Stage07Error(f"Expected 666 forecast companies, found {len(selected)}")
    return selected


def load_hourly_source(path: Path, company_set: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    raw = pd.read_parquet(path)
    id_col = detect_column(
        raw.columns,
        ("company_code", "unique_id", "company_id", "company_cd"),
        "hourly company id",
    )
    ds_col = detect_column(raw.columns, ("ds", "datetime", "timestamp"), "timestamp")
    y_col = detect_column(raw.columns, ("y", "power", "energy", "value"), "target")
    frame = pd.DataFrame(
        {
            "unique_id": normalize_id(raw[id_col]),
            "ds": pd.to_datetime(raw[ds_col], errors="coerce"),
            "y": pd.to_numeric(raw[y_col], errors="coerce"),
        }
    )
    frame = frame[frame["unique_id"].isin(company_set)].copy()
    if frame["ds"].isna().any():
        raise Stage07Error(f"Invalid timestamps in {path}: {int(frame['ds'].isna().sum())}")
    frame["ds"] = frame["ds"].dt.tz_localize(None).dt.floor("h")
    duplicated = frame.duplicated(["unique_id", "ds"], keep=False)
    if duplicated.any():
        examples = frame.loc[duplicated, ["unique_id", "ds"]].head(10).to_dict("records")
        raise Stage07Error(f"Duplicate company-hour rows in {path}: examples={examples}")
    return frame.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def regularize_year(
    raw: pd.DataFrame,
    companies: Sequence[str],
    year: int,
) -> pd.DataFrame:
    start = pd.Timestamp(year=year, month=1, day=1, hour=0)
    end = pd.Timestamp(year=year, month=12, day=31, hour=23)
    expected_hours = pd.date_range(start, end, freq="h")
    raw_year = raw[(raw["ds"] >= start) & (raw["ds"] <= end)].copy()
    pieces: list[pd.DataFrame] = []
    for company in companies:
        group = raw_year.loc[raw_year["unique_id"].eq(company), ["ds", "y"]].set_index("ds")
        aligned = group.reindex(expected_hours)
        observed = aligned["y"].notna().to_numpy(dtype=np.uint8)
        y = aligned["y"].fillna(0.0).to_numpy(dtype=np.float32)
        pieces.append(
            pd.DataFrame(
                {
                    "unique_id": company,
                    "ds": expected_hours,
                    "y": y,
                    "available_mask": observed,
                }
            )
        )
    out = pd.concat(pieces, ignore_index=True)
    expected_rows = len(companies) * len(expected_hours)
    if len(out) != expected_rows:
        raise Stage07Error(f"Regularized row count mismatch for {year}")
    return out


def build_panel_cache(
    cfg: Mapping[str, Any],
    paths: Paths,
    smoke: bool,
    overwrite: bool = False,
) -> dict[str, Any]:
    runtime = selected_runtime(cfg, smoke)
    all_companies = load_forecast_companies(paths.membership)
    companies = all_companies[: runtime["series_count"]] if smoke else all_companies
    company_set = set(companies)
    paths.panel_root.mkdir(parents=True, exist_ok=True)
    year_manifests: list[dict[str, Any]] = []
    for year_text, path_text in sorted(cfg["hourly_files"].items(), key=lambda x: int(x[0])):
        year = int(year_text)
        output = paths.panel_root / f"panel_{year}.parquet"
        if overwrite or not output.exists():
            raw = load_hourly_source(Path(path_text), company_set)
            panel = regularize_year(raw, companies, year)
            atomic_parquet(output, panel)
        panel = pd.read_parquet(output, columns=["unique_id", "ds", "available_mask"])
        unique_ids = panel["unique_id"].astype(str).nunique()
        expected_hours = 8784 if pd.Timestamp(year=year, month=12, day=31).is_leap_year else 8760
        expected_rows = len(companies) * expected_hours
        if len(panel) != expected_rows or unique_ids != len(companies):
            raise Stage07Error(
                f"Cached panel failed validation for {year}: rows={len(panel)}/{expected_rows}, ids={unique_ids}/{len(companies)}"
            )
        year_manifests.append(
            {
                "year": year,
                "path": str(output),
                "sha256": sha256_file(output),
                "rows": int(len(panel)),
                "companies": int(unique_ids),
                "observed_fraction": float(panel["available_mask"].mean()),
            }
        )
    company_path = paths.panel_root / "forecast_companies.parquet"
    atomic_parquet(company_path, pd.DataFrame({"unique_id": companies}))
    manifest = {
        "status": "success",
        "created_at": now_text(),
        "smoke": smoke,
        "company_count": len(companies),
        "company_list_path": str(company_path),
        "company_list_sha256": sha256_file(company_path),
        "years": year_manifests,
        "2025_loaded": False,
        "missing_target_storage": "y is zero-filled only where available_mask=0; available_mask controls loss/window eligibility",
        "target_imputation": "none",
    }
    atomic_json(paths.audit_root / "10_panels" / "panel_manifest.json", manifest)
    return manifest


def load_panel_for_job(
    cfg: Mapping[str, Any],
    paths: Paths,
    train_scheme: str,
    smoke: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = [int(x) for x in cfg["train_schemes"][train_scheme]]
    train_frames = [pd.read_parquet(paths.panel_root / f"panel_{year}.parquet") for year in years]
    train = pd.concat(train_frames, ignore_index=True)
    valid = pd.read_parquet(paths.panel_root / f"panel_{int(cfg['validation_year'])}.parquet")
    if smoke:
        days = int(cfg["smoke"]["validation_days"])
        cutoff = valid["ds"].min() + pd.Timedelta(days=days) - pd.Timedelta(hours=1)
        valid = valid[valid["ds"] <= cutoff].copy()
    return train, valid


def environment_manifest() -> dict[str, Any]:
    packages: dict[str, Any] = {}
    try:
        from importlib.metadata import PackageNotFoundError, version

        for name in ("torch", "pytorch-lightning", "neuralforecast", "numpy", "pandas", "pyarrow"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
    except Exception:
        pass
    cuda_available = False
    gpu = None
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        gpu = torch.cuda.get_device_name(0) if cuda_available else None
    except Exception:
        pass
    return {
        "created_at": now_text(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "cuda_available": cuda_available,
        "gpu": gpu,
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        import pytorch_lightning as pl

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        pl.seed_everything(seed, workers=True)
    except Exception:
        pass


def model_class(model_name: str):
    from neuralforecast.models import DLinear, NBEATS, NHITS, NLinear, PatchTST, TSMixer, TiDE, iTransformer

    classes = {
        "dlinear": DLinear,
        "nlinear": NLinear,
        "tide": TiDE,
        "tsmixer": TSMixer,
        "itransformer": iTransformer,
        "patchtst": PatchTST,
        "nbeats": NBEATS,
        "nhits": NHITS,
    }
    if model_name not in classes:
        raise Stage07Error(f"Unknown model: {model_name}")
    return classes[model_name]


def constructor_accepts(cls: type, name: str) -> bool:
    sig = inspect.signature(cls.__init__)
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def build_model(
    cfg: Mapping[str, Any],
    model_name: str,
    history: int,
    seed: int,
    max_steps: int,
    n_series: int,
    callbacks: Sequence[Any],
    alias: str,
):
    from neuralforecast.losses.pytorch import MAE

    cls = model_class(model_name)
    common: dict[str, Any] = {
        "h": int(cfg["horizon"]),
        "input_size": int(history),
        "loss": MAE(),
        "valid_loss": MAE(),
        "max_steps": int(max_steps),
        "learning_rate": float(cfg["learning_rates"][model_name]),
        "val_check_steps": int(cfg["val_check_steps"]),
        "early_stop_patience_steps": int(cfg["early_stop_patience_steps"]),
        "batch_size": int(cfg["batch_size"]),
        "valid_batch_size": int(cfg["valid_batch_size"]),
        "windows_batch_size": int(cfg["windows_batch_size"]),
        "inference_windows_batch_size": int(cfg["inference_windows_batch_size"]),
        "scaler_type": str(cfg["scaler_type"]),
        "random_seed": int(seed),
        "drop_last_loader": bool(cfg["drop_last_loader"]),
        "training_data_availability_threshold": [
            float(cfg["masked_history_min_fraction"]),
            float(cfg["target_availability_fraction"]),
        ],
        "alias": alias,
        "accelerator": str(cfg["accelerator"]),
        "devices": int(cfg["devices"]),
        "precision": str(cfg["precision"]),
        "enable_progress_bar": bool(cfg["enable_progress_bar"]),
        "enable_model_summary": bool(cfg["enable_model_summary"]),
        "logger": False,
        "callbacks": list(callbacks),
        "enable_checkpointing": True,
        "num_sanity_val_steps": 0,
        "dataloader_kwargs": {"num_workers": int(cfg["num_workers_loader"])},
    }
    schedule = cfg.get("fixed_lr_schedule", {})
    if str(schedule.get("kind", "none")).lower() == "step":
        import torch
        common["lr_scheduler"] = torch.optim.lr_scheduler.StepLR
        common["lr_scheduler_kwargs"] = {
            "step_size": int(schedule["step_size"]),
            "gamma": float(schedule["gamma"]),
        }
        common["num_lr_decays"] = 0
    else:
        common["num_lr_decays"] = 0
    if model_name in {"tsmixer", "itransformer"}:
        common["n_series"] = int(n_series)
    specific: dict[str, Any] = {}
    if model_name == "patchtst":
        specific.update(
            {
                "patch_len": 24,
                "stride": 12,
                "encoder_layers": 3,
                "n_heads": 8,
                "hidden_size": 128,
                "linear_hidden_size": 256,
            }
        )
    elif model_name == "itransformer":
        specific.update({"hidden_size": 128, "n_heads": 8, "e_layers": 2})
    elif model_name == "nhits":
        specific.update(
            {
                "n_blocks": [1, 1, 1],
                "mlp_units": 3 * [[512, 512]],
                "n_pool_kernel_size": [2, 2, 1],
                "n_freq_downsample": [4, 2, 1],
            }
        )
    kwargs = {**common, **specific}
    sig = inspect.signature(cls.__init__)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    trainer_kwargs = {
        "accelerator", "devices", "precision", "enable_progress_bar",
        "enable_model_summary", "logger", "callbacks", "deterministic",
        "enable_checkpointing", "num_sanity_val_steps",
    }
    used = {
        k: v
        for k, v in kwargs.items()
        if k in sig.parameters or (has_var_kw and k in trainer_kwargs)
    }
    dropped = sorted(set(kwargs) - set(used))
    if "training_data_availability_threshold" in dropped:
        raise Stage07Error(
            f"{model_name} does not support training_data_availability_threshold; masked policy cannot be enforced"
        )
    model = cls(**used)
    tide_correction = "none"
    if model_name == "tide":
        temporal_decoder = getattr(model, "temporal_decoder", None)
        if temporal_decoder is not None and hasattr(temporal_decoder, "layernorm"):
            layernorm = getattr(temporal_decoder, "layernorm")
            if layernorm is True or layernorm is not False:
                try:
                    setattr(temporal_decoder, "layernorm", False)
                    tide_correction = "disable_scalar_temporal_decoder_layernorm"
                except Exception:
                    tide_correction = "layernorm_present_but_not_modified"
    return model, {
        "constructor": f"{cls.__module__}.{cls.__name__}",
        "used_kwargs": sorted(used),
        "dropped_kwargs": dropped,
        "tide_correction": tide_correction,
    }


def array_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = np.isfinite(y) & np.isfinite(yhat)
    if not mask.any():
        return {"n": 0, "mae": math.nan, "rmse": math.nan, "smape": math.nan}
    y = y[mask]
    yhat = yhat[mask]
    error = yhat - y
    denom = np.abs(y) + np.abs(yhat)
    smape = np.where(denom > 0, 200.0 * np.abs(error) / denom, 0.0)
    return {
        "n": int(mask.sum()),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "smape": float(np.mean(smape)),
    }


def canonicalize_validation_bank(
    approval: Mapping[str, Any],
    history: int,
    policy: str,
    smoke: bool,
    smoke_days: int | None,
) -> pd.DataFrame:
    path = Path(approval["validation_window_bank_path"])
    frame = pd.read_parquet(path)
    id_col = detect_column(
        frame.columns,
        ("company_code", "unique_id", "company_id"),
        "validation-bank company id",
    )
    cutoff_col = detect_column(
        frame.columns,
        ("cutoff", "target_start", "forecast_origin", "origin_ds", "ds"),
        "validation-bank cutoff",
    )
    history_col = detect_column(
        frame.columns,
        ("history_hours", "history", "input_size"),
        "validation-bank history",
    )
    out = pd.DataFrame(
        {
            "unique_id": normalize_id(frame[id_col]),
            "approved_cutoff": pd.to_datetime(frame[cutoff_col], errors="coerce").dt.tz_localize(None),
            "history_hours": pd.to_numeric(frame[history_col], errors="coerce").astype("Int64"),
        }
    )
    if "window_policy" in frame.columns:
        out["window_policy"] = frame["window_policy"].astype(str)
    else:
        out["window_policy"] = policy
    eligibility_cols = [
        c
        for c in ("eligible", "is_eligible", "approved", "selected", policy)
        if c in frame.columns
    ]
    if eligibility_cols:
        out["eligible"] = coerce_bool(frame[eligibility_cols[0]], eligibility_cols[0])
    else:
        out["eligible"] = True
    out = out[
        out["eligible"]
        & out["history_hours"].eq(int(history))
        & out["window_policy"].eq(policy)
    ].copy()
    out = out[out["approved_cutoff"].dt.year.eq(2024)]
    if smoke and smoke_days:
        start = out["approved_cutoff"].min()
        out = out[out["approved_cutoff"] < start + pd.Timedelta(days=int(smoke_days))]
    out = out[["unique_id", "approved_cutoff"]].drop_duplicates().sort_values(
        ["unique_id", "approved_cutoff"]
    )
    if out.empty:
        raise Stage07Error(
            f"No approved validation windows for history={history}, policy={policy}"
        )
    return out.reset_index(drop=True)


def align_prediction_cutoffs(
    prediction: pd.DataFrame,
    approved: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    prediction = prediction.copy()
    approved = approved.copy()

    prediction["unique_id"] = normalize_id(prediction["unique_id"])
    prediction["cutoff"] = pd.to_datetime(
        prediction["cutoff"], errors="coerce"
    ).dt.tz_localize(None)

    approved["unique_id"] = normalize_id(approved["unique_id"])
    approved["approved_cutoff"] = pd.to_datetime(
        approved["approved_cutoff"], errors="coerce"
    ).dt.tz_localize(None)

    prediction_cutoffs = (
        prediction[["unique_id", "cutoff"]]
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
    )
    approved_all = (
        approved[["unique_id", "approved_cutoff"]]
        .dropna()
        .drop_duplicates()
        .reset_index(drop=True)
    )
    if prediction_cutoffs.empty:
        raise Stage07Error("Prediction cutoff table is empty")
    if approved_all.empty:
        raise Stage07Error("Approved validation cutoff table is empty")

    # Smoke mode intentionally predicts only a small company cohort. Measure
    # coverage against approved cutoffs for the companies actually present in
    # the prediction. In full mode the prediction scope is the complete
    # forecast population, so the same 95% scientific gate remains strict.
    prediction_ids = set(prediction_cutoffs["unique_id"].astype(str))
    approved_scope = approved_all[
        approved_all["unique_id"].astype(str).isin(prediction_ids)
    ].copy()
    if approved_scope.empty:
        raise Stage07Error(
            "No Stage 06F approved validation cutoffs overlap the prediction company scope"
        )

    approved_keys = set(
        zip(approved_scope["unique_id"], approved_scope["approved_cutoff"])
    )
    best: tuple[int, int] | None = None
    for offset in (-1, 0, 1):
        shifted = prediction_cutoffs["cutoff"] + pd.Timedelta(hours=offset)
        count = sum(
            (uid, cutoff) in approved_keys
            for uid, cutoff in zip(prediction_cutoffs["unique_id"], shifted)
        )
        if best is None or count > best[1]:
            best = (offset, count)

    assert best is not None
    offset, matched = best
    prediction["approved_cutoff"] = (
        prediction["cutoff"] + pd.Timedelta(hours=offset)
    )
    merged = prediction.merge(
        approved_scope,
        on=["unique_id", "approved_cutoff"],
        how="inner",
        validate="many_to_one",
    )

    approved_scope_count = int(len(approved_scope))
    covered = int(
        merged[["unique_id", "approved_cutoff"]]
        .drop_duplicates()
        .shape[0]
    )
    coverage = covered / approved_scope_count if approved_scope_count else 0.0

    if coverage < 0.95:
        raise Stage07Error(
            "Validation cutoff alignment coverage too low within prediction "
            f"company scope: {coverage:.4f}, offset={offset}h, "
            f"covered={covered}, approved_scope={approved_scope_count}, "
            f"prediction_companies={len(prediction_ids)}"
        )

    return merged, {
        "cutoff_offset_hours": int(offset),
        "raw_match_cutoffs": int(matched),
        "prediction_cutoffs": int(len(prediction_cutoffs)),
        "prediction_companies": int(len(prediction_ids)),
        "approved_companies_all": int(approved_all["unique_id"].nunique()),
        "approved_companies_in_prediction_scope": int(
            approved_scope["unique_id"].nunique()
        ),
        "approved_cutoffs_all": int(len(approved_all)),
        "approved_cutoffs_in_prediction_scope": approved_scope_count,
        "covered_cutoffs": covered,
        "approved_cutoff_coverage": float(coverage),
        "alignment_scope": "approved_cutoffs_for_prediction_companies",
    }

def prediction_column(frame: pd.DataFrame, alias: str) -> str:
    if alias in frame.columns:
        return alias
    excluded = {"unique_id", "ds", "cutoff", "y", "available_mask"}
    candidates = [
        c
        for c in frame.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(frame[c])
    ]
    if len(candidates) != 1:
        raise Stage07Error(f"Cannot identify prediction column: alias={alias}, candidates={candidates}")
    return candidates[0]


def job_id(model: str, history: int, seed: int, train_scheme: str, max_steps: int) -> str:
    return f"{model}__h{int(history):03d}__s{int(seed)}__{train_scheme}__b{int(max_steps)}"


def job_dir(paths: Paths, model: str, history: int, seed: int, train_scheme: str, max_steps: int) -> Path:
    return paths.job_root / train_scheme / model / f"history_{history}h" / f"seed_{seed}" / f"steps_{max_steps}"


def job_complete(path: Path) -> bool:
    required = (
        path / "DONE.json",
        path / "result.json",
        path / "metrics_valid.csv",
        path / "best_validation_state.pt",
        path / "model_state.pt",
    )
    if not all(p.exists() for p in required):
        return False
    try:
        done = read_json(path / "DONE.json")
        result = read_json(path / "result.json")
    except Exception:
        return False
    return bool(
        done.get("status") == "success"
        and result.get("evaluation_weight_source") == "best_validation_checkpoint"
        and result.get("2025_used") is False
    )


def archive_incomplete_attempt(path: Path) -> int:
    path.mkdir(parents=True, exist_ok=True)
    attempt_file = path / "attempt_count.json"
    attempt = 0
    if attempt_file.exists():
        try:
            attempt = int(read_json(attempt_file).get("attempt", 0))
        except Exception:
            attempt = 0
    attempt += 1
    archive = path / "_attempt_archive" / f"attempt_{attempt:02d}"
    archive.mkdir(parents=True, exist_ok=True)
    for name in (
        "RUNNING.json",
        "FAILED.json",
        "ERROR.txt",
        "worker.log",
        "training_audit.json",
        "best_validation_state.pt",
        "model_state.pt",
        "metrics_valid.csv",
        "horizon_valid.csv",
        "predictions_valid.parquet",
        "result.json",
    ):
        src = path / name
        if src.exists():
            destination = archive / name
            try:
                shutil.move(str(src), str(destination))
            except Exception:
                pass
    atomic_json(attempt_file, {"attempt": attempt, "updated_at": now_text()})
    return attempt


def stage_marker(paths: Paths, stage: str) -> Path:
    return paths.stage_state_root / stage / "DONE.json"


def mark_stage(paths: Paths, stage: str, payload: Mapping[str, Any]) -> None:
    atomic_json(
        stage_marker(paths, stage),
        {"stage": stage, "status": "success", "finished_at": now_text(), **dict(payload)},
    )


def stage_is_done(paths: Paths, stage: str) -> bool:
    marker = stage_marker(paths, stage)
    if not marker.exists():
        return False
    try:
        return read_json(marker).get("status") == "success"
    except Exception:
        return False


def select_history(
    results: pd.DataFrame,
    tolerance_pct: float,
    prefer_shorter: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model, group in results.groupby("model", observed=True):
        summary = (
            group.groupby(["model", "history", "train_scheme"], observed=True)
            .agg(
                mean_mae=("valid_mae", "mean"),
                std_mae=("valid_mae", "std"),
                mean_rmse=("valid_rmse", "mean"),
                seeds=("seed", "nunique"),
            )
            .reset_index()
        )
        best_mae = float(summary["mean_mae"].min())
        threshold = best_mae * (1.0 + float(tolerance_pct) / 100.0)
        candidates = summary[summary["mean_mae"] <= threshold].copy()
        candidates = candidates.sort_values(
            ["history", "mean_mae"] if prefer_shorter else ["mean_mae", "history"]
        )
        chosen = candidates.iloc[0]
        rows.append(
            {
                "model": model,
                "selected_history": int(chosen["history"]),
                "history_selection_train_scheme": str(chosen["train_scheme"]),
                "mean_valid_mae": float(chosen["mean_mae"]),
                "std_valid_mae": float(chosen["std_mae"]) if pd.notna(chosen["std_mae"]) else math.nan,
                "seeds": int(chosen["seeds"]),
                "tie_tolerance_pct": float(tolerance_pct),
                "tie_candidate_count": int(len(candidates)),
            }
        )
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def select_train_scheme(
    results: pd.DataFrame,
    selected_histories: pd.DataFrame,
    tolerance_pct: float,
    prefer_recent: bool,
) -> pd.DataFrame:
    merged = results.merge(
        selected_histories[["model", "selected_history"]],
        left_on=["model", "history"],
        right_on=["model", "selected_history"],
        how="inner",
    )
    rows: list[dict[str, Any]] = []
    for model, group in merged.groupby("model", observed=True):
        summary = (
            group.groupby("train_scheme", observed=True)
            .agg(
                mean_mae=("valid_mae", "mean"),
                std_mae=("valid_mae", "std"),
                mean_rmse=("valid_rmse", "mean"),
                seeds=("seed", "nunique"),
            )
            .reset_index()
        )
        best_mae = float(summary["mean_mae"].min())
        threshold = best_mae * (1.0 + float(tolerance_pct) / 100.0)
        candidates = summary[summary["mean_mae"] <= threshold].copy()
        if prefer_recent and "recent_2023" in candidates["train_scheme"].tolist():
            chosen = candidates[candidates["train_scheme"].eq("recent_2023")].sort_values("mean_mae").iloc[0]
        else:
            chosen = candidates.sort_values(["mean_mae", "train_scheme"]).iloc[0]
        history = int(selected_histories.loc[selected_histories["model"].eq(model), "selected_history"].iloc[0])
        rows.append(
            {
                "model": model,
                "selected_history": history,
                "selected_train_scheme": str(chosen["train_scheme"]),
                "mean_valid_mae": float(chosen["mean_mae"]),
                "std_valid_mae": float(chosen["std_mae"]) if pd.notna(chosen["std_mae"]) else math.nan,
                "mean_valid_rmse": float(chosen["mean_rmse"]),
                "seeds": int(chosen["seeds"]),
                "tie_tolerance_pct": float(tolerance_pct),
                "tie_candidate_count": int(len(candidates)),
            }
        )
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def build_protocol_payload(
    cfg: Mapping[str, Any],
    paths: Paths,
    smoke: bool,
    prerequisite: Mapping[str, Any],
) -> dict[str, Any]:
    runtime = selected_runtime(cfg, smoke)
    return {
        "status": "manual_review_required",
        "created_at": now_text(),
        "stage": "07A",
        "purpose": "lock validation-only global-model development before primary cluster adaptation",
        "stage06f_contract": dict(prerequisite),
        "run_mode": "smoke" if smoke else "full",
        "models": runtime["models"],
        "history_candidates": runtime["histories"],
        "seeds": runtime["seeds"],
        "max_steps": runtime["max_steps"],
        "history_selection_design": {
            "train_scheme": cfg["history_selection_train_scheme"],
            "grid": "all models x all histories x all five seeds",
            "selection_metric": "2024 approved-window MAE averaged over seeds",
            "tie_rule": f"within {cfg['history_selection_tie_tolerance_pct']}% choose shorter history",
        },
        "train_scheme_selection_design": {
            "comparison": "recent_2023 versus history_2020_2023 at each model's selected history",
            "selection_metric": "2024 approved-window MAE averaged over the same five seeds",
            "tie_rule": f"within {cfg['train_scheme_tie_tolerance_pct']}% prefer recent_2023",
        },
        "window_policy": cfg["primary_window_policy"],
        "training_data_availability_threshold": [
            cfg["masked_history_min_fraction"],
            cfg["target_availability_fraction"],
        ],
        "target_imputation": "none; zero is storage-only when available_mask=0",
        "best_checkpoint_policy": "atomic validation-best state; strict reload before metrics and checkpoint export",
        "resume_policy": {
            "unit": "one model-history-seed-train-scheme process",
            "completed_jobs": "skipped by DONE.json and required-file validation",
            "incomplete_job_after_python_failure": "automatically relaunched and restarted from the beginning of that job",
            "powershell_watchdog": True,
            "optional_windows_logon_task": True,
        },
        "2025_loaded": False,
        "2025_predictions_created": False,
        "2025_forecast_errors_used": False,
        "next_after_approval": "07B_global_training_and_07C_validation_prediction_bank",
    }


# =============================================================================
# Stage 07 adaptive-v2 helpers
# =============================================================================

def adaptive_seed_groups(cfg: Mapping[str, Any]) -> dict[str, list[int]]:
    groups = {
        "pilot": [int(cfg["seed_groups"]["pilot"])],
        "screening": [int(x) for x in cfg["seed_groups"]["screening"]],
        "history_confirmation": [int(x) for x in cfg["seed_groups"]["history_confirmation"]],
        "canonical_completion": [int(x) for x in cfg["seed_groups"]["canonical_completion"]],
        "confirmatory": [int(x) for x in cfg["seed_groups"]["confirmatory"]],
    }
    all_seeds: list[int] = []
    for key in ("screening", "history_confirmation", "canonical_completion", "confirmatory"):
        all_seeds.extend(groups[key])
    if len(all_seeds) != len(set(all_seeds)):
        raise Stage07Error(f"Stage 07 adaptive seeds are not unique: {all_seeds}")
    if groups["pilot"][0] not in groups["screening"]:
        raise Stage07Error("Pilot seed must also be a screening seed for result reuse")
    groups["gate"] = groups["screening"] + groups["history_confirmation"]
    groups["all"] = all_seeds
    return groups


def adaptive_runtime(cfg: Mapping[str, Any], smoke: bool) -> dict[str, Any]:
    groups = adaptive_seed_groups(cfg)
    if not smoke:
        return {
            "models": list(cfg["models"]),
            "histories": [int(x) for x in cfg["histories"]],
            "seed_groups": groups,
            "series_count": None,
            "validation_days": None,
            "pilot_caps": [int(x) for x in cfg["adaptive_ceiling"]["pilot_caps"]],
            "screening_cap": int(cfg["adaptive_ceiling"]["screening_cap"]),
        }
    scfg = cfg["smoke"]
    smoke_groups = {
        "pilot": [int(scfg["seeds"][0])],
        "screening": [int(x) for x in scfg["seeds"]],
        "history_confirmation": [],
        "canonical_completion": [],
        "confirmatory": [],
        "gate": [int(x) for x in scfg["seeds"]],
        "all": [int(x) for x in scfg["seeds"]],
    }
    return {
        "models": list(scfg["models"]),
        "histories": [int(x) for x in scfg["histories"]],
        "seed_groups": smoke_groups,
        "series_count": int(scfg["series_count"]),
        "validation_days": int(scfg["validation_days"]),
        "pilot_caps": [int(x) for x in scfg["pilot_caps"]],
        "screening_cap": int(scfg["screening_cap"]),
    }


def adaptive_job_id(model: str, history: int, seed: int, train_scheme: str) -> str:
    return f"{model}__h{int(history):03d}__s{int(seed)}__{train_scheme}"


def adaptive_job_dir(
    paths: Paths, model: str, history: int, seed: int, train_scheme: str
) -> Path:
    return (
        paths.job_root
        / train_scheme
        / model
        / f"history_{int(history)}h"
        / f"seed_{int(seed)}"
    )


def adaptive_segment_dir(job_path: Path, ceiling: int) -> Path:
    return job_path / "segments" / f"cap_{int(ceiling):05d}"


def adaptive_segment_complete(path: Path, require_predictions: bool = False) -> bool:
    required = [path / "DONE.json", path / "result.json", path / "metrics_valid.csv"]
    if require_predictions:
        required.append(path / "predictions_valid.parquet")
    if not all(item.exists() for item in required):
        return False
    try:
        result = read_json(path / "result.json")
    except Exception:
        return False
    return bool(
        result.get("status") == "success"
        and result.get("2025_used") is False
        and result.get("evaluation_weight_source") == "best_validation_checkpoint"
    )


def load_validation_trajectory(job_path: Path) -> pd.DataFrame:
    path = job_path / "validation_trajectory.csv"
    if not path.exists():
        return pd.DataFrame(columns=["global_step", "validation_loss"])
    frame = pd.read_csv(path)
    if not {"global_step", "validation_loss"}.issubset(frame.columns):
        raise Stage07Error(f"Invalid validation trajectory: {path}")
    return frame.sort_values("global_step").reset_index(drop=True)


def extension_evidence(
    result: Mapping[str, Any], trajectory: pd.DataFrame, cfg: Mapping[str, Any]
) -> dict[str, Any]:
    current_cap = int(result["configured_ceiling"])
    actual_step = int(result.get("actual_global_step") or 0)
    best_step = int(result.get("best_global_step") or 0)
    gate = cfg["adaptive_ceiling"]
    configured_margin = int(gate["hit_cap_margin_steps"])
    # A 20-step production margin is sensible for 5k+ ceilings, but it
    # makes a 2/4-step smoke run look as though it hit the cap even at
    # global_step=0. Scale the margin down for tiny diagnostic ceilings.
    hit_margin = min(configured_margin, max(0, current_cap // 10))
    hit_cap = actual_step >= current_cap - hit_margin
    boundary_ratio = (best_step / current_cap) if current_cap > 0 else 0.0
    boundary = boundary_ratio >= float(gate["best_step_boundary_ratio"])
    recent_window = int(gate["recent_gain_window_steps"])
    recent_gain = 0.0
    if not trajectory.empty:
        trajectory = trajectory[trajectory["global_step"] <= actual_step].copy()
        recent = trajectory[trajectory["global_step"] >= max(0, actual_step - recent_window)]
        older = trajectory[trajectory["global_step"] < max(0, actual_step - recent_window)]
        if not recent.empty and not older.empty:
            older_best = float(older["validation_loss"].min())
            total_best = float(trajectory["validation_loss"].min())
            if older_best > 0:
                recent_gain = max(0.0, (older_best - total_best) / older_best)
    gain_pass = recent_gain >= float(gate["minimum_recent_relative_gain"])
    needs_extension = bool(hit_cap and (boundary or gain_pass))
    return {
        "configured_ceiling": current_cap,
        "actual_global_step": actual_step,
        "best_global_step": best_step,
        "hit_cap": hit_cap,
        "best_step_boundary_ratio": boundary_ratio,
        "boundary_pass": boundary,
        "recent_relative_gain": recent_gain,
        "recent_gain_pass": gain_pass,
        "needs_extension": needs_extension,
    }


def model_extension_decision(
    evidence_rows: Sequence[Mapping[str, Any]],
    pilot_suggested_ceiling: int,
    next_ceiling: int,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    votes = sum(bool(row.get("needs_extension")) for row in evidence_rows)
    minimum_votes = min(
        int(cfg["adaptive_ceiling"]["minimum_seed_votes"]), len(evidence_rows)
    )
    pilot_support = int(pilot_suggested_ceiling) >= int(next_ceiling)
    extend = votes >= minimum_votes or (pilot_support and votes >= 1)
    return {
        "next_ceiling": int(next_ceiling),
        "seed_count": len(evidence_rows),
        "extension_votes": int(votes),
        "minimum_seed_votes": int(minimum_votes),
        "pilot_suggested_ceiling": int(pilot_suggested_ceiling),
        "pilot_support": bool(pilot_support),
        "extend": bool(extend),
    }


def pilot_suggested_ceiling(
    segment_results: Sequence[Mapping[str, Any]],
    cfg: Mapping[str, Any],
    candidate_caps: Sequence[int] | None = None,
) -> int:
    if not segment_results:
        raise Stage07Error("Pilot has no completed segment")
    ordered = sorted(segment_results, key=lambda x: int(x["configured_ceiling"]))
    last = ordered[-1]
    actual = int(last.get("actual_global_step") or 0)
    cap = int(last["configured_ceiling"])
    configured_margin = int(cfg["adaptive_ceiling"]["hit_cap_margin_steps"])
    hit_margin = min(configured_margin, max(0, cap // 10))
    stopped_early = actual < cap - hit_margin
    caps = sorted(
        {int(x) for x in (candidate_caps or [row["configured_ceiling"] for row in ordered])}
    )
    if not caps:
        caps = [cap]
    if stopped_early:
        for candidate in caps:
            if actual <= candidate:
                return int(candidate)
        return int(caps[-1])
    return cap


def select_smallest_ceiling_within_tolerance(
    summary: pd.DataFrame, tolerance_pct: float
) -> pd.DataFrame:
    required = {"model", "configured_ceiling", "mean_valid_mae", "seeds"}
    if not required.issubset(summary.columns):
        raise Stage07Error(f"Ceiling summary missing columns: {required - set(summary.columns)}")
    rows: list[dict[str, Any]] = []
    for model, group in summary.groupby("model", observed=True):
        group = group.copy().sort_values("configured_ceiling")
        best = float(group["mean_valid_mae"].min())
        threshold = best * (1.0 + float(tolerance_pct) / 100.0)
        eligible = group[group["mean_valid_mae"] <= threshold].sort_values("configured_ceiling")
        chosen = eligible.iloc[0]
        rows.append(
            {
                "model": str(model),
                "locked_ceiling": int(chosen["configured_ceiling"]),
                "mean_valid_mae": float(chosen["mean_valid_mae"]),
                "seeds": int(chosen["seeds"]),
                "best_observed_mean_valid_mae": best,
                "tie_tolerance_pct": float(tolerance_pct),
                "eligible_ceiling_count": int(len(eligible)),
            }
        )
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def choose_train_scheme_adaptive(
    results: pd.DataFrame, tolerance_pct: float, prefer_recent: bool
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model, group in results.groupby("model", observed=True):
        summary = (
            group.groupby("train_scheme", observed=True)
            .agg(
                mean_valid_mae=("valid_mae", "mean"),
                std_valid_mae=("valid_mae", "std"),
                seeds=("seed", "nunique"),
            )
            .reset_index()
        )
        best = float(summary["mean_valid_mae"].min())
        threshold = best * (1.0 + float(tolerance_pct) / 100.0)
        eligible = summary[summary["mean_valid_mae"] <= threshold].copy()
        if prefer_recent and "recent_2023" in set(eligible["train_scheme"]):
            chosen = eligible[eligible["train_scheme"].eq("recent_2023")].iloc[0]
        else:
            chosen = eligible.sort_values(["mean_valid_mae", "train_scheme"]).iloc[0]
        rows.append(
            {
                "model": str(model),
                "selected_train_scheme": str(chosen["train_scheme"]),
                "mean_valid_mae": float(chosen["mean_valid_mae"]),
                "std_valid_mae": float(chosen["std_valid_mae"])
                if pd.notna(chosen["std_valid_mae"])
                else math.nan,
                "seeds": int(chosen["seeds"]),
                "tie_tolerance_pct": float(tolerance_pct),
            }
        )
    return pd.DataFrame(rows).sort_values("model").reset_index(drop=True)


def top_history_candidates(results: pd.DataFrame, top_k: int = 2) -> pd.DataFrame:
    summary = (
        results.groupby(["model", "history", "train_scheme"], observed=True)
        .agg(
            mean_valid_mae=("valid_mae", "mean"),
            std_valid_mae=("valid_mae", "std"),
            seeds=("seed", "nunique"),
        )
        .reset_index()
    )
    summary = summary.sort_values(["model", "mean_valid_mae", "history"])
    summary["history_rank"] = summary.groupby("model").cumcount() + 1
    return summary[summary["history_rank"] <= int(top_k)].reset_index(drop=True)


def select_history_after_confirmation(
    results: pd.DataFrame, tolerance_pct: float, prefer_shorter: bool
) -> pd.DataFrame:
    return select_history(results, tolerance_pct=tolerance_pct, prefer_shorter=prefer_shorter)


def load_panels_for_adaptive_job(
    cfg: Mapping[str, Any], paths: Paths, train_scheme: str, smoke: bool
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, full_valid = load_panel_for_job(cfg, paths, train_scheme, smoke)
    monitor_days = int(
        cfg["smoke"]["validation_days"] if smoke else cfg["monitor_validation_days"]
    )
    max_ds = full_valid["ds"].max()
    monitor_start = max_ds - pd.Timedelta(days=monitor_days) + pd.Timedelta(hours=1)
    monitor = full_valid[full_valid["ds"] >= monitor_start].copy()
    counts = monitor.groupby("unique_id", observed=True).size()
    if counts.nunique() != 1:
        raise Stage07Error("Monitor validation panel has unequal per-series lengths")
    return train, monitor, full_valid


def build_adaptive_protocol_payload(
    cfg: Mapping[str, Any], paths: Paths, smoke: bool, prerequisite: Mapping[str, Any]
) -> dict[str, Any]:
    runtime = adaptive_runtime(cfg, smoke)
    groups = runtime["seed_groups"]
    return {
        "status": "manual_review_required",
        "created_at": now_text(),
        "stage": "07A-adaptive-v2",
        "purpose": "lock a runtime-efficient, checkpoint-resumable global forecasting development protocol",
        "stage06f_contract": dict(prerequisite),
        "run_mode": "smoke" if smoke else "full",
        "models": runtime["models"],
        "history_candidates": runtime["histories"],
        "seed_groups": groups,
        "final_seed_count": len(groups["all"]),
        "pilot": {
            "history": int(cfg["pilot"]["history"]),
            "train_scheme": str(cfg["pilot"]["train_scheme"]),
            "seed": int(groups["pilot"][0]),
            "caps": runtime["pilot_caps"],
            "rule": (
                "continue through 2/4-step diagnostic ceilings while reusing the same checkpoint"
                if smoke
                else "continue through 5k/7k/9k/10k only while training reaches the current cap; reuse every segment"
            ),
        },
        "screening": {
            "cap": runtime["screening_cap"],
            "scheme_screen": "two train schemes at anchor history with two seeds",
            "history_screen": "five histories only under the selected train scheme with two seeds",
            "history_confirmation": "top two histories on one additional seed",
        },
        "ceiling_gate": {
            "seeds": groups["gate"],
            "caps": (
                [int(x) for x in runtime["pilot_caps"]]
                if smoke
                else [int(x) for x in cfg["adaptive_ceiling"]["production_caps"]]
            ),
            "extension_rule": "extend all gate seeds together when seed votes or pilot-supported boundary evidence warrants it",
            "lock_rule": f"choose the smallest ceiling within {cfg['adaptive_ceiling']['ceiling_tie_tolerance_pct']}% of the best 2024 mean MAE",
        },
        "finalization": {
            "locked_model_history_scheme_ceiling_only": True,
            "final_seeds": groups["all"],
            "prediction_bank": "partitioned 2024 validation bank plus common cutoff contract",
        },
        "training_monitor": {
            "validation_days": int(
                cfg["smoke"]["validation_days"]
                if smoke
                else cfg["monitor_validation_days"]
            ),
            "val_check_steps": int(cfg["val_check_steps"]),
            "early_stop_patience_checks": int(cfg["early_stop_patience_steps"]),
            "full_2024_evaluation_after_fit": True,
        },
        "fixed_lr_schedule": dict(cfg["fixed_lr_schedule"]),
        "resume_policy": {
            "checkpoint_interval_steps": int(cfg["resume_checkpoint_interval_steps"]),
            "checkpoint": "Lightning last.ckpt including optimizer, scheduler, callback and global-step state",
            "power_shell_watchdog": True,
            "completed_segments_skipped": True,
            "interrupted_segment_resumed": True,
            "maximum_lost_steps_after_hard_process_kill": int(cfg["resume_checkpoint_interval_steps"]),
        },
        "window_policy": cfg["primary_window_policy"],
        "target_imputation": "none",
        "2025_loaded": False,
        "2025_predictions_created": False,
        "2025_forecast_errors_used": False,
        "next_after_approval": "07B_adaptive_global_development",
    }
