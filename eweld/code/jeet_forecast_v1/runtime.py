"""EWELD eight-model source-native runtime.

Derived from the audited B2 training/checkpoint adapter, with new approved-window
support for all eight pinned NeuralForecast models. Original model constructor,
forward, normalization, loss, optimizer, scheduler and early stopping remain native.
Only approved-window assembly replaces unrestricted native sliding-window creation.
All I/O of hourly data belongs to data.RoleBank; this runtime never opens raw/test
payloads. Prediction receives history and masks only, never target values.

Window shapes: history[B,504,N], target[B,24,N], N=1 for univariate models;
N=all fixed ordered job series for multivariate models. Partial panel targets are
masked independently. The union of approved origins preserves each customer's keys.
"""
from __future__ import annotations

import contextlib
import csv
import gc
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import random
import shutil
import sys
import time
import types
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

BACKEND_VERSION = "JEET_EWELD8_NATIVE_WINDOWS_1"
MODELS = ("dlinear", "nlinear", "tide", "tsmixer", "itransformer", "patchtst", "nbeats", "nhits")
METHODS = ("global", "scratch", "full_ft", "l2sp")
LOCKED_GLOBAL_STEPS = dict(zip(MODELS, (5000, 5000, 9000, 7000, 5000, 10000, 9000, 9000)))
LOCKED_LOCAL_STEPS = dict(zip(MODELS, (2000, 2000, 3000, 3000, 3000, 4500, 4000, 4000)))
SERIES_MODELS = ("tsmixer", "itransformer")
LOCKED_ALPHA = dict(zip(MODELS, (1e-4, 1e-4, 1e-4, 1e-4, 1e-4, .01, 1e-4, .1)))
BATCH_KEYS = ("batch_size", "valid_batch_size", "windows_batch_size",
              "inference_windows_batch_size")
SOURCE_MODEL_PATH = "src/jeet_final/stage07_adaptive_global.py"
SOURCE_WORKER_PATH = "stages/stage_08_training_worker.py"
SOURCE_LIBRARY_PATH = "src/jeet_final/stage08_adaptation_shrinkage.py"


class TrainingContractError(RuntimeError):
    pass


def now_text() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | Path) -> str:
    def compute():
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    return _retry_io(compute)


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, type):
        return value.__module__ + "." + value.__qualname__
    return repr(value)


def _retry_io(operation):
    """Bounded scanner/sharing retries; never reinterpret a content mismatch."""
    for attempt in range(9):
        try:
            return operation()
        except OSError as exc:
            if (getattr(exc,"winerror",None) not in (5,32,33) and not isinstance(exc,PermissionError)) or attempt==8:
                raise
            time.sleep(min(.1*(2**attempt),1.))


def _replace_retry(source, destination):
    return _retry_io(lambda: os.replace(source, destination))


def _torch_load(torch, path, **kwargs):
    return _retry_io(lambda: torch.load(path, **kwargs))


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        json.dump(_json_value(payload), stream, ensure_ascii=False, indent=2,
                  allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    _replace_retry(temporary, path)


def _read_json(path: Path) -> dict:
    value = json.loads(_retry_io(lambda: path.read_text(encoding="utf-8-sig")))
    if not isinstance(value, dict):
        raise TrainingContractError(f"Expected JSON object: {path}")
    return value


def _atomic_state(torch: Any, state: Mapping, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    torch.save(dict(state), temporary)
    _replace_retry(temporary, path)
    return sha256_file(path)


def duration_summary(values: Sequence[float]) -> dict:
    """Describe measured durations, with an explicit empty-data result."""
    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or not np.isfinite(data).all() or np.any(data < 0):
        raise TrainingContractError("Timing samples must be finite nonnegative seconds.")
    return {"count": int(len(data)), "mean": float(data.mean()) if len(data) else None,
            "p50": float(np.median(data)) if len(data) else None,
            "p90": float(np.quantile(data, .9)) if len(data) else None,
            "sum": float(data.sum())}


class _AttemptLedger:
    """Measure attempts without treating downtime or unobserved crash tails as fit time."""
    def __init__(self, job_dir: Path, fingerprint: str):
        self.directory = job_dir / "attempts"
        self.directory.mkdir(exist_ok=True)
        self.fingerprint = fingerprint
        self.attempt_id = uuid.uuid4().hex
        self.path = self.directory / ("attempt_" + self.attempt_id + ".json")
        self.started = time.perf_counter()
        self.payload = {"attempt_id": self.attempt_id, "fingerprint": fingerprint,
                        "started_at": now_text(), "status": "STARTING", "pid": os.getpid(),
                        "wall_seconds": 0.0, "fit_seconds": 0.0,
                        "duration_scope": "measured elapsed intervals; unobserved crash tail and downtime excluded"}
        for path in sorted(self.directory.glob("attempt_*.json")):
            previous = _read_json(path)
            if previous.get("fingerprint") != fingerprint:
                raise TrainingContractError("Attempt ledger fingerprint mismatch.")
            if previous.get("status") in ("STARTING", "RUNNING"):
                previous.update(status="ABANDONED_NO_FINAL_MEASUREMENT",
                                unmeasured_tail_possible=True)
                _atomic_json(path, previous)
        self.update("STARTING")

    def update(self, status: str, *, fit_seconds: float | None = None,
               global_step: int | None = None, error: str | None = None) -> dict:
        self.payload.update(status=status, updated_at=now_text(),
                            wall_seconds=time.perf_counter() - self.started)
        if fit_seconds is not None:
            self.payload["fit_seconds"] = float(fit_seconds)
        if global_step is not None:
            self.payload["global_step"] = int(global_step)
        if error is not None:
            self.payload["error"] = error
        _atomic_json(self.path, self.payload)
        return dict(self.payload)

    def totals(self) -> dict:
        records = [_read_json(path) for path in self.directory.glob("attempt_*.json")]
        unknown = [row["attempt_id"] for row in records if row.get("unmeasured_tail_possible")]
        return {"attempts": len(records),
                "cumulative_wall_seconds": sum(float(row.get("wall_seconds", 0)) for row in records),
                "cumulative_fit_seconds": sum(float(row.get("fit_seconds", 0)) for row in records),
                "unmeasured_tail_attempts": unknown,
                "cumulative_duration_is_lower_bound": bool(unknown),
                "duration_scope": self.payload["duration_scope"]}


def validate_job_spec(spec: Mapping) -> dict:
    spec = dict(spec)
    model = str(spec.get("model", "")).lower()
    method = str(spec.get("method", "")).lower()
    if model not in MODELS or method not in METHODS:
        raise TrainingContractError(f"Unsupported model/method: {model}/{method}")
    if int(spec.get("history", 504)) != 504 or int(spec.get("horizon", 24)) != 24:
        raise TrainingContractError("EWELD uses fixed H=504 and horizon=24.")
    seed = int(spec.get("seed", -1))
    if seed not in (42, 123, 777):
        raise TrainingContractError("Seed must belong to the fixed 42/123/777 set.")
    ids = list(map(str, spec.get("ids", [])))
    if not ids or len(ids) != len(set(ids)):
        raise TrainingContractError("Job IDs must be nonempty and unique.")
    if any(not uid.startswith("U") or not uid[1:].isdigit() for uid in ids):
        raise TrainingContractError("Invalid EWELD customer ID.")
    if not isinstance(spec.get("fingerprint"), str) or not spec["fingerprint"]:
        raise TrainingContractError("A fully resolved job fingerprint is required.")
    if method in ("full_ft", "l2sp"):
        if not spec.get("anchor_state_path") or not spec.get("anchor_state_sha256"):
            raise TrainingContractError("Adaptation requires a verified EWELD global state.")
    elif spec.get("anchor_state_path") or spec.get("anchor_state_sha256"):
        raise TrainingContractError("Global/scratch must not silently receive an anchor.")
    if spec.get("train_split", "train") != "train":
        raise TrainingContractError("Only the fixed train split may supply fitting targets.")
    if spec.get("monitor_split", "monitor") != "monitor":
        raise TrainingContractError("Only Jan–Jun 2020 may supply monitor targets.")
    if spec.get("device", "gpu") not in ("gpu", "cpu"):
        raise TrainingContractError("device must be gpu or explicitly selected cpu.")
    spec.update(model=model, method=method, seed=seed, history=504, horizon=24,
                ids=ids)
    return spec


def effective_fit_config(source_root: str | Path, job_spec: Mapping) -> tuple[dict, dict]:
    """Source defaults plus the caller's frozen concrete execution settings.

    Bounded changes must already be encoded in a new job fingerprint/contract.
    Technical cap reductions are explicitly labelled and cannot satisfy production.
    """
    spec = validate_job_spec(job_spec)
    source_root = Path(source_root).resolve()
    global_cfg = _read_json(source_root / "config/stage07_adaptive_global.json")
    adaptation_cfg = _read_json(source_root / "config/stage08_adaptation_shrinkage.json")
    cfg = dict(global_cfg)
    cfg["learning_rates"] = dict(global_cfg["learning_rates"])
    model, method = spec["model"], spec["method"]
    if (int(global_cfg["horizon"]) != 24 or
        global_cfg.get("primary_window_policy") != "masked_no_imputation" or
        float(global_cfg["masked_history_min_fraction"]) != .95 or
        float(global_cfg["target_availability_fraction"]) != 1.):
        raise TrainingContractError("Original EWELD window/mask source defaults changed.")
    tc = adaptation_cfg["training"]
    default_cap = LOCKED_GLOBAL_STEPS[model] if method == "global" else LOCKED_LOCAL_STEPS[model]
    default_alpha = LOCKED_ALPHA[model] if method == "l2sp" else 0.
    lr_multiplier = 1. if method in ("global", "scratch") else .2
    cfg["learning_rates"][model] *= lr_multiplier
    if method != "global":
        cfg["val_check_steps"] = int(tc["val_check_steps"])
        cfg["early_stop_patience_steps"] = int(tc["early_stop_patience_steps"])
        cfg["precision"] = str(tc["precision"])
        cfg.update({k:int(v) for k,v in tc["batch_profile_initial"][model].items()})
    maximum = int(spec.get("max_steps", default_cap))
    if maximum < 1:
        raise TrainingContractError("max_steps must be positive.")
    technical = bool(spec.get("technical_only", False))
    if technical and maximum > (50 if method == "global" else 20):
        raise TrainingContractError("Technical smoke caps are at most50global/20local.")
    if not technical and maximum != default_cap and not spec.get("budget_revision"):
        raise TrainingContractError("Changed cap requires a recorded pretest budget revision.")
    alpha = float(spec.get("alpha", default_alpha))
    if not math.isfinite(alpha) or alpha < 0 or (method != "l2sp" and alpha != 0):
        raise TrainingContractError("Invalid method-specific L2-SP alpha.")
    if alpha != default_alpha and not spec.get("budget_revision"):
        raise TrainingContractError("Changed alpha requires a recorded pretest budget revision.")
    rate = float(spec.get("learning_rate", cfg["learning_rates"][model]))
    if not math.isfinite(rate) or rate <= 0:
        raise TrainingContractError("learning_rate must be finite and positive.")
    cfg["learning_rates"][model] = rate
    overrides = spec.get("batch_profile") or {}
    if set(overrides)-set(BATCH_KEYS):
        raise TrainingContractError("Unrecognized batch fields.")
    for key,value in overrides.items():
        if isinstance(value,bool) or int(value)!=value or int(value)<1:
            raise TrainingContractError("Invalid batch field: "+key)
        cfg[key]=int(value)
    for key in ("val_check_steps", "early_stop_patience_steps"):
        if key in spec: cfg[key]=int(spec[key])
        if int(cfg[key])<1: raise TrainingContractError(key+" must be positive.")
    if technical: cfg["val_check_steps"]=min(int(cfg["val_check_steps"]),maximum)
    if int(cfg["val_check_steps"])>maximum:
        raise TrainingContractError("Cap cannot precede the first MONITOR check.")
    checkpoint = int(spec.get("checkpoint_interval_steps",
        global_cfg["resume_checkpoint_interval_steps"] if method=="global" else tc["checkpoint_interval_steps"]))
    if checkpoint<1: raise TrainingContractError("checkpoint_interval_steps must be positive.")
    if technical: checkpoint=min(checkpoint, maximum)
    if "fixed_lr_schedule" in spec: cfg["fixed_lr_schedule"]=dict(spec["fixed_lr_schedule"])
    if cfg.get("fixed_lr_schedule",{}).get("kind")!="step":
        raise TrainingContractError("Source StepLR policy must be explicit.")
    if int(cfg["fixed_lr_schedule"]["step_size"])<1 or not 0<float(cfg["fixed_lr_schedule"]["gamma"])<=1:
        raise TrainingContractError("Invalid StepLR settings.")
    cfg.update(accelerator=spec.get("device","gpu"),devices=1,num_workers_loader=0,
               enable_progress_bar=False,enable_model_summary=False)
    details={"model":model,"method":method,"max_steps":maximum,"learning_rate":rate,
        "source_learning_rate_multiplier":lr_multiplier,"alpha":alpha,
        "val_check_steps":int(cfg["val_check_steps"]),
        "early_stop_patience_steps":int(cfg["early_stop_patience_steps"]),
        "checkpoint_interval_steps":checkpoint,
        "batch_profile":{k:int(cfg[k]) for k in BATCH_KEYS},
        "scaler_type":cfg["scaler_type"],"loss":"neuralforecast.losses.pytorch.MAE",
        "valid_loss":"neuralforecast.losses.pytorch.MAE","precision":cfg["precision"],
        "cpu_threads":int(spec.get("cpu_threads",8)),"physical_core_detection":"frozen_explicit_threads",
        "tf32_override":bool(spec.get("tf32",True)) if method!="global" else spec.get("tf32",None),
        "fixed_lr_schedule":cfg["fixed_lr_schedule"],
        "technical_only":technical,"budget_revision":spec.get("budget_revision"),
        "native_optimizer":"resolved_and_captured_from_pinned_runtime",
        "multivariate":model in SERIES_MODELS,
        "n_series":len(spec["ids"]) if model in SERIES_MODELS else 1,
        "fixed_ordered_ids":spec["ids"],
        "batch_sampling":"stateless approved customer/window sample; multivariate union-origin panel sample",
        "training_window_policy":"masked_no_imputation","history_present_minimum":479,
        "horizon_complete":24,"monitor_target_period":["2020-01-01","2020-07-01"],
        "test_prediction_permitted":False}
    if details["cpu_threads"]<1: raise TrainingContractError("cpu_threads must be positive")
    return cfg,details


def sample_window_indices(groups: Mapping[str, np.ndarray], *, seed: int,
                          global_step: int, series_batch_size: int,
                          windows_batch_size: int) -> np.ndarray:
    """Deterministic per-step two-stage sample, independent of loader prefetch.

    Customer epochs use a shuffled, non-repeating pass, retaining the final
    smaller customer batch (drop_last_loader=False in the active source).
    Windows are sampled uniformly across that batch; replacement is only
    needed when it contains fewer windows than the requested window batch.
    """
    ids = sorted(groups, key=lambda uid: int(uid[1:]))
    if not ids or global_step < 0 or series_batch_size < 1 or windows_batch_size < 1:
        raise TrainingContractError("Invalid window sampling request.")
    n_batches = math.ceil(len(ids) / series_batch_size)
    epoch, offset = divmod(int(global_step), n_batches)
    permutation = np.random.default_rng(np.random.SeedSequence(
        [int(seed), int(epoch), 126734])).permutation(len(ids))
    chosen = permutation[offset * series_batch_size:(offset + 1) * series_batch_size]
    pool = np.concatenate([np.asarray(groups[ids[int(i)]], dtype=np.int64) for i in chosen])
    if not len(pool):
        raise TrainingContractError("A logical customer batch contains no train windows.")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(global_step), 813417]))
    return rng.choice(pool, size=int(windows_batch_size),
                      replace=len(pool) < windows_batch_size).astype(np.int64)


def l2sp_numpy_reference(parameters: Mapping[str, np.ndarray],
                         anchors: Mapping[str, np.ndarray],
                         trainable: set[str] | None = None,
                         epsilon: float = 1e-8) -> float:
    """Small-input oracle; the runtime implementation remains differentiable torch."""
    terms = []
    for name, parameter in parameters.items():
        if trainable is not None and name not in trainable:
            continue
        if name not in anchors or parameter.shape != anchors[name].shape:
            continue
        parameter, anchor = np.asarray(parameter, float), np.asarray(anchors[name], float)
        terms.append(float(np.mean((parameter - anchor) ** 2) /
                           (np.mean(anchor ** 2) + epsilon)))
    return float(np.mean(terms)) if terms else 0.0


def torch_l2sp_penalty(model: Any, anchors: Mapping[str, Any], *,
                      epsilon: float = 1e-8, cache: dict | None = None) -> Any:
    """Exact equal-tensor mean of anchor-energy-normalized squared deviations."""
    import torch
    cache = {} if cache is None else cache
    terms = []
    first = None
    for name, parameter in model.named_parameters():
        first = parameter if first is None else first
        if not parameter.requires_grad or name not in anchors:
            continue
        if tuple(parameter.shape) != tuple(anchors[name].shape):
            raise TrainingContractError(f"Anchored parameter changed shape: {name}")
        key = (name, str(parameter.device), str(parameter.dtype))
        if key not in cache:
            cache[key] = anchors[name].detach().to(device=parameter.device,
                                                   dtype=parameter.dtype)
        anchor = cache[key]
        term = (parameter - anchor).pow(2).mean()
        terms.append(term / (anchor.pow(2).mean().detach() + float(epsilon)))
    if terms:
        return torch.stack(terms).mean()
    if first is not None:
        return first.new_zeros(())
    return torch.zeros(())


def _import_source_module(name: str, path: Path) -> Any:
    module_spec = importlib.util.spec_from_file_location(name, path)
    if module_spec is None or module_spec.loader is None:
        raise TrainingContractError(f"Cannot load verified source module {path}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[name] = module
    module_spec.loader.exec_module(module)
    return module


def _load_source_helpers(source_root: Path) -> tuple[Any, Any]:
    source_root = source_root.resolve()
    for name, module in list(sys.modules.items()):
        if name == "jeet_final" or name.startswith("jeet_final."):
            file = getattr(module, "__file__", None)
            if file:
                try:
                    Path(file).resolve().relative_to(source_root)
                except ValueError as exc:
                    raise TrainingContractError(
                        "Another JEET source tree is already imported. Run each profile "
                        "in a fresh interpreter with the verified --source input.") from exc
    model_module = _import_source_module(
        "_jeet_eweld8_verified_stage07", source_root / SOURCE_MODEL_PATH)
    worker_module = _import_source_module(
        "_jeet_eweld8_verified_stage08_worker", source_root / SOURCE_WORKER_PATH)
    return model_module, worker_module


def require_training_runtime() -> dict:
    expected = {"neuralforecast": "3.1.9", "pytorch-lightning": "2.5.6"}
    actual = {}
    for name, version in expected.items():
        try:
            actual[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise TrainingContractError(
                f"{name} is unavailable. Use the existing JEET Python3.10 environment; "
                "the tool does not install or update packages.") from exc
        if actual[name] != version:
            raise TrainingContractError(f"{name}={actual[name]}, expected {version}; no automatic update.")
    import torch
    actual["torch"] = str(torch.__version__)
    actual["python"] = platform.python_version()
    if actual["torch"].split("+")[0] != "2.5.1" or sys.version_info[:2] != (3, 10):
        raise TrainingContractError(
            "Source-faithful profile requires Python3.10 and torch2.5.1. "
            f"Found Python{actual['python']}, torch{actual['torch']}.")
    actual["numpy"] = str(np.__version__)
    actual["package_versions"] = {"numpy": str(np.__version__)}
    for name in ("pandas", "scipy", "scikit-learn", "utilsforecast", "torchmetrics", "lightning-utilities"):
        try:
            actual["package_versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual["package_versions"][name] = None
    return actual


def _source_hash(function: Any) -> str | None:
    try:
        return hashlib.sha256(inspect.getsource(function).encode("utf-8")).hexdigest()
    except (OSError, TypeError):
        return None


def _module_file_hash(obj: Any) -> str | None:
    try:
        path = inspect.getsourcefile(obj)
        return sha256_file(path) if path and Path(path).is_file() else None
    except (OSError, TypeError):
        return None


def _write_native_sources(model: Any, job_dir: Path) -> dict:
    directory = job_dir / "native_sources"
    directory.mkdir(exist_ok=True)
    objects = {name: getattr(type(model), name, None) for name in (
        "_create_windows", "_sample_windows", "_normalization", "_parse_windows",
        "_compute_valid_loss", "forward", "training_step", "validation_step",
        "on_validation_epoch_end", "configure_optimizers")}
    objects["temporal_scaler_class"] = type(model.scaler)
    result = {}
    for name, obj in objects.items():
        if obj is None:
            result[name] = {"status": "UNAVAILABLE"}
            continue
        try:
            source = inspect.getsource(obj)
        except (OSError, TypeError):
            result[name] = {"status": "SOURCE_UNAVAILABLE", "module_file_sha256": _module_file_hash(obj)}
            continue
        path = directory / (name + ".py.txt")
        if path.exists() and path.read_text(encoding="utf-8") != source:
            raise TrainingContractError("Native source changed within an existing job: " + name)
        if not path.exists():
            path.write_text(source, encoding="utf-8")
        result[name] = {"status": "CAPTURED", "path": str(path),
                        "source_sha256": sha256_file(path),
                        "module_file_sha256": _module_file_hash(obj)}
    portable = {name: {k: value.get(k) for k in ("status", "source_sha256", "module_file_sha256")}
                for name, value in result.items()}
    identity_path = job_dir / "native_source_identity.json"
    if identity_path.exists() and _read_json(identity_path) != portable:
        raise TrainingContractError("Installed native implementation changed within an existing job.")
    if not identity_path.exists():
        _atomic_json(identity_path, portable)
    return result


def _make_batch(torch: Any, temporal: np.ndarray, device: Any = None) -> dict:
    import pandas as pd
    tensor = torch.from_numpy(np.ascontiguousarray(temporal, dtype=np.float32))
    if device is not None:
        tensor = tensor.to(device=device, non_blocking=False)
    return {"temporal": tensor, "temporal_cols": pd.Index(["y", "available_mask"]),
            "y_idx": 0, "static": None, "static_cols": None}



def _sample_native_probe_windows(model: Any, batch: Mapping, kind: str,
                                 report: dict) -> Mapping:
    """Use the pinned NF 3.1.9 create -> sample contract, without a fit.

    _create_windows returns six fields and can include padded candidates that
    are not eligible.  Native training/validation use indices *within* the
    final_condition list, then _sample_windows applies that list.  Neither
    tuple[0] alone nor using final_condition itself as w_idxs is equivalent.
    """
    import torch
    created = model._create_windows(batch, step=kind)
    if not isinstance(created, tuple) or len(created) != 6:
        raise TrainingContractError(
            "Pinned NF 3.1.9 _create_windows must return its six-field tuple; "
            f"received {type(created).__name__}. See captured native source.")
    (windows_temporal, static, static_cols, final_condition,
     sample_weight_windows, temporal_cols) = created
    n_windows = len(final_condition)
    if n_windows != len(batch["temporal"]):
        raise TrainingContractError(
            f"Native {kind} eligibility produced {n_windows} windows for "
            f"{len(batch['temporal'])} fixed input windows; exact alignment is required.")
    w_idxs = torch.arange(n_windows, device=windows_temporal.device)
    windows = model._sample_windows(
        windows_temporal=windows_temporal, static=static, static_cols=static_cols,
        temporal_cols=temporal_cols, w_idxs=w_idxs,
        final_condition=final_condition, sample_weight=sample_weight_windows)
    if not isinstance(windows, Mapping) or "temporal" not in windows or "temporal_cols" not in windows:
        raise TrainingContractError("Native _sample_windows did not return the expected window mapping.")
    if list(windows["temporal_cols"]) != list(batch["temporal_cols"]):
        raise TrainingContractError("Native sampling changed temporal channel identity/order.")
    report.setdefault("window_sampling", {})[kind] = {
        "create_return_type": "tuple", "create_return_fields": 6,
        "raw_candidate_shape": list(windows_temporal.shape),
        "eligible_window_indices": final_condition.detach().cpu().tolist(),
        "relative_sampling_indices": w_idxs.detach().cpu().tolist(),
        "eligible_windows": n_windows, "sampled_windows": len(windows["temporal"]),
        "sample_weight_present": sample_weight_windows is not None,
        "sample_return_type": type(windows).__name__}
    return windows



def _process_memory() -> dict:
    """Sample RSS and process-lifetime peak without requiring psutil."""
    try:
        import psutil
        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)
        return {"rss_bytes": int(info.rss),
                "process_lifetime_peak_rss_bytes": int(peak) if peak else None}
    except (ImportError, OSError):
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                        "PagefileUsage", "PeakPagefileUsage")]
            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            kernel = ctypes.windll.kernel32
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
            if ok:
                return {"rss_bytes": int(counters.WorkingSetSize),
                        "process_lifetime_peak_rss_bytes": int(counters.PeakWorkingSetSize)}
        except (OSError, AttributeError):
            pass
    try:
        import resource
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        peak *= 1 if sys.platform == "darwin" else 1024
        return {"rss_bytes": None, "process_lifetime_peak_rss_bytes": peak}
    except (ImportError, OSError):
        return {"rss_bytes": None, "process_lifetime_peak_rss_bytes": None}


def _validate_anchor_identity(spec: Mapping) -> dict | None:
    if spec["method"] not in ("full_ft", "l2sp"):
        return None
    path = Path(spec["anchor_state_path"]).resolve()
    if not path.is_file() or sha256_file(path) != spec["anchor_state_sha256"]:
        raise TrainingContractError("Global anchor state missing or SHA256 mismatch.")
    identity = _read_json(path.parent / "job_identity.json")
    for name in ("model", "seed", "history", "horizon"):
        if identity.get(name) != spec[name]:
            raise TrainingContractError(f"Global anchor has different {name}.")
    if identity.get("method") != "global":
        raise TrainingContractError("Adaptation anchor must come from the EWELD global job.")
    if spec.get("anchor_fingerprint") and identity.get("fingerprint") != spec["anchor_fingerprint"]:
        raise TrainingContractError("Global anchor fingerprint mismatch.")
    summary = _read_json(path.parent / "training_summary.json")
    if summary.get("status") != "COMPLETE" or summary.get("best_state_sha256") != spec["anchor_state_sha256"]:
        raise TrainingContractError("Global anchor job has not completed with this best state.")
    if not set(spec["ids"]).issubset(set(identity["ids"])):
        raise TrainingContractError("Adaptation IDs are outside the matching global cohort.")
    return {"path": str(path), "sha256": spec["anchor_state_sha256"],
            "fingerprint": identity["fingerprint"], "seed": identity["seed"],
            "model": identity["model"], "history": identity["history"]}


def train_job(job_spec: Mapping, train_bank: Any, monitor_bank: Any, job_dir: str | Path,
              source_root: str | Path, resume: bool = True) -> dict:
    """Fit one source-native job; caller supplies path protection and run lock."""
    context = {}
    try:
        return _train_job(job_spec, (train_bank, monitor_bank), job_dir, source_root, resume, context)
    except BaseException as exc:
        ledger = context.get("ledger")
        if ledger is not None:
            with contextlib.suppress(Exception):
                ledger.update("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                              error=f"{type(exc).__name__}: {exc}")
        raise


def _train_job(job_spec: Mapping, banks: tuple, job_dir: str | Path,
               source_root: str | Path, resume: bool, attempt_context: dict) -> dict:
    spec = validate_job_spec(job_spec)
    job_dir, source_root = Path(job_dir).resolve(), Path(source_root).resolve()
    cfg, fit = effective_fit_config(source_root, spec)
    runtime = require_training_runtime()
    job_dir.mkdir(parents=True, exist_ok=True)
    identity = {**{k: spec[k] for k in ("model", "method", "seed", "history", "horizon", "ids", "fingerprint")},
                "backend_version": BACKEND_VERSION,
                "source_builder_sha256": sha256_file(source_root / SOURCE_MODEL_PATH),
                "runtime_adapter_sha256": sha256_file(__file__),
                "source_helper_sha256": {name: sha256_file(source_root / name) for name in
                    (SOURCE_MODEL_PATH, SOURCE_WORKER_PATH, SOURCE_LIBRARY_PATH)},
                "runtime_versions": dict(runtime),
                "fit_contract": fit,
                "anchor_state_sha256": spec.get("anchor_state_sha256"),
                "anchor_fingerprint": spec.get("anchor_fingerprint"),
                "test_predictions_forbidden": True}
    identity_path = job_dir / "job_identity.json"
    if identity_path.exists():
        old = _read_json(identity_path)
        if old != _json_value(identity):
            raise TrainingContractError("Existing job identity differs; use a new fingerprint/job directory.")
    else:
        _atomic_json(identity_path, identity)
    summary_path = job_dir / "training_summary.json"
    if summary_path.is_file():
        done = _read_json(summary_path)
        if done.get("status") == "COMPLETE":
            if done.get("fingerprint") != spec["fingerprint"]:
                raise TrainingContractError("Completed job fingerprint mismatch.")
            if sha256_file(job_dir / "best_state.pt") != done["best_state_sha256"]:
                raise TrainingContractError("Completed best state failed its checksum.")
            return {**done, "reused": True, "best_state_path": str(job_dir / "best_state.pt")}
    checkpoint_dir = job_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / "last.ckpt"
    previous_checkpoint_path = checkpoint_dir / "last.previous.ckpt"
    if (checkpoint_path.exists() or previous_checkpoint_path.exists()) and not resume:
        raise TrainingContractError("An incomplete checkpoint exists; resume it or select a new run.")

    started_wall = now_text()
    ledger = _AttemptLedger(job_dir, spec["fingerprint"])
    attempt_context["ledger"] = ledger
    fitting_started = None
    fitting_seconds_final = None
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from torch.utils.data import DataLoader, Dataset

    if cfg["accelerator"] == "gpu" and not torch.cuda.is_available():
        raise TrainingContractError("CUDA is unavailable; no silent CPU fallback is performed.")
    execution_flags = apply_native_execution_policy(fit)
    runtime.update(cuda_available=torch.cuda.is_available(), torch_cuda=torch.version.cuda,
                   device=(torch.cuda.get_device_name(0) if cfg["accelerator"] == "gpu" else "cpu"),
                   **execution_flags)
    _atomic_json(job_dir / "runtime_environment.json", runtime)
    anchor_meta = _validate_anchor_identity(spec)
    source, worker = _load_source_helpers(source_root)
    source.set_seed(spec["seed"])
    train_bank, monitor_bank = banks
    if list(train_bank.ids) != spec["ids"] or list(monitor_bank.ids) != spec["ids"]:
        raise TrainingContractError("RoleBank series order differs from the job contract.")
    if train_bank.split != "train" or monitor_bank.split != "monitor":
        raise TrainingContractError("Training can consume only TRAIN and MONITOR RoleBanks.")
    multivariate = spec["model"] in SERIES_MODELS
    train_count = train_bank.n_multivariate if multivariate else train_bank.n_univariate
    monitor_count = monitor_bank.n_multivariate if multivariate else monitor_bank.n_univariate
    if min(train_count, monitor_count) < 1:
        raise TrainingContractError("Actual train/monitor windows are empty.")
    _atomic_json(job_dir / "fitting_window_summary.json",
                 {"train": train_bank.summary, "monitor": monitor_bank.summary,
                  "no_selection_or_test_payload_opened": True})
    best_path = job_dir / "best_state.pt"
    sampler_identity = {
        "algorithm": "approved_role_bank_stateless_seed_and_completed_optimizer_step_v1",
        "numpy_version": str(np.__version__),
        "implementation_sha256": _source_hash(type(train_bank).training_sample),
        "seed": spec["seed"], "ordered_ids": spec["ids"],
        "multivariate": multivariate,
        "train_value_mask_window_digest": train_bank.summary["value_mask_window_digest"],
        "monitor_value_mask_window_digest": monitor_bank.summary["value_mask_window_digest"],
        "batch_profile": fit["batch_profile"],
    }

    def sync_gpu() -> None:
        if cfg["accelerator"] == "gpu":
            torch.cuda.synchronize()

    def atomic_checkpoint(trainer: Any) -> None:
        temporary = checkpoint_dir / (".last." + uuid.uuid4().hex + ".ckpt")
        try:
            trainer.save_checkpoint(str(temporary))
            # Do not replace the last valid resume file with a truncated or
            # weights-only file.  Metadata inside the checkpoint is authoritative
            # if a crash occurs between the atomic file and sidecar replacements.
            saved = _torch_load(torch, temporary, map_location="cpu", weights_only=False)
            if int(saved.get("global_step", -1)) != int(trainer.global_step):
                raise TrainingContractError("New checkpoint failed full-state validation; prior checkpoint retained.")
            qualify_resume_checkpoint(saved, identity, sampler_identity, device=cfg["accelerator"])
            del saved
            with temporary.open("r+b") as stream:
                os.fsync(stream.fileno())
            checkpoint_hash = sha256_file(temporary)
            if checkpoint_path.is_file():
                # Retain one verified prior full checkpoint for an explicitly
                # reported recovery if the newest file later becomes unreadable.
                old_hash = sha256_file(checkpoint_path)
                sidecar = checkpoint_dir / "last.identity.json"
                old_meta = _read_json(sidecar) if sidecar.exists() else {}
                if old_meta.get("sha256") == old_hash:
                    previous_temporary = checkpoint_dir / (".previous." + uuid.uuid4().hex + ".ckpt")
                    try:
                        try:
                            os.link(checkpoint_path, previous_temporary)
                        except OSError:
                            shutil.copyfile(checkpoint_path, previous_temporary)
                        _replace_retry(previous_temporary, previous_checkpoint_path)
                        _atomic_json(checkpoint_dir / "last.previous.identity.json", old_meta)
                    finally:
                        with contextlib.suppress(OSError):
                            previous_temporary.unlink(missing_ok=True)
            _replace_retry(temporary, checkpoint_path)
            _atomic_json(checkpoint_dir / "last.identity.json",
                         {"fingerprint": spec["fingerprint"], "global_step": int(trainer.global_step),
                          "backend_version": BACKEND_VERSION, "anchor": anchor_meta,
                          "saved_at": now_text(), "sha256": checkpoint_hash,
                          "attempt_id": ledger.attempt_id,
                          "full_trainer_checkpoint": True})
        finally:
            with contextlib.suppress(OSError):
                temporary.unlink(missing_ok=True)

    class Audit(pl.Callback):
        @property
        def state_key(self):
            return "EWELD.EightModel.TimingBestRNG.v1"

        def __init__(self):
            self.best_loss = None
            self.best_step = None
            self.best_state = None
            self.best_hash = None
            self.validation_rows = []
            self.steps = []
            self.resume_rng = None
            self.step_started = None
            self.validation_started = None
            self.cpu_peak_sampled = 0
            self.prior_elapsed = 0.0
            self.fit_started = None
            self.validation_batches = []
            self.safe_boundary = False

        def state_dict(self):
            return {"best_loss": self.best_loss, "best_step": self.best_step,
                    "validation_rows": self.validation_rows, "steps": self.steps,
                    "cpu_peak_sampled": self.cpu_peak_sampled,
                    "prior_elapsed": self.prior_elapsed + (
                        time.perf_counter() - self.fit_started if self.fit_started else 0.0)}

        def load_state_dict(self, state):
            self.best_loss, self.best_step = state.get("best_loss"), state.get("best_step")
            self.validation_rows = list(state.get("validation_rows", []))
            self.steps = list(state.get("steps", []))
            self.prior_elapsed = float(state.get("prior_elapsed", 0.0))
            self.cpu_peak_sampled = int(state.get("cpu_peak_sampled", 0))

        def on_save_checkpoint(self, trainer, pl_module, checkpoint):
            checkpoint["jeet_eweld8_identity"] = identity
            checkpoint["jeet_eweld8_rng"] = {
                "python": random.getstate(), "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "used_cuda_device_indices": [0] if cfg["accelerator"] == "gpu" else [],
                "device_policy": "single-device Trainer; unused visible GPUs are not part of this model trajectory"}
            checkpoint["jeet_eweld8_best_state"] = self.best_state
            checkpoint["jeet_eweld8_best_info"] = {"loss": self.best_loss, "step": self.best_step}
            checkpoint["jeet_eweld8_sampler"] = {**sampler_identity,
                "next_global_step": int(trainer.global_step)}

        def on_load_checkpoint(self, trainer, pl_module, checkpoint):
            if checkpoint.get("jeet_eweld8_identity") != _json_value(identity):
                raise TrainingContractError("Resume checkpoint scientific identity mismatch.")
            self.resume_rng = checkpoint.get("jeet_eweld8_rng")
            self.best_state = checkpoint.get("jeet_eweld8_best_state")
            info = checkpoint.get("jeet_eweld8_best_info") or {}
            if self.best_state is not None:
                self.best_loss, self.best_step = info.get("loss"), info.get("step")
                self.best_hash = _atomic_state(torch, self.best_state, best_path)
                self.write_best_identity()

        def write_best_identity(self):
            _atomic_json(job_dir / "best_state_identity.json",
                         {"fingerprint": spec["fingerprint"], "best_step": self.best_step,
                          "best_monitor_loss": self.best_loss, "sha256": self.best_hash,
                          "anchor": anchor_meta, "selection_uses_test": False})

        def on_train_start(self, trainer, pl_module):
            self.fit_started = time.perf_counter()
            if self.resume_rng:
                random.setstate(self.resume_rng["python"])
                np.random.set_state(self.resume_rng["numpy"])
                torch.set_rng_state(self.resume_rng["torch"].cpu())
                if self.resume_rng.get("cuda") is not None and torch.cuda.is_available():
                    # Every actual job is single-device cuda:0. Restoring RNGs
                    # for unused donor GPUs would obstruct a legitimate2->1 GPU
                    # relocation without preserving any additional model state.
                    if cfg["accelerator"] == "gpu":
                        torch.cuda.set_rng_state(self.resume_rng["cuda"][0].cpu(),device=0)
            self.heartbeat(trainer, "RUNNING")

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            self.safe_boundary = False
            sync_gpu()
            self.step_started = time.perf_counter()

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            sync_gpu()
            elapsed = time.perf_counter() - self.step_started
            values = getattr(pl_module, "_eweld8_last_loss_parts", {})
            row = {"global_step": int(trainer.global_step), "wall_seconds": elapsed,
                   "base_loss": values.get("base_loss"),
                   "l2sp_regularizer": values.get("regularizer"),
                   "alpha_regularizer": values.get("alpha_regularizer"),
                   "total_loss": values.get("total_loss"),
                   "learning_rate": float(trainer.optimizers[0].param_groups[0]["lr"])}
            self.steps.append(row)
            self.safe_boundary = True
            memory = _process_memory()
            self.cpu_peak_sampled = max(self.cpu_peak_sampled, memory.get("rss_bytes") or 0)
            if int(trainer.global_step) % 100 == 0:
                self.heartbeat(trainer, "RUNNING")

        def on_validation_start(self, trainer, pl_module):
            self.safe_boundary = False
            sync_gpu()
            self.validation_started = time.perf_counter()
            self.validation_batches = []

        def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx,
                                    dataloader_idx=0):
            output = outputs.get("loss") if isinstance(outputs, Mapping) else outputs
            scalar = (float(output.detach().cpu()) if torch.is_tensor(output) and output.numel() == 1
                      else float(output) if isinstance(output, (int, float)) else None)
            self.validation_batches.append({"windows": int(batch["temporal"].shape[0]),
                                            "returned_loss": scalar})

        def on_validation_end(self, trainer, pl_module):
            if getattr(trainer, "sanity_checking", False):
                return
            sync_gpu()
            elapsed = time.perf_counter() - self.validation_started
            metrics = trainer.callback_metrics
            key = next((k for k in ("ptl/val_loss", "valid_loss", "val_loss",
                                   "valid_loss_epoch", "val_loss_epoch") if k in metrics), None)
            if key is None:
                raise TrainingContractError("Native monitor aggregation did not expose a validation loss.")
            raw = metrics[key]
            loss = float(raw.detach().cpu().item()) if torch.is_tensor(raw) else float(raw)
            if not math.isfinite(loss):
                raise TrainingContractError("Native monitor loss is not finite.")
            count = sum(row["windows"] for row in self.validation_batches)
            if count != monitor_count:
                raise TrainingContractError(f"Monitor visit count {count} differs from fixed bank {monitor_count}.")
            returned = [row["returned_loss"] for row in self.validation_batches]
            aggregation = "native_metric_only_returned_batch_loss_unavailable"
            batch_mean = weighted_mean = None
            if returned and all(v is not None and math.isfinite(v) for v in returned):
                batch_mean = float(np.mean(returned))
                weighted_mean = float(np.average(returned, weights=[row["windows"] for row in self.validation_batches]))
                matches = []
                if math.isclose(loss, batch_mean, rel_tol=1e-5, abs_tol=1e-7):
                    matches.append("mean_of_returned_batch_losses")
                if math.isclose(loss, weighted_mean, rel_tol=1e-5, abs_tol=1e-7):
                    matches.append("window_weighted_mean_of_returned_batch_losses")
                aggregation = " and ".join(matches) if matches else "native_metric_differs_from_both_batch_summaries"
            step = int(trainer.global_step)
            self.validation_rows.append({"global_step": step, "monitor_loss": loss,
                                         "metric_key": key, "wall_seconds": elapsed,
                                         "recorded_at": now_text(), "windows_visited": count,
                                         "batches": len(returned), "returned_batch_mean": batch_mean,
                                         "returned_batch_window_weighted_mean": weighted_mean,
                                         "observed_aggregation_match": aggregation})
            if self.best_loss is None or loss < self.best_loss:
                self.best_loss, self.best_step = loss, step
                self.best_state = {name: value.detach().cpu().clone()
                                   for name, value in pl_module.state_dict().items()}
                self.best_hash = _atomic_state(torch, self.best_state, best_path)
                self.write_best_identity()
            self.safe_boundary = True
            self.heartbeat(trainer, "RUNNING")

        def on_exception(self, trainer, pl_module, exception):
            # Only a fully finished step/validation boundary can provide a
            # coherent optimizer checkpoint. Mid-step Ctrl+C keeps last.ckpt.
            if isinstance(exception, KeyboardInterrupt) and self.safe_boundary:
                with contextlib.suppress(Exception):
                    atomic_checkpoint(trainer)

        def flush_timing(self):
            schemas = {
                "step_timing.csv": (self.steps, ["global_step", "wall_seconds", "base_loss", "l2sp_regularizer",
                    "alpha_regularizer", "total_loss", "learning_rate"]),
                "validation_timing.csv": (self.validation_rows, ["global_step", "monitor_loss", "metric_key",
                    "wall_seconds", "recorded_at", "windows_visited", "batches", "returned_batch_mean",
                    "returned_batch_window_weighted_mean", "observed_aggregation_match"])}
            for filename, (rows, fields) in schemas.items():
                target = job_dir / filename
                temporary = target.with_name("." + filename + "." + uuid.uuid4().hex + ".tmp")
                with temporary.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader()
                    writer.writerows(rows)
                _replace_retry(temporary, target)

        def heartbeat(self, trainer, status):
            fit_elapsed = (fitting_seconds_final if fitting_seconds_final is not None else
                           time.perf_counter() - fitting_started if fitting_started is not None else 0.0)
            ledger.update(status, fit_seconds=fit_elapsed, global_step=int(trainer.global_step))
            self.flush_timing()
            _atomic_json(job_dir / "training_audit.json",
                         {"status": status, "fingerprint": spec["fingerprint"],
                          "global_step": int(trainer.global_step),
                          "configured_max_steps": fit["max_steps"],
                          "best_step": self.best_step, "best_monitor_loss": self.best_loss,
                          "validation_checks": len(self.validation_rows),
                          "attempt_id": ledger.attempt_id,
                          "wall_seconds_this_attempt": ledger.payload["wall_seconds"],
                          "fit_seconds_this_attempt": fit_elapsed,
                          "attempt_time_totals": ledger.totals(),
                          "updated_at": now_text(), "pid": os.getpid(),
                          "test_predictions_generated": False})

    audit = Audit()

    class AtomicCheckpoint(ModelCheckpoint):
        """Source checkpoint interval with an atomic full-checkpoint replacement."""
        def __init__(self):
            super().__init__(dirpath=str(checkpoint_dir), save_top_k=0, save_last=False,
                             every_n_train_steps=fit["checkpoint_interval_steps"],
                             save_on_train_epoch_end=False)

        @property
        def state_key(self):
            return "EWELD.EightModel.AtomicFullCheckpoint.v1"

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            if trainer.global_step and trainer.global_step % fit["checkpoint_interval_steps"] == 0:
                # At coincident validation/checkpoint steps, save after fresh
                # monitor aggregation and native early-stopping callback state.
                if trainer.global_step % fit["val_check_steps"] != 0:
                    atomic_checkpoint(trainer)

        def on_validation_end(self, trainer, pl_module):
            if not trainer.sanity_checking and trainer.global_step and trainer.global_step % fit["checkpoint_interval_steps"] == 0:
                atomic_checkpoint(trainer)

        def on_train_epoch_end(self, trainer, pl_module):
            pass

    checkpointer = AtomicCheckpoint()
    alias = f"eweld_{spec['model']}_{spec['method']}_s{spec['seed']}"
    model, constructor = source.build_model(
        cfg, spec["model"], 504, spec["seed"], fit["max_steps"], len(spec["ids"]),
        [audit, checkpointer], alias)
    if getattr(model, "start_padding_enabled", False):
        raise TrainingContractError("Native model start padding is enabled; expected full H504 grid.")
    if getattr(model, "hist_exog_list", None) or getattr(model, "futr_exog_list", None) or getattr(model, "stat_exog_list", None):
        raise TrainingContractError("EWELD models cannot silently include exogenous variables.")
    if str(getattr(model, "scaler_type", cfg["scaler_type"])) != "robust":
        raise TrainingContractError("Source robust temporal scaler was not constructed.")
    if type(model.loss).__name__ != "MAE" or type(model.valid_loss).__name__ != "MAE":
        raise TrainingContractError("The native base/validation loss must remain MAE.")
    native_sources = _write_native_sources(model, job_dir)
    probe = probe_native_window_normalization(model, job_dir, len(spec["ids"]) if multivariate else 1)
    install_approved_windows(model)
    transfer = {"method": spec["method"], "transferred_parameter_fraction": 0.0}
    anchors = {}
    if anchor_meta:
        transfer, anchors = load_anchor(model, Path(spec["anchor_state_path"]),
                                        allow_partial=multivariate, minimum_fraction=.5 if multivariate else 1.)
    worker.install_explicit_batch_transfer(model)
    worker.install_forward_device_guard(model, job_dir)
    anchor_cache = {}
    original_training_fn = type(model).training_step

    def approved_training_step(self, token_batch, batch_idx):
        step = int(self.trainer.global_step)
        sampled = train_bank.training_sample(
            seed=spec["seed"], global_step=step,
            series_batch_size=fit["batch_profile"]["batch_size"],
            windows_batch_size=fit["batch_profile"]["windows_batch_size"],
            multivariate=multivariate)
        device = next(self.parameters()).device
        batch = make_approved_batch(sampled, device=device, prediction=False)
        old_val, old_test = self.val_size, self.test_size
        old_batch = self.windows_batch_size
        self.val_size, self.test_size, self.windows_batch_size = 0, 0, None
        try:
            output = original_training_fn(self, batch, batch_idx)
        finally:
            self.val_size, self.test_size, self.windows_batch_size = old_val, old_test, old_batch
        base_loss = output["loss"] if isinstance(output, Mapping) else output
        penalty = torch_l2sp_penalty(self, anchors, epsilon=1e-8, cache=anchor_cache) if anchors and spec["method"] == "l2sp" else base_loss.new_zeros(())
        total = base_loss + fit["alpha"] * penalty
        if not torch.isfinite(base_loss).all() or not torch.isfinite(total).all():
            raise TrainingContractError("Non-finite native base/augmented training loss.")
        self._eweld8_last_loss_parts = {
            "base_loss": float(base_loss.detach().cpu()),
            "regularizer": float(penalty.detach().cpu()),
            "alpha_regularizer": float((fit["alpha"] * penalty).detach().cpu()),
            "total_loss": float(total.detach().cpu())}
        if isinstance(output, Mapping):
            return {**output, "loss": total}
        return total

    model.training_step = types.MethodType(approved_training_step, model)
    model.val_size, model.test_size = 24, 0

    class StepTokens(Dataset):
        def __len__(self):
            return fit["max_steps"]
        def __getitem__(self, item):
            return int(item)

    class MonitorWindows(Dataset):
        def __len__(self): return monitor_count
        def __getitem__(self, item): return int(item)

    def collate_monitor(indices):
        sample=monitor_bank.get_batch(np.asarray(indices,dtype=np.int64), multivariate=multivariate)
        return make_approved_batch(sample, device=None, prediction=False)

    # DataLoader creates iterator base seeds even with num_workers=0. Isolate
    # those seeds so recreating a loader on resume cannot advance model RNG.
    train_loader_rng = torch.Generator().manual_seed(spec["seed"])
    monitor_loader_rng = torch.Generator().manual_seed(spec["seed"] + 1)
    train_loader = DataLoader(StepTokens(), batch_size=1, shuffle=False, num_workers=0,
                             generator=train_loader_rng)
    monitor_loader = DataLoader(
        MonitorWindows(), batch_size=fit["batch_profile"]["inference_windows_batch_size"],
        shuffle=False, num_workers=0, collate_fn=collate_monitor, generator=monitor_loader_rng)
    optimizer_preview = model.configure_optimizers()
    optimizer = optimizer_preview.get("optimizer") if isinstance(optimizer_preview, Mapping) else None
    if optimizer is None:
        raise TrainingContractError("Unexpected native configure_optimizers result.")
    scheduler_cfg = optimizer_preview.get("lr_scheduler", {})
    scheduler = scheduler_cfg.get("scheduler") if isinstance(scheduler_cfg, Mapping) else scheduler_cfg
    if type(scheduler).__name__ != "StepLR":
        raise TrainingContractError("Source StepLR was not retained by native runtime.")
    if isinstance(scheduler_cfg, Mapping) and scheduler_cfg.get("interval", "epoch") != "step":
        raise TrainingContractError("StepLR must advance by optimizer step, not by adapter epoch.")
    constructor.update(
        backend_version=BACKEND_VERSION, fit_contract=fit, runtime=runtime,
        transfer=transfer, anchor=anchor_meta,
        native_constructor_signature=str(inspect.signature(type(model).__init__)),
        native_training_source_sha256=_source_hash(original_training_fn),
        native_validation_source_sha256=_source_hash(type(model).validation_step),
        native_validation_epoch_end_source_sha256=_source_hash(getattr(type(model), "on_validation_epoch_end", None)),
        native_optimizer_source_sha256=_source_hash(type(model).configure_optimizers),
        native_optimizer_class=type(optimizer).__module__ + "." + type(optimizer).__name__,
        native_optimizer_defaults=_json_value(optimizer.defaults),
        native_optimizer_module_file_sha256=_module_file_hash(type(optimizer)),
        native_scheduler_class=type(scheduler).__module__ + "." + type(scheduler).__name__,
        native_scheduler_settings=_json_value(scheduler_cfg),
        native_early_stopping_settings=_json_value(getattr(model, "_early_stop_kwargs", None)),
        native_temporal_scaler_class=type(model.scaler).__module__ + "." + type(model.scaler).__name__,
        native_temporal_scaler_source_sha256=_source_hash(type(model.scaler)),
        native_temporal_scaler_module_file_sha256=_module_file_hash(type(model.scaler)),
        native_source_captures=native_sources,
        normalization_probe=probe,
        sampling_deviation="explicit daily00 bank; native unrestricted sliding not used",
        multivariate_adapter="fixed ordered series on union origins; approved per-customer target mask; no intersection reduction",
        missing_history_adapter="released-mask0 plus fixed storage0; native core behavior preserved; no invented observed values",
        validation_batching="all fixed monitor windows, chunked by inference_windows_batch_size",
        valid_batch_size_role="constructor value retained; external monitor loader does not batch customers by this field",
        validation_aggregation="unmodified native validation_step/on_validation_epoch_end; captured source and observed batch-summary comparisons are recorded, without an a priori uniform-window-weighting claim",
        history_imputation="none; storage0 accompanied by released_mask0")
    _atomic_json(job_dir / "constructor_audit.json", constructor)
    del optimizer_preview, optimizer, scheduler
    model._restart_seed(spec["seed"])
    trainer_kwargs = dict(model.trainer_kwargs)
    trainer_kwargs.update(val_check_interval=int(fit["val_check_steps"]),
                          check_val_every_n_epoch=None, num_sanity_val_steps=0,
                          default_root_dir=str(job_dir))
    trainer = pl.Trainer(**trainer_kwargs)
    constructor["effective_early_stopping_callbacks"] = [
        {name: _json_value(getattr(callback, name, None)) for name in (
            "monitor", "mode", "min_delta", "patience", "strict", "check_finite",
            "stopping_threshold", "divergence_threshold", "_check_on_train_epoch_end")}
        for callback in trainer.callbacks if type(callback).__name__ == "EarlyStopping"]
    if not constructor["effective_early_stopping_callbacks"]:
        raise TrainingContractError("Source native EarlyStopping callback was not installed.")
    _atomic_json(job_dir / "constructor_audit.json", constructor)
    def checked_resume_file(path: Path, sidecar: Path) -> dict:
        checkpoint = _torch_load(torch, path, map_location="cpu", weights_only=False)
        qualification = qualify_resume_checkpoint(checkpoint, identity, sampler_identity,
                                                device=cfg["accelerator"])
        digest = sha256_file(path)
        if sidecar.exists():
            metadata = _read_json(sidecar)
            if metadata.get("fingerprint") != spec["fingerprint"]:
                raise TrainingContractError("Checkpoint sidecar fingerprint mismatch.")
            if metadata.get("sha256") != digest:
                raise TrainingContractError("Checkpoint sidecar SHA256 mismatch.")
            if int(metadata.get("global_step", -1)) != int(checkpoint.get("global_step", -2)):
                raise TrainingContractError("Checkpoint sidecar optimizer-step mismatch.")
        return {"path": str(path), "sha256": digest, "global_step": int(checkpoint["global_step"]),
                "full_state_qualification": qualification,
                "sidecar_status": "VERIFIED" if sidecar.exists() else "MISSING_INTERNAL_FULL_IDENTITY_VERIFIED"}

    resume_path = None
    resume_report = {"status": "FRESH_INITIALIZATION", "global_step": 0}
    if checkpoint_path.exists() or previous_checkpoint_path.exists():
        try:
            resume_report = checked_resume_file(checkpoint_path, checkpoint_dir / "last.identity.json")
            resume_report["status"] = "RESUMED_LAST_FULL_CHECKPOINT"
            resume_path = checkpoint_path
        except Exception as primary_error:
            if not previous_checkpoint_path.is_file():
                raise TrainingContractError(
                    "Newest checkpoint is invalid and no previous full checkpoint is available; "
                    "the job will not silently restart from step0.") from primary_error
            try:
                resume_report = checked_resume_file(previous_checkpoint_path, checkpoint_dir / "last.previous.identity.json")
            except Exception as previous_error:
                raise TrainingContractError(
                    "Both latest and previous checkpoints are invalid; the job will not silently restart.") from previous_error
            resume_report.update(status="RECOVERED_PREVIOUS_FULL_CHECKPOINT",
                                 latest_checkpoint_error=f"{type(primary_error).__name__}: {primary_error}")
            if checkpoint_path.exists():
                quarantine = checkpoint_dir / ("last.invalid_" + ledger.attempt_id + ".ckpt")
                _replace_retry(checkpoint_path, quarantine)
                resume_report["invalid_checkpoint_preserved_at"] = str(quarantine)
            resume_path = previous_checkpoint_path
    elif ledger.totals()["attempts"] > 1:
        resume_report["status"] = "RESTART_UNFINISHED_JOB_NO_COMMITTED_FULL_CHECKPOINT"
    _atomic_json(job_dir / "resume_audit.json", resume_report)
    resumed = resume_path is not None
    if cfg["accelerator"] == "gpu":
        torch.cuda.reset_peak_memory_stats()
    fitting_started = time.perf_counter()
    try:
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=monitor_loader,
                    ckpt_path=str(resume_path) if resumed else None)
        sync_gpu()
        fit_seconds = time.perf_counter() - fitting_started
        fitting_seconds_final = fit_seconds
        if bool(getattr(trainer, "interrupted", False)) or "interrupted" in str(getattr(trainer.state, "status", "")).lower():
            raise TrainingContractError("Trainer was interrupted; this job is incomplete and cannot be reused as COMPLETE.")
        if int(trainer.global_step) >= fit["max_steps"]:
            termination_reason = "max_steps"
        else:
            native_early_stops = [callback for callback in trainer.callbacks
                                  if type(callback).__name__ == "EarlyStopping"]
            stopped_by_monitor = bool(trainer.should_stop) and any(
                int(getattr(callback, "wait_count", 0)) >= int(getattr(callback, "patience", fit["early_stop_patience_steps"]))
                for callback in native_early_stops)
            if not stopped_by_monitor:
                raise TrainingContractError("Trainer stopped before max_steps without confirmed native monitor early stopping.")
            termination_reason = "native_monitor_early_stopping"
        if audit.best_loss is None or not math.isfinite(audit.best_loss) or not best_path.exists():
            raise TrainingContractError("No finite monitor-selected best state was produced.")
        atomic_checkpoint(trainer)
        best_state = _torch_load(torch, best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best_state, strict=True)
        audit.flush_timing()
        step_times = np.asarray([row["wall_seconds"] for row in audit.steps], float)
        validation_times = np.asarray([row["wall_seconds"] for row in audit.validation_rows], float)
        memory = _process_memory()
        audit.heartbeat(trainer, "COMPLETE")
        ledger.update("COMPLETE", fit_seconds=fit_seconds, global_step=int(trainer.global_step))
        attempt_totals = ledger.totals()
        timing = {"wall_seconds": ledger.payload["wall_seconds"],
                  "wall_seconds_this_attempt": ledger.payload["wall_seconds"],
                  "cumulative_wall_seconds": attempt_totals["cumulative_wall_seconds"],
                  "fit_seconds": fit_seconds, "fit_seconds_this_attempt": fit_seconds,
                  "cumulative_fit_seconds": attempt_totals["cumulative_fit_seconds"],
                  "fit_seconds_all_committed_attempts": audit.prior_elapsed + fit_seconds,
                  "train_step_seconds": duration_summary(step_times),
                  "validation_seconds": duration_summary(validation_times),
                  "attempt_time_totals": attempt_totals,
                  "sample_scope": "committed optimizer trajectory plus this attempt; replayed or uncommitted attempt tails excluded from step/validation samples",
                  "step_timing_scope": "synchronized native training and optimizer step, including window selection and device transfer; checkpoint and monitor time excluded"}
        summary = {
            "status": "COMPLETE", "fingerprint": spec["fingerprint"], "reused": False,
            "model": spec["model"], "method": spec["method"], "seed": spec["seed"],
            "ids": spec["ids"], "fit_contract": fit,
            "started_at": started_wall, "completed_at": now_text(),
            **timing, "timing": timing, "attempt_id": ledger.attempt_id,
            "resumed_from_full_checkpoint": resumed, "end_step": int(trainer.global_step),
            "resume_audit": resume_report,
            "best_step": audit.best_step, "best_monitor_loss": audit.best_loss,
            "best_loss": audit.best_loss, "termination_reason": termination_reason,
            "validation_checks": len(audit.validation_rows),
            "step_seconds_mean": float(step_times.mean()) if len(step_times) else None,
            "step_seconds_p50": float(np.median(step_times)) if len(step_times) else None,
            "step_seconds_p90": float(np.quantile(step_times, .9)) if len(step_times) else None,
            "validation_seconds_total": float(validation_times.sum()),
            "validation_seconds_mean": float(validation_times.mean()) if len(validation_times) else None,
            "device": runtime["device"], "runtime": runtime,
            "cpu_peak_rss_sampled_bytes": audit.cpu_peak_sampled or None,
            "cpu_process_lifetime_peak_rss_bytes": memory.get("process_lifetime_peak_rss_bytes"),
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()) if cfg["accelerator"] == "gpu" else None,
            "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()) if cfg["accelerator"] == "gpu" else None,
            "best_state_path": str(best_path), "best_state_sha256": sha256_file(best_path),
            "last_checkpoint_path": str(checkpoint_path), "last_checkpoint_sha256": sha256_file(checkpoint_path),
            "anchor": anchor_meta, "train_windows": int(train_bank.n_univariate),
            "monitor_windows": int(monitor_bank.n_univariate),
            "train_panel_origins": int(train_bank.n_multivariate),
            "monitor_panel_origins": int(monitor_bank.n_multivariate),
            "actual_local_train_customers": int(train_bank.summary["actual_participating_customers"]),
            "transfer": transfer,
            "technical_only": bool(spec.get("technical_only",False)),
            "stop_reason": termination_reason,
            "best_state_restored": True,
            "selection_prediction_throughput": {"status": "NOT_RUN_OPTIONAL",
                "reason": "Training only; DEV/TEST prediction is a separate command and data-role boundary."},
            "test_predictions_generated": False, "test_errors_computed": False,
            "final_seed_reliability_computed": False,
        }
        _atomic_json(summary_path, summary)
        return summary
    except BaseException as exc:
        with contextlib.suppress(Exception):
            sync_gpu()
        with contextlib.suppress(Exception):
            audit.heartbeat(trainer, "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
        failure = {"status": "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", "fingerprint": spec["fingerprint"],
                   "error_type": type(exc).__name__, "error": str(exc),
                   "updated_at": now_text(), "end_step": int(trainer.global_step),
                   "attempt_id": ledger.attempt_id, "attempt_time_totals": ledger.totals(),
                   "last_checkpoint_path": str(checkpoint_path) if checkpoint_path.exists() else None,
                   "previous_checkpoint_path": str(previous_checkpoint_path) if previous_checkpoint_path.exists() else None,
                   "resume_policy": "last atomically committed full checkpoint, or explicitly reported previous valid full checkpoint recovery; no partial optimizer state or silent step0 restart",
                   "test_predictions_generated": False}
        _atomic_json(job_dir / "job_failure.json", failure)
        raise
    finally:
        del model, trainer, train_bank, monitor_bank
        gc.collect()
        if torch.cuda.is_available():
            with contextlib.suppress(Exception):
                torch.cuda.empty_cache()


def qualify_resume_checkpoint(checkpoint: Mapping, identity: Mapping,
                              sampler_identity: Mapping, *, device: str) -> dict:
    """Qualify full native state without deserializing tensor payloads here.

    Hash and native state loading are separate checks. A weight-only restart,
    lost patience counter, changed data/sample order or incomplete best history
    cannot be labelled resume. Before the first scheduled validation there is
    legitimately no selected best state; that explicit initial state is retained.
    """
    def require(condition, message):
        if not condition:
            raise TrainingContractError("Full-state resume rejected: " + message)

    require(isinstance(checkpoint, Mapping), "checkpoint is not a mapping")
    require(checkpoint.get("jeet_eweld8_identity") == _json_value(identity),
            "scientific/model/runtime identity changed")
    fit = identity["fit_contract"]
    step = checkpoint.get("global_step")
    cap = int(fit["max_steps"])
    interval = int(fit["val_check_steps"])
    patience = int(fit["early_stop_patience_steps"])
    require(isinstance(step, int) and not isinstance(step, bool) and 0 < step <= cap,
            "missing or invalid committed optimizer step")
    require(bool(checkpoint.get("state_dict")) and bool(checkpoint.get("loops")),
            "model tensor or native loop state is missing")
    optimizers = checkpoint.get("optimizer_states", [])
    schedulers = checkpoint.get("lr_schedulers", [])
    require(isinstance(optimizers, list) and len(optimizers) == 1
            and isinstance(optimizers[0], Mapping)
            and bool(optimizers[0].get("state"))
            and bool(optimizers[0].get("param_groups")),
            "native optimizer moments or parameter-group state is missing")
    require(isinstance(schedulers, list) and len(schedulers) == 1
            and isinstance(schedulers[0], Mapping), "native scheduler state is missing")
    schedule = fit["fixed_lr_schedule"]
    scheduler = schedulers[0]
    require(scheduler.get("step_size") == int(schedule["step_size"])
            and scheduler.get("gamma") == float(schedule["gamma"])
            and scheduler.get("last_epoch") == step,
            "StepLR settings or completed step differs")
    rng = checkpoint.get("jeet_eweld8_rng", {})
    require(isinstance(rng, Mapping) and all(k in rng for k in ("python", "numpy", "torch", "cuda"))
            and all(rng[k] is not None for k in ("python", "numpy", "torch")),
            "Python/NumPy/Torch RNG state is incomplete")
    require(device != "gpu" or (rng.get("cuda") is not None and len(rng["cuda"]) > 0),
            "CUDA RNG state is missing")
    require(rng.get("used_cuda_device_indices") == ([0] if device == "gpu" else []),
            "used device RNG policy differs from the fixed single-device job")
    expected_sampler = {**_json_value(sampler_identity), "next_global_step": step}
    require(checkpoint.get("jeet_eweld8_sampler") == expected_sampler,
            "sampler algorithm/data/order/batch/next-step identity differs")
    callbacks = checkpoint.get("callbacks", {})
    require(isinstance(callbacks, Mapping), "callback state is missing")
    audit = callbacks.get("EWELD.EightModel.TimingBestRNG.v1")
    early = [v for k, v in callbacks.items() if "EarlyStopping" in str(k)]
    require(isinstance(audit, Mapping) and len(early) == 1 and isinstance(early[0], Mapping),
            "best-history or native EarlyStopping callback state is missing")
    early = early[0]
    require(all(k in early for k in ("wait_count", "best_score", "patience", "stopped_epoch"))
            and int(early["patience"]) == patience and int(early["wait_count"]) >= 0,
            "early-stop policy/history is incomplete or changed")
    steps = audit.get("steps", [])
    require([int(row.get("global_step", -1)) for row in steps] == list(range(1, step + 1)),
            "committed optimizer/LR history is incomplete or duplicated")
    validations = audit.get("validation_rows", [])
    val_steps = [int(row.get("global_step", -1)) for row in validations]
    expected_regular = list(range(interval, step + 1, interval))
    optional_final = [step] if step == cap and step % interval else []
    require(val_steps in (expected_regular, expected_regular + optional_final),
            "scheduled MONITOR history is incomplete or duplicated")
    best = checkpoint.get("jeet_eweld8_best_info", {})
    require(isinstance(best, Mapping), "best-selection metadata is missing")
    best_state = checkpoint.get("jeet_eweld8_best_state")
    if validations:
        losses = [float(row.get("monitor_loss", float("nan"))) for row in validations]
        require(all(math.isfinite(v) for v in losses), "MONITOR history is nonfinite")
        index = int(np.argmin(losses))
        require(bool(best_state) and best.get("step") == val_steps[index]
                and float(best.get("loss", float("nan"))) == losses[index]
                and audit.get("best_step") == best["step"] and audit.get("best_loss") == best["loss"],
                "monitor-selected best weights/history is missing or inconsistent")
    else:
        require(step < interval and best_state is None and best.get("step") is None
                and best.get("loss") is None and audit.get("best_step") is None
                and audit.get("best_loss") is None and int(early["wait_count"]) == 0,
                "pre-validation initial best/early-stop state is inconsistent")
    return {"status": "PASS", "global_step": step, "monitor_checks": len(validations),
            "best_step": best.get("step"), "best_monitor_loss": best.get("loss"),
            "native_wait_count": int(early["wait_count"]), "patience": patience,
            "optimizer_scheduler_rng_sampler_loops_callbacks_best_history_restored": True,
            "cuda_rng_restore_indices": [0] if device == "gpu" else [],
            "patience_reset": False, "weight_only_warm_restart": False,
            "cross_hardware_bitwise_future_trajectory_claimed": False}


class StructuralTransferFallback(TrainingContractError):
    """A declared original-policy transfer limitation, never a successful fit."""
    def __init__(self, report):
        self.report = dict(report)
        super().__init__("STRUCTURAL_TRANSFER_FALLBACK: compatible parameter fraction "
                         + str(report["transferred_parameter_fraction"]) + " below "
                         + str(report["minimum_compatible_transfer_fraction"]))


def transfer_shape_report(source_shapes: Mapping, target_shapes: Mapping,
                          parameter_shapes: Mapping, *, allow_partial: bool,
                          minimum_fraction: float) -> dict:
    """Pure shape oracle used by preflight and the actual tensor loader."""
    compatible, skipped = [], []
    total = sum(math.prod(tuple(shape)) for shape in parameter_shapes.values())
    count = 0
    for name, shape in source_shapes.items():
        target = target_shapes.get(name)
        if target is not None and tuple(shape) == tuple(target):
            compatible.append(name)
            if name in parameter_shapes:
                count += math.prod(tuple(parameter_shapes[name]))
        else:
            skipped.append({"key": name, "source_shape": list(shape),
                            "target_shape": list(target) if target is not None else None})
    missing = sorted(set(target_shapes) - set(compatible))
    fraction = float(count / total) if total else 0.
    strict_failure = not allow_partial and bool(skipped or missing)
    return {"allow_partial": bool(allow_partial),
            "minimum_compatible_transfer_fraction": float(minimum_fraction),
            "transferred_parameter_fraction": fraction,
            "transferred_parameter_numel": int(count), "total_parameter_numel": int(total),
            "compatible_state_keys": sorted(compatible), "skipped_state_keys": skipped,
            "missing_keys": missing, "unexpected_keys": [],
            "strict_shape_failure": strict_failure,
            "status": "STRUCTURAL_TRANSFER_FALLBACK" if (fraction < minimum_fraction or strict_failure) else "COMPATIBLE_TRANSFER",
            "neural_fit_completed": False,
            "policy_origin": "Original Stage08 series-dependent partial transfer >=0.5; univariate strict1.0"}


def load_anchor(model, path: Path, *, allow_partial: bool, minimum_fraction: float):
    import torch
    source = _torch_load(torch, path, map_location="cpu", weights_only=True)
    if not isinstance(source, Mapping) or not source:
        raise TrainingContractError("Anchor must be a nonempty raw state mapping.")
    if not all(torch.is_tensor(value) for value in source.values()):
        raise TrainingContractError("Anchor has non-tensor state entries.")
    if any(value.is_floating_point() and not bool(torch.isfinite(value).all()) for value in source.values()):
        raise TrainingContractError("Anchor contains nonfinite values; not a structural fallback.")
    target = model.state_dict()
    params = dict(model.named_parameters())
    report = transfer_shape_report({k: tuple(v.shape) for k,v in source.items()},
                                   {k: tuple(v.shape) for k,v in target.items()},
                                   {k: tuple(v.shape) for k,v in params.items()},
                                   allow_partial=allow_partial, minimum_fraction=minimum_fraction)
    if report["status"] != "COMPATIBLE_TRANSFER":
        if allow_partial:
            raise StructuralTransferFallback(report)
        raise TrainingContractError("Strict Global/local state shape mismatch: " + json.dumps(report))
    compatible = {key: source[key] for key in report["compatible_state_keys"]}
    if any(value.dtype != target[key].dtype for key, value in compatible.items()):
        raise TrainingContractError("Compatible anchor tensor dtype differs from the local native model.")
    result = model.load_state_dict(compatible, strict=False)
    if sorted(result.missing_keys) != report["missing_keys"] or result.unexpected_keys:
        raise TrainingContractError("Native transfer restore did not match the shape audit.")
    anchors = {name: source[name].detach().cpu().clone() for name in compatible if name in params}
    if not anchors:
        raise TrainingContractError("No trainable tensor was anchored.")
    return report, anchors


def validate_array_batch(sample: Mapping, *, prediction: bool = False) -> dict:
    """Strict numpy-side window contract; prediction never inspects targets."""
    history = np.asarray(sample["history"])
    mask = np.asarray(sample.get("mask", sample.get("history_mask")))
    if history.ndim != 3 or history.shape[1] != 504 or min(history.shape[0], history.shape[2]) < 1:
        raise TrainingContractError("Expected history[B,504,N].")
    if mask.shape != history.shape or not np.isin(mask, [0,1]).all():
        raise TrainingContractError("History mask shape or values invalid.")
    if not np.isfinite(history).all() or np.any(history[mask == 0] != 0):
        raise TrainingContractError("History requires finite released values and storage0 at mask0.")
    shape = (history.shape[0], 24, history.shape[2])
    if prediction:
        # The actual held-out targets and score mask are deliberately not read.
        target, target_mask = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    else:
        target = np.asarray(sample["target"])
        target_mask = np.asarray(sample["target_mask"])
        if target.shape != shape or target_mask.shape != shape or not np.isin(target_mask,[0,1]).all():
            raise TrainingContractError("Expected target and mask[B,24,N].")
        if not np.isfinite(target).all() or np.any(target[target_mask == 0] != 0):
            raise TrainingContractError("Unapproved targets must be storage0/mask0, never NaN or observed.")
        target_counts = target_mask.sum(axis=1)
        if not np.isin(target_counts,[0,24]).all() or not bool((target_counts > 0).any()):
            raise TrainingContractError("Every scored customer has all24 targets; empty batch prohibited.")
        active = target_counts == 24
        if np.any(mask.sum(axis=1)[active] < 479):
            raise TrainingContractError("Scored customer history fails95% released availability.")
    return {"history":history,"mask":mask,"target":target,"target_mask":target_mask,
            "batch_count":int(history.shape[0]),"n_series":int(history.shape[2])}


def make_approved_batch(sample: Mapping, device=None, *, prediction=False) -> dict:
    import torch
    import pandas as pd
    checked = validate_array_batch(sample, prediction=prediction)
    y = np.concatenate((checked["history"],checked["target"]),axis=1)
    mask = np.concatenate((checked["mask"],checked["target_mask"]),axis=1)
    temporal = torch.from_numpy(np.ascontiguousarray(np.stack((y,mask),axis=2),dtype=np.float32))
    if device is not None: temporal=temporal.to(device=device,non_blocking=False)
    return {"temporal":temporal,"temporal_cols":pd.Index(["y","available_mask"]),
            "y_idx":0,"static":None,"static_cols":None,"_jeet_approved":True}


def install_approved_windows(model) -> None:
    """Replace candidate creation only; native sampling/parse/loss remain active.

    Canonical windows [B,504+24,2,N] are externally fixed by exact customer/origin
    masks. Multivariate inactive channels never cause support intersection loss.
    """
    import torch
    if getattr(model,"_jeet_approved_adapter",False): return
    original_create = model._create_windows
    original_normalize = model._normalization

    def created(this,batch,step,*args,**kwargs):
        if not batch.get("_jeet_approved"):
            return original_create(batch,step,*args,**kwargs)
        if step not in ("train","val","predict"):
            raise TrainingContractError("Unknown native window role: "+str(step))
        temporal=batch["temporal"]
        n = int(getattr(this,"n_series",1)) if bool(getattr(this,"MULTIVARIATE",False)) else 1
        if tuple(temporal.shape[1:])!=(528,2,n):
            raise TrainingContractError("Approved native tensor shape/order differs from model n_series.")
        return (temporal.clone(),None,None,torch.arange(len(temporal),device=temporal.device),
                None,batch["temporal_cols"])

    def normalized(this,windows,y_idx,*args,**kwargs):
        before=windows["temporal"]
        if before.ndim!=4 or before.shape[1]!=528 or before.shape[2]!=2:
            raise TrainingContractError("Pinned NF normalized window shape changed.")
        availability=before[:,:,1,:]
        no_history=availability[:,:504,:].sum(dim=1)==0
        has_target=availability[:,504:,:].sum(dim=1)>0
        if bool((no_history & has_target).any()):
            raise TrainingContractError("Scored customer has no observed history; neutral context cannot make it eligible.")
        inactive=no_history & ~has_target
        result=original_normalize(windows,y_idx,*args,**kwargs)
        if bool(inactive.any()):
            # Native robust statistics of an entirely unavailable context channel
            # may be undefined. A neutral internal representation does not supply
            # an observation: masks stay zero, and this channel has no loss target.
            neutral=inactive[:,None,None,:]
            shift=this.scaler.x_shift
            scale=this.scaler.x_scale
            if shift.ndim!=4 or scale.shape!=shift.shape or shift.shape[0]!=len(inactive) or shift.shape[-1]!=inactive.shape[-1]:
                raise TrainingContractError("Unexpected native robust scaler shape for inactive context.")
            this.scaler.x_shift=torch.where(neutral,torch.zeros_like(shift),shift)
            this.scaler.x_scale=torch.where(neutral,torch.ones_like(scale),scale)
            # No exogenous channels are configured: only target value channel0.
            values=result["temporal"][:,:,0,:]
            result["temporal"][:,:,0,:]=torch.where(inactive[:,None,:],torch.zeros_like(values),values)
            this._jeet_neutral_context_count=int(getattr(this,"_jeet_neutral_context_count",0))+int(inactive.sum())
        if not bool(torch.isfinite(this.scaler.x_shift).all()) or not bool(torch.isfinite(this.scaler.x_scale).all()) or not bool((this.scaler.x_scale>0).all()):
            raise TrainingContractError("Nonfinite native scaler on an observed context channel.")
        if not bool(torch.isfinite(result["temporal"]).all()):
            raise TrainingContractError("Native normalization produced nonfinite window values.")
        return result

    model._create_windows=types.MethodType(created,model)
    model._normalization=types.MethodType(normalized,model)
    model._jeet_native_create=original_create
    model._jeet_native_normalization=original_normalize
    model._jeet_approved_adapter=True
    model._jeet_neutral_context_count=0


def _normalized_parsed(model,batch,step="predict"):
    import torch
    created=model._create_windows(batch,step=step)
    if not isinstance(created,tuple) or len(created)!=6:
        raise TrainingContractError("Pinned NF3.1.9 _create_windows must return six fields.")
    temporal,static,static_cols,condition,weights,columns=created
    count=len(condition)
    if count!=len(batch["temporal"]):
        raise TrainingContractError("Approved-window adapter changed support cardinality.")
    windows=model._sample_windows(windows_temporal=temporal,static=static,static_cols=static_cols,
        temporal_cols=columns,w_idxs=torch.arange(count,device=temporal.device),
        final_condition=condition,sample_weight=weights)
    windows=model._normalization(windows=windows,y_idx=0)
    parsed=model._parse_windows(batch=batch,windows=windows)
    if not isinstance(parsed,tuple) or len(parsed)!=7:
        raise TrainingContractError("Pinned NF _parse_windows must return seven fields.")
    return windows,parsed


def _forward_batch(model,batch):
    import torch
    _,parsed=_normalized_parsed(model,batch)
    history,mask,_,_,hist_exog,futr_exog,stat_exog=parsed
    expected=(len(batch["temporal"]),504,batch["temporal"].shape[-1])
    if tuple(history.shape)!=expected or tuple(mask.shape)!=expected:
        raise TrainingContractError("Native parsed history has unexpected shape/order.")
    output=model({"insample_y":history,"insample_mask":mask,"hist_exog":hist_exog,
                  "futr_exog":futr_exog,"stat_exog":stat_exog})
    output=model.loss.domain_map(output)
    prediction=model._inv_normalization(y_hat=output,y_idx=0)
    shape=(len(batch["temporal"]),24,expected[2])
    if tuple(prediction.shape)==(*shape,1):prediction=prediction[...,0]
    if tuple(prediction.shape)!=shape:
        raise TrainingContractError("Native prediction shape differs from[B,24,N]: "+str(tuple(prediction.shape)))
    if prediction.dtype!=torch.float32 or not bool(torch.isfinite(prediction).all()):
        raise TrainingContractError("Native prediction must be finite float32; no clipping or dropping.")
    return prediction,history,mask


def _synthetic_sample(n_series: int, batch_size=2):
    # Explicitly synthetic and independent of held-out/raw electricity values.
    base=np.linspace(3,53,504,dtype=np.float32)[None,:,None]
    series=np.arange(n_series,dtype=np.float32)[None,None,:]
    history=np.tile(base+series*.07,(batch_size,1,1))
    history += np.arange(batch_size,dtype=np.float32)[:,None,None]*.3
    mask=np.ones_like(history)
    mask[:,31,:]=0;history[:,31,:]=0
    target=np.tile(np.arange(24,dtype=np.float32)[None,:,None]+7,(batch_size,1,n_series))
    return {"history":history,"mask":mask,"target":target,"target_mask":np.ones_like(target)}


def probe_native_window_normalization(model,job_dir: Path,n_series: int=1):
    """Synthetic no-fit gate for actual installed source, every model/series shape."""
    import torch
    import pandas as pd
    report={"schema":"JEET_EWELD8_NATIVE_WINDOW_PROBE_V1","status":"RUNNING",
            "model_fit_performed":False,"synthetic_only":True,"n_series":n_series,
            "create_source_sha256":_source_hash(type(model)._create_windows),
            "normalization_source_sha256":_source_hash(type(model)._normalization),
            "checks":{}}
    device=next(model.parameters()).device
    old={k:getattr(model,k,None) for k in ("val_size","test_size","windows_batch_size")}
    old_mode=model.training
    try:
        if bool(getattr(model,"MULTIVARIATE",False))!=(n_series>1):
            raise TrainingContractError("Model multivariate flag differs from fixed job dimensionality.")
        if getattr(model,"RECURRENT",False):
            raise TrainingContractError("Unexpected recurrent model path.")
        if getattr(model.scaler,"scaler_type",None)!="robust":
            raise TrainingContractError("Native scaler is not robust.")
        sample=_synthetic_sample(n_series)
        # Compare one complete approved panel against the ORIGINAL native creator.
        # Native training adds padded candidates; native sampling must keep exactly
        # the eligible window in the original customer/channel order.
        first={k:v[:1] for k,v in sample.items()}
        canonical=make_approved_batch(first,device,prediction=False)["temporal"]
        if n_series==1:
            original_temporal=canonical[...,0].permute(0,2,1)
        else:
            original_temporal=canonical[0].permute(2,1,0)
        original_batch={"temporal":original_temporal,"temporal_cols":pd.Index(["y","available_mask"]),
                        "y_idx":0,"static":None,"static_cols":None}
        model.val_size,model.test_size,model.windows_batch_size=0,0,None
        native_create=getattr(model,"_jeet_native_create",model._create_windows)
        raw=native_create(original_batch,step="train")
        if not isinstance(raw,tuple) or len(raw)!=6:
            raise TrainingContractError("Native create did not expose pinned six-field contract.")
        temporal,static,sc,condition,weights,columns=raw
        if len(condition)!=1:raise TrainingContractError("Native complete panel did not yield one eligible daily window.")
        w=model._sample_windows(windows_temporal=temporal,static=static,static_cols=sc,
            temporal_cols=columns,w_idxs=torch.arange(1,device=device),
            final_condition=condition,sample_weight=weights)
        if not torch.equal(w["temporal"],canonical):
            raise TrainingContractError("Explicit approved windows differ from native complete-panel assembly.")
        report["checks"]["native_window_shape_order_bytes"]=True
        install_approved_windows(model)
        model.eval()
        with torch.inference_mode():
            batch=make_approved_batch(sample,device,prediction=False)
            base,history,_=_forward_batch(model,batch)
            shift=model.scaler.x_shift.detach().clone();scale=model.scaler.x_scale.detach().clone()
            altered={k:v.copy() for k,v in sample.items()}
            altered["target"][:]=1e7
            changed,_,_=_forward_batch(model,make_approved_batch(altered,device,prediction=False))
            if not torch.equal(base,changed) or not torch.equal(shift,model.scaler.x_shift) or not torch.equal(scale,model.scaler.x_scale):
                raise TrainingContractError("Future target mutation changed normalization or predictions.")
            report["checks"]["future_target_causality_exact"]=True
            mask=sample["mask"].astype(bool)
            # Native statistics must ignore unavailable storage values. This is an
            # audit-only mutation; production always supplies zero at mask0.
            missing_batch=make_approved_batch(sample,device,prediction=False)
            missing_batch["temporal"][:,31,0,:]=1e7
            _,pp=_normalized_parsed(model,missing_batch)
            if not torch.equal(shift,model.scaler.x_shift) or not torch.equal(scale,model.scaler.x_scale):
                raise TrainingContractError("Unavailable storage affected native robust statistics.")
            present=torch.from_numpy(mask).to(device)
            if not torch.equal(history[present],pp[0][present]):
                raise TrainingContractError("Unavailable storage affected observed normalization.")
            report["checks"]["masked_storage_excluded_from_statistics"]=True
            if n_series>1:
                inactive={k:v.copy() for k,v in sample.items()}
                inactive["history"][:,:,-1]=0;inactive["mask"][:,:,-1]=0
                inactive["target"][:,:,-1]=0;inactive["target_mask"][:,:,-1]=0
                ib=make_approved_batch(inactive,device,prediction=False)
                ipred,ihistory,imask=_forward_batch(model,ib)
                if not bool(torch.isfinite(ipred).all()) or not bool((imask[:,:,-1]==0).all()):
                    raise TrainingContractError("Inactive channel propagated nonfinite values or became observed.")
                if not torch.equal(shift[...,:-1],model.scaler.x_shift[...,:-1]) or not torch.equal(scale[...,:-1],model.scaler.x_scale[...,:-1]):
                    raise TrainingContractError("Neutral inactive representation changed an observed channel's scaler.")
                if not bool((ihistory[:,:,-1]==0).all()):
                    raise TrainingContractError("All-unavailable context is not neutral zero.")
                report["checks"]["inactive_all_missing_channel_finite_mask_preserved"]=True
                report["inactive_context_policy"]="mask0 stays0, no scored target; neutral normalized0 with shift0/scale1 only for entirely unavailable context"
        report.update(status="PASS",model_input_shape=list(history.shape),prediction_shape=list(base.shape),
                      native_scaler_class=type(model.scaler).__module__+"."+type(model.scaler).__name__,
                      source_runtime_checked=True)
    except BaseException as exc:
        report.update(status="FAILED",error=type(exc).__name__+": "+str(exc))
        raise
    finally:
        for key,value in old.items():setattr(model,key,value)
        model.train(old_mode)
        _atomic_json(Path(job_dir)/"native_window_probe.json",report)
    return report


def runtime_report(device="gpu"):
    if device not in ("gpu","cpu"):raise TrainingContractError("Explicit gpu/cpu device required.")
    report=require_training_runtime()
    import torch
    report.update(cuda_available=bool(torch.cuda.is_available()),torch_cuda=torch.version.cuda,
                  requested_device=device,device_count=torch.cuda.device_count(),
                  gpu_execution_verified=False,source_native_training_completed=False)
    if torch.cuda.is_available():
        prop=torch.cuda.get_device_properties(0)
        free,total=torch.cuda.mem_get_info(0)
        report.update(gpu_name=prop.name,gpu_total_bytes=int(prop.total_memory),
                      gpu_free_bytes=int(free),gpu_cuda_memory_total_bytes=int(total),
                      compute_capability=[prop.major,prop.minor])
    if device=="gpu" and not torch.cuda.is_available():
        raise TrainingContractError("CUDA unavailable; no environment installation or CPU fallback is performed.")
    return report


def apply_native_execution_policy(fit: Mapping) -> dict:
    """Use the same source precision/thread flags for fit and native inference."""
    import torch
    torch.set_num_threads(int(fit["cpu_threads"]))
    torch.set_float32_matmul_precision("high")
    if fit["tf32_override"] is not None:
        torch.backends.cuda.matmul.allow_tf32=bool(fit["tf32_override"])
        torch.backends.cudnn.allow_tf32=bool(fit["tf32_override"])
        torch.backends.cudnn.benchmark=True
    return {"torch_threads":torch.get_num_threads(),
            "float32_matmul_precision":torch.get_float32_matmul_precision(),
            "cuda_matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32":torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark":torch.backends.cudnn.benchmark}


def spec_from_settings(settings: Mapping, model: str, method: str, seed: int, ids: Sequence[str],
                       *, technical=False, fingerprint="SHAPE_PROBE_ONLY") -> dict:
    """Utility for probe callers; actual job fingerprints are owned by orchestrator."""
    entries=settings.get("models",settings)
    if isinstance(entries,list):
        entries={r["model"]:r for r in entries if isinstance(r,Mapping)}
    entry=dict(entries.get(model,{})) if isinstance(entries,Mapping) else {}
    global_job=method=="global"
    cap=int(entry.get("global_cap" if global_job else "local_cap",
                      LOCKED_GLOBAL_STEPS[model] if global_job else LOCKED_LOCAL_STEPS[model]))
    if technical:cap=min(cap,50 if global_job else 20)
    spec={"model":model,"method":method,"seed":int(seed),"ids":list(ids),
          "fingerprint":fingerprint,"history":504,"horizon":24,
          "max_steps":cap,"alpha":float(entry.get("l2sp_alpha",LOCKED_ALPHA[model])) if method=="l2sp" else 0.,
          "device":settings.get("device","gpu"),"technical_only":bool(technical),
          "batch_profile":entry.get("global_batch_profile" if global_job else "local_batch_profile",entry.get("batch_profile",{}))}
    for key in ("cpu_threads","fixed_lr_schedule"):
        if key in settings:spec[key]=settings[key]
    policy=entry.get("global_training" if global_job else "local_training",{})
    for key in ("learning_rate","val_check_steps","early_stop_patience_steps","checkpoint_interval_steps","tf32","budget_revision"):
        if key in policy:spec[key]=policy[key]
        elif key in entry:spec[key]=entry[key]
    return spec


def shape_transfer_probe(source_root,settings: Mapping,ids_by_cluster: Mapping,out_dir,device="gpu"):
    """All8 Global156 and local66/48/42 shapes; synthetic forward only, no fit."""
    source_root,out_dir=Path(source_root).resolve(),Path(out_dir).resolve()
    out_dir.mkdir(parents=True,exist_ok=True)
    runtime=runtime_report(device)
    import torch
    source,_worker=_load_source_helpers(source_root)
    initial_backend={"cuda_matmul_allow_tf32":torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32":torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark":torch.backends.cudnn.benchmark}
    clusters={int(k):list(v) for k,v in ids_by_cluster.items()}
    if sorted(clusters)!=[0,1,2]:raise TrainingContractError("Expected fixed clusters0/1/2.")
    if [len(clusters[k]) for k in (0,1,2)] != [66,48,42]:
        raise TrainingContractError("Shape review requires the fixed66/48/42 K3 membership dimensions.")
    all_ids=sorted([uid for ids in clusters.values() for uid in ids],key=lambda u:int(u[1:]))
    if len(all_ids)!=len(set(all_ids)):raise TrainingContractError("Duplicate fixed cluster IDs.")
    report={"schema":"JEET_EWELD8_SHAPE_TRANSFER_REPORT_V1","status":"RUNNING", "runtime":runtime,
            "ids_by_cluster":clusters,"global_n_series":len(all_ids),"model_fit_performed":False,
            "records":[],"failures":[],"structural_transfer_fallbacks":[]}
    for name in MODELS:
        folder=out_dir/name;folder.mkdir(exist_ok=True)
        model=None;local=None
        try:
            source.set_seed(42)
            spec=spec_from_settings({**dict(settings),"device":device},name,"global",42,all_ids,technical=True)
            cfg,fit=effective_fit_config(source_root,spec)
            # Each real job has a fresh interpreter; prevent preceding local
            # probe flags leaking into the next model's Global observation.
            torch.backends.cuda.matmul.allow_tf32=initial_backend["cuda_matmul_allow_tf32"]
            torch.backends.cudnn.allow_tf32=initial_backend["cudnn_allow_tf32"]
            torch.backends.cudnn.benchmark=initial_backend["cudnn_benchmark"]
            flags=apply_native_execution_policy(fit)
            model,constructor=source.build_model(cfg,name,504,42,fit["max_steps"],len(all_ids),[],"shape_"+name)
            model.to(torch.device("cuda:0" if device=="gpu" else "cpu"))
            probe=probe_native_window_normalization(model,folder/"global",len(all_ids) if name in SERIES_MODELS else 1)
            native_sources=_write_native_sources(model,folder)
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            global_state=folder/"SYNTHETIC_UNTRAINED_GLOBAL_STATE.pt"
            _atomic_state(torch,state,global_state)
            reloaded=_torch_load(torch,global_state,map_location="cpu",weights_only=True)
            if any(not torch.equal(state[k],reloaded[k]) for k in state):raise TrainingContractError("Synthetic serialization parity failed.")
            report["records"].append({"model":name,"scope":"global","n_series":len(all_ids),
                "native_n_series":len(all_ids) if name in SERIES_MODELS else 1,
                "multivariate":name in SERIES_MODELS,
                "execution_flags":flags,
                "status":"PASS","constructor":constructor,"native_source_captures":native_sources,
                "parameter_shapes":{k:list(v.shape) for k,v in model.named_parameters()},
                "probe":probe,"save_restore_exact":True,"state_role":"synthetic_untrained_not_reusable"})
            del model;model=None
            if torch.cuda.is_available():torch.cuda.empty_cache()
            for cluster,ids in clusters.items():
                source.set_seed(42)
                local_spec=spec_from_settings({**dict(settings),"device":device},name,"scratch",42,ids,technical=True)
                local_cfg,local_fit=effective_fit_config(source_root,local_spec)
                local_flags=apply_native_execution_policy(local_fit)
                local,construction=source.build_model(local_cfg,name,504,42,local_fit["max_steps"],len(ids),[],"shape_local_"+name)
                local.to(torch.device("cuda:0" if device=="gpu" else "cpu"))
                local_probe=probe_native_window_normalization(local,folder/('c'+str(cluster)),len(ids) if name in SERIES_MODELS else 1)
                try:
                    transferred,anchors=load_anchor(local,global_state,allow_partial=name in SERIES_MODELS,
                                                    minimum_fraction=.5 if name in SERIES_MODELS else 1.)
                    del anchors
                except StructuralTransferFallback as exc:
                    transferred=exc.report
                    report["structural_transfer_fallbacks"].append({"model":name,"cluster":cluster,**transferred})
                report["records"].append({"model":name,"scope":"local","cluster":cluster,"n_series":len(ids),
                    "native_n_series":len(ids) if name in SERIES_MODELS else 1,
                    "multivariate":name in SERIES_MODELS,
                    "execution_flags":local_flags,
                    "status":"PASS","constructor":construction,"probe":local_probe,"transfer":transferred,
                    "parameter_shapes":{k:list(v.shape) for k,v in local.named_parameters()},
                    "neural_fit_completed":False})
                del local;local=None
                gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
        except Exception as exc:
            report["failures"].append({"model":name,"error_type":type(exc).__name__,"error":str(exc)})
        finally:
            if model is not None:del model
            if local is not None:del local
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            report["status"]="RUNNING"
            _atomic_json(out_dir/"SHAPE_TRANSFER_REPORT.json",report)
    report["status"]="PASS" if not report["failures"] and len(report["records"])==32 else "FAILED"
    report["gpu_forward_verified"]=bool(device=="gpu" and report["status"]=="PASS")
    _atomic_json(out_dir/"SHAPE_TRANSFER_REPORT.json",report)
    return report


class Predictor:
    """Strict best-state restoration; history-only native inference for all8."""
    def __init__(self,spec: Mapping,summary: Mapping,source_root,device="gpu"):
        self.spec=validate_job_spec(spec)
        self.source_root=Path(source_root).resolve()
        self.summary=dict(summary)
        if self.summary.get("status")!="COMPLETE" or self.summary.get("fingerprint")!=self.spec["fingerprint"]:
            raise TrainingContractError("Prediction requires the matching completed neural fit.")
        if device!=self.spec.get("device","gpu"):
            raise TrainingContractError("Prediction device must match explicit job policy.")
        self.runtime=runtime_report(device)
        import torch
        self.torch=torch
        self.device=torch.device("cuda:0" if device=="gpu" else "cpu")
        self.cfg,self.fit=effective_fit_config(self.source_root,self.spec)
        if self.summary.get("fit_contract")!=_json_value(self.fit):
            raise TrainingContractError("Inference settings differ from the fitted native contract.")
        self.execution_flags=apply_native_execution_policy(self.fit)
        self.state_path=Path(self.summary["best_state_path"])
        if not self.state_path.is_file() or sha256_file(self.state_path)!=self.summary.get("best_state_sha256"):
            raise TrainingContractError("Selected best state is absent or changed.")
        identity=_read_json(self.state_path.parent/"job_identity.json")
        if (identity.get("fingerprint")!=self.spec["fingerprint"]
                or identity.get("source_builder_sha256")!=sha256_file(self.source_root/SOURCE_MODEL_PATH)
                or identity.get("runtime_adapter_sha256") != sha256_file(__file__)):
            raise TrainingContractError("Builder/best state lineage mismatch.")
        if not identity.get("runtime_versions") or any(self.runtime.get(k) != v
                for k,v in identity["runtime_versions"].items()):
            raise TrainingContractError("Prediction runtime versions differ from the fitted job.")
        source,_worker=_load_source_helpers(self.source_root)
        source.set_seed(self.spec["seed"])
        self.model,self.constructor=source.build_model(self.cfg,self.spec["model"],504,self.spec["seed"],
            self.fit["max_steps"],len(self.spec["ids"]),[],"eweld8_inference")
        state=_torch_load(torch,self.state_path,map_location="cpu",weights_only=True)
        expected=self.model.state_dict()
        if set(state)!=set(expected):raise TrainingContractError("Strict saved state key set mismatch.")
        for name,tensor in state.items():
            if not torch.is_tensor(tensor) or tensor.shape!=expected[name].shape or tensor.dtype!=expected[name].dtype:
                raise TrainingContractError("Strict saved state shape/dtype mismatch: "+name)
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise TrainingContractError("Saved state is nonfinite: "+name)
        self.model.load_state_dict(state,strict=True)
        if any(not torch.equal(v.detach().cpu(),state[k]) for k,v in self.model.state_dict().items()):
            raise TrainingContractError("Native state restore changed tensor bytes.")
        self.model.to(self.device)
        self.model.eval()
        install_approved_windows(self.model)
        self.model.val_size,self.model.test_size,self.model.predict_step_size=0,24,24
        self.initial_digest=self._state_digest()
        self.calls=0
        self.batch_size=self.fit["batch_profile"]["inference_windows_batch_size"]
        self.multivariate=self.spec["model"] in SERIES_MODELS
        self.last_report={}
        for method in ("fit","training_step"):
            def forbidden(this,*args,**kwargs):
                raise TrainingContractError("Learning is forbidden inside Predictor.")
            setattr(self.model,method,types.MethodType(forbidden,self.model))

    def _state_digest(self):
        digest=hashlib.sha256()
        for name,value in sorted(self.model.state_dict().items()):
            arr=value.detach().cpu().contiguous().numpy()
            digest.update(name.encode());digest.update(str(arr.dtype).encode())
            digest.update(str(arr.shape).encode());digest.update(arr.tobytes())
        return digest.hexdigest()

    def predict_batch(self,batch: Mapping):
        if len(batch["history"])>self.batch_size:
            raise TrainingContractError("Prediction batch exceeds frozen inference window cap.")
        n=len(self.spec["ids"]) if self.multivariate else 1
        if np.asarray(batch["history"]).shape[-1]!=n:
            raise TrainingContractError("Prediction series dimension/order differs from fitted model.")
        customer_ids = list(batch.get("customer_ids", []))
        if self.multivariate:
            if customer_ids != self.spec["ids"]:
                raise TrainingContractError("Multivariate prediction channel IDs/order changed.")
        elif len(customer_ids) != len(batch["history"]) or not set(customer_ids).issubset(self.spec["ids"]):
            raise TrainingContractError("Univariate prediction customer IDs differ from the fitted job.")
        t0=time.perf_counter()
        with self.torch.inference_mode():
            value,_,_=_forward_batch(self.model,make_approved_batch(batch,self.device,prediction=True))
            if self.device.type=="cuda":self.torch.cuda.synchronize()
            result=value.detach().cpu().numpy().astype(np.float64)
        self.calls+=1
        self.last_report={"batch_windows":len(result),"n_series":n,"wall_seconds":time.perf_counter()-t0,
            "future_targets_read":False,"prediction_clipped":False,
            "inactive_context_count_cumulative":int(getattr(self.model,"_jeet_neutral_context_count",0))}
        return result

    def unchanged_report(self):
        final=self._state_digest()
        if final!=self.initial_digest:raise TrainingContractError("Model state changed during inference.")
        return {"status":"PASS","parameters_unchanged":True,"native_forward_calls":self.calls,
                "best_state_sha256":self.summary["best_state_sha256"],"state_digest":final,
                "fit_calls":0,"optimizer_constructed_by_adapter":False,
                "execution_flags":self.execution_flags,"last_call":self.last_report}

    def close(self):
        self.unchanged_report()
        self.model.to("cpu")
        if self.torch.cuda.is_available():self.torch.cuda.empty_cache()

