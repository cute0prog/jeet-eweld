from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
import traceback
import types
import uuid
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
PROJECT_ROOT = HERE.parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from jeet_final.stage08_adaptation_shrinkage import (
    Stage08Error,
    atomic_csv,
    atomic_json,
    atomic_parquet,
    enqueue_postprocess,
    now_text,
    read_json,
    replace_with_retry,
    resolve_paths,
    sha256_file,
)


def setup_logger(job_dir: Path, attempt: int) -> logging.Logger:
    logger = logging.getLogger(f"stage08.{job_dir.name}.{attempt}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    job_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(job_dir / f"attempt_{attempt:02d}.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    logger.addHandler(logging.StreamHandler(sys.stdout))
    return logger


def write_runtime_audit(
    path: Path,
    payload: Mapping[str, Any],
) -> None:
    """Write diagnostic audit data without risking a training failure.

    The canonical file is attempted with normal atomic semantics, including
    Windows lock retries. If it remains locked, an immutable sidecar is
    written. A diagnostic file is useful, but inability to replace it must not
    invalidate model training or scientific results.
    """
    canonical = Path(path)
    try:
        atomic_json(canonical, payload)
        return
    except OSError as exc:
        sidecar = canonical.with_name(
            f"{canonical.stem}.fallback."
            f"{os.getpid()}.{time.time_ns()}.{uuid.uuid4().hex}"
            f"{canonical.suffix}"
        )
        fallback_payload = {
            **dict(payload),
            "_audit_fallback": True,
            "_canonical_path": str(canonical),
            "_canonical_error": (
                f"{type(exc).__name__}: {exc}"
            ),
            "_fallback_created_at": now_text(),
        }
        try:
            # A unique destination avoids replacing a locked file.
            sidecar.parent.mkdir(parents=True, exist_ok=True)
            with sidecar.open(
                "x",
                encoding="utf-8",
                newline="",
            ) as handle:
                json.dump(
                    fallback_payload,
                    handle,
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
                handle.flush()
                os.fsync(handle.fileno())
            print(
                "[08 AUDIT FALLBACK] "
                f"{canonical.name} -> {sidecar.name}",
                flush=True,
            )
        except Exception as fallback_exc:
            print(
                "[08 AUDIT WARNING] diagnostic write failed: "
                f"canonical={canonical}; "
                f"primary={type(exc).__name__}: {exc}; "
                f"fallback={type(fallback_exc).__name__}: "
                f"{fallback_exc}",
                flush=True,
            )


def next_attempt(job_dir: Path) -> int:
    path = job_dir / "attempt_count.json"
    old = 0
    if path.exists():
        try:
            old = int(read_json(path).get("attempt", 0))
        except Exception:
            old = 0
    attempt = old + 1
    atomic_json(path, {"attempt": attempt, "updated_at": now_text()})
    return attempt


def atomic_torch_state(model: Any, path: Path) -> dict[str, Any]:
    import torch

    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    replace_with_retry(tmp, path)
    return {
        "tensor_count": len(state),
        "file_size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def make_best_state_callback(job_dir: Path, max_steps: int):
    import pytorch_lightning as pl

    audit_path = job_dir / "training_audit.json"
    trajectory_path = job_dir / "validation_trajectory.csv"
    best_path = job_dir / "best_validation_state.pt"
    heartbeat_path = job_dir / "HEARTBEAT.json"

    class BestState(pl.Callback):
        @property
        def state_key(self) -> str:
            return "JEET.Stage08BestState.v1"

        def __init__(self) -> None:
            super().__init__()
            self.best_loss: float | None = None
            self.best_step: int | None = None
            self.validation_checks = 0
            self.history: list[dict[str, Any]] = []

        def state_dict(self) -> dict[str, Any]:
            return {
                "best_loss": self.best_loss,
                "best_step": self.best_step,
                "validation_checks": self.validation_checks,
                "history": self.history,
            }

        def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
            if state_dict.get("best_loss") is not None:
                self.best_loss = float(state_dict["best_loss"])
            if state_dict.get("best_step") is not None:
                self.best_step = int(state_dict["best_step"])
            self.validation_checks = int(state_dict.get("validation_checks", 0))
            self.history = list(state_dict.get("history", []))

        @staticmethod
        def scalar(value: Any) -> float | None:
            try:
                if hasattr(value, "detach"):
                    value = value.detach().cpu()
                if hasattr(value, "item"):
                    value = value.item()
                value = float(value)
                return value if np.isfinite(value) else None
            except Exception:
                return None

        def validation_loss(self, trainer: pl.Trainer) -> float | None:
            metrics = dict(getattr(trainer, "callback_metrics", {}))
            for name in (
                "ptl/val_loss", "valid_loss", "val_loss",
                "valid_loss_epoch", "val_loss_epoch",
            ):
                if name in metrics:
                    value = self.scalar(metrics[name])
                    if value is not None:
                        return value
            for name, raw in metrics.items():
                low = str(name).lower()
                if "loss" in low and ("val" in low or "valid" in low):
                    value = self.scalar(raw)
                    if value is not None:
                        return value
            return None

        def write(self, trainer: pl.Trainer, status: str) -> None:
            payload = {
                "status": status,
                "updated_at": now_text(),
                "actual_global_step": int(getattr(trainer, "global_step", 0)),
                "max_steps": int(max_steps),
                "validation_checks": int(self.validation_checks),
                "best_validation_loss": self.best_loss,
                "best_global_step": self.best_step,
                "best_state_path": str(best_path),
            }
            write_runtime_audit(audit_path, payload)
            if self.history:
                atomic_csv(trajectory_path, pd.DataFrame(self.history))
            atomic_json(heartbeat_path, payload)

        def on_fit_start(self, trainer, pl_module) -> None:
            self.write(trainer, "running")

        def on_validation_epoch_end(self, trainer, pl_module) -> None:
            if bool(getattr(trainer, "sanity_checking", False)):
                return
            loss = self.validation_loss(trainer)
            if loss is None:
                return
            step = int(trainer.global_step)
            self.validation_checks += 1
            self.history.append({
                "global_step": step,
                "validation_loss": float(loss),
                "recorded_at": now_text(),
            })
            if self.best_loss is None or loss < self.best_loss:
                self.best_loss = float(loss)
                self.best_step = step
                atomic_torch_state(pl_module, best_path)
            self.write(trainer, "running")

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
            if int(trainer.global_step) and int(trainer.global_step) % 100 == 0:
                self.write(trainer, "running")

        def on_fit_end(self, trainer, pl_module) -> None:
            if not best_path.exists():
                atomic_torch_state(pl_module, best_path)
                self.best_step = int(trainer.global_step)
            self.write(trainer, "completed")

    return BestState()


def make_interrupt_once(job_dir: Path, step: int | None):
    import pytorch_lightning as pl

    marker = job_dir / "INTENTIONAL_INTERRUPT_TRIGGERED"

    class InterruptOnce(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
            if step is None or marker.exists():
                return
            if int(trainer.global_step) >= int(step):
                marker.write_text(now_text(), encoding="utf-8")
                os._exit(91)

    return InterruptOnce()


def install_resumable_fit(model: Any, resume_checkpoint: Path | None) -> None:
    def local_fit(
        self: Any,
        dataset: Any,
        batch_size: int,
        valid_batch_size: int = 1024,
        val_size: int = 0,
        test_size: int = 0,
        random_seed: int | None = None,
        shuffle_train: bool = True,
        distributed_config: Any = None,
    ) -> Any:
        import pytorch_lightning as pl
        from pytorch_lightning.callbacks.early_stopping import EarlyStopping
        from neuralforecast.tsdataset import (
            BaseTimeSeriesDataset,
            TimeSeriesDataModule,
            _DistributedTimeSeriesDataModule,
        )

        if distributed_config is not None:
            raise Stage08Error("Stage 08 resume supports local single-GPU fit only")
        self._check_exog(dataset)
        self._restart_seed(random_seed)
        self.val_size = val_size
        self.test_size = test_size
        constructor = (
            TimeSeriesDataModule
            if isinstance(dataset, BaseTimeSeriesDataset)
            else _DistributedTimeSeriesDataModule
        )
        datamodule = constructor(
            dataset=dataset,
            batch_size=batch_size,
            valid_batch_size=valid_batch_size,
            drop_last=self.drop_last_loader,
            shuffle_train=shuffle_train,
            **(self.dataloader_kwargs or {}),
        )
        self.trainer_kwargs["val_check_interval"] = int(min(self.val_check_steps, self.max_steps))
        self.trainer_kwargs["check_val_every_n_epoch"] = None
        if resume_checkpoint is None and self._early_stop_cb is not None and self._early_stop_kwargs is not None:
            callbacks = self.trainer_kwargs.get("callbacks") or []
            for index, callback in enumerate(callbacks):
                if callback is self._early_stop_cb:
                    self._early_stop_cb = EarlyStopping(**self._early_stop_kwargs)
                    callbacks[index] = self._early_stop_cb
                    break
        trainer = pl.Trainer(**self.trainer_kwargs)
        trainer.fit(
            self,
            datamodule=datamodule,
            ckpt_path=str(resume_checkpoint) if resume_checkpoint else None,
        )
        self.metrics = trainer.callback_metrics
        self._stage08_fit_summary = {
            "actual_global_step": int(trainer.global_step),
            "current_epoch": int(trainer.current_epoch),
            "should_stop": bool(trainer.should_stop),
            "resumed": resume_checkpoint is not None,
            "resume_checkpoint": str(resume_checkpoint) if resume_checkpoint else None,
        }
        self.__dict__.pop("_trainer", None)
        return self

    model._fit = types.MethodType(local_fit, model)


def load_compatible_anchor(
    model: Any,
    state_path: Path,
    allow_partial: bool,
    minimum_fraction: float,
) -> dict[str, Any]:
    import torch

    source = torch.load(state_path, map_location="cpu", weights_only=True)
    target = model.state_dict()
    parameters = dict(model.named_parameters())
    compatible: dict[str, Any] = {}
    skipped = []
    transferred_numel = 0
    total_numel = sum(p.numel() for p in model.parameters())
    for key, value in source.items():
        if key in target and tuple(target[key].shape) == tuple(value.shape):
            compatible[key] = value
            if key in parameters:
                transferred_numel += parameters[key].numel()
        else:
            skipped.append({
                "key": key,
                "source_shape": list(value.shape),
                "target_shape": list(target[key].shape) if key in target else None,
            })
    missing = [key for key in target if key not in compatible]
    if not allow_partial and (skipped or missing):
        raise Stage08Error(
            f"Strict global transfer failed: skipped={len(skipped)}, missing={len(missing)}"
        )
    result = model.load_state_dict(compatible, strict=False)
    fraction = float(transferred_numel / total_numel) if total_numel else 0.0
    if fraction < float(minimum_fraction):
        raise Stage08Error(f"Transfer fraction too low: {fraction:.4f}")
    return {
        "allow_partial": bool(allow_partial),
        "transferred_parameter_fraction": fraction,
        "transferred_parameter_numel": int(transferred_numel),
        "total_parameter_numel": int(total_numel),
        "skipped_state_keys": skipped,
        "missing_keys": list(getattr(result, "missing_keys", [])),
        "unexpected_keys": list(getattr(result, "unexpected_keys", [])),
        "anchor_tensors": {
            key: value.detach().cpu().clone()
            for key, value in compatible.items()
            if key in parameters
        },
    }


def move_batch_to_device(value: Any, device: Any) -> Any:
    """Recursively move tensors in NeuralForecast batches to a device."""
    import torch

    if torch.is_tensor(value):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, Mapping):
        return type(value)(
            (key, move_batch_to_device(item, device))
            for key, item in value.items()
        )
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(
            *(move_batch_to_device(item, device) for item in value)
        )
    if isinstance(value, tuple):
        return tuple(move_batch_to_device(item, device) for item in value)
    if isinstance(value, list):
        return [move_batch_to_device(item, device) for item in value]
    return value


def install_explicit_batch_transfer(model: Any) -> None:
    """Defensively override Lightning batch transfer for NF containers."""
    def transfer_batch_to_device(
        self: Any,
        batch: Any,
        device: Any,
        dataloader_idx: int,
    ) -> Any:
        return move_batch_to_device(batch, device)

    model.transfer_batch_to_device = types.MethodType(
        transfer_batch_to_device,
        model,
    )


def make_device_consistency_callback(job_dir: Path):
    import pytorch_lightning as pl

    class DeviceConsistency(pl.Callback):
        @staticmethod
        def summary(module: Any) -> dict[str, list[str]]:
            return {
                "parameter_devices": sorted({
                    str(parameter.device)
                    for parameter in module.parameters()
                }),
                "buffer_devices": sorted({
                    str(buffer.device)
                    for buffer in module.buffers()
                }),
            }

        def on_fit_start(self, trainer, pl_module) -> None:
            root_device = trainer.strategy.root_device
            pl_module.to(root_device)
            summary = self.summary(pl_module)
            write_runtime_audit(
                job_dir / "device_audit.json",
                {
                    "status": "fit_start",
                    "recorded_at": now_text(),
                    "trainer_root_device": str(root_device),
                    **summary,
                },
            )
            unexpected = [
                device
                for device in (
                    summary["parameter_devices"]
                    + summary["buffer_devices"]
                )
                if device != str(root_device)
            ]
            if unexpected:
                raise Stage08Error(
                    "Model parameters or buffers remain on an unexpected "
                    f"device: root={root_device}, "
                    f"found={sorted(set(unexpected))}"
                )

        def on_train_batch_start(
            self,
            trainer,
            pl_module,
            batch,
            batch_idx,
        ) -> None:
            if batch_idx != 0:
                return
            import torch

            devices: set[str] = set()

            def collect(value: Any) -> None:
                if torch.is_tensor(value):
                    devices.add(str(value.device))
                elif isinstance(value, Mapping):
                    for item in value.values():
                        collect(item)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        collect(item)

            collect(batch)
            audit_path = job_dir / "device_audit.json"
            payload = (
                read_json(audit_path)
                if audit_path.exists()
                else {}
            )
            payload.update({
                "status": "first_train_batch",
                "first_batch_devices": sorted(devices),
                "updated_at": now_text(),
            })
            atomic_json(audit_path, payload)
            expected = str(trainer.strategy.root_device)
            unexpected = [
                device for device in devices
                if device != expected
            ]
            if unexpected:
                raise Stage08Error(
                    "Training batch contains tensors on an unexpected "
                    f"device: root={expected}, "
                    f"found={sorted(set(unexpected))}"
                )

    return DeviceConsistency()


def prepare_external_fitted_neuralforecast(
    nf: Any,
    *,
    source_state_path: Path,
    expected_state_sha256: str | None,
) -> dict[str, Any]:
    """Mark an externally loaded model state as fitted for NF 3.1.9 CV.

    Stage 08 confirmatory screening-seed reuse loads the exact fitted model
    state produced during screening. NeuralForecast.cross_validation with
    use_fitted=True intentionally performs prediction without refitting, but
    the wrapper requires fitted-state metadata that is normally initialized
    by NeuralForecast.fit().

    This helper restores wrapper metadata only. It does not call fit(), does
    not update model parameters, and does not use confirmatory targets for
    training.
    """
    source_state_path = Path(source_state_path)
    if not source_state_path.exists():
        raise Stage08Error(
            f"Export-only model state is missing: {source_state_path}"
        )

    actual_sha = sha256_file(source_state_path)
    if (
        expected_state_sha256 is not None
        and str(expected_state_sha256)
        and actual_sha != str(expected_state_sha256)
    ):
        raise Stage08Error(
            "Export-only model state SHA256 changed: "
            f"expected={expected_state_sha256}, actual={actual_sha}, "
            f"path={source_state_path}"
        )

    # NeuralForecast 3.1.9 _no_refit_cross_validation snapshots these
    # attributes before replacing them with the evaluation dataframe state.
    # Supplying neutral placeholders is sufficient because df is explicitly
    # passed to cross_validation; they are restored after CV.
    nf.scalers_ = {}
    nf.static_scalers_ = {}
    nf.dataset = None
    nf.uids = None
    nf.last_dates = None
    nf.ds = None
    nf.id_col = "unique_id"
    nf.time_col = "ds"
    nf.target_col = "y"
    nf.prediction_intervals = None
    nf._fitted = True

    return {
        "mode": "external_screening_state_transfer_cv",
        "source_state_path": str(source_state_path),
        "source_state_sha256": actual_sha,
        "expected_state_sha256": (
            str(expected_state_sha256)
            if expected_state_sha256 is not None
            else None
        ),
        "model_weights_retrained": False,
        "model_weights_mutated_by_wrapper_prepare": False,
        "confirmatory_targets_used_for_fit": False,
        "neuralforecast_fitted_flag_set": True,
        "wrapper_metadata_only": True,
    }



def restrict_approved_to_phase_scope(
    approved: pd.DataFrame,
    spec: Mapping[str, Any],
    company_set: set[str],
) -> tuple[pd.DataFrame, dict[str, Any] | None]:
    """Use the phase-planned cutoff interval as the alignment denominator.

    Alpha-pilot and screening predict Jan-Aug 2024 by design:
      Jan-Apr monitoring/early stopping + May-Aug locked selection.

    The Stage 06F bank contains Jan-Dec 2024. Comparing a planned eight-month
    prediction against all twelve months creates a deterministic ~2/3 coverage
    failure. This function restricts only the approved-bank denominator to the
    predeclared phase interval. It never derives the interval from produced
    predictions, so missing windows inside the planned interval remain visible
    to the original Stage 07 >=95% alignment gate.
    """
    phase = str(spec["phase"])
    if phase not in {"alpha_pilot", "screening"}:
        return approved, None

    required = {"unique_id", "approved_cutoff"}
    if not required.issubset(approved.columns):
        raise Stage08Error(
            "Approved validation bank lacks unique_id/approved_cutoff"
        )

    start = pd.Timestamp(spec["monitor_start"]).tz_localize(None)
    end = pd.Timestamp(
        spec["selection_end_exclusive"]
    ).tz_localize(None)

    scoped = approved.copy()
    scoped["unique_id"] = scoped["unique_id"].astype(str)
    scoped["approved_cutoff"] = pd.to_datetime(
        scoped["approved_cutoff"],
        errors="raise",
    ).dt.tz_localize(None)

    before = scoped[
        scoped["unique_id"].isin(company_set)
    ].copy()
    after = before[
        (before["approved_cutoff"] >= start)
        & (before["approved_cutoff"] < end)
    ].copy()

    if after.empty:
        raise Stage08Error(
            "Phase-scoped approved validation bank is empty: "
            f"phase={phase}, start={start}, end={end}"
        )

    before_companies = int(before["unique_id"].nunique())
    after_companies = int(after["unique_id"].nunique())
    if after_companies != before_companies:
        raise Stage08Error(
            "Phase scoping changed approved company coverage: "
            f"before={before_companies}, after={after_companies}, "
            f"phase={phase}"
        )

    audit = {
        "mode": "predeclared_phase_scope",
        "phase": phase,
        "scope_start_inclusive": start.isoformat(),
        "scope_end_exclusive": end.isoformat(),
        "approved_rows_before": int(len(before)),
        "approved_rows_after": int(len(after)),
        "approved_company_cutoff_pairs_before": int(
            before[
                ["unique_id", "approved_cutoff"]
            ].drop_duplicates().shape[0]
        ),
        "approved_company_cutoff_pairs_after": int(
            after[
                ["unique_id", "approved_cutoff"]
            ].drop_duplicates().shape[0]
        ),
        "companies_before": before_companies,
        "companies_after": after_companies,
        "scope_source": (
            "locked temporal_split.monitor_start through "
            "temporal_split.selection_end_exclusive"
        ),
        "scope_inferred_from_predictions": False,
        "original_alignment_gate_preserved": True,
        "minimum_alignment_coverage_unchanged": 0.95,
        "scientific_temporal_split_changed": False,
    }
    return after, audit


def restrict_approved_to_smoke_prediction_scope(
    canonical: pd.DataFrame,
    approved: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Restrict only smoke coverage to cutoffs actually predicted."""
    if not {"unique_id", "cutoff"}.issubset(canonical.columns):
        raise Stage08Error(
            "Smoke predictions lack unique_id/cutoff columns"
        )
    if not {"unique_id", "approved_cutoff"}.issubset(
        approved.columns
    ):
        raise Stage08Error(
            "Approved bank lacks unique_id/approved_cutoff columns"
        )

    predicted = canonical[
        ["unique_id", "cutoff"]
    ].drop_duplicates().copy()
    predicted["unique_id"] = predicted["unique_id"].astype(str)
    predicted["cutoff"] = pd.to_datetime(
        predicted["cutoff"],
        errors="raise",
    ).dt.tz_localize(None)

    approved_local = approved.copy()
    approved_local["unique_id"] = (
        approved_local["unique_id"].astype(str)
    )
    approved_local["approved_cutoff"] = pd.to_datetime(
        approved_local["approved_cutoff"],
        errors="raise",
    ).dt.tz_localize(None)

    best_scope = None
    best_offset = None
    best_pairs = -1
    candidates = []
    for offset_hours in (-2, -1, 0, 1, 2):
        keys = predicted.copy()
        keys["approved_cutoff"] = (
            keys["cutoff"]
            + pd.Timedelta(hours=offset_hours)
        )
        keys = keys[
            ["unique_id", "approved_cutoff"]
        ].drop_duplicates()
        scope = approved_local.merge(
            keys,
            on=["unique_id", "approved_cutoff"],
            how="inner",
        )
        matched_pairs = int(
            scope[
                ["unique_id", "approved_cutoff"]
            ].drop_duplicates().shape[0]
        )
        candidates.append({
            "offset_hours": int(offset_hours),
            "matched_company_cutoff_pairs": matched_pairs,
            "approved_rows": int(len(scope)),
        })
        if matched_pairs > best_pairs:
            best_pairs = matched_pairs
            best_offset = offset_hours
            best_scope = scope

    predicted_pairs = int(len(predicted))
    pair_coverage = (
        float(best_pairs / predicted_pairs)
        if predicted_pairs else 0.0
    )
    if best_scope is None or pair_coverage < 0.95:
        raise Stage08Error(
            "Smoke approved-scope overlap is too low: "
            f"coverage={pair_coverage:.4f}, matched={best_pairs}, "
            f"predicted={predicted_pairs}, offset={best_offset}h"
        )

    return best_scope, {
        "mode": "smoke_prediction_scope",
        "best_offset_hours": int(best_offset),
        "predicted_company_cutoff_pairs": predicted_pairs,
        "matched_company_cutoff_pairs": int(best_pairs),
        "pair_coverage": pair_coverage,
        "candidate_offsets": candidates,
        "full_mode_contract_changed": False,
    }


def install_forward_device_guard(
    model: Any,
    job_dir: Path,
) -> None:
    """Move every forward input to the model device.

    This guard covers training, validation and prediction. It is intentionally
    separate from Lightning's DataModule transfer because NeuralForecast creates
    a new windows_batch inside BaseModel.training_step.
    """
    import torch

    # Store the unbound class function, not model.forward. NeuralForecast
    # and Lightning may copy/manage the model instance; a captured bound
    # method would continue calling the original CPU instance.
    original_forward_fn = type(model).forward
    audit_path = job_dir / "forward_device_audit.json"
    call_count = {"value": 0}

    def guarded_forward(self: Any, windows_batch: Any) -> Any:
        call_count["value"] += 1
        try:
            first_parameter = next(self.parameters())
        except StopIteration as exc:
            raise Stage08Error("Model contains no trainable parameters") from exc
        target_device = first_parameter.device
        moved = move_batch_to_device(windows_batch, target_device)

        if call_count["value"] <= 3:
            input_devices: set[str] = set()

            def collect(value: Any) -> None:
                if torch.is_tensor(value):
                    input_devices.add(str(value.device))
                elif isinstance(value, Mapping):
                    for item in value.values():
                        collect(item)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        collect(item)

            collect(moved)
            embedding_device = None
            embedding = getattr(
                getattr(self, "enc_embedding", None),
                "value_embedding",
                None,
            )
            if embedding is not None and hasattr(embedding, "weight"):
                embedding_device = str(embedding.weight.device)
            write_runtime_audit(
                audit_path,
                {
                    "status": "guarded_forward",
                    "updated_at": now_text(),
                    "call_count": call_count["value"],
                    "model_device": str(target_device),
                    "input_devices": sorted(input_devices),
                    "value_embedding_weight_device": embedding_device,
                    "base_forward_binding": (
                        "unbound_class_function_current_self"
                    ),
                },
            )
            unexpected = [
                device for device in input_devices
                if device != str(target_device)
            ]
            if unexpected:
                raise Stage08Error(
                    "Forward inputs remain on an unexpected device: "
                    f"model={target_device}, inputs={sorted(set(unexpected))}"
                )
            if (
                embedding_device is not None
                and embedding_device != str(target_device)
            ):
                raise Stage08Error(
                    "iTransformer value embedding is on an unexpected "
                    f"device: model={target_device}, "
                    f"embedding={embedding_device}"
                )

        return original_forward_fn(self, moved)

    model.forward = types.MethodType(guarded_forward, model)


def install_l2sp(
    model: Any,
    anchors: Mapping[str, Any],
    alpha: float,
    epsilon: float,
    normalized: bool,
    job_dir: Path,
) -> dict[str, Any]:
    """Install L2-SP without registering anchor tensors as model buffers.

    The anchor cache is reconstructed from the verified global state whenever
    a worker starts or resumes. Keeping it outside state_dict avoids Lightning
    device/checkpoint interactions while retaining exact proximal penalties.
    """
    import torch

    anchor_cpu = {
        str(name): tensor.detach().cpu().clone()
        for name, tensor in anchors.items()
    }
    anchor_device_cache: dict[tuple[str, str, str], Any] = {}
    parameter_names = {
        name for name, _ in model.named_parameters()
    }
    anchored_names = sorted(parameter_names.intersection(anchor_cpu))
    # Use the class function with the runtime self. Capturing
    # model.training_step would bind the wrapper to the pre-Lightning CPU
    # instance and can produce CPU/CUDA mixing after model management/copying.
    original_training_step_fn = type(model).training_step
    audit_path = job_dir / "l2sp_runtime_audit.json"
    call_count = {"value": 0}

    def training_step(
        self: Any,
        batch: Any,
        batch_idx: int,
    ) -> Any:
        call_count["value"] += 1
        try:
            target_device = next(self.parameters()).device
        except StopIteration as exc:
            raise Stage08Error("L2-SP model has no parameters") from exc

        # Do not rely only on Lightning/DataModule transfer. NeuralForecast
        # consumes this mapping to create the internal windows_batch.
        moved_batch = move_batch_to_device(batch, target_device)

        if call_count["value"] <= 3:
            temporal = (
                moved_batch.get("temporal")
                if isinstance(moved_batch, Mapping)
                else None
            )
            embedding = getattr(
                getattr(self, "enc_embedding", None),
                "value_embedding",
                None,
            )
            write_runtime_audit(
                audit_path,
                {
                    "status": "pre_base_training_step",
                    "updated_at": now_text(),
                    "call_count": call_count["value"],
                    "model_device": str(target_device),
                    "temporal_device": (
                        str(temporal.device)
                        if torch.is_tensor(temporal)
                        else None
                    ),
                    "value_embedding_weight_device": (
                        str(embedding.weight.device)
                        if embedding is not None
                        and hasattr(embedding, "weight")
                        else None
                    ),
                    "anchored_parameter_count": len(anchored_names),
                    "base_training_step_binding": (
                        "unbound_class_function_current_self"
                    ),
                },
            )

        output = original_training_step_fn(
            self,
            moved_batch,
            batch_idx,
        )
        base_loss = output["loss"] if isinstance(output, Mapping) else output

        penalties = []
        for name, parameter in self.named_parameters():
            if name not in anchor_cpu or not parameter.requires_grad:
                continue
            cache_key = (
                name,
                str(parameter.device),
                str(parameter.dtype),
            )
            anchor = anchor_device_cache.get(cache_key)
            if anchor is None:
                anchor = anchor_cpu[name].to(
                    device=parameter.device,
                    dtype=parameter.dtype,
                    non_blocking=True,
                )
                anchor_device_cache[cache_key] = anchor
            term = (parameter - anchor).pow(2).mean()
            if normalized:
                term = (
                    term
                    / (
                        anchor.pow(2).mean().detach()
                        + float(epsilon)
                    )
                )
            penalties.append(term)

        penalty = (
            torch.stack(penalties).mean()
            if penalties
            else base_loss.new_zeros(())
        )
        total = base_loss + float(alpha) * penalty
        try:
            self.log(
                "stage08_l2sp_penalty",
                penalty,
                on_step=True,
                on_epoch=False,
                prog_bar=False,
            )
        except Exception:
            pass

        if isinstance(output, Mapping):
            updated = dict(output)
            updated["loss"] = total
            return updated
        return total

    model.training_step = types.MethodType(training_step, model)
    return {
        "alpha": float(alpha),
        "anchored_parameter_tensors": len(anchored_names),
        "anchored_parameter_names": anchored_names,
        "normalized_by_anchor_energy": bool(normalized),
        "anchor_storage": "plain_cpu_dict_outside_state_dict",
        "anchor_device_policy": "cached_match_parameter_on_use",
        "checkpoint_resume_policy": (
            "reconstruct_anchor_cache_from_verified_global_state"
        ),
    }


DETERMINISTIC_CONTRACT_EXIT_CODE = 86


def deterministic_contract_failure(exc: BaseException) -> bool:
    message = str(exc).lower()
    type_name = type(exc).__name__.lower()
    return (
        (
            "stage07error" in type_name
            or "stage08error" in type_name
            or "validation cutoff alignment" in message
        )
        and (
            "alignment coverage too low" in message
            or "approved validation bank" in message
            or "phase-scoped approved" in message
            or "cutoff alignment" in message
        )
        or (
            "use_fitted=true" in message
            and "requires a model previously fitted" in message
        )
    )


def record_worker_failure(
    job_dir: Path,
    spec: Mapping[str, Any],
    attempt: int,
    exc: BaseException,
    logger_obj: logging.Logger | None = None,
) -> int:
    deterministic = deterministic_contract_failure(exc)
    error = {
        "status": "failed",
        "failure_class": (
            "deterministic_contract"
            if deterministic
            else "retryable_or_unknown"
        ),
        "failed_at": now_text(),
        "attempt": int(attempt),
        "error": f"{type(exc).__name__}: {exc}",
        "traceback": traceback.format_exc(),
        "exit_code": (
            DETERMINISTIC_CONTRACT_EXIT_CODE
            if deterministic
            else 1
        ),
        "spec": dict(spec),
    }
    atomic_json(job_dir / "FAILED.json", error)
    try:
        (job_dir / "ERROR.txt").write_text(
            error["traceback"],
            encoding="utf-8",
        )
    except OSError as write_exc:
        print(
            "[08 ERROR RECORD WARNING] "
            f"Could not write ERROR.txt: {write_exc}",
            flush=True,
        )
    active_logger = (
        logger_obj
        if logger_obj is not None
        else logging.getLogger("stage08.worker")
    )
    active_logger.exception(
        "Stage 08 worker failed",
        exc_info=(
            type(exc),
            exc,
            exc.__traceback__,
        ),
    )
    return int(error["exit_code"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--job-json", required=True)
    args = parser.parse_args()

    cfg = read_json(Path(args.config))
    spec = read_json(Path(args.job_json))
    paths = resolve_paths(cfg)
    job_dir = Path(spec["job_dir"])
    job_dir.mkdir(parents=True, exist_ok=True)
    done_path = job_dir / "TRAIN_DONE.json"
    prediction_path = job_dir / "adapted_predictions.parquet"
    if done_path.exists() and prediction_path.exists():
        enqueue_postprocess(paths, spec)
        print(f"[08 TRAIN SKIP] {spec['job_id']}", flush=True)
        return 0

    attempt = next_attempt(job_dir)
    logger = setup_logger(job_dir, attempt)
    atomic_json(job_dir / "RUNNING.json", {
        "status": "running",
        "started_at": now_text(),
        "pid": os.getpid(),
        "attempt": attempt,
        "spec": spec,
    })

    try:
        os.environ.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF",
            "max_split_size_mb:128,garbage_collection_threshold:0.8",
        )
        global_state_path = Path(
            spec["global_model_state_path"]
        )
        global_prediction_path = Path(
            spec["global_prediction_path"]
        )
        if (
            sha256_file(global_state_path)
            != str(spec["global_model_state_sha256"])
        ):
            raise Stage08Error(
                "Stage 08 anchor-vault SHA mismatch: "
                f"{global_state_path}"
            )
        if (
            sha256_file(global_prediction_path)
            != str(spec["global_prediction_sha256"])
        ):
            raise Stage08Error(
                "Frozen Stage 07 prediction SHA mismatch: "
                f"{global_prediction_path}"
            )

        import torch
        from neuralforecast import NeuralForecast
        from pytorch_lightning.callbacks import ModelCheckpoint

        if not torch.cuda.is_available():
            raise Stage08Error("CUDA is not available")
        resource = read_json(paths.preflight_root / "resource_profile.json")
        torch.set_num_threads(int(resource["cpu_threads"]))
        try:
            torch.set_float32_matmul_precision("high")
            torch.backends.cuda.matmul.allow_tf32 = bool(cfg["training"]["tf32"])
            torch.backends.cudnn.allow_tf32 = bool(cfg["training"]["tf32"])
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass

        from jeet_final.stage07_adaptive_global import (
            align_prediction_cutoffs,
            build_model,
            canonicalize_validation_bank,
            load_panels_for_adaptive_job,
            prediction_column,
            read_json as read_stage07_json,
            resolve_paths as resolve_stage07_paths,
            set_seed,
        )

        stage07_cfg = read_stage07_json(Path(str(cfg["sources"]["stage07_config"])))
        stage07_paths = resolve_stage07_paths(stage07_cfg, smoke=False)
        model_name = str(spec["model"])
        seed = int(spec["seed"])
        history = int(spec["history"])
        train_scheme = str(spec["train_scheme"])
        method = str(spec["method"])
        alpha = float(spec["alpha"])
        max_steps = int(spec["adaptation_max_steps"])
        set_seed(seed)

        companies = pd.read_parquet(Path(spec["cluster_companies_path"]))["unique_id"].astype(str).tolist()
        if spec.get("smoke"):
            companies = companies[: int(cfg["smoke"]["companies_per_cluster"])]
        company_set = set(companies)

        train_df, _, full_valid_df = load_panels_for_adaptive_job(
            stage07_cfg, stage07_paths, train_scheme, False
        )
        train_df = train_df[train_df["unique_id"].astype(str).isin(company_set)].copy()
        full_valid_df = full_valid_df[full_valid_df["unique_id"].astype(str).isin(company_set)].copy()
        if train_df["unique_id"].nunique() != len(company_set):
            raise Stage08Error("Cluster training panel lost companies")

        monitor_start = pd.Timestamp(spec["monitor_start"])
        monitor_end = pd.Timestamp(spec["monitor_end_exclusive"])
        monitor_df = full_valid_df[
            (full_valid_df["ds"] >= monitor_start) & (full_valid_df["ds"] < monitor_end)
        ].copy()
        if spec.get("smoke"):
            monitor_df = monitor_df[
                monitor_df["ds"] < monitor_df["ds"].min()
                + pd.Timedelta(days=int(cfg["smoke"]["validation_days_per_split"]))
            ].copy()

        checkpoint_root = job_dir / "checkpoints"
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        last_checkpoint = checkpoint_root / "last.ckpt"
        resume_checkpoint = last_checkpoint if last_checkpoint.exists() else None

        callbacks = [
            make_best_state_callback(job_dir, max_steps),
            make_device_consistency_callback(job_dir),
            ModelCheckpoint(
                dirpath=str(checkpoint_root),
                filename="interrupt-{step:08d}",
                save_last=True,
                save_top_k=0,
                every_n_train_steps=max(1, min(int(spec["checkpoint_interval_steps"]), max_steps)),
                save_on_train_epoch_end=False,
                enable_version_counter=False,
            ),
        ]
        if spec.get("intentional_interrupt_once"):
            callbacks.append(make_interrupt_once(job_dir, int(spec["intentional_interrupt_step"])))

        fit_cfg = dict(stage07_cfg)
        fit_cfg["learning_rates"] = dict(stage07_cfg["learning_rates"])
        fit_cfg["learning_rates"][model_name] = (
            float(stage07_cfg["learning_rates"][model_name])
            * float(spec["learning_rate_multiplier"])
        )
        fit_cfg["val_check_steps"] = int(cfg["training"]["val_check_steps"])
        fit_cfg["early_stop_patience_steps"] = int(cfg["training"]["early_stop_patience_steps"])
        fit_cfg["precision"] = str(cfg["training"]["precision"])
        fit_cfg["num_workers_loader"] = 0
        fit_cfg.update({k: int(v) for k, v in spec["batch_profile"].items()})
        fit_cfg["enable_progress_bar"] = False
        fit_cfg["enable_model_summary"] = False

        alias = f"s08_{model_name}_{spec['cluster']}_{method}_s{seed}"
        model, constructor_audit = build_model(
            cfg=fit_cfg,
            model_name=model_name,
            history=history,
            seed=seed,
            max_steps=max_steps,
            n_series=len(company_set),
            callbacks=callbacks,
            alias=alias,
        )

        transfer = {
            "method": method,
            "transferred_parameter_fraction": 0.0,
            "anchor_tensors": {},
        }
        source_state = spec.get("export_only_from_model_state")
        export_only = bool(source_state)
        external_state_sha256 = None
        if source_state:
            source_state_path = Path(source_state)
            external_state_sha256 = sha256_file(source_state_path)
            expected_external_sha = spec.get(
                "export_only_from_model_state_sha256"
            )
            if (
                expected_external_sha is not None
                and str(expected_external_sha)
                and external_state_sha256
                != str(expected_external_sha)
            ):
                raise Stage08Error(
                    "Export-only model state SHA256 changed before load: "
                    f"expected={expected_external_sha}, "
                    f"actual={external_state_sha256}, "
                    f"path={source_state_path}"
                )
            state = torch.load(
                source_state_path,
                map_location="cpu",
                weights_only=True,
            )
            # Compatibility filter for pre-v1.6 states. v1.6 L2-SP anchors
            # are outside state_dict, so newly created states have no anchor keys.
            filtered = {
                key: value
                for key, value in state.items()
                if not key.startswith("_stage08_l2sp_anchor_")
            }
            incompatible = model.load_state_dict(filtered, strict=False)
            missing = list(getattr(incompatible, "missing_keys", []))
            unexpected = list(getattr(incompatible, "unexpected_keys", []))
            if missing or unexpected:
                raise Stage08Error(
                    f"Export-only state mismatch: missing={missing}, unexpected={unexpected}"
                )
        elif method in {"full_ft", "l2sp"}:
            transfer = load_compatible_anchor(
                model,
                Path(spec["global_model_state_path"]),
                allow_partial=model_name in set(cfg["methods"]["series_dependent_models"]),
                minimum_fraction=float(cfg["methods"]["minimum_compatible_transfer_fraction"]),
            )
            if method == "l2sp":
                transfer["l2sp"] = install_l2sp(
                    model,
                    transfer["anchor_tensors"],
                    alpha,
                    float(cfg["l2sp"]["epsilon"]),
                    bool(cfg["l2sp"]["normalized_by_anchor_energy"]),
                    job_dir,
                )

        install_explicit_batch_transfer(model)
        install_forward_device_guard(model, job_dir)
        install_resumable_fit(model, resume_checkpoint)

        # Construct NeuralForecast before writing constructor audit so the
        # export-only wrapper audit is initialized and recorded correctly.
        nf = NeuralForecast(models=[model], freq="h")
        external_fitted_audit = None
        if export_only:
            external_fitted_audit = (
                prepare_external_fitted_neuralforecast(
                    nf,
                    source_state_path=Path(str(source_state)),
                    expected_state_sha256=spec.get(
                        "export_only_from_model_state_sha256"
                    ),
                )
            )
            atomic_json(
                job_dir / "external_fitted_state_audit.json",
                external_fitted_audit,
            )

        atomic_json(job_dir / "constructor_audit.json", {
            **constructor_audit,
            "model": model_name,
            "cluster": spec["cluster"],
            "seed": seed,
            "method": method,
            "alpha": alpha,
            "history": history,
            "train_scheme": train_scheme,
            "n_series": len(company_set),
            "export_only": export_only,
            "export_only_from_model_state_sha256": (
                external_state_sha256
            ),
            "external_fitted_state_audit": external_fitted_audit,
            "transfer_audit": {
                k: v
                for k, v in transfer.items()
                if k != "anchor_tensors"
            },
            "batch_profile": spec["batch_profile"],
        })

        fit_seconds = 0.0
        if not export_only:
            started = time.perf_counter()
            nf.fit(df=train_df, val_df=monitor_df, verbose=False)
            fit_seconds = time.perf_counter() - started
            best_path = job_dir / "best_validation_state.pt"
            if not best_path.exists():
                raise Stage08Error("Best validation state was not created")
            best_state = torch.load(best_path, map_location="cpu", weights_only=True)
            nf.models[0].load_state_dict(best_state, strict=True)
        model_meta = atomic_torch_state(nf.models[0], job_dir / "model_state.pt")

        eval_end = (
            pd.Timestamp(spec["confirmatory_end_exclusive"])
            if spec["phase"] == "confirmatory"
            else pd.Timestamp(spec["selection_end_exclusive"])
        )
        eval_valid = full_valid_df[full_valid_df["ds"] < eval_end].copy()
        if spec.get("smoke"):
            end = pd.Timestamp(spec["selection_start"]) + pd.Timedelta(
                days=int(cfg["smoke"]["validation_days_per_split"])
            )
            eval_valid = full_valid_df[
                (full_valid_df["ds"] >= pd.Timestamp(spec["monitor_start"]))
                & (full_valid_df["ds"] < end)
            ].copy()

        full_df = pd.concat([train_df, eval_valid], ignore_index=True)
        valid_size = int(eval_valid.groupby("unique_id", observed=True).size().min())
        started = time.perf_counter()
        cv = nf.cross_validation(
            df=full_df,
            n_windows=None,
            test_size=valid_size,
            step_size=24,
            use_fitted=True,
            refit=False,
            verbose=False,
        )
        predict_seconds = time.perf_counter() - started
        if not isinstance(cv, pd.DataFrame):
            cv = cv.to_pandas()
        pred_col = prediction_column(cv, alias)
        canonical = cv[["unique_id", "cutoff", "ds", "y", pred_col]].rename(columns={pred_col: "yhat"})
        canonical["unique_id"] = canonical["unique_id"].astype(str)
        canonical["cutoff"] = pd.to_datetime(canonical["cutoff"], errors="raise").dt.tz_localize(None)
        canonical["ds"] = pd.to_datetime(canonical["ds"], errors="raise").dt.tz_localize(None)
        canonical["horizon"] = (
            (canonical["ds"] - canonical["cutoff"]).dt.total_seconds().div(3600).round().astype("Int64")
        )

        approval = read_json(Path(str(cfg["sources"]["stage06f_approval"])))
        approved = canonicalize_validation_bank(
            approval=approval,
            history=history,
            policy=str(stage07_cfg["primary_window_policy"]),
            smoke=False,
            smoke_days=None,
        )
        approved = approved[
            approved["unique_id"].astype(str).isin(company_set)
        ]
        smoke_scope_audit = None
        phase_scope_audit = None
        if bool(spec.get("smoke")):
            approved, smoke_scope_audit = (
                restrict_approved_to_smoke_prediction_scope(
                    canonical,
                    approved,
                )
            )
        else:
            approved, phase_scope_audit = (
                restrict_approved_to_phase_scope(
                    approved,
                    spec,
                    company_set,
                )
            )

        aligned, cutoff_audit = align_prediction_cutoffs(
            canonical,
            approved,
        )
        if smoke_scope_audit is not None:
            cutoff_audit = {
                **cutoff_audit,
                "smoke_scope_restriction": smoke_scope_audit,
            }
        if phase_scope_audit is not None:
            cutoff_audit = {
                **cutoff_audit,
                "phase_scope_restriction": phase_scope_audit,
            }
        aligned = aligned[aligned["horizon"].between(1, 24)].copy()
        aligned.insert(0, "model", model_name)
        aligned.insert(1, "seed", seed)
        aligned.insert(2, "cluster", str(spec["cluster"]))
        aligned.insert(3, "method", method)
        aligned.insert(4, "alpha", alpha)
        atomic_parquet(prediction_path, aligned)

        training_audit = read_json(job_dir / "training_audit.json") if (job_dir / "training_audit.json").exists() else {}
        fit_summary = getattr(nf.models[0], "_stage08_fit_summary", {})
        result = {
            "status": "success",
            "finished_at": now_text(),
            "job_id": spec["job_id"],
            "phase": spec["phase"],
            "model": model_name,
            "cluster": str(spec["cluster"]),
            "method": method,
            "alpha": alpha,
            "seed": seed,
            "history": history,
            "train_scheme": train_scheme,
            "adaptation_max_steps": max_steps,
            "actual_global_step": int(fit_summary.get("actual_global_step", 0)),
            "best_global_step": training_audit.get("best_global_step"),
            "best_validation_loss": training_audit.get("best_validation_loss"),
            "fit_seconds": fit_seconds,
            "predict_seconds": predict_seconds,
            "resumed": bool(fit_summary.get("resumed", False)),
            "resume_checkpoint": fit_summary.get("resume_checkpoint"),
            "model_state_path": str(job_dir / "model_state.pt"),
            "model_state_sha256": model_meta["sha256"],
            "adapted_prediction_path": str(prediction_path),
            "adapted_prediction_sha256": sha256_file(prediction_path),
            "cutoff_alignment": cutoff_audit,
            "batch_profile": spec["batch_profile"],
            "transfer_fraction": transfer.get("transferred_parameter_fraction", 0.0),
            "attempt": attempt,
            "2025_used": False,
        }
        atomic_json(done_path, result)
        enqueue_postprocess(paths, spec)
        for stale in ("RUNNING.json", "FAILED.json", "ERROR.txt", "OOM.json"):
            (job_dir / stale).unlink(missing_ok=True)
        logger.info(
            "Completed phase=%s model=%s cluster=%s method=%s seed=%s fit=%.1fs predict=%.1fs",
            spec["phase"], model_name, spec["cluster"], method, seed, fit_seconds, predict_seconds,
        )
        return 0
    except RuntimeError as exc:
        message = str(exc).lower()
        if (
            "out of memory" in message
            or "cuda error: out of memory" in message
        ):
            atomic_json(job_dir / "OOM.json", {
                "status": "oom",
                "failed_at": now_text(),
                "attempt": attempt,
                "error": str(exc),
                "batch_profile": spec["batch_profile"],
            })
            return 88
        return record_worker_failure(
            job_dir,
            spec,
            attempt,
            exc,
            logger,
        )
    except Exception as exc:
        return record_worker_failure(
            job_dir,
            spec,
            attempt,
            exc,
            logger,
        )
    finally:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
