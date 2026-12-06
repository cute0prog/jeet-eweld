"""Concrete Master-approved EWELD Spectral K5 protocol and portable scientific identities.

This module performs no training, package installation, raw preparation or test read.
The template is a complete starting policy, not a declaration that local runtime
measurements or the final freeze have already succeeded. Operational path relocation
does not change job identity; data/model/runtime changes do.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath
import re
from typing import Mapping, Sequence


SCHEMA = "JEET_EWELD_K5_EXECUTION_SETTINGS_V1"
JOB_SCHEMA = "JEET_EWELD8_JOB_SPEC_V1"
MODELS = ("dlinear", "nlinear", "tide", "tsmixer", "itransformer", "patchtst", "nbeats", "nhits")
SEEDS = (42, 123, 777)
LOCAL_METHODS = ("scratch", "full_ft", "l2sp")
METHODS = ("global",) + LOCAL_METHODS
OUTPUTS = ("global", "scratch", "full_ft_raw", "full_ft_fixed", "full_ft_hierarchical",
           "l2sp_raw", "l2sp_fixed", "l2sp_hierarchical")
GLOBAL_CAPS = dict(zip(MODELS, (5000, 5000, 9000, 7000, 5000, 10000, 9000, 9000)))
LOCAL_CAPS = dict(zip(MODELS, (2000, 2000, 3000, 3000, 3000, 4500, 4000, 4000)))
ALPHAS = dict(zip(MODELS, (1e-4, 1e-4, 1e-4, 1e-4, 1e-4, .01, 1e-4, .1)))
BASE_RATES = dict(zip(MODELS, (.001, .001, .0005, .0005, .0005, .0003, .001, .001)))
CLUSTER_SIZES = (41, 41, 36, 18, 20)
SERIES_MODELS = ("tsmixer", "itransformer")
BATCH_KEYS = ("batch_size", "valid_batch_size", "windows_batch_size", "inference_windows_batch_size")
BATCH_PROFILES = {
    # This explicit conservative execution profile is new, not the original paper batch table.
    name: dict(zip(BATCH_KEYS, (series, series, windows, inference)))
    for name, windows, inference, series in (
        ("dlinear", 128, 128, 64), ("nlinear", 128, 128, 64),
        ("tide", 64, 128, 64), ("tsmixer", 8, 8, 156),
        ("itransformer", 4, 4, 156), ("patchtst", 32, 64, 32),
        ("nbeats", 64, 128, 64), ("nhits", 64, 128, 64))}
SPLITS = {"train": ["2018-01-01", "2020-01-01"],
          "monitor": ["2020-01-01", "2020-07-01"],
          "selection": ["2020-07-01", "2021-01-01"],
          "test": ["2021-01-01", "2022-01-01"]}
SOURCE_REFERENCES = {
    "master": "authority/EWELD_SPECTRAL_K5_EXPERIMENT_CONTRACT.json",
    "instructions": "authority/PROMPT_B_K5_EXECUTION_TOOLS_V1.txt",
    "global": "vendor/jeet_original/config/stage07_adaptive_global.json",
    "local": "vendor/jeet_original/config/stage08_adaptation_shrinkage.json",
    "original_hierarchy": "vendor/jeet_original/src/jeet_final/stage08_adaptation_shrinkage.py"}


class ProtocolError(ValueError):
    """A requested execution would change or leave ambiguous the frozen protocol."""


def _require(condition, message):
    if not condition:
        raise ProtocolError(message)


def _positive_int(value, name):
    _require(not isinstance(value, bool) and isinstance(value, int) and value > 0,
             name + " must be a positive integer")
    return value


def _finite_number(value, name, *, strictly_positive=False):
    _require(not isinstance(value, bool) and isinstance(value, (int, float)) and
             math.isfinite(value) and (value > 0 if strictly_positive else value >= 0),
             name + " must be finite and " + ("positive" if strictly_positive else "nonnegative"))
    return float(value)


def _canonical_json(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ProtocolError("Scientific identity must contain finite JSON values") from exc


def canonical_digest(value):
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def default_settings():
    """Return an independent complete template; no host measurements are invented."""
    models = {}
    for name in MODELS:
        models[name] = {
            "global_cap": GLOBAL_CAPS[name], "local_cap": LOCAL_CAPS[name],
            "l2sp_alpha": ALPHAS[name], "base_learning_rate": BASE_RATES[name],
            "batch_profile": copy.deepcopy(BATCH_PROFILES[name]),
            "global_training": {"val_check_steps": 200, "early_stop_patience_steps": 6,
                                "checkpoint_interval_steps": 500},
            "local_training": {"val_check_steps": 100, "early_stop_patience_steps": 8,
                               "checkpoint_interval_steps": 250}}
    return {
        "schema": SCHEMA, "contract_version": "SPECTRAL_K5_8MODEL_V1",
        "status": "TEMPLATE_PENDING_LOCAL_MEASUREMENT_AND_FREEZE",
        "dataset": "EWELD", "scope": "POST_HOC_EXTERNAL_EXTENSION_2021_ALREADY_OBSERVED_B3",
        "history": 504, "horizon": 24, "origin_stride_hours": 24, "cutoff_hour": 0,
        "time_basis": "dataset_naive_interval_start", "unit": "kWh",
        "hourly_aggregation": "sum_exactly_four_unique_aligned_finite_quarters",
        "primary_window_policy": "masked_no_imputation", "history_presence_fraction": .95,
        "target_presence_fraction": 1.0,
        "mask_meaning": "published_released_value_exists_not_original_observation",
        "negative_value_policy": "retain_finite_signed_values",
        "zero_value_policy": "retain_observed_zero_no_future_zero_customer_exclusion",
        "prediction_clipping": None, "splits": copy.deepcopy(SPLITS),
        "models": models, "seeds": list(SEEDS), "outputs": list(OUTPUTS),
        "cohort_n": 156, "cluster_seed": 42, "cluster_sizes": list(CLUSTER_SIZES),
        "partition_method": "stored_spectral_nn_k05_seed42", "refit_clustering": False,
        "minimum_cluster_policy": {"warning_threshold": 20, "hard_gate": False,
                                   "new_hard_floor": None},
        "device": "auto", "devices": 1, "cpu_threads": 4, "num_workers_loader": 0,
        "scaler_type": "robust", "precision": "32-true",
        "fixed_lr_schedule": {"kind": "step", "step_size": 2500, "gamma": .5},
        "lr_multipliers": {"global": 1.0, "scratch": 1.0, "full_ft": .2, "l2sp": .2},
        "tf32_policy": {"float32_matmul_precision": "high", "global_override": None,
                        "local_override": True, "record_effective_backend_flags": True},
        "runtime_contract": {"python_major_minor": "3.10", "torch_base_version": "2.5.1",
                             "neuralforecast": "3.1.9", "pytorch-lightning": "2.5.6",
                             "environment_relative_path": "eweld/.venv_paper310",
                             "native_private_api": "pinned_create_windows_normalization_parse_windows",
                             "no_package_installation_or_environment_replacement": True},
        "sampling_policy": {
            "version": "SOURCE_COMPATIBLE_SERIES_EPOCH_AND_COUNTER_WINDOW_V2",
            "counter_seed": ["neural_seed", "optimizer_global_step", 20261205],
            "generator": "numpy.default_rng(numpy.random.SeedSequence(counter_seed))",
            "univariate": "customer_permutation_without_replacement_per_epoch_including_final_smaller_batch_then_uniform_pooled_approved_windows",
            "univariate_series_epoch_seed": ["neural_seed", "series_epoch", 126734],
            "univariate_window_seed": ["neural_seed", "optimizer_global_step", 813417],
            "series_count": "original_epoch_batch_including_final_smaller_batch",
            "window_replacement": "only_when_pool_smaller_than_windows_batch_size",
            "multivariate": "uniform_approved_union_origins_with_all_fixed_ordered_channels",
            "multivariate_series_batch_size": "not_used_to_remove_or_reorder_channels",
            "resume": "series_epoch_batch_offset_and_window_counter_reconstructed_from_restored_optimizer_global_step"},
        "multivariate_mask_adapter": {
            "models": list(SERIES_MODELS), "channels": "full_fixed_job_membership_order",
            "target_support": "union_of_origins_independent_approved_channel_target_mask",
            "inactive_all_history_missing_channel": {"normalizer_shift": 0.0, "normalizer_scale": 1.0,
                                                     "normalized_history": 0.0, "history_mask": 0,
                                                     "target_mask": 0},
            "active_channel": "native_robust_normalizer_and_forward_unchanged",
            "target_values_used_by_prediction": False},
        "l2sp": {"anchor": "same_model_same_seed_EWELD_Global_best_state",
                  "normalization": "mean_across_anchored_parameter_tensors_of_mean_squared_distance_divided_by_each_tensor_anchor_mean_squared_energy_plus_epsilon",
                  "epsilon": 1e-8, "applied_parameters": "original_compatible_named_trainable_parameters",
                  "minimum_compatible_transfer_fraction": .5},
        "smoke": {"technical_only": True, "seed": 42, "cluster": 0,
                  "global_max_steps": 50, "local_max_steps": 20,
                  "selection_first_days": 7, "checkpoint_interval_steps": 10,
                  "states_if_all_paths_missing": 32,
                  "cannot_satisfy_production_completion": True},
        "calibration": {"role": "selection", "separate_full_ft_and_l2sp": True,
                        "lambda_grid": [i / 20 for i in range(21)],
                        "objective": "O1_pooled_target_rows_MAE_per_seed_then_equal_seed_mean",
                        "tie_tolerance_multiplier": 1.001, "tie_preference": "smallest_lambda",
                        "zero_optimum": "exact_zero_MAE_candidates_only", "n0": 75,
                        "n": "actual_distinct_local_TRAIN_participants",
                        "stability_floor_gain_percentage_points": .10, "round_step": .05,
                        "rounding": "Python_round_ties_to_even", "sample_sd_ddof": 1,
                        "single_finite_gain_sd": 0.0, "no_finite_seed_hierarchical_lambda": 0.0,
                        "gain_definition": "100*(global_MAE-selected_fixed_MAE)/global_MAE",
                        "global_MAE_zero_gain": None, "primary_expected_seeds": list(SEEDS)},
        "metrics": {"primary": "MAE", "auxiliary": ["RMSE", "sMAPE"],
                    "aggregation": "customer_seed_metric_then_equal_same_3seed_mean_then_equal_customer_mean",
                    "ensemble_predictions": False, "smape_zero_over_zero": 0.0,
                    "global_MAE_zero_relative_gain": None, "relative_gain_epsilon": None,
                    "negative_gain_rule": "gain<0", "severe_gain_rule": "gain<=-5_percentage_points",
                    "seasonal_lags_hours": [24, 168],
                    "seasonal_missing_donor": "own_availability_mask_paired_subset_reported_primary_keys_preserved",
                    "CI_or_p_values_generated": False},
        "training_status_policy": {
            "planned_neural_states_before_verified_reuse": 384,
            "complete": ["COMPLETE", "REUSED_VERIFIED", "IMPORTED_VERIFIED"],
            "structural_global_fallback": {"neural_fit_completed": False,
                                           "actual_local_train_n": 0,
                                           "not_a_new_training_failure": True},
            "failed_fit": "FAILED_or_MISSING_never_silent_Global_fallback",
            "true_resume_requires": ["optimizer", "scheduler", "RNG", "global_step", "sampler",
                                     "early_stop", "best_checkpoint"],
            "weights_only_resume": "warm_restart_new_run_not_true_resume"},
        "initial_profile_provenance": {
            "cap_alpha": "Master_confirmed_original_T02_Stage08_Stage11_starting_references_not_EWELD_optima",
            "learning_rates": "original_Stage07_base_and_Stage08_local_multipliers",
            "monitor_scheduler_checkpoint": "original_Stage07_Stage08_no_cap_dependent_LR_change",
            "batch": "explicit_conservative_EWELD_execution_profile_same_within_model_Global_and_all_locals",
            "threads": "explicit_four_thread_execution_default_not_original_eight_thread_setting",
            "source_references": copy.deepcopy(SOURCE_REFERENCES)},
        "budget_revision": None,
        "revision_policy": {"bounded_fields": [],
                            "phase": "FIXED_ACCEPTED_K3_MODEL_SETTINGS_NO_SEARCH",
                            "same_local_policy_across_methods": True, "test_based_tuning": False,
                            "automatic_cap_increase": False, "standalone_B5_required": False},
        "source_reference_differences": [],
        "local_measurements": {"status": "NOT_PERFORMED_IN_BUILD_ENVIRONMENT"}}


def _validate_revision(revision, differences, *, frozen):
    if not differences:
        return
    _require(isinstance(revision, Mapping), "Changed cap/alpha/batch requires a recorded budget_revision")
    _require(isinstance(revision.get("revision_id"), str) and
             re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", revision["revision_id"]),
             "budget_revision.revision_id must be a nonempty portable identifier")
    _require(isinstance(revision.get("reason"), str) and revision["reason"].strip(),
             "budget_revision.reason is required")
    _require(revision.get("evidence_phase") == "MONITOR_OR_DEV" and
             revision.get("recorded_before_test") is True,
             "Budget changes must be recorded from MONITOR/DEV before TEST evaluation")
    # This flag validates a previously recorded revision; it does not edit a frozen contract.
    if frozen:
        _require(revision.get("recorded_before_freeze") is True,
                 "A frozen revised policy must record that its revision preceded freeze")
    else:
        _require(revision.get("recorded_before_freeze") is True,
                 "Budget revision must explicitly be recorded_before_freeze=true")


def validate_settings(settings, *, frozen=False):
    """Normalize the template and reject silent scientific-contract changes.

    Model, cap, alpha, and common per-model batches exactly retain accepted K3.
    Structural partition and namespace fields explicitly identify stored K5.
    Non-scientific metadata is retained without entering the job fingerprint.
    This function never mutates its input or grants permission to alter a saved freeze.
    """
    _require(isinstance(settings, Mapping), "settings must be a mapping")
    base = default_settings()
    result = copy.deepcopy(base)
    result.update(copy.deepcopy(dict(settings)))
    immutable = (
        "schema", "contract_version", "dataset", "scope", "history", "horizon", "origin_stride_hours",
        "cutoff_hour", "time_basis", "unit", "hourly_aggregation", "primary_window_policy",
        "history_presence_fraction", "target_presence_fraction", "mask_meaning", "negative_value_policy",
        "zero_value_policy", "prediction_clipping", "splits", "seeds", "outputs", "cohort_n", "cluster_seed",
        "cluster_sizes", "partition_method", "refit_clustering", "minimum_cluster_policy", "devices",
        "num_workers_loader", "scaler_type", "precision", "fixed_lr_schedule", "lr_multipliers", "tf32_policy",
        "runtime_contract", "sampling_policy", "multivariate_mask_adapter", "l2sp", "smoke", "calibration",
        "metrics", "training_status_policy", "revision_policy")
    for field in immutable:
        _require(result[field] == base[field], "Frozen scientific setting changed: " + field)
    _require(result["device"] in ("auto", "gpu", "cpu"), "device must be auto, gpu or cpu")
    _positive_int(result["cpu_threads"], "cpu_threads")
    _require(isinstance(result["models"], Mapping) and set(result["models"]) == set(MODELS),
             "Exactly the eight approved models are required; do not remove a failed model")
    differences = []
    normalized = {}
    allowed = {"global_cap", "local_cap", "l2sp_alpha", "base_learning_rate", "batch_profile",
               "global_training", "local_training"}
    for name in MODELS:
        supplied = result["models"][name]
        _require(isinstance(supplied, Mapping), "Model settings must be a mapping: " + name)
        _require(not (set(supplied) - allowed), "Unknown or method-specific model override: " + name)
        entry = copy.deepcopy(base["models"][name])
        entry.update(copy.deepcopy(dict(supplied)))
        for field in ("global_cap", "local_cap"):
            _positive_int(entry[field], name + "." + field)
        _finite_number(entry["l2sp_alpha"], name + ".l2sp_alpha")
        _require(entry["base_learning_rate"] == BASE_RATES[name], "Source base learning rate changed: " + name)
        for policy in ("global_training", "local_training"):
            _require(entry[policy] == base["models"][name][policy],
                     "Common source MONITOR/checkpoint policy changed: " + name + "." + policy)
        _require(entry["global_cap"] >= entry["global_training"]["val_check_steps"] and
                 entry["local_cap"] >= entry["local_training"]["val_check_steps"],
                 "Nontechnical cap precedes the first MONITOR validation: " + name)
        batch = entry["batch_profile"]
        _require(isinstance(batch, Mapping) and set(batch) == set(BATCH_KEYS),
                 "Complete four-field common batch profile required: " + name)
        for field in BATCH_KEYS:
            _positive_int(batch[field], name + ".batch_profile." + field)
        for field in ("global_cap", "local_cap", "l2sp_alpha", "batch_profile"):
            if entry[field] != base["models"][name][field]:
                differences.append({"model": name, "field": field,
                                    "issued_starting_profile": base["models"][name][field],
                                    "requested": entry[field]})
        normalized[name] = entry
    _require(not differences, "K5 retains exact accepted K3 model settings; no cap/alpha/batch search is authorized")
    _require(result.get("budget_revision") is None, "K5 does not introduce a budget revision")
    result["models"] = normalized
    result["source_reference_differences"] = differences
    _canonical_json(result)
    return result


_OMIT = object()
_VOLATILE_KEYS = frozenset({
    "created_at", "created_at_utc", "created_at_kst", "updated_at", "issued_at", "issued_at_kst",
    "timestamp", "timestamp_utc", "observed_at", "started_at", "ended_at", "elapsed_seconds",
    "wall_seconds", "fit_seconds", "pid", "hostname", "machine_name", "computer_name",
    "gpu_free_bytes", "free_memory_bytes", "available_memory_bytes", "access_log",
    "runtime_observations", "hardware", "hardware_details", "device_observations"})


def _is_absolute_path(value):
    return isinstance(value, str) and (value.startswith(("/", "\\\\")) or PureWindowsPath(value).is_absolute())


def _semantic(value, key=""):
    """Drop path/measurement metadata while keeping content and relative member names."""
    if key.lower() in _VOLATILE_KEYS:
        return _OMIT
    if isinstance(value, Path):
        value = str(value)
    if _is_absolute_path(value):
        return _OMIT
    if isinstance(value, Mapping):
        cleaned = {}
        for k, v in value.items():
            _require(isinstance(k, str), "Identity mapping keys must be strings")
            _require(not _is_absolute_path(k), "Use relative file names as identity keys, not absolute paths")
            entry = _semantic(v, k)
            if entry is not _OMIT:
                cleaned[k.replace("\\", "/")] = entry
        return cleaned
    if isinstance(value, (list, tuple)):
        cleaned = [_semantic(v) for v in value]
        return [v for v in cleaned if v is not _OMIT]
    _canonical_json(value)
    return value


def content_identity(value, name="content"):
    """Identity derived from checksummed content; archive names/absolute roots are not proof."""
    _require(isinstance(value, (Mapping, str)) and bool(value), name + " identity is required")
    cleaned = _semantic(value)
    _require(cleaned is not _OMIT and bool(cleaned), name + " identity has no portable scientific content")
    # A caller may provide an already computed digest, or a richer verified manifest.
    def has_digest(v):
        if isinstance(v, str):
            return bool(re.fullmatch(r"[0-9a-fA-F]{64}", v))
        if isinstance(v, Mapping):
            return any(has_digest(x) for x in v.values())
        return isinstance(v, list) and any(has_digest(x) for x in v)
    _require(has_digest(cleaned), name + " identity needs a verified SHA256/digest; counts alone are insufficient")
    return cleaned


def runtime_version_identity(runtime):
    """Select actual package/Python versions, excluding hardware and absolute Python path."""
    _require(isinstance(runtime, Mapping), "runtime_identity must contain observed package versions")
    flattened = {}
    for name in ("packages", "versions", "package_versions"):
        if isinstance(runtime.get(name), Mapping):
            flattened.update(runtime[name])
    flattened.update(runtime)
    aliases = {"pytorch_lightning": "pytorch-lightning", "python_version": "python",
               "torch_version": "torch", "neuralforecast_version": "neuralforecast",
               "pytorch_lightning_version": "pytorch-lightning", "numpy_version": "numpy"}
    for old, new in aliases.items():
        if old in flattened and new not in flattened:
            flattened[new] = flattened[old]
    names = ("python", "torch", "neuralforecast", "pytorch-lightning", "numpy", "pandas", "scipy",
             "scikit-learn", "lightning-utilities", "torchmetrics", "numba", "utilsforecast")
    result = {name: str(flattened[name]) for name in names if name in flattened}
    _require(re.fullmatch(r"3\.10(?:\.\d+)?", result.get("python", "")) is not None,
             "Actual Python 3.10 version is required; an executable path is not a version")
    _require(result.get("torch", "").split("+")[0] == "2.5.1", "Actual torch base version must be 2.5.1")
    _require(result.get("neuralforecast") == "3.1.9" and result.get("pytorch-lightning") == "2.5.6",
             "Native private API requires neuralforecast3.1.9 and pytorch-lightning2.5.6")
    return result


def job_id(model, seed, method, cluster):
    return f"{model}_seed{int(seed)}_{method}_" + ("all" if method == "global" else "c" + str(int(cluster)))


def job_plan(settings):
    """384 logical states: 24 verified Global dependencies and 360 new locals."""
    settings = validate_settings(settings)
    rows = []
    for seed in SEEDS:
        for model in MODELS:
            entry = settings["models"][model]
            for cluster, method in [(None, "global")] + [(c, m) for c in range(5) for m in LOCAL_METHODS]:
                global_job = method == "global"
                rows.append({
                    "ordinal": len(rows) + 1, "job_id": job_id(model, seed, method, cluster),
                    "model": model, "seed": seed, "method": method, "cluster": cluster,
                    "planned_fixed_members": 156 if global_job else CLUSTER_SIZES[cluster],
                    "max_steps": entry["global_cap" if global_job else "local_cap"],
                    "learning_rate": entry["base_learning_rate"] * settings["lr_multipliers"][method],
                    "alpha": float(entry["l2sp_alpha"]) if method == "l2sp" else 0.,
                    "requires_global_anchor": method in ("full_ft", "l2sp"),
                    "anchor_job_id": job_id(model, seed, "global", None) if method in ("full_ft", "l2sp") else None,
                    "status": "PLANNED_UNVERIFIED", "neural_fit_completed": False,
                    "verified_reuse_not_yet_established": True, "technical_only": False})
    _require(len(rows) == 384, "Internal job matrix error")
    return rows


def make_job_spec(settings, model, seed, method, cluster, ids, data_identity, source_identity,
                  runtime_identity, anchor_state_path=None, anchor_state_sha256=None,
                  technical_only=False):
    """Build a fully concrete runtime spec with path-independent scientific fingerprint.

    data_identity should be consumed TRAIN/MONITOR semantic value/mask/window digests,
    including membership/order. It must not be merely a raw archive name or counts.
    The caller validates the fixed memberships against the accepted cache before this
    function. This layer verifies all dimensions and binds the exact supplied order.
    """
    settings = validate_settings(settings)
    _require(model in MODELS and method in METHODS, "Unapproved model or training method")
    _require(not isinstance(seed, bool) and seed in SEEDS, "Unapproved neural seed")
    _require(isinstance(technical_only, bool), "technical_only must be explicit Boolean")
    if technical_only:
        _require(seed == 42 and (method == "global" or cluster == 0),
                 "Smoke is prespecified seed42 Global and cluster0 only")
    if method == "global":
        _require(cluster is None, "Global cluster must be None")
        expected_n = 156
    else:
        _require(not isinstance(cluster, bool) and cluster in (0, 1, 2, 3, 4), "Local cluster must be 0 through 4")
        expected_n = CLUSTER_SIZES[cluster]
    _require(isinstance(ids, Sequence) and not isinstance(ids, str), "ids must be the fixed ordered sequence")
    ids = list(ids)
    _require(len(ids) == expected_n and len(set(ids)) == expected_n,
             "Job must retain every fixed Global156/local41/41/36/18/20 channel/customer")
    _require(all(isinstance(u, str) and re.fullmatch(r"U[0-9]+", u) for u in ids), "Invalid EWELD customer ID")
    _require(ids == sorted(ids, key=lambda uid: int(uid[1:])),
             "Scientific model channels must retain numeric customer order")
    _require(settings["device"] in ("gpu", "cpu"),
             "Resolve template device=auto against actual runtime before making a job")
    versions = runtime_version_identity(runtime_identity)
    data = content_identity(data_identity, "data")
    source = content_identity(source_identity, "source")
    adaptation = method in ("full_ft", "l2sp")
    if adaptation:
        _require(isinstance(anchor_state_path, (str, Path)) and str(anchor_state_path), "Verified Global anchor path required")
        _require(isinstance(anchor_state_sha256, str) and re.fullmatch(r"[0-9a-fA-F]{64}", anchor_state_sha256),
                 "Verified Global anchor SHA256 required")
        anchor_state_sha256 = anchor_state_sha256.lower()
    else:
        _require(anchor_state_path is None and anchor_state_sha256 is None, "Global/Scratch cannot receive an anchor")
    entry = settings["models"][model]
    model_differences = [row for row in settings["source_reference_differences"] if row["model"] == model]
    global_job = method == "global"
    policy = entry["global_training" if global_job else "local_training"]
    cap = entry["global_cap" if global_job else "local_cap"]
    if technical_only:
        cap = min(cap, settings["smoke"]["global_max_steps" if global_job else "local_max_steps"])
    spec = {
        "schema": JOB_SCHEMA, "job_id": job_id(model, seed, method, cluster), "model": model,
        "method": method, "seed": int(seed), "cluster": cluster, "ids": ids,
        "history": 504, "horizon": 24, "max_steps": cap,
        "learning_rate": float(entry["base_learning_rate"] * settings["lr_multipliers"][method]),
        "source_learning_rate_multiplier": settings["lr_multipliers"][method],
        "alpha": float(entry["l2sp_alpha"]) if method == "l2sp" else 0.,
        "batch_profile": copy.deepcopy(entry["batch_profile"]),
        "val_check_steps": min(policy["val_check_steps"], cap) if technical_only else policy["val_check_steps"],
        "early_stop_patience_steps": policy["early_stop_patience_steps"],
        "checkpoint_interval_steps": min(settings["smoke"]["checkpoint_interval_steps"], cap)
            if technical_only else policy["checkpoint_interval_steps"],
        "fixed_lr_schedule": copy.deepcopy(settings["fixed_lr_schedule"]),
        "device": settings["device"], "cpu_threads": settings["cpu_threads"],
        "num_workers_loader": 0, "precision": "32-true", "scaler_type": "robust",
        "train_split": "train", "monitor_split": "monitor", "technical_only": technical_only,
        "initialization": "same_model_seed_Global_best" if adaptation else "seeded_random",
        "anchor_state_sha256": anchor_state_sha256,
        "sampling_policy": copy.deepcopy(settings["sampling_policy"]),
        "multivariate_mask_adapter": copy.deepcopy(settings["multivariate_mask_adapter"])
            if model in SERIES_MODELS else None,
        "data_semantic_identity": data, "source_semantic_identity": source,
        "runtime_version_identity": versions,
        "data_contract": {key: copy.deepcopy(settings[key]) for key in (
            "history", "horizon", "origin_stride_hours", "cutoff_hour", "time_basis", "unit", "splits",
            "hourly_aggregation", "primary_window_policy", "history_presence_fraction", "target_presence_fraction",
            "mask_meaning", "negative_value_policy", "zero_value_policy", "prediction_clipping")},
        "calibration_contract": copy.deepcopy(settings["calibration"]),
        "l2sp_contract": copy.deepcopy(settings["l2sp"]) if method == "l2sp" else None,
        "tf32_policy": copy.deepcopy(settings["tf32_policy"]),
        "budget_revision": _semantic(settings["budget_revision"]) if model_differences else None,
        "source_reference_differences": copy.deepcopy(model_differences)}
    if not global_job:
        spec["tf32"] = settings["tf32_policy"]["local_override"]
    # Path is intentionally added after hashing, while actual anchor bytes are hashed above.
    scientific = copy.deepcopy(spec)
    spec["fingerprint"] = canonical_digest(scientific)
    spec["scientific_spec_sha256"] = spec["fingerprint"]
    spec["anchor_state_path"] = str(anchor_state_path) if adaptation else None
    spec["identity_policy"] = "content_and_order_plus_scientific_runtime_no_absolute_paths_or_wall_times"
    return spec
