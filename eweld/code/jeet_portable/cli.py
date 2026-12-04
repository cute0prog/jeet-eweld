"""PowerShell backend. Preparation/constructor checks only; no training command."""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid
import zipfile

sys.dont_write_bytecode = True
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jeet_portable.common import (PACKAGE_ROOT, VERSION, PortableError, assert_no_reparse,
    atomic_bytes, atomic_json, fingerprint, load_json, log, safe_relative, sha256_file,
    source_fingerprint, stamp, utc_now, workspace_lock, verify_vendor_assets,
    EXPECTED_REMOTE, DATASET_ID, assert_repository, owned_environment, gpu_lease)
from jeet_portable.gpu_observer import observe_gpu_for_preparation

CORE = {"torch": "2.5.1+cu121", "neuralforecast": "3.1.9", "pytorch-lightning": "2.5.6",
        "numpy": "1.26.4", "pandas": "2.2.3", "pyarrow": "18.1.0",
        "scikit-learn": "1.7.2", "scipy": "1.14.1"}
IMPORTS = {"torch": "torch", "neuralforecast": "neuralforecast", "pytorch-lightning": "pytorch_lightning",
           "numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow",
           "scikit-learn": "sklearn", "scipy": "scipy"}
MODELS = ("dlinear", "nlinear", "tide", "tsmixer", "itransformer", "patchtst", "nbeats", "nhits")
PREP_PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy")


def capture(args, timeout=60, cwd=None):
    try:
        result = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                encoding="utf-8", errors="replace", timeout=timeout)
        return {"exit_code": result.returncode, "text": result.stdout.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"exit_code": None, "text": str(exc)}


def git_info(root):
    repo = root
    return {"version": capture(["git", "--version"]),
            "commit": capture(["git", "-C", str(repo), "rev-parse", "HEAD"]),
            "branch": capture(["git", "-C", str(repo), "branch", "--show-current"]),
            "status": capture(["git", "-C", str(repo), "status", "--porcelain=v1", "--untracked-files=normal"]),
            "origin": capture(["git", "-C", str(repo), "remote", "get-url", "origin"]),
            "expected_remote": EXPECTED_REMOTE,
            "remote_network_access": False}


def package_versions():
    rows = []
    for name, expected in CORE.items():
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = None
        rows.append({"package": name, "expected": expected, "installed": actual, "match": actual == expected})
    return rows


def require_environment(root, packages):
    owned_environment(root)
    bad = [r for r in package_versions() if r["package"] in packages and not r["match"]]
    if sys.version_info[:2] != (3, 10) or bad:
        raise PortableError("Runtime mismatch; run 01_PREFLIGHT.ps1. Required Python 3.10.x (reference 3.10.10). "
                            + json.dumps(bad, ensure_ascii=False))


def declared_lock_versions():
    rows = []
    for filename in ("requirements.lock.txt", "requirements.torch.txt"):
        for line in (PACKAGE_ROOT / "environment" / filename).read_text(encoding="utf-8-sig").splitlines():
            value = line.strip()
            if not value or value.startswith(("#", "--")):
                continue
            if "==" not in value:
                raise PortableError("Environment lock must contain exact version pins.")
            name, expected = value.split("==", 1)
            try:
                actual = metadata.version(name)
            except metadata.PackageNotFoundError:
                actual = None
            rows.append({"package": name, "expected": expected, "installed": actual, "match": actual == expected})
    return rows


# GPU process observations for these nontraining probes are collected by gpu_observer.

def runtime_worker():
    report = {"imports": [], "gpu": {"available": False}, "status": "RUNTIME_FAILED"}
    modules = {}
    for distribution, name in IMPORTS.items():
        try:
            modules[name] = importlib.import_module(name)
            report["imports"].append({"package": distribution, "status": "PASS"})
        except Exception as exc:
            report["imports"].append({"package": distribution, "status": "FAIL", "error": repr(exc),
                                      "traceback": traceback.format_exc()})
    torch = modules.get("torch")
    if torch is not None:
        report["gpu"]["torch_cuda_build"] = torch.version.cuda
        try:
            report["gpu"]["available"] = bool(torch.cuda.is_available())
            if report["gpu"]["available"]:
                properties = torch.cuda.get_device_properties(0)
                value = torch.arange(8, dtype=torch.float32, device="cuda")
                result = float((value * 2).sum().cpu())
                torch.cuda.synchronize()
                if result != 56.0:
                    raise PortableError(f"Small CUDA arithmetic mismatch: {result}")
                report["gpu"].update({"name": properties.name, "total_memory_bytes": properties.total_memory,
                    "device_count": torch.cuda.device_count(), "small_cuda_tensor_test": "PASS"})
                del value
                torch.cuda.empty_cache()
        except Exception as exc:
            report["gpu"].update({"error": repr(exc), "small_cuda_tensor_test": "FAIL",
                                  "traceback": traceback.format_exc()})
    report["nvidia_smi"] = capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                  "--format=csv,noheader"], timeout=20)
    if all(r["status"] == "PASS" for r in report["imports"]):
        report["status"] = "IMPORTS_PASS"
    report["training_performed"] = False
    return report


def model_worker(name, n_series):
    if name not in MODELS or not 1 <= n_series <= 10000:
        raise PortableError("Invalid constructor probe specification")
    sys.path.insert(0, str(PACKAGE_ROOT / "code/vendor/jeet_original/src"))
    import torch
    from jeet_final import stage07_adaptive_global as source
    cfg = load_json(PACKAGE_ROOT / "code/vendor/jeet_original/config/stage07_adaptive_global.json")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg["accelerator"] = "gpu" if device == "cuda" else "cpu"
    source.set_seed(42)
    model, audit = source.build_model(cfg, name, history=504, seed=42, max_steps=40,
                                     n_series=n_series, callbacks=[], alias="constructor_" + name)
    model = model.to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    params = [{"name": key, "shape": list(value.shape), "numel": value.numel(),
               "dtype": str(value.dtype), "device": str(value.device)}
              for key, value in model.named_parameters()]
    report = {"status": "CONSTRUCTOR_PASS", "model": name, "constructor_audit": audit,
        "n_series": n_series, "history": 504, "horizon": 24, "seed": 42,
        "max_steps_argument": 40, "actual_training_steps": 0, "device": device,
        "parameter_count": sum(p["numel"] for p in params), "parameters": params,
        "forward_prediction_tested": False, "training_tested": False,
        "transfer_tested": False, "eweld_evaluation_tested": False}
    if device == "cuda":
        report["gpu_allocated_bytes"] = torch.cuda.memory_allocated()
    return report


def run_worker(root, directory, kind, model=None, n_series=None):
    label = kind if model is None else model
    outfile = directory / (label + ".json")
    logfile = directory / (label + "_console.txt")
    args = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "--root", str(root),
            "--_worker", kind, "--_output", str(outfile)]
    if model:
        args += ["--_model", model, "--_n-series", str(n_series)]
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", JEET_EWELD_WORKER_CONTEXT="1")
    started = time.monotonic()
    with logfile.open("w", encoding="utf-8") as console:
        process = subprocess.Popen(args, stdout=console, stderr=subprocess.STDOUT, env=env)
        try:
            next_log = started + 15
            while process.poll() is None:
                elapsed = time.monotonic() - started
                if elapsed > 600:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
                    raise PortableError(f"{label} probe timed out at 600s; see {logfile}")
                if time.monotonic() >= next_log:
                    log(f"Checking {label}: elapsed={elapsed:.0f}s")
                    next_log = time.monotonic() + 15
                time.sleep(0.2)
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            raise
    result = load_json(outfile) if outfile.exists() else {"status": "WORKER_FAILED", "result_file_created": False}
    result.update({"worker_exit_code": process.returncode, "console_relative_path": logfile.relative_to(root).as_posix(),
                   "elapsed_seconds": round(time.monotonic() - started, 3)})
    if process.returncode != 0:
        result["status"] = "WORKER_FAILED"
    return result


def preflight(root, directory):
    binding = owned_environment(root)
    assets = verify_vendor_assets()
    rows = package_versions()
    locked_rows = declared_lock_versions()
    observed = None
    runtime_worker_started = False
    try:
        with gpu_lease(root, "preflight_runtime") as lease:
            observed = observe_gpu_for_preparation(directory, "preflight_runtime", lease)
            log(f"GPU observation={observed['observation_status']} | visible_processes={observed['observed_gpu_process_count']} | nontraining probe under cooperative lease")
            runtime_worker_started = True
            runtime = run_worker(root, directory, "runtime")
            runtime["gpu_lease"] = lease
            runtime["gpu_observation"] = observed
    except PortableError as exc:
        runtime = {"status": "RUNTIME_PROBE_REVIEW_REQUIRED" if runtime_worker_started else "GPU_COORDINATION_REVIEW_REQUIRED",
                   "error": str(exc), "gpu_observation": observed, "training_performed": False}
    runtime["runtime_worker_started"] = runtime_worker_started
    runtime["training_exclusivity_verified"] = False
    py_ok = sys.version_info[:2] == (3, 10) and platform.architecture()[0] == "64bit"
    pins_ok = all(r["match"] for r in rows)
    imports_ok = runtime.get("status") == "IMPORTS_PASS"
    pip_check = capture([sys.executable, "-m", "pip", "check"], timeout=180)
    freeze = capture([sys.executable, "-m", "pip", "freeze"], timeout=180)
    atomic_bytes(directory / "installed_environment_freeze.txt", (freeze["text"] + "\n").encode("utf-8"))
    report = {"status": "ENVIRONMENT_REVIEW_REQUIRED", "python_exe": sys.executable,
        "python_version": platform.python_version(), "reference_python_version": "3.10.10",
        "preparation_allowed_python": "3.10.x", "reference_patch_match": platform.python_version() == "3.10.10",
        "virtual_environment": sys.prefix != sys.base_prefix, "platform": platform.platform(),
        "processor": platform.processor(), "cpu_count": os.cpu_count(), "package_versions": rows,
        "runtime": runtime, "pip_check": pip_check, "freeze_exit_code": freeze["exit_code"],
        "disk": {"root": str(root), **dict(zip(("total", "used", "free"), shutil.disk_usage(root)))},
        "git": git_info(root), "gpu_training_verified": False, "actual_fits": 0,
        "environment_changed": False, "b5_executed": False, "source_assets": assets,
        "dataset": DATASET_ID, "dedicated_environment": binding, "full_lock_comparison": locked_rows,
        "full_lock_matches": all(r["match"] for r in locked_rows)}
    try:
        import psutil
        report["ram_bytes"] = psutil.virtual_memory().total
    except ImportError:
        report["ram_bytes"] = None
    report["preparation_runtime_ready"] = py_ok and all(r["match"] for r in rows if r["package"] in PREP_PACKAGES)
    if py_ok and pins_ok and imports_ok and report["full_lock_matches"] and pip_check["exit_code"] == 0 and freeze["exit_code"] == 0:
        if runtime.get("gpu", {}).get("small_cuda_tensor_test") == "PASS":
            report["status"] = "ENVIRONMENT_READY"
        else:
            report["status"] = "CPU_READY_GPU_REVIEW_REQUIRED"
        path = root / ".local/machine.json"
        saved = load_json(path) if path.exists() else {}
        saved.update({"schema": "JEET_EWELD_LOCAL_MACHINE_V2", "dataset": DATASET_ID, "python_exe": sys.executable,
                      "workspace": str(root), "expected_remote": EXPECTED_REMOTE,
                      "last_preflight_utc": utc_now(), "last_preflight_status": report["status"]})
        atomic_json(path, saved)
    atomic_json(root / ".local/environment/LAST_CHECK.json", {"schema": "JEET_EWELD_ENV_CHECK_V2",
        "status": report["status"], "python_exe": sys.executable, "actual_python_version": platform.python_version(),
        "full_lock_matches": report["full_lock_matches"], "at_utc": utc_now(),
        "report_relative_path": (directory / "REPORT.json").relative_to(root).as_posix()})
    return report


def model_probe(root, directory):
    require_environment(root, CORE)
    verify_vendor_assets()
    path = root / ".local/CURRENT_PREPARATION.json"
    if not path.exists():
        raise PortableError("Run 03_PREPARE.ps1 first. Actual prepared n_series is needed for all eight constructors.")
    prepared = load_json(path)
    if prepared.get("status") != "PREPARATION_READY":
        raise PortableError("Preparation requires review; constructor count is not taken from an unaccepted cohort.")
    prep_dir = safe_relative(root, prepared["preparation_relative_path"])
    manifest = load_json(prep_dir / "preparation_manifest.json")
    for name in ("cohort.csv", "preparation_summary.json"):
        if sha256_file(prep_dir / name) != manifest.get("artifacts_sha256", {}).get(name):
            raise PortableError(f"Preparation metadata checksum differs: {name}")
    summary = load_json(prep_dir / "preparation_summary.json")
    with (prep_dir / "cohort.csv").open(encoding="utf-8-sig", newline="") as stream:
        cohort = list(csv.DictReader(stream))
    n_series = len(cohort)
    if n_series < 1 or n_series != summary.get("actual", {}).get("w168_cohort_count"):
        raise PortableError("Prepared cohort count does not match its summary")
    results = []
    with gpu_lease(root, "eight_model_constructor_probe") as lease:
        observed = observe_gpu_for_preparation(directory, "eight_model_constructor_probe", lease)
        log(f"GPU observation={observed['observation_status']} | visible_processes={observed['observed_gpu_process_count']} | constructor/device placement only")
        for index, name in enumerate(MODELS, 1):
            log(f"CONSTRUCTOR {index}/8: {name}; no fit or forecast is run")
            result = run_worker(root, directory, "model", model=name, n_series=n_series)
            result["model"] = name
            results.append(result)
            log(f"CONSTRUCTOR {name}: {result['status']}")
    count = sum(r["status"] == "CONSTRUCTOR_PASS" for r in results)
    return {"status": "EIGHT_CONSTRUCTORS_PASS" if count == 8 else "CONSTRUCTOR_REVIEW_REQUIRED",
        "models": results, "passed": count, "planned": 8, "n_series": n_series,
        "preparation_fingerprint": prepared.get("preparation_fingerprint"),
        "gpu_lease": lease, "gpu_observation": observed,
        "training_exclusivity_verified": False,
        "fit_count": 0, "full_eight_model_eweld_runner": "NOT_IMPLEMENTED_IN_THIS_PACKAGE",
        "meaning": "Original native constructors and parameter device placement only; no forward, gradient, calibration or evaluation test."}


def status(root):
    result = {"status": "PREPARATION_ONLY", "training_status": "NOT_RUN_BY_THIS_TOOL",
        "eight_model_end_to_end_runner": "NOT_IMPLEMENTED_IN_THIS_PACKAGE", "b5": "SUSPENDED_BY_USER",
        "git": git_info(root), "latest_actions": {}, "dataset": DATASET_ID,
        "paths": {"repository": str(root), "inputs": str(root / "eweld/inputs"),
                  "cache": str(root / "eweld/cache"), "results": str(root / "eweld/results"),
                  "environment": str(root / "eweld/.venv_paper310"), "machine": str(root / ".local/machine.json")}}
    latest = root / "eweld/results/latest"
    if latest.exists():
        for path in sorted(latest.glob("*.json")):
            value = load_json(path)
            result["latest_actions"][path.stem] = {k: value.get(k) for k in ("status", "at_utc", "report_relative_path")}
    pointer = root / ".local/CURRENT_PREPARATION.json"
    if pointer.exists():
        result["preparation"] = load_json(pointer)
    return result


def export(root):
    result_root = root / "eweld/results"
    files = []
    for prefix in ("reports", "latest", "bootstrap"):
        folder = result_root / prefix
        if folder.exists():
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in {".json", ".txt", ".log", ".md", ".csv"}:
                    if path.stat().st_size > 20 * 1024 * 1024:
                        raise PortableError(f"Unexpected large report; review before export: {path}")
                    files.append(path)
    pointer = root / ".local/CURRENT_PREPARATION.json"
    if pointer.exists():
        files.append(pointer)
    # Include small partial evidence even if preparation failed before a CURRENT pointer.
    preparation_root = root / "eweld/cache/preparation"
    runs = sorted(preparation_root.iterdir()) if preparation_root.exists() else []
    for run in runs:
        if not run.is_dir():
            continue
        assert_no_reparse(run)
        files.extend(p for p in run.glob("PORTABLE_*.json") if p.is_file())
        prep = run / "preparation"
        for name in ("preparation_summary.json", "preparation_identity.json", "preparation_manifest.json",
                     "source_members.csv", "cohort.csv", "cohort_candidates.csv"):
            if (prep / name).is_file():
                files.append(prep / name)
        partition = prep / "partition"
        if partition.exists():
            files.extend(p for p in sorted(partition.rglob("*")) if p.is_file() and p.suffix.lower() in {".csv", ".json"})
    archive_folder = root / "eweld/cache/input_archive"
    if archive_folder.exists():
        files.extend(p for p in archive_folder.glob("*.manifest.json") if p.is_file())
    for folder in (root / ".local/logs", root / ".local/environment"):
        if folder.exists():
            files.extend(p for p in sorted(folder.rglob("*")) if p.is_file() and p.suffix.lower() in {".json", ".txt", ".log"})
    machine = root / ".local/machine.json"
    if machine.exists():
        files.append(machine)
    files = sorted(set(files))
    records = [{"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in files]
    manifest = {"schema": "JEET_EWELD_PREPARATION_RETURN_V2", "at_utc": utc_now(), "files": records,
        "dataset": DATASET_ID, "expected_remote": EXPECTED_REMOTE, "git": git_info(root),
        "scope": "preparation/runtime reports only", "raw_csv_included": False, "trained_models_included": False}
    returns = result_root / "returns"
    returns.mkdir(parents=True, exist_ok=True)
    target = returns / ("JEET_EWELD_SEPARATE_PREP_RESULT_" + stamp() + ".zip")
    temporary = target.with_suffix(".zip.tmp." + uuid.uuid4().hex)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            archive.writestr("RETURN_MANIFEST.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            for path, record in zip(files, records):
                archive.write(path, record["path"])
                if sha256_file(path) != record["sha256"]:
                    raise PortableError(f"Report changed during export: {path}")
        # Return ZIP never replaces an existing result.
        from jeet_portable.common import retry_io
        retry_io(lambda: os.replace(temporary, target))
        with zipfile.ZipFile(target) as archive:
            if archive.testzip() is not None:
                raise PortableError("Export ZIP CRC verification failed")
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"status": "EXPORTED", "return_zip": str(target), "sha256": sha256_file(target),
            "files": len(files), "training_status": "NOT_RUN_BY_THIS_TOOL"}


def selftest(directory):
    """Run bounded filesystem fixtures; never use the host's real raw data."""
    import io
    import unittest
    directory.mkdir(parents=True, exist_ok=True)
    output = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(PACKAGE_ROOT / "tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(suite)
    atomic_bytes(directory / "SELFTEST_CONSOLE.txt", output.getvalue().encode("utf-8"))
    print(output.getvalue(), flush=True)
    return {"status": "SELFTEST_PASS" if result.wasSuccessful() else "SELFTEST_REVIEW_REQUIRED",
            "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
            "skipped": [{"test": str(t), "reason": why} for t, why in result.skipped],
            "actual_raw_data_read": False, "neural_training_tested": False}


def finalize_report(root, directory, action, report, exit_code):
    try:
        source = source_fingerprint()
    except Exception as exc:
        source = {"status": "HASH_FAILED", "error": repr(exc)}
        report["source_hash_error"] = repr(exc)
        report["status_before_source_hash_error"] = report.get("status")
        report["status"] = "FAILED"
        exit_code = 1
    report.update({"tool_version": VERSION, "action": action, "at_utc": utc_now(), "root": str(root),
                   "dataset": DATASET_ID, "expected_remote": EXPECTED_REMOTE, "git": git_info(root),
                   "python_exe": sys.executable, "exit_code": exit_code,
                   "report_relative_path": (directory / "REPORT.json").relative_to(root).as_posix(),
                   "source_identity": source})
    atomic_json(directory / "REPORT.json", report)
    atomic_json(root / "eweld/results/latest" / (action + ".json"), {k: report[k] for k in
                ("action", "at_utc", "status", "exit_code", "report_relative_path")})
    log(f"Status={report['status']} | report={directory / 'REPORT.json'}")
    if action == "preflight":
        runtime = report.get("runtime", {})
        log(f"Preflight detail: pins_match={report.get('full_lock_matches')} | pip_check={report.get('pip_check', {}).get('exit_code')} | runtime={runtime.get('status')} | CUDA={runtime.get('gpu', {}).get('small_cuda_tensor_test', 'NOT_PASSED')}")
        if runtime.get("error"):
            log("Runtime review: " + str(runtime["error"]))
        for row in runtime.get("imports", []):
            if row.get("status") != "PASS":
                log(f"Import review: {row.get('package')} | {row.get('error')}")
        if runtime.get("gpu", {}).get("error"):
            log("CUDA review: " + str(runtime["gpu"]["error"]))
    if report.get("return_zip"):
        log(f"RETURN ZIP {report['return_zip']} | SHA256={report['sha256']}")
    log("No model fit, calibration, test prediction or B5 execution was performed by this toolkit.")
    return exit_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--action", choices=("preflight", "inventory", "prepare", "model-probe", "status", "export", "selftest", "import-inputs",
                                             "pack-transfer", "verify-transfer", "restore-transfer"))
    parser.add_argument("--destination")
    parser.add_argument("--bundle-root")
    parser.add_argument("--include-prepared", action="store_true")
    parser.add_argument("--source-inputs")
    parser.add_argument("--_worker", choices=("runtime", "model"), help=argparse.SUPPRESS)
    parser.add_argument("--_output", help=argparse.SUPPRESS)
    parser.add_argument("--_model", help=argparse.SUPPRESS)
    parser.add_argument("--_n-series", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = assert_no_reparse(args.root)
    if not Path(args.root).is_absolute() or root.parent == root:
        raise PortableError("Use an absolute workspace directory, not a drive root.")
    if PACKAGE_ROOT.resolve() != (root / "eweld").resolve():
        raise PortableError("Run 00_INSTALL.ps1 first, then use the installed scripts under ROOT/eweld/scripts.")
    assert_repository(root)
    if args._worker:
        if os.environ.get("JEET_EWELD_WORKER_CONTEXT") != "1":
            raise PortableError("Internal workers must be launched by the audited parent action.")
        owned_environment(root)
        output = assert_no_reparse(args._output)
        output.relative_to(root / "eweld/results/reports")
        try:
            report = runtime_worker() if args._worker == "runtime" else model_worker(args._model, args._n_series)
            atomic_json(output, report)
            return 0
        except BaseException:
            atomic_json(output, {"status": "WORKER_FAILED", "traceback": traceback.format_exc()})
            traceback.print_exc()
            return 1
    if not args.action:
        parser.error("--action is required")
    action = args.action
    results = root / "eweld/results"
    action_id = stamp() + "_" + uuid.uuid4().hex[:8]
    directory = results / "reports" / action_id
    log(f"Action={action} | Root={root} | Scope=PREPARATION_ONLY")
    # Transfer supplies its own OS locks. Other actions share the same lock.
    guard = contextlib.nullcontext() if action.endswith("-transfer") else workspace_lock(root, action=action)
    def perform():
        try:
            if action == "preflight":
                report = preflight(root, directory)
            elif action == "inventory":
                owned_environment(root)
                from jeet_portable.raw import inventory
                report = inventory(root)
            elif action == "prepare":
                require_environment(root, PREP_PACKAGES)
                verify_vendor_assets()
                from jeet_portable.raw import prepare
                report = prepare(root)
            elif action == "model-probe":
                report = model_probe(root, directory)
            elif action == "status":
                report = status(root)
            elif action == "export":
                report = export(root)
            elif action == "selftest":
                report = selftest(directory)
            elif action == "import-inputs":
                owned_environment(root)
                from jeet_portable.inputs_copy import copy_inputs
                if not args.source_inputs:
                    raise PortableError("--source-inputs is required for optional raw import; the installer already handles ROOT/inputs.")
                report = copy_inputs(Path(args.source_inputs), root)
            else:
                from jeet_portable import transfer
                if action == "pack-transfer":
                    if not args.destination:
                        raise PortableError("--destination is required")
                    report = transfer.pack(root, Path(args.destination), args.include_prepared)
                elif action == "verify-transfer":
                    if not args.bundle_root:
                        raise PortableError("--bundle-root is required")
                    report = transfer.verify(Path(args.bundle_root))
                else:
                    if not args.bundle_root:
                        raise PortableError("--bundle-root is required")
                    report = transfer.restore(Path(args.bundle_root), root)
            needs_review = ("REVIEW_REQUIRED" in str(report.get("status", "")) or
                            report.get("status") in {"STRUCTURE_BLOCKED"})
            exit_code = 2 if needs_review else 0
        except BaseException as exc:
            report = {"status": "FAILED", "error_type": type(exc).__name__, "error": str(exc),
                      "traceback": traceback.format_exc(), "training_performed": False}
            traceback.print_exc()
            exit_code = 1
        return report, exit_code
    # Keep normal writes, including final evidence, within one OS lock.
    if action.endswith("-transfer"):
        report, exit_code = perform()  # transfer takes its own lock
        try:
            with workspace_lock(root, action=action + "_report"):
                return finalize_report(root, directory, action, report, exit_code)
        except PortableError as exc:
            log(f"Transfer outcome={report.get('status')}; final report could not acquire workspace lock: {exc}")
            return 1
    with guard:
        report, exit_code = perform()
        return finalize_report(root, directory, action, report, exit_code)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PortableError as exc:
        log("FAILED: " + str(exc))
        raise SystemExit(1)
