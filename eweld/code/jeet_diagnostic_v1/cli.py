"""Independent entrypoints: existing-array diagnosis, then K5 planning only."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import platform
import sys
import traceback
import unittest

from .io_utils import (DiagnosticError, exact_workspace_lock, export_evidence,
                       load_json, say, stamp, utc_now, within, write_json,
                       write_text, verify_file, atomic_bytes)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            try:
                stream.write(message)
            except UnicodeEncodeError:
                stream.write(message.encode(getattr(stream, "encoding", None) or "utf-8", errors="backslashreplace").decode(getattr(stream, "encoding", None) or "utf-8"))
        self.flush()
        return len(message)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def parser():
    result = argparse.ArgumentParser(description="EWELD existing-prediction sMAPE diagnosis and independent K5 Plan")
    result.add_argument("--root", required=True)
    result.add_argument("--action", required=True, choices=("inspect", "run", "resume", "collect", "status", "selftest", "k5_plan"))
    result.add_argument("--source-run")
    result.add_argument("--chunk-origins", type=int, default=32)
    result.add_argument("--membership")
    return result


def selftest(root, event_dir):
    tests = Path(root) / "eweld/tests"
    suite = unittest.TestSuite()
    loader = unittest.TestLoader()
    names = ("test_diagnostic_compute.py", "test_diagnostic_reader.py", "test_diagnostic_runner.py", "test_diagnostic_k5_plan.py")
    for name in names:
        if not (tests / name).is_file():
            raise DiagnosticError("Owned self-test file missing: " + str(tests / name))
        suite.addTests(loader.discover(str(tests), pattern=name))
    count = suite.countTestCases()
    if count == 0:
        raise DiagnosticError("No diagnostic fixture tests discovered")
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    status = {"status": "SELFTEST_PASS" if result.wasSuccessful() else "SELFTEST_FAILED", "tests": result.testsRun,
              "failures": len(result.failures), "errors": len(result.errors), "synthetic_fixtures_only": True,
              "production_arrays_tested": False, "fit_count": 0, "model_predict_count": 0, "at": utc_now()}
    write_json(event_dir / "SELFTEST_RESULT.json", status)
    return status, 0 if result.wasSuccessful() else 1


def attach_command_evidence(event_dir, selected_dir, result, exit_before_export):
    """Archive command/log evidence up to export; final receipt remains outside."""
    target = Path(selected_dir) / "command_evidence" / Path(event_dir).name
    target.mkdir(parents=True, exist_ok=True)
    for name in ("COMMAND.json", "CONSOLE.txt"):
        src = Path(event_dir) / name
        if src.is_file():
            atomic_bytes(target / name, src.read_bytes())
    write_json(target / "RESULT_BEFORE_EXPORT.json", {"at": utc_now(), "exit_before_export": exit_before_export,
        "computation_result": result, "scope": "command snapshot through completed computation; subsequent export receipt and final launcher status are outside this snapshot"})


def execute(args, root, source_run, pins, event_dir):
    from .runner import diagnostic_identity, run_diagnostic, verify_saved_completion
    base = root / "eweld/results/nofit_diagnostic_v1"
    if args.action == "selftest":
        return selftest(root, event_dir)
    if args.action == "k5_plan":
        # A plan can collect missing inputs, but cannot silently switch baselines.
        for name in ("EXECUTION_CONTRACT.json", "RUN_STATUS.json", "EXECUTION_AUDIT.json"):
            verify_file(within(source_run, name), pins["controls"][name])
        from .k5_plan import build_plan
        output = root / "eweld/results/k5_supplement_plan_v1/plans" / stamp()
        result = build_plan(root=root, source_run=source_run, membership=args.membership, output_dir=output)
        attach_command_evidence(event_dir, output, result, 0 if result.get("status") == "PLAN_PREPARED" else 2)
        receipt = export_evidence(root, output, root / "eweld/results/k5_supplement_plan_v1/returns",
                                  "JEET_EWELD_K5_SUPPLEMENT_PLAN_RESULT", result.get("status", "PLAN_PREPARED"))
        write_json(event_dir / "RETURN_RECEIPT.json", receipt)
        say("K5 PLAN ONLY | no K5 fit/predict; current K3 preserved")
        return result, 0 if result.get("status") == "PLAN_PREPARED" else 2
    spec = diagnostic_identity(pins)
    run_dir = base / "runs" / spec["diagnostic_fingerprint"][:24]
    status_path = run_dir / "RUN_STATUS.json"
    if args.action in ("status", "collect"):
        result = load_json(status_path) if status_path.is_file() else {"status": "NOT_STARTED", "run_dir": str(run_dir), "diagnostic_fingerprint": spec["diagnostic_fingerprint"]}
        if result.get("status") == "DIAGNOSTIC_COMPLETE":
            result = {**result, "saved_output_integrity": verify_saved_completion(run_dir, result, spec["diagnostic_fingerprint"])}
        if args.action == "collect":
            if not run_dir.exists():
                raise DiagnosticError("No diagnostic execution to collect: " + str(run_dir) + ". Run Inspect or Run first.")
            attach_command_evidence(event_dir, run_dir, result, 0 if result.get("status") == "DIAGNOSTIC_COMPLETE" else 2)
            receipt = export_evidence(root, run_dir, base / "returns", "JEET_EWELD_NOFIT_DIAGNOSTIC_RESULT", result["status"])
            write_json(event_dir / "RETURN_RECEIPT.json", receipt)
        say(json.dumps(result, ensure_ascii=False))
        return result, 0 if result.get("status") == "DIAGNOSTIC_COMPLETE" else 2
    from .reader import SourceReader
    run_dir.mkdir(parents=True, exist_ok=True)
    write_json(run_dir / "DIAGNOSTIC_SPEC.json", spec)
    write_json(run_dir / "SOURCE_LOCATOR.json", {"root": str(root), "source_run": str(source_run), "at": utc_now(), "read_only_source": True})
    try:
        reader = SourceReader(root, source_run, pins)
        inspection = reader.inspect()
        write_json((event_dir if args.action == "inspect" else run_dir) / "SOURCE_INSPECTION.json", inspection)
        if inspection.get("status") != "PASS":
            result = {"status": "INPUTS_MISSING", "at": utc_now(), "inspection": inspection,
                      "fit_count": 0, "model_predict_count": 0, "source_values_modified": False}
            if args.action != "inspect":
                write_json(run_dir / "RUN_STATUS.json", result)
            write_json(event_dir / "INSPECTION_RESULT.json", result)
            say("Required saved arrays are missing. Exact paths: " + str((event_dir if args.action == "inspect" else run_dir) / "SOURCE_INSPECTION.json"))
            missing = inspection.get("missing_input_paths", [])
            for path in missing[:8]:
                say("MISSING " + str(path))
            if len(missing) > 8:
                say("Additional missing paths are listed in the inspection report: " + str(len(missing) - 8))
        elif args.action == "inspect":
            result = {"status": "INPUTS_READY", "inspection": inspection, "fit_count": 0, "model_predict_count": 0,
                      "arrays_deserialized": False, "production_diagnostic_complete": False}
            # Inspect does not overwrite an already-completed diagnostic state.
            write_json(event_dir / "INSPECTION_RESULT.json", result)
            say("NOFIT inputs present; sealed controls/bank manifests match. Run performs array hash/key/metric checks.")
        else:
            result = run_diagnostic(root, source_run, run_dir, pins, spec, reader, args.chunk_origins)
    except Exception as exc:
        result = {"status": "DIAGNOSTIC_FAILED", "error_type": type(exc).__name__, "error": str(exc),
                  "traceback": traceback.format_exc(), "at": utc_now(), "fit_count": 0, "model_predict_count": 0,
                  "source_values_modified": False, "original_support_reduction_allowed": False}
        write_json((event_dir if args.action == "inspect" else run_dir / "failures") / ("EXECUTION_" + stamp() + ".json"), result)
        if args.action != "inspect":
            write_json(run_dir / "RUN_STATUS.json", result)
        say("NOFIT FAILED: " + type(exc).__name__ + ": " + str(exc))
    if args.action == "inspect":
        write_json(event_dir / "INSPECTION_RESULT.json", result)
        receipt = export_evidence(root, event_dir, base / "returns", "JEET_EWELD_NOFIT_INSPECT_RESULT", result["status"])
    else:
        attach_command_evidence(event_dir, run_dir, result, 0 if result.get("status") == "DIAGNOSTIC_COMPLETE" else 2)
        receipt = export_evidence(root, run_dir, base / "returns", "JEET_EWELD_NOFIT_DIAGNOSTIC_RESULT", result["status"])
    write_json(event_dir / "RETURN_RECEIPT.json", receipt)
    return result, 0 if result.get("status") in ("DIAGNOSTIC_COMPLETE", "INPUTS_READY") else 2


def main(argv=None):
    args = parser().parse_args(argv)
    root = Path(args.root).resolve()
    code_root = Path(__file__).resolve().parents[1]
    if code_root != root / "eweld/code":
        raise DiagnosticError("Run the installed module inside the selected EWELD root: " + str(root))
    pins = load_json(root / "eweld/configs/diagnostic_k5_v1/ACCEPTED_K3_INPUTS.json")
    source_run = Path(args.source_run) if args.source_run else within(root, pins["source_run_relative_path"])
    if not source_run.is_absolute():
        source_run = within(root, str(source_run))
    source_run = source_run.resolve()
    if root not in source_run.parents:
        raise DiagnosticError("SourceRun must be inside this workspace")
    if args.membership and args.action != "k5_plan":
        raise DiagnosticError("Membership is used only by the independent K5 Plan action")
    event_dir = root / "eweld/results/nofit_diagnostic_v1/commands" / stamp()
    event_dir.mkdir(parents=True, exist_ok=False)
    code = 1
    status = None
    with (event_dir / "CONSOLE.txt").open("x", encoding="utf-8") as logfile:
        with contextlib.redirect_stdout(Tee(sys.stdout, logfile)), contextlib.redirect_stderr(Tee(sys.stderr, logfile)):
            say("NOFIT_DIAGNOSTIC / K5_PLAN | action=" + args.action + " | Root=" + str(root))
            write_json(event_dir / "COMMAND.json", {"at": utc_now(), "arguments": vars(args), "python": sys.version,
                "platform": platform.platform(), "fit_count": 0, "model_predict_count": 0,
                "other_GPU_process_checks": False, "cross_project_GPU_mutex": False})
            try:
                # Fixture tests use only temporary directories. All real workspace
                # operations share the actual accepted lock with existing tools.
                lock = contextlib.nullcontext() if args.action == "selftest" else exact_workspace_lock(root, pins["shared_common_sha256"], "EWELD_NOFIT_" + args.action.upper())
                with lock:
                    status, code = execute(args, root, source_run, pins, event_dir)
            except Exception as exc:
                status = {"status": "FAILED", "type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(),
                          "fit_count": 0, "model_predict_count": 0, "at": utc_now()}
                write_json(event_dir / "FAILURE.json", status)
                say("FAILED: " + type(exc).__name__ + ": " + str(exc))
                try:
                    export_evidence(root, event_dir, root / "eweld/results/nofit_diagnostic_v1/returns",
                                    "JEET_EWELD_NOFIT_COMMAND_EVIDENCE", "FAILED")
                except Exception as export_error:
                    say("Evidence ZIP could not be created: " + str(export_error) + "; local command logs=" + str(event_dir))
                code = 1
            write_json(event_dir / "COMMAND_RESULT.json", {"exit_code": code, "status": status, "at": utc_now()})
            say("END " + args.action + " | exit=" + str(code) + " | command evidence=" + str(event_dir))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
