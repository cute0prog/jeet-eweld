"""Read-only GPU context evidence for two non-training preparation operations.

This module observes process contexts; it does not identify ML workloads, prove
exclusive hardware ownership, or grant permission to train. Its caller must
already hold common.gpu_lease while observing and running the bounded probe.
"""
from __future__ import annotations

import csv
import hashlib
import importlib
import io
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

from jeet_portable.common import (
    DATASET_ID, GPU_MUTEX_NAME, PortableError, assert_no_reparse,
    atomic_bytes, atomic_json, utc_now,
)

POLICY = "PREPARATION_OBSERVE_ONLY_WITH_COOPERATIVE_LEASE_V1"
ALLOWED_PURPOSES = frozenset({"preflight_runtime", "eight_model_constructor_probe"})
QUERY_TIMEOUT_SECONDS = 20


def _capture(arguments, timeout=QUERY_TIMEOUT_SECONDS):
    started = time.monotonic()
    result = {"arguments": list(arguments), "started_utc": utc_now(),
              "timeout_seconds": timeout, "exit_code": None, "text": "",
              "error_type": None, "error": None}
    try:
        completed = subprocess.run(
            arguments, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", timeout=timeout, check=False,
        )
        result.update(exit_code=completed.returncode, text=completed.stdout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        partial = getattr(exc, "stdout", None) or ""
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", errors="replace")
        result.update(text=partial, error_type=type(exc).__name__, error=str(exc))
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result


def _parse_compute_csv(query):
    parsed = {"status": "UNKNOWN", "rows": [], "errors": []}
    if query["exit_code"] != 0:
        parsed["errors"].append("Compute-process query did not complete successfully.")
        return parsed
    try:
        for line_number, fields in enumerate(csv.reader(io.StringIO(query["text"].lstrip("\ufeff")), skipinitialspace=True, strict=True), 1):
            if not fields or all(not value.strip() for value in fields):
                continue
            if len(fields) == 1 and fields[0].strip().lower().rstrip(".") == "no running processes found":
                continue
            if len(fields) != 4:
                parsed["errors"].append(f"CSV row {line_number}: expected four fields, received {len(fields)}.")
                continue
            gpu_uuid, pid_text, process_name, memory = [value.strip() for value in fields]
            if not pid_text.isdecimal() or not 0 < int(pid_text) <= 0xFFFFFFFF:
                parsed["errors"].append(f"CSV row {line_number}: PID is not a positive process identifier.")
                continue
            parsed["rows"].append({
                "gpu_uuid": gpu_uuid or None, "pid": int(pid_text),
                "process_name": process_name or None,
                "used_gpu_memory_raw": memory or None,
                "workload_classification": "UNKNOWN",
            })
    except csv.Error as exc:
        parsed["errors"].append("CSV parse error: " + str(exc))
    parsed["status"] = "COMPLETE" if not parsed["errors"] else ("PARTIAL" if parsed["rows"] else "UNKNOWN")
    return parsed


def _parse_query_xml(query):
    parsed = {"status": "UNKNOWN", "driver_version": None, "gpus": [], "rows": [], "errors": []}
    if query["exit_code"] != 0:
        parsed["errors"].append("XML GPU query did not complete successfully.")
        return parsed
    try:
        # ElementTree does not retrieve the external NVIDIA DTD. Explicit entity
        # definitions are unnecessary for this format and are rejected.
        if "<!ENTITY" in query["text"].upper():
            raise ValueError("Entity definitions are not accepted in GPU evidence XML.")
        root = ET.fromstring(query["text"])
        if root.tag != "nvidia_smi_log":
            raise ValueError("Unexpected XML root; expected nvidia_smi_log.")
        parsed["driver_version"] = root.findtext("driver_version")
        devices = root.findall("gpu")
        if not devices and (root.findtext("attached_gpus") or "").strip() != "0":
            raise ValueError("GPU elements are absent without an explicit zero attached-GPU count.")
        for index, gpu in enumerate(devices):
            gpu_uuid = gpu.findtext("uuid")
            info = {"index_in_query": index, "gpu_uuid": gpu_uuid,
                    "pci_id_from_xml": gpu.attrib.get("id"), "name": gpu.findtext("product_name"),
                    "driver_model_current": gpu.findtext("driver_model/current_dm"),
                    "process_information_status": "COMPLETE"}
            parsed["gpus"].append(info)
            processes = gpu.find("processes")
            if processes is None or (processes.text or "").strip() in {"N/A", "[Not Supported]"}:
                info["process_information_status"] = "UNKNOWN"
                parsed["errors"].append(f"GPU {index}: process information is absent or unavailable.")
                continue
            for item in processes.findall("process_info"):
                pid_text = (item.findtext("pid") or "").strip()
                if not pid_text.isdecimal() or not 0 < int(pid_text) <= 0xFFFFFFFF:
                    parsed["errors"].append(f"GPU {index}: a process entry lacks a positive PID.")
                    continue
                process_type = (item.findtext("type") or "").strip()
                if not process_type:
                    parsed["errors"].append(f"GPU {index}, PID {pid_text}: context type is unavailable.")
                parsed["rows"].append({
                    "gpu_uuid": gpu_uuid, "pid": int(pid_text),
                    "context_type_raw": process_type or None,
                    "process_name": item.findtext("process_name"),
                    "used_gpu_memory_raw": item.findtext("used_memory"),
                    "workload_classification": "UNKNOWN",
                })
        parsed["status"] = "COMPLETE" if not parsed["errors"] else "PARTIAL"
    except (ET.ParseError, ValueError) as exc:
        parsed["errors"].append("XML parse error: " + str(exc))
    return parsed


def _process_names(pids):
    """Look up only observed PIDs and names; no command line/user/environment."""
    report = {"status": "NOT_NEEDED", "rows": [],
              "fields_requested": ["pid", "name"], "error_type": None}
    if not pids:
        return report
    try:
        psutil = importlib.import_module("psutil")
    except Exception as exc:
        report.update(status="UNAVAILABLE", error_type=type(exc).__name__)
        return report
    for pid in pids:
        try:
            name = psutil.Process(pid).name()
            report["rows"].append({"pid": pid, "name": name, "status": "FOUND"})
        except Exception as exc:
            # PIDs may disappear or become inaccessible between snapshots.
            report["rows"].append({"pid": pid, "name": None, "status": "UNAVAILABLE",
                                   "error_type": type(exc).__name__})
    report["status"] = "COMPLETE" if all(row["status"] == "FOUND" for row in report["rows"]) else "PARTIAL"
    return report


def _validate_scope(purpose, lease):
    if not isinstance(purpose, str) or purpose not in ALLOWED_PURPOSES:
        raise PortableError("GPU observation policy is limited to non-training preflight and constructor probes.")
    if (not isinstance(lease, dict) or lease.get("name") != GPU_MUTEX_NAME or
            lease.get("purpose") != purpose or lease.get("dataset") != DATASET_ID or
            lease.get("cooperative_only") is not True or lease.get("pid") != os.getpid()):
        raise PortableError("Preparation GPU observation requires the matching caller-owned GPU lease context.")


def observe_gpu_for_preparation(directory, purpose, lease):
    """Save advisory evidence under the caller's already-held cooperative lease.

    Busy or unavailable process observations do not classify a research workload
    and do not cancel these bounded non-training operations. Actual CUDA/import
    failures remain the responsibility of the existing runtime/constructor probe.
    """
    _validate_scope(purpose, lease)
    if not Path(directory).is_absolute():
        raise PortableError("GPU observation evidence directory must be absolute.")
    directory = assert_no_reparse(directory)
    csv_query = _capture([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ])
    xml_query = _capture(["nvidia-smi", "-q", "-x"])
    compute = _parse_compute_csv(csv_query)
    details = _parse_query_xml(xml_query)
    pids = sorted({row["pid"] for row in compute["rows"] + details["rows"]})
    other_pids = [pid for pid in pids if pid != os.getpid()]
    names = _process_names(pids)
    query_states = (compute["status"], details["status"])
    if all(state == "COMPLETE" for state in query_states):
        observation_status = "OBSERVED"
    elif all(state == "UNKNOWN" for state in query_states):
        observation_status = "UNKNOWN"
    else:
        observation_status = "PARTIAL"
    artifacts = {}
    for filename, query in (("nvidia_smi_compute_apps.txt", csv_query),
                            ("nvidia_smi_query_xml.txt", xml_query)):
        data = query["text"].encode("utf-8")
        atomic_bytes(directory / filename, data)
        artifacts[filename] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    report = {
        "schema": "JEET_EWELD_PREPARATION_GPU_OBSERVATION_V1", "at_utc": utc_now(),
        "status": "GPU_OBSERVATION_RECORDED", "purpose": purpose, "policy": POLICY,
        "observation_status": observation_status,
        "observed_gpu_process_count": len(pids), "observed_process_ids": pids,
        "other_process_ids": other_pids,
        "other_gpu_process_count": len(other_pids),
        "gpu_processes_observed": bool(pids),
        "observation_is_complete_machine_lock": False,
        "nvidia_smi_compute_processes": csv_query,
        "nvidia_smi_xml_query": xml_query,
        "compute_process_rows": compute, "gpu_and_context_details": details,
        "os_process_names": names,
        "query_snapshots_are_sequential": True,
        "empty_pid_list_proves_gpu_is_idle": False,
        "process_workload_classification": "UNKNOWN",
        "training_performed": False, "actual_fits": 0,
        "training_exclusivity_verified": False,
        "policy_details": {
            "allowed_purposes": sorted(ALLOWED_PURPOSES),
            "execution_scope": "imports_small_cuda_tensor_constructor_only",
            "process_observation_is_advisory": True,
            "caller_must_hold_cooperative_gpu_lease": True,
            "lease_context_validated": True,
            "lease_os_ownership_independently_verified_here": False,
            "manual_serial_scheduling_required": True,
            "vea_participation_verified": False,
            "training_permission_granted": False,
            "training_runner_may_reuse_this_policy": False,
        },
        "lease_context": {key: lease.get(key) for key in ("name", "purpose", "dataset", "pid", "cooperative_only")},
        "design_basis": {
            "support_review_date_kst": "2026-12-04",
            "historical_user_statement": "The user reported that no other training or inference was running during the support review.",
            "statement_is_current_runtime_measurement": False,
        },
        "artifacts": artifacts,
    }
    atomic_json(directory / "GPU_OBSERVATION.json", report)
    return report
